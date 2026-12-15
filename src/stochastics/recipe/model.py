"""The event recipe in memory: the manifest, the event chunks, the side tables, validation and fingerprints.

A recipe (contract ``stochastics.recipe`` 1.0) carries every sampling decision of a stochastic run: one row per
event in the event chunks, the values constant within a realization, the stratum masses, the resampled-record
chains, and the pattern-summary, forcing-unit and random-slot tables the decisions were made against, under a
manifest recording the design, mode, weight scope, seeds and input fingerprints. Every table is a frozen struct
of read-only NumPy arrays; constructing one checks its own rules and constructing a ``Recipe`` checks the rules
that span tables. A violated rule raises ``RecipeValidationError`` whose ``code`` names the rule.

This module needs NumPy only; ``stochastics.recipe.parquet`` writes and reads the Parquet form.
"""

from __future__ import annotations

import json
import math
import operator
import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from types import MappingProxyType
from typing import Any, ClassVar

import numpy as np

from stochastics._salts import EVENT_ID_CONTEXT
from stochastics._dotnet import MAX_TICKS as _MAX_TICKS
from stochastics.identity import CanonicalStream, canonical_json_bytes, sha256_hex
from stochastics.recipe._columns import ColumnSpec, TableError, coerce, table_sha256
from stochastics.recipe.watershed import WATERSHED, check_watershed_block
from stochastics.recipe.schema import (
    CHAIN_COLUMNS,
    CORE_COLUMNS,
    DESIGN_REQUIRED_COLUMNS,
    DESIGN_WEIGHT_SCOPES,
    DESIGNS,
    EVENT_CADENCE_KU_COLUMNS,
    EVENT_GROUP_COLUMNS,
    EVENT_PREFIX_COLUMNS,
    MODES,
    NORMALIZATIONS,
    PATTERN_COLUMNS,
    REALIZATION_COLUMNS,
    REALIZATION_PREFIX_COLUMNS,
    RECIPE_CONTRACT,
    RECIPE_VERSION,
    RETIRED_STREAM_LAYOUTS,
    SLOT_CADENCES,
    SLOT_COLUMNS,
    RECORD_READ_KINDS,
    SLOT_KINDS,
    SLOT_PREFIXES,
    STRATA_COLUMNS,
    STREAM_LAYOUTS,
    UNIT_COLUMNS,
    UNIT_KINDS,
    UNIT_SYSTEMS,
    WEIGHT_SCOPES,
    EventStatus,
)

__all__ = [
    "SECONDARY_TOKEN_PATTERN",
    "ChainTable",
    "ChunkRecord",
    "ForcingUnitTable",
    "GridDeclaration",
    "MemberRecord",
    "PatternSummaryTable",
    "RandomSlotTable",
    "RealizationTable",
    "Recipe",
    "RecipeChunk",
    "RecipeCounts",
    "RecipeManifest",
    "RecipeRows",
    "RecipeValidationError",
    "SeedDeclaration",
    "StrataTable",
    "StreamRecord",
    "chunk_events",
    "draw_ids",
]

RecipeValidationError = TableError
"""The error every recipe rule raises: a ``ValueError`` whose ``code`` attribute names the violated rule."""

_SHA256 = re.compile(r"[0-9a-f]{64}\Z")
SECONDARY_TOKEN_PATTERN = re.compile(r"[0-9a-f]{64}#[0-9]+\Z")
"""A secondary source's content token ``{64 lower-case hexadecimal characters}#{occurrence}``: the key of its
pattern summaries in ``Recipe.secondary_patterns``."""
_PERCENTILE_FLOOR = 1e-12
"""The epistemic percentile clamp ``[1e-12, 1 - 1e-12]`` of ``StochasticSimulationBase.ClampPercentile``."""
_SUM_TOLERANCE = 1e-9
"""Absolute tolerance on weight sums that the contract requires to equal one or a stratum mass."""
_EVENT_ID_CONTEXT = EVENT_ID_CONTEXT
"""The context string of the event-manifest ``event_id`` (contracts Section 10), which ``draw_id`` keeps."""


def _fail(code: str, message: str) -> None:
    """Raise the recipe error for one violated rule."""
    raise RecipeValidationError(code, message)


_RETIRED_LAYOUT_MESSAGE = ("The cc-per-event layout is retired: a cloud-compute run decides the whole recipe once at "
                           "one master seed and gives each event job its rows (decide once and slice, "
                           "stochastics.recipe.slices).")
"""The refusal of every retired per-event identifier (code ``retired-layout``)."""


def _refuse_retired(seeds: Any, configuration: Any) -> None:
    """Refuse a manifest of the retired per-event layout: its layout, cloud-compute seeds or ``cc_event`` record."""
    if isinstance(seeds, Mapping) and (seeds.get("stream_layout") in RETIRED_STREAM_LAYOUTS
                                       or seeds.get("cc_seeds") is not None):
        _fail("retired-layout", _RETIRED_LAYOUT_MESSAGE)
    if isinstance(configuration, Mapping) and "cc_event" in configuration:
        _fail("retired-layout", _RETIRED_LAYOUT_MESSAGE)


def _json_value(value: Any, name: str) -> Any:
    """Return a canonical-JSON round trip of ``value``, so a stored document never aliases a caller's object."""
    try:
        return json.loads(canonical_json_bytes(value).decode("utf-8"))
    except (TypeError, ValueError) as error:
        raise RecipeValidationError("manifest-json", f"{name} is not canonical-JSON compatible: {error}") from error


# -- the manifest ------------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class GridDeclaration:
    """The model grid the decisions were made on (the model grid declaration of the recipe design).

    Parameters
    ----------
    time_step_hours : float
        The routing step, in hours.
    window_steps : int
        The event window length in steps.
    critical_duration_hours : float
        The critical duration D_c, an integral multiple of the step.
    antecedent_offset_steps : int
        The storm offset within the window (0 for the frequency designs).
    anchor_year : int
        The calendar year of event windows (2001 in the frequency designs).
    anchor_day_of_month : int
        The day of month of event windows (15 by default).
    unit_system : str
        ``"USCustomary"`` or ``"Metric"``.

    Raises
    ------
    RecipeValidationError
        If a field is out of its domain (code ``grid``).
    """

    time_step_hours: float
    window_steps: int
    critical_duration_hours: float
    antecedent_offset_steps: int = 0
    anchor_year: int = 2001
    anchor_day_of_month: int = 15
    unit_system: str = "USCustomary"

    def __post_init__(self) -> None:
        """Check every field."""
        step = float(self.time_step_hours)
        duration = float(self.critical_duration_hours)
        if not (math.isfinite(step) and step > 0):
            _fail("grid", f"time_step_hours must be finite and positive; got {self.time_step_hours!r}.")
        if not isinstance(self.window_steps, int) or self.window_steps < 1:
            _fail("grid", f"window_steps must be a positive integer; got {self.window_steps!r}.")
        # The window-step convention: the ratio within 1e-6 relative of a whole step count of at least one
        # (round is .NET Math.Round, to even at the midpoint).
        exact = duration / step if math.isfinite(duration) else math.nan
        if not (math.isfinite(duration) and duration > 0) or not math.isfinite(exact) or round(exact) < 1 \
                or abs(exact - round(exact)) > 1e-6 * max(1.0, exact):
            _fail("grid", f"critical_duration_hours must be a positive integral multiple of the step; got "
                          f"{self.critical_duration_hours!r} at a {self.time_step_hours!r} h step.")
        if round(exact) > self.window_steps:
            _fail("grid", "critical_duration_hours exceeds the event window.")
        if not isinstance(self.antecedent_offset_steps, int) or not 0 <= self.antecedent_offset_steps < self.window_steps:
            _fail("grid", f"antecedent_offset_steps must lie in [0, window_steps); got {self.antecedent_offset_steps!r}.")
        if not isinstance(self.anchor_year, int) or not 1 <= self.anchor_year <= 9999:
            _fail("grid", f"anchor_year must be a calendar year; got {self.anchor_year!r}.")
        if not isinstance(self.anchor_day_of_month, int) or not 1 <= self.anchor_day_of_month <= 28:
            _fail("grid", f"anchor_day_of_month must lie in [1, 28]; got {self.anchor_day_of_month!r}.")
        if self.unit_system not in UNIT_SYSTEMS:
            _fail("grid", f"unit_system must be one of {UNIT_SYSTEMS}; got {self.unit_system!r}.")
        object.__setattr__(self, "time_step_hours", step)
        object.__setattr__(self, "critical_duration_hours", duration)

    @property
    def critical_steps(self) -> int:
        """The critical duration in steps: ``critical_duration_hours / time_step_hours`` rounded to the nearest whole."""
        return round(self.critical_duration_hours / self.time_step_hours)

    def _fields(self) -> dict[str, Any]:
        """Return the declared fields without the fingerprint."""
        return {"time_step_hours": self.time_step_hours, "window_steps": self.window_steps,
                "critical_duration_hours": self.critical_duration_hours,
                "antecedent_offset_steps": self.antecedent_offset_steps, "anchor_year": self.anchor_year,
                "anchor_day_of_month": self.anchor_day_of_month, "unit_system": self.unit_system}

    @property
    def fingerprint(self) -> str:
        """The SHA-256 of the canonical JSON of the declared fields (the ``grid_fingerprint``)."""
        return sha256_hex(canonical_json_bytes(self._fields()))

    @property
    def depth_unit(self) -> str:
        """The depth unit of the unit system, ``"in"`` or ``"mm"``."""
        return "in" if self.unit_system == "USCustomary" else "mm"

    def to_document(self) -> dict[str, Any]:
        """Return the JSON document of the declaration, including ``grid_fingerprint``.

        Returns
        -------
        dict
            The declared fields and the fingerprint.
        """
        document = self._fields()
        document["grid_fingerprint"] = self.fingerprint
        return document

    @classmethod
    def from_document(cls, document: Mapping[str, Any]) -> GridDeclaration:
        """Rebuild a declaration from its JSON document, checking the recorded fingerprint.

        Parameters
        ----------
        document : collections.abc.Mapping
            A document from ``to_document``.

        Returns
        -------
        GridDeclaration
            The declaration.

        Raises
        ------
        RecipeValidationError
            If a field is missing or invalid, or the fingerprint does not match (code ``grid``).
        """
        try:
            grid = cls(time_step_hours=document["time_step_hours"], window_steps=document["window_steps"],
                       critical_duration_hours=document["critical_duration_hours"],
                       antecedent_offset_steps=document["antecedent_offset_steps"],
                       anchor_year=document["anchor_year"], anchor_day_of_month=document["anchor_day_of_month"],
                       unit_system=document["unit_system"])
        except KeyError as error:
            raise RecipeValidationError("grid", f"The grid declaration lacks {error.args[0]!r}.") from error
        recorded = document.get("grid_fingerprint")
        if recorded is not None and recorded != grid.fingerprint:
            _fail("grid", "The recorded grid_fingerprint does not match the declared fields.")
        return grid


@dataclass(frozen=True)
class RecipeCounts:
    """The sizes of a recipe.

    Parameters
    ----------
    realizations : int
        R, the number of realizations (1 in ``PointEstimate`` and ``Predictive``).
    events_per_realization : int
        E, the number of events in each realization.
    strata : int
        K, the number of strata (0 when unstratified).
    events_per_stratum : int or None
        M, the events in each stratum when constant.
    synthetic_years : int or None
        The synthetic years of annual and chain structures.

    Raises
    ------
    RecipeValidationError
        If a count is out of its domain (code ``counts``).
    """

    realizations: int
    events_per_realization: int
    strata: int = 0
    events_per_stratum: int | None = None
    synthetic_years: int | None = None

    def __post_init__(self) -> None:
        """Check every count."""
        for name in ("realizations", "events_per_realization"):
            value = getattr(self, name)
            if not isinstance(value, int) or isinstance(value, bool) or value < 1:
                _fail("counts", f"{name} must be a positive integer; got {value!r}.")
        if not isinstance(self.strata, int) or self.strata < 0:
            _fail("counts", f"strata must be a non-negative integer; got {self.strata!r}.")
        for name in ("events_per_stratum", "synthetic_years"):
            value = getattr(self, name)
            if value is not None and (not isinstance(value, int) or isinstance(value, bool) or value < 0):
                _fail("counts", f"{name} must be a non-negative integer or None; got {value!r}.")
        if self.realizations * self.events_per_realization >= 2 ** 63:
            _fail("counts", "R times E exceeds the int64 event index.")

    def to_document(self) -> dict[str, Any]:
        """Return the JSON document of the counts.

        Returns
        -------
        dict
            The five counts.
        """
        return {"realizations": self.realizations, "events_per_realization": self.events_per_realization,
                "strata": self.strata, "events_per_stratum": self.events_per_stratum,
                "synthetic_years": self.synthetic_years}


@dataclass(frozen=True)
class SeedDeclaration:
    """The seeds of a recipe and the layout their streams were drawn in.

    Every stream of a recipe derives from its one master seed. The document keeps a ``cc_seeds`` field, always
    null: the retired per-event layout wrote seeds there, and keeping the field keeps every fingerprint unchanged.

    Parameters
    ----------
    stream_layout : str
        One of ``STREAM_LAYOUTS``.
    master_seed : int
        The master seed in ``[0, 2**31)``.

    Raises
    ------
    RecipeValidationError
        If the layout is retired (code ``retired-layout``) or unknown, or the master seed is missing or out of range
        (code ``seeds``).
    """

    stream_layout: str
    master_seed: int | None = None

    def __post_init__(self) -> None:
        """Check the layout and the seed."""
        if self.stream_layout in RETIRED_STREAM_LAYOUTS:
            _fail("retired-layout", _RETIRED_LAYOUT_MESSAGE)
        if self.stream_layout not in STREAM_LAYOUTS:
            _fail("seeds", f"stream_layout must be one of {STREAM_LAYOUTS}; got {self.stream_layout!r}.")
        if self.master_seed is None:
            _fail("seeds", f"The {self.stream_layout} layout requires master_seed.")
        if not isinstance(self.master_seed, int) or not 0 <= self.master_seed < 2 ** 31:
            _fail("seeds", f"master_seed must be an integer in [0, 2**31); got {self.master_seed!r}.")

    @property
    def cc_seeds(self) -> None:
        """Always None: the retired per-event layout's seeds field, kept for the readers that check it is absent."""
        return None

    def to_document(self) -> dict[str, Any]:
        """Return the JSON document of the seeds.

        Returns
        -------
        dict
            ``master_seed``, ``cc_seeds`` (null) and ``stream_layout``.
        """
        return {"master_seed": self.master_seed, "cc_seeds": None, "stream_layout": self.stream_layout}


@dataclass(frozen=True)
class StreamRecord:
    """One random stream a recipe used.

    Parameters
    ----------
    name : str
        The stream name passed to ``derive_seed`` (for example ``"Magnitude"`` or ``"StartingPool:<token>#0"``).
    layout : str
        One of ``STREAM_LAYOUTS``.
    consumer : str
        The decision or slot the stream feeds.

    Raises
    ------
    RecipeValidationError
        If a field is empty or the layout unknown (code ``streams``).
    """

    name: str
    layout: str
    consumer: str

    def __post_init__(self) -> None:
        """Check the fields."""
        if not isinstance(self.name, str) or not self.name or not isinstance(self.consumer, str):
            _fail("streams", f"A stream needs a non-empty name and a consumer; got {self!r}.")
        if self.layout not in STREAM_LAYOUTS:
            _fail("streams", f"Stream {self.name!r} has layout {self.layout!r}; expected one of {STREAM_LAYOUTS}.")

    def to_document(self) -> dict[str, str]:
        """Return the JSON document of the stream.

        Returns
        -------
        dict
            ``name``, ``layout`` and ``consumer``.
        """
        return {"name": self.name, "layout": self.layout, "consumer": self.consumer}


@dataclass(frozen=True)
class ChunkRecord:
    """The manifest record of one written event chunk.

    Parameters
    ----------
    file : str
        The file name, ``events-<chunk>.parquet``.
    rows : int
        The rows of the chunk.
    realization_first : int
        The first realization the chunk holds.
    realization_last : int
        The last realization the chunk holds.
    content_sha256 : str
        The canonical content SHA-256 of the chunk (independent of the Parquet writer).
    sha256 : str
        The SHA-256 of the file bytes.
    """

    file: str
    rows: int
    realization_first: int
    realization_last: int
    content_sha256: str
    sha256: str

    def to_document(self) -> dict[str, Any]:
        """Return the JSON document of the record.

        Returns
        -------
        dict
            The six fields.
        """
        return {"file": self.file, "rows": self.rows, "realization_first": self.realization_first,
                "realization_last": self.realization_last, "content_sha256": self.content_sha256,
                "sha256": self.sha256}


@dataclass(frozen=True)
class MemberRecord:
    """The manifest record of one written side table.

    Parameters
    ----------
    file : str
        The file name, for example ``strata.parquet``.
    rows : int
        The rows of the table.
    content_sha256 : str
        The canonical content SHA-256 of the table.
    sha256 : str
        The SHA-256 of the file bytes.
    """

    file: str
    rows: int
    content_sha256: str
    sha256: str

    def to_document(self) -> dict[str, Any]:
        """Return the JSON document of the record.

        Returns
        -------
        dict
            The four fields.
        """
        return {"file": self.file, "rows": self.rows, "content_sha256": self.content_sha256, "sha256": self.sha256}


_FINGERPRINT_EXCLUDED = ("chunks", "members", "recipe_fingerprint")
"""Manifest fields the fingerprint excludes: the written files and the fingerprint itself."""


@dataclass(frozen=True)
class RecipeManifest:
    """The manifest of a recipe (``recipe.json``).

    Parameters
    ----------
    design : str
        One of ``DESIGNS``.
    mode : str
        One of ``MODES``.
    weight_scope : str
        One of the scopes ``DESIGN_WEIGHT_SCOPES`` admits for the design.
    normalization : str
        One of ``NORMALIZATIONS``.
    counts : RecipeCounts
        The sizes.
    grid : GridDeclaration
        The model grid.
    seeds : SeedDeclaration
        The seeds and their layout.
    generator : str
        The producing package, ``"stochastics"`` for this package's generators.
    generator_version : str
        The producing package's version.
    streams : tuple of StreamRecord, optional
        The streams the run used.
    configuration : collections.abc.Mapping, optional
        The generator's full configuration (canonical-JSON compatible).
    inputs : collections.abc.Mapping, optional
        Input fingerprints: ``grid_fingerprint``, ``unit_table_fingerprint``, ``pattern_table_sha256``,
        ``catalog_fingerprint``, ``record_fingerprints``, ``slot_table_sha256``, ``frequency_curve_content_hash``.
    annualization : collections.abc.Mapping or None, optional
        ``lambda_basin`` and ``basin_hit_probability`` (and optionally ``arrival_rate``) for storm transposition.
    numerics_version : str or None, optional
        The loaded RMC.Numerics assembly version.
    assembly : collections.abc.Mapping or None, optional
        The assembly block of a ``FullUncertainty`` recipe (contracts Section 30.6): ``level_grids``, one entry per
        recording target in the holder's target order, each ``{"target": <the holder's target identity, a
        non-empty JSON object>, "levels": <at least two finite, strictly increasing levels>}``. The levels are the
        common level grid every realization's level curve is assembled on. None (the default) records no block and
        leaves the fingerprint of an existing recipe unchanged.
    chunks : tuple of ChunkRecord, optional
        The written event chunks (filled by the writer).
    members : collections.abc.Mapping, optional
        Member name to ``MemberRecord`` of the written side tables (filled by the writer).

    Raises
    ------
    RecipeValidationError
        If a field is invalid or the fields are inconsistent (code ``manifest``, ``seeds``, ``counts`` or
        ``grid``).
    """

    design: str
    mode: str
    weight_scope: str
    normalization: str
    counts: RecipeCounts
    grid: GridDeclaration
    seeds: SeedDeclaration
    generator: str
    generator_version: str
    streams: tuple[StreamRecord, ...] = ()
    configuration: Mapping[str, Any] = field(default_factory=dict)
    inputs: Mapping[str, Any] = field(default_factory=dict)
    annualization: Mapping[str, Any] | None = None
    numerics_version: str | None = None
    assembly: Mapping[str, Any] | None = None
    chunks: tuple[ChunkRecord, ...] = ()
    members: Mapping[str, MemberRecord] = field(default_factory=dict)

    contract: ClassVar[str] = RECIPE_CONTRACT
    version: ClassVar[str] = RECIPE_VERSION

    def __post_init__(self) -> None:
        """Check the enumerations and their consistency, and freeze the JSON-valued fields."""
        if self.design not in DESIGNS:
            _fail("manifest", f"design must be one of {DESIGNS}; got {self.design!r}.")
        if self.mode not in MODES:
            _fail("manifest", f"mode must be one of {MODES}; got {self.mode!r}.")
        if self.weight_scope not in WEIGHT_SCOPES:
            _fail("manifest", f"weight_scope must be one of {WEIGHT_SCOPES}; got {self.weight_scope!r}.")
        if self.weight_scope not in DESIGN_WEIGHT_SCOPES[self.design]:
            _fail("manifest", f"Design {self.design!r} admits weight scopes {DESIGN_WEIGHT_SCOPES[self.design]}; "
                              f"got {self.weight_scope!r}.")
        if self.normalization not in NORMALIZATIONS:
            _fail("manifest", f"normalization must be one of {NORMALIZATIONS}; got {self.normalization!r}.")
        if not isinstance(self.counts, RecipeCounts) or not isinstance(self.grid, GridDeclaration) \
                or not isinstance(self.seeds, SeedDeclaration):
            _fail("manifest", "counts, grid and seeds must be RecipeCounts, GridDeclaration and SeedDeclaration.")
        if self.mode != "FullUncertainty" and self.counts.realizations != 1:
            _fail("counts", f"A {self.mode} recipe has one realization; got {self.counts.realizations}.")
        layout = self.seeds.stream_layout
        if layout == "stochastics-full-uncertainty-v1" and self.mode != "FullUncertainty":
            _fail("seeds", "The stochastics-full-uncertainty-v1 layout belongs to FullUncertainty recipes.")
        if layout == "stochastics-single-pass-v1" and self.mode == "FullUncertainty":
            _fail("seeds", "The stochastics-single-pass-v1 layout belongs to PointEstimate and Predictive recipes.")
        for name in ("generator", "generator_version"):
            if not isinstance(getattr(self, name), str) or not getattr(self, name):
                _fail("manifest", f"{name} must be a non-empty string.")
        if self.numerics_version is not None and not isinstance(self.numerics_version, str):
            _fail("manifest", "numerics_version must be a string or None.")
        streams = tuple(self.streams)
        if any(not isinstance(s, StreamRecord) for s in streams):
            _fail("manifest", "streams must hold StreamRecord values.")
        if len({s.name for s in streams}) != len(streams):
            _fail("streams", "Stream names must be unique.")
        object.__setattr__(self, "streams", streams)
        object.__setattr__(self, "configuration", MappingProxyType(_json_value(dict(self.configuration),
                                                                               "configuration")))
        _refuse_retired(None, self.configuration)
        if WATERSHED in self.configuration:
            check_watershed_block(self.configuration[WATERSHED])
        inputs = _json_value(dict(self.inputs), "inputs")
        if layout == "stochastics-plan-v1":
            from stochastics.sampling.plan import SamplingPlan
            if "sampling_plan" not in inputs:
                _fail("sampling-plan", "The plan layout requires its complete sampling_plan document.")
            plan = SamplingPlan.from_document(inputs["sampling_plan"]).to_document()
            if (plan["master_seed"] != self.seeds.master_seed or plan["ku"]["count"] != self.counts.realizations
                    or sum(plan["nv"]["counts"]) != self.counts.events_per_realization or self.mode == "Predictive"):
                _fail("sampling-plan", "The sampling plan differs from recipe counts, seed or supported mode.")
        elif "sampling_plan" in inputs:
            _fail("sampling-plan", "A sampling plan cannot be labeled as a legacy stream layout.")
        object.__setattr__(self, "inputs", MappingProxyType(inputs))
        if "per_event_seam" in inputs and not isinstance(inputs["per_event_seam"], bool):
            _fail("manifest", "inputs.per_event_seam must be a boolean.")
        if "grid_fingerprint" in inputs and inputs["grid_fingerprint"] != self.grid.fingerprint:
            _fail("manifest", "inputs.grid_fingerprint does not match the grid declaration.")
        if self.annualization is not None:
            annualization = _json_value(dict(self.annualization), "annualization")
            for key, value in annualization.items():
                if key not in ("lambda_basin", "basin_hit_probability", "arrival_rate"):
                    _fail("manifest", f"annualization holds an unknown entry {key!r}.")
                if not isinstance(value, (int, float)) or isinstance(value, bool) or not math.isfinite(value) \
                        or value < 0:
                    _fail("manifest", f"annualization.{key} must be a finite non-negative number; got {value!r}.")
            object.__setattr__(self, "annualization", MappingProxyType(annualization))
        if self.design.startswith("sst-") and (self.annualization is None or "lambda_basin" not in self.annualization
                                               and "arrival_rate" not in self.annualization):
            _fail("manifest", f"A {self.design} recipe needs annualization with lambda_basin or arrival_rate.")
        if self.assembly is not None:
            object.__setattr__(self, "assembly", _checked_assembly(self.assembly, self.mode))
        object.__setattr__(self, "chunks", tuple(self.chunks))
        object.__setattr__(self, "members", MappingProxyType(dict(self.members)))

    @property
    def level_grids(self) -> tuple[tuple[Mapping[str, Any], np.ndarray], ...] | None:
        """The recorded assembly level grids as ``(target, levels)`` pairs (read-only float64 levels), or None."""
        if self.assembly is None:
            return None
        pairs = []
        for entry in self.assembly["level_grids"]:
            levels = np.array(entry["levels"], dtype=np.float64)
            levels.flags.writeable = False
            pairs.append((entry["target"], levels))
        return tuple(pairs)

    def _decision_document(self) -> dict[str, Any]:
        """Return the fields the fingerprint covers."""
        return {
            "contract": self.contract, "version": self.version, "design": self.design, "mode": self.mode,
            "weight_scope": self.weight_scope, "normalization": self.normalization,
            "counts": self.counts.to_document(), "grid": self.grid.to_document(), "seeds": self.seeds.to_document(),
            "streams": [s.to_document() for s in self.streams], "configuration": dict(self.configuration),
            "inputs": dict(self.inputs),
            "annualization": None if self.annualization is None else dict(self.annualization),
            "generator": self.generator, "generator_version": self.generator_version,
            "numerics_version": self.numerics_version,
        } | ({} if self.assembly is None else {"assembly": _thawed(self.assembly)})

    @property
    def fingerprint(self) -> str:
        """The SHA-256 of the canonical JSON of every field except ``chunks``, ``members`` and itself.

        An absent assembly block is absent from the hashed document, so recipes without one keep their
        fingerprints.
        """
        return sha256_hex(canonical_json_bytes(self._decision_document()))

    def to_document(self) -> dict[str, Any]:
        """Return the full JSON document written as ``recipe.json``.

        Returns
        -------
        dict
            The decision fields, ``chunks``, ``members`` and ``recipe_fingerprint``.
        """
        document = self._decision_document()
        document["chunks"] = [c.to_document() for c in self.chunks]
        document["members"] = {name: record.to_document() for name, record in sorted(self.members.items())}
        document["recipe_fingerprint"] = self.fingerprint
        return document

    def to_json_bytes(self) -> bytes:
        """Return ``recipe.json``: the canonical JSON of ``to_document`` (contracts Section 0).

        Returns
        -------
        bytes
            The UTF-8 canonical JSON text, without a trailing newline.
        """
        return canonical_json_bytes(self.to_document())

    @classmethod
    def from_document(cls, document: Mapping[str, Any]) -> RecipeManifest:
        """Rebuild a manifest from its JSON document, checking the contract, the version and the fingerprint.

        Unknown fields are ignored (contracts Section 0).

        Parameters
        ----------
        document : collections.abc.Mapping
            A parsed ``recipe.json``.

        Returns
        -------
        RecipeManifest
            The manifest.

        Raises
        ------
        RecipeValidationError
            If the contract or major version is not this one (code ``contract``), a field is missing or invalid,
            or the recorded fingerprint does not match (code ``fingerprint``).
        """
        if document.get("contract") != RECIPE_CONTRACT:
            _fail("contract", f"The manifest names contract {document.get('contract')!r}; expected "
                              f"{RECIPE_CONTRACT!r}.")
        if str(document.get("version", "")).split(".")[0] != RECIPE_VERSION.split(".")[0]:
            _fail("contract", f"The manifest names version {document.get('version')!r}; this reader accepts major "
                              f"version {RECIPE_VERSION.split('.')[0]}.")
        try:
            counts = RecipeCounts(**{k: document["counts"][k] for k in (
                "realizations", "events_per_realization", "strata", "events_per_stratum", "synthetic_years")})
            seeds_doc = document["seeds"]
            _refuse_retired(seeds_doc, document["configuration"])
            manifest = cls(
                design=document["design"], mode=document["mode"], weight_scope=document["weight_scope"],
                normalization=document["normalization"], counts=counts,
                grid=GridDeclaration.from_document(document["grid"]),
                seeds=SeedDeclaration(stream_layout=seeds_doc["stream_layout"], master_seed=seeds_doc["master_seed"]),
                generator=document["generator"], generator_version=document["generator_version"],
                streams=tuple(StreamRecord(s["name"], s["layout"], s["consumer"]) for s in document["streams"]),
                configuration=document["configuration"], inputs=document["inputs"],
                annualization=document["annualization"], numerics_version=document["numerics_version"],
                assembly=document.get("assembly"),
                chunks=tuple(ChunkRecord(**{k: c[k] for k in ("file", "rows", "realization_first",
                                                              "realization_last", "content_sha256", "sha256")})
                             for c in document["chunks"]),
                members={name: MemberRecord(**{k: m[k] for k in ("file", "rows", "content_sha256", "sha256")})
                         for name, m in document["members"].items()},
            )
        except KeyError as error:
            raise RecipeValidationError("manifest", f"The manifest lacks {error.args[0]!r}.") from error
        except TypeError as error:
            raise RecipeValidationError("manifest", f"The manifest is malformed: {error}") from error
        if document.get("recipe_fingerprint") != manifest.fingerprint:
            _fail("fingerprint", "The recorded recipe_fingerprint does not match the manifest's decision fields.")
        return manifest

    def with_files(self, chunks: Sequence[ChunkRecord], members: Mapping[str, MemberRecord]) -> RecipeManifest:
        """Return a copy recording written files; the fingerprint is unchanged.

        Parameters
        ----------
        chunks : collections.abc.Sequence
            The chunk records.
        members : collections.abc.Mapping
            The side-table records.

        Returns
        -------
        RecipeManifest
            The manifest with ``chunks`` and ``members`` replaced.
        """
        return replace(self, chunks=tuple(chunks), members=dict(members))


def _thawed(value: Any) -> Any:
    """Return a plain JSON copy of a frozen document (mappings to dicts, tuples to lists)."""
    if isinstance(value, Mapping):
        return {key: _thawed(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_thawed(item) for item in value]
    return value


def _checked_assembly(assembly: Any, mode: str) -> Mapping[str, Any]:
    """Check the assembly block (contracts Section 30.6) and return it frozen.

    The block belongs to ``FullUncertainty`` recipes: a single-pass assembly places its levels from the routed
    outcomes themselves, so it never needs supplied grids. Every check raises code ``assembly``.
    """
    if not isinstance(assembly, Mapping):
        _fail("assembly", "assembly must be a JSON object.")
    if mode != "FullUncertainty":
        _fail("assembly", f"The assembly block belongs to FullUncertainty recipes; a {mode} recipe places its levels "
                          "from its own routed outcomes.")
    document = _json_value(dict(assembly), "assembly")
    unknown = sorted(set(document) - {"level_grids"})
    if unknown:
        _fail("assembly", f"assembly holds unknown entries {unknown}.")
    grids = document.get("level_grids")
    if not isinstance(grids, list) or not grids:
        _fail("assembly", "assembly.level_grids must be a non-empty list, one entry per recording target.")
    for index, entry in enumerate(grids):
        if not isinstance(entry, dict) or set(entry) != {"target", "levels"}:
            _fail("assembly", f"assembly.level_grids[{index}] must hold exactly 'target' and 'levels'.")
        if not isinstance(entry["target"], dict) or not entry["target"]:
            _fail("assembly", f"assembly.level_grids[{index}].target must be a non-empty JSON object.")
        levels = entry["levels"]
        if not isinstance(levels, list) or len(levels) < 2 or any(
                not isinstance(v, (int, float)) or isinstance(v, bool) or not math.isfinite(v) for v in levels):
            _fail("assembly", f"assembly.level_grids[{index}].levels must hold at least two finite numbers.")
        values = [float(v) for v in levels]
        if any(not b > a for a, b in zip(values, values[1:])):
            _fail("assembly", f"assembly.level_grids[{index}].levels must be strictly increasing.")
        entry["levels"] = values
    targets = [canonical_json_bytes(entry["target"]) for entry in grids]
    if len(set(targets)) != len(targets):
        _fail("assembly", "assembly.level_grids names a target more than once.")
    return MappingProxyType(document)


# -- tables --------------------------------------------------------------------------------------------------------

def _resolve_spec(name: str, fixed: Mapping[str, ColumnSpec], prefixes: Sequence[ColumnSpec]) -> ColumnSpec | None:
    """Return the schema entry of a column name: an exact fixed column or the longest matching prefix family."""
    if name in fixed:
        return fixed[name]
    matches = [spec for spec in prefixes if name.startswith(spec.name) and len(name) > len(spec.name)]
    return max(matches, key=lambda spec: len(spec.name)) if matches else None


@dataclass(frozen=True, eq=False)
class _Table:
    """A frozen struct of read-only column arrays with a fixed schema and optional named column families."""

    columns: Mapping[str, np.ndarray]

    MEMBER: ClassVar[str] = ""
    FIXED: ClassVar[tuple[ColumnSpec, ...]] = ()
    OPTIONAL: ClassVar[tuple[ColumnSpec, ...]] = ()
    PREFIXES: ClassVar[tuple[ColumnSpec, ...]] = ()

    def __post_init__(self) -> None:
        """Coerce every column to its kind, order the columns canonically and check the table's own rules."""
        fixed = {spec.name: spec for spec in self.FIXED + self.OPTIONAL}
        given = dict(self.columns)
        missing = [spec.name for spec in self.FIXED if spec.name not in given]
        if missing:
            _fail("column-missing", f"The {self.MEMBER} table lacks the columns {missing}.")
        coerced: dict[str, np.ndarray] = {}
        kinds: dict[str, str] = {}
        for name, values in given.items():
            spec = _resolve_spec(name, fixed, self.PREFIXES)
            if spec is None:
                _fail("column-unknown", f"The {self.MEMBER} table has no column {name!r} in contract "
                                        f"{RECIPE_CONTRACT} {RECIPE_VERSION}.")
            coerced[name] = coerce(values, spec, name)
            kinds[name] = spec.kind
        lengths = {len(array) for array in coerced.values()}
        if len(lengths) > 1:
            _fail("column-length", f"The {self.MEMBER} table's columns have different lengths {sorted(lengths)}.")
        order = [spec.name for spec in self.FIXED + self.OPTIONAL if spec.name in coerced]
        order += sorted(name for name in coerced if name not in fixed)
        object.__setattr__(self, "columns", MappingProxyType({name: coerced[name] for name in order}))
        object.__setattr__(self, "_kinds", MappingProxyType({name: kinds[name] for name in order}))
        self._check()

    def _check(self) -> None:
        """Check the table's own value rules (overridden per table)."""

    @property
    def rows(self) -> int:
        """The number of rows."""
        return len(next(iter(self.columns.values()))) if self.columns else 0

    def __len__(self) -> int:
        """Return the number of rows."""
        return self.rows

    @property
    def names(self) -> tuple[str, ...]:
        """The column names in canonical order."""
        return tuple(self.columns)

    @property
    def kinds(self) -> Mapping[str, str]:
        """Column name to column kind."""
        return self._kinds  # type: ignore[attr-defined]

    def __getitem__(self, name: str) -> np.ndarray:
        """Return one column."""
        return self.columns[name]

    def __contains__(self, name: object) -> bool:
        """Return whether a column is present."""
        return name in self.columns

    @property
    def content_sha256(self) -> str:
        """The canonical content SHA-256 of the table, independent of the Parquet writer."""
        return table_sha256(self.MEMBER, self.columns, self.kinds, self.names, self.rows)

    def equals(self, other: object) -> bool:
        """Return whether another table of the same class holds bit-identical content.

        Parameters
        ----------
        other : object
            The table to compare.

        Returns
        -------
        bool
            True when the classes and the content hashes are equal.
        """
        return type(other) is type(self) and other.content_sha256 == self.content_sha256  # type: ignore[union-attr]

    def take(self, rows: np.ndarray) -> _Table:
        """Return a table of the same class holding the given rows.

        Parameters
        ----------
        rows : numpy.ndarray
            Row indices or a boolean mask.

        Returns
        -------
        _Table
            The selected rows.
        """
        return type(self)({name: values[rows] for name, values in self.columns.items()})

    @classmethod
    def empty(cls, extra: Iterable[str] = ()) -> _Table:
        """Return a table with no rows and the fixed columns.

        Parameters
        ----------
        extra : collections.abc.Iterable of str, optional
            Additional optional or family columns to include.

        Returns
        -------
        _Table
            The empty table.
        """
        fixed = {spec.name: spec for spec in cls.FIXED + cls.OPTIONAL}
        columns: dict[str, Any] = {}
        for name in [spec.name for spec in cls.FIXED] + list(extra):
            spec = _resolve_spec(name, fixed, cls.PREFIXES)
            if spec is None:
                _fail("column-unknown", f"The {cls.MEMBER} table has no column {name!r}.")
            columns[name] = _empty_values(spec.kind)
        return cls(columns)


def _empty_values(kind: str) -> np.ndarray:
    """Return a zero-length column of a kind."""
    if kind in ("float64x12", "boolx12"):
        return np.zeros((0, 12), dtype=np.float64 if kind == "float64x12" else bool)
    if kind in ("string", "string?", "binary?", "list<int32>", "list<float64>"):
        return np.empty(0, dtype=object)
    return np.zeros(0, dtype={"int8": np.int8, "int32": np.int32, "int64": np.int64, "float64": np.float64}[kind])


def _require(condition: Any, code: str, message: str) -> None:
    """Raise unless a condition (a bool or a boolean array reduced with ``all``) holds."""
    if not bool(np.all(condition)):
        _fail(code, message)


def _first_bad(mask: np.ndarray) -> int:
    """Return the first row where a boolean array is False."""
    return int(np.flatnonzero(~mask)[0])


def _check_domain(table: str, name: str, ok: np.ndarray) -> None:
    """Raise naming the first row whose value is outside its domain."""
    if not bool(np.all(ok)):
        _fail("column-domain", f"Column {name!r} of the {table} table is out of its domain at row {_first_bad(ok)}.")


def _check_slot_value(table: str, name: str, values: np.ndarray, routed: np.ndarray | None = None) -> None:
    """Check a model-held slot column against its prefix's domain."""
    if name.startswith("u__"):
        ok = (values > 0.0) & (values < 1.0)
    elif name.startswith("seed__"):
        ok = values >= 1
    elif name.startswith("pct__"):
        ok = (values >= _PERCENTILE_FLOOR) & (values <= 1.0 - _PERCENTILE_FLOOR)
    elif name.startswith(("ic__", "pool__")):
        ok = np.isfinite(values) | np.isnan(values)  # NaN supplies nothing: the holder runs its configured value
    else:
        ok = values >= 0
    _check_domain(table, name, ok)


class RecipeChunk(_Table):
    """One chunk of event rows (``events-<chunk>.parquet``): the core columns plus the design's column groups.

    Rows are ordered by strictly increasing ``event_index``. Column names outside the contract are refused;
    a reader drops them before construction (contracts Section 0).

    Parameters
    ----------
    columns : collections.abc.Mapping
        Column name to array: every column of ``CORE_COLUMNS``, any of the group columns and
        ``EVENT_CADENCE_KU_COLUMNS``, and family columns named by ``EVENT_PREFIX_COLUMNS``.

    Raises
    ------
    RecipeValidationError
        If a column is missing, unknown, of the wrong kind or out of its domain, or the rows are not ordered.
    """

    MEMBER = "events"
    FIXED = CORE_COLUMNS
    OPTIONAL = tuple(spec for group in EVENT_GROUP_COLUMNS.values() for spec in group) + EVENT_CADENCE_KU_COLUMNS
    PREFIXES = EVENT_PREFIX_COLUMNS

    def _check(self) -> None:
        """Check the event rules: ordering, status, weights, months, identities, group and family domains."""
        c = self.columns
        t = self.MEMBER
        index = c["event_index"]
        _require(len(index) < 2 or bool(np.all(np.diff(index) > 0)), "event-order",
                 "Event rows must be ordered by strictly increasing event_index.")
        _check_domain(t, "event_index", index >= 0)
        _check_domain(t, "realization_id", c["realization_id"] >= 0)
        _check_domain(t, "event_in_realization", c["event_in_realization"] >= 0)
        _check_domain(t, "stratum_id", c["stratum_id"] >= -1)
        status = c["status"]
        _check_domain(t, "status", (status >= 0) & (status <= 3))
        weight = c["weight"]
        _check_domain(t, "weight", np.isfinite(weight) & (weight >= 0.0))
        _require(np.all(weight[status == EventStatus.ZERO_MASS] == 0.0), "zero-mass-weight",
                 "Rows with status 3 (zero mass) must carry weight 0.")
        _check_domain(t, "log_weight", np.isfinite(c["log_weight"]))
        routed = status == EventStatus.ROUTE
        month = c["month"]
        _check_domain(t, "month", np.where(routed, (month >= 1) & (month <= 12), (month >= 0) & (month <= 12)))
        start = c["event_start"]
        _check_domain(t, "event_start", (start >= 0) & ((month != 0) | (start == 0)))
        _check_domain(t, "year_id", c["year_id"] >= -1)
        _check_domain(t, "block_id", c["block_id"] >= -1)
        draws = c["draw_id"]
        bad = [i for i, value in enumerate(draws.tolist()) if value is not None and not _SHA256.match(value)]
        _require(not bad, "column-domain", f"Column 'draw_id' must hold 64 lower-case hexadecimal characters or "
                                           f"null; row {bad[0] if bad else -1} does not.")
        for name in ("nonexceedance",):
            if name in c:
                values = c[name]
                _check_domain(t, name, np.isnan(values) | ((values >= 0.0) & (values <= 1.0)))
        for name in ("magnitude", "target", "scale_factor", "basin_average_depth", "multiplier", "raw_weight"):
            if name in c:
                values = c[name]
                _check_domain(t, name, ~routed | (np.isfinite(values) & (values >= 0.0)))
        if "areal_factor" in c:
            _check_domain(t, "areal_factor", ~routed | (np.isfinite(c["areal_factor"]) & (c["areal_factor"] > 0.0)))
        for name in ("pattern_id", "storm_index", "placement_index", "pair_index", "basin_file", "parameter_set"):
            if name in c:
                _check_domain(t, name, np.where(routed, c[name] >= 0, c[name] >= -1))
        for name in ("curve_row", "multiplicities_ref"):
            if name in c:
                _check_domain(t, name, c[name] >= -1)
        for name in ("driver_date", "resampled_date", "temperature_date"):
            if name in c:
                _check_domain(t, name, (c[name] >= -1) & (c[name] <= _MAX_TICKS))
        if "driver_position" in c:
            _check_domain(t, "driver_position", c["driver_position"] >= -1)
        if "driver_source" in c:
            _check_domain(t, "driver_source", (c["driver_source"] >= 0) & (c["driver_source"] <= 3))
        if "ku_group" in c:
            _check_domain(t, "ku_group", c["ku_group"] >= 0)
        if "rate_scale" in c:
            _check_domain(t, "rate_scale", np.isfinite(c["rate_scale"]) & (c["rate_scale"] >= 0.0))
        if "lambda_basin" in c:
            _check_domain(t, "lambda_basin", np.isnan(c["lambda_basin"]) | (c["lambda_basin"] >= 0.0))
        if "seasonality" in c:
            _check_domain(t, "seasonality", np.all(np.isfinite(c["seasonality"]) & (c["seasonality"] >= 0.0), axis=1))
        for name, values in c.items():
            if name.startswith(("chain__", "variant__")):
                _check_domain(t, name, values >= -1)
            elif name.startswith("fragility_location__"):
                _check_domain(t, name, values >= 0)
            elif name.startswith("pattern_id__"):
                _check_domain(t, name, np.where(routed, values >= 0, values >= -1))
            elif name.startswith("u2__"):
                _check_domain(t, name, ~routed | ((values > 0.0) & (values < 1.0)))
            elif name.startswith(("target__", "scale_factor__")):
                _check_domain(t, name, ~routed | (np.isfinite(values) & (values >= 0.0)))
            elif name.startswith(tuple(SLOT_PREFIXES)):
                _check_slot_value(t, name, values)

    @property
    def realization_range(self) -> tuple[int, int]:
        """The first and last realization the chunk holds ((-1, -1) when empty)."""
        ids = self.columns["realization_id"]
        return (int(ids.min()), int(ids.max())) if len(ids) else (-1, -1)

    @classmethod
    def concatenate(cls, chunks: Sequence[RecipeChunk]) -> RecipeChunk:
        """Concatenate chunks with equal column sets into one chunk.

        Parameters
        ----------
        chunks : collections.abc.Sequence of RecipeChunk
            The chunks, in event order.

        Returns
        -------
        RecipeChunk
            One chunk holding every row.

        Raises
        ------
        RecipeValidationError
            If the chunks carry different columns (code ``chunk-columns``) or their rows interleave.
        """
        if not chunks:
            _fail("chunk-columns", "There are no chunks to concatenate.")
        names = chunks[0].names
        for chunk in chunks[1:]:
            if chunk.names != names:
                _fail("chunk-columns", "Every chunk of a recipe carries the same columns.")
        return cls({name: np.concatenate([chunk.columns[name] for chunk in chunks]) for name in names})


class RealizationTable(_Table):
    """The realization-scoped values (``realizations.parquet``): one row per realization.

    Parameters
    ----------
    columns : collections.abc.Mapping
        Every column of ``REALIZATION_COLUMNS`` and family columns of ``REALIZATION_PREFIX_COLUMNS``.

    Raises
    ------
    RecipeValidationError
        If a column is missing, unknown, of the wrong kind or out of its domain, or the ids are not increasing.
    """

    MEMBER = "realizations"
    FIXED = REALIZATION_COLUMNS
    PREFIXES = REALIZATION_PREFIX_COLUMNS

    def _check(self) -> None:
        """Check the realization rules."""
        c = self.columns
        t = self.MEMBER
        ids = c["realization_id"]
        _require(len(ids) < 2 or bool(np.all(np.diff(ids) > 0)), "realization-order",
                 "Realization rows must be ordered by strictly increasing realization_id.")
        _check_domain(t, "realization_id", ids >= 0)
        _check_domain(t, "curve_row", c["curve_row"] >= -1)
        _check_domain(t, "areal_factor", np.isfinite(c["areal_factor"]) & (c["areal_factor"] > 0.0))
        _check_domain(t, "seasonality", np.all(np.isfinite(c["seasonality"]) & (c["seasonality"] >= 0.0), axis=1))
        _check_domain(t, "rate_scale", np.isfinite(c["rate_scale"]) & (c["rate_scale"] >= 0.0))
        _check_domain(t, "lambda_basin", np.isnan(c["lambda_basin"]) | (c["lambda_basin"] >= 0.0))
        _check_domain(t, "multiplicities_ref", c["multiplicities_ref"] >= -1)
        for name, values in c.items():
            if name.startswith("variant__"):
                _check_domain(t, name, values >= -1)
            elif name.startswith(("pct__", "row__")):
                _check_slot_value(t, name, values)

    @classmethod
    def single(cls, *, areal_factor: float = 1.0, seasonality: Sequence[float] | None = None,
               lambda_basin: float = math.nan, curve_row: int = -1, rate_scale: float = 1.0) -> RealizationTable:
        """Return the one provenance row of a single-pass recipe.

        Parameters
        ----------
        areal_factor : float, default 1.0
            The run's areal reduction factor.
        seasonality : collections.abc.Sequence of float, optional
            The monthly PMF (twelve zeros when not recorded).
        lambda_basin : float, default nan
            The annualizing rate (storm transposition).
        curve_row : int, default -1
            The frequency-curve ensemble row (-1 for a certain curve).
        rate_scale : float, default 1.0
            The catalog bootstrap rate scale.

        Returns
        -------
        RealizationTable
            A one-row table for realization 0.
        """
        months = np.zeros((1, 12)) if seasonality is None else np.asarray(seasonality, dtype=np.float64).reshape(1, 12)
        return cls({"realization_id": np.array([0], dtype=np.int32), "curve_row": np.array([curve_row], np.int32),
                    "areal_factor": np.array([areal_factor]), "seasonality": months,
                    "rate_scale": np.array([rate_scale]), "lambda_basin": np.array([lambda_basin]),
                    "multiplicities_ref": np.array([-1], dtype=np.int64)})


class StrataTable(_Table):
    """The stratum masses and event counts (``strata.parquet``): one row per (realization, stratum).

    Parameters
    ----------
    columns : collections.abc.Mapping
        Every column of ``STRATA_COLUMNS``.

    Raises
    ------
    RecipeValidationError
        If a column is missing, of the wrong kind or out of its domain, or the rows are not ordered.
    """

    MEMBER = "strata"
    FIXED = STRATA_COLUMNS

    def _check(self) -> None:
        """Check the strata rules: ordering by (realization, stratum), finite non-negative masses."""
        c = self.columns
        key = c["realization_id"].astype(np.int64) * (2 ** 31) + c["stratum_id"].astype(np.int64)
        _require(len(key) < 2 or bool(np.all(np.diff(key) > 0)), "strata-order",
                 "Strata rows must be ordered by strictly increasing (realization_id, stratum_id).")
        _check_domain(self.MEMBER, "realization_id", c["realization_id"] >= 0)
        _check_domain(self.MEMBER, "stratum_id", c["stratum_id"] >= 0)
        _check_domain(self.MEMBER, "mass", np.isfinite(c["mass"]) & (c["mass"] >= 0.0))
        _check_domain(self.MEMBER, "events", c["events"] >= 0)


class ChainTable(_Table):
    """The resampled-record chains (``chains.parquet``) in CSR form: one row per chain.

    The chains themselves are produced by ``stochastics.chains``; the recipe stores them so ``chain__<role>``,
    ``variant__<record_id>`` and ``multiplicities_ref`` columns can reference them by ``chain_id``.

    Parameters
    ----------
    columns : collections.abc.Mapping
        Every column of ``CHAIN_COLUMNS``.

    Raises
    ------
    RecipeValidationError
        If the ids are not increasing, the offsets and lengths disagree with the source indices, or an index is
        negative (code ``chain-csr`` or ``column-domain``).
    """

    MEMBER = "chains"
    FIXED = CHAIN_COLUMNS

    def _check(self) -> None:
        """Check the CSR rules."""
        c = self.columns
        ids = c["chain_id"]
        _require(len(ids) < 2 or bool(np.all(np.diff(ids) > 0)), "chain-csr",
                 "Chain rows must be ordered by strictly increasing chain_id.")
        _check_domain(self.MEMBER, "chain_id", ids >= 0)
        lengths = np.array([len(row) for row in c["source_index"]], dtype=np.int64)
        _require(np.array_equal(lengths, c["length"].astype(np.int64)), "chain-csr",
                 "Each chain's length must equal the number of its source indices.")
        expected = np.concatenate([[0], np.cumsum(lengths)[:-1]]) if len(lengths) else lengths
        _require(np.array_equal(expected, c["offset"]), "chain-csr",
                 "Chain offsets must be the running sum of the lengths, starting at 0.")
        for row in c["source_index"]:
            _require(np.all(row >= 0), "column-domain", "Chain source indices must be non-negative.")

    @classmethod
    def from_csr(cls, chain_ids: Sequence[int], offsets: Sequence[int], values: Sequence[int]) -> ChainTable:
        """Build a chain table from CSR arrays.

        Parameters
        ----------
        chain_ids : collections.abc.Sequence of int
            One id per chain, strictly increasing.
        offsets : collections.abc.Sequence of int
            ``len(chain_ids) + 1`` offsets into ``values``, starting at 0.
        values : collections.abc.Sequence of int
            The source indices of every chain, concatenated.

        Returns
        -------
        ChainTable
            The table.

        Raises
        ------
        RecipeValidationError
            If the offsets are not a CSR index of ``values`` (code ``chain-csr``).
        """
        bounds = np.asarray(offsets, dtype=np.int64)
        data = np.asarray(values)
        if bounds.ndim != 1 or len(bounds) != len(chain_ids) + 1 or (len(bounds) and bounds[0] != 0) \
                or (len(bounds) and bounds[-1] != len(data)) or np.any(np.diff(bounds) < 0):
            _fail("chain-csr", "offsets must have one entry per chain plus one, start at 0, end at len(values) and "
                               "never decrease.")
        rows = [data[bounds[i]:bounds[i + 1]] for i in range(len(chain_ids))]
        return cls({"chain_id": np.asarray(chain_ids, dtype=np.int64), "offset": bounds[:-1],
                    "length": np.diff(bounds).astype(np.int32), "source_index": rows})

    def chain(self, chain_id: int) -> np.ndarray:
        """Return the source indices of one chain.

        Parameters
        ----------
        chain_id : int
            The chain's id.

        Returns
        -------
        numpy.ndarray
            The int32 source indices.

        Raises
        ------
        KeyError
            If no chain has that id.
        """
        ids = self.columns["chain_id"]
        position = int(np.searchsorted(ids, chain_id))
        if position >= len(ids) or ids[position] != chain_id:
            raise KeyError(f"No chain has chain_id {chain_id}.")
        return self.columns["source_index"][position]


class PatternSummaryTable(_Table):
    """The pattern summaries a recipe was decided against (``patterns.parquet``).

    Parameters
    ----------
    columns : collections.abc.Mapping
        Every column of ``PATTERN_COLUMNS``; ``pattern_id`` is the row ordinal.

    Raises
    ------
    RecipeValidationError
        If a column is missing, of the wrong kind or out of its domain.
    """

    MEMBER = "patterns"
    FIXED = PATTERN_COLUMNS

    def _check(self) -> None:
        """Check the pattern-summary rules."""
        c = self.columns
        t = self.MEMBER
        _require(np.array_equal(c["pattern_id"], np.arange(self.rows)), "pattern-ids",
                 "pattern_id must be the row ordinal 0, 1, 2, ...")
        _check_domain(t, "kind", np.isin(c["kind"].astype(str), ["storm", "hydrograph"]))
        _check_domain(t, "weight", np.isfinite(c["weight"]) & (c["weight"] > 0.0))
        _check_domain(t, "eligible_months", np.any(c["eligible_months"], axis=1))
        _check_domain(t, "peak_value", np.isfinite(c["peak_value"]) & (c["peak_value"] >= 0.0))
        _check_domain(t, "peak_start_step", c["peak_start_step"] >= 0)
        _check_domain(t, "value_unit", np.isin(c["value_unit"].astype(str), ["in", "mm", "cfs", "m3/s"]))
        _check_domain(t, "content_hash", np.array([bool(_SHA256.match(v)) for v in c["content_hash"]], dtype=bool))


class ForcingUnitTable(_Table):
    """The forcing units a recipe was decided against (``units.parquet``), in the holder's declared order.

    Parameters
    ----------
    columns : collections.abc.Mapping
        Every column of ``UNIT_COLUMNS``. ``area`` and ``area_fraction`` are NaN where the unit kind has none.

    Raises
    ------
    RecipeValidationError
        If a column is missing, of the wrong kind or out of its domain.
    """

    MEMBER = "units"
    FIXED = UNIT_COLUMNS

    def _check(self) -> None:
        """Check the forcing-unit rules."""
        c = self.columns
        t = self.MEMBER
        ids = c["unit_id"].tolist()
        _require(all(ids) and len(set(ids)) == len(ids), "unit-ids", "unit_id values must be non-empty and unique.")
        kinds = c["kind"].astype(str)
        _check_domain(t, "kind", np.isin(kinds, list(UNIT_KINDS)))
        basin = kinds == "subbasin"
        area, fraction = c["area"], c["area_fraction"]
        _check_domain(t, "area", np.where(basin, np.isfinite(area) & (area > 0.0), np.isnan(area) | (area > 0.0)))
        _check_domain(t, "area_fraction", np.where(basin, (fraction >= 0.0) & (fraction <= 1.0), np.isnan(fraction)))
        has_geometry = np.array([value is not None for value in c["geometry"]], dtype=bool)
        has_crs = np.array([bool(value) for value in c["crs"]], dtype=bool)
        _check_domain(t, "crs", ~has_geometry | has_crs)
        _require(np.array_equal(c["declared_order"], np.arange(self.rows)), "unit-order",
                 "declared_order must be the row ordinal: units are stored in the holder's declared order.")


class RandomSlotTable(_Table):
    """The model-held random inputs a recipe drives (``slots.parquet``).

    Parameters
    ----------
    columns : collections.abc.Mapping
        Every column of ``SLOT_COLUMNS``. ``row_count`` is -1 and ``row_weights`` empty for slots that are not
        ``row`` slots.

    Raises
    ------
    RecipeValidationError
        If a column is missing, of the wrong kind or out of its domain.
    """

    MEMBER = "slots"
    FIXED = SLOT_COLUMNS

    def _check(self) -> None:
        """Check the random-slot rules."""
        c = self.columns
        t = self.MEMBER
        names = c["slot"].tolist()
        _require(all(names) and len(set(names)) == len(names), "slot-names", "slot names must be non-empty and "
                                                                             "unique.")
        kinds = c["kind"].astype(str)
        _check_domain(t, "kind", np.isin(kinds, list(SLOT_KINDS)))
        _check_domain(t, "cadence", np.isin(c["cadence"].astype(str), list(SLOT_CADENCES)))
        record_read = np.isin(kinds, ["initial-condition", "record"])
        _require(bool(np.all(c["cadence"].astype(str)[record_read] == "event")), "cadence",
                 "initial-condition and record slots are read at each event's resampled date: event cadence only.")
        is_row = kinds == "row"
        counts = c["row_count"]
        _check_domain(t, "row_count", np.where(is_row, counts >= 1, counts == -1))
        for index, weights in enumerate(c["row_weights"]):
            if is_row[index]:
                ok = len(weights) == 0 or (len(weights) == counts[index] and bool(np.all(np.isfinite(weights)))
                                           and bool(np.all(weights >= 0)) and float(weights.sum()) > 0)
            else:
                ok = len(weights) == 0
            _require(ok, "column-domain", f"Column 'row_weights' of the slots table is out of its domain at row "
                                          f"{index}.")

    @classmethod
    def from_declarations(cls, rows: Iterable[Mapping[str, Any]]) -> RandomSlotTable:
        """Build a slot table from a model's slot declarations (``slot``, ``kind``, ``cadence`` and optional fields).

        The rows a model exports (for example its initial-condition slot declarations: ``slot``, ``kind``,
        ``cadence``, ``column``, ``element_id``, ``parameter``, ``units``) carry descriptive fields the table does not
        hold; they are dropped after one check: a ``column`` must be the kind's prefix plus the slot name.

        Parameters
        ----------
        rows : iterable of Mapping
            One declaration per slot; ``group`` (default null), ``row_count`` (default -1) and ``row_weights``
            (default empty) are optional.

        Returns
        -------
        RandomSlotTable
            The table.

        Raises
        ------
        RecipeValidationError
            If a row lacks ``slot``, ``kind`` or ``cadence``, a ``column`` does not match its slot, or the table
            breaks the slot rules.
        """
        prefixes = {kind: prefix for prefix, kind in SLOT_PREFIXES.items()}
        columns: dict[str, list[Any]] = {name: [] for name in ("slot", "kind", "cadence", "group", "row_count",
                                                                "row_weights")}
        for index, row in enumerate(rows):
            missing = [name for name in ("slot", "kind", "cadence") if name not in row]
            if missing:
                _fail("slot-names", f"Slot declaration {index} lacks {missing}.")
            kind = str(row["kind"])
            if "column" in row and row["column"] != prefixes.get(kind, "") + str(row["slot"]):
                _fail("slot-kind", f"Slot declaration {index} names column {row['column']!r}; a {kind} slot "
                                   f"{row['slot']!r} travels in {prefixes.get(kind, '?') + str(row['slot'])!r}.")
            columns["slot"].append(str(row["slot"]))
            columns["kind"].append(kind)
            columns["cadence"].append(str(row["cadence"]))
            columns["group"].append(row.get("group"))
            columns["row_count"].append(int(row.get("row_count", -1)))
            columns["row_weights"].append(np.asarray(row.get("row_weights", ()), dtype=np.float64))
        arrays: dict[str, np.ndarray] = {}
        for name, values in columns.items():
            if name == "row_count":
                arrays[name] = np.asarray(values, dtype=np.int32)
            else:
                array = np.empty(len(values), dtype=object)
                array[:] = values
                arrays[name] = array
        return cls(arrays)

    def lookup(self) -> dict[str, dict[str, Any]]:
        """Return slot name to its kind, cadence, group and row count.

        Returns
        -------
        dict
            One entry per slot.
        """
        c = self.columns
        return {name: {"kind": c["kind"][i], "cadence": c["cadence"][i], "group": c["group"][i],
                       "row_count": int(c["row_count"][i])} for i, name in enumerate(c["slot"].tolist())}


# -- the recipe ----------------------------------------------------------------------------------------------------

def draw_ids(catalog_fingerprint: str, storms: np.ndarray, placements: np.ndarray,
             multipliers: np.ndarray) -> list[str]:
    """Return the content identities of storm-transposition draws: the event-manifest ``event_id``.

    Parameters
    ----------
    catalog_fingerprint : str
        The catalog's content fingerprint.
    storms : numpy.ndarray
        Catalog storm indices.
    placements : numpy.ndarray
        Flat placement indices.
    multipliers : numpy.ndarray
        Intensity multipliers.

    Returns
    -------
    list of str
        One 64-character identity per draw.

    Raises
    ------
    ValueError
        If the arrays differ in length or a storm or placement index does not fit in 32 bits.

    Notes
    -----
    Each identity is the SHA-256 of the canonical stream ``text(context)``, ``text(catalog_fingerprint)``,
    ``int32(storm)``, ``int32(placement)``, ``float64(multiplier)``. The shared prefix is hashed once and each draw's
    16 little-endian bytes are appended to a copy of it, which gives the bytes ``CanonicalStream`` appends one value
    at a time.
    """
    storm_values = np.asarray(storms).ravel()
    placement_values = np.asarray(placements).ravel()
    multiplier_values = np.asarray(multipliers, dtype=np.float64).ravel()
    if not storm_values.size == placement_values.size == multiplier_values.size:
        raise ValueError(f"storms, placements and multipliers must be parallel; got {storm_values.size}, "
                         f"{placement_values.size} and {multiplier_values.size} values.")
    bounds = np.iinfo(np.int32)
    for name, values in (("storms", storm_values), ("placements", placement_values)):
        if values.size and (np.min(values) < bounds.min or np.max(values) > bounds.max):
            raise ValueError(f"{name} must fit in 32 bits; got values in [{np.min(values)}, {np.max(values)}].")
    prefix = CanonicalStream()
    prefix.text(_EVENT_ID_CONTEXT)
    prefix.text(catalog_fingerprint)
    records = np.empty(storm_values.size, dtype=[("storm", "<i4"), ("placement", "<i4"), ("multiplier", "<f8")])
    records["storm"], records["placement"], records["multiplier"] = storm_values, placement_values, multiplier_values
    payload = records.tobytes()
    out = []
    view = memoryview(payload)
    for offset in range(0, len(payload), 16):
        stream = prefix.copy()
        stream.raw(view[offset:offset + 16])
        out.append(stream.hexdigest())
    return out


def _cadence_columns(table: _Table) -> list[str]:
    """Return the model-held slot columns of a table."""
    return [name for name in table.names if name.startswith(tuple(SLOT_PREFIXES))]


@dataclass(frozen=True, eq=False)
class Recipe:
    """A complete recipe in memory: the manifest, the event chunks and the side tables.

    Construction checks every rule that spans tables: the event index layout and chunking, the counts, the mode's
    cadence placement, weight sums, stratum masses and counts, references into the chain, pattern and slot tables,
    the design's required columns, and the input fingerprints the manifest records.

    Parameters
    ----------
    manifest : RecipeManifest
        The manifest.
    chunks : tuple of RecipeChunk
        The event chunks in event order; empty for a declared (unmaterialized) recipe.
    realizations : RealizationTable
        The realization-scoped values.
    strata : StrataTable, optional
        The stratum masses (empty when unstratified).
    chains : ChainTable, optional
        The chains (empty when the recipe resamples no record).
    patterns : PatternSummaryTable, optional
        The pattern summaries (empty when no pattern was picked).
    units : ForcingUnitTable, optional
        The forcing units (empty when not recorded).
    slots : RandomSlotTable, optional
        The model-held random slots (empty when none is driven).
    secondary_patterns : collections.abc.Mapping, optional
        Secondary pattern summaries: a copula-linked secondary's content token to the ``PatternSummaryTable`` of
        its own hydrograph patterns, which its ``pattern_id__<token>`` column indexes (empty when the recipe has
        no copula-linked secondary). Stored sorted by token.

    Raises
    ------
    RecipeValidationError
        If a rule fails; ``code`` names it.
    """

    manifest: RecipeManifest
    chunks: tuple[RecipeChunk, ...]
    realizations: RealizationTable
    strata: StrataTable = field(default_factory=lambda: StrataTable.empty())
    chains: ChainTable = field(default_factory=lambda: ChainTable.empty())
    patterns: PatternSummaryTable = field(default_factory=lambda: PatternSummaryTable.empty())
    units: ForcingUnitTable = field(default_factory=lambda: ForcingUnitTable.empty())
    slots: RandomSlotTable = field(default_factory=lambda: RandomSlotTable.empty())
    secondary_patterns: Mapping[str, PatternSummaryTable] = field(default_factory=dict)

    def __post_init__(self) -> None:
        """Check the rules that span tables."""
        object.__setattr__(self, "chunks", tuple(self.chunks))
        object.__setattr__(self, "secondary_patterns", _checked_secondary_patterns(self.secondary_patterns))
        self._validate()

    # The checks are grouped by the table they start from, so a failure names the member at fault.
    def _validate(self) -> None:
        """Run every cross-table rule."""
        m = self.manifest
        counts = m.counts
        R, E = counts.realizations, counts.events_per_realization
        realizations = self.realizations
        ids = realizations["realization_id"]
        if m.mode == "FullUncertainty":
            _require(np.array_equal(ids, np.arange(R)), "realization-rows",
                     f"A FullUncertainty recipe has realization rows 0..{R - 1}.")
        else:
            _require(np.array_equal(ids, [0]), "realization-rows",
                     f"A {m.mode} recipe has exactly one realization row, realization 0.")
        self._validate_slots()
        self._validate_inputs()
        self._validate_secondary_declarations()
        if not self.chunks:
            return
        names = self.chunks[0].names
        for chunk in self.chunks:
            _require(chunk.names == names, "chunk-columns", "Every chunk of a recipe carries the same columns.")
        missing = [name for name in DESIGN_REQUIRED_COLUMNS[m.design] if name not in names]
        _require(not missing, "design-columns", f"Design {m.design!r} requires the event columns {missing}.")
        if m.design.startswith("chain-"):
            _require(any(n.startswith("chain__") for n in names), "design-columns",
                     f"Design {m.design!r} requires at least one chain__ column.")
        ku_event = [spec.name for spec in EVENT_CADENCE_KU_COLUMNS if spec.name in names]
        ku_event += [n for n in names if n.startswith("variant__")]
        _require(m.mode == "Predictive" or not ku_event, "cadence",
                 f"Realization-scoped columns {ku_event} belong in the event table only in Predictive recipes.")
        scoped = [n for n in ku_event if n != "ku_group"] + self._realization_slot_event_columns()
        _require(not scoped or "ku_group" in names, "ku-group",
                 f"A Predictive recipe carrying the realization-scoped event columns {scoped} identifies each "
                 f"event's knowledge-uncertainty draw in a ku_group column.")
        for number in range(1, len(self.chunks)):
            previous, current = self.chunks[number - 1]["event_index"], self.chunks[number]["event_index"]
            _require(not len(previous) or not len(current) or current[0] > previous[-1], "chunking",
                     f"Chunk {number} does not follow chunk {number - 1} in event order.")
        events = RecipeChunk.concatenate(self.chunks)
        c = events.columns
        whole = self._whole_run
        if whole:
            _require(events.rows == R * E, "event-count", f"A materialized recipe holds R*E = {R * E} event rows; "
                                                          f"it holds {events.rows}.")
        else:
            self._validate_view(events)
        _require(np.all(c["realization_id"] < R), "event-index", "realization_id exceeds the realization count.")
        _require(np.all(c["event_in_realization"] < E), "event-index",
                 "event_in_realization exceeds the events per realization.")
        _require(np.array_equal(c["event_index"], c["realization_id"].astype(np.int64) * E
                                + c["event_in_realization"]), "event-index",
                 "event_index must equal realization_id * E + event_in_realization.")
        if whole:
            self._validate_chunking()
        if "ku_group" in names:
            self._validate_ku_groups(events, scoped)
        if whole:
            self._validate_weights(events)
        self._validate_references(events)
        self._validate_draw_ids(events)

    @property
    def _whole_run(self) -> bool:
        """Whether the event chunks hold the whole run (a ``RecipeRows`` view holds a contiguous part)."""
        return True

    def _validate_view(self, events: RecipeChunk) -> None:
        """Check a view's rows against its range (``RecipeRows`` only)."""
        raise NotImplementedError

    def _validate_slots(self) -> None:
        """Check the model-held slot columns against the slot table and the mode's cadence placement."""
        slots = self.slots.lookup()
        mode = self.manifest.mode
        located: dict[str, list[str]] = {name: [] for name in slots}
        tables: list[tuple[str, _Table]] = [("realizations", self.realizations)]
        if self.chunks:
            tables.append(("events", self.chunks[0]))
        for table_name, table in tables:
            for column in _cadence_columns(table):
                prefix = next(p for p in SLOT_PREFIXES if column.startswith(p))
                slot = column[len(prefix):]
                if slot not in slots:
                    _fail("slot-undeclared", f"Column {column!r} names slot {slot!r}, which the slots table does not "
                                             f"declare.")
                entry = slots[slot]
                if entry["kind"] != SLOT_PREFIXES[prefix]:
                    _fail("slot-kind", f"Column {column!r} is a {SLOT_PREFIXES[prefix]} column; slot {slot!r} is "
                                       f"declared {entry['kind']!r}.")
                cadence = entry["cadence"]
                if table_name == "events":
                    allowed = cadence == "event" or (cadence == "realization" and mode == "Predictive")
                else:
                    allowed = cadence == "realization" and mode == "FullUncertainty"
                if not allowed:
                    _fail("cadence", f"Slot {slot!r} at {cadence} cadence does not belong in the {table_name} table "
                                     f"of a {mode} recipe.")
                if table_name == "events" and cadence == "realization"                         and self.manifest.inputs.get("per_event_seam") is not True:
                    _fail("cadence-seam", f"Slot {slot!r} is declared at realization cadence; a Predictive recipe "
                                          f"supplies it per event only to a model whose random-slots declaration "
                                          f"sets per_event_seam (recorded as inputs.per_event_seam).")
                if prefix == "row__":
                    values = table[column]
                    _require(np.all(values < entry["row_count"]), "column-domain",
                             f"Column {column!r} holds a row beyond the slot's row_count {entry['row_count']}.")
                located[slot].append(column)
        if self.chunks or self.manifest.mode == "FullUncertainty":
            for slot, entry in slots.items():
                if entry["cadence"] == "event" and not self.chunks:
                    continue
                if entry["kind"] in RECORD_READ_KINDS:
                    continue  # a recipe may supply any subset of the initial conditions (absent = configured)
                _require(bool(located[slot]), "slot-missing", f"Declared slot {slot!r} has no column in the recipe.")
        derived = {stream.name for stream in self.manifest.streams}
        for slot, entry in slots.items():
            # A percentile slot's values come from the Epistemic design and a row slot's rows from a stream of
            # another name, never from a stream of the slot's own name (stochastics.streams); a name is one or
            # the other.
            _require(not (entry["kind"] in ("percentile", "row") and slot in derived), "slot-stream-collision",
                     f"{slot!r} is declared as a {entry['kind']} slot and recorded as a derived stream; a name is "
                     f"one or the other.")
        groups: dict[str, list[str]] = {}
        for slot, entry in slots.items():
            if entry["group"]:
                groups.setdefault(entry["group"], []).extend(located[slot])
        for group, columns in groups.items():
            arrays = [self._column_anywhere(column) for column in columns]
            for array in arrays[1:]:
                _require(array is not None and arrays[0] is not None and np.array_equal(array, arrays[0]),
                         "slot-group", f"Slots of comonotonic group {group!r} must share one column of values.")

    def _realization_slot_event_columns(self) -> list[str]:
        """Return the event columns of realization-cadence slots (carried per event in Predictive recipes)."""
        if not self.chunks:
            return []
        slots = self.slots.lookup()
        out = []
        for column in _cadence_columns(self.chunks[0]):
            prefix = next(p for p in SLOT_PREFIXES if column.startswith(p))
            entry = slots.get(column[len(prefix):])
            if entry is not None and entry["cadence"] == "realization":
                out.append(column)
        return out

    def _validate_ku_groups(self, events: RecipeChunk, scoped: Sequence[str]) -> None:
        """Check that the events of one knowledge-uncertainty group share every realization-scoped value."""
        c = events.columns
        groups = c["ku_group"].astype(np.int64)
        order = np.argsort(groups, kind="stable")
        sorted_groups = groups[order]
        starts = np.concatenate([[True], sorted_groups[1:] != sorted_groups[:-1]]) if len(groups) else groups
        for name in scoped:
            values = np.asarray(c[name])
            ordered = values[order]
            first = ordered[np.maximum.accumulate(np.where(starts, np.arange(len(ordered)), 0))]
            if values.dtype.kind == "f":
                same = (ordered == first) | (np.isnan(ordered) & np.isnan(first))
            else:
                same = ordered == first
            if same.ndim > 1:
                same = np.all(same, axis=1)
            bad = np.flatnonzero(~same)
            _require(bad.size == 0, "ku-group",
                     f"Events of one ku_group share every realization-scoped value; column {name!r} differs within "
                     f"group {int(sorted_groups[bad[0]]) if bad.size else -1}.")

    def _column_anywhere(self, column: str) -> np.ndarray | None:
        """Return a column from the realization table or the concatenated chunks."""
        if column in self.realizations:
            return self.realizations[column]
        if self.chunks and column in self.chunks[0]:
            return np.concatenate([chunk[column] for chunk in self.chunks])
        return None

    def _validate_inputs(self) -> None:
        """Check the input fingerprints the manifest records against the embedded tables."""
        inputs = self.manifest.inputs
        for key, table in (("pattern_table_sha256", self.patterns), ("slot_table_sha256", self.slots)):
            if key in inputs and table.rows and inputs[key] != table.content_sha256:
                _fail("input-fingerprint", f"inputs.{key} does not match the embedded {table.MEMBER} table.")
        if "catalog_fingerprint" in inputs and not _SHA256.match(str(inputs["catalog_fingerprint"])):
            _fail("input-fingerprint", "inputs.catalog_fingerprint must be 64 lower-case hexadecimal characters.")

    def _validate_secondary_declarations(self) -> None:
        """Check the secondary pattern-table hashes ``configuration.secondaries`` records against the stored tables.

        A declaration recording ``pattern_table_sha256`` needs the token's table (code
        ``secondary-patterns-missing``) and its content SHA-256 (code ``input-fingerprint``).
        """
        secondaries = self.manifest.configuration.get("secondaries")
        declarations = secondaries.get("declarations") if isinstance(secondaries, Mapping) else None
        if not isinstance(declarations, Mapping):
            return
        for token, declaration in declarations.items():
            if not isinstance(declaration, Mapping) or "pattern_table_sha256" not in declaration:
                continue
            table = self.secondary_patterns.get(token)
            if table is None:
                _fail("secondary-patterns-missing", f"configuration.secondaries.declarations[{token!r}] records a "
                                                    f"pattern table; the recipe stores no secondary pattern "
                                                    f"summaries for that token.")
            if declaration["pattern_table_sha256"] != table.content_sha256:
                _fail("input-fingerprint", f"configuration.secondaries.declarations[{token!r}]"
                                           f".pattern_table_sha256 does not match the stored secondary pattern "
                                           f"summaries.")

    def _validate_chunking(self) -> None:
        """Check that chunks hold whole realizations (FullUncertainty) or whole strata (single pass)."""
        m = self.manifest
        seen: set[int] = set()
        previous_last = -1
        for number, chunk in enumerate(self.chunks):
            first, last = chunk.realization_range
            if m.mode == "FullUncertainty":
                _require(first == previous_last + 1, "chunking",
                         f"Chunk {number} must start at realization {previous_last + 1}; it starts at {first}.")
                _require(chunk.rows == (last - first + 1) * m.counts.events_per_realization, "chunking",
                         f"Chunk {number} must hold whole realizations.")
                previous_last = last
            else:
                strata = set(np.unique(chunk["stratum_id"][chunk["stratum_id"] >= 0]).tolist())
                _require(not (strata & seen), "chunking", f"Chunk {number} splits a stratum another chunk holds.")
                seen |= strata

    def _validate_weights(self, events: RecipeChunk) -> None:
        """Check the weight sums the scope requires and the strata table against the event rows."""
        m = self.manifest
        c = events.columns
        # The frequency designs' within-bin rules and every self-normalized design make each realization's
        # weights a partition of one; fixed-quota products with conditional likelihood ratios do not.
        if m.weight_scope == "fixed-quota-event" and (
                m.normalization == "self-normalized-within-stratum"
                or m.design in ("rainfall-frequency", "volume-frequency", "sst-uniform")):
            totals = np.bincount(c["realization_id"], weights=c["weight"], minlength=m.counts.realizations)
            target = np.ones(totals.size)
            # A zero-rate realization (a catalog replicate that drew no storm-bearing year: lambda_basin 0) carries
            # no events, so its weights sum to 0.
            if m.mode == "FullUncertainty" and "lambda_basin" in self.realizations.columns:
                rates = np.asarray(self.realizations["lambda_basin"], dtype=np.float64)
                if rates.size == totals.size:
                    target[rates == 0.0] = 0.0
            # In a Predictive pass the balanced knowledge groups share the one realization equally; a zero-rate
            # group carries no events, so the weights sum to the share of the groups with a positive rate.
            if m.mode == "Predictive" and "ku_group" in c and "lambda_basin" in c and totals.size == 1:
                groups, first = np.unique(c["ku_group"], return_index=True)
                if groups.size:
                    zero = int(np.count_nonzero(np.asarray(c["lambda_basin"], dtype=np.float64)[first] == 0.0))
                    target[0] = (groups.size - zero) / groups.size
            bad = np.flatnonzero(np.abs(totals - target) > _SUM_TOLERANCE)
            _require(bad.size == 0, "weight-sum", f"Fixed-quota event weights sum to 1 in each realization (0 in "
                                                  f"a zero-rate one); "
                                                  f"realization {int(bad[0]) if bad.size else -1} sums to "
                                                  f"{float(totals[bad[0]]) if bad.size else 0.0!r}.")
        if m.weight_scope == "fixed-aep-realization":
            # One fixed-AEP event per realization, each weighing 1/R: the run's weights sum to one in event order.
            total = 0.0
            for value in c["weight"].tolist():
                total += value
            _require(abs(total - 1.0) <= _SUM_TOLERANCE, "weight-sum",
                     f"Fixed-AEP realization weights sum to 1 over the run; they sum to {total!r}.")
        stratified = c["stratum_id"] >= 0
        if not self.strata.rows:
            _require(not (stratified.any() and m.counts.strata > 0), "strata-missing",
                     "A stratified recipe carries its strata table.")
            return
        s = self.strata.columns
        keys = s["realization_id"].astype(np.int64) * (2 ** 31) + s["stratum_id"]
        event_keys = c["realization_id"].astype(np.int64)[stratified] * (2 ** 31) + c["stratum_id"][stratified]
        unique, counts = np.unique(event_keys, return_counts=True)
        _require(np.array_equal(unique, keys), "strata-coverage",
                 "The strata table must list exactly the (realization, stratum) pairs the event rows use.")
        _require(np.array_equal(counts, s["events"]), "strata-events",
                 "Each stratum's events must equal its number of event rows.")
        if m.normalization == "self-normalized-within-stratum":
            sums = np.zeros(len(unique))
            np.add.at(sums, np.searchsorted(unique, event_keys), c["weight"][stratified])
            gap = np.abs(sums - s["mass"])
            bad = np.flatnonzero(gap > _SUM_TOLERANCE * np.maximum(1.0, np.abs(s["mass"])))
            _require(bad.size == 0, "strata-mass", "Self-normalized weights of a stratum sum to its mass.")

    def _validate_references(self, events: RecipeChunk) -> None:
        """Check chain and pattern references."""
        chain_ids = self.chains["chain_id"]
        sources: list[tuple[str, np.ndarray]] = [(n, v) for n, v in events.columns.items()
                                                 if n.startswith(("chain__", "variant__")) or n == "multiplicities_ref"]
        sources += [(n, v) for n, v in self.realizations.columns.items()
                    if n.startswith("variant__") or n == "multiplicities_ref"]
        for name, values in sources:
            used = np.unique(values[values >= 0])
            _require(np.isin(used, chain_ids).all(), "chain-reference",
                     f"Column {name!r} references a chain_id the chains table does not hold.")
        referenced: set[str] = set()
        for name, values in events.columns.items():
            if name == "pattern_id":
                _require(np.all(values < self.patterns.rows), "pattern-reference",
                         f"Column {name!r} references a pattern beyond the {self.patterns.rows} pattern summaries.")
            elif name.startswith("pattern_id__"):
                token = name[len("pattern_id__"):]
                table = self.secondary_patterns.get(token)
                if table is None:
                    _fail("secondary-patterns-missing", f"Column {name!r} indexes the pattern summaries of "
                                                        f"secondary {token!r}, which the recipe does not store.")
                _require(np.all(values < table.rows), "pattern-reference",
                         f"Column {name!r} references a pattern beyond the {table.rows} pattern summaries of its "
                         f"secondary.")
                referenced.add(token)
        unused = sorted(set(self.secondary_patterns) - referenced)
        _require(not unused, "secondary-patterns-unused",
                 f"The recipe stores secondary pattern summaries for {unused}, which no pattern_id__ column "
                 f"indexes.")

    def _validate_draw_ids(self, events: RecipeChunk) -> None:
        """Check storm-transposition draw identities against the catalog fingerprint the manifest records."""
        fingerprint = self.manifest.inputs.get("catalog_fingerprint")
        c = events.columns
        if fingerprint is None or not {"storm_index", "placement_index", "multiplier"} <= set(c):
            return
        present = np.array([value is not None for value in c["draw_id"]], dtype=bool)
        if not present.any():
            return
        expected = draw_ids(str(fingerprint), c["storm_index"][present], c["placement_index"][present],
                            c["multiplier"][present])
        actual = [value for value in c["draw_id"] if value is not None]
        bad = [i for i, (a, e) in enumerate(zip(actual, expected)) if a != e]
        _require(not bad, "draw-id", "draw_id must equal the content identity of the row's storm, placement and "
                                     "multiplier under the recorded catalog fingerprint.")

    @property
    def fingerprint(self) -> str:
        """The recipe fingerprint (the manifest's)."""
        return self.manifest.fingerprint

    @property
    def materialized(self) -> bool:
        """Whether the event rows are present (False for a declared recipe)."""
        return bool(self.chunks)

    def _with_events(self, manifest: RecipeManifest, columns: Mapping[str, Any],
                     slots: RandomSlotTable | None = None) -> Recipe:
        """Return this recipe with a new manifest and event columns in its chunk layout, every side table kept.

        Parameters
        ----------
        manifest : RecipeManifest
            The new manifest, its ``chunks`` and ``members`` cleared.
        columns : Mapping
            Every event column, one row per event of this recipe.
        slots : RandomSlotTable, optional
            A replacement slot table; None keeps this recipe's.

        Returns
        -------
        Recipe
            The new recipe.
        """
        merged = RecipeChunk(dict(columns))
        boundaries = np.cumsum([0] + [chunk.rows for chunk in self.chunks])
        chunks = tuple(merged.take(slice(int(a), int(b))) for a, b in zip(boundaries[:-1], boundaries[1:]))
        return Recipe(manifest=manifest, chunks=chunks, realizations=self.realizations, strata=self.strata,
                      chains=self.chains, patterns=self.patterns, units=self.units,
                      slots=self.slots if slots is None else slots, secondary_patterns=self.secondary_patterns)

    def events(self) -> RecipeChunk:
        """Return every event row as one chunk.

        Returns
        -------
        RecipeChunk
            The concatenated chunks.

        Raises
        ------
        RecipeValidationError
            If the recipe is declared only (code ``declared``).
        """
        if not self.chunks:
            _fail("declared", "The recipe is declared only; it holds no event rows.")
        return RecipeChunk.concatenate(self.chunks)

    def rechunk(self, realizations_per_chunk: int | None = None, strata_per_chunk: int | None = None) -> Recipe:
        """Return the same recipe cut into new chunks.

        ``FullUncertainty`` recipes are cut into whole realizations (64 per chunk by default); single-pass recipes
        into contiguous whole strata (one chunk by default).

        Parameters
        ----------
        realizations_per_chunk : int, optional
            Realizations per chunk (``FullUncertainty``).
        strata_per_chunk : int, optional
            Strata per chunk (single pass; unstratified recipes stay one chunk).

        Returns
        -------
        Recipe
            The re-chunked recipe; its fingerprint is unchanged.
        """
        return replace(self, chunks=chunk_events(self.events(), self.manifest.mode,
                                                 realizations_per_chunk=realizations_per_chunk,
                                                 strata_per_chunk=strata_per_chunk),
                       manifest=self.manifest.with_files((), {}))

    def rows(self, start: int, stop: int) -> RecipeRows:
        """Return the view of the event rows ``[start, stop)`` with this recipe's manifest and side tables.

        A view is what one cloud-compute event job reads: its rows, bit for bit the whole run's (positions equal
        ``event_index``), the whole run's manifest (so its fingerprint is the recipe's) and every side table. It
        checks every row rule and every reference, never the rules only the whole run satisfies (the event count,
        whole chunks, weight sums, stratum coverage); the post-processor and replay refuse a view.

        Parameters
        ----------
        start : int
            The first row, in ``[0, rows)``.
        stop : int
            One past the last row, in ``(start, rows]``.

        Returns
        -------
        RecipeRows
            The view.

        Raises
        ------
        RecipeValidationError
            If the recipe is declared only (code ``declared``) or the range is empty or outside the recipe (code
            ``rows-range``).
        """
        events = self.events()
        start, stop = _row_range(start, stop, events.rows)
        return RecipeRows(manifest=self.manifest, chunks=(events.take(slice(start, stop)),),  # type: ignore[arg-type]
                          realizations=self.realizations, strata=self.strata, chains=self.chains,
                          patterns=self.patterns, units=self.units, slots=self.slots,
                          secondary_patterns=self.secondary_patterns, start=start, stop=stop)

    @classmethod
    def build(cls, manifest: RecipeManifest, events: RecipeChunk | Mapping[str, Any] | None, *,
              realizations: RealizationTable | None = None, strata: StrataTable | None = None,
              chains: ChainTable | None = None, patterns: PatternSummaryTable | None = None,
              units: ForcingUnitTable | None = None, slots: RandomSlotTable | None = None,
              realizations_per_chunk: int | None = None, strata_per_chunk: int | None = None,
              secondary_patterns: Mapping[str, PatternSummaryTable] | None = None) -> Recipe:
        """Assemble and validate a recipe from its event rows and side tables, chunking the rows.

        Parameters
        ----------
        manifest : RecipeManifest
            The manifest (its ``chunks`` and ``members`` are reset; the writer fills them).
        events : RecipeChunk or collections.abc.Mapping or None
            Every event row, or None for a declared recipe.
        realizations : RealizationTable, optional
            Defaults to ``RealizationTable.single()`` for single-pass recipes.
        strata : StrataTable, optional
            The stratum masses.
        chains : ChainTable, optional
            The chains.
        patterns : PatternSummaryTable, optional
            The pattern summaries.
        units : ForcingUnitTable, optional
            The forcing units.
        slots : RandomSlotTable, optional
            The random slots.
        realizations_per_chunk : int, optional
            See ``rechunk``.
        strata_per_chunk : int, optional
            See ``rechunk``.
        secondary_patterns : collections.abc.Mapping, optional
            Secondary content token to its own pattern summaries.

        Returns
        -------
        Recipe
            The validated recipe.

        Raises
        ------
        RecipeValidationError
            If a rule fails.
        """
        if realizations is None:
            if manifest.mode == "FullUncertainty":
                _fail("realization-rows", "A FullUncertainty recipe needs its realization table.")
            realizations = RealizationTable.single()
        chunks: tuple[RecipeChunk, ...] = ()
        if events is not None:
            table = events if isinstance(events, RecipeChunk) else RecipeChunk(dict(events))
            chunks = chunk_events(table, manifest.mode, realizations_per_chunk=realizations_per_chunk,
                                  strata_per_chunk=strata_per_chunk)
        return cls(manifest=manifest.with_files((), {}), chunks=chunks, realizations=realizations,
                   strata=strata if strata is not None else StrataTable.empty(),
                   chains=chains if chains is not None else ChainTable.empty(),
                   patterns=patterns if patterns is not None else PatternSummaryTable.empty(),
                   units=units if units is not None else ForcingUnitTable.empty(),
                   slots=slots if slots is not None else RandomSlotTable.empty(),
                   secondary_patterns=secondary_patterns if secondary_patterns is not None else {})


def _row_range(start: Any, stop: Any, rows: int) -> tuple[int, int]:
    """Return a checked, non-empty row range ``[start, stop)`` within ``rows`` rows (code ``rows-range``)."""
    if isinstance(start, (bool, np.bool_)) or isinstance(stop, (bool, np.bool_)):
        _fail("rows-range", "start and stop must be integers.")
    try:
        start, stop = operator.index(start), operator.index(stop)
    except TypeError:
        _fail("rows-range", "start and stop must be integers.")
    if not 0 <= start < stop <= rows:
        _fail("rows-range", f"The rows [{start}, {stop}) are not a non-empty range of the recipe's {rows} rows.")
    return start, stop


@dataclass(frozen=True, eq=False)
class RecipeRows(Recipe):
    """A contiguous run of a recipe's event rows, with the whole recipe's manifest and side tables.

    The rows are bit for bit the whole run's rows ``[start, stop)`` (``event_index`` equals the row position), the
    manifest is the whole run's, so the fingerprint is the recipe's, and every side table is the recipe's, so every
    reference resolves. ``Recipe.rows`` and ``stochastics.recipe.slices.read_slice`` return one. It looks like a
    recipe to the consumers of single events (the apply kernels and the exports of one event), and it is refused
    wherever the whole run is needed (``stochastics.postprocess`` and a model's replay of the run).

    Parameters
    ----------
    manifest : RecipeManifest
        The whole recipe's manifest.
    chunks : tuple of RecipeChunk
        One chunk: the rows ``[start, stop)``.
    realizations : RealizationTable
        The whole recipe's realization table.
    strata : StrataTable, optional
        The whole recipe's stratum masses.
    chains : ChainTable, optional
        The whole recipe's chains.
    patterns : PatternSummaryTable, optional
        The whole recipe's pattern summaries.
    units : ForcingUnitTable, optional
        The whole recipe's forcing units.
    slots : RandomSlotTable, optional
        The whole recipe's random slots.
    secondary_patterns : collections.abc.Mapping, optional
        The whole recipe's secondary pattern summaries.
    start : int
        The first row.
    stop : int
        One past the last row.

    Raises
    ------
    RecipeValidationError
        If a row rule or a reference fails, or the rows are not ``[start, stop)`` (code ``rows-range``).
    """

    start: int = 0
    stop: int = 0

    @property
    def _whole_run(self) -> bool:
        """A view holds part of the run."""
        return False

    def _validate_view(self, events: RecipeChunk) -> None:
        """Check that the rows are exactly ``[start, stop)`` of the recipe."""
        m = self.manifest
        total = m.counts.realizations * m.counts.events_per_realization
        if not self.chunks or len(self.chunks) != 1:
            _fail("rows-range", "A rows view holds one chunk.")
        start, stop = _row_range(self.start, self.stop, total)
        _require(np.array_equal(events["event_index"], np.arange(start, stop, dtype=np.int64)), "rows-range",
                 f"A rows view holds exactly the event rows {start} to {stop - 1}.")

    def rechunk(self, realizations_per_chunk: int | None = None, strata_per_chunk: int | None = None) -> Recipe:
        """Refuse: a view's rows are not a recipe's chunks.

        Parameters
        ----------
        realizations_per_chunk : int, optional
            Unused.
        strata_per_chunk : int, optional
            Unused.

        Returns
        -------
        Recipe
            Never returns.

        Raises
        ------
        RecipeValidationError
            Always (code ``rows-view``).
        """
        _fail("rows-view", "A rows view cannot be re-chunked; re-chunk the whole recipe.")
        raise AssertionError  # unreachable

    def rows(self, start: int, stop: int) -> RecipeRows:
        """Return a narrower view, positions in the whole run's rows.

        Parameters
        ----------
        start : int
            The first row, within this view.
        stop : int
            One past the last row, within this view.

        Returns
        -------
        RecipeRows
            The view.

        Raises
        ------
        RecipeValidationError
            If the range is outside this view (code ``rows-range``).
        """
        start, stop = _row_range(start, stop, self.stop)
        if start < self.start:
            _fail("rows-range", f"Row {start} precedes this view's first row {self.start}.")
        events = self.events()
        return replace(self, chunks=(events.take(slice(start - self.start, stop - self.start)),), start=start,
                       stop=stop)


def _checked_secondary_patterns(tables: Any) -> Mapping[str, PatternSummaryTable]:
    """Check the secondary pattern summaries and return them frozen, sorted by token (code ``secondary-patterns``)."""
    if not isinstance(tables, Mapping):
        _fail("secondary-patterns", "secondary_patterns must map secondary content tokens to PatternSummaryTable.")
    for token, table in tables.items():
        if not isinstance(token, str) or not SECONDARY_TOKEN_PATTERN.match(token):
            _fail("secondary-patterns", f"secondary_patterns keys are content tokens '<64 lower-case hexadecimal "
                                        f"characters>#<occurrence>'; got {token!r}.")
        if not isinstance(table, PatternSummaryTable):
            _fail("secondary-patterns", f"secondary_patterns[{token!r}] must be a PatternSummaryTable.")
        if not table.rows:
            _fail("secondary-patterns", f"secondary_patterns[{token!r}] holds no pattern summary.")
    return MappingProxyType({token: tables[token] for token in sorted(tables)})


def chunk_events(events: RecipeChunk, mode: str, *, realizations_per_chunk: int | None = None,
                 strata_per_chunk: int | None = None) -> tuple[RecipeChunk, ...]:
    """Cut event rows into chunks of whole realizations or whole strata.

    Every within-stratum normalization is computed over a whole stratum before a chunk is cut, and the
    post-processor assembles per realization, so a chunk never splits either.

    Parameters
    ----------
    events : RecipeChunk
        Every event row, ordered by ``event_index``.
    mode : str
        The recipe's mode.
    realizations_per_chunk : int, optional
        Realizations per chunk in ``FullUncertainty`` (default 64).
    strata_per_chunk : int, optional
        Strata per chunk in single-pass modes (default: every stratum in one chunk).

    Returns
    -------
    tuple of RecipeChunk
        The chunks in event order.

    Raises
    ------
    RecipeValidationError
        If a chunk size is not positive (code ``chunking``).
    """
    if events.rows == 0:
        return (events,)
    if mode == "FullUncertainty":
        size = 64 if realizations_per_chunk is None else realizations_per_chunk
        if size < 1:
            _fail("chunking", "realizations_per_chunk must be positive.")
        keys = events["realization_id"] // size
    else:
        if strata_per_chunk is None:
            return (events,)
        if strata_per_chunk < 1:
            _fail("chunking", "strata_per_chunk must be positive.")
        strata = events["stratum_id"]
        if np.all(strata < 0):
            return (events,)
        order = np.unique(strata[strata >= 0])
        position = np.searchsorted(order, np.maximum(strata, order[0]))
        keys = position // strata_per_chunk
        # Rows outside every stratum (stratum -1) travel with the chunk of the row before them.
        keys = np.where(strata >= 0, keys, -1)
        for i in range(len(keys)):
            if keys[i] < 0:
                keys[i] = keys[i - 1] if i else 0
        if np.any(np.diff(keys) < 0):
            _fail("chunking", "Strata are not contiguous in event order; they cannot be cut into whole-strata chunks.")
    boundaries = np.flatnonzero(np.diff(keys)) + 1
    starts = np.concatenate([[0], boundaries])
    stops = np.concatenate([boundaries, [events.rows]])
    return tuple(events.take(slice(int(a), int(b))) for a, b in zip(starts, stops))  # type: ignore[misc]
