"""Rainfall-frequency (Mode 2) recipes: the sampling decisions, in all three uncertainty modes.

All four within-bin rules call the established magnitude sampler; quantiles and ARF interpolation call
Numerics through existing wrappers. ``PointEstimate`` and ``Predictive`` recipes use the stochastics-single-pass-v1
layout and ``FullUncertainty`` recipes the stochastics-full-uncertainty-v1 layout; the knowledge-uncertainty draws of the last two come from
``stochastics.knowledge``. Model slots: event-cadence uniform and seed slots in every mode, and
realization-cadence percentile and row slots in the knowledge-uncertainty modes. Secondary chains are not
implemented.
"""

from __future__ import annotations

import calendar
import math
import hashlib
import json
from dataclasses import dataclass
import operator
from collections.abc import Mapping, Sequence
from datetime import datetime
from typing import Any

import numpy as np

from stochastics._version import __version__
from stochastics.contracts.random_slots import RandomSlotsDocument
from stochastics.frequency.arf_table import ArealReductionFactor, ArealReductionSource
from stochastics.frequency.curve import FrequencyCurve
from stochastics.frequency.enums import DepthBasis, FrequencyVariable, UnitSystem
from stochastics.frequency.sampler import family_distribution
from stochastics.frequency.tabular import TabularFrequencyCurve, create_tabulated_curve
from stochastics.identity import dotnet_ticks
from stochastics.knowledge.epistemic import EPISTEMIC_SCHEMES
from stochastics.knowledge.outer_loop import (
    KnowledgeConfig, PercentileConsumer, draw_knowledge, per_event_groups,
)
from stochastics.knowledge.outer_loop import realization_table as knowledge_realization_table
from stochastics.knowledge.sources import SeasonalitySource, sample_month
from pynumerics.multivariate import Multinomial
from pynumerics import numerics_identity
from stochastics.random import MersenneTwister, derive_seed
from stochastics.recipe._generator import (
    _check_frequency_curve_slot, _checked_magnitudes, _cumulative, _draw_templates, _stream_uniforms,
    _ensemble_sha256, _knowledge_slots, _normalized, _template_pools,
)
from stochastics.recipe.schema import DRIVER_SOURCES, RECORD_READ_KINDS
from stochastics.recipe.model import (
    ForcingUnitTable, GridDeclaration, PatternSummaryTable, RandomSlotTable,
    RealizationTable, Recipe, RecipeCounts, RecipeManifest, RecipeValidationError, SeedDeclaration,
    StrataTable, StreamRecord,
)
from stochastics.sampling.stratify import MagnitudeStratification
from stochastics.streams import is_knowledge_stream
from stochastics.transposition.scaling import PATTERN_SCALING_MODES, compute_scale_factor
from stochastics.recipe.point_table import StoredPointMedian

__all__ = ["EVENT_DATE_DAY_STREAM", "EVENT_DATES", "MODES", "RRFT_FULL_UNCERTAINTY_REALIZATIONS", "RrftBoundsWarning",
           "StoredPointMean", "StoredPointMedian",
           "check_no_antecedent_offset", "check_rain_units", "check_realizations_per_chunk",
           "generate_rainfall_frequency", "magnitude_events_per_realization"]

EVENT_DATE_DAY_STREAM = "EventDate.Day"
"""The stream of the uniform that picks each event's day within its drawn month (``event_dates=True``)."""

EVENT_DATES = "uniform-in-month"
"""The day rule of the event dates, recorded as ``configuration.event_dates.day``."""

RRFT_FULL_UNCERTAINTY_REALIZATIONS = (10, 1000)
"""The realization range of RRFT's full-uncertainty sampling (Algorithm 2): an interface limit, not a
statistical one. ``generate_rainfall_frequency`` warns outside it and still generates."""


_TICKS_PER_DAY = 864_000_000_000


class RrftBoundsWarning(UserWarning):
    """A realization count outside the RRFT interface's range: the recipe is generated, the warning says so."""


def check_realizations_per_chunk(realizations_per_chunk, mode: str) -> int | None:
    """Return a checked ``realizations_per_chunk`` (None keeps the default of 64 realizations per chunk).

    Parameters
    ----------
    realizations_per_chunk : int or None
        Whole realizations per recipe chunk.
    mode : str
        The recipe's mode; only ``FullUncertainty`` recipes are cut into realizations.

    Returns
    -------
    int or None
        The checked count, or None.

    Raises
    ------
    TypeError
        If it is not an integer.
    ValueError
        If it is not positive, or the recipe is a single pass.
    """
    if realizations_per_chunk is None:
        return None
    if isinstance(realizations_per_chunk, (bool, np.bool_)):
        raise TypeError("realizations_per_chunk must be a positive integer or None.")
    try:
        count = operator.index(realizations_per_chunk)
    except TypeError:
        raise TypeError("realizations_per_chunk must be a positive integer or None.") from None
    if count < 1:
        raise ValueError("realizations_per_chunk must be a positive integer or None.")
    if mode != "FullUncertainty":
        raise ValueError(f"realizations_per_chunk cuts FullUncertainty recipes into whole realizations; a {mode} "
                         "recipe is one realization (Recipe.rechunk sets its strata per chunk).")
    return count


@dataclass(frozen=True)
class StoredPointMean:
    """An immutable stored mean from an uncertain source, for point-estimate recipes.

    Parameters
    ----------
    aeps : sequence of float
        Original descending exceedance nodes; no resampling or extrapolation.
    values : sequence of float
        Stored mean depths, ascending and finite, at exactly those nodes.
    unit_system : UnitSystem or str
        Source depth units.
    duration_hours : float
        Source duration in hours, positive and finite.
    depth_basis : DepthBasis or str
        Point or basin-average depths.
    source_content_hash : str
        Source holder's canonical configuration SHA-256, excluding display identity.
    source_ensemble_sha256 : str
        SHA-256 of the stored parameter rows and weights in declared order.

    Raises
    ------
    ValueError
        If a descriptor, digest or stored table is invalid.

    Notes
    -----
    This transfers an existing estimate. It neither estimates an ensemble nor serves
    uncertainty realizations. Shared Numerics evaluates the exact stored nodes using
    normal-Z probability interpolation, untransformed depths and held end nodes.
    """

    aeps: tuple[float, ...]
    values: tuple[float, ...]
    unit_system: UnitSystem
    duration_hours: float
    depth_basis: DepthBasis
    source_content_hash: str
    source_ensemble_sha256: str

    def __post_init__(self):
        """Detach the inputs and validate the immutable stored representation."""
        for name in ("aeps", "values"):
            object.__setattr__(self, name, tuple(float(v) for v in getattr(self, name)))
        object.__setattr__(self, "unit_system", UnitSystem(self.unit_system))
        object.__setattr__(self, "depth_basis", DepthBasis(self.depth_basis))
        object.__setattr__(self, "duration_hours", float(self.duration_hours))
        if not math.isfinite(self.duration_hours) or self.duration_hours <= 0:
            raise ValueError("duration_hours must be finite and positive.")
        for name in ("source_content_hash", "source_ensemble_sha256"):
            value = getattr(self, name)
            if not isinstance(value, str) or len(value) != 64 or any(c not in "0123456789abcdef" for c in value):
                raise ValueError(f"{name} must be a lower-case SHA-256.")
        a, v = np.asarray(self.aeps), np.asarray(self.values)
        if (len(a) < 2 or a.shape != v.shape or np.any(~np.isfinite(a)) or
                np.any(~np.isfinite(v)) or np.any(a <= 0) or np.any(a >= 1) or
                np.any(np.diff(a) >= 0) or np.any(np.diff(v) < 0) or np.any(v < 0)):
            raise ValueError("Stored point mean needs descending aeps and ascending finite nonnegative values.")
        if not self.sample_function().parameters_valid:
            raise ValueError("Stored point mean is not a valid Numerics table.")

    @property
    def variable(self):
        """The precipitation-depth quantity of this stored mean."""
        return FrequencyVariable.PRECIPITATION_DEPTH

    @property
    def provenance(self):
        """Source and exact table identities, independent of display names."""
        payload = np.asarray([self.aeps, self.values], dtype="<f8").tobytes()
        return {"representation": "stored-point-mean-v1", "source_is_uncertain": True,
                "source_content_hash": self.source_content_hash,
                "source_ensemble_sha256": self.source_ensemble_sha256,
                "table_sha256": hashlib.sha256(payload).hexdigest(),
                "x_transform": "None", "probability_transform": "NormalZ", "extrapolation": "None"}

    def content_hash(self):
        """Return the combined descriptor, source and numerical table SHA-256.

        Returns
        -------
        str
            Lower-case digest covering units, duration, basis and provenance.
        """
        record = {**self.provenance, "unit_system": self.unit_system.value,
                  "duration_hours": self.duration_hours, "depth_basis": self.depth_basis.value}
        return hashlib.sha256(json.dumps(record, sort_keys=True, separators=(",", ":")).encode()).hexdigest()

    def sample_function(self):
        """Return a detached Numerics table over the exact stored mean.

        Returns
        -------
        EmpiricalDistribution
            Normal-Z table with untransformed depths and held end nodes.
        """
        return create_tabulated_curve(self.aeps, self.values)

    def to_document(self):
        """Persist exact expected-probability nodes with a versioned, checked identity.

        The document retains original stored AEPs without inferring them from
        rounded nonexceedance nodes. It contains no parameter ensemble.

        Returns
        -------
        dict
            The ``stochastics.recipe.stored-point-mean`` 1.0 document, with its provenance and content hash.
        """
        return {"contract": "stochastics.recipe.stored-point-mean", "version": "1.0",
                "aeps": list(self.aeps), "values": list(self.values),
                "unit_system": self.unit_system.value, "duration_hours": self.duration_hours,
                "depth_basis": self.depth_basis.value, "source_content_hash": self.source_content_hash,
                "source_ensemble_sha256": self.source_ensemble_sha256,
                "provenance": self.provenance, "content_hash": self.content_hash()}

    @classmethod
    def from_document(cls, document):
        """Read and authenticate an exact persisted expected-probability table.

        Parameters
        ----------
        document : Mapping
            A ``stochastics.recipe.stored-point-mean`` 1.0 document as ``to_document`` writes it.

        Returns
        -------
        StoredPointMean
            The table the document holds.

        Raises
        ------
        ValueError
            If the contract, version or field set differ, a field is invalid, or the recorded provenance or
            content hash does not match the table.
        """
        fields = {"contract", "version", "aeps", "values", "unit_system", "duration_hours", "depth_basis",
                  "source_content_hash", "source_ensemble_sha256", "provenance", "content_hash"}
        if (set(document) != fields or document["contract"] != "stochastics.recipe.stored-point-mean" or
                document["version"] != "1.0"):
            raise ValueError("Unsupported stored point mean document contract, version or fields.")
        value = cls(**{name: document[name] for name in fields - {"contract", "version", "provenance", "content_hash"}})
        if value.provenance != document["provenance"] or value.content_hash() != document["content_hash"]:
            raise ValueError("Stored point mean document differs from its exact table/source identity.")
        return value


MODES = ("PointEstimate", "Predictive", "FullUncertainty")
"""The modes ``generate_rainfall_frequency`` generates, each in its stream layout."""

_FORCING_STREAMS = ("Magnitude", "Seasonality", "Patterns")
_INT32_MAX = 2**31 - 1


"""The .NET ``double.NaN`` bit pattern, the fitness recorded on drawn parameter rows."""


def magnitude_events_per_realization(magnitude: MagnitudeStratification, events_per_bin: int) -> int:
    """Return the events of one realization of a rainfall-frequency run: its magnitude bins times the quota.

    The bin count is the initialized copy's, as ``generate_rainfall_frequency`` initializes its own; it is the
    recipe's ``events_per_realization``, so a cloud-compute manifest can size its event jobs before the plan runs.

    Parameters
    ----------
    magnitude : stochastics.sampling.stratify.MagnitudeStratification
        The magnitude stratification; a copy is initialized, so the caller's is unchanged.
    events_per_bin : int
        The events per magnitude bin, positive.

    Returns
    -------
    int
        ``number_of_bins * events_per_bin``.

    Raises
    ------
    ValueError
        If ``events_per_bin`` is not a positive integer.
    """
    if isinstance(events_per_bin, (bool, np.bool_)) or operator.index(events_per_bin) <= 0:
        raise ValueError("events_per_bin must be a positive integer.")
    strata = magnitude.clone()
    strata.initialize()
    return int(strata.number_of_bins) * operator.index(events_per_bin)


def check_no_antecedent_offset(grid: GridDeclaration, design: str) -> None:
    """Refuse a grid with an antecedent offset in a frequency design (code ``antecedent-offset``).

    Parameters
    ----------
    grid : GridDeclaration
        The routing grid.
    design : str
        The design named in the message.

    Raises
    ------
    RecipeValidationError
        Code ``antecedent-offset`` when ``grid.antecedent_offset_steps`` is not zero: rainfall- and
        volume-frequency recipes start each event at its first step (only storm transposition leads with an
        antecedent period).
    """
    if grid.antecedent_offset_steps != 0:
        raise RecipeValidationError(
            "antecedent-offset", f"A {design} recipe starts each event at its first step; grid.antecedent_offset_steps "
                                 f"must be zero (got {grid.antecedent_offset_steps}). Only storm-transposition recipes "
                                 "lead with an antecedent period.")


def check_rain_units(units) -> None:
    """Refuse forcing units a rainfall-frequency recipe does not rain on (code ``pool-rain`` for a pool).

    Parameters
    ----------
    units : ForcingUnitTable
        The prepared units.

    Raises
    ------
    RecipeValidationError
        Code ``pool-rain`` when a unit is a reservoir pool: rain on a pool's surface is not a recipe decision of
        the frequency designs (a model applies it from the sub-basin rain).
    ValueError
        If the table is empty or holds another non-subbasin unit.
    """
    if not isinstance(units, ForcingUnitTable) or not units.rows:
        raise ValueError("units must be a nonempty prepared subbasin table.")
    kinds = np.asarray(units["kind"])
    if np.any(kinds == "reservoir_pool"):
        raise RecipeValidationError(
            "pool-rain", "Rain on a reservoir pool is not a decision of the rainfall-frequency designs: the units "
                         "must be sub-basins (a model that rains on a pool applies it from the sub-basin rain).")
    if np.any(kinds != "subbasin"):
        raise ValueError("units must be a nonempty prepared subbasin table.")


def generate_rainfall_frequency(*, curve: FrequencyCurve | TabularFrequencyCurve | StoredPointMean | StoredPointMedian,
                               magnitude: MagnitudeStratification,
                               grid: GridDeclaration, patterns: PatternSummaryTable,
                               units: ForcingUnitTable, events_per_bin: int, master_seed: int,
                               seasonality: Sequence[float], areal_reduction: ArealReductionFactor | None = None,
                               slots: RandomSlotTable | RandomSlotsDocument | None = None,
                               scaling_mode: str = "entire_pattern",
                               mode: str = "PointEstimate", model_configuration_hash: str | None = None,
                               realizations: int | None = None, epistemic_scheme: str = "LatinHypercube",
                               areal_reduction_uncertainty: ArealReductionSource | None = None,
                               seasonality_uncertainty: SeasonalitySource | None = None,
                               per_event_seam: bool | None = None,
                               level_grids: Sequence[Mapping[str, Any]] | None = None,
                               sampling_plan=None, realizations_per_chunk: int | None = None,
                               event_dates: bool = False) -> Recipe:
    """Generate a complete Mode 2 event recipe without routing, in any of the three uncertainty modes.

    The decisions are drawn in the mode's stream layout:
    ``PointEstimate`` and ``Predictive`` in the ``stochastics-single-pass-v1`` layout (``SampleEventInputs``: one
    table of ``bins * events_per_bin`` draws per stream), ``FullUncertainty`` in the
    ``stochastics-full-uncertainty-v1`` layout (``ProcessRealization``: one generator per realization, seeded from the
    stream's seed vector). The knowledge-uncertainty draws come from ``stochastics.knowledge``
    (``draw_knowledge``), one per realization in ``FullUncertainty`` and one per event in ``Predictive``.

    Parameters
    ----------
    curve : FrequencyCurve, TabularFrequencyCurve, StoredPointMean or StoredPointMedian
        The precipitation-depth curve; units and duration must match the grid. ``PointEstimate``: a certain
        curve, or the explicitly exported stored mean of an uncertain source, or its native co-monotonic table
        median (a median is not an expected-probability mean). ``Predictive`` and ``FullUncertainty``: a
        certain curve, an estimated uncertain curve (its served ensemble's rows are the ``curve_row`` values) or
        a tabular curve, realized co-monotonically at the model's declared ``FrequencyCurve`` percentile slot
        (consumer ``FrequencyCurve`` of the epistemic design; the recipe carries ``pct__FrequencyCurve``,
        ``curve_row`` -1 and no ensemble digest).
    magnitude : MagnitudeStratification
        Bin and within-bin configuration; a private clone is initialized.
    grid : GridDeclaration
        Holder-declared prepared routing grid, with zero antecedent offset.
    patterns : PatternSummaryTable
        Holder-produced storm summaries, on that grid and in declared order.
    units : ForcingUnitTable
        Subbasin bindings for the prepared patterns.
    events_per_bin : int
        Positive number of draws in each bin (per realization in ``FullUncertainty``).
    master_seed : int
        The master seed in ``[0, 2**31)``.
    seasonality : sequence of float
        Twelve nonnegative month weights, normalized in declared order.
    areal_reduction : ArealReductionFactor or None, optional
        Required for point depths; absent for basin-average depths.
    slots : RandomSlotTable, RandomSlotsDocument or None, optional
        Model-declared slots. Event-cadence uniform and seed slots in every mode (grouped uniform slots use the
        group as their stream name and keep one equal-valued column per slot); realization-cadence percentile and
        row slots in ``Predictive`` (per event) and ``FullUncertainty`` (per realization). A document also
        supplies ``per_event_seam``.
    scaling_mode : str, default "entire_pattern"
        ``entire_pattern`` or ``peak_duration_window``.
    mode : str, default "PointEstimate"
        ``PointEstimate``, ``Predictive`` or ``FullUncertainty``.
    model_configuration_hash : str or None, optional
        Holder-declared lower-case SHA-256 binding the recipe to its routing configuration.
        Native replay requires this persisted identity and checks it independently.
    realizations : int or None, optional
        The realization count R, required in ``FullUncertainty`` (absent or 1 otherwise).
    epistemic_scheme : str, default "LatinHypercube"
        The epistemic design of the percentile consumers (``LatinHypercube`` or ``MonteCarlo``).
    areal_reduction_uncertainty : ArealReductionSource or None, optional
        The uncertain areal-reduction curve of a point-depth curve (consumer ``ArealReduction``); its
        realization's factor at the critical duration replaces the fixed factor.
    seasonality_uncertainty : SeasonalitySource or None, optional
        The seasonality source (``WilsonScore`` or ``Dirichlet``); its realization's PMF draws the months.
    per_event_seam : bool or None, optional
        The model's random-slots declaration of ``per_event_seam`` (taken from a ``RandomSlotsDocument`` when
        None). Recorded as ``inputs.per_event_seam`` when true.
    level_grids : sequence of mapping or None, optional
        ``FullUncertainty`` only: the holder's common level grids, one ``{"target": ..., "levels": ...}`` entry per
        recording target in its target order, recorded as the manifest's ``assembly.level_grids``. A holder
        whose grids are auto-ranged needs them to replay the recipe; the generator never computes them, since they
        come from routed outcomes.
    sampling_plan : SamplingPlan, dict or None, optional
        Opt-in fixed assignments or design settings. The plan owns KU/NV methods,
        stream assignments and replay identity; unsupported Predictive plans are refused.
    realizations_per_chunk : int, optional
        Whole realizations per recipe chunk of a ``FullUncertainty`` recipe (default 64, ``Recipe.rechunk``); the
        decisions and the fingerprint do not depend on it.
    event_dates : bool, default False
        Give each event a calendar date on the grid's anchor year (2001 by default; a leap anchor year is refused,
        so no event falls on 29 February): its month is the one the
        ``Seasonality`` stream draws, and its day is uniform within that month, ``1 + min(floor(u n), n - 1)`` of the
        month's ``n`` days, ``u`` from the stream ``EventDate.Day`` (one uniform per event in the recipe's stream
        layout, drawn for every event, routed or not). The date, at 00:00, is written as ``driver_date`` (with
        ``driver_position`` -1 and ``driver_source`` 0, synthetic) and as the event's ``event_start``, and the
        manifest records ``configuration.event_dates`` = ``{"day": "uniform-in-month", "year": <anchor year>}``.
        Every other decision and stream is unchanged; without it the recipe is unchanged byte for byte. A recipe with
        event dates can take initial conditions (``stochastics.recipe.initial_conditions.add_initial_conditions``)
        and a record-read temperature (``stochastics.recipe.temperature.with_record_temperature``).

    Returns
    -------
    Recipe
        Validated immutable decision tables, input hashes, stream names and configuration.

    Raises
    ------
    TypeError
        If a typed input or integer is invalid, ``realizations_per_chunk`` included.
    ValueError
        For inconsistent units/duration, unsupported modes/slots/sources, invalid probabilities,
        empty seasonal pools or nonrepresentable values; ``event_dates`` on a leap anchor year; a tabular curve
        without the declared ``FrequencyCurve`` percentile slot, or that slot without a tabular curve; a ``realizations_per_chunk`` that is not positive or
        is given for a single pass. A zero MT uniform in a model slot is refused by the recipe contract, never
        clamped or redrawn.
    RecipeValidationError
        Code ``antecedent-offset`` for a grid with an antecedent offset; code ``pool-rain`` for a reservoir-pool
        unit. Code ``cadence-seam`` for a ``Predictive`` recipe of realization-cadence slots whose model does not
        declare ``per_event_seam``.
        Code ``assembly`` for ``level_grids`` outside ``FullUncertainty`` or a malformed entry.
    KnowledgeError
        From ``draw_knowledge`` (for example ``pool-dual-use``).
    RuntimeError
        If a native quantile or target/peak scale is not representable.

    Warns
    -----
    RrftBoundsWarning
        A ``FullUncertainty`` realization count outside ``RRFT_FULL_UNCERTAINTY_REALIZATIONS``.

    Notes
    -----
    The streams and their consumers:

    - ``Magnitude`` (bin-major), ``Seasonality``, ``Patterns``: ``SampleEventInputs`` single-pass tables, or the
      per-realization generators of ``ProcessRealization`` seeded from ``CreateSeedVector``;
    - ``StartingPool:{token}`` (or ``StartingPools`` when comonotonic) and ``ReservoirUncertainty:{token}``: the
      same, the reservoir seeds drawn as ``Next(1, int.MaxValue)`` at every event, skipped ones included;
    - ``Epistemic`` (or ``Epistemic:{consumer}``), ``FrequencyCurve.Uncertainty``, ``Seasonality.Uncertainty``,
      ``Parameters.Uncertainty`` and ``StartingPool:{token}.Uncertainty``: ``InitializeUncertaintySources`` at
      the realization count (``FullUncertainty``) or the event count (``Predictive``).

    A realization's knowledge values apply to all its events; a ``Predictive`` event reads draw e, its own.
    """
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}; got {mode!r}.")
    if model_configuration_hash is not None and (
            not isinstance(model_configuration_hash, str) or len(model_configuration_hash) != 64 or
            any(character not in "0123456789abcdef" for character in model_configuration_hash)):
        raise ValueError("model_configuration_hash must be a lower-case SHA-256 or None.")
    knowledge = mode != "PointEstimate"
    if isinstance(curve, (StoredPointMean, StoredPointMedian)) and knowledge:
        raise ValueError("A stored point table transfers a PointEstimate input; Predictive and FullUncertainty "
                         "recipes take the curve itself (a certain, an estimated uncertain or a tabular curve).")
    if mode == "FullUncertainty":
        if realizations is None or isinstance(realizations, (bool, np.bool_)) or operator.index(realizations) < 1:
            raise ValueError("A FullUncertainty recipe needs a positive integer number of realizations.")
        realizations = operator.index(realizations)
    elif realizations not in (None, 1) or isinstance(realizations, (bool, np.bool_)):
        raise ValueError(f"A {mode} recipe holds one realization; realizations must be absent or 1.")
    else:
        realizations = 1
    realizations_per_chunk = check_realizations_per_chunk(realizations_per_chunk, mode)
    curve_types = (FrequencyCurve, TabularFrequencyCurve) if knowledge else (FrequencyCurve, StoredPointMean,
                                                                              StoredPointMedian)
    if isinstance(curve, TabularFrequencyCurve) and not knowledge:
        raise ValueError("A tabular curve is percentile-driven; a PointEstimate recipe takes its StoredPointMedian.")
    if not isinstance(curve, curve_types) or not isinstance(magnitude, MagnitudeStratification):
        raise TypeError("curve must be FrequencyCurve, StoredPointMean or StoredPointMedian (PointEstimate) or "
                        "FrequencyCurve or TabularFrequencyCurve (Predictive, FullUncertainty), and magnitude must be "
                        "MagnitudeStratification.")
    magnitude.require_recipe_rule()
    if not isinstance(grid, GridDeclaration) or not isinstance(patterns, PatternSummaryTable):
        raise TypeError("grid and patterns must be GridDeclaration and PatternSummaryTable.")
    check_rain_units(units)
    if isinstance(events_per_bin, (bool, np.bool_)) or operator.index(events_per_bin) <= 0:
        raise ValueError("events_per_bin must be a positive integer.")
    events_per_bin = operator.index(events_per_bin)
    if isinstance(master_seed, (bool, np.bool_)) or not 0 <= operator.index(master_seed) < 2**31:
        raise ValueError(f"master_seed must be an integer in [0, 2**31); got {master_seed!r}.")
    master_seed = operator.index(master_seed)
    if scaling_mode not in PATTERN_SCALING_MODES:
        raise ValueError(f"scaling_mode must be one of {PATTERN_SCALING_MODES}.")
    check_no_antecedent_offset(grid, "rainfall-frequency")
    if grid.critical_steps > grid.window_steps - 1:
        raise ValueError("The critical duration cannot exceed the event window less its start instant (one time "
                         "step).")
    uncertain_curve = isinstance(curve, FrequencyCurve) and curve.is_uncertain
    if uncertain_curve and not knowledge:
        raise ValueError("curve must be certain in the PointEstimate generator.")
    if (curve.variable != FrequencyVariable.PRECIPITATION_DEPTH or
            curve.unit_system.value != grid.unit_system or curve.duration_hours != grid.critical_duration_hours):
        raise ValueError("curve quantity, units and duration must match the precipitation grid.")
    if isinstance(curve, (FrequencyCurve, TabularFrequencyCurve)):
        valid, messages = curve.validate()
        if not valid:
            raise ValueError("curve is invalid: " + " ".join(messages))
    if magnitude.tail_bin and not uncertain_curve:
        # An uncertain curve's realizations are parametric rows; a certain, tabular or stored point curve is read
        # through its own table, which must reach the tail bin's draws.
        from stochastics.apply.frequency import check_tail_bin_support
        check_tail_bin_support(curve.sample_function(), magnitude)
    ensemble = None
    if uncertain_curve:
        ensemble = curve.stored_ensemble if curve.is_estimated else None
        if ensemble is None:
            raise ValueError("An uncertain curve must be estimated (or carry an imported ensemble) before its "
                             "realizations can be served.")
    if (not patterns.rows or np.any(patterns["kind"] != "storm") or
            np.any(patterns["value_unit"] != grid.depth_unit) or np.any(patterns["peak_value"] <= 0) or
            np.any(patterns["peak_start_step"] + grid.critical_steps
                   > grid.window_steps)):
        raise ValueError("patterns must have positive storm peaks, matching depth units and supported grid windows.")
    if not knowledge and (areal_reduction_uncertainty is not None or seasonality_uncertainty is not None):
        raise ValueError("Knowledge-uncertainty sources belong to Predictive and FullUncertainty recipes; a "
                         "PointEstimate recipe uses the fixed inputs.")
    if epistemic_scheme not in EPISTEMIC_SCHEMES:
        raise ValueError(f"epistemic_scheme must be one of {EPISTEMIC_SCHEMES}; got {epistemic_scheme!r}.")
    arf = 1.0
    if curve.depth_basis == DepthBasis.POINT:
        if not isinstance(areal_reduction, ArealReductionFactor):
            raise ValueError("areal_reduction is required for a point-depth curve.")
        valid, messages = areal_reduction.validate()
        if not valid:
            raise ValueError("areal_reduction is invalid: " + " ".join(messages))
        arf = areal_reduction.get_factor(grid.critical_duration_hours)
        if not math.isfinite(arf) or arf <= 0:
            raise ValueError("areal_reduction must resolve to a finite positive factor.")
    elif areal_reduction is not None:
        raise ValueError("areal_reduction must be absent for a basin-average curve.")
    if areal_reduction_uncertainty is not None:
        if not isinstance(areal_reduction_uncertainty, ArealReductionSource):
            raise TypeError("areal_reduction_uncertainty must be an ArealReductionSource.")
        if curve.depth_basis != DepthBasis.POINT:
            raise ValueError("areal_reduction_uncertainty must be absent for a basin-average curve.")
        valid, messages = areal_reduction_uncertainty.validate()
        if not valid:
            raise ValueError("areal_reduction_uncertainty is invalid: " + " ".join(messages))
    if sampling_plan is not None and mode == "Predictive":
        raise ValueError("The fixed nested sampling plan supports PointEstimate and FullUncertainty; Predictive is unchanged.")
    if seasonality_uncertainty is not None:
        if not isinstance(seasonality_uncertainty, SeasonalitySource):
            raise TypeError("seasonality_uncertainty must be a SeasonalitySource.")
        valid, messages = seasonality_uncertainty.validate()
        if not valid:
            raise ValueError("seasonality_uncertainty is invalid: " + " ".join(messages))
    months = np.asarray(seasonality, dtype=np.float64)
    if months.shape != (12,) or np.any(~np.isfinite(months)) or np.any(months < 0):
        raise ValueError("seasonality must contain twelve finite nonnegative month weights.")
    pmf, month_cdf = _cumulative(months, "seasonality")
    pools = _template_pools(patterns, pmf if seasonality_uncertainty is None else None)

    if not isinstance(event_dates, (bool, np.bool_)):
        raise TypeError("event_dates must be a boolean.")
    event_dates = bool(event_dates)
    if event_dates and calendar.isleap(grid.anchor_year):
        raise ValueError(f"event_dates draws days on the grid's anchor year, which must not be a leap year (no 29 "
                         f"February); got anchor_year {grid.anchor_year}.")
    if per_event_seam is not None and not isinstance(per_event_seam, bool):
        raise TypeError("per_event_seam must be a boolean or None.")
    declared_seam = bool(per_event_seam)
    if isinstance(slots, RandomSlotsDocument):
        if per_event_seam is not None and per_event_seam != slots.per_event_seam:
            raise ValueError("per_event_seam differs from the random-slots declaration's.")
        declared_seam = slots.per_event_seam
        slots = slots.slots
    slots = RandomSlotTable.empty() if slots is None else slots
    if not isinstance(slots, RandomSlotTable):
        raise TypeError("slots must be a RandomSlotTable or a RandomSlotsDocument.")
    slot_entries = slots.lookup()
    if slots.rows:
        row_weights = slots["row_weights"]
        for index, name in enumerate(slots["slot"].tolist()):
            slot_entries[name]["row_weights"] = row_weights[index]
    event_slots = {}
    for name, entry in slot_entries.items():
        if entry["cadence"] != "event" or entry["kind"] in RECORD_READ_KINDS:
            continue  # initial-condition and record slots are supplied from a state record, never drawn here
        if entry["kind"] not in ("uniform", "seed"):
            raise ValueError("slots support event-cadence uniform and seed inputs and realization-cadence "
                             f"percentile and row inputs; slot {name!r} is an event-cadence {entry['kind']} slot.")
        if entry["kind"] == "seed" and entry["group"]:
            raise ValueError("slots cannot group seed inputs.")
        if entry["group"] in slot_entries:
            raise ValueError("A slots group cannot have the same name as an independent slot.")
        event_slots[name] = entry
    percentile_consumers, row_slots = _knowledge_slots(slot_entries, mode)
    _check_frequency_curve_slot(isinstance(curve, TabularFrequencyCurve), percentile_consumers)
    if mode == "Predictive" and (percentile_consumers or row_slots) and not declared_seam:
        raise RecipeValidationError(
            "cadence-seam", "A Predictive recipe supplies realization-cadence slots per event only to a model whose "
                            "random-slots declaration sets per_event_seam; this model declares none.")

    strata = magnitude.clone()
    strata.initialize()
    per_realization = strata.number_of_bins * events_per_bin
    count = realizations * per_realization
    if count > np.iinfo(np.int32).max:
        raise ValueError("events_per_bin times the bin count times the realizations must fit int32.")
    layout = "stochastics-full-uncertainty-v1" if mode == "FullUncertainty" else "stochastics-single-pass-v1"
    plan = None

    def seed_of(name: str) -> int:
        """Return a stream's seed at the master seed."""
        if plan is not None:
            return plan.ku_seed(name)
        return derive_seed(master_seed, name)

    # Knowledge draws: one per realization (FullUncertainty) or per event (Predictive).
    draws = None
    config = None
    if knowledge:
        if areal_reduction_uncertainty is not None:
            percentile_consumers.append(PercentileConsumer("ArealReduction"))
        config = KnowledgeConfig(
            scheme=epistemic_scheme, percentile_consumers=tuple(percentile_consumers), row_slots=tuple(row_slots),
            curve_weights=None if ensemble is None else ensemble.row_weights,
            areal_reduction=areal_reduction_uncertainty, critical_duration_hours=grid.critical_duration_hours,
            seasonality=seasonality_uncertainty, fixed_areal_factor=arf, fixed_seasonality=months)
    if sampling_plan is not None:
        from stochastics.recipe.sampling_plan import bind_plan
        ku_names = [c.consumer for c in percentile_consumers] + [r.stream for r in row_slots]
        ku_seeds = []
        if ensemble is not None:
            ku_names.append("FrequencyCurve.Uncertainty")
        if isinstance(curve, TabularFrequencyCurve):
            ku_seeds.append("FrequencyCurve.Uncertainty")
        if areal_reduction_uncertainty is not None:
            ku_seeds.append("ArealReduction.Uncertainty")
        if seasonality_uncertainty is not None:
            ku_seeds.append("Seasonality.Uncertainty")
        uniform_names = set(_FORCING_STREAMS)
        seed_names = set()
        for name, entry in event_slots.items():
            (uniform_names if entry["kind"] == "uniform" else seed_names).add(entry["group"] or name)
        source = seasonality_uncertainty
        seasonality_record = (None if source is None else
            {"type": "Dirichlet", "alpha": source.alpha.tolist()} if source.type == "Dirichlet" else
            {"type": "WilsonScore", "month_counts": source.month_counts.tolist(),
             "confidence_level": source.confidence_level})
        binding = {"family": "rainfall-frequency", "mode": mode, "magnitude": strata.to_dict(),
                   "grid": grid.fingerprint, "patterns": patterns.content_sha256, "units": units.content_sha256,
                   "slots": slots.content_sha256, "curve": curve.content_hash(),
                   "ensemble": None if ensemble is None else _ensemble_sha256(curve),
                   "seasonality": months.tolist(), "seasonality_uncertainty": seasonality_record,
                   "areal_reduction": None if areal_reduction is None else areal_reduction.to_dict(),
                   "areal_reduction_uncertainty": None if areal_reduction_uncertainty is None else
                       {"curve": areal_reduction_uncertainty.curve.to_dict(),
                        "extrapolation": int(areal_reduction_uncertainty.extrapolation)},
                   "scaling_mode": scaling_mode, "model_configuration_hash": model_configuration_hash,
                   "ku_source_methods": {name: "existing-source-at-explicit-run-seed" for name in ku_seeds}}
        if event_dates:
            uniform_names.add(EVENT_DATE_DAY_STREAM)
            binding["event_dates"] = EVENT_DATES
        plan = bind_plan(sampling_plan, master_seed=master_seed, realizations=realizations,
                         counts=[events_per_bin]*strata.number_of_bins,
                         masses=[b.weight for b in strata.stratification_bins], binding=binding,
                         ku_streams=ku_names, ku_seed_streams=ku_seeds,
                         nv_streams=sorted(uniform_names), seed_streams=sorted(seed_names))
        epistemic_scheme = plan.to_document()["ku"]["method"]
        layout = "stochastics-plan-v1"
    if knowledge:
        draws = draw_knowledge(config, realizations if mode == "FullUncertainty" else per_realization,
                               master_seed, sampling_plan=plan)

    # Realization curves, keyed by the draw they belong to.
    tabular = None
    if isinstance(curve, TabularFrequencyCurve):
        tabular = curve.clone()
        tabular.assign_percentiles(draws.percentiles.column("FrequencyCurve"))
        tabular.initialize(draws.count, seed_of("FrequencyCurve.Uncertainty"))
    ensemble_rows = None if ensemble is None else ensemble.values.tolist()
    row_curves: dict[int, object] = {}

    def skips(probabilities: np.ndarray) -> np.ndarray:
        """Return the skip flag of each probability: a skipped event is never routed and needs no table coverage."""
        return np.array([strata.should_skip(float(p)) for p in probabilities.tolist()], dtype=bool)

    def draw_magnitudes(draw: int | None, probabilities: np.ndarray) -> np.ndarray:
        """Invert probabilities through the curve of a knowledge draw (the point curve for None)."""
        if tabular is not None:
            return _checked_magnitudes(tabular.get_realization(int(draw)), probabilities, skips(probabilities))
        if ensemble_rows is not None:
            row = int(draws.curve_row[draw])
            if row not in row_curves:
                row_curves[row] = family_distribution(curve.parent_distribution, ensemble_rows[row])
            return _checked_magnitudes(row_curves[row], probabilities, skips(probabilities))
        return frequency_magnitudes(curve, probabilities, skipped=skips(probabilities))

    def draw_arf(draw: int) -> float:
        """Return the areal factor of a knowledge draw (the fixed factor without a source)."""
        return float(draws.areal_factor[draw])

    def draw_pmf(draw: int) -> np.ndarray:
        """Return the monthly PMF of a knowledge draw as the source stores it (the configured weights without one)."""
        return draws.seasonality[draw] if seasonality_uncertainty is not None else months

    # Natural-variability uniforms: one table per stream (single pass) or one generator per realization, seeded
    # from the stream's seed vector (full uncertainty).
    def stream_uniforms(name: str) -> np.ndarray:
        """Return the stream's uniforms of every event, in event order."""
        if plan is not None:
            return plan.nv_uniforms(name)
        return _stream_uniforms(master_seed, name, layout, realizations, per_realization)

    def stream_seeds(name: str) -> np.ndarray:
        """Return the stream's event seeds of every event, in event order (``Next(1, int.MaxValue)``)."""
        if plan is not None:
            return plan.nv_seeds(name)
        if layout != "stochastics-full-uncertainty-v1":
            return MersenneTwister(seed_of(name)).next_integers(1, _INT32_MAX, count)
        vector = MersenneTwister(seed_of(name)).next_integers(1, _INT32_MAX, realizations)
        return np.concatenate([MersenneTwister(int(seed)).next_integers(1, _INT32_MAX, per_realization)
                               for seed in vector.tolist()])

    streams = [StreamRecord(name, layout, "stochastics") for name in _FORCING_STREAMS]
    uniforms = {name: stream_uniforms(name) for name in _FORCING_STREAMS}
    probabilities, weights = np.empty(count), np.empty(count)
    for r in range(realizations):
        for index in range(strata.number_of_bins):
            start = r * per_realization + index * events_per_bin
            span = slice(start, start + events_per_bin)
            probabilities[span], weights[span] = strata.sample_bin(index, uniforms["Magnitude"][span])
    realization_of = np.repeat(np.arange(realizations), per_realization)
    # The draw each event reads its knowledge values from: its realization, or itself in Predictive.
    draw_of = realization_of if mode != "Predictive" else np.arange(count)
    if knowledge and seasonality_uncertainty is not None:
        month_values = np.empty(count, dtype=np.int64)
        if mode == "FullUncertainty":
            for r in range(realizations):
                span = slice(r * per_realization, (r + 1) * per_realization)
                month_values[span] = sample_month(draw_pmf(r), uniforms["Seasonality"][span])
        else:
            for e in range(count):
                month_values[e] = sample_month(draw_pmf(e), uniforms["Seasonality"][e:e + 1])[0]
    else:
        month_values = Multinomial.categorical_indices(month_cdf, uniforms["Seasonality"]) + 1
    pattern_ids = _draw_templates(month_values, pools, uniforms["Patterns"])
    from stochastics.apply.frequency import frequency_magnitudes
    if not knowledge or (ensemble_rows is None and tabular is None):
        magnitudes = draw_magnitudes(None, probabilities)
    else:
        magnitudes = np.empty(count)
        if mode == "FullUncertainty":
            for r in range(realizations):
                span = slice(r * per_realization, (r + 1) * per_realization)
                magnitudes[span] = draw_magnitudes(r, probabilities[span])
        elif tabular is not None:
            for e in range(count):
                magnitudes[e:e + 1] = draw_magnitudes(e, probabilities[e:e + 1])
        else:
            for row in np.unique(draws.curve_row).tolist():
                events = np.flatnonzero(draws.curve_row == row)
                magnitudes[events] = draw_magnitudes(int(events[0]), probabilities[events])
    areal = (np.array([draw_arf(int(d)) for d in draw_of.tolist()]) if knowledge
             and areal_reduction_uncertainty is not None else np.full(count, arf))
    targets = magnitudes * areal
    factors = np.array([compute_scale_factor(float(patterns["peak_value"][p]), float(target))
                        for p, target in zip(pattern_ids, targets, strict=True)])
    anchors = np.array([dotnet_ticks(datetime(grid.anchor_year, int(month), grid.anchor_day_of_month))
                        for month in range(1, 13)], dtype=np.int64)
    columns = {
        "event_index": np.arange(count, dtype=np.int64), "realization_id": realization_of.astype(np.int32),
        "event_in_realization": np.tile(np.arange(per_realization, dtype=np.int32), realizations),
        "stratum_id": np.tile(np.repeat(np.arange(strata.number_of_bins, dtype=np.int32), events_per_bin),
                              realizations),
        "weight": weights, "log_weight": np.zeros(count),
        "status": np.array([int(strata.should_skip(p)) for p in probabilities], dtype=np.int8),
        "month": month_values.astype(np.int8), "event_start": anchors[month_values - 1],
        "year_id": np.full(count, -1, dtype=np.int32), "block_id": np.full(count, -1, dtype=np.int32),
        "draw_id": [None] * count, "nonexceedance": probabilities, "magnitude": magnitudes,
        "areal_factor": areal, "target": targets, "pattern_id": pattern_ids,
        "scale_factor": factors,
    }
    if event_dates:
        # The day within the drawn month: one EventDate.Day uniform per event, every event consuming its own.
        day_uniforms = stream_uniforms(EVENT_DATE_DAY_STREAM)
        streams.append(StreamRecord(EVENT_DATE_DAY_STREAM, layout, "stochastics"))
        lengths = np.array([calendar.monthrange(grid.anchor_year, month)[1] for month in range(1, 13)],
                           dtype=np.int64)[month_values - 1]
        days = np.minimum((day_uniforms * lengths).astype(np.int64), lengths - 1)
        firsts = np.array([dotnet_ticks(datetime(grid.anchor_year, month, 1)) for month in range(1, 13)],
                          dtype=np.int64)
        driver = firsts[month_values - 1] + days * _TICKS_PER_DAY
        columns["event_start"] = driver
        columns["driver_date"] = driver
        columns["driver_position"] = np.full(count, -1, dtype=np.int64)
        columns["driver_source"] = np.full(count, DRIVER_SOURCES["synthetic"], dtype=np.int8)
    drawn = {}
    reserved = set(_FORCING_STREAMS) | ({EVENT_DATE_DAY_STREAM} if event_dates else set())
    for name, entry in event_slots.items():
        stream = entry["group"] or name
        if stream in reserved:
            raise ValueError(f"slots stream {stream!r} collides with a forcing stream.")
        if is_knowledge_stream(stream) or (draws is not None and stream in draws.streams):
            raise RecipeValidationError("slot-stream-collision", f"slots stream {stream!r} collides with a "
                                                                 "knowledge-uncertainty stream.")
        if stream not in drawn:
            drawn[stream] = stream_uniforms(stream) if entry["kind"] == "uniform" else stream_seeds(stream)
            streams.append(StreamRecord(stream, layout, "model-slot"))
        columns[("u__" if entry["kind"] == "uniform" else "seed__") + name] = drawn[stream]

    configuration = {"magnitude": strata.to_dict(), "seasonality": months.tolist(),
                     "scaling_mode": scaling_mode,
                     "areal_reduction": None if areal_reduction is None else areal_reduction.to_dict()}
    if event_dates:
        configuration["event_dates"] = {"day": EVENT_DATES, "year": grid.anchor_year}
    curve_inputs = {"frequency_curve_content_hash": curve.content_hash()}
    knowledge_inputs = {}
    if knowledge:
        streams += [StreamRecord(name, layout, "knowledge-uncertainty") for name in draws.streams
                    if name not in reserved]
        record: dict = {"scheme": epistemic_scheme}
        if areal_reduction_uncertainty is not None:
            record["areal_reduction_uncertainty"] = {
                "curve": areal_reduction_uncertainty.curve.to_dict(),
                "extrapolation": int(areal_reduction_uncertainty.extrapolation)}
        if seasonality_uncertainty is not None:
            source = seasonality_uncertainty
            record["seasonality_uncertainty"] = (
                {"type": "Dirichlet", "alpha": source.alpha.tolist()} if source.type == "Dirichlet" else
                {"type": "WilsonScore", "month_counts": source.month_counts.tolist(),
                 "confidence_level": source.confidence_level})
        configuration["knowledge"] = record
        if ensemble is not None:
            curve_inputs["frequency_ensemble_sha256"] = _ensemble_sha256(curve)
        if declared_seam:
            knowledge_inputs["per_event_seam"] = True
        # The recorded PMF: the fixed weights' PMF (draw_knowledge), or a source realization normalized again by
        # its declared-order sum, the PMF the seasonality was sampled from.
        seasonality_rows = (np.stack([_normalized(draw_pmf(d)) for d in range(draws.count)])
                            if seasonality_uncertainty is not None else draws.seasonality)
        if mode == "Predictive":
            # Every source resolves per event: event e is knowledge draw e (its own ku_group).
            ku_group = per_event_groups(count)
            gathered = draws.take(ku_group)
            if ensemble is not None:
                columns["curve_row"] = gathered["curve_row"]
            if seasonality_uncertainty is not None:
                columns["seasonality"] = seasonality_rows
            columns.update({name: values for name, values in gathered.items() if name.startswith(("pct__", "row__"))})
            columns["ku_group"] = ku_group
    elif declared_seam:
        knowledge_inputs["per_event_seam"] = True
    native = numerics_identity()
    manifest = RecipeManifest(
        "rainfall-frequency", mode, "fixed-quota-event", "self-normalized-within-stratum",
        RecipeCounts(realizations, per_realization, strata.number_of_bins, events_per_bin), grid,
        SeedDeclaration(layout, master_seed=master_seed), "stochastics", __version__,
        streams=tuple(streams), numerics_version=native.version, configuration=configuration,
        inputs={"grid_fingerprint": grid.fingerprint, "pattern_table_sha256": patterns.content_sha256,
                "unit_table_fingerprint": units.content_sha256, "slot_table_sha256": slots.content_sha256,
                **curve_inputs, "numerics_assembly_sha256": native.sha256,
                **({"frequency_point_mean": curve.provenance} if isinstance(curve, StoredPointMean) else {}),
                **({"frequency_point_mean_document": curve.to_document()} if isinstance(curve, StoredPointMean) else {}),
                **({"frequency_point_table": curve.to_document()} if isinstance(curve, StoredPointMedian) else {}),
                **({"model_configuration_hash": model_configuration_hash} if model_configuration_hash else {}),
                **knowledge_inputs, **({"sampling_plan": plan.to_document()} if plan is not None else {})},
        assembly=None if level_grids is None else {"level_grids": [dict(entry) for entry in level_grids]},
    )
    if mode == "FullUncertainty":
        realization_table = knowledge_realization_table(draws)
        if seasonality_uncertainty is not None:
            realization_table = RealizationTable({**realization_table.columns, "seasonality": seasonality_rows})
    else:
        realization_table = RealizationTable.single(areal_factor=arf, seasonality=pmf)
    masses = [b.weight for b in strata.stratification_bins]
    # Warned once the recipe is decided: a refused call does not warn.
    if mode == "FullUncertainty" and not (RRFT_FULL_UNCERTAINTY_REALIZATIONS[0] <= realizations
                                          <= RRFT_FULL_UNCERTAINTY_REALIZATIONS[1]):
        import warnings  # noqa: PLC0415

        warnings.warn(f"{realizations} realizations lie outside RRFT full-uncertainty sampling's range of 10 to 1,000 "
                      "(RRFT Algorithm 2); the recipe is generated as asked.", RrftBoundsWarning, stacklevel=2)
    return Recipe.build(manifest, columns, realizations=realization_table,
                        strata=StrataTable({"realization_id": np.repeat(np.arange(realizations, dtype=np.int32),
                                                                        strata.number_of_bins),
                            "stratum_id": np.tile(np.arange(strata.number_of_bins, dtype=np.int32), realizations),
                            "mass": masses * realizations,
                            "events": [events_per_bin] * (strata.number_of_bins * realizations)}),
                        patterns=patterns, units=units, slots=slots, realizations_per_chunk=realizations_per_chunk)
