"""Per-year capacity draws for structures that can fail: dams, levees and breach sites (report RMC-TR-2026-02).

A structure's response curve is read as the distribution of its capacity, so a breach trigger is the curve's inverse
at a uniform deviate. ``add_fragility`` decides those uniforms for a recipe laid over synthetic years (``year_id``)
and the trigger kernel (``stochastics.apply.fragility``) turns them into trigger loads:

- **One capacity per year.** Each structure draws one uniform per synthetic year, and every event of the year
  carries the same value (column ``u__Fragility:<token>``, event cadence). A year fails when any of its events
  reaches the year's capacity, which reproduces the R-S annual failure probability ``int F_C dF_S`` with ``F_S``
  the annual-maximum load distribution. A capacity drawn per event would give each event of the year its own
  chance to meet a weak capacity and inflate the APF (in the report's verification case 0.0711 instead of
  0.0524); a recipe whose every event is its own synthetic year draws per event on purpose.
- **Streams by content.** The uniform of year ``y`` is ``(k_y + 0.5) 2**-32``, ``k_y`` the y-th output of
  ``MersenneTwister(derive_seed(master_seed, "Fragility.Capacity:<token>"))``, so the draws depend only on the
  structure's token, the year and the seed: adding, removing or reordering structures never moves another
  structure's draws, and a longer run keeps the draws of the shorter one.

The designs (``FRAGILITY_DESIGNS``):

- ``independent``: each structure's failure modes are combined by De Morgan's rule, ``1 - prod(1 - F_k)`` (report
  Equation 25), and one uniform per year is drawn for the combined curve.
- ``competing-risks``: each failure mode draws its own uniform per year from ``Fragility.Capacity:<token>.<mode>``
  (column ``u__Fragility:<token>.<mode>``); the structure's trigger is the lowest mode capacity and the governing
  mode is the one that attains it (report Section 7, Algorithm 5). The failure probability equals De Morgan's; the
  design is for mode-specific consequences.
- ``segment-pick-one`` (Method 1): the breach sites of a levee segment each draw their uniform per year, and the
  segment draws one site per year from ``Fragility.Location:<segment>`` (column ``fragility_location__<segment>``,
  site ``min(floor(u K), K - 1)`` of the K sites in token order); only that site can breach that year, at the full
  segment curve (report Section 8, Algorithm 6).
- ``segment-downscale`` (Method 2): each site samples independently from the downscaled curve
  ``1 - (1 - F)^(1/K)`` (report Equation 34), so the union of the K sites fails with the segment's probability.

A percent-height curve (report Section 8.4) is inverted in percent of levee height and converted at each site with
its own toe and top, ``toe + (h / 100) (top - toe)``.

The structures, their curves and the design are recorded in ``configuration.fragility``, so the trigger kernel can
work from the recipe alone. The draws are Stochastics-derived (package-only).
"""

from __future__ import annotations

import operator
import re
from collections.abc import Mapping, Sequence
from dataclasses import replace
from typing import Any

import numpy as np

from stochastics.fragility.curves import ResponseCurve, combine_modes
from stochastics.random import MersenneTwister, derive_seed
from stochastics.recipe.model import RandomSlotTable, Recipe, RecipeValidationError, StreamRecord

__all__ = [
    "CAPACITY_STREAM",
    "FRAGILITY",
    "FRAGILITY_DESIGNS",
    "LOCATION_STREAM",
    "FragilityStructure",
    "add_fragility",
    "capacity_column",
    "capacity_stream",
    "location_column",
    "location_stream",
    "recorded_structures",
    "year_uniforms",
]

FRAGILITY = "fragility"
"""Refusal code: the recipe, the structures and the design do not fit together."""

FRAGILITY_DESIGNS = ("independent", "competing-risks", "segment-pick-one", "segment-downscale")
"""The sampling designs of ``add_fragility``."""

SEGMENT_DESIGNS = ("segment-pick-one", "segment-downscale")
"""The designs over the breach sites of a levee segment."""

CAPACITY_STREAM = "Fragility.Capacity"
"""The stream prefix of a structure's (or one failure mode's) capacity uniforms."""

LOCATION_STREAM = "Fragility.Location"
"""The stream prefix of a segment's breach-site uniforms (``segment-pick-one``)."""

_SLOT = "Fragility"
_TOKEN = re.compile(r"[0-9a-f]{64}#[0-9]+\Z")
_SCALE = 2.0 ** -32


def _fail(message: str) -> None:
    """Raise the refusal."""
    raise RecipeValidationError(FRAGILITY, message)


def _suffix(token: str, mode: str | None) -> str:
    return token if mode is None else f"{token}.{mode}"


def capacity_stream(token: str, mode: str | None = None) -> str:
    """Return the capacity stream of a structure, or of one of its failure modes.

    Parameters
    ----------
    token : str
        The structure's content token ``{sha256hex64}#{occurrence}``.
    mode : str, optional
        The failure mode (``competing-risks``).

    Returns
    -------
    str
        ``Fragility.Capacity:<token>`` or ``Fragility.Capacity:<token>.<mode>``.
    """
    return f"{CAPACITY_STREAM}:{_suffix(token, mode)}"


def capacity_column(token: str, mode: str | None = None) -> str:
    """Return the event column of a structure's (or one failure mode's) capacity uniforms.

    Parameters
    ----------
    token : str
        The structure's content token.
    mode : str, optional
        The failure mode (``competing-risks``).

    Returns
    -------
    str
        ``u__Fragility:<token>`` or ``u__Fragility:<token>.<mode>``.
    """
    return f"u__{_SLOT}:{_suffix(token, mode)}"


def location_stream(segment: str) -> str:
    """Return the breach-site stream of a segment, ``Fragility.Location:<segment>``.

    Parameters
    ----------
    segment : str
        The segment label.

    Returns
    -------
    str
        The stream name.
    """
    return f"{LOCATION_STREAM}:{segment}"


def location_column(segment: str) -> str:
    """Return the event column of a segment's breach site, ``fragility_location__<segment>``.

    Parameters
    ----------
    segment : str
        The segment label.

    Returns
    -------
    str
        The column name.
    """
    return f"fragility_location__{segment}"


def year_uniforms(master_seed: int, stream: str, years: int) -> np.ndarray:
    """Return a stream's uniform of every synthetic year, ``(k_y + 0.5) 2**-32`` on the open interval (0, 1).

    Parameters
    ----------
    master_seed : int
        The master seed, in ``[0, 2**31)``.
    stream : str
        The stream name, passed to ``derive_seed``.
    years : int
        The synthetic year count (non-negative).

    Returns
    -------
    numpy.ndarray
        ``float64``, one uniform per year; year ``y`` is the y-th draw, whatever the year count.
    """
    raw = MersenneTwister(derive_seed(operator.index(master_seed), stream)).gen_rand_int32s(int(years))
    return (np.asarray(raw, dtype=np.float64) + 0.5) * _SCALE


class FragilityStructure:
    """A structure that can fail: its content token, its response curve (or failure modes) and its segment.

    Parameters
    ----------
    token : str
        The structure's content token ``{sha256hex64}#{occurrence}``: its streams are named by it, never by its
        position in a list.
    curve : ResponseCurve or sequence of ResponseCurve
        The structure's response curve, or the curves of its failure modes (one load unit, one geometry, distinct
        ``mode`` labels).
    segment : str, optional
        The levee segment the structure is a breach site of (the segment designs).
    sites : int, default 1
        The number of breach sites the segment curve is spread over, K: every site of a segment declares it, and
        the segment designs refuse a segment whose site count differs.

    Attributes
    ----------
    modes : tuple of ResponseCurve
        The curves as given.
    curve : ResponseCurve
        The structure's curve: the one curve given, or the De Morgan combination of the modes.

    Raises
    ------
    TypeError
        If a curve is not a ``ResponseCurve`` or ``sites`` is not an int.
    ValueError
        If the token is not a content token, no curve is given, mode labels are missing or repeated among
        several curves, the segment label is empty, or ``sites`` is below 1 (or above 1 without a segment).
    """

    token: str
    modes: tuple[ResponseCurve, ...]
    curve: ResponseCurve
    segment: str | None
    sites: int

    def __init__(self, token: str, curve: ResponseCurve | Sequence[ResponseCurve], *, segment: str | None = None,
                 sites: int = 1) -> None:
        if not isinstance(token, str) or not _TOKEN.match(token):
            raise ValueError(f"token must be a content token {{sha256hex64}}#{{occurrence}}; got {token!r}.")
        modes = (curve,) if isinstance(curve, ResponseCurve) else curve
        if isinstance(modes, (str, bytes)) or not isinstance(modes, Sequence):
            raise TypeError("curve must be a ResponseCurve or a sequence of ResponseCurve.")
        modes = tuple(modes)
        if not modes:
            raise ValueError("curve must hold at least one response curve.")
        if any(not isinstance(item, ResponseCurve) for item in modes):
            raise TypeError("curve must be a ResponseCurve or a sequence of ResponseCurve.")
        labels = [item.mode for item in modes]
        if len(modes) > 1 and (None in labels or len(set(labels)) != len(labels)):
            raise ValueError(f"the failure modes of a structure need distinct mode labels; got {labels}.")
        if segment is not None and (not isinstance(segment, str) or not segment):
            raise ValueError(f"segment must be a non-empty string or None; got {segment!r}.")
        if isinstance(sites, bool) or not isinstance(sites, int):
            raise TypeError(f"sites must be an int; got {type(sites).__name__}.")
        if sites < 1 or (sites > 1 and segment is None):
            raise ValueError(f"sites must be 1, or at least 1 on a segment; got {sites}.")
        combined = modes[0] if len(modes) == 1 else combine_modes(list(modes), method="de-morgan")
        for name, value in (("token", token), ("modes", modes), ("curve", combined), ("segment", segment),
                            ("sites", sites)):
            object.__setattr__(self, name, value)

    def __setattr__(self, name: str, value: Any) -> None:
        raise AttributeError("FragilityStructure is immutable.")

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, FragilityStructure):
            return NotImplemented
        return (self.token, self.modes, self.segment, self.sites) == (other.token, other.modes, other.segment,
                                                                      other.sites)

    def __hash__(self) -> int:
        return hash((self.token, self.modes, self.segment, self.sites))

    def __repr__(self) -> str:
        return (f"FragilityStructure({self.token!r}, modes={len(self.modes)}, segment={self.segment!r}, "
                f"sites={self.sites})")

    def to_document(self) -> dict[str, Any]:
        """Return the JSON document of the structure (its curves as ``ResponseCurve.to_dict`` records).

        Returns
        -------
        dict
            ``token``, ``segment``, ``sites`` and ``curves``.
        """
        return {"token": self.token, "segment": self.segment, "sites": self.sites,
                "curves": [item.to_dict() for item in self.modes]}

    @classmethod
    def from_document(cls, document: Mapping[str, Any]) -> FragilityStructure:
        """Read a document written by ``to_document``.

        Parameters
        ----------
        document : collections.abc.Mapping
            The document.

        Returns
        -------
        FragilityStructure
            The structure.
        """
        curves = [ResponseCurve.from_dict(item) for item in document["curves"]]
        return cls(document["token"], curves if len(curves) > 1 else curves[0], segment=document["segment"],
                   sites=int(document["sites"]))


def recorded_structures(recipe: Recipe) -> dict[str, tuple[FragilityStructure, str]]:
    """Return the structures ``add_fragility`` recorded in a recipe, with their designs.

    Parameters
    ----------
    recipe : stochastics.recipe.model.Recipe
        The recipe.

    Returns
    -------
    dict
        Token to ``(structure, design)``, in recording order; empty when the recipe has none.
    """
    if not isinstance(recipe, Recipe):
        raise TypeError("recipe must be a Recipe.")
    block = (recipe.manifest.configuration or {}).get(FRAGILITY) or {}
    return {entry["token"]: (FragilityStructure.from_document(entry), entry["design"])
            for entry in block.get("structures", ())}


def _check_structures(structures: Any, design: str) -> list[FragilityStructure]:
    """Check the structures against the design; return them as a list."""
    if isinstance(structures, (str, bytes)) or not isinstance(structures, Sequence):
        raise TypeError("structures must be a sequence of FragilityStructure.")
    structures = list(structures)
    if not structures:
        raise ValueError("structures must hold at least one structure.")
    if any(not isinstance(item, FragilityStructure) for item in structures):
        raise TypeError("structures must be a sequence of FragilityStructure.")
    tokens = [item.token for item in structures]
    if len(set(tokens)) != len(tokens):
        raise ValueError("structures must have distinct tokens.")
    if design in SEGMENT_DESIGNS:
        lacking = [item.token for item in structures if item.segment is None]
        if lacking:
            raise ValueError(f"the {design} design needs a segment on every structure; {lacking[0]!r} has none.")
        members: dict[str, list[FragilityStructure]] = {}
        for item in structures:
            members.setdefault(item.segment, []).append(item)
        for segment, sites in members.items():
            declared = {item.sites for item in sites}
            if declared != {len(sites)}:
                raise ValueError(f"segment {segment!r} lists {len(sites)} sites but its structures declare sites "
                                 f"{sorted(declared)}; list every breach site of the segment.")
    else:
        placed = [item.token for item in structures if item.segment is not None]
        if placed:
            raise ValueError(f"a segment applies only to the designs {SEGMENT_DESIGNS}; {placed[0]!r} names one.")
    if design == "competing-risks":
        unlabelled = [item.token for item in structures if any(curve.mode is None for curve in item.modes)]
        if unlabelled:
            raise ValueError(f"the competing-risks design needs a mode label on every curve; {unlabelled[0]!r} "
                             "has a curve without one.")
    return structures


def add_fragility(recipe: Recipe, structures: Sequence[FragilityStructure], *, design: str = "independent",
                  master_seed: int | None = None) -> Recipe:
    """Return a recipe with each structure's per-year capacity uniforms (and a segment's breach site) decided.

    Parameters
    ----------
    recipe : stochastics.recipe.model.Recipe
        A materialized single-pass recipe laid over synthetic years: ``counts.synthetic_years`` positive and every
        ``year_id`` in ``[0, synthetic_years)``.
    structures : sequence of FragilityStructure
        The structures, with distinct tokens. Their order is immaterial.
    design : str, default "independent"
        One of ``FRAGILITY_DESIGNS`` (see the module notes).
    master_seed : int, optional
        The seed of the entire fragility block. Defaults to its existing seed when appending structures,
        otherwise to the recipe's seed.

    Returns
    -------
    stochastics.recipe.model.Recipe
        The recipe with the columns ``u__Fragility:<token>`` (``u__Fragility:<token>.<mode>`` for competing risks)
        and ``fragility_location__<segment>`` (``segment-pick-one``), their event-cadence uniform slots, the
        streams and ``configuration.fragility``.

    Raises
    ------
    TypeError
        If an argument has the wrong type.
    ValueError
        If the design is unknown, or the structures do not fit it (a segment design needs every site of each
        segment, with its ``sites`` count; the other designs take no segment; competing risks needs mode labels).
    RecipeValidationError
        With code ``fragility`` when the recipe has no synthetic years (no ``year_id``), is not a single pass, or
        already carries one of the structures, segments, columns or streams.
    """
    if not isinstance(recipe, Recipe):
        raise TypeError("recipe must be a Recipe.")
    if design not in FRAGILITY_DESIGNS:
        raise ValueError(f"design must be one of {FRAGILITY_DESIGNS}; got {design!r}.")
    structures = _check_structures(structures, design)
    manifest = recipe.manifest
    configuration = dict(manifest.configuration or {})
    block = configuration.get(FRAGILITY) or {}
    if master_seed is None:
        master_seed = block.get("master_seed", manifest.seeds.master_seed)
    elif block and master_seed != block.get("master_seed"):
        _fail("master_seed must match the existing fragility block to reproduce all capacity draws.")
    if isinstance(master_seed, bool) or not 0 <= operator.index(master_seed) < 2 ** 31:
        raise ValueError(f"master_seed must be an integer in [0, 2**31); got {master_seed!r}.")
    master_seed = operator.index(master_seed)
    if not recipe.materialized:
        _fail("A declared recipe holds no events to decide capacities for.")
    years = manifest.counts.synthetic_years
    events = recipe.events()
    c = events.columns
    year_id = np.asarray(c["year_id"], dtype=np.int64)
    if manifest.counts.realizations != 1 or not years or year_id.size == 0 or year_id.min() < 0 \
            or year_id.max() >= years:
        _fail("Per-year capacities need a single-pass recipe laid over synthetic years (counts.synthetic_years "
              "positive and every year_id in [0, synthetic_years)); a capacity is drawn once per structure and "
              "year, so a recipe without year_id is refused.")
    recorded = [dict(entry) for entry in block.get("structures", ())]
    segments_recorded = [dict(entry) for entry in block.get("segments", ())]
    taken = {entry["token"] for entry in recorded} & {item.token for item in structures}
    if taken:
        _fail(f"The recipe already carries the structure {sorted(taken)[0]!r}.")

    streams: list[tuple[str, str, str]] = []  # (stream, column, consumer)
    for item in structures:
        if design == "competing-risks":
            for curve in item.modes:
                streams.append((capacity_stream(item.token, curve.mode), capacity_column(item.token, curve.mode),
                                f"fragility capacity of mode {curve.mode!r} (one per synthetic year)"))
        else:
            streams.append((capacity_stream(item.token), capacity_column(item.token),
                            "fragility capacity (one per synthetic year)"))
    segments: dict[str, list[str]] = {}
    for item in structures:
        if item.segment is not None:
            segments.setdefault(item.segment, []).append(item.token)
    known = {entry["segment"] for entry in segments_recorded}
    clash = sorted(set(segments) & known)
    if clash:
        _fail(f"The recipe already carries the segment {clash[0]!r}.")
    existing_streams = {stream.name for stream in manifest.streams}
    new_names = [name for name, _, _ in streams] + ([location_stream(s) for s in segments]
                                                    if design == "segment-pick-one" else [])
    columns = [column for _, column, _ in streams] + ([location_column(s) for s in segments]
                                                      if design == "segment-pick-one" else [])
    repeated = sorted((set(new_names) & existing_streams) | (set(columns) & set(c)))
    if repeated:
        _fail(f"The recipe already carries {repeated[0]!r}.")

    new_columns: dict[str, np.ndarray] = {}
    for name, column, _ in streams:
        new_columns[column] = year_uniforms(master_seed, name, years)[year_id]
    segment_entries = []
    for segment, tokens in segments.items():
        ordered = sorted(tokens)
        entry: dict[str, Any] = {"segment": segment, "design": design, "sites": len(ordered), "tokens": ordered}
        if design == "segment-pick-one":
            u = year_uniforms(master_seed, location_stream(segment), years)
            site = np.minimum((u * len(ordered)).astype(np.int64), len(ordered) - 1)
            new_columns[location_column(segment)] = site[year_id].astype(np.int32)
            entry["stream"] = location_stream(segment)
            streams.append((location_stream(segment), location_column(segment),
                            "fragility breach site of the segment (one per synthetic year)"))
        segment_entries.append(entry)

    slots = _slots_with(recipe.slots, [column[len("u__"):] for _, column, _ in streams if column.startswith("u__")])
    layout = manifest.seeds.stream_layout
    for item in structures:
        stream = capacity_stream(item.token)
        names = [name for name, _, _ in streams if name == stream or name.startswith(stream + ".")]
        recorded.append({**item.to_document(), "design": design, "streams": names})
    configuration[FRAGILITY] = {
        "structures": recorded, "segments": segments_recorded + segment_entries, "master_seed": master_seed,
        "rule": "one capacity uniform per structure (or failure mode) and synthetic year, repeated on every event of "
                "the year; a year fails when an event's load reaches the trigger, the curve inverse at the uniform"}
    inputs = dict(manifest.inputs)
    inputs["slot_table_sha256"] = slots.content_sha256
    new_manifest = replace(manifest, streams=tuple(manifest.streams) + tuple(
        StreamRecord(name, layout, consumer) for name, _, consumer in streams),
        configuration=configuration, inputs=inputs, chunks=(), members={})
    return recipe._with_events(new_manifest, {**dict(c), **new_columns}, slots)


def _slots_with(table: RandomSlotTable, names: Sequence[str]) -> RandomSlotTable:
    """Return the slot table with an event-cadence uniform slot for every name the model has not declared."""
    declared = table.lookup()
    columns = {name: list(values) for name, values in table.columns.items()}
    for name in names:
        entry = declared.get(name)
        if entry is not None:
            if entry["kind"] != "uniform" or entry["cadence"] != "event":
                _fail(f"Slot {name!r} is declared {entry['kind']!r} at {entry['cadence']} cadence; a fragility "
                      "capacity is an event-cadence uniform.")
            continue
        columns["slot"].append(name)
        columns["kind"].append("uniform")
        columns["cadence"].append("event")
        columns["group"].append(None)
        columns["row_count"].append(-1)
        columns["row_weights"].append(np.zeros(0))
    arrays: dict[str, np.ndarray] = {}
    for name, values in columns.items():
        if name == "row_count":
            arrays[name] = np.asarray(values, dtype=np.int32)
        else:
            array = np.empty(len(values), dtype=object)
            array[:] = values
            arrays[name] = array
    return RandomSlotTable(arrays)
