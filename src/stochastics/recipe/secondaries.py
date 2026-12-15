"""Secondary inflow sources as recipe decisions: copula-linked draws and seasonal date-index chains.

A secondary source is an inflow other than the primary event's (a tributary, a regulated release). The package
makes every random decision a secondary needs and records it in the recipe; the model that holds the
secondary's patterns or record applies it.

- **Copula-linked.** Given the primary event's non-exceedance probability ``p`` and a uniform ``v``, the
  conditional uniform is ``u2 = C.InverseCDF(p, v)[1]`` of a bivariate copula from RMC.Numerics
  (``pynumerics.copulas``); the secondary's own marginal maps ``u2`` to a magnitude, which becomes a target
  mean flow over the secondary's critical duration; a month-eligible pattern of the secondary's own hydrograph
  set is picked by weight and scaled by ``target / peak``. The recipe carries ``u2__<token>``,
  ``target__<token>``, ``pattern_id__<token>`` and ``scale_factor__<token>``, and stores the secondary's pattern
  summaries as ``Recipe.secondary_patterns[token]``, the table ``pattern_id__<token>`` indexes.
- **Seasonal block bootstrap and k-nearest-neighbour resampling.** A date-index chain over the secondary's
  record (``stochastics.chains``) fills the event window from steps of the event's season. The recipe carries
  ``chain__secondary:<token>`` (a ``chain_id`` into the chain table) and, with record knowledge uncertainty, a
  record variant per realization (``variant__<record_id>``).
- **As-is** secondaries replay the model's own series; they need no decision and have no column.

Copula-linked secondaries draw from the streams ``Secondary:{token}.Conditional`` and ``.Patterns``. The seasonal
secondaries are coherent: one shared chain for every seasonal secondary over one shared record, the Lall-Sharma
kernel with shared ties and ``k = round(sqrt(n))``, a month window of plus or minus one month anchored at the
event, drawn from the ``Chain:secondary`` and ``Chain:secondary.Variant`` streams.
"""

from __future__ import annotations

import math
import operator
import re
from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import Any

import numpy as np

from pynumerics.copulas import BivariateCopula, CopulaType
from pynumerics.distributions import UnivariateDistribution
from stochastics.chains import ChainRecord, DateIndexChainSampler, SeasonWindow, chain_generator
from stochastics.random import MersenneTwister, derive_seed, seed_vector
from stochastics.recipe.model import (
    ChainTable,
    PatternSummaryTable,
    RealizationTable,
    Recipe,
    RecipeChunk,
    RecipeValidationError,
    StreamRecord,
)
from stochastics.recipe.schema import EventStatus
from stochastics.recipe.volume import storage_per_flow_hour
from stochastics.transposition.scaling import compute_scale_factor

__all__ = [
    "SECONDARY_MODES",
    "STORAGE_PER_FLOW_HOUR",
    "CopulaLinkedSecondary",
    "SeasonalSecondary",
    "add_secondaries",
]

SECONDARY_MODES = ("default",)
"""The modes of ``add_secondaries``."""

STORAGE_PER_FLOW_HOUR: dict[str, float] = {system: storage_per_flow_hour(system) for system in ("USCustomary", "Metric")}
"""Storage per flow-hour of each unit system: acre-feet per cfs-hour (3600 / 43560) and cubic metres per
(cubic metre per second)-hour (3600), the ``UnitConstants.StoragePerFlowHour``; derived from
``stochastics.recipe.volume.storage_per_flow_hour``, the single home of the constant."""

_TOKEN = re.compile(r"[0-9a-f]{64}#[0-9]+\Z")
_CLAMP = 1e-12
_BASES = ("average_flow", "volume")
_METHODS = ("block", "knn")
_FLOW_UNITS = {"USCustomary": "cfs", "Metric": "m3/s"}
_ROLE = "secondary"


def _clamp(probability: float) -> float:
    """Clamp a probability into ``[1e-12, 1 - 1e-12]`` ."""
    return min(max(probability, _CLAMP), 1.0 - _CLAMP)


def _check_token(token: object) -> str:
    """Return a validated content token ``{sha256hex64}#{occurrence}``."""
    if not isinstance(token, str) or not _TOKEN.match(token):
        raise ValueError(f"token must be a content token '<64 lower-case hexadecimal characters>#<occurrence>'; "
                         f"got {token!r}.")
    return token


def _optional_count(value: object, name: str, minimum: int) -> int | None:
    """Return ``value`` as an int of at least ``minimum``, or None."""
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or int(value) < minimum:
        raise ValueError(f"{name} must be an integer of at least {minimum} or None; got {value!r}.")
    return int(value)


@dataclass(frozen=True, eq=False)
class CopulaLinkedSecondary:
    """A secondary whose magnitude is linked to the primary event through a bivariate copula.

    Parameters
    ----------
    token : str
        The secondary element's content token ``{sha256hex64}#{occurrence}`` (the model's seed identity).
    copula : pynumerics.copulas.BivariateCopula
        The copula with the primary as X and the secondary as Y. A private clone is kept.
    marginal : pynumerics.distributions.UnivariateDistribution
        The secondary's frequency curve over its own critical duration (a mean flow, or a volume when ``basis``
        is ``"volume"``). A private clone is kept.
    patterns : PatternSummaryTable
        The secondary's own hydrograph pattern summaries: ``kind`` ``"hydrograph"``, ``peak_value`` the
        peak-window mean flow over the critical duration.
    critical_duration_hours : float
        The secondary's critical duration, a positive whole number of model steps no longer than the window.
    basis : str, default "average_flow"
        ``"average_flow"`` (the marginal is a mean flow) or ``"volume"`` (divided by the duration and the unit
        system's storage per flow-hour).

    Raises
    ------
    TypeError
        If the copula, the marginal or the patterns have the wrong type.
    ValueError
        If the token, the dependence parameter, the Student-t degrees of freedom, the marginal's parameters, the
        patterns, the duration or the basis are invalid.

    Notes
    -----
    The Numerics ``BivariateCopula.Clone`` copies the attached marginal references shallowly and Numerics
    distributions memoize lazily, so the declaration never uses the copula's attached marginals: the marginal is
    given separately and cloned.
    """

    token: str
    copula: BivariateCopula
    marginal: Any
    patterns: PatternSummaryTable
    critical_duration_hours: float
    basis: str = "average_flow"

    def __post_init__(self) -> None:
        """Validate and detach the inputs."""
        _check_token(self.token)
        if not isinstance(self.copula, BivariateCopula):
            raise TypeError("copula must be an pynumerics.copulas.BivariateCopula.")
        copula = self.copula.clone()
        theta = copula.theta
        if math.isnan(theta) or not copula.theta_minimum <= theta <= copula.theta_maximum:
            raise ValueError(f"copula: the dependence parameter {theta!r} is outside the family's range "
                             f"[{copula.theta_minimum!r}, {copula.theta_maximum!r}].")
        if copula.type is CopulaType.STUDENT_T:
            degrees = copula.degrees_of_freedom
            if math.isnan(degrees) or degrees <= 2.0:
                raise ValueError("copula: the Student-t copula requires more than 2 degrees of freedom.")
        if not isinstance(self.marginal, UnivariateDistribution):
            raise TypeError("marginal must be a Numerics-backed univariate distribution.")
        marginal = self.marginal.clone()
        if not isinstance(marginal, UnivariateDistribution) or not marginal.parameters_valid:
            raise ValueError("marginal: the distribution's parameters are invalid.")
        if not isinstance(self.patterns, PatternSummaryTable):
            raise TypeError("patterns must be a PatternSummaryTable.")
        if not self.patterns.rows or np.any(self.patterns["kind"] != "hydrograph") \
                or np.any(~(self.patterns["peak_value"] > 0.0)):
            raise ValueError("patterns must hold hydrograph summaries with positive peak-window mean flows.")
        duration = float(self.critical_duration_hours)
        if not math.isfinite(duration) or duration <= 0.0:
            raise ValueError(f"critical_duration_hours must be finite and positive; got "
                             f"{self.critical_duration_hours!r}.")
        if self.basis not in _BASES:
            raise ValueError(f"basis must be one of {_BASES}; got {self.basis!r}.")
        object.__setattr__(self, "copula", copula)
        object.__setattr__(self, "marginal", marginal)
        object.__setattr__(self, "critical_duration_hours", duration)

    def describe(self) -> dict[str, Any]:
        """Return the declaration as canonical-JSON compatible values.

        Returns
        -------
        dict
            The family, copula parameters, marginal type and parameters, duration, basis and pattern table hash.
        """
        return {"option": "copula-linked", "family": self.copula.type.value,
                "copula_parameters": [float(v) for v in self.copula.copula_parameters],
                "marginal_type": self.marginal.type_name,
                "marginal_parameters": [float(v) for v in self.marginal.parameters],
                "critical_duration_hours": self.critical_duration_hours, "basis": self.basis,
                "pattern_table_sha256": self.patterns.content_sha256}


@dataclass(frozen=True, eq=False)
class SeasonalSecondary:
    """A secondary filled by a seasonal date-index chain over a record.

    Parameters
    ----------
    token : str
        The secondary element's content token ``{sha256hex64}#{occurrence}``.
    method : str
        ``"block"`` (seasonal block bootstrap) or ``"knn"`` (seasonal k-nearest-neighbour successors).
    record : ChainRecord
        The record on the model step every seasonal secondary shares (its features drive the kNN chain).
    block_steps : int, optional
        The block length in steps; required by ``"block"``.
    neighbour_count : int, optional
        The kNN neighbour count; None for the automatic count, ``round(sqrt(n))``.
    month_tolerance : int, optional
        Months either side of the event month whose steps are candidates (0 to 5); None for the default, 1.
    variant_block_steps : int, optional
        The block length of the record knowledge uncertainty (a month-aligned record variant per realization);
        None for a fixed record.

    Raises
    ------
    TypeError
        If ``record`` is not a ``ChainRecord``.
    ValueError
        If the token, method or a setting is invalid.
    """

    token: str
    method: str
    record: ChainRecord
    block_steps: int | None = None
    neighbour_count: int | None = None
    month_tolerance: int | None = None
    variant_block_steps: int | None = None

    def __post_init__(self) -> None:
        """Validate the settings."""
        _check_token(self.token)
        if self.method not in _METHODS:
            raise ValueError(f"method must be one of {_METHODS}; got {self.method!r}.")
        if not isinstance(self.record, ChainRecord):
            raise TypeError("record must be a ChainRecord.")
        block = _optional_count(self.block_steps, "block_steps", 1)
        if self.method == "block" and block is None:
            raise ValueError("block_steps is required by the block method.")
        if self.method == "knn" and block is not None:
            raise ValueError("block_steps applies only to the block method.")
        neighbours = _optional_count(self.neighbour_count, "neighbour_count", 1)
        if self.method == "block" and neighbours is not None:
            raise ValueError("neighbour_count applies only to the knn method.")
        tolerance = _optional_count(self.month_tolerance, "month_tolerance", 0)
        if tolerance is not None and tolerance > 5:
            raise ValueError(f"month_tolerance must lie in [0, 5]; got {tolerance}.")
        variant = _optional_count(self.variant_block_steps, "variant_block_steps", 1)
        object.__setattr__(self, "block_steps", block)
        object.__setattr__(self, "neighbour_count", neighbours)
        object.__setattr__(self, "month_tolerance", tolerance)
        object.__setattr__(self, "variant_block_steps", variant)

    @property
    def record_id(self) -> str:
        """The record identity of the variant column: the record's own id, else the token."""
        return self.record.record_id or self.token

    def describe(self, mode: str) -> dict[str, Any]:
        """Return the declaration, with the mode's resolved defaults, as canonical-JSON compatible values.

        Parameters
        ----------
        mode : str
            One of ``SECONDARY_MODES``.

        Returns
        -------
        dict
            The option, settings, record identity and record fingerprint.
        """
        return {"option": f"seasonal-{self.method}", "block_steps": self.block_steps,
                "neighbour_count": self.neighbour_count, "month_tolerance": self.tolerance(mode),
                "variant_block_steps": self.variant_block_steps, "record_id": self.record_id,
                "record_fingerprint": self.record.fingerprint}

    def tolerance(self, mode: str) -> int:
        """Return the month tolerance the mode applies.

        Parameters
        ----------
        mode : str
            One of ``SECONDARY_MODES``.

        Returns
        -------
        int
            The declared tolerance, or 1 when none was declared.
        """
        if self.month_tolerance is not None:
            return self.month_tolerance
        return 1


class _Chains:
    """Accumulates new chains after a recipe's existing ones."""

    def __init__(self, existing: ChainTable) -> None:
        self.ids = [int(v) for v in existing["chain_id"]] if existing.rows else []
        self.rows = [np.asarray(row, dtype=np.int64) for row in existing["source_index"]] if existing.rows else []
        self.next_id = (max(self.ids) + 1) if self.ids else 0

    def add(self, indices: np.ndarray) -> int:
        """Store one chain and return its id."""
        chain_id = self.next_id
        self.next_id += 1
        self.ids.append(chain_id)
        self.rows.append(np.asarray(indices, dtype=np.int64))
        return chain_id

    def table(self) -> ChainTable:
        """Return the chain table."""
        lengths = [len(row) for row in self.rows]
        offsets = np.concatenate([[0], np.cumsum(lengths)]).astype(np.int64)
        values = np.concatenate(self.rows) if self.rows else np.zeros(0, dtype=np.int64)
        return ChainTable.from_csr(self.ids, offsets, values.astype(np.int32))


def _pattern_pools(patterns: PatternSummaryTable) -> list[tuple[np.ndarray, np.ndarray]]:
    """Return each month's eligible patterns and cumulative weights (``HydrographPatternSet.Prepare``)."""
    weights = patterns["weight"]
    eligible = patterns["eligible_months"]
    pools = []
    for month in range(12):
        members = [i for i in range(patterns.rows) if eligible[i, month] and weights[i] > 0.0]
        total = 0.0
        for i in members:
            total += float(weights[i])
        cumulative = np.empty(len(members))
        running = 0.0
        for k, i in enumerate(members):
            running += float(weights[i]) / total
            cumulative[k] = running
        if len(members):
            cumulative[-1] = 1.0
        pools.append((np.asarray(members, dtype=np.int64), cumulative))
    return pools


def _pick(pool: tuple[np.ndarray, np.ndarray], uniform: float, month: int) -> int:
    """Pick a pattern from a month pool (``HydrographPatternSet.SampleIndex``)."""
    members, cumulative = pool
    if not len(members):
        raise ValueError(f"the secondary patterns have no positive-weight entry eligible for month {month}.")
    for k in range(len(members) - 1):
        if uniform < cumulative[k]:
            return int(members[k])
    return int(members[-1])


def _copula_columns(secondary: CopulaLinkedSecondary, events: RecipeChunk, recipe: Recipe, master_seed: int,
                    layout: str) -> tuple[dict[str, np.ndarray], list[StreamRecord]]:
    """Draw one copula-linked secondary's columns in the recipe stream layout."""
    grid = recipe.manifest.grid
    token = secondary.token
    unit = _FLOW_UNITS[grid.unit_system]
    if np.any(secondary.patterns["value_unit"] != unit):
        raise ValueError(f"secondary {token}: the pattern summaries must be in {unit} for a {grid.unit_system} grid.")
    exact = secondary.critical_duration_hours / grid.time_step_hours
    steps = round(exact)  # within 1e-6 relative of a whole step count
    if steps < 1 or abs(exact - steps) > 1e-6 * max(1.0, exact) or steps > grid.window_steps:
        raise ValueError(f"secondary {token}: critical_duration_hours must be a whole number of steps no longer "
                         f"than the event window.")
    c = events.columns
    p = c["nonexceedance"]
    months = c["month"].astype(np.int64)
    n = events.rows
    conditional_name, pattern_name = f"Secondary:{token}.Conditional", f"Secondary:{token}.Patterns"
    if layout == "stochastics-full-uncertainty-v1":
        realizations = recipe.manifest.counts.realizations
        per = recipe.manifest.counts.events_per_realization
        conditional_seeds = seed_vector(master_seed, conditional_name, realizations)
        pattern_seeds = seed_vector(master_seed, pattern_name, realizations)
        conditional = np.concatenate([MersenneTwister(int(s)).next_doubles(per) for s in conditional_seeds])
        pattern_uniforms = np.concatenate([MersenneTwister(int(s)).next_doubles(per) for s in pattern_seeds])
    else:
        conditional = MersenneTwister(derive_seed(master_seed, conditional_name)).next_doubles(n)
        pattern_uniforms = MersenneTwister(derive_seed(master_seed, pattern_name)).next_doubles(n)
    pools = _pattern_pools(secondary.patterns)
    peaks = secondary.patterns["peak_value"]
    divisor = secondary.critical_duration_hours * STORAGE_PER_FLOW_HOUR[grid.unit_system]
    u2 = np.full(n, np.nan)
    targets = np.full(n, np.nan)
    pattern_ids = np.full(n, -1, dtype=np.int32)
    factors = np.full(n, np.nan)
    copula, marginal = secondary.copula, secondary.marginal
    drawn = np.zeros(n, dtype=bool)
    for e in range(n):
        month = int(months[e])
        if not 1 <= month <= 12:
            if c["status"][e] == EventStatus.ROUTE:
                raise ValueError(f"event {int(c['event_index'][e])} routes without a month.")
            continue
        probability = float(p[e])
        if not 0.0 <= probability <= 1.0:
            raise ValueError(f"event {int(c['event_index'][e])} has no non-exceedance probability to condition on.")
        drawn[e] = True
    if drawn.any():
        # One list crossing each for the copula and the marginal: InverseConditionalCDF(p, v) is InverseCDF(p, v)[1]
        # bit for bit, the list forms evaluate each element as the scalar member does, and np.clip is the clamp's
        # min(max()) for the finite uniforms.
        given = np.clip(np.asarray(conditional, dtype=np.float64)[drawn], _CLAMP, 1.0 - _CLAMP)
        u2[drawn] = np.clip(np.asarray(copula.inverse_conditional_cdf(np.asarray(p, dtype=np.float64)[drawn], given),
                                       dtype=np.float64), _CLAMP, 1.0 - _CLAMP)
        quantiles = np.asarray(marginal.inverse_cdf(u2[drawn]), dtype=np.float64)
        targets[drawn] = quantiles if secondary.basis == "average_flow" else quantiles / divisor
    for e in np.flatnonzero(drawn).tolist():
        month = int(months[e])
        pattern_ids[e] = _pick(pools[month - 1], float(pattern_uniforms[e]), month)
        factors[e] = compute_scale_factor(float(peaks[pattern_ids[e]]), float(targets[e]))
    columns = {f"u2__{token}": u2, f"target__{token}": targets, f"pattern_id__{token}": pattern_ids,
               f"scale_factor__{token}": factors}
    streams = [StreamRecord(conditional_name, layout, "copula-linked secondary conditional uniform"),
               StreamRecord(pattern_name, layout, "copula-linked secondary pattern pick")]
    return columns, streams


def _sampler(secondary: SeasonalSecondary, mode: str, step_hours: float) -> DateIndexChainSampler:
    """Return the event-anchored month-window sampler over a secondary's record."""
    record = secondary.record
    if record.step_hours != step_hours:
        raise ValueError(f"secondary {secondary.token}: the record step ({record.step_hours} h) must equal the "
                         f"model step ({step_hours} h).")
    if secondary.method == "knn":
        if record.features is None:
            raise ValueError(f"secondary {secondary.token}: the knn method needs a record with features.")
    if secondary.variant_block_steps is not None and secondary.variant_block_steps > record.length:
        raise ValueError(f"secondary {secondary.token}: variant_block_steps exceeds the record length.")
    # The pools keep the target's step of the day on a sub-daily record.
    return DateIndexChainSampler(record, SeasonWindow.month(secondary.tolerance(mode)), season_anchor="event",
                                 step_of_day=True)


def _chain(secondary: SeasonalSecondary, sampler: DateIndexChainSampler, mode: str, start: int, length: int,
           draws: MersenneTwister) -> np.ndarray:
    """Return one event chain's indices."""
    if secondary.method == "block":
        return sampler.block(start, length, secondary.block_steps, draws).indices
    return sampler.knn(start, length, draws, k=secondary.neighbour_count, kernel="lall-sharma",
                       ties="share").indices


def _variant_keys(events: RecipeChunk, ku_group: np.ndarray | None) -> np.ndarray:
    """Return each event's variant key in a Predictive recipe: its event index, or its ku_group."""
    if ku_group is None:
        return np.arange(events.rows, dtype=np.int64)
    return ku_group.astype(np.int64)


def _seasonal_default(seasonal: Sequence[SeasonalSecondary], events: RecipeChunk, recipe: Recipe,
                      master_seed: int | None, layout: str, chains: _Chains, ku_group: np.ndarray | None,
                      ) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], list[StreamRecord]]:
    """Draw one shared chain per routed event for every seasonal secondary."""
    first = seasonal[0]
    settings = first.describe("default")
    for other in seasonal[1:]:
        if other.method != first.method or other.describe("default") | {"record_id": None} \
                != settings | {"record_id": None}:
            raise ValueError("the default mode draws one shared chain for every seasonal secondary: every seasonal "
                             "secondary must declare the same record (fingerprint), method and settings.")
        if other.record_id != first.record_id:
            raise ValueError("the seasonal secondaries of one shared chain must name one record_id.")
    manifest = recipe.manifest
    mode, n = manifest.mode, events.rows
    length = manifest.grid.window_steps
    c = events.columns
    routed = c["status"] == EventStatus.ROUTE
    starts = c["event_start"]
    sampler = _sampler(first, "default", manifest.grid.time_step_hours)
    chain_stream, variant_stream = f"Chain:{_ROLE}", f"Chain:{_ROLE}.Variant"
    variants = first.variant_block_steps
    draws = chain_generator(master_seed, _ROLE)
    variant_draws = chain_generator(master_seed, _ROLE, variant=True) if variants else None
    streams = [StreamRecord(chain_stream, layout, "shared seasonal secondary chain")]
    if variants:
        streams.append(StreamRecord(variant_stream, layout, "shared seasonal secondary record variant"))
    column = np.full(n, -1, dtype=np.int64)
    event_columns: dict[str, np.ndarray] = {}
    realization_columns: dict[str, np.ndarray] = {}
    if mode == "FullUncertainty":
        realizations = manifest.counts.realizations
        per = manifest.counts.events_per_realization
        variant_ids = np.full(realizations, -1, dtype=np.int64)
        for r in range(realizations):
            inner = sampler
            if variants:
                mapping = sampler.variant_map(variants, variant_draws)
                variant_ids[r] = chains.add(mapping)
                inner = sampler.on_variant(mapping)
            for e in range(r * per, (r + 1) * per):
                if routed[e]:
                    column[e] = chains.add(_chain(first, inner, "default", int(starts[e]), length, draws))
        if variants:
            realization_columns[f"variant__{first.record_id}"] = variant_ids
    else:
        inner_by_key: dict[int, tuple[int, DateIndexChainSampler]] = {}
        variant_column = np.full(n, -1, dtype=np.int64)
        keys = _variant_keys(events, ku_group) if variants else None
        if variants:
            # One variant per knowledge-uncertainty draw, drawn serially in ascending key order.
            # Every event of a draw, routed or not, names the draw's variant (the ku_group rule).
            for key in np.unique(keys):
                mapping = sampler.variant_map(variants, variant_draws)
                chain_id = chains.add(mapping)
                variant_column[keys == key] = chain_id
                inner_by_key[int(key)] = (chain_id, sampler.on_variant(mapping))
        for e in range(n):
            if not routed[e]:
                continue
            inner = sampler
            if variants:
                inner = inner_by_key[int(keys[e])][1]
            column[e] = chains.add(_chain(first, inner, "default", int(starts[e]), length, draws))
        if variants:
            event_columns[f"variant__{first.record_id}"] = variant_column
    for secondary in seasonal:
        event_columns[f"chain__{_ROLE}:{secondary.token}"] = column
    return event_columns, realization_columns, streams


def add_secondaries(recipe: Recipe, secondaries: Sequence[CopulaLinkedSecondary | SeasonalSecondary], *,
                    mode: str = "default", master_seed: int | None = None) -> Recipe:
    """Return a primary recipe with the decisions of its secondary sources added.

    Parameters
    ----------
    recipe : Recipe
        A materialized primary recipe (Mode 1, Mode 2 or, for seasonal secondaries, storm transposition, whose
        chain month is the storm's: ``nonexceedance``, ``month`` and ``event_start`` per event) without secondary
        columns.
    secondaries : sequence of CopulaLinkedSecondary or SeasonalSecondary
        The secondary declarations, one per token. As-is secondaries need none.
    mode : str, default "default"
        ``"default"``, the one mode (see the module notes); the recipe records it.
    master_seed : int, optional
        The run's master seed in ``[0, 2**31)``; defaults to the recipe's.

    Returns
    -------
    Recipe
        The validated recipe with the secondary columns, chains, record variants, streams, configuration, record
        fingerprints and the copula-linked secondaries' pattern summaries (``secondary_patterns``) added; the
        original chunk boundaries are kept.

    Raises
    ------
    TypeError
        If the recipe or a declaration has the wrong type.
    ValueError
        If a declaration does not fit the recipe or the mode (see the user guide's refusals).
    RecipeValidationError
        Code ``copula-secondary-design`` for a copula-linked secondary on a recipe that is not volume-frequency.
    """
    if not isinstance(recipe, Recipe):
        raise TypeError("recipe must be a Recipe.")
    if not recipe.materialized:
        raise ValueError("recipe must hold its event rows.")
    if mode not in SECONDARY_MODES:
        raise ValueError(f"mode must be one of {SECONDARY_MODES}; got {mode!r}.")
    if isinstance(secondaries, (CopulaLinkedSecondary, SeasonalSecondary)) or not isinstance(secondaries, Sequence):
        raise TypeError("secondaries must be a sequence of secondary declarations.")
    if not secondaries:
        raise ValueError("secondaries must declare at least one secondary.")
    for secondary in secondaries:
        if not isinstance(secondary, (CopulaLinkedSecondary, SeasonalSecondary)):
            raise TypeError(f"secondaries holds {type(secondary).__name__}; expected CopulaLinkedSecondary or "
                            f"SeasonalSecondary (as-is secondaries need no declaration).")
    tokens = [s.token for s in secondaries]
    if len(set(tokens)) != len(tokens):
        raise ValueError("secondaries must name each token once.")
    manifest = recipe.manifest
    layout = manifest.seeds.stream_layout
    if layout == "stochastics-plan-v1":
        raise ValueError("Secondary expansion has no sampling plan adapter; use the supported default layout.")
    if master_seed is None:
        master_seed = manifest.seeds.master_seed
        if master_seed is None:
            raise ValueError("master_seed is required: the recipe records no master seed.")
    elif isinstance(master_seed, bool) or not 0 <= operator.index(master_seed) < 2 ** 31:
        raise ValueError(f"master_seed must be an integer in [0, 2**31); got {master_seed!r}.")
    master_seed = operator.index(master_seed)
    events = recipe.events()
    c = events.columns
    taken = [name for name in c for token in tokens if name.endswith("__" + token) or name.endswith(":" + token)]
    if taken:
        raise ValueError(f"recipe already carries secondary columns {taken}.")
    copulas = [s for s in secondaries if isinstance(s, CopulaLinkedSecondary)]
    seasonal = [s for s in secondaries if isinstance(s, SeasonalSecondary)]
    if copulas and manifest.design != "volume-frequency":
        raise RecipeValidationError(
            "copula-secondary-design", f"copula-linked secondaries condition on the flow-based primary event of a "
                                       f"volume-frequency recipe; this recipe's design is {manifest.design!r}.")
    if any(s.variant_block_steps is not None for s in seasonal) and manifest.mode == "PointEstimate":
        raise ValueError("record knowledge uncertainty (variant_block_steps) applies only to Predictive and "
                         "FullUncertainty recipes.")

    new_columns: dict[str, np.ndarray] = {}
    realization_columns: dict[str, np.ndarray] = {}
    streams: list[StreamRecord] = []
    for secondary in copulas:
        columns, drawn = _copula_columns(secondary, events, recipe, master_seed, layout)
        new_columns.update(columns)
        streams += drawn
    chains = _Chains(recipe.chains)
    ku_group = c.get("ku_group")
    if seasonal:
        event_columns, realization_columns, drawn = _seasonal_default(seasonal, events, recipe, master_seed,
                                                                      layout, chains, ku_group)
        new_columns.update(event_columns)
        streams += drawn
        if any(name.startswith("variant__") for name in event_columns) and ku_group is None:
            new_columns["ku_group"] = np.arange(events.rows, dtype=np.int32)
    existing = {s.name for s in manifest.streams}
    clash = [s.name for s in streams if s.name in existing]
    if clash:
        raise ValueError(f"the recipe already records the streams {clash}.")

    configuration = dict(manifest.configuration)
    configuration["secondaries"] = {
        "mode": mode,
        "declarations": {s.token: (s.describe() if isinstance(s, CopulaLinkedSecondary) else s.describe(mode))
                         for s in secondaries},
        "streams": [s.name for s in streams],
    }
    inputs = dict(manifest.inputs)
    fingerprints = dict(inputs.get("record_fingerprints") or {})
    for secondary in seasonal:
        fingerprints[secondary.record_id] = secondary.record.fingerprint
    if seasonal:
        inputs["record_fingerprints"] = fingerprints
    new_manifest = replace(manifest, streams=tuple(manifest.streams) + tuple(streams),
                           configuration=configuration, inputs=inputs, chunks=(), members={})

    all_columns = dict(c)
    all_columns.update(new_columns)
    merged = RecipeChunk(all_columns)
    boundaries = np.cumsum([0] + [chunk.rows for chunk in recipe.chunks])
    new_chunks = tuple(merged.take(slice(int(a), int(b))) for a, b in zip(boundaries[:-1], boundaries[1:]))
    realizations = recipe.realizations
    if realization_columns:
        realizations = RealizationTable({**dict(realizations.columns), **realization_columns})
    secondary_patterns = dict(recipe.secondary_patterns)
    secondary_patterns.update({secondary.token: secondary.patterns for secondary in copulas})
    return Recipe(manifest=new_manifest, chunks=new_chunks, realizations=realizations, strata=recipe.strata,
                  chains=chains.table(), patterns=recipe.patterns, units=recipe.units, slots=recipe.slots,
                  secondary_patterns=secondary_patterns)
