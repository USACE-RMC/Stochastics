"""Storm-transposition event recipes: the sampling designs and the event samplers emit their decisions as recipes.

Two families of storm-transposition draws become ``stochastics.recipe`` 1.0 recipes here, each through the code
that already makes the decision, so a recipe never holds a second copy of a sampler:

- ``generate_sst_fixed_quota`` runs a fixed-quota design (``UniformTranspositionDesign``,
  ``EnumeratedDepthDesign`` or ``ParametricTranspositionDesign`` of ``stochastics.transposition.designs``,
  the parametric design with or without parent strata) through the fixed-quota event loop: E_s events in each
  stratum, stratum-major, the storm, placement and
  multiplier of each event inverted through the design's tables from the ``Storms``, ``Placements`` and
  ``Multipliers`` streams, the kernel basin-average depth, the storm-date month, the minimum-depth skip and the
  assembler weights. ``PointEstimate`` draws each stream as one uniform table of K * E_s values
  (``stochastics-single-pass-v1``); ``FullUncertainty`` draws one Mersenne Twister per realization from the stream's
  seed vector (``stochastics-full-uncertainty-v1``) and, with no knowledge-uncertainty source, repeats the aleatory loop
  per realization over the base tables when there is no catalog or rate source. With the
  year-block catalog bootstrap (``catalog_uncertainty``) or the rate source (``rate_uncertainty``) each
  realization takes its knowledge draw from ``stochastics.knowledge.outer_loop.draw_knowledge`` (the
  ``Catalog.Uncertainty`` and ``PoissonRate.Uncertainty`` streams): the catalog variant refreshes the design's
  realization state, its stratum masses and the replicate rate ``lambda * scale``, and a stratum whose variant mass
  is zero carries weightless, unrouted rows (status 3). ``Predictive`` with a catalog or rate
  source takes ``knowledge_groups`` G draws, each owning an equal quota of
  every stratum's events (``ku_group``), from single-pass ``Storms``/``Placements``/``Multipliers`` tables; the
  post-processor reads it as the mean of the groups' conditional curves. ``refuse_predictive_knowledge=True`` refuses
  it instead. In ``FullUncertainty`` the model-held knowledge sources resolved per
  realization (a parameter ensemble, starting-pool sources, fragility and junction envelopes) arrive as the
  realization-cadence percentile and row slots of the model's slot declaration; they join the same
  ``draw_knowledge`` call (the ``Epistemic`` Latin hypercube over the percentile consumers, the row-pick streams of
  the row slots) and are written as ``pct__`` and ``row__`` realization columns.
- ``generate_sst_iid``, ``generate_sst_annual_maxima`` and ``generate_sst_parent_events`` run the IID event
  sampler (``stochastics.sampling.events``) and the parent-strata sampler
  (``stochastics.sampling.parent_strata``) on uniforms derived from their own streams
  (``INDEPENDENT_EVENT_STREAMS``, ``ANNUAL_MAXIMA_STREAMS``, ``PARENT_EVENT_STREAMS``) or on caller-supplied
  uniforms (the explicit override), write the Section 28 product the existing writer writes (so its checks run
  unchanged), and convert it with ``stochastics.recipe.views.recipe_from_sst_product``. The recipe declares the
  product's weight scope; ``stochastics.recipe.views.to_sst_product`` returns the product's arrays and manifest.

A parametric design (``ParametricTranspositionDesign``) also reaches two annual layouts with the replay columns of
its event-scope recipe: ``generate_sst_fixed_quota(..., weight_scope="fixed-quota-annual")`` stratifies an annual
parent law (one synthetic year per row, the stratum probability its annual non-exceedance, the empty-year atom a
non-routed row), and ``generate_sst_poisson_years`` lays the design's IID events over Poisson synthetic years
(``iid-event``, ``year_id`` and ``counts.synthetic_years``), the layout of a peaks-over-threshold parent.

The weight scopes are kept apart. A fixed-quota design's rows are stratum contributions, never IID Poisson event
likelihoods: ``generate_sst_fixed_quota`` refuses any scope but ``fixed-quota-event`` and ``fixed-quota-annual``, and
``iid_poisson_log_weights``, the one entry point that hands recipe rows to consumer-owned Poisson year counts
(``stochastics.sampling.annual.accumulate_years``), refuses every recipe whose scope is not ``iid-event``. Every
refusal raises ``RecipeValidationError`` with a stable code (``REFUSAL_CODES``).

A parametric design's ``pattern_pairing`` travels in the recorded design configuration: a kNN design writes
``pattern_pairing`` ``knn`` and ``pattern_neighbours`` there, and a rank-band design writes neither, so a recipe
recorded before kNN pairing existed regenerates byte for byte. A kNN recipe's replay columns are those of a rank-band
recipe; its rows also carry the diagnostics ``diag__donor_pair_count`` and ``diag__donor_storm_count``, the size of
each magnitude's donor set. Every recipe generated over a parametric pair table records ``supplied_pair_depths_sha256``
in its inputs: the SHA-256 of the pair depths a replaying model is given (the table's depths with each named pair's
exact depth written over it, ``TranspositionDepthTable.supplied_depths_sha256``).

``capture_differences`` compares a generated recipe with one rebuilt from a run's exported event log (``stochastics.recipe.views.recipe_from_sst_event_log``): a pure comparison of the decision
columns, slot values, knowledge rows and manifest fields both recipes carry.
"""

from __future__ import annotations

import functools
import hashlib
import math
from dataclasses import replace
import operator
import tempfile
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from stochastics._version import __version__
from stochastics.catalog.bootstrap import PoissonRateSource, StormCatalogSource
from stochastics.catalog.catalog import StormCatalog
from stochastics.catalog.temperature import CatalogTemperature
from stochastics.knowledge.sources import KnowledgeError
from stochastics.knowledge.outer_loop import (
    KnowledgeConfig,
    balanced_groups,
    basin_arrival_rate,
    chain_table,
    draw_knowledge,
    predictive_columns,
    realization_table,
)
from pynumerics.multivariate import Multinomial
from pynumerics.special import inverse_lower_incomplete_gamma, log_gamma
from pynumerics import numerics_identity
from stochastics.random import INT32_MAX, MersenneTwister, derive_seed, generator
from stochastics.recipe.model import (
    ForcingUnitTable,
    GridDeclaration,
    RandomSlotTable,
    RealizationTable,
    Recipe,
    RecipeCounts,
    RecipeManifest,
    RecipeValidationError,
    SeedDeclaration,
    StrataTable,
    StreamRecord,
    draw_ids,
)
from stochastics.recipe._generator import _knowledge_slots
from stochastics.recipe.schema import RECORD_READ_KINDS, EventStatus
from stochastics.recipe.temperature import with_temperature
from stochastics.recipe.views import anchor_ticks, recipe_from_sst_product
from stochastics.sampling.events import _cumulative, _select
from stochastics.streams import is_knowledge_stream
from stochastics.transposition.designs import (
    EnumeratedDepthDesign,
    ParametricTranspositionDesign,
    TranspositionSamplingDesign,
)
from stochastics.transposition.kernels import ResponseKernels
from stochastics.transposition.scaling import compute_scale_factor

if TYPE_CHECKING:
    from numpy.typing import ArrayLike

    from stochastics.sampling.events import SstEventSampler
    from stochastics.sampling.parent_strata import SstParentSampler
    from stochastics.transposition.arrivals import ArrivalModel

__all__ = [
    "ANNUAL_AS_IID",
    "ANNUAL_MAXIMA_STREAMS",
    "BELOW_THRESHOLD_COUNT_STREAM",
    "BELOW_THRESHOLD_PAIR_STREAM",
    "BELOW_THRESHOLD_RULES",
    "BLOCK_YEARS_STREAM",
    "SEASONAL_WHOLE_YEARS_STREAM",
    "CAPTURE_COLUMNS",
    "CAPTURE_DESIGN_COLUMNS",
    "CAPTURE_DETAIL_COLUMNS",
    "CAPTURE_REALIZATION_COLUMNS",
    "FIXED_QUOTA_AS_IID",
    "FIXED_QUOTA_DESIGNS",
    "INDEPENDENT_EVENT_STREAMS",
    "INDEPENDENT_YEAR_COUNT_STREAM",
    "PARENT_EVENT_STREAMS",
    "PARENT_YEAR_COUNT_STREAM",
    "REFUSAL_CODES",
    "SST_BINDING",
    "SST_KNOWLEDGE",
    "SST_MODE",
    "POISSON_YEAR_ASSIGN_STREAM",
    "SST_SLOTS",
    "SST_SOURCES",
    "SST_WEIGHT_SCOPE",
    "capture_differences",
    "fixed_quota_events_per_realization",
    "generate_sst_annual_maxima",
    "generate_sst_fixed_quota",
    "generate_sst_iid",
    "generate_sst_parent_events",
    "generate_sst_poisson_years",
    "iid_poisson_log_weights",
    "arrival_year_counts",
    "lay_block_years",
    "lay_poisson_years",
    "lay_whole_years",
    "lay_years",
    "poisson_year_counts",
    "seasonal_whole_year_layout",
    "whole_year_layout",
]

FIXED_QUOTA_AS_IID = "fixed-quota-as-iid"
"""Refusal code: fixed-quota rows (stratum contributions) offered as IID Poisson event likelihoods."""

ANNUAL_AS_IID = "annual-as-iid"
"""Refusal code: annual rows (one draw per synthetic year) offered as IID Poisson event likelihoods."""

SST_WEIGHT_SCOPE = "sst-weight-scope"
"""Refusal code: a weight scope the draws were not made under."""

SST_MODE = "sst-mode"
"""Refusal code: a mode or realization count the storm-transposition generators do not implement."""

SST_SLOTS = "sst-slots"
"""Refusal code: a model-held random slot the generator cannot supply in the requested mode (a realization-cadence
knowledge slot outside ``generate_sst_fixed_quota``'s ``FullUncertainty``)."""

SST_BINDING = "sst-binding"
"""Refusal code: the design, catalog, kernels and grid do not fit together."""

SST_KNOWLEDGE = "sst-knowledge"
"""Refusal code: a knowledge-uncertainty configuration the generator does not accept."""

SST_SOURCES = "sst-sources"
"""Refusal code: an event sampler's uniforms from no source or from two (caller uniforms with an event or year count,
derived streams without a master seed or a count, both events and years, years outside the ``iid-event`` scope)."""

REFUSAL_CODES: dict[str, str] = {
    FIXED_QUOTA_AS_IID: "fixed-quota rows are stratum contributions, never IID Poisson event likelihoods",
    ANNUAL_AS_IID: "annual rows carry one draw per synthetic year, never IID Poisson event likelihoods",
    SST_WEIGHT_SCOPE: "the declared weight scope is not the scope the draws were made under",
    SST_MODE: "Predictive recipes and knowledge-uncertainty sources need the outer realization loop",
    SST_SLOTS: "model-held slots are supplied in PointEstimate and FullUncertainty, at event cadence, and the "
               "realization-cadence knowledge slots in FullUncertainty only",
    SST_BINDING: "the design, catalog, kernels and grid do not fit together",
    SST_KNOWLEDGE: "the catalog and rate sources: at most one, never in PointEstimate, no catalog bootstrap with "
                   "the parametric design",
    SST_SOURCES: "an event sampler's uniforms come from exactly one source: caller uniforms, or the derived streams "
                 "at a master seed with an event or year count",
}
"""Every stable refusal code of the storm-transposition generators and its meaning."""

FIXED_QUOTA_DESIGNS: dict[str, str] = {"UniformTranspositionDesign": "sst-uniform",
                                       "EnumeratedDepthDesign": "sst-enumerated-depth",
                                       "ParametricTranspositionDesign": "sst-parametric",
                                       "SiteMixtureDesign": "sst-site-mixture"}
"""The recipe design of each fixed-quota design class."""

CAPTURE_COLUMNS: tuple[str, ...] = (
    "event_index", "realization_id", "event_in_realization", "stratum_id", "weight", "status", "month",
    "event_start", "draw_id", "storm_index", "placement_index", "multiplier", "raw_weight", "basin_average_depth")
"""The event columns a recipe rebuilt from an event log carries and ``capture_differences`` compares."""

CAPTURE_DESIGN_COLUMNS: tuple[str, ...] = ("target",)
"""The design columns ``capture_differences`` requires of both recipes whenever either carries them: the parametric
target basin-average depth, which an event log records as ``TargetBasinAverageDepths``."""

CAPTURE_DETAIL_COLUMNS: tuple[str, ...] = ("pair_index", "nonexceedance")
"""The parametric detail columns ``capture_differences`` compares when both recipes carry them (an event log does not
carry them)."""

CAPTURE_REALIZATION_COLUMNS: tuple[str, ...] = ("rate_scale", "lambda_basin", "multiplicities_ref")
"""The realization columns ``capture_differences`` compares: the knowledge draw of every realization."""

_STREAM_CONSUMERS = {"Storms": "TranspositionSamplingDesign.SampleStorm",
                     "Placements": "TranspositionSamplingDesign.SamplePlacement",
                     "Multipliers": "TranspositionSamplingDesign.SampleMultiplier"}
"""The decision each storm-transposition stream feeds (the parent strata read Storms as pattern uniforms and
Multipliers as magnitude uniforms, and draw Placements to keep the three-stream draw count)."""

INDEPENDENT_EVENT_STREAMS: tuple[str, ...] = ("IndependentEvents:SeverityBands", "IndependentEvents:Storms",
                                              "IndependentEvents:Placements", "IndependentEvents:Magnitudes")
"""The streams of ``generate_sst_iid``'s uniform columns, in column order (band, storm, placement, magnitude)."""

ANNUAL_MAXIMA_STREAMS: tuple[str, ...] = ("AnnualMaxima:Probabilities", "AnnualMaxima:Storms",
                                          "AnnualMaxima:Placements")
"""The streams of ``generate_sst_annual_maxima``'s uniform columns, in column order (annual CDF, storm, placement)."""

PARENT_EVENT_STREAMS: tuple[str, ...] = ("ParentEvents:Strata", "ParentEvents:Magnitudes", "ParentEvents:Patterns")
"""The streams of ``generate_sst_parent_events``'s uniform columns, in column order (parent stratum, magnitude,
conditional pattern)."""

INDEPENDENT_YEAR_COUNT_STREAM = "IndependentEvents:YearCounts"
"""The stream of the Poisson event count of every synthetic year of an ``sst-iid`` recipe (``generate_sst_iid``
with ``years``): one uniform per year, inverted through the Poisson CDF at the sampler's operative arrival rate."""

PARENT_YEAR_COUNT_STREAM = "ParentEvents:YearCounts"
"""The stream of the Poisson event count of every synthetic year of an ``iid-event`` parent-strata recipe
(``generate_sst_parent_events`` with ``years``)."""

BELOW_THRESHOLD_COUNT_STREAM = "ParametricYears:BelowThresholdCounts"
"""The stream of the count of catalog pairs at or below the parent's threshold in every synthetic year of
``generate_sst_poisson_years`` under the ``empirical`` rule: one uniform per year through the Poisson inverse CDF."""

BELOW_THRESHOLD_PAIR_STREAM = "ParametricYears:BelowThresholdPairs"
"""The stream of the pair of every catalog event at or below the parent's threshold (``generate_sst_poisson_years``
under the ``empirical`` rule): one uniform per event through the pairs' nominal cumulative table."""

BELOW_THRESHOLD_RULES: tuple[str, ...] = ("empirical", "zero-event", "scale")
"""What a parametric recipe does below the parent's event threshold: ``empirical`` keeps the catalog's pairs there at
their catalog rates, ``zero-event`` leaves the parent's empty-year atom without rain, and ``scale`` (annual strata of an
analytic parent only) keeps the continuous GEV below the threshold."""

_GENERATOR = "stochastics"
"""The producer recorded in every manifest."""


def _fail(code: str, message: str) -> None:
    """Raise the recipe error of one refusal."""
    raise RecipeValidationError(code, message)


def _int(value: Any, name: str, minimum: int) -> int:
    """Return an integer argument of at least ``minimum``, refusing booleans."""
    if isinstance(value, (bool, np.bool_)):
        raise TypeError(f"{name} must be an integer; got {value!r}.")
    number = operator.index(value)
    if number < minimum:
        raise ValueError(f"{name} must be at least {minimum}; got {number}.")
    return number


def fixed_quota_events_per_realization(design: TranspositionSamplingDesign, catalog: StormCatalog,
                                       kernels: ResponseKernels, events_per_stratum: int) -> int:
    """Return the events of one realization of a fixed-quota design: its strata times the quota.

    The stratum count is the prepared design's, as ``generate_sst_fixed_quota`` prepares its own copy; it is the
    recipe's ``events_per_realization``, so a cloud-compute manifest can size its event jobs before the plan runs.

    Parameters
    ----------
    design : TranspositionSamplingDesign
        The design; an unprepared copy is prepared, so the caller's design is unchanged.
    catalog : stochastics.catalog.StormCatalog
        The bound catalog.
    kernels : stochastics.transposition.kernels.ResponseKernels
        Prepared kernels of that catalog instance.
    events_per_stratum : int
        E_s, positive.

    Returns
    -------
    int
        ``stratum_count * events_per_stratum``.

    Raises
    ------
    TypeError
        If ``events_per_stratum`` is a boolean or not an integer.
    ValueError
        If ``events_per_stratum`` is not positive.
    """
    quota = _int(events_per_stratum, "events_per_stratum", 1)
    work = design.clone()
    work.prepare(catalog, kernels)
    return int(work.stratum_count) * quota


def _check_binding(design: TranspositionSamplingDesign, catalog: StormCatalog, kernels: ResponseKernels,
                   grid: GridDeclaration) -> str:
    """Return the recipe design of a fixed-quota design, refusing a binding that does not fit the grid."""
    if not isinstance(design, TranspositionSamplingDesign) or type(design).__name__ not in FIXED_QUOTA_DESIGNS:
        raise TypeError(f"design must be one of {tuple(FIXED_QUOTA_DESIGNS)}; got {type(design).__name__}.")
    if not isinstance(catalog, StormCatalog) or not isinstance(kernels, ResponseKernels):
        raise TypeError("catalog and kernels must be a StormCatalog and its ResponseKernels.")
    if kernels.catalog is not catalog:
        _fail(SST_BINDING, "The kernels are bound to a different catalog instance.")
    if not isinstance(grid, GridDeclaration):
        raise TypeError(f"grid must be a GridDeclaration; got {type(grid).__name__}.")
    for index, storm in enumerate(catalog.storms):
        if float(storm.step_hours) != grid.time_step_hours:
            _fail(SST_BINDING, f"Storm {index} has a {storm.step_hours!r} h step; the grid routes at "
                               f"{grid.time_step_hours!r} h.")
        # A storm's first step is written at index offset + 1 (index 0 is the start instant).
        if grid.antecedent_offset_steps + int(storm.steps) > grid.window_steps - 1:
            _fail(SST_BINDING, f"Storm {index} ({storm.steps} steps) does not fit the {grid.window_steps}-step window "
                               f"(its intervals after the start instant) at an antecedent offset of "
                               f"{grid.antecedent_offset_steps} steps.")
    if isinstance(design, ParametricTranspositionDesign):
        if design.depth_units != grid.depth_unit:
            _fail(SST_BINDING, f"The parametric design's depth units {design.depth_units!r} differ from the grid's "
                               f"{grid.depth_unit!r}.")
        if design.parent_definition.critical_duration_hours != grid.critical_duration_hours:
            _fail(SST_BINDING, "The parametric parent's critical duration differs from the grid's.")
    return FIXED_QUOTA_DESIGNS[type(design).__name__]


def _check_configuration_hash(value: Any) -> None:
    """Refuse a model configuration hash that is neither None nor a lower-case SHA-256."""
    if value is not None and (not isinstance(value, str) or len(value) != 64
                              or any(c not in "0123456789abcdef" for c in value)):
        raise ValueError("model_configuration_hash must be a lower-case SHA-256 or None.")

def _seed_vector(seed: int, count: int) -> np.ndarray:
    """Return ``count`` seeds ``Next(1, int.MaxValue)`` of one generator (``seed_vector`` at a derived seed)."""
    return MersenneTwister(seed).next_integers(1, INT32_MAX, count)


def _uniform_tables(seed_of: Callable[[str], int], names: Sequence[str], realizations: int, count: int,
                    layout: str) -> dict[str, np.ndarray]:
    """Return each stream's uniforms, shape ``(realizations, count)``, in the recipe's layout.

    ``seed_of(name)`` is the stream's seed, ``derive_seed(master, name)``. The single pass draws one table of
    ``count`` values from ``MersenneTwister(seed_of(name))`` (``CreateUniformTable``); full uncertainty seeds
    realization r's generator with the r-th entry of ``seed_vector(master, name, R)`` and draws its ``count`` values
    serially in event order. Each stream has its own generator, so drawing one stream's values ahead of another's
    changes no value.
    """
    if layout != "stochastics-full-uncertainty-v1":
        return {name: MersenneTwister(seed_of(name)).next_doubles(count).reshape(1, count) for name in names}
    tables = {}
    for name in names:
        seeds = _seed_vector(seed_of(name), realizations)
        tables[name] = np.stack([MersenneTwister(int(seed)).next_doubles(count) for seed in seeds.tolist()])
    return tables


def _assembler_weights(design: TranspositionSamplingDesign, raw_weights: np.ndarray, masses: np.ndarray,
                       events_per_stratum: int) -> np.ndarray:
    """Return the per-event assembler weights over stratum-major events.

    Unit raw weights give ``pi_s / E_s``; otherwise ``pi_s * (w_e / sum_k w_k)`` with the stratum sum
    accumulated left to right (``math.fsum`` and NumPy's pairwise sum would round differently, so the order is
    fixed).
    """
    weights = np.empty(raw_weights.size)
    for s in range(masses.size):
        span = range(s * events_per_stratum, (s + 1) * events_per_stratum)
        mass = float(masses[s])
        if design.has_unit_raw_weights:
            weight = mass / events_per_stratum
            for i in span:
                weights[i] = weight
            continue
        total = 0.0
        for i in span:
            total += float(raw_weights[i])
        for i in span:
            weights[i] = mass * (float(raw_weights[i]) / total)
    return weights


class _BelowThreshold:
    """The catalog's pairs at or below a parent's event threshold, at their catalog rates (the ``empirical`` rule).

    The parent's events, at rate ``lambda``, take the catalog's events above the threshold ``u``; the rest of the
    catalog's storm rate, ``R - lambda``, stays with the pairs at or below ``u`` in proportion to their nominal
    probabilities ``p``, each pair at rate ``c p`` with ``c = (R - lambda) / sum_{D <= u} p``. For the basin parent
    fitted to the pooled pairs ``lambda = R sum_{D > u} p``, so ``c = R``: every pair below ``u`` keeps its catalog
    rate. A pair of zero depth carries no rain and is left out. A year without a parent event has its maximum below
    ``x`` with probability ``exp(-T(x))``, ``T(x) = c sum_{x < D <= u} p`` (``annual_pair``). An annual parent
    resolved at the catalog's own rate leaves no rate below its threshold.
    """

    def __init__(self, table: Any, threshold: float, storm_rate: float, parent_rate: float) -> None:
        """Collect the pairs, their rates and the tables of both draws."""
        rate = float(storm_rate)
        if not (math.isfinite(rate) and rate > 0.0):
            raise ValueError(f"storm_rate must be positive and finite; got {storm_rate!r}.")
        depths = np.asarray(table.depths, dtype=np.float64)
        nominal = np.asarray(table.nominal_probabilities, dtype=np.float64)
        at_or_below = math.fsum(nominal[depths <= float(threshold)].tolist())
        self.storm_rate = rate
        self.pair_rate = (rate - float(parent_rate)) / at_or_below if rate > parent_rate and at_or_below > 0.0 else 0.0
        keep = np.flatnonzero((depths > 0.0) & (depths <= float(threshold)) & (nominal > 0.0))
        # Ascending depth, ties by pair index: the order of the annual inversion and of the pair draws.
        self.pairs = keep[np.lexsort((keep, depths[keep]))] if self.pair_rate > 0.0 else keep[:0]
        self.depths = depths[self.pairs]
        self.masses = nominal[self.pairs]
        self.rate = self.pair_rate * math.fsum(self.masses.tolist())
        # tail[k]: the rate of the pairs deeper than depths[k], summed in order from the deep end.
        self.tail = np.zeros(self.pairs.size)
        running = 0.0
        for k in range(self.pairs.size - 1, -1, -1):
            self.tail[k] = self.pair_rate * running
            running += float(self.masses[k])
        self.cumulative = _cumulative(self.masses.tolist()) if self.pairs.size else np.zeros(0)

    def pair(self, uniform: float) -> int:
        """Return the pair a uniform draws by nominal probability."""
        return int(self.pairs[_select(self.cumulative, uniform)])

    def annual_pair(self, excess: float, uniform: float) -> int:
        """Return the pair whose depth is a year's maximum below the threshold, or -1 for a year without rain.

        ``excess`` is ``-log F - lambda``: the rate the year's maximum may still exceed. The maximum is the smallest
        pair depth ``x`` with ``T(x) <= excess``; among the pairs of that depth the uniform draws by nominal
        probability. An excess of at least the whole rate is a year without a catalog event.
        """
        if self.pairs.size == 0 or excess >= self.rate:
            return -1
        k = int(np.argmax(self.tail <= excess))
        tied = np.flatnonzero(self.depths == self.depths[k])
        return int(self.pairs[tied[_select(_cumulative(self.masses[tied].tolist()), uniform)]])


def _empirical_storm_rate(catalog: StormCatalog, storm_rate: float | None, parent: Any) -> float:
    """Return the storm rate ``R`` of the ``empirical`` rule: ``storm_rate``, else the catalog's operative rate.

    A catalog whose rate was replaced (``StormCatalog.with_arrival_rate``) by a peaks-over-threshold parent's
    exceedance rate, as ``BasinParentFit.rated_catalog`` does, no longer holds the storm rate: its operative rate would
    leave no rate below the threshold and silently add no catalog event, so it is refused unless ``storm_rate`` is
    given. An annual parent describes the whole annual law at the catalog's rate, so it leaves no rate below its
    threshold at any catalog rate and is never refused.
    """
    if storm_rate is not None:
        return float(storm_rate)
    rate = catalog.operative_arrival_rate
    if (parent.definition.interpretation == "pot_gpd" and rate == parent.arrival_rate
            and any(change == "arrival-rate" for _, change in catalog._lineage)):
        raise ValueError("below_threshold 'empirical' on a catalog re-rated to a peaks-over-threshold parent's rate "
                         "needs storm_rate, the catalog's storm rate before re-rating "
                         "(BasinParentFit.operative_storm_rate); or choose below_threshold 'zero-event'.")
    return rate


def _realization_draws(design: TranspositionSamplingDesign, kernels: ResponseKernels,
                       tables: Mapping[str, np.ndarray], realization: int, events_per_stratum: int,
                       state: Any = None, *, annual: bool = False, zero_below: bool = True,
                       below: _BelowThreshold | None = None) -> dict[str, Any]:
    """Return one realization's decisions: the stratum-major event loop over the design's tables.

    ``state`` is a catalog variant's realization state (``fill_realization_state``); storms then draw through its
    tables. ``annual`` draws the parent strata's bins as annual
    non-exceedances under the lower-tail policy ``zero_below``; an empty-year row keeps storm and placement ``-1``
    and a zero depth. With ``below`` (the ``empirical`` rule) an empty-year row takes the catalog pair whose depth is
    the year's maximum below the threshold, unscaled and with raw weight 1, drawn by the row's pattern uniform.
    """
    strata = design.stratum_count
    count = strata * events_per_stratum
    storms = np.empty(count, dtype=np.int32)
    placements = np.empty(count, dtype=np.int32)
    multipliers = np.ones(count)
    raw = np.empty(count)
    weights = None
    targets = nonexceedances = pairs = donor_pairs = donor_storms = None
    storm_uniforms = tables["Storms"][realization]
    placement_uniforms = tables["Placements"][realization]
    multiplier_uniforms = tables["Multipliers"][realization] if design.uses_multipliers else None
    parametric = isinstance(design, ParametricTranspositionDesign)
    parent_sampler = design.parent_sampler if parametric else None
    if parametric:
        targets, pairs = np.empty(count), np.empty(count, dtype=np.int64)
        bands = [b.index for b in design.sampler.bands if b.nominal_probability > 0.0]
    if parent_sampler is not None:
        # Parent strata draw a joint parent-first batch per bin: Multipliers are the magnitude uniforms, Storms
        # the conditional pattern uniforms; Placements are drawn but unread, so the streams keep their layout.
        # Every bin is drawn first and the drawn pairs' exact depths are evaluated once for all of them.
        weights, nonexceedances = np.empty(count), np.empty(count)
        bins = np.concatenate([parent_sampler.sample_fixed_quota_bin(
            s, multiplier_uniforms[s * events_per_stratum:(s + 1) * events_per_stratum],
            storm_uniforms[s * events_per_stratum:(s + 1) * events_per_stratum], annual, zero_below,
            evaluate_depths=False) for s in range(strata)])
        parent_sampler.complete_pattern_depths(bins)
        for s in range(strata):
            span = slice(s * events_per_stratum, (s + 1) * events_per_stratum)
            rows = bins[span]
            storms[span] = rows[:, 1]
            placements[span] = rows[:, 2]
            multipliers[span] = rows[:, 7]
            raw[span] = rows[:, 12]
            weights[span] = rows[:, 13]
            targets[span] = rows[:, 6]
            nonexceedances[span] = rows[:, 8]
            pairs[span] = rows[:, 0]
        if below is not None:
            rate = _year_rate(parent_sampler)
            table = design.sampler.depth_table
            empty = [(i, below.annual_pair(-math.log(nonexceedances[i]) - rate, float(storm_uniforms[i])))
                     for i in np.flatnonzero(storms < 0).tolist()]
            empty = [(i, pair) for i, pair in empty if pair >= 0]
            # One batch evaluates every drawn catalog pair, each storm's block read once.
            table.pair_peaks([pair for _, pair in empty])
            for i, pair in empty:
                depth = table.pair_peak(pair)[0]
                storms[i], placements[i], pairs[i] = table.storm_indices[pair], table.placement_indices[pair], pair
                targets[i], multipliers[i], raw[i] = depth, compute_scale_factor(depth, depth), 1.0
    elif parametric and design.pattern_pairing == "knn":
        # kNN pairing: each stratum's magnitudes first (Multipliers), then their patterns from the donor sets
        # (Storms); Placements are drawn but unread.
        donor_pairs, donor_storms = np.empty(count), np.empty(count)
        for s in range(strata):
            span = slice(s * events_per_stratum, (s + 1) * events_per_stratum)
            paired = design.sample_paired_events(s, storm_uniforms[span], multiplier_uniforms[span])
            storms[span], placements[span], pairs[span] = paired["storm"], paired["placement"], paired["pair"]
            targets[span], multipliers[span] = paired["target"], paired["multiplier"]
            donor_pairs[span], donor_storms[span] = paired["donor_pairs"], paired["donor_storms"]
        raw[:] = 1.0
    else:
        drawn = parametric and multiplier_uniforms is not None
        if drawn:
            # Draw every storm and placement first, then evaluate the drawn pairs' peaks in one batch (each storm's
            # block read once); the multipliers below read those peaks. The decisions are the per-row loop's.
            for i in range(count):
                s = i // events_per_stratum
                storms[i] = design.sample_storm(s, float(storm_uniforms[i]), state)
                placements[i] = design.sample_placement(s, int(storms[i]), float(placement_uniforms[i]))
            design.sampler.depth_table.pair_peaks(design.find_pair_indices(storms, placements))
        for i in range(count):
            s = i // events_per_stratum
            if drawn:
                storm, placement = int(storms[i]), int(placements[i])
            else:
                storm = design.sample_storm(s, float(storm_uniforms[i]), state)
                placement = design.sample_placement(s, storm, float(placement_uniforms[i]))
            multiplier = 1.0
            if multiplier_uniforms is not None:
                uniform = float(multiplier_uniforms[i])
                multiplier = design.sample_placed_multiplier(s, storm, placement, uniform)
                if parametric:
                    # The target is the band's parent quantile the multiplier was computed from
                    # (multiplier = target / peak depth); the same call, so the same bits.
                    targets[i] = design.sampler.quantile_in_band(bands[s], uniform)
                    pairs[i] = design.scaler.find_pair_index(storm, placement)
            storms[i], placements[i], multipliers[i] = storm, placement, multiplier
            raw[i] = design.compute_raw_weight(storm, placement, multiplier)
    if parent_sampler is not None and design.pattern_pairing == "knn":
        donor_pairs, donor_storms = _donor_diagnostics(design.sampler, targets, storms >= 0)
    if parametric:
        depths = design.evaluate_basin_depths(kernels, np.where(storms >= 0, pairs, -1), multipliers)
    else:
        scratch = np.zeros(design.depth_scratch_length) if design.depth_scratch_length > 0 else None
        depths = np.array([design.evaluate_basin_depth(kernels, int(storms[i]), int(placements[i]),
                                                       float(multipliers[i]), scratch) if storms[i] >= 0 else 0.0
                           for i in range(count)], dtype=np.float64)
    return {"storms": storms, "placements": placements, "multipliers": multipliers, "raw": raw, "weights": weights,
            "depths": depths, "targets": targets, "nonexceedances": nonexceedances, "pairs": pairs,
            "donor_pairs": donor_pairs, "donor_storms": donor_storms}


def _donor_diagnostics(sampler: Any, targets: np.ndarray, paired: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return the donor-set sizes of the kNN-paired rows (NaN for a row whose pattern no donor set chose)."""
    donor_pairs, donor_storms = np.full(targets.size, np.nan), np.full(targets.size, np.nan)
    if paired.any():
        donor_pairs[paired], donor_storms[paired] = sampler.donor_counts(targets[paired])
    return donor_pairs, donor_storms


def _supplied_depths_input(design: Any, pairs: np.ndarray) -> dict[str, str]:
    """Return the ``supplied_pair_depths_sha256`` input of a recipe over a parametric design's pair table."""
    return {"supplied_pair_depths_sha256": design.sampler.depth_table.supplied_depths_sha256(pairs)}


_SEED_UPPER = 2**31 - 1
"""The exclusive upper bound of a full-uncertainty reservoir seed, drawn as ``Next(1, int.MaxValue)``."""


def _slot_values(kind: str, seed_of: Callable[[str], int], stream: str, count: int, layout: str,
                 realizations: int) -> np.ndarray:
    """Return one slot stream's event values, realization-major, in the recipe's layout.

    The single pass reads ``CreateUniformTable(stream, n)`` for a uniform and
    ``CreateSeedVector(master, stream, n)`` for a seed, at the stream's seed ``seed_of(stream)``. Full uncertainty
    seeds realization r's generator with the r-th entry of ``seed_vector(master, stream, R)`` and draws serially in
    event order: one uniform per event, or one ``Next(1, int.MaxValue)`` per event for a seed (drawn for every event,
    skipped and zero-mass ones included).
    """
    if layout != "stochastics-full-uncertainty-v1":
        return (MersenneTwister(seed_of(stream)).next_doubles(count) if kind == "uniform"
                else _seed_vector(seed_of(stream), count))
    parts = []
    for seed in _seed_vector(seed_of(stream), realizations).tolist():
        generator = MersenneTwister(int(seed))
        parts.append(generator.next_doubles(count) if kind == "uniform" else
                     np.array([generator.next_int_range(1, _SEED_UPPER) for _ in range(count)], dtype=np.int32))
    return np.concatenate(parts)


def _slot_columns(slots: RandomSlotTable, seed_of: Callable[[str], int], count: int, reserved: set[str],
                  layout: str = "stochastics-single-pass-v1", realizations: int = 1,
                  name_of: Callable[[str], str] = str, sampling_plan=None,
                  knowledge_slots: bool = False) -> tuple[dict[str, np.ndarray], list[StreamRecord]]:
    """Return the event-cadence slot columns and the streams they were drawn from.

    The stream of a slot is its group (one shared table, the comonotonic starting pools) or its own name; its
    values follow ``_slot_values`` in the recipe's layout, ``count`` events per realization, and its record names
    ``name_of(stream)``, the name passed to ``derive_seed``. With ``knowledge_slots`` the realization-cadence
    percentile and row slots are passed over (the knowledge draw writes them); otherwise they are refused.
    """
    columns: dict[str, np.ndarray] = {}
    streams: list[StreamRecord] = []
    entries = slots.lookup()
    drawn: dict[str, np.ndarray] = {}
    for name, entry in entries.items():
        if entry["kind"] in RECORD_READ_KINDS and entry["cadence"] == "event":
            continue  # supplied from a state record by add_initial_conditions, never drawn here
        if knowledge_slots and entry["cadence"] == "realization" and entry["kind"] in ("percentile", "row"):
            continue  # drawn with the knowledge sources by draw_knowledge
        if entry["cadence"] != "event" or entry["kind"] not in ("uniform", "seed"):
            _fail(SST_SLOTS, f"Slot {name!r} ({entry['kind']}, {entry['cadence']} cadence) is not an event-cadence "
                             "uniform or seed slot.")
        if entry["kind"] == "seed" and entry["group"]:
            _fail(SST_SLOTS, f"Seed slot {name!r} cannot belong to a group.")
        if entry["group"] in entries:
            _fail(SST_SLOTS, f"Slot group {entry['group']!r} has the name of an independent slot.")
        stream = entry["group"] or name
        if stream in reserved:
            _fail(SST_SLOTS, f"Slot stream {stream!r} collides with a storm-transposition stream.")
        if is_knowledge_stream(stream):
            _fail(SST_SLOTS, f"Slot stream {stream!r} collides with a knowledge-uncertainty stream.")
        if stream not in drawn:
            if sampling_plan is None:
                drawn[stream] = _slot_values(entry["kind"], seed_of, stream, count, layout, realizations)
            else:
                drawn[stream] = (sampling_plan.nv_uniforms(stream) if entry["kind"] == "uniform"
                                 else sampling_plan.nv_seeds(stream))
            streams.append(StreamRecord(name_of(stream), layout, "model-slot"))
        columns[("u__" if entry["kind"] == "uniform" else "seed__") + name] = drawn[stream]
    return columns, streams


def _knowledge_refusals_as_recipe_errors(function: Callable[..., Recipe]) -> Callable[..., Recipe]:
    """Re-raise every ``KnowledgeError`` a generator lets escape as a ``RecipeValidationError`` with the same code."""
    @functools.wraps(function)
    def generator(*args: Any, **kwargs: Any) -> Recipe:
        try:
            return function(*args, **kwargs)
        except KnowledgeError as error:
            raise RecipeValidationError(error.code, str(error).removeprefix(f"[{error.code}] ")) from error
    return generator


@_knowledge_refusals_as_recipe_errors
def generate_sst_fixed_quota(
    design: TranspositionSamplingDesign,
    catalog: StormCatalog,
    kernels: ResponseKernels,
    *,
    grid: GridDeclaration,
    events_per_stratum: int,
    master_seed: int,
    mode: str = "PointEstimate",
    realizations: int = 1,
    weight_scope: str = "fixed-quota-event",
    minimum_basin_depth: float = 0.0,
    basin_hit_probability: float = 1.0,
    slots: RandomSlotTable | None = None,
    units: ForcingUnitTable | None = None,
    model_configuration_hash: str | None = None,
    realizations_per_chunk: int | None = None,
    catalog_uncertainty: StormCatalogSource | None = None,
    rate_uncertainty: PoissonRateSource | None = None,
    knowledge_groups: int | None = None,
    refuse_predictive_knowledge: bool = False,
    temperature: CatalogTemperature | None = None,
    sampling_plan=None,
    below_threshold: str = "empirical",
    storm_rate: float | None = None,
    epistemic_scheme: str = "LatinHypercube",
) -> Recipe:
    """Generate the event recipe of a fixed-quota storm-transposition design without routing.

    The decisions are drawn for the configuration and master seed:
    per realization and stratum s (stratum-major), ``events_per_stratum``
    events, each storm ``design.sample_storm(s, u)`` from the ``Storms`` stream, placement
    ``design.sample_placement(s, storm, v)`` from ``Placements`` and, when the design samples multipliers,
    ``design.sample_placed_multiplier(s, storm, placement, w)`` from ``Multipliers``; under parent strata one
    ``SstParentSampler.sample_fixed_quota_bin`` batch per bin. The basin-average depth is
    ``design.evaluate_basin_depth``; the month is the storm date's; an event below ``minimum_basin_depth`` is a
    sampled non-exceeding draw (status 2) that keeps its weight; the weight is ``pi_s / E_s`` under unit raw
    weights, ``pi_s * w_e / sum_k w_k`` otherwise, and the parent sampler's combined weight under parent strata.

    Parameters
    ----------
    design : TranspositionSamplingDesign
        A ``UniformTranspositionDesign``, ``EnumeratedDepthDesign`` or ``ParametricTranspositionDesign``; an
        unprepared copy is prepared, so the caller's design is unchanged.
    catalog : stochastics.catalog.StormCatalog
        The bound catalog.
    kernels : stochastics.transposition.kernels.ResponseKernels
        Prepared kernels of that catalog instance.
    grid : GridDeclaration
        The model grid: every storm's step equals its step and every storm fits its window at the antecedent
        offset; for the parametric design its depth unit and critical duration are the parent's.
    events_per_stratum : int
        E_s, positive.
    master_seed : int
        The run's master seed in ``[0, 2**31)``.
    mode : str, default 'PointEstimate'
        ``PointEstimate`` (layout ``stochastics-single-pass-v1``), ``FullUncertainty`` (layout
        ``stochastics-full-uncertainty-v1``, with or without a knowledge-uncertainty source) or ``Predictive`` with a
        catalog or rate source and ``knowledge_groups`` (layout ``stochastics-single-pass-v1``; a Stochastics extension).
    realizations : int, default 1
        R; 1 in ``PointEstimate``.
    weight_scope : str, default 'fixed-quota-event'
        ``fixed-quota-event``, or ``fixed-quota-annual`` for a ``ParametricTranspositionDesign`` with a magnitude
        stratification of an annual parent law (``PointEstimate`` only, the one mode the reference replay reads
        annual strata in, without a knowledge source, sampling plan or temperature): each row is then one synthetic year whose stratum probability is the annual
        non-exceedance ``F`` (``nonexceedance``), whose ``target`` is the parent's annual quantile ``G^-1(F)`` and
        whose ``year_id`` is its position in the realization; ``counts.synthetic_years`` is the realization's row
        count. A year in the Poisson empty-year atom is a sampled non-exceeding row (status 2, storm, placement and
        pair ``-1``, zero depth, target and multiplier). Every other scope is refused.
    minimum_basin_depth : float, default 0
        The minimum basin-average depth below which an event is skipped, in the catalog's depth unit (0 disables it).
    basin_hit_probability : float, default 1
        The basin hit probability ``p``; ``lambda_basin = p * catalog.operative_arrival_rate``.
    slots : RandomSlotTable, optional
        Model-declared event-cadence uniform and seed slots (``PointEstimate`` and ``FullUncertainty``): a single
        pass draws each slot stream as one table, full uncertainty one generator per realization from the stream's
        seed vector (a uniform, or ``Next(1, int.MaxValue)`` for a seed, per event). In ``FullUncertainty`` also
        the realization-cadence knowledge slots of the model-held sources: percentile slots
        (``StartingPool:{token}.Percentile``, ``ReservoirSrf:{token}``, ``JunctionRating:{token}``,
        ``JunctionLoss:{token}``) take their column of the epistemic design over the consumers (the slot name
        without ``.Percentile``) in ordinal order, written as ``pct__<slot>``; row slots (``Parameters`` with its
        row count and weights, ``StartingPool:{token}.Row``) take one row per realization from their row-pick
        stream (``<slot>.Uncertainty``, ``StartingPool:{token}.Uncertainty``), written as ``row__<slot>``; both
        draw through ``stochastics.knowledge.outer_loop.draw_knowledge`` beside the catalog or rate source.
    units : ForcingUnitTable, optional
        The forcing units the recipe embeds.
    model_configuration_hash : str, optional
        The data holder's lower-case configuration SHA-256, recorded in the inputs.
    realizations_per_chunk : int, optional
        Chunk size of a ``FullUncertainty`` recipe (default 64).
    catalog_uncertainty : stochastics.catalog.bootstrap.StormCatalogSource, optional
        The year-block catalog bootstrap, drawn at ``Catalog.Uncertainty`` (not with the parametric design).
    rate_uncertainty : stochastics.catalog.bootstrap.PoissonRateSource, optional
        The arrival-rate source, drawn at ``PoissonRate.Uncertainty``; at most one of the two sources.
    knowledge_groups : int, optional
        G, the knowledge draws of a ``Predictive`` recipe; ``events_per_stratum`` must be a multiple of it.
    refuse_predictive_knowledge : bool, default False
        Refuse ``Predictive`` with a catalog or rate source.
    temperature : stochastics.catalog.temperature.CatalogTemperature, optional
        The catalog's daily-mean temperature blocks: the recipe declares their co-transposition at each event's
        storm and placement (``stochastics.recipe.temperature.with_temperature``, contracts Section 30.12); the
        decisions are unchanged.
    sampling_plan : SamplingPlan, dict or None, optional
        Opt-in fixed assignments or design settings. The plan owns KU/NV methods
        and stream assignments; fixed-quota weights retain their declared meaning.
    below_threshold : str, default 'empirical'
        What ``fixed-quota-annual`` does below the parent's event threshold ``u`` (``BELOW_THRESHOLD_RULES``):
        ``empirical`` gives a year whose annual non-exceedance ``F`` lies below ``exp(-lambda)`` (no parent event)
        the catalog pair whose depth is that year's maximum among the pairs at or below ``u``, which share the rest of
        the storm rate, ``storm_rate - lambda``, in proportion to their nominal probabilities ``p`` (each at
        ``c p``, ``c = (storm_rate - lambda) / sum_{D <= u} p``; ``c`` is ``storm_rate`` for the pooled basin parent):
        the smallest pair depth ``x`` with ``c sum_{x < D <= u} p <= -log F - lambda``, unscaled; a year beyond every
        such pair has no rain. An annual parent resolved at the catalog's own rate leaves no rate below ``u``. ``zero-event`` leaves every such year without rain, and ``scale`` keeps
        the continuous GEV below ``u`` (an analytic parent only). Recorded in the configuration of an annual recipe;
        unread otherwise.
    storm_rate : float, optional
        The catalog's storm rate ``R`` of the ``empirical`` rule, whose part beyond the parent's rate the pairs below
        ``u`` keep. Default the bound catalog's operative rate; a catalog re-rated to a parent's exceedance rate
        (``BasinParentFit.rated_catalog``) needs the original rate (``BasinParentFit.operative_storm_rate``), and is
        refused without it.
    epistemic_scheme : {'LatinHypercube', 'MonteCarlo'}, default 'LatinHypercube'
        How the percentile slots are assigned: one Latin hypercube over the consumers at the ``Epistemic`` stream,
        or one Monte Carlo stream per consumer (``Epistemic:{consumer}``). The data holder's scheme (the
        ``epistemic_scheme`` the reference exporter records); unread without a percentile slot.

    Returns
    -------
    Recipe
        The validated recipe of design ``FIXED_QUOTA_DESIGNS[type(design).__name__]`` and scope
        ``weight_scope``.

    Raises
    ------
    TypeError
        If an argument is of the wrong type.
    ValueError
        If a count, threshold, probability or hash is out of its domain, or the ``empirical`` rule runs on a catalog
        re-rated to a peaks-over-threshold parent's rate without ``storm_rate``.
    RecipeValidationError
        With code ``fixed-quota-as-iid`` or ``annual-as-iid`` for a likelihood scope, ``sst-weight-scope`` for
        another scope, ``sst-mode`` for an unsupported mode or realization count (``Predictive`` without a
        knowledge source, or under ``refuse_predictive_knowledge``; any mode but ``PointEstimate`` under ``fixed-quota-annual``),
        ``sst-knowledge`` for an unsupported knowledge-uncertainty
        configuration, ``ku-groups`` for a group count that does not divide the strata quota, ``sst-slots`` for an
        unsupported slot (a realization-cadence knowledge slot outside ``FullUncertainty``), ``sst-binding`` for a binding that does not fit the grid, or the contract's own code when
        a value violates the recipe contract.
    """
    annual = weight_scope == "fixed-quota-annual"
    if weight_scope != "fixed-quota-event" and not annual:
        if weight_scope == "iid-event":
            _fail(FIXED_QUOTA_AS_IID, "A fixed-quota design's rows are stratum contributions; they are never IID "
                                      "Poisson event likelihoods. Sample IID events with generate_sst_iid instead.")
        if weight_scope == "annual-maximum":
            _fail(ANNUAL_AS_IID, "A fixed-quota design's rows are stratum contributions, not annual maxima.")
        _fail(SST_WEIGHT_SCOPE, f"A fixed-quota design's rows carry weight scope 'fixed-quota-event' or "
                                f"'fixed-quota-annual'; got {weight_scope!r}.")
    if annual:
        if not isinstance(design, ParametricTranspositionDesign) or design.magnitude is None:
            _fail(SST_WEIGHT_SCOPE, "The fixed-quota-annual scope stratifies an annual parent law: it needs a "
                                    "ParametricTranspositionDesign with a magnitude stratification.")
        if mode != "PointEstimate":
            _fail(SST_MODE, f"A fixed-quota-annual recipe is PointEstimate only (the reference replay refuses "
                            f"annual strata in another mode); got {mode!r}.")
        if catalog_uncertainty is not None or rate_uncertainty is not None:
            _fail(SST_KNOWLEDGE, "A fixed-quota-annual recipe takes no knowledge-uncertainty source: the annual "
                                 "law is mapped at the bound catalog's rate.")
        if sampling_plan is not None or temperature is not None:
            _fail(SST_SOURCES, "A fixed-quota-annual recipe takes no sampling plan and no temperature blocks.")
    if below_threshold not in BELOW_THRESHOLD_RULES:
        raise ValueError(f"below_threshold must be one of {BELOW_THRESHOLD_RULES}; got {below_threshold!r}.")
    if isinstance(design, ParametricTranspositionDesign) and design.magnitude is not None:
        design.magnitude.require_recipe_rule()
    recipe_design = _check_binding(design, catalog, kernels, grid)
    events_per_stratum = _int(events_per_stratum, "events_per_stratum", 1)
    realizations = _int(realizations, "realizations", 1)
    master_seed = _int(master_seed, "master_seed", 0)
    knowledge = catalog_uncertainty is not None or rate_uncertainty is not None
    if catalog_uncertainty is not None and not isinstance(catalog_uncertainty, StormCatalogSource):
        raise TypeError("catalog_uncertainty must be a StormCatalogSource.")
    if rate_uncertainty is not None and not isinstance(rate_uncertainty, PoissonRateSource):
        raise TypeError("rate_uncertainty must be a PoissonRateSource.")
    if catalog_uncertainty is not None and rate_uncertainty is not None:
        _fail(SST_KNOWLEDGE, "Configure at most one of catalog_uncertainty and rate_uncertainty; the year-block "
                             "catalog bootstrap re-estimates the replicate rate itself.")
    if knowledge_groups is not None and mode != "Predictive":
        _fail(SST_KNOWLEDGE, "knowledge_groups belongs to Predictive recipes.")
    if mode == "PointEstimate":
        if realizations != 1:
            _fail(SST_MODE, f"A PointEstimate recipe holds one realization; got {realizations}.")
        if knowledge:
            _fail(SST_KNOWLEDGE, "The catalog and rate sources are knowledge-uncertainty sources; a PointEstimate "
                                 "recipe has none.")
        layout = "stochastics-single-pass-v1"
    elif mode == "FullUncertainty":
        layout = "stochastics-full-uncertainty-v1"
    elif mode == "Predictive" and knowledge and not refuse_predictive_knowledge:
        if realizations != 1:
            _fail(SST_MODE, f"A Predictive recipe holds one realization; got {realizations}.")
        if knowledge_groups is None:
            _fail(SST_KNOWLEDGE, "A Predictive recipe with a catalog or rate source needs knowledge_groups.")
        knowledge_groups = _int(knowledge_groups, "knowledge_groups", 1)
        layout = "stochastics-single-pass-v1"
    elif mode == "Predictive" and knowledge:
        _fail(SST_MODE, "The catalog and rate knowledge-uncertainty sources are outer-realization products; run "
                        "them in full-uncertainty mode (refuse_predictive_knowledge=True).")
    else:
        _fail(SST_MODE, f"Mode {mode!r} is not implemented without a knowledge-uncertainty source: a Predictive "
                        "recipe's knowledge groups come from a catalog or rate source.")
    seed_of, name_of = functools.partial(derive_seed, master_seed), str
    minimum = float(minimum_basin_depth)
    probability = float(basin_hit_probability)
    if not (math.isfinite(minimum) and minimum >= 0.0):
        raise ValueError(f"minimum_basin_depth must be finite and non-negative; got {minimum_basin_depth!r}.")
    if not (math.isfinite(probability) and 0.0 < probability <= 1.0):
        raise ValueError(f"basin_hit_probability must lie in (0, 1]; got {basin_hit_probability!r}.")
    _check_configuration_hash(model_configuration_hash)
    slots = RandomSlotTable.empty() if slots is None else slots
    if not isinstance(slots, RandomSlotTable):
        raise TypeError(f"slots must be a RandomSlotTable; got {type(slots).__name__}.")
    if slots.rows and mode == "Predictive":
        _fail(SST_SLOTS, "Model-held slots are supplied in PointEstimate and FullUncertainty recipes only.")
    slot_entries = slots.lookup()
    for index, name in enumerate(slots["slot"].tolist() if slots.rows else []):
        slot_entries[name]["row_weights"] = slots["row_weights"][index]
    realization_slots = [name for name, entry in slot_entries.items() if entry["cadence"] == "realization"]
    if realization_slots and mode != "FullUncertainty":
        _fail(SST_SLOTS, f"Realization-cadence knowledge slots ({', '.join(realization_slots)}) are supplied in "
                         "FullUncertainty recipes only.")
    percentile_consumers, row_slots = _knowledge_slots(slot_entries, mode) if realization_slots else ([], [])
    if any(c.consumer == "FrequencyCurve" for c in percentile_consumers):
        _fail(SST_SLOTS, "A storm-transposition run has no frequency curve; the FrequencyCurve slot is refused.")
    if epistemic_scheme not in ("LatinHypercube", "MonteCarlo"):
        raise ValueError(f"epistemic_scheme must be 'LatinHypercube' or 'MonteCarlo'; got {epistemic_scheme!r}.")
    model_knowledge = bool(percentile_consumers or row_slots)

    work = design.clone()
    work.prepare(catalog, kernels)
    strata = work.stratum_count
    masses = np.array(work.stratum_masses, dtype=np.float64)
    if catalog_uncertainty is not None and isinstance(work, ParametricTranspositionDesign):
        _fail(SST_KNOWLEDGE, "The catalog bootstrap is not supported with the parametric design.")
    per_realization = strata * events_per_stratum
    if per_realization > np.iinfo(np.int32).max:
        raise ValueError("The strata times events_per_stratum must fit int32.")
    names = ["Storms", "Placements"] + (["Multipliers"] if work.uses_multipliers else [])
    plan = None
    if sampling_plan is not None:
        from stochastics.recipe.sampling_plan import bind_plan
        if mode == "Predictive":
            raise ValueError("The nested sampling plan does not support Predictive mode.")
        uniform_names, seed_names = set(names), set()
        for name, entry in slots.lookup().items():
            if entry["kind"] in ("uniform", "seed") and entry["cadence"] == "event":
                (uniform_names if entry["kind"] == "uniform" else seed_names).add(entry["group"] or name)
        source_seeds = (["Catalog.Uncertainty"] if catalog_uncertainty is not None else
                        ["PoissonRate.Uncertainty"] if rate_uncertainty is not None else [])
        from stochastics.transposition.depth_table import context_fingerprint
        binding = {"family": recipe_design, "mode": mode, "catalog": catalog.content_fingerprint,
                   "geometry": context_fingerprint(kernels, grid.critical_duration_hours),
                   "design": work.to_dict(), "grid": grid.fingerprint, "slots": slots.content_sha256,
                   "units": None if units is None else units.content_sha256,
                   "minimum_basin_depth": minimum, "basin_hit_probability": probability,
                   "model_configuration_hash": model_configuration_hash,
                   **_knowledge_configuration(catalog_uncertainty, rate_uncertainty, knowledge_groups),
                   **({"epistemic_scheme": epistemic_scheme} if model_knowledge else {}),
                   "ku_source_methods": {name: "existing-source-at-explicit-run-seed" for name in source_seeds}}
        plan = bind_plan(sampling_plan, master_seed=master_seed, realizations=realizations,
                         counts=[events_per_stratum]*strata, masses=masses.tolist(), binding=binding,
                         ku_streams=[c.consumer for c in percentile_consumers] + [r.stream for r in row_slots],
                         ku_seed_streams=source_seeds,
                         nv_streams=sorted(uniform_names), seed_streams=sorted(seed_names))
        if catalog_uncertainty is not None and plan.to_document()["ku"]["method"] != "MonteCarlo":
            raise ValueError("Catalog bootstrap uses basic MonteCarlo resampling, never LHS.")
        layout = "stochastics-plan-v1"
    tables = ({name: plan.nv_uniforms(name).reshape(realizations, per_realization) for name in names}
              if plan is not None else _uniform_tables(seed_of, names, realizations, per_realization, layout))
    parent_strata = isinstance(work, ParametricTranspositionDesign) and work.parent_sampler is not None
    below = None
    if annual and below_threshold == "empirical":
        below = _BelowThreshold(work.sampler.depth_table, work.sampler.parent.threshold,
                                _empirical_storm_rate(catalog, storm_rate, work.sampler.parent),
                                work.sampler.parent.arrival_rate)

    base_lambda = basin_arrival_rate(catalog, probability)
    ku = None
    if knowledge or model_knowledge:
        config = replace(
            KnowledgeConfig.storm_transposition(catalog, probability, catalog_uncertainty=catalog_uncertainty,
                                                rate_uncertainty=rate_uncertainty),
            scheme=epistemic_scheme, percentile_consumers=tuple(percentile_consumers), row_slots=tuple(row_slots))
        ku = draw_knowledge(config, knowledge_groups if mode == "Predictive" else realizations,
                            master_seed, sampling_plan=plan)

    def variant(index: int) -> tuple[Any, np.ndarray]:
        """Return a knowledge draw's realization state and stratum masses (the base ones without a catalog)."""
        if ku is None or ku.multiplicities is None:
            return None, masses
        state = work.create_realization_state()
        work.fill_realization_state(state, ku.multiplicities[index].tolist())
        return state, np.array(work.stratum_masses_of(state), dtype=np.float64)

    parts: dict[str, list[np.ndarray]] = {}
    strata_masses: list[np.ndarray] = []
    ku_group = None
    if mode == "Predictive":
        assert ku is not None and knowledge_groups is not None
        ku_group = balanced_groups(strata, events_per_stratum, knowledge_groups)
        joined = _predictive_draws(work, kernels, tables, events_per_stratum, knowledge_groups,
                                   [variant(g) for g in range(knowledge_groups)])
        strata_masses.append(joined.pop("stratum_masses"))
    else:
        for r in range(realizations):
            state, realization_masses = variant(r)
            draws = _realization_draws(work, kernels, tables, r, events_per_stratum, state, annual=annual,
                                       zero_below=below_threshold != "scale", below=below)
            if draws["weights"] is None:
                draws["weights"] = _assembler_weights(work, draws["raw"], realization_masses, events_per_stratum)
            strata_masses.append(realization_masses)
            for key, value in draws.items():
                if value is not None:
                    parts.setdefault(key, []).append(value)
        joined = {key: np.concatenate(values) for key, values in parts.items()}
    n = realizations * per_realization
    storms, placements, multipliers = joined["storms"], joined["placements"], joined["multipliers"]
    # An annual row in the empty-year atom names no storm (-1): no month, no draw identity, never routed.
    empty = storms < 0
    months = np.where(empty, 0, _storm_months(catalog)[storms]).astype(np.int8)
    skipped = ((joined["depths"] < minimum) if minimum > 0.0 else np.zeros(n, dtype=bool)) | empty
    identities = draw_ids(catalog.content_fingerprint, storms, placements, multipliers)
    # A stratum a catalog variant emptied carries zero weight and is not routed.
    weightless = (joined["weights"] == 0.0) if catalog_uncertainty is not None else np.zeros(n, dtype=bool)
    columns: dict[str, Any] = {
        "event_index": np.arange(n, dtype=np.int64),
        "realization_id": np.repeat(np.arange(realizations, dtype=np.int32), per_realization),
        "event_in_realization": np.tile(np.arange(per_realization, dtype=np.int32), realizations),
        "stratum_id": np.tile(np.repeat(np.arange(strata, dtype=np.int32), events_per_stratum), realizations),
        "weight": joined["weights"], "log_weight": np.zeros(n),
        "status": np.where(weightless, EventStatus.ZERO_MASS,
                           np.where(skipped, EventStatus.SKIPPED_DRAW, EventStatus.ROUTE)).astype(np.int8),
        "month": months, "event_start": anchor_ticks(grid, months),
        "year_id": (np.tile(np.arange(per_realization, dtype=np.int32), realizations) if annual
                    else np.full(n, -1, dtype=np.int32)),
        "block_id": np.full(n, -1, dtype=np.int32),
        "draw_id": np.array([None if e else i for e, i in zip(empty.tolist(), identities, strict=True)], dtype=object),
        "storm_index": storms, "placement_index": placements, "multiplier": multipliers,
        "raw_weight": joined["raw"], "basin_average_depth": joined["depths"],
    }
    if "targets" in joined:
        columns["target"] = joined["targets"]
        columns["pair_index"] = joined["pairs"]
    if "nonexceedances" in joined:
        columns["nonexceedance"] = joined["nonexceedances"]
    if "donor_pairs" in joined:
        columns["diag__donor_pair_count"] = joined["donor_pairs"]
        columns["diag__donor_storm_count"] = joined["donor_storms"]
    layout_streams = [StreamRecord(name_of(name), layout, _STREAM_CONSUMERS[name]) for name in names]
    slot_columns, slot_streams = _slot_columns(slots, seed_of, per_realization, set(names), layout, realizations,
                                               name_of, sampling_plan=plan, knowledge_slots=True)
    columns.update(slot_columns)
    if ku is not None:
        layout_streams += [StreamRecord(name, layout, "knowledge-uncertainty") for name in ku.streams]
        if ku_group is not None:
            columns.update(predictive_columns(ku, ku_group))

    lambda_basin = base_lambda
    native = numerics_identity()
    inputs: dict[str, Any] = {"catalog_fingerprint": catalog.content_fingerprint,
                              "grid_fingerprint": grid.fingerprint, "numerics_assembly_sha256": native.sha256}
    if plan is not None:
        inputs["sampling_plan"] = plan.to_document()
    if isinstance(work, EnumeratedDepthDesign):
        inputs["stratification_fingerprint"] = work.stratification.fingerprint
    if isinstance(work, ParametricTranspositionDesign):
        table = work.sampler.depth_table
        inputs.update(depth_table_metrics=str(table.metric_fingerprint), depth_table_binding=str(table.context_fingerprint),
                      sampling_fingerprint=str(work.sampler.context_fingerprint),
                      **_supplied_depths_input(work, joined["pairs"]))
    if slots.rows:
        inputs["slot_table_sha256"] = slots.content_sha256
    if units is not None:
        if not isinstance(units, ForcingUnitTable):
            raise TypeError(f"units must be a ForcingUnitTable; got {type(units).__name__}.")
        inputs["unit_table_fingerprint"] = units.content_sha256
    if model_configuration_hash is not None:
        inputs["model_configuration_hash"] = model_configuration_hash
    # A conditional pattern tilt multiplies the magnitude shares after their normalization.
    # With nominal patterns the assembled weights still sum to the exact bin probability.
    magnitude_only = (parent_strata and work.parent_sampler.magnitude.rule == "importance_weighted"
                      and work.parent_sampler.pattern_depth_exponent == 0. and work.parent_sampler.pattern_tilt is None)
    manifest = RecipeManifest(
        design=recipe_design, mode=mode, weight_scope=weight_scope,
        normalization="unnormalized" if parent_strata and not magnitude_only else "self-normalized-within-stratum",
        counts=RecipeCounts(realizations, per_realization, strata, events_per_stratum,
                            per_realization if annual else None), grid=grid,
        seeds=SeedDeclaration(layout, master_seed=master_seed), generator=_GENERATOR, generator_version=__version__,
        streams=tuple(layout_streams + slot_streams), numerics_version=native.version,
        configuration={"design": work.to_dict(), "events_per_stratum": events_per_stratum,
                       "minimum_basin_depth": minimum, "basin_hit_probability": probability,
                       "stratum_masses": masses.tolist(),
                       **({"below_threshold": below_threshold} if annual else {}),
                       **({"below_threshold_storm_rate": below.storm_rate, "below_threshold_pair_rate": below.pair_rate,
                           "below_threshold_rate": below.rate}
                          if below is not None else {})},
        inputs=inputs, annualization={"lambda_basin": lambda_basin, "basin_hit_probability": probability})
    strata_table = StrataTable({
        "realization_id": np.repeat(np.arange(realizations, dtype=np.int32), strata),
        "stratum_id": np.tile(np.arange(strata, dtype=np.int32), realizations),
        "mass": np.concatenate(strata_masses), "events": np.full(realizations * strata, events_per_stratum,
                                                                 dtype=np.int32)})
    chains = None
    if ku is not None:
        chains = chain_table(ku)
        manifest = replace(manifest, configuration={**manifest.configuration, **_knowledge_configuration(
            catalog_uncertainty, rate_uncertainty, knowledge_groups),
            **({"epistemic_scheme": epistemic_scheme} if model_knowledge else {})})
    if ku is not None and mode == "FullUncertainty":
        realizations_rows = realization_table(ku)
    elif realizations == 1 and mode != "FullUncertainty":
        realizations_rows = RealizationTable.single(lambda_basin=lambda_basin)
    else:
        realizations_rows = RealizationTable({
            "realization_id": np.arange(realizations, dtype=np.int32),
            "curve_row": np.full(realizations, -1, dtype=np.int32), "areal_factor": np.ones(realizations),
            "seasonality": np.zeros((realizations, 12)), "rate_scale": np.ones(realizations),
            "lambda_basin": np.full(realizations, lambda_basin),
            "multiplicities_ref": np.full(realizations, -1, dtype=np.int64)})
    recipe = Recipe.build(manifest, columns, realizations=realizations_rows, strata=strata_table, units=units,
                          slots=slots, chains=chains, realizations_per_chunk=realizations_per_chunk)
    return recipe if temperature is None else with_temperature(recipe, catalog, temperature)


def _knowledge_configuration(catalog_uncertainty: StormCatalogSource | None,
                             rate_uncertainty: PoissonRateSource | None, groups: int | None) -> dict[str, Any]:
    """Return the knowledge-uncertainty entries of the generator configuration."""
    entries: dict[str, Any] = {}
    if catalog_uncertainty is not None:
        entries["catalog_uncertainty"] = catalog_uncertainty.to_dict()
    if rate_uncertainty is not None:
        entries["rate_uncertainty"] = rate_uncertainty.to_dict()
    if groups is not None:
        entries["knowledge_groups"] = groups
        entries["knowledge_layout"] = "group-balanced-blocks"
    return entries


def _predictive_draws(design: TranspositionSamplingDesign, kernels: ResponseKernels,
                      tables: Mapping[str, np.ndarray], events_per_stratum: int, groups: int,
                      variants: Sequence[tuple[Any, np.ndarray]]) -> dict[str, Any]:
    """Return a group-balanced Predictive pass: within each stratum, block g of ``E / G`` events is group g.

    Each block draws its storms through its group's catalog variant and carries the assembler weights of
    that variant over the block, divided by G, so each group holds mass 1/G and each stratum the groups' mean
    mass. The per-stratum masses (the mean of the groups' masses, accumulated in group order) are returned under
    ``stratum_masses``.
    """
    strata = design.stratum_count
    quota = events_per_stratum // groups
    count = strata * events_per_stratum
    membership = balanced_groups(strata, events_per_stratum, groups)
    draws: dict[str, Any] = {}
    for g, (state, group_masses) in enumerate(variants):
        rows = np.flatnonzero(membership == g)
        block = {name: values[:, rows] for name, values in tables.items()}
        part = _realization_draws(design, kernels, block, 0, quota, state)
        weights = part["weights"] if part["weights"] is not None else _assembler_weights(design, part["raw"],
                                                                                        group_masses, quota)
        part["weights"] = weights / groups
        for key, value in part.items():
            if value is None:
                continue
            if key not in draws:
                draws[key] = np.empty(count, dtype=value.dtype)
            draws[key][rows] = value
    mean = np.zeros(strata)
    for _, group_masses in variants:
        mean += group_masses / groups
    draws["stratum_masses"] = mean
    return draws


# -- IID, annual and parent-strata samplers ----------------------------------------------------------------------

def _uniform_provenance(uniforms: np.ndarray, master_seed: int) -> dict[str, Any]:
    """Return the provenance of caller-supplied uniforms: their shape and the SHA-256 of their float64 bytes."""
    data = np.ascontiguousarray(uniforms, dtype="<f8")
    return {"master_seed": master_seed, "uniform_shape": list(data.shape),
            "uniforms_sha256": hashlib.sha256(data.tobytes()).hexdigest()}


def _through_product(export: Any, sampler: Any, batch: Mapping[str, Any], provenance: Mapping[str, Any],
                     grid: GridDeclaration, master_seed: int) -> Recipe:
    """Write the product with its own writer (its checks included), read it back and convert it to a recipe."""
    from stochastics.sampling.products import read_product
    with tempfile.TemporaryDirectory(prefix="sst-recipe-") as folder:
        path = export(sampler, batch, Path(folder) / "product", provenance=dict(provenance))
        metadata, arrays = read_product(path)
    recipe = recipe_from_sst_product(metadata, arrays, grid=grid, master_seed=master_seed, generator=_GENERATOR,
                                     generator_version=__version__)
    aligned = getattr(sampler, "aligned_sampler", sampler)
    if aligned.parent is None:
        return recipe
    # A parametric product's pair table is the one a replaying model is given as supplied depths.
    digest = aligned.depth_table.supplied_depths_sha256(np.asarray(arrays["pair_index"]))
    manifest = replace(recipe.manifest, inputs={**recipe.manifest.inputs, "supplied_pair_depths_sha256": digest})
    return replace(recipe, manifest=manifest)


def _checked_uniforms(uniforms: Any, columns: int) -> np.ndarray:
    """Return caller-supplied uniforms as a float64 array of the given column count."""
    values = np.array(uniforms, dtype=np.float64)
    if values.ndim != 2 or values.shape[1] != columns or values.shape[0] < 1:
        raise ValueError(f"uniforms must have shape (rows, {columns}) with at least one row; got {values.shape}.")
    return values


def _positive_doubles(generator: MersenneTwister, count: int) -> np.ndarray:
    """Return the generator's next ``count`` values on ``(0, 1)``: its ``next_double`` stream with exact zeros discarded.

    Drawing in blocks and keeping the positive values in order consumes the stream exactly as discarding each zero
    as it is drawn would, so a reproduction draws one value at a time and skips ``0.0``.
    """
    values = generator.next_doubles(count)
    kept = values[values > 0.0]
    while kept.size < count:
        more = generator.next_doubles(count - kept.size)
        kept = np.concatenate([kept, more[more > 0.0]])
    return kept


class _SamplerDraws:
    """The uniforms of an event-sampler generator, their provenance and, when Stochastics derived them, their streams.

    Two sources, exactly one per call: caller-supplied ``uniforms`` (the override; ``master_seed`` is provenance,
    the recipe unchanged from earlier releases), or a ``master_seed`` with an event count (layout
    ``stochastics-single-pass-v1``: column j is ``MersenneTwister(derive_seed(master, names[j])).next_doubles(events)``).
    """

    def __init__(self, uniforms: Any, names: Sequence[str], *, master_seed: int | None, events: int | None,
                 consumer: str, positive_first: bool = False, unused: Sequence[int] = ()) -> None:
        """Resolve the source and draw the uniforms (see the class)."""
        columns = len(names)
        self.streams: tuple[StreamRecord, ...] | None = None
        if uniforms is not None:
            if events is not None:
                _fail(SST_SOURCES, "Caller-supplied uniforms take no event count; they are the explicit override of "
                                   "the derived streams.")
            if master_seed is None:
                raise TypeError("Caller-supplied uniforms need master_seed, the seed they descend from (provenance).")
            self.values = _checked_uniforms(uniforms, columns)
            self.master_seed = _int(master_seed, "master_seed", 0)
            self.provenance: dict[str, Any] = _uniform_provenance(self.values, self.master_seed)
            return
        if master_seed is None:
            _fail(SST_SOURCES, "Give the master seed the derived streams descend from.")
        if events is None:
            _fail(SST_SOURCES, "Derived streams need the number of events (or years) to draw.")
        count = _int(events, "events", 1)
        self.master_seed = _int(master_seed, "master_seed", 0)
        layout = "stochastics-single-pass-v1"
        seed_of = functools.partial(derive_seed, self.master_seed)
        values = np.zeros((count, columns))
        records = []
        for j, name in enumerate(names):
            if j in unused:
                continue
            generator = MersenneTwister(seed_of(name))
            values[:, j] = _positive_doubles(generator, count) if positive_first and j == 0 else \
                generator.next_doubles(count)
            records.append(StreamRecord(name, layout, f"{consumer} uniform column {j}"))
        self.values = values
        self.layout = layout
        self.streams = tuple(records)
        self.provenance = {"stream_layout": layout, "streams": [record.name for record in records],
                           "master_seed": self.master_seed,
                           **{k: v for k, v in _uniform_provenance(values, self.master_seed).items()
                              if k != "master_seed"}}

    def finish(self, recipe: Recipe) -> Recipe:
        """Return the recipe with the derived streams and their seeds in its manifest."""
        if self.streams is None:
            return recipe
        manifest = replace(recipe.manifest, streams=self.streams,
                           seeds=SeedDeclaration(self.layout, master_seed=self.master_seed))
        return replace(recipe, manifest=manifest)


def _storm_months(catalog: StormCatalog) -> np.ndarray:
    """Return each catalog storm's calendar month (int8, in catalog order), for gathering by storm index."""
    return np.array([storm.storm_date.month for storm in catalog.storms], dtype=np.int8)


def _year_rate(sampler: Any) -> float:
    """Return the event rate of an IID or parent-strata sampler: its resolved parent's, else the operative rate.

    The resolved parent's rate is the operative catalog rate except for a generic annual law with a negative floor
    quantile, whose events are its positive annual depths at ``-ln G(0)`` (``RainfallParentDefinition.resolve``).
    """
    aligned = getattr(sampler, "aligned_sampler", sampler)
    parent = aligned.parent
    return float(aligned.arrival_rate if parent is None else parent.arrival_rate)


def _year_count_stream(sampler: Any) -> str:
    """Return the year-count stream of a sampler: the parent-strata stream for a parent sampler."""
    return PARENT_YEAR_COUNT_STREAM if hasattr(sampler, "aligned_sampler") else INDEPENDENT_YEAR_COUNT_STREAM


def _poisson_counts(rate: float, years: int, seed: int) -> np.ndarray:
    """Return ``years`` Poisson counts at ``rate``: the Numerics Poisson inverse CDF of one uniform per year.

    The uniforms are ``MersenneTwister(seed).next_doubles(years)``, inverted in year order through
    ``pynumerics.distributions.Poisson(rate).inverse_cdf``.
    """
    from pynumerics.distributions import Poisson

    if not math.isfinite(rate) or rate <= 0.0:
        raise ValueError(f"Poisson year counts need a positive finite arrival rate; the sampler's is {rate!r}.")
    uniforms = MersenneTwister(seed).next_doubles(years)
    drawn = np.asarray(Poisson(rate).inverse_cdf(uniforms), dtype=np.float64)
    if not bool(np.all(np.isfinite(drawn) & (drawn >= 0.0) & (drawn <= INT32_MAX) & (drawn == np.floor(drawn)))):
        raise ValueError(f"A Poisson year count at the arrival rate {rate!r} is not representable.")
    return drawn.astype(np.int64)


def poisson_year_counts(sampler: SstEventSampler | SstParentSampler, years: int, *,
                        master_seed: int) -> np.ndarray:
    """Return the Poisson event count of every synthetic year an IID recipe of ``sampler`` lays its events over.

    The counts are a sampling decision of their own stream: ``INDEPENDENT_YEAR_COUNT_STREAM`` for an IID event
    sampler, ``PARENT_YEAR_COUNT_STREAM`` for a parent-strata sampler. Year y draws the y-th uniform of
    ``MersenneTwister(derive_seed(master_seed, stream))``, inverted through the Poisson CDF at the sampler's
    event rate: its resolved parent's rate, else the operative catalog rate. The event uniforms come from their own
    streams, so drawing the counts never moves an event draw. The recipe of ``years`` synthetic years holds exactly ``counts.sum()`` events.

    Parameters
    ----------
    sampler : stochastics.sampling.events.SstEventSampler or stochastics.sampling.parent_strata.SstParentSampler
        The prepared sampler; its event rate is the Poisson mean of every year.
    years : int
        The synthetic years, positive.
    master_seed : int
        The run's master seed, in ``[0, 2**31)``.

    Returns
    -------
    numpy.ndarray
        The int64 count of every synthetic year, empty years included.

    Raises
    ------
    ValueError
        If ``years`` or ``master_seed`` is out of its domain, or a count is not representable.

    Examples
    --------
    See the user guide *SST events for external consumers* for a run laid over Poisson years.
    """
    count = _int(years, "years", 1)
    stream = _year_count_stream(sampler)
    seed = derive_seed(_int(master_seed, "master_seed", 0), stream)
    return _poisson_counts(_year_rate(sampler), count, seed)


def arrival_year_counts(sampler: SstEventSampler | SstParentSampler, years: int, *, master_seed: int,
                        arrivals: ArrivalModel) -> np.ndarray:
    """Return the event count of every synthetic year under an arrival model, on ``poisson_year_counts``' stream.

    Year y inverts the same y-th uniform as ``poisson_year_counts`` through the model's count law at the sampler's
    event rate (``arrivals.with_mean(rate).count_ppf``); a Poisson model returns ``poisson_year_counts`` bit for
    bit. The water-year-coupled family is refused: its marks are tilted by the year's class activities, which an
    iid event sampler cannot draw; lay its events out with ``lay_years``.

    Parameters
    ----------
    sampler : stochastics.sampling.events.SstEventSampler or stochastics.sampling.parent_strata.SstParentSampler
        The prepared sampler; its event rate is the mean of every year.
    years : int
        The synthetic years, positive.
    master_seed : int
        The run's master seed, in ``[0, 2**31)``.
    arrivals : arrival model
        The count law (``stochastics.transposition.arrivals``); only its family and shape are read.

    Returns
    -------
    numpy.ndarray
        The int64 count of every synthetic year.

    Raises
    ------
    ValueError
        For the coupled family, or an out-of-domain argument.
    """
    if arrivals is None or getattr(arrivals, "is_poisson", False):
        return poisson_year_counts(sampler, years, master_seed=master_seed)
    if getattr(arrivals, "family", None) == "water-year-coupled":
        raise ValueError("Direct year counts draw iid marks; the water-year-coupled marks are tilted by each year's "
                         "class activities. Draw the events first and lay them out with lay_years.")
    count = _int(years, "years", 1)
    seed = derive_seed(_int(master_seed, "master_seed", 0), _year_count_stream(sampler))
    model = arrivals.with_mean(_year_rate(sampler))
    return np.asarray(model.count_ppf(MersenneTwister(seed).next_doubles(count)), dtype=np.int64)


class _PoissonYears:
    """The Poisson synthetic years of an IID recipe: the counts, their stream record and the event years."""

    def __init__(self, sampler: Any, years: int, *, master_seed: int, arrivals: Any = None) -> None:
        """Draw the counts from the run's master seed (the arrival model's law when one is given)."""
        self.years = _int(years, "years", 1)
        self.stream = _year_count_stream(sampler)
        self.rate = _year_rate(sampler)
        poisson = arrivals is None or getattr(arrivals, "is_poisson", False)
        if poisson:
            self.counts = poisson_year_counts(sampler, self.years, master_seed=master_seed)
        else:
            self.counts = arrival_year_counts(sampler, self.years, master_seed=master_seed, arrivals=arrivals)
        name, layout = self.stream, "stochastics-single-pass-v1"
        self.total = int(self.counts.sum())
        if self.total == 0:
            raise ValueError(f"The {self.years} Poisson years at the arrival rate {self.rate!r} hold no event; draw "
                             f"more years.")
        counts_sha = hashlib.sha256(np.ascontiguousarray(self.counts, dtype="<i8").tobytes()).hexdigest()
        if poisson:
            self.record = StreamRecord(name, layout, "Poisson event count of each synthetic year")
            self.configuration = {"poisson_years": {
                "stream": self.stream, "years": self.years, "arrival_rate": self.rate, "events": self.total,
                "counts_sha256": counts_sha}}
        else:
            self.record = StreamRecord(name, layout, f"{arrivals.family} event count of each synthetic year")
            self.configuration = {"arrival_model": {
                **arrivals.with_mean(self.rate).provenance(), "layout": "direct-year-counts", "stream": self.stream,
                "years": self.years, "arrival_rate": self.rate, "events": self.total, "counts_sha256": counts_sha}}

    def year_ids(self) -> np.ndarray:
        """Return the synthetic year of every event, in event order."""
        return np.repeat(np.arange(self.years, dtype=np.int32), self.counts)


def _annotated(recipe: Recipe, *, year_id: np.ndarray | None, synthetic_years: int | None,
               streams: Sequence[StreamRecord] = (), configuration: Mapping[str, Any] | None = None) -> Recipe:
    """Return the recipe with its synthetic years, extra stream records and configuration entries."""
    m = recipe.manifest
    events = recipe.events()
    columns = {name: events[name] for name in events.names}
    if year_id is not None:
        columns["year_id"] = np.asarray(year_id, dtype=np.int32)
    manifest = replace(m, counts=replace(m.counts, synthetic_years=synthetic_years),
                       streams=tuple(m.streams) + tuple(streams),
                       configuration={**dict(m.configuration), **dict(configuration or {})})
    return Recipe.build(manifest, columns, realizations=recipe.realizations,
                        strata=recipe.strata if recipe.strata.rows else None)


def _years_plan(sampler: Any, uniforms: Any, years: int | None, events: int | None,
                master_seed: int | None, arrivals: Any = None) -> _PoissonYears | None:
    """Return the Poisson years of an IID call, refusing the source combinations they do not take."""
    if years is None:
        if arrivals is not None:
            _fail(SST_SOURCES, "An arrival model sets the count of each synthetic year; give years.")
        return None
    if uniforms is not None:
        _fail(SST_SOURCES, "Caller-supplied uniforms fix the event count; Poisson years derive it, so they take no "
                           "uniforms.")
    if events is not None:
        _fail(SST_SOURCES, "Give either events or years: the Poisson years decide the event count.")
    if master_seed is None:
        _fail(SST_SOURCES, "Give the master seed the Poisson years and the events derive from.")
    return _PoissonYears(sampler, years, master_seed=master_seed, arrivals=arrivals)


def _with_years(recipe: Recipe, plan: _PoissonYears | None) -> Recipe:
    """Return an IID recipe laid over its Poisson years."""
    if plan is None:
        return recipe
    return _annotated(recipe, year_id=plan.year_ids(), synthetic_years=plan.years, streams=(plan.record,),
                      configuration=plan.configuration)


def generate_sst_iid(sampler: SstEventSampler, uniforms: ArrayLike | None = None, *, grid: GridDeclaration,
                     master_seed: int | None = None, events: int | None = None, years: int | None = None,
                     arrivals: ArrivalModel | None = None) -> Recipe:
    """Generate the ``sst-iid`` recipe of an IID event batch (``iid-event`` scope).

    The batch is ``stochastics.sampling.events.sample_events(sampler, uniforms)``; the recipe carries every event
    as a row with its full event likelihood (``weight`` the event likelihood ratio, ``log_weight`` its logarithm),
    and ``to_sst_product`` returns the ``stochastics.sst.events`` product ``export_events`` writes for the same
    batch and provenance.

    The uniforms come from exactly one source. Caller-supplied ``uniforms`` are the explicit override (the recipe is
    the one earlier releases wrote for them, ``master_seed`` its provenance). Otherwise Stochastics derives them
    from the streams ``INDEPENDENT_EVENT_STREAMS``, one per column: with ``master_seed`` and ``events`` (layout
    ``stochastics-single-pass-v1``) column j is ``MersenneTwister(derive_seed(master_seed, name_j)).next_doubles(events)``.

    With ``years`` in place of ``events`` the events fill Poisson synthetic years: the year counts are
    ``poisson_year_counts`` (stream ``INDEPENDENT_YEAR_COUNT_STREAM``, at the sampler's operative arrival rate),
    the events their sum, drawn exactly as ``events=counts.sum()`` draws them, and the recipe adds ``year_id``
    (the events fill the years in row order) and ``counts.synthetic_years``, which the post-processor's
    ``PoissonEvents`` measure reads.

    Parameters
    ----------
    sampler : stochastics.sampling.events.SstEventSampler
        The prepared IID sampler.
    uniforms : array_like, optional
        Shape ``(events, 4)``: band, storm, placement and magnitude uniforms in ``[0, 1)``.
    grid : GridDeclaration
        The model grid the events will be routed on.
    master_seed : int, optional
        In ``[0, 2**31)``: the seed caller-supplied uniforms descend from (provenance), or the master seed of the
        derived streams.
    events : int, optional
        The number of derived events (``master_seed`` without uniforms).
    years : int, optional
        The Poisson synthetic years of derived streams (in place of ``events``).
    arrivals : arrival model, optional
        The count law of the synthetic years (``arrival_year_counts``); Poisson by default, bit for bit.

    Returns
    -------
    Recipe
        A ``PointEstimate`` recipe of design ``sst-iid``; the product provenance records the uniforms' shape and
        SHA-256, and for derived uniforms their layout and streams, which the manifest's ``streams`` also lists.

    Raises
    ------
    ValueError
        If the uniforms are invalid, the product's own checks refuse the batch, or the Poisson years hold no event.
    RecipeValidationError
        Code ``sst-sources`` for a combination of sources, seeds and event and year counts the generator does not
        take.
    """
    from stochastics.sampling.events import export_events, sample_events
    plan = _years_plan(sampler, uniforms, years, events, master_seed, arrivals)
    draws = _SamplerDraws(uniforms, INDEPENDENT_EVENT_STREAMS, master_seed=master_seed,
                          events=plan.total if plan is not None else events, consumer="sample_events")
    batch = sample_events(sampler, draws.values)
    recipe = draws.finish(_through_product(export_events, sampler, batch, draws.provenance, grid, draws.master_seed))
    return _with_years(recipe, plan)


def generate_sst_annual_maxima(sampler: SstEventSampler, uniforms: ArrayLike | None = None, *,
                               below_threshold: str, grid: GridDeclaration,
                               master_seed: int | None = None, years: int | None = None) -> Recipe:
    """Generate the ``sst-annual-maxima`` recipe of direct annual draws (``annual-maximum`` scope).

    The batch is ``stochastics.sampling.events.sample_annual_maxima``; one row per synthetic year
    (``year_id``), an empty year (pattern -1) a sampled non-exceeding draw (status 2). These rows are never IID
    Poisson events.

    The uniforms come from exactly one source: caller-supplied ``uniforms`` (the explicit override) or the streams
    ``ANNUAL_MAXIMA_STREAMS`` at ``master_seed`` for ``years`` synthetic years (layout ``stochastics-single-pass-v1``). The
    annual CDF column must lie in ``(0, 1)``; its derived values are the stream's ``next_double`` values with exact
    zeros discarded.

    Parameters
    ----------
    sampler : stochastics.sampling.events.SstEventSampler
        A prepared sampler with an analytic GPD event parent.
    uniforms : array_like, optional
        Shape ``(years, 3)``: the annual CDF uniform in ``(0, 1)``, then storm and placement uniforms.
    below_threshold : str
        ``"zero-event"`` or ``"scale"`` (``sample_annual_maxima``).
    grid : GridDeclaration
        The model grid.
    master_seed : int, optional
        The master seed the uniforms descend from (provenance), or of the derived streams.
    years : int, optional
        The number of derived synthetic years (``master_seed`` without uniforms).

    Returns
    -------
    Recipe
        A ``PointEstimate`` recipe of design ``sst-annual-maxima``.

    Raises
    ------
    ValueError
        If the uniforms or the policy are invalid, or the product's checks refuse the batch.
    RecipeValidationError
        Code ``sst-sources`` for a combination of sources, seeds and year counts the generator does not take.
    """
    from stochastics.sampling.events import export_annual_maxima, sample_annual_maxima
    draws = _SamplerDraws(uniforms, ANNUAL_MAXIMA_STREAMS, master_seed=master_seed, events=years,
                          consumer="sample_annual_maxima", positive_first=True)
    batch = sample_annual_maxima(sampler, draws.values, below_threshold=below_threshold)
    return draws.finish(_through_product(export_annual_maxima, sampler, batch, draws.provenance, grid,
                                         draws.master_seed))


def generate_sst_parent_events(sampler: SstParentSampler, uniforms: ArrayLike | None = None, *,
                               weight_scope: str, grid: GridDeclaration,
                               master_seed: int | None = None, proposal_probabilities: Sequence[float] | None = None,
                               below_threshold: str = "zero-event", events: int | None = None,
                               years: int | None = None, arrivals: ArrivalModel | None = None) -> Recipe:
    """Generate the ``sst-parametric`` recipe of a parent-strata batch, keeping its declared weight scope.

    The batch is ``stochastics.sampling.parent_strata.sample_parent_events`` under ``weight_scope``: IID scopes
    carry full likelihoods (``log_weight`` their logarithm), fixed-quota scopes the stratification's quadrature
    contributions with a strata table. The recipe declares exactly the batch's scope, so fixed-quota rows can
    never be read as IID Poisson events (``iid_poisson_log_weights`` refuses them).

    The uniforms come from exactly one source: caller-supplied ``uniforms`` (the explicit override) or the streams
    ``PARENT_EVENT_STREAMS`` at ``master_seed`` for ``events`` rows (layout ``stochastics-single-pass-v1``). Fixed quotas
    ignore column zero, so its stream is not drawn and the column holds zeros.

    Under the ``iid-event`` scope ``years`` in place of ``events`` lays the events over Poisson synthetic years
    exactly as ``generate_sst_iid`` does (stream ``PARENT_YEAR_COUNT_STREAM``).

    Parameters
    ----------
    sampler : stochastics.sampling.parent_strata.SstParentSampler
        The full-stack parent sampler.
    uniforms : array_like, optional
        Shape ``(N, 3)``: parent-bin, magnitude and conditional pattern uniforms in ``[0, 1)``; fixed quotas
        ignore column zero and need equal counts per bin in bin-major order.
    weight_scope : str
        ``iid-event``, ``annual-maximum``, ``fixed-quota-event`` or ``fixed-quota-annual``.
    grid : GridDeclaration
        The model grid.
    master_seed : int, optional
        The master seed the uniforms descend from (provenance), or of the derived streams.
    proposal_probabilities : sequence of float, optional
        IID parent-bin proposal masses (IID scopes only).
    below_threshold : str, default 'zero-event'
        The annual lower-tail policy.
    events : int, optional
        The number of derived rows (a multiple of the bin count under a fixed quota).
    years : int, optional
        The Poisson synthetic years of an ``iid-event`` batch (in place of ``events``).
    arrivals : arrival model, optional
        The count law of the synthetic years (``arrival_year_counts``); Poisson by default, bit for bit.

    Returns
    -------
    Recipe
        A ``PointEstimate`` recipe of design ``sst-parametric`` and scope ``weight_scope``.

    Raises
    ------
    RecipeValidationError
        With code ``sst-weight-scope`` for an unknown scope, ``sst-sources`` for a combination of sources, seeds
        and event and year counts the generator does not take.
    ValueError
        If the uniforms or the policy are invalid, the product's checks refuse the batch, or the Poisson years hold
        no event.
    """
    from stochastics.sampling.parent_strata import export_parent_events, sample_parent_events
    if weight_scope not in ("iid-event", "annual-maximum", "fixed-quota-event", "fixed-quota-annual"):
        _fail(SST_WEIGHT_SCOPE, f"Unknown parent-strata weight scope {weight_scope!r}.")
    fixed = weight_scope.startswith("fixed-quota")
    plan = None
    if weight_scope == "iid-event":
        plan = _years_plan(sampler, uniforms, years, events, master_seed, arrivals)
    elif years is not None:
        _fail(SST_SOURCES, f"Poisson years lay out iid-event batches; the weight scope is {weight_scope!r}.")
    draws = _SamplerDraws(uniforms, PARENT_EVENT_STREAMS, master_seed=master_seed,
                          events=plan.total if plan is not None else events, consumer="sample_parent_events",
                          unused=(0,) if fixed else ())
    batch = sample_parent_events(sampler, draws.values, weight_scope=weight_scope,
                                 proposal_probabilities=proposal_probabilities, below_threshold=below_threshold)
    recipe = draws.finish(_through_product(export_parent_events, sampler, batch, draws.provenance, grid,
                                           draws.master_seed))
    return _with_years(recipe, plan)


def generate_sst_poisson_years(design: ParametricTranspositionDesign, catalog: StormCatalog, kernels: ResponseKernels,
                               *, grid: GridDeclaration, years: int, master_seed: int,
                               below_threshold: str = "empirical", storm_rate: float | None = None,
                               minimum_basin_depth: float = 0.0, slots: RandomSlotTable | None = None,
                               model_configuration_hash: str | None = None, arrivals: Any = None,
                               proposal_probabilities: Sequence[float] | None = None) -> Recipe:
    """Generate the replayable ``iid-event`` recipe of a parametric design's events over Poisson synthetic years.

    Each synthetic year holds a Poisson count of parent events at the parent's operative arrival rate; each draws a
    parent magnitude (for a peaks-over-threshold parent, a GPD mark above the threshold) and a pattern aligned with
    it. Without a magnitude stratification the parent events are the design's ``SstEventSampler`` batch
    (``generate_sst_iid`` with ``years``, streams ``INDEPENDENT_EVENT_STREAMS`` and
    ``INDEPENDENT_YEAR_COUNT_STREAM``); with one, the parent sampler's IID rows (``generate_sst_parent_events``
    under ``iid-event`` with ``years``, streams ``PARENT_EVENT_STREAMS`` and ``PARENT_YEAR_COUNT_STREAM``). Those
    decisions are the generators' bit for bit.

    With ``proposal_probabilities`` the parent bins are drawn from that IID proposal instead of their nominal masses
    (importance sampling of the magnitude, ``SstParentSampler.sample_iid_rows``): each parent event's ``weight`` and
    ``log_weight`` are its full likelihood ratio, the bin's mass over its proposal times the conditional pattern
    ratio, and the configuration records the proposal (``parent_proposal_probabilities``). The year counts keep the
    parent's rate, so the recipe is read as importance-weighted events (``stochastics.recipe.cells``).

    Under the ``empirical`` rule each year also holds the catalog's own events at or below the parent's event
    threshold ``u``: the rest of the storm rate, ``storm_rate - lambda``, shared by the pairs at or below ``u`` in
    proportion to their nominal probabilities ``p`` (each pair of positive depth at ``c p``, ``c = (storm_rate -
    lambda) / sum_{D <= u} p``, which is ``storm_rate`` for the pooled basin parent, so the pairs keep their catalog
    rates), unscaled. Their count in year y is the Poisson inverse CDF, at the total rate, of the
    y-th uniform of ``BELOW_THRESHOLD_COUNT_STREAM``; each event's pair inverts the next uniform of
    ``BELOW_THRESHOLD_PAIR_STREAM`` through the pairs' nominal cumulative table. ``zero-event`` adds none.

    The recipe is of design ``sst-parametric`` and scope ``iid-event``, one row per event, in year order with a
    year's parent events first: the columns of a fixed-quota parametric recipe (``event_index``, ``realization_id``
    0, ``event_in_realization``, ``stratum_id`` the alignment band or parent bin (-1 for a catalog event), ``weight``
    the event likelihood ratio (1 for a catalog event) and ``log_weight`` its logarithm, ``status`` routed (a
    sampled non-exceeding draw, status 2, below ``minimum_basin_depth``, as in ``generate_sst_fixed_quota``), ``month``, ``event_start``, ``year_id``, ``block_id`` -1, ``draw_id``, ``storm_index``, ``placement_index``,
    ``multiplier`` (``compute_scale_factor(D, D)`` for a catalog event), ``raw_weight`` (``design.compute_raw_weight``;
    1 for a catalog event), ``basin_average_depth`` ``design.evaluate_basin_depth``, ``target`` (``D`` for a catalog
    event) and ``pair_index``, and under parent strata ``nonexceedance``, the parent draw's event non-exceedance
    (NaN for a catalog event)), the slot columns, no diagnostic columns; ``counts.synthetic_years`` is ``years``, so
    ``stochastics.postprocess`` reads it with ``PoissonEvents``. Years without an event hold no row. The model-held
    slots are drawn as the event scope's single pass draws them: one table per slot stream (its group, or its name)
    at ``derive_seed(master_seed, stream)``, one value per row in row order, so
    ``stochastics.recipe.initial_conditions.add_initial_conditions(..., per_year=True)`` can then read every event of
    a synthetic year from that year's one record water year.

    Parameters
    ----------
    design : ParametricTranspositionDesign
        The design; an unprepared copy is prepared, so the caller's design is unchanged. A peaks-over-threshold
        parent's reference rate must be the catalog's operative rate (``BasinParentFit.rated_catalog``).
    catalog : stochastics.catalog.StormCatalog
        The bound catalog.
    kernels : stochastics.transposition.kernels.ResponseKernels
        Prepared kernels of that catalog instance.
    grid : GridDeclaration
        The model grid; its critical duration is the parent's.
    years : int
        The synthetic years, positive.
    master_seed : int
        The run's master seed in ``[0, 2**31)``.
    below_threshold : str, default 'empirical'
        ``empirical`` or ``zero-event`` (``BELOW_THRESHOLD_RULES``; ``scale`` belongs to annual strata).
    storm_rate : float, optional
        The catalog's storm rate ``R`` whose part beyond the parent's rate the pairs below ``u`` keep under
        ``empirical``. Default the bound catalog's operative rate; a catalog re-rated to a parent's exceedance rate
        (``BasinParentFit.rated_catalog``) needs the original rate (``BasinParentFit.operative_storm_rate``), and is
        refused without it.
    minimum_basin_depth : float, default 0
        The holder's ``MinimumBasinDepth`` skip threshold, in the catalog's depth unit (0 disables it): an event whose
        ``basin_average_depth`` lies below it is a sampled non-exceeding draw (status 2) that keeps its weight.
    slots : RandomSlotTable, optional
        The holder's event-cadence uniform and seed slots (``RandomSlotTable``; record-read slots are left to
        ``add_initial_conditions``), drawn in the ``stochastics-single-pass-v1`` layout of ``generate_sst_fixed_quota``.
    model_configuration_hash : str, optional
        The data holder's lower-case configuration SHA-256, recorded in the inputs.
    arrivals : arrival model, optional
        The count law of the parent events' synthetic years (``arrival_year_counts``); Poisson by default. The
        catalog events below the threshold are Poisson.
    proposal_probabilities : sequence of float, optional
        An IID proposal over the parent bins, positive and summing to one (default: their nominal masses). Needs
        the design's magnitude stratification (parent strata).

    Returns
    -------
    Recipe
        A ``PointEstimate`` recipe whose inputs record the catalog, grid, depth-table and sampling fingerprints, the
        Numerics assembly and the model hash, and whose configuration records the design, the rule and the year
        counts.

    Raises
    ------
    TypeError
        If ``design`` is not a ``ParametricTranspositionDesign`` or ``slots`` not a ``RandomSlotTable``.
    ValueError
        If a count, seed, rate, rule, minimum depth or hash is out of its domain, the parent's Poisson years hold no
        event, the ``empirical`` rule runs on a catalog re-rated to a peaks-over-threshold parent's rate without
        ``storm_rate``, or a proposal is given without parent strata or is not a positive distribution over the
        bins.
    RecipeValidationError
        Code ``sst-binding`` for a binding that does not fit the grid, ``sst-slots`` for a slot that is not an
        event-cadence uniform or seed or whose stream collides with one of the recipe's, or the contract's own code
        when a value violates the recipe contract.
    """
    if not isinstance(design, ParametricTranspositionDesign):
        raise TypeError(f"design must be a ParametricTranspositionDesign; got {type(design).__name__}.")
    if below_threshold not in ("empirical", "zero-event"):
        raise ValueError(f"below_threshold must be 'empirical' or 'zero-event' for Poisson years; got "
                         f"{below_threshold!r}.")
    recipe_design = _check_binding(design, catalog, kernels, grid)
    years = _int(years, "years", 1)
    master_seed = _int(master_seed, "master_seed", 0)
    minimum = float(minimum_basin_depth)
    if not (math.isfinite(minimum) and minimum >= 0.0):
        raise ValueError(f"minimum_basin_depth must be finite and non-negative; got {minimum_basin_depth!r}.")
    slots = RandomSlotTable.empty() if slots is None else slots
    if not isinstance(slots, RandomSlotTable):
        raise TypeError(f"slots must be a RandomSlotTable; got {type(slots).__name__}.")
    _check_configuration_hash(model_configuration_hash)
    work = design.clone()
    work.prepare(catalog, kernels)
    parent_strata = work.parent_sampler is not None
    if proposal_probabilities is not None and not parent_strata:
        raise ValueError("proposal_probabilities: A parent-bin proposal needs the design's magnitude stratification "
                         "(parent strata).")
    if parent_strata:
        source = generate_sst_parent_events(work.parent_sampler, weight_scope="iid-event", grid=grid,
                                            master_seed=master_seed, years=years, arrivals=arrivals,
                                            proposal_probabilities=proposal_probabilities)
    else:
        source = generate_sst_iid(work.sampler, grid=grid, master_seed=master_seed, years=years, arrivals=arrivals)
    events = source.events()
    table = work.sampler.depth_table
    parts = {"storm_index": np.asarray(events["storm_index"], dtype=np.int32),
             "placement_index": np.asarray(events["placement_index"], dtype=np.int32),
             "multiplier": np.asarray(events["multiplier"], dtype=np.float64),
             "target": np.asarray(events["target"], dtype=np.float64),
             "pair_index": np.asarray(events["pair_index"], dtype=np.int64),
             "year_id": np.asarray(events["year_id"], dtype=np.int32),
             "stratum_id": np.asarray(events["stratum_id"], dtype=np.int32),
             "weight": np.asarray(events["weight"], dtype=np.float64),
             "log_weight": np.asarray(events["log_weight"], dtype=np.float64)}
    if parent_strata:
        parts["nonexceedance"] = np.asarray(events["nonexceedance"], dtype=np.float64)
    paired = work.pattern_pairing == "knn"
    if paired:
        parts["donor_pair_count"] = np.asarray(events["diag__donor_pair_count"], dtype=np.float64)
        parts["donor_storm_count"] = np.asarray(events["diag__donor_storm_count"], dtype=np.float64)
        # A tilted kNN row's conditional ratio depends on its magnitude: the parent rows carry it.
        parts["raw_weight"] = (np.asarray(events["diag__conditional_likelihood_ratio"], dtype=np.float64)
                               if parent_strata else np.ones(parts["storm_index"].size))
    parent_rows = parts["storm_index"].size
    streams = list(source.manifest.streams)
    configuration: dict[str, Any] = {"design": work.to_dict(),
                                     "sampler": "parent-strata" if parent_strata else "aligned-bands",
                                     "below_threshold": below_threshold, "minimum_basin_depth": minimum}
    if proposal_probabilities is not None:
        configuration["parent_proposal_probabilities"] = [float(p) for p in proposal_probabilities]
    source_configuration = source.manifest.configuration
    configuration.update({key: source_configuration[key] for key in ("poisson_years", "arrival_model")
                          if key in source_configuration})
    if below_threshold == "empirical":
        below = _BelowThreshold(table, work.sampler.parent.threshold,
                                _empirical_storm_rate(catalog, storm_rate, work.sampler.parent),
                                work.sampler.parent.arrival_rate)
        counts = (_poisson_counts(below.rate, years, derive_seed(master_seed, BELOW_THRESHOLD_COUNT_STREAM))
                  if below.rate > 0.0 else np.zeros(years, dtype=np.int64))
        total = int(counts.sum())
        uniforms = MersenneTwister(derive_seed(master_seed, BELOW_THRESHOLD_PAIR_STREAM)).next_doubles(total)
        pairs = np.array([below.pair(float(u)) for u in uniforms.tolist()], dtype=np.int64)
        depths = table.pair_peaks(pairs)[0]
        extra = {"storm_index": np.asarray(table.storm_indices, dtype=np.int32)[pairs],
                 "placement_index": np.asarray(table.placement_indices, dtype=np.int32)[pairs],
                 "multiplier": np.array([compute_scale_factor(d, d) for d in depths.tolist()], dtype=np.float64),
                 "target": depths, "pair_index": pairs,
                 "year_id": np.repeat(np.arange(years, dtype=np.int32), counts),
                 "stratum_id": np.full(total, -1, dtype=np.int32), "weight": np.ones(total),
                 "log_weight": np.zeros(total)}
        if parent_strata:
            extra["nonexceedance"] = np.full(total, np.nan)
        if paired:
            extra["donor_pair_count"] = extra["donor_storm_count"] = np.full(total, np.nan)
            extra["raw_weight"] = np.ones(total)
        parts = {name: np.concatenate([values, extra[name]]) for name, values in parts.items()}
        streams += [StreamRecord(BELOW_THRESHOLD_COUNT_STREAM, "stochastics-single-pass-v1",
                                 "Poisson count of catalog events at or below the parent threshold in each synthetic "
                                 "year"),
                    StreamRecord(BELOW_THRESHOLD_PAIR_STREAM, "stochastics-single-pass-v1",
                                 "pair of each catalog event at or below the parent threshold")]
        configuration["below_threshold_events"] = {
            "storm_rate": below.storm_rate, "pair_rate": below.pair_rate, "rate": below.rate,
            "threshold": float(work.sampler.parent.threshold),
            "pairs": int(below.pairs.size), "events": total,
            "counts_sha256": hashlib.sha256(np.ascontiguousarray(counts, dtype="<i8").tobytes()).hexdigest()}
    # Year order, a year's parent events first (a stable sort of the parent rows, then the catalog rows).
    order = np.argsort(parts["year_id"], kind="stable")
    parts = {name: values[order] for name, values in parts.items()}
    catalog_row = order >= parent_rows
    storms, placements, multipliers = parts["storm_index"], parts["placement_index"], parts["multiplier"]
    n = storms.size
    depths = work.evaluate_basin_depths(kernels, parts["pair_index"], multipliers)
    raw = parts["raw_weight"] if paired else np.array(
        [1.0 if catalog_row[i] else work.compute_raw_weight(int(storms[i]), int(placements[i]), float(multipliers[i]))
         for i in range(n)], dtype=np.float64)
    months = _storm_months(catalog)[storms]
    skipped = (depths < minimum) if minimum > 0.0 else np.zeros(n, dtype=bool)
    columns: dict[str, Any] = {
        "event_index": np.arange(n, dtype=np.int64), "realization_id": np.zeros(n, dtype=np.int32),
        "event_in_realization": np.arange(n, dtype=np.int32), "stratum_id": parts["stratum_id"],
        "weight": parts["weight"], "log_weight": parts["log_weight"],
        "status": np.where(skipped, EventStatus.SKIPPED_DRAW, EventStatus.ROUTE).astype(np.int8), "month": months,
        "event_start": anchor_ticks(grid, months), "year_id": parts["year_id"],
        "block_id": np.full(n, -1, dtype=np.int32),
        "draw_id": np.array(draw_ids(catalog.content_fingerprint, storms, placements, multipliers), dtype=object),
        "storm_index": storms, "placement_index": placements, "multiplier": multipliers, "raw_weight": raw,
        "basin_average_depth": depths, "target": parts["target"], "pair_index": parts["pair_index"],
    }
    if parent_strata:
        columns["nonexceedance"] = parts["nonexceedance"]
    if paired:
        columns["diag__donor_pair_count"] = parts["donor_pair_count"]
        columns["diag__donor_storm_count"] = parts["donor_storm_count"]
    slot_columns, slot_streams = _slot_columns(slots, functools.partial(derive_seed, master_seed), n,
                                               {s.name for s in streams})
    columns.update(slot_columns)
    streams += slot_streams
    native = numerics_identity()
    inputs: dict[str, Any] = {"catalog_fingerprint": catalog.content_fingerprint,
                              "grid_fingerprint": grid.fingerprint, "numerics_assembly_sha256": native.sha256,
                              "depth_table_metrics": str(table.metric_fingerprint),
                              "depth_table_binding": str(table.context_fingerprint),
                              "sampling_fingerprint": str(work.sampler.context_fingerprint),
                              **_supplied_depths_input(work, parts["pair_index"])}
    if slots.rows:
        inputs["slot_table_sha256"] = slots.content_sha256
    if model_configuration_hash is not None:
        inputs["model_configuration_hash"] = model_configuration_hash
    manifest = RecipeManifest(
        design=recipe_design, mode="PointEstimate", weight_scope="iid-event", normalization="unnormalized",
        counts=RecipeCounts(1, n, 0, None, years), grid=grid,
        seeds=SeedDeclaration("stochastics-single-pass-v1", master_seed=master_seed), generator=_GENERATOR,
        generator_version=__version__, streams=tuple(streams), numerics_version=native.version,
        configuration=configuration,
        inputs=inputs, annualization={"arrival_rate": float(source.manifest.annualization["arrival_rate"])})
    return Recipe.build(manifest, columns, slots=slots)


POISSON_YEAR_ASSIGN_STREAM = "PoissonYears.Assign"
"""The stream of the uniform that places each event of ``lay_poisson_years`` in its synthetic year."""

ARRIVAL_ACTIVITY_STREAM = "ArrivalYears.Activity"
"""The stream of ``lay_years``' year activities (Gamma draws) or resampled record years (empirical)."""

ARRIVAL_SLOTS_STREAM = "ArrivalYears.Slots"
"""The stream of ``lay_years``' slot layouts (binomial and empirical years)."""

BLOCK_YEARS_STREAM = "BlockYears.Layout"
"""The stream of ``lay_block_years``' choice of each event's synthetic year among those of its storm's water year."""

SEASONAL_WHOLE_YEARS_STREAM = "SeasonalWholeYears.Counts"
"""The stream of ``seasonal_whole_year_layout``'s Poisson count of each storm in its synthetic year."""


def _layout_annualization(manifest: RecipeManifest, rate: float):
    """Keep the annualizing rate of a fixed-quota IID source consistent with its new year layout."""
    if manifest.weight_scope == "fixed-quota-event":
        return {**(manifest.annualization or {}), "lambda_basin": rate}
    return manifest.annualization


def lay_poisson_years(recipe: Recipe, *, arrival_rate: float, master_seed: int | None = None) -> Recipe:
    """Return a single-pass recipe of IID target-law events laid over Poisson synthetic years.

    A Poisson process of rate ``lambda`` over ``Y`` years, conditioned on its total of ``N`` events, places every
    event in a year uniformly and independently (the year counts are multinomial), so the ``N`` rows are laid over
    ``Y = max(1, round(N / lambda))`` years, row ``i`` in year ``min(floor(u_i * Y), Y - 1)`` with ``u_i`` the i-th
    uniform of ``MersenneTwister(derive_seed(master_seed, "PoissonYears.Assign"))``. The effective rate ``N / Y`` is
    recorded beside the requested one (at most about ``lambda^2 / (2 N)`` from it). The post-processor's annual
    measures then
    read one maximum per year (``stochastics.postprocess.AnnualMaximum``), and ``add_initial_conditions(...,
    per_year=True)`` shares one record water year among a year's events.

    Only rows that are independent draws of the target event law compose into Poisson years: an ``iid-event``
    recipe, or a fixed-quota recipe of one stratum with unit raw weights (the classical uniform design, whose rows
    are IID draws of the exposure-weighted storm and uniform placement law). A stratified fixed-quota recipe is
    refused (its rows are stratum contributions, ``iid_poisson_log_weights``).

    Parameters
    ----------
    recipe : Recipe
        A materialized single-pass recipe without synthetic years.
    arrival_rate : float
        The annualizing rate ``lambda`` (the basin rate of the recipe's storms), per year.
    master_seed : int, optional
        The master seed of the assignment stream; defaults to the recipe's own.

    Returns
    -------
    Recipe
        The recipe with ``year_id``, ``counts.synthetic_years``, the stream record and
        ``configuration.poisson_years``. For a fixed-quota source the annualizing rate is updated
        to the requested rate. The joined table reads these actual years as ``nominal-year``.

    Raises
    ------
    TypeError
        If ``recipe`` is not a ``Recipe``.
    RecipeValidationError
        With code ``fixed-quota-as-iid`` for a stratified or weighted fixed-quota recipe, ``sst-weight-scope`` for
        another scope, a recipe of several realizations or one already laid over years.
    ValueError
        If the rate or the seed is out of its domain.
    """
    if not isinstance(recipe, Recipe):
        raise TypeError(f"recipe must be a Recipe; got {type(recipe).__name__}.")
    rate = float(arrival_rate)
    if not math.isfinite(rate) or rate <= 0.0:
        raise ValueError(f"arrival_rate must be finite and positive; got {arrival_rate!r}.")
    m = recipe.manifest
    master_seed, events = _layable(recipe, master_seed)
    count = int(events.rows)
    years = max(1, round(count / rate))
    seed = derive_seed(operator.index(master_seed), POISSON_YEAR_ASSIGN_STREAM)
    u = MersenneTwister(seed).next_doubles(count)
    year_id = np.minimum((u * years).astype(np.int64), years - 1).astype(np.int32)
    record = StreamRecord(POISSON_YEAR_ASSIGN_STREAM, "stochastics-single-pass-v1", "synthetic year of each event "
                          "(multinomial layout of the Poisson years)")
    configuration = {"poisson_years": {
        "layout": "multinomial", "stream": POISSON_YEAR_ASSIGN_STREAM, "stream_seed": seed,
        "master_seed": operator.index(master_seed), "years": years, "events": count, "arrival_rate": rate,
        "effective_rate": count / years,
        "year_id_sha256": hashlib.sha256(np.ascontiguousarray(year_id, dtype="<i4").tobytes()).hexdigest()}}
    manifest = replace(m, counts=replace(m.counts, synthetic_years=years), streams=tuple(m.streams) + (record,),
                       annualization=_layout_annualization(m, rate),
                       configuration={**dict(m.configuration), **configuration}, chunks=(), members={})
    return recipe._with_events(manifest, {**{name: events[name] for name in events.names}, "year_id": year_id})


def _check_layable(recipe: Recipe) -> None:
    """Refuse a recipe whose rows are not one pass of IID draws of the target event law."""
    m = recipe.manifest
    if m.counts.realizations != 1:
        _fail(SST_WEIGHT_SCOPE, "Synthetic years lay out a single pass; the recipe holds several realizations.")
    if m.counts.synthetic_years:
        _fail(SST_WEIGHT_SCOPE, "The recipe is already laid over synthetic years.")
    if m.weight_scope.startswith("fixed-quota"):
        events = recipe.events()
        strata = np.unique(np.asarray(events["stratum_id"]))
        raw = np.asarray(events["raw_weight"], dtype=np.float64) if "raw_weight" in events.names else np.ones(1)
        if strata.size != 1 or bool(np.any(raw != 1.0)):
            _fail(FIXED_QUOTA_AS_IID, "A stratified or weighted fixed-quota recipe holds stratum contributions, not "
                                      "IID draws of the event law; only one stratum with unit raw weights composes "
                                      "into synthetic years.")
    elif m.weight_scope != "iid-event":
        _fail(SST_WEIGHT_SCOPE, f"Synthetic years lay out IID events; the weight scope is {m.weight_scope!r}.")


def _layable(recipe: Recipe, master_seed: int | None) -> tuple[int, Any]:
    """Return the layout's master seed and the events of a recipe the year layouts accept, or refuse."""
    if not isinstance(recipe, Recipe):
        raise TypeError(f"recipe must be a Recipe; got {type(recipe).__name__}.")
    if master_seed is None:
        master_seed = recipe.manifest.seeds.master_seed
    if isinstance(master_seed, bool) or not 0 <= operator.index(master_seed) < 2 ** 31:
        raise ValueError(f"master_seed must be an integer in [0, 2**31); got {master_seed!r}.")
    _check_layable(recipe)
    return operator.index(master_seed), recipe.events()


def _partial_shuffle(slots: int, picks: int, uniforms: np.ndarray) -> np.ndarray:
    """Return a uniform ``picks``-subset of ``range(slots)`` in draw order (a partial Fisher-Yates shuffle)."""
    if picks > slots:
        raise ValueError(f"The layout needs {picks} slots and has {slots}: the years cannot hold the events.")
    chosen = np.empty(picks, dtype=np.int64)
    moved: dict[int, int] = {}
    for i in range(picks):
        j = i + min(int(uniforms[i] * (slots - i)), slots - i - 1)
        chosen[i] = moved.get(j, j)
        moved[j] = moved.get(i, i)
    return chosen


def _search_layout(cumulative: np.ndarray, uniforms: np.ndarray) -> np.ndarray:
    """Return the year of each uniform on a cumulative activity table: the first year whose sum exceeds ``u Σ``."""
    return Multinomial.categorical_indices(cumulative, uniforms * cumulative[-1]).astype(np.int64)


def _sha(values: np.ndarray, dtype: str) -> str:
    """Return the SHA-256 of a little-endian C-order array."""
    return hashlib.sha256(np.ascontiguousarray(values, dtype=dtype).tobytes()).hexdigest()


def lay_years(recipe: Recipe, *, arrivals: ArrivalModel, master_seed: int | None = None,
              water_years: ArrayLike | None = None, class_depths: ArrayLike | str | None = None) -> Recipe:
    """Return a single-pass recipe of IID target-law events laid over synthetic years of an arrival model.

    The first four families condition on the total N with Y = max(1, round(N / lambda)) synthetic years.
    The water-year-coupled family conditions on additional inputs as described below.

    - **Poisson**: ``lay_poisson_years`` bit for bit (multinomial, stream ``PoissonYears.Assign``), writing nothing new.
    - **Negative binomial**: iid NB years given their total are Dirichlet-multinomial: ``eps_y ~ Gamma(k, 1)``
      (``gammaincinv(k, u)``, stream ``ArrivalYears.Activity``, one uniform per year), then each event in the year
      whose cumulative activity first exceeds ``u_i sum eps`` (the ``PoissonYears.Assign`` uniforms).
    - **Binomial**: iid ``Binomial(n, .)`` years given their total are multivariate hypergeometric: a uniform
      ``N``-subset of the ``Y n`` year slots (a partial shuffle on ``ArrivalYears.Slots``), event ``i`` in year
      ``slot // n``; needs ``N <= Y n``.
    - **Empirical**: each year resamples a record year (``ArrivalYears.Activity``), whose ``n_t`` events are its
      slots, and the block of picks is accepted with probability ``Binomial(N; sum n_t, a)`` over its maximum (the
      picks' law given the total, by rejection on the same stream); a uniform ``N``-subset of the slots
      (``ArrivalYears.Slots``) then thins them.
    - **Water-year-coupled**: each year's record water year first (``synthetic_water_years``, the ``EventDate.Year``
      draw that ``add_initial_conditions(per_year=True)`` repeats bit for bit), then the class activities
      ``eps_yc`` (``ArrivalYears.Activity``, year-major), then each coupled class's events laid out in proportion to
      ``eps_yc`` (the ``PoissonYears.Assign`` uniforms); the uncoupled class takes the multinomial rule.

    Coupled allocation is exact given the drawn record years, activities and class totals. Record years
    keep their original probabilities so initial conditions can share those draws. Conditioning the joint
    model on the total alone would also reweight the latent draws by the likelihood of observing that total.
    Finite-record differences depend on the activity distribution and the class counts.

    Parameters
    ----------
    recipe : Recipe
        A materialized single-pass recipe without synthetic years.
    arrivals : arrival model
        The count law (``stochastics.transposition.arrivals``); its mean is the rate of the recipe's events.
    master_seed : int, optional
        The master seed of the layout streams; defaults to the recipe's own.
    water_years : array_like, optional
        The coupled family: the initial-condition record's complete water years (``record_water_years``), which must
        be the model's water years; they are drawn from in ascending order, whatever order is given.
    class_depths : array_like or str, optional
        The coupled family: each event's depth at the reference scale (an array in event order, or the name of an
        event column).

    Returns
    -------
    Recipe
        The recipe with ``year_id``, ``counts.synthetic_years``, the stream records and
        ``configuration.arrival_model`` (``configuration.poisson_years`` for Poisson).

    Raises
    ------
    RecipeValidationError
        As ``lay_poisson_years``.
    TypeError
        If ``arrivals`` is not an arrival model.
    ValueError
        If the rate, seed or the coupled inputs are invalid, or the slots cannot hold the events.
    """
    from scipy import special

    from stochastics.recipe.initial_conditions import synthetic_water_years

    if getattr(arrivals, "is_poisson", False):
        return lay_poisson_years(recipe, arrival_rate=arrivals.mean, master_seed=master_seed)
    family = getattr(arrivals, "family", None)
    if family not in ("negative-binomial", "binomial", "empirical", "water-year-coupled"):
        raise TypeError(f"arrivals must be an arrival model of stochastics.transposition.arrivals; got {arrivals!r}.")
    seed, events = _layable(recipe, master_seed)
    m = recipe.manifest
    count = int(events.rows)
    rate = float(arrivals.mean)
    years = max(1, round(count / rate))
    assign_seed = derive_seed(seed, POISSON_YEAR_ASSIGN_STREAM)
    activity_seed = derive_seed(seed, ARRIVAL_ACTIVITY_STREAM)
    slots_seed = derive_seed(seed, ARRIVAL_SLOTS_STREAM)
    extra: dict[str, Any] = {}
    if family == "negative-binomial":
        eps = np.asarray(inverse_lower_incomplete_gamma(arrivals.shape, MersenneTwister(activity_seed).next_doubles(years)))
        year_id = _search_layout(np.cumsum(eps), MersenneTwister(assign_seed).next_doubles(count))
        records = [(ARRIVAL_ACTIVITY_STREAM, "Gamma(k, 1) activity of each synthetic year (Dirichlet-multinomial "
                                             "layout)"),
                   (POISSON_YEAR_ASSIGN_STREAM, "synthetic year of each event, by cumulative activity")]
        layout = "dirichlet-multinomial"
    elif family == "binomial":
        trials = int(arrivals.trials)
        chosen = _partial_shuffle(years * trials, count, MersenneTwister(slots_seed).next_doubles(count))
        year_id = chosen // trials
        records = [(ARRIVAL_SLOTS_STREAM, "year slot of each event (hypergeometric layout of the binomial years)")]
        layout = "hypergeometric"
    elif family == "empirical":
        # Given the total N, the record-year picks t are tilted by P(N | t) = Binomial(N; sum n_t, a): rejection
        # sampling of whole pick blocks, accepted with Binomial(N; S, a) / max_S Binomial(N; S, a).
        record_counts = arrivals.record_counts
        a = arrivals.keep_probability
        top = int(record_counts.max()) * years
        if top < count:
            raise ValueError(f"The layout needs {count} slots and has at most {top}: the years cannot hold the events.")
        support = np.arange(count, top + 1)
        log_mass = log_gamma(support + 1.0) - log_gamma(count + 1.0) - log_gamma(support - count + 1.0) \
            + count * math.log(a) + (special.xlog1py(support - count, -a) if a < 1.0 else np.where(support == count,
                                                                                                    0.0, -np.inf))
        ceiling = float(np.max(log_mass))
        stream = MersenneTwister(activity_seed)
        attempts = 0
        while True:
            attempts += 1
            if attempts > 1_000_000:
                raise ValueError("The empirical layout found no record-year picks that hold the events.")
            picks = np.minimum((stream.next_doubles(years) * record_counts.size).astype(np.int64),
                               record_counts.size - 1)
            slots = int(record_counts[picks].sum())
            accept = stream.next_double()
            if slots >= count and accept < math.exp(float(log_mass[slots - count]) - ceiling):
                break
        extra["record_year_attempts"] = attempts
        starts = np.concatenate(([0], np.cumsum(record_counts[picks])))
        chosen = _partial_shuffle(int(starts[-1]), count, MersenneTwister(slots_seed).next_doubles(count))
        year_id = np.searchsorted(starts, chosen, side="right") - 1
        records = [(ARRIVAL_ACTIVITY_STREAM, "record year resampled by each synthetic year (empirical counts)"),
                   (ARRIVAL_SLOTS_STREAM, "record-year slot of each event (thinning of the resampled counts)")]
        layout = "empirical-slots"
        extra["record_year_picks_sha256"] = _sha(picks, "<i8")
    else:
        if water_years is None or class_depths is None:
            raise ValueError("The water-year-coupled layout needs the record water years and each event's "
                             "reference-scale depth (class_depths).")
        # Ascending, as the per-year initial conditions draw them: the order given never changes the years laid.
        record_years = np.sort(np.asarray(water_years, dtype=np.int64))
        if not np.array_equal(np.sort(record_years), np.sort(arrivals.water_years)):
            raise ValueError("The initial-condition record's water years must be the arrival model's water years: the "
                             "coupling key is the record water year each synthetic year reads.")
        depths = np.asarray(events[class_depths] if isinstance(class_depths, str) else class_depths, dtype=np.float64)
        if depths.shape != (count,) or not bool(np.all(np.isfinite(depths))):
            raise ValueError(f"class_depths must give one finite depth per event ({count}).")
        drawn = synthetic_water_years(record_years, years, seed)
        row_of = {int(y): i for i, y in enumerate(arrivals.water_years.tolist())}
        rows = np.array([row_of[int(y)] for y in drawn.tolist()], dtype=np.int64)
        k = arrivals.class_count
        uniforms = (MersenneTwister(activity_seed).next_doubles(years * k) if arrivals.activity == "gamma"
                    else np.zeros(years * k))
        eps = arrivals.draw_activities(rows, uniforms)
        classes = np.searchsorted(arrivals.boundaries, depths, side="right")  # 0 is the uncoupled class
        u = MersenneTwister(assign_seed).next_doubles(count)
        year_id = np.minimum((u * years).astype(np.int64), years - 1)
        for c in range(1, k + 1):
            members = np.flatnonzero(classes == c)
            if members.size:
                year_id[members] = _search_layout(np.cumsum(eps[:, c - 1]), u[members])
        records = [(POISSON_YEAR_ASSIGN_STREAM, "synthetic year of each event, by its class's cumulative activity")]
        if arrivals.activity == "gamma":
            records.insert(0, (ARRIVAL_ACTIVITY_STREAM, "class activities of each synthetic year given its record "
                                                        "water year"))
        layout = "water-year-coupled"
        extra["conditioning"] = "drawn-water-years-activities-and-class-totals"
        extra["water_year_draw"] = {"stream": "EventDate.Year", "master_seed": seed,
                                    "water_years_sha256": _sha(record_years, "<i8"),
                                    "synthetic_water_years_sha256": _sha(drawn, "<i8")}
        extra["class_event_counts"] = [int(np.count_nonzero(classes == c)) for c in range(k + 1)]
    year_id = np.asarray(year_id, dtype=np.int32)
    stream_records = tuple(StreamRecord(name, "stochastics-single-pass-v1", text) for name, text in records)
    configuration = {"arrival_model": {
        **arrivals.provenance(), "layout": layout, "streams": [name for name, _ in records],
        "stream_seeds": {name: derive_seed(seed, name) for name, _ in records}, "master_seed": seed,
        "years": years, "events": count, "arrival_rate": rate, "effective_rate": count / years,
        "year_id_sha256": _sha(year_id, "<i4"), **extra}}
    manifest = replace(m, counts=replace(m.counts, synthetic_years=years), streams=tuple(m.streams) + stream_records,
                       annualization=_layout_annualization(m, rate),
                       configuration={**dict(m.configuration), **configuration}, chunks=(), members={})
    return recipe._with_events(manifest, {**{name: events[name] for name in events.names}, "year_id": year_id})


def lay_block_years(recipe: Recipe, *, storm_water_years: ArrayLike, water_years: ArrayLike, rate: float,
                    master_seed: int | None = None) -> Recipe:
    """Return a single-pass recipe of IID target-law events laid over synthetic years that keep their record water year whole.

    Synthetic year ``y`` of ``Y = max(1, round(N / rate))`` takes the record water year ``W_y`` that
    ``add_initial_conditions(per_year=True)`` draws for it (``synthetic_water_years``, stream ``EventDate.Year``). An
    event goes to a uniformly chosen year among those whose ``W_y`` is its storm's own water year, so a year's storms and
    states come from one record year: water year by water year in ascending order, ``rng.choice(slots, n)`` of the PCG64
    stream ``stochastics.random.generator(master_seed, "BlockYears.Layout")``. The event law, the rate and
    the year count are those of ``lay_poisson_years``; only which events share a year changes. An event whose storm's
    water year no synthetic year drew takes a uniformly chosen year (``rng.integers(0, Y, n)``), counted in
    ``configuration.block_years.unplaced_events``.

    Parameters
    ----------
    recipe : Recipe
        A materialized single-pass recipe without synthetic years, with a ``storm_index`` column.
    storm_water_years : array_like
        The water year of every catalog storm (``water_years_of`` its date), indexed by ``storm_index``.
    water_years : array_like
        The initial-condition record's complete water years (``record_water_years``), ascending.
    rate : float
        The annualizing rate (the basin rate of the recipe's storms), per year.
    master_seed : int, optional
        The master seed of both streams; defaults to the recipe's own.

    Returns
    -------
    Recipe
        The recipe with ``year_id``, ``counts.synthetic_years``, the ``BlockYears.Layout`` stream record and
        ``configuration.block_years``.

    Raises
    ------
    TypeError
        If ``recipe`` is not a ``Recipe``.
    RecipeValidationError
        As ``lay_poisson_years``.
    ValueError
        If the rate or the seed is out of its domain, the recipe has no ``storm_index``, or a storm index has no water year.
    """
    from stochastics.recipe.initial_conditions import synthetic_water_years

    value = float(rate)
    if not math.isfinite(value) or value <= 0.0:
        raise ValueError(f"rate must be finite and positive; got {rate!r}.")
    seed, events = _layable(recipe, master_seed)
    if "storm_index" not in events.names:
        raise ValueError("The block layout reads each event's storm_index; the recipe has none.")
    storm_index = np.asarray(events["storm_index"], dtype=np.int64)
    storm_years = np.asarray(storm_water_years, dtype=np.int64).ravel()
    if storm_index.size and (storm_index.min() < 0 or storm_index.max() >= storm_years.size):
        raise ValueError(f"storm_water_years holds {storm_years.size} storms; the recipe's storm_index reaches "
                         f"{int(storm_index.max())}.")
    years = max(1, round(storm_index.size / value))
    chosen = synthetic_water_years(np.sort(np.asarray(water_years, dtype=np.int64).ravel()), years, seed)
    event_years = storm_years[storm_index]
    rng = generator(seed, BLOCK_YEARS_STREAM)
    year_id = np.zeros(storm_index.size, dtype=np.int32)
    unplaced = 0
    for w in np.unique(event_years).tolist():
        rows = np.flatnonzero(event_years == w)
        slots = np.flatnonzero(chosen == w)
        if slots.size == 0:
            unplaced += rows.size
            year_id[rows] = rng.integers(0, years, rows.size)
        else:
            year_id[rows] = rng.choice(slots, rows.size)
    m = recipe.manifest
    configuration = {"block_years": {"layout": "whole water-year blocks", "stream": BLOCK_YEARS_STREAM,
                                     "generator": "PCG64", "master_seed": seed, "rate": value, "years": years,
                                     "unplaced_events": unplaced, "year_id_sha256": _sha(year_id, "<i4")}}
    record = StreamRecord(BLOCK_YEARS_STREAM, "stochastics-single-pass-v1", "the synthetic year of each event among its water year's")
    manifest = replace(m, counts=replace(m.counts, synthetic_years=years), streams=tuple(m.streams) + (record,),
                       configuration={**dict(m.configuration), **configuration}, chunks=(), members={})
    return recipe._with_events(manifest, {**{name: events[name] for name in events.names}, "year_id": year_id})


def whole_year_layout(storm_years: ArrayLike, water_years: ArrayLike,
                      events: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return the storm and year of every event, and each year's water year, for balanced cycles of whole water years.

    Synthetic year ``y`` takes the record water year ``water_years[y % len(water_years)]`` and holds every catalog storm
    of that water year exactly once, so there is no count draw, no draw of a storm and no rate: a year has its record
    count and storms carry equal mass. Each water year comes round the same number of times. A storm outside
    ``water_years`` has no state record and is left out. The recipe is generated with its events' storms in this order
    and laid out by ``lay_whole_years``.

    Parameters
    ----------
    storm_years : array_like
        The water year of each catalog storm.
    water_years : array_like
        The record's complete water years, in cycle order.
    events : int
        The events; a whole number of cycles through ``water_years``.

    Returns
    -------
    tuple of numpy.ndarray
        Each event's catalog storm, each event's synthetic year, and each synthetic year's water year.

    Raises
    ------
    ValueError
        If ``events`` is not a positive whole number of cycles.

    Examples
    --------
    >>> storms, years, water = whole_year_layout(np.array([2001, 2002, 2002]), np.array([2001, 2002]), 6)
    >>> storms.tolist(), years.tolist(), water.tolist()
    ([0, 1, 2, 0, 1, 2], [0, 1, 1, 2, 3, 3], [2001, 2002, 2001, 2002])
    """
    storm_years = np.asarray(storm_years, dtype=np.int64).ravel()
    water_years = np.asarray(water_years, dtype=np.int64).ravel()
    members = [np.flatnonzero(storm_years == w) for w in water_years.tolist()]
    counts = np.array([m.size for m in members])
    cycles, rest = divmod(int(events), int(counts.sum()))
    if rest or not cycles:
        raise ValueError(f"The record's water years hold {counts.sum()} storms, so {events} events is not a whole number of cycles.")
    year_id = np.repeat(np.arange(cycles * water_years.size), np.tile(counts, cycles))
    return np.concatenate(members * cycles), year_id, np.tile(water_years, cycles)


def seasonal_whole_year_layout(storm_years: ArrayLike, water_years: ArrayLike, storm_rates: ArrayLike, *, cycles: int,
                               master_seed: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return the storm and year of every event, and each year's water year, for whole water years under a storm law.

    Synthetic years cycle through ``water_years`` as in ``whole_year_layout``, and each year's events are all storms of
    its record water year. Storm ``j`` enters its year a Poisson(``Y * storm_rates[j]``) number of times, with
    ``Y = len(water_years)``. A storm appears in one year of each cycle of ``Y``, so its expected count a synthetic year is
    ``storm_rates[j]``, its rate under the target storm law (the law's arrival rate times the storm's selection
    probability, for example the seasonal law's). The year keeps its record water year's set of storms. The storm law
    sets how often each one appears: a storm the law marks down may be absent from its year, and one it marks up may
    appear twice. Storms outside ``water_years`` have no state record and never enter.

    The counts are drawn on the PCG64 stream ``generator(master_seed, "SeasonalWholeYears.Counts")``: one
    ``poisson`` call per synthetic year, in year order, over the year's storms in ascending catalog index. Generate the
    recipe with the returned storms in order and lay it out with ``lay_whole_years``.

    Parameters
    ----------
    storm_years : array_like
        The water year of each catalog storm.
    water_years : array_like
        The record's complete water years, in cycle order.
    storm_rates : array_like
        Each catalog storm's expected appearances a year under the target storm law; finite and nonnegative.
    cycles : int
        Passes through ``water_years``; positive.
    master_seed : int
        The master seed of the count stream, in ``[0, 2**31)``.

    Returns
    -------
    tuple of numpy.ndarray
        Each event's catalog storm, each event's synthetic year (ascending), and each synthetic year's water year.

    Raises
    ------
    ValueError
        If ``storm_rates`` is not one finite nonnegative rate per storm, ``cycles`` is not positive, the seed is out of
        its domain, or the layout draws no events.

    Examples
    --------
    >>> storms, years, water = seasonal_whole_year_layout(np.array([2001, 2002]), np.array([2001, 2002]),
    ...                                                   np.array([0.5, 0.5]), cycles=1, master_seed=1)
    >>> water.tolist()
    [2001, 2002]
    """
    storm_years = np.asarray(storm_years, dtype=np.int64).ravel()
    water_years = np.asarray(water_years, dtype=np.int64).ravel()
    rates = np.asarray(storm_rates, dtype=np.float64).ravel()
    if rates.size != storm_years.size or not np.all(np.isfinite(rates)) or np.any(rates < 0.0):
        raise ValueError(f"storm_rates must hold one finite nonnegative rate per storm ({storm_years.size}).")
    if isinstance(cycles, bool) or operator.index(cycles) < 1:
        raise ValueError(f"cycles must be a positive integer; got {cycles!r}.")
    if isinstance(master_seed, bool) or not 0 <= operator.index(master_seed) < 2 ** 31:
        raise ValueError(f"master_seed must be an integer in [0, 2**31); got {master_seed!r}.")
    members = [np.flatnonzero(storm_years == w) for w in water_years.tolist()]
    means = [water_years.size * rates[m] for m in members]
    rng = generator(operator.index(master_seed), SEASONAL_WHOLE_YEARS_STREAM)
    storms: list[np.ndarray] = []
    counts = np.zeros(operator.index(cycles) * water_years.size, dtype=np.int64)
    for y in range(counts.size):
        k = y % water_years.size
        drawn = rng.poisson(means[k])
        storms.append(np.repeat(members[k], drawn))
        counts[y] = int(drawn.sum())
    if not counts.sum():
        raise ValueError("The layout drew no events: the storms of the record's water years have no rate.")
    year_id = np.repeat(np.arange(counts.size, dtype=np.int64), counts)
    return np.concatenate(storms).astype(np.int64), year_id, np.tile(water_years, operator.index(cycles))


def lay_whole_years(recipe: Recipe, year_id: Any, year_water_years: Any, *, storms: Any, left_out: int,
                    layout: str = "balanced cycles of whole record water years") -> Recipe:
    """Return a recipe generated in ``whole_year_layout`` order laid over its synthetic years.

    Nothing is drawn: ``storms``, ``year_id`` and ``year_water_years`` are ``whole_year_layout``'s, and the recipe's events
    must be in its storm order (each event's ``storm_index`` the layout's storm), which is checked.

    Parameters
    ----------
    recipe : Recipe
        The recipe, one event per ``whole_year_layout`` row.
    year_id : array_like
        Each event's synthetic year.
    year_water_years : array_like
        Each synthetic year's record water year.
    storms : array_like
        Each event's catalog storm in the layout's order.
    left_out : int
        The catalog storms outside the record's water years, recorded.
    layout : str, optional
        The layout recorded in ``configuration.whole_years.layout``; ``seasonal_whole_year_layout`` years name their own.

    Returns
    -------
    Recipe
        The recipe with ``year_id``, ``counts.synthetic_years`` and ``configuration.whole_years``.

    Raises
    ------
    TypeError
        If ``recipe`` is not a ``Recipe``.
    RecipeValidationError
        As ``lay_poisson_years``: a recipe already laid over years, of several realizations, or of stratum contributions.
    ValueError
        If ``year_id`` does not hold one year per event, inside the years, the events are not in the layout's storm order,
        or ``layout`` is empty.
    """
    if not isinstance(recipe, Recipe):
        raise TypeError(f"recipe must be a Recipe; got {type(recipe).__name__}.")
    if not isinstance(layout, str) or not layout.strip():
        raise ValueError("layout must name the layout.")
    _check_layable(recipe)
    m = recipe.manifest
    events = recipe.events()
    order = np.asarray(storms, dtype=np.int64).ravel()
    if "storm_index" not in events.names or order.size != events.rows \
            or not np.array_equal(np.asarray(events["storm_index"], dtype=np.int64), order):
        raise ValueError("The recipe's events are not in the whole_year_layout storm order: generate them with the layout's "
                         "storms, one event per storm in order.")
    ids = np.asarray(year_id, dtype=np.int64).ravel()
    water = np.asarray(year_water_years, dtype=np.int64).ravel()
    years = int(water.size)
    if ids.size != events.rows or (ids.size and (ids.min() < 0 or ids.max() >= years)):
        raise ValueError(f"year_id must give one synthetic year in [0, {years}) per event ({events.rows}).")
    configuration = {"whole_years": {"layout": layout, "years": years,
                                     "water_years": [int(w) for w in water], "left_out_storms": int(left_out)}}
    manifest = replace(m, counts=replace(m.counts, synthetic_years=years),
                       configuration={**dict(m.configuration), **configuration}, chunks=(), members={})
    return recipe._with_events(manifest, {**{name: events[name] for name in events.names}, "year_id": ids.astype(np.int32)})


def iid_poisson_log_weights(recipe: Recipe) -> np.ndarray:
    """Return the event log likelihood ratios of an IID recipe, for consumer-owned Poisson year counts.

    The input of ``stochastics.sampling.annual.accumulate_years``: only an ``iid-event`` recipe's rows are
    independent events whose likelihoods compose into Poisson years at the manifest's arrival rate.

    Parameters
    ----------
    recipe : Recipe
        A materialized single-pass recipe.

    Returns
    -------
    numpy.ndarray
        The ``log_weight`` column, in event order (a copy).

    Raises
    ------
    RecipeValidationError
        With code ``fixed-quota-as-iid`` for a fixed-quota scope, ``annual-as-iid`` for an annual scope, and
        ``sst-weight-scope`` for any other scope or a recipe without an arrival rate.
    """
    if not isinstance(recipe, Recipe):
        raise TypeError(f"recipe must be a Recipe; got {type(recipe).__name__}.")
    scope = recipe.manifest.weight_scope
    if scope.startswith("fixed-quota"):
        _fail(FIXED_QUOTA_AS_IID, f"Recipe rows of scope {scope!r} are stratum contributions; they are never IID "
                                  "Poisson event likelihoods.")
    if scope == "annual-maximum":
        _fail(ANNUAL_AS_IID, "Annual-maximum rows carry one draw per synthetic year; they are never IID Poisson "
                             "event likelihoods.")
    annualization = recipe.manifest.annualization or {}
    if scope != "iid-event" or "arrival_rate" not in annualization:
        _fail(SST_WEIGHT_SCOPE, f"Poisson year counts need an iid-event recipe with an arrival rate; got scope "
                                f"{scope!r}.")
    return np.array(recipe.events()["log_weight"], dtype=np.float64)


# -- capture comparison ------------------------------------------------------------------------------------------

def _same(left: np.ndarray, right: np.ndarray) -> bool:
    """Return whether two columns are equal: floats by their bits (every NaN alike), others exactly."""
    a, b = np.asarray(left), np.asarray(right)
    if a.shape != b.shape:
        return False
    if a.dtype.kind == "f" or b.dtype.kind == "f":
        x, y = np.array(a, dtype=np.float64), np.array(b, dtype=np.float64)
        x[np.isnan(x)] = np.nan
        y[np.isnan(y)] = np.nan
        return bool(np.array_equal(x.view(np.uint64), y.view(np.uint64)))
    return bool(np.array_equal(a, b))


def capture_differences(generated: Recipe, captured: Recipe) -> tuple[str, ...]:
    """Return what differs between a generated recipe and one rebuilt from a run's event log.

    The comparison covers what both forms carry: the manifest's design, mode, weight scope, counts, stream
    layout, master seed, catalog and grid fingerprints and ``lambda_basin``; every ``CAPTURE_COLUMNS`` event
    column (floats by their bits); the parametric ``target`` whenever either recipe carries it, and
    ``CAPTURE_DETAIL_COLUMNS`` when both do; every model-held slot column (``u__``/``seed__``) either recipe
    carries; the realization table's ``CAPTURE_REALIZATION_COLUMNS`` and every knowledge slot column
    (``pct__``/``row__``) either recipe carries; the chains; and the strata table's
    realizations, strata and event counts. A recipe captured from an event log has the logged weights' sums as its
    stratum masses, not the design's masses, so masses are not compared.

    Parameters
    ----------
    generated : Recipe
        A recipe from ``generate_sst_fixed_quota``.
    captured : Recipe
        A recipe from ``stochastics.recipe.views.recipe_from_sst_event_log`` of the same configuration's run.

    Returns
    -------
    tuple of str
        The names that differ (``manifest.<field>``, ``events.<column>``, ``realizations.<column>``,
        ``chains.<column>``, ``strata.<column>``); empty when the decisions are identical.
    """
    differences: list[str] = []
    a, b = generated.manifest, captured.manifest
    fields = {"design": (a.design, b.design), "mode": (a.mode, b.mode), "weight_scope": (a.weight_scope, b.weight_scope),
              "counts": (a.counts.to_document(), b.counts.to_document()),
              "stream_layout": (a.seeds.stream_layout, b.seeds.stream_layout),
              "master_seed": (a.seeds.master_seed, b.seeds.master_seed),
              "catalog_fingerprint": (a.inputs.get("catalog_fingerprint"), b.inputs.get("catalog_fingerprint")),
              "grid_fingerprint": (a.grid.fingerprint, b.grid.fingerprint),
              "lambda_basin": ((a.annualization or {}).get("lambda_basin"),
                               (b.annualization or {}).get("lambda_basin"))}
    differences.extend(f"manifest.{name}" for name, (x, y) in fields.items() if x != y)
    left, right = generated.events(), captured.events()
    slot_columns = tuple(sorted({c for c in (*left.columns, *right.columns) if c.startswith(("u__", "seed__"))}))
    for column in (*CAPTURE_COLUMNS, *CAPTURE_DESIGN_COLUMNS, *slot_columns):
        present = (column in left.columns, column in right.columns)
        if column not in CAPTURE_COLUMNS and present == (False, False):
            continue
        if not all(present) or not _same(left[column], right[column]):
            differences.append(f"events.{column}")
    for column in CAPTURE_DETAIL_COLUMNS:
        if column in left.columns and column in right.columns and not _same(left[column], right[column]):
            differences.append(f"events.{column}")
    for column in CAPTURE_REALIZATION_COLUMNS:
        if not _same(generated.realizations[column], captured.realizations[column]):
            differences.append(f"realizations.{column}")
    mine_names, their_names = set(generated.realizations.names), set(captured.realizations.names)
    for column in sorted(c for c in mine_names | their_names if c.startswith(("pct__", "row__"))):
        if (column not in mine_names or column not in their_names
                or not _same(generated.realizations[column], captured.realizations[column])):
            differences.append(f"realizations.{column}")
    for column in generated.chains.names:
        mine, theirs = generated.chains[column], captured.chains[column]
        if mine.dtype == object:  # the list column: one source-index array per chain
            same = len(mine) == len(theirs) and all(np.array_equal(x, y) for x, y in zip(mine, theirs, strict=True))
        else:
            same = _same(mine, theirs)
        if not same:
            differences.append(f"chains.{column}")
    for column in ("realization_id", "stratum_id", "events"):
        if not _same(generated.strata[column], captured.strata[column]):
            differences.append(f"strata.{column}")
    return tuple(differences)
