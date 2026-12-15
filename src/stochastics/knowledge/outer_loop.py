"""The knowledge-uncertainty outer loop: per-draw values laid out as recipe columns.

``draw_knowledge`` draws every knowledge-uncertainty value of a run once, for ``count`` draws (the realizations of
a ``FullUncertainty`` run, or the knowledge groups or events of a ``Predictive`` run), in the package's seeding:

- the epistemic percentiles of every percentile consumer (``stochastics.knowledge.epistemic``), the columns in
  ordinal order of the **consumer names**; a consumer that is a model slot writes its column as
  ``pct__<slot>`` (the starting-pool slot ``StartingPool:{token}.Percentile`` sorts at its consumer
  ``StartingPool:{token}``);
- row slots (``row__<slot>``): the weighted ensemble-row walk (``Parameters`` at ``Parameters.Uncertainty``) or
  the curve-ensemble pool pick (slot ``StartingPool:{token}.Row`` at ``StartingPool:{token}.Uncertainty``);
- ``curve_row`` (stream ``FrequencyCurve.Uncertainty``), ``areal_factor`` (an ``ArealReductionSource`` at its
  ``ArealReduction`` percentiles, read at the critical duration), ``seasonality`` (stream
  ``Seasonality.Uncertainty``);
- the storm-transposition catalog bootstrap (``Catalog.Uncertainty``: multiplicities, ``rate_scale``,
  ``lambda_basin = lambda * scale``) or rate source (``PoissonRate.Uncertainty``: ``lambda_basin = p * rate``),
  at most one of the two.

The draws then lay out as the ``realizations.parquet`` rows of a ``FullUncertainty`` recipe
(``realization_table``), the catalog multisets as ``chains.parquet`` rows (``chain_table``), or event-cadence
columns of a ``Predictive`` recipe with the ``ku_group`` column (``predictive_columns``). Two ``Predictive``
groupings exist: ``per_event_groups`` (Predictive, one draw per event) and ``balanced_groups``
(``G`` draws, each owning an equal quota of every stratum's events). The balanced form is a Stochastics
extension with package-only to compare with; its mixture of conditional curves equals the ``FullUncertainty`` mean of the
same draws, because every draw owns the same share of every stratum's events.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from stochastics.catalog.bootstrap import PoissonRateSource, StormCatalogSource
from stochastics.catalog.catalog import StormCatalog
from stochastics.knowledge.epistemic import EpistemicPercentiles, assign_epistemic_percentiles
from stochastics.knowledge.sources import (
    KnowledgeError,
    SeasonalitySource,
    check_pool_source_use,
    ensemble_rows,
    pool_variant_rows,
)
from stochastics.random import derive_seed

__all__ = [
    "KnowledgeConfig",
    "KnowledgeDraws",
    "PercentileConsumer",
    "RowSlot",
    "balanced_groups",
    "basin_arrival_rate",
    "chain_table",
    "draw_knowledge",
    "per_event_groups",
    "predictive_columns",
    "realization_table",
]


@dataclass(frozen=True)
class PercentileConsumer:
    """One column of the epistemic design.

    Parameters
    ----------
    consumer : str
        The consumer name, the ordinal sort key (``StartingPool:{token}``, ``ReservoirSrf:{token}``,
        ``JunctionRating:{token}``, ``JunctionLoss:{token}``, ``FrequencyCurve``, ``ArealReduction``).
    slot : str or None, optional
        The model slot the column feeds as ``pct__<slot>``; None when Stochastics consumes the percentiles itself
        (the frequency curve, the areal reduction).
    """

    consumer: str
    slot: str | None = None


@dataclass(frozen=True)
class RowSlot:
    """A model-held ensemble-row slot.

    Parameters
    ----------
    slot : str
        The slot name (``Parameters``, or ``StartingPool:{token}.Row`` for a curve-ensemble pool). A slot never
        takes the name of a stream (``stochastics.streams``).
    stream : str
        The stream whose seed drives the rows (``Parameters.Uncertainty``, or ``StartingPool:{token}.Uncertainty``
        for a curve-ensemble pool).
    row_count : int
        The ensemble size.
    weights : tuple of float, optional
        Row weights for the weighted walk (zeros or empty: uniform).
    method : {"weighted", "pool"}, default "weighted"
        ``weighted`` is ``MapEnsembleRows``; ``pool`` is the ``PoolCurveSource`` pick ``Next(row_count)``.
    """

    slot: str
    stream: str
    row_count: int
    weights: tuple[float, ...] = ()
    method: str = "weighted"


@dataclass(frozen=True)
class KnowledgeConfig:
    """The knowledge-uncertainty sources of a run.

    Parameters
    ----------
    scheme : str, default "LatinHypercube"
        The epistemic scheme.
    percentile_consumers : tuple of PercentileConsumer, optional
        Every percentile consumer. An ``ArealReduction`` consumer is required with ``areal_reduction``.
    row_slots : tuple of RowSlot, optional
        The model-held row slots.
    curve_weights : array_like, optional
        The stored frequency-curve ensemble's row weights (``curve_row``); None for a certain curve.
    areal_reduction : object, optional
        An ``ArealReductionSource`` (percentile-driven).
    critical_duration_hours : float, optional
        The duration ``areal_factor`` reads the realization's factor curve at.
    seasonality : SeasonalitySource, optional
        The seasonality source.
    catalog_uncertainty : StormCatalogSource, optional
        The year-block catalog bootstrap (with ``catalog``).
    catalog : StormCatalog, optional
        The bound catalog.
    rate_uncertainty : PoissonRateSource, optional
        The arrival-rate source.
    lambda_basin : float, optional
        The base annualizing rate ``p * lambda`` (catalog bootstrap); NaN when the run has none.
    basin_hit_probability : float, default 1
        ``p`` (rate source).
    fixed_areal_factor : float, default 1
        The ``areal_factor`` of every draw without an areal-reduction source: the run's fixed factor (the
        configured factor at the critical duration, 1 for basin-average depths).
    fixed_seasonality : array_like, optional
        The twelve configured month weights: without a seasonality source every draw's ``seasonality`` is their
        PMF, normalized by their declared-order sum, as configured; None keeps zeros (no PMF recorded).
    """

    scheme: str = "LatinHypercube"
    percentile_consumers: tuple[PercentileConsumer, ...] = ()
    row_slots: tuple[RowSlot, ...] = ()
    curve_weights: Any = None
    areal_reduction: Any = None
    critical_duration_hours: float = math.nan
    seasonality: SeasonalitySource | None = None
    catalog_uncertainty: StormCatalogSource | None = None
    catalog: StormCatalog | None = None
    rate_uncertainty: PoissonRateSource | None = None
    lambda_basin: float = math.nan
    basin_hit_probability: float = 1.0
    fixed_areal_factor: float = 1.0
    fixed_seasonality: Any = None

    @classmethod
    def storm_transposition(cls, catalog: StormCatalog, basin_hit_probability: float = 1.0, *,
                            catalog_uncertainty: StormCatalogSource | None = None,
                            rate_uncertainty: PoissonRateSource | None = None) -> KnowledgeConfig:
        """Return the knowledge sources of a storm-transposition run on a catalog.

        ``lambda_basin`` is ``basin_arrival_rate(catalog, basin_hit_probability)``, the base annualizing rate the
        storm-transposition generators record, so a catalog bootstrap drawn from this configuration scales the
        same rate the recipe carries.

        Parameters
        ----------
        catalog : StormCatalog
            The bound catalog.
        basin_hit_probability : float, default 1
            ``p``, in ``(0, 1]``.
        catalog_uncertainty : StormCatalogSource, optional
            The year-block catalog bootstrap.
        rate_uncertainty : PoissonRateSource, optional
            The arrival-rate source.

        Returns
        -------
        KnowledgeConfig
            The configuration; every other field keeps its default.

        Raises
        ------
        TypeError
            If ``catalog`` is not a ``StormCatalog``.
        ValueError
            If ``basin_hit_probability`` is not in ``(0, 1]``.
        """
        return cls(catalog_uncertainty=catalog_uncertainty, catalog=catalog, rate_uncertainty=rate_uncertainty,
                   lambda_basin=basin_arrival_rate(catalog, basin_hit_probability),
                   basin_hit_probability=float(basin_hit_probability))


def basin_arrival_rate(catalog: StormCatalog, basin_hit_probability: float = 1.0) -> float:
    """Return the base annualizing rate ``p * lambda`` of a storm-transposition run.

    ``lambda`` is the catalog's ``operative_arrival_rate`` (storms per year over the transposition domain) and
    ``p`` the probability that a storm hits the basin, so ``p * lambda`` is the rate of storms the basin sees.

    Parameters
    ----------
    catalog : StormCatalog
        The bound catalog.
    basin_hit_probability : float, default 1
        ``p``, in ``(0, 1]``.

    Returns
    -------
    float
        ``basin_hit_probability * catalog.operative_arrival_rate``.

    Raises
    ------
    TypeError
        If ``catalog`` is not a ``StormCatalog`` or the probability is a boolean.
    ValueError
        If ``basin_hit_probability`` is not finite or not in ``(0, 1]``.
    """
    if not isinstance(catalog, StormCatalog):
        raise TypeError(f"catalog must be a StormCatalog; got {type(catalog).__name__}.")
    if isinstance(basin_hit_probability, bool):
        raise TypeError("basin_hit_probability must be a number, not a boolean.")
    probability = float(basin_hit_probability)
    if not (math.isfinite(probability) and 0.0 < probability <= 1.0):
        raise ValueError(f"basin_hit_probability must lie in (0, 1]; got {basin_hit_probability!r}.")
    return probability * float(catalog.operative_arrival_rate)


@dataclass(frozen=True, eq=False)
class KnowledgeDraws:
    """Every knowledge-uncertainty value of a run, one entry per draw.

    Parameters
    ----------
    count : int
        The number of draws.
    percentiles : EpistemicPercentiles
        The epistemic design.
    curve_row, areal_factor, seasonality, rate_scale, lambda_basin, multiplicities_ref : numpy.ndarray
        The realization-scoped recipe columns (defaults -1, 1, zeros, 1, the base rate or NaN, -1).
    slot_columns : dict
        ``pct__<slot>`` and ``row__<slot>`` columns.
    multiplicities : numpy.ndarray or None
        Shape ``(count, storms)``: the catalog bootstrap's multiplicities.
    streams : tuple of str
        The streams the draws derived seeds from, in drawing order.
    drawn : frozenset of str
        The realization-scoped columns a source set (the others hold their defaults).
    """

    count: int
    percentiles: EpistemicPercentiles
    curve_row: np.ndarray
    areal_factor: np.ndarray
    seasonality: np.ndarray
    rate_scale: np.ndarray
    lambda_basin: np.ndarray
    multiplicities_ref: np.ndarray
    slot_columns: dict[str, np.ndarray] = field(default_factory=dict)
    multiplicities: np.ndarray | None = None
    streams: tuple[str, ...] = ()
    drawn: frozenset[str] = frozenset()

    def take(self, index: np.ndarray) -> dict[str, np.ndarray]:
        """Return the realization-scoped columns gathered at draw indices (for event-cadence layouts).

        Parameters
        ----------
        index : numpy.ndarray
            One draw index per row.

        Returns
        -------
        dict
            Column name to array.
        """
        columns: dict[str, np.ndarray] = {
            "curve_row": self.curve_row[index], "areal_factor": self.areal_factor[index],
            "seasonality": self.seasonality[index], "rate_scale": self.rate_scale[index],
            "lambda_basin": self.lambda_basin[index], "multiplicities_ref": self.multiplicities_ref[index]}
        for name, values in self.slot_columns.items():
            columns[name] = values[index]
        return columns


def draw_knowledge(config: KnowledgeConfig, count: int, master_seed: int, *, sampling_plan=None) -> KnowledgeDraws:
    """Draw every knowledge-uncertainty value of a run.

    Parameters
    ----------
    config : KnowledgeConfig
        The sources.
    count : int
        The number of draws (realizations, groups or events).
    master_seed : int
        The run's master seed.
    sampling_plan : SamplingPlan, optional
        Explicit percentile, row-selection and source-seed assignments.

    Returns
    -------
    KnowledgeDraws
        The values.

    Raises
    ------
    KnowledgeError
        Code ``ku-sources`` for both a catalog and a rate source (the bootstrap re-estimates the rate itself) or
        an incomplete configuration, ``pool-dual-use`` for a reservoir whose pool source is configured both as a
        curve ensemble (a ``pool`` row slot) and as a percentile consumer, ``seasonality-invalid`` for an
        invalid seasonality source.
    """
    count = int(count)
    if count < 1:
        raise ValueError("The draw count must be positive.")
    if config.catalog_uncertainty is not None and config.rate_uncertainty is not None:
        raise KnowledgeError("ku-sources", "Configure at most one of the catalog and rate sources; the year-block "
                                           "catalog bootstrap re-estimates the replicate rate itself.")
    percentile_consumers = {c.consumer for c in config.percentile_consumers}
    for row in config.row_slots:
        if row.method == "pool":
            # The row-pick stream StartingPool:{token}.Uncertainty names the reservoir's consumer StartingPool:{token}.
            consumer = row.stream.removesuffix(".Uncertainty")
            check_pool_source_use(curve_ensemble=True, percentile_slot=consumer in percentile_consumers)
    streams: list[str] = []
    drawn: set[str] = set()
    consumers = [c.consumer for c in config.percentile_consumers]
    def seed_of(name: str) -> int:
        """Return a stream's seed at the master seed."""
        if sampling_plan is not None:
            return sampling_plan.ku_seed(name)
        return derive_seed(master_seed, name)

    if sampling_plan is None:
        percentiles = assign_epistemic_percentiles(consumers, count, master_seed, config.scheme)
    else:
        from stochastics.knowledge.epistemic import clamp_percentiles, ordinal_sorted
        document = sampling_plan.to_document()
        if document["ku"]["count"] != count or document["master_seed"] != master_seed:
            raise ValueError("sampling plan KU count/master seed mismatch.")
        ordered = tuple(ordinal_sorted(consumers))
        values = (np.column_stack([sampling_plan.ku_uniforms(n) for n in ordered])
                  if ordered else np.empty((count, 0)))
        percentiles = EpistemicPercentiles(ordered, clamp_percentiles(values), document["ku"]["method"], ())
    if consumers:
        streams += ["Epistemic"] if percentiles.scheme == "LatinHypercube" else ["Epistemic:" + n for n in percentiles.names]
    slot_columns: dict[str, np.ndarray] = {}
    for consumer in config.percentile_consumers:
        if consumer.slot:
            slot_columns["pct__" + consumer.slot] = np.array(percentiles.column(consumer.consumer))
    for row in config.row_slots:
        seed = seed_of(row.stream) if sampling_plan is None else 0
        streams.append(row.stream)
        if sampling_plan is not None:
            from stochastics.frequency.ensemble import draw_weighted_rows
            weights = (np.ones(row.row_count) if row.method == "pool" else
                       np.asarray(row.weights) if row.weights else np.zeros(row.row_count))
            values = draw_weighted_rows(weights, count, 0, uniforms=sampling_plan.ku_uniforms(row.stream)).astype(np.int32)
        elif row.method == "pool":
            values = pool_variant_rows(row.row_count, count, seed)
        elif row.method == "weighted":
            weights = np.asarray(row.weights, dtype=np.float64) if row.weights else np.zeros(row.row_count)
            if weights.size != row.row_count:
                raise KnowledgeError("ku-sources", f"Row slot {row.slot!r} has {weights.size} weights for "
                                                   f"{row.row_count} rows.")
            values = ensemble_rows(weights, count, seed)
        else:
            raise ValueError(f"Row slot {row.slot!r} has an unknown method {row.method!r}.")
        slot_columns["row__" + row.slot] = values

    curve_row = np.full(count, -1, dtype=np.int32)
    if config.curve_weights is not None:
        streams.append("FrequencyCurve.Uncertainty")
        drawn.add("curve_row")
        if sampling_plan is None:
            curve_row = ensemble_rows(config.curve_weights, count, seed_of("FrequencyCurve.Uncertainty"))
        else:
            from stochastics.frequency.ensemble import draw_weighted_rows
            curve_row = draw_weighted_rows(config.curve_weights, count, 0,
                uniforms=sampling_plan.ku_uniforms("FrequencyCurve.Uncertainty")).astype(np.int32)

    areal = np.full(count, float(config.fixed_areal_factor))
    if config.areal_reduction is not None:
        if "ArealReduction" not in consumers or not math.isfinite(config.critical_duration_hours):
            raise KnowledgeError("ku-sources", "An areal-reduction source needs an ArealReduction percentile "
                                               "consumer and a critical duration.")
        source = config.areal_reduction.clone()
        source.assign_percentiles(percentiles.column("ArealReduction"))
        source.initialize(count, seed_of("ArealReduction.Uncertainty"))
        drawn.add("areal_factor")
        areal = np.array([source.get_realization(i).get_factor(config.critical_duration_hours)
                          for i in range(count)], dtype=np.float64)

    months = np.zeros((count, 12))
    if config.fixed_seasonality is not None and config.seasonality is None:
        weights = np.asarray(config.fixed_seasonality, dtype=np.float64).ravel()
        if weights.size != 12 or not bool(np.all(np.isfinite(weights) & (weights >= 0.0))):
            raise KnowledgeError("ku-sources", "fixed_seasonality must hold twelve finite, non-negative weights.")
        total = 0.0
        for value in weights.tolist():
            total += value
        if not total > 0.0:
            raise KnowledgeError("ku-sources", "fixed_seasonality must have a positive total weight.")
        months = np.tile([value / total for value in weights.tolist()], (count, 1))
    if config.seasonality is not None:
        streams.append("Seasonality.Uncertainty")
        drawn.add("seasonality")
        months = config.seasonality.initialize(count, seed_of("Seasonality.Uncertainty"))

    rate_scale = np.ones(count)
    lam = np.full(count, float(config.lambda_basin))
    references = np.full(count, -1, dtype=np.int64)
    multiplicities = None
    if config.catalog_uncertainty is not None:
        if config.catalog is None or not math.isfinite(config.lambda_basin):
            raise KnowledgeError("ku-sources", "The catalog bootstrap needs the bound catalog and the base rate.")
        source = config.catalog_uncertainty.clone()
        source.initialize(config.catalog, count, seed_of("Catalog.Uncertainty"))
        streams.append("Catalog.Uncertainty")
        multiplicities = np.stack([source.multiplicities(b) for b in range(count)])
        rate_scale = np.array([source.rate_scale(b) for b in range(count)], dtype=np.float64)
        lam = np.array([float(config.lambda_basin) * float(s) for s in rate_scale.tolist()], dtype=np.float64)
        references = np.arange(count, dtype=np.int64)
        drawn.update(("rate_scale", "lambda_basin", "multiplicities_ref"))
    elif config.rate_uncertainty is not None:
        source = config.rate_uncertainty.clone()
        source.initialize(count, seed_of("PoissonRate.Uncertainty"))
        streams.append("PoissonRate.Uncertainty")
        p = float(config.basin_hit_probability)
        lam = np.array([p * source.rate(b) for b in range(count)], dtype=np.float64)
        drawn.add("lambda_basin")
    return KnowledgeDraws(count, percentiles, curve_row, areal, months, rate_scale, lam, references, slot_columns,
                          multiplicities, tuple(streams), frozenset(drawn))


def realization_table(draws: KnowledgeDraws) -> Any:
    """Return the ``realizations.parquet`` rows of a ``FullUncertainty`` recipe.

    Parameters
    ----------
    draws : KnowledgeDraws
        One draw per realization.

    Returns
    -------
    stochastics.recipe.RealizationTable
        Realizations ``0..count-1`` with every realization-scoped column and the slot columns.
    """
    from stochastics.recipe import RealizationTable  # noqa: PLC0415  (the recipe imports nothing from here)

    columns: dict[str, Any] = {"realization_id": np.arange(draws.count, dtype=np.int32)}
    columns.update(draws.take(np.arange(draws.count)))
    return RealizationTable(columns)


def chain_table(draws: KnowledgeDraws) -> Any:
    """Return the catalog multisets as ``chains.parquet`` rows: chain ``b`` lists replicate ``b``'s storms.

    Each storm index appears as many times as its multiplicity, in catalog order, so
    ``numpy.bincount(chain, minlength=storms)`` recovers the multiplicities.

    Parameters
    ----------
    draws : KnowledgeDraws
        Draws with a catalog bootstrap.

    Returns
    -------
    stochastics.recipe.ChainTable
        One chain per draw, ``chain_id`` equal to the draw's ``multiplicities_ref``; empty without a bootstrap.
    """
    from stochastics.recipe import ChainTable  # noqa: PLC0415

    if draws.multiplicities is None:
        return ChainTable.empty()
    rows = [np.repeat(np.arange(draws.multiplicities.shape[1], dtype=np.int32), m.astype(np.int64))
            for m in draws.multiplicities]
    offsets = np.concatenate([[0], np.cumsum([len(r) for r in rows])])
    return ChainTable.from_csr(np.arange(draws.count, dtype=np.int64), offsets,
                               np.concatenate(rows) if rows else np.zeros(0, np.int32))


def per_event_groups(events: int) -> np.ndarray:
    """Return the Predictive grouping: one knowledge draw per event, ``ku_group = event_index``.

    Parameters
    ----------
    events : int
        The event count.

    Returns
    -------
    numpy.ndarray
        The int32 groups ``0..events-1``.
    """
    return np.arange(int(events), dtype=np.int32)


def balanced_groups(strata: int, events_per_stratum: int, groups: int) -> np.ndarray:
    """Return group-balanced blocks over stratum-major events: each group owns an equal quota of every stratum.

    Within stratum s the ``E`` events split into ``G`` contiguous blocks of ``E / G``; block g is group g.

    Parameters
    ----------
    strata : int
        The stratum count.
    events_per_stratum : int
        E, a positive multiple of ``groups``.
    groups : int
        G, positive.

    Returns
    -------
    numpy.ndarray
        The int32 ``ku_group`` of each event, length ``strata * E``.

    Raises
    ------
    KnowledgeError
        Code ``ku-groups`` when ``E`` is not a positive multiple of ``G``.

    Examples
    --------
    >>> balanced_groups(2, 4, 2).tolist()
    [0, 0, 1, 1, 0, 0, 1, 1]
    """
    strata, events, groups = int(strata), int(events_per_stratum), int(groups)
    if groups < 1 or events < 1 or events % groups:
        raise KnowledgeError("ku-groups", f"events_per_stratum ({events}) must be a positive multiple of the "
                                          f"knowledge groups ({groups}).")
    quota = events // groups
    return np.tile(np.repeat(np.arange(groups, dtype=np.int32), quota), strata)


def predictive_columns(draws: KnowledgeDraws, ku_group: np.ndarray,
                       include: Sequence[str] | None = None) -> dict[str, np.ndarray]:
    """Return the event-cadence knowledge columns of a ``Predictive`` recipe: draw ``ku_group[i]`` on event i.

    Parameters
    ----------
    draws : KnowledgeDraws
        One draw per group.
    ku_group : numpy.ndarray
        The group of each event (``per_event_groups`` or ``balanced_groups``), each in ``[0, draws.count)``.
    include : collections.abc.Sequence of str, optional
        The realization-scoped columns to carry (default ``draws.drawn``, in contract order: those a source
        set). Slot columns and ``ku_group`` are always carried. ``areal_factor`` is the magnitude group's column
        and is carried only when named.

    Returns
    -------
    dict
        Column name to array, ``ku_group`` included.

    Raises
    ------
    KnowledgeError
        Code ``ku-groups`` when a group is not an integer in range (checked before the cast to int32).
    """
    raw = np.asarray(ku_group)
    if raw.size and (raw.dtype.kind not in "iuf" or not np.all(np.isfinite(raw)) or np.any(raw != np.floor(raw))
                     or raw.min() < 0 or raw.max() >= draws.count):
        raise KnowledgeError("ku-groups", f"ku_group must hold integers in [0, {draws.count}).")
    groups = raw.astype(np.int32)
    gathered = draws.take(groups)
    if include is None:
        include = [name for name in ("curve_row", "seasonality", "rate_scale", "lambda_basin", "multiplicities_ref")
                   if name in draws.drawn]
    out: dict[str, np.ndarray] = {name: gathered[name] for name in include}
    out.update({name: values for name, values in gathered.items() if name.startswith(("pct__", "row__"))})
    out["ku_group"] = groups
    return out
