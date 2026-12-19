"""Shared replicate reads of the year-block bootstrap and the circular jackknife: reweight, then read by atoms.

A replicate assigns each complete observed year a multiplicity ``m_y`` (bootstrap counts, or jackknife
retention flags) and keeps ``Y`` years. Every event inherits its catalog year's multiplicity (an event outside the
complete years has none), and the replicate's annualizing rate is

    lambda_b = lambda * (sum_y m_y c_y / Y) / (sum_y c_y / n),

with ``c_y`` the catalog storms of year ``y``: the record-count rate ``count / Y`` scaled by the catalog's own
rate multiplier, as the complete-year bootstrap's ``summarize`` computes it. When the catalog carries a nominal mark
law (``CatalogYears.storm_weights``: exposure rates and selection weights), ``c_y`` is that law's mass of the year's
storms, ``F_y = sum_{j in y} f_j``, so the rate scales by the selection mass the replicate draws (with every
``f_j`` equal it is the storm count). The weight images then follow the measure:

- event measures (stratified, enumerated pairs): ``w_e ∝ m_e w_e``, normalized to one, read through the exact atom
  measure at ``lambda_b`` under the measure's count law (``arrivals``): the Poisson link ``1 - exp(-lambda_b S)``
  (the empty-year atom 0 above ``1 - exp(-lambda_b S(0))``, a zero-occurrence replicate reading 0 everywhere), or
  ``1 - G_b(1 - S)`` with ``G_b`` the count law at mean ``lambda_b``, its shape held (the measure's law is a given
  input here, so the replicate is conditional on it); an empirical law's record mean and a binomial law's trials bound
  the mean, and a replicate rate above it is read at it;
- Poisson events: ``log w_e + log m_e - log E_f[m]`` per event, with ``E_f[m] = sum_s f_s m_(y(s)) / sum_s f_s``
  the nominal mark law's mean multiplicity over every catalog storm (``CatalogYears.storm_weights``, uniform
  without them), so the replicate's mark law ``m f / E_f[m]`` is a probability; plus the count likelihood ratio
  per synthetic year, ``n_t log(lambda_b / lambda) - (lambda_b - lambda)`` under the Poisson law and
  ``log P_b(n_t) - log P(n_t)`` under the target count law (at means ``lambda_b`` and ``lambda``), self-normalized
  over the years;
- annual maxima: each year's baseline likelihood times the product of its event multiplicities,
  self-normalized over years. A zero factor removes the year. With no remaining mass the replicate is empty.
- water-year cells (``measures.WaterYearCells``): the block is the record water year, which is the cell. A
  replicate keeps each drawn cell's pseudo-years and events intact, and its AEP at a level is the multiplicity-weighted
  mean of the cells' annual probabilities, ``sum_c m_c a_c / sum_c m_c`` with ``a_c = 1 - exp(-lambda_b P_c)`` under
  the Poisson law and ``a_c = P_c`` under the annual law. Each cell's event exceedance ``P_c = sum_s pi_s share_cs``
  keeps its within-stratum shares (self-normalized or ordinary inside each cell and stratum). Replicates
  hold explicit or recipe-declared stratum masses fixed, as well as the single stratum of an ``iid-event``
  recipe. For arrays without design masses, the replicate normalizes the sampled sums over its own cells.

The annual measures read the generalized inverse of the weighted year survival (no further link). A year's
maximum is taken over its routed events, negative values kept, as assembly takes it
(``stochastics.postprocess.assemble``, the empty-year rule): a non-routed event never raises it, and a year
without a routed event exceeds no level, its level read at ``min(0, smallest routed year maximum)``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from stochastics.postprocess.measures import (
    AnnualMaximum,
    EnumeratedPairs,
    PoissonEvents,
    StratifiedAnnual,
    WaterYearCells,
    _invert_on_grid,
    _validate_layout,
)
from stochastics.postprocess.table import (
    CHANNEL_MISSING,
    CHANNEL_NONE,
    CHANNEL_ROUTED,
    CHANNEL_SKIPPED_DRAW,
    CHANNEL_SKIPPED_MASS,
    CatalogYears,
    EventTable,
    YearTable,
    year_maxima,
)
from stochastics.uncertainty.exact_curve import ExactRainfallMeasure, sort_with_items

__all__ = ["ReplicateContext", "replicate_read"]

_MEASURES = (StratifiedAnnual, EnumeratedPairs, PoissonEvents, AnnualMaximum, WaterYearCells)


@dataclass(eq=False)
class _Cells:
    """The fixed inputs of the water-year cell replicates: the events of one realization and each cell's block."""

    measure: WaterYearCells
    values: np.ndarray
    channel: np.ndarray
    weights: np.ndarray
    log_weights: np.ndarray
    strata: np.ndarray
    cells: np.ndarray
    cell_count: int
    raw_weights: np.ndarray | None
    weight_scope: str
    cell_block: np.ndarray
    reads: dict = field(default_factory=dict)

    def read(self, levels: np.ndarray) -> tuple[np.ndarray, np.ndarray | None, np.ndarray]:
        """Return each cell's per-stratum shares at the levels, the cell-stratum weight sums, and the held masses.

        The shares are ``estimate_cells``'s own (its within-stratum estimator, read once per stratum through a
        one-hot stratum mass), cached by the level grid.
        """
        from stochastics.sampling.cells import estimate_cells  # noqa: PLC0415  (kept out of the import cycle)

        key = levels.tobytes()
        if key in self.reads:
            return self.reads[key]
        floor = float(levels.min()) - 1.0 if levels.size else -1.0
        values = np.where(self.channel == CHANNEL_SKIPPED_DRAW, floor, self.values)
        inputs = self.measure.inputs(self.weights, self.log_weights, self.strata, self.cells, self.cell_count,
                                     raw_weights=self.raw_weights, weight_scope=self.weight_scope)
        masses = np.asarray(inputs["stratum_masses"], dtype=np.float64)
        width = masses.size
        shares = np.zeros((self.cell_count, width, levels.size))
        for s in range(width):
            if masses[s] <= 0.0:
                continue
            one = np.zeros(width)
            one[s] = 1.0
            shares[:, s, :] = estimate_cells(inputs["cells"], values, levels, weights=inputs["weights"],
                                             strata=inputs["strata"], stratum_masses=one,
                                             cell_masses=inputs["cell_masses"], count_law="annual",
                                             normalization=self.measure.normalization).cell_probability
        held = self.weight_scope == "iid-event" or bool(np.all(self.strata < 0)) \
            or self.measure.stratum_masses is not None
        sums = None
        if not held:
            sums = np.zeros((self.cell_count, width))
            np.add.at(sums, (inputs["cells"], inputs["strata"]), self.weights)
        self.reads[key] = (shares, sums, masses)
        return self.reads[key]


@dataclass(frozen=True, eq=False)
class ReplicateContext:
    """The fixed inputs of every replicate of one (target, realization).

    Parameters
    ----------
    measure : object
        The measure.
    values : numpy.ndarray
        The events' values (skipped events at 0).
    routed : numpy.ndarray
        Which events are routed (only they enter a year's maximum).
    weights : numpy.ndarray
        The events' weights (zero-mass events at 0).
    log_weights : numpy.ndarray
        The events' log weights.
    blocks : numpy.ndarray
        Each event's position among the complete years (-1 outside them).
    year_id : numpy.ndarray
        Each event's synthetic year (annual measures).
    years : int
        The synthetic years (annual measures; 0 otherwise).
    rate : float
        The table's annualizing rate (the measure's own for a Poisson cell measure that states one).
    storm_counts : numpy.ndarray
        ``c_y`` per complete year: the catalog storms, or the nominal mark law's mass ``F_y`` when the catalog carries
        storm weights.
    active : numpy.ndarray
        Which events enter their synthetic year (every channel but ``CHANNEL_NONE``).
    catalog_years : stochastics.postprocess.table.CatalogYears
        The complete-year universe and its nominal mark law.
    cells : object, optional
        The water-year cell inputs (the cell measure only).
    """

    measure: object
    values: np.ndarray
    routed: np.ndarray
    weights: np.ndarray
    log_weights: np.ndarray
    blocks: np.ndarray
    year_id: np.ndarray
    years: int
    rate: float
    storm_counts: np.ndarray
    active: np.ndarray
    catalog_years: CatalogYears
    cells: _Cells | None = None

    @classmethod
    def build(cls, table: EventTable, measure: object, catalog_years: CatalogYears, target: str | int,
              realization: int = 0) -> ReplicateContext:
        """Gather a (target, realization) of a table for replicate reads.

        Parameters
        ----------
        table : stochastics.postprocess.table.EventTable
            The table; ``block_id`` (when set) or ``storm_id`` locates each event's catalog year, and a cell-laid
            table's ``cell_water_years`` locate each water-year cell's.
        measure : object
            The measure.
        catalog_years : stochastics.postprocess.table.CatalogYears
            The complete observed-year universe.
        target : str or int
            The target.
        realization : int, default 0
            The realization.

        Returns
        -------
        ReplicateContext
            The context.

        Raises
        ------
        ValueError
            If a value is missing, an event's year is unknown, a linked measure has no rate, a cell's water year is not
            a complete year of the universe, or the measure is not supported.
        """
        if not isinstance(measure, _MEASURES):
            raise ValueError(f"Replicate reads support the five frequency measures; got {type(measure).__name__}.")
        _validate_layout(table, measure)
        if isinstance(measure, PoissonEvents) and getattr(measure.target_arrivals, "family", None) == "water-year-coupled":
            raise ValueError("Coupled count replicates need class likelihoods. A total count alone is insufficient.")
        column = table.target_column(target)
        rows = table.realization_rows(realization)
        channel = table.channel[rows, column]
        storm_counts = catalog_years.storm_counts.astype(np.float64)
        if catalog_years.storm_weights is not None:
            # The nominal mark law's mass of each complete year's storms (the selection mass the rate scales by).
            block_of_storm = catalog_years.block_of_storm()
            inside = block_of_storm >= 0
            storm_counts = np.bincount(block_of_storm[inside], weights=catalog_years.storm_weights[inside],
                                       minlength=catalog_years.count).astype(np.float64)
        if isinstance(measure, WaterYearCells):
            return cls._build_cells(table, measure, catalog_years, rows, column, channel, realization, storm_counts)
        if bool(np.any(channel == CHANNEL_MISSING)):
            raise ValueError("Replicate reads need every event's response; a cell is missing.")
        values = np.where(channel == CHANNEL_ROUTED, table.values[rows, column], 0.0)
        weights = np.where(channel == CHANNEL_NONE, 0.0, table.weight[rows])
        block = table.block_id[rows].astype(np.int64)
        by_storm = catalog_years.block_of_storm()
        storms = table.storm_id[rows].astype(np.int64)
        unset = block < 0
        if bool(np.any(unset & ((storms < 0) | (storms >= by_storm.size)))):
            raise ValueError("Every event needs a block_id or a catalog storm_id to locate its year.")
        block[unset] = by_storm[storms[unset]]
        if bool(np.any(block >= catalog_years.count)):
            raise ValueError("A block_id lies outside the complete-year universe.")
        rate = table.realization_rate(realization)
        linked = isinstance(measure, (StratifiedAnnual, EnumeratedPairs, PoissonEvents))
        if linked and not (math.isfinite(rate) and rate > 0.0):
            raise ValueError(f"The {measure.name} replicates need the table's annualizing rate.")
        annual = isinstance(measure, (PoissonEvents, AnnualMaximum))
        years = YearTable.from_table(table).years if annual else 0
        if annual and np.any((table.year_id[rows] < 0) | (table.year_id[rows] >= years)):
            raise ValueError(f"Every event of an annual measure needs a year_id in [0, {years}).")
        return cls(measure=measure, values=values, routed=channel == CHANNEL_ROUTED, weights=weights, log_weights=table.log_weight[rows].copy(),
                   blocks=block, year_id=table.year_id[rows].astype(np.int64), years=years, rate=rate,
                   storm_counts=storm_counts, active=channel != CHANNEL_NONE,
                   catalog_years=catalog_years)

    @classmethod
    def _build_cells(cls, table: EventTable, measure: WaterYearCells, catalog_years: CatalogYears, rows: slice,
                     column: int, channel: np.ndarray, realization: int, storm_counts: np.ndarray) -> ReplicateContext:
        """Gather the water-year cell replicates' inputs: each pseudo-year's block is its water year."""
        if bool(np.any((channel == CHANNEL_MISSING) | (channel == CHANNEL_SKIPPED_MASS))):
            raise ValueError("The water-year cell measure needs every event's response: an event is missing or skipped "
                             "as mass.")
        if table.cell_water_years is None or table.cell_pseudo_years is None:
            raise ValueError("The water-year cell replicates resample the record water years: the table needs its cell "
                             "layout (stochastics.recipe.cells.lay_cells), cell_water_years and cell_pseudo_years.")
        if measure.pseudo_years != table.cell_pseudo_years:
            raise ValueError(f"The table lays {table.cell_pseudo_years} pseudo-years per water year; the measure reads "
                             f"{measure.pseudo_years}.")
        index = {int(y): i for i, y in enumerate(catalog_years.years.tolist())}
        missing = sorted({int(y) for y in table.cell_water_years} - set(index))
        if missing:
            raise ValueError(f"A cell's water year is not a complete year of the universe: {missing[:5]} (each record "
                             "water year pairs with the complete year of the same label).")
        water_block = np.array([index[int(y)] for y in table.cell_water_years], dtype=np.int64)
        cell_count = len(table.cell_water_years) * int(table.cell_pseudo_years)
        cell_block = np.repeat(water_block, int(table.cell_pseudo_years))
        active = channel != CHANNEL_NONE
        cells = table.year_id[rows][active].astype(np.int64)
        if bool(np.any((cells < 0) | (cells >= cell_count))):
            raise ValueError("The water-year cell measure needs every event in a pseudo-year (lay_cells).")
        poisson = measure.count_law == "poisson"
        rate = (measure.rate if measure.rate is not None else table.realization_rate(realization)) if poisson \
            else math.nan
        if poisson and not (math.isfinite(rate) and rate > 0.0):
            raise ValueError("The Poisson cell replicates need a rate (the table's annualizing rate or the measure's).")
        if table.weight_scope.startswith("fixed-quota"):
            measure = measure._with_design_masses(table.stratum_id[rows][active], table.stratum_mass[rows][active])
        inputs = _Cells(measure=measure, values=table.values[rows, column][active].copy(), channel=channel[active].copy(),
                        weights=table.weight[rows][active].copy(), log_weights=table.log_weight[rows][active].copy(),
                        strata=table.stratum_id[rows][active].astype(np.int64), cells=cells, cell_count=cell_count,
                        raw_weights=None if table.raw_weight is None else table.raw_weight[rows][active].copy(),
                        weight_scope=table.weight_scope, cell_block=cell_block)
        blocks = cell_block[cells]
        return cls(measure=measure, values=inputs.values, routed=inputs.channel == CHANNEL_ROUTED,
                   weights=inputs.weights, log_weights=inputs.log_weights, blocks=blocks, year_id=cells,
                   years=cell_count, rate=float(rate), storm_counts=storm_counts,
                   active=np.ones(cells.size, dtype=bool), catalog_years=catalog_years, cells=inputs)


def replicate_rate(context: ReplicateContext, multiplicities: np.ndarray, retained_years: int) -> float:
    """Return the replicate's annualizing rate ``lambda (sum m c / Y) / (sum c / n)``.

    Parameters
    ----------
    context : ReplicateContext
        The context; ``c`` is its ``storm_counts`` (storm counts, or the mark law's mass of each year).
    multiplicities : numpy.ndarray
        ``m_y`` per complete year.
    retained_years : int
        ``Y``.

    Returns
    -------
    float
        The rate (NaN for a context without one).
    """
    total = float(context.storm_counts.sum())
    n = context.storm_counts.size
    if not math.isfinite(context.rate) or total == 0.0:
        return math.nan
    count = float(np.dot(multiplicities.astype(np.float64), context.storm_counts))
    return context.rate * (count / retained_years) / (total / n)


def _count_law(measure: object) -> object:
    """Return a measure's count law, or None for the Poisson law."""
    model = getattr(measure, "arrivals", None) if not isinstance(measure, PoissonEvents) else measure.target_arrivals
    return None if model is None or model.is_poisson else model


def _held(model: object, rate: float) -> float:
    """Return the replicate's mean under a count law: the rate, or the law's largest mean (an empirical record's mean
    count, binomial trials) when the rate exceeds it."""
    bound = model._mean_bound()
    return min(rate, bound) if bound is not None and rate > 0.0 else rate


def _cell_quantiles(cells: _Cells, pi: np.ndarray, m_cell: np.ndarray, rate: float,
                    aeps: np.ndarray) -> np.ndarray:
    """Accumulate strict annual tail jumps at the routed values, independently of the reporting grid."""
    inputs = cells.measure.inputs(cells.weights, cells.log_weights, cells.strata, cells.cells, cells.cell_count,
                                  raw_weights=cells.raw_weights, weight_scope=cells.weight_scope)
    strata, weights = inputs["strata"], inputs["weights"]
    key = cells.cells * pi.size + strata
    ordinary = cells.measure.normalization == "ordinary"
    norm = np.bincount(key, weights=None if ordinary else weights)
    mass = pi[strata] * weights / np.where(norm[key] > 0, norm[key], 1.0)
    keep = (cells.channel == CHANNEL_ROUTED) & (mass > 0) & (m_cell[cells.cells] > 0)
    if not keep.any():
        return np.zeros(aeps.size)
    values, jumps, cell = cells.values[keep], mass[keep], cells.cells[keep]
    order = np.argsort(-values, kind="stable")
    values, jumps, cell = values[order], jumps[order], cell[order]
    if cells.measure.count_law == "poisson":
        # The increment for a jump d after tail mass s is exp(-rate*s) * (1-exp(-rate*d)).
        by_cell = np.argsort(cell, kind="stable")
        for rows in np.split(by_cell, np.flatnonzero(np.diff(cell[by_cell])) + 1):
            intensity = rate * jumps[rows]
            before = np.r_[0.0, np.cumsum(intensity[:-1])]
            jumps[rows] = np.exp(-before) * -np.expm1(-intensity)
    starts = np.r_[0, np.flatnonzero(np.diff(values)) + 1]
    cumulative = np.cumsum(np.add.reduceat(jumps * m_cell[cell], starts)) / m_cell.sum()
    support = np.r_[values[starts], min(0.0, values[-1])]
    return support[np.searchsorted(cumulative, aeps, side="right")]


def _cell_read(context: ReplicateContext, multiplicities: np.ndarray, retained_years: int, levels: np.ndarray,
               aeps: np.ndarray, atoms: bool) -> tuple[np.ndarray, np.ndarray, float, float]:
    """Read one water-year cell replicate: the multiplicity-weighted mean of the cells' annual probabilities."""
    cells = context.cells
    shares, sums, masses = cells.read(levels)
    m_cell = np.asarray(multiplicities, dtype=np.float64)[cells.cell_block]
    if sums is None:
        pi = masses
    else:
        raw = (m_cell[:, None] * sums).sum(axis=0)
        total = float(raw.sum())
        pi = raw / total if total > 0.0 else masses
    probability = np.zeros((cells.cell_count, levels.size))
    for s in range(pi.size):
        if pi[s] > 0.0:
            probability += pi[s] * shares[:, s, :]
    poisson = cells.measure.count_law == "poisson"
    rate = replicate_rate(context, multiplicities, retained_years) if poisson else math.nan
    annual = -np.expm1(-rate * probability) if poisson else probability
    weight = float(m_cell.sum())
    if weight == 0.0:
        # No drawn year holds a cell: no event, as a zero-occurrence replicate of the other measures reads.
        return np.zeros(levels.size), np.zeros(aeps.size), rate, 0.0
    aep = (m_cell / weight) @ annual
    if atoms:
        level = _cell_quantiles(cells, pi, m_cell, rate, aeps)
    else:
        level, _ = _invert_on_grid(levels, aep, aeps)
    drawn = m_cell[cells.cells] > 0.0
    routed = drawn & (cells.channel == CHANNEL_ROUTED)
    ceiling = float(cells.values[routed].max()) if bool(routed.any()) else 0.0
    return aep, level, rate, ceiling


def replicate_read(context: ReplicateContext, multiplicities: np.ndarray, retained_years: int, levels: np.ndarray,
                   aeps: np.ndarray, *, cell_atoms: bool = False) -> tuple[np.ndarray, np.ndarray, float, float]:
    """Read one replicate: AEP at the levels and the level at the AEPs by the atom inversion.

    Parameters
    ----------
    context : ReplicateContext
        The context.
    multiplicities : numpy.ndarray
        ``m_y`` per complete year.
    retained_years : int
        ``Y``, the years the replicate keeps.
    levels : numpy.ndarray
        The level grid.
    aeps : numpy.ndarray
        The AEP grid.
    cell_atoms : bool, optional
        Read the cell law by its annual jumps for bootstrap and deletion intervals. The default reproduces
        assembly's grid interpolation for direct point-curve comparisons.

    Returns
    -------
    aep_at_level : numpy.ndarray
        The replicate's AEP at each level.
    level_at_aep : numpy.ndarray
        The replicate's level at each AEP (the generalized inverse; the cell measure's Normal-quantile read).
    rate : float
        The replicate's annualizing rate (NaN for annual maxima and the annual cell law).
    ceiling : float
        The replicate's largest supported value.
    """
    if context.cells is not None:
        return _cell_read(context, multiplicities, retained_years, levels, aeps, cell_atoms)
    m_event = np.where(context.blocks >= 0, multiplicities[np.maximum(context.blocks, 0)], 0).astype(np.float64)
    rate = replicate_rate(context, multiplicities, retained_years)
    measure = context.measure
    model = _count_law(measure)
    if model is not None:
        rate = _held(model, rate)
    if isinstance(measure, (StratifiedAnnual, EnumeratedPairs)):
        image = m_event * context.weights
        total = float(image.sum())
        if total == 0.0 or rate == 0.0:
            return np.zeros(levels.size), np.zeros(aeps.size), 0.0, 0.0
        keep = image > 0.0
        exact = ExactRainfallMeasure(*sort_with_items(context.values[keep], image[keep] / total), rate)
        convention = getattr(measure, "convention", "strict")
        if model is not None:
            # The measure's own read under its count law, at the replicate's mean (its shape held).
            reader = measure if isinstance(measure, EnumeratedPairs) else EnumeratedPairs(arrivals=model)
            curve = reader.read(exact, levels, aeps)
            return curve.aep_at_level, curve.level_at_aep, rate, float(exact.maximum_depth)
        aep = np.array([exact.annual_exceedance_probability(float(x), convention) for x in levels])
        level = np.array([exact.annual_quantile(float(a)) for a in aeps])
        return aep, level, rate, float(exact.maximum_depth)
    years = context.years
    active = context.active
    maxima = year_maxima(context.year_id, np.where(context.routed, context.values, -np.inf), active, years)
    with np.errstate(divide="ignore"):
        event_logs = context.log_weights + np.log(m_event)
    year_logs = np.zeros(years)
    if isinstance(measure, PoissonEvents):
        mean_ratio = context.catalog_years.mark_law_mean(multiplicities)
        if mean_ratio > 0.0:
            event_logs -= math.log(mean_ratio)
    np.add.at(year_logs, context.year_id[active], event_logs[active])
    if isinstance(measure, PoissonEvents):
        counts = np.bincount(context.year_id[active], minlength=years).astype(np.float64)
        base = context.rate
        if model is not None:
            # The count likelihood ratio of the target count law at the replicate's and the table's means.
            indices = counts.astype(np.int64)
            denominator = model.with_mean(base)._log_pmf(indices)
            if np.any(~np.isfinite(denominator) & np.isfinite(year_logs)):
                raise ValueError("A sampled count has no support under the baseline count law.")
            numerator = model.with_mean(rate)._log_pmf(indices) if rate > 0.0 else np.where(counts > 0, -np.inf, 0.0)
            supported = np.isfinite(year_logs)
            year_logs[supported] += numerator[supported] - denominator[supported]
        elif rate > 0.0:
            year_logs += counts * math.log(rate / base) - (rate - base)
        else:
            year_logs = np.where(counts > 0, -np.inf, year_logs - (rate - base))
    finite = np.isfinite(year_logs)
    weights = np.zeros(years)
    if finite.any():
        weights[finite] = np.exp(year_logs[finite] - year_logs[finite].max())
    total = float(weights.sum())
    if total == 0.0:
        return np.zeros(levels.size), np.zeros(aeps.size), rate, 0.0
    keep = weights > 0.0
    empty = np.isneginf(maxima)
    # The atom measure holds non-negative depths: negative year maxima are read on a shifted axis, and a year
    # without a routed event sits at the shift (the level read's floor, min(0, smallest routed maximum)).
    routed_kept = maxima[keep & ~empty]
    shift = min(float(routed_kept.min()), 0.0) if routed_kept.size else 0.0
    maxima = np.where(empty, shift, maxima)
    exact = ExactRainfallMeasure(*sort_with_items(maxima[keep] - shift, weights[keep] / total), 1.0)
    # Below the floor every routed year exceeds and no empty year does.
    below = 1.0 if not bool(np.any(keep & empty)) else float(weights[keep & ~empty].sum()) / total
    aep = np.array([below if float(x) - shift < 0.0 else exact.survival(float(x) - shift) for x in levels])
    level = np.array([exact.event_quantile(float(a)) + shift for a in aeps])
    return aep, level, rate, float(exact.maximum_depth) + shift
