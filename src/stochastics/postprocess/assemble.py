"""One call from an event table and a measure to frequency curves for every target.

``assemble(table, measure, ...)`` reads every realization of every target with the measure and returns a
``CurveResult``. Grids default to the simulations' own: the level grid per target from the observed range
(``grids.level_grid_driver`` for a single pass, ``grids.level_grid_scoped`` for full uncertainty), the AEP grid
uniform in Z between 0.99 and 1e-8 (``grids.aep_grid_driver``), or log-spaced between 1e-4 and 0.5 under the
Poisson link (``grids.annual_grid_sst``). Rows enter each realization's survival kernel in ascending
``event_index``. A single pass (``PointEstimate``, or a pooled ``Predictive`` pass) holds one realization (a
table of either mode with more is refused) and reports its realization curve; a ``Predictive`` pass whose
events carry their own annualizing rates reports the mean of the conditional annual curves of its knowledge groups (``predictive_mixture``, grouped by ``ku_group``); ``FullUncertainty`` reports the realization ensemble's summaries
(``stochastics.postprocess.uncertainty.ensemble``).

The annual measures (annual maximum, Poisson events) read year maxima from ``year_id``: every synthetic year of
a realization, each routed event's value entering its year's maximum and every event's log weight entering the
year's log likelihood ratio. A non-routed event (skipped mass, a skipped draw, a missing value under
``"treat_as_non_exceeding"``) counts as below every level: it keeps its log weight but never raises its year's
maximum. A missing value under ``"renormalize_within_bin"`` drops its year; any other policy is refused.

The empty-year rule. A year without a routed event (an empty year, or one holding only non-routed events) has
the maximum ``-inf``. Under strict exceedance (``M > x``) it exceeds no level; a year placed at 0 instead would
read the same AEP at every level ``x >= 0`` and differ only at negative levels, where it would wrongly exceed,
so ``-inf`` is the exceedance the curves report. The level read (the curve at an AEP, the realization's
distribution) places such a year at ``min(0, smallest routed year maximum)``: 0, the documented empty-year
maximum, whenever the responses are non-negative, and below every routed year otherwise, so the level read stays
monotone. Persisted year products (``stochastics.sampling.annual.accumulate_years``) keep the maximum 0 of an
empty year and refuse negative responses.
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from pynumerics.data import OrderedPairedData
from pynumerics.enums import SortOrder, Transform
from stochastics.postprocess import grids, survival
from stochastics.postprocess.measures import (
    AnnualMaximum,
    EnumeratedPairs,
    PoissonEvents,
    RealizationCurve,
    StratifiedAnnual,
    WaterYearCells,
    _validate_layout,
    annualize,
    annualize_standard_error,
)
from stochastics.postprocess.table import (
    CHANNEL_MISSING,
    CHANNEL_NONE,
    CHANNEL_ROUTED,
    CHANNEL_SKIPPED_DRAW,
    CHANNEL_SKIPPED_MASS,
    EventTable,
    YearTable,
    year_maxima,
)

__all__ = ["CurveResult", "assemble", "default_aep_grid", "default_level_grid", "predictive_mixture"]


@dataclass(frozen=True, eq=False)
class CurveResult:
    """The frequency curves of every target of one assembly.

    Parameters
    ----------
    targets : tuple of str
        The target ids.
    levels : numpy.ndarray
        The level grid of each target, shape ``(targets, nodes)``.
    aeps : numpy.ndarray
        The AEP grid shared by the targets.
    aep_at_level : numpy.ndarray
        The AEP at each level, shape ``(targets, nodes)``: the realization curve of a single pass, the
        sequential realization mean under full uncertainty.
    standard_error : numpy.ndarray
        The Monte Carlo standard error of each ``aep_at_level`` (NaN under full uncertainty).
    ess_event : numpy.ndarray
        The tail effective sample size at each level (a single pass; NaN under full uncertainty).
    level_at_aep : numpy.ndarray
        The level at each AEP, shape ``(targets, aeps)``: the realization curve of a single pass, the
        expected-probability level under full uncertainty.
    flags : numpy.ndarray
        The int32 flag bits of each AEP node.
    unaccounted_mass : numpy.ndarray
        The unaccounted mass of each target (summed over realizations).
    non_exceeding_mass : numpy.ndarray
        The non-exceeding mass of each target (summed over realizations).
    mode : str
        The mode the table carried.
    measure : str
        The measure's name.
    realizations : tuple of tuple of RealizationCurve
        The realization curves of each target.
    summaries : dict
        Full-uncertainty summaries by name (``expected``, ``mean_aep``, ``mean_of_levels``, ``p05`` ... ``p95``,
        ``nonfinite_aeps``, ``nonfinite_levels``, ``support_failure_fraction``), one value per node of each
        target; empty for a single pass.
    provenance : dict
        The estimator identity recorded in the results metadata.
    ess_annual : numpy.ndarray or None
        The simulation effective years at each level, shape ``(targets, nodes)``, of the water-year cell measure and
        of a single-pass stratified measure read without an annualizing rate: Monte Carlo precision as independent
        synthetic years, not catalog information and not an equivalent record length. None otherwise.
    relative_plugin_correction : numpy.ndarray or None
        The water-year cell measure's relative plug-in correction at each level; None for the other measures.
    """

    targets: tuple[str, ...]
    levels: np.ndarray
    aeps: np.ndarray
    aep_at_level: np.ndarray
    standard_error: np.ndarray
    ess_event: np.ndarray
    level_at_aep: np.ndarray
    flags: np.ndarray
    unaccounted_mass: np.ndarray
    non_exceeding_mass: np.ndarray
    mode: str
    measure: str
    realizations: tuple[tuple[RealizationCurve, ...], ...] = field(repr=False)
    summaries: dict[str, np.ndarray] = field(default_factory=dict, repr=False)
    provenance: dict[str, Any] = field(default_factory=dict)
    ess_annual: np.ndarray | None = field(default=None, repr=False)
    relative_plugin_correction: np.ndarray | None = field(default=None, repr=False)

    @property
    def realization_count(self) -> int:
        """The number of realizations behind each target."""
        return len(self.realizations[0]) if self.realizations else 0


def _observed_range(values: np.ndarray) -> tuple[float, float]:
    """Return the smallest and largest finite values (NaN when none)."""
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        return math.nan, math.nan
    return float(finite.min()), float(finite.max())


def default_level_grid(table: EventTable, target: str | int, *, nodes: int = 100, is_logarithmic: bool = False,
                       minimum: float = math.nan, maximum: float = math.nan) -> np.ndarray:
    """Return the simulations' level grid of one target from the table's observed range.

    Parameters
    ----------
    table : EventTable
        The table.
    target : str or int
        The target.
    nodes : int, default 100
        The number of nodes.
    is_logarithmic : bool, default False
        Equal widths in log space.
    minimum, maximum : float, optional
        User bounds.

    Returns
    -------
    numpy.ndarray
        ``grids.level_grid_scoped`` over every routed value under full uncertainty, ``grids.level_grid_driver``
        otherwise.
    """
    column = table.target_column(target)
    low, high = _observed_range(table.values[:, column])
    builder = grids.level_grid_scoped if table.mode == "FullUncertainty" else grids.level_grid_driver
    return builder(low, high, nodes, is_logarithmic=is_logarithmic, minimum=minimum, maximum=maximum)


def default_aep_grid(table: EventTable, measure: Any, *, nodes: int = 100) -> np.ndarray:
    """Return the simulations' AEP grid for a measure on a table.

    Parameters
    ----------
    table : EventTable
        The table.
    measure : object
        The measure.
    nodes : int, default 100
        The number of nodes.

    Returns
    -------
    numpy.ndarray
        The storm-transposition annual grid (1e-4 to 0.5, ascending) for a stratified or enumerated-pairs
        measure on a table with an annualizing rate; otherwise the Z-uniform grid from 0.99 to 1e-8, descending.
    """
    linked = isinstance(measure, (StratifiedAnnual, EnumeratedPairs)) and (
        math.isfinite(table.lambda_basin) or (table.realization_lambda is not None
                                              and bool(np.any(np.isfinite(table.realization_lambda)))))
    if linked:
        return grids.annual_grid_sst(1e-4, 0.5, nodes)
    return grids.aep_grid_driver(0.99, 1e-8, nodes)


def _level_grids(table: EventTable, columns: list[int], levels: Any, nodes: int, is_logarithmic: bool) -> np.ndarray:
    """Return one level grid per selected target."""
    if levels is None:
        return np.stack([default_level_grid(table, c, nodes=nodes, is_logarithmic=is_logarithmic) for c in columns])
    if isinstance(levels, Mapping):
        return np.stack([np.asarray(levels[table.targets[c]], dtype=np.float64) for c in columns])
    array = np.asarray(levels, dtype=np.float64)
    if array.ndim == 1:
        return np.repeat(array[None, :], len(columns), axis=0)
    if array.shape[0] != len(columns):
        raise ValueError(f"levels holds {array.shape[0]} grids for {len(columns)} targets.")
    return array


def _year_maxima(table: EventTable, rows: slice, column: int, years: int,
                 missing_event_policy: str) -> tuple[np.ndarray, np.ndarray]:
    """Return the year maxima and year log weights of one realization of one target."""
    year = table.year_id[rows]
    channel = table.channel[rows, column]
    if bool(np.any((year < 0) | (year >= years))):
        raise ValueError(f"Every event of an annual measure needs a year_id in [0, {years}).")
    values = np.where(channel == CHANNEL_ROUTED, table.values[rows, column], -np.inf)
    logs = np.zeros(years)
    active = channel != CHANNEL_NONE
    maxima = year_maxima(year, values, active, years)
    np.add.at(logs, year[active], table.log_weight[rows][active])
    keep = np.ones(years, dtype=bool)
    if missing_event_policy == "renormalize_within_bin":
        keep[np.unique(year[channel == CHANNEL_MISSING])] = False
    return maxima[keep], logs[keep]


def assemble(table: EventTable, measure: StratifiedAnnual | AnnualMaximum | PoissonEvents | EnumeratedPairs | WaterYearCells, *, levels: Any = None,
             aeps: Any = None, targets: Sequence[str | int] | None = None, level_nodes: int = 100,
             aep_nodes: int = 100, missing_event_policy: str = "renormalize_within_bin",
             realization_weights: Any = None, band_percentiles: Sequence[float] = ()) -> CurveResult:
    """Assemble every realization of every target with a measure.

    Parameters
    ----------
    table : EventTable
        The joined events.
    measure : StratifiedAnnual, AnnualMaximum, PoissonEvents, EnumeratedPairs or WaterYearCells
        The sampling measure. Saved cell layouts require WaterYearCells with the recorded design.
    levels : array_like or collections.abc.Mapping, optional
        One shared level grid, one grid per target (rows, or target id to grid); defaults to
        ``default_level_grid``.
    aeps : array_like, optional
        The AEP grid; defaults to ``default_aep_grid``.
    targets : collections.abc.Sequence of str or int, optional
        The targets to assemble; default every target.
    level_nodes, aep_nodes : int, default 100
        The node counts of default grids.
    missing_event_policy : {"renormalize_within_bin", "treat_as_non_exceeding"}, optional
        The annual measures' treatment of missing values (the stratified measure carries its own; the enumerated
        measure refuses missing values). Checked at entry whatever the measure.
    realization_weights : array_like, optional
        One weight per realization for the full-uncertainty summaries (posterior row weights): the mean AEP,
        the bands and the expected-probability level are all weighted by them.
    band_percentiles : collections.abc.Sequence of float, optional
        Extra full-uncertainty band levels in [0, 1], beside ``p05`` to ``p95``: the summaries gain
        ``percentile_<k>`` (the level at each AEP node, the same weighted percentile as the fixed bands). The
        results table keeps its fixed columns; ``traces.write_realization_curves`` writes every band. Refused in a
        single pass.

    Returns
    -------
    CurveResult
        The curves.

    Raises
    ------
    ValueError
        If the table holds no events, ``missing_event_policy`` is unknown,
        a ``PointEstimate`` or ``Predictive`` table holds more than one
        realization, ``realization_weights`` are not one finite, non-negative value per realization with a positive weight on a realization that has a level curve, a ``Predictive`` table whose events carry ``ku_group`` or ``event_lambda`` is read with
        ``EnumeratedPairs`` (the mixture of conditional annual curves is offered for ``StratifiedAnnual`` only; the
        annual-maximum and Poisson-events measures read synthetic years and use no rate), a stratified event outside every stratum enters a bin, the annual measure finds no synthetic
        years, the grids do not match the targets, or fixed-quota rows (stratum contributions) are read as synthetic
        years or IID events (``AnnualMaximum``, ``PoissonEvents``), ``fixed-quota-annual`` rows otherwise than by
        ``StratifiedAnnual`` or ``WaterYearCells(count_law="annual")`` without an annualizing rate, or a
        ``WaterYearCells`` measure reads another pseudo-year count than the recipe's cell layout.

    Warns
    -----
    UserWarning
        If a ``WaterYearCells`` measure gives a rate other than the recipe's without ``allow_rate_override=True``.

    Notes
    -----
    ``fixed-quota-annual`` rows are annual maxima drawn in strata of the annual non-exceedance: their weights
    integrate the annual curve directly, ``AEP(x) = sum_i w_i 1(v_i > x)``, so ``StratifiedAnnual`` reads them by the
    identity link (``EventTable.from_recipe`` carries no rate for the scope); laid over water-year cells, they are
    read by ``WaterYearCells(count_law="annual")``.
    """
    if len(table.realizations) == 0:
        raise ValueError("The event table holds no events, so it has no realization to assemble.")
    if band_percentiles and table.mode != "FullUncertainty":
        raise ValueError("band_percentiles summarize realizations; a single pass has none (its curve is the only one).")
    if missing_event_policy not in survival.MISSING_EVENT_POLICIES:
        raise ValueError(f"missing_event_policy must be one of {survival.MISSING_EVENT_POLICIES}; got "
                         f"{missing_event_policy!r}.")
    if table.weight_scope.startswith("fixed-quota") and isinstance(measure, (AnnualMaximum, PoissonEvents)):
        raise ValueError(f"measure {measure.name!r} reads synthetic years of equal or likelihood weight; the "
                         f"{table.weight_scope!r} rows are stratum contributions, read by StratifiedAnnual.")
    cells_annual = isinstance(measure, WaterYearCells) and measure.count_law == "annual"
    if table.weight_scope == "fixed-quota-annual" and (
            not (isinstance(measure, StratifiedAnnual) or cells_annual) or math.isfinite(table.lambda_basin)
            or (table.realization_lambda is not None and bool(np.any(np.isfinite(table.realization_lambda))))):
        raise ValueError("fixed-quota-annual rows integrate the annual curve directly: read them with "
                         "StratifiedAnnual, or WaterYearCells(count_law='annual') when laid over cells, and no "
                         "annualizing rate.")
    _validate_layout(table, measure)
    count = len(table.realizations)
    if table.mode != "FullUncertainty" and count > 1:
        raise ValueError(f"table is a {table.mode} pass and holds {count} realizations; a single pass holds one "
                         f"(realization ensembles belong to FullUncertainty tables).")
    if isinstance(measure, WaterYearCells) and table.mode != "PointEstimate":
        raise ValueError(f"The water-year cell measure reads a single PointEstimate pass; the table is {table.mode}.")
    columns = [table.target_column(t) for t in (targets if targets is not None else table.targets)]
    is_log = getattr(measure, "is_logarithmic", False)
    level_grids = _level_grids(table, columns, levels, level_nodes, is_log)
    aep_grid = np.asarray(aeps, dtype=np.float64) if aeps is not None else default_aep_grid(table, measure,
                                                                                           nodes=aep_nodes)
    annual = isinstance(measure, (AnnualMaximum, PoissonEvents))
    year_count = YearTable.from_table(table).years if annual else 0
    per_target: list[tuple[RealizationCurve, ...]] = []
    event_rates = table.event_lambda is not None and bool(np.any(np.isfinite(table.event_lambda)))
    mixture = table.mode == "Predictive" and isinstance(measure, StratifiedAnnual) and event_rates
    if table.mode == "Predictive" and isinstance(measure, EnumeratedPairs) and (event_rates
                                                                               or table.ku_group is not None):
        # One pooled survival annualized with one rate is not the mean of the groups' conditional annual curves.
        raise ValueError(f"measure {measure.name!r} cannot read a Predictive pass whose events carry knowledge "
                         f"groups or their own annualizing rates; the ku_group mixture is read by the stratified "
                         f"measure only.")
    for j, column in enumerate(columns):
        curves = []
        if mixture:
            per_target.append((predictive_mixture(table, measure, column, level_grids[j], aep_grid),))
            continue
        for r in table.realizations.tolist():
            rows = table.realization_rows(r)
            if isinstance(measure, StratifiedAnnual):
                channel = table.channel[rows, column]
                strata = table.stratum_id[rows]
                if bool(np.any((strata < 0) & (channel != CHANNEL_SKIPPED_MASS) & (channel != CHANNEL_NONE))):
                    raise ValueError("The stratified measure needs a stratum for every event that enters a stratum.")
                values, weights = table.values[rows, column], table.weight[rows]
                event_errors = None
                if table.parent_weight is not None and measure.standard_errors and measure.weighted_errors:
                    event_errors = survival._parent_standard_errors(
                        values, weights, table.parent_weight[rows], strata, channel, level_grids[j],
                        measure.missing_event_policy)
                prepared = measure.prepare(values, weights, strata, channel)
                curves.append(measure.read(prepared, level_grids[j], aep_grid, table.realization_rate(r),
                                           event_errors=event_errors))
            elif isinstance(measure, WaterYearCells):
                curves.append(_cell_curve(table, measure, rows, column, level_grids[j], aep_grid, r))
            elif isinstance(measure, EnumeratedPairs):
                channel = table.channel[rows, column]
                if bool(np.any(channel == CHANNEL_MISSING)):
                    raise ValueError("The enumerated measure needs every pair's response; a cell is missing.")
                active = channel != CHANNEL_NONE
                values = np.where(channel == CHANNEL_ROUTED, table.values[rows, column], 0.0)
                curves.append(measure.curve(values[active], table.weight[rows][active], table.realization_rate(r),
                                            level_grids[j], aep_grid))
            else:
                maxima, logs = _year_maxima(table, rows, column, year_count, missing_event_policy)
                if isinstance(measure, PoissonEvents):
                    curves.append(measure.curve(maxima, logs, level_grids[j], aep_grid))
                else:
                    curves.append(measure.curve(maxima, level_grids[j], aep_grid, year_log_weights=logs))
        per_target.append(tuple(curves))
    single = table.mode != "FullUncertainty"
    if not single:
        from stochastics.postprocess.uncertainty import ensemble  # noqa: PLC0415  (loaded with full uncertainty only)
        return ensemble.summarize(table, measure, tuple(table.targets[c] for c in columns), level_grids, aep_grid,
                                  tuple(per_target), weights=realization_weights, percentiles=band_percentiles)
    first = [curves[0] for curves in per_target]
    return CurveResult(
        targets=tuple(table.targets[c] for c in columns), levels=level_grids, aeps=aep_grid,
        aep_at_level=np.stack([c.aep_at_level for c in first]),
        standard_error=np.stack([c.standard_error for c in first]),
        ess_event=np.stack([c.ess_event for c in first]),
        level_at_aep=np.stack([c.level_at_aep for c in first]), flags=np.stack([c.flags for c in first]),
        unaccounted_mass=np.array([c.unaccounted_mass for c in first]),
        non_exceeding_mass=np.array([c.non_exceeding_mass for c in first]), mode=table.mode, measure=measure.name,
        realizations=tuple(per_target), provenance=_provenance(table, measure, level_grids, aep_grid),
        ess_annual=np.stack([c.ess_annual for c in first]) if first[0].ess_annual is not None else None,
        relative_plugin_correction=np.stack([c.relative_plugin_correction for c in first])
        if first[0].relative_plugin_correction is not None else None)


def _cell_curve(table: EventTable, measure: WaterYearCells, rows: slice, column: int, levels: np.ndarray,
                aeps: np.ndarray, realization: int) -> RealizationCurve:
    """Read one realization of one target with the water-year cell measure.

    Routed events keep their response, a skipped draw (a dry event) responds below every level, events of the
    ``none`` channel drop out; a missing response or skipped mass is refused, because the cell estimator has no
    policy for it.
    """
    channel = table.channel[rows, column]
    if bool(np.any((channel == CHANNEL_MISSING) | (channel == CHANNEL_SKIPPED_MASS))):
        raise ValueError("The water-year cell measure needs every event's response: an event is missing or skipped "
                         "as mass.")
    active = channel != CHANNEL_NONE
    floor = float(levels.min()) - 1.0
    values = np.where(channel == CHANNEL_SKIPPED_DRAW, floor, table.values[rows, column])[active]
    cells = table.year_id[rows][active]
    count = table.synthetic_years if table.synthetic_years else int(cells.max()) + 1
    if bool(np.any(cells < 0)):
        raise ValueError("The water-year cell measure needs every event in a pseudo-year (lay_cells).")
    if table.weight_scope.startswith("fixed-quota"):
        measure = measure._with_design_masses(table.stratum_id[rows][active], table.stratum_mass[rows][active])
    return measure.curve(values, table.weight[rows][active], table.log_weight[rows][active],
                         table.stratum_id[rows][active], cells, int(count), levels, aeps,
                         table.realization_rate(realization),
                         raw_weights=None if table.raw_weight is None else table.raw_weight[rows][active],
                         weight_scope=table.weight_scope)


def _provenance(table: EventTable, measure: Any, level_grids: np.ndarray, aep_grid: np.ndarray) -> dict[str, Any]:
    """Return the estimator identity of an assembly."""
    record: dict[str, Any] = {
        "measure": measure.name, "exceedance": "strict", "mode": table.mode,
        "inversion": getattr(measure, "inversion", "interpolated"),
        "level_grid_sha256": [grids.grid_sha256(g) for g in level_grids],
        "aep_grid_sha256": grids.grid_sha256(aep_grid), "recipe_fingerprint": table.recipe_fingerprint,
    }
    if isinstance(measure, StratifiedAnnual):
        record["missing_event_policy"] = measure.missing_event_policy
        record["normalization"] = table.normalization
        if table.parent_weight is not None and measure.weighted_errors:
            record["standard_errors"] = "parent-ratio-linearized"
        elif measure.weighted_errors == "self-normalized":
            record["standard_errors"] = "stratum-ratio-linearized"
        elif measure.weighted_errors:
            record["standard_errors"] = "stratum-sample-variance"
    if isinstance(measure, AnnualMaximum):
        record["positions"] = measure.positions
        record["normalization"] = measure.normalization
    if isinstance(measure, PoissonEvents):
        record["normalization"] = measure.normalization
    if isinstance(measure, EnumeratedPairs):
        record["exceedance"] = measure.convention
    if isinstance(measure, WaterYearCells):
        record["count_law"] = measure.count_law
        record["pseudo_years"] = measure.pseudo_years
        record["normalization"] = measure.normalization
        if measure.count_law == "poisson":
            record["cell_rate"] = float(measure.rate if measure.rate is not None else table.lambda_basin)
        if measure.stratum_masses is not None:
            record["stratum_masses"] = json.dumps([float(x) for x in measure.stratum_masses], separators=(",", ":"))
    return record


def predictive_mixture(table: EventTable, measure: StratifiedAnnual, column: int, levels: Any,
                       aeps: Any) -> RealizationCurve:
    """Read a ``Predictive`` pass whose events carry their own annualizing rates: the mean of conditional curves.

    Events are grouped by their ``ku_group`` (in order of first appearance), the knowledge-uncertainty draw the
    recipe assigned them; a table carrying event rates without groups is refused, since grouping by the float
    value of the rate merges distinct draws that share a rate (a uniform-exposure catalog bootstrap's replicates
    all have rate scale exactly 1) and splits per-event draws into one-event groups. Each group's events, their weights
    renormalized to the group's total, form a conditional survival function annualized with the group's own rate;
    the annual AEP at a level is the mass-weighted mean of the groups' annual AEPs, summed sequentially in group
    order (never the pooled survival annualized with one rate). The level at an AEP inverts that mixture in Z
    space between the pooled support values, at the mixture's cumulative-inclusive annual positions.

    Parameters
    ----------
    table : EventTable
        A ``Predictive`` table with ``event_lambda``.
    measure : StratifiedAnnual
        The stratified measure.
    column : int
        The target column.
    levels : array_like
        The level grid.
    aeps : array_like
        The annual AEP grid.

    Returns
    -------
    stochastics.postprocess.measures.RealizationCurve
        The mixture curve (standard errors combine the groups' as independent: ``sqrt(sum (W_g/W)^2 SE_g^2)``).

    Raises
    ------
    ValueError
        If an event's rate is not finite and non-negative, the table carries no ``ku_group``, or the events of
        one group carry different rates. A group of rate 0 (it carries no events) reads AEP 0 and counts among
        the groups at the mean mass of the others.
    """
    rates = np.asarray(table.event_lambda, dtype=np.float64)
    if not bool(np.all(np.isfinite(rates) & (rates >= 0.0))):
        raise ValueError("Every event of a Predictive pass needs a finite, non-negative annualizing rate.")
    if table.ku_group is None:
        raise ValueError("A Predictive pass with event annualizing rates needs the ku_group of every event; "
                         "grouping by the value of the rate is refused.")
    level_grid = np.asarray(levels, dtype=np.float64)
    aep_grid = np.asarray(aeps, dtype=np.float64)
    _, first, group_of = np.unique(np.asarray(table.ku_group, dtype=np.int64), return_index=True,
                                   return_inverse=True)
    group_of = group_of.ravel()
    if bool(np.any(rates != rates[first][group_of])):
        raise ValueError("The events of one ku_group must share one annualizing rate.")
    order = np.argsort(first, kind="stable")
    weights = table.weight
    # A zero-rate group (a catalog replicate that drew no storm-bearing year) carries no events and reads AEP 0;
    # it still counts among the groups, at the mean mass of the others (the balanced groups share equally).
    zero_rate = rates[first] == 0.0
    present = int(np.count_nonzero(~zero_rate))
    total = float(weights[rates > 0.0].sum()) * (first.size / present) if present else 0.0
    values = table.values[:, column]
    channel = table.channel[:, column]
    routed_values = values[np.isfinite(values) & (channel == CHANNEL_ROUTED)]
    support = np.unique(routed_values)[::-1]
    below = np.array([math.nextafter(v, -math.inf) for v in support])
    aep = np.zeros(level_grid.size)
    variance = np.zeros(level_grid.size)
    positions = np.zeros(support.size)
    unaccounted = non_exceeding = 0.0
    for g in order.tolist():
        rows = group_of == g
        mass = float(weights[rows].sum())
        rate = float(rates[rows][0])
        if mass <= 0.0 or rate == 0.0:
            continue
        prepared = measure.prepare(values[rows], weights[rows] / mass, table.stratum_id[rows], channel[rows])
        share = mass / total
        unaccounted += share * prepared.unaccounted_mass
        non_exceeding += share * prepared.non_exceeding_mass
        s = survival.exceedance_at(prepared, level_grid)
        aep += share * annualize(s, rate, measure.arrivals)
        se = survival.standard_errors_at(prepared, level_grid, measure.weighted_errors) \
            if measure.standard_errors \
            else np.full(level_grid.size, math.nan)
        variance += (share * annualize_standard_error(s, se, rate, measure.arrivals)) ** 2
        if support.size:
            positions += share * annualize(survival.exceedance_at(prepared, below), rate, measure.arrivals)
    level = np.full(aep_grid.size, math.nan)
    if support.size >= 2:
        table_pairs = OrderedPairedData(support, np.minimum(positions, 1.0 - 1e-16), strict_x=False,
                                        x_order=SortOrder.DESCENDING, strict_y=False, y_order=SortOrder.ASCENDING)
        level = np.asarray(table_pairs.get_x_from_y(aep_grid, x_transform=Transform.LOGARITHMIC if measure.is_logarithmic
                                                    else Transform.NONE, y_transform=Transform.NORMAL_Z), dtype=np.float64)
    flags = np.zeros(aep_grid.size, dtype=np.int32)
    if support.size >= 2:
        flags[aep_grid > positions[-1]] |= 1
        flags[aep_grid <= positions[0]] |= 2
    return RealizationCurve(levels=level_grid, aeps=aep_grid, aep_at_level=aep, standard_error=np.sqrt(variance),
                            ess_event=np.full(level_grid.size, math.nan), level_at_aep=level, flags=flags,
                            unaccounted_mass=unaccounted, non_exceeding_mass=non_exceeding, query=aep_grid)
