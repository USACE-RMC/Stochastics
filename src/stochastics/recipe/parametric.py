"""Rainfall-frequency curves of a parametric storm-transposition recipe, by scale, without a runoff model.

``parametric_rainfall_curves`` generates the recipe of a ``ParametricTranspositionDesign`` in one of the two annual
layouts (``stochastics.recipe.sst``): ``annual``, strata of the annual non-exceedance (``fixed-quota-annual``,
``generate_sst_fixed_quota``), or ``poisson``, the design's events over Poisson synthetic years (``iid-event``,
``generate_sst_poisson_years``). Every routed row's scaled hyetographs are read at the parent's critical duration
on each scale: the basin, whose value is the row's ``basin_average_depth`` (the design's critical-duration maximum of
the scaled basin-average hyetograph), and every sub-basin mask of the kernels, whose value is the critical-duration
maximum (``stochastics.transposition.patterns.find_peak``) of the scaled sub-basin hyetograph the design writes. The
curves are assembled by ``stochastics.postprocess`` under the recipe's own scope: ``StratifiedAnnual`` by the identity
link for annual strata (``AEP(x) = sum_i w_i 1(v_i > x)``, stratified standard errors: binomial with nominal pattern
proposals, the strata's sample variance under a pattern-depth tilt, whose rows carry unequal weights), ``PoissonEvents``
for Poisson years (the fraction of synthetic years whose largest event exceeds ``x``, binomial standard errors). The
standard error of each level at an AEP inverts the curve's one-standard-error interval
(``stochastics.postprocess.survival.level_standard_errors_at``).

The result also reports the scale factors (multipliers, ``target / depth``) the parent asks of the catalog's
patterns by AEP band (median, 90th and 99th percentiles, maximum, and the share of the band's rows whose magnitude
lies above the deepest pair), and the share of the parent's event rate whose magnitude lies above the deepest
(storm, placement) pair of the catalog, the part of the curve no observed pattern reached without scaling up. The
scale factors are a diagnostic, never graded: scaling is unbounded under either pattern pairing, and above the deepest
pair every pattern is scaled past the catalog by construction. This is the rainfall check a parametric study
runs before routing: the basin curve must reproduce the parent, and the sub-basin curves show what the parent's
basin-average magnitudes imply where the runoff model reads its forcing.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from stochastics.postprocess import measures, survival
from stochastics.postprocess.assemble import CurveResult, assemble
from stochastics.postprocess.survival import CHANNEL_ROUTED, CHANNEL_SKIPPED_DRAW
from stochastics.postprocess.table import EventTable
from stochastics.recipe.model import GridDeclaration, Recipe
from stochastics.recipe.schema import EventStatus
from stochastics.recipe.sst import generate_sst_fixed_quota, generate_sst_poisson_years
from stochastics.transposition.designs import ParametricTranspositionDesign
from stochastics.transposition.kernels import ResponseKernels
from stochastics.transposition.patterns import find_peak

__all__ = ["PARAMETRIC_SCOPES", "ParametricRainfallCurves", "parametric_rainfall_curves"]

PARAMETRIC_SCOPES: tuple[str, ...] = ("annual", "poisson")
"""The annual layouts of a parametric recipe: strata of the annual non-exceedance, or Poisson synthetic years."""


@dataclass(frozen=True, eq=False)
class ParametricRainfallCurves:
    """The rainfall-frequency curves of a parametric recipe on every scale, with the scaling it asked for.

    Parameters
    ----------
    recipe : stochastics.recipe.Recipe
        The generated recipe.
    scope : str
        ``annual`` or ``poisson``.
    scales : tuple of str
        The scales: ``basin``, then one name per sub-basin mask.
    values : numpy.ndarray
        Shape ``(rows, scales)``: each routed row's critical-duration maximum on each scale; NaN for a row that is
        not routed (an empty year).
    curves : stochastics.postprocess.assemble.CurveResult
        The assembled curves, one target per scale.
    event_aep : numpy.ndarray
        The annual exceedance probability of each row's parent magnitude (its target): ``1 - F`` for annual strata,
        ``1 - exp(-lambda S(target))`` for a parent event of the Poisson years; NaN for a row the parent did not
        draw (an empty year, or a catalog event below the threshold).
    level_standard_error : numpy.ndarray
        Shape ``(scales, aeps)``: the Monte Carlo standard error of each ``level_at_aep``, the curve's
        one-standard-error interval at that AEP inverted through the curve (NaN where no level is read).
    deepest_pair_depth : float
        The deepest critical-duration basin-average depth among the catalog's (storm, placement) pairs.
    rate_share_above_deepest_pair : float
        The share of the parent's event rate above ``deepest_pair_depth``, the parent's event survival there.
    annual_probability_above_deepest_pair : float
        The annual probability of a parent event above ``deepest_pair_depth``, ``1 - exp(-lambda S)``.
    sampled_share_above_deepest_pair : float
        The weighted share of the parent's sampled rows whose target lies above ``deepest_pair_depth``.
    """

    recipe: Recipe
    scope: str
    scales: tuple[str, ...]
    values: np.ndarray
    curves: CurveResult
    event_aep: np.ndarray
    level_standard_error: np.ndarray
    deepest_pair_depth: float
    rate_share_above_deepest_pair: float
    annual_probability_above_deepest_pair: float
    sampled_share_above_deepest_pair: float

    @property
    def aeps(self) -> np.ndarray:
        """The AEP grid of ``level_at_aep``."""
        return self.curves.aeps

    @property
    def levels(self) -> np.ndarray:
        """The level grids of ``aep_at_level``, one row per scale."""
        return self.curves.levels

    @property
    def aep_at_level(self) -> np.ndarray:
        """The annual exceedance probability at each level, one row per scale."""
        return self.curves.aep_at_level

    @property
    def standard_error(self) -> np.ndarray:
        """The Monte Carlo standard error of ``aep_at_level``: stratified for annual strata, binomial for years."""
        return self.curves.standard_error

    @property
    def level_at_aep(self) -> np.ndarray:
        """The depth at each AEP of the grid, one row per scale."""
        return self.curves.level_at_aep

    def scale_factors(self, edges: Sequence[float] | None = None) -> list[dict[str, Any]]:
        """Summarize the multipliers of the parent's rows by the AEP of their magnitude.

        Parameters
        ----------
        edges : sequence of float, optional
            Descending AEP edges of the bins; default the curves' AEP grid in descending order. A bin holds the rows
            with ``edges[j + 1] < event_aep <= edges[j]``.

        Returns
        -------
        list of dict
            One record per bin: ``aep_upper``, ``aep_lower``, ``rows``, the ``median``, ``p90``, ``p99`` and
            ``maximum`` multiplier (``numpy.percentile``, linear), and ``share_beyond_deepest_pair``, the fraction of
            the bin's rows whose target lies above ``deepest_pair_depth`` (NaN for an empty bin).

        Raises
        ------
        ValueError
            If the edges are not strictly descending probabilities.
        """
        grid = np.sort(np.asarray(self.aeps if edges is None else edges, dtype=np.float64))[::-1]
        if edges is not None and not np.array_equal(grid, np.asarray(edges, dtype=np.float64)):
            raise ValueError("edges must be strictly descending.")
        if grid.size < 2 or np.any(np.diff(grid) >= 0.0) or grid[0] > 1.0 or grid[-1] < 0.0:
            raise ValueError("edges must be at least two strictly descending probabilities.")
        aep = self.event_aep
        events = self.recipe.events()
        multipliers = np.asarray(events["multiplier"], dtype=np.float64)
        beyond = np.asarray(events["target"], dtype=np.float64) > self.deepest_pair_depth
        out = []
        for upper, lower in zip(grid[:-1].tolist(), grid[1:].tolist(), strict=True):
            here = (aep <= upper) & (aep > lower)
            chosen = multipliers[here]
            if chosen.size:
                median, p90, p99 = (float(v) for v in np.percentile(chosen, [50.0, 90.0, 99.0]))
                summary = {"median": median, "p90": p90, "p99": p99, "maximum": float(chosen.max()),
                           "share_beyond_deepest_pair": float(beyond[here].mean())}
            else:
                summary = dict.fromkeys(("median", "p90", "p99", "maximum", "share_beyond_deepest_pair"), math.nan)
            out.append({"aep_upper": upper, "aep_lower": lower, "rows": int(chosen.size), **summary})
        return out


def _sub_basin_peak(design: ParametricTranspositionDesign, kernels: ResponseKernels, storm: int, placement: int,
                    sub_basin: int, multiplier: float, duration: float) -> float:
    """Return the critical-duration maximum of one row's scaled sub-basin hyetograph."""
    record = kernels.catalog.storms[storm]
    step = float(record.step_hours)
    length = max(int(record.steps), math.ceil(duration / step - 1e-9))
    buffer = np.zeros(length)
    design.write_hyetograph(kernels, storm, placement, sub_basin, multiplier, buffer)
    return float(find_peak(buffer, step, duration)[0])


def parametric_rainfall_curves(design: ParametricTranspositionDesign, catalog: Any, kernels: ResponseKernels, *,
                               grid: GridDeclaration, scope: str, master_seed: int,
                               events_per_stratum: int | None = None, years: int | None = None,
                               below_threshold: str = "empirical", storm_rate: float | None = None,
                               aeps: Sequence[float] | None = None,
                               levels: Sequence[float] | Mapping[str, Sequence[float]] | None = None,
                               sub_basin_names: Sequence[str] | None = None) -> ParametricRainfallCurves:
    """Generate a parametric recipe and read its rainfall-frequency curve on the basin and every sub-basin.

    Parameters
    ----------
    design : stochastics.transposition.designs.ParametricTranspositionDesign
        The design (with a magnitude stratification for ``annual``).
    catalog : stochastics.catalog.StormCatalog
        The bound catalog (for a peaks-over-threshold parent, the one re-rated to its rate).
    kernels : stochastics.transposition.kernels.ResponseKernels
        Prepared kernels of that catalog, with the sub-basin masks to read.
    grid : stochastics.recipe.GridDeclaration
        The model grid; its critical duration is the parent's, at which every scale is read.
    scope : str
        ``annual`` (``fixed-quota-annual`` strata) or ``poisson`` (Poisson synthetic years).
    master_seed : int
        The run's master seed.
    events_per_stratum : int, optional
        The rows per stratum of ``annual`` (required there).
    years : int, optional
        The synthetic years of ``poisson`` (required there).
    below_threshold : str, default 'empirical'
        The rule below the parent's threshold (``stochastics.recipe.sst.BELOW_THRESHOLD_RULES``; ``scale`` for
        ``annual`` only).
    storm_rate : float, optional
        The catalog's storm rate of the ``empirical`` rule (default the bound catalog's operative rate; required for a
        catalog re-rated to a peaks-over-threshold parent's rate).
    aeps : sequence of float, optional
        The AEP grid of ``level_at_aep``; default the post-processor's.
    levels : sequence of float or mapping, optional
        One level grid for every scale, or one per scale name; default the post-processor's.
    sub_basin_names : sequence of str, optional
        One name per sub-basin mask; default ``sub-basin 0``, ``sub-basin 1``, ...

    Returns
    -------
    ParametricRainfallCurves
        The recipe, the per-scale values and curves, the scale factors and the shares above the deepest pair.

    Raises
    ------
    TypeError
        If ``design`` is not a ``ParametricTranspositionDesign``.
    ValueError
        If the scope is unknown, its count is missing or the other scope's is given, the sub-basin names do not
        match the masks, or a generator refuses its arguments.
    """
    if not isinstance(design, ParametricTranspositionDesign):
        raise TypeError(f"design must be a ParametricTranspositionDesign; got {type(design).__name__}.")
    if scope not in PARAMETRIC_SCOPES:
        raise ValueError(f"scope must be one of {PARAMETRIC_SCOPES}; got {scope!r}.")
    if scope == "annual":
        if events_per_stratum is None or years is not None:
            raise ValueError("scope 'annual' takes events_per_stratum (rows per stratum) and no years.")
        recipe = generate_sst_fixed_quota(design, catalog, kernels, grid=grid, events_per_stratum=events_per_stratum,
                                          master_seed=master_seed, weight_scope="fixed-quota-annual",
                                          below_threshold=below_threshold, storm_rate=storm_rate)
    else:
        if years is None or events_per_stratum is not None:
            raise ValueError("scope 'poisson' takes years (synthetic years) and no events_per_stratum.")
        recipe = generate_sst_poisson_years(design, catalog, kernels, grid=grid, years=years, master_seed=master_seed,
                                            below_threshold=below_threshold, storm_rate=storm_rate)
    masks = len(kernels.sub_basin_masks)
    names = (tuple(f"sub-basin {j}" for j in range(masks)) if sub_basin_names is None
             else tuple(str(name) for name in sub_basin_names))
    if len(names) != masks:
        raise ValueError(f"sub_basin_names must name the {masks} sub-basin masks; got {len(names)} names.")
    scales = ("basin",) + names
    work = design.clone()
    work.prepare(catalog, kernels)
    events = recipe.events()
    status = np.asarray(events["status"])
    routed = status == EventStatus.ROUTE
    storms = np.asarray(events["storm_index"])
    placements = np.asarray(events["placement_index"])
    multipliers = np.asarray(events["multiplier"], dtype=np.float64)
    duration = float(grid.critical_duration_hours)
    values = np.full((status.size, len(scales)), np.nan)
    values[routed, 0] = np.asarray(events["basin_average_depth"], dtype=np.float64)[routed]
    # Rows are read storm by storm (a stable sort keeps the row order within a storm), so an on-demand catalog decodes
    # each storm's block once rather than once per row; every value is the row's own, independent of the order.
    rows = np.flatnonzero(routed)
    for i in rows[np.argsort(storms[rows], kind="stable")].tolist():
        for j in range(masks):
            values[i, j + 1] = _sub_basin_peak(work, kernels, int(storms[i]), int(placements[i]), j,
                                               float(multipliers[i]), duration)
    m = recipe.manifest
    annual = m.weight_scope == "fixed-quota-annual"
    weights = np.asarray(events["weight"], dtype=np.float64)
    table = EventTable.from_arrays(values, weights, targets=scales,
                                   channel=np.where(routed, CHANNEL_ROUTED, CHANNEL_SKIPPED_DRAW),
                                   stratum_id=np.asarray(events["stratum_id"]),
                                   log_weight=np.asarray(events["log_weight"], dtype=np.float64),
                                   year_id=np.asarray(events["year_id"]), design=m.design, mode=m.mode,
                                   weight_scope=m.weight_scope, normalization=m.normalization,
                                   synthetic_years=m.counts.synthetic_years)
    # A pattern-depth tilt gives each row of a parent stratum its own pattern likelihood ratio, so the stratum's
    # variance is its rows' sample variance; with nominal proposals the rows weigh alike and the binomial form holds.
    weighted = annual and work.parent_sampler.pattern_depth_exponent != 0.0
    measure = measures.StratifiedAnnual(weighted_errors=weighted) if annual else measures.PoissonEvents()
    curves = assemble(table, measure, levels=levels, aeps=aeps)
    # The Poisson years' kernel holds one row per year in one stratum: its sample-variance form is the binomial (or,
    # under event likelihood ratios, the ordinary importance-sampling) error of the curve.
    level_errors = np.array([survival.level_standard_errors_at(curve[0].prepared, curves.aeps,
                                                               weighted=weighted or not annual)
                             for curve in curves.realizations])
    parent = work.sampler.parent
    targets = np.asarray(events["target"], dtype=np.float64)
    if annual:
        # A year below exp(-lambda) holds no parent event: under the empirical rule its row is a catalog pair.
        nonexceedance = np.asarray(events["nonexceedance"], dtype=np.float64)
        drawn = routed & ((nonexceedance > math.exp(-parent.arrival_rate)) | (below_threshold == "scale"))
        event_aep = np.where(drawn, 1.0 - nonexceedance, np.nan)
    else:
        # A catalog event below the threshold carries stratum -1.
        drawn = routed & (np.asarray(events["stratum_id"]) >= 0)
        event_aep = np.array([-math.expm1(-parent.arrival_rate * parent.survival(float(x))) if d else math.nan
                              for x, d in zip(targets.tolist(), drawn.tolist(), strict=True)])
    table = work.sampler.depth_table
    deepest = table.pair_peak(int(np.argmax(table.depths)))[0]
    share = parent.survival(deepest)
    above = drawn & (targets > deepest)
    sampled = math.fsum(weights[above].tolist()) / math.fsum(weights[drawn].tolist()) if drawn.any() else math.nan
    return ParametricRainfallCurves(recipe, scope, scales, values, curves, event_aep, level_errors, deepest, share,
                                    -math.expm1(-parent.arrival_rate * share), sampled)
