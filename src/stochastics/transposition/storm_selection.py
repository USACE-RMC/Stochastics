"""Automatic selection of significant, diverse historic storms against the catalog's own climatology.

Choosing a handful of historic storms to route (five for the dam screening tool) by depth rank alone tends to
pick near-copies: storms of the same season, length and position over the basin. This module chooses them in two
stages and reports why each storm was chosen:

1. **Significance.** A storm is significant when its basin-average depth at the critical duration exceeds the
   10-year (AEP 0.1) depth of the storm record's own annual-maximum series of basin-average critical-duration
   depths (``significance_threshold``). The default estimate is empirical: the 1 - AEP quantile of the annual
   maxima interpolated between order statistics at Weibull plotting positions i/(n + 1) (Hyndman-Fan type 6,
   RMC.Numerics ``Statistics.Percentile``), which assumes no distribution and stays inside the sample whenever
   n >= T - 1 years. The option ``method="gev_lmoments"`` fits a GEV by L-moments (Hosking 1990; RMC.Numerics)
   and reads its quantile, smoother for short records but dependent on the fitted shape. NOAA Atlas 14 is not
   used: it does not cover every basin, and the record's own climatology keeps the threshold consistent with the
   storms being judged.
2. **Diversity.** Among the significant storms, the selection is greedy max-min (farthest-point) over three
   normalized storm attributes: the wet-period length (log hours), the depth-weighted storm centroid relative to
   the basin centroid (in basin equivalent radii), and the month (circular). The deepest significant storm is
   chosen first; each next storm is the one whose smallest combined distance to the storms already chosen is
   largest. When fewer storms are significant than requested, the rest are filled by depth rank and flagged.

A record shorter than ``minimum_record_years`` (20 by default) adds a warning: the 10-year depth of a short
record is poorly determined. The result's ``to_dict`` gives every number the screening tool displays.

The catalog adapter (``select_historic_storms``) reads storms through prepared ``ResponseKernels`` at their native
location only: no storm is transposed, the candidates are the storms that fell over the basin, and the
climatology is the annual maxima of those same at-site depths, so the significance test is like for like. The
core functions take plain arrays, so a fixed-basin AORC scan feeds them too (``basin_scan_annual_maxima``).

References
----------
- Hosking, J.R.M. (1990). L-moments: analysis and estimation of distributions using linear combinations of order
  statistics. Journal of the Royal Statistical Society, Series B 52(1), 105-124.
  doi:10.1111/j.2517-6161.1990.tb01775.x.
- Hyndman, R.J., Fan, Y. (1996). Sample quantiles in statistical packages. The American Statistician 50(4),
  361-365. doi:10.1080/00031305.1996.10473566.
- Makkonen, L. (2006). Plotting positions in extreme value analysis. Journal of Applied Meteorology and
  Climatology 45(2), 334-340. doi:10.1175/JAM2349.1.
- Gonzalez, T.F. (1985). Clustering to minimize the maximum intercluster distance. Theoretical Computer Science
  38, 293-306. doi:10.1016/0304-3975(85)90224-5.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any

import numpy as np

__all__ = [
    "SIGNIFICANCE_METHODS",
    "SelectedStorm",
    "SignificanceThreshold",
    "StormCandidate",
    "StormSelectionResult",
    "basin_scan_annual_maxima",
    "catalog_annual_maxima",
    "catalog_storm_candidates",
    "select_diverse_storms",
    "select_historic_storms",
    "significance_threshold",
]

SIGNIFICANCE_METHODS: tuple[str, ...] = ("empirical", "gev_lmoments")
"""The estimators of the significance depth: Weibull plotting-position quantile, or GEV by L-moments."""


@dataclass(frozen=True)
class StormCandidate:
    """One storm offered for selection, with the attributes the selection scores.

    Parameters
    ----------
    storm_id : int
        The storm's identifier (its catalog index for catalog storms).
    depth : float
        The basin-average depth at the critical duration, in the climatology's units.
    wet_hours : float
        The wet-period length in hours (positive).
    centroid_offset : tuple of float
        The depth-weighted storm centroid minus the basin centroid, ``(east, north)``, in basin equivalent radii.
    month : int
        The storm's calendar month, 1 to 12.
    placement_index : int, default -1
        The placement the storm is read at (catalog storms), or -1.
    label : str, default ""
        A display label, such as the storm date.
    """

    storm_id: int
    depth: float
    wet_hours: float
    centroid_offset: tuple[float, float]
    month: int
    placement_index: int = -1
    label: str = ""

    def __post_init__(self) -> None:
        if not math.isfinite(self.depth) or self.depth < 0.0:
            raise ValueError(f"Storm {self.storm_id}: depth must be finite and nonnegative; got {self.depth!r}.")
        if not math.isfinite(self.wet_hours) or self.wet_hours <= 0.0:
            raise ValueError(f"Storm {self.storm_id}: wet_hours must be positive and finite; got {self.wet_hours!r}.")
        offset = tuple(float(v) for v in self.centroid_offset)
        if len(offset) != 2 or not all(math.isfinite(v) for v in offset):
            raise ValueError(f"Storm {self.storm_id}: centroid_offset must be two finite numbers.")
        if int(self.month) != self.month or not 1 <= int(self.month) <= 12:
            raise ValueError(f"Storm {self.storm_id}: month must be 1 to 12; got {self.month!r}.")
        object.__setattr__(self, "centroid_offset", offset)
        object.__setattr__(self, "month", int(self.month))


@dataclass(frozen=True, eq=False)
class SignificanceThreshold:
    """The depth a storm must exceed to be significant, and how it was estimated.

    Parameters
    ----------
    return_period : float
        The return period in years (10 by default).
    depth : float
        The threshold depth, in the climatology's units.
    method : str
        ``"empirical"`` or ``"gev_lmoments"``.
    annual_maxima : numpy.ndarray
        The annual maxima the estimate used (zero-filled years included).
    record_years : float
        The record length in years.
    zero_years : int
        Years of the record with no storm, entered as zero depth.
    details : mapping
        Method details: the plotting position or the fitted GEV parameters, and any notes.
    """

    return_period: float
    depth: float
    method: str
    annual_maxima: np.ndarray
    record_years: float
    zero_years: int
    details: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class SelectedStorm:
    """One chosen storm and the reasons it was chosen.

    Parameters
    ----------
    candidate : StormCandidate
        The storm.
    order : int
        Its position in the selection, 1 first.
    significant : bool
        Whether its depth exceeds the threshold.
    significance_ratio : float
        Its depth over the threshold depth.
    reason : str
        ``"deepest significant"``, ``"most diverse significant"`` or ``"filled by depth rank (not significant)"``.
    diversity_score : float
        Its smallest combined distance to the storms chosen before it (NaN for the first storm and for fill
        storms).
    components : mapping of str to float
        The duration, centroid and season distances to the nearest storm chosen before it (empty when the score
        is NaN).
    """

    candidate: StormCandidate
    order: int
    significant: bool
    significance_ratio: float
    reason: str
    diversity_score: float
    components: Mapping[str, float] = field(default_factory=dict)


@dataclass(frozen=True, eq=False)
class StormSelectionResult:
    """The selected storms, the significance threshold, and the warnings to show.

    Parameters
    ----------
    selected : tuple of SelectedStorm
        The storms in selection order.
    threshold : SignificanceThreshold
        The significance threshold.
    candidate_count : int
        The number of candidates offered.
    significant_count : int
        The number of significant candidates.
    warnings : tuple of str
        Conditions a user must see (short record, too few significant storms).
    settings : mapping
        The selection settings (count, weights, normalizations).
    """

    selected: tuple[SelectedStorm, ...]
    threshold: SignificanceThreshold
    candidate_count: int
    significant_count: int
    warnings: tuple[str, ...]
    settings: Mapping[str, Any]

    def to_dict(self) -> dict[str, Any]:
        """Return the result as a JSON-compatible dictionary for display.

        Returns
        -------
        dict
            The threshold, the counts, the warnings, the settings and one record per selected storm.
        """
        def number(value: float) -> float | None:
            return None if not math.isfinite(value) else float(value)

        return {
            "threshold": {"return_period_years": self.threshold.return_period, "depth": self.threshold.depth,
                          "method": self.threshold.method, "record_years": self.threshold.record_years,
                          "annual_maxima_count": int(self.threshold.annual_maxima.size),
                          "zero_years": self.threshold.zero_years, "details": dict(self.threshold.details)},
            "candidate_count": self.candidate_count,
            "significant_count": self.significant_count,
            "warnings": list(self.warnings),
            "settings": dict(self.settings),
            "storms": [{"order": s.order, "storm_id": s.candidate.storm_id, "label": s.candidate.label,
                        "placement_index": s.candidate.placement_index, "depth": s.candidate.depth,
                        "significant": s.significant, "significance_ratio": s.significance_ratio,
                        "reason": s.reason, "diversity_score": number(s.diversity_score),
                        "components": {k: number(v) for k, v in s.components.items()},
                        "wet_hours": s.candidate.wet_hours, "centroid_offset": list(s.candidate.centroid_offset),
                        "month": s.candidate.month} for s in self.selected],
        }


def significance_threshold(annual_maxima: Sequence[float], *, return_period: float = 10.0,
                           method: str = "empirical", record_years: float | None = None) -> SignificanceThreshold:
    """Estimate the significance depth from a record's annual maxima.

    Parameters
    ----------
    annual_maxima : array_like
        One basin-average critical-duration maximum per year of record, zero for a year with no storm.
    return_period : float, default 10
        The return period T in years; the threshold is the quantile of nonexceedance 1 - 1/T.
    method : {"empirical", "gev_lmoments"}, default "empirical"
        ``"empirical"`` interpolates the annual maxima at Weibull plotting positions (held at the largest maximum
        when n < T - 1); ``"gev_lmoments"`` fits a GEV by L-moments and needs every year positive.
    record_years : float, optional
        The record length reported; defaults to the number of annual maxima.

    Returns
    -------
    SignificanceThreshold
        The threshold and its estimate.

    Raises
    ------
    ValueError
        If the maxima are fewer than three, not finite and nonnegative, the return period is not above 1, the
        method is unknown, or a GEV fit meets a zero year.

    Examples
    --------
    >>> threshold = significance_threshold([float(v) for v in range(1, 20)])
    >>> round(threshold.depth, 12)
    18.0
    """
    from pynumerics.statistics import plotting_position_percentile  # noqa: PLC0415  (starts .NET on first use)

    values = np.array(annual_maxima, dtype=np.float64)
    if values.ndim != 1 or values.size < 3:
        raise ValueError("At least three annual maxima are required.")
    if not np.all(np.isfinite(values)) or np.any(values < 0.0):
        raise ValueError("Annual maxima must be finite and nonnegative.")
    period = float(return_period)
    if not math.isfinite(period) or period <= 1.0:
        raise ValueError(f"return_period must exceed 1 year; got {return_period!r}.")
    if method not in SIGNIFICANCE_METHODS:
        raise ValueError(f"method must be one of {SIGNIFICANCE_METHODS}; got {method!r}.")
    nonexceedance = 1.0 - 1.0 / period
    zero_years = int(np.count_nonzero(values == 0.0))
    details: dict[str, Any] = {"nonexceedance_probability": nonexceedance}
    if method == "empirical":
        depth = float(plotting_position_percentile(values, nonexceedance, kind="Weibull"))
        details["plotting_position"] = "Weibull i/(n+1) (Hyndman-Fan type 6)"
        if values.size < period - 1.0:
            details["note"] = (f"{values.size} years cannot place the {period:g}-year quantile inside the sample; "
                               "the largest annual maximum is used.")
    else:
        if zero_years:
            raise ValueError(f"{zero_years} year(s) have no storm (zero depth); a GEV fit needs every annual maximum "
                             "positive. Use method='empirical'.")
        from pynumerics.distributions import GeneralizedExtremeValue  # noqa: PLC0415

        gev = GeneralizedExtremeValue()
        gev.estimate(values, "MethodOfLinearMoments")
        depth = float(gev.inverse_cdf(nonexceedance))
        details.update({"location": float(gev.location), "scale": float(gev.scale), "shape_hosking": float(gev.shape)})
    years = float(values.size) if record_years is None else float(record_years)
    frozen = values.copy()
    frozen.flags.writeable = False
    return SignificanceThreshold(period, depth, method, frozen, years, zero_years, MappingProxyType(details))


def _distance_components(a: StormCandidate, b: StormCandidate, duration_span: float,
                         centroid_span: float) -> dict[str, float]:
    """Return the normalized duration, centroid and season distances between two storms, each in [0, 1].

    Parameters
    ----------
    a, b : StormCandidate
        The storms.
    duration_span : float
        The largest log wet-period difference among the significant candidates (0 when they are equal).
    centroid_span : float
        The largest centroid separation among the significant candidates (0 when they coincide).

    Returns
    -------
    dict of str to float
        ``duration``, ``centroid`` and ``season`` distances.
    """
    duration = abs(math.log(a.wet_hours / b.wet_hours)) / duration_span if duration_span > 0.0 else 0.0
    separation = math.hypot(a.centroid_offset[0] - b.centroid_offset[0], a.centroid_offset[1] - b.centroid_offset[1])
    centroid = separation / centroid_span if centroid_span > 0.0 else 0.0
    gap = abs(a.month - b.month) % 12
    season = min(gap, 12 - gap) / 6.0
    return {"duration": min(duration, 1.0), "centroid": min(centroid, 1.0), "season": season}


def select_diverse_storms(candidates: Sequence[StormCandidate], threshold: SignificanceThreshold, *, count: int = 5,
                          weights: Mapping[str, float] | None = None,
                          minimum_record_years: float = 20.0) -> StormSelectionResult:
    """Choose significant storms that differ most in duration, position and season.

    Distances are normalized to [0, 1]: the duration distance is ``|ln(w_i / w_j)|`` over its largest value among
    the significant candidates; the centroid distance is the separation of the centroid offsets over its largest
    value among them; the season distance is the circular month gap over 6. The combined distance is their
    weighted mean. The deepest significant storm (ties: smaller ``storm_id``) is chosen first; each next storm
    maximizes its smallest combined distance to the storms already chosen, ties going to the deeper storm, then
    the smaller ``storm_id`` (the farthest-point rule of Gonzalez 1985). If fewer than ``count`` storms are
    significant, the remaining places go to the deepest other storms, flagged as not significant.

    Parameters
    ----------
    candidates : sequence of StormCandidate
        The storms offered, with distinct ``storm_id``.
    threshold : SignificanceThreshold
        The significance threshold, in the candidates' depth units.
    count : int, default 5
        The number of storms to choose.
    weights : mapping of str to float, optional
        Nonnegative weights of ``duration``, ``centroid`` and ``season``, at least one positive; default equal.
    minimum_record_years : float, default 20
        A record shorter than this adds a warning.

    Returns
    -------
    StormSelectionResult
        The chosen storms with their reasons and scores.

    Raises
    ------
    ValueError
        If ``count`` is below 1, the identifiers repeat, there are no candidates, or the weights are invalid.

    Examples
    --------
    >>> storms = [StormCandidate(i, 50.0 - i, 12.0 * (i + 1), (0.1 * i, 0.0), 1 + 2 * i) for i in range(6)]
    >>> threshold = significance_threshold([10.0, 20.0, 30.0, 40.0], return_period=2.0)
    >>> [s.candidate.storm_id for s in select_diverse_storms(storms, threshold, count=3).selected]
    [0, 3, 5]
    """
    pool = list(candidates)
    if not pool:
        raise ValueError("At least one candidate storm is required.")
    if isinstance(count, bool) or int(count) != count or count < 1:
        raise ValueError(f"count must be a positive integer; got {count!r}.")
    count = int(count)
    if len({c.storm_id for c in pool}) != len(pool):
        raise ValueError("Candidate storm identifiers must be distinct.")
    weight = {"duration": 1.0, "centroid": 1.0, "season": 1.0}
    if weights is not None:
        unknown = set(weights) - set(weight)
        if unknown:
            raise ValueError(f"Unknown weight names {sorted(unknown)}; use duration, centroid and season.")
        weight.update({k: float(v) for k, v in weights.items()})
    if any(not math.isfinite(v) or v < 0.0 for v in weight.values()) or sum(weight.values()) <= 0.0:
        raise ValueError("Weights must be finite and nonnegative, at least one positive.")
    total_weight = sum(weight.values())
    limit = threshold.depth
    significant = [c for c in pool if c.depth > limit]
    deepest_first = sorted(pool, key=lambda c: (-c.depth, c.storm_id))
    warnings: list[str] = []
    if threshold.record_years < minimum_record_years:
        warnings.append(f"The storm record spans {threshold.record_years:g} years, shorter than the "
                        f"{minimum_record_years:g}-year minimum: its {threshold.return_period:g}-year depth is poorly "
                        "determined.")
    logs = [math.log(c.wet_hours) for c in significant]
    duration_span = (max(logs) - min(logs)) if logs else 0.0
    centroid_span = 0.0
    for i, a in enumerate(significant):
        for b in significant[i + 1:]:
            centroid_span = max(centroid_span, math.hypot(a.centroid_offset[0] - b.centroid_offset[0],
                                                          a.centroid_offset[1] - b.centroid_offset[1]))

    def ratio(c: StormCandidate) -> float:
        return c.depth / limit if limit > 0.0 else math.inf

    selected: list[SelectedStorm] = []
    remaining = sorted(significant, key=lambda c: (-c.depth, c.storm_id))
    if remaining:
        first = remaining.pop(0)
        selected.append(SelectedStorm(first, 1, True, ratio(first), "deepest significant", math.nan))
    while remaining and len(selected) < count:
        best: tuple[float, float, int] | None = None
        best_index = -1
        best_components: dict[str, float] = {}
        for index, candidate in enumerate(remaining):
            nearest = math.inf
            nearest_components: dict[str, float] = {}
            for chosen in selected:
                components = _distance_components(candidate, chosen.candidate, duration_span, centroid_span)
                distance = sum(weight[k] * components[k] for k in weight) / total_weight
                if distance < nearest:
                    nearest, nearest_components = distance, components
            key = (nearest, candidate.depth, -candidate.storm_id)
            if best is None or key > best:
                best, best_index, best_components = key, index, nearest_components
        chosen_candidate = remaining.pop(best_index)
        selected.append(SelectedStorm(chosen_candidate, len(selected) + 1, True, ratio(chosen_candidate),
                                      "most diverse significant", best[0] if best else math.nan,
                                      MappingProxyType(best_components)))
    if len(selected) < count:
        taken = {s.candidate.storm_id for s in selected}
        fill = [c for c in deepest_first if c.storm_id not in taken][:count - len(selected)]
        if fill:
            warnings.append(f"Only {len(significant)} storm(s) exceed the {threshold.return_period:g}-year depth "
                            f"({limit:g}); {len(fill)} more were filled by depth rank and are not significant.")
        for candidate in fill:
            selected.append(SelectedStorm(candidate, len(selected) + 1, False, ratio(candidate),
                                          "filled by depth rank (not significant)", math.nan))
    if len(selected) < count:
        warnings.append(f"Only {len(selected)} candidate storm(s) exist; {count} were requested.")
    settings = {"count": count, "weights": weight, "minimum_record_years": float(minimum_record_years),
                "duration_normalization_ln": duration_span, "centroid_normalization_radii": centroid_span,
                "season_normalization_months": 6.0}
    return StormSelectionResult(tuple(selected), threshold, len(pool), len(significant), tuple(warnings),
                                MappingProxyType(settings))


def _wet_hours(series: np.ndarray, step_hours: float, mass_fraction: float) -> float:
    """Return the wet-period length: the span holding the central ``mass_fraction`` of a hyetograph's depth.

    Parameters
    ----------
    series : numpy.ndarray
        Incremental depths.
    step_hours : float
        The step in hours.
    mass_fraction : float
        The central share of the total, for example 0.9 (from the 5 % to the 95 % point).

    Returns
    -------
    float
        Whole steps from the first step reaching the lower point to the step reaching the upper point,
        inclusive, in hours (one step at least).
    """
    total = float(np.sum(series))
    if total <= 0.0:
        return float(step_hours)
    cumulative = np.cumsum(series) / total
    tail = (1.0 - mass_fraction) / 2.0
    first = int(np.searchsorted(cumulative, tail, side="right"))
    last = int(np.searchsorted(cumulative, 1.0 - tail, side="left"))
    return float(max(last - first + 1, 1) * step_hours)


def catalog_storm_candidates(kernels: Any, critical_duration_hours: float, *,
                             mass_fraction: float = 0.9) -> list[StormCandidate]:
    """Read every catalog storm that fell over the basin as a selection candidate, at its native location.

    Storms are never transposed: each is read at the watershed's own location (the native placement), and a storm
    whose footprint does not cover the watershed there is skipped. For each storm read: the depth is the largest
    critical-duration window of its basin-average hyetograph (``find_peak``); the wet period is the span holding
    the central ``mass_fraction`` of that hyetograph's depth; the centroid offset is the depth-weighted centroid of
    the storm's time-collapsed field minus the watershed's area-weighted centroid, on the catalog grid, divided by
    the watershed's equivalent radius sqrt(area / pi); the month is the storm date's.

    Parameters
    ----------
    kernels : ResponseKernels
        Prepared kernels.
    critical_duration_hours : float
        The critical duration; a storm shorter than it is skipped.
    mass_fraction : float, default 0.9
        The central depth share defining the wet period.

    Returns
    -------
    list of StormCandidate
        One candidate per storm over the basin, in catalog order; ``storm_id`` is the catalog index and
        ``placement_index`` the native placement.

    Raises
    ------
    ValueError
        If the duration or mass fraction is invalid.
    """
    from stochastics.transposition.patterns import find_peak, rank_historic_storms  # noqa: PLC0415

    duration = float(critical_duration_hours)
    if not math.isfinite(duration) or duration <= 0.0:
        raise ValueError(f"critical_duration_hours must be positive; got {critical_duration_hours!r}.")
    if not 0.0 < mass_fraction <= 1.0:
        raise ValueError(f"mass_fraction must be in (0, 1]; got {mass_fraction!r}.")
    catalog = kernels.catalog
    grid = catalog.grid
    rows, columns = kernels.watershed_rows, kernels.watershed_columns
    fractions = np.asarray(kernels.watershed.weights, dtype=np.float64)
    weight_sum = float(np.sum(fractions))
    basin_row = float(np.sum(fractions * rows) / weight_sum)
    basin_column = float(np.sum(fractions * columns) / weight_sum)
    radius = math.sqrt(weight_sum * grid.cell_width * grid.cell_height / math.pi)
    # The native rule reads each storm at the watershed's own location and skips storms that do not cover it.
    selections = rank_historic_storms(kernels, len(catalog.storms), "native")
    candidates: list[StormCandidate] = []
    for selection in sorted(selections, key=lambda s: s.storm_index):
        j = selection.storm_index
        storm = catalog.storms[j]
        if storm.steps * storm.step_hours < duration:
            continue
        series = kernels.basin_average_hyetograph(j, selection.placement_index)
        depth, _ = find_peak(series, storm.step_hours, duration)
        field_values = np.asarray(kernels.collapsed_field(j), dtype=np.float64)
        total = float(np.sum(field_values))
        if total > 0.0:
            local = np.arange(field_values.size)
            # The footprint's local cell (r, c) is the grid cell (r + footprint row, c + footprint column).
            storm_row = (float(np.sum(field_values * (local // storm.footprint_columns)) / total)
                         + storm.footprint_row)
            storm_column = (float(np.sum(field_values * (local % storm.footprint_columns)) / total)
                            + storm.footprint_column)
            north = (storm_row - basin_row) * grid.cell_height / radius
            east = (storm_column - basin_column) * grid.cell_width / radius
        else:
            north = east = 0.0
        candidates.append(StormCandidate(j, float(depth), _wet_hours(series, storm.step_hours, mass_fraction),
                                         (east, north), storm.storm_date.month, int(selection.placement_index),
                                         storm.storm_date.strftime("%Y-%m-%d")))
    return candidates


def _annual_maxima(candidates: Sequence[StormCandidate], record_years: float) -> np.ndarray:
    """Return the calendar-year maxima of candidate depths, zero-filled to the record length.

    Parameters
    ----------
    candidates : sequence of StormCandidate
        The storms over the basin, labelled with their dates.
    record_years : float
        The record length in years.

    Returns
    -------
    numpy.ndarray
        One maximum per year with a storm, then zeros up to ``round(record_years)`` years.
    """
    by_year: dict[int, float] = {}
    for candidate in candidates:
        year = int(candidate.label[:4])
        by_year[year] = max(by_year.get(year, 0.0), candidate.depth)
    years = max(int(round(record_years)), len(by_year))
    maxima = np.zeros(years, dtype=np.float64)
    maxima[:len(by_year)] = [by_year[y] for y in sorted(by_year)]
    return maxima


def catalog_annual_maxima(kernels: Any, critical_duration_hours: float) -> tuple[np.ndarray, float]:
    """Return the catalog's at-site annual maxima of basin-average critical-duration depth.

    Each storm over the basin at its native location contributes its peak critical-duration basin-average depth to
    its calendar year; a year's maximum is the largest. The record holds ``round(catalog.record_years)`` years (or
    the number of years with a storm, if larger); years with no storm over the basin enter as zero. The empirical
    10-year estimate reads only the upper order statistics, so zero years leave it unchanged unless they reach the
    top tenth of the record.

    Parameters
    ----------
    kernels : ResponseKernels
        Prepared kernels.
    critical_duration_hours : float
        The critical duration.

    Returns
    -------
    tuple
        The annual maxima (zero years last) and the record length in years.
    """
    record_years = float(kernels.catalog.record_years)
    return _annual_maxima(catalog_storm_candidates(kernels, critical_duration_hours), record_years), record_years


def basin_scan_annual_maxima(scan: Any, duration_h: int) -> np.ndarray:
    """Return a fixed-basin AORC scan's annual basin maxima at one scanned duration over its eligible years.

    Parameters
    ----------
    scan : stochastics.gridded.basin.BasinScanResult
        A completed scan.
    duration_h : int
        A scanned duration in hours.

    Returns
    -------
    numpy.ndarray
        One annual maximum per eligible year, in millimetres.

    Raises
    ------
    ValueError
        If the duration was not scanned.
    """
    durations = list(scan.plan.durations_h)
    if int(duration_h) not in durations:
        raise ValueError(f"Duration {duration_h} h was not scanned; scanned durations are {durations}.")
    column = durations.index(int(duration_h))
    eligible = np.asarray(scan.eligible_years, dtype=bool)
    return np.asarray(scan.basin_maxima_mm, dtype=np.float64)[eligible, column].copy()


def select_historic_storms(kernels: Any, critical_duration_hours: float, *, count: int = 5,
                           return_period: float = 10.0, method: str = "empirical",
                           weights: Mapping[str, float] | None = None, minimum_record_years: float = 20.0,
                           mass_fraction: float = 0.9) -> StormSelectionResult:
    """Select significant, diverse historic storms that fell over the basin.

    Every storm is read at its native location (no transposition), so the candidates and the annual-maximum
    climatology come from the same at-site record and the significance test is like for like.

    Parameters
    ----------
    kernels : ResponseKernels
        Prepared kernels over the catalog and the watershed.
    critical_duration_hours : float
        The critical duration.
    count : int, default 5
        The number of storms.
    return_period : float, default 10
        The significance return period in years.
    method : {"empirical", "gev_lmoments"}, default "empirical"
        The significance estimator.
    weights : mapping, optional
        Diversity weights (see ``select_diverse_storms``).
    minimum_record_years : float, default 20
        The short-record warning threshold.
    mass_fraction : float, default 0.9
        The central depth share defining the wet period.

    Returns
    -------
    StormSelectionResult
        The selection; each storm's ``placement_index`` is its native placement, the one to extract its pattern
        at (``extract_historic_patterns`` with ``placement="native"``).

    Examples
    --------
    >>> result = select_historic_storms(kernels, 72.0)  # doctest: +SKIP
    >>> [s.candidate.label for s in result.selected]  # doctest: +SKIP
    ['1996-01-18', '2011-04-26', '2004-09-17', '1985-11-04', '2018-06-20']
    """
    candidates = catalog_storm_candidates(kernels, critical_duration_hours, mass_fraction=mass_fraction)
    record_years = float(kernels.catalog.record_years)
    maxima = _annual_maxima(candidates, record_years)
    threshold = significance_threshold(maxima, return_period=return_period, method=method, record_years=record_years)
    result = select_diverse_storms(candidates, threshold, count=count, weights=weights,
                                   minimum_record_years=minimum_record_years)
    settings = {**dict(result.settings), "critical_duration_hours": float(critical_duration_hours),
                "placement": "native", "wet_period_mass_fraction": float(mass_fraction)}
    return StormSelectionResult(result.selected, result.threshold, result.candidate_count, result.significant_count,
                                result.warnings, MappingProxyType(settings))
