"""Assess empirical grid-cell-to-basin frequency areal reduction.

This estimates same-probability quantile ratios from common complete calendar
years. It does not fit or extrapolate a tail or validate a gauge-based ARF.
"""
from __future__ import annotations

from dataclasses import dataclass
from types import MappingProxyType

import numpy as np

from stochastics.frequency.arf_table import ArealReductionFactor

__all__ = ["ArfAssessment", "assess_arf", "estimate_areal_reduction"]


@dataclass(frozen=True)
class ArfAssessment:
    """Duration/return-period rows, common-year exposure and source provenance.

    Parameters
    ----------
    rows : tuple
        Immutable duration, probability, quantile, ratio and status mappings.
    included_years, excluded_years : tuple
        Calendar years used and omitted from the common exposure.
    scan_fingerprint : str
        Source scan identity.
    basin_fingerprint : str
        Geometry and weighting identity.
    weighting : str
        Physical-area or explicit compatibility policy.
    basin_area_m2 : float
        Physical basin area in square metres.
    exclusion_reasons : tuple, default ()
        Per-excluded-year reasons and incomplete-hour counts.
    """

    rows: tuple
    included_years: tuple
    excluded_years: tuple
    scan_fingerprint: str
    basin_fingerprint: str
    weighting: str
    basin_area_m2: float
    exclusion_reasons: tuple = ()

    def to_areal_reduction_factor(self, *, return_period_years):
        """Export one explicitly chosen frequency slice as an areal-reduction factor.

        Parameters
        ----------
        return_period_years : float
            A return period present in the assessment. Every duration must be available
            and positive. A simulation holds this slice fixed for its run.

        Returns
        -------
        stochastics.frequency.arf_table.ArealReductionFactor
            A fixed scalar for one duration, or duration curve for several durations.

        Raises
        ------
        ValueError
            When the slice is absent, or a factor in it is unavailable or not positive.
        """
        rows = [row for row in self.rows if row["return_period_years"] == return_period_years]
        if not rows or any(r["arf"] is None or r["arf"] <= 0 for r in rows):
            raise ValueError("The requested ARF slice is unavailable or contains nonpositive factors.")
        if len(rows) == 1:
            return ArealReductionFactor(float(rows[0]["arf"]))
        return ArealReductionFactor(durations_hours=np.array([r["duration_h"] for r in rows], dtype=float),
                                    factors=np.array([r["arf"] for r in rows], dtype=float))


def assess_arf(scan, *, return_periods_years=(2,5,10,20)):
    """Assess empirical ARF(D,T) from independently timed annual cell maxima.

    Parameters
    ----------
    scan : BasinScanResult
        A scan retaining cell maxima. At least ten common complete calendar years
        are required. Window-start year assigns annual maxima.
    return_periods_years : sequence of float, default (2, 5, 10, 20)
        Return periods greater than one year. Quantiles use Weibull plotting
        positions with linear interpolation in probability; unavailable tails
        return a status instead of endpoint clamping or extrapolation.

    Returns
    -------
    ArfAssessment
        Ratio of the basin quantile to the area-weighted mean of individual cell
        quantiles, with n/T expected exceedances, exposure and diagnostic statuses.

    Raises
    ------
    ValueError
        If the scan retained no cell maxima, or no return period is given, or one is not finite or not
        greater than one year.
    """
    if scan.cell_maxima_mm is None:
        raise ValueError("ARF needs a basin scan with include_cell_maxima=True.")
    periods = tuple(sorted(set(float(t) for t in return_periods_years)))
    if not periods or any(not np.isfinite(t) or t <= 1 for t in periods):
        raise ValueError("Return periods must be finite and greater than one year.")
    cells = scan.cell_maxima_mm
    basins = scan.basin_maxima_mm
    good = (scan.eligible_years & np.isfinite(cells).all(axis=(1,2)) & np.isfinite(basins).all(axis=1)
            & (cells >= 0).all(axis=(1,2)) & (basins >= 0).all(axis=1))
    n = int(good.sum())
    supported = [1-1/period for period in periods if n >= 10 and 1/(n+1) <= 1-1/period <= n/(n+1)]
    rows = []
    for j,duration in enumerate(scan.plan.durations_h):
        if supported:
            # Weibull (Hyndman-Fan type 6) quantiles by RMC.Numerics, every supported probability in one call for
            # the basin series and one column call for all cell series (columns are cells; ``good`` keeps only
            # finite years, so no entry is excluded and each column is bitwise its own series' percentiles).
            basin_quantiles = dict(zip(supported, _weibull_quantiles(basins[good,j], supported)))
            cell_quantiles = _weibull_column_quantiles(cells[good,j,:], supported).T
        for period in periods:
            probability = 1-1/period
            status = "ok"
            bq = pq = ratio = None
            if n < 10:
                status = "insufficient_years"
            elif not 1/(n+1) <= probability <= n/(n+1):
                status = "unsupported_return_period"
            else:
                bq = float(basin_quantiles[probability])
                quantiles = cell_quantiles[:, supported.index(probability)]
                pq = float(np.sum(scan.plan.basin.weights*quantiles))
                if pq == 0:
                    status = "zero_denominator"
                else:
                    ratio = bq/pq
                    status = "above_one" if ratio > 1 else ("zero_basin_quantile" if ratio == 0 else "ok")
            rows.append(MappingProxyType(dict(duration_h=duration,return_period_years=period,
                common_years=n,expected_exceedances=n/period,basin_quantile_mm=bq,
                point_quantile_mm=pq,arf=ratio,status=status)))
    exclusions = []
    for i,year in enumerate(scan.years):
        if good[i]:
            continue
        quality = scan.quality[i] if hasattr(scan,"quality") else {}
        reasons = []
        if quality.get("partial_year"):
            reasons.append("partial_calendar_year")
        if quality.get("incomplete_hours",0):
            reasons.append("incomplete_basin_support")
        if not np.isfinite(cells[i]).all() or not np.isfinite(basins[i]).all():
            reasons.append("unavailable_annual_maxima")
        if np.any(cells[i] < 0) or np.any(basins[i] < 0):
            reasons.append("invalid_annual_maxima")
        exclusions.append(MappingProxyType(dict(year=int(year),reasons=tuple(reasons or ["ineligible_year"]),
                                                incomplete_hours=quality.get("incomplete_hours"))))
    return ArfAssessment(tuple(rows),tuple(map(int,scan.years[good])),tuple(map(int,scan.years[~good])),
        scan.fingerprint,scan.plan.basin.fingerprint,scan.plan.basin.weighting,scan.plan.basin.area_m2,tuple(exclusions))


def _weibull_quantiles(values: np.ndarray, probabilities: list[float]) -> np.ndarray:
    """Return the Weibull plotting-position quantiles of one series (``Statistics.Percentile``, type 6)."""
    from pynumerics.statistics import plotting_position_percentile  # noqa: PLC0415  (starts .NET on first use)

    from pynumerics.errors import net_errors  # noqa: PLC0415

    with net_errors():
        return np.asarray(plotting_position_percentile(np.ascontiguousarray(values, dtype=np.float64),
                                                       np.asarray(probabilities, dtype=np.float64), "weibull"))


def _weibull_column_quantiles(matrix: np.ndarray, probabilities: list[float]) -> np.ndarray:
    """Return the Weibull quantiles of every column, shape (probabilities, columns) (``Statistics.ColumnPercentiles``)."""
    from pynumerics.statistics import column_percentiles  # noqa: PLC0415  (starts .NET on first use)

    from pynumerics.errors import net_errors  # noqa: PLC0415

    with net_errors():
        table, _ = column_percentiles(np.ascontiguousarray(matrix, dtype=np.float64),
                                      np.asarray(probabilities, dtype=np.float64), "weibull")
    return np.asarray(table)


estimate_areal_reduction = assess_arf
"""Descriptive public spelling of ``assess_arf`` for the basin-forcing workflow."""
