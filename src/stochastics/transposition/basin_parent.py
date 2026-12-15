"""The basin-average parent fitted to the pooled (storm, placement) depths of a transposition depth table.

A storm-transposition parent describes the basin-average depth the basin receives, so it is fitted to every
(storm, placement) pair ``D(s, x)`` of a ``TranspositionDepthTable`` (the critical-duration peak basin-average depth of
storm ``s`` at valid placement ``x``), each pair weighted by its nominal pair probability ``p(s, x)`` (exposure-weighted
storm times uniform placement), and never to one mark per storm. Above a threshold ``u``, chosen by the blocked score
test (``stochastics.transposition.threshold``, the pairs weighted by ``p`` and blocked by the water year of their
storm) or stated, the pairs follow a generalized Pareto law at the pooled counted rate

.. math:: \\lambda = \\Lambda_D(u) = R \\sum_{D(s, x) > u} p(s, x),

where ``R`` is the catalog's operative storm rate. Two forms are fitted:

- ``pooled``: one weighted GPD of the pairs above ``u``. Its annual maximum is the GEV of the Poisson-GPD map
  (Madsen et al., 1997), and ``definition()`` is the ``RainfallParentDefinition.pot_gpd`` the event samplers take; its
  reference rate is ``lambda``, so it binds the catalog re-rated to ``lambda`` (``rated_catalog``).
- ``seasonal``: the Coles seasonal point process as RMC-BestFit's ``PointProcessModel`` implements it. The water year
  splits into two seasons at the valley months of the monthly counts of the storms that reach above ``u``
  (``season_change_points``); each season ``j`` holds a GEV ``(mu_j, sigma_j, xi_j)`` whose point-process intensity
  above ``u`` is ``Lambda_j(x) = [1 + xi_j (x - mu_j) / sigma_j]^(-1/xi_j)`` per year of that season's exposure, the
  season's share ``p_j`` of the 366 block days. The annual maximum is the product of the seasons' annual GEVs
  (``mu_j``, ``sigma_j`` corrected to ``p_j``), the maximum of a ``CompetingRisks``.

The weighted likelihoods are not in RMC.Numerics (``fit_known_location`` is unweighted and there is no point-process
fit), so they are formed here on Numerics' GPD and GEV densities and maximized by Numerics' Nelder-Mead. With unit
weights ``weighted_gpd_mle`` maximizes the likelihood of ``GeneralizedPareto.fit_known_location``. The seasonal point
process is not maximized directly: with the change points fixed its likelihood separates by season, and under the
one-to-one reparameterization ``(mu_j, sigma_j, xi_j) <-> (Lambda_j(u), sigma_j + xi_j (u - mu_j), xi_j)`` each
season's term is a Poisson count times a GPD likelihood of its exceedances, so the maximum is the season's weighted
GPD fit and its count over its exposure, mapped back by Madsen's formula (``fit_point_process``). The fit records the
maximized point-process log likelihood (``point_process_log_likelihood``).

These three weighted likelihood members are a temporary stopgap: RMC.Numerics 2.4 is to provide the weighted GPD and
point-process fits, and once it ships they delegate to Numerics and their tests here become parity checks of the
Numerics results.

The pairs of one storm are dependent and storms cluster within a year: the fits are independence likelihoods,
consistent for the parameters, whose standard errors this module does not report. A heavier tail than a fit to storm
marks is expected: a storm's lower placements fill the body of the pooled law. Below ``u`` the fit says nothing; the
recipe's default keeps the storms there at their catalog rates, and the parametric design's patterns are the pairs
at or above ``minimum_pattern_depth = u``.

References:
- Coles, S. (2001). *An Introduction to Statistical Modeling of Extreme Values*. Springer, chapter 7.
- Madsen, H., Rasmussen, P. F., and Rosbjerg, D. (1997). Comparison of annual maximum series and partial duration
  series methods for modeling extreme hydrologic events: 1. At-site modeling. *Water Resources Research*, 33(4),
  747-757. doi:10.1029/96WR03848
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from typing import TYPE_CHECKING, Any

import numpy as np
from pynumerics.distributions import CompetingRisks, GeneralizedExtremeValue, GeneralizedPareto
from pynumerics.optimization import NelderMead

from stochastics.catalog.catalog import StormCatalog
from stochastics.transposition.depth_table import TranspositionDepthTable
from stochastics.transposition.kernels import ResponseKernels
from stochastics.transposition.rate import gev_from_poisson_gpd
from stochastics.transposition.threshold import score_test_threshold

if TYPE_CHECKING:
    from stochastics.sampling.parent import RainfallParentDefinition

__all__ = ["SEASONS", "BasinParentFit", "SeasonComponent", "TailSplice", "annual_competing_risks", "block_day",
           "fit_basin_parent", "fit_point_process", "point_process_log_likelihood", "season_change_points", "weighted_gpd_mle"]

SEASONS: tuple[str, ...] = ("pooled", "seasonal")
"""The parent forms: one GPD of every pair above the threshold, or the two-season Coles point process."""

_SCORE_TEST = "score-test"
_EPSILON = 2.220446049250313e-16
"""Numerics' ``Tools.DoubleMachineEpsilon``, the lower bound of the GPD scale in its known-location fit."""

_FLAT_CHI_SQUARE = 19.675
"""The 95th percentile of chi-square with 11 degrees of freedom: BestFit's flat-histogram cutoff."""

_BLOCK_DAYS = 366


# -- the weighted GPD ---------------------------------------------------------------------------------------------------


def _weighted_sample(values: Any, weights: Any) -> tuple[np.ndarray, np.ndarray]:
    """Return the values and weights as float arrays, refusing a bad pair; zero-weight values are dropped."""
    x = np.asarray(values, dtype=np.float64).ravel()
    w = np.asarray(weights, dtype=np.float64).ravel()
    if w.shape != x.shape:
        raise ValueError(f"weights must hold one weight per value; got {w.size} weights for {x.size} values.")
    if not np.isfinite(x).all():
        raise ValueError("values must be finite.")
    if not np.isfinite(w).all() or (w < 0).any():
        raise ValueError("weights must be finite and non-negative.")
    keep = w > 0
    return x[keep], w[keep]


def weighted_gpd_mle(values: Sequence[float], weights: Sequence[float], threshold: float) -> tuple[float, float]:
    """Fit the GPD scale and shape at a known location by weighted maximum likelihood.

    Maximizes ``sum_i w_i log g(x_i)`` over the scale and shape of the GPD at location ``threshold``, ``g`` being
    Numerics' ``GeneralizedPareto.LogPDF`` (one crossing per evaluation), by Numerics' Nelder-Mead from the exponential
    estimate (shape 0, scale the weighted mean excess) within the bounds of ``GeneralizedPareto.MLE(sample, location)``
    (scale in [machine epsilon, 10^(ceil(log10 scale0) + 1)], Hosking shape in [-10, 10]), at relative and absolute
    tolerance 1e-12, restarted once from its best point. The weights are rescaled to mean one first, so a common
    factor changes nothing and unit weights maximize the likelihood of ``GeneralizedPareto.fit_known_location``.

    Parameters
    ----------
    values : sequence of float
        The values, each strictly above ``threshold``.
    weights : sequence of float
        One finite non-negative weight per value; a value of zero weight is left out.
    threshold : float
        The known location.

    Returns
    -------
    tuple of float
        The scale and the hydrologic shape (positive for a heavy tail, Numerics' ``-kappa``).

    Raises
    ------
    ValueError
        If the lengths differ, a value or weight is not finite, a weight is negative, a value with positive weight is
        not above ``threshold``, or fewer than two distinct values carry positive weight.
    RuntimeError
        If the Nelder-Mead search fails.

    Notes
    -----
    Temporary stopgap: RMC.Numerics 2.4 is to provide this weighted fit; once it ships this function delegates to
    Numerics and its tests become parity checks.
    """
    u = float(threshold)
    if not math.isfinite(u):
        raise ValueError(f"threshold must be finite; got {threshold!r}.")
    x, w = _weighted_sample(values, weights)
    if x.size and not (x > u).all():
        raise ValueError(f"every value with positive weight must lie above the threshold {u!r}.")
    if x.size < 2 or float(x.min()) == float(x.max()):
        raise ValueError("at least two distinct values must carry positive weight.")
    w = w / float(w.mean())
    start = float(w @ (x - u)) / float(w.sum())
    upper = 10.0 ** math.ceil(math.log10(start) + 1.0)

    def log_likelihood(parameters: np.ndarray) -> float:
        """The weighted GPD log likelihood at ``(scale, kappa)``."""
        return float(w @ GeneralizedPareto(u, float(parameters[0]), float(parameters[1])).log_pdf(x))

    best = np.array([start, 0.0])
    for _ in range(2):
        search = NelderMead(log_likelihood, best, [_EPSILON, -10.0], [upper, 10.0], relative_tolerance=1e-12,
                            absolute_tolerance=1e-12, report_failure=True)
        best = search.maximize().parameters
    return float(best[0]), 0.0 - float(best[1])


# -- the Coles point process --------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class SeasonComponent:
    """One season of a fitted point process: its GPD above the threshold and the GEVs it maps to.

    Parameters
    ----------
    exposure_fraction : float
        The season's share ``p_j`` of the year (1 for the pooled parent).
    pair_count : int
        The values above the threshold in the season.
    exceedance_mass : float
        The sum of the season's weights (for pooled pairs, their pair probabilities).
    scale : float
        The GPD scale above the threshold.
    shape : float
        The hydrologic GPD and GEV shape.
    intensity : float
        ``Lambda_j(u)``: exceedances per year of the season's exposure, ``exceedance_mass / (exposure_years p_j)``.
    annual_rate : float
        The season's exceedances per calendar year, ``p_j Lambda_j(u)``.
    gev : tuple of float
        The Coles GEV ``(location, scale, hydrologic shape)`` of the season, per year of its own exposure.
    annual_gev : tuple of float
        The GEV of the season's annual maximum: ``gev`` with the location and scale corrected to ``p_j``.
    """

    exposure_fraction: float
    pair_count: int
    exceedance_mass: float
    scale: float
    shape: float
    intensity: float
    annual_rate: float
    gev: tuple[float, float, float]
    annual_gev: tuple[float, float, float]

    def to_dict(self) -> dict[str, Any]:
        """Return the component as plain values.

        Returns
        -------
        dict
            The fields, the GEVs as lists.
        """
        return {"exposure_fraction": self.exposure_fraction, "pair_count": self.pair_count,
                "exceedance_mass": self.exceedance_mass, "scale": self.scale, "shape": self.shape,
                "intensity": self.intensity, "annual_rate": self.annual_rate, "gev": list(self.gev),
                "annual_gev": list(self.annual_gev)}

    @classmethod
    def from_dict(cls, record: Mapping[str, Any]) -> SeasonComponent:
        """Rebuild a component from ``to_dict``.

        Parameters
        ----------
        record : mapping
            A ``to_dict`` record.

        Returns
        -------
        SeasonComponent
            The component.
        """
        return cls(float(record["exposure_fraction"]), int(record["pair_count"]), float(record["exceedance_mass"]),
                   float(record["scale"]), float(record["shape"]), float(record["intensity"]),
                   float(record["annual_rate"]), tuple(float(v) for v in record["gev"]),
                   tuple(float(v) for v in record["annual_gev"]))


def _seasons_argument(seasons: Any, size: int, fractions: Sequence[float]) -> tuple[np.ndarray, np.ndarray]:
    """Return each value's season index and the season fractions, refusing a bad pair."""
    s = np.asarray(seasons, dtype=np.int64).ravel()
    p = np.asarray(fractions, dtype=np.float64).ravel()
    if s.size != size:
        raise ValueError(f"seasons must hold one season index per value; got {s.size} for {size} values.")
    if p.size < 1 or not np.isfinite(p).all() or (p <= 0).any() or (p > 1).any() or abs(float(p.sum()) - 1.0) > 1e-12:
        raise ValueError(f"fractions must be positive season shares of the year summing to one; got {p.tolist()}.")
    if s.size and (s.min() < 0 or s.max() >= p.size):
        raise ValueError(f"season indices must lie in [0, {p.size}).")
    return s, p


def _exposure_argument(exposure_years: float) -> float:
    """Return a positive finite exposure, or refuse it."""
    years = float(exposure_years)
    if not (math.isfinite(years) and years > 0):
        raise ValueError(f"exposure_years must be positive and finite; got {exposure_years!r}.")
    return years


def point_process_log_likelihood(values: Sequence[float], weights: Sequence[float], seasons: Sequence[int],
                                 threshold: float, exposure_years: float,
                                 components: Sequence[tuple[float, float, float]],
                                 fractions: Sequence[float]) -> float:
    """Return the weighted log likelihood of the Coles seasonal point process above a threshold.

    The exact-data likelihood of RMC-BestFit's ``PointProcessModel.DataLogLikelihood`` with a weight per value:

    .. math:: \\ell = \\sum_j \\Big[\\sum_{i \\in j} w_i \\log \\lambda_j(x_i) - T p_j \\Lambda_j(u)\\Big],

    where ``Lambda_j(x) = -log F_j(x)`` is season ``j``'s GEV intensity measure and ``lambda_j = f_j / F_j`` its density,
    both read off Numerics' GEV ``LogPDF`` and ``LogCDF``. With one season of share 1 it is the non-seasonal model.

    Parameters
    ----------
    values : sequence of float
        The values, each above ``threshold``.
    weights : sequence of float
        One non-negative weight per value: the number of events each counts for over ``exposure_years``.
    seasons : sequence of int
        Each value's season index.
    threshold : float
        The threshold ``u``.
    exposure_years : float
        The years ``T`` the weights count events over.
    components : sequence of tuple of float
        Per season, the Coles GEV ``(location, scale, hydrologic shape)`` per year of its exposure.
    fractions : sequence of float
        Per season, its share ``p_j`` of the year; they sum to one.

    Returns
    -------
    float
        The log likelihood; ``-inf`` when a value or the threshold lies outside a season's support.

    Raises
    ------
    ValueError
        If the arguments do not match or a weight, a fraction or the exposure is invalid.

    Notes
    -----
    Temporary stopgap: RMC.Numerics 2.4 is to provide this weighted likelihood; once it ships this function delegates
    to Numerics and its tests become parity checks.
    """
    x, w = np.asarray(values, dtype=np.float64).ravel(), np.asarray(weights, dtype=np.float64).ravel()
    _weighted_sample(x, w)
    s, p = _seasons_argument(seasons, x.size, fractions)
    years = _exposure_argument(exposure_years)
    if len(components) != p.size:
        raise ValueError(f"components must hold one GEV per season ({p.size}); got {len(components)}.")
    total = 0.0
    for j, (location, scale, shape) in enumerate(components):
        gev = GeneralizedExtremeValue(float(location), float(scale), -float(shape))
        here = (s == j) & (w > 0)
        log_cdf_u = float(gev.log_cdf(float(threshold)))
        if here.any():
            density = np.asarray(gev.log_pdf(x[here]), dtype=np.float64) - np.asarray(gev.log_cdf(x[here]), dtype=np.float64)
            total += float(w[here] @ density)
        total += years * float(p[j]) * log_cdf_u
    return total if not math.isnan(total) else -math.inf


def fit_point_process(values: Sequence[float], weights: Sequence[float], seasons: Sequence[int], threshold: float,
                      exposure_years: float, fractions: Sequence[float]) -> tuple[SeasonComponent, ...]:
    """Fit the weighted Coles point process above a threshold, one GEV per season.

    With the seasons fixed, each season's likelihood term (``point_process_log_likelihood``) depends on its own GEV
    only, and under ``(mu, sigma, xi) <-> (Lambda(u), sigma + xi (u - mu), xi)`` it is ``m log Lambda(u) - T p
    Lambda(u)`` plus the weighted GPD log likelihood of the season's excesses (``m`` the season's weight sum). Its
    maximum is therefore the weighted GPD fit (``weighted_gpd_mle``) with ``Lambda(u) = m / (T p)``, mapped to the GEV
    by ``GeneralizedExtremeValue.FromPoissonGeneralizedPareto``; the season's annual GEV is the same map at the
    calendar-year rate ``m / T``, which is BestFit's correction of the GEV to the season's share.

    Parameters
    ----------
    values : sequence of float
        The values, each above ``threshold``.
    weights : sequence of float
        One non-negative weight per value: the number of events each counts for over ``exposure_years``.
    seasons : sequence of int
        Each value's season index.
    threshold : float
        The threshold ``u``.
    exposure_years : float
        The years ``T`` the weights count events over.
    fractions : sequence of float
        Per season, its share of the year; they sum to one.

    Returns
    -------
    tuple of SeasonComponent
        One component per season.

    Raises
    ------
    ValueError
        If the arguments do not match, or a season's GPD cannot be fitted (``weighted_gpd_mle``).

    Notes
    -----
    Temporary stopgap: RMC.Numerics 2.4 is to provide this weighted fit; once it ships this function delegates to
    Numerics and its tests become parity checks.
    """
    x, w = np.asarray(values, dtype=np.float64).ravel(), np.asarray(weights, dtype=np.float64).ravel()
    _weighted_sample(x, w)
    s, p = _seasons_argument(seasons, x.size, fractions)
    years = _exposure_argument(exposure_years)
    u = float(threshold)
    components = []
    for j in range(p.size):
        here = (s == j) & (w > 0)
        try:
            scale, shape = weighted_gpd_mle(x[here], w[here], u)
        except ValueError as error:
            raise ValueError(f"season {j + 1}: {error}") from None
        mass = math.fsum(w[here].tolist())
        intensity = mass / (years * float(p[j]))
        annual_rate = mass / years
        components.append(SeasonComponent(float(p[j]), int(here.sum()), mass, scale, shape, intensity, annual_rate,
                                          gev_from_poisson_gpd(intensity, u, scale, shape),
                                          gev_from_poisson_gpd(annual_rate, u, scale, shape)))
    return tuple(components)


def annual_competing_risks(components: Sequence[SeasonComponent]) -> CompetingRisks:
    """Return the annual maximum of independent seasons: the maximum of their annual GEVs.

    Parameters
    ----------
    components : sequence of SeasonComponent
        The fitted seasons.

    Returns
    -------
    pynumerics.distributions.CompetingRisks
        The maximum (``MinimumOfRandomVariables`` false) of the seasons' annual GEVs, independent, so its CDF is
        their product.
    """
    annual = CompetingRisks([GeneralizedExtremeValue(c.annual_gev[0], c.annual_gev[1], -c.annual_gev[2])
                             for c in components])
    annual.minimum_of_random_variables = False
    return annual


# -- the seasons --------------------------------------------------------------------------------------------------------


def block_day(date: datetime, start_month: int = 10) -> int:
    """Return the one-based day of a date within its block year (BestFit ``PointProcessModel.GetBlockDay``).

    Parameters
    ----------
    date : datetime.datetime
        The date.
    start_month : int, default 10
        The block year's first month (10, October, for the water year; 1 for the calendar year).

    Returns
    -------
    int
        The elapsed days from the block start, plus one; leap days count, so the last day of a block holding a
        29 February is 366.

    Raises
    ------
    ValueError
        If ``start_month`` is not a month.
    """
    if not 1 <= int(start_month) <= 12:
        raise ValueError(f"start_month must be a month, 1 to 12; got {start_month!r}.")
    year = date.year if date.month >= start_month else date.year - 1
    return (date.date() - datetime(year, int(start_month), 1).date()).days + 1


def _block_month_starts(first_month: int) -> list[int]:
    """BestFit ``GetBlockMonthStarts``: the thirteen one-based leap-year block-month boundaries from ``first_month``."""
    lengths = (31, 29, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31)
    starts = [1]
    for i in range(12):
        starts.append(starts[-1] + lengths[(first_month - 1 + i) % 12])
    return starts


def _circular_valley(values: list[float], start_peak: int, end_peak: int) -> int:
    """BestFit ``FindCircularValley``: the lowest bin strictly between two peaks, the middle one of a tie."""
    candidates: list[int] = []
    lowest = math.inf
    index = (start_peak + 1) % 12
    while index != end_peak:
        if values[index] < lowest:
            lowest, candidates = values[index], [index]
        elif values[index] == lowest:
            candidates.append(index)
        index = (index + 1) % 12
    return candidates[(len(candidates) - 1) // 2] if candidates else -1


def _seasonal_valleys(counts: list[float]) -> tuple[int, int] | None:
    """BestFit ``TryFindSeasonalValleys``: the two valley months between two separated above-mean peaks of the
    circularly [1, 2, 1] / 4 smoothed counts, or None when there is no unique such pair."""
    if max(counts) <= min(counts):
        return None
    smoothed = [(counts[(i + 11) % 12] + 2.0 * counts[i] + counts[(i + 1) % 12]) / 4.0 for i in range(12)]
    peaks = [i for i in range(12) if smoothed[i] >= smoothed[(i + 11) % 12] and smoothed[i] >= smoothed[(i + 1) % 12]
             and (smoothed[i] > smoothed[(i + 11) % 12] or smoothed[i] > smoothed[(i + 1) % 12])]
    mean = sum(smoothed) / 12.0
    best, pair, ties = -math.inf, (-1, -1), 0
    for a in range(len(peaks)):
        for b in range(a + 1, len(peaks)):
            separation = (peaks[b] - peaks[a] + 12) % 12
            if separation < 3 or separation > 9 or smoothed[peaks[a]] <= mean or smoothed[peaks[b]] <= mean:
                continue
            score = smoothed[peaks[a]] + smoothed[peaks[b]]
            if score > best:
                best, pair, ties = score, (peaks[a], peaks[b]), 1
            elif score == best:
                ties += 1
    if ties != 1:
        return None
    first = _circular_valley(smoothed, pair[0], pair[1])
    second = _circular_valley(smoothed, pair[1], pair[0])
    floor = min(smoothed[pair[0]], smoothed[pair[1]])
    if first < 0 or second < 0 or smoothed[first] >= floor or smoothed[second] >= floor:
        return None
    return min(first, second), max(first, second)


def season_change_points(dates: Sequence[datetime], start_month: int = 10) -> tuple[int, int] | None:
    """Return the two seasonal change points of dated events, BestFit's histogram rule.

    BestFit's ``PointProcessModel.GetDefaultChangePointParameters``: the dates are counted by month from
    ``start_month``; fewer than ten dates, or counts consistent with uniform daily occurrence (chi-square against the
    month lengths of a leap block year at most 19.675, its 95th percentile with 11 degrees of freedom), give no split;
    otherwise the two valley months between the two separated peaks of the smoothed counts (``TryFindSeasonalValleys``)
    give the change points at their mid-days, kept only inside BestFit's supports ``K1`` in [1, 251) and ``K2`` in
    [200, 367) intersected with two months either side of the valley, then floored as BestFit's
    ``TryGetEffectiveChangePoints`` does. Season one is the wrapped season, block days ``< K1`` or ``>= K2``.

    Parameters
    ----------
    dates : sequence of datetime.datetime
        The event dates.
    start_month : int, default 10
        The block year's first month.

    Returns
    -------
    tuple of int or None
        ``(K1, K2)`` with ``1 <= K1 < K2 <= 366``, or None when the counts show no two seasons.

    Raises
    ------
    ValueError
        If ``start_month`` is not a month.
    """
    if not 1 <= int(start_month) <= 12:
        raise ValueError(f"start_month must be a month, 1 to 12; got {start_month!r}.")
    first_month = int(start_month)
    counts = [0.0] * 12
    for date in dates:
        counts[(date.month - first_month + 12) % 12] += 1.0
    if len(dates) < 10:
        return None
    starts = _block_month_starts(first_month)
    total = sum(counts)
    statistic = 0.0
    for i in range(12):
        expected = total * (starts[i + 1] - starts[i]) / float(_BLOCK_DAYS)
        statistic += (counts[i] - expected) ** 2 / expected
    valleys = None if statistic <= _FLAT_CHI_SQUARE else _seasonal_valleys(counts)
    if valleys is None:
        return None
    points = []
    for valley, low, high in ((valleys[0], 1.0, 251.0), (valleys[1], 200.0, 367.0)):
        value = 0.5 * (starts[valley] + starts[valley + 1])
        lower = max(low, float(starts[max(0, valley - 2)]))
        upper = min(high, float(starts[min(12, valley + 3)]))
        if value < lower or value >= upper or lower >= upper:
            return None
        points.append(int(math.floor(value)))
    return (points[0], points[1]) if points[0] < points[1] else None


# -- the basin parent ---------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class TailSplice:
    """Where a basin parent fitted to pooled pairs takes over from the catalog's own pairs (``BasinParentFit.splice``).

    Below the threshold ``u`` the catalog's pairs keep their rates; above it the parent's event law holds. The event-rate
    curve of the spliced law is continuous at ``u`` when the parent's rate equals the catalog's rate of pairs above it.

    Parameters
    ----------
    threshold : float
        The splice point ``u``, which is also the design's ``minimum_pattern_depth``.
    parent_rate : float
        The parent's event rate ``lambda`` above ``u`` per year.
    catalog_rate_above_threshold : float
        The catalog's rate of pairs strictly above ``u`` per year, ``R * sum_{D > u} p``.
    rate_gap : float
        ``|parent_rate / catalog_rate_above_threshold - 1|``, zero for a fit of this table.
    deepest_pair_depth : float
        The deepest pair's critical-duration basin-average depth (its exact-order depth, ``pair_peak``).
    rate_share_above_deepest_pair : float
        The parent's event survival at ``deepest_pair_depth``: the share of its rate no observed pattern reached
        without scaling up.
    annual_probability_above_deepest_pair : float
        ``1 - exp(-parent_rate * rate_share_above_deepest_pair)``.
    """

    threshold: float
    parent_rate: float
    catalog_rate_above_threshold: float
    rate_gap: float
    deepest_pair_depth: float
    rate_share_above_deepest_pair: float
    annual_probability_above_deepest_pair: float

    def to_dict(self) -> dict[str, float]:
        """Return the splice as plain values for a record.

        Returns
        -------
        dict
            Every field by name.
        """
        return {"threshold": self.threshold, "parent_rate": self.parent_rate,
                "catalog_rate_above_threshold": self.catalog_rate_above_threshold, "rate_gap": self.rate_gap,
                "deepest_pair_depth": self.deepest_pair_depth,
                "rate_share_above_deepest_pair": self.rate_share_above_deepest_pair,
                "annual_probability_above_deepest_pair": self.annual_probability_above_deepest_pair}


@dataclass(frozen=True)
class BasinParentFit:
    """A basin-average parent fitted to pooled (storm, placement) depths: threshold, rate and tail law.

    Parameters
    ----------
    season : str
        A ``SEASONS`` token.
    threshold : float
        The threshold ``u``, in ``depth_units``; the pairs strictly above it are fitted.
    rate : float
        ``lambda = R * exceedance_probability``, the pooled counted rate of pairs above ``u`` per year.
    operative_storm_rate : float
        The catalog's operative storm rate ``R``.
    exceedance_probability : float
        The pair probability mass strictly above ``u`` (``TranspositionDepthTable.survival``).
    components : tuple of SeasonComponent
        One component (pooled) or two (seasonal: the wrapped season first).
    storm_counts : tuple of int
        Per component, the storms with a pair above ``u``.
    change_points : tuple of int or None
        The seasonal change points ``(K1, K2)`` in block days; None when pooled.
    start_month : int
        The block (water) year's first month, which the score test's blocks and the seasons read.
    minimum_pattern_depth : float
        The parametric design's ``minimum_pattern_depth``: ``u``, so every pattern the parent scales reached it.
    depth_units : str
        The declared depth units of the table's depths.
    critical_duration_hours : float
        The duration the depths apply to.
    log_likelihood : float
        The maximized point-process log likelihood, the pair probabilities counting events over ``1 / R`` years.
    selection : dict or None
        The score test's record (``ThresholdSelection.to_dict``); None for a stated threshold.
    catalog_fingerprint : str
        The fitted catalog's content fingerprint.
    table_fingerprint : str
        The depth table's context fingerprint.
    change_point_rule : str or None, default None
        Where ``change_points`` came from: ``"valley-months"`` (``season_change_points``, the histogram rule) or
        ``"stated"`` (the caller's ``change_points``); None when pooled.
    """

    season: str
    threshold: float
    rate: float
    operative_storm_rate: float
    exceedance_probability: float
    components: tuple[SeasonComponent, ...]
    storm_counts: tuple[int, ...]
    change_points: tuple[int, int] | None
    start_month: int
    minimum_pattern_depth: float
    depth_units: str
    critical_duration_hours: float
    log_likelihood: float
    selection: dict | None
    catalog_fingerprint: str
    table_fingerprint: str
    change_point_rule: str | None = None

    def annual_distribution(self) -> GeneralizedExtremeValue | CompetingRisks:
        """Return the law of the annual maximum basin-average depth.

        Returns
        -------
        pynumerics.distributions.GeneralizedExtremeValue or pynumerics.distributions.CompetingRisks
            Pooled: the GEV of the Poisson-GPD map at ``rate``. Seasonal: the maximum of the seasons' annual GEVs.
        """
        if self.season == "pooled":
            location, scale, shape = self.components[0].annual_gev
            return GeneralizedExtremeValue(location, scale, -shape)
        return annual_competing_risks(self.components)

    def definition(self) -> RainfallParentDefinition:
        """Return the parent as the event samplers take it.

        Returns
        -------
        stochastics.sampling.parent.RainfallParentDefinition
            Pooled: ``pot_gpd(u, scale, shape, rate, critical_duration_hours, depth_units)``, whose reference rate
            ``rate`` ``resolve`` requires of the catalog's operative rate. Seasonal: ``annual_distribution`` of the
            ``CompetingRisks`` maximum of the seasons' annual GEVs; at the operative rate ``rate`` (the sum of the
            seasons' annual rates) its annual CDF at ``u`` is ``exp(-rate)``, so it resolves at threshold ``u``. Bind
            either to ``rated_catalog``.
        """
        # Imported here: stochastics.sampling.parent imports this subpackage (the Poisson-GPD map).
        from stochastics.sampling.parent import RainfallParentDefinition

        if self.season != "pooled":
            return RainfallParentDefinition.annual_distribution(annual_competing_risks(self.components),
                                                                self.critical_duration_hours, self.depth_units)
        component = self.components[0]
        return RainfallParentDefinition.pot_gpd(self.threshold, component.scale, component.shape, self.rate,
                                                self.critical_duration_hours, self.depth_units)

    def rated_catalog(self, catalog: StormCatalog) -> StormCatalog:
        """Return the fitted catalog with its operative rate set to the parent's rate.

        Parameters
        ----------
        catalog : stochastics.catalog.StormCatalog
            The catalog the parent was fitted on.

        Returns
        -------
        stochastics.catalog.StormCatalog
            The catalog at ``rate`` with ``"user_specified"`` provenance; ``definition()`` resolves against it.

        Raises
        ------
        ValueError
            If the catalog's content fingerprint is not the fitted one.
        """
        if catalog.content_fingerprint != self.catalog_fingerprint:
            raise ValueError("The catalog's content fingerprint is not the fitted catalog's; re-rate the catalog the "
                             "parent was fitted on.")
        return catalog.with_arrival_rate(self.rate, "user_specified")

    def splice(self, table: TranspositionDepthTable) -> TailSplice:
        """Report where the parent takes over from the catalog's pairs, and the rate above the deepest pair.

        Parameters
        ----------
        table : TranspositionDepthTable
            The pair table the parent was fitted to (its context fingerprint is the fit's ``table_fingerprint``).

        Returns
        -------
        TailSplice
            The splice at ``threshold``: the parent's rate, the catalog's rate of pairs above it, their relative gap,
            and the parent's event survival and annual probability above the deepest pair.

        Raises
        ------
        ValueError
            If the table is not the fitted one.
        """
        if table.context_fingerprint != self.table_fingerprint:
            raise ValueError("The depth table is not the one the parent was fitted to (its context fingerprint "
                             "differs); pass the fitted table.")
        u = self.threshold
        above = table.catalog.operative_arrival_rate * table.survival(u, "strict")
        deepest = float(table.pair_peak(int(np.argmax(table.depths)))[0])
        event = self.definition().resolve(self.rated_catalog(table.catalog))
        share = event.survival(deepest)
        return TailSplice(u, self.rate, above, abs(self.rate / above - 1.0), deepest, share,
                          -math.expm1(-self.rate * share))

    def check_design(self, design: Any) -> None:
        """Refuse a parametric design that does not splice this parent at its threshold.

        The design rule of the pooled parent: the catalog's pairs keep their rates up to ``u`` and the parent scales
        only patterns that reached ``u``, so the design must scale this fit's ``definition()`` with
        ``minimum_pattern_depth = u`` (``minimum_pattern_depth``). Another cutoff would scale patterns from below
        ``u`` up to the parent's magnitudes, or drop eligible ones, and the parametric curve would not be the one
        spliced curve the tables and routed events read.

        Parameters
        ----------
        design : stochastics.transposition.designs.ParametricTranspositionDesign
            The design.

        Raises
        ------
        TypeError
            If ``design`` is not a ``ParametricTranspositionDesign``.
        ValueError
            If the design scales another parent, or its ``minimum_pattern_depth`` is not ``u``.
        """
        # Imported here: the designs module imports this subpackage.
        from stochastics.transposition.designs import ParametricTranspositionDesign

        if not isinstance(design, ParametricTranspositionDesign):
            raise TypeError(f"design must be a ParametricTranspositionDesign; got {type(design).__name__}.")
        if design.parent_definition.to_xml() != self.definition().to_xml():
            raise ValueError("The design scales another parent than this basin-parent fit; build it from "
                             "BasinParentFit.definition().")
        if design.minimum_pattern_depth != self.minimum_pattern_depth:
            raise ValueError(f"The pooled parent splices at its threshold u = {self.minimum_pattern_depth!r}: the "
                             f"design's minimum_pattern_depth must be u; got {design.minimum_pattern_depth!r}.")

    def to_dict(self) -> dict[str, Any]:
        """Return the fit as plain values for a record.

        Returns
        -------
        dict
            ``method`` (``"basin-parent"``) and every field, the components through ``SeasonComponent.to_dict``.
        """
        return {"method": "basin-parent", "season": self.season, "threshold": self.threshold, "rate": self.rate,
                "operative_storm_rate": self.operative_storm_rate,
                "exceedance_probability": self.exceedance_probability,
                "components": [c.to_dict() for c in self.components], "storm_counts": list(self.storm_counts),
                "change_points": None if self.change_points is None else list(self.change_points),
                "start_month": self.start_month, "minimum_pattern_depth": self.minimum_pattern_depth,
                "depth_units": self.depth_units, "critical_duration_hours": self.critical_duration_hours,
                "log_likelihood": self.log_likelihood, "selection": self.selection,
                "catalog_fingerprint": self.catalog_fingerprint, "table_fingerprint": self.table_fingerprint,
                "change_point_rule": self.change_point_rule}

    @classmethod
    def from_dict(cls, record: Mapping[str, Any]) -> BasinParentFit:
        """Rebuild a fit from ``to_dict``.

        Parameters
        ----------
        record : mapping
            A ``to_dict`` record.

        Returns
        -------
        BasinParentFit
            The fit.

        Raises
        ------
        ValueError
            If the record is not a basin-parent record.
        """
        if record.get("method") != "basin-parent" or record.get("season") not in SEASONS:
            raise ValueError("record is not a basin-parent record.")
        points = record["change_points"]
        return cls(record["season"], float(record["threshold"]), float(record["rate"]),
                   float(record["operative_storm_rate"]), float(record["exceedance_probability"]),
                   tuple(SeasonComponent.from_dict(c) for c in record["components"]),
                   tuple(int(c) for c in record["storm_counts"]),
                   None if points is None else (int(points[0]), int(points[1])), int(record["start_month"]),
                   float(record["minimum_pattern_depth"]), str(record["depth_units"]),
                   float(record["critical_duration_hours"]), float(record["log_likelihood"]), record["selection"],
                   str(record["catalog_fingerprint"]), str(record["table_fingerprint"]),
                   record.get("change_point_rule"))


def _water_year(date: datetime, start_month: int) -> int:
    """The block year of a date, named by the calendar year it ends in."""
    return date.year + 1 if start_month > 1 and date.month >= start_month else date.year


def _select_threshold(table: TranspositionDepthTable, dates: list[datetime], candidates: Sequence[float] | None,
                      bin_width: float, start_month: int, block_years: Sequence[int] | None) -> tuple[float, dict]:
    """Return the score test's threshold of the pairs and its record, or refuse a test no candidate passes."""
    if candidates is None:
        raise ValueError("threshold 'score-test' needs candidates: ascending thresholds on the bin_width grid.")
    storm_years = [_water_year(d, start_month) for d in dates]
    years = (list(range(min(storm_years), max(storm_years) + 1)) if block_years is None
             else sorted(int(y) for y in block_years))
    index = {year: i for i, year in enumerate(years)}
    outside = [y for y in storm_years if y not in index]
    if outside:
        raise ValueError(f"block_years must hold the water year of every storm; {outside[0]} is missing.")
    storm_blocks = np.array([index[y] for y in storm_years], dtype=np.int64)
    selection = score_test_threshold(table.depths, storm_blocks[table.storm_indices], candidates, bin_width=bin_width,
                                     block_count=len(years), weights=table.nominal_probabilities,
                                     groups=table.storm_indices)
    if selection.threshold is None:
        path = ", ".join(f"{u:g} (p {p:.3g})" for u, p in selection.path)
        raise ValueError(f"threshold score-test: no candidate reaches p {selection.line:g} ({path}); add higher "
                         "candidates or state the threshold.")
    return float(selection.threshold), selection.to_dict()


def _stated_change_points(change_points: Sequence[int], season: str) -> tuple[int, int]:
    """Return stated change points as ``(K1, K2)``, or refuse them for a pooled fit or outside the block year."""
    if season != "seasonal":
        raise ValueError("change_points apply to season 'seasonal' only.")
    points = tuple(change_points)
    if (len(points) != 2 or not all(isinstance(k, (int, np.integer)) and not isinstance(k, bool) for k in points)
            or not 1 <= points[0] < points[1] <= _BLOCK_DAYS + 1):
        raise ValueError(f"change_points must be two whole block days 1 <= K1 < K2 <= {_BLOCK_DAYS + 1}; got "
                         f"{change_points!r}.")
    return int(points[0]), int(points[1])


def fit_basin_parent(table: TranspositionDepthTable | ResponseKernels, *, threshold: float | str, depth_units: str,
                     season: str = "pooled", candidates: Sequence[float] | None = None, bin_width: float = 0.01,
                     critical_duration_hours: float | None = None, start_month: int = 10,
                     block_years: Sequence[int] | None = None, minimum_storms: int = 10,
                     change_points: Sequence[int] | None = None,
                     depth_method: str | None = None) -> BasinParentFit:
    """Fit the basin-average parent to the pooled (storm, placement) depths of a depth table.

    Parameters
    ----------
    table : TranspositionDepthTable or ResponseKernels
        The pairs, their depths and nominal probabilities; kernels are enumerated at ``critical_duration_hours``
        (``TranspositionDepthTable.create``).
    threshold : float or "score-test"
        A stated threshold, or the blocked score test over ``candidates`` with the pairs weighted by their probability
        and blocked by their storm's water year (``score_test_threshold``).
    depth_units : str
        The declared units of the table's depths (no conversion is performed).
    season : {"pooled", "seasonal"}, default "pooled"
        One GPD above the threshold, or the two-season point process split at ``season_change_points`` of the dates of
        the storms with a pair above the threshold.
    candidates : sequence of float, optional
        The score test's ascending candidate thresholds, each a whole number of ``bin_width``.
    bin_width : float, default 0.01
        The score test's bin width, in ``depth_units``.
    critical_duration_hours : float, optional
        The duration to enumerate kernels at; with a table, None or the table's own duration. Whole-block tables take
        the catalog's duration.
    start_month : int, default 10
        The block year's first month (October: the water year), for the score test's blocks and the seasons.
    block_years : sequence of int, optional
        The complete observed block years, empty ones included, named by the calendar year they end in. Default every
        year from the first storm's to the last storm's.
    minimum_storms : int, default 10
        The fewest storms with a pair above the threshold the fit accepts (per season when seasonal).
    change_points : sequence of two int, optional
        Stated seasonal change points ``(K1, K2)`` in block days, ``1 <= K1 < K2 <= 367``, used instead of
        ``season_change_points`` (whose flat-count and two-peak tests are then skipped); season one is the wrapped
        season, block days ``< K1`` or ``>= K2``, so ``K2 = 367`` makes it the days before ``K1``. Recorded with
        ``change_point_rule = "stated"``. Seasonal fits only.
    depth_method : {"exact", "fft"}, optional
        How kernels are enumerated (``stochastics.transposition.depth_table.DEPTH_METHODS``): default ``fft`` at a
        critical duration (the parametric path's table, depths to round-off) and ``exact`` for whole blocks; ignored
        with a table.

    Returns
    -------
    BasinParentFit
        The threshold, the rate, the fitted law and its records.

    Raises
    ------
    ValueError
        If the season, threshold or candidates are invalid, the threshold is negative or not below the deepest pair,
        too few storms reach above it, the seasonal split finds no two seasons, stated change points are not two
        whole block days ``1 <= K1 < K2 <= 367`` or are given to a pooled fit, or a fit fails.
    TypeError
        If ``table`` is neither a depth table nor kernels.
    """
    if season not in SEASONS:
        raise ValueError(f"season must be one of {SEASONS}; got {season!r}.")
    stated = None if change_points is None else _stated_change_points(change_points, season)
    if isinstance(table, ResponseKernels):
        method = depth_method if depth_method is not None else "exact" if critical_duration_hours is None else "fft"
        table = TranspositionDepthTable.create(table, critical_duration_hours, method=method)
    elif not isinstance(table, TranspositionDepthTable):
        raise TypeError(f"table must be a TranspositionDepthTable or ResponseKernels; got {type(table).__name__}.")
    elif critical_duration_hours is not None and critical_duration_hours != table.critical_duration_hours:
        raise ValueError(f"critical_duration_hours {critical_duration_hours!r} is not the table's "
                         f"{table.critical_duration_hours!r}.")
    catalog = table.catalog
    hours = table.critical_duration_hours if table.critical_duration_hours is not None else catalog.duration_hours
    dates = [storm.storm_date for storm in catalog.storms]
    depths, probabilities = table.depths, table.nominal_probabilities
    selection = None
    if threshold == _SCORE_TEST:
        u, selection = _select_threshold(table, dates, candidates, bin_width, start_month, block_years)
    elif isinstance(threshold, str):
        raise ValueError(f"threshold must be a depth or {_SCORE_TEST!r}; got {threshold!r}.")
    else:
        u = float(threshold)
    if not (math.isfinite(u) and 0.0 <= u < float(depths.max())):
        raise ValueError(f"threshold {u!r} must be non-negative and below the deepest pair, {float(depths.max())!r}.")
    above = depths > u
    x, w, storms = depths[above], probabilities[above], table.storm_indices[above]
    rate_of_storms = catalog.operative_arrival_rate
    if season == "pooled":
        seasons = np.zeros(x.size, dtype=np.int64)
        fractions: tuple[float, ...] = (1.0,)
        points = None
        rule = None
    else:
        reached = np.unique(storms)
        points = stated if stated is not None else season_change_points([dates[s] for s in reached], start_month)
        rule = "stated" if stated is not None else "valley-months"
        if points is None:
            raise ValueError("season 'seasonal' needs two seasons: the monthly counts of the storms above the threshold "
                             "are flat, too few or show no two separated peaks; fit 'pooled' or state "
                             "change_points.")
        k1, k2 = points
        days = np.array([block_day(d, start_month) for d in dates], dtype=np.int64)
        storm_season = np.where((days < k1) | (days >= k2), 0, 1)
        seasons = storm_season[storms]
        fractions = ((k1 + _BLOCK_DAYS - k2) / float(_BLOCK_DAYS), (k2 - k1) / float(_BLOCK_DAYS))
    storm_counts = tuple(int(np.unique(storms[seasons == j]).size) for j in range(len(fractions)))
    if min(storm_counts) < minimum_storms:
        raise ValueError(f"too few storms reach above the threshold {u!r}: {list(storm_counts)} per component, at least "
                         f"{minimum_storms} required.")
    # The pair probabilities count events over 1 / R years: the GPD fits see the probabilities themselves.
    exposure = 1.0 / rate_of_storms
    components = fit_point_process(x, w, seasons, u, exposure, fractions)
    log_likelihood = point_process_log_likelihood(x, w, seasons, u, exposure, [c.gev for c in components], fractions)
    survival = table.survival(u, "strict")
    return BasinParentFit(season, u, rate_of_storms * survival, rate_of_storms, survival, components, storm_counts,
                          points, int(start_month), u, depth_units, float(hours), log_likelihood, selection,
                          catalog.content_fingerprint, table.context_fingerprint, rule)
