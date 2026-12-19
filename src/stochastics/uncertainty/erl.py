"""The effective record length of an SST catalog: the arithmetic of the SST pre-process's measure.

The study step ``stochastics.study.sst_steps.erl`` builds the passes and the tables and calls this module; nothing else
estimates a record length. With Y the record's years, rho_bar_eff the pooled-exceedance dispersion (``pooled_record``: the
weighted mean over AEP 0.95 to 0.05 of Var / E of each record year's summed storm exceedance) and H the true between-placement
variance of L-CV over its at-site sampling variance (``guarded_reading``),

    at H = 0:   ERL = max(Y, Y / rho_bar_eff),
    with H:     ERL = Y (1 - rho + H) / (rho (1 - rho) + H),   rho = min(1, rho_bar_eff).

The functions of the provisional measure (``read``, ``interval``, ``mean_correlation``: rho the mean pair correlation of
annual maxima on Normal scores) are kept for its diagnostic radial reading and its migration test. The formulation, what is
graded and its limits are on the technical-reference page *Effective record length*.
"""

from __future__ import annotations

import math

import numpy as np
from pynumerics.distributions import standard_z
from pynumerics.statistics import ranks

__all__ = [
    "GRADED_AEPS", "GRADED_WEIGHTS", "INTERVAL_Z", "KAPPA_MIN_CAPABLE", "JACKKNIFE_DELETE", "JACKKNIFE_DRAWS", "JACKKNIFE_SPLITS", "MIN_YEARS", "SAMPLING_DRAWS",
    "SPLITS", "between_variance", "curve_levels", "dependence_years", "detrended", "effective_years", "exceedance", "guarded",
    "guarded_between_variance", "guarded_interval", "guarded_reading", "guarded_sampling_variance", "half_splits", "interval", "jackknife_keep", "l_moment_ratio",
    "mean_correlation", "overlap_curve", "pooled_dispersion", "pooled_overlap", "pooled_record", "read", "record_maxima", "sampling_variance", "storm_rate_c",
    "varying", "weighted_dispersion", "yearly_exceedance",
]

SPLITS = 60
"""The disjoint-year half splits behind the between-placement variance, by default."""

SAMPLING_DRAWS = 150
"""The year resamples behind the at-site sampling variance, by default."""

JACKKNIFE_DRAWS, JACKKNIFE_DELETE, JACKKNIFE_SPLITS = 120, 0.2, 12
"""The delete-d jackknife of the between-placement variance, d the nearest whole number to ``JACKKNIFE_DELETE`` of the record's
years (delete-9 of 45 years); the draws by default."""

MIN_YEARS = 10
"""The fewest record years the measure reads; the jackknife then keeps at least 8 and deletes at least 2."""

INTERVAL_Z = 1.645
"""The Normal point of the 90 % interval on the between-placement variance."""


def l_moment_ratio(values: np.ndarray) -> np.ndarray:
    """Return L-CV, the second L-moment over the mean, of each column.

    Parameters
    ----------
    values : numpy.ndarray
        The annual maxima, ``(years, sites)``.

    Returns
    -------
    numpy.ndarray
        L-CV per site.
    """
    ordered = np.sort(values, axis=0)
    weight = (np.arange(ordered.shape[0]) / (ordered.shape[0] - 1))[:, None]
    mean = ordered.mean(axis=0)
    return (2.0 * (ordered * weight).mean(axis=0) - mean) / mean


def mean_correlation(values: np.ndarray) -> float:
    """Return the mean correlation of all site pairs, self-pairs included, on Normal scores.

    It is the variance of the mean standardized score over the sites, so no pair is formed.

    Parameters
    ----------
    values : numpy.ndarray
        The annual maxima, ``(years, sites)``.

    Returns
    -------
    float
        The mean correlation, at most 1 (identical columns can read 1 ulp above it); 1 for one site.
    """
    positions = np.column_stack([ranks(column) for column in values.T]) / (values.shape[0] + 1)
    scores = np.asarray(standard_z(positions), dtype=np.float64)
    scores = (scores - scores.mean(axis=0)) / scores.std(axis=0, ddof=1)
    return min(float(scores.mean(axis=1).var(ddof=1)), 1.0)


def half_splits(rng: np.random.Generator, years: int, count: int) -> list[tuple[np.ndarray, np.ndarray]]:
    """Return random disjoint halves of the years.

    Parameters
    ----------
    rng : numpy.random.Generator
        The stream of the permutations.
    years : int
        The record's years.
    count : int
        The splits.

    Returns
    -------
    list of tuple of numpy.ndarray
        Each split's two sets of year indices; with an odd count of years the second holds one more.
    """
    out = []
    for _ in range(count):
        order = rng.permutation(years)
        out.append((order[:years // 2], order[years // 2:]))
    return out


def between_variance(values: np.ndarray, splits: list[tuple[np.ndarray, np.ndarray]]) -> float:
    """Return the true between-placement variance of L-CV, the covariance across placements of its value in disjoint years.

    Sampling noise in two disjoint sets of years is independent, so nothing is subtracted and no spatial sampling model is
    needed. The value is negative with sampling noise when the true spread is small, and is floored by the caller.

    Parameters
    ----------
    values : numpy.ndarray
        The annual maxima, ``(years, sites)``.
    splits : list of tuple
        The disjoint halves.

    Returns
    -------
    float
        The mean covariance over the splits.
    """
    covariance = []
    for first, second in splits:
        a, b = l_moment_ratio(values[first]), l_moment_ratio(values[second])
        covariance.append(float(((a - a.mean()) * (b - b.mean())).sum() / (a.size - 1)))
    return float(np.mean(covariance))


def sampling_variance(values: np.ndarray, draws: np.ndarray) -> float:
    """Return the at-site sampling variance of L-CV by year resampling, the mean over the sites.

    Parameters
    ----------
    values : numpy.ndarray
        The annual maxima, ``(years, sites)``.
    draws : numpy.ndarray
        The resampled year indices, ``(resamples, years)``.

    Returns
    -------
    float
        The variance of each site's L-CV over the resamples, averaged over the sites.
    """
    replicates = np.stack([l_moment_ratio(values[draw]) for draw in draws])
    return float(replicates.var(axis=0, ddof=1).mean())


def effective_years(years: float, rho: float, heterogeneity: float) -> float:
    """Return the effective record length of the best mix of the at-site record and the pool.

    The form was derived for rho in (0, 1]. A dispersion rho_bar_eff above 1 (over-dispersed yearly counts) is read as 1
    inside it, so the form reads Y there; at H = 0 it is then max(Y, Y / rho) exactly.

    Parameters
    ----------
    years : float
        The record's years, Y.
    rho : float
        The dispersion rho_bar_eff (or the mean correlation), positive and finite; read as min(1, rho).
    heterogeneity : float
        H, at least 0.

    Returns
    -------
    float
        Y (1 - rho + H) / (rho (1 - rho) + H); Y at rho >= 1.

    Raises
    ------
    ValueError
        If rho or H is outside its range.
    """
    if not (math.isfinite(rho) and rho > 0.0) or not heterogeneity >= 0.0:
        raise ValueError(f"rho {rho} and H {heterogeneity} are outside their ranges.")
    if rho >= 1.0 or math.isinf(heterogeneity):
        return float(years)
    return years * ((1.0 - rho + heterogeneity) / (rho * (1.0 - rho) + heterogeneity))


def varying(values: np.ndarray) -> np.ndarray:
    """Return the sites whose annual maxima vary: a placement no storm reached reads zero every year and carries no information.

    Parameters
    ----------
    values : numpy.ndarray
        The annual maxima, ``(years, sites)``.

    Returns
    -------
    numpy.ndarray
        The annual maxima of the varying sites.
    """
    return values[:, np.ptp(values, axis=0) > 0.0]


def read(values: np.ndarray, rng: np.random.Generator, splits: int = SPLITS, draws: int = SAMPLING_DRAWS) -> dict[str, float]:
    """Return rho, the two variances, H, and the ERL with and without the penalty for one set of placements.

    Placements whose maxima never vary are left out (``varying``), and one placement or none reads the record's years.

    Parameters
    ----------
    values : numpy.ndarray
        The annual maxima, ``(years, sites)``.
    rng : numpy.random.Generator
        The stream of the half splits and the year resamples.
    splits : int, optional
        The half splits behind the between-placement variance.
    draws : int, optional
        The year resamples behind the at-site sampling variance.

    Returns
    -------
    dict of str to float
        ``sites``, the varying placements; ``rho``; ``tau2``, the between-placement variance floored at 0; ``v``, the sampling
        variance; ``h``, ``tau2 / v``; ``erl``, years; ``dependence``, ``Y / rho``, the ERL without the heterogeneity term.
    """
    years = values.shape[0]
    values = varying(values)
    if values.shape[1] <= 1:
        return {"sites": values.shape[1], "rho": 1.0, "tau2": 0.0, "v": 0.0, "h": 0.0, "erl": float(years), "dependence": float(years)}
    rho = mean_correlation(values)
    tau2 = max(between_variance(values, half_splits(rng, years, splits)), 0.0)
    v = sampling_variance(values, rng.integers(0, years, (draws, years)))
    return {"sites": values.shape[1], "rho": rho, "tau2": tau2, "v": v, "h": tau2 / v, "erl": effective_years(years, rho, tau2 / v), "dependence": years / rho}


def jackknife_keep(years: int) -> int:
    """Return the years a delete-d jackknife keeps, d the nearest whole number to ``JACKKNIFE_DELETE`` of the record.

    Parameters
    ----------
    years : int
        The record's years.

    Returns
    -------
    int
        The years kept, 36 of 45.

    Raises
    ------
    ValueError
        If the record holds fewer than ``MIN_YEARS`` years.
    """
    if years < MIN_YEARS:
        raise ValueError(f"The effective record length needs at least {MIN_YEARS} record years; the record holds {years}.")
    return years - max(round(JACKKNIFE_DELETE * years), 2)


def interval(values: np.ndarray, measured: dict[str, float], rng: np.random.Generator, draws: int = JACKKNIFE_DRAWS) -> tuple[float, float]:
    """Return the ERL at the between-placement variance plus and minus the Normal point of a delete-d jackknife of ``draws`` draws.

    One placement (the domain equal to the basin) reads the record's years at both ends.

    Parameters
    ----------
    values : numpy.ndarray
        The annual maxima, ``(years, sites)``.
    measured : dict of str to float
        The reading of the same values (``read``).
    rng : numpy.random.Generator
        The stream of the deletions and their half splits.
    draws : int, optional
        The jackknife draws.

    Returns
    -------
    tuple of float
        The lower and upper ERL, years.

    Raises
    ------
    ValueError
        If the record holds fewer than ``MIN_YEARS`` years and more than one placement varies.
    """
    years = values.shape[0]
    values = varying(values)
    if measured["sites"] <= 1:
        return float(years), float(years)
    keep = jackknife_keep(years)
    estimates = [between_variance(values[np.sort(rng.choice(years, keep, replace=False))], half_splits(rng, keep, JACKKNIFE_SPLITS))
                 for _ in range(draws)]
    error = float(np.sqrt(keep / (years - keep) * np.var(estimates, ddof=1)))
    low, high = (effective_years(years, measured["rho"], max(measured["tau2"] + z * error, 0.0) / measured["v"]) for z in (INTERVAL_Z, -INTERVAL_Z))
    return low, high


def detrended(values: np.ndarray) -> np.ndarray:
    """Return the annual maxima with each site's linear trend in log removed.

    The trend of a site is the least-squares slope of the log of its positive maxima; a year whose maximum is zero (no storm
    reached the site) stays zero, and a site with fewer than two positive years keeps its values.

    Parameters
    ----------
    values : numpy.ndarray
        The annual maxima, ``(years, sites)``, non-negative.

    Returns
    -------
    numpy.ndarray
        The detrended maxima, the shape of ``values``.
    """
    time_index = np.arange(values.shape[0]) - (values.shape[0] - 1) / 2.0
    positive = values > 0.0
    weight = positive.astype(float)
    count = weight.sum(axis=0)
    logs = np.log(np.where(positive, values, 1.0))
    with np.errstate(invalid="ignore", divide="ignore"):
        t_mean = (weight * time_index[:, None]).sum(axis=0) / count
        y_mean = (weight * logs).sum(axis=0) / count
        dt = time_index[:, None] - t_mean
        slope = (weight * dt * (logs - y_mean)).sum(axis=0) / (weight * dt * dt).sum(axis=0)
    slope = np.where((count >= 2) & np.isfinite(slope), slope, 0.0)
    return values * np.exp(-np.outer(time_index, slope))


def record_maxima(maxima: np.ndarray, years: np.ndarray, span: tuple[int, int]) -> np.ndarray:
    """Return the annual maxima on every year of the record, zero in a record year no catalog storm falls in.

    Parameters
    ----------
    maxima : numpy.ndarray
        The cached maxima, ``(catalog years, placements)``, one row per year that holds a storm.
    years : numpy.ndarray
        The catalog years of the rows.
    span : tuple of int
        The record's first and last years, inclusive.

    Returns
    -------
    numpy.ndarray
        The maxima, ``(span[1] - span[0] + 1, placements)``, as float, never negative.
    """
    record = np.arange(span[0], span[1] + 1)
    out = np.zeros((record.size, maxima.shape[1]))
    kept = (years >= span[0]) & (years <= span[1])
    out[np.asarray(years[kept], dtype=np.int64) - span[0]] = np.maximum(maxima[kept].astype(float), 0.0)
    return out


# ---------------------------------------------------------------------------------------------------------------------------
# The pooled-exceedance dispersion rho_eff, the overlap curve kappa and the storm-rate factor c, as the coverage cards graded them.

GRADED_AEPS = (0.95, 0.9, 0.8, 0.5, 0.2, 0.1, 0.05)
"""The AEPs the coverage cards graded; rho_bar_eff and kappa_bar are read here, and an interval outside them is ungraded."""

GRADED_WEIGHTS = tuple(w / 0.9 for w in (0.025, 0.075, 0.2, 0.3, 0.2, 0.075, 0.025))
"""The trapezoid weights of the graded AEPs in probability, normalized to sum to one."""


def exceedance(depths: np.ndarray, levels: np.ndarray, placement_weights: np.ndarray | None = None) -> np.ndarray:
    """Return one storm's F at each level: its share of placements (by placement probability) strictly above the level.

    Parameters
    ----------
    depths : numpy.ndarray
        The storm's depth at every placement of the curve.
    levels : numpy.ndarray
        The depths z.
    placement_weights : numpy.ndarray, optional
        Each placement's probability, any positive scale; default uniform (every study's placements).

    Returns
    -------
    numpy.ndarray
        F(z) at each level, in [0, 1].

    Raises
    ------
    ValueError
        If ``depths`` is empty, or ``placement_weights`` is not parallel to it or carries no positive mass.
    """
    depths = np.asarray(depths, dtype=np.float64).ravel()
    levels = np.asarray(levels, dtype=np.float64)
    if depths.size == 0:
        raise ValueError("depths holds no placement.")
    if placement_weights is None:
        ordered = np.sort(depths)
        return 1.0 - np.searchsorted(ordered, levels, side="right") / ordered.size
    weights = np.asarray(placement_weights, dtype=np.float64).ravel()
    if weights.shape != depths.shape or not np.all(np.isfinite(weights) & (weights >= 0.)) or not np.any(weights):
        raise ValueError("placement_weights must be parallel to depths, finite, non-negative and carry a positive mass.")
    order = np.argsort(depths, kind="stable")
    # Sum the strict tail directly. Subtracting a large prefix from one can erase a rare hit.
    tail = np.r_[np.cumsum(weights[order[::-1]] / weights.max())[::-1], 0.]
    return tail[np.searchsorted(depths[order], levels, side="right")] / tail[0]


def yearly_exceedance(table: np.ndarray, year_index: np.ndarray, years: int, storm_weights: np.ndarray | None = None) -> np.ndarray:
    """Return X_t(z): each record year's sum of its storms' F, a year with no storm reading zero.

    Parameters
    ----------
    table : numpy.ndarray
        F, ``(storms, levels)`` (``exceedance`` per storm).
    year_index : numpy.ndarray
        Each storm's record year, 0 for the first; a storm outside ``[0, years)`` is left out.
    years : int
        The record's years, Y.
    storm_weights : numpy.ndarray, optional
        Each storm's weight under the storm law, w_i = N q_i (q its mass, N the storms); default 1 (the exposure law with every
        storm equally exposed).

    Returns
    -------
    numpy.ndarray
        X, ``(years, levels)``.

    Raises
    ------
    ValueError
        If the shapes disagree or ``years`` is below 2.
    """
    table = np.asarray(table, dtype=np.float64)
    year_index = np.asarray(year_index, dtype=np.int64).ravel()
    if table.ndim != 2 or year_index.size != table.shape[0] or years < 2:
        raise ValueError("table must be (storms, levels) with one year_index per storm, and years at least 2.")
    weights = np.ones(table.shape[0]) if storm_weights is None else np.asarray(storm_weights, dtype=np.float64).ravel()
    if weights.size != table.shape[0]:
        raise ValueError("storm_weights must hold one weight per storm.")
    inside = (year_index >= 0) & (year_index < years)
    out = np.zeros((years, table.shape[1]))
    np.add.at(out, year_index[inside], table[inside] * weights[inside, None])
    return out


def pooled_dispersion(pooled: np.ndarray) -> np.ndarray:
    """Return rho_eff(z) = Var_t X_t(z) / E_t X_t(z) at each level (ddof 1), 1 where no storm exceeds the level.

    Parameters
    ----------
    pooled : numpy.ndarray
        X, ``(years, levels)`` (``yearly_exceedance``).

    Returns
    -------
    numpy.ndarray
        The dispersion rho_eff at each level: 0 where X is the same positive count every year, and 1 (the
        Poisson value) where no storm exceeds the level.
    """
    pooled = np.asarray(pooled, dtype=np.float64)
    mean = pooled.mean(axis=0)
    variance = pooled.var(axis=0, ddof=1)
    return np.where(mean > 0.0, variance / np.where(mean > 0.0, mean, 1.0), 1.0)


def weighted_dispersion(per_level: np.ndarray, weights=GRADED_WEIGHTS) -> float:
    """Return rho_bar_eff, the weighted mean of rho_eff at the graded levels.

    Parameters
    ----------
    per_level : numpy.ndarray
        The dispersion rho_eff at each graded AEP, in ``GRADED_AEPS`` order.
    weights : sequence of float, optional
        The weights, default ``GRADED_WEIGHTS``.

    Returns
    -------
    float
        The weighted dispersion rho_bar_eff.

    Raises
    ------
    ValueError
        If ``per_level`` and ``weights`` differ in length.
    """
    per_level, weights = np.asarray(per_level, dtype=np.float64).ravel(), np.asarray(weights, dtype=np.float64).ravel()
    if per_level.size != weights.size:
        raise ValueError(f"per_level holds {per_level.size} values for {weights.size} weights.")
    return float(np.dot(weights, per_level))


def overlap_curve(table: np.ndarray, tops: np.ndarray, levels: np.ndarray, storm_weights: np.ndarray | None = None) -> np.ndarray:
    """Return kappa(z) = E[F^2] / E[F] over the storms whose deepest placement exceeds z.

    Parameters
    ----------
    table : numpy.ndarray
        F, ``(storms, levels)``, read at ``levels``.
    tops : numpy.ndarray
        Each storm's deepest placement.
    levels : numpy.ndarray
        The levels of ``table``'s columns.
    storm_weights : numpy.ndarray, optional
        Each storm's weight under the storm law; default equal.

    Returns
    -------
    numpy.ndarray
        The overlap kappa at each level; NaN where no storm reaches it.
    """
    table = np.asarray(table, dtype=np.float64)
    tops, levels = np.asarray(tops, dtype=np.float64).ravel(), np.asarray(levels, dtype=np.float64).ravel()
    weights = np.ones(table.shape[0]) if storm_weights is None else np.asarray(storm_weights, dtype=np.float64).ravel()
    out = np.full(levels.size, np.nan)
    for k, z in enumerate(levels):
        capable = tops > z
        f, w = table[capable, k], weights[capable]
        first = float(np.dot(w, f))
        if capable.any() and first > 0.0:
            out[k] = float(np.dot(w, f * f)) / first
    return out


def storm_rate_c(rate: float, exposure_rates: np.ndarray) -> float:
    """Return c, the curve's storm rate over the catalog's: rate Y / N when every storm is exposed Y years.

    Parameters
    ----------
    rate : float
        The curve's arrival rate, storms a year.
    exposure_rates : numpy.ndarray
        Each catalog storm's exposure rate, one over its exposure years; their sum is the storms a year the catalog holds.

    Returns
    -------
    float
        The storm-rate factor c.

    Raises
    ------
    ValueError
        If the rate is not positive and finite or the catalog holds no exposure.
    """
    exposures = np.asarray(exposure_rates, dtype=np.float64)
    if not np.all(np.isfinite(exposures) & (exposures >= 0.)):
        raise ValueError("exposure_rates must be finite and non-negative.")
    total = float(np.sum(exposures))
    if not (math.isfinite(rate) and rate > 0.0 and math.isfinite(total) and total > 0.0):
        raise ValueError(f"rate {rate} and the catalog's storm rate {total} must be positive and finite.")
    return float(rate) / total


def dependence_years(years: float, rho: float) -> float:
    """Return the record length at H = 0: max(Y, Y / rho_bar_eff).

    Parameters
    ----------
    years : float
        The record's years, Y.
    rho : float
        The dispersion rho_bar_eff, positive and finite.

    Returns
    -------
    float
        The years; Y where rho is at least 1.

    Raises
    ------
    ValueError
        If rho is not positive and finite.
    """
    if not (math.isfinite(rho) and rho > 0.0):
        raise ValueError(f"rho {rho} must be positive and finite.")
    return max(float(years), float(years) / rho)


def pooled_record(table: np.ndarray, year_index: np.ndarray, years: int, *, placements: int, storm_weights: np.ndarray | None = None,
                  weights=GRADED_WEIGHTS) -> dict:
    """Return rho_eff at each level, rho_bar_eff and the record at H = 0, with the rule for a domain that is the basin.

    Parameters
    ----------
    table : numpy.ndarray
        F at the graded levels, ``(storms, levels)``.
    year_index : numpy.ndarray
        Each storm's record year.
    years : int
        Y.
    placements : int
        The domain's placements; one is the basin, whose record is Y by rule (its rho_bar_eff is still reported).
    storm_weights : numpy.ndarray, optional
        Each storm's weight, w_i = N q_i (``yearly_exceedance``).
    weights : sequence of float, optional
        The level weights.

    Returns
    -------
    dict
        The terms: ``per_level``, ``rho_eff``, ``years_h0``, ``clamped`` (rho_bar_eff at least 1, so the record reads Y) and ``basin_rule``.
    """
    per = pooled_dispersion(yearly_exceedance(table, year_index, years, storm_weights))
    rho = weighted_dispersion(per, weights)
    basin = placements <= 1
    return {"per_level": per, "rho_eff": rho, "years_h0": float(years) if basin else dependence_years(years, rho),
            "clamped": bool(rho >= 1.0), "basin_rule": basin}


def curve_levels(depth_arrays, *, rate: float, aeps: np.ndarray, masses: np.ndarray | None = None) -> np.ndarray:
    """Return the exact pooled curve's depth at each AEP: the smallest pair depth (or zero) whose rate above it is at most -ln(1 - p).

    Lambda(z) = rate times the storm-law mass of pairs strictly above z, each storm's mass spread over its placements.

    Parameters
    ----------
    depth_arrays : sequence of numpy.ndarray
        Each storm's depth at every placement.
    rate : float
        Storms a year.
    aeps : numpy.ndarray
        The AEPs, in (0, 1).
    masses : numpy.ndarray, optional
        Each storm's mass, summing to one; default equal.

    Returns
    -------
    numpy.ndarray
        The depth at each AEP.
    """
    from stochastics.transposition import enumeration

    arrays = [np.asarray(a, dtype=np.float64).ravel() for a in depth_arrays]
    z, cumulative = enumeration.pooled_exceedance(arrays, enumeration.pair_weights(np.array([a.size for a in arrays]), masses))
    strict = np.concatenate([[0.0], cumulative[:-1]])  # the mass strictly above each distinct depth, descending
    candidates = np.concatenate([[0.0], z[::-1]])
    rates = rate * np.concatenate([[float(cumulative[-1])], strict[::-1]])
    targets = -np.log1p(-np.asarray(aeps, dtype=np.float64))
    index = np.searchsorted(-rates, -targets, side="left")
    return candidates[np.minimum(index, candidates.size - 1)]


def guarded(values: np.ndarray, min_years: int = MIN_YEARS) -> tuple[np.ndarray, int]:
    """Return the placements H reads: those wet (annual maximum above zero) in at least ``min_years`` record years.

    Parameters
    ----------
    values : numpy.ndarray
        The annual maxima, ``(years, sites)``.
    min_years : int, optional
        The fewest wet years, default ``MIN_YEARS``.

    Returns
    -------
    kept : numpy.ndarray
        The annual maxima of the kept placements.
    removed : int
        How many placements the guard removed.
    """
    wet = (np.asarray(values) > 0.0).sum(axis=0) >= min_years
    return values[:, wet], int((~wet).sum())


def guarded_sampling_variance(values: np.ndarray, draws: np.ndarray) -> tuple[float, int]:
    """Return the at-site sampling variance of L-CV with the resamples that leave a placement dry skipped at that placement.

    With no dry resample it is ``sampling_variance`` exactly.

    Parameters
    ----------
    values : numpy.ndarray
        The annual maxima, ``(years, sites)``.
    draws : numpy.ndarray
        The resampled year indices, ``(resamples, years)``.

    Returns
    -------
    variance : float
        The mean over the sites of each site's variance over its kept resamples (a site with fewer than two is left out).
    skipped : int
        The (resample, placement) pairs skipped.
    """
    with np.errstate(invalid="ignore", divide="ignore"):
        replicates = np.stack([l_moment_ratio(values[draw]) for draw in draws])
    dry = ~np.isfinite(replicates)
    if not dry.any():
        return float(replicates.var(axis=0, ddof=1).mean()), 0
    kept = (~dry).sum(axis=0) >= 2
    return float(np.nanvar(replicates[:, kept], axis=0, ddof=1).mean()), int(dry.sum())


def guarded_between_variance(values: np.ndarray, splits: list[tuple[np.ndarray, np.ndarray]]) -> tuple[float, int]:
    """Return ``between_variance`` with a half split that leaves a placement dry skipped at that placement.

    With no dry split it is ``between_variance`` exactly.

    Parameters
    ----------
    values : numpy.ndarray
        The annual maxima, ``(years, sites)``.
    splits : list of tuple
        The disjoint halves.

    Returns
    -------
    variance : float
        The mean covariance over the splits; NaN when no split keeps two placements.
    skipped : int
        The (split, placement) pairs skipped.
    """
    covariance, skipped = [], 0
    for first, second in splits:
        with np.errstate(invalid="ignore", divide="ignore"):
            a, b = l_moment_ratio(values[first]), l_moment_ratio(values[second])
        both = np.isfinite(a) & np.isfinite(b)
        skipped += int((~both).sum())
        a, b = a[both], b[both]
        if a.size >= 2:
            covariance.append(float(((a - a.mean()) * (b - b.mean())).sum() / (a.size - 1)))
    return (float(np.mean(covariance)) if covariance else math.nan), skipped


def guarded_reading(values: np.ndarray, rng: np.random.Generator, splits: int = SPLITS, draws: int = SAMPLING_DRAWS,
                    min_years: int = MIN_YEARS) -> dict:
    """Return H = tau2 / v on the placements the guard keeps, with the guard's counts.

    Placements wet in fewer than ``min_years`` record years are removed (``guarded``); a half split or a resample that leaves a
    kept placement dry is skipped at that placement (``guarded_between_variance``, ``guarded_sampling_variance``). One kept
    placement or none reads H = 0.

    Parameters
    ----------
    values : numpy.ndarray
        The annual maxima, ``(years, sites)``.
    rng : numpy.random.Generator
        The stream of the half splits and the year resamples.
    splits : int, optional
        The half splits.
    draws : int, optional
        The year resamples.
    min_years : int, optional
        The fewest wet years a placement needs.

    Returns
    -------
    dict
        ``sites`` (kept), ``removed``, ``skipped_splits``, ``skipped_resamples``, ``tau2`` (floored at 0), ``v``, ``h`` and
        ``values`` (the kept maxima).
    """
    years = values.shape[0]
    kept, removed = guarded(values, min_years)
    out = {"sites": kept.shape[1], "removed": removed, "skipped_splits": 0, "skipped_resamples": 0, "tau2": 0.0, "v": 0.0, "h": 0.0,
           "values": kept}
    if kept.shape[1] <= 1:
        return out
    tau2, skipped_splits = guarded_between_variance(kept, half_splits(rng, years, splits))
    v, skipped_resamples = guarded_sampling_variance(kept, rng.integers(0, years, (draws, years)))
    tau2 = max(tau2, 0.0) if math.isfinite(tau2) else 0.0
    out.update(skipped_splits=skipped_splits, skipped_resamples=skipped_resamples, tau2=tau2, v=v,
               h=tau2 / v if v > 0.0 else 0.0)
    return out


def guarded_interval(reading: dict, rho: float, rng: np.random.Generator, draws: int = JACKKNIFE_DRAWS) -> tuple[float, float]:
    """Return the form with H at tau2 plus and minus the Normal point of a delete-d jackknife, on the guard's placements.

    Parameters
    ----------
    reading : dict
        The ``guarded_reading`` of the same values.
    rho : float
        The dispersion rho_bar_eff (read as min(1, rho) inside the form).
    rng : numpy.random.Generator
        The stream of the deletions and their half splits.
    draws : int, optional
        The jackknife draws.

    Returns
    -------
    tuple of float
        The lower and upper record length, years; the form at H itself at both ends with one kept placement or no sampling variance.
    """
    kept = reading["values"]
    years = kept.shape[0]
    at_h = effective_years(years, rho, reading["h"])
    if reading["sites"] <= 1 or not reading["v"] > 0.0:
        return at_h, at_h
    keep = jackknife_keep(years)
    estimates = [guarded_between_variance(kept[np.sort(rng.choice(years, keep, replace=False))], half_splits(rng, keep, JACKKNIFE_SPLITS))[0]
                 for _ in range(draws)]
    estimates = np.asarray(estimates, dtype=np.float64)
    estimates = estimates[np.isfinite(estimates)]
    if estimates.size < 2:
        return at_h, at_h
    error = float(np.sqrt(keep / (years - keep) * np.var(estimates, ddof=1)))
    low, high = (effective_years(years, rho, max(reading["tau2"] + z * error, 0.0) / reading["v"]) for z in (INTERVAL_Z, -INTERVAL_Z))
    return low, high


KAPPA_MIN_CAPABLE = 40
"""The fewest capable storms (storms whose deepest placement exceeds the level) the overlap curve is read on at a level."""


def pooled_overlap(kappa: np.ndarray, capable: np.ndarray, levels: np.ndarray, minimum: int = KAPPA_MIN_CAPABLE) -> tuple[np.ndarray, np.ndarray]:
    """Return the overlap curve with its rare levels pooled down: kappa read where at least ``minimum`` storms are capable.

    At a level with at least ``minimum`` capable storms kappa is its own. At a rarer level it is read at the deepest level no
    deeper than it that still holds ``minimum`` capable storms; where no level does, at the shallowest level. kappa is read
    once on the study's catalog. The minimum of 40 was chosen on two study basins and is a count of storms, not an effective
    sample size; pooling down is conservative only where kappa falls with depth, and levels rarer than AEP 0.05 pool further
    from their own depth.

    Parameters
    ----------
    kappa : numpy.ndarray
        The overlap curve at each level (``overlap_curve``).
    capable : numpy.ndarray
        The capable storms at each level.
    levels : numpy.ndarray
        The levels' depths; NaN where the curve does not reach a level.
    minimum : int, optional
        The fewest capable storms, default ``KAPPA_MIN_CAPABLE``.

    Returns
    -------
    kappa : numpy.ndarray
        The kappa each level reads; NaN where its level is NaN.
    depth : numpy.ndarray
        The depth each level's kappa was read at.
    """
    kappa, capable, levels = (np.asarray(a, dtype=np.float64).ravel() for a in (kappa, capable, levels))
    used, depth = np.full(kappa.shape, np.nan), np.full(kappa.shape, np.nan)
    reached = np.isfinite(levels) & np.isfinite(kappa)
    if not reached.any():
        return used, depth
    enough = reached & (capable >= minimum)
    shallowest = int(np.flatnonzero(reached)[np.argmin(levels[reached])])
    for q in np.flatnonzero(np.isfinite(levels)):
        candidates = np.flatnonzero(enough & (levels <= levels[q]))
        source = int(candidates[np.argmax(levels[candidates])]) if candidates.size else shallowest
        used[q], depth[q] = kappa[source], levels[source]
    return used, depth
