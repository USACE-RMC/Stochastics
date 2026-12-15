"""POT events on the placement cube: which windows are events, at a site or over the domain, and the counted rate they give.

At one placement ``x`` the 72-hour depth ``D(t, x)`` is one series, and classical POT applies to it. Pooled over the placements, the rate
above ``q`` is the mean of each placement's own count rate, which is space for time. Two event rules are measured on the same cube:

``site_event_mask``    a window is an event at ``x`` when it is the deepest there within ``separation_days``. The rule needs no line, so moving a
                       line cannot change the curve above it, and it runs alike at every depth. Two storms a few days apart in different parts
                       of the domain are two events, each at its own placements.
``domain_event_mask``  the catalog's form: a window is an event if it is the deepest in the domain maximum ``r(t)`` within the separation, and it
                       then owns every placement. A block on ``r(t)`` is a rule for the domain maximum, not for a basin.

Separation is measured between window starts at the same placement, peak to peak. ``site_event_mask`` differs from the rank walk in one way: the
walk also keeps a shoulder, a window that is deepest among those the block left, though a deeper one stands within the separation.

The rest is what grades the rule: ``dispersion`` of counts by year, ``extremal_index`` (Ferro and Segers's intervals estimator) with the run length it
implies, and ``arrival_ratio``, which tests arrival times against a seasonal Poisson process with the same dead time, so season is not read as
clustering. Depth ACF cannot do this last job, since it tests depths and not arrival times.
"""

from __future__ import annotations

import math

import numpy as np

__all__ = [
    "BIN_IN", "BINS", "arrival_ratio", "depth_bins", "day_water_years", "dispersion", "domain_event_mask", "extremal_index", "pooled_counts", "rate_above", "site_event_mask", "year_blocks",
]

BIN_IN = 0.01
"""The width of a depth bin of the pooled counts (inches): far under any GPD scale."""

BINS = 3000
"""The bins of the pooled counts: to 30 in. A deeper depth is counted in the last bin (``depth_bins``), so it stays above every edge
below 30 in and every rate there is exact; no depth is dropped and none stops a run. The GPD fit and the score test (``pot_fit``) read
the last bin as right-censored at its lower edge, so a deeper depth adds the GPD survival there and is never taken as an exact 29.995 in."""


def depth_bins(values: np.ndarray) -> np.ndarray:
    """Return the depth bin of each value: bin ``i`` holds depths in ``((i - 1) w, i w]``, and a depth above ``BINS * BIN_IN`` the last.

    The one binning rule of the POT counts, the site and the hourly passes and the scores alike.

    Parameters
    ----------
    values : numpy.ndarray
        Depths, inches, not negative.

    Returns
    -------
    numpy.ndarray
        The bins, ``int64``, the shape of ``values``.
    """
    return np.minimum(np.ceil(np.round(np.asarray(values, dtype=np.float64) / BIN_IN, 6)).astype(np.int64), BINS)

ARRIVAL_WINDOW_DAYS = 7.0
"""An arrival is close to the one before it when the gap is under the separation plus this."""

ARRIVAL_STEPS = 14
"""The steps of the integral over that window."""

ARRIVAL_HARMONICS = 3
"""The harmonics of the seasonal arrival rate."""

DAYS_PER_YEAR = 365.25


def site_event_mask(depths: np.ndarray, separation_days: int) -> np.ndarray:
    """Return which windows are events at each placement.

    Parameters
    ----------
    depths : numpy.ndarray
        ``D(d, x)``, ``(days, placements)``.
    separation_days : int
        The fewest days between two events' starts at one placement; positive.

    Returns
    -------
    numpy.ndarray
        A boolean array of the shape of ``depths``: wet, deepest within ``separation_days - 1`` days either side, and the earliest of equals.
    """
    from scipy.ndimage import maximum_filter1d

    deepest = maximum_filter1d(depths, size=2 * separation_days - 1, axis=0, mode="constant", cval=0.0)
    mask = (depths == deepest) & (depths > 0)
    if separation_days > 1:
        before = np.zeros_like(depths)
        span = separation_days - 1
        centred = maximum_filter1d(depths, size=span, axis=0, mode="constant", cval=0.0)
        lag = span - span // 2
        before[lag:] = centred[:-lag]
        for day in range(1, min(lag, depths.shape[0])):
            before[day] = depths[:day].max(axis=0)
        mask &= depths != before
    return mask


def domain_event_mask(depths: np.ndarray, separation_days: int) -> np.ndarray:
    """Return which pairs a domain rule keeps: the events of ``r(t)``, by the catalog's greedy block, each owning all placements.

    Parameters
    ----------
    depths : numpy.ndarray
        ``D(d, x)``, ``(days, placements)``.
    separation_days : int
        The fewest days between two events' starts; positive.

    Returns
    -------
    numpy.ndarray
        A boolean array of the shape of ``depths``.
    """
    from stochastics.gridded.decluster import decluster_peaks

    domain = depths.max(axis=1)
    wet = np.flatnonzero(domain > 0)
    kept = wet[decluster_peaks(wet.astype(np.int64) * 24, domain[wet], min_separation_h=separation_days * 24)]
    mask = np.zeros(depths.shape, dtype=bool)
    mask[kept] = True
    return mask


def day_water_years(days: np.ndarray) -> np.ndarray:
    """Return the water year, starting 1 October, of each day.

    Parameters
    ----------
    days : numpy.ndarray
        The days, ``datetime64``.

    Returns
    -------
    numpy.ndarray
        Each day's water year, int64: the calendar year it ends in.
    """
    months = days.astype("datetime64[M]").astype(np.int64)
    calendar = months // 12 + 1970
    return calendar + (months % 12 >= 9)


def year_blocks(water_years: np.ndarray) -> np.ndarray:
    """Return each water year's resampling block, from 0: every whole year its own, and the two part years at the ends one block.

    Parameters
    ----------
    water_years : numpy.ndarray
        The water year of each day, as ``day_water_years`` gives it.

    Returns
    -------
    numpy.ndarray
        Each day's block, int64: the years after the first counted from 1, and the first and last years together in block 0.
    """
    first, last = int(water_years.min()), int(water_years.max())
    blocks = water_years - first
    blocks = np.where(water_years == last, 0, blocks)
    return blocks.astype(np.int64)


def pooled_counts(depths: np.ndarray, mask: np.ndarray, blocks: np.ndarray, *, total: int | None = None) -> np.ndarray:
    """Return the kept pairs per block and depth bin, ``(blocks, BINS + 1)``; bin ``i`` holds depths in ``((i - 1) w, i w]``.

    Parameters
    ----------
    depths : numpy.ndarray
        ``D(d, x)``, ``(days, placements)``.
    mask : numpy.ndarray
        The kept pairs.
    blocks : numpy.ndarray
        The block of each day.
    total : int, optional
        The blocks. Default one more than the largest.

    Returns
    -------
    numpy.ndarray
        The counts, int64, ``(total, BINS + 1)``.
    """
    total = int(blocks.max()) + 1 if total is None else total
    out = np.zeros((total, BINS + 1), dtype=np.int64)
    for block in range(total):
        days = np.flatnonzero(blocks == block)
        if days.size:
            values = depths[days][mask[days]]
            out[block] = np.bincount(depth_bins(values), minlength=BINS + 1)
    return out


def rate_above(counts: np.ndarray, depth_in: float, *, years: float, placements: int) -> float:
    """Return the counted rate of pairs strictly above a depth, events a year at a mean placement.

    Parameters
    ----------
    counts : numpy.ndarray
        Pooled counts per block and depth bin, ``(blocks, BINS + 1)``.
    depth_in : float
        The depth, inches, rounded to the nearest bin edge.
    years : float
        The years of the record.
    placements : int
        The placements.

    Returns
    -------
    float
        The rate, events a year.
    """
    edge = int(round(depth_in / BIN_IN))
    return float(counts[:, edge + 1:].sum()) / (years * placements)


def dispersion(counts: np.ndarray) -> tuple[float, float]:
    """Return the variance over the mean of counts by year, and its two-sided chi-square p against Poisson.

    Parameters
    ----------
    counts : array_like
        The events in each year.

    Returns
    -------
    tuple of float
        The dispersion, NaN when the mean is zero, and the p value.
    """
    from pynumerics.distributions import ChiSquared

    counts = np.asarray(counts, dtype=np.float64)
    n = counts.size
    value = float(counts.var(ddof=1) / counts.mean()) if counts.mean() > 0 else float("nan")
    if not math.isfinite(value):
        return value, math.nan
    tail = ChiSquared(n - 1).cdf(value * (n - 1))
    return value, float(2 * min(tail, 1 - tail))


def extremal_index(times: np.ndarray) -> tuple[float, float]:
    """Return Ferro and Segers's intervals estimate of the extremal index, and the run length it implies.

    Parameters
    ----------
    times : numpy.ndarray
        The sorted steps of the exceedances of a line.

    Returns
    -------
    tuple of float
        The index, capped at 1, and the gap in steps that separates its ``theta N`` clusters; both NaN with fewer than two
        exceedances, which leave no gap to estimate from.
    """
    n = times.size
    if n < 2:
        return math.nan, math.nan
    gaps = np.diff(times).astype(np.float64)
    if gaps.max() <= 2:
        theta = 2 * gaps.sum() ** 2 / ((n - 1) * (gaps ** 2).sum())
    else:
        theta = 2 * (gaps - 1).sum() ** 2 / ((n - 1) * ((gaps - 1) * (gaps - 2)).sum())
    theta = min(1.0, float(theta))
    clusters = max(1, int(np.floor(theta * n)))
    ordered = np.sort(gaps)[::-1]
    return theta, float(ordered[min(clusters - 1, ordered.size - 1)])


def arrival_ratio(days: np.ndarray, *, separation_days: int, years: float, harmonics: int = ARRIVAL_HARMONICS) -> tuple[float, float]:
    """Return how many close arrivals there are against a seasonal Poisson process with the same dead time, and the upper tail p.

    The seasonal rate of the kept arrivals is a Fourier series of their days of the year. A process with dead time ``s`` keeps a share of a free
    Poisson process of rate ``rate / (1 - s rate)``, so after an arrival at ``t`` the next falls under ``s + w`` days with probability
    ``1 - exp(-integral of the free rate over (t + s, t + s + w))``. Their sum is the expected number of close arrivals, with no sampling. A ratio
    near 1 means the arrivals are a seasonal Poisson process; above 1 means storm families.

    A null built by moving the kept storms to random years is biased: the separation then acts a second time, and it reads about 1.3 on arrivals with
    no families at all.

    Parameters
    ----------
    days : numpy.ndarray
        The arrival days, from any origin.
    separation_days : int
        The separation the arrivals were selected with.
    years : float
        The years of the record.
    harmonics : int, optional
        The harmonics of the seasonal rate.

    Returns
    -------
    tuple of float
        Observed over expected, and the one-sided normal p with a continuity correction.
    """
    from pynumerics.distributions import standard_cdf

    days = np.sort(np.asarray(days, dtype=np.float64))
    angle = 2 * np.pi * days / DAYS_PER_YEAR
    orders = np.arange(1, harmonics + 1)
    cosines, sines = 2 * np.cos(np.outer(orders, angle)).mean(axis=1), 2 * np.sin(np.outer(orders, angle)).mean(axis=1)

    def free_rate(t: np.ndarray) -> np.ndarray:
        phase = 2 * np.pi * t[..., None] / DAYS_PER_YEAR * orders
        shape = 1 + (np.cos(phase) * cosines + np.sin(phase) * sines).sum(axis=-1)
        kept = np.maximum(shape, 0.0) * days.size / (years * DAYS_PER_YEAR)
        return kept / np.maximum(1 - separation_days * kept, 0.1)

    midpoints = (np.arange(ARRIVAL_STEPS) + 0.5) / ARRIVAL_STEPS * ARRIVAL_WINDOW_DAYS
    exposure = free_rate(days[:-1, None] + separation_days + midpoints).sum(axis=1) * ARRIVAL_WINDOW_DAYS / ARRIVAL_STEPS
    chance = -np.expm1(-exposure)
    expected, variance = float(chance.sum()), float((chance * (1 - chance)).sum())
    observed = int((np.diff(days) < separation_days + ARRIVAL_WINDOW_DAYS).sum())
    return observed / expected, float(standard_cdf(-(observed - 0.5 - expected) / np.sqrt(variance)))
