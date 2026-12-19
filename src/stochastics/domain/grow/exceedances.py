"""Exceedance tables of transposition placements and the kernels a grown domain reads on them.

Each site (a placement of the basin's mask) keeps its largest declustered 72-hour depths: the 72-hour window depths are the
sums of three consecutive daily basin averages, a peak is a window larger than every window up to three days before it and
no smaller than any up to three days after it (so of tied windows only the earliest is a peak: a one- or two-day storm
flanked by dry days fills two or three windows with equal sums and is one event, and two peaks are at least four days
apart), and the ``rate`` times ``years`` largest peaks of the record are kept (the counted rate), the threshold being the
smallest kept. The tie rule is that of ``stochastics.gridded.decluster`` (larger first, earlier start among equals).
Each event also carries its water month (0 = October), its largest daily depth over its window depth, and its storm-width
readings: at each lag, the mean over the four placements shifted north, south, east and west of the log of that
placement's depth over its own threshold, less the log of the site's depth over its threshold (``exceedance_tables``). A
neighbour's depth is censored at a hundredth of its own threshold, so a dry neighbour reads as a short storm rather than
dropping out; a neighbour with fewer peaks than the counted rate has no threshold and gives no reading. The width readings
give each site's storm correlation length by least squares of ``ln r = -h / L`` through the origin
(``correlation_length``).

The kernels are vectorised over thousands of sites: probability-weighted moments of NaN-padded rows
(``lmoments_padded``), the generalized Pareto quantile in reduced form (``gpa_reduced``) and the annual-maximum growth
factors of a Poisson process of generalized Pareto exceedances (``pot_growth``, Hosking and Wallis's
GEV(u + alpha (1 - rate^-k) / k, alpha rate^-k, k)), with their k = 0 limits. Their tests hold them to RMC.Numerics
``LinearMoments`` and ``ParametersFromLinearMoments``. They are written here because Numerics offers these one sample and
one distribution at a time, and a domain reads them for every site at once; a vectorised kernel is a gap to fill upstream
in RMC.Numerics, after which these give way to it.

References: Hosking, J.R.M. (1990), L-moments: analysis and estimation of distributions using linear combinations of order
statistics, Journal of the Royal Statistical Society B 52(1); Hosking, J.R.M., Wallis, J.R. (1997), Regional Frequency
Analysis: An Approach Based on L-Moments, Cambridge University Press; Stedinger, J.R., Vogel, R.M., Foufoula-Georgiou, E.
(1993), Frequency analysis of extreme events, in Handbook of Hydrology, chapter 18.
"""

from __future__ import annotations

import warnings
from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np

__all__ = ["CENSOR", "DAYS_IN_YEAR", "MONTHS", "Sites", "annual_maxima", "correlation_length", "exceedance_tables", "gpa_reduced",
           "lag_neighbours", "lmoments_padded", "pot_growth", "shape_from_lcv"]

DAYS_IN_YEAR = 365.25
"""The year a day is read on."""

MONTHS = 12
"""Water months, October first."""

CENSOR = 0.01
"""A neighbour's depth is read as at least this share of its own threshold."""


def lmoments_padded(x: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return the first three sample L-moments along the last axis of a NaN-padded array.

    Unbiased probability-weighted moments with each row's own count of finite values.

    Parameters
    ----------
    x : numpy.ndarray
        Values, NaN where absent.

    Returns
    -------
    tuple of numpy.ndarray
        ``(l1, l2, l3)``, shaped like ``x`` without its last axis.
    """
    xs = np.sort(x, axis=-1)
    n = np.isfinite(xs).sum(-1).astype(float)
    length = xs.shape[-1]
    j = np.arange(1, length + 1, dtype=float)
    v = np.where(np.isfinite(xs), xs, 0.0)
    count = n[..., None]
    with np.errstate(divide="ignore", invalid="ignore"):
        w1 = (j - 1) / (count - 1)
        w2 = w1 * (j - 2) / (count - 2)
        b0 = v.sum(-1) / n
        b1 = (v * w1).sum(-1) / n
        b2 = (v * w2).sum(-1) / n
    return b0, 2 * b1 - b0, 6 * b2 - 6 * b1 + b0


def pot_growth(a: np.ndarray, k: np.ndarray, rate: float, aeps: np.ndarray) -> np.ndarray:
    """Return the annual-maximum growth factors of a Poisson process of generalized Pareto exceedances.

    Exceedances of the threshold u are GPA(u, a u, k) and arrive at ``rate`` a year; the annual maximum is
    GEV(u + alpha (1 - rate^-k) / k, alpha rate^-k, k) with alpha = a u, and the growth factor is its quantile over its mean.

    Parameters
    ----------
    a : numpy.ndarray
        The GPA scale over the threshold.
    k : numpy.ndarray
        The GPA shape (Hosking's sign: positive is bounded).
    rate : float
        Exceedances a year.
    aeps : numpy.ndarray
        Annual exceedance probabilities.

    Returns
    -------
    numpy.ndarray
        Growth factors, the AEPs on the last axis; the exponential-exceedance (Gumbel) limit at k = 0 (L-CV 1/2), NaN for
        k at or below -1, where the annual maximum has no mean.
    """
    a, k = np.asarray(a, float)[..., None], np.asarray(k, float)[..., None]
    with np.errstate(invalid="ignore", divide="ignore", over="ignore"):
        xi = 1.0 + a * _one_less_exp(k, np.log(rate))
        alpha = a * np.exp(-k * np.log(rate))
        y = -np.log(-np.log(1.0 - np.asarray(aeps, float)))
        mean = xi + alpha * _one_less_gamma(k)
        out = (xi + alpha * _one_less_exp(k, y)) / mean
    return np.where(k > -1.0, out, np.nan)


def gpa_reduced(probability: np.ndarray, k: np.ndarray) -> np.ndarray:
    """Return Hosking's reduced GPA quantile ``(1 - (1 - F)^k) / k``, ``-ln(1 - F)`` at ``k = 0``.

    Parameters
    ----------
    probability : numpy.ndarray
        Non-exceedance probabilities.
    k : numpy.ndarray
        The shape, broadcast with them.

    Returns
    -------
    numpy.ndarray
        The reduced quantiles.
    """
    probability, k = np.asarray(probability, float), np.asarray(k, float)
    with np.errstate(invalid="ignore", divide="ignore"):
        small = np.abs(k) < 1e-9
        safe = np.where(small, 1.0, k)
        return np.where(small, -np.log1p(-probability), (1.0 - (1.0 - probability) ** safe) / safe)


SMALL_SHAPE = 1e-6
"""Below this shape magnitude the GEV and GPA forms use their series about k = 0 (Gumbel, exponential)."""


def _one_less_exp(k: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Return ``(1 - exp(-k y)) / k``, its limit ``y`` at k = 0, stable for small k."""
    k, y = np.broadcast_arrays(np.asarray(k, float), np.asarray(y, float))
    small = np.abs(k) < SMALL_SHAPE
    safe = np.where(small, 1.0, k)
    return np.where(small, y * (1.0 - 0.5 * k * y), -np.expm1(-k * y) / safe)


def _one_less_gamma(k: np.ndarray) -> np.ndarray:
    """Return ``(1 - Gamma(1 + k)) / k``, its limit Euler's gamma at k = 0, with the next series term for small k."""
    from pynumerics.special import gamma_function, gamma_max

    k = np.asarray(k, float)
    small = np.abs(k) < SMALL_SHAPE
    safe = np.where(small, 1.0, k)
    euler = float(np.euler_gamma)
    series = euler - (0.5 * euler**2 + np.pi**2 / 12.0) * k
    argument = np.atleast_1d(1.0 + safe)
    defined = np.isfinite(argument) & (argument > 0.0) & (argument < gamma_max())   # no mean at k <= -1: NaN there
    value = np.full(argument.shape, np.nan)
    if defined.any():
        value[defined] = np.asarray(gamma_function(argument[defined]), float)
    return np.where(small, series, (1.0 - value.reshape(np.shape(safe))) / safe)


def shape_from_lcv(lcv: np.ndarray) -> np.ndarray:
    """Return the GPA shape from the L-CV of exceedances over the threshold: ``k = 1 / L-CV - 2``.

    Parameters
    ----------
    lcv : numpy.ndarray
        The exceedances' L-CV.

    Returns
    -------
    numpy.ndarray
        The shape, Hosking's sign.
    """
    with np.errstate(invalid="ignore", divide="ignore"):
        return 1.0 / np.asarray(lcv, float) - 2.0


def correlation_length(means: np.ndarray, lags_km: np.ndarray) -> np.ndarray:
    """Return storm correlation lengths from mean log depth ratios at several lags.

    The least-squares slope of ``ln r = -h / L`` through the origin over the lags each site reads: ``L = -sum h^2 / sum h m``.

    Parameters
    ----------
    means : numpy.ndarray
        ``(lags, ...)`` mean log ratios, NaN where a lag has no reading.
    lags_km : numpy.ndarray
        The lags.

    Returns
    -------
    numpy.ndarray
        The lengths in km, NaN where no lag reads or the fit is not positive.
    """
    m = np.asarray(means, float)
    h = np.asarray(lags_km, float).reshape((-1,) + (1,) * (m.ndim - 1))
    finite = np.isfinite(m)
    numerator = np.where(finite, h * h, 0.0).sum(0)
    denominator = np.where(finite, h * m, 0.0).sum(0)
    with np.errstate(divide="ignore", invalid="ignore"):
        length = -numerator / denominator
    return np.where(finite.any(0) & (length > 0), length, np.nan)


@dataclass
class Sites:
    """Exceedance tables of the sites a domain is grown over.

    Parameters
    ----------
    events : numpy.ndarray
        ``(sites, years, M)`` 72-hour peak depths by water year, NaN padded.
    month : numpy.ndarray
        ``(sites, years, M)`` water month of each event (0 = October), -1 padded.
    lnr : numpy.ndarray
        ``(sites, lags, years, M)`` log depth ratios at each lag, NaN where no neighbour reads.
    lags_km : numpy.ndarray
        The lags.
    threshold : numpy.ndarray
        Each site's threshold: its smallest kept peak.
    rate : float
        Events a year kept.
    placement : numpy.ndarray
        Each site's index among the cube's placements.
    years : numpy.ndarray
        The water years.
    day : numpy.ndarray, optional
        ``(sites, years, M)`` each event's window start, days from the cube's first day, -1 padded.
    peak_share : numpy.ndarray, optional
        ``(sites, years, M)`` each event's largest daily depth over its window depth (the one-day over three-day ratio), NaN
        padded.
    """

    events: np.ndarray
    month: np.ndarray
    lnr: np.ndarray
    lags_km: np.ndarray
    threshold: np.ndarray
    rate: float
    placement: np.ndarray
    years: np.ndarray
    day: np.ndarray | None = None
    peak_share: np.ndarray | None = None
    ranks: np.ndarray = field(init=False, repr=False)
    counts: np.ndarray = field(init=False, repr=False)

    def __post_init__(self) -> None:
        """Rank each site's events on its whole record."""
        p = self.events.shape[0]
        flat = self.events.reshape(p, -1)
        order = np.argsort(np.where(np.isfinite(flat), flat, np.inf), axis=1, kind="stable")
        ranks = np.empty_like(flat)
        np.put_along_axis(ranks, order, np.broadcast_to(np.arange(flat.shape[1], dtype=float), flat.shape).copy(), axis=1)
        self.ranks = np.where(np.isfinite(flat), ranks, np.nan).reshape(self.events.shape)
        self.counts = np.isfinite(flat).sum(1).astype(float)

    @property
    def size(self) -> int:
        """The number of sites."""
        return int(self.events.shape[0])

    @property
    def year_count(self) -> int:
        """The number of water years."""
        return int(self.events.shape[1])

    def subset(self, keep: np.ndarray) -> Sites:
        """Return the tables of some sites.

        Parameters
        ----------
        keep : numpy.ndarray
            Booleans or indices of the sites kept.

        Returns
        -------
        Sites
            The kept sites' tables.
        """
        return Sites(self.events[keep], self.month[keep], self.lnr[keep], self.lags_km, self.threshold[keep], self.rate,
                     self.placement[keep], self.years, None if self.day is None else self.day[keep],
                     None if self.peak_share is None else self.peak_share[keep])

    def with_lags(self, lags_km: Sequence[float]) -> Sites:
        """Return the tables with only the given lags' readings.

        Parameters
        ----------
        lags_km : sequence of float
            Lags held by these tables.

        Returns
        -------
        Sites
            The same sites with those lags, in the order given.
        """
        index = []
        for lag in lags_km:
            matches = np.flatnonzero(np.isclose(self.lags_km, lag))
            if matches.size != 1:
                raise ValueError(f"lags_km needs one match for {lag!r} km, found {matches.size}.")
            index.append(int(matches[0]))
        return Sites(self.events, self.month, self.lnr[:, index], self.lags_km[index], self.threshold, self.rate, self.placement, self.years,
                     self.day, self.peak_share)

    def site_gpa(self) -> tuple[np.ndarray, np.ndarray]:
        """Return each site's GPA scale over its threshold and shape, from the L-moments of its excesses.

        Returns
        -------
        tuple of numpy.ndarray
            ``(a, k)``.
        """
        l1, l2, _ = lmoments_padded(self.events.reshape(self.size, -1) - self.threshold[:, None])
        k = shape_from_lcv(l2 / l1)
        return l1 * (1.0 + k) / self.threshold, k

    def site_month_shares(self) -> np.ndarray:
        """Return each site's share of events by water month on its whole record, ``(sites, 12)``.

        Returns
        -------
        numpy.ndarray
            Shares summing to 1 per site.
        """
        m = self.month.reshape(self.size, -1)
        out = np.stack([(m == j).sum(1) for j in range(MONTHS)], axis=1).astype(float)
        return out / np.maximum(out.sum(1, keepdims=True), 1)

    def site_lnr_means(self) -> np.ndarray:
        """Return each site's mean log ratio at each lag on its whole record, ``(lags, sites)``.

        Returns
        -------
        numpy.ndarray
            Means, NaN where a lag never reads.
        """
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            return np.nanmean(self.lnr.reshape(self.size, self.lnr.shape[1], -1), axis=-1).T


def _water_calendar(first_day: np.datetime64, count: int) -> tuple[np.ndarray, np.ndarray]:
    """Return each day's water year and water month (0 = October)."""
    dates = np.datetime64(first_day, "D") + np.arange(count)
    month = (dates.astype("datetime64[M]").astype(int) % 12) + 1
    year = dates.astype("datetime64[Y]").astype(int) + 1970
    return year + (month >= 10), (month - 10) % 12


def lag_neighbours(row_shift: np.ndarray, column_shift: np.ndarray, sites: np.ndarray, lag_cells: Sequence[int]) -> np.ndarray:
    """Return, per site and lag, the placements shifted north, south, east and west by the lag; -1 where none.

    Parameters
    ----------
    row_shift, column_shift : numpy.ndarray
        Every placement of the cube.
    sites : numpy.ndarray
        The sites' indices among them.
    lag_cells : sequence of int
        The lags, in cells.

    Returns
    -------
    numpy.ndarray
        ``(sites, lags, 4)`` placement indices.
    """
    r0, c0 = int(row_shift.min()), int(column_shift.min())
    lookup = np.full((int(row_shift.max()) - r0 + 1, int(column_shift.max()) - c0 + 1), -1, dtype=np.int64)
    lookup[row_shift - r0, column_shift - c0] = np.arange(row_shift.size)
    out = np.full((sites.size, len(lag_cells), 4), -1, dtype=np.int64)
    for li, lag in enumerate(lag_cells):
        for j, (dr, dc) in enumerate(((lag, 0), (-lag, 0), (0, lag), (0, -lag))):
            r = row_shift[sites] + dr - r0
            c = column_shift[sites] + dc - c0
            inside = (r >= 0) & (r < lookup.shape[0]) & (c >= 0) & (c < lookup.shape[1])
            out[inside, li, j] = lookup[r[inside], c[inside]]
    return out


def _peaks(values: np.ndarray, decluster_days: int) -> np.ndarray:
    """Return the declustered peaks of window series: strictly above every earlier window within the half-width, no smaller
    than any later one.

    Parameters
    ----------
    values : numpy.ndarray
        ``(windows, series)`` window depths, NaN where absent.
    decluster_days : int
        The centred window a peak is the largest in.

    Returns
    -------
    numpy.ndarray
        Booleans of ``values``' shape; NaN is never a peak.
    """
    from scipy.ndimage import maximum_filter1d

    filled = np.where(np.isnan(values), -np.inf, values)
    centred = maximum_filter1d(filled, size=decluster_days, axis=0, mode="constant", cval=-np.inf)
    earlier = np.full_like(filled, -np.inf)
    for lag in range(1, decluster_days // 2 + 1):
        earlier[lag:] = np.maximum(earlier[lag:], filled[:-lag])
    return (filled == centred) & (filled > earlier) & np.isfinite(values)


def exceedance_tables(cube: np.ndarray, row_shift: np.ndarray, column_shift: np.ndarray, sites: np.ndarray,
                      lag_cells: Sequence[int], cell_km: float, *, first_day: np.datetime64, years: np.ndarray,
                      rate: float = 10.0, window_days: int = 3, decluster_days: int = 7, chunk: int = 512) -> Sites:
    """Build the exceedance tables of some placements from a cube of daily basin-average depths.

    Parameters
    ----------
    cube : numpy.ndarray
        ``(days, placements)`` daily basin-average depths from ``first_day`` (a memory map is read in column chunks).
    row_shift, column_shift : numpy.ndarray
        Every cube placement's shift; the width readings' neighbours are taken from them.
    sites : numpy.ndarray
        The placements given tables.
    lag_cells : sequence of int
        The width lags, in cells.
    cell_km : float
        The grid's cell size.
    first_day : numpy.datetime64
        The cube's first day.
    years : numpy.ndarray
        The water years kept.
    rate : float, default 10.0
        Events a year kept.
    window_days : int, default 3
        Days in a storm window (three: 72 hours).
    decluster_days : int, default 7
        The centred window a peak is the largest in; of tied windows the earliest is the peak.
    chunk : int, default 512
        Placements read together.

    Returns
    -------
    Sites
        The tables, NaN and -1 padded by water year.

    Raises
    ------
    ValueError
        If ``years`` is empty or not consecutive water years, or a site has fewer than ``rate`` times ``years`` peaks in
        the record (a site off the data or too dry for the counted rate).
    """
    sites = np.asarray(sites, dtype=np.int64)
    years = np.asarray(years, dtype=np.int64)
    if years.ndim != 1 or years.size == 0 or np.any(np.diff(years) != 1):
        raise ValueError(f"years must be consecutive water years; got {years.tolist()}. Leave a gap out by trimming the "
                         "record, not by skipping a year.")
    windows = cube.shape[0] - window_days + 1
    water_year, water_month = _water_calendar(first_day, windows)
    in_record = (water_year >= years[0]) & (water_year <= years[-1])
    keep = int(round(rate * years.size))
    neighbours = lag_neighbours(np.asarray(row_shift), np.asarray(column_shift), sites, lag_cells)
    needed = np.unique(np.r_[sites, neighbours[neighbours >= 0]])
    column_of = {int(p): i for i, p in enumerate(needed)}
    block = np.empty((windows, needed.size), dtype=np.float32)
    own = np.isin(needed, sites)
    wettest = np.full((windows, needed.size), np.nan, dtype=np.float32)
    for start in range(0, needed.size, chunk):
        pick = needed[start:start + chunk]
        daily = np.asarray(cube[:, pick], dtype=np.float64)
        block[:, start:start + pick.size] = sum(daily[k:k + windows] for k in range(window_days))
        mine = own[start:start + pick.size]
        if mine.any():
            wettest[:, start:start + pick.size][:, mine] = np.max([daily[k:k + windows, mine] for k in range(window_days)], axis=0)
    tops = np.empty((needed.size, keep), dtype=np.int64)
    found = np.empty(needed.size, dtype=np.int64)
    for start in range(0, needed.size, chunk):
        values = block[:, start:start + chunk].astype(np.float64)
        peak = _peaks(values, decluster_days) & in_record[:, None]
        found[start:start + values.shape[1]] = peak.sum(0)
        scored = np.where(peak, values, -np.inf)
        top = np.argsort(-scored, axis=0, kind="stable")[:keep]
        tops[start:start + values.shape[1]] = np.sort(top, axis=0).T
    short = [int(s) for s in sites if found[column_of[int(s)]] < keep]
    if short:
        raise ValueError(f"The placements {short[:10]}{' ...' if len(short) > 10 else ''} hold fewer than {keep} peaks "
                         f"({rate:g} a year over {years.size} years); leave them out of the sites.")
    threshold_all = np.take_along_axis(block, tops.T, axis=0).min(axis=0).astype(np.float64)
    # A neighbour short of peaks has no threshold at the counted rate: its readings are left out as missing.
    readable = (found >= keep) & np.isfinite(threshold_all) & (threshold_all > 0.0)

    p, k_lags = sites.size, len(lag_cells)
    depth = np.full((p, keep), np.nan)
    lnr = np.full((p, k_lags, keep), np.nan)
    when = np.empty((p, keep), dtype=np.int64)
    share_of_day = np.full((p, keep), np.nan)
    for i, site in enumerate(sites):
        col = column_of[int(site)]
        top = tops[col]
        series = block[top, col].astype(np.float64)
        depth[i] = series
        with np.errstate(invalid="ignore", divide="ignore"):
            share_of_day[i] = wettest[top, col].astype(np.float64) / series
        when[i] = top
        own = np.log(series / threshold_all[col])
        for li in range(k_lags):
            readings = []
            for q in neighbours[i, li]:
                if q >= 0 and readable[column_of[int(q)]]:
                    qc = column_of[int(q)]
                    other = np.maximum(block[top, qc].astype(np.float64), CENSOR * threshold_all[qc])
                    readings.append(np.log(other / threshold_all[qc]) - own)
            if readings:
                lnr[i, li] = np.mean(readings, axis=0)
    year_index = water_year[when] - years[0]
    per_year = np.stack([(year_index == y).sum(1) for y in range(years.size)], axis=1)
    m = int(per_year.max()) if per_year.size else 0
    events = np.full((p, years.size, m), np.nan)
    month = np.full((p, years.size, m), -1, dtype=np.int8)
    start = np.full((p, years.size, m), -1, dtype=np.int32)
    peak_share = np.full((p, years.size, m), np.nan)
    ratios = np.full((p, k_lags, years.size, m), np.nan)
    for i in range(p):
        for y in range(years.size):
            pick = np.flatnonzero(year_index[i] == y)
            events[i, y, :pick.size] = depth[i, pick]
            month[i, y, :pick.size] = water_month[when[i, pick]]
            start[i, y, :pick.size] = when[i, pick]
            peak_share[i, y, :pick.size] = share_of_day[i, pick]
            ratios[i, :, y, :pick.size] = lnr[i][:, pick]
    lags_km = np.asarray(lag_cells, dtype=float) * float(cell_km)
    return Sites(events, month, ratios, lags_km, threshold_all[[column_of[int(s)] for s in sites]], float(rate), sites, years, start,
                 peak_share)


def annual_maxima(events: np.ndarray, years_index: np.ndarray) -> np.ndarray:
    """Return each site's largest event of each listed water year, 0 where a year has none.

    Parameters
    ----------
    events : numpy.ndarray
        ``(sites, years, M)`` depths.
    years_index : numpy.ndarray
        Water-year positions.

    Returns
    -------
    numpy.ndarray
        ``(sites, len(years_index))``.
    """
    chosen = events[:, years_index, :]
    return np.where(np.isfinite(chosen), chosen, -np.inf).max(axis=-1).clip(0)
