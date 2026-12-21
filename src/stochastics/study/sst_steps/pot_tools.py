"""The POT tools of RMC.Numerics, reached from a recipe step.

Numerics is the single source of its statistics, so nothing here computes: each function hands a series across through the public
``pynumerics`` API and returns plain arrays. ``peaks_over_threshold`` is ``TimeSeries.PeaksOverThresholdSeries``, runs declustering,
which is the classical reference for the fast site rule of ``site_pot``. The tests are the ones ``DataFrame.SummaryHypothesisTest`` runs
in RMC-BestFit, by way of Numerics ``HypothesisTests``. BestFit's own threshold diagnostics (mean residual life and parameter stability)
are not reached from this package; a program that loads RMC-BestFit adds them.
"""

from __future__ import annotations

import numpy as np
from pynumerics.enums import AutocorrelationType
from pynumerics.hypothesis_tests import ljung_box_test, mann_kendall_test, mann_whitney_test, wald_wolfowitz_test
from pynumerics.statistics import autocorrelation
from pynumerics.timeseries import TimeInterval, TimeSeries

__all__ = ["autocorrelations", "hypothesis_tests", "peaks_over_threshold"]


def peaks_over_threshold(values: np.ndarray, first_day: np.datetime64, threshold: float, min_steps_between_events: int) -> tuple[np.ndarray, np.ndarray]:
    """Return the days and depths of ``TimeSeries.PeaksOverThresholdSeries`` on a daily series.

    Parameters
    ----------
    values : numpy.ndarray
        The daily series.
    first_day : numpy.datetime64
        Its first day.
    threshold : float
        The threshold; Numerics compares strictly.
    min_steps_between_events : int
        Numerics' setting: a cluster stays open until a value lies more than this many steps after the cluster's peak, so a separation of ``s`` days
        between starts is ``s - 1`` steps.

    Returns
    -------
    tuple of numpy.ndarray
        Day offsets from ``first_day``, and the peaks.

    Raises
    ------
    ValueError
        If ``min_steps_between_events`` is not a non-negative integer or ``values`` is not a vector.

    Notes
    -----
    Numerics follows the ``clust`` routine of the R package POT, which starts a cluster's running peak at the step
    after the one that opens it. A cluster opened by a single step above the threshold therefore stays open while
    the values that follow do not fall, and joins the next run. The fast site rule of ``site_pot`` selects the
    study's storms; this function is its classical reference.
    """
    first = np.datetime64(first_day, "D")
    if (isinstance(min_steps_between_events, bool) or not isinstance(min_steps_between_events, (int, np.integer))
            or min_steps_between_events < 0):
        raise ValueError("min_steps_between_events must be a non-negative integer.")
    daily = np.asarray(values, dtype=np.float64)
    if daily.ndim != 1:
        raise ValueError("values must be a daily vector.")
    if daily.size == 0:
        return np.empty(0, dtype=np.int64), daily.copy()
    series = TimeSeries(daily, TimeInterval.ONE_DAY, start=first)
    peaks = series.peaks_over_threshold(float(threshold), int(min_steps_between_events))
    offsets = (peaks.dates.astype("datetime64[D]") - first).astype(np.int64)
    return offsets, peaks.values


def autocorrelations(values: np.ndarray, max_lag: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return the lags and values of the ACF and PACF, through Numerics ``Autocorrelation.Function``.

    Parameters
    ----------
    values : numpy.ndarray
        The series.
    max_lag : int
        The largest lag.

    Returns
    -------
    tuple of numpy.ndarray
        The ACF's lags and values, then the PACF's.
    """
    lags, acf = autocorrelation(values, max_lag, AutocorrelationType.CORRELATION)
    partial_lags, pacf = autocorrelation(values, max_lag, AutocorrelationType.PARTIAL)
    return lags, acf, partial_lags, pacf


def hypothesis_tests(values: np.ndarray) -> dict[str, float]:
    """Return the p of each independence and stationarity test on a series in time order.

    Parameters
    ----------
    values : numpy.ndarray
        The series, at least 10 values.

    Returns
    -------
    dict
        Ljung-Box, Wald-Wolfowitz, Mann-Kendall, and Mann-Whitney between the record's halves.
    """
    half = values.size // 2
    return {"ljung_box": ljung_box_test(values), "wald_wolfowitz": wald_wolfowitz_test(values), "mann_kendall": mann_kendall_test(values),
            "mann_whitney": mann_whitney_test(values[:half], values[half:])}
