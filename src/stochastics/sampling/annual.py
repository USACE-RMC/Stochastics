"""Consume complete Poisson event likelihoods in an independent NumPy implementation.

No native runtime is loaded. Counts, conditional wind/other marks and annual
capacity are consumer-owned. Target and proposal counts must use the same rate.

The estimators (``estimate_exceedance``, ``self_normalized_exceedance``) read
strict exceedance of weighted year maxima, which holds for any real response:
maxima and thresholds may be negative (responses relative to a datum). Year
accumulation (``accumulate_years``) gives an empty year the maximum 0, which lies
below every response only for non-negative responses, so it keeps refusing
negative ones.
"""

from __future__ import annotations
import numpy as np

__all__ = ["accumulate_years", "estimate_exceedance", "self_normalized_exceedance"]


def accumulate_years(counts, event_values, event_log_weights, *, event_failures=None):
    """Accumulate all event weights and annual maxima in chronological year blocks.

    Parameters
    ----------
    counts : array_like
        Nonnegative integer Poisson counts, including every zero-event year.
    event_values : array_like
        Finite nonnegative responses, in year-block order.
    event_log_weights : array_like
        Full finite event log likelihood ratios; never plotting contributions.
    event_failures : array_like, optional
        Boolean failures after applying consumer-owned conditional event marks
        and one capacity realization shared by all events in each year.

    Returns
    -------
    dict
        Counts, maxima, year log weights, and optional any-event failures. Empty
        years have maximum zero, log weight zero, and no failure.
    """
    counts = np.asarray(counts)
    values, logs = np.asarray(event_values, dtype=float), np.asarray(event_log_weights, dtype=float)
    if counts.ndim != 1 or counts.dtype.kind not in "iu" or np.any(counts < 0):
        raise ValueError("Counts must be a one-dimensional nonnegative integer array.")
    if values.ndim != 1 or logs.shape != values.shape or sum(map(int, counts)) != len(values):
        raise ValueError("Event arrays must contain exactly the sum of the year counts.")
    if not np.all(np.isfinite(values) & (values >= 0)) or not np.all(np.isfinite(logs)):
        raise ValueError("Responses must be finite/nonnegative and full log ratios finite.")
    year_index = np.repeat(np.arange(len(counts)), counts.astype(np.int64))
    maximum, log_weight = np.zeros(len(counts)), np.zeros(len(counts))
    np.maximum.at(maximum, year_index, values)
    np.add.at(log_weight, year_index, logs)
    result = {"counts": counts.copy(), "maximum": maximum, "log_weight": log_weight}
    if event_failures is not None:
        flags = np.asarray(event_failures)
        if flags.shape != values.shape or flags.dtype.kind != "b":
            raise ValueError("Event failure flags must be boolean and match the event arrays.")
        result["failure"] = np.zeros(len(counts), dtype=bool)
        np.logical_or.at(result["failure"], year_index, flags)
    return result


def estimate_exceedance(years, thresholds):
    """Estimate annual probabilities with ordinary importance sampling and Monte Carlo SE.

    Parameters
    ----------
    years : dict
        Independent year maxima and full log weights from ``accumulate_years``.
    thresholds : array_like
        Finite response thresholds of any sign, using strict exceedance.

    Returns
    -------
    dict
        Ordinary IS mean and standard error over all simulated years, distinctly
        named self-normalized IS, weight sum and year ESS. SE is simulation error
        conditional on fixed model parameters, not epistemic or fit uncertainty.

    Raises
    ------
    ValueError
        If the arrays do not match, a value is not finite, or the
        ordinary estimator's year weights ``exp(log_weight)`` are not
        representable (overflow, or every weight underflowing to zero). The
        self-normalized estimator is scale-free; ``self_normalized_exceedance``
        reads it at any log-weight scale.
    """
    maxima, logs, levels = _validated(years, thresholds)
    with np.errstate(over="ignore", under="ignore"):
        weights = np.exp(logs)
    total = weights.sum()
    if not np.all(np.isfinite(weights)) or not np.isfinite(total):
        raise ValueError("The ordinary year weights exp(log_weight) are not representable (overflow); shift the "
                         "log weights or read the self-normalized estimator.")
    if total == 0:
        raise ValueError("All year weights underflowed, so the ordinary weights are not representable; use a "
                         "closer proposal or log-domain analysis.")
    with np.errstate(over="raise", invalid="raise", under="ignore"):
        terms = weights[:, None] * (maxima[:, None] > levels)
        # Scale before squaring so diagnostic ESS does not overflow unnecessarily.
        relative = np.exp(logs - logs.max())
        # Use a stable NumPy norm only where squaring terms risks loss of range.
        # This retains normal-range reduction order.
        limits = np.finfo(np.float64)
        centered = terms - terms.mean(axis=0)
        size = np.max(np.abs(centered), axis=0)
        risk = (size > np.sqrt(limits.max / len(logs))) | ((size > 0) & (size < np.sqrt(limits.tiny)))
        with np.errstate(over="ignore", under="ignore", invalid="ignore"):
            standard_error = terms.std(axis=0, ddof=1) / np.sqrt(len(logs))
        if np.any(risk):
            standard_error[risk] = np.hypot.reduce(centered[:, risk], axis=0) / np.sqrt(len(logs)-1) / np.sqrt(len(logs))
        return {
            "ordinary_is": terms.mean(axis=0),
            "standard_error": standard_error,
            "self_normalized_is": _self_normalized(maxima, relative, levels),
            "weight_sum": float(total),
            "year_ess": float(relative.sum() ** 2 / np.dot(relative, relative)),
        }


def self_normalized_exceedance(years, thresholds):
    """Return the self-normalized importance-sampling exceedance, at any log-weight scale.

    The estimator ``sum_y W_y 1(M_y > x) / sum_y W_y`` is scale-free, so it is read
    from ``exp(log_weight - max(log_weight))``: adding a constant to every year log
    weight leaves it unchanged, and no weight overflows.

    Parameters
    ----------
    years : dict
        Independent year maxima and full log weights from ``accumulate_years``.
    thresholds : array_like
        Finite response thresholds of any sign, using strict exceedance.

    Returns
    -------
    numpy.ndarray
        The self-normalized estimate at each threshold.

    Raises
    ------
    ValueError
        If the arrays do not match or a value is not finite.
    """
    maxima, logs, levels = _validated(years, thresholds)
    return _self_normalized(maxima, np.exp(logs - logs.max()), levels)


def _validated(years, thresholds):
    """Return the checked year maxima, year log weights and thresholds."""
    maxima, logs, levels = (np.asarray(x, dtype=float) for x in (years["maximum"], years["log_weight"], thresholds))
    if maxima.ndim != 1 or logs.shape != maxima.shape or len(logs) < 2 or levels.ndim != 1:
        raise ValueError("Use matching one-dimensional arrays and at least two independent years.")
    if not all(np.all(np.isfinite(x)) for x in (maxima, logs, levels)):
        raise ValueError("Year summaries and thresholds must be finite.")
    return maxima, logs, levels


def _self_normalized(maxima, relative, levels):
    """The self-normalized estimate from relative year weights (the largest is one)."""
    return (relative[:, None] * (maxima[:, None] > levels)).sum(axis=0) / relative.sum()
