"""Monte Carlo errors, effective sample sizes and the row flags of the frequency-curve results.

- ``kish_effective_sample_size``: ``(sum w)^2 / sum w^2``, from weights or from log weights (scaled by their
  largest value first, so the squares neither overflow nor underflow).
- ``importance_sampling_standard_errors``: the ordinary and self-normalized importance-sampling standard errors
  of an exceedance probability over independent synthetic years.
- The flag bits of the results contract 1.3: ``FLAG_BELOW_SUPPORT`` (1), ``FLAG_AT_CEILING`` (2),
  ``FLAG_CLAMPED_INTERPOLATION`` (4), ``FLAG_ATOM`` (8), ``FLAG_SATURATED`` (16),
  ``FLAG_FINITE_EMPIRICAL_ENDPOINT`` (32), ``FLAG_SUPPORT_FAILURE`` (64), ``FLAG_ESS_ANNUAL_UNAVAILABLE`` (128).
"""

from __future__ import annotations

from typing import Any

import numpy as np
from pynumerics.statistics import effective_sample_size

__all__ = [
    "FLAG_ATOM",
    "FLAG_AT_CEILING",
    "FLAG_BELOW_SUPPORT",
    "FLAG_CLAMPED_INTERPOLATION",
    "FLAG_ESS_ANNUAL_UNAVAILABLE",
    "FLAG_FINITE_EMPIRICAL_ENDPOINT",
    "FLAG_PLUGIN_BIAS",
    "FLAG_SATURATED",
    "FLAG_SUPPORT_FAILURE",
    "importance_sampling_standard_errors",
    "kish_effective_sample_size",
]

FLAG_BELOW_SUPPORT = 1
"""The read lies below the smallest supported value (an AEP above the largest support position)."""
FLAG_AT_CEILING = 2
"""The read lies at or beyond the largest supported value (an AEP at or below the smallest position)."""
FLAG_CLAMPED_INTERPOLATION = 4
"""A position entering the Z transform was clamped to ``1 - 1e-16``."""
FLAG_ATOM = 8
"""The read returns the smallest value, an atom that holds mass."""
FLAG_SATURATED = 16
"""The effective event count behind a Beta interval is at or below the saturation threshold."""
FLAG_FINITE_EMPIRICAL_ENDPOINT = 32
"""An interval limit sits at the support maximum."""
FLAG_SUPPORT_FAILURE = 64
"""At least one replicate could not read this node."""
FLAG_ESS_ANNUAL_UNAVAILABLE = 128
"""The row's ``ess_annual`` is not computed; the column holds NaN. The results writer sets this bit on every 1.3 row
it writes, except the ``aep-at-level`` rows of the water-year cell measure and of the stratified measure read without
an annualizing rate where ``ess_annual`` is finite. Curve-level flags never carry it."""
FLAG_PLUGIN_BIAS = 256
"""The water-year cell measure's second-order plug-in correction exceeds 5 % of the point estimate at this level:
the simulation budget is too thin there, and the point estimate runs low by about the correction. The correction is
the bias of the concave Poisson link; a self-normalized estimate's own ratio bias is not in it, so for that estimator
the flag marks a thin budget without bounding its bias (read the stratum effective sizes of the sampling
diagnostics). It describes the point estimate's simulation bias only, never the coverage of an uncertainty band."""


def kish_effective_sample_size(weights: Any = None, *, log_weights: Any = None) -> float:
    """Return the Kish effective sample size ``(sum w)^2 / sum w^2`` (``Statistics.EffectiveSampleSize``).

    Parameters
    ----------
    weights : array_like, optional
        One-dimensional finite non-negative weights.
    log_weights : array_like, optional
        One-dimensional log weights (instead of ``weights``); ``-inf`` entries carry zero weight.
        NaN and positive infinity are refused.

    Returns
    -------
    float
        The effective sample size; 0 when every weight is zero.

    Raises
    ------
    ValueError
        If neither or both weight arguments are given, either is not a vector, a weight is negative or
        nonfinite, or a log weight is NaN or positive infinity.

    Examples
    --------
    >>> kish_effective_sample_size([1.0, 1.0, 2.0])
    2.6666666666666665
    """
    if (weights is None) == (log_weights is None):
        raise ValueError("Give exactly one of weights and log_weights.")
    if log_weights is not None:
        logs = np.asarray(log_weights, dtype=np.float64)
        if logs.ndim != 1 or bool(np.any(np.isnan(logs) | np.isposinf(logs))):
            raise ValueError("Log weights must be a vector without NaN or positive infinity.")
        if logs.size == 0 or not bool(np.any(np.isfinite(logs))):
            return 0.0
        relative = np.exp(logs - logs[np.isfinite(logs)].max())
    else:
        relative = np.asarray(weights, dtype=np.float64)
        if relative.ndim != 1 or bool(np.any(~np.isfinite(relative) | (relative < 0.0))):
            raise ValueError("Weights must be a vector of finite non-negative numbers.")
        largest = float(relative.max()) if relative.size else 0.0
        if largest <= 0.0:
            return 0.0
        relative = relative / largest
    return effective_sample_size(relative)


def importance_sampling_standard_errors(year_maxima: Any, year_weights: Any, levels: Any) -> tuple[np.ndarray,
                                                                                                    np.ndarray]:
    """Return the ordinary and self-normalized importance-sampling standard errors at each level.

    ``SE_ord = sd_{ddof=1}{W_y 1(M_y > x)} / sqrt(N)`` and
    ``SE_sn = sqrt(sum_y W_y^2 (1(M_y > x) - p_sn)^2) / sum_y W_y`` with ``p_sn`` the self-normalized estimate.

    Parameters
    ----------
    year_maxima : array_like
        The finite maximum of each synthetic year (0 for an empty year), as a vector.
    year_weights : array_like
        The finite non-negative likelihood-ratio weight of each year, as a vector.
    levels : array_like
        The finite levels (strict exceedance), as a vector.

    Returns
    -------
    ordinary : numpy.ndarray
        The ordinary standard error at each level.
    self_normalized : numpy.ndarray
        The self-normalized standard error at each level.

    Raises
    ------
    ValueError
        If inputs are not finite vectors, weights are negative, fewer than two years are given,
        or the weights do not have a finite positive sum.
    """
    maxima = np.asarray(year_maxima, dtype=np.float64)
    weights = np.asarray(year_weights, dtype=np.float64)
    grid = np.asarray(levels, dtype=np.float64)
    if any(a.ndim != 1 or not bool(np.all(np.isfinite(a))) for a in (maxima, weights, grid)):
        raise ValueError("year_maxima, year_weights and levels must be finite vectors.")
    if bool(np.any(weights < 0.0)):
        raise ValueError("year_weights must be non-negative.")
    if maxima.size < 2 or weights.shape != maxima.shape:
        raise ValueError("Give at least two years with one weight each.")
    total = float(weights.sum())
    if not np.isfinite(total) or total <= 0.0:
        raise ValueError("The year weights must have a finite positive sum.")
    exceed = maxima[:, None] > grid[None, :]
    terms = weights[:, None] * exceed
    estimate = terms.sum(axis=0) / total
    residual = exceed - estimate[None, :]
    # Near one, subtraction loses the small complementary probability. Sum its
    # mass directly rather than rounding a representable tail contribution away.
    near_one = estimate > 1.0 - np.sqrt(np.finfo(np.float64).eps)
    if np.any(near_one):
        complement = (weights[:, None] * ~exceed[:, near_one]).sum(axis=0) / total
        residual[:, near_one] = np.where(exceed[:, near_one], complement, -estimate[near_one])
    residual = weights[:, None] * residual
    # Retain established arithmetic for safe columns. NumPy's stable hypot
    # reduction avoids squaring overflow/underflow without scaling away a
    # representable rare-tail contribution next to a much larger weight.
    centered = terms - terms.mean(axis=0)
    limits = np.finfo(np.float64)
    lower, upper = np.sqrt(limits.tiny), np.sqrt(limits.max / maxima.size)
    ordinary_size = np.max(np.abs(centered), axis=0)
    normalized_size = np.max(np.abs(residual), axis=0)
    ordinary_risk = (ordinary_size > upper) | ((ordinary_size > 0) & (ordinary_size < lower))
    normalized_risk = (normalized_size > upper) | ((normalized_size > 0) & (normalized_size < lower))
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        ordinary = terms.std(axis=0, ddof=1) / np.sqrt(maxima.size)
        self_normalized = np.sqrt((residual ** 2).sum(axis=0)) / total
    if np.any(ordinary_risk):
        ordinary[ordinary_risk] = (np.hypot.reduce(centered[:, ordinary_risk], axis=0)
                                   / np.sqrt(maxima.size - 1) / np.sqrt(maxima.size))
    if np.any(normalized_risk):
        self_normalized[normalized_risk] = np.hypot.reduce(residual[:, normalized_risk], axis=0) / total
    return ordinary, self_normalized
