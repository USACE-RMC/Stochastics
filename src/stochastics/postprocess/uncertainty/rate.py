"""The storm-count rate interval of an SST curve at a record length, read back through the curve.

An SST curve estimates the annual rate Lambda(z) = lambda S(z) of storms deeper than z from every storm of its catalog,
not from n annual maxima, so its uncertainty is that of a rate. With n the record length in years, Lambda_p = -ln(1 - p)
the rate at a row's AEP p, and c = rate Y / N the curve's storm rate over the catalog's (the catalog's actual storms per
year of exposure), the interval is

    Lambda ~ Gamma(shape (n + 1) Lambda_p / c, rate (n + 1) / c),   mean Lambda_p,   variance c Lambda_p / (n + 1),

and its two-sided ``level`` quantiles give the limits' AEPs, 1 - exp(-Lambda). The limits are the curve's own annual
read at those AEPs (``beta.annual_levels``), so a count law other than Poisson changes only the read-back, as it does for
the Beta. With ``overlap``, each row reads its own record n_k = n kappa_bar / kappa_k, the catalog's overlap curve
(``stochastics.uncertainty.erl.overlap_curve``).

The interval is graded by the coverage cards (``docs/technical-reference/effective-record-length.md``): at the cards'
record lengths it covers
87 to 93 % on average over AEP 0.95 to 0.05 on the three study basins, where the annual Beta over-covers the frequent AEPs
by g(p) = p / ((1 - p)(-ln(1 - p))), 6.3 at AEP 0.95. Rows outside AEP 0.95 to 0.05 are ungraded.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from stochastics.postprocess import errors
from stochastics.postprocess.uncertainty.beta import _MEASURES, _support_top, annual_levels

__all__ = ["RATE_METHOD", "RATE_QUALIFICATION_STATUS", "RATE_STATUSES", "RateLimits", "storm_rate_aep_quantiles", "storm_rate_limits"]

RATE_METHOD = "storm-count-gamma-rate"
"""The identifier of the law: ``Gamma((n + 1) Lambda_p / c, rate (n + 1) / c)`` on the annual rate at AEP p."""

RATE_QUALIFICATION_STATUS = "graded-sst-storm-rate-aep-0.95-0.05"
"""The qualification of the rate interval: graded by the coverage cards on AEP 0.95 to 0.05 only."""

RATE_STATUSES = ("available", "finite_empirical_endpoint", "unresolved_parameters", "unresolved_quantiles")
"""The states of a row."""


@dataclass(frozen=True, eq=False)
class RateLimits:
    """Storm-count rate limits at a record length, one row per return period.

    Parameters
    ----------
    return_periods : numpy.ndarray
        The return periods ``T`` (years).
    aeps : numpy.ndarray
        The AEPs: the caller's ``aeps`` exactly, or ``1 / T`` for given return periods.
    point : numpy.ndarray
        The best-estimate level at each AEP (the curve's own annual read).
    lower, upper : numpy.ndarray
        The level limits (NaN where unavailable).
    aep_common, aep_rare : numpy.ndarray
        The annual exceedance probabilities of the two limits.
    record_years : numpy.ndarray
        Each row's record n_k: the record length times its overlap factor.
    statuses : tuple of str
        One of ``RATE_STATUSES`` per row.
    flags : numpy.ndarray
        The int32 flag bits (finite empirical endpoint).
    erl_years : float
        The record length input, years.
    rate_c : float
        The storm-rate factor c.
    level : float
        The two-sided level.
    provenance : dict
        The metadata the results contract records.
    """

    return_periods: np.ndarray
    aeps: np.ndarray
    point: np.ndarray
    lower: np.ndarray
    upper: np.ndarray
    aep_common: np.ndarray
    aep_rare: np.ndarray
    record_years: np.ndarray
    statuses: tuple[str, ...]
    flags: np.ndarray
    erl_years: float
    rate_c: float
    level: float
    provenance: dict[str, Any] = field(default_factory=dict)


def storm_rate_aep_quantiles(probability: Any, aeps: Any, record_years: Any, rate_c: float) -> Any:
    """Return the AEP 1 - exp(-Lambda) at quantiles of Lambda ~ Gamma((n + 1) Lambda_p / c, rate (n + 1) / c) at each AEP p.

    Each quantile is the RMC.Numerics ``GammaDistribution.InverseCDF``, one distribution per element (the shapes differ by
    element).

    Parameters
    ----------
    probability : float or array_like
        The non-exceedance probabilities of the quantiles of Lambda, broadcast against ``aeps``.
    aeps : float or array_like
        The annual exceedance probabilities p.
    record_years : float or array_like
        The record n, years, positive and finite; broadcast against ``aeps``.
    rate_c : float
        The storm-rate factor c, positive and finite.

    Returns
    -------
    float or numpy.ndarray
        The AEP at each quantile; NaN where p is outside (0, 1) or the probability outside [0, 1].

    Raises
    ------
    ValueError
        If ``record_years`` or ``rate_c`` is not positive and finite.
    """
    from pynumerics.distributions import GammaDistribution  # noqa: PLC0415  (starts .NET on first use)

    c = float(rate_c)
    if not (math.isfinite(c) and c > 0.0):
        raise ValueError(f"rate_c must be positive and finite; got {rate_c!r}.")
    n_all = np.asarray(record_years, dtype=np.float64)
    if not bool(np.all(np.isfinite(n_all) & (n_all > 0.0))):
        raise ValueError(f"record_years must be positive and finite; got {record_years!r}.")
    p_aep = np.asarray(aeps, dtype=np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        lam = -np.log1p(-p_aep)
    q, lam, n = np.broadcast_arrays(np.asarray(probability, dtype=np.float64), lam, n_all)
    shape, scale = (n + 1.0) * lam / c, c / (n + 1.0)
    out = np.full(q.shape, np.nan)
    valid = (p_aep > 0.0) & (p_aep < 1.0) if p_aep.ndim == 0 else np.broadcast_to((p_aep > 0.0) & (p_aep < 1.0), q.shape)
    valid = valid & np.isfinite(shape) & (shape > 0.0) & (q >= 0.0) & (q <= 1.0)
    for index in np.ndindex(q.shape):
        if valid[index]:
            rate = GammaDistribution(float(scale[index]), float(shape[index])).inverse_cdf(float(q[index]))
            out[index] = -math.expm1(-rate)
    return float(out) if out.ndim == 0 else out


def storm_rate_limits(curve: Any, measure: Any, *, erl_years: float, rate_c: float, overlap: Any = None, return_periods: Any = None,
                      aeps: Any = None, level: float = 0.90, erl_provenance: str = "input", rate_c_provenance: str = "input") -> RateLimits:
    """Return the storm-count rate limits of a curve at a record length.

    Parameters
    ----------
    curve : stochastics.postprocess.measures.RealizationCurve
        The single best-estimate curve.
    measure : object
        Its measure, one of the five the Beta reads.
    erl_years : float
        The record length n, years: required, positive and finite.
    rate_c : float
        The storm-rate factor c, positive and finite: 1 on a parametric curve.
    overlap : array_like, optional
        Each row's overlap factor kappa_bar / kappa_k, parallel to the rows, positive; default none (every factor 1).
    return_periods : array_like, optional
        The return periods (years); give these or ``aeps``.
    aeps : array_like, optional
        The annual exceedance probabilities, kept exactly as ``RateLimits.aeps`` (the return periods are ``1 / aeps``).
    level : float, default 0.90
        The two-sided level in (0, 1).
    erl_provenance : str, default 'input'
        The record length's provenance.
    rate_c_provenance : str, default 'input'
        The provenance of c (``computed`` or ``stated``).

    Returns
    -------
    RateLimits
        The rows.

    Raises
    ------
    ValueError
        If an input is invalid, neither or both grids are given, or the measure is not one of the five.
    """
    if erl_years is None or not math.isfinite(float(erl_years)) or float(erl_years) <= 0.0:
        raise ValueError(f"erl_years is a required positive input; got {erl_years!r}.")
    if rate_c is None or not math.isfinite(float(rate_c)) or float(rate_c) <= 0.0:
        raise ValueError(f"rate_c must be positive and finite; got {rate_c!r}.")
    if not 0.0 < float(level) < 1.0:
        raise ValueError(f"level must lie in (0, 1); got {level!r}.")
    if (return_periods is None) == (aeps is None):
        raise ValueError("Give exactly one of return_periods and aeps.")
    if not isinstance(measure, _MEASURES):
        raise ValueError(f"Rate limits read the five frequency measures; got {type(measure).__name__}.")
    # The grid given is the grid kept: 1 / (1 / p) differs from p in the last bit for some p, and a product read by
    # AEP (the results contract's rows) must carry the caller's AEPs exactly.
    if return_periods is not None:
        periods = np.atleast_1d(np.asarray(return_periods, dtype=np.float64))
        grid = 1.0 / periods
    else:
        grid = np.atleast_1d(np.asarray(aeps, dtype=np.float64)).copy()
        periods = 1.0 / grid
    factors = np.ones(grid.size) if overlap is None else np.atleast_1d(np.asarray(overlap, dtype=np.float64))
    if factors.shape != grid.shape or not bool(np.all(np.isfinite(factors) & (factors > 0.0))):
        raise ValueError(f"overlap must hold one positive factor per row; got {overlap!r}.")
    n = float(erl_years)
    records = n * factors
    c = float(rate_c)
    tail = (1.0 - float(level)) / 2.0
    common = np.atleast_1d(np.asarray(storm_rate_aep_quantiles(1.0 - tail, grid, records, c), dtype=np.float64))
    rare = np.atleast_1d(np.asarray(storm_rate_aep_quantiles(tail, grid, records, c), dtype=np.float64))
    point = np.full(grid.size, np.nan)
    readable = (grid > 0.0) & (grid < 1.0)
    if bool(readable.any()):
        point[readable] = annual_levels(curve, measure, grid[readable])
    resolved = np.isfinite(common) & np.isfinite(rare)
    lower, upper = np.full(grid.size, np.nan), np.full(grid.size, np.nan)
    top = _support_top(curve, measure)
    ends = resolved & (rare <= 0.0)
    inner = resolved & ~ends
    if bool(resolved.any()):
        lower[resolved] = annual_levels(curve, measure, common[resolved])
    if bool(inner.any()):
        upper[inner] = annual_levels(curve, measure, rare[inner])
    upper[ends] = top
    flags = np.zeros(grid.size, dtype=np.int32)
    statuses = []
    for i in range(grid.size):
        if not readable[i]:
            statuses.append("unresolved_parameters")
        elif not resolved[i] or not np.isfinite(lower[i]):
            statuses.append("unresolved_quantiles")
        elif math.isfinite(top) and (ends[i] or not np.isfinite(upper[i]) or upper[i] >= top):
            upper[i] = top
            statuses.append("finite_empirical_endpoint")
            flags[i] |= errors.FLAG_FINITE_EMPIRICAL_ENDPOINT
        else:
            statuses.append("available")
    provenance = {"uncertainty_method": "storm-rate", "rate_method": RATE_METHOD, "erl_years_input": n,
                  "erl_provenance": str(erl_provenance), "rate_c": c, "rate_c_provenance": str(rate_c_provenance),
                  "overlap": overlap is not None, "graded_aep_range": "0.95,0.05", "measure": getattr(measure, "name", "")}
    return RateLimits(return_periods=periods, aeps=grid, point=point, lower=lower, upper=upper, aep_common=common, aep_rare=rare,
                      record_years=records, statuses=tuple(statuses), flags=flags, erl_years=n, rate_c=c, level=float(level),
                      provenance=provenance)
