"""Annual-scale Beta limits at an equivalent record length given as an input: the order-statistic law of annual maxima.

The package never estimates an equivalent record length (ERL); ``erl_years`` is a required input with no default,
and its provenance is recorded beside it. With ``n`` the ERL in years and the AEP ``p`` of a row, the
non-exceedance probability of the order statistic at that position among ``n`` independent annual maxima is

    U ~ Beta((n + 1)(1 - p), (n + 1) p)

(at a Weibull position ``p = 1 - k / (n + 1)`` it is the exact law of the ``k``-th smallest maximum, Beta(k, n + 1 -
k); Hutson, A.D. (1999), Calculating nonparametric confidence intervals for quantiles using fractional order
statistics, Journal of Applied Statistics 26(3), 343-353, doi:10.1080/02664769922458). Its two-sided ``level``
quantiles ``u_low, u_high`` give the limits' annual exceedance probabilities ``AEP_common = 1 - u_low`` and
``AEP_rare = 1 - u_high``. Each is computed from whichever side of the law is small, never as one minus a number
near one (which rounds a rare limit's AEP to 0): the exceedance-side quantile of ``1 - U ~ Beta((n + 1) p, (n + 1)(1 -
p))`` (``annual_beta_aep_quantiles``) where it is at most one half, otherwise one minus the non-exceedance quantile,
itself small there. Below an equivalent record length of 20, where RMC.Numerics 2.3.0 cannot give an upper-quantile
limit AEP under 1e-6 accurately, that limit is read as one minus the non-exceedance quantile while it is at least 1e-9
(relative error under about 1e-7). A limit whose AEP is not representable strictly inside (0, 1), or such a limit under
1e-9, leaves its row ``unresolved_beta_quantiles`` with NaN limits; it never raises. At a 90 % level the limits
resolve down to an AEP of about 9.3e-5 at an equivalent record length of 45, 1.4e-4 at 30 and 4.3e-5 at 100. The level
limits are the curve's own annual read at those AEPs, the read that gave its
``level_at_aep`` under the measure's link and count law (``annual_levels``). The law is on the annual scale, so it
needs no rate, no basin-hit fraction and no count law, and it serves every measure: enumerated pairs, the stratified
measure (either link), Poisson events, annual maxima and the water-year cells.

``annual_beta_quantiles`` is the one implementation of the Beta quantiles; the SST runner's order-statistics band
reads it too. The event-scale Beta of catalog events (``stochastics.uncertainty.beta_intervals``) is kept
only as a research reference and is not this product. Intervals are never stacked on
bootstrap or ensemble products.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from stochastics.postprocess import errors, survival
from stochastics.postprocess.measures import (
    AnnualMaximum,
    EnumeratedPairs,
    PoissonEvents,
    RealizationCurve,
    StratifiedAnnual,
    WaterYearCells,
    _invert_on_grid,
)
from stochastics.uncertainty.exact_curve import ExactRainfallMeasure

__all__ = ["BETA_METHOD", "BETA_QUALIFICATION_STATUS", "BETA_STATUSES", "BetaLimits", "annual_beta_aep_quantiles",
           "annual_beta_limit_aeps", "annual_beta_quantiles", "annual_levels", "beta_limits_at_erl"]

_UNTRUSTED_ERL = 20.0
_UNTRUSTED_VALUE = 1e-6
_FALLBACK_FLOOR = 1e-9
_CALIBRATED_NUMERICS = "2.3.0"
"""The RMC.Numerics release the guard above was measured against; the guard comes out when its Beta is corrected."""
# RMC.Numerics 2.3.0's Beta CDF and inverse are wrong (by up to 93 %) at an upper quantile of a small first shape when
# the record is short (equivalent record length 10 or below; none found at 20 or above, in a sweep against
# scipy.stats.beta); every wrong value found was below 1e-9. Those exceedance-side quantiles are treated as not
# representable, with a margin: an equivalent record length below 20, a probability above one half and a value below
# 1e-6.

BETA_METHOD = "annual-order-statistic-beta"
"""The identifier of the Beta law: ``Beta((n + 1)(1 - p), (n + 1) p)`` on the annual non-exceedance probability."""

BETA_QUALIFICATION_STATUS = "unqualified-annual-order-statistic-beta"
"""The qualification of the annual-scale Beta: its coverage is graded only under the SST coverage protocol."""

BETA_STATUSES = ("available", "finite_empirical_endpoint", "unresolved_beta_parameters", "unresolved_beta_quantiles")
"""The states of a Beta row."""

_MEASURES = (EnumeratedPairs, StratifiedAnnual, PoissonEvents, AnnualMaximum, WaterYearCells)


@dataclass(frozen=True, eq=False)
class BetaLimits:
    """Annual-scale Beta limits at an input equivalent record length, one row per return period.

    Parameters
    ----------
    return_periods : numpy.ndarray
        The return periods ``T`` (years).
    aeps : numpy.ndarray
        ``1 / T``.
    point : numpy.ndarray
        The best-estimate level at each AEP (the curve's own annual read).
    lower, upper : numpy.ndarray
        The level limits (NaN where unavailable).
    target_probability : numpy.ndarray
        The annual non-exceedance probability ``1 - p`` of each row.
    lower_probability, upper_probability : numpy.ndarray
        The Beta quantiles ``u_low`` and ``u_high`` of the annual non-exceedance probability.
    aep_common, aep_rare : numpy.ndarray
        The annual exceedance probabilities of the two limits: ``1 - u_low`` and ``1 - u_high`` in exact arithmetic,
        each computed on the small side of the law (``annual_beta_limit_aeps``), so a limit AEP keeps its digits
        where ``lower_probability`` or ``upper_probability`` rounds to 0 or 1.
    statuses : tuple of str
        One of ``BETA_STATUSES`` per row.
    flags : numpy.ndarray
        The int32 flag bits (finite empirical endpoint).
    erl_years : float
        The equivalent record length input, years.
    erl_provenance : str
        Where the input came from.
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
    target_probability: np.ndarray
    lower_probability: np.ndarray
    upper_probability: np.ndarray
    aep_common: np.ndarray
    aep_rare: np.ndarray
    statuses: tuple[str, ...]
    flags: np.ndarray
    erl_years: float
    erl_provenance: str
    level: float
    provenance: dict[str, Any] = field(default_factory=dict)


def annual_beta_quantiles(probability: Any, aeps: Any, erl_years: float) -> Any:
    """Return quantiles of the annual-scale Beta law ``Beta((n + 1)(1 - p), (n + 1) p)`` at each AEP ``p``.

    Each quantile is the RMC.Numerics ``BetaDistribution.InverseCDF``, one distribution per element (the shapes
    differ by element, so no array overload applies).

    Parameters
    ----------
    probability : float or array_like
        The non-exceedance probabilities of the quantiles (for example 0.05 and 0.95), broadcast against ``aeps``.
    aeps : float or array_like
        The annual exceedance probabilities ``p``.
    erl_years : float
        ``n``, the equivalent record length in years: positive and finite.

    Returns
    -------
    float or numpy.ndarray
        The quantiles of the annual non-exceedance probability, shaped like the broadcast inputs; NaN where a shape
        parameter is not positive and finite (an AEP outside (0, 1)), the probability lies outside [0, 1], or the
        quantile is not representable (RMC.Numerics reports an underflow).

    Raises
    ------
    ValueError
        If ``erl_years`` is not positive and finite.

    Examples
    --------
    >>> round(float(annual_beta_quantiles(0.5, 0.5, 1.0)), 12)
    0.5
    """
    return _beta_quantiles(probability, aeps, erl_years, exceedance=False)


def annual_beta_aep_quantiles(probability: Any, aeps: Any, erl_years: float) -> Any:
    """Return quantiles of the annual exceedance probability ``1 - U ~ Beta((n + 1) p, (n + 1)(1 - p))`` at each AEP.

    The same law as ``annual_beta_quantiles``, read on the exceedance side: the ``probability`` quantile here is
    ``1 - annual_beta_quantiles(1 - probability, ...)`` in exact arithmetic, computed in its own tail (RMC.Numerics
    ``BetaDistribution.InverseCDF`` with the shapes swapped), so a rare limit's AEP keeps its digits.

    Parameters
    ----------
    probability : float or array_like
        The probabilities of the quantiles (0.05 gives the rare end of a 90 % interval), broadcast against ``aeps``.
    aeps : float or array_like
        The annual exceedance probabilities ``p``.
    erl_years : float
        ``n``, the equivalent record length in years: positive and finite.

    Returns
    -------
    float or numpy.ndarray
        The quantiles of the annual exceedance probability; NaN where a shape parameter is not positive and finite,
        the probability lies outside [0, 1], the quantile underflows (RMC.Numerics reports an underflow, or a value
        below the smallest normal double), or it lies where RMC.Numerics 2.3.0's Beta inverse is not accurate (an
        equivalent record length below 20, a probability above one half and a quantile below 1e-6).
        A quantile above the largest double below 1 reads 1, which is not an exceedance probability inside (0, 1).

    Raises
    ------
    ValueError
        If ``erl_years`` is not positive and finite.

    Examples
    --------
    >>> float(annual_beta_aep_quantiles(0.05, 1e-3, 45.0)) > 0.0  # 1 - annual_beta_quantiles(0.95, ...) is 0
    True
    """
    return _beta_quantiles(probability, aeps, erl_years, exceedance=True)


def _beta_quantiles(probability: Any, aeps: Any, erl_years: float, *, exceedance: bool) -> Any:
    """Quantiles of ``Beta((n + 1)(1 - p), (n + 1) p)`` (or, with ``exceedance``, of its mirror)."""
    from pynumerics.distributions import Beta  # noqa: PLC0415  (starts .NET on first use)

    n = float(erl_years)
    if not (math.isfinite(n) and n > 0.0):
        raise ValueError(f"erl_years must be positive and finite; got {erl_years!r}.")
    p_aep = np.asarray(aeps, dtype=np.float64)
    shape_u, shape_aep = (n + 1.0) * (1.0 - p_aep), (n + 1.0) * p_aep
    p, a, b = np.broadcast_arrays(np.asarray(probability, dtype=np.float64),
                                  shape_aep if exceedance else shape_u, shape_u if exceedance else shape_aep)
    out = np.full(p.shape, np.nan)
    valid = np.isfinite(a) & np.isfinite(b) & (a > 0) & (b > 0) & (p >= 0) & (p <= 1)
    untrusted = (p > 0.5) if exceedance and n < _UNTRUSTED_ERL else np.zeros(p.shape, dtype=bool)
    tiny = np.finfo(np.float64).tiny
    for index in np.ndindex(p.shape):
        if valid[index]:
            try:
                value = Beta(float(a[index]), float(b[index])).inverse_cdf(float(p[index]))
            except ArithmeticError:  # the quantile underflows the doubles: not representable
                value = math.nan
            # A subnormal result carries no correct digits: not representable either (0 itself stays 0).
            if untrusted[index] and value < _UNTRUSTED_VALUE:
                value = math.nan
            out[index] = math.nan if 0.0 < value < tiny else value
    return float(out) if out.ndim == 0 else out


def annual_beta_limit_aeps(probability: Any, aeps: Any, erl_years: float) -> np.ndarray:
    """Return the AEP ``1 - u`` of the Beta limit at ``probability``, computed on the small side of the law.

    ``1 - annual_beta_quantiles(1 - probability, aeps, erl_years)`` in exact arithmetic: the exceedance-side quantile
    (``annual_beta_aep_quantiles``) where it is at most one half, else one minus the non-exceedance quantile, which is
    small there. ``probability`` 0.05 gives the rare limit of a 90 % interval and 0.95 the common one.

    Parameters
    ----------
    probability : float or array_like
        The exceedance-side probability of the limit.
    aeps : float or array_like
        The annual exceedance probabilities ``p``.
    erl_years : float
        ``n``, the equivalent record length in years: positive and finite.

    Returns
    -------
    numpy.ndarray
        The limits' AEPs, at least one-dimensional; NaN where neither side is representable, including a limit
        under 1e-9 whose exceedance side RMC.Numerics 2.3.0 cannot give accurately (below an equivalent record length
        of 20).

    Raises
    ------
    ValueError
        If ``erl_years`` is not positive and finite.

    Examples
    --------
    >>> float(annual_beta_limit_aeps(0.05, [1e-3], 45.0)[0]) > 0.0
    True
    """
    return _small_side(annual_beta_aep_quantiles(probability, aeps, erl_years),
                       np.atleast_1d(np.asarray(annual_beta_quantiles(1.0 - np.asarray(probability, dtype=np.float64),
                                                                      aeps, erl_years), dtype=np.float64)))


def _small_side(exceedance: Any, non_exceedance: np.ndarray) -> np.ndarray:
    """Return a limit's AEP: the exceedance-side quantile where it is at most 1/2, else 1 minus the other side's.

    Where the exceedance side is NaN (an underflow, or a quantile RMC.Numerics cannot give accurately), one minus the
    other side is used only while it is at least ``_FALLBACK_FLOOR`` (1e-9): there its cancellation error is at most
    about 1e-7 relative. Below that it would be the cancelled value, so the AEP stays NaN.
    """
    x = np.atleast_1d(np.asarray(exceedance, dtype=np.float64))
    complement = 1.0 - np.asarray(non_exceedance, dtype=np.float64)
    with np.errstate(invalid="ignore"):
        fallback = np.where(complement >= _FALLBACK_FLOOR, complement, np.nan)
        return np.where(np.isnan(x), fallback, np.where(x <= 0.5, x, complement))


def annual_levels(curve: RealizationCurve, measure: Any, aeps: Any) -> np.ndarray:
    """Return a curve's levels at annual AEPs, read exactly as the curve read its ``level_at_aep``.

    Enumerated pairs read the exact atom measure through their count law; the stratified measure reads its survival
    kernel at the per-event probabilities of its link (or at the AEPs under the identity link); Poisson events and
    annual maxima read their annual kernel (or the curve's own plotting-position or order-statistic reader); the
    water-year cells interpolate their curve in the standard Normal quantile between the level-grid nodes.

    Parameters
    ----------
    curve : stochastics.postprocess.measures.RealizationCurve
        The best-estimate curve.
    measure : object
        Its measure.
    aeps : array_like
        Annual exceedance probabilities, each in [0, 1].

    Returns
    -------
    numpy.ndarray
        The levels (NaN where the measure defines none).

    Raises
    ------
    ValueError
        If the measure is not one of the five, or the curve carries no kernel to read.
    """
    grid = np.atleast_1d(np.asarray(aeps, dtype=np.float64))
    if not isinstance(measure, _MEASURES):
        raise ValueError(f"Beta limits read the five frequency measures; got {type(measure).__name__}.")
    if curve.level_reader is not None:
        return np.asarray(curve.level_reader(grid), dtype=np.float64)
    if isinstance(measure, WaterYearCells):
        return _invert_on_grid(np.asarray(curve.levels, dtype=np.float64),
                               np.asarray(curve.aep_at_level, dtype=np.float64), grid)[0]
    prepared = curve.prepared
    if prepared is None:
        raise ValueError("The curve carries no survival kernel to read the limits on.")
    if isinstance(measure, EnumeratedPairs):
        exact = ExactRainfallMeasure(prepared.sorted_values, prepared.sorted_weights, curve.rate)
        return measure.read(exact, np.zeros(1), grid).level_at_aep
    if isinstance(measure, StratifiedAnnual):
        return measure.read(prepared, np.zeros(1), grid, curve.rate).level_at_aep
    return survival.levels_at(prepared, grid, bool(getattr(measure, "is_logarithmic", False)))


def _support_top(curve: RealizationCurve, measure: Any) -> float:
    """Return the largest level the curve's read can return (its finite empirical endpoint), NaN for the cells."""
    prepared = curve.prepared
    if isinstance(measure, WaterYearCells) or prepared is None or not prepared.support_count:
        return math.nan
    return float(prepared.support_values[0])


def beta_limits_at_erl(curve: RealizationCurve, measure: Any, *, erl_years: float, return_periods: Any = None,
                       aeps: Any = None, level: float = 0.90, erl_provenance: str = "input") -> BetaLimits:
    """Return the annual-scale Beta limits at an input equivalent record length.

    Parameters
    ----------
    curve : stochastics.postprocess.measures.RealizationCurve
        The single best-estimate curve (a single pass of the measure).
    measure : object
        Its measure: ``EnumeratedPairs``, ``StratifiedAnnual``, ``PoissonEvents``, ``AnnualMaximum`` or
        ``WaterYearCells``, under any link and count law.
    erl_years : float
        The equivalent record length in years: required, positive and finite (never estimated here).
    return_periods : array_like, optional
        The return periods (years, each above 1); give these or ``aeps``.
    aeps : array_like, optional
        The annual exceedance probabilities (``T = 1 / AEP``).
    level : float, default 0.90
        The two-sided level in (0, 1).
    erl_provenance : str, default 'input'
        The input's provenance (for example ``"placeholder-2026-12"``).

    Returns
    -------
    BetaLimits
        The rows.

    Raises
    ------
    ValueError
        If the ERL or level is invalid, neither or both grids are given, or the measure is not one of the five.
    """
    if erl_years is None or not math.isfinite(float(erl_years)) or float(erl_years) <= 0.0:
        raise ValueError(f"erl_years is a required positive input; got {erl_years!r}.")
    if not 0.0 < float(level) < 1.0:
        raise ValueError(f"level must lie in (0, 1); got {level!r}.")
    if (return_periods is None) == (aeps is None):
        raise ValueError("Give exactly one of return_periods and aeps.")
    if not isinstance(measure, _MEASURES):
        raise ValueError(f"Beta limits read the five frequency measures; got {type(measure).__name__}.")
    periods = np.atleast_1d(np.asarray(return_periods, dtype=np.float64)) if return_periods is not None \
        else 1.0 / np.atleast_1d(np.asarray(aeps, dtype=np.float64))
    grid = 1.0 / periods
    n = float(erl_years)
    tail = (1.0 - float(level)) / 2.0
    u_low = np.atleast_1d(np.asarray(annual_beta_quantiles(tail, grid, n), dtype=np.float64))
    u_high = np.atleast_1d(np.asarray(annual_beta_quantiles(1.0 - tail, grid, n), dtype=np.float64))
    readable = (grid >= 0.0) & (grid <= 1.0)
    point = np.full(grid.size, np.nan)
    if bool(readable.any()):
        point[readable] = annual_levels(curve, measure, grid[readable])
    shaped = (grid > 0.0) & (grid < 1.0)
    # Each limit's AEP from the small side of the law: 1 - u_high rounds a rare limit's AEP to 0, and the
    # exceedance-side quantile near 1 rounds a common limit's to 1; one of the two is always in its lower half.
    aep_common = _small_side(annual_beta_aep_quantiles(1.0 - tail, grid, n), u_low)
    aep_rare = _small_side(annual_beta_aep_quantiles(tail, grid, n), u_high)
    tiny = np.finfo(np.float64).tiny
    with np.errstate(invalid="ignore"):
        resolved = (np.isfinite(u_low) & np.isfinite(u_high) & (aep_common >= tiny) & (aep_common < 1.0)
                    & (aep_rare >= tiny) & (aep_rare < 1.0))
    common = np.where(resolved, aep_common, np.nan)
    rare = np.where(resolved, aep_rare, np.nan)
    lower = np.full(grid.size, np.nan)
    upper = np.full(grid.size, np.nan)
    if bool(resolved.any()):
        lower[resolved] = annual_levels(curve, measure, common[resolved])
        upper[resolved] = annual_levels(curve, measure, rare[resolved])
    top = _support_top(curve, measure)
    flags = np.zeros(grid.size, dtype=np.int32)
    statuses = []
    for i in range(grid.size):
        if not shaped[i]:
            statuses.append("unresolved_beta_parameters")
        elif not resolved[i]:
            statuses.append("unresolved_beta_quantiles")
        elif math.isfinite(top) and upper[i] == top:
            statuses.append("finite_empirical_endpoint")
            flags[i] |= errors.FLAG_FINITE_EMPIRICAL_ENDPOINT
        else:
            statuses.append("available")
    provenance = {"uncertainty_method": "beta-erl", "beta_method": BETA_METHOD, "erl_years_input": n,
                  "erl_provenance": str(erl_provenance), "measure": getattr(measure, "name", "")}
    return BetaLimits(return_periods=periods, aeps=grid, point=point, lower=lower, upper=upper,
                      target_probability=1.0 - grid, lower_probability=u_low, upper_probability=u_high,
                      aep_common=common, aep_rare=rare, statuses=tuple(statuses), flags=flags, erl_years=n,
                      erl_provenance=str(erl_provenance), level=float(level), provenance=provenance)
