"""GEV fits to published quantiles by the method of percentiles, and the AEP-range screening check.

``fit_gev_to_quantiles`` and ``validate_aep_range`` run in a fixed operation order
on the Numerics members (the GEV
quantiles, ``Brent.Solve`` and ``BrentSearch``, through ``pynumerics``), so the fitted parameters
are reproducible bit for bit on the same platform.

The fit minimizes the sum of squared quantile errors over the full supplied (AEP, depth) table.
At a fixed Hosking shape κ the GEV quantile ``xi + alpha g_kappa(p)`` is linear in (ξ, α), so
exact centered least squares profiles them out and the fit is a bounded one-dimensional search
over κ in [-10, 10]: a coarse grid (0.5 on the wings, 0.1 across [-2, 2]), a ``BrentSearch``
polish within 0.5 of the best grid point at relative tolerance 1e-12, then compete-and-win
among the polished shape, the exact three-quantile ratio seed (a Brent root, exact on
GEV-consistent tables), the Gumbel shape and the grid best, in that order; a shape within
2e-5 of a bound snaps to it and is flagged. Numerics' sign convention holds: κ < 0 is the
heavy upper tail.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from stochastics._dotnet import format_g17
from stochastics.frequency._common import argument_error, require_list
from pynumerics import distributions as _rmc_distributions
from pynumerics.marshal import to_net_doubles, to_numpy_doubles

from stochastics._dotnet.netmath import _div, _exp, _log, _sqrt
from pynumerics.optimization import BrentSearch
from pynumerics.roots import brent_solve
from pynumerics.distributions import GeneralizedExtremeValue
from pynumerics.errors import net_errors

__all__ = [
    "KAPPA_LOWER_BOUND",
    "KAPPA_UPPER_BOUND",
    "AepRangeValidation",
    "GevQuantileFitResult",
    "fit_gev_to_quantiles",
    "validate_aep_range",
]

KAPPA_LOWER_BOUND = -10.0
"""The inclusive lower bound of the Hosking shape search (``KappaLowerBound``)."""

KAPPA_UPPER_BOUND = 10.0
"""The inclusive upper bound of the Hosking shape search (``KappaUpperBound``)."""

_BOUND_SNAP_FRACTION = 1e-6
"""The fraction of the shape-bound range within which a solution snaps to the bound."""

_GUMBEL_SHAPE_LIMIT = 1e-10
"""Below this magnitude the three-quantile ratio uses its Gumbel limit."""


@dataclass(frozen=True)
class GevQuantileFitResult:
    """The outcome of a GEV quantile fit (``GevQuantileFitResult``).

    Parameters
    ----------
    xi : float
        The fitted location ξ.
    alpha : float
        The fitted scale α.
    kappa : float
        The fitted Hosking shape κ.
    root_mean_square_error : float
        The quantile-space root-mean-square error over the full table.
    point_count : int
        The number of (AEP, depth) pairs fitted.
    kappa_at_bound : bool
        Whether the shape snapped to a search bound.
    minimum_aep : float
        The rarest AEP the table covered.
    maximum_aep : float
        The most frequent AEP the table covered.
    """

    xi: float
    alpha: float
    kappa: float
    root_mean_square_error: float
    point_count: int
    kappa_at_bound: bool
    minimum_aep: float
    maximum_aep: float

    @property
    def distribution(self) -> GeneralizedExtremeValue:
        """A new GEV with the fitted parameters (``Distribution``)."""
        return GeneralizedExtremeValue(self.xi, self.alpha, self.kappa)

    def to_dict(self) -> dict[str, Any]:
        """Return the result as a JSON-ready dictionary.

        Returns
        -------
        dict
            The fields by name.
        """
        return {"xi": self.xi, "alpha": self.alpha, "kappa": self.kappa,
                "root_mean_square_error": self.root_mean_square_error, "point_count": self.point_count,
                "kappa_at_bound": self.kappa_at_bound, "minimum_aep": self.minimum_aep,
                "maximum_aep": self.maximum_aep}

    @classmethod
    def from_dict(cls, values: dict[str, Any]) -> GevQuantileFitResult:
        """Rebuild a result from ``to_dict`` output.

        Parameters
        ----------
        values : dict
            The fields by name.

        Returns
        -------
        GevQuantileFitResult
            The result.
        """
        return cls(float(values["xi"]), float(values["alpha"]), float(values["kappa"]),
                   float(values["root_mean_square_error"]), int(values["point_count"]),
                   bool(values["kappa_at_bound"]), float(values["minimum_aep"]), float(values["maximum_aep"]))


@dataclass(frozen=True)
class AepRangeValidation:
    """The verdict of an AEP-range check (``AepRangeValidation``).

    Parameters
    ----------
    is_sufficient : bool
        Whether the table covers both required ends.
    frequent_end_short : bool
        Whether the most frequent covered AEP falls short of the required frequent AEP.
    rare_end_short : bool
        Whether the rarest covered AEP falls short of the required rare AEP.
    covered_frequent_aep : float
        The most frequent AEP the table covers.
    covered_rare_aep : float
        The rarest AEP the table covers.
    required_frequent_aep : float
        The required frequent-end AEP.
    required_rare_aep : float
        The required rare-end AEP.
    messages : tuple of str
        One warning per short end, naming where GEV extrapolation begins.
    """

    is_sufficient: bool
    frequent_end_short: bool
    rare_end_short: bool
    covered_frequent_aep: float
    covered_rare_aep: float
    required_frequent_aep: float
    required_rare_aep: float
    messages: tuple[str, ...] = field(default_factory=tuple)

    def __post_init__(self) -> None:
        """Copy the messages into a tuple, so a caller's list cannot reach the verdict."""
        object.__setattr__(self, "messages", tuple(str(m) for m in self.messages))

    def to_dict(self) -> dict[str, Any]:
        """Return the verdict as a JSON-ready dictionary.

        Returns
        -------
        dict
            The fields by name (``messages`` as a list).
        """
        return {"is_sufficient": self.is_sufficient, "frequent_end_short": self.frequent_end_short,
                "rare_end_short": self.rare_end_short, "covered_frequent_aep": self.covered_frequent_aep,
                "covered_rare_aep": self.covered_rare_aep, "required_frequent_aep": self.required_frequent_aep,
                "required_rare_aep": self.required_rare_aep, "messages": list(self.messages)}

    @classmethod
    def from_dict(cls, values: dict[str, Any]) -> AepRangeValidation:
        """Rebuild a verdict from ``to_dict`` output.

        Parameters
        ----------
        values : dict
            The fields by name.

        Returns
        -------
        AepRangeValidation
            The verdict.
        """
        return cls(bool(values["is_sufficient"]), bool(values["frequent_end_short"]), bool(values["rare_end_short"]),
                   float(values["covered_frequent_aep"]), float(values["covered_rare_aep"]),
                   float(values["required_frequent_aep"]), float(values["required_rare_aep"]),
                   tuple(str(m) for m in values.get("messages", ())))


class _UnitBasis:
    """The unit GEV quantiles ``g_kappa(p)`` at the fit's probabilities, from one reused Numerics GEV.

    The shape search evaluates the basis a few hundred times per fit, so the probe and the
    probabilities stay on the .NET side: ``SetParameters(0, 1, kappa)`` on the probe, then one
    ``InverseCDF(IList<double>)`` call, which evaluates ``InverseCDF(p[i])`` in order, exactly the
    values of a new ``GeneralizedExtremeValue(0, 1, kappa)`` per trial.
    """

    def __init__(self, p: Sequence[float]) -> None:
        # The one accepted use of a raw .NET object outside the public pynumerics API (an accepted .NET exception):
        # the probe and the cached .NET probability array avoid a marshal per trial, a measured hot path.
        self._probe = _rmc_distributions.GeneralizedExtremeValue(0.0, 1.0, 0.0).net
        self._p = to_net_doubles(np.asarray(p, dtype=np.float64))

    def __call__(self, kappa: float) -> list[float]:
        """Return ``g_kappa(p)`` as a list."""
        with net_errors():
            self._probe.SetParameters(0.0, 1.0, float(kappa))
            return to_numpy_doubles(self._probe.InverseCDF(self._p)).tolist()


def _profile(p: Sequence[float], q: Sequence[float], kappa: float,
             unit_basis: _UnitBasis | None = None,
             weights: Sequence[float] | None = None) -> tuple[float, float, float]:
    """Profile (ξ, α) at a fixed shape by exact centered least squares (``ProfileAt``).

    Returns ``(xi, alpha, sum_of_squares)``; a non-positive or NaN ``alpha`` marks a retreating trial.
    With ``weights`` each squared residual carries its weight (weighted means, weighted sums).
    """
    m = len(p)
    basis = (unit_basis or _UnitBasis(p))(kappa)
    if weights is not None:
        return _weighted_profile(basis, q, weights)
    basis_mean = 0.0
    depth_mean = 0.0
    for i in range(m):
        basis_mean += basis[i]
        depth_mean += q[i]
    basis_mean /= m
    depth_mean /= m
    cross_sum = 0.0
    basis_sum = 0.0
    for i in range(m):
        centered = basis[i] - basis_mean
        cross_sum += centered * (q[i] - depth_mean)
        basis_sum += centered * centered
    alpha = cross_sum / basis_sum if basis_sum > 0.0 else math.nan
    xi = depth_mean - alpha * basis_mean
    sum_of_squares = 0.0
    for i in range(m):
        residual = q[i] - xi - alpha * basis[i]
        sum_of_squares += residual * residual
    return xi, alpha, sum_of_squares


def _weighted_profile(basis: Sequence[float], q: Sequence[float],
                      weights: Sequence[float]) -> tuple[float, float, float]:
    """The weighted least-squares profile of (ξ, α) on a unit basis; sums sequential in node order."""
    m = len(q)
    total_weight = 0.0
    basis_mean = 0.0
    depth_mean = 0.0
    for i in range(m):
        total_weight += weights[i]
        basis_mean += weights[i] * basis[i]
        depth_mean += weights[i] * q[i]
    basis_mean /= total_weight
    depth_mean /= total_weight
    cross_sum = 0.0
    basis_sum = 0.0
    for i in range(m):
        centered = basis[i] - basis_mean
        cross_sum += weights[i] * centered * (q[i] - depth_mean)
        basis_sum += weights[i] * centered * centered
    alpha = cross_sum / basis_sum if basis_sum > 0.0 else math.nan
    xi = depth_mean - alpha * basis_mean
    sum_of_squares = 0.0
    for i in range(m):
        residual = q[i] - xi - alpha * basis[i]
        sum_of_squares += weights[i] * residual * residual
    return xi, alpha, sum_of_squares


def _weighted_centered_sum_of_squares(q: Sequence[float], weights: Sequence[float]) -> float:
    """Return ``sum(w (q - mean_w(q))**2)``, the weighted retreat objective."""
    total_weight = 0.0
    mean = 0.0
    for value, weight in zip(q, weights, strict=True):
        total_weight += weight
        mean += weight * value
    mean /= total_weight
    total = 0.0
    for value, weight in zip(q, weights, strict=True):
        centered = value - mean
        total += weight * centered * centered
    return total


def _centered_sum_of_squares(q: Sequence[float]) -> float:
    """Return ``sum((q - mean(q))**2)``, the retreat objective (``CenteredSumOfSquares``)."""
    mean = 0.0
    for value in q:
        mean += value
    mean /= len(q)
    total = 0.0
    for value in q:
        centered = value - mean
        total += centered * centered
    return total


def _shape_seed(p: Sequence[float], q: Sequence[float]) -> float:
    """Solve the exact three-quantile shape ratio for a starting κ (``SolveShapeSeed``); non-fatal."""
    m = len(p)
    first, middle, last = 0, m // 2, m - 1
    y1 = -_log(p[first])
    y2 = -_log(p[middle])
    y3 = -_log(p[last])
    a = _log(_div(y3, y2))
    b = _log(_div(y1, y2))
    ratio = _div(q[last] - q[middle], q[middle] - q[first])
    if math.isnan(a) or math.isnan(b) or math.isnan(ratio) or b <= 0.0 or a >= 0.0 or not (ratio > 0.0):
        return 0.0

    def residual(kappa: float) -> float:
        if abs(kappa) < _GUMBEL_SHAPE_LIMIT:
            return _div(-a, b) - ratio
        return _div(1.0 - _exp(kappa * a), _exp(kappa * b) - 1.0) - ratio

    lower_residual = residual(KAPPA_LOWER_BOUND)
    upper_residual = residual(KAPPA_UPPER_BOUND)
    if math.isnan(lower_residual) or math.isnan(upper_residual):
        return 0.0
    if lower_residual * upper_residual > 0.0:
        return KAPPA_LOWER_BOUND if abs(lower_residual) <= abs(upper_residual) else KAPPA_UPPER_BOUND
    try:
        with net_errors():
            return brent_solve(residual, KAPPA_LOWER_BOUND, KAPPA_UPPER_BOUND, 1e-12)
    except ValueError:
        return 0.0


def fit_gev_to_quantiles(aeps: Any, depths: Any, *, relative: bool = False) -> GevQuantileFitResult:
    """Fit a GEV to (AEP, depth) quantile pairs by the method of percentiles (``FitGevToQuantiles``).

    Parameters
    ----------
    aeps : sequence of float
        The annual exceedance probabilities, at least three, strictly inside (0, 1), distinct, in
        either order.
    depths : sequence of float
        The depths at those AEPs, positive, finite and strictly increasing with rarity.
    relative : bool, default False
        Minimize the relative residuals ``(q_i - fit_i) / q_i`` (each squared residual weighted by
        ``1 / q_i**2``) instead of the absolute ones, so a ladder whose depths span decades is fit
        at its frequent end as closely as at its rare end. The reported RMSE is then relative.

    Returns
    -------
    GevQuantileFitResult
        The fitted (ξ, α, κ), the quantile-space RMSE (relative with ``relative=True``), the point
        count, the bound flag and the covered AEP range.

    Raises
    ------
    TypeError
        If a series is None.
    ValueError
        If fewer than three pairs are supplied, the lengths differ, an AEP is outside (0, 1) or
        repeats, or a depth is non-positive, non-finite or not strictly increasing with rarity.

    Examples
    --------
    >>> from stochastics.frequency.fit import fit_gev_to_quantiles
    >>> fit = fit_gev_to_quantiles([0.5, 0.1, 0.01, 0.001], [4.4, 6.5, 10.3, 14.9])
    >>> fit.point_count, fit.kappa_at_bound
    (4, False)
    """
    aep_values = require_list(aeps, 3, "aeps")
    depth_values = require_list(depths, 3, "depths")
    if len(aep_values) != len(depth_values):
        raise argument_error("AEPs and depths must have the same length.", "depths")
    m = len(aep_values)
    minimum_aep = math.inf
    maximum_aep = 0.0
    for i in range(m):
        aep = aep_values[i]
        if math.isnan(aep) or aep <= 0.0 or aep >= 1.0:
            raise argument_error(f"AEP at index {i} must lie strictly inside (0, 1).", "aeps")
        if 1.0 - aep == 1.0:
            raise argument_error(f"AEP at index {i} is so small that 1 - AEP rounds to 1; its non-exceedance node "
                                 "cannot be represented.", "aeps")
        depth = depth_values[i]
        if not (depth > 0.0) or math.isnan(depth) or math.isinf(depth):
            raise argument_error(f"Depth at index {i} must be positive and finite.", "depths")
        minimum_aep = min(minimum_aep, aep)
        maximum_aep = max(maximum_aep, aep)

    # Normalize to non-exceedance ascending (frequent to rare), then require strict monotonicity.
    order = sorted(range(m), key=lambda i: aep_values[i], reverse=True)
    p = [1.0 - aep_values[i] for i in order]
    q = [depth_values[i] for i in order]
    for i in range(1, m):
        if not (p[i] > p[i - 1]):
            raise argument_error("AEPs must be strictly monotone (no repeats).", "aeps")
        if not (q[i] > q[i - 1]):
            raise argument_error("Depths must be strictly increasing with rarity.", "depths")

    centered_total: list[float] = []
    unit_basis = _UnitBasis(p)
    weights = [1.0 / (value * value) for value in q] if relative else None

    def profiled_sum_of_squares(kappa: float) -> float:
        _, alpha, sse = _profile(p, q, kappa, unit_basis, weights)
        if alpha > 0.0:
            return sse
        if not centered_total:
            centered_total.append(_centered_sum_of_squares(q) if weights is None
                                  else _weighted_centered_sum_of_squares(q, weights))
        return centered_total[0]

    seed_kappa = _shape_seed(p, q)

    best_kappa = 0.0
    best_sse = math.inf

    def consider(kappa: float) -> None:
        nonlocal best_kappa, best_sse
        sse = profiled_sum_of_squares(kappa)
        if sse < best_sse:
            best_sse = sse
            best_kappa = kappa

    for i in range(16):
        consider(-10.0 + 0.5 * i)
    for i in range(41):
        consider(-2.0 + 0.1 * i)
    for i in range(1, 17):
        consider(2.0 + 0.5 * i)

    lower = max(KAPPA_LOWER_BOUND, best_kappa - 0.5)
    upper = min(KAPPA_UPPER_BOUND, best_kappa + 0.5)
    with net_errors():
        polished = float(BrentSearch(profiled_sum_of_squares, lower, upper, relative_tolerance=1e-12).minimize().parameters[0])

    kappa_final = polished
    sse_final = profiled_sum_of_squares(polished)
    for candidate in (seed_kappa, 0.0, best_kappa):
        sse = profiled_sum_of_squares(candidate)
        if sse < sse_final:
            sse_final = sse
            kappa_final = candidate

    at_bound = False
    snap_tolerance = _BOUND_SNAP_FRACTION * (KAPPA_UPPER_BOUND - KAPPA_LOWER_BOUND)
    if kappa_final - KAPPA_LOWER_BOUND <= snap_tolerance:
        kappa_final = KAPPA_LOWER_BOUND
        at_bound = True
    elif KAPPA_UPPER_BOUND - kappa_final <= snap_tolerance:
        kappa_final = KAPPA_UPPER_BOUND
        at_bound = True

    xi_final, alpha_final, final_sse = _profile(p, q, kappa_final, unit_basis, weights)
    rmse = _sqrt(final_sse / m)
    return GevQuantileFitResult(xi_final, alpha_final, kappa_final, rmse, m, at_bound, minimum_aep, maximum_aep)


def _require_open_unit(value: float, parameter: str) -> float:
    """Require a value strictly inside (0, 1) (``GuardOpenUnitInterval``)."""
    value = float(value)
    if math.isnan(value) or value <= 0.0 or value >= 1.0:
        raise argument_error("Value must lie strictly inside (0, 1).", parameter)
    return value


def validate_aep_range(aeps: Any, required_frequent_aep: float = 0.9,
                       required_rare_aep: float = 1e-8) -> AepRangeValidation:
    """Check whether a table's AEP coverage spans the required screening range (``ValidateAepRange``).

    Parameters
    ----------
    aeps : sequence of float
        The AEPs the table covers, at least one, each strictly inside (0, 1).
    required_frequent_aep : float, optional
        The required frequent-end AEP (default 0.9).
    required_rare_aep : float, optional
        The required rare-end AEP (default 1e-8).

    Returns
    -------
    AepRangeValidation
        The verdict with per-end shortfall flags and the warnings naming where GEV
        extrapolation begins.

    Raises
    ------
    TypeError
        If ``aeps`` is None.
    ValueError
        If ``aeps`` is empty, an AEP is outside (0, 1), or a requirement is outside (0, 1) or
        the pair is inverted.

    Examples
    --------
    >>> from stochastics.frequency.fit import validate_aep_range
    >>> validate_aep_range([0.9, 0.5, 0.01, 1e-8]).is_sufficient
    True
    """
    values = require_list(aeps, 1, "aeps")
    frequent = _require_open_unit(required_frequent_aep, "required_frequent_aep")
    rare = _require_open_unit(required_rare_aep, "required_rare_aep")
    if rare >= frequent:
        raise argument_error("The required rare AEP must be smaller than the required frequent AEP.",
                             "required_rare_aep")
    covered_frequent = 0.0
    covered_rare = math.inf
    for i, aep in enumerate(values):
        if math.isnan(aep) or aep <= 0.0 or aep >= 1.0:
            raise argument_error(f"AEP at index {i} must lie strictly inside (0, 1).", "aeps")
        covered_frequent = max(covered_frequent, aep)
        covered_rare = min(covered_rare, aep)
    frequent_short = covered_frequent < frequent
    rare_short = covered_rare > rare
    messages = []
    if frequent_short:
        messages.append("Warning: The supplied curve begins at AEP " + format_g17(covered_frequent)
                        + "; GEV extrapolation begins there toward the required frequent AEP "
                        + format_g17(frequent) + ".")
    if rare_short:
        messages.append("Warning: The supplied curve ends at AEP " + format_g17(covered_rare)
                        + "; GEV extrapolation begins there toward the required rare AEP "
                        + format_g17(rare) + ".")
    return AepRangeValidation(not frequent_short and not rare_short, frequent_short, rare_short, covered_frequent,
                              covered_rare, frequent, rare, tuple(messages))
