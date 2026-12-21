"""Storm-arrival count models: the annual link, the year layouts, the count likelihood and the ceilings.

A synthetic year holds ``N`` events whose marks are, given ``N``, independent draws of the storm mark law. With
``G(s) = E[s^N]`` the count probability generating function (PGF), the annual maximum of a per-event-independent
response has ``P(M <= x) = G(1 - S(x))``, so the annual exceedance probability is ``AEP(x) = 1 - G(1 - S(x))``
for any count law; ``S`` is the per-event survival. Its tail is ``lambda S - E[N(N - 1)] S^2 / 2``: at a fixed mean
``lambda = G'(1)`` the count law moves the frequent end of the curve, not the credible range.

The families:

==========================  ==================================================  ===================================
Family                      ``G(s)``                                            Parameters
==========================  ==================================================  ===================================
``poisson``                 ``exp(-lambda (1 - s))``                            ``lambda`` (the default)
``binomial``                ``(1 - lambda (1 - s) / n)^n``                      ``lambda``, integer trials ``n``
``negative-binomial``       ``(1 + lambda (1 - s) / k)^(-k)``                   ``lambda``, shape ``k`` (Gamma(k, 1/k)
                                                                                frailty)
``empirical``               ``(1/Y) sum_t (1 - a + a s)^(n_t)``, ``a = lambda   ``lambda``, the record's per-year
                            / mean(n)``                                         counts (RainyDay parity, a zero
                                                                                year counted as zero)
``water-year-coupled``      ``(1/n_W) sum_W prod_c (1 + lambda S_c (1 - s) /    ``lambda``, the depth classes, their
                            (k_c + mean_c))^(-(k_c + n_Wc))``                   shapes and the record's per-water-
                                                                                year class counts
==========================  ==================================================  ===================================

An infinite binomial ``n`` or negative-binomial ``k`` is the Poisson boundary and dispatches to the Poisson code
path bit for bit (``is_poisson``). Thinning by an independent keep probability ``r`` keeps every family (and the
negative-binomial ``k``): ``thinned(r)``.

The water-year-coupled model ties a synthetic year's class activities to the record water year ``W`` the year
draws for its initial conditions: given ``W``, the activity of depth class ``c`` is ``Gamma(k_c + n_Wc, rate k_c +
mean_c)`` (``n_Wc`` the record count of class ``c`` in ``W``, ``mean_c`` its mean over the water years), so
``E_W[eps] = 1`` exactly and the marginal class rate is ``lambda S_c``; under the moment shape
``k_c = mean^2 / (var - mean)`` the synthetic class counts reproduce the record's class mean and variance. Its
rainfall link at the reference scale is the closed form ``1 - (1/n_W) sum_W prod_c (1 + lambda S_c(x) / (k_c +
mean_c))^(-(k_c + n_Wc))`` with ``S_c(x)`` the per-event mass of class ``c`` above ``x``; below the lowest boundary
sits an uncoupled Poisson class. The activities are Gamma draws (``activity="gamma"``, moment-exact, the default)
or their posterior means (``activity="posterior-mean"``, whose variance falls short by ``E[Var(eps | n)]``).

The count law enters the annual link only. The ERL stays one scalar; nothing here is indexed by a return period,
a depth or a quantile beyond the link itself.

``fit_arrival_model`` fits ``lambda`` jointly with the count parameters from per-water-year class counts at a
reference scale (``year_class_counts``). Rate intervals depend on the family. In particular, binomial
rate limits hold the fitted trial count fixed. The negative binomial test of the Poisson boundary uses
the null ``chi2_0 / 2 + chi2_1 / 2``. ``bootstrap_arrival_fits`` refits per year-block replicate
(the full uncertainty; a frozen model is the conditional one, which its provenance declares); ``iid_mark_test`` is
the test of the shared-frailty (iid-mark) hypothesis across disjoint classes. ``require_same_count_law`` refuses
count-law importance sampling, ``require_poisson`` the Poisson-GPD to GEV conversion under another family.

References: Langbein, W.B. (1949), Annual floods and the partial-duration flood series, Transactions, American
Geophysical Union 30(6), 879-881, doi:10.1029/TR030i006p00879 (the Poisson relation ``AEP = 1 - exp(-lambda S)``
between the annual exceedance probability and the rate of exceedances, the ``poisson`` family's ``G`` at
``s = 1 - S``).
"""

from __future__ import annotations

import hashlib
import math
import warnings
from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from typing import Any

import numpy as np
from scipy.special import xlog1py, xlogy  # no Numerics counterpart: x log(y) and x log1p(y), 0 at x = 0
from pynumerics.distributions import ChiSquared, poisson_inverse_cdf, standard_z
from pynumerics.integration import IntegrationStatus, integrate_adaptive_gauss_kronrod
from pynumerics.mathematics import log_sum_exp
from pynumerics.multivariate import Multinomial
from pynumerics.optimization import BrentSearch
from pynumerics.roots import brent_solve
from pynumerics.special import inverse_lower_incomplete_gamma, log_beta, log_gamma

from stochastics._dotnet import format_double
from stochastics.random import generator


__all__ = [
    "ACTIVITY_MODES",
    "ACTIVITY_STREAM",
    "ARRIVAL_FAMILIES",
    "SLOTS_STREAM",
    "ARRIVAL_BOOTSTRAP_STREAM",
    "IID_MARK_TEST_STREAM",
    "ArrivalBootstrap",
    "ArrivalFit",
    "ArrivalModel",
    "BinomialArrivals",
    "EmpiricalYearArrivals",
    "NegativeBinomialArrivals",
    "PoissonArrivals",
    "WaterYearCoupledArrivals",
    "arrival_model_from_provenance",
    "bootstrap_arrival_fits",
    "coupled_year_maxima",
    "fit_arrival_model",
    "iid_mark_test",
    "record_count_law",
    "record_year_counts",
    "require_poisson",
    "require_same_count_law",
    "water_years_of",
    "year_class_counts",
]

ARRIVAL_FAMILIES: tuple[str, ...] = ("poisson", "binomial", "negative-binomial", "empirical", "water-year-coupled")
"""The arrival-model families; ``poisson`` is the default and the bitwise past behaviour."""

ACTIVITY_MODES: tuple[str, ...] = ("gamma", "posterior-mean")
"""The coupled model's activity modes: Gamma draws (moment-exact, the default) or posterior means."""

ACTIVITY_STREAM = "ArrivalYears.Activity"
"""The stream of the uniforms behind the Gamma year activities (and the empirical record-year picks)."""

SLOTS_STREAM = "ArrivalYears.Slots"
"""The stream of the uniforms behind the binomial and empirical slot layouts."""

_CDF_TOLERANCE = 1e-15


def _sha256_int64(values: Any) -> str:
    """Return the SHA-256 of a little-endian int64 C-order array."""
    return hashlib.sha256(np.ascontiguousarray(np.asarray(values, dtype="<i8")).tobytes()).hexdigest()


def _positive_rate(rate: float, name: str = "rate") -> float:
    """Return a positive finite rate, or raise."""
    value = float(rate)
    if not math.isfinite(value) or value <= 0.0:
        raise ValueError(f"{name} must be a positive finite value; got {rate!r}.")
    return value


def _probabilities(values: Any, name: str) -> tuple[np.ndarray, bool]:
    """Return a float64 array of probabilities in [0, 1] and whether the input was a scalar, or raise."""
    array = np.asarray(values, dtype=np.float64)
    if not bool(np.all(np.isfinite(array) & (array >= 0.0) & (array <= 1.0))):
        raise ValueError(f"{name} must lie in [0, 1].")
    return array, array.ndim == 0


def _out(array: np.ndarray, scalar: bool) -> Any:
    """Return a float for a scalar input and the array otherwise."""
    return float(array) if scalar else array


def _rising_log(shape: float, counts: np.ndarray) -> np.ndarray:
    """Return ``log Gamma(k + n) - log Gamma(k)`` as the exact sum ``sum_{j < n} log(k + j)`` per count."""
    top = int(counts.max()) if counts.size else 0
    cumulative = np.concatenate(([0.0], np.cumsum(np.log(shape + np.arange(top, dtype=np.float64)))))
    return cumulative[counts]


_QUADRATURE_INTERVALS = 400
"""The most subintervals a quadrature holds: QAGS spends 21 evaluations on each interval it reads."""


def _bounded_minimum(objective: Any, lower: float, upper: float, tolerance: float) -> tuple[float, float]:
    """Return the minimizer and minimum of a scalar objective on an interval (Numerics ``BrentSearch``).

    The step tolerance is ``sqrt(2.2e-16) |x| + tolerance / 3`` and the search stops after 500 evaluations, the
    settings under which ``BrentSearch`` equals SciPy's bounded scalar minimizer bit for bit.
    """
    result = BrentSearch(objective, lower, upper, relative_tolerance=math.sqrt(2.2e-16), absolute_tolerance=tolerance,
                         max_function_evaluations=500, compute_hessian=False, record_traces=False).minimize()
    return float(result.parameters[0]), float(result.value)


def _quadrature(integrand: Any, relative_tolerance: float) -> float:
    """Return the integral of a function over [0, 1] by Numerics' Gauss-Kronrod rule with QUADPACK QAGS bisection.

    The rule holds at most ``_QUADRATURE_INTERVALS`` subintervals, the limit of the SciPy call it replaces. An
    integration that ends without reaching the tolerance returns its best estimate with a ``RuntimeWarning``.
    """
    result = integrate_adaptive_gauss_kronrod(integrand, 0.0, 1.0, method="qags", absolute_tolerance=0.0,
                                              relative_tolerance=relative_tolerance,
                                              max_function_evaluations=21 * (2 * _QUADRATURE_INTERVALS - 1))
    if result.status is not IntegrationStatus.SUCCESS:
        warnings.warn(f"The quadrature ended with status {result.status.name} before reaching the relative tolerance "
                      f"{relative_tolerance:g}; its best estimate is returned.", RuntimeWarning, stacklevel=3)
    return float(result.value)


def _negative_binomial_log_pmf(counts: np.ndarray, mean: float, shape: float) -> np.ndarray:
    """Return the NB(mean, shape) log masses of integer counts (Poisson at an infinite shape)."""
    n = np.asarray(counts, dtype=np.int64)
    if mean <= 0.0:
        return np.where(n == 0, 0.0, -np.inf)
    if math.isinf(shape):
        return n * math.log(mean) - mean - log_gamma(n + 1.0)
    return (_rising_log(shape, n) - log_gamma(n + 1.0) - shape * math.log1p(mean / shape)
            + n * (math.log(mean) - math.log(shape + mean)))


def _binomial_log_pmf(counts: np.ndarray, trials: int, probability: float) -> np.ndarray:
    """Return the Binomial(trials, probability) log masses of integer counts."""
    raw = np.asarray(counts, dtype=np.float64)
    n = np.clip(raw, 0., trials)
    if trials >= 10_000:
        # (N+1) B(k+1,N-k+1) = 1 / choose(N,k). Avoid subtracting nearly equal large log-gammas.
        log_choose = -math.log1p(trials) - log_beta(n + 1., trials - n + 1.)
    else:
        log_choose = log_gamma(trials + 1.) - log_gamma(n + 1.) - log_gamma(trials - n + 1.)
    with np.errstate(divide="ignore", invalid="ignore"):
        out = log_choose + xlogy(n, probability) + xlog1py(trials - n, -probability)
    return np.where((raw < 0) | (raw > trials), -np.inf, out)


def _log_mean_exp(logs: np.ndarray, count: int) -> np.ndarray:
    """Return ``log mean exp`` over the last axis (``count`` values): RMC.Numerics ``Tools.LogSumExp`` by rows."""
    values = np.asarray(logs, dtype=np.float64)
    if values.shape[-1] == 0:
        return np.full(values.shape[:-1], -np.inf)
    rows = log_sum_exp(values.reshape(-1, values.shape[-1]), axis=-1)
    result = rows.reshape(values.shape[:-1]) - math.log(count)
    # Near one, subtracting log(count) loses the entire exceedance probability.
    small = np.all(np.abs(values) < 0.5, axis=-1)
    if np.any(small):
        result = np.array(result, copy=True)
        result[small] = np.log1p(np.expm1(values[small]).mean(axis=-1))
    return result


def _poisson_counts(means: np.ndarray, u: np.ndarray) -> np.ndarray:
    """Return ``min{k : P(N <= k) >= u}`` per element as int64, 0 at a zero mean (RMC.Numerics ``Poisson.InverseCDF``)."""
    means = np.asarray(means, dtype=np.float64)
    if not np.all(np.isfinite(means) & (means >= 0.0)):
        raise ValueError("Every Poisson mean must be finite and non-negative.")
    out = np.zeros(means.shape, dtype=np.int64)
    positive = means > 0.0
    if positive.any():
        out[positive] = np.asarray(poisson_inverse_cdf(means[positive], np.asarray(u, dtype=np.float64)[positive]),
                                   dtype=np.float64).astype(np.int64)
    return out


def _ppf_from_table(table: np.ndarray, u: Any) -> Any:
    """Return ``min{k : F(k) >= u}`` per uniform from a cumulative table that ends at 1 (``CategoricalIndices``)."""
    values = np.asarray(u, dtype=np.float64)
    out = Multinomial.categorical_indices(table, values, inclusive=True)
    return int(out) if values.ndim == 0 else np.asarray(out, dtype=np.int64)


def _cdf_table(log_pmf: Any, mean: float, sd: float) -> np.ndarray:
    """Return the monotone cumulative table of a count law, extended until it reaches 1 in double precision."""
    capacity = int(math.ceil(mean + 40.0 * sd + 64.0))
    while True:
        masses = np.exp(log_pmf(np.arange(capacity, dtype=np.int64)))
        table = np.maximum.accumulate(np.minimum(np.cumsum(masses), 1.0))
        if table[-1] >= 1.0 - _CDF_TOLERANCE or capacity > 10_000_000:
            table[-1] = 1.0
            return table
        capacity *= 2


def _increasing_root(function: Any, target: float, upper: float | None) -> float:
    """Return the root ``m > 0`` of an increasing ``function(m) = target``; inf when it is not reached."""
    if upper is not None:
        if function(upper) < target:
            return math.inf
        high = upper
    else:
        high = 1.0
        while function(high) < target:
            high *= 2.0
            if high > 1e15:
                return math.inf
    low = high
    while low > 1e-300 and function(low) > target:
        low /= 2.0
    if function(low) >= target:
        return low
    return brent_solve(lambda m: function(m) - target, low, high, tolerance=1e-300, max_iterations=500)


class _CountModel:
    """The shared members of the iid-mark count models (the PGF forms and the numeric fallbacks)."""

    family: str = ""
    rate: float

    # -- hooks ---------------------------------------------------------------------------------------------
    def _log_g(self, t: np.ndarray) -> np.ndarray:
        """Return ``log G(1 - t)``."""
        raise NotImplementedError

    def _g_prime(self, t: np.ndarray) -> np.ndarray:
        """Return ``G'(1 - t)``."""
        raise NotImplementedError

    def _variance(self) -> float:
        """Return the count variance."""
        raise NotImplementedError

    def _log_pmf(self, counts: np.ndarray) -> np.ndarray:
        """Return the count log masses."""
        raise NotImplementedError

    def _xml_attributes(self) -> str:
        """Return the family's XML attributes after ``Family``."""
        raise NotImplementedError

    # -- the shared members --------------------------------------------------------------------------------
    @property
    def mean(self) -> float:
        """The mean count ``lambda = G'(1)``, events per year."""
        return float(self.rate)

    @property
    def is_poisson(self) -> bool:
        """Whether the model is the Poisson law (and takes the bitwise Poisson code path)."""
        return False

    @property
    def variance(self) -> float:
        """The count variance."""
        return float(self._variance())

    @property
    def second_factorial_moment(self) -> float:
        """``E[N (N - 1)] = G''(1)``, the coefficient of the second-order tail term."""
        return float(self._variance() + self.mean * self.mean - self.mean)

    def pgf(self, s: Any) -> Any:
        """Return the probability generating function ``G(s) = E[s^N]``.

        Parameters
        ----------
        s : float or array_like
            Arguments in [0, 1].

        Returns
        -------
        float or numpy.ndarray
            ``G(s)``.
        """
        values, scalar = _probabilities(s, "s")
        return _out(np.exp(self._log_g(1.0 - values)), scalar)

    def annual_aep(self, per_event: Any) -> Any:
        """Return the annual exceedance probability ``1 - G(1 - s)`` of per-event exceedance probabilities.

        Parameters
        ----------
        per_event : float or array_like
            Per-event exceedance probabilities in [0, 1].

        Returns
        -------
        float or numpy.ndarray
            The annual exceedance probabilities.
        """
        values, scalar = _probabilities(per_event, "per_event")
        return _out(-np.expm1(self._log_g(values)), scalar)

    def per_event_exceedance(self, aep: Any) -> Any:
        """Invert the annual link: the per-event exceedance ``s`` with ``1 - G(1 - s) = aep``.

        Parameters
        ----------
        aep : float or array_like
            Annual exceedance probabilities in [0, 1).

        Returns
        -------
        float or numpy.ndarray
            The per-event probabilities (infinite above ``max_annual_aep``, where no per-event probability reaches).
        """
        values = np.asarray(aep, dtype=np.float64)
        if not bool(np.all(np.isfinite(values) & (values >= 0.0) & (values < 1.0))):
            raise ValueError("The annual exceedance probability must lie in [0, 1).")
        top = self.max_annual_aep
        out = np.empty(values.shape, dtype=np.float64).ravel()
        for i, a in enumerate(values.ravel().tolist()):
            if a == 0.0:
                out[i] = 0.0
            elif a > top:
                out[i] = math.inf
            elif a == top:
                out[i] = 1.0
            else:
                out[i] = brent_solve(lambda p: float(self.annual_aep(p)) - a, 0.0, 1.0, tolerance=1e-300,
                                     max_iterations=500)
        return _out(out.reshape(values.shape), values.ndim == 0)

    def aep_standard_error(self, per_event: Any, standard_error: Any) -> Any:
        """Return the delta-method standard error ``G'(1 - s) SE_s`` of the annual AEP.

        Parameters
        ----------
        per_event : float or array_like
            Per-event exceedance probabilities in [0, 1].
        standard_error : float or array_like
            Their standard errors (non-negative; NaN passes through).

        Returns
        -------
        float or numpy.ndarray
            The annual standard errors.
        """
        values, scalar = _probabilities(per_event, "per_event")
        se = np.asarray(standard_error, dtype=np.float64)
        return _out(self._g_prime(values) * se, scalar and se.ndim == 0)

    @property
    def max_annual_aep(self) -> float:
        """The largest annual AEP the link reaches, ``1 - G(0) = P(N >= 1)``."""
        return float(self.annual_aep(1.0))

    @property
    def min_anchorable_return_period(self) -> float:
        """The floor ``1 / (1 - G(0))`` below which an anchor return period is infeasible."""
        top = self.max_annual_aep
        return 1.0 / top if top > 0.0 else math.inf

    def anchor_mean(self, return_period: float, severity: float) -> float:
        """Back-solve the mean count at which the annual AEP of a per-event ``severity`` is ``1 / T`` (the anchor back-solve).

        Parameters
        ----------
        return_period : float
            The anchor return period ``T`` in years, above 1.
        severity : float
            The per-event exceedance probability of the anchor depth, in (0, 1].

        Returns
        -------
        float
            The mean ``m`` with ``with_mean(m).annual_aep(severity) = 1 / T``; inf when no mean reaches it.
        """
        t, s = _anchor_arguments(return_period, severity)
        return _increasing_root(lambda m: float(self.with_mean(m).annual_aep(s)), 1.0 / t, self._mean_bound())

    def _mean_bound(self) -> float | None:
        """Return the largest admissible mean (None when unbounded)."""
        return None

    def count_pmf(self, counts: Any) -> Any:
        """Return the count probability masses.

        Parameters
        ----------
        counts : int or array_like
            Non-negative integer counts.

        Returns
        -------
        float or numpy.ndarray
            The masses.
        """
        values = _discrete_counts(counts, "counts")
        return _out(np.exp(self._log_pmf(values)), values.ndim == 0)

    def count_log_likelihood(self, counts: Any) -> float:
        """Return the log likelihood of per-year counts under the model.

        Parameters
        ----------
        counts : array_like
            Non-negative integer per-year counts.

        Returns
        -------
        float
            The summed log masses.
        """
        return float(np.sum(self._log_pmf(_discrete_counts(counts, "counts"))))

    def count_ppf(self, u: Any) -> Any:
        """Return the count quantiles ``min{n : F(n) >= u}`` of uniforms (one inversion per year).

        Parameters
        ----------
        u : float or array_like
            Uniforms in [0, 1).

        Returns
        -------
        int or numpy.ndarray
            The int64 counts.
        """
        table = _cdf_table(self._log_pmf, self.mean, math.sqrt(max(self._variance(), 1e-300)))
        return _ppf_from_table(table, u)

    def expected_survival_at_max(self, years: float) -> float:
        """Return ``E[1/(n + 1)] = int_0^1 G(t)^Y dt``, the catalog-count-marginalized survival at the maximum.

        Parameters
        ----------
        years : float
            The record length ``Y`` in years (iid years), positive.

        Returns
        -------
        float
            The marginalized expectation.
        """
        y = _positive_rate(years, "years")
        return _quadrature(lambda t: math.exp(y * float(self._log_g(np.array(1.0 - t)))), 1e-13)

    def beta_ceiling_quantile(self, storm_count: int, probability: float) -> float:
        """Return the exact annual Beta(1, n) ceiling quantile ``1 - G(1 - B_q)``, ``B_q = 1 - (1 - q)^(1/n)``.

        Parameters
        ----------
        storm_count : int
            The catalog storm count ``n``, at least 1.
        probability : float
            The quantile level ``q`` in [0, 1].

        Returns
        -------
        float
            The annual AEP of the ceiling quantile (the monotone image of the linearized ``lambda B_q``).
        """
        n = _storm_count(storm_count)
        q = float(probability)
        if not math.isfinite(q) or q < 0.0 or q > 1.0:
            raise ValueError("The probability must lie in [0, 1].")
        return float(self.annual_aep(-math.expm1(math.log1p(-q) / n) if q < 1.0 else 1.0))

    def beta_ceiling_mean(self, storm_count: int) -> float:
        """Return the exact annual Beta(1, n) ceiling mean ``E_B[1 - G(1 - B)]`` (a one-dimensional integral).

        Parameters
        ----------
        storm_count : int
            The catalog storm count ``n``, at least 1.

        Returns
        -------
        float
            The mean annual AEP of the ceiling.
        """
        n = _storm_count(storm_count)
        return _quadrature(lambda q: float(self.annual_aep(-math.expm1(math.log1p(-q) / n))), 1e-12)

    def xml_text(self) -> str:
        """Return the model's ``ArrivalModel`` XML element text (empty for Poisson), hashed into the calibration context.

        Returns
        -------
        str
            The element text; the mean is not part of it (the calibration solves it).
        """
        return f'<ArrivalModel Family="{self.family}" {self._xml_attributes()} />'

    def fingerprint(self) -> str:
        """Return the SHA-256 of ``xml_text`` (empty for Poisson).

        Returns
        -------
        str
            The 64-character lower-case hexadecimal fingerprint, or an empty string for Poisson.
        """
        text = self.xml_text()
        return hashlib.sha256(text.encode("utf-8")).hexdigest() if text else ""

    def same_law(self, other: Any) -> bool:
        """Return whether another model is the same count law (family, parameters and mean).

        Parameters
        ----------
        other : object
            Another arrival model.

        Returns
        -------
        bool
            True for the same law.
        """
        if not isinstance(other, _CountModel):
            return False
        if self.is_poisson and other.is_poisson:
            return self.mean == other.mean
        return self.xml_text() == other.xml_text() and self.mean == other.mean


def _anchor_arguments(return_period: float, severity: float) -> tuple[float, float]:
    """Return a validated anchor ``(T, severity)``."""
    t = float(return_period)
    s = float(severity)
    if not math.isfinite(t) or t <= 1.0:
        raise ValueError(f"return_period must be a finite value above 1; got {return_period!r}.")
    if not math.isfinite(s) or s <= 0.0 or s > 1.0:
        raise ValueError(f"severity must lie in (0, 1]; got {severity!r}.")
    return t, s


def _storm_count(storm_count: int) -> int:
    """Return a storm count of at least 1, or raise."""
    n = int(storm_count)
    if n < 1:
        raise ValueError("The storm count must be at least 1.")
    return n


@dataclass(frozen=True, eq=False)
class PoissonArrivals(_CountModel):
    """Poisson arrivals: ``G(s) = exp(-lambda (1 - s))``, the default and the bitwise past behaviour.

    Every member reproduces the Poisson functions of ``stochastics.transposition.rate`` bit for bit, and the model
    writes no provenance, no XML and no fingerprint.

    Parameters
    ----------
    rate : float
        The mean ``lambda``, events per year, positive.

    Examples
    --------
    >>> PoissonArrivals(2.0).annual_aep(0.5)
    0.6321205588285577
    """

    rate: float
    family: str = field(default="poisson", init=False)

    def __post_init__(self) -> None:
        """Validate the rate."""
        object.__setattr__(self, "rate", _positive_rate(self.rate))

    @property
    def is_poisson(self) -> bool:
        """Always True."""
        return True

    def _log_g(self, t: np.ndarray) -> np.ndarray:
        """Return ``-lambda t``."""
        return -self.rate * t

    def _g_prime(self, t: np.ndarray) -> np.ndarray:
        """Return ``lambda exp(-lambda t)``."""
        return self.rate * np.exp(-self.rate * t)

    def _variance(self) -> float:
        """Return ``lambda``."""
        return self.rate

    def _log_pmf(self, counts: np.ndarray) -> np.ndarray:
        """Return the Poisson log masses."""
        return _negative_binomial_log_pmf(counts, self.rate, math.inf)

    def annual_aep(self, per_event: Any) -> Any:
        """Return ``1 - exp(-lambda s)``, bit for bit ``rate.annual_exceedance_probabilities``.

        Parameters
        ----------
        per_event : float or array_like
            Per-event exceedance probabilities in [0, 1].

        Returns
        -------
        float or numpy.ndarray
            The annual exceedance probabilities.
        """
        from stochastics.transposition.rate import annual_exceedance_probabilities, annual_exceedance_probability

        values = np.asarray(per_event, dtype=np.float64)
        if values.ndim == 0:
            return annual_exceedance_probability(self.rate, float(values))
        return annual_exceedance_probabilities(self.rate, values)

    def per_event_exceedance(self, aep: Any) -> Any:
        """Return ``-log1p(-aep) / lambda``, bit for bit ``rate.per_storm_exceedance_probability``.

        Parameters
        ----------
        aep : float or array_like
            Annual exceedance probabilities in [0, 1).

        Returns
        -------
        float or numpy.ndarray
            The per-event probabilities (the algebraic inverse, above 1 past ``max_annual_aep``).
        """
        from stochastics.transposition.rate import per_storm_exceedance_probability

        values = np.asarray(aep, dtype=np.float64)
        if values.ndim == 0:
            return per_storm_exceedance_probability(self.rate, float(values))
        return np.array([per_storm_exceedance_probability(self.rate, float(a)) for a in values.ravel()],
                        dtype=np.float64).reshape(values.shape)

    def aep_standard_error(self, per_event: Any, standard_error: Any) -> Any:
        """Return ``lambda exp(-lambda s) SE_s``, bit for bit ``rate.annual_aep_standard_error`` (NaN passes).

        Parameters
        ----------
        per_event : float or array_like
            Per-event exceedance probabilities in [0, 1].
        standard_error : float or array_like
            Their standard errors.

        Returns
        -------
        float or numpy.ndarray
            The annual standard errors.
        """
        from stochastics.transposition.rate import annual_aep_standard_error

        p = np.asarray(per_event, dtype=np.float64)
        se = np.broadcast_to(np.asarray(standard_error, dtype=np.float64), p.shape)
        out = np.array([math.nan if math.isnan(e) else annual_aep_standard_error(self.rate, float(v), float(e))
                        for v, e in zip(p.ravel(), se.ravel())], dtype=np.float64).reshape(p.shape)
        return float(out) if p.ndim == 0 else out

    @property
    def max_annual_aep(self) -> float:
        """``1 - exp(-lambda)``, bit for bit ``rate.max_estimable_annual_aep``."""
        from stochastics.transposition.rate import max_estimable_annual_aep

        return max_estimable_annual_aep(self.rate)

    def anchor_mean(self, return_period: float, severity: float) -> float:
        """Return the Poisson back-solve ``-log1p(-1/T) / severity``.

        Parameters
        ----------
        return_period : float
            The anchor return period ``T``, above 1.
        severity : float
            The per-event exceedance probability, in (0, 1].

        Returns
        -------
        float
            The mean count.
        """
        t, s = _anchor_arguments(return_period, severity)
        return -math.log1p(-1.0 / t) / s

    def count_ppf(self, u: Any) -> Any:
        """Return Poisson counts by the Numerics inverse CDF (``pynumerics.distributions.Poisson``).

        Parameters
        ----------
        u : float or array_like
            Uniforms in [0, 1).

        Returns
        -------
        int or numpy.ndarray
            The int64 counts.
        """
        from pynumerics.distributions import Poisson

        values = np.asarray(u, dtype=np.float64)
        drawn = np.asarray(Poisson(self.rate).inverse_cdf(values), dtype=np.float64).astype(np.int64)
        return int(drawn) if values.ndim == 0 else drawn

    def expected_survival_at_max(self, years: float) -> float:
        """Return ``(1 - exp(-lambda Y)) / (lambda Y)``.

        Parameters
        ----------
        years : float
            The record length ``Y``.

        Returns
        -------
        float
            The marginalized expectation.
        """
        m = self.rate * _positive_rate(years, "years")
        return -math.expm1(-m) / m

    def thinned(self, keep: float) -> PoissonArrivals:
        """Return the thinned law ``Poisson(r lambda)``.

        Parameters
        ----------
        keep : float
            The independent keep probability ``r`` in (0, 1].

        Returns
        -------
        PoissonArrivals
            The thinned model.
        """
        return PoissonArrivals(self.rate * _keep(keep))

    def with_mean(self, rate: float) -> PoissonArrivals:
        """Return the model at another mean.

        Parameters
        ----------
        rate : float
            The new mean, positive.

        Returns
        -------
        PoissonArrivals
            The model.
        """
        return PoissonArrivals(rate)

    def xml_text(self) -> str:
        """Return the empty text: Poisson adds nothing to any fingerprint.

        Returns
        -------
        str
            ``""``.
        """
        return ""

    def provenance(self) -> dict[str, Any]:
        """Return the empty provenance: Poisson records nothing new.

        Returns
        -------
        dict
            ``{}``.
        """
        return {}


def _keep(keep: float) -> float:
    """Return a keep probability in (0, 1], or raise."""
    r = float(keep)
    if not math.isfinite(r) or r <= 0.0 or r > 1.0:
        raise ValueError(f"The keep probability must lie in (0, 1]; got {keep!r}.")
    return r


@dataclass(frozen=True, eq=False)
class NegativeBinomialArrivals(_CountModel):
    """Negative-binomial arrivals: a Poisson count with a Gamma(k, 1/k) year frailty, ``G = (1 + lambda(1-s)/k)^-k``.

    The variance is ``lambda + lambda^2 / k``; thinning keeps ``k``. An infinite shape is the Poisson boundary and
    takes the Poisson code path bit for bit.

    Parameters
    ----------
    rate : float
        The mean ``lambda``, positive.
    shape : float
        The frailty shape ``k``, positive (``math.inf`` is Poisson).

    Examples
    --------
    >>> round(NegativeBinomialArrivals(3.0, 2.0).annual_aep(1.0), 6)
    0.84
    """

    rate: float
    shape: float
    family: str = field(default="negative-binomial", init=False)

    def __post_init__(self) -> None:
        """Validate the parameters."""
        object.__setattr__(self, "rate", _positive_rate(self.rate))
        k = float(self.shape)
        if math.isnan(k) or k <= 0.0:
            raise ValueError(f"shape must be positive (math.inf for Poisson); got {self.shape!r}.")
        object.__setattr__(self, "shape", k)

    @property
    def _poisson(self) -> PoissonArrivals:
        """The Poisson model at the same mean."""
        return PoissonArrivals(self.rate)

    @property
    def is_poisson(self) -> bool:
        """True at an infinite shape."""
        return math.isinf(self.shape)

    def _log_g(self, t: np.ndarray) -> np.ndarray:
        """Return ``-k log1p(lambda t / k)``."""
        if self.is_poisson:
            return -self.rate * t
        return -self.shape * np.log1p(self.rate * t / self.shape)

    def _g_prime(self, t: np.ndarray) -> np.ndarray:
        """Return ``lambda (1 + lambda t / k)^(-k - 1)``."""
        if self.is_poisson:
            return self.rate * np.exp(-self.rate * t)
        return self.rate * np.exp((-self.shape - 1.0) * np.log1p(self.rate * t / self.shape))

    def _variance(self) -> float:
        """Return ``lambda + lambda^2 / k``."""
        return self.rate + (0.0 if self.is_poisson else self.rate * self.rate / self.shape)

    def _log_pmf(self, counts: np.ndarray) -> np.ndarray:
        """Return the negative-binomial log masses."""
        return _negative_binomial_log_pmf(counts, self.rate, self.shape)

    def _xml_attributes(self) -> str:
        """Return the shape attribute."""
        return f'Shape="{format_double(self.shape)}"'

    def annual_aep(self, per_event: Any) -> Any:
        """Return ``1 - (1 + lambda s / k)^(-k)`` (Poisson bit for bit at an infinite shape).

        Parameters
        ----------
        per_event : float or array_like
            Per-event exceedance probabilities in [0, 1].

        Returns
        -------
        float or numpy.ndarray
            The annual exceedance probabilities.
        """
        if self.is_poisson:
            return self._poisson.annual_aep(per_event)
        return super().annual_aep(per_event)

    def per_event_exceedance(self, aep: Any) -> Any:
        """Return the closed-form inverse ``(k / lambda) expm1(-log1p(-aep) / k)``.

        Parameters
        ----------
        aep : float or array_like
            Annual exceedance probabilities in [0, 1).

        Returns
        -------
        float or numpy.ndarray
            The per-event probabilities (the algebraic inverse).
        """
        if self.is_poisson:
            return self._poisson.per_event_exceedance(aep)
        values = np.asarray(aep, dtype=np.float64)
        if not bool(np.all(np.isfinite(values) & (values >= 0.0) & (values < 1.0))):
            raise ValueError("The annual exceedance probability must lie in [0, 1).")
        return _out(self.shape / self.rate * np.expm1(-np.log1p(-values) / self.shape), values.ndim == 0)

    def aep_standard_error(self, per_event: Any, standard_error: Any) -> Any:
        """Return ``lambda (1 + lambda s / k)^(-k-1) SE_s`` (Poisson bit for bit at an infinite shape).

        Parameters
        ----------
        per_event : float or array_like
            Per-event exceedance probabilities in [0, 1].
        standard_error : float or array_like
            Their standard errors.

        Returns
        -------
        float or numpy.ndarray
            The annual standard errors.
        """
        if self.is_poisson:
            return self._poisson.aep_standard_error(per_event, standard_error)
        return super().aep_standard_error(per_event, standard_error)

    @property
    def max_annual_aep(self) -> float:
        """``1 - (1 + lambda / k)^(-k)``."""
        return self._poisson.max_annual_aep if self.is_poisson else float(self.annual_aep(1.0))

    def anchor_mean(self, return_period: float, severity: float) -> float:
        """Return the closed-form back-solve ``k expm1(-log1p(-1/T) / k) / severity``.

        Parameters
        ----------
        return_period : float
            The anchor return period ``T``, above 1.
        severity : float
            The per-event exceedance probability, in (0, 1].

        Returns
        -------
        float
            The mean count.
        """
        if self.is_poisson:
            return self._poisson.anchor_mean(return_period, severity)
        t, s = _anchor_arguments(return_period, severity)
        return self.shape * math.expm1(-math.log1p(-1.0 / t) / self.shape) / s

    def count_ppf(self, u: Any) -> Any:
        """Return negative-binomial counts by single-uniform inversion (Poisson's inverse CDF at an infinite shape).

        Parameters
        ----------
        u : float or array_like
            Uniforms in [0, 1).

        Returns
        -------
        int or numpy.ndarray
            The int64 counts.
        """
        if self.is_poisson:
            return self._poisson.count_ppf(u)
        return super().count_ppf(u)

    def expected_survival_at_max(self, years: float) -> float:
        """Return the closed form ``(k / lambda)(1 - (1 + lambda/k)^(1 - kY)) / (kY - 1)`` (``(k/lambda) log1p`` at kY = 1).

        Parameters
        ----------
        years : float
            The record length ``Y``.

        Returns
        -------
        float
            ``E[1 / (n + 1)]`` for the catalog count over ``Y`` iid years.
        """
        if self.is_poisson:
            return self._poisson.expected_survival_at_max(years)
        y = _positive_rate(years, "years")
        k, lam = self.shape, self.rate
        e = k * y - 1.0
        if e == 0.0:
            return k / lam * math.log1p(lam / k)
        return k / lam * -math.expm1(-e * math.log1p(lam / k)) / e

    def thinned(self, keep: float) -> NegativeBinomialArrivals:
        """Return ``NB(r lambda, k)``: thinning keeps the shape.

        Parameters
        ----------
        keep : float
            The keep probability ``r`` in (0, 1].

        Returns
        -------
        NegativeBinomialArrivals
            The thinned model.
        """
        return NegativeBinomialArrivals(self.rate * _keep(keep), self.shape)

    def with_mean(self, rate: float) -> NegativeBinomialArrivals:
        """Return the model at another mean (the same shape).

        Parameters
        ----------
        rate : float
            The new mean.

        Returns
        -------
        NegativeBinomialArrivals
            The model.
        """
        return NegativeBinomialArrivals(rate, self.shape)

    def xml_text(self) -> str:
        """Return the ``ArrivalModel`` element (empty at the Poisson boundary).

        Returns
        -------
        str
            The element text.
        """
        return "" if self.is_poisson else super().xml_text()

    def provenance(self) -> dict[str, Any]:
        """Return the family and shape (empty at the Poisson boundary).

        Returns
        -------
        dict
            The provenance record.
        """
        if self.is_poisson:
            return {}
        return {"family": self.family, "parameters": {"shape": format_double(self.shape)}, "uncertainty": "conditional",
                "fingerprint": self.fingerprint()}


@dataclass(frozen=True, eq=False)
class BinomialArrivals(_CountModel):
    """Binomial arrivals ``Binomial(n, lambda/n)``: ``G(s) = (1 - lambda (1 - s) / n)^n`` (underdispersed counts).

    Thinning keeps ``n``; an infinite ``n`` is the Poisson boundary and takes the Poisson code path bit for bit.

    Parameters
    ----------
    rate : float
        The mean ``lambda``, positive and at most ``trials``.
    trials : float
        The integer trial count ``n`` (``math.inf`` is Poisson).

    Examples
    --------
    >>> BinomialArrivals(3.0, 6).max_annual_aep
    0.984375
    """

    rate: float
    trials: float
    family: str = field(default="binomial", init=False)

    def __post_init__(self) -> None:
        """Validate the parameters."""
        object.__setattr__(self, "rate", _positive_rate(self.rate))
        n = float(self.trials)
        if math.isnan(n) or n < 1.0 or (math.isfinite(n) and n != math.floor(n)):
            raise ValueError(f"trials must be a positive integer (math.inf for Poisson); got {self.trials!r}.")
        if self.rate > n:
            raise ValueError(f"The binomial mean {self.rate!r} exceeds the trial count {n!r}.")
        object.__setattr__(self, "trials", n)

    @property
    def _poisson(self) -> PoissonArrivals:
        """The Poisson model at the same mean."""
        return PoissonArrivals(self.rate)

    @property
    def is_poisson(self) -> bool:
        """True at infinitely many trials."""
        return math.isinf(self.trials)

    def _log_g(self, t: np.ndarray) -> np.ndarray:
        """Return ``n log1p(-lambda t / n)``."""
        if self.is_poisson:
            return -self.rate * t
        with np.errstate(divide="ignore"):
            return self.trials * np.log1p(-self.rate * t / self.trials)

    def _g_prime(self, t: np.ndarray) -> np.ndarray:
        """Return ``lambda (1 - lambda t / n)^(n - 1)``."""
        if self.is_poisson:
            return self.rate * np.exp(-self.rate * t)
        if self.trials == 1:
            return np.full_like(t, self.rate, dtype=np.float64)
        with np.errstate(divide="ignore"):
            return self.rate * np.exp((self.trials - 1.0) * np.log1p(-self.rate * t / self.trials))

    def _variance(self) -> float:
        """Return ``lambda (1 - lambda / n)``."""
        return self.rate if self.is_poisson else self.rate * (1.0 - self.rate / self.trials)

    def _log_pmf(self, counts: np.ndarray) -> np.ndarray:
        """Return the binomial log masses."""
        if self.is_poisson:
            return self._poisson._log_pmf(counts)
        return _binomial_log_pmf(counts, int(self.trials), self.rate / self.trials)

    def _xml_attributes(self) -> str:
        """Return the trials attribute."""
        return f'Trials="{format_double(self.trials)}"'

    def _mean_bound(self) -> float | None:
        """Return ``n``."""
        return None if self.is_poisson else self.trials

    def annual_aep(self, per_event: Any) -> Any:
        """Return ``1 - (1 - lambda s / n)^n`` (Poisson bit for bit at infinite trials).

        Parameters
        ----------
        per_event : float or array_like
            Per-event exceedance probabilities in [0, 1].

        Returns
        -------
        float or numpy.ndarray
            The annual exceedance probabilities.
        """
        if self.is_poisson:
            return self._poisson.annual_aep(per_event)
        return super().annual_aep(per_event)

    def per_event_exceedance(self, aep: Any) -> Any:
        """Return the closed-form inverse ``(n / lambda)(-expm1(log1p(-aep) / n))``.

        Parameters
        ----------
        aep : float or array_like
            Annual exceedance probabilities in [0, 1).

        Returns
        -------
        float or numpy.ndarray
            The per-event probabilities (the algebraic inverse).
        """
        if self.is_poisson:
            return self._poisson.per_event_exceedance(aep)
        values = np.asarray(aep, dtype=np.float64)
        if not bool(np.all(np.isfinite(values) & (values >= 0.0) & (values < 1.0))):
            raise ValueError("The annual exceedance probability must lie in [0, 1).")
        return _out(self.trials / self.rate * -np.expm1(np.log1p(-values) / self.trials), values.ndim == 0)

    def aep_standard_error(self, per_event: Any, standard_error: Any) -> Any:
        """Return ``lambda (1 - lambda s / n)^(n-1) SE_s`` (Poisson bit for bit at infinite trials).

        Parameters
        ----------
        per_event : float or array_like
            Per-event exceedance probabilities in [0, 1].
        standard_error : float or array_like
            Their standard errors.

        Returns
        -------
        float or numpy.ndarray
            The annual standard errors.
        """
        if self.is_poisson:
            return self._poisson.aep_standard_error(per_event, standard_error)
        return super().aep_standard_error(per_event, standard_error)

    @property
    def max_annual_aep(self) -> float:
        """``1 - (1 - lambda / n)^n``."""
        return self._poisson.max_annual_aep if self.is_poisson else float(self.annual_aep(1.0))

    def anchor_mean(self, return_period: float, severity: float) -> float:
        """Return the closed-form back-solve ``n (-expm1(log1p(-1/T) / n)) / severity`` (inf above ``n``).

        Parameters
        ----------
        return_period : float
            The anchor return period ``T``, above 1.
        severity : float
            The per-event exceedance probability, in (0, 1].

        Returns
        -------
        float
            The mean count, or inf where the binomial cannot reach the anchor.
        """
        if self.is_poisson:
            return self._poisson.anchor_mean(return_period, severity)
        t, s = _anchor_arguments(return_period, severity)
        mean = self.trials * -math.expm1(math.log1p(-1.0 / t) / self.trials) / s
        return mean if mean <= self.trials else math.inf

    def count_ppf(self, u: Any) -> Any:
        """Return binomial counts by single-uniform inversion (Poisson's inverse CDF at infinite trials).

        Parameters
        ----------
        u : float or array_like
            Uniforms in [0, 1).

        Returns
        -------
        int or numpy.ndarray
            The int64 counts.
        """
        if self.is_poisson:
            return self._poisson.count_ppf(u)
        return super().count_ppf(u)

    def expected_survival_at_max(self, years: float) -> float:
        """Return ``int_0^1 G(t)^Y dt`` (Poisson's closed form at infinite trials).

        Parameters
        ----------
        years : float
            The record length ``Y``.

        Returns
        -------
        float
            The marginalized expectation.
        """
        if self.is_poisson:
            return self._poisson.expected_survival_at_max(years)
        return super().expected_survival_at_max(years)

    def thinned(self, keep: float) -> BinomialArrivals:
        """Return ``Binomial(n, r lambda / n)``.

        Parameters
        ----------
        keep : float
            The keep probability ``r`` in (0, 1].

        Returns
        -------
        BinomialArrivals
            The thinned model.
        """
        return BinomialArrivals(self.rate * _keep(keep), self.trials)

    def with_mean(self, rate: float) -> BinomialArrivals:
        """Return the model at another mean (the same trials).

        Parameters
        ----------
        rate : float
            The new mean, at most ``trials``.

        Returns
        -------
        BinomialArrivals
            The model.
        """
        return BinomialArrivals(rate, self.trials)

    def xml_text(self) -> str:
        """Return the ``ArrivalModel`` element (empty at the Poisson boundary).

        Returns
        -------
        str
            The element text.
        """
        return "" if self.is_poisson else super().xml_text()

    def provenance(self) -> dict[str, Any]:
        """Return the family and trials (empty at the Poisson boundary).

        Returns
        -------
        dict
            The provenance record.
        """
        if self.is_poisson:
            return {}
        return {"family": self.family, "parameters": {"trials": format_double(self.trials)}, "uncertainty": "conditional",
                "fingerprint": self.fingerprint()}


def _discrete_counts(values: Any, name: str) -> np.ndarray:
    """Check entries before narrowing, preserving the input shape."""
    array = np.asarray(values)
    if array.dtype.kind not in "iuf" or np.any(array < 0) or (array.size and (
            (array.dtype.kind == "f" and not np.all(np.isfinite(array) & (array == np.floor(array))))
            or int(array.max()) > np.iinfo(np.int64).max)):
        raise ValueError(f"{name} must hold non-negative integer counts in the int64 range.")
    return array.astype(np.int64)


def _int_counts(values: Any, name: str, ndim: int) -> np.ndarray:
    """Return a read-only int64 array of non-negative integer counts, or raise."""
    array = np.asarray(values)
    if array.ndim != ndim or array.size == 0:
        raise ValueError(f"{name} must be a non-empty {ndim}-dimensional array; got shape {array.shape}.")
    out = np.ascontiguousarray(_discrete_counts(array, name))
    out.flags.writeable = False
    return out


@dataclass(frozen=True, eq=False)
class EmpiricalYearArrivals(_CountModel):
    """The empirical (RainyDay-parity) arrivals: the record's per-year counts, thinned to the calibrated rate.

    ``G(s) = (1/Y) sum_t (1 - a + a s)^(n_t)`` with ``a = lambda / mean(n)``, which must not exceed 1: each year
    resamples a record year's count and keeps each of its events with probability ``a``. A record year without an
    event counts as zero (RainyDay's ``empirical`` pads it with a one, biasing empty years low). An iid-mark parity
    comparator, not a fitted model.

    Parameters
    ----------
    rate : float
        The mean ``lambda``, positive and at most the record's mean count.
    record_counts : array_like
        The record's per-year counts of the model's whole event population (zero years included).

    Examples
    --------
    >>> EmpiricalYearArrivals(1.0, [0, 1, 2, 1]).max_annual_aep
    0.75
    """

    rate: float
    record_counts: Any
    family: str = field(default="empirical", init=False)

    def __post_init__(self) -> None:
        """Validate the rate and the counts."""
        object.__setattr__(self, "rate", _positive_rate(self.rate))
        counts = _int_counts(self.record_counts, "record_counts", 1)
        object.__setattr__(self, "record_counts", counts)
        mean = float(counts.mean())
        if mean <= 0.0:
            raise ValueError("The record holds no event; the empirical law has no mean.")
        if self.rate > mean * (1.0 + 1e-12):
            raise ValueError(f"The empirical law thins the record: the rate {self.rate!r} exceeds the record's mean "
                             f"count {mean!r}.")

    @property
    def keep_probability(self) -> float:
        """The thinning ``a = lambda / mean(n)`` of the record counts."""
        return min(1.0, self.rate / float(self.record_counts.mean()))

    def _log_g(self, t: np.ndarray) -> np.ndarray:
        """Return ``log mean_t (1 - a t)^(n_t)``."""
        a = self.keep_probability
        n = self.record_counts.astype(np.float64)
        tt = np.asarray(t, dtype=np.float64)
        with np.errstate(divide="ignore"):
            terms = xlog1py(n[:, None], -a * tt.reshape(1, -1))
        # In the rare-event tail the log-sum-exp subtraction cancels. At the
        # opposite endpoint keep log-sum-exp so a small survival is retained.
        hit = (-np.expm1(terms)).mean(axis=0)
        with np.errstate(divide="ignore"):
            log_survival = np.where(hit < .5, np.log1p(-hit), log_sum_exp(terms, axis=0) - math.log(n.size))
        return log_survival.reshape(tt.shape)

    def _g_prime(self, t: np.ndarray) -> np.ndarray:
        """Return ``mean_t n_t a (1 - a t)^(n_t - 1)``."""
        a = self.keep_probability
        n = self.record_counts.astype(np.float64)
        tt = np.asarray(t, dtype=np.float64)
        with np.errstate(divide="ignore", invalid="ignore"):
            terms = n[:, None] * a * np.exp(xlog1py(n[:, None] - 1.0, -a * tt.reshape(1, -1)))
        terms = np.where(n[:, None] == 0, 0.0, terms)
        return terms.mean(axis=0).reshape(tt.shape)

    def _variance(self) -> float:
        """Return ``a^2 Var(n) + a (1 - a) mean(n)``."""
        a = self.keep_probability
        n = self.record_counts.astype(np.float64)
        return a * a * float(n.var()) + a * (1.0 - a) * float(n.mean())

    def _log_pmf(self, counts: np.ndarray) -> np.ndarray:
        """Return the log masses of the record-year mixture of ``Binomial(n_t, a)``."""
        a = self.keep_probability
        values = np.asarray(counts, dtype=np.int64)
        # A thinned record year can have positive likelihood below the floating-point mass range.
        logs = np.full(values.shape, -np.inf)
        for n_t in self.record_counts.tolist():
            term = _binomial_log_pmf(values, n_t, a) if n_t else np.where(values == 0, 0., -np.inf)
            logs = np.logaddexp(logs, term)
        return logs - math.log(self.record_counts.size)

    def _xml_attributes(self) -> str:
        """Return the record identity attributes."""
        return f'RecordYears="{self.record_counts.size}" RecordCountsSha256="{_sha256_int64(self.record_counts)}"'

    def _mean_bound(self) -> float | None:
        """Return the record's mean count."""
        return float(self.record_counts.mean())

    def thinned(self, keep: float) -> EmpiricalYearArrivals:
        """Return the law at ``r lambda`` (the record thinned further).

        Parameters
        ----------
        keep : float
            The keep probability ``r`` in (0, 1].

        Returns
        -------
        EmpiricalYearArrivals
            The thinned model.
        """
        return EmpiricalYearArrivals(self.rate * _keep(keep), self.record_counts)

    def with_mean(self, rate: float) -> EmpiricalYearArrivals:
        """Return the law at another mean (at most the record mean).

        Parameters
        ----------
        rate : float
            The new mean.

        Returns
        -------
        EmpiricalYearArrivals
            The model.
        """
        return EmpiricalYearArrivals(rate, self.record_counts)

    def provenance(self) -> dict[str, Any]:
        """Return the family and the record identity.

        Returns
        -------
        dict
            The provenance record.
        """
        return {"family": self.family, "parameters": {"record_years": int(self.record_counts.size)},
                "record_counts_sha256": _sha256_int64(self.record_counts), "uncertainty": "conditional",
                "fingerprint": self.fingerprint()}


@dataclass(frozen=True, eq=False)
class WaterYearCoupledArrivals(_CountModel):
    """Water-year-coupled class arrivals: depth-class activities tied to the synthetic year's record water year.

    A synthetic year with record water year ``W`` holds a Poisson process of intensity ``lambda eps_c q`` with
    ``eps_c ~ Gamma(k_c + n_Wc, rate k_c + mean_c)`` per coupled depth class (or its posterior mean) and ``eps = 1``
    on the uncoupled class below the lowest boundary. ``E_W[eps] = 1`` exactly, so the class rates are
    ``lambda S_c`` and the marginal mark law is unchanged.

    Parameters
    ----------
    rate : float
        The mean ``lambda`` (events per year at the scale of ``class_masses``), positive.
    boundaries : sequence of float
        The ascending lower boundaries ``b_1 < ... < b_K`` of the coupled depth classes at the reference scale
        (class ``c`` is ``[b_c, b_{c+1})``, the last unbounded).
    class_masses : sequence of float
        The per-event masses ``S_1..S_K`` of the coupled classes (the uncoupled class holds ``1 - sum``).
    record_counts : array_like
        The record's per-water-year class counts, shape ``(n_W, K)`` (zero years included).
    water_years : sequence of int
        The record water years, one per row of ``record_counts`` (the initial-condition record's complete years).
    shapes : sequence of float
        The class shapes ``k_c`` (``math.inf`` allowed: an uncoupled, Poisson class).
    reference_scale : str, default ""
        The scale the classes are defined at (for example the Dallas basin-average 72-h depth), recorded.
    activity : {"gamma", "posterior-mean"}, default "gamma"
        Gamma activity draws (moment-exact) or their posterior means.

    Examples
    --------
    >>> model = WaterYearCoupledArrivals(4.0, [2.0], [0.5], [[0], [2]], [2001, 2002], [math.inf])
    >>> round(model.mean, 12)
    4.0
    """

    rate: float
    boundaries: Any
    class_masses: Any
    record_counts: Any
    water_years: Any
    shapes: Any
    reference_scale: str = ""
    activity: str = "gamma"
    family: str = field(default="water-year-coupled", init=False)

    def __post_init__(self) -> None:
        """Validate and freeze the parameters."""
        object.__setattr__(self, "rate", _positive_rate(self.rate))
        boundaries = np.array(self.boundaries, dtype=np.float64).ravel()
        masses = np.array(self.class_masses, dtype=np.float64).ravel()
        shapes = np.array(self.shapes, dtype=np.float64).ravel()
        counts = _int_counts(self.record_counts, "record_counts", 2)
        years = np.array(self.water_years, dtype=np.int64).ravel()
        k = boundaries.size
        if k == 0 or not bool(np.all(np.isfinite(boundaries))) or bool(np.any(np.diff(boundaries) <= 0.0)):
            raise ValueError("boundaries must be a non-empty ascending sequence of finite depths.")
        if masses.size != k or shapes.size != k or counts.shape[1] != k:
            raise ValueError(f"class_masses, shapes and the record_counts columns must give one value per class "
                             f"({k}); got {masses.size}, {shapes.size} and {counts.shape[1]}.")
        if not bool(np.all(np.isfinite(masses) & (masses >= 0.0))) or float(masses.sum()) > 1.0 + 1e-12:
            raise ValueError("class_masses must be non-negative per-event masses summing to at most 1.")
        if bool(np.any(np.isnan(shapes) | (shapes <= 0.0))):
            raise ValueError("shapes must be positive (math.inf for an uncoupled class).")
        if years.size != counts.shape[0] or np.unique(years).size != years.size:
            raise ValueError("water_years must name each row of record_counts once.")
        if self.activity not in ACTIVITY_MODES:
            raise ValueError(f"activity must be one of {ACTIVITY_MODES}; got {self.activity!r}.")
        for name, value in (("boundaries", boundaries), ("class_masses", masses), ("shapes", shapes),
                            ("water_years", years)):
            value.flags.writeable = False
            object.__setattr__(self, name, value)
        object.__setattr__(self, "record_counts", counts)
        object.__setattr__(self, "reference_scale", str(self.reference_scale))

    # -- the class structure -------------------------------------------------------------------------------
    @property
    def class_count(self) -> int:
        """The number of coupled classes ``K``."""
        return int(self.boundaries.size)

    @property
    def record_means(self) -> np.ndarray:
        """The record class means ``mean_c`` over the water years."""
        return self.record_counts.mean(axis=0)

    @property
    def uncoupled_mass(self) -> float:
        """The per-event mass of the uncoupled class below the lowest boundary, ``1 - sum S_c``."""
        return max(0.0, 1.0 - float(self.class_masses.sum()))

    def activity_parameters(self) -> tuple[np.ndarray, np.ndarray]:
        """Return the Gamma activity shapes ``k_c + n_Wc`` and rates ``k_c + mean_c``, shape ``(n_W, K)`` each.

        Returns
        -------
        tuple of numpy.ndarray
            ``(shape, rate)``; an infinite ``k_c`` gives infinite entries (activity exactly 1).
        """
        k = self.shapes[None, :]
        shape = k + self.record_counts.astype(np.float64)
        rate = np.broadcast_to(k + self.record_means[None, :], shape.shape)
        return shape, np.array(rate)

    def posterior_means(self) -> np.ndarray:
        """Return the activity means ``E[eps | W] = (k_c + n_Wc) / (k_c + mean_c)``, shape ``(n_W, K)``.

        Returns
        -------
        numpy.ndarray
            The means (1 for an infinite shape); their mean over the water years is 1 exactly.
        """
        shape, rate = self.activity_parameters()
        out = np.ones(shape.shape, dtype=np.float64)
        finite = np.isfinite(shape)
        out[finite] = shape[finite] / rate[finite]
        return out

    def draw_activities(self, water_year_rows: Any, uniforms: Any) -> np.ndarray:
        """Return the class activities of synthetic years from their record water-year rows and uniforms.

        Parameters
        ----------
        water_year_rows : array_like
            The row in ``water_years`` of each synthetic year's record water year, shape ``(Y,)``.
        uniforms : array_like
            One uniform per year and class, shape ``(Y, K)`` (year-major: the stream order); not read under
            ``activity="posterior-mean"``.

        Returns
        -------
        numpy.ndarray
            ``eps``, shape ``(Y, K)``: ``gammaincinv(k_c + n_Wc, u) / (k_c + mean_c)`` (1 for an infinite shape), or
            the posterior means.
        """
        rows = np.asarray(water_year_rows, dtype=np.int64)
        if self.activity == "posterior-mean":
            return self.posterior_means()[rows]
        u = np.asarray(uniforms, dtype=np.float64).reshape(rows.size, self.class_count)
        shape, rate = self.activity_parameters()
        a, b = shape[rows], rate[rows]
        out = np.ones(u.shape, dtype=np.float64)
        finite = np.isfinite(a)
        out[finite] = inverse_lower_incomplete_gamma(a[finite], u[finite]) / b[finite]
        return out

    def class_survivals(self, per_event: Any) -> np.ndarray:
        """Return the per-event class masses above a level from its total per-event survival (rainfall link).

        Parameters
        ----------
        per_event : float or array_like
            Total per-event exceedance probabilities ``S(x)`` at the reference scale, in [0, 1].

        Returns
        -------
        numpy.ndarray
            ``S_c(x) = max(0, min(S(x), B_c) - B_{c+1})``, last axis ``K + 1`` (the uncoupled class first), where
            ``B_c`` is the mass at or above ``b_c``.
        """
        values, _ = _probabilities(per_event, "per_event")
        tail = np.concatenate(([1.0], np.cumsum(self.class_masses[::-1])[::-1], [0.0]))
        tail[1:-1] = np.minimum(tail[1:-1], 1.0)
        b = np.concatenate(([1.0], tail[1:]))
        upper = np.minimum(values[..., None], b[:-1])
        # Subtracting adjacent cumulative masses can overshoot a class by one rounding step.
        return np.clip(upper - b[1:], 0.0, np.r_[self.uncoupled_mass, self.class_masses])

    def _class_log_factor(self, class_survival: np.ndarray) -> np.ndarray:
        """Return ``log F_W`` per water year for class survivals (last axis ``K + 1``), shape ``(..., n_W)``."""
        lam = self.rate
        s0 = class_survival[..., 0]
        sc = class_survival[..., 1:]
        out = np.broadcast_to((-lam * s0)[..., None], s0.shape + (self.water_years.size,)).copy()
        if self.activity == "posterior-mean":
            eps = self.posterior_means()
            return out - lam * np.einsum("...c,wc->...w", sc, eps)
        shape, rate = self.activity_parameters()
        for c in range(self.class_count):
            if math.isinf(float(self.shapes[c])):
                out -= lam * sc[..., c][..., None]
            else:
                out -= shape[:, c] * np.log1p(lam * sc[..., c][..., None] / rate[:, c])
        return out

    def _class_log_f(self, class_survival: np.ndarray) -> np.ndarray:
        """Return ``log (1/n_W) sum_W F_W``."""
        logs = self._class_log_factor(class_survival)
        return _log_mean_exp(logs, self.water_years.size)

    # -- the count law -------------------------------------------------------------------------------------
    def _log_g(self, t: np.ndarray) -> np.ndarray:
        """Return ``log G(1 - t)`` of the count (every class scaled by ``t``)."""
        tt = np.asarray(t, dtype=np.float64)
        masses = np.concatenate(([self.uncoupled_mass], self.class_masses))
        return self._class_log_f(tt[..., None] * masses)

    def _variance(self) -> float:
        """Return ``lambda + lambda^2 Var(sum_c eps_c S_c)``."""
        lam = self.rate
        means = self.posterior_means()
        shape, rate = self.activity_parameters()
        conditional = np.zeros(means.shape)
        if self.activity == "gamma":
            finite = np.isfinite(shape)
            conditional[finite] = shape[finite] / rate[finite] ** 2
        within = float((conditional * self.class_masses[None, :] ** 2).sum(axis=1).mean())
        between = float((means * self.class_masses[None, :]).sum(axis=1).var())
        return lam + lam * lam * (within + between)

    def _xml_attributes(self) -> str:
        """Return the class and record identity attributes."""
        return (f'Boundaries="{" ".join(format_double(b) for b in self.boundaries)}" '
                f'Shapes="{" ".join(format_double(k) for k in self.shapes)}" '
                f'ReferenceScale="{_xml_escape(self.reference_scale)}" Activity="{self.activity}" '
                f'RecordCountsSha256="{_sha256_int64(self.record_counts)}" '
                f'WaterYearsSha256="{_sha256_int64(self.water_years)}"')

    def annual_aep(self, per_event: Any) -> Any:
        """Return the rainfall link at the reference scale: ``1 - (1/n_W) sum_W prod_c (...)`` of ``S_c(x)``.

        Exact for a response that is the reference-scale depth itself (rainfall, IC-free); a flow needs the
        water-year-conditional form ``annual_aep_conditional``.

        Parameters
        ----------
        per_event : float or array_like
            Total per-event exceedance probabilities ``S(x)`` at the reference scale, in [0, 1].

        Returns
        -------
        float or numpy.ndarray
            The annual exceedance probabilities.
        """
        values, scalar = _probabilities(per_event, "per_event")
        return _out(-np.expm1(self._class_log_f(self.class_survivals(values))), scalar)

    def _aep_for_class_split(self, split: np.ndarray) -> np.ndarray:
        """Read a common catalog split across years, using this model's activity parameters.

        Empirical pairs and resamples supply their own class masses. At unit rate the inputs may
        instead be the class intensities used in an anchor solve, which can exceed one.
        """
        if split.shape[-1] != self.class_count + 1 or not np.all(np.isfinite(split) & (split >= 0.)):
            raise ValueError("A catalog split needs a finite non-negative contribution for every class.")
        return -np.expm1(self._class_log_f(split))

    def annual_aep_conditional(self, conditional_class_survivals: Any) -> Any:
        """Return ``1 - (1/n_W) sum_W prod_c (1 + lambda G_c(x|W) / (k_c + mean_c))^-(k_c + n_Wc)`` (flows).

        Parameters
        ----------
        conditional_class_survivals : array_like
            ``G_c(x | W)``: the per-event probability that the response exceeds ``x`` with its reference depth in
            class ``c``, given water year ``W``; shape ``(..., n_W, K + 1)`` (the uncoupled class first).

        Returns
        -------
        float or numpy.ndarray
            The annual exceedance probabilities, shape ``(...)``.
        """
        values = np.asarray(conditional_class_survivals, dtype=np.float64)
        if values.shape[-2:] != (self.water_years.size, self.class_count + 1):
            raise ValueError(f"conditional_class_survivals must end in shape ({self.water_years.size}, "
                             f"{self.class_count + 1}); got {values.shape}.")
        masses = np.r_[self.uncoupled_mass, self.class_masses]
        # A conditional survival assembled as a weighted mean can round a few units in the last place above its
        # class mass; that much is read as the mass.
        if not np.all(np.isfinite(values) & (values >= 0.) & (values <= masses * (1.0 + 1e-9))):
            raise ValueError("conditional_class_survivals must lie between zero and each class mass.")
        values = np.minimum(values, masses)
        logs = self._class_log_factor(values)  # (..., n_W, n_W): water year rows against water year parameters
        diagonal = np.diagonal(logs, axis1=-2, axis2=-1)
        log_f = _log_mean_exp(diagonal, self.water_years.size)
        out = -np.expm1(log_f)
        return float(out) if out.ndim == 0 else out

    def aep_standard_error(self, per_event: Any, standard_error: Any) -> Any:
        """Return ``dAEP/dS SE_S`` of the rainfall link (the derivative within the level's class).

        Parameters
        ----------
        per_event : float or array_like
            Total per-event exceedance probabilities in [0, 1].
        standard_error : float or array_like
            Their standard errors.

        Returns
        -------
        float or numpy.ndarray
            The annual standard errors.
        """
        values, scalar = _probabilities(per_event, "per_event")
        se = np.asarray(standard_error, dtype=np.float64)
        sc = self.class_survivals(values)
        logs = self._class_log_factor(sc)  # (..., n_W)
        lam = self.rate
        tail = np.concatenate((np.cumsum(self.class_masses[::-1])[::-1], [0.0]))
        b = np.concatenate(([1.0], tail))
        inside = (values[..., None] > b[1:]) & (values[..., None] <= b[:-1])  # (..., K + 1)
        # At zero use the right derivative in the highest class with positive mass.
        # At interior knots the intervals above select the left derivative.
        inside |= (values[..., None] == 0.) & (b[1:] == 0.) & (b[:-1] > 0.)
        derivative = inside[..., 0][..., None] * lam * np.ones(self.water_years.size)
        if self.activity == "posterior-mean":
            eps = self.posterior_means()
            derivative = derivative + lam * np.einsum("...c,wc->...w", inside[..., 1:].astype(float), eps)
        else:
            shape, rate = self.activity_parameters()
            for c in range(self.class_count):
                flag = inside[..., c + 1][..., None]
                if math.isinf(float(self.shapes[c])):
                    derivative = derivative + flag * lam
                else:
                    derivative = derivative + flag * shape[:, c] * lam / rate[:, c] / (
                        1.0 + lam * sc[..., c + 1][..., None] / rate[:, c])
        gradient = (np.exp(logs) * derivative).mean(axis=-1)
        return _out(gradient * se, scalar and se.ndim == 0)

    def count_pmf(self, counts: Any) -> Any:
        """Refuse: the coupled count is Poisson only given the year's water year and activities (``count_ppf``).

        Parameters
        ----------
        counts : int or array_like
            Counts.

        Returns
        -------
        float or numpy.ndarray
            Never returns.

        Raises
        ------
        ValueError
            Always.
        """
        raise ValueError("The water-year-coupled count is Poisson given (W, eps); use count_ppf with the year's "
                         "activities, or class_count_log_likelihood for the record.")

    def count_log_likelihood(self, counts: Any) -> float:
        """Refuse a total-count likelihood: the coupled model's likelihood is per class (``fit_arrival_model``).

        Parameters
        ----------
        counts : array_like
            Counts.

        Returns
        -------
        float
            Never returns.

        Raises
        ------
        ValueError
            Always.
        """
        raise ValueError("The water-year-coupled likelihood is per class; fit it with fit_arrival_model.")

    def count_ppf(self, u: Any, activities: Any = None) -> Any:
        """Return a year's count given its activities: ``Poisson(lambda (S_0 + sum_c eps_c S_c))`` inverted at ``u``.

        Parameters
        ----------
        u : float or array_like
            Uniforms in [0, 1), one per year.
        activities : array_like
            The years' class activities, shape ``(Y, K)`` (or ``(K,)`` for one year).

        Returns
        -------
        int or numpy.ndarray
            The int64 counts.

        Raises
        ------
        ValueError
            Without the activities.
        """
        if activities is None:
            raise ValueError("The water-year-coupled count needs the year's activities (draw W, then eps).")
        values = np.asarray(u, dtype=np.float64)
        eps = np.asarray(activities, dtype=np.float64).reshape(-1, self.class_count)
        mean = self.rate * (self.uncoupled_mass + eps @ self.class_masses)
        uniforms, means = np.broadcast_arrays(values.ravel(), mean)
        drawn = _poisson_counts(means, uniforms)
        return int(drawn[0]) if values.ndim == 0 else drawn.reshape(values.shape)

    def thinned(self, keep: float) -> WaterYearCoupledArrivals:
        """Return the model at ``r lambda``: independent thinning keeps every activity.

        Parameters
        ----------
        keep : float
            The keep probability ``r`` in (0, 1].

        Returns
        -------
        WaterYearCoupledArrivals
            The thinned model.
        """
        return replace(self, rate=self.rate * _keep(keep))

    def with_mean(self, rate: float) -> WaterYearCoupledArrivals:
        """Return the model at another mean.

        Parameters
        ----------
        rate : float
            The new mean.

        Returns
        -------
        WaterYearCoupledArrivals
            The model.
        """
        return replace(self, rate=float(rate))

    def with_class_masses(self, class_masses: Sequence[float]) -> WaterYearCoupledArrivals:
        """Return the model with the class masses of another catalog or normalization (``k_c`` are unchanged).

        Parameters
        ----------
        class_masses : sequence of float
            The per-event masses of the coupled classes.

        Returns
        -------
        WaterYearCoupledArrivals
            The model.
        """
        return replace(self, class_masses=np.array(class_masses, dtype=np.float64))

    def provenance(self) -> dict[str, Any]:
        """Return the family, the classes, the shapes and the record identity (``configuration.arrival_model``).

        Returns
        -------
        dict
            The provenance record.
        """
        return {"family": self.family,
                "parameters": {"shapes": [format_double(k) for k in self.shapes],
                               "class_masses": [format_double(s) for s in self.class_masses]},
                "boundaries": [format_double(b) for b in self.boundaries], "reference_scale": self.reference_scale,
                "activity": self.activity, "record_counts_sha256": _sha256_int64(self.record_counts),
                "water_years_sha256": _sha256_int64(self.water_years), "uncertainty": "conditional",
                "fingerprint": self.fingerprint()}


def coupled_year_maxima(model: WaterYearCoupledArrivals, years: int, seed_of: Any,
                        sample_depths: Any) -> tuple[np.ndarray, int]:
    """Simulate the year maxima of a water-year-coupled model by exact thinning of a dominating Poisson year.

    Year ``y`` draws its record water year uniformly (stream ``seed_of("WaterYears")``), its class activities
    (``seed_of("Activity")``, year-major), ``Poisson(lambda max(1, max_c eps_yc))`` candidate events
    (``seed_of("HitCounts")``) of the iid mark law (``sample_depths``), and keeps a candidate of class ``c`` with
    probability ``eps_yc / max(1, max eps_y)`` (``seed_of("Accept")``; ``eps = 1`` on the uncoupled class): the kept
    events are the year's Poisson process of intensity ``lambda eps_c q``.

    Parameters
    ----------
    model : WaterYearCoupledArrivals
        The model at the simulated scale (its classes read the sampled depths).
    years : int
        The synthetic years.
    seed_of : callable
        Maps a stream suffix to its seed.
    sample_depths : callable
        Maps a candidate count to that many iid depths in candidate order.

    Returns
    -------
    tuple
        The unsorted year maxima (0 for a year without a kept event) and the number of such years.
    """
    from stochastics.random import MersenneTwister

    n_w = model.water_years.size
    rows = np.minimum((MersenneTwister(seed_of("WaterYears")).next_doubles(years) * n_w).astype(np.int64), n_w - 1)
    k = model.class_count
    uniforms = (MersenneTwister(seed_of("Activity")).next_doubles(years * k) if model.activity == "gamma"
                else np.zeros(years * k))
    eps = np.concatenate((np.ones((years, 1)), model.draw_activities(rows, uniforms)), axis=1)
    ceiling = eps.max(axis=1)
    counts = _poisson_counts(model.rate * ceiling, MersenneTwister(seed_of("HitCounts")).next_doubles(years))
    total = int(counts.sum())
    depths = np.asarray(sample_depths(total), dtype=np.float64)
    year_of = np.repeat(np.arange(years), counts)
    classes = np.searchsorted(model.boundaries, depths, side="right")
    keep = MersenneTwister(seed_of("Accept")).next_doubles(total) * ceiling[year_of] < eps[year_of, classes]
    maxima = np.zeros(years, dtype=np.float64)
    np.maximum.at(maxima, year_of[keep], depths[keep])
    kept = np.bincount(year_of[keep], minlength=years)
    return maxima, int(np.count_nonzero(kept == 0))


def _xml_escape(text: str) -> str:
    """Escape attribute text as the .NET XML writer does."""
    return (text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;").replace('"', "&quot;")
            .replace("\r", "&#xD;").replace("\n", "&#xA;").replace("\t", "&#x9;"))


ArrivalModel = PoissonArrivals | BinomialArrivals | NegativeBinomialArrivals | EmpiricalYearArrivals \
    | WaterYearCoupledArrivals
"""Any arrival model."""


def require_poisson(model: Any, purpose: str) -> None:
    """Refuse a non-Poisson model where the Poisson form is the definition (the GEV conversion, ``ShiftGevRate``).

    Parameters
    ----------
    model : arrival model or None
        The model; None is Poisson.
    purpose : str
        What needs the Poisson law, for the message.

    Raises
    ------
    ValueError
        For a non-Poisson family.
    """
    if model is not None and not getattr(model, "is_poisson", False):
        raise ValueError(f"{purpose} is defined for Poisson arrivals only; the {model.family} annual maximum of a "
                         "GPD margin is not GEV. Use the arrival model's annual link instead.")


def require_same_count_law(proposal: Any, target: Any) -> None:
    """Refuse count-law importance sampling: the proposal and target years must share their count law.

    Reweighting marks only is exact for every family; a count-law likelihood ratio is unusable (its second moment
    reaches 1e41 even for a negative binomial of shape 50 against a Poisson of mean 22).

    Parameters
    ----------
    proposal, target : arrival model or None
        The two count laws (None is "the same as the other").

    Raises
    ------
    ValueError
        When both are given and differ.
    """
    if proposal is None or target is None:
        return
    if not proposal.same_law(target):
        raise ValueError(f"Count-law importance sampling is refused: the proposal draws {proposal.family} counts "
                         f"(mean {proposal.mean!r}) and the target is {target.family} (mean {target.mean!r}). Draw "
                         "the target count law directly and reweight the marks only.")


def arrival_model_from_provenance(record: dict[str, Any], *, rate: float, record_counts: Any = None,
                                  water_years: Any = None) -> Any:
    """Rebuild an arrival model from its provenance record and the data its hashes name.

    Parameters
    ----------
    record : dict
        A ``provenance()`` record (empty for Poisson).
    rate : float
        The mean.
    record_counts : array_like, optional
        The record counts the empirical and coupled records hash (checked against them).
    water_years : array_like, optional
        The coupled model's water years (checked against the hash).

    Returns
    -------
    arrival model
        The model.

    Raises
    ------
    ValueError
        For an unknown family, missing data or a hash mismatch.
    """
    family = record.get("family", "poisson") if record else "poisson"
    parameters = record.get("parameters", {}) if record else {}
    if family == "poisson":
        return PoissonArrivals(rate)
    if family == "negative-binomial":
        return NegativeBinomialArrivals(rate, float(parameters["shape"]))
    if family == "binomial":
        return BinomialArrivals(rate, float(parameters["trials"]))
    if record_counts is None or _sha256_int64(record_counts) != record.get("record_counts_sha256"):
        raise ValueError("The record counts are missing or do not match the provenance hash.")
    if family == "empirical":
        return EmpiricalYearArrivals(rate, record_counts)
    if family == "water-year-coupled":
        if water_years is None or _sha256_int64(water_years) != record.get("water_years_sha256"):
            raise ValueError("The water years are missing or do not match the provenance hash.")
        return WaterYearCoupledArrivals(rate, [float(b) for b in record["boundaries"]],
                                        [float(s) for s in parameters["class_masses"]], record_counts, water_years,
                                        [float(k) for k in parameters["shapes"]],
                                        reference_scale=record.get("reference_scale", ""),
                                        activity=record.get("activity", "gamma"))
    raise ValueError(f"Unknown arrival family {family!r}; expected one of {ARRIVAL_FAMILIES}.")


# ------------------------------------------------------------------------------------------------------------
# Record counts on water years
# ------------------------------------------------------------------------------------------------------------

def water_years_of(dates: Any, *, start_month: int = 10) -> np.ndarray:
    """Return the water year of each date: the year starting on the first of ``start_month``, named by its ending year.

    The one water-year rule of the package, ``stochastics.records.water_years``; ``start_month=1`` gives the
    calendar year.

    Parameters
    ----------
    dates : array_like
        Dates (``numpy.datetime64``, ``datetime.date`` or ISO text).
    start_month : int, default 10
        The first month of a water year.

    Returns
    -------
    numpy.ndarray
        The int64 water years.

    Raises
    ------
    ValueError
        If ``start_month`` is not a month number from 1 to 12.

    Examples
    --------
    >>> water_years_of(["2001-09-30", "2001-10-01"]).tolist()
    [2001, 2002]
    """
    from stochastics.records.series import water_years

    return water_years(dates, start_month=start_month)


def year_class_counts(storm_water_years: Any, storm_depths: Any, boundaries: Sequence[float],
                      water_years: Sequence[int]) -> np.ndarray:
    """Count the record's storms per water year and depth class; a water year without a storm counts as zero.

    Parameters
    ----------
    storm_water_years : array_like
        The water year of each record storm (``water_years_of`` its date).
    storm_depths : array_like
        Its depth at the reference scale.
    boundaries : sequence of float
        The ascending class lower boundaries; storms below the first are not counted.
    water_years : sequence of int
        The complete record water years (the rows; zero years included).

    Returns
    -------
    numpy.ndarray
        The int64 counts, shape ``(len(water_years), len(boundaries))``.

    Raises
    ------
    ValueError
        When a counted storm's water year is not one of ``water_years``.

    Examples
    --------
    >>> year_class_counts([2001, 2001, 2003], [2.5, 3.4, 1.0], [2.0, 3.0], [2001, 2002, 2003]).tolist()
    [[1, 1], [0, 0], [0, 0]]
    """
    years = np.asarray(storm_water_years, dtype=np.int64).ravel()
    depths = np.asarray(storm_depths, dtype=np.float64).ravel()
    bounds = np.asarray(boundaries, dtype=np.float64).ravel()
    rows = np.asarray(water_years, dtype=np.int64).ravel()
    if years.size != depths.size:
        raise ValueError("storm_water_years and storm_depths must be parallel.")
    if bounds.size == 0 or bool(np.any(np.diff(bounds) <= 0.0)):
        raise ValueError("boundaries must be a non-empty ascending sequence.")
    counted = depths >= bounds[0]
    position = {int(y): i for i, y in enumerate(rows.tolist())}
    missing = sorted({int(y) for y in years[counted].tolist()} - set(position))
    if missing:
        raise ValueError(f"Counted storms fall in water years outside the record: {missing[:5]}.")
    out = np.zeros((rows.size, bounds.size), dtype=np.int64)
    classes = np.searchsorted(bounds, depths[counted], side="right") - 1
    for y, c in zip(years[counted].tolist(), classes.tolist(), strict=True):
        out[position[int(y)], int(c)] += 1
    return out


def record_year_counts(record_counts: Any = None, storm_water_years: Any = None, water_years: Any = None) -> np.ndarray | None:
    """Return the record's per-year storm counts: given, or counted from the storms' water years over the record's.

    Parameters
    ----------
    record_counts : array_like, optional
        The record's storm count of each year, zero years included (non-negative whole numbers).
    storm_water_years : array_like, optional
        Each record storm's water year.
    water_years : array_like, optional
        The record's complete water years, zero years included.

    Returns
    -------
    numpy.ndarray or None
        The int64 counts, one per year; None when neither the counts nor both year arrays are given.

    Raises
    ------
    ValueError
        If the counts are not non-negative whole numbers, or a storm's water year is not a record water year.

    Examples
    --------
    >>> record_year_counts(storm_water_years=[2001, 2001, 2003], water_years=[2001, 2002, 2003]).tolist()
    [2, 0, 1]
    """
    if record_counts is not None:
        counts = np.asarray(record_counts)
        whole = counts.dtype.kind in "iu" or (counts.dtype.kind == "f" and bool(np.all(np.isfinite(counts)))
                                              and bool(np.all(counts == np.floor(counts))))
        if counts.ndim != 1 or counts.size == 0 or not whole or bool(np.any(counts < 0)):
            raise ValueError("record_counts must be the record's storm count of each year: a one-dimensional array of "
                             "non-negative whole numbers (integers, or floats with no fractional part), one per year.")
        return counts.astype(np.int64)
    if storm_water_years is None or water_years is None:
        return None
    years = np.asarray(water_years, dtype=np.int64).ravel()
    storms = np.asarray(storm_water_years, dtype=np.int64).ravel()
    outside = sorted(set(storms.tolist()) - set(years.tolist()))
    if outside:
        raise ValueError(f"storm_water_years holds water years outside water_years: {outside[:5]}.")
    return np.array([int(np.count_nonzero(storms == year)) for year in years.tolist()], dtype=np.int64)


def record_count_law(family: str, rate: float, *, record_counts: Any = None, storm_water_years: Any = None,
                     storm_depths: Any = None, water_years: Any = None,
                     class_boundaries: Sequence[float] | None = None) -> Any:
    """Fit a count family to a record of storms and return it at a declared mean rate.

    The one fit of a study's count law (``stochastics.recipe.study.resolve_arrivals`` reads it) and of each resampled
    record (the complete-year resamplers' ``count_law="refit"``):

    - ``poisson``: ``PoissonArrivals(rate)``.
    - ``negative-binomial`` and ``binomial``: the shape or the trials fitted to the per-year counts
      (``fit_arrival_model``), at ``rate``.
    - ``empirical``: the per-year counts thinned to ``rate`` (``EmpiricalYearArrivals``).
    - ``water-year-coupled``: the class shapes fitted to the storms' per-water-year class counts, the class masses the
      record storms' shares of each class, at ``rate`` (every class scaled by one factor).

    Each fitted model is rebuilt at ``rate`` through ``arrival_model_from_provenance``, which checks the record against
    its hashes.

    Parameters
    ----------
    family : str
        One of ``ARRIVAL_FAMILIES``.
    rate : float
        The declared mean, storms a year, positive.
    record_counts : array_like, optional
        The per-year counts, zero years included; counted from ``storm_water_years`` over ``water_years`` when not
        given. Refused together with ``storm_water_years``.
    storm_water_years : array_like, optional
        Each record storm's water year.
    storm_depths : array_like, optional
        Each record storm's reference-scale depth (the coupled family).
    water_years : array_like, optional
        The record's complete water years, zero years included (the coupled family's rows).
    class_boundaries : sequence of float, optional
        The coupled family's ascending class lower boundaries; default one class from the smallest storm depth.

    Returns
    -------
    PoissonArrivals, NegativeBinomialArrivals, BinomialArrivals, EmpiricalYearArrivals or WaterYearCoupledArrivals
        The count model at mean ``rate``.

    Raises
    ------
    ValueError
        If the family is unknown, the rate is not positive and finite, the record the family needs is missing, or the
        record cannot hold the rate.

    Examples
    --------
    >>> record_count_law("poisson", 2.0).rate
    2.0
    """
    if family not in ARRIVAL_FAMILIES:
        raise ValueError(f"family must be one of {ARRIVAL_FAMILIES}; got {family!r}.")
    if record_counts is not None and storm_water_years is not None:
        raise ValueError("record_counts and storm_water_years are both given; give one: the record's per-year counts, or the "
                         "storms' water years (with water_years) to count them.")
    if isinstance(rate, bool) or not isinstance(rate, (int, float, np.floating)) or not math.isfinite(rate) or rate <= 0:
        raise ValueError(f"rate must be a positive finite number of storms a year; got {rate!r}.")
    rate = float(rate)
    if family == "poisson":
        return PoissonArrivals(rate)
    if family == "water-year-coupled":
        missing = [name for name, value in (("storm_water_years", storm_water_years), ("storm_depths", storm_depths),
                                            ("water_years", water_years)) if value is None]
        if missing:
            raise ValueError(f"arrivals.process water-year-coupled needs {', '.join(missing)}: the storms' water years and "
                             "reference-scale depths and the record's water years.")
        depths = np.asarray(storm_depths, dtype=np.float64).ravel()
        if depths.size == 0 or not np.all(np.isfinite(depths)):
            raise ValueError("storm_depths must hold one finite depth per record storm.")
        boundaries = [float(depths.min())] if class_boundaries is None else [float(b) for b in class_boundaries]
        years = np.asarray(water_years, dtype=np.int64).ravel()
        counts = year_class_counts(storm_water_years, depths, boundaries, years)
        edges = np.append(np.asarray(boundaries), np.inf)
        masses = [float(np.count_nonzero((depths >= low) & (depths < high))) / depths.size
                  for low, high in zip(edges[:-1], edges[1:], strict=True)]
        fit = fit_arrival_model(counts, masses, "water-year-coupled", water_years=years, boundaries=boundaries)
        return arrival_model_from_provenance(fit.model.provenance(), rate=rate, record_counts=counts, water_years=years)
    counts = record_year_counts(record_counts, storm_water_years, water_years)
    if counts is None:
        raise ValueError(f"arrivals.process {family} needs record_counts, the record's storm count of each year (or "
                         "storm_water_years with water_years to count them).")
    if family == "empirical":
        if counts.sum() == 0:
            raise ValueError("record_counts holds no storm; the empirical law has no mean.")
        provenance = EmpiricalYearArrivals(float(counts.mean()), counts).provenance()
    else:
        provenance = fit_arrival_model(counts[:, None], [1.0], family).model.provenance()
    return arrival_model_from_provenance(provenance, rate=rate, record_counts=counts)


# ------------------------------------------------------------------------------------------------------------
# Fitting
# ------------------------------------------------------------------------------------------------------------

def _nb_profile_shape(counts: np.ndarray, mean: float) -> tuple[float, float]:
    """Return the MLE shape of NB(mean, k) counts at the imposed mean and its log likelihood (inf at the Poisson boundary).

    The shape is optimized at every mean, the Poisson likelihood the floor (as ``_nb_profile_shape_at``). The
    boundary is kept when the optimum does not beat it, or beats it by at most 1e-9 while the score at the boundary,
    ``sum((x - mean)^2 - x) / 2`` (the second moment about the imposed mean, never the sample mean), does not point
    inward: then the gain is the optimizer's rounding toward an infinite shape.
    """
    poisson = float(np.sum(_negative_binomial_log_pmf(counts, mean, math.inf)))
    if mean <= 0.0:
        return math.inf, poisson
    z_hat, minimum = _bounded_minimum(lambda z: -float(np.sum(_negative_binomial_log_pmf(counts, mean, math.exp(z)))),
                                      -12.0, 25.0, 1e-10)
    value = -minimum
    values = np.asarray(counts, dtype=np.float64)
    inward = float(np.sum((values - mean) ** 2 - values)) > 0.0
    if value <= poisson or (not inward and value - poisson <= 1e-9):
        return math.inf, poisson
    return math.exp(z_hat), value


def _moment_shape(counts: np.ndarray) -> float:
    """Return the moment shape ``mean^2 / (var - mean)`` (population variance), inf when not overdispersed."""
    mean = float(np.mean(counts))
    var = float(np.var(counts))
    return mean * mean / (var - mean) if var > mean and mean > 0.0 else math.inf


def _half_chi2_p(statistic: float) -> float:
    """Return the p-value of a boundary LR statistic under ``chi2_0 / 2 + chi2_1 / 2``."""
    return 1.0 if statistic <= 0.0 else 0.5 * float(ChiSquared(1).ccdf(statistic))


def _profile_interval(log_likelihood: Any, estimate: float, confidence: float, lower: float = 0.0,
                      upper: float | None = None) -> tuple[float, float]:
    """Return the profile-likelihood interval of a positive scalar around its estimate."""
    best = log_likelihood(estimate)
    drop = 0.5 * float(ChiSquared(1).inverse_cdf(confidence))

    def gap(x: float) -> float:
        return best - log_likelihood(x) - drop

    tolerance = 1e-13 * estimate
    low_bound = lower
    x = estimate
    for _ in range(2000):
        nx = x / 1.25
        if nx <= max(lower, 1e-300):
            break
        if gap(nx) > 0.0:
            low_bound = brent_solve(gap, nx, x, tolerance=tolerance, max_iterations=100)
            break
        x = nx
    high_bound = math.inf
    x = estimate
    for _ in range(2000):
        nx = x * 1.25 if upper is None else min(x * 1.25, upper)
        if gap(nx) > 0.0:
            high_bound = brent_solve(gap, x, nx, tolerance=tolerance, max_iterations=100)
            break
        if upper is not None and nx >= upper:
            high_bound = upper
            break
        x = nx
    return low_bound, high_bound


ArrivalModel = (PoissonArrivals | NegativeBinomialArrivals | BinomialArrivals | EmpiricalYearArrivals
                | WaterYearCoupledArrivals)
"""An annual count law: one of the five arrival families (``ARRIVAL_FAMILIES``)."""


@dataclass(frozen=True, eq=False)
class ArrivalFit:
    """Estimates, intervals and specification checks for a fitted arrival model.

    Parameters
    ----------
    family : str
        The fitted family.
    model : arrival model
        The model at the estimates.
    rate : float
        The estimate of ``lambda`` (events per year at the masses' scale).
    rate_interval : tuple of float
        Its rate limits. The binomial likelihood interval holds trials at the fitted count. The Poisson
        interval is Garwood and the empirical interval uses the record standard error.
    shapes : numpy.ndarray
        The shape estimates: one ``k`` (negative binomial), the trials (binomial), the class ``k_c`` (coupled);
        empty for Poisson and empirical. An infinite value is the Poisson boundary.
    shape_intervals : tuple of tuple of float
        Negative binomial shape limits or individual coupled shape limits at the fitted rate.
        An infinite upper bound is unbounded. For binomial fits the repeated trial count records
        a fixed value, with no interval estimated for the trial count.
    log_likelihood : float
        The maximized count log likelihood.
    poisson_log_likelihood : float
        The Poisson log likelihood of the same counts.
    poisson_test : tuple of float
        The likelihood-ratio statistic of the Poisson boundary and its ``chi2_0/2 + chi2_1/2`` p-value (NaN when
        not applicable).
    years : int
        The record water years.
    confidence : float
        The interval level.
    record_counts_sha256 : str
        The SHA-256 of the per-year class counts.
    dispersion : numpy.ndarray
        The index of dispersion ``var / mean`` of each class's per-year counts (population variance).
    shape_estimator : str, default "maximum-likelihood"
        The shape estimator.
    """

    family: str
    model: Any
    rate: float
    rate_interval: tuple[float, float]
    shapes: np.ndarray
    shape_intervals: tuple[tuple[float, float], ...]
    log_likelihood: float
    poisson_log_likelihood: float
    poisson_test: tuple[float, float]
    years: int
    confidence: float
    record_counts_sha256: str
    dispersion: np.ndarray
    shape_estimator: str = "maximum-likelihood"

    def g6_consistent(self, g6_rate: float) -> bool:
        """Return whether the rate solved from an anchor lies inside the fitted rate interval.

        Parameters
        ----------
        g6_rate : float
            The anchor-calibrated median rate re-solved under the fitted count law (same scale as ``rate``).

        Returns
        -------
        bool
            The specification test.
        """
        low, high = self.rate_interval
        return bool(low <= float(g6_rate) <= high)

    def fingerprint(self) -> str:
        """Return the SHA-256 of the fit record (family, estimates as G17 text, counts hash, estimator).

        Returns
        -------
        str
            The 64-character lower-case hexadecimal fingerprint.
        """
        text = (f"{self.family}|{format_double(self.rate)}|{' '.join(format_double(k) for k in self.shapes)}|"
                f"{self.record_counts_sha256}|{self.shape_estimator}|{format_double(self.confidence)}")
        return hashlib.sha256(text.encode("utf-8")).hexdigest()

    def to_dict(self) -> dict[str, Any]:
        """Return the fit record as plain data.

        Returns
        -------
        dict
            The record.
        """
        method = {"binomial": "conditional-on-fitted-trials", "poisson": "garwood",
                  "empirical": "normal"}.get(self.family, "profile-likelihood")
        if self.family == "water-year-coupled" and self.shape_estimator == "moment":
            method = "conditional-on-moment-shapes"
        return {"family": self.family, "rate": float(self.rate), "rate_interval": list(self.rate_interval),
                "rate_interval_method": method,
                "shapes": [float(k) for k in self.shapes],
                "shape_intervals": [list(pair) for pair in self.shape_intervals],
                "log_likelihood": float(self.log_likelihood),
                "poisson_log_likelihood": float(self.poisson_log_likelihood),
                "poisson_test": list(self.poisson_test), "years": int(self.years), "confidence": float(self.confidence),
                "record_counts_sha256": self.record_counts_sha256, "dispersion": self.dispersion.tolist(),
                "shape_estimator": self.shape_estimator, "fingerprint": self.fingerprint(),
                "model": self.model.provenance()}


def _class_inputs(year_class_counts: Any, class_masses: Any) -> tuple[np.ndarray, np.ndarray]:
    """Return validated counts ``(n_W, K)`` (a 1-D input is one class) and masses ``(K,)``."""
    raw = np.asarray(year_class_counts)
    counts = _int_counts(raw[:, None] if raw.ndim == 1 else raw, "year_class_counts", 2)
    masses = np.asarray(class_masses, dtype=np.float64).ravel()
    if masses.size != counts.shape[1] or not bool(np.all(np.isfinite(masses) & (masses > 0.0))) \
            or float(masses.sum()) > 1.0 + 1e-12:
        raise ValueError("class_masses must give one positive per-event mass per class, summing to at most 1.")
    return counts, masses


def _coupled_log_likelihood(counts: np.ndarray, masses: np.ndarray, rate: float, shapes: Sequence[float]) -> float:
    """Return the independent-class NB log likelihood ``prod_t prod_c NB(n_tc; lambda S_c, k_c)``."""
    return float(sum(np.sum(_negative_binomial_log_pmf(counts[:, c], rate * masses[c], shapes[c]))
                     for c in range(masses.size)))


def fit_arrival_model(year_class_counts: Any, class_masses: Any, family: str = "poisson", *,
                      water_years: Sequence[int] | None = None, boundaries: Sequence[float] | None = None,
                      reference_scale: str = "", confidence: float = 0.95,
                      shape_estimator: str = "maximum-likelihood", activity: str = "gamma") -> ArrivalFit:
    """Fit ``lambda`` jointly with a family's count parameters from per-water-year class counts.

    The expected count of class ``c`` in a year is ``lambda S_c`` (``S_c`` the model's per-event mass of the class at
    the reference scale). Poisson: ``lambda = sum N / (n_W sum S)`` (the total is sufficient) with the Garwood
    interval. Negative binomial (iid marks, one frailty): the per-year totals are ``NB(lambda sum S, k)``; the
    classes given the total are multinomial and carry no information. Binomial: the totals are ``Binomial(n,
    lambda sum S / n)``, profiled over integer ``n >= max`` for the point estimate only. Its likelihood
    interval conditions on those fitted trials. Empirical: the totals' mean, with the record kept as
    the law (the classes must cover the whole event population, ``sum S = 1``). Water-year-coupled: independent
    ``NB(n_tc; lambda S_c, k_c)`` per class. The coupled rate limits profile the class shapes under
    maximum likelihood or hold the moment estimates fixed. Each class shape interval holds the rate
    fixed. The coupled Poisson boundary test uses a chi-bar-square mixture across the class shapes.

    Parameters
    ----------
    year_class_counts : array_like
        The record's counts per water year and class, shape ``(n_W, K)`` (``year_class_counts``); zero years
        included.
    class_masses : array_like
        The per-event masses ``S_c`` of the classes under the model's mark law, shape ``(K,)``.
    family : str, default "poisson"
        One of ``ARRIVAL_FAMILIES``.
    water_years : sequence of int, optional
        The record water years of the rows (required for the coupled family).
    boundaries : sequence of float, optional
        The class lower boundaries (required for the coupled family).
    reference_scale : str, default ""
        The reference scale of the classes, recorded.
    confidence : float, default 0.95
        The interval level.
    shape_estimator : {"maximum-likelihood", "moment"}, default "maximum-likelihood"
        The coupled class shapes: the per-class NB maximum likelihood, or the moment estimator ``mean^2 / (var -
        mean)`` under which the synthetic class counts reproduce the record mean and variance exactly.
    activity : {"gamma", "posterior-mean"}, default "gamma"
        The coupled model's activity mode.

    Returns
    -------
    ArrivalFit
        The fit.

    Raises
    ------
    ValueError
        For an unknown family or estimator, inconsistent inputs, or an empirical fit whose classes do not cover the
        event population.
    """
    counts, masses = _class_inputs(year_class_counts, class_masses)
    if family not in ARRIVAL_FAMILIES:
        raise ValueError(f"family must be one of {ARRIVAL_FAMILIES}; got {family!r}.")
    if shape_estimator not in ("maximum-likelihood", "moment"):
        raise ValueError(f"shape_estimator must be 'maximum-likelihood' or 'moment'; got {shape_estimator!r}.")
    conf = float(confidence)
    if not 0.0 < conf < 1.0:
        raise ValueError(f"confidence must lie in (0, 1); got {confidence!r}.")
    years = counts.shape[0]
    totals = counts.sum(axis=1)
    total_mass = float(masses.sum())
    mean_total = float(totals.mean())
    rate_hat = mean_total / total_mass
    poisson_ll = float(np.sum(_negative_binomial_log_pmf(totals, mean_total, math.inf)))
    with np.errstate(divide="ignore", invalid="ignore"):
        dispersion = np.where(counts.mean(axis=0) > 0, counts.var(axis=0) / counts.mean(axis=0), math.nan)
    sha = _sha256_int64(counts)
    common = {"years": years, "confidence": conf, "record_counts_sha256": sha, "dispersion": dispersion,
              "shape_estimator": shape_estimator}
    if rate_hat <= 0.0:
        raise ValueError("The record holds no counted storm; the rate cannot be fitted.")
    if family == "poisson":
        n_total = int(totals.sum())
        alpha = 1.0 - conf
        low = 0.5 * float(ChiSquared(2 * n_total).inverse_cdf(alpha / 2.0)) if n_total > 0 else 0.0
        high = 0.5 * float(ChiSquared(2 * n_total + 2).inverse_cdf(1.0 - alpha / 2.0))
        scale = years * total_mass
        return ArrivalFit(family, PoissonArrivals(rate_hat), rate_hat, (low / scale, high / scale),
                          np.zeros(0), (), poisson_ll, poisson_ll, (math.nan, math.nan), **common)
    if family == "negative-binomial":
        k_hat, ll = _nb_profile_shape(totals, mean_total)

        def profile_rate(rate: float) -> float:
            return _nb_profile_shape_at(totals, rate * total_mass)

        rate_interval = _profile_interval(profile_rate, rate_hat, conf)
        shape_interval = _shape_interval(lambda k: float(np.sum(_negative_binomial_log_pmf(totals, mean_total, k))),
                                         k_hat, ll, conf)
        statistic = 2.0 * (ll - poisson_ll)
        return ArrivalFit(family, NegativeBinomialArrivals(rate_hat, k_hat), rate_hat, rate_interval,
                          np.array([k_hat]), (shape_interval,), ll, poisson_ll, (statistic, _half_chi2_p(statistic)),
                          **common)
    if family == "binomial":
        n_hat, ll = _binomial_profile_trials(totals)
        model_trials = n_hat

        def binomial_rate(rate: float) -> float:
            mean = rate * total_mass
            if math.isinf(model_trials):
                return float(np.sum(_negative_binomial_log_pmf(totals, mean, math.inf)))
            return float(np.sum(_binomial_log_pmf(totals, int(model_trials), min(mean / model_trials, 1.0))))

        upper = None if math.isinf(n_hat) else n_hat / total_mass
        rate_interval = _profile_interval(binomial_rate, rate_hat, conf, upper=upper)
        statistic = 2.0 * (ll - poisson_ll)
        if rate_hat > n_hat:
            raise ValueError(f"The binomial fit is infeasible: the class totals take {n_hat!r} trials, below the "
                             f"implied mean of every event {rate_hat!r} (the classes cover {total_mass!r} of it).")
        return ArrivalFit(family, BinomialArrivals(rate_hat, n_hat), rate_hat, rate_interval, np.array([n_hat]),
                          ((n_hat, n_hat),), ll, poisson_ll, (statistic, math.nan), **common)
    if family == "empirical":
        if abs(total_mass - 1.0) > 1e-12:
            raise ValueError(f"The empirical comparator resamples counts of the model's whole event population (the "
                             f"catalog's storms per water year); the classes cover {total_mass!r} of it.")
        z = float(standard_z(0.5 + conf / 2.0))
        half = z * float(totals.std(ddof=1)) / math.sqrt(years) if years > 1 else math.inf
        model = EmpiricalYearArrivals(rate_hat, totals)
        return ArrivalFit(family, model, rate_hat, (max(0.0, rate_hat - half), rate_hat + half), np.zeros(0), (),
                          model.count_log_likelihood(totals), poisson_ll, (math.nan, math.nan), **common)
    # water-year-coupled
    if water_years is None or boundaries is None:
        raise ValueError("The water-year-coupled fit needs the record water years and the class boundaries.")
    k_classes = masses.size

    def class_shapes(rate: float) -> list[float]:
        if shape_estimator == "moment":
            return [_moment_shape(counts[:, c]) for c in range(k_classes)]
        return [_nb_profile_shape(counts[:, c], rate * masses[c])[0] for c in range(k_classes)]

    def profile(rate: float) -> float:
        return _coupled_log_likelihood(counts, masses, rate, class_shapes(rate))

    fixed = class_shapes(rate_hat) if shape_estimator == "moment" else None

    def objective(z: float) -> float:
        rate = math.exp(z)
        return -(profile(rate) if fixed is None else _coupled_log_likelihood(counts, masses, rate, fixed))

    # The free class shapes flatten the profile, so its maximum can lie far from the Poisson estimate: the bounded
    # window moves until the optimum is interior.
    low, high = math.log(rate_hat) - 2.0, math.log(rate_hat) + 2.0
    for _ in range(40):
        z = _bounded_minimum(objective, low, high, 1e-12)[0]
        if high - z <= 1e-6:
            low, high = z - 0.5, z + 2.0
        elif z - low <= 1e-6:
            low, high = z - 2.0, z + 0.5
        else:
            break
    else:
        raise ValueError("The water-year-coupled rate profile has no interior maximum: the class counts do not "
                         "identify the rate.")
    rate_fit = math.exp(z)
    shapes = np.array(class_shapes(rate_fit), dtype=np.float64)
    ll = _coupled_log_likelihood(counts, masses, rate_fit, shapes)
    poisson_classes = _coupled_log_likelihood(counts, masses, rate_hat, [math.inf] * k_classes)
    rate_interval = _profile_interval(profile if shape_estimator != "moment"
                                      else (lambda r: _coupled_log_likelihood(counts, masses, r, shapes)), rate_fit, conf)
    intervals = []
    for c in range(k_classes):
        mean_c = rate_fit * masses[c]
        ll_c = float(np.sum(_negative_binomial_log_pmf(counts[:, c], mean_c, shapes[c])))
        intervals.append(_shape_interval(lambda k, c=c, m=mean_c: float(np.sum(_negative_binomial_log_pmf(
            counts[:, c], m, k))), float(shapes[c]), ll_c, conf))
    statistic = 2.0 * (ll - poisson_classes)
    model = WaterYearCoupledArrivals(rate_fit, boundaries, masses, counts, water_years, shapes,
                                     reference_scale=reference_scale, activity=activity)
    return ArrivalFit(family, model, rate_fit, rate_interval, shapes, tuple(intervals), ll, poisson_classes,
                      (statistic, _chi_bar_p(statistic, k_classes)), **common)


def _chi_bar_p(statistic: float, boundaries: int) -> float:
    """Return the p-value of ``boundaries`` independent boundary parameters: ``sum_j C(K, j) 2^-K chi2_j``."""
    if statistic <= 0.0:
        return 1.0
    return float(sum(math.comb(boundaries, j) * float(ChiSquared(j).ccdf(statistic))
                     for j in range(1, boundaries + 1)) / 2.0 ** boundaries)


def _nb_profile_shape_at(counts: np.ndarray, mean: float) -> float:
    """Return the NB log likelihood at a mean, maximized over the shape."""
    poisson = float(np.sum(_negative_binomial_log_pmf(counts, mean, math.inf)))
    _, minimum = _bounded_minimum(lambda z: -float(np.sum(_negative_binomial_log_pmf(counts, mean, math.exp(z)))),
                                  -12.0, 25.0, 1e-10)
    return max(poisson, -minimum)


def _shape_interval(log_likelihood: Any, estimate: float, best: float, confidence: float) -> tuple[float, float]:
    """Return the profile interval of a shape on the log scale (upper inf when the Poisson boundary is inside)."""
    drop = 0.5 * float(ChiSquared(1).inverse_cdf(confidence))

    def gap(z: float) -> float:
        return best - log_likelihood(math.exp(z)) - drop

    z_hat = 25.0 if math.isinf(estimate) else math.log(estimate)
    low = 0.0
    z = z_hat
    while z > -12.0:
        nz = z - 0.25
        if gap(nz) > 0.0:
            low = math.exp(brent_solve(gap, nz, z, tolerance=2e-12, max_iterations=100))
            break
        z = nz
    if best - log_likelihood(math.inf) <= drop:
        return low, math.inf
    z = z_hat
    while z < 25.0:
        nz = z + 0.25
        if gap(nz) > 0.0:
            return low, math.exp(brent_solve(gap, z, nz, tolerance=2e-12, max_iterations=100))
        z = nz
    return low, math.inf


def _binomial_profile_trials(totals: np.ndarray) -> tuple[float, float]:
    """Return the profile MLE of the binomial trials (inf when not underdispersed) and its log likelihood."""
    mean = float(totals.mean())
    var = float(totals.var())
    poisson = float(np.sum(_negative_binomial_log_pmf(totals, mean, math.inf)))
    if var >= mean:
        return math.inf, poisson
    start = max(int(totals.max()), int(math.ceil(mean)))
    guess = mean * mean / (mean - var)
    stop = int(max(start + 1000, 20.0 * guess))
    trials = np.arange(start, stop + 1, dtype=np.int64)
    values = np.array([float(np.sum(_binomial_log_pmf(totals, int(n), mean / n))) for n in trials.tolist()])
    best = int(np.argmax(values))
    if values[best] <= poisson:
        return math.inf, poisson
    return float(trials[best]), float(values[best])


ARRIVAL_BOOTSTRAP_STREAM = "ArrivalFit:Bootstrap"
"""The PCG64 stream (``stochastics.random.generator``) of ``bootstrap_arrival_fits``' year draws."""

IID_MARK_TEST_STREAM = "ArrivalFit:IidMarkTest"
"""The PCG64 stream (``stochastics.random.generator``) of ``iid_mark_test``'s parametric bootstrap."""


@dataclass(frozen=True, eq=False)
class ArrivalBootstrap:
    """The year-block bootstrap of an arrival fit: ``(lambda, k)`` refitted per replicate (the full uncertainty).

    Parameters
    ----------
    family : str
        The family.
    rates : numpy.ndarray
        The replicate rates.
    shapes : numpy.ndarray
        The replicate shapes, shape ``(B, K)`` (empty columns for Poisson and empirical).
    seed : int
        The bootstrap's master seed.
    uncertainty : str, default "full"
        ``"full"``: every replicate refits the count parameters; a frozen model is ``"conditional"``.
    stream : str, default ``ARRIVAL_BOOTSTRAP_STREAM``
        The PCG64 stream of the year draws (``stochastics.random.generator``).
    """

    family: str
    rates: np.ndarray
    shapes: np.ndarray
    seed: int
    uncertainty: str = "full"
    stream: str = ARRIVAL_BOOTSTRAP_STREAM


def bootstrap_arrival_fits(year_class_counts: Any, class_masses: Any, family: str = "poisson", *,
                           replicates: int = 999, seed: int = 0, **options: Any) -> ArrivalBootstrap:
    """Refit an arrival model on year-block bootstrap replicates (whole water years, their class counts jointly).

    Parameters
    ----------
    year_class_counts : array_like
        The counts per water year and class, shape ``(n_W, K)``.
    class_masses : array_like
        The per-event class masses.
    family : str, default "poisson"
        The family.
    replicates : int, default 999
        The replicate count.
    seed : int, default 0
        The non-negative master seed of the year draws, the PCG64 stream ``ARRIVAL_BOOTSTRAP_STREAM``
        (``stochastics.random.generator``); the result records both.
    **options
        Further ``fit_arrival_model`` options (the water years are resampled with their rows).

    Returns
    -------
    ArrivalBootstrap
        The replicate estimates.
    """
    counts, masses = _class_inputs(year_class_counts, class_masses)
    rng = generator(int(seed), ARRIVAL_BOOTSTRAP_STREAM)
    water = options.pop("water_years", None)
    rates = np.zeros(int(replicates))
    shapes: list[np.ndarray] = []
    for b in range(int(replicates)):
        rows = rng.integers(0, counts.shape[0], counts.shape[0])
        resampled = counts[rows]
        if resampled.sum() == 0:
            rates[b] = 0.0
            shapes.append(np.full(masses.size if family == "water-year-coupled" else 1, math.inf))
            continue
        years = np.arange(counts.shape[0]) if water is not None else None
        fit = fit_arrival_model(resampled, masses, family, water_years=years, **options)
        rates[b] = fit.rate
        shapes.append(fit.shapes)
    width = max((s.size for s in shapes), default=0)
    matrix = np.array([np.pad(s, (0, width - s.size), constant_values=math.nan) for s in shapes]) if width else \
        np.zeros((int(replicates), 0))
    return ArrivalBootstrap(family, rates, matrix, int(seed), stream=ARRIVAL_BOOTSTRAP_STREAM)


def iid_mark_test(year_class_counts: Any, class_masses: Any, *, replicates: int = 999, seed: int = 0) -> dict[str, Any]:
    """Test the iid-mark (shared-frailty) hypothesis: disjoint classes share one frailty CV^2.

    Under iid marks every class count is mixed Poisson with the same frailty, so the dispersion index falls toward
    1 with depth and the classes' ``CV^2 = (var - mean) / mean^2`` agree. The statistic is the likelihood ratio of
    class-specific NB shapes against one common shape (independent-class likelihoods, shared ``lambda``), calibrated
    by a parametric bootstrap from the fitted shared-frailty null (one Gamma frailty per year, class counts
    Poisson given it).

    Parameters
    ----------
    year_class_counts : array_like
        The counts per water year and disjoint class, shape ``(n_W, K)``, ``K >= 2``.
    class_masses : array_like
        The per-event class masses.
    replicates : int, default 999
        The bootstrap replicate count.
    seed : int, default 0
        The non-negative master seed of the bootstrap, the PCG64 stream ``IID_MARK_TEST_STREAM``
        (``stochastics.random.generator``).

    Returns
    -------
    dict
        ``statistic``, ``p_value`` (bootstrap), ``asymptotic_p_value`` (``chi2_{K-1}``), the class ``cv2``, the
        null's common shape, and the draws' ``generator``, ``seed`` and ``stream``.
    """
    counts, masses = _class_inputs(year_class_counts, class_masses)
    if masses.size < 2:
        raise ValueError("The iid-mark test needs at least two disjoint classes.")

    def statistic(sample: np.ndarray) -> tuple[float, float, float]:
        rate = float(sample.sum()) / (sample.shape[0] * float(masses.sum()))
        if rate <= 0.0:
            return 0.0, rate, math.inf
        free = sum(_nb_profile_shape(sample[:, c], rate * masses[c])[1] for c in range(masses.size))
        _, minimum = _bounded_minimum(
            lambda z: -_coupled_log_likelihood(sample, masses, rate, [math.exp(z)] * masses.size), -12.0, 25.0, 1e-10)
        tied = max(-minimum, _coupled_log_likelihood(sample, masses, rate, [math.inf] * masses.size))
        totals = sample.sum(axis=1)
        k_null = _nb_profile_shape(totals, float(totals.mean()))[0]
        return max(0.0, 2.0 * (free - tied)), rate, k_null

    observed, rate, k_null = statistic(counts)
    rng = generator(int(seed), IID_MARK_TEST_STREAM)
    exceed = 0
    for _ in range(int(replicates)):
        frailty = (np.ones(counts.shape[0]) if math.isinf(k_null)
                   else rng.gamma(k_null, 1.0 / k_null, counts.shape[0]))
        sample = rng.poisson(rate * frailty[:, None] * masses[None, :])
        if statistic(sample)[0] >= observed:
            exceed += 1
    means = counts.mean(axis=0)
    with np.errstate(divide="ignore", invalid="ignore"):
        cv2 = np.where(means > 0, (counts.var(axis=0) - means) / means ** 2, math.nan)
    return {"statistic": observed, "p_value": (1.0 + exceed) / (1.0 + int(replicates)),
            "asymptotic_p_value": float(ChiSquared(masses.size - 1).ccdf(observed)), "cv2": cv2.tolist(),
            "null_shape": k_null, "replicates": int(replicates), "generator": "PCG64", "seed": int(seed),
            "stream": IID_MARK_TEST_STREAM}
