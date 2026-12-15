"""Regional frequency analysis of a region of sites by L-moments, with correlated sites.

Hosking and Wallis (1997), *Regional Frequency Analysis: An Approach Based on L-Moments*, chapters 3 to 6. A site is
one basin placement and its sample is the placement's annual-maximum series (``(sites, years)``, NaN where a year is
missing). Each statistic is the book's, with one extension: placements overlap and neighbour each other, so their
series are correlated, and the simulated regions behind ``H`` and ``Z`` draw correlated sites.

- ``site_ratios`` holds each site's record length, mean and L-moment ratios. The sample L-moments are RMC.Numerics'
  ``Statistics.LinearMoments`` (``pynumerics.statistics.linear_moments``), the unbiased probability-weighted moments of
  the book's section 2.4; a site with fewer than four years has NaN ratios, as Numerics returns.
- ``regional_ratios`` is the record-length-weighted regional L-CV, L-skewness and L-kurtosis (equation 4.3).
- ``discordancy`` is ``D_i`` of section 3.2.3 over the sites' (L-CV, t3, t4) (RMC.Numerics
  ``RegionalData.Discordancy``), and ``discordancy_critical`` the 10% critical value of Table 3.1
  (``RegionalData.DiscordancyCriticalValue``).
- ``regional_test`` is the heterogeneity measures ``H1``, ``H2`` and ``H3`` (section 4.3.3) and the goodness-of-fit
  measure ``Z`` (section 5.2.3) from one set of simulated regions; independent sites are simulated by RMC.Numerics
  ``RegionalHomogeneityTest``.
- ``growth_curve`` is the regional growth curve (section 6.2): the quantiles over the index flood (the mean) of a
  distribution fitted to ``(1, L-CV, t3)`` (``RegionalGrowthCurve``).
- ``growth_bounds`` is the accuracy of that curve by simulation (section 6.4): regions with the sites' record lengths and
  correlation are drawn from the fitted distribution, the regional algorithm is run on each, and the bounds are the
  estimate divided by the quantiles of the simulated ratio of estimate to truth. With ``freedom`` the sites are joined
  by a t copula in place of the Gaussian one: ``rank_correlation`` gives its correlation from Kendall's tau and
  ``copula_freedom`` its degrees of freedom by pairwise likelihood (Demarta and McNeil 2005).

The simulations. A four-parameter kappa is fitted to ``(1, L-CV^R, t3^R, t4^R)`` (Numerics ``KappaFour``, Hosking's
``PELKAP``). Where the fit fails, the region is simulated from the generalized logistic fitted to ``(1, L-CV^R, t3^R)``,
the kappa with ``h = -1``, as Hosking's ``REGTST`` does for every ``PELKAP`` failure: the regional (t3, t4) above the
GLO line, the case the book names, or an iteration that does not converge.

With ``correlated``, each simulated region keeps every site's own years: one draw per calendar year across the sites,
kept at the site-years the record holds, from a Gaussian copula of the sites, ``u = Phi(z)`` with ``z`` drawn from
RMC.Numerics ``MultivariateNormal`` with the sites' ``latent_correlation``. Simulation ``m`` takes the seed
``derive_seed(seed, "region.homogeneity/m")`` (``stochastics.random``): strictly positive, as Numerics needs (it seeds
non-positive values from the clock). A simulation whose generator would give a uniform of exactly zero is drawn from
the next seed in its place (``_simulation_seed``). Without ``correlated``, the sites are independent and RMC.Numerics
``RegionalHomogeneityTest`` simulates the region, Hosking's ``REGTST``: each site draws its record length from the
parent, simulation ``m`` seeded by the ``m``-th integer of a Mersenne Twister seeded with
``derive_seed(seed, "region.homogeneity")``, in parallel with results that do not depend on the thread count. Either
way a run of 100 simulations is the first 100 of a run of 500.

Positive correlation between sites narrows the spread of their L-CVs, so a correlated region simulated as independent
sites reads more homogeneous than it is: ``H1`` falls below zero (section 4.3.3). The correlated simulation removes
that bias.

The bias of the regional L-kurtosis, ``B4``, is the mean over simulated regions of their regional t4 less the parent's
``tau4``. Where the kappa fits, the parent's ``tau4`` is the observed ``t4^R`` and ``B4`` is the book's equation 5.4.
Where the GLO stands in, its ``tau4`` lies below ``t4^R``, and measuring from ``t4^R`` would count the misfit of the
stand-in as estimator bias, so ``B4`` is measured from the GLO's own ``tau4``.

The correlated simulation, and ``H`` and ``Z`` from it, are not in RMC.Numerics, so they are computed here; every
L-moment, distribution fit, quantile, normal score, Kendall's tau, Student t quantile, positive-definite repair and
random draw is Numerics'. The one exception is the Pearson correlation of the normal scores: Numerics'
``Correlation.Pearson`` has no pairwise-complete form, so the pairwise-complete moment sums are formed here with NumPy.

The t copula. A Gaussian copula has no tail dependence: however strongly two sites are correlated, their largest
values coincide no more often than their middling ones. Annual maxima of neighbouring storm footprints share large
storms and wet years, and a region simulated without that reads more accurate than it is. The t copula of Demarta
and McNeil (2005) divides each year's normal vector by one shared ``sqrt(chi2_nu / nu)``, so a year is large or small
at every site together; ``nu = inf`` is the Gaussian copula. Its correlation is ``sin(pi tau / 2)`` of each pair's
Kendall's tau, which holds for every ``nu`` (their equation for elliptical copulas), and ``nu`` maximizes the sum over
site pairs of the bivariate t-copula log likelihood (a composite likelihood) over the fixed grid ``COPULA_FREEDOMS``.
The pairs are used, not the joint density of all sites: with as many sites as years the joint likelihood reads a
small ``nu`` in data that are Gaussian.
"""

from __future__ import annotations

import math
import operator
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from pynumerics.distributions import create_distribution, standard_cdf, StudentT, UnivariateDistribution
from pynumerics.multivariate import MultivariateNormal, MultivariateStudentT
from pynumerics.regional import RegionalData, RegionalGrowthCurve, RegionalHomogeneityTest
from pynumerics.special import log_gamma
from pynumerics.statistics import column_linear_moments, kendalls_tau, linear_moments
from pynumerics.linalg import EigenValueDecomposition, make_symmetric_positive_definite
from pynumerics.errors import net_errors
from stochastics._normal_scores import normal_scores
from stochastics.random import _zero_uniform, derive_seed

__all__ = [
    "COPULA_FREEDOMS",
    "DISCORDANCY_CRITICAL",
    "DISTRIBUTIONS",
    "GrowthBounds",
    "MINIMUM_PAIR_YEARS",
    "MINIMUM_SITE_YEARS",
    "PAIR_CORRELATION_LIMIT",
    "RegionalTest",
    "SPECTRAL_FLOOR",
    "SiteRatios",
    "UNIFORM_FLOOR",
    "copula_freedom",
    "discordancy",
    "discordancy_critical",
    "distance_correlation",
    "growth_bounds",
    "growth_curve",
    "latent_correlation",
    "nested_null",
    "rank_correlation",
    "regional_ratios",
    "regional_test",
    "shrunk_correlation",
    "site_ratios",
]

SPECTRAL_FLOOR = 1e-6
"""The smallest eigenvalue a smoothed correlation matrix is left with."""

DISTRIBUTIONS: dict[str, str] = {
    "GLO": "GeneralizedLogistic",
    "GEV": "GeneralizedExtremeValue",
    "GNO": "GeneralizedNormal",
    "PE3": "PearsonTypeIII",
    "GPA": "GeneralizedPareto",
}
"""Hosking and Wallis's three-parameter distributions, by their abbreviation, to the Numerics family name."""

DISCORDANCY_CRITICAL: dict[int, float] = {
    5: 1.3330, 6: 1.6481, 7: 1.9166, 8: 2.1401, 9: 2.3287, 10: 2.4906, 11: 2.6321, 12: 2.7573, 13: 2.8694, 14: 2.9709,
}
"""Hosking and Wallis's Table 3.1 to four decimals, as ``RegionalData.DiscordancyCriticalValue`` gives it at 10%: the
critical discordancy by number of sites; 3 below 5 sites and from 15 sites on."""

MINIMUM_SITE_YEARS = 4
"""The fewest years that give a site its L-kurtosis (Numerics returns NaN below)."""

MINIMUM_PAIR_YEARS = 10
"""The fewest shared years that give a pair of sites a correlation; a pair with fewer is taken as independent."""

COPULA_FREEDOMS = (2.0, 3.0, 4.0, 5.0, 6.0, 8.0, 10.0, 15.0, 20.0, 30.0, 50.0, 100.0, math.inf)
"""The degrees of freedom ``copula_freedom`` chooses among; ``inf`` is the Gaussian copula."""

PAIR_CORRELATION_LIMIT = 0.98
"""The largest pair correlation, in size, the pairwise copula likelihood is evaluated at."""

UNIFORM_FLOOR = 1e-12
"""The distance from 0 and 1 a t-copula draw is kept at before the parent's quantile function reads it."""

_ON_UNFITTED = ("raise", "drop")
"""What ``regional_test`` does with a candidate that cannot be fitted."""

_STREAM = "region.homogeneity"
"""The stream name the simulation seeds derive from."""


def _simulation_seed(seed: int, stream: str, m: int, outputs: int) -> int:
    """Return the seed of simulation ``m``: ``derive_seed(seed, f"{stream}/{m}")``, or the next one without a zero uniform.

    A seed whose first ``outputs`` uniforms hold a zero (``_zero_uniform``; one output in ``GENERATOR_OUTPUTS`` is) gives
    way to ``derive_seed(seed, f"{stream}/{m}/again")``, and so on. Every other simulation keeps the seed it had.
    """
    name = f"{stream}/{m}"
    while True:
        drawn = derive_seed(seed, name)
        if not _zero_uniform(drawn, outputs):
            return drawn
        name += "/again"


def _row_lmoments(rows: np.ndarray) -> np.ndarray:
    """Return ``linear_moments`` of every row of ``rows``, ``(rows, 4)``: the bits of one call a row, in one crossing.

    The rows cross to the runtime once, as the columns of ``pynumerics.statistics.column_linear_moments``, whose every
    column is bitwise ``linear_moments`` of its finite entries; only the crossings are saved, which are most of the cost
    of a short row. That call sets a value that is not finite aside, where ``linear_moments`` does not, so a row
    holding one is read by ``linear_moments`` itself: the result is that of one call a row whatever the rows hold.
    """
    count, length = rows.shape
    if not count or not length:
        return np.array([linear_moments(row) for row in rows], dtype=np.float64).reshape(count, 4)
    moments, excluded = column_linear_moments(np.asarray(rows, dtype=np.float64).T)
    out = np.ascontiguousarray(np.asarray(moments, dtype=np.float64).T)
    for index in np.flatnonzero(np.asarray(excluded)):
        out[index] = linear_moments(rows[index])
    return out


@dataclass(frozen=True)
class SiteRatios:
    """Each site's record length, mean and sample L-moment ratios.

    Parameters
    ----------
    n : numpy.ndarray
        The years each site holds (its finite values), integers.
    l1 : numpy.ndarray
        The sample mean (the first L-moment).
    l_cv : numpy.ndarray
        The sample L-CV, ``l2 / l1``.
    t3 : numpy.ndarray
        The sample L-skewness.
    t4 : numpy.ndarray
        The sample L-kurtosis.

    Notes
    -----
    A site with fewer than ``MINIMUM_SITE_YEARS`` years, or a non-positive mean, has NaN ratios.
    """

    n: np.ndarray
    l1: np.ndarray
    l_cv: np.ndarray
    t3: np.ndarray
    t4: np.ndarray

    @property
    def usable(self) -> np.ndarray:
        """Whether each site has finite ratios and enters the regional statistics."""
        return np.isfinite(self.l_cv) & np.isfinite(self.t3) & np.isfinite(self.t4)


@dataclass(frozen=True)
class RegionalTest:
    """Hosking and Wallis's heterogeneity and goodness-of-fit measures of one region.

    Parameters
    ----------
    h1 : float
        The heterogeneity measure from the weighted standard deviation of the sites' L-CV (``V1``).
    h2 : float
        The heterogeneity measure from the sites' weighted distance from the regional (L-CV, t3) (``V2``).
    h3 : float
        The heterogeneity measure from the sites' weighted distance from the regional (t3, t4) (``V3``).
    v1 : float
        The observed ``V1``.
    v2 : float
        The observed ``V2``.
    v3 : float
        The observed ``V3``.
    z : dict of str to float
        ``Z^DIST`` of each candidate distribution, by abbreviation, in the order asked.
    regional : tuple of float
        The record-length-weighted regional ``(L-CV, t3, t4)``.
    kappa : tuple of float
        The simulated parent ``(xi, alpha, k, h)`` in Hosking's kappa parameters; the GLO stand-in has ``h = -1``.
    fallback : str
        ``"kappa"`` when the kappa fitted the regional ratios, ``"glo"`` when the GLO stood in.
    simulations : int
        The number of simulated regions.
    correlated : bool
        Whether the simulated sites were correlated (a Gaussian copula of ``latent_correlation``).
    discordancy : numpy.ndarray
        Each site's discordancy ``D_i``, NaN for a site without finite ratios.
    unfitted : tuple of str, default ()
        The candidates asked for that could not be fitted to the regional ratios and have no ``Z``
        (``on_unfitted="drop"`` only).
    correlation : numpy.ndarray or None, default None
        The sites' ``latent_correlation`` the correlated simulation used; None for independent sites.

    Notes
    -----
    Hosking and Wallis call a region acceptably homogeneous for ``H < 1``, possibly heterogeneous for ``1 <= H < 2``
    and definitely heterogeneous for ``H >= 2``, and accept a distribution for ``|Z| <= 1.64``.
    """

    h1: float
    h2: float
    h3: float
    v1: float
    v2: float
    v3: float
    z: dict[str, float]
    regional: tuple[float, float, float]
    kappa: tuple[float, float, float, float]
    fallback: str
    simulations: int
    correlated: bool
    discordancy: np.ndarray
    unfitted: tuple[str, ...] = ()
    correlation: np.ndarray | None = None

    def simulation_parent(self) -> UnivariateDistribution:
        """Return the distribution the test simulated its regions from.

        Returns
        -------
        UnivariateDistribution
            The Numerics ``KappaFour`` with ``kappa``, or, when the GLO stood in (``fallback == "glo"``), the
            ``GeneralizedLogistic`` with ``kappa[:3]``.
        """
        with net_errors():
            if self.fallback == "glo":
                return create_distribution(DISTRIBUTIONS["GLO"], list(self.kappa[:3]))
            return create_distribution("KappaFour", list(self.kappa))

    def acceptable_distributions(self, critical_value: float = 1.64) -> tuple[str, ...]:
        """Return the candidates with ``|Z|`` at most ``critical_value``, smallest ``|Z|`` first.

        The rule of RMC.Numerics ``RegionalHomogeneityTest.AcceptableDistributions``, applied to this test's ``Z``
        (which the correlated simulation computes here), with ties kept in the order asked.

        Parameters
        ----------
        critical_value : float, optional
            The largest acceptable ``|Z|``, positive and finite; 1.64 is the 10% level.

        Returns
        -------
        tuple of str
            The accepted abbreviations, best fit first.

        Raises
        ------
        ValueError
            If ``critical_value`` is not positive and finite.
        """
        critical = float(critical_value)
        if not np.isfinite(critical) or critical <= 0.0:
            raise ValueError(f"critical_value must be positive and finite; got {critical_value!r}.")
        accepted = [name for name, value in self.z.items() if abs(value) <= critical]
        return tuple(sorted(accepted, key=lambda name: abs(self.z[name])))


@dataclass(frozen=True)
class GrowthBounds:
    """A regional growth curve with its simulated accuracy (Hosking and Wallis, section 6.4).

    Parameters
    ----------
    aeps : numpy.ndarray
        The annual exceedance probabilities.
    growth : numpy.ndarray
        The growth factors fitted to the region's ratios.
    lower, upper : numpy.ndarray
        The bounds at ``level``: the growth factors over the upper and lower quantiles of the simulated ratio of estimate
        to truth.
    rmse : numpy.ndarray
        The relative root-mean-square error of the simulated estimates.
    bias : numpy.ndarray
        Their mean relative error.
    level : float
        The bounds' level.
    regional : tuple of float
        The region's ``(L-CV, t3, t4)``.
    sites : int
        The sites simulated.
    simulations : int
        The simulated regions.
    freedom : float
        The degrees of freedom of the copula joining the sites; ``inf`` is the Gaussian copula.
    """

    aeps: np.ndarray
    growth: np.ndarray
    lower: np.ndarray
    upper: np.ndarray
    rmse: np.ndarray
    bias: np.ndarray
    level: float
    regional: tuple[float, float, float]
    sites: int
    simulations: int
    freedom: float = math.inf


def _samples(samples: Any) -> np.ndarray:
    """Return the samples as a float ``(sites, years)`` array, refusing infinities."""
    values = np.asarray(samples, dtype=np.float64)
    if values.ndim != 2:
        raise ValueError(f"samples must be a (sites, years) array; got shape {values.shape}.")
    if np.isinf(values).any():
        raise ValueError("samples must be finite, with NaN where a year is missing.")
    return values


def site_ratios(samples: np.ndarray) -> SiteRatios:
    """Return each site's record length, mean and sample L-moment ratios.

    Parameters
    ----------
    samples : numpy.ndarray
        The sites' annual maxima, ``(sites, years)``, NaN where a year is missing.

    Returns
    -------
    SiteRatios
        The ratios, from RMC.Numerics ``Statistics.LinearMoments`` of each site's finite values.

    Raises
    ------
    ValueError
        If ``samples`` is not two-dimensional or holds an infinity.
    """
    values = _samples(samples)
    sites = values.shape[0]
    n = np.isfinite(values).sum(axis=1).astype(np.int64)
    moments = np.full((sites, 4), np.nan)
    with net_errors():
        for site in np.flatnonzero(n >= MINIMUM_SITE_YEARS):
            row = values[site]
            moments[site] = linear_moments(row[np.isfinite(row)])
    l1 = moments[:, 0]
    positive = l1 > 0.0
    with np.errstate(divide="ignore", invalid="ignore"):
        l_cv = np.where(positive, moments[:, 1] / l1, np.nan)
    return SiteRatios(n=n, l1=l1, l_cv=l_cv, t3=np.where(positive, moments[:, 2], np.nan),
                      t4=np.where(positive, moments[:, 3], np.nan))


def regional_ratios(ratios: SiteRatios) -> tuple[float, float, float]:
    """Return the record-length-weighted regional L-CV, L-skewness and L-kurtosis (equation 4.3).

    Parameters
    ----------
    ratios : SiteRatios
        The sites' ratios; sites without finite ratios are left out.

    Returns
    -------
    tuple of float
        ``(L-CV^R, t3^R, t4^R)``.

    Raises
    ------
    ValueError
        If no site has finite ratios.
    """
    usable = ratios.usable
    if not usable.any():
        raise ValueError("No site has finite L-moment ratios.")
    weights = ratios.n[usable].astype(np.float64)
    total = weights.sum()
    return (float((weights * ratios.l_cv[usable]).sum() / total), float((weights * ratios.t3[usable]).sum() / total),
            float((weights * ratios.t4[usable]).sum() / total))


def discordancy(ratios: SiteRatios) -> np.ndarray:
    """Return each site's discordancy ``D_i`` over (L-CV, t3, t4) (section 3.2.3).

    ``D_i = N / 3 (u_i - u_bar)' A^-1 (u_i - u_bar)`` with ``u_bar`` the unweighted mean of the ``N`` sites' ratio
    vectors and ``A`` their sum of squares and cross-products: RMC.Numerics ``RegionalData.Discordancy``, which
    inverts ``A`` by the sweeps of Hosking's ``DIST``. Three or fewer sites have ``D_i = 1``, and every ``D_i`` is NaN
    when a sweep meets a non-positive pivot (``A`` singular, or so near it that rounding makes a pivot non-positive).

    Parameters
    ----------
    ratios : SiteRatios
        The sites' ratios.

    Returns
    -------
    numpy.ndarray
        ``D_i`` by site, NaN for a site without finite ratios.
    """
    usable = ratios.usable
    out = np.full(usable.size, np.nan)
    if usable.any():
        out[usable] = _regional_data(ratios).discordancy()
    return out


def discordancy_critical(sites: int) -> float:
    """Return the critical discordancy for a region of ``sites`` sites (Table 3.1).

    Parameters
    ----------
    sites : int
        The number of sites, at least 1.

    Returns
    -------
    float
        1.3330 at 5 sites rising to 3 at 15 and more (``RegionalData.DiscordancyCriticalValue`` at 10%). Below 5 sites,
        3: ``D`` is at most ``(sites - 1) / 3`` there, so no site of so small a region is discordant.

    Raises
    ------
    ValueError
        If ``sites`` is below 1.
    """
    count = operator.index(sites)
    if count < 1:
        raise ValueError(f"sites must be at least 1; got {count}.")
    with net_errors():
        return RegionalData.discordancy_critical_value(count)


def _regional_data(ratios: SiteRatios) -> RegionalData:
    """Return the sites with finite ratios as a Numerics ``RegionalData``, in site order."""
    usable = ratios.usable
    with net_errors():
        return RegionalData([str(site) for site in np.flatnonzero(usable)], ratios.n[usable], ratios.l1[usable],
                            ratios.l_cv[usable], ratios.t3[usable], ratios.t4[usable])



def latent_correlation(samples: np.ndarray) -> np.ndarray:
    """Return the sites' correlation in normal scores over their common years, repaired to positive definite.

    Each site's values become normal scores, ``Phi^-1(rank / (n + 1))`` over its own years (Numerics
    ``Normal.StandardZ``); each pair's correlation is the Pearson correlation of the two sites' scores over the years
    both hold. A pair sharing fewer than ``MINIMUM_PAIR_YEARS`` years is taken as uncorrelated. The matrix is made
    positive definite by RMC.Numerics ``MatrixRegularization.MakeSymmetricPositiveDefinite`` (the smallest
    trace-scaled decade ridge Cholesky accepts; none when it accepts the matrix as it is) and rescaled to a unit
    diagonal. Sites outnumbering years give a singular matrix, which takes a ridge near ``1e-10``.

    Parameters
    ----------
    samples : numpy.ndarray
        The sites' annual maxima, ``(sites, years)``, NaN where a year is missing.

    Returns
    -------
    numpy.ndarray
        The ``(sites, sites)`` correlation matrix, symmetric with a unit diagonal, accepted by Numerics' Cholesky.

    Raises
    ------
    ValueError
        If ``samples`` is not two-dimensional or holds an infinity.
    """
    correlation, _, _ = _pair_correlations(_samples(samples))
    return _repaired(correlation)


def rank_correlation(samples: np.ndarray) -> np.ndarray:
    """Return the sites' copula correlation from Kendall's tau, ``sin(pi tau / 2)``, made positive definite.

    Each pair's tau is RMC.Numerics ``Statistics.KendallsTau`` (tau-b) over the years both sites hold. For a Gaussian or
    t copula, and any other elliptical one, the copula's correlation is ``sin(pi tau / 2)`` whatever the degrees of
    freedom (Demarta and McNeil 2005, their equation 9), which the correlation of normal scores is not. A pair sharing
    fewer than ``MINIMUM_PAIR_YEARS`` years, or with a constant series, is taken as uncorrelated. The matrix of pair
    values is not positive definite in general; its eigenvalues below ``SPECTRAL_FLOOR`` are raised to it (Rebonato and
    Jackel 1999) and the diagonal restored.

    Parameters
    ----------
    samples : numpy.ndarray
        The sites' annual maxima, ``(sites, years)``, NaN where a year is missing.

    Returns
    -------
    numpy.ndarray
        The ``(sites, sites)`` correlation matrix, symmetric with a unit diagonal, accepted by Numerics' Cholesky.

    Raises
    ------
    ValueError
        If ``samples`` is not two-dimensional or holds an infinity.

    References
    ----------
    Demarta, S., McNeil, A.J. (2005), The t copula and related copulas, International Statistical Review 73(1),
    111-129.
    """
    values = _samples(samples)
    present = np.isfinite(values)
    sites = values.shape[0]
    correlation = np.eye(sites)
    for i in range(sites):
        for j in range(i + 1, sites):
            both = present[i] & present[j]
            if int(both.sum()) < MINIMUM_PAIR_YEARS:
                continue
            with net_errors():
                tau = float(kendalls_tau(values[i, both], values[j, both]))
            if math.isfinite(tau):
                correlation[i, j] = correlation[j, i] = math.sin(0.5 * math.pi * min(1.0, max(-1.0, tau)))
    return _clipped(correlation)


def copula_freedom(samples: np.ndarray, correlation: np.ndarray | None = None, *,
                   freedoms: Sequence[float] = COPULA_FREEDOMS) -> float:
    """Return the degrees of freedom of the t copula joining the sites, by pairwise likelihood over a fixed grid.

    Each site's values become pseudo-observations ``u = r / (n + 1)``, ``r`` the stable ordinal rank among its own ``n``
    years. For each candidate ``nu`` the log density of the bivariate t copula with the pair's correlation,

    ``ln c = ln G((nu + 2) / 2) + ln G(nu / 2) - 2 ln G((nu + 1) / 2) - ln(1 - rho^2) / 2
    - (nu + 2) / 2 ln(1 + (q_i^2 - 2 rho q_i q_j + q_j^2) / (nu (1 - rho^2)))
    + (nu + 1) / 2 (ln(1 + q_i^2 / nu) + ln(1 + q_j^2 / nu))``, ``q = t_nu^-1(u)``,

    is summed over every pair of sites and the years both hold; ``nu = inf`` is the Gaussian copula's density at the
    normal scores. The ``nu`` with the largest sum is returned, the first of equals. The sum over pairs is a composite
    likelihood (Lindsay 1988; Varin, Reid and Firth 2011): its maximizer is consistent, and it uses only bivariate
    margins, which a record of a few dozen years can estimate when the joint density of all the sites cannot. Pair
    correlations are held within ``PAIR_CORRELATION_LIMIT`` of zero, so two nearly identical sites do not decide.

    Parameters
    ----------
    samples : numpy.ndarray
        The sites' annual maxima, ``(sites, years)``, NaN where a year is missing.
    correlation : numpy.ndarray, optional
        The copula's ``(sites, sites)`` correlation. Default ``rank_correlation`` of the samples.
    freedoms : sequence of float, optional
        The candidates, each above 0; ``inf`` stands for the Gaussian copula. Default ``COPULA_FREEDOMS``.

    Returns
    -------
    float
        The chosen degrees of freedom, ``inf`` for the Gaussian copula.

    Raises
    ------
    ValueError
        If ``samples`` is not two-dimensional or holds an infinity, ``correlation`` has another shape, a candidate is not
        above 0, or no pair of sites shares ``MINIMUM_PAIR_YEARS`` years.

    References
    ----------
    Demarta, S., McNeil, A.J. (2005), The t copula and related copulas, International Statistical Review 73(1),
    111-129.

    Lindsay, B.G. (1988), Composite likelihood methods, Contemporary Mathematics 80, 221-239.

    Varin, C., Reid, N., Firth, D. (2011), An overview of composite likelihood methods, Statistica Sinica 21, 5-42.
    """
    values = _samples(samples)
    sites = values.shape[0]
    candidates = [float(v) for v in freedoms]
    if not candidates or any(not v > 0.0 for v in candidates):
        raise ValueError(f"freedoms must be degrees of freedom above 0; got {tuple(freedoms)!r}.")
    if correlation is None:
        dependence = rank_correlation(values)
    else:
        dependence = np.asarray(correlation, dtype=np.float64)
        if dependence.shape != (sites, sites):
            raise ValueError(f"correlation must be ({sites}, {sites}); got {dependence.shape}.")
    present = np.isfinite(values)
    first, second = np.triu_indices(sites, 1)
    both = present[first] & present[second]
    use = both.sum(axis=1) >= MINIMUM_PAIR_YEARS
    if not use.any():
        raise ValueError(f"No pair of sites shares {MINIMUM_PAIR_YEARS} years; the copula's degrees of freedom cannot be estimated.")
    first, second, both = first[use], second[use], both[use]
    rho = np.clip(dependence[first, second], -PAIR_CORRELATION_LIMIT, PAIR_CORRELATION_LIMIT)[:, None]
    scores = normal_scores(values, ties="ordinal")
    with net_errors():
        uniform = np.where(present, np.asarray(standard_cdf(np.where(present, scores, 0.0)), dtype=np.float64), 0.5)
    best, chosen = -math.inf, candidates[0]
    for nu in candidates:
        if math.isinf(nu):
            q = np.where(present, scores, 0.0)
        else:
            with net_errors():
                q = np.asarray(StudentT(0.0, 1.0, nu).inverse_cdf(uniform), dtype=np.float64)
        qi, qj = q[first], q[second]
        quadratic = (qi * qi - 2.0 * rho * qi * qj + qj * qj) / (1.0 - rho * rho)
        if math.isinf(nu):
            density = -0.5 * np.log(1.0 - rho * rho) - 0.5 * (quadratic - qi * qi - qj * qj)
        else:
            with net_errors():
                constant = float(log_gamma(0.5 * (nu + 2.0))) + float(log_gamma(0.5 * nu)) - 2.0 * float(log_gamma(0.5 * (nu + 1.0)))
            density = (constant - 0.5 * np.log(1.0 - rho * rho) - 0.5 * (nu + 2.0) * np.log1p(quadratic / nu)
                       + 0.5 * (nu + 1.0) * (np.log1p(qi * qi / nu) + np.log1p(qj * qj / nu)))
        total = float(density[both].sum())
        if total > best:
            best, chosen = total, nu
    return chosen


def distance_correlation(samples: np.ndarray, x_km: np.ndarray, y_km: np.ndarray, bin_km: float) -> np.ndarray:
    """Return the sites' correlation in normal scores as a function of distance alone, repaired to positive definite.

    Each pair's correlation (as ``latent_correlation`` reads it) is replaced by the mean over the pairs whose distance
    falls in the same bin of width ``bin_km``. A pair's own correlation on a 45-year record carries noise of about 0.15,
    which a simulated region would inherit as dependence that is not there; the mean over a distance bin keeps the decay
    of correlation with distance and drops that noise. A bin holding no pair with enough common years reads zero.

    Parameters
    ----------
    samples : numpy.ndarray
        The sites' annual maxima, ``(sites, years)``, NaN where a year is missing.
    x_km, y_km : numpy.ndarray
        The sites' coordinates.
    bin_km : float
        The width of a distance bin, positive.

    Returns
    -------
    numpy.ndarray
        The ``(sites, sites)`` correlation matrix, symmetric with a unit diagonal, accepted by Numerics' Cholesky.

    Raises
    ------
    ValueError
        If ``samples`` is not two-dimensional or holds an infinity, the coordinates are not one per site, or ``bin_km``
        is not positive.
    """
    _, _, _, smooth = _by_distance(samples, x_km, y_km, bin_km)
    return _clipped(smooth)


def shrunk_correlation(samples: np.ndarray, x_km: np.ndarray, y_km: np.ndarray, bin_km: float) -> tuple[np.ndarray, float]:
    """Return the sites' correlation in normal scores shrunk toward its mean by distance, and the shrinkage intensity.

    With more sites than years the pair correlations are a matrix of rank below the number of years, so regions simulated
    from it vary together more than the sites do; their mean by distance (``distance_correlation``) drops that, and with
    it whatever dependence does not follow distance alone (the direction storms lie along). The estimate here is between
    the two, ``w T + (1 - w) R`` with ``R`` the pair correlations and ``T`` their mean by distance, at the intensity that
    minimizes the expected squared error of the entries (Schafer and Strimmer 2005, their equation 9 for a fixed target):
    ``w`` is the sum of the pair correlations' sampling variances, ``(1 - r^2)^2 / (n - 1)`` on ``n`` common years, over
    the sum of squares of ``R - T``, cut to 0 and 1. The target's own sampling variance is neglected: each of its entries
    is a mean over many pairs.

    Parameters
    ----------
    samples : numpy.ndarray
        The sites' annual maxima, ``(sites, years)``, NaN where a year is missing.
    x_km, y_km : numpy.ndarray
        The sites' coordinates.
    bin_km : float
        The width of a distance bin, positive.

    Returns
    -------
    correlation : numpy.ndarray
        The ``(sites, sites)`` correlation matrix, symmetric with a unit diagonal, accepted by Numerics' Cholesky.
    intensity : float
        The weight ``w`` of the mean by distance, 0 to 1; 1 where no pair is known.

    Raises
    ------
    ValueError
        As ``distance_correlation``.

    References
    ----------
    Schafer, J., Strimmer, K. (2005), A shrinkage approach to large-scale covariance matrix estimation and implications
    for functional genomics, Statistical Applications in Genetics and Molecular Biology 4(1), article 32.
    """
    correlation, shared, use, smooth = _by_distance(samples, x_km, y_km, bin_km)
    r = correlation[use]
    variance = float(np.sum((1.0 - r * r) ** 2 / np.maximum(shared[use] - 1.0, 1.0)))
    departure = float(np.sum((r - smooth[use]) ** 2))
    intensity = 1.0 if not departure > 0.0 else float(min(1.0, max(0.0, variance / departure)))
    blend = np.where(use, intensity * smooth + (1.0 - intensity) * correlation, smooth)
    np.fill_diagonal(blend, 1.0)
    return _clipped(blend), intensity


def _by_distance(samples, x_km, y_km, bin_km: float) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return the pair correlations, their common years, the known off-diagonal pairs and the mean by distance bin."""
    values = _samples(samples)
    x, y = np.asarray(x_km, dtype=np.float64), np.asarray(y_km, dtype=np.float64)
    if x.shape != (values.shape[0],) or y.shape != x.shape:
        raise ValueError(f"The coordinates must be one per site ({values.shape[0]}); got shapes {x.shape} and {y.shape}.")
    if not float(bin_km) > 0.0:
        raise ValueError(f"bin_km must be positive; got {bin_km!r}.")
    correlation, known, shared = _pair_correlations(values)
    bins = np.round(np.hypot(x[:, None] - x[None, :], y[:, None] - y[None, :]) / float(bin_km)).astype(np.int64)
    off = ~np.eye(values.shape[0], dtype=bool)
    use = known & off
    total = np.bincount(bins[use], weights=correlation[use], minlength=int(bins.max()) + 1)
    pairs = np.bincount(bins[use], minlength=int(bins.max()) + 1)
    with np.errstate(divide="ignore", invalid="ignore"):
        mean = np.where(pairs > 0, total / pairs, 0.0)
    smooth = mean[bins]
    np.fill_diagonal(smooth, 1.0)
    return correlation, shared, use, smooth


def _pair_correlations(values: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return each pair's normal-score correlation over common years (zero where unknown, unit diagonal), where it is known and the common years."""
    scores = normal_scores(values, ties="ordinal")
    present = np.isfinite(scores)
    weight = present.astype(np.float64)
    x = np.where(present, scores, 0.0)
    shared = weight @ weight.T
    with np.errstate(divide="ignore", invalid="ignore"):
        sum_x = x @ weight.T                      # [i, j]: site i's scores summed over the years j also holds
        sum_xx = (x * x) @ weight.T
        sum_xy = x @ x.T
        mean_x, mean_y = sum_x / shared, sum_x.T / shared
        covariance = sum_xy / shared - mean_x * mean_y
        variance_x, variance_y = sum_xx / shared - mean_x ** 2, sum_xx.T / shared - mean_y ** 2
        correlation = covariance / np.sqrt(variance_x * variance_y)
    known = (shared >= MINIMUM_PAIR_YEARS) & np.isfinite(correlation)
    correlation = np.where(known, np.clip(correlation, -1.0, 1.0), 0.0)
    np.fill_diagonal(correlation, 1.0)
    return correlation, known, shared


def _repaired(correlation: np.ndarray) -> np.ndarray:
    """Return a correlation matrix made positive definite by Numerics and rescaled to a unit diagonal."""
    with net_errors():
        repaired = make_symmetric_positive_definite(correlation)
    scale = np.sqrt(np.diag(repaired))
    out = repaired / np.outer(scale, scale)
    np.fill_diagonal(out, 1.0)
    return out


def _clipped(correlation: np.ndarray) -> np.ndarray:
    """Return a symmetric matrix as a correlation matrix: eigenvalues below ``SPECTRAL_FLOOR`` raised to it, unit diagonal.

    The spectral method of Rebonato and Jackel (1999). A mean by distance is not a positive definite matrix in general, and
    a ridge large enough to make it one lowers every correlation; raising the offending eigenvalues moves the entries least.
    """
    symmetric = (correlation + correlation.T) / 2.0
    with net_errors():
        decomposition = EigenValueDecomposition(symmetric, method="ql")
        values, vectors = decomposition.eigenvalues, decomposition.eigenvectors
    if float(values.min()) < SPECTRAL_FLOOR:
        symmetric = (vectors * np.maximum(values, SPECTRAL_FLOOR)) @ vectors.T
        scale = np.sqrt(np.diag(symmetric))
        symmetric = symmetric / np.outer(scale, scale)
        symmetric = (symmetric + symmetric.T) / 2.0
        np.fill_diagonal(symmetric, 1.0)
    return _repaired(symmetric)


def _fitted(family: str, moments: Sequence[float]) -> UnivariateDistribution:
    """Return the Numerics ``family`` fitted to the L-moments ``(l1, l2, t3, t4)`` (``ParametersFromLinearMoments``)."""
    distribution = create_distribution(family)
    with net_errors():
        parameters = distribution.parameters_from_linear_moments(moments)
        distribution.set_parameters(parameters)
    if not distribution.parameters_valid:
        raise ValueError(f"The {family} fitted to the L-moments {tuple(moments)} has invalid parameters {parameters}.")
    return distribution


def _tau4(distribution: UnivariateDistribution) -> float:
    """Return a fitted distribution's L-kurtosis (Numerics ``LinearMomentsFromParameters``)."""
    with net_errors():
        return float(distribution.linear_moments_from_parameters(distribution.parameters)[3])


def _parent(regional: tuple[float, float, float]) -> tuple[UnivariateDistribution, tuple[float, ...], str, float]:
    """Return the simulated parent, its kappa parameters, ``"kappa"`` or ``"glo"``, and the ``tau4`` B4 is measured from."""
    l_cv, t3, t4 = regional
    try:
        kappa = _fitted("KappaFour", (1.0, l_cv, t3, t4))
    except (ValueError, RuntimeError):
        glo = _fitted(DISTRIBUTIONS["GLO"], (1.0, l_cv, t3, t4))
        xi, alpha, k = (float(v) for v in glo.parameters)
        return glo, (xi, alpha, k, -1.0), "glo", _tau4(glo)
    return kappa, tuple(float(v) for v in kappa.parameters), "kappa", t4


def _dispersion(n: np.ndarray, l_cv: np.ndarray, t3: np.ndarray, t4: np.ndarray) -> tuple[float, float, float]:
    """Return ``V1``, ``V2`` and ``V3`` of sites with record lengths ``n`` about their weighted regional means."""
    total = n.sum()
    regional_cv, regional_t3 = (n * l_cv).sum() / total, (n * t3).sum() / total
    regional_t4 = (n * t4).sum() / total
    v1 = np.sqrt((n * (l_cv - regional_cv) ** 2).sum() / total)
    v2 = (n * np.sqrt((l_cv - regional_cv) ** 2 + (t3 - regional_t3) ** 2)).sum() / total
    v3 = (n * np.sqrt((t3 - regional_t3) ** 2 + (t4 - regional_t4) ** 2)).sum() / total
    return float(v1), float(v2), float(v3)


def _simulated_lmoments(parent: UnivariateDistribution, correlation: np.ndarray, present: np.ndarray, count: int, seed: int,
                        stream: str, freedom: float = math.inf):
    """Yield each simulated region's site L-moments ``(sites, 4)``: ``(l1, l2, t3, t4)`` of every site at its own years.

    Simulation ``m`` draws one standard normal vector per calendar year from RMC.Numerics ``MultivariateNormal`` with
    ``correlation`` (seed ``_simulation_seed(seed, stream, m, ...)``: ``derive_seed(seed, f"{stream}/{m}")`` unless that
    seed's generator gives a zero uniform), maps it through ``parent``'s quantile function and keeps the site-years
    ``present`` marks. With a finite ``freedom`` the vector is a multivariate t's (``MultivariateStudentT`` with that
    scale matrix, same seed; it reads one uniform more a year, its chi-square's), read through the Student t
    distribution function and held ``UNIFORM_FLOOR`` from 0 and 1: a t copula. The array yielded is reused by the next
    simulation.
    """
    sites, years = present.shape
    gaussian = math.isinf(freedom)
    outputs = years * (sites if gaussian else sites + 1)            # the uniforms a simulation reads from its generator
    with net_errors():
        sampler = MultivariateNormal(np.zeros(sites), correlation) if gaussian else MultivariateStudentT(float(freedom), np.zeros(sites), correlation)
        marginal = None if gaussian else StudentT(0.0, 1.0, float(freedom))
    lmoments = np.empty((sites, 4))
    complete = present.all(axis=1)                                 # sites with every year: their rows are read in one crossing
    every, partial = bool(complete.all()), np.flatnonzero(~complete)
    for m in range(count):
        with net_errors():
            z = sampler.generate_random_values(years, _simulation_seed(seed, stream, m, outputs))
            if gaussian:
                uniform = standard_cdf(z)
            else:
                uniform = np.clip(np.asarray(marginal.cdf(z), dtype=np.float64), UNIFORM_FLOOR, 1.0 - UNIFORM_FLOOR)
            drawn = parent.inverse_cdf(uniform).T
            if every:
                lmoments[:] = _row_lmoments(drawn)
            else:
                if partial.size < sites:
                    lmoments[complete] = _row_lmoments(drawn[complete])
                for site in partial:
                    lmoments[site] = linear_moments(drawn[site, present[site]])
        yield lmoments


def regional_test(samples: np.ndarray, *, simulations: int = 500, correlated: bool = True, seed: int = 0,
                  distributions: Sequence[str] = ("GLO", "GEV", "GNO", "PE3"),
                  on_unfitted: str = "raise") -> RegionalTest:
    """Return Hosking and Wallis's ``H1``, ``H2``, ``H3`` and ``Z^DIST`` of a region from one set of simulated regions.

    The sites with finite ratios form the region. Each simulated region draws every site from the kappa fitted to
    the regional ratios (or the GLO stand-in): at its own years, correlated through a Gaussian copula of the sites'
    ``latent_correlation``, when ``correlated`` is set, and otherwise its record length of independent values
    (RMC.Numerics ``RegionalHomogeneityTest``); ``H = (V_obs - mean V_sim) / sd V_sim`` (sample standard
    deviation, as in Hosking's ``REGTST``). ``Z^DIST = (tau4^DIST - t4^R + B4) / sigma4``, with ``tau4^DIST`` the
    L-kurtosis of the distribution fitted to ``(1, L-CV^R, t3^R)`` by Numerics, ``B4`` the mean simulated regional t4
    less the parent's ``tau4`` and ``sigma4`` its sample standard deviation over the simulations.

    Parameters
    ----------
    samples : numpy.ndarray
        The sites' annual maxima, ``(sites, years)``, NaN where a year is missing.
    simulations : int, optional
        The number of simulated regions, at least 2 (Hosking and Wallis use 500).
    correlated : bool, optional
        Whether the simulated sites are correlated as the observed sites are.
    seed : int, optional
        The master seed of the simulations.
    distributions : sequence of str, optional
        The candidate distributions for ``Z``, among ``DISTRIBUTIONS``.
    on_unfitted : {"raise", "drop"}, default "raise"
        What a candidate that cannot be fitted to the regional ratios does: refuse the test, or leave the
        candidate out of ``z`` and list it in ``unfitted``.

    Returns
    -------
    RegionalTest
        The measures, the regional ratios, the simulated parent and the sites' discordancy.

    Raises
    ------
    ValueError
        If ``samples`` is not two-dimensional or holds an infinity, fewer than two sites have finite ratios,
        ``simulations`` is below 2, a distribution is unknown, ``on_unfitted`` is unknown, neither the kappa nor
        the GLO fits the regional ratios, or (with ``on_unfitted="raise"``) a candidate cannot be fitted.
    """
    values = _samples(samples)
    count = operator.index(simulations)
    if count < 2:
        raise ValueError(f"simulations must be at least 2; got {count}.")
    names = tuple(distributions)
    unknown = [name for name in names if name not in DISTRIBUTIONS]
    if unknown:
        raise ValueError(f"distributions must be among {sorted(DISTRIBUTIONS)}; got {unknown}.")
    ratios = site_ratios(values)
    usable = ratios.usable
    sites = int(usable.sum())
    if sites < 2:
        raise ValueError(f"A region needs at least two sites with finite L-moment ratios; got {sites}.")
    if on_unfitted not in _ON_UNFITTED:
        raise ValueError(f"on_unfitted must be one of {list(_ON_UNFITTED)}; got {on_unfitted!r}.")
    if not correlated:
        return _independent_test(ratios, count, seed, names, on_unfitted)
    regional = regional_ratios(ratios)
    l_cv, t3, t4 = regional
    n = ratios.n[usable].astype(np.float64)
    v1, v2, v3 = _dispersion(n, ratios.l_cv[usable], ratios.t3[usable], ratios.t4[usable])
    parent, kappa, fallback, parent_tau4 = _parent(regional)

    region = values[usable]
    correlation = latent_correlation(region)
    simulated = np.empty((count, 4))
    for m, lmoments in enumerate(_simulated_lmoments(parent, correlation, np.isfinite(region), count, seed, _STREAM)):
        simulated_cv = lmoments[:, 1] / lmoments[:, 0]
        simulated[m, :3] = _dispersion(n, simulated_cv, lmoments[:, 2], lmoments[:, 3])
        simulated[m, 3] = (n * lmoments[:, 3]).sum() / n.sum()
    mean, sd = simulated.mean(axis=0), simulated.std(axis=0, ddof=1)
    bias, sigma4 = mean[3] - parent_tau4, sd[3]
    z_values: dict[str, float] = {}
    unfitted: list[str] = []
    for name in names:
        try:
            candidate_tau4 = _tau4(_fitted(DISTRIBUTIONS[name], (1.0, l_cv, t3, t4)))
        except (ValueError, ArithmeticError):
            if on_unfitted == "raise":
                raise
            unfitted.append(name)
            continue
        z_values[name] = float((candidate_tau4 - t4 + bias) / sigma4)
    return RegionalTest(h1=float((v1 - mean[0]) / sd[0]), h2=float((v2 - mean[1]) / sd[1]),
                        h3=float((v3 - mean[2]) / sd[2]), v1=v1, v2=v2, v3=v3, z=z_values, regional=regional,
                        kappa=tuple(float(v) for v in kappa), fallback=fallback, simulations=count,
                        correlated=True, discordancy=discordancy(ratios), unfitted=tuple(unfitted),
                        correlation=correlation)


def nested_null(samples: np.ndarray, regions: Sequence[np.ndarray], *, correlation: np.ndarray | None = None,
                simulations: int = 500, seed: int = 0) -> np.ndarray:
    """Return ``H1`` of every region of a family in simulated homogeneous worlds, ``(simulations, regions)``.

    A search that tests several regions of one family and reports the ``H1`` of the one it stops at does not report a
    statistic with the null distribution of a single region's ``H1``. This simulates the family whole, so the search can
    be repeated in each world. Every site of the family is drawn at its own years from one parent, the kappa fitted to
    the regional L-moment ratios of the first region (the GLO where no kappa fits), correlated through a Gaussian copula
    of ``correlation``. In each world a region's ``V`` is the weighted standard deviation of its sites' L-CV, and its
    ``H1`` is ``V`` less its mean over the worlds, over its standard deviation over the worlds. The regions share their
    sites' simulated records, so the dependence between the ``H1`` of overlapping regions is the family's own.

    Simulation ``m`` is seeded ``derive_seed(seed, "region.homogeneity/search/m")``.

    Parameters
    ----------
    samples : numpy.ndarray
        The family's sites' annual maxima, ``(sites, years)``, NaN where a year is missing.
    regions : sequence of numpy.ndarray
        Each region's sites as row indices of ``samples``; the first is the region the parent is fitted to (the largest).
    correlation : numpy.ndarray, optional
        The sites' correlation, ``(sites, sites)`` over the rows of ``samples``; default their ``latent_correlation``.
    simulations : int, default 500
        The simulated worlds, at least 20.
    seed : int, default 0
        The master seed.

    Returns
    -------
    numpy.ndarray
        ``H1`` by world and region; a column of NaN for a region with fewer than two sites with finite ratios or whose
        ``V`` does not vary.

    Raises
    ------
    ValueError
        If ``samples`` is not two-dimensional, there is no region, ``simulations`` is below 20, ``correlation`` has
        another shape, or the first region has fewer than two sites with finite ratios.
    """
    values = _samples(samples)
    count = operator.index(simulations)
    if count < 20:
        raise ValueError(f"simulations must be at least 20; got {count}.")
    members = [np.asarray(region, dtype=np.int64) for region in regions]
    if not members:
        raise ValueError("A family needs at least one region.")
    ratios = site_ratios(values)
    usable = ratios.usable
    first = members[0][usable[members[0]]]
    if first.size < 2:
        raise ValueError(f"A region needs at least two sites with finite L-moment ratios; got {first.size}.")
    parent = _parent(regional_ratios(site_ratios(values[first])))[0]
    if correlation is None:
        dependence = latent_correlation(values[usable])
    else:
        dependence = np.asarray(correlation, dtype=np.float64)
        if dependence.shape != (values.shape[0], values.shape[0]):
            raise ValueError(f"correlation must be ({values.shape[0]}, {values.shape[0]}); got {dependence.shape}.")
        dependence = dependence[np.ix_(usable, usable)]
    l_cv = np.empty((count, int(usable.sum())))
    for m, lmoments in enumerate(_simulated_lmoments(parent, dependence, np.isfinite(values[usable]), count, seed, f"{_STREAM}/search")):
        l_cv[m] = lmoments[:, 1] / lmoments[:, 0]
    column = np.cumsum(usable) - 1                                 # a site's column among the usable sites
    n = ratios.n[usable].astype(np.float64)
    out = np.full((count, len(members)), np.nan)
    for k, region in enumerate(members):
        held = column[region[usable[region]]]
        if held.size < 2:
            continue
        weight = n[held] / n[held].sum()
        centred = l_cv[:, held] - (l_cv[:, held] * weight).sum(axis=1, keepdims=True)
        v = np.sqrt((weight * centred**2).sum(axis=1))
        spread = v.std(ddof=1)
        if np.isfinite(spread) and spread > 0.0:
            out[:, k] = (v - v.mean()) / spread
    return out


def _independent_test(ratios: SiteRatios, count: int, seed: int, names: tuple[str, ...],
                      on_unfitted: str) -> RegionalTest:
    """Return ``regional_test`` of independent sites from RMC.Numerics ``RegionalHomogeneityTest``."""
    with net_errors():
        test = RegionalHomogeneityTest(_regional_data(ratios), count, derive_seed(seed, _STREAM))
        heterogeneity, observed = test.heterogeneity, test.observed_dispersion
        _, l_cv, t3, t4, _ = (float(v) for v in test.regional_linear_moments)
        candidate_tau4 = dict(zip(("GLO", "GEV", "GNO", "PE3", "GPA"), test.distribution_tau4, strict=True))
        bias, sigma4 = test.tau4_bias, test.tau4_standard_deviation
        site_discordancy = test.discordancy
        glo = test.is_generalized_logistic_parent
        kappa = tuple(float(v) for v in test.kappa_parameters)
    unfitted = [name for name in names if not np.isfinite(candidate_tau4[name])]
    if unfitted and on_unfitted == "raise":
        raise ValueError(f"The {unfitted} fitted to the regional L-moments {(1.0, l_cv, t3, t4)} have invalid "
                         "parameters.")
    # Numerics measures B4 from t4^R; where the GLO stands in, measure it from the GLO's own tau4 instead.
    parent_tau4 = _tau4(_fitted(DISTRIBUTIONS["GLO"], (1.0, l_cv, t3, t4))) if glo else t4
    z_values = {name: float((candidate_tau4[name] - parent_tau4 + bias) / sigma4) for name in names
                if name not in unfitted}
    out = np.full(ratios.usable.size, np.nan)
    out[ratios.usable] = site_discordancy
    return RegionalTest(h1=float(heterogeneity[0]), h2=float(heterogeneity[1]), h3=float(heterogeneity[2]),
                        v1=float(observed[0]), v2=float(observed[1]), v3=float(observed[2]), z=z_values,
                        regional=(l_cv, t3, t4), kappa=kappa, fallback="glo" if glo else "kappa",
                        simulations=count, correlated=False, discordancy=out, unfitted=tuple(unfitted))


def growth_curve(distribution: str, regional: tuple[float, float, float], aeps: np.ndarray) -> np.ndarray:
    """Return the regional growth curve: quantiles over the index flood (the mean) at annual exceedance probabilities.

    The distribution is RMC.Numerics ``RegionalGrowthCurve`` fitted by ``ParametersFromLinearMoments`` to
    ``(1, L-CV^R, t3^R)``, so its mean is 1, and the growth factors are its ``InverseCDF`` at ``1 - aep``.

    Parameters
    ----------
    distribution : str
        ``"GLO"``, ``"GEV"``, ``"GNO"``, ``"PE3"`` or ``"GPA"``.
    regional : tuple of float
        The regional ``(L-CV, t3, t4)`` (``regional_ratios``).
    aeps : numpy.ndarray
        Annual exceedance probabilities, strictly between 0 and 1.

    Returns
    -------
    numpy.ndarray
        The growth factors, shaped like ``aeps``.

    Raises
    ------
    ValueError
        If the distribution is unknown, an AEP is outside (0, 1), or the fit is invalid.
    """
    if distribution not in DISTRIBUTIONS:
        raise ValueError(f"distribution must be one of {sorted(DISTRIBUTIONS)}; got {distribution!r}.")
    probabilities = np.asarray(aeps, dtype=np.float64)
    if not np.all((probabilities > 0.0) & (probabilities < 1.0)):
        raise ValueError("aeps must lie strictly between 0 and 1.")
    l_cv, t3, t4 = (float(v) for v in regional)
    with net_errors():
        curve = RegionalGrowthCurve.from_ratios(distribution, l_cv, t3, t4)
        return np.asarray(curve.growth_factors(1.0 - probabilities), dtype=np.float64)


def growth_bounds(samples: np.ndarray, distribution: str, aeps: np.ndarray, *, simulations: int = 500, level: float = 0.90,
                  seed: int = 0, correlation: np.ndarray | None = None, freedom: float | None = None) -> GrowthBounds:
    """Return a region's growth curve with error bounds from simulated correlated regions (section 6.4).

    The distribution is fitted to the region's ``(1, L-CV^R, t3^R)``. Each simulated region draws every site from that
    distribution at its own years, correlated as the observed sites are (``latent_correlation``, a Gaussian copula); the
    regional L-moment algorithm run on it gives a growth curve, and its ratio to the fitted curve is one draw of the
    estimate over the truth. The bounds are the fitted growth factors over the ``(1 + level) / 2`` and ``(1 - level) / 2``
    quantiles of that ratio (the book's equation 6.19). A simulated region the distribution cannot be fitted to is left
    out, and counted in ``simulations`` as the regions kept. Simulation ``m`` takes the seed
    ``derive_seed(seed, "region.homogeneity/growth/m")``.

    With a finite ``freedom`` the sites are joined by a t copula with that many degrees of freedom and the correlation
    given (``rank_correlation`` is the estimate that holds for it; ``copula_freedom`` estimates the degrees of freedom).
    Sites that share large storms are then large together in the simulated regions as in the record, and the bounds
    are wider than the Gaussian copula's.

    The bounds stand for a region taken as given: they do not carry the choice of the region's sites. A region of one
    site is simulated as that site alone, and its bounds are the accuracy of the at-site fit.

    Parameters
    ----------
    samples : numpy.ndarray
        The sites' annual maxima, ``(sites, years)``, NaN where a year is missing.
    distribution : str
        ``"GLO"``, ``"GEV"``, ``"GNO"``, ``"PE3"`` or ``"GPA"``.
    aeps : numpy.ndarray
        Annual exceedance probabilities, strictly between 0 and 1.
    simulations : int, optional
        The number of simulated regions, at least 20.
    level : float, optional
        The bounds' level, between 0 and 1.
    seed : int, optional
        The master seed of the simulations.
    correlation : numpy.ndarray, optional
        The copula's correlation, such as ``distance_correlation``'s or ``rank_correlation``'s; default
        ``latent_correlation`` of the samples.
    freedom : float, optional
        The t copula's degrees of freedom, above 0. Default, or ``inf``: the Gaussian copula.

    Returns
    -------
    GrowthBounds
        The fitted growth factors, their bounds and the simulated error.

    Raises
    ------
    ValueError
        If the distribution is unknown, ``simulations`` is below 20, ``level`` is outside (0, 1), ``freedom`` is not above
        0, no site has finite ratios, the distribution cannot be fitted to the region's ratios, or fewer than 20
        simulated regions can be fitted.
    """
    if distribution not in DISTRIBUTIONS:
        raise ValueError(f"distribution must be one of {sorted(DISTRIBUTIONS)}; got {distribution!r}.")
    count = operator.index(simulations)
    if count < 20:
        raise ValueError(f"simulations must be at least 20; got {count}.")
    if not 0.0 < float(level) < 1.0:
        raise ValueError(f"level must lie strictly between 0 and 1; got {level!r}.")
    degrees = math.inf if freedom is None else float(freedom)
    if not degrees > 0.0:
        raise ValueError(f"freedom must be above 0; got {freedom!r}.")
    values = _samples(samples)
    ratios = site_ratios(values)
    usable = ratios.usable
    sites = int(usable.sum())
    if sites < 1:
        raise ValueError("A region needs at least one site with finite L-moment ratios; got none.")
    regional = regional_ratios(ratios)
    probabilities = np.asarray(aeps, dtype=np.float64)
    fitted = growth_curve(distribution, regional, probabilities)
    parent = _fitted(DISTRIBUTIONS[distribution], (1.0, *regional))
    n = ratios.n[usable].astype(np.float64)
    region = values[usable]
    if correlation is None:
        dependence = latent_correlation(region)
    else:
        dependence = np.asarray(correlation, dtype=np.float64)
        if dependence.shape != (values.shape[0], values.shape[0]):
            raise ValueError(f"correlation must be ({values.shape[0]}, {values.shape[0]}); got {dependence.shape}.")
        dependence = dependence[np.ix_(usable, usable)]
    drawn = []
    for lmoments in _simulated_lmoments(parent, dependence, np.isfinite(region), count, seed, f"{_STREAM}/growth", degrees):
        total = n.sum()
        simulated = (float((n * lmoments[:, 1] / lmoments[:, 0]).sum() / total), float((n * lmoments[:, 2]).sum() / total),
                     float((n * lmoments[:, 3]).sum() / total))
        try:
            drawn.append(growth_curve(distribution, simulated, probabilities) / fitted)
        except (ValueError, ArithmeticError, RuntimeError):
            continue
    if len(drawn) < 20:
        raise ValueError(f"Only {len(drawn)} of {count} simulated regions could be fitted with the {distribution}; the bounds need 20.")
    ratio = np.array(drawn)
    tail = (1.0 - float(level)) / 2.0
    return GrowthBounds(aeps=probabilities, growth=fitted, lower=fitted / np.quantile(ratio, 1.0 - tail, axis=0),
                        upper=fitted / np.quantile(ratio, tail, axis=0), rmse=np.sqrt(((ratio - 1.0) ** 2).mean(axis=0)),
                        bias=ratio.mean(axis=0) - 1.0, level=float(level), regional=regional, sites=sites, simulations=len(drawn),
                        freedom=degrees)
