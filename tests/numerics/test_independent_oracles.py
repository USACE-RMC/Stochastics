"""Independent SciPy/analytic qualification, not shared Numerics-backend parity.

Reproduce with verification/python/requirements-numerical-references.txt. A wrong shape sign,
log base, scale, Jacobian or bin boundary changes these consumer-visible values.
"""

import math

import numpy as np
import pytest
from scipy import special, stats

from pynumerics import distributions as d, mathematics as m, special as sp
from pynumerics.sampling import stratify_probabilities, stratify_x_values


@pytest.mark.parametrize("native,reference", [
    (d.GeneralizedExtremeValue(4, 2, k), stats.genextreme(k, loc=4, scale=2))
    for k in (-0.3, 0, 0.3)
] + [
    (d.GeneralizedPareto(4, 2, k), stats.genpareto(-k, loc=4, scale=2))
    for k in (-0.3, 0, 0.3)
] + [
    (d.Gumbel(4, 2), stats.gumbel_r(loc=4, scale=2)),
    (d.Normal(4, 2), stats.norm(loc=4, scale=2)),
    (d.LogNormal(1, 0.3), stats.lognorm(0.3 * math.log(10), scale=10)),
    (d.LogNormal(1, 0.3, 2), stats.lognorm(0.3 * math.log(2), scale=2)),
    (d.LnNormal.from_log_parameters(1, 0.3), stats.lognorm(0.3, scale=math.e)),
    (d.PearsonTypeIII(4, 2, 0.7), stats.pearson3(0.7, loc=4, scale=2)),
    (d.PearsonTypeIII(4, 2, -0.7), stats.pearson3(-0.7, loc=4, scale=2)),
    (d.Uniform(2, 7), stats.uniform(loc=2, scale=5)),
    (d.Beta(2, 5), stats.beta(2, 5)),
    (d.KappaFour(4, 2, 0.2, 0.1), stats.kappa4(0.1, 0.2, loc=4, scale=2)),
])
def test_distribution_values_against_independent_scipy(native, reference):
    # GEV scipy.c == Hosking kappa (NOT the usual extreme-value xi).
    # GPD scipy.c == -Hosking kappa; Kappa4 order is h, k, loc, scale.
    p = np.array([0.001, 0.01, 0.1, 0.5, 0.9, 0.99, 0.999])
    x = reference.ppf(p)
    np.testing.assert_allclose(native.inverse_cdf(p), x, rtol=2e-8, atol=2e-10)
    for name, reference in [("cdf", reference.cdf), ("pdf", reference.pdf),
                            ("ccdf", reference.sf), ("log_cdf", reference.logcdf),
                            ("log_pdf", reference.logpdf), ("log_ccdf", reference.logsf)]:
        np.testing.assert_allclose(getattr(native, name)(x), reference(x), rtol=2e-7, atol=2e-10)


def test_log_pearson_jacobian_and_mixture_against_independent_components():
    native = d.LogPearsonTypeIII(1, 0.2, 0.5)
    reference = stats.pearson3(0.5, loc=1, scale=0.2)
    p = np.array([0.01, 0.1, 0.5, 0.9, 0.99])
    x = 10 ** reference.ppf(p)
    np.testing.assert_allclose(native.inverse_cdf(p), x, rtol=2e-8)
    np.testing.assert_allclose(native.cdf(x), p, atol=2e-9)
    np.testing.assert_allclose(native.pdf(x), reference.pdf(np.log10(x)) / (x * math.log(10)), rtol=2e-7)
    mixture = d.Mixture([0.25, 0.75], [d.Normal(0, 1), d.Normal(3, 2)])
    x = np.array([-2, 0, 2, 5, 8])
    expected = 0.25 * stats.norm.cdf(x) + 0.75 * stats.norm.cdf(x, loc=3, scale=2)
    np.testing.assert_allclose(mixture.cdf(x), expected, atol=2e-12)


def test_poisson_discrete_mass_cdf_and_quantile_against_scipy():
    native = d.Poisson(3.5)
    x = np.arange(12, dtype=float)
    np.testing.assert_allclose(native.pdf(x), stats.poisson.pmf(x, 3.5), rtol=2e-12)
    np.testing.assert_allclose(native.cdf(x), stats.poisson.cdf(x, 3.5), atol=2e-12)
    p = np.array([0.01, 0.1, 0.5, 0.9, 0.99])
    np.testing.assert_array_equal(native.inverse_cdf(p), stats.poisson.ppf(p, 3.5))


def test_special_functions_against_scipy_and_analytic_identities():
    p = np.array([1e-10, 1e-6, 0.01, 0.5, 0.99, 1 - 1e-10])
    np.testing.assert_allclose(d.standard_z(p), special.ndtri(p), rtol=2e-12, atol=2e-14)
    x = np.array([-6, -2, 0, 2, 6.0])
    np.testing.assert_allclose(d.standard_cdf(x), special.ndtr(x), atol=2e-15)
    np.testing.assert_allclose(d.standard_pdf(x), np.exp(-x*x/2)/np.sqrt(2*np.pi), rtol=2e-15)
    for a, b in [(1, 1), (0.5, 0.5), (2, 5), (20, 30)]:
        for v in (0.001, 0.1, 0.5, 0.9, 0.999):
            assert sp.beta_incomplete(a, b, v) == pytest.approx(special.betainc(a, b, v), abs=2e-12)
            assert sp.beta_incomplete_inverse(a, b, v) == pytest.approx(special.betaincinv(a, b, v), abs=2e-10)
    for x in (-1e-8, -1e-15, 0, 1e-15, 1e-8, 0.3):
        assert m.expm1(x) == pytest.approx(math.expm1(x), rel=2e-15, abs=1e-30)
        assert m.log1p(x) == pytest.approx(math.log1p(x), rel=2e-15, abs=1e-30)


@pytest.mark.parametrize("kind,transform", [("uniform", lambda p: p),
                                            ("normal", stats.norm.ppf),
                                            ("gumbel", stats.gumbel_r.ppf)])
def test_probability_strata_have_independent_equal_transformed_widths(kind, transform):
    bins = stratify_probabilities(0.01, 0.99, 5, kind, False).bins
    edges = np.array([bins[0].lower_bound] + [b.upper_bound for b in bins])
    np.testing.assert_allclose(transform(edges), np.linspace(transform(0.01), transform(0.99), 6), atol=2e-12)
    np.testing.assert_allclose([b.weight for b in bins], np.diff(edges), atol=2e-14)


def test_linear_and_log_magnitude_strata_against_literal_edges():
    linear = stratify_x_values(2, 10, 4).bins
    logarithmic = stratify_x_values(1, 1000, 3, True).bins
    np.testing.assert_allclose([b.lower_bound for b in linear] + [linear[-1].upper_bound], [2, 4, 6, 8, 10])
    np.testing.assert_allclose([b.lower_bound for b in logarithmic] + [logarithmic[-1].upper_bound], [1, 10, 100, 1000])
