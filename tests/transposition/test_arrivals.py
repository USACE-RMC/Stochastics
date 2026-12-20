"""``transposition.arrivals``: the storm-arrival count models, their annual link, fits, layouts and ceilings.

The closed-form toys of the arrival-model design (PGF identity, limits, thinning, layouts, coupled moments, G6 by
hand, ceilings, the dispersion theorem) and its invariants, on synthetic counts and exponential marks only.
"""

from __future__ import annotations

import math
import platform
from itertools import product

import numpy as np
import pytest
from scipy import integrate, special, stats

from stochastics.random import MersenneTwister
from stochastics.recipe.sst import _partial_shuffle, _search_layout
from stochastics.transposition import rate as rt
from stochastics.transposition.arrivals import (
    BinomialArrivals,
    EmpiricalYearArrivals,
    NegativeBinomialArrivals,
    PoissonArrivals,
    WaterYearCoupledArrivals,
    arrival_model_from_provenance,
    bootstrap_arrival_fits,
    coupled_year_maxima,
    fit_arrival_model,
    iid_mark_test,
    require_poisson,
    require_same_count_law,
    water_years_of,
    year_class_counts,
)

LEVELS = (0.5, 1.0, 2.0, 4.0)
YEARS = 400_000


def _maxima_of_counts(counts: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Return the maximum of ``n`` Exponential(1) marks per year: ``-log(1 - U^(1/n))`` (0 for an empty year)."""
    u = rng.random(counts.size)
    with np.errstate(divide="ignore"):
        out = -np.log1p(-u ** (1.0 / np.maximum(counts, 1)))
    return np.where(counts > 0, out, 0.0)


def _check_link(model, maxima: np.ndarray) -> None:
    """The empirical AEP of the year maxima equals ``1 - G(1 - e^-x)`` within 4 standard errors."""
    for x in LEVELS:
        observed = float(np.mean(maxima > x))
        expected = float(model.annual_aep(math.exp(-x)))
        se = math.sqrt(expected * (1.0 - expected) / maxima.size)
        assert abs(observed - expected) < 4.0 * se + 1e-12, (model.family, x, observed, expected)


# -- the PGF identity ---------------------------------------------------------------------------------

@pytest.mark.parametrize("model", [PoissonArrivals(3.0), NegativeBinomialArrivals(3.0, 2.0), BinomialArrivals(3.0, 6),
                                   EmpiricalYearArrivals(1.5, [0, 1, 4, 2, 0, 3])],
                         ids=["poisson", "negative-binomial", "binomial", "empirical"])
def test_pgf_identity_matches_simulated_year_maxima(model) -> None:
    """1 - G(1 - S) is the AEP of the year maxima of iid exponential marks for every iid-mark family."""
    # Arrange
    rng = np.random.default_rng(20261029)
    counts = np.asarray(model.count_ppf(rng.random(YEARS)), dtype=np.int64)
    # Act
    maxima = _maxima_of_counts(counts, rng)
    # Assert
    assert counts.mean() == pytest.approx(model.mean, abs=4.0 * math.sqrt(model.variance / YEARS))
    _check_link(model, maxima)


def test_closed_form_toys_of_the_design() -> None:
    """The design's three closed forms: Poisson(3), NB(3, 2) and Binomial(6, 0.5) at S = e^-x."""
    for x in LEVELS:
        s = math.exp(-x)
        assert PoissonArrivals(3.0).annual_aep(s) == pytest.approx(1 - math.exp(-3 * s), rel=1e-15)
        assert NegativeBinomialArrivals(3.0, 2.0).annual_aep(s) == pytest.approx(1 - (1 + 1.5 * s) ** -2, rel=1e-14)
        assert BinomialArrivals(3.0, 6).annual_aep(s) == pytest.approx(1 - (1 - 0.5 * s) ** 6, rel=1e-14)


def test_coupled_rainfall_closed_form_matches_the_thinning_simulator() -> None:
    """The coupled rainfall link equals the year maxima of the exact thinning simulator (exponential marks)."""
    # Arrange: classes [1, 2) and [2, inf) on the mark itself, masses e^-1 - e^-2 and e^-2
    record = np.array([[0, 0], [2, 1], [1, 0], [4, 3], [0, 1]])
    model = WaterYearCoupledArrivals(3.0, [1.0, 2.0], [math.exp(-1) - math.exp(-2), math.exp(-2)], record,
                                     [2001, 2002, 2003, 2004, 2005], [1.5, 0.8])
    rng = np.random.default_rng(7)
    years = 200_000
    # Act
    maxima, empty = coupled_year_maxima(model, years, lambda name: {"WaterYears": 1, "Activity": 2, "HitCounts": 3,
                                                                     "Accept": 4}[name],
                                        lambda count: rng.exponential(1.0, count))
    # Assert
    for x in LEVELS:
        observed = float(np.mean(maxima > x))
        expected = float(model.annual_aep(math.exp(-x)))
        se = math.sqrt(expected * (1.0 - expected) / years)
        assert abs(observed - expected) < 4.0 * se, (x, observed, expected)
    assert empty / years == pytest.approx(1.0 - model.max_annual_aep, abs=4.0 * math.sqrt(0.25 / years))


# -- the Poisson limits and the Poisson reduction -------------------------------------------------------------------------

def test_large_shape_and_trials_reach_poisson_and_infinity_dispatches_bitwise() -> None:
    """NB k = 1e8 and binomial n = 1e8 reach Poisson at 1e-7; k = n = inf is the Poisson path bit for bit."""
    poisson = PoissonArrivals(4.0)
    s = np.array([1e-6, 1e-3, 0.05, 0.3, 1.0])
    a = np.array([1e-6, 1e-3, 0.1, 0.5, 0.9])
    for near in (NegativeBinomialArrivals(4.0, 1e8), BinomialArrivals(4.0, 1e8)):
        np.testing.assert_allclose(near.annual_aep(s), poisson.annual_aep(s), rtol=1e-7)
        np.testing.assert_allclose(near.per_event_exceedance(a), poisson.per_event_exceedance(a), rtol=1e-7)
        np.testing.assert_allclose(near.aep_standard_error(s, 0.01), poisson.aep_standard_error(s, 0.01), rtol=1e-7)
    for boundary in (NegativeBinomialArrivals(4.0, math.inf), BinomialArrivals(4.0, math.inf)):
        assert boundary.is_poisson and boundary.xml_text() == "" and boundary.provenance() == {}
        assert boundary.fingerprint() == ""
        for p in s.tolist():
            assert boundary.annual_aep(p) == rt.annual_exceedance_probability(4.0, p)
            assert boundary.aep_standard_error(p, 0.01) == rt.annual_aep_standard_error(4.0, p, 0.01)
        for q in a.tolist():
            assert boundary.per_event_exceedance(q) == rt.per_storm_exceedance_probability(4.0, q)
        assert boundary.max_annual_aep == rt.max_estimable_annual_aep(4.0)
        u = MersenneTwister(5).next_doubles(1000)
        assert np.array_equal(boundary.count_ppf(u), poisson.count_ppf(u))
    assert np.array_equal(PoissonArrivals(4.0).annual_aep(s), rt.annual_exceedance_probabilities(4.0, s))


def test_negative_binomial_and_binomial_inverses_and_derivatives() -> None:
    """The closed-form inverses round-trip and the SE is the derivative of the link."""
    for model in (NegativeBinomialArrivals(22.18, 1.6), BinomialArrivals(3.0, 7), EmpiricalYearArrivals(2.0, [0, 3, 5]),
                  WaterYearCoupledArrivals(5.0, [2.0, 3.0], [0.3, 0.1], [[0, 1], [2, 0], [3, 2]], [1, 2, 3],
                                           [3.0, 1.5])):
        for p in (1e-4, 0.01, 0.05, 0.2, 0.35):
            aep = float(model.annual_aep(p))
            assert float(model.per_event_exceedance(aep)) == pytest.approx(p, rel=1e-10), model.family
            h = 1e-7 * p
            slope = (float(model.annual_aep(p + h)) - float(model.annual_aep(p - h))) / (2 * h)
            assert float(model.aep_standard_error(p, 1.0)) == pytest.approx(slope, rel=1e-5), (model.family, p)


def test_tail_expansion_coefficient_is_the_second_factorial_moment() -> None:
    """AEP = lambda S - m2 S^2 / 2 + O(S^3) with m2 = lambda^2 (1 + 1/k) (NB) and lambda^2 (1 - 1/n) (binomial)."""
    nb = NegativeBinomialArrivals(22.18, 1.6)
    binomial = BinomialArrivals(3.0, 7)
    assert nb.second_factorial_moment == pytest.approx(22.18 ** 2 * (1 + 1 / 1.6), rel=1e-14)
    assert binomial.second_factorial_moment == pytest.approx(9.0 * (1 - 1 / 7), rel=1e-14)
    s = 1e-5
    for model in (nb, binomial):
        expansion = model.mean * s - 0.5 * model.second_factorial_moment * s * s
        assert float(model.annual_aep(s)) == pytest.approx(expansion, rel=(model.mean * s) ** 2)
    # the NB/Poisson AEP ratio of the math notes at lambda = 22.18, k = 1.6: -12.4 % at AEP 0.5
    s_half = float(PoissonArrivals(22.18).per_event_exceedance(0.5))
    assert float(nb.annual_aep(s_half)) / 0.5 - 1.0 == pytest.approx(-0.124, abs=0.0015)


# -- thinning -----------------------------------------------------------------------------------------

def test_thinning_keeps_the_family_and_the_negative_binomial_shape() -> None:
    """Keeping each NB(lambda, k) event with r = 0.3 gives NB(0.3 lambda, k): mean 0.3 lambda, var ... (1 + 0.3l/k)."""
    model = NegativeBinomialArrivals(10.0, 2.0)
    thinned = model.thinned(0.3)
    assert isinstance(thinned, NegativeBinomialArrivals) and thinned.shape == 2.0 and thinned.mean == 3.0
    assert thinned.variance == pytest.approx(3.0 * (1 + 3.0 / 2.0), rel=1e-15)
    rng = np.random.default_rng(3)
    kept = rng.binomial(np.asarray(model.count_ppf(rng.random(300_000))), 0.3)
    assert kept.mean() == pytest.approx(3.0, abs=4 * math.sqrt(thinned.variance / kept.size))
    assert kept.var() == pytest.approx(thinned.variance, rel=0.02)
    assert BinomialArrivals(3.0, 6).thinned(0.5).trials == 6.0
    assert EmpiricalYearArrivals(2.0, [1, 3]).thinned(0.5).keep_probability == 0.5
    with pytest.raises(ValueError, match="keep probability"):
        model.thinned(1.5)


# -- the layouts --------------------------------------------------------------------------------------

def _dm_pmf(counts: tuple[int, ...], shape: float) -> float:
    """The Dirichlet-multinomial pmf of a year-count vector."""
    total = sum(counts)
    years = len(counts)
    log = (special.gammaln(total + 1) - sum(special.gammaln(n + 1) for n in counts)
           + special.gammaln(years * shape) - special.gammaln(total + years * shape)
           + sum(special.gammaln(n + shape) - special.gammaln(shape) for n in counts))
    return math.exp(log)


def _vectors(total: int, years: int):
    """Every composition of ``total`` into ``years`` non-negative parts."""
    return [v for v in product(range(total + 1), repeat=years) if sum(v) == total]


def test_dirichlet_multinomial_layout_is_exact_given_the_total() -> None:
    """Y = 3, N = 4: Gamma(k, 1) activities and the cumulative search give the DM(4; k, k, k) year vectors."""
    rng = np.random.default_rng(11)
    shape, draws = 1.3, 60_000
    tally: dict[tuple[int, ...], int] = {}
    for _ in range(draws):
        eps = special.gammaincinv(shape, rng.random(3))
        years = _search_layout(np.cumsum(eps), rng.random(4))
        key = tuple(int(c) for c in np.bincount(years, minlength=3))
        tally[key] = tally.get(key, 0) + 1
    vectors = _vectors(4, 3)
    expected = np.array([_dm_pmf(v, shape) for v in vectors])
    assert expected.sum() == pytest.approx(1.0, abs=1e-12)
    observed = np.array([tally.get(v, 0) for v in vectors])
    assert stats.chisquare(observed, expected * draws).pvalue > 1e-3


def test_hypergeometric_layout_is_exact_given_the_total() -> None:
    """Y = 3, N = 4, n = 2: a uniform 4-subset of the 6 slots gives prod C(2, n_y) / C(6, 4)."""
    rng = np.random.default_rng(12)
    draws = 60_000
    tally: dict[tuple[int, ...], int] = {}
    for _ in range(draws):
        years = _partial_shuffle(6, 4, rng.random(4)) // 2
        key = tuple(int(c) for c in np.bincount(years, minlength=3))
        tally[key] = tally.get(key, 0) + 1
    vectors = [v for v in _vectors(4, 3) if max(v) <= 2]
    expected = np.array([math.prod(math.comb(2, n) for n in v) / math.comb(6, 4) for v in vectors])
    assert expected.sum() == pytest.approx(1.0, abs=1e-12)
    assert stats.chisquare([tally.get(v, 0) for v in vectors], expected * draws).pvalue > 1e-3
    with pytest.raises(ValueError, match="cannot hold"):
        _partial_shuffle(3, 4, np.zeros(4))


def test_dirichlet_multinomial_year_histogram_is_negative_binomial() -> None:
    """N = 1e6 events over Y = 1e5 Gamma(2) years: the year counts follow NB(10, 2) (chi-square)."""
    years, total, shape = 100_000, 1_000_000, 2.0
    u = MersenneTwister(21).next_doubles(years)
    year_id = _search_layout(np.cumsum(special.gammaincinv(shape, u)), MersenneTwister(22).next_doubles(total))
    counts = np.bincount(year_id, minlength=years)
    model = NegativeBinomialArrivals(10.0, shape)
    edges = list(range(0, 41))
    observed = np.array([np.count_nonzero(counts == k) for k in edges[:-1]] + [np.count_nonzero(counts >= 40)])
    pmf = np.asarray(model.count_pmf(np.arange(40)))
    expected = np.append(pmf, 1.0 - pmf.sum()) * years
    keep = expected > 5
    assert stats.chisquare(observed[keep], expected[keep] * observed[keep].sum() / expected[keep].sum()).pvalue > 1e-4


# -- the coupled model's moments -----------------------------------------------------------------

def _record(seed: int = 9, years: int = 45) -> np.ndarray:
    """A synthetic 45-water-year record of two classes: NB(3.67 - 1.43, 8) and NB(1.43, 1.6) counts."""
    rng = np.random.default_rng(seed)
    low = rng.negative_binomial(8.0, 8.0 / (8.0 + 2.24), years)
    high = rng.negative_binomial(1.6, 1.6 / (1.6 + 1.43), years)
    return np.column_stack([low, high])


def test_coupled_activities_are_mean_one_over_the_water_years() -> None:
    """E_W[eps] = (1/n_W) sum (k + n_W) / (k + mean) = 1 to 1e-15 relative."""
    record = _record()
    model = WaterYearCoupledArrivals(10.0, [2.0, 3.0], [0.25, 0.1], record, np.arange(1980, 2025), [8.0, 1.6])
    np.testing.assert_allclose(model.posterior_means().mean(axis=0), 1.0, rtol=1e-15)
    assert model.mean == 10.0


def test_coupled_model_reproduces_the_record_class_moments_under_the_moment_shape() -> None:
    """Under k_c = mean^2 / (var - mean) the synthetic class counts carry the record's mean and variance."""
    # Arrange
    record = _record()
    masses = np.array([0.25, 0.1])
    means = record.mean(axis=0)
    rate = float(means.sum() / masses.sum())  # lambda S_c = the record mean of each class
    rate_c = means / masses
    fit = fit_arrival_model(record, means / rate, "water-year-coupled", water_years=np.arange(45),
                            boundaries=[2.0, 3.0], shape_estimator="moment")
    model = fit.model
    rng = np.random.default_rng(1)
    years = 400_000
    rows = rng.integers(0, 45, years)
    # Act
    eps = model.draw_activities(rows, rng.random((years, 2)))
    counts = rng.poisson(fit.rate * model.class_masses[None, :] * eps)
    # Assert
    assert fit.shapes == pytest.approx([means[c] ** 2 / (record[:, c].var() - means[c]) for c in range(2)])
    for c in range(2):
        assert counts[:, c].mean() == pytest.approx(means[c], abs=3 * math.sqrt(record[:, c].var() / years) + 1e-9)
        assert counts[:, c].var() == pytest.approx(record[:, c].var(), rel=0.02)
    assert rate_c.shape == (2,)


def test_coupled_with_every_shape_infinite_is_todays_per_year_law() -> None:
    """All k_c = inf: activities are 1 and the rainfall law is 1 - exp(-lambda S) to rounding."""
    model = WaterYearCoupledArrivals(6.0, [2.0, 3.0], [0.3, 0.1], _record(), np.arange(45), [math.inf, math.inf])
    for s in (1e-4, 0.05, 0.2, 0.39, 0.8):
        assert float(model.annual_aep(s)) == pytest.approx(1 - math.exp(-6.0 * s), rel=1e-13)
    assert np.all(model.draw_activities(np.arange(45), np.zeros((45, 2))) == 1.0)


def test_posterior_mean_activity_is_selectable_and_falls_short_in_variance() -> None:
    """The posterior-mean mode keeps the mean and loses E[Var(eps | n)] of the count variance."""
    record = _record()
    gamma = WaterYearCoupledArrivals(10.0, [2.0, 3.0], [0.25, 0.1], record, np.arange(45), [8.0, 1.6])
    means = WaterYearCoupledArrivals(10.0, [2.0, 3.0], [0.25, 0.1], record, np.arange(45), [8.0, 1.6],
                                     activity="posterior-mean")
    assert means.mean == gamma.mean and means.variance < gamma.variance
    assert gamma.xml_text() != means.xml_text()


# -- G6 by hand ---------------------------------------------------------------------------------------

def test_anchor_back_solves_by_hand_and_the_floor_flip() -> None:
    """Hand values of the NB and binomial back-solves; the floor 1/T < 1 - G_basin(0) flips at T = 1/(1 - G(0))."""
    for t in (2.0, 5.0):
        severity = 0.5  # one storm of depths {1, 2} on |V| = 2, anchor between them
        assert NegativeBinomialArrivals(1.0, 1.6).anchor_mean(t, severity) == pytest.approx(
            1.6 * math.expm1(-math.log1p(-1 / t) / 1.6) / severity, rel=1e-15)
        assert BinomialArrivals(1.0, 4).anchor_mean(t, severity) == pytest.approx(
            4 * -math.expm1(math.log1p(-1 / t) / 4) / severity, rel=1e-15)
    nb = NegativeBinomialArrivals(1.0, 1.0)
    assert nb.min_anchorable_return_period == pytest.approx(2.0, rel=1e-15)  # 1 / (1 - (1 + 1)^-1)
    assert PoissonArrivals(1.0).min_anchorable_return_period == pytest.approx(1 / (1 - math.exp(-1)), rel=1e-15)
    assert BinomialArrivals(1.0, 2).anchor_mean(1.01, 0.1) == math.inf  # beyond n trials
    for model in (EmpiricalYearArrivals(1.0, [0, 1, 2, 3]),
                  WaterYearCoupledArrivals(2.0, [2.0], [0.3], [[0], [3]], [1, 2], [1.2])):
        mean = model.anchor_mean(10.0, 0.25)
        assert float(model.with_mean(mean).annual_aep(0.25)) == pytest.approx(0.1, rel=1e-12)


# -- ceilings ----------------------------------------------------------------------------------------

def test_ceiling_quantiles_map_exactly_and_the_marginalized_mean_matches_quadrature() -> None:
    """Quantiles of 1 - G(1 - B) are 1 - G(1 - B_q); E[1/(n + 1)] (NB closed form) equals quadrature to 1e-12."""
    model = NegativeBinomialArrivals(22.0, 1.6)
    for q in (0.05, 0.5, 0.95):
        b = 1 - (1 - q) ** (1 / 990)
        assert model.beta_ceiling_quantile(990, q) == pytest.approx(float(model.annual_aep(b)), rel=1e-14)
    closed = model.expected_survival_at_max(45)
    quadrature = super(NegativeBinomialArrivals, model).expected_survival_at_max(45)
    assert closed == pytest.approx(quadrature, rel=1e-12)
    assert closed == pytest.approx(1.0243e-3, rel=1e-4)  # the math notes' check (+1.4 % on Poisson)
    assert PoissonArrivals(22.0).expected_survival_at_max(45) == pytest.approx(1.0101e-3, rel=1e-4)
    linear = 22.0 / 991
    assert linear * 0.95 < model.beta_ceiling_mean(990) < linear  # second order: - m2 E[B^2] / 2
    value, _ = integrate.quad(lambda b: float(model.annual_aep(b)) * 990 * (1 - b) ** 989, 0, 1, limit=400,
                              points=[1e-4, 1e-3, 1e-2])
    assert model.beta_ceiling_mean(990) == pytest.approx(value, rel=1e-7)


# -- the dispersion theorem ---------------------------------------------------------------------------

def test_iid_mark_negative_binomial_dispersion_falls_with_depth() -> None:
    """For any mixed Poisson with iid marks the index of dispersion above z is 1 + mu(z) CV^2: it falls with z."""
    rng = np.random.default_rng(4)
    model = NegativeBinomialArrivals(8.0, 1.6)
    years = 200_000
    counts = np.asarray(model.count_ppf(rng.random(years)))
    dispersion = []
    for z in (0.0, 1.0, 2.0):
        above = rng.binomial(counts, math.exp(-z))
        dispersion.append(above.var() / above.mean())
        assert dispersion[-1] == pytest.approx(1 + 8.0 * math.exp(-z) / 1.6, rel=0.03)
    assert dispersion[0] > dispersion[1] > dispersion[2]


# -- fits and tests ------------------------------------------------------------------------------------------

def test_fits_recover_their_parameters_and_test_the_poisson_boundary() -> None:
    """Poisson (Garwood), NB (MLE, boundary LR), binomial (profile trials) and the coupled per-class fit."""
    rng = np.random.default_rng(2)
    poisson_counts = rng.poisson(4.0, (400, 1))
    fit = fit_arrival_model(poisson_counts, [1.0], "poisson")
    assert fit.rate == pytest.approx(poisson_counts.mean()) and fit.rate_interval[0] < 4.0 < fit.rate_interval[1]
    nb_counts = rng.negative_binomial(2.0, 2.0 / 6.0, (2000, 1))
    nb = fit_arrival_model(nb_counts, [0.5], "negative-binomial")
    assert nb.rate == pytest.approx(nb_counts.mean() / 0.5)
    assert nb.shapes[0] == pytest.approx(2.0, rel=0.2) and nb.poisson_test[1] < 1e-6
    assert nb.shape_intervals[0][0] < nb.shapes[0] < nb.shape_intervals[0][1]
    assert nb.rate_interval[0] < nb.rate < nb.rate_interval[1]
    assert fit_arrival_model(poisson_counts, [1.0], "negative-binomial").poisson_test[1] > 1e-3
    under = rng.binomial(5, 0.6, (500, 1))
    binomial = fit_arrival_model(under, [1.0], "binomial")
    assert 5 <= binomial.shapes[0] < 30 and binomial.model.family == "binomial"
    record = _record()
    coupled = fit_arrival_model(record, [0.25, 0.1], "water-year-coupled", water_years=np.arange(1980, 2025),
                                boundaries=[2.0, 3.0], reference_scale="Dallas 72-h basin depth")
    assert coupled.model.family == "water-year-coupled" and coupled.shapes.size == 2
    assert coupled.rate_interval[0] < coupled.rate < coupled.rate_interval[1]
    assert set(coupled.to_dict()) >= {"rate", "shapes", "fingerprint", "model"} and len(coupled.fingerprint()) == 64
    assert coupled.g6_consistent(coupled.rate) and not coupled.g6_consistent(10 * coupled.rate)
    with pytest.raises(ValueError, match="whole event population"):
        fit_arrival_model(record, [0.25, 0.1], "empirical")
    empirical = fit_arrival_model(record.sum(axis=1), [1.0], "empirical")
    assert empirical.model.keep_probability == pytest.approx(1.0)


def test_iid_mark_test_and_the_year_bootstrap() -> None:
    """The shared-frailty test rejects class-specific dispersion; the bootstrap refits per replicate."""
    rng = np.random.default_rng(6)
    years = 300
    frailty = rng.gamma(4.0, 0.25, years)
    shared = rng.poisson(np.column_stack([3.0 * frailty, 1.0 * frailty]))
    split = np.column_stack([rng.poisson(3.0, years), rng.negative_binomial(0.5, 0.5 / 1.5, years)])
    assert iid_mark_test(split, [0.3, 0.1], replicates=99, seed=1)["p_value"] < 0.05
    assert iid_mark_test(shared, [0.3, 0.1], replicates=99, seed=1)["p_value"] > 0.01
    boot = bootstrap_arrival_fits(shared.sum(axis=1), [0.4], "negative-binomial", replicates=20, seed=3)
    assert boot.rates.shape == (20,) and boot.shapes.shape == (20, 1) and boot.uncertainty == "full"


def test_water_years_of_is_the_one_water_year_rule() -> None:
    """water_years_of is records.water_years: a January start names the calendar year, and a bad month is refused."""
    from stochastics.records import water_years

    dates = ["2000-10-01", "2001-09-30", "2002-12-01", "2015-12-31", "2016-01-01"]
    for start in (1, 4, 10, 12):
        assert water_years_of(dates, start_month=start).tolist() == water_years(dates, start_month=start).tolist()
    assert water_years_of(["2015-12-31", "2016-01-01"], start_month=1).tolist() == [2015, 2016]
    with pytest.raises(ValueError, match="start_month"):
        water_years_of(dates, start_month=13)


def test_year_class_counts_use_water_years_and_count_empty_years_as_zero() -> None:
    """Water years start in October; a water year without a storm is a row of zeros (not RainyDay's one)."""
    years = water_years_of(["2000-10-01", "2001-09-30", "2002-12-01"])
    assert years.tolist() == [2001, 2001, 2003]
    counts = year_class_counts(years, [2.5, 3.5, 2.1], [2.0, 3.0], [2001, 2002, 2003])
    assert counts.tolist() == [[1, 1], [0, 0], [1, 0]]
    with pytest.raises(ValueError, match="outside the record"):
        year_class_counts([1999], [2.5], [2.0], [2001])
    empirical = EmpiricalYearArrivals(1.0, [0, 2, 1])
    assert float(empirical.count_pmf(0)) == pytest.approx(1 / 3)  # the zero year stays a zero year


# -- refusals and provenance ----------------------------------------------------------------------------

def test_refusals_of_the_ill_defined_combinations() -> None:
    """The GEV conversion and count-law importance sampling refuse non-Poisson laws; Poisson passes."""
    nb = NegativeBinomialArrivals(10.0, 2.0)
    with pytest.raises(ValueError, match="Poisson arrivals only"):
        rt.gev_from_poisson_gpd(10.0, 0.5, 0.25, 0.1, arrivals=nb)
    with pytest.raises(ValueError, match="Poisson arrivals only"):
        rt.shift_gev_rate(1.0, 0.5, 0.1, 10.0, 2.0, arrivals=nb)
    with pytest.raises(ValueError, match="Poisson arrivals only"):
        rt.poisson_gpd_from_gev(1.0, 0.5, 0.1, 10.0, arrivals=nb)
    assert rt.gev_from_poisson_gpd(10.0, 0.5, 0.25, 0.0, arrivals=PoissonArrivals(10.0)) \
        == rt.gev_from_poisson_gpd(10.0, 0.5, 0.25, 0.0)
    require_poisson(None, "x")
    with pytest.raises(ValueError, match="Count-law importance sampling is refused"):
        require_same_count_law(PoissonArrivals(22.18), nb.with_mean(22.18))
    require_same_count_law(nb, NegativeBinomialArrivals(10.0, 2.0))
    with pytest.raises(ValueError):
        WaterYearCoupledArrivals(1.0, [2.0], [0.3], [[0], [1]], [1, 2], [1.0]).count_ppf(0.5)


def test_provenance_round_trips_and_poisson_writes_nothing() -> None:
    """Every family's provenance rebuilds the same law; Poisson's provenance and XML are empty."""
    record = _record()
    models = [NegativeBinomialArrivals(5.0, 1.6), BinomialArrivals(3.0, 9), EmpiricalYearArrivals(2.0, record.sum(1)),
              WaterYearCoupledArrivals(5.0, [2.0, 3.0], [0.25, 0.1], record, np.arange(45), [8.0, math.inf],
                                       reference_scale="Dallas")]
    for model in models:
        rebuilt = arrival_model_from_provenance(model.provenance(), rate=model.mean,
                                                record_counts=getattr(model, "record_counts", None),
                                                water_years=getattr(model, "water_years", None))
        assert rebuilt.xml_text() == model.xml_text() and rebuilt.same_law(model)
        assert model.provenance()["fingerprint"] == model.fingerprint()
    assert PoissonArrivals(3.0).provenance() == {} and PoissonArrivals(3.0).xml_text() == ""
    assert models[0].xml_text() == '<ArrivalModel Family="negative-binomial" Shape="1.6000000000000001" />'
    with pytest.raises(ValueError, match="do not match"):
        arrival_model_from_provenance(models[2].provenance(), rate=2.0, record_counts=[1, 2])


def test_coupled_fit_profiles_the_shape_at_the_imposed_mean() -> None:
    """The class shapes are optimized at every rate, never cut to Poisson by the sample-mean dispersion test."""
    # Arrange: class 1 is underdispersed about its sample mean, overdispersed about the means the rate imposes
    from stochastics.transposition.arrivals import _nb_profile_shape_at

    c = np.array([1, 5, 3, 3, 1, 5, 3, 3, 2, 4])
    counts = np.column_stack((c, 4 * c[::-1]))
    masses = np.array([0.45, 0.05])
    # Act
    fit = fit_arrival_model(counts, masses, "water-year-coupled", water_years=np.arange(2000, 2010),
                            boundaries=[1.0, 2.0])
    # Assert: the reported rate maximizes the true profile over a wide grid (the old shortcut reported 8.925)
    def profile(rate: float) -> float:
        return sum(_nb_profile_shape_at(counts[:, j], rate * masses[j]) for j in range(masses.size))

    grid = np.exp(np.linspace(np.log(3.0), np.log(2000.0), 600))
    best = max(profile(float(r)) for r in grid)
    assert profile(fit.rate) >= best - 1e-6
    assert profile(fit.rate) > profile(8.925342373809027) + 10.0
    assert fit.rate_interval[0] < fit.rate < fit.rate_interval[1]


def test_poisson_counts_are_the_scipy_quantiles_with_zero_at_a_zero_uniform_and_a_zero_mean() -> None:
    from stochastics.transposition.arrivals import _poisson_counts

    rng = np.random.default_rng(17)
    means = 10.0 ** rng.uniform(-2.0, 1.8, 5000)
    u = rng.random(5000)
    counts = _poisson_counts(means, u)
    assert counts.dtype == np.int64
    assert np.array_equal(counts, stats.poisson.ppf(u, means).astype(np.int64))
    assert _poisson_counts(np.array([3.0, 0.0, 0.0]), np.array([0.0, 0.5, 0.0])).tolist() == [0, 0, 0]


def test_log_mean_exp_reduces_the_last_axis_of_any_shape_as_scipy_does() -> None:
    from stochastics.transposition.arrivals import _log_mean_exp

    logs = np.random.default_rng(18).normal(-5.0, 4.0, size=(3, 4, 25))
    logs[0, 0, 0] = -np.inf
    reduced = _log_mean_exp(logs, 25)
    assert reduced.shape == (3, 4)
    # 8e-16: SciPy 1.11 (the declared floor) differs from later releases' logsumexp by up to 7.2e-16 relative.
    np.testing.assert_allclose(reduced, special.logsumexp(logs, axis=-1) - math.log(25), rtol=8e-16, atol=0.0)
    assert np.isneginf(_log_mean_exp(np.full((2, 3), -np.inf), 3)).all()


def test_the_arrival_bootstrap_and_iid_mark_test_draw_named_streams_and_record_them(monkeypatch) -> None:
    """Both resamplers draw from stochastics.random.generator under a named stream and record seed and stream."""
    from stochastics.random import generator as named_generator
    from stochastics.transposition import arrivals

    opened = []

    def spy(master_seed, stream_name):
        opened.append((master_seed, stream_name))
        return named_generator(master_seed, stream_name)

    monkeypatch.setattr(arrivals, "generator", spy)
    counts = np.random.default_rng(2).poisson(np.column_stack([np.full(40, 2.0), np.full(40, 1.0)]))

    # Act
    boot = bootstrap_arrival_fits(counts.sum(axis=1), [0.4], "poisson", replicates=5, seed=3)
    test = iid_mark_test(counts, [0.3, 0.1], replicates=5, seed=4)

    # Assert
    assert opened == [(3, arrivals.ARRIVAL_BOOTSTRAP_STREAM), (4, arrivals.IID_MARK_TEST_STREAM)]
    assert (boot.seed, boot.stream) == (3, arrivals.ARRIVAL_BOOTSTRAP_STREAM)
    assert (test["seed"], test["stream"], test["generator"]) == (4, arrivals.IID_MARK_TEST_STREAM, "PCG64")
    rows = named_generator(3, arrivals.ARRIVAL_BOOTSTRAP_STREAM).integers(0, 40, 40)
    expected = fit_arrival_model(counts.sum(axis=1)[rows], [0.4], "poisson").rate
    assert boot.rates[0] == expected


def _same(value, reference) -> bool:
    """Bit equality on x86-64, where both libraries were compared; 12 digits on other processors."""
    if platform.machine().lower() in ("amd64", "x86_64"):
        return value == reference
    return value == pytest.approx(reference, rel=1e-12, abs=1e-300)


def test_the_numerics_solvers_reproduce_the_scipy_routines_they_replaced_bit_for_bit() -> None:
    """Brent.Solve, BrentSearch and the QAGS quadrature are ports of the SciPy routines the module called before."""
    from pynumerics.roots import brent_solve
    from scipy import optimize

    from stochastics.transposition import arrivals

    def objective(z: float) -> float:
        return (math.exp(z) - 3.0) ** 2 + math.sin(5.0 * z)

    reference = optimize.minimize_scalar(objective, bounds=(-12.0, 25.0), method="bounded", options={"xatol": 1e-10})
    assert _same(arrivals._bounded_minimum(objective, -12.0, 25.0, 1e-10), (float(reference.x), float(reference.fun)))

    def integrand(t: float) -> float:
        return math.exp(40.0 * math.log1p(-0.3 * t * t))

    assert _same(arrivals._quadrature(integrand, 1e-13), integrate.quad(integrand, 0.0, 1.0, epsabs=0.0, epsrel=1e-13,
                                                                        limit=400)[0])

    def gap(x: float) -> float:
        return math.cos(x) - x ** 3

    assert _same(brent_solve(gap, 0.0, 1.0, tolerance=1e-300, max_iterations=500),
                 optimize.brentq(gap, 0.0, 1.0, xtol=1e-300, rtol=4 * np.finfo(float).eps, maxiter=500))
    counts = np.arange(0, 400)
    np.testing.assert_allclose(arrivals._negative_binomial_log_pmf(counts, 3.5, math.inf),
                               stats.poisson.logpmf(counts, 3.5), rtol=2e-13, atol=0.0)


def test_a_quadrature_that_misses_its_tolerance_warns_and_returns_its_estimate() -> None:
    from stochastics.transposition import arrivals

    def wave(t: float) -> float:
        return math.sin(1e4 * t)

    with pytest.warns(RuntimeWarning, match="quadrature ended with status"):
        value = arrivals._quadrature(wave, 1e-13)
    with pytest.warns(integrate.IntegrationWarning):  # the same 400-subinterval limit, so the same estimate
        reference = integrate.quad(wave, 0.0, 1.0, epsabs=0.0, epsrel=1e-13, limit=400)[0]
    assert _same(value, reference)


@pytest.mark.parametrize("model", [PoissonArrivals(1.), NegativeBinomialArrivals(1., 2.),
                                    BinomialArrivals(1., 4), EmpiricalYearArrivals(1., [1, 2])])
@pytest.mark.parametrize("bad", [1.9, -1, np.inf, np.nan, 2**63])
def test_counts_are_checked_before_narrowing(model, bad):
    with pytest.raises(ValueError, match="counts"):
        model.count_pmf(bad)
    with pytest.raises(ValueError, match="counts"):
        model.count_log_likelihood([bad])


def test_large_binomial_retains_unit_mass():
    model = BinomialArrivals(2., 10**9)
    assert model.count_pmf(np.arange(50)).sum() == pytest.approx(1., abs=1e-12)
    assert model.count_pmf(1) == pytest.approx(2 * math.exp((10**9 - 1) * math.log1p(-2e-9)), rel=1e-12)


def test_conditional_binomial_rate_limits_hold_the_fitted_trials():
    record = [0, 1, 1, 2, 3, 1, 0, 1, 2, 2, 1, 1]
    fit = fit_arrival_model(record, [1.], "binomial")
    assert fit.to_dict()["rate_interval_method"] == "conditional-on-fitted-trials"
    for rate in fit.rate_interval:
        ll = stats.binom.logpmf(record, 3, rate / 3).sum()
        assert 2 * (fit.log_likelihood - ll) == pytest.approx(stats.chi2.ppf(.95, 1), abs=1e-7)
    upper = fit.rate_interval[1]
    assert stats.binom.logpmf(record, 5, upper / 5).sum() > ll


def test_coupled_poisson_limit_is_stable_at_zero_and_in_the_tail():
    law = WaterYearCoupledArrivals(1, [0], [1], [[1], [1]], [2000, 2001], [math.inf])
    for s in [0., 1e-20, 1e-10, .1, 1.]:
        expected = -math.expm1(-s)
        assert law.annual_aep(s) == pytest.approx(expected, abs=0., rel=1e-12)
        assert law.annual_aep_conditional([[0, s], [0, s]]) == pytest.approx(expected, abs=0., rel=1e-12)
        assert law.aep_standard_error(s, 1.) == pytest.approx(math.exp(-s))
    for row in [[0, -.5], [0, 2.], [0, np.nan], [.1, .5]]:
        with pytest.raises(ValueError, match="class mass"):
            law.annual_aep_conditional([row, row])


@pytest.mark.parametrize("mean", [5000, 100_000])
def test_large_binomial_body_remains_normalized_above_small_counts(mean):
    trials = 10**9
    width = int(12 * math.sqrt(mean))
    k = np.arange(mean - width, mean + width + 1)
    values = BinomialArrivals(mean, trials).count_pmf(k)
    assert math.fsum(values) == pytest.approx(1., abs=2e-10)
    np.testing.assert_allclose(values, stats.binom.pmf(k, trials, mean / trials), rtol=2e-9, atol=1e-50)


@pytest.mark.parametrize("masses", [[.3, .1], [.7, .2, .1], [.35, .15, .05]])
def test_coupled_split_roundtrips_through_the_conditional_link(masses):
    k = len(masses)
    law = WaterYearCoupledArrivals(2., np.arange(k), masses, np.ones((2, k), int), [1, 2], [math.inf] * k)
    split = law.class_survivals(np.ones(2))
    assert law.annual_aep_conditional(split) == pytest.approx(-math.expm1(-2.), rel=1e-14)
    # A weighted mean can round a unit in the last place above the class mass; that reads as the mass.
    split[0, 1] = np.nextafter(masses[0], np.inf)
    assert law.annual_aep_conditional(split) == pytest.approx(-math.expm1(-2.), rel=1e-14)
    split[0, 1] = masses[0] * 1.001
    with pytest.raises(ValueError, match="class mass"):
        law.annual_aep_conditional(split)
