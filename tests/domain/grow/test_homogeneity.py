"""stochastics.domain.grow.homogeneity: Hosking and Wallis's discordancy, H, Z and growth curve on seeded synthetic regions."""

from __future__ import annotations

import numpy as np
import pytest
from pynumerics.distributions import create_distribution, GeneralizedExtremeValue, KappaFour, standard_cdf

from pynumerics.multivariate import MultivariateNormal, MultivariateStudentT
from pynumerics.regional import RegionalData, RegionalHomogeneityTest
from pynumerics.statistics import linear_moments
from stochastics.random import GENERATOR_OUTPUTS, derive_seed
from stochastics.domain.grow import homogeneity
from stochastics.domain.grow.homogeneity import (
    DISCORDANCY_CRITICAL,
    DISTRIBUTIONS,
    discordancy,
    discordancy_critical,
    distance_correlation,
    copula_freedom,
    growth_bounds,
    growth_curve,
    latent_correlation,
    nested_null,
    regional_test,
    rank_correlation,
    shrunk_correlation,
    site_ratios,
)

KAPPA = KappaFour(1.0, 0.2, -0.05, 0.1)
"""A rainfall-like kappa parent (t3 near 0.2) for the homogeneous regions."""


def _region(sites: int, years: int, rho: float, seed: int, parent=KAPPA) -> np.ndarray:
    """Return ``(sites, years)`` draws of ``parent`` (times 10), equicorrelated ``rho`` through a Gaussian copula."""
    covariance = np.full((sites, sites), rho) + (1.0 - rho) * np.eye(sites)
    z = np.random.default_rng(seed).multivariate_normal(np.zeros(sites), covariance, size=years).T
    return 10.0 * parent.inverse_cdf(standard_cdf(z))


def test_a_homogeneous_independent_kappa_region_gives_h1_below_two() -> None:
    samples = _region(15, 45, 0.0, seed=3)

    test = regional_test(samples, simulations=100, seed=1)

    assert test.fallback == "kappa"
    assert abs(test.h1) < 2.0
    assert test.simulations == 100 and test.correlated


def test_a_region_whose_l_cv_runs_from_0_1_to_0_3_gives_h1_above_two() -> None:
    rng = np.random.default_rng(11)
    samples = np.vstack([10.0 * growth_curve("GEV", (l_cv, 0.2, 0.15), rng.random(45))
                         for l_cv in np.linspace(0.1, 0.3, 15)])

    test = regional_test(samples, simulations=100, seed=1)

    assert test.h1 > 2.0
    assert 0.17 < test.regional[0] < 0.23


def test_a_homogeneous_correlated_region_reads_near_zero_only_when_its_sites_are_simulated_correlated() -> None:
    # Correlated sites spread their L-CVs less than independent ones, so independent simulations read the region as
    # more homogeneous than it is: H1 falls well below zero (Hosking and Wallis, section 4.3.3).
    samples = _region(15, 45, 0.85, seed=100)

    correlated = regional_test(samples, simulations=100, correlated=True, seed=0)
    independent = regional_test(samples, simulations=100, correlated=False, seed=0)

    assert abs(correlated.h1) < 1.0
    assert independent.h1 < -2.0
    assert abs(correlated.h1) < abs(independent.h1)
    assert correlated.correlated and not independent.correlated
    assert correlated.regional == pytest.approx(independent.regional, rel=1e-14)
    assert correlated.kappa == pytest.approx(independent.kappa, rel=1e-9)
    assert np.allclose(correlated.discordancy, independent.discordancy, rtol=1e-13)


def test_independent_simulations_are_the_numerics_regional_homogeneity_test() -> None:
    samples = _region(15, 45, 0.0, seed=3)

    test = regional_test(samples, simulations=100, correlated=False, seed=4, distributions=("GEV", "PE3"))

    ratios = site_ratios(samples)
    data = RegionalData([str(i) for i in range(15)], ratios.n, ratios.l1, ratios.l_cv, ratios.t3, ratios.t4)
    reference = RegionalHomogeneityTest(data, 100, derive_seed(4, "region.homogeneity"))
    assert (test.h1, test.h2) == tuple(reference.heterogeneity[:2])
    assert test.z == {"GEV": reference.z["GEV"], "PE3": reference.z["PE3"]}  # a kappa parent: B4 from t4^R
    assert test.fallback == "kappa" and test.kappa == tuple(reference.kappa_parameters)
    assert np.array_equal(test.discordancy, reference.discordancy)


def test_independent_simulations_above_the_glo_line_measure_b4_from_the_glo() -> None:
    samples = 10.0 + np.random.default_rng(300).standard_t(2.5, size=(12, 45))

    test = regional_test(samples, simulations=50, correlated=False, seed=0)

    ratios = site_ratios(samples)
    data = RegionalData([str(i) for i in range(12)], ratios.n, ratios.l1, ratios.l_cv, ratios.t3, ratios.t4)
    reference = RegionalHomogeneityTest(data, 50, derive_seed(0, "region.homogeneity"))
    _, l_cv, t3, t4, _ = reference.regional_linear_moments
    glo = create_distribution("GeneralizedLogistic")
    glo.set_parameters(glo.parameters_from_linear_moments([1.0, l_cv, t3, t4]))
    glo_tau4 = glo.linear_moments_from_parameters(glo.parameters)[3]
    assert test.fallback == "glo" and reference.is_generalized_logistic_parent and test.kappa[3] == -1.0
    for index, name in enumerate(("GLO", "GEV", "GNO", "PE3")):
        expected = (reference.distribution_tau4[index] - glo_tau4 + reference.tau4_bias) / reference.tau4_standard_deviation
        assert test.z[name] == expected


def test_independent_simulations_refuse_a_candidate_that_cannot_fit() -> None:
    samples = np.random.default_rng(7).pareto(0.15, size=(6, 60)) + 1.0  # regional t3 near 0.99

    with pytest.raises(ValueError, match="invalid parameters"):
        regional_test(samples, simulations=20, correlated=False, seed=0)


def test_the_discordancy_critical_values_match_hosking_and_wallis_table_3_1() -> None:
    table = {5: 1.3330, 6: 1.6481, 7: 1.9166, 8: 2.1401, 9: 2.3287, 10: 2.4906, 11: 2.6321, 12: 2.7573, 13: 2.8694,
             14: 2.9709, 15: 3.0, 40: 3.0}

    critical = {sites: discordancy_critical(sites) for sites in table}

    assert critical == table
    assert {sites: critical[sites] for sites in DISCORDANCY_CRITICAL} == DISCORDANCY_CRITICAL
    assert [discordancy_critical(sites) for sites in (1, 2, 3, 4)] == [3.0] * 4  # above any D so few sites can take


def test_three_or_fewer_sites_each_have_discordancy_one() -> None:
    ratios = site_ratios(_region(3, 45, 0.0, seed=21))

    assert discordancy(ratios).tolist() == [1.0, 1.0, 1.0]


def test_an_outlying_site_is_the_one_discordant_site() -> None:
    samples = _region(20, 45, 0.0, seed=5)
    samples[7] = 10.0 + 3.0 * (samples[7] - samples[7].mean())  # the same shape, three times the L-CV

    d = discordancy(site_ratios(samples))

    assert int(np.argmax(d)) == 7
    assert d[7] > discordancy_critical(20)
    assert np.isclose(d.sum(), 20.0)  # D averages 1


def test_a_gev_region_takes_gev_with_the_smallest_absolute_z() -> None:
    samples = GeneralizedExtremeValue(10.0, 2.0, -0.15).inverse_cdf(np.random.default_rng(200).random((40, 50)))

    test = regional_test(samples, simulations=100, seed=0)

    assert min(test.z, key=lambda name: abs(test.z[name])) == "GEV"
    assert abs(test.z["GEV"]) < 1.64
    assert list(test.z) == ["GLO", "GEV", "GNO", "PE3"]


def test_a_region_above_the_glo_line_takes_the_glo_fallback() -> None:
    samples = 10.0 + np.random.default_rng(300).standard_t(2.5, size=(12, 45))

    test = regional_test(samples, simulations=50, seed=0)

    _, t3, t4 = test.regional
    assert t4 > (1.0 + 5.0 * t3 * t3) / 6.0
    assert test.fallback == "glo"
    assert test.kappa[3] == -1.0
    assert np.isfinite(test.h1) and np.isfinite(test.z["GLO"])


def test_the_growth_curve_has_mean_one_and_is_the_numerics_quantile() -> None:
    regional = (0.2, 0.2, 0.15)
    midpoints = (np.arange(200_000) + 0.5) / 200_000
    aeps = np.array([0.5, 0.1, 0.01, 0.001])

    for name, family in DISTRIBUTIONS.items():
        curve = growth_curve(name, regional, aeps)
        mean = growth_curve(name, regional, midpoints).mean()

        reference = create_distribution(family)
        reference.set_parameters(reference.parameters_from_linear_moments([1.0, *regional]))
        assert abs(mean - 1.0) < 1e-3, name
        assert np.array_equal(curve, reference.inverse_cdf(1.0 - aeps)), name
        assert np.all(np.diff(curve) > 0.0), name


def test_site_ratios_match_numerics_on_one_site() -> None:
    samples = _region(3, 45, 0.0, seed=8)
    samples[1, [0, 9, 30]] = np.nan

    ratios = site_ratios(samples)

    l1, l2, t3, t4 = linear_moments(samples[1][np.isfinite(samples[1])])
    assert ratios.n[1] == 42
    assert (ratios.l1[1], ratios.l_cv[1], ratios.t3[1], ratios.t4[1]) == (l1, l2 / l1, t3, t4)


def test_a_site_with_fewer_than_four_years_has_no_ratios_and_no_discordancy() -> None:
    samples = _region(6, 45, 0.0, seed=9)
    samples[2, 3:] = np.nan

    ratios = site_ratios(samples)

    assert ratios.n[2] == 3 and np.isnan(ratios.l_cv[2])
    assert np.isnan(discordancy(ratios)[2]) and np.isfinite(np.delete(discordancy(ratios), 2)).all()


def test_the_latent_correlation_is_a_unit_diagonal_matrix_numerics_factors_with_more_sites_than_years() -> None:
    samples = _region(60, 20, 0.5, seed=12)

    correlation = latent_correlation(samples)

    assert np.array_equal(correlation, correlation.T)
    assert np.all(np.diag(correlation) == 1.0)
    assert MultivariateNormal(np.zeros(60), correlation).dimension == 60
    assert 0.35 < correlation[np.triu_indices(60, 1)].mean() < 0.65


def test_the_distance_correlation_keeps_the_decay_with_distance_and_drops_the_pair_noise() -> None:
    # Arrange: 40 sites on a line whose normal scores are correlated exp(-distance / 100 km), 45 years
    x = np.arange(40) * 20.0
    truth = np.exp(-np.abs(x[:, None] - x[None, :]) / 100.0)
    z = np.random.default_rng(3).multivariate_normal(np.zeros(40), truth, size=45).T
    samples = 10.0 * KAPPA.inverse_cdf(standard_cdf(z))

    # Act
    smooth = distance_correlation(samples, x, np.zeros(40), 20.0)
    noisy = latent_correlation(samples)

    # Assert: a unit-diagonal matrix Numerics factors, one value per distance, nearer the truth than the pair-by-pair matrix
    upper = np.triu_indices(40, 1)
    assert np.array_equal(smooth, smooth.T) and np.all(np.diag(smooth) == 1.0)
    assert MultivariateNormal(np.zeros(40), smooth).dimension == 40
    assert np.ptp(np.diagonal(smooth, 3)) < 0.02
    assert np.abs(smooth - truth)[upper].mean() < 0.6 * np.abs(noisy - truth)[upper].mean()
    with pytest.raises(ValueError, match="one per site"):
        distance_correlation(samples, x[:-1], np.zeros(40), 20.0)
    with pytest.raises(ValueError, match="bin_km"):
        distance_correlation(samples, x, np.zeros(40), 0.0)


def test_the_shrunk_correlation_lies_between_the_pairs_and_their_distance_mean_and_beats_both() -> None:
    # Arrange: a 10 by 10 lattice whose normal scores are correlated farther along x than along y, 40 years
    gx, gy = np.meshgrid(np.arange(10) * 16.0, np.arange(10) * 16.0)
    x, y = gx.ravel(), gy.ravel()
    truth = np.exp(-np.hypot((x[:, None] - x[None, :]) / 120.0, (y[:, None] - y[None, :]) / 40.0))
    z = np.random.default_rng(1).multivariate_normal(np.zeros(100), truth, size=40).T
    samples = 10.0 * KAPPA.inverse_cdf(standard_cdf(z))

    # Act
    shrunk, intensity = shrunk_correlation(samples, x, y, 16.0)
    pairs, by_distance = latent_correlation(samples), distance_correlation(samples, x, y, 16.0)

    # Assert: a full-rank matrix Numerics factors, nearer the truth than the rank-deficient pairs and the isotropic mean
    upper = np.triu_indices(100, 1)
    error = {name: float(np.sqrt(np.mean((matrix - truth)[upper] ** 2))) for name, matrix in
             (("shrunk", shrunk), ("pairs", pairs), ("distance", by_distance))}
    assert 0.2 < intensity < 0.9
    assert np.array_equal(shrunk, shrunk.T) and np.all(np.diag(shrunk) == 1.0)
    assert MultivariateNormal(np.zeros(100), shrunk).dimension == 100
    assert np.linalg.eigvalsh(shrunk).min() > 0.0
    assert error["shrunk"] < 0.9 * error["pairs"] and error["shrunk"] < 0.9 * error["distance"]
    with pytest.raises(ValueError, match="one per site"):
        shrunk_correlation(samples, x[:-1], y, 16.0)


def test_the_shrunk_correlation_of_independent_sites_is_its_distance_mean() -> None:
    # Arrange: sites that share nothing, so every departure of a pair from its distance mean is sampling noise
    x = np.arange(30) * 10.0
    samples = _region(30, 40, 0.0, seed=8)

    # Act
    shrunk, intensity = shrunk_correlation(samples, x, np.zeros(30), 10.0)

    # Assert: the intensity is near one and the off-diagonal entries near zero
    assert intensity > 0.8
    assert np.abs(shrunk[np.triu_indices(30, 1)]).max() < 0.25


def test_growth_bounds_bracket_the_fitted_curve_and_widen_with_correlation() -> None:
    # Arrange: the same 30 sites and 40 years, independent and equicorrelated at 0.6
    aeps = np.array([0.1, 0.01])
    independent, correlated = _region(30, 40, 0.0, seed=21), _region(30, 40, 0.6, seed=21)

    # Act
    loose = growth_bounds(correlated, "GEV", aeps, simulations=120, seed=4)
    tight = growth_bounds(independent, "GEV", aeps, simulations=120, seed=4)
    again = growth_bounds(correlated, "GEV", aeps, simulations=120, seed=4)
    stated = growth_bounds(correlated, "GEV", aeps, simulations=120, seed=4, correlation=np.eye(30))

    # Assert
    assert np.all(loose.lower < loose.growth) and np.all(loose.growth < loose.upper)
    assert np.array_equal(loose.lower, again.lower) and np.array_equal(loose.upper, again.upper)
    assert (loose.upper - loose.lower)[1] > 1.3 * (tight.upper - tight.lower)[1]
    assert (stated.upper - stated.lower)[1] < (loose.upper - loose.lower)[1], "an identity correlation reads the sites as independent"
    with pytest.raises(ValueError, match="simulations"):
        growth_bounds(correlated, "GEV", aeps, simulations=5)


def _shared_scale(sites: int, years: int, rho: float, freedom: float, seed: int) -> np.ndarray:
    """Return ``(sites, years)`` draws equicorrelated ``rho`` through a t copula: each year's normal vector over one shared scale."""
    rng = np.random.default_rng(seed)
    covariance = np.full((sites, sites), rho) + (1.0 - rho) * np.eye(sites)
    z = rng.multivariate_normal(np.zeros(sites), covariance, size=years).T
    if np.isfinite(freedom):
        z = z / np.sqrt(rng.chisquare(freedom, years) / freedom)
    return np.exp(0.3 * z)                        # any increasing transform: the copula is read on ranks


def test_the_rank_correlation_is_the_sine_of_kendalls_tau_over_common_years() -> None:
    # Arrange: five correlated sites, one with its first six years missing and one holding only eight years
    samples = _region(5, 40, 0.5, seed=8)
    samples[1, :6] = np.nan
    samples[4, 8:] = np.nan

    def tau(a: np.ndarray, b: np.ndarray) -> float:
        both = np.isfinite(a) & np.isfinite(b)
        a, b = a[both], b[both]
        i, j = np.triu_indices(a.size, 1)
        return float(np.sign((a[i] - a[j]) * (b[i] - b[j])).sum() / i.size)

    # Act
    found = rank_correlation(samples)

    # Assert: the pair values, the short site left uncorrelated, and a matrix Cholesky accepts
    assert found[0, 2] == pytest.approx(np.sin(0.5 * np.pi * tau(samples[0], samples[2])), abs=1e-9)
    assert found[0, 1] == pytest.approx(np.sin(0.5 * np.pi * tau(samples[0], samples[1])), abs=1e-9)
    assert np.all(found[4, :4] == 0.0) and np.all(np.diag(found) == 1.0) and np.array_equal(found, found.T)
    np.linalg.cholesky(found)


def test_the_copula_freedom_tells_a_shared_yearly_scale_from_a_gaussian_copula() -> None:
    # Arrange: twelve sites and 400 years, joined by a Gaussian copula and by a t copula of four degrees of freedom
    gaussian, heavy = _shared_scale(12, 400, 0.4, np.inf, seed=5), _shared_scale(12, 400, 0.4, 4.0, seed=5)

    # Act
    plain, shared = copula_freedom(gaussian), copula_freedom(heavy)
    stated = copula_freedom(heavy, rank_correlation(heavy), freedoms=(3.0, 30.0))

    # Assert
    assert plain >= 30.0, "Gaussian data read near the Gaussian copula"
    assert 3.0 <= shared <= 6.0
    assert stated == 3.0
    with pytest.raises(ValueError, match="above 0"):
        copula_freedom(heavy, freedoms=(0.0, 4.0))
    with pytest.raises(ValueError, match="correlation must be"):
        copula_freedom(heavy, np.eye(3))
    with pytest.raises(ValueError, match="No pair of sites"):
        copula_freedom(heavy[:, :6])


def test_growth_bounds_widen_under_a_t_copula_and_keep_the_gaussian_draws_without_one() -> None:
    # Arrange: 20 sites and 45 years of a shared yearly scale
    aeps = np.array([0.1, 0.01])
    samples = _shared_scale(20, 45, 0.3, 4.0, seed=12)
    correlation = rank_correlation(samples)

    # Act
    plain = growth_bounds(samples, "GEV", aeps, simulations=200, seed=4, correlation=correlation)
    stated = growth_bounds(samples, "GEV", aeps, simulations=200, seed=4, correlation=correlation, freedom=np.inf)
    heavy = growth_bounds(samples, "GEV", aeps, simulations=200, seed=4, correlation=correlation, freedom=4.0)
    again = growth_bounds(samples, "GEV", aeps, simulations=200, seed=4, correlation=correlation, freedom=4.0)

    # Assert
    assert np.array_equal(plain.lower, stated.lower) and np.array_equal(plain.upper, stated.upper) and np.isinf(plain.freedom)
    assert np.array_equal(heavy.lower, again.lower) and np.array_equal(heavy.upper, again.upper) and heavy.freedom == 4.0
    assert np.array_equal(heavy.growth, plain.growth)
    assert np.all(np.log(heavy.upper / heavy.lower) > 1.1 * np.log(plain.upper / plain.lower)), "a shared scale widens the bounds"
    with pytest.raises(ValueError, match="freedom"):
        growth_bounds(samples, "GEV", aeps, simulations=200, freedom=0.0)


def test_growth_bounds_of_one_site_are_the_accuracy_of_its_own_fit() -> None:
    # Arrange: one site of 45 years, and the same site among nine independent others
    aeps = np.array([0.1, 0.01])
    region = _region(10, 45, 0.0, seed=17)

    # Act
    alone = growth_bounds(region[:1], "GEV", aeps, simulations=200, seed=4)
    together = growth_bounds(region, "GEV", aeps, simulations=200, seed=4)

    # Assert: one site has bounds, far wider than ten sites'
    assert alone.sites == 1 and np.all(alone.lower < alone.growth) and np.all(alone.growth < alone.upper)
    assert np.all(np.log(alone.upper / alone.lower) > 2.0 * np.log(together.upper / together.lower))
    with pytest.raises(ValueError, match="at least one site"):
        growth_bounds(np.full((2, 45), np.nan), "GEV", aeps, simulations=200)


def test_the_nested_null_gives_each_region_a_standard_h1_and_overlapping_regions_a_shared_one() -> None:
    # Arrange: 40 correlated sites of one parent, a family of three nested regions and one region apart from the smallest
    x = np.arange(40) * 20.0
    truth = np.exp(-np.abs(x[:, None] - x[None, :]) / 100.0)
    z = np.random.default_rng(5).multivariate_normal(np.zeros(40), truth, size=45).T
    samples = 10.0 * KAPPA.inverse_cdf(standard_cdf(z))
    regions = [np.arange(40), np.arange(30), np.arange(15), np.arange(25, 40)]

    # Act
    worlds = nested_null(samples, regions, correlation=truth, simulations=300, seed=4)
    again = nested_null(samples, regions, correlation=truth, simulations=300, seed=4)

    # Assert: each column is standardized over the worlds; nested regions move together, regions apart much less
    assert worlds.shape == (300, 4) and np.array_equal(worlds, again)
    assert np.allclose(worlds.mean(axis=0), 0.0, atol=1e-12) and np.allclose(worlds.std(axis=0, ddof=1), 1.0)
    related = np.corrcoef(worlds.T)
    assert related[0, 1] > 0.6 and related[0, 1] > related[0, 2] > related[2, 3]
    assert 0.08 < (worlds[:, 0] >= 1.0).mean() < 0.24             # Hosking and Wallis's reading of 1, near one in six


def test_the_nested_null_leaves_a_region_it_cannot_measure_empty_and_refuses_a_family_without_a_parent() -> None:
    samples = 10.0 * KAPPA.inverse_cdf(np.random.default_rng(2).uniform(size=(8, 30)))
    samples[7, 3:] = np.nan                                         # three years: no L-moment ratios
    worlds = nested_null(samples, [np.arange(8), np.array([6, 7])], simulations=20, seed=1)
    assert np.isfinite(worlds[:, 0]).all() and np.isnan(worlds[:, 1]).all()
    with pytest.raises(ValueError, match="at least two sites"):
        nested_null(samples, [np.array([7])], simulations=20)
    with pytest.raises(ValueError, match="simulations must be at least 20"):
        nested_null(samples, [np.arange(8)], simulations=5)
    with pytest.raises(ValueError, match=r"correlation must be \(8, 8\)"):
        nested_null(samples, [np.arange(8)], correlation=np.eye(7), simulations=20)


def _one_call_a_row(rows: np.ndarray) -> np.ndarray:
    """``linear_moments`` of each row, one call each: what ``_row_lmoments`` must equal bit for bit."""
    return np.array([linear_moments(row) for row in rows], dtype=np.float64).reshape(rows.shape[0], 4)


def test_rows_read_in_one_crossing_have_the_l_moments_of_one_call_a_row_bit_for_bit() -> None:
    rows = 10.0 * KAPPA.inverse_cdf(np.random.default_rng(5).uniform(size=(37, 45)))
    rows[3, :4] = rows[3, 4]                                        # tied values
    strided = rows.T[:, ::2]
    assert homogeneity._row_lmoments(rows).tobytes() == _one_call_a_row(rows).tobytes()
    assert homogeneity._row_lmoments(strided).tobytes() == _one_call_a_row(strided).tobytes()
    assert np.isnan(homogeneity._row_lmoments(rows[:, :3])).all()   # fewer than four values, as linear_moments answers
    assert homogeneity._row_lmoments(rows[:0]).shape == (0, 4)
    # A value that is not finite is not set aside: the row is what linear_moments makes of it, as one call a row gives.
    wild = rows.copy()
    wild[5, 7], wild[9, 0], wild[20, 44] = np.inf, np.nan, -np.inf
    assert homogeneity._row_lmoments(wild).tobytes() == _one_call_a_row(wild).tobytes()


def test_a_region_with_missing_years_is_simulated_to_the_same_bits_either_way(monkeypatch) -> None:
    samples = 10.0 * KAPPA.inverse_cdf(np.random.default_rng(6).uniform(size=(9, 30)))
    samples[2, :7] = np.nan
    samples[5, 20:] = np.nan
    crossed = regional_test(samples, simulations=30, seed=3)
    worlds = nested_null(samples, [np.arange(9), np.arange(5)], simulations=20, seed=3)
    monkeypatch.setattr(homogeneity, "_row_lmoments", _one_call_a_row)
    plain = regional_test(samples, simulations=30, seed=3)
    assert (crossed.h1, crossed.h2, crossed.h3, crossed.z) == (plain.h1, plain.h2, plain.h3, plain.z)
    assert nested_null(samples, [np.arange(9), np.arange(5)], simulations=20, seed=3).tobytes() == worlds.tobytes()


ZERO = (41001529, 124, 3318)
"""A master seed, a simulation of it and the place, among that simulation's generator outputs, of an output of zero."""


def test_numpy_replays_the_numerics_generator_which_reads_a_zero_uniform_as_a_normal_no_sample_holds() -> None:
    # Arrange: the seed of a simulation whose generator gives a zero, and 78 sites over 45 years of independent normals
    master, m, place = ZERO
    seed, sites, years = derive_seed(master, f"region.homogeneity/{m}"), 78, 45

    # Act
    raw = np.random.RandomState(seed).randint(0, GENERATOR_OUTPUTS, size=sites * years, dtype=np.uint32)
    z = np.asarray(MultivariateNormal(np.zeros(sites), np.eye(sites)).generate_random_values(years, seed)).reshape(-1)

    # Assert: every Numerics uniform is the replayed output over 2**32, and the zero is a normal of -38.47. A Numerics
    # with another generator, or one that draws on the open interval, fails here: then _zero_uniform has no work left.
    held = raw != 0
    assert np.flatnonzero(~held).tolist() == [place]
    np.testing.assert_allclose(np.asarray(standard_cdf(z))[held], raw[held] / GENERATOR_OUTPUTS, rtol=0.0, atol=1e-15)
    assert z[place] == pytest.approx(-38.4674056, abs=1e-6) and np.abs(z[held]).max() < 6.3


def test_numpy_replays_the_student_t_sampler_which_reads_a_year_as_its_normals_and_then_the_uniform_of_their_scale() -> None:
    # Arrange: six independent sites over 40 years with five degrees of freedom
    seed, sites, years, freedom = derive_seed(7, "region.growth/0"), 6, 40, 5.0

    # Act: the generator's outputs laid out as _simulated_lmoments counts them, sites + 1 a year
    raw = np.random.RandomState(seed).randint(0, GENERATOR_OUTPUTS, size=years * (sites + 1), dtype=np.uint32)
    uniform = raw.reshape(years, sites + 1) / GENERATOR_OUTPUTS
    drawn = np.asarray(MultivariateStudentT(freedom, np.zeros(sites), np.eye(sites)).generate_random_values(years, seed))
    scale = drawn / np.asarray(create_distribution("Normal", [0.0, 1.0]).inverse_cdf(uniform[:, :sites]))

    # Assert: a year's values are the normals of its first six outputs times one scale, and the scale falls as the
    # seventh output rises (the square root of the freedom over a chi-square variate). A sampler that drew in another
    # order, or another count a year, fails here: then the outputs _zero_uniform is asked to replay are not the draw's.
    np.testing.assert_allclose(scale, np.repeat(scale[:, :1], sites, axis=1), rtol=1e-9, atol=0.0)
    assert (scale[:, 0] > 0).all() and np.array_equal(np.argsort(scale[:, 0]), np.argsort(-uniform[:, sites]))


def test_a_simulation_whose_generator_gives_a_zero_uniform_takes_the_next_seed() -> None:
    master, m, place = ZERO
    first = derive_seed(master, f"region.homogeneity/{m}")
    assert not homogeneity._zero_uniform(first, place) and homogeneity._zero_uniform(first, place + 1)
    assert homogeneity._simulation_seed(master, "region.homogeneity", m, place) == first      # the zero is not read
    again = homogeneity._simulation_seed(master, "region.homogeneity", m, place + 1)
    assert again == derive_seed(master, f"region.homogeneity/{m}/again") and again != first
    assert not homogeneity._zero_uniform(again, 45 * 78)
    assert homogeneity._simulation_seed(master, "region.homogeneity", m - 1, 45 * 78) == derive_seed(master, f"region.homogeneity/{m - 1}")


def test_no_simulated_region_holds_the_year_of_a_zero_uniform() -> None:
    # Arrange: independent standard normal sites; unguarded, simulation 124 gives site 42 a value of -38.47 in year 42
    master, m, _ = ZERO
    sites, years = 78, 45
    parent = create_distribution("Normal", [0.0, 1.0])
    simulations = homogeneity._simulated_lmoments(parent, np.eye(sites), np.ones((sites, years), dtype=bool), m + 1, master, "region.homogeneity")

    # Act
    for index, lmoments in enumerate(simulations):
        if index == m:
            drawn = lmoments.copy()

    # Assert: every site mean is that of 45 standard normals (standard error 0.15; the wild value alone is -0.85)
    assert np.isfinite(drawn).all() and np.abs(drawn[:, 0]).max() < 0.7 and drawn[:, 1].max() < 1.0
