"""Tests for the basin-average parent fitted to pooled (storm, placement) depths: the weighted GPD fit, the weighted
Coles point process with its seasonal split (a port of RMC-BestFit's ``PointProcessModel``), and the fit of a catalog's
depth table, pooled and seasonal, with its rate, definition and record.

The weighted fits are a temporary local stopgap until RMC.Numerics 2.4 provides them; the weighted-fit tests here then
become parity checks of the Numerics results."""

from __future__ import annotations

import math
from datetime import datetime, timedelta

import numpy as np
import pytest
from pynumerics.distributions import CompetingRisks, GeneralizedExtremeValue, GeneralizedPareto
from scipy import optimize, stats

from stochastics.catalog import CatalogStorm, StormCatalog
from stochastics.geometry import CellWeightMask, Grid, valid_placements
from stochastics.sampling.parent import RainfallParentDefinition
from stochastics.transposition import basin_parent as B
from stochastics.transposition.depth_table import TranspositionDepthTable
from stochastics.transposition.kernels import ResponseKernels

# -- helpers ---------------------------------------------------------------------------------------------------------


def coles_log_likelihood(x: np.ndarray, w: np.ndarray, season_one: np.ndarray, u: float, years: float,
                         k1: int, k2: int, first: tuple, second: tuple) -> float:
    """BestFit ``PointProcessModel.DataLogLikelihood`` (exact data, seasonal), written out with weights."""
    p1, p2 = (k1 + 366.0 - k2) / 366.0, (k2 - k1) / 366.0
    total = 0.0
    for (mu, sigma, xi), here, p in ((first, season_one, p1), (second, ~season_one, p2)):
        z = 1.0 + xi * (x[here] - mu) / sigma
        zu = 1.0 + xi * (u - mu) / sigma
        if sigma <= 0 or (z <= 0).any() or zu <= 0:
            return -math.inf
        total += float(w[here] @ (-math.log(sigma) - (1.0 + 1.0 / xi) * np.log(z)))
        total += -years * p * zu ** (-1.0 / xi)
    return total


def bestfit_season_gev(gev: tuple, p: float) -> tuple:
    """BestFit ``GetDistribution``'s season correction of a Coles GEV (location, scale, hydrologic shape)."""
    mu, sigma, xi = gev
    kappa = -xi
    power = p ** -kappa
    return mu + sigma / kappa * (1.0 - power), sigma * power, xi


def line_catalog(depths: np.ndarray, dates: list, record_years: float) -> TranspositionDepthTable:
    """A catalog of one-step storms on a one-row grid: storm ``s`` puts ``depths[s, c]`` on column ``c``. The basin is
    one cell and every column is a valid placement, so the pairs of storm ``s`` hold its row of depths."""
    count, width = depths.shape
    grid = Grid(0.0, 0.0, 1.0, 1.0, rows=1, columns=width, crs="TEST")
    storms = [CatalogStorm(depths[s].astype(np.float32).reshape(1, 1, width), 0, 0, 1.0, dates[s], 0, 0,
                           float(depths[s].max()), record_years) for s in range(count)]
    catalog = StormCatalog(grid, storms, record_years, 1.0, 1.0)
    basin = CellWeightMask(grid, [0], [1.0], 1.0)
    domain = CellWeightMask(grid, list(range(width)), [1.0] * width, float(width))
    kernels = ResponseKernels(catalog, basin, valid_placements(basin, domain)).prepare()
    return TranspositionDepthTable.create(kernels, 1.0)


MONTH_COUNTS = (0, 1, 4, 8, 4, 2, 1, 0, 2, 6, 3, 1)
"""A two-season histogram in water-year order (October first): peaks in January and July, valleys in October and May."""


def seasonal_dates(rng, years: int, scale: int) -> list:
    """Storm dates whose water-year months follow ``MONTH_COUNTS`` times ``scale``, spread over the years."""
    dates = []
    for index, count in enumerate(MONTH_COUNTS):
        month = (10 - 1 + index) % 12 + 1
        for _ in range(count * scale):
            year = 1980 + int(rng.integers(0, years))
            dates.append(datetime(year, month, 1) + timedelta(days=int(rng.integers(0, 28))))
    return sorted(dates)


# -- the weighted GPD -------------------------------------------------------------------------------------------------


def test_unit_weights_reach_the_numerics_gpd_maximum_likelihood():
    # Arrange
    x = GeneralizedPareto(5.0, 2.0, -0.1).generate_random_values(300, 7)
    numerics = GeneralizedPareto.fit_known_location(x, 5.0)

    # Act
    scale, shape = B.weighted_gpd_mle(x, np.ones(x.size), 5.0)

    # Assert: the same likelihood, maximized at least as well as Numerics' own Nelder-Mead (tolerance 1e-8), and a
    # tightly converged independent maximization (SciPy's density) agrees to 1e-6
    def log_likelihood(sigma, xi):
        return float(GeneralizedPareto(5.0, sigma, -xi).log_pdf(x).sum())

    assert log_likelihood(scale, shape) >= log_likelihood(numerics.scale, -numerics.shape) - 1e-9
    assert scale == pytest.approx(numerics.scale, rel=1e-3) and shape == pytest.approx(-numerics.shape, abs=1e-3)
    oracle = optimize.minimize(lambda p: -stats.genpareto.logpdf(x, p[1], loc=5.0, scale=math.exp(p[0])).sum(),
                               (math.log(numerics.scale), -numerics.shape), method="Nelder-Mead",
                               options={"xatol": 1e-12, "fatol": 1e-13, "maxiter": 20000})
    assert scale == pytest.approx(math.exp(oracle.x[0]), rel=1e-6) and shape == pytest.approx(oracle.x[1], abs=1e-6)


def test_integer_weights_equal_a_replicated_sample():
    # Arrange
    rng = np.random.default_rng(4)
    x = 2.0 + stats.genpareto.rvs(0.15, scale=1.5, size=200, random_state=rng)
    copies = rng.integers(1, 4, size=x.size)

    # Act
    weighted = B.weighted_gpd_mle(x, copies.astype(float), 2.0)
    replicated = B.weighted_gpd_mle(np.repeat(x, copies), np.ones(int(copies.sum())), 2.0)

    # Assert
    assert weighted == pytest.approx(replicated, rel=1e-7)


def test_importance_weights_recover_the_planted_gpd():
    # Arrange: values drawn from a wider GPD, weighted by the planted density over the drawing density
    rng = np.random.default_rng(11)
    truth_scale, truth_shape, u = 2.0, 0.1, 3.0
    x = u + stats.genpareto.rvs(0.25, scale=3.0, size=20000, random_state=rng)
    w = stats.genpareto.pdf(x, truth_shape, loc=u, scale=truth_scale) / stats.genpareto.pdf(x, 0.25, loc=u, scale=3.0)

    # Act
    scale, shape = B.weighted_gpd_mle(x, w, u)

    # Assert: within four asymptotic standard errors at the effective sample size (sum w)^2 / sum w^2
    n = w.sum() ** 2 / (w ** 2).sum()
    assert abs(shape - truth_shape) < 4 * (1 + truth_shape) / math.sqrt(n)
    assert abs(scale - truth_scale) < 4 * truth_scale * math.sqrt(2 * (1 + truth_shape) / n)


@pytest.mark.parametrize(("values", "weights", "message"), [
    ([4.0, 5.0, 6.0], [1.0, -1.0, 1.0], "weights"),
    ([4.0, 5.0, 6.0], [1.0, np.nan, 1.0], "weights"),
    ([4.0, 5.0, 6.0], [1.0, 1.0], "one weight per value"),
    ([2.0, 5.0, 6.0], [1.0, 1.0, 1.0], "above the threshold"),
    ([4.0, 5.0, 6.0], [0.0, 0.0, 1.0], "two distinct"),
    ([4.0, 4.0, 4.0], [1.0, 1.0, 1.0], "two distinct"),
    ([4.0, np.inf, 6.0], [1.0, 1.0, 1.0], "finite"),
])
def test_the_weighted_gpd_refuses_bad_samples(values, weights, message):
    with pytest.raises(ValueError, match=message):
        B.weighted_gpd_mle(values, weights, 3.0)


# -- the seasonal point process ---------------------------------------------------------------------------------------


def test_the_valley_months_split_the_water_year_as_bestfit_does():
    # Arrange: peaks in January and July; the smoothed valleys fall in October (index 0) and May (index 7)
    dates = seasonal_dates(np.random.default_rng(1), 20, 1)

    # Act
    points = B.season_change_points(dates, start_month=10)

    # Assert: the valley months' mid-days, floored: (1 + 32) / 2 and (214 + 245) / 2 of the leap water year
    assert points == (16, 229)


def test_no_split_without_two_seasons_or_enough_dates():
    # Arrange
    flat = [datetime(2000 + i // 12, i % 12 + 1, 15) for i in range(120)]
    few = seasonal_dates(np.random.default_rng(1), 20, 1)[:9]

    # Act, Assert
    assert B.season_change_points(flat) is None
    assert B.season_change_points(few) is None


def test_block_days_count_from_the_water_year_start():
    assert B.block_day(datetime(2001, 10, 1), 10) == 1
    assert B.block_day(datetime(2001, 9, 30), 10) == 365
    assert B.block_day(datetime(2000, 9, 30), 10) == 366
    assert B.block_day(datetime(2001, 3, 1), 1) == 60


def test_the_point_process_likelihood_is_the_coles_seasonal_likelihood():
    # Arrange
    rng = np.random.default_rng(5)
    x = 10.0 + rng.exponential(3.0, size=40)
    w = rng.uniform(0.5, 2.0, size=40)
    season = (rng.uniform(size=40) < 0.4).astype(np.int64)
    first, second = (12.0, 4.0, 0.12), (9.0, 2.5, -0.05)
    fractions = ((16 + 366.0 - 229) / 366.0, (229 - 16) / 366.0)

    # Act
    value = B.point_process_log_likelihood(x, w, season, 10.0, 30.0, (first, second), fractions)

    # Assert
    assert value == pytest.approx(coles_log_likelihood(x, w, season == 0, 10.0, 30.0, 16, 229, first, second), rel=1e-12)


def test_unit_weights_maximize_the_bestfit_seasonal_likelihood():
    # Arrange: thirty years of exceedances, two seasons with different tails
    rng = np.random.default_rng(8)
    u, years, k1, k2 = 10.0, 30.0, 16, 229
    days = rng.integers(1, 367, size=150)
    season_one = (days < k1) | (days >= k2)
    x = u + np.where(season_one, stats.genpareto.rvs(0.2, scale=4.0, size=150, random_state=rng),
                     stats.genpareto.rvs(-0.1, scale=2.0, size=150, random_state=rng))
    w = np.ones(x.size)

    # Act
    components = B.fit_point_process(x, w, (~season_one).astype(np.int64), u, years,
                                     ((k1 + 366.0 - k2) / 366.0, (k2 - k1) / 366.0))
    fitted = tuple(c.gev for c in components)

    # Assert: no direct Nelder-Mead on BestFit's own likelihood, started from the fit, improves on it
    best = coles_log_likelihood(x, w, season_one, u, years, k1, k2, *fitted)
    direct = optimize.minimize(lambda p: -coles_log_likelihood(x, w, season_one, u, years, k1, k2, tuple(p[:3]),
                                                                tuple(p[3:])),
                               np.r_[fitted[0], fitted[1]] * 1.01, method="Nelder-Mead",
                               options={"xatol": 1e-10, "fatol": 1e-12, "maxiter": 40000, "maxfev": 40000})
    assert best >= -direct.fun - 1e-6
    assert np.allclose(direct.x, np.r_[fitted[0], fitted[1]], rtol=1e-3, atol=1e-3)


def test_the_annual_seasonal_law_is_the_product_of_the_season_gevs():
    # Arrange
    rng = np.random.default_rng(13)
    u, years = 10.0, 25.0
    season = (rng.uniform(size=300) < 0.5).astype(np.int64)
    x = u + stats.genpareto.rvs(0.1, scale=3.0, size=300, random_state=rng)
    fractions = (0.4, 0.6)

    # Act
    components = B.fit_point_process(x, np.ones(x.size), season, u, years, fractions)
    annual = B.annual_competing_risks(components)

    # Assert: each season's annual GEV is BestFit's season correction of its Coles GEV, and the competing-risks CDF of
    # the maximum is the product of the two
    for component, p in zip(components, fractions):
        assert component.annual_gev == pytest.approx(bestfit_season_gev(component.gev, p), rel=1e-10)
    gevs = [GeneralizedExtremeValue(c.annual_gev[0], c.annual_gev[1], -c.annual_gev[2]) for c in components]
    for depth in (11.0, 15.0, 25.0, 60.0):
        assert annual.cdf(depth) == pytest.approx(gevs[0].cdf(depth) * gevs[1].cdf(depth), abs=1e-12)


def test_two_planted_seasons_are_recovered():
    # Arrange: forty years of point-process exceedances, 6 a year in season one (60 % of the year), 3 in season two
    rng = np.random.default_rng(17)
    u, years, fractions = 5.0, 40.0, (0.6, 0.4)
    planted = ((2.5, 0.15), (1.0, -0.05))
    counts = (rng.poisson(6 * years), rng.poisson(3 * years))
    x = np.r_[u + stats.genpareto.rvs(planted[0][1], scale=planted[0][0], size=counts[0], random_state=rng),
              u + stats.genpareto.rvs(planted[1][1], scale=planted[1][0], size=counts[1], random_state=rng)]
    season = np.r_[np.zeros(counts[0], dtype=np.int64), np.ones(counts[1], dtype=np.int64)]

    # Act
    components = B.fit_point_process(x, np.ones(x.size), season, u, years, fractions)

    # Assert: each season's GPD within four standard errors, its full-year intensity the count over its exposure
    for component, (scale, shape), count, p in zip(components, planted, counts, fractions):
        assert abs(component.shape - shape) < 4 * (1 + shape) / math.sqrt(count)
        assert abs(component.scale - scale) < 4 * scale * math.sqrt(2 * (1 + shape) / count)
        assert component.intensity == pytest.approx(count / (years * p), rel=1e-12)
    assert components[0].shape > components[1].shape


# -- the basin parent of a depth table --------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def pooled_table():
    rng = np.random.default_rng(23)
    depths = 1.0 + stats.genpareto.rvs(0.1, scale=0.8, size=(240, 4), random_state=rng)
    dates = [datetime(1981, 1, 1) + timedelta(days=int(d)) for d in np.sort(rng.integers(0, 30 * 365, size=240))]
    return line_catalog(depths, dates, 30.0)


def test_the_pooled_parent_rates_and_fits_the_pairs_above_the_threshold(pooled_table):
    # Arrange
    table = pooled_table
    u = 1.5

    # Act
    fit = B.fit_basin_parent(table, threshold=u, depth_units="in")

    # Assert: lambda = operative rate x pair mass above u; the GPD is the weighted fit of those pairs
    catalog = table.catalog
    above = table.depths > u
    assert fit.threshold == u and fit.minimum_pattern_depth == u
    assert fit.operative_storm_rate == catalog.operative_arrival_rate
    assert fit.exceedance_probability == table.survival(u, "strict")
    assert fit.rate == catalog.operative_arrival_rate * table.survival(u, "strict")
    (component,) = fit.components
    assert (component.scale, component.shape) == B.weighted_gpd_mle(table.depths[above],
                                                                      table.nominal_probabilities[above], u)
    assert fit.selection is None and fit.change_points is None and fit.season == "pooled"
    assert fit.critical_duration_hours == 1.0 and fit.depth_units == "in"


def test_the_pooled_annual_gev_is_the_madsen_map(pooled_table):
    # Arrange
    fit = B.fit_basin_parent(pooled_table, threshold=1.5, depth_units="in")
    (component,) = fit.components

    # Act
    annual = fit.annual_distribution()

    # Assert
    madsen = GeneralizedExtremeValue.from_poisson_generalized_pareto(fit.rate, 1.5, component.scale, -component.shape)
    assert isinstance(annual, GeneralizedExtremeValue)
    assert annual.location == pytest.approx(madsen.location, rel=1e-12)
    assert annual.scale == pytest.approx(madsen.scale, rel=1e-12)
    assert annual.shape == pytest.approx(madsen.shape, abs=1e-12)


def test_the_pooled_definition_binds_only_the_rerated_catalog(pooled_table):
    # Arrange
    fit = B.fit_basin_parent(pooled_table, threshold=1.5, depth_units="in")
    (component,) = fit.components

    # Act
    definition = fit.definition()
    rated = fit.rated_catalog(pooled_table.catalog)

    # Assert
    assert isinstance(definition, RainfallParentDefinition) and definition.interpretation == "pot_gpd"
    assert definition.reference_arrival_rate == fit.rate
    assert rated.operative_arrival_rate == fit.rate and rated.arrival_rate_source == "user_specified"
    parent = definition.resolve(rated)
    assert parent.threshold == 1.5 and parent.scale == component.scale and parent.shape == component.shape
    with pytest.raises(RuntimeError, match="reference rate"):
        definition.resolve(pooled_table.catalog)
    with pytest.raises(ValueError, match="fingerprint"):
        fit.rated_catalog(rated)


def test_the_record_round_trips(pooled_table):
    # Arrange
    fit = B.fit_basin_parent(pooled_table, threshold=1.5, depth_units="in")

    # Act
    restored = B.BasinParentFit.from_dict(fit.to_dict())

    # Assert
    assert restored == fit
    assert restored.to_dict() == fit.to_dict()


def test_the_score_test_chooses_the_threshold_on_pair_weights_by_water_year(pooled_table):
    # Arrange
    candidates = (1.0, 1.5, 2.0, 2.5)

    # Act
    fit = B.fit_basin_parent(pooled_table, threshold="score-test", candidates=candidates, depth_units="in")

    # Assert: the planted GPD starts at 1.0, so the lowest candidate passes; the record keeps the path
    assert fit.selection["method"] == "score-test" and fit.selection["threshold"] == fit.threshold
    assert fit.threshold in candidates[:2]
    assert fit.selection["blocks"] == 31  # water years 1981 to 2011


def test_the_seasonal_parent_splits_at_the_valley_months_and_recovers_both_seasons():
    # Arrange: storms in a two-season calendar; the winter season (block days 16 to 228, mid-October to mid-May, season
    # two) has the heavier tail
    rng = np.random.default_rng(29)
    dates = seasonal_dates(rng, 40, 25)
    days = np.array([B.block_day(d) for d in dates])
    winter = (days >= 16) & (days < 229)
    depths = np.where(winter[:, None], 1.0 + stats.genpareto.rvs(0.2, scale=1.0, size=(len(dates), 3), random_state=rng),
                      1.0 + stats.genpareto.rvs(-0.1, scale=0.5, size=(len(dates), 3), random_state=rng))
    table = line_catalog(depths, dates, 40.0)

    # Act
    fit = B.fit_basin_parent(table, threshold=1.0, season="seasonal", depth_units="in")

    # Assert
    assert fit.season == "seasonal" and fit.change_points == (16, 229) and fit.start_month == 10
    first, second = fit.components
    assert first.exposure_fraction == pytest.approx((16 + 366 - 229) / 366, rel=1e-15)
    assert second.shape > first.shape and second.scale > first.scale
    assert fit.rate == pytest.approx(first.annual_rate + second.annual_rate, rel=1e-12)
    annual = fit.annual_distribution()
    assert isinstance(annual, CompetingRisks)
    assert B.BasinParentFit.from_dict(fit.to_dict()) == fit


def test_the_seasonal_definition_resolves_at_the_threshold_and_round_trips():
    # Arrange
    rng = np.random.default_rng(29)
    dates = seasonal_dates(rng, 40, 25)
    depths = 1.0 + stats.genpareto.rvs(0.1, scale=1.0, size=(len(dates), 3), random_state=rng)
    fit = B.fit_basin_parent(line_catalog(depths, dates, 40.0), threshold=1.0, season="seasonal", depth_units="in")
    table_catalog = line_catalog(depths, dates, 40.0).catalog

    # Act
    definition = fit.definition()
    parent = definition.resolve(fit.rated_catalog(table_catalog))

    # Assert: the annual law at the summed seasonal rate puts the event threshold at u
    assert definition.interpretation == "annual_distribution" and definition.depth_units == "in"
    assert isinstance(definition.distribution, CompetingRisks)
    assert parent.threshold == pytest.approx(1.0, abs=1e-5)
    assert parent.annual_cdf(4.0) == pytest.approx(float(fit.annual_distribution().cdf(4.0)), rel=1e-12)
    restored = RainfallParentDefinition.from_dict(definition.to_dict())
    assert restored.to_xml() == definition.to_xml()


def test_stated_change_points_split_a_catalog_whose_counts_show_no_two_seasons(pooled_table):
    # Arrange: dates spread evenly over the years, so the histogram rule finds no split; a cool/warm split is stated
    # (October to March, block days 1 to 183, then April to September, 184 to 366)
    assert B.season_change_points([s.storm_date for s in pooled_table.catalog.storms]) is None

    # Act
    fit = B.fit_basin_parent(pooled_table, threshold=1.0, season="seasonal", depth_units="in",
                             change_points=(184, 367), minimum_storms=5)

    # Assert: season one (the wrapped one) is October to March, both halves of the year exposed equally
    assert fit.change_points == (184, 367) and fit.change_point_rule == "stated"
    first, second = fit.components
    assert first.exposure_fraction == 0.5 and second.exposure_fraction == 0.5
    assert fit.rate == pytest.approx(first.annual_rate + second.annual_rate, rel=1e-12)
    assert fit.to_dict()["change_point_rule"] == "stated"
    assert B.BasinParentFit.from_dict(fit.to_dict()) == fit


def test_stated_change_points_equal_to_the_histograms_fit_identically():
    # Arrange
    rng = np.random.default_rng(29)
    dates = seasonal_dates(rng, 40, 25)
    depths = 1.0 + stats.genpareto.rvs(0.1, scale=1.0, size=(len(dates), 3), random_state=rng)
    table = line_catalog(depths, dates, 40.0)

    # Act
    found = B.fit_basin_parent(table, threshold=1.0, season="seasonal", depth_units="in")
    stated = B.fit_basin_parent(table, threshold=1.0, season="seasonal", depth_units="in", change_points=(16, 229))

    # Assert: the same split fits the same law; only the record of where the points came from differs
    assert found.change_point_rule == "valley-months" and stated.change_point_rule == "stated"
    assert stated.components == found.components and stated.log_likelihood == found.log_likelihood
    assert B.fit_basin_parent(table, threshold=1.0, depth_units="in").change_point_rule is None


@pytest.mark.parametrize(("change_points", "season", "message"), [
    ((184, 367), "pooled", "seasonal"),
    ((200, 100), "seasonal", "change_points"),
    ((0, 200), "seasonal", "change_points"),
    ((100, 368), "seasonal", "change_points"),
    ((100.5, 200), "seasonal", "change_points"),
    ((100,), "seasonal", "change_points"),
])
def test_stated_change_points_are_checked(pooled_table, change_points, season, message):
    with pytest.raises(ValueError, match=message):
        B.fit_basin_parent(pooled_table, threshold=1.0, season=season, depth_units="in", change_points=change_points,
                           minimum_storms=5)


@pytest.mark.parametrize(("kwargs", "error", "message"), [
    ({"threshold": 100.0}, ValueError, "threshold"),
    ({"threshold": -1.0}, ValueError, "threshold"),
    ({"threshold": 6.0, "minimum_storms": 50}, ValueError, "storms"),
    ({"threshold": "score-test"}, ValueError, "candidates"),
    ({"threshold": 1.5, "season": "monthly"}, ValueError, "season"),
    ({"threshold": 1.5, "season": "seasonal"}, ValueError, "two seasons"),
])
def test_the_fit_refuses_what_it_cannot_fit(pooled_table, kwargs, error, message):
    with pytest.raises(error, match=message):
        B.fit_basin_parent(pooled_table, depth_units="in", **kwargs)
