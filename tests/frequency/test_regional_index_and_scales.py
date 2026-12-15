"""``frequency.regional``: the covariate index flood and the re-indexing of a screening on another area (``RegionalScreening.at``)."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest
from pynumerics.regional import RegionalGrowthCurve

from stochastics.frequency.areal import sampling_cells
from stochastics.frequency.regional import (
    CONTRACT_VERSION,
    AnnualMaxima,
    IndexCovariate,
    covariate_index,
    regional_screening,
)

WATERSHED = [(np.array([-97.30, -97.10, -97.10, -97.30]), np.array([32.70, 32.70, 32.90, 32.90]))]
"""A 0.2-degree square watershed (longitude, latitude), counter-clockwise."""

EAST = [(np.array([-97.10, -96.90, -96.90, -97.10]), np.array([32.70, 32.70, 32.90, 32.90]))]
"""The square beside it, to the east."""


def _sites(count: int = 12, *, years: int = 40, seed: int = 5) -> tuple[list[AnnualMaxima], dict[str, tuple[float, float]]]:
    """A homogeneous GEV region whose site means rise to the east."""
    rng = np.random.default_rng(seed)
    growth = RegionalGrowthCurve.from_ratios("GEV", 0.2, 0.15)
    sites, locations = [], {}
    for k in range(count):
        longitude, latitude = -97.4 + 0.06 * k, 32.6 + 0.4 * rng.random()
        mean = 50.0 + 20.0 * (longitude + 97.4)
        values = mean * np.asarray(growth.growth_factors(rng.random(years)), dtype=np.float64)
        name = f"USC{k:08d}"
        sites.append(AnnualMaxima(site=name, years=np.arange(1960, 1960 + years, dtype=np.int64), values=values,
                                  skipped_years=np.empty(0, dtype=np.int64), days=3, units="in"))
        locations[name] = (longitude, latitude)
    return sites, locations


def _screen(sites, locations, **options):
    settings = {"watershed": WATERSHED, "duration_days": 3, "simulations": 40, "realizations": 60, "master_seed": 7,
                "locations": locations, "distribution": "GEV"}
    return regional_screening(sites, **(settings | options))


def test_a_planted_covariate_field_without_residuals_is_returned_exactly():
    # Arrange: ln m = 1 + 0.5 x at every site, so every residual is zero.
    cells = sampling_cells(WATERSHED, cell_size_degrees=0.05)
    cell_x = np.linspace(4.0, 6.0, len(cells.weights))
    site_x = np.array([3.0, 4.5, 5.0, 6.5, 7.0])
    longitude, latitude = np.array([-97.5, -97.0, -97.21, -96.8, -97.3]), np.array([32.5, 33.1, 32.81, 32.7, 32.95])

    # Act
    index, a, b = covariate_index(np.exp(1.0 + 0.5 * site_x), np.array([30, 40, 50, 35, 45]), longitude, latitude, cells, site_x, cell_x)

    # Assert
    assert (a, b) == pytest.approx((1.0, 0.5), abs=1e-12)
    assert index == pytest.approx(float(np.dot(cells.weights, np.exp(1.0 + 0.5 * cell_x))), rel=1e-12)


def test_equal_means_give_that_mean_whatever_the_covariate():
    cells = sampling_cells(WATERSHED, cell_size_degrees=0.05)
    longitude, latitude = np.array([-97.5, -97.0, -97.21, -96.8]), np.array([32.5, 33.1, 32.81, 32.7])

    index, _, b = covariate_index(np.full(4, 3.2), np.array([30, 31, 32, 33]), longitude, latitude, cells, np.array([1.0, 2.0, 3.0, 4.0]),
                                  np.linspace(0.0, 9.0, len(cells.weights)))

    assert b == pytest.approx(0.0, abs=1e-12)
    assert index == pytest.approx(3.2, rel=1e-12)


def test_the_regression_weighs_each_site_by_its_record_length():
    # Arrange: three sites on the line, one off it; the long record pulls the fit towards itself.
    cells = sampling_cells(WATERSHED, cell_size_degrees=0.05)
    x = np.array([0.0, 1.0, 2.0, 3.0])
    log_means = np.array([0.0, 1.0, 2.0, 3.5])
    lon, lat = np.array([-97.5, -97.0, -97.21, -96.8]), np.array([32.5, 33.1, 32.81, 32.7])

    # Act
    _, _, short = covariate_index(np.exp(log_means), np.array([30, 30, 30, 30]), lon, lat, cells, x, np.zeros(len(cells.weights)))
    _, _, long = covariate_index(np.exp(log_means), np.array([30, 30, 30, 300]), lon, lat, cells, x, np.zeros(len(cells.weights)))

    # Assert
    assert long > short


def test_a_screening_without_a_covariate_keeps_the_inverse_distance_index_and_states_no_terms():
    sites, locations = _sites()

    found = _screen(sites, locations)

    assert found.index_covariate is None and found.index_terms is None
    assert found.to_dict()["index"]["covariate"] is None
    assert CONTRACT_VERSION == "1.1"


def test_a_covariate_screening_uses_the_covariate_index_and_records_its_terms():
    # Arrange
    sites, locations = _sites()
    cells = sampling_cells(WATERSHED, cell_size_degrees=0.05)
    site_x = {name: lon + 97.4 for name, (lon, _) in locations.items()}
    cell_x = np.asarray(cells.longitudes) + 97.4

    # Act
    found = _screen(sites, locations, watershed=cells, index_covariate=IndexCovariate(site_x, cell_x))
    means = np.array([s.values.mean() for s in found.sites])
    expected, a, b = covariate_index(means, np.array([s.years.size for s in found.sites]), *np.array([locations[s.site] for s in found.sites]).T, cells,
                                     np.array([site_x[s.site] for s in found.sites]), cell_x)

    # Assert
    assert found.point_index == pytest.approx(expected, rel=1e-12)
    assert found.index_terms == pytest.approx((a, b))
    assert found.to_dict()["index"]["covariate"] == {"a": pytest.approx(a), "b": pytest.approx(b)}


def test_re_indexing_on_the_same_area_reproduces_the_screening():
    sites, locations = _sites()
    found = _screen(sites, locations)

    again = found.at(WATERSHED)

    assert again.index == found.index and again.growth == found.growth
    assert np.array_equal(again.curve.imported_ensemble.values, found.curve.imported_ensemble.values)


def test_re_indexing_on_another_area_keeps_the_growth_curve_and_the_realizations():
    # Arrange
    sites, locations = _sites()
    found = _screen(sites, locations)

    # Act
    east = found.at(EAST)
    rows, other = found.curve.imported_ensemble.values, east.curve.imported_ensemble.values

    # Assert: the means rise to the east; each realization keeps its growth curve (shape and xi / alpha).
    assert east.index > found.index and east.growth == found.growth
    assert other.shape == rows.shape
    assert np.allclose(other[:, 2], rows[:, 2]) and np.allclose(other[:, 0] / other[:, 1], rows[:, 0] / rows[:, 1])


def test_re_indexing_a_covariate_screening_needs_the_new_cells_covariate():
    # Arrange
    sites, locations = _sites()
    cells = sampling_cells(WATERSHED, cell_size_degrees=0.05)
    site_x = {name: lon + 97.4 for name, (lon, _) in locations.items()}
    found = _screen(sites, locations, watershed=cells, index_covariate=IndexCovariate(site_x, np.asarray(cells.longitudes) + 97.4))
    east = sampling_cells(EAST, cell_size_degrees=0.05)

    # Act and assert
    with pytest.raises(ValueError, match="cell_covariate"):
        found.at(east)
    moved = found.at(east, cell_covariate=np.asarray(east.longitudes) + 97.4)
    assert moved.index > found.index


def test_a_covariate_of_the_wrong_length_is_refused():
    sites, locations = _sites()
    cells = sampling_cells(WATERSHED, cell_size_degrees=0.05)
    site_x = {name: 1.0 for name in locations}

    with pytest.raises(ValueError, match="cell"):
        _screen(sites, locations, watershed=cells, index_covariate=IndexCovariate(site_x, np.ones(len(cells.weights) + 1)))


def test_a_bootstrap_drawn_from_the_growth_curve_centres_on_the_curve_at_the_rare_end():
    # Arrange
    from pynumerics.distributions import create_distribution

    sites, locations = _sites()

    # Act
    found = _screen(sites, locations, realizations=200, bootstrap_parent="growth")
    rows = found.curve.imported_ensemble.values
    point = float(found.curve.parent_distribution.inverse_cdf(0.999))
    replicates = np.array([float(create_distribution(found.family, list(row)).inverse_cdf(0.999)) for row in rows])

    # Assert
    assert found.bootstrap_parent == "growth" and found.to_dict()["bootstrap"]["parent"] == "growth"
    assert abs(float(np.median(replicates)) / point - 1.0) < 0.03
    assert np.quantile(replicates, 0.05) < point < np.quantile(replicates, 0.95)


def test_the_kappa_parent_stays_the_default_and_an_unknown_parent_is_refused():
    sites, locations = _sites()

    assert _screen(sites, locations).bootstrap_parent == "kappa"
    with pytest.raises(ValueError, match="bootstrap_parent"):
        _screen(sites, locations, bootstrap_parent="lognormal")


def test_a_trimmed_bootstrap_keeps_each_sites_record_length_and_widens_with_overlap():
    # Arrange: records of 40 and 25 years that do not overlap in the calendar
    sites, locations = _sites()
    shifted = [replace(s, years=s.years + (60 if k % 2 else 0)) if k % 3 else replace(s, years=s.years[:25], values=s.values[:25])
               for k, s in enumerate(sites)]

    # Act
    calendar = _screen(shifted, locations, realizations=60, bootstrap_parent="growth")
    trimmed = _screen(shifted, locations, realizations=60, bootstrap_parent="growth", bootstrap_record="trimmed")

    # Assert: the same fit, other realizations; an unknown rule is refused
    assert trimmed.growth == calendar.growth and trimmed.index == calendar.index
    assert not np.array_equal(trimmed.curve.imported_ensemble.values, calendar.curve.imported_ensemble.values)
    with pytest.raises(ValueError, match="bootstrap_record"):
        _screen(sites, locations, bootstrap_record="aligned")
