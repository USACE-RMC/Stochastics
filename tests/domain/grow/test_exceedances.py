"""Exceedance tables and their kernels: padded L-moments and Poisson-GPA growth, held to RMC.Numerics."""

from __future__ import annotations

import numpy as np
import pytest

from pynumerics.statistics import linear_moments
from pynumerics.distributions import GeneralizedPareto
from stochastics.domain.grow.exceedances import (
    correlation_length,
    exceedance_tables,
    lmoments_padded,
    pot_growth,
)

AEPS = np.array([0.1, 0.04, 0.02, 0.01])
"""Design annual exceedance probabilities."""


def test_padded_lmoments_match_numerics():
    rng = np.random.default_rng(11)
    rows = np.full((50, 450), np.nan)
    for i in range(50):
        n = int(rng.integers(5, 451))
        rows[i, :n] = 1.0 + rng.gamma(0.8 + i / 50.0, 1.0, n)
    l1, l2, l3 = lmoments_padded(rows)
    for i in range(50):
        values = rows[i][np.isfinite(rows[i])]
        reference = linear_moments(values)
        assert l1[i] == pytest.approx(reference[0], rel=1e-12)
        assert l2[i] == pytest.approx(reference[1], rel=1e-12)
        assert l3[i] / l2[i] == pytest.approx(reference[2], rel=1e-10, abs=1e-12)


@pytest.mark.parametrize("a, k, rate", [(0.45, 0.03, 10.0), (0.35, -0.08, 10.0), (0.5, 0.10, 20.0)])
def test_pot_growth_is_the_exact_annual_maximum_of_a_poisson_gpa(a, k, rate):
    from scipy.integrate import quad

    gpa = GeneralizedPareto(1.0, a, k)
    exact_q = np.array([gpa.inverse_cdf(1.0 + np.log(1.0 - p) / rate) for p in AEPS])

    def quantile(p: float) -> float:
        return 1.0 + a * (1.0 - (-np.log(p) / rate) ** k) / k

    mean = quad(quantile, 0.0, 1.0, limit=200, epsabs=1e-12)[0]
    assert pot_growth(a, k, rate, AEPS) == pytest.approx(exact_q / mean, rel=1e-6)


def synthetic_cube(rng, days, placements):
    """Daily depths with a few wet spells a year."""
    cube = rng.gamma(0.3, 0.2, size=(days, placements))
    cube[rng.uniform(size=cube.shape) < 0.6] = 0.0
    return cube.astype(np.float32)


def test_tables_keep_rate_times_years_peaks_seven_days_apart():
    rng = np.random.default_rng(5)
    first = np.datetime64("1979-10-01")
    days = int((np.datetime64("1982-10-01") - first).astype(int)) + 3
    cube = synthetic_cube(rng, days, 9)
    rows, columns = np.divmod(np.arange(9), 3)
    sites = exceedance_tables(cube, rows - 1, columns - 1, np.array([4]), [2], 4.0, first_day=first, years=np.arange(1980, 1983), rate=4.0)
    assert sites.events.shape[:2] == (1, 3)
    depths = sites.events[0][np.isfinite(sites.events[0])]
    assert depths.size == 12
    assert sites.threshold[0] == pytest.approx(depths.min())
    windows = cube[:-2, 4].astype(np.float64) + cube[1:-1, 4] + cube[2:, 4]
    for d in depths:
        day = int(np.flatnonzero(np.isclose(windows, d))[0])
        assert windows[max(0, day - 3):day + 4].max() == pytest.approx(d)


def test_zero_neighbour_depth_reads_at_one_percent_of_its_threshold():
    rng = np.random.default_rng(6)
    first = np.datetime64("1979-10-01")
    days = 370
    cube = synthetic_cube(rng, days, 9)
    rows, columns = np.divmod(np.arange(9), 3)
    peak_day = 100
    cube[peak_day:peak_day + 3, 4] = 9.0
    for neighbour in (1, 3, 5, 7):
        cube[peak_day - 3:peak_day + 6, neighbour] = 0.0
    sites = exceedance_tables(cube, rows - 1, columns - 1, np.array([4]), [1], 4.0, first_day=first, years=np.array([1980]), rate=3.0)
    top = np.nanargmax(sites.events[0, 0])
    assert sites.lnr[0, 0, 0, top] == pytest.approx(np.log(0.01) - np.log(27.0 / sites.threshold[0]))


def test_correlation_length_uses_the_lags_a_site_has():
    lags = np.array([100.0, 200.0, 400.0])
    means = np.array([[-0.2, np.nan, -0.1, np.nan], [-0.4, -0.5, np.nan, np.nan], [np.nan, np.nan, np.nan, np.nan]])
    length = correlation_length(means, lags)
    assert length[:3] == pytest.approx([500.0, 400.0, 1000.0])
    assert np.isnan(length[3])
    assert np.isnan(correlation_length(np.array([[0.1]]), np.array([100.0]))[0])


def test_tables_keep_each_events_window_start_day():
    rng = np.random.default_rng(8)
    first = np.datetime64("1979-10-01")
    cube = synthetic_cube(rng, 400, 9)
    rows, columns = np.divmod(np.arange(9), 3)
    sites = exceedance_tables(cube, rows - 1, columns - 1, np.array([4, 0]), [1], 4.0, first_day=first, years=np.array([1980]), rate=5.0)
    windows = cube[:-2].astype(np.float64) + cube[1:-1] + cube[2:]
    for i, column in enumerate((4, 0)):
        kept = sites.day[i] >= 0
        assert kept.sum() == 5
        assert np.allclose(windows[sites.day[i][kept], column], sites.events[i][kept])
    assert sites.subset(np.array([1])).day.shape == (1,) + sites.day.shape[1:]


@pytest.mark.parametrize("wet_days", [1, 2])
def test_a_short_storm_flanked_by_dry_days_is_one_event(wet_days):
    # Arrange: a dry year with storms of one or two wet days, each filling two or three windows with equal sums
    first = np.datetime64("1979-10-01")
    days = 366 + 2
    cube = np.zeros((days, 9), dtype=np.float32)
    storm_days = (20, 60, 100, 140, 180)
    for depth, day in zip((5.0, 4.0, 3.0, 2.0, 1.0), storm_days, strict=True):
        cube[day:day + wet_days, :] = depth / wet_days
    rows, columns = np.divmod(np.arange(9), 3)

    # Act
    sites = exceedance_tables(cube, rows - 1, columns - 1, np.array([4]), [1], 4.0, first_day=first, years=np.array([1980]),
                              rate=5.0)

    # Assert: each storm is kept once, at the earliest of its tied windows, and the threshold is the smallest storm
    kept = sites.events[0, 0][np.isfinite(sites.events[0, 0])]
    assert sorted(kept.tolist()) == pytest.approx([1.0, 2.0, 3.0, 4.0, 5.0])
    starts = np.sort(sites.day[0, 0][sites.day[0, 0] >= 0])
    assert starts.tolist() == [day - 3 + wet_days for day in storm_days]
    assert np.diff(starts).min() >= 7 // 2 + 1
    assert sites.threshold[0] == pytest.approx(1.0)


def test_kept_peaks_are_at_least_four_days_apart_on_a_random_record():
    # Arrange
    rng = np.random.default_rng(12)
    first = np.datetime64("1979-10-01")
    days = int((np.datetime64("1983-10-01") - first).astype(int)) + 3
    cube = synthetic_cube(rng, days, 9)
    cube[rng.uniform(size=cube.shape) < 0.3] = 0.0
    rows, columns = np.divmod(np.arange(9), 3)

    # Act
    sites = exceedance_tables(cube, rows - 1, columns - 1, np.arange(9), [1], 4.0, first_day=first, years=np.arange(1980, 1984),
                              rate=8.0)

    # Assert
    for i in range(9):
        starts = np.sort(sites.day[i][sites.day[i] >= 0])
        assert starts.size == 32 and np.diff(starts).min() >= 4


def test_tables_refuse_a_gap_in_the_years_and_a_site_short_of_peaks():
    # Arrange
    rng = np.random.default_rng(13)
    first = np.datetime64("1979-10-01")
    cube = synthetic_cube(rng, 3 * 366, 9)
    cube[:, 0] = 0.0
    rows, columns = np.divmod(np.arange(9), 3)

    # Act / Assert
    with pytest.raises(ValueError, match="consecutive water years"):
        exceedance_tables(cube, rows - 1, columns - 1, np.array([4]), [1], 4.0, first_day=first, years=np.array([1980, 1982]))
    with pytest.raises(ValueError, match=r"placements \[0\] hold fewer than"):
        exceedance_tables(cube, rows - 1, columns - 1, np.array([4, 0]), [1], 4.0, first_day=first, years=np.array([1980]), rate=10.0)


@pytest.mark.parametrize("k", [0.0, 1e-10, -1e-10])
def test_pot_growth_takes_the_gumbel_limit_at_zero_shape(k):
    # Arrange: exponential exceedances of scale a u over u at rate r give an annual-maximum Gumbel(u + a u ln r, a u)
    a, rate = 0.45, 10.0
    y = -np.log(-np.log(1.0 - AEPS))
    xi, alpha = 1.0 + a * np.log(rate), a
    expected = (xi + alpha * y) / (xi + alpha * np.euler_gamma)

    # Act / Assert
    assert pot_growth(a, k, rate, AEPS) == pytest.approx(expected, rel=1e-9)


def test_the_pot_growth_factor_is_continuous_through_zero_shape_and_undefined_without_a_mean():
    assert pot_growth(0.45, 1e-4, 10.0, AEPS) == pytest.approx(pot_growth(0.45, 0.0, 10.0, AEPS), rel=1e-3)
    assert np.isnan(pot_growth(0.45, -1.0, 10.0, AEPS)).all() and np.isnan(pot_growth(0.45, -1.5, 10.0, AEPS)).all()


def test_a_neighbour_short_of_peaks_gives_no_width_reading():
    # Arrange: the neighbour is wet only around the site's wettest day, too few peaks for a threshold at the rate.
    rng = np.random.default_rng(0)
    days = 3 * 366 + 10
    site = rng.gamma(0.4, 5.0, days)
    wettest = int(np.argmax(site))
    dry = np.zeros(days)
    dry[wettest - 2:wettest + 3] = site[wettest - 2:wettest + 3]
    cube = np.column_stack([site, dry])

    # Act
    sites = exceedance_tables(cube, np.array([0, 1]), np.array([0, 0]), np.array([0]), [1], 4.0,
                              first_day=np.datetime64("2000-10-01"), years=np.array([2001, 2002, 2003]), rate=5.0)

    # Assert: the short neighbour reads as missing, never as an infinite or undefined ratio.
    assert not np.isinf(sites.lnr).any()
    assert np.isnan(sites.lnr[0, 0]).all()


