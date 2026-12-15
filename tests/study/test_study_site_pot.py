"""Tests for POT events on the placement cube: the site rule, the domain rule, counted rates and the arrival tests."""

from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("scipy")

from stochastics.study.sst_steps.site_pot import (
    BIN_IN,
    arrival_ratio,
    day_water_years,
    dispersion,
    domain_event_mask,
    extremal_index,
    pooled_counts,
    rate_above,
    site_event_mask,
    year_blocks,
)


def brute_site_events(series: np.ndarray, days: int) -> list[int]:
    """The rule by its definition: deepest within plus or minus ``days - 1``, the earliest of equals, wet."""
    kept = []
    for d, value in enumerate(series):
        around = series[max(0, d - days + 1):d + days]
        before = series[max(0, d - days + 1):d]
        if value > 0 and value == around.max() and not (before == value).any():
            kept.append(d)
    return kept


def test_a_site_event_is_the_deepest_window_within_the_separation():
    series = np.array([0, 1, 3, 2, 0, 0, 0, 0, 5, 1, 4, 0], dtype=np.float32)
    mask = site_event_mask(series[:, None], 4)
    assert np.flatnonzero(mask[:, 0]).tolist() == [2, 8]


def test_two_peaks_exactly_the_separation_apart_are_both_events():
    series = np.array([0, 3, 0, 0, 0, 4, 0], dtype=np.float32)
    assert np.flatnonzero(site_event_mask(series[:, None], 4)[:, 0]).tolist() == [1, 5]


def test_equal_peaks_inside_the_separation_keep_the_earliest():
    series = np.array([0, 3, 0, 3, 0, 0, 0, 0, 0], dtype=np.float32)
    assert np.flatnonzero(site_event_mask(series[:, None], 4)[:, 0]).tolist() == [1]


def test_a_dry_day_is_never_an_event():
    assert not site_event_mask(np.zeros((30, 3), dtype=np.float32), 4).any()


@pytest.mark.parametrize("days", [1, 3, 4, 7])
def test_the_vectorized_rule_is_the_definition_on_every_column(days):
    rng = np.random.default_rng(days)
    depths = (rng.gamma(0.3, 1.0, size=(400, 5)) * (rng.random((400, 5)) < 0.4)).round(1).astype(np.float32)
    mask = site_event_mask(depths, days)
    for x in range(5):
        assert np.flatnonzero(mask[:, x]).tolist() == brute_site_events(depths[:, x], days)


def test_the_site_rule_does_not_depend_on_any_line():
    rng = np.random.default_rng(1)
    depths = (rng.gamma(0.3, 2.0, size=(800, 4))).astype(np.float32)
    whole = site_event_mask(depths, 4)
    cut = np.where(depths >= 2.0, depths, 0.0)
    above = site_event_mask(cut, 4)
    assert np.array_equal(whole & (depths >= 2.0), above & whole)


def test_a_domain_event_owns_every_placement_of_its_window():
    pytest.importorskip("stochastics")
    depths = np.array([[1, 5], [2, 1], [0, 0], [0, 0], [0, 0], [3, 1]], dtype=np.float32)
    mask = domain_event_mask(depths, 4)
    assert mask[:, 0].tolist() == mask[:, 1].tolist() == [True, False, False, False, False, True]


def test_two_storms_apart_in_space_are_two_site_events_and_one_domain_event():
    pytest.importorskip("stochastics")
    depths = np.zeros((10, 2), dtype=np.float32)
    depths[3, 0], depths[5, 1] = 6.0, 5.0
    assert site_event_mask(depths, 4).sum() == 2
    assert domain_event_mask(depths, 4).any(axis=1).sum() == 1


def test_a_water_year_starts_in_october():
    days = np.array(["1979-09-30", "1979-10-01", "2024-12-31"], dtype="datetime64[D]")
    assert day_water_years(days).tolist() == [1979, 1980, 2025]


def test_the_two_part_years_are_one_block():
    years = np.array([1979, 1979, 1980, 1981, 2024, 2025])
    blocks = year_blocks(years)
    assert blocks[0] == blocks[1] == blocks[-1]
    assert np.unique(blocks).size == 4
    assert blocks.min() == 0


def test_pooled_counts_bin_by_year_and_count_each_event_once():
    depths = np.array([[1.0, 2.0], [0.0, 2.004], [3.0, 0.0]], dtype=np.float32)
    mask = np.array([[True, True], [False, True], [True, False]])
    counts = pooled_counts(depths, mask, np.array([0, 0, 1]), total=2)
    assert counts.sum() == 4
    assert counts.shape[0] == 2
    assert counts[1].sum() == 1


def test_the_rate_is_a_count_and_the_mean_of_each_placements_own_rate():
    depths = np.array([[1.0, 2.0], [0.0, 2.0], [3.0, 0.0]], dtype=np.float32)
    mask = depths > 0
    counts = pooled_counts(depths, mask, np.array([0, 0, 1]), total=2)
    assert rate_above(counts, 1.5, years=10.0, placements=2) == pytest.approx((1 + 2) / 10 / 2)


def test_a_rate_above_is_strictly_above_at_a_bin_edge():
    depths = np.array([[1.0], [2.0]], dtype=np.float32)
    counts = pooled_counts(depths, depths > 0, np.array([0, 0]), total=1)
    assert rate_above(counts, 1.0, years=1.0, placements=1) == 1.0
    assert rate_above(counts, 1.0 - BIN_IN, years=1.0, placements=1) == 2.0


def test_dispersion_of_a_constant_count_is_zero_and_of_poisson_counts_near_one():
    assert dispersion(np.full(30, 4))[0] == 0.0
    rng = np.random.default_rng(3)
    value, p = dispersion(rng.poisson(5.0, size=2000))
    assert value == pytest.approx(1.0, abs=0.1) and p > 0.01


def test_dispersion_of_all_zero_counts_is_nan_with_a_nan_p():
    # Act: no events in any year, so the mean is zero
    value, p = dispersion(np.zeros(30))

    # Assert
    assert np.isnan(value) and np.isnan(p)


def test_extremal_index_reads_one_on_isolated_exceedances_and_a_half_on_pairs():
    rng = np.random.default_rng(4)
    times = np.sort(rng.choice(200000, size=2000, replace=False))
    assert extremal_index(times)[0] == pytest.approx(1.0, abs=0.08)
    paired = np.sort(np.r_[times, times + 1])
    paired = np.unique(paired)
    assert extremal_index(paired)[0] == pytest.approx(0.5, abs=0.06)


def seasonal_days(rng, rate: float, years: int = 45) -> np.ndarray:
    days = []
    for year in range(years):
        doy = rng.vonmises(0.0, 1.5, size=rng.poisson(rate)) / (2 * np.pi) * 365.25 + 182.6
        days.extend(year * 365.25 + doy)
    return np.sort(np.array(days))


def dead_time(days: np.ndarray, separation: float) -> np.ndarray:
    kept = [days[0]]
    for day in days[1:].tolist():
        if day - kept[-1] >= separation:
            kept.append(day)
    return np.array(kept)


@pytest.mark.parametrize("rate", [4.0, 8.0, 16.0, 30.0])
def test_arrival_ratio_reads_one_on_seasonal_poisson_arrivals_with_dead_time(rate):
    ratios = [arrival_ratio(dead_time(seasonal_days(np.random.default_rng(seed), rate), 4.0), separation_days=4, years=45.0)[0] for seed in range(40)]
    assert np.mean(ratios) == pytest.approx(1.0, abs=0.04)


def test_arrival_ratio_sees_storm_families():
    rng = np.random.default_rng(6)
    days = []
    for year in range(45):
        for start in np.sort(rng.uniform(0, 300, size=4)):
            days.extend((year * 365.25 + start, year * 365.25 + start + 6))
    ratio, p = arrival_ratio(np.sort(np.array(days)), separation_days=4, years=45.0)
    assert ratio > 1.5 and p < 0.01


def test_a_depth_beyond_the_bins_counts_in_the_last_bin_everywhere():
    pytest.importorskip("stochastics")
    # Arrange: one pair of 31 in, beyond the 30 in the bins hold.
    from stochastics.study.sst_steps import pot_score, site_pot

    depths = np.array([[31.0, 2.0]])

    # Act
    pooled = site_pot.pooled_counts(depths, np.ones_like(depths, dtype=bool), np.array([0]))
    curve = pot_score.rows_curve([depths[0]], years=1.0)

    # Assert
    assert site_pot.depth_bins(np.array([31.0, 30.0, 0.0])).tolist() == [site_pot.BINS, site_pot.BINS, 0]
    assert pooled.sum() == 2 and pooled[0, site_pot.BINS] == 1
    assert site_pot.rate_above(pooled, 29.0, years=1.0, placements=1) == 1.0
    assert curve[2900] == 0.5 and pot_score.rate_at(curve, 31.0) == curve[-1]


def test_extremal_index_is_undefined_below_two_exceedances():
    # Arrange / Act / Assert: no gap exists to estimate from, so the index and its run are NaN.
    for times in (np.array([], dtype=np.int64), np.array([5])):
        theta, run = extremal_index(times)
        assert np.isnan(theta) and np.isnan(run)
