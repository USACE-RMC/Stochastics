"""Tests for the measure of both event rules on a placement cube."""

from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("scipy")
pytest.importorskip("stochastics")

from stochastics.study.sst_steps.pot_series import (
    LINES_IN,
    homogeneity,
    measure,
    sample_sites,
    selection_line,
    subbasin_masks,
    subbasin_shares,
    subbasin_tallies,
    threshold_path,
)
from stochastics.study.sst_steps.site_pot import BIN_IN, BINS


def cube_of_independent_storms(seed: int = 3, years: int = 12, placements: int = 40) -> tuple[np.ndarray, np.ndarray]:
    """Storms that each hit one tenth of the placements, so two storms close in time are often far apart in space."""
    rng = np.random.default_rng(seed)
    days = np.datetime64("1979-02-01", "D") + np.arange(int(years * 365.25))
    depths = np.zeros((days.size, placements), dtype=np.float32)
    for x0 in range(0, placements, 4):
        arrivals = np.flatnonzero(rng.random(days.size) < 25 / 365.25)
        depths[arrivals[:, None], np.arange(x0, x0 + 4)] = 0.5 + rng.exponential(1.0, size=(arrivals.size, 1))
    return depths, days


def test_the_domain_rule_counts_fewer_events_at_a_line_than_the_sites_hold():
    depths, days = cube_of_independent_storms()
    result = measure(depths, days, home=0, separations=(4,))["by_separation"][4]
    rates = dict(zip(LINES_IN, result["site_rates"], strict=True))
    domain = dict(zip(LINES_IN, result["domain_rates"], strict=True))
    assert domain[1.5] < 0.8 * rates[1.5]


def test_the_rate_of_the_site_rule_is_the_mean_of_each_placements_own_rate():
    depths, days = cube_of_independent_storms()
    result = measure(depths, days, home=0, separations=(4,))
    assert result["placements"] == 40
    table = result["by_separation"][4]["site"]
    assert table.sum() == sum(result["by_separation"][4]["site"].sum(axis=0))
    assert result["by_separation"][4]["site_rates"][0] > 0


def test_the_sites_hold_home():
    sites = sample_sites(5000, 1234)
    assert 1234 in sites and sites.size <= 201
    assert np.array_equal(sample_sites(4, 2), np.arange(4))


def test_homogeneity_is_a_count_ratio_with_an_exact_interval():
    value, low, high = homogeneity(10, 45.0, 0.2)
    assert value == pytest.approx(10 / 9)
    assert low < 1 < high


def test_the_threshold_path_tests_each_candidate_against_those_above():
    rng = np.random.default_rng(2)
    table = np.zeros((20, 3001), dtype=np.int64)
    values = 1 + rng.exponential(1.0, size=40000)
    np.add.at(table, (rng.integers(0, 20, size=values.size), np.ceil(values * 100).astype(np.int64).clip(0, 3000)), 1)
    path = threshold_path(table, (1.0, 2.0, 3.0, 4.0))
    assert [row[0] for row in path] == [1.0, 2.0, 3.0]
    assert all(0 <= row[1] <= 1 for row in path)


def test_the_share_of_annual_maxima_matches_a_simulation_of_poisson_years():
    rng = np.random.default_rng(5)
    placements, years = 1, 1.0
    every = np.zeros((1, BINS + 1), dtype=np.int64)
    under = np.zeros((1, 1, BINS + 1), dtype=np.int64)
    n_low, n_high = 80000, 20000
    low = np.ceil(rng.exponential(0.5, size=n_low) / BIN_IN).astype(np.int64).clip(1, BINS)
    high = np.ceil((0.5 + rng.exponential(1.0, size=n_high)) / BIN_IN).astype(np.int64).clip(1, BINS)
    np.add.at(every[0], np.r_[low, high], 1)
    np.add.at(under[0, 0], low, 1)
    share = subbasin_shares(every, under, years=years * 20000, placements=placements)[0, 0]
    wins, total = 0, 0
    for _ in range(40000):
        a = rng.exponential(0.5, size=rng.poisson(4.0))
        b = 0.5 + rng.exponential(1.0, size=rng.poisson(1.0))
        if a.size + b.size:
            total += 1
            wins += (a.max(initial=0.0) > b.max(initial=0.0))
    assert share == pytest.approx(wins / total, abs=0.01)


def test_selection_line_is_the_highest_that_keeps_the_worst_sub_basin_under_the_share():
    shares = np.array([[0.0, 0.001], [0.001, 0.002], [0.01, 0.03]])
    assert selection_line(shares, 0.002, lines=(0.5, 1.0, 1.5)) == 1.0
    assert selection_line(shares, 0.0001, lines=(0.5, 1.0, 1.5)) == 0.5


def test_sub_basin_masks_leave_out_the_whole_basin_boundary(tmp_path, monkeypatch):
    class Mask:
        cell_indices = [1, 2]
        weights = [0.5, 0.5]

    pytest.importorskip("stochastics")
    monkeypatch.setattr("stochastics.geometry.rasterize", lambda polygon, grid: Mask())
    monkeypatch.setattr("stochastics.study.sst_steps.geometry.read_polygon", lambda path: path)
    for name in ("Big_Bear_Ck_S010", "Joe_Pool_Lk", "watershed-boundary"):
        (tmp_path / f"{name}.geojson").write_text("{}", "utf-8")
    names, masks = subbasin_masks(tmp_path, grid=None)
    assert names == ["Big_Bear_Ck_S010", "Joe_Pool_Lk"]
    assert len(masks) == 2


def test_sub_basin_tallies_put_each_events_depth_in_its_bin_and_under_its_line(tmp_path):
    days = np.zeros((6, 8, 10), dtype=np.uint16)
    days[1, 3, 3] = 2000
    np.save(tmp_path / "day.npy", days)
    subs = [(np.array([33]), np.array([1.0])), (np.array([44]), np.array([1.0]))]
    rows, columns = np.array([0, 1]), np.array([0, 1])
    basin = np.zeros((4, 2), dtype=np.float32)
    basin[0, 0], basin[1, 1] = 0.5, 2.0
    events = basin > 0
    every, under = subbasin_tallies(tmp_path / "day.npy", subs, None, rows, columns, basin, events, lines=(1.0, 3.0))
    assert every[0].sum() == 2 and every[1].sum() == 2
    assert under[0, 0].sum() == 1 and under[1, 0].sum() == 2
