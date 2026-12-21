"""Tests for the GPD on binned pooled depths: the fit, the block score test of the threshold, and the ladder."""

from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("scipy")
pytest.importorskip("stochastics")

from scipy import stats

from stochastics.study.sst_steps.pot_fit import fit_gpd, ladder, modified_scale, score_test, select_threshold
from stochastics.study.sst_steps.site_pot import BIN_IN, BINS, depth_bins


def table_of(values: np.ndarray, blocks: np.ndarray, total: int) -> np.ndarray:
    bins = np.ceil(np.round(values / BIN_IN, 6)).astype(np.int64)
    bins = bins[bins <= BINS]
    table = np.zeros((total, BINS + 1), dtype=np.int64)
    np.add.at(table, (blocks[:bins.size], bins), 1)
    return table


def gpd_sample(rng, xi: float, sigma: float, size: int, u: float = 0.0) -> np.ndarray:
    return u + stats.genpareto.rvs(xi, scale=sigma, size=size, random_state=rng)


@pytest.mark.parametrize("xi,sigma", [(-0.1, 1.2), (0.0, 1.0), (0.1, 0.8)])
def test_the_binned_fit_recovers_a_gpd(xi, sigma):
    rng = np.random.default_rng(11)
    values = gpd_sample(rng, xi, sigma, 60000, 2.0)
    fitted = fit_gpd(table_of(values, np.zeros(values.size, dtype=np.int64), 1).sum(axis=0), 2.0)
    assert fitted[0] == pytest.approx(xi, abs=0.02)
    assert fitted[1] == pytest.approx(sigma, rel=0.03)


def test_the_binned_fit_is_the_fit_of_the_values():
    rng = np.random.default_rng(12)
    values = gpd_sample(rng, 0.05, 1.1, 8000, 2.0)
    binned = fit_gpd(table_of(values, np.zeros(values.size, dtype=np.int64), 1).sum(axis=0), 2.0)
    xi, _, sigma = stats.genpareto.fit(values - 2.0, floc=0.0)
    assert binned[0] == pytest.approx(xi, abs=0.004)
    assert binned[1] == pytest.approx(sigma, rel=0.004)


def test_threshold_stability_of_the_modified_scale():
    rng = np.random.default_rng(13)
    values = gpd_sample(rng, 0.1, 1.0, 400000, 1.0)
    pooled = table_of(values, np.zeros(values.size, dtype=np.int64), 1).sum(axis=0)
    low, high = fit_gpd(pooled, 1.0), fit_gpd(pooled, 3.0)
    assert high[0] == pytest.approx(low[0], abs=0.025)
    assert modified_scale(*high, 3.0) == pytest.approx(modified_scale(*low, 1.0), abs=0.06)


def block_sample(rng, xi: float, sigma: float, years: int, copies: int, events: int, u: float = 0.0):
    """Each event is seen at ``copies`` placements with nearly the same depth: dependent pairs, as a storm gives."""
    values, blocks = [], []
    for year in range(years):
        base = gpd_sample(rng, xi, sigma, rng.poisson(events), u)
        noisy = np.repeat(base, copies) * rng.uniform(0.97, 1.0, size=base.size * copies)
        values.append(noisy[noisy >= u])
        blocks.append(np.full(values[-1].size, year))
    return np.concatenate(values), np.concatenate(blocks)


def test_the_block_score_test_passes_a_true_gpd_on_dependent_pairs_about_as_often_as_it_should():
    candidates = (1.0, 1.5, 2.0, 3.0, 4.0)
    p_values = []
    for seed in range(60):
        rng = np.random.default_rng(seed)
        values, blocks = block_sample(rng, 0.0, 1.0, 46, 40, 20, 1.0)
        p_values.append(score_test(table_of(values, blocks, 46), candidates)[2])
    assert np.mean(np.array(p_values) < 0.10) <= 0.25


def test_a_plain_count_would_reject_those_pairs_so_the_blocks_matter():
    rng = np.random.default_rng(1)
    values, blocks = block_sample(rng, 0.0, 1.0, 46, 40, 20, 1.0)
    table = table_of(values, blocks, 46)
    each_pair_own_block = table.sum(axis=0)[None]
    assert score_test(table, (1.0, 1.5, 2.0, 3.0, 4.0))[2] > score_test(each_pair_own_block, (1.0, 1.5, 2.0, 3.0, 4.0), blocked=False)[2]


def test_the_block_score_test_finds_a_change_of_shape():
    rng = np.random.default_rng(7)
    low = gpd_sample(rng, -0.45, 0.6, 18000, 0.5)
    low = low[low < 2.0]
    high = gpd_sample(rng, 0.25, 1.0, 9000, 2.0)
    values = np.r_[low, high]
    blocks = rng.integers(0, 46, size=values.size)
    table = table_of(values, blocks, 46)
    assert score_test(table, (0.5, 1.0, 1.5, 2.0, 3.0, 4.0))[2] < 0.01
    assert score_test(table, (2.0, 3.0, 4.0, 5.0))[2] > 0.05


def test_the_score_test_with_one_candidate_has_no_degrees_of_freedom_and_a_nan_p():
    # Arrange: a true GPD and a single candidate, so no shape change is tested
    rng = np.random.default_rng(5)
    values = gpd_sample(rng, 0.0, 1.0, 5000, 1.0)
    table = table_of(values, rng.integers(0, 46, size=values.size), 46)

    # Act
    _, freedom, p = score_test(table, (1.0,))

    # Assert
    assert freedom == 0 and np.isnan(p)


CENSOR_IN = (BINS - 1) * BIN_IN
"""The lower edge of the last bin, which also holds every deeper depth: all a depth there tells is that it exceeds this."""


def counts_of(values: np.ndarray) -> np.ndarray:
    """Pooled counts by the recipe's own binning rule, which puts every depth above the top edge in the last bin."""
    return np.bincount(depth_bins(values), minlength=BINS + 1)


def test_depths_above_the_top_bin_are_censored_and_the_fit_recovers_the_gpd():
    # Arrange: a GPD above 10 in whose tail puts a few percent of the depths beyond the bins
    xi, sigma, u = 0.3, 4.0, 10.0
    values = gpd_sample(np.random.default_rng(21), xi, sigma, 60000, u)
    counts = counts_of(values)
    clamped_xi, _, _ = stats.genpareto.fit(np.minimum(values, CENSOR_IN + 0.5 * BIN_IN) - u, floc=0.0)

    # Act
    fitted = fit_gpd(counts, u)

    # Assert: the overflow is material, the clamp read as exact depths biases the shape, the censored fit does not
    assert counts[BINS] > 0.03 * values.size
    assert abs(clamped_xi - xi) > 0.05
    assert fitted[0] == pytest.approx(xi, abs=0.02)
    assert fitted[1] == pytest.approx(sigma, rel=0.03)


def test_the_score_test_passes_a_true_gpd_whose_tail_runs_past_the_bins():
    # Arrange: dependent pairs from one GPD with a few percent of them beyond the bins
    candidates = (10.0, 12.0, 15.0, 20.0)
    p_values, overflow = [], []
    for seed in range(30):
        rng = np.random.default_rng(seed)
        values, blocks = block_sample(rng, 0.3, 4.0, 46, 10, 20, 10.0)
        table = np.zeros((46, BINS + 1), dtype=np.int64)
        np.add.at(table, (blocks, depth_bins(values)), 1)
        overflow.append(table[:, BINS].sum() / values.size)

        # Act
        p_values.append(score_test(table, candidates)[2])

    # Assert
    assert np.mean(overflow) > 0.03
    assert np.mean(np.array(p_values) < 0.10) <= 0.25


def test_select_threshold_takes_the_lowest_candidate_that_passes():
    assert select_threshold([(1.0, 0.01), (1.5, 0.09), (2.0, 0.2), (2.5, 0.04)]) == 2.0
    assert select_threshold([(1.0, 0.01)]) is None


def test_the_ladder_carries_the_counted_rate_and_year_block_bands():
    rng = np.random.default_rng(9)
    values, blocks = block_sample(rng, 0.0, 1.0, 46, 10, 20, 1.0)
    rows = ladder(table_of(values, blocks, 46), (1.0, 2.0, 3.0), years=46.0, placements=10, draws=40, seed=3)
    assert [r["u"] for r in rows] == [1.0, 2.0, 3.0]
    assert rows[0]["rate"] == pytest.approx(values.size / 460, rel=0.001)
    assert rows[0]["xi_lo"] < rows[0]["xi"] < rows[0]["xi_hi"]
    assert rows[0]["scale_star_lo"] < rows[0]["scale_star"] < rows[0]["scale_star_hi"]


def test_the_ladder_leaves_out_a_resample_with_no_exceedance_of_a_sparse_threshold():
    # Arrange: an exponential body below 3 in, and deeper pairs in three of 45 blocks only, so some block resamples
    # draw none of them.
    rng = np.random.default_rng(11)
    body = np.minimum(rng.exponential(0.6, size=4000), 2.9)
    body_blocks = rng.integers(0, 45, size=body.size)
    deep = 3.0 + rng.exponential(0.8, size=30)
    deep_blocks = np.repeat([4, 17, 33], 10)
    table = table_of(np.r_[body, deep], np.r_[body_blocks, deep_blocks], 45)
    assert np.isnan(fit_gpd(np.zeros(BINS + 1), 3.0)).all()
    # Act
    rows = ladder(table, (1.0, 3.0), years=45.0, placements=1, draws=200, seed=5)
    # Assert: both rungs are fitted, and the sparse rung's bands come from the resamples that held an exceedance.
    assert [row["u"] for row in rows] == [1.0, 3.0]
    for row in rows:
        assert np.isfinite([row["xi"], row["sigma"], row["xi_lo"], row["xi_hi"], row["scale_star_lo"], row["scale_star_hi"]]).all()
        assert row["xi_lo"] <= row["xi_hi"] and row["rate_lo"] <= row["rate"] <= row["rate_hi"] or row["u"] == 3.0
