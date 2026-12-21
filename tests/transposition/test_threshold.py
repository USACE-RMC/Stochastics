"""Tests for the GPD threshold by the blocked score test: the binning, the binned fit with its censored last bin, the
score test on dependent values, and the selection of a threshold for scalar values by year."""

from __future__ import annotations

import math

import numpy as np
import pytest
from scipy import stats

from stochastics.transposition import threshold as T

W = 0.01
"""The bin width of the tests (inches)."""

BINS = 3000
"""The open last bin's index: depths above 29.99 in are censored there."""

CENSOR = (BINS - 1) * W
"""The censoring edge of the last bin."""


def table_of(values: np.ndarray, blocks: np.ndarray, total: int) -> np.ndarray:
    return T.binned_counts(values, blocks, bin_width=W, bins=BINS, block_count=total)


def gpd_sample(rng, xi: float, sigma: float, size: int, u: float = 0.0) -> np.ndarray:
    return u + stats.genpareto.rvs(xi, scale=sigma, size=size, random_state=rng)


def block_sample(rng, xi: float, sigma: float, years: int, copies: int, events: int, u: float = 0.0):
    """Each event is seen ``copies`` times at nearly the same depth: dependent values, as a storm's placements give."""
    values, blocks = [], []
    for year in range(years):
        base = gpd_sample(rng, xi, sigma, rng.poisson(events), u)
        noisy = np.repeat(base, copies) * rng.uniform(0.97, 1.0, size=base.size * copies)
        values.append(noisy[noisy >= u])
        blocks.append(np.full(values[-1].size, year))
    return np.concatenate(values), np.concatenate(blocks)


def test_bins_hold_their_upper_edge_and_the_last_bin_every_deeper_value():
    # Arrange
    values = np.array([0.0, 0.01, 0.010000001, 0.015, 29.99, 30.0, 45.0])

    # Act
    table = T.binned_counts(values, np.zeros(values.size, dtype=np.int64), bin_width=W, bins=BINS)

    # Assert: (i - 1) w < x <= i w, the ratio rounded to six decimals, and everything above 29.99 in the last bin
    assert table.shape == (1, BINS + 1)
    assert table[0, 0] == 1 and table[0, 1] == 2 and table[0, 2] == 1
    assert table[0, BINS - 1] == 1 and table[0, BINS] == 2


@pytest.mark.parametrize(("values", "blocks", "message"), [
    ([1.0, -0.5], [0, 0], "non-negative"),
    ([1.0, np.nan], [0, 0], "finite"),
    ([1.0], [0, 1], "one length"),
    ([1.0], [3], r"\[0, 2\)"),
])
def test_binning_refuses_bad_values(values, blocks, message):
    with pytest.raises(ValueError, match=message):
        T.binned_counts(values, blocks, bin_width=W, bins=10, block_count=2 if message.startswith(r"\[") else None)


@pytest.mark.parametrize("xi,sigma", [(-0.1, 1.2), (0.0, 1.0), (0.1, 0.8)])
def test_the_binned_fit_recovers_a_gpd(xi, sigma):
    values = gpd_sample(np.random.default_rng(11), xi, sigma, 60000, 2.0)
    fitted = T.fit_binned_gpd(table_of(values, np.zeros(values.size, dtype=np.int64), 1).sum(axis=0), 2.0, bin_width=W, bins=BINS)
    assert fitted[0] == pytest.approx(xi, abs=0.02)
    assert fitted[1] == pytest.approx(sigma, rel=0.03)


def test_the_binned_fit_is_the_fit_of_the_values():
    values = gpd_sample(np.random.default_rng(12), 0.05, 1.1, 8000, 2.0)
    binned = T.fit_binned_gpd(table_of(values, np.zeros(values.size, dtype=np.int64), 1).sum(axis=0), 2.0, bin_width=W, bins=BINS)
    xi, _, sigma = stats.genpareto.fit(values - 2.0, floc=0.0)
    assert binned[0] == pytest.approx(xi, abs=0.004)
    assert binned[1] == pytest.approx(sigma, rel=0.004)


def test_depths_above_the_top_bin_are_censored_and_the_fit_recovers_the_gpd():
    # Arrange: a GPD above 10 in whose tail puts a few percent of the depths beyond the bins
    xi, sigma, u = 0.3, 4.0, 10.0
    values = gpd_sample(np.random.default_rng(21), xi, sigma, 60000, u)
    counts = table_of(values, np.zeros(values.size, dtype=np.int64), 1).sum(axis=0)
    clamped_xi, _, _ = stats.genpareto.fit(np.minimum(values, CENSOR + 0.5 * W) - u, floc=0.0)

    # Act
    fitted = T.fit_binned_gpd(counts, u, bin_width=W, bins=BINS)

    # Assert: the overflow is material, the clamp read as exact depths biases the shape, the censored fit does not
    assert counts[BINS] > 0.03 * values.size
    assert abs(clamped_xi - xi) > 0.05
    assert fitted[0] == pytest.approx(xi, abs=0.02)
    assert fitted[1] == pytest.approx(sigma, rel=0.03)


@pytest.mark.parametrize("xi,sigma", [(0.2, 3.0), (-0.1, 5.0), (0.0, 4.0)])
def test_the_log_likelihood_reads_the_last_bin_as_censored(xi, sigma):
    # Arrange: hand-placed counts above 10 in, seven of them in the last bin
    u = 10.0
    exact_bins, exact_counts = np.array([1003, 1250, 1871, 2400, 2999]), np.array([4, 3, 2, 1, 1])
    counts = np.zeros(BINS + 1, dtype=np.int64)
    counts[exact_bins] = exact_counts
    counts[BINS] = 7
    midpoints = (exact_bins - 0.5) * W - u
    expected = (exact_counts * stats.genpareto.logpdf(midpoints, xi, scale=sigma)).sum() + 7 * stats.genpareto.logsf(CENSOR - u, xi, scale=sigma)

    # Act
    actual = -T._negative_log_likelihood(np.array([np.log(sigma), xi]), *T._excesses(counts, u, W, BINS))

    # Assert
    assert actual == pytest.approx(expected, rel=1e-12)


@pytest.mark.parametrize("xi,sigma", [(0.2, 3.0), (-0.1, 5.0), (0.0, 4.0)])
def test_the_piecewise_model_with_one_shape_is_one_gpd(xi, sigma):
    # Arrange: four cuts that all carry the same shape, so the piecewise model is one GPD above the first
    cuts = np.array([10.0, 12.0, 15.0, 20.0])
    depths = np.array([10.0, 11.0, 13.5, 19.0, CENSOR])
    parameters = np.r_[np.log(sigma), np.full(cuts.size, xi)]

    # Act
    survival = T._piecewise(parameters, depths, cuts, False)
    density = T._piecewise(parameters, depths, cuts, True)

    # Assert
    np.testing.assert_allclose(survival, stats.genpareto.logsf(depths - 10.0, xi, scale=sigma), rtol=1e-12, atol=1e-14)
    np.testing.assert_allclose(density, stats.genpareto.logpdf(depths - 10.0, xi, scale=sigma), rtol=1e-12, atol=1e-14)


def test_the_block_score_test_passes_a_true_gpd_on_dependent_values_about_as_often_as_it_should():
    candidates = (1.0, 1.5, 2.0, 3.0, 4.0)
    p_values = []
    for seed in range(60):
        values, blocks = block_sample(np.random.default_rng(seed), 0.0, 1.0, 46, 40, 20, 1.0)
        p_values.append(T.score_test(table_of(values, blocks, 46), candidates, bin_width=W, bins=BINS)[2])
    assert np.mean(np.array(p_values) < 0.10) <= 0.25


def test_a_plain_count_would_reject_those_values_so_the_blocks_matter():
    values, blocks = block_sample(np.random.default_rng(1), 0.0, 1.0, 46, 40, 20, 1.0)
    table = table_of(values, blocks, 46)
    candidates = (1.0, 1.5, 2.0, 3.0, 4.0)
    blocked = T.score_test(table, candidates, bin_width=W, bins=BINS)[2]
    plain = T.score_test(table.sum(axis=0)[None], candidates, bin_width=W, bins=BINS, blocked=False)[2]
    assert blocked > plain


def test_the_block_score_test_finds_a_change_of_shape():
    rng = np.random.default_rng(7)
    low = gpd_sample(rng, -0.45, 0.6, 18000, 0.5)
    low = low[low < 2.0]
    high = gpd_sample(rng, 0.25, 1.0, 9000, 2.0)
    values = np.r_[low, high]
    table = table_of(values, rng.integers(0, 46, size=values.size), 46)
    assert T.score_test(table, (0.5, 1.0, 1.5, 2.0, 3.0, 4.0), bin_width=W, bins=BINS)[2] < 0.01
    assert T.score_test(table, (2.0, 3.0, 4.0, 5.0), bin_width=W, bins=BINS)[2] > 0.05


def test_the_score_test_with_one_candidate_has_no_degrees_of_freedom_and_a_nan_p():
    rng = np.random.default_rng(5)
    values = gpd_sample(rng, 0.0, 1.0, 5000, 1.0)
    _, freedom, p = T.score_test(table_of(values, rng.integers(0, 46, size=values.size), 46), (1.0,), bin_width=W, bins=BINS)
    assert freedom == 0 and np.isnan(p)


def test_the_score_test_passes_a_true_gpd_whose_tail_runs_past_the_bins():
    candidates = (10.0, 12.0, 15.0, 20.0)
    p_values, overflow = [], []
    for seed in range(30):
        values, blocks = block_sample(np.random.default_rng(seed), 0.3, 4.0, 46, 10, 20, 10.0)
        table = table_of(values, blocks, 46)
        overflow.append(table[:, BINS].sum() / values.size)
        p_values.append(T.score_test(table, candidates, bin_width=W, bins=BINS)[2])
    assert np.mean(overflow) > 0.03
    assert np.mean(np.array(p_values) < 0.10) <= 0.25


def test_select_threshold_takes_the_lowest_candidate_that_passes():
    assert T.select_threshold([(1.0, 0.01), (1.5, 0.09), (2.0, 0.2), (2.5, 0.04)]) == 2.0
    assert T.select_threshold([(1.0, 0.01)]) is None


def test_score_test_threshold_of_storm_depths_finds_where_the_tail_turns_gpd():
    # Arrange: storm depths that are not GPD below 2 in and GPD above it, 20 a year over 45 years
    rng = np.random.default_rng(3)
    low = rng.uniform(0.5, 2.0, size=600)
    high = gpd_sample(rng, 0.1, 0.8, 300, 2.0)
    values = np.r_[low, high]
    years = rng.integers(0, 45, size=values.size)

    # Act
    selection = T.score_test_threshold(values, years, (0.5, 1.0, 1.5, 2.0, 2.5, 3.0), bin_width=W, block_count=45)

    # Assert: the threshold is one of the GPD candidates; the record carries its path
    assert selection.threshold in (2.0, 2.5)
    record = selection.to_dict()
    assert record["method"] == "score-test" and record["blocks"] == 45 and len(record["path"]) == 5
    assert [u for u, _ in record["path"]] == [0.5, 1.0, 1.5, 2.0, 2.5]


@pytest.mark.parametrize(("candidates", "message"), [((1.0,), "at least two"), ((2.0, 1.0), "ascending"),
                                                     ((1.0, 1.005), "whole number")])
def test_score_test_threshold_refuses_bad_candidates(candidates, message):
    with pytest.raises(ValueError, match=message):
        T.score_test_threshold([1.0, 2.0], [0, 1], candidates, bin_width=W)


def test_a_thin_segment_reads_an_undefined_p_instead_of_a_tiny_one():
    # Arrange: plenty of values below 3 in, but only two above it, the last candidate's open segment
    rng = np.random.default_rng(9)
    body = gpd_sample(rng, 0.0, 0.5, 400, 1.0)
    values = np.r_[body[body <= 3.0], 3.5, 4.2]
    years = np.arange(values.size) % 45

    # Act
    selection = T.score_test_threshold(values, years, (1.0, 2.0, 3.0), bin_width=W, block_count=45)

    # Assert: every candidate tests the thin segment above 3 in, so none reads a p
    assert all(np.isnan(p) for _, p in selection.path)
    assert selection.threshold is None
    assert all(p is None for _, p in selection.to_dict()["path"])


def test_unit_weights_count_like_the_unweighted_table_and_weights_add_per_bin():
    # Arrange
    values = np.array([0.5, 0.5, 1.2, 3.0])
    blocks = np.array([0, 0, 1, 1])

    # Act
    counts = T.binned_counts(values, blocks, bin_width=W, bins=BINS)
    unit = T.binned_counts(values, blocks, bin_width=W, bins=BINS, weights=np.ones(4))
    weighted = T.binned_counts(values, blocks, bin_width=W, bins=BINS, weights=[0.25, 0.5, 2.0, 0.0])

    # Assert: a weighted table is float and sums the weights of each bin
    assert counts.dtype == np.int64 and unit.dtype == np.float64
    assert np.array_equal(unit, counts.astype(np.float64))
    assert weighted[0, 50] == 0.75 and weighted[1, 120] == 2.0 and weighted[1, 300] == 0.0


@pytest.mark.parametrize(("weights", "message"), [([1.0, -1.0], "weights"), ([1.0, np.nan], "weights"),
                                                  ([1.0], "weights")])
def test_binning_refuses_bad_weights(weights, message):
    with pytest.raises(ValueError, match=message):
        T.binned_counts([1.0, 2.0], [0, 0], bin_width=W, bins=10, weights=weights)


def test_the_weighted_score_test_is_scale_free_and_unit_weights_match_the_unweighted_test():
    # Arrange: dependent GPD values with arbitrary positive weights
    rng = np.random.default_rng(21)
    values, blocks = block_sample(rng, 0.1, 0.6, 45, 4, 6, 1.0)
    weights = rng.uniform(0.2, 3.0, size=values.size)
    candidates = (1.0, 1.5, 2.0, 2.5)

    # Act
    plain = T.score_test_threshold(values, blocks, candidates, bin_width=W, block_count=45)
    unit = T.score_test_threshold(values, blocks, candidates, bin_width=W, block_count=45, weights=np.ones(values.size))
    weighted = T.score_test_threshold(values, blocks, candidates, bin_width=W, block_count=45, weights=weights)
    scaled = T.score_test_threshold(values, blocks, candidates, bin_width=W, block_count=45, weights=weights * 1e-6)

    # Assert: unit weights give the unweighted path; a common factor on the weights leaves every p unchanged
    assert [p for _, p in unit.path] == pytest.approx([p for _, p in plain.path], rel=1e-9)
    assert [p for _, p in scaled.path] == pytest.approx([p for _, p in weighted.path], rel=1e-4)
    assert weighted.path != plain.path


def test_a_segment_of_many_placements_of_two_storms_is_not_identified():
    # Arrange: well-spread values below 2.5 (one storm each), and above it 24 placements of only two storms
    rng = np.random.default_rng(23)
    values, blocks = block_sample(rng, 0.1, 0.6, 45, 1, 6, 1.0)
    keep = values <= 2.5
    values, blocks = values[keep], blocks[keep]
    deep = np.linspace(2.6, 3.4, 24)
    values, blocks = np.r_[values, deep], np.r_[blocks, np.repeat([3, 17], 12)]
    groups = np.r_[np.arange(keep.sum()), np.repeat([10_000, 10_001], 12)]
    weights = np.ones(values.size)
    candidates = (1.0, 1.5, 2.0, 2.5)

    # Act
    pooled = T.score_test_threshold(values, blocks, candidates, bin_width=W, block_count=45, weights=weights)
    grouped = T.score_test_threshold(values, blocks, candidates, bin_width=W, block_count=45, weights=weights,
                                     groups=groups)

    # Assert: counted as pairs the top segment looks identified; counted as storms it holds two, so every p is NaN
    assert all(math.isfinite(p) for _, p in pooled.path)
    assert all(math.isnan(p) for _, p in grouped.path) and grouped.threshold is None


def test_groups_must_match_the_values():
    with pytest.raises(ValueError, match="groups"):
        T.score_test_threshold([1.0, 2.0, 3.0], [0, 1, 2], (1.0, 2.0), bin_width=W, groups=[0, 1])


def test_a_line_whose_score_test_is_singular_reads_untestable(monkeypatch):
    # A high line with too few exceedances gives a singular information matrix: its p is NaN, and the lower lines keep theirs.
    from stochastics.transposition import threshold as T

    def score_test(table, candidates, *, bin_width, bins):
        if candidates[0] >= 2.0:
            raise np.linalg.LinAlgError("Singular matrix")
        return 1.0, 1, 0.5

    monkeypatch.setattr(T, "score_test", score_test)
    path = T.threshold_path(np.ones((2, 7)), [1.0, 1.5, 2.0, 2.5], bin_width=0.5, bins=6)
    assert [c for c, _ in path] == [1.0, 1.5, 2.0] and [p for _, p in path][:2] == [0.5, 0.5] and np.isnan(path[2][1])


def test_a_line_with_no_values_above_it_is_left_out_of_every_test():
    # A top line above every value adds a column of zeros to each test it joins, so it would leave every line untestable; it is dropped,
    # and the lines below are tested against the lines that hold values.
    rng = np.random.default_rng(3)
    bins, width = 400, 0.01
    values = 0.5 + rng.exponential(0.4, 4000)
    values = values[values < 3.0]
    table = np.zeros((40, bins + 1))
    for k, v in enumerate(values):
        table[k % 40, min(int(v / width) + 1, bins)] += 1
    path = T.threshold_path(table, [0.5, 1.0, 1.5, 2.0, 3.5], bin_width=width, bins=bins)
    assert [c for c, _ in path] == [0.5, 1.0, 1.5, 2.0]
    assert all(np.isfinite(p) for _, p in path[:3]) and np.isnan(path[3][1])


def test_the_numerics_simplex_fit_is_at_least_as_likely_as_the_scipy_fit_it_replaced() -> None:
    """fit_binned_gpd's Nelder-Mead is Numerics'; it reaches the likelihood of SciPy's simplex or better."""
    from scipy import optimize

    rng = np.random.default_rng(11)
    for xi_true, sigma in ((0.1, 12.0), (-0.1, 8.0), (0.3, 20.0)):
        sample = sigma / xi_true * ((1.0 - rng.random(4000)) ** (-xi_true) - 1.0)
        width, bins = sigma / 6.0, 60
        counts = np.bincount(np.minimum((sample // width).astype(np.int64), bins), minlength=bins + 1)
        x, n, censored_at, censored = T._excesses(counts, 0.0, width, bins)
        mean = float(((x * n).sum() + censored_at * censored) / (n.sum() + censored))
        best = min((optimize.minimize(T._negative_log_likelihood, (np.log(mean * (1 - xi)), xi),
                                      args=(x, n, censored_at, censored), method="Nelder-Mead",
                                      options={"xatol": 1e-5, "fatol": 1e-6, "maxiter": 2000})
                    for xi in (0.05, -0.05)), key=lambda result: result.fun)
        shape, scale = T.fit_binned_gpd(counts, 0.0, bin_width=width, bins=bins)
        fitted = T._negative_log_likelihood(np.array([math.log(scale), shape]), x, n, censored_at, censored)
        assert fitted <= best.fun + 1e-9
        assert shape == pytest.approx(float(best.x[1]), abs=5e-5)
        assert scale == pytest.approx(math.exp(best.x[0]), rel=5e-5)


def test_binned_fit_requires_an_observed_excess_and_whole_blocks():
    for counts in [[0, 0, 0, 0], [0, 0, 0, 5], [0, -1, 1, 0], [0, np.nan, 1, 0]]:
        with pytest.raises(ValueError, match="counts"):
            T.fit_binned_gpd(counts, 0., bin_width=1., bins=3)
    with pytest.raises(ValueError, match="blocks"):
        T.binned_counts([1.], [.5], bin_width=1., bins=3)


def test_binned_fit_checks_edges_and_refuses_a_fit_outside_the_support(monkeypatch):
    from types import SimpleNamespace

    counts = [0, 5, 4, 3, 0]
    with pytest.raises(ValueError, match="bin edge"):
        T.fit_binned_gpd(counts, .2, bin_width=1., bins=4)
    outside = SimpleNamespace(success=True, value=1e300, parameters=np.array([0., .1]))
    monkeypatch.setattr(T.NelderMead, "minimize", lambda self: outside)
    with pytest.raises(ValueError, match="support"):
        T.fit_binned_gpd(counts, 0., bin_width=1., bins=4)


def test_binned_fit_keeps_the_better_start_whatever_the_simplex_reports(monkeypatch):
    from types import SimpleNamespace

    calls = []

    def minimize(self):
        calls.append(self)
        return SimpleNamespace(success=False, value=10. - len(calls), parameters=np.array([0., len(calls) / 100.]))

    monkeypatch.setattr(T.NelderMead, "minimize", minimize)
    assert T.fit_binned_gpd([0, 5, 4, 3, 0], 0., bin_width=1., bins=4) == (0.02, 1.)
    assert len(calls) == 2


def test_a_missing_uncensored_exceedance_is_a_fit_failure_the_threshold_search_reads_as_nan():
    with pytest.raises(T._FitFailure, match="uncensored"):
        T.fit_binned_gpd([0, 0, 0, 5], 0., bin_width=1., bins=3)
    # Every value above 2 sits in the open last bin, so a fit there has no uncensored exceedance.
    table = np.zeros((6, 5))
    table[:, 1], table[:, 2], table[:, 4] = 9., 4., 3.
    path = T.threshold_path(table, [0., 1., 2., 3.], bin_width=1., bins=4)
    assert [u for u, _ in path] == [0., 1., 2.]
    assert math.isnan(path[2][1])
