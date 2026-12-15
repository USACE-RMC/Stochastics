"""Statistical and closed-form checks of the chain sampler.

Tolerances: closed forms exact or at a few ulps; sampling checks at five binomial or sample
standard errors at fixed seeds.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from chains._records import TICKS_PER_DAY, daily_calendar, ticks
from stochastics._kernels import chains as kernels
from stochastics.chains import ChainRecord, DateIndexChainSampler, SeasonWindow, day_of_year, draw_count


@pytest.mark.parametrize("count", [1, 2, 3, 10, 37, 182])
def test_lall_sharma_table_gives_the_exact_kernel_probabilities(count: int) -> None:
    # Arrange
    harmonic = math.fsum(1.0 / r for r in range(1, count + 1))
    expected = np.array([1.0 / r / harmonic for r in range(1, count + 1)])

    # Act
    table = kernels.cumulative_kernel(kernels.KERNEL_LALL_SHARMA, count)
    probabilities = np.diff(np.concatenate([[0.0], table]))

    # Assert: the uniform cut points c_r, so P(rank r) = c_r - c_{r-1} under u on [0, 1); the differences of a
    # table that ends at exactly 1 carry a few ulps of 1 in absolute terms
    assert table[-1] == 1.0
    np.testing.assert_allclose(probabilities, expected, rtol=0.0, atol=2.0 ** -50)
    uniform = kernels.cumulative_kernel(kernels.KERNEL_UNIFORM, count)
    assert uniform[-1] == 1.0
    np.testing.assert_allclose(np.diff(np.concatenate([[0.0], uniform])), 1.0 / count, rtol=0.0, atol=2.0 ** -50)


@pytest.mark.parametrize("count", [5, 37])
def test_lall_sharma_probabilities_under_32_bit_uniforms_by_enumerating_the_cut_points(count: int) -> None:
    # Arrange: NextDouble = raw * 2**-32; rank r takes the raws with c_{r-1} <= raw 2**-32 < c_r
    table = kernels.cumulative_kernel(kernels.KERNEL_LALL_SHARMA, count)
    scale = 2.0 ** 32
    cuts = np.concatenate([[0], np.ceil(table * scale).astype(np.int64)])
    cuts[-1] = 2 ** 32
    harmonic = math.fsum(1.0 / r for r in range(1, count + 1))

    # Act
    probabilities = np.diff(cuts) / scale
    for r, cut in enumerate(cuts[1:-1]):
        assert kernels.search_rank(table, (cut - 1) / scale) == r
        assert kernels.search_rank(table, cut / scale) == r + 1

    # Assert
    np.testing.assert_allclose(probabilities, [1.0 / r / harmonic for r in range(1, count + 1)], atol=2.0 ** -32)


def test_knn_rank_frequencies_follow_the_kernel_through_the_whole_chain() -> None:
    # Arrange: 101 distinct values on a lattice, no season, so 100 candidates and k_n = 10; the lattice makes
    # left and right neighbours tie in distance, so the index rule keeps the ranks distinct
    calendar = ticks(2001) + np.arange(101, dtype=np.int64) * TICKS_PER_DAY
    values = np.random.default_rng(7).permutation(101).astype(np.float64) * 0.37
    sampler = DateIndexChainSampler(ChainRecord(calendar, 24.0, features=values), SeasonWindow.none())
    chains = 200_000
    uniforms = np.random.default_rng(21).random((chains, 2))

    # Act
    result = sampler.batch("knn", np.full(chains, ticks(2001)), 2, draws=uniforms, ties="index")
    first = np.array([c.indices[0] for c in result])
    chosen = np.array([c.indices[1] for c in result]) - 1
    candidates = np.arange(100)
    ranks = np.empty(chains, dtype=np.int64)
    for state in np.unique(first):
        rows = first == state
        order = candidates[np.lexsort((candidates, np.abs(values[candidates] - values[state])))]
        position = np.empty(100, dtype=np.int64)
        position[order] = np.arange(100)
        ranks[rows] = position[chosen[rows]]
    counts = np.bincount(ranks, minlength=100)

    # Assert
    harmonic = math.fsum(1.0 / r for r in range(1, 11))
    expected = np.array([1.0 / r / harmonic for r in range(1, 11)])
    observed = counts[:10] / chains
    se = np.sqrt(expected * (1.0 - expected) / chains)
    assert counts[10:].sum() == 0
    assert np.all(np.abs(observed - expected) < 5.0 * se)


def test_stationary_block_lengths_are_geometric_with_mean_one_over_p() -> None:
    # Arrange: circular and unconditioned, so every restart is drawn, none forced
    calendar = daily_calendar(2001, 3)
    sampler = DateIndexChainSampler(ChainRecord(calendar, 24.0), SeasonWindow.none())
    p = 1.0 / 6.0
    chains = sampler.batch("stationary", np.full(40, ticks(2001)), 25_000, seeds=np.arange(40) + 1,
                           mean_block_steps=6.0, circular=True)

    # Act: block lengths between consecutive restarts (the incomplete last block dropped)
    lengths = np.concatenate([np.diff(np.flatnonzero(c.restarts)) for c in chains])

    # Assert
    n = lengths.size
    assert abs(lengths.mean() - 1.0 / p) < 5.0 * math.sqrt((1.0 - p) / p ** 2 / n)
    for ell in range(1, 9):
        expected = (1.0 - p) ** (ell - 1) * p
        observed = np.mean(lengths == ell)
        assert abs(observed - expected) < 5.0 * math.sqrt(expected * (1.0 - expected) / n)


def test_circular_stationary_bootstrap_preserves_the_sample_mean_in_expectation() -> None:
    # Arrange: Politis-Romano: E*[mean of the resample] equals the sample mean
    calendar = ticks(2001) + np.arange(200, dtype=np.int64) * TICKS_PER_DAY
    series = np.random.default_rng(3).gamma(2.0, 3.0, 200)
    sampler = DateIndexChainSampler(ChainRecord(calendar, 24.0), SeasonWindow.none())
    replicates = 20_000
    uniforms = np.random.default_rng(4).random((replicates, draw_count("stationary", 200)))

    # Act
    means = np.array([series[c.indices].mean() for c in sampler.batch(
        "stationary", np.full(replicates, ticks(2001)), 200, draws=uniforms, mean_block_steps=10.0, circular=True)])

    # Assert
    assert abs(means.mean() - series.mean()) < 5.0 * means.std(ddof=1) / math.sqrt(replicates)


def test_knn_neighbours_lie_in_the_pool_of_the_previous_target_date() -> None:
    # Arrange
    calendar = daily_calendar(1990, 20)
    rng = np.random.default_rng(5)
    record = ChainRecord(calendar, 24.0, features=np.column_stack([rng.gamma(0.5, 4.0, calendar.size),
                                                                   rng.normal(size=calendar.size)]))
    sampler = DateIndexChainSampler(record, SeasonWindow.day_of_year(15))
    start, length = ticks(2040, 12, 1), 800

    # Act
    chains = sampler.batch("knn", np.full(10, start), length, seeds=np.arange(10) + 7)

    # Assert
    targets = day_of_year(start + np.arange(length - 1) * TICKS_PER_DAY)
    for chain in chains:
        neighbours = day_of_year(calendar[chain.indices[1:].astype(np.int64) - 1])
        distance = np.abs(neighbours - targets)
        assert np.all(np.minimum(distance, 365 - distance) <= 15)


def test_one_shared_chain_keeps_the_cross_correlation_and_independent_chains_do_not() -> None:
    # Arrange: two sites correlated at about 0.8
    calendar = daily_calendar(1990, 30)
    rng = np.random.default_rng(6)
    common = rng.normal(size=calendar.size)
    a = common + 0.5 * rng.normal(size=calendar.size)
    b = common + 0.5 * rng.normal(size=calendar.size)
    sample = np.corrcoef(a, b)[0, 1]
    sampler = DateIndexChainSampler(ChainRecord(calendar, 24.0), SeasonWindow.day_of_year(15))
    length = 20 * 365

    # Act
    shared = sampler.stationary(ticks(2050), length, 20.0, np.random.default_rng(1).random(2 * length))
    other = sampler.stationary(ticks(2050), length, 20.0, np.random.default_rng(2).random(2 * length))
    coherent = np.corrcoef(a[shared.indices], b[shared.indices])[0, 1]
    independent = np.corrcoef(a[shared.indices], b[other.indices])[0, 1]

    # Assert: the correlation's standard error is about (1 - rho^2) / sqrt(n_eff), n_eff = L / 20 blocks
    blocks = length / 20.0
    assert abs(coherent - sample) < 5.0 * (1.0 - sample ** 2) / math.sqrt(blocks)
    assert abs(independent) < 5.0 / math.sqrt(blocks)
