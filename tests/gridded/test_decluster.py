"""Tests for greedy peak declustering and the candidate pool threshold.

The first four tests are the reference scan's declustering pins.
"""

from __future__ import annotations

import numpy as np
import pytest

from stochastics.gridded.decluster import decluster_peaks, pool_indices


def _reference(times: np.ndarray, values: np.ndarray, separation: int) -> list[int]:
    """Keep peaks by value descending, then time ascending, unless a kept peak lies closer than the separation."""
    order = sorted(range(len(times)), key=lambda index: (-float(values[index]), int(times[index])))
    kept: list[int] = []
    for index in order:
        if all(abs(int(times[index]) - int(times[other])) >= separation for other in kept):
            kept.append(index)
    return kept


def test_decluster_keeps_maxima_and_suppresses_neighbors() -> None:
    """The strongest peak suppresses neighbours within the separation."""
    times = np.array([0, 50, 100, 200], dtype=np.int64)
    values = np.array([5.0, 7.0, 6.0, 6.0])
    assert decluster_peaks(times, values, min_separation_h=72).tolist() == [1, 3]


def test_decluster_ties_break_by_earlier_time() -> None:
    """Equal values are visited in time order."""
    times = np.array([500, 100, 300], dtype=np.int64)
    values = np.array([4.0, 4.0, 4.0])
    assert decluster_peaks(times, values, min_separation_h=72).tolist() == [1, 2, 0]


def test_decluster_exact_separation_is_kept() -> None:
    """Peaks exactly the separation apart are both kept."""
    assert decluster_peaks(np.array([0, 72], dtype=np.int64), np.array([3.0, 2.0]), min_separation_h=72).tolist() == [0, 1]


def test_decluster_one_hour_short_is_suppressed() -> None:
    """Peaks one hour closer than the separation keep only the stronger."""
    assert decluster_peaks(np.array([0, 71], dtype=np.int64), np.array([3.0, 2.0]), min_separation_h=72).tolist() == [0]


@pytest.mark.parametrize("separation", [1, 5, 72])
def test_decluster_matches_the_pairwise_reference(separation: int) -> None:
    """Shuffled series with tied values match an all-pairs reference."""
    rng = np.random.default_rng(20260912 + separation)
    times = rng.choice(2000, size=400, replace=False).astype(np.int64)
    values = np.round(rng.gamma(0.8, 1.0, size=400), 1)
    kept = decluster_peaks(times, values, min_separation_h=separation)
    assert kept.dtype.kind == "i"
    assert kept.tolist() == _reference(times, values, separation)


def test_pool_threshold_is_inclusive() -> None:
    """Values equal to the threshold enter the pool."""
    assert pool_indices(np.array([0.999, 1.0, 1.5, 0.2])).tolist() == [1, 2]
    assert pool_indices(np.array([0.5, 2.0]), threshold_in=0.5).tolist() == [0, 1]


def test_rank_one_of_the_declustered_pool_is_the_global_maximum() -> None:
    """Pooling in inches and declustering the pool keeps the global maximum first."""
    rng = np.random.default_rng(20260920)
    times = np.arange(5000, dtype=np.int64) + 1_000_000
    values_mm = rng.gamma(0.3, 15.0, size=5000)
    pool = pool_indices(values_mm * 0.03937007874015748)
    assert pool.size > 0
    kept = pool[decluster_peaks(times[pool], values_mm[pool])]
    assert int(kept[0]) == int(np.argmax(values_mm))


def test_decluster_validation() -> None:
    """Empty input returns no peaks; malformed input raises ValueError."""
    assert decluster_peaks(np.array([], dtype=np.int64), np.array([])).tolist() == []
    with pytest.raises(ValueError):
        decluster_peaks(np.array([0.0, 1.0]), np.array([1.0, 2.0]))
    with pytest.raises(ValueError):
        decluster_peaks(np.array([0, 1], dtype=np.int64), np.array([1.0]))
    with pytest.raises(ValueError):
        decluster_peaks(np.array([0, 1], dtype=np.int64), np.array([1.0, 2.0]), min_separation_h=0)
    with pytest.raises(ValueError):
        pool_indices(np.ones((2, 2)))


@pytest.mark.parametrize("values", [np.array([-128, 10], np.int8), np.array([0, 255], np.uint8)])
def test_integer_extremes_do_not_invert_peak_order(values):
    assert decluster_peaks(np.array([0, 1]), values).tolist() == [1]
