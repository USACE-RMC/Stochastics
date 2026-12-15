"""The scoring's one read of the record, bit for bit against the per-hour ring and the per-storm sums it replaced."""

from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("stochastics")

from stochastics.study.sst_steps import pot_fit, pot_score
from stochastics.study.sst_steps.day_cube import COUNT_TO_IN
from stochastics.study.sst_steps.hour_pass import HourlyRecord, RecordWriter


def write_record(folder, days: int, shape=(5, 4), seed: int = 3) -> np.ndarray:
    rng = np.random.default_rng(seed)
    hourly = np.where(rng.random((days * 24, *shape)) < 0.3, rng.integers(0, 3000, (days * 24, *shape)), 0).astype(np.int32)
    writer = RecordWriter(folder, shape)
    writer.write(hourly)
    writer.close()
    return hourly


def test_the_sweep_keeps_the_ring_totals_and_the_window_sums_of_every_start_asked_for(tmp_path):
    # Arrange: the per-hour ring of the sub-basin pass and the integer window sums of window_rows, as they were written.
    hourly = write_record(tmp_path, 9)
    record = HourlyRecord(tmp_path)
    depth_starts, count_starts = np.array([0, 5, 30, 31, 100, 137]), np.array([0, 1, 47, 64, 137])
    expected_depths, ring, total = {}, np.zeros((72, 5, 4)), np.zeros((5, 4))
    for day in range(9):
        hours = record.day(day).astype(np.float64) * COUNT_TO_IN
        for h in range(24):
            t = day * 24 + h
            total += hours[h] - ring[t % 72]
            ring[t % 72] = hours[h]
            if t - 71 in depth_starts:
                expected_depths[t - 71] = total.copy()
    found_depths, found_counts = {}, {}

    # Act
    pot_score.record_sweep(record, 9, depth_starts, count_starts, lambda s, v: found_depths.update(zip(s.tolist(), v.copy())),
                           lambda s, v: found_counts.update(zip(s.tolist(), v.copy())), batch=2)

    # Assert
    assert sorted(found_depths) == depth_starts.tolist() and sorted(found_counts) == count_starts.tolist()
    for s in depth_starts.tolist():
        assert found_depths[s].tobytes() == expected_depths[s].reshape(-1).tobytes()
    for s in count_starts.tolist():
        assert np.array_equal(found_counts[s], record.hours(s, 72).sum(axis=0, dtype=np.int64).reshape(-1))
        assert np.array_equal(found_counts[s], hourly[s:s + 72].sum(axis=0).reshape(-1))


def test_the_ladder_fits_alike_in_processes():
    # Arrange: pooled pairs by block and bin with a heavy tail.
    rng = np.random.default_rng(11)
    table = rng.poisson(np.exp(-np.arange(400) / 40.0) * 30.0, size=(12, 400)).astype(np.int64)

    # Act
    alone = pot_fit.ladder(table, (0.5, 1.0), years=12.0, placements=10, draws=20)
    pooled = pot_fit.ladder(table, (0.5, 1.0), years=12.0, placements=10, draws=20, workers=2)

    # Assert
    assert alone == pooled


def test_the_ladder_starts_each_fitting_process_fresh(monkeypatch):
    # Arrange: a pool that records how its processes would start and fits in this process. A process forked from one
    # that has loaded the .NET runtime cannot use it, so the ladder's processes must be spawned.
    import concurrent.futures

    started = []

    class Pool:
        def __init__(self, workers, mp_context=None):
            started.append((workers, None if mp_context is None else mp_context.get_start_method()))

        def __enter__(self):
            return self

        def __exit__(self, *error):
            return False

        def map(self, function, tasks, chunksize=1):
            return map(function, tasks)

    monkeypatch.setattr(concurrent.futures, "ProcessPoolExecutor", Pool)
    rng = np.random.default_rng(11)
    table = rng.poisson(np.exp(-np.arange(400) / 40.0) * 30.0, size=(12, 400)).astype(np.int64)

    # Act
    pot_fit.ladder(table, (0.5,), years=12.0, placements=10, draws=2, workers=2)

    # Assert
    assert started == [(2, "spawn")]
