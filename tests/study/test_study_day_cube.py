"""Tests for the complete daily record of a domain and its placement cube: exact sums, QC, the kernel and the hourly bound."""

from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("stochastics")

from stochastics.gridded.conventions import FILL_VALUE

from stochastics.study.sst_steps.common import read_commented_csv
from stochastics.study.sst_steps.day_cube import (
    COUNT_TO_IN,
    FIRST_DAY,
    day_totals,
    home_column,
    placement_cube,
    upper_bound,
    window_depths,
)
from stochastics.study.sst_steps.measure import correlate, depth_spectra
from stochastics.study.sst_steps.qaqc import QaqcSettings

HOUR = np.timedelta64(3600, "s")


class FakeExtractor:
    """Serves hours of a counts array the way ``StormExtractor.grid_counts`` does."""

    def __init__(self, counts: np.ndarray, first: str) -> None:
        self.counts, self.first, self.spans = counts, np.datetime64(first, "s"), []

    def grid_counts(self, start, hours):
        i = int((np.datetime64(start, "s") - self.first) // HOUR)
        self.spans.append(hours)
        stamps = np.datetime64(start, "s") + np.arange(1, hours + 1) * HOUR
        return stamps, self.counts[i:i + hours]


def hourly_counts(days: int = 14, shape: tuple[int, int] = (9, 11), seed: int = 5) -> np.ndarray:
    rng = np.random.default_rng(seed)
    counts = rng.integers(0, 40, size=(days * 24, *shape), dtype=np.int16)
    counts[rng.random(counts.shape) < 0.6] = 0
    return counts


def test_day_totals_sum_each_utc_day_exactly_and_count_fill_as_dry(tmp_path):
    counts = hourly_counts()
    counts[30, 2, 3] = FILL_VALUE
    counts[31, :, :] = FILL_VALUE
    target = tmp_path / "day_counts.npy"
    report = day_totals(FakeExtractor(counts, "1990-01-01T00"), "1990-01-01", 14, target, tmp_path / "day_flags.csv")
    stored = np.load(target)
    expected = np.where(counts == FILL_VALUE, 0, counts).astype(np.int64).reshape(14, 24, 9, 11).sum(axis=1)
    assert stored.dtype == np.uint16
    assert np.array_equal(stored, expected)
    assert report["missing_cell_hours"] == 1 + 99 - 0
    assert report["days"] == 14


def test_day_totals_read_whole_time_chunks_so_a_chunk_is_read_once(tmp_path):
    source = FakeExtractor(hourly_counts(days=14), "1990-01-01T00")
    day_totals(source, "1990-01-01", 14, tmp_path / "d.npy", tmp_path / "f.csv")
    assert source.spans == [144, 144, 48]


def test_day_totals_correct_an_isolated_spike_and_keep_the_audit_trail(tmp_path):
    counts = np.full((48, 9, 11), 10, dtype=np.int16)
    spike = int(round(7.0 / COUNT_TO_IN))
    counts[5, 4, 4] = spike
    flags = tmp_path / "day_flags.csv"
    report = day_totals(FakeExtractor(counts, "1990-01-01T00"), "1990-01-01", 2, tmp_path / "d.npy", flags)
    stored = np.load(tmp_path / "d.npy")
    assert stored[0, 4, 4] == 240
    assert stored[1, 4, 4] == 240
    rows = read_commented_csv(flags)
    assert report["corrected_cell_hours"] == 1
    assert [(r["day"], r["hour"], r["row"], r["column"], r["rule"]) for r in rows] == [("1990-01-01", "5", "4", "4", "isolated")]
    assert float(rows[0]["found_in"]) == pytest.approx(7.0, abs=COUNT_TO_IN)
    assert float(rows[0]["written_in"]) == pytest.approx(10 * COUNT_TO_IN)


def test_a_supported_high_value_is_flagged_and_left_alone(tmp_path):
    counts = np.full((24, 9, 11), 1, dtype=np.int16)
    high = int(round(9.0 / COUNT_TO_IN))
    counts[3] = high
    report = day_totals(FakeExtractor(counts, "1990-01-01T00"), "1990-01-01", 1, tmp_path / "d.npy", tmp_path / "f.csv",
                        settings=QaqcSettings())
    assert report["corrected_cell_hours"] == 0
    assert np.load(tmp_path / "d.npy")[0, 4, 4] == 23 + high


def test_a_negative_count_other_than_fill_is_refused(tmp_path):
    counts = hourly_counts(days=1)
    counts[2, 1, 1] = -3
    with pytest.raises(ValueError, match="negative"):
        day_totals(FakeExtractor(counts, "1990-01-01T00"), "1990-01-01", 1, tmp_path / "d.npy", tmp_path / "f.csv")


def test_the_cube_is_the_kernel_sum_at_each_placement_in_inches(tmp_path):
    days = np.random.default_rng(2).integers(0, 200, size=(5, 8, 10), dtype=np.uint16)
    np.save(tmp_path / "day.npy", days)
    cells = np.array([12, 13, 22])
    weights = np.array([1.0, 0.5, 1.0])
    rows, columns = np.array([0, 1, 3, 0]), np.array([0, 2, 4, 6])
    placement_cube(tmp_path / "day.npy", cells, weights, None, rows, columns, tmp_path / "cube.npy", batch=2)
    cube = np.load(tmp_path / "cube.npy")
    assert cube.dtype == np.float32 and cube.shape == (5, 4)
    for d in range(5):
        for x in range(4):
            r, c = cells // 10 + rows[x], cells % 10 + columns[x]
            direct = (days[d, r, c] * weights).sum() / weights.sum() * COUNT_TO_IN
            assert cube[d, x] == pytest.approx(direct, rel=1e-5, abs=1e-6)


def test_the_normalized_cube_equals_the_measures_depths(tmp_path):
    rng = np.random.default_rng(3)
    days = rng.integers(0, 300, size=(3, 8, 10), dtype=np.uint16)
    np.save(tmp_path / "day.npy", days)
    normal = rng.uniform(0.7, 1.4, size=(8, 10))
    cells, weights = np.array([12, 13, 22]), np.array([1.0, 0.5, 1.0])
    rows, columns = np.array([0, 1, 3]), np.array([0, 2, 4])
    placement_cube(tmp_path / "day.npy", cells, weights, normal, rows, columns, tmp_path / "cube.npy")
    _, pad, spectra = depth_spectra([(cells, weights)], normal, (8, 10))
    for d in range(3):
        measure = correlate(days[d] * COUNT_TO_IN / normal, spectra, pad, rows, columns)[0]
        assert np.load(tmp_path / "cube.npy")[d] == pytest.approx(measure, rel=1e-5, abs=1e-6)


def test_a_dry_day_is_exactly_zero_in_the_cube(tmp_path):
    days = np.zeros((4, 8, 10), dtype=np.uint16)
    days[1, 3, 3] = 100
    np.save(tmp_path / "day.npy", days)
    placement_cube(tmp_path / "day.npy", np.array([33]), np.array([1.0]), None, np.array([0, 2]), np.array([0, 2]), tmp_path / "c.npy")
    cube = np.load(tmp_path / "c.npy")
    assert (cube[[0, 2, 3]] == 0).all()
    assert cube[1, 1] == 0
    assert cube[1, 0] > 0


def test_window_depths_add_three_days_and_end_with_the_last_full_window():
    cube = np.arange(12, dtype=np.float32).reshape(6, 2)
    depths = window_depths(cube)
    assert depths.shape == (4, 2)
    assert np.array_equal(depths[1], cube[1] + cube[2] + cube[3])


def test_the_bound_holds_every_hourly_start_of_a_day_at_every_placement():
    rng = np.random.default_rng(4)
    hours = rng.gamma(0.2, 1.0, size=(24 * 12, 6)) * (rng.random((24 * 12, 6)) < 0.3)
    day = hours.reshape(12, 24, 6).sum(axis=1)
    bound = upper_bound(day)
    assert bound.shape == (9, 6)
    running = np.r_[np.zeros((1, 6)), np.cumsum(hours, axis=0)]
    hourly = running[72:] - running[:-72]
    for d in range(bound.shape[0]):
        assert (hourly[d * 24:d * 24 + 24] <= bound[d] + 1e-9).all()


def test_the_home_column_is_the_placement_with_no_shift():
    assert home_column(np.array([-1, 0, 0]), np.array([0, 3, 0])) == 2
    with pytest.raises(ValueError, match="home"):
        home_column(np.array([1]), np.array([0]))


def test_the_record_starts_with_the_catalogs_first_day():
    assert FIRST_DAY == "1979-02-01"
