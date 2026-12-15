"""The AORC stack's trailing maximum, bit for bit against the numpy code it replaced."""

from __future__ import annotations

import numpy as np
import pytest

from stochastics.study.sst_steps import stack


class NumpyTrailingMaximum:
    """The trailing maximum before the compiled kernel, frozen as the reference the kernel must equal."""

    def __init__(self, cells: int, hours: int) -> None:
        self.hours = hours
        self.counts = np.zeros((0, cells), dtype=np.int32)
        self.missing = np.zeros((0, cells), dtype=bool)
        self.years: dict[int, dict[str, np.ndarray]] = {}

    def update(self, block: np.ndarray, end_stamps: np.ndarray) -> None:
        missing = block < 0
        counts = np.where(missing, 0, block).astype(np.int32)
        steps = np.concatenate([self.counts, counts])
        lost = np.concatenate([self.missing, missing])
        fresh = counts.shape[0]
        year_of = end_stamps.astype("datetime64[Y]").astype(int) + 1970
        total = np.cumsum(np.concatenate([np.zeros((1, steps.shape[1]), np.int64), steps.astype(np.int64)]), axis=0)
        bad = np.cumsum(np.concatenate([np.zeros((1, steps.shape[1]), np.int32), lost.astype(np.int32)]), axis=0)
        first = steps.shape[0] - fresh
        for year in np.unique(year_of).tolist():
            cells = steps.shape[1]
            state = self.years.setdefault(int(year), {"best": np.full(cells, -1, dtype=np.int64), "end_hour": np.zeros(cells, dtype=np.int16),
                                                      "missing_hours": np.zeros(cells, dtype=np.int16)})
            start = np.datetime64(f"{year}-01-01T00:00:00")
            steps_in_year = np.flatnonzero(year_of == year)
            state["missing_hours"] += missing[steps_in_year].sum(axis=0).astype(np.int16)
            ends = first + steps_in_year
            ends = ends[ends + 1 >= self.hours]
            if ends.size == 0:
                continue
            sums = total[ends + 1] - total[ends + 1 - self.hours]
            sums[(bad[ends + 1] - bad[ends + 1 - self.hours]) > 0] = -1
            where = np.argmax(sums, axis=0)
            top = sums[where, np.arange(sums.shape[1])]
            better = top > state["best"]
            hour = ((end_stamps[ends[where] - first] - start) / np.timedelta64(3600, "s")).astype(np.int16)
            state["best"][better] = top[better]
            state["end_hour"][better] = hour[better]
        keep = self.hours - 1
        self.counts, self.missing = steps[-keep:], lost[-keep:]


@pytest.mark.parametrize("hours", [1, 3, 72])
def test_the_compiled_trailing_maximum_equals_the_numpy_one_bit_for_bit(hours):
    # Arrange: three years of sparse rain with gaps, ties and dead cells, in blocks of uneven length that cross the new years.
    rng = np.random.default_rng(hours)
    stamps = np.datetime64("1979-12-29T05:00", "s") + np.arange(17000) * np.timedelta64(3600, "s")
    counts = np.where(rng.random((stamps.size, 40)) < 0.2, rng.integers(0, 30, (stamps.size, 40)), 0).astype(np.int16)
    counts[rng.random(counts.shape) < 0.01] = -1
    counts[:, 0] = -1
    counts[:, 1] = 7
    cuts = np.unique(np.r_[0, rng.integers(1, stamps.size, 30), stamps.size])
    compiled, numpy = stack.TrailingMaximum(40, hours), NumpyTrailingMaximum(40, hours)

    # Act
    for low, high in zip(cuts[:-1], cuts[1:]):
        compiled.update(counts[low:high], stamps[low:high])
        numpy.update(counts[low:high], stamps[low:high])

    # Assert
    assert sorted(compiled.years) == sorted(numpy.years) == [1979, 1980, 1981]
    for year in (1980, 1981):
        mine, theirs = compiled.result(year), numpy.years[year]
        assert mine["end_hour"].tobytes() == theirs["end_hour"].tobytes()
        assert mine["missing_hours"].tobytes() == theirs["missing_hours"].tobytes()
        expected = np.where(theirs["best"] >= 0, theirs["best"] * stack.COUNT_TO_IN, np.nan).astype(np.float32)
        assert mine["ams_in"].tobytes() == expected.tobytes()
