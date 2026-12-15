"""Unit tests of ``stochastics.patterns.PreparedStormPatterns``: the peak window in the period-ending frame.

Index 0 of a prepared storm grid is the event's start instant, which carries no interval; the search covers the
peak critical-duration window over indices 1 to n - 1, so a window starting at the start instant never wins a tie.
"""

from __future__ import annotations

import numpy as np
import pytest

from contracts import _fixtures as fx
from stochastics.patterns import PreparedStormPatterns


def prepared(depths: list[float], **grid_changes) -> PreparedStormPatterns:
    """One pattern of the same depths over the two fixture sub-basins."""
    grid = fx.grid(**grid_changes)
    values = np.array([[depths, depths]], dtype=np.float64)
    return PreparedStormPatterns(grid, fx.units(), values, pattern_keys=["burst"], weights=[1.0],
                                 eligible_months=np.ones((1, 12), dtype=bool))


def test_a_burst_shorter_than_the_critical_duration_starts_its_peak_window_at_index_one() -> None:
    # Arrange: a three-hour burst and a six-hour critical duration; the windows at 0 and 1 hold the same depth.
    depths = [0.0, 0.5, 1.0, 0.5] + [0.0] * 20

    # Act
    summary = prepared(depths, window_steps=24, critical_duration_hours=6.0).summary

    # Assert
    assert summary["peak_value"].tolist() == [2.0] and summary["peak_start_step"].tolist() == [1]


def test_the_peak_window_never_reads_the_start_instant() -> None:
    # Arrange
    depths = [5.0, 0.0, 1.0, 0.0, 0.0, 2.0, 0.0, 0.0]

    # Act
    summary = prepared(depths).summary

    # Assert
    assert summary["peak_value"].tolist() == [2.0] and summary["peak_start_step"].tolist() == [4]


def test_a_critical_duration_longer_than_the_window_intervals_is_refused() -> None:
    # Arrange / Act / Assert
    with pytest.raises(ValueError, match="intervals"):
        prepared([0.0, 1.0, 1.0, 0.0], window_steps=4, critical_duration_hours=4.0)
