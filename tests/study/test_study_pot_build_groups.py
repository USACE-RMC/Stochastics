"""Storm groups kept by count or by depth: a threshold keeps every group whose mark reaches it."""

from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("stochastics")

from stochastics.study.sst_steps.pot_build import select_groups


def day_max_with_storms() -> np.ndarray:
    """Forty dry days at two placements with five storms a week apart, marks 3.0, 1.0, 2.0, 1.5 and 2.0 in."""
    day_max = np.zeros((40, 2), dtype=np.float32)
    for day, mark in ((5, 3.0), (12, 1.0), (19, 2.0), (26, 1.5), (33, 2.0)):
        day_max[day, day % 2] = mark
        day_max[day, 1 - day % 2] = mark / 2
    return day_max


def test_the_depth_cut_equals_the_count_cut_of_as_many_groups():
    day_max = day_max_with_storms()
    by_depth = select_groups(day_max, threshold_in=1.5)
    by_count = select_groups(day_max, count=by_depth[0].size)
    assert np.array_equal(by_depth[0], by_count[0]) and np.array_equal(by_depth[1], by_count[1])
    assert by_depth[1].tolist() == [3.0, 2.0, 2.0, 1.5]


def test_a_group_whose_mark_equals_the_threshold_is_kept():
    days, marks = select_groups(day_max_with_storms(), threshold_in=2.0)
    assert marks.tolist() == [3.0, 2.0, 2.0]
    assert sorted(days.tolist()) == [5, 19, 33]


def test_a_threshold_above_every_mark_keeps_nothing():
    days, marks = select_groups(day_max_with_storms(), threshold_in=10.0)
    assert days.size == 0 and marks.size == 0


@pytest.mark.parametrize("arguments", [{}, {"count": 2, "threshold_in": 1.0}])
def test_count_and_threshold_are_one_or_the_other(arguments):
    with pytest.raises(ValueError, match="one of them"):
        select_groups(day_max_with_storms(), **arguments)
