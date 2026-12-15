"""The Point row of ``tcap.csv``: the storm holding the deepest one-cell pair is chosen on the variant's normalized, corrected totals."""

from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("stochastics")

from stochastics.study.sst_steps.tables import point_storm  # noqa: E402


def test_the_point_storm_is_the_deepest_cell_over_the_normal_grid():
    # Arrange: storm 0 holds the deepest raw cell, but it fell where the normal grid is twice as deep; storm 1 is deeper over A
    totals = np.array([[[10.0, 1.0]], [[1.0, 6.0]]])
    normal = np.array([[4.0, 1.0]])

    # Act and Assert: on the catalog as found storm 0 wins; normalized, storm 1 (6 / 1 > 10 / 4)
    assert point_storm(totals, None) == 0
    assert point_storm(totals, normal) == 1


def test_a_tie_takes_the_first_storm():
    totals = np.array([[[2.0]], [[2.0]]])
    assert point_storm(totals, np.array([[1.0]])) == 0
