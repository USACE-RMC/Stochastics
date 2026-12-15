"""GROW driver: the width lags rounded to the lattice, so every neighbour of a lattice site is a lattice site."""

from __future__ import annotations

import pytest

pytest.importorskip("stochastics")

from stochastics.study.sst_steps.grow_domain import edge_summary, lag_cells


def test_lags_are_ladder_extents_rounded_to_the_lattice():
    assert lag_cells(18) == [18, 36, 72, 144]
    assert lag_cells(113) == [112, 226, 452, 904]
    assert all(lag % 2 == 0 for lag in lag_cells(47))


def test_the_map_title_names_what_set_each_directions_edge():
    # A direction that ran to the edge of the data was not stopped by the test, and the title must not say it was
    edges = [{"sector": "N", "set_by": "tolerance: season"}, {"sector": "NE", "set_by": "wall"}, {"sector": "E", "set_by": "wall"},
             {"sector": "SE", "set_by": "H1"}, {"sector": "S", "set_by": "ratio cap"}, {"sector": "SW", "set_by": "data edge"},
             {"sector": "W", "set_by": "H1 at the soft barrier"}, {"sector": "NW", "set_by": "no sites"}]
    assert edge_summary(edges) == "N season, NE wall, E wall, SE H1\nS ratio cap, SW data edge, W H1 at the soft barrier, NW none"
