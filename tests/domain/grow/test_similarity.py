"""The similarity surface, the order of joining and the thinning of a region's test sites."""

from __future__ import annotations

import numpy as np
import pytest

from domain.grow.conftest import SMALL as ENV
from stochastics.domain.grow import build as build_mod
from stochastics.domain.grow import similarity
from stochastics.domain.grow import synthetic_env as se


def square(side: int):
    """The lattice coordinates of a ``side`` by ``side`` block centred on the basin."""
    rows, columns = np.divmod(np.arange(side * side), side)
    return rows - side // 2, columns - side // 2


@pytest.mark.parametrize(("name", "value"), [("season", 0.0), ("day_share", -0.1), ("width", 1.0), ("level", 0.9), ("ratio_cap", 1.0), ("elevation_m", 0.0)])
def test_a_tolerance_must_be_a_positive_size(name, value):
    with pytest.raises(ValueError):
        similarity.Tolerances(**{name: value})
    assert similarity.Tolerances(ratio_cap=None).ratio_cap is None


def test_the_ladder_is_equal_shares_down_to_the_reference_disc():
    assert similarity.ladder_sizes(100, 10, 4) == [100, 75, 50, 25]
    assert similarity.ladder_sizes(100, 40, 4) == [100, 75, 50, 40]
    assert similarity.ladder_sizes(5, 5, 12) == [5]


def test_thinning_halves_until_the_cap_and_its_levels_are_nested():
    # Arrange
    rows, columns = square(16)
    members = np.arange(rows.size)

    # Act
    kept = {level: similarity.thinned_sites(rows, columns, members, 10 ** 9, level=level)[0] for level in range(5)}
    capped, level = similarity.thinned_sites(rows, columns, members, 40)

    # Assert: 256, 128, 64, 32, 16 sites, each level a subset of the one before, the basin's own site in all
    assert [kept[k].size for k in range(5)] == [256, 128, 64, 32, 16]
    assert all(set(kept[k + 1]) < set(kept[k]) for k in range(4))
    home = int(np.flatnonzero((rows == 0) & (columns == 0))[0])
    assert all(home in kept[k] for k in range(5))
    assert level == 3 and capped.size == 32


def test_a_lattice_of_half_the_spacing_tests_the_same_sites_two_levels_up():
    # Arrange: a coarse lattice, and the fine one that holds it at every second site
    rows, columns = square(8)
    fine_rows, fine_columns = square(16)

    # Act
    coarse, _ = similarity.thinned_sites(rows, columns, np.arange(rows.size), 10 ** 9, level=1)
    fine, _ = similarity.thinned_sites(fine_rows, fine_columns, np.arange(fine_rows.size), 10 ** 9, level=3)

    # Assert: the same places on the ground
    here = {(2 * int(rows[i]), 2 * int(columns[i])) for i in coarse}
    there = {(int(fine_rows[i]), int(fine_columns[i])) for i in fine}
    assert here == there


def test_a_smaller_region_keeps_the_larger_ones_level_until_too_few_sites_remain():
    # Arrange
    rows, columns = square(16)
    small = np.flatnonzero((np.abs(rows) <= 2) & (np.abs(columns) <= 2))

    # Act
    same, level = similarity.thinned_sites(rows, columns, small, 100, level=4, floor=0)
    finer, lowered = similarity.thinned_sites(rows, columns, small, 100, level=4, floor=7)

    # Assert
    assert level == 4 and same.size < 7
    assert lowered < 4 and finer.size >= 7 and set(same) <= set(finer)


def test_sites_join_by_cost_distance_round_a_wall_and_later_where_less_alike():
    # Arrange: an 11 x 11 block, a wall along column 2 with a gap at the top row, and a rough patch to the west
    rows, columns = square(11)
    passable = ~((columns == 2) & (rows > -5))
    reference = (np.abs(rows) <= 1) & (np.abs(columns) <= 1)
    dissimilarity = np.where(columns < -2, 0.8, 0.0)

    # Act
    order, cost = similarity.join_order(rows, columns, passable, reference, dissimilarity, 10.0)

    # Assert: the reference first at no cost, nothing through the wall, the far side reached only by the gap
    assert set(order[: int(reference.sum())]) == set(np.flatnonzero(reference)) and (cost[reference] == 0.0).all()
    assert np.isinf(cost[~passable]).all() and not set(np.flatnonzero(~passable)) & set(order)
    behind = int(np.flatnonzero((rows == 0) & (columns == 3))[0])
    front = int(np.flatnonzero((rows == 0) & (columns == -3))[0])
    assert cost[behind] > 80.0, "three steps away in a straight line, far by the gap"
    assert cost[front] == pytest.approx(10.0 * 1.4 + 10.0, abs=1.0), "one step at the mean dissimilarity 0.4, one at none"
    assert (np.diff(cost[order]) >= -1e-6).all()
    with pytest.raises(ValueError):
        similarity.join_order(rows, columns, passable, np.zeros(rows.size, dtype=bool), dissimilarity, 10.0)


def test_sites_off_the_basins_lattice_are_refused():
    row_shift, column_shift = np.array([0, 2, 4, 3]), np.array([0, 0, 2, 0])
    rows, columns = similarity.lattice_coordinates(row_shift, column_shift, 0, np.array([0, 1, 2]), 2)
    assert rows.tolist() == [0, 1, 2] and columns.tolist() == [0, 0, 1]
    with pytest.raises(ValueError, match="not on the lattice"):
        similarity.lattice_coordinates(row_shift, column_shift, 0, np.array([0, 3]), 2)


def test_the_surface_is_the_largest_distance_and_the_basin_reads_its_own_storms(small_world):
    # Arrange
    lay, area, soft, storms = small_world
    sites, stepped = se.world(ENV, lay, storms, se.Scenario("season", "season", 2.0))
    prepared = build_mod.prepare(lay, sites, area, build_mod.Settings(lattice_km=16.0))

    # Act
    found = similarity.surface(prepared.summaries.readings(None), prepared.weights, prepared.home_site, prepared.site_within,
                               prepared.summaries.lags_km, prepared.settings.tolerances())

    # Assert
    inside = np.isfinite(found.total)
    assert set(found.parts) == {"season", "width"}, "no one-day share in the synthetic tables, and no normal grid ratio"
    on_grid = similarity.surface(prepared.summaries.readings(None), prepared.weights, prepared.home_site, prepared.site_within,
                                 prepared.summaries.lags_km, prepared.settings.tolerances(), ratio=np.where(stepped, 2.0, 1.0))
    assert set(on_grid.parts) == {"season", "width", "level"} and np.all(on_grid.parts["level"][stepped] > 3.0)
    assert np.array_equal(inside, prepared.site_within)
    stacked = np.stack([np.where(np.isfinite(v), v, 0.0) for v in found.parts.values()])
    assert np.allclose(found.total[inside], stacked.max(0)[inside]) and np.array_equal(found.joining[inside], found.total[inside])
    assert found.total[prepared.home_site] < 0.5 and sum(found.basin["season"]) == pytest.approx(1.0)
    assert found.ratio[prepared.home_site] == pytest.approx(1.0, abs=0.05)
    far = stepped & inside & (found.parts["season"] > 1.0)
    assert far.sum() >= 0.9 * (stepped & inside).sum(), "a season step of two tolerances reads beyond one"
    names = list(found.parts)
    assert (np.array(names)[found.leading()[far]] == "season").mean() > 0.9


def test_the_basins_own_site_must_be_usable(small_world):
    lay, area, _, storms = small_world
    sites, _ = se.world(ENV, lay, storms, se.Scenario("none"))
    prepared = build_mod.prepare(lay, sites, area, build_mod.Settings(lattice_km=16.0))
    usable = prepared.site_within.copy()
    usable[prepared.home_site] = False
    with pytest.raises(ValueError, match="own site"):
        similarity.surface(prepared.summaries.readings(None), prepared.weights, prepared.home_site, usable, prepared.summaries.lags_km,
                           prepared.settings.tolerances())
