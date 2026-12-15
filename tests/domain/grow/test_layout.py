"""Placement layouts against a barrier: spill shares, the presumed-alike region, distances, bands and the export."""

from __future__ import annotations

import itertools

import numpy as np
import pytest

shapely = pytest.importorskip("shapely")

from stochastics.geometry import CellWeightMask, Grid, Polygon, rasterize  # noqa: E402
from stochastics.domain.grow import barrier  # noqa: E402
from stochastics.domain.grow.layout import (  # noqa: E402
    connected,
    geodesic_km,
    layout,
    outside_coverage,
    placement_region,
    presumed_alike,
    reference_disc,
    respill,
    sector_of,
    spill_report,
    union_polygon,
)

KM = 1000.0
"""One kilometre, the side of every synthetic cell."""

NEIGHBOURS = [(dr, dc) for dr, dc in itertools.product((-1, 0, 1), repeat=2) if (dr, dc) != (0, 0)]
"""The eight one-cell shifts."""


def kilometre_grid(rows: int, columns: int) -> Grid:
    """A grid of 1 km cells at the origin."""
    return Grid(0.0, 0.0, KM, KM, rows, columns, "EPSG:5070")


def block(grid: Grid, row: int, column: int, size: int) -> CellWeightMask:
    """A square watershed of ``size`` by ``size`` whole cells with its lower-left cell at (row, column)."""
    cells = [grid.flat_index(row + r, column + c) for r in range(size) for c in range(size)]
    return CellWeightMask(grid, cells, np.ones(len(cells)), float(len(cells)) * grid.cell_area)


def box(x0: float, y0: float, x1: float, y1: float) -> Polygon:
    """A counter-clockwise rectangle, in kilometres."""
    return Polygon.from_arrays([x0 * KM, x1 * KM, x1 * KM, x0 * KM], [y0 * KM, y0 * KM, y1 * KM, y1 * KM])


def covers(lay, i: int, cell: tuple[int, int]) -> bool:
    """Whether placement ``i`` puts any watershed cell on ``cell``."""
    rows, columns = np.divmod(lay.mask.cell_indices, lay.grid.columns)
    return bool(np.any((rows + lay.row_shift[i] == cell[0]) & (columns + lay.column_shift[i] == cell[1])))


def test_straight_divide_admits_all_eight_neighbours():
    grid = kilometre_grid(40, 40)
    lay = layout(block(grid, 15, 10, 10), outside_coverage(box(0, 0, 20, 40), grid))
    alike = presumed_alike(lay)
    for dr, dc in NEIGHBOURS:
        assert alike[lay.index_of(dr, dc)], (dr, dc)
    assert lay.spill[lay.index_of(0, 1)] == pytest.approx(0.10)
    assert lay.spill[lay.home] == 0.0
    assert not alike[lay.index_of(0, 2)]


def test_corner_basin_reaches_the_interior():
    grid = kilometre_grid(60, 60)
    lay = layout(block(grid, 20, 20, 10), outside_coverage(box(0, 0, 30, 30), grid))
    alike = presumed_alike(lay)
    assert sum(bool(alike[lay.index_of(dr, dc)]) for dr, dc in NEIGHBOURS) == 7
    assert not alike[lay.index_of(1, 1)]
    assert lay.spill[lay.index_of(1, 1)] == pytest.approx(0.19)
    assert alike[lay.index_of(-15, -15)]


def test_gap_narrower_than_the_footprint_does_not_leak():
    # Two rooms, x < 20 km and x > 30 km, joined by a corridor 4 km high; the basin sits in the left room.
    x = [0, 20, 20, 30, 30, 60, 60, 30, 30, 20, 20, 0]
    y = [0, 0, 8, 8, 0, 0, 20, 20, 12, 12, 20, 20]
    rooms = Polygon.from_arrays([v * KM for v in x], [v * KM for v in y])
    grid = kilometre_grid(20, 60)
    lay = layout(block(grid, 5, 5, 10), outside_coverage(rooms, grid))
    alike = presumed_alike(lay)
    right_room = lay.column_shift + 5 + 9 >= 30
    assert right_room.any() and not alike[right_room].any()
    far = lay.index_of(0, 40)
    assert lay.spill[far] == 0.0 and not alike[far]


def test_spill_matches_a_vector_computation():
    grid = kilometre_grid(40, 40)
    angles = np.linspace(0.0, 2.0 * np.pi, 64, endpoint=False)
    circle = shapely.Polygon(np.column_stack([20.3 * KM + 6.3 * KM * np.cos(angles), 19.7 * KM + 6.3 * KM * np.sin(angles)]))
    mask = rasterize(Polygon.from_arrays(*np.asarray(circle.exterior.coords)[:-1].T), grid)
    slope = np.tan(np.radians(30.0))
    below = shapely.Polygon([(-100 * KM, -100 * KM), (100 * KM, -100 * KM), (100 * KM, 22 * KM + slope * 85 * KM),
                             (-100 * KM, 22 * KM - slope * 115 * KM)])
    lay = layout(mask, outside_coverage(barrier.permitted_polygon(below), grid))
    one_cell = mask.weights.max() / mask.weights.sum()
    for dr, dc in [(0, 0), (1, 0), (2, 1), (3, -2), (-1, 4), (4, 4), (-3, -1), (5, 0), (0, 5), (2, -4)]:
        moved = shapely.affinity.translate(circle, dc * KM, dr * KM)
        exact = moved.difference(below).area / moved.area
        assert abs(lay.spill[lay.index_of(dr, dc)] - exact) <= one_cell, (dr, dc)


def test_home_kept_whatever_its_spill():
    grid = kilometre_grid(40, 40)
    lay = layout(block(grid, 15, 11, 10), outside_coverage(box(0, 0, 20, 40), grid))
    assert lay.spill[lay.home] == pytest.approx(0.10)
    assert presumed_alike(lay, share=0.0)[lay.home]


def test_invalid_cells_remove_placements():
    grid = kilometre_grid(40, 40)
    valid = np.ones(grid.shape, dtype=bool)
    valid[30, 30] = False
    lay = layout(block(grid, 15, 10, 10), outside_coverage(box(0, 0, 20, 40), grid), valid)
    assert lay.count > 0
    assert not any(covers(lay, i, (30, 30)) for i in range(lay.count))
    whole = layout(block(grid, 15, 10, 10), outside_coverage(box(0, 0, 20, 40), grid))
    assert whole.count - lay.count == 100


def test_placement_region_round_trips():
    grid = kilometre_grid(40, 40)
    lay = layout(block(grid, 15, 10, 10), outside_coverage(box(0, 0, 20, 40), grid))
    alike = presumed_alike(lay)
    region = placement_region(lay, alike)
    assert region.count == int(alike.sum())
    decoded = {region.offset_of(int(p)) for p in region.placement_indices}
    assert decoded == {(int(r), int(c)) for r, c in zip(lay.row_shift[alike], lay.column_shift[alike], strict=True)}
    anchor = int(lay.mask.cell_indices[0])
    assert anchor in set(region.placement_indices.tolist())


def test_index_of_a_missing_shift_is_minus_one():
    grid = kilometre_grid(40, 40)
    lay = layout(block(grid, 15, 10, 10), outside_coverage(box(0, 0, 20, 40), grid))
    assert lay.index_of(0, 0) == lay.home
    assert lay.index_of(100, 0) == -1


def point_layout(rows: int, columns: int, row: int, column: int):
    """Every shift of a one-cell basin at (row, column), on an all-inside grid."""
    grid = kilometre_grid(rows, columns)
    return layout(CellWeightMask(grid, [grid.flat_index(row, column)], [1.0], grid.cell_area), np.zeros(grid.shape))


def line_barrier_layout(columns: int = 80):
    """A 6 x 6 basin well inside a barrier x < 40 km on a 40-row grid."""
    grid = kilometre_grid(40, columns)
    lay = layout(block(grid, 17, 10, 6), outside_coverage(box(0, 0, 40, 40), grid))
    return lay, presumed_alike(lay)


def test_geodesic_routes_round_a_lobe():
    lay = point_layout(20, 20, 0, 0)
    r, c = lay.row_shift, lay.column_shift
    passable = ((c == 2) & (r >= 2) & (r <= 15)) | ((r == 2) & (c >= 2) & (c <= 12)) | ((c == 12) & (r >= 2) & (r <= 15))
    source = np.zeros(lay.count, dtype=bool)
    source[lay.index_of(15, 2)] = True
    d = geodesic_km(lay, passable, source)
    route_km = 36.0 - 2.0 * (2.0 - np.sqrt(2.0))
    assert d[lay.index_of(15, 12)] == pytest.approx(route_km, abs=1e-9)
    assert d[lay.index_of(15, 12)] > 2 * 10.0
    assert np.isinf(d[lay.index_of(10, 7)])


def test_sector_of_compass():
    lay = point_layout(21, 21, 10, 10)
    sector = sector_of(lay)
    assert [int(sector[lay.index_of(dr, dc)]) for dr, dc in [(5, 0), (5, 5), (0, 5), (-5, 0), (0, -5), (5, -5)]] == [0, 1, 2, 4, 6, 7]


def test_reference_disc_is_one_basin_area():
    lay, alike = line_barrier_layout()
    d = geodesic_km(lay, alike, np.arange(lay.count) == lay.home)
    disc = reference_disc(lay, d, 36.0)
    assert disc[lay.home]
    assert disc.sum() * lay.cell_km ** 2 >= 36.0
    assert d[disc].max() <= d[~disc].min()


def test_union_polygon_contains_the_basin():
    grid = kilometre_grid(40, 40)
    lay = layout(block(grid, 15, 10, 10), outside_coverage(box(0, 0, 20, 40), grid))
    union = union_polygon(lay, presumed_alike(lay))
    basin = shapely.box(10 * KM, 15 * KM, 20 * KM, 25 * KM)
    assert union.contains(basin.buffer(-1.0))
    home_only = np.arange(lay.count) == lay.home
    assert union_polygon(lay, home_only).symmetric_difference(basin).area == pytest.approx(0.0, abs=1.0)


def test_spill_report_per_placement_and_domain():
    grid = kilometre_grid(40, 40)
    outside = outside_coverage(box(0, 0, 20, 40), grid)
    lay = layout(block(grid, 15, 10, 10), outside)
    alike = presumed_alike(lay)
    report = spill_report(lay, alike, outside)
    where = {int(i): k for k, i in enumerate(report["placements"]["index"])}
    step = where[lay.index_of(0, 1)]
    assert report["placements"]["share"][step] == pytest.approx(0.10)
    assert report["placements"]["reach_km"][step] == pytest.approx(1.0)
    assert report["placements"]["reach_km"][where[lay.home]] == 0.0
    assert report["domain"]["max_share"] == pytest.approx(0.10)
    assert report["domain"]["across_km2"] == pytest.approx(40.0)   # the shifts one column across slide the whole divide's length
    assert report["storms"] is None


def test_spill_report_counts_storm_days_mostly_across():
    grid = kilometre_grid(40, 40)
    outside = outside_coverage(box(0, 0, 20, 40), grid)
    lay = layout(block(grid, 15, 10, 10), outside)
    alike = presumed_alike(lay)
    days = np.zeros((30, lay.count), dtype=np.float32)
    days[[3, 9, 27], lay.home] = 0.8
    days[5, np.flatnonzero(~alike)[0]] = 0.9
    report = spill_report(lay, alike, outside, outside_share_days=days)
    assert report["storms"]["days_over_half"] == 3
    assert [w["day"] for w in report["storms"]["worst"][:3]] == [3, 9, 27]


def test_connected_keeps_the_component_holding_home_and_home_itself():
    lay = point_layout(5, 9, 2, 2)
    keep = (lay.row_shift == 0) & (np.abs(lay.column_shift) <= 1)
    keep |= (lay.row_shift == 0) & (lay.column_shift >= 4)
    keep[lay.index_of(1, 2)] = True
    kept = connected(lay, keep)
    assert kept[lay.index_of(0, -1)] and kept[lay.index_of(1, 2)] and not kept[lay.index_of(0, 4)]
    assert connected(lay, np.zeros(lay.count, bool))[lay.home]


def test_respill_recomputes_the_shares_of_the_same_placements_against_another_barrier():
    grid = kilometre_grid(40, 40)
    lay = layout(block(grid, 15, 10, 10), outside_coverage(box(0, 0, 20, 40), grid))
    moved = respill(lay, outside_coverage(box(0, 0, 25, 40), grid))
    fresh = layout(block(grid, 15, 10, 10), outside_coverage(box(0, 0, 25, 40), grid))
    assert np.array_equal(moved.row_shift, lay.row_shift) and moved.home == lay.home
    assert np.allclose(moved.spill, fresh.spill)


def test_the_lattice_is_anchored_on_the_basins_own_placement():
    # Arrange: a 7 by 7 grid of shifts around a one-cell basin at (3, 3)
    from stochastics.domain.grow.layout import lattice, lattice_step

    lay = point_layout(7, 7, 3, 3)

    # Act
    on = lattice(lay, lattice_step(3.0, lay.cell_km))

    # Assert
    shifts = set(zip(lay.row_shift[on].tolist(), lay.column_shift[on].tolist(), strict=True))
    assert shifts == {(r, c) for r in (-3, 0, 3) for c in (-3, 0, 3)} and lay.home in on
    with pytest.raises(ValueError, match="whole number"):
        lattice_step(3.5, 1.0)


