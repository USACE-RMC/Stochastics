"""``rasterize``: exact cell weights for aligned, offset, triangular, concave, holed and multipart polygons.

Covers the module's behaviour. The analytic anchors live in ``test_analytic_anchors.py``.
"""

from __future__ import annotations

import itertools
import math

import numpy as np
import pytest

from stochastics.geometry import CellWeightMask, Grid, Polygon, Ring, rasterize
from stochastics.geometry.rasterize import _clip_x, _clip_y, _local_signed_area, _rasterize


def make_grid(rows: int, columns: int) -> Grid:
    """A unit-cell grid at the origin."""
    return Grid(0.0, 0.0, 1.0, 1.0, rows, columns, "TEST")


def rectangle(min_x: float, min_y: float, max_x: float, max_y: float) -> Polygon:
    """A counter-clockwise axis-aligned rectangle polygon."""
    return Polygon.from_arrays([min_x, max_x, max_x, min_x], [min_y, min_y, max_y, max_y])


def test_rasterize_refuses_wrong_types_and_invalid_grids() -> None:
    with pytest.raises(TypeError, match="polygon"):
        rasterize(None, make_grid(1, 1))  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="grid"):
        rasterize(rectangle(0, 0, 1, 1), None)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="positive finite"):
        rasterize(rectangle(0, 0, 1, 1), Grid(0.0, 0.0, 0.0, 1.0, 1, 1, "T"))


def test_rasterize_refuses_non_finite_vertices_naming_ring_and_vertex() -> None:
    grid = make_grid(3, 3)
    square = Ring([1.0, 2.0, 2.0, 1.0], [1.0, 1.0, 2.0, 2.0])
    with pytest.raises(ValueError, match="Ring 0, vertex 1"):
        rasterize(Polygon([Ring([0.0, math.nan, 1.0], [0.0, 0.0, 1.0])]), grid)
    with pytest.raises(ValueError, match="Ring 1, vertex 2"):
        rasterize(Polygon([square, Ring([0.0, 1.0, 1.0], [0.0, 0.0, math.inf])]), grid)
    with pytest.raises(ValueError, match="Ring 1, vertex 0"):
        rasterize(Polygon([square, Ring([-math.inf, 1.0, 1.0], [0.0, 0.0, 1.0])]), grid)


def test_aligned_unit_square_covers_a_single_full_cell() -> None:
    grid = make_grid(3, 3)
    mask = rasterize(rectangle(1.0, 1.0, 2.0, 2.0), grid)
    assert isinstance(mask, CellWeightMask)
    assert mask.grid is grid
    assert mask.count == 1
    assert mask.cell_indices.tolist() == [grid.flat_index(1, 1)]
    assert mask.weights.tolist() == [1.0]
    assert mask.total_area == 1.0


def test_offset_unit_square_splits_into_four_exact_quarters() -> None:
    mask = rasterize(rectangle(0.5, 0.5, 1.5, 1.5), make_grid(3, 3))
    assert mask.cell_indices.tolist() == [0, 1, 3, 4], "Row-major cell order is part of the contract."
    assert mask.weights.tolist() == [0.25, 0.25, 0.25, 0.25]
    assert mask.total_area == pytest.approx(1.0, abs=1e-15)


def test_half_cell_triangle_gets_exactly_half_weight() -> None:
    mask = rasterize(Polygon.from_arrays([0.0, 1.0, 0.0], [0.0, 0.0, 1.0]), make_grid(2, 2))
    assert mask.count == 1
    assert mask.cell_indices.tolist() == [0]
    assert mask.weights.tolist() == [0.5]
    assert mask.total_area == 0.5


def test_concave_l_shape_clips_to_three_full_cells() -> None:
    # The 2 by 2 square minus its upper-right unit cell.
    polygon = Polygon.from_arrays([0.0, 2.0, 2.0, 1.0, 1.0, 0.0], [0.0, 0.0, 1.0, 1.0, 2.0, 2.0])
    mask = rasterize(polygon, make_grid(2, 2))
    assert mask.cell_indices.tolist() == [0, 1, 2]
    assert mask.weights.tolist() == [1.0, 1.0, 1.0]
    assert mask.total_area == 3.0


def test_square_with_hole_subtracts_the_hole() -> None:
    grid = make_grid(3, 3)
    outer = Ring([0.0, 3.0, 3.0, 0.0], [0.0, 0.0, 3.0, 3.0])
    hole = Ring([1.0, 1.0, 2.0, 2.0], [1.0, 2.0, 2.0, 1.0])
    mask = rasterize(Polygon([outer, hole]), grid)
    assert mask.count == 8
    assert grid.flat_index(1, 1) not in mask.cell_indices.tolist()
    assert mask.weights.tolist() == [1.0] * 8
    assert mask.total_area == 8.0

    # A half-cell-offset hole subtracts a quarter cell from each of four cells.
    offset_hole = Ring([0.5, 0.5, 1.5, 1.5], [0.5, 1.5, 1.5, 0.5])
    dense = rasterize(Polygon([outer, offset_hole]), grid).to_dense()
    assert dense[grid.flat_index(0, 0)] == 0.75
    assert dense[grid.flat_index(0, 1)] == 0.75
    assert dense[grid.flat_index(1, 0)] == 0.75
    assert dense[grid.flat_index(1, 1)] == 0.75
    assert dense[grid.flat_index(2, 2)] == 1.0
    assert rasterize(Polygon([outer, offset_hole]), grid).total_area == pytest.approx(8.0, abs=1e-15)


def test_multipart_polygon_covers_both_parts() -> None:
    grid = make_grid(3, 3)
    part_a = Ring([0.0, 1.0, 1.0, 0.0], [0.0, 0.0, 1.0, 1.0])
    part_b = Ring([2.0, 3.0, 3.0, 2.0], [2.0, 2.0, 3.0, 3.0])
    mask = rasterize(Polygon([part_a, part_b]), grid)
    assert mask.cell_indices.tolist() == [grid.flat_index(0, 0), grid.flat_index(2, 2)]
    assert mask.total_area == 2.0


def test_overhanging_polygon_reports_on_grid_area_only() -> None:
    # A 2 by 2 square centered on the grid corner; only its upper-right unit lies inside.
    mask = rasterize(rectangle(-1.0, -1.0, 1.0, 1.0), make_grid(2, 2))
    assert mask.count == 1
    assert mask.cell_indices.tolist() == [0]
    assert mask.weights.tolist() == [1.0]
    assert mask.total_area == 1.0


def test_off_grid_empty_and_degenerate_polygons_give_empty_masks() -> None:
    grid = make_grid(2, 2)
    off_grid = rasterize(rectangle(10.0, 10.0, 12.0, 12.0), grid)
    assert off_grid.count == 0 and off_grid.total_area == 0.0
    assert rasterize(Polygon([]), grid).count == 0
    assert rasterize(Polygon([Ring([], [])]), grid).count == 0
    # Rings with fewer than three vertices contribute nothing but still bound the box.
    segment = Ring([0.0, 1.5], [0.0, 1.5])
    square = Ring([1.0, 2.0, 2.0, 1.0], [1.0, 1.0, 2.0, 2.0])
    mask = rasterize(Polygon([segment, square]), grid)
    assert mask.cell_indices.tolist() == [grid.flat_index(1, 1)] and mask.total_area == 1.0


def test_sparse_indices_are_strictly_increasing_for_a_rotated_shape() -> None:
    mask = rasterize(Polygon.from_arrays([2.0, 4.0, 2.0, 0.0], [0.0, 2.0, 4.0, 2.0]), make_grid(4, 4))
    indices = mask.cell_indices.tolist()
    assert all(b > a for a, b in itertools.pairwise(indices))
    assert mask.total_area == pytest.approx(8.0, abs=1e-12), "The diamond's area is exactly 8."


def test_clockwise_outer_ring_is_refused() -> None:
    # A backwards-wound shell would clip to negative areas and cover no cell; like ``Polygon.validate`` the
    # rasterizer refuses a negative net area instead of returning an empty mask.
    clockwise = Polygon.from_arrays([0.0, 0.0, 2.0, 2.0], [0.0, 2.0, 2.0, 0.0])
    assert not clockwise.validate()[0]
    with pytest.raises(ValueError, match="negative net area"):
        rasterize(clockwise, make_grid(2, 2))
    # A counter-clockwise shell with a clockwise hole keeps a positive net area and rasterizes.
    holed = Polygon([Ring([0.0, 2.0, 2.0, 0.0], [0.0, 0.0, 2.0, 2.0]), Ring([0.5, 0.5, 1.5, 1.5], [0.5, 1.5, 1.5, 0.5])])
    assert rasterize(holed, make_grid(2, 2)).total_area == pytest.approx(3.0)


def _literal_per_cell_reference(polygon: Polygon, grid: Grid) -> tuple[list[int], bytes, float]:
    """Rasterize with the four clip stages run per cell (no column hoisting), cells closed at ``origin + (k + 1) * size``."""
    min_x, min_y, max_x, max_y = polygon.bounding_box()
    min_row, min_column = grid.cell_containing(min_x, min_y)
    max_row, max_column = grid.cell_containing(max_x, max_y)
    min_row, min_column = max(min_row, 0), max(min_column, 0)
    max_row, max_column = min(max_row, grid.rows - 1), min(max_column, grid.columns - 1)
    indices: list[int] = []
    weights: list[float] = []
    total = 0.0
    for row in range(min_row, max_row + 1):
        for column in range(min_column, max_column + 1):
            cell_min_x = grid.origin_x + column * grid.cell_width
            cell_max_x = grid.origin_x + (column + 1) * grid.cell_width
            cell_min_y = grid.origin_y + row * grid.cell_height
            cell_max_y = grid.origin_y + (row + 1) * grid.cell_height
            clipped = 0.0
            for ring in polygon.rings:
                if ring.vertex_count < 3:
                    continue
                xs, ys = _clip_x(ring.x.tolist(), ring.y.tolist(), cell_min_x, True)
                xs, ys = _clip_x(xs, ys, cell_max_x, False)
                xs, ys = _clip_y(xs, ys, cell_min_y, True)
                xs, ys = _clip_y(xs, ys, cell_max_y, False)
                clipped += _local_signed_area(xs, ys, cell_min_x, cell_min_y)
            fraction = clipped / ((cell_max_x - cell_min_x) * (cell_max_y - cell_min_y))
            if fraction > 0.0:
                indices.append(grid.flat_index(row, column))
                weights.append(fraction)
                total += fraction * grid.cell_area
    return indices, np.array(weights, dtype=np.float64).tobytes(), total


def test_hoisted_column_stages_match_a_literal_per_cell_clip() -> None:
    # The one structural change from a scalar loop is running the left/right stages
    # once per column. This differential test pins that the arithmetic is identical on random concave
    # rings with a hole and a two-vertex ring, on random offset grids, beyond the five fixture grids.
    rng = np.random.default_rng(20261013)
    for _ in range(60):
        grid = Grid(rng.uniform(-5.0, 5.0), rng.uniform(-5.0, 5.0), rng.uniform(0.2, 1.5), rng.uniform(0.2, 1.5),
                    rows=int(rng.integers(3, 12)), columns=int(rng.integers(3, 12)), crs="T")
        center_x, center_y = rng.uniform(-6.0, 6.0, 2)
        angles = np.sort(rng.uniform(0.0, 2.0 * math.pi, int(rng.integers(5, 14))))
        radii = rng.uniform(0.5, 4.0, angles.size)
        outer = Ring(center_x + radii * np.cos(angles), center_y + radii * np.sin(angles))
        hole_angles = np.sort(rng.uniform(0.0, 2.0 * math.pi, 4))[::-1]
        hole = Ring(center_x + 0.3 * np.cos(hole_angles), center_y + 0.3 * np.sin(hole_angles))
        segment = Ring(rng.uniform(-6.0, 6.0, 2), rng.uniform(-6.0, 6.0, 2))
        polygon = Polygon([outer, hole, segment])
        mask = _rasterize(polygon, grid, cell_local=True)  # the arithmetic, whatever the net area's sign
        indices, weight_bytes, total = _literal_per_cell_reference(polygon, grid)
        assert mask.cell_indices.tolist() == indices
        assert mask.weights.tobytes() == weight_bytes
        assert mask.total_area.hex() == total.hex()


def test_non_unit_offset_grid_weights_are_the_clipped_fractions() -> None:
    grid = Grid(-1.0, 2.0, 0.5, 0.25, rows=8, columns=8, crs="T")
    mask = rasterize(rectangle(-0.75, 2.125, 0.25, 2.625), grid)
    # x spans 1.0 of width 0.5 cells from column 0.5 to 2.5; y spans 0.5 of height 0.25 cells from row 0.5 to 2.5.
    dense = mask.to_dense_grid()
    assert dense[1, 1] == 1.0
    assert dense[0, 0] == 0.25 and dense[0, 1] == 0.5 and dense[1, 0] == 0.5
    assert math.isclose(mask.total_area, 0.5, rel_tol=0.0, abs_tol=1e-15)


def _aligned_rectangle(grid: Grid, column0: int, row0: int, column1: int, row1: int) -> Polygon:
    """A counter-clockwise rectangle whose edges are the grid's cell edges ``origin + k * size``."""
    x0, x1 = grid.origin_x + column0 * grid.cell_width, grid.origin_x + column1 * grid.cell_width
    y0, y1 = grid.origin_y + row0 * grid.cell_height, grid.origin_y + row1 * grid.cell_height
    return Polygon.from_arrays([x0, x1, x1, x0], [y0, y0, y1, y1])


@pytest.mark.parametrize(("origin_x", "origin_y", "size"), [
    (-105.0, 30.0, 1.0 / 120.0),                    # longitude and latitude, AORC 30 arc-second cells
    (-2_356_123.4567, 2_900_051.731, 926.6254),     # Albers metres with a fractional origin and cell size
    (1_500_000.1, 2_500_000.3, 800.0),
])
def test_interior_and_aligned_cells_weigh_exactly_one_on_large_coordinates(origin_x: float, origin_y: float,
                                                                           size: float) -> None:
    # The cell fraction is computed in cell-local coordinates, so a cell wholly inside the polygon (or bounded by
    # polygon edges placed on the cell edges) weighs exactly 1, whatever the coordinates' magnitude.
    grid = Grid(origin_x, origin_y, size, size, rows=30, columns=30, crs="T")
    domain = rasterize(_aligned_rectangle(grid, 0, 0, 30, 30), grid)
    assert domain.count == 900
    assert np.all(domain.weights == 1.0)
    watershed = rasterize(_aligned_rectangle(grid, 5, 7, 12, 11), grid)
    assert watershed.count == 28
    assert np.all(watershed.weights == 1.0)
    # A polygon off the cell edges keeps its interior cells at exactly 1 as well.
    loose = rasterize(Polygon.from_arrays(
        [origin_x + 2.3 * size, origin_x + 9.6 * size, origin_x + 9.6 * size, origin_x + 2.3 * size],
        [origin_y + 1.2 * size, origin_y + 1.2 * size, origin_y + 8.7 * size, origin_y + 8.7 * size]), grid)
    dense = loose.to_dense_grid()
    assert np.all(dense[2:8, 3:9] == 1.0)
    assert loose.total_area == pytest.approx(7.3 * 7.5 * size * size, rel=1e-9)
