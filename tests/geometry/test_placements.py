"""``valid_placements``: the per-cell cover rule, sliding-window placement sets, anchors, tolerance.

Covers the module's behaviour.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from stochastics.geometry import (
    CellWeightMask,
    Grid,
    ValidPlacementRegion,
    valid_placements,
)


def make_grid(rows: int, columns: int) -> Grid:
    """A unit-cell grid at the origin."""
    return Grid(0.0, 0.0, 1.0, 1.0, rows, columns, "TEST")


def full_mask(grid: Grid) -> CellWeightMask:
    """A full-weight mask over every cell of a grid."""
    return CellWeightMask(grid, np.arange(grid.cell_count), np.ones(grid.cell_count), grid.cell_count * grid.cell_area)


def test_compute_refuses_bad_arguments() -> None:
    grid = make_grid(3, 3)
    other_crs = Grid(0.0, 0.0, 1.0, 1.0, 3, 3, "OTHER")
    other_shape = make_grid(3, 4)
    domain = full_mask(grid)
    watershed = CellWeightMask(grid, [4], [1.0], 1.0)
    empty = CellWeightMask(grid, [], [], 0.0)

    with pytest.raises(TypeError, match="watershed"):
        valid_placements(None, domain)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="domain"):
        valid_placements(watershed, None)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="same grid"):
        valid_placements(watershed, full_mask(other_crs))
    with pytest.raises(ValueError, match="same grid"):
        valid_placements(watershed, full_mask(other_shape))
    with pytest.raises(ValueError, match="empty"):
        valid_placements(empty, domain)
    with pytest.raises(ValueError, match="coverage_tolerance"):
        valid_placements(watershed, domain, -1.0)
    with pytest.raises(ValueError, match="coverage_tolerance"):
        valid_placements(watershed, domain, math.nan)


def test_single_cell_watershed_admits_every_cell() -> None:
    grid = make_grid(3, 3)
    region = valid_placements(CellWeightMask(grid, [4], [1.0], 1.0), full_mask(grid))
    assert isinstance(region, ValidPlacementRegion)
    assert region.grid is grid
    assert region.count == 9
    assert region.placement_indices.tolist() == list(range(9))
    assert region.placement_indices.dtype == np.int64 and not region.placement_indices.flags.writeable
    assert (region.anchor_row, region.anchor_column) == (1, 1)
    assert grid.flat_index(1, 1) in region.placement_indices.tolist(), "The identity placement is its own anchor index."
    assert region.offset_of(grid.flat_index(1, 1)) == (0, 0)
    assert region.offset_of(0) == (-1, -1)
    assert region.coverage_tolerance == 1e-12


def test_two_cell_watershed_slides_over_three_by_two_positions() -> None:
    grid = make_grid(3, 3)
    watershed = CellWeightMask(grid, [grid.flat_index(1, 0), grid.flat_index(1, 1)], [1.0, 1.0], 2.0)
    region = valid_placements(watershed, full_mask(grid))
    assert region.count == 6
    assert (region.anchor_row, region.anchor_column) == (1, 0)
    assert region.placement_indices.tolist() == [0, 1, 3, 4, 6, 7]


def test_anchor_is_the_first_covered_cell_not_the_leftmost() -> None:
    # The watershed's first cell in row-major order lies in column 2; its leftmost cell is in row 1.
    grid = make_grid(4, 4)
    watershed = CellWeightMask(grid, [grid.flat_index(0, 2), grid.flat_index(1, 1), grid.flat_index(1, 2)],
                               [1.0, 1.0, 1.0], 3.0)
    region = valid_placements(watershed, full_mask(grid))
    assert (region.anchor_row, region.anchor_column) == (0, 2)
    # Column offsets -1..1 and row offsets 0..2: nine placements encoded at the shifted anchor.
    expected = sorted(grid.flat_index(0 + dr, 2 + dc) for dr in range(3) for dc in range(-1, 2))
    assert region.placement_indices.tolist() == expected
    assert region.offset_of(grid.flat_index(2, 1)) == (2, -1)


def test_partial_domain_boundary_cover_rule_decides() -> None:
    grid = make_grid(1, 3)
    domain = CellWeightMask(grid, [0, 1, 2], [1.0, 1.0, 0.5], 2.5)
    heavy = CellWeightMask(grid, [0], [1.0], 1.0)
    light = CellWeightMask(grid, [0], [0.4], 0.4)
    assert valid_placements(heavy, domain).placement_indices.tolist() == [0, 1]
    assert valid_placements(light, domain).placement_indices.tolist() == [0, 1, 2]


def test_tolerance_boundary_exact_and_beyond() -> None:
    grid = make_grid(1, 1)
    domain = CellWeightMask(grid, [0], [0.5], 0.5)
    equal = CellWeightMask(grid, [0], [0.5], 0.5)
    slightly_over = CellWeightMask(grid, [0], [0.5 + 2e-12], 0.5)
    assert valid_placements(equal, domain).count == 1
    assert valid_placements(slightly_over, domain).count == 0
    assert valid_placements(slightly_over, domain, 1e-9).count == 1
    assert valid_placements(slightly_over, domain, 1e-9).coverage_tolerance == 1e-9


def test_no_feasible_placement_gives_an_empty_region() -> None:
    grid = make_grid(2, 2)
    domain = CellWeightMask(grid, [0, 1], [1.0, 1.0], 2.0)
    watershed = CellWeightMask(grid, [grid.flat_index(0, 0), grid.flat_index(1, 0)], [1.0, 1.0], 2.0)
    region = valid_placements(watershed, domain)
    assert region.count == 0
    assert region.placement_indices.tolist() == []


def test_placements_match_a_brute_force_cover_rule() -> None:
    rng = np.random.default_rng(2026)
    grid = make_grid(9, 11)
    domain_weights = rng.uniform(0.3, 1.0, grid.cell_count)
    domain_weights[rng.uniform(size=grid.cell_count) < 0.1] = 0.0
    covered = np.flatnonzero(domain_weights > 0.0)
    domain = CellWeightMask(grid, covered, domain_weights[covered], float(domain_weights.sum()))
    watershed_cells = np.array([grid.flat_index(3, 4), grid.flat_index(3, 5), grid.flat_index(4, 3),
                                grid.flat_index(4, 4), grid.flat_index(5, 4)])
    watershed_weights = np.array([0.35, 0.6, 0.2, 0.5, 0.55])
    watershed = CellWeightMask(grid, watershed_cells, watershed_weights, float(watershed_weights.sum()))

    region = valid_placements(watershed, domain, 1e-9)

    dense = domain.to_dense_grid()
    rows, cols = np.divmod(watershed_cells, grid.columns)
    expected = []
    for dr in range(-int(rows.min()), grid.rows - int(rows.max())):
        for dc in range(-int(cols.min()), grid.columns - int(cols.max())):
            if all(not (w > dense[r + dr, c + dc] + 1e-9) for w, r, c in zip(watershed_weights, rows, cols, strict=True)):
                expected.append(grid.flat_index(int(rows[0]) + dr, int(cols[0]) + dc))
    assert region.placement_indices.tolist() == sorted(expected)
    assert 0 < region.count < 63, "The fixture must leave some placements valid and some invalid."


def test_watershed_anchor_is_the_first_covered_cell_and_the_regions_anchor() -> None:
    from stochastics.geometry import watershed_anchor

    grid = Grid(0.0, 0.0, 1.0, 1.0, rows=6, columns=7, crs="T")
    domain = CellWeightMask(grid, range(42), [1.0] * 42, 42.0)
    for cells in ([4 * 7 + 2], [2 * 7 + 5, 2 * 7 + 6, 3 * 7 + 4], [1 * 7 + 0, 1 * 7 + 1, 2 * 7 + 0]):
        watershed = CellWeightMask(grid, cells, [0.5] * len(cells), 0.5 * len(cells))
        region = valid_placements(watershed, domain)
        assert watershed_anchor(watershed) == (region.anchor_row, region.anchor_column) == divmod(cells[0], 7)
        assert region.offset_of(int(np.ravel_multi_index(watershed_anchor(watershed), (6, 7)))) == (0, 0)
    with pytest.raises(ValueError, match="empty"):
        watershed_anchor(CellWeightMask(grid, [], [], 0.0))
    with pytest.raises(TypeError, match="CellWeightMask"):
        watershed_anchor(object())  # type: ignore[arg-type]


@pytest.mark.parametrize(("origin_x", "origin_y", "size"), [
    (-105.0, 30.0, 1.0 / 120.0),
    (-2_356_123.4567, 2_900_051.731, 926.6254),
])
def test_rasterized_masks_on_large_coordinates_keep_every_placement(origin_x: float, origin_y: float,
                                                                    size: float) -> None:
    # A 10 by 10 watershed on a 60 by 60 domain, both rasterized from polygons on the cell edges of a geographic
    # or fractional-metre grid, admits every shift that keeps it on the domain: 51 * 51 placements. Shoelace areas
    # on absolute coordinates left interior weights 1e-8 away from 1, and the cover rule kept a single placement.
    from stochastics.geometry import Polygon, rasterize
    from stochastics.geometry import spatial

    grid = Grid(origin_x, origin_y, size, size, rows=60, columns=60, crs="T")

    def rectangle(c0: int, r0: int, c1: int, r1: int) -> Polygon:
        xs = [origin_x + c0 * size, origin_x + c1 * size, origin_x + c1 * size, origin_x + c0 * size]
        ys = [origin_y + r0 * size, origin_y + r0 * size, origin_y + r1 * size, origin_y + r1 * size]
        return Polygon.from_arrays(xs, ys)

    for front_end in (rasterize, spatial.rasterize):
        domain = front_end(rectangle(0, 0, 60, 60), grid)
        watershed = front_end(rectangle(10, 10, 20, 20), grid)
        assert valid_placements(watershed, domain).count == 51 * 51


@pytest.mark.parametrize("offset,width", [(1., 1.), (0., 2.)])
def test_matching_dimensions_and_crs_still_require_identical_registration(offset, width):
    grid = Grid(offset, 0, width, 1, 2, 2, "TEST")
    with pytest.raises(ValueError, match="same grid"):
        valid_placements(CellWeightMask(make_grid(2, 2), [0], [1], 1),
                         CellWeightMask(grid, range(4), [1] * 4, 4 * width))
