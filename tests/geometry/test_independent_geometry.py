"""Geometry qualification against analytic fractions and GEOS intersection areas.

The package rasterizer uses its own clipping; GEOS is an independent comparator here.
This does not independently validate GDAL/GEOS-backed domain builders.
"""
import math

import numpy as np
import pytest

from stochastics.geometry import Grid, Polygon, rasterize, valid_placements
from stochastics.geometry.lens import circle_intersection_area
from stochastics.geometry.spatial import make_polygon, mask_to_dense, restrict_mask


@pytest.mark.parametrize("scale,ox,oy", [(1., 0., 0.), (4., -16., 32.), (.125, 1., -2.)])
def test_holed_polygon_cell_intersections_against_geos(scale, ox, oy):
    shapely = pytest.importorskip("shapely")
    outer = [(0.25, 0.25), (3.75, 0.25), (3.75, 3.75), (0.25, 3.75)]
    hole = [(1.25, 1.25), (1.25, 2.75), (2.75, 2.75), (2.75, 1.25)]
    rings = [np.asarray(ring) * scale + [ox, oy] for ring in [outer, hole]]
    polygon = make_polygon([(r[:, 0], r[:, 1]) for r in rings])
    reference = shapely.Polygon(rings[0], [rings[1]])
    grid = Grid(ox, oy, scale, scale, 4, 4, "analytic planar units")
    dense = mask_to_dense(rasterize(polygon, grid))
    expected = np.array([[.5625, .75, .75, .5625], [.75, .4375, .4375, .75],
                         [.75, .4375, .4375, .75], [.5625, .75, .75, .5625]])
    np.testing.assert_array_equal(dense, expected)
    for row in range(4):
        for col in range(4):
            cell = shapely.box(ox + col*scale, oy + row*scale, ox + (col+1)*scale, oy + (row+1)*scale)
            assert dense[row, col] == pytest.approx(reference.intersection(cell).area / scale**2, abs=1e-14)
            assert grid.cell_of(grid.flat_index(row, col)) == (row, col)
    assert polygon.area == pytest.approx(10 * scale**2)
    valid = np.ones((4, 4), dtype=bool)
    valid[1, 1] = False
    restricted = restrict_mask(rasterize(polygon, grid), valid)
    expected[1, 1] = 0
    np.testing.assert_array_equal(mask_to_dense(restricted), expected)


def test_triangle_placements_against_literal_cover_enumeration():
    grid = Grid(0, 0, 1, 1, 4, 5, "index")
    triangle = Polygon.from_arrays([0., 2., 0.], [0., 0., 2.])
    domain = Polygon.from_arrays([0., 5., 5., 0.], [0., 0., 4., 4.])
    watershed = rasterize(triangle, grid)
    valid = np.ones((4, 5), dtype=bool)
    valid[1, 2] = False
    region = valid_placements(watershed, restrict_mask(rasterize(domain, grid), valid))
    # Triangle has support at (0,0), (0,1), (1,0); no top-right cell.
    expected = [r*5+c for r in range(3) for c in range(4)
                if all((r+dr, c+dc) != (1, 2) for dr, dc in [(0, 0), (0, 1), (1, 0)])]
    assert region.placement_indices.tolist() == expected
    assert watershed.weights.tolist() == [1., .5, .5]


@pytest.mark.parametrize("scale", [.001, 1., 1000.])
def test_equal_circle_lens_analytic_scale_and_tangencies(scale):
    assert circle_intersection_area(scale, scale, scale) == pytest.approx(
        (2*math.pi/3 - math.sqrt(3)/2)*scale**2, rel=2e-14)
    assert circle_intersection_area(scale, scale, 2*scale) == 0
    assert circle_intersection_area(scale, 2*scale, scale) == pytest.approx(math.pi*scale**2)
