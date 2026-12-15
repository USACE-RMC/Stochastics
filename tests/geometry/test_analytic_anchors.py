"""Analytic anchors for the spatial primitives, plus a shapely cross-check of the rasterizer.

Covers the module's behaviour: rasterizer
mask areas versus exactly computable polygons (offset, rotated, holed, multipart, a fine
regular polygon), per-cell weights versus hand-enumerable fractions, the circular-lens closed
form versus an independent arcsine-antiderivative integration including both degenerate
branches, and valid-placement sets versus enumerable rectangle-in-rectangle constructions
end to end through the rasterizer. The shapely cross-check (an independent clipping engine)
compares every cell fraction of the fixture polygons at the same gate.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from stochastics.geometry import (
    Grid,
    Polygon,
    Ring,
    circle_intersection_area,
    rasterize,
    valid_placements,
)

GATE = 1e-10
"""The spatial-primitives gate tolerance for analytic-anchor agreement."""


def _thousand_gon() -> Polygon:
    """A 1000-gon of radius 7 centered off-lattice."""
    sides, radius, cx, cy = 1000, 7.0, 0.137, -0.259
    angles = [2.0 * math.pi * i / sides for i in range(sides)]
    return Polygon.from_arrays([cx + radius * math.cos(a) for a in angles], [cy + radius * math.sin(a) for a in angles])


def test_rasterizer_analytic_areas_within_gate() -> None:
    grid = Grid(-3.7, 2.9, 0.23, 0.17, rows=90, columns=80, crs="V")
    triangle = Polygon.from_arrays([-1.0 + math.sqrt(2.0), 8.0, 2.0], [3.0, 4.0 + 1.0 / 3.0, 3.0 + math.pi])
    outer = Ring([-2.0, 6.0, 6.0, -2.0], [4.0, 4.0, 12.0, 12.0])
    hole = Ring([2.0, 0.5, 2.0, 3.5], [6.5, 8.0, 9.5, 8.0])
    holed = Polygon([outer, hole])
    rectangle = Ring([-3.0, -2.5, -2.5, -3.0], [10.0, 10.0, 16.0, 16.0])
    multipart = Polygon([triangle.rings[0], rectangle])

    assert rasterize(triangle, grid).total_area == pytest.approx(triangle.area, abs=GATE)
    assert rasterize(holed, grid).total_area == pytest.approx(64.0 - 4.5, abs=GATE)
    assert rasterize(multipart, grid).total_area == pytest.approx(triangle.area + 3.0, abs=GATE)


def test_rasterizer_regular_polygon_matches_the_closed_form_area() -> None:
    polygon = _thousand_gon()
    grid = Grid(-8.0, -8.0, 0.16, 0.16, rows=100, columns=100, crs="V")
    exact = 0.5 * 1000 * 7.0 * 7.0 * math.sin(2.0 * math.pi / 1000)
    mask = rasterize(polygon, grid)
    assert mask.total_area == pytest.approx(exact, abs=GATE)
    assert polygon.area == pytest.approx(exact, abs=GATE), "The vertex shoelace agrees with the n-gon closed form."


def test_rasterizer_diamond_weights_are_exact_fractions() -> None:
    grid = Grid(0.0, 0.0, 1.0, 1.0, rows=4, columns=4, crs="V")
    mask = rasterize(Polygon.from_arrays([2.0, 4.0, 2.0, 0.0], [0.0, 2.0, 4.0, 2.0]), grid)
    dense = mask.to_dense()
    assert mask.count == 12
    for row, column in ((1, 1), (1, 2), (2, 1), (2, 2)):
        assert dense[grid.flat_index(row, column)] == pytest.approx(1.0, abs=GATE)
    for row, column in ((0, 1), (0, 2), (1, 0), (1, 3), (2, 0), (2, 3), (3, 1), (3, 2)):
        assert dense[grid.flat_index(row, column)] == pytest.approx(0.5, abs=GATE)
    assert dense[grid.flat_index(0, 0)] == 0.0 and dense[grid.flat_index(3, 3)] == 0.0
    assert mask.total_area == pytest.approx(8.0, abs=GATE)


def _antiderivative(radius: float, u: float) -> float:
    """Evaluate u sqrt(r^2 - u^2) + r^2 asin(u / r), the antiderivative of 2 sqrt(r^2 - u^2)."""
    root = math.sqrt(max(0.0, radius * radius - u * u))
    return u * root + radius * radius * math.asin(max(-1.0, min(1.0, u / radius)))


def _half_disk_integral(radius: float, a: float, b: float, center: float = 0.0) -> float:
    """Integrate 2 sqrt(r^2 - x^2) over [a, b] for a circle centered at ``center``."""
    lower = max(-radius, min(radius, a - center))
    upper = max(-radius, min(radius, b - center))
    return _antiderivative(radius, upper) - _antiderivative(radius, lower)


def _integrate_lens_area(radius_a: float, radius_b: float, distance: float) -> float:
    """The lens area by splitting at the radical line and integrating each circular piece."""
    chord_x = (distance * distance + radius_a * radius_a - radius_b * radius_b) / (2.0 * distance)
    area_right = _half_disk_integral(radius_a, chord_x, radius_a)
    area_left = _half_disk_integral(radius_b, distance - radius_b, chord_x, distance)
    return area_left + area_right


@pytest.mark.parametrize(("radius_a", "radius_b"), [(1.0, 1.0), (1.0, 2.0), (0.3, 5.0), (2.5, 2.6)])
def test_circular_lens_closed_form_matches_an_independent_integration(radius_a: float, radius_b: float) -> None:
    lower, upper = abs(radius_a - radius_b), radius_a + radius_b
    for step in range(1, 20):
        distance = lower + (upper - lower) * step / 20.0
        expected = _integrate_lens_area(radius_a, radius_b, distance)
        assert circle_intersection_area(radius_a, radius_b, distance) == pytest.approx(expected, abs=GATE), (
            f"Transversal lens mismatch at r={radius_a}, R={radius_b}, d={distance}.")
    smaller = min(radius_a, radius_b)
    assert circle_intersection_area(radius_a, radius_b, lower) == math.pi * smaller * smaller
    assert circle_intersection_area(radius_a, radius_b, 0.5 * lower) == math.pi * smaller * smaller
    # The rounded sum can lie below the exact sum of these binary64 radii.
    # Bit-incrementing guarantees disjoint input; rounded-boundary overlaps have
    # their own high-precision reference cases in test_lens_range.py.
    assert circle_intersection_area(radius_a, radius_b, math.nextafter(upper, math.inf)) == 0.0
    assert circle_intersection_area(radius_a, radius_b, upper + 1.0) == 0.0


def test_valid_placements_rectangle_in_rectangle_is_the_enumerable_set() -> None:
    grid = Grid(0.0, 0.0, 1.0, 1.0, rows=5, columns=5, crs="V")
    domain = rasterize(Polygon.from_arrays([0.0, 4.0, 4.0, 0.0], [0.0, 0.0, 4.0, 4.0]), grid)
    watershed = rasterize(Polygon.from_arrays([0.5, 1.5, 1.5, 0.5], [0.5, 0.5, 1.5, 1.5]), grid)
    region = valid_placements(watershed, domain)
    assert watershed.count == 4
    # Quarter weights fit only on the fully covered 4 by 4 block, whose 2 by 2 footprint slides to 3 by 3 anchors.
    expected = [grid.flat_index(row, column) for row in range(3) for column in range(3)]
    assert region.placement_indices.tolist() == expected


def test_valid_placements_partial_boundary_column_cover_rule_end_to_end() -> None:
    grid = Grid(0.0, 0.0, 1.0, 1.0, rows=1, columns=4, crs="V")
    domain = rasterize(Polygon.from_arrays([0.0, 3.5, 3.5, 0.0], [0.0, 0.0, 1.0, 1.0]), grid)
    full_cell = rasterize(Polygon.from_arrays([0.0, 1.0, 1.0, 0.0], [0.0, 0.0, 1.0, 1.0]), grid)
    half_cell = rasterize(Polygon.from_arrays([0.25, 0.75, 0.75, 0.25], [0.0, 0.0, 1.0, 1.0]), grid)
    assert domain.to_dense()[3] == pytest.approx(0.5, abs=GATE)
    assert valid_placements(full_cell, domain).placement_indices.tolist() == [0, 1, 2]
    assert valid_placements(half_cell, domain).placement_indices.tolist() == [0, 1, 2, 3]


def test_rasterizer_cell_fractions_match_shapely_within_gate(geometry_fixtures: dict) -> None:
    shapely = pytest.importorskip("shapely")
    for case in geometry_fixtures["cases"]:
        grid = Grid.from_dict(case["grid"])
        for name, rings in case["polygons"].items():
            polygon = Polygon.from_coordinates(rings)
            # The shapely reference reads ring 0 as the shell, later clockwise rings as its holes and
            # later counter-clockwise rings as disjoint parts. That is the fixture polygons' structure;
            # a hole inside a later part or overlapping parts would need a different reference, so the
            # areas are compared first to catch a fixture the reference cannot represent.
            reference = shapely.Polygon(rings[0], holes=[ring for ring in rings[1:] if Ring.from_coordinates(ring).signed_area < 0.0])
            parts = [Ring.from_coordinates(ring) for ring in rings[1:]]
            for part in parts:
                if part.signed_area > 0.0:
                    reference = shapely.union(reference, shapely.Polygon(part.to_coordinates()))
            assert polygon.area == pytest.approx(float(reference.area), abs=GATE), f"{case['name']}.{name}"
            mask = rasterize(polygon, grid)
            dense = mask.to_dense_grid()
            rows, columns = np.meshgrid(np.arange(grid.rows), np.arange(grid.columns), indexing="ij")
            min_x = grid.origin_x + columns.ravel() * grid.cell_width
            min_y = grid.origin_y + rows.ravel() * grid.cell_height
            boxes = shapely.box(min_x, min_y, min_x + grid.cell_width, min_y + grid.cell_height)
            fractions = shapely.area(shapely.intersection(reference, boxes)) / grid.cell_area
            assert np.max(np.abs(dense.ravel() - fractions)) <= GATE, f"{case['name']}.{name}"
            assert mask.total_area == pytest.approx(float(reference.area), abs=GATE), f"{case['name']}.{name}"
