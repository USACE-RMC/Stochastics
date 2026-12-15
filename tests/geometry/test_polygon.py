"""``Ring`` and ``Polygon``: shoelace areas, winding, containment, translation, validation, round trips.

Covers the module's behaviour and ``PolygonGeometry``.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from stochastics.geometry import Polygon, Ring


def unit_square() -> Ring:
    """The counter-clockwise unit square (0,0) -> (1,0) -> (1,1) -> (0,1)."""
    return Ring([0.0, 1.0, 1.0, 0.0], [0.0, 0.0, 1.0, 1.0])


def square_with_hole() -> Polygon:
    """A 4 by 4 counter-clockwise square with a 2 by 2 clockwise hole (net area 12)."""
    outer = Ring([0.0, 4.0, 4.0, 0.0], [0.0, 0.0, 4.0, 4.0])
    hole = Ring([1.0, 1.0, 3.0, 3.0], [1.0, 3.0, 3.0, 1.0])
    return Polygon([outer, hole])


# --- Ring -----------------------------------------------------------------------------------


def test_ring_constructor_refuses_bad_arguments() -> None:
    with pytest.raises(ValueError, match="length"):
        Ring([1.0, 2.0], [1.0])
    with pytest.raises(ValueError, match="one-dimensional"):
        Ring(np.zeros((2, 2)), np.zeros(4))
    with pytest.raises(TypeError, match="numeric"):
        Ring(["a", "b", "c"], [0.0, 0.0, 1.0])
    with pytest.raises(TypeError, match="numeric"):
        Ring(["1.0", "2.0", "3.0"], [0.0, 0.0, 1.0])
    with pytest.raises(TypeError, match="numeric"):
        Ring([0.0, 1.0, 1.0], [True, False, True])
    with pytest.raises(TypeError, match="numeric"):
        Ring([0.0, 1.0, None], [0.0, 0.0, 1.0])  # type: ignore[list-item]


def test_ring_copies_its_vertices_and_is_read_only() -> None:
    x = np.array([0.0, 1.0, 1.0, 0.0])
    y = np.array([0.0, 0.0, 1.0, 1.0])
    ring = Ring(x, y)
    x[0] = 99.0
    y[0] = 99.0
    assert ring.x[0] == 0.0 and ring.y[0] == 0.0
    assert ring.signed_area == 1.0
    assert ring.x.dtype == np.float64 and not ring.x.flags.writeable
    with pytest.raises(ValueError):
        ring.y[0] = 5.0


def test_ring_signed_area_matches_hand_values() -> None:
    assert unit_square().signed_area == 1.0
    assert Ring([0.0, 0.0, 1.0, 1.0], [0.0, 1.0, 1.0, 0.0]).signed_area == -1.0
    assert Ring([0.0, 4.0, 0.0], [0.0, 0.0, 3.0]).signed_area == 6.0
    assert Ring([], []).signed_area == 0.0
    assert Ring([1.0], [2.0]).vertex_count == 1


def test_ring_signed_area_is_the_sequential_shoelace_sum() -> None:
    rng = np.random.default_rng(7)
    x = rng.uniform(-1e3, 1e3, 257)
    y = rng.uniform(-1e3, 1e3, 257)
    total = 0.0
    for i in range(257):
        j = 0 if i + 1 == 257 else i + 1
        total += x[i] * y[j] - x[j] * y[i]
    assert Ring(x, y).signed_area == 0.5 * total


def test_ring_bounding_box_matches_extremes() -> None:
    ring = Ring([-2.0, 5.0, 1.0], [3.0, -1.0, 7.0])
    assert ring.bounding_box() == (-2.0, -1.0, 5.0, 7.0)
    empty = Ring([], []).bounding_box()
    assert all(math.isnan(v) for v in empty)


def test_ring_translate_shifts_and_preserves_area() -> None:
    ring = unit_square()
    moved = ring.translate(10.0, -3.0)
    assert moved.x[0] == 10.0 and moved.y[0] == -3.0
    assert moved.signed_area == ring.signed_area
    assert ring.x[0] == 0.0


def test_ring_validate_unit_square_is_valid() -> None:
    assert unit_square().validate() == (True, [])


def test_ring_validate_matrix_reports_each_defect() -> None:
    too_few = Ring([0.0, 1.0, 0.0], [0.0, 0.0, 0.0])
    non_finite = Ring([0.0, math.nan, 1.0], [0.0, 0.0, 1.0])
    explicitly_closed = Ring([0.0, 1.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 1.0, 0.0])
    collinear = Ring([0.0, 1.0, 2.0], [0.0, 1.0, 2.0])

    is_valid, messages = too_few.validate()
    assert not is_valid and any("three distinct vertices" in m for m in messages)

    is_valid, messages = non_finite.validate()
    assert not is_valid and any("Vertex 1" in m and "non-finite" in m for m in messages)

    is_valid, messages = explicitly_closed.validate()
    assert not is_valid and any("implicitly closed" in m for m in messages)

    is_valid, messages = collinear.validate()
    assert not is_valid and any("zero signed area" in m for m in messages)


def test_ring_coordinate_round_trip_is_exact() -> None:
    ring = Ring([math.pi, 1.0 / 3.0, -2.7182818284590451, 1e-300], [-math.e, 2.0 / 7.0, 6.02214076e23, -0.0])
    pairs = ring.to_coordinates()
    assert pairs[3] == [1e-300, -0.0] and math.copysign(1.0, pairs[3][1]) == -1.0
    restored = Ring.from_coordinates(pairs)
    assert restored.vertex_count == ring.vertex_count
    assert restored.x.tobytes() == ring.x.tobytes() and restored.y.tobytes() == ring.y.tobytes()
    assert restored.signed_area == ring.signed_area


def test_ring_from_coordinates_refuses_malformed_payloads() -> None:
    with pytest.raises(ValueError, match="vertex 1"):
        Ring.from_coordinates([[0.0, 0.0], [1.0], [1.0, 1.0]])
    with pytest.raises(TypeError, match="vertex 1"):
        Ring.from_coordinates([[0.0, 0.0], ["garbage", 0.0], [1.0, 1.0]])
    assert Ring.from_coordinates([]).vertex_count == 0


# --- Polygon --------------------------------------------------------------------------------


def test_polygon_constructor_refuses_bad_arguments() -> None:
    with pytest.raises(TypeError, match="Ring"):
        Polygon([None])  # type: ignore[list-item]
    with pytest.raises(TypeError, match="Ring"):
        Polygon([([0.0, 1.0, 1.0], [0.0, 0.0, 1.0])])  # type: ignore[list-item]
    with pytest.raises(TypeError):
        Polygon(None)  # type: ignore[arg-type]


def test_polygon_single_ring_constructor() -> None:
    polygon = Polygon.from_arrays([0.0, 2.0, 2.0, 0.0], [0.0, 0.0, 2.0, 2.0])
    assert len(polygon.rings) == 1
    assert polygon.area == 4.0


def test_polygon_area_holes_subtract_and_parts_add() -> None:
    part_a = Ring([0.0, 1.0, 1.0, 0.0], [0.0, 0.0, 1.0, 1.0])
    part_b = Ring([5.0, 8.0, 8.0, 5.0], [5.0, 5.0, 7.0, 7.0])
    assert square_with_hole().area == 12.0
    assert Polygon([part_a, part_b]).area == 7.0
    assert Polygon([]).area == 0.0


def test_polygon_bounding_box_spans_all_rings() -> None:
    part_a = Ring([0.0, 1.0, 1.0, 0.0], [0.0, 0.0, 1.0, 1.0])
    part_b = Ring([5.0, 8.0, 8.0, 5.0], [-2.0, -2.0, 7.0, 7.0])
    assert Polygon([part_a, part_b]).bounding_box() == (0.0, -2.0, 8.0, 7.0)
    assert all(math.isnan(v) for v in Polygon([]).bounding_box())
    assert all(math.isnan(v) for v in Polygon([Ring([], [])]).bounding_box())
    # An empty ring beside a real one does not disturb the box.
    assert Polygon([Ring([], []), part_a]).bounding_box() == (0.0, 0.0, 1.0, 1.0)


def test_polygon_bounding_box_propagates_nan_like_the_oracle() -> None:
    nan_ring = Ring([0.0, math.nan, 1.0], [0.0, 0.0, 1.0])
    finite = Ring([5.0, 8.0, 8.0, 5.0], [5.0, 5.0, 7.0, 7.0])
    box = Polygon([nan_ring]).bounding_box()
    assert math.isnan(box[0]) and math.isnan(box[2]) and box[1] == 0.0 and box[3] == 1.0
    beside = Polygon([finite, nan_ring]).bounding_box()
    assert math.isnan(beside[0]) and math.isnan(beside[2]) and beside[1] == 0.0 and beside[3] == 7.0


def test_polygon_contains_uses_even_odd_parity_for_holes_and_parts() -> None:
    with_hole = square_with_hole()
    part_a = Ring([0.0, 1.0, 1.0, 0.0], [0.0, 0.0, 1.0, 1.0])
    part_b = Ring([5.0, 8.0, 8.0, 5.0], [5.0, 5.0, 7.0, 7.0])
    multipart = Polygon([part_a, part_b])

    assert with_hole.contains(0.5, 0.5)
    assert with_hole.contains(3.5, 2.0)
    assert not with_hole.contains(2.0, 2.0), "The hole interior is outside by parity."
    assert not with_hole.contains(5.0, 5.0)
    assert not with_hole.contains(-0.5, 2.0)

    assert multipart.contains(0.5, 0.5)
    assert multipart.contains(6.0, 6.0)
    assert not multipart.contains(3.0, 3.0)


def test_polygon_translate_moves_all_rings() -> None:
    polygon = square_with_hole()
    moved = polygon.translate(100.0, 50.0)
    assert moved.area == 12.0
    assert moved.contains(100.5, 50.5)
    assert not moved.contains(102.0, 52.0), "The hole travels with the polygon."
    assert polygon.contains(0.5, 0.5), "The original polygon is unchanged."
    assert moved.bounding_box()[0] == 100.0


def test_polygon_validate_square_with_hole_is_valid() -> None:
    assert square_with_hole().validate() == (True, [])


def test_polygon_validate_matrix_reports_polygon_level_defects() -> None:
    empty = Polygon([])
    bad_ring = Polygon([Ring([0.0, 1.0, 1.0, 0.0], [0.0, 0.0, 1.0, 1.0]), Ring([0.0, 1.0, 2.0], [0.0, 1.0, 2.0])])
    ccw = Ring([0.0, 2.0, 2.0, 0.0], [0.0, 0.0, 2.0, 2.0])
    cw = Ring([0.0, 0.0, 2.0, 2.0], [0.0, 2.0, 2.0, 0.0])
    zero_net = Polygon([ccw, cw])
    reversed_polygon = Polygon([cw])

    assert empty.validate() == (False, ["Error: The polygon has no rings."])

    is_valid, messages = bad_ring.validate()
    assert not is_valid and any(m.startswith("Error: Ring 1:") for m in messages)

    is_valid, messages = zero_net.validate()
    assert not is_valid and any("zero net area" in m for m in messages)

    # a clockwise outer ring rasterizes to an empty mask, so Python refuses it.
    is_valid, messages = reversed_polygon.validate()
    assert not is_valid and any(m.startswith("Error:") and "negative" in m for m in messages)


def test_polygon_coordinate_round_trip_is_exact() -> None:
    polygon = square_with_hole()
    rings = polygon.to_coordinates()
    assert rings == [[[0.0, 0.0], [4.0, 0.0], [4.0, 4.0], [0.0, 4.0]], [[1.0, 1.0], [1.0, 3.0], [3.0, 3.0], [3.0, 1.0]]]
    restored = Polygon.from_coordinates(rings)
    assert len(restored.rings) == 2
    assert restored.area.hex() == polygon.area.hex()
    for original, copy in zip(polygon.rings, restored.rings, strict=True):
        assert copy.x.tobytes() == original.x.tobytes() and copy.y.tobytes() == original.y.tobytes()


def test_polygon_from_coordinates_names_the_offending_ring() -> None:
    with pytest.raises(ValueError, match="ring 1"):
        Polygon.from_coordinates([[[0.0, 0.0], [1.0, 0.0], [1.0, 1.0]], [[0.0, 0.0], [1.0]]])
    with pytest.raises(TypeError, match="ring"):
        Polygon.from_coordinates(None)  # type: ignore[arg-type]


def test_polygon_matches_the_fixture_layout(geometry_fixtures: dict) -> None:
    holed = Polygon.from_coordinates(geometry_fixtures["cases"][0]["polygons"]["holed"])
    assert len(holed.rings) == 2
    assert holed.rings[0].signed_area == 64.0
    assert holed.rings[1].signed_area == -4.5
    assert holed.area == 59.5


def test_polygon_shares_immutable_rings() -> None:
    polygon = square_with_hole()
    copy = Polygon(polygon.rings)
    assert copy is not polygon
    assert copy.rings[0] is polygon.rings[0] and copy.rings[1] is polygon.rings[1]
    assert copy.area == polygon.area
    assert isinstance(polygon.rings, tuple)
