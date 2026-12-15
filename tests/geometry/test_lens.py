"""``circle_intersection_area``: the lens closed form, both degenerate branches, symmetry, monotonicity.

Covers the module's behaviour.
"""

from __future__ import annotations

import math

import pytest

from stochastics.geometry import circle_intersection_area


def test_refuses_negative_and_non_finite_arguments() -> None:
    for radius_a, radius_b, distance in ((-1.0, 1.0, 1.0), (1.0, -1.0, 1.0), (1.0, 1.0, -1.0),
                                         (math.nan, 1.0, 1.0), (1.0, math.inf, 1.0), (1.0, 1.0, math.nan)):
        with pytest.raises(ValueError):
            circle_intersection_area(radius_a, radius_b, distance)
    with pytest.raises(TypeError):
        circle_intersection_area("1", 1.0, 1.0)  # type: ignore[arg-type]


def test_disjoint_branch_is_zero() -> None:
    assert circle_intersection_area(1.0, 2.0, 5.0) == 0.0
    assert circle_intersection_area(1.0, 2.0, 3.0) == 0.0, "External tangency is exactly zero."


def test_containment_branch_is_the_smaller_circle_area() -> None:
    assert circle_intersection_area(1.0, 3.0, 1.0) == math.pi
    assert circle_intersection_area(1.0, 3.0, 2.0) == math.pi, "Internal tangency is exact containment."
    assert circle_intersection_area(3.0, 1.0, 0.0) == math.pi, "Concentric circles take the smaller area."
    assert circle_intersection_area(2.0, 2.0, 0.0) == 4.0 * math.pi, "Identical circles overlap fully."
    assert circle_intersection_area(0.0, 2.0, 1.0) == 0.0, "A zero radius is a valid degenerate circle."


def test_transversal_branch_matches_hand_values() -> None:
    # Equal unit circles at unit separation: 2 pi / 3 - sqrt(3) / 2.
    expected_equal = 2.0 * math.pi / 3.0 - math.sqrt(3.0) / 2.0
    assert circle_intersection_area(1.0, 1.0, 1.0) == pytest.approx(expected_equal, abs=1e-14)
    # r = 1, R = 2, d = 2: acos(1/4) + 4 acos(7/8) - sqrt(15) / 2.
    expected_unequal = math.acos(0.25) + 4.0 * math.acos(0.875) - math.sqrt(15.0) / 2.0
    assert circle_intersection_area(1.0, 2.0, 2.0) == pytest.approx(expected_unequal, abs=1e-14)


def test_area_is_symmetric_in_the_radii() -> None:
    assert circle_intersection_area(1.3, 2.7, 2.1) == pytest.approx(circle_intersection_area(2.7, 1.3, 2.1), abs=1e-15)


def test_area_is_monotone_and_continuous_across_branches() -> None:
    radius_a, radius_b = 1.0, 2.0
    previous = math.inf
    for step in range(65):
        distance = 0.05 * step
        area = circle_intersection_area(radius_a, radius_b, distance)
        assert area <= previous + 1e-12, f"Area must not increase with distance (d = {distance})."
        previous = area
    # Continuity at internal tangency (d = R - r = 1).
    assert circle_intersection_area(radius_a, radius_b, 1.0 - 1e-9) == pytest.approx(math.pi, abs=1e-7)
    assert circle_intersection_area(radius_a, radius_b, 1.0 + 1e-9) == pytest.approx(math.pi, abs=1e-7)
    # Continuity at external tangency (d = R + r = 3).
    assert circle_intersection_area(radius_a, radius_b, 3.0 - 1e-9) == pytest.approx(0.0, abs=1e-7)
    assert circle_intersection_area(radius_a, radius_b, 3.0 + 1e-9) == 0.0


def test_result_is_clamped_to_the_physical_bounds() -> None:
    # Just inside internal tangency the raw closed form can overshoot the small circle's area; the clamp holds it.
    for distance in (1.0 + 1e-9, 1.0 + 1e-10, 1.0 + 1e-12):
        assert circle_intersection_area(1.0, 2.0, distance) <= math.pi
    assert circle_intersection_area(1.0, 2.0, 3.0 - 1e-12) >= 0.0


def test_the_small_angle_series_multiplies_in_the_declared_order() -> None:
    # CircularLens.SegmentOverHeightSquared: angle * total * ratio * ratio, left to right.
    from stochastics.geometry.lens import _segment_over_height_squared

    for k in range(1, 2000):
        angle = 0.25 * k / 2000.0
        term = total = 2.0 / 3.0
        for n in range(1, 10):
            term *= -4.0 * angle * angle / ((2 * n + 2) * (2 * n + 3))
            total += term
        ratio = angle / math.sin(angle)
        assert _segment_over_height_squared(angle) == ((angle * total) * ratio) * ratio, angle
