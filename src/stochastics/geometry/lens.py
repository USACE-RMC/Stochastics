"""The exact circle-circle intersection (lens) area, including both degenerate branches.

For circles of radii r and R whose centers
are distance d apart, the lens area on the transversal branch (|r - R| < d < r + R) is::

    A = r^2 acos((d^2 + r^2 - R^2) / (2 d r)) + R^2 acos((d^2 + R^2 - r^2) / (2 d R))
        - sqrt((-d + r + R)(d + r - R)(d - r + R)(d + r + R)) / 2

The degenerate branches are exact: d >= r + R gives zero (disjoint or externally tangent),
and d <= |r - R| gives the smaller circle's full area (containment or internal tangency). A
zero radius is a valid degenerate circle with zero area. The closed form anchors the overlap
areas of the synthetic geometry lab.

Reference: Weisstein, E.W., Circle-Circle Intersection, MathWorld (Wolfram Research).
"""

from __future__ import annotations

import math

__all__ = ["circle_intersection_area"]


def _non_negative(value: object, name: str) -> float:
    """Return a non-negative finite number as a float, or raise naming the argument."""
    if isinstance(value, (bool, str, bytes)):
        raise TypeError(f"{name} must be a number; got {value!r}.")
    try:
        number = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        raise TypeError(f"{name} must be a number; got {value!r}.") from None
    if not math.isfinite(number) or number < 0.0:
        raise ValueError(f"{name} must be a non-negative finite value; got {value!r}.")
    return number


def _segment_over_height_squared(angle: float) -> float:
    """Return (angle - sin(angle) cos(angle)) / sin(angle)^2 without small-angle cancellation."""
    if angle == 0.0:
        return 0.0
    sine = math.sin(angle)
    if angle < 0.25:
        # Taylor series of (angle - sin(2 angle)/2) / angle^3.
        term = total = 2.0 / 3.0
        for n in range(1, 10):
            term *= -4.0 * angle * angle / ((2 * n + 2) * (2 * n + 3))
            total += term
        ratio = angle / sine
        return angle * total * ratio * ratio
    return (angle - sine * math.cos(angle)) / (sine * sine)


def circle_intersection_area(radius_a: float, radius_b: float, center_distance: float) -> float:
    """Compute the exact intersection area of two circles.

    The calculation uses dimensionless chord geometry and a small-angle segment series,
    avoiding squared-radius overflow and cancellation near tangency or with unequal radii.
    Area is rescaled only at the end. A mathematically overflowing area returns infinity;
    representable subnormal areas retain binary64 absolute precision. No hydrologic
    applicability or geographic projection accuracy follows from this planar calculation.

    Parameters
    ----------
    radius_a : float
        The first circle's radius, in CRS planar length units.
    radius_b : float
        The second circle's radius, in the same units.
    center_distance : float
        The distance between the circle centers, in the same units.

    Returns
    -------
    float
        The lens area in squared planar length units: zero when disjoint, the smaller
        circle's area under containment, the transversal lens area otherwise.

    Raises
    ------
    TypeError
        If an argument is not a number.
    ValueError
        If an argument is negative or non-finite.

    Examples
    --------
    >>> round(circle_intersection_area(1.0, 1.0, 1.0), 12)  # 2 pi / 3 - sqrt(3) / 2
    1.228369698609
    """
    a = _non_negative(radius_a, "radius_a")
    b = _non_negative(radius_b, "radius_b")
    d = _non_negative(center_distance, "center_distance")

    r, big = min(a, b), max(a, b)
    if r == 0.0 or (d >= big and d - big >= r):
        return 0.0
    if d <= big and big - d >= r:
        return (math.pi * r) * r

    if d < r:
        cosine = 0.5 * (d / r - ((big - r) / d) * (1.0 + big / r))
        height = math.sqrt(max(0.0, (1.0 - cosine) * (1.0 + cosine)))
    else:
        offset = d - big
        # Factored Heron expression, divided by r^2 d^2 before multiplication.
        height = 0.5 * math.sqrt(max(0.0,
            ((r - offset) / r) * ((r + offset) / r)
            * (1.0 + (big - r) / d) * (1.0 + big / d + r / d)))
        cosine = 0.5 * ((offset / r) * (1.0 + big / d) + r / d)
    angle = math.atan2(height, cosine)
    large_cosine = 0.5 * (d / big + ((big - r) / d) * (1.0 + r / big))
    large_angle = math.atan2(height * (r / big), large_cosine)
    small_segment = (height * height * _segment_over_height_squared(angle)
                     if angle < 0.25 else angle - height * cosine)
    normalized = small_segment + height * height * _segment_over_height_squared(large_angle)
    return (r * min(math.pi, max(0.0, normalized))) * r
