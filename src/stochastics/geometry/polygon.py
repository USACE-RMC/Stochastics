"""Implicitly-closed rings and the multipart polygons with holes they compose.

Implementations of ``PolygonRing`` and ``PolygonGeometry``. A ring stores parallel
x and y vertex arrays whose closing edge (last vertex back to first) is implied and never
stored; a ring whose last vertex duplicates its first fails validation, and no silent
normalization is performed. Winding carries meaning: a counter-clockwise ring has positive
shoelace signed area (an outer boundary) and a clockwise ring has negative signed area (a
hole), so a polygon's area is the signed sum over its rings and holes subtract. Coordinates
live in the planar length unit of the grid they will be rasterized on; the package never
transforms them.

Point-in-polygon uses even-odd ray casting with the half-open edge convention and zero
on-edge tolerance (the GEOS/GDAL practice of the SST reference codebases): a point exactly on
a boundary classifies deterministically by the crossing rule, and boundary membership is
outside the reliability contract. Exact boundary handling belongs to the rasterizer.
Self-intersecting rings are out of contract and are not detected.

References: Braden, B. (1986), The surveyor's area formula, The College Mathematics Journal
17(4); Shimrat, M. (1962), Algorithm 112, Communications of the ACM 5(8).
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence
from typing import Any

import numpy as np

__all__ = ["Polygon", "Ring"]

_NAN_KEY = object()
"""Stands in for NaN in distinct-vertex keys, so every NaN collapses to one vertex."""


def _coordinates(values: object, name: str) -> np.ndarray:
    """Return a read-only float64 copy of a one-dimensional coordinate array, or raise naming it."""
    try:
        source = np.asarray(values)
    except (TypeError, ValueError):
        raise TypeError(f"The {name} vertex array must hold numeric coordinates.") from None
    if source.size > 0 and source.dtype.kind not in "iuf":
        raise TypeError(f"The {name} vertex array must hold numeric coordinates; got dtype {source.dtype}.")
    array = np.array(source, dtype=np.float64, copy=True)
    if array.ndim != 1:
        raise ValueError(f"The {name} vertex array must be one-dimensional; got shape {array.shape}.")
    array.flags.writeable = False
    return array


def _vertex_key(x: float, y: float) -> tuple[Any, Any]:
    """Return the distinct-vertex key of a coordinate pair (all NaNs equal, as .NET tuple equality has it)."""
    return (_NAN_KEY if math.isnan(x) else x, _NAN_KEY if math.isnan(y) else y)


class Ring:
    """One implicitly-closed ring: parallel x and y vertex arrays, the closing edge implied.

    The ring is immutable: the arrays are copied on construction and exposed read-only.
    Geometric validity (vertex count, finiteness, the closure convention, non-zero area) is
    the concern of ``validate``, not the constructor, so not-yet-valid data can round-trip.

    Parameters
    ----------
    x : array_like
        The x coordinate of each vertex, in ring order.
    y : array_like
        The y coordinate of each vertex, parallel to ``x``.

    Raises
    ------
    TypeError
        If either array holds non-numeric values.
    ValueError
        If either array is not one-dimensional or the two differ in length.

    Examples
    --------
    >>> Ring([0.0, 1.0, 1.0, 0.0], [0.0, 0.0, 1.0, 1.0]).signed_area
    1.0
    """

    __slots__ = ("_x", "_y")

    def __init__(self, x: Sequence[float] | np.ndarray, y: Sequence[float] | np.ndarray) -> None:
        x_values = _coordinates(x, "x")
        y_values = _coordinates(y, "y")
        if x_values.shape != y_values.shape:
            raise ValueError(f"The x and y vertex arrays must have the same length; "
                             f"got {x_values.size} and {y_values.size}.")
        self._x = x_values
        self._y = y_values

    @property
    def x(self) -> np.ndarray:
        """The read-only float64 x coordinates, in ring order."""
        return self._x

    @property
    def y(self) -> np.ndarray:
        """The read-only float64 y coordinates, parallel to ``x``."""
        return self._y

    @property
    def vertex_count(self) -> int:
        """The number of stored vertices (the closing edge is implied)."""
        return int(self._x.size)

    @property
    def signed_area(self) -> float:
        """The exact shoelace signed area: positive counter-clockwise, negative clockwise.

        The terms ``x[i] * y[j] - x[j] * y[i]`` are accumulated sequentially in vertex order
        and halved, so the value is reproducible bit for bit.
        """
        xs = self._x.tolist()
        ys = self._y.tolist()
        count = len(xs)
        total = 0.0
        for i in range(count):
            j = 0 if i + 1 == count else i + 1
            total += xs[i] * ys[j] - xs[j] * ys[i]
        return 0.5 * total

    def bounding_box(self) -> tuple[float, float, float, float]:
        """Compute the axis-aligned bounding box of the ring.

        Returns
        -------
        tuple of float
            ``(min_x, min_y, max_x, max_y)``, or four NaNs for an empty ring.
        """
        if self._x.size == 0:
            return (math.nan, math.nan, math.nan, math.nan)
        return (float(self._x.min()), float(self._y.min()), float(self._x.max()), float(self._y.max()))

    def translate(self, offset_x: float, offset_y: float) -> Ring:
        """Return a copy of this ring translated by the given offsets.

        Parameters
        ----------
        offset_x : float
            The x offset.
        offset_y : float
            The y offset.

        Returns
        -------
        Ring
            A new ring; this ring is unchanged.
        """
        return Ring(self._x + float(offset_x), self._y + float(offset_y))

    def validate(self) -> tuple[bool, list[str]]:
        """Validate the ring against the geometry contract.

        Errors: a non-finite coordinate (named by vertex index); a duplicated closing vertex
        (closure is implicit); fewer than three distinct vertices; zero signed area (a
        degenerate ring). Self-intersection is out of contract and not detected.

        Returns
        -------
        tuple
            ``(is_valid, messages)``; each message starts with ``"Error: "``.
        """
        messages: list[str] = []
        is_valid = True
        xs = self._x.tolist()
        ys = self._y.tolist()
        for i, (x, y) in enumerate(zip(xs, ys, strict=True)):
            if not (math.isfinite(x) and math.isfinite(y)):
                is_valid = False
                messages.append(f"Error: Vertex {i} of the ring has a non-finite coordinate.")
        if len(xs) >= 2 and xs[0] == xs[-1] and ys[0] == ys[-1]:
            is_valid = False
            messages.append("Error: The ring's last vertex duplicates its first; rings are implicitly closed "
                            "and the closing vertex must not be stored.")
        distinct = len({_vertex_key(x, y) for x, y in zip(xs, ys, strict=True)})
        if distinct < 3:
            is_valid = False
            messages.append("Error: The ring must have at least three distinct vertices.")
        elif self.signed_area == 0.0:
            is_valid = False
            messages.append("Error: The ring has zero signed area (degenerate geometry).")
        return (is_valid, messages)

    def to_coordinates(self) -> list[list[float]]:
        """Serialize the ring as a list of ``[x, y]`` vertex pairs (the test fixture layout).

        Returns
        -------
        list of list of float
            One ``[x, y]`` pair per vertex, as Python floats.
        """
        return [[x, y] for x, y in zip(self._x.tolist(), self._y.tolist(), strict=True)]

    @classmethod
    def from_coordinates(cls, pairs: Iterable[Sequence[float]]) -> Ring:
        """Deserialize a ring from ``[x, y]`` vertex pairs.

        Parameters
        ----------
        pairs : iterable of sequence of float
            One ``[x, y]`` pair per vertex, in ring order, without a repeated closing vertex.

        Returns
        -------
        Ring
            The ring.

        Raises
        ------
        TypeError
            If ``pairs`` is not iterable or a vertex holds a non-numeric value.
        ValueError
            If a vertex is not a pair.
        """
        xs: list[float] = []
        ys: list[float] = []
        for i, pair in enumerate(pairs):
            try:
                x, y = pair
            except (TypeError, ValueError):
                raise ValueError(f"Coordinate vertex {i} must be an [x, y] pair; got {pair!r}.") from None
            if isinstance(x, (str, bytes, bool)) or isinstance(y, (str, bytes, bool)):
                raise TypeError(f"Coordinate vertex {i} must hold numbers; got {pair!r}.")
            try:
                xs.append(float(x))
                ys.append(float(y))
            except (TypeError, ValueError):
                raise TypeError(f"Coordinate vertex {i} must hold numbers; got {pair!r}.") from None
        return cls(xs, ys)


def _insert_ring_context(message: str, ring_index: int) -> str:
    """Rewrite a ring validation message with the ring's index after its severity prefix."""
    for prefix in ("Error: ", "Warning: "):
        if message.startswith(prefix):
            return f"{prefix}Ring {ring_index}: {message[len(prefix):]}"
    return f"Ring {ring_index}: {message}"


class Polygon:
    """A projection-agnostic planar polygon: rings whose winding-signed areas sum to the net area.

    Outer rings wind counter-clockwise (positive signed area) and holes wind clockwise
    (negative signed area); ``area`` is the signed sum, so holes subtract. The polygon is
    immutable and shares its immutable rings. Geometric validity is the concern of
    ``validate``, not the constructor.

    Parameters
    ----------
    rings : iterable of Ring
        The rings, outer shells counter-clockwise and holes clockwise; ring order is free.

    Raises
    ------
    TypeError
        If ``rings`` is not iterable or holds an object that is not a ``Ring``.

    Examples
    --------
    >>> outer = Ring([0.0, 4.0, 4.0, 0.0], [0.0, 0.0, 4.0, 4.0])
    >>> hole = Ring([1.0, 1.0, 3.0, 3.0], [1.0, 3.0, 3.0, 1.0])
    >>> Polygon([outer, hole]).area
    12.0
    """

    __slots__ = ("_rings",)

    def __init__(self, rings: Iterable[Ring]) -> None:
        try:
            ring_tuple = tuple(rings)
        except TypeError:
            raise TypeError(f"rings must be an iterable of Ring objects; got {type(rings).__name__}.") from None
        for i, ring in enumerate(ring_tuple):
            if not isinstance(ring, Ring):
                raise TypeError(f"Ring {i} must be a Ring; got {type(ring).__name__}.")
        self._rings = ring_tuple

    @classmethod
    def from_arrays(cls, x: Sequence[float] | np.ndarray, y: Sequence[float] | np.ndarray) -> Polygon:
        """Build a single-ring polygon from parallel vertex arrays.

        Parameters
        ----------
        x : array_like
            The x coordinate of each vertex, in counter-clockwise ring order.
        y : array_like
            The y coordinate of each vertex, parallel to ``x``.

        Returns
        -------
        Polygon
            The polygon holding one ring.
        """
        return cls([Ring(x, y)])

    @property
    def rings(self) -> tuple[Ring, ...]:
        """The rings in stored order."""
        return self._rings

    @property
    def area(self) -> float:
        """The exact net area: the sequential sum of the winding-signed ring areas, so holes subtract."""
        total = 0.0
        for ring in self._rings:
            total += ring.signed_area
        return total

    def bounding_box(self) -> tuple[float, float, float, float]:
        """Compute the axis-aligned bounding box over every non-empty ring.

        Returns
        -------
        tuple of float
            ``(min_x, min_y, max_x, max_y)``, or four NaNs when no ring has a vertex. A NaN
            coordinate in any non-empty ring propagates into its bound.
        """
        boxes = [ring.bounding_box() for ring in self._rings if ring.vertex_count > 0]
        if not boxes:
            return (math.nan, math.nan, math.nan, math.nan)
        # ``np.minimum``/``np.maximum`` propagate NaN, as the ``Math.Min``/``Math.Max`` do.
        stacked = np.array(boxes, dtype=np.float64)
        return (float(np.minimum.reduce(stacked[:, 0])), float(np.minimum.reduce(stacked[:, 1])),
                float(np.maximum.reduce(stacked[:, 2])), float(np.maximum.reduce(stacked[:, 3])))

    def contains(self, x: float, y: float) -> bool:
        """Test whether a point lies inside the polygon by even-odd ray casting.

        Each edge counts its lower endpoint and not its upper (the strict/non-strict y
        comparison pair), so a horizontal ray never double-counts a shared vertex. On-edge
        points classify deterministically but are outside the reliability contract.

        Parameters
        ----------
        x : float
            The point's x coordinate.
        y : float
            The point's y coordinate.

        Returns
        -------
        bool
            True when the point is inside (holes excluded by parity).
        """
        inside = False
        for ring in self._rings:
            xs = ring.x.tolist()
            ys = ring.y.tolist()
            count = len(xs)
            j = count - 1
            for i in range(count):
                yi = ys[i]
                yj = ys[j]
                if (yi > y) != (yj > y):
                    xi = xs[i]
                    xj = xs[j]
                    if x < (xj - xi) * (y - yi) / (yj - yi) + xi:
                        inside = not inside
                j = i
        return inside

    def translate(self, offset_x: float, offset_y: float) -> Polygon:
        """Return a copy of this polygon translated by the given offsets.

        Parameters
        ----------
        offset_x : float
            The x offset.
        offset_y : float
            The y offset.

        Returns
        -------
        Polygon
            A new polygon; this polygon is unchanged.
        """
        return Polygon([ring.translate(offset_x, offset_y) for ring in self._rings])

    def validate(self) -> tuple[bool, list[str]]:
        """Validate the polygon against the geometry contract.

        Aggregates each ring's validation with a ``Ring {index}:`` context, then applies the
        polygon-level rules: at least one ring, and a positive net area. A negative net area is an
        error (the outer ring is probably wound clockwise), because the rasterizer keeps only
        positive clipped areas and would return an empty mask.

        Returns
        -------
        tuple
            ``(is_valid, messages)``; messages start with ``"Error: "`` or ``"Warning: "``.
        """
        if not self._rings:
            return (False, ["Error: The polygon has no rings."])
        messages: list[str] = []
        is_valid = True
        for i, ring in enumerate(self._rings):
            ring_valid, ring_messages = ring.validate()
            if not ring_valid:
                is_valid = False
            messages.extend(_insert_ring_context(message, i) for message in ring_messages)
        area = self.area
        if area == 0.0 and is_valid:
            is_valid = False
            messages.append("Error: The polygon has zero net area.")
        elif area < 0.0:
            is_valid = False
            messages.append("Error: The polygon's net area is negative; the outer ring is probably wound "
                            "clockwise instead of counter-clockwise.")
        return (is_valid, messages)

    def to_coordinates(self) -> list[list[list[float]]]:
        """Serialize the polygon as a list of rings, each a list of ``[x, y]`` pairs.

        Returns
        -------
        list
            One coordinate list per ring, in stored order (the test fixture layout).
        """
        return [ring.to_coordinates() for ring in self._rings]

    @classmethod
    def from_coordinates(cls, rings: Iterable[Iterable[Sequence[float]]]) -> Polygon:
        """Deserialize a polygon from a list of coordinate rings.

        Parameters
        ----------
        rings : iterable
            One ``[[x, y], ...]`` list per ring, outer rings counter-clockwise and holes
            clockwise, without repeated closing vertices.

        Returns
        -------
        Polygon
            The polygon.

        Raises
        ------
        TypeError
            If ``rings`` is not iterable or a vertex holds a non-numeric value (the message
            names the ring).
        ValueError
            If a vertex is not a pair (the message names the ring).
        """
        try:
            ring_list = list(rings)
        except TypeError:
            raise TypeError(f"rings must be an iterable of coordinate rings; got {type(rings).__name__}.") from None
        built: list[Ring] = []
        for i, pairs in enumerate(ring_list):
            try:
                built.append(Ring.from_coordinates(pairs))
            except ValueError as error:
                raise ValueError(f"Coordinate ring {i}: {error}") from None
            except TypeError as error:
                raise TypeError(f"Coordinate ring {i}: {error}") from None
        return cls(built)
