"""A regular planar grid: lower-left origin, cell size, row and column counts, an opaque CRS token.

An implementation of ``GridGeometry``. The origin is the lower-left corner of cell
(0, 0), so row 0 is the bottom row and row indices increase upward with y. Flat cell indices
are row-major, ``row * columns + column``. The CRS token is opaque: the package never
transforms coordinates, and every geometry rasterized on a grid must be expressed in the
grid's own planar units. An equal-area projected CRS is the documented recommendation, since
area weighting is only as good as the projection.
"""

from __future__ import annotations

import math
import operator
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

__all__ = ["Grid"]

_FIELDS = ("origin_x", "origin_y", "cell_width", "cell_height", "rows", "columns", "crs")
"""The serialized field order of ``Grid.to_dict``."""


def _as_float(value: object, name: str) -> float:
    """Return a number as a Python float, or raise ``TypeError`` naming the field."""
    if isinstance(value, (bool, str, bytes)):
        raise TypeError(f"{name} must be a number; got {value!r}.")
    try:
        return float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        raise TypeError(f"{name} must be a number; got {value!r}.") from None


def _as_int(value: object, name: str) -> int:
    """Return an integral number as a Python int, or raise ``TypeError`` naming the field."""
    if isinstance(value, bool):
        raise TypeError(f"{name} must be an integer; got {value!r}.")
    if isinstance(value, float):
        if value.is_integer():
            return int(value)
        raise TypeError(f"{name} must be an integer; got {value!r}.")
    try:
        return operator.index(value)  # type: ignore[arg-type]
    except TypeError:
        raise TypeError(f"{name} must be an integer; got {value!r}.") from None


@dataclass(frozen=True)
class Grid:
    """A regular planar grid with a lower-left origin and row-major flat cell indices.

    Structural validity (positive sizes, positive counts, a non-empty token) is the concern
    of ``validate``, not the constructor, so a not-yet-valid grid can round-trip through
    ``to_dict`` and be reported loudly. The constructor only checks types.

    Parameters
    ----------
    origin_x : float
        The x coordinate of the lower-left corner of cell (0, 0).
    origin_y : float
        The y coordinate of the lower-left corner of cell (0, 0).
    cell_width : float
        The cell width in the CRS planar length unit.
    cell_height : float
        The cell height in the CRS planar length unit.
    rows : int
        The number of rows; row 0 is the bottom row.
    columns : int
        The number of columns; column 0 is the left column.
    crs : str
        The opaque CRS token (WKT or an EPSG string), never interpreted by the package.

    Raises
    ------
    TypeError
        If a coordinate or size is not a number, a count is not an integer, or ``crs`` is
        not a string.

    Examples
    --------
    >>> grid = Grid(0.0, 0.0, 1.0, 1.0, rows=2, columns=3, crs="EPSG:5070")
    >>> grid.flat_index(1, 2)
    5
    >>> grid.cell_containing(2.5, 0.5)
    (0, 2)
    """

    origin_x: float
    origin_y: float
    cell_width: float
    cell_height: float
    rows: int
    columns: int
    crs: str

    def __post_init__(self) -> None:
        """Coerce the numeric fields to Python numbers and check the token type."""
        for name in ("origin_x", "origin_y", "cell_width", "cell_height"):
            object.__setattr__(self, name, _as_float(getattr(self, name), name))
        for name in ("rows", "columns"):
            object.__setattr__(self, name, _as_int(getattr(self, name), name))
        if not isinstance(self.crs, str):
            raise TypeError(f"crs must be a string; got {self.crs!r}.")

    @property
    def crs_token(self) -> str:
        """The CRS token under the name a catalog blob header writes it, ``crs_token``; the same as ``crs``."""
        return self.crs

    @property
    def cell_area(self) -> float:
        """The exact area of one cell, ``cell_width * cell_height``."""
        return self.cell_width * self.cell_height

    @property
    def cell_count(self) -> int:
        """The total number of cells, ``rows * columns``."""
        return self.rows * self.columns

    @property
    def shape(self) -> tuple[int, int]:
        """The grid shape ``(rows, columns)`` of a dense row-major array."""
        return (self.rows, self.columns)

    def flat_index(self, row: int, column: int) -> int:
        """Convert a (row, column) pair to the row-major flat cell index.

        Parameters
        ----------
        row : int
            The row index, 0 at the bottom.
        column : int
            The column index, 0 at the left.

        Returns
        -------
        int
            ``row * columns + column``.
        """
        return row * self.columns + column

    def cell_of(self, flat_index: int) -> tuple[int, int]:
        """Convert a row-major flat cell index back to its (row, column) pair.

        Parameters
        ----------
        flat_index : int
            A flat index in ``[0, cell_count)``.

        Returns
        -------
        tuple of int
            The row and column indices.

        Raises
        ------
        ValueError
            If ``flat_index`` is outside ``[0, cell_count)``.
        """
        index = operator.index(flat_index)
        if not 0 <= index < self.cell_count:
            raise ValueError(f"flat_index must be in [0, {self.cell_count}); got {index}.")
        return divmod(index, self.columns)

    def cell_containing(self, x: float, y: float) -> tuple[int, int]:
        """Find the cell containing a coordinate.

        Cells are half-open, ``[x_min, x_max) x [y_min, y_max)``, under the floor mapping, so
        every coordinate belongs to exactly one cell.

        Parameters
        ----------
        x : float
            The x coordinate.
        y : float
            The y coordinate.

        Returns
        -------
        tuple of int
            The (row, column) of the containing cell. The indices are unclamped and lie outside
            ``[0, rows) x [0, columns)`` for points outside the grid extent.
        """
        column = math.floor((x - self.origin_x) / self.cell_width)
        row = math.floor((y - self.origin_y) / self.cell_height)
        return (row, column)

    def contains_cell(self, row: int, column: int) -> bool:
        """Test whether a (row, column) pair addresses a cell of this grid.

        Parameters
        ----------
        row : int
            The row index.
        column : int
            The column index.

        Returns
        -------
        bool
            True when both indices are in range.
        """
        return 0 <= row < self.rows and 0 <= column < self.columns

    def cell_bounds(self, row: int, column: int) -> tuple[float, float, float, float]:
        """Compute the axis-aligned bounds of one cell.

        Parameters
        ----------
        row : int
            The row index, 0 at the bottom.
        column : int
            The column index, 0 at the left.

        Returns
        -------
        tuple of float
            ``(min_x, min_y, max_x, max_y)``, with ``min_x = origin_x + column * cell_width``
            and ``max_x = min_x + cell_width`` (likewise for y), in the reference evaluation order.
        """
        min_x = self.origin_x + column * self.cell_width
        min_y = self.origin_y + row * self.cell_height
        return (min_x, min_y, min_x + self.cell_width, min_y + self.cell_height)

    def cell_center(self, row: int, column: int) -> tuple[float, float]:
        """Compute the center coordinate of one cell.

        Parameters
        ----------
        row : int
            The row index, 0 at the bottom.
        column : int
            The column index, 0 at the left.

        Returns
        -------
        tuple of float
            The cell center ``(x, y)``.
        """
        return (self.origin_x + (column + 0.5) * self.cell_width, self.origin_y + (row + 0.5) * self.cell_height)

    def extent(self) -> tuple[float, float, float, float]:
        """Compute the grid's full extent.

        Returns
        -------
        tuple of float
            ``(min_x, min_y, max_x, max_y)`` from the origin to the upper-right corner.
        """
        return (self.origin_x, self.origin_y, self.origin_x + self.columns * self.cell_width,
                self.origin_y + self.rows * self.cell_height)

    def has_same_crs(self, other: Grid) -> bool:
        """Test whether another grid carries the identical CRS token.

        The comparison is an exact string match: the token is opaque, so no CRS equivalence
        beyond byte identity is ever inferred.

        Parameters
        ----------
        other : Grid
            The grid to compare against.

        Returns
        -------
        bool
            True when ``other`` is a ``Grid`` with the identical token.
        """
        return isinstance(other, Grid) and self.crs == other.crs

    def validate(self) -> tuple[bool, list[str]]:
        """Validate the grid against the structural contract.

        Errors: a non-finite origin; non-positive or non-finite cell sizes; non-positive row or
        column counts; a blank CRS token (every bound geometry must be able to assert token
        identity).

        Returns
        -------
        tuple
            ``(is_valid, messages)``; each message starts with ``"Error: "``.
        """
        messages: list[str] = []
        is_valid = True
        if not (math.isfinite(self.origin_x) and math.isfinite(self.origin_y)):
            is_valid = False
            messages.append("Error: The grid origin must be finite.")
        if not (math.isfinite(self.cell_width) and self.cell_width > 0.0
                and math.isfinite(self.cell_height) and self.cell_height > 0.0):
            is_valid = False
            messages.append("Error: The cell width and height must be positive finite values.")
        if self.rows < 1 or self.columns < 1:
            is_valid = False
            messages.append("Error: The grid must have at least one row and one column.")
        if not self.crs.strip():
            is_valid = False
            messages.append("Error: The CRS token must be non-empty so bound geometries can assert token identity.")
        return (is_valid, messages)

    def to_dict(self) -> dict[str, Any]:
        """Serialize the grid as a JSON-compatible mapping.

        Returns
        -------
        dict
            The seven fields in declaration order: ``origin_x``, ``origin_y``, ``cell_width``,
            ``cell_height``, ``rows``, ``columns``, ``crs``. Floats are Python floats, so the
            shortest round-trip text written by ``json`` reads back to the identical value.
        """
        return {name: getattr(self, name) for name in _FIELDS}

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> Grid:
        """Deserialize a grid written by ``to_dict`` (the layout of the test fixtures).

        Parameters
        ----------
        payload : Mapping
            A mapping holding exactly the seven fields of ``to_dict``.

        Returns
        -------
        Grid
            The grid.

        Raises
        ------
        TypeError
            If ``payload`` is not a mapping or a field has the wrong type.
        ValueError
            If a field is missing or an unknown key is present.
        """
        if not isinstance(payload, Mapping):
            raise TypeError(f"payload must be a mapping; got {type(payload).__name__}.")
        missing = [name for name in _FIELDS if name not in payload]
        if missing:
            raise ValueError(f"The grid payload is missing {missing}.")
        unknown = sorted(set(payload) - set(_FIELDS))
        if unknown:
            raise ValueError(f"The grid payload holds unknown keys {unknown}.")
        return cls(**{name: payload[name] for name in _FIELDS})
