"""Fractional watershed kernels computed in grid index coordinates, with their valid placements.

A fractional kernel weighs each cell of a domain grid by the fraction of the cell's area that
lies inside the watershed, as ``rasterize`` computes it. A placement of the kernel is valid
under the per-cell cover rule: every shifted watershed weight is at most the weight, plus
``COVER_TOLERANCE``, of the cell it lands on in the transposition domain restricted to the
valid cells. ``fractional_kernel`` computes the kernel, its home position and its valid
placements with the rasterizer and the placement search; the archive scan geometry stores the
result as its ``area-fraction`` kernel.

The fractions are computed in grid index coordinates. A coordinate ``(x, y)`` maps to
``((x - origin_x) / cell_width, (y - origin_y) / cell_height)``, where the origin is the grid's
lower-left corner, so every cell becomes a unit square with integer corners on a grid with
origin (0, 0), unit cells and the coordinate reference token ``INDEX_GRID_CRS``. The map is
affine, so it leaves area fractions unchanged, and a cell that lies wholly inside a polygon
gets a weight of exactly 1. On the grid of unit cells the fractions are computed with the
rasterizer arithmetic (shoelace sums on the index coordinates, which are small
integers at the cell corners, so interior cells are exact), because the ``area-fraction``
kernel convention, and every scan geometry recorded under it, is defined by that arithmetic.
``rasterize`` itself takes each cell's area relative to the cell's corner and also gives
interior cells a weight of exactly 1 on longitude and latitude, but its boundary fractions
differ from these in the last bits.

A polygon vertex or edge that lies exactly on a cell edge in longitude and latitude can map a
rounding error away from the integer cell edge, which leaves a weight a hair below 1 and
silently removes placements. ``fractional_kernel`` therefore rejects a geometry whose
watershed weights or restricted domain weights include a value within ``UNIT_WEIGHT_GUARD``
of 1 that does not equal 1. The guards and their messages are those of the ``area-fraction``
kernel convention (forcing contracts Section 2.6).
"""

from __future__ import annotations

import math
import operator
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from stochastics.geometry.grid import Grid
from stochastics.geometry.placements import valid_placements
from stochastics.geometry.polygon import Polygon, Ring
from stochastics.geometry.rasterize import _rasterize

__all__ = [
    "COVER_TOLERANCE",
    "INDEX_GRID_CRS",
    "UNIT_WEIGHT_GUARD",
    "FractionalKernel",
    "fractional_kernel",
    "index_rings",
]

COVER_TOLERANCE = 1e-12
"""Tolerance of the cover rule: a shifted watershed weight may exceed the domain weight below it by at most this."""

UNIT_WEIGHT_GUARD = 1e-10
"""Distance from 1 within which a watershed or restricted domain weight must equal 1 exactly."""

INDEX_GRID_CRS = "grid-index"
"""Coordinate reference token of the grid of unit cells on which the fractions are computed."""


def _integer(value: object, name: str, minimum: int) -> int:
    """Return an integer that is not a boolean and is at least ``minimum``, or raise ValueError naming it."""
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(f"{name} must be an integer; got {value!r}.")  # the artifact contract raises ValueError
    try:
        number = operator.index(value)  # type: ignore[arg-type]
    except TypeError:
        raise ValueError(f"{name} must be an integer; got {value!r}.") from None
    if number < minimum:
        raise ValueError(f"{name} must be at least {minimum}; got {number}.")
    return number


def _finite(value: object, name: str) -> float:
    """Return a finite number as a Python float, or raise ValueError naming it."""
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, float, np.integer, np.floating)):
        raise ValueError(f"{name} must be a finite number; got {value!r}.")  # the artifact contract raises ValueError
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"{name} must be a finite number; got {number!r}.")
    return number


def _read_only_array(value: object, name: str, dtype: np.dtype) -> np.ndarray:
    """Return a read-only C-ordered copy of a non-empty two-dimensional array of exactly ``dtype``."""
    array = np.asarray(value)
    if array.dtype != dtype or array.ndim != 2 or array.size == 0:
        raise ValueError(f"{name} must be a non-empty two-dimensional {dtype} array; "
                         f"got {array.dtype} with shape {array.shape}.")
    copy = np.array(array, dtype=dtype, order="C", copy=True)
    copy.flags.writeable = False
    return copy


@dataclass(frozen=True, eq=False)
class FractionalKernel:
    """A fractional watershed kernel with its window position and valid placements.

    The weights are the watershed's area fractions of the grid cells, cropped to their
    bounding window, and the kernel mean over a placement is ``sum(w * x) / weight_sum``.
    The arrays are stored as read-only copies.

    Parameters
    ----------
    weights : numpy.ndarray
        Float64 kernel weights of shape ``(h, w)``: finite, not negative, and positive in at
        least one cell.
    row0 : int
        Grid row of the kernel window's first row, which is also the home placement's row;
        not negative.
    col0 : int
        Grid column of the kernel window's first column, which is also the home placement's
        column; not negative.
    weight_sum : float
        Sum of the weights; it must equal ``float(weights.sum())`` exactly (NumPy's pairwise
        sum, the value the scan-geometry artifact records and fingerprints).
    valid_full : numpy.ndarray
        Boolean placement grid of the ``full`` lattice under the cover rule.

    Raises
    ------
    ValueError
        If an array does not have the stated type or shape, a weight is negative or not
        finite, no weight is positive, a position is negative, or ``weight_sum`` differs
        from the sum of the weights.
    """

    weights: np.ndarray
    row0: int
    col0: int
    weight_sum: float
    valid_full: np.ndarray

    def __post_init__(self) -> None:
        """Validate the kernel and store read-only copies of its arrays."""
        weights = _read_only_array(self.weights, "The fractional kernel weights", np.dtype(np.float64))
        if not np.all(np.isfinite(weights)) or np.any(weights < 0.0):
            raise ValueError("The fractional kernel weights must be finite and not negative.")
        if not np.any(weights > 0.0):
            raise ValueError("The fractional kernel weights must be positive in at least one cell.")
        weight_sum = _finite(self.weight_sum, "The fractional kernel weight_sum")
        if weight_sum != float(weights.sum()):
            raise ValueError(f"The fractional kernel weight_sum {weight_sum!r} must equal the sum of its weights, "
                             f"{float(weights.sum())!r}.")
        object.__setattr__(self, "weights", weights)
        object.__setattr__(self, "row0", _integer(self.row0, "The fractional kernel row0", 0))
        object.__setattr__(self, "col0", _integer(self.col0, "The fractional kernel col0", 0))
        object.__setattr__(self, "weight_sum", weight_sum)
        object.__setattr__(self, "valid_full", _read_only_array(self.valid_full, "The fractional kernel valid_full "
                                                                "placements", np.dtype(bool)))

    @property
    def shape(self) -> tuple[int, int]:
        """Kernel shape ``(h, w)``."""
        return (int(self.weights.shape[0]), int(self.weights.shape[1]))

    @property
    def home(self) -> tuple[int, int]:
        """Home placement ``(row0, col0)``, the kernel window's position in the grid."""
        return (self.row0, self.col0)

    @property
    def n_valid_full(self) -> int:
        """Number of valid placements on the ``full`` lattice."""
        return int(np.count_nonzero(self.valid_full))


def index_rings(rings: Sequence[tuple[np.ndarray, np.ndarray]], grid: Grid) -> list[tuple[np.ndarray, np.ndarray]]:
    """Map polygon rings from grid coordinates to grid index coordinates.

    A point ``(x, y)`` maps to ``((x - origin_x) / cell_width, (y - origin_y) / cell_height)``,
    where the origin is the grid's lower-left corner, so cell ``(r, c)`` of the grid becomes
    the unit square ``[c, c + 1] x [r, r + 1]``. The map is affine with positive scales, so it
    keeps area fractions and ring winding.

    Parameters
    ----------
    rings : sequence of tuple of array_like
        One ``(x, y)`` pair of one-dimensional coordinate arrays per ring, in the grid's
        coordinates: degrees of longitude and latitude for an AORC domain grid.
    grid : Grid
        The domain grid in those coordinates.

    Returns
    -------
    list of tuple of numpy.ndarray
        One ``(x, y)`` pair of new float64 arrays per ring, in the given order.

    Raises
    ------
    ValueError
        If ``grid`` is not a ``Grid``, ``rings`` is not a sequence of ``(x, y)`` pairs, a ring's
        coordinates are not numeric one-dimensional arrays of equal length, or a coordinate is
        not finite.

    Notes
    -----
    Subtraction and division are correctly rounded, but a coordinate on a cell edge, such as
    ``origin_y + 3 * cell_height``, need not map exactly to the integer edge: on AORC grids it
    can land about 1e-13 to either side of it.

    Examples
    --------
    >>> import numpy as np
    >>> grid = Grid(-100.0625, 40.0, 0.0625, 0.125, rows=20, columns=28, crs="EPSG:4326")
    >>> x, y = index_rings([(np.array([-100.0625, -98.3125]), np.array([40.0, 42.5]))], grid)[0]
    >>> x.tolist(), y.tolist()
    ([0.0, 28.0], [0.0, 20.0])
    """
    if not isinstance(grid, Grid):
        raise ValueError(f"grid must be a Grid; got {type(grid).__name__}.")  # the kernel contract raises ValueError
    try:
        ring_list = list(rings)
    except TypeError:
        raise ValueError(f"rings must be a sequence of (x, y) coordinate array pairs; "
                         f"got {type(rings).__name__}.") from None
    mapped: list[tuple[np.ndarray, np.ndarray]] = []
    for number, ring in enumerate(ring_list):
        try:
            x, y = ring
        except (TypeError, ValueError):
            raise ValueError(f"Ring {number} must be an (x, y) pair of coordinate arrays.") from None
        try:
            x_values = np.asarray(x, dtype=np.float64)
            y_values = np.asarray(y, dtype=np.float64)
        except (TypeError, ValueError):
            raise ValueError(f"Ring {number} must hold numeric x and y coordinates.") from None
        if x_values.ndim != 1 or y_values.ndim != 1 or x_values.shape != y_values.shape:
            raise ValueError(f"Ring {number} must hold one-dimensional x and y arrays of equal length; "
                             f"got shapes {x_values.shape} and {y_values.shape}.")
        if not (np.all(np.isfinite(x_values)) and np.all(np.isfinite(y_values))):
            raise ValueError(f"Ring {number} holds a coordinate that is not finite.")
        mapped.append(((x_values - grid.origin_x) / grid.cell_width, (y_values - grid.origin_y) / grid.cell_height))
    return mapped


def _check_unit_weights(weights: np.ndarray, name: str) -> None:
    """Raise ValueError when a weight lies within ``UNIT_WEIGHT_GUARD`` of 1 without equaling 1."""
    near = (np.abs(weights - 1.0) <= UNIT_WEIGHT_GUARD) & (weights != 1.0)
    if np.any(near):
        rows, columns = np.nonzero(near)
        row, column = int(rows[0]), int(columns[0])
        raise ValueError(f"The {name} weight {float(weights[row, column])!r} of cell (row {row}, column {column}) "
                         f"lies within {UNIT_WEIGHT_GUARD} of 1 without equaling 1 ({rows.size} such cells): a "
                         "polygon vertex or edge lies a rounding error away from a cell edge in grid index "
                         "coordinates, which would silently remove valid placements. Move the polygon's vertices "
                         "off the cell edges.")


def _polygon(rings: list[tuple[np.ndarray, np.ndarray]]) -> Polygon:
    """Build a polygon from mapped rings."""
    return Polygon([Ring(x, y) for x, y in rings])


def fractional_kernel(watershed_rings: Sequence[tuple[np.ndarray, np.ndarray]],
                      domain_rings: Sequence[tuple[np.ndarray, np.ndarray]], grid: Grid,
                      valid_cells: np.ndarray) -> FractionalKernel:
    """Compute the fractional kernel of a watershed and its valid placements on a domain grid.

    The watershed and transposition domain rings are mapped to grid index coordinates with
    ``index_rings`` and rasterized on a grid of unit cells with origin (0, 0) and the
    coordinate reference token ``INDEX_GRID_CRS``, so each weight is the fraction of a cell's
    area inside a polygon. Domain weights on cells that ``valid_cells`` marks invalid become
    zero. A placement shifts the watershed weights by whole rows and columns, and it is valid
    when every shifted watershed weight is at most the restricted domain weight of the cell it
    lands on plus ``COVER_TOLERANCE``, as ``valid_placements`` finds them. The kernel is the
    watershed weight grid cropped to the bounding window of its positive weights, and the
    window's position is the home placement.

    Parameters
    ----------
    watershed_rings : sequence of tuple of array_like
        Rings of the watershed polygon as ``(x, y)`` coordinate arrays in the grid's
        coordinates, exterior rings counter-clockwise and holes clockwise.
    domain_rings : sequence of tuple of array_like
        Rings of the transposition domain polygon, in the same form.
    grid : Grid
        The domain grid.
    valid_cells : numpy.ndarray
        Boolean array of the grid's shape, True for the cells whose data are valid.

    Returns
    -------
    FractionalKernel
        The float64 weights cropped to their bounding window, the window's position ``row0``
        and ``col0`` in the grid, ``weight_sum`` equal to ``float(weights.sum())``, and the
        ``full``-lattice placement grid of shape ``(rows - h + 1, columns - w + 1)`` for
        weights of shape ``(h, w)``.

    Raises
    ------
    ValueError
        If ``grid`` is not a ``Grid``, a ring is malformed as ``index_rings`` describes,
        ``valid_cells`` is not a boolean array of the grid's shape, the watershed covers no
        cell of the grid, a watershed weight or a restricted domain weight lies within
        ``UNIT_WEIGHT_GUARD`` of 1 without equaling 1, or the home placement is not valid
        because a watershed cell lies outside the domain or on an invalid cell.

    Notes
    -----
    The placement search lists each valid placement as the flat index of the cell where the
    watershed's anchor cell, its first covered cell in row-major order, lands. The anchor lies
    in the window's first row but not necessarily in its first column, so the placement index
    ``i`` on a grid of ``columns`` columns names placement row
    ``i // columns - (anchor_row - row0)`` and placement column
    ``i % columns - (anchor_column - col0)``.

    Unlike the support rule of the stormhub-binary kernel, which keeps every cell the domain
    touches, the cover rule compares fractions: a watershed that covers more of a boundary
    cell than the restricted domain does cannot be placed there.

    Examples
    --------
    >>> import numpy as np
    >>> grid = Grid(0.0, 0.0, 1.0, 1.0, rows=4, columns=5, crs="local")
    >>> watershed = [(np.array([1.0, 2.0, 2.0, 1.0]), np.array([1.0, 1.0, 2.0, 2.0]))]
    >>> domain = [(np.array([0.0, 4.0, 4.0, 0.0]), np.array([0.0, 0.0, 3.0, 3.0]))]
    >>> kernel = fractional_kernel(watershed, domain, grid, np.ones(grid.shape, dtype=bool))
    >>> kernel.home, kernel.shape, kernel.n_valid_full
    ((1, 1), (1, 1), 12)
    """
    watershed = index_rings(watershed_rings, grid)
    domain = index_rings(domain_rings, grid)
    valid = np.asarray(valid_cells)
    if valid.dtype != np.bool_ or valid.shape != grid.shape:
        raise ValueError(f"valid_cells must be a boolean array of the grid's shape {grid.shape}; "
                         f"got {valid.dtype} with shape {valid.shape}.")
    index_grid = Grid(0.0, 0.0, 1.0, 1.0, rows=grid.rows, columns=grid.columns, crs=INDEX_GRID_CRS)
    watershed_mask = _rasterize(_polygon(watershed), index_grid, cell_local=False)
    if watershed_mask.count == 0:
        raise ValueError(f"The watershed covers no cell of the {grid.rows} by {grid.columns} grid; check that its "
                         "rings lie on the grid and that its exterior rings wind counter-clockwise.")
    domain_mask = _rasterize(_polygon(domain), index_grid, cell_local=False).restrict(valid)
    fractions = watershed_mask.to_dense_grid()
    _check_unit_weights(fractions, "watershed")
    _check_unit_weights(domain_mask.to_dense_grid(), "restricted domain")
    region = valid_placements(watershed_mask, domain_mask, COVER_TOLERANCE)
    rows, columns = np.nonzero(fractions > 0.0)
    row0, col0 = int(rows.min()), int(columns.min())
    weights = np.ascontiguousarray(fractions[row0:int(rows.max()) + 1, col0:int(columns.max()) + 1])
    height, width = weights.shape
    valid_full = np.zeros((grid.rows - height + 1, grid.columns - width + 1), dtype=bool)
    indices = region.placement_indices
    valid_full[indices // grid.columns - (region.anchor_row - row0),
               indices % grid.columns - (region.anchor_column - col0)] = True
    if not valid_full[row0, col0]:
        raise ValueError(f"The watershed at its home position (row {row0}, column {col0}) is not a valid placement: a "
                         f"watershed weight exceeds the restricted domain weight of its cell by more than "
                         f"{COVER_TOLERANCE}, because the cell lies outside the domain or is not a valid cell.")
    return FractionalKernel(weights=weights, row0=row0, col0=col0, weight_sum=float(weights.sum()),
                            valid_full=valid_full)
