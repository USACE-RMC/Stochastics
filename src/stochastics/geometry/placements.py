"""The valid-placement set of a watershed mask inside a transposition-domain mask.

An implementation of ``ValidPlacementRegion``. A placement is valid when, cell by
cell, the shifted watershed mask weight does not exceed the domain mask weight plus the
coverage tolerance (the per-cell cover rule, default 1e-12): a necessary condition for exact
vector containment that is tighter than RainyDay's all-touched binary inclusion and converges
to the fema-ffrd vector-erosion valid-centroid region under grid refinement. Placements are
quantized to integer cell offsets, and each valid placement is encoded as the row-major flat
index of the shifted position of the watershed's anchor cell (the watershed's first covered
cell in row-major order), so the identity placement's index is the anchor's own flat index.
Storm-footprint data coverage further excludes placements per storm; that exclusion belongs to
the storm catalog and composes with this purely geometric set.

References: Wright, D.B., Mantilla, R., Peters-Lidard, C.D. (2017), A remote sensing-based
tool for assessing rainfall-driven hazards, Environmental Modelling and Software 90;
fema-ffrd/Importance-Sampling-for-SST (MIT), the valid-centroid-region construction: the idea only, the
vector-erosion region this raster rule converges to; no code from that repository is included.
"""

from __future__ import annotations

import math
import operator

import numpy as np

from stochastics.geometry.grid import Grid
from stochastics.geometry.mask import CellWeightMask

__all__ = ["ValidPlacementRegion", "valid_placements", "watershed_anchor"]


class ValidPlacementRegion:
    """The valid placements of a watershed inside a domain, as shifted-anchor flat indices.

    Instances are built by ``valid_placements``; the constructor only validates types.

    Parameters
    ----------
    grid : Grid
        The grid both masks live on.
    placement_indices : array_like of int
        The valid placements as flat indices of the shifted anchor cell, strictly increasing.
    anchor_row : int
        The anchor cell's row (the watershed's first covered cell in row-major order).
    anchor_column : int
        The anchor cell's column.
    coverage_tolerance : float
        The cover-rule tolerance the placements were computed with.

    Raises
    ------
    TypeError
        If ``grid`` is not a ``Grid`` or the indices are not integers.
    ValueError
        If the indices are not one-dimensional, strictly increasing and within the grid.
    """

    __slots__ = ("_anchor_column", "_anchor_row", "_coverage_tolerance", "_grid", "_placement_indices")

    def __init__(self, grid: Grid, placement_indices: np.ndarray, anchor_row: int, anchor_column: int,
                 coverage_tolerance: float) -> None:
        if not isinstance(grid, Grid):
            raise TypeError(f"grid must be a Grid; got {type(grid).__name__}.")
        indices = np.asarray(placement_indices)
        if indices.size == 0 and indices.dtype.kind not in "iu":
            indices = np.zeros(indices.shape, dtype=np.int64)
        if indices.ndim != 1:
            raise ValueError(f"placement_indices must be one-dimensional; got shape {indices.shape}.")
        if indices.dtype.kind not in "iu":
            raise TypeError(f"placement_indices must hold integer flat indices; got dtype {indices.dtype}.")
        indices = np.array(indices, dtype=np.int64, copy=True)
        if indices.size > 1 and bool(np.any(np.diff(indices) <= 0)):
            raise ValueError("placement_indices must be strictly increasing.")
        if indices.size > 0 and (int(indices[0]) < 0 or int(indices[-1]) >= grid.cell_count):
            raise ValueError(f"placement_indices must lie in [0, {grid.cell_count}); "
                             f"got {int(indices[0])} to {int(indices[-1])}.")
        indices.flags.writeable = False
        self._grid = grid
        self._placement_indices = indices
        self._anchor_row = operator.index(anchor_row)
        self._anchor_column = operator.index(anchor_column)
        self._coverage_tolerance = float(coverage_tolerance)

    @property
    def grid(self) -> Grid:
        """The grid both masks live on."""
        return self._grid

    @property
    def placement_indices(self) -> np.ndarray:
        """The valid placements as row-major flat indices of the shifted anchor cell (read-only ``int64``)."""
        return self._placement_indices

    @property
    def anchor_row(self) -> int:
        """The anchor cell's row: the watershed mask's first covered cell in row-major order."""
        return self._anchor_row

    @property
    def anchor_column(self) -> int:
        """The anchor cell's column."""
        return self._anchor_column

    @property
    def coverage_tolerance(self) -> float:
        """The cover-rule tolerance the placements were computed with."""
        return self._coverage_tolerance

    @property
    def count(self) -> int:
        """The number of valid placements."""
        return int(self._placement_indices.size)

    def offset_of(self, placement_index: int) -> tuple[int, int]:
        """Decode one placement index into its (row, column) cell offset from the identity placement.

        Parameters
        ----------
        placement_index : int
            A member of ``placement_indices`` (any flat index of the grid decodes).

        Returns
        -------
        tuple of int
            The row and column offsets to add to every watershed cell.
        """
        row, column = self._grid.cell_of(placement_index)
        return (row - self._anchor_row, column - self._anchor_column)


def watershed_anchor(watershed: CellWeightMask) -> tuple[int, int]:
    """Return the anchor cell of a watershed mask: its first covered cell in row-major order.

    The anchor is ``(anchor_row, anchor_column)`` of every ``ValidPlacementRegion`` built from the mask, so its
    flat index is the identity placement whatever the domain. A placement moves the watershed by
    ``placement - anchor`` cells.

    Parameters
    ----------
    watershed : CellWeightMask
        The watershed cell-weight mask; it must cover at least one cell.

    Returns
    -------
    tuple of int
        ``(row, column)`` of the anchor cell.

    Raises
    ------
    TypeError
        If ``watershed`` is not a ``CellWeightMask``.
    ValueError
        If the mask is empty.
    """
    if not isinstance(watershed, CellWeightMask):
        raise TypeError(f"watershed must be a CellWeightMask; got {type(watershed).__name__}.")
    if watershed.count == 0:
        raise ValueError("The watershed mask is empty.")
    row, column = divmod(int(watershed.cell_indices[0]), watershed.grid.columns)
    return row, column


def valid_placements(watershed: CellWeightMask, domain: CellWeightMask,
                     coverage_tolerance: float = 1e-12) -> ValidPlacementRegion:
    """Compute the valid-placement set of a watershed mask inside a domain mask.

    The search space is every integer offset keeping the watershed's covered-cell bounding box
    inside the grid; a candidate is accepted only if every watershed cell satisfies the cover
    rule against the dense domain weights. Each watershed cell is tested against all offsets
    at once through a slice window of the dense domain array, so the cost is
    O(watershed cells x offsets) in vectorized arithmetic.

    Parameters
    ----------
    watershed : CellWeightMask
        The watershed cell-weight mask; it must cover at least one cell.
    domain : CellWeightMask
        The transposition-domain cell-weight mask on a grid with the same dimensions and CRS
        token. To keep placements on observed data, pass a mask reduced by ``restrict``.
    coverage_tolerance : float, default 1e-12
        The cover-rule tolerance; a shifted watershed cell of weight w is covered by a domain
        cell of weight d unless ``w > d + tolerance``.

    Returns
    -------
    ValidPlacementRegion
        The valid-placement region (possibly empty).

    Raises
    ------
    TypeError
        If either mask is not a ``CellWeightMask``.
    ValueError
        If the masks live on different grids (dimensions or CRS token differ), the watershed
        mask is empty, or the tolerance is negative or non-finite.

    Examples
    --------
    >>> grid = Grid(0.0, 0.0, 1.0, 1.0, rows=3, columns=3, crs="T")
    >>> domain = CellWeightMask(grid, range(9), [1.0] * 9, 9.0)
    >>> region = valid_placements(CellWeightMask(grid, [4], [1.0], 1.0), domain)
    >>> region.count, (region.anchor_row, region.anchor_column), region.offset_of(0)
    (9, (1, 1), (-1, -1))
    """
    if not isinstance(watershed, CellWeightMask):
        raise TypeError(f"watershed must be a CellWeightMask; got {type(watershed).__name__}.")
    if not isinstance(domain, CellWeightMask):
        raise TypeError(f"domain must be a CellWeightMask; got {type(domain).__name__}.")
    tolerance = float(coverage_tolerance)
    if not math.isfinite(tolerance) or tolerance < 0.0:
        raise ValueError(f"coverage_tolerance must be a non-negative finite value; got {coverage_tolerance!r}.")
    grid = watershed.grid
    if (grid.shape != domain.grid.shape or not grid.has_same_crs(domain.grid)
            or grid.origin_x != domain.grid.origin_x or grid.origin_y != domain.grid.origin_y
            or grid.cell_width != domain.grid.cell_width or grid.cell_height != domain.grid.cell_height):
        raise ValueError("The watershed and domain masks must live on the same grid (dimensions, origin, "
                         "cell spacing and CRS token).")
    if watershed.count == 0:
        raise ValueError("The watershed mask is empty.")

    columns = grid.columns
    rows_of, columns_of = np.divmod(watershed.cell_indices, columns)
    min_row, max_row = int(rows_of.min()), int(rows_of.max())
    min_column, max_column = int(columns_of.min()), int(columns_of.max())
    anchor_row, anchor_column = int(rows_of[0]), int(columns_of[0])

    dense = domain.to_dense_grid()
    offset_rows = grid.rows - (max_row - min_row)
    offset_columns = columns - (max_column - min_column)
    valid = np.ones((offset_rows, offset_columns), dtype=bool)
    weights = watershed.weights
    for i in range(watershed.count):
        first_row = int(rows_of[i]) - min_row
        first_column = int(columns_of[i]) - min_column
        window = dense[first_row:first_row + offset_rows, first_column:first_column + offset_columns]
        valid &= ~(weights[i] > window + tolerance)
        if not valid.any():
            break

    offset_row_index, offset_column_index = np.nonzero(valid)
    row_offsets = offset_row_index.astype(np.int64) - min_row
    column_offsets = offset_column_index.astype(np.int64) - min_column
    placements = (anchor_row + row_offsets) * columns + anchor_column + column_offsets
    placements = np.sort(placements, kind="stable")
    return ValidPlacementRegion(grid, placements, anchor_row, anchor_column, tolerance)
