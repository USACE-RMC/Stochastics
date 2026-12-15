"""A sparse cell-weight mask: the exact fraction of each covered grid cell inside a polygon.

An implementation of ``CellWeightMask``. Masks are produced by the rasterizer, with
cells ordered row-major by flat index; a fully interior cell has weight 1 and boundary cells
carry their true partial fractions, holes already subtracted. ``total_area`` is the polygon's
exact area on the grid (the sum of clipped areas), which equals the polygon area whenever
the polygon lies inside the grid extent. The mask is immutable: its arrays are read-only and
are the buffers the transposition kernels consume.
"""

from __future__ import annotations

import numpy as np

from stochastics.geometry.grid import Grid

__all__ = ["CellWeightMask"]


class CellWeightMask:
    """A sparse row-major cell-weight mask on a grid.

    Parameters
    ----------
    grid : Grid
        The grid the cell indices address.
    cell_indices : array_like of int
        The covered cells' row-major flat indices, strictly increasing, in ``[0, cell_count)``.
    weights : array_like of float
        The covered fraction of each cell's area, parallel to ``cell_indices``.
    total_area : float
        The polygon's exact area on the grid, in squared CRS planar length units.

    Raises
    ------
    TypeError
        If ``grid`` is not a ``Grid``, the indices are not integers, or the weights are not numbers.
    ValueError
        If an array is not one-dimensional, the arrays differ in length, the indices are not
        strictly increasing, or an index lies outside the grid.

    Examples
    --------
    >>> grid = Grid(0.0, 0.0, 1.0, 1.0, rows=2, columns=3, crs="T")
    >>> CellWeightMask(grid, [0, 3, 5], [0.5, 0.75, 1.0], 2.25).to_dense_grid().tolist()
    [[0.5, 0.0, 0.0], [0.75, 0.0, 1.0]]
    """

    __slots__ = ("_cell_indices", "_grid", "_total_area", "_weights")

    def __init__(self, grid: Grid, cell_indices: np.ndarray, weights: np.ndarray, total_area: float) -> None:
        if not isinstance(grid, Grid):
            raise TypeError(f"grid must be a Grid; got {type(grid).__name__}.")
        indices = np.asarray(cell_indices)
        if indices.size == 0 and indices.dtype.kind not in "iu":
            indices = np.zeros(indices.shape, dtype=np.int64)
        if indices.ndim != 1:
            raise ValueError(f"cell_indices must be one-dimensional; got shape {indices.shape}.")
        if indices.dtype.kind not in "iu":
            raise TypeError(f"cell_indices must hold integer flat indices; got dtype {indices.dtype}.")
        indices = np.array(indices, dtype=np.int64, copy=True)
        try:
            values = np.asarray(weights)
        except (TypeError, ValueError):
            raise TypeError("weights must hold numbers.") from None
        if values.size == 0 and values.dtype.kind not in "iuf":
            values = np.zeros(values.shape, dtype=np.float64)
        if values.dtype.kind not in "iuf":
            raise TypeError(f"weights must hold numbers; got dtype {values.dtype}.")
        values = np.array(values, dtype=np.float64, copy=True)
        if values.ndim != 1:
            raise ValueError(f"weights must be one-dimensional; got shape {values.shape}.")
        if indices.size != values.size:
            raise ValueError(f"cell_indices and weights must have the same length; got {indices.size} and {values.size}.")
        if indices.size > 1 and bool(np.any(np.diff(indices) <= 0)):
            raise ValueError("cell_indices must be strictly increasing (row-major order).")
        if indices.size > 0 and (int(indices[0]) < 0 or int(indices[-1]) >= grid.cell_count):
            raise ValueError(f"cell_indices must lie in [0, {grid.cell_count}); got {int(indices[0])} to {int(indices[-1])}.")
        indices.flags.writeable = False
        values.flags.writeable = False
        self._grid = grid
        self._cell_indices = indices
        self._weights = values
        self._total_area = float(total_area)

    @property
    def grid(self) -> Grid:
        """The grid the cell indices address."""
        return self._grid

    @property
    def cell_indices(self) -> np.ndarray:
        """The covered cells' row-major flat indices, strictly increasing (read-only ``int64``)."""
        return self._cell_indices

    @property
    def weights(self) -> np.ndarray:
        """The covered fraction of each cell's area, parallel to ``cell_indices`` (read-only ``float64``)."""
        return self._weights

    @property
    def total_area(self) -> float:
        """The polygon's exact area on the grid, in squared CRS planar length units."""
        return self._total_area

    @property
    def count(self) -> int:
        """The number of covered cells."""
        return int(self._cell_indices.size)

    def to_dense(self) -> np.ndarray:
        """Expand the sparse weights into a dense row-major array.

        Returns
        -------
        numpy.ndarray
            A new float64 array of length ``grid.cell_count`` holding each cell's weight, zero
            where uncovered.
        """
        dense = np.zeros(self._grid.cell_count, dtype=np.float64)
        dense[self._cell_indices] = self._weights
        return dense

    def to_dense_grid(self) -> np.ndarray:
        """Expand the sparse weights into a dense ``(rows, columns)`` array.

        Returns
        -------
        numpy.ndarray
            A new float64 array of shape ``grid.shape``; row 0 is the bottom row, so flip it
            vertically to display north-up.
        """
        return self.to_dense().reshape(self._grid.shape)

    def restrict(self, valid: np.ndarray) -> CellWeightMask:
        """Return a new mask holding only the cells a validity grid marks True.

        Use it to remove transposition-domain cells where data are missing before computing
        valid placements: a watershed cell whose weight exceeds the coverage tolerance can
        then never land on a removed cell. The input mask is not modified.

        Parameters
        ----------
        valid : array_like
            Validity flags of shape ``(rows, columns)`` with row 0 at the bottom, or a flat
            row-major array of length ``rows * columns``; converted with
            ``numpy.asarray(valid, dtype=bool)``, so non-zero numbers count as True.

        Returns
        -------
        CellWeightMask
            The kept cells on the same grid. Its ``total_area`` is ``float(kept.sum())`` (NumPy's
            pairwise sum; see ``docs/determinism.md``)
            times the grid's cell area.

        Raises
        ------
        ValueError
            If ``valid`` has neither the grid's shape nor the flat length.
        """
        rows, columns = self._grid.shape
        flags = np.asarray(valid, dtype=bool)
        if flags.ndim == 2:
            if flags.shape != (rows, columns):
                raise ValueError(f"The validity grid shape {flags.shape} must be ({rows}, {columns}).")
            flags = flags.reshape(-1)
        elif flags.ndim != 1 or flags.size != rows * columns:
            raise ValueError(f"The validity grid must have shape (rows, columns) = ({rows}, {columns}) or be flat of "
                             f"length rows * columns = {rows * columns}; got shape {flags.shape}.")
        keep = flags[self._cell_indices]
        kept_weights = self._weights[keep]
        return CellWeightMask(self._grid, self._cell_indices[keep], kept_weights,
                              float(kept_weights.sum()) * self._grid.cell_area)
