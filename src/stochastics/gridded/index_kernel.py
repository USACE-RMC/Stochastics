"""Compute area-fraction watershed kernels and their valid placements on a scan geometry's domain grid.

An ``area-fraction`` kernel weighs each cell of a scan geometry's domain grid by the
fraction of the cell's area that lies inside the watershed, as the reference
``PolygonRasterizer`` computes it. A placement of the kernel is valid under the transposition
per-cell cover rule: every shifted watershed weight is at most the weight, plus
``COVER_TOLERANCE``, of the cell it lands on in the transposition domain restricted to the
valid cells. ``area_fraction_kernel`` computes the kernel, its home position, and its
valid placements.

The fractions are computed in grid index coordinates. Longitude ``x`` and latitude ``y``
map to ``(x - origin_x) / resolution_x`` and ``(y - origin_y) / resolution_y``, where
``(origin_x, origin_y)`` is the grid's lower-left corner, ``GeometryGrid.index_origin``,
so every cell becomes a unit square with integer corners on a grid with origin (0, 0), unit
cells, and the coordinate reference token ``INDEX_GRID_CRS``. The map is affine, so it
leaves area fractions unchanged, and a cell that lies wholly inside a polygon gets a weight
of exactly 1. The rasterizer computes each fraction from shoelace areas on absolute
coordinates, and on longitude and latitude, whose values are large compared with a cell,
those areas carry rounding errors near 1e-8 of a cell: interior weights would then differ
from 1 by far more than the cover rule's tolerance, and valid placements would be lost.

A polygon vertex or edge that lies exactly on a cell edge in longitude and latitude can map a
rounding error away from the integer cell edge, which leaves a weight a hair below 1 and
silently removes placements. ``area_fraction_kernel`` therefore rejects a geometry whose
watershed weights or restricted domain weights include a value within ``UNIT_WEIGHT_GUARD``
of 1 that does not equal 1.

The module implements the ``area-fraction`` convention of Section 2.6, "Kernel
conventions", of the forcing contracts, on the domain grid of Section 2.5, "Grid and index
conventions". It adapts the scan geometry's ``GeometryGrid`` to
``stochastics.geometry.index_grid``, the package's rasterizer and placement search, whose
masks and placements reproduce the reference ones bit for bit.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from stochastics.gridded.scan_geometry import FractionKernel, GeometryGrid
from stochastics.geometry import index_grid
from stochastics.geometry.grid import Grid
from stochastics.geometry.index_grid import COVER_TOLERANCE, INDEX_GRID_CRS, UNIT_WEIGHT_GUARD

__all__ = [
    "COVER_TOLERANCE",
    "INDEX_GRID_CRS",
    "UNIT_WEIGHT_GUARD",
    "area_fraction_kernel",
    "index_rings",
]


def _domain_grid(grid: GeometryGrid) -> Grid:
    """Return the domain grid as a ``Grid`` with its lower-left corner at ``grid.index_origin``."""
    if not isinstance(grid, GeometryGrid):
        raise ValueError(f"grid must be a GeometryGrid; got {type(grid).__name__}.")  # the contract raises ValueError
    origin_x, origin_y = grid.index_origin
    return Grid(origin_x, origin_y, grid.resolution_x, grid.resolution_y, rows=grid.rows, columns=grid.columns,
                crs=grid.crs)


def index_rings(rings: Sequence[tuple[np.ndarray, np.ndarray]],
                grid: GeometryGrid) -> list[tuple[np.ndarray, np.ndarray]]:
    """Map polygon rings from grid coordinates to grid index coordinates.

    A point ``(x, y)`` maps to ``((x - origin_x) / resolution_x, (y - origin_y) / resolution_y)``,
    where ``(origin_x, origin_y)`` is ``grid.index_origin``, the lower-left corner of the
    grid, so cell ``(r, c)`` of the grid becomes the unit square ``[c, c + 1] x [r, r + 1]``.
    The map is affine with positive scales, so it keeps area fractions and ring winding. It is
    ``stochastics.geometry.index_grid.index_rings`` on the domain grid.

    Parameters
    ----------
    rings : sequence of tuple of array_like
        One ``(x, y)`` pair of one-dimensional coordinate arrays per ring, in the grid's
        coordinates: degrees of longitude and latitude for an AORC domain grid.
    grid : GeometryGrid
        The domain grid.

    Returns
    -------
    list of tuple of numpy.ndarray
        One ``(x, y)`` pair of new float64 arrays per ring, in the given order.

    Raises
    ------
    ValueError
        If ``grid`` is not a ``GeometryGrid``, ``rings`` is not a sequence of ``(x, y)``
        pairs, a ring's coordinates are not numeric one-dimensional arrays of equal length,
        or a coordinate is not finite.

    See Also
    --------
    stochastics.geometry.index_grid.index_rings : The same map on a ``Grid``.

    Notes
    -----
    Subtraction and division are correctly rounded, but a coordinate on a cell edge, such as
    ``origin_y + 3 * resolution_y``, need not map exactly to the integer edge: on AORC grids
    it can land about 1e-13 to either side of it.
    """
    return index_grid.index_rings(rings, _domain_grid(grid))


def area_fraction_kernel(watershed_rings: Sequence[tuple[np.ndarray, np.ndarray]],
                             domain_rings: Sequence[tuple[np.ndarray, np.ndarray]],
                             grid: GeometryGrid, valid_cells: np.ndarray) -> FractionKernel:
    """Compute the area-fraction kernel of a watershed and its valid placements on a domain grid.

    The watershed and transposition domain rings are mapped to grid index coordinates with
    ``index_rings`` and rasterized on a grid of unit cells with origin (0, 0) and the
    coordinate reference token ``INDEX_GRID_CRS``, so each weight is the fraction of a cell's
    area inside a polygon. Domain weights on cells that ``valid_cells`` marks invalid become
    zero. A placement shifts the watershed weights by whole rows and columns, and it is valid
    when every shifted watershed weight is at most the restricted domain weight of the cell it
    lands on plus ``COVER_TOLERANCE``. The kernel is the watershed weight grid cropped to the
    bounding window of its positive weights, and the window's position is the home placement.
    The computation is ``stochastics.geometry.index_grid.fractional_kernel`` on the domain
    grid.

    Parameters
    ----------
    watershed_rings : sequence of tuple of array_like
        Rings of the watershed polygon as ``(x, y)`` coordinate arrays in the grid's
        coordinates, exterior rings counter-clockwise and holes clockwise, as
        ``stochastics.catalog.readers.read_geojson_rings`` returns them.
    domain_rings : sequence of tuple of array_like
        Rings of the transposition domain polygon, in the same form.
    grid : GeometryGrid
        The domain grid.
    valid_cells : numpy.ndarray
        Boolean array of the grid's shape, True for the cells whose data are valid.

    Returns
    -------
    FractionKernel
        The float64 weights cropped to their bounding window, the window's position ``row0``
        and ``col0`` in the grid, ``weight_sum`` equal to ``float(weights.sum())``, and the
        ``full``-lattice placement grid of shape ``(rows - h + 1, columns - w + 1)`` for
        weights of shape ``(h, w)``.

    Raises
    ------
    ValueError
        If ``grid`` is not a ``GeometryGrid``, a ring is malformed as ``index_rings``
        describes, ``valid_cells`` is not a boolean array of the grid's shape, the watershed
        covers no cell of the grid, a watershed weight or a restricted domain weight lies
        within ``UNIT_WEIGHT_GUARD`` of 1 without equaling 1, or the home placement is not
        valid because a watershed cell lies outside the domain or on an invalid cell.

    See Also
    --------
    index_rings : Map rings to grid index coordinates.
    stochastics.geometry.index_grid.fractional_kernel : The same kernel on a ``Grid``.

    Notes
    -----
    The placement search lists each valid placement as the flat index of the cell where the
    watershed's anchor cell, its first covered cell in row-major order, lands. The anchor lies
    in the window's first row but not necessarily in its first column, so the placement index
    ``i`` on a grid of ``columns`` columns names placement row
    ``i // columns - (anchor_row - row0)`` and placement column
    ``i % columns - (anchor_column - col0)``.

    Unlike the support rule of ``stochastics.gridded.placement.valid_placement_mask``, which
    the ``stormhub-binary`` kernel uses, the cover rule compares fractions: a watershed that
    covers more of a boundary cell than the restricted domain does cannot be placed there.
    """
    kernel = index_grid.fractional_kernel(watershed_rings, domain_rings, _domain_grid(grid), valid_cells)
    return FractionKernel(weights=kernel.weights, row0=kernel.row0, col0=kernel.col0, weight_sum=kernel.weight_sum,
                        valid_full=kernel.valid_full)
