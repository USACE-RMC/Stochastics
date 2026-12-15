"""Convert watershed and transposition-domain geometry into cell-weight masks, in pure Python.

Storm transposition needs two geometries on the catalog grid: the watershed whose basin-average
depth is measured, and the transposition domain within which storms may be moved. This module is
the function-style front end of ``stochastics.geometry`` for NumPy callers:

- ``make_polygon`` builds a ``Polygon`` from vertex arrays.
- ``rasterize`` converts a polygon into a ``CellWeightMask`` of exact cell-area fractions.
- ``restrict_mask`` removes mask cells where data are missing.
- ``valid_placements`` finds every grid shift that keeps the watershed inside the domain.
- ``mask_to_dense`` expands a mask into a ``(rows, columns)`` array.

Every function is reproducible bit for bit,
except the rasterizer's weights on grids with non-dyadic origins or cell sizes:
``rasterize`` takes each cell's area relative to the cell's corner, so interior cells weigh exactly 1
on longitude and latitude, and its weights can differ from a corner-origin computation in the last bits.
Polygon rings are implicitly closed, so do not repeat the first vertex at the end. Outer rings
wind counter-clockwise and holes wind clockwise. Masks address cells by the row-major flat index
``row * columns + column``, with row 0 at the bottom of the grid. Coordinates are never
transformed, so supply every geometry in the coordinate reference system of the grid it is
rasterized on.
"""

from __future__ import annotations

from typing import Sequence

import numpy as np

from stochastics.geometry.grid import Grid
from stochastics.geometry.mask import CellWeightMask
from stochastics.geometry.placements import ValidPlacementRegion
from stochastics.geometry.placements import valid_placements as _valid_placements
from stochastics.geometry.polygon import Polygon, Ring
from stochastics.geometry.rasterize import rasterize as _rasterize

__all__ = [
    "make_polygon",
    "mask_to_dense",
    "rasterize",
    "restrict_mask",
    "valid_placements",
]


def make_polygon(rings: Sequence[tuple[np.ndarray, np.ndarray]]) -> Polygon:
    """Build a ``Polygon`` from vertex arrays, one pair per ring.

    A polygon is one or more rings, and its area is the sum of the rings' signed areas. Outer
    rings must wind counter-clockwise (positive signed area) and holes clockwise (negative
    signed area), so holes subtract; the order of the rings does not matter. Rings are
    implicitly closed: the edge from the last vertex back to the first is implied, and the
    first vertex must not be repeated at the end. Coordinates are planar, in the units of the
    coordinate reference system of the grid the polygon will be rasterized on.

    Parameters
    ----------
    rings : sequence of tuple of array_like
        One ``(x, y)`` pair of one-dimensional coordinate arrays per ring. The two arrays of a
        ring must have the same length.

    Returns
    -------
    stochastics.geometry.Polygon
        The immutable polygon, holding copies of the coordinates.

    Raises
    ------
    ValueError
        If an ``x`` or ``y`` array is not one-dimensional, or the two arrays of a ring differ in
        length.
    TypeError
        If an array holds non-numeric values.

    Notes
    -----
    Construction does not check the geometry. ``polygon.validate()`` returns ``(is_valid,
    messages)``: an error for a polygon without rings and for a ring with fewer than three
    distinct vertices, a non-finite coordinate, a repeated closing vertex, or zero area, and
    when the net area is negative, which usually means an outer ring is wound clockwise (``rasterize``
    refuses such a polygon). Self-intersecting rings are not supported and are not detected. The readers in
    ``stochastics.catalog.readers`` remove closing vertices and correct the winding of rings
    they read from files.

    Examples
    --------
    A 4 by 4 square with a 2 by 2 hole:

    >>> import numpy as np
    >>> from stochastics.geometry.spatial import make_polygon
    >>> outer = (np.array([0.0, 4.0, 4.0, 0.0]), np.array([0.0, 0.0, 4.0, 4.0]))
    >>> hole = (np.array([1.0, 1.0, 3.0, 3.0]), np.array([1.0, 3.0, 3.0, 1.0]))
    >>> polygon = make_polygon([outer, hole])
    >>> polygon.area
    12.0
    >>> polygon.validate()[0]
    True
    """
    return Polygon([Ring(x, y) for x, y in rings])


def rasterize(polygon: Polygon, grid: Grid) -> CellWeightMask:
    """Rasterize a polygon into a ``CellWeightMask`` of exact area fractions.

    Each covered cell's weight is the fraction of the cell's area that lies inside the polygon:
    1 for an interior cell and the exact partial fraction for a boundary cell, with holes
    already subtracted. Cells are listed in increasing row-major flat index
    ``row * columns + column``, and cells with no net covered area are omitted.

    Parameters
    ----------
    polygon : stochastics.geometry.Polygon
        Polygon in the grid's coordinate reference system, from ``make_polygon`` or a
        ``stochastics.catalog.readers`` reader.
    grid : stochastics.geometry.Grid
        Grid to rasterize on, normally the storm catalog's ``grid``.

    Returns
    -------
    stochastics.geometry.CellWeightMask
        The sparse mask: ``cell_indices`` holds the flat cell indices, ``weights`` the covered
        fractions, and ``total_area`` the polygon's area inside the grid extent, in squared CRS
        units.

    Raises
    ------
    ValueError
        If the grid is not valid, a vertex is not finite, or the polygon's net area is negative
        (an outer ring wound clockwise).

    See Also
    --------
    mask_to_dense : Expand the mask into a ``(rows, columns)`` array.

    Notes
    -----
    Every ring is clipped with the Sutherland-Hodgman algorithm against each grid cell that the
    polygon's bounding box overlaps, and the clipped areas come from the shoelace formula taken
    relative to the cell's corner, so the weights are exact up to rounding relative to the cell and
    a cell wholly inside the polygon weighs exactly 1 on any grid, longitude and latitude included.
    Parts of the polygon outside the grid are not represented.

    Examples
    --------
    A right triangle over a 2 by 2 grid of unit cells:

    >>> import numpy as np
    >>> from stochastics.geometry import Grid
    >>> from stochastics.geometry.spatial import make_polygon, mask_to_dense, rasterize
    >>> grid = Grid(0.0, 0.0, 1.0, 1.0, 2, 2, "LOCAL")
    >>> triangle = make_polygon([(np.array([0.0, 2.0, 0.0]), np.array([0.0, 0.0, 2.0]))])
    >>> mask = rasterize(triangle, grid)
    >>> mask.total_area
    2.0
    >>> mask_to_dense(mask)
    array([[1. , 0.5],
           [0.5, 0. ]])
    """
    return _rasterize(polygon, grid)


def valid_placements(watershed_mask: CellWeightMask, domain_mask: CellWeightMask,
                     coverage_tolerance: float = 1e-12) -> ValidPlacementRegion:
    """Find every grid shift that keeps the watershed inside the transposition domain.

    A placement shifts the watershed mask by a whole number of rows and columns. It is valid
    when, at every watershed cell, the watershed weight is at most the domain weight of the cell
    it lands on plus ``coverage_tolerance`` (the per-cell cover rule). Only shifts that keep the
    bounding box of the watershed's covered cells on the grid are considered.

    Parameters
    ----------
    watershed_mask : stochastics.geometry.CellWeightMask
        Rasterized watershed. It must cover at least one cell.
    domain_mask : stochastics.geometry.CellWeightMask
        Rasterized transposition domain, on a grid with the same dimensions and CRS token. To
        keep placements on observed data, pass a mask reduced by ``restrict_mask``.
    coverage_tolerance : float, default 1e-12
        Non-negative slack added to each domain weight in the cover rule, which absorbs
        floating-point rounding in the area fractions.

    Returns
    -------
    stochastics.geometry.ValidPlacementRegion
        The valid placements, possibly none. ``placement_indices`` lists each placement, in
        increasing order, as the flat index of the cell where the watershed's anchor cell lands;
        the anchor cell is the watershed cell with the lowest flat index (``anchor_row``,
        ``anchor_column``), and ``offset_of(index)`` converts a placement index to its row and
        column shift.

    See Also
    --------
    restrict_mask : Remove domain cells where data are missing.

    Examples
    --------
    A one-cell watershed and a 2 by 2 domain on a 3 by 3 grid admit four placements:

    >>> import numpy as np
    >>> from stochastics.geometry import Grid
    >>> from stochastics.geometry.spatial import make_polygon, rasterize, valid_placements
    >>> grid = Grid(0.0, 0.0, 1.0, 1.0, 3, 3, "LOCAL")
    >>> cell = make_polygon([(np.array([0.0, 1.0, 1.0, 0.0]), np.array([0.0, 0.0, 1.0, 1.0]))])
    >>> square = make_polygon([(np.array([0.0, 2.0, 2.0, 0.0]), np.array([0.0, 0.0, 2.0, 2.0]))])
    >>> valid_placements(rasterize(cell, grid), rasterize(square, grid)).placement_indices.tolist()
    [0, 1, 3, 4]
    """
    return _valid_placements(watershed_mask, domain_mask, coverage_tolerance)


def restrict_mask(mask: CellWeightMask, valid: np.ndarray) -> CellWeightMask:
    """Zero a mask outside a validity grid, returning a new ``CellWeightMask``.

    Use it to remove transposition-domain cells where data are missing before calling
    ``valid_placements``. A watershed cell whose weight exceeds the coverage tolerance can then
    never land on a removed cell, so every valid placement reads observed data. The input mask
    is not modified; this is ``CellWeightMask.restrict``.

    Parameters
    ----------
    mask : stochastics.geometry.CellWeightMask
        Mask to restrict, typically the rasterized transposition domain.
    valid : array_like
        Validity flags with shape ``(rows, columns)`` and row 0 at the bottom, or a flat
        row-major array of length ``rows * columns``. True keeps a cell's weight and False
        removes the cell; values are converted with ``numpy.asarray(valid, dtype=bool)``.

    Returns
    -------
    stochastics.geometry.CellWeightMask
        A new mask on the same grid holding only the kept cells. Its ``total_area`` is the sum
        of the kept weights times the grid's cell area.

    Raises
    ------
    ValueError
        If ``valid`` has neither the grid's shape nor its flat length.

    See Also
    --------
    stochastics.catalog.blob.load_blob : Returns a validity grid for its catalog.
    valid_placements : Find placements on the restricted domain.
    """
    return mask.restrict(valid)


def mask_to_dense(mask: CellWeightMask) -> np.ndarray:
    """Expand a sparse ``CellWeightMask`` into a dense ``(rows, columns)`` array.

    Parameters
    ----------
    mask : stochastics.geometry.CellWeightMask
        Mask to expand.

    Returns
    -------
    numpy.ndarray
        New float64 array of shape ``(rows, columns)`` holding each cell's weight, with zero
        where the mask does not cover the cell. Row 0 is the grid's bottom row, so use
        ``numpy.flipud`` to display the array north-up.
    """
    return mask.to_dense_grid()
