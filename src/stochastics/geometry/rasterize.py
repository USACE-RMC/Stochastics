"""Deterministic, dependency-free polygon-to-mask conversion by exact per-cell clipping.

An implementation of ``PolygonRasterizer``. For each grid cell the
polygon's bounding box overlaps, every ring is clipped against the cell rectangle with the
Sutherland-Hodgman algorithm (the clip window is convex, so concave subject rings are
supported) and the shoelace area of the clipped result is accumulated. Clipping
preserves vertex order, so a clockwise hole clips to a clockwise polygon whose negative
shoelace area subtracts exactly. The cell weight is the accumulated signed area divided by
the cell's extent; cells with non-positive net area (outside the polygon, or fully inside a
hole) are dropped from the sparse mask.

The cell of column ``c`` spans ``origin_x + c * cell_width`` to ``origin_x + (c + 1) * cell_width``
(likewise for rows), so neighbouring cells share their edges bit for bit and a polygon edge
built the same way lies exactly on a cell edge. The rings are clipped in the grid's
coordinates, but the shoelace sum takes every clipped vertex relative to the cell's lower-left
corner, and the fraction divides by the cell's own extent. A cell wholly inside the polygon
therefore weighs exactly 1 however large the coordinates are (longitude and latitude, or
projected metres), which the cover rule of ``valid_placements`` needs: shoelace areas on
absolute coordinates carry rounding errors relative to the coordinates' magnitude, near 1e-8
of a cell on longitude and latitude, and the cover rule would reject nearly every placement.
The ``PolygonRasterizer`` uses the same cell-local arithmetic, so the two agree bit
for bit.

The clip order (left, right, bottom, top), the intersection formulas
``t = (limit - a) / (b - a)`` and the sequential accumulation orders (ring by ring within a
cell, cells in row-major order for the total) are fixed. The left and right stages depend only
on the cell's column, so they are run once per column and reused for every row of that column.

References: Sutherland, I.E., Hodgman, G.W. (1974), Reentrant polygon clipping,
Communications of the ACM 17(1); Braden, B. (1986), The surveyor's area formula, The College
Mathematics Journal 17(4).
"""

from __future__ import annotations

import math

import numpy as np

from stochastics._kernels import geometry as _compiled
from stochastics.geometry.grid import Grid
from stochastics.geometry.mask import CellWeightMask
from stochastics.geometry.polygon import Polygon

__all__ = ["rasterize"]


def _clip_x(xs: list[float], ys: list[float], limit: float, keep_greater: bool) -> tuple[list[float], list[float]]:
    """Run one Sutherland-Hodgman stage against a vertical edge (left keeps x >= limit, right keeps x <= limit)."""
    count = len(xs)
    if count == 0:
        return [], []
    out_x: list[float] = []
    out_y: list[float] = []
    for i in range(count):
        j = 0 if i + 1 == count else i + 1
        cx = xs[i]
        cy = ys[i]
        nx = xs[j]
        ny = ys[j]
        if keep_greater:
            current_inside = cx >= limit
            next_inside = nx >= limit
        else:
            current_inside = cx <= limit
            next_inside = nx <= limit
        if current_inside:
            out_x.append(cx)
            out_y.append(cy)
            if not next_inside:
                t = (limit - cx) / (nx - cx)
                out_x.append(limit)
                out_y.append(cy + t * (ny - cy))
        elif next_inside:
            t = (limit - cx) / (nx - cx)
            out_x.append(limit)
            out_y.append(cy + t * (ny - cy))
    return out_x, out_y


def _clip_y(xs: list[float], ys: list[float], limit: float, keep_greater: bool) -> tuple[list[float], list[float]]:
    """Run one Sutherland-Hodgman stage against a horizontal edge (bottom keeps y >= limit, top keeps y <= limit)."""
    count = len(xs)
    if count == 0:
        return [], []
    out_x: list[float] = []
    out_y: list[float] = []
    for i in range(count):
        j = 0 if i + 1 == count else i + 1
        cx = xs[i]
        cy = ys[i]
        nx = xs[j]
        ny = ys[j]
        if keep_greater:
            current_inside = cy >= limit
            next_inside = ny >= limit
        else:
            current_inside = cy <= limit
            next_inside = ny <= limit
        if current_inside:
            out_x.append(cx)
            out_y.append(cy)
            if not next_inside:
                t = (limit - cy) / (ny - cy)
                out_x.append(cx + t * (nx - cx))
                out_y.append(limit)
        elif next_inside:
            t = (limit - cy) / (ny - cy)
            out_x.append(cx + t * (nx - cx))
            out_y.append(limit)
    return out_x, out_y


def _local_signed_area(xs: list[float], ys: list[float], local_x: float, local_y: float) -> float:
    """Return the sequential shoelace signed area of a clipped polygon relative to ``(local_x, local_y)``.

    The area is zero below three vertices. Each vertex is taken relative to the cell's lower-left corner before
    the products are formed, so the area carries rounding errors relative to the cell, not to the coordinates'
    magnitude.
    """
    count = len(xs)
    if count < 3:
        return 0.0
    total = 0.0
    for i in range(count):
        j = 0 if i + 1 == count else i + 1
        total += (xs[i] - local_x) * (ys[j] - local_y) - (xs[j] - local_x) * (ys[i] - local_y)
    return 0.5 * total


def rasterize(polygon: Polygon, grid: Grid) -> CellWeightMask:
    """Rasterize a polygon onto a grid as a sparse cell-weight mask of exact area fractions.

    Cells wholly outside the polygon's bounding box are never visited. The polygon may extend
    beyond the grid extent; area outside the grid is simply not represented, so the mask's
    ``total_area`` is the on-grid area. Rasterization is preparation-time work: the returned
    mask is the immutable product the allocation-free kernels consume.

    Parameters
    ----------
    polygon : Polygon
        The polygon to rasterize; holes wound clockwise subtract.
    grid : Grid
        The target grid, in the polygon's coordinate system.

    Returns
    -------
    CellWeightMask
        The covered cells in row-major order with exact area fractions, plus the polygon's
        exact area on the grid.

    Raises
    ------
    TypeError
        If ``polygon`` is not a ``Polygon`` or ``grid`` is not a ``Grid``.
    ValueError
        If the grid fails its structural validation, a ring holds a non-finite vertex (the
        message names the ring and the vertex; the reference saturating integer casts on such
        input are not reproduced), or the polygon's net area is negative (an outer ring wound
        clockwise, which ``Polygon.validate`` also refuses; it would clip to negative areas and
        cover no cell).

    Examples
    --------
    >>> grid = Grid(0.0, 0.0, 1.0, 1.0, rows=3, columns=3, crs="T")
    >>> square = Polygon.from_arrays([0.5, 1.5, 1.5, 0.5], [0.5, 0.5, 1.5, 1.5])
    >>> mask = rasterize(square, grid)
    >>> mask.cell_indices.tolist(), mask.weights.tolist()
    ([0, 1, 3, 4], [0.25, 0.25, 0.25, 0.25])
    """
    if not isinstance(polygon, Polygon):
        raise TypeError(f"polygon must be a Polygon; got {type(polygon).__name__}.")
    net_area = polygon.area
    if net_area < 0.0:
        raise ValueError(f"The polygon has a negative net area ({net_area!r}): its outer ring is probably wound "
                         "clockwise. Wind outer rings counter-clockwise and holes clockwise.")
    return _rasterize(polygon, grid, cell_local=True)


def _rasterize(polygon: Polygon, grid: Grid, cell_local: bool) -> CellWeightMask:
    """Rasterize with cell-local areas (``rasterize``) or with the archive's absolute-coordinate arithmetic.

    ``cell_local=False`` is the arithmetic of the ``area-fraction`` convention (contracts §2.6; cells closed
    at ``min + size``, shoelace sums on the grid's coordinates, weights ``area / cell_area``, the total the
    sequential sum of the clipped areas), which the ``PolygonRasterizer`` used before it took
    cell-local areas. It is exact for interior cells only on grids whose coordinates are
    small integers, which is how its two callers use it, ``geometry.index_grid`` and ``gridded.basin_geometry``:
    the area-fraction kernel convention is defined by that arithmetic on the grid of unit cells. Every other
    caller, ``frequency.areal.sampling_cells`` included, takes the cell-local areas. It does not refuse a negative
    net area (the convention's own guards report the empty watershed).
    """
    if not isinstance(polygon, Polygon):
        raise TypeError(f"polygon must be a Polygon; got {type(polygon).__name__}.")
    if not isinstance(grid, Grid):
        raise TypeError(f"grid must be a Grid; got {type(grid).__name__}.")
    is_valid, messages = grid.validate()
    if not is_valid:
        raise ValueError("The grid is not valid: " + " ".join(messages))
    rings = polygon.rings
    for ring_index, ring in enumerate(rings):
        finite = np.isfinite(ring.x) & np.isfinite(ring.y)
        if not finite.all():
            vertex = int(np.flatnonzero(~finite)[0])
            raise ValueError(f"Ring {ring_index}, vertex {vertex} of the polygon has a non-finite coordinate; "
                             "rasterize needs finite vertices.")

    min_x, min_y, max_x, max_y = polygon.bounding_box()
    if math.isnan(min_x) or not rings:
        return CellWeightMask(grid, np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.float64), 0.0)

    min_row, min_column = grid.cell_containing(min_x, min_y)
    max_row, max_column = grid.cell_containing(max_x, max_y)
    min_row = max(min_row, 0)
    min_column = max(min_column, 0)
    max_row = min(max_row, grid.rows - 1)
    max_column = min(max_column, grid.columns - 1)

    # The compiled clipper runs the four Sutherland-Hodgman stages and the shoelace area of
    # ``_clip_x``, ``_clip_y`` and ``_local_signed_area`` operation for operation, column by column.
    lengths = np.array([ring.x.size for ring in rings], dtype=np.int64)
    offsets = np.zeros(lengths.size + 1, dtype=np.int64)
    np.cumsum(lengths, out=offsets[1:])
    xs = np.concatenate([np.asarray(ring.x, dtype=np.float64) for ring in rings])
    ys = np.concatenate([np.asarray(ring.y, dtype=np.float64) for ring in rings])
    if max_row < min_row or max_column < min_column:
        return CellWeightMask(grid, np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.float64), 0.0)
    values = _compiled.clipped_fractions(xs, ys, offsets, min_row, max_row, min_column, max_column,
                                         float(grid.origin_x), float(grid.origin_y), float(grid.cell_width),
                                         float(grid.cell_height), bool(cell_local))

    # Cells are visited row-major and the total accumulates in that order.
    window_rows, window_columns = np.nonzero(values > 0.0)
    covered = np.ascontiguousarray(values[window_rows, window_columns])
    cell_indices = (window_rows + min_row) * grid.columns + (window_columns + min_column)
    if cell_local:
        weights = covered
        total_area = float(_compiled.sequential_sum(covered * grid.cell_area))
    else:
        weights = covered / grid.cell_area
        total_area = float(_compiled.sequential_sum(covered))
    return CellWeightMask(grid, cell_indices.astype(np.int64), weights, total_area)
