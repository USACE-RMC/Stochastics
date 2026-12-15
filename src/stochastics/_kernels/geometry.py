"""Compiled per-cell Sutherland-Hodgman clipping for ``geometry.rasterize``.

The four clip stages and the cell-local shoelace area are the arithmetic of ``rasterize._clip_x``,
``_clip_y`` and ``_local_signed_area``, operation for operation. Columns are independent (the left and
right stages depend only on the column), so they are spread over threads; within a cell the ring
areas are summed sequentially in ring order from a zero accumulator.
"""

from __future__ import annotations

import numpy as np
from numba import prange

from stochastics._kernels import JIT, PARALLEL_JIT


@JIT
def _clip_x(in_x, in_y, count, out_x, out_y, limit, keep_greater):
    """One stage against a vertical edge; returns the output vertex count."""
    if count == 0:
        return 0
    written = 0
    for i in range(count):
        j = 0 if i + 1 == count else i + 1
        cx = in_x[i]
        cy = in_y[i]
        nx = in_x[j]
        ny = in_y[j]
        if keep_greater:
            current_inside = cx >= limit
            next_inside = nx >= limit
        else:
            current_inside = cx <= limit
            next_inside = nx <= limit
        if current_inside:
            out_x[written] = cx
            out_y[written] = cy
            written += 1
            if not next_inside:
                t = (limit - cx) / (nx - cx)
                out_x[written] = limit
                out_y[written] = cy + t * (ny - cy)
                written += 1
        elif next_inside:
            t = (limit - cx) / (nx - cx)
            out_x[written] = limit
            out_y[written] = cy + t * (ny - cy)
            written += 1
    return written


@JIT
def _clip_y(in_x, in_y, count, out_x, out_y, limit, keep_greater):
    """One stage against a horizontal edge; returns the output vertex count."""
    if count == 0:
        return 0
    written = 0
    for i in range(count):
        j = 0 if i + 1 == count else i + 1
        cx = in_x[i]
        cy = in_y[i]
        nx = in_x[j]
        ny = in_y[j]
        if keep_greater:
            current_inside = cy >= limit
            next_inside = ny >= limit
        else:
            current_inside = cy <= limit
            next_inside = ny <= limit
        if current_inside:
            out_x[written] = cx
            out_y[written] = cy
            written += 1
            if not next_inside:
                t = (limit - cy) / (ny - cy)
                out_x[written] = cx + t * (nx - cx)
                out_y[written] = limit
                written += 1
        elif next_inside:
            t = (limit - cy) / (ny - cy)
            out_x[written] = cx + t * (nx - cx)
            out_y[written] = limit
            written += 1
    return written


@JIT
def _local_signed_area(xs, ys, count, local_x, local_y):
    """The sequential shoelace signed area of a clipped polygon relative to ``(local_x, local_y)``, zero below three
    vertices."""
    if count < 3:
        return 0.0
    total = 0.0
    for i in range(count):
        j = 0 if i + 1 == count else i + 1
        total += (xs[i] - local_x) * (ys[j] - local_y) - (xs[j] - local_x) * (ys[i] - local_y)
    return 0.5 * total


@PARALLEL_JIT
def clipped_fractions(xs, ys, ring_offsets, min_row, max_row, min_column, max_column, origin_x, origin_y, cell_width,
                      cell_height, cell_local):
    """Return the ``(rows, columns)`` array of the polygon's clipped coverage of each cell of the window.

    ``xs``/``ys`` hold every ring's vertices back to back, ring ``r`` at
    ``[ring_offsets[r], ring_offsets[r + 1])``. A half-plane stage at most doubles a vertex
    count, which sizes the stage buffers. The rings are clipped in the grid's coordinates.

    With ``cell_local`` true, cell ``(row, column)`` spans ``origin + index * size`` to
    ``origin + (index + 1) * size`` on each axis, so neighbouring cells share their edges exactly; the
    clipped area is the shoelace sum relative to the cell's lower-left corner, divided by the cell's
    extent, and the value returned is that fraction (a cell wholly inside the polygon gets exactly 1).
    With ``cell_local`` false (the reference arithmetic of the area-fraction convention), a cell
    spans ``min`` to ``min + size``, the shoelace sum is taken on the grid's coordinates, and the value
    returned is the clipped area itself.
    """
    ring_count = ring_offsets.size - 1
    rows = max_row - min_row + 1
    columns = max_column - min_column + 1
    areas = np.zeros((rows, columns), dtype=np.float64)
    longest = 0
    for r in range(ring_count):
        length = ring_offsets[r + 1] - ring_offsets[r]
        if length > longest:
            longest = length
    for c in prange(columns):
        column = min_column + c
        cell_min_x = origin_x + column * cell_width
        cell_max_x = origin_x + (column + 1) * cell_width if cell_local else cell_min_x + cell_width
        local_x = cell_min_x if cell_local else 0.0
        stage_x = np.empty(2 * longest, dtype=np.float64)
        stage_y = np.empty(2 * longest, dtype=np.float64)
        band_x = np.empty(4 * ring_offsets[ring_count], dtype=np.float64)
        band_y = np.empty(4 * ring_offsets[ring_count], dtype=np.float64)
        band_counts = np.zeros(ring_count, dtype=np.int64)
        for r in range(ring_count):
            start = ring_offsets[r]
            length = ring_offsets[r + 1] - start
            if length < 3:
                band_counts[r] = -1
                continue
            first = _clip_x(xs[start:start + length], ys[start:start + length], length, stage_x, stage_y, cell_min_x,
                            True)
            band_counts[r] = _clip_x(stage_x, stage_y, first, band_x[4 * start:], band_y[4 * start:], cell_max_x,
                                     False)
        cell_x = np.empty(8 * longest, dtype=np.float64)
        cell_y = np.empty(8 * longest, dtype=np.float64)
        final_x = np.empty(16 * longest, dtype=np.float64)
        final_y = np.empty(16 * longest, dtype=np.float64)
        for k in range(rows):
            row = min_row + k
            cell_min_y = origin_y + row * cell_height
            cell_max_y = origin_y + (row + 1) * cell_height if cell_local else cell_min_y + cell_height
            local_y = cell_min_y if cell_local else 0.0
            clipped = 0.0
            for r in range(ring_count):
                count = band_counts[r]
                if count < 0:
                    continue
                offset = 4 * ring_offsets[r]
                bottom = _clip_y(band_x[offset:], band_y[offset:], count, cell_x, cell_y, cell_min_y, True)
                top = _clip_y(cell_x, cell_y, bottom, final_x, final_y, cell_max_y, False)
                clipped += _local_signed_area(final_x, final_y, top, local_x, local_y)
            if cell_local:
                areas[k, c] = clipped / ((cell_max_x - cell_min_x) * (cell_max_y - cell_min_y))
            else:
                areas[k, c] = clipped
    return areas


@JIT
def sequential_sum(values):
    """Return the sequential sum of a float64 array from a zero accumulator."""
    total = 0.0
    for i in range(values.size):
        total += values[i]
    return total


@JIT
def quad_area_sums(quad_x, quad_y, values, origin_x, origin_y, cell_width, cell_height, rows, columns):
    """Return the per-cell sums of ``area * value`` and of ``area`` over counter-clockwise quadrilaterals.

    ``quad_x``/``quad_y`` are ``(n, 4)``, one quadrilateral per row in grid coordinates; ``values`` holds one
    finite value per quadrilateral. Each quadrilateral is clipped against every grid cell its bounding box meets
    (the four stages of ``clipped_fractions``), and its positive clipped areas are added to the two ``(rows, columns)``
    accumulators, quadrilateral by quadrilateral in input order, from zero.
    """
    sums = np.zeros((rows, columns), dtype=np.float64)
    areas = np.zeros((rows, columns), dtype=np.float64)
    stage_x = np.empty(8, dtype=np.float64)
    stage_y = np.empty(8, dtype=np.float64)
    band_x = np.empty(16, dtype=np.float64)
    band_y = np.empty(16, dtype=np.float64)
    cell_x = np.empty(32, dtype=np.float64)
    cell_y = np.empty(32, dtype=np.float64)
    final_x = np.empty(64, dtype=np.float64)
    final_y = np.empty(64, dtype=np.float64)
    for q in range(quad_x.shape[0]):
        xs = quad_x[q]
        ys = quad_y[q]
        min_x = min(min(xs[0], xs[1]), min(xs[2], xs[3]))
        max_x = max(max(xs[0], xs[1]), max(xs[2], xs[3]))
        min_y = min(min(ys[0], ys[1]), min(ys[2], ys[3]))
        max_y = max(max(ys[0], ys[1]), max(ys[2], ys[3]))
        first_column = max(int(np.floor((min_x - origin_x) / cell_width)), 0)
        last_column = min(int(np.floor((max_x - origin_x) / cell_width)), columns - 1)
        first_row = max(int(np.floor((min_y - origin_y) / cell_height)), 0)
        last_row = min(int(np.floor((max_y - origin_y) / cell_height)), rows - 1)
        for column in range(first_column, last_column + 1):
            cell_min_x = origin_x + column * cell_width
            left = _clip_x(xs, ys, 4, stage_x, stage_y, cell_min_x, True)
            band = _clip_x(stage_x, stage_y, left, band_x, band_y, cell_min_x + cell_width, False)
            if band < 3:
                continue
            for row in range(first_row, last_row + 1):
                cell_min_y = origin_y + row * cell_height
                bottom = _clip_y(band_x, band_y, band, cell_x, cell_y, cell_min_y, True)
                top = _clip_y(cell_x, cell_y, bottom, final_x, final_y, cell_min_y + cell_height, False)
                area = _local_signed_area(final_x, final_y, top, 0.0, 0.0)
                if area > 0.0:
                    sums[row, column] += area * values[q]
                    areas[row, column] += area
    return sums, areas
