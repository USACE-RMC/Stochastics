"""Compiled storm-response kernels: placement gathers, basin hyetographs and the peak-duration metric.

The placement loops run in parallel across placements; every placement's sums run sequentially
over the watershed cells in mask order from a zero accumulator, exactly as the scalar kernels
(``ResponseKernels.basin_average_depth``, ``write_basin_average_hyetograph``)
sum them. ``find_peak`` is the literal three-branch rolling sum of ``patterns.find_peak``.
"""

from __future__ import annotations

import math

import numpy as np
from numba import prange

from stochastics._kernels import JIT, PARALLEL_JIT
from stochastics._kernels.sampling import kahan_step

PEAK_OK = 0
"""``peak_depths`` status: the pair's metric is valid."""

PEAK_INVALID_RECORD = 1
"""``peak_depths`` status: the pair's hyetograph holds a non-finite or negative depth."""

PEAK_OVERFLOW = 2
"""``peak_depths`` status: the pair's peak depth is not finite."""

PEAK_RATIO = 3
"""``peak_depths`` status: the duration-to-step ratio is not representable (it rounds to zero)."""


@PARALLEL_JIT
def basin_average_depths(collapsed, weighted, rows, columns, row_offsets, column_offsets, footprint_columns,
                         factor, weight_sum, out):
    """Write ``factor * sum_i(weighted[i] * collapsed[local_i]) / weight_sum`` for every placement.

    ``row_offsets``/``column_offsets`` are the footprint-local shifts of each placement; the sum
    over the watershed cells is sequential in mask order from ``0.0``.
    """
    cells = weighted.size
    for p in prange(out.size):
        row_offset = row_offsets[p]
        column_offset = column_offsets[p]
        total = 0.0
        for i in range(cells):
            total += weighted[i] * collapsed[(rows[i] + row_offset) * footprint_columns + columns[i] + column_offset]
        out[p] = factor * total / weight_sum


@JIT
def basin_average_depth(collapsed, weighted, rows, columns, row_offset, column_offset, footprint_columns, factor,
                        weight_sum):
    """Return one placement's ``factor * sum_i(weighted[i] * collapsed[local_i]) / weight_sum`` (serial)."""
    total = 0.0
    for i in range(weighted.size):
        total += weighted[i] * collapsed[(rows[i] + row_offset) * footprint_columns + columns[i] + column_offset]
    return factor * total / weight_sum


@JIT
def find_peak(record, length, step, duration):
    """Return ``(depth, start_hours, status)`` of the largest supported duration integral.

    The caller has checked the step and the duration; this validates the record (status 1 on a
    non-finite or negative value), the duration ratio (status 3 when it rounds to zero) and the
    result (status 2 when the peak is not finite).
    """
    for i in range(length):
        value = record[i]
        if not (value >= 0.0 and value < math.inf):
            return (0.0, 0.0, PEAK_INVALID_RECORD)
    ratio = duration / step
    length_value = float(length)
    steps = ratio if ratio < length_value else length_value
    if steps <= 0.0:
        return (0.0, 0.0, PEAK_RATIO)
    whole = int(math.floor(steps))
    fraction = steps - whole
    total = 0.0
    for i in range(whole):
        total += record[i]
    best = total
    best_start = 0.0
    if fraction == 0.0:
        for start in range(1, length - whole + 1):
            total += record[start + whole - 1] - record[start - 1]
            if total > best:
                best = total
                best_start = float(start)
    elif whole == 0:
        for start in range(length):
            candidate = fraction * record[start]
            if candidate > best:
                best = candidate
                best_start = float(start)
    else:
        for start in range(length - whole):
            candidate = total + fraction * record[start + whole]
            if candidate > best:
                best = candidate
                best_start = float(start)
            total += record[start + whole] - record[start]
            candidate = total + fraction * record[start]
            if candidate > best:
                best = candidate
                best_start = float(start + 1) - fraction
    if not (best > -math.inf and best < math.inf):
        return (best, best_start * step, PEAK_OVERFLOW)
    return (best, best_start * step, PEAK_OK)


@PARALLEL_JIT
def peak_depths(block_by_cell, weighted, rows, columns, row_offsets, column_offsets, footprint_columns, weight_sum,
                step_hours, duration_hours, depths, starts, status):
    """Evaluate the peak-duration depth and start of every placement of one storm.

    ``block_by_cell`` is the storm's float32 block transposed to ``(footprint cells, steps)``. Per
    placement, step ``t``'s basin-average depth is the sum over watershed cells, in mask order from
    ``0.0``, of ``weighted[i] * block[t, local_i]``, divided by ``weight_sum`` (the series
    ``write_basin_average_hyetograph`` writes); ``find_peak`` reads that series. The cells are the
    outer loop and the steps the inner one: every step keeps its own accumulator and receives the
    cells in the same order, so the sums are unchanged while the inner loop runs over contiguous
    memory.
    """
    steps = block_by_cell.shape[1]
    cells = weighted.size
    for p in prange(depths.size):
        row_offset = row_offsets[p]
        column_offset = column_offsets[p]
        series = np.zeros(steps, dtype=np.float64)
        for i in range(cells):
            local = (rows[i] + row_offset) * footprint_columns + columns[i] + column_offset
            w = weighted[i]
            for t in range(steps):
                series[t] += w * np.float64(block_by_cell[local, t])
        for t in range(steps):
            series[t] = series[t] / weight_sum
        depth, start, code = find_peak(series, steps, step_hours, duration_hours)
        depths[p] = depth
        starts[p] = start
        status[p] = code


@PARALLEL_JIT
def selected_peak_depths(block, weighted, rows, columns, row_offsets, column_offsets, footprint_columns, weight_sum,
                         step_hours, duration_hours, depths, starts, status):
    """Evaluate ``peak_depths`` for a few placements straight from the step-major block ``(steps, footprint cells)``.

    Each step's accumulator receives the cells in mask order from ``0.0`` as in ``peak_depths``, so the bits are
    the same; the block is read in place instead of transposed, which is cheaper when few placements are wanted.
    """
    steps = block.shape[0]
    cells = weighted.size
    for p in prange(depths.size):
        row_offset = row_offsets[p]
        column_offset = column_offsets[p]
        series = np.zeros(steps, dtype=np.float64)
        for i in range(cells):
            local = (rows[i] + row_offset) * footprint_columns + columns[i] + column_offset
            w = weighted[i]
            for t in range(steps):
                series[t] += w * np.float64(block[t, local])
        for t in range(steps):
            series[t] = series[t] / weight_sum
        depth, start, code = find_peak(series, steps, step_hours, duration_hours)
        depths[p] = depth
        starts[p] = start
        status[p] = code


@JIT
def series_peaks(series, step_hours, duration_hours, depths, starts, status):
    """Write the ``find_peak`` depth, start and status of every row of a ``(placements, steps)`` series matrix.

    Serial, so the FFT table builder can run one storm per Python thread (the kernel releases the GIL).
    """
    steps = series.shape[1]
    for p in range(series.shape[0]):
        depth, start, code = find_peak(series[p], steps, step_hours, duration_hours)
        depths[p] = depth
        starts[p] = start
        status[p] = code


@JIT
def compensated_selected_sum(depths, mass, threshold, strict):
    """Kahan-sum ``mass[i]`` over the pairs not skipped at the threshold, in table order.

    A pair is skipped when its depth is below the threshold, or equal to it under the strict
    convention; a NaN depth is never skipped.
    """
    total = 0.0
    correction = 0.0
    for i in range(depths.size):
        depth = depths[i]
        if depth < threshold or (strict and depth == threshold):
            continue
        total, correction = kahan_step(total, correction, mass[i])
    return total


@PARALLEL_JIT
def first_invalid_depth(values):
    """Return the first flat index holding a NaN, infinite or negative value, or -1 when there is none.

    Chunks are scanned in parallel, each for its own first invalid index; the smallest of those
    is the first in the whole array.
    """
    chunk = 1 << 18
    chunks = (values.size + chunk - 1) // chunk
    firsts = np.full(chunks, -1, dtype=np.int64)
    for c in prange(chunks):
        stop = min(values.size, (c + 1) * chunk)
        for i in range(c * chunk, stop):
            value = values[i]
            if not (value >= 0.0 and value < math.inf):
                firsts[c] = i
                break
    for c in range(chunks):
        if firsts[c] >= 0:
            return firsts[c]
    return -1


@PARALLEL_JIT
def window_by_cell(block, first_row, stop_row, first_column, stop_column):
    """Copy a footprint window of a ``(steps, rows, columns)`` block into ``(window cells, steps)`` order."""
    steps = block.shape[0]
    width = stop_column - first_column
    out = np.empty(((stop_row - first_row) * width, steps), dtype=block.dtype)
    for r in prange(stop_row - first_row):
        for t in range(steps):
            for c in range(width):
                out[r * width + c, t] = block[t, first_row + r, first_column + c]
    return out


@PARALLEL_JIT
def collapse_over_time(block, field):
    """Sum a ``(steps, cells)`` float32 block over time per cell into ``field``, in time order from ``block[0] + 0.0``.

    The ``+ 0.0`` reproduces a zero accumulator (a negative-zero first
    term becomes positive zero); cells are independent and spread over threads.
    """
    steps = block.shape[0]
    for c in prange(block.shape[1]):
        total = np.float64(block[0, c]) + 0.0
        for t in range(1, steps):
            total += np.float64(block[t, c])
        field[c] = total


@PARALLEL_JIT
def enumeration_sweep(collapsed, field_offsets, placements, placement_offsets, footprint_rows, footprint_columns,
                      footprint_widths, weighted, rows, columns, grid_columns, anchor_row, anchor_column, weight_sum,
                      sorted_depths, sorted_placements, best_depths, best_placements):
    """Evaluate, sort and scan every storm's placement depths in one pass, storms spread over threads.

    Per storm: each placement's depth is ``1.0 * sum_i(weighted[i] * field[local_i]) / weight_sum``
    with the sum sequential in mask order (``ResponseKernels.enumerate_basin_average_depths``);
    the best pair is the first placement attaining the largest non-NaN depth (``-inf`` and ``-1``
    when every depth is NaN or ``-inf``, NaN and ``-1`` for a storm without placements); the
    segment is ordered by (depth, placement) with NaN depths first, a stable sort on the depth of
    pairs already in placement order.
    """
    cells = weighted.size
    for j in prange(field_offsets.size - 1):
        start = placement_offsets[j]
        count = placement_offsets[j + 1] - start
        base = field_offsets[j]
        width = footprint_widths[j]
        row_origin = anchor_row + footprint_rows[j]
        column_origin = anchor_column + footprint_columns[j]
        values = np.empty(count, dtype=np.float64)
        for k in range(count):
            placement = placements[start + k]
            row_offset = placement // grid_columns - row_origin
            column_offset = placement % grid_columns - column_origin
            total = 0.0
            for i in range(cells):
                total += weighted[i] * collapsed[base + (rows[i] + row_offset) * width + columns[i] + column_offset]
            values[k] = 1.0 * total / weight_sum
        if count == 0:
            best_depths[j] = math.nan
            best_placements[j] = -1
            continue
        best = -math.inf
        best_index = -1
        missing = 0
        for k in range(count):
            value = values[k]
            if math.isnan(value):
                missing += 1
            elif value > best:
                best = value
                best_index = k
        best_depths[j] = best
        best_placements[j] = -1 if best_index < 0 else placements[start + best_index]
        slot = start
        if missing:
            for k in range(count):
                if math.isnan(values[k]):
                    sorted_depths[slot] = values[k]
                    sorted_placements[slot] = placements[start + k]
                    slot += 1
            present = np.empty(count - missing, dtype=np.int64)
            n = 0
            for k in range(count):
                if not math.isnan(values[k]):
                    present[n] = k
                    n += 1
            order = present[np.argsort(values[present], kind="mergesort")]
        else:
            order = np.argsort(values, kind="mergesort")
        for k in range(order.size):
            sorted_depths[slot] = values[order[k]]
            sorted_placements[slot] = placements[start + order[k]]
            slot += 1
