"""Compiled temperature co-transposition: per-sub-basin area-weighted daily means of a placed temperature block.

Every sub-basin's mean of one day sums ``weights[i] * block[d, r_i + dr, c_i + dc]`` sequentially over its cells
in mask order from a zero accumulator (the float32 block value widened to binary64 exactly) and divides by the
sub-basin's plain weight sum, the reduction order of the reference temperature kernel. Sub-basins run in
parallel; nothing inside one sub-basin's sum is reordered, so the results do not depend on the thread count.
"""

from __future__ import annotations

from numba import prange

from stochastics._kernels import JIT, PARALLEL_JIT


@PARALLEL_JIT
def sub_basin_daily_means(block, days, footprint_rows, footprint_columns, rows, columns, weights, starts,
                          weight_sums, row_offset, column_offset, out):
    """Write ``out[d, s] = sum_i(weights[i] * block[d, local_i]) / weight_sums[s]`` for every day and sub-basin.

    ``block`` is the flat float32 ``(days, footprint_rows, footprint_columns)`` block; the cells of sub-basin
    ``s`` are ``starts[s]`` to ``starts[s + 1]`` of ``rows``/``columns``/``weights``; ``row_offset`` and
    ``column_offset`` are the footprint-local shift of the placement.
    """
    frame = footprint_rows * footprint_columns
    for s in prange(weight_sums.size):
        for d in range(days):
            total = 0.0
            base = d * frame
            for i in range(starts[s], starts[s + 1]):
                total += weights[i] * block[base + (rows[i] + row_offset) * footprint_columns + columns[i] + column_offset]
            out[d, s] = total / weight_sums[s]


@PARALLEL_JIT
def placed_daily_means(block, days, footprint_rows, footprint_columns, rows, columns, weights, starts, weight_sums,
                       row_offsets, column_offsets, out):
    """Write ``sub_basin_daily_means`` of one storm at many placements: ``out[e, d, s]`` for placement ``e``.

    Placements run in parallel; each placement's sums are those of ``sub_basin_daily_means`` exactly.
    """
    frame = footprint_rows * footprint_columns
    for e in prange(row_offsets.size):
        row_offset = row_offsets[e]
        column_offset = column_offsets[e]
        for s in range(weight_sums.size):
            for d in range(days):
                total = 0.0
                base = d * frame
                for i in range(starts[s], starts[s + 1]):
                    total += weights[i] * block[base + (rows[i] + row_offset) * footprint_columns + columns[i]
                                                + column_offset]
                out[e, d, s] = total / weight_sums[s]


@JIT
def sequential_sum(values):
    """Return the sum of a float64 array taken sequentially from ``0.0``."""
    total = 0.0
    for i in range(values.size):
        total += values[i]
    return total
