"""Compiled per-stamp and per-batch loops of the archive scans.

``push_units`` is one pass of ``_LegacyUnitsAccumulator.push`` over the cells: the leaving
frame's units are subtracted and the arriving frame's added, cell by cell, in the order the
NumPy statements apply them (the unit sums are exact integers in float64, so no rounding enters
either way). ``score_gathered`` is ``_PlacementScorer.score``'s gather, division and
first-maximum ``argmax`` (a NaN counts as the maximum, as ``numpy.argmax`` treats it).

The scans call these from their year worker threads, so they are serial: the year workers
already occupy the cores, and a compiled parallel region must not be entered from several Python
threads at once under every threading layer numba may select.
"""

from __future__ import annotations

import math

import numpy as np
from stochastics._kernels import JIT


@JIT
def push_units(units, stored, frame, table, valid, subtract, fill_value):
    """Replace a window slot's frame with ``frame`` and update the unit sums; return the frame's fill count.

    With ``subtract`` the slot's previous frame leaves the sums first. Fill cells count only
    inside ``valid``.
    """
    rows, columns = units.shape
    fills = 0
    for r in range(rows):
        for c in range(columns):
            value = units[r, c]
            if subtract:
                value = value - table[stored[r, c] & 0xFFFF]
            arriving = frame[r, c]
            stored[r, c] = arriving
            units[r, c] = value + table[arriving & 0xFFFF]
            if arriving == fill_value and valid[r, c]:
                fills += 1
    return fills


@JIT
def remove_units(units, stored, table, fill_value):
    """Take a slot's frame out of the unit sums and mark the slot unseen (an absent stamp arrives)."""
    rows, columns = units.shape
    for r in range(rows):
        for c in range(columns):
            units[r, c] = units[r, c] - table[stored[r, c] & 0xFFFF]
            stored[r, c] = fill_value


@JIT
def score_gathered(flat, index, weight, home, best_value, best_position, home_value):
    """Per surface row of ``flat``: the first maximum of ``flat[row, index] / weight`` and the home value."""
    for s in range(flat.shape[0]):
        best = flat[s, index[0]] / weight
        position = 0
        if not math.isnan(best):
            for k in range(1, index.size):
                value = flat[s, index[k]] / weight
                if math.isnan(value):
                    best = value
                    position = k
                    break
                if value > best:
                    best = value
                    position = k
        best_value[s] = best
        best_position[s] = position
        home_value[s] = flat[s, home] / weight


@JIT
def add_frame(block_sums, frame):
    """Add an int16 frame into int32 block sums and return the frame's minimum and maximum."""
    rows, columns = frame.shape
    lowest = frame[0, 0]
    highest = frame[0, 0]
    for r in range(rows):
        for c in range(columns):
            value = frame[r, c]
            block_sums[r, c] += value
            if value < lowest:
                lowest = value
            if value > highest:
                highest = value
    return lowest, highest


@JIT
def placement_run_sums(flat, plus, minus, out):
    """Kernel sums from row-wise prefix sums: per placement, the run ends' prefixes minus the run starts'.

    Every term is an integer, so the int64 accumulation equals the reference's chunked NumPy sums
    in the prefix type (exact, or equal modulo the type's width), whatever the order.
    """
    runs = plus.shape[0]
    for p in range(plus.shape[1]):
        total = 0
        for r in range(runs):
            total += np.int64(flat[plus[r, p]]) - np.int64(flat[minus[r, p]])
        out[p] = total


@JIT
def weighted_cell_sums(values, weights, out):
    """Write ``out[i, v] = sum_j values[i, j] * weights[v, j]``, summed sequentially over cells from 0.0.

    ``values`` holds one row of cell values per stamp (exact integers or floats), ``weights`` one row
    of normalized cell weights per basin or sub-basin, and ``out`` one row per stamp; every product is
    formed in float64 and added in cell order, so the result does not depend on the platform's
    vector width.
    """
    for i in range(values.shape[0]):
        for v in range(weights.shape[0]):
            total = 0.0
            for j in range(values.shape[1]):
                total += values[i, j] * weights[v, j]
            out[i, v] = total


@JIT
def window_sums(series, duration, out):
    """Write ``out[s] = series[s] + series[s+1] + ... + series[s+duration-1]``, left to right from 0.0.

    Every window is summed afresh in time order, so no running-sum drift or vector-width
    dependent blocking enters; ``out`` holds the first ``out.size`` windows.
    """
    for s in range(out.size):
        total = 0.0
        for k in range(duration):
            total += series[s + k]
        out[s] = total
