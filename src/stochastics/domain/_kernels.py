# This file holds code adapted from SLAM-SIGSIM (https://github.com/blfitzgerald/SLAM-SIGSIM, commit 1a55b2a2), used
# under the MIT License. Stochastics itself is under the Zero-Clause BSD licence (LICENSE); the notice below covers the
# ported code and stays with it.
#
# Copyright (c) 2026 Benjamin FitzGerald
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

"""Compiled loops of the transposition-domain stages (internal).

``placement_averages`` ports the placement loop of SLAM-SIGSIM's ``1.PP2WAP.py`` and ``composite_fields`` the
window sums and composites of its ``3.LMC.py`` (MIT licence, Benjamin FitzGerald, carried in ``LICENSES/``).
They call the same numba primitives on the same dtypes in the same order (``np.mean`` of a float32 gather,
``np.sum`` over the time axis, ``np.mean`` and ``np.median`` over years), so their values are SLAM's bit for
bit. The L-moments of the composites are not computed here: they go through RMC.Numerics
(``pynumerics.statistics.linear_moments``). ``prange`` spreads independent anchors over threads; every
reduction stays sequential within an anchor.
"""

from __future__ import annotations

import numpy as np
from numba import prange

from stochastics._kernels import PARALLEL_JIT

__all__ = ["composite_fields", "placement_averages"]


@PARALLEL_JIT
def placement_averages(data, mask_indices, mask_rows, mask_columns, anchor_rows, anchor_columns):  # pragma: no cover
    """Average the masked footprint of every anchor at every stamp; NaN where a footprint cell is missing.

    The footprint of anchor ``(r, c)`` covers rows ``r - mask_rows + 1`` through ``r`` and columns ``c``
    through ``c + mask_columns - 1``; anchors whose footprint leaves the grid stay NaN.
    """
    stamps, rows, columns = data.shape
    results = np.full((anchor_rows.size, stamps), np.nan)
    for index in prange(anchor_rows.size):
        row = anchor_rows[index]
        column = anchor_columns[index]
        row_start = row - mask_rows + 1
        row_stop = row + 1
        column_stop = column + mask_columns
        if row_start < 0 or row_stop > rows or column_stop > columns:
            continue
        for stamp in range(stamps):
            footprint = data[stamp, row_start:row_stop, column:column_stop].flatten()
            values = footprint[mask_indices]
            missing = False
            for cell in range(values.size):
                if np.isnan(values[cell]):
                    missing = True
                    break
            if missing:
                continue
            results[index, stamp] = np.mean(values)
    return results


@PARALLEL_JIT
def composite_fields(precipitation, window_starts, window_ends, mask_indices, mask_rows, mask_columns,
                     anchor_rows, anchor_columns):  # pragma: no cover
    """Return each anchor's mean and median composite of its annual-maximum totals at the mask's cells.

    ``window_starts`` and ``window_ends`` hold, per year and cell, the first and last stamp index of the
    annual-maximum window. The result has shape ``(anchors, 2, cells)``: the mean over years (numba
    ``np.mean``), then the median over years (numba ``np.median``), of each basin cell's window total (numba
    ``np.sum`` over the time axis in the record's dtype). Anchors whose footprint leaves the grid stay NaN, as in
    ``placement_averages``.
    """
    rows, columns = precipitation.shape[1], precipitation.shape[2]
    years = window_starts.shape[0]
    cells = len(mask_indices)
    results = np.full((len(anchor_rows), 2, cells), np.nan)
    for index in prange(len(anchor_rows)):
        row = anchor_rows[index]
        column = anchor_columns[index]
        row_start, row_stop = row - mask_rows + 1, row + 1
        column_start, column_stop = column, column + mask_columns
        if row_start < 0 or row_stop > rows or column_start < 0 or column_stop > columns:
            continue
        totals = np.zeros((years, cells))
        for year in np.arange(years):
            start = window_starts[year, row, column]
            end = window_ends[year, row, column]
            window = precipitation[start:end + 1, row_start:row_stop, column_start:column_stop]
            sums = np.sum(window, 0)
            totals[year, :] = sums.flatten()[mask_indices]
        for cell in np.arange(cells):
            results[index, 0, cell] = np.mean(totals[:, cell])
        for cell in np.arange(cells):
            results[index, 1, cell] = np.median(totals[:, cell])
    return results
