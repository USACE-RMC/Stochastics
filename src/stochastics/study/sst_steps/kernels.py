"""The compiled loops of the AORC record stages.

Each kernel does the arithmetic of the numpy code it replaced in the same order and on the same types, so its results are
identical bit for bit; the docstrings name the code each one stands for. Importing this module compiles nothing: numba
compiles a kernel at its first call and keeps it in its cache beside this file.
"""

from __future__ import annotations

import numba
import numpy as np

__all__ = ["first_of_deepest", "gather_cells", "record_sweep", "trailing_maximum", "window_sums"]


@numba.njit(cache=True, nogil=True)
def gather_cells(total, rows, columns, rows_at, columns_at, shift_rows, shift_columns, ratio, normal, out):  # pragma: no cover - compiled
    """Write ``total[r, c]``, or ``total[r, c] * ratio[u] / normal[r, c]``, at ``r = rows_at[u] + shift_rows[p]``, ``c = columns_at[u] + shift_columns[p]``.

    ``pot_score``'s gather of the union cells at each pair's placement, with the same two operations in the same order where the grid is
    normal; ``total`` and ``normal`` are flat over a grid of ``rows`` by ``columns``, and ``ratio`` is empty for source depths. A negative
    row or column counts from the end, as numpy's indexing did; the caller refuses one past either end.
    """
    for p in range(shift_rows.size):
        for u in range(rows_at.size):
            r = rows_at[u] + shift_rows[p]
            c = columns_at[u] + shift_columns[p]
            if r < 0:
                r += rows
            if c < 0:
                c += columns
            i = r * columns + c
            out[p, u] = total[i] * ratio[u] / normal[i] if ratio.size else total[i]


@numba.njit(parallel=True, cache=True, nogil=True)
def record_sweep(counts, first_hour, count_to_in, ring, total, counts_total, depth_hours, depth_out, count_hours, count_out):  # pragma: no cover - compiled
    """Advance the 72-hour running totals of every cell over one day of the record and keep them at the hours asked for.

    ``counts`` is the day ``(24, cells)`` uint16 of record hours ``first_hour`` onward, and ``ring`` ``(cells, 72)`` uint16 the counts of
    the last 72 hours. The depth total is ``pot_score``'s ring in float64 inches, in its order: each hour ``total += hours - ring[t % 72]``
    with ``hours = float64(count) * count_to_in``, then ``ring[t % 72] = hours``; the hours leaving the window are recomputed from their
    counts by the same product, so they are the values the float ring held. The count total is the same window in exact int64
    counts. ``depth_out[i]`` takes the depth total after hour ``depth_hours[i]`` and ``count_out[i]`` the count total after hour
    ``count_hours[i]``; both lists are hours of this day, in order.
    """
    hours, cells = counts.shape
    span = ring.shape[1]
    for c in numba.prange(cells):
        depth_at = 0
        count_at = 0
        for h in range(hours):
            t = first_hour + h
            k = t % span
            count = counts[h, c]
            gone = ring[c, k]
            total[c] += np.float64(count) * count_to_in - np.float64(gone) * count_to_in
            counts_total[c] += np.int64(count) - np.int64(gone)
            ring[c, k] = count
            while depth_at < depth_hours.size and depth_hours[depth_at] == t:
                depth_out[depth_at, c] = total[c]
                depth_at += 1
            while count_at < count_hours.size and count_hours[count_at] == t:
                count_out[count_at, c] = counts_total[c]
                count_at += 1


@numba.njit(parallel=True, cache=True)
def first_of_deepest(values, reach):  # pragma: no cover - compiled
    """Return where a row is wet, no row within ``reach`` after it is deeper and no row within ``reach`` before it is as deep.

    ``values`` is ``(rows, columns)``, each column read on its own. This is ``hour_pass``'s three ``maximum_filter1d`` calls with
    zeros past the ends: the deepest within ``reach`` either side and deeper than every row in the ``reach`` before it. The same
    comparisons on the same values, so the same mask.
    """
    rows, columns = values.shape
    out = np.zeros((rows, columns), dtype=np.bool_)
    for column in numba.prange(columns):
        for row in range(rows):
            value = values[row, column]
            if not value > 0:
                continue
            kept = True
            for step in range(1, reach + 1):
                later = row + step
                if later < rows and values[later, column] > value:
                    kept = False
                    break
                earlier = row - step
                if earlier >= 0 and values[earlier, column] >= value:
                    kept = False
                    break
            out[row, column] = kept
    return out


@numba.njit(parallel=True, cache=True)
def window_sums(buffer, hours):  # pragma: no cover - compiled
    """Return the float32 sums of every ``hours`` consecutive rows of each column, clipped at 0.

    This is ``HourStream.push``'s ``cumsum`` of each column from a leading 0 (float64, row after row), the difference of totals
    ``hours`` apart, the cast to float32 and ``numpy.maximum`` with 0, in that order.
    """
    rows, columns = buffer.shape
    count = max(rows - hours + 1, 0)
    out = np.empty((count, columns), dtype=np.float32)
    for column in numba.prange(columns):
        total = np.empty(rows + 1)
        total[0] = 0.0
        running = 0.0
        for row in range(rows):
            running = running + buffer[row, column] if row else buffer[0, column]
            total[row + 1] = running
        for k in range(count):
            window = np.float32(total[hours + k] - total[k])
            out[k, column] = window if window >= 0 else np.float32(0.0)
    return out


@numba.njit(parallel=True, cache=True)
def trailing_maximum(block, hour_of_step, ring, ring_missing, total, lost, head, seen, hours, best, end_hour, missing_hours):  # pragma: no cover - compiled
    """Advance the trailing window sums of every cell over one year's run of steps.

    ``block`` holds the steps' counts ``(steps, cells)`` int16, -1 missing; ``ring`` (int32) and ``ring_missing`` (int8) the counts
    of the last ``hours`` steps, the oldest at ``head``; ``total`` (int64) and ``lost`` (int32) their sum and missing steps;
    ``seen`` the steps streamed before. A window is valid once ``hours`` steps have streamed and none of its steps is missing,
    and the first step to reach a year's largest valid sum keeps it, as ``numpy.argmax`` and a strictly greater test did. The
    sums are exact integers.
    """
    steps, cells = block.shape
    for c in numba.prange(cells):
        h = head
        window = total[c]
        missing = lost[c]
        top = best[c]
        hour = end_hour[c]
        count_missing = missing_hours[c]
        for s in range(steps):
            value = block[s, c]
            gone = 1 if value < 0 else 0
            count = 0 if gone else np.int32(value)
            window += count - ring[h, c]
            missing += gone - ring_missing[h, c]
            ring[h, c] = count
            ring_missing[h, c] = gone
            count_missing += gone
            if seen + s + 1 >= hours:
                candidate = window if missing == 0 else -1
                if candidate > top:
                    top = candidate
                    hour = hour_of_step[s]
            h += 1
            if h == hours:
                h = 0
        total[c] = window
        lost[c] = missing
        best[c] = top
        end_hour[c] = hour
        missing_hours[c] = count_missing
