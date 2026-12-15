"""Compiled loops of kNN pattern pairing: the donor windows on the severity axis and the draws within them.

``donor_windows`` finds, for every target, the smallest ball on the log-severity axis that holds ``K`` distinct
storms: each storm's nearest pair is a binary search in that storm's sorted severities, the ball's radius is the
``K``-th smallest of those distances, and the ball is the contiguous window of the globally sorted axis whose
distances do not exceed it (every tie at the radius included). ``donor_draws`` walks the events in window order, so
a window shared by many events (every target above the deepest pair shares one) builds its compensated cumulative
tables once. Distances are ``target - severity`` below the target and ``severity - target`` at or above it, the same
expressions in both kernels, so a storm lies in the window exactly when its nearest distance does not exceed the
radius.
"""

from __future__ import annotations

import math

import numpy as np
from numba import prange

from stochastics._kernels import JIT, PARALLEL_JIT
from stochastics._kernels.sampling import first_above, kahan_step


@PARALLEL_JIT
def donor_windows(logs, storm_starts, storm_logs, targets, neighbours, lo, hi, storms):
    """Fill each target's donor window ``[lo, hi)`` of the sorted axis and its distinct-storm count.

    ``logs`` is the ascending severity axis; ``storm_logs[storm_starts[s]:storm_starts[s + 1]]`` storm ``s``'s
    severities, ascending. A target outside the axis is clamped to its nearest end, where the ordering by distance is
    the ordering by severity, so the window reaches the top or bottom ``K`` storms.
    """
    n = logs.size
    storm_count = storm_starts.size - 1
    low = logs[0]
    high = logs[n - 1]
    for e in prange(targets.size):
        a = targets[e]
        if a < low:
            a = low
        elif a > high:
            a = high
        nearest = np.empty(storm_count)
        for s in range(storm_count):
            start = storm_starts[s]
            stop = storm_starts[s + 1]
            left = start
            right = stop
            while left < right:
                middle = left + (right - left) // 2
                if storm_logs[middle] < a:
                    left = middle + 1
                else:
                    right = middle
            best = math.inf
            if left < stop:
                best = storm_logs[left] - a
            if left > start:
                below = a - storm_logs[left - 1]
                if below < best:
                    best = below
            nearest[s] = best
        radius = np.sort(nearest)[neighbours - 1]
        count = 0
        for s in range(storm_count):
            if nearest[s] <= radius:
                count += 1
        # The first index at or above the target.
        left = 0
        right = n
        while left < right:
            middle = left + (right - left) // 2
            if logs[middle] < a:
                left = middle + 1
            else:
                right = middle
        pivot = left
        # The smallest index below the pivot within the radius (the predicate holds on a suffix of [0, pivot)).
        left = 0
        right = pivot
        while left < right:
            middle = left + (right - left) // 2
            if a - logs[middle] <= radius:
                right = middle
            else:
                left = middle + 1
        lo[e] = left
        # The end of the run from the pivot within the radius (the predicate holds on a prefix of [pivot, n)).
        left = pivot
        right = n
        while left < right:
            middle = left + (right - left) // 2
            if logs[middle] - a <= radius:
                left = middle + 1
            else:
                right = middle
        hi[e] = left
        storms[e] = count


@JIT
def _cumulative(values, start, stop, out):
    """Fill ``out[: stop - start]`` with the normalized compensated cumulative table of ``values[start:stop]``.

    The table of ``stochastics._kernels.sampling.compensated_cumulative`` over the window (the Kahan total, the Kahan
    running sum over it, exactly 1 at the last entry); return the total, or -1 when a positive value adds nothing.
    """
    total = 0.0
    correction = 0.0
    for i in range(start, stop):
        total, correction = kahan_step(total, correction, values[i])
    running = 0.0
    correction = 0.0
    previous = 0.0
    count = stop - start
    for k in range(count):
        running, correction = kahan_step(running, correction, values[start + k])
        value = 1.0 if k == count - 1 else running / total
        if value <= previous:
            return -1.0
        out[k] = value
        previous = value
    return total


@JIT
def donor_draws(masses, logs, lo, hi, order, uniforms, chosen, exponent, nominal_table, tilt_table, tilt_values,
                nominal, proposal, totals):
    """Draw (or check) each event's pair within its window, events taken in ``order`` (grouped by window).

    The nominal law is ``masses`` normalized over the window; with a nonzero ``exponent`` the draw follows the tilt
    ``masses * exp(exponent * logs - max)`` normalized over the window. ``chosen[e] < 0`` draws the event's axis
    position by ``uniforms[e]`` (the first cumulative entry above it, else the last) and writes it; otherwise the
    given position is checked against the window. Writes each event's nominal and proposal probabilities and the
    window's total nominal mass; returns -1, or the first event whose position lies outside its window (or whose
    window lost positive support, ``-2 - e``).
    """
    current_lo = -1
    current_hi = -1
    total = 0.0
    tilt_total = 0.0
    for k in range(order.size):
        e = order[k]
        start = lo[e]
        stop = hi[e]
        if start != current_lo or stop != current_hi:
            total = _cumulative(masses, start, stop, nominal_table)
            if total < 0.0:
                return -2 - e
            if exponent != 0.0:
                top = exponent * logs[start]
                if exponent * logs[stop - 1] > top:
                    top = exponent * logs[stop - 1]
                for i in range(start, stop):
                    tilt_values[i - start] = masses[i] * math.exp(exponent * logs[i] - top)
                tilt_total = _cumulative(tilt_values, 0, stop - start, tilt_table)
                if tilt_total < 0.0:
                    return -2 - e
            current_lo = start
            current_hi = stop
        position = chosen[e]
        if position < 0:
            table = tilt_table if exponent != 0.0 else nominal_table
            position = start + first_above(table, 0, stop - start, uniforms[e])
            chosen[e] = position
        elif position < start or position >= stop:
            return e
        nominal[e] = masses[position] / total
        if exponent != 0.0:
            proposal[e] = tilt_values[position - start] / tilt_total
        else:
            proposal[e] = nominal[e]
        totals[e] = total
    return -1


@JIT
def donor_draws_factor(masses, factors, lo, hi, order, uniforms, chosen, nominal_table, tilt_table, tilt_values,
                       nominal, proposal, totals):
    """``donor_draws`` under a per-position tilt: the draw follows ``masses * factors`` normalized over the window.

    ``factors`` is parallel to ``masses`` (the sorted axis); the nominal law, the window order, the first-above
    inversion, the checks and the return codes are ``donor_draws``'s.
    """
    current_lo = -1
    current_hi = -1
    total = 0.0
    tilt_total = 0.0
    for k in range(order.size):
        e = order[k]
        start = lo[e]
        stop = hi[e]
        if start != current_lo or stop != current_hi:
            total = _cumulative(masses, start, stop, nominal_table)
            if total < 0.0:
                return -2 - e
            for i in range(start, stop):
                tilt_values[i - start] = masses[i] * factors[i]
            tilt_total = _cumulative(tilt_values, 0, stop - start, tilt_table)
            if tilt_total < 0.0:
                return -2 - e
            current_lo = start
            current_hi = stop
        position = chosen[e]
        if position < 0:
            position = start + first_above(tilt_table, 0, stop - start, uniforms[e])
            chosen[e] = position
        elif position < start or position >= stop:
            return e
        nominal[e] = masses[position] / total
        proposal[e] = tilt_values[position - start] / tilt_total
        totals[e] = total
    return -1
