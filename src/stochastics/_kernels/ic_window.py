"""Compiled loops of the initial-condition window checks (``stochastics.recipe.ic_diagnostics``).

- ``window_crps``: the leave-one-year-out continuous ranked probability score of the kernel-weighted window
  ensemble of one index, for every target day and every candidate half-width (Proposal B). Targets are spread over
  threads with ``prange``; each target gathers, sorts and scores its own ensemble inside one thread, so a score never
  depends on the thread count.
- ``permutation_taus``: Kendall's tau-b for every null resampling of the antecedent index (Proposal D).
  ``kendall_tau_b_sorted`` reaches the three integer counts of RMC.Numerics ``Correlation.KendallsTau`` (the score
  S = n_c - n_d and the pairs untied in each variable) by Knight's (1966) merge-sort algorithm in O(n log n) and
  divides as Numerics does, so on finite data it returns Numerics' bits; the observed pairing calls Numerics itself.
  Resamplings are spread over threads.

Every floating-point reduction is a plain sequential loop from a zero accumulator.
"""

from __future__ import annotations

import math

import numpy as np
from numba import prange

from stochastics._kernels import JIT, PARALLEL_JIT

_DAYS = 365


@JIT
def _weighted_crps(values, weights, x0):
    """Return the CRPS of the weighted ensemble (``values`` ascending) at the outcome ``x0``.

    CRPS = sum_i p_i |x_i - x0| - sum_i p_i x_i (P_{i-1} + P_i - 1), with p_i = w_i / sum w and P_i the cumulative
    probability through member i (Gneiting and Raftery 2007, the kernel form of the energy score on sorted members).
    """
    total = 0.0
    for i in range(values.size):
        total += weights[i]
    if total <= 0.0:
        return np.nan
    first = 0.0
    second = 0.0
    before = 0.0
    for i in range(values.size):
        p = weights[i] / total
        after = before + p
        first += p * abs(values[i] - x0)
        second += p * values[i] * (before + after - 1.0)
        before = after
    return first - second


@PARALLEL_JIT
def window_crps(values, keys, day_numbers, key_start, key_days, targets, probabilities, max_offsets, exclusion):
    """Return the leave-one-year-out CRPS of every target day at every candidate half-width.

    Parameters
    ----------
    values : float64[n]
        The index on every record day (NaN on an incomplete day).
    keys : int64[n]
        The leap-free day-of-year key (0 to 364) of every record day.
    day_numbers : int64[n]
        Days since 0001-01-01 of every record day.
    key_start, key_days : int64[366], int64[n]
        The record days grouped by key: the days of key k are ``key_days[key_start[k]:key_start[k + 1]]``.
    targets : int64[m]
        The record days scored.
    probabilities : float64[W, K + 1]
        Row j: the kernel probability of a day offset 0..K at candidate j.
    max_offsets : int64[W]
        The largest offset with a positive probability at each candidate.
    exclusion : int
        Members within ``exclusion`` days of the target (its own year) are left out.

    Returns
    -------
    float64[m, W]
        The scores (NaN where an ensemble is empty).
    """
    count = targets.size
    candidates = max_offsets.size
    widest = 0
    for j in range(candidates):
        if max_offsets[j] > widest:
            widest = max_offsets[j]
    out = np.full((count, candidates), np.nan)
    for i in prange(count):
        t0 = targets[i]
        x0 = values[t0]
        k0 = keys[t0]
        n0 = day_numbers[t0]
        size = 0
        for offset in range(-widest, widest + 1):
            key = (k0 + offset) % _DAYS
            size += key_start[key + 1] - key_start[key]
        member_values = np.empty(size)
        member_offsets = np.empty(size, dtype=np.int64)
        cell_counts = np.zeros(2 * widest + 1, dtype=np.int64)
        member_cells = np.empty(size, dtype=np.int64)
        used = 0
        for offset in range(-widest, widest + 1):
            key = (k0 + offset) % _DAYS
            for position in range(key_start[key], key_start[key + 1]):
                day = key_days[position]
                value = values[day]
                if value != value or abs(day_numbers[day] - n0) <= exclusion:
                    continue
                member_values[used] = value
                member_offsets[used] = abs(offset)
                member_cells[used] = offset + widest
                cell_counts[offset + widest] += 1
                used += 1
        if used == 0:
            continue
        order = np.argsort(member_values[:used], kind="mergesort")
        sorted_values = np.empty(used)
        sorted_offsets = np.empty(used, dtype=np.int64)
        sorted_cells = np.empty(used, dtype=np.int64)
        for r in range(used):
            sorted_values[r] = member_values[order[r]]
            sorted_offsets[r] = member_offsets[order[r]]
            sorted_cells[r] = member_cells[order[r]]
        weights = np.empty(used)
        for j in range(candidates):
            limit = max_offsets[j]
            for r in range(used):
                o = sorted_offsets[r]
                weights[r] = probabilities[j, o] / cell_counts[sorted_cells[r]] if o <= limit else 0.0
            out[i, j] = _weighted_crps(sorted_values, weights, x0)
    return out


@JIT
def _merge_count(values, work):
    """Sort ``values`` ascending (stable, bottom-up merge sort) and return the number of strict inversions removed.

    Iterative rather than recursive: numba's on-disk cache of a recursive function does not survive edits safely.
    """
    n = values.size
    swaps = 0
    width = 1
    while width < n:
        lo = 0
        while lo < n - width:
            mid = lo + width
            hi = min(lo + 2 * width, n)
            i, j, k = lo, mid, lo
            while i < mid and j < hi:
                if values[j] < values[i]:
                    work[k] = values[j]
                    swaps += mid - i
                    j += 1
                else:
                    work[k] = values[i]
                    i += 1
                k += 1
            while i < mid:
                work[k] = values[i]
                i += 1
                k += 1
            while j < hi:
                work[k] = values[j]
                j += 1
                k += 1
            for r in range(lo, hi):
                values[r] = work[r]
            lo += 2 * width
        width *= 2
    return swaps


@JIT
def kendall_tau_b_sorted(first_sorted, second):
    """Return tau-b of ``first_sorted`` (ascending) and ``second`` by Knight's algorithm (Numerics' bits).

    ``second`` is in the order of ``first_sorted``; it is copied, not changed.
    """
    n = first_sorted.size
    y = second.copy()
    total = n * (n - 1) // 2
    tied_first = 0
    tied_both = 0
    start = 0
    while start < n:
        end = start + 1
        while end < n and first_sorted[end] == first_sorted[start]:
            end += 1
        run = end - start
        tied_first += run * (run - 1) // 2
        if run > 1:
            y[start:end] = np.sort(y[start:end])
            r0 = start
            while r0 < end:
                r1 = r0 + 1
                while r1 < end and y[r1] == y[r0]:
                    r1 += 1
                tied_both += (r1 - r0) * (r1 - r0 - 1) // 2
                r0 = r1
        start = end
    work = np.empty(n)
    discordant = _merge_count(y, work)
    tied_second = 0
    start = 0
    while start < n:
        end = start + 1
        while end < n and y[end] == y[start]:
            end += 1
        tied_second += (end - start) * (end - start - 1) // 2
        start = end
    score = total - tied_first - tied_second + tied_both - 2 * discordant
    n1 = total - tied_first
    n2 = total - tied_second
    if n1 == 0 or n2 == 0:
        return np.nan
    return score / (math.sqrt(n1) * math.sqrt(n2))


@PARALLEL_JIT
def permutation_taus(depths, values, pool_start, pool_days, uniforms):
    """Return tau-b of the depths against each null resampling of the antecedent index.

    Resampling r gives storm s the index at ``pool_days[pool_start[s] + min(floor(u n_s), n_s - 1)]``, ``u`` =
    ``uniforms[r, s]`` and ``n_s`` its pool size.
    """
    replicates = uniforms.shape[0]
    storms = depths.size
    order = np.argsort(depths, kind="mergesort")
    ordered = depths[order]
    out = np.empty(replicates)
    for r in prange(replicates):
        drawn = np.empty(storms)
        for position in range(storms):
            s = order[position]
            n = pool_start[s + 1] - pool_start[s]
            pick = int(uniforms[r, s] * n)
            if pick > n - 1:
                pick = n - 1
            drawn[position] = values[pool_days[pool_start[s] + pick]]
        out[r] = kendall_tau_b_sorted(ordered, drawn)
    return out
