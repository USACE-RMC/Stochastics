"""Compiled loops of the date-index chain sampler (``stochastics.chains``).

Every loop is sequential within one chain; the batch kernels spread independent chains over
threads with ``prange`` and run each chain's whole loop inside one thread, so a chain's indices
never depend on the thread count. The only floating-point reductions are the squared kNN
distances, summed feature by feature in feature order from a zero accumulator, and the cumulative
kernel table, summed rank by rank from a zero accumulator.

Draw slots: a chain consumes a fixed sequence of draw slots. A slot with a positive bound ``n``
is an integer pick on ``[0, n)``; a slot with bound zero is a uniform on ``[0, 1)``. The slots are
resolved before the chain runs, either from caller uniforms (pick = ``min(floor(u * n), n - 1)``)
or from the raw 32-bit stream of the Mersenne Twister (``next_int(n)`` rejection and
``next_double``), so the chain kernels read resolved values only.
"""

from __future__ import annotations

import math

import numpy as np
from numba import prange

from stochastics._kernels import JIT, PARALLEL_JIT
from stochastics._kernels.sampling import first_above

KERNEL_LALL_SHARMA = 0
"""The 1/j kernel of Lall and Sharma."""

KERNEL_UNIFORM = 1
"""The uniform kernel over the k nearest neighbours."""

_TWO_POW_M32 = 1.0 / 4294967296.0


# --------------------------------------------------------------------------------------------- #
# Pools
# --------------------------------------------------------------------------------------------- #


@JIT
def valid_runs(valid):
    """Return, for each step, the number of consecutive valid steps starting there (0 at a gap)."""
    n = valid.size
    runs = np.zeros(n, dtype=np.int64)
    count = 0
    for i in range(n - 1, -1, -1):
        if valid[i]:
            count += 1
        else:
            count = 0
        runs[i] = count
    return runs


@JIT
def _member(kind, width, key, record_key):
    """Whether a record step with season key ``record_key`` belongs to the pool of ``key``."""
    if kind == 0:
        return True
    if kind == 1:
        cycle = 12
    else:
        cycle = 365
    distance = abs(record_key - key)
    if cycle - distance < distance:
        distance = cycle - distance
    return distance <= width


@JIT
def build_pools(record_keys, kind, width, key_count, runs, min_run, record_phases, phases):
    """Return the CSR pools ``(offsets, indices)`` of the steps whose valid run is at least ``min_run``.

    ``kind`` is 0 (no season), 1 (month circle of 12, keys 0-11) or 2 (day-of-year circle of 365,
    keys 0-364); a step belongs to the season of key ``q`` when its circular key distance is at most
    ``width``. A sub-daily record splits each season by step of the day: pool ``q * phases + h``
    holds the season's steps at step ``h`` of the day (``record_phases``); a record of a day or
    longer has one phase. Each pool lists record indices in ascending order.
    """
    n = record_keys.size
    pool_count = key_count * phases
    counts = np.zeros(pool_count, dtype=np.int64)
    for i in range(n):
        if runs[i] < min_run:
            continue
        h = record_phases[i]
        if kind == 0:
            counts[h] += 1
            continue
        for q in range(key_count):
            if _member(kind, width, q, record_keys[i]):
                counts[q * phases + h] += 1
    offsets = np.zeros(pool_count + 1, dtype=np.int64)
    for q in range(pool_count):
        offsets[q + 1] = offsets[q] + counts[q]
    indices = np.empty(offsets[pool_count], dtype=np.int64)
    fill = offsets[:pool_count].copy()
    for i in range(n):
        if runs[i] < min_run:
            continue
        h = record_phases[i]
        if kind == 0:
            indices[fill[h]] = i
            fill[h] += 1
            continue
        for q in range(key_count):
            if _member(kind, width, q, record_keys[i]):
                pool = q * phases + h
                indices[fill[pool]] = i
                fill[pool] += 1
    return offsets, indices


# --------------------------------------------------------------------------------------------- #
# Draw slots
# --------------------------------------------------------------------------------------------- #


@JIT
def resolve_uniform(uniforms, bounds, out):
    """Resolve each slot from its uniform: ``min(floor(u * n), n - 1)`` for a bound ``n``, ``u`` for bound 0."""
    for s in range(bounds.size):
        u = uniforms[s]
        bound = bounds[s]
        if bound > 0:
            pick = math.floor(u * bound)
            if pick > bound - 1:
                pick = bound - 1
            out[s] = pick
        else:
            out[s] = u


@JIT
def resolve_raw(raw, bounds, start, out):
    """Resolve slots from raw 32-bit outputs; return ``(raw used, next slot)``.

    A slot with bound ``n`` is ``Next(n)``: raw outputs at or above ``2**32 - 1 - ((2**32 - 1) % n)``
    are rejected and the first accepted one gives ``raw % n``. A slot with bound zero is
    ``NextDouble``: ``raw * 2**-32``. Each slot takes at least one raw output, so a caller that
    fetches no more raw outputs than slots remain never overdraws the generator.
    """
    used = 0
    s = start
    while s < bounds.size and used < raw.size:
        bound = bounds[s]
        value = np.int64(raw[used])
        used += 1
        if bound > 0:
            threshold = 4294967295 - (4294967295 % bound)
            if value < threshold:
                out[s] = value % bound
                s += 1
        else:
            out[s] = value * _TWO_POW_M32
            s += 1
    return used, s


@JIT
def block_bounds(keys, offsets, block_steps, length, bounds):
    """Fill the slot bounds of a block chain: one pool-size bound per block start; return the minimum bound."""
    smallest = np.int64(9223372036854775807)
    s = 0
    for k in range(0, length, block_steps):
        key = keys[k]
        size = offsets[key + 1] - offsets[key]
        bounds[s] = size
        if size < smallest:
            smallest = size
        s += 1
    return smallest


@JIT
def knn_bounds(keys, offsets, neighbours, kernel, length, bounds):
    """Fill the slot bounds of a kNN chain; return the size of the smallest pool visited.

    Slot 0 picks the first state from the pool of ``keys[0]``; slot ``k`` (``k >= 1``) chooses the
    neighbour rank among the candidates of ``keys[k - 1]``: an integer on ``[0, k_n)`` under the
    uniform kernel, a uniform under the Lall-Sharma kernel.
    """
    smallest = offsets[keys[0] + 1] - offsets[keys[0]]
    bounds[0] = smallest
    for k in range(1, length):
        key = keys[k - 1]
        size = offsets[key + 1] - offsets[key]
        if size < smallest:
            smallest = size
        if kernel == KERNEL_UNIFORM:
            bounds[k] = neighbours[key]
        else:
            bounds[k] = 0
    return smallest


@JIT
def stationary_bounds(keys, offsets, length, bounds):
    """Fill the slot bounds of a stationary-bootstrap chain; return the size of the smallest pool visited.

    Slot 0 picks the first start; at each later step slot ``2k - 1`` is the restart uniform and slot
    ``2k`` the start pick from the pool of ``keys[k]``, consumed whether or not the step restarts.
    """
    smallest = offsets[keys[0] + 1] - offsets[keys[0]]
    bounds[0] = smallest
    for k in range(1, length):
        key = keys[k]
        size = offsets[key + 1] - offsets[key]
        if size < smallest:
            smallest = size
        bounds[2 * k - 1] = 0
        bounds[2 * k] = size
    return smallest


# --------------------------------------------------------------------------------------------- #
# Chains
# --------------------------------------------------------------------------------------------- #


@JIT
def block_chain(resolved, keys, offsets, indices, block_steps, out, restarts):
    """Write a block-bootstrap chain: a pool start at every multiple of ``block_steps``, then consecutive steps."""
    length = out.size
    s = 0
    for k in range(0, length, block_steps):
        key = keys[k]
        start = indices[offsets[key] + np.int64(resolved[s])]
        s += 1
        restarts[k] = True
        stop = min(k + block_steps, length)
        for q in range(k, stop):
            out[q] = start + (q - k)


@JIT
def stationary_chain(resolved, keys, offsets, indices, valid, probability, circular, out, restarts):
    """Write a stationary-bootstrap chain: restart on ``u < p`` or a continuation off the record or into a gap."""
    length = out.size
    n = valid.size
    key = keys[0]
    out[0] = indices[offsets[key] + np.int64(resolved[0])]
    restarts[0] = True
    for k in range(1, length):
        u = resolved[2 * k - 1]
        pick = np.int64(resolved[2 * k])
        following = out[k - 1] + 1
        if circular and following >= n:
            following -= n
        blocked = following >= n or not valid[following]
        if u < probability or blocked:
            key = keys[k]
            out[k] = indices[offsets[key] + pick]
            restarts[k] = True
        else:
            out[k] = following


@JIT
def cumulative_kernel(kernel, count):
    """Return the cumulative selection table ``c_1..c_count`` of a kernel; the last entry is exactly 1."""
    table = np.empty(count, dtype=np.float64)
    if kernel == KERNEL_UNIFORM:
        for r in range(count):
            table[r] = (r + 1) / count
        return table
    total = 0.0
    for r in range(count):
        total += 1.0 / (r + 1)
        table[r] = total
    for r in range(count):
        table[r] = table[r] / total
    return table


@JIT
def search_rank(table, u):
    """Return the first rank whose cumulative entry is strictly above ``u`` (the last rank otherwise)."""
    return first_above(table, 0, table.size, u)


@JIT
def _insert(best_d, best_j, kept, capacity, d, j):
    """Insert ``(d, j)`` into the ascending top list; candidates arrive in ascending ``j``; return the new size."""
    if kept == capacity:
        if not d < best_d[kept - 1]:
            return kept
        position = kept - 1
    else:
        position = kept
        kept += 1
    while position > 0 and d < best_d[position - 1]:
        best_d[position] = best_d[position - 1]
        best_j[position] = best_j[position - 1]
        position -= 1
    best_d[position] = d
    best_j[position] = j
    return kept


@JIT
def knn_chain(resolved, keys, offsets, indices, features, coefficients, neighbours, tables, table_offsets,
              kernel, share_ties, out, restarts, distances, best_d, best_j):
    """Write a k-nearest-neighbour successor chain.

    At each step the candidates of the previous step's season key are ranked by the weighted
    squared standardized distance ``sum_m c_m (x_jm - x_im)^2`` (summed in feature order), ties to
    the lower record index; the chosen rank's record index plus one is the next state. Under the
    Lall-Sharma kernel the rank is the first whose cumulative 1/j weight exceeds the slot's
    uniform. With ``share_ties`` the kernel mass of each group of equal distances is shared
    equally by every member of the group (the group at the k-th distance includes every candidate
    at that distance), and the member is chosen from the same uniform's position inside the group.
    ``distances``, ``best_d`` and ``best_j`` are caller scratch sized to the largest pool and the
    largest neighbour count.
    """
    length = out.size
    dims = features.shape[1]
    point = np.empty(dims, dtype=np.float64)
    weight = np.empty(dims, dtype=np.float64)
    key = keys[0]
    out[0] = indices[offsets[key] + np.int64(resolved[0])]
    restarts[0] = True
    for k in range(1, length):
        key = keys[k - 1]
        state = out[k - 1]
        for m in range(dims):
            point[m] = features[state, m]
            weight[m] = coefficients[key, m]
        lo = offsets[key]
        size = offsets[key + 1] - lo
        capacity = neighbours[key]
        kept = 0
        worst = np.inf
        for c in range(size):
            j = indices[lo + c]
            d = 0.0
            for m in range(dims):
                diff = features[j, m] - point[m]
                d += weight[m] * (diff * diff)
            distances[c] = d
            if kept < capacity or d < worst:
                kept = _insert(best_d, best_j, kept, capacity, d, j)
                if kept == capacity:
                    worst = best_d[kept - 1]
        table = tables[table_offsets[capacity - 1]:table_offsets[capacity - 1] + capacity]
        if kernel == KERNEL_UNIFORM:
            rank = np.int64(resolved[k])
            out[k] = best_j[rank] + 1
            continue
        u = resolved[k]
        rank = search_rank(table, u)
        if not share_ties:
            out[k] = best_j[rank] + 1
            continue
        boundary = best_d[capacity - 1]
        if best_d[rank] < boundary:
            first = rank
            while first > 0 and best_d[first - 1] == best_d[rank]:
                first -= 1
            last = rank
            while last + 1 < capacity and best_d[last + 1] == best_d[rank]:
                last += 1
            members = last - first + 1
        else:
            first = rank
            while first > 0 and best_d[first - 1] == boundary:
                first -= 1
            last = capacity - 1
            members = 0
            for c in range(size):
                if distances[c] == boundary:
                    members += 1
        lower = 0.0 if first == 0 else table[first - 1]
        upper = table[last]
        offset = np.int64(math.floor((u - lower) / (upper - lower) * members))
        if offset > members - 1:
            offset = members - 1
        if offset < 0:
            offset = 0
        if best_d[rank] < boundary:
            out[k] = best_j[first + offset] + 1
        else:
            seen = 0
            for c in range(size):
                if distances[c] == boundary:
                    if seen == offset:
                        out[k] = indices[lo + c] + 1
                        break
                    seen += 1


# --------------------------------------------------------------------------------------------- #
# Batches (independent chains over threads)
# --------------------------------------------------------------------------------------------- #


@PARALLEL_JIT
def block_batch(resolved, keys, offsets, indices, block_steps, out, restarts):
    """Run :func:`block_chain` for every row."""
    for r in prange(out.shape[0]):
        block_chain(resolved[r], keys[r], offsets, indices, block_steps, out[r], restarts[r])


@PARALLEL_JIT
def stationary_batch(resolved, keys, offsets, indices, valid, probability, circular, out, restarts):
    """Run :func:`stationary_chain` for every row."""
    for r in prange(out.shape[0]):
        stationary_chain(resolved[r], keys[r], offsets, indices, valid, probability, circular, out[r], restarts[r])


@PARALLEL_JIT
def knn_batch(resolved, keys, offsets, indices, features, coefficients, neighbours, tables, table_offsets,
              kernel, share_ties, out, restarts, largest_pool, largest_k):
    """Run :func:`knn_chain` for every row, each with its own scratch."""
    for r in prange(out.shape[0]):
        distances = np.empty(largest_pool, dtype=np.float64)
        best_d = np.empty(largest_k, dtype=np.float64)
        best_j = np.empty(largest_k, dtype=np.int64)
        knn_chain(resolved[r], keys[r], offsets, indices, features, coefficients, neighbours, tables,
                  table_offsets, kernel, share_ties, out[r], restarts[r], distances, best_d, best_j)
