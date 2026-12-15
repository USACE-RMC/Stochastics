"""Compiled sampling and accumulation loops: the scalar table search, compensated sums, binning.

Every loop is the scalar loop of the module it serves, applied element by element in the same
order: ``first_above`` and ``select_many`` are the binary search of ``events._select``; the sums are sequential from the same
accumulator, and the compensated sums are the Kahan sequence of ``SstEventSampler.Sum`` and
``Cumulative``.
"""

from __future__ import annotations

import math

import numpy as np

from stochastics._kernels import JIT


@JIT
def first_above(table, start, count, u):
    """Return the first ``k`` in ``[0, count)`` with ``table[start + k] > u``, else ``count - 1`` (``Select``)."""
    lo = 0
    hi = count - 1
    while lo < hi:
        mid = lo + (hi - lo) // 2
        if table[start + mid] > u:
            hi = mid
        else:
            lo = mid + 1
    return lo


@JIT
def dotnet_max(a, b):
    """``Math.Max`` for doubles, compiled: the NaN argument when either is NaN (``a`` when both are), and +0.0 is the
    larger zero (``stochastics._dotnet.netmath._net_max`` is the same rule for scalar Python code)."""
    if math.isnan(a):
        return a
    if math.isnan(b):
        return b
    if a != b:
        return a if a > b else b
    return a if math.copysign(1.0, b) < 0.0 else b


@JIT
def year_maxima(counts, depths, out):
    """Fold each year's hit depths with ``dotnet_max`` from ``0.0``, years and hits in order."""
    slot = 0
    for t in range(counts.size):
        year_max = 0.0
        for _ in range(counts[t]):
            year_max = dotnet_max(year_max, depths[slot])
            slot += 1
        out[t] = year_max


@JIT
def repeated_sum(start, value, count):
    """Return ``start`` with ``value`` added ``count`` times, one addition at a time."""
    total = start
    for _ in range(count):
        total += value
    return total


@JIT
def kahan_step(total, correction, value):
    """One Kahan (``AddCompensated``) step, compiled: the next ``(sum, correction)``
    (``stochastics.uncertainty.exact_curve.add_compensated`` is the same step for Python code)."""
    adjusted = value - correction
    following = total + adjusted
    return following, (following - total) - adjusted


@JIT
def kahan_sum(values):
    """The Kahan-compensated sequential sum from zero (``SstEventSampler.Sum``)."""
    total = 0.0
    correction = 0.0
    for i in range(values.size):
        total, correction = kahan_step(total, correction, values[i])
    return total


@JIT
def kahan_sum_where(values, mask):
    """The Kahan sum of the masked values, in index order."""
    total = 0.0
    correction = 0.0
    for i in range(values.size):
        if not mask[i]:
            continue
        total, correction = kahan_step(total, correction, values[i])
    return total


@JIT
def kahan_sum_indexed(values, indices, start, stop):
    """The Kahan sum of ``values[indices[k]]`` for ``k`` in ``[start, stop)``, in that order."""
    total = 0.0
    correction = 0.0
    for k in range(start, stop):
        total, correction = kahan_step(total, correction, values[indices[k]])
    return total


@JIT
def compensated_cumulative(weights, out):
    """Fill the normalized compensated cumulative table of ``Cumulative``; return False on lost support.

    The total is the Kahan sum; entries from the last positive weight on are exactly 1. A
    positive weight whose entry does not rise above the previous one (or above zero at the first
    index) means the support is below double precision, which the caller reports.
    """
    total = kahan_sum(weights)
    last = -1
    for i in range(weights.size):
        if weights[i] > 0.0:
            last = i
    running = 0.0
    correction = 0.0
    previous = 0.0
    for i in range(weights.size):
        w = weights[i]
        running, correction = kahan_step(running, correction, w)
        value = 1.0 if i >= last else running / total
        if w > 0.0 and value <= (0.0 if i == 0 else previous):
            return False
        out[i] = value
        previous = value
    return True


@JIT
def assign_bands(order, depths, weights, ends, eligible, band_of):
    """Walk the eligible pairs in depth order, assigning whole tie groups to bands by the running mass.

    A tie group opens in the band whose requested end the Kahan running mass over ``eligible``
    has not reached; every member of the group joins that band before the running mass adds
    their weights (``SstEventSampler``'s band construction).
    """
    cumulative = 0.0
    correction = 0.0
    band = 0
    first = 0
    count = order.size
    band_count = ends.size
    while first < count:
        while band < band_count - 1 and cumulative / eligible >= ends[band]:
            band += 1
        end = first + 1
        while end < count and depths[order[end]] == depths[order[first]]:
            end += 1
        for i in range(first, end):
            pair = order[i]
            band_of[i] = band
            cumulative, correction = kahan_step(cumulative, correction, weights[pair])
        first = end


@JIT
def select_many(cumulative, uniforms, out):
    """``events._select`` of every uniform: the first entry strictly above it, else the last index."""
    for k in range(uniforms.size):
        out[k] = first_above(cumulative, 0, cumulative.size, uniforms[k])


@JIT
def bin_totals(values, weights, bins, bin_count):
    """Per-bin total and valid masses and valid and missing counts, accumulated in event order."""
    total_mass = np.zeros(bin_count, dtype=np.float64)
    valid_mass = np.zeros(bin_count, dtype=np.float64)
    valid_count = np.zeros(bin_count, dtype=np.int64)
    missing_count = np.zeros(bin_count, dtype=np.int64)
    for e in range(values.size):
        j = bins[e]
        total_mass[j] += weights[e]
        if math.isnan(values[e]):
            missing_count[j] += 1
        else:
            valid_mass[j] += weights[e]
            valid_count[j] += 1
    return total_mass, valid_mass, valid_count, missing_count


@JIT
def missing_mass(start, values, weights):
    """Return ``start`` plus the weights of the missing (NaN) outcomes, added in event order."""
    total = start
    for e in range(values.size):
        if math.isnan(values[e]):
            total += weights[e]
    return total


@JIT
def scatter_bins(values, weights, bins, bin_scale, bin_offsets, out_values, out_weights):
    """Place every valid outcome in its bin's span in event order, its weight scaled by the bin's factor."""
    cursor = bin_offsets[:-1].copy()
    for e in range(values.size):
        if math.isnan(values[e]):
            continue
        j = bins[e]
        slot = cursor[j]
        cursor[j] += 1
        out_values[slot] = values[e]
        out_weights[slot] = weights[e] * bin_scale[j]


@JIT
def bin_suffix_sums(weights, bin_offsets, out):
    """Within each bin span, the suffix sums from the last entry down, accumulated from ``0.0``."""
    for j in range(bin_offsets.size - 1):
        accumulated = 0.0
        for i in range(bin_offsets[j + 1] - 1, bin_offsets[j] - 1, -1):
            accumulated += weights[i]
            out[i] = accumulated


@JIT
def suffix_sums(weights, out):
    """``out[i] = out[i + 1] + weights[i]`` from the end, ``out[n] = 0``."""
    out[weights.size] = 0.0
    for i in range(weights.size - 1, -1, -1):
        out[i] = out[i + 1] + weights[i]


@JIT
def tie_positions(sorted_values, sorted_weights, cap, positions, levels):
    """Walk the ascending outcomes from the top, merging ties; return the node count and the last tie size.

    Each node's position is ``min(cumulative, cap)`` with the cumulative weight added one tie
    group at a time, the group's weights summed in descending index order.
    """
    cumulative = 0.0
    index = sorted_values.size - 1
    nodes = 0
    floor_tie_count = 0
    while index >= 0:
        value = sorted_values[index]
        tie_weight = 0.0
        tie_count = 0
        while index >= 0 and sorted_values[index] == value:
            tie_weight += sorted_weights[index]
            tie_count += 1
            index -= 1
        cumulative += tie_weight
        positions[nodes] = cap if cap < cumulative else cumulative
        levels[nodes] = value
        nodes += 1
        floor_tie_count = tie_count
    return nodes, floor_tie_count


@JIT
def bounded_from_raw(raw, bounds, start, out):
    """Turn raw 32-bit outputs into successive ``next_int(bound)`` draws; return (raw used, next draw).

    Each draw rejects raw outputs at or above ``2**32 - 1 - ((2**32 - 1) % bound)`` and keeps
    ``raw % bound`` of the first accepted one, exactly as ``MersenneTwister.next_int`` does.
    """
    used = 0
    k = start
    while k < bounds.size and used < raw.size:
        bound = bounds[k]
        threshold = 4294967295 - (4294967295 % bound)
        value = np.int64(raw[used])
        used += 1
        if value < threshold:
            out[k] = value % bound
            k += 1
    return used, k


@JIT
def multiplicity_kahan_columns(table, columns, multiplicities, out):
    """``out[r, c] = sum_y m[r, y] * table[y, columns[c]]``, Kahan-compensated over years in order.

    The ``SumContributions`` sequence of the complete-year bootstrap, one replicate row at a time.
    """
    for r in range(multiplicities.shape[0]):
        for c in range(columns.size):
            column = columns[c]
            total = 0.0
            correction = 0.0
            for y in range(multiplicities.shape[1]):
                total, correction = kahan_step(total, correction, multiplicities[r, y] * table[y, column])
            out[r, c] = total


@JIT
def qualification_counts(storms, depths, threshold, inclusive, storm_years, storm_groups, groups, years):
    """Count the pairs above (or, inclusively, at) the threshold per (year, placement-denominator group)."""
    rows = np.zeros(years * groups, dtype=np.int64)
    for i in range(depths.size):
        value = depths[i]
        if value > threshold or (inclusive and value == threshold):
            storm = storms[i]
            rows[storm_years[storm] * groups + storm_groups[storm]] += 1
    return rows


@JIT
def sample_event_rows(proposal_cumulative, storm_cumulative, storm_probabilities, band_group_starts, group_offsets,
                      band_pair_starts, group_pairs, storm_indices, placement_indices, depths, peak_starts, nominal,
                      proposal, log_ratio, band_uniforms, storm_uniforms, placement_uniforms, plain, nan_value,
                      result):
    """Fill the ``SstEventSampler.sample_rows`` matrix row by row; return the first row of an empty band or -1.

    Each row draws its band and storm group by the ``_select`` binary search, its pair at
    ``min(n - 1, int(u * n))`` in the group, and writes the eighteen columns with the operations of
    the vectorized path (products left to right). The band and group tables of every band lie
    back to back: band ``s``'s groups start at ``band_group_starts[s]`` and its pairs at
    ``band_pair_starts[s]``. Columns 6 to 8 are written only for plain SST (``plain``).
    """
    for k in range(band_uniforms.size):
        band = first_above(proposal_cumulative, 0, proposal_cumulative.size, band_uniforms[k])
        first_group = band_group_starts[band]
        group_count = band_group_starts[band + 1] - first_group
        if group_count == 0:
            return k
        group = first_group + first_above(storm_cumulative, first_group, group_count, storm_uniforms[k])
        start = group_offsets[group + band]
        length = group_offsets[group + band + 1] - start
        position = np.int64(placement_uniforms[k] * length)
        if position > length - 1:
            position = length - 1
        pair = group_pairs[band_pair_starts[band] + start + position]
        storm_probability = storm_probabilities[group]
        placement_probability = 1.0 / np.float64(length)
        depth = depths[pair]
        result[k, 0] = pair
        result[k, 1] = storm_indices[pair]
        result[k, 2] = placement_indices[pair]
        result[k, 3] = band
        result[k, 4] = depth
        result[k, 5] = peak_starts[pair]
        if plain:
            result[k, 6] = depth
            result[k, 7] = 1.0
            result[k, 8] = nan_value
        result[k, 9] = nominal[band]
        result[k, 10] = proposal[band]
        result[k, 11] = storm_probability
        result[k, 12] = placement_probability
        result[k, 13] = 1.0
        result[k, 14] = nominal[band] / proposal[band]
        result[k, 15] = log_ratio[band]
        result[k, 16] = nominal[band] * storm_probability * placement_probability
        result[k, 17] = proposal[band] * storm_probability * placement_probability
    return -1
