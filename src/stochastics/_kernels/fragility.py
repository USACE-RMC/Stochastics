"""Compiled segment inverse of a De Morgan combination of tabulated response curves.

Between two neighbouring nodes of the combination every mode is linear, ``p_k(t) = a_k + d_k t`` for ``t`` in
[0, 1), so the combined probability ``F(t) = 1 - prod_k (1 - p_k(t))`` is concave and increasing. Newton's
iteration from ``t = 0`` rises to the root without passing it. ``F`` comes from ``F <- F + p_k S`` and the
survival ``S`` from the running product ``S <- S (1 - p_k)``, in the modes' order from ``F = 0`` and ``S = 1``, so
neither a small probability nor a small survival loses its digits. Each deviate is one sequential loop; nothing is
reordered.

This kernel is its own algorithm, not a compiled copy of a Python loop: the root is found here, per deviate, because
a capacity is drawn for every structure and year and a root finder called through the .NET boundary once per deviate
costs far more than the solve.
"""

from __future__ import annotations

from stochastics._kernels import JIT


@JIT
def _gap_and_slope(t, j, start, end, target, complement, upper):
    """Return how far the combination at ``t`` in segment ``j`` is below a deviate, and its slope there."""
    value = 0.0
    survival = 1.0
    slope = 0.0
    for k in range(start.shape[0]):
        rise = end[k, j] - start[k, j]
        mode = start[k, j] + rise * t
        slope = slope * (1.0 - mode) + rise * survival
        value = value + mode * survival
        survival = survival * (1.0 - mode)
    if upper:
        return survival - complement, slope
    return target - value, slope


@JIT
def de_morgan_segment_inverse(target, complement, upper, segment, start, end, loads, settled, steps, out):
    """Write the load at which a De Morgan combination reaches each deviate inside its segment.

    ``start[k, j]`` is mode ``k``'s probability at node ``j`` and ``end[k, j]`` its left limit at node ``j + 1``;
    deviate ``i`` lies in segment ``segment[i]``, between ``loads[j]`` and ``loads[j + 1]``. Where ``upper[i]``
    the deviate is read on the survival side, against ``complement[i]``, and otherwise against ``target[i]``.
    Newton runs for at most ``steps`` steps and stops once a step moves ``t`` by no more than ``settled`` of
    itself; bisection then finishes a deviate that still moves (a survival near a repeated root). A deviate above
    the segment's left limit at its end is the jump of a mode that starts there, and reads as the end.
    """
    for i in range(target.size):
        j = segment[i]
        t = 0.0
        moving = True
        count = 0
        while moving and count < steps:
            gap, slope = _gap_and_slope(t, j, start, end, target[i], complement[i], upper[i])
            after = t
            if gap > 0.0:
                # A flat segment below the deviate is a jump at its end.
                after = min(t + gap / slope, 1.0) if slope > 0.0 else 1.0
            moving = after - t > settled * after
            t = after
            count += 1
        if moving:
            low = t
            high = 1.0
            while True:
                middle = low * 0.5 + high * 0.5
                if not (low < middle < high):
                    break
                if _gap_and_slope(middle, j, start, end, target[i], complement[i], upper[i])[0] > 0.0:
                    low = middle
                else:
                    high = middle
            t = high
        if t >= 1.0:
            out[i] = loads[j + 1]
        else:
            out[i] = min(loads[j] + t * (loads[j + 1] - loads[j]), loads[j + 1])
