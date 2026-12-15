"""Answer a bounded hourly maximum query with opt-in certified endpoint refinement.

This does not select or decluster a catalog. It uses direct nonnegative sums for
its certificate; an empirical FFT comparison tolerance is not an error bound.
For endpoints a,b with b-a <= duration, each intermediate window is contained
in their union, so its exact maximum is <= M[a]+M[b]. IEEE binary64 roundoff
and gradual underflow are bounded before comparing against the incumbent.
"""
from __future__ import annotations

import operator
import numpy as np

__all__ = ['transposed_maximum']


def transposed_maximum(hourly, kernel, duration_h, *, stride_h=24,
                       valid_placements=None, refine=True):
    """Find the largest duration depth with conservative endpoint pruning.

    Parameters
    ----------
    hourly : array_like
        Nonnegative hourly depths, shape (hours, rows, columns). NaN makes every
        window touching that hour invalid, conservatively over the whole grid.
    kernel : array_like
        Nonnegative finite area weights with positive finite sum.
    duration_h : int
        Window length, at least stride_h; all starts have complete duration.
    stride_h : int, default 24
        Endpoint spacing. The final partial interval is included explicitly.
    valid_placements : array_like of bool, optional
        Fixed support of shape (rows-kernel_rows+1, columns-kernel_columns+1).
    refine : bool, default True
        False scores every complete window with identical direct arithmetic.

    Returns
    -------
    dict
        Depth, earliest start and first row-major placement, scored/pruned/invalid
        start counts, and certificate version. The result is bit-identical to the
        complete direct query. Hourly and kernel arrays must fit in memory; no
        all-window surface cache is retained.

    Raises
    ------
    ValueError
        For invalid shapes, negative/infinite rainfall, invalid weights/support,
        unsupported durations, no complete windows or nonrepresentable sums.
    """
    rain = np.asarray(hourly, dtype=np.float64)
    weights = np.asarray(kernel, dtype=np.float64)
    duration, stride = operator.index(duration_h), operator.index(stride_h)
    if stride < 1 or duration < stride:
        raise ValueError('duration must be at least the positive endpoint stride.')
    if rain.ndim != 3 or weights.ndim != 2 or not weights.size:
        raise ValueError('Expected hourly (time,row,column) and a two-dimensional kernel.')
    if np.isinf(rain).any() or np.any(rain < 0):
        raise ValueError('Rainfall must be nonnegative; only NaN denotes missing support.')
    total = float(weights.sum())
    if not np.isfinite(weights).all() or np.any(weights < 0) or not np.isfinite(total) or total <= 0:
        raise ValueError('Kernel requires finite nonnegative weights with positive finite sum.')
    h, w = weights.shape
    out = (rain.shape[1] - h + 1, rain.shape[2] - w + 1)
    count = len(rain) - duration + 1
    if min(out) < 1 or count < 1:
        raise ValueError('Kernel and complete duration must fit the input.')
    valid = np.ones(out, dtype=bool) if valid_placements is None else np.asarray(valid_placements)
    if valid.dtype != np.bool_ or valid.shape != out or not valid.any():
        raise ValueError('valid_placements must be a nonempty boolean fixed support.')
    missing = (~np.isfinite(rain).all(axis=(1, 2))).astype(np.int64)
    cumulative = np.concatenate(([0], np.cumsum(missing)))
    complete = cumulative[duration:] == cumulative[:-duration]
    if not complete.any():
        raise ValueError('No complete duration windows.')
    cells = [(int(r), int(c), float(weights[r, c])) for r, c in np.argwhere(weights > 0)]
    # Each path has <= D additions, K products and K additions. Use epsilon
    # (twice unit roundoff), plus 16 operations, to also enclose bound arithmetic.
    operations = duration + 2 * len(cells) + 16
    neps = operations * np.finfo(float).eps
    if neps >= .01:
        raise ValueError('Input exceeds the supported roundoff certificate.')
    gamma = np.nextafter(neps / (1 - neps), np.inf)
    # Absolute gradual-underflow allowance, also propagated through weights and
    # normalization (weights may be very small or very large).
    tiny = np.nextafter(0., 1.)
    absolute = np.nextafter(operations * tiny * (1 + total) / total, np.inf)
    scores = {}
    best = (-np.inf, 0, (0, 0))

    def score(start):
        nonlocal best
        if start in scores or not complete[start]:
            return
        field = np.zeros(rain.shape[1:])
        for frame in rain[start:start + duration]:
            field += frame
        surface = np.zeros(out)
        for r, c, weight in cells:
            surface += field[r:r + out[0], c:c + out[1]] * weight
        surface /= total
        if not np.isfinite(surface).all():
            raise ValueError('Depth sums are not representable.')
        flat = int(np.argmax(np.where(valid, surface, -np.inf)))
        place = tuple(int(i) for i in np.unravel_index(flat, out))
        depth = float(surface[place])
        scores[start] = depth
        if depth > best[0] or (depth == best[0] and start < best[1]):
            best = depth, start, place

    endpoints = sorted(set(range(0, count, stride)) | {count - 1})
    if not refine:
        for start in range(count):
            score(start)
    else:
        for start in endpoints:
            score(start)
        for a, b in zip(endpoints[:-1], endpoints[1:]):
            # Missing endpoints never provide a pruning certificate.
            bound = np.inf
            if a in scores and b in scores:
                endpoint_sum = np.nextafter(scores[a] + scores[b] + 2 * absolute, np.inf)
                bound = np.nextafter(endpoint_sum * (1 + gamma) / (1 - gamma) + absolute, np.inf)
            if bound >= best[0]:
                for start in range(a + 1, b):
                    score(start)
    return {'depth': best[0], 'start': best[1], 'placement': best[2],
            'scored_starts': len(scores), 'pruned_starts': int(complete.sum()) - len(scores),
            'invalid_starts': int((~complete).sum()), 'certificate': 'positive-direct-endpoints-v1'}
