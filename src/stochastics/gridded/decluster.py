"""Decluster window peaks greedily and apply the candidate pool threshold.

Neighbouring hourly windows of one storm overlap and share most of their precipitation, so a
series of window values holds many near-duplicates of each event. ``decluster_peaks`` keeps
peaks greedily: it visits windows by value, largest first and earlier start first among
equal values, and keeps a window unless an already kept window starts fewer than
``min_separation_h`` hours from it. ``pool_indices`` selects the windows that enter the
declustering pool.

The module implements the pool and declustering rule of Section 8.3,
``"transposed_max_<slug>.csv"``, of the forcing contracts.
"""

from __future__ import annotations

import operator

import numpy as np

__all__ = ["decluster_peaks", "pool_indices"]


def decluster_peaks(times_h: np.ndarray, values: np.ndarray, min_separation_h: int = 72) -> np.ndarray:
    """Return the indices of greedily declustered peaks, strongest first.

    Windows are visited in order of value descending, then start time ascending. A visited
    window is kept unless a kept window starts within ``min_separation_h - 1`` hours of it;
    keeping a window at hour ``t`` suppresses every window starting in
    ``[t - (min_separation_h - 1), t + min_separation_h - 1]``.

    Parameters
    ----------
    times_h : numpy.ndarray
        One-dimensional integer window start times, in whole hours since any fixed epoch.
    values : numpy.ndarray
        One-dimensional real values aligned with ``times_h``.
    min_separation_h : int, default 72
        Smallest start-time separation, in hours, at which two peaks are both kept.

    Returns
    -------
    numpy.ndarray
        Integer indices into ``times_h`` of the kept peaks, in visiting order.

    Raises
    ------
    ValueError
        If the arrays are not one-dimensional and of equal length, ``times_h`` is not an
        integer array, ``values`` is not a real array, or ``min_separation_h`` is not
        positive.
    """
    times = np.asarray(times_h)
    series = np.asarray(values)
    if times.ndim != 1 or series.ndim != 1 or times.shape != series.shape:
        raise ValueError(f"times_h and values must be one-dimensional arrays of equal length; "
                         f"got shapes {times.shape} and {series.shape}.")
    if times.dtype.kind not in "iu":
        raise ValueError(f"times_h must be an integer array; got dtype {times.dtype}.")
    if series.dtype.kind not in "iuf":
        raise ValueError(f"values must be a real array; got dtype {series.dtype}.")
    separation = operator.index(min_separation_h)
    if separation < 1:
        raise ValueError(f"min_separation_h must be positive; got {separation}.")
    if times.size == 0:
        return np.empty(0, dtype=int)
    # Complementing the bits reverses integer order without negating the most negative signed value.
    order = np.lexsort((times, ~series if series.dtype.kind in "iu" else -series))
    origin = int(times.min())
    span = int(times.max()) - origin + 1
    suppressed = np.zeros(span, dtype=bool)
    kept: list[int] = []
    for index in order:
        hour = int(times[index]) - origin
        if not suppressed[hour]:
            kept.append(int(index))
            suppressed[max(0, hour - (separation - 1)) : min(span, hour + separation)] = True
    return np.asarray(kept, dtype=int)


def pool_indices(values_in: np.ndarray, threshold_in: float = 1.0) -> np.ndarray:
    """Return the indices of windows whose value reaches the pool threshold.

    Parameters
    ----------
    values_in : numpy.ndarray
        One-dimensional window values in inches.
    threshold_in : float, default 1.0
        Pool threshold in inches; a value equal to the threshold enters the pool.

    Returns
    -------
    numpy.ndarray
        Ascending integer indices of the values at or above the threshold.

    Raises
    ------
    ValueError
        If ``values_in`` is not one-dimensional.
    """
    values = np.asarray(values_in)
    if values.ndim != 1:
        raise ValueError(f"values_in must be one-dimensional; got shape {values.shape}.")
    return np.nonzero(values >= threshold_in)[0]
