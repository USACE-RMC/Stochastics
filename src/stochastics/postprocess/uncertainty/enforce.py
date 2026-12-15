"""Monotone enforcement of pointwise uncertainty limits, common to rare.

Pointwise limits read at independent AEP nodes can cross: a rarer node's limit may fall below a more common
node's. ``enforce_limits`` takes, from the most common AEP to the rarest, the running maximum of each limit and
then caps both at the physical ceiling (the support maximum), the enforcement of the circular jackknife's frozen
algebra (``stochastics.uncertainty.jackknife.RainfallJackknifeIntervals``, which also takes the running maximum
of the standard error first). Raw limits are always reported beside the enforced ones.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

__all__ = ["common_to_rare_order", "enforce_limits"]


def common_to_rare_order(aeps: Any) -> np.ndarray:
    """Return the indices that visit an AEP grid from the most common node to the rarest.

    Parameters
    ----------
    aeps : array_like
        The AEP grid (ascending or descending).

    Returns
    -------
    numpy.ndarray
        The stable order of descending AEP.

    Examples
    --------
    >>> common_to_rare_order([0.01, 0.1, 0.5]).tolist()
    [2, 1, 0]
    """
    grid = np.asarray(aeps, dtype=np.float64)
    return np.argsort(-grid, kind="stable")


def enforce_limits(aeps: Any, lower: Any, upper: Any, ceiling: float = math.inf) -> tuple[np.ndarray, np.ndarray]:
    """Enforce monotone limits: running maxima from common to rare, then the cap at the ceiling.

    Parameters
    ----------
    aeps : array_like
        The AEP grid.
    lower, upper : array_like
        The raw limits at each node; a non-finite entry is unavailable and leaves the running maximum unchanged
        (its enforced value is NaN).
    ceiling : float, optional
        The physical ceiling; default no cap.

    Returns
    -------
    lower_enforced : numpy.ndarray
        The enforced lower limits, index-aligned with the input.
    upper_enforced : numpy.ndarray
        The enforced upper limits.

    Examples
    --------
    >>> lo, hi = enforce_limits([0.5, 0.1, 0.01], [1.0, 0.8, 2.0], [2.0, 1.9, 3.0], ceiling=2.5)
    >>> lo.tolist(), hi.tolist()
    ([1.0, 1.0, 2.0], [2.0, 2.0, 2.5])
    """
    low = np.asarray(lower, dtype=np.float64)
    high = np.asarray(upper, dtype=np.float64)
    enforced_low = np.full(low.size, math.nan)
    enforced_high = np.full(high.size, math.nan)
    running_low, running_high = -math.inf, -math.inf
    for i in common_to_rare_order(aeps).tolist():
        if math.isfinite(low[i]) and math.isfinite(high[i]):
            running_low = max(running_low, float(low[i]))
            running_high = max(running_high, float(high[i]))
            enforced_low[i] = min(running_low, ceiling)
            enforced_high[i] = min(running_high, ceiling)
    return enforced_low, enforced_high
