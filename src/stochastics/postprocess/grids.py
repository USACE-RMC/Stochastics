"""The level and exceedance-probability grids of the simulations and the assembler.

Every grid is part of the estimator (the curve is read at its nodes), so each builder's arithmetic is fixed and
``grid_sha256`` fingerprints the result for the results metadata:

=========================  ===================================================================================
Builder                    Grid
=========================  ===================================================================================
``level_grid_driver``      a simulation's level grid: ``Stratify.XValues`` bin midpoints over the observed
                           range or the user bounds (nominal ``[0, 1]`` without either, a pad around a
                           degenerate range, a ``max * 1e-6`` floor for an auto-ranged log grid)
``level_grid_scoped``      the full-uncertainty scoping pass: the observed range widened by a quarter of its
                           width (by ``(max/min)^(1/4)`` on a log grid), then ``level_grid_driver``
``level_grid_assembler``   the assembler's level grid: ``Stratify.XValues`` lower bounds and the last upper bound
``aep_grid_driver``        a simulation's AEP grid: uniform in ``Normal(0, 1)`` variates of the
                           non-exceedance probability, ``1 - Phi(z)``, descending, ends pinned
``aep_grid_assembler``     the assembler's AEP grid: uniform in ``StandardZ`` of the exceedance probability,
                           ``StandardCDF(z)``, descending, ends pinned
``annual_grid_sst``        the storm-transposition annual AEP grid: log-spaced, ascending, ends pinned
``per_storm_grid``         the per-storm exceedance of each annual AEP under the Poisson link, capped just
                           below 1
=========================  ===================================================================================
"""

from __future__ import annotations

import hashlib
import math
from typing import Any

import numpy as np
from pynumerics.distributions import Normal

from pynumerics.mathematics import log1p
from pynumerics.sampling import stratify_x_values
from stochastics.postprocess.survival import create_aep_grid, create_level_grid
from stochastics.transposition.rate import per_storm_exceedance_probability

__all__ = [
    "aep_grid_assembler",
    "aep_grid_driver",
    "annual_grid_sst",
    "grid_sha256",
    "level_grid_assembler",
    "level_grid_driver",
    "level_grid_scoped",
    "per_storm_grid",
]

_OPEN_UPPER_BOUND = math.nextafter(1.0, 0.0)
"""``Math.BitDecrement(1.0)``: the largest per-storm probability the assembler's open interval admits."""


def _count(nodes: int, minimum: int = 2) -> int:
    """Return a node count as an int, or raise naming it."""
    if not isinstance(nodes, (int, np.integer)) or isinstance(nodes, bool) or int(nodes) < minimum:
        raise ValueError(f"nodes must be an integer of at least {minimum}; got {nodes!r}.")
    return int(nodes)


def level_grid_driver(observed_minimum: float, observed_maximum: float, nodes: int = 100, *,
                      is_logarithmic: bool = False, minimum: float = math.nan,
                      maximum: float = math.nan) -> np.ndarray:
    """Build a simulation's level grid: ``Stratify.XValues`` bin midpoints over the observed or user range.

    Parameters
    ----------
    observed_minimum, observed_maximum : float
        The smallest and largest finite outcomes (NaN when none exist).
    nodes : int, default 100
        The number of bins, hence of nodes.
    is_logarithmic : bool, default False
        Equal widths in log10 space.
    minimum, maximum : float, optional
        The user bounds (``LevelGridMinimum``/``LevelGridMaximum``); NaN uses the observed value.

    Returns
    -------
    numpy.ndarray
        The strictly increasing grid.

    Raises
    ------
    ValueError
        If ``nodes`` is not an integer of at least 2.

    Examples
    --------
    >>> level_grid_driver(0.0, 10.0, 5).tolist()
    [1.0, 3.0, 5.0, 7.0, 9.0]
    """
    count = _count(nodes)
    low = float(observed_minimum) if math.isnan(minimum) else float(minimum)
    high = float(observed_maximum) if math.isnan(maximum) else float(maximum)
    if math.isnan(low) or math.isnan(high):
        # No finite outcomes and no bounds: a nominal grid keeps the (all-missing) result well formed.
        low, high = 0.0, 1.0
    if not high > low:
        pad = max(1.0, abs(low) * 0.01)
        low -= pad
        high += pad
    if is_logarithmic and low <= 0.0:
        low = high * 1e-6
    bins = stratify_x_values(low, high, count, bool(is_logarithmic)).bins
    return np.array([b.midpoint for b in bins], dtype=np.float64)


def level_grid_scoped(observed_minimum: float, observed_maximum: float, nodes: int = 100, *,
                      is_logarithmic: bool = False, minimum: float = math.nan,
                      maximum: float = math.nan) -> np.ndarray:
    """Build a full-uncertainty simulation's level grid from its scoping pass's observed range.

    When both user bounds are set they are used as given; otherwise the observed range is widened by a quarter
    of its width on each side (by the factor ``(max/min)^(1/4)`` on a log grid with a positive minimum) and
    passed to ``level_grid_driver``.

    Parameters
    ----------
    observed_minimum, observed_maximum : float
        The scoping pass's smallest and largest finite outcomes (NaN when none exist).
    nodes : int, default 100
        The number of nodes.
    is_logarithmic : bool, default False
        Equal widths in log10 space.
    minimum, maximum : float, optional
        The user bounds.

    Returns
    -------
    numpy.ndarray
        The strictly increasing grid.
    """
    if not math.isnan(minimum) and not math.isnan(maximum):
        return level_grid_driver(math.nan, math.nan, nodes, is_logarithmic=is_logarithmic, minimum=minimum,
                                 maximum=maximum)
    low, high = float(observed_minimum), float(observed_maximum)
    if not math.isnan(low) and high > low:
        if is_logarithmic and low > 0.0:
            factor = math.pow(high / low, 0.25)
            low /= factor
            high *= factor
        else:
            pad = 0.25 * (high - low)
            low -= pad
            high += pad
    return level_grid_driver(low, high, nodes, is_logarithmic=is_logarithmic, minimum=minimum, maximum=maximum)


def level_grid_assembler(minimum: float, maximum: float, nodes: int, is_logarithmic: bool = False) -> np.ndarray:
    """Build the assembler's level grid: ``Stratify.XValues`` lower bounds plus the last upper bound.

    Parameters
    ----------
    minimum, maximum : float
        The range (finite, increasing; positive minimum for a log grid).
    nodes : int
        The number of nodes (at least 2).
    is_logarithmic : bool, default False
        Equal widths in log10 space.

    Returns
    -------
    numpy.ndarray
        The ascending grid from ``minimum`` to ``maximum``.
    """
    return create_level_grid(minimum, maximum, nodes, is_logarithmic)


def aep_grid_driver(max_aep: float = 0.99, min_aep: float = 1e-8, nodes: int = 100) -> np.ndarray:
    """Build a simulation's AEP grid: uniform in the standard-normal variate of the non-exceedance probability.

    Parameters
    ----------
    max_aep : float, default 0.99
        The most frequent exceedance probability (the magnitude stratification's ``MaxAep``).
    min_aep : float, default 1e-8
        The rarest (``MinAep``).
    nodes : int, default 100
        The number of nodes.

    Returns
    -------
    numpy.ndarray
        The grid, descending from ``max_aep`` to ``min_aep`` (both ends exact).

    Raises
    ------
    ValueError
        If the bounds are not probabilities in (0, 1) with ``min_aep < max_aep``, or ``nodes`` is below 2.
    """
    count = _count(nodes)
    high, low = float(max_aep), float(min_aep)
    if not (0.0 < low < high < 1.0):
        raise ValueError(f"The AEP bounds must satisfy 0 < min_aep < max_aep < 1; got {min_aep!r}, {max_aep!r}.")
    normal = Normal(0.0, 1.0)
    z_min = float(normal.inverse_cdf(1.0 - high))
    # Below about 1e-16 the complement 1 - AEP rounds to 1. Such a grid reads its rare half, the nodes above the
    # median, by the Normal's symmetry, so they stay distinct and descending; any other grid is 1 - CDF(z) throughout.
    rare = low < 1e-16
    z_max = -float(normal.inverse_cdf(low)) if rare else float(normal.inverse_cdf(1.0 - low))
    z = np.array([z_min + (z_max - z_min) * i / (count - 1) for i in range(count)], dtype=np.float64)
    grid = 1.0 - np.asarray(normal.cdf(z), dtype=np.float64)
    if rare:
        upper = z > 0.0
        grid[upper] = np.asarray(normal.cdf(-z[upper]), dtype=np.float64)
    grid[0] = high
    grid[count - 1] = low
    return grid


def aep_grid_assembler(min_aep: float, max_aep: float, nodes: int) -> np.ndarray:
    """Build the assembler's AEP grid: uniform in ``StandardZ`` of the exceedance probability.

    Parameters
    ----------
    min_aep : float
        The rarest exceedance probability.
    max_aep : float
        The most frequent.
    nodes : int
        The number of nodes (at least 2).

    Returns
    -------
    numpy.ndarray
        The grid, descending from ``max_aep`` to ``min_aep`` (both ends exact).
    """
    return create_aep_grid(min_aep, max_aep, nodes)


def annual_grid_sst(min_annual_aep: float = 1e-4, max_annual_aep: float = 0.5, nodes: int = 100) -> np.ndarray:
    """Build the storm-transposition annual AEP grid: log-spaced and ascending.

    Parameters
    ----------
    min_annual_aep : float, default 1e-4
        The rarest annual AEP (``MinAnnualAep``).
    max_annual_aep : float, default 0.5
        The most frequent (``MaxAnnualAep``).
    nodes : int, default 100
        The number of nodes (``AepGridSize``).

    Returns
    -------
    numpy.ndarray
        The grid, ascending from ``min_annual_aep`` to ``max_annual_aep`` (both ends exact).

    Raises
    ------
    ValueError
        If the bounds are not probabilities in (0, 1) with the minimum below the maximum, or ``nodes`` is
        below 2.
    """
    count = _count(nodes)
    low, high = float(min_annual_aep), float(max_annual_aep)
    if not (0.0 < low < high < 1.0):
        raise ValueError(f"The annual AEP bounds must satisfy 0 < minimum < maximum < 1; got {low!r}, {high!r}.")
    log_min = math.log(low)
    step = (math.log(high) - log_min) / (count - 1)
    grid = np.array([math.exp(log_min + step * i) for i in range(count)], dtype=np.float64)
    grid[0] = low
    grid[count - 1] = high
    return grid


def per_storm_grid(annual_grid: Any, basin_rate: float) -> np.ndarray:
    """Convert annual AEPs to per-storm exceedance probabilities under the Poisson link.

    ``s = -log1p(-AEP) / lambda``, capped at the largest double below 1 where the annual AEP demands a per-storm
    probability at or above 1.

    Parameters
    ----------
    annual_grid : array_like
        Annual AEPs in [0, 1).
    basin_rate : float
        The annualizing rate (positive, finite).

    Returns
    -------
    numpy.ndarray
        The per-storm probabilities, index-aligned with the input.
    """
    grid = np.asarray(annual_grid, dtype=np.float64)
    if grid.ndim != 1 or grid.size == 0 or not _positive_finite(basin_rate) or not bool(
            np.all(np.isfinite(grid) & (grid >= 0.0) & (grid < 1.0))):
        # The scalar inverse validates the rate and each AEP and raises for the first invalid one.
        return np.array([min(per_storm_exceedance_probability(basin_rate, float(a)), _OPEN_UPPER_BOUND)
                         for a in grid], dtype=np.float64)
    # One ``Tools.Log1p`` list call (bitwise the scalar calls), then the same division and cap element by element.
    per_storm = -np.asarray(log1p(-grid), dtype=np.float64) / float(basin_rate)
    return np.minimum(per_storm, _OPEN_UPPER_BOUND)


def _positive_finite(value: Any) -> bool:
    """Return whether a rate converts to a positive finite float (anything else takes the validating path)."""
    try:
        rate = float(value)
    except (TypeError, ValueError):
        return False
    return math.isfinite(rate) and rate > 0.0


def grid_sha256(grid: Any) -> str:
    """Fingerprint a grid: the SHA-256 of its little-endian float64 bytes.

    Parameters
    ----------
    grid : array_like
        The grid.

    Returns
    -------
    str
        The 64-character lower-case hexadecimal digest.

    Examples
    --------
    >>> len(grid_sha256([0.5, 0.1]))
    64
    """
    return hashlib.sha256(np.ascontiguousarray(grid, dtype="<f8").tobytes()).hexdigest()
