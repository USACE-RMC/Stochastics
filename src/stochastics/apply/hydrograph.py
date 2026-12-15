"""Deterministic application of volume-frequency decisions to prepared hydrographs.

``write_scaled_hydrograph`` scales a prepared hydrograph pattern: one IEEE
multiplication per scaled ordinate, over the whole pattern (``entire_pattern``) or over the peak
critical-duration window only (``peak_duration_window``, the other ordinates copied unchanged), and nothing
written beyond the window. ``write_volume_event`` materializes one routed event of a volume-frequency recipe into
a caller buffer after checking the recipe against the prepared hydrographs. No sampler or random stream is called
here; the recipe's pattern ordinal and scale factor are the inputs.
"""

from __future__ import annotations

import math
import operator

import numpy as np

from stochastics.hydrograph_preparation import PreparedHydrographPatterns
from stochastics.recipe.model import Recipe
from stochastics.transposition.scaling import PATTERN_SCALING_MODES

__all__ = ["write_scaled_hydrograph", "write_volume_event"]


def write_scaled_hydrograph(ordinates: np.ndarray, factor: float, destination: np.ndarray, *,
                            scaling_mode: str = "entire_pattern", peak_start_step: int = 0,
                            critical_window_steps: int = 0) -> None:
    """Write a prepared hydrograph scaled by a factor into a caller buffer (``HydrographPatternSet.WriteScaled``).

    Parameters
    ----------
    ordinates : numpy.ndarray
        The prepared flows of one pattern (the window's steps).
    factor : float
        The finite nonnegative scale factor.
    destination : numpy.ndarray
        A writable float64 buffer at least as long as the ordinates; steps beyond them are left untouched.
    scaling_mode : str, default "entire_pattern"
        ``entire_pattern`` or ``peak_duration_window``.
    peak_start_step : int, default 0
        The peak window's first step (``peak_duration_window`` only).
    critical_window_steps : int, default 0
        The peak window's step count (``peak_duration_window`` only).

    Raises
    ------
    TypeError
        If the destination is not a writable float64 array.
    ValueError
        If the factor is negative or nonfinite, the mode is unknown, the destination is shorter than the
        ordinates, or the window does not lie inside them.

    Examples
    --------
    >>> out = np.zeros(4)
    >>> write_scaled_hydrograph(np.array([1.0, 4.0, 2.0, 1.0]), 2.0, out, scaling_mode="peak_duration_window",
    ...                         peak_start_step=1, critical_window_steps=2)
    >>> out.tolist()
    [1.0, 8.0, 4.0, 1.0]
    """
    scale = float(factor)
    if not math.isfinite(scale) or scale < 0.0:
        raise ValueError("The scale factor must be a finite, non-negative number.")
    if scaling_mode not in PATTERN_SCALING_MODES:
        raise ValueError(f"scaling_mode must be one of {PATTERN_SCALING_MODES}; got {scaling_mode!r}.")
    source = np.asarray(ordinates, dtype=np.float64)
    if not isinstance(destination, np.ndarray) or destination.dtype != np.float64 or destination.ndim != 1 \
            or not destination.flags.writeable:
        raise TypeError("destination must be a writable one-dimensional float64 array.")
    steps = source.shape[0]
    if destination.shape[0] < steps:
        raise ValueError("The destination buffer is shorter than the prepared event window.")
    if scaling_mode == "entire_pattern":
        np.multiply(source, scale, out=destination[:steps])
        return
    start, count = operator.index(peak_start_step), operator.index(critical_window_steps)
    if start < 0 or count < 1 or start + count > steps:
        raise ValueError("The peak window must lie inside the prepared ordinates.")
    destination[:steps] = source
    np.multiply(source[start:start + count], scale, out=destination[start:start + count])


def write_volume_event(recipe: Recipe, event_index: int, patterns: PreparedHydrographPatterns,
                       destination: np.ndarray) -> None:
    """Materialize one routed volume-frequency recipe event into a caller buffer: the primary source's inflows.

    Parameters
    ----------
    recipe : Recipe
        A materialized ``volume-frequency`` recipe.
    event_index : int
        The global event ordinal; skipped events are refused, never written as zero flow.
    patterns : PreparedHydrographPatterns
        The prepared hydrographs the recipe was decided against (grid, unit table and summary must match the
        recipe's recorded fingerprints).
    destination : numpy.ndarray
        A writable float64 array of the grid's window steps.

    Raises
    ------
    TypeError
        If an argument has the wrong type.
    ValueError
        For an unknown or skipped event, a mismatched grid, unit table or pattern table, or a bad destination.
    """
    if not isinstance(recipe, Recipe) or not isinstance(patterns, PreparedHydrographPatterns):
        raise TypeError("recipe and patterns must be Recipe and PreparedHydrographPatterns.")
    if recipe.manifest.design != "volume-frequency" or not recipe.materialized:
        raise ValueError("recipe must be a materialized volume-frequency recipe.")
    if recipe.manifest.grid != patterns.grid:
        raise ValueError("The recipe's grid differs from the prepared hydrographs'.")
    if (recipe.units.content_sha256 != patterns.units.content_sha256 or
            recipe.manifest.inputs.get("unit_table_fingerprint") != patterns.units.content_sha256):
        raise ValueError("The recipe's unit table differs from the prepared hydrographs'.")
    if (recipe.patterns.content_sha256 != patterns.summary.content_sha256 or
            recipe.manifest.inputs.get("pattern_table_sha256") != patterns.summary.content_sha256):
        raise ValueError("The recipe's pattern table differs from the prepared hydrographs'.")
    if isinstance(event_index, (bool, np.bool_)):
        raise TypeError("event_index must be an integer.")
    index = operator.index(event_index)
    counts = recipe.manifest.counts
    if not 0 <= index < counts.realizations * counts.events_per_realization:
        raise ValueError("event_index is outside this recipe.")
    chunk = next(c for c in recipe.chunks if c["event_index"][0] <= index <= c["event_index"][-1])
    row = int(np.searchsorted(chunk["event_index"], index))
    if chunk["event_index"][row] != index or chunk["status"][row] != 0:
        raise ValueError("event_index must identify a routed event.")
    mode = recipe.manifest.configuration.get("scaling_mode")
    if mode not in PATTERN_SCALING_MODES:
        raise ValueError("The recipe's scaling_mode is unsupported.")
    if not isinstance(destination, np.ndarray) or destination.shape != (patterns.grid.window_steps,):
        raise TypeError(f"destination must be a writable float64 array of shape ({patterns.grid.window_steps},).")
    pattern = int(chunk["pattern_id"][row])
    write_scaled_hydrograph(patterns.values[pattern], float(chunk["scale_factor"][row]), destination,
                            scaling_mode=mode, peak_start_step=int(patterns.summary["peak_start_step"][pattern]),
                            critical_window_steps=round(patterns.grid.critical_duration_hours
                                                        / patterns.grid.time_step_hours))
