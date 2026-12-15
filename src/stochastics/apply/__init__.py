"""Deterministic application of recipe decisions to holder-owned prepared forcing.

Scaling uses the existing hydrograph kernel. No sampler or random stream is
called here; a recipe's precomputed factor and pattern ordinal are the inputs.
"""

from __future__ import annotations

import operator

import numpy as np

from stochastics.patterns import PreparedStormPatterns
from stochastics.recipe.model import Recipe
from stochastics.transposition.scaling import compute_scale_factor, write_scaled

__all__ = ["RAINFALL_DESIGNS", "scale_factor", "write_scaled", "write_rainfall_event"]

RAINFALL_DESIGNS = ("rainfall-frequency", "rainfall-single-quantile")
"""The recipe designs materialized here: each event is one stored pattern scaled by one stored factor."""

scale_factor = compute_scale_factor
"""The existing rainfall target/peak multiplier, exported at the apply boundary."""


def write_rainfall_event(recipe: Recipe, event_index: int, patterns: PreparedStormPatterns,
                         destination: np.ndarray) -> None:
    """Materialize one routed Mode 2 recipe event into caller-owned unit buffers.

    Parameters
    ----------
    recipe : Recipe
        Materialized rainfall-frequency or rainfall-single-quantile recipe with a supported scaling mode.
    event_index : int
        Global event ordinal; skipped events are refused, never routed as zero rain.
    patterns : PreparedStormPatterns
        Original immutable prepared grids, matching every recipe input fingerprint.
    destination : numpy.ndarray
        Writable float64 array of shape (units, window_steps), in declared order.

    Raises
    ------
    TypeError
        If an argument has the wrong type.
    ValueError
        For unknown events, skips, mismatched grids/units/patterns or destination shape.
    RuntimeError
        If scaled depths are not representable.
    """
    if not isinstance(recipe, Recipe) or not isinstance(patterns, PreparedStormPatterns):
        raise TypeError("recipe and patterns must be Recipe and PreparedStormPatterns.")
    if recipe.manifest.design not in RAINFALL_DESIGNS or not recipe.materialized:
        raise ValueError("recipe must be a materialized rainfall-frequency or rainfall-single-quantile recipe.")
    if recipe.manifest.grid != patterns.grid:
        raise ValueError("grid differs from the prepared patterns.")
    if "unit_table_fingerprint" not in recipe.manifest.inputs:
        raise ValueError("recipe declares no forcing-unit table; generate it with units= to materialize it.")
    if (recipe.units.content_sha256 != patterns.units.content_sha256 or
            recipe.manifest.inputs.get("unit_table_fingerprint") != patterns.units.content_sha256):
        raise ValueError("unit table differs from the prepared patterns.")
    if (recipe.patterns.content_sha256 != patterns.summary.content_sha256 or
            recipe.manifest.inputs.get("pattern_table_sha256") != patterns.summary.content_sha256):
        raise ValueError("pattern table differs from the prepared data.")
    if isinstance(event_index, (bool, np.bool_)):
        raise TypeError("event_index must be an integer.")
    index = operator.index(event_index)
    if not 0 <= index < recipe.manifest.counts.realizations * recipe.manifest.counts.events_per_realization:
        raise ValueError("event_index is outside this recipe.")
    chunk = next(c for c in recipe.chunks if c["event_index"][0] <= index <= c["event_index"][-1])
    row = int(np.searchsorted(chunk["event_index"], index))
    if chunk["event_index"][row] != index or chunk["status"][row] != 0:
        raise ValueError("event_index must identify a routed event.")
    shape = (patterns.units.rows, patterns.grid.window_steps)
    if (not isinstance(destination, np.ndarray) or destination.dtype != np.float64 or
            destination.shape != shape or not destination.flags.writeable):
        raise TypeError(f"destination must be a writable float64 array with shape {shape}.")
    mode = recipe.manifest.configuration.get("scaling_mode")
    if mode not in ("entire_pattern", "peak_duration_window"):
        raise ValueError("recipe scaling_mode is unsupported.")
    pattern = int(chunk["pattern_id"][row])
    factor = float(chunk["scale_factor"][row])
    start = int(patterns.summary["peak_start_step"][pattern])
    steps = patterns.grid.critical_steps
    for source, output in zip(patterns.values[pattern], destination, strict=True):
        write_scaled(source, output, factor, mode, start, steps)
