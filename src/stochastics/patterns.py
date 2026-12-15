"""Prepared storm grids for Mode 2 summaries and deterministic materialization.

This boundary accepts already prepared incremental depths on the declared routing grid.
It does not resample raw records. Areas are accumulated in declared order and peak
windows use the existing rainfall-duration kernel.
"""

from __future__ import annotations

import hashlib
import math
from collections.abc import Sequence

import numpy as np

from stochastics.recipe.model import ForcingUnitTable, GridDeclaration, PatternSummaryTable
from stochastics.transposition.patterns import find_peak

__all__ = ["PreparedStormPatterns"]


class PreparedStormPatterns:
    """Own immutable prepared storm depths and their reproducible summaries.

    Parameters
    ----------
    grid : GridDeclaration
        Routing grid; Mode 2 requires zero antecedent offset.
    units : ForcingUnitTable
        Subbasins in declared order, with area fractions equal to area divided by
        the sequentially accumulated total area.
    values : array_like
        Finite nonnegative depths, shape (patterns, units, window_steps), in the
        grid's depth unit, in the period-ending frame: index ``k`` is the
        depth over the step ending ``k`` steps after the event start, and index 0,
        the start instant, carries no interval (no depth is routed
        there). A private immutable float64 copy is retained.
    pattern_keys : sequence of str
        Nonempty stable keys, one per pattern.
    weights : sequence of float
        Positive finite selection weights, one per pattern.
    eligible_months : array_like
        Boolean (patterns, 12) eligibility masks, January first.

    Raises
    ------
    TypeError
        If the grid, table or eligibility mask has the wrong type.
    ValueError
        If dimensions, units, fractions or values are inconsistent.

    Notes
    -----
    The peak critical-duration window is searched over indices 1 to
    ``window_steps - 1`` (ties to the earliest), so ``peak_start_step`` is at
    least 1, and the critical duration may not exceed ``window_steps - 1`` steps.

    A pattern content hash is SHA-256 of ASCII ``stochastics.pattern.v1``, the
    64-character grid fingerprint, the 64-character unit table fingerprint, then
    little-endian float64 depths in unit/step order, without delimiters.
    """

    def __init__(self, grid: GridDeclaration, units: ForcingUnitTable, values: Sequence,
                 *, pattern_keys: Sequence[str], weights: Sequence[float],
                 eligible_months: Sequence) -> None:
        if not isinstance(grid, GridDeclaration) or not isinstance(units, ForcingUnitTable):
            raise TypeError("grid and units must be GridDeclaration and ForcingUnitTable.")
        if grid.antecedent_offset_steps != 0:
            raise ValueError("grid.antecedent_offset_steps must be zero for Mode 2.")
        if grid.critical_steps > grid.window_steps - 1:
            raise ValueError("The critical duration cannot exceed the event window's intervals (the window steps "
                             "less the start instant).")
        if not units.rows or np.any(units["kind"] != "subbasin"):
            raise ValueError("units must contain only the prepared subbasins, in declared order.")
        total = 0.0
        for area in units["area"].tolist():
            total += area
        if not math.isfinite(total) or any(float(f) != float(a) / total for a, f in
                                          zip(units["area"], units["area_fraction"], strict=True)):
            raise ValueError("units.area_fraction must match declared-order areas and their finite sum.")
        depths = np.asarray(values, dtype=np.float64)
        keys = list(pattern_keys)
        if (depths.ndim != 3 or not depths.shape[0] or
                depths.shape[1:] != (units.rows, grid.window_steps) or len(keys) != depths.shape[0]):
            raise ValueError("values must have shape (patterns, units, grid.window_steps); keys must match.")
        if any(not isinstance(key, str) or not key.strip() for key in keys):
            raise ValueError("pattern_keys must be nonempty strings.")
        if np.any(~np.isfinite(depths)) or np.any(depths < 0):
            raise ValueError("values must be finite nonnegative incremental depths.")
        months = np.asarray(eligible_months)
        if months.dtype != np.bool_ or months.shape != (len(keys), 12):
            raise TypeError("eligible_months must be a boolean (patterns, 12) array.")
        # A bytes-backed array cannot be made writable again by a consumer.
        self._values = np.frombuffer(depths.astype("<f8").tobytes(order="C"), dtype="<f8").reshape(depths.shape)
        self._grid, self._units = grid, units
        peaks, starts, hashes = [], [], []
        prefix = ("stochastics.pattern.v1" + grid.fingerprint + units.content_sha256).encode("ascii")
        for pattern in self._values:
            basin = np.zeros(grid.window_steps, dtype=np.float64)
            for fraction, series in zip(units["area_fraction"].tolist(), pattern, strict=True):
                # One multiplication then addition per ordinate, units in declared order.
                basin += fraction * series
            # The peak window over the intervals 1 .. n - 1; index 0 is the start instant.
            peak, start_hours = find_peak(basin[1:], grid.time_step_hours, grid.critical_duration_hours)
            start = start_hours / grid.time_step_hours
            if start != int(start):
                raise ValueError("The prepared peak window must align exactly with the routing grid.")
            peaks.append(peak)
            starts.append(int(start) + 1)
            hashes.append(hashlib.sha256(prefix + pattern.tobytes(order="C")).hexdigest())
        self._summary = PatternSummaryTable({
            "pattern_id": np.arange(len(keys), dtype=np.int32), "pattern_key": keys,
            "kind": ["storm"] * len(keys), "weight": weights, "eligible_months": months,
            "peak_value": peaks, "peak_start_step": starts,
            "value_unit": [grid.depth_unit] * len(keys), "content_hash": hashes,
        })

    @property
    def grid(self) -> GridDeclaration:
        """The routing grid the depths were prepared on."""
        return self._grid

    @property
    def units(self) -> ForcingUnitTable:
        """The forcing-unit table in prepared array order."""
        return self._units

    @property
    def values(self) -> np.ndarray:
        """Immutable float64 depths, indexed by pattern, unit and step."""
        return self._values

    @property
    def summary(self) -> PatternSummaryTable:
        """Peak values, windows, identities and selection metadata."""
        return self._summary
