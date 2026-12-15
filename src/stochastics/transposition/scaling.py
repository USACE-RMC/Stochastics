"""Pattern scaling: one common factor turns a transposed storm into synchronized sub-basin hyetographs at a target.

The classes ``RainfallPatternScaling`` and ``SstStormScaler``. A sampled basin-average magnitude ``target`` at the
critical duration scales a catalog pattern whose unscaled peak-duration depth is ``peak`` by the
common factor ``target / peak`` (``compute_scale_factor``; no areal reduction factor and no cap). The
factor applies either to the whole pattern (``"entire_pattern"``, which preserves the global peak)
or to the critical window only (``"peak_duration_window"``, which preserves that window's magnitude,
not necessarily the global peak); the tokens of ``PATTERN_SCALING_MODES`` index the reference
``PatternScalingMode``.

``SstStormScaler`` binds prepared kernels with a complete sub-basin partition to a peak-duration
``TranspositionDepthTable`` of the same catalog and geometry. ``write_event`` fills one caller buffer
per sub-basin and a basin-average scratch buffer (the kernels' writers at multiplier 1, then the
factor in place) and returns the actual global peak ``(depth, start_hours)`` of the scaled
basin-average series (``stochastics.transposition.patterns.find_peak``); ``evaluate_scaled_peaks``
evaluates many pairs through one scratch buffer. Every product is an IEEE multiplication, so the
series equal the reference series bit for bit on every platform. Argument errors raise ``TypeError`` or
``ValueError``; an unrepresentable factor or scaled depth raises ``RuntimeError``.
"""

from __future__ import annotations

import math
import operator
from collections.abc import Sequence

import numpy as np

from stochastics.transposition.depth_table import TranspositionDepthTable, context_fingerprint
from stochastics.transposition.kernels import ResponseKernels
from stochastics.transposition.patterns import find_peak

__all__ = [
    "PATTERN_SCALING_MODES",
    "SstStormScaler",
    "compute_scale_factor",
    "write_scaled",
]

PATTERN_SCALING_MODES: tuple[str, ...] = ("entire_pattern", "peak_duration_window")
"""The scaling-mode tokens; a token's index is the ``PatternScalingMode`` value."""

PATTERN_SCALING_MODE_NAMES: tuple[str, ...] = ("EntirePattern", "PeakDurationWindow")
"""The reference member names of ``PatternScalingMode``, in token order."""

_OUT_OF_RANGE = "Specified argument was out of the range of valid values."
"""The default ``ArgumentOutOfRangeException`` message."""


def _mode(value: str, name: str) -> str:
    """Return a known scaling-mode token (the reference member names accepted) or raise."""
    if value in PATTERN_SCALING_MODE_NAMES:
        return PATTERN_SCALING_MODES[PATTERN_SCALING_MODE_NAMES.index(value)]
    if value not in PATTERN_SCALING_MODES:
        raise ValueError(f"{name} is out of the range of valid values.")
    return value


def compute_scale_factor(peak_depth: float, target_depth: float) -> float:
    """Return the common multiplier ``target / peak`` of a positive peak-duration depth (``ComputeScaleFactor``).

    Parameters
    ----------
    peak_depth : float
        The unscaled full-basin peak depth at the critical duration, positive and finite.
    target_depth : float
        The sampled basin-average depth, finite and nonnegative.

    Returns
    -------
    float
        The finite factor, without an areal reduction factor or a cap.

    Raises
    ------
    ValueError
        If the peak is not positive and finite or the target is not finite and nonnegative.
    RuntimeError
        If the factor overflows, or underflows to zero for a positive target.

    Examples
    --------
    >>> compute_scale_factor(10.0, 5.0)
    0.5
    """
    peak = float(peak_depth)
    target = float(target_depth)
    if not math.isfinite(peak) or peak <= 0.0:
        raise ValueError("peak_depth is out of the range of valid values.")
    if not math.isfinite(target) or target < 0.0:
        raise ValueError("target_depth is out of the range of valid values.")
    factor = target / peak
    if not math.isfinite(factor) or (target > 0.0 and factor == 0.0):
        raise RuntimeError("The target/shape multiplier is not representable; no cap was applied.")
    return factor


def write_scaled(source: Sequence[float] | np.ndarray, destination: np.ndarray, factor: float,
                 mode: str = "entire_pattern", window_start: int = 0, window_steps: int = 0) -> None:
    """Write a scaled series with a whole-pattern or selected-window common factor (``WriteScaled``).

    The destination may be the source itself (exact in-place aliasing). A fractional window boundary
    needs an explicitly refined time grid and is not rounded here.

    Parameters
    ----------
    source : array_like
        Finite nonnegative incremental depths.
    destination : numpy.ndarray
        A writable float64 buffer at least as long as the source.
    factor : float
        The finite nonnegative common factor.
    mode : str, default "entire_pattern"
        A ``PATTERN_SCALING_MODES`` token.
    window_start : int, default 0
        The first selected step (``"peak_duration_window"`` only).
    window_steps : int, default 0
        The selected step count (``"peak_duration_window"`` only).

    Raises
    ------
    TypeError
        If the destination is not a writable one-dimensional float64 array.
    ValueError
        If the destination is shorter than the source, the factor or the mode is invalid, the window
        does not fit, or a source depth is negative or not finite (the earlier steps are written, as
        they are written before the error is raised).
    RuntimeError
        If a scaled depth overflows.

    Examples
    --------
    >>> import numpy as np
    >>> out = np.zeros(5)
    >>> write_scaled([6.0, 4.0, 0.0, 5.0, 4.0], out, 0.5, "peak_duration_window", 0, 2)
    >>> out.tolist()
    [3.0, 2.0, 0.0, 5.0, 4.0]
    """
    values = np.array(source, dtype=np.float64).ravel()
    if not isinstance(destination, np.ndarray) or destination.ndim != 1 or destination.dtype != np.float64:
        raise TypeError("destination must be a one-dimensional float64 numpy.ndarray.")
    if not destination.flags.writeable:
        raise TypeError("destination must be writable.")
    if destination.size < values.size:
        raise ValueError("destination: The destination is shorter than the source.")
    scale = float(factor)
    if not math.isfinite(scale) or scale < 0.0 or mode not in PATTERN_SCALING_MODES:
        raise ValueError("factor is out of the range of valid values.")
    start = operator.index(window_start)
    steps = operator.index(window_steps)
    if mode == "peak_duration_window" and (start < 0 or steps <= 0 or start > values.size - steps):
        raise ValueError("window_start is out of the range of valid values.")
    scaled = values.copy()
    with np.errstate(over="ignore", invalid="ignore"):
        if mode == "entire_pattern":
            scaled *= scale
        else:
            scaled[start:start + steps] *= scale
    invalid = ~(np.isfinite(values) & (values >= 0.0))
    overflow = ~np.isfinite(scaled) & ~invalid
    first_invalid = int(np.argmax(invalid)) if invalid.any() else values.size
    first_overflow = int(np.argmax(overflow)) if overflow.any() else values.size
    stop = min(first_invalid, first_overflow)
    destination[:stop] = scaled[:stop]
    if first_invalid <= first_overflow and first_invalid < values.size:
        raise ValueError("source: Rainfall must be finite and nonnegative.")
    if first_overflow < values.size:
        raise RuntimeError("Scaled rainfall exceeds the representable range.")


class SstStormScaler:
    """Scale transposed storms into synchronized sub-basin hyetographs at sampled basin-average targets.

    The scaler holds pair metrics only; every series buffer belongs to the caller. A complete
    cellwise sub-basin partition of the watershed is required, dry area included.

    Parameters
    ----------
    kernels : stochastics.transposition.kernels.ResponseKernels
        Prepared kernels with a complete sub-basin partition.
    depth_table : stochastics.transposition.depth_table.TranspositionDepthTable
        The peak-duration pair metrics of the same catalog object and geometry, in native
        (storm, placement) order.
    scaling_mode : str, default "entire_pattern"
        A ``PATTERN_SCALING_MODES`` token; the window mode requires exact step boundaries.

    Raises
    ------
    TypeError
        If an argument is missing or of the wrong type.
    ValueError
        If the mode is unknown, the metrics do not match the kernels, the partition is incomplete,
        the pairs are not in native order, or a window boundary is fractional.
    """

    def __init__(self, kernels: ResponseKernels, depth_table: TranspositionDepthTable,
                 scaling_mode: str = "entire_pattern") -> None:
        if kernels is None:
            raise TypeError("kernels must not be None.")
        if depth_table is None:
            raise TypeError("depth_table must not be None.")
        if not isinstance(kernels, ResponseKernels):
            raise TypeError(f"kernels must be a ResponseKernels; got {type(kernels).__name__}.")
        if not isinstance(depth_table, TranspositionDepthTable):
            raise TypeError(f"depth_table must be a TranspositionDepthTable; got {type(depth_table).__name__}.")
        mode = _mode(scaling_mode, "scaling_mode")
        duration = depth_table.critical_duration_hours
        if (duration is None or kernels.catalog is not depth_table.catalog
                or context_fingerprint(kernels, duration, method=depth_table.method)
                != depth_table.context_fingerprint):
            raise ValueError("depth_table: Peak-duration metrics must match the bound catalog and basin geometry.")
        valid, messages = kernels.validate_sub_basin_partition()
        if not valid:
            raise ValueError("kernels: " + " ".join(messages))
        storms = depth_table.storm_indices
        placements = depth_table.placement_indices
        if storms.size > 1:
            later_storm = storms[1:] < storms[:-1]
            same_storm = (storms[1:] == storms[:-1]) & (placements[1:] <= placements[:-1])
            if np.any(later_storm | same_storm):
                raise ValueError("depth_table: Pair metrics must use ascending native storm/placement order.")
        if mode == "peak_duration_window":
            step_hours = np.array([s.step_hours for s in depth_table.catalog.storms], dtype=np.float64)
            steps = step_hours[storms]
            start = depth_table.peak_start_hours / steps
            count = duration / steps
            if np.any(start != np.trunc(start)) or np.any(count != np.trunc(count)):
                raise ValueError("scaling_mode: Selected-window scaling needs exactly representable step boundaries; "
                                 "refine the grid explicitly for fractional windows.")
        self._kernels = kernels
        self._table = depth_table
        self._mode = mode
        self._duration = float(duration)
        self._max_steps = max(s.steps for s in depth_table.catalog.storms)

    @property
    def kernels(self) -> ResponseKernels:
        """The bound kernels."""
        return self._kernels

    @property
    def depth_table(self) -> TranspositionDepthTable:
        """The immutable pair-level duration metrics."""
        return self._table

    @property
    def scaling_mode(self) -> str:
        """Where the common factor applies (a ``PATTERN_SCALING_MODES`` token)."""
        return self._mode

    @property
    def max_steps(self) -> int:
        """The longest storm's step count (the scratch length ``evaluate_scaled_peaks`` uses)."""
        return self._max_steps

    def _pair(self, pair_index: int, name: str) -> int:
        """Return a checked pair row."""
        pair = operator.index(pair_index)
        if pair < 0 or pair >= self._table.pair_count:
            raise ValueError(f"{name} is out of the range of valid values.")
        return pair

    def evaluate_scaled_peaks(self, pair_indices: Sequence[int], target_depths: Sequence[float]) -> np.ndarray:
        """Evaluate the actual scaled basin-hyetograph peaks of many pairs (``EvaluateScaledPeaks``).

        One scratch buffer is reused for every event. This evaluates rainfall only; it does not
        route runoff or substitute targets for computed peaks.

        Parameters
        ----------
        pair_indices : sequence of int
            Depth-table rows.
        target_depths : sequence of float
            Nonnegative basin-average targets in catalog units.

        Returns
        -------
        numpy.ndarray
            The global critical-duration peaks of the scaled series, float64.

        Raises
        ------
        TypeError
            If an array is missing.
        ValueError
            If the lengths differ, a pair is out of range, or a target is invalid.
        """
        if pair_indices is None:
            raise TypeError("pair_indices must not be None.")
        if target_depths is None:
            raise TypeError("target_depths must not be None.")
        pairs = [operator.index(p) for p in np.asarray(pair_indices).ravel().tolist()]
        targets = np.asarray(target_depths, dtype=np.float64).ravel().tolist()
        if len(pairs) != len(targets):
            raise ValueError("Pair and target arrays must have equal lengths.")
        results = np.zeros(len(pairs), dtype=np.float64)
        scratch = np.zeros(self._max_steps, dtype=np.float64)
        for i, (pair, target) in enumerate(zip(pairs, targets, strict=True)):
            row = self._pair(pair, "pair_indices")
            factor = compute_scale_factor(self._table.pair_peak(row)[0], target)
            results[i] = self.evaluate_peak(row, factor, scratch)[0]
        return results

    def find_pair_index(self, storm_index: int, placement_index: int) -> int:
        """Return the depth-table row of a native storm/placement pair (``FindPairIndex``).

        Parameters
        ----------
        storm_index : int
            The catalog storm.
        placement_index : int
            The native placement.

        Returns
        -------
        int
            The pair row.

        Raises
        ------
        ValueError
            If the pair is absent from the prepared metrics.
        """
        storm = operator.index(storm_index)
        placement = operator.index(placement_index)
        storms = self._table.storm_indices
        placements = self._table.placement_indices
        lo, hi = 0, self._table.pair_count - 1
        while lo <= hi:
            mid = lo + (hi - lo) // 2
            key_storm = int(storms[mid])
            compare = (key_storm > storm) - (key_storm < storm)
            if compare == 0:
                key_placement = int(placements[mid])
                compare = (key_placement > placement) - (key_placement < placement)
            if compare == 0:
                return mid
            if compare < 0:
                lo = mid + 1
            else:
                hi = mid - 1
        raise ValueError("placement_index: The storm/placement pair is absent from the prepared metrics.")

    def write_event(self, pair_index: int, target_depth: float, destinations: Sequence[np.ndarray],
                    basin_scratch: np.ndarray, destination_step_offset: int = 0) -> tuple[float, float]:
        """Write every sub-basin series and the basin-average scratch series; return the actual global peak.

        Parameters
        ----------
        pair_index : int
            The depth-table row.
        target_depth : float
            The basin-average target at the critical duration.
        destinations : sequence of numpy.ndarray
            One distinct writable float64 buffer per sub-basin, each at least ``offset + steps`` long.
        basin_scratch : numpy.ndarray
            A separate float64 buffer at least as long as the storm.
        destination_step_offset : int, default 0
            The shared output offset of every sub-basin.

        Returns
        -------
        tuple of float
            ``(depth, start_hours)``: the global critical-duration peak of the scaled basin-average
            series and its start in source hours (the offset excluded).

        Raises
        ------
        TypeError
            If a buffer list is missing.
        ValueError
            If the buffer count, a length, the offset, a buffer aliasing, the pair or the target is
            invalid.
        RuntimeError
            If the factor or a scaled depth is not representable.
        """
        if destinations is None:
            raise TypeError("destinations must not be None.")
        if basin_scratch is None:
            raise TypeError("basin_scratch must not be None.")
        buffers = list(destinations)
        if len(buffers) != len(self._kernels.sub_basin_masks):
            raise ValueError("destinations: Provide one output buffer per subbasin.")
        pair = self._pair(pair_index, "pair_index")
        factor = compute_scale_factor(self._table.pair_peak(pair)[0], target_depth)
        steps = self._table.catalog.storms[int(self._table.storm_indices[pair])].steps
        offset = operator.index(destination_step_offset)
        if not isinstance(basin_scratch, np.ndarray) or basin_scratch.ndim != 1:
            raise TypeError("basin_scratch must be a one-dimensional numpy.ndarray.")
        if basin_scratch.size < steps or offset < 0:
            raise ValueError("Scratch length and offset must cover the selected storm.")
        for s, buffer in enumerate(buffers):
            if (buffer is None or not isinstance(buffer, np.ndarray) or buffer.ndim != 1 or buffer.size - steps < offset
                    or np.may_share_memory(buffer, basin_scratch)):
                raise ValueError("destinations: Each destination must be separate from basin scratch and long enough "
                                 "for the event offset.")
            for prior in range(s):
                if np.may_share_memory(buffers[prior], buffer):
                    raise ValueError("destinations: Subbasin buffers must be distinct.")
        peak = self.evaluate_peak(pair, factor, basin_scratch)
        for s, buffer in enumerate(buffers):
            self.write_sub_basin(pair, s, factor, buffer, offset)
        return peak

    def evaluate_peak(self, pair_index: int, factor: float, scratch: np.ndarray) -> tuple[float, float]:
        """Fill one scaled basin-average series into a scratch buffer and return its actual global peak.

        Parameters
        ----------
        pair_index : int
            The depth-table row.
        factor : float
            The common factor.
        scratch : numpy.ndarray
            A writable float64 buffer at least as long as the storm.

        Returns
        -------
        tuple of float
            ``(depth, start_hours)`` of the scaled series at the critical duration.
        """
        pair = self._pair(pair_index, "pair_index")
        storm = int(self._table.storm_indices[pair])
        record = self._table.catalog.storms[storm]
        self._kernels.write_basin_average_hyetograph(storm, int(self._table.placement_indices[pair]), scratch)
        series = scratch[:record.steps]
        self._apply(pair, factor, series)
        return find_peak(series, record.step_hours, self._duration)

    def write_sub_basin(self, pair_index: int, sub_basin_index: int, factor: float, destination: np.ndarray,
                        offset: int) -> None:
        """Write one synchronized sub-basin series with the basin window and the common factor.

        Parameters
        ----------
        pair_index : int
            The depth-table row.
        sub_basin_index : int
            The sub-basin ordinal.
        factor : float
            The common factor.
        destination : numpy.ndarray
            The caller-owned float64 buffer.
        offset : int
            The shared event offset.
        """
        pair = self._pair(pair_index, "pair_index")
        storm = int(self._table.storm_indices[pair])
        steps = self._table.catalog.storms[storm].steps
        self._kernels.write_transposed_hyetograph(storm, int(self._table.placement_indices[pair]), sub_basin_index,
                                                  1.0, destination, offset)
        self._apply(pair, factor, destination[offset:offset + steps])

    def _apply(self, pair: int, factor: float, depths: np.ndarray) -> None:
        """Scale a series in place through ``write_scaled`` (the window from the pair's peak start)."""
        step = self._table.catalog.storms[int(self._table.storm_indices[pair])].step_hours
        window = self._mode == "peak_duration_window"
        start = int(self._table.pair_peak(pair)[1] / step) if window else 0
        count = int(self._duration / step) if window else 0
        write_scaled(depths, depths, factor, self._mode, start, count)

    def __repr__(self) -> str:
        return (f"SstStormScaler(pairs={self._table.pair_count}, critical_duration_hours={self._duration!r}, "
                f"scaling_mode={self._mode!r})")
