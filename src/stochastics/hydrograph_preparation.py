"""Raw hydrograph patterns to prepared flow grids: the hydrograph-pattern preparation a pattern holder reproduces.

The flow-based frequency simulation (Mode 1) scales one inflow hydrograph per event. The model that holds the
patterns prepares the same flow grids, bit for bit, before the pattern summaries are valid
(``stochastics.pattern-summary`` 1.0, kind ``hydrograph``). This module defines that preparation:

- ``interpolate_values`` resamples one state-variable series onto a routing grid without
  extrapolation: each grid step starts at
  ``AddHours(start, k * dt)``, its offset from the series' first sample in hours is the tick difference over
  ``TimeSpan.TicksPerHour``, and the value is the RMC.Numerics ``Linear`` interpolation of the samples (missing
  values read as zero), holding the end values outside the samples. A single sample fills the grid; an empty
  series gives zeros.
- ``prepare_hydrograph_patterns`` prepares a hydrograph pattern set: each entry resolves to one
  series (a window entry extracts the samples of its own base record, or of the default base record, inside its
  window, ends included), is resampled with relative alignment (grid step zero is a direct entry's first sample
  and a window entry's window start; grid times before a window entry's first extracted sample hold that sample),
  and its maximal critical-duration window is located by a rolling sum (ties to the earliest window).
  Flows are instantaneous, so step zero is the initial flow and takes part in the search. Each month's sampling pool holds the eligible positive-weight entries with cumulative normalized weights whose last
  bound is exactly one (``stochastics.pattern_preparation.month_pools``). A missing flow (NaN) the preparation
  would read is refused, since the resample would read it as zero: anywhere in
  a direct series, and among the base-record samples stamped inside a window entry's window (a gap elsewhere in a
  long record is accepted). A pattern whose ordinates lie at or after the window end is reported in
  ``HydrographPreparation.warnings``.
- ``HydrographPreparation.to_prepared`` binds the grids to a declared routing grid and the primary-source unit
  table as ``PreparedHydrographPatterns``, whose ``summary`` is the pattern-summary table a volume-frequency
  recipe is decided against: ``peak_value`` is the peak-window mean flow (the peak-window sum over the window's
  step count, the denominator of the scale factor).

The loops are sequential, so the order of every operation is fixed.
"""

from __future__ import annotations

import hashlib
import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from stochastics._dotnet import TICKS_PER_HOUR, add_hours, format_double, format_round_trip
from pynumerics.data import Linear
from stochastics.pattern_preparation import month_pools
from stochastics.recipe.model import ForcingUnitTable, GridDeclaration, PatternSummaryTable

__all__ = [
    "FlowSeries",
    "HydrographEntry",
    "HydrographPreparation",
    "PreparedHydrographPatterns",
    "flow_unit",
    "interpolate_values",
    "prepare_hydrograph_patterns",
    "primary_source_units",
]

_MONTHS = 12


def _read_only(array: np.ndarray) -> np.ndarray:
    """Return the array marked read-only."""
    array.flags.writeable = False
    return array


def _hours(ticks: int) -> float:
    """Return ``TimeSpan.TotalHours`` of a tick difference: the ticks as a double over ``TicksPerHour``."""
    return float(ticks) / float(TICKS_PER_HOUR)


def _missing_flow_message(index_ticks: np.ndarray, values: np.ndarray, subject: str,
                          window: tuple[int, int] | None = None) -> str | None:
    """Return the refusal of the first missing flow (NaN) a run reads, or None.

    The flow resample reads a missing sample as zero, which would fabricate a zero flow, so the samples a run reads
    must hold none: the whole record without a window, else only the samples stamped inside the inclusive window
    (an extraction, which reads no bracketing samples).
    """
    ticks = np.asarray(index_ticks, dtype=np.int64)
    missing = np.isnan(np.asarray(values, dtype=np.float64))
    if window is not None:
        missing &= (ticks >= window[0]) & (ticks <= window[1])
    if not bool(np.any(missing)):
        return None
    stamp = format_round_trip(int(ticks[int(np.argmax(missing))]))
    return (f"{subject} has a missing value (NaN) at {stamp}; a missing flow would be read as zero. Fill the gap or "
            "trim the record.")


def flow_unit(unit_system: str) -> str:
    """Return the flow unit of a unit system, the ``value_unit`` of a hydrograph pattern summary.

    Parameters
    ----------
    unit_system : str
        ``"USCustomary"`` or ``"Metric"``.

    Returns
    -------
    str
        ``"cfs"`` or ``"m3/s"``.

    Raises
    ------
    ValueError
        If the unit system is unknown.

    Examples
    --------
    >>> flow_unit("Metric")
    'm3/s'
    """
    if unit_system == "USCustomary":
        return "cfs"
    if unit_system == "Metric":
        return "m3/s"
    raise ValueError(f"unit_system must be 'USCustomary' or 'Metric'; got {unit_system!r}.")


@dataclass(frozen=True, eq=False)
class FlowSeries:
    """A flow series at its own sample times.

    Parameters
    ----------
    index_ticks : array_like of int
        The sample times as .NET ticks, strictly increasing.
    values : array_like of float
        One flow per sample (cfs or m3/s); NaN marks a missing value, which interpolation reads as zero.

    Raises
    ------
    ValueError
        If the arrays are not one-dimensional and of one length, or the times are not strictly increasing.
    """

    index_ticks: np.ndarray
    values: np.ndarray

    def __post_init__(self) -> None:
        ticks = np.array(self.index_ticks, dtype=np.int64).copy()
        values = np.array(self.values, dtype=np.float64).copy()
        if ticks.ndim != 1 or values.ndim != 1 or ticks.shape != values.shape:
            raise ValueError("index_ticks and values must be one-dimensional and of one length.")
        if ticks.size > 1 and not bool(np.all(np.diff(ticks) > 0)):
            raise ValueError("index_ticks must be strictly increasing.")
        object.__setattr__(self, "index_ticks", _read_only(ticks))
        object.__setattr__(self, "values", _read_only(values))

    @classmethod
    def regular(cls, start_ticks: int, step_hours: float, values: Sequence[float]) -> FlowSeries:
        """Build a regular series from its first sample time and a step.

        Parameters
        ----------
        start_ticks : int
            The first sample time in .NET ticks.
        step_hours : float
            The positive step in hours; each later time adds the step's tick count rounded to the nearest tick.
        values : sequence of float
            The flows.

        Returns
        -------
        FlowSeries
            The series.

        Raises
        ------
        ValueError
            If the step is not positive and finite.

        Examples
        --------
        >>> FlowSeries.regular(0, 0.5, [1.0, 2.0]).index_ticks.tolist()
        [0, 18000000000]
        """
        step = float(step_hours)
        if not (math.isfinite(step) and step > 0.0):
            raise ValueError(f"step_hours must be positive and finite; got {step_hours!r}.")
        flows = np.array(values, dtype=np.float64).ravel()
        ticks = int(start_ticks) + np.arange(flows.size, dtype=np.int64) * round(step * TICKS_PER_HOUR)
        return cls(ticks, flows)


def interpolate_values(series: FlowSeries | None, start_ticks: int, step_count: int,
                       time_step_hours: float) -> np.ndarray:
    """Resample a flow series onto a routing grid by linear interpolation.

    Parameters
    ----------
    series : FlowSeries or None
        The series; None or an empty series gives zeros.
    start_ticks : int
        The grid's first step start, in .NET ticks.
    step_count : int
        The number of grid steps.
    time_step_hours : float
        The grid step in hours.

    Returns
    -------
    numpy.ndarray
        ``float64[step_count]``: the interpolated flow at each step start, the end values held outside the samples.

    Raises
    ------
    ValueError
        If ``step_count`` is negative, or a step start leaves the ``DateTime`` range.

    Notes
    -----
    With ``t_i`` the samples' offsets in hours from the first sample and ``y_i`` their values (NaN read as zero),
    step ``k`` reads ``Linear(t, y).Interpolate(h_k)`` at ``h_k = (AddHours(start, k * dt) - t_0) / TicksPerHour``.

    Examples
    --------
    >>> interpolate_values(FlowSeries.regular(0, 1.0, [0.0, 2.0]), 0, 4, 0.5).tolist()
    [0.0, 1.0, 2.0, 2.0]
    """
    if step_count < 0:
        raise ValueError(f"step_count must be nonnegative; got {step_count!r}.")
    if series is None or series.values.size == 0:
        return np.zeros(step_count, dtype=np.float64)
    values = np.where(np.isnan(series.values), 0.0, series.values)
    if series.values.size == 1:
        return np.full(step_count, float(values[0]), dtype=np.float64)
    ticks = series.index_ticks.tolist()
    origin = ticks[0]
    hours = np.array([_hours(tick - origin) for tick in ticks], dtype=np.float64)
    dt = float(time_step_hours)
    start = int(start_ticks)
    offsets = np.array([_hours(add_hours(start, step * dt) - origin) for step in range(step_count)],
                       dtype=np.float64)
    if step_count == 0:
        return offsets
    return np.asarray(Linear(hours, values).interpolate(offsets), dtype=np.float64)


@dataclass(frozen=True, eq=False)
class HydrographEntry:
    """One hydrograph pattern entry: a direct flow series, or a date window over a base record.

    Parameters
    ----------
    name : str
        The entry name (the pattern key of its summary row).
    series : FlowSeries, optional
        The direct form.
    window : tuple of int, optional
        The window form: start and end as .NET ticks, end after start; the base-record samples at or after the
        start and at or before the end form the pattern, aligned so that the window start is grid step zero.
    base : FlowSeries, optional
        The window form's own base record; without one the window extracts from the default base record.
    weight : float, default 1
        The finite nonnegative selection weight (a zero weight is prepared but never sampled).
    eligible_months : sequence of bool, default every month
        Twelve flags, January first, at least one set.

    Raises
    ------
    ValueError
        If the entry defines both forms or neither, a direct series is empty or holds a negative flow, a direct
        series holds a missing flow (NaN) anywhere or the entry's own base record holds one among the samples
        stamped inside the window (a missing flow would be read as zero), a base record is given to a direct entry,
        the window does not end after it starts, the weight is negative or nonfinite, or no month is eligible.
    """

    name: str
    series: FlowSeries | None = None
    window: tuple[int, int] | None = None
    base: FlowSeries | None = None
    weight: float = 1.0
    eligible_months: tuple[bool, ...] = (True,) * _MONTHS

    def __post_init__(self) -> None:
        if (self.series is None) == (self.window is None):
            raise ValueError(f"Hydrograph entry {self.name!r} must define exactly one form: a direct series or a "
                             "window.")
        if self.series is not None:
            if not isinstance(self.series, FlowSeries):
                raise ValueError(f"The series of {self.name!r} must be a FlowSeries.")
            if self.series.values.size == 0:
                raise ValueError(f"The direct series of {self.name!r} contains no values.")
            if bool(np.any(self.series.values < 0.0)):
                raise ValueError(f"The direct series of {self.name!r} contains negative values.")
            # The whole series is read, so a missing flow anywhere in it would be read as zero.
            missing = _missing_flow_message(self.series.index_ticks, self.series.values,
                                            f"The direct series of {self.name!r}")
            if missing is not None:
                raise ValueError(missing)
            if self.base is not None:
                raise ValueError(f"A base record belongs to a window entry; {self.name!r} is a direct entry.")
        else:
            start, end = (int(t) for t in self.window)  # type: ignore[union-attr]
            if end <= start:
                raise ValueError(f"The extraction window of {self.name!r} must end after it starts.")
            object.__setattr__(self, "window", (start, end))
            if self.base is not None and not isinstance(self.base, FlowSeries):
                raise ValueError(f"The base record of {self.name!r} must be a FlowSeries.")
            if self.base is not None:
                # Only the samples stamped inside the window are read; a gap elsewhere cannot reach the run.
                missing = _missing_flow_message(self.base.index_ticks, self.base.values,
                                                f"The base record of {self.name!r}", (start, end))
                if missing is not None:
                    raise ValueError(missing)
        weight = float(self.weight)
        if not math.isfinite(weight) or weight < 0.0:
            raise ValueError(f"The weight of {self.name!r} must be a finite, nonnegative number.")
        months = tuple(bool(m) for m in self.eligible_months)
        if len(months) != _MONTHS or not any(months):
            raise ValueError(f"{self.name!r} needs twelve eligible-month flags, at least one set.")
        object.__setattr__(self, "weight", weight)
        object.__setattr__(self, "eligible_months", months)

    @property
    def is_window(self) -> bool:
        """Whether the entry extracts a window from a base record."""
        return self.window is not None


def _critical_steps(time_step_hours: float, window_steps: int, critical_duration_hours: float) -> int:
    """Return the critical duration in steps, refusing one that is not a whole number of steps within the window."""
    if not (math.isfinite(time_step_hours) and time_step_hours > 0.0):
        raise ValueError("The time step must be greater than 0.")
    if not isinstance(window_steps, int) or isinstance(window_steps, bool) or window_steps < 1:
        raise ValueError("The event window must contain at least one step.")
    if not (math.isfinite(critical_duration_hours) and critical_duration_hours > 0.0):
        raise ValueError("The critical duration must be greater than 0.")
    exact = critical_duration_hours / time_step_hours
    steps = round(exact)  # .NET Math.Round: to even at the midpoint, as Python's round.
    if steps < 1 or abs(exact - steps) > 1e-6 * max(1.0, exact):
        raise ValueError("The critical duration must be an integral multiple of the time step.")
    if steps > window_steps:
        raise ValueError("The critical duration cannot exceed the event window.")
    return steps


class HydrographPreparation:
    """Prepared hydrograph grids with their peak windows and month pools.

    Built by ``prepare_hydrograph_patterns``; every array is read-only.

    Parameters
    ----------
    entries : tuple of HydrographEntry
        The entries, in pattern order.
    values : numpy.ndarray
        The prepared flows, shape (patterns, window steps).
    peak_window_sums : numpy.ndarray
        The flow sum over each pattern's maximal critical-duration window.
    peak_start_steps : numpy.ndarray
        The earliest start step of each peak window.
    critical_window_steps : int
        The critical duration in steps.
    time_step_hours : float
        The routing step in hours.
    warnings : sequence of str, default ()
        The preparation's ``"Warning: "`` messages (``prepare_hydrograph_patterns`` reports the patterns that run
        past the event window).
    """

    def __init__(self, entries: tuple[HydrographEntry, ...], values: np.ndarray, peak_window_sums: np.ndarray,
                 peak_start_steps: np.ndarray, critical_window_steps: int, time_step_hours: float,
                 warnings: Sequence[str] = ()) -> None:
        self._warnings = tuple(str(w) for w in warnings)
        self._entries = entries
        self._values = _read_only(values)
        self._sums = _read_only(peak_window_sums)
        self._starts = _read_only(peak_start_steps)
        self._critical = critical_window_steps
        self._step = time_step_hours
        self._means = _read_only(np.array([s / critical_window_steps for s in peak_window_sums.tolist()],
                                          dtype=np.float64))
        self._pools = month_pools([e.weight for e in entries], [e.eligible_months for e in entries])

    @property
    def entries(self) -> tuple[HydrographEntry, ...]:
        """The entries, in pattern order."""
        return self._entries

    @property
    def warnings(self) -> tuple[str, ...]:
        """The preparation's ``"Warning: "`` messages, empty when every pattern fits the event window."""
        return self._warnings

    @property
    def values(self) -> np.ndarray:
        """The prepared (resampled, unscaled) flows, indexed by pattern and step."""
        return self._values

    @property
    def window_steps(self) -> int:
        """The number of grid steps the patterns were prepared for."""
        return int(self._values.shape[1])

    @property
    def time_step_hours(self) -> float:
        """The routing step in hours."""
        return self._step

    @property
    def critical_window_steps(self) -> int:
        """The critical duration in steps."""
        return self._critical

    @property
    def peak_window_sums(self) -> np.ndarray:
        """The flow sum over each maximal critical-duration window."""
        return self._sums

    @property
    def peak_mean_flows(self) -> np.ndarray:
        """Each peak window's mean flow, the sum over the window's step count (``GetPeakWindowMeanFlow``)."""
        return self._means

    @property
    def peak_volumes(self) -> np.ndarray:
        """Each peak window's volume in flow-hours, the sum times the step (``GetPeakWindowVolume``)."""
        return np.array([s * self._step for s in self._sums.tolist()], dtype=np.float64)

    @property
    def peak_start_steps(self) -> np.ndarray:
        """The earliest start step of each peak window (``int32``)."""
        return self._starts

    @property
    def month_pools(self) -> tuple[tuple[np.ndarray, np.ndarray], ...]:
        """Each month's pool of entry indices and cumulative weights, January first."""
        return self._pools

    def sample_index(self, month: int, uniform: float) -> int:
        """Return the entry a uniform draws from a month's pool.

        Parameters
        ----------
        month : int
            The month, 1 to 12.
        uniform : float
            The uniform in [0, 1).

        Returns
        -------
        int
            The first pool entry whose cumulative bound exceeds the uniform, else the pool's last entry.

        Raises
        ------
        ValueError
            If the month is out of range or no positive-weight entry serves it.
        """
        if not isinstance(month, int) or not 1 <= month <= _MONTHS:
            raise ValueError("The month must be between 1 and 12.")
        indices, cumulative = self._pools[month - 1]
        if cumulative.size == 0:
            raise ValueError(f"No pattern entry with positive weight is eligible for month {month}.")
        for k in range(cumulative.size - 1):
            if uniform < cumulative[k]:
                return int(indices[k])
        return int(indices[-1])

    def scale_factor(self, pattern: int, target_mean_flow: float) -> float:
        """Return the scale factor: the target over the pattern's peak-window mean flow.

        Parameters
        ----------
        pattern : int
            The pattern index.
        target_mean_flow : float
            The finite nonnegative target mean flow over the critical duration.

        Returns
        -------
        float
            ``target / (sum / K)``, one division as ``ComputeScaleFactor`` computes it.

        Raises
        ------
        ValueError
            If the index is out of range or the target is negative or nonfinite.
        """
        if not 0 <= int(pattern) < self._values.shape[0]:
            raise ValueError("The pattern index is out of range.")
        target = float(target_mean_flow)
        if not math.isfinite(target) or target < 0.0:
            raise ValueError("The target peak-window mean flow must be a finite, non-negative number.")
        return target / (float(self._sums[int(pattern)]) / self._critical)

    def to_prepared(self, grid: GridDeclaration, units: ForcingUnitTable) -> PreparedHydrographPatterns:
        """Bind the grids to a declared routing grid and the primary-source unit table.

        Parameters
        ----------
        grid : stochastics.recipe.GridDeclaration
            The routing grid; its step, window and critical duration must be the preparation's.
        units : stochastics.recipe.ForcingUnitTable
            One row of kind ``source``: the primary source the hydrographs feed.

        Returns
        -------
        PreparedHydrographPatterns
            The prepared patterns with their summary.

        Raises
        ------
        ValueError
            If the grid differs from the preparation, or no entry has a positive weight.

        Notes
        -----
        A zero-weight entry is prepared (its window and scale are checked) but never sampled, so it is left out of
        the summary, whose rows carry positive weights: the prepared patterns equal those of the same set without
        it. ``unsampled`` names the entries left out. Pattern keys carry across, indices do not: ``sample_index``
        counts every entry, zero-weight ones included, so its index is a summary row only when no entry is unsampled.
        """
        keep = [i for i, e in enumerate(self._entries) if e.weight > 0.0]
        if not keep:
            raise ValueError("The hydrograph weights must have a positive sum; every entry has a zero weight.")
        return PreparedHydrographPatterns(grid, units, self._values[keep],
                                          pattern_keys=[self._entries[i].name for i in keep],
                                          weights=[self._entries[i].weight for i in keep],
                                          eligible_months=np.array([self._entries[i].eligible_months for i in keep]),
                                          peak_mean_flows=self._means[keep], peak_start_steps=self._starts[keep],
                                          critical_window_steps=self._critical)

    @property
    def unsampled(self) -> tuple[str, ...]:
        """The names of the zero-weight entries: prepared, never sampled, left out of ``to_prepared``."""
        return tuple(e.name for e in self._entries if e.weight == 0.0)


def _extract_window(record: FlowSeries, start: int, end: int, label: str) -> FlowSeries:
    """Return the base-record samples inside a window, ends included."""
    keep = (record.index_ticks >= start) & (record.index_ticks <= end)
    if not np.any(keep):
        raise ValueError(f"The extraction window of {label} contains no base-record samples.")
    return FlowSeries(record.index_ticks[keep], record.values[keep])


def _coverage_warnings(entries: tuple[HydrographEntry, ...], time_step_hours: float, window_steps: int,
                       default_base: FlowSeries | None) -> list[str]:
    """Return a warning per pattern whose ordinates run past the event window, as ``CheckWindowCoverage`` does.

    The preparation interpolates each pattern onto the window's step starts, so an ordinate at or after
    ``window_steps * dt`` from the pattern's origin (a direct series' first sample, a window entry's window start
    with the base-record samples inside its window) is dropped. Window entries without a base record are skipped
    (the preparation refuses them).
    """
    window_hours = window_steps * time_step_hours
    messages = []
    for i, entry in enumerate(entries):
        label = f"entry {i + 1}" if not entry.name else f"entry '{entry.name}'"
        if entry.is_window:
            record = entry.base if entry.base is not None else default_base
            if record is None:
                continue
            start, end = entry.window  # type: ignore[misc]
            ticks = [int(t) for t in record.index_ticks.tolist() if start <= t <= end]
            origin = start
        else:
            ticks = entry.series.index_ticks.tolist()  # type: ignore[union-attr]
            origin = int(ticks[0])
        dropped = sum(1 for t in ticks if _hours(t - origin) >= window_hours)
        if dropped > 0:
            messages.append(f"Warning: Hydrograph pattern {label} runs past the {format_double(window_hours)}-hour "
                            f"event window: {dropped} of its {len(ticks)} ordinates lie at or after the window end and "
                            "are dropped, and its peak critical-duration window is located on the retained part; "
                            "lengthen the event window or trim the pattern.")
    return messages


def prepare_hydrograph_patterns(entries: Sequence[HydrographEntry], *, time_step_hours: float, window_steps: int,
                                critical_duration_hours: float,
                                default_base: FlowSeries | None = None) -> HydrographPreparation:
    """Prepare raw hydrograph pattern entries on a routing grid, as ``HydrographPatternSet.Prepare`` does.

    Parameters
    ----------
    entries : sequence of HydrographEntry
        The entries, in pattern order.
    time_step_hours : float
        The routing step in hours.
    window_steps : int
        The event window in steps.
    critical_duration_hours : float
        The critical duration, an integral multiple of the step within the window.
    default_base : FlowSeries, optional
        The base record of window entries without their own (typically the primary source's inflow
        record).

    Returns
    -------
    HydrographPreparation
        The prepared grids, peak windows and month pools, with a warning (``HydrographPreparation.warnings``) for
        each pattern whose ordinates lie at or after ``window_steps * time_step_hours`` from its origin and are
        dropped.

    Raises
    ------
    ValueError
        If the grid is invalid, the set is empty, the weights do not have a positive sum, a window entry has no
        base record or no sample in its window, the default base record holds a missing flow (NaN) among the
        samples stamped inside a window that reads it (a missing flow would be read as zero), a resampled flow is
        negative, or a peak window is zero.

    Examples
    --------
    >>> entry = HydrographEntry("flood", series=FlowSeries.regular(0, 1.0, [1.0, 5.0, 3.0]))
    >>> prepared = prepare_hydrograph_patterns([entry], time_step_hours=1.0, window_steps=4,
    ...                                        critical_duration_hours=2.0)
    >>> prepared.values.tolist(), prepared.peak_mean_flows.tolist(), prepared.peak_start_steps.tolist()
    ([[1.0, 5.0, 3.0, 3.0]], [4.0], [1])
    """
    dt = float(time_step_hours)
    critical = _critical_steps(dt, window_steps, float(critical_duration_hours))
    entries = tuple(entries)
    if not entries or any(not isinstance(e, HydrographEntry) for e in entries):
        raise ValueError("The hydrograph pattern set must contain at least one HydrographEntry.")
    weight_sum = 0.0
    for entry in entries:
        weight_sum += entry.weight
    if weight_sum <= 0.0:
        raise ValueError("The pattern weights must have a positive sum.")
    if default_base is not None and not isinstance(default_base, FlowSeries):
        raise ValueError("default_base must be a FlowSeries or None.")
    values = np.zeros((len(entries), window_steps), dtype=np.float64)
    sums = np.zeros(len(entries), dtype=np.float64)
    starts = np.zeros(len(entries), dtype=np.int32)
    for i, entry in enumerate(entries):
        label = f"entry {i + 1}" if not entry.name else f"entry {entry.name!r}"
        if entry.is_window:
            record = entry.base if entry.base is not None else default_base
            if record is None:
                raise ValueError(f"Window-extraction {label} has no base record: give the entry a base record or "
                                 "pass a default base record.")
            if entry.base is None:
                # The entry's own base was checked at construction; the default base is read over this window.
                missing = _missing_flow_message(record.index_ticks, record.values,
                                                f"The default base record read by {label}", entry.window)
                if missing is not None:
                    raise ValueError(missing)
            resolved = _extract_window(record, *entry.window, label)  # type: ignore[misc]
        else:
            resolved = entry.series
        # A direct entry's origin is its first sample; a window entry's is its window start, so a start between
        # record samples keeps the declared timing (the start clamp holds the first extracted sample).
        origin = entry.window[0] if entry.is_window else int(resolved.index_ticks[0])  # type: ignore[index,union-attr]
        grid = interpolate_values(resolved, origin, window_steps, dt)
        if bool(np.any(grid < 0.0)):
            raise ValueError(f"The resolved pattern for {label} contains negative values.")
        ordinates = grid.tolist()
        total = 0.0
        for t in range(critical):
            total += ordinates[t]
        best, best_start = total, 0
        for start in range(1, window_steps - critical + 1):
            total += ordinates[start + critical - 1] - ordinates[start - 1]
            if total > best:
                best, best_start = total, start
        if not best > 0.0:
            raise ValueError(f"The resolved pattern for {label} has a zero peak critical-duration window and cannot "
                             "be scaled.")
        values[i] = grid
        sums[i] = best
        starts[i] = best_start
    return HydrographPreparation(entries, values, sums, starts, critical, dt,
                                 _coverage_warnings(entries, dt, window_steps, default_base))


def primary_source_units(name: str, unit_id: str | None = None) -> ForcingUnitTable:
    """Return the one-row forcing-unit table of a volume-frequency recipe: the primary source.

    Parameters
    ----------
    name : str
        The primary source's name in the model.
    unit_id : str, optional
        Its stable identifier (default the name).

    Returns
    -------
    stochastics.recipe.ForcingUnitTable
        One ``source`` row without area or geometry.

    Raises
    ------
    ValueError
        If the name is empty.

    Examples
    --------
    >>> primary_source_units("Inflow")["kind"].tolist()
    ['source']
    """
    if not isinstance(name, str) or not name.strip():
        raise ValueError("name must be a non-empty string.")
    return ForcingUnitTable({"unit_id": [unit_id or name], "name": [name], "kind": ["source"],
                             "area": [math.nan], "area_fraction": [math.nan], "geometry": [None], "crs": [None],
                             "declared_order": np.array([0], dtype=np.int32)})


class PreparedHydrographPatterns:
    """Immutable prepared hydrographs on a declared grid with their reproducible summary.

    Parameters
    ----------
    grid : GridDeclaration
        The routing grid (zero antecedent offset).
    units : ForcingUnitTable
        One row of kind ``source``: the primary source.
    values : array_like
        Finite nonnegative flows, shape (patterns, window_steps), in the grid's flow unit.
    pattern_keys : sequence of str
        Nonempty keys, one per pattern.
    weights : sequence of float
        Positive finite selection weights.
    eligible_months : array_like
        Boolean (patterns, 12) eligibility masks.
    peak_mean_flows : array_like
        Each pattern's peak-window mean flow (the summary ``peak_value``).
    peak_start_steps : array_like
        Each peak window's earliest start step.
    critical_window_steps : int
        The critical duration in steps.

    Raises
    ------
    TypeError
        If the grid or table has the wrong type.
    ValueError
        If the grid, units, shapes or values are inconsistent, or a weight is not positive.

    Notes
    -----
    A pattern content hash is the SHA-256 of ASCII ``stochastics.pattern.v1``, the grid fingerprint, the unit
    table fingerprint, then the little-endian float64 flows of the pattern in step order, without delimiters.
    """

    def __init__(self, grid: GridDeclaration, units: ForcingUnitTable, values: Sequence, *,
                 pattern_keys: Sequence[str], weights: Sequence[float], eligible_months: Sequence,
                 peak_mean_flows: Sequence[float], peak_start_steps: Sequence[int],
                 critical_window_steps: int) -> None:
        if not isinstance(grid, GridDeclaration) or not isinstance(units, ForcingUnitTable):
            raise TypeError("grid and units must be GridDeclaration and ForcingUnitTable.")
        if grid.antecedent_offset_steps != 0:
            raise ValueError("grid.antecedent_offset_steps must be zero for Mode 1.")
        if units.rows != 1 or units["kind"][0] != "source":
            raise ValueError("units must hold exactly one source row: the primary source.")
        if round(grid.critical_duration_hours / grid.time_step_hours) != int(critical_window_steps):
            raise ValueError("The grid's critical duration differs from the one the patterns were prepared for.")
        flows = np.asarray(values, dtype=np.float64)
        keys = list(pattern_keys)
        if flows.ndim != 2 or not flows.shape[0] or flows.shape[1] != grid.window_steps or len(keys) != flows.shape[0]:
            raise ValueError("values must have shape (patterns, grid.window_steps); keys must match.")
        if bool(np.any(~np.isfinite(flows))) or bool(np.any(flows < 0.0)):
            raise ValueError("values must be finite nonnegative flows.")
        weight_values = np.asarray(weights, dtype=np.float64)
        if weight_values.shape != (len(keys),) or not bool(np.all(np.isfinite(weight_values) & (weight_values > 0))):
            raise ValueError("Every summarized pattern needs a positive finite weight; drop zero-weight entries, "
                             "which are never sampled, before summarizing.")
        self._values = np.frombuffer(flows.astype("<f8").tobytes(order="C"), dtype="<f8").reshape(flows.shape)
        self._grid, self._units = grid, units
        prefix = ("stochastics.pattern.v1" + grid.fingerprint + units.content_sha256).encode("ascii")
        hashes = [hashlib.sha256(prefix + row.tobytes(order="C")).hexdigest() for row in self._values]
        self._summary = PatternSummaryTable({
            "pattern_id": np.arange(len(keys), dtype=np.int32), "pattern_key": keys,
            "kind": ["hydrograph"] * len(keys), "weight": weight_values,
            "eligible_months": np.asarray(eligible_months, dtype=bool),
            "peak_value": np.asarray(peak_mean_flows, dtype=np.float64),
            "peak_start_step": np.asarray(peak_start_steps, dtype=np.int32),
            "value_unit": [flow_unit(grid.unit_system)] * len(keys), "content_hash": hashes,
        })

    @property
    def grid(self) -> GridDeclaration:
        """The routing grid the flows were prepared on."""
        return self._grid

    @property
    def units(self) -> ForcingUnitTable:
        """The primary-source unit table."""
        return self._units

    @property
    def values(self) -> np.ndarray:
        """Immutable float64 flows, indexed by pattern and step."""
        return self._values

    @property
    def summary(self) -> PatternSummaryTable:
        """Peak-window mean flows and starts, identities and selection metadata."""
        return self._summary
