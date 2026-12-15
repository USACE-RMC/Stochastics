"""Raw storm patterns to prepared grids: the storm-pattern preparation a pattern holder must reproduce.

The model that holds the patterns prepares the same grids, bit for bit, before the pattern summaries a recipe is
decided against are valid (``stochastics.pattern-summary`` 1.0). This module defines that preparation.

The time frame is HEC-HMS's: depths are period-ending. A depth stamped ``s`` is the
increment over the source interval that ends at ``s``, and grid index ``k`` is the step ending ``k`` steps after
the grid start, the interval ``((k - 1) dt, k dt]``. Index 0 is the start instant: it carries no interval and never
receives depth, so a window of ``n`` steps holds ``n - 1`` intervals.

- ``accumulate_depths`` resamples one incremental-depth series onto a routing grid mass-conservatively: each source increment is spread uniformly over its interval
  (the spacing to the previous sample, the first interval repeating the following spacing, a single sample covering
  its declared interval or one hour when irregular) and prorated into every step it overlaps; missing values (NaN),
  zeros and rain stamped at or before the grid start contribute nothing.
- ``prepare_storm_patterns`` prepares a pattern set: each entry resolves one series per
  sub-basin (window entries extract the base-record samples inside the window, ends included, and cover the
  period after the window start up to its end) and is resampled from ONE alignment origin (the window start for
  window entries; for direct entries the start of the earliest first interval, so that interval lands at index 1),
  the area-weighted basin average is summed in declared order from a zero accumulator, the peak critical-duration
  window over indices 1 to ``n - 1`` and its earliest start come from
  ``stochastics.transposition.patterns.find_peak``, and each month's sampling pool holds the eligible
  positive-weight entries with cumulative normalized weights whose last bound is exactly one. Depth falling after
  the retained span ``(origin, origin + (n - 1) dt]`` is dropped by the resample and reported, per entry and
  sub-basin, in ``StormPatternPreparation.warnings``: a direct
  entry of exactly ``n`` intervals on an ``n``-step window loses its last.
- ``StormPatternPreparation.to_prepared`` hands the grids to ``stochastics.patterns.PreparedStormPatterns``, which
  computes the summary and the content hashes, and ``patterns_archive_from_templates`` converts contract Section 24
  pattern templates into a ``stochastics.patterns`` 1.0 archive (``stochastics.contracts.PatternsArchive``)
  recording the templates as the source.

Dates are .NET ``DateTime`` ticks (100-nanosecond intervals since 0001-01-01, no time zone): an interval in hours is
the tick difference converted to a double and divided by ``TimeSpan.TicksPerHour``. The loops are sequential, so
the order of every operation is fixed.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any

import numpy as np

from stochastics._dotnet import TICKS_PER_HOUR, format_double
from stochastics.contracts.patterns import PatternsArchive
from stochastics.identity import dotnet_ticks
from stochastics.patterns import PreparedStormPatterns
from stochastics.recipe.model import ForcingUnitTable, GridDeclaration
from stochastics.transposition.patterns import SUPPORTED_INTERVALS, find_peak
from stochastics.transposition.templates import PatternTemplates

__all__ = [
    "DepthSeries",
    "PatternEntry",
    "StormPatternPreparation",
    "accumulate_depths",
    "month_pools",
    "patterns_archive_from_templates",
    "prepare_storm_patterns",
]

_MONTHS = 12


def _read_only(array: np.ndarray) -> np.ndarray:
    """Return the array marked read-only."""
    array.flags.writeable = False
    return array


def _hours(ticks: int) -> float:
    """Return ``TimeSpan.TotalHours`` of a tick difference: the ticks as a double over ``TicksPerHour``."""
    return float(ticks) / float(TICKS_PER_HOUR)


@dataclass(frozen=True, eq=False)
class DepthSeries:
    """An incremental-depth series at its own sample times.

    Parameters
    ----------
    index_ticks : array_like of int
        The sample times as .NET ticks, in stored order; each depth is stamped at the end of its interval, so sample
        ``i`` covers the interval from the previous sample's time to its own (the first sample repeats the following
        spacing).
    values : array_like of float
        One incremental depth per sample; NaN marks a missing value.
    declared_interval_hours : float, default NaN
        The declared regular interval in hours, NaN when the
        series is irregular. Only a single-sample series reads it (NaN then means one hour).

    Raises
    ------
    ValueError
        If the arrays are not one-dimensional and of one length, a tick lies outside ``int64``, or the declared
        interval is neither NaN nor positive and finite.
    """

    index_ticks: np.ndarray
    values: np.ndarray
    declared_interval_hours: float = math.nan

    def __post_init__(self) -> None:
        ticks = np.array(self.index_ticks, dtype=np.int64).copy()
        values = np.array(self.values, dtype=np.float64).copy()
        if ticks.ndim != 1 or values.ndim != 1 or ticks.shape != values.shape:
            raise ValueError("index_ticks and values must be one-dimensional and of one length.")
        declared = float(self.declared_interval_hours)
        if not math.isnan(declared) and not (math.isfinite(declared) and declared > 0.0):
            raise ValueError(f"declared_interval_hours must be NaN or positive and finite; got {declared!r}.")
        object.__setattr__(self, "index_ticks", _read_only(ticks))
        object.__setattr__(self, "values", _read_only(values))
        object.__setattr__(self, "declared_interval_hours", declared)

    @classmethod
    def regular(cls, start_ticks: int, step_hours: float, values: Sequence[float]) -> DepthSeries:
        """Build a regular series from its first sample time and a supported step.

        Parameters
        ----------
        start_ticks : int
            The first sample time in .NET ticks.
        step_hours : float
            The step in hours, one of ``stochastics.transposition.patterns.SUPPORTED_INTERVALS`` (one minute to one
            day); each later time adds the step's exact tick count.
        values : sequence of float
            The incremental depths.

        Returns
        -------
        DepthSeries
            The series, declaring the step as its interval.

        Raises
        ------
        ValueError
            If the step is not a supported interval.

        Examples
        --------
        >>> series = DepthSeries.regular(0, 0.25, [1.0, 2.0])
        >>> series.index_ticks.tolist(), series.declared_interval_hours
        ([0, 9000000000], 0.25)
        """
        step = float(step_hours)
        if step not in {hours for hours, _ in SUPPORTED_INTERVALS}:
            raise ValueError(f"step_hours {step_hours!r} is not a supported regular interval.")
        step_ticks = round(step * TICKS_PER_HOUR)
        depths = np.array(values, dtype=np.float64).ravel()
        ticks = int(start_ticks) + np.arange(depths.size, dtype=np.int64) * step_ticks
        return cls(ticks, depths, step)

    def interval_hours(self, index: int) -> float:
        """Return the duration of one sample's interval.

        Parameters
        ----------
        index : int
            The sample index.

        Returns
        -------
        float
            The spacing to the previous sample in hours; the first sample repeats the following spacing; a single
            sample covers its declared interval, or one hour when the series is irregular.
        """
        ticks = self.index_ticks
        if ticks.size == 1:
            return 1.0 if math.isnan(self.declared_interval_hours) else self.declared_interval_hours
        if index > 0:
            return _hours(int(ticks[index]) - int(ticks[index - 1]))
        return _hours(int(ticks[index + 1]) - int(ticks[index]))

    def interval_ticks(self, index: int) -> int:
        """Return one sample's interval in .NET ticks.

        Parameters
        ----------
        index : int
            The sample index.

        Returns
        -------
        int
            The spacing to the previous sample in ticks; the first sample repeats the following spacing; a single
            sample covers its declared interval (rounded to ticks), or one hour when the series is irregular.
        """
        ticks = self.index_ticks
        if ticks.size == 1:
            hours = 1.0 if math.isnan(self.declared_interval_hours) else self.declared_interval_hours
            return round(hours * TICKS_PER_HOUR)
        if index > 0:
            return int(ticks[index]) - int(ticks[index - 1])
        return int(ticks[index + 1]) - int(ticks[index])


def accumulate_depths(series: DepthSeries | None, start_ticks: int, step_count: int,
                      time_step_hours: float) -> np.ndarray:
    """Resample an incremental-depth series onto a routing grid mass-conservatively.

    Parameters
    ----------
    series : DepthSeries or None
        The source series; None or an empty series gives zeros.
    start_ticks : int
        The grid start (the start instant, index 0), in .NET ticks.
    step_count : int
        The number of grid steps.
    time_step_hours : float
        The grid step in hours.

    Returns
    -------
    numpy.ndarray
        ``float64[step_count]``: the depth over the interval ending at each step, in the source units; entry 0, the
        start instant, is always zero.

    Raises
    ------
    ValueError
        If ``step_count`` is negative.

    Notes
    -----
    The tick arithmetic, advanced by one step so that step ``k``, the period ``((k - 1) dt, k dt]``, spans
    ``[k dt, (k + 1) dt)``: for sample ``i`` stamped ``s`` with value ``v`` and interval ``h``, in hours from the grid
    start, ``a = (s - start) + (dt - h)`` and ``b = a + h``; the sample is skipped when ``b <= dt``, ``a >= n dt`` or
    ``h <= 0``; otherwise every step ``k`` from ``max(floor(a / dt), 1)`` to ``min(ceil(b / dt), n)`` (exclusive)
    whose overlap ``o = min(b, k dt + dt) - max(a, k dt)`` is positive receives ``v * o / h``, added in sample
    order. An aligned sample, whose interval in ticks is the step's and whose stamp lies a whole number of steps
    from the start (``(s - start) % step_ticks == 0``), instead adds ``v`` itself to step ``(s - start) // step_ticks``
    when that step is in ``1 .. n - 1``: ``v * h / h`` is not ``v`` for ``h`` of 3, 6, 12 or 24 hours, and at 5, 10
    or 20 minutes the float overlap of ``k dt`` with the stamp's hours can split or lose a sliver of the depth.
    When ``h == dt`` the shift ``dt - h`` is exactly zero. NaN and zero values are skipped. Negative values
    are spread like any other (the pattern preparation refuses them before resampling).

    Examples
    --------
    >>> accumulate_depths(DepthSeries.regular(0, 1.0, [2.0, 2.0]), 0, 3, 0.5).tolist()
    [0.0, 1.0, 1.0]
    """
    if step_count < 0:
        raise ValueError(f"step_count must be nonnegative; got {step_count!r}.")
    result = [0.0] * step_count
    if series is None or series.values.size == 0:
        return np.array(result, dtype=np.float64)
    dt = float(time_step_hours)
    end_hours = step_count * dt
    step_ticks = round(dt * TICKS_PER_HOUR)
    start = int(start_ticks)
    values = series.values.tolist()
    ticks = series.index_ticks.tolist()
    for i, value in enumerate(values):
        if math.isnan(value) or value == 0.0:
            continue
        offset_ticks = int(ticks[i]) - start
        if step_ticks > 0 and series.interval_ticks(i) == step_ticks and offset_ticks % step_ticks == 0:
            k = offset_ticks // step_ticks
            if 1 <= k < step_count:
                result[k] += value
            continue
        interval_hours = series.interval_hours(i)
        interval_start = _hours(ticks[i] - start) + (dt - interval_hours)
        interval_end = interval_start + interval_hours
        if interval_end <= dt or interval_start >= end_hours or interval_hours <= 0.0:
            continue
        first = max(math.floor(interval_start / dt), 1)
        last = min(math.ceil(interval_end / dt), step_count)
        for step in range(first, last):
            step_start = step * dt
            step_end = step_start + dt
            overlap = min(interval_end, step_end) - max(interval_start, step_start)
            if overlap > 0.0:
                result[step] += value * overlap / interval_hours
    return np.array(result, dtype=np.float64)


@dataclass(frozen=True, eq=False)
class PatternEntry:
    """One storm pattern entry: a direct per-sub-basin series set, or a date window over base records.

    Parameters
    ----------
    name : str
        The entry name (the pattern key of its summary row).
    series : mapping of str to DepthSeries, optional
        The direct form: one series per sub-basin name.
    window : tuple of int, optional
        The window form: the start and end as .NET ticks, end after start; the base-record samples at or after the
        start and at or before the end form the pattern, which covers the period after the start up to the end (a
        sample stamped at the start is rain before the window).
    weight : float, default 1
        The finite nonnegative selection weight (a zero weight is prepared but never sampled).
    eligible_months : sequence of bool, default every month
        Twelve flags, January first, at least one set.

    Raises
    ------
    ValueError
        If the entry defines both forms or neither, a direct series is empty or holds a negative or nonfinite
        depth, the window does not end after it starts, the weight is negative or nonfinite, or no month is
        eligible.
    """

    name: str
    series: Mapping[str, DepthSeries] | None = None
    window: tuple[int, int] | None = None
    weight: float = 1.0
    eligible_months: tuple[bool, ...] = (True,) * _MONTHS

    def __post_init__(self) -> None:
        if (self.series is None) == (self.window is None):
            raise ValueError(f"Pattern entry {self.name!r} must define exactly one form: direct series or a window.")
        if self.series is not None:
            series = dict(self.series)
            if not series:
                raise ValueError(f"Pattern entry {self.name!r} defines no direct series.")
            for key, value in series.items():
                if not isinstance(value, DepthSeries):
                    raise ValueError(f"The {key!r} series of {self.name!r} must be a DepthSeries.")
                if value.values.size == 0:
                    raise ValueError(f"The direct series for sub-basin {key!r} contains no values.")
                if not np.all(np.isfinite(value.values) & (value.values >= 0.0)):
                    raise ValueError(f"The direct series for sub-basin {key!r} contains negative or nonfinite depths.")
            object.__setattr__(self, "series", MappingProxyType(series))
        else:
            start, end = (int(t) for t in self.window)  # type: ignore[union-attr]
            if end <= start:
                raise ValueError(f"The extraction window of {self.name!r} must end after it starts.")
            object.__setattr__(self, "window", (start, end))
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
        """Whether the entry extracts a window from base records."""
        return self.window is not None


def month_pools(weights: Sequence[float], eligible_months: Sequence[Sequence[bool]]
                ) -> tuple[tuple[np.ndarray, np.ndarray], ...]:
    """Return each month's sampling pool.

    Parameters
    ----------
    weights : sequence of float
        One finite nonnegative weight per entry.
    eligible_months : sequence of sequence of bool
        Twelve flags per entry, January first.

    Returns
    -------
    tuple of (numpy.ndarray, numpy.ndarray)
        Twelve ``(indices, cumulative)`` pairs, January first: the eligible positive-weight entries in entry order
        (``int32``) and the running sums of ``w_i / W`` (``W`` summed in entry order over the pool), the last bound
        set to exactly one. A month no entry serves has two empty arrays.

    Raises
    ------
    ValueError
        If the lengths differ or an entry does not give twelve flags.

    Examples
    --------
    >>> indices, cumulative = month_pools([1.0, 3.0], [[True] * 12, [True] * 12])[0]
    >>> indices.tolist(), cumulative.tolist()
    ([0, 1], [0.25, 1.0])
    """
    weights = [float(w) for w in weights]
    flags = [tuple(bool(m) for m in months) for months in eligible_months]
    if len(flags) != len(weights) or any(len(months) != _MONTHS for months in flags):
        raise ValueError("eligible_months must give twelve flags for every weight.")
    pools = []
    for month in range(_MONTHS):
        indices = [i for i, w in enumerate(weights) if flags[i][month] and w > 0.0]
        total = 0.0
        for i in indices:
            total += weights[i]
        cumulative = []
        running = 0.0
        for i in indices:
            running += weights[i] / total
            cumulative.append(running)
        if cumulative:
            cumulative[-1] = 1.0
        pools.append((_read_only(np.array(indices, dtype=np.int32)),
                      _read_only(np.array(cumulative, dtype=np.float64))))
    return tuple(pools)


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
    if steps > window_steps - 1:
        raise ValueError("The critical duration cannot exceed the event window's intervals (the window steps less "
                         "the start instant).")
    return steps


def _extract_window(record: DepthSeries, start: int, end: int, label: str, name: str) -> DepthSeries:
    """Return the base-record samples inside a window, ends included, keeping the record's declared interval."""
    keep = (record.index_ticks >= start) & (record.index_ticks <= end)
    if not np.any(keep):
        raise ValueError(f"The extraction window of {label} contains no samples in sub-basin {name!r}'s base record.")
    return DepthSeries(record.index_ticks[keep], record.values[keep], record.declared_interval_hours)


class StormPatternPreparation:
    """Prepared storm grids with their peak windows and month pools.

    Built by ``prepare_storm_patterns``; every array is read-only.

    Parameters
    ----------
    entries : tuple of PatternEntry
        The entries, in pattern order.
    sub_basins : tuple of (str, float)
        The sub-basin names and areas, in declared order.
    area_fractions : numpy.ndarray
        Each area over the sequentially accumulated total.
    values : numpy.ndarray
        The prepared depths, shape (patterns, sub-basins, window steps).
    peak_depths : numpy.ndarray
        The peak critical-duration window depth of each basin-average hyetograph.
    peak_start_steps : numpy.ndarray
        The earliest start step of each peak window, at least 1 (index 0 is the start instant).
    critical_window_steps : int
        The critical duration in steps.
    time_step_hours : float
        The routing step in hours.
    warnings : sequence of str, default ()
        The preparation's ``"Warning: "`` messages (``prepare_storm_patterns`` reports the patterns whose rainfall
        runs past the event window).
    """

    def __init__(self, entries: tuple[PatternEntry, ...], sub_basins: tuple[tuple[str, float], ...],
                 area_fractions: np.ndarray, values: np.ndarray, peak_depths: np.ndarray,
                 peak_start_steps: np.ndarray, critical_window_steps: int, time_step_hours: float,
                 warnings: Sequence[str] = ()) -> None:
        self._warnings = tuple(str(w) for w in warnings)
        self._entries = entries
        self._sub_basins = sub_basins
        self._area_fractions = _read_only(area_fractions)
        self._values = _read_only(values)
        self._peak_depths = _read_only(peak_depths)
        self._peak_start_steps = _read_only(peak_start_steps)
        self._critical_window_steps = critical_window_steps
        self._time_step_hours = time_step_hours
        self._pools = month_pools([e.weight for e in entries], [e.eligible_months for e in entries])

    @property
    def entries(self) -> tuple[PatternEntry, ...]:
        """The entries, in pattern order."""
        return self._entries

    @property
    def warnings(self) -> tuple[str, ...]:
        """The preparation's ``"Warning: "`` messages, empty when every pattern fits the event window."""
        return self._warnings

    @property
    def sub_basins(self) -> tuple[tuple[str, float], ...]:
        """The sub-basin names and areas, in declared order."""
        return self._sub_basins

    @property
    def area_fractions(self) -> np.ndarray:
        """Each area divided by the total accumulated in declared order."""
        return self._area_fractions

    @property
    def values(self) -> np.ndarray:
        """The prepared depths, indexed by pattern, sub-basin and step."""
        return self._values

    @property
    def peak_depths(self) -> np.ndarray:
        """The peak critical-duration window depth of each basin-average hyetograph."""
        return self._peak_depths

    @property
    def peak_start_steps(self) -> np.ndarray:
        """The earliest start step of each peak window (``int32``)."""
        return self._peak_start_steps

    @property
    def critical_window_steps(self) -> int:
        """The critical duration in steps."""
        return self._critical_window_steps

    @property
    def month_pools(self) -> tuple[tuple[np.ndarray, np.ndarray], ...]:
        """Each month's pool of entry indices and cumulative weights, January first (see ``month_pools``)."""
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

    def to_prepared(self, grid: GridDeclaration, units: ForcingUnitTable) -> PreparedStormPatterns:
        """Hand the grids to ``stochastics.patterns.PreparedStormPatterns`` on a declared grid and unit table.

        Parameters
        ----------
        grid : stochastics.recipe.GridDeclaration
            The routing grid; its step, window and critical duration must be the preparation's.
        units : stochastics.recipe.ForcingUnitTable
            The sub-basins in declared order, with the preparation's names and areas.

        Returns
        -------
        stochastics.patterns.PreparedStormPatterns
            The prepared patterns keyed by entry name, with the entries' weights and months; its summary's peak
            values and starts equal this preparation's bit for bit.

        Raises
        ------
        ValueError
            If the grid or units differ from the preparation, or the summary's peaks differ from it.
        """
        if (grid.time_step_hours != self._time_step_hours or grid.window_steps != self._values.shape[2]
                or round(grid.critical_duration_hours / grid.time_step_hours) != self._critical_window_steps):
            raise ValueError("The grid differs from the one the patterns were prepared on.")
        if (units["name"].tolist() != [name for name, _ in self._sub_basins]
                or units["area"].tolist() != [area for _, area in self._sub_basins]):
            raise ValueError("The units must be the prepared sub-basins, with their areas, in declared order.")
        prepared = PreparedStormPatterns(grid, units, self._values, pattern_keys=[e.name for e in self._entries],
                                         weights=[e.weight for e in self._entries],
                                         eligible_months=np.array([e.eligible_months for e in self._entries]))
        summary = prepared.summary
        if (summary["peak_value"].tobytes() != self._peak_depths.tobytes()
                or summary["peak_start_step"].astype(np.int32).tobytes() != self._peak_start_steps.tobytes()):
            raise ValueError("The prepared summary's peak windows differ from the preparation's.")
        return prepared


def _dropped_depth_warning(label: str, sub_basin: str, series: DepthSeries, origin: int,
                           window_hours: float) -> str | None:
    """Return the warning for depth a series holds after the retained span, as ``AddDroppedDepthWarning`` does.

    Sample ``t`` covers the period-ending interval ``(s_t - h_t, s_t]``; the share of its depth after
    ``origin + window_hours`` is counted as dropped. Nonfinite and nonpositive depths are skipped.
    """
    dropped = 0.0
    total = 0.0
    ticks = series.index_ticks.tolist()
    for t, value in enumerate(series.values.tolist()):
        if not math.isfinite(value) or value <= 0.0:
            continue
        total += value
        interval_hours = series.interval_hours(t)
        if interval_hours <= 0.0:
            continue
        interval_end = _hours(ticks[t] - origin)
        interval_start = interval_end - interval_hours
        beyond = interval_end - max(interval_start, window_hours)
        if beyond > 0.0:
            dropped += value * min(beyond, interval_hours) / interval_hours
    if not dropped > 0.0:
        return None
    return (f"Warning: Storm pattern {label} runs past the end of the event window in sub-basin '{sub_basin}': the "
            f"window holds {format_double(window_hours)} hours of rainfall after its start instant (one interval per "
            f"step after the first), and {format_double(dropped)} of its {format_double(total)} depth falls after "
            "that and is dropped, and its peak critical-duration window is located on the retained part; lengthen "
            "the event window or trim the pattern.")


def _coverage_warnings(entries: tuple[PatternEntry, ...], records: Mapping[str, DepthSeries], time_step_hours: float,
                       window_steps: int) -> list[str]:
    """Return a warning per entry and sub-basin that loses depth past the event window, as ``CheckWindowCoverage``.

    An ``n``-step window retains the span ``(origin, origin + (n - 1) dt]``: the origin is a window entry's window
    start (every base record's samples inside the window are measured) and, for a direct entry, the start of its
    earliest first interval. Sub-basins are reported in ordinal name order.
    """
    window_hours = (window_steps - 1) * time_step_hours
    messages = []
    for i, entry in enumerate(entries):
        label = f"entry {i + 1}" if not entry.name else f"entry '{entry.name}'"
        if entry.is_window:
            start, end = entry.window  # type: ignore[misc]
            measured = {}
            for name in sorted(records):
                record = records[name]
                keep = (record.index_ticks >= start) & (record.index_ticks <= end)
                measured[name] = DepthSeries(record.index_ticks[keep], record.values[keep],
                                             record.declared_interval_hours)
            origin = start
        else:
            measured = {name: entry.series[name] for name in sorted(entry.series)}  # type: ignore[index,union-attr]
            origin = min(int(s.index_ticks[0]) - round(s.interval_hours(0) * TICKS_PER_HOUR)
                         for s in measured.values())
        for name, series in measured.items():
            message = _dropped_depth_warning(label, name, series, origin, window_hours)
            if message is not None:
                messages.append(message)
    return messages


def prepare_storm_patterns(entries: Sequence[PatternEntry], sub_basins: Sequence[tuple[str, float]], *,
                           time_step_hours: float, window_steps: int, critical_duration_hours: float,
                           base_records: Mapping[str, DepthSeries] | None = None) -> StormPatternPreparation:
    """Prepare raw storm pattern entries on a routing grid.

    Parameters
    ----------
    entries : sequence of PatternEntry
        The entries, in pattern order.
    sub_basins : sequence of (str, float)
        The sub-basin names and positive finite areas, in declared order.
    time_step_hours : float
        The routing step in hours.
    window_steps : int
        The event window in steps.
    critical_duration_hours : float
        The critical duration, an integral multiple of the step and at most ``window_steps - 1`` steps (the window's
        intervals after its start instant).
    base_records : mapping of str to DepthSeries, optional
        One base record per sub-basin name, read by window entries.

    Returns
    -------
    StormPatternPreparation
        The prepared grids, peak windows and month pools, with a warning (``StormPatternPreparation.warnings``)
        for each entry and sub-basin whose depth falls after the window's ``window_steps - 1`` intervals and is
        dropped.

    Raises
    ------
    ValueError
        If the grid, the sub-basins, an entry or a base record is invalid, the weights do not have a positive sum,
        a direct entry misses a sub-basin, a window entry has no base record or no sample in one, a resolved or
        resampled depth is negative or nonfinite, or a basin-average peak window is zero.

    Examples
    --------
    >>> entry = PatternEntry("storm", series={"A": DepthSeries.regular(0, 1.0, [0.0, 2.0, 1.0])})
    >>> prepared = prepare_storm_patterns([entry], [("A", 3.0)], time_step_hours=1.0, window_steps=4,
    ...                                   critical_duration_hours=2.0)
    >>> prepared.values[0, 0].tolist()
    [0.0, 0.0, 2.0, 1.0]
    >>> prepared.peak_depths.tolist(), prepared.peak_start_steps.tolist()
    ([3.0], [2])
    """
    dt = float(time_step_hours)
    critical = _critical_steps(dt, window_steps, float(critical_duration_hours))
    entries = tuple(entries)
    if not entries or any(not isinstance(e, PatternEntry) for e in entries):
        raise ValueError("The storm pattern set must contain at least one PatternEntry.")
    weight_sum = 0.0
    for entry in entries:
        weight_sum += entry.weight
    if weight_sum <= 0.0:
        raise ValueError("The pattern weights must have a positive sum.")
    records = dict(base_records or {})
    if any(e.is_window for e in entries) and not records:
        raise ValueError("Window-extraction entries require per-sub-basin base records.")
    for key, record in records.items():
        if not isinstance(record, DepthSeries):
            raise ValueError(f"The base record for sub-basin {key!r} must be a DepthSeries.")
        if np.any(np.isinf(record.values) | (record.values < 0.0)):
            raise ValueError(f"The base record for sub-basin {key!r} contains negative or infinite depths.")
    basins = tuple((str(name), float(area)) for name, area in sub_basins)
    if not basins:
        raise ValueError("At least one sub-basin is required.")
    total = 0.0
    for name, area in basins:
        if not name.strip():
            raise ValueError("Every sub-basin needs a name.")
        if not (math.isfinite(area) and area > 0.0):
            raise ValueError(f"Sub-basin {name!r} needs a positive drainage area for the basin-average weighting.")
        total += area
    fractions = np.array([area / total for _, area in basins], dtype=np.float64)

    values = np.zeros((len(entries), len(basins), window_steps), dtype=np.float64)
    peaks = np.zeros(len(entries), dtype=np.float64)
    starts = np.zeros(len(entries), dtype=np.int32)
    for i, entry in enumerate(entries):
        label = f"entry {i + 1}" if not entry.name else f"entry {entry.name!r}"
        if entry.is_window:
            start, end = entry.window  # type: ignore[misc]
            origin = start
            resolved = []
            for name, _ in basins:
                if name not in records:
                    raise ValueError(f"Window-extraction {label} needs a base record for sub-basin {name!r}.")
                resolved.append(_extract_window(records[name], start, end, label, name))
        else:
            origin = None
            resolved = []
            for name, _ in basins:
                if name not in entry.series:  # type: ignore[operator]
                    raise ValueError(f"Direct-series {label} does not cover sub-basin {name!r}.")
                series = entry.series[name]  # type: ignore[index]
                resolved.append(series)
                # The start of the series' first interval, so that interval lands at index 1.
                first = int(series.index_ticks[0]) - round(series.interval_hours(0) * TICKS_PER_HOUR)
                origin = first if origin is None or first < origin else origin
        for s, series in enumerate(resolved):
            if not np.all(np.isfinite(series.values) & (series.values >= 0.0)):
                raise ValueError(f"The resolved hyetograph of {label} for sub-basin {basins[s][0]!r} contains "
                                 "negative or nonfinite depths.")
            grid = accumulate_depths(series, origin, window_steps, dt)
            if not np.all(np.isfinite(grid) & (grid >= 0.0)):
                raise ValueError(f"The resolved hyetograph of {label} for sub-basin {basins[s][0]!r} contains "
                                 "negative depths.")
            values[i, s] = grid
        average = np.zeros(window_steps, dtype=np.float64)
        for s in range(len(basins)):
            # One multiplication then addition per ordinate, sub-basins in declared order.
            average += fractions[s] * values[i, s]
        # The peak window over the intervals 1 .. n - 1; index 0 is the dry start instant.
        peak, start_hours = find_peak(average[1:], 1.0, float(critical))
        if peak <= 0.0:
            raise ValueError(f"The basin-average hyetograph of {label} has a zero peak critical-duration window "
                             "and cannot be scaled.")
        peaks[i] = peak
        starts[i] = int(start_hours) + 1
    return StormPatternPreparation(entries, basins, fractions, values, peaks, starts, critical, dt,
                                   _coverage_warnings(entries, records, dt, window_steps))


def patterns_archive_from_templates(templates: PatternTemplates, grid: GridDeclaration, units: ForcingUnitTable,
                                    producer: Mapping[str, Any]) -> PatternsArchive:
    """Convert contract Section 24 pattern templates into a ``stochastics.patterns`` 1.0 archive.

    Each template becomes a direct entry (its series sampled from the template's start at its step) with its name,
    weight and eligible months, resampled onto the declared grid by ``accumulate_depths``; the template's first
    step lands at grid index 1, after the dry start instant.

    Parameters
    ----------
    templates : stochastics.transposition.templates.PatternTemplates
        The templates, over the units' names in declared order, in the grid's depth unit.
    grid : stochastics.recipe.GridDeclaration
        The routing grid.
    units : stochastics.recipe.ForcingUnitTable
        The sub-basins in declared order; their areas weight the basin average.
    producer : collections.abc.Mapping
        A JSON object naming the producer in ``name``.

    Returns
    -------
    stochastics.contracts.PatternsArchive
        The archive, recording the templates as its source.

    Raises
    ------
    TypeError
        If ``templates`` is not ``PatternTemplates``.
    ValueError
        If the depth unit or the sub-basin names disagree, or the preparation refuses a template.
    """
    if not isinstance(templates, PatternTemplates):
        raise TypeError("templates must be PatternTemplates.")
    if templates.depth_units != grid.depth_unit:
        raise ValueError(f"The templates are in {templates.depth_units!r}; the grid's depth unit is "
                         f"{grid.depth_unit!r}.")
    names = units["name"].tolist()
    if list(templates.sub_basin_names) != names:
        raise ValueError("The templates' sub-basins must be the units' names in declared order.")
    entries = [PatternEntry(template.name,
                            series={name: DepthSeries.regular(dotnet_ticks(template.start), template.step_hours,
                                                              template.series[name]) for name in names},
                            weight=template.weight, eligible_months=template.eligible_months)
               for template in templates.templates]
    preparation = prepare_storm_patterns(entries, list(zip(names, units["area"].tolist(), strict=True)),
                                         time_step_hours=grid.time_step_hours, window_steps=grid.window_steps,
                                         critical_duration_hours=grid.critical_duration_hours)
    return PatternsArchive(preparation.to_prepared(grid, units), producer, sources=templates)
