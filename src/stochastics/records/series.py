"""The values a date-index chain gathers, on the record's regular calendar, with per-series validity and units.

A ``ChainRecord`` carries only what a chain decision needs (calendar, validity, kNN features). The
``RecordSeries`` here is its holder: every series a chain later gathers (precipitation and
temperature at every sub-basin, a gauge's flow, a station's daily extremes), each with its own
validity mask and unit label, on one regular calendar of naive .NET ticks. Every reader of
``stochastics.records`` returns one; ``chain_record`` derives the ``ChainRecord`` and ``gather``
draws the values by a chain's indices.

Conventions
-----------
- **Calendar.** Ticks mark the start of each step's interval (interval-start stamps):
  an hourly AORC value stamped at its interval end ``tau`` sits at ``tau - 1 h``, and a daily value
  of date ``d`` at ``d 00:00``. Steps are regular; gaps are steps whose validity is false, never
  missing ticks.
- **Time basis.** ``"utc"`` (AORC) or ``"local"`` (NWIS daily values and GHCN-Daily, which are
  local calendar dates, and AORC shifted by a fixed UTC offset). Records of different bases do not
  align unless asked to.
- **Leap days.** 29 February is an ordinary step; season conditioning maps it to 28 February
  (the chain sampler's leap-free day of year), so no reader drops or duplicates it.
- **Units.** Each series carries a label: depths ``"mm"`` or ``"in"`` (per step), temperatures
  ``"degC"`` or ``"degF"``, flows ``"m3/s"`` or ``"cfs"``, stages ``"m"`` or ``"ft"``, or any other
  label, kept as given.
  ``to_units("si")`` and ``to_units("us")`` convert the recognized ones (1 in = 25.4 mm,
  1 ft = 0.3048 m, 1 ft3 = 0.3048^3 m3, F = 1.8 C + 32).
- **Aggregation.** ``aggregate`` forms blocks aligned on whole multiples of the new step from
  0001-01-01 (midnight for a daily step) and drops partial blocks at either end. A block is valid
  only when every member step is; its value is the sequential sum of the members (depths) or that
  sum divided by the member count (everything else), which is the block sum and block average of
  RMC.Numerics ``TimeSeries.ConvertTimeInterval`` bit for bit.
"""

from __future__ import annotations

import hashlib
from collections.abc import Mapping, Sequence
from types import MappingProxyType

import numpy as np

from stochastics._dotnet import MAX_TICKS, TICKS_PER_HOUR
from stochastics._units import MILLIMETRES_PER_INCH
from stochastics.gridded._files import canonical_json_bytes
from stochastics.chains import ChainRecord, ChainResult, gather as _gather

__all__ = [
    "DEPTH_UNITS",
    "FLOW_UNITS",
    "LENGTH_UNITS",
    "TEMPERATURE_UNITS",
    "TIME_BASES",
    "RecordSeries",
    "datetime64_to_ticks",
    "ticks_to_datetime64",
    "unit_system",
    "water_years",
]

UNIX_EPOCH_TICKS = 621_355_968_000_000_000
"""Ticks of 1970-01-01T00:00 (``DateTime.UnixEpoch.Ticks``)."""

TICKS_PER_SECOND = 10_000_000
"""``TimeSpan.TicksPerSecond``."""

TIME_BASES = ("utc", "local")
"""The calendar bases a record may declare."""

DEPTH_UNITS = {"si": "mm", "us": "in"}
"""Depth-per-step labels by unit system."""

TEMPERATURE_UNITS = {"si": "degC", "us": "degF"}
"""Temperature labels by unit system."""

FLOW_UNITS = {"si": "m3/s", "us": "cfs"}
"""Flow labels by unit system."""

LENGTH_UNITS = {"si": "m", "us": "ft"}
"""Length (stage) labels by unit system."""

_METRES_PER_FOOT = 0.3048
_CUBIC_METRES_PER_CUBIC_FOOT = 0.3048 ** 3
_SYSTEMS = {"si": "si", "metric": "si", "us": "us", "english": "us", "uscustomary": "us"}
_KIND = {"mm": "depth", "in": "depth", "degC": "temperature", "degF": "temperature", "m3/s": "flow", "cfs": "flow",
         "m": "length", "ft": "length"}
_LABELS = {"depth": DEPTH_UNITS, "temperature": TEMPERATURE_UNITS, "flow": FLOW_UNITS, "length": LENGTH_UNITS}


def unit_system(value: object) -> str:
    """Return the canonical unit-system token ``"si"`` or ``"us"``.

    Parameters
    ----------
    value : str
        ``"si"`` or ``"metric"``, ``"us"``, ``"english"`` or ``"uscustomary"`` (case, spaces and
        underscores ignored).

    Returns
    -------
    str
        ``"si"`` or ``"us"``.

    Raises
    ------
    ValueError
        If the label names no unit system.
    """
    key = str(value).strip().lower().replace(" ", "").replace("_", "")
    try:
        return _SYSTEMS[key]
    except KeyError:
        raise ValueError(f"Unknown unit system {value!r}; use 'si' or 'us'.") from None


def datetime64_to_ticks(values: object) -> np.ndarray:
    """Return naive .NET ticks of ``datetime64`` values, exactly.

    Parameters
    ----------
    values : array_like of numpy.datetime64
        Naive timestamps at whole-microsecond or coarser resolution (no NaT).

    Returns
    -------
    numpy.ndarray
        ``int64`` ticks since 0001-01-01.

    Raises
    ------
    ValueError
        If a value is NaT or outside the .NET ``DateTime`` range.
    """
    stamps = np.asarray(values)
    if not np.issubdtype(stamps.dtype, np.datetime64):
        raise ValueError("values must be numpy.datetime64.")
    if np.any(np.isnat(stamps)):
        raise ValueError("values must not be NaT.")
    microseconds = stamps.astype("datetime64[us]").astype(np.int64)
    ticks = microseconds * 10 + UNIX_EPOCH_TICKS
    if ticks.size and (int(ticks.min()) < 0 or int(ticks.max()) > MAX_TICKS):
        raise ValueError("values must lie in the .NET DateTime range.")
    return ticks


def ticks_to_datetime64(ticks: object) -> np.ndarray:
    """Return ``datetime64[s]`` values of naive .NET ticks on whole seconds.

    Parameters
    ----------
    ticks : array_like of int
        Ticks since 0001-01-01, whole seconds.

    Returns
    -------
    numpy.ndarray
        ``datetime64[s]`` values.

    Raises
    ------
    ValueError
        If a tick is not a whole second.
    """
    values = np.asarray(ticks, dtype=np.int64)
    if np.any((values - UNIX_EPOCH_TICKS) % TICKS_PER_SECOND):
        raise ValueError("ticks must be whole seconds.")
    return ((values - UNIX_EPOCH_TICKS) // TICKS_PER_SECOND).astype("datetime64[s]")


def water_years(dates: object, *, start_month: int = 10) -> np.ndarray:
    """Return the water year of each date: the year starting on the first of ``start_month``, named by its ending year.

    Parameters
    ----------
    dates : array_like
        Dates or times (``numpy.datetime64`` of any unit, ``datetime.date``, ``datetime.datetime`` or ISO
        text); a time belongs to the date it falls on.
    start_month : int, default 10
        The month the water year starts in (October by default); 1 gives the calendar year.

    Returns
    -------
    numpy.ndarray
        The int64 water years, shaped as ``dates``.

    Raises
    ------
    ValueError
        If ``start_month`` is not a month number from 1 to 12.

    Examples
    --------
    >>> water_years(["2015-09-30", "2015-10-01", "2016-01-01"]).tolist()
    [2015, 2016, 2016]
    >>> water_years(["2015-12-31"], start_month=1).tolist()
    [2015]
    """
    if isinstance(start_month, bool) or not isinstance(start_month, (int, np.integer)) or not 1 <= start_month <= 12:
        raise ValueError("start_month must be between 1 and 12.")
    values = np.asarray(dates)
    if values.dtype.kind != "M":
        values = np.asarray(dates, dtype="datetime64[D]")
    if np.any(np.isnat(values)):
        raise ValueError("dates must not contain NaT.")
    months = values.astype("datetime64[M]").astype(np.int64)
    years = months // 12 + 1970
    if start_month == 1:
        return years
    return years + (months % 12 + 1 >= start_month).astype(np.int64)


def _step_ticks(step_hours: object, name: str = "step_hours") -> tuple[float, int]:
    """Return a positive whole-tick step in hours and ticks."""
    step = float(step_hours)
    if not np.isfinite(step) or step <= 0.0:
        raise ValueError(f"{name} must be a positive finite number.")
    ticks = int(round(step * TICKS_PER_HOUR))
    if ticks <= 0 or ticks / TICKS_PER_HOUR != step:
        raise ValueError(f"{name} must be a whole number of ticks.")
    return step, ticks


def _frozen(array: np.ndarray) -> np.ndarray:
    """Return a read-only copy."""
    copy = np.array(array, copy=True)
    copy.setflags(write=False)
    return copy


class RecordSeries:
    """Series a chain gathers, on one regular calendar, with per-series validity, units and column labels.

    Parameters
    ----------
    calendar_ticks : array_like of int
        Naive .NET ticks of every step's interval start, advancing by exactly ``step_hours``; at
        least one step.
    step_hours : float
        The step in hours (a whole number of ticks).
    values : Mapping of str to array_like of float
        Each series, shape ``(N,)`` or ``(N, m)`` (for example one column per sub-basin). Values at
        invalid steps are replaced by NaN; values at valid steps must be finite.
    units : Mapping of str to str
        One unit label per series (see the module notes).
    valid : Mapping of str to array_like of bool, optional
        Per series validity; a series without an entry is valid where every column is finite.
    columns : Mapping of str to sequence of str, optional
        Column labels of two-dimensional series; defaults to ``"0"``, ``"1"``, ...
    time_basis : {"utc", "local"}, default "utc"
        The calendar's basis.
    record_id : str, default ""
        The record's identity, carried into the chain record.
    default_features : sequence of str, default ()
        One-dimensional series ``chain_record`` uses as kNN features when none are named.
    sources : Mapping of str to str, optional
        Free-form provenance per key (site numbers, file digests, store identities).

    Raises
    ------
    ValueError
        If an argument violates the rules above; the message names it.
    TypeError
        If ``record_id`` is not a string.
    """

    def __init__(self, calendar_ticks: object, step_hours: float, values: Mapping[str, object],
                 units: Mapping[str, str], valid: Mapping[str, object] | None = None,
                 columns: Mapping[str, Sequence[str]] | None = None, time_basis: str = "utc", record_id: str = "",
                 default_features: Sequence[str] = (), sources: Mapping[str, str] | None = None) -> None:
        if not isinstance(record_id, str):
            raise TypeError("record_id must be a str.")
        ticks = np.asarray(calendar_ticks)
        if ticks.ndim != 1 or not np.issubdtype(ticks.dtype, np.integer) or ticks.size < 1:
            raise ValueError("calendar_ticks must be a non-empty one-dimensional integer array.")
        ticks = ticks.astype(np.int64)
        if int(ticks[0]) < 0 or int(ticks[-1]) > MAX_TICKS:
            raise ValueError("calendar_ticks must lie in the .NET DateTime range.")
        step, step_ticks = _step_ticks(step_hours)
        if not np.all(np.diff(ticks) == step_ticks):
            raise ValueError("calendar_ticks must advance by exactly step_hours at every step.")
        if time_basis not in TIME_BASES:
            raise ValueError(f"time_basis must be one of {TIME_BASES}; got {time_basis!r}.")
        if not isinstance(values, Mapping) or not values:
            raise ValueError("values must be a non-empty mapping of series names to arrays.")
        valid = {} if valid is None else dict(valid)
        columns = {} if columns is None else dict(columns)
        extra = (set(valid) | set(columns)) - set(values)
        if extra:
            raise ValueError(f"valid and columns name series that values lacks: {sorted(extra)}.")
        n = ticks.size
        frozen_values, frozen_valid, frozen_columns, frozen_units = {}, {}, {}, {}
        for name, raw in values.items():
            if not isinstance(name, str) or not name:
                raise ValueError("series names must be non-empty strings.")
            array = np.array(raw, dtype=np.float64, copy=True)
            if array.ndim not in (1, 2) or array.shape[0] != n:
                raise ValueError(f"values[{name!r}] must have shape (N,) or (N, m) with N = {n}.")
            finite = np.isfinite(array) if array.ndim == 1 else np.isfinite(array).all(axis=1)
            if name in valid:
                mask = np.asarray(valid[name])
                if mask.shape != (n,) or mask.dtype != np.bool_:
                    raise ValueError(f"valid[{name!r}] must be a boolean array with one entry per step.")
                if not np.all(finite[mask]):
                    raise ValueError(f"values[{name!r}] must be finite at every valid step.")
            else:
                mask = finite
            array[~mask] = np.nan
            if name not in units or not isinstance(units[name], str) or not units[name]:
                raise ValueError(f"units must name a non-empty unit label for series {name!r}.")
            if array.ndim == 2:
                labels = tuple(str(label) for label in columns.get(name, [str(i) for i in range(array.shape[1])]))
                if len(labels) != array.shape[1] or len(set(labels)) != len(labels):
                    raise ValueError(f"columns[{name!r}] must hold one distinct label per column.")
                frozen_columns[name] = labels
            elif name in columns:
                raise ValueError(f"columns[{name!r}] is given for a one-dimensional series.")
            frozen_values[name] = _frozen(array)
            frozen_valid[name] = _frozen(mask.astype(bool))
            frozen_units[name] = units[name]
        features = tuple(default_features)
        for name in features:
            if name not in frozen_values or frozen_values[name].ndim != 1:
                raise ValueError(f"default_features must name one-dimensional series; got {name!r}.")
        self._ticks = _frozen(ticks)
        self._step_hours = step
        self._step_ticks = step_ticks
        self._values = MappingProxyType(frozen_values)
        self._valid = MappingProxyType(frozen_valid)
        self._columns = MappingProxyType(frozen_columns)
        self._units = MappingProxyType(frozen_units)
        self._time_basis = time_basis
        self._record_id = record_id
        self._default_features = features
        self._sources = MappingProxyType(dict(sources or {}))

    # -- properties ------------------------------------------------------------------------------

    @property
    def calendar_ticks(self) -> np.ndarray:
        """The read-only ``int64`` interval-start ticks."""
        return self._ticks

    @property
    def step_hours(self) -> float:
        """The step in hours."""
        return self._step_hours

    @property
    def step_ticks(self) -> int:
        """The step in ticks."""
        return self._step_ticks

    @property
    def length(self) -> int:
        """The number of steps ``N``."""
        return int(self._ticks.size)

    @property
    def names(self) -> tuple[str, ...]:
        """The series names, in declaration order."""
        return tuple(self._values)

    @property
    def values(self) -> Mapping[str, np.ndarray]:
        """The read-only series arrays, NaN at invalid steps."""
        return self._values

    @property
    def valid(self) -> Mapping[str, np.ndarray]:
        """The read-only per-series validity masks."""
        return self._valid

    @property
    def units(self) -> Mapping[str, str]:
        """The unit label of every series."""
        return self._units

    @property
    def columns(self) -> Mapping[str, tuple[str, ...]]:
        """The column labels of the two-dimensional series."""
        return self._columns

    @property
    def time_basis(self) -> str:
        """``"utc"`` or ``"local"``."""
        return self._time_basis

    @property
    def record_id(self) -> str:
        """The record's identity."""
        return self._record_id

    @property
    def default_features(self) -> tuple[str, ...]:
        """The series ``chain_record`` uses as kNN features by default."""
        return self._default_features

    @property
    def sources(self) -> Mapping[str, str]:
        """Free-form provenance."""
        return self._sources

    @property
    def dates(self) -> np.ndarray:
        """The interval starts as ``datetime64[s]``."""
        return ticks_to_datetime64(self._ticks)

    def __getitem__(self, name: str) -> np.ndarray:
        """Return one series' values.

        Parameters
        ----------
        name : str
            The series name.

        Returns
        -------
        numpy.ndarray
            The read-only values, NaN at invalid steps.
        """
        return self._values[name]

    def __repr__(self) -> str:
        return (f"RecordSeries(record_id={self._record_id!r}, length={self.length}, step_hours={self._step_hours}, "
                f"series={list(self._values)}, time_basis={self._time_basis!r})")

    # -- derived records -------------------------------------------------------------------------

    def _names(self, names: object) -> tuple[str, ...]:
        """Return the named series, refusing unknown names."""
        if names is None:
            return self.names
        selected = (names,) if isinstance(names, str) else tuple(names)
        unknown = [name for name in selected if name not in self._values]
        if unknown or not selected:
            raise ValueError(f"names must select series of the record {self.names}; got {list(selected)}.")
        return selected

    def _rebuild(self, ticks: np.ndarray, values: Mapping[str, np.ndarray], valid: Mapping[str, np.ndarray],
                 *, step_hours: float | None = None, units: Mapping[str, str] | None = None,
                 time_basis: str | None = None, record_id: str | None = None,
                 default_features: Sequence[str] | None = None, columns: Mapping | None = None) -> RecordSeries:
        """Return a record sharing this one's metadata except the arguments given."""
        features = self._default_features if default_features is None else tuple(default_features)
        features = tuple(name for name in features if name in values)
        cols = self._columns if columns is None else columns
        return RecordSeries(ticks, self._step_hours if step_hours is None else step_hours, values,
                            dict(self._units if units is None else units), valid=valid,
                            columns={name: cols[name] for name in values if name in cols},
                            time_basis=self._time_basis if time_basis is None else time_basis,
                            record_id=self._record_id if record_id is None else record_id,
                            default_features=features, sources=self._sources)

    def valid_mask(self, names: Sequence[str] | str | None = None) -> np.ndarray:
        """Return the steps where every named series is valid.

        Parameters
        ----------
        names : str or sequence of str, optional
            The series to combine; every series when omitted.

        Returns
        -------
        numpy.ndarray
            The boolean conjunction of their validity masks.

        Raises
        ------
        ValueError
            If a name is unknown.
        """
        mask = np.ones(self.length, dtype=bool)
        for name in self._names(names):
            mask &= self._valid[name]
        return mask

    def select(self, names: Sequence[str] | str) -> RecordSeries:
        """Return the record of a subset of the series.

        Parameters
        ----------
        names : str or sequence of str
            The series to keep, in the order given.

        Returns
        -------
        RecordSeries
            The subset; default features outside it are dropped.

        Raises
        ------
        ValueError
            If a name is unknown.
        """
        selected = self._names(names)
        return self._rebuild(self._ticks, {n: self._values[n] for n in selected}, {n: self._valid[n] for n in selected},
                             units={n: self._units[n] for n in selected})

    def renamed(self, mapping: Mapping[str, str] | None = None, *, prefix: str = "") -> RecordSeries:
        """Return the record with series renamed.

        Parameters
        ----------
        mapping : Mapping of str to str, optional
            Old name to new name; unnamed series keep their names.
        prefix : str, default ""
            Prepended to every resulting name.

        Returns
        -------
        RecordSeries
            The renamed record; default features follow their series.

        Raises
        ------
        ValueError
            If the new names collide.
        """
        mapping = dict(mapping or {})
        new = {name: prefix + mapping.get(name, name) for name in self.names}
        if len(set(new.values())) != len(new):
            raise ValueError("renamed series names must be distinct.")
        return self._rebuild(self._ticks, {new[n]: v for n, v in self._values.items()},
                             {new[n]: v for n, v in self._valid.items()},
                             units={new[n]: u for n, u in self._units.items()},
                             columns={new[n]: c for n, c in self._columns.items()},
                             default_features=[new[n] for n in self._default_features])

    def shifted(self, hours: float, time_basis: str | None = None) -> RecordSeries:
        """Return the record with every tick moved by ``hours`` (a relabelling; no value changes).

        A UTC record shifted by a fixed offset, for example ``-6`` for Central Standard Time, labels
        its steps in local standard time, so that a later daily aggregation forms local days.

        Parameters
        ----------
        hours : float
            The shift in hours (a whole number of ticks; may be negative or zero).
        time_basis : {"utc", "local"}, optional
            The resulting basis; ``"local"`` when ``hours`` is non-zero and the record was UTC,
            otherwise unchanged.

        Returns
        -------
        RecordSeries
            The relabelled record.

        Raises
        ------
        ValueError
            If the shift is not a whole number of ticks or leaves the .NET range.
        """
        shift = float(hours)
        shift_ticks = int(round(shift * TICKS_PER_HOUR))
        if not np.isfinite(shift) or shift_ticks / TICKS_PER_HOUR != shift:
            raise ValueError("hours must be a whole number of ticks.")
        if time_basis is None:
            time_basis = "local" if shift_ticks and self._time_basis == "utc" else self._time_basis
        return self._rebuild(self._ticks + shift_ticks, self._values, self._valid, time_basis=time_basis)

    def window(self, start: object = None, stop: object = None) -> RecordSeries:
        """Return the steps whose ticks lie in ``[start, stop)``.

        Parameters
        ----------
        start, stop : int or numpy.datetime64, optional
            Bounds as ticks or naive timestamps; open when omitted.

        Returns
        -------
        RecordSeries
            The window (at least one step).

        Raises
        ------
        ValueError
            If the window is empty.
        """
        def bound(value: object, default: int) -> int:
            if value is None:
                return default
            if isinstance(value, (np.datetime64,)) or isinstance(value, str):
                return int(datetime64_to_ticks(np.datetime64(value)))
            return int(value)
        low, high = bound(start, int(self._ticks[0])), bound(stop, int(self._ticks[-1]) + 1)
        keep = (self._ticks >= low) & (self._ticks < high)
        if not keep.any():
            raise ValueError("the window holds no step of the record.")
        return self._rebuild(self._ticks[keep], {n: v[keep] for n, v in self._values.items()},
                             {n: v[keep] for n, v in self._valid.items()})

    def reindex(self, calendar_ticks: object) -> RecordSeries:
        """Return the record on another regular calendar of the same step; new steps are invalid.

        Parameters
        ----------
        calendar_ticks : array_like of int
            The target calendar: same step, same phase (every tick congruent to this record's ticks
            modulo the step).

        Returns
        -------
        RecordSeries
            Values copied where the calendars meet, NaN and invalid elsewhere.

        Raises
        ------
        ValueError
            If the target is not a regular calendar of the same step and phase.
        """
        target = np.asarray(calendar_ticks, dtype=np.int64)
        if target.ndim != 1 or target.size < 1 or not np.all(np.diff(target) == self._step_ticks):
            raise ValueError("calendar_ticks must be a regular calendar with this record's step.")
        if (int(target[0]) - int(self._ticks[0])) % self._step_ticks:
            raise ValueError("calendar_ticks must have this record's phase.")
        position = (target - int(self._ticks[0])) // self._step_ticks
        inside = (position >= 0) & (position < self.length)
        source = position[inside]
        values, valid = {}, {}
        for name, array in self._values.items():
            out = np.full((target.size, *array.shape[1:]), np.nan)
            out[inside] = array[source]
            mask = np.zeros(target.size, dtype=bool)
            mask[inside] = self._valid[name][source]
            values[name], valid[name] = out, mask
        return self._rebuild(target, values, valid)

    def to_units(self, system: str) -> RecordSeries:
        """Return the record with its depth, temperature and flow series in one unit system.

        Parameters
        ----------
        system : str
            ``"si"`` (mm, degC, m3/s) or ``"us"`` (in, degF, cfs).

        Returns
        -------
        RecordSeries
            Converted series; unrecognized labels are kept as they are.

        Raises
        ------
        ValueError
            If the unit system is unknown.
        """
        target = unit_system(system)
        values, units = {}, {}
        for name, array in self._values.items():
            label = self._units[name]
            kind = _KIND.get(label)
            new = label if kind is None else _LABELS[kind][target]
            values[name], units[name] = _convert(array, label, new), new
        return self._rebuild(self._ticks, values, self._valid, units=units)

    def aggregate(self, step_hours: float, how: Mapping[str, str] | None = None) -> RecordSeries:
        """Return the record on a coarser step: block sums or block means on calendar-aligned blocks.

        Blocks start at whole multiples of the new step counted from 0001-01-01 (midnight for a
        daily step); partial blocks at either end are dropped. A block is valid only when all its
        steps are valid. Sums add the member steps in order from 0.0; means divide that sum by the
        member count (RMC.Numerics ``TimeSeries.ConvertTimeInterval`` with ``average`` false and
        true).

        Parameters
        ----------
        step_hours : float
            The new step, a whole multiple of the current one.
        how : Mapping of str to {"sum", "mean"}, optional
            The reduction per series; depths (``"mm"``, ``"in"``) default to ``"sum"``, everything
            else to ``"mean"``.

        Returns
        -------
        RecordSeries
            The aggregated record (the record itself when the step is unchanged).

        Raises
        ------
        ValueError
            If the new step is not a whole multiple of the current one, a reduction is unknown, or
            no whole block fits.
        """
        step, new_ticks = _step_ticks(step_hours)
        if new_ticks % self._step_ticks:
            raise ValueError("step_hours must be a whole multiple of the record's step.")
        how = dict(how or {})
        unknown = set(how) - set(self._values)
        if unknown:
            raise ValueError(f"how names unknown series: {sorted(unknown)}.")
        factor = new_ticks // self._step_ticks
        if factor == 1:
            return self
        first = int(self._ticks[0])
        aligned = -(-first // new_ticks) * new_ticks
        if (aligned - first) % self._step_ticks:
            raise ValueError("the record's ticks are not in phase with the new step.")
        offset = (aligned - first) // self._step_ticks
        blocks = (self.length - offset) // factor
        if blocks < 1:
            raise ValueError("no whole block of the new step fits in the record.")
        stop = offset + blocks * factor
        ticks = aligned + np.arange(blocks, dtype=np.int64) * new_ticks
        values, valid = {}, {}
        for name, array in self._values.items():
            rule = how.get(name, "sum" if _KIND.get(self._units[name]) == "depth" else "mean")
            if rule not in ("sum", "mean"):
                raise ValueError(f"how[{name!r}] must be 'sum' or 'mean'; got {rule!r}.")
            members = array[offset:stop].reshape(blocks, factor, *array.shape[1:])
            total = np.zeros((blocks, *array.shape[1:]))
            for j in range(factor):
                total += members[:, j]
            if rule == "mean":
                total /= factor
            mask = self._valid[name][offset:stop].reshape(blocks, factor).all(axis=1)
            total[~mask] = np.nan
            values[name], valid[name] = total, mask
        return self._rebuild(ticks, values, valid, step_hours=step)

    def with_antecedent_total(self, name: str, steps: int, new_name: str | None = None,
                              as_feature: bool = False) -> RecordSeries:
        """Return the record with the total of ``name`` over the ``steps`` steps before each step.

        The antecedent total at step ``i`` is the sequential sum of steps ``i - steps`` to ``i - 1``
        (the current step excluded), valid only when all of them are valid; the first ``steps`` steps
        are invalid.

        Parameters
        ----------
        name : str
            A one-dimensional series, typically the basin-average precipitation.
        steps : int
            The antecedent span in steps (positive).
        new_name : str, optional
            The new series' name; ``f"{name}_antecedent_{steps}"`` by default.
        as_feature : bool, default False
            Append the new series to the default kNN features.

        Returns
        -------
        RecordSeries
            The record with the new series appended, in the source series' units.

        Raises
        ------
        ValueError
            If ``name`` is unknown or two-dimensional, ``steps`` is not positive, or the new name exists.
        """
        if name not in self._values or self._values[name].ndim != 1:
            raise ValueError(f"name must be a one-dimensional series of the record; got {name!r}.")
        if isinstance(steps, bool) or int(steps) != steps or int(steps) < 1:
            raise ValueError("steps must be a positive integer.")
        steps = int(steps)
        new_name = f"{name}_antecedent_{steps}" if new_name is None else new_name
        if new_name in self._values:
            raise ValueError(f"the record already has a series named {new_name!r}.")
        source = np.where(self._valid[name], self._values[name], 0.0)
        total = np.full(self.length, np.nan)
        mask = np.zeros(self.length, dtype=bool)
        if self.length > steps:
            acc = np.zeros(self.length - steps)
            for j in range(steps):
                acc += source[j:self.length - steps + j]
            bad = np.r_[0, np.cumsum(~self._valid[name])]
            ok = (bad[steps:self.length] - bad[:self.length - steps]) == 0
            total[steps:] = np.where(ok, acc, np.nan)
            mask[steps:] = ok
        values = dict(self._values)
        values[new_name] = total
        valid = dict(self._valid)
        valid[new_name] = mask
        units = dict(self._units)
        units[new_name] = self._units[name]
        features = (*self._default_features, new_name) if as_feature else self._default_features
        return self._rebuild(self._ticks, values, valid, units=units, default_features=features)

    # -- chains ----------------------------------------------------------------------------------

    def chain_record(self, features: Sequence[str] | str | None = None, feature_weights: object = None,
                     names: Sequence[str] | str | None = None) -> ChainRecord:
        """Return the ``ChainRecord`` of this record.

        Parameters
        ----------
        features : str or sequence of str, optional
            One-dimensional series stacked as kNN features; ``default_features`` when omitted (no
            features when that is empty too). Pass ``()`` for a feature-free record.
        feature_weights : array_like of float, optional
            The kNN weights, one per feature.
        names : str or sequence of str, optional
            The series whose validity defines the chain's valid steps (every series by default).
            Features always count among them.

        Returns
        -------
        ChainRecord
            Calendar, validity (the conjunction over ``names`` and the features), features and the
            record identity.

        Raises
        ------
        ValueError
            If a name is unknown, a feature is two-dimensional, or no step is valid.
        """
        chosen = self._default_features if features is None else (
            (features,) if isinstance(features, str) else tuple(features))
        for name in chosen:
            if name not in self._values or self._values[name].ndim != 1:
                raise ValueError(f"features must name one-dimensional series; got {name!r}.")
        governing = tuple(dict.fromkeys(self._names(names) + chosen))
        valid = self.valid_mask(governing)
        matrix = np.column_stack([self._values[name] for name in chosen]) if chosen else None
        return ChainRecord(self._ticks, self._step_hours, valid=valid, features=matrix,
                           feature_weights=feature_weights if chosen else None, record_id=self._record_id)

    def gather(self, chain: ChainResult | object, names: Sequence[str] | str | None = None,
               variant: object = None) -> dict[str, np.ndarray]:
        """Gather series by a chain's indices (``stochastics.chains.gather``).

        Parameters
        ----------
        chain : ChainResult or array_like of int
            The chain or its record indices.
        names : str or sequence of str, optional
            The series to gather; every series when omitted.
        variant : array_like of int, optional
            A record-variant index map.

        Returns
        -------
        dict of str to numpy.ndarray
            Bitwise copies of the visited values.

        Raises
        ------
        ValueError
            If a name is unknown or an index lies outside the record.
        """
        selected = self._names(names)
        return _gather(chain, {name: self._values[name] for name in selected}, variant=variant)

    def fingerprint(self) -> str:
        """Return the SHA-256 of the record's content.

        Returns
        -------
        str
            Lower-case hexadecimal SHA-256 of a canonical JSON header (step, basis, names, units,
            columns, shapes) followed by the little-endian calendar, then per series its validity
            bytes and little-endian float64 values (NaN at invalid steps as the canonical quiet NaN).
        """
        header = {"step_hours": self._step_hours, "time_basis": self._time_basis, "record_id": self._record_id,
                  "series": [[name, self._units[name], list(self._columns.get(name, ())),
                              list(self._values[name].shape)] for name in self._values]}
        hasher = hashlib.sha256(canonical_json_bytes(header))
        hasher.update(self._ticks.astype("<i8").tobytes())
        for name, array in self._values.items():
            hasher.update(self._valid[name].astype(np.uint8).tobytes())
            canonical = np.array(array, dtype="<f8", copy=True)
            canonical[np.isnan(canonical)] = np.nan
            hasher.update(canonical.tobytes())
        return hasher.hexdigest()


def _convert(array: np.ndarray, source: str, target: str) -> np.ndarray:
    """Convert values between two labels of the same kind."""
    if source == target:
        return array
    pair = (source, target)
    if pair == ("in", "mm"):
        return array * MILLIMETRES_PER_INCH
    if pair == ("mm", "in"):
        return array / MILLIMETRES_PER_INCH
    if pair == ("degC", "degF"):
        return array * 1.8 + 32.0
    if pair == ("degF", "degC"):
        return (array - 32.0) / 1.8
    if pair == ("ft", "m"):
        return array * _METRES_PER_FOOT
    if pair == ("m", "ft"):
        return array / _METRES_PER_FOOT
    if pair == ("cfs", "m3/s"):
        return array * _CUBIC_METRES_PER_CUBIC_FOOT
    if pair == ("m3/s", "cfs"):
        return array / _CUBIC_METRES_PER_CUBIC_FOOT
    raise ValueError(f"cannot convert {source!r} to {target!r}.")  # pragma: no cover - kinds guard this
