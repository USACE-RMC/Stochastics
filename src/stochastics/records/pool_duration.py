"""Starting-pool duration from a daily pool record: monthly stage percentiles of typical (non-event) days.

``pool_duration`` derives the monthly starting-pool (stage or elevation) distributions that a
reservoir's starting-pool sampler consumes, from a daily pool record:

1. **Flags.** A day is flagged when its one-day change ``|stage[d] - stage[d - 1]|`` exceeds
   ``change_threshold``, whether the pool rises or falls. A day whose previous day is missing has no
   change and is never flagged (it is counted as unchecked); a missing day is never filled. The
   record's first day has no previous day in the record: it is never flagged and is not counted as
   unchecked.
2. **Events.** An event is a maximal run of consecutive flagged days, extended forward by
   ``high_pool_days`` days (clipped at the record's end). Every day of every extended run is excluded,
   so an event's elevated tail never counts as a typical starting pool.
3. **Monthly percentiles.** The valid days that remain are grouped by calendar month; each month's
   stages at ``probabilities`` are the Type 7 percentiles of RMC.Numerics ``Statistics.Percentile``
   (position ``(n - 1) p``, NumPy's ``method="linear"``). A month with no remaining day is refused.

The default probabilities are the 45 ordinates 0.001 to 0.009, 0.01 to 0.09, 0.1 to 0.9, 0.91 to 0.99
and 0.991 to 0.999. ``PoolDuration.quantile`` reads a month's stage at a non-exceedance probability by
linear interpolation between them and holds the end values outside the first and last probability;
it never extrapolates.

The result is the ``stochastics.records.pool-duration`` record (version 1.0), which states how many
days were missing, how many could not be checked and which days the filter excluded.
"""

from __future__ import annotations

import math
import numbers
import operator
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from stochastics.records.series import RecordSeries, ticks_to_datetime64

__all__ = [
    "DEFAULT_PROBABILITIES",
    "POOL_DURATION_CONTRACT",
    "POOL_DURATION_VERSION",
    "PoolDuration",
    "pool_duration",
]

POOL_DURATION_CONTRACT = "stochastics.records.pool-duration"
"""The contract identifier of the pool-duration record."""

POOL_DURATION_VERSION = "1.0"
"""The contract version of the pool-duration record."""

_MONTHS = 12
_DAY_HOURS = 24.0


def _frozen(array: np.ndarray) -> np.ndarray:
    """Return a read-only copy."""
    copy = np.array(array, copy=True)
    copy.setflags(write=False)
    return copy


DEFAULT_PROBABILITIES = _frozen(np.array(
    [0.001, 0.002, 0.003, 0.004, 0.005, 0.006, 0.007, 0.008, 0.009,
     0.01, 0.02, 0.03, 0.04, 0.05, 0.06, 0.07, 0.08, 0.09,
     0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9,
     0.91, 0.92, 0.93, 0.94, 0.95, 0.96, 0.97, 0.98, 0.99,
     0.991, 0.992, 0.993, 0.994, 0.995, 0.996, 0.997, 0.998, 0.999], dtype=np.float64))
"""The 45 default non-exceedance probabilities, 0.001 to 0.999 (read-only)."""


def _integer(value: object, name: str) -> int:
    """Return ``value`` as an int, refusing booleans and non-integers."""
    if isinstance(value, bool) or not isinstance(value, numbers.Integral):
        raise TypeError(f"{name} must be an int; got {type(value).__name__}.")
    return operator.index(value)


def _probabilities(values: object, name: str) -> np.ndarray:
    """Return validated probabilities: one-dimensional, at least two, finite, in [0, 1], strictly ascending."""
    array = np.asarray(values, dtype=np.float64)
    if array.ndim != 1 or array.size < 2:
        raise ValueError(f"{name} must be a one-dimensional sequence of at least two probabilities.")
    if not np.all(np.isfinite(array)) or array[0] < 0.0 or array[-1] > 1.0:
        raise ValueError(f"{name} must lie in [0, 1].")
    if not np.all(np.diff(array) > 0.0):
        raise ValueError(f"{name} must be strictly ascending.")
    return array


_ORDER_ULPS = 4


def _check_stages(stages: np.ndarray, size: int) -> None:
    """Refuse stored stages that are not twelve finite rows of ``size`` values, non-decreasing to rounding.

    A step down between neighbours is tolerated up to ``_ORDER_ULPS`` units in the last place of the
    larger magnitude of the two, so a record whose percentiles were written by another implementation
    of Type 7 (one that may round a value an ulp past its neighbour) still reads.
    """
    if stages.shape != (_MONTHS, size):
        raise ValueError(f"stages must hold twelve rows of {size} values; got shape {stages.shape}.")
    if not np.all(np.isfinite(stages)):
        raise ValueError("stages must be finite.")
    tolerance = _ORDER_ULPS * np.spacing(np.maximum(np.abs(stages[:, 1:]), np.abs(stages[:, :-1])))
    if not np.all(np.diff(stages, axis=1) >= -tolerance):
        raise ValueError("stages must be non-decreasing in probability within each month.")


def _count(payload: Mapping[str, Any], name: str) -> int:
    """Return an integer field of a payload, refusing booleans, floats and strings."""
    value = payload[name]
    if isinstance(value, bool) or not isinstance(value, numbers.Integral):
        raise TypeError(f"payload {name} must be an int; got {type(value).__name__}.")
    return operator.index(value)


@dataclass(frozen=True)
class PoolDuration:
    """Monthly starting-pool percentiles of a daily pool record (``stochastics.records.pool-duration``).

    Parameters
    ----------
    probabilities : numpy.ndarray
        The ``P`` non-exceedance probabilities, strictly ascending in [0, 1].
    stages : numpy.ndarray
        ``(12, P)`` stages, January to December, at ``probabilities``, in ``units``.
    excluded_days : numpy.ndarray
        ``datetime64[s]`` dates of the valid days the change filter excluded, ascending.
    month_day_counts : numpy.ndarray
        Twelve ``int64`` counts of the days each month's percentiles used.
    missing_day_count : int
        The number of invalid (missing) days in the record.
    unchecked_day_count : int
        The number of valid days whose previous day was missing (no one-day change, never flagged).
    change_threshold : float
        The one-day change above which a day is flagged, in ``units``.
    high_pool_days : int
        The days each event is extended by after its last flagged day.
    record_id : str
        The source record's identity.
    series : str
        The analysed series' name.
    units : str
        The series' unit label.
    """

    probabilities: np.ndarray
    stages: np.ndarray
    excluded_days: np.ndarray
    month_day_counts: np.ndarray
    missing_day_count: int
    unchecked_day_count: int
    change_threshold: float
    high_pool_days: int
    record_id: str
    series: str
    units: str

    def quantile(self, month: int, u: Any) -> np.ndarray:
        """Return a month's stages at non-exceedance probabilities ``u``.

        The stage is interpolated linearly in probability between the stored percentiles (RMC.Numerics
        ``Linear``). Outside ``[probabilities[0], probabilities[-1]]`` the end stages are returned: the
        tails are clamped, never extrapolated.

        Parameters
        ----------
        month : int
            The calendar month, 1 (January) to 12.
        u : array_like
            Non-exceedance probabilities in [0, 1].

        Returns
        -------
        numpy.ndarray
            The stages, shaped like ``u`` (a zero-dimensional array for a scalar ``u``).

        Raises
        ------
        TypeError
            If ``month`` is not an int.
        ValueError
            If ``month`` is outside 1 to 12 or a ``u`` is not finite or outside [0, 1].
        """
        from pynumerics.data import Linear  # noqa: PLC0415  (starts the .NET runtime on first use)

        index = _integer(month, "month")
        if not 1 <= index <= _MONTHS:
            raise ValueError(f"month must lie in 1 to 12; got {index}.")
        points = np.asarray(u, dtype=np.float64)
        if not np.all(np.isfinite(points)) or np.any(points < 0.0) or np.any(points > 1.0):
            raise ValueError("u must be finite probabilities in [0, 1].")
        interpolator = Linear(self.probabilities, self.stages[index - 1])
        values = np.asarray(interpolator.interpolate(points.ravel()), dtype=np.float64)
        return values.reshape(points.shape)

    def to_dict(self) -> dict[str, Any]:
        """Return the JSON-ready ``stochastics.records.pool-duration`` record.

        Returns
        -------
        dict
            The contract, version, parameters, day counts, excluded days (ISO 8601 dates),
            probabilities and the twelve rows of stages. An infinite ``change_threshold`` (no day
            flagged) is written as ``None`` (JSON ``null``), so the record is strict JSON.
        """
        return {
            "contract": POOL_DURATION_CONTRACT,
            "version": POOL_DURATION_VERSION,
            "record_id": self.record_id,
            "series": self.series,
            "units": self.units,
            "change_threshold": None if math.isinf(self.change_threshold) else self.change_threshold,
            "high_pool_days": self.high_pool_days,
            "missing_day_count": self.missing_day_count,
            "unchecked_day_count": self.unchecked_day_count,
            "month_day_counts": [int(count) for count in self.month_day_counts],
            "excluded_days": [str(date) for date in self.excluded_days],
            "probabilities": [float(value) for value in self.probabilities],
            "stages": [[float(value) for value in row] for row in self.stages],
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> PoolDuration:
        """Read a record written by ``to_dict``.

        Parameters
        ----------
        payload : Mapping
            The record.

        Returns
        -------
        PoolDuration
            The record.

        Raises
        ------
        TypeError
            If ``payload`` is not a mapping, a count, ``high_pool_days`` or a month count is not an
            int, or ``change_threshold`` is neither a number nor None.
        ValueError
            If the contract or version differs, a field is missing, the probabilities are not
            strictly ascending in [0, 1], the stages are not twelve finite rows non-decreasing to
            within four ulps, a month count is not positive, or the excluded days are not ascending
            and distinct.

        Notes
        -----
        A ``change_threshold`` of None reads as ``math.inf``.
        """
        if not isinstance(payload, Mapping):
            raise TypeError("payload must be a mapping.")
        if payload.get("contract") != POOL_DURATION_CONTRACT:
            raise ValueError(f"payload contract must be {POOL_DURATION_CONTRACT!r}; got {payload.get('contract')!r}.")
        if payload.get("version") != POOL_DURATION_VERSION:
            raise ValueError(f"payload version must be {POOL_DURATION_VERSION!r}; got {payload.get('version')!r}.")
        try:
            probabilities = _probabilities(payload["probabilities"], "payload probabilities")
            stages = np.array(payload["stages"], dtype=np.float64)
            excluded = np.array(payload["excluded_days"], dtype="datetime64[s]")
            month_counts = payload["month_day_counts"]
            if isinstance(month_counts, (str, bytes)) or not isinstance(month_counts, Sequence) or any(
                    isinstance(count, bool) or not isinstance(count, numbers.Integral) for count in month_counts):
                raise TypeError("payload month_day_counts must be a sequence of ints.")
            counts = np.array([operator.index(count) for count in month_counts], dtype=np.int64)
            threshold = payload["change_threshold"]
            if threshold is not None and (isinstance(threshold, bool) or not isinstance(threshold, numbers.Real)):
                raise TypeError(f"payload change_threshold must be a number or None; got {type(threshold).__name__}.")
            fields = {
                "missing_day_count": _count(payload, "missing_day_count"),
                "unchecked_day_count": _count(payload, "unchecked_day_count"),
                "change_threshold": math.inf if threshold is None else float(threshold),
                "high_pool_days": _count(payload, "high_pool_days"),
                "record_id": str(payload["record_id"]), "series": str(payload["series"]),
                "units": str(payload["units"]),
            }
        except KeyError as error:
            raise ValueError(f"payload lacks the field {error.args[0]!r}.") from None
        _check_stages(stages, probabilities.size)
        if counts.shape != (_MONTHS,) or np.any(counts < 1):
            raise ValueError("payload month_day_counts must hold twelve positive counts.")
        if excluded.ndim != 1 or np.any(np.diff(excluded) <= np.timedelta64(0, "s")):
            raise ValueError("payload excluded_days must be ascending and distinct.")
        if not (fields["change_threshold"] > 0.0 and fields["high_pool_days"] >= 0
                and fields["missing_day_count"] >= 0 and fields["unchecked_day_count"] >= 0):
            raise ValueError("payload change_threshold must be positive and the day counts zero or more.")
        return cls(probabilities=_frozen(probabilities), stages=_frozen(stages), excluded_days=_frozen(excluded),
                   month_day_counts=_frozen(counts), **fields)


def pool_duration(record: RecordSeries, *, change_threshold: float, high_pool_days: int,
                  probabilities: Sequence[float] | None = None, series: str | None = None) -> PoolDuration:
    """Return the monthly starting-pool percentiles of a daily pool record, event days excluded.

    Parameters
    ----------
    record : RecordSeries
        A daily record (``step_hours`` 24) of pool stage or elevation; missing days are invalid steps.
    change_threshold : float
        The one-day change, rising or falling, above which a day is flagged; positive, in the series'
        units (``math.inf`` flags no day).
    high_pool_days : int
        The days each event (a maximal run of flagged days) is extended by after its last flagged
        day; zero or more.
    probabilities : sequence of float, optional
        At least two non-exceedance probabilities, strictly ascending in [0, 1];
        ``DEFAULT_PROBABILITIES`` (the 45 ordinates 0.001 to 0.999) when omitted.
    series : str, optional
        The one-dimensional series to analyse; required when the record holds several.

    Returns
    -------
    PoolDuration
        The probabilities, the ``(12, P)`` stages, the excluded days and the day counts.

    Raises
    ------
    TypeError
        If ``record`` is not a ``RecordSeries`` or ``high_pool_days`` is not an int.
    ValueError
        If the record is not daily, ``series`` names no one-dimensional series, an argument is out of
        range, or a calendar month has no valid day left after the filter.

    Notes
    -----
    The steps are the module's: the two-sided one-day change flag, the event runs extended by
    ``high_pool_days`` and excluded whole, and the monthly Type 7 percentiles of RMC.Numerics
    ``Statistics.Percentile`` over the remaining valid days.
    """
    from pynumerics.statistics import percentile  # noqa: PLC0415  (starts the .NET runtime on first use)

    if not isinstance(record, RecordSeries):
        raise TypeError(f"record must be a RecordSeries; got {type(record).__name__}.")
    extension = _integer(high_pool_days, "high_pool_days")
    if (isinstance(change_threshold, bool) or not isinstance(change_threshold, numbers.Real)
            or math.isnan(float(change_threshold)) or not float(change_threshold) > 0.0):
        raise ValueError(f"change_threshold must be a positive number; got {change_threshold!r}.")
    threshold = float(change_threshold)
    if extension < 0:
        raise ValueError(f"high_pool_days must be zero or more; got {extension}.")
    levels = DEFAULT_PROBABILITIES if probabilities is None else _probabilities(probabilities, "probabilities")
    if record.step_hours != _DAY_HOURS:
        raise ValueError(f"record must have a daily step (step_hours 24); got {record.step_hours}.")
    name = _series_name(record, series)

    stages = np.asarray(record[name], dtype=np.float64)
    valid = np.asarray(record.valid[name], dtype=bool)
    excluded, unchecked = _excluded_mask(stages, valid, threshold, extension)
    dates = ticks_to_datetime64(record.calendar_ticks)
    months = dates.astype("datetime64[M]").astype(np.int64) % _MONTHS
    kept = valid & ~excluded

    counts = np.zeros(_MONTHS, dtype=np.int64)
    table = np.empty((_MONTHS, levels.size), dtype=np.float64)
    for month in range(_MONTHS):
        sample = stages[kept & (months == month)]
        if sample.size == 0:
            raise ValueError(f"month {month + 1} has no valid day left after the change filter; "
                             "a starting-pool distribution needs every month.")
        counts[month] = sample.size
        # Type 7 ``a + w (b - a)`` over a sorted sample is non-decreasing in ``p`` by construction, so the
        # computed rows are not re-checked (a re-check could only refuse a rounding artefact).
        table[month] = percentile(sample, levels)
    return PoolDuration(
        probabilities=_frozen(levels), stages=_frozen(table), excluded_days=_frozen(dates[excluded]),
        month_day_counts=_frozen(counts), missing_day_count=int(np.count_nonzero(~valid)),
        unchecked_day_count=unchecked, change_threshold=threshold, high_pool_days=extension,
        record_id=record.record_id, series=name, units=record.units[name])


def _series_name(record: RecordSeries, series: str | None) -> str:
    """Return the analysed series' name: the one given, or the record's only one-dimensional series."""
    one_dimensional = [key for key in record.names if record.values[key].ndim == 1]
    if series is None:
        if len(one_dimensional) != 1:
            raise ValueError(f"series must name the series to analyse among {one_dimensional}.")
        return one_dimensional[0]
    if series not in one_dimensional:
        raise ValueError(f"series must name a one-dimensional series of the record {one_dimensional}; got {series!r}.")
    return series


def _excluded_mask(stages: np.ndarray, valid: np.ndarray, threshold: float, extension: int) -> tuple[np.ndarray, int]:
    """Return the excluded-day mask (flagged runs extended forward) and the count of unchecked valid days.

    Day ``d`` is flagged when it and day ``d - 1`` are valid and ``|stage[d] - stage[d - 1]| > threshold``.
    A valid day ``d`` is excluded when a flagged day lies in ``[d - extension, d]``: the union of every
    flagged run ``[a, b]`` extended to ``[a, b + extension]`` (missing days are counted apart, as missing).
    """
    size = stages.size
    flagged = np.zeros(size, dtype=bool)
    paired = valid[1:] & valid[:-1]
    changes = np.abs(np.where(paired, stages[1:] - stages[:-1], 0.0))
    flagged[1:] = paired & (changes > threshold)
    unchecked = int(np.count_nonzero(valid[1:] & ~valid[:-1]))
    running = np.concatenate(([0], np.cumsum(flagged, dtype=np.int64)))
    ends = np.arange(1, size + 1)
    starts = np.maximum(ends - extension - 1, 0)
    excluded = valid & ((running[ends] - running[starts]) > 0)
    return excluded, unchecked
