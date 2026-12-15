"""Flood seasonality from a daily flow record: declustered D-day flood events counted by month.

``flood_seasonality`` derives the monthly distribution of flood occurrence that a seasonality input
(``stochastics.knowledge.SeasonalitySource``) consumes, from a daily discharge record:

1. **Windows.** The trailing ``D``-day mean of the flow (RMC.Numerics ``TimeSeries.MovingAverage``),
   over complete windows only: a window holding any missing day is void, never averaged over the days
   it has. Each window is dated at its last day.
2. **Candidates.** The windows whose mean reaches ``threshold``.
3. **Declustering.** Candidates sorted by date form clusters whose consecutive members lie fewer than
   ``min_separation_days`` days apart; each cluster keeps its maximum (the earlier date on a tie). The
   record's first and last windows take part like any other.
4. **Water-year cap.** Each event is assigned to its water year (the year starting on the first day of
   ``water_year_start_month``, named for the calendar year in which it ends; month 1 gives calendar
   years). With ``max_events_per_year`` set, each water year keeps its largest events only (the
   earlier date on a tie).
5. **Month distribution.** The events are counted by calendar month; the PMF is ``count / total`` and
   the CDF the running count over the total, unrounded, so its last entry is exactly 1.

The result is the ``stochastics.records.flood-seasonality`` record (version 1.0), which states how
many complete windows the record had and how many a missing day voided.
"""

from __future__ import annotations

import math
import numbers
import operator
from collections.abc import Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np

from stochastics.records.series import RecordSeries, datetime64_to_ticks, ticks_to_datetime64, water_years

if TYPE_CHECKING:
    from stochastics.knowledge.sources import SeasonalitySource

__all__ = [
    "FLOOD_SEASONALITY_CONTRACT",
    "FLOOD_SEASONALITY_VERSION",
    "FloodSeasonality",
    "flood_seasonality",
]

FLOOD_SEASONALITY_CONTRACT = "stochastics.records.flood-seasonality"
"""The contract identifier of the flood-seasonality record."""

FLOOD_SEASONALITY_VERSION = "1.0"
"""The contract version of the flood-seasonality record."""

_MONTHS = 12
_DAY_HOURS = 24.0


def _frozen(array: np.ndarray) -> np.ndarray:
    """Return a read-only copy."""
    copy = np.array(array, copy=True)
    copy.setflags(write=False)
    return copy


def _integer(value: object, name: str) -> int:
    """Return ``value`` as an int, refusing booleans and non-integers."""
    if isinstance(value, bool) or not isinstance(value, numbers.Integral):
        raise TypeError(f"{name} must be an int; got {type(value).__name__}.")
    return operator.index(value)


def _month_distribution(month_counts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return the PMF and the unrounded CDF of twelve month counts (the CDF ends at exactly 1)."""
    total = float(month_counts.sum())
    pmf = month_counts.astype(np.float64) / total
    cdf = np.cumsum(month_counts).astype(np.float64) / total
    return pmf, cdf


@dataclass(frozen=True)
class FloodSeasonality:
    """The flood events of a daily record and their monthly distribution (``stochastics.records.flood-seasonality``).

    Parameters
    ----------
    event_dates : numpy.ndarray
        ``datetime64[s]`` dates of the events (each window's last day), ascending.
    event_values : numpy.ndarray
        The events' ``D``-day mean flows, in ``units``.
    event_water_years : numpy.ndarray
        The water year of each event.
    month_counts : numpy.ndarray
        Twelve ``int64`` event counts, January to December.
    pmf : numpy.ndarray
        Twelve monthly probabilities, ``month_counts / total``.
    cdf : numpy.ndarray
        Twelve cumulative probabilities, unrounded; the last is exactly 1.
    duration_days : int
        The window length ``D`` in days.
    threshold : float
        The candidate threshold on the ``D``-day mean flow.
    min_separation_days : int
        The cluster separation in days.
    max_events_per_year : int or None
        The water-year cap, or None for none.
    water_year_start_month : int
        The water year's first month.
    window_count : int
        The number of full ``D``-day windows in the record.
    voided_window_count : int
        The number of those windows a missing day voided.
    record_id : str
        The source record's identity.
    series : str
        The analysed series' name.
    units : str
        The series' unit label.
    """

    event_dates: np.ndarray
    event_values: np.ndarray
    event_water_years: np.ndarray
    month_counts: np.ndarray
    pmf: np.ndarray
    cdf: np.ndarray
    duration_days: int
    threshold: float
    min_separation_days: int
    max_events_per_year: int | None
    water_year_start_month: int
    window_count: int
    voided_window_count: int
    record_id: str
    series: str
    units: str

    def to_dict(self) -> dict[str, Any]:
        """Return the JSON-ready ``stochastics.records.flood-seasonality`` record.

        Returns
        -------
        dict
            The contract, version, parameters, window counts, events (ISO 8601 dates and values),
            month counts, PMF and CDF.
        """
        return {
            "contract": FLOOD_SEASONALITY_CONTRACT,
            "version": FLOOD_SEASONALITY_VERSION,
            "record_id": self.record_id,
            "series": self.series,
            "units": self.units,
            "duration_days": self.duration_days,
            "threshold": self.threshold,
            "min_separation_days": self.min_separation_days,
            "max_events_per_year": self.max_events_per_year,
            "water_year_start_month": self.water_year_start_month,
            "window_count": self.window_count,
            "voided_window_count": self.voided_window_count,
            "event_dates": [str(date) for date in self.event_dates],
            "event_values": [float(value) for value in self.event_values],
            "event_water_years": [int(year) for year in self.event_water_years],
            "month_counts": [int(count) for count in self.month_counts],
            "pmf": [float(value) for value in self.pmf],
            "cdf": [float(value) for value in self.cdf],
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> FloodSeasonality:
        """Read a record written by ``to_dict``.

        Parameters
        ----------
        payload : Mapping
            The record.

        Returns
        -------
        FloodSeasonality
            The record.

        Raises
        ------
        ValueError
            If the contract or version differs, a field is missing, or the events, month counts, PMF
            and CDF disagree.
        """
        if not isinstance(payload, Mapping):
            raise TypeError("payload must be a mapping.")
        if payload.get("contract") != FLOOD_SEASONALITY_CONTRACT:
            raise ValueError(f"payload contract must be {FLOOD_SEASONALITY_CONTRACT!r}; got {payload.get('contract')!r}.")
        if payload.get("version") != FLOOD_SEASONALITY_VERSION:
            raise ValueError(f"payload version must be {FLOOD_SEASONALITY_VERSION!r}; got {payload.get('version')!r}.")
        try:
            dates = np.array(payload["event_dates"], dtype="datetime64[s]")
            values = np.array(payload["event_values"], dtype=np.float64)
            years = np.array(payload["event_water_years"], dtype=np.int64)
            counts = np.array(payload["month_counts"], dtype=np.int64)
            pmf = np.array(payload["pmf"], dtype=np.float64)
            cdf = np.array(payload["cdf"], dtype=np.float64)
            limit = payload["max_events_per_year"]
            record = cls(
                event_dates=_frozen(dates), event_values=_frozen(values), event_water_years=_frozen(years),
                month_counts=_frozen(counts), pmf=_frozen(pmf), cdf=_frozen(cdf),
                duration_days=int(payload["duration_days"]), threshold=float(payload["threshold"]),
                min_separation_days=int(payload["min_separation_days"]),
                max_events_per_year=None if limit is None else int(limit),
                water_year_start_month=int(payload["water_year_start_month"]),
                window_count=int(payload["window_count"]), voided_window_count=int(payload["voided_window_count"]),
                record_id=str(payload["record_id"]), series=str(payload["series"]), units=str(payload["units"]))
        except KeyError as error:
            raise ValueError(f"payload lacks the field {error.args[0]!r}.") from None
        if not (dates.ndim == 1 and values.shape == dates.shape and years.shape == dates.shape):
            raise ValueError("payload event_dates, event_values and event_water_years must have one entry per event.")
        if counts.shape != (_MONTHS,) or int(counts.sum()) != dates.size:
            raise ValueError("payload month_counts must hold twelve counts summing to the event count.")
        months = dates.astype("datetime64[M]").astype(np.int64) % _MONTHS
        if not np.array_equal(np.bincount(months, minlength=_MONTHS), counts):
            raise ValueError("payload month_counts disagree with event_dates.")
        expected_pmf, expected_cdf = _month_distribution(counts)
        if not np.array_equal(pmf, expected_pmf):
            raise ValueError("payload pmf disagrees with month_counts.")
        if not np.array_equal(cdf, expected_cdf):
            raise ValueError("payload cdf disagrees with month_counts.")
        return record

    def seasonality_source(self, type: str = "WilsonScore") -> SeasonalitySource:  # noqa: A002
        """Return the seasonality knowledge-uncertainty source built on these month counts.

        Parameters
        ----------
        type : {"WilsonScore", "Dirichlet"}, default "WilsonScore"
            The source option.

        Returns
        -------
        SeasonalitySource
            ``SeasonalitySource(type, month_counts=month_counts)``.
        """
        from stochastics.knowledge.sources import SeasonalitySource  # noqa: PLC0415  (keeps the records import light)

        return SeasonalitySource(type, month_counts=self.month_counts.astype(np.float64))


def flood_seasonality(record: RecordSeries, *, duration_days: int, threshold: float, min_separation_days: int,
                      max_events_per_year: int | None = None, water_year_start_month: int = 10,
                      series: str | None = None) -> FloodSeasonality:
    """Return the declustered ``D``-day flood events of a daily record and their monthly distribution.

    Parameters
    ----------
    record : RecordSeries
        A daily record (``step_hours`` 24); missing days are invalid steps.
    duration_days : int
        The window length ``D`` in days, positive and less than the record length.
    threshold : float
        The smallest ``D``-day mean flow that is a candidate, finite, in the series' units.
    min_separation_days : int
        Candidates fewer than this many days apart belong to one cluster; zero or more.
    max_events_per_year : int, optional
        The most events a water year keeps; every event when omitted.
    water_year_start_month : int, default 10
        The water year's first month, 1 to 12 (1 gives calendar years).
    series : str, optional
        The one-dimensional series to analyse; required when the record holds several.

    Returns
    -------
    FloodSeasonality
        The events, month counts, PMF and CDF.

    Raises
    ------
    TypeError
        If ``record`` is not a ``RecordSeries`` or an integer argument is not an int.
    ValueError
        If the record is not daily, ``series`` names no one-dimensional series, an argument is out of
        range, or no complete window reaches ``threshold``.

    Notes
    -----
    The steps are the module's: the trailing mean over complete windows (RMC.Numerics
    ``TimeSeries.MovingAverage`` with every day required), the threshold, the cluster maxima, the
    water-year cap and the month counts.
    """
    if not isinstance(record, RecordSeries):
        raise TypeError(f"record must be a RecordSeries; got {type(record).__name__}.")
    duration = _integer(duration_days, "duration_days")
    separation = _integer(min_separation_days, "min_separation_days")
    start_month = _integer(water_year_start_month, "water_year_start_month")
    limit = None if max_events_per_year is None else _integer(max_events_per_year, "max_events_per_year")
    if isinstance(threshold, bool) or not isinstance(threshold, numbers.Real) or not math.isfinite(float(threshold)):
        raise ValueError(f"threshold must be a finite number; got {threshold!r}.")
    level = float(threshold)
    if record.step_hours != _DAY_HOURS:
        raise ValueError(f"record must have a daily step (step_hours 24); got {record.step_hours}.")
    if duration < 1 or duration >= record.length:
        raise ValueError(f"duration_days must be positive and less than the record length {record.length}; "
                         f"got {duration}.")
    if separation < 0:
        raise ValueError(f"min_separation_days must be zero or more; got {separation}.")
    if not 1 <= start_month <= _MONTHS:
        raise ValueError(f"water_year_start_month must lie in 1 to 12; got {start_month}.")
    if limit is not None and limit < 1:
        raise ValueError(f"max_events_per_year must be positive; got {limit}.")
    name = _series_name(record, series)

    values, window_ends = _trailing_means(record, name, duration)
    window_count = int(values.size)
    voided = int(np.count_nonzero(np.isnan(values)))
    candidates = np.flatnonzero(values >= level)
    if candidates.size == 0:
        raise ValueError(f"threshold {level!r} is reached by no complete {duration}-day window of the record.")

    events = _cluster_maxima(window_ends[candidates], values[candidates], separation)
    event_steps = window_ends[candidates][events]
    event_values = values[candidates][events]
    dates = ticks_to_datetime64(record.calendar_ticks[event_steps])
    years = water_years(dates, start_month=start_month)
    if limit is not None:
        keep = _top_per_year(years, event_values, limit)
        event_steps, event_values, dates, years = event_steps[keep], event_values[keep], dates[keep], years[keep]

    months = dates.astype("datetime64[M]").astype(np.int64) % _MONTHS
    counts = np.bincount(months, minlength=_MONTHS).astype(np.int64)
    pmf, cdf = _month_distribution(counts)
    return FloodSeasonality(
        event_dates=_frozen(dates), event_values=_frozen(event_values), event_water_years=_frozen(years),
        month_counts=_frozen(counts), pmf=_frozen(pmf), cdf=_frozen(cdf), duration_days=duration, threshold=level,
        min_separation_days=separation, max_events_per_year=limit, water_year_start_month=start_month,
        window_count=window_count, voided_window_count=voided, record_id=record.record_id, series=name,
        units=record.units[name])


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


def _trailing_means(record: RecordSeries, name: str, duration: int) -> tuple[np.ndarray, np.ndarray]:
    """Return the trailing means of every full window (NaN where a day is missing) and each window's last step."""
    from pynumerics.timeseries import TimeSeries  # noqa: PLC0415  (starts the .NET runtime on first use)

    flows = TimeSeries(record[name], interval="OneDay", dates=record.dates)
    means = flows.moving_average(duration)
    window_ends = np.arange(duration - 1, record.length, dtype=np.int64)
    if not np.array_equal(means.ticks, datetime64_to_ticks(record.dates[window_ends])):
        raise RuntimeError("The moving average's dates do not match the record's window ends.")
    return np.asarray(means.values, dtype=np.float64), window_ends


def _cluster_maxima(steps: np.ndarray, values: np.ndarray, separation: int) -> np.ndarray:
    """Return the index of each cluster's maximum (the earlier on a tie); members closer than ``separation`` chain."""
    breaks = np.flatnonzero(np.diff(steps) >= separation) + 1
    starts = np.concatenate(([0], breaks))
    ends = np.concatenate((breaks, [steps.size]))
    return np.array([start + int(np.argmax(values[start:end])) for start, end in zip(starts, ends, strict=True)],
                    dtype=np.int64)


def _top_per_year(years: np.ndarray, values: np.ndarray, limit: int) -> np.ndarray:
    """Return the date-ordered indices of each year's ``limit`` largest events (the earlier on a tie)."""
    order = np.arange(years.size)
    ranked = np.lexsort((order, -values, years))
    keep = []
    current, kept = None, 0
    for index in ranked:
        if years[index] != current:
            current, kept = years[index], 0
        if kept < limit:
            keep.append(int(index))
            kept += 1
    return np.sort(np.asarray(keep, dtype=np.int64), kind="stable")
