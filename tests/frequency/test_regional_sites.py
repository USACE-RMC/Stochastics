"""``frequency.regional.annual_maxima_ndays``: n-day annual maxima of a daily gauge with a completeness rule."""

from __future__ import annotations

import dataclasses

import numpy as np
import pytest

from stochastics.frequency.regional import AnnualMaxima, annual_maxima_ndays
from stochastics.records import RecordSeries, datetime64_to_ticks

STATION = "USC00000001"


def gauge(start: str, end: str, planted: dict[str, float], missing: tuple[str, ...] = ()) -> RecordSeries:
    """A daily ``prcp`` record in mm, zero except the planted days, with the listed days missing."""
    days = np.arange(np.datetime64(start, "D"), np.datetime64(end, "D") + np.timedelta64(1, "D"))
    values = np.zeros(days.size)
    for day, depth in planted.items():
        values[int((np.datetime64(day, "D") - days[0]).astype(int))] = depth
    valid = np.ones(days.size, dtype=bool)
    for day in missing:
        position = int((np.datetime64(day, "D") - days[0]).astype(int))
        valid[position] = False
        values[position] = np.nan
    return RecordSeries(datetime64_to_ticks(days), 24.0, {"prcp": values}, {"prcp": "mm"}, valid={"prcp": valid},
                        time_basis="local", record_id=f"ghcn:{STATION}", sources={"station": STATION})


def missing_run(start: str, count: int) -> tuple[str, ...]:
    first = np.datetime64(start, "D")
    return tuple(str(first + np.timedelta64(offset, "D")) for offset in range(count))


def test_one_and_three_day_maxima_hand_values() -> None:
    # Arrange: two complete calendar years; the 31 December / 1 January pair straddles the year boundary.
    record = gauge("2000-01-01", "2001-12-31", {
        "2000-01-10": 5.0, "2000-01-11": 7.0, "2000-01-12": 4.0, "2000-06-01": 12.0, "2000-12-31": 10.0,
        "2001-01-01": 10.0, "2001-03-03": 9.0, "2001-03-05": 9.0})

    # Act
    one = annual_maxima_ndays(record, days=1, year="calendar")
    three = annual_maxima_ndays(record, days=3, year="calendar")

    # Assert: a window belongs to the year of its last day, so the 20 mm straddling window is 2001's.
    assert isinstance(one, AnnualMaxima)
    assert one.site == STATION and one.days == 1 and three.days == 3
    np.testing.assert_array_equal(one.years, [2000, 2001])
    np.testing.assert_array_equal(one.values, [12.0, 10.0])
    np.testing.assert_array_equal(three.years, [2000, 2001])
    np.testing.assert_allclose(three.values, [16.0, 20.0], rtol=1e-12, atol=0.0)
    assert one.skipped_years.size == 0 and three.skipped_years.size == 0
    with pytest.raises(dataclasses.FrozenInstanceError):
        one.days = 2  # type: ignore[misc]
    assert not one.values.flags.writeable and not one.years.flags.writeable


def test_incomplete_year_skipped_and_reported() -> None:
    # Arrange: 2001 misses 40 of 365 days (89.0 percent valid); the record starts on 1 July 1999.
    record = gauge("1999-07-01", "2002-12-31", {"1999-08-01": 50.0, "2000-04-01": 11.0, "2001-02-01": 99.0,
                                                "2002-05-01": 13.0}, missing=missing_run("2001-06-01", 40))

    # Act
    strict = annual_maxima_ndays(record, days=1, year="calendar")
    lenient = annual_maxima_ndays(record, days=1, year="calendar", min_complete_fraction=0.85)

    # Assert: incomplete years are reported, never filled; 1999 is half a year.
    np.testing.assert_array_equal(strict.years, [2000, 2002])
    np.testing.assert_array_equal(strict.values, [11.0, 13.0])
    np.testing.assert_array_equal(strict.skipped_years, [1999, 2001])
    np.testing.assert_array_equal(lenient.years, [2000, 2001, 2002])
    np.testing.assert_array_equal(lenient.values, [11.0, 99.0, 13.0])
    np.testing.assert_array_equal(lenient.skipped_years, [1999])


def test_window_spanning_gap_excluded() -> None:
    # Arrange: 12 January is missing between wet days; filling it with zero would give a 15 mm 3-day window.
    record = gauge("2000-01-01", "2000-12-31", {"2000-01-10": 5.0, "2000-01-11": 7.0, "2000-01-13": 8.0,
                                                "2000-01-14": 6.0}, missing=("2000-01-12",))

    # Act
    one = annual_maxima_ndays(record, days=1, year="calendar")
    two = annual_maxima_ndays(record, days=2, year="calendar")
    three = annual_maxima_ndays(record, days=3, year="calendar")

    # Assert: only the windows clear of the gap count (3-day: 13-15 January, 14 mm).
    np.testing.assert_array_equal(one.values, [8.0])
    np.testing.assert_allclose(two.values, [14.0], rtol=1e-12, atol=0.0)
    np.testing.assert_allclose(three.values, [14.0], rtol=1e-12, atol=0.0)


def test_sub_daily_refused() -> None:
    # Arrange
    record = gauge("2000-01-01", "2000-12-31", {"2000-03-01": 4.0})
    hourly = RecordSeries(record.calendar_ticks[0] + np.arange(48) * 36_000_000_000, 1.0, {"prcp": np.zeros(48)},
                          {"prcp": "mm"})

    # Act / Assert
    for days in (0.5, 0.25, 1 / 24):
        with pytest.raises(ValueError, match="GHCN-Daily"):
            annual_maxima_ndays(record, days=days)
    with pytest.raises(ValueError, match="whole number"):
        annual_maxima_ndays(record, days=1.5)
    with pytest.raises(ValueError, match="days"):
        annual_maxima_ndays(record, days=0)
    with pytest.raises(ValueError, match="days"):
        annual_maxima_ndays(record, days=366)
    with pytest.raises(TypeError, match="days"):
        annual_maxima_ndays(record, days=True)
    with pytest.raises(ValueError, match="daily"):
        annual_maxima_ndays(hourly, days=1)
    with pytest.raises(ValueError, match="year"):
        annual_maxima_ndays(record, days=1, year="fiscal")
    with pytest.raises(ValueError, match="min_complete_fraction"):
        annual_maxima_ndays(record, days=1, min_complete_fraction=0.0)
    with pytest.raises(ValueError, match="min_complete_fraction"):
        annual_maxima_ndays(record, days=1, min_complete_fraction=1.5)
    with pytest.raises(TypeError, match="series"):
        annual_maxima_ndays({"prcp": np.zeros(3)}, days=1)  # type: ignore[arg-type]


def test_water_vs_calendar_year() -> None:
    # Arrange: water years 2000 and 2001 exactly (1 October 1999 to 30 September 2001).
    record = gauge("1999-10-01", "2001-09-30", {"1999-11-15": 30.0, "2000-05-01": 20.0, "2000-11-01": 25.0,
                                                "2001-03-01": 15.0})

    # Act
    water = annual_maxima_ndays(record, days=1)
    calendar = annual_maxima_ndays(record, days=1, year="calendar")

    # Assert: a water year is named for the calendar year it ends in; the calendar ends are partial years.
    np.testing.assert_array_equal(water.years, [2000, 2001])
    np.testing.assert_array_equal(water.values, [30.0, 25.0])
    assert water.skipped_years.size == 0
    np.testing.assert_array_equal(calendar.years, [2000])
    np.testing.assert_array_equal(calendar.values, [25.0])
    np.testing.assert_array_equal(calendar.skipped_years, [1999, 2001])


def test_units_carried_and_fraction_type_checked() -> None:
    # Arrange
    record = gauge("2000-01-01", "2000-12-31", {"2000-03-01": 4.0})

    # Act
    maxima = annual_maxima_ndays(record, days=1, year="calendar")

    # Assert: the depth unit comes from the record; a non-numeric fraction is a type error.
    assert maxima.units == "mm"
    for bad in ("0.9", None, True):
        with pytest.raises(TypeError, match="min_complete_fraction"):
            annual_maxima_ndays(record, days=1, min_complete_fraction=bad)  # type: ignore[arg-type]


def test_straddling_window_voided_by_gap_in_previous_year() -> None:
    # Arrange: 31 December 2000 is missing, so every 3-day window ending on 1 or 2 January 2001 is void.
    record = gauge("2000-01-01", "2001-12-31", {"2000-12-30": 40.0, "2001-01-01": 30.0, "2001-01-02": 20.0,
                                                "2001-06-01": 5.0}, missing=("2000-12-31",))

    # Act
    three = annual_maxima_ndays(record, days=3, year="calendar")

    # Assert: 2001's largest complete window is 1-3 January (50 mm), not a sum across the gap.
    np.testing.assert_array_equal(three.years, [2000, 2001])
    np.testing.assert_allclose(three.values, [40.0, 50.0], rtol=1e-12, atol=0.0)
