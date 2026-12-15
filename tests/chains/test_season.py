"""``chains.season``: the leap-free day of year, the month and day-of-year windows, and the season pools.

Pools are checked against a brute-force reading of equation 10.1 on calendars that cross the
December-January wrap and include leap days.
"""

from __future__ import annotations

from datetime import datetime, timedelta

import numpy as np
import pytest

from chains._records import daily_calendar, ticks
from stochastics.chains import ChainRecord, DateIndexChainSampler, SeasonWindow, day_of_year, month_of


def brute_doy(date: datetime) -> int:
    """Equation 10.1 by the standard library: the 2001 day of year of (month, min(day, d_max))."""
    day = min(date.day, 28) if date.month == 2 else date.day
    return datetime(2001, date.month, day).timetuple().tm_yday


def test_day_of_year_matches_the_calendar_rule_on_every_day_of_a_leap_cycle() -> None:
    # Arrange
    start = datetime(1999, 1, 1)
    dates = [start + timedelta(days=i) for i in range(4 * 366)]
    values = np.array([ticks(d.year, d.month, d.day) for d in dates])

    # Act
    doy = day_of_year(values)
    months = month_of(values)

    # Assert
    assert doy.tolist() == [brute_doy(d) for d in dates]
    assert months.tolist() == [d.month for d in dates]
    assert int(day_of_year([ticks(2000, 2, 29)])[0]) == int(day_of_year([ticks(2000, 2, 28)])[0]) == 59
    assert int(day_of_year([ticks(2000, 3, 1)])[0]) == 60
    assert int(day_of_year([ticks(2000, 12, 31)])[0]) == 365


def test_day_of_year_ignores_the_time_of_day() -> None:
    # Arrange / Act / Assert
    assert int(day_of_year([ticks(2003, 7, 4, hour=23)])[0]) == int(day_of_year([ticks(2003, 7, 4)])[0])


def test_window_validation_names_the_width() -> None:
    # Arrange / Act / Assert
    with pytest.raises(ValueError, match="width"):
        SeasonWindow.month(6)
    with pytest.raises(ValueError, match="width"):
        SeasonWindow.day_of_year(183)
    with pytest.raises(ValueError, match="kind"):
        SeasonWindow("season", 1)
    with pytest.raises(TypeError, match="width"):
        SeasonWindow.month(1.5)


@pytest.mark.parametrize("window", [SeasonWindow.day_of_year(15), SeasonWindow.day_of_year(0),
                                    SeasonWindow.day_of_year(182), SeasonWindow.month(0), SeasonWindow.month(1),
                                    SeasonWindow.month(5), SeasonWindow.none()])
def test_pools_equal_the_brute_force_season_rule(window: SeasonWindow) -> None:
    # Arrange: a leap-cycle daily record with a gap across New Year
    calendar = daily_calendar(1999, 4)
    valid = np.ones(calendar.size, dtype=bool)
    valid[360:372] = False
    record = ChainRecord(calendar, 24.0, valid=valid)
    sampler = DateIndexChainSampler(record, window)
    doy = day_of_year(calendar)
    months = month_of(calendar)

    for key in range(window.key_count):
        # Act
        pool = sampler.pool(key)

        # Assert
        if window.kind == "day_of_year":
            distance = np.abs(doy - 1 - key)
            member = np.minimum(distance, 365 - distance) <= window.width
        elif window.kind == "month":
            distance = np.abs(months - 1 - key)
            member = np.minimum(distance, 12 - distance) <= window.width
        else:
            member = np.ones(calendar.size, dtype=bool)
        expected = np.flatnonzero(member & valid)
        np.testing.assert_array_equal(pool, expected)


def test_block_pools_exclude_starts_whose_block_crosses_a_gap_or_the_end() -> None:
    # Arrange
    calendar = daily_calendar(2001, 2)
    valid = np.ones(calendar.size, dtype=bool)
    valid[100] = False
    sampler = DateIndexChainSampler(ChainRecord(calendar, 24.0, valid=valid), SeasonWindow.none())

    # Act
    pool = sampler.pool(0, min_run=5)

    # Assert
    excluded = set(range(96, 101)) | set(range(calendar.size - 4, calendar.size))
    assert set(pool.tolist()) == set(range(calendar.size)) - excluded


def test_the_day_of_year_window_wraps_the_year_end() -> None:
    # Arrange
    calendar = daily_calendar(2001, 3)
    sampler = DateIndexChainSampler(ChainRecord(calendar, 24.0), SeasonWindow.day_of_year(3))

    # Act: the pool of 1 January
    pool = sampler.pool(0)
    dates = {(datetime(1, 1, 1) + timedelta(days=int(calendar[i] // 864_000_000_000))).strftime("%m-%d")
             for i in pool}

    # Assert
    assert dates == {"12-29", "12-30", "12-31", "01-01", "01-02", "01-03", "01-04"}


def test_the_month_window_wraps_december_to_january() -> None:
    # Arrange
    calendar = daily_calendar(2001, 2)
    sampler = DateIndexChainSampler(ChainRecord(calendar, 24.0), SeasonWindow.month(1))

    # Act
    months = set(month_of(calendar[sampler.pool(0)]).tolist())

    # Assert
    assert months == {12, 1, 2}
