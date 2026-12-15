"""``records.water_years``: the one water-year rule of the package and of the predecessor package's gage readers."""

from __future__ import annotations

import datetime

import numpy as np
import pytest

from stochastics.records import water_years


@pytest.mark.parametrize(("date", "expected"), [
    ("2015-09-30", 2015), ("2015-10-01", 2016), ("2016-01-01", 2016), ("2015-12-31T23:00", 2016),
])
def test_water_year_starts_in_october_and_is_named_by_its_ending_year(date: str, expected: int) -> None:
    # Arrange / Act / Assert
    assert int(water_years(np.datetime64(date))) == expected


def test_water_years_with_a_january_start_are_calendar_years() -> None:
    # Arrange / Act / Assert
    assert water_years(["2015-12-31", "2016-01-01"], start_month=1).tolist() == [2015, 2016]


def test_water_years_read_every_date_kind_and_keep_the_shape() -> None:
    # Arrange
    times = np.array([["1969-10-01T00:00", "1969-09-30T23:59"], ["2000-02-29T12:00", "2000-06-01T00:00"]],
                     dtype="datetime64[us]")

    # Act
    years = water_years(times)

    # Assert
    assert years.dtype == np.int64 and years.tolist() == [[1970, 1969], [2000, 2000]]
    assert water_years([datetime.date(2001, 10, 1), datetime.datetime(2001, 9, 30, 6)]).tolist() == [2002, 2001]
    assert water_years(["2001-04-01"], start_month=4).tolist() == [2002]


@pytest.mark.parametrize("month", [0, 13, True])
def test_water_years_refuse_an_invalid_start_month(month: object) -> None:
    # Arrange / Act / Assert
    with pytest.raises(ValueError, match="start_month"):
        water_years(["2015-12-31"], start_month=month)  # type: ignore[arg-type]
