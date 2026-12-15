"""The date-only state record of a dated basin-file index, and the draw that gives each event its date alone.

A HEC-HMS model hot-started from a period-of-record run holds one basin file per date. ``basin_state_record`` makes the
index's dates a state record (one record day per date), so ``add_initial_conditions(..., columns=())`` draws each event's
``resampled_date`` among them with the seasonal window of the options, and per synthetic year where the dates cover
complete water years, writing no state column: the exporter maps the date to its basin file.
"""

from __future__ import annotations

from datetime import date, datetime, timedelta

import numpy as np
import pytest

from apply.test_temperature_apply import World
from recipe.test_initial_conditions import _sst
from stochastics.identity import dotnet_ticks
from stochastics.recipe import RecipeValidationError
from stochastics.recipe.initial_conditions import (
    BASIN_STATE_COLUMN,
    add_initial_conditions,
    basin_state_record,
    record_water_years,
)
from stochastics.recipe.sst import lay_poisson_years

_TICKS_PER_DAY = 864_000_000_000


def _dates(ticks) -> list[date]:
    """The calendar date of each tick."""
    base = dotnet_ticks(datetime(1970, 1, 1))
    return [date(1970, 1, 1) + timedelta(days=int((t - base) // _TICKS_PER_DAY)) for t in np.asarray(ticks).tolist()]


@pytest.fixture(scope="module")
def world() -> World:
    """The two-storm fixture world (storms on 30 December and 28 February)."""
    return World()


def test_each_date_is_one_record_day():
    # Arrange
    dates = [date(2001, 11, 3), date(1996, 2, 7), datetime(2009, 1, 15, 6)]
    # Act
    record = basin_state_record(dates)
    # Assert
    assert _dates(record.calendar_ticks) == [date(1996, 2, 7), date(2001, 11, 3), date(2009, 1, 15)]
    assert record.values(BASIN_STATE_COLUMN).tolist() == [1.0, 0.0, 2.0]
    assert record.complete_days().all()


def test_a_daily_index_has_complete_water_years():
    # Act
    days = [date(1990, 10, 1) + timedelta(days=d) for d in range(3 * 365 + 1)]
    record = basin_state_record(days)
    # Assert
    assert record_water_years(record).tolist() == [1991, 1992, 1993]


@pytest.mark.parametrize("dates, message", [
    ([], "empty"),
    ([date(1996, 2, 7), date(1996, 2, 7)], "1996-02-07"),
    (["1996-02-07"], "Basin date 0"),
    ([(1996, 2)], "Basin date 0"),
])
def test_a_malformed_index_is_refused(dates, message):
    # Act / Assert
    with pytest.raises(ValueError, match=message):
        basin_state_record(dates)


def test_a_date_only_draw_writes_the_date_and_no_state_column(world):
    # Arrange: storm-month dates in several years, and others
    dates = [date(y, m, d) for y in (1991, 1994, 1999) for m, d in ((12, 20), (2, 25), (7, 4))]
    record = basin_state_record(dates)
    # Act
    warm = add_initial_conditions(_sst(world), world.catalog, record, mode="season", columns=())
    # Assert
    events = warm.events()
    assert BASIN_STATE_COLUMN not in events.names
    assert BASIN_STATE_COLUMN not in warm.manifest.to_json_bytes().decode("utf-8")
    storm_months = [world.catalog.storms[j].storm_date.month for j in np.asarray(events["storm_index"]).tolist()]
    drawn = _dates(events["resampled_date"])
    assert [d.month for d in drawn] == storm_months
    assert set(drawn) <= set(dates) and len(set(drawn)) > 2


def test_a_date_only_draw_per_synthetic_year_on_a_daily_index(world):
    # Arrange
    days = [date(1984, 10, 1) + timedelta(days=d) for d in range(10 * 365 + 2)]
    record = basin_state_record(days)
    laid = lay_poisson_years(_sst(world), arrival_rate=3.0, master_seed=5)
    # Act
    warm = add_initial_conditions(laid, world.catalog, record, mode="season", per_year=True, columns=())
    # Assert
    assert warm.manifest.configuration["event_dependence"]["per_year"]["stream"] == "EventDate.Year"
    assert np.all(np.asarray(warm.events()["resampled_date"]) >= 0)


def test_a_per_year_draw_on_scattered_dates_is_refused(world):
    # Arrange
    record = basin_state_record([date(1991, 12, 20), date(1994, 2, 25)])
    laid = lay_poisson_years(_sst(world), arrival_rate=3.0, master_seed=5)
    # Act / Assert
    with pytest.raises(RecipeValidationError, match="complete days"):
        add_initial_conditions(laid, world.catalog, record, mode="season", per_year=True, columns=())


def test_a_storm_month_without_a_date_is_refused(world):
    # Arrange: no February date
    record = basin_state_record([date(1991, 12, 20), date(1994, 12, 2)])
    # Act / Assert
    with pytest.raises(RecipeValidationError):
        add_initial_conditions(_sst(world), world.catalog, record, mode="season", columns=())
