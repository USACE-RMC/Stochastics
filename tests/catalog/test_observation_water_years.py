"""Water-year observation histories: years starting in any month (October by default for the dictionary surface)."""

from __future__ import annotations

from datetime import datetime

import numpy as np
import pytest

from stochastics.catalog.catalog import StormCatalog
from stochastics.catalog.observation import (
    CatalogObservationHistory,
    CatalogObservationYear,
    make_observation_history,
    observation_history_metadata,
    restore_observation_history,
)
from stochastics.catalog.storm import CatalogStorm
from stochastics.geometry import Grid


def _catalog(*starts: datetime, exposure: float = 3.0) -> StormCatalog:
    """One-cell, two-hour storms starting at the given instants."""
    grid = Grid(0.0, 0.0, 1.0, 1.0, rows=1, columns=1, crs="TEST")
    storms = [CatalogStorm(np.ones((2, 1, 1), dtype=np.float32), 0, 0, 1.0, start, 0, 0, 2.0, exposure) for start in starts]
    return StormCatalog(grid, storms, exposure, 1.0, 1.0)


def _year(value: int, coverage: str = "complete", start_month: int = 10, **window) -> CatalogObservationYear:
    return CatalogObservationYear(value, coverage, "archive-v1", "mask-v1", "audited", start_month=start_month, **window)


def test_a_water_year_runs_from_its_start_month_of_the_year_before() -> None:
    year = _year(2001)
    assert year.start_month == 10
    assert year.observed_start == datetime(2000, 10, 1) and year.observed_end_exclusive == datetime(2001, 10, 1)
    assert year.period_start == datetime(2000, 10, 1) and year.observed_fraction == 1.0
    with pytest.raises(ValueError, match="entire water year"):
        _year(2001, observed_start=datetime(2001, 1, 1), observed_end_exclusive=datetime(2002, 1, 1))
    calendar = _year(2001, start_month=1)
    assert calendar.observed_start == datetime(2001, 1, 1) and calendar.start_month == 1
    with pytest.raises(ValueError, match="start_month"):
        _year(2001, start_month=13)


def test_a_partial_year_carries_its_observed_fraction() -> None:
    # AORC's first water year: observed from 1 February 1979 to the end of September, 242 of 365 days.
    partial = _year(1979, "partial", observed_start=datetime(1979, 2, 1), observed_end_exclusive=datetime(1979, 10, 1))
    assert partial.observed_fraction == pytest.approx(242 / 365, rel=1e-15)
    with pytest.raises(ValueError, match="within its water year"):
        _year(1979, "partial", observed_start=datetime(1979, 2, 1), observed_end_exclusive=datetime(1979, 11, 1))


def test_storms_belong_to_the_water_year_they_start_in() -> None:
    catalog = _catalog(datetime(2000, 11, 5), datetime(2001, 3, 1), datetime(2001, 10, 2))
    history = CatalogObservationHistory(catalog, [_year(2001), _year(2002)])
    assert history.start_month == 10
    assert [history.year_of_ticks(s.storm_date_ticks) for s in catalog.storms] == [2001, 2001, 2002]
    # A storm crossing 1 October needs both water years.
    crossing = _catalog(datetime(2001, 9, 30, 23))
    with pytest.raises(ValueError, match="no declared observed year"):
        CatalogObservationHistory(crossing, [_year(2001)])
    assert CatalogObservationHistory(crossing, [_year(2001), _year(2002)]).complete_years == (2001, 2002)


def test_years_of_one_history_share_their_start_month() -> None:
    catalog = _catalog(datetime(2001, 3, 1))
    with pytest.raises(ValueError, match="start month"):
        CatalogObservationHistory(catalog, [_year(2001), _year(2002, start_month=1)])


def test_the_calendar_history_keeps_its_fingerprint_and_the_water_year_one_differs() -> None:
    catalog = _catalog(datetime(2001, 3, 1), datetime(2002, 3, 1))
    plain = CatalogObservationHistory(catalog, [CatalogObservationYear(y, "complete", "archive-v1", "mask-v1", "audited")
                                                for y in (2001, 2002)])
    explicit = CatalogObservationHistory(catalog, [_year(2001, start_month=1), _year(2002, start_month=1)])
    assert plain.fingerprint == explicit.fingerprint and plain.start_month == 1
    water = CatalogObservationHistory(catalog, [_year(2001), _year(2002)])
    assert water.fingerprint != plain.fingerprint
    assert "start_month" not in observation_history_metadata(plain)


def test_the_dictionary_surface_defaults_to_the_october_water_year_and_round_trips() -> None:
    catalog = _catalog(datetime(2000, 11, 5), datetime(2001, 3, 1))
    rows = [dict(year=2001, coverage="complete", source_identity="archive-v1", spatial_support_fingerprint="mask-v1",
                 validity_evidence="audited")]
    history = make_observation_history(catalog, rows)
    assert history.start_month == 10 and history.complete_years == (2001,)
    record = observation_history_metadata(history)
    assert record["start_month"] == 10
    assert restore_observation_history(catalog, record).fingerprint == history.fingerprint
    calendar = make_observation_history(_catalog(datetime(2001, 3, 1)), rows, start_month=1)
    assert calendar.start_month == 1
    # A record written before water years carries no start month and restores as the calendar history it was.
    old = observation_history_metadata(calendar)
    assert "start_month" not in old and restore_observation_history(_catalog(datetime(2001, 3, 1)), old).start_month == 1


def test_a_water_year_needs_its_first_month_in_the_calendar_range() -> None:
    # Water year 1 would start in October of year 0, before .NET's first instant.
    with pytest.raises(ValueError, match="^year: a year starting after January needs year 2 or later"):
        CatalogObservationYear(1, "complete", "s", "f", "v", start_month=10)
    assert CatalogObservationYear(2, "complete", "s", "f", "v", start_month=10).period_start == datetime(1, 10, 1)
    assert CatalogObservationYear(1, "complete", "s", "f", "v").year == 1
