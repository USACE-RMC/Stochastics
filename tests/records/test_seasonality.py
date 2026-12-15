"""``records.seasonality.flood_seasonality``: windows, declustering, water-year caps and the month distribution."""

from __future__ import annotations

import numpy as np
import pytest

from stochastics.knowledge.sources import SeasonalitySource
from stochastics.records import RecordSeries, datetime64_to_ticks
from stochastics.records.seasonality import (
    FLOOD_SEASONALITY_CONTRACT,
    FLOOD_SEASONALITY_VERSION,
    FloodSeasonality,
    flood_seasonality,
)


def daily(start: str, values: np.ndarray, **kwargs) -> RecordSeries:
    days = np.datetime64(start, "D") + np.arange(len(values))
    return RecordSeries(datetime64_to_ticks(days), 24.0, {"flow": np.asarray(values, dtype=float)}, {"flow": "cfs"},
                        time_basis="local", record_id="gauge", **kwargs)


def index_of(start: str, date: str) -> int:
    return int((np.datetime64(date, "D") - np.datetime64(start, "D")).astype(int))


def plant(start: str, length: int, peaks: dict[str, float], base: float = 10.0) -> np.ndarray:
    values = np.full(length, base)
    for date, value in peaks.items():
        values[index_of(start, date)] = value
    return values


def event_days(result: FloodSeasonality) -> list[str]:
    return [str(date.astype("datetime64[D]")) for date in result.event_dates]


def test_planted_peaks_recovered() -> None:
    # Arrange: one-day peaks for D = 1, and a three-day triangle whose 3-day mean peaks the day after its crest.
    start = "2000-10-01"
    values = plant(start, 400, {"2000-11-15": 100.0, "2001-03-02": 80.0, "2001-06-20": 120.0})
    crest = index_of(start, "2001-08-10")
    values[crest - 1: crest + 2] = [40.0, 100.0, 40.0]
    record = daily(start, values)

    # Act
    one_day = flood_seasonality(record, duration_days=1, threshold=50.0, min_separation_days=7)
    three_day = flood_seasonality(record, duration_days=3, threshold=45.0, min_separation_days=7)

    # Assert
    assert event_days(one_day) == ["2000-11-15", "2001-03-02", "2001-06-20", "2001-08-10"]
    np.testing.assert_array_equal(one_day.event_values, [100.0, 80.0, 120.0, 100.0])
    np.testing.assert_array_equal(one_day.month_counts, [0, 0, 1, 0, 0, 1, 0, 1, 0, 0, 1, 0])
    assert event_days(three_day)[-1] == "2001-08-11"
    assert three_day.event_values[-1] == 60.0
    assert one_day.window_count == 400 and one_day.voided_window_count == 0
    assert three_day.window_count == 398


def test_record_end_peaks_kept() -> None:
    # Arrange: the highest values sit on the record's first and last days, each beside a smaller qualifying day.
    start = "2001-01-01"
    values = plant(start, 61, {"2001-01-01": 90.0, "2001-01-02": 70.0, "2001-03-01": 70.0, "2001-03-02": 95.0})
    record = daily(start, values)

    # Act
    result = flood_seasonality(record, duration_days=1, threshold=50.0, min_separation_days=5)

    # Assert
    assert event_days(result) == ["2001-01-01", "2001-03-02"]
    np.testing.assert_array_equal(result.event_values, [90.0, 95.0])


def test_declustering_chains_and_breaks_ties_to_the_earlier_date() -> None:
    # Arrange: candidates 3 days apart chain into one cluster under a 4-day separation; two equal maxima tie.
    start = "2001-01-01"
    values = plant(start, 40, {"2001-01-05": 60.0, "2001-01-08": 80.0, "2001-01-11": 80.0, "2001-01-20": 55.0})
    record = daily(start, values)

    # Act
    chained = flood_seasonality(record, duration_days=1, threshold=50.0, min_separation_days=4)
    split = flood_seasonality(record, duration_days=1, threshold=50.0, min_separation_days=3)

    # Assert
    assert event_days(chained) == ["2001-01-08", "2001-01-20"]
    assert event_days(split) == ["2001-01-05", "2001-01-08", "2001-01-11", "2001-01-20"]


def test_max_events_per_year_enforced() -> None:
    # Arrange: water year 2001 holds five separated clusters; water year 2002 holds one.
    start = "2000-10-01"
    peaks = {"2000-11-01": 50.0, "2001-01-01": 60.0, "2001-03-01": 70.0, "2001-05-01": 90.0, "2001-07-01": 80.0,
             "2002-02-01": 55.0}
    record = daily(start, plant(start, 730, peaks, base=1.0))

    # Act
    capped = flood_seasonality(record, duration_days=1, threshold=40.0, min_separation_days=10, max_events_per_year=2)
    uncapped = flood_seasonality(record, duration_days=1, threshold=40.0, min_separation_days=10)

    # Assert
    assert event_days(capped) == ["2001-05-01", "2001-07-01", "2002-02-01"]
    np.testing.assert_array_equal(capped.event_values, [90.0, 80.0, 55.0])
    assert int(capped.month_counts.sum()) == 3
    assert len(uncapped.event_dates) == 6


def test_max_events_per_year_ties_keep_the_earlier_date() -> None:
    # Arrange
    start = "2000-10-01"
    record = daily(start, plant(start, 365, {"2000-12-01": 70.0, "2001-02-01": 70.0, "2001-04-01": 60.0}, base=1.0))

    # Act
    result = flood_seasonality(record, duration_days=1, threshold=40.0, min_separation_days=10, max_events_per_year=1)

    # Assert
    assert event_days(result) == ["2000-12-01"]


def test_water_year_boundary() -> None:
    # Arrange: 30 September and 1 October events, unclustered (separation 0).
    start = "2001-09-01"
    record = daily(start, plant(start, 60, {"2001-09-30": 70.0, "2001-10-01": 80.0}, base=1.0))

    # Act
    water_years = flood_seasonality(record, duration_days=1, threshold=40.0, min_separation_days=0,
                                    max_events_per_year=1)
    calendar_years = flood_seasonality(record, duration_days=1, threshold=40.0, min_separation_days=0,
                                       max_events_per_year=1, water_year_start_month=1)

    # Assert
    assert event_days(water_years) == ["2001-09-30", "2001-10-01"]
    np.testing.assert_array_equal(water_years.event_water_years, [2001, 2002])
    assert event_days(calendar_years) == ["2001-10-01"]
    np.testing.assert_array_equal(calendar_years.event_water_years, [2001])


def test_nan_voids_windows() -> None:
    # Arrange: two high days around a missing day; a NaN-skipping mean would make the window a candidate.
    start = "2001-01-01"
    values = plant(start, 50, {"2001-01-10": 100.0, "2001-01-12": 100.0, "2001-02-10": 100.0}, base=0.0)
    values[index_of(start, "2001-02-11")] = 100.0
    values[index_of(start, "2001-02-12")] = 100.0
    values[index_of(start, "2001-01-11")] = np.nan
    record = daily(start, values)

    # Act
    result = flood_seasonality(record, duration_days=3, threshold=60.0, min_separation_days=3)

    # Assert
    assert event_days(result) == ["2001-02-12"]
    assert result.window_count == 48 and result.voided_window_count == 3


def test_cdf_ends_at_one_unrounded() -> None:
    # Arrange: seven events, three in January, two in April, two in July.
    start = "2001-01-01"
    peaks = {date: 90.0 for date in ("2001-01-03", "2001-01-15", "2001-01-28", "2001-04-05", "2001-04-25",
                                     "2001-07-04", "2001-07-24")}
    record = daily(start, plant(start, 300, peaks, base=1.0))

    # Act
    result = flood_seasonality(record, duration_days=1, threshold=50.0, min_separation_days=5)

    # Assert
    np.testing.assert_array_equal(result.month_counts, [3, 0, 0, 2, 0, 0, 2, 0, 0, 0, 0, 0])
    assert result.pmf[0] == 3 / 7 and result.pmf[3] == 2 / 7
    assert result.cdf[0] == 3 / 7 and result.cdf[3] == 5 / 7
    assert result.cdf[-1] == 1.0
    assert round(result.cdf[0], 3) != result.cdf[0]
    assert np.all(np.diff(result.cdf) >= 0.0)


def test_round_trip_and_seasonality_source() -> None:
    # Arrange
    start = "2000-10-01"
    record = daily(start, plant(start, 400, {"2000-11-15": 100.0, "2001-03-02": 80.0}))
    result = flood_seasonality(record, duration_days=2, threshold=40.0, min_separation_days=7, max_events_per_year=3)

    # Act
    payload = result.to_dict()
    restored = FloodSeasonality.from_dict(payload)
    source = result.seasonality_source()

    # Assert
    assert payload["contract"] == FLOOD_SEASONALITY_CONTRACT and payload["version"] == FLOOD_SEASONALITY_VERSION
    assert restored.to_dict() == payload
    np.testing.assert_array_equal(restored.event_dates, result.event_dates)
    assert isinstance(source, SeasonalitySource) and source.type == "WilsonScore"
    np.testing.assert_array_equal(source.month_counts, result.month_counts.astype(float))
    assert source.validate()[0]
    assert result.seasonality_source("Dirichlet").type == "Dirichlet"
    with pytest.raises(ValueError, match="contract"):
        FloodSeasonality.from_dict({**payload, "contract": "other"})
    with pytest.raises(ValueError, match="cdf"):
        FloodSeasonality.from_dict({**payload, "cdf": [0.5] * 12})


def test_refuses_bad_arguments() -> None:
    # Arrange
    record = daily("2001-01-01", plant("2001-01-01", 30, {"2001-01-10": 90.0}))
    hourly = RecordSeries(record.calendar_ticks[0] + np.arange(30) * 36_000_000_000, 1.0, {"flow": np.ones(30)}, {"flow": "cfs"})
    good = {"duration_days": 1, "threshold": 50.0, "min_separation_days": 2}

    # Act / Assert
    with pytest.raises(ValueError, match="duration_days"):
        flood_seasonality(record, **{**good, "duration_days": 0})
    with pytest.raises(ValueError, match="duration_days"):
        flood_seasonality(record, **{**good, "duration_days": 30})
    with pytest.raises(TypeError, match="duration_days"):
        flood_seasonality(record, **{**good, "duration_days": 1.5})
    with pytest.raises(ValueError, match="min_separation_days"):
        flood_seasonality(record, **{**good, "min_separation_days": -1})
    with pytest.raises(ValueError, match="water_year_start_month"):
        flood_seasonality(record, **good, water_year_start_month=13)
    with pytest.raises(ValueError, match="water_year_start_month"):
        flood_seasonality(record, **good, water_year_start_month=0)
    with pytest.raises(ValueError, match="max_events_per_year"):
        flood_seasonality(record, **good, max_events_per_year=0)
    with pytest.raises(ValueError, match="threshold"):
        flood_seasonality(record, **{**good, "threshold": float("nan")})
    with pytest.raises(ValueError, match="threshold"):
        flood_seasonality(record, **{**good, "threshold": 1000.0})
    with pytest.raises(TypeError, match="record"):
        flood_seasonality("not a record", **good)
    with pytest.raises(ValueError, match="step"):
        flood_seasonality(hourly, **good)
    with pytest.raises(ValueError, match="series"):
        flood_seasonality(record, **good, series="stage")
