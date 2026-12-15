"""``records.pool_duration.pool_duration``: the change filter, the high-pool extension and the monthly percentiles."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest

from stochastics.records import RecordSeries, datetime64_to_ticks, read_nwis_daily
from stochastics.records.pool_duration import (
    DEFAULT_PROBABILITIES,
    POOL_DURATION_CONTRACT,
    POOL_DURATION_VERSION,
    PoolDuration,
    pool_duration,
)

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures" / "records"
START = "2001-01-01"


def daily(values: np.ndarray, start: str = START, **series: np.ndarray) -> RecordSeries:
    days = np.datetime64(start, "D") + np.arange(len(values))
    data = {"stage": np.asarray(values, dtype=float), **{key: np.asarray(v, dtype=float) for key, v in series.items()}}
    return RecordSeries(datetime64_to_ticks(days), 24.0, data, dict.fromkeys(data, "ft"), time_basis="local",
                        record_id="pool")


def day(offset: int, start: str = START) -> str:
    return str(np.datetime64(start, "D") + np.timedelta64(offset, "D"))


def excluded(result: PoolDuration) -> list[str]:
    return [str(date.astype("datetime64[D]")) for date in result.excluded_days]


def test_rise_and_fall_both_filtered() -> None:
    # Arrange: a two-day rise of +3 (back down on day 12) and a two-day drawdown of -3 (back up on day 62).
    values = np.full(400, 100.0)
    values[10:12] = 103.0
    values[60:62] = 97.0
    record = daily(values)

    # Act
    result = pool_duration(record, change_threshold=2.0, high_pool_days=0)

    # Assert: the rise, the drawdown and both returns are flagged; the held days in between are not.
    assert excluded(result) == [day(10), day(12), day(60), day(62)]


def test_whole_event_plus_high_pool_removed() -> None:
    # Arrange: a slow rise of 1.5 a day over days 20-24 (each above the threshold 1), a plateau, then a slow
    # recession of 0.5 a day (below the threshold); a second one-day jump two days before the record ends.
    values = np.full(400, 100.0)
    values[20:25] = 100.0 + 1.5 * np.arange(1, 6)
    values[25:35] = 107.5
    values[35:50] = 107.5 - 0.5 * np.arange(1, 16)
    values[398:] = 105.0
    record = daily(values)

    # Act
    result = pool_duration(record, change_threshold=1.0, high_pool_days=3)

    # Assert: the whole flagged run 20-24 and the three days after it; the last event's extension is clipped.
    assert excluded(result) == [day(offset) for offset in [*range(20, 28), 398, 399]]
    assert result.change_threshold == 1.0 and result.high_pool_days == 3
    january = 2 * 31 - 8  # the record holds two Januaries
    assert result.month_day_counts[0] == january


def test_monthly_quantiles_match_numpy_linear() -> None:
    # Arrange: three years of noisy stages, with one event to exclude.
    rng = np.random.default_rng(7)
    values = 500.0 + np.cumsum(rng.normal(0.0, 0.2, 3 * 365))
    values[200] += 10.0
    record = daily(values)
    probabilities = [0.0, 0.01, 0.25, 0.5, 0.9, 1.0]

    # Act
    result = pool_duration(record, change_threshold=2.0, high_pool_days=4, probabilities=probabilities)
    default = pool_duration(record, change_threshold=2.0, high_pool_days=4)

    # Assert
    dates = record.dates.astype("datetime64[D]")
    drop = np.isin(dates, result.excluded_days.astype("datetime64[D]"))
    assert drop.sum() == 6  # day 200 (the jump), day 201 (the return) and the four days after it
    months = dates.astype("datetime64[M]").astype(int) % 12
    for month in range(12):
        kept = values[(months == month) & ~drop]
        np.testing.assert_allclose(result.stages[month], np.percentile(kept, np.multiply(probabilities, 100.0),
                                                                      method="linear"), rtol=1e-13, atol=0.0)
        assert result.month_day_counts[month] == kept.size
    assert default.probabilities.size == 45
    assert default.probabilities[0] == 0.001 and default.probabilities[-1] == 0.999
    np.testing.assert_array_equal(default.probabilities, DEFAULT_PROBABILITIES)
    assert default.stages.shape == (12, 45)


def test_nwis_reservoir_parameter_parses() -> None:
    # Arrange / Act
    us = read_nwis_daily(FIXTURES / "nwis_dv_reservoir_62614.rdb", parameter="62614", units="us")
    si = read_nwis_daily(FIXTURES / "nwis_dv_reservoir_62614.rdb", parameter="62614")

    # Assert
    assert us.names == ("reservoir_elevation_ngvd29",)
    assert us.units["reservoir_elevation_ngvd29"] == "ft"
    np.testing.assert_array_equal(us["reservoir_elevation_ngvd29"][[0, 1, 3]], [915.32, 915.40, 915.71])
    assert np.isnan(us["reservoir_elevation_ngvd29"][2])
    assert si.units["reservoir_elevation_ngvd29"] == "m"
    assert si["reservoir_elevation_ngvd29"][0] == pytest.approx(915.32 * 0.3048, rel=1e-15)
    with pytest.raises(ValueError, match="62615"):
        read_nwis_daily(FIXTURES / "nwis_dv_reservoir_62614.rdb", parameter="62615")


def test_month_without_data_refused() -> None:
    # Arrange: January to November only.
    record = daily(np.full(334, 100.0))
    jump = np.full(365, 100.0)
    jump[31:59] = 100.0 + 5.0 * np.arange(1, 29)  # every February day is flagged
    flagged = daily(jump)

    # Act / Assert
    with pytest.raises(ValueError, match="month 12"):
        pool_duration(record, change_threshold=1.0, high_pool_days=0)
    with pytest.raises(ValueError, match="month 2"):
        pool_duration(flagged, change_threshold=1.0, high_pool_days=0)


def test_missing_days_never_filled_and_reported() -> None:
    # Arrange: a missing day after a rise; the day after the gap has no defined change.
    values = np.full(400, 100.0)
    values[5] = np.nan
    values[6] = 110.0
    values[100] = 104.0
    record = daily(values)

    # Act
    result = pool_duration(record, change_threshold=2.0, high_pool_days=0)

    # Assert: day 6 is unchecked (its change spans the gap), day 7 is flagged (the fall from 110).
    assert result.missing_day_count == 1
    assert result.unchecked_day_count == 1
    assert excluded(result) == [day(7), day(100), day(101)]
    assert result.month_day_counts[0] == 2 * 31 - 1 - 1  # two Januaries, less the missing and the excluded day


def test_quantile_interpolates_and_clamps() -> None:
    # Arrange
    record = daily(np.arange(365, dtype=float) % 10.0)
    result = pool_duration(record, change_threshold=100.0, high_pool_days=0, probabilities=[0.1, 0.5, 0.9])
    low, middle, high = result.stages[0]

    # Act
    values = result.quantile(1, [0.0, 0.1, 0.3, 0.5, 0.95, 1.0])

    # Assert
    np.testing.assert_allclose(values, [low, low, 0.5 * (low + middle), middle, high, high], rtol=1e-14)
    assert result.quantile(1, 0.5).shape == ()
    with pytest.raises(ValueError, match="month"):
        result.quantile(13, 0.5)
    with pytest.raises(ValueError, match="u"):
        result.quantile(1, [0.5, 1.5])


def test_round_trip_and_mismatch_refused() -> None:
    # Arrange
    values = np.full(400, 100.0)
    values[30:33] = 106.0
    result = pool_duration(daily(values), change_threshold=1.0, high_pool_days=2)

    # Act
    payload = result.to_dict()
    back = PoolDuration.from_dict(payload)

    # Assert
    assert payload["contract"] == POOL_DURATION_CONTRACT and payload["version"] == POOL_DURATION_VERSION
    assert back.to_dict() == payload
    with pytest.raises(ValueError, match="stages"):
        PoolDuration.from_dict(dict(payload, stages=[[2.0, 1.0] + row[2:] for row in payload["stages"]]))
    with pytest.raises(ValueError, match="probabilities"):
        PoolDuration.from_dict(dict(payload, probabilities=payload["probabilities"][::-1]))
    with pytest.raises(ValueError, match="month_day_counts"):
        PoolDuration.from_dict(dict(payload, month_day_counts=[0] * 12))
    with pytest.raises(ValueError, match="contract"):
        PoolDuration.from_dict(dict(payload, contract="other"))
    json.dumps(payload, allow_nan=False)


def test_infinite_threshold_written_as_null() -> None:
    # Arrange
    result = pool_duration(daily(np.arange(400, dtype=float)), change_threshold=math.inf, high_pool_days=0)

    # Act
    payload = result.to_dict()
    text = json.dumps(payload, allow_nan=False)
    back = PoolDuration.from_dict(json.loads(text))

    # Assert
    assert payload["change_threshold"] is None
    assert back.change_threshold == math.inf
    assert back.excluded_days.size == 0
    assert back.to_dict() == payload


@pytest.mark.parametrize(("field", "value"), [
    ("high_pool_days", 1.7), ("high_pool_days", "3"), ("missing_day_count", True), ("unchecked_day_count", 2.0),
    ("change_threshold", "1.0"), ("month_day_counts", [31.0] * 12), ("month_day_counts", "x" * 12)])
def test_from_dict_refuses_coerced_fields(field: str, value: object) -> None:
    # Arrange
    values = np.full(400, 100.0)
    payload = pool_duration(daily(values), change_threshold=1.0, high_pool_days=2).to_dict()

    # Act / Assert
    with pytest.raises(TypeError, match=field):
        PoolDuration.from_dict(dict(payload, **{field: value}))


def test_near_tie_stages_read_within_rounding() -> None:
    # Arrange: a record whose stored percentiles step down by one ulp (as another Type 7 implementation may
    # round them) still reads; a step down of many ulps is refused.
    values = np.full(400, 100.0)
    payload = pool_duration(daily(values), change_threshold=1.0, high_pool_days=0).to_dict()
    one_ulp = [[*row[:5], float(np.nextafter(row[5], -np.inf)), *row[6:]] for row in payload["stages"]]
    many = [[*row[:5], row[5] - 1e-9, *row[6:]] for row in payload["stages"]]

    # Act
    back = PoolDuration.from_dict(dict(payload, stages=one_ulp))

    # Assert
    assert back.stages[0, 5] < back.stages[0, 4]
    with pytest.raises(ValueError, match="stages"):
        PoolDuration.from_dict(dict(payload, stages=many))


def test_near_tie_sample_computes() -> None:
    # Arrange: stages one ulp apart, and values of mixed sign and magnitude where ``b - a`` rounds; Numerics
    # Type 7 (``a + w (b - a)``, ``w < 1``) stays non-decreasing, and the computed rows are not re-checked.
    rng = np.random.default_rng(11)
    base = 100.0 + np.repeat([0.0, np.spacing(100.0), 2 * np.spacing(100.0)], 134)[:400]
    mixed = rng.choice([-1e-3, 0.0, 1e-17, 700.0, 700.0 + np.spacing(700.0)], size=400)

    # Act
    tied = pool_duration(daily(base), change_threshold=1.0, high_pool_days=0)
    spread = pool_duration(daily(mixed), change_threshold=1e6, high_pool_days=0)

    # Assert
    assert np.all(np.diff(tied.stages, axis=1) >= 0.0)
    assert np.all(np.diff(spread.stages, axis=1) >= 0.0)


def test_arguments_validated() -> None:
    values = np.full(400, 100.0)
    record = daily(values)
    two = daily(values, other=values)
    with pytest.raises(TypeError, match="record"):
        pool_duration(values, change_threshold=1.0, high_pool_days=0)
    with pytest.raises(ValueError, match="change_threshold"):
        pool_duration(record, change_threshold=0.0, high_pool_days=0)
    with pytest.raises(ValueError, match="high_pool_days"):
        pool_duration(record, change_threshold=1.0, high_pool_days=-1)
    with pytest.raises(TypeError, match="high_pool_days"):
        pool_duration(record, change_threshold=1.0, high_pool_days=1.5)
    with pytest.raises(ValueError, match="probabilities"):
        pool_duration(record, change_threshold=1.0, high_pool_days=0, probabilities=[0.5, 0.2])
    with pytest.raises(ValueError, match="probabilities"):
        pool_duration(record, change_threshold=1.0, high_pool_days=0, probabilities=[0.5])
    with pytest.raises(ValueError, match="series"):
        pool_duration(two, change_threshold=1.0, high_pool_days=0)
    assert pool_duration(two, change_threshold=1.0, high_pool_days=0, series="other").series == "other"
    hourly = RecordSeries(datetime64_to_ticks(np.datetime64(START, "h") + np.arange(48)), 1.0,
                          {"stage": np.zeros(48)}, {"stage": "ft"}, time_basis="local")
    with pytest.raises(ValueError, match="daily"):
        pool_duration(hourly, change_threshold=1.0, high_pool_days=0)
