"""``records.series.RecordSeries``: validation, calendars, exact aggregation, units, antecedent totals and chains."""

from __future__ import annotations

import numpy as np
import pytest

from stochastics.chains import DateIndexChainSampler, SeasonWindow
from stochastics.records import RecordSeries, datetime64_to_ticks, ticks_to_datetime64, unit_system

HOUR = 36_000_000_000
DAY = 24 * HOUR
JAN_2000 = 630822816000000000


def hourly(values: dict, start: int = JAN_2000, **kwargs) -> RecordSeries:
    n = len(next(iter(values.values())))
    units = kwargs.pop("units", {name: "mm" for name in values})
    return RecordSeries(start + np.arange(n) * HOUR, 1.0, values, units, **kwargs)


def test_record_masks_invalid_steps_and_holds_read_only_copies() -> None:
    # Arrange
    rain = np.array([1.0, np.nan, 3.0, 4.0])
    valid = np.array([True, False, True, False])

    # Act
    record = hourly({"rain": rain, "temp": np.array([5.0, 6.0, np.inf, 8.0])},
                    valid={"rain": valid}, units={"rain": "mm", "temp": "degC"}, record_id="site")
    rain[0] = 99.0

    # Assert
    assert record["rain"][0] == 1.0
    assert np.isnan(record["rain"][3])
    np.testing.assert_array_equal(record.valid["temp"], [True, True, False, True])
    np.testing.assert_array_equal(record.valid_mask(), [True, False, False, False])
    with pytest.raises(ValueError):
        record.values["rain"][0] = 0.0
    assert record.length == 4 and record.step_ticks == HOUR and "site" in repr(record)


@pytest.mark.parametrize(("kwargs", "match"), [
    ({"values": {}}, "non-empty mapping"),
    ({"units": {}}, "unit label"),
    ({"valid": {"rain": np.array([True, True, False])}}, "boolean array"),
    ({"valid": {"rain": np.array([True, True, True, True])}}, "finite at every valid"),
    ({"valid": {"other": np.ones(4, dtype=bool)}}, "values lacks"),
    ({"time_basis": "gmt"}, "time_basis"),
    ({"default_features": ["nope"]}, "default_features"),
    ({"calendar_ticks": JAN_2000 + np.array([0, 1, 3, 4]) * HOUR}, "advance by exactly"),
])
def test_record_refuses_invalid_arguments(kwargs: dict, match: str) -> None:
    # Arrange
    arguments = {"calendar_ticks": JAN_2000 + np.arange(4) * HOUR, "step_hours": 1.0,
                 "values": {"rain": np.array([1.0, 2.0, np.nan, 4.0])}, "units": {"rain": "mm"}}
    arguments.update(kwargs)

    # Act / Assert
    with pytest.raises(ValueError, match=match):
        RecordSeries(**arguments)


def test_tick_conversions_are_exact() -> None:
    # Arrange
    stamps = np.array(["2000-01-01T00", "1979-02-01T01", "2024-02-29T23"], dtype="datetime64[s]")

    # Act
    ticks = datetime64_to_ticks(stamps)

    # Assert
    assert ticks[0] == JAN_2000
    np.testing.assert_array_equal(ticks_to_datetime64(ticks), stamps)
    assert unit_system("Metric") == "si" and unit_system("US customary") == "us"
    with pytest.raises(ValueError):
        unit_system("imperial")


def test_daily_aggregation_sums_depths_and_averages_temperature_exactly() -> None:
    # Arrange: hours from 03:00 on 1 January through 02:00 on 4 January (partial days at both ends)
    n = 3 * 24
    start = JAN_2000 + 3 * HOUR
    rain = np.arange(n, dtype=np.float64) * 0.1
    temp = np.linspace(-5.0, 7.0, n)
    valid = np.ones(n, dtype=bool)
    valid[30] = False  # one missing hour on 2 January invalidates that day only

    # Act
    record = RecordSeries(start + np.arange(n) * HOUR, 1.0, {"rain": rain, "temp": temp},
                          {"rain": "mm", "temp": "degC"}, valid={"rain": valid, "temp": valid}).aggregate(24.0)

    # Assert: whole days 2 and 3 January only, hour 21 of the record is 2 January 00:00
    np.testing.assert_array_equal(record.calendar_ticks, JAN_2000 + np.array([1, 2]) * DAY)
    expected_sum = 0.0
    for value in rain[45:69]:
        expected_sum += value
    expected_mean = 0.0
    for value in temp[45:69]:
        expected_mean += value
    expected_mean /= 24
    assert np.isnan(record["rain"][0]) and not record.valid["rain"][0]
    assert record["rain"][1] == expected_sum
    assert record["temp"][1] == expected_mean
    assert record.step_hours == 24.0


def test_aggregation_matches_numerics_convert_time_interval_bit_for_bit() -> None:
    # Arrange
    from datetime import datetime

    from pynumerics.timeseries import TimeInterval, TimeSeries

    rng = np.random.default_rng(7)
    values = rng.gamma(0.3, 2.0, 24 * 40)
    series = TimeSeries(values, interval=TimeInterval.ONE_HOUR, start=datetime(2000, 1, 1))

    # Act
    ours_sum = hourly({"rain": values}).aggregate(24.0)["rain"]
    ours_mean = hourly({"flow": values}, units={"flow": "cfs"}).aggregate(24.0)["flow"]
    net_sum = series.convert_time_interval(TimeInterval.ONE_DAY, average=False)
    net_mean = series.convert_time_interval(TimeInterval.ONE_DAY, average=True)

    # Assert: the whole days agree bitwise, and Numerics emits no trailing empty block
    assert net_sum.count == ours_sum.size
    assert net_sum.values.tolist() == ours_sum.tolist()
    assert net_mean.values[:ours_mean.size].tolist() == ours_mean.tolist()


def test_aggregation_refuses_bad_steps_and_reductions() -> None:
    # Arrange
    record = hourly({"rain": np.ones(48)})

    # Act / Assert
    assert record.aggregate(1.0) is record
    with pytest.raises(ValueError, match="whole multiple"):
        record.aggregate(1.5)
    with pytest.raises(ValueError, match="'sum' or 'mean'"):
        record.aggregate(24.0, how={"rain": "max"})
    with pytest.raises(ValueError, match="no whole block"):
        hourly({"rain": np.ones(5)}, start=JAN_2000 + HOUR).aggregate(24.0)


def test_unit_conversion_is_exact_per_kind() -> None:
    # Arrange
    record = RecordSeries(JAN_2000 + np.arange(2) * DAY, 24.0,
                          {"rain": [25.4, 0.0], "temp": [0.0, 100.0], "flow": [1.0, 2.0], "stage": [0.3048, 1.0],
                           "other": [1.0, 2.0]},
                          {"rain": "mm", "temp": "degC", "flow": "cfs", "stage": "m", "other": "kPa"})

    # Act
    us = record.to_units("us")
    back = us.to_units("si")

    # Assert
    assert us.units == {"rain": "in", "temp": "degF", "flow": "cfs", "stage": "ft", "other": "kPa"}
    np.testing.assert_array_equal(us["rain"], [1.0, 0.0])
    np.testing.assert_array_equal(us["temp"], [32.0, 212.0])
    np.testing.assert_array_equal(us["stage"], [1.0, 1.0 / 0.3048])
    np.testing.assert_array_equal(back["flow"], [0.3048 ** 3, 2 * 0.3048 ** 3])
    np.testing.assert_allclose(back["temp"], record["temp"], atol=1e-13)


def test_antecedent_total_excludes_the_current_step_and_respects_gaps() -> None:
    # Arrange
    rain = np.array([1.0, 2.0, 4.0, 8.0, 16.0, 32.0])
    valid = np.array([True, True, True, False, True, True])
    record = RecordSeries(JAN_2000 + np.arange(6) * DAY, 24.0, {"rain": rain}, {"rain": "mm"}, valid={"rain": valid})

    # Act
    result = record.with_antecedent_total("rain", 2, as_feature=True)

    # Assert
    total = result["rain_antecedent_2"]
    np.testing.assert_array_equal(result.valid["rain_antecedent_2"], [False, False, True, True, False, False])
    np.testing.assert_array_equal(total[2:4], [3.0, 6.0])
    assert result.default_features == ("rain_antecedent_2",)
    with pytest.raises(ValueError):
        record.with_antecedent_total("rain", 0)


def test_chain_record_takes_default_features_and_the_conjunction_of_validity() -> None:
    # Arrange
    n = 10
    rain = np.arange(n, dtype=np.float64)
    temp = np.arange(n, dtype=np.float64) * 2
    flow = np.where(np.arange(n) == 4, np.nan, 1.0)
    record = RecordSeries(JAN_2000 + np.arange(n) * DAY, 24.0, {"rain": rain, "temp": temp, "flow": flow},
                          {"rain": "mm", "temp": "degC", "flow": "cfs"}, default_features=("rain", "temp"),
                          record_id="r")

    # Act
    chain_record = record.chain_record()
    rain_only = record.chain_record(features=(), names=["rain"])

    # Assert
    assert chain_record.feature_count == 2 and chain_record.record_id == "r"
    assert not chain_record.valid[4] and chain_record.valid.sum() == n - 1
    assert rain_only.feature_count == 0 and rain_only.valid.all()
    np.testing.assert_array_equal(chain_record.features[:, 1], temp)
    assert record.fingerprint() == RecordSeries(record.calendar_ticks, 24.0, record.values, record.units,
                                                default_features=("rain", "temp"), record_id="r").fingerprint()


def test_selection_renaming_shifting_windows_and_reindexing() -> None:
    # Arrange
    record = RecordSeries(JAN_2000 + np.arange(4) * DAY, 24.0, {"a": [1.0, 2.0, 3.0, 4.0], "b": [[1.0, 2.0]] * 4},
                          {"a": "mm", "b": "mm"}, columns={"b": ("x", "y")}, default_features=("a",))

    # Act
    selected = record.select("b")
    renamed = record.renamed({"a": "z"}, prefix="s/")
    shifted = record.shifted(-6)
    window = record.window(np.datetime64("2000-01-02"), np.datetime64("2000-01-04"))
    placed = record.reindex(JAN_2000 + np.arange(-1, 3) * DAY)

    # Assert
    assert selected.names == ("b",) and selected.default_features == () and selected.columns["b"] == ("x", "y")
    assert renamed.names == ("s/z", "s/b") and renamed.default_features == ("s/z",)
    assert shifted.time_basis == "local" and shifted.calendar_ticks[0] == JAN_2000 - 6 * HOUR
    np.testing.assert_array_equal(window["a"], [2.0, 3.0])
    assert not placed.valid["a"][0] and np.isnan(placed["a"][0])
    np.testing.assert_array_equal(placed["a"][1:], [1.0, 2.0, 3.0])
    with pytest.raises(ValueError, match="phase"):
        record.reindex(JAN_2000 + HOUR + np.arange(3) * DAY)


def test_gather_draws_every_series_by_one_chain() -> None:
    # Arrange
    n = 60
    record = RecordSeries(JAN_2000 + np.arange(n) * DAY, 24.0,
                          {"rain": np.arange(n, dtype=np.float64),
                           "sites": np.arange(2 * n, dtype=np.float64).reshape(n, 2)},
                          {"rain": "mm", "sites": "mm"}, default_features=("rain",))
    sampler = DateIndexChainSampler(record.chain_record(), SeasonWindow.none())

    # Act
    chain = sampler.block(int(record.calendar_ticks[0]), 20, 5, np.linspace(0.05, 0.95, 4))
    gathered = record.gather(chain)

    # Assert
    np.testing.assert_array_equal(gathered["rain"], chain.indices.astype(np.float64))
    np.testing.assert_array_equal(gathered["sites"], record["sites"][chain.indices])


def test_water_year_keys_reject_nat_and_fractional_months():
    from stochastics.records.series import water_years

    with pytest.raises(ValueError, match="NaT"):
        water_years(["NaT"])
    with pytest.raises(ValueError, match="start_month"):
        water_years(["2000-10-01"], start_month=10.1)
