"""The NUREG/CR-7271 table, its JSON pin to the verification CSV, and the areal-reduction factors, tables and
sources (the configuration round trip is ``to_dict``)."""

from __future__ import annotations

import csv
import json
import math
from importlib.resources import files
from pathlib import Path

import numpy as np
import pytest
from pynumerics.distributions import Normal

from stochastics.frequency.arf_table import (
    SQUARE_KILOMETERS_PER_SQUARE_MILE,
    TABLE_NAMES,
    ArealReductionFactor,
    ArealReductionSource,
    areal_reduction_table,
    estimate_areal_reduction,
    estimate_factor,
)
from stochastics.frequency.enums import ExtrapolationSides, Huc2Region
from stochastics.frequency.tabular import UncertainPairedData

CSV_PATH = Path(__file__).resolve().parents[1] / "fixtures" / "inputs" / "frequency" / "nureg_cr7271_arf.csv"
"""The digitized NUREG/CR-7271 table (``nureg_cr7271_arf.csv``)."""

FAMILY_KEYS = {"average_ams_one_day": ("24", "avg_ams"), "ten_year_one_day": ("24", "10yr"),
               "hundred_year_one_day": ("24", "100yr"), "hundred_year_two_day": ("48", "100yr"),
               "hundred_year_three_day": ("72", "100yr")}


def factor(area: float, hours: float, region: Huc2Region | int | str, unit_system: str = "USCustomary") -> float:
    """Return the factor alone."""
    return estimate_factor(area, hours, region, unit_system)[0]


def test_json_table_is_pinned_to_the_csv() -> None:
    lines = [line for line in CSV_PATH.read_text(encoding="utf-8").splitlines() if line and not line.startswith("#")]
    rows = list(csv.DictReader(lines))
    assert len(rows) == 270
    table = areal_reduction_table()
    areas = table.areas_square_miles.tolist()
    seen = set()
    for row in rows:
        name = next(n for n, key in FAMILY_KEYS.items() if key == (row["duration_hours"], row["return_period"]))
        region, area = int(row["huc2_region"]) - 1, areas.index(float(row["area_mi2"]))
        assert table.table(name)[region, area] == float(row["arf"]), row
        seen.add((name, region, area))
    assert len(seen) == 270
    record = json.loads(files("stochastics.frequency").joinpath("data/nureg_cr7271_arf.json").read_text(
        encoding="utf-8"))
    assert record["contract"] == "stochastics.frequency.arf-table" and record["version"] == "1.0"
    assert [r["name"] for r in record["regions"]] == [member.name.title().replace("_", "") for member in Huc2Region]
    assert [r["code"] for r in record["regions"]] == [f"{i:02d}" for i in range(1, 19)]


def test_table_anchors_are_exact() -> None:
    assert factor(10000.0, 24.0, Huc2Region.NEW_ENGLAND) == pytest.approx(0.85, abs=1e-12)
    assert factor(400.0, 24.0, Huc2Region.TEXAS_GULF) == pytest.approx(0.69, abs=1e-12)
    assert factor(2000.0, 48.0, Huc2Region.LOWER_MISSISSIPPI) == pytest.approx(0.87, abs=1e-12)
    assert factor(400.0, 72.0, Huc2Region.CALIFORNIA) == pytest.approx(0.93, abs=1e-12)
    assert factor(10000.0, 24.0, Huc2Region.TEXAS_GULF) == pytest.approx(0.55, abs=1e-12)


def test_duration_mapping() -> None:
    one_day = factor(400.0, 24.0, Huc2Region.OHIO)
    three_day = factor(400.0, 72.0, Huc2Region.OHIO)
    assert factor(400.0, 6.0, Huc2Region.OHIO) == one_day == factor(400.0, 12.0, Huc2Region.OHIO)
    assert factor(400.0, 96.0, Huc2Region.OHIO) == three_day
    two_day = factor(400.0, 48.0, Huc2Region.OHIO)
    assert factor(400.0, 36.0, Huc2Region.OHIO) == pytest.approx((one_day + two_day) / 2.0, abs=1e-12)


def test_log_area_interpolation() -> None:
    assert factor(math.sqrt(400.0 * 2000.0), 24.0, Huc2Region.TEXAS_GULF) == pytest.approx((0.69 + 0.65) / 2.0, abs=1e-12)
    assert factor(math.sqrt(10.0 * 400.0), 24.0, Huc2Region.TEXAS_GULF) == pytest.approx((1.0 + 0.69) / 2.0, abs=1e-12)
    assert factor(10.0, 24.0, Huc2Region.TEXAS_GULF) == 1.0
    assert factor(5.0, 24.0, Huc2Region.TEXAS_GULF) == 1.0


def test_area_beyond_the_table_holds_with_a_warning() -> None:
    curve, warnings = estimate_areal_reduction(20000.0, Huc2Region.TEXAS_GULF, "USCustomary")
    assert curve.get_factor(24.0) == pytest.approx(0.55, abs=1e-12)
    assert curve.get_factor(72.0) == pytest.approx(0.61, abs=1e-12)
    assert len(warnings) == 1 and "largest" in warnings[0] and warnings[0].startswith("Warning:")
    assert estimate_areal_reduction(1000.0, Huc2Region.TEXAS_GULF, "USCustomary")[1] == ()


@pytest.mark.parametrize(("hours", "holds"), [(24.0, False), (72.0, False), (80.0, True), (96.0, True), (120.0, True)])
def test_hold_warning_only_beyond_three_days(hours: float, holds: bool) -> None:
    value, warnings = estimate_factor(1000.0, hours, Huc2Region.TEXAS_GULF, "USCustomary")
    curve, _ = estimate_areal_reduction(1000.0, Huc2Region.TEXAS_GULF, "USCustomary")
    assert value == curve.get_factor(hours)
    warned = any(w.startswith("Warning:") and "3-day" in w and "understates" in w for w in warnings)
    assert warned == holds


def test_curve_shape_is_valid() -> None:
    curve, _ = estimate_areal_reduction(1102.188, Huc2Region.LOWER_MISSISSIPPI, "USCustomary")
    assert curve.is_curve and curve.durations_hours.tolist() == [6.0, 12.0, 24.0, 48.0, 72.0, 96.0]
    assert curve.validate()[0]
    for region in Huc2Region:
        for area in (5.0, 50.0, 400.0, 1500.0, 10000.0, 50000.0):
            assert 0.0 < factor(area, 24.0, region) <= 1.0


def test_metric_areas_read_the_square_mile_tables() -> None:
    table = areal_reduction_table()
    at_largest = factor(10000.0 * SQUARE_KILOMETERS_PER_SQUARE_MILE, 24.0, Huc2Region.NEW_ENGLAND, "Metric")
    at_middle = factor(2000.0 * SQUARE_KILOMETERS_PER_SQUARE_MILE, 72.0, Huc2Region.CALIFORNIA, "Metric")
    assert at_largest == pytest.approx(table.hundred_year_one_day[0, 2], abs=1e-12)
    assert at_middle == pytest.approx(table.hundred_year_three_day[17, 1], abs=1e-12)


def test_regions_by_member_number_code_and_name_agree() -> None:
    values = {factor(1500.0, 48.0, region) for region in (Huc2Region.MISSOURI, 10, "10", "Missouri", "MISSOURI")}
    assert len(values) == 1


def test_invalid_inputs_raise() -> None:
    for area, region in ((0.0, Huc2Region.OHIO), (math.nan, Huc2Region.OHIO), (100.0, 0), (100.0, 19),
                         (100.0, "Atlantis")):
        with pytest.raises(ValueError):
            estimate_areal_reduction(area, region, "USCustomary")
    with pytest.raises(ValueError):
        estimate_factor(100.0, math.nan, Huc2Region.OHIO, "USCustomary")


def test_families_shape_range_and_area_monotonicity() -> None:
    table = areal_reduction_table()
    assert table.areas_square_miles.tolist() == [400.0, 2000.0, 10000.0]
    assert table.point_anchor_square_miles == 10.0
    for name in TABLE_NAMES:
        values = table.table(name)
        assert values.shape == (18, 3)
        assert np.all((values > 0.0) & (values < 1.0))
        assert np.all(np.diff(values, axis=1) <= 0.0)


def test_families_return_period_and_duration_monotonicity() -> None:
    table = areal_reduction_table()
    assert np.all(table.average_ams_one_day >= table.ten_year_one_day)
    assert np.all(table.ten_year_one_day >= table.hundred_year_one_day)
    assert np.all(table.hundred_year_one_day <= table.hundred_year_two_day)
    assert np.all(table.hundred_year_two_day <= table.hundred_year_three_day)


def test_published_tables_cannot_be_written() -> None:
    table = areal_reduction_table()
    for name in ("areas_square_miles", *TABLE_NAMES):
        with pytest.raises(ValueError):
            getattr(table, name)[0] = 0.5
    with pytest.raises(ValueError):
        table.table("not_a_family")


def test_factor_in_both_forms() -> None:
    fixed = ArealReductionFactor(0.85)
    assert fixed.get_factor(6.0) == 0.85 == fixed.get_factor(240.0) and not fixed.is_curve
    curve = ArealReductionFactor(durations_hours=[6.0, 24.0, 72.0], factors=[0.70, 0.85, 0.95])
    assert curve.is_curve
    assert curve.get_factor(24.0) == pytest.approx(0.85, abs=1e-12)
    assert curve.get_factor(15.0) == pytest.approx(0.775, abs=1e-12)
    assert curve.get_factor(48.0) == pytest.approx(0.90, abs=1e-12)
    assert curve.get_factor(1.0) == pytest.approx(0.70, abs=1e-12)
    assert curve.get_factor(240.0) == pytest.approx(0.95, abs=1e-12)
    with pytest.raises(ValueError):
        curve.get_factor(0.0)
    with pytest.raises(ValueError):
        curve.get_factor(math.nan)
    with pytest.raises(RuntimeError):
        ArealReductionFactor().get_factor(24.0)
    extended = ArealReductionFactor(durations_hours=[6.0, 24.0], factors=[0.70, 0.85],
                                    extrapolation=ExtrapolationSides.BOTH)
    assert extended.get_factor(42.0) == pytest.approx(1.0, abs=1e-12)


def test_factor_validation_matrix() -> None:
    assert ArealReductionFactor(0.85).validate()[0]
    assert ArealReductionFactor(durations_hours=[6.0, 24.0], factors=[0.7, 0.9]).validate()[0]
    none_valid, none_messages = ArealReductionFactor().validate()
    assert not none_valid and any("must define a form" in m for m in none_messages)
    both = ArealReductionFactor(0.85)
    both.set_curve([6.0, 24.0], [0.7, 0.9])
    assert not both.validate()[0]
    assert not ArealReductionFactor(0.0).validate()[0]
    assert not ArealReductionFactor(math.inf).validate()[0]
    above_valid, above_messages = ArealReductionFactor(1.1).validate()
    assert above_valid and any(m.startswith("Warning:") for m in above_messages)
    for durations, values in (([24.0], [0.9]), ([24.0, 6.0], [0.9, 0.7]), ([6.0, 24.0], [0.7, 0.0])):
        assert not ArealReductionFactor(durations_hours=durations, factors=values).validate()[0]


def test_factor_round_trip_and_clone_independence() -> None:
    fixed = ArealReductionFactor(0.85)
    assert ArealReductionFactor.from_dict(fixed.to_dict()).to_dict() == fixed.to_dict()
    curve = ArealReductionFactor(durations_hours=[6.0, 24.0, 72.0], factors=[0.70, 0.85, 0.95])
    restored = ArealReductionFactor.from_dict(curve.to_dict())
    assert restored.is_curve and restored.get_factor(15.0) == curve.get_factor(15.0)
    assert restored.to_dict() == curve.to_dict()
    clone = curve.clone()
    clone.set_curve(None, None)
    clone.fixed_factor = 0.5
    assert curve.is_curve and curve.get_factor(24.0) == pytest.approx(0.85, abs=1e-12)


def make_source() -> ArealReductionSource:
    """Return an uncertain curve: durations 6, 24, 72 h with normal factors at 5 percent."""
    return ArealReductionSource(UncertainPairedData([6.0, 24.0, 72.0], [Normal(m, 0.05 * m) for m in (0.70, 0.85, 0.95)]))


def test_source_validation_matrix() -> None:
    assert make_source().validate()[0]
    valid, messages = ArealReductionSource().validate()
    assert not valid and any("at least two" in m for m in messages)


def test_source_realizations_are_co_monotonic() -> None:
    source = make_source()
    assert source.requires_percentiles
    with pytest.raises(RuntimeError):
        source.get_realization(0)
    source.assign_percentiles([0.1, 0.5, 0.9])
    with pytest.raises(RuntimeError):
        source.initialize(5, 7)
    source.initialize(3, 7)
    low, mid, high = (source.get_realization(i) for i in range(3))
    assert low is not mid and mid is not high
    for duration in (6.0, 24.0, 72.0):
        assert low.get_factor(duration) < mid.get_factor(duration) < high.get_factor(duration)
    assert mid.get_factor(24.0) == pytest.approx(0.85, abs=1e-9)
    with pytest.raises(IndexError):
        source.get_realization(3)
    with pytest.raises(ValueError):
        source.initialize(0, 7)
    invalid = ArealReductionSource()
    invalid.assign_percentiles([0.5])
    with pytest.raises(RuntimeError):
        invalid.initialize(1, 7)


def test_source_round_trip_and_clone_independence() -> None:
    source = make_source()
    restored = ArealReductionSource.from_dict(source.to_dict())
    clone = source.clone()
    for item in (source, restored):
        item.assign_percentiles([0.75])
        item.initialize(1, 7)
    assert restored.get_realization(0).get_factor(24.0) == source.get_realization(0).get_factor(24.0)
    assert restored.to_dict() == source.to_dict() and restored.to_dict()["type"] == "UncertainCurve"
    assert not clone.is_initialized
    clone.curve = None
    assert source.curve is not None


def test_initialize_refuses_a_realization_with_a_non_positive_or_infinite_factor() -> None:
    # Normal(0.7, 0.2) at percentile 1e-5 is 0.7 - 4.26 * 0.2 < 0; percentile 0 gives an infinite factor.
    for percentiles in ([0.5, 1e-5], [0.5, 0.0]):
        source = ArealReductionSource(UncertainPairedData([6.0, 72.0], [Normal(0.7, 0.2), Normal(0.9, 0.1)]))
        source.assign_percentiles(percentiles)
        with pytest.raises(ValueError, match="realization 1 .*finite and positive"):
            source.initialize(2, 7)


def test_a_realization_factor_above_one_is_kept_with_the_warning() -> None:
    # A factor above 1 is legal, as for the fixed form: the realization's validate warns.
    source = ArealReductionSource(UncertainPairedData([6.0, 72.0], [Normal(0.7, 0.2), Normal(0.9, 0.1)]))
    source.assign_percentiles([0.9999])
    source.initialize(1, 7)
    realization = source.get_realization(0)
    assert float(realization.factors.max()) > 1.0
    is_valid, messages = realization.validate()
    assert is_valid and any(m.startswith("Warning:") for m in messages)
