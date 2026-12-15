"""The critical-duration rule and its result."""

from __future__ import annotations

import dataclasses
import math

import pytest

from stochastics.frequency.duration import (
    DURATION_OPTIONS_HOURS,
    SMALL_BASIN_THRESHOLD_AREA_US,
    CriticalDurationResult,
    estimate_critical_duration,
)


def test_rule_matrix() -> None:
    for travel, expected in ((4.0, 6.0), (5.1, 12.0), (19.0, 24.0), (30.0, 48.0), (75.0, 96.0)):
        assert estimate_critical_duration(travel).duration_hours == expected
    inert = estimate_critical_duration(19.0, 3)
    assert inert.duration_hours == 24.0 and not inert.floored_at_multi_sub_basin_minimum
    floored = estimate_critical_duration(4.0, 3)
    assert floored.duration_hours == 24.0 and floored.floored_at_multi_sub_basin_minimum and floored.sub_basin_count == 3


def test_beyond_the_longest_option_caps_with_a_warning() -> None:
    result = estimate_critical_duration(90.0)
    assert result.duration_hours == 96.0 and result.capped_at_maximum
    assert len(result.warnings) == 1 and result.warnings[0].startswith("Warning:")
    assert result.warnings[0] == ("Warning: The required duration 108 h exceeds the longest screening option; the "
                                  "critical duration caps at 96 h.")


def test_exact_boundary_selects_the_boundary_option() -> None:
    result = estimate_critical_duration(20.0)
    assert result.duration_hours == 24.0 and not result.capped_at_maximum


def test_reports_the_rule_inputs() -> None:
    result = estimate_critical_duration(5.1, 2, 1.5)
    assert (result.longest_travel_time_hours, result.travel_time_multiplier) == (5.1, 1.5)
    assert result.required_hours == 5.1 * 1.5
    assert (result.sub_basin_count, result.duration_hours) == (2, 24.0)
    assert math.isnan(result.drainage_area) and math.isnan(result.small_basin_threshold_area)


def test_duration_options_are_the_published_immutable_set() -> None:
    assert DURATION_OPTIONS_HOURS == (6.0, 12.0, 24.0, 48.0, 72.0, 96.0)
    assert isinstance(DURATION_OPTIONS_HOURS, tuple)


def test_large_basins_default_to_72_hours() -> None:
    us = estimate_critical_duration(17.94, 1, drainage_area=1102.19, unit_system="USCustomary")
    si = estimate_critical_duration(17.94, 1, drainage_area=1102.19 * 2.589988110336, unit_system="Metric")
    assert us.duration_hours == 72.0 and us.large_basin_default_applied
    assert us.drainage_area == 1102.19 and us.small_basin_threshold_area == SMALL_BASIN_THRESHOLD_AREA_US
    assert si.duration_hours == 72.0
    assert si.small_basin_threshold_area == pytest.approx(100.0 * 2.589988110336, abs=1e-12)


def test_area_aware_small_basins_long_travel_and_override() -> None:
    small = estimate_critical_duration(3.0, 1, drainage_area=50.0)
    assert small.duration_hours == 6.0 and not small.large_basin_default_applied
    slow = estimate_critical_duration(70.0, 3, drainage_area=5000.0)
    assert slow.duration_hours == 96.0 and not slow.large_basin_default_applied
    overridden = estimate_critical_duration(10.0, 1, drainage_area=150.0, small_basin_threshold_area=200.0)
    assert overridden.duration_hours == 12.0 and overridden.small_basin_threshold_area == 200.0
    for area, threshold in ((0.0, None), (math.nan, None), (50.0, -1.0)):
        with pytest.raises(ValueError):
            estimate_critical_duration(10.0, 1, drainage_area=area, small_basin_threshold_area=threshold)


def test_zero_travel_time_selects_the_shortest() -> None:
    assert estimate_critical_duration(0.0).duration_hours == 6.0
    assert estimate_critical_duration(0.0, 2).duration_hours == 24.0


def test_invalid_inputs_raise() -> None:
    for arguments in ((-1.0,), (math.nan,), (math.inf,), (10.0, 0), (10.0, 1, 0.0), (10.0, 1, math.nan)):
        with pytest.raises(ValueError):
            estimate_critical_duration(*arguments)


def test_result_captures_members_round_trips_and_replaces() -> None:
    warnings = ["Warning: capped."]
    result = CriticalDurationResult(96.0, 108.0, 90.0, 1.2, 4, False, True, warnings)
    warnings.clear()
    assert (result.duration_hours, result.required_hours, result.longest_travel_time_hours) == (96.0, 108.0, 90.0)
    assert (result.travel_time_multiplier, result.sub_basin_count) == (1.2, 4)
    assert not result.floored_at_multi_sub_basin_minimum and result.capped_at_maximum and len(result.warnings) == 1
    restored = CriticalDurationResult.from_dict(result.to_dict())
    assert restored.to_dict() == result.to_dict()
    assert dataclasses.replace(result).warnings == result.warnings
