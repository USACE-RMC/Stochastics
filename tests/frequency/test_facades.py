"""Tests for the frequency facades over the duration and range rules."""
import pytest

from stochastics.frequency import critical_duration, validate_aep_range


def test_a_large_uploaded_boundary_suggests_72_hours_without_a_travel_time():
    """At 100 mi² or more the screening rule suggests 72 hours with no travel time."""
    result = critical_duration(1102.19, "us")
    assert result["duration_hours"] == 72.0
    assert result["rule"] == "large_basin_default"


def test_a_small_boundary_needs_a_travel_time():
    """Below 100 mi² the suggestion needs a travel time; without one it says so."""
    result = critical_duration(50.0, "us")
    assert result["duration_hours"] is None
    assert result["rule"] == "travel_time_required"


def test_a_small_boundary_with_a_travel_time_uses_the_travel_rule():
    """With a travel time the rule picks the smallest listed duration at least 1.2× it."""
    result = critical_duration(50.0, "us", travel_hours=9.0)
    assert result["duration_hours"] == 12.0
    assert result["rule"] == "travel_time"


def test_metric_area_matches_the_us_area():
    """The rule reads the area in either unit system."""
    assert critical_duration(1102.19 * 2.589988110336, "si")["duration_hours"] == 72.0


def test_the_full_ladder_is_sufficient_and_a_short_table_says_which_end():
    """The range check reports each short end."""
    assert validate_aep_range([0.99, 0.5, 1e-8])["is_sufficient"] is True
    short = validate_aep_range([0.5, 0.1, 0.001])
    assert short["is_sufficient"] is False
    assert short["frequent_end_short"] and short["rare_end_short"]
    assert any("1E-08" in message or "1e-08" in message for message in short["messages"])


def test_critical_duration_refuses_an_unknown_unit_system_before_the_small_basin_return():
    """A misspelled unit system fails even where the travel-time rule would return early."""
    with pytest.raises(ValueError, match="unit_system"):
        critical_duration(50.0, "metric?")
