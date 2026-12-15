"""The hydrograph preparation twin: interpolation, preparation, refusals and the summary."""

from __future__ import annotations

import math

import numpy as np
import pytest

from stochastics.hydrograph_preparation import (
    FlowSeries,
    HydrographEntry,
    flow_unit,
    interpolate_values,
    prepare_hydrograph_patterns,
    primary_source_units,
)
from stochastics.recipe import GridDeclaration

HOUR = 36_000_000_000


def test_interpolation_holds_the_ends_and_reads_missing_values_as_zero():
    series = FlowSeries(np.array([HOUR, 3 * HOUR]), np.array([2.0, math.nan]))
    assert interpolate_values(series, 0, 5, 1.0).tolist() == [2.0, 2.0, 1.0, 0.0, 0.0]
    assert interpolate_values(None, 0, 3, 1.0).tolist() == [0.0, 0.0, 0.0]
    assert interpolate_values(FlowSeries([0], [math.nan]), 0, 2, 1.0).tolist() == [0.0, 0.0]
    with pytest.raises(ValueError):
        interpolate_values(series, 0, -1, 1.0)


def test_series_validation():
    with pytest.raises(ValueError, match="strictly increasing"):
        FlowSeries([1, 1], [0.0, 1.0])
    with pytest.raises(ValueError, match="one length"):
        FlowSeries([1, 2], [0.0])
    with pytest.raises(ValueError, match="positive"):
        FlowSeries.regular(0, 0.0, [1.0])


def test_peak_window_ties_resolve_to_the_earliest_window():
    entry = HydrographEntry("tie", series=FlowSeries.regular(0, 1.0, [1.0, 1.0, 0.0, 1.0, 1.0]))
    prepared = prepare_hydrograph_patterns([entry], time_step_hours=1.0, window_steps=5, critical_duration_hours=2.0)
    assert prepared.peak_start_steps.tolist() == [0]
    assert prepared.peak_mean_flows.tolist() == [1.0]
    assert prepared.peak_volumes.tolist() == [2.0]
    assert prepared.scale_factor(0, 3.0) == 3.0


def test_window_entries_extract_from_the_default_or_their_own_base():
    record = FlowSeries.regular(0, 1.0, [0.0, 1.0, 5.0, 2.0, 0.0])
    own = FlowSeries.regular(0, 1.0, [9.0, 9.0, 9.0])
    entries = [HydrographEntry("default", window=(HOUR, 3 * HOUR)),
               HydrographEntry("own", window=(0, 2 * HOUR), base=own)]
    prepared = prepare_hydrograph_patterns(entries, time_step_hours=1.0, window_steps=4, critical_duration_hours=1.0,
                                           default_base=record)
    assert prepared.values.tolist() == [[1.0, 5.0, 2.0, 2.0], [9.0, 9.0, 9.0, 9.0]]
    with pytest.raises(ValueError, match="no base record"):
        prepare_hydrograph_patterns(entries[:1], time_step_hours=1.0, window_steps=4, critical_duration_hours=1.0)
    with pytest.raises(ValueError, match="no base-record samples"):
        prepare_hydrograph_patterns([HydrographEntry("late", window=(10 * HOUR, 12 * HOUR))], time_step_hours=1.0,
                                    window_steps=4, critical_duration_hours=1.0, default_base=record)



def test_window_entries_align_at_the_window_start_between_record_samples():
    # A window starting half an hour before a sample: the grid origin is the window start, and the leading partial
    # interval holds the first extracted sample (the start clamp).
    record = FlowSeries.regular(0, 1.0, [0.0, 2.0, 6.0, 4.0, 0.0])
    entry = HydrographEntry("late", window=(HOUR // 2, 3 * HOUR))
    prepared = prepare_hydrograph_patterns([entry], time_step_hours=0.5, window_steps=6, critical_duration_hours=0.5,
                                           default_base=record)
    assert prepared.values.tolist() == [[2.0, 2.0, 4.0, 6.0, 5.0, 4.0]]
    assert prepared.peak_start_steps.tolist() == [3]

@pytest.mark.parametrize(("kwargs", "match"), [
    ({"series": None}, "exactly one form"),
    ({"series": FlowSeries([], [])}, "no values"),
    ({"series": FlowSeries([0], [-1.0])}, "negative"),
    ({"weight": -1.0}, "weight"),
    ({"eligible_months": [False] * 12}, "eligible"),
    ({"base": FlowSeries([0], [1.0])}, "window entry"),
])
def test_entry_refusals(kwargs, match):
    arguments = {"name": "e", "series": FlowSeries([0], [1.0])}
    arguments.update(kwargs)
    with pytest.raises(ValueError, match=match):
        HydrographEntry(**arguments)


def test_window_must_end_after_it_starts():
    with pytest.raises(ValueError, match="end after"):
        HydrographEntry("w", window=(5, 5))


def test_preparation_refusals():
    zero = HydrographEntry("zero", series=FlowSeries.regular(0, 1.0, [0.0, 0.0]))
    with pytest.raises(ValueError, match="zero peak"):
        prepare_hydrograph_patterns([zero], time_step_hours=1.0, window_steps=2, critical_duration_hours=1.0)
    weightless = HydrographEntry("f", series=FlowSeries.regular(0, 1.0, [1.0]), weight=0.0)
    with pytest.raises(ValueError, match="positive sum"):
        prepare_hydrograph_patterns([weightless], time_step_hours=1.0, window_steps=2, critical_duration_hours=1.0)
    with pytest.raises(ValueError, match="integral multiple"):
        prepare_hydrograph_patterns([zero], time_step_hours=1.0, window_steps=2, critical_duration_hours=1.5)
    with pytest.raises(ValueError, match="exceed"):
        prepare_hydrograph_patterns([zero], time_step_hours=1.0, window_steps=2, critical_duration_hours=3.0)
    with pytest.raises(ValueError, match="at least one"):
        prepare_hydrograph_patterns([], time_step_hours=1.0, window_steps=2, critical_duration_hours=1.0)


def test_summary_rows_and_refusals():
    entries = [HydrographEntry("a", series=FlowSeries.regular(0, 1.0, [1.0, 3.0])),
               HydrographEntry("b", series=FlowSeries.regular(0, 1.0, [2.0]), weight=0.0)]
    prepared = prepare_hydrograph_patterns(entries, time_step_hours=1.0, window_steps=2, critical_duration_hours=1.0)
    grid = GridDeclaration(1.0, 2, 1.0, unit_system="Metric")
    single = prepare_hydrograph_patterns(entries[:1], time_step_hours=1.0, window_steps=2,
                                         critical_duration_hours=1.0).to_prepared(grid, primary_source_units("In"))
    # The zero-weight entry is prepared but never sampled: the summary leaves it out (its rows carry positive weights).
    assert prepared.unsampled == ("b",)
    assert prepared.to_prepared(grid, primary_source_units("In")).summary.content_sha256 == single.summary.content_sha256
    summary = single.summary
    assert summary["kind"].tolist() == ["hydrograph"]
    assert summary["value_unit"].tolist() == ["m3/s"]
    assert summary["peak_value"].tolist() == [3.0]
    assert summary["peak_start_step"].tolist() == [1]
    with pytest.raises(ValueError, match="critical duration"):
        prepared.to_prepared(GridDeclaration(1.0, 2, 2.0), primary_source_units("In"))
    with pytest.raises(ValueError):
        flow_unit("Imperial")
    with pytest.raises(ValueError):
        primary_source_units(" ")
    assert prepared.sample_index(1, 0.99) == 0
    with pytest.raises(ValueError):
        prepared.sample_index(13, 0.5)


# -- missing flows inside the span a run reads -----------------------------------------------------------------

def test_a_direct_series_with_a_missing_flow_is_refused():
    series = FlowSeries.regular(0, 1.0, [1.0, math.nan, 3.0])
    with pytest.raises(ValueError, match=r"direct series of 'gap' has a missing value \(NaN\) at "
                                         r"0001-01-01T01:00:00\.0000000; a missing flow would be read as zero"):
        HydrographEntry("gap", series=series)


def test_a_window_entry_refuses_a_missing_flow_inside_its_window_of_its_own_base():
    base = FlowSeries.regular(0, 1.0, [1.0, 2.0, math.nan, 4.0, 5.0])
    with pytest.raises(ValueError, match=r"base record of 'inside' has a missing value \(NaN\) at "
                                         r"0001-01-01T02:00:00\.0000000"):
        HydrographEntry("inside", window=(HOUR, 3 * HOUR), base=base)
    # The gap lies outside the window: the run never reads it.
    entry = HydrographEntry("outside", window=(3 * HOUR, 4 * HOUR), base=base)
    prepared = prepare_hydrograph_patterns([entry], time_step_hours=1.0, window_steps=2, critical_duration_hours=1.0)
    assert prepared.values.tolist() == [[4.0, 5.0]]


def test_a_window_entry_refuses_a_missing_flow_inside_its_window_of_the_default_base():
    record = FlowSeries.regular(0, 1.0, [math.nan, 2.0, 6.0, math.nan, 0.0])
    inside = HydrographEntry("inside", window=(2 * HOUR, 4 * HOUR))
    with pytest.raises(ValueError, match=r"default base record read by entry 'inside' has a missing value \(NaN\) "
                                         r"at 0001-01-01T03:00:00\.0000000"):
        prepare_hydrograph_patterns([inside], time_step_hours=1.0, window_steps=3, critical_duration_hours=1.0,
                                    default_base=record)
    # The window [1 h, 2 h] holds no gap; the bracketing samples are not read by an extraction.
    between = HydrographEntry("between", window=(HOUR, 2 * HOUR))
    prepared = prepare_hydrograph_patterns([between], time_step_hours=1.0, window_steps=2,
                                           critical_duration_hours=1.0, default_base=record)
    assert prepared.values.tolist() == [[2.0, 6.0]]


# -- window coverage -------------------------------------------------------------------------------------------

def test_a_pattern_longer_than_the_window_warns_of_its_dropped_ordinates():
    # Five ordinates at 0 .. 4 h on a four-step hourly window (step starts 0 .. 3 h): the 4 h ordinate is dropped.
    entry = HydrographEntry("long", series=FlowSeries.regular(0, 1.0, [1.0, 5.0, 3.0, 2.0, 1.0]))
    prepared = prepare_hydrograph_patterns([entry], time_step_hours=1.0, window_steps=4, critical_duration_hours=2.0)
    assert prepared.warnings == (
        "Warning: Hydrograph pattern entry 'long' runs past the 4-hour event window: 1 of its 5 ordinates lie at or "
        "after the window end and are dropped, and its peak critical-duration window is located on the retained "
        "part; lengthen the event window or trim the pattern.",)
    fits = prepare_hydrograph_patterns([entry], time_step_hours=1.0, window_steps=5, critical_duration_hours=2.0)
    assert fits.warnings == ()


def test_a_window_entry_is_measured_from_its_window_start():
    record = FlowSeries.regular(0, 1.0, [0.0, 2.0, 6.0, 4.0, 1.0, 0.0])
    entries = [HydrographEntry("", window=(HOUR, 4 * HOUR)), HydrographEntry("fits", window=(HOUR, 3 * HOUR))]
    prepared = prepare_hydrograph_patterns(entries, time_step_hours=1.0, window_steps=3, critical_duration_hours=1.0,
                                           default_base=record)
    # Entry 1 holds samples at 1 .. 4 h, offsets 0 .. 3 h from its window start; the 3 h offset is at the window end.
    assert len(prepared.warnings) == 1
    assert prepared.warnings[0].startswith("Warning: Hydrograph pattern entry 1 runs past the 3-hour event window: "
                                           "1 of its 4 ordinates")
