"""Mutated meteorologic models and control specifications against hms-mutator's own output.

hms-mutator rebuilds the whole ``.met`` and ``.control``; the rewriters here keep every untouched byte. The tests
check that the two agree on every changed line, and that the remaining differences are exactly the layout
changes hms-mutator makes (a blank line added before the precipitation block, a line break added at the end of
the control specification).
"""

from __future__ import annotations

import json
from datetime import datetime, timedelta
from pathlib import Path

import pytest

from stochastics.exports.hms_grid import grid_start_datetime, read_grid_events
from stochastics.exports.hms_met import read_control_start, rewrite_control, rewrite_met, time_shift_minutes

FIXTURES = Path(__file__).parent / "fixtures" / "hms"


def _text(relative: str) -> str:
    return (FIXTURES / relative).read_bytes().decode("utf-8")


@pytest.mark.parametrize(("job", "grid", "met", "control"), [
    ("source/hms-mutator-job.json", "reference/storm-cloud-catalog.grid", "reference/hms-mutator-SST.met",
     "reference/hms-mutator-event.control"),
    ("source/hms-mutator-job-precipitation-only.json", "source/catalog-precipitation-only.grid",
     "reference/hms-mutator-precipitation-only-SST.met", "reference/hms-mutator-precipitation-only-event.control"),
])
def test_rewrites_equal_hms_mutator_up_to_its_layout_changes(job: str, grid: str, met: str, control: str) -> None:
    # Arrange: the export's steps (select the event, shift the control start, compute the time shift).
    spec = json.loads(_text(job))
    event = read_grid_events(_text(grid))[spec["grid_event_index"] - 1]
    source_control = _text(spec["control_source"])
    start = read_control_start(source_control) + timedelta(hours=spec["control_hours_offset"])
    shift = time_shift_minutes(start, grid_start_datetime(event.start_text),
                               additional_minutes=spec["additional_minutes"])

    # Act
    new_control = rewrite_control(source_control, start=start)
    new_met = rewrite_met(_text(spec["met_source"]), precipitation_grid_name=event.name,
                          storm_center_x=float.fromhex(spec["storm_center_x"]),
                          storm_center_y=float.fromhex(spec["storm_center_y"]),
                          normalize_time_shift=spec["normalize"], time_shift_minutes=shift)

    # Assert
    at = new_met.index("Precip Method Parameters")
    assert (new_met[:at] + "\r\n" + new_met[at:]).encode() == (FIXTURES / met).read_bytes()
    assert (new_control + "\r\n").encode() == (FIXTURES / control).read_bytes()


def test_unchanged_rewrite_is_the_identity() -> None:
    # Arrange
    sources = [_text("source/CWMS_Grid_Rain.met"), _text("source/SST.met"),
               _text("source/SST.met").replace("\r\n", "\n")]

    # Act / Assert
    for source in sources:
        assert rewrite_met(source) == source
        assert rewrite_met(source, temperature_grid_name="x") == source
    control = _text("source/2007_Mar_Jul.control")
    assert rewrite_control(control, start=read_control_start(control)) != control  # 24:00 is written 00:00
    assert rewrite_control(control, start=datetime(2007, 3, 14, 12, 0)).replace(
        "Start Time: 12:00", "Start Time: 24:00") == control


def test_rewrite_changes_only_the_documented_lines_and_keeps_line_endings() -> None:
    # Arrange: the Trinity model has no storm centre and a NONE time-shift method, then an ET block.
    source = _text("source/CWMS_Grid_Rain.met")

    # Act
    result = rewrite_met(source, precipitation_grid_name="20150524_72hr_st1_r004", storm_center_x=1.5,
                         storm_center_y=-2.25, normalize_time_shift=False, time_shift_minutes=-60)

    # Assert
    expected = source.replace("Precip Grid Name: CWMS Grid Rain", "Precip Grid Name: 20150524_72hr_st1_r004").replace(
        "     Time Shift Method: NONE\r\nEnd:",
        "     Time Shift Method: SPECIFIED\r\n     Storm Center X-coordinate: 1.500000\r\n"
        "     Storm Center Y-coordinate: -2.250000\r\n     Time Shift: -60\r\nEnd:")
    assert result == expected


def test_lf_input_stays_lf() -> None:
    source = _text("source/SST.met").replace("\r\n", "\n")
    result = rewrite_met(source, normalize_time_shift=False, time_shift_minutes=5)
    assert "\r" not in result and "     Time Shift: 5\nEnd:" in result


TEMPERATURE_MET = ("Meteorology: m\r\nEnd:\r\n\r\nAir Temperature Method Parameters: Gridded Temperature\r\n"
                   "     Temperature Grid Name: a\r\n     Time Shift Method: NONE\r\nEnd:\r\n\r\n"
                   "Precip Method Parameters: Gridded Precipitation\r\n     Precip Grid Name: a\r\nEnd:\r\n")


def test_temperature_follows_precipitation_by_default() -> None:
    # Act
    result = rewrite_met(TEMPERATURE_MET, precipitation_grid_name="s", normalize_time_shift=False,
                         time_shift_minutes=-60)

    # Assert: one storm, one shift, in both blocks; the temperature block comes first and is edited in place.
    assert result == (
        "Meteorology: m\r\nEnd:\r\n\r\nAir Temperature Method Parameters: Gridded Temperature\r\n"
        "     Temperature Grid Name: s\r\n     Time Shift Method: SPECIFIED\r\n     Time Shift: -60\r\nEnd:\r\n\r\n"
        "Precip Method Parameters: Gridded Precipitation\r\n     Precip Grid Name: s\r\n"
        "     Time Shift: -60\r\n     Time Shift Method: SPECIFIED\r\nEnd:\r\n")


def test_temperature_left_alone_on_request_and_named_explicitly() -> None:
    fixed = rewrite_met(TEMPERATURE_MET, precipitation_grid_name="s", normalize_time_shift=True,
                        time_shift_minutes=5, shift_temperature=False)
    assert "Temperature Grid Name: a\r\n     Time Shift Method: NONE\r\n" in fixed
    named = rewrite_met(TEMPERATURE_MET, temperature_grid_name="b")
    assert named == TEMPERATURE_MET.replace("Temperature Grid Name: a", "Temperature Grid Name: b")


def test_storm_centre_text_is_go_percent_f() -> None:
    # Arrange: hms-mutator's own "%f" of the corpus.
    run = json.loads(_text("reference/hms-mutator-run.json"))
    source = _text("source/SST.met")

    # Act / Assert
    for hex_value, _, go_text in run["float_text_v_and_f"]:
        value = float.fromhex(hex_value)
        result = rewrite_met(source, storm_center_x=value, storm_center_y=0.0)
        assert f"Storm Center X-coordinate: {go_text}\r\n" in result


def test_time_shift_rounds_half_away_from_zero() -> None:
    base = datetime(2000, 1, 1)
    assert time_shift_minutes(base, base + timedelta(seconds=90)) == 2
    assert time_shift_minutes(base, base - timedelta(seconds=90)) == -2
    assert time_shift_minutes(base, base + timedelta(seconds=89)) == 1
    assert time_shift_minutes(base, base - timedelta(days=1), additional_minutes=15) == -1425


def test_control_window_with_an_end() -> None:
    control = _text("source/2007_Mar_Jul.control")
    result = rewrite_control(control, start=datetime(2015, 5, 24), end=datetime(2015, 5, 27, 0, 0))
    assert "     Start Date: 24 May 2015\r\n     Start Time: 00:00\r\n" in result
    assert "     End Date: 27 May 2015\r\n     End Time: 00:00\r\n" in result
    assert read_control_start(control) == datetime(2007, 3, 15)


def test_refusals() -> None:
    with pytest.raises(ValueError, match="no 'Precip Method Parameters:'"):
        rewrite_met("Meteorology: m\r\nEnd:\r\n")
    source = _text("source/SST.met")
    with pytest.raises(ValueError, match="both"):
        rewrite_met(source, storm_center_x=1.0)
    with pytest.raises(ValueError, match="time_shift_minutes"):
        rewrite_met(source, normalize_time_shift=True)
    with pytest.raises(ValueError, match="single line"):
        rewrite_met(source, precipitation_grid_name="a\nb")
    with pytest.raises(ValueError, match="precedes"):
        rewrite_control(_text("source/2007_Mar_Jul.control"), start=datetime(2001, 1, 2), end=datetime(2001, 1, 1))
    with pytest.raises(ValueError, match="no Start Date"):
        read_control_start("Control: c\r\nEnd:\r\n")


def test_control_end_is_the_start_plus_the_simulation_hours() -> None:
    from stochastics.exports.hms_met import control_end

    start = datetime(2015, 12, 31, 20)
    assert control_end(start, 6) == datetime(2016, 1, 1, 2) == start + timedelta(hours=6)
    assert control_end(start, 72) == start + timedelta(hours=72)
    for bad, error in ((0, ValueError), (-1, ValueError), (1.5, TypeError), (True, TypeError)):
        with pytest.raises(error, match="duration_hours"):
            control_end(start, bad)
    with pytest.raises(TypeError, match="start"):
        control_end("2015-12-31", 6)  # type: ignore[arg-type]
