"""Line positions hms-runner 6ebfd39 rewrites, confirmed on a live Duwamish run (HEC-HMS 4.13-beta.6).

hms-runner overwrites lines 0 and 1 of the grid file with ``Grid Manager: <model>`` and ``     Grid Manager: <model>``
(``ComputeSimulationAllPlacementsAction.java:257-293``), and sets the control's line 8 (the end date) from line 6
(the start date) by index before it exports excess precipitation (lines 426-438). So a grid file must hold the
repeated manager name on line 1, which the HEC-HMS 4.13 schema does, and a control specification must keep its start
and end dates at lines 6 and 8, which ``rewrite_control`` does because it only rewrites lines in place.
"""

from __future__ import annotations

from datetime import datetime

from stochastics.exports.hms_grid import storm_grid_records, write_grid_file
from stochastics.exports.hms_met import control_end, rewrite_control

MODIFIED = datetime(2026, 11, 25, 9, 30, 15)
DUWAMISH_CONTROL = ("Control: SST\r\n"
                    "     Last Modified Date: 12 June 2024\r\n"
                    "     Last Modified Time: 15:35:54\r\n"
                    "     Version: 4.12\r\n"
                    "     Time Zone ID: America/Los_Angeles\r\n"
                    "     Time Zone GMT Offset: -28800000\r\n"
                    "     Start Date: 7 December 2015\r\n"
                    "     Start Time: 01:00\r\n"
                    "     End Date: 21 December 2015\r\n"
                    "     End Time: 01:00\r\n"
                    "     Time Interval: 60\r\n"
                    "End:\r\n")
"""The Duwamish model's ``basinmodels/2024-08-05/0.control``, byte for byte."""


def _runner_grid_header(text: str, model: str) -> str:
    """hms-runner's rewrite of a grid file's first two lines."""
    lines = text.split("\n")
    ending = "\r" if lines[0].endswith("\r") else ""
    lines[0] = f"Grid Manager: {model}{ending}"
    lines[1] = f"     Grid Manager: {model}{ending}"
    return "\n".join(lines)


def _records() -> tuple:
    return storm_grid_records(["c00000_20151207"],
                              precipitation_pathnames=["/SHG4K/D/PRECIPITATION/07DEC2015:0000/07DEC2015:0100/AORC/"],
                              temperature_pathnames=["/SHG4K/D/TEMPERATURE/07DEC2015:0100//AORC/"],
                              storm_centers=[(-1950000.0, 2926000.0)])


def test_the_hms_413_grid_file_loses_nothing_to_the_runners_header_rewrite() -> None:
    # Arrange
    text = write_grid_file(_records(), manager_name="Duwamish_SST", modified=MODIFIED, schema="hms-4.13")

    # Act
    rewritten = _runner_grid_header(text, "Duwamish_SST")

    # Assert: line 1 already is the repeated manager name, so the runner changes nothing.
    assert rewritten == text


def test_the_hms_411_grid_file_loses_its_version_line_to_the_runner() -> None:
    # The storm-cloud schema puts Version on line 1, which the runner overwrites: use the 4.13 schema for hms-runner.
    text = write_grid_file(_records(), manager_name="Duwamish_SST", modified=MODIFIED, schema="hms-4.11")
    rewritten = _runner_grid_header(text, "Duwamish_SST")
    assert "Version: 4.11" in text and "Version: 4.11" not in rewritten


def test_rewrite_control_keeps_the_start_and_end_dates_at_lines_6_and_8() -> None:
    # Arrange
    start = datetime(2006, 11, 5, 1)

    # Act
    rewritten = rewrite_control(DUWAMISH_CONTROL, start=start, end=control_end(start, 336))

    # Assert: the lines hms-runner reads by index hold the new window; every other line is unchanged.
    lines, before = rewritten.split("\r\n"), DUWAMISH_CONTROL.split("\r\n")
    assert lines[6] == "     Start Date: 5 November 2006" and lines[7] == "     Start Time: 01:00"
    assert lines[8] == "     End Date: 19 November 2006" and lines[9] == "     End Time: 01:00"
    assert [k for k, (a, b) in enumerate(zip(before, lines, strict=True)) if a != b] == [6, 8]
