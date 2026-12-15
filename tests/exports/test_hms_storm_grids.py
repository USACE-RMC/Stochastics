"""The storm grids hms-runner keeps: one precipitation and one temperature grid per storm, and the bias grid key.

hms-runner 6ebfd39 (``model/GridFileManager.java``) keeps, for the storm it runs, every grid that is neither
precipitation nor temperature, and the precipitation and temperature grids whose ``Grid:`` line contains the storm
name with every ``st`` upper-cased (``ComputeSimulationAllPlacementsAction.java:190``). Its meteorologic model must
hold exactly one gridded precipitation and one gridded temperature block (``model/MetFileManager.java``), so every
storm needs a temperature grid under its own name. The Duwamish model's normalized meteorologic model names a bias
grid in its precipitation block (``Bias Grid Name:``), which the runner keeps verbatim.
"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

import pytest

from stochastics.exports.hms_grid import runner_grid_name, storm_grid_records, write_grid_file
from stochastics.exports.hms_met import rewrite_met

FIXTURES = Path(__file__).parent / "fixtures" / "hms"
MODIFIED = datetime(2026, 10, 22, 9, 15, 0)
DUWAMISH_MET = "source/duwamish_SST_normalized.met"


def _text(relative: str) -> str:
    return (FIXTURES / relative).read_bytes().decode("utf-8")


def _runner_kept_blocks(text: str, storm_name: str) -> list[list[str]]:
    """hms-runner 6ebfd39 ``GridFileManager``: the blocks it keeps for one storm (its upper-cased ``ST`` name)."""
    blocks: list[list[str]] = []
    current: list[str] = []
    for line in text.replace("\r", "").split("\n"):
        if not current and not line:
            continue  # the blank line between blocks
        current.append(line)
        if "End:" in line:
            blocks.append(current)
            current = []
    kept = []
    for block in blocks:
        grid_type = next((line for line in block if "Grid Type: " in line), "")
        precipitation = "Precipitation" in grid_type and "-Normal" not in grid_type
        temperature = "Temperature" in grid_type
        name_line = next((line for line in block if line.startswith("Grid: ")), "")
        if (precipitation or temperature) and storm_name not in name_line:
            continue
        kept.append(block)
    return kept


def _pathnames(variable: str, count: int) -> list[str]:
    if variable == "precipitation":
        return [f"/SHG4K/T/PRECIPITATION/0{i + 1}JAN2000:0000/0{i + 1}JAN2000:0100/AORC/" for i in range(count)]
    return [f"/SHG4K/T/TEMPERATURE/0{i + 1}JAN2000:0100//AORC/" for i in range(count)]


# -- names -----------------------------------------------------------------------------------------------------------

def test_runner_grid_name_upper_cases_every_st_as_java_replace() -> None:
    assert runner_grid_name("19790222_72hr_st1_r001") == "19790222_72hr_ST1_r001"
    assert runner_grid_name("storm_st2") == "STorm_ST2"
    assert runner_grid_name("20151207_72hr_r001") == "20151207_72hr_r001"


# -- the composer ----------------------------------------------------------------------------------------------------

def test_storm_grid_records_pair_each_storm_with_its_temperature() -> None:
    # Arrange
    names = ["c00000_19790222", "c00001_19800101"]
    precipitation, temperature = _pathnames("precipitation", 2), _pathnames("temperature", 2)

    # Act
    records = storm_grid_records(names, precipitation_pathnames=precipitation, temperature_pathnames=temperature,
                                 storm_centers=[(1.5, 2.5), (3.0, 4.0)])

    # Assert: precipitation then temperature per storm, one name (hms-runner's form), one DSS file per storm.
    assert [(r.name, r.grid_type) for r in records] == [
        ("c00000_19790222", "Precipitation"), ("c00000_19790222", "Temperature"),
        ("c00001_19800101", "Precipitation"), ("c00001_19800101", "Temperature")]
    # hms-runner copies each storm's DSS file to data/<storm name>.dss: the grids name that copy.
    assert [r.dss_file_name for r in records] == (["data/c00000_19790222.dss"] * 2 + ["data/c00001_19800101.dss"] * 2)
    assert [r.dss_pathname for r in records] == [precipitation[0], temperature[0], precipitation[1], temperature[1]]
    assert (records[0].storm_center_x, records[0].storm_center_y) == (1.5, 2.5)
    assert records[1].storm_center_x is None and records[1].storm_center_y is None


def test_hms_runner_keeps_exactly_the_storms_two_grids() -> None:
    # Arrange: three storms in one Grid Manager file.
    names = ["e000001_19790222", "e000002_19790222", "e000003_19800101"]
    records = storm_grid_records(names, precipitation_pathnames=_pathnames("precipitation", 3),
                                 temperature_pathnames=_pathnames("temperature", 3),
                                 storm_centers=[(0.0, 0.0)] * 3)
    text = write_grid_file(records, manager_name="cat", modified=MODIFIED)

    # Act
    kept = _runner_kept_blocks(text, runner_grid_name(names[1]))

    # Assert: the manager block, then the storm's precipitation and temperature grids and nothing else.
    assert kept[0][0] == "Grid Manager: cat"
    grids = [(block[0], next(line for line in block if "Grid Type" in line).strip()) for block in kept
             if block and block[0].startswith("Grid: ")]
    assert grids == [("Grid: e000002_19790222", "Grid Type: Precipitation"),
                     ("Grid: e000002_19790222", "Grid Type: Temperature")]


def test_hms_runner_keeps_both_grids_in_the_hms_413_schema() -> None:
    # Arrange
    names = ["e000001_20151207"]
    records = storm_grid_records(names, precipitation_pathnames=_pathnames("precipitation", 1),
                                 temperature_pathnames=_pathnames("temperature", 1), storm_centers=[(0.0, 0.0)])
    text = write_grid_file(records, manager_name="Duwamish", modified=MODIFIED, schema="hms-4.13")

    # Act
    kept = _runner_kept_blocks(text, runner_grid_name(names[0]))

    # Assert
    assert sum(1 for block in kept if any("Grid Type: Precipitation" in line for line in block)) == 1
    assert sum(1 for block in kept if any("Grid Type: Temperature" in line for line in block)) == 1


def test_storm_grid_records_without_temperature_and_with_names_as_given() -> None:
    records = storm_grid_records(["a_st1"], precipitation_pathnames=_pathnames("precipitation", 1), storm_centers=[(0.0, 1.0)],
                                 name_form="as-given")
    assert [(r.name, r.grid_type, r.dss_file_name) for r in records] == [
        ("a_st1", "Precipitation", "data/a_st1.dss")]


@pytest.mark.parametrize("override", [
    {"precipitation_pathnames": []},
    {"temperature_pathnames": ["/A/B/TEMPERATURE/x//C/", "/A/B/TEMPERATURE/y//C/"]},
    {"dss_directory": ""},
    {"storm_centers": []},
    {"storm_centers": [(0.0,)]},
    {"name_form": "lower"},
])
def test_storm_grid_records_refusals(override: dict) -> None:
    arguments: dict = {"precipitation_pathnames": _pathnames("precipitation", 1),
                       "storm_centers": [(0.0, 1.0)]}
    arguments.update(override)
    with pytest.raises(ValueError):
        storm_grid_records(["a"], **arguments)


def test_storm_grid_records_refuse_names_hms_runner_would_confuse() -> None:
    # hms-runner keeps every grid whose name contains the storm name, so x_r001 would also take x_r0010's grids.
    with pytest.raises(ValueError, match="contains"):
        storm_grid_records(["e1_x", "e1_xy"], precipitation_pathnames=_pathnames("precipitation", 2), storm_centers=[(0.0, 0.0)] * 2)


def test_storm_grid_records_refuse_duplicate_names() -> None:
    with pytest.raises(ValueError, match="contains"):
        storm_grid_records(["a", "a"], precipitation_pathnames=_pathnames("precipitation", 2), storm_centers=[(0.0, 0.0)] * 2)


# -- the bias grid key of the meteorologic model ---------------------------------------------------------------------

def test_bias_grid_name_rewrites_only_its_line_and_keeps_crlf() -> None:
    # Arrange
    source = _text(DUWAMISH_MET)

    # Act
    rewritten = rewrite_met(source, bias_grid_name="AORC mean 72hr")

    # Assert: one line differs, and it is the bias grid line of the precipitation block.
    before, after = source.split("\r\n"), rewritten.split("\r\n")
    assert len(before) == len(after)
    changed = [(old, new) for old, new in zip(before, after, strict=True) if old != new]
    assert changed == [("     Bias Grid Name: A2 100yr 24hr fill", "     Bias Grid Name: AORC mean 72hr")]


def test_bias_grid_name_added_before_the_precipitation_block_end_when_missing() -> None:
    # Arrange: the same model without its bias grid line.
    original = _text(DUWAMISH_MET)
    source = original.replace("     Bias Grid Name: A2 100yr 24hr fill\r\n", "")
    assert source != original

    # Act
    rewritten = rewrite_met(source, bias_grid_name="AORC mean 72hr")

    # Assert: the line is back, last in the precipitation block, with the block's CRLF.
    assert rewritten == original.replace("A2 100yr 24hr fill", "AORC mean 72hr")


def test_bias_grid_name_is_a_single_line() -> None:
    with pytest.raises(ValueError, match="bias_grid_name"):
        rewrite_met(_text(DUWAMISH_MET), bias_grid_name="a\r\nb")


def test_unchanged_duwamish_rewrite_is_the_identity() -> None:
    source = _text(DUWAMISH_MET)
    assert rewrite_met(source) == source


def test_hms_runner_names_holding_st_are_refused() -> None:
    # hms-runner upper-cases "st" in its DSS copy and grid filter but not in the met: the storm would not match.
    with pytest.raises(ValueError, match="holds 'st'"):
        storm_grid_records(["20151207_72hr_st1_r001"], precipitation_pathnames=_pathnames("precipitation", 1),
                           storm_centers=[(0.0, 0.0)])
    records = storm_grid_records(["20151207_72hr_st1_r001"], precipitation_pathnames=_pathnames("precipitation", 1),
                                 storm_centers=[(0.0, 0.0)], name_form="as-given")
    assert records[0].name == "20151207_72hr_st1_r001"
