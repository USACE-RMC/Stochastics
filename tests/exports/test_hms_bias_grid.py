"""The HEC-HMS bias grid of the ``hec_hms`` normalization route, as a live hms-runner run applied it.

The run used the Duwamish model through hms-runner (HEC-HMS 4.13-beta.6, the tar's 7 December 2015 storm, a synthetic
bias GeoTIFF on the storm's 4-km grid, shifts of 0, 40 and 80 km). HEC-HMS scaled each moved cell by
``bias(destination) / bias(source)``, matching every sub-basin to 4.8e-7 in. The block was
``Precipitation-Normal`` / ``GeoTIFF`` / ``Filename``, and the met kept ``Bias Grid Name``, once its first line named
the project's met. No study bundle of the release uses this route: Stochastics scales the storms itself there.
"""

from __future__ import annotations

from datetime import date, datetime
from pathlib import Path

import pytest

from stochastics.exports.dss import catalog_storm_name
from stochastics.exports.hms_grid import (
    BIAS_GRID_TYPE,
    GEOTIFF_SOURCE,
    GridRecord,
    bias_grid_record,
    storm_grid_records,
    write_grid_file,
)
from stochastics.exports.hms_met import rewrite_met

FIXTURES = Path(__file__).parent / "fixtures" / "hms"
MODIFIED = datetime(2026, 11, 25, 12, 0, 0)
LIVE_BLOCK = ["Grid: A2 100yr 24hr fill", "     Grid Type: Precipitation-Normal",
              "     Last Modified Date: 25 November 2026", "     Last Modified Time: 12:00:00",
              "     Data Source Type: GeoTIFF", "     Filename: data\\bias.tif"]
"""The block the live run applied (stochastics-plugin ``c1742e9``, ``tools/hms-smoke/runner_events.py``), its ``End:`` excluded."""


def _records() -> list[GridRecord]:
    storm = storm_grid_records([catalog_storm_name(0, date(2015, 12, 7))],
                               precipitation_pathnames=["/SHG4K/D/PRECIPITATION/07DEC2015:0000/07DEC2015:0100/AORC/"],
                               temperature_pathnames=["/SHG4K/D/TEMPERATURE/07DEC2015:0100//AORC/"],
                               storm_centers=[(-1950000.0, 2926000.0)])
    return [*storm, bias_grid_record("A2 100yr 24hr fill", "data\\bias.tif")]


@pytest.mark.parametrize("schema", ["hms-4.11", "hms-4.13"])
def test_the_bias_grid_block_is_the_one_the_live_run_applied(schema: str) -> None:
    # Act
    text = write_grid_file(_records(), manager_name="Duwamish_SST", modified=MODIFIED, schema=schema)

    # Assert: the block's lines, in order, and the record's type and source.
    lines = text.replace("\r\n", "\n").split("\n")
    start = lines.index(LIVE_BLOCK[0])
    assert lines[start:start + len(LIVE_BLOCK)] == LIVE_BLOCK
    assert lines[start + len(LIVE_BLOCK)].rstrip() == "End:"
    record = bias_grid_record("b", "data\\b.tif")
    assert (record.grid_type, record.data_source_type, record.dss_pathname) == (BIAS_GRID_TYPE, GEOTIFF_SOURCE, None)


def test_hms_runner_keeps_the_bias_grid_beside_the_storms_grids() -> None:
    from exports.test_hms_storm_grids import _runner_kept_blocks

    text = write_grid_file(_records(), manager_name="Duwamish_SST", modified=MODIFIED, schema="hms-4.13")
    kept = _runner_kept_blocks(text, catalog_storm_name(0, date(2015, 12, 7)))
    assert any(block and block[0] == "Grid: A2 100yr 24hr fill" for block in kept)
    # Another storm's run keeps it too: a -Normal type passes the runner's storm filter.
    other = _runner_kept_blocks(text, "c99999_20000101")
    assert any(block and block[0] == "Grid: A2 100yr 24hr fill" for block in other)


def test_grid_record_sources_are_checked() -> None:
    with pytest.raises(ValueError, match="no DSS pathname"):
        GridRecord("b", BIAS_GRID_TYPE, "data\\b.tif", "/A/B/C///F/", data_source_type=GEOTIFF_SOURCE)
    with pytest.raises((TypeError, ValueError), match="dss_pathname"):
        GridRecord("p", "Precipitation", "data/p.dss", None)  # type: ignore[arg-type]


def test_the_met_is_renamed_to_the_projects_met() -> None:
    # The project's normalized met says "SST normalized"; HEC-HMS ran it only as "SST" (ERROR 20398 otherwise).
    source = (FIXTURES / "source" / "duwamish_SST_normalized.met").read_bytes().decode("utf-8")
    rewritten = rewrite_met(source, meteorology_name="SST")
    before, after = source.split("\r\n"), rewritten.split("\r\n")
    assert before[0] == "Meteorology: SST normalized" and after[0] == "Meteorology: SST"
    assert before[1:] == after[1:]
    with pytest.raises(ValueError, match="first line"):
        rewrite_met(source.split("\r\n", 1)[1], meteorology_name="SST")


def test_catalog_storm_names_hold_no_st_and_keep_apart_from_event_names() -> None:
    from stochastics.exports.dss import event_storm_name

    assert catalog_storm_name(12, date(2015, 12, 7)) == "c00012_20151207"
    assert catalog_storm_name(0, date(2015, 12, 7), width=3) == "c000_20151207"
    names = ([catalog_storm_name(index, date(2015, 12, 7)) for index in (0, 1, 10, 100)]
             + [event_storm_name(number, date(2015, 12, 7)) for number in (1, 10)])
    assert not any("st" in name for name in names)
    assert all(one == other or one not in other for one in names for other in names)
    with pytest.raises(ValueError):
        catalog_storm_name(-1, date(2015, 12, 7))
    with pytest.raises(ValueError):
        catalog_storm_name(100_000, date(2015, 12, 7))
