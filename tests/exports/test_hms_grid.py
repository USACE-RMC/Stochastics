"""The HEC-HMS Grid Manager writers against the reference writers' own output.

The references under ``fixtures/hms/reference`` were produced by running storm-cloud-plugin's ``build_grid_file``,
stormhub's ``build_lines`` and hms-mutator's ``hms/grid.go`` on the inputs under ``fixtures/hms/source``
(``fixtures/hms/README.md`` gives the commits and commands). The writers here must reproduce them byte for byte.
"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

import pytest

from stochastics.exports.hms_grid import (
    GridRecord,
    grid_start_datetime,
    hms_date_text,
    hms_time_text,
    java_double_text,
    read_grid_events,
    storm_center_from_lonlat,
    storm_file_name,
    write_event_grid,
    write_grid_file,
)

FIXTURES = Path(__file__).parent / "fixtures" / "hms"
MODIFIED = datetime(2026, 10, 22, 9, 15, 0)


def _text(relative: str) -> str:
    return (FIXTURES / relative).read_bytes().decode("utf-8")


def _storm_cloud_records(centres: list) -> list[GridRecord]:
    spec = json.loads(_text("source/grid-entries.json"))
    records = []
    for entry, centre in zip(spec["entries"], centres, strict=True):
        xy = (None, None) if centre is None else centre
        records.append(GridRecord(entry["name"], entry["grid_type"], entry["dss_filename"], entry["dss_pathname"],
                                  *xy))
    return records


def _reference_centres() -> list:
    run = json.loads(_text("reference/reference-run.json"))
    return [None if c is None else (float.fromhex(c["x_hex"]), float.fromhex(c["y_hex"]))
            for c in run["storm_cloud_centres"]]


def test_hms_411_schema_equals_storm_cloud_build_grid_file_byte_for_byte() -> None:
    # Arrange: the storm centres storm-cloud-plugin's own transformer produced.
    records = _storm_cloud_records(_reference_centres())

    # Act
    text = write_grid_file(records, manager_name="trinity-catalog", modified=MODIFIED)

    # Assert
    assert text.encode("utf-8") == (FIXTURES / "reference/storm-cloud-catalog.grid").read_bytes()


def test_storm_centres_agree_with_the_reference_projection() -> None:
    # Arrange
    spec = json.loads(_text("source/grid-entries.json"))

    # Act / Assert: PROJ releases and platforms differ in the last digits (see the README), never by 1e-6 ft.
    for entry, reference in zip(spec["entries"], _reference_centres(), strict=True):
        if entry["storm_center_lonlat"] is None:
            continue
        x, y = storm_center_from_lonlat(*entry["storm_center_lonlat"], unit="us-survey-foot")
        assert x == pytest.approx(reference[0], abs=1e-6)
        assert y == pytest.approx(reference[1], abs=1e-6)


def test_metre_unit_is_the_foot_projection_scaled_by_the_us_survey_foot() -> None:
    # Arrange / Act
    feet = storm_center_from_lonlat(-97.25, 33.05, unit="us-survey-foot")
    metres = storm_center_from_lonlat(-97.25, 33.05, unit="metre")

    # Assert
    assert metres[0] == pytest.approx(feet[0] * 1200.0 / 3937.0, abs=1e-6)
    assert metres[1] == pytest.approx(feet[1] * 1200.0 / 3937.0, abs=1e-6)


def test_hms_411_schema_equals_stormhub_build_lines_byte_for_byte() -> None:
    # Arrange: stormhub writes both grid types per storm, rank order, a backslash separator.
    metadata = json.loads(_text("source/stormhub-dss-metadata.json"))
    run = json.loads(_text("reference/reference-run.json"))
    centres = {item["file"]: (float(item["x"]), float(item["y"])) for item in run["stormhub_centres"]}
    records = []
    for dss_file, meta in sorted(metadata.items(), key=lambda item: int(item[1]["rank"].lstrip("r"))):
        for grid_type, pathname in (("Precipitation", meta["precip_pathname"]),
                                    ("Temperature", meta["temperature_pathname"])):
            records.append(GridRecord(dss_file.replace(".dss", ""), grid_type, f"data\\{dss_file}", pathname,
                                      *centres[dss_file]))

    # Act
    text = write_grid_file(records, manager_name="T Transpose", modified=datetime(2025, 5, 23, 16, 30, 15),
                           filepath_separator="\\")

    # Assert
    assert text.encode("utf-8") == (FIXTURES / "reference/stormhub-T_Transpose.grid").read_bytes()


def test_hms_413_schema_reproduces_the_trinity_grid_byte_for_byte() -> None:
    # Arrange: the Trinity River above Dallas model as HEC-HMS 4.13 saved it.
    record = GridRecord("CWMS Grid Rain", "Precipitation", "forecast.dss",
                        "/SHG/WGRFC/PRECIP/16APR2016:0100/16APR2016:0200/QPE/", 0.0, 0.0,
                        last_modified=datetime(2016, 4, 26, 15, 41, 21))

    # Act
    text = write_grid_file([record], manager_name="Trinity_River_Abv_Dallas", modified=MODIFIED, schema="hms-4.13",
                           filepath_separator="\\")

    # Assert
    assert text.encode("utf-8") == (FIXTURES / "source/Trinity_River_Abv_Dallas.grid").read_bytes()


def test_hms_413_schema_joins_blocks_with_one_blank_line_and_java_numbers() -> None:
    # Arrange
    records = [GridRecord("a", "Precipitation", "data/a.dss", "/A/B/PRECIPITATION/01JAN2000:0000/01JAN2000:0100/C/",
                          12345678.5, -0.0005),
               GridRecord("b", "Temperature", "data/b.dss", "/A/B/TEMPERATURE/01JAN2000:0100//C/")]

    # Act
    text = write_grid_file(records, manager_name="m", modified=MODIFIED, schema="hms-4.13", line_ending="\n")

    # Assert
    assert "\n     Storm Center X: 1.23456785E7\n     Storm Center Y: -5.0E-4\n" in text
    assert text.count("End: ") == 3 and "End: \n\nGrid: b\n     Grid: b\n" in text
    assert not text.endswith("\n")


@pytest.mark.parametrize(("value", "expected"), [
    (0.0, "0.0"), (-0.0, "-0.0"), (10.0, "10.0"), (0.001, "0.001"), (0.0009, "9.0E-4"), (1e7, "1.0E7"),
    (9999999.999, "9999999.999"), (-380608.057096264, "-380608.057096264"), (1.5e300, "1.5E300"),
    (123.456, "123.456"),
])
def test_java_double_text(value: float, expected: str) -> None:
    assert java_double_text(value) == expected


def test_dates_are_english_and_need_no_clock() -> None:
    # Arrange
    stamp = datetime(2026, 3, 5, 7, 8, 9)

    # Act / Assert
    assert hms_date_text(stamp) == "5 March 2026"
    assert hms_time_text(stamp) == "07:08:09"
    assert hms_time_text(stamp, seconds=False) == "07:08"
    with pytest.raises(TypeError):
        write_grid_file([], manager_name="m", modified="22 October 2026")  # type: ignore[arg-type]


def test_record_validation() -> None:
    with pytest.raises(ValueError, match="both"):
        GridRecord("a", "Precipitation", "a.dss", "/a/", 1.0, None)
    with pytest.raises(ValueError, match="single line"):
        GridRecord("a\nb", "Precipitation", "a.dss", "/a/")
    with pytest.raises(ValueError, match="finite"):
        GridRecord("a", "Precipitation", "a.dss", "/a/", float("nan"), 1.0)
    with pytest.raises(ValueError, match="schema"):
        write_grid_file([], manager_name="m", modified=MODIFIED, schema="hms-4.12")


# -- hms-mutator's per-event grid -----------------------------------------------------------------------------------

def test_read_grid_events_lists_precipitation_grids_with_centres() -> None:
    # Arrange
    text = _text("reference/storm-cloud-catalog.grid")

    # Act
    events = read_grid_events(text)

    # Assert: the grid without a storm centre is not an event.
    assert [(e.name, e.start_text) for e in events] == [
        ("19790222_72hr_st1_r001", "22FEB1979:0000"), ("19810612_72hr_st1_r002", "12JUN1981:0600"),
        ("20150524_72hr_st1_r004", "24MAY2015:0000")]
    assert (events[0].storm_center_x, events[0].storm_center_y) == (-380608.057096264, 3640534.9280850254)


def test_event_grid_equals_hms_mutator_on_a_precipitation_only_catalog() -> None:
    # Arrange
    text = _text("source/catalog-precipitation-only.grid")

    # Act
    event = write_event_grid(text, event_number=2)

    # Assert: hms-mutator itself, unchanged.
    assert event.encode("utf-8") == (FIXTURES / "reference/hms-mutator-precipitation-only-event.grid").read_bytes()


def test_event_grid_with_temperature_equals_hms_mutator_with_prefix_trims() -> None:
    # Arrange: hms-mutator's grid.go with strings.TrimLeft replaced by strings.TrimPrefix.
    text = _text("reference/storm-cloud-catalog.grid")

    # Act
    by_number = write_event_grid(text, event_number=3)
    by_name = write_event_grid(text, event_name="20150524_72hr_st1_r004")

    # Assert
    expected = (FIXTURES / "reference/hms-mutator-prefix-trim-event.grid").read_bytes()
    assert by_number.encode("utf-8") == expected
    assert by_name == by_number
    assert by_number.count("DSS File Name: data/Storm.dss") == 2


def test_event_grid_differs_from_unmodified_hms_mutator_only_in_temperature_grids() -> None:
    # Arrange: unmodified hms-mutator misreads "Temperature" and keeps every temperature grid unrenamed.
    ours = write_event_grid(_text("reference/storm-cloud-catalog.grid"), event_number=3)
    theirs = _text("reference/hms-mutator-event.grid")

    # Act
    blocks_ours = ours.split("\r\n\r\n")
    blocks_theirs = theirs.split("\r\n\r\n")

    # Assert: the same manager block and the same precipitation grid; only temperature handling differs.
    assert blocks_ours[0] == blocks_theirs[0]
    precipitation = blocks_theirs[-1]
    assert precipitation in ours
    assert all("Grid Type: Temperature" in block for block in blocks_theirs[1:-1])


def test_event_grid_refusals() -> None:
    text = _text("reference/storm-cloud-catalog.grid")
    with pytest.raises(ValueError, match="exactly one"):
        write_event_grid(text)
    with pytest.raises(ValueError, match="event_number"):
        write_event_grid(text, event_number=4)
    with pytest.raises(ValueError, match="named"):
        write_event_grid(text, event_name="19900503_72hr_st1_r003")
    with pytest.raises(ValueError, match="4.13"):
        write_event_grid(_text("source/Trinity_River_Abv_Dallas.grid"), event_number=1)
    with pytest.raises(ValueError, match="no grids"):
        read_grid_events("Grid Manager: m\nEnd:\n")


def test_grid_start_datetime() -> None:
    assert grid_start_datetime("24may2015:0130") == datetime(2015, 5, 24, 1, 30)
    assert grid_start_datetime("03MAR1979:2400") == datetime(1979, 3, 4)
    with pytest.raises(ValueError):
        grid_start_datetime("24XYZ2015:0000")


def test_storm_file_names_follow_storm_cloud() -> None:
    # storm-cloud-plugin's dss_filename: f"{date:%Y%m%d}_{duration}hr_st1_r{rank:03d}.dss".
    assert storm_file_name(datetime(1979, 2, 22, 6), 72, 1) == "19790222_72hr_st1_r001.dss"
    assert storm_file_name(datetime(2015, 5, 24), 48, 1234, storm_type=2) == "20150524_48hr_st2_r1234.dss"
    with pytest.raises(ValueError, match="rank"):
        storm_file_name(datetime(2015, 5, 24), 72, 0)


def test_event_grid_prefers_the_temperature_grid_of_the_same_name() -> None:
    # Arrange: two storms of one start date whose ranks share a prefix (r100, r1000), the shorter one first.
    names = ("19790222_72hr_st1_r100", "19790222_72hr_st1_r1000")
    records = []
    for name in names:
        records.append(GridRecord(name, "Precipitation", f"data/{name}.dss",
                                  f"/SHG4K/T/PRECIPITATION/22FEB1979:0000/22FEB1979:0100/{name}/", 1.0, 2.0))
    for name in names:
        records.append(GridRecord(name, "Temperature", f"data/{name}.dss",
                                  f"/SHG4K/T/TEMPERATURE/22FEB1979:0100//{name}/", 1.0, 2.0))
    text = write_grid_file(records, manager_name="m", modified=MODIFIED)

    # Act
    event = write_event_grid(text, event_name=names[1])

    # Assert: the r1000 temperature grid, not the r100 one that a substring match reaches first.
    assert f"/SHG4K/T/TEMPERATURE/22FEB1979:0100//{names[1]}/" in event
    assert f"/SHG4K/T/TEMPERATURE/22FEB1979:0100//{names[0]}/" not in event
