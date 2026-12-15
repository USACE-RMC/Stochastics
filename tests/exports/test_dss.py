"""Tests for the HEC-DSS writers: SHG storm grids against stormhub's own records, layouts, and gage series."""

from __future__ import annotations

import datetime
import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

pytest.importorskip("hecdss")

from hecdss import HecDss  # noqa: E402

from stochastics.gridded.conventions import SCALE_FACTOR  # noqa: E402
from stochastics.exports.dss import (  # noqa: E402
    DSS_UNDEFINED,
    LAYOUTS,
    SHG_WKT,
    ShgGrids,
    export_storm,
    gage_pathname,
    grid_pathname,
    grids_from_extracted_storm,
    storm_file_name,
    write_gage_series,
    write_grids,
)

FIXTURES = Path(__file__).resolve().parent / "fixtures" / "dss"
AREA_NAME = "Test Domain"
STARTS = {"storm-a": datetime.datetime(2015, 12, 31, 20), "storm-b": datetime.datetime(2015, 12, 31, 22)}
HEADER_FIELDS = ("type", "data_type", "lowerLeftCellX", "lowerLeftCellY", "numberOfCellsX", "numberOfCellsY",
                 "numberOfRanges", "srsDefinitionType", "timeZoneRawOffset", "isInterval", "isTimeStamped",
                 "dataUnits", "dataSource", "srsName", "srsDefinition", "timeZoneID", "cellSize",
                 "xCoordOfGridCellZero", "yCoordOfGridCellZero", "nullValue", "maxDataValue", "minDataValue",
                 "meanDataValue")


def _reference(name: str) -> tuple[list[dict[str, Any]], dict[str, np.ndarray]]:
    """Return the headers and binary32 cells of the records stormhub wrote for a storm, read back by hecdss 0.1.29."""
    headers = json.loads((FIXTURES / f"{name}-records.json").read_text(encoding="utf-8"))
    with np.load(FIXTURES / f"{name}-records.npz") as archive:
        cells = {key: archive[key] for key in archive.files}
    return headers, cells


def _stormhub_grids(name: str) -> tuple[ShgGrids, ShgGrids | None]:
    """Return the precipitation and temperature grids that stormhub handed to hecdss, as caller-supplied grids."""
    with np.load(FIXTURES / f"{name}-grids.npz") as archive:
        pathnames = [str(path) for path in archive["pathnames"]]
        lower_left_x, lower_left_y = (int(value) for value in archive["lower_left"])
        precipitation = np.stack([archive[f"record_{index}"] for index, path in enumerate(pathnames)
                                  if "/PRECIPITATION/" in path])
        kelvin = [archive[f"kelvin_{index}"] for index, path in enumerate(pathnames) if "/TEMPERATURE/" in path]
    start = STARTS[name]
    temperature = ShgGrids("temperature", start, np.stack(kelvin), lower_left_x, lower_left_y) if kelvin else None
    return ShgGrids("precipitation", start, precipitation, lower_left_x, lower_left_y), temperature


def _record(dss: HecDss, pathname: str) -> tuple[dict[str, Any], np.ndarray]:
    """Return the header fields and binary32 cells of one stored grid record."""
    grid = dss.get(pathname)
    assert grid is not None, pathname
    header: dict[str, Any] = {}
    for field in HEADER_FIELDS:
        value = getattr(grid, field)
        header[field] = value.item() if isinstance(value, np.generic) else value
    header["rangeLimitTable"] = [float(value) for value in grid.rangeLimitTable]
    header["numberEqualOrExceedingRangeLimit"] = [int(value) for value in grid.numberEqualOrExceedingRangeLimit]
    return header, np.asarray(grid.data, dtype=np.float32)


def _catalog(path: Path) -> list[str]:
    """Return the pathnames stored in a DSS file."""
    dss = HecDss(str(path))
    try:
        return sorted(str(entry) for entry in dss.get_catalog())
    finally:
        dss.close()


def _assert_records_equal(path: Path, name: str, count: int | None = None) -> None:
    """Assert that a file holds exactly stormhub's records of a storm: pathnames, every header field, cell bits."""
    headers, cells = _reference(name)
    if count is not None:
        headers = headers[:count]
    assert _catalog(path) == sorted(header["pathname"] for header in headers)
    dss = HecDss(str(path))
    try:
        for index, expected in enumerate(headers):
            header, data = _record(dss, expected["pathname"])
            assert header == {key: value for key, value in expected.items() if key != "pathname"}, expected["pathname"]
            assert np.array_equal(data.view(np.uint32), cells[f"record_{index}"].view(np.uint32)), expected["pathname"]
    finally:
        dss.close()


def test_contract_constants() -> None:
    """The export offers its layouts, the DSS undefined value, and stormhub's spatial reference text."""
    assert LAYOUTS == ("storm-cloud", "flat", "stormhub-tree")
    assert DSS_UNDEFINED == float(np.finfo(np.float32).min)
    headers, _ = _reference("storm-a")
    assert {header["srsDefinition"] for header in headers} == {SHG_WKT}


def test_shg_wkt_is_the_sampling_map_crs() -> None:
    """The records carry the same CRS text as the sampling maps that gather their cells."""
    pytest.importorskip("zstandard")
    from stochastics.gridded.mirror.extract import SHG_WKT as MIRROR_WKT

    assert SHG_WKT == MIRROR_WKT


def test_committed_files_hold_the_recorded_records() -> None:
    """The committed stormhub files, read with this environment's hecdss, hold the records read back at the source."""
    for name in STARTS:
        _assert_records_equal(FIXTURES / f"{name}.dss", name)


@pytest.mark.parametrize("name", ["storm-a"])
def test_writer_reproduces_stormhub_records_bit_for_bit(tmp_path: Path, name: str) -> None:
    """Precipitation and temperature records equal stormhub's: pathnames, header, statistics, and binary32 cells."""
    precipitation, temperature = _stormhub_grids(name)
    assert temperature is not None
    written = write_grids(tmp_path / "storm.dss", AREA_NAME, [precipitation, temperature])
    headers, _ = _reference(name)
    assert list(written) == [header["pathname"] for header in headers]
    _assert_records_equal(tmp_path / "storm.dss", name)


def test_stormhub_records_hold_undefined_cells_and_a_missing_patch() -> None:
    """The reference covers cells never observed and cells missing at a single stamp, stored as the DSS undefined value."""
    headers, cells = _reference("storm-a")
    first = cells["record_0"]
    undefined = first == np.float32(DSS_UNDEFINED)
    assert 0 < int(undefined.sum()) < first.size
    precipitation = np.stack([cells[f"record_{index}"] for index, header in enumerate(headers)
                              if "/PRECIPITATION/" in header["pathname"]]) == np.float32(DSS_UNDEFINED)
    assert (precipitation.any(axis=0) & ~precipitation.all(axis=0)).any()
    assert {header["dataUnits"] for header in headers} == {"MM", "DEG C"}


def test_a_grid_without_data_ends_the_stormhub_storm(tmp_path: Path) -> None:
    """stormhub stops at the first precipitation grid without data and writes no temperature; the writer refuses it."""
    outcome = json.loads((FIXTURES / "storm-b-outcome.json").read_text(encoding="utf-8"))
    assert outcome["returned"] is False
    headers, _ = _reference("storm-b")
    assert len(headers) == 5 and all("/PRECIPITATION/" in header["pathname"] for header in headers)
    precipitation, temperature = _stormhub_grids("storm-b")
    assert temperature is None and precipitation.steps == 6
    with pytest.raises(ValueError, match="holds no data"):
        write_grids(tmp_path / "refused.dss", AREA_NAME, [precipitation])
    assert not (tmp_path / "refused.dss").exists()
    kept = ShgGrids("precipitation", precipitation.window_start, precipitation.values[:5], precipitation.lower_left_x,
                    precipitation.lower_left_y)
    write_grids(tmp_path / "storm.dss", AREA_NAME, [kept])
    _assert_records_equal(tmp_path / "storm.dss", "storm-b")


def _extracted(grids: ShgGrids, depth_unit: str = "mm") -> Any:
    """Return the ``ExtractedStorm`` block that ``StormExtractor`` builds for stormhub's precipitation grids."""
    from stochastics.gridded.mirror.extract import ExtractedStorm

    missing = np.isnan(grids.values)
    millimetres = np.where(missing, 0.0, grids.values).astype(np.float32)
    depths = millimetres if depth_unit == "mm" else (millimetres.astype(np.float64) / 25.4).astype(np.float32)
    observed = ~missing.all(axis=0)
    return ExtractedStorm(start=np.datetime64(grids.window_start, "s"), depths=depths,
                          lower_left_x=grids.lower_left_x, lower_left_y=grids.lower_left_y, observed=observed,
                          fill_cells=int(missing.sum()), depth_unit=depth_unit,
                          missing_observed_values=int(missing[:, observed].sum()))


def test_extracted_storm_blocks_write_stormhub_records(tmp_path: Path) -> None:
    """A millimetre block from the archive mirror rebuilds stormhub's binary64 grids and writes its records."""
    pytest.importorskip("zstandard")
    precipitation, _ = _stormhub_grids("storm-b")
    kept = ShgGrids("precipitation", precipitation.window_start, precipitation.values[:5], precipitation.lower_left_x,
                    precipitation.lower_left_y)
    rebuilt = grids_from_extracted_storm(_extracted(kept))
    assert rebuilt.window_start == kept.window_start
    assert np.array_equal(rebuilt.values, kept.values, equal_nan=True)
    write_grids(tmp_path / "storm.dss", AREA_NAME, [rebuilt])
    _assert_records_equal(tmp_path / "storm.dss", "storm-b")


def test_extracted_storm_blocks_that_lose_information_are_refused() -> None:
    """Inch blocks, blocks with missing values in observed cells, and depths that are not counts are refused."""
    pytest.importorskip("zstandard")
    from stochastics.gridded.mirror.extract import ExtractedStorm

    precipitation, _ = _stormhub_grids("storm-a")
    with pytest.raises(ValueError, match="missing values in observed cells"):
        grids_from_extracted_storm(_extracted(precipitation))
    storm_b, _ = _stormhub_grids("storm-b")
    kept = ShgGrids("precipitation", storm_b.window_start, storm_b.values[:5], storm_b.lower_left_x,
                    storm_b.lower_left_y)
    with pytest.raises(ValueError, match="millimetres"):
        grids_from_extracted_storm(_extracted(kept, depth_unit="in"))
    block = _extracted(kept)
    depths = np.array(block.depths)
    depths[0, block.observed][0] = 0.0
    depths[0, 8, 8] = np.float32(0.15)
    altered = ExtractedStorm(start=block.start, depths=depths, lower_left_x=block.lower_left_x,
                             lower_left_y=block.lower_left_y, observed=block.observed, fill_cells=block.fill_cells,
                             depth_unit="mm")
    with pytest.raises(ValueError, match="integer count"):
        grids_from_extracted_storm(altered)
    with pytest.raises(TypeError, match="ExtractedStorm"):
        grids_from_extracted_storm(kept)
    assert float(np.float32(SCALE_FACTOR)) == SCALE_FACTOR


@pytest.mark.parametrize(("variable", "stamp", "expected"), [
    ("precipitation", datetime.datetime(2015, 12, 31, 21), "/SHG4K/AREA/PRECIPITATION/31DEC2015:2000/31DEC2015:2100/AORC/"),
    ("precipitation", datetime.datetime(2016, 1, 1, 0), "/SHG4K/AREA/PRECIPITATION/31DEC2015:2300/31DEC2015:2400/AORC/"),
    ("precipitation", np.datetime64("2016-03-01T00"), "/SHG4K/AREA/PRECIPITATION/29FEB2016:2300/29FEB2016:2400/AORC/"),
    ("precipitation", datetime.datetime(2016, 1, 1, 1), "/SHG4K/AREA/PRECIPITATION/01JAN2016:0000/01JAN2016:0100/AORC/"),
    ("temperature", datetime.datetime(2016, 1, 1, 0), "/SHG4K/AREA/TEMPERATURE/31DEC2015:2400//AORC/"),
    ("temperature", datetime.datetime(2016, 7, 4, 13), "/SHG4K/AREA/TEMPERATURE/04JUL2016:1300//AORC/"),
])
def test_grid_pathnames_follow_stormhub(variable: str, stamp: Any, expected: str) -> None:
    """Pathnames carry stormhub's parts, its ``2400`` midnight, and English upper-case months."""
    assert grid_pathname(variable, stamp, "area") == expected


def test_grid_pathnames_refuse_invalid_parts() -> None:
    """Unknown variables, partial hours, aware times, and slashes are refused."""
    stamp = datetime.datetime(2016, 1, 1, 1)
    with pytest.raises(ValueError, match="variable"):
        grid_pathname("wind", stamp, "area")
    with pytest.raises(ValueError, match="whole hour"):
        grid_pathname("precipitation", stamp.replace(minute=30), "area")
    with pytest.raises(ValueError, match="naive"):
        grid_pathname("precipitation", stamp.replace(tzinfo=datetime.timezone.utc), "area")
    with pytest.raises(ValueError, match="separator"):
        grid_pathname("precipitation", stamp, "a/b")
    with pytest.raises(ValueError, match="empty"):
        grid_pathname("precipitation", stamp, "")
    with pytest.raises(ValueError, match="cell_size_km"):
        grid_pathname("precipitation", stamp, "area", cell_size_km=0)


def test_shg_grids_validate_their_fields() -> None:
    """Grids hold a read-only binary64 copy and refuse bad shapes, infinities, and impossible values."""
    start = datetime.datetime(2016, 1, 1)
    values = np.ones((2, 3, 4), dtype=np.float32)
    grids = ShgGrids("precipitation", start, values, -2, 421)
    assert grids.values.dtype == np.float64 and not grids.values.flags.writeable
    assert (grids.steps, grids.rows, grids.columns, grids.units) == (2, 3, 4, "mm")
    assert grids.stamps == (datetime.datetime(2016, 1, 1, 1), datetime.datetime(2016, 1, 1, 2))
    assert ShgGrids("temperature", np.datetime64("2016-01-01T00"), values + 273.0, 0, 0).units == "K"
    for variable, bad, message in (("precipitation", np.ones((3, 4)), "shape"),
                                   ("precipitation", np.full((1, 2, 2), np.inf), "finite"),
                                   ("precipitation", -np.ones((1, 2, 2)), "negative"),
                                   ("temperature", np.zeros((1, 2, 2)), "kelvin"),
                                   ("wind", np.ones((1, 2, 2)), "variable")):
        with pytest.raises(ValueError, match=message):
            ShgGrids(variable, start, bad, 0, 0)
    with pytest.raises(ValueError, match="lower_left_x"):
        ShgGrids("precipitation", start, values, True, 0)


def test_write_grids_refuses_existing_files_and_wrong_items(tmp_path: Path) -> None:
    """An existing file needs ``append``; non-grid items and an empty list are refused."""
    precipitation, temperature = _stormhub_grids("storm-a")
    path = tmp_path / "storm.dss"
    write_grids(path, AREA_NAME, [precipitation])
    with pytest.raises(FileExistsError):
        write_grids(path, AREA_NAME, [temperature])
    write_grids(path, AREA_NAME, [temperature], append=True)
    _assert_records_equal(path, "storm-a")
    with pytest.raises(ValueError, match="at least one"):
        write_grids(tmp_path / "empty.dss", AREA_NAME, [])
    with pytest.raises(TypeError, match="ShgGrids"):
        write_grids(tmp_path / "wrong.dss", AREA_NAME, [precipitation.values])


def test_flat_layout(tmp_path: Path) -> None:
    """The flat layout writes ``<YYYYMMDD>.dss`` with precipitation then temperature, and takes no tree arguments."""
    precipitation, temperature = _stormhub_grids("storm-a")
    output = export_storm(tmp_path, layout="flat", area_name=AREA_NAME, precipitation=precipitation,
                          temperature=temperature)
    assert output == tmp_path / "20151231.dss" == tmp_path / storm_file_name(precipitation.window_start,
                                                                              layout="flat")
    _assert_records_equal(output, "storm-a")
    with pytest.raises(FileExistsError):
        export_storm(tmp_path, layout="flat", area_name=AREA_NAME, precipitation=precipitation)
    with pytest.raises(ValueError, match="takes no storm_number"):
        export_storm(tmp_path / "other", layout="flat", area_name=AREA_NAME, precipitation=precipitation,
                     storm_number=2)
    with pytest.raises(ValueError, match="takes no rank"):
        export_storm(tmp_path / "other", layout="flat", area_name=AREA_NAME, precipitation=precipitation, rank=1)
    with pytest.raises(ValueError, match="layout"):
        export_storm(tmp_path, layout="tree", area_name=AREA_NAME, precipitation=precipitation)
    with pytest.raises(ValueError, match="holds temperature"):
        export_storm(tmp_path / "other", layout="flat", area_name=AREA_NAME, precipitation=temperature)
    with pytest.raises(ValueError, match="holds precipitation"):
        export_storm(tmp_path / "other", layout="flat", area_name=AREA_NAME, precipitation=precipitation,
                     temperature=precipitation)


def test_storm_cloud_layout_is_the_default(tmp_path: Path) -> None:
    """Files are named as the storm-cloud convert-to-dss action names them and hold both variables."""
    precipitation, temperature = _stormhub_grids("storm-a")
    output = export_storm(tmp_path, area_name=AREA_NAME, precipitation=precipitation, temperature=temperature,
                          rank=441, duration_hours=72)
    assert output == tmp_path / "20151231_72hr_st1_r441.dss"
    _assert_records_equal(output, "storm-a")
    assert storm_file_name(precipitation.window_start, duration_hours=6, rank=3, storm_number=2) ==         "20151231_6hr_st2_r003.dss"
    with pytest.raises(ValueError, match="needs rank, duration_hours"):
        export_storm(tmp_path, area_name=AREA_NAME, precipitation=precipitation)
    with pytest.raises(ValueError, match="takes no statistics"):
        export_storm(tmp_path, area_name=AREA_NAME, precipitation=precipitation, rank=1, duration_hours=6,
                     statistics={"min": 0.0, "mean": 0.0, "max": 0.0})
    with pytest.raises(ValueError, match="needs duration_hours and rank"):
        storm_file_name(precipitation.window_start)
    with pytest.raises(ValueError, match="layout"):
        storm_file_name(precipitation.window_start, layout="tree")


def test_temperature_shares_the_precipitation_grid(tmp_path: Path) -> None:
    """Temperature grids on another window start or another grid definition are refused before anything is written."""
    precipitation, temperature = _stormhub_grids("storm-a")
    assert temperature is not None
    shifted = ShgGrids("temperature", temperature.window_start, temperature.values, temperature.lower_left_x + 1,
                       temperature.lower_left_y)
    later = ShgGrids("temperature", temperature.window_start + datetime.timedelta(hours=1), temperature.values,
                     temperature.lower_left_x, temperature.lower_left_y)
    cropped = ShgGrids("temperature", temperature.window_start, temperature.values[:, 1:], temperature.lower_left_x,
                       temperature.lower_left_y)
    for other, message in ((shifted, "one grid definition"), (later, "one storm window"),
                           (cropped, "one grid definition")):
        with pytest.raises(ValueError, match=message):
            export_storm(tmp_path, area_name=AREA_NAME, precipitation=precipitation, temperature=other, rank=1,
                         duration_hours=6)
        with pytest.raises(ValueError, match=message):
            write_grids(tmp_path / "storm.dss", AREA_NAME, [precipitation, other])
    assert not any(tmp_path.iterdir())


def test_stormhub_tree_round_trips_through_the_catalog_reader(tmp_path: Path) -> None:
    """A stormhub-tree export reads back through ``read_stormhub_catalog`` with stormhub's cells, extent, and item."""
    pytest.importorskip("pyproj")
    from stochastics.catalog.readers import read_stormhub_catalog

    storm_b, _ = _stormhub_grids("storm-b")
    kept = ShgGrids("precipitation", storm_b.window_start, storm_b.values[:5], storm_b.lower_left_x,
                    storm_b.lower_left_y)
    statistics = {"min": 0.0, "mean": 0.31, "max": 0.92}
    output = export_storm(tmp_path, layout="stormhub-tree", area_name=AREA_NAME, precipitation=kept, rank=7,
                          statistics=statistics, centroid=(-96.05, 38.36), duration_hours=6)
    assert output == tmp_path / "7" / "20151231.dss"
    _assert_records_equal(output, "storm-b")
    item = json.loads((tmp_path / "7" / "7.json").read_text(encoding="utf-8"))
    assert item["properties"]["start_datetime"] == "2015-12-31T22:00:00Z"
    assert item["properties"]["end_datetime"] == "2016-01-01T04:00:00Z"
    assert item["properties"]["aorc:statistics"] == {**statistics, "units": "inches"}
    assert item["geometry"] == {"type": "Point", "coordinates": [-96.05, 38.36]}

    catalog, metadata, data_valid = read_stormhub_catalog(tmp_path, record_years=1.0, duration_hours=6.0,
                                                          depth_unit="mm")
    _, cells = _reference("storm-b")
    expected = np.stack([cells[f"record_{index}"] for index in range(5)]).astype(np.float64)
    expected[expected <= -1.0e30] = 0.0
    (row,) = metadata
    assert (row["rank"], row["steps"], row["storm_date"]) == (7, 5, kept.window_start)
    assert row["extent"] == (kept.lower_left_x, kept.lower_left_y, kept.columns, kept.rows)
    assert row["fill_cells"] == int(np.isnan(kept.values).sum())
    assert np.array_equal(catalog.storms[0].block, expected.astype(np.float32))
    assert np.array_equal(data_valid, ~np.isnan(kept.values).all(axis=0))


def test_stormhub_tree_item_is_built_by_the_stac_writer(tmp_path: Path) -> None:
    """The tree's item is ``storm_item_document``'s, with stormhub's optional fields and the DSS file's checksum."""
    from stochastics.exports.stac import FILE_EXTENSION, StormItem, file_checksum, storm_item_document

    precipitation, _ = _stormhub_grids("storm-a")
    statistics = {"min": 0.11, "mean": 0.31, "max": 0.92}
    bounds = [-96.4, 38.1, -95.5, 38.6]
    output = export_storm(tmp_path, layout="stormhub-tree", area_name=AREA_NAME, precipitation=precipitation, rank=2,
                          statistics=statistics, centroid=(-96.05, 38.36), duration_hours=6,
                          transposition_shift=(0.15833333333333174, 0.058333333333333334),
                          max_precipitation_location=(-95.77916666666667, 38.42083333333333), item_bounds=bounds)
    text = (tmp_path / "2" / "2.json").read_text(encoding="utf-8")
    item = json.loads(text)

    expected = storm_item_document(
        StormItem(rank=2, start=precipitation.window_start, statistics=(0.11, 0.31, 0.92), centroid=(-96.05, 38.36),
                  transposition_shift=(0.15833333333333174, 0.058333333333333334),
                  max_precipitation_location=(-95.77916666666667, 38.42083333333333), thumbnail=False),
        duration_hours=6, bounds=bounds)
    asset = item["assets"].pop(output.name)
    assert {key: value for key, value in item.items() if key != "stac_extensions"} == {
        key: value for key, value in expected.items() if key != "stac_extensions"}
    assert item["stac_extensions"] == expected["stac_extensions"] + [FILE_EXTENSION]
    assert asset == {"href": f"./{output.name}", "type": "application/x-dss", "title": output.name,
                     "description": "DSS file containing meteorological data for storm period.",
                     "file:checksum": file_checksum(output), "file:size": output.stat().st_size, "roles": ["data"]}
    # The contract's required fields (Section 11.1) and a standalone item: no links, no collection.
    properties = item["properties"]
    assert (properties["start_datetime"], properties["end_datetime"]) == ("2015-12-31T20:00:00Z", "2016-01-01T02:00:00Z")
    assert properties["aorc:statistics"] == {**statistics, "units": "inches"}
    assert item["geometry"] == {"type": "Point", "coordinates": [-96.05, 38.36]}
    assert properties["aorc:max_precip_location"] == {"latitude": 38.4208, "longitude": -95.7792}
    assert item["links"] == [] and "collection" not in item and item["bbox"] == bounds
    assert not text.endswith("\n")

    with pytest.raises(ValueError, match="takes no item_bounds, transposition_shift"):
        export_storm(tmp_path / "flat", layout="flat", area_name=AREA_NAME, precipitation=precipitation,
                     transposition_shift=(0.0, 0.0), item_bounds=bounds)
    with pytest.raises(ValueError, match="bounds"):
        export_storm(tmp_path / "bad", layout="stormhub-tree", area_name=AREA_NAME, precipitation=precipitation,
                     rank=1, statistics=statistics, centroid=(-96.05, 38.36), duration_hours=6, item_bounds=[1.0])
    assert not (tmp_path / "bad").exists()


def test_stormhub_tree_needs_its_arguments(tmp_path: Path) -> None:
    """The tree layout requires rank, statistics, centroid, and duration."""
    precipitation, _ = _stormhub_grids("storm-a")
    arguments = {"rank": 1, "statistics": {"min": 0.0, "mean": 0.1, "max": 0.2}, "centroid": (-96.0, 38.0),
                 "duration_hours": 6}
    with pytest.raises(ValueError, match="needs duration_hours, centroid"):
        export_storm(tmp_path, layout="stormhub-tree", area_name=AREA_NAME, precipitation=precipitation, rank=1,
                     statistics=arguments["statistics"])
    with pytest.raises(ValueError, match="rank"):
        export_storm(tmp_path, layout="stormhub-tree", area_name=AREA_NAME, precipitation=precipitation,
                     **{**arguments, "rank": 0})
    with pytest.raises(ValueError, match="statistics"):
        export_storm(tmp_path, layout="stormhub-tree", area_name=AREA_NAME, precipitation=precipitation,
                     **{**arguments, "statistics": {"min": 0.0, "mean": float("nan"), "max": 1.0}})
    with pytest.raises(ValueError, match="centroid"):
        export_storm(tmp_path, layout="stormhub-tree", area_name=AREA_NAME, precipitation=precipitation,
                     **{**arguments, "centroid": (1.0,)})
    assert not any(tmp_path.iterdir())


def _series(path: Path, pathname: str) -> Any:
    """Return a stored regular time series."""
    dss = HecDss(str(path))
    try:
        return dss.get(pathname)
    finally:
        dss.close()


def test_gage_pathnames() -> None:
    """Gage pathnames carry HEC-HMS's parameters, an empty D part, the interval, and the case given."""
    assert gage_pathname("Sub 10", "precipitation") == "//Sub 10/PRECIP-INC//1HOUR//"
    assert gage_pathname("w1", "temperature", basin="B", version="EVENT 3", interval_hours=6) == \
        "/B/w1/TEMPERATURE//6HOUR/EVENT 3/"
    for kwargs, message in (({"location": ""}, "empty"), ({"location": "a/b"}, "separator"),
                            ({"location": "a", "interval_hours": 5}, "interval_hours"),
                            ({"location": "a", "variable": "salinity"}, "variable")):
        arguments = {"variable": "precipitation", **kwargs}
        with pytest.raises(ValueError, match=message):
            gage_pathname(**arguments)


def test_gage_precipitation_series_round_trip(tmp_path: Path) -> None:
    """Sub-basin hyetographs become PER-CUM series stamped at the end of each hour, in the units asked for."""
    rng = np.random.default_rng(7)
    hyetographs = rng.gamma(0.8, 2.0, size=(3, 30))
    hyetographs[1, :4] = 0.0
    start = datetime.datetime(2015, 12, 31, 20)
    path = tmp_path / "gages.dss"
    names = ["Sub A", "Sub B", "Sub C"]
    written = write_gage_series(path, window_start=start, values=hyetographs, locations=names,
                                variable="precipitation", value_unit="mm", basin="TRINITY", version="EVENT 12")
    assert written == tuple(f"/TRINITY/{name}/PRECIP-INC//1HOUR/EVENT 12/" for name in names)
    for row, pathname in enumerate(written):
        series = _series(path, pathname)
        assert (series.units, series.data_type) == ("MM", "PER-CUM")
        assert series.times[0] == start + datetime.timedelta(hours=1)
        assert series.times[-1] == start + datetime.timedelta(hours=30)
        assert np.array_equal(np.asarray(series.values, dtype=np.float64), hyetographs[row])
    write_gage_series(path, window_start=start, values=hyetographs, locations=names, variable="precipitation",
                      value_unit="mm", output_unit="IN", version="INCHES", append=True)
    series = _series(path, "//Sub B/PRECIP-INC//1HOUR/INCHES/")
    assert series.units == "IN"
    assert np.array_equal(np.asarray(series.values, dtype=np.float64), hyetographs[1] / 25.4)


def test_gage_temperature_series_convert_like_stormhub(tmp_path: Path) -> None:
    """Kelvin becomes degrees Celsius or Fahrenheit by stormhub's formulas; NaN is stored as the DSS undefined value."""
    kelvin = 273.15 + np.array([[1.5, 2.25, np.nan, -3.0]])
    start = datetime.datetime(2016, 1, 1, 0)
    path = tmp_path / "temperature.dss"
    (celsius_path,) = write_gage_series(path, window_start=start, values=kelvin, locations=["w"],
                                        variable="temperature", value_unit="K", version="C")
    (fahrenheit_path,) = write_gage_series(path, window_start=start, values=kelvin, locations=["w"],
                                           variable="temperature", value_unit="K", output_unit="DEG F",
                                           version="F", append=True)
    celsius = _series(path, celsius_path)
    assert (celsius.units, celsius.data_type) == ("DEG C", "INST-VAL")
    stored = np.asarray(celsius.values, dtype=np.float64)
    expected = np.where(np.isnan(kelvin[0]), DSS_UNDEFINED, kelvin[0] - 273.15)
    assert np.array_equal(stored, expected)
    fahrenheit = np.asarray(_series(path, fahrenheit_path).values, dtype=np.float64)
    assert np.array_equal(fahrenheit, np.where(np.isnan(kelvin[0]), DSS_UNDEFINED, (kelvin[0] - 273.15) * 9 / 5 + 32))


def test_gage_series_validate_their_inputs(tmp_path: Path) -> None:
    """Shapes, names, units, negative depths, and existing files are checked before anything is written."""
    start = datetime.datetime(2016, 1, 1, 0)
    good = {"window_start": start, "values": np.ones((2, 3)), "locations": ["a", "b"], "variable": "precipitation",
            "value_unit": "mm"}
    cases = (({"values": np.ones(3)}, "shape"), ({"values": -np.ones((2, 3))}, "negative"),
             ({"values": np.full((2, 3), np.inf)}, "finite"), ({"locations": ["a"]}, "rows"),
             ({"locations": "ab"}, "rows"), ({"locations": ["a", "a"]}, "distinct"),
             ({"value_unit": "cm"}, "value_unit"), ({"output_unit": "DEG C"}, "output_unit"),
             ({"variable": "temperature", "value_unit": "DEG F"}, "value_unit"), ({"variable": "salinity"}, "variable"),
             ({"window_start": "2016-01-01"}, "datetime"))
    for changes, message in cases:
        with pytest.raises(ValueError, match=message):
            write_gage_series(tmp_path / "bad.dss", **{**good, **changes})
    assert not (tmp_path / "bad.dss").exists()
    write_gage_series(tmp_path / "ok.dss", **good)
    with pytest.raises(FileExistsError):
        write_gage_series(tmp_path / "ok.dss", **good)


def test_storm_stamps_are_the_hours_ending_each_step_and_match_the_grids() -> None:
    from stochastics.exports.dss import storm_stamps

    start = datetime.datetime(2015, 12, 31, 22)
    assert storm_stamps(start, 3) == (datetime.datetime(2015, 12, 31, 23), datetime.datetime(2016, 1, 1),
                                      datetime.datetime(2016, 1, 1, 1))
    assert storm_stamps(np.datetime64("2015-12-31T22"), 1) == (datetime.datetime(2015, 12, 31, 23),)
    assert storm_stamps(start, 0) == ()
    grids = ShgGrids(variable="precipitation", window_start=start, values=np.zeros((4, 1, 1)), lower_left_x=0,
                     lower_left_y=0)
    assert grids.stamps == storm_stamps(start, 4)
    with pytest.raises(ValueError, match="whole hour"):
        storm_stamps(datetime.datetime(2015, 12, 31, 22, 30), 1)
    with pytest.raises(ValueError, match="steps"):
        storm_stamps(start, -1)


def test_storm_grid_start_is_part_d_of_the_first_record_read_back() -> None:
    from stochastics.exports.dss import storm_grid_start
    from stochastics.exports.hms_grid import grid_start_datetime

    for start in (datetime.datetime(2016, 1, 1), datetime.datetime(2015, 12, 31, 23), datetime.datetime(1979, 2, 22, 7)):
        pathname = grid_pathname("precipitation", start + datetime.timedelta(hours=1), "Trinity")
        assert storm_grid_start(start) == grid_start_datetime(pathname.split("/")[4]) == start
    with pytest.raises(ValueError, match="whole hour"):
        storm_grid_start(datetime.datetime(2016, 1, 1, 0, 15))


@pytest.mark.parametrize("depth_unit", ["mm", "in"])
def test_a_catalog_storm_of_aorc_counts_rebuilds_stormhub_grids(tmp_path: Path, depth_unit: str) -> None:
    """A catalog storm whose depths are AORC counts, read on demand from a compressed blob, rebuilds stormhub's binary64
    grids with the cells the mask names undefined, as the storm's extraction does; a depth off the count lattice is refused."""
    pytest.importorskip("zstandard")
    from stochastics.gridded.assemble import StormBlock
    from stochastics.geometry import Grid
    from stochastics.catalog.blob import BlobProvenance, load_blob, write_blob
    from stochastics.exports.dss import grids_from_catalog_storm, no_data_cells

    precipitation, _ = _stormhub_grids("storm-b")
    kept = ShgGrids("precipitation", precipitation.window_start, precipitation.values[:5], precipitation.lower_left_x,
                    precipitation.lower_left_y)
    extracted = _extracted(kept)
    counts = np.rint(np.nan_to_num(kept.values) / SCALE_FACTOR)
    depths = extracted.depths if depth_unit == "mm" else counts.astype(np.float32) * np.float32(0.1 / 25.4)
    rows, columns = depths.shape[1:]
    grid = Grid(4000.0 * kept.lower_left_x, 4000.0 * kept.lower_left_y, 4000.0, 4000.0, rows=rows,
                       columns=columns, crs="EPSG:5070")
    storm = StormBlock(datetime.datetime.fromisoformat(str(kept.window_start)), depths, footprint_row=0,
                       footprint_column=0, source_row=0, source_column=0, source_basin_average_depth=1.0,
                       exposure_years=45.0)
    path = tmp_path / "storm.blob"
    write_blob(path, grid, [storm], 45.0, provenance=BlobProvenance(selection="one stormhub storm"),
               codec="zstd-u16" if depth_unit == "in" else "zstd-f32")
    catalog, _, _ = load_blob(path, mapped=True)
    mask = ~extracted.observed
    # Act
    rebuilt = grids_from_catalog_storm(catalog, 0, depth_unit=depth_unit, no_data=mask)
    # Assert
    assert catalog.storms[0].is_on_demand
    expected = grids_from_extracted_storm(extracted)
    assert np.array_equal(rebuilt.values, expected.values, equal_nan=True)
    assert (rebuilt.window_start, rebuilt.lower_left_x, rebuilt.lower_left_y) == \
        (expected.window_start, expected.lower_left_x, expected.lower_left_y)
    with pytest.raises(ValueError, match="AORC count"):
        grids_from_catalog_storm(catalog, 0, depth_unit="in" if depth_unit == "mm" else "mm", no_data=mask)
    with pytest.raises(ValueError, match="no_data"):
        grids_from_catalog_storm(catalog, 0, depth_unit=depth_unit, no_data=mask[:-1])
    with pytest.raises(ValueError, match="missing_mask"):
        no_data_cells(extracted, grid)


def test_gage_pathnames_accept_integral_float_hours() -> None:
    """An interval given as a whole-valued float names the same record as the integer; other values are refused."""
    assert gage_pathname("A", "precipitation", interval_hours=1.0) == "//A/PRECIP-INC//1HOUR//"
    assert gage_pathname("A", "temperature", interval_hours=np.float64(6.0)) == "//A/TEMPERATURE//6HOUR//"
    for hours in (1.5, float("nan"), float("inf"), True, "1"):
        with pytest.raises(ValueError, match="interval_hours"):
            gage_pathname("A", "precipitation", interval_hours=hours)
