"""End-to-end tests of the DSS export with temperature: archive store, both extractors, writer, and catalog reader.

The AORC-shaped counts of ``tests/exports/fixtures/dss/inputs.npz`` are written as a synthetic store; the storms are
gathered through the committed sampling map of ``tests/gridded/fixtures/temperature/test-domain.shg4k`` by
``StormExtractor`` and ``TemperatureExtractor`` and exported with ``export_storm``. The records must equal the
records stormhub 0.5.0 (6819c65) wrote from the same counts with hecdss 0.1.29.
"""

from __future__ import annotations

import datetime
import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

pytest.importorskip("hecdss")
pytest.importorskip("zstandard")

from hecdss import HecDss  # noqa: E402

from stochastics.gridded.cache import ChunkCache  # noqa: E402
from stochastics.gridded.conventions import FILL_VALUE  # noqa: E402
from stochastics.gridded.mirror.extract import (  # noqa: E402
    ExtractedTemperature,
    StormExtractor,
    TemperatureExtractor,
    read_sampling_map,
)
from stochastics.exports.dss import (  # noqa: E402
    ShgGrids,
    export_storm,
    grid_pathname,
    grids_from_extracted_storm,
    grids_from_extracted_temperature,
)

FIXTURES = Path(__file__).resolve().parent / "fixtures" / "dss"
MAP = Path(__file__).resolve().parents[1] / "gridded" / "fixtures" / "temperature" / "test-domain.shg4k"
AREA_NAME = "Test Domain"
STARTS = {"storm-a": "2015-12-31T20", "storm-b": "2015-12-31T22"}
DURATION = 6
YEAR = 2015
HEADER_FIELDS = ("type", "data_type", "lowerLeftCellX", "lowerLeftCellY", "numberOfCellsX", "numberOfCellsY",
                 "numberOfRanges", "srsDefinitionType", "timeZoneRawOffset", "isInterval", "isTimeStamped",
                 "dataUnits", "dataSource", "srsName", "srsDefinition", "timeZoneID", "cellSize",
                 "xCoordOfGridCellZero", "yCoordOfGridCellZero", "nullValue", "maxDataValue", "minDataValue",
                 "meanDataValue")


def _cache(root: Path, temperature: np.ndarray | None = None) -> ChunkCache:
    """Write the reference counts as one AORC-encoded store holding both arrays into a new cache."""
    from gridded.conftest import build_synthetic_store, put_synthetic_store

    with np.load(FIXTURES / "inputs.npz") as archive:
        inputs = {key: archive[key] for key in archive.files}
    objects = build_synthetic_store(YEAR, str(inputs["time"][0].astype("datetime64[s]")),
                                    inputs["precipitation_counts"], inputs["latitude"], inputs["longitude"],
                                    chunks=(12, 16, 32),
                                    temperature_counts=inputs["temperature_counts"] if temperature is None
                                    else temperature)
    cache = ChunkCache(root)
    cache.write_snapshot({YEAR: put_synthetic_store(cache, YEAR, objects)})
    return cache


def _temperature_counts() -> np.ndarray:
    """Return a copy of the reference temperature counts."""
    with np.load(FIXTURES / "inputs.npz") as archive:
        return archive["temperature_counts"].copy()


def _storm(cache: ChunkCache, name: str) -> tuple[ShgGrids, ShgGrids]:
    """Return a storm's precipitation and temperature grids, extracted through the committed map."""
    sampling_map = read_sampling_map(MAP)
    block = StormExtractor(cache, sampling_map, duration_hours=DURATION, depth_unit="mm").extract(STARTS[name])
    field = TemperatureExtractor(cache, sampling_map, duration_hours=DURATION).extract(STARTS[name])
    return grids_from_extracted_storm(block), grids_from_extracted_temperature(field)


def _records(path: Path) -> dict[str, tuple[dict[str, Any], np.ndarray]]:
    """Return every grid record of a DSS file: its header fields and binary32 cells, by pathname."""
    HecDss.set_global_debug_level(1)
    dss = HecDss(str(path))
    try:
        records = {}
        for pathname in sorted(str(entry) for entry in dss.get_catalog()):
            grid = dss.get(pathname)
            header: dict[str, Any] = {}
            for field in HEADER_FIELDS:
                value = getattr(grid, field)
                header[field] = value.item() if isinstance(value, np.generic) else value
            header["rangeLimitTable"] = [float(value) for value in grid.rangeLimitTable]
            header["numberEqualOrExceedingRangeLimit"] = [int(value) for value in
                                                          grid.numberEqualOrExceedingRangeLimit]
            records[pathname] = (header, np.asarray(grid.data, dtype=np.float32))
        return records
    finally:
        dss.close()


def _assert_stormhub_records(path: Path, name: str, variables: tuple[str, ...] = ("PRECIPITATION", "TEMPERATURE")
                             ) -> None:
    """Assert that a file holds exactly stormhub's records of a storm for some variables, header and cell bits."""
    headers = json.loads((FIXTURES / f"{name}-records.json").read_text(encoding="utf-8"))
    with np.load(FIXTURES / f"{name}-records.npz") as archive:
        cells = {key: archive[key] for key in archive.files}
    expected = {header["pathname"]: (index, header) for index, header in enumerate(headers)
                if header["pathname"].split("/")[3] in variables}
    written = {pathname: record for pathname, record in _records(path).items()
               if pathname.split("/")[3] in variables}
    assert sorted(written) == sorted(expected)
    for pathname, (index, header) in expected.items():
        stored_header, stored_cells = written[pathname]
        assert stored_header == {key: value for key, value in header.items() if key != "pathname"}, pathname
        assert np.array_equal(stored_cells.view(np.uint32), cells[f"record_{index}"].view(np.uint32)), pathname


def test_archive_to_storm_cloud_file_equals_stormhub_records(tmp_path: Path) -> None:
    """Store -> both extractors -> storm-cloud file: all 12 records of storm-a equal stormhub's, header and bits."""
    precipitation, temperature = _storm(_cache(tmp_path / "cache"), "storm-a")
    output = export_storm(tmp_path / "dss", area_name=AREA_NAME, precipitation=precipitation,
                          temperature=temperature, rank=1, duration_hours=DURATION)
    assert output.name == "20151231_6hr_st1_r001.dss"
    assert len(_records(output)) == 12
    _assert_stormhub_records(output, "storm-a")


def test_extracted_precipitation_with_a_missing_patch_rebuilds_undefined_cells(tmp_path: Path) -> None:
    """storm-a misses a patch of observed cells at one stamp; the block's mask restores them as undefined."""
    sampling_map = read_sampling_map(MAP)
    block = StormExtractor(_cache(tmp_path / "cache"), sampling_map, duration_hours=DURATION,
                           depth_unit="mm").extract(STARTS["storm-a"])
    assert block.missing_observed_values > 0 and block.missing_mask is not None
    grids = grids_from_extracted_storm(block)
    assert np.array_equal(np.isnan(grids.values), block.missing_mask)


def test_temperature_is_written_for_the_precipitation_steps_only(tmp_path: Path) -> None:
    """storm-b's block ends after five steps; its sixth temperature step is dropped, the rest are written."""
    precipitation, temperature = _storm(_cache(tmp_path / "cache"), "storm-b")
    assert (precipitation.steps, temperature.steps) == (5, 6)
    output = export_storm(tmp_path / "dss", area_name=AREA_NAME, precipitation=precipitation,
                          temperature=temperature, rank=2, duration_hours=DURATION)
    _assert_stormhub_records(output, "storm-b", variables=("PRECIPITATION",))
    records = _records(output)
    stamps = [precipitation.window_start + datetime.timedelta(hours=step + 1) for step in range(5)]
    pathnames = [grid_pathname("temperature", stamp, AREA_NAME) for stamp in stamps]
    assert sorted(pathname for pathname in records if "/TEMPERATURE/" in pathname) == sorted(pathnames)
    assert pathnames[-1] == "/SHG4K/TEST DOMAIN/TEMPERATURE/01JAN2016:0300//AORC/"
    for step, pathname in enumerate(pathnames):
        _, cells = records[pathname]
        kelvin = temperature.values[step]
        expected = np.where(np.isnan(kelvin), -3.4028234663852886e38, kelvin - 273.15).astype(np.float32)
        assert np.array_equal(cells.view(np.uint32), expected.view(np.uint32)), pathname


def test_a_storm_whose_temperature_misses_a_precipitation_step_is_refused(tmp_path: Path) -> None:
    """Temperature without data at a precipitation step, or covering fewer steps, refuses the storm before writing."""
    counts = _temperature_counts()
    counts[4] = FILL_VALUE  # 2015-12-31T23, the third stamp of storm-a
    precipitation, temperature = _storm(_cache(tmp_path / "cache", counts), "storm-a")
    for layout, extra in (("storm-cloud", {"rank": 1, "duration_hours": DURATION}), ("flat", {}),
                          ("stormhub-tree", {"rank": 1, "duration_hours": DURATION, "centroid": (-96.0, 38.3),
                                             "statistics": {"min": 0.0, "mean": 0.1, "max": 0.2}})):
        with pytest.raises(ValueError, match="2015-12-31T23:00:00, within the precipitation block's 6 steps"):
            export_storm(tmp_path / layout, layout=layout, area_name=AREA_NAME, precipitation=precipitation,
                         temperature=temperature, **extra)
        assert not (tmp_path / layout).exists()
    short = ShgGrids("temperature", temperature.window_start, temperature.values[:4], temperature.lower_left_x,
                     temperature.lower_left_y)
    with pytest.raises(ValueError, match="hold 4 steps but the precipitation block 6"):
        export_storm(tmp_path / "short", area_name=AREA_NAME, precipitation=precipitation, temperature=short,
                     rank=1, duration_hours=DURATION)
    assert not (tmp_path / "short").exists()
    # A missing stamp after the precipitation block's end is dropped with the step, not refused.
    counts = _temperature_counts()
    counts[9] = FILL_VALUE  # 2016-01-01T04, the sixth stamp of storm-b, after its five-step block
    precipitation, temperature = _storm(_cache(tmp_path / "late", counts), "storm-b")
    export_storm(tmp_path / "kept", area_name=AREA_NAME, precipitation=precipitation, temperature=temperature,
                 rank=1, duration_hours=DURATION)


def test_stormhub_tree_with_temperature_round_trips_through_the_catalog_reader(tmp_path: Path) -> None:
    """A stormhub-tree file holds both variables and reads back as stormhub's precipitation records."""
    pytest.importorskip("pyproj")
    from stochastics.catalog.readers import read_stormhub_catalog

    precipitation, temperature = _storm(_cache(tmp_path / "cache"), "storm-a")
    statistics = {"min": 0.0, "mean": 0.12, "max": 0.76}
    output = export_storm(tmp_path / "6hr-events", layout="stormhub-tree", area_name=AREA_NAME,
                          precipitation=precipitation, temperature=temperature, rank=3, statistics=statistics,
                          centroid=(-96.05, 38.36), duration_hours=DURATION)
    assert output == tmp_path / "6hr-events" / "3" / "20151231.dss"
    _assert_stormhub_records(output, "storm-a")

    catalog, metadata, data_valid = read_stormhub_catalog(tmp_path / "6hr-events", record_years=1.0,
                                                          duration_hours=6.0, depth_unit="mm")
    headers = json.loads((FIXTURES / "storm-a-records.json").read_text(encoding="utf-8"))
    with np.load(FIXTURES / "storm-a-records.npz") as archive:
        stored = np.stack([archive[f"record_{index}"] for index, header in enumerate(headers)
                           if "/PRECIPITATION/" in header["pathname"]])
    millimetres = stored.astype(np.float64)
    millimetres[millimetres <= -1.0e30] = 0.0
    (row,) = metadata
    assert (row["rank"], row["steps"], row["storm_date"]) == (3, 6, precipitation.window_start)
    assert row["extent"] == (precipitation.lower_left_x, precipitation.lower_left_y, precipitation.columns,
                             precipitation.rows)
    assert row["fill_cells"] == int(np.count_nonzero(stored <= -1.0e30))
    assert np.array_equal(catalog.storms[0].block.view(np.uint32), millimetres.astype(np.float32).view(np.uint32))
    assert np.array_equal(data_valid, ~np.isnan(precipitation.values).all(axis=0))


def test_temperature_grids_come_from_temperature_fields() -> None:
    """``grids_from_extracted_temperature`` copies the field's kelvin and placement and refuses other objects."""
    kelvin = np.full((2, 1, 2), 281.5)
    kelvin[1, 0, 1] = np.nan
    field = ExtractedTemperature("2015-12-31T20", kelvin, -2, 421, np.ones((1, 2), dtype=bool), 1)
    grids = grids_from_extracted_temperature(field)
    assert (grids.variable, grids.window_start, grids.lower_left_x, grids.lower_left_y, grids.units) == (
        "temperature", datetime.datetime(2015, 12, 31, 20), -2, 421, "K")
    assert np.array_equal(grids.values, kelvin, equal_nan=True)
    with pytest.raises(TypeError, match="ExtractedTemperature"):
        grids_from_extracted_temperature(kelvin)
