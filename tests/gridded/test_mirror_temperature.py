"""Tests for the gridded AORC 2-m temperature extraction: stormhub's own records bit for bit, and the extractor contract.

The reference is the stormhub DSS reference set of ``tests/gridded/fixtures/temperature`` (copied byte for byte
from ``tests/exports/fixtures/dss`` at commit 75bf848): stormhub 0.5.0 (6819c65) wrote ``storm-a.dss`` from
``inputs.npz`` with hecdss 0.1.29. ``test-domain.shg4k`` is the sampling map of its domain, built by
``make_sampling_map.py``.
"""

from __future__ import annotations

import datetime
import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pytest

pytest.importorskip("zstandard")

from stochastics.gridded.cache import ChunkCache, inputs_fingerprint  # noqa: E402
from stochastics.gridded.conventions import FILL_VALUE, SCALE_FACTOR  # noqa: E402
from stochastics.gridded.mirror.extract import (  # noqa: E402
    ExtractedTemperature,
    StormExtractor,
    TemperatureExtractor,
    extract_temperatures,
    read_sampling_map,
)
from stochastics.gridded.stamps import MissingChunkError  # noqa: E402

pytestmark = pytest.mark.filterwarnings("ignore:Use `@` matmul instead of `\\*` mul operator:PendingDeprecationWarning")

FIXTURES = Path(__file__).resolve().parent / "fixtures" / "temperature"
STARTS = {"storm-a": "2015-12-31T20", "storm-b": "2015-12-31T22"}
DURATION = 6
YEAR = 2015
CHUNKS = (12, 16, 32)
DSS_UNDEFINED = np.float32(-3.4028234663852886e38)
"""The DSS undefined value that hecdss 0.1.29 stores for a cell without data."""

Store = Callable[..., dict[str, bytes]]
Put = Callable[..., dict[str, str]]


def _inputs() -> dict[str, np.ndarray]:
    """Return the committed AORC-shaped inputs: coordinates, stamps, and both count arrays."""
    with np.load(FIXTURES / "inputs.npz") as archive:
        return {key: archive[key] for key in archive.files}


def _reference(name: str) -> tuple[list[dict[str, Any]], dict[str, np.ndarray]]:
    """Return the headers and binary32 cells of the records stormhub wrote for a storm."""
    headers = json.loads((FIXTURES / f"{name}-records.json").read_text(encoding="utf-8"))
    with np.load(FIXTURES / f"{name}-records.npz") as archive:
        return headers, {key: archive[key] for key in archive.files}


def _cache(root: Path, synthetic_store: Store, synthetic_cache: Put, temperature: np.ndarray | None = None,
           absent: tuple[str, ...] = (), missing: tuple[str, ...] = ()) -> ChunkCache:
    """Write the inputs as one AORC-encoded store with both arrays into a new cache with a snapshot."""
    inputs = _inputs()
    counts = inputs["temperature_counts"] if temperature is None else temperature
    objects = synthetic_store(YEAR, str(inputs["time"][0].astype("datetime64[s]")), inputs["precipitation_counts"],
                              inputs["latitude"], inputs["longitude"], chunks=CHUNKS, temperature_counts=counts)
    cache = ChunkCache(root)
    cache.write_snapshot({YEAR: synthetic_cache(cache, YEAR, objects, absent=absent, missing=missing)})
    return cache


@pytest.fixture
def reference_cache(tmp_path: Path, synthetic_store: Store, synthetic_cache: Put) -> ChunkCache:
    """Return a cache holding the reference inputs."""
    return _cache(tmp_path / "cache", synthetic_store, synthetic_cache)


@pytest.fixture(scope="module")
def sampling_map() -> Any:
    """Return the committed sampling map of the reference domain."""
    return read_sampling_map(FIXTURES / "test-domain.shg4k")


def _bits(values: np.ndarray) -> np.ndarray:
    """Return the bits of binary32 values."""
    return np.ascontiguousarray(values, dtype=np.float32).view(np.uint32)


def test_temperature_equals_stormhub_records_bit_for_bit(reference_cache: ChunkCache, sampling_map: Any) -> None:
    """kelvin - 273.15, cast to binary32 with NaN as the DSS undefined value, equals stormhub's DEG C cells."""
    headers, cells = _reference("storm-a")
    records = [index for index, header in enumerate(headers) if "/TEMPERATURE/" in header["pathname"]]
    assert len(records) == DURATION
    field = TemperatureExtractor(reference_cache, sampling_map, duration_hours=DURATION).extract(STARTS["storm-a"])
    assert field.steps == DURATION
    assert (field.lower_left_x, field.lower_left_y, field.columns, field.rows) == (
        headers[records[0]]["lowerLeftCellX"], headers[records[0]]["lowerLeftCellY"],
        headers[records[0]]["numberOfCellsX"], headers[records[0]]["numberOfCellsY"])
    for step, index in enumerate(records):
        assert {headers[index]["dataUnits"], headers[index]["data_type"]} == {"DEG C", 2}
        celsius = field.kelvin[step] - 273.15
        stored = np.where(np.isnan(field.kelvin[step]), DSS_UNDEFINED, celsius).astype(np.float32)
        assert np.array_equal(_bits(stored), _bits(cells[f"record_{index}"])), headers[index]["pathname"]


def test_kelvin_equals_stormhub_reprojected_field_in_binary64(reference_cache: ChunkCache, sampling_map: Any) -> None:
    """The binary64 kelvin field equals the field stormhub reprojected before converting it, NaN for NaN."""
    with np.load(FIXTURES / "storm-a-grids.npz") as archive:
        pathnames = [str(path) for path in archive["pathnames"]]
        kelvin = [archive[f"kelvin_{index}"] for index, path in enumerate(pathnames) if "/TEMPERATURE/" in path]
        lower_left = tuple(int(value) for value in archive["lower_left"])
    field = TemperatureExtractor(reference_cache, sampling_map, duration_hours=DURATION).extract(STARTS["storm-a"])
    assert (field.lower_left_x, field.lower_left_y) == lower_left
    assert field.kelvin.dtype == np.float64
    for step, expected in enumerate(kelvin):
        assert np.array_equal(field.kelvin[step].view(np.uint64), expected.view(np.uint64))


@pytest.mark.parametrize("name", sorted(STARTS))
def test_the_map_reproduces_stormhub_precipitation_records(reference_cache: ChunkCache, sampling_map: Any,
                                                            name: str) -> None:
    """The same map gathers stormhub's precipitation records, so temperature and precipitation share every cell."""
    headers, cells = _reference(name)
    records = [index for index, header in enumerate(headers) if "/PRECIPITATION/" in header["pathname"]]
    block = StormExtractor(reference_cache, sampling_map, duration_hours=DURATION, depth_unit="mm").extract(STARTS[name])
    assert block.steps == len(records)
    for step, index in enumerate(records):
        stored = cells[f"record_{index}"]
        assert np.array_equal(_bits(block.depths[step]), _bits(np.where(stored == DSS_UNDEFINED, 0.0, stored)))


def test_temperature_shares_the_precipitation_block_footprint(reference_cache: ChunkCache, sampling_map: Any) -> None:
    """One storm, one placement: the field has the block's extent, footprint, and window stamps."""
    block = StormExtractor(reference_cache, sampling_map, duration_hours=DURATION).extract(STARTS["storm-a"])
    field = TemperatureExtractor(reference_cache, sampling_map, duration_hours=DURATION).extract(STARTS["storm-a"])
    assert field.extent == block.extent
    assert field.footprint(-10, 400) == block.footprint(-10, 400)
    assert field.start == block.start
    unsampled = sampling_map.source_index < 0
    assert np.isnan(field.kelvin[:, unsampled]).all()
    assert not field.observed[unsampled].any()


def test_decoding_is_the_count_times_the_scale_in_binary64(reference_cache: ChunkCache, sampling_map: Any) -> None:
    """Each sampled cell holds ``k * SCALE_FACTOR`` of its source cell, and a fill count holds NaN."""
    inputs = _inputs()
    grid = sampling_map.grid
    index = sampling_map.source_index.reshape(-1).astype(np.int64)
    field = TemperatureExtractor(reference_cache, sampling_map, duration_hours=DURATION).extract(STARTS["storm-a"])
    first = int((np.datetime64(STARTS["storm-a"], "s") - inputs["time"][0].astype("datetime64[s]"))
                // np.timedelta64(3600, "s")) + 1
    missing = 0
    for step in range(DURATION):
        frame = inputs["temperature_counts"][first + step, grid.lat_index0 : grid.lat_index0 + grid.rows,
                                             grid.lon_index0 : grid.lon_index0 + grid.columns].reshape(-1)
        counts = np.where(index >= 0, frame[np.maximum(index, 0)], FILL_VALUE)
        expected = np.where(counts == FILL_VALUE, np.nan, counts.astype(np.float64) * SCALE_FACTOR)
        assert np.array_equal(field.kelvin[step].reshape(-1), expected, equal_nan=True)
        missing += int(np.count_nonzero(counts == FILL_VALUE))
    assert field.missing_cells == missing
    assert np.array_equal(field.observed, ~np.isnan(field.kelvin).all(axis=0))


def test_a_stamp_without_temperature_stays_a_step_of_nan(tmp_path: Path, synthetic_store: Store,
                                                          synthetic_cache: Put, sampling_map: Any) -> None:
    """No step is dropped: a stamp missing in every cell is a NaN step, unlike the precipitation block's end."""
    inputs = _inputs()
    temperature = inputs["temperature_counts"].copy()
    temperature[4] = FILL_VALUE  # 2015-12-31T23, the third stamp of the storm-a window
    cache = _cache(tmp_path / "cache", synthetic_store, synthetic_cache, temperature=temperature)
    field = TemperatureExtractor(cache, sampling_map, duration_hours=DURATION).extract(STARTS["storm-a"])
    assert field.steps == DURATION
    assert np.isnan(field.kelvin[2]).all()
    assert not np.isnan(field.kelvin[[0, 1, 3, 4, 5]]).all(axis=(1, 2)).any()
    storm_b = TemperatureExtractor(cache, sampling_map, duration_hours=DURATION).extract(STARTS["storm-b"])
    assert storm_b.steps == DURATION  # its precipitation block ends after five steps


def test_absent_chunks_read_as_nan_and_missing_chunks_raise(tmp_path: Path, synthetic_store: Store,
                                                             synthetic_cache: Put, sampling_map: Any) -> None:
    """A chunk recorded absent is NaN and enters the inputs; a chunk neither cached nor absent raises."""
    extractor = TemperatureExtractor(_cache(tmp_path / "full", synthetic_store, synthetic_cache), sampling_map,
                                     duration_hours=DURATION)
    keys = extractor.required_chunks([STARTS["storm-a"]])[YEAR]
    assert keys and all(key.startswith("TMP_2maboveground/") for key in keys)
    absent_cache = _cache(tmp_path / "absent", synthetic_store, synthetic_cache, absent=tuple(keys))
    absent = TemperatureExtractor(absent_cache, sampling_map, duration_hours=DURATION)
    field = absent.extract(STARTS["storm-a"])
    assert np.isnan(field.kelvin).all() and not field.observed.any() and field.missing_cells == field.kelvin.size
    assert {(YEAR, key, "absent") for key in keys} <= absent.input_entries()
    missing_cache = _cache(tmp_path / "missing", synthetic_store, synthetic_cache, missing=(keys[0],))
    with pytest.raises(MissingChunkError, match="TMP_2maboveground"):
        TemperatureExtractor(missing_cache, sampling_map, duration_hours=DURATION).extract(STARTS["storm-a"])


def test_workers_and_the_generator_give_identical_fields(reference_cache: ChunkCache, sampling_map: Any) -> None:
    """Threads, the context manager, and ``extract_temperatures`` give the same fields and inputs."""
    starts = [STARTS["storm-a"], datetime.datetime(2015, 12, 31, 22), np.datetime64("2015-12-31T21")]
    serial = TemperatureExtractor(reference_cache, sampling_map, duration_hours=DURATION)
    expected = [serial.extract(start) for start in starts]
    with TemperatureExtractor(reference_cache, sampling_map, duration_hours=DURATION, workers=3) as threaded:
        fields = list(threaded.fields(starts))
    generated = list(extract_temperatures(reference_cache, sampling_map, starts, duration_hours=DURATION, workers=2))
    for first, second, third in zip(expected, fields, generated):
        assert np.array_equal(first.kelvin, second.kelvin, equal_nan=True)
        assert np.array_equal(first.kelvin, third.kelvin, equal_nan=True)
        assert first.start == second.start == third.start
    assert inputs_fingerprint(serial.input_entries()) == inputs_fingerprint(threaded.input_entries())
    assert [str(field.start) for field in expected] == ["2015-12-31T20:00:00", "2015-12-31T22:00:00",
                                                        "2015-12-31T21:00:00"]


def test_precipitation_and_temperature_read_their_own_chunks(reference_cache: ChunkCache, sampling_map: Any) -> None:
    """Each extractor reads only its own array's chunks, at the same chunk positions."""
    precipitation = StormExtractor(reference_cache, sampling_map, duration_hours=DURATION).required_chunks(
        [STARTS["storm-a"]])[YEAR]
    temperature = TemperatureExtractor(reference_cache, sampling_map, duration_hours=DURATION).required_chunks(
        [STARTS["storm-a"]])[YEAR]
    assert all(key.startswith("APCP_surface/") for key in precipitation)
    assert [key.split("/")[1] for key in precipitation] == [key.split("/")[1] for key in temperature]


def _rewrite_temperature_units(objects: dict[str, bytes], units: str) -> dict[str, bytes]:
    """Return store objects whose consolidated metadata declares other temperature units."""
    document = json.loads(objects[".zmetadata"])
    document["metadata"]["TMP_2maboveground/.zattrs"]["units"] = units
    changed = dict(objects)
    changed[".zmetadata"] = json.dumps(document, indent=2, sort_keys=True).encode("utf-8")
    return changed


def test_construction_checks_the_temperature_array(tmp_path: Path, synthetic_store: Store, synthetic_cache: Put,
                                                   sampling_map: Any, reference_cache: ChunkCache) -> None:
    """A store without the temperature array, or with another encoding, and a wrong map or duration are refused."""
    inputs = _inputs()
    first = str(inputs["time"][0].astype("datetime64[s]"))
    plain = ChunkCache(tmp_path / "plain")
    plain.write_snapshot({YEAR: synthetic_cache(plain, YEAR, synthetic_store(
        YEAR, first, inputs["precipitation_counts"], inputs["latitude"], inputs["longitude"], chunks=CHUNKS))})
    with pytest.raises(KeyError, match="TMP_2maboveground"):
        TemperatureExtractor(plain, sampling_map, duration_hours=DURATION)
    celsius = ChunkCache(tmp_path / "celsius")
    objects = _rewrite_temperature_units(synthetic_store(
        YEAR, first, inputs["precipitation_counts"], inputs["latitude"], inputs["longitude"], chunks=CHUNKS,
        temperature_counts=inputs["temperature_counts"]), "degC")
    celsius.write_snapshot({YEAR: synthetic_cache(celsius, YEAR, objects)})
    with pytest.raises(ValueError, match="units"):
        TemperatureExtractor(celsius, sampling_map, duration_hours=DURATION)
    with pytest.raises(ValueError, match="band_count=72"):
        TemperatureExtractor(reference_cache, sampling_map)
    with pytest.raises(ValueError, match="SamplingMap"):
        TemperatureExtractor(reference_cache, "map", duration_hours=DURATION)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="workers"):
        TemperatureExtractor(reference_cache, sampling_map, duration_hours=DURATION, workers=0)
    extractor = TemperatureExtractor(reference_cache, sampling_map, duration_hours=DURATION)
    assert (extractor.sampling_map, extractor.duration_hours, extractor.workers) == (sampling_map, DURATION, 1)
    with pytest.raises(ValueError, match="whole hour"):
        extractor.extract("2015-12-31T20:30")
    with pytest.raises(ValueError, match="No present store"):
        extractor.extract("2016-01-01T03")


def test_extracted_temperature_validates_and_holds_read_only_views() -> None:
    """The field refuses inconsistent arrays and counts, and exposes read-only arrays."""
    kelvin = np.full((2, 2, 3), 280.0)
    kelvin[:, 0, 0] = np.nan
    kelvin[1, 1, 2] = np.nan
    observed = np.ones((2, 3), dtype=bool)
    observed[0, 0] = False
    field = ExtractedTemperature("2015-12-31T20", kelvin, -2, 421, observed, 3)
    assert (field.steps, field.rows, field.columns, field.extent) == (2, 2, 3, (-2, 421, 3, 2))
    assert field.start == np.datetime64("2015-12-31T20:00:00", "s")
    assert not field.kelvin.flags.writeable and not field.observed.flags.writeable
    for changes, message in (({"kelvin": kelvin.astype(np.float32)}, "float64"),
                             ({"kelvin": -kelvin}, "positive"),
                             ({"missing_cells": 2}, "NaN values"),
                             ({"observed": np.ones((2, 3), dtype=bool)}, "exactly the cells"),
                             ({"observed": observed[:1]}, "shape"),
                             ({"lower_left_x": 1.5}, "lower_left_x")):
        fields = {"start": "2015-12-31T20", "kelvin": kelvin, "lower_left_x": -2, "lower_left_y": 421,
                  "observed": observed, "missing_cells": 3, **changes}
        with pytest.raises(ValueError, match=message):
            ExtractedTemperature(**fields)


def test_the_committed_map_is_the_map_this_environment_builds(tmp_path: Path) -> None:
    """``make_sampling_map.py`` rebuilds the committed map's cells, labels and transform with this GDAL."""
    pytest.importorskip("rasterio")
    pytest.importorskip("rioxarray")
    pytest.importorskip("shapely")
    import importlib.util

    spec = importlib.util.spec_from_file_location("make_sampling_map", FIXTURES / "make_sampling_map.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    from stochastics.gridded.mirror.extract import build_sampling_map
    from stochastics.gridded.scan_geometry import SourceFile

    inputs = _inputs()
    domain = FIXTURES / "domain.geojson"
    grid = module.domain_grid(inputs["latitude"], inputs["longitude"], domain)
    built = build_sampling_map(module.scan_geometry(grid, SourceFile.from_path(domain)), domain, inputs["latitude"],
                               inputs["longitude"], band_count=DURATION)
    committed = read_sampling_map(FIXTURES / "test-domain.shg4k")
    assert np.array_equal(built.source_index, committed.source_index)
    # The cells hold under every GDAL build; the transform and the geometry fingerprint carry the last digits of the
    # GDAL/PROJ build's projection arithmetic and of the platform's C runtime, so they are compared exactly only on
    # the export platform under the build that recorded the map (the rules of tests/pins.py, keyed here by the map's
    # own environment record).
    import rasterio
    from pins import ON_EXPORT_PLATFORM

    if not ON_EXPORT_PLATFORM:
        pytest.skip("the transform and fingerprint are pinned on the export platform, whose C runtime recorded them "
                    "(the cells above match exactly)")
    recording_gdal = committed.environment["gdal"]
    if rasterio.__gdal_version__ != recording_gdal:
        pytest.skip(f"the transform and fingerprint are pinned under GDAL {recording_gdal}; this environment has "
                    f"GDAL {rasterio.__gdal_version__} (the cells above match exactly)")
    assert (built.extent, built.transform, built.grid) == (committed.extent, committed.transform, committed.grid)
    assert built.geometry_fingerprint == committed.geometry_fingerprint


def test_storm_blocks_mark_their_missing_depths(reference_cache: ChunkCache, sampling_map: Any) -> None:
    """A block's missing mask marks exactly the undefined cells of stormhub's records; inconsistent masks are refused."""
    from stochastics.gridded.mirror.extract import ExtractedStorm

    headers, cells = _reference("storm-a")
    records = [index for index, header in enumerate(headers) if "/PRECIPITATION/" in header["pathname"]]
    block = StormExtractor(reference_cache, sampling_map, duration_hours=DURATION, depth_unit="mm").extract(
        STARTS["storm-a"])
    assert block.missing_mask is not None and not block.missing_mask.flags.writeable
    undefined = np.stack([cells[f"record_{index}"] == DSS_UNDEFINED for index in records])
    assert np.array_equal(block.missing_mask, undefined)
    assert int(block.missing_mask.sum()) == block.fill_cells
    fields = {"start": block.start, "depths": block.depths, "lower_left_x": block.lower_left_x,
              "lower_left_y": block.lower_left_y, "observed": block.observed, "fill_cells": block.fill_cells,
              "depth_unit": "mm", "missing_observed_values": block.missing_observed_values}
    assert ExtractedStorm(**fields).missing_mask is None
    fewer = block.missing_mask.copy()
    fewer[tuple(np.argwhere(fewer)[0])] = False
    for mask, message in ((block.missing_mask[:1], "shape"), (block.missing_mask.astype(np.int8), "boolean"),
                          (fewer, "fill_cells"), (np.ones_like(block.missing_mask), "fill_cells")):
        with pytest.raises(ValueError, match=message):
            ExtractedStorm(**fields, missing_mask=mask)
    shifted = np.roll(block.missing_mask, 1, axis=0)
    with pytest.raises(ValueError, match="observed|not zero"):
        ExtractedStorm(**fields, missing_mask=shifted)
