"""Tests for 4-km SHG sampling maps and stormhub-compatible storm blocks: artifacts, extraction, and the map construction."""

from __future__ import annotations

import datetime
import hashlib
import json
import math
import shutil
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import numpy as np
import pytest

pytest.importorskip("zstandard")

from stochastics.gridded.cache import ChunkCache, inputs_fingerprint
from stochastics.gridded.conventions import FILL_VALUE, SCALE_FACTOR
from stochastics.gridded.scan_geometry import (
    BinaryKernel,
    FractionKernel,
    GeometryGrid,
    GeometryProbe,
    ScanGeometry,
    SourceFile,
)
from stochastics.gridded.mirror.extract import (
    DEPTH_UNITS,
    MAX_BAND_COUNT,
    SAMPLING_MAP_CONTRACT,
    SHG_CELL_SIZE,
    SHG_WKT,
    SamplingMap,
    ExtractedStorm,
    StormExtractor,
    build_sampling_map,
    extract_storms,
    read_sampling_map,
    write_sampling_map,
)
from stochastics.gridded.stamps import MissingChunkError, StampReader

pytestmark = pytest.mark.filterwarnings("ignore:Use `@` matmul instead of `\\*` mul operator:PendingDeprecationWarning")

Store = Callable[..., dict[str, bytes]]
Put = Callable[..., dict[str, str]]
HOUR = np.timedelta64(3600, "s")
STEP = 1.0 / 120.0
LAT0, LON0 = 46.0, -121.5
LATITUDES = LAT0 + STEP * np.arange(40)
LONGITUDES = LON0 + STEP * np.arange(50)
CHUNKS = (12, 16, 32)
FIRST_1980 = "1980-12-28T00"
FIRST_1981 = "1981-01-01T00"
STAMPS_1980, STAMPS_1981 = 96, 60
DURATION = 6
GRID = GeometryGrid(lat_index0=3, lon_index0=5, rows=31, columns=37, lat_first=float(LATITUDES[3]),
                    lon_first=float(LONGITUDES[5]), resolution_x=STEP, resolution_y=STEP)
"""The label window of ``DOMAIN_RING``, whose every row and column the polygon touches."""

# Rings are written in cell units: column u and row v, where the store cell in row v and column u is centered on
# (u, v). Every edge lies 0.3 of a cell inside a grid cell, so no cell is touched by an edge on a cell boundary.
DOMAIN_RING = ((4.8, 2.8), (41.8, 2.8), (41.8, 22.8), (30.8, 22.8), (30.8, 33.8), (4.8, 33.8), (4.8, 2.8))
SECOND_PART = ((44.8, 35.8), (47.8, 35.8), (47.8, 37.8), (44.8, 37.8), (44.8, 35.8))


def _positions(ring: tuple[tuple[float, float], ...]) -> list[list[float]]:
    """Return a ring given in cell units as GeoJSON longitude and latitude positions."""
    return [[float(LON0 + column * STEP), float(LAT0 + row * STEP)] for column, row in ring]


def _write_domain(path: Path, geometry: dict[str, Any]) -> Path:
    """Write a GeoJSON FeatureCollection holding one feature with the given geometry."""
    document = {"type": "FeatureCollection", "features": [{"type": "Feature", "properties": {}, "geometry": geometry}]}
    path.write_text(json.dumps(document), encoding="utf-8")
    return path


def _geometry(grid: GeometryGrid, domain: SourceFile) -> ScanGeometry:
    """Return a scan geometry over a grid with a two-by-two kernel whose every placement is valid."""
    mask = np.ones((2, 2), dtype=bool)
    placements = np.ones((grid.rows - 1, grid.columns - 1), dtype=bool)
    stride4 = np.zeros_like(placements)
    stride4[::4, ::4] = True
    return ScanGeometry(grid=grid, domain=domain, watershed=SourceFile("watershed.geojson", "a" * 64),
                        probe=GeometryProbe(1980, "1980-05-01T00:00:00", "1980-05-04T00:00:00", 73),
                        valid_cells=np.ones(grid.shape, dtype=bool),
                        binary=BinaryKernel(mask, 0, 0, placements, stride4),
                        fraction=FractionKernel(mask.astype(np.float64), 0, 0, 4.0, placements),
                        watershed_centroid=(-121.4, 46.1))


def _coordinates_sha256(grid: GeometryGrid) -> str:
    """Return the digest of the grid's latitudes followed by its longitudes as little-endian binary64 bytes."""
    latitudes = LATITUDES[grid.lat_index0 : grid.lat_index0 + grid.rows].astype("<f8")
    longitudes = LONGITUDES[grid.lon_index0 : grid.lon_index0 + grid.columns].astype("<f8")
    return hashlib.sha256(latitudes.tobytes() + longitudes.tobytes()).hexdigest()


def _source_index() -> np.ndarray:
    """Return a seeded seven-by-nine index array with unsampled cells and one domain cell sampled twice."""
    rng = np.random.default_rng(20260914)
    index = rng.integers(0, GRID.rows * GRID.columns, size=(7, 9)).astype(np.int32)
    index[0, :3] = -1
    index[6, 8] = -1
    index[3, 4] = index[2, 2]
    return index


def _map(**changes: Any) -> SamplingMap:
    """Return a sampling map of ``GRID`` for ``DURATION``-hour windows, with fields replaced by ``changes``."""
    fields: dict[str, Any] = {
        "domain": SourceFile("domain.geojson", "d" * 64), "grid": GRID, "geometry_fingerprint": "e" * 64,
        "coordinates_sha256": _coordinates_sha256(GRID), "band_count": DURATION, "lower_left_x": -560,
        "lower_left_y": 610, "transform": (4000.0, 0.0, -2240000.5, 0.0, -4000.0, 2468000.25),
        "source_index": _source_index(), "environment": {"gdal": "test"},
    }
    fields.update(changes)
    return SamplingMap(**fields)


def _sampled_store_cells(sampling_map: SamplingMap) -> tuple[np.ndarray, np.ndarray]:
    """Return the store latitude and longitude indices of the domain cells that a map samples."""
    index = sampling_map.source_index[sampling_map.source_index >= 0].astype(np.int64)
    grid = sampling_map.grid
    return grid.lat_index0 + index // grid.columns, grid.lon_index0 + index % grid.columns


def _counts(stamps: int, seed: int) -> np.ndarray:
    """Return seeded counts over the whole positive int16 range with about one fill count in twenty."""
    rng = np.random.default_rng(seed)
    counts = rng.integers(0, 32768, size=(stamps, LATITUDES.size, LONGITUDES.size)).astype(np.int16)
    counts[rng.random(counts.shape) < 0.05] = FILL_VALUE
    return counts


def _cache(root: Path, synthetic_store: Store, synthetic_cache: Put, counts_1980: np.ndarray,
           counts_1981: np.ndarray | None = None, absent: tuple[tuple[int, str], ...] = (),
           missing: tuple[tuple[int, str], ...] = ()) -> ChunkCache:
    """Write the 1980 store, and the 1981 store when its counts are given, into a new cache with a snapshot."""
    cache = ChunkCache(root)
    entries = {}
    for year, first, counts in ((1980, FIRST_1980, counts_1980), (1981, FIRST_1981, counts_1981)):
        if counts is None:
            continue
        objects = synthetic_store(year, first, counts, LATITUDES, LONGITUDES, chunks=CHUNKS)
        entries[year] = synthetic_cache(cache, year, objects, absent=[key for y, key in absent if y == year],
                                        missing=[key for y, key in missing if y == year])
    cache.write_snapshot(entries)
    return cache


def _expected(cache: ChunkCache, sampling_map: SamplingMap, start: object, depth_unit: str
              ) -> tuple[np.ndarray, np.ndarray, int]:
    """Return the depths, observed cells, and fill count of a window, read with ``StampReader`` and the contract arithmetic."""
    reader = StampReader(cache, sampling_map.grid.window)
    index = sampling_map.source_index.reshape(-1).astype(np.int64)
    layers = []
    for hour in range(1, sampling_map.band_count + 1):
        frame = reader.frame(np.datetime64(start, "s") + hour * HOUR)
        cells = np.full(index.size, FILL_VALUE, dtype=np.int16)
        cells[index >= 0] = frame.reshape(-1)[index[index >= 0]]
        if np.all(cells == FILL_VALUE):
            break
        layers.append(cells)
    counts = np.stack(layers)
    missing = counts == FILL_VALUE
    millimetres = np.where(missing, 0.0, counts.astype(np.float64) * SCALE_FACTOR).astype(np.float32)
    depths = millimetres if depth_unit == "mm" else (millimetres.astype(np.float64) / 25.4).astype(np.float32)
    return (depths.reshape(len(layers), *sampling_map.shape), (~missing.all(axis=0)).reshape(sampling_map.shape),
            int(np.count_nonzero(missing)))


def _bitwise_equal(first: np.ndarray, second: np.ndarray) -> bool:
    """Return True when two float32 arrays have the same shape and identical bits."""
    return first.shape == second.shape and np.array_equal(first.view(np.uint32), second.view(np.uint32))


@pytest.fixture
def two_stores(tmp_path: Path, synthetic_store: Store, synthetic_cache: Put) -> ChunkCache:
    """Return a cache holding consecutive 1980 and 1981 stores of seeded counts."""
    return _cache(tmp_path / "cache", synthetic_store, synthetic_cache, _counts(STAMPS_1980, 1),
                  _counts(STAMPS_1981, 2))


@pytest.mark.parametrize("depth_unit", DEPTH_UNITS)
def test_extract_gathers_the_sampled_cells_of_every_stamp(two_stores: ChunkCache, depth_unit: str) -> None:
    """Blocks hold the sampled counts in the contract arithmetic, within one store and across two stores."""
    sampling_map = _map()
    extractor = StormExtractor(two_stores, sampling_map, duration_hours=DURATION, depth_unit=depth_unit)
    starts = ("1980-12-28T00", "1980-12-31T20", np.datetime64("1980-12-30T05"), datetime.datetime(1981, 1, 2, 3))
    for start in starts:
        block = extractor.extract(start)
        depths, observed, fill_cells = _expected(two_stores, sampling_map, start, depth_unit)
        assert block.steps == DURATION
        assert _bitwise_equal(block.depths, depths)
        assert np.array_equal(block.observed, observed)
        assert block.fill_cells == fill_cells
        assert block.extent == sampling_map.extent == (-560, 610, 9, 7)
        assert block.depth_unit == depth_unit
        assert block.start == np.datetime64(start, "s")
    assert extractor.sampling_map is sampling_map
    assert (extractor.duration_hours, extractor.depth_unit) == (DURATION, depth_unit)


def test_grid_counts_hold_the_counts_extract_decodes_over_any_span(two_stores: ChunkCache) -> None:
    """Raw counts on the output grid decode to the storm block, and a span need not be the storm duration."""
    sampling_map = _map()
    extractor = StormExtractor(two_stores, sampling_map, duration_hours=DURATION, depth_unit="mm")
    block = extractor.extract("1980-12-30T05")
    stamps, counts = extractor.grid_counts("1980-12-30T05", DURATION)
    assert stamps[0] == np.datetime64("1980-12-30T06", "s")
    assert counts.shape == (DURATION, *sampling_map.shape) and counts.dtype == np.int16
    decoded = np.where(counts == FILL_VALUE, 0.0, counts.astype(np.float64) * SCALE_FACTOR).astype(np.float32)
    assert _bitwise_equal(decoded, block.depths)
    stamps, longer = extractor.grid_counts("1980-12-30T05", 2 * DURATION + 1)
    assert longer.shape[0] == stamps.size == 2 * DURATION + 1
    assert np.array_equal(longer[:DURATION], counts)
    _, later = extractor.grid_counts(stamps[DURATION - 1], 1)
    assert np.array_equal(later[0], longer[DURATION])


def test_a_reader_gathering_through_the_sampled_tiles_gets_the_grid_counts(two_stores: ChunkCache) -> None:
    """Decompressing the chunks and gathering them through the public layout gives the counts of ``grid_counts``."""
    import zstandard

    from stochastics.gridded.decode import decode_chunk_into

    sampling_map = _map()
    extractor = StormExtractor(two_stores, sampling_map, duration_hours=DURATION)
    stamps, expected = extractor.grid_counts("1980-12-30T05", 2 * DURATION + 1)
    counts = np.full((stamps.size, extractor.sampled_cells + 1), FILL_VALUE, dtype=np.int16)
    done = np.zeros(stamps.size, dtype=bool)
    for store in extractor.stores:
        spec = store.spec
        frame = spec.chunks[1] * spec.chunks[2]
        buffer, decompressor = np.empty(int(np.prod(spec.chunks)), dtype=spec.dtype), zstandard.ZstdDecompressor()
        steps = np.flatnonzero(np.isin(stamps, store.times) & ~done)
        index = np.searchsorted(store.times, stamps[steps])
        for time_chunk in np.unique(index // spec.chunks[0]).tolist():
            chosen = index // spec.chunks[0] == time_chunk
            for row, column, positions, offsets in extractor.sampled_tiles(spec):
                data = two_stores.read_object(store.year, spec.chunk_key((time_chunk, row, column)))
                if data is not None:
                    values = decode_chunk_into(data, spec, buffer, decompressor).reshape(spec.chunks[0], frame)
                    counts[steps[chosen][:, None], positions] = values[index[chosen] - time_chunk * spec.chunks[0]][:, offsets]
        done[steps] = True
    assert done.all()
    assert np.array_equal(extractor.to_grid(counts), expected)
    assert [store.year for store in extractor.stores] == sorted(store.year for store in extractor.stores)


def test_grid_counts_refuse_a_span_of_no_hours(two_stores: ChunkCache) -> None:
    """A span holds at least one hour."""
    with pytest.raises(ValueError, match="hours"):
        StormExtractor(two_stores, _map(), duration_hours=DURATION).grid_counts("1980-12-30T05", 0)


def test_unsampled_cells_hold_zero_and_are_never_observed(two_stores: ChunkCache) -> None:
    """Cells that sample no domain cell hold zero depth, count as fill at every step, and are not observed."""
    block = StormExtractor(two_stores, _map(), duration_hours=DURATION).extract("1980-12-31T20")
    unsampled = _source_index() < 0
    assert np.all(block.depths[:, unsampled] == 0.0)
    assert not block.observed[unsampled].any()
    assert block.fill_cells >= DURATION * int(np.count_nonzero(unsampled))


def test_block_ends_before_the_first_stamp_without_data(tmp_path: Path, synthetic_store: Store,
                                                        synthetic_cache: Put) -> None:
    """The block stops at the first stamp at which every sampled cell is missing, even when later stamps hold data."""
    sampling_map = _map()
    rows, columns = _sampled_store_cells(sampling_map)
    counts = _counts(STAMPS_1980, 3)
    counts[51, rows, columns] = FILL_VALUE  # 1980-12-30T03: only unsampled cells hold data
    cache = _cache(tmp_path / "cache", synthetic_store, synthetic_cache, counts)
    block = StormExtractor(cache, sampling_map, duration_hours=DURATION).extract("1980-12-30T00")
    depths, observed, fill_cells = _expected(cache, sampling_map, "1980-12-30T00", "in")
    assert block.steps == 2
    assert _bitwise_equal(block.depths, depths)
    assert np.array_equal(block.observed, observed)
    assert block.fill_cells == fill_cells


def test_first_stamp_without_data_is_refused(tmp_path: Path, synthetic_store: Store, synthetic_cache: Put) -> None:
    """A window whose first stamp has no data in any sampled cell has no stormhub grid and is refused."""
    sampling_map = _map()
    rows, columns = _sampled_store_cells(sampling_map)
    counts = _counts(STAMPS_1980, 4)
    counts[49, rows, columns] = FILL_VALUE
    cache = _cache(tmp_path / "cache", synthetic_store, synthetic_cache, counts)
    with pytest.raises(ValueError, match="writes no grid"):
        StormExtractor(cache, sampling_map, duration_hours=DURATION).extract("1980-12-30T00")


def test_negative_counts_are_refused(tmp_path: Path, synthetic_store: Store, synthetic_cache: Put) -> None:
    """A negative count other than the fill value is refused, as the DSS reader refuses negative depths."""
    sampling_map = _map()
    rows, columns = _sampled_store_cells(sampling_map)
    counts = _counts(STAMPS_1980, 5)
    counts[50, rows[0], columns[0]] = -5
    cache = _cache(tmp_path / "cache", synthetic_store, synthetic_cache, counts)
    with pytest.raises(ValueError, match="negative"):
        StormExtractor(cache, sampling_map, duration_hours=DURATION).extract("1980-12-30T00")


def test_absent_chunks_read_as_fill_and_enter_the_inputs(tmp_path: Path, synthetic_store: Store,
                                                          synthetic_cache: Put) -> None:
    """A chunk recorded absent reads as fill, and the extractor records it absent for the inputs fingerprint."""
    sampling_map = _map()
    rows, columns = _sampled_store_cells(sampling_map)
    key = f"APCP_surface/4.{rows[0] // CHUNKS[1]}.{columns[0] // CHUNKS[2]}"
    cache = _cache(tmp_path / "cache", synthetic_store, synthetic_cache, _counts(STAMPS_1980, 6),
                   absent=((1980, key),))
    extractor = StormExtractor(cache, sampling_map, duration_hours=DURATION)
    block = extractor.extract("1980-12-30T00")
    depths, observed, fill_cells = _expected(cache, sampling_map, "1980-12-30T00", "in")
    assert _bitwise_equal(block.depths, depths)
    assert np.array_equal(block.observed, observed)
    assert block.fill_cells == fill_cells
    assert (1980, key, "absent") in extractor.input_entries()


def test_chunks_that_are_not_cached_raise(tmp_path: Path, synthetic_store: Store, synthetic_cache: Put) -> None:
    """A chunk that is neither cached nor recorded absent raises MissingChunkError."""
    sampling_map = _map()
    rows, columns = _sampled_store_cells(sampling_map)
    key = f"APCP_surface/4.{rows[0] // CHUNKS[1]}.{columns[0] // CHUNKS[2]}"
    cache = _cache(tmp_path / "cache", synthetic_store, synthetic_cache, _counts(STAMPS_1980, 7),
                   missing=((1980, key),))
    for workers in (1, 3):
        with pytest.raises(MissingChunkError, match="fetch it first"):
            StormExtractor(cache, sampling_map, duration_hours=DURATION, workers=workers).extract("1980-12-30T00")


@pytest.mark.parametrize("start", ["1981-01-03T08", "1980-12-27T20"])
def test_windows_with_stamps_no_store_holds_are_refused(two_stores: ChunkCache, start: str) -> None:
    """Every stamp of a window must be held by a store, since a build with fewer stamps reprojects differently."""
    with pytest.raises(ValueError, match="No present store holds stamp"):
        StormExtractor(two_stores, _map(), duration_hours=DURATION).extract(start)


@pytest.mark.parametrize("start", ["1980-12-30T00:30", np.datetime64("NaT", "s"), 3600, "not a time",
                                   datetime.datetime(1980, 12, 30, tzinfo=datetime.timezone.utc)])
def test_window_starts_must_be_naive_whole_hours(two_stores: ChunkCache, start: object) -> None:
    """Starts that are not naive whole hours are refused."""
    with pytest.raises(ValueError, match="window start"):
        StormExtractor(two_stores, _map(), duration_hours=DURATION).extract(start)


def test_extractor_construction_checks_its_inputs(tmp_path: Path, two_stores: ChunkCache) -> None:
    """The extractor refuses a foreign map, a duration or unit it cannot honour, other coordinates, and an empty cache."""
    with pytest.raises(ValueError, match="SamplingMap"):
        StormExtractor(two_stores, "map", duration_hours=DURATION)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="band_count=5"):
        StormExtractor(two_stores, _map(), duration_hours=5)
    with pytest.raises(ValueError, match="depth_unit"):
        StormExtractor(two_stores, _map(), duration_hours=DURATION, depth_unit="cm")
    with pytest.raises(ValueError, match="coordinates"):
        StormExtractor(two_stores, _map(coordinates_sha256="f" * 64), duration_hours=DURATION)
    with pytest.raises(ValueError, match="lists no present store"):
        StormExtractor(ChunkCache(tmp_path / "empty"), _map(), duration_hours=DURATION)


def test_extract_storms_yields_blocks_lazily_in_order(two_stores: ChunkCache) -> None:
    """``extract_storms`` is a generator that raises on iteration and yields one block per start in order."""
    starts = ["1980-12-31T20", "1980-12-28T00", "1981-01-02T03"]
    iterator = extract_storms(two_stores, _map(), iter(starts), duration_hours=DURATION, depth_unit="mm")
    assert isinstance(iterator, Iterator)
    blocks = list(iterator)
    assert [block.start for block in blocks] == [np.datetime64(start, "s") for start in starts]
    assert all(block.depth_unit == "mm" for block in blocks)
    extractor = StormExtractor(two_stores, _map(), duration_hours=DURATION, depth_unit="mm")
    for block, again in zip(blocks, extractor.storms(starts)):
        assert _bitwise_equal(block.depths, again.depths)
    refused = extract_storms(two_stores, _map(), starts, duration_hours=5)
    with pytest.raises(ValueError, match="band_count"):
        next(refused)


def test_workers_extract_identical_storms_and_inputs(two_stores: ChunkCache) -> None:
    """Reading and decompressing chunks in several threads changes neither the storms nor the recorded inputs."""
    starts = ["1980-12-31T20", "1980-12-28T00", "1981-01-02T03"]
    serial = StormExtractor(two_stores, _map(), duration_hours=DURATION)
    threaded = StormExtractor(two_stores, _map(), duration_hours=DURATION, workers=3)
    assert (serial.workers, threaded.workers) == (1, 3)
    for one, many in zip(serial.storms(starts), threaded.storms(starts), strict=True):
        assert _bitwise_equal(one.depths, many.depths)
        assert np.array_equal(one.observed, many.observed) and one.fill_cells == many.fill_cells
    assert serial.input_entries() == threaded.input_entries()
    assert len(list(extract_storms(two_stores, _map(), starts, duration_hours=DURATION, workers=2))) == 3
    for workers in (0, True, 1.5):
        with pytest.raises(ValueError, match="workers"):
            StormExtractor(two_stores, _map(), duration_hours=DURATION, workers=workers)  # type: ignore[arg-type]


def test_input_entries_name_every_object_read(two_stores: ChunkCache) -> None:
    """Input entries cover the stores' metadata and coordinates and exactly the chunks that hold sampled cells."""
    sampling_map = _map()
    extractor = StormExtractor(two_stores, sampling_map, duration_hours=DURATION)
    for year in (1980, 1981):
        assert (year, ".zmetadata", two_stores.object_record(year, ".zmetadata").sha256) in extractor.input_entries()
        assert {"latitude/0", "longitude/0", "time/0"} <= {key for y, key, _ in extractor.input_entries() if y == year}
    extractor.extract("1980-12-31T20")
    rows, columns = _sampled_store_cells(sampling_map)
    spatial = {(int(row) // CHUNKS[1], int(column) // CHUNKS[2]) for row, column in zip(rows, columns)}
    expected = {(1980, f"APCP_surface/7.{y}.{x}") for y, x in spatial} | {(1981, f"APCP_surface/0.{y}.{x}")
                                                                          for y, x in spatial}
    entries = extractor.input_entries()
    assert {(year, key) for year, key, _ in entries if key.startswith("APCP_surface/")} == expected
    assert all(digest == two_stores.object_record(year, key).sha256 for year, key, digest in entries)
    assert len(inputs_fingerprint(entries)) == 64


def test_extracted_storm_holds_read_only_views_and_places_its_footprint() -> None:
    """Blocks keep read-only views of their arrays, report their extent, and place their footprint on a grid."""
    depths = np.zeros((2, 3, 4), dtype=np.float32)
    observed = np.ones((3, 4), dtype=bool)
    block = ExtractedStorm(start="2015-12-07T00", depths=depths, lower_left_x=-562, lower_left_y=616, observed=observed,
                       fill_cells=5)
    assert (block.steps, block.rows, block.columns) == (2, 3, 4)
    assert block.extent == (-562, 616, 4, 3)
    assert block.footprint(-570, 600) == (16, 8)
    assert block.start == np.datetime64("2015-12-07T00:00:00", "s") and block.depth_unit == "in"
    assert not block.depths.flags.writeable and not block.observed.flags.writeable
    assert depths.flags.writeable
    for changes, message in (({"depths": depths.astype(np.float64)}, "float32"),
                             ({"depths": np.zeros((0, 3, 4), dtype=np.float32)}, "no empty dimension"),
                             ({"observed": np.ones((4, 3), dtype=bool)}, "observed"),
                             ({"fill_cells": 25}, "at most 24"), ({"depth_unit": "cm"}, "depth_unit"),
                             ({"start": "2015-12-07T00:15"}, "whole hour"), ({"lower_left_x": True}, "integer")):
        fields: dict[str, Any] = {"start": "2015-12-07T00", "depths": depths, "lower_left_x": -562,
                                  "lower_left_y": 616, "observed": observed, "fill_cells": 5}
        fields.update(changes)
        with pytest.raises(ValueError, match=message):
            ExtractedStorm(**fields)
    with pytest.raises(ValueError, match="integer"):
        block.footprint(1.5, 0)  # type: ignore[arg-type]


def _canonical_sha256(document: dict[str, Any]) -> str:
    """Return the SHA-256 of a document's canonical JSON, written independently of the module."""
    text = json.dumps(document, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def test_sampling_map_round_trips_with_identical_bytes(tmp_path: Path) -> None:
    """Writing equal maps gives identical files that read back to the same map and fingerprint."""
    sampling_map = _map()
    first = write_sampling_map(tmp_path / "basin.shg4k", sampling_map)
    second = write_sampling_map(tmp_path / "copy" / "basin.shg4k", sampling_map)
    for name in ("shg4k.json", "arrays.npz"):
        assert (first / name).read_bytes() == (second / name).read_bytes()
    document = json.loads((first / "shg4k.json").read_text(encoding="utf-8"))
    assert document["contract"] == SAMPLING_MAP_CONTRACT and document["version"] == "1.0"
    assert document["shg_grid"] == {"lower_left_x": -560, "lower_left_y": 610, "rows": 7, "columns": 9,
                                    "cell_size": SHG_CELL_SIZE, "transform": [4000.0, 0.0, -2240000.5, 0.0, -4000.0,
                                                                              2468000.25],
                                    "sampled_cells": 59}
    assert document["arrays_sha256"] == hashlib.sha256((first / "arrays.npz").read_bytes()).hexdigest()
    assert document["fingerprint"] == _canonical_sha256({k: v for k, v in document.items() if k != "fingerprint"})
    assert document == sampling_map.document()
    with np.load(first / "arrays.npz", allow_pickle=False) as archive:
        assert archive.files == ["source_index"]
        assert archive["source_index"].dtype == np.dtype("<i4")
    loaded = read_sampling_map(first)
    assert np.array_equal(loaded.source_index, sampling_map.source_index)
    assert not loaded.source_index.flags.writeable
    assert loaded.fingerprint == sampling_map.fingerprint == document["fingerprint"]
    assert (loaded.grid, loaded.domain, loaded.extent) == (GRID, sampling_map.domain, (-560, 610, 9, 7))
    assert dict(loaded.environment) == {"gdal": "test"}


def _rewrite(source: Path, target: Path, change: Callable[[dict[str, Any]], None], refingerprint: bool = True) -> Path:
    """Copy a map artifact, change its JSON document, and optionally recompute the recorded fingerprint."""
    shutil.copytree(source, target)
    document = json.loads((target / "shg4k.json").read_text(encoding="utf-8"))
    change(document)
    if refingerprint:
        document["fingerprint"] = _canonical_sha256({k: v for k, v in document.items() if k != "fingerprint"})
    (target / "shg4k.json").write_text(json.dumps(document), encoding="utf-8")
    return target


def _missing_arrays(source: Path, target: Path) -> Path:
    """Copy a map artifact without its ``arrays.npz``."""
    shutil.copytree(source, target)
    (target / "arrays.npz").unlink()
    return target


def test_read_sampling_map_rejects_changed_or_foreign_artifacts(tmp_path: Path) -> None:
    """The reader verifies names, files, digests, identifiers, recorded counts, and the fingerprint."""
    path = write_sampling_map(tmp_path / "basin.shg4k", _map())
    with pytest.raises(ValueError, match=r"<name>\.shg4k"):
        read_sampling_map(tmp_path / "basin.geometry")
    with pytest.raises(FileNotFoundError, match="arrays.npz"):
        read_sampling_map(_missing_arrays(path, tmp_path / "b" / "basin.shg4k"))
    other = write_sampling_map(tmp_path / "other" / "basin.shg4k", _map(lower_left_x=-561,
                                                                         source_index=np.zeros((2, 2), dtype=np.int32)))
    swapped = tmp_path / "c" / "basin.shg4k"
    shutil.copytree(path, swapped)
    shutil.copyfile(other / "arrays.npz", swapped / "arrays.npz")
    with pytest.raises(ValueError, match="arrays_sha256"):
        read_sampling_map(swapped)
    cases: list[tuple[Callable[[dict[str, Any]], None], bool, str]] = [
        (lambda document: document.update(fingerprint="0" * 64), False, "fingerprint"),
        (lambda document: document.update(contract="stochastics.forcing.scan-geometry"), True, "contract"),
        (lambda document: document.update(version="2.0"), True, "major version"),
        (lambda document: document["shg_grid"].update(rows=8), True, r"shg_grid\.rows"),
        (lambda document: document["shg_grid"].update(cell_size=1000.0), True, r"shg_grid\.cell_size"),
        (lambda document: document.pop("band_count"), True, "band_count is missing"),
    ]
    for number, (change, refingerprint, message) in enumerate(cases):
        with pytest.raises(ValueError, match=message):
            read_sampling_map(_rewrite(path, tmp_path / f"case{number}" / "basin.shg4k", change, refingerprint))
    extended = _rewrite(path, tmp_path / "extended" / "basin.shg4k", lambda document: document.update(note="later"))
    assert read_sampling_map(extended).fingerprint == read_sampling_map(path).fingerprint


@pytest.mark.parametrize("changes, message", [
    ({"source_index": np.full((2, 2), -1, dtype=np.int32)}, "at least one domain cell"),
    ({"source_index": np.array([[0, GRID.rows * GRID.columns]], dtype=np.int32)}, "from -1 to 1146"),
    ({"source_index": np.array([[-2, 0]], dtype=np.int32)}, "from -1 to 1146"),
    ({"source_index": np.zeros((2, 2), dtype=np.float64)}, "integer array"),
    ({"source_index": np.zeros(4, dtype=np.int32)}, "two-dimensional"),
    ({"band_count": 0}, "at least 1"),
    ({"band_count": MAX_BAND_COUNT + 1}, "at most 144"),
    ({"band_count": True}, "integer"),
    ({"lower_left_y": 2.5}, "integer"),
    ({"transform": (1.0, 2.0)}, "six numbers"),
    ({"transform": (1.0, 0.0, 3.0, 0.0, -1.0, float("nan"))}, "finite"),
    ({"environment": {"gdal": 3}}, "version strings"),
    ({"geometry_fingerprint": "A" * 64}, "hexadecimal"),
    ({"grid": "grid"}, "GeometryGrid"),
    ({"domain": "domain"}, "SourceFile"),
])
def test_sampling_map_rejects_invalid_fields(changes: dict[str, Any], message: str) -> None:
    """Construction refuses fields that violate the documented constraints."""
    with pytest.raises(ValueError, match=message):
        _map(**changes)


def _stormhub_reference(counts: np.ndarray, first_stamp: str, start: str, domain: dict[str, Any]
                        ) -> tuple[np.ndarray, tuple[int, int]]:
    """Return a window's inch depths and lower-left SHG cell through the steps of a stormhub DSS build and its reader.

    The decoded fields over the domain bounds are clipped with rioxarray, reprojected with ``SHG_WKT`` at
    4000 metres, flipped to put the south edge first, stored until the first grid without data (which HEC-DSS
    cannot summarize), filled with the DSS undefined value, cast to binary32, read back as millimetres with
    fill turned to zero, and divided by 25.4.
    """
    import rioxarray  # noqa: F401
    import shapely.geometry
    import xarray

    from stochastics.gridded.mirror.geometry import label_window

    polygon = shapely.geometry.Polygon(domain["coordinates"][0][0], domain["coordinates"][0][1:])
    window = label_window(LATITUDES, LONGITUDES, polygon.bounds)
    offset = int((np.datetime64(start, "s") - np.datetime64(first_stamp, "s")) // HOUR)
    stamps = slice(offset + 1, offset + DURATION + 1)
    data = counts[stamps, window.lat_start : window.lat_stop, window.lon_start : window.lon_stop]
    field = xarray.DataArray(np.where(data == FILL_VALUE, np.nan, data.astype(np.float64) * SCALE_FACTOR),
                             dims=("time", "latitude", "longitude"),
                             coords={"time": np.datetime64(start, "ns") + np.arange(1, DURATION + 1) * HOUR,
                                     "latitude": LATITUDES[window.lat_start : window.lat_stop],
                                     "longitude": LONGITUDES[window.lon_start : window.lon_stop]})
    field = field.rio.write_crs("EPSG:4326")
    field.encoding = {"_FillValue": FILL_VALUE, "missing_value": FILL_VALUE, "scale_factor": SCALE_FACTOR,
                      "dtype": np.dtype("int16")}
    projected = field.rio.clip([polygon], all_touched=True, drop=True).rio.reproject(SHG_WKT, resolution=4000)
    x, y = projected["x"].to_numpy(), projected["y"].to_numpy()
    lower_left = (math.floor((x[-1] if x[-1] < x[0] else x[0]) / 4000.0),
                  math.floor((y[-1] if y[-1] < y[0] else y[0]) / 4000.0))
    grids = []
    for layer in projected.to_numpy():
        grid = np.flipud(layer)
        if np.all(np.isnan(grid)):
            break
        grids.append(grid)
    stored = np.nan_to_num(np.stack(grids), nan=-3.4028234663852886e38).astype(np.float32)
    millimetres = stored.astype(np.float64)
    millimetres[millimetres <= -1.0e30] = 0.0
    return (millimetres / 25.4).astype(np.float32), lower_left


def test_build_sampling_map_reproduces_the_stormhub_reprojection(tmp_path: Path, synthetic_store: Store,
                                                                  synthetic_cache: Put) -> None:
    """Blocks gathered through a built map equal the blocks of the rioxarray reprojection that a stormhub build runs."""
    pytest.importorskip("rasterio")
    pytest.importorskip("rioxarray")
    pytest.importorskip("shapely")
    multipolygon = {"type": "MultiPolygon", "coordinates": [[_positions(DOMAIN_RING)]]}
    domain_file = _write_domain(tmp_path / "domain.geojson", multipolygon)
    geometry = _geometry(GRID, SourceFile.from_path(domain_file))
    sampling_map = build_sampling_map(geometry, domain_file, LATITUDES, LONGITUDES, band_count=DURATION)
    assert (sampling_map.grid, sampling_map.band_count, sampling_map.domain) == (GRID, DURATION, geometry.domain)
    assert sampling_map.geometry_fingerprint == geometry.fingerprint
    assert sampling_map.coordinates_sha256 == _coordinates_sha256(GRID)
    assert {"gdal", "numpy", "python", "rasterio", "rioxarray", "shapely", "xarray"} <= set(sampling_map.environment)
    assert sampling_map.sampled_cells > 0 and sampling_map.transform[0] == SHG_CELL_SIZE
    (tmp_path / "polygon").mkdir()
    polygon_file = _write_domain(tmp_path / "polygon" / "domain.geojson",
                                 {"type": "Polygon", "coordinates": [_positions(DOMAIN_RING)]})
    polygon_map = build_sampling_map(_geometry(GRID, SourceFile.from_path(polygon_file)), polygon_file, LATITUDES,
                                     LONGITUDES, band_count=DURATION)
    assert np.array_equal(polygon_map.source_index, sampling_map.source_index)

    counts = _counts(STAMPS_1980, 8)
    counts[53] = FILL_VALUE  # 1980-12-30T05, the fifth stamp of the window starting 1980-12-30T00, is entirely missing
    cache = _cache(tmp_path / "cache", synthetic_store, synthetic_cache, counts)
    extractor = StormExtractor(cache, sampling_map, duration_hours=DURATION)
    for start, steps in (("1980-12-30T00", 4), ("1980-12-30T12", DURATION)):
        block = extractor.extract(start)
        reference, lower_left = _stormhub_reference(counts, FIRST_1980, start, multipolygon)
        assert block.steps == steps == reference.shape[0]
        assert _bitwise_equal(block.depths, reference)
        assert (block.lower_left_x, block.lower_left_y) == lower_left


def test_build_sampling_map_checks_its_inputs(tmp_path: Path) -> None:
    """The construction refuses another domain file, several polygon parts, another grid, and bad band counts."""
    pytest.importorskip("rasterio")
    pytest.importorskip("rioxarray")
    pytest.importorskip("shapely")
    domain_file = _write_domain(tmp_path / "domain.geojson", {"type": "Polygon", "coordinates": [_positions(DOMAIN_RING)]})
    geometry = _geometry(GRID, SourceFile.from_path(domain_file))
    with pytest.raises(ValueError, match="ScanGeometry"):
        build_sampling_map("geometry", domain_file, LATITUDES, LONGITUDES)  # type: ignore[arg-type]
    for band_count in (0, MAX_BAND_COUNT + 1):
        with pytest.raises(ValueError, match="band_count"):
            build_sampling_map(geometry, domain_file, LATITUDES, LONGITUDES, band_count=band_count)
    with pytest.raises(ValueError, match="SHA-256"):
        build_sampling_map(_geometry(GRID, SourceFile("domain.geojson", "0" * 64)), domain_file, LATITUDES, LONGITUDES)
    parts_file = _write_domain(tmp_path / "parts.geojson", {"type": "MultiPolygon", "coordinates": [
        [_positions(DOMAIN_RING)], [_positions(SECOND_PART)]]})
    with pytest.raises(ValueError, match="2 parts"):
        build_sampling_map(_geometry(GRID, SourceFile.from_path(parts_file)), parts_file, LATITUDES, LONGITUDES)
    shifted = GeometryGrid(lat_index0=3, lon_index0=5, rows=30, columns=37, lat_first=GRID.lat_first,
                           lon_first=GRID.lon_first, resolution_x=STEP, resolution_y=STEP)
    with pytest.raises(ValueError, match="scan geometry's grid"):
        build_sampling_map(_geometry(shifted, geometry.domain), domain_file, LATITUDES, LONGITUDES)
    with pytest.raises(ValueError, match="latitudes"):
        build_sampling_map(geometry, domain_file, LATITUDES[:20], LONGITUDES)


def test_grid_lower_left_cell_and_footprint_lower_left_invert_the_footprint() -> None:
    """The SHG cell of a catalog grid's lower-left corner, and a footprint taken back to SHG cells."""
    from stochastics.gridded.mirror.extract import footprint_lower_left, grid_lower_left_cell
    from stochastics.geometry import Grid

    grid = Grid(-570 * SHG_CELL_SIZE, 600 * SHG_CELL_SIZE, SHG_CELL_SIZE, SHG_CELL_SIZE, 40, 50, "EPSG:5070")
    block = ExtractedStorm(start="2015-12-07T00", depths=np.zeros((2, 3, 4), dtype=np.float32), lower_left_x=-562,
                           lower_left_y=616, observed=np.ones((3, 4), dtype=bool), fill_cells=0)
    assert grid_lower_left_cell(grid) == (-570, 600)
    footprint = block.footprint(*grid_lower_left_cell(grid))
    assert footprint == (16, 8)
    assert footprint_lower_left(grid, *footprint) == (block.lower_left_x, block.lower_left_y)
    # The origin rounds to the nearest whole cell for the footprint; the inverse needs an exact SHG lattice.
    noisy = Grid(-570 * SHG_CELL_SIZE + 1e-7, 600 * SHG_CELL_SIZE, SHG_CELL_SIZE, SHG_CELL_SIZE, 40, 50, "EPSG:5070")
    assert grid_lower_left_cell(noisy) == (-570, 600)
    for bad in (noisy, Grid(0.0, 0.0, 2000.0, 2000.0, 4, 4, "EPSG:5070")):
        with pytest.raises(ValueError, match="SHG"):
            footprint_lower_left(bad, 0, 0)
    with pytest.raises(ValueError, match="footprint_row"):
        footprint_lower_left(grid, 1.5, 0)  # type: ignore[arg-type]
