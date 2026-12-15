"""Tests for the stormhub statistics mirror: the statistics grid, exact window scoring, files, and run reports."""

from __future__ import annotations

import contextlib
import dataclasses
import json
import os
import shutil
import subprocess
import sys
import threading
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pytest

pytest.importorskip("zstandard")
pytest.importorskip("scipy")
pytest.importorskip("pyarrow")
pytest.importorskip("psutil")
pytest.importorskip("rasterio")
pytest.importorskip("shapely")

import stochastics.gridded.mirror.stats as stats_module
from stochastics._salts import STATS_ID_CONTRACT
from stochastics.gridded.cache import ChunkCache
from stochastics.gridded.conventions import FILL_VALUE, MM_TO_INCH, SCALE_FACTOR
from stochastics.gridded.decode import DomainWindow
from stochastics.gridded.scan_geometry import (
    BinaryKernel,
    FractionKernel,
    GeometryGrid,
    GeometryProbe,
    ScanGeometry,
    SourceFile,
    write_geometry,
)
from stochastics.gridded.mirror.stats import (
    STATS_CHECKPOINT_CONTRACT,
    STORM_STATS_HEADER,
    StatisticsGrid,
    StormStatistics,
    StormStatsCancelledError,
    StormStatsReport,
    completed_stats_years,
    compute_storm_stats,
    run_storm_stats,
    statistics_grid,
    storm_stats_id,
    storm_stats_memory_estimate,
    store_coordinates_sha256,
    write_storm_stats,
)
from stochastics.gridded.quality import StampFlag, count_inches, count_threshold
from stochastics.gridded.stamps import StampReader, read_store_coordinates

pytestmark = pytest.mark.filterwarnings(
    "ignore:Use `@` matmul instead of `\\*` mul operator:PendingDeprecationWarning",
    "ignore:Mean of empty slice:RuntimeWarning")

Store = Callable[..., dict[str, bytes]]
Put = Callable[..., dict[str, str]]
HOUR = np.timedelta64(3600, "s")
LATITUDES = 46.0 + 0.01 * np.arange(34) + 1e-11 * (np.arange(34) % 3)
LONGITUDES = -121.5 + 0.01 * np.arange(46) + 1e-11 * (np.arange(46) % 5)
"""Store coordinates that ascend but, like the archive's, are not an exact lattice."""
LAT_INDEX0, LON_INDEX0, ROWS, COLUMNS = 2, 3, 30, 40
CHUNKS = (12, 8, 16)
KERNEL = np.array([[0, 1, 1, 1, 0, 0], [1, 1, 1, 1, 1, 0], [1, 1, 1, 1, 1, 1], [0, 1, 1, 1, 1, 1], [0, 0, 1, 1, 1, 0]],
                  dtype=bool)
HOME = (9, 13)
FIRST_START, LAST_START = "1980-12-29T00", "1981-01-02T10"


def _counts() -> dict[int, tuple[str, np.ndarray]]:
    """Return the first stamp and seeded counts of two stores with missing, dry, tied, and negative stretches.

    The 1980 store holds 1980-12-29T00 through 1980-12-31T23 and the 1981 store starts at 1981-01-01T02, so the
    stamps 1981-01-01T00 and T01 are unseen. Cells that the geometry marks invalid are missing in every stamp;
    1980-12-30T05 is missing everywhere; one region cell is missing from 1980-12-30T10 through 1980-12-31T06;
    every cell is missing from 1980-12-31T12 through T23; 1981-01-02T00 through T11 are dry except one wet cell,
    so placements tie; and one cell holds negative counts from 1981-01-01T05 through T10.
    """
    rng = np.random.default_rng(20260914)
    early = rng.integers(0, 300, size=(72, LATITUDES.size, LONGITUDES.size)).astype(np.int16)
    late = rng.integers(0, 300, size=(40, LATITUDES.size, LONGITUDES.size)).astype(np.int16)
    for counts in (early, late):
        counts[:, LAT_INDEX0 : LAT_INDEX0 + 6, LON_INDEX0 : LON_INDEX0 + 8] = FILL_VALUE
        counts[:, LAT_INDEX0 + 14 : LAT_INDEX0 + 17, LON_INDEX0 + 18 : LON_INDEX0 + 21] = FILL_VALUE
    early[29] = FILL_VALUE
    early[34:55, LAT_INDEX0 + 20, LON_INDEX0 + 25] = FILL_VALUE
    early[60:72] = FILL_VALUE
    late[22:34] = 0
    late[25, LAT_INDEX0 + 18, LON_INDEX0 + 27] = 7
    late[3:9, LAT_INDEX0 + 10, LON_INDEX0 + 12] = -5
    return {1980: ("1980-12-29T00", early), 1981: ("1981-01-01T02", late)}


COUNTS = _counts()


def _valid_cells(wall: bool = False) -> np.ndarray:
    """Return the domain's valid cells: all but a corner block and a hole, and optionally a dividing wall."""
    valid = np.ones((ROWS, COLUMNS), dtype=bool)
    valid[0:6, 0:8] = False
    valid[14:17, 18:21] = False
    if wall:
        valid[:, 22:30] = False
    return valid


def _placements(valid: np.ndarray) -> np.ndarray:
    """Return the placements whose every kernel cell lies on a valid cell, by direct iteration."""
    height, width = KERNEL.shape
    placements = np.zeros((valid.shape[0] - height + 1, valid.shape[1] - width + 1), dtype=bool)
    for row in range(placements.shape[0]):
        for column in range(placements.shape[1]):
            placements[row, column] = bool(np.all(valid[row : row + height, column : column + width][KERNEL]))
    return placements


def _geometry(*, wall: bool = False, no_stride4: bool = False) -> ScanGeometry:
    """Return the synthetic scan geometry: a 30 by 40 domain grid of the store coordinates and a 5 by 6 kernel."""
    valid = _valid_cells(wall)
    full = _placements(valid)
    lattice = np.zeros(full.shape, dtype=bool)
    lattice[::4, ::4] = True
    latitude = LATITUDES[LAT_INDEX0 : LAT_INDEX0 + ROWS]
    longitude = LONGITUDES[LON_INDEX0 : LON_INDEX0 + COLUMNS]
    grid = GeometryGrid(lat_index0=LAT_INDEX0, lon_index0=LON_INDEX0, rows=ROWS, columns=COLUMNS,
                        lat_first=float(latitude[0]), lon_first=float(longitude[0]),
                        resolution_x=(float(longitude[-1]) - float(longitude[0])) / (COLUMNS - 1),
                        resolution_y=(float(latitude[-1]) - float(latitude[0])) / (ROWS - 1))
    stride4 = np.zeros(full.shape, dtype=bool) if no_stride4 else full & lattice
    return ScanGeometry(grid=grid, domain=SourceFile("domain.geojson", "0" * 64),
                        watershed=SourceFile("watershed.geojson", "1" * 64),
                        probe=GeometryProbe(1980, "1980-05-01T00:00:00", "1980-05-04T00:00:00", 73), valid_cells=valid,
                        binary=BinaryKernel(KERNEL, HOME[0], HOME[1], full, stride4),
                        fraction=FractionKernel(KERNEL.astype(np.float64), HOME[0], HOME[1], float(KERNEL.sum()), full),
                        watershed_centroid=(-121.3, 46.1))


def _cache(root: Path, store: Store, put: Put, *, missing: tuple[str, ...] = (),
           years: tuple[int, ...] = (1980, 1981)) -> ChunkCache:
    """Return a cache holding the synthetic stores of ``years``, leaving the ``missing`` keys of 1980 uncached."""
    cache = ChunkCache(root)
    snapshot = {}
    for year in years:
        first, counts = COUNTS[year]
        objects = store(year, first, counts, LATITUDES, LONGITUDES, chunks=CHUNKS)
        snapshot[year] = put(cache, year, objects, missing=missing if year == 1980 else ())
    cache.write_snapshot(snapshot)
    return cache


def _stormhub_lines(geometry: ScanGeometry, duration: int, interval: int) -> list[str]:
    """Return the statistics lines that stormhub 0.5.0 writes, transcribed with xarray, rioxarray, rasterio, and shapely.

    The valid transposition region comes from the geometry's valid stride-4 placements as stormhub's
    ``valid_spaces_item`` builds it, every window is label-sliced and clipped to it as ``AORCItem`` reads it, and the
    placements are scored as ``Transpose.valid_shifts`` and ``Transpose.max_transpose`` score them, with the watershed
    mask placed at the kernel's home.
    """
    xarray = pytest.importorskip("xarray")
    pytest.importorskip("rioxarray")
    import rasterio.features
    import rasterio.windows
    import shapely.affinity
    import shapely.geometry

    grid, kernel = geometry.grid, geometry.binary
    height, width = kernel.shape
    domain = xarray.DataArray(np.zeros(grid.shape), dims=("latitude", "longitude"), coords={
        "latitude": LATITUDES[LAT_INDEX0 : LAT_INDEX0 + ROWS], "longitude": LONGITUDES[LON_INDEX0 : LON_INDEX0 + COLUMNS],
    }).rio.write_crs("EPSG:4326")
    home_mask = np.zeros(grid.shape, dtype=bool)
    home_mask[kernel.row0 : kernel.row0 + height, kernel.col0 : kernel.col0 + width] = kernel.mask
    valid_spaces = np.zeros(grid.shape, dtype=bool)
    for x_delta in range(-kernel.col0, grid.columns - (kernel.col0 + width) + 1, 4):
        for y_delta in range(-kernel.row0, grid.rows - (kernel.row0 + height) + 1, 4):
            if kernel.valid_stride4[kernel.row0 + y_delta, kernel.col0 + x_delta]:
                valid_spaces |= np.roll(home_mask, (x_delta, y_delta), axis=(1, 0))
    regions = [shapely.geometry.shape(shape) for shape, _ in
               rasterio.features.shapes(valid_spaces.astype(np.ubyte), valid_spaces, transform=domain.rio.transform())]
    assert len(regions) == 1
    region = regions[0]
    west, south, east, north = region.bounds
    lines = []
    start, last = np.datetime64(FIRST_START, "s"), np.datetime64(LAST_START, "s")
    while start <= last:
        frames, times = [], []
        for offset in range(1, duration + 1):
            stamp = start + offset * HOUR
            for first, counts in COUNTS.values():
                index = int((stamp - np.datetime64(first, "s")) // HOUR)
                if 0 <= index < counts.shape[0]:
                    values = counts[index].astype(np.float64) * SCALE_FACTOR
                    values[counts[index] == FILL_VALUE] = np.nan
                    frames.append(values)
                    times.append(stamp)
        data = xarray.DataArray(np.stack(frames), dims=("time", "latitude", "longitude"), coords={
            "time": np.array(times, dtype="datetime64[ns]"), "latitude": LATITUDES, "longitude": LONGITUDES,
        }).rio.write_crs("EPSG:4326")
        subset = data.sel(longitude=slice(west, east), latitude=slice(south, north))
        summed = subset.rio.clip([region], all_touched=True, drop=True).sum(dim="time", skipna=True, min_count=1)
        array = summed.to_numpy()
        shed = np.zeros(array.shape, dtype=bool)
        home_row = int(np.searchsorted(summed["latitude"].to_numpy(), LATITUDES[LAT_INDEX0 + kernel.row0]))
        home_col = int(np.searchsorted(summed["longitude"].to_numpy(), LONGITUDES[LON_INDEX0 + kernel.col0]))
        shed[home_row : home_row + height, home_col : home_col + width] = kernel.mask
        window = rasterio.windows.get_data_window(np.ma.masked_array(shed, ~shed))
        (row_start, row_stop), (col_start, col_stop) = window.toranges()
        clipped = shed[row_start:row_stop, col_start:col_stop]
        x_cell, y_cell = summed.rio.resolution()
        best_mean, best_shift, best_stats = None, None, None
        x_delta = -window.col_off
        while x_delta <= array.shape[1] - (window.col_off + window.width):
            y_delta = -window.row_off
            while y_delta <= array.shape[0] - (window.row_off + window.height):
                values = array[row_start + y_delta : row_stop + y_delta, col_start + x_delta : col_stop + x_delta]
                if np.array_equal(np.logical_and(clipped, np.isfinite(values)), clipped):
                    masked = np.ma.masked_array(values, ~clipped)
                    mean = np.nanmean(masked)
                    if best_mean is None or mean > best_mean:
                        best_mean = mean
                        best_shift = (float(x_delta * x_cell), float(y_delta * y_cell))
                        best_stats = (round(float(np.nanmin(masked)) * MM_TO_INCH, 2),
                                      round(float(np.nanmean(masked)) * MM_TO_INCH, 2),
                                      round(float(np.nanmax(masked)) * MM_TO_INCH, 2))
                y_delta += 4
            x_delta += 4
        if best_shift is not None:
            polygons = [shapely.geometry.shape(shape) for shape, _ in
                        rasterio.features.shapes(shed.astype(np.ubyte), shed, transform=summed.rio.transform())]
            centroid = shapely.affinity.translate(polygons[0], *best_shift).centroid
            low, mean_in, high = best_stats
            lines.append(f"{np.datetime_as_string(start, unit='h')},{low},{mean_in},{high},{centroid.x},{centroid.y}")
        start += interval * HOUR
    return lines


@pytest.mark.parametrize(("duration", "interval"), [(6, 2), (6, 6), (4, 6), (6, 4)])
def test_statistics_reproduce_stormhub_line_for_line(tmp_path: Path, synthetic_store: Store, synthetic_cache: Put,
                                                     duration: int, interval: int) -> None:
    """Every line matches an independent transcription of stormhub, across stores, gaps, ties, and omitted windows."""
    geometry = _geometry()
    cache = _cache(tmp_path / "cache", synthetic_store, synthetic_cache)
    statistics = compute_storm_stats(cache, geometry, FIRST_START, LAST_START, duration_h=duration,
                                     check_every_h=interval, workers=2)
    written = write_storm_stats(tmp_path / "storm-stats.csv", statistics, line_terminator="\n")
    lines = written.read_text(encoding="utf-8").split("\n")
    assert lines[0] == STORM_STATS_HEADER and lines[-1] == ""
    assert lines[1:-1] == _stormhub_lines(geometry, duration, interval)
    assert statistics.omitted.size > 0
    windows = (np.datetime64(LAST_START, "h") - np.datetime64(FIRST_START, "h")) // np.timedelta64(interval, "h") + 1
    assert statistics.row_count + statistics.omitted.size == windows
    cell_count = int(KERNEL.sum())
    assert np.array_equal(statistics.mean_in, np.array([round(value * MM_TO_INCH, 2) for value in
                                                         statistics.mean_mm.tolist()]))
    kernel_sums = np.rint(statistics.mean_mm * cell_count / SCALE_FACTOR)
    assert np.array_equal(kernel_sums * SCALE_FACTOR / cell_count, statistics.mean_mm)


def test_statistics_grid_rebuilds_the_valid_transposition_region(tmp_path: Path, synthetic_store: Store,
                                                                 synthetic_cache: Put) -> None:
    """The grid is the region's bounding window with rioxarray's transform, clip mask, and stormhub's placement order."""
    xarray = pytest.importorskip("xarray")
    pytest.importorskip("rioxarray")
    import rasterio.features
    import shapely.geometry

    geometry = _geometry()
    cache = _cache(tmp_path / "cache", synthetic_store, synthetic_cache, years=(1980,))
    grid = statistics_grid(geometry, read_store_coordinates(cache, 1980))
    rows, columns = np.nonzero(geometry.binary.valid_stride4)
    assert isinstance(grid, StatisticsGrid)
    assert (grid.row0, grid.col0) == (int(rows.min()), int(columns.min()))
    assert grid.shape == (int(rows.max()) + 5 - grid.row0, int(columns.max()) + 6 - grid.col0)
    assert grid.shape[1] < COLUMNS
    assert grid.window == DomainWindow(LAT_INDEX0 + grid.row0, LAT_INDEX0 + grid.row0 + grid.shape[0],
                                       LON_INDEX0 + grid.col0, LON_INDEX0 + grid.col0 + grid.shape[1])
    assert grid.home == (HOME[0] - grid.row0, HOME[1] - grid.col0)
    coordinates = {"latitude": LATITUDES[grid.window.lat_start : grid.window.lat_stop],
                   "longitude": LONGITUDES[grid.window.lon_start : grid.window.lon_stop]}
    ones = xarray.DataArray(np.ones(grid.shape), dims=("latitude", "longitude"), coords=coordinates)
    ones = ones.rio.write_crs("EPSG:4326")
    assert grid.transform == tuple(ones.rio.transform(recalc=True))[:6]
    domain = xarray.DataArray(np.zeros(geometry.grid.shape), dims=("latitude", "longitude"), coords={
        "latitude": LATITUDES[LAT_INDEX0 : LAT_INDEX0 + ROWS], "longitude": LONGITUDES[LON_INDEX0 : LON_INDEX0 + COLUMNS],
    })
    union = np.zeros(geometry.grid.shape, dtype=bool)
    for row, column in zip(rows.tolist(), columns.tolist()):
        union[row : row + 5, column : column + 6] |= KERNEL
    polygon = shapely.geometry.shape(next(iter(rasterio.features.shapes(union.astype(np.uint8), union,
                                                                          transform=domain.rio.transform())))[0])
    clipped = ones.rio.clip([polygon], all_touched=True, drop=True)
    assert clipped.shape == grid.shape
    assert np.array_equal(grid.region, np.isfinite(clipped.to_numpy()))
    expected = [(row, column) for column in range(0, grid.shape[1] - 5, 4) for row in range(0, grid.shape[0] - 4, 4)
                if np.all(grid.region[row : row + 5, column : column + 6][KERNEL])]
    assert [tuple(pair) for pair in grid.placements.tolist()] == expected
    assert grid.placement_count == len(expected)
    placed = {tuple(pair) for pair in grid.placements.tolist()}
    assert all((row - grid.row0, column - grid.col0) in placed for row, column in zip(rows.tolist(), columns.tolist()))
    assert not grid.region.flags.writeable and not grid.placements.flags.writeable


def test_statistics_grid_rejects_geometries_stormhub_cannot_use(tmp_path: Path, synthetic_store: Store,
                                                                synthetic_cache: Put) -> None:
    """No stride-4 placement, a region of two polygons, other coordinates, and wrong types raise ValueError."""
    cache = _cache(tmp_path / "cache", synthetic_store, synthetic_cache, years=(1980,))
    coordinates = read_store_coordinates(cache, 1980)
    with pytest.raises(ValueError, match="no valid stride-4 placement"):
        statistics_grid(_geometry(no_stride4=True), coordinates)
    with pytest.raises(ValueError, match="form 2 polygons"):
        statistics_grid(_geometry(wall=True), coordinates)
    with pytest.raises(ValueError, match="do not reproduce"):
        statistics_grid(_geometry(), dataclasses.replace(coordinates, longitude=coordinates.longitude + 1e-9))
    with pytest.raises(ValueError, match="ScanGeometry"):
        statistics_grid("geometry", coordinates)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="StoreCoordinates"):
        statistics_grid(_geometry(), "coordinates")  # type: ignore[arg-type]


def test_valid_transposition_region_is_the_polygon_of_the_statistics_grid(tmp_path: Path, synthetic_store: Store,
                                                                         synthetic_cache: Put) -> None:
    """The GeoJSON polygon is the one union polygon on the domain transform, and it clips to the grid's region."""
    import rasterio.features
    import shapely.geometry
    from rasterio.transform import Affine

    geometry = _geometry()
    cache = _cache(tmp_path / "cache", synthetic_store, synthetic_cache, years=(1980,))
    coordinates = read_store_coordinates(cache, 1980)
    region = stats_module.valid_transposition_region(geometry, coordinates)
    rows, columns = np.nonzero(geometry.binary.valid_stride4)
    union = np.zeros(geometry.grid.shape, dtype=bool)
    for row, column in zip(rows.tolist(), columns.tolist()):
        union[row : row + 5, column : column + 6] |= KERNEL
    grid = geometry.grid
    transform = Affine(grid.resolution_x, 0.0, grid.lon_first - grid.resolution_x / 2, 0.0, grid.resolution_y,
                       grid.lat_first - grid.resolution_y / 2)
    shape, = [shape for shape, _ in rasterio.features.shapes(union.astype(np.uint8), union, transform=transform)]
    assert region == json.loads(json.dumps(shape))
    assert region["type"] == "Polygon" and all(type(value) is float for ring in region["coordinates"]
                                                for pair in ring for value in pair)
    statistics = statistics_grid(geometry, coordinates)
    mask = rasterio.features.geometry_mask([shapely.geometry.shape(region)], out_shape=statistics.shape,
                                           transform=Affine(*statistics.transform), all_touched=True, invert=True)
    assert np.array_equal(mask, statistics.region)
    with pytest.raises(ValueError, match="form 2 polygons"):
        stats_module.valid_transposition_region(_geometry(wall=True), coordinates)
    with pytest.raises(ValueError, match="no valid stride-4 placement"):
        stats_module.valid_transposition_region(_geometry(no_stride4=True), coordinates)
    with pytest.raises(ValueError, match="do not reproduce"):
        stats_module.valid_transposition_region(
            _geometry(), dataclasses.replace(coordinates, longitude=coordinates.longitude + 1e-9))
    with pytest.raises(ValueError, match="ScanGeometry"):
        stats_module.valid_transposition_region("geometry", coordinates)  # type: ignore[arg-type]


def test_statistics_do_not_depend_on_the_number_of_workers(tmp_path: Path, synthetic_store: Store,
                                                           synthetic_cache: Put) -> None:
    """One worker and three workers give identical rows, placements, omissions, and inputs fingerprints."""
    geometry = _geometry()
    cache = _cache(tmp_path / "cache", synthetic_store, synthetic_cache)
    calls: list[tuple[int, int, int]] = []
    single = compute_storm_stats(cache, geometry, FIRST_START, LAST_START, duration_h=6, check_every_h=3, workers=1,
                                 progress=lambda done, total, year: calls.append((done, total, year)))
    threaded = compute_storm_stats(cache, geometry, FIRST_START, LAST_START, duration_h=6, check_every_h=3, workers=3)
    for field in dataclasses.fields(StormStatistics):
        first, second = getattr(single, field.name), getattr(threaded, field.name)
        assert np.array_equal(first, second) if isinstance(first, np.ndarray) else first == second, field.name
    assert sorted(year for _, _, year in calls) == [1980, 1981]
    assert [(done, total) for done, total, _ in calls] == [(1, 2), (2, 2)]


def test_statistics_fall_back_to_64_bit_kernel_sums(tmp_path: Path, synthetic_store: Store, synthetic_cache: Put,
                                                    monkeypatch: pytest.MonkeyPatch) -> None:
    """Windows scored with 64-bit prefix sums give the same rows as windows scored with 32-bit prefix sums."""
    geometry = _geometry()
    cache = _cache(tmp_path / "cache", synthetic_store, synthetic_cache)
    narrow = compute_storm_stats(cache, geometry, FIRST_START, LAST_START, duration_h=6, check_every_h=4)
    monkeypatch.setattr(stats_module, "_INT32_MAX", 0)
    wide = compute_storm_stats(cache, geometry, FIRST_START, LAST_START, duration_h=6, check_every_h=4)
    for field in dataclasses.fields(StormStatistics):
        first, second = getattr(narrow, field.name), getattr(wide, field.name)
        assert np.array_equal(first, second) if isinstance(first, np.ndarray) else first == second, field.name


def test_statistics_need_every_store_and_chunk(tmp_path: Path, synthetic_store: Store, synthetic_cache: Put) -> None:
    """An unprobed store year raises LookupError and an uncached chunk raises ValueError before any window is read."""
    geometry = _geometry()
    partial = _cache(tmp_path / "partial", synthetic_store, synthetic_cache, years=(1980,))
    with pytest.raises(LookupError, match="1981"):
        compute_storm_stats(partial, geometry, FIRST_START, LAST_START, duration_h=6, check_every_h=6)
    uncached = _cache(tmp_path / "uncached", synthetic_store, synthetic_cache, missing=("APCP_surface/2.1.1",))
    with pytest.raises(ValueError, match="1 chunk objects"):
        compute_storm_stats(uncached, geometry, FIRST_START, LAST_START, duration_h=6, check_every_h=6)


@pytest.mark.parametrize(("keywords", "message"), [
    ({"duration_h": 0}, "duration_h"), ({"duration_h": 20481}, "duration_h"), ({"check_every_h": 0}, "check_every_h"),
    ({"workers": 0}, "workers"), ({"progress": 5}, "progress"), ({"first_start": "1980-12-29"}, "first_start"),
    ({"last_start": "1980-12-28T00"}, "precedes"), ({"threshold_in": 0.0}, "hourly threshold"),
    ({"threshold_in": float("nan")}, "hourly threshold"), ({"work_root": 5}, "work_root"), ({"cancel": 5}, "cancel"),
])
def test_compute_storm_stats_rejects_invalid_arguments(tmp_path: Path, keywords: dict[str, Any], message: str) -> None:
    """Invalid durations, intervals, workers, callbacks, and starts raise ValueError before the cache is read."""
    arguments: dict[str, Any] = {"first_start": FIRST_START, "last_start": LAST_START, "duration_h": 6,
                                 "check_every_h": 6, "workers": 1, "progress": None}
    arguments.update(keywords)
    with pytest.raises(ValueError, match=message):
        compute_storm_stats(ChunkCache(tmp_path), _geometry(), arguments.pop("first_start"), arguments.pop("last_start"),
                            **arguments)


def test_compute_storm_stats_refuses_sums_beyond_the_exact_range(tmp_path: Path, synthetic_store: Store,
                                                                 synthetic_cache: Put,
                                                                 monkeypatch: pytest.MonkeyPatch) -> None:
    """A kernel sum beyond the range in which stormhub's binary64 sums are exact raises ValueError naming the window."""
    cache = _cache(tmp_path / "cache", synthetic_store, synthetic_cache)
    monkeypatch.setattr(stats_module, "_EXACT_COUNT_LIMIT", 100)
    with pytest.raises(ValueError, match="window starting 1980-12-29T00"):
        compute_storm_stats(cache, _geometry(), FIRST_START, "1980-12-29T00", duration_h=6, check_every_h=6)


def _statistics(**overrides: Any) -> StormStatistics:
    """Return two statistics rows taken from a stormhub build, with optional field overrides."""
    fields: dict[str, Any] = {
        "starts": np.array(["1979-02-01T00", "1979-02-03T00"], dtype="datetime64[s]"),
        "min_in": np.array([0.28, 1.48]), "mean_in": np.array([1.11, 4.26]), "max_in": np.array([2.49, 9.74]),
        "x": np.array([-122.2128236675074, -122.17949166750748]), "y": np.array([46.13529858740092, 46.13529858740092]),
        "place_row": np.array([400, 400], dtype=np.int32), "place_col": np.array([208, 212], dtype=np.int32),
        "mean_mm": np.array([28.2, 108.2]), "omitted": np.array([], dtype="datetime64[s]"), "placement_count": 5808,
        "inputs_fingerprint": "a" * 64,
    }
    fields.update(overrides)
    return StormStatistics(**fields)


def test_write_storm_stats_writes_the_stormhub_layout(tmp_path: Path) -> None:
    """Lines hold the hourly start and the repr of each value, and end with CRLF unless LF is asked for."""
    path = write_storm_stats(tmp_path / "nested" / "storm-stats.csv", _statistics())
    assert path.read_bytes() == (b"storm_date,min,mean,max,x,y\r\n"
                                 b"1979-02-01T00,0.28,1.11,2.49,-122.2128236675074,46.13529858740092\r\n"
                                 b"1979-02-03T00,1.48,4.26,9.74,-122.17949166750748,46.13529858740092\r\n")
    assert write_storm_stats(path, _statistics(), line_terminator="\n").read_bytes().count(b"\r") == 0
    empty = _statistics(**{name: value[:0] for name, value in dataclasses.asdict(_statistics()).items()
                           if isinstance(value, np.ndarray) and name != "omitted"})
    assert write_storm_stats(path, empty).read_bytes() == b"storm_date,min,mean,max,x,y\r\n"
    with pytest.raises(ValueError, match="line_terminator"):
        write_storm_stats(path, _statistics(), line_terminator="\r")
    with pytest.raises(ValueError, match="StormStatistics"):
        write_storm_stats(path, "statistics")  # type: ignore[arg-type]


@pytest.mark.parametrize("overrides", [
    {"starts": np.array(["1979-02-03T00", "1979-02-01T00"], dtype="datetime64[s]")},
    {"starts": np.array(["1979-02-01T00", "1979-02-03T00"], dtype="datetime64[h]")},
    {"mean_in": np.array([1.0, np.nan])}, {"x": np.array([1.0])}, {"place_row": np.array([-1, 0], dtype=np.int32)},
    {"omitted": np.array(["1979-02-01T00"], dtype="datetime64[s]")}, {"placement_count": 0},
    {"inputs_fingerprint": "A" * 64}, {"hourly_flags": ("1979-02-01T01",)}, {"threshold_in": float("inf")},
    {"hourly_flags": (StampFlag("1979-02-01T02", "1979-01-30T00", "1979-02-01T00", 1, 2540, 10.0, 1, 2, -122.0, 46.0),
                      StampFlag("1979-02-01T01", "1979-01-30T00", "1979-02-01T00", 1, 2540, 10.0, 1, 2, -122.0, 46.0))},
])
def test_storm_statistics_validate_their_fields(overrides: dict[str, Any]) -> None:
    """Unordered starts, wrong types, values that are not finite, and inconsistent fields raise ValueError."""
    with pytest.raises(ValueError):
        _statistics(**overrides)


def test_run_storm_stats_reports_the_run(tmp_path: Path, synthetic_store: Store, synthetic_cache: Put) -> None:
    """The run writes the statistics file and reports rows, windows, omissions, placements, and the run."""
    geometry = _geometry()
    cache = _cache(tmp_path / "cache", synthetic_store, synthetic_cache)
    geometry_path = write_geometry(tmp_path / "basin.geometry", geometry)
    report = run_storm_stats(geometry_path, cache.root, FIRST_START, LAST_START, tmp_path / "out" / "storm-stats.csv",
                             duration_h=6, check_every_h=2)
    assert isinstance(report, StormStatsReport)
    statistics = compute_storm_stats(cache, geometry, FIRST_START, LAST_START, duration_h=6, check_every_h=2)
    assert report.output.read_bytes() == write_storm_stats(tmp_path / "again.csv", statistics).read_bytes()
    assert (report.rows, report.windows) == (statistics.row_count, statistics.row_count + statistics.omitted.size)
    assert report.omitted == ("1980-12-31T12", "1980-12-31T14", "1980-12-31T16", "1980-12-31T18")
    assert report.placements == statistics.placement_count
    assert report.geometry_placements == geometry.binary.n_valid_stride4
    assert report.inputs_fingerprint == statistics.inputs_fingerprint
    assert report.workers >= 1 and report.elapsed_seconds >= 0.0 and report.peak_rss_bytes > 0
    assert report.work_dir == cache.root / "work" / report.stats_id
    assert (report.years_computed, report.years_reused) == ((1980, 1981), ())
    assert completed_stats_years(report.work_dir) == {1980, 1981}
    assert report.flags_output == tmp_path / "out" / "storm-stats.stats-flags.csv" and report.flags_output.is_file()
    assert (report.threshold_in, report.flagged_stamps, report.flagged_values) == (10.0, 0, 0)
    assert report.max_flagged_in is None and report.max_flagged_stamp is None
    with pytest.raises(ValueError, match="line_terminator"):
        run_storm_stats(geometry_path, cache.root, FIRST_START, LAST_START, tmp_path / "never.csv", line_terminator="")
    with pytest.raises(ValueError, match="would replace the statistics file"):
        run_storm_stats(geometry_path, cache.root, FIRST_START, LAST_START, tmp_path / "never.csv",
                        flags_path=tmp_path / "never.csv")
    if os.name == "nt":
        with pytest.raises(ValueError, match="would replace the statistics file"):
            run_storm_stats(geometry_path, cache.root, FIRST_START, LAST_START, tmp_path / "never" / "Storm-Stats.csv",
                            flags_path=tmp_path / "NEVER" / "storm-stats.CSV")
    assert not (tmp_path / "never.csv").exists() and not (tmp_path / "never").exists()
    assert report.flags_error is None


FLAG_THRESHOLD = 1.1
"""An hourly threshold, in inches, that flags the synthetic counts from 280 through 299 in most stamps."""
LAST_WINDOW = "1981-01-02T08"
"""The last window start of FIRST_START through LAST_START every 4 hours."""


def _hour_number(text: str) -> int:
    """Return an hour written as text as hours counted from 1970-01-01T00."""
    return int(np.datetime64(text, "h").astype(np.int64))


def _stores(cache: ChunkCache) -> dict[int, str | None]:
    """Return the store availability of a cache's snapshot as ``storm_stats_id`` reads it."""
    return {year: None if entry is None else entry["zmetadata_sha256"] for year, entry in cache.read_snapshot().items()}


def _run_stats(tmp_path: Path, cache: ChunkCache, geometry_path: Path, name: str, **keywords: Any) -> StormStatsReport:
    """Run 6-hour statistics every 4 hours on two workers into ``tmp_path/name``, with flags from FLAG_THRESHOLD."""
    arguments: dict[str, Any] = {"duration_h": 6, "check_every_h": 4, "workers": 2, "threshold_in": FLAG_THRESHOLD}
    arguments.update(keywords)
    return run_storm_stats(geometry_path, cache.root, FIRST_START, LAST_START, tmp_path / name / "storm-stats.csv",
                           **arguments)


def _gate_1981(monkeypatch: pytest.MonkeyPatch, release: threading.Event) -> None:
    """Hold the calendar year 1981 of every statistics computation until ``release`` is set."""
    original = stats_module._year_windows

    def gated(*arguments: Any, **keywords: Any) -> Any:
        if int(arguments[4][0]) >= _hour_number("1981-01-01T00"):
            assert release.wait(60)
        return original(*arguments, **keywords)

    monkeypatch.setattr(stats_module, "_year_windows", gated)


def test_flags_list_every_region_value_at_the_threshold_and_leave_the_rows_unchanged(
        tmp_path: Path, synthetic_store: Store, synthetic_cache: Put) -> None:
    """Flags match a direct count over the stores, stamp by stamp, and the rows equal those of a run that flags nothing."""
    geometry = _geometry()
    cache = _cache(tmp_path / "cache", synthetic_store, synthetic_cache)
    flagged = compute_storm_stats(cache, geometry, FIRST_START, LAST_START, duration_h=6, check_every_h=4, workers=2,
                                  threshold_in=FLAG_THRESHOLD)
    plain = compute_storm_stats(cache, geometry, FIRST_START, LAST_START, duration_h=6, check_every_h=4, workers=2,
                                threshold_in=1000.0)
    assert plain.hourly_flags == () and plain.threshold_in == 1000.0 and flagged.threshold_in == FLAG_THRESHOLD
    for field in dataclasses.fields(StormStatistics):
        if field.name not in ("hourly_flags", "threshold_in"):
            first, second = getattr(flagged, field.name), getattr(plain, field.name)
            assert np.array_equal(first, second) if isinstance(first, np.ndarray) else first == second, field.name
    assert (write_storm_stats(tmp_path / "flagged.csv", flagged).read_bytes()
            == write_storm_stats(tmp_path / "plain.csv", plain).read_bytes())

    grid = statistics_grid(geometry, read_store_coordinates(cache, 1980))
    limit = count_threshold(FLAG_THRESHOLD)
    assert (limit, count_inches(limit - 1) < FLAG_THRESHOLD <= count_inches(limit)) == (280, True)
    starts = np.arange(_hour_number(FIRST_START), _hour_number(LAST_START) + 1, 4)
    window = grid.window
    expected = []
    for hour in range(int(starts[0]) + 1, int(starts[-1]) + 7):
        frames = [counts[hour - _hour_number(first)] for first, counts in COUNTS.values()
                  if 0 <= hour - _hour_number(first) < counts.shape[0]]
        if not frames:
            continue
        values = np.where(grid.region, frames[0][window.lat_start : window.lat_stop, window.lon_start : window.lon_stop],
                          np.int16(FILL_VALUE))
        cells = int(np.count_nonzero(values >= limit))
        if not cells:
            continue
        row, column = divmod(int(np.argmax(values)), grid.shape[1])
        reading = [int(start) for start in starts if start < hour <= start + 6]
        texts = np.datetime_as_string(np.array([hour, reading[0], reading[-1]]).astype("datetime64[h]"), unit="h")
        largest = int(values[row, column])
        expected.append(StampFlag(str(texts[0]), str(texts[1]), str(texts[2]), cells, largest, count_inches(largest),
                                  grid.row0 + row, grid.col0 + column,
                                  float(LONGITUDES[LON_INDEX0 + grid.col0 + column]),
                                  float(LATITUDES[LAT_INDEX0 + grid.row0 + row])))
    assert len(expected) > 20 and flagged.hourly_flags == tuple(expected)
    assert {flag.stamp[:4] for flag in expected} == {"1980", "1981"}


def test_checkpoints_resume_a_cancelled_run_to_byte_identical_files(tmp_path: Path, synthetic_store: Store,
                                                                    synthetic_cache: Put,
                                                                    monkeypatch: pytest.MonkeyPatch) -> None:
    """A run cancelled after its first year keeps that year, and the rerun computes only the second, reproducing every file."""
    geometry = _geometry()
    cache = _cache(tmp_path / "cache", synthetic_store, synthetic_cache)
    geometry_path = write_geometry(tmp_path / "basin.geometry", geometry)
    uninterrupted = _run_stats(tmp_path, cache, geometry_path, "uninterrupted", work_root=tmp_path / "work-a")
    assert (uninterrupted.years_computed, uninterrupted.years_reused) == ((1980, 1981), ())
    assert uninterrupted.flagged_stamps > 20 and uninterrupted.max_flagged_in == count_inches(299)
    coordinates = read_store_coordinates(cache, 1980)
    assert uninterrupted.stats_id == storm_stats_id(geometry.fingerprint, store_coordinates_sha256(coordinates),
                                                    FIRST_START, LAST_WINDOW, stores=_stores(cache), duration_h=6,
                                                    check_every_h=4, threshold_in=FLAG_THRESHOLD)

    cancel, release = threading.Event(), threading.Event()
    progress_calls: list[int] = []

    def cancel_after_first_year(done: int, total: int, year: int) -> None:
        progress_calls.append(year)
        cancel.set()
        release.set()

    work_root = tmp_path / "work-b"
    work_dir = work_root / uninterrupted.stats_id
    with monkeypatch.context() as patch:
        _gate_1981(patch, release)
        with pytest.raises(StormStatsCancelledError, match=r"cancelled; 1 of 2 calendar years are complete in "):
            _run_stats(tmp_path, cache, geometry_path, "interrupted", work_root=work_root, workers=1, cancel=cancel,
                       progress=cancel_after_first_year)
    assert progress_calls == [1980] and completed_stats_years(work_dir) == {1980}
    assert sorted(path.name for path in (work_dir / "years").iterdir()) == ["1980.json"]
    assert not (tmp_path / "interrupted").exists()

    resumed = _run_stats(tmp_path, cache, geometry_path, "resumed", work_root=work_root)
    assert (resumed.years_computed, resumed.years_reused) == ((1981,), (1980,))
    assert resumed.output.read_bytes() == uninterrupted.output.read_bytes()
    assert resumed.flags_output.read_bytes() == uninterrupted.flags_output.read_bytes()
    for year in ("1980", "1981"):
        checkpoint = (work_dir / "years" / f"{year}.json").read_bytes()
        assert checkpoint == (tmp_path / "work-a" / uninterrupted.stats_id / "years" / f"{year}.json").read_bytes()
        document = json.loads(checkpoint)
        assert (document["contract"], document["year"], document["stats_id"]) == (STATS_CHECKPOINT_CONTRACT, int(year),
                                                                                  uninterrupted.stats_id)
    reused = _run_stats(tmp_path, cache, geometry_path, "reused", work_root=work_root, workers=1)
    assert (reused.years_computed, reused.years_reused) == ((), (1980, 1981))
    assert reused.output.read_bytes() == uninterrupted.output.read_bytes()
    assert reused.flags_output.read_bytes() == uninterrupted.flags_output.read_bytes()
    assert reused.inputs_fingerprint == uninterrupted.inputs_fingerprint
    plain = compute_storm_stats(cache, geometry, FIRST_START, LAST_START, duration_h=6, check_every_h=4,
                                threshold_in=FLAG_THRESHOLD)
    assert write_storm_stats(tmp_path / "plain.csv", plain).read_bytes() == uninterrupted.output.read_bytes()


def test_a_running_year_stops_at_its_next_stamp_read_after_a_cancellation(tmp_path: Path, synthetic_store: Store,
                                                                         synthetic_cache: Put,
                                                                         monkeypatch: pytest.MonkeyPatch) -> None:
    """Cancelling during a stamp read stops the running year before the next read and writes no checkpoint."""
    cache = _cache(tmp_path / "cache", synthetic_store, synthetic_cache)
    cancel = threading.Event()
    reads: list[np.datetime64] = []
    after_cancel: list[np.datetime64] = []
    original = StampReader.frame

    def frame(self: StampReader, stamp: np.datetime64) -> np.ndarray | None:
        if cancel.is_set():
            after_cancel.append(stamp)
        reads.append(stamp)
        if len(reads) == 5:
            cancel.set()
        return original(self, stamp)

    monkeypatch.setattr(StampReader, "frame", frame)
    work_root = tmp_path / "work"
    with pytest.raises(StormStatsCancelledError, match="0 of 2 calendar years are complete in "):
        compute_storm_stats(cache, _geometry(), FIRST_START, LAST_START, duration_h=6, check_every_h=4, workers=1,
                            threshold_in=FLAG_THRESHOLD, work_root=work_root, cancel=cancel)
    assert len(reads) == 5 and after_cancel == []
    assert not work_root.exists() or not any(work_root.rglob("*.json"))


def test_an_interruption_stops_the_run_keeps_completed_years_and_names_them(tmp_path: Path, synthetic_store: Store,
                                                                           synthetic_cache: Put,
                                                                           monkeypatch: pytest.MonkeyPatch) -> None:
    """A KeyboardInterrupt in the calling thread propagates with a note that counts the years kept in the work directory."""
    cache = _cache(tmp_path / "cache", synthetic_store, synthetic_cache)
    release = threading.Event()

    def interrupt(done: int, total: int, year: int) -> None:
        release.set()
        raise KeyboardInterrupt

    _gate_1981(monkeypatch, release)
    work_root = tmp_path / "work"
    with pytest.raises(KeyboardInterrupt) as caught:
        compute_storm_stats(cache, _geometry(), FIRST_START, LAST_START, duration_h=6, check_every_h=4, workers=1,
                            threshold_in=FLAG_THRESHOLD, progress=interrupt, work_root=work_root)
    (work_dir,) = work_root.iterdir()
    assert getattr(caught.value, "__notes__", []) == [
        f"1 of 2 calendar years are complete in {work_dir}; rerunning with the same arguments computes only the others."]
    assert completed_stats_years(work_dir) == {1980}
    assert sorted(path.name for path in (work_dir / "years").iterdir()) == ["1980.json"]


def test_checkpoints_of_another_run_or_unreadable_files_are_refused_and_partial_files_ignored(
        tmp_path: Path, synthetic_store: Store, synthetic_cache: Put) -> None:
    """A year of another run, a truncated year, and a year with impossible content are refused; a partial file is ignored."""
    geometry = _geometry()
    cache = _cache(tmp_path / "cache", synthetic_store, synthetic_cache)
    geometry_path = write_geometry(tmp_path / "basin.geometry", geometry)
    work_root = tmp_path / "work"
    first = _run_stats(tmp_path, cache, geometry_path, "first", work_root=work_root)
    years = first.work_dir / "years"
    coordinates_sha256 = store_coordinates_sha256(read_store_coordinates(cache, 1980))
    other = work_root / storm_stats_id(geometry.fingerprint, coordinates_sha256, FIRST_START, LAST_WINDOW,
                                       stores=_stores(cache), duration_h=6, check_every_h=4, threshold_in=2.0) / "years"
    other.mkdir(parents=True)
    shutil.copyfile(years / "1980.json", other / "1980.json")
    with pytest.raises(ValueError, match="1980.json belongs to another statistics run"):
        _run_stats(tmp_path, cache, geometry_path, "other", work_root=work_root, threshold_in=2.0)

    data = (years / "1981.json").read_bytes()
    (years / "1981.json").write_bytes(data[: len(data) // 2])
    with pytest.raises(ValueError, match="1981.json is not a readable statistics checkpoint"):
        _run_stats(tmp_path, cache, geometry_path, "truncated", work_root=work_root)
    (years / "1981.json").unlink()
    (years / "1981.json.partial").write_bytes(data[: len(data) // 2])
    again = _run_stats(tmp_path, cache, geometry_path, "again", work_root=work_root)
    assert (again.years_computed, again.years_reused) == ((1981,), (1980,))
    assert sorted(path.name for path in years.iterdir()) == ["1980.json", "1981.json", "1981.json.partial"]
    assert (years / "1981.json.partial").read_bytes() == data[: len(data) // 2]
    assert (years / "1981.json").read_bytes() == data and again.output.read_bytes() == first.output.read_bytes()

    for group, column, change in (("windows", "place_row", 1), ("flags", "max_count", -300), ("windows", "kernel_sum",
                                                                                              10**9)):
        document = json.loads(data)
        document[group][column][0] += change
        (years / "1981.json").write_text(json.dumps(document), encoding="utf-8")
        with pytest.raises(ValueError, match="1981.json is malformed: "):
            _run_stats(tmp_path, cache, geometry_path, "tampered", work_root=work_root)
    document = json.loads(data)
    document["omitted"].append(document["windows"]["start"][0])
    (years / "1981.json").write_text(json.dumps(document), encoding="utf-8")
    with pytest.raises(ValueError, match="do not list each of the year's window starts once"):
        _run_stats(tmp_path, cache, geometry_path, "tampered", work_root=work_root)
    assert not (tmp_path / "tampered").exists()


def test_storm_stats_id_hashes_the_identity_members(tmp_path: Path, synthetic_store: Store,
                                                   synthetic_cache: Put) -> None:
    """The identifier is the SHA-256 of the canonical identity JSON; a last start off the interval is refused."""
    import hashlib

    cache = _cache(tmp_path / "cache", synthetic_store, synthetic_cache, years=(1980,))
    coordinates = read_store_coordinates(cache, 1980)
    assert store_coordinates_sha256(coordinates) == hashlib.sha256(LATITUDES.astype("<f8").tobytes()
                                                                   + LONGITUDES.astype("<f8").tobytes()).hexdigest()
    stores: dict[int, str | None] = {year: "c" * 64 for year in range(1979, 2025)}
    stores[2025] = None
    members = ",".join(f'"{year}":"' + "c" * 64 + '"' for year in range(1979, 2025)) + ',"2025":"absent"'
    text = ('{"algorithm_revision":1,"check_every_h":24,"contract":"' + STATS_ID_CONTRACT + '",'
            '"duration_h":72,"first_start":"1979-02-01T00:00:00","geometry_fingerprint":"' + "a" * 64 + '",'
            '"last_start":"2024-12-31T00:00:00","store_coordinates_sha256":"' + "b" * 64 + '","stores":{' + members
            + '},"threshold_in":"10.0","version":"1.0"}')
    assert stats_module.STATS_ALGORITHM_REVISION == 1
    assert storm_stats_id("a" * 64, "b" * 64, "1979-02-01T00", "2024-12-31T00", stores=stores) == hashlib.sha256(
        text.encode("utf-8")).hexdigest()
    assert storm_stats_id("a" * 64, "b" * 64, "1979-02-01T00", "2024-12-31T00", stores=stores, threshold_in=0.1) == (
        hashlib.sha256(text.replace('"threshold_in":"10.0"', '"threshold_in":"0.1"').encode("utf-8")).hexdigest())
    with pytest.raises(ValueError, match="whole multiple of 24 hours"):
        storm_stats_id("a" * 64, "b" * 64, "1979-02-01T00", "2024-12-31T05", stores=stores)
    with pytest.raises(ValueError, match="coordinates_sha256"):
        storm_stats_id("a" * 64, "B" * 64, "1979-02-01T00", "2024-12-31T00", stores=stores)
    with pytest.raises(ValueError, match=r"exactly the store years \[1979, .*, 2025\] that the windows read"):
        storm_stats_id("a" * 64, "b" * 64, "1979-02-01T00", "2024-12-31T00",
                       stores={year: digest for year, digest in stores.items() if year != 2025})
    with pytest.raises(ValueError, match="digest of the 2025 store"):
        storm_stats_id("a" * 64, "b" * 64, "1979-02-01T00", "2024-12-31T00", stores={**stores, 2025: "absent"})
    with pytest.raises(ValueError, match="StoreCoordinates"):
        store_coordinates_sha256("coordinates")  # type: ignore[arg-type]


def test_a_store_that_becomes_present_selects_a_new_run_and_stores_of_other_years_change_nothing(
        tmp_path: Path, synthetic_store: Store, synthetic_cache: Put) -> None:
    """A store recorded absent and later present is never read from old years; an unrelated store changes no file."""
    geometry = _geometry()
    cache = _cache(tmp_path / "cache", synthetic_store, synthetic_cache, years=(1980,))
    cache.write_snapshot({**cache.read_snapshot(), 1981: None})
    geometry_path = write_geometry(tmp_path / "basin.geometry", geometry)
    work_root = tmp_path / "work"
    absent = _run_stats(tmp_path, cache, geometry_path, "absent", work_root=work_root)
    assert absent.years_computed == (1980, 1981)

    first, counts = COUNTS[1981]
    objects = synthetic_store(1981, first, counts, LATITUDES, LONGITUDES, chunks=CHUNKS)
    cache.write_snapshot({**cache.read_snapshot(), 1981: synthetic_cache(cache, 1981, objects)})
    present = _run_stats(tmp_path, cache, geometry_path, "present", work_root=work_root)
    assert present.stats_id != absent.stats_id and (present.years_computed, present.years_reused) == ((1980, 1981), ())
    assert present.work_dir.parent == absent.work_dir.parent and completed_stats_years(absent.work_dir) == {1980, 1981}
    fresh = _run_stats(tmp_path, cache, geometry_path, "fresh", work_root=tmp_path / "fresh-work")
    assert present.output.read_bytes() == fresh.output.read_bytes() != absent.output.read_bytes()
    assert present.inputs_fingerprint == fresh.inputs_fingerprint != absent.inputs_fingerprint

    later, later_counts = COUNTS[1980]
    unrelated = synthetic_store(1983, later.replace("1980", "1983"), later_counts, LATITUDES, LONGITUDES, chunks=CHUNKS)
    cache.write_snapshot({**cache.read_snapshot(), 1983: synthetic_cache(cache, 1983, unrelated), 1990: None})
    reused = _run_stats(tmp_path, cache, geometry_path, "reused", work_root=work_root)
    assert (reused.stats_id, reused.years_computed, reused.years_reused) == (present.stats_id, (), (1980, 1981))
    recomputed = _run_stats(tmp_path, cache, geometry_path, "recomputed", work_root=tmp_path / "other-work")
    for report in (reused, recomputed):
        assert report.output.read_bytes() == present.output.read_bytes()
        assert report.flags_output.read_bytes() == present.flags_output.read_bytes()
        assert report.inputs_fingerprint == present.inputs_fingerprint


def test_a_year_whose_recorded_inputs_the_cache_no_longer_holds_is_refused_by_name(
        tmp_path: Path, synthetic_store: Store, synthetic_cache: Put) -> None:
    """A changed chunk that only the 1981 year read refuses that year, without a note about the years kept."""
    geometry = _geometry()
    cache = _cache(tmp_path / "cache", synthetic_store, synthetic_cache)
    geometry_path = write_geometry(tmp_path / "basin.geometry", geometry)
    work_root = tmp_path / "work"
    first = _run_stats(tmp_path, cache, geometry_path, "first", work_root=work_root)
    years = first.work_dir / "years"
    documents = {year: json.loads((years / f"{year}.json").read_bytes()) for year in (1980, 1981)}
    assert {line.split(" ")[0] for line in documents[1980]["input_entries"] if " .zmetadata " in line} == {"1980", "1981"}
    only_1981 = sorted(set(documents[1981]["input_entries"]) - set(documents[1980]["input_entries"]))
    store, key, digest = next(line for line in only_1981 if " APCP_surface/" in line).split(" ")
    original = cache.read_object(int(store), key)
    assert original is not None
    cache.put_object(int(store), key, original[:-1] + bytes([original[-1] ^ 1]), "", "",
                     replace_existing=True)
    cache.flush(int(store))
    with pytest.raises(ValueError, match="no longer describes the cache") as raised:
        _run_stats(tmp_path, cache, geometry_path, "refused", work_root=work_root)
    assert str(raised.value).startswith(f"{years / '1981.json'} no longer describes the cache: {store} {key} was read "
                                        f"with SHA-256 {digest}, but the cache now holds SHA-256 ")
    assert str(raised.value).endswith("remove the file to compute 1981 again.")
    assert getattr(raised.value, "__notes__", []) == [] and not (tmp_path / "refused").exists()
    cache.put_object(int(store), key, original, "", "", replace_existing=True)
    cache.flush(int(store))
    again = _run_stats(tmp_path, cache, geometry_path, "again", work_root=work_root)
    assert again.years_reused == (1980, 1981) and again.output.read_bytes() == first.output.read_bytes()


@pytest.mark.parametrize("phase", ["uncached_objects", "_load_year", "write_storm_stats"])
def test_an_interruption_after_the_identity_is_known_names_the_years_kept(
        tmp_path: Path, synthetic_store: Store, synthetic_cache: Put, monkeypatch: pytest.MonkeyPatch,
        phase: str) -> None:
    """Interrupting the cache check, the loading of reused years, or the table write adds the note that counts years."""
    geometry = _geometry()
    cache = _cache(tmp_path / "cache", synthetic_store, synthetic_cache)
    geometry_path = write_geometry(tmp_path / "basin.geometry", geometry)
    work_root = tmp_path / "work"
    first = _run_stats(tmp_path, cache, geometry_path, "first", work_root=work_root)
    if phase == "uncached_objects":
        (first.work_dir / "years" / "1981.json").unlink()

    def interrupt(*arguments: Any, **keywords: Any) -> None:
        raise KeyboardInterrupt

    monkeypatch.setattr(stats_module, phase, interrupt)
    with pytest.raises(KeyboardInterrupt) as caught:
        _run_stats(tmp_path, cache, geometry_path, "second", work_root=work_root)
    complete, rerun = (1, "computes only the others") if phase == "uncached_objects" else (2, "reuses them")
    assert caught.value.__notes__ == [f"{complete} of 2 calendar years are complete in {first.work_dir}; rerunning with "
                                      f"the same arguments {rerun}."]
    assert not (tmp_path / "second").exists()


def test_a_flag_report_that_fails_after_the_table_leaves_the_run_complete_and_a_rerun_writes_it(
        tmp_path: Path, synthetic_store: Store, synthetic_cache: Put, monkeypatch: pytest.MonkeyPatch) -> None:
    """The table is written, flags_error holds the error, and a rerun reuses every year and writes the report."""
    geometry = _geometry()
    cache = _cache(tmp_path / "cache", synthetic_store, synthetic_cache)
    geometry_path = write_geometry(tmp_path / "basin.geometry", geometry)
    work_root = tmp_path / "work"
    expected = _run_stats(tmp_path, cache, geometry_path, "expected", work_root=work_root)

    def refuse(path: Path, *arguments: Any, **keywords: Any) -> Path:
        raise PermissionError(13, "Access is denied", "flags.csv")

    with monkeypatch.context() as patch:
        patch.setattr(stats_module, "write_stats_flags", refuse)
        refused = _run_stats(tmp_path, cache, geometry_path, "refused", work_root=work_root)
    assert refused.flags_error == "Access is denied" and expected.flags_error is None
    assert refused.flags_output == tmp_path / "refused" / "storm-stats.stats-flags.csv" and not refused.flags_output.exists()
    assert refused.output.read_bytes() == expected.output.read_bytes()
    assert (refused.years_computed, refused.years_reused, refused.flagged_stamps) == ((), (1980, 1981),
                                                                                     expected.flagged_stamps)
    again = _run_stats(tmp_path, cache, geometry_path, "refused", work_root=work_root)
    assert again.flags_error is None and again.flags_output.read_bytes() == expected.flags_output.read_bytes()


def test_run_storm_stats_refuses_a_report_held_open_before_computing_anything(
        tmp_path: Path, synthetic_store: Store, synthetic_cache: Put, monkeypatch: pytest.MonkeyPatch,
        hold_open: Callable[[Path], contextlib.AbstractContextManager[None]]) -> None:
    """A flag report open in another program stops the run before a stamp is read or a work directory exists."""
    cache = _cache(tmp_path / "cache", synthetic_store, synthetic_cache)
    geometry_path = write_geometry(tmp_path / "basin.geometry", _geometry())
    flags = tmp_path / "out" / "storm-stats.stats-flags.csv"
    flags.parent.mkdir()
    flags.write_bytes(b"open in a spreadsheet")

    def never(*arguments: Any, **keywords: Any) -> None:
        raise AssertionError("a year was computed")

    monkeypatch.setattr(stats_module, "_year_windows", never)
    with hold_open(flags), pytest.raises(OSError, match="cannot be replaced: another program may hold it open"):
        run_storm_stats(geometry_path, cache.root, FIRST_START, LAST_START, tmp_path / "out" / "storm-stats.csv",
                        duration_h=6, check_every_h=4, work_root=tmp_path / "work")
    assert not (tmp_path / "work").exists() and [entry.name for entry in flags.parent.iterdir()] == [flags.name]
    assert flags.read_bytes() == b"open in a spreadsheet"


def test_year_checkpoints_retry_a_refused_rename_for_five_seconds(tmp_path: Path, synthetic_store: Store,
                                                                  synthetic_cache: Put,
                                                                  monkeypatch: pytest.MonkeyPatch) -> None:
    """Each year checkpoint is written with a 5 s rename budget rather than the 0.75 s default."""
    cache = _cache(tmp_path / "cache", synthetic_store, synthetic_cache)
    budgets: list[tuple[str, float]] = []
    original = stats_module.write_atomically

    def recording(path: Path, data: bytes, *, budget_seconds: float = 0.75) -> None:
        budgets.append((path.name, budget_seconds))
        original(path, data, budget_seconds=budget_seconds)

    monkeypatch.setattr(stats_module, "write_atomically", recording)
    compute_storm_stats(cache, _geometry(), FIRST_START, LAST_START, duration_h=6, check_every_h=4,
                        work_root=tmp_path / "work")
    assert sorted(budgets) == [("1980.json", 5.0), ("1981.json", 5.0)]


def test_storm_stats_memory_estimate_counts_one_worker() -> None:
    """The estimate adds the reader's blocks, the sums, the masks and flag buffers, the prefix sums, and the kernel sums."""
    geometry = _geometry()
    rows, columns = np.nonzero(geometry.binary.valid_stride4)
    height, width = int(rows.max() - rows.min()) + 5, int(columns.max() - columns.min()) + 6
    cells = height * width
    placements = geometry.binary.n_valid_stride4
    expected = (2 * 144 * cells * 2 + 144 * 128 * 256 * 2 + 4 * cells * 6 + cells * 11 + height * (width + 1) * 4
                + 3 * placements * 4)
    assert storm_stats_memory_estimate(geometry, 72, 24) == expected
    assert storm_stats_memory_estimate(geometry, 72, 72) < expected
    with pytest.raises(ValueError, match="duration_h"):
        storm_stats_memory_estimate(geometry, 0)


def test_statistics_module_names_the_extra_without_the_gdal_stack() -> None:
    """Without rasterio and shapely the ranking module imports and the statistics module names the extra."""
    program = (
        "import sys\n"
        "for name in ('rasterio', 'shapely'):\n"
        "    sys.modules[name] = None\n"
        "import stochastics.gridded.mirror.ranking\n"
        "try:\n"
        "    import stochastics.gridded.mirror.stats\n"
        "except ImportError as error:\n"
        "    print(error)\n"
    )
    completed = subprocess.run([sys.executable, "-c", program], capture_output=True, text=True, timeout=300)
    assert completed.returncode == 0, completed.stderr
    assert 'install "hydrostochastics[geo]"' in completed.stdout
