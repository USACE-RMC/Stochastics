"""Tests for stormhub-binary scan geometry: GeoJSON features, label windows, probe plans, and the construction."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pytest

pytest.importorskip("zstandard")
pytest.importorskip("scipy")
pytest.importorskip("rasterio")
pytest.importorskip("rioxarray")
xr = pytest.importorskip("xarray")
shapely_geometry = pytest.importorskip("shapely.geometry")

import stochastics.gridded.mirror.geometry as mirror_geometry  # noqa: E402

from stochastics.gridded.cache import ChunkCache  # noqa: E402
from stochastics.gridded.conventions import FILL_VALUE  # noqa: E402
from stochastics.gridded.decode import DomainWindow  # noqa: E402
from stochastics.gridded.fetch import StoreFetcher  # noqa: E402
from stochastics.gridded.scan_geometry import BinaryKernel, GeometryGrid, GeometryProbe  # noqa: E402
from stochastics.gridded.mirror.geometry import (  # noqa: E402
    PROBE_FIRST_STAMP,
    PROBE_LAST_STAMP,
    PROBE_YEAR,
    ProbePlan,
    StormhubBinaryGeometry,
    build_stormhub_binary,
    label_window,
    probe_plan,
    read_polygon_feature,
)
from stochastics.gridded.placement import fft_pad_shape  # noqa: E402
from stochastics.gridded.stamps import MissingChunkError, StampReader, read_store_coordinates  # noqa: E402

pytestmark = pytest.mark.filterwarnings("ignore:Use `@` matmul instead of `\\*` mul operator:PendingDeprecationWarning")

live = pytest.mark.skipif(os.environ.get("STOCHASTICS_NETWORK_TESTS", "") != "1",
                          reason="set STOCHASTICS_NETWORK_TESTS=1 to run live AORC reads")

Store = Callable[..., dict[str, bytes]]
Put = Callable[..., dict[str, str]]
HOUR = np.timedelta64(3600, "s")
LAT0, LON0, STEP = 46.0, -121.5, 0.01
LATITUDES = LAT0 + STEP * np.arange(40)
LONGITUDES = LON0 + STEP * np.arange(50)
STORE_START = np.datetime64("1980-04-30T00", "s")
CHUNKS = (48, 16, 32)
PROBE = slice(24, 97)
"""Store time indices of 1980-05-01T00 through 1980-05-04T00, the probe stamps of a store starting 1980-04-30T00."""

# Polygons are written in cell units: column u and row v, where the cell in row v and column u is centered on
# (u, v) and spans half a cell to each side. Each polygon is a rectangle with a rectangular notch cut from one
# corner, and every edge lies 0.3 of a cell inside a grid cell, so whether a cell overlaps a polygon is never
# decided by an edge on a cell boundary.
DOMAIN_RING = ((4.8, 2.8), (41.8, 2.8), (41.8, 22.8), (30.8, 22.8), (30.8, 33.8), (4.8, 33.8), (4.8, 2.8))
DOMAIN_RECTANGLES = ((4.8, 2.8, 41.8, 33.8), (30.8, 22.8, 41.8, 33.8))
WATERSHED_RING = ((13.8, 6.8), (21.8, 6.8), (21.8, 14.8), (9.8, 14.8), (9.8, 9.8), (13.8, 9.8), (13.8, 6.8))
WATERSHED_RECTANGLES = ((9.8, 6.8, 21.8, 14.8), (9.8, 6.8, 13.8, 9.8))


def _ring(vertices: tuple[tuple[float, float], ...]) -> list[list[float]]:
    """Return a ring given in cell units as GeoJSON longitude and latitude positions."""
    return [[LON0 + column * STEP, LAT0 + row * STEP] for column, row in vertices]


def _rectangle(left: float, bottom: float, right: float, top: float) -> list[list[float]]:
    """Return the closed ring of a rectangle given in cell units."""
    return _ring(((left, bottom), (right, bottom), (right, top), (left, top), (left, bottom)))


def _overlap(low: float, high: float, start: float, stop: float) -> float:
    """Return the length of the intersection of two intervals."""
    return max(0.0, min(high, stop) - max(low, start))


def _overlapping_cells(rectangles: tuple[tuple[float, float, float, float], ...]) -> np.ndarray:
    """Return the store cells that overlap a notched rectangle by a positive area, by direct iteration."""
    (left, bottom, right, top), (notch_left, notch_bottom, notch_right, notch_top) = rectangles
    cells = np.zeros((LATITUDES.size, LONGITUDES.size), dtype=bool)
    for row in range(LATITUDES.size):
        for column in range(LONGITUDES.size):
            inside = _overlap(column - 0.5, column + 0.5, left, right) * _overlap(row - 0.5, row + 0.5, bottom, top)
            notch = (_overlap(column - 0.5, column + 0.5, notch_left, notch_right)
                     * _overlap(row - 0.5, row + 0.5, notch_bottom, notch_top))
            cells[row, column] = inside - notch > 1e-9
    return cells


def _brute_force_placements(valid: np.ndarray, support: np.ndarray) -> np.ndarray:
    """Return the placements whose every support cell lies on a valid cell, by direct iteration."""
    height, width = support.shape
    placements = np.zeros((valid.shape[0] - height + 1, valid.shape[1] - width + 1), dtype=bool)
    for row in range(placements.shape[0]):
        for column in range(placements.shape[1]):
            placements[row, column] = bool(np.all(valid[row : row + height, column : column + width][support]))
    return placements


def _on_stride4(placements: np.ndarray) -> np.ndarray:
    """Return the placements restricted to rows and columns that are multiples of 4."""
    lattice = np.zeros(placements.shape, dtype=bool)
    lattice[::4, ::4] = True
    return placements & lattice


def _counts() -> np.ndarray:
    """Return seeded counts of a 150-stamp store with cells filled in every, some, or none of the probe stamps."""
    rng = np.random.default_rng(20260913)
    counts = rng.integers(0, 400, size=(150, LATITUDES.size, LONGITUDES.size)).astype(np.int16)
    counts[:, 20, 30] = FILL_VALUE  # filled in every stamp
    counts[PROBE, 30:33, 12:15] = FILL_VALUE  # filled in every probe stamp
    counts[PROBE, 5, 25] = FILL_VALUE  # filled in every probe stamp and in no other
    counts[:, 15, 35] = FILL_VALUE
    counts[24, 15, 35] = 7  # observed only in the first probe stamp
    counts[:, 28, 8] = FILL_VALUE
    counts[96, 28, 8] = 0  # observed only in the last probe stamp, without rain
    counts[:24, 3, 5] = counts[97:, 3, 5] = FILL_VALUE  # filled only outside the probe
    counts[::3, 10, 40] = FILL_VALUE  # filled in some probe stamps
    counts[PROBE, 25, 9] = FILL_VALUE
    counts[60, 25, 9] = 12  # observed only in stamp 60
    counts[:, 36, 45] = FILL_VALUE  # outside the domain grid
    return counts


COUNTS = _counts()
DOMAIN_CELLS = _overlapping_cells(DOMAIN_RECTANGLES)
WATERSHED_CELLS = _overlapping_cells(WATERSHED_RECTANGLES)
DOMAIN_GEOMETRY = {"type": "MultiPolygon", "coordinates": [[_ring(DOMAIN_RING)]]}
WATERSHED_GEOMETRY = {"type": "Polygon", "coordinates": [_ring(WATERSHED_RING)]}
PROBE_KEYS = tuple(f"APCP_surface/{t}.{y}.{x}" for t, y, x in sorted(
    {(t // CHUNKS[0], y // CHUNKS[1], x // CHUNKS[2])
     for t in range(24, 97) for y in range(3, 34) for x in range(5, 42)}))
"""Chunks holding the probe stamps of the domain's label window, rows 3 through 33 and columns 5 through 41."""


def _feature_collection(geometry: dict[str, Any]) -> dict[str, Any]:
    """Return a FeatureCollection holding one feature, with a crs member as published inputs carry."""
    return {"type": "FeatureCollection", "name": "input",
            "crs": {"type": "name", "properties": {"name": "urn:ogc:def:crs:OGC:1.3:CRS84"}},
            "features": [{"type": "Feature", "properties": {}, "geometry": geometry}]}


def _write_json(path: Path, document: object) -> Path:
    """Write a JSON document as UTF-8 and return its path."""
    path.write_bytes(json.dumps(document).encode("utf-8"))
    return path


def _inputs(tmp_path: Path, domain: dict[str, Any] = DOMAIN_GEOMETRY,
            watershed: dict[str, Any] = WATERSHED_GEOMETRY) -> tuple[Path, Path]:
    """Write domain and watershed files, by default the notched rectangles, and return their paths."""
    return (_write_json(tmp_path / "transposition-domain.geojson", _feature_collection(domain)),
            _write_json(tmp_path / "watershed-boundary.geojson", _feature_collection(watershed)))


def _objects(synthetic_store: Store, counts: np.ndarray = COUNTS,
             first_stamp: str = "1980-04-30T00") -> dict[str, bytes]:
    """Return the objects of a synthetic 1980 store on the 40 by 50 cell grid."""
    return synthetic_store(1980, first_stamp, counts, LATITUDES, LONGITUDES, chunks=CHUNKS)


def _cache(tmp_path: Path, objects: dict[str, bytes], synthetic_cache: Put,
           missing: tuple[str, ...] = ()) -> ChunkCache:
    """Write store objects into a new cache under tmp_path and record the 1980 store in its snapshot."""
    cache = ChunkCache(tmp_path / "cache")
    cache.write_snapshot({1980: synthetic_cache(cache, 1980, objects, missing=missing)})
    return cache


def _chunks_outside_the_probe(objects: dict[str, bytes]) -> tuple[str, ...]:
    """Return the precipitation chunk keys of a store that the probe does not read."""
    return tuple(key for key in objects if key.startswith("APCP_surface/") and key.partition("/")[2][:1].isdigit()
                 and key not in PROBE_KEYS)


def test_probe_constants_name_the_contract_probe() -> None:
    """The probe is store 1980, stamps 1980-05-01T00 through 1980-05-04T00 inclusive, at a resolution of seconds."""
    assert PROBE_YEAR == 1980 and type(PROBE_YEAR) is int
    assert PROBE_FIRST_STAMP.dtype == PROBE_LAST_STAMP.dtype == np.dtype("datetime64[s]")
    assert (str(PROBE_FIRST_STAMP), str(PROBE_LAST_STAMP)) == ("1980-05-01T00:00:00", "1980-05-04T00:00:00")
    assert (PROBE_LAST_STAMP - PROBE_FIRST_STAMP) // HOUR + 1 == 73


POLYGON = {"type": "Polygon", "coordinates": [[[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 0.0]]]}
MULTIPOLYGON = {"type": "MultiPolygon", "coordinates": [POLYGON["coordinates"]], "bbox": [0.0, 0.0, 1.0, 1.0]}
FEATURE = {"type": "Feature", "properties": {"name": "bassin versant é"}, "geometry": POLYGON}


@pytest.mark.parametrize(("document", "geometry"), [
    ({"type": "FeatureCollection", "crs": {"type": "name", "properties": {"name": "urn:ogc:def:crs:EPSG::3857"}},
      "features": [{"type": "Feature", "properties": {}, "geometry": MULTIPOLYGON}]}, MULTIPOLYGON),
    ({"type": "FeatureCollection", "features": [FEATURE]}, POLYGON),
    (FEATURE, POLYGON),
    (POLYGON, POLYGON),
    (MULTIPOLYGON, MULTIPOLYGON),
], ids=["collection-with-crs", "collection", "feature", "polygon", "multipolygon"])
def test_read_polygon_feature_accepts_one_polygon_feature_in_each_form(tmp_path: Path, document: dict[str, Any],
                                                                       geometry: dict[str, Any]) -> None:
    """A FeatureCollection of one feature, a Feature, or a bare geometry gives its geometry; a crs member is ignored."""
    path = _write_json(tmp_path / "input.geojson", document)
    assert read_polygon_feature(path) == geometry
    assert read_polygon_feature(str(path)) == geometry


def _json(value: object) -> bytes:
    """Return a value as UTF-8 JSON bytes."""
    return json.dumps(value).encode("utf-8")


@pytest.mark.parametrize(("content", "message"), [
    (b'{"type": "Polygon", "name": "\xff"}', "UTF-8"),
    (b'{"type": "Polygon",', "JSON"),
    (b'{"type": "Polygon", "coordinates": [[[NaN, 0.0], [1.0, 0.0], [1.0, 1.0], [NaN, 0.0]]]}', "NaN"),
    (_json([POLYGON]), "not a JSON object"),
    (_json({"type": "FeatureCollection"}), "features array"),
    (_json({"type": "FeatureCollection", "features": FEATURE}), "features array"),
    (_json({"type": "FeatureCollection", "features": []}), "exactly one"),
    (_json({"type": "FeatureCollection", "features": [FEATURE, FEATURE]}), "exactly one"),
    (_json({"type": "FeatureCollection", "features": ["feature"]}), "not a Feature"),
    (_json({"type": "FeatureCollection", "features": [POLYGON]}), "not a Feature"),
    (_json({**FEATURE, "geometry": None}), "no geometry"),
    (_json({"type": "Feature", "properties": {}}), "no geometry"),
    (_json({**FEATURE, "geometry": [POLYGON]}), "no geometry"),
    (_json({"type": "Point", "coordinates": [0.0, 0.0]}), "'Point'"),
    (_json({"type": "GeometryCollection", "geometries": [POLYGON]}), "'GeometryCollection'"),
    (_json({**FEATURE, "geometry": {"type": "LineString", "coordinates": [[0.0, 0.0], [1.0, 1.0]]}}), "'LineString'"),
    (_json({"coordinates": POLYGON["coordinates"]}), "None"),
    (_json({"type": "Polygon", "coordinates": "0 0, 1 0, 1 1, 0 0"}), "coordinates array"),
    (_json({"type": "MultiPolygon"}), "coordinates array"),
], ids=["not-utf8", "not-json", "nan-constant", "top-level-array", "collection-without-features",
        "features-not-an-array", "no-feature", "two-features", "entry-not-an-object", "entry-not-a-feature",
        "null-geometry", "absent-geometry", "geometry-not-an-object", "point", "geometry-collection",
        "feature-with-a-line", "object-without-type", "coordinates-not-an-array", "coordinates-absent"])
def test_read_polygon_feature_rejects_every_other_document(tmp_path: Path, content: bytes, message: str) -> None:
    """Invalid text, other structures, feature counts other than one, and non-polygon geometries raise ValueError."""
    path = tmp_path / "input.geojson"
    path.write_bytes(content)
    with pytest.raises(ValueError, match=message):
        read_polygon_feature(path)


def test_read_polygon_feature_needs_an_existing_file(tmp_path: Path) -> None:
    """A missing file raises FileNotFoundError."""
    with pytest.raises(FileNotFoundError):
        read_polygon_feature(tmp_path / "missing.geojson")


def _random_bounds(rng: np.random.Generator, values: np.ndarray) -> tuple[float, float, int]:
    """Return two bounds for an axis, each a coordinate value or a nearby random value, and how many are coordinates."""
    bounds, exact = [], 0
    for _ in range(2):
        if rng.random() < 0.4:
            bounds.append(float(values[rng.integers(values.size)]))
            exact += 1
        else:
            bounds.append(float(rng.uniform(values[0] - 0.02, values[-1] + 0.02)))
    low, high = sorted(bounds)
    if rng.random() < 0.1:
        low, high = high, low
    return low, high, exact


def test_label_window_equals_xarray_label_slicing() -> None:
    """The window is xarray's label slice on random ascending coordinates, often with bounds equal to coordinates."""
    rng = np.random.default_rng(20260913)
    exact = empty = 0
    for _ in range(400):
        latitudes = 30.0 + np.cumsum(rng.uniform(0.001, 0.02, size=int(rng.integers(1, 30))))
        longitudes = -120.0 + np.cumsum(rng.uniform(0.001, 0.02, size=int(rng.integers(1, 30))))
        south, north, exact_latitudes = _random_bounds(rng, latitudes)
        west, east, exact_longitudes = _random_bounds(rng, longitudes)
        exact += exact_latitudes + exact_longitudes
        labels = xr.Dataset(coords={"latitude": latitudes, "longitude": longitudes,
                                    "row": ("latitude", np.arange(latitudes.size)),
                                    "column": ("longitude", np.arange(longitudes.size))})
        selected = labels.sel(latitude=slice(south, north), longitude=slice(west, east))
        rows, columns = selected["row"].to_numpy(), selected["column"].to_numpy()
        if rows.size == 0 or columns.size == 0:
            empty += 1
            with pytest.raises(ValueError, match="No (latitude|longitude)"):
                label_window(latitudes, longitudes, (west, south, east, north))
            continue
        window = label_window(latitudes, longitudes, (west, south, east, north))
        assert np.array_equal(rows, np.arange(window.lat_start, window.lat_stop))
        assert np.array_equal(columns, np.arange(window.lon_start, window.lon_stop))
    assert exact > 100 and 0 < empty < 200
    assert label_window(np.array([1.0, 2.0, 3.0, 4.0]), np.array([10.0, 20.0, 30.0]),
                        (20.0, 2.0, 30.0, 3.0)) == DomainWindow(1, 3, 1, 3)


LATITUDE_AXIS = np.array([10.0, 10.5, 11.0])
LONGITUDE_AXIS = np.array([-5.0, -4.0, -3.0, -2.0])
AXIS_BOUNDS = (-4.5, 10.2, -2.5, 11.0)


@pytest.mark.parametrize(("latitudes", "longitudes", "bounds", "message"), [
    (LATITUDE_AXIS[None, :], LONGITUDE_AXIS, AXIS_BOUNDS, "latitudes must be"),
    (np.array([]), LONGITUDE_AXIS, AXIS_BOUNDS, "latitudes must be"),
    (np.array([10.0, np.nan, 11.0]), LONGITUDE_AXIS, AXIS_BOUNDS, "latitudes must be"),
    (LATITUDE_AXIS.astype(str), LONGITUDE_AXIS, AXIS_BOUNDS, "latitudes must be"),
    (np.array([10.0, 10.5, 10.5]), LONGITUDE_AXIS, AXIS_BOUNDS, "latitudes must be strictly ascending"),
    (LATITUDE_AXIS, LONGITUDE_AXIS[::-1], AXIS_BOUNDS, "longitudes must be strictly ascending"),
    (LATITUDE_AXIS, LONGITUDE_AXIS, (-4.5, 10.2, -2.5), "bounds"),
    (LATITUDE_AXIS, LONGITUDE_AXIS, (-4.5, "south", -2.5, 11.0), "bounds"),
    (LATITUDE_AXIS, LONGITUDE_AXIS, (-4.5, 10.2, -2.5, float("nan")), "bounds"),
    (LATITUDE_AXIS, LONGITUDE_AXIS, (-4.5, 11.1, -2.5, 12.0), "No latitude"),
    (LATITUDE_AXIS, LONGITUDE_AXIS, (-3.9, 10.2, -3.1, 11.0), "No longitude"),
], ids=["two-dimensional", "empty", "not-finite", "text", "repeated-value", "descending", "three-bounds",
        "text-bound", "nan-bound", "no-latitude-inside", "no-longitude-inside"])
def test_label_window_rejects_unusable_coordinates_and_bounds(latitudes: np.ndarray, longitudes: np.ndarray,
                                                              bounds: tuple[Any, ...], message: str) -> None:
    """Coordinates are finite, strictly ascending vectors; bounds are four finite numbers enclosing a coordinate."""
    with pytest.raises(ValueError, match=message):
        label_window(latitudes, longitudes, bounds)


def test_probe_plan_locates_the_label_window_stamps_and_chunks(tmp_path: Path, synthetic_store: Store,
                                                               synthetic_cache: Put) -> None:
    """The plan holds the label window of the domain bounds, the probe's stamps, and exactly the chunks they occupy."""
    cache = _cache(tmp_path, _objects(synthetic_store), synthetic_cache)
    domain, _ = _inputs(tmp_path)
    positions = np.array(_ring(DOMAIN_RING))
    (west, south), (east, north) = positions.min(axis=0), positions.max(axis=0)
    rows = np.flatnonzero((LATITUDES >= south) & (LATITUDES <= north))
    columns = np.flatnonzero((LONGITUDES >= west) & (LONGITUDES <= east))
    plan = probe_plan(cache, domain)
    assert isinstance(plan, ProbePlan) and plan.year == 1980
    assert plan.window == DomainWindow(int(rows[0]), int(rows[-1]) + 1, int(columns[0]), int(columns[-1]) + 1)
    assert plan.window == DomainWindow(3, 34, 5, 42)
    assert (plan.time_start, plan.time_stop) == (24, 97)
    assert plan.stamps.dtype == np.dtype("datetime64[s]") and not plan.stamps.flags.writeable
    assert np.array_equal(plan.stamps, STORE_START + np.arange(24, 97) * HOUR)
    assert type(plan.keys) is tuple and plan.keys == PROBE_KEYS and len(PROBE_KEYS) == 18
    assert probe_plan(cache, str(domain)).keys == PROBE_KEYS


@pytest.mark.parametrize(("first_stamp", "stamps", "expected"), [
    ("1980-05-04T00", 30, (0, 1)),
    ("1980-04-01T00", 721, (720, 721)),
    ("1980-05-04T01", 30, None),
    ("1980-04-01T00", 720, None),
], ids=["store-starting-at-the-last-probe-stamp", "store-ending-at-the-first-probe-stamp",
        "store-starting-after-the-probe", "store-ending-before-the-probe"])
def test_probe_plan_includes_both_ends_of_the_probe(tmp_path: Path, synthetic_store: Store, synthetic_cache: Put,
                                                    first_stamp: str, stamps: int,
                                                    expected: tuple[int, int] | None) -> None:
    """The probe range includes both of its stamps; a store holding none of its stamps raises ValueError."""
    counts = np.zeros((stamps, LATITUDES.size, LONGITUDES.size), dtype=np.int16)
    cache = _cache(tmp_path, _objects(synthetic_store, counts, first_stamp), synthetic_cache)
    domain, _ = _inputs(tmp_path)
    if expected is None:
        with pytest.raises(ValueError, match="1980-05-01T00:00:00"):
            probe_plan(cache, domain)
        return
    plan = probe_plan(cache, domain)
    assert (plan.time_start, plan.time_stop) == expected
    assert np.array_equal(plan.stamps, np.datetime64(first_stamp, "s") + np.arange(*expected) * HOUR)
    assert {key.partition("/")[2].partition(".")[0] for key in plan.keys} == {str(expected[0] // CHUNKS[0])}


def test_probe_plan_needs_the_1980_store_in_the_snapshot(tmp_path: Path, synthetic_store: Store,
                                                         synthetic_cache: Put) -> None:
    """A never-probed 1980 store raises LookupError itself; a store recorded absent raises FileNotFoundError."""
    cache = ChunkCache(tmp_path / "cache")
    entry = synthetic_cache(cache, 1980, _objects(synthetic_store))
    domain, watershed = _inputs(tmp_path)
    cache.write_snapshot({1981: None})
    with pytest.raises(LookupError, match="1980") as plan_error:
        probe_plan(cache, domain)
    with pytest.raises(LookupError, match="1980") as build_error:
        build_stormhub_binary(cache, domain, watershed)
    assert type(plan_error.value) is LookupError and type(build_error.value) is LookupError
    cache.write_snapshot({1980: None})
    with pytest.raises(FileNotFoundError, match="1980"):
        probe_plan(cache, domain)
    cache.write_snapshot({1980: entry})
    assert probe_plan(cache, domain).year == 1980


@pytest.mark.parametrize("geometry", [
    {"type": "Polygon", "coordinates": [[[-121.4, 46.1], [-121.3, 46.2]]]},
    {"type": "Polygon", "coordinates": []},
    {"type": "MultiPolygon", "coordinates": []},
], ids=["two-position-ring", "polygon-without-rings", "multipolygon-without-parts"])
def test_probe_plan_rejects_coordinates_that_form_no_polygon(tmp_path: Path, geometry: dict[str, Any]) -> None:
    """Coordinates that form no polygon raise ValueError naming the file, before the cache is read."""
    domain, _ = _inputs(tmp_path, domain=geometry)
    with pytest.raises(ValueError, match="transposition-domain.geojson"):
        probe_plan(ChunkCache(tmp_path / "never-probed"), domain)


def test_build_stormhub_binary_matches_independent_references(tmp_path: Path, synthetic_store: Store,
                                                              synthetic_cache: Put) -> None:
    """Grid, valid cells, kernel, placements, resolutions, centroid, and probe match references that avoid GDAL."""
    objects = _objects(synthetic_store)
    cache = _cache(tmp_path, objects, synthetic_cache, missing=_chunks_outside_the_probe(objects))
    domain, watershed = _inputs(tmp_path)
    geometry = build_stormhub_binary(cache, str(domain), watershed)
    assert isinstance(geometry, StormhubBinaryGeometry)

    positions = np.array(_ring(DOMAIN_RING))
    (west, south), (east, north) = positions.min(axis=0), positions.max(axis=0)
    in_label_window = np.outer((LATITUDES >= south) & (LATITUDES <= north), (LONGITUDES >= west) & (LONGITUDES <= east))
    touched_rows, touched_columns = np.nonzero(DOMAIN_CELLS & in_label_window)
    window = (slice(touched_rows.min(), touched_rows.max() + 1),
              slice(touched_columns.min(), touched_columns.max() + 1))
    assert (window[0].start, window[0].stop, window[1].start, window[1].stop) == (3, 34, 5, 42)

    filled_in_every_probe_stamp = np.all(COUNTS[PROBE] == FILL_VALUE, axis=0)
    expected_valid = (DOMAIN_CELLS & ~filled_in_every_probe_stamp)[window]
    assert int(expected_valid.sum()) == 31 * 37 - 10 * 10 - 11
    assert geometry.valid_cells.dtype == np.bool_ and not geometry.valid_cells.flags.writeable
    assert np.array_equal(geometry.valid_cells, expected_valid)

    grid = geometry.grid
    assert (grid.lat_index0, grid.lon_index0, grid.rows, grid.columns, grid.crs) == (3, 5, 31, 37, "EPSG:4326")
    assert (grid.lat_first, grid.lon_first) == (LATITUDES[3], LONGITUDES[5])
    coordinates = xr.DataArray(np.zeros(grid.shape), dims=("latitude", "longitude"),
                               coords={"latitude": LATITUDES[3:34], "longitude": LONGITUDES[5:42]})
    transform = coordinates.rio.transform(recalc=True)
    assert (grid.resolution_x, grid.resolution_y) == (transform.a, transform.e)
    assert grid.resolution_x == pytest.approx(STEP, rel=1e-9) and grid.resolution_y == pytest.approx(STEP, rel=1e-9)

    shed = WATERSHED_CELLS[window]
    kernel_rows, kernel_columns = np.nonzero(shed)
    home = (int(kernel_rows.min()), int(kernel_columns.min()))
    expected_mask = shed[home[0] : kernel_rows.max() + 1, home[1] : kernel_columns.max() + 1]
    binary = geometry.binary
    assert (binary.home, binary.shape, binary.cell_count) == (home, expected_mask.shape, 105) == ((4, 5), (9, 13), 105)
    assert np.array_equal(binary.mask, expected_mask)
    expected_full = _brute_force_placements(expected_valid, expected_mask)
    assert np.array_equal(binary.valid_full, expected_full)
    assert np.array_equal(binary.valid_stride4, _on_stride4(expected_full))
    assert 0 < binary.n_valid_stride4 < binary.n_valid_full < expected_full.size

    polygon = shapely_geometry.shape(WATERSHED_GEOMETRY)
    assert geometry.watershed_centroid == (float(polygon.centroid.x), float(polygon.centroid.y))
    (left, bottom, right, top), (notch_left, notch_bottom, notch_right, notch_top) = WATERSHED_RECTANGLES
    area, notch = (right - left) * (top - bottom), (notch_right - notch_left) * (notch_top - notch_bottom)
    column = ((left + right) / 2 * area - (notch_left + notch_right) / 2 * notch) / (area - notch)
    row = ((bottom + top) / 2 * area - (notch_bottom + notch_top) / 2 * notch) / (area - notch)
    assert geometry.watershed_centroid == pytest.approx((LON0 + column * STEP, LAT0 + row * STEP), abs=1e-12)
    assert geometry.probe == GeometryProbe(1980, "1980-05-01T00:00:00", "1980-05-04T00:00:00", 73)


class _ReaderWithUnseenStamp(StampReader):
    """Stamp reader that reports the synthetic store's stamp 60 as unseen."""

    def frame(self, stamp: np.datetime64) -> np.ndarray | None:
        """Return None for stamp 60 and the cached counts of every other stamp."""
        if np.datetime64(stamp, "s") == STORE_START + 60 * HOUR:
            return None
        return super().frame(stamp)


def test_build_stormhub_binary_counts_an_unseen_stamp_as_missing(tmp_path: Path, synthetic_store: Store,
                                                                 synthetic_cache: Put,
                                                                 monkeypatch: pytest.MonkeyPatch) -> None:
    """An unseen stamp contributes nothing, so a cell observed only in that stamp is not valid."""
    cache = _cache(tmp_path, _objects(synthetic_store), synthetic_cache)
    domain, watershed = _inputs(tmp_path)
    monkeypatch.setattr(mirror_geometry, "StampReader", _ReaderWithUnseenStamp)
    geometry = build_stormhub_binary(cache, domain, watershed)
    counts = COUNTS.copy()
    counts[60] = FILL_VALUE
    expected = (DOMAIN_CELLS & ~np.all(counts[PROBE] == FILL_VALUE, axis=0))[3:34, 5:42]
    assert not expected[25 - 3, 9 - 5] and np.array_equal(geometry.valid_cells, expected)


def test_build_stormhub_binary_needs_every_probe_chunk(tmp_path: Path, synthetic_store: Store,
                                                       synthetic_cache: Put) -> None:
    """A probe chunk that is neither cached nor recorded absent raises MissingChunkError naming it."""
    cache = _cache(tmp_path, _objects(synthetic_store), synthetic_cache, missing=("APCP_surface/1.1.0",))
    domain, watershed = _inputs(tmp_path)
    assert "APCP_surface/1.1.0" in probe_plan(cache, domain).keys
    with pytest.raises(MissingChunkError, match=r"APCP_surface/1\.1\.0"):
        build_stormhub_binary(cache, domain, watershed)


@pytest.mark.parametrize(("watershed", "message"), [
    ({"type": "Polygon", "coordinates": [_rectangle(27.8, 18.8, 31.8, 21.8)]}, "invalid"),
    ({"type": "Polygon", "coordinates": [_rectangle(33.8, 25.8, 37.8, 28.8)]}, "invalid"),
    ({"type": "Polygon", "coordinates": [_rectangle(45.8, 35.8, 48.8, 38.8)]}, "no cell"),
], ids=["cell-filled-in-every-stamp", "notch-outside-the-domain", "beyond-the-domain-grid"])
def test_build_stormhub_binary_rejects_a_watershed_off_the_valid_cells(tmp_path: Path, synthetic_store: Store,
                                                                       synthetic_cache: Put,
                                                                       watershed: dict[str, Any], message: str) -> None:
    """A watershed touching an invalid cell, or touching no cell of the domain grid, raises ValueError."""
    cache = _cache(tmp_path, _objects(synthetic_store), synthetic_cache)
    domain, watershed_path = _inputs(tmp_path, watershed=watershed)
    with pytest.raises(ValueError, match=message):
        build_stormhub_binary(cache, domain, watershed_path)


def test_build_stormhub_binary_rejects_a_home_that_is_not_a_valid_placement(tmp_path: Path, synthetic_store: Store,
                                                                            synthetic_cache: Put,
                                                                            monkeypatch: pytest.MonkeyPatch) -> None:
    """An invalid home raises ValueError; valid watershed cells imply a valid home, so the rule is replaced."""
    cache = _cache(tmp_path, _objects(synthetic_store), synthetic_cache)
    domain, watershed = _inputs(tmp_path)

    def no_valid_placement(valid_cells: np.ndarray, kernel: np.ndarray) -> np.ndarray:
        shape = (valid_cells.shape[0] - kernel.shape[0] + 1, valid_cells.shape[1] - kernel.shape[1] + 1)
        return np.zeros(shape, dtype=bool)

    monkeypatch.setattr(mirror_geometry, "valid_placement_mask", no_valid_placement)
    with pytest.raises(ValueError, match=r"home placement \(4, 5\)"):
        build_stormhub_binary(cache, domain, watershed)


@pytest.mark.parametrize(("domain", "message"), [
    ({"type": "Polygon", "coordinates": [_rectangle(4.8, 9.8, 20.8, 10.3)]}, "label window .* 1 by 16 cells"),
    ({"type": "Polygon", "coordinates": [_rectangle(10.4, 10.4, 12.6, 12.6),
                                         _rectangle(10.45, 10.45, 12.55, 12.55)[::-1]]}, "touches no cell"),
    ({"type": "Polygon", "coordinates": [_rectangle(60.8, 2.8, 70.8, 10.8)]}, "No longitude"),
    ({"type": "MultiPolygon", "coordinates": [[_rectangle(20.8, 9.4, 22.2, 9.45)],
                                              [_rectangle(20.8, 11.55, 22.2, 11.6)],
                                              [_rectangle(20.8, 9.8, 22.2, 10.2)]]}, "clipped .* 1 by 2 cells"),
], ids=["one-row-label-window", "frame-around-the-label-window", "beyond-the-coordinates", "one-row-clipped-grid"])
def test_build_stormhub_binary_rejects_domains_without_a_usable_grid(tmp_path: Path, synthetic_store: Store,
                                                                     synthetic_cache: Put, domain: dict[str, Any],
                                                                     message: str) -> None:
    """A window or clipped grid less than two cells wide, or a domain touching none of its cells, raises ValueError."""
    cache = _cache(tmp_path, _objects(synthetic_store), synthetic_cache)
    domain_path, watershed = _inputs(tmp_path, domain=domain)
    with pytest.raises(ValueError, match=message):
        build_stormhub_binary(cache, domain_path, watershed)


SMALL_VALID = np.ones((6, 8), dtype=bool)
SMALL_VALID[3, 4] = False
SMALL_MASK = np.array([[True, False], [True, True]])
SMALL_FULL = _brute_force_placements(SMALL_VALID, SMALL_MASK)
SMALL_STRIDE4 = _on_stride4(SMALL_FULL)
SMALL_PROBE = GeometryProbe(1980, "1980-05-01T00:00:00", "1980-05-04T00:00:00", 73)
PLAN_STAMPS = STORE_START + np.array([24, 25]) * HOUR


def _point(row: int, column: int) -> np.ndarray:
    """Return a placement grid of the small geometry that marks one placement."""
    point = np.zeros(SMALL_FULL.shape, dtype=bool)
    point[row, column] = True
    return point


def _small_geometry(**overrides: Any) -> StormhubBinaryGeometry:
    """Return a small valid stormhub-binary geometry, with constructor arguments overridden."""
    parts: dict[str, Any] = {
        "grid": GeometryGrid(10, 20, 6, 8, 46.1, -121.3, 0.01, 0.01),
        "valid_cells": SMALL_VALID,
        "binary": BinaryKernel(SMALL_MASK, 1, 5, SMALL_FULL, SMALL_STRIDE4),
        "watershed_centroid": (-121.25, 46.12),
        "probe": SMALL_PROBE,
    }
    parts.update(overrides)
    return StormhubBinaryGeometry(**parts)


def _small_plan(**overrides: Any) -> ProbePlan:
    """Return a small valid probe plan, with constructor arguments overridden."""
    parts: dict[str, Any] = {"year": 1980, "window": DomainWindow(1, 3, 2, 5), "time_start": 24, "time_stop": 26,
                             "stamps": PLAN_STAMPS, "keys": ("APCP_surface/0.0.0",)}
    parts.update(overrides)
    return ProbePlan(**parts)


def test_probe_plan_and_geometry_hold_validated_read_only_parts() -> None:
    """Constructors keep read-only copies, store NumPy integers as Python integers, and keep keys as a tuple."""
    stamps = PLAN_STAMPS.copy()
    plan = _small_plan(time_start=np.int64(24), time_stop=np.intp(26), stamps=stamps, keys=["APCP_surface/0.0.0"])
    stamps[0] = STORE_START
    assert plan.stamps[0] == PLAN_STAMPS[0] and not plan.stamps.flags.writeable
    assert type(plan.time_start) is int and type(plan.time_stop) is int and plan.keys == ("APCP_surface/0.0.0",)
    valid = SMALL_VALID.copy()
    geometry = _small_geometry(valid_cells=valid, watershed_centroid=[np.float64(-121.25), 46])
    valid[0, 0] = False
    assert geometry.valid_cells[0, 0] and not geometry.valid_cells.flags.writeable
    assert geometry.watershed_centroid == (-121.25, 46.0) and type(geometry.watershed_centroid[1]) is float


INVALID_PARTS: list[tuple[str, Callable[[], object]]] = [
    ("plan-three-digit-year", lambda: _small_plan(year=980)),
    ("plan-window-of-another-type", lambda: _small_plan(window=(1, 3, 2, 5))),
    ("plan-negative-start", lambda: _small_plan(time_start=-1, time_stop=1)),
    ("plan-empty-range", lambda: _small_plan(time_stop=24, stamps=PLAN_STAMPS[:0])),
    ("plan-float-start", lambda: _small_plan(time_start=24.0)),
    ("plan-hourly-stamps", lambda: _small_plan(stamps=PLAN_STAMPS.astype("datetime64[h]"))),
    ("plan-stamp-count", lambda: _small_plan(stamps=PLAN_STAMPS[:1])),
    ("plan-key-text", lambda: _small_plan(keys="APCP_surface/0.0.0")),
    ("plan-key-number", lambda: _small_plan(keys=("APCP_surface/0.0.0", 7))),
    ("geometry-grid-of-another-type", lambda: _small_geometry(grid=(10, 20, 6, 8))),
    ("geometry-valid-cells-shape", lambda: _small_geometry(valid_cells=SMALL_VALID[:, :-1])),
    ("geometry-valid-cells-type", lambda: _small_geometry(valid_cells=SMALL_VALID.astype(np.uint8))),
    ("geometry-kernel-of-another-type", lambda: _small_geometry(binary=SMALL_MASK)),
    ("geometry-placement-shape",
     lambda: _small_geometry(binary=BinaryKernel(SMALL_MASK, 1, 5, SMALL_FULL[:, :-1], SMALL_STRIDE4[:, :-1]))),
    ("geometry-window-beyond-the-grid",
     lambda: _small_geometry(binary=BinaryKernel(SMALL_MASK, 5, 5, SMALL_FULL, SMALL_STRIDE4))),
    ("geometry-home-not-valid",
     lambda: _small_geometry(binary=BinaryKernel(SMALL_MASK, 2, 3, SMALL_FULL, SMALL_STRIDE4))),
    ("geometry-home-cell-invalid",
     lambda: _small_geometry(binary=BinaryKernel(SMALL_MASK, 2, 3, SMALL_FULL | _point(2, 3), SMALL_STRIDE4))),
    ("geometry-centroid-nan", lambda: _small_geometry(watershed_centroid=(float("nan"), 46.12))),
    ("geometry-centroid-one-value", lambda: _small_geometry(watershed_centroid=(-121.25,))),
    ("geometry-probe-of-another-type", lambda: _small_geometry(probe="1980")),
]


@pytest.mark.parametrize("build", [build for _, build in INVALID_PARTS], ids=[name for name, _ in INVALID_PARTS])
def test_invalid_parts_raise_value_error(build: Callable[[], object]) -> None:
    """Every constraint on probe plans and stormhub-binary geometries raises ValueError."""
    with pytest.raises(ValueError):
        build()


def test_only_the_geometry_module_needs_the_gdal_stack() -> None:
    """The mirror package imports without the GDAL stack; its geometry module raises ImportError naming the extra."""
    program = (
        "import sys\n"
        "for name in ('rasterio', 'rioxarray', 'xarray', 'shapely'):\n"
        "    sys.modules[name] = None\n"
        "import stochastics.gridded.mirror as mirror\n"
        "assert mirror.__all__ == ['extract', 'geometry', 'ranking', 'stats']\n"
        "assert not any(name.startswith('stochastics.gridded.mirror.') for name in sys.modules)\n"
        "try:\n"
        "    import stochastics.gridded.mirror.geometry\n"
        "except ImportError as error:\n"
        "    print(error)\n"
    )
    completed = subprocess.run([sys.executable, "-c", program], capture_output=True, text=True, timeout=300)
    assert completed.returncode == 0, completed.stderr
    assert 'install "hydrostochastics[geo]"' in completed.stdout


@live
def test_duwamish_geometry_reproduces_the_published_grid(tmp_path: Path) -> None:
    """The live Duwamish probe reproduces the published grid, kernel, placements, resolutions, centroid, and steps."""
    basin = Path(__file__).resolve().parent / "fixtures" / "duwamish"
    domain, watershed = basin / "transposition-domain.geojson", basin / "watershed-boundary.geojson"
    assert read_polygon_feature(domain)["type"] == "MultiPolygon"
    assert read_polygon_feature(watershed)["type"] == "Polygon"
    cache = ChunkCache(tmp_path)
    fetcher = StoreFetcher(cache)
    fetcher.probe_stores([PROBE_YEAR])
    fetcher.ensure_metadata(PROBE_YEAR)
    plan = probe_plan(cache, domain)
    assert plan.window == DomainWindow(2751, 3499, 706, 1171)
    assert (plan.time_start, plan.time_stop) == (2904, 2977)
    assert plan.keys == tuple(f"APCP_surface/20.{row}.{column}" for row in range(21, 28) for column in range(2, 5))
    fetched = fetcher.fetch({PROBE_YEAR: plan.keys})
    assert (fetched.fetched, fetched.absent, fetched.bytes_fetched) == (21, 0, 777_980)

    geometry = build_stormhub_binary(cache, domain, watershed)
    grid, binary = geometry.grid, geometry.binary
    assert (grid.lat_index0, grid.lon_index0, grid.shape) == (2751, 706, (748, 465))
    assert grid.window == plan.window
    assert (binary.shape, binary.home, binary.cell_count) == ((56, 128), (503, 211), 2397)
    assert (binary.n_valid_full, binary.n_valid_stride4, int(geometry.valid_cells.sum())) == (92121, 5808, 199636)
    assert (repr(grid.resolution_x), repr(grid.resolution_y)) == ("0.008332999999993262", "0.008332999999999997")
    assert tuple(repr(value) for value in grid.index_origin) == ("-124.12106850000475", "42.9199165")
    coordinates = read_store_coordinates(cache, PROBE_YEAR)
    longitude, latitude = coordinates.longitude, coordinates.latitude
    assert repr(float(longitude[grid.lon_index0 + 1] - longitude[grid.lon_index0])) == "0.008332999999993262"
    assert repr(float(latitude[grid.lat_index0 + 1] - latitude[grid.lat_index0])) == "0.008333000000000368"
    assert tuple(repr(value) for value in geometry.watershed_centroid) == ("-121.85252820446269", "47.29225952959413")
    assert fft_pad_shape(grid.shape, [binary.shape]) == (810, 600)
    assert geometry.probe == GeometryProbe(1980, "1980-05-01T00:00:00", "1980-05-04T00:00:00", 73)
