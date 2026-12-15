"""The polygon readers: WKB parsing, ring preparation, GeoPackage and GeoJSON reading, and the read-only URI.

The readers are pure Python. These tests call the private WKB parser, ring orientation and read-only URI
helpers directly, pin the prepared rings (closing and consecutive duplicate vertices removed, exteriors
counter-clockwise, holes clockwise) and the polygons the public readers build from them, exercise the path and
geometry checks, and show in a fresh interpreter that reading never starts .NET.
"""

from __future__ import annotations

import json
import struct
import subprocess
import sys
from collections.abc import Callable
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pytest


from stochastics.catalog.readers import (
    _orient_rings,
    _wkb_rings,
    read_geojson_polygon,
    read_geojson_rings,
    read_geopackage_polygon,
    read_wkb_polygon,
)
from stochastics.geometry import Grid, Polygon, rasterize

Ring = list[tuple[float, float]]


def _wkb_polygon(rings: list[Ring]) -> bytes:
    """Encode a little-endian two-dimensional WKB Polygon from closed vertex lists."""
    parts = [struct.pack("<BII", 1, 3, len(rings))]
    for ring in rings:
        parts.append(struct.pack("<I", len(ring)))
        parts.extend(struct.pack("<dd", x, y) for x, y in ring)
    return b"".join(parts)


def _wkb_multipolygon(polygons: list[list[Ring]]) -> bytes:
    """Encode a little-endian two-dimensional WKB MultiPolygon."""
    return struct.pack("<BII", 1, 6, len(polygons)) + b"".join(_wkb_polygon(rings) for rings in polygons)


def _square(x0: float, y0: float, size: float, clockwise: bool = False) -> Ring:
    """Return a closed square ring with the requested winding."""
    ring = [(x0, y0), (x0 + size, y0), (x0 + size, y0 + size), (x0, y0 + size), (x0, y0)]
    return ring[::-1] if clockwise else ring


def _signed_area(x: np.ndarray, y: np.ndarray) -> float:
    """Return the shoelace signed area of an implicitly closed ring."""
    return 0.5 * float(np.dot(x, np.roll(y, -1)) - np.dot(np.roll(x, -1), y))


def test_multipolygon_parts_become_separate_ring_groups() -> None:
    """Two disjoint squares give two groups and two counter-clockwise exteriors."""
    data = _wkb_multipolygon([[_square(0.0, 0.0, 1.0)], [_square(3.0, 0.0, 1.0, clockwise=True)]])
    groups, end = _wkb_rings(memoryview(data), 0)
    assert end == len(data)
    assert [len(group) for group in groups] == [1, 1]
    oriented = _orient_rings(groups)
    assert [_signed_area(x, y) for x, y in oriented] == [1.0, 1.0]


def test_part_with_hole_keeps_its_hole_and_later_parts_stay_exteriors() -> None:
    """A holed part keeps one exterior and one hole; the next part is an exterior."""
    holed = [_square(0.0, 0.0, 4.0, clockwise=True), _square(1.0, 1.0, 1.0)]
    data = _wkb_multipolygon([holed, [_square(10.0, 0.0, 2.0)]])
    groups, end = _wkb_rings(memoryview(data), 0)
    assert end == len(data)
    assert [len(group) for group in groups] == [2, 1]
    oriented = _orient_rings(groups)
    assert [_signed_area(x, y) for x, y in oriented] == [16.0, -1.0, 4.0]


def test_single_polygon_is_one_group() -> None:
    """A Polygon geometry yields exactly one ring group."""
    data = _wkb_polygon([_square(0.0, 0.0, 4.0), _square(1.0, 1.0, 1.0, clockwise=True)])
    groups, end = _wkb_rings(memoryview(data), 0)
    assert end == len(data)
    assert [len(group) for group in groups] == [2]
    assert [_signed_area(x, y) for x, y in _orient_rings(groups)] == [16.0, -1.0]


def test_missing_geopackage_raises_and_creates_no_file(tmp_path: Path) -> None:
    """A missing path raises before SQLite can create a database file."""
    path = tmp_path / "absent.gpkg"
    with pytest.raises(FileNotFoundError, match=r"absent\.gpkg"):
        read_geopackage_polygon(path)
    assert not path.exists()


def test_directory_path_raises_file_not_found(tmp_path: Path) -> None:
    """A directory is not a GeoPackage file."""
    with pytest.raises(FileNotFoundError):
        read_geopackage_polygon(tmp_path)


def test_read_only_uri_escapes_reserved_characters_and_keeps_unc_servers() -> None:
    """Drive and UNC paths become read-only SQLite URIs with reserved characters escaped."""
    from pathlib import PureWindowsPath

    from stochastics.catalog.readers import _read_only_sqlite_uri

    assert _read_only_sqlite_uri(PureWindowsPath(r"C:\data\a#b%c d.gpkg")) == "file:C:/data/a%23b%25c%20d.gpkg?mode=ro"
    assert _read_only_sqlite_uri(PureWindowsPath(r"\\server\share\basin.gpkg")) == "file:////server/share/basin.gpkg?mode=ro"


SQUARE = {"type": "Polygon", "coordinates": [[[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0], [0.0, 0.0]]]}


@pytest.mark.parametrize(("document", "found"), [
    ({"type": "GeometryCollection", "geometries": [SQUARE]}, "GeometryCollection"),
    ({"type": "FeatureCollection", "features": [{"type": "Feature", "properties": {}, "geometry": None}]},
     "no geometry"),
    ({"type": "Feature", "properties": {}}, "no geometry"),
    ({"type": "FeatureCollection",
      "features": [{"type": "Feature", "properties": {}, "geometry": {"type": "Point", "coordinates": [1.0, 2.0]}}]},
     "Point"),
])
def test_geojson_without_polygon_geometry_raises_value_error(tmp_path: Path, document: dict[str, object],
                                                             found: str) -> None:
    """GeometryCollections, null or absent geometries, and other types raise ValueError naming what was found."""
    path = tmp_path / "shape.geojson"
    path.write_text(json.dumps(document), encoding="utf-8")
    with pytest.raises(ValueError, match=rf"{found}.*expected Polygon or MultiPolygon"):
        read_geojson_polygon(path)


def test_geojson_whose_top_level_is_not_an_object_raises_value_error(tmp_path: Path) -> None:
    """A document whose top level is a JSON array, not an object, raises ValueError."""
    path = tmp_path / "shape.geojson"
    path.write_text(json.dumps([SQUARE]), encoding="utf-8")
    with pytest.raises(ValueError, match=r"not a JSON object.*expected Polygon or MultiPolygon"):
        read_geojson_polygon(path)


HOLED_SQUARE = {"type": "Polygon", "coordinates": [
    [[10.0, 0.0], [10.0, 4.0], [14.0, 4.0], [14.0, 4.0], [14.0, 0.0], [10.0, 0.0]],
    [[11.0, 1.0], [12.0, 1.0], [12.0, 2.0], [11.0, 2.0], [11.0, 1.0]],
]}
"""A closed clockwise shell with a repeated position, and a closed counter-clockwise hole."""

TWO_PARTS = {"type": "MultiPolygon", "coordinates": [
    [[[0.0, 0.0], [2.0, 0.0], [2.0, 2.0], [0.0, 2.0], [0.0, 0.0]]],
    [[[5.0, 5.0], [5.0, 6.0], [6.0, 6.0], [6.0, 5.0]]],
]}
"""A closed counter-clockwise part, and a clockwise part written without its closing position."""

HOLED_SQUARE_RINGS = [([14.0, 14.0, 10.0, 10.0], [0.0, 4.0, 4.0, 0.0]),
                      ([11.0, 12.0, 12.0, 11.0], [2.0, 2.0, 1.0, 1.0])]
"""The rings of ``HOLED_SQUARE``: open, with the shell counter-clockwise and the hole clockwise."""

TWO_PARTS_RINGS = [([0.0, 2.0, 2.0, 0.0], [0.0, 0.0, 2.0, 2.0]), ([6.0, 6.0, 5.0, 5.0], [5.0, 6.0, 6.0, 5.0])]
"""The rings of ``TWO_PARTS``: open, with both shells counter-clockwise."""


def _feature(geometry: object) -> dict[str, object]:
    """Wrap a geometry in a GeoJSON Feature."""
    return {"type": "Feature", "properties": {}, "geometry": geometry}


def _write_geojson(tmp_path: Path, document: object) -> Path:
    """Write a JSON document to ``shape.geojson`` and return its path."""
    path = tmp_path / "shape.geojson"
    path.write_text(json.dumps(document), encoding="utf-8")
    return path


def _assert_rings(rings: list[tuple[np.ndarray, np.ndarray]], expected: list[tuple[list[float], list[float]]]) -> None:
    """Assert that rings hold exactly the expected float64 coordinates, ring by ring."""
    assert len(rings) == len(expected)
    for (x, y), (expected_x, expected_y) in zip(rings, expected):
        assert x.dtype == y.dtype == np.float64
        assert (x.tolist(), y.tolist()) == (expected_x, expected_y)


def test_geojson_rings_are_open_oriented_and_in_document_order(tmp_path: Path) -> None:
    """Every part of every feature gives its rings in order, open, deduplicated, and wound for the rasterizer."""
    document = {"type": "FeatureCollection", "features": [_feature(HOLED_SQUARE), _feature(TWO_PARTS)]}
    rings = read_geojson_rings(_write_geojson(tmp_path, document))
    _assert_rings(rings, HOLED_SQUARE_RINGS + TWO_PARTS_RINGS)
    assert [_signed_area(x, y) for x, y in rings] == [16.0, -1.0, 4.0, 1.0]


@pytest.mark.parametrize("wrap", [
    lambda geometry: geometry,
    _feature,
    lambda geometry: {"type": "FeatureCollection", "features": [_feature(geometry)]},
], ids=["geometry", "feature", "feature-collection"])
def test_geojson_rings_read_geometries_features_and_collections_alike(tmp_path: Path,
                                                                     wrap: Callable[[object], object]) -> None:
    """A bare MultiPolygon, a Feature, and a one-feature collection give the same rings, in the file's coordinates."""
    _assert_rings(read_geojson_rings(_write_geojson(tmp_path, wrap(TWO_PARTS))), TWO_PARTS_RINGS)


def test_geojson_rings_of_an_empty_feature_collection_are_empty(tmp_path: Path) -> None:
    """A FeatureCollection without features holds no rings."""
    assert read_geojson_rings(_write_geojson(tmp_path, {"type": "FeatureCollection", "features": []})) == []


@pytest.mark.parametrize(("document", "found"), [
    ({"type": "FeatureCollection", "features": [_feature(None)]}, "no geometry"),
    ({"type": "Point", "coordinates": [1.0, 2.0]}, "Point"),
    ([SQUARE], "not a JSON object"),
])
def test_geojson_rings_reject_documents_without_polygon_geometry(tmp_path: Path, document: object, found: str) -> None:
    """The rings reader applies the geometry checks of ``read_geojson_polygon``."""
    with pytest.raises(ValueError, match=rf"{found}.*expected Polygon or MultiPolygon"):
        read_geojson_rings(_write_geojson(tmp_path, document))


@pytest.mark.parametrize("reader", [read_geojson_rings, read_geojson_polygon], ids=["rings", "polygon"])
@pytest.mark.parametrize(("features", "message"), [
    (_feature(SQUARE), "features member that is not a JSON array"),
    ({}, "features member that is not a JSON array"),
    ("Feature", "features member that is not a JSON array"),
    (None, "features member that is not a JSON array"),
    (3, "features member that is not a JSON array"),
    ([_feature(SQUARE), "Feature"], "Entry 1 of the features in .* is not a JSON object"),
    ([7], "Entry 0 of the features in .* is not a JSON object"),
    ([None], "Entry 0 of the features in .* is not a JSON object"),
    ([[_feature(SQUARE)]], "Entry 0 of the features in .* is not a JSON object"),
], ids=["feature-object", "empty-object", "string", "null", "number", "string-entry", "number-entry", "null-entry",
        "list-entry"])
def test_feature_collections_need_a_list_of_feature_objects(tmp_path: Path, reader: Callable[[Path], object],
                                                            features: object, message: str) -> None:
    """A features member that is not a list, or an entry that is not an object, raises before any rasterizer call."""
    with pytest.raises(ValueError, match=message):
        reader(_write_geojson(tmp_path, {"type": "FeatureCollection", "features": features}))


def test_readers_never_start_dotnet(tmp_path: Path) -> None:
    """A fresh interpreter reads rings and a polygon without importing pythonnet or clr."""
    path = _write_geojson(tmp_path, {"type": "FeatureCollection", "features": [_feature(HOLED_SQUARE)]})
    program = (
        "import sys\n"
        "from stochastics.catalog.readers import read_geojson_polygon, read_geojson_rings\n"
        "rings = read_geojson_rings(sys.argv[1])\n"
        "polygon = read_geojson_polygon(sys.argv[1], source_crs='LOCAL', target_crs='LOCAL')\n"
        "loaded = [name for name in ('clr', 'pythonnet') if name in sys.modules]\n"
        "print(len(rings), polygon.area, loaded)\n"
    )
    completed = subprocess.run([sys.executable, "-c", program, str(path)], capture_output=True, text=True, timeout=120)
    assert completed.returncode == 0, completed.stderr
    assert completed.stdout.strip() == "2 15.0 []"


# -- polygons ------------------------------------------------------------------------------------

def _rings_of(polygon: Polygon) -> list[tuple[list[float], list[float]]]:
    """Return a polygon's rings as coordinate lists."""
    return [(ring.x.tolist(), ring.y.tolist()) for ring in polygon.rings]


def test_geojson_polygon_holds_the_prepared_rings(tmp_path: Path) -> None:
    """The polygon reader builds its polygon from exactly the rings the rings reader prepares."""
    document = {"type": "FeatureCollection", "features": [_feature(HOLED_SQUARE), _feature(TWO_PARTS)]}
    path = _write_geojson(tmp_path, document)
    polygon = read_geojson_polygon(path, source_crs="LOCAL", target_crs="LOCAL")
    assert isinstance(polygon, Polygon)
    assert _rings_of(polygon) == HOLED_SQUARE_RINGS + TWO_PARTS_RINGS
    assert polygon.area == 16.0 - 1.0 + 4.0 + 1.0
    assert polygon.validate() == (True, [])


def test_geojson_polygon_reprojects_with_pyproj(tmp_path: Path) -> None:
    """Positions are reprojected longitude first, exactly as pyproj transforms them."""
    pyproj = pytest.importorskip("pyproj")
    lon_lat = {"type": "Polygon", "coordinates": [[[-122.0, 47.0], [-121.0, 47.0], [-121.0, 48.0], [-122.0, 48.0],
                                                   [-122.0, 47.0]]]}
    polygon = read_geojson_polygon(_write_geojson(tmp_path, lon_lat))
    x, y = pyproj.Transformer.from_crs("EPSG:4326", "EPSG:5070", always_xy=True).transform(
        np.array([-122.0, -121.0, -121.0, -122.0]), np.array([47.0, 47.0, 48.0, 48.0]))
    assert _rings_of(polygon) == [(np.asarray(x).tolist(), np.asarray(y).tolist())]
    assert polygon.area > 0.0


def test_wkb_polygon_reads_parts_holes_and_both_byte_orders() -> None:
    """A MultiPolygon gives every part, a holed part keeps its hole, and big-endian WKB reads the same."""
    holed = [_square(0.0, 0.0, 4.0, clockwise=True), _square(1.0, 1.0, 1.0)]
    data = _wkb_multipolygon([holed, [_square(10.0, 0.0, 2.0)]])
    polygon = read_wkb_polygon(data)
    assert [ring.signed_area for ring in polygon.rings] == [16.0, -1.0, 4.0]
    assert all(ring.vertex_count == 4 for ring in polygon.rings)
    big = struct.pack(">BII", 0, 3, 1) + struct.pack(">I", 5) + b"".join(
        struct.pack(">dd", x, y) for x, y in _square(0.0, 0.0, 2.0))
    assert _rings_of(read_wkb_polygon(big)) == _rings_of(read_wkb_polygon(_wkb_polygon([_square(0.0, 0.0, 2.0)])))


def test_wkb_polygon_drops_z_and_m_and_duplicate_vertices() -> None:
    """XYZM ordinates are read and discarded; repeated vertices and the closing vertex are removed."""
    ring = [(0.0, 0.0), (1.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0), (0.0, 0.0)]
    data = struct.pack("<BIII", 1, 3003, 1, len(ring)) + b"".join(
        struct.pack("<dddd", x, y, 7.0, 9.0) for x, y in ring)
    assert _rings_of(read_wkb_polygon(data)) == [([0.0, 1.0, 1.0, 0.0], [0.0, 0.0, 1.0, 1.0])]


def test_wkb_polygon_refuses_other_geometries_and_trailing_bytes() -> None:
    """A Point, an unknown dimension flag, trailing bytes and truncated data raise ValueError."""
    with pytest.raises(ValueError, match="Unsupported WKB geometry type 1"):
        read_wkb_polygon(struct.pack("<BIdd", 1, 1, 0.0, 0.0))
    with pytest.raises(ValueError, match="dimension flag"):
        read_wkb_polygon(struct.pack("<BII", 1, 4003, 0))
    data = _wkb_polygon([_square(0.0, 0.0, 1.0)])
    with pytest.raises(ValueError, match="ends at byte"):
        read_wkb_polygon(data + b"\x00")
    for cut in (3, 11, 20):
        with pytest.raises(ValueError, match="truncated"):
            read_wkb_polygon(data[:cut])


def _write_geopackage(path: Path, blobs: list[bytes], srs_id: int = 5070) -> None:
    """Write a minimal GeoPackage with one feature table holding the given GeoPackage geometry blobs."""
    import sqlite3
    from contextlib import closing

    with closing(sqlite3.connect(str(path))) as connection:
        connection.executescript(
            "CREATE TABLE gpkg_geometry_columns (table_name TEXT NOT NULL, column_name TEXT NOT NULL, "
            "geometry_type_name TEXT NOT NULL, srs_id INTEGER NOT NULL, z TINYINT NOT NULL, m TINYINT NOT NULL, "
            "PRIMARY KEY (table_name, column_name));"
            "CREATE TABLE basins (fid INTEGER PRIMARY KEY AUTOINCREMENT, geom BLOB);")
        connection.execute("INSERT INTO gpkg_geometry_columns VALUES ('basins', 'geom', 'MULTIPOLYGON', ?, 0, 0)",
                           (srs_id,))
        for blob in blobs:
            connection.execute("INSERT INTO basins (geom) VALUES (?)", (blob,))
        connection.commit()


def test_geopackage_polygon_reads_every_feature_and_envelope_layout(tmp_path: Path) -> None:
    """Features with and without an envelope give one polygon in the layer's CRS, every part kept."""
    no_envelope = b"GP" + struct.pack("<BBi", 0, 1, 5070) + _wkb_multipolygon(
        [[_square(0.0, 0.0, 4000.0)], [_square(8000.0, 4000.0, 4000.0, clockwise=True)]])
    with_envelope = b"GP" + struct.pack("<BBi", 0, 0b011, 5070) + struct.pack("<4d", 0.0, 1.0, 0.0, 1.0) +         _wkb_polygon([_square(0.0, 8000.0, 4000.0)])
    path = tmp_path / "parts.gpkg"
    _write_geopackage(path, [no_envelope, with_envelope])
    polygon = read_geopackage_polygon(path)
    assert [ring.signed_area for ring in polygon.rings] == [16e6, 16e6, 16e6]
    assert polygon.area == 3 * 4000.0 * 4000.0
    mask = rasterize(polygon, Grid(0.0, 0.0, 4000.0, 4000.0, 3, 4, "EPSG:5070"))
    expected = np.zeros((3, 4))
    expected[0, 0] = expected[1, 2] = expected[2, 0] = 1.0
    np.testing.assert_array_equal(mask.to_dense_grid(), expected)
    with pytest.raises(ValueError, match="pass layer="):
        read_geopackage_polygon(path, layer="absent")


# -- the stormhub reader --------------------------------------------------------------------------

FILL = -3.4028234663852886e38
"""The DSS no-data fill value."""


def _write_storm(directory: Path, rank: int, start: str, extent: tuple[int, int, int, int],
                 frames: list[np.ndarray], point: tuple[float, float], mean: float, *,
                 offsets_h: list[int] | None = None, length_h: int = 1, versions: list[str] | None = None) -> None:
    """Write one stormhub rank directory: a STAC item and a DSS file of hourly SHG grids (millimeters).

    ``offsets_h`` places each record's start (default: consecutive hours), ``length_h`` sets each
    record's D-to-E span and ``versions`` each record's F part (default ``AORC``).
    """
    from hecdss import HecDss
    from hecdss.gridded_data import GriddedData

    folder = directory / str(rank)
    folder.mkdir(parents=True)
    item = {"type": "Feature", "geometry": {"type": "Point", "coordinates": list(point)},
            "properties": {"start_datetime": start, "aorc:statistics": {"mean": mean, "min": 0.0, "max": 9.0,
                                                                        "units": "inches"}}}
    (folder / f"{rank}.json").write_text(json.dumps(item), encoding="utf-8")
    first = datetime.fromisoformat(start.replace("Z", "+00:00")).replace(tzinfo=None)
    months = ("JAN", "FEB", "MAR", "APR", "MAY", "JUN", "JUL", "AUG", "SEP", "OCT", "NOV", "DEC")
    dss = HecDss(str(folder / f"storm-{rank}.dss"))
    try:
        for step, frame in enumerate(frames):
            offset = step if offsets_h is None else offsets_h[step]
            begin, end = first + timedelta(hours=offset), first + timedelta(hours=offset + length_h)
            stamp = [f"{t.day:02d}{months[t.month - 1]}{t.year:04d}:{t.hour:02d}00" for t in (begin, end)]
            if stamp[1].endswith(":0000"):
                previous = end - timedelta(days=1)
                stamp[1] = f"{previous.day:02d}{months[previous.month - 1]}{previous.year:04d}:2400"
            version = "AORC" if versions is None else versions[step]
            grid = GriddedData.create(path=f"/SHG/TEST/PRECIPITATION/{stamp[0]}/{stamp[1]}/{version}/",
                                      lowerLeftCellX=extent[0], lowerLeftCellY=extent[1], numberOfCellsX=extent[2],
                                      numberOfCellsY=extent[3], cellSize=4000.0, isInterval=1,
                                      data=np.asarray(frame, dtype=np.float32), dataUnits="MM")
            assert dss.put(grid) == 0
    finally:
        dss.close()


def test_stormhub_catalog_reads_a_synthetic_event_tree(tmp_path: Path) -> None:
    """Blocks, footprints, the covering grid, fill handling, date order and source cells reproduce by hand."""
    pytest.importorskip("hecdss")
    pyproj = pytest.importorskip("pyproj")
    from hecdss import HecDss

    from stochastics.catalog.blob import BlobProvenance, load_blob, write_catalog_blob
    from stochastics.catalog.catalog import make_catalog, make_grid, make_storm
    from stochastics.catalog.readers import read_stormhub_catalog

    HecDss.set_global_debug_level(1)
    events = tmp_path / "72hr-events"
    rng = np.random.default_rng(20261014)
    later = [rng.uniform(0.0, 5.0, size=(2, 3)).astype(np.float32) for _ in range(3)]
    later[0][1, 0] = later[1][1, 0] = later[2][1, 0] = FILL
    later[1][0, 2] = FILL
    earlier = [rng.uniform(0.0, 5.0, size=(3, 2)).astype(np.float32) for _ in range(2)]
    to_albers = pyproj.Transformer.from_crs("EPSG:4326", "EPSG:5070", always_xy=True)
    points = {1: (-96.0, 23.4), 2: (-95.99, 23.45)}
    _write_storm(events, 1, "2015-12-07T22:00:00Z", (10, 20, 3, 2), later, points[1], 1.25)
    _write_storm(events, 2, "2014-06-01T00:00:00Z", (12, 19, 2, 3), earlier, points[2], 2.5)
    (events / "storm-stats.csv").write_text("not a rank directory\n", encoding="utf-8")

    catalog, metadata, data_valid = read_stormhub_catalog(events, record_years=40.0, duration_hours=72.0)

    grid = make_grid(10 * 4000.0, 19 * 4000.0, 4000.0, 4000.0, rows=3, columns=4, crs_token="EPSG:5070")
    assert catalog.grid == grid
    assert [row["rank"] for row in metadata] == [2, 1]
    assert [row["steps"] for row in metadata] == [2, 3]
    assert [row["fill_cells"] for row in metadata] == [0, 4]
    expected_storms = []
    for rank, frames, footprint, mean in ((2, earlier, (0, 2), 2.5), (1, later, (1, 0), 1.25)):
        block_mm = np.stack(frames).astype(np.float64)  # DSS holds float32 millimeters
        block_mm[block_mm <= -1.0e30] = 0.0
        block = np.asarray(block_mm / 25.4, dtype=np.float32)
        source = grid.cell_containing(*to_albers.transform(*points[rank]))
        row = metadata[[r["rank"] for r in metadata].index(rank)]
        assert (row["source_row"], row["source_column"]) == source
        expected_storms.append(make_storm(block, footprint[0], footprint[1], 1.0,
                                          row["storm_date"], source[0], source[1], mean, 40.0))
    expected = make_catalog(grid, expected_storms, 40.0, 72.0, 72.0)
    assert catalog.content_fingerprint == expected.content_fingerprint
    assert catalog.validate()[0]
    valid = np.zeros((3, 4), dtype=bool)
    valid[0:3, 2:4] = True
    valid[1:3, 0:3] = True
    valid[2, 0] = False
    assert data_valid.tolist() == valid.tolist()

    path = tmp_path / "synthetic.blob"
    write_catalog_blob(catalog, path, provenance=BlobProvenance(selection="a synthetic stormhub tree"),
                       source_ranks=[row["rank"] for row in metadata], data_valid=data_valid)
    loaded, entries, loaded_valid = load_blob(path)
    assert loaded.content_fingerprint == catalog.content_fingerprint
    assert loaded_valid.tolist() == data_valid.tolist()
    assert [entry.source_rank for entry in entries] == [2, 1]

    subset, subset_metadata, _ = read_stormhub_catalog(events, record_years=40.0, ranks=[1], depth_unit="mm",
                                                       arrival_rate=3.0, arrival_rate_source="calibrated")
    assert [row["rank"] for row in subset_metadata] == [1]
    assert subset.arrival_rate == 3.0 and subset.arrival_rate_source == "calibrated"
    assert float(subset.storms[0].block.max()) == pytest.approx(float(np.max(np.stack(later))), rel=1e-6)
    with pytest.raises(FileNotFoundError, match=r"\[7\]"):
        read_stormhub_catalog(events, record_years=40.0, ranks=[1, 7])


def test_a_doubled_closing_vertex_is_removed() -> None:
    """Duplicates are removed before the closing vertex, so a ring closed twice still opens."""
    ring = [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0), (0.0, 0.0), (0.0, 0.0)]
    data = struct.pack("<BIII", 1, 3, 1, len(ring)) + b"".join(struct.pack("<dd", x, y) for x, y in ring)
    polygon = read_wkb_polygon(data)
    assert _rings_of(polygon) == [([0.0, 1.0, 1.0, 0.0], [0.0, 0.0, 1.0, 1.0])]
    assert polygon.validate() == (True, [])


def test_wkb_refuses_unknown_byte_orders_and_nested_multipolygons() -> None:
    """A byte order other than 0 or 1, and a MultiPolygon inside a MultiPolygon, raise ValueError."""
    data = bytearray(_wkb_polygon([_square(0.0, 0.0, 1.0)]))
    data[0] = 2
    with pytest.raises(ValueError, match="byte order 2"):
        read_wkb_polygon(bytes(data))
    nested = struct.pack("<BII", 1, 6, 1) + _wkb_multipolygon([[_square(0.0, 0.0, 1.0)]])
    with pytest.raises(ValueError, match="part must be a Polygon"):
        read_wkb_polygon(nested)


@pytest.mark.parametrize(("offsets", "length", "versions", "message"), [
    ([0, 6, 12], 1, None, "1-hour"),
    ([0], 6, None, "1-hour"),
    ([0, 0, 1], 1, ["AORC", "AORC2", "AORC"], "more than one record"),
])
def test_stormhub_catalog_refuses_records_that_are_not_single_hourly_steps(
        tmp_path: Path, offsets: list[int], length: int, versions: list[str] | None, message: str) -> None:
    """Records must be one hour long, one hour apart, and hold each start once across F parts."""
    pytest.importorskip("hecdss")
    pytest.importorskip("pyproj")
    from hecdss import HecDss

    from stochastics.catalog.readers import read_stormhub_catalog

    HecDss.set_global_debug_level(1)
    frames = [np.full((2, 3), 25.4, dtype=np.float32) for _ in offsets]
    _write_storm(tmp_path, 1, "2000-01-01T00:00:00Z", (10, 20, 3, 2), frames, (-96.0, 23.4), 1.0,
                 offsets_h=offsets, length_h=length, versions=versions)
    with pytest.raises(ValueError, match=message):
        read_stormhub_catalog(tmp_path, record_years=1.0)


@pytest.mark.parametrize(("header", "cut", "message"), [
    (b"GP" + struct.pack("<BBi", 0, 5 << 1, 5070), None, "envelope"),
    (b"GP" + struct.pack("<BBi", 0, 6 << 1, 5070), None, "envelope"),
    (b"GP" + struct.pack("<BBi", 0, 1 << 1, 5070) + b"\x00" * 8, 0, "truncated"),
    (b"GP" + struct.pack("<BBi", 0, 0, 5070), 7, "truncated"),
    (b"GP" + struct.pack("<BBi", 0, 0, 5070), 40, "truncated"),
    (b"GP\x00", 0, "truncated"),
])
def test_geopackage_polygon_refuses_malformed_blobs_with_value_error(
        tmp_path: Path, header: bytes, cut: int | None, message: str) -> None:
    """A bad envelope indicator or a short header or WKB raises ValueError, not KeyError or struct.error."""
    wkb = _wkb_polygon([_square(0.0, 0.0, 4000.0)])
    path = tmp_path / "bad.gpkg"
    _write_geopackage(path, [header + (wkb if cut is None else wkb[:cut])])
    with pytest.raises(ValueError, match=message):
        read_geopackage_polygon(path)


def test_geopackage_polygon_skips_features_flagged_empty(tmp_path: Path) -> None:
    """A blob whose header sets the empty-geometry flag contributes no ring."""
    full = b"GP" + struct.pack("<BBi", 0, 1, 5070) + _wkb_polygon([_square(0.0, 0.0, 4000.0)])
    empty = b"GP" + struct.pack("<BBi", 0, 0b10001, 5070)  # the flag alone decides; no WKB body is read
    path = tmp_path / "empty.gpkg"
    _write_geopackage(path, [full, empty])
    polygon = read_geopackage_polygon(path)
    assert [ring.signed_area for ring in polygon.rings] == [16e6]
