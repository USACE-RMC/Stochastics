"""A multi-part GeoPackage polygon reads with every part and rasterizes to its full area.

The expected mask is the analytic one.
"""

from __future__ import annotations

import sqlite3
import struct
from contextlib import closing
from pathlib import Path

import numpy as np

from stochastics.catalog.readers import read_geopackage_polygon
from stochastics.geometry import Grid
from stochastics.geometry import rasterize as pure_rasterize

CELL = 4000.0
SRS_ID = 5070


def _square(x0: float, y0: float) -> list[tuple[float, float]]:
    """Return a closed counter-clockwise square ring one grid cell wide."""
    return [(x0, y0), (x0 + CELL, y0), (x0 + CELL, y0 + CELL), (x0, y0 + CELL), (x0, y0)]


def _multipolygon_wkb(parts: list[list[tuple[float, float]]]) -> bytes:
    """Encode a little-endian WKB MultiPolygon whose parts have one ring each."""
    encoded = [struct.pack("<BII", 1, 6, len(parts))]
    for ring in parts:
        encoded.append(struct.pack("<BIII", 1, 3, 1, len(ring)))
        encoded.extend(struct.pack("<dd", x, y) for x, y in ring)
    return b"".join(encoded)


def _write_geopackage(path: Path, wkb: bytes) -> None:
    """Write a minimal GeoPackage with one feature table holding one geometry."""
    header = b"GP" + struct.pack("<BBi", 0, 1, SRS_ID)  # version 1, little-endian, no envelope
    with closing(sqlite3.connect(str(path))) as connection:
        connection.executescript(
            """
            PRAGMA application_id = 1196444487;
            PRAGMA user_version = 10301;
            CREATE TABLE gpkg_spatial_ref_sys (
                srs_name TEXT NOT NULL, srs_id INTEGER NOT NULL PRIMARY KEY,
                organization TEXT NOT NULL, organization_coordsys_id INTEGER NOT NULL,
                definition TEXT NOT NULL, description TEXT);
            CREATE TABLE gpkg_contents (
                table_name TEXT NOT NULL PRIMARY KEY, data_type TEXT NOT NULL,
                identifier TEXT UNIQUE, description TEXT DEFAULT '',
                last_change DATETIME NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now')),
                min_x DOUBLE, min_y DOUBLE, max_x DOUBLE, max_y DOUBLE,
                srs_id INTEGER REFERENCES gpkg_spatial_ref_sys (srs_id));
            CREATE TABLE gpkg_geometry_columns (
                table_name TEXT NOT NULL, column_name TEXT NOT NULL,
                geometry_type_name TEXT NOT NULL, srs_id INTEGER NOT NULL,
                z TINYINT NOT NULL, m TINYINT NOT NULL,
                PRIMARY KEY (table_name, column_name));
            CREATE TABLE basins (fid INTEGER PRIMARY KEY AUTOINCREMENT, geom BLOB);
            """
        )
        connection.execute("INSERT INTO gpkg_spatial_ref_sys VALUES (?, ?, ?, ?, ?, ?)",
                           ("NAD83 / Conus Albers", SRS_ID, "EPSG", SRS_ID, "undefined", None))
        connection.execute("INSERT INTO gpkg_contents (table_name, data_type, identifier, srs_id) VALUES (?, ?, ?, ?)",
                           ("basins", "features", "basins", SRS_ID))
        connection.execute("INSERT INTO gpkg_geometry_columns VALUES (?, ?, ?, ?, ?, ?)",
                           ("basins", "geom", "MULTIPOLYGON", SRS_ID, 0, 0))
        connection.execute("INSERT INTO basins (geom) VALUES (?)", (header + wkb,))
        connection.commit()


def test_multipart_geopackage_rasterizes_every_part(tmp_path: Path) -> None:
    """Two disjoint one-cell squares read back as two exteriors covering two cells."""
    path = tmp_path / "two-parts.gpkg"
    _write_geopackage(path, _multipolygon_wkb([_square(0.0, 0.0), _square(2 * CELL, CELL)]))
    python = read_geopackage_polygon(path)
    assert python.area == 2 * CELL * CELL
    pure = pure_rasterize(python, Grid(0.0, 0.0, CELL, CELL, 3, 4, "EPSG:5070"))
    assert pure.total_area == 2 * CELL * CELL
    expected = np.zeros((3, 4))
    expected[0, 0] = 1.0
    expected[1, 2] = 1.0
    np.testing.assert_array_equal(pure.to_dense_grid(), expected)
