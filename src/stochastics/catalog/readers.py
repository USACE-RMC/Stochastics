"""Read stormhub storm catalogs and polygon files: DSS, GeoPackage, GeoJSON and WKB.

The readers return the package's own objects:

- ``read_stormhub_catalog`` reads a stormhub event tree, with one directory per ranked
  storm holding a STAC item and a HEC-DSS file of AORC precipitation grids (records of
  other parameters in the file, such as temperature, are ignored), into an
  immutable ``StormCatalog``; it needs the ``catalogs`` extra (``hecdss`` and ``pyproj``).
- ``read_geopackage_polygon``, ``read_geojson_polygon`` and ``read_wkb_polygon`` read
  polygon geometry into ``stochastics.geometry.Polygon`` objects, and
  ``read_geojson_rings`` into NumPy coordinate arrays. Every reader prepares the rings the
  way the rasterizer expects them: a repeated closing vertex and consecutive duplicate
  vertices are removed, and in each polygon part the first ring is wound
  counter-clockwise as the exterior and the later rings clockwise as holes. The
  GeoPackage and GeoJSON polygon readers reproject with ``pyproj`` (the ``catalogs``
  extra) when the source and target coordinate reference systems differ, because the
  package never transforms coordinates afterwards.

The storm reader follows these data conventions:

- DSS grid records store row 0 at the south edge, with cell indices counted from the
  projection origin. That matches the catalog grid, whose row 0 is the bottom row,
  so no rows are flipped.
- DSS depths are millimeters. ``depth_unit="in"``, the default, converts them to
  inches, the unit of the STAC items' ``aorc:statistics``.
- DSS grids mark undefined cells with a large negative fill value, and the records
  declare that an undefined cell represents zero depth. Two kinds of cells share that
  encoding: cells without observations, such as ocean cells or cells outside the
  contiguous United States where AORC data do not exist, which are fill in every
  record of every storm; and dry cells stored as fill in some storms only. The reader
  turns both into zero depth and also returns a validity grid, so callers can remove
  the cells without observations from the transposition domain.
- A storm whose source record is missing its final hours has fewer time steps; it is
  never padded. A gap between records raises an error, because closing the gap would
  shift every later step.
"""

from __future__ import annotations

import json
import struct
from datetime import datetime, timedelta
from pathlib import Path, PurePath
from typing import Any, Callable, Iterable, Sequence

import numpy as np

from stochastics.catalog.catalog import StormCatalog, make_catalog, make_grid, make_storm
from stochastics.geometry.polygon import Polygon, Ring

__all__ = [
    "read_geojson_polygon",
    "read_geojson_rings",
    "read_geopackage_polygon",
    "read_stormhub_catalog",
    "read_wkb_polygon",
]

_FILL_THRESHOLD = -1.0e30
"""Values at or below this are DSS no-data fill (≈ −3.4e38), never physical depths."""

_MM_PER_INCH = 25.4

_PRECIPITATION_PART = "PRECIPITATION"
"""C part of stormhub's precipitation grid records; the storm reader reads no other records."""

_ONE_HOUR = timedelta(hours=1)
"""The AORC record interval, the only step the storm reader accepts."""

_MONTHS = {"JAN": 1, "FEB": 2, "MAR": 3, "APR": 4, "MAY": 5, "JUN": 6,
           "JUL": 7, "AUG": 8, "SEP": 9, "OCT": 10, "NOV": 11, "DEC": 12}


def _parse_dss_time(part: str) -> datetime:
    """Parse a DSS D/E-part timestamp like ``07DEC2015:0000`` (locale-independent).

    DSS labels the day's final instant ``2400``; it rolls into the next day.
    """
    day = int(part[0:2])
    month = _MONTHS[part[2:5].upper()]
    year = int(part[5:9])
    hour = int(part[10:12])
    minute = int(part[12:14])
    stamp = datetime(year, month, day) + timedelta(hours=hour, minutes=minute)
    return stamp


def _parse_stac_datetime(text: str) -> datetime:
    """Parse a STAC UTC timestamp to a naive datetime (catalog dates are naive)."""
    return datetime.fromisoformat(text.replace("Z", "+00:00")).replace(tzinfo=None)


# ---------------------------------------------------------------------------
# Geometry: GeoPackage / GeoJSON / WKB -> Polygon
# ---------------------------------------------------------------------------

def _wkb_rings(buffer: memoryview, offset: int,
               part: bool = False) -> tuple[list[list[tuple[np.ndarray, np.ndarray]]], int]:
    """Parse one WKB Polygon or MultiPolygon starting at ``offset``.

    Returns one ring group per polygon part, each holding the part's exterior ring
    first and then its holes in document order, plus the offset one past the
    geometry. A Polygon yields one group and a MultiPolygon one group per part, so
    ``_orient_rings`` winds every part's exterior counter-clockwise. Z and M ordinates
    are read and discarded. ``part`` marks a MultiPolygon member, which must be a Polygon.
    """
    if buffer[offset] not in (0, 1):
        raise ValueError(f"Unsupported WKB byte order {buffer[offset]} at byte {offset}; expected 0 or 1.")
    little = buffer[offset] == 1
    order = "<" if little else ">"
    code = struct.unpack_from(order + "I", buffer, offset + 1)[0]
    base = code % 1000
    flags = code // 1000
    dims = 2 + {0: 0, 1: 1, 2: 1, 3: 2}[flags]
    offset += 5
    if base == 6 and part:
        raise ValueError(f"A MultiPolygon part must be a Polygon; got WKB geometry type {code}.")
    if base == 6:  # MultiPolygon: a count, then one complete Polygon geometry per part
        count = struct.unpack_from(order + "I", buffer, offset)[0]
        offset += 4
        groups: list[list[tuple[np.ndarray, np.ndarray]]] = []
        for _ in range(count):
            parts, offset = _wkb_rings(buffer, offset, part=True)
            groups.extend(parts)
        return groups, offset
    if base != 3:
        raise ValueError(f"Unsupported WKB geometry type {code}; expected Polygon or MultiPolygon.")
    ring_count = struct.unpack_from(order + "I", buffer, offset)[0]
    offset += 4
    rings: list[tuple[np.ndarray, np.ndarray]] = []
    for _ in range(ring_count):
        vertex_count = struct.unpack_from(order + "I", buffer, offset)[0]
        offset += 4
        if offset + vertex_count * dims * 8 > len(buffer):
            raise ValueError(f"The WKB geometry is truncated: a ring of {vertex_count} vertices needs "
                             f"{vertex_count * dims * 8} bytes from byte {offset}.")
        ordinates = np.frombuffer(buffer, dtype=("<f8" if little else ">f8"),
                                  count=vertex_count * dims, offset=offset).reshape((vertex_count, dims))
        offset += vertex_count * dims * 8
        rings.append((ordinates[:, 0].astype(np.float64), ordinates[:, 1].astype(np.float64)))
    return [rings], offset


def _wkb_groups(buffer: memoryview,
                offset: int) -> tuple[list[list[tuple[np.ndarray, np.ndarray]]], int]:
    """``_wkb_rings`` with an unknown dimension flag or a truncated geometry raised as ValueError."""
    try:
        return _wkb_rings(buffer, offset)
    except KeyError as error:
        raise ValueError(f"Unsupported WKB dimension flag {error.args[0]}; expected 0 to 3.") from None
    except (struct.error, IndexError):
        raise ValueError(f"The WKB geometry is truncated: the data end at byte {len(buffer)}.") from None


_ENVELOPE_BYTES = {0: 0, 1: 32, 2: 48, 3: 48, 4: 64}
"""Envelope length in bytes for each GeoPackage envelope indicator (header flag bits 1 to 3)."""


def _orient_rings(polygons: Sequence[Sequence[tuple[np.ndarray, np.ndarray]]]) -> list[tuple[np.ndarray, np.ndarray]]:
    """Prepare rings for a ``Polygon``: drop closing/duplicate vertices, fix winding.

    Polygon rings are implicitly closed (a duplicated closing vertex fails validation)
    and winding-signed: exterior rings counter-clockwise (positive shoelace), holes
    clockwise. The winding is decided by ``Ring.signed_area``, the sequential shoelace of
    the rasterizer's own polygon.
    """
    oriented: list[tuple[np.ndarray, np.ndarray]] = []
    for rings in polygons:
        for index, (x, y) in enumerate(rings):
            keep = np.ones(len(x), dtype=bool)
            keep[1:] = (x[1:] != x[:-1]) | (y[1:] != y[:-1])
            x, y = x[keep], y[keep]
            if len(x) > 1 and x[0] == x[-1] and y[0] == y[-1]:
                x, y = x[:-1], y[:-1]
            wants_positive = index == 0
            if (Ring(x, y).signed_area > 0.0) != wants_positive:
                x, y = x[::-1].copy(), y[::-1].copy()
            oriented.append((x, y))
    return oriented


def _transform_rings(rings: list[tuple[np.ndarray, np.ndarray]], source_crs: str,
                     target_crs: str) -> list[tuple[np.ndarray, np.ndarray]]:
    """Reproject rings with pyproj when the source and target CRS differ."""
    if source_crs == target_crs:
        return rings
    import pyproj  # the catalogs extra

    transformer = pyproj.Transformer.from_crs(source_crs, target_crs, always_xy=True)
    projected = []
    for x, y in rings:
        tx, ty = transformer.transform(x, y)
        projected.append((np.asarray(tx, dtype=np.float64), np.asarray(ty, dtype=np.float64)))
    return projected


def _polygon(rings: Sequence[tuple[np.ndarray, np.ndarray]]) -> Polygon:
    """Build a polygon from prepared ``(x, y)`` rings."""
    return Polygon([Ring(x, y) for x, y in rings])


def read_wkb_polygon(data: bytes | bytearray | memoryview) -> Polygon:
    """Read a WKB Polygon or MultiPolygon into a polygon prepared for rasterization.

    Each part of a MultiPolygon keeps its own exterior ring and holes. The rings are
    prepared as the module describes (closing and consecutive duplicate vertices removed,
    exteriors counter-clockwise, holes clockwise), and the coordinates are returned as the
    geometry holds them, without reprojection.

    Parameters
    ----------
    data : bytes-like
        One ISO well-known-binary geometry, little- or big-endian, with optional Z and M
        ordinates (geometry codes 3 and 6, plus 1000, 2000 or 3000), for example the
        geometry of a GeoPackage blob after its header.

    Returns
    -------
    stochastics.geometry.Polygon
        The polygon, one ring per WKB ring in document order.

    Raises
    ------
    ValueError
        If the geometry is not a Polygon or MultiPolygon (a MultiPolygon's parts must be
        Polygons), uses a byte order other than 0 or 1 or an unknown dimension flag, ends
        early, or is followed by trailing bytes.

    Notes
    -----
    Z and M ordinates are read and discarded. Extended WKB (the PostGIS dialect that
    flags dimensions and an SRID in the high bits of the geometry code) is not read.

    Examples
    --------
    >>> import struct
    >>> square = [(0.0, 0.0), (0.0, 1.0), (1.0, 1.0), (1.0, 0.0), (0.0, 0.0)]  # clockwise, closed
    >>> data = struct.pack("<BIII", 1, 3, 1, len(square)) + b"".join(struct.pack("<dd", *v) for v in square)
    >>> polygon = read_wkb_polygon(data)
    >>> polygon.rings[0].vertex_count, polygon.area
    (4, 1.0)
    """
    view = memoryview(bytes(data))
    groups, end = _wkb_groups(view, 0)
    if end != len(view):
        raise ValueError(f"The WKB geometry ends at byte {end}, but the data hold {len(view)} bytes.")
    return _polygon(_orient_rings(groups))


def _read_only_sqlite_uri(path: PurePath) -> str:
    """Return a read-only SQLite URI for a file path, percent-encoding reserved characters.

    A UNC path such as ``//server/share/basin.gpkg`` gets an empty authority,
    ``file:////server/share/basin.gpkg``; otherwise SQLite reads the server name as the URI
    authority and refuses it.
    """
    from urllib.parse import quote

    posix = quote(path.as_posix(), safe="/:")
    return f"file:{'//' if posix.startswith('//') else ''}{posix}?mode=ro"


def read_geopackage_polygon(path: str | Path, layer: str | None = None,
                            target_crs: str = "EPSG:5070") -> Polygon:
    """Read a GeoPackage polygon layer into one polygon.

    Every feature of the layer contributes its polygon parts to one polygon, and each
    part of a MultiPolygon feature keeps its own exterior ring and holes. The rings are
    prepared for rasterization, with closing vertices removed and winding corrected, and
    are reprojected from the layer's coordinate reference system to ``target_crs``, so
    the result pairs with a grid whose CRS token is ``target_crs``. The file is opened
    read-only.

    Parameters
    ----------
    path : str or pathlib.Path
        Path to an existing GeoPackage file.
    layer : str, optional
        Name of the feature table to read. None, the default, reads the file's only
        feature table.
    target_crs : str, default "EPSG:5070"
        Coordinate reference system of the returned coordinates, in any form ``pyproj``
        accepts. The default, NAD83 / Conus Albers, is the projection of the Standard
        Hydrologic Grid (SHG) used by stormhub DSS grids.

    Returns
    -------
    stochastics.geometry.Polygon
        The polygon, in ``target_crs`` coordinates.

    Raises
    ------
    FileNotFoundError
        If ``path`` is not an existing file.
    ValueError
        If ``layer`` is None and the file does not hold exactly one feature table, if
        no feature table is named ``layer``, if a feature's geometry is not a
        Polygon or MultiPolygon in GeoPackage binary encoding, or if a geometry blob is
        malformed (an envelope indicator other than 0 to 4, or a header, envelope or
        WKB geometry cut short).
    sqlite3.DatabaseError
        If ``path`` is not a GeoPackage file.
    pyproj.exceptions.CRSError
        If reprojection is needed and ``target_crs`` or the layer's coordinate
        reference system is not recognized by ``pyproj``.
    ImportError
        If reprojection is needed and ``pyproj`` is not installed.

    See Also
    --------
    read_geojson_polygon : Read a GeoJSON polygon file.
    read_wkb_polygon : Read one WKB geometry.
    stochastics.geometry.rasterize : Convert the polygon into a cell-weight mask.

    Notes
    -----
    The layer's ``srs_id`` is read as an EPSG code, and reprojection is skipped when
    ``"EPSG:<srs_id>"`` equals ``target_crs``. In each polygon part, the first ring is
    wound counter-clockwise as the exterior and every later ring clockwise as a hole,
    so a MultiPolygon feature contributes one exterior per part. A repeated closing
    vertex and consecutive duplicate vertices are removed, and Z and M values are
    ignored. A feature whose geometry header sets the empty-geometry flag contributes no
    ring.

    Examples
    --------
    Read a watershed boundary and rasterize it on the grid of a storm catalog
    ``catalog``:

    >>> from stochastics.catalog.readers import read_geopackage_polygon
    >>> from stochastics.geometry import rasterize
    >>> watershed = read_geopackage_polygon("WatershedBoundary.gpkg")  # doctest: +SKIP
    >>> watershed_mask = rasterize(watershed, catalog.grid)  # doctest: +SKIP
    """
    import sqlite3  # stdlib, imported here to keep module import light
    from contextlib import closing

    source = Path(path)
    if not source.is_file():
        raise FileNotFoundError(f"No GeoPackage file at {source}.")
    uri = _read_only_sqlite_uri(source)
    with closing(sqlite3.connect(uri, uri=True)) as connection:
        tables = connection.execute(
            "select table_name, column_name, srs_id from gpkg_geometry_columns").fetchall()
        if layer is not None:
            tables = [row for row in tables if row[0] == layer]
        if len(tables) != 1:
            raise ValueError(f"Expected exactly one feature layer in {path} (got {[row[0] for row in tables]}); pass layer=.")
        table, column, srs_id = tables[0]
        polygons: list[list[tuple[np.ndarray, np.ndarray]]] = []
        for (blob,) in connection.execute(f'select "{column}" from "{table}"'):
            view = memoryview(blob)
            if bytes(view[0:2]) != b"GP":
                raise ValueError(f"Not a GeoPackage geometry blob in {path}.")
            if len(view) < 8:
                raise ValueError(f"A GeoPackage geometry header in {path} is truncated: {len(view)} of 8 bytes.")
            flags = view[3]
            indicator = (flags >> 1) & 0b111
            if indicator not in _ENVELOPE_BYTES:
                raise ValueError(f"Unsupported GeoPackage envelope indicator {indicator} in {path}; expected 0 to 4.")
            start = 8 + _ENVELOPE_BYTES[indicator]
            if len(view) < start:
                raise ValueError(f"A GeoPackage geometry header in {path} is truncated: its envelope needs "
                                 f"{start} bytes, the blob holds {len(view)}.")
            if flags & 0b10000:  # the empty-geometry flag: the feature has no rings
                continue
            groups, _ = _wkb_groups(view, start)
            polygons.extend(groups)
    oriented = _orient_rings(polygons)
    projected = _transform_rings(oriented, f"EPSG:{int(srs_id)}", target_crs)
    return _polygon(projected)


def read_geojson_rings(path: str | Path) -> list[tuple[np.ndarray, np.ndarray]]:
    """Read the polygon rings of a GeoJSON file as coordinate arrays prepared for rasterization.

    The file may hold a FeatureCollection, a single Feature, or a bare Polygon or
    MultiPolygon geometry. Every polygon part of every feature contributes its rings, in
    document order. The rings are prepared as the rasterizer expects them: a repeated closing
    position and consecutive duplicate positions are removed, and in each part the first
    ring is wound counter-clockwise as the exterior and the later rings clockwise as holes.
    Coordinates are returned as the file holds them, without reprojection: build a
    ``stochastics.geometry.Polygon`` from them once they are in the coordinate reference
    system of the grid, or map them to grid index coordinates with
    ``stochastics.geometry.index_rings``.

    Parameters
    ----------
    path : str or pathlib.Path
        Path to the GeoJSON file, read as UTF-8.

    Returns
    -------
    list of tuple of numpy.ndarray
        One ``(x, y)`` pair of float64 coordinate arrays per ring. A FeatureCollection
        whose ``features`` array is empty gives an empty list.

    Raises
    ------
    OSError
        If ``path`` cannot be opened.
    ValueError
        If the file is not valid UTF-8 JSON, if its top level is not a JSON object, if a
        FeatureCollection's ``features`` member is not a JSON array or holds an entry that
        is not a JSON object, if a feature's geometry is null or absent, or if a geometry
        is not a Polygon or MultiPolygon, for example a GeometryCollection or a Point.

    See Also
    --------
    read_geojson_polygon : Read a GeoJSON polygon file into a polygon.

    Notes
    -----
    GeoJSON positions are WGS 84 longitude and latitude by specification, and a legacy
    ``crs`` member in the file is ignored. Altitudes are ignored.
    """
    with open(path, encoding="utf-8") as handle:
        document = json.load(handle)
    if not isinstance(document, dict):
        raise ValueError(f"The top level of {path} is not a JSON object; expected Polygon or MultiPolygon.")
    features = [document]
    if document.get("type") == "FeatureCollection":
        features = document.get("features", [document])
        if not isinstance(features, list):
            raise ValueError(f"The FeatureCollection in {path} has a features member that is not a JSON array; "
                             "expected a list of Feature objects.")
    polygons: list[list[tuple[np.ndarray, np.ndarray]]] = []
    for index, feature in enumerate(features):
        if not isinstance(feature, dict):
            raise ValueError(f"Entry {index} of the features in {path} is not a JSON object; "
                             "expected a Feature object.")
        geometry = feature.get("geometry", feature)
        kind = geometry.get("type") if isinstance(geometry, dict) else None
        if geometry is None or kind == "Feature":
            raise ValueError(f"A feature in {path} has no geometry; expected Polygon or MultiPolygon.")
        if kind not in ("Polygon", "MultiPolygon"):
            raise ValueError(f"Unsupported GeoJSON geometry type {kind!r} in {path}; expected Polygon or MultiPolygon.")
        coords = geometry["coordinates"]
        parts = [coords] if kind == "Polygon" else coords
        for part in parts:
            rings = [(np.asarray([v[0] for v in ring], dtype=np.float64),
                      np.asarray([v[1] for v in ring], dtype=np.float64)) for ring in part]
            polygons.append(rings)
    return _orient_rings(polygons)


def read_geojson_polygon(path: str | Path, source_crs: str = "EPSG:4326",
                         target_crs: str = "EPSG:5070") -> Polygon:
    """Read a GeoJSON polygon file into one polygon.

    The file may hold a FeatureCollection, a single Feature, or a bare Polygon or
    MultiPolygon geometry, and every polygon part contributes its rings to one polygon.
    The rings are prepared for rasterization, with closing positions removed and winding
    corrected, and are reprojected from ``source_crs`` to ``target_crs``.

    Parameters
    ----------
    path : str or pathlib.Path
        Path to the GeoJSON file, read as UTF-8.
    source_crs : str, default "EPSG:4326"
        Coordinate reference system of the file's positions. GeoJSON positions are
        WGS 84 longitude and latitude by specification, and a legacy ``crs`` member in
        the file is ignored.
    target_crs : str, default "EPSG:5070"
        Coordinate reference system of the returned coordinates, in any form ``pyproj``
        accepts.

    Returns
    -------
    stochastics.geometry.Polygon
        The polygon, in ``target_crs`` coordinates.

    Raises
    ------
    OSError
        If ``path`` cannot be opened.
    ValueError
        If the file is not valid UTF-8 JSON, if its top level is not a JSON object, if a
        FeatureCollection's ``features`` member is not a JSON array or holds an entry that
        is not a JSON object, if a feature's geometry is null or absent, or if a geometry
        is not a Polygon or MultiPolygon, for example a GeometryCollection or a Point.
    pyproj.exceptions.CRSError
        If ``source_crs`` differs from ``target_crs`` and either is not recognized by
        ``pyproj``.
    ImportError
        If ``source_crs`` differs from ``target_crs`` and ``pyproj`` is not installed.

    See Also
    --------
    read_geojson_rings : Read the prepared rings without building a polygon.
    read_geopackage_polygon : Read a GeoPackage polygon layer.

    Notes
    -----
    The rings are those that ``read_geojson_rings`` returns. In each polygon part, the
    first ring is wound counter-clockwise as the exterior and the remaining rings
    clockwise as holes. A repeated closing position and consecutive duplicate positions
    are removed, and altitudes are ignored. Reprojection uses longitude-first (x, y)
    axis order.
    """
    return _polygon(_transform_rings(read_geojson_rings(path), source_crs, target_crs))


# ---------------------------------------------------------------------------
# Storms: stormhub DSS event tree -> StormCatalog
# ---------------------------------------------------------------------------

def _read_storm_grids(dss_path: Path) -> tuple[np.ndarray, tuple[int, int, int, int], float, datetime, int]:
    """Read the precipitation records of one per-storm DSS file into a ``(steps, rows, cols)`` float64 mm block.

    Only records whose C part is ``PRECIPITATION`` (in any case) are read, so a file that also holds
    stormhub's ``TEMPERATURE`` records (the storm-cloud ``convert-to-dss`` output) reads as
    its precipitation alone. Returns the block (fill still in place), the (llx, lly, nx, ny)
    SHG cell extent, the cell size, the first record's start time, and the record count.
    Records are time-sorted by D-part; every record must share one extent, span one hour
    (D to E), start once (one F part per start) and follow the previous record by exactly
    one hour (a missing TRAILING span shortens the block; an interior gap raises).
    """
    from hecdss import HecDss  # the catalogs extra

    dss = HecDss(str(dss_path))
    try:
        entries = []
        for path in dss.get_catalog():
            text = str(path)
            parts = text.split("/")
            if parts[3].upper() != _PRECIPITATION_PART:  # DSS pathname parts compare without case
                continue
            start = _parse_dss_time(parts[4])
            if parts[5] and _parse_dss_time(parts[5]) - start != _ONE_HOUR:
                raise ValueError(f"Record {text} in {dss_path} does not span 1 hour; the catalog's step is "
                                 "the 1-hour AORC interval.")
            entries.append((start, text))
        if not entries:
            raise ValueError(f"No {_PRECIPITATION_PART} records in {dss_path}.")
        entries.sort()
        for (first, text), (second, other) in zip(entries, entries[1:]):
            if first == second:
                raise ValueError(f"{dss_path} holds more than one record starting {first} ({text}, {other}); "
                                 "each step must be read once.")
        layers = []
        extent = None
        cell_size = None
        for _, text in entries:
            grid = dss.get(text)
            record_extent = (int(grid.lowerLeftCellX), int(grid.lowerLeftCellY),
                             int(grid.numberOfCellsX), int(grid.numberOfCellsY))
            if extent is None:
                extent = record_extent
                cell_size = float(grid.cellSize)
            elif record_extent != extent:
                raise ValueError(f"Records in {dss_path} change extent {extent} -> {record_extent}; unsupported.")
            layers.append(np.asarray(grid.data, dtype=np.float64))
        starts = [entry[0] for entry in entries]
        for index in range(1, len(starts)):
            if starts[index] - starts[index - 1] != _ONE_HOUR:
                raise ValueError(
                    f"Records in {dss_path} are not 1-hour steps at record {index} "
                    f"({starts[index - 1]} -> {starts[index]}); the catalog's step is the 1-hour AORC interval.")
        block = np.stack(layers, axis=0)
        assert extent is not None and cell_size is not None
        return block, extent, cell_size, starts[0], len(starts)
    finally:
        dss.close()


def read_stormhub_catalog(events_dir: str | Path, record_years: float, *,
                          duration_hours: float = 72.0,
                          time_separation_hours: float | None = None,
                          ranks: Iterable[int] | None = None,
                          depth_unit: str = "in",
                          crs_token: str = "EPSG:5070",
                          arrival_rate: float | None = None,
                          arrival_rate_source: str = "record_count",
                          quiet: bool = True,
                          progress: Callable[[int, int, int], None] | None = None,
                          ) -> tuple[StormCatalog, list[dict[str, Any]], np.ndarray]:
    """Read a stormhub event tree into a ``StormCatalog``.

    stormhub writes one directory per identified storm, named by the storm's rank.
    Each numeric directory ``<rank>/`` must hold the STAC item ``<rank>.json`` and
    exactly one ``*.dss`` file with the storm's AORC precipitation grids. The DSS file
    is found by its extension, so an item whose asset list omits it still reads. Only
    records whose C part is ``PRECIPITATION`` are read: a file that also holds
    stormhub's ``TEMPERATURE`` records, as the storm-cloud ``convert-to-dss`` files do,
    reads exactly as its precipitation records alone.
    Storms enter the catalog in date-ascending order, and every storm's exposure years
    equal ``record_years``.

    Parameters
    ----------
    events_dir : str or pathlib.Path
        Directory holding the rank directories, for example the ``72hr-events``
        directory of a stormhub build.
    record_years : float
        Length of the precipitation record the storms were identified in, in years.
    duration_hours : float, default 72.0
        Storm duration used to identify the storms, in hours.
    time_separation_hours : float, optional
        Separation used to keep identified storms distinct, in hours. None, the
        default, uses ``duration_hours``.
    ranks : iterable of int, optional
        Ranks to read. None, the default, reads every numeric rank directory.
    depth_unit : {"in", "mm"}, default "in"
        Unit of the depth blocks: ``"in"`` converts the DSS millimeters to inches and
        ``"mm"`` keeps millimeters.
    crs_token : str, default "EPSG:5070"
        Coordinate reference system of the DSS grids. It becomes the catalog grid's
        CRS token and the ``pyproj`` target for each item's location.
    arrival_rate : float, optional
        Arrival rate in storms per year. None, the default, uses the storm count
        divided by ``record_years``.
    arrival_rate_source : {"record_count", "calibrated", "user_specified"}, default "record_count"
        Provenance of the arrival rate, with the same rules as
        ``stochastics.catalog.catalog.make_catalog``.
    quiet : bool, default True
        If True, call ``HecDss.set_global_debug_level(1)`` before reading, which sets
        the ``hecdss`` message level for the whole process.
    progress : callable, optional
        Function called after each storm is read, as ``progress(done, total, rank)``.

    Returns
    -------
    catalog : stochastics.catalog.catalog.StormCatalog
        The immutable catalog. Its grid is the smallest rectangle of DSS cells that
        covers every storm's extent, with the DSS cell size.
    metadata : list of dict
        One row per storm, in catalog order, with these keys:

        - ``rank``: stormhub rank of the storm.
        - ``storm_date``: start of the storm, a naive ``datetime.datetime`` from the
          item's ``start_datetime`` (UTC for stormhub items).
        - ``steps``: number of DSS precipitation records read, one per time step.
        - ``extent``: DSS extent ``(lower_left_x, lower_left_y, columns, rows)``, in
          cells counted from the projection origin.
        - ``cell_size``: DSS cell size, in CRS units.
        - ``mean``, ``min``, ``max``: the item's ``aorc:statistics`` values.
        - ``statistics_units``: unit of those statistics, or an empty string.
        - ``source_xy``: the item's point geometry in ``crs_token`` coordinates.
        - ``source_row``, ``source_column``: catalog grid cell containing
          ``source_xy``, not clamped to the grid.
        - ``fill_cells``: number of fill values replaced with zero, counted over every
          cell of every record.
        - ``dss_file``: name of the DSS file.
    data_valid : numpy.ndarray
        Boolean array of shape ``(rows, columns)`` on the catalog grid, row 0 at the
        bottom. False marks cells that no storm observed: cells outside every storm's
        extent, and cells that are fill in every record of every storm covering them.
        Cells that are dry in some storms stay True.

    Raises
    ------
    ValueError
        If ``depth_unit`` or ``arrival_rate_source`` is not an allowed value; if a DSS
        file has no precipitation records, changes extent between records, holds a record
        that does not span one hour, holds two records with one start (under different F
        parts), or has records that are not consecutive one-hour steps; if a DSS file's first record does not start at the item's
        ``start_datetime``; if a value other than fill is negative; or if storms have
        different cell sizes.
    FileNotFoundError
        If ``events_dir`` is not a directory or holds no rank directories, if a
        requested rank is missing, or if a rank directory lacks its STAC item or does
        not hold exactly one DSS file.
    ImportError
        If ``hecdss`` or ``pyproj`` is not installed.
    pyproj.exceptions.CRSError
        If ``crs_token`` is not recognized by ``pyproj``.
    ValueError
        If ``arrival_rate`` and ``arrival_rate_source`` are inconsistent, as described
        in ``stochastics.catalog.catalog.make_catalog``.

    See Also
    --------
    stochastics.geometry.CellWeightMask.restrict : Apply ``data_valid`` to a domain mask.

    Notes
    -----
    Every storm is built with a one-hour time step, the AORC record interval. Its
    ``source_basin_average_depth`` is the item's ``aorc:statistics`` mean in that
    statistic's own unit, whatever ``depth_unit`` is, and its source placement is the
    cell containing ``source_xy``. DSS values at or below ``-1e30`` are fill and become
    zero depth.

    Restrict the domain mask to ``data_valid`` (``CellWeightMask.restrict``) before
    computing valid placements, so that no placement puts watershed weight on a cell
    whose zero depth only means that the cell was never observed.

    Examples
    --------
    Read a stormhub build and prepare its geometry, removing cells that were never
    observed from the transposition domain:

    >>> from stochastics.catalog.readers import read_geopackage_polygon, read_stormhub_catalog
    >>> from stochastics.geometry import rasterize, valid_placements
    >>> catalog, metadata, data_valid = read_stormhub_catalog(
    ...     "stormhub-build/72hr-events", record_years=45.9)  # doctest: +SKIP
    >>> len(metadata) == len(catalog.storms)  # doctest: +SKIP
    True
    >>> domain = rasterize(read_geopackage_polygon("TranspositionDomain.gpkg"),
    ...                    catalog.grid)  # doctest: +SKIP
    >>> watershed = rasterize(read_geopackage_polygon("WatershedBoundary.gpkg"),
    ...                       catalog.grid)  # doctest: +SKIP
    >>> region = valid_placements(watershed, domain.restrict(data_valid))  # doctest: +SKIP
    """
    if depth_unit not in ("in", "mm"):
        raise ValueError(f'depth_unit must be "in" or "mm"; got {depth_unit!r}.')
    events = Path(events_dir)
    if not events.is_dir():
        raise FileNotFoundError(f"Not a directory: {events}")
    if quiet:
        from hecdss import HecDss  # the catalogs extra

        HecDss.set_global_debug_level(1)

    rank_dirs = sorted((int(child.name), child) for child in events.iterdir()
                       if child.is_dir() and child.name.isdigit())
    if ranks is not None:
        wanted = set(int(rank) for rank in ranks)
        rank_dirs = [(rank, child) for rank, child in rank_dirs if rank in wanted]
        missing = wanted - {rank for rank, _ in rank_dirs}
        if missing:
            raise FileNotFoundError(f"Ranks not found under {events}: {sorted(missing)}")
    if not rank_dirs:
        raise FileNotFoundError(f"No rank directories under {events}.")

    import pyproj  # the catalogs extra

    to_grid_crs = pyproj.Transformer.from_crs("EPSG:4326", crs_token, always_xy=True)

    raw: list[dict[str, Any]] = []
    for index, (rank, child) in enumerate(rank_dirs):
        item_path = child / f"{rank}.json"
        with open(item_path, encoding="utf-8") as handle:
            item = json.load(handle)
        dss_files = sorted(child.glob("*.dss"))
        if len(dss_files) != 1:
            raise FileNotFoundError(f"Expected exactly one DSS file in {child}; found {len(dss_files)}.")
        block_mm, extent, cell_size, first_start, steps = _read_storm_grids(dss_files[0])
        start = _parse_stac_datetime(item["properties"]["start_datetime"])
        if first_start != start:
            raise ValueError(f"Rank {rank}: DSS first record {first_start} disagrees with the STAC start {start}.")
        fill_mask = block_mm <= _FILL_THRESHOLD
        fill_cells = int(np.count_nonzero(fill_mask))
        fill_structural = fill_mask.all(axis=0)
        block_mm[fill_mask] = 0.0
        if float(block_mm.min()) < 0.0:
            raise ValueError(f"Rank {rank}: negative non-fill depth {float(block_mm.min())} in {dss_files[0].name}.")
        block = block_mm / _MM_PER_INCH if depth_unit == "in" else block_mm
        statistics = item["properties"]["aorc:statistics"]
        longitude, latitude = item["geometry"]["coordinates"]
        raw.append({
            "rank": rank,
            "storm_date": start,
            "steps": steps,
            "block": np.asarray(block, dtype=np.float32),
            "extent": extent,
            "cell_size": cell_size,
            "mean": float(statistics["mean"]),
            "min": float(statistics["min"]),
            "max": float(statistics["max"]),
            "statistics_units": str(statistics.get("units", "")),
            "source_xy": to_grid_crs.transform(float(longitude), float(latitude)),
            "fill_cells": fill_cells,
            "fill_structural": fill_structural,
            "dss_file": dss_files[0].name,
        })
        if progress is not None:
            progress(index + 1, len(rank_dirs), rank)

    cell_sizes = {entry["cell_size"] for entry in raw}
    if len(cell_sizes) != 1:
        raise ValueError(f"Mixed cell sizes across storms: {sorted(cell_sizes)}.")
    cell = cell_sizes.pop()
    llx = min(entry["extent"][0] for entry in raw)
    lly = min(entry["extent"][1] for entry in raw)
    urx = max(entry["extent"][0] + entry["extent"][2] for entry in raw)
    ury = max(entry["extent"][1] + entry["extent"][3] for entry in raw)
    grid = make_grid(llx * cell, lly * cell, cell, cell, rows=ury - lly, columns=urx - llx,
                     crs_token=crs_token)

    # A cell is structurally unobserved only when every storm that covers it is fill
    # through its whole block; cells outside every footprint are unobserved too.
    data_invalid = np.ones((ury - lly, urx - llx), dtype=bool)
    for entry in raw:
        extent = entry["extent"]
        row0, col0 = extent[1] - lly, extent[0] - llx
        window = data_invalid[row0:row0 + extent[3], col0:col0 + extent[2]]
        window &= entry.pop("fill_structural")
    data_valid = ~data_invalid

    raw.sort(key=lambda entry: (entry["storm_date"], entry["rank"]))
    storms = []
    metadata: list[dict[str, Any]] = []
    for entry in raw:
        extent = entry["extent"]
        source_row, source_column = grid.cell_containing(float(entry["source_xy"][0]), float(entry["source_xy"][1]))
        storms.append(make_storm(
            entry.pop("block"), footprint_row=extent[1] - lly, footprint_column=extent[0] - llx,
            step_hours=1.0, storm_date=entry["storm_date"], source_row=source_row,
            source_column=source_column, source_basin_average_depth=entry["mean"],
            exposure_years=record_years))
        entry["source_row"] = source_row
        entry["source_column"] = source_column
        metadata.append(entry)

    separation = duration_hours if time_separation_hours is None else time_separation_hours
    catalog = make_catalog(grid, storms, record_years, duration_hours, separation,
                           arrival_rate=arrival_rate, arrival_rate_source=arrival_rate_source)
    return catalog, metadata, data_valid
