"""Gather storm blocks with stormhub-compatible content from cached chunks via a 4-km sampling map.

A stormhub 0.5.0 build stores each selected storm as a HEC-DSS file of hourly grids: the AORC
fields of the storm window decoded to millimetres, clipped to the transposition domain, reprojected
by rioxarray with nearest-neighbour resampling onto 4-km cells of the Standard Hydrologic Grid
(SHG, NAD83 / Conus Albers), and written with row 0 at the south edge. Nearest-neighbour
resampling copies one source cell into each output cell, and which cell it copies depends on the
domain grid and the reprojection, never on the precipitation values. This module therefore runs
the reprojection once per domain, on a raster that holds each cell's own index, and keeps the
result as a sampling map; extracting a storm then gathers the sampled cells from the cached chunks
with NumPy alone.

- ``build_sampling_map`` builds the map of a scan geometry's domain grid. It needs the
  ``geo`` extra; reading a map and extracting storms need only the ``gridded`` extra.
- ``SamplingMap`` holds a map, and ``write_sampling_map`` and ``read_sampling_map`` store it as a
  ``<name>.shg4k`` directory holding ``shg4k.json`` and ``arrays.npz``, conventionally beside the
  ``<name>.geometry`` directory of the scan geometry.
- ``StormExtractor`` and ``extract_storms`` turn window starts into ``ExtractedStorm`` objects, one
  storm at a time, from cached chunks only.

A block holds the values that ``stochastics.catalog.readers.read_stormhub_catalog`` binds from the DSS
file of the same storm, bit for bit, whenever the map reproduces the reprojection that wrote the
build. The module implements Section 9.5, "stormhub-compatible content", of the forcing contracts,
with decode ``store-declared`` (Section 2.1), the window convention of Section 2.2, and the chunk
cache of Section 3.
"""

from __future__ import annotations

import datetime
import hashlib
import io
import json
import math
import operator
import os
import platform
import threading
import zipfile
from collections.abc import Iterable, Iterator, Mapping
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any

import numpy as np
import numpy.lib.format

from stochastics.gridded._files import canonical_json_bytes, is_sha256, write_atomically
from stochastics.gridded.aorc import validate_precipitation_spec, validate_temperature_spec
from stochastics.gridded.aorc import PRECIPITATION_VARIABLE, TEMPERATURE_VARIABLE, ArraySpec, chunk_keys
from stochastics.gridded.cache import ChunkCache
from stochastics.gridded.conventions import FILL_VALUE, SCALE_FACTOR
from stochastics.gridded.scan_geometry import GeometryGrid, ScanGeometry, SourceFile
from stochastics.gridded.stamps import MissingChunkError, read_store_coordinates

try:
    import zstandard
except ImportError as error:  # pragma: no cover - only without the gridded extra
    raise ImportError('stochastics.gridded.mirror.extract needs zstandard; install "hydrostochastics[gridded]".') from error

__all__ = [
    "DEPTH_UNITS",
    "MAX_BAND_COUNT",
    "SAMPLING_MAP_CONTRACT",
    "SAMPLING_MAP_CONTRACT_VERSION",
    "SAMPLING_MAP_SUFFIX",
    "SHG_CELL_SIZE",
    "SHG_WKT",
    "ExtractedStorm",
    "ExtractedTemperature",
    "PresentStore",
    "SamplingMap",
    "StormExtractor",
    "TemperatureExtractor",
    "build_sampling_map",
    "extract_storms",
    "extract_temperatures",
    "footprint_lower_left",
    "grid_lower_left_cell",
    "read_sampling_map",
    "write_sampling_map",
]

# Stable file-format identifier (contracts Section 0.1).
SAMPLING_MAP_CONTRACT = "stochastics.forcing.shg-sampling-map"
"""Contract identifier embedded in every ``shg4k.json``."""

SAMPLING_MAP_CONTRACT_VERSION = "1.0"
"""Version this module writes; its reader accepts major version 1."""

SAMPLING_MAP_SUFFIX = ".shg4k"
"""Suffix of every sampling map directory name, ``<name>.shg4k``."""

SHG_CELL_SIZE = 4000.0
"""Cell size of stormhub-compatible storm grids, in metres."""

SHG_WKT = ('PROJCS["USA_Contiguous_Albers_Equal_Area_Conic_USGS_version",GEOGCS["GCS_North_American_1983",'
           'DATUM["D_North_American_1983",SPHEROID["GRS_1980",6378137.0,298.257222101]],PRIMEM["Greenwich",0.0],'
           'UNIT["Degree",0.0174532925199433]],PROJECTION["Albers"],PARAMETER["False_Easting",0.0],'
           'PARAMETER["False_Northing",0.0],PARAMETER["Central_Meridian",-96.0],PARAMETER["Standard_Parallel_1",29.5],'
           'PARAMETER["Standard_Parallel_2",45.5],PARAMETER["Latitude_Of_Origin",23.0],UNIT["Meter",1.0]]')
"""Coordinate reference system of stormhub DSS grids: stormhub's WKT of NAD83 / Conus Albers (EPSG:5070)."""

MAX_BAND_COUNT = 144
"""Most hourly stamps that stormhub reprojects in one call; it reprojects longer windows in parts."""

DEPTH_UNITS = ("in", "mm")
"""Depth units of a block: inches, the default of ``read_stormhub_catalog``, or millimetres."""

_JSON_NAME = "shg4k.json"
_ARRAYS_NAME = "arrays.npz"
_ARRAY_NAME = "source_index"
_ZIP_DATE_TIME = (1980, 1, 1, 0, 0, 0)
_ZIP_CREATE_SYSTEM = 3
_ZIP_EXTERNAL_ATTR = 0o644 << 16
_CRS = "EPSG:4326"
_MM_PER_INCH = 25.4
_HOUR = np.timedelta64(3600, "s")
_BAND_TIME_ORIGIN = np.datetime64("2000-01-01T01:00:00", "ns")
_GRID_FIELDS = ("lat_index0", "lon_index0", "rows", "columns", "lat_first", "lon_first", "resolution_x",
                "resolution_y", "crs")


def _integer(value: object, name: str, minimum: int | None = None, maximum: int | None = None) -> int:
    """Return an integer that is not a boolean and lies within the given bounds, or raise ValueError naming it."""
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(f"{name} must be an integer; got {value!r}.")
    try:
        number = operator.index(value)
    except TypeError:
        raise ValueError(f"{name} must be an integer; got {value!r}.") from None
    if minimum is not None and number < minimum:
        raise ValueError(f"{name} must be at least {minimum}; got {number}.")
    if maximum is not None and number > maximum:
        raise ValueError(f"{name} must be at most {maximum}; got {number}.")
    return number


def _finite(value: object, name: str) -> float:
    """Return a finite number as a Python float, or raise ValueError naming it."""
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, float, np.integer, np.floating)):
        raise ValueError(f"{name} must be a finite number; got {value!r}.")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"{name} must be a finite number; got {number!r}.")
    return number


def _coordinates_sha256(latitudes: np.ndarray, longitudes: np.ndarray, grid: GeometryGrid) -> str:
    """Return the SHA-256 of a grid's latitudes and then its longitudes, as little-endian binary64 bytes."""
    digest = hashlib.sha256()
    for values, start, count, name in ((latitudes, grid.lat_index0, grid.rows, "latitudes"),
                                       (longitudes, grid.lon_index0, grid.columns, "longitudes")):
        array = np.asarray(values)
        if array.ndim != 1 or array.dtype.kind not in "iuf" or array.size < start + count:
            raise ValueError(f"{name} must be a one-dimensional numeric array of at least {start + count} values to "
                             f"cover the grid; got {array.dtype} with shape {array.shape}.")
        digest.update(np.ascontiguousarray(array[start : start + count], dtype="<f8").tobytes())
    return digest.hexdigest()


def _whole_hour(start: object) -> np.datetime64:
    """Return a window start as ``datetime64[s]``, or raise ValueError unless it is a naive whole hour."""
    if isinstance(start, (bool, int, float, np.integer, np.floating)):
        raise ValueError(f"The window start must be a time, not the number {start!r}.")
    if isinstance(start, datetime.datetime) and start.tzinfo is not None:
        raise ValueError(f"The window start {start!r} must be a naive UTC time.")
    try:
        stamp = np.datetime64(start, "s")
        exact = np.datetime64(start)
    except (TypeError, ValueError):
        raise ValueError(f"The window start {start!r} is not a time.") from None
    if np.isnat(stamp):
        raise ValueError("The window start must not be NaT.")
    if stamp != exact or int(stamp.astype(np.int64)) % 3600:
        raise ValueError(f"The window start {start!r} must be a whole hour.")
    return stamp


@dataclass(frozen=True, eq=False)
class SamplingMap:
    """The 4-km SHG cells of a domain grid and the domain-grid cell that each of them samples.

    A sampling map records the outcome of stormhub's reprojection of a domain grid: the output grid
    of 4000-metre cells, labelled by the SHG indices ``(lower_left_x, lower_left_y)`` of its
    lower-left cell, and for each output cell the domain-grid cell whose value nearest-neighbour
    resampling copies into it. ``source_index[r, c]`` is ``row * grid.columns + column`` of that
    domain-grid cell, with the rows of both grids counted from the south, or -1 when the output cell
    samples no cell inside the domain polygon and so never holds data. Instances normally come from
    ``build_sampling_map`` or ``read_sampling_map``.

    Parameters
    ----------
    domain : SourceFile
        The transposition domain file that the map was built from.
    grid : GeometryGrid
        The domain grid, the grid of the scan geometry that the map was built for.
    geometry_fingerprint : str
        Fingerprint of that scan geometry.
    coordinates_sha256 : str
        Lower-case hexadecimal SHA-256 of the grid's latitudes followed by its longitudes, as
        little-endian binary64 values; extraction refuses a store whose coordinates differ.
    band_count : int
        Number of hourly stamps reprojected together when the map was built, from 1 to
        ``MAX_BAND_COUNT``; it equals the storm duration in hours.
    lower_left_x : int
        SHG column index of the output grid's lower-left cell.
    lower_left_y : int
        SHG row index of the output grid's lower-left cell.
    transform : tuple of float
        The six affine terms ``(a, b, c, d, e, f)`` of the north-up output grid in metres, as the
        reprojection computed them; stored as Python floats.
    source_index : numpy.ndarray
        Integer array of the output grid's shape ``(rows, columns)``, row 0 at the south edge, with
        values from -1 to ``grid.rows * grid.columns - 1`` and at least one value that is not -1;
        stored as a read-only int32 copy.
    environment : collections.abc.Mapping
        Name to version string of each library that computed the map, for example ``"gdal"``;
        stored as a read-only copy with sorted keys.
    contract : str, default SAMPLING_MAP_CONTRACT
        The contract name the map records, which its fingerprint covers.

    Raises
    ------
    ValueError
        If a field has the wrong type or violates the constraints above.
    """

    domain: SourceFile
    grid: GeometryGrid
    geometry_fingerprint: str
    coordinates_sha256: str
    band_count: int
    lower_left_x: int
    lower_left_y: int
    transform: tuple[float, float, float, float, float, float]
    source_index: np.ndarray
    environment: Mapping[str, str]
    contract: str = SAMPLING_MAP_CONTRACT

    def __post_init__(self) -> None:
        """Validate the fields and store the index array and the environment as read-only copies."""
        if self.contract != SAMPLING_MAP_CONTRACT:
            raise ValueError(f"contract must name the {SAMPLING_MAP_CONTRACT} format; got {self.contract!r}.")
        if not isinstance(self.domain, SourceFile):
            raise ValueError(f"domain must be a SourceFile; got {type(self.domain).__name__}.")
        if not isinstance(self.grid, GeometryGrid):
            raise ValueError(f"grid must be a GeometryGrid; got {type(self.grid).__name__}.")
        for name in ("geometry_fingerprint", "coordinates_sha256"):
            if not is_sha256(getattr(self, name)):
                raise ValueError(f"{name} must be 64 lower-case hexadecimal characters; got {getattr(self, name)!r}.")
        object.__setattr__(self, "band_count", _integer(self.band_count, "band_count", 1, MAX_BAND_COUNT))
        object.__setattr__(self, "lower_left_x", _integer(self.lower_left_x, "lower_left_x"))
        object.__setattr__(self, "lower_left_y", _integer(self.lower_left_y, "lower_left_y"))
        if isinstance(self.transform, (str, bytes)) or not isinstance(self.transform, Iterable):
            raise ValueError(f"transform must hold six numbers; got {self.transform!r}.")
        terms = tuple(self.transform)
        if len(terms) != 6:
            raise ValueError(f"transform must hold six numbers; got {len(terms)}.")
        object.__setattr__(self, "transform", tuple(_finite(term, "A transform term") for term in terms))
        index = np.asarray(self.source_index)
        if index.ndim != 2 or index.size == 0 or index.dtype.kind not in "iu":
            raise ValueError(f"source_index must be a non-empty two-dimensional integer array; got {index.dtype} with "
                             f"shape {index.shape}.")
        cells = self.grid.rows * self.grid.columns
        low, high = int(index.min()), int(index.max())
        if low < -1 or high >= cells:
            raise ValueError(f"source_index values must lie from -1 to {cells - 1}, the cells of the domain grid; got "
                             f"{low} to {high}.")
        if high < 0:
            raise ValueError("source_index must sample at least one domain cell.")
        copy = np.array(index, dtype=np.int32, order="C", copy=True)
        copy.flags.writeable = False
        object.__setattr__(self, "source_index", copy)
        environment = self.environment
        if not isinstance(environment, Mapping) or not all(isinstance(key, str) and isinstance(value, str)
                                                           for key, value in environment.items()):
            raise ValueError(f"environment must map library names to version strings; got {environment!r}.")
        object.__setattr__(self, "environment", MappingProxyType(dict(sorted(environment.items()))))

    @property
    def rows(self) -> int:
        """Number of rows of the 4-km output grid."""
        return int(self.source_index.shape[0])

    @property
    def columns(self) -> int:
        """Number of columns of the 4-km output grid."""
        return int(self.source_index.shape[1])

    @property
    def shape(self) -> tuple[int, int]:
        """Output grid shape ``(rows, columns)``."""
        return (self.rows, self.columns)

    @property
    def sampled_cells(self) -> int:
        """Number of output cells that sample a domain cell."""
        return int(np.count_nonzero(self.source_index >= 0))

    @property
    def extent(self) -> tuple[int, int, int, int]:
        """DSS extent ``(lower_left_x, lower_left_y, columns, rows)`` in SHG cells, as ``read_stormhub_catalog`` reports it."""
        return (self.lower_left_x, self.lower_left_y, self.columns, self.rows)

    def arrays_bytes(self) -> bytes:
        """Return the bytes of this map's ``arrays.npz``.

        The archive is an uncompressed ZIP file whose one member, ``source_index.npy``, holds the
        int32 ``source_index`` array in ``.npy`` format version 1.0 without pickled objects. The
        member records the date 1980-01-01T00:00:00, host system 3, and permissions 0644, so equal
        maps give identical bytes on every platform.

        Returns
        -------
        bytes
            The archive.
        """
        buffer = io.BytesIO()
        with zipfile.ZipFile(buffer, "w", zipfile.ZIP_STORED) as archive:
            info = zipfile.ZipInfo(f"{_ARRAY_NAME}.npy", date_time=_ZIP_DATE_TIME)
            info.create_system = _ZIP_CREATE_SYSTEM
            info.external_attr = _ZIP_EXTERNAL_ATTR
            with archive.open(info, "w") as member:
                numpy.lib.format.write_array(member, self.source_index, version=(1, 0), allow_pickle=False)
        return buffer.getvalue()

    @property
    def arrays_sha256(self) -> str:
        """Lower-case hexadecimal SHA-256 of ``arrays_bytes()``."""
        return hashlib.sha256(self.arrays_bytes()).hexdigest()

    def _document(self, arrays_sha256: str) -> dict[str, Any]:
        """Return the ``shg4k.json`` fields for a given archive digest, the fingerprint included."""
        document: dict[str, Any] = {
            "contract": self.contract,
            "version": SAMPLING_MAP_CONTRACT_VERSION,
            "domain": {"name": self.domain.name, "sha256": self.domain.sha256},
            "grid": {name: getattr(self.grid, name) for name in _GRID_FIELDS},
            "geometry_fingerprint": self.geometry_fingerprint,
            "coordinates_sha256": self.coordinates_sha256,
            "band_count": self.band_count,
            "shg_grid": {"lower_left_x": self.lower_left_x, "lower_left_y": self.lower_left_y, "rows": self.rows,
                         "columns": self.columns, "cell_size": SHG_CELL_SIZE, "transform": list(self.transform),
                         "sampled_cells": self.sampled_cells},
            "environment": dict(self.environment),
            "arrays_sha256": arrays_sha256,
        }
        document["fingerprint"] = hashlib.sha256(canonical_json_bytes(document)).hexdigest()
        return document

    def document(self) -> dict[str, Any]:
        """Return the fields of this map's ``shg4k.json``.

        Returns
        -------
        dict
            ``contract`` and ``version``; ``domain`` with ``name`` and ``sha256``; ``grid`` with the
            fields of ``GeometryGrid``; ``geometry_fingerprint``; ``coordinates_sha256``;
            ``band_count``; ``shg_grid`` with ``lower_left_x``, ``lower_left_y``, ``rows``,
            ``columns``, ``cell_size`` (4000.0), ``transform`` (six numbers), and
            ``sampled_cells``; ``environment``; ``arrays_sha256``; and ``fingerprint``, the SHA-256
            of the canonical JSON of every other field.
        """
        return self._document(self.arrays_sha256)

    @property
    def fingerprint(self) -> str:
        """SHA-256 of the canonical JSON of every ``document()`` field except ``fingerprint`` itself."""
        return self._document(self.arrays_sha256)["fingerprint"]


def _stormhub_domain(path: str | os.PathLike[str]) -> Any:
    """Return a transposition domain as the Polygon that stormhub clips with: the Polygon, or the one part of a MultiPolygon."""
    import shapely.errors  # the geo extra
    import shapely.geometry

    from stochastics.gridded.mirror.geometry import read_polygon_feature  # needs the extra

    mapping = read_polygon_feature(path)
    parts = [mapping["coordinates"]] if mapping["type"] == "Polygon" else mapping["coordinates"]
    if len(parts) != 1:
        raise ValueError(f"The MultiPolygon in {os.fspath(path)} has {len(parts)} parts; a stormhub transposition domain "
                         "is a single polygon.")
    rings = parts[0]
    try:
        polygon = shapely.geometry.Polygon(rings[0], rings[1:])
    except (IndexError, KeyError, TypeError, ValueError, shapely.errors.ShapelyError) as error:
        raise ValueError(f"The coordinates in {os.fspath(path)} do not form a polygon: {error}") from error
    if polygon.is_empty:
        raise ValueError(f"The polygon in {os.fspath(path)} is empty.")
    return polygon


def _run_offset(coordinates: np.ndarray, run: np.ndarray, name: str) -> int:
    """Return the index of the first value of a run in the store's coordinates, requiring every value to match."""
    start = int(np.searchsorted(coordinates, run[0], side="left"))
    if not np.array_equal(coordinates[start : start + run.size], run):
        raise ValueError(f"The clipped {name} coordinates are not a contiguous run of the store's {name} coordinates.")
    return start


def build_sampling_map(geometry: ScanGeometry, domain_path: str | os.PathLike[str], latitudes: np.ndarray,
                       longitudes: np.ndarray, *, band_count: int = 72) -> SamplingMap:
    """Build the 4-km SHG sampling map of a scan geometry's domain grid by running stormhub's reprojection once.

    The construction repeats the DSS stage of a stormhub 0.5.0 build on a raster of cell indices:

    1. The transposition domain is read from ``domain_path`` as a Polygon; a MultiPolygon of one
       part becomes that part, as in stormhub's transposition domains.
    2. A raster of cell indices over the coordinates inside the polygon's bounds (the window that
       ``stochastics.gridded.mirror.geometry.label_window`` selects) is clipped with rioxarray's
       ``clip([domain], all_touched=True, drop=True)`` in ``EPSG:4326``. The clipped grid must be
       the scan geometry's grid.
    3. ``band_count`` copies of the clipped raster, holding each domain-grid cell's index and NaN
       outside the polygon, form a float64 ``(time, latitude, longitude)`` array whose no-data
       value is NaN. This is the layout, type, and no-data value that stormhub reprojects for a
       storm window of ``band_count`` stamps, so GDAL divides the warp into the same pieces.
    4. rioxarray's ``reproject(SHG_WKT, resolution=4000)`` with nearest-neighbour resampling warps
       the array, and every band must come out identical.
    5. The lower-left SHG indices are ``floor(min cell-centre coordinate / 4000)`` along each axis of
       the reprojected grid, and the output rows are flipped so that row 0 is the south edge.

    Parameters
    ----------
    geometry : ScanGeometry
        The scan geometry whose domain grid the map covers.
    domain_path : str or os.PathLike
        GeoJSON file of the transposition domain; the SHA-256 of its bytes must equal
        ``geometry.domain.sha256``.
    latitudes : numpy.ndarray
        Every latitude of an archive store, ascending, for example ``StoreCoordinates.latitude``
        from ``stochastics.gridded.stamps.read_store_coordinates``.
    longitudes : numpy.ndarray
        Every longitude of the same store, ascending.
    band_count : int, default 72
        Storm duration in hours, the number of stamps that stormhub reprojects together; from 1 to
        ``MAX_BAND_COUNT``.

    Returns
    -------
    SamplingMap
        The map, with the versions of GDAL, PROJ, and the Python packages that computed it.

    Raises
    ------
    ImportError
        If rasterio, rioxarray, xarray, or shapely is not installed.
    OSError
        If the domain file cannot be read.
    ValueError
        If ``geometry`` is not a ``ScanGeometry`` or ``band_count`` is out of range; the domain
        file's digest differs from the geometry's; the file does not hold a Polygon or a
        MultiPolygon of one part; the coordinates are unusable or do not cover the geometry's grid;
        the polygon touches no cell of its bounds; or the clipped grid differs from the geometry's
        grid.
    RuntimeError
        If rioxarray does not read NaN as the raster's no-data value, the reprojection samples
        different cells in different bands, or it produces a value that is not the index of a
        domain cell inside the polygon.

    Notes
    -----
    stormhub labels its output grid with SHG indices computed from cell centres, while the
    reprojected grid's origin is not a multiple of 4000 metres, so a grid as stored can sit up to
    one cell away from its reprojected position; the map keeps both the labels and the reprojected
    transform.

    Nearest-neighbour warps choose between two source cells near their common edge through
    approximate coordinate transforms, so maps built with different GDAL or PROJ releases can
    differ. ``environment`` records the releases; a map built in the numerical environment of a
    stormhub build reproduces that build, and ``write_sampling_map`` stores a map built anywhere
    for extraction elsewhere, since extraction needs no GDAL.

    The raster reprojected holds ``band_count * rows * columns`` float64 values: about 200 MB for a
    72-hour window over a grid of 748 by 465 cells and about 1.3 GB over a grid of 1084 by 2109
    cells.
    """
    try:
        import rasterio  # the geo extra
        import rioxarray  # registers the ``rio`` accessor of xarray objects
        import shapely
        import xarray
        from rioxarray.exceptions import NoDataInBounds
    except ImportError as error:
        raise ImportError('build_sampling_map needs rasterio, rioxarray, xarray, and shapely; install '
                          '"hydrostochastics[geo]".') from error
    from stochastics.gridded.mirror.geometry import label_window  # needs the extra

    if not isinstance(geometry, ScanGeometry):
        raise ValueError(f"geometry must be a ScanGeometry; got {type(geometry).__name__}.")
    bands = _integer(band_count, "band_count", 1, MAX_BAND_COUNT)
    source = SourceFile.from_path(domain_path)
    if source.sha256 != geometry.domain.sha256:
        raise ValueError(f"The domain file {os.fspath(domain_path)} has SHA-256 {source.sha256}, but the scan geometry "
                         f"was built from a domain file with SHA-256 {geometry.domain.sha256}.")
    domain = _stormhub_domain(domain_path)
    grid = geometry.grid
    coordinates_sha256 = _coordinates_sha256(latitudes, longitudes, grid)
    latitude = np.asarray(latitudes, dtype=np.float64)
    longitude = np.asarray(longitudes, dtype=np.float64)
    window = label_window(latitude, longitude, domain.bounds)
    height, width = window.shape
    labels = xarray.DataArray(np.arange(height * width, dtype=np.float64).reshape(height, width),
                              dims=("latitude", "longitude"),
                              coords={"latitude": latitude[window.lat_start : window.lat_stop].copy(),
                                      "longitude": longitude[window.lon_start : window.lon_stop].copy()})
    try:
        clipped = labels.rio.write_crs(_CRS).rio.clip([domain], all_touched=True, drop=True)
    except NoDataInBounds:
        raise ValueError(f"The domain in {os.fspath(domain_path)} touches no cell of its bounds.") from None
    rows, columns = (int(size) for size in clipped.shape)
    lat_index0 = _run_offset(latitude, clipped["latitude"].to_numpy(), "latitude")
    lon_index0 = _run_offset(longitude, clipped["longitude"].to_numpy(), "longitude")
    if (lat_index0, lon_index0, rows, columns) != (grid.lat_index0, grid.lon_index0, grid.rows, grid.columns):
        raise ValueError(f"The domain clip covers {rows} by {columns} cells at latitude index {lat_index0} and longitude "
                         f"index {lon_index0}, but the scan geometry's grid covers {grid.rows} by {grid.columns} cells "
                         f"at latitude index {grid.lat_index0} and longitude index {grid.lon_index0}.")
    inside = np.isfinite(clipped.to_numpy())
    cell_index = np.where(inside, np.arange(rows * columns, dtype=np.float64).reshape(rows, columns), np.nan)
    stack = np.empty((bands, rows, columns), dtype=np.float64)
    stack[...] = cell_index
    times = _BAND_TIME_ORIGIN + np.arange(bands, dtype=np.int64) * _HOUR
    raster = clipped.copy(data=cell_index).expand_dims(time=times).copy(data=stack)
    raster.encoding = {"_FillValue": FILL_VALUE, "missing_value": FILL_VALUE, "scale_factor": SCALE_FACTOR,
                       "dtype": np.dtype("int16")}
    nodata = raster.rio.nodata
    if nodata is None or not np.isnan(nodata):
        raise RuntimeError(f"rioxarray reads the no-data value of the index raster as {nodata!r}; the reprojection of "
                           "decoded AORC precipitation uses NaN.")
    projected = raster.rio.reproject(SHG_WKT, resolution=SHG_CELL_SIZE)
    del raster, stack
    values = projected.to_numpy()
    reference = values[0]
    if values.shape[0] != bands or not np.array_equal(values, np.broadcast_to(reference, values.shape), equal_nan=True):
        raise RuntimeError("The reprojection sampled different cells in different bands of the index raster.")
    finite = np.isfinite(reference)
    sampled = reference[finite]
    if (np.any(sampled != np.floor(sampled)) or np.any(sampled < 0) or np.any(sampled >= rows * columns)
            or not np.all(inside.reshape(-1)[sampled.astype(np.int64)])):
        raise RuntimeError("The reprojection produced a value that is not the index of a domain cell inside the polygon.")
    x = projected["x"].to_numpy()
    y = projected["y"].to_numpy()
    x_min = x[-1] if x[-1] < x[0] else x[0]
    y_min = y[-1] if y[-1] < y[0] else y[0]
    environment = {"gdal": str(rasterio.__gdal_version__), "numpy": np.__version__, "python": platform.python_version(),
                   "rasterio": str(rasterio.__version__), "rioxarray": str(rioxarray.__version__),
                   "shapely": str(shapely.__version__), "xarray": str(xarray.__version__)}
    proj = getattr(rasterio, "__proj_version__", None)
    if isinstance(proj, str) and proj:
        environment["proj"] = proj
    return SamplingMap(domain=source, grid=grid, geometry_fingerprint=geometry.fingerprint,
                       coordinates_sha256=coordinates_sha256, band_count=bands,
                       lower_left_x=int(math.floor(float(x_min) / SHG_CELL_SIZE)),
                       lower_left_y=int(math.floor(float(y_min) / SHG_CELL_SIZE)),
                       transform=tuple(float(term) for term in tuple(projected.rio.transform())[:6]),
                       source_index=np.flipud(np.where(finite, reference, -1.0)).astype(np.int32),
                       environment=environment)


def _check_name(path: str | os.PathLike[str]) -> Path:
    """Return a sampling map directory path, or raise ValueError unless its name ends with the suffix."""
    directory = Path(path)
    name = directory.name
    if not name.endswith(SAMPLING_MAP_SUFFIX) or len(name) == len(SAMPLING_MAP_SUFFIX):
        raise ValueError(f"A sampling map directory must be named <name>{SAMPLING_MAP_SUFFIX}; got {os.fspath(path)!r}.")
    return directory


def write_sampling_map(path: str | os.PathLike[str], sampling_map: SamplingMap) -> Path:
    """Write a sampling map as a ``<name>.shg4k`` directory.

    The directory and its parents are created as needed. ``arrays.npz`` is written first and
    ``shg4k.json`` last, each atomically through a ``.partial`` file. ``shg4k.json`` holds
    ``document()`` as UTF-8 JSON with sorted keys, two-space indentation, unescaped non-ASCII
    characters, and a final LF; the fingerprint is computed over canonical JSON, not over this text.
    Writing equal maps produces identical files.

    Parameters
    ----------
    path : str or os.PathLike
        The artifact directory; its name must end with ``.shg4k``.
    sampling_map : SamplingMap
        The map to write.

    Returns
    -------
    pathlib.Path
        The artifact directory.

    Raises
    ------
    ValueError
        If the directory name does not end with ``.shg4k`` or ``sampling_map`` is not a
        ``SamplingMap``.
    OSError
        If a directory or file cannot be written.
    """
    directory = _check_name(path)
    if not isinstance(sampling_map, SamplingMap):
        raise ValueError(f"sampling_map must be a SamplingMap; got {type(sampling_map).__name__}.")
    arrays = sampling_map.arrays_bytes()
    document = sampling_map._document(hashlib.sha256(arrays).hexdigest())
    text = json.dumps(document, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False) + "\n"
    directory.mkdir(parents=True, exist_ok=True)
    write_atomically(directory / _ARRAYS_NAME, arrays)
    write_atomically(directory / _JSON_NAME, text.encode("utf-8"))
    return directory


def _reject_constant(name: str) -> float:
    """Refuse the NaN and infinity constants that Python's JSON parser would otherwise accept."""
    raise ValueError(f"shg4k.json holds {name}, which is not a JSON number.")


def _field(document: dict[str, Any], *keys: str) -> Any:
    """Return a nested ``shg4k.json`` field, or raise ValueError naming it."""
    value: Any = document
    for depth, key in enumerate(keys):
        if not isinstance(value, dict) or key not in value:
            raise ValueError(f"The field {'.'.join(keys[: depth + 1])} is missing.")
        value = value[key]
    return value


def _load_source_index(data: bytes) -> np.ndarray:
    """Load the ``source_index`` array from the bytes of ``arrays.npz`` without allowing pickled objects."""
    if not data.startswith(b"PK\x03\x04"):
        raise ValueError("arrays.npz is not a ZIP archive of .npy members.")
    try:
        with np.load(io.BytesIO(data), allow_pickle=False) as archive:
            if _ARRAY_NAME not in archive.files:
                raise ValueError(f"arrays.npz lacks the member {_ARRAY_NAME}.npy.")
            return archive[_ARRAY_NAME]
    except (OSError, EOFError, zipfile.BadZipFile) as error:
        raise ValueError(f"arrays.npz cannot be read: {error}") from error


def _rebuild(document: dict[str, Any], source_index: np.ndarray) -> SamplingMap:
    """Build a map from ``shg4k.json`` fields and its index array, then compare every recorded count."""
    environment = _field(document, "environment")
    if not isinstance(environment, dict):
        raise ValueError("The field environment must be an object.")
    transform = _field(document, "shg_grid", "transform")
    if not isinstance(transform, list):
        raise ValueError("The field shg_grid.transform must be an array of six numbers.")
    sampling_map = SamplingMap(
        domain=SourceFile(_field(document, "domain", "name"), _field(document, "domain", "sha256")),
        grid=GeometryGrid(**{name: _field(document, "grid", name) for name in _GRID_FIELDS}),
        geometry_fingerprint=_field(document, "geometry_fingerprint"),
        coordinates_sha256=_field(document, "coordinates_sha256"),
        band_count=_field(document, "band_count"),
        lower_left_x=_field(document, "shg_grid", "lower_left_x"),
        lower_left_y=_field(document, "shg_grid", "lower_left_y"),
        transform=tuple(transform),
        source_index=source_index,
        environment=environment,
        contract=document["contract"],
    )
    for name, actual in (("rows", sampling_map.rows), ("columns", sampling_map.columns),
                         ("sampled_cells", sampling_map.sampled_cells)):
        value = _field(document, "shg_grid", name)
        if isinstance(value, bool) or not isinstance(value, int) or value != actual:
            raise ValueError(f"shg_grid.{name} records {value!r}, but the arrays give {actual}.")
    cell_size = _field(document, "shg_grid", "cell_size")
    if isinstance(cell_size, bool) or not isinstance(cell_size, (int, float)) or cell_size != SHG_CELL_SIZE:
        raise ValueError(f"shg_grid.cell_size records {cell_size!r}; a sampling map has {SHG_CELL_SIZE!r}-metre cells.")
    return sampling_map


def read_sampling_map(path: str | os.PathLike[str]) -> SamplingMap:
    """Read and verify a sampling map artifact.

    The reader rejects another contract or a major version other than 1 and ignores fields it
    does not know within major version 1. It checks ``arrays_sha256`` against the bytes of
    ``arrays.npz``; loads ``source_index`` without allowing pickled objects; rebuilds the map,
    which runs every construction check; compares the recorded output rows, columns, sampled cells,
    and cell size with the array; and recomputes the fingerprint over every field of
    ``shg4k.json`` except ``fingerprint``, unknown fields included.

    Parameters
    ----------
    path : str or os.PathLike
        The artifact directory, whose name ends with ``.shg4k``.

    Returns
    -------
    SamplingMap
        The map.

    Raises
    ------
    FileNotFoundError
        If ``shg4k.json`` or ``arrays.npz`` does not exist.
    ValueError
        If the directory name does not end with ``.shg4k`` or any check above fails; the message
        names the file and the field or member.
    """
    directory = _check_name(path)
    json_path, arrays_path = directory / _JSON_NAME, directory / _ARRAYS_NAME
    for file in (json_path, arrays_path):
        if not file.is_file():
            raise FileNotFoundError(f"The sampling map {directory} has no {file.name}.")
    try:
        document = json.loads(json_path.read_bytes().decode("utf-8"), parse_constant=_reject_constant)
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ValueError(f"{json_path} is not valid UTF-8 JSON: {error}") from error
    if not isinstance(document, dict):
        raise ValueError(f"{json_path} is not a JSON object.")
    if document.get("contract") != SAMPLING_MAP_CONTRACT:
        raise ValueError(f"{json_path} has contract {document.get('contract')!r}; expected {SAMPLING_MAP_CONTRACT!r}.")
    version = document.get("version")
    if not isinstance(version, str) or version.split(".")[0] != SAMPLING_MAP_CONTRACT_VERSION.split(".")[0]:
        raise ValueError(f"{json_path} has version {version!r}; this reader implements major version 1.")
    data = arrays_path.read_bytes()
    if document.get("arrays_sha256") != hashlib.sha256(data).hexdigest():
        raise ValueError(f"{arrays_path} does not match the arrays_sha256 that {json_path} records.")
    try:
        sampling_map = _rebuild(document, _load_source_index(data))
    except ValueError as error:
        raise ValueError(f"{directory}: {error}") from error
    body = {key: value for key, value in document.items() if key != "fingerprint"}
    expected = hashlib.sha256(canonical_json_bytes(body)).hexdigest()
    if document.get("fingerprint") != expected:
        raise ValueError(f"{json_path} records the fingerprint {document.get('fingerprint')!r}, but its fields give "
                         f"{expected}.")
    return sampling_map


@dataclass(frozen=True, eq=False)
class ExtractedStorm:
    """One storm's hourly depths on the 4-km SHG cells of its sampling map.

    ``depths[t, r, c]`` is the depth of the hour that ends at stamp ``start + (t + 1) h``, in output
    row ``r`` counted from the south edge and output column ``c``. The block's lower-left cell is
    SHG cell ``(lower_left_x, lower_left_y)``, so on a catalog grid whose lower-left cell is SHG
    cell ``(x0, y0)`` the block's footprint row is ``lower_left_y - y0`` and its footprint column
    is ``lower_left_x - x0``, which ``footprint`` returns. The arrays are stored as read-only views
    of the arrays given.

    Parameters
    ----------
    start : numpy.datetime64
        Window start, a whole hour, as ``numpy.datetime64`` or any value it parses; stored as
        ``datetime64[s]``.
    depths : numpy.ndarray
        Float32 depths of shape ``(steps, rows, columns)``, each dimension at least 1.
    lower_left_x : int
        SHG column index of the block's lower-left cell.
    lower_left_y : int
        SHG row index of the block's lower-left cell.
    observed : numpy.ndarray
        Boolean array of shape ``(rows, columns)``, True for each cell that holds data at one step
        or more.
    fill_cells : int
        Number of depths that are zero because their cell held no data, counted over every cell of
        every step; from 0 to the number of depths.
    depth_unit : {"in", "mm"}, default "in"
        Unit of ``depths``.

    missing_observed_values : int, default 0
        Missing step-cell values among cells observed at least once in the retained
        storm. Unsampled and never-observed cells are excluded.
    missing_mask : numpy.ndarray, optional
        Boolean array of the shape of ``depths``, True for each depth that is zero because its
        cell held no data at that step, the cells a stormhub DSS record stores as undefined.
        ``StormExtractor`` always sets it; None, the default, leaves it unknown. When given, it
        must agree with ``fill_cells`` and ``observed``, and every
        depth it marks must be zero.

    Raises
    ------
    ValueError
        If a field has the wrong type or shape or violates the constraints above.
    """

    start: np.datetime64
    depths: np.ndarray
    lower_left_x: int
    lower_left_y: int
    observed: np.ndarray
    fill_cells: int
    depth_unit: str = "in"
    missing_observed_values: int = 0
    missing_mask: np.ndarray | None = None

    def __post_init__(self) -> None:
        """Validate the fields and store the arrays as read-only views."""
        object.__setattr__(self, "start", _whole_hour(self.start))
        depths = np.asarray(self.depths)
        if depths.dtype != np.float32 or depths.ndim != 3 or min(depths.shape) < 1:
            raise ValueError(f"depths must be a float32 array of shape (steps, rows, columns) with no empty dimension; "
                             f"got {depths.dtype} with shape {depths.shape}.")
        observed = np.asarray(self.observed)
        if observed.dtype != np.bool_ or observed.shape != depths.shape[1:]:
            raise ValueError(f"observed must be a boolean array of shape {depths.shape[1:]}; got {observed.dtype} with "
                             f"shape {observed.shape}.")
        object.__setattr__(self, "lower_left_x", _integer(self.lower_left_x, "lower_left_x"))
        object.__setattr__(self, "lower_left_y", _integer(self.lower_left_y, "lower_left_y"))
        object.__setattr__(self, "fill_cells", _integer(self.fill_cells, "fill_cells", 0, depths.size))
        object.__setattr__(self, "missing_observed_values",
                           _integer(self.missing_observed_values, "missing_observed_values", 0, depths.size))
        if self.depth_unit not in DEPTH_UNITS:
            raise ValueError(f"depth_unit must be one of {DEPTH_UNITS}; got {self.depth_unit!r}.")
        arrays = [("depths", depths), ("observed", observed)]
        if self.missing_mask is not None:
            mask = np.asarray(self.missing_mask)
            if mask.dtype != np.bool_ or mask.shape != depths.shape:
                raise ValueError(f"missing_mask must be a boolean array of shape {depths.shape}; got {mask.dtype} with "
                                 f"shape {mask.shape}.")
            if int(np.count_nonzero(mask)) != self.fill_cells:
                raise ValueError(f"missing_mask marks {int(np.count_nonzero(mask))} depths but fill_cells is "
                                 f"{self.fill_cells}.")
            if not np.array_equal(observed, ~mask.all(axis=0)):
                raise ValueError("missing_mask must leave unmarked at one step or more exactly the observed cells.")
            if np.any(depths[mask] != 0.0):
                raise ValueError("missing_mask marks a depth that is not zero.")
            arrays.append(("missing_mask", mask))
        for name, array in arrays:
            view = array.view()
            view.flags.writeable = False
            object.__setattr__(self, name, view)

    @property
    def steps(self) -> int:
        """Number of hourly steps of the block."""
        return int(self.depths.shape[0])

    @property
    def rows(self) -> int:
        """Number of rows of the block."""
        return int(self.depths.shape[1])

    @property
    def columns(self) -> int:
        """Number of columns of the block."""
        return int(self.depths.shape[2])

    @property
    def extent(self) -> tuple[int, int, int, int]:
        """DSS extent ``(lower_left_x, lower_left_y, columns, rows)`` in SHG cells, as ``read_stormhub_catalog`` reports it."""
        return (self.lower_left_x, self.lower_left_y, self.columns, self.rows)

    def footprint(self, grid_lower_left_x: int, grid_lower_left_y: int) -> tuple[int, int]:
        """Return the footprint row and column of the block on a catalog grid of SHG cells.

        Parameters
        ----------
        grid_lower_left_x : int
            SHG column index of the catalog grid's lower-left cell; a grid with origin ``origin_x``
            metres and 4000-metre cells has ``origin_x / 4000``.
        grid_lower_left_y : int
            SHG row index of the catalog grid's lower-left cell.

        Returns
        -------
        tuple of int
            ``(lower_left_y - grid_lower_left_y, lower_left_x - grid_lower_left_x)``, the
            ``footprint_row`` and ``footprint_column`` of ``stochastics.catalog.CatalogStorm``.

        Raises
        ------
        ValueError
            If an index is not an integer.
        """
        return (self.lower_left_y - _integer(grid_lower_left_y, "grid_lower_left_y"),
                self.lower_left_x - _integer(grid_lower_left_x, "grid_lower_left_x"))


def grid_lower_left_cell(grid: Any) -> tuple[int, int]:
    """Return the SHG column and row of a catalog grid's lower-left cell, the arguments of ``footprint``.

    The indices are the grid origin over ``SHG_CELL_SIZE``, rounded to the nearest whole cell, so a catalog grid
    whose origin carries floating-point noise still places a block's footprint.

    Parameters
    ----------
    grid : stochastics.geometry.Grid
        The catalog grid (``origin_x`` and ``origin_y`` in metres of the SHG projection).

    Returns
    -------
    tuple of int
        ``(round(origin_x / 4000), round(origin_y / 4000))``.
    """
    return round(grid.origin_x / SHG_CELL_SIZE), round(grid.origin_y / SHG_CELL_SIZE)


def footprint_lower_left(grid: Any, footprint_row: int, footprint_column: int) -> tuple[int, int]:
    """Return the SHG lower-left cell of a block placed at a footprint of a catalog grid, the inverse of ``footprint``.

    A catalog storm's block of millimetres on the 4-km SHG grid is an ``ExtractedStorm`` whose lower-left cell is
    the grid's lower-left SHG cell plus the storm's footprint. The grid must lie on the SHG lattice exactly: cells
    of ``SHG_CELL_SIZE`` metres from an origin on a whole SHG cell.

    Parameters
    ----------
    grid : stochastics.geometry.Grid
        The catalog grid.
    footprint_row : int
        The storm's ``footprint_row``.
    footprint_column : int
        The storm's ``footprint_column``.

    Returns
    -------
    tuple of int
        ``(lower_left_x, lower_left_y)``: ``origin_x / 4000 + footprint_column`` and
        ``origin_y / 4000 + footprint_row``.

    Raises
    ------
    ValueError
        If the grid is not on the 4-km SHG lattice, or a footprint index is not an integer.
    """
    row = _integer(footprint_row, "footprint_row")
    column = _integer(footprint_column, "footprint_column")
    x0, y0 = grid.origin_x / SHG_CELL_SIZE, grid.origin_y / SHG_CELL_SIZE
    if grid.cell_width != SHG_CELL_SIZE or grid.cell_height != SHG_CELL_SIZE or x0 != int(x0) or y0 != int(y0):
        raise ValueError(f"The grid is not on the 4-km SHG lattice (cells of {SHG_CELL_SIZE:g} m from a whole SHG "
                         f"cell): cells of {grid.cell_width:g} by {grid.cell_height:g} from ({grid.origin_x!r}, "
                         f"{grid.origin_y!r}).")
    return int(x0) + column, int(y0) + row


@dataclass(frozen=True, eq=False)
class ExtractedTemperature:
    """One window's hourly 2-m air temperature on the 4-km SHG cells of its sampling map, in kelvin.

    ``kelvin[t, r, c]`` is the temperature at stamp ``start + (t + 1) h`` in output row ``r``
    counted from the south edge and output column ``c``, the stamp of step ``t`` of the
    precipitation block with the same start; NaN marks a cell without data. The cells, the
    lower-left SHG cell and therefore the footprint are those of the precipitation block, so the
    field transposes with its storm. ``kelvin - 273.15`` cast to binary32 is the ``DEG C`` value of
    stormhub's temperature record. The arrays are stored as read-only views of the arrays given.

    Parameters
    ----------
    start : numpy.datetime64
        Window start, a whole hour, as ``numpy.datetime64`` or any value it parses; stored as
        ``datetime64[s]``.
    kelvin : numpy.ndarray
        Float64 temperatures of shape ``(steps, rows, columns)``, each dimension at least 1,
        positive or NaN.
    lower_left_x : int
        SHG column index of the field's lower-left cell.
    lower_left_y : int
        SHG row index of the field's lower-left cell.
    observed : numpy.ndarray
        Boolean array of shape ``(rows, columns)``, True for each cell that holds data at one step
        or more.
    missing_cells : int
        Number of NaN values, counted over every cell of every step.

    Raises
    ------
    ValueError
        If a field has the wrong type or shape or violates the constraints above, or
        ``missing_cells`` or ``observed`` disagrees with the NaN values of ``kelvin``.
    """

    start: np.datetime64
    kelvin: np.ndarray
    lower_left_x: int
    lower_left_y: int
    observed: np.ndarray
    missing_cells: int

    def __post_init__(self) -> None:
        """Validate the fields and store the arrays as read-only views."""
        object.__setattr__(self, "start", _whole_hour(self.start))
        kelvin = np.asarray(self.kelvin)
        if kelvin.dtype != np.float64 or kelvin.ndim != 3 or min(kelvin.shape) < 1:
            raise ValueError(f"kelvin must be a float64 array of shape (steps, rows, columns) with no empty dimension; "
                             f"got {kelvin.dtype} with shape {kelvin.shape}.")
        missing = np.isnan(kelvin)
        if np.any(kelvin[~missing] <= 0.0) or np.isinf(kelvin).any():
            raise ValueError("kelvin must hold positive finite temperatures or NaN.")
        observed = np.asarray(self.observed)
        if observed.dtype != np.bool_ or observed.shape != kelvin.shape[1:]:
            raise ValueError(f"observed must be a boolean array of shape {kelvin.shape[1:]}; got {observed.dtype} with "
                             f"shape {observed.shape}.")
        if not np.array_equal(observed, ~missing.all(axis=0)):
            raise ValueError("observed must mark exactly the cells that hold data at one step or more.")
        object.__setattr__(self, "lower_left_x", _integer(self.lower_left_x, "lower_left_x"))
        object.__setattr__(self, "lower_left_y", _integer(self.lower_left_y, "lower_left_y"))
        count = _integer(self.missing_cells, "missing_cells", 0, kelvin.size)
        if count != int(np.count_nonzero(missing)):
            raise ValueError(f"missing_cells is {count}, but kelvin holds {int(np.count_nonzero(missing))} NaN values.")
        object.__setattr__(self, "missing_cells", count)
        for name, array in (("kelvin", kelvin), ("observed", observed)):
            view = array.view()
            view.flags.writeable = False
            object.__setattr__(self, name, view)

    @property
    def steps(self) -> int:
        """Number of hourly steps of the field."""
        return int(self.kelvin.shape[0])

    @property
    def rows(self) -> int:
        """Number of rows of the field."""
        return int(self.kelvin.shape[1])

    @property
    def columns(self) -> int:
        """Number of columns of the field."""
        return int(self.kelvin.shape[2])

    @property
    def extent(self) -> tuple[int, int, int, int]:
        """DSS extent ``(lower_left_x, lower_left_y, columns, rows)`` in SHG cells, as for ``ExtractedStorm``."""
        return (self.lower_left_x, self.lower_left_y, self.columns, self.rows)

    def footprint(self, grid_lower_left_x: int, grid_lower_left_y: int) -> tuple[int, int]:
        """Return the footprint row and column of the field on a catalog grid of SHG cells.

        Parameters
        ----------
        grid_lower_left_x : int
            SHG column index of the catalog grid's lower-left cell.
        grid_lower_left_y : int
            SHG row index of the catalog grid's lower-left cell.

        Returns
        -------
        tuple of int
            ``(lower_left_y - grid_lower_left_y, lower_left_x - grid_lower_left_x)``, the footprint
            of the precipitation block of the same storm.

        Raises
        ------
        ValueError
            If an index is not an integer.
        """
        return (self.lower_left_y - _integer(grid_lower_left_y, "grid_lower_left_y"),
                self.lower_left_x - _integer(grid_lower_left_x, "grid_lower_left_x"))


@dataclass(frozen=True, eq=False)
class PresentStore:
    """One present store an extractor reads: its year, the array it gathers, and the decoded time axis.

    Parameters
    ----------
    year : int
        The store year.
    spec : ArraySpec
        The gathered array.
    times : numpy.ndarray
        The store's stamps, ``datetime64[s]``, one per time index.
    """

    year: int
    spec: ArraySpec
    times: np.ndarray


def _depth_table(depth_unit: str) -> np.ndarray:
    """Return the block depth of every 16-bit count, indexed by the count's bits read as an unsigned integer.

    A count ``k`` gives ``float32(k * SCALE_FACTOR)`` millimetres, the binary32 value a stormhub DSS
    record stores, and ``float32(float64(that value) / 25.4)`` inches, the arithmetic of
    ``read_stormhub_catalog``; the fill count gives 0.0.
    """
    codes = np.arange(65536, dtype=np.int64)
    counts = np.where(codes >= 32768, codes - 65536, codes)
    millimetres = (counts.astype(np.float64) * SCALE_FACTOR).astype(np.float32)
    table = millimetres if depth_unit == "mm" else (millimetres.astype(np.float64) / _MM_PER_INCH).astype(np.float32)
    table[FILL_VALUE & 0xFFFF] = 0.0
    table.flags.writeable = False
    return table


def _kelvin_table() -> np.ndarray:
    """Return the temperature of every 16-bit count, indexed by the count's bits read as an unsigned integer.

    A count ``k`` gives ``k * SCALE_FACTOR`` kelvin in binary64, the value of xarray's CF decoding
    of the AORC ``TMP_2maboveground`` encoding; the fill count gives NaN.
    """
    codes = np.arange(65536, dtype=np.int64)
    counts = np.where(codes >= 32768, codes - 65536, codes)
    table = counts.astype(np.float64) * SCALE_FACTOR
    table[FILL_VALUE & 0xFFFF] = np.nan
    table.flags.writeable = False
    return table


def _decompress_prefix(data: bytes, spec: ArraySpec, out: np.ndarray, nbytes: int,
                       decompressor: zstandard.ZstdDecompressor) -> np.ndarray:
    """Decompress the first ``nbytes`` bytes of one Zarr chunk into a reusable buffer and return them as a view.

    A frame that records a content size other than the chunk's raises ValueError before
    decompressing, a frame that ends before ``nbytes`` raises ValueError, and a frame read to the end
    of the chunk that holds more bytes than the chunk raises ValueError. The view is overwritten by
    the next call.
    """
    if spec.compressor != "zstd":
        raise ValueError(f"Array {spec.name!r} uses compressor {spec.compressor!r}; only zstd chunks are supported.")
    itemsize = np.dtype(spec.dtype).itemsize
    expected = int(np.prod(spec.chunks, dtype=np.int64)) * itemsize
    declared = zstandard.frame_content_size(data)
    if declared not in (-1, expected):
        raise ValueError(f"A chunk of {spec.name!r} declares a decompressed size of {declared} bytes; its chunk shape "
                         f"{spec.chunks} needs {expected}.")
    view = memoryview(out.view(np.uint8))
    filled = 0
    with decompressor.stream_reader(data) as reader:
        while filled < nbytes:
            count = reader.readinto(view[filled:nbytes])
            if count == 0:
                break
            filled += count
        overflow = nbytes == expected and filled == expected and len(reader.read(1)) > 0
    if filled != nbytes or overflow:
        size = f"more than {expected}" if overflow else f"{filled} of the first {nbytes}"
        raise ValueError(f"A chunk of {spec.name!r} decompressed to {size} bytes; its chunk shape {spec.chunks} needs "
                         f"{expected}.")
    return out[: nbytes // itemsize]


class _SampledGridReader:
    """Gather the counts of one AORC array at the domain-grid cells a sampling map samples, from cached chunks.

    The shared engine of ``StormExtractor`` and ``TemperatureExtractor``: store validation, the
    chunk layout of the sampled cells, the stamp lookup, threaded chunk reads, and the inputs
    record. ``_gather`` returns the raw counts of a window; the subclasses decode them.
    """

    _variable = PRECIPITATION_VARIABLE
    _validate_spec = staticmethod(validate_precipitation_spec)

    @staticmethod
    def _checked_duration(sampling_map: object, duration_hours: object) -> int:
        """Return the window duration, or raise ValueError unless the map is a map built for that duration."""
        if not isinstance(sampling_map, SamplingMap):
            raise ValueError(f"sampling_map must be a SamplingMap; got {type(sampling_map).__name__}.")
        duration = _integer(duration_hours, "duration_hours", 1)
        if duration != sampling_map.band_count:
            raise ValueError(f"The sampling map was built for {sampling_map.band_count}-hour windows; a stormhub build "
                             f"reprojects the stamps of a {duration}-hour window together, which needs a map built with "
                             f"band_count={duration}.")
        return duration

    def __init__(self, cache: ChunkCache, sampling_map: SamplingMap, duration_hours: int, workers: int) -> None:
        duration = self._checked_duration(sampling_map, duration_hours)
        self._workers = _integer(workers, "workers", 1)
        snapshot = cache.read_snapshot()
        self._cache = cache
        self._map = sampling_map
        self._duration = duration
        self._local = threading.local()
        self._pool: ThreadPoolExecutor | None = None
        self._entered = False
        self._inputs: set[tuple[int, str, str]] = set()
        self._stores: list[PresentStore] = []
        grid = sampling_map.grid
        window = grid.window
        variable = self._variable
        for year, entry in snapshot.items():
            if entry is None:
                continue
            coordinates = read_store_coordinates(cache, year)
            metadata = coordinates.metadata
            self._record(year, ".zmetadata")
            for name in ("latitude", "longitude", "time"):
                array = metadata.array(name)
                for key in chunk_keys(array, [(0, array.shape[0])]):
                    self._record(year, key)
            spec = metadata.array(variable)
            self._validate_spec(spec)
            dtype = np.dtype(spec.dtype)
            if len(spec.shape) != 3 or dtype.kind != "i" or dtype.itemsize != 2 or spec.compressor != "zstd":
                raise ValueError(f"Array {variable!r} of the {year} store must be a zstd-compressed 16-bit "
                                 "integer (time, latitude, longitude) array.")
            window.validate(spec)
            if _coordinates_sha256(coordinates.latitude, coordinates.longitude, grid) != sampling_map.coordinates_sha256:
                raise ValueError(f"The coordinates of the {year} store over the domain grid differ from those the "
                                 "sampling map was built on.")
            times = coordinates.time
            if times.shape[0] != spec.shape[0]:
                raise ValueError(f"The {year} store has {times.shape[0]} time values for {spec.shape[0]} stamps.")
            if times.size and (int(times[0].astype(np.int64)) % 3600 or np.any(np.diff(times) != _HOUR)):
                raise ValueError(f"The {year} store's time axis is not consecutive whole hours.")
            self._stores.append(PresentStore(year=year, spec=spec, times=times))
        if not self._stores:
            raise ValueError(f"The store availability snapshot of the cache at {cache.root} lists no present store; "
                             "run StoreFetcher.probe_stores first.")
        flat = sampling_map.source_index.reshape(-1).astype(np.int64)
        sampled = flat >= 0
        cells, inverse = np.unique(flat[sampled], return_inverse=True)
        self._sampled_lat = grid.lat_index0 + cells // grid.columns
        self._sampled_lon = grid.lon_index0 + cells % grid.columns
        position = np.full(flat.size, cells.size, dtype=np.intp)
        position[sampled] = inverse.reshape(-1)
        self._cell_position = position
        self._multiplicity = np.bincount(inverse.reshape(-1), minlength=cells.size).astype(np.int64)
        self._unsampled = int(np.count_nonzero(~sampled))
        self._layouts: dict[tuple[int, int], list[tuple[int, int, np.ndarray, np.ndarray]]] = {}

    def __enter__(self) -> _SampledGridReader:
        """Reuse one worker pool and its chunk buffers until context exit.

        Returns
        -------
        StormExtractor or TemperatureExtractor
            This extractor, with bounded worker resources.

        Raises
        ------
        RuntimeError
            If the same extractor context is entered twice.
        """
        if self._entered:
            raise RuntimeError("The extractor context is already active.")
        self._pool = ThreadPoolExecutor(max_workers=self._workers) if self._workers > 1 else None
        self._entered = True
        return self

    def __exit__(self, *exception: object) -> None:
        """Wait for active reads and release worker buffers, including after errors."""
        try:
            if self._pool is not None:
                self._pool.shutdown(wait=True, cancel_futures=True)
        finally:
            self._pool = None
            self._entered = False

    @property
    def sampling_map(self) -> SamplingMap:
        """The sampling map that the extractor gathers through."""
        return self._map

    @property
    def duration_hours(self) -> int:
        """Storm duration in hours."""
        return self._duration

    @property
    def workers(self) -> int:
        """Threads that read and decompress the chunks of one storm."""
        return self._workers

    @property
    def stores(self) -> tuple[PresentStore, ...]:
        """The present stores, in year order; a stamp that two stores hold is read from the lower year."""
        return tuple(self._stores)

    @property
    def sampled_cells(self) -> int:
        """The distinct domain cells the map samples; gathered counts hold one column more, the fill column."""
        return int(self._sampled_lat.size)

    def sampled_tiles(self, spec: ArraySpec) -> list[tuple[int, int, np.ndarray, np.ndarray]]:
        """Return the layout of the sampled cells in a store's spatial chunks, the one every read gathers through.

        A reader that decompresses a chunk itself gathers it as the extractor does: column ``positions`` of the counts
        ``(hours, sampled_cells + 1)`` takes the chunk's values at ``offsets`` in each of its time steps, flattened.

        Parameters
        ----------
        spec : ArraySpec
            The gathered array of a present store.

        Returns
        -------
        list of tuple
            Per spatial chunk holding sampled cells: its chunk row, its chunk column, the cells' columns in the gathered
            counts, and their offsets in one time step of the chunk (copies).
        """
        return [(row, column, positions.copy(), offsets.copy()) for row, column, positions, offsets in self._layout(spec)]

    def to_grid(self, counts: np.ndarray) -> np.ndarray:
        """Return gathered counts on the output grid, as ``grid_counts`` returns them.

        Parameters
        ----------
        counts : numpy.ndarray
            Counts ``(hours, sampled_cells + 1)``, the fill value in the last column and where a chunk is absent.

        Returns
        -------
        numpy.ndarray
            The counts ``(hours, rows, columns)``, the fill value where a cell samples no domain cell.
        """
        return counts[:, self._cell_position].reshape(counts.shape[0], *self._map.shape)

    def _record(self, year: int, key: str) -> None:
        """Remember a cached object that construction read, for the inputs fingerprint."""
        self._inputs.add((year, key, self._cache.object_record(year, key).sha256))

    def _read(self, year: int, key: str) -> tuple[bytes | None, tuple[int, str, str]]:
        """Read one chunk from the cache and return its bytes, or None when absent, with its input entry."""
        try:
            data = self._cache.read_object(year, key)
        except KeyError:
            raise MissingChunkError(f"{year:04d}.zarr/{key} is neither cached nor recorded absent; "
                                    "fetch it first.") from None
        digest = "absent" if data is None else self._cache.object_record(year, key).sha256
        return data, (year, key, digest)

    def _thread_state(self, spec: ArraySpec) -> tuple[np.ndarray, zstandard.ZstdDecompressor]:
        """Return the calling thread's chunk buffer for an array and its decompressor, creating them on first use."""
        state = self._local
        size = int(np.prod(spec.chunks, dtype=np.int64))
        buffer = getattr(state, "buffer", None)
        if buffer is None or buffer.size != size or buffer.dtype != np.dtype(spec.dtype):
            buffer = state.buffer = np.empty(size, dtype=spec.dtype)
        decompressor = getattr(state, "decompressor", None)
        if decompressor is None:
            decompressor = state.decompressor = zstandard.ZstdDecompressor()
        return buffer, decompressor

    def _layout(self, spec: ArraySpec) -> list[tuple[int, int, np.ndarray, np.ndarray]]:
        """Return, per spatial chunk holding sampled cells, its chunk row and column, the cells' positions, and their offsets in a frame."""
        chunk_y, chunk_x = spec.chunks[1], spec.chunks[2]
        layout = self._layouts.get((chunk_y, chunk_x))
        if layout is not None:
            return layout
        chunk_rows = self._sampled_lat // chunk_y
        chunk_columns = self._sampled_lon // chunk_x
        order = np.lexsort((chunk_columns, chunk_rows))
        keys = np.stack((chunk_rows[order], chunk_columns[order]), axis=1)
        breaks = np.flatnonzero(np.any(keys[1:] != keys[:-1], axis=1)) + 1
        layout = []
        for group in np.split(order, breaks):
            chunk_row, chunk_column = int(chunk_rows[group[0]]), int(chunk_columns[group[0]])
            offsets = ((self._sampled_lat[group] - chunk_row * chunk_y) * chunk_x
                       + (self._sampled_lon[group] - chunk_column * chunk_x))
            layout.append((chunk_row, chunk_column, group.astype(np.intp), offsets.astype(np.intp)))
        self._layouts[(chunk_y, chunk_x)] = layout
        return layout

    def _locate(self, stamps: np.ndarray, start: np.datetime64) -> tuple[np.ndarray, np.ndarray]:
        """Return the position of the store supplying each stamp and the stamp's time index in it."""
        store_of = np.full(stamps.size, -1, dtype=np.intp)
        index_of = np.zeros(stamps.size, dtype=np.int64)
        for position, store in enumerate(self._stores):
            open_steps = np.flatnonzero(store_of < 0)
            if open_steps.size == 0:
                break
            if store.times.size == 0:
                continue
            hours = (stamps[open_steps] - store.times[0]) // _HOUR
            inside = (hours >= 0) & (hours < store.times.size)
            candidates, hours = open_steps[inside], hours[inside]
            match = store.times[hours] == stamps[candidates]
            store_of[candidates[match]] = position
            index_of[candidates[match]] = hours[match]
        unseen = np.flatnonzero(store_of < 0)
        if unseen.size:
            raise ValueError(f"No present store holds stamp {stamps[unseen[0]]} of the window starting {start}; a stormhub "
                             f"build of this storm would reproject {self._duration - unseen.size} stamps instead of "
                             f"{self._duration}, which the sampling map does not reproduce.")
        return store_of, index_of

    def _read_time_chunk(self, pool: ThreadPoolExecutor | None, store: PresentStore, time_chunk: int, steps: np.ndarray,
                         stamps_in_chunk: np.ndarray, counts: np.ndarray) -> None:
        """Copy the sampled cells' counts at some stamps of one time chunk of one store into the storm's count array.

        Each spatial chunk writes the columns of its own sampled cells, so the chunks can be read in
        several threads; the input entries are recorded by the calling thread.
        """
        spec = store.spec
        frame = spec.chunks[1] * spec.chunks[2]
        needed = int(stamps_in_chunk.max()) + 1
        nbytes = needed * frame * np.dtype(spec.dtype).itemsize
        step_rows = steps[:, None]
        chunk_stamps = stamps_in_chunk[:, None]

        def gather(item: tuple[int, int, np.ndarray, np.ndarray]) -> tuple[int, str, str]:
            chunk_row, chunk_column, positions, offsets = item
            data, entry = self._read(store.year, spec.chunk_key((time_chunk, chunk_row, chunk_column)))
            if data is not None:
                buffer, decompressor = self._thread_state(spec)
                values = _decompress_prefix(data, spec, buffer, nbytes, decompressor)
                counts[step_rows, positions] = values.reshape(needed, frame)[chunk_stamps, offsets]
            return entry

        layout = self._layout(spec)
        entries = [gather(item) for item in layout] if pool is None else list(pool.map(gather, layout))
        self._inputs.update(entries)

    def _gather(self, start: object, hours: int | None = None) -> tuple[np.datetime64, np.ndarray, np.ndarray]:
        """Return a window's start, its stamps, and the counts ``(duration, sampled + 1)`` of its sampled cells.

        Column ``sampled`` holds the fill count throughout; it is where unsampled output cells
        point. A count is the fill value where the source holds it or its chunk is recorded absent.
        ``hours`` reads that span in place of the window's duration.
        """
        origin = _whole_hour(start)
        duration = self._duration if hours is None else hours
        stamps = origin + np.arange(1, duration + 1, dtype=np.int64) * _HOUR
        store_of, index_of = self._locate(stamps, origin)
        counts = np.full((duration, self._sampled_lat.size + 1), FILL_VALUE, dtype=np.int16)
        owned_pool = not self._entered and self._workers > 1
        pool = ThreadPoolExecutor(max_workers=self._workers) if owned_pool else self._pool
        try:
            for position, store in enumerate(self._stores):
                steps = np.flatnonzero(store_of == position)
                if steps.size == 0:
                    continue
                chunk_length = store.spec.chunks[0]
                time_chunks = index_of[steps] // chunk_length
                for time_chunk in np.unique(time_chunks):
                    selected = steps[time_chunks == time_chunk]
                    self._read_time_chunk(pool, store, int(time_chunk), selected,
                                          index_of[selected] - int(time_chunk) * chunk_length, counts)
        finally:
            if owned_pool:
                pool.shutdown(wait=True, cancel_futures=True)
        return origin, stamps, counts

    def required_chunks(self, starts: Iterable[np.datetime64 | datetime.datetime | str]) -> dict[int, list[str]]:
        """Return only the chunk keys of the extractor's array that the selected storm windows read.

        Parameters
        ----------
        starts : iterable of numpy.datetime64, datetime.datetime, or str
            Whole-hour window starts.

        Returns
        -------
        dict of int to list of str
            Sorted unique sampled-cell chunk keys by store year: ``APCP_surface`` keys for a
            ``StormExtractor``, ``TMP_2maboveground`` keys for a ``TemperatureExtractor``. No
            payload is read.

        Raises
        ------
        ValueError
            If any selected stamp is unavailable or a start is invalid.
        """
        needed: dict[int, set[str]] = {}
        for start in starts:
            origin = _whole_hour(start)
            stamps = origin + np.arange(1, self._duration + 1) * _HOUR
            store_of, index_of = self._locate(stamps, origin)
            for position in np.unique(store_of):
                store = self._stores[int(position)]
                time_chunks = np.unique(index_of[store_of == position] // store.spec.chunks[0])
                keys = needed.setdefault(store.year, set())
                for time_chunk in time_chunks:
                    for row, column, _, _ in self._layout(store.spec):
                        keys.add(store.spec.chunk_key((int(time_chunk), row, column)))
        return {year: sorted(keys) for year, keys in sorted(needed.items())}

    def stamp_range(self) -> tuple[np.datetime64, np.datetime64]:
        """Return the first and last stamp the present stores hold.

        Returns
        -------
        tuple of numpy.datetime64
            The earliest and latest stamp of any present store's time axis, as ``datetime64[s]``.

        Raises
        ------
        ValueError
            If no present store holds a stamp.
        """
        axes = [store.times for store in self._stores if store.times.size]
        if not axes:
            raise ValueError("No present store holds a stamp.")
        first = min(axis[0] for axis in axes).astype("datetime64[s]")
        last = max(axis[-1] for axis in axes).astype("datetime64[s]")
        return first, last

    def input_entries(self) -> frozenset[tuple[int, str, str]]:
        """Return every cache object this extractor has read, for the inputs fingerprint.

        Returns
        -------
        frozenset of tuple of (int, str, str)
            ``(year, key, sha256)`` for each object read, including every present store's
            ``.zmetadata`` object and coordinate and time chunks, and ``(year, key, "absent")`` for
            each absent chunk read as fill; pass them to
            ``stochastics.gridded.cache.inputs_fingerprint``.
        """
        return frozenset(self._inputs)


class StormExtractor(_SampledGridReader):
    """Extract stormhub-compatible storm blocks from the chunk cache through a sampling map.

    The extractor loads the store availability snapshot once. For every store that the snapshot
    records as present it reads the metadata, coordinates, and time axis with
    ``stochastics.gridded.stamps.read_store_coordinates``, which checks the cached consolidated
    metadata against the snapshot, and it checks that the precipitation array is a zstd-compressed
    16-bit integer array covering the map's domain grid, that the store's coordinates over that grid
    have the map's ``coordinates_sha256``, and that its time axis is consecutive whole hours. A stamp
    is supplied by the lowest store year that holds it, as in ``StampReader``.

    ``extract`` reads only the chunks that hold domain-grid cells the map samples, and from each chunk
    it decompresses only the stamps up to the last one the storm needs; with ``workers`` above 1 it
    reads and decompresses the chunks of a storm in that many threads, with identical results.
    Reading a store never touches the network. An extractor is not safe for concurrent use by
    several threads.

    Parameters
    ----------
    cache : ChunkCache
        Cache holding every present store's metadata and coordinate and time chunks, and the
        precipitation chunks of the storms to extract.
    sampling_map : SamplingMap
        Sampling map of the domain grid.
    duration_hours : int, default 72
        Storm duration in hours; it must equal the map's ``band_count``.
    depth_unit : {"in", "mm"}, default "in"
        Unit of the block depths.
    workers : int, default 1
        Threads that read and decompress the chunks of one storm; positive. Each thread keeps one
        decompressed chunk, about 9.4 MB for AORC chunks.

    Raises
    ------
    ValueError
        If ``sampling_map`` is not a ``SamplingMap``; ``duration_hours`` is not a positive integer
        equal to the map's ``band_count``; ``depth_unit`` is not allowed; ``workers`` is not a
        positive integer; the snapshot lists no
        present store; or a present store's cached metadata differs from the snapshot, its
        precipitation array is not a zstd-compressed 16-bit integer array covering the grid, its
        coordinates over the grid differ from the map's, or its time axis is unusable.
    MissingChunkError
        If a present store's ``.zmetadata`` object or a coordinate or time chunk is neither cached
        nor recorded absent.
    KeyError
        If a present store has no ``latitude``, ``longitude``, ``time``, or ``APCP_surface`` array.

    See Also
    --------
    TemperatureExtractor : The 2-m air temperature of the same windows through the same map.
    """

    def __init__(self, cache: ChunkCache, sampling_map: SamplingMap, *, duration_hours: int = 72,
                 depth_unit: str = "in", workers: int = 1) -> None:
        duration = self._checked_duration(sampling_map, duration_hours)
        if depth_unit not in DEPTH_UNITS:
            raise ValueError(f"depth_unit must be one of {DEPTH_UNITS}; got {depth_unit!r}.")
        _integer(workers, "workers", 1)
        self._depth_unit = depth_unit
        self._table = _depth_table(depth_unit)
        super().__init__(cache, sampling_map, duration, workers)

    def __enter__(self) -> StormExtractor:
        """Reuse one worker pool and its chunk buffers until context exit.

        Returns
        -------
        StormExtractor
            This extractor, with bounded worker resources.

        Raises
        ------
        RuntimeError
            If the same extractor context is entered twice.
        """
        super().__enter__()
        return self

    @property
    def depth_unit(self) -> str:
        """Unit of the block depths, ``"in"`` or ``"mm"``."""
        return self._depth_unit

    def extract(self, start: np.datetime64 | datetime.datetime | str) -> ExtractedStorm:
        """Extract the block of the storm window that starts at a given hour.

        The window of start ``S`` covers stamps ``S + 1 h`` through ``S + duration_hours h``
        (Section 2.2 of the forcing contracts), and every one of them must be held by a present
        store. A cell's count at a stamp is missing when it is the fill value, when its chunk is
        recorded absent, or when the output cell samples no domain cell. The block is what the
        stormhub DSS file of the storm holds as ``read_stormhub_catalog`` reads it:

        - Its steps run from the first stamp up to, but not including, the first stamp at which
          every output cell is missing, because stormhub stops writing a storm at the first grid
          without data; with no such stamp the block has ``duration_hours`` steps.
        - A missing count gives depth 0.0. A count ``k`` gives ``float32(k * SCALE_FACTOR)``
          millimetres, the binary32 value of the DSS record, or, in inches,
          ``float32(float64(float32(k * SCALE_FACTOR)) / 25.4)``.
        - Its lower-left SHG cell, rows, and columns are those of the map.

        Parameters
        ----------
        start : numpy.datetime64 or datetime.datetime or str
            Window start ``S``, a naive UTC whole hour, for example ``"2015-12-07T00"``.

        Returns
        -------
        ExtractedStorm
            The block, with ``observed`` marking the cells that hold data at one step or more,
            ``fill_cells`` counting the missing depths over every cell and step, and
            ``missing_mask`` marking each of them.

        Raises
        ------
        ValueError
            If ``start`` is not a naive whole hour; no present store holds a stamp of the window; the
            first stamp is missing in every output cell, so a stormhub build writes no grid for the
            storm; a count other than the fill value is negative, which ``read_stormhub_catalog``
            refuses; or a chunk does not decompress to its chunk shape.
        MissingChunkError
            If a chunk the storm reads is neither cached nor recorded absent.
        zstandard.ZstdError
            If a cached chunk is not a valid zstd frame.
        """
        origin, stamps, counts = self._gather(start)
        duration = self._duration
        sampled = self._sampled_lat.size
        missing = counts[:, :sampled] == FILL_VALUE
        empty = np.flatnonzero(missing.all(axis=1))
        steps_kept = int(empty[0]) if empty.size else duration
        if steps_kept == 0:
            raise ValueError(f"Stamp {stamps[0]}, the first of the window starting {origin}, is missing in every output "
                             "cell; a stormhub build writes no grid for this storm.")
        body = counts[:steps_kept]
        kept_missing = missing[:steps_kept]
        if np.any((body[:, :sampled] < 0) & ~kept_missing):
            raise ValueError(f"The window starting {origin} holds a negative precipitation count other than the fill "
                             "value, which read_stormhub_catalog refuses as a negative depth.")
        rows, columns = self._map.shape
        depths = np.empty((steps_kept, rows * columns), dtype=np.float32)
        codes = body.view(np.uint16)
        for step in range(steps_kept):
            np.take(self._table, codes[step, self._cell_position], out=depths[step], mode="clip")
        observed = np.append(~kept_missing.all(axis=0), False)[self._cell_position].reshape(rows, columns)
        fill_cells = (int(kept_missing.sum(axis=0, dtype=np.int64) @ self._multiplicity)
                      + self._unsampled * steps_kept)
        return ExtractedStorm(start=origin, depths=depths.reshape(steps_kept, rows, columns),
                              lower_left_x=self._map.lower_left_x, lower_left_y=self._map.lower_left_y, observed=observed,
                              fill_cells=fill_cells, depth_unit=self._depth_unit,
                              missing_observed_values=int(kept_missing[:, ~kept_missing.all(axis=0)].sum()),
                              missing_mask=np.append(kept_missing, np.ones((steps_kept, 1), dtype=bool), axis=1)[
                                  :, self._cell_position].reshape(steps_kept, rows, columns))

    def grid_counts(self, start: np.datetime64 | datetime.datetime | str, hours: int) -> tuple[np.ndarray, np.ndarray]:
        """Return the raw counts of any span of hours on the output grid, undecoded and unclipped.

        A storm block ends at the first stamp without data and is fixed to the window's duration.
        A complete record of the domain needs neither, so the span is the caller's and the counts
        are returned as stored, for summing exactly as integers. ``extract`` decodes these counts.

        Parameters
        ----------
        start : numpy.datetime64 or datetime.datetime or str
            Span start ``S``, a naive UTC whole hour; the span covers stamps ``S + 1 h`` through
            ``S + hours``, the window convention of ``extract``.
        hours : int
            Stamps in the span; positive.

        Returns
        -------
        tuple of numpy.ndarray
            The stamps, ``datetime64[s]``, and the int16 counts ``(hours, rows, columns)``, the
            fill value where a cell samples no domain cell, its chunk is recorded absent, or the
            source holds the fill value.

        Raises
        ------
        ValueError
            If ``start`` is not a naive whole hour, ``hours`` is not positive, or no present store
            holds a stamp of the span.
        MissingChunkError
            If a chunk the span reads is neither cached nor recorded absent.
        """
        span = _integer(hours, "hours", 1)
        _, stamps, counts = self._gather(start, span)
        return stamps, counts[:, self._cell_position].reshape(span, *self._map.shape)

    def storms(self, starts: Iterable[np.datetime64 | datetime.datetime | str]) -> Iterator[ExtractedStorm]:
        """Yield the extracted storm of each window start in turn.

        Parameters
        ----------
        starts : iterable of numpy.datetime64, datetime.datetime, or str
            Window starts, each a naive UTC whole hour; read lazily, one start per block.

        Yields
        ------
        ExtractedStorm
            The block of each start, in the order of ``starts``. The generator keeps no reference to
            a block after yielding it, so extracting a catalog holds one storm in memory at a time.

        Raises
        ------
        ValueError
            If a start or its window cannot be extracted, as described in ``extract``.
        MissingChunkError
            If a chunk a storm reads is neither cached nor recorded absent.
        """
        for start in starts:
            yield self.extract(start)


class TemperatureExtractor(_SampledGridReader):
    """Extract the AORC 2-m air temperature of storm windows on the 4-km SHG cells of a sampling map.

    The temperature twin of ``StormExtractor``. stormhub's DSS stage (``noaa_zarr_to_dss``)
    selects ``TMP_2maboveground`` with the same window, clips it with the same domain, and
    reprojects it with the same nearest-neighbour warp onto the same SHG grid as the
    precipitation, so every output cell samples the same domain-grid cell for both variables and
    the precipitation's sampling map applies unchanged: temperature transposes with its storm.

    Construction checks every present store as ``StormExtractor`` does, with the temperature
    array in place of the precipitation array: a zstd-compressed 16-bit integer
    ``(time, latitude, longitude)`` array in the AORC v1.1 encoding that
    ``stochastics.gridded.aorc.validate_temperature_spec`` pins (scale 0.10000000149011612, no
    offset, missing count -32767, units ``K``). Reads, threads and the inputs record behave as
    in ``StormExtractor``.

    Parameters
    ----------
    cache : ChunkCache
        Cache holding every present store's metadata and coordinate and time chunks, and the
        temperature chunks of the windows to extract.
    sampling_map : SamplingMap
        Sampling map of the domain grid, the map the storms' precipitation is extracted with.
    duration_hours : int, default 72
        Window duration in hours; it must equal the map's ``band_count``.
    workers : int, default 1
        Threads that read and decompress the chunks of one window; positive.

    Raises
    ------
    ValueError
        If ``sampling_map`` is not a ``SamplingMap``; ``duration_hours`` is not a positive integer
        equal to the map's ``band_count``; ``workers`` is not a positive integer; the snapshot
        lists no present store; or a present store's cached metadata differs from the snapshot, its
        temperature array is not in the AORC v1.1 encoding or does not cover the grid, its
        coordinates over the grid differ from the map's, or its time axis is unusable.
    MissingChunkError
        If a present store's ``.zmetadata`` object or a coordinate or time chunk is neither cached
        nor recorded absent.
    KeyError
        If a present store has no ``latitude``, ``longitude``, ``time``, or
        ``TMP_2maboveground`` array.

    See Also
    --------
    StormExtractor : The precipitation blocks of the same windows.
    """

    _variable = TEMPERATURE_VARIABLE
    _validate_spec = staticmethod(validate_temperature_spec)

    def __init__(self, cache: ChunkCache, sampling_map: SamplingMap, *, duration_hours: int = 72,
                 workers: int = 1) -> None:
        self._table = _kelvin_table()
        super().__init__(cache, sampling_map, duration_hours, workers)

    def __enter__(self) -> TemperatureExtractor:
        """Reuse one worker pool and its chunk buffers until context exit.

        Returns
        -------
        TemperatureExtractor
            This extractor, with bounded worker resources.

        Raises
        ------
        RuntimeError
            If the same extractor context is entered twice.
        """
        super().__enter__()
        return self

    def extract(self, start: np.datetime64 | datetime.datetime | str) -> ExtractedTemperature:
        """Extract the temperature field of the window that starts at a given hour.

        The window of start ``S`` covers stamps ``S + 1 h`` through ``S + duration_hours h``, the
        stamps of the precipitation block of the same start, and every one of them must be held by
        a present store. A cell's count at a stamp is missing when it is the fill value, when its
        chunk is recorded absent, or when the output cell samples no domain cell.

        - A count ``k`` gives ``k * 0.10000000149011612`` kelvin in binary64, the value xarray's
          CF decoding gives stormhub before it subtracts 273.15; a missing count gives NaN.
        - The field always has ``duration_hours`` steps. Unlike precipitation, no step is dropped:
          a stamp missing in every cell stays a step of NaN, which stormhub cannot write (hecdss
          refuses a grid without data), so the caller decides about such a window.
        - Its lower-left SHG cell, rows, and columns are those of the map.

        Parameters
        ----------
        start : numpy.datetime64 or datetime.datetime or str
            Window start ``S``, a naive UTC whole hour, for example ``"2015-12-07T00"``.

        Returns
        -------
        ExtractedTemperature
            The field, with ``observed`` marking the cells that hold data at one step or more and
            ``missing_cells`` counting the NaN values over every cell and step.

        Raises
        ------
        ValueError
            If ``start`` is not a naive whole hour; no present store holds a stamp of the window; or
            a chunk does not decompress to its chunk shape.
        MissingChunkError
            If a chunk the window reads is neither cached nor recorded absent.
        zstandard.ZstdError
            If a cached chunk is not a valid zstd frame.
        """
        origin, _, counts = self._gather(start)
        duration = self._duration
        rows, columns = self._map.shape
        kelvin = np.empty((duration, rows * columns), dtype=np.float64)
        codes = counts.view(np.uint16)
        for step in range(duration):
            np.take(self._table, codes[step, self._cell_position], out=kelvin[step], mode="clip")
        missing = np.isnan(kelvin)
        observed = (~missing.all(axis=0)).reshape(rows, columns)
        return ExtractedTemperature(start=origin, kelvin=kelvin.reshape(duration, rows, columns),
                                    lower_left_x=self._map.lower_left_x, lower_left_y=self._map.lower_left_y,
                                    observed=observed, missing_cells=int(np.count_nonzero(missing)))

    def _kelvin_runs(self, origin: np.datetime64, first: int, last: int) -> Iterator[tuple[int, np.ndarray]]:
        """Yield ``(hour, kelvin)`` runs of the stamps ``origin + (first + 1) h`` through ``origin + last h``.

        Each run is the stamps one time chunk of one store holds, read with one ``_gather``, so a chunk is read and decompressed
        once however long the span; ``kelvin`` is the run's ``(hours, rows * columns)`` binary64 values, as ``extract`` computes
        them, and ``hour`` the offset of its first stamp from ``origin`` less one. ``extract``'s check of the values is kept:
        a temperature at or below zero kelvin, or infinite, is refused.
        """
        stamps = origin + np.arange(first + 1, last + 1, dtype=np.int64) * _HOUR
        store_of, index_of = self._locate(stamps, origin)
        chunk_of = np.empty(stamps.size, dtype=np.int64)
        for position, store in enumerate(self._stores):
            held = store_of == position
            chunk_of[held] = index_of[held] // store.spec.chunks[0] * len(self._stores) + position
        bounds = np.concatenate(([0], np.flatnonzero(np.diff(chunk_of)) + 1, [stamps.size]))
        cells = self._map.shape[0] * self._map.shape[1]
        for begin, end in zip(bounds[:-1].tolist(), bounds[1:].tolist(), strict=True):
            _, _, counts = self._gather(origin + (first + begin) * _HOUR, hours=end - begin)
            codes = counts.view(np.uint16)
            kelvin = np.empty((end - begin, cells), dtype=np.float64)
            for step in range(end - begin):
                np.take(self._table, codes[step, self._cell_position], out=kelvin[step], mode="clip")
            if np.any(kelvin <= 0.0) or np.isinf(kelvin).any():
                raise ValueError("kelvin must hold positive finite temperatures or NaN.")
            yield first + begin, kelvin

    def fields(self, starts: Iterable[np.datetime64 | datetime.datetime | str]) -> Iterator[ExtractedTemperature]:
        """Yield the temperature field of each window start in turn.

        Parameters
        ----------
        starts : iterable of numpy.datetime64, datetime.datetime, or str
            Window starts, each a naive UTC whole hour; read lazily, one start per field.

        Yields
        ------
        ExtractedTemperature
            The field of each start, in the order of ``starts``; one field is held at a time.

        Raises
        ------
        ValueError
            If a start or its window cannot be extracted, as described in ``extract``.
        MissingChunkError
            If a chunk a window reads is neither cached nor recorded absent.
        """
        for start in starts:
            yield self.extract(start)


def extract_storms(cache: ChunkCache, sampling_map: SamplingMap,
                   starts: Iterable[np.datetime64 | datetime.datetime | str], *, duration_hours: int = 72,
                   depth_unit: str = "in", workers: int = 1) -> Iterator[ExtractedStorm]:
    """Yield the stormhub-compatible block of each storm window start, one storm at a time.

    The generator builds a ``StormExtractor`` when iteration begins and yields
    ``StormExtractor.extract`` of each start in order. Use ``StormExtractor`` directly to also
    obtain the inputs fingerprint of the objects read.

    Parameters
    ----------
    cache : ChunkCache
        Cache holding the stores' metadata, coordinates, and the chunks the storms read.
    sampling_map : SamplingMap
        Sampling map of the domain grid.
    starts : iterable of numpy.datetime64, datetime.datetime, or str
        Window starts, each a naive UTC whole hour, for example the ``storm_date`` column of a
        ranked storm table in catalog order.
    duration_hours : int, default 72
        Storm duration in hours; it must equal the map's ``band_count``.
    depth_unit : {"in", "mm"}, default "in"
        Unit of the block depths.
    workers : int, default 1
        Threads that read and decompress the chunks of one storm; positive.

    Yields
    ------
    ExtractedStorm
        The block of each start, in the order of ``starts``.

    Raises
    ------
    ValueError
        If the extractor cannot be built, as described in ``StormExtractor``, or a start cannot be
        extracted, as described in ``StormExtractor.extract``.
    MissingChunkError
        If an object the extraction reads is neither cached nor recorded absent.

    Examples
    --------
    Extract two storms of a basin whose scan geometry and sampling map sit side by side:

    >>> from stochastics.gridded.cache import ChunkCache
    >>> from stochastics.gridded.mirror.extract import extract_storms, read_sampling_map
    >>> sampling_map = read_sampling_map("basin.shg4k")  # doctest: +SKIP
    >>> for block in extract_storms(ChunkCache(), sampling_map, ["2015-12-07T00", "2006-11-05T00"]):
    ...     print(block.start, block.steps, block.extent)  # doctest: +SKIP
    2015-12-07T00:00:00 72 (-562, 616, 120, 187)
    2006-11-05T00:00:00 72 (-562, 616, 120, 187)
    """
    extractor = StormExtractor(cache, sampling_map, duration_hours=duration_hours, depth_unit=depth_unit,
                               workers=workers)
    yield from extractor.storms(starts)


def extract_temperatures(cache: ChunkCache, sampling_map: SamplingMap,
                         starts: Iterable[np.datetime64 | datetime.datetime | str], *, duration_hours: int = 72,
                         workers: int = 1) -> Iterator[ExtractedTemperature]:
    """Yield the 2-m air temperature field of each storm window start, one window at a time.

    The generator builds a ``TemperatureExtractor`` when iteration begins and yields
    ``TemperatureExtractor.extract`` of each start in order. Pass the map and the starts of the
    precipitation blocks so that each field shares its storm's window and cells.

    Parameters
    ----------
    cache : ChunkCache
        Cache holding the stores' metadata, coordinates, and the temperature chunks the windows read.
    sampling_map : SamplingMap
        Sampling map of the domain grid.
    starts : iterable of numpy.datetime64, datetime.datetime, or str
        Window starts, each a naive UTC whole hour.
    duration_hours : int, default 72
        Window duration in hours; it must equal the map's ``band_count``.
    workers : int, default 1
        Threads that read and decompress the chunks of one window; positive.

    Yields
    ------
    ExtractedTemperature
        The field of each start, in the order of ``starts``.

    Raises
    ------
    ValueError
        If the extractor cannot be built, as described in ``TemperatureExtractor``, or a start
        cannot be extracted, as described in ``TemperatureExtractor.extract``.
    MissingChunkError
        If an object the extraction reads is neither cached nor recorded absent.

    Examples
    --------
    Extract a storm's precipitation and its temperature through one map:

    >>> from stochastics.gridded.cache import ChunkCache
    >>> from stochastics.gridded.mirror.extract import extract_storms, extract_temperatures, read_sampling_map
    >>> sampling_map = read_sampling_map("basin.shg4k")  # doctest: +SKIP
    >>> block = next(extract_storms(ChunkCache(), sampling_map, ["2015-12-07T00"]))  # doctest: +SKIP
    >>> field = next(extract_temperatures(ChunkCache(), sampling_map, ["2015-12-07T00"]))  # doctest: +SKIP
    >>> field.extent == block.extent  # doctest: +SKIP
    True
    """
    extractor = TemperatureExtractor(cache, sampling_map, duration_hours=duration_hours, workers=workers)
    yield from extractor.fields(starts)
