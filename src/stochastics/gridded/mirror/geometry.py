"""Build stormhub-binary scan geometry from a cached probe of the AORC archive.

The ``stormhub-binary`` kernel of a scan geometry, with the domain grid and the valid cells it
is scored on, comes from the construction of stormhub 0.5.0. The valid cells are found from a
probe of the 1980 store, stamps 1980-05-01T00 through 1980-05-04T00, read from the chunk
cache; rioxarray clips the probe to the transposition domain, and rasterio's all-touched mask
of the watershed polygon on the clipped grid gives the kernel. The module therefore needs the
``geo`` extra, while the probe itself is read from the cache, never from the
network.

``read_polygon_feature`` reads a domain or watershed GeoJSON file, ``label_window`` finds the
index window that label slicing of the coordinates selects, ``probe_plan`` lists the probe's
stamps and the chunk objects to fetch, and ``build_stormhub_binary`` builds the domain grid,
the valid cells, the kernel with its valid placements, and the watershed centroid.
``build_scan_geometry`` adds the area-fraction kernel and returns a complete scan geometry.

The module implements Section 4.2, "Construction", of the forcing contracts, with the grid
conventions of Section 2.5, the ``stormhub-binary`` kernel of Section 2.6, and the placement
lattices of Section 2.7.
"""

from __future__ import annotations

import json
import math
import operator
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from stochastics.gridded.aorc import PRECIPITATION_VARIABLE, _year, chunk_keys
from stochastics.gridded.cache import ChunkCache
from stochastics.gridded.conventions import FILL_VALUE, SCALE_FACTOR
from stochastics.gridded.decode import DomainWindow
from stochastics.gridded.scan_geometry import BinaryKernel, GeometryGrid, GeometryProbe, ScanGeometry, SourceFile
from stochastics.gridded.placement import strided_lattice_mask, valid_placement_mask
from stochastics.gridded.stamps import StampReader, StoreCoordinates, read_store_coordinates

try:
    import rasterio.features
    import rioxarray  # noqa: F401 - registers the ``rio`` accessor of xarray objects
    import shapely.errors
    import shapely.geometry
    import xarray
    from rioxarray.exceptions import NoDataInBounds
except ImportError as error:  # pragma: no cover - only without the geo extra
    raise ImportError('stochastics.gridded.mirror.geometry needs rasterio, rioxarray, xarray, and shapely; '
                      'install "hydrostochastics[geo]".') from error

__all__ = [
    "PROBE_FIRST_STAMP",
    "PROBE_LAST_STAMP",
    "PROBE_YEAR",
    "ProbePlan",
    "StormhubBinaryGeometry",
    "build_scan_geometry",
    "build_stormhub_binary",
    "label_window",
    "probe_plan",
    "read_polygon_feature",
]

PROBE_YEAR = 1980
"""Year of the store that the valid cells are probed from."""

PROBE_FIRST_STAMP = np.datetime64("1980-05-01T00:00:00", "s")
"""First stamp of the probe."""

PROBE_LAST_STAMP = np.datetime64("1980-05-04T00:00:00", "s")
"""Last stamp of the probe, included: a store without gaps holds 73 probe stamps."""

_CRS = "EPSG:4326"
_POLYGON_TYPES = ("Polygon", "MultiPolygon")


def _reject_constant(name: str) -> float:
    """Refuse the NaN and infinity constants that Python's JSON parser would otherwise accept."""
    raise ValueError(f"{name} is not a JSON number.")


def _integer(value: object, name: str) -> int:
    """Return an integer that is not a boolean, or raise ValueError naming it."""
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(f"{name} must be an integer; got {value!r}.")
    try:
        return operator.index(value)
    except TypeError:
        raise ValueError(f"{name} must be an integer; got {value!r}.") from None


def read_polygon_feature(path: str | os.PathLike[str]) -> dict[str, Any]:
    """Read the one Polygon or MultiPolygon feature of a GeoJSON file.

    The file holds a FeatureCollection with exactly one Feature, a single Feature, or a bare
    Polygon or MultiPolygon geometry. Positions are WGS 84 longitude and latitude, as GeoJSON
    specifies, and a legacy ``crs`` member is ignored. Transposition domains and watershed
    boundaries are read this way; a collection of several features is refused because it
    does not say which feature is meant.

    Parameters
    ----------
    path : str or os.PathLike
        Path of the GeoJSON file, read as UTF-8.

    Returns
    -------
    dict
        The geometry object as parsed from the file, ready for ``shapely.geometry.shape``:
        its ``type`` is ``"Polygon"`` or ``"MultiPolygon"`` and its ``coordinates`` member is
        an array.

    Raises
    ------
    OSError
        If the file cannot be read, for example ``FileNotFoundError`` when it does not exist.
    ValueError
        If the file is not valid UTF-8 JSON or holds ``NaN`` or ``Infinity``; its top level is
        not a JSON object; it is a FeatureCollection whose ``features`` member is not an array
        of exactly one Feature object; its feature has no geometry object; or the geometry is
        not a Polygon or MultiPolygon with a ``coordinates`` array.
    """
    source = Path(path)
    data = source.read_bytes()
    try:
        document = json.loads(data.decode("utf-8"), parse_constant=_reject_constant)
    except ValueError as error:
        raise ValueError(f"{source} is not valid UTF-8 JSON: {error}") from error
    if not isinstance(document, dict):
        raise ValueError(f"The top level of {source} is not a JSON object; "
                         "expected one Polygon or MultiPolygon feature.")
    feature = document
    if document.get("type") == "FeatureCollection":
        features = document.get("features")
        if not isinstance(features, list):
            raise ValueError(f"The FeatureCollection in {source} has no features array.")
        if len(features) != 1:
            raise ValueError(f"The FeatureCollection in {source} holds {len(features)} features; expected exactly one.")
        feature = features[0]
        if not isinstance(feature, dict) or feature.get("type") != "Feature":
            raise ValueError(f"The entry of the features array in {source} is not a Feature object.")
    geometry = feature.get("geometry") if feature.get("type") == "Feature" else feature
    if not isinstance(geometry, dict):
        raise ValueError(f"The feature in {source} has no geometry object.")
    kind = geometry.get("type")
    if kind not in _POLYGON_TYPES:
        raise ValueError(f"The geometry in {source} has type {kind!r}; expected Polygon or MultiPolygon.")
    if not isinstance(geometry.get("coordinates"), list):
        raise ValueError(f"The {kind} in {source} has no coordinates array.")
    return geometry


def _ascending(values: np.ndarray, name: str) -> np.ndarray:
    """Return coordinates validated as a non-empty, finite, strictly ascending one-dimensional numeric array."""
    array = np.asarray(values)
    if array.ndim != 1 or array.size == 0 or array.dtype.kind not in "iuf" or not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must be a non-empty one-dimensional array of finite numbers; "
                         f"got {array.dtype} with shape {array.shape}.")
    if np.any(array[1:] <= array[:-1]):
        raise ValueError(f"{name} must be strictly ascending.")
    return array


def _label_range(values: np.ndarray, low: float, high: float, name: str) -> tuple[int, int]:
    """Return the index range of the coordinates inside ``[low, high]``, or raise ValueError when it is empty."""
    start = int(np.searchsorted(values, low, side="left"))
    stop = int(np.searchsorted(values, high, side="right"))
    if stop <= start:
        raise ValueError(f"No {name} lies within [{low!r}, {high!r}]; the {name} coordinates span "
                         f"[{float(values[0])!r}, {float(values[-1])!r}].")
    return start, stop


def label_window(latitudes: np.ndarray, longitudes: np.ndarray,
                 bounds: tuple[float, float, float, float]) -> DomainWindow:
    """Return the index window that label slicing of ascending coordinates selects for a bounding box.

    Rows are ``[searchsorted(latitudes, min_lat, "left"), searchsorted(latitudes, max_lat, "right"))``
    and columns are found in the same way from the longitudes, so the window holds every
    coordinate inside the bounds, both ends included. On ascending coordinates this is the
    selection of xarray label slicing,
    ``sel(latitude=slice(min_lat, max_lat), longitude=slice(min_lon, max_lon))``, which locates
    the ends of a slice with the same two searches.

    Parameters
    ----------
    latitudes : numpy.ndarray
        One-dimensional, finite, strictly ascending latitudes, for example
        ``StoreCoordinates.latitude``.
    longitudes : numpy.ndarray
        One-dimensional, finite, strictly ascending longitudes.
    bounds : tuple of float
        ``(min_lon, min_lat, max_lon, max_lat)``, the order of a shapely geometry's ``bounds``.

    Returns
    -------
    DomainWindow
        The latitude and longitude index window.

    Raises
    ------
    ValueError
        If a coordinate array is empty, not one-dimensional, not numeric, not finite, or not
        strictly ascending; if ``bounds`` is not four finite numbers; or if no latitude or no
        longitude lies inside the bounds.
    """
    lat = _ascending(latitudes, "latitudes")
    lon = _ascending(longitudes, "longitudes")
    try:
        west, south, east, north = (float(value) for value in bounds)
    except (TypeError, ValueError):
        raise ValueError(f"bounds must be four numbers (min_lon, min_lat, max_lon, max_lat); got {bounds!r}.") from None
    if not all(math.isfinite(value) for value in (west, south, east, north)):
        raise ValueError(f"bounds must be finite numbers; got {bounds!r}.")
    lat_start, lat_stop = _label_range(lat, south, north, "latitude")
    lon_start, lon_stop = _label_range(lon, west, east, "longitude")
    return DomainWindow(lat_start, lat_stop, lon_start, lon_stop)


@dataclass(frozen=True, eq=False)
class ProbePlan:
    """The window, stamps, and chunk objects of the geometry probe of a transposition domain.

    ``probe_plan`` returns it before any precipitation chunk is read, so the chunks can be
    reported in a download budget and fetched; ``build_stormhub_binary`` reads exactly these
    chunks.

    Parameters
    ----------
    year : int
        Year of the probed store, ``PROBE_YEAR``.
    window : DomainWindow
        Latitude and longitude index window that label slicing to the domain bounds selects.
    time_start : int
        Time index of the first probe stamp in the store; not negative.
    time_stop : int
        One past the time index of the last probe stamp; greater than ``time_start``.
    stamps : numpy.ndarray
        The ``datetime64[s]`` stamps of time indices ``time_start`` through ``time_stop - 1``;
        stored as a read-only copy.
    keys : tuple of str
        Store-relative keys of the precipitation chunks that hold the window at those stamps,
        in C order.

    Raises
    ------
    ValueError
        If ``year`` does not have four digits; ``window`` is not a ``DomainWindow``; the time
        indices are not integers with ``0 <= time_start < time_stop``; ``stamps`` is not a
        one-dimensional ``datetime64[s]`` array of ``time_stop - time_start`` stamps; or
        ``keys`` is not a tuple or list of non-empty strings.
    """

    year: int
    window: DomainWindow
    time_start: int
    time_stop: int
    stamps: np.ndarray
    keys: tuple[str, ...]

    def __post_init__(self) -> None:
        """Validate the fields, store them as Python integers and a tuple, and keep a read-only copy of the stamps."""
        object.__setattr__(self, "year", _year(_integer(self.year, "year")))
        if not isinstance(self.window, DomainWindow):
            raise ValueError(f"window must be a DomainWindow; got {type(self.window).__name__}.")
        start, stop = _integer(self.time_start, "time_start"), _integer(self.time_stop, "time_stop")
        if not 0 <= start < stop:
            raise ValueError(f"The time indices must satisfy 0 <= time_start < time_stop; got {start} and {stop}.")
        stamps = np.asarray(self.stamps)
        if stamps.dtype != np.dtype("datetime64[s]") or stamps.shape != (stop - start,):
            raise ValueError(f"stamps must be a one-dimensional datetime64[s] array of {stop - start} stamps; "
                             f"got {stamps.dtype} with shape {stamps.shape}.")
        keys = self.keys
        if not isinstance(keys, (tuple, list)) or not all(isinstance(key, str) and key for key in keys):
            raise ValueError(f"keys must be a tuple of chunk keys; got {keys!r}.")
        copy = stamps.copy()
        copy.flags.writeable = False
        object.__setattr__(self, "time_start", start)
        object.__setattr__(self, "time_stop", stop)
        object.__setattr__(self, "stamps", copy)
        object.__setattr__(self, "keys", tuple(keys))


@dataclass(frozen=True, eq=False)
class StormhubBinaryGeometry:
    """The stormhub-binary part of a scan geometry: grid, valid cells, kernel, centroid, and probe.

    ``build_stormhub_binary`` returns it; a complete ``ScanGeometry`` adds the source files and
    the area-fraction kernel. Construction checks that ``valid_cells`` has the grid's shape,
    that the kernel's placement grids have the placement shape of its window on the grid, that
    the home placement is valid, and that every kernel cell at the home placement lies on a
    valid cell.

    Parameters
    ----------
    grid : GeometryGrid
        The domain grid.
    valid_cells : numpy.ndarray
        Boolean array of the grid's shape marking the valid domain cells; stored as a read-only
        copy.
    binary : BinaryKernel
        The ``stormhub-binary`` kernel with its home and its valid placements.
    watershed_centroid : tuple of float
        Centroid ``(longitude, latitude)`` of the watershed polygon in degrees; finite.
    probe : GeometryProbe
        The archive stamps that the valid cells were determined from.

    Raises
    ------
    ValueError
        If a part has the wrong type or the parts disagree as described above.
    """

    grid: GeometryGrid
    valid_cells: np.ndarray
    binary: BinaryKernel
    watershed_centroid: tuple[float, float]
    probe: GeometryProbe

    def __post_init__(self) -> None:
        """Validate the parts and their agreement."""
        for name, kind in (("grid", GeometryGrid), ("binary", BinaryKernel), ("probe", GeometryProbe)):
            if not isinstance(getattr(self, name), kind):
                raise ValueError(f"{name} must be a {kind.__name__}; got {type(getattr(self, name)).__name__}.")
        valid = np.asarray(self.valid_cells)
        if valid.dtype != np.bool_ or valid.shape != self.grid.shape:
            raise ValueError(f"valid_cells must be a boolean array of the grid shape {self.grid.shape}; "
                             f"got {valid.dtype} with shape {valid.shape}.")
        height, width = self.binary.shape
        placements = (self.grid.rows - height + 1, self.grid.columns - width + 1)
        if self.binary.valid_full.shape != placements:
            raise ValueError(f"A {height} by {width} kernel on the {self.grid.rows} by {self.grid.columns} grid has "
                             f"placement shape {placements}; the kernel's placement grids have shape "
                             f"{self.binary.valid_full.shape}.")
        row0, col0 = self.binary.home
        if row0 >= placements[0] or col0 >= placements[1] or not self.binary.valid_full[row0, col0]:
            raise ValueError(f"The kernel's home placement ({row0}, {col0}) is not a valid placement.")
        if not np.all(valid[row0 : row0 + height, col0 : col0 + width][self.binary.mask]):
            raise ValueError("Every kernel cell at the home placement must lie on a valid cell.")
        try:
            longitude, latitude = self.watershed_centroid
            centroid = (float(longitude), float(latitude))
        except (TypeError, ValueError):
            raise ValueError(f"watershed_centroid must be a (longitude, latitude) pair of numbers; "
                             f"got {self.watershed_centroid!r}.") from None
        if not all(math.isfinite(value) for value in centroid):
            raise ValueError(f"The watershed centroid must be finite; got {centroid!r}.")
        copy = valid.copy()
        copy.flags.writeable = False
        object.__setattr__(self, "valid_cells", copy)
        object.__setattr__(self, "watershed_centroid", centroid)


def _polygon(path: str | os.PathLike[str]) -> shapely.geometry.base.BaseGeometry:
    """Return the Polygon or MultiPolygon of a GeoJSON feature file as a non-empty shapely geometry."""
    mapping = read_polygon_feature(path)
    try:
        polygon = shapely.geometry.shape(mapping)
    except (IndexError, TypeError, ValueError, shapely.errors.ShapelyError) as error:
        raise ValueError(f"The {mapping['type']} coordinates in {os.fspath(path)} do not form a polygon: "
                         f"{error}") from error
    if polygon.is_empty:
        raise ValueError(f"The {mapping['type']} in {os.fspath(path)} is empty.")
    return polygon


def _plan(cache: ChunkCache, domain: shapely.geometry.base.BaseGeometry) -> tuple[ProbePlan, StoreCoordinates]:
    """Return the probe plan of a domain polygon together with the probe store's coordinates."""
    coordinates = read_store_coordinates(cache, PROBE_YEAR)
    window = label_window(coordinates.latitude, coordinates.longitude, domain.bounds)
    time = coordinates.time
    time_start = int(np.searchsorted(time, PROBE_FIRST_STAMP, side="left"))
    time_stop = int(np.searchsorted(time, PROBE_LAST_STAMP, side="right"))
    if time_stop <= time_start:
        held = f"its stamps run from {time[0]} through {time[-1]}" if time.size else "it holds no stamps"
        raise ValueError(f"The {PROBE_YEAR} store holds no stamp from {PROBE_FIRST_STAMP} through {PROBE_LAST_STAMP}; "
                         f"{held}.")
    spec = coordinates.metadata.array(PRECIPITATION_VARIABLE)
    keys = chunk_keys(spec, [(time_start, time_stop), (window.lat_start, window.lat_stop),
                             (window.lon_start, window.lon_stop)])
    plan = ProbePlan(year=PROBE_YEAR, window=window, time_start=time_start, time_stop=time_stop,
                     stamps=time[time_start:time_stop], keys=tuple(keys))
    return plan, coordinates


def probe_plan(cache: ChunkCache, domain_path: str | os.PathLike[str]) -> ProbePlan:
    """Plan the geometry probe of a transposition domain: its window, stamps, and chunk objects.

    The domain file is read with ``read_polygon_feature``, and the bounds of its polygon give
    the label window (``label_window``) on the 1980 store's cached coordinates. The probe stamps
    are the store's time values from ``PROBE_FIRST_STAMP`` through ``PROBE_LAST_STAMP``, both
    included, and the plan's keys name every precipitation chunk that holds the window at those
    stamps. Only the store's metadata and coordinates are read, so a cache prepared with
    ``StoreFetcher.probe_stores([PROBE_YEAR])`` and ``StoreFetcher.ensure_metadata(PROBE_YEAR)``
    suffices; fetch the plan's keys before building the geometry. The domain file is checked
    before the cache is read.

    Parameters
    ----------
    cache : ChunkCache
        Cache holding the 1980 store's metadata and coordinates.
    domain_path : str or os.PathLike
        GeoJSON file of the transposition domain.

    Returns
    -------
    ProbePlan
        The store year, the label window, the time index range and its stamps, and the chunk
        keys.

    Raises
    ------
    OSError
        If the domain file cannot be read.
    LookupError
        If the 1980 store is not in the cache's store availability snapshot; probe it first.
    FileNotFoundError
        If the snapshot records the 1980 store as absent.
    MissingChunkError
        If the store's ``.zmetadata`` object or a coordinate chunk is neither cached nor
        recorded absent.
    KeyError
        If the store has no ``latitude``, ``longitude``, ``time``, or ``APCP_surface`` array.
    ValueError
        If the domain file does not hold one Polygon or MultiPolygon feature whose coordinates
        form a non-empty polygon; the store's cached metadata or coordinates are unusable, for
        example when the metadata differs from the snapshot; no latitude or no longitude of the
        store lies inside the domain bounds; or the store holds no probe stamp.
    """
    return _plan(cache, _polygon(domain_path))[0]


def _coordinate_offset(coordinates: np.ndarray, run: np.ndarray, name: str) -> int:
    """Return the index of the first value of a run in the store's coordinates, requiring every value to match."""
    start = int(np.searchsorted(coordinates, run[0], side="left"))
    if not np.array_equal(coordinates[start : start + run.size], run):
        raise ValueError(f"The clipped {name} coordinates are not a contiguous run of the {PROBE_YEAR} store's "
                         f"{name} coordinates.")
    return start


def build_stormhub_binary(cache: ChunkCache, domain_path: str | os.PathLike[str],
                          watershed_path: str | os.PathLike[str]) -> StormhubBinaryGeometry:
    """Build the stormhub-binary part of a scan geometry from a cached probe of the archive.

    The construction follows Section 4.2 of the forcing contracts:

    1. The probe of ``probe_plan`` is read with a ``StampReader`` into a float64 block of
       ``count * SCALE_FACTOR`` millimetres over the label window, with NaN for fill counts
       and for unseen stamps.
    2. The block becomes an ``xarray.DataArray`` with dimensions ``time``, ``latitude``, and
       ``longitude`` in ``EPSG:4326`` and is clipped to the domain polygon with rioxarray's
       ``clip([domain], all_touched=True, drop=True)``.
    3. A cell of the clipped grid is valid when its sum over the probe stamps, skipping NaN
       with a minimum count of 1, is finite.
    4. The kernel is rasterio's all-touched ``geometry_mask`` of the watershed polygon on the
       clipped grid's transform, recalculated from its coordinates, cropped to its bounding
       window; the window's position is the home placement, and every kernel cell must be
       valid.
    5. The ``full`` placements are those whose every kernel cell lies on a valid cell, and the
       ``stride-4`` placements are the ``full`` placements whose row and column are multiples
       of 4.

    The grid's first indices locate the clipped coordinates in the store's coordinates, its
    first coordinates are those of the clipped grid, and its resolutions are the ``a`` and ``e``
    terms of the recalculated transform, both positive because AORC coordinates ascend. The
    centroid is that of the watershed polygon in longitude and latitude. The probe block holds
    ``stamps * rows * columns`` float64 values of the label window, about 200 MB for a domain of
    750 by 470 cells.

    Parameters
    ----------
    cache : ChunkCache
        Cache holding the 1980 store's metadata, coordinates, and every chunk of the plan that
        ``probe_plan`` returns for the domain.
    domain_path : str or os.PathLike
        GeoJSON file of the transposition domain.
    watershed_path : str or os.PathLike
        GeoJSON file of the watershed boundary.

    Returns
    -------
    StormhubBinaryGeometry
        The domain grid, the valid cells, the binary kernel with its valid placements on both
        lattices, the watershed centroid, and the probe.

    Raises
    ------
    OSError
        If a GeoJSON file cannot be read.
    LookupError
        If the 1980 store is not in the cache's store availability snapshot; probe it first.
    FileNotFoundError
        If the snapshot records the 1980 store as absent.
    MissingChunkError
        If the store's ``.zmetadata`` object, a coordinate or time chunk, or a probe chunk is
        neither cached nor recorded absent.
    KeyError
        If the store has no ``latitude``, ``longitude``, ``time``, or ``APCP_surface`` array.
    ValueError
        If a file does not hold one Polygon or MultiPolygon feature whose coordinates form a
        non-empty polygon; the store's cached metadata or coordinates are unusable; no latitude
        or no longitude lies inside the domain bounds; the store holds no probe stamp; the label
        window or the clipped grid has fewer than two rows or two columns; the domain touches no
        cell of its label window; the watershed touches no cell of the clipped grid or touches an
        invalid cell; or the home placement is not a valid placement.
    """
    domain = _polygon(domain_path)
    watershed = _polygon(watershed_path)
    plan, coordinates = _plan(cache, domain)
    window = plan.window
    if min(window.shape) < 2:
        raise ValueError(f"The label window of the domain bounds in {os.fspath(domain_path)} is {window.shape[0]} by "
                         f"{window.shape[1]} cells; stormhub-binary geometry needs at least two rows and two columns.")
    reader = StampReader(cache, window)
    block = np.empty((plan.stamps.size, *window.shape), dtype=np.float64)
    for offset, stamp in enumerate(plan.stamps):
        counts = reader.frame(stamp)
        if counts is None:
            block[offset] = np.nan
            continue
        layer = block[offset]
        np.multiply(counts, SCALE_FACTOR, out=layer)
        layer[counts == FILL_VALUE] = np.nan
    probe = xarray.DataArray(block, dims=("time", "latitude", "longitude"), coords={
        "time": plan.stamps.astype("datetime64[ns]"),
        "latitude": coordinates.latitude[window.lat_start : window.lat_stop].copy(),
        "longitude": coordinates.longitude[window.lon_start : window.lon_stop].copy(),
    })
    try:
        clipped = probe.rio.write_crs(_CRS).rio.clip([domain], all_touched=True, drop=True)
    except NoDataInBounds:
        raise ValueError(f"The domain in {os.fspath(domain_path)} touches no cell of its label window.") from None
    summed = clipped.sum(dim="time", skipna=True, min_count=1)
    valid_cells = np.isfinite(summed.to_numpy())
    rows, columns = valid_cells.shape
    if rows < 2 or columns < 2:
        raise ValueError(f"The domain grid clipped to the polygon in {os.fspath(domain_path)} is {rows} by {columns} "
                         "cells; stormhub-binary geometry needs at least two rows and two columns.")
    transform = summed.rio.transform(recalc=True)
    touched = rasterio.features.geometry_mask([watershed], out_shape=valid_cells.shape, transform=transform,
                                              all_touched=True, invert=True)
    touched_rows, touched_columns = np.nonzero(touched)
    if touched_rows.size == 0:
        raise ValueError(f"The watershed in {os.fspath(watershed_path)} touches no cell of the domain grid.")
    row0, col0 = int(touched_rows.min()), int(touched_columns.min())
    mask = touched[row0 : int(touched_rows.max()) + 1, col0 : int(touched_columns.max()) + 1]
    invalid = int(np.count_nonzero(touched & ~valid_cells))
    if invalid:
        raise ValueError(f"The watershed in {os.fspath(watershed_path)} touches {invalid} invalid cells of the domain "
                         "grid; every watershed cell must be valid.")
    valid_full = valid_placement_mask(valid_cells, mask)
    valid_stride4 = valid_full & strided_lattice_mask(valid_full.shape)
    if not valid_full[row0, col0]:
        raise ValueError(f"The watershed's home placement ({row0}, {col0}) is not a valid placement.")
    latitude, longitude = summed["latitude"].to_numpy(), summed["longitude"].to_numpy()
    grid = GeometryGrid(lat_index0=_coordinate_offset(coordinates.latitude, latitude, "latitude"),
                        lon_index0=_coordinate_offset(coordinates.longitude, longitude, "longitude"),
                        rows=rows, columns=columns, lat_first=float(latitude[0]), lon_first=float(longitude[0]),
                        resolution_x=float(transform.a), resolution_y=float(transform.e), crs=_CRS)
    centroid = watershed.centroid
    return StormhubBinaryGeometry(
        grid=grid,
        valid_cells=valid_cells,
        binary=BinaryKernel(mask=mask, row0=row0, col0=col0, valid_full=valid_full, valid_stride4=valid_stride4),
        watershed_centroid=(float(centroid.x), float(centroid.y)),
        probe=GeometryProbe(year=PROBE_YEAR, first_stamp=str(PROBE_FIRST_STAMP), last_stamp=str(PROBE_LAST_STAMP),
                            stamp_count=plan.time_stop - plan.time_start),
    )


def build_scan_geometry(cache: ChunkCache, domain_path: str | os.PathLike[str],
                        watershed_path: str | os.PathLike[str]) -> ScanGeometry:
    """Build a complete scan geometry: the stormhub-binary part and the area-fraction kernel.

    ``build_stormhub_binary`` builds the grid, the valid cells, the binary kernel, the watershed
    centroid, and the probe record from the cached probe. The area-fraction kernel then comes
    from ``stochastics.gridded.index_kernel.area_fraction_kernel`` over the rings of the
    same two GeoJSON files, and both input files are recorded with their SHA-256 digests.

    Parameters
    ----------
    cache : ChunkCache
        Cache holding the probe store's metadata, coordinates, and probe chunks.
    domain_path : str or os.PathLike
        GeoJSON file of the transposition domain.
    watershed_path : str or os.PathLike
        GeoJSON file of the watershed.

    Returns
    -------
    ScanGeometry
        The complete geometry, ready for ``stochastics.gridded.scan_geometry.write_geometry``.

    Raises
    ------
    ValueError
        If a file does not hold one polygon feature, the probe, a kernel, or the valid placements
        cannot be built, or the geometry fails validation.
    MissingChunkError
        If an object that the probe reads is neither cached nor recorded absent.
    """
    from stochastics.catalog.readers import read_geojson_rings  # imported on use
    from stochastics.gridded.index_kernel import area_fraction_kernel  # imported on use

    binary = build_stormhub_binary(cache, domain_path, watershed_path)
    fraction = area_fraction_kernel(read_geojson_rings(watershed_path), read_geojson_rings(domain_path),
                                      binary.grid, binary.valid_cells)
    return ScanGeometry(grid=binary.grid, domain=SourceFile.from_path(domain_path),
                        watershed=SourceFile.from_path(watershed_path), probe=binary.probe,
                        valid_cells=binary.valid_cells, binary=binary.binary, fraction=fraction,
                        watershed_centroid=binary.watershed_centroid)
