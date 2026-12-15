# This file holds code adapted from SLAM-SIGSIM (https://github.com/blfitzgerald/SLAM-SIGSIM, commit 1a55b2a2), used
# under the MIT License. Stochastics itself is under the Zero-Clause BSD licence (LICENSE); the notice below covers the
# ported code and stays with it.
#
# Copyright (c) 2026 Benjamin FitzGerald
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

"""The watershed of a transposition-domain run: GeoJSON in, a cell mask on the precipitation grid out.

SLAM-SIGSIM reads the watershed as an ESRI shapefile; here it is read from GeoJSON (RFC 7946, longitude
and latitude on WGS 84), so no shapefile is written between stages. ``watershed_mask`` is SLAM's
``shapefile_to_mask`` (``slam_functions.py``): the watershed is burned onto the grid with GDAL's
``all_touched`` rule, cells whose precipitation is missing or negative at any stamp are removed, and the
mask is cropped to the grid cells whose centres fall inside the watershed's bounding box. The mask holds
1.0 inside and NaN outside, rows in ascending latitude as the grid holds them.

Rasterizing needs rasterio and the shapely geometries need shapely; the equal-area size needs pyproj
(``hydrostochastics[domain]``). Importing this module needs none of them.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

__all__ = [
    "EQUAL_AREA_CRS",
    "GEOGRAPHIC_CRS",
    "Watershed",
    "WatershedMask",
    "equal_area_square_kilometres",
    "read_watershed",
    "watershed_mask",
]

GEOGRAPHIC_CRS = "EPSG:4326"
"""The coordinate reference system of every geometry the package reads and writes (GeoJSON's WGS 84)."""

EQUAL_AREA_CRS = "EPSG:6933"
"""The equal-area projection SLAM measures watershed and domain sizes in (WGS 84 / NSIDC EASE-Grid 2.0 Global)."""

_MISSING = 'stochastics.domain needs rasterio, shapely and pyproj; install "hydrostochastics[domain]".'
_GEOGRAPHIC_NAMES = frozenset({"EPSG:4326", "urn:ogc:def:crs:OGC:1.3:CRS84", "urn:ogc:def:crs:EPSG::4326",
                               "OGC:CRS84", "CRS84"})


def _shapely() -> Any:
    """Import and return shapely, naming the extra when it is missing."""
    try:
        import shapely
        import shapely.geometry  # noqa: F401
    except ImportError as error:
        raise ImportError(_MISSING) from error
    return shapely


def _rasterio_features() -> Any:
    """Import and return ``rasterio.features``, naming the extra when it is missing."""
    try:
        from rasterio import features
    except ImportError as error:
        raise ImportError(_MISSING) from error
    return features


def equal_area_square_kilometres(geometries: Sequence[Any]) -> float:
    """Return the summed EPSG:6933 area of longitude-latitude geometries in km2, as SLAM measures it.

    Each geometry's vertices are projected with ``pyproj`` (``always_xy``) and the planar areas are summed
    in order, then divided by 1e6, which is what SLAM's ``GeoDataFrame.to_crs("EPSG:6933").area.sum() / 1e6``
    computes.

    Parameters
    ----------
    geometries : sequence of shapely geometries
        Longitude-latitude geometries; empty ones count zero.

    Returns
    -------
    float
        The area in km2.

    Raises
    ------
    ImportError
        If shapely or pyproj is not installed.
    """
    shapely = _shapely()
    try:
        from pyproj import Transformer
    except ImportError as error:
        raise ImportError(_MISSING) from error
    transformer = Transformer.from_crs(GEOGRAPHIC_CRS, EQUAL_AREA_CRS, always_xy=True)
    total = 0.0
    for geometry in geometries:
        if geometry.is_empty:
            continue
        coordinates = shapely.get_coordinates(geometry)
        x, y = transformer.transform(coordinates[:, 0], coordinates[:, 1])
        projected = shapely.set_coordinates(shapely.from_wkb(shapely.to_wkb(geometry)), np.column_stack([x, y]))
        total = total + projected.area
    return total / 1e6


@dataclass(frozen=True, eq=False)
class Watershed:
    """The watershed polygons of a domain run, in longitude and latitude (EPSG:4326).

    Parameters
    ----------
    geometries : tuple of shapely geometries
        One Polygon or MultiPolygon per GeoJSON feature, in file order. SLAM burns each one and sums
        their areas, so overlapping features count twice in the area, as in SLAM.

    Raises
    ------
    ValueError
        If there is no geometry, a geometry is not a non-empty Polygon or MultiPolygon, or a coordinate
        is outside the longitude-latitude range.
    """

    geometries: tuple[Any, ...]

    def __post_init__(self) -> None:
        """Validate the geometries."""
        shapely = _shapely()
        geometries = tuple(self.geometries)
        if not geometries:
            raise ValueError("geometries must hold at least one polygon.")
        for geometry in geometries:
            if not isinstance(geometry, (shapely.geometry.Polygon, shapely.geometry.MultiPolygon)) or geometry.is_empty:
                raise ValueError(f"Every watershed geometry must be a non-empty Polygon or MultiPolygon; got "
                                 f"{getattr(geometry, 'geom_type', type(geometry).__name__)}.")
            coordinates = shapely.get_coordinates(geometry)
            if not np.all(np.isfinite(coordinates)) or np.any(np.abs(coordinates[:, 0]) > 180) or np.any(
                    np.abs(coordinates[:, 1]) > 90):
                raise ValueError("Watershed coordinates must be finite longitudes and latitudes in degrees.")
        object.__setattr__(self, "geometries", geometries)

    @property
    def bounds(self) -> tuple[float, float, float, float]:
        """The bounding box ``(west, south, east, north)`` of all the geometries."""
        shapely = _shapely()
        west, south, east, north = shapely.total_bounds(np.array(self.geometries, dtype=object))
        return float(west), float(south), float(east), float(north)

    @property
    def area_square_kilometres(self) -> float:
        """The summed EPSG:6933 area of the geometries in km2 (SLAM's watershed size)."""
        return equal_area_square_kilometres(self.geometries)

    def to_geojson(self) -> dict[str, Any]:
        """Return the watershed as an RFC 7946 FeatureCollection, one feature per geometry.

        Returns
        -------
        dict
            The FeatureCollection; coordinates are the stored binary64 values.
        """
        shapely = _shapely()
        features = [{"type": "Feature", "properties": {}, "geometry": shapely.geometry.mapping(geometry)}
                    for geometry in self.geometries]
        return json.loads(json.dumps({"type": "FeatureCollection", "features": features}))


def _crs_name(document: Mapping[str, Any]) -> str | None:
    """Return the name of a legacy GeoJSON ``crs`` member, or None when there is none."""
    crs = document.get("crs")
    if crs is None:
        return None
    try:
        return str(crs["properties"]["name"])
    except (KeyError, TypeError):
        raise ValueError(f"The GeoJSON crs member {crs!r} is not a named crs.") from None


def read_watershed(source: str | Path | Mapping[str, Any]) -> Watershed:
    """Read a watershed from GeoJSON: a FeatureCollection, a Feature or a bare Polygon or MultiPolygon.

    Coordinates are longitude and latitude on WGS 84, as RFC 7946 requires. A legacy ``crs`` member is
    accepted only when it names that system (EPSG:4326 or CRS84); SLAM itself never reprojects the
    watershed before rasterizing it, so a projected watershed is refused rather than converted.

    Parameters
    ----------
    source : str or pathlib.Path or mapping
        A GeoJSON file, or the parsed GeoJSON object.

    Returns
    -------
    Watershed
        One geometry per feature, in file order.

    Raises
    ------
    TypeError
        If ``source`` is neither a path nor a mapping.
    ValueError
        If the object is not GeoJSON of polygons, names another coordinate system, or holds no polygon.
    ImportError
        If shapely is not installed.
    """
    shapely = _shapely()
    if isinstance(source, Mapping):
        document = source
    elif isinstance(source, (str, Path)):
        document = json.loads(Path(source).read_text(encoding="utf-8"))
    else:
        raise TypeError(f"source must be a GeoJSON path or mapping; got {type(source).__name__}.")
    if not isinstance(document, Mapping) or "type" not in document:
        raise ValueError("The watershed must be a GeoJSON object with a type member.")
    name = _crs_name(document)
    if name is not None and name not in _GEOGRAPHIC_NAMES:
        raise ValueError(f"The watershed GeoJSON names the coordinate system {name!r}; give longitude and latitude "
                         "on WGS 84 (RFC 7946).")
    kind = document["type"]
    if kind == "FeatureCollection":
        geometries = [feature.get("geometry") for feature in document.get("features", [])]
    elif kind == "Feature":
        geometries = [document.get("geometry")]
    else:
        geometries = [document]
    shapes = []
    for geometry in geometries:
        if not isinstance(geometry, Mapping) or geometry.get("type") not in ("Polygon", "MultiPolygon"):
            raise ValueError("Every watershed feature must hold a Polygon or MultiPolygon geometry.")
        shapes.append(shapely.geometry.shape(geometry))
    return Watershed(tuple(shapes))


@dataclass(frozen=True, eq=False)
class WatershedMask:
    """A watershed mask cropped from a precipitation grid, as SLAM's stages use it.

    Parameters
    ----------
    values : numpy.ndarray
        Float64 ``(rows, columns)``: 1.0 inside the valid watershed, NaN elsewhere; rows in the grid's
        (ascending) latitude order.
    latitude : numpy.ndarray
        The float64 latitudes of the rows.
    longitude : numpy.ndarray
        The float64 longitudes of the columns.

    Raises
    ------
    ValueError
        If the shapes disagree, a value is neither 1.0 nor NaN, or no cell is inside.
    """

    values: np.ndarray
    latitude: np.ndarray
    longitude: np.ndarray

    def __post_init__(self) -> None:
        """Validate the arrays and keep read-only copies."""
        values = np.array(self.values, dtype=np.float64)
        latitude = np.array(self.latitude, dtype=np.float64)
        longitude = np.array(self.longitude, dtype=np.float64)
        if values.ndim != 2 or values.shape != (latitude.size, longitude.size):
            raise ValueError(f"values must have shape (len(latitude), len(longitude)) = "
                             f"{(latitude.size, longitude.size)}; got {values.shape}.")
        inside = values == 1.0
        if not np.all(inside | np.isnan(values)):
            raise ValueError("Mask values must be 1.0 inside the watershed and NaN outside.")
        if not inside.any():
            raise ValueError("The mask holds no cell inside the watershed.")
        for name, array in (("values", values), ("latitude", latitude), ("longitude", longitude)):
            array.flags.writeable = False
            object.__setattr__(self, name, array)

    @property
    def shape(self) -> tuple[int, int]:
        """The mask's ``(rows, columns)``."""
        return self.values.shape  # type: ignore[return-value]

    @property
    def flat_indices(self) -> np.ndarray:
        """The row-major flat indices of the inside cells, as SLAM's kernels gather them."""
        return np.where(self.values.flatten() == 1)[0]

    @property
    def cell_count(self) -> int:
        """The number of inside cells."""
        return int(np.count_nonzero(self.values == 1.0))


def _grid_axis(values: object, name: str) -> np.ndarray:
    """Return a one-dimensional float64 coordinate axis of at least two finite values."""
    axis = np.asarray(values, dtype=np.float64)
    if axis.ndim != 1 or axis.size < 2 or not np.all(np.isfinite(axis)):
        raise ValueError(f"{name} must be a one-dimensional array of at least two finite values.")
    return axis


def _ascending_axis(values: object, name: str) -> np.ndarray:
    """Return a grid axis as ``_grid_axis`` does, refusing one that does not strictly ascend.

    The masks, stages and domains place row 0 at the southernmost latitude and column 0 at the westernmost
    longitude; a descending axis would put the watershed on the mirrored cells without any error.
    """
    axis = _grid_axis(values, name)
    if not np.all(np.diff(axis) > 0):
        raise ValueError(f"{name} must strictly ascend (row 0 south, column 0 west); flip the grid and its "
                         "values first.")
    return axis


def watershed_mask(watershed: Watershed, latitude: object, longitude: object, precipitation: object = None, *,
                   crop: bool = True) -> WatershedMask:
    """Return the watershed mask on a precipitation grid (SLAM's ``shapefile_to_mask``).

    The grid transform is SLAM's: the cell size is the mean spacing ``(last - first) / (n - 1)`` of each
    axis and the origin is half a cell before the first coordinate, so a grid with ascending latitude is
    rasterized south-up. Every geometry is burned with value 1 under ``all_touched``; when
    ``precipitation`` is given, a cell is kept only if its value is finite and not negative at every stamp.
    With ``crop`` the mask keeps the rows and columns whose coordinates lie inside the watershed's bounding
    box (inclusive).

    Parameters
    ----------
    watershed : Watershed
        The watershed.
    latitude : array_like
        The grid's latitudes, one per row, strictly ascending (row 0 is the southernmost).
    longitude : array_like
        The grid's longitudes, one per column, strictly ascending.
    precipitation : array_like, optional
        Values of shape ``(stamps, rows, columns)`` whose validity the mask also requires (SLAM's
        ``shapefile_to_mask``); omit it for the geometry alone (SLAM's ``mask_from_shapefile``).
    crop : bool, default True
        Crop to the bounding box as SLAM does.

    Returns
    -------
    WatershedMask
        The mask.

    Raises
    ------
    TypeError
        If ``watershed`` is not a ``Watershed``.
    ValueError
        If an axis is invalid, ``precipitation`` does not match the grid, or the bounding box covers no
        grid row or column.
    ImportError
        If rasterio is not installed.
    """
    if not isinstance(watershed, Watershed):
        raise TypeError(f"watershed must be a Watershed; got {type(watershed).__name__}.")
    features = _rasterio_features()
    from affine import Affine

    lat = _ascending_axis(latitude, "latitude")
    lon = _ascending_axis(longitude, "longitude")
    lon_res = (lon[-1] - lon[0]) / (len(lon) - 1)
    lat_res = (lat[-1] - lat[0]) / (len(lat) - 1)
    transform = Affine(lon_res, 0.0, lon[0] - lon_res / 2, 0.0, lat_res, lat[0] - lat_res / 2)
    burned = features.rasterize(((geometry, 1) for geometry in watershed.geometries), out_shape=(len(lat), len(lon)),
                                transform=transform, fill=0, all_touched=True, dtype="float32")
    mask = np.where(burned == 1, 1.0, np.nan)
    if precipitation is not None:
        values = np.asarray(precipitation)
        if values.ndim != 3 or values.shape[1:] != (len(lat), len(lon)):
            raise ValueError(f"precipitation must have shape (stamps, {len(lat)}, {len(lon)}); got {values.shape}.")
        with np.errstate(invalid="ignore"):
            valid = np.all((values >= 0) & np.isfinite(values), axis=0)
        mask = mask * np.where(valid, 1.0, np.nan)
        mask = np.where(mask == 1.0, 1.0, np.nan)
    if crop:
        west, south, east, north = watershed.bounds
        lon_indices = np.where((lon >= west) & (lon <= east))[0]
        lat_indices = np.sort(np.where((lat >= south) & (lat <= north))[0])
        if len(lat_indices) == 0 or len(lon_indices) == 0:
            raise ValueError(f"The watershed bounds lon=[{west}, {east}] lat=[{south}, {north}] cover no grid row or "
                             f"column (grid lon=[{lon.min()}, {lon.max()}] lat=[{lat.min()}, {lat.max()}]).")
        first_row, stop_row = int(lat_indices[0]), int(lat_indices[-1]) + 1
        first_column, stop_column = int(lon_indices[0]), int(lon_indices[-1]) + 1
        mask = mask[first_row:stop_row, first_column:stop_column]
        lat = lat[first_row:stop_row]
        lon = lon[first_column:stop_column]
    return WatershedMask(mask, lat, lon)

