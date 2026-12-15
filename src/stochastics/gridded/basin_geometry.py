"""Prepare fixed-basin geometry and physical-area weights on the native AORC grid.

Preparation rasterizes the polygons once, in index coordinates, with the package's exact rasterizer.
Scanning uses only the immutable NumPy arrays; nothing needs GDAL.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from dataclasses import asdict, dataclass, field
from pathlib import Path
from types import MappingProxyType

import numpy as np

from stochastics.gridded.cache import ChunkCache
from stochastics.gridded.scan_geometry import GeometryGrid
from stochastics.gridded.stamps import StoreCoordinates, read_store_coordinates

__all__ = ["BasinDefinition", "prepare_basin"]


def _frozen(values: object, dtype: object = np.float64) -> np.ndarray:
    """Copy an array into immutable bytes, including protection against re-enabling writes."""
    array = np.asarray(values, dtype=dtype)
    return np.frombuffer(array.tobytes(), dtype=array.dtype).reshape(array.shape)


def _fractions(values: object, shape: tuple[int, int], name: str) -> np.ndarray:
    """Validate a nonempty fractional mask and detach it from caller storage."""
    array = np.asarray(values, dtype=np.float64)
    if (
        array.shape != shape
        or not np.all(np.isfinite(array))
        or np.any(array < 0)
        or np.any(array > 1)
        or not np.any(array > 0)
    ):
        raise ValueError(f"{name} must have shape {shape}, finite fractions in [0, 1], and positive support.")
    return _frozen(array)


@dataclass(frozen=True, eq=False)
class BasinDefinition:
    """Immutable basin and optional subbasin weights on a native archive window.

    Parameters
    ----------
    grid : GeometryGrid
        Archive-aligned grid containing the basin.
    fractions : array_like
        Fractional cell overlaps, with ``grid.shape`` and positive support.
    cell_areas_m2 : array_like
        Positive physical cell areas in square metres, with ``grid.shape``.
    subbasin_fractions : mapping of str to array_like, optional
        Named masks partitioning the watershed, in declared order.
    weighting : str, default "physical-area"
        ``physical-area`` multiplies overlaps by cell areas; ``area-fraction``
        uses overlaps alone for compatibility with SST scans.

    Raises
    ------
    ValueError
        If masks, areas, weighting, or the subbasin partition are invalid.

    Notes
    -----
    Multiplying planar overlap fractions by full-cell WGS84 areas approximates
    the geographic intersection area of boundary cells. Physical areas are
    retained even when compatibility weights are selected.
    """

    grid: GeometryGrid
    fractions: np.ndarray
    cell_areas_m2: np.ndarray
    subbasin_fractions: Mapping[str, np.ndarray] = field(default_factory=dict)
    weighting: str = "physical-area"
    _indices: np.ndarray = field(init=False, repr=False)
    _weights: np.ndarray = field(init=False, repr=False)
    _sub_weights: Mapping[str, np.ndarray] = field(init=False, repr=False)
    _sub_areas: Mapping[str, float] = field(init=False, repr=False)

    def __post_init__(self) -> None:
        """Validate geometry and precompute immutable sparse weight vectors."""
        if not isinstance(self.grid, GeometryGrid):
            raise ValueError("grid must be a GeometryGrid.")
        fractions = _fractions(self.fractions, self.grid.shape, "fractions")
        areas = np.asarray(self.cell_areas_m2, dtype=np.float64)
        if areas.shape != self.grid.shape or not np.all(np.isfinite(areas)) or np.any(areas <= 0):
            raise ValueError("cell_areas_m2 must hold finite positive areas on the grid.")
        if self.weighting not in ("physical-area", "area-fraction"):
            raise ValueError("weighting must be physical-area or area-fraction.")
        if not isinstance(self.subbasin_fractions, Mapping):
            raise ValueError("subbasin_fractions must be a name-to-mask mapping.")
        sub = {}
        for name, values in self.subbasin_fractions.items():
            if not isinstance(name, str) or not name.strip():
                raise ValueError("Subbasin names must be nonempty strings.")
            sub[name] = _fractions(values, self.grid.shape, name)
        if sub and not np.allclose(sum(sub.values()), fractions, atol=1e-8, rtol=0):
            raise ValueError("The subbasin masks must partition the watershed without gaps or overlaps.")
        indices = np.flatnonzero(fractions.ravel() > 0)
        scale = areas if self.weighting == "physical-area" else np.ones_like(areas)
        raw = (fractions * scale).ravel()[indices]
        sub_weights = {}
        for name, values in sub.items():
            weighted = (values * scale).ravel()[indices]
            sub_weights[name] = _frozen(weighted / weighted.sum())
        object.__setattr__(self, "fractions", fractions)
        object.__setattr__(self, "cell_areas_m2", _frozen(areas))
        object.__setattr__(self, "subbasin_fractions", MappingProxyType(sub))
        object.__setattr__(self, "_indices", _frozen(indices, np.int64))
        object.__setattr__(self, "_weights", _frozen(raw / raw.sum()))
        object.__setattr__(self, "_sub_weights", MappingProxyType(sub_weights))
        object.__setattr__(self, "_sub_areas", MappingProxyType({n: float(np.sum(v * areas)) for n, v in sub.items()}))

    @property
    def cell_indices(self) -> np.ndarray:
        """Positive-support flat grid indices in row-major order."""
        return self._indices

    @property
    def weights(self) -> np.ndarray:
        """Normalized basin weights aligned with ``cell_indices``."""
        return self._weights

    @property
    def area_m2(self) -> float:
        """Physical basin area in square metres, using overlap times cell area."""
        return float(np.sum(self.fractions * self.cell_areas_m2))

    @property
    def subbasin_weights(self) -> Mapping[str, np.ndarray]:
        """Normalized subbasin vectors on the same sparse cell order."""
        return self._sub_weights

    @property
    def subbasin_areas_m2(self) -> Mapping[str, float]:
        """Physical subbasin areas in square metres."""
        return self._sub_areas

    @property
    def fingerprint(self) -> str:
        """SHA-256 of grid, policy, masks, areas, and declared subbasin order."""
        document = {
            "grid": asdict(self.grid),
            "weighting": self.weighting,
            "subbasins": list(self.subbasin_fractions),
            "revision": 1,
        }
        digest = hashlib.sha256(json.dumps(document, sort_keys=True, separators=(",", ":")).encode())
        for array in (self.fractions, self.cell_areas_m2, *self.subbasin_fractions.values()):
            digest.update(np.asarray(array, dtype="<f8").tobytes())
        return digest.hexdigest()


def prepare_basin(
    watershed_geojson: str | Path,
    *,
    subbasins: Mapping[str, str | Path] | None = None,
    cache: ChunkCache | None = None,
    coordinate_year: int | None = None,
    coordinates: StoreCoordinates | None = None,
    weighting: str = "physical-area",
) -> BasinDefinition:
    """Prepare physical basin weights from WGS84 GeoJSON using cached archive coordinates.

    Parameters
    ----------
    watershed_geojson : str or pathlib.Path
        Polygon or MultiPolygon watershed file in WGS84 longitude/latitude.
    subbasins : mapping of str to path, optional
        Subbasin names and GeoJSON files partitioning the watershed.
    cache : ChunkCache, optional
        Source metadata cache; defaults to the configured cache root.
    coordinate_year : int, optional
        Cached present store supplying coordinates; defaults to the earliest present store.
    coordinates : StoreCoordinates, optional
        Already-read coordinates, avoiding another metadata read.
    weighting : str, default "physical-area"
        Physical-area weighting or explicit ``area-fraction`` compatibility.

    Returns
    -------
    BasinDefinition
        Cropped grid and immutable weights, with no placement enumeration.

    Raises
    ------
    ValueError
        If geometry, coordinates, or subbasin partition are invalid.
    LookupError
        If the cache has no present store supplying coordinates.
    OSError
        If a geometry file cannot be read.

    Notes
    -----
    Metadata must already be acquired; this function never downloads data. The rings
    rasterize in pure Python on the basin's grid-index grid with the reference rasterizer
    arithmetic of the area-fraction convention, reproduced bit for bit. Full-cell areas use pyproj's WGS84 Geod.
    """
    from pyproj import Geod
    from stochastics.catalog.readers import read_geojson_rings
    from stochastics.geometry.grid import Grid
    from stochastics.gridded.index_kernel import index_rings
    from stochastics.geometry.rasterize import _rasterize
    from stochastics.geometry.spatial import make_polygon, mask_to_dense

    if coordinates is None:
        cache = cache or ChunkCache()
        present = sorted(y for y, v in cache.read_snapshot().items() if v is not None)
        if not present:
            raise LookupError("No present coordinate store is cached; probe and ensure_metadata first.")
        coordinates = read_store_coordinates(cache, coordinate_year if coordinate_year is not None else present[0])
    lat, lon = coordinates.latitude, coordinates.longitude
    if min(lat.size, lon.size) < 2 or np.any(np.diff(lat) <= 0) or np.any(np.diff(lon) <= 0):
        raise ValueError("Archive coordinates must ascend and contain at least two values per axis.")
    dy, dx = float(np.median(np.diff(lat))), float(np.median(np.diff(lon)))
    if not (
        np.allclose(np.diff(lat), dy, rtol=1e-8, atol=1e-12) and np.allclose(np.diff(lon), dx, rtol=1e-8, atol=1e-12)
    ):
        raise ValueError("Basin preparation requires a regular geographic archive grid.")
    rings = read_geojson_rings(watershed_geojson)
    if not rings:
        raise ValueError("The watershed has no polygon rings.")
    x = np.concatenate([r[0] for r in rings])
    y = np.concatenate([r[1] for r in rings])
    if not np.all(np.isfinite(x)) or not np.all(np.isfinite(y)):
        raise ValueError("Watershed coordinates must be finite.")
    ox, oy = float(lon[0] - dx / 2), float(lat[0] - dy / 2)
    if x.min() < ox or y.min() < oy or x.max() > ox + lon.size * dx or y.max() > oy + lat.size * dy:
        raise ValueError("The complete watershed must lie inside the archive grid.")
    c0 = max(0, int(np.floor((x.min() - ox) / dx)))
    r0 = max(0, int(np.floor((y.min() - oy) / dy)))
    c1 = min(lon.size, int(np.ceil((x.max() - ox) / dx)))
    r1 = min(lat.size, int(np.ceil((y.max() - oy) / dy)))
    grid = GeometryGrid(r0, c0, r1 - r0, c1 - c0, float(lat[r0]), float(lon[c0]), dx, dy)
    index_grid = Grid(0.0, 0.0, 1.0, 1.0, grid.rows, grid.columns, "grid-index")

    def mask(source_rings: object) -> np.ndarray:
        """Rasterize rings without computing any transposition placements."""
        return mask_to_dense(_rasterize(make_polygon(index_rings(source_rings, grid)), index_grid, cell_local=False))

    fractions = mask(rings)
    sub = {}
    gx, gy = grid.index_origin
    for name, path in (subbasins or {}).items():
        sub_rings = read_geojson_rings(path)
        for sx, sy in sub_rings:
            if (
                np.min(sx) < gx
                or np.max(sx) > gx + grid.columns * dx
                or np.min(sy) < gy
                or np.max(sy) > gy + grid.rows * dy
            ):
                raise ValueError(f"Subbasin {name!r} extends outside the basin grid; it cannot be cropped silently.")
        sub[name] = mask(sub_rings)
    geod = Geod(ellps="WGS84")
    areas = np.empty(grid.shape)
    gx, gy = grid.index_origin
    for row in range(grid.rows):
        south = gy + row * dy
        area, _ = geod.polygon_area_perimeter([gx, gx + dx, gx + dx, gx], [south, south, south + dy, south + dy])
        areas[row, :] = abs(area)
    return BasinDefinition(grid, fractions, areas, sub, weighting)
