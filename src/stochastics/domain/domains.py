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

"""Drawing the transposition domain from the p-value surface (part 2 of SLAM's CLMPV stage), and GeoJSON out.

A port of SLAM-SIGSIM's ``4.CLMPV.py`` domain modes (MIT licence, Benjamin FitzGerald; carried in
``stochastics/domain/LICENSES``):

- **SIM** (``similarity_domains``): starting at the home anchor, anchors are added best p-value sum first
  (a max-heap over the 4-neighbours of the anchors taken, then, when the heap runs dry, over the cells a
  watershed placement could reach) until the domain reaches ``size_multiplier`` times the watershed's area.
  The domain is the union of the placed watersheds, reduced to the placements that fit wholly inside it
  and connected to the home placement, vectorized and smoothed. Growth resumes from one size to the next
  in ascending order.
- **SIG** (``significance_domains``): for each statistic, anchors are removed lowest p-value first while
  the Benjamini-Hochberg test at the significance level rejects any; anchors that pass all four tests and
  connect to the home anchor are the domain's anchors, and the domain is the union of their placements,
  vectorized and smoothed. Each level is tested on every tested anchor; with
  ``compatibility="slam-compatible"`` the levels are applied in the order given, each starting from the
  anchors the previous level kept, as SLAM does.

Areas are measured in EPSG:6933 (WGS 84 / NSIDC EASE-Grid 2.0 Global). Vectorizing uses GDAL through
rasterio, smoothing uses GEOS through shapely and the areas use PROJ through pyproj, so domain outlines and
areas can move by rounding between library versions (``docs/reference/domain.md`` records the bands); the
anchor selections are integer logic on the p-values and are exact.

Domains are written as RFC 7946 GeoJSON (``domain_geojson``, ``write_domain_geojson``) with SLAM's own
attribute names as feature properties; no shapefile is written.
"""

from __future__ import annotations

import heapq
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from stochastics.domain.similarity import SimilarityPValues
from stochastics.domain.stages import _compatibility
from stochastics.domain.watershed import (
    WatershedMask,
    _ascending_axis,
    _rasterio_features,
    _shapely,
    equal_area_square_kilometres,
)

__all__ = [
    "TRANSPOSITION_DOMAIN_FORMAT",
    "TRANSPOSITION_DOMAIN_VERSION",
    "SignificanceDomain",
    "SignificanceTest",
    "SimilarityDomain",
    "domain_geojson",
    "significance_domains",
    "similarity_domains",
    "write_domain_geojson",
]

TRANSPOSITION_DOMAIN_FORMAT = "stochastics.domain.transposition-domain"
"""The ``format`` member of a transposition-domain GeoJSON file."""

TRANSPOSITION_DOMAIN_VERSION = "1.0"
"""The ``format_version`` member of a transposition-domain GeoJSON file."""

_NEIGHBOURS = ((-1, 0), (1, 0), (0, -1), (0, 1))
_FALLBACK_PUSHES = 50


@dataclass(frozen=True, eq=False)
class SimilarityDomain:
    """One SIM transposition domain.

    Parameters
    ----------
    size_multiplier : float
        The target size as a multiple of the watershed's area (SLAM's ``area_mult``).
    geometry : shapely geometry
        The domain outline in longitude and latitude; empty when no placement fit.
    area_square_kilometres : float
        Its EPSG:6933 area (``area_km2``).
    area_ratio : float
        ``area_square_kilometres`` over the watershed's area (``area_ratio``).
    anchor_p_values : numpy.ndarray
        Float64 ``(rows, columns)``: the p-value sum at every anchor taken so far, NaN elsewhere.
    anchor_order : numpy.ndarray
        Float64 ``(rows, columns)``: the 1-based order in which each anchor was taken, NaN elsewhere;
        cumulative over the sizes.
    heap_exhausted : bool
        Whether growth ran out of anchors before reaching the target.
    """

    size_multiplier: float
    geometry: Any
    area_square_kilometres: float
    area_ratio: float
    anchor_p_values: np.ndarray
    anchor_order: np.ndarray
    heap_exhausted: bool

    @property
    def properties(self) -> dict[str, Any]:
        """The GeoJSON feature properties, under SLAM's attribute names."""
        return {"area_mult": float(self.size_multiplier), "area_km2": float(self.area_square_kilometres),
                "area_ratio": float(self.area_ratio), "mode": "SIM"}


class _Grid:
    """The p-value grid, the watershed mask and the geometry helpers SLAM's domain modes share."""

    def __init__(self, latitude: np.ndarray, longitude: np.ndarray, mask: WatershedMask) -> None:
        self.latitude = latitude
        self.longitude = longitude
        self.rows = latitude.size
        self.columns = longitude.size
        binary = np.array(mask.values, dtype=float)
        binary[binary > 0] = 1
        binary[binary == 0] = np.nan
        self.mask = mask
        self.binary = binary
        self.mask_rows, self.mask_columns = binary.shape

    def stamp(self, region: np.ndarray, row: int, column: int) -> np.ndarray:
        """Return ``region`` with the watershed placed at anchor ``(row, column)`` added, clipped to 1."""
        top = row - (self.mask_rows - 1)
        row_start, row_stop = max(top, 0), min(top + self.mask_rows, self.rows)
        column_start, column_stop = max(column, 0), min(column + self.mask_columns, self.columns)
        if row_start >= row_stop or column_start >= column_stop:
            return region
        mask_row, mask_column = row_start - top, column_start - column
        patch = np.nan_to_num(self.binary[mask_row : mask_row + (row_stop - row_start),
                                          mask_column : mask_column + (column_stop - column_start)], nan=0.0)
        region[row_start:row_stop, column_start:column_stop] += patch
        return np.clip(region, 0, 1)

    def valid_placements(self, region: np.ndarray) -> np.ndarray:
        """Return the union of the watershed placements that lie wholly where ``region`` is at least 1."""
        inside = (np.nan_to_num(self.binary, nan=0.0) > 0).astype(np.float64)
        cell_rows, cell_columns = np.where(inside == 1)
        result = np.zeros((self.rows, self.columns), dtype=float)
        if cell_rows.size == 0:
            return result
        top_rows = self.rows - self.mask_rows + 1
        left_columns = self.columns - self.mask_columns + 1
        if top_rows <= 0 or left_columns <= 0:
            return result
        fits = np.ones((top_rows, left_columns), dtype=bool)
        for cell_row, cell_column in zip(cell_rows, cell_columns):
            fits &= ~(region[cell_row : cell_row + top_rows, cell_column : cell_column + left_columns] < 1)
        for cell_row, cell_column in zip(cell_rows, cell_columns):
            covered = result[cell_row : cell_row + top_rows, cell_column : cell_column + left_columns]
            covered[fits] = 1.0
        return result

    def outline(self, region: np.ndarray, reference: Any) -> tuple[Any, float]:
        """Return SLAM SIM's outline of a region's positive cells and its EPSG:6933 area in km2."""
        shapely = _shapely()
        features = _rasterio_features()
        from affine import Affine
        from shapely.geometry import MultiPolygon, Polygon, shape

        data = region.copy()
        data[np.isnan(data)] = 0
        binary = (data > 0).astype(np.uint8)
        if int(binary.sum()) == 0:
            return Polygon(), 0.0
        latitude, longitude = self.latitude, self.longitude
        descending = latitude[1] < latitude[0]
        step_x = float(np.abs(longitude[1] - longitude[0]))
        step_y = float(np.abs(latitude[1] - latitude[0]))
        origin_x = float(longitude.min()) - step_x / 2.0
        origin_y = (latitude[0] + step_y / 2.0) if descending else (latitude[-1] + step_y / 2.0)
        # rasterio's from_origin(origin_x, origin_y, step_x, step_y), formed directly (the same exact coefficients).
        transform = Affine(step_x, 0.0, origin_x, 0.0, -step_y, origin_y)
        raster = binary if descending else np.flipud(binary)
        geometries = [shape(geometry) for geometry, value in
                      features.shapes(raster, mask=raster.astype(bool), transform=transform) if int(value) == 1]
        if not geometries:
            return Polygon(), 0.0
        merged = shapely.unary_union(geometries)
        try:
            smoothed = merged.buffer(min(step_x, step_y) * 0.1)
            if smoothed.is_empty:
                smoothed = merged
        except Exception:  # noqa: BLE001 - SLAM keeps the unsmoothed union on any buffer failure
            smoothed = merged

        def drop_small_holes(geometry: Any, minimum: float) -> Any:
            if isinstance(geometry, Polygon) and geometry.interiors:
                return Polygon(geometry.exterior, [hole for hole in geometry.interiors if Polygon(hole).area >= minimum])
            if isinstance(geometry, MultiPolygon):
                parts = [drop_small_holes(part, minimum) for part in geometry.geoms]
                return MultiPolygon(parts) if len(parts) > 1 else parts[0]
            return geometry

        cleaned = drop_small_holes(smoothed, step_x * step_y * 0.5)

        def connected_part(geometry: Any) -> Any:
            if geometry.is_empty:
                return Polygon()
            if isinstance(geometry, Polygon):
                return geometry if geometry.intersects(reference) else Polygon()
            if isinstance(geometry, MultiPolygon):
                for part in geometry.geoms:
                    if part.intersects(reference):
                        return part
                return max(geometry.geoms, key=lambda part: part.area)
            return geometry

        connected = connected_part(cleaned)
        if connected.is_empty and not cleaned.is_empty:
            for multiple in (1.0, 2.0, 5.0):
                near = reference.buffer(max(step_x, step_y) * multiple)
                if isinstance(cleaned, MultiPolygon):
                    for part in cleaned.geoms:
                        if part.intersects(near):
                            connected = part
                            break
                elif cleaned.intersects(near):
                    connected = cleaned
                if not connected.is_empty:
                    break
            if connected.is_empty:
                connected = (max(cleaned.geoms, key=lambda part: part.area) if isinstance(cleaned, MultiPolygon)
                             else cleaned)
        try:
            final = connected.simplify(min(step_x, step_y) * 0.25, preserve_topology=True)
        except Exception:  # noqa: BLE001 - SLAM keeps the unsimplified polygon on any failure
            final = connected
        area = equal_area_square_kilometres([final]) if not final.is_empty else 0.0
        return final, area


def _connected(region: np.ndarray, reference: np.ndarray) -> np.ndarray:
    """Return the region's values on the 4-connected cells reachable from its cells under ``reference``."""
    binary = (region > 0).astype(np.uint8)
    visited = np.zeros_like(binary, dtype=bool)
    starts = np.argwhere(binary & reference)
    if len(starts) == 0:
        points = np.argwhere(binary > 0)
        if len(points) == 0:
            return np.zeros_like(region)
        starts = [(int(np.mean(points[:, 0])), int(np.mean(points[:, 1])))]
    stack = [(int(row), int(column)) for row, column in starts]
    result = np.zeros_like(region)
    rows, columns = binary.shape
    while stack:
        row, column = stack.pop()
        if row < 0 or row >= rows or column < 0 or column >= columns:
            continue
        if visited[row, column] or binary[row, column] == 0:
            continue
        visited[row, column] = True
        result[row, column] = region[row, column]
        for step_row, step_column in _NEIGHBOURS:
            next_row, next_column = row + step_row, column + step_column
            if 0 <= next_row < rows and 0 <= next_column < columns and not visited[next_row, next_column]:
                stack.append((next_row, next_column))
    return result


def _dilation_kernel(binary: np.ndarray) -> tuple[np.ndarray, tuple[int, int]]:
    """Return SLAM's structuring element of the anchors whose placement covers a cell, and its clamped origin."""
    inside = (np.nan_to_num(binary, nan=0.0) > 0).astype(np.uint8)
    mask_rows = binary.shape[0]
    cell_rows, cell_columns = np.where(inside > 0)
    offsets = {((mask_rows - 1) - row, -column) for row, column in zip(cell_rows, cell_columns)}
    if not offsets:
        return np.ones((1, 1), dtype=bool), (0, 0)
    low_row, high_row = min(o[0] for o in offsets), max(o[0] for o in offsets)
    low_column, high_column = min(o[1] for o in offsets), max(o[1] for o in offsets)
    height, width = high_row - low_row + 1, high_column - low_column + 1
    kernel = np.zeros((height, width), dtype=bool)
    for row, column in offsets:
        kernel[row - low_row, column - low_column] = True
    raw_row = -low_row - height // 2
    raw_column = -low_column - width // 2
    limit_row = (height - 1) // 2
    limit_column = (width - 1) // 2
    return kernel, (int(max(-limit_row, min(limit_row, raw_row))), int(max(-limit_column, min(limit_column, raw_column))))


def _sizes(size_multipliers: Sequence[float]) -> list[float]:
    """Return the size multipliers as finite positive floats in ascending order (stable)."""
    values = [float(value) for value in size_multipliers]
    if not values or any(not np.isfinite(value) or value <= 0 for value in values):
        raise ValueError(f"size_multipliers must hold finite positive values; got {list(size_multipliers)}.")
    return sorted(values)


def _surface_grid(p_values: SimilarityPValues, latitude: object, longitude: object) -> tuple[np.ndarray, np.ndarray]:
    """Return the checked grid axes of a p-value surface."""
    if not isinstance(p_values, SimilarityPValues):
        raise TypeError(f"p_values must be SimilarityPValues; got {type(p_values).__name__}.")
    lat = _ascending_axis(latitude, "latitude")
    lon = _ascending_axis(longitude, "longitude")
    if p_values.total.shape != (lat.size, lon.size):
        raise ValueError(f"The p-value surface has shape {p_values.total.shape}; the grid is {(lat.size, lon.size)}.")
    return lat, lon


def similarity_domains(p_values: SimilarityPValues, latitude: object, longitude: object, mask: WatershedMask,
                       watershed_area_square_kilometres: float,
                       size_multipliers: Sequence[float]) -> tuple[SimilarityDomain, ...]:
    """Grow SIM transposition domains on the p-value sum (SLAM's CLMPV, mode SIM).

    Growth runs in three phases per size, as in SLAM: add anchors until the union of placements reaches
    the target ratio; then until its part connected to the home placement does; then until the
    placements that fit wholly inside it, connected to the home placement, reach the target area. Each
    step takes the heap's best anchor (ties broken by row, then column); when the heap holds no usable
    anchor, the cells a placement of the current union could reach are ranked by p-value sum
    (``numpy.argsort``) and the best fifty are pushed. Sizes are processed in ascending order, each
    resuming from the previous one; once the anchors run out, the larger sizes are skipped.

    Parameters
    ----------
    p_values : SimilarityPValues
        The p-value surfaces; growth uses ``total``.
    latitude : array_like
        The grid's latitudes, strictly ascending.
    longitude : array_like
        The grid's longitudes, strictly ascending.
    mask : WatershedMask
        The watershed mask SLAM's CLMPV places (built from its grid reference day).
    watershed_area_square_kilometres : float
        The watershed's EPSG:6933 area (``Watershed.area_square_kilometres``).
    size_multipliers : sequence of float
        The target sizes as multiples of the watershed's area.

    Returns
    -------
    tuple of SimilarityDomain
        One domain per size reached, in ascending size order.

    Raises
    ------
    TypeError
        If ``p_values`` is not ``SimilarityPValues``.
    ValueError
        If the grid and the surface disagree, or an area or size is not positive.
    ImportError
        If rasterio, shapely or pyproj is not installed.
    """
    from scipy.ndimage import binary_dilation
    from shapely.geometry import Point

    lat, lon = _surface_grid(p_values, latitude, longitude)
    area = float(watershed_area_square_kilometres)
    if not np.isfinite(area) or area <= 0:
        raise ValueError(f"watershed_area_square_kilometres must be positive; got {watershed_area_square_kilometres!r}.")
    sizes = _sizes(size_multipliers)
    grid = _Grid(lat, lon, mask)
    surface = np.asarray(p_values.total, dtype=float)
    rows, columns = grid.rows, grid.columns
    start_latitude = float(np.nanmax(mask.latitude))
    start_longitude = float(np.nanmin(mask.longitude))
    home_row = int(np.argmin(np.abs(lat - start_latitude)))
    home_column = int(np.argmin(np.abs(lon - start_longitude)))
    reference = Point(start_longitude, start_latitude)
    home = grid.stamp(np.zeros((rows, columns), dtype=float), home_row, home_column) > 0
    kernel, origin = _dilation_kernel(grid.binary)
    state = {"region": np.zeros((rows, columns), dtype=float), "count": 0}
    picked = np.full((rows, columns), np.nan, dtype=float)
    order = np.full((rows, columns), np.nan, dtype=float)
    visited: set[tuple[int, int]] = set()
    heap: list[tuple[float, int, int]] = [(-float(surface[home_row, home_column]), home_row, home_column)]

    def pop_valid() -> tuple[int, int] | None:
        while heap:
            negative, row, column = heapq.heappop(heap)
            if (row, column) in visited:
                continue
            value = -negative
            if np.isnan(value) or value <= 0:
                visited.add((row, column))
                continue
            return row, column
        region = state["region"]
        if region.sum() == 0:
            return None
        dilated = binary_dilation(region > 0, structure=kernel, origin=origin)
        with np.errstate(invalid="ignore"):
            reachable = dilated & (~np.isnan(surface)) & (surface > 0)
        for row, column in visited:
            if 0 <= row < rows and 0 <= column < columns:
                reachable[row, column] = False
        cells = np.argwhere(reachable)
        if len(cells) == 0:
            return None
        values = surface[cells[:, 0], cells[:, 1]]
        ranking = np.argsort(values)[::-1]
        best_row, best_column = int(cells[ranking[0], 0]), int(cells[ranking[0], 1])
        heapq.heappush(heap, (-float(surface[best_row, best_column]), best_row, best_column))
        for rank in range(1, min(len(ranking), _FALLBACK_PUSHES)):
            row, column = int(cells[ranking[rank], 0]), int(cells[ranking[rank], 1])
            heapq.heappush(heap, (-float(surface[row, column]), row, column))
        return best_row, best_column

    def take(row: int, column: int) -> None:
        visited.add((row, column))
        picked[row, column] = float(surface[row, column])
        state["count"] += 1
        order[row, column] = float(state["count"])
        state["region"] = grid.stamp(state["region"], row, column)
        for step_row, step_column in _NEIGHBOURS:
            next_row, next_column = row + step_row, column + step_column
            if 0 <= next_row < rows and 0 <= next_column < columns and (next_row, next_column) not in visited:
                value = float(surface[next_row, next_column])
                if not np.isnan(value) and value > 0:
                    heapq.heappush(heap, (-value, next_row, next_column))

    domains = []
    exhausted = False
    for size in sizes:
        if exhausted:
            continue
        target = size * area
        while True:
            if grid.outline(state["region"], reference)[1] / area >= size:
                break
            point = pop_valid()
            if point is None:
                exhausted = True
                break
            take(*point)
        while not exhausted:
            if grid.outline(_connected(state["region"], home), reference)[1] / area >= size:
                break
            point = pop_valid()
            if point is None:
                exhausted = True
                break
            take(*point)
        while True:
            final = _connected(grid.valid_placements(state["region"]), home)
            if grid.outline(final, reference)[1] >= target:
                break
            if exhausted:
                break
            point = pop_valid()
            if point is None:
                exhausted = True
                break
            take(*point)
        geometry, final_area = grid.outline(final, reference)
        domains.append(SimilarityDomain(size_multiplier=size, geometry=geometry, area_square_kilometres=final_area,
                                        area_ratio=final_area / area, anchor_p_values=picked.copy(),
                                        anchor_order=order.copy(), heap_exhausted=exhausted))
    return tuple(domains)


@dataclass(frozen=True, eq=False)
class SignificanceDomain:
    """One SIG transposition domain.

    Parameters
    ----------
    significance_level : float
        The Benjamini-Hochberg level (SLAM's ``GSL``).
    geometry : shapely geometry or None
        The domain outline in longitude and latitude; None when no anchor passed (SLAM writes no file).
    area_square_degrees : float
        The outline's planar area in square degrees (SLAM's ``area``), 0 when there is none.
    original_polygons : int
        The number of polygons vectorizing the placements gave before they were merged.
    """

    significance_level: float
    geometry: Any
    area_square_degrees: float
    original_polygons: int

    @property
    def properties(self) -> dict[str, Any]:
        """The GeoJSON feature properties, under SLAM's attribute names."""
        return {"GSL": float(self.significance_level), "area": float(self.area_square_degrees),
                "original_polygons": int(self.original_polygons), "mode": "SIG"}


@dataclass(frozen=True, eq=False)
class SignificanceTest:
    """The SIG test of every level (SLAM's ``TestResult`` file) and the domains drawn from it.

    Parameters
    ----------
    levels : numpy.ndarray
        The significance levels, in the order applied.
    l_location_pass : numpy.ndarray
        Float64 ``(levels, rows, columns)``: 1 where the anchor passed the ``l1`` test, else 0 (``l1pass``).
    l_coefficient_of_variation_pass : numpy.ndarray
        The same for the L-CV (``lCVpass``).
    l_skewness_pass : numpy.ndarray
        The same for ``t3`` (``l3pass``).
    l_kurtosis_pass : numpy.ndarray
        The same for ``t4`` (``l4pass``).
    pass_flag : numpy.ndarray
        The number of tests passed (``PassFlag``).
    connected_pass : numpy.ndarray
        SLAM's recorded ``PF_contig``: 1 at the anchors of the domain (all four tests passed and connected
        to the home anchor, or the home anchor itself), 0 (negative zero, as SLAM records it) at the other
        anchors that passed all four, NaN elsewhere.
    pass_count : numpy.ndarray
        The number of domain placements covering each cell, NaN where none does.
    domains : tuple of SignificanceDomain
        One per level, in the order applied.
    """

    levels: np.ndarray
    l_location_pass: np.ndarray
    l_coefficient_of_variation_pass: np.ndarray
    l_skewness_pass: np.ndarray
    l_kurtosis_pass: np.ndarray
    pass_flag: np.ndarray
    connected_pass: np.ndarray
    pass_count: np.ndarray
    domains: tuple[SignificanceDomain, ...]


def _rejects_any(p_values: np.ndarray, level: float) -> bool:
    """Return whether the Benjamini-Hochberg procedure at ``level`` rejects any hypothesis."""
    count = p_values.size
    ordered = np.take(p_values, np.argsort(p_values))
    return bool(np.any(ordered <= np.arange(1, count + 1) / float(count) * level))


def _surviving(p_values: np.ndarray, longitude: np.ndarray, latitude: np.ndarray,
               level: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Remove the lowest p-value while the test rejects any; positive p-values only (SLAM's ``run_fdr``)."""
    keep = p_values > 0
    p_values, longitude, latitude = p_values[keep], longitude[keep], latitude[keep]
    while _rejects_any(p_values, level):
        lowest = np.argmin(p_values)
        p_values = np.delete(p_values, lowest)
        longitude = np.delete(longitude, lowest)
        latitude = np.delete(latitude, lowest)
    return p_values, longitude, latitude


def _flood_from(array: np.ndarray, start_row: int, start_column: int) -> np.ndarray:
    """Mark ``start`` and the 4-connected cells of value 1 reachable from it as -1, and every other 1 as 0."""
    rows, columns = array.shape
    stack = [(start_row, start_column)]
    while stack:
        row, column = stack.pop()
        array[row][column] = -1
        for step_row, step_column in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            next_row, next_column = row + step_row, column + step_column
            if 0 <= next_row < rows and 0 <= next_column < columns and array[next_row][next_column] == 1:
                stack.append((next_row, next_column))
    array[array == 1] = 0
    return array


def significance_domains(p_values: SimilarityPValues, latitude: object, longitude: object, mask: WatershedMask,
                         levels: Sequence[float], *, compatibility: str = "corrected") -> SignificanceTest:
    """Draw SIG transposition domains by the false-discovery-rate test (SLAM's CLMPV, mode SIG).

    By default every level starts from all the tested anchors, so a level's domain does not depend on the
    other levels or their order, and a cell is in a level's domain when any passing placement covers it.
    ``compatibility="slam-compatible"`` applies the levels in the order given, each to the anchors the
    previous level kept, and casts the per-cell placement counts to ``uint8`` before thresholding them, as
    SLAM does, so a cell covered a multiple of 256 times drops out of the domain.

    Parameters
    ----------
    p_values : SimilarityPValues
        The p-value surfaces.
    latitude : array_like
        The grid's latitudes, strictly ascending.
    longitude : array_like
        The grid's longitudes, strictly ascending.
    mask : WatershedMask
        The watershed mask SLAM's CLMPV places.
    levels : sequence of float
        The significance levels; the results keep their order.
    compatibility : str, default "corrected"
        ``"corrected"`` or ``"slam-compatible"``.

    Returns
    -------
    SignificanceTest
        The test results and one domain per level.

    Raises
    ------
    TypeError
        If ``p_values`` is not ``SimilarityPValues``.
    ValueError
        If the grid and the surface disagree, ``levels`` is empty or holds a value outside [0, 1], the
        mask's corner is not a grid cell, or ``compatibility`` is invalid.
    ImportError
        If rasterio or shapely is not installed.
    """
    shapely = _shapely()
    features = _rasterio_features()
    from affine import Affine
    from shapely.geometry import MultiPolygon, Polygon, shape

    slam = _compatibility(compatibility)
    lat, lon = _surface_grid(p_values, latitude, longitude)
    gsls = np.array([float(level) for level in levels])
    if gsls.size == 0 or np.any(~np.isfinite(gsls)) or np.any((gsls < 0) | (gsls > 1)):
        raise ValueError(f"levels must hold values from 0 through 1; got {list(levels)}.")
    rows, columns = lat.size, lon.size
    latitude_grid = np.repeat(lat[:, None], columns, axis=1).reshape(-1)
    longitude_grid = np.repeat(lon[None, :], rows, axis=0).reshape(-1)
    tested = np.flatnonzero(np.asarray(p_values.tested).reshape(-1))
    tested_latitude, tested_longitude = latitude_grid[tested], longitude_grid[tested]
    surfaces = [np.asarray(surface).reshape(-1)[tested] for surface in
                (p_values.l_location, p_values.l_skewness, p_values.l_kurtosis, p_values.l_coefficient_of_variation)]
    column_of = {value: index for index, value in enumerate(lon)}
    row_of = {value: index for index, value in enumerate(lat)}

    def passes(longitudes: np.ndarray, latitudes: np.ndarray) -> np.ndarray:
        result = np.zeros((rows, columns))
        for x, y in zip(longitudes, latitudes):
            column, row = column_of.get(x), row_of.get(y)
            if column is not None and row is not None:
                result[row, column] = 1
        return result

    shape_all = (gsls.size, rows, columns)
    location_pass, skewness_pass = np.zeros(shape_all), np.zeros(shape_all)
    kurtosis_pass, variation_pass = np.zeros(shape_all), np.zeros(shape_all)
    pass_flag = np.zeros(shape_all)
    initial = [(surface.copy(), tested_longitude.copy(), tested_latitude.copy()) for surface in surfaces]
    states = initial
    for index, level in enumerate(gsls):
        states = [_surviving(values, xs, ys, level) for values, xs, ys in (states if slam else initial)]
        location_pass[index] = passes(states[0][1], states[0][2])
        skewness_pass[index] = passes(states[1][1], states[1][2])
        kurtosis_pass[index] = passes(states[2][1], states[2][2])
        variation_pass[index] = passes(states[3][1], states[3][2])
        pass_flag[index] = location_pass[index] + skewness_pass[index] + kurtosis_pass[index] + variation_pass[index]
    with np.errstate(invalid="ignore"):
        all_four = np.where(pass_flag == 4, pass_flag, np.nan)
        all_four = all_four / all_four

    placement = np.array(mask.values, dtype=float)
    placement[placement != 1] = 0
    placement = np.flip(placement, axis=0)
    mask_rows, mask_columns = placement.shape
    corner_rows = np.where(np.nanmax(mask.latitude) == np.flip(lat))[0]
    corner_columns = np.where(np.nanmin(mask.longitude) == lon)[0]
    if corner_rows.size != 1 or corner_columns.size != 1:
        raise ValueError("The mask's north-west corner is not a cell of the grid.")
    flipped_latitude = np.flip(lat)
    flipped = np.flip(all_four, axis=1)
    counts = np.full_like(flipped, np.nan)
    domains = []
    step_x = (lon[1] - lon[0]).item()
    step_y = (lat[1] - lat[0]).item()
    for index, level in enumerate(gsls):
        filled = _flood_from(flipped[index], int(corner_rows[0]), int(corner_columns[0]))
        count = np.zeros((rows, columns))
        for row, column in zip(*np.where(filled == -1)):
            target = count[row : row + mask_rows, column : column + mask_columns]
            target += placement[: target.shape[0], : target.shape[1]]
        counts[index] = count
        if slam:
            # SLAM casts the counts to uint8 before thresholding, so a count that is a multiple of 256 wraps
            # to 0 and drops its cell from the domain.
            binary = (np.flip(count, axis=0).astype(np.uint8) > 0).astype(np.uint8)
        else:
            binary = (np.flip(count, axis=0) > 0).astype(np.uint8)
        transform = Affine(step_x, 0.0, lon[0] - step_x / 2, 0.0, step_y, flipped_latitude[-1] - step_y / 2)
        geometries = [shape(geometry) for geometry, value in features.shapes(binary, mask=binary, transform=transform)
                      if value == 1]
        if not geometries:
            domains.append(SignificanceDomain(significance_level=float(level), geometry=None, area_square_degrees=0.0,
                                              original_polygons=0))
            continue
        merged = shapely.unary_union(geometries)
        distance = max(abs(step_x), abs(step_y)) * 0.8
        smoothed = merged.buffer(distance).buffer(-distance)

        def fill_holes(geometry: Any) -> Any:
            if hasattr(geometry, "exterior"):
                return Polygon(geometry.exterior)
            return geometry

        if isinstance(smoothed, MultiPolygon):
            parts = [fill_holes(part) for part in smoothed.geoms]
            final = MultiPolygon(parts) if len(parts) > 1 else parts[0]
        else:
            final = fill_holes(smoothed)
        final = final.simplify(min(abs(step_x), abs(step_y)) * 0.25, preserve_topology=True)
        domains.append(SignificanceDomain(significance_level=float(level), geometry=final,
                                          area_square_degrees=float(final.area), original_polygons=len(geometries)))
    with np.errstate(invalid="ignore"):
        pass_count = np.flip(counts, axis=1)
        pass_count = np.where(pass_count > 0, pass_count, np.nan)
    connected_pass = -1 * np.flip(flipped, axis=1)
    return SignificanceTest(levels=gsls, l_location_pass=location_pass,
                            l_coefficient_of_variation_pass=variation_pass, l_skewness_pass=skewness_pass,
                            l_kurtosis_pass=kurtosis_pass, pass_flag=pass_flag, connected_pass=connected_pass,
                            pass_count=pass_count, domains=tuple(domains))


def domain_geojson(domains: Sequence[SimilarityDomain | SignificanceDomain], *,
                   metadata: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Return transposition domains as an RFC 7946 FeatureCollection, one feature per drawn domain.

    The collection carries the foreign members ``format`` (``stochastics.domain.transposition-domain``) and
    ``format_version`` (``1.0``), and ``metadata`` when given (``TranspositionDomainRun.metadata``: the
    behaviour, the bootstrap's random stream and the trials it set aside). Domains without a geometry (an
    empty SIM outline, a SIG level no anchor passed) are left out, as SLAM writes no file for them. Each
    feature's properties are SLAM's attribute names.

    Parameters
    ----------
    domains : sequence of SimilarityDomain or SignificanceDomain
        The domains, in the order to write.
    metadata : mapping, optional
        JSON-serializable run metadata, written as the ``metadata`` member.

    Returns
    -------
    dict
        The FeatureCollection, with coordinates as stored (binary64).

    Raises
    ------
    TypeError
        If an item is neither domain type, or ``metadata`` is not JSON-serializable.
    """
    shapely = _shapely()
    features = []
    for domain in domains:
        if not isinstance(domain, (SimilarityDomain, SignificanceDomain)):
            raise TypeError(f"domains must hold SimilarityDomain or SignificanceDomain values; got "
                            f"{type(domain).__name__}.")
        if domain.geometry is None or domain.geometry.is_empty:
            continue
        features.append({"type": "Feature", "properties": domain.properties,
                         "geometry": shapely.geometry.mapping(domain.geometry)})
    document: dict[str, Any] = {"type": "FeatureCollection", "format": TRANSPOSITION_DOMAIN_FORMAT,
                                "format_version": TRANSPOSITION_DOMAIN_VERSION}
    if metadata is not None:
        document["metadata"] = dict(metadata)
    document["features"] = features
    return json.loads(json.dumps(document))


def write_domain_geojson(path: str | Path, domains: Sequence[SimilarityDomain | SignificanceDomain], *,
                         metadata: Mapping[str, Any] | None = None) -> Path:
    """Write transposition domains as a GeoJSON file (``domain_geojson``), UTF-8 with LF newlines on every platform.

    Parameters
    ----------
    path : str or pathlib.Path
        The destination; its directory is created when missing.
    domains : sequence of SimilarityDomain or SignificanceDomain
        The domains.
    metadata : mapping, optional
        JSON-serializable run metadata (``TranspositionDomainRun.metadata``).

    Returns
    -------
    pathlib.Path
        ``path``.

    Raises
    ------
    TypeError
        If an item is neither domain type, or ``metadata`` is not JSON-serializable.
    OSError
        If the file cannot be written.
    """
    destination = Path(path)
    document = domain_geojson(domains, metadata=metadata)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(document, separators=(",", ":")) + "\n", encoding="utf-8", newline="\n")
    return destination
