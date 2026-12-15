"""Average Atlas 14 point tables over a watershed with exact mask weights.

The watershed boundary is rasterized on a geographic (degree) grid through the
exact polygon rasterizer (``geometry.rasterize``), each covered cell's center is fetched as an
Atlas 14 point, and the per-cell area fractions — corrected by the cosine of
the center latitude, since degree cells shrink east-west toward the poles (a
documented screening approximation that avoids any projection dependency) —
weight the mean AND both published 90 percent bound curves identically.
Averaging the bounds with the mean's weights is itself a screening
approximation: the average of bounds is not the bounds of the average. The
result records its full sampling provenance: the cell size, every sampled
center, the weight vector and its fingerprint, and the source dataset vintages
of every sampled cell. Boundary coordinates must be longitude/latitude degrees;
coordinates outside those ranges are refused before any rasterization.
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Mapping, Sequence

import numpy as np

from stochastics.frequency.atlas14 import PointDdfTable
from stochastics.geometry.grid import Grid
from stochastics.geometry.polygon import Polygon, Ring
from stochastics.geometry.rasterize import _rasterize

__all__ = [
    "ArealDdfTable",
    "SamplingCells",
    "areal_average",
    "read_crs84_rings",
    "sampling_cells",
]

_ACCEPTED_CRS_NAMES = ("urn:ogc:def:crs:OGC:1.3:CRS84", "CRS84", "EPSG:4326",
                       "urn:ogc:def:crs:EPSG::4326")
"""GeoJSON crs member spellings accepted as longitude/latitude degrees."""

_VINTAGE_SEPARATOR = "; "
"""Separator joining the distinct values a dataset entry takes across the sampled cells."""


@dataclass(frozen=True)
class ArealDdfTable:
    """An areal-averaged depth-duration-frequency table with bounds and provenance.

    Parameters
    ----------
    durations_hours : tuple of float
        The published durations in hours, ascending.
    aeps : tuple of float
        The published annual exceedance probabilities, descending.
    mean : numpy.ndarray
        Weighted-mean depths, shape ``(durations, aeps)``.
    lower : numpy.ndarray
        Weighted lower 90 percent bounds, same shape and weights as ``mean``.
    upper : numpy.ndarray
        Weighted upper 90 percent bounds, same shape and weights as ``mean``.
    units : str
        The depth units of the point tables.
    series : str
        The time-series basis of the point tables.
    cell_size_degrees : float
        The sampling grid's cell size in degrees.
    cell_latitudes : tuple of float
        Sampled cell-center latitudes, in weight order.
    cell_longitudes : tuple of float
        Sampled cell-center longitudes, in weight order.
    weights : tuple of float
        The normalized cosine-corrected area weights, in cell order.
    weight_fingerprint : str
        SHA-256 of the weight vector, as the table artifact's provenance: the
        ASCII bytes of a whitespace-free JSON array of the weights in cell
        order, each a string formatted by ``"%.17g"`` (contracts Section 15.2).
    dataset : Mapping[str, str]
        The source dataset metadata of every sampled point (volume and version,
        project area, time-series type, data type), keys sorted: each entry
        holds the distinct values the sampled cells carry, sorted and joined
        with ``"; "``, so a boundary inside one Atlas 14 volume records that
        volume's values unchanged and one straddling two volumes names both.
    """

    durations_hours: tuple[float, ...]
    aeps: tuple[float, ...]
    mean: np.ndarray
    lower: np.ndarray
    upper: np.ndarray
    units: str
    series: str
    cell_size_degrees: float
    cell_latitudes: tuple[float, ...]
    cell_longitudes: tuple[float, ...]
    weights: tuple[float, ...]
    weight_fingerprint: str
    dataset: Mapping[str, str]


def read_crs84_rings(path: Path | str) -> list[tuple[np.ndarray, np.ndarray]]:
    """Read a longitude/latitude GeoJSON polygon's rings without reprojection.

    Parameters
    ----------
    path : Path or str
        A GeoJSON file whose first feature is a Polygon or MultiPolygon in
        CRS84/EPSG:4326 (the staged watershed-boundary files' convention).

    Returns
    -------
    list of tuple
        One ``(x, y)`` coordinate-array pair per ring, closing vertices
        dropped, ready for the winding-signed ``geometry.Polygon``. Each
        ring is oriented by its GeoJSON role, exteriors counter-clockwise and
        holes clockwise, whatever winding the file uses, so a clockwise part of
        a multi-part boundary is never subtracted.

    Raises
    ------
    ValueError
        When the file declares a projected coordinate reference system (use
        the reprojecting readers in ``stochastics.catalog.readers`` first), or holds
        no polygon feature.
    """
    document = json.loads(Path(path).read_text(encoding="utf-8"))
    crs = document.get("crs")
    if crs is not None:
        name = str(crs.get("properties", {}).get("name", ""))
        if name and name not in _ACCEPTED_CRS_NAMES:
            raise ValueError(f"{path} declares CRS {name!r}; reproject to longitude/latitude "
                             "first (see the readers in stochastics.catalog.readers)")
    features = document.get("features") or [document]
    geometry = features[0].get("geometry", features[0])
    kind = geometry.get("type")
    if kind == "Polygon":
        polygons = [geometry["coordinates"]]
    elif kind == "MultiPolygon":
        polygons = geometry["coordinates"]
    else:
        raise ValueError(f"{path} holds a {kind!r} feature; a Polygon or MultiPolygon is required")
    rings: list[tuple[np.ndarray, np.ndarray]] = []
    for polygon in polygons:
        for position, ring in enumerate(polygon):
            coordinates = np.asarray(ring, dtype=np.float64)
            if len(coordinates) > 1 and np.array_equal(coordinates[0], coordinates[-1]):
                coordinates = coordinates[:-1]
            # RFC 7946 asks for counter-clockwise exteriors and clockwise holes, but writers differ;
            # the ring's role, not its winding, says which region it bounds.
            if (position == 0) != (_signed_area(coordinates) > 0.0):
                coordinates = coordinates[::-1]
            rings.append((coordinates[:, 0].copy(), coordinates[:, 1].copy()))
    return rings


def _signed_area(coordinates: np.ndarray) -> float:
    """Return a ring's shoelace area, positive when it winds counter-clockwise.

    Parameters
    ----------
    coordinates : numpy.ndarray
        The ring's vertices, one ``(x, y)`` row each, without the closing vertex.

    Returns
    -------
    float
        The signed area in squared coordinate units.
    """
    xs, ys = coordinates[:, 0], coordinates[:, 1]
    return 0.5 * float(np.sum(xs * np.roll(ys, -1) - np.roll(xs, -1) * ys))


@dataclass(frozen=True)
class SamplingCells:
    """The sampling cells a boundary covers, with their weights, planned before any fetch.

    Parameters
    ----------
    latitudes : tuple of float
        Cell-center latitudes in degrees, in the rasterizer's row-major order (south row first).
    longitudes : tuple of float
        Cell-center longitudes in degrees, in the same order.
    fractions : tuple of float
        The rasterizer's exact covered fraction of each cell, in (0, 1] up to
        rounding: a fully covered cell can read slightly above 1 because the
        cell area in degrees is not exactly representable.
    weights : tuple of float
        The normalized cosine-corrected area weights, summing to 1.
    coverage : tuple of float
        The share of each cell inside the boundary, in (0, 1]: the exact fraction
        clipped at 1. It is not scaled to the best-covered cell, so a boundary with no
        fully covered cell reads below 1 everywhere.
    weight_fingerprint : str
        SHA-256 of the weight vector, by the recipe ``ArealDdfTable.weight_fingerprint`` documents.
    """

    latitudes: tuple[float, ...]
    longitudes: tuple[float, ...]
    fractions: tuple[float, ...]
    weights: tuple[float, ...]
    coverage: tuple[float, ...]
    weight_fingerprint: str


def sampling_cells(boundary: Path | str | Sequence[tuple[np.ndarray, np.ndarray]], *,
                   cell_size_degrees: float = 0.05) -> SamplingCells:
    """Plan the Atlas 14 sampling cells a boundary covers, without fetching.

    Parameters
    ----------
    boundary : Path, str, or sequence of ring pairs
        The watershed boundary, read as ``areal_average`` reads it.
    cell_size_degrees : float, optional
        The sampling grid's cell size in degrees (default 0.05).

    Returns
    -------
    SamplingCells
        The covered cells with their exact fractions, normalized weights, coverage
        (each cell's share inside the boundary) and weight fingerprint.

    Raises
    ------
    ValueError
        When the cell size is not positive and finite, a coordinate is not a finite
        longitude/latitude, or the boundary covers no cell.

    Examples
    --------
    >>> cells = sampling_cells("gis/watershed-boundary.geojson")  # doctest: +SKIP
    >>> len(cells.weights)  # doctest: +SKIP
    153
    """
    if not cell_size_degrees > 0.0 or not math.isfinite(cell_size_degrees):
        raise ValueError(f"cell_size_degrees must be positive and finite, not {cell_size_degrees!r}")
    rings = (read_crs84_rings(boundary) if isinstance(boundary, (str, Path))
             else [(np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64))
                   for x, y in boundary])
    xs = np.concatenate([ring[0] for ring in rings])
    ys = np.concatenate([ring[1] for ring in rings])
    _check_degree_coordinates(xs, ys)

    polygon = Polygon([Ring(x, y) for x, y in rings])
    origin_x = math.floor(float(xs.min()) / cell_size_degrees - 1.0) * cell_size_degrees
    origin_y = math.floor(float(ys.min()) / cell_size_degrees - 1.0) * cell_size_degrees
    columns = int(math.ceil((float(xs.max()) - origin_x) / cell_size_degrees)) + 2
    rows = int(math.ceil((float(ys.max()) - origin_y) / cell_size_degrees)) + 2
    grid = Grid(origin_x, origin_y, cell_size_degrees, cell_size_degrees, rows, columns, "CRS84")
    # Cell-local clipped areas: a cell wholly inside the boundary weighs exactly 1 (shoelace sums on absolute
    # degree coordinates miss that by about 1e-8 of a cell).
    mask = _rasterize(polygon, grid, cell_local=True)
    indices = np.asarray(mask.cell_indices, dtype=np.int64)
    fractions = np.asarray(mask.weights, dtype=np.float64)
    if len(indices) == 0:
        raise ValueError("the boundary covers no sampling cell; check the ring winding "
                         "(the rasterizer is winding-signed: counter-clockwise exteriors, "
                         "clockwise holes)")

    cell_rows = indices // columns
    cell_columns = indices % columns
    latitudes = origin_y + (cell_rows + 0.5) * cell_size_degrees
    longitudes = origin_x + (cell_columns + 0.5) * cell_size_degrees
    # The C runtime's cosine, element by element: NumPy dispatches its vectorized cosine by CPU (Intel's
    # SVML on AVX-512 processors), which can move these weights by an ulp between machines; math.cos
    # calls the platform C library and gives the same weights on every machine of one platform.
    cosines = np.fromiter((math.cos(math.radians(float(latitude))) for latitude in latitudes), dtype=np.float64,
                          count=len(latitudes))
    corrected = fractions * cosines
    weights = corrected / corrected.sum()
    # The share of each cell inside the boundary: the exact fraction, clipped at 1 because a
    # full cell can read slightly above 1 (the cell area in degrees is not exactly representable).
    coverage = np.minimum(fractions, 1.0)
    return SamplingCells(
        latitudes=tuple(float(v) for v in latitudes), longitudes=tuple(float(v) for v in longitudes),
        fractions=tuple(float(v) for v in fractions), weights=tuple(float(w) for w in weights),
        coverage=tuple(float(c) for c in coverage), weight_fingerprint=_weight_fingerprint(weights))


def _weight_fingerprint(weights: Sequence[float]) -> str:
    """Return the SHA-256 of a weight vector by the documented recipe (contracts Section 15.2).

    Parameters
    ----------
    weights : sequence of float
        The normalized weights, in cell order.

    Returns
    -------
    str
        The lowercase hexadecimal digest of the whitespace-free JSON array of ``"%.17g"`` strings.
    """
    return hashlib.sha256(
        json.dumps([format(w, ".17g") for w in weights], separators=(",", ":")).encode("ascii")
    ).hexdigest()


def areal_average(boundary: Path | str | Sequence[tuple[np.ndarray, np.ndarray]],
                  fetch: Callable[[float, float], PointDdfTable], *,
                  cell_size_degrees: float = 0.05,
                  progress: Callable[[int, int], None] | None = None) -> ArealDdfTable:
    """Average Atlas 14 point tables over a watershed with exact mask weights.

    Parameters
    ----------
    boundary : Path, str, or sequence of ring pairs
        The watershed boundary: a CRS84 GeoJSON path (read through
        ``read_crs84_rings``, which orients every ring by its role) or ring
        coordinate pairs in degrees, which must already wind exteriors
        counter-clockwise and holes clockwise.
    fetch : callable
        The point fetcher ``fetch(latitude, longitude) -> PointDdfTable`` —
        typically a wrapper over ``stochastics.frequency.fetch_point_table``
        carrying the cache and transport configuration.
    cell_size_degrees : float, optional
        The sampling grid's cell size in degrees (default 0.05, roughly five
        kilometers; the size is recorded in the provenance).
    progress : callable, optional
        ``progress(completed, total)``, called with ``(0, total)`` before the
        first fetch, then with ``(completed, total)`` after each cell. To cancel,
        let ``fetch`` raise; cells already fetched stay in the fetcher's cache.

    Returns
    -------
    ArealDdfTable
        The weighted mean and bound tables with full sampling provenance.

    Raises
    ------
    ValueError
        When the cell size is not positive, a boundary coordinate is not finite
        or lies outside the longitude/latitude ranges (x on [-180, 180], y on
        [-90, 90]; a projected boundary must be reprojected first), the
        boundary covers no cell, or a sampled point disagrees with the first
        point's duration or AEP axes (the offending cell is named).

    Examples
    --------
    >>> from stochastics.frequency import areal_average, fetch_point_table
    >>> table = areal_average("gis/watershed-boundary.geojson",
    ...                       lambda lat, lon: fetch_point_table(lat, lon))  # doctest: +SKIP
    >>> table.mean.shape == (len(table.durations_hours), len(table.aeps))  # doctest: +SKIP
    True
    """
    cells = sampling_cells(boundary, cell_size_degrees=cell_size_degrees)
    total = len(cells.weights)
    if progress is not None:
        progress(0, total)

    reference: PointDdfTable | None = None
    mean = lower = upper = None
    vintages: dict[str, set[str]] = {}
    for index, (latitude, longitude, weight) in enumerate(zip(cells.latitudes, cells.longitudes, cells.weights)):
        point = fetch(latitude, longitude)
        for key, value in point.metadata.items():
            vintages.setdefault(key, set()).add(str(value))
        if reference is None:
            reference = point
            shape = (len(point.durations_hours), len(point.aeps))
            mean = np.zeros(shape)
            lower = np.zeros(shape)
            upper = np.zeros(shape)
        elif (point.durations_hours != reference.durations_hours
              or point.aeps != reference.aeps):
            raise ValueError("sampled point at "
                             f"({latitude:.4f}, {longitude:.4f}) disagrees with "
                             "the first point's duration or AEP axes")
        mean += weight * np.asarray(point.mean)
        lower += weight * np.asarray(point.lower)
        upper += weight * np.asarray(point.upper)
        if progress is not None:
            progress(index + 1, total)

    assert reference is not None and mean is not None and lower is not None and upper is not None
    return ArealDdfTable(
        durations_hours=reference.durations_hours, aeps=reference.aeps,
        mean=mean, lower=lower, upper=upper,
        units=reference.units, series=reference.series,
        cell_size_degrees=cell_size_degrees,
        cell_latitudes=cells.latitudes,
        cell_longitudes=cells.longitudes,
        weights=cells.weights,
        weight_fingerprint=cells.weight_fingerprint,
        # Every sampled cell's vintage, in an order independent of the cell order.
        dataset={key: _VINTAGE_SEPARATOR.join(sorted(values)) for key, values in sorted(vintages.items())})


def _check_degree_coordinates(xs: np.ndarray, ys: np.ndarray) -> None:
    """Refuse boundary coordinates that are not finite longitude/latitude degrees.

    The sampling grid is sized by the boundary's extent in degrees, so projected
    coordinates (metres or feet) would ask the rasterizer for billions of cells.
    A projected boundary whose coordinates all happen to fall inside the degree
    ranges cannot be detected here.

    Parameters
    ----------
    xs : numpy.ndarray
        Every ring vertex's x coordinate (longitude).
    ys : numpy.ndarray
        Every ring vertex's y coordinate (latitude).

    Raises
    ------
    ValueError
        When a coordinate is not finite, or x leaves [-180, 180] or y leaves
        [-90, 90].
    """
    if not (np.all(np.isfinite(xs)) and np.all(np.isfinite(ys))):
        raise ValueError("the boundary coordinates must be finite longitude/latitude degrees; "
                         "a ring holds a NaN or infinite vertex")
    x_low, x_high, y_low, y_high = float(xs.min()), float(xs.max()), float(ys.min()), float(ys.max())
    if x_low < -180.0 or x_high > 180.0 or y_low < -90.0 or y_high > 90.0:
        raise ValueError("the boundary coordinates must be longitude/latitude degrees (x on [-180, 180], "
                         f"y on [-90, 90]); they span x [{x_low:.6g}, {x_high:.6g}] and y [{y_low:.6g}, "
                         f"{y_high:.6g}]. Reproject a projected boundary to longitude/latitude first (see "
                         "the readers in stochastics.catalog.readers)")
