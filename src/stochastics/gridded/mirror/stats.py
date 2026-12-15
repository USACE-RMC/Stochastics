"""Compute stormhub storm statistics from the chunk cache with exact integer window sums.

stormhub 0.5.0 describes the candidate windows of a storm catalog in ``storm-stats.csv``: one row
per window start with the smallest, mean, and largest precipitation depth over the watershed at the
watershed's best placement, in inches, and the centroid of the watershed moved to that placement.
This module computes those rows from a scan geometry and the chunk cache and writes them in
stormhub's layout.

stormhub does not score placements on the domain grid of a scan geometry. It polygonizes the union
of the watershed kernel's footprints at the valid ``stride-4`` placements into a valid
transposition region and clips every window to that region with GDAL's all-touched rule, so its
grid is the bounding window of the region, with the transform that rioxarray computes from that
window's own coordinates. ``statistics_grid`` rebuilds that grid, its region cells, and its
placements, and ``valid_transposition_region`` returns the region's polygon itself as GeoJSON. The window starts on a row and a column of the geometry's placement lattice, so its
placements lie on the geometry's ``stride-4`` lattice.

Every window ``(start, start + D h]`` is decoded ``store-declared``: a stored count ``k`` is
``k * 0.10000000149011612`` mm exactly in binary64, so the binary64 sums stormhub forms are exact
integer multiples of that scale factor while they stay below ``2**26`` mm. This module therefore
sums counts as integers, with missing values contributing zero, and takes kernel sums at every
placement from row-wise prefix sums gathered over the kernel's row runs. A placement is valid in a
window when every kernel cell holds at least one seen stamp that is not missing. The best
placement has the largest kernel sum, and equal sums go to the smallest column and then the
smallest row, the order in which stormhub visits placements. ``mean`` is the binary64 quotient of
the kernel sum in millimetres by the kernel's cell count ``|J|``, and ``min`` and ``max`` are the
smallest and largest cell sums at that placement; each is printed as
``round(mm * 0.03937007874015748, 2)``. The centroid is that of the kernel polygonized with
``rasterio.features.shapes`` on the statistics grid and moved with ``shapely.affinity.translate``
by the placement offset times the cell size, as stormhub moves it, so the coordinate texts match
stormhub's. Windows without a valid placement are omitted, as stormhub omits them.

``statistics_grid`` rebuilds the grid, ``compute_storm_stats`` computes the rows on worker threads,
one calendar year of window starts per task, ``write_storm_stats`` writes them, and
``run_storm_stats`` does both for a geometry file and reports the run. The module needs the
``geo`` extra in addition to the ``gridded`` extra.

Every result of a calendar year is an exact integer: window starts, kernel sums, placements, and
extreme cell sums. A run therefore keeps each completed year as a statistics checkpoint in a work
directory named by ``storm_stats_id``, which hashes everything the year's integers depend on,
including the availability of every store that the windows read, and a rerun reuses the completed
years whose recorded inputs the cache still holds and computes only the others; the table written
from reused years is byte-identical to the table of an uninterrupted run. A run stops within one
stamp read of each running year when its cancel event is set, when a year fails, or when it is
interrupted, and keeps the years that completed. While it reads the stamps, a run also flags every
hourly value of the statistics region that reaches an hourly threshold, 10 in by default, and keeps
the flags in the checkpoints; ``stochastics.forcing.quality`` writes them beside the table.
Nothing is filtered.

The module implements Section 7.1, "Statistics table", Section 7.3, "Statistics checkpoints", and
Section 7.4, "Implausible hourly values of a statistics run", of the forcing contracts, with the
decode conventions of Section 2.1, the window convention of Section 2.2, and the
``stormhub-binary`` kernel of Section 2.6.
"""

from __future__ import annotations

import hashlib
import json
import math
import operator
import os
import re
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from dataclasses import dataclass
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np
import psutil

from stochastics._salts import STATS_ID_CONTRACT
from stochastics._kernels import gridded as _compiled
from stochastics.gridded._files import canonical_json_bytes, check_writable, is_sha256, same_path, write_atomically
from stochastics.catalog.blob import _add_note
from stochastics.gridded.cache import (
    ChunkCache,
    _input_entry_mismatch,
    _store_metadata_mismatch,
    input_entry_lines,
    inputs_fingerprint,
)
from stochastics.gridded.candidates import _checked_entries
from stochastics.gridded.conventions import FILL_VALUE, MM_TO_INCH, SCALE_FACTOR, SCALE_FACTOR_NUMERATOR
from stochastics.gridded.decode import DomainWindow
from stochastics.gridded.scan_geometry import ScanGeometry, read_geometry
from stochastics.gridded.quality import (
    DEFAULT_THRESHOLD_IN,
    StampFlag,
    _threshold,
    count_inches,
    count_threshold,
    stats_flags_path,
    write_stats_flags,
)
from stochastics.gridded.scan import (
    _PeakMemory,
    _starts,
    default_work_root,
    scan_chunk_keys,
    touched_store_years,
    uncached_objects,
)
from stochastics.gridded.stamps import StampReader, StoreCoordinates, read_store_coordinates

try:
    import rasterio.features
    import shapely.affinity
    import shapely.geometry
    from rasterio.transform import Affine
except ImportError as error:  # pragma: no cover - only without the geo extra
    raise ImportError('stochastics.gridded.mirror.stats needs rasterio and shapely; '
                      'install "hydrostochastics[geo]".') from error

__all__ = [
    "STATS_ALGORITHM_REVISION",
    "STATS_CHECKPOINT_CONTRACT",
    "STATS_CHECKPOINT_VERSION",
    "STORM_STATS_HEADER",
    "StatisticsGrid",
    "StormStatistics",
    "StormStatsCancelledError",
    "StormStatsReport",
    "completed_stats_years",
    "compute_storm_stats",
    "run_storm_stats",
    "statistics_grid",
    "storm_stats_id",
    "storm_stats_memory_estimate",
    "store_coordinates_sha256",
    "valid_transposition_region",
    "write_storm_stats",
]

STORM_STATS_HEADER = "storm_date,min,mean,max,x,y"
"""Header line of a stormhub storm statistics table, ``storm-stats.csv``."""

# Stable file-format identifier (contracts Section 0.1).
STATS_CHECKPOINT_CONTRACT = "stochastics.forcing.stats-checkpoint"
"""Contract identifier of statistics checkpoints and statistics run identifiers."""

STATS_CHECKPOINT_VERSION = "1.0"
"""Contract version of the statistics checkpoints this module writes; its reader accepts major version 1."""

STATS_ALGORITHM_REVISION = 1
"""Revision of the rules that compute a year's integers, hashed into every statistics run identifier. It increases
whenever a change to those rules, such as window scoring, placement ties, or flagging, could change a year's
checkpoint, so checkpoints computed under earlier rules are never reused."""

_CHECKPOINT_RENAME_BUDGET_SECONDS = 5.0
"""Longest total wait for a refused rename of a year checkpoint over its destination: 7 attempts across 3.15 s."""
_STRIDE = 4
_EXACT_COUNT_LIMIT = (1 << 53) // SCALE_FACTOR_NUMERATOR
_MAX_DURATION_HOURS = _EXACT_COUNT_LIMIT // 32767
_INT32_MAX = int(np.iinfo(np.int32).max)
_ARCHIVE_TIME_CHUNK = 144
_ARCHIVE_CHUNK_VALUES = 144 * 128 * 256
_MAX_WORKERS = 8
_LINE_TERMINATORS = ("\n", "\r\n")
_SECONDS_PER_HOUR = 3600
_STARTS_DTYPE = np.dtype("datetime64[s]")
_INT16_MAX = 32767
_WAIT_SECONDS = 0.25
"""Longest wait of the calling thread between checks for completed years, so an interruption is noticed promptly."""
_YEARS_DIRECTORY = "years"
_YEAR_FILE = re.compile(r"([0-9]{4})\.json")
_HOUR_TEXT = re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}")
_WINDOW_COLUMNS = ("kernel_sum", "place_row", "place_col", "min_cell_sum", "max_cell_sum")
_FLAG_COLUMNS = ("flagged_cells", "max_count", "max_row", "max_col")


def _integer(value: object, name: str, minimum: int, maximum: int | None = None) -> int:
    """Return an integer that is not a boolean and lies in range, or raise ValueError naming it."""
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(f"{name} must be an integer; got {value!r}.")
    try:
        number = operator.index(value)
    except TypeError:
        raise ValueError(f"{name} must be an integer; got {value!r}.") from None
    if number < minimum or (maximum is not None and number > maximum):
        bounds = f"at least {minimum}" if maximum is None else f"in {minimum}..{maximum}"
        raise ValueError(f"{name} must be {bounds}; got {number}.")
    return number


def _line_terminator(value: object) -> str:
    """Return a line terminator that is LF or CRLF, or raise ValueError."""
    if value not in _LINE_TERMINATORS:
        raise ValueError(f"line_terminator must be '\\n' or '\\r\\n'; got {value!r}.")
    return str(value)


def _read_only(value: object, name: str, dtype: np.dtype, ndim: int) -> np.ndarray:
    """Return a read-only C-ordered copy of an array of exactly ``dtype`` and ``ndim``, or raise ValueError naming it."""
    array = np.asarray(value)
    if array.dtype != dtype or array.ndim != ndim:
        raise ValueError(f"{name} must be a {ndim}-dimensional {dtype} array; got {array.dtype} with shape {array.shape}.")
    copy = np.array(array, dtype=dtype, order="C", copy=True)
    copy.flags.writeable = False
    return copy


def _hour_texts(starts: np.ndarray) -> list[str]:
    """Return ``datetime64[s]`` starts written ``YYYY-MM-DDTHH``."""
    return np.datetime_as_string(starts, unit="h").tolist()


def _rioxarray_transform(longitude: np.ndarray, latitude: np.ndarray) -> Affine:
    """Return the transform that rioxarray's ``transform(recalc=True)`` computes from ascending grid coordinates.

    rioxarray composes ``Affine.translation(left, first) * Affine.scale(dx, dy)``, whose terms are
    exactly ``(dx, 0, left, 0, dy, first)``; building them directly gives the same values.
    """
    left, right = float(longitude[0]), float(longitude[-1])
    first, last = float(latitude[0]), float(latitude[-1])
    resolution_x = (right - left) / (longitude.size - 1)
    resolution_y = (last - first) / (latitude.size - 1)
    return Affine(resolution_x, 0.0, left - resolution_x / 2.0, 0.0, resolution_y, first - resolution_y / 2.0)


def _row_runs(mask: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return the row, first column, and one-past-last column of every run of consecutive True cells of a mask."""
    height, width = mask.shape
    padded = np.zeros((height, width + 2), dtype=np.int8)
    padded[:, 1:-1] = mask
    steps = np.diff(padded, axis=1)
    rows, starts = np.nonzero(steps == 1)
    _, stops = np.nonzero(steps == -1)
    return rows.astype(np.intp), starts.astype(np.intp), stops.astype(np.intp)


def _lattice_counts(region: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Return the number of region cells under the kernel at every placement whose row and column are multiples of 4."""
    rows, columns = region.shape
    height, width = mask.shape
    lattice_rows = (rows - height) // _STRIDE + 1
    lattice_columns = (columns - width) // _STRIDE + 1
    prefix = np.zeros((rows, columns + 1), dtype=np.int64)
    np.cumsum(region, axis=1, dtype=np.int64, out=prefix[:, 1:])
    counts = np.zeros((lattice_rows, lattice_columns), dtype=np.int64)
    row_span = _STRIDE * (lattice_rows - 1) + 1
    column_span = _STRIDE * (lattice_columns - 1) + 1
    for row, start, stop in zip(*(run.tolist() for run in _row_runs(mask))):
        rows_slice = slice(row, row + row_span, _STRIDE)
        counts += prefix[rows_slice, stop : stop + column_span : _STRIDE]
        counts -= prefix[rows_slice, start : start + column_span : _STRIDE]
    return counts


@dataclass(frozen=True, eq=False)
class StatisticsGrid:
    """The grid on which stormhub computes storm statistics: the bounding window of its valid transposition region.

    ``statistics_grid`` builds it from a scan geometry. Row ``r`` of this grid is row ``row0 + r``
    of the geometry's domain grid and latitude index ``lat_index0 + r``; column ``c`` is column
    ``col0 + c`` and longitude index ``lon_index0 + c``. Construction checks the fields and stores
    read-only copies of the arrays.

    Parameters
    ----------
    row0 : int
        Domain-grid row of this grid's row 0; not negative.
    col0 : int
        Domain-grid column of this grid's column 0; not negative.
    lat_index0 : int
        Latitude index of row 0; not negative.
    lon_index0 : int
        Longitude index of column 0; not negative.
    transform : tuple of float
        The affine transform ``(a, b, c, d, e, f)`` that rioxarray computes for this grid from its
        coordinates: ``a`` and ``e`` are the positive cell sizes in degrees of longitude and
        latitude, ``b`` and ``d`` are 0, and ``(c, f)`` is the corner of cell ``(0, 0)`` that
        lies half a cell before its coordinates.
    region : numpy.ndarray
        Boolean array of this grid's shape, True for each cell of the valid transposition region;
        at least two rows and two columns.
    home : tuple of int
        Row and column of the watershed kernel's home placement on this grid; not negative.
    placements : numpy.ndarray
        Int32 array of shape ``(n, 2)``, one ``(row, column)`` per placement whose row and column
        are multiples of 4 and whose every kernel cell lies in the region, ordered by column and
        then by row, the order in which stormhub visits them.

    Raises
    ------
    ValueError
        If a field does not have the stated type, shape, or range.
    """

    row0: int
    col0: int
    lat_index0: int
    lon_index0: int
    transform: tuple[float, float, float, float, float, float]
    region: np.ndarray
    home: tuple[int, int]
    placements: np.ndarray

    def __post_init__(self) -> None:
        """Validate the fields, store numbers as Python numbers, and keep read-only copies of the arrays."""
        for name in ("row0", "col0", "lat_index0", "lon_index0"):
            object.__setattr__(self, name, _integer(getattr(self, name), name, 0))
        try:
            transform = tuple(float(value) for value in self.transform)
        except (TypeError, ValueError):
            raise ValueError(f"transform must be six numbers (a, b, c, d, e, f); got {self.transform!r}.") from None
        if (len(transform) != 6 or not all(math.isfinite(value) for value in transform) or transform[1] != 0.0
                or transform[3] != 0.0 or not (transform[0] > 0.0 and transform[4] > 0.0)):
            raise ValueError(f"transform must be six finite numbers with positive cell sizes a and e and zero b and d; "
                             f"got {self.transform!r}.")
        object.__setattr__(self, "transform", transform)
        region = _read_only(self.region, "region", np.dtype(bool), 2)
        if region.shape[0] < 2 or region.shape[1] < 2:
            raise ValueError(f"region must have at least two rows and two columns; got shape {region.shape}.")
        object.__setattr__(self, "region", region)
        try:
            home = (_integer(self.home[0], "home row", 0), _integer(self.home[1], "home column", 0))
        except (TypeError, IndexError):
            raise ValueError(f"home must be a (row, column) pair; got {self.home!r}.") from None
        object.__setattr__(self, "home", home)
        placements = np.asarray(self.placements)
        if placements.dtype != np.int32 or placements.ndim != 2 or placements.shape[1] != 2:
            raise ValueError(f"placements must be an int32 array of shape (n, 2); got {placements.dtype} with shape "
                             f"{placements.shape}.")
        if np.any(placements < 0) or np.any(placements % _STRIDE):
            raise ValueError("placements must hold rows and columns that are non-negative multiples of 4.")
        object.__setattr__(self, "placements", _read_only(placements, "placements", np.dtype(np.int32), 2))

    @property
    def shape(self) -> tuple[int, int]:
        """Grid shape ``(rows, columns)``."""
        return (int(self.region.shape[0]), int(self.region.shape[1]))

    @property
    def window(self) -> DomainWindow:
        """Latitude and longitude index window of the grid, for reading the archive."""
        rows, columns = self.shape
        return DomainWindow(self.lat_index0, self.lat_index0 + rows, self.lon_index0, self.lon_index0 + columns)

    @property
    def placement_count(self) -> int:
        """Number of placements."""
        return int(self.placements.shape[0])


def _region_shape(geometry: ScanGeometry, coordinates: StoreCoordinates) -> tuple[Any, np.ndarray, np.ndarray,
                                                                            np.ndarray, np.ndarray]:
    """Return stormhub's region polygon (as ``rasterio.features.shapes`` yields it) and the inputs it came from.

    The one computation behind ``statistics_grid`` and ``valid_transposition_region``: the geometry's valid
    ``stride-4`` placements, the store coordinates checked against the domain grid, the union of the kernel's
    footprints, and its single polygon on the domain grid's transform. Returns the shape, the placement rows and
    columns, and the domain grid's latitudes and longitudes.
    """
    if not isinstance(geometry, ScanGeometry):
        raise ValueError(f"geometry must be a ScanGeometry; got {type(geometry).__name__}.")
    if not isinstance(coordinates, StoreCoordinates):
        raise ValueError(f"coordinates must be a StoreCoordinates; got {type(coordinates).__name__}.")
    grid, kernel = geometry.grid, geometry.binary
    height, width = kernel.shape
    rows, columns = np.nonzero(kernel.valid_stride4)
    if rows.size == 0:
        raise ValueError("The geometry has no valid stride-4 placement, so stormhub builds no valid transposition region.")
    all_latitudes, all_longitudes = coordinates.latitude, coordinates.longitude
    if (grid.lat_index0 + grid.rows > all_latitudes.size or grid.lon_index0 + grid.columns > all_longitudes.size
            or grid.rows < 2 or grid.columns < 2):
        raise ValueError(f"The {coordinates.year} store's coordinates do not cover the geometry's {grid.rows} by "
                         f"{grid.columns} domain grid at latitude index {grid.lat_index0} and longitude index "
                         f"{grid.lon_index0} with at least two rows and columns.")
    latitude = all_latitudes[grid.lat_index0 : grid.lat_index0 + grid.rows]
    longitude = all_longitudes[grid.lon_index0 : grid.lon_index0 + grid.columns]
    domain_transform = _rioxarray_transform(longitude, latitude)
    if ((float(latitude[0]), float(longitude[0])) != (grid.lat_first, grid.lon_first)
            or (domain_transform.a, domain_transform.e) != (grid.resolution_x, grid.resolution_y)):
        raise ValueError(f"The {coordinates.year} store's coordinates do not reproduce the geometry's domain grid: its "
                         f"first latitude and longitude or its resolutions differ.")
    union = np.zeros(grid.shape, dtype=bool)
    for row, column in zip(rows.tolist(), columns.tolist()):
        footprint = union[row : row + height, column : column + width]
        np.logical_or(footprint, kernel.mask, out=footprint)
    shapes = [shape for shape, _ in rasterio.features.shapes(union.astype(np.uint8), union, transform=domain_transform)]
    if len(shapes) != 1:
        raise ValueError(f"The kernel's footprints at the geometry's {rows.size} valid stride-4 placements form "
                         f"{len(shapes)} polygons; stormhub builds a valid transposition region only from one polygon.")
    return shapes[0], rows, columns, latitude, longitude


def valid_transposition_region(geometry: ScanGeometry, coordinates: StoreCoordinates) -> dict[str, Any]:
    """Return stormhub's valid transposition region of a scan geometry as a GeoJSON Polygon in longitude and latitude.

    The polygon ``statistics_grid`` builds and clips its statistics to, by the same steps: the union of the
    ``stormhub-binary`` kernel's footprints at the geometry's valid ``stride-4`` placements, polygonized with
    ``rasterio.features.shapes`` on the domain grid's transform (rioxarray's transform of the store's own
    coordinates), which must form exactly one polygon. stormhub publishes it as the catalog's valid transposition
    region (for example the STAC ``valid_transposition_region`` hydro domain).

    Parameters
    ----------
    geometry : stochastics.gridded.scan_geometry.ScanGeometry
        The scan geometry of the catalog.
    coordinates : stochastics.gridded.stamps.StoreCoordinates
        Coordinates of one AORC store, as ``read_store_coordinates`` reads them.

    Returns
    -------
    dict
        ``{"type": "Polygon", "coordinates": [...]}``: the exterior ring and any holes, each a list of
        ``[longitude, latitude]`` pairs of Python floats, exactly the vertices rasterio returns.

    Raises
    ------
    ValueError
        If an argument has the wrong type, the geometry has no valid ``stride-4`` placement, the store's
        coordinates do not cover or do not reproduce the domain grid, or the union forms more than one polygon.
    """
    shape = _region_shape(geometry, coordinates)[0]
    return {"type": "Polygon",
            "coordinates": [[[float(x), float(y)] for x, y in ring] for ring in shape["coordinates"]]}


def statistics_grid(geometry: ScanGeometry, coordinates: StoreCoordinates) -> StatisticsGrid:
    """Rebuild stormhub's statistics grid of a scan geometry: the valid transposition region and its window.

    stormhub 0.5.0 builds the valid transposition region of a catalog from the geometry's valid
    ``stride-4`` placements of the ``stormhub-binary`` kernel: it polygonizes the union of the
    kernel's footprints at those placements with ``rasterio.features.shapes`` on the domain
    grid's transform, and that union must form exactly one polygon. Each window of its statistics
    is label-sliced to the polygon's bounds and clipped to the polygon with rioxarray's
    ``clip(all_touched=True, drop=True)``. This function repeats those steps without reading
    precipitation:

    1. The union's bounding window is the grid. Label slicing of the polygon's bounds must select
       exactly that window of the coordinates.
    2. The transform is ``Affine.translation(lon[0] - dx / 2, lat[0] - dy / 2) * Affine.scale(dx, dy)``
       with ``dx = (lon[-1] - lon[0]) / (columns - 1)`` and ``dy = (lat[-1] - lat[0]) / (rows - 1)``
       over the grid's own coordinates, as rioxarray computes it. The domain grid's transform is
       computed the same way over the domain grid and must reproduce the geometry's resolutions.
    3. The region is GDAL's all-touched mask of the polygon on that transform, which must reach
       every edge of the grid, since the clip keeps the mask's data window.
    4. The placements are the rows and columns that are multiples of 4 at which every kernel cell
       lies in the region, ordered by column and then by row.

    The grid's first row and column are multiples of 4 on the domain grid, so every valid
    ``stride-4`` placement of the geometry is a placement of this grid. The kernel's home
    footprint must lie inside the grid, where stormhub rasterizes the watershed; the kernel is
    taken from the geometry, which assumes that the all-touched mask of the watershed is the same
    on the statistics grid's transform as on the domain grid's.

    Parameters
    ----------
    geometry : ScanGeometry
        The scan geometry.
    coordinates : StoreCoordinates
        Coordinates of an archive store; they supply the latitudes and longitudes of both grids.

    Returns
    -------
    StatisticsGrid
        The window, transform, region, home, and placements of the statistics grid.

    Raises
    ------
    ValueError
        If ``geometry`` or ``coordinates`` has the wrong type; the geometry has no valid
        ``stride-4`` placement; the coordinates do not cover the domain grid or do not reproduce
        its first coordinates and resolutions; the union forms more than one polygon; label
        slicing of the polygon's bounds selects another window; the window has fewer than two
        rows or two columns; the region does not reach every edge of the window; or the kernel's
        home footprint leaves the window.
    """
    shape, rows, columns, latitude, longitude = _region_shape(geometry, coordinates)
    grid, kernel = geometry.grid, geometry.binary
    height, width = kernel.shape
    all_latitudes, all_longitudes = coordinates.latitude, coordinates.longitude
    polygon = shapely.geometry.shape(shape)
    row0, col0 = int(rows.min()), int(columns.min())
    row1, col1 = int(rows.max()) + height, int(columns.max()) + width
    west, south, east, north = polygon.bounds
    selected = (int(np.searchsorted(all_latitudes, south, side="left")),
                int(np.searchsorted(all_latitudes, north, side="right")),
                int(np.searchsorted(all_longitudes, west, side="left")),
                int(np.searchsorted(all_longitudes, east, side="right")))
    expected = (grid.lat_index0 + row0, grid.lat_index0 + row1, grid.lon_index0 + col0, grid.lon_index0 + col1)
    if selected != expected:
        raise ValueError(f"Label slicing of the valid transposition region's bounds selects the index window {selected}, "
                         f"not the region's bounding window {expected}.")
    if row1 - row0 < 2 or col1 - col0 < 2:
        raise ValueError(f"The valid transposition region spans {row1 - row0} by {col1 - col0} cells; stormhub needs at "
                         "least two rows and two columns to compute its transform.")
    transform = _rioxarray_transform(longitude[col0:col1], latitude[row0:row1])
    region = rasterio.features.geometry_mask([polygon], out_shape=(row1 - row0, col1 - col0), transform=transform,
                                             all_touched=True, invert=True)
    if not (region[0].any() and region[-1].any() and region[:, 0].any() and region[:, -1].any()):
        raise ValueError("The all-touched mask of the valid transposition region does not reach every edge of its "
                         "bounding window.")
    home = (kernel.row0 - row0, kernel.col0 - col0)
    if home[0] < 0 or home[1] < 0 or home[0] + height > row1 - row0 or home[1] + width > col1 - col0:
        raise ValueError(f"The kernel's home footprint at domain-grid placement {kernel.home} leaves the statistics grid "
                         f"at rows {row0}..{row1 - 1} and columns {col0}..{col1 - 1}, where stormhub would clip it.")
    lattice_columns, lattice_rows = np.nonzero(_lattice_counts(region, kernel.mask).T == kernel.cell_count)
    placements = np.stack([lattice_rows * _STRIDE, lattice_columns * _STRIDE], axis=1).astype(np.int32)
    return StatisticsGrid(row0=row0, col0=col0, lat_index0=grid.lat_index0 + row0, lon_index0=grid.lon_index0 + col0,
                          transform=tuple(transform)[:6], region=region, home=home, placements=placements)


@dataclass(frozen=True, eq=False)
class StormStatistics:
    """The rows of a stormhub storm statistics table, with the placements and exact means behind them.

    ``compute_storm_stats`` returns them and ``write_storm_stats`` writes them. The printed values
    ``min_in``, ``mean_in``, and ``max_in`` are the results of Python ``round(value, 2)``, and
    writing ``repr`` of each value reproduces stormhub's text. Construction checks the fields and
    stores read-only copies of the arrays.

    Parameters
    ----------
    starts : numpy.ndarray
        ``datetime64[s]`` window starts of the rows, strictly ascending whole hours.
    min_in : numpy.ndarray
        Float64 printed smallest cell depth of each row, in inches; finite.
    mean_in : numpy.ndarray
        Float64 printed watershed mean of each row, in inches; finite.
    max_in : numpy.ndarray
        Float64 printed largest cell depth of each row, in inches; finite.
    x : numpy.ndarray
        Float64 longitude of the moved watershed centroid of each row, in degrees; finite.
    y : numpy.ndarray
        Float64 latitude of the moved watershed centroid of each row, in degrees; finite.
    place_row : numpy.ndarray
        Int32 domain-grid row of the best placement of each row; not negative.
    place_col : numpy.ndarray
        Int32 domain-grid column of the best placement of each row; not negative.
    mean_mm : numpy.ndarray
        Float64 watershed mean of each row in millimetres before conversion and rounding; finite.
    omitted : numpy.ndarray
        ``datetime64[s]`` starts of the windows that have no valid placement, strictly ascending
        whole hours that are not among ``starts``.
    placement_count : int
        Number of placements of the statistics grid; positive.
    inputs_fingerprint : str
        Inputs fingerprint of every cache object that the computation read, 64 lower-case
        hexadecimal characters.
    hourly_flags : tuple of StampFlag, default ()
        The stamps read with a statistics-region value that reaches ``threshold_in``, in
        strictly ascending stamp order. The flags describe the values; the rows hold them
        unchanged.
    threshold_in : float, default 10.0
        Hourly threshold of the flags, in inches; finite and positive.

    Raises
    ------
    ValueError
        If an array does not have the stated type or is not one-dimensional, the row arrays differ
        in length, starts are not strictly ascending whole hours, a value is not finite, a
        placement is negative, an omitted start is a row start, a scalar field is out of range, or
        the flags are not ``StampFlag`` rows in strictly ascending stamp order.
    """

    starts: np.ndarray
    min_in: np.ndarray
    mean_in: np.ndarray
    max_in: np.ndarray
    x: np.ndarray
    y: np.ndarray
    place_row: np.ndarray
    place_col: np.ndarray
    mean_mm: np.ndarray
    omitted: np.ndarray
    placement_count: int
    inputs_fingerprint: str
    hourly_flags: tuple[StampFlag, ...] = ()
    threshold_in: float = DEFAULT_THRESHOLD_IN

    def __post_init__(self) -> None:
        """Validate the fields and store read-only copies of the arrays."""
        for name in ("starts", "omitted"):
            starts = _read_only(getattr(self, name), name, _STARTS_DTYPE, 1)
            seconds = starts.astype(np.int64)
            if np.any(np.isnat(starts)) or np.any(seconds % _SECONDS_PER_HOUR) or np.any(np.diff(seconds) <= 0):
                raise ValueError(f"{name} must hold strictly ascending whole hours.")
            object.__setattr__(self, name, starts)
        size = self.starts.size
        for name, dtype in (("min_in", np.float64), ("mean_in", np.float64), ("max_in", np.float64), ("x", np.float64),
                            ("y", np.float64), ("place_row", np.int32), ("place_col", np.int32), ("mean_mm", np.float64)):
            values = _read_only(getattr(self, name), name, np.dtype(dtype), 1)
            if values.size != size:
                raise ValueError(f"{name} holds {values.size} values; starts holds {size}.")
            if (values.dtype.kind == "f" and not np.all(np.isfinite(values))) or (values.dtype.kind == "i"
                                                                                 and np.any(values < 0)):
                raise ValueError(f"{name} must hold finite values and no negative placement.")
            object.__setattr__(self, name, values)
        if np.intersect1d(self.starts, self.omitted).size:
            raise ValueError("omitted must not hold a start of a row.")
        object.__setattr__(self, "placement_count", _integer(self.placement_count, "placement_count", 1))
        if not is_sha256(self.inputs_fingerprint):
            raise ValueError(f"inputs_fingerprint must be 64 lower-case hexadecimal characters; "
                             f"got {self.inputs_fingerprint!r}.")
        flags = tuple(self.hourly_flags)
        if not all(isinstance(flag, StampFlag) for flag in flags):
            raise ValueError("hourly_flags must hold StampFlag rows.")
        if any(later.stamp <= earlier.stamp for earlier, later in zip(flags, flags[1:])):
            raise ValueError("hourly_flags must be in strictly ascending stamp order.")
        object.__setattr__(self, "hourly_flags", flags)
        object.__setattr__(self, "threshold_in", _threshold(self.threshold_in))

    @property
    def row_count(self) -> int:
        """Number of rows."""
        return int(self.starts.size)


@dataclass(frozen=True)
class StormStatsReport:
    """What a storm statistics run wrote and how the run went.

    The statistics file is the artifact; the counts and the inputs fingerprint describe what it
    holds and what was read, and the number of workers, the wall time, and the peak memory
    describe one run only.

    Parameters
    ----------
    output : pathlib.Path
        The statistics file written.
    rows : int
        Rows written, one per window with a valid placement.
    windows : int
        Window starts from the first start through the last start.
    omitted : tuple of str
        Starts, written ``YYYY-MM-DDTHH``, of the windows without a valid placement, ascending.
    placements : int
        Placements of the statistics grid.
    geometry_placements : int
        Valid ``stride-4`` placements that the scan geometry records.
    inputs_fingerprint : str
        Inputs fingerprint of every cache object that the run read.
    stats_id : str
        Identifier of the run's inputs, which names its work directory.
    work_dir : pathlib.Path
        The work directory holding the year checkpoints, ``<work_root>/<stats_id>``.
    years_computed : tuple of int
        Calendar years of window starts that this run computed, ascending.
    years_reused : tuple of int
        Calendar years whose checkpoints this run reused, ascending.
    threshold_in : float
        Hourly threshold of the flags, in inches.
    flags_output : pathlib.Path
        The flag report written, or the one that could not be written when ``flags_error`` is
        not None.
    flags_error : str or None
        None when the flag report was written; otherwise the message of the error that stopped
        its write after the statistics file was complete, such as ``"Access is denied"``.
        Rerunning with the same arguments reuses every year and writes both files again.
    flagged_stamps : int
        Stamps with at least one flagged value.
    flagged_values : int
        Flagged values over every flagged stamp.
    max_flagged_in : float or None
        Largest flagged value, in inches, or None when nothing is flagged.
    max_flagged_stamp : str or None
        Stamp of the largest flagged value, the earliest among equal values, written
        ``YYYY-MM-DDTHH``, or None when nothing is flagged.
    workers : int
        Number of worker threads.
    elapsed_seconds : float
        Wall time of the run, in seconds.
    peak_rss_bytes : int
        Peak resident memory of the process during the run, in bytes.
    """

    output: Path
    rows: int
    windows: int
    omitted: tuple[str, ...]
    placements: int
    geometry_placements: int
    inputs_fingerprint: str
    stats_id: str
    work_dir: Path
    years_computed: tuple[int, ...]
    years_reused: tuple[int, ...]
    threshold_in: float
    flags_output: Path
    flags_error: str | None
    flagged_stamps: int
    flagged_values: int
    max_flagged_in: float | None
    max_flagged_stamp: str | None
    workers: int
    elapsed_seconds: float
    peak_rss_bytes: int


class StormStatsCancelledError(RuntimeError):
    """Raised when a storm statistics computation stops before every calendar year is complete.

    A computation stops when its cancel event is set. Years that completed keep their
    checkpoints, and the message says how many are complete and where, so a rerun with the same
    arguments computes only the others.
    """


class _CheckpointRefusedError(ValueError):
    """Raised when a year's statistics checkpoint cannot be reused; its message names the file and what to do."""


def store_coordinates_sha256(coordinates: StoreCoordinates) -> str:
    """Return the SHA-256 of an archive store's coordinates, as a statistics run identifier records it.

    The digest covers every latitude of the store followed by every longitude, as little-endian
    binary64 values. A statistics grid is built from these coordinates, so they are part of the
    inputs that a statistics checkpoint depends on.

    Parameters
    ----------
    coordinates : StoreCoordinates
        Coordinates of an archive store.

    Returns
    -------
    str
        The digest, 64 lower-case hexadecimal characters.

    Raises
    ------
    ValueError
        If ``coordinates`` is not a ``StoreCoordinates``.
    """
    if not isinstance(coordinates, StoreCoordinates):
        raise ValueError(f"coordinates must be a StoreCoordinates; got {type(coordinates).__name__}.")
    digest = hashlib.sha256()
    digest.update(np.ascontiguousarray(coordinates.latitude, dtype="<f8").tobytes())
    digest.update(np.ascontiguousarray(coordinates.longitude, dtype="<f8").tobytes())
    return digest.hexdigest()


def _hour_text(hour: int) -> str:
    """Return an hour counted from 1970-01-01T00 as ``YYYY-MM-DDTHH:MM:SS``."""
    return str(np.datetime64(hour * _SECONDS_PER_HOUR, "s"))


def _store_texts(stores: Mapping[int, str | None]) -> dict[str, str]:
    """Return store availability as an identity records it: each four-digit year's ``.zmetadata`` SHA-256 or ``absent``."""
    return {f"{year:04d}": "absent" if digest is None else digest for year, digest in sorted(stores.items())}


def _identity(geometry_fingerprint: str, coordinates_sha256: str, stores: Mapping[int, str | None], duration: int,
              interval: int, first_hour: int, last_hour: int, threshold: float) -> dict[str, Any]:
    """Return the identity object of a statistics run, whose canonical JSON the run identifier hashes."""
    return {"contract": STATS_ID_CONTRACT, "version": STATS_CHECKPOINT_VERSION,
            "algorithm_revision": STATS_ALGORITHM_REVISION, "geometry_fingerprint": geometry_fingerprint,
            "store_coordinates_sha256": coordinates_sha256, "stores": _store_texts(stores), "duration_h": duration,
            "check_every_h": interval, "first_start": _hour_text(first_hour), "last_start": _hour_text(last_hour),
            "threshold_in": repr(threshold)}


def _identifier(identity: dict[str, Any]) -> str:
    """Return the lower-case hexadecimal SHA-256 of an identity object's canonical JSON."""
    return hashlib.sha256(canonical_json_bytes(identity)).hexdigest()


def storm_stats_id(geometry_fingerprint: str, coordinates_sha256: str, first_start: np.datetime64 | str,
                   last_start: np.datetime64 | str, *, stores: Mapping[int, str | None], duration_h: int = 72,
                   check_every_h: int = 24, threshold_in: float = DEFAULT_THRESHOLD_IN) -> str:
    """Return the identifier of a storm statistics run, which names its checkpoint work directory.

    The identifier is the lower-case hexadecimal SHA-256 of the canonical JSON, as Section 0 of
    the forcing contracts defines it, of an object with exactly the members ``contract``
    (``"stochastics.forcing.stats-checkpoint"``), ``version`` (``"1.0"``),
    ``algorithm_revision`` (``STATS_ALGORITHM_REVISION``, an integer), ``geometry_fingerprint``,
    ``store_coordinates_sha256``, ``stores`` (an object whose members are the four-digit store
    years that the windows read, each with the ``.zmetadata`` SHA-256 that the store
    availability snapshot records, or ``"absent"``), ``duration_h``, ``check_every_h``,
    ``first_start`` and ``last_start`` (the first and last window starts, written
    ``YYYY-MM-DDTHH:MM:SS``), and ``threshold_in`` (the threshold's shortest round-trip decimal,
    as text). Those inputs determine every integer of every calendar year, so runs with other
    inputs never share a directory.

    Parameters
    ----------
    geometry_fingerprint : str
        Fingerprint of the scan geometry, 64 lower-case hexadecimal characters.
    coordinates_sha256 : str
        ``store_coordinates_sha256`` of the store whose coordinates build the statistics grid.
    first_start : numpy.datetime64 or str
        First window start, a whole hour, as ``compute_storm_stats`` reads it.
    last_start : numpy.datetime64 or str
        Last window start: ``first_start`` plus a whole multiple of ``check_every_h`` hours.
    stores : collections.abc.Mapping
        Every store year that the windows read, as
        ``stochastics.gridded.scan.touched_store_years(first_start, last_start, duration_h)``
        lists them, mapped to its ``zmetadata_sha256`` in the store availability snapshot, or to
        None for a store the snapshot records absent.
    duration_h : int, default 72
        Window duration in hours, from 1 to 20480.
    check_every_h : int, default 24
        Hours between consecutive window starts; positive.
    threshold_in : float, default 10.0
        Hourly threshold of the flags, in inches; finite and positive.

    Returns
    -------
    str
        The identifier.

    Raises
    ------
    ValueError
        If a digest is not 64 lower-case hexadecimal characters, a start is invalid or is not
        ``first_start`` plus a whole multiple of ``check_every_h`` hours, ``stores`` does not
        map exactly the store years that the windows read to digests or None, or a number is
        out of range.
    """
    for name, value in (("geometry_fingerprint", geometry_fingerprint), ("coordinates_sha256", coordinates_sha256)):
        if not is_sha256(value):
            raise ValueError(f"{name} must be 64 lower-case hexadecimal characters; got {value!r}.")
    first, last = _starts(first_start, last_start)
    duration = _integer(duration_h, "duration_h", 1, _MAX_DURATION_HOURS)
    interval = _integer(check_every_h, "check_every_h", 1)
    first_hour = int(first.astype(np.int64)) // _SECONDS_PER_HOUR
    last_hour = int(last.astype(np.int64)) // _SECONDS_PER_HOUR
    if (last_hour - first_hour) % interval:
        raise ValueError(f"last_start {last} is not first_start {first} plus a whole multiple of {interval} hours.")
    if not isinstance(stores, Mapping):
        raise ValueError(f"stores must map store years to .zmetadata digests or None; got {stores!r}.")
    checked = {_integer(year, "A store year", 1000, 9999): digest for year, digest in stores.items()}
    expected = touched_store_years(first, last, duration)
    if sorted(checked) != expected:
        raise ValueError(f"stores must list exactly the store years {expected} that the windows read; got "
                         f"{sorted(checked)}.")
    for year, digest in checked.items():
        if digest is not None and not is_sha256(digest):
            raise ValueError(f"The .zmetadata digest of the {year} store must be 64 lower-case hexadecimal characters "
                             f"or None; got {digest!r}.")
    return _identifier(_identity(geometry_fingerprint, coordinates_sha256, checked, duration, interval, first_hour,
                                 last_hour, _threshold(threshold_in)))


def completed_stats_years(work_dir: str | os.PathLike[str]) -> frozenset[int]:
    """Return the calendar years whose statistics checkpoints exist in a work directory.

    A year is complete when ``years/<year>.json`` exists; it is written atomically, so a file of
    that name is never a partly written checkpoint, and a leftover ``years/<year>.json.<token>.partial``
    is ignored. The files are not read, so a complete year can still be refused when a run
    loads it.

    Parameters
    ----------
    work_dir : str or os.PathLike
        The run's work directory, ``<work_root>/<stats_id>``.

    Returns
    -------
    frozenset of int
        The complete years; empty when the directory does not exist.
    """
    directory = Path(work_dir) / _YEARS_DIRECTORY
    if not directory.is_dir():
        return frozenset()
    return frozenset(int(match.group(1)) for entry in directory.iterdir()
                     if (match := _YEAR_FILE.fullmatch(entry.name)) is not None and entry.is_file())


class _PlacementSums:
    """Kernel sums at every statistics placement, gathered from the row-wise prefix sums of a window.

    Every operation is integer addition or subtraction, so the sums are exact modulo the width of the
    prefix type; int32 prefix sums give exact kernel sums whenever ``|J|`` times the largest cell
    magnitude stays below ``2**31``, and int64 prefix sums are used otherwise.
    """

    def __init__(self, statistics: StatisticsGrid, mask: np.ndarray) -> None:
        run_rows, run_starts, run_stops = _row_runs(mask)
        stride = statistics.shape[1] + 1
        base = statistics.placements[:, 0].astype(np.intp) * stride + statistics.placements[:, 1].astype(np.intp)
        self.plus = base[None, :] + (run_rows * stride + run_stops)[:, None]
        self.minus = base[None, :] + (run_rows * stride + run_starts)[:, None]
        self.count = int(base.size)

    def buffer(self, dtype: type) -> np.ndarray:
        """Return a thread's buffer of one integer type for the kernel sums."""
        return np.empty(self.count, dtype=dtype)

    def sums(self, prefix: np.ndarray, out: np.ndarray) -> np.ndarray:
        """Fill ``out`` with the kernel sums of the window whose row-wise prefix sums are ``prefix`` and return it."""
        # One compiled pass per placement over its runs; integer sums do not depend on the order, so
        # this equals the chunked gathers and reductions it replaces without their temporaries.
        _compiled.placement_run_sums(prefix.reshape(-1), self.plus, self.minus, out)
        return out


class _Centroids:
    """Centroids of the polygonized kernel moved to placements as stormhub moves it, computed once per placement."""

    def __init__(self, statistics: StatisticsGrid, mask: np.ndarray) -> None:
        height, width = mask.shape
        home_row, home_col = statistics.home
        full = np.zeros(statistics.shape, dtype=bool)
        full[home_row : home_row + height, home_col : home_col + width] = mask
        transform = Affine(*statistics.transform)
        shapes = [shape for shape, _ in rasterio.features.shapes(full.astype(np.uint8), full, transform=transform)]
        if len(shapes) != 1:
            raise ValueError(f"The stormhub-binary kernel forms {len(shapes)} polygons; stormhub places a watershed "
                             "only when its mask forms one polygon.")
        self._polygon = shapely.geometry.shape(shapes[0])
        self._cell = (transform.a, transform.e)
        self._home = (home_row, home_col)
        self._points: dict[tuple[int, int], tuple[float, float]] = {}

    def __call__(self, row: int, column: int) -> tuple[float, float]:
        """Return the centroid ``(x, y)`` of the kernel moved to a placement of the statistics grid."""
        key = (row, column)
        point = self._points.get(key)
        if point is None:
            shift = (float((column - self._home[1]) * self._cell[0]), float((row - self._home[0]) * self._cell[1]))
            centroid = shapely.affinity.translate(self._polygon, *shift).centroid
            point = self._points[key] = (float(centroid.x), float(centroid.y))
        return point


@dataclass(frozen=True)
class _YearWindows:
    """The windows of one calendar year of starts: ``(start hour, kernel sum, row, column, min sum, max sum)``.

    Rows and columns are those of the statistics grid. ``flags`` holds
    ``(stamp hour, flagged cells, largest count, domain-grid row, domain-grid column)`` for each stamp that the year read
    with a flagged value, in ascending stamp order.
    """

    windows: list[tuple[int, int, int, int, int, int]]
    omitted: list[int]
    inputs: frozenset[tuple[int, str, str]]
    flags: list[tuple[int, int, int, int, int]]


def _block_plan(duration: int, interval: int) -> tuple[int, int, int, int]:
    """Return the stamps per block, the hours between block openings, the blocks per window, and the blocks per start."""
    if interval >= duration:
        return duration, interval, 1, 1
    length = math.gcd(interval, duration)
    return length, length, duration // length, interval // length


def _check_stop(stop: Callable[[], bool]) -> None:
    """Raise StormStatsCancelledError when the computation has been asked to stop."""
    if stop():
        raise StormStatsCancelledError("The storm statistics computation was cancelled.")


def _year_windows(cache: ChunkCache, statistics: StatisticsGrid, placement_sums: _PlacementSums, mask: np.ndarray,
                  starts_h: np.ndarray, duration: int, interval: int, count_limit: int = _INT16_MAX + 1,
                  stop: Callable[[], bool] = lambda: False, store_years: Sequence[int] | None = None) -> _YearWindows:
    """Compute the best placement, kernel sum, and extreme cell sums of each window of one calendar year of starts.

    ``stop`` is checked before every stamp read and every window scored, and the year raises
    StormStatsCancelledError as soon as it returns True. A stamp value of a region cell that is at least ``count_limit``
    is flagged. The stamp reader holds only the stores of ``store_years``, or every store of the snapshot when it is
    None.
    """
    _check_stop(stop)
    rows, columns = statistics.shape
    height, width = mask.shape
    cell_count = int(np.count_nonzero(mask))
    length, step, per_window, stride = _block_plan(duration, interval)
    reader = StampReader(cache, statistics.window, block_cache_size=1, years=store_years)
    flagged = np.empty((rows, columns), dtype=bool)
    flags: list[tuple[int, int, int, int, int]] = []
    ring_sums = np.zeros((per_window, rows, columns), dtype=np.int32)
    ring_seen = np.zeros((per_window, rows, columns), dtype=np.int16)
    window_sums = np.zeros((rows, columns), dtype=np.int32)
    window_seen = np.zeros((rows, columns), dtype=np.int16)
    fills = np.zeros((rows, columns), dtype=np.uint8 if length <= np.iinfo(np.uint8).max else np.uint16)
    is_fill = np.empty((rows, columns), dtype=bool)
    correction = np.empty((rows, columns), dtype=np.int32)
    unusable = np.empty((rows, columns), dtype=bool)
    prefixes: dict[type, np.ndarray] = {}
    buffers: dict[type, np.ndarray] = {}
    first = int(starts_h[0])
    windows: list[tuple[int, int, int, int, int, int]] = []
    omitted: list[int] = []
    for block in range(int(starts_h.size - 1) * stride + per_window):
        slot = block % per_window
        block_sums, block_seen = ring_sums[slot], ring_seen[slot]
        if block >= per_window:
            np.subtract(window_sums, block_sums, out=window_sums)
            np.subtract(window_seen, block_seen, out=window_seen)
        block_sums.fill(0)
        seen, filled = 0, False
        opening = first + block * step
        for hour in range(opening + 1, opening + length + 1):
            _check_stop(stop)
            frame = reader.frame(np.datetime64(hour * _SECONDS_PER_HOUR, "s"))
            if frame is None:
                continue
            seen += 1
            # One pass adds the frame and finds its extremes, which the flag and fill tests read.
            frame_min, frame_max = _compiled.add_frame(block_sums, frame)
            if count_limit <= _INT16_MAX and int(frame_max) >= count_limit:
                np.greater_equal(frame, count_limit, out=flagged)
                np.logical_and(flagged, statistics.region, out=flagged)
                cells = int(np.count_nonzero(flagged))
                if cells:
                    position = int(np.argmax(np.where(flagged, frame, np.int16(FILL_VALUE))))
                    row, column = divmod(position, columns)
                    flags.append((hour, cells, int(frame.reshape(-1)[position]), statistics.row0 + row,
                                  statistics.col0 + column))
            if int(frame_min) <= FILL_VALUE:
                if not filled:
                    fills.fill(0)
                    filled = True
                np.equal(frame, FILL_VALUE, out=is_fill)
                np.add(fills, is_fill.view(np.uint8), out=fills)
        if filled:
            np.multiply(fills, np.int32(-FILL_VALUE), out=correction)
            np.add(block_sums, correction, out=block_sums)
            np.subtract(np.int16(seen), fills, out=block_seen, casting="unsafe")
        else:
            block_seen.fill(seen)
        np.add(window_sums, block_sums, out=window_sums)
        np.add(window_seen, block_seen, out=window_seen)
        offset = block + 1 - per_window
        if offset < 0 or offset % stride:
            continue
        _check_stop(stop)
        start_hour = first + (offset // stride) * interval
        lowest, highest = int(window_sums.min()), int(window_sums.max())
        dtype = np.int32 if max(highest, -lowest) * cell_count <= _INT32_MAX else np.int64
        if dtype not in prefixes:
            prefixes[dtype] = np.zeros((rows, columns + 1), dtype=dtype)
            buffers[dtype] = placement_sums.buffer(dtype)
        prefix = prefixes[dtype]
        sums = buffers[dtype]
        np.cumsum(window_sums, axis=1, dtype=dtype, out=prefix[:, 1:])
        candidates = placement_sums.sums(prefix, sums)
        valid = None
        np.equal(window_seen, 0, out=unusable)
        np.logical_and(unusable, statistics.region, out=unusable)
        if unusable.any():
            np.cumsum(unusable, axis=1, dtype=dtype, out=prefix[:, 1:])
            valid = placement_sums.sums(prefix, np.empty_like(sums)) == 0
            if not valid.any():
                omitted.append(start_hour)
                continue
            candidates = np.where(valid, candidates, np.iinfo(dtype).min)
        best = int(np.argmax(candidates))
        total = int(candidates[best])
        bound = total
        if lowest < 0:
            np.cumsum(np.abs(window_sums), axis=1, dtype=dtype, out=prefix[:, 1:])
            magnitudes = placement_sums.sums(prefix, np.empty_like(sums))
            bound = int(magnitudes.max() if valid is None else magnitudes[valid].max())
        if bound > _EXACT_COUNT_LIMIT:
            date = _hour_texts(np.array([start_hour * _SECONDS_PER_HOUR], dtype=_STARTS_DTYPE))[0]
            raise ValueError(f"The window starting {date} reaches a kernel sum of {bound} counts, beyond the "
                             f"{_EXACT_COUNT_LIMIT} counts (2**26 mm) up to which stormhub's binary64 sums are exact.")
        row, column = (int(value) for value in statistics.placements[best])
        cells = window_sums[row : row + height, column : column + width][mask]
        windows.append((start_hour, total, row, column, int(cells.min()), int(cells.max())))
    return _YearWindows(windows=windows, omitted=omitted, inputs=reader.input_entries(), flags=flags)


def _hour_texts_of(hours: list[int]) -> list[str]:
    """Return hours counted from 1970-01-01T00 written ``YYYY-MM-DDTHH``."""
    return np.datetime_as_string(np.array(hours, dtype=np.int64).astype("datetime64[h]"), unit="h").tolist()


def _year_document(identifier: str, identity: dict[str, Any], year: int, result: _YearWindows,
                   statistics: StatisticsGrid) -> bytes:
    """Return the bytes of one year's statistics checkpoint: canonical JSON and a final LF."""
    windows = result.windows
    document = {
        "contract": STATS_CHECKPOINT_CONTRACT, "version": STATS_CHECKPOINT_VERSION, "stats_id": identifier,
        "identity": identity, "year": year,
        "windows": {
            "start": _hour_texts_of([window[0] for window in windows]),
            "kernel_sum": [window[1] for window in windows],
            "place_row": [window[2] + statistics.row0 for window in windows],
            "place_col": [window[3] + statistics.col0 for window in windows],
            "min_cell_sum": [window[4] for window in windows],
            "max_cell_sum": [window[5] for window in windows],
        },
        "omitted": _hour_texts_of(result.omitted),
        "flags": {
            "stamp": _hour_texts_of([flag[0] for flag in result.flags]),
            **{name: [flag[index] for flag in result.flags] for index, name in enumerate(_FLAG_COLUMNS, start=1)},
        },
        "input_entries": input_entry_lines(result.inputs),
        "inputs_fingerprint": inputs_fingerprint(result.inputs),
    }
    return canonical_json_bytes(document) + b"\n"


def _reject_constant(name: str) -> None:
    """Refuse the JSON extensions NaN, Infinity, and -Infinity."""
    raise ValueError(f"the file holds the non-finite number {name}")


def _checked_hours(values: object, name: str) -> list[int]:
    """Return hours written ``YYYY-MM-DDTHH`` as hours counted from 1970-01-01T00, strictly ascending."""
    if not isinstance(values, list) or not all(isinstance(value, str) and _HOUR_TEXT.fullmatch(value) for value in values):
        raise ValueError(f"'{name}' must be an array of hours written YYYY-MM-DDTHH")
    hours = np.array(values, dtype="datetime64[h]")
    if np.datetime_as_string(hours, unit="h").tolist() != values:
        raise ValueError(f"'{name}' holds an hour that is not on the calendar")
    numbers = hours.astype(np.int64).tolist()
    if any(later <= earlier for earlier, later in zip(numbers, numbers[1:])):
        raise ValueError(f"'{name}' must be strictly ascending")
    return numbers


def _checked_columns(document: object, group: str, names: tuple[str, ...], length: int) -> list[list[int]]:
    """Return the integer columns of a checkpoint group, each holding ``length`` integers."""
    if not isinstance(document, dict):
        raise ValueError(f"'{group}' must be an object of columns")
    columns = []
    for name in names:
        values = document.get(name)
        if (not isinstance(values, list) or len(values) != length
                or not all(isinstance(value, int) and not isinstance(value, bool) for value in values)):
            raise ValueError(f"'{group}.{name}' must be an array of {length} integers")
        columns.append(values)
    return columns


def _parsed_year(document: dict[str, Any], starts_h: np.ndarray, statistics: StatisticsGrid,
                 placements: frozenset[tuple[int, int]], cell_count: int, duration: int,
                 count_limit: int) -> _YearWindows:
    """Return the windows, omitted starts, flags, and inputs of a checkpoint after checking them against the year."""
    window_document = document.get("windows")
    starts = _checked_hours(window_document.get("start") if isinstance(window_document, dict) else None,
                            "windows.start")
    omitted = _checked_hours(document.get("omitted"), "omitted")
    if sorted(starts + omitted) != starts_h.tolist():
        raise ValueError("its window starts and omitted starts do not list each of the year's window starts once")
    largest = duration * _INT16_MAX
    windows: list[tuple[int, int, int, int, int, int]] = []
    for start, total, row, column, low, high in zip(starts, *_checked_columns(window_document, "windows",
                                                                               _WINDOW_COLUMNS, len(starts))):
        place = (row - statistics.row0, column - statistics.col0)
        if (place not in placements or not -largest <= low <= high <= largest
                or not low * cell_count <= total <= high * cell_count):
            raise ValueError(f"the window starting {_hour_text(start)} holds a placement or sums that no window has")
        windows.append((start, total, place[0], place[1], low, high))
    flag_document = document.get("flags")
    stamps = _checked_hours(flag_document.get("stamp") if isinstance(flag_document, dict) else None, "flags.stamp")
    region = statistics.region
    height, width = statistics.shape
    region_cells = int(np.count_nonzero(region))
    flags: list[tuple[int, int, int, int, int]] = []
    for stamp, cells, count, row, column in zip(stamps, *_checked_columns(flag_document, "flags", _FLAG_COLUMNS,
                                                                           len(stamps))):
        read = int(np.searchsorted(starts_h, stamp - duration, side="left")) < int(
            np.searchsorted(starts_h, stamp - 1, side="right"))
        grid_row, grid_column = row - statistics.row0, column - statistics.col0
        if (not read or not 1 <= cells <= region_cells or not count_limit <= count <= _INT16_MAX
                or not (0 <= grid_row < height and 0 <= grid_column < width and region[grid_row, grid_column])):
            raise ValueError(f"the flags of stamp {_hour_text(stamp)} hold a stamp, count, or cell that the year cannot "
                             "flag")
        flags.append((stamp, cells, count, row, column))
    entries = _checked_entries(document.get("input_entries"), document.get("inputs_fingerprint"))
    return _YearWindows(windows=windows, omitted=omitted, inputs=frozenset(entries), flags=flags)


def _load_year(path: Path, year: int, identifier: str, identity: dict[str, Any], starts_h: np.ndarray,
               statistics: StatisticsGrid, placements: frozenset[tuple[int, int]], cell_count: int, duration: int,
               count_limit: int, cache: ChunkCache, present: Mapping[int, str]) -> _YearWindows:
    """Read one year's checkpoint, refusing a file of another run, of impossible content, or of inputs the cache lacks.

    ``present`` maps each present store year of the run's identity to its ``.zmetadata`` digest. The input entries are
    checked against the cache's manifests only; no object is read.
    """
    try:
        document = json.loads(path.read_bytes().decode("utf-8"), parse_constant=_reject_constant)
    except (UnicodeDecodeError, ValueError) as error:
        raise _CheckpointRefusedError(f"{path} is not a readable statistics checkpoint ({error}); remove it to compute "
                                      f"{year} again.") from None
    version = document.get("version") if isinstance(document, dict) else None
    if (not isinstance(document, dict) or document.get("contract") != STATS_CHECKPOINT_CONTRACT
            or not isinstance(version, str) or version.split(".")[0] != STATS_CHECKPOINT_VERSION.split(".")[0]):
        raise _CheckpointRefusedError(f"{path} is not a major version 1 statistics checkpoint; remove it to compute "
                                      f"{year} again.")
    if document.get("stats_id") != identifier or document.get("identity") != identity or document.get("year") != year:
        raise _CheckpointRefusedError(f"{path} belongs to another statistics run: its identity or year differs from "
                                      f"this run's {identifier} for {year}. Checkpoints of other inputs are never mixed; "
                                      "remove the file or pass another work root.")
    try:
        result = _parsed_year(document, starts_h, statistics, placements, cell_count, duration, count_limit)
    except (TypeError, ValueError) as error:
        raise _CheckpointRefusedError(f"{path} is malformed: {error}. Remove it to compute {year} again.") from None
    problem = _store_metadata_mismatch(result.inputs, present) or _input_entry_mismatch(cache, result.inputs)
    if problem is not None:
        raise _CheckpointRefusedError(f"{path} no longer describes the cache: {problem}. A year is reused only while "
                                      f"the cache holds what it read; remove the file to compute {year} again.")
    return result


def _store_coordinates(cache: ChunkCache, snapshot: Mapping[int, Mapping[str, str] | None],
                       years: Sequence[int]) -> StoreCoordinates:
    """Return the coordinates of the first present store of ``years``, after checking every such store agrees."""
    unprobed = [year for year in years if year not in snapshot]
    if unprobed:
        raise LookupError(f"The store years {unprobed} are not in the store availability snapshot of the cache at "
                          f"{cache.root}; probe them with StoreFetcher.probe_stores first.")
    present = [year for year in years if snapshot[year] is not None]
    if not present:
        raise ValueError(f"No store from {years[0]} through {years[-1]} is present in the cache at {cache.root}, so no "
                         "window holds a stamp.")
    reference = read_store_coordinates(cache, present[0])
    for year in present[1:]:
        other = read_store_coordinates(cache, year)
        if not (np.array_equal(other.latitude, reference.latitude)
                and np.array_equal(other.longitude, reference.longitude)):
            raise ValueError(f"The coordinates of the {year} store differ from those of the {present[0]} store; stormhub "
                             "aligns the stores of a window on their coordinates, which this module does not reproduce.")
    return reference


class _Run(NamedTuple):
    """A completed statistics computation, its identity and work directory, and the years it computed and reused."""

    statistics: StormStatistics
    identity: dict[str, Any]
    stats_id: str
    work_dir: Path | None
    computed: tuple[int, ...]
    reused: tuple[int, ...]


def _kept(work_dir: Path | None, years: Sequence[int]) -> str:
    """Describe the years that a stopped computation keeps."""
    if work_dir is None:
        return "no year is kept, because the computation writes no checkpoints."
    complete = len(completed_stats_years(work_dir) & set(years))
    rerun = "reuses them" if complete == len(years) else "computes only the others"
    return (f"{complete} of {len(years)} calendar years are complete in {work_dir}; rerunning with the same arguments "
            f"{rerun}.")


def _stamp_flags(results: dict[int, _YearWindows], starts_h: np.ndarray, duration: int, geometry: ScanGeometry,
                 coordinates: StoreCoordinates) -> tuple[StampFlag, ...]:
    """Combine the flags of every year into one row per flagged stamp, refusing years that flag one stamp differently."""
    groups: dict[int, tuple[int, int, int, int, int]] = {}
    for year, result in results.items():
        for group in result.flags:
            if groups.setdefault(group[0], group) != group:
                raise ValueError(f"The {year} year flags stamp {_hour_text(group[0])} differently from another year that "
                                 "reads it; its checkpoint does not describe the same cache.")
    flags = []
    for hour in sorted(groups):
        _, cells, largest, row, column = groups[hour]
        first = int(np.searchsorted(starts_h, hour - duration, side="left"))
        last = int(np.searchsorted(starts_h, hour - 1, side="right")) - 1
        stamp, first_start, last_start = _hour_texts_of([hour, int(starts_h[first]), int(starts_h[last])])
        flags.append(StampFlag(stamp=stamp, first_window_start=first_start, last_window_start=last_start,
                               flagged_cells=cells, max_count=largest, max_in=count_inches(largest), max_row=row,
                               max_col=column,
                               max_lon=float(coordinates.longitude[geometry.grid.lon_index0 + column]),
                               max_lat=float(coordinates.latitude[geometry.grid.lat_index0 + row])))
    return tuple(flags)


def _compute(cache: ChunkCache, geometry: ScanGeometry, first_start: np.datetime64 | str,
             last_start: np.datetime64 | str, *, duration_h: int, check_every_h: int, workers: int,
             progress: Callable[[int, int, int], None] | None, threshold_in: float,
             work_root: str | os.PathLike[str] | None, cancel: threading.Event | None) -> _Run:
    """Compute storm statistics as ``compute_storm_stats`` describes and return them with the run's bookkeeping."""
    if not isinstance(cache, ChunkCache):
        raise ValueError(f"cache must be a ChunkCache; got {type(cache).__name__}.")
    if not isinstance(geometry, ScanGeometry):
        raise ValueError(f"geometry must be a ScanGeometry; got {type(geometry).__name__}.")
    first, last = _starts(first_start, last_start)
    duration = _integer(duration_h, "duration_h", 1, _MAX_DURATION_HOURS)
    interval = _integer(check_every_h, "check_every_h", 1)
    count = _integer(workers, "workers", 1)
    if progress is not None and not callable(progress):
        raise ValueError(f"progress must be callable or None; got {progress!r}.")
    threshold = _threshold(threshold_in)
    if work_root is not None and not isinstance(work_root, (str, os.PathLike)):
        raise ValueError(f"work_root must be a path or None; got {work_root!r}.")
    if cancel is not None and not isinstance(cancel, threading.Event):
        raise ValueError(f"cancel must be a threading.Event or None; got {cancel!r}.")
    first_hour = int(first.astype(np.int64)) // _SECONDS_PER_HOUR
    starts_h = np.arange(first_hour, int(last.astype(np.int64)) // _SECONDS_PER_HOUR + 1, interval, dtype=np.int64)
    last_window = np.datetime64(int(starts_h[-1]) * _SECONDS_PER_HOUR, "s")
    store_years = touched_store_years(first, last_window, duration)
    snapshot = cache.read_snapshot()
    coordinates = _store_coordinates(cache, snapshot, store_years)
    stores = {year: None if snapshot[year] is None else snapshot[year]["zmetadata_sha256"] for year in store_years}
    present = {year: digest for year, digest in stores.items() if digest is not None}
    identity = _identity(geometry.fingerprint, store_coordinates_sha256(coordinates), stores, duration, interval,
                         first_hour, int(starts_h[-1]), threshold)
    identifier = _identifier(identity)
    work_dir = None if work_root is None else Path(work_root) / identifier
    years = (starts_h * _SECONDS_PER_HOUR).astype(_STARTS_DTYPE).astype("datetime64[Y]").astype(np.int64) + 1970
    boundaries = np.flatnonzero(np.diff(years)) + 1
    groups = dict(zip((int(years[index]) for index in np.concatenate([[0], boundaries])),
                      np.split(starts_h, boundaries)))
    try:
        statistics = statistics_grid(geometry, coordinates)
        missing = uncached_objects(cache, scan_chunk_keys(cache, statistics.window, first, last_window, duration))
        if missing:
            raise ValueError(f"{missing} chunk objects that the windows read are neither cached nor recorded absent; "
                             "fetch them first with StoreFetcher.fetch or the stochastics gridded fetch command.")
        count_limit = count_threshold(threshold)
        mask = geometry.binary.mask
        cell_count = geometry.binary.cell_count
        centroids = _Centroids(statistics, mask)
        placement_sums = _PlacementSums(statistics, mask)
        results: dict[int, _YearWindows] = {}
        reused: list[int] = []
        if work_dir is not None:
            complete = completed_stats_years(work_dir)
            placements = frozenset((int(row), int(column)) for row, column in statistics.placements.tolist())
            for year, starts in groups.items():
                if year in complete:
                    results[year] = _load_year(work_dir / _YEARS_DIRECTORY / f"{year:04d}.json", year, identifier,
                                               identity, starts, statistics, placements, cell_count, duration,
                                               count_limit, cache, present)
                    reused.append(year)
        pending = {year: starts for year, starts in groups.items() if year not in results}
        computed: list[int] = []
        stopping = threading.Event()

        def stop() -> bool:
            """Return True once the computation has failed, been interrupted, or been cancelled by the caller."""
            return stopping.is_set() or (cancel is not None and cancel.is_set())

        def run_year(year: int, starts: np.ndarray) -> _YearWindows:
            """Compute one calendar year and, with a work directory, write its checkpoint atomically."""
            result = _year_windows(cache, statistics, placement_sums, mask, starts, duration, interval, count_limit,
                                   stop, store_years=store_years)
            problem = _store_metadata_mismatch(result.inputs, present)
            if problem is not None:
                raise ValueError(f"The {year} year read other stores than the run's identity records: {problem}; the "
                                 "store availability snapshot changed during the run.")
            if work_dir is not None:
                write_atomically(work_dir / _YEARS_DIRECTORY / f"{year:04d}.json",
                                 _year_document(identifier, identity, year, result, statistics),
                                 budget_seconds=_CHECKPOINT_RENAME_BUDGET_SECONDS)
            return result

        if pending:
            try:
                with ThreadPoolExecutor(max_workers=count, thread_name_prefix="stochastics-storm-stats") as executor:
                    futures = {executor.submit(run_year, year, starts): year for year, starts in pending.items()}
                    remaining = set(futures)
                    try:
                        while remaining:
                            done, remaining = wait(remaining, timeout=_WAIT_SECONDS, return_when=FIRST_COMPLETED)
                            errors: list[BaseException] = []
                            for future in sorted(done, key=futures.__getitem__):
                                error = future.exception()
                                if error is not None:
                                    errors.append(error)
                                    continue
                                year = futures[future]
                                results[year] = future.result()
                                computed.append(year)
                                if progress is not None:
                                    progress(len(reused) + len(computed), len(groups), year)
                            if errors:
                                raise next((error for error in errors
                                            if not isinstance(error, StormStatsCancelledError)), errors[0])
                    except BaseException:
                        stopping.set()
                        for future in futures:
                            future.cancel()
                        raise
            except StormStatsCancelledError:
                raise StormStatsCancelledError("The storm statistics computation was cancelled; "
                                               f"{_kept(work_dir, list(groups))}") from None
        records = [window for year in groups for window in results[year].windows]
        omitted = [hour for year in groups for hour in results[year].omitted]
        size = len(records)
        starts = np.empty(size, dtype=np.int64)
        printed = np.empty((3, size), dtype=np.float64)
        points = np.empty((2, size), dtype=np.float64)
        placement = np.empty((2, size), dtype=np.int32)
        means = np.empty(size, dtype=np.float64)
        for index, (hour, total, row, column, low, high) in enumerate(records):
            mean_mm = float(total) * SCALE_FACTOR / cell_count
            starts[index] = hour * _SECONDS_PER_HOUR
            printed[:, index] = (round(float(low) * SCALE_FACTOR * MM_TO_INCH, 2), round(mean_mm * MM_TO_INCH, 2),
                                 round(float(high) * SCALE_FACTOR * MM_TO_INCH, 2))
            points[:, index] = centroids(row, column)
            placement[:, index] = (statistics.row0 + row, statistics.col0 + column)
            means[index] = mean_mm
        entries = frozenset().union(*(results[year].inputs for year in groups))
        statistics_rows = StormStatistics(
            starts=starts.astype(_STARTS_DTYPE), min_in=printed[0], mean_in=printed[1], max_in=printed[2], x=points[0],
            y=points[1], place_row=placement[0], place_col=placement[1], mean_mm=means,
            omitted=(np.array(omitted, dtype=np.int64) * _SECONDS_PER_HOUR).astype(_STARTS_DTYPE),
            placement_count=statistics.placement_count, inputs_fingerprint=inputs_fingerprint(entries),
            hourly_flags=_stamp_flags(results, starts_h, duration, geometry, coordinates), threshold_in=threshold)
    except (StormStatsCancelledError, _CheckpointRefusedError):
        raise
    except BaseException as error:
        _add_note(error, _kept(work_dir, list(groups)))
        raise
    return _Run(statistics_rows, identity, identifier, work_dir, tuple(sorted(computed)), tuple(reused))


def compute_storm_stats(cache: ChunkCache, geometry: ScanGeometry, first_start: np.datetime64 | str,
                        last_start: np.datetime64 | str, *, duration_h: int = 72, check_every_h: int = 24,
                        workers: int = 1, progress: Callable[[int, int, int], None] | None = None,
                        threshold_in: float = DEFAULT_THRESHOLD_IN, work_root: str | os.PathLike[str] | None = None,
                        cancel: threading.Event | None = None) -> StormStatistics:
    """Compute stormhub's storm statistics for the windows from a first start through a last start.

    The window starts are ``first_start``, ``first_start + check_every_h`` hours, and so on
    through the last of them not after ``last_start``, as stormhub's ``generate_date_range``
    lists them; stormhub starts at 00:00 of its start date and ends at 00:00 of its end date. Each
    window ``(start, start + duration_h h]`` is scored on the statistics grid of
    ``statistics_grid`` as the module description explains. Before anything is computed, every
    store year of the stamps must be in the cache's store availability snapshot, the present
    stores must share their coordinates, and every precipitation chunk inside the statistics
    grid's window that holds a stamp from ``first_start + 1 h`` through the last start plus
    ``duration_h`` hours must be cached or recorded absent.

    Stamps are read with a ``StampReader`` that keeps one decoded time chunk, and they are summed
    in blocks of ``gcd(check_every_h, duration_h)`` hours that slide over the windows, or in
    ``duration_h``-hour blocks when windows do not overlap. The window starts of each calendar
    year form one task, and up to ``workers`` threads run the tasks; the rows do not depend on the
    number of workers.

    While a task reads its stamps it flags every value of a statistics-region cell whose depth
    reaches ``threshold_in``, as ``stochastics.gridded.quality.count_threshold`` defines it, and
    the result lists one ``StampFlag`` per flagged stamp. Flags never change a row.

    With ``work_root``, the run's work directory is ``<work_root>/<stats_id>``, where
    ``stats_id`` is ``storm_stats_id`` of the geometry, the store coordinates, the availability
    of every store year that the windows read, the first and last window starts, the duration,
    the interval, and the threshold. Each task reads only those stores, so stores probed later
    for other ranges change neither the run nor its inputs fingerprint. Each task that completes
    writes its year atomically as ``years/<year>.json``, with a rename retried for up to 5 s, and
    a year whose checkpoint exists is loaded instead of computed, after checks that the file
    belongs to this run, lists every window start of the year, and records input entries that the
    cache's manifests still hold (read from the manifests, never from the objects); the rows,
    flags, and inputs fingerprint are identical whatever the interruption history. A checkpoint of
    another run, one that cannot be read or checked, or one whose inputs the cache no longer
    holds is refused, never mixed in.

    A task checks before every stamp read and every scored window whether the computation must
    stop, so a stop takes effect within one stamp read of each running task. The computation stops
    when a task fails, when ``progress`` raises, when the calling thread is interrupted (as by
    Ctrl+C, noticed within 0.25 s), or when ``cancel`` is set. Tasks not yet started are
    cancelled, running tasks stop, completed years keep their checkpoints, and a partly computed
    year writes nothing. A failure or an interruption after the run's identity is known, other
    than a refused checkpoint, is raised again with a note that says how many years are complete
    and where; a cancellation raises ``StormStatsCancelledError``.

    Parameters
    ----------
    cache : ChunkCache
        The cache holding every object that the windows read.
    geometry : ScanGeometry
        The scan geometry.
    first_start : numpy.datetime64 or str
        First window start: a whole hour in the years 1000 through 9999, as a ``datetime64``
        value or as text that ``stochastics.gridded.scan.parse_hour`` reads, for example
        ``"1979-02-01T00"``.
    last_start : numpy.datetime64 or str
        Latest allowed window start, in the same forms, not before ``first_start``.
    duration_h : int, default 72
        Window duration in hours, from 1 to 20480, so that every cell's window sum stays exact in
        binary64.
    check_every_h : int, default 24
        Hours between consecutive window starts; positive.
    workers : int, default 1
        Number of worker threads; positive.
    progress : callable, optional
        Called as ``progress(done, total, year)`` in the calling thread after each calendar year
        of starts that this call computes, where ``done`` counts the reused and computed years
        and ``total`` is the number of calendar years.
    threshold_in : float, default 10.0
        Hourly threshold of the flags, in inches; finite and positive.
    work_root : str or os.PathLike, optional
        Directory holding the work directories of statistics runs. None, the default, writes and
        reuses no checkpoints.
    cancel : threading.Event, optional
        An event that stops the computation when it is set.

    Returns
    -------
    StormStatistics
        One row per window with a valid placement in ascending start order, the omitted starts,
        the number of placements, the inputs fingerprint, and the hourly flags.

    Raises
    ------
    LookupError
        If a store year of the stamps is not in the cache's store availability snapshot.
    MissingChunkError
        If the metadata or coordinates of a present store are not cached, or a chunk is missing
        while the windows are read.
    ValueError
        If an argument is invalid; no store of the stamps is present; the present stores'
        coordinates differ; the statistics grid cannot be built as ``statistics_grid`` describes;
        the kernel forms more than one polygon; chunks that the windows read are neither cached nor
        recorded absent (the message gives their number); a window's kernel sums leave the
        range in which stormhub's binary64 sums are exact; a year's checkpoint belongs to
        another run, cannot be read, holds content that the year cannot have, or records
        inputs that the cache no longer holds; or the store availability snapshot changes
        during the run.
    StormStatsCancelledError
        If ``cancel`` is set before every year is complete.
    OSError
        If a checkpoint cannot be written.
    """
    return _compute(cache, geometry, first_start, last_start, duration_h=duration_h, check_every_h=check_every_h,
                    workers=workers, progress=progress, threshold_in=threshold_in, work_root=work_root,
                    cancel=cancel).statistics


def write_storm_stats(path: str | os.PathLike[str], statistics: StormStatistics, *,
                      line_terminator: str = "\r\n") -> Path:
    """Write storm statistics in the layout of stormhub's ``storm-stats.csv``.

    The file holds the header ``storm_date,min,mean,max,x,y`` and one line per row in ascending
    start order: the start written ``YYYY-MM-DDTHH``, then ``min``, ``mean``, ``max``, ``x``, and
    ``y`` written with Python ``repr``, which is the text of stormhub's f-strings. stormhub appends
    its lines to a file opened in text mode, so builds made on Windows end their lines with CRLF,
    the default here; stormhub also writes rows in the order its workers finish, so a build's file
    holds the same lines in another order. The file is UTF-8 without a byte-order mark and is
    written atomically.

    Parameters
    ----------
    path : str or os.PathLike
        The file to write; its directory is created when needed.
    statistics : StormStatistics
        The rows.
    line_terminator : str, default "\\r\\n"
        ``"\\r\\n"`` or ``"\\n"``, written after every line including the last.

    Returns
    -------
    pathlib.Path
        The file written.

    Raises
    ------
    ValueError
        If ``statistics`` is not a ``StormStatistics`` or ``line_terminator`` is neither LF nor
        CRLF.
    OSError
        If the file cannot be written.
    """
    if not isinstance(statistics, StormStatistics):
        raise ValueError(f"statistics must be a StormStatistics; got {type(statistics).__name__}.")
    terminator = _line_terminator(line_terminator)
    lines = [STORM_STATS_HEADER]
    lines.extend(f"{date},{low!r},{mean!r},{high!r},{x!r},{y!r}" for date, low, mean, high, x, y in zip(
        _hour_texts(statistics.starts), statistics.min_in.tolist(), statistics.mean_in.tolist(),
        statistics.max_in.tolist(), statistics.x.tolist(), statistics.y.tolist()))
    target = Path(path)
    write_atomically(target, (terminator.join(lines) + terminator).encode("utf-8"))
    return target


def _statistics_window_cells(geometry: ScanGeometry) -> tuple[int, int]:
    """Return the rows and columns of the bounding window of the kernel's footprints at the valid stride-4 placements."""
    height, width = geometry.binary.shape
    rows, columns = np.nonzero(geometry.binary.valid_stride4)
    if rows.size == 0:
        raise ValueError("The geometry has no valid stride-4 placement, so stormhub builds no valid transposition region.")
    return int(rows.max() - rows.min()) + height, int(columns.max() - columns.min()) + width


def storm_stats_memory_estimate(geometry: ScanGeometry, duration_h: int = 72, check_every_h: int = 24) -> int:
    """Estimate the memory that one worker of a storm statistics computation holds at once, in bytes.

    For a statistics grid of ``H`` by ``W`` cells, the bounding window of the kernel's footprints
    at the geometry's valid ``stride-4`` placements, ``B`` blocks per window, ``V`` of those
    placements, and ``R`` row runs of the kernel, the estimate is the sum of

    - the stamp reader's decoded time chunk and the one it assembles next, ``2 * 144 * H * W * 2``,
      and its buffer of one decompressed chunk of 144 by 128 by 256 values, ``144 * 128 * 256 * 2``;
    - the block and window sums with their counts of seen stamps, ``(B + 1) * H * W * 6``, and the
      working masks, fill counts, and hourly flag buffers, ``H * W * 11``;
    - the 32-bit prefix sums, ``H * (W + 1) * 4``, and the kernel sums at the placements with the
      two transient arrays of the validity and magnitude passes, ``3 * V * 4``.

    A window whose cell sums could carry a kernel sum beyond the 32-bit range uses 64-bit prefix
    and kernel sums as well, twice the last two terms. The gather index arrays that every
    worker shares, ``2 * R * V * 8`` bytes, are not counted, nor is the text of a year's checkpoint,
    about 60 bytes per window start, per flagged stamp, and per input entry line.

    Parameters
    ----------
    geometry : ScanGeometry
        The scan geometry.
    duration_h : int, default 72
        Window duration in hours, from 1 to 20480.
    check_every_h : int, default 24
        Hours between consecutive window starts; positive.

    Returns
    -------
    int
        The estimate in bytes.

    Raises
    ------
    ValueError
        If ``geometry`` is not a ``ScanGeometry`` or has no valid ``stride-4`` placement, or
        ``duration_h`` or ``check_every_h`` is not an integer in range.
    """
    if not isinstance(geometry, ScanGeometry):
        raise ValueError(f"geometry must be a ScanGeometry; got {type(geometry).__name__}.")
    duration = _integer(duration_h, "duration_h", 1, _MAX_DURATION_HOURS)
    interval = _integer(check_every_h, "check_every_h", 1)
    rows, columns = _statistics_window_cells(geometry)
    cells = rows * columns
    per_window = _block_plan(duration, interval)[2]
    placements = geometry.binary.n_valid_stride4
    return (2 * _ARCHIVE_TIME_CHUNK * cells * 2 + _ARCHIVE_CHUNK_VALUES * 2 + (per_window + 1) * cells * 6 + cells * 11
            + rows * (columns + 1) * 4 + 3 * placements * 4)


def run_storm_stats(geometry_path: str | os.PathLike[str], cache_dir: str | os.PathLike[str] | None,
                    first_start: np.datetime64 | str, last_start: np.datetime64 | str,
                    output_path: str | os.PathLike[str], *, duration_h: int = 72, check_every_h: int = 24,
                    workers: int | None = None, line_terminator: str = "\r\n",
                    progress: Callable[[int, int, int], None] | None = None,
                    work_root: str | os.PathLike[str] | None = None, threshold_in: float = DEFAULT_THRESHOLD_IN,
                    flags_path: str | os.PathLike[str] | None = None,
                    cancel: threading.Event | None = None) -> StormStatsReport:
    """Compute a scan geometry's storm statistics from the chunk cache and write the statistics file.

    The geometry is read with ``stochastics.gridded.scan_geometry.read_geometry``, the rows are
    computed with ``compute_storm_stats`` with checkpoints in ``work_root``, the statistics file is
    written with ``write_storm_stats``, and the hourly flags are written with
    ``stochastics.gridded.quality.write_stats_flags``. By default the number of workers is
    ``max(1, min(8, cpu_count, available // (2 * estimate)))``, where ``available`` is the memory
    available now and ``estimate`` is ``storm_stats_memory_estimate``. Before anything is read,
    the directory of each file must exist or be creatable and accept a new file, and an existing
    file must be neither read-only on Windows nor held open against writing by another program,
    so a report open in a spreadsheet program is refused before the computation rather than
    after it. Neither file is written when the computation fails, is interrupted, or is
    cancelled; the completed years keep their checkpoints, and a rerun with the same arguments
    computes only the other years and writes files identical to those of an uninterrupted run.
    When the flag report still cannot be written after the statistics file is complete, the run
    does not fail: ``flags_error`` of the report holds the error, and a rerun with the same
    arguments reuses every year and writes both files. While the run lasts, a background thread
    samples the resident memory of the process every 0.25 s, as a scan does.

    Parameters
    ----------
    geometry_path : str or os.PathLike
        The scan geometry directory, ``<name>.geometry``.
    cache_dir : str or os.PathLike or None
        Root of the chunk cache; None uses ``stochastics.gridded.cache.default_cache_root``.
    first_start : numpy.datetime64 or str
        First window start, as ``compute_storm_stats`` reads it, for example ``"1979-02-01T00"``.
    last_start : numpy.datetime64 or str
        Latest allowed window start, for example ``"2024-12-31T00"``.
    output_path : str or os.PathLike
        The statistics file to write, for example ``storm-stats.csv``.
    duration_h : int, default 72
        Window duration in hours, from 1 to 20480.
    check_every_h : int, default 24
        Hours between consecutive window starts; positive.
    workers : int, optional
        Number of worker threads; positive. Chosen from the processors and the available memory
        when omitted.
    line_terminator : str, default "\\r\\n"
        Line terminator of the statistics file, ``"\\r\\n"`` or ``"\\n"``.
    progress : callable, optional
        Called as ``progress(done, total, year)`` after each calendar year of starts that the run
        computes.
    work_root : str or os.PathLike, optional
        Directory holding the work directories of statistics runs; ``<cache root>/work`` when
        omitted, the default work root of scans. The run's checkpoints are kept in
        ``<work_root>/<stats_id>``.
    threshold_in : float, default 10.0
        Hourly threshold of the flags, in inches; finite and positive.
    flags_path : str or os.PathLike, optional
        The flag report to write; ``stochastics.gridded.quality.stats_flags_path(output_path)``,
        ``<stem>.stats-flags.csv`` beside the statistics file, when omitted.
    cancel : threading.Event, optional
        An event that stops the computation when it is set, as ``compute_storm_stats`` describes.

    Returns
    -------
    StormStatsReport
        The files written, the rows, windows, and omitted starts, the placement counts, the inputs
        fingerprint, the checkpoints and the years computed and reused, the flag summary, and the
        run's workers, wall time, and peak memory.

    Raises
    ------
    FileNotFoundError
        If the geometry has no ``geometry.json`` or ``arrays.npz``.
    LookupError
        If a store year of the stamps is not in the cache's store availability snapshot.
    MissingChunkError
        If an object that the computation reads is missing, as ``compute_storm_stats`` describes.
    ValueError
        If an argument is invalid, the flag report would replace the statistics file, the geometry
        cannot be read, or the computation fails as ``compute_storm_stats`` describes.
    StormStatsCancelledError
        If ``cancel`` is set before every year is complete.
    OSError
        If a file's directory cannot be created or does not accept a new file, an existing file
        is read-only on Windows or held open against writing, or a checkpoint or the statistics
        file cannot be written.
    """
    started = time.perf_counter()
    terminator = _line_terminator(line_terminator)
    if workers is not None:
        _integer(workers, "workers", 1)
    threshold = _threshold(threshold_in)
    output = Path(output_path)
    flags_target = stats_flags_path(output) if flags_path is None else Path(flags_path)
    if same_path(flags_target, output):
        raise ValueError(f"The flag report {flags_target} would replace the statistics file; choose another path.")
    check_writable(output, "statistics table")
    check_writable(flags_target, "flag report")
    with _PeakMemory() as memory:
        geometry = read_geometry(geometry_path)
        if workers is None:
            estimate = storm_stats_memory_estimate(geometry, duration_h, check_every_h)
            available = int(psutil.virtual_memory().available)
            workers = max(1, min(_MAX_WORKERS, os.cpu_count() or 1, available // (2 * estimate)))
        cache = ChunkCache(cache_dir)
        run = _compute(cache, geometry, first_start, last_start, duration_h=duration_h, check_every_h=check_every_h,
                       workers=workers, progress=progress, threshold_in=threshold,
                       work_root=default_work_root(cache) if work_root is None else work_root, cancel=cancel)
        statistics = run.statistics
        flags = statistics.hourly_flags
        flags_error: str | None = None
        try:
            written = write_storm_stats(output, statistics, line_terminator=terminator)
            try:
                write_stats_flags(flags_target, flags, threshold_in=threshold, geometry_fingerprint=geometry.fingerprint,
                                  inputs_fingerprint=statistics.inputs_fingerprint,
                                  first_start=run.identity["first_start"], last_start=run.identity["last_start"],
                                  duration_h=run.identity["duration_h"], check_every_h=run.identity["check_every_h"])
            except OSError as error:
                flags_error = error.strerror or str(error)
        except BaseException as error:
            _add_note(error, _kept(run.work_dir, [*run.computed, *run.reused]))
            raise
    largest = max(flags, key=lambda flag: flag.max_count, default=None)
    return StormStatsReport(output=written, rows=statistics.row_count,
                            windows=statistics.row_count + int(statistics.omitted.size),
                            omitted=tuple(_hour_texts(statistics.omitted)), placements=statistics.placement_count,
                            geometry_placements=geometry.binary.n_valid_stride4,
                            inputs_fingerprint=statistics.inputs_fingerprint, stats_id=run.stats_id,
                            work_dir=Path(run.work_dir or ""), years_computed=run.computed, years_reused=run.reused,
                            threshold_in=threshold, flags_output=flags_target, flags_error=flags_error,
                            flagged_stamps=len(flags),
                            flagged_values=sum(flag.flagged_cells for flag in flags),
                            max_flagged_in=None if largest is None else largest.max_in,
                            max_flagged_stamp=None if largest is None else largest.stamp, workers=int(workers),
                            elapsed_seconds=time.perf_counter() - started, peak_rss_bytes=memory.peak_bytes)
