"""Assemble storm catalogs directly from extracted depth blocks.

A storm catalog is a grid shared by every storm, the storms
themselves, and the Poisson arrival model. Each storm is a float32 space-time block of
incremental depths clipped to its footprint on the grid, with its date, its source
placement, and its source basin-average depth. This module holds that content in plain
Python objects, so a catalog can be assembled from blocks extracted from the
precipitation archive without intermediate files:

- The shared grid is a ``stochastics.geometry.Grid``, row 0 at the bottom (southernmost) row; ``CatalogGrid``
  builds one and checks the constraints a catalog places on it.
- ``StormBlock`` is one storm: its depth block and its metadata.
- ``catalog_order`` sorts storms into catalog order: ascending storm date, with ties
  broken by ascending source rank, the storm's rank in the build it was selected from.
- ``stormhub_source_fields`` derives a storm's date, source basin-average depth, and
  source cell from a stormhub statistics row, exactly as
  ``stochastics.catalog.readers.read_stormhub_catalog`` derives them from a stormhub item.
- ``covering_grid`` derives the grid and footprints of storms extracted on cells counted
  from a projection origin, and ``combine_observed`` combines their observation masks into
  the data-validity mask, both as ``read_stormhub_catalog`` derives them from DSS files.
- ``assemble_catalog`` builds the ``stochastics.catalog.StormCatalog``.

Forced storm dates name storms that must enter a catalog whether or not they rank:

- ``parse_forced_dates`` reads forced dates, each an exact window start or an inclusive
  window of starts to search, and ``resolve_forced_dates`` finds each one's start among the
  rows of a storm statistics table: an exact start is its own row, and a window takes the
  row with the largest mean, ties going to the earliest start.
- ``select_forced_storms`` puts every forced storm in a catalog of ``top`` storms and fills
  the rest with ranked storms in rank order, skipping a ranked storm whose window overlaps a
  forced storm. ``forced_candidate_mask`` is the alternative that replaces the candidate
  windows with the forced ones, which are then ranked and cut like any scan.
- ``ForcedStormsRecord`` is the record of which catalog storms were forced, written beside a
  catalog blob by ``write_forced_storms`` and read by ``read_forced_storms``; the blob
  itself is unchanged. ``statistical_storm_mask`` and ``statistical_arrival_rate`` give the
  storms, and the arrival rate, that rate and seasonality statistics count: forced storms
  are left out unless they would have ranked anyway.

``stochastics.catalog.blob`` writes the same content to a catalog blob file and loads it
back with the identical content fingerprint.
Only ``stormhub_source_fields`` needs ``pyproj``,
from the ``catalogs`` extra. The module implements the catalog order of Section 9.1, "File
layout", and the source metadata of Section 9.5, "stormhub-compatible content", of the
forcing contracts.
"""

from __future__ import annotations

import json
import math
import operator
import os
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from functools import cache
from pathlib import Path
from typing import TYPE_CHECKING, Any, NamedTuple

import numpy as np

from stochastics.gridded._files import is_sha256, write_atomically
from stochastics.geometry.grid import Grid

if TYPE_CHECKING:
    from stochastics.catalog.catalog import StormCatalog

__all__ = [
    "ARRIVAL_RATE_RULES",
    "FORCED_DATE_MODES",
    "FORCED_STORMS_CONTRACT",
    "FORCED_STORMS_VERSION",
    "FORCED_WINDOW_RULE",
    "CatalogGrid",
    "ForcedDate",
    "ForcedSelection",
    "ForcedStorm",
    "ForcedStormsRecord",
    "SourceFields",
    "StormBlock",
    "assemble_catalog",
    "catalog_order",
    "combine_observed",
    "covering_grid",
    "forced_candidate_mask",
    "forced_storms_path",
    "parse_forced_dates",
    "read_forced_storms",
    "resolve_forced_dates",
    "select_forced_storms",
    "statistical_arrival_rate",
    "statistical_storm_mask",
    "stormhub_source_fields",
    "write_forced_storms",
]

_INT32_MIN = -(2**31)
_INT32_MAX = 2**31 - 1
_STATISTICS_DATE_FORMATS = ("%Y-%m-%dT%H", "%Y-%m-%dT%H:%M:%S", "%Y-%m-%d %H:%M:%S", "%Y-%m-%d")


def _integer(value: object, name: str, minimum: int = _INT32_MIN, maximum: int = _INT32_MAX) -> int:
    """Return an integer in ``[minimum, maximum]`` that is not a boolean, or raise ValueError naming it."""
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(f"{name} must be an integer; got {value!r}.")
    try:
        number = operator.index(value)
    except TypeError:
        raise ValueError(f"{name} must be an integer; got {value!r}.") from None
    if not minimum <= number <= maximum:
        raise ValueError(f"{name} must lie in [{minimum}, {maximum}]; got {number}.")
    return number


def _finite(value: object, name: str) -> float:
    """Return a finite real number as a Python float, or raise ValueError naming it."""
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, float, np.integer, np.floating)):
        raise ValueError(f"{name} must be a finite number; got {value!r}.")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"{name} must be a finite number; got {number!r}.")
    return number


def _storm_date(value: object, name: str) -> datetime:
    """Return a naive datetime with whole seconds as a plain ``datetime``, or raise ValueError naming it."""
    if not isinstance(value, datetime):
        raise ValueError(f"{name} must be a datetime.datetime; got {value!r}.")
    if value.tzinfo is not None or value.microsecond:
        raise ValueError(f"{name} must be a naive datetime with whole seconds; got {value!r}.")
    return datetime(value.year, value.month, value.day, value.hour, value.minute, value.second)


def _catalog_grid(grid: object, name: str = "grid") -> Grid:
    """Return a ``Grid`` that a catalog can hold, or raise ValueError naming what it violates.

    A catalog grid has a finite origin, finite positive cell sizes, from 1 to 2**31 - 1 rows
    and columns, and a non-empty CRS token; the constructor of ``Grid`` checks only types.
    """
    if not isinstance(grid, Grid):
        raise ValueError(f"{name} must be a stochastics.geometry.Grid; got {type(grid).__name__}.")
    return _grid_from_fields(grid.origin_x, grid.origin_y, grid.cell_width, grid.cell_height, grid.rows,
                             grid.columns, grid.crs)


def _grid_from_fields(origin_x: object, origin_y: object, cell_width: object, cell_height: object, rows: object,
                      columns: object, crs: object) -> Grid:
    """Return the catalog ``Grid`` of seven field values, or raise ValueError naming the field that is invalid.

    Integer fields refuse booleans and floats, and NumPy scalars are stored as Python numbers.
    """
    x = _finite(origin_x, "origin_x")
    y = _finite(origin_y, "origin_y")
    width = _finite(cell_width, "cell_width")
    height = _finite(cell_height, "cell_height")
    if not (width > 0.0 and height > 0.0):
        raise ValueError(f"The cell sizes must be positive; got {width!r} and {height!r}.")
    row_count = _integer(rows, "rows", 1)
    column_count = _integer(columns, "columns", 1)
    if not isinstance(crs, str) or not crs:
        raise ValueError(f"The grid CRS token must be a non-empty string; got {crs!r}.")
    return Grid(x, y, width, height, row_count, column_count, crs)


def CatalogGrid(origin_x: float, origin_y: float, cell_width: float, cell_height: float,  # noqa: N802
                rows: int, columns: int, crs_token: str) -> Grid:
    """Build the grid shared by every storm of a catalog, checking the constraints a catalog places on it.

    The grid is a ``stochastics.geometry.Grid``: row 0 is the bottom row and cells are indexed
    row-major, the reference grid convention. This constructor keeps the field name of the
    catalog blob header, ``crs_token``, and refuses at once the values a catalog cannot hold, where
    the ``Grid`` constructor checks only types.

    Parameters
    ----------
    origin_x : float
        X coordinate of the lower-left corner of the lower-left cell, in CRS units; finite.
    origin_y : float
        Y coordinate of the lower-left corner of the lower-left cell, in CRS units; finite.
    cell_width : float
        Cell size along x, in CRS units; finite and positive.
    cell_height : float
        Cell size along y, in CRS units; finite and positive.
    rows : int
        Number of rows; from 1 to 2**31 - 1.
    columns : int
        Number of columns; from 1 to 2**31 - 1.
    crs_token : str
        Label of the coordinate reference system, for example ``"EPSG:5070"``; not empty. The grid
        holds it as ``crs`` (also readable as ``crs_token``).

    Returns
    -------
    stochastics.geometry.Grid
        The grid, with NumPy scalars stored as Python numbers.

    Raises
    ------
    ValueError
        If a field violates the constraints above, or an integer field holds a boolean or a float.

    Examples
    --------
    >>> grid = CatalogGrid(0.0, 0.0, 4000.0, 4000.0, rows=2, columns=3, crs_token="EPSG:5070")
    >>> grid.shape, grid.crs
    ((2, 3), 'EPSG:5070')
    """
    return _grid_from_fields(origin_x, origin_y, cell_width, cell_height, rows, columns, crs_token)


@dataclass(frozen=True, eq=False)
class StormBlock:
    """One storm of a catalog: a space-time block of incremental depths and its metadata.

    ``block[t, r, c]`` is the incremental depth during time step ``t`` at footprint row
    ``r`` and footprint column ``c``. The footprint's lower-left cell is grid cell
    ``(footprint_row, footprint_column)``, so footprint cell ``(r, c)`` is grid cell
    ``(footprint_row + r, footprint_column + c)``. Depths are in the catalog's depth unit,
    which the catalog never converts. A catalog has no missing-data value, so resolve gaps
    before building the storm; a storm whose record ends early has fewer steps.

    Parameters
    ----------
    storm_date : datetime.datetime
        Start of the first time step: a naive datetime with whole seconds, UTC by convention.
    block : numpy.ndarray
        Depths with shape ``(steps, rows, columns)``, every dimension at least 1 and at most
        2**31 - 1 values in all. The block is stored as a C-contiguous little-endian float32
        array made by ``numpy.ascontiguousarray``, which rounds float64 values to the nearest
        float32 value, ties to even, and does not copy an array that already has that
        layout; do not modify such an array afterwards.
    footprint_row : int
        Grid row of the footprint's bottom row.
    footprint_column : int
        Grid column of the footprint's left column.
    source_row : int
        Grid row of the storm's source placement, where the storm was identified; not
        clamped to the grid.
    source_column : int
        Grid column of the storm's source placement; not clamped to the grid.
    source_basin_average_depth : float
        Basin-average depth of the storm at its source placement, in the depth unit; finite.
        Storms are ranked by this value when a catalog is truncated.
    exposure_years : float or None, default None
        Length of record, in years, that the storm's evidence represents; finite. None, the
        default, takes the catalog's record years when the catalog is assembled or written.
    step_hours : float, default 1.0
        Duration of one time step, in hours; finite.
    source_rank : int or None, default None
        Rank of the storm in the build it was selected from, for example its stormhub rank;
        not negative. It breaks ties between storms with the same date in catalog order.

    Raises
    ------
    ValueError
        If a field violates the constraints above, or an integer field holds a boolean or a
        float.
    """

    storm_date: datetime
    block: np.ndarray
    footprint_row: int
    footprint_column: int
    source_row: int
    source_column: int
    source_basin_average_depth: float
    exposure_years: float | None = None
    step_hours: float = 1.0
    source_rank: int | None = None

    def __post_init__(self) -> None:
        """Validate the fields, store the block as C-contiguous little-endian float32, and store Python numbers."""
        object.__setattr__(self, "storm_date", _storm_date(self.storm_date, "storm_date"))
        block = np.ascontiguousarray(self.block, dtype="<f4")
        if block.ndim != 3 or min(block.shape) < 1 or block.size > _INT32_MAX:
            raise ValueError(f"block must have shape (steps, rows, columns) with every dimension at least 1 and at "
                             f"most 2**31 - 1 values; got shape {block.shape}.")
        object.__setattr__(self, "block", block)
        for name in ("footprint_row", "footprint_column", "source_row", "source_column"):
            object.__setattr__(self, name, _integer(getattr(self, name), name))
        object.__setattr__(self, "source_basin_average_depth",
                           _finite(self.source_basin_average_depth, "source_basin_average_depth"))
        if self.exposure_years is not None:
            object.__setattr__(self, "exposure_years", _finite(self.exposure_years, "exposure_years"))
        object.__setattr__(self, "step_hours", _finite(self.step_hours, "step_hours"))
        if self.source_rank is not None:
            object.__setattr__(self, "source_rank", _integer(self.source_rank, "source_rank", 0))


@dataclass(frozen=True)
class SourceFields:
    """Storm date and source metadata of a storm, derived from a stormhub statistics row.

    Parameters
    ----------
    storm_date : datetime.datetime
        Start of the storm's window, a naive datetime.
    source_basin_average_depth : float
        The row's ``mean``, in inches.
    source_row : int
        Catalog grid row of the cell that contains the row's centroid.
    source_column : int
        Catalog grid column of the cell that contains the row's centroid.
    """

    storm_date: datetime
    source_basin_average_depth: float
    source_row: int
    source_column: int


def catalog_order(storms: Sequence[StormBlock]) -> list[StormBlock]:
    """Return storms in catalog order: ascending storm date, ties by ascending source rank.

    Catalog order is the order of the storms in a catalog blob and in the catalogs that
    ``assemble_catalog`` builds, and the content fingerprint depends on it.

    Parameters
    ----------
    storms : sequence of StormBlock
        Storms in any order. Either every storm or no storm carries a source rank, and no
        two storms share a source rank.

    Returns
    -------
    list of StormBlock
        The same storms, sorted. Storms without source ranks that share a date keep their
        input order.

    Raises
    ------
    ValueError
        If ``storms`` holds an object that is not a ``StormBlock``, mixes storms with and
        without source ranks, or repeats a source rank.
    """
    items = list(storms)
    for index, storm in enumerate(items):
        if not isinstance(storm, StormBlock):
            raise ValueError(f"Storm {index} must be a StormBlock; got {type(storm).__name__}.")
    ranks = [storm.source_rank for storm in items]
    ranked = sum(rank is not None for rank in ranks)
    if ranked not in (0, len(items)):
        raise ValueError(f"Either every storm or no storm must carry a source rank; {ranked} of {len(items)} do.")
    if ranked:
        if len(set(ranks)) != len(ranks):
            raise ValueError("Source ranks must be distinct.")
        return sorted(items, key=lambda storm: (storm.storm_date, storm.source_rank))
    return sorted(items, key=lambda storm: storm.storm_date)


def covering_grid(extents: Sequence[tuple[int, int, int, int]], cell_size: float,
                  crs_token: str = "EPSG:5070") -> tuple[Grid, list[tuple[int, int]]]:
    """Return the smallest grid of whole cells that covers every storm extent, with each extent's footprint.

    An extent ``(lower_left_x, lower_left_y, columns, rows)`` counts cells from the projection
    origin, the layout of a DSS grid record's extent. The grid's lower-left cell is the smallest
    ``lower_left_x`` and the smallest ``lower_left_y``, its origin is those indices times
    ``cell_size`` (binary64 products), and it reaches the largest ``lower_left_x + columns`` and
    the largest ``lower_left_y + rows``. This is the grid that
    ``stochastics.catalog.readers.read_stormhub_catalog`` builds from the DSS files of a stormhub
    build, so storms extracted on the same cells get that catalog's grid and footprints.

    Parameters
    ----------
    extents : sequence of tuple of int
        One ``(lower_left_x, lower_left_y, columns, rows)`` extent per storm, at least one, with
        ``columns`` and ``rows`` at least 1.
    cell_size : float
        Cell size, in CRS units, for example 4000.0 for the 4-km Standard Hydrologic Grid;
        finite and positive.
    crs_token : str, default "EPSG:5070"
        Label of the grid's coordinate reference system.

    Returns
    -------
    grid : stochastics.geometry.Grid
        The covering grid.
    footprints : list of tuple of int
        ``(footprint_row, footprint_column)`` of each extent on ``grid``, in the order of
        ``extents``: ``lower_left_y`` and ``lower_left_x`` less those of the grid's lower-left
        cell.

    Raises
    ------
    ValueError
        If ``extents`` is empty, an extent is not four integers with ``columns`` and ``rows``
        at least 1, ``cell_size`` is not finite and positive, or ``crs_token`` is empty.

    See Also
    --------
    combine_observed : Combine the storms' observation masks on this grid.
    """
    parsed: list[tuple[int, int, int, int]] = []
    for index, extent in enumerate(extents):
        values = tuple(extent)
        if len(values) != 4:
            raise ValueError(f"Extent {index} must be (lower_left_x, lower_left_y, columns, rows); got {extent!r}.")
        parsed.append((_integer(values[0], f"extent {index} lower_left_x"),
                       _integer(values[1], f"extent {index} lower_left_y"),
                       _integer(values[2], f"extent {index} columns", 1),
                       _integer(values[3], f"extent {index} rows", 1)))
    if not parsed:
        raise ValueError("covering_grid needs at least one extent.")
    cell = _finite(cell_size, "cell_size")
    if cell <= 0.0:
        raise ValueError(f"cell_size must be positive; got {cell!r}.")
    x0 = min(extent[0] for extent in parsed)
    y0 = min(extent[1] for extent in parsed)
    x1 = max(extent[0] + extent[2] for extent in parsed)
    y1 = max(extent[1] + extent[3] for extent in parsed)
    grid = _grid_from_fields(x0 * cell, y0 * cell, cell, cell, y1 - y0, x1 - x0, crs_token)
    return grid, [(extent[1] - y0, extent[0] - x0) for extent in parsed]


def combine_observed(grid: Grid, footprints: Sequence[tuple[int, int]],
                     observed: Sequence[np.ndarray]) -> np.ndarray:
    """Combine per-storm observation masks into a catalog's data-validity mask.

    A grid cell is valid when at least one storm whose footprint covers it holds data there at
    one step or more; a cell outside every footprint is not valid. This is the ``data_valid``
    mask that ``stochastics.catalog.readers.read_stormhub_catalog`` derives from the missing-data
    markers of a stormhub build's DSS files, and the mask to store with
    ``stochastics.catalog.blob.write_blob`` for ``stochastics.geometry.CellWeightMask.restrict``.

    Parameters
    ----------
    grid : stochastics.geometry.Grid
        Catalog grid.
    footprints : sequence of tuple of int
        ``(footprint_row, footprint_column)`` of each storm on ``grid``.
    observed : sequence of numpy.ndarray
        One ``(rows, columns)`` mask per storm, parallel to ``footprints``, row 0 at the bottom,
        true for each footprint cell that holds data at one step or more; nonzero values count
        as true.

    Returns
    -------
    numpy.ndarray
        Boolean ``(rows, columns)`` array on ``grid``, row 0 at the bottom.

    Raises
    ------
    ValueError
        If ``footprints`` and ``observed`` differ in length, a footprint index is not an integer,
        a mask is not two-dimensional, or a mask does not lie wholly on the grid.

    See Also
    --------
    covering_grid : Derive the grid and the footprints from storm extents.
    """
    footprint_list = list(footprints)
    masks = list(observed)
    if len(footprint_list) != len(masks):
        raise ValueError(f"footprints holds {len(footprint_list)} entries but observed holds {len(masks)}.")
    valid = np.zeros(grid.shape, dtype=bool)
    for index, (footprint, mask) in enumerate(zip(footprint_list, masks)):
        row, column = (_integer(value, f"footprint {index} index") for value in footprint)
        array = np.asarray(mask).astype(bool)
        if array.ndim != 2:
            raise ValueError(f"Observation mask {index} must be two-dimensional; got shape {array.shape}.")
        if row < 0 or column < 0 or row + array.shape[0] > grid.rows or column + array.shape[1] > grid.columns:
            raise ValueError(f"Observation mask {index} of shape {array.shape} at footprint ({row}, {column}) does not "
                             f"lie on the {grid.rows} by {grid.columns} grid.")
        valid[row:row + array.shape[0], column:column + array.shape[1]] |= array
    return valid


def _statistics_date(value: object) -> datetime:
    """Parse a statistics-row storm date given as a datetime or as text in a stormhub layout."""
    if isinstance(value, datetime):
        return _storm_date(value.replace(tzinfo=None) if value.tzinfo is not None else value, "storm_date")
    if not isinstance(value, str):
        raise ValueError(f"storm_date must be text or a datetime.datetime; got {value!r}.")
    text = value.strip()
    text = text[:-1] if text.endswith("Z") else text
    for layout in _STATISTICS_DATE_FORMATS:
        try:
            return datetime.strptime(text, layout)
        except ValueError:
            continue
    raise ValueError(f"storm_date {value!r} is not in a recognized layout such as 2015-12-07T00.")


def _row_number(value: object, name: str) -> float:
    """Return a finite binary64 value from a statistics-row field given as text or as a number."""
    if isinstance(value, str):
        try:
            number = float(value.strip())
        except ValueError:
            raise ValueError(f"The statistics row field {name} is not a number; got {value!r}.") from None
        if not math.isfinite(number):
            raise ValueError(f"The statistics row field {name} must be finite; got {value!r}.")
        return number
    return _finite(value, name)


@cache
def _geographic_transformer(crs_token: str) -> Any:
    """Return the cached transformer from EPSG:4326 longitude and latitude to ``crs_token``."""
    import pyproj  # the catalogs extra

    return pyproj.Transformer.from_crs("EPSG:4326", crs_token, always_xy=True)


def stormhub_source_fields(row: Mapping[str, Any], grid: Grid, *,
                           transformer: Any | None = None) -> SourceFields:
    """Derive a storm's date, source depth, and source cell from a stormhub statistics row.

    The source basin-average depth is the row's ``mean``. The source cell is the catalog
    grid cell that contains the row's centroid, ``(x, y)`` in longitude and latitude,
    projected to the grid's coordinate reference system with one scalar ``pyproj``
    transform and located with ``Grid.cell_containing``. These are the steps and the
    arithmetic by which ``stochastics.catalog.readers.read_stormhub_catalog`` derives
    ``source_basin_average_depth``, ``source_row``, and ``source_column`` from a stormhub
    item, so a catalog assembled from extracted blocks and statistics rows carries the
    metadata of the catalog read from the build's DSS files.

    Parameters
    ----------
    row : mapping
        Statistics row with at least the keys ``storm_date``, ``mean``, ``x``, and ``y``,
        for example a row that ``csv.DictReader`` returns from a stormhub
        ``storm-stats.csv`` file. ``storm_date`` is a ``datetime.datetime`` or text such as
        ``"2015-12-07T00"``, ``"2015-12-07T00:00:00"``, or ``"2015-12-07"``; ``mean`` is the
        watershed mean in inches, as text such as ``"15.91"`` or as a number; ``x`` and
        ``y`` are the centroid longitude and latitude in degrees, as text or as numbers.
    grid : stochastics.geometry.Grid
        Catalog grid. Its ``crs`` token must name a coordinate reference system that
        ``pyproj`` recognizes, such as ``"EPSG:5070"``.
    transformer : pyproj.Transformer, optional
        Transformer from EPSG:4326 to the grid's coordinate reference system, built with
        ``always_xy=True``. None, the default, uses
        ``pyproj.Transformer.from_crs("EPSG:4326", grid.crs, always_xy=True)``, built
        once per CRS token and reused.

    Returns
    -------
    SourceFields
        The storm date, the source basin-average depth in inches, and the source cell,
        which is not clamped to the grid.

    Raises
    ------
    ValueError
        If a required key is missing, ``storm_date`` is not in a recognized layout, or
        ``mean``, ``x``, or ``y`` is not a finite number.
    ImportError
        If ``transformer`` is None and ``pyproj`` is not installed.
    pyproj.exceptions.CRSError
        If ``transformer`` is None and ``pyproj`` does not recognize ``grid.crs``.

    See Also
    --------
    stochastics.catalog.readers.read_stormhub_catalog : Read a stormhub build from its DSS files.

    Notes
    -----
    A stormhub 0.5.0 build writes each item's ``aorc:statistics`` mean and point geometry
    from the storm's statistics row, and the row's text and the item's JSON numbers parse
    to identical binary64 values. Section 9.5, "stormhub-compatible content", of the forcing
    contracts specifies this metadata.
    """
    missing = [key for key in ("storm_date", "mean", "x", "y") if key not in row]
    if missing:
        raise ValueError(f"The statistics row lacks the keys {missing}.")
    storm_date = _statistics_date(row["storm_date"])
    depth = _row_number(row["mean"], "mean")
    longitude = _row_number(row["x"], "x")
    latitude = _row_number(row["y"], "y")
    if transformer is None:
        transformer = _geographic_transformer(grid.crs)
    x, y = transformer.transform(longitude, latitude)
    source_row, source_column = grid.cell_containing(_finite(x, "x"), _finite(y, "y"))
    return SourceFields(storm_date, depth, source_row, source_column)


class _CatalogContent(NamedTuple):
    """Validated catalog content in catalog order, shared by the assembler and the blob writer."""

    grid: Grid
    storms: tuple[StormBlock, ...]
    exposure_years: tuple[float, ...]
    record_years: float
    duration_hours: float
    time_separation_hours: float
    arrival_rate: float
    arrival_rate_source: str
    nominal_occurrence: np.ndarray | None
    climatology_adjustment: np.ndarray | None


def _dense_grid(values: np.ndarray | None, grid: Grid, name: str) -> np.ndarray | None:
    """Return an optional dense grid as a flat C-contiguous little-endian float64 array, row 0 at the bottom."""
    if values is None:
        return None
    array = np.asarray(values, dtype=np.float64)
    if array.ndim == 2:
        if array.shape != grid.shape:
            raise ValueError(f"The {name} grid shape {array.shape} must be (rows, columns) = {grid.shape}.")
        array = array.reshape(-1)
    elif array.ndim != 1:
        raise ValueError(f"The {name} grid must be flat or (rows, columns); got {array.ndim} dimensions.")
    return np.ascontiguousarray(array, dtype="<f8")


def _catalog_model(storm_count: int, record_years: float, duration_hours: float, time_separation_hours: float | None,
                   arrival_rate: float | None, arrival_rate_source: str) -> tuple[float, float, float, float, str]:
    """Validate the record length, durations, and arrival rate of a catalog of ``storm_count`` storms.

    Returns ``(record_years, duration_hours, time_separation_hours, arrival_rate, arrival_rate_source)``
    with the defaults resolved.
    """
    years = _finite(record_years, "record_years")
    if years <= 0.0:
        raise ValueError(f"record_years must be positive; got {years!r}.")
    duration = _finite(duration_hours, "duration_hours")
    separation = duration if time_separation_hours is None else _finite(time_separation_hours,
                                                                         "time_separation_hours")
    from stochastics.catalog.catalog import ARRIVAL_RATE_SOURCES  # noqa: PLC0415 - the catalog package imports this module

    if arrival_rate_source not in ARRIVAL_RATE_SOURCES:
        raise ValueError(f"arrival_rate_source must be one of {ARRIVAL_RATE_SOURCES}; got {arrival_rate_source!r}.")
    if arrival_rate is None:
        if arrival_rate_source != "record_count":
            raise ValueError("An arrival rate of None takes the storm count divided by record_years, whose source "
                             "must be 'record_count'.")
        rate = storm_count / years
    else:
        if arrival_rate_source == "record_count":
            raise ValueError("An explicit arrival rate must declare 'calibrated' or 'user_specified' provenance.")
        rate = _finite(arrival_rate, "arrival_rate")
    return years, duration, separation, rate, arrival_rate_source


def _catalog_content(grid: Grid, storms: Sequence[StormBlock], record_years: float,
                     duration_hours: float, time_separation_hours: float | None, arrival_rate: float | None,
                     arrival_rate_source: str, nominal_occurrence: np.ndarray | None,
                     climatology_adjustment: np.ndarray | None) -> _CatalogContent:
    """Validate catalog content, sort the storms into catalog order, and resolve the defaults."""
    grid = _catalog_grid(grid)
    ordered = tuple(catalog_order(storms))
    if not ordered:
        raise ValueError("A catalog needs at least one storm.")
    years, duration, separation, rate, source = _catalog_model(len(ordered), record_years, duration_hours,
                                                               time_separation_hours, arrival_rate, arrival_rate_source)
    exposures = tuple(years if storm.exposure_years is None else storm.exposure_years for storm in ordered)
    return _CatalogContent(grid, ordered, exposures, years, duration, separation, rate, source,
                           _dense_grid(nominal_occurrence, grid, "nominal-occurrence"),
                           _dense_grid(climatology_adjustment, grid, "climatology-adjustment"))


def assemble_catalog(grid: Grid, storms: Sequence[StormBlock], record_years: float, *,
                     duration_hours: float = 72.0, time_separation_hours: float | None = None,
                     arrival_rate: float | None = None, arrival_rate_source: str = "record_count",
                     nominal_occurrence: np.ndarray | None = None,
                     climatology_adjustment: np.ndarray | None = None) -> StormCatalog:
    """Build a ``StormCatalog`` from a grid and extracted storm blocks.

    The storms enter the catalog in catalog order, so the catalog's content fingerprint does
    not depend on the order of ``storms``. A storm without exposure years takes
    ``record_years``. With ``arrival_rate=None`` the catalog takes the storm count divided by
    ``record_years`` as the rate, with ``"record_count"`` provenance.

    Parameters
    ----------
    grid : stochastics.geometry.Grid
        Grid shared by every storm footprint: a finite origin, finite positive cell
        sizes, from 1 to 2**31 - 1 rows and columns, and a non-empty CRS token.
    storms : sequence of StormBlock
        Storms in any order, at least one. Either every storm or no storm carries a source
        rank, and no two storms share a source rank.
    record_years : float
        Length of the precipitation record the storms were identified in, in years; finite
        and positive.
    duration_hours : float, default 72.0
        Storm duration used to identify the storms, in hours; finite.
    time_separation_hours : float, optional
        Separation used to keep identified storms distinct, in hours; finite. None, the
        default, uses ``duration_hours``.
    arrival_rate : float, optional
        Arrival rate of catalog storms, in storms per year; finite. None, the default, uses
        the storm count divided by ``record_years``.
    arrival_rate_source : {"record_count", "calibrated", "user_specified"}, default "record_count"
        Provenance of the arrival rate. ``"record_count"`` is required when
        ``arrival_rate`` is None and not allowed otherwise.
    nominal_occurrence : numpy.ndarray, optional
        Relative likelihood of transposing a storm to each grid cell, as a
        ``(rows, columns)`` array with row 0 at the bottom or a flat row-major array.
    climatology_adjustment : numpy.ndarray, optional
        Per-cell multiplier applied to transposed depths, in the layouts of
        ``nominal_occurrence``.

    Returns
    -------
    stochastics.catalog.StormCatalog
        The immutable catalog, whose ``content_fingerprint`` equals the reference
        ``ContentFingerprint`` of the same content.

    Raises
    ------
    ValueError
        If ``storms`` is empty or violates the rules of ``catalog_order``; if
        ``record_years`` is not finite and positive; if a duration, separation, or rate is
        not finite; if ``arrival_rate`` and ``arrival_rate_source`` are inconsistent; or if
        a dense grid has the wrong shape.

    See Also
    --------
    stochastics.catalog.blob.write_blob : Write the same content to a catalog blob.
    stochastics.catalog.blob.catalog_fingerprint : Compute the catalog's fingerprint from the blocks.

    Notes
    -----
    ``catalog.validate()`` reports content a catalog cannot use, such as negative depths,
    footprints outside the grid, or a non-positive step length.
    """
    content = _catalog_content(grid, storms, record_years, duration_hours, time_separation_hours, arrival_rate,
                               arrival_rate_source, nominal_occurrence, climatology_adjustment)
    from stochastics.catalog.catalog import StormCatalog  # the catalog package imports this module
    from stochastics.catalog.storm import CatalogStorm
    catalog_storms = [
        CatalogStorm(storm.block, storm.footprint_row, storm.footprint_column, storm.step_hours, storm.storm_date,
                     storm.source_row, storm.source_column, storm.source_basin_average_depth, exposure)
        for storm, exposure in zip(content.storms, content.exposure_years)
    ]
    explicit_rate = None if content.arrival_rate_source == "record_count" else content.arrival_rate
    return StormCatalog(content.grid,
                        catalog_storms, content.record_years, content.duration_hours, content.time_separation_hours,
                        content.nominal_occurrence, content.climatology_adjustment, explicit_rate,
                        content.arrival_rate_source)


# Forced storm dates -------------------------------------------------------------------------------------------------

FORCED_DATE_MODES = ("enter", "replace-candidates")
"""How forced dates select storms: ``"enter"`` puts every forced storm in the catalog and fills the rest
with ranked storms; ``"replace-candidates"`` ranks the forced windows alone and cuts them to the
catalog size, as storm-cloud's ``specific_dates`` and stormhub's ``new_collection`` do."""

FORCED_WINDOW_RULE = ("largest statistics-row mean among the window starts in the inclusive window; "
                      "ties go to the earliest start")
"""The rule that picks the start of a forced date given as a window, recorded in every forced-storms record."""

ARRIVAL_RATE_RULES = ("statistical", "record-count")
"""Arrival-rate rules of a catalog with forced storms: ``"statistical"`` counts only the storms that
``statistical_storm_mask`` keeps; ``"record-count"`` counts every catalog storm."""

FORCED_STORMS_CONTRACT = "stochastics.forcing.forced-storms"
"""Contract identifier of the forced-storms record written beside a catalog blob."""

FORCED_STORMS_VERSION = "1.0"
"""Version written for the forced-storms contract; readers accept major version 1."""

_FORCED_LAYOUTS = ("%Y-%m-%dT%H:%M:%S", "%Y-%m-%dT%H", "%Y-%m-%d")
_FORCED_SUFFIX = "-forced.json"
_SECONDS_PER_HOUR = 3600


def _forced_start(text: str, where: str) -> np.datetime64:
    """Return one endpoint of a forced date as a whole-hour ``datetime64[s]``, or raise ValueError naming it."""
    for layout in _FORCED_LAYOUTS:
        try:
            moment = datetime.strptime(text, layout)
        except ValueError:
            continue
        stamp = np.datetime64(moment, "s")
        if int(stamp.astype(np.int64)) % _SECONDS_PER_HOUR:
            raise ValueError(f"{where}: {text!r} is not a whole hour; a forced date names a window start.")
        return stamp
    raise ValueError(f"{where}: {text!r} is not a date in a recognized layout such as 2015-12-07, 2015-12-07T06, "
                     "2015-12-07T06:00:00, or a window 2015-12-06T00/2015-12-08T00.")


@dataclass(frozen=True)
class ForcedDate:
    """One forced storm date: an exact window start, or an inclusive window of starts to search.

    Parameters
    ----------
    text : str
        The forced date as given, without surrounding white space.
    first_start : numpy.datetime64
        Earliest window start the date admits, a whole hour as ``datetime64[s]``.
    last_start : numpy.datetime64
        Latest window start the date admits, a whole hour not before ``first_start``; equal to
        ``first_start`` for an exact start.
    """

    text: str
    first_start: np.datetime64
    last_start: np.datetime64

    @property
    def is_window(self) -> bool:
        """True when the date admits more than one window start."""
        return bool(self.last_start != self.first_start)


def parse_forced_dates(values: str | Iterable[str]) -> tuple[ForcedDate, ...]:
    """Parse forced storm dates.

    Each date is an exact window start or a window of starts written ``<first>/<last>``, both
    ends included. A start is written ``YYYY-MM-DD`` (the 00 hour, as storm-cloud reads its
    ``specific_dates``), ``YYYY-MM-DDTHH``, or ``YYYY-MM-DDTHH:MM:SS`` with zero minutes and
    seconds. Starts are naive and UTC by convention, the convention of the statistics tables.

    Parameters
    ----------
    values : str or iterable of str
        The dates: an iterable of date strings, or one string holding a JSON array of date
        strings (storm-cloud's ``specific_dates`` attribute) or a comma-separated list.

    Returns
    -------
    tuple of ForcedDate
        The dates in the order given, at least one.

    Raises
    ------
    ValueError
        If no date is given, a date is not in a recognized layout or is not a whole hour, a
        window ends before it begins, or the same start or window is given twice (in any of its
        layouts).
    """
    if isinstance(values, str):
        text = values.strip()
        if text.startswith("["):
            try:
                items = json.loads(text)
            except json.JSONDecodeError as error:
                raise ValueError(f"The forced dates are not a valid JSON array: {error}") from None
            if not isinstance(items, list) or not all(isinstance(item, str) for item in items):
                raise ValueError("A JSON array of forced dates must hold only strings.")
        else:
            items = text.split(",") if text else []
    else:
        items = list(values)
    dates: list[ForcedDate] = []
    for position, item in enumerate(items, start=1):
        if not isinstance(item, str):
            raise ValueError(f"Forced date {position} must be a string; got {item!r}.")
        stripped = item.strip()
        where = f"forced date {position}"
        first_text, separator, last_text = stripped.partition("/")
        first = _forced_start(first_text.strip(), where)
        last = _forced_start(last_text.strip(), where) if separator else first
        if last < first:
            raise ValueError(f"{where}: the window {stripped!r} ends before it begins.")
        # Compared by value: "2015-12-07" and "2015-12-07T00" name the same start.
        same = next((date for date in dates if (date.first_start, date.last_start) == (first, last)), None)
        if same is not None:
            also = "" if same.text == stripped else f", the same starts as {same.text!r}"
            raise ValueError(f"{where} repeats {stripped!r}{also}.")
        dates.append(ForcedDate(stripped, first, last))
    if not dates:
        raise ValueError("At least one forced date is required.")
    return tuple(dates)


def _start_array(values: object, name: str) -> np.ndarray:
    """Return a one-dimensional ``datetime64[s]`` array without NaT, or raise ValueError naming it."""
    array = np.asarray(values)
    if array.ndim != 1 or array.dtype.kind != "M":
        raise ValueError(f"{name} must be a one-dimensional datetime64 array; got {array.dtype} with shape "
                         f"{array.shape}.")
    array = array.astype("datetime64[s]")
    if np.isnat(array).any():
        raise ValueError(f"{name} holds NaT.")
    return array


def _hour_label(start: np.datetime64) -> str:
    """Return a window start as ``YYYY-MM-DDTHH``."""
    return np.datetime_as_string(start, unit="h")


def resolve_forced_dates(forced: Sequence[ForcedDate], starts: np.ndarray, means: np.ndarray) -> np.ndarray:
    """Return the statistics row that each forced date selects.

    An exact start selects the row with that start. A window selects, among the rows whose
    start lies in the window (both ends included), the row with the largest mean; equal means
    go to the earliest start (``FORCED_WINDOW_RULE``). Only the rows of the table are
    searched, so a window searches the starts the statistics were computed for.

    Parameters
    ----------
    forced : sequence of ForcedDate
        The forced dates, for example from ``parse_forced_dates``.
    starts : numpy.ndarray
        One-dimensional ``datetime64`` window starts of the statistics rows, in any order.
    means : numpy.ndarray
        One-dimensional finite watershed means aligned with ``starts``.

    Returns
    -------
    numpy.ndarray
        One int64 row index per forced date, in the order of ``forced``.

    Raises
    ------
    ValueError
        If the arrays are malformed, a forced date selects no row, or the start it selects
        has more than one row; the message names the date.
    """
    row_starts = _start_array(starts, "starts")
    row_means = np.asarray(means, dtype=np.float64)
    if row_means.shape != row_starts.shape or not np.isfinite(row_means).all():
        raise ValueError("means must hold one finite value per start.")
    chosen = np.empty(len(forced), dtype=np.int64)
    for position, date in enumerate(forced):
        if not isinstance(date, ForcedDate):
            raise ValueError(f"Forced date {position + 1} must be a ForcedDate; got {type(date).__name__}.")
        inside = np.flatnonzero((row_starts >= date.first_start) & (row_starts <= date.last_start))
        if inside.size == 0:
            kind = "window" if date.is_window else "start"
            raise ValueError(f"The forced date {date.text!r} names a {kind} that no statistics row has; compute "
                             "statistics that include it first.")
        best = int(inside[np.lexsort((row_starts[inside], -row_means[inside]))[0]])
        if np.count_nonzero(row_starts == row_starts[best]) > 1:
            raise ValueError(f"The statistics table holds more than one row for {_hour_label(row_starts[best])}, the "
                             f"start of the forced date {date.text!r}.")
        chosen[position] = best
    return chosen


def forced_candidate_mask(forced: Sequence[ForcedDate], starts: np.ndarray) -> np.ndarray:
    """Return the statistics rows that the forced dates admit as candidate windows.

    This is the ``"replace-candidates"`` mode: the admitted rows, every row whose start equals
    an exact forced start or lies in a forced window, replace the candidate set, which is then
    ranked and cut to the catalog size like any scan, so a forced date can still be left out.

    Parameters
    ----------
    forced : sequence of ForcedDate
        The forced dates.
    starts : numpy.ndarray
        One-dimensional ``datetime64`` window starts of the statistics rows.

    Returns
    -------
    numpy.ndarray
        Boolean mask over the rows.

    Raises
    ------
    ValueError
        If ``starts`` is malformed or a forced date admits no row.
    """
    row_starts = _start_array(starts, "starts")
    mask = np.zeros(row_starts.shape, dtype=bool)
    for date in forced:
        inside = (row_starts >= date.first_start) & (row_starts <= date.last_start)
        if not inside.any():
            raise ValueError(f"The forced date {date.text!r} admits no statistics row; compute statistics that "
                             "include it first.")
        mask |= inside
    return mask


@dataclass(frozen=True, eq=False)
class ForcedSelection:
    """The storms of a catalog built with forced dates: forced storms first, then the ranked fill in rank order.

    Parameters
    ----------
    starts : numpy.ndarray
        Window starts as ``datetime64[s]``, one per catalog storm.
    source_ranks : numpy.ndarray
        Int64 source ranks: a storm's period-of-record rank in the ranking, or, for a forced
        storm the ranking does not hold, the ranking's largest rank plus the storm's position
        among such storms in start order.
    forced : numpy.ndarray
        Boolean flags, true for a forced storm.
    would_have_ranked : numpy.ndarray
        Boolean flags, true for every ranked (fill) storm and for a forced storm whose start is
        that of a storm of rank 1 through ``top`` or lies fewer than ``separation_hours`` hours
        from one (the forced storm displaces it and counts in its place). For a fill storm the flag means that the storm
        came from the ranking, not that its rank is at most ``top``: when forced storms displace
        ranked ones, the fill walks past rank ``top``, and those fill storms are still flagged
        true and counted by ``statistical``. Only a forced storm's flag compares with ``top``.
    forced_dates : tuple
        The forced date text that selected each forced storm, None for a ranked storm.
    top : int
        Number of catalog storms.
    separation_hours : int
        Smallest start separation, in hours, between a forced storm and any other catalog storm.
    """

    starts: np.ndarray
    source_ranks: np.ndarray
    forced: np.ndarray
    would_have_ranked: np.ndarray
    forced_dates: tuple
    top: int
    separation_hours: int

    @property
    def statistical(self) -> np.ndarray:
        """Boolean flags of the storms that rate and seasonality statistics count: not forced, or would have ranked."""
        return ~self.forced | self.would_have_ranked


def select_forced_storms(forced: Sequence[ForcedDate], stats_starts: np.ndarray, stats_means: np.ndarray,
                         ranking_starts: np.ndarray, ranking_ranks: np.ndarray, *, top: int,
                         separation_hours: int) -> ForcedSelection:
    """Select a catalog of ``top`` storms that holds every forced storm, filled with ranked storms.

    Each forced date selects its window start with ``resolve_forced_dates``, so a forced
    storm is extracted exactly as a ranked one: the same window, the same statistics row. The
    ranking is then walked in rank order, and each ranked storm fills the catalog unless its
    start is that of a forced storm or lies fewer than ``separation_hours`` hours from one,
    until the catalog holds ``top`` storms. A forced storm would have ranked when its start is that
    of a storm of rank 1 through ``top``, or lies fewer than ``separation_hours`` hours from one: that
    ranked storm is then left out for the forced one, which counts in the statistics in its place.

    Parameters
    ----------
    forced : sequence of ForcedDate
        The forced dates, at most ``top``.
    stats_starts : numpy.ndarray
        Window starts of the statistics rows.
    stats_means : numpy.ndarray
        Watershed means of the statistics rows.
    ranking_starts : numpy.ndarray
        Window starts of the ranked storms.
    ranking_ranks : numpy.ndarray
        Positive distinct integer period-of-record ranks aligned with ``ranking_starts``.
    top : int
        Number of catalog storms; positive.
    separation_hours : int
        Smallest start separation, in hours, between a forced storm and any other catalog
        storm; positive, usually the storm duration, so that no forced window shares an hour
        with another catalog window.

    Returns
    -------
    ForcedSelection
        The selected storms.

    Raises
    ------
    ValueError
        If an input is malformed; more forced dates are given than ``top``; two forced dates
        select the same start or starts closer than ``separation_hours``; or the ranking
        cannot fill the catalog.
    """
    count = operator.index(top)
    separation = operator.index(separation_hours)
    if count < 1 or separation < 1:
        raise ValueError(f"top and separation_hours must be positive; got {count} and {separation}.")
    dates = tuple(forced)
    if len(dates) > count:
        raise ValueError(f"{len(dates)} forced dates do not fit in a catalog of {count} storms.")
    row_starts = _start_array(stats_starts, "stats_starts")
    rows = resolve_forced_dates(dates, row_starts, stats_means)
    forced_starts = row_starts[rows]
    forced_seconds = forced_starts.astype(np.int64)
    forced_hours = forced_seconds // _SECONDS_PER_HOUR
    for first in range(len(dates)):
        for second in range(first + 1, len(dates)):
            gap = abs(int(forced_hours[first]) - int(forced_hours[second]))
            if gap < separation:
                raise ValueError(f"The forced dates {dates[first].text!r} and {dates[second].text!r} select the starts "
                                 f"{_hour_label(forced_starts[first])} and {_hour_label(forced_starts[second])}, "
                                 f"{gap} hours apart, fewer than the {separation} that separate catalog storms.")
    ranked_starts = _start_array(ranking_starts, "ranking_starts")
    ranks = np.asarray(ranking_ranks)
    if ranks.shape != ranked_starts.shape or ranks.dtype.kind not in "iu" or (ranks.size and int(ranks.min()) < 1):
        raise ValueError("ranking_ranks must hold one positive integer rank per ranked start.")
    if np.unique(ranks).size != ranks.size or np.unique(ranked_starts).size != ranked_starts.size:
        raise ValueError("The ranking repeats a rank or a window start.")
    ranked_seconds = ranked_starts.astype(np.int64)
    rank_of = {int(start): int(rank) for start, rank in zip(ranked_seconds.tolist(), ranks.tolist())}
    top_starts = {start for start, rank in rank_of.items() if rank <= count}
    fill: list[int] = []
    for index in np.argsort(ranks, kind="stable").tolist():
        if len(dates) + len(fill) == count:
            break
        hour = int(ranked_seconds[index]) // _SECONDS_PER_HOUR
        if len(dates) and np.any(np.abs(forced_hours - hour) < separation):
            continue
        fill.append(index)
    if len(dates) + len(fill) < count:
        raise ValueError(f"The ranking supplies {len(fill)} storms beside the {len(dates)} forced storms, fewer than "
                         f"the {count - len(dates)} that a catalog of {count} storms needs.")
    largest = int(ranks.max()) if ranks.size else 0
    unranked = sorted((int(start), position) for position, start in enumerate(forced_seconds.tolist())
                      if int(start) not in rank_of)
    extra = {position: largest + offset for offset, (_, position) in enumerate(unranked, start=1)}
    forced_ranks = [rank_of[int(start)] if int(start) in rank_of else extra[position]
                    for position, start in enumerate(forced_seconds.tolist())]
    starts = np.concatenate([forced_starts, ranked_starts[fill]]).astype("datetime64[s]")
    source_ranks = np.array(forced_ranks + [int(rank) for rank in ranks[fill].tolist()], dtype=np.int64)
    flags = np.zeros(count, dtype=bool)
    flags[:len(dates)] = True
    # A forced storm would have ranked when it is a top storm or displaces one: a storm of rank 1 through
    # ``top`` that starts fewer than ``separation`` hours from it is left out for it, so it counts in its place.
    top_hours = np.array(sorted(top_starts), dtype=np.int64) // _SECONDS_PER_HOUR
    would = np.ones(count, dtype=bool)
    would[:len(dates)] = [bool(np.any(np.abs(top_hours - hour) < separation)) for hour in forced_hours.tolist()]
    texts = tuple(date.text for date in dates) + (None,) * len(fill)
    for array in (starts, source_ranks, flags, would):
        array.setflags(write=False)
    return ForcedSelection(starts, source_ranks, flags, would, texts, count, separation)


@dataclass(frozen=True)
class ForcedStorm:
    """One catalog storm of a forced-storms record.

    Parameters
    ----------
    storm_date : datetime.datetime
        The storm's window start, a naive datetime with whole seconds.
    source_rank : int or None
        The storm's source rank in the catalog blob, or None.
    forced : bool
        True for a storm that entered the catalog because a forced date named it.
    forced_date : str or None
        The forced date text that named or admitted the storm, or None.
    would_have_ranked : bool
        For a forced storm, True when its start is that of a storm of rank 1 through ``top`` or
        lies fewer than the separation from one (the forced storm displaces it). A storm that is not forced came
        from the ranking and is always True, even a fill storm ranked below ``top`` that entered
        because forced storms displaced ranked ones.
    """

    storm_date: datetime
    source_rank: int | None
    forced: bool
    forced_date: str | None
    would_have_ranked: bool

    @property
    def statistical(self) -> bool:
        """True when rate and seasonality statistics count the storm: not forced, or would have ranked."""
        return (not self.forced) or self.would_have_ranked


@dataclass(frozen=True)
class ForcedStormsRecord:
    """The record of the forced storms of a catalog, kept beside its blob (``stochastics.forcing.forced-storms``).

    Parameters
    ----------
    content_fingerprint : str
        Content fingerprint of the catalog the record describes.
    mode : {"enter", "replace-candidates"}
        How the forced dates selected storms; see ``FORCED_DATE_MODES``.
    forced_dates : tuple of str
        The forced dates as given.
    top : int
        Number of storms the catalog was asked to hold.
    separation_hours : int
        Separation between a forced storm and any other catalog storm, in hours.
    arrival_rate_rule : {"statistical", "record-count"}
        Which storms the catalog's declared arrival rate counts.
    statistical_arrival_rate : float
        The exposure sum of the storms that ``statistical_storm_mask`` keeps, in storms per year.
    storms : tuple of ForcedStorm
        One entry per catalog storm, in catalog order.
    window_rule : str, default FORCED_WINDOW_RULE
        The rule that picks a forced window's start.

    Raises
    ------
    ValueError
        If the fingerprint is malformed, ``mode`` or ``arrival_rate_rule`` is not a listed
        token, ``storms`` is empty or holds another type, or the rate is not finite.
    """

    content_fingerprint: str
    mode: str
    forced_dates: tuple
    top: int
    separation_hours: int
    arrival_rate_rule: str
    statistical_arrival_rate: float
    storms: tuple
    window_rule: str = FORCED_WINDOW_RULE

    def __post_init__(self) -> None:
        """Validate the fields and store tuples and a Python float."""
        if not is_sha256(self.content_fingerprint):
            raise ValueError("content_fingerprint must be 64 lower-case hexadecimal characters.")
        if self.mode not in FORCED_DATE_MODES:
            raise ValueError(f"mode must be one of {FORCED_DATE_MODES}; got {self.mode!r}.")
        if self.arrival_rate_rule not in ARRIVAL_RATE_RULES:
            raise ValueError(f"arrival_rate_rule must be one of {ARRIVAL_RATE_RULES}; got {self.arrival_rate_rule!r}.")
        storms = tuple(self.storms)
        if not storms or not all(isinstance(storm, ForcedStorm) for storm in storms):
            raise ValueError("storms must hold at least one ForcedStorm.")
        object.__setattr__(self, "storms", storms)
        object.__setattr__(self, "forced_dates", tuple(self.forced_dates))
        object.__setattr__(self, "statistical_arrival_rate",
                           _finite(self.statistical_arrival_rate, "statistical_arrival_rate"))

    def to_dict(self) -> dict[str, Any]:
        """Return the record as its JSON document.

        Returns
        -------
        dict
            The document with ``contract`` and ``version``; storm dates are
            ``YYYY-MM-DDTHH:MM:SS`` text.
        """
        return {
            "contract": FORCED_STORMS_CONTRACT, "version": FORCED_STORMS_VERSION,
            "content_fingerprint": self.content_fingerprint, "mode": self.mode,
            "forced_dates": list(self.forced_dates), "window_rule": self.window_rule, "top": self.top,
            "separation_hours": self.separation_hours, "arrival_rate_rule": self.arrival_rate_rule,
            "statistical_arrival_rate": self.statistical_arrival_rate,
            "storms": [{"storm_date": storm.storm_date.isoformat(timespec="seconds"), "source_rank": storm.source_rank,
                        "forced": storm.forced, "forced_date": storm.forced_date,
                        "would_have_ranked": storm.would_have_ranked, "statistical": storm.statistical}
                       for storm in self.storms],
        }


def forced_storms_path(blob_path: str | os.PathLike[str]) -> Path:
    """Return the path of the forced-storms record of a catalog blob: ``<name>.catalog-forced.json`` beside it.

    Parameters
    ----------
    blob_path : str or os.PathLike
        The catalog blob.

    Returns
    -------
    pathlib.Path
        The record's path.
    """
    blob = Path(blob_path)
    return blob.with_name(blob.name + _FORCED_SUFFIX)


def write_forced_storms(path: str | os.PathLike[str], record: ForcedStormsRecord) -> Path:
    """Write a forced-storms record as JSON, atomically.

    The JSON has sorted keys, two-space indentation, shortest round-trip floats, and a final
    LF, in UTF-8. A catalog built without forced dates has no record, and a blob's bytes never
    depend on its record.

    Parameters
    ----------
    path : str or os.PathLike
        Destination, conventionally ``forced_storms_path(blob)``.
    record : ForcedStormsRecord
        The record.

    Returns
    -------
    pathlib.Path
        The written path.

    Raises
    ------
    ValueError
        If ``record`` is not a ``ForcedStormsRecord``.
    OSError
        If the file cannot be written.
    """
    if not isinstance(record, ForcedStormsRecord):
        raise ValueError(f"record must be a ForcedStormsRecord; got {type(record).__name__}.")
    target = Path(path)
    text = json.dumps(record.to_dict(), indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False) + "\n"
    write_atomically(target, text.encode("utf-8"))
    return target


def read_forced_storms(path: str | os.PathLike[str]) -> ForcedStormsRecord:
    """Read a forced-storms record.

    Unknown fields of a newer minor version are ignored.

    Parameters
    ----------
    path : str or os.PathLike
        A file written by ``write_forced_storms``.

    Returns
    -------
    ForcedStormsRecord
        The record.

    Raises
    ------
    ValueError
        If the file is not JSON, names another contract or major version, or lacks or
        mistypes a field.
    OSError
        If the file cannot be read.
    """
    source = Path(path)
    try:
        document = json.loads(source.read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        raise ValueError(f"{source} is not valid JSON: {error}") from None
    if not isinstance(document, dict) or document.get("contract") != FORCED_STORMS_CONTRACT:
        raise ValueError(f"{source} is not a {FORCED_STORMS_CONTRACT} record.")
    version = document.get("version")
    if not isinstance(version, str) or version.split(".")[0] != FORCED_STORMS_VERSION.split(".")[0]:
        raise ValueError(f"{source} has version {version!r}; this reader implements major version 1.")
    try:
        storms = tuple(ForcedStorm(datetime.fromisoformat(entry["storm_date"]), entry["source_rank"],
                                   bool(entry["forced"]), entry["forced_date"], bool(entry["would_have_ranked"]))
                       for entry in document["storms"])
        return ForcedStormsRecord(document["content_fingerprint"], document["mode"], tuple(document["forced_dates"]),
                                  int(document["top"]), int(document["separation_hours"]),
                                  document["arrival_rate_rule"], document["statistical_arrival_rate"], storms,
                                  document["window_rule"])
    except (KeyError, TypeError) as error:
        raise ValueError(f"{source} lacks or mistypes a field: {error!r}") from None


def statistical_storm_mask(storms: Sequence[Any], record: ForcedStormsRecord | None) -> np.ndarray:
    """Return which catalog storms rate and seasonality statistics count.

    A forced storm is left out unless it would have ranked anyway; every other storm counts.
    Consumers that compute an arrival rate or a seasonality (month frequencies) from a catalog
    call this with the catalog's storms and the record beside its blob.

    Parameters
    ----------
    storms : sequence
        The catalog's storms in catalog order, objects with a ``storm_date``, for example
        ``StormCatalog.storms`` or ``BlobHeader.storms``.
    record : ForcedStormsRecord or None
        The catalog's forced-storms record, or None for a catalog built without forced dates.

    Returns
    -------
    numpy.ndarray
        One boolean per storm, true for a storm the statistics count; all true when ``record``
        is None.

    Raises
    ------
    ValueError
        If the record describes a different list of storm dates.
    """
    items = list(storms)
    if record is None:
        return np.ones(len(items), dtype=bool)
    dates = [storm.storm_date for storm in items]
    if dates != [entry.storm_date for entry in record.storms]:
        raise ValueError(f"The forced-storms record of catalog {record.content_fingerprint} lists other storm dates than "
                         "the catalog holds.")
    return np.array([entry.statistical for entry in record.storms], dtype=bool)


def statistical_arrival_rate(storms: Sequence[Any], record: ForcedStormsRecord | None) -> float:
    """Return the arrival rate that counts only the storms ``statistical_storm_mask`` keeps.

    The rate is the exposure sum ``sum 1 / exposure_years`` over the kept storms, summed in
    catalog order, the reduction of a record-count catalog's operative rate. With no record it
    equals that operative rate.

    Parameters
    ----------
    storms : sequence
        The catalog's storms in catalog order, objects with ``storm_date`` and
        ``exposure_years``.
    record : ForcedStormsRecord or None
        The catalog's forced-storms record, or None.

    Returns
    -------
    float
        The rate in storms per year.

    Raises
    ------
    ValueError
        If the record describes a different list of storm dates.
    """
    from stochastics.catalog.catalog import _exposure_sum  # the catalog package imports this module

    items = list(storms)
    keep = statistical_storm_mask(items, record)
    return _exposure_sum(float(storm.exposure_years) for storm, kept in zip(items, keep.tolist()) if kept)
