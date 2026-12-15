"""Isopercentile normalization of transposed storms by an Atlas 14 normal grid (the HEC-HMS bias-grid ratio).

A storm moved from its observed cells to new cells is rescaled cell by cell by the ratio of a
precipitation-frequency normal grid (one duration and one statistic of the annual maxima: a quantile, for example
the 72-hour 1-percent Atlas 14 depths, or the mean annual maximum, the index of the index-flood method) at the new
location over the observed location, so a transposed depth keeps the percentile of the local climatology it had
where it fell. A quantile grid keeps it exactly at its own AEP; the mean annual maximum keeps it at every AEP
wherever the two locations share one growth curve (Hosking and Wallis 1997, section 1.3), and assumes no AEP. The
ratio is unit free: the normal grid's units cancel.

**The factorization.** The response kernels keep the watershed fixed and read a storm's collapsed field
under a shifted watershed: cell ``c`` of the watershed reads the storm at its observed cell ``c + d`` for
the placement offset ``d``. The ratio ``A(c) / A(c + d)`` depends on the placement, but it factors into a
per-storm part and a per-cell part: dividing each storm block by the normal grid at its observed cells,
once, and multiplying by the normal grid at the watershed cells, through the catalog's
``climatology_adjustment`` grid (the kernels' ``g``), gives

``g(c) * S(c + d) / A(c + d) = A(c) / A(c + d) * S(c + d)``

for every placement, sub-basin and step. ``normalize_catalog`` builds that catalog, so every consumer of the
kernels (the enumeration, the depth table, the designs and their strata, the analyzer and the arrival-rate
calibrator) sees normalized depths without any change of its own. Storm blocks are float32, so the divided
block is rounded to float32 once: a normalized depth differs from the exact ratio by at most a relative
``2**-24`` per cell, and the identity placement reproduces the observed depths to that precision.

**Who applies the ratio.** The stochastic decisions are always made on normalized depths. The storms handed
to the runoff model are normalized either here (``applied_by="stochastics"``: ``normalized_storm_block``
writes the ratio-scaled block and HEC-HMS must not apply a bias grid) or by HEC-HMS
(``applied_by="hec_hms"``: the raw storm is exported and the normal grid is handed to HEC-HMS unchanged, never
scaled, to apply as its bias grid). ``require_single_application`` refuses a run configuration in which both
sides, or neither, apply the ratio, and ``normalize_catalog`` refuses a catalog that already carries a
climatology adjustment, so the ratio is never applied twice.

**What changes and what does not.** The normalization moves depths only: exposure weights, the valid
placements and the arrival rate of a record-count catalog are the catalog's own, so the return-period caps
stay bit for bit; enumerated depths, depth strata, the geometry ceiling (the largest normalized depth) and a
calibrated arrival rate change. The source basin-average depths (the catalog's identification and ranking
statistic) are kept as recorded.

References: HEC-HMS User's Manual, Utilities, Normalizer (U.S. Army Corps of Engineers, Hydrologic Engineering
Center), https://www.hec.usace.army.mil/confluence/hmsdocs/hmsum/latest/utilities/normalizer, the HEC-HMS tool that
scales precipitation grids by a normal grid. The HEC-HMS storm-transposition bias-grid reading itself is taken from
the HEC-HMS runner's behaviour; no published manual section describing it was found.
"""

from __future__ import annotations

import math
import operator
import os
from collections.abc import Iterable, Iterator, Mapping
from pathlib import Path
from typing import Any

import numpy as np

from stochastics.catalog.catalog import StormCatalog
from stochastics.catalog.storm import CatalogStorm
from stochastics.geometry.grid import Grid
from stochastics.geometry.placements import ValidPlacementRegion
from stochastics.identity import CanonicalStream

__all__ = [
    "APPLIERS",
    "CONTRACT",
    "NORMALIZED_CODECS",
    "OUTSIDE_GRID_POLICIES",
    "PRODUCER",
    "PRODUCER_VERSION",
    "RATIO_DIRECTIONS",
    "STATISTICS",
    "IsopercentileNormalization",
    "NormalGrid",
    "NormalizationApplicationError",
    "NormalizedCatalog",
    "UnfilledTemperatureError",
    "hms_bias_grid",
    "isopercentile_ratio",
    "normalize_blob",
    "normalize_catalog",
    "normalized_shg_grids",
    "normalized_storm_block",
    "require_single_application",
    "require_unnormalized",
    "storm_displacement",
    "storm_reach",
]

APPLIERS: tuple[str, ...] = ("stochastics", "hec_hms")
"""Who applies the ratio to the storms the runoff model reads: this package, or HEC-HMS through its bias grid."""

RATIO_DIRECTIONS: tuple[str, ...] = ("destination_over_source", "source_over_destination")
"""The ratio's orientation: the normal grid at the new location over the observed location (the default, the
HEC-HMS bias-grid reading), or its reciprocal."""

NORMALIZED_CODECS: tuple[str, ...] = ("float32", "zstd-f32")
"""The payloads a normalized blob is written in: float32, or zstd-compressed float32 (lossless, the same fingerprints)."""

OUTSIDE_GRID_POLICIES: tuple[str, ...] = ("refuse", "unit_ratio")
"""What ``normalized_storm_block`` does with a storm cell moved outside the normal grid: refuse, or keep it
unscaled (ratio 1)."""

CONTRACT: str = "stochastics.normalization.isopercentile"
"""The contract identifier of the normalization record; its layout version is ``PRODUCER_VERSION``."""

PRODUCER: str = "isopercentile"
"""The climatology-adjustment producer name a normalization record carries."""

PRODUCER_VERSION: str = "2.0"
"""The version of the normalization record layout. Version 1.0 records, which carry no ``statistic`` and always an AEP,
still read (``from_dict``) and keep their own layout."""

STATISTICS: tuple[str, ...] = ("quantile", "mean-annual-maximum")
"""What a normal grid holds: a frequency depth at one annual exceedance probability (Atlas 14 at 100 years, an AORC
GEV quantile), or the mean annual maximum, the index of the index-flood method (Hosking and Wallis 1997, section 1.3),
which has no exceedance probability of its own."""

_RECORD_FIELDS: tuple[str, ...] = (
    "contract", "producer", "producer_version", "applied_by", "ratio_direction", "normal_grid_fingerprint",
    "normal_grid_source", "normal_grid_file_sha256", "duration_hours", "statistic", "annual_exceedance_probability",
    "normal_grid_units", "source_catalog_fingerprint", "source_rainfall_fingerprint",
    "normalized_catalog_fingerprint", "normalized_rainfall_fingerprint")

_RECORD_FIELDS_1_0: tuple[str, ...] = tuple(name for name in _RECORD_FIELDS if name != "statistic")
"""The fields of a version 1.0 record: no ``statistic``, and the AEP always a probability."""

_MEAN_MARKER: float = float("nan")
"""The binary64 a mean-annual-maximum grid's fingerprint carries where a quantile grid's carries its AEP: no AEP is NaN,
so the two kinds never share a stream, and a quantile grid's fingerprint is the version 1.0 one bit for bit."""


class UnfilledTemperatureError(ValueError):
    """A co-catalog's temperature holds a cell missing on some of a storm's days but not all.

    The ``hour-day-cell`` rule fills such a cell from the hourly counts, which a blob does not keep, so the blob cannot be filled
    from what it holds; the co-catalog must be built again with the fill.
    """


class NormalizationApplicationError(ValueError):
    """The ratio would be applied twice, or not at all.

    Raised when a catalog that already carries a climatology adjustment is normalized again, when a run
    configuration lets both this package and HEC-HMS apply the ratio (or neither), and when a storm or a
    bias grid does not belong to the normalization record it is used with.
    """


def _token(value: object, allowed: tuple[str, ...], name: str) -> str:
    """Return a configuration token from ``allowed``, or raise naming the parameter."""
    if not isinstance(value, str) or value not in allowed:
        raise ValueError(f"{name} must be one of {allowed}; got {value!r}.")
    return value


def _positive_finite(value: object, name: str) -> float:
    """Return a positive finite real, or raise naming the parameter."""
    if isinstance(value, bool) or not isinstance(value, (int, float, np.integer, np.floating)):
        raise TypeError(f"{name} must be a real number; got {value!r}.")
    number = float(value)
    if not math.isfinite(number) or number <= 0.0:
        raise ValueError(f"{name} must be positive and finite; got {number!r}.")
    return number


def _text(value: object, name: str, allow_empty: bool = True) -> str:
    """Return a string, or raise naming the parameter."""
    if not isinstance(value, str):
        raise TypeError(f"{name} must be a string; got {value!r}.")
    if not allow_empty and not value:
        raise ValueError(f"{name} cannot be empty.")
    return value


def _statistic_and_probability(statistic: object, probability: object) -> tuple[str, float | None]:
    """Return the checked statistic and its AEP: a probability in (0, 1) for a quantile, None for the mean annual maximum."""
    kind = _token(statistic, STATISTICS, "statistic")
    if kind == "mean-annual-maximum":
        if probability is not None:
            raise ValueError(f"A mean-annual-maximum normal grid has no annual exceedance probability; got {probability!r}. "
                             "Pass None, or statistic 'quantile' for a frequency depth.")
        return kind, None
    if probability is None:
        raise ValueError("A quantile normal grid needs its annual_exceedance_probability; pass statistic "
                         "'mean-annual-maximum' for a grid of mean annual maxima.")
    value = _positive_finite(probability, "annual_exceedance_probability")
    if value >= 1.0:
        raise ValueError(f"annual_exceedance_probability must lie in (0, 1); got {value!r}.")
    return kind, value


def _read_only(array: np.ndarray) -> np.ndarray:
    """Return a read-only view of an array the caller owns."""
    view = array.view()
    view.flags.writeable = False
    return view


class NormalGrid:
    """A precipitation-frequency normal grid for a catalog: one duration, and one statistic of the annual maxima.

    The values are the climatological depths (for example the Atlas 14 72-hour 1-percent depths, or each cell's mean
    annual maximum) at the cell centres or averaged over the cells of ``grid``; only their ratios are used, so the units
    cancel. A ``quantile`` grid is a frequency depth at one annual exceedance probability. A ``mean-annual-maximum`` grid
    is the index of the index-flood method (Dalrymple 1960; Hosking and Wallis 1997, section 1.3), the at-site mean
    annual maximum (the first L-moment); it assumes no exceedance probability, and its ratio is the ratio of every
    quantile wherever the two sites share one growth curve. Every cell
    must hold a positive finite value: a normal grid with gaps would leave transposed depths undefined, so it is
    refused rather than filled. ``grid`` is the catalog's grid, or a grid aligned with it (the same cell sizes and
    CRS token, its origin a whole number of cells away) that covers it and reaches further, so storms moved off the
    catalog grid still find the normal depths of their new cells.

    Parameters
    ----------
    grid : stochastics.geometry.Grid
        The grid the values live on: the storm catalog's grid, or an aligned grid that covers it.
    values : array_like
        The depths, as a ``(rows, columns)`` array with row 0 at the bottom or a flat row-major array.
    duration_hours : float
        The duration of the frequency estimate, in hours.
    annual_exceedance_probability : float or None
        The annual exceedance probability of a ``quantile`` grid, in ``(0, 1)``; None for a ``mean-annual-maximum`` grid.
    units : str
        The depth units of the values, for the record (``"in"``, ``"mm"``, ``"0.001 in"``).
    source : str, default ""
        A description of where the values came from, for the record.
    source_file_sha256 : str, default ""
        The SHA-256 of the file the values were read from, when they came from one; it identifies the file
        HEC-HMS must receive when it applies the bias grid.
    statistic : {"quantile", "mean-annual-maximum"}, default "quantile"
        What the values are (``STATISTICS``).

    Raises
    ------
    TypeError
        If ``grid`` is not a ``Grid``, a scalar is not a real number or a text field is not a string.
    ValueError
        If the values do not match the grid, a value is not positive and finite, the duration is not
        positive, the statistic is unknown, a quantile's probability is outside ``(0, 1)`` or missing, or a mean
        annual maximum is given one.

    Examples
    --------
    >>> from stochastics.geometry import Grid
    >>> grid = Grid(0.0, 0.0, 1.0, 1.0, rows=1, columns=2, crs="EPSG:5070")
    >>> normal = NormalGrid(grid, [[10.0, 12.5]], 72.0, 0.01, "in")
    >>> float(normal.values[1] / normal.values[0])
    1.25
    >>> index = NormalGrid(grid, [[4.0, 5.0]], 72.0, None, "in", statistic="mean-annual-maximum")
    >>> index.statistic, index.annual_exceedance_probability
    ('mean-annual-maximum', None)
    """

    __slots__ = ("_aep", "_duration", "_file_sha256", "_fingerprint", "_grid", "_source", "_statistic", "_units", "_values")

    def __init__(self, grid: Grid, values: object, duration_hours: float, annual_exceedance_probability: float | None,
                 units: str, source: str = "", source_file_sha256: str = "", *, statistic: str = "quantile") -> None:
        """Validate the grid and the values and compute the content fingerprint."""
        if not isinstance(grid, Grid):
            raise TypeError(f"grid must be a stochastics.geometry.Grid; got {type(grid).__name__}.")
        array = np.asarray(values, dtype=np.float64)
        if array.ndim == 2:
            if array.shape != (grid.rows, grid.columns):
                raise ValueError(f"values must have shape (rows, columns) = {grid.shape}; got {array.shape}.")
            array = array.reshape(-1)
        elif array.ndim != 1 or array.size != grid.cell_count:
            raise ValueError(f"values must be a (rows, columns) array or a flat array of {grid.cell_count} cells; "
                             f"got shape {array.shape}.")
        flat = np.array(array, dtype="<f8", order="C", copy=True)
        bad = ~(np.isfinite(flat) & (flat > 0.0))
        if bool(bad.any()):
            first = int(np.flatnonzero(bad)[0])
            raise ValueError(f"values must be positive and finite on every cell: {int(bad.sum())} cells are not "
                             f"(first flat index {first}, value {float(flat[first])!r}); a normal grid with gaps "
                             "is refused, not filled.")
        kind, probability = _statistic_and_probability(statistic, annual_exceedance_probability)
        flat.flags.writeable = False
        self._grid = grid
        self._values = flat
        self._duration = _positive_finite(duration_hours, "duration_hours")
        self._aep = probability
        self._statistic = kind
        self._units = _text(units, "units", allow_empty=False)
        self._source = _text(source, "source")
        self._file_sha256 = _text(source_file_sha256, "source_file_sha256")
        stream = CanonicalStream()
        stream.text(PRODUCER)
        for value in (grid.origin_x, grid.origin_y, grid.cell_width, grid.cell_height):
            stream.float64(value)
        stream.int32(grid.rows)
        stream.int32(grid.columns)
        stream.text(grid.crs)
        stream.float64(self._duration)
        if probability is None:
            stream.float64(_MEAN_MARKER)
            stream.text(kind)
        else:
            stream.float64(probability)
        stream.text(self._units)
        stream.int64(flat.size)
        stream.raw(flat.view(np.uint8))
        self._fingerprint = stream.hexdigest()

    @property
    def grid(self) -> Grid:
        """The grid the values live on."""
        return self._grid

    @property
    def values(self) -> np.ndarray:
        """The read-only flat row-major float64 depths."""
        return _read_only(self._values)

    @property
    def duration_hours(self) -> float:
        """The duration of the frequency estimate, in hours."""
        return self._duration

    @property
    def statistic(self) -> str:
        """What the values are: ``"quantile"`` or ``"mean-annual-maximum"``."""
        return self._statistic

    @property
    def annual_exceedance_probability(self) -> float | None:
        """The annual exceedance probability of a quantile grid; None for a mean-annual-maximum grid."""
        return self._aep

    @property
    def units(self) -> str:
        """The depth units of the values."""
        return self._units

    @property
    def source(self) -> str:
        """The description of where the values came from."""
        return self._source

    @property
    def source_file_sha256(self) -> str:
        """The SHA-256 of the file the values were read from, or an empty string."""
        return self._file_sha256

    @property
    def fingerprint(self) -> str:
        """The SHA-256 of the grid, the duration, the probability (or, for a mean annual maximum, the statistic), the units and the values."""
        return self._fingerprint

    def __repr__(self) -> str:
        """Return a short description: duration, probability, grid shape and units."""
        what = "mean annual maximum" if self._aep is None else f"AEP {self._aep!r}"
        return (f"NormalGrid({self._duration!r} h, {what}, shape={self._grid.shape}, "
                f"units={self._units!r})")


def _cells(values: object, cell_count: int, name: str) -> np.ndarray:
    """Return flat cell indices as int64, checking they lie on the grid."""
    cells = np.asarray(values)
    if cells.dtype.kind not in "iu":
        raise TypeError(f"{name} must hold integer flat cell indices; got dtype {cells.dtype}.")
    cells = cells.astype(np.int64)
    if cells.size and (int(cells.min()) < 0 or int(cells.max()) >= cell_count):
        raise ValueError(f"{name} must lie in [0, {cell_count}).")
    return cells


def isopercentile_ratio(normal: NormalGrid, destination_cells: object, source_cells: object,
                        ratio_direction: str = "destination_over_source") -> np.ndarray:
    """Return the cell-wise ratio of the normal grid at the new cells over the observed cells.

    Parameters
    ----------
    normal : NormalGrid
        The normal grid.
    destination_cells : array_like of int
        Flat indices of the cells the storm is moved to.
    source_cells : array_like of int
        Flat indices of the cells the storm was observed on, the same shape as ``destination_cells``.
    ratio_direction : {"destination_over_source", "source_over_destination"}, default "destination_over_source"
        The orientation of the ratio.

    Returns
    -------
    numpy.ndarray
        ``A[destination] / A[source]`` (or its reciprocal), float64, the shape of the inputs.

    Raises
    ------
    TypeError
        If ``normal`` is not a ``NormalGrid`` or a cell array does not hold integers.
    ValueError
        If the shapes differ, a cell lies off the grid or the direction is not a known token.

    Examples
    --------
    >>> from stochastics.geometry import Grid
    >>> normal = NormalGrid(Grid(0.0, 0.0, 1.0, 1.0, rows=1, columns=2, crs="EPSG:5070"), [8.0, 10.0], 72.0, 0.01, "in")
    >>> isopercentile_ratio(normal, [1], [0]).tolist()
    [1.25]
    """
    if not isinstance(normal, NormalGrid):
        raise TypeError(f"normal must be a NormalGrid; got {type(normal).__name__}.")
    direction = _token(ratio_direction, RATIO_DIRECTIONS, "ratio_direction")
    count = normal.grid.cell_count
    destination = _cells(destination_cells, count, "destination_cells")
    source = _cells(source_cells, count, "source_cells")
    if destination.shape != source.shape:
        raise ValueError(f"destination_cells and source_cells must have the same shape; got {destination.shape} "
                         f"and {source.shape}.")
    values = normal.values
    if direction == "destination_over_source":
        return values[destination] / values[source]
    return values[source] / values[destination]


def _catalog_offset(normal: NormalGrid, grid: Grid) -> tuple[int, int]:
    """Return the normal-grid row and column of the catalog grid's cell (0, 0), checking alignment and coverage.

    The normal grid must have the catalog grid's cell sizes and CRS token, an origin a whole number of cells away
    (to a billionth of a cell) and cover every catalog cell; the catalog grid itself gives ``(0, 0)``.
    """
    own = normal.grid
    if own == grid:
        return (0, 0)
    if (own.cell_width, own.cell_height, own.crs) != (grid.cell_width, grid.cell_height, grid.crs):
        raise ValueError("The normal grid must live on the catalog's grid or a grid aligned with it (the same cell "
                         "sizes and CRS token); regrid it first (stochastics.normalization.read_normal_grid).")
    offsets = []
    for shift, size in ((grid.origin_y - own.origin_y, grid.cell_height), (grid.origin_x - own.origin_x,
                                                                             grid.cell_width)):
        cells = round(shift / size)
        if abs(shift - cells * size) > 1e-9 * size:
            raise ValueError("The normal grid's origin must lie a whole number of cells from the catalog grid's origin "
                             "(the normal grid must be aligned with the catalog's grid).")
        offsets.append(int(cells))
    row, column = offsets
    if row < 0 or column < 0 or row + grid.rows > own.rows or column + grid.columns > own.columns:
        raise ValueError("The normal grid must cover the catalog's grid; it is aligned with it but does not reach "
                         "every catalog cell.")
    return (row, column)


def _catalog_values(normal: NormalGrid, grid: Grid) -> np.ndarray:
    """Return the normal grid's values at the catalog grid's cells, flat row-major on the catalog grid."""
    row, column = _catalog_offset(normal, grid)
    if (row, column) == (0, 0) and normal.grid.shape == grid.shape:
        return normal.values
    window = normal.values.reshape(normal.grid.shape)[row:row + grid.rows, column:column + grid.columns]
    return _read_only(np.ascontiguousarray(window).reshape(-1))


def _footprint_cells(grid: Grid, storm: CatalogStorm, storm_index: int) -> np.ndarray:
    """Return the ``(rows, columns)`` flat grid indices of a storm footprint, checking it lies on the grid."""
    row0, column0 = storm.footprint_row, storm.footprint_column
    rows, columns = storm.footprint_rows, storm.footprint_columns
    if row0 < 0 or column0 < 0 or row0 + rows > grid.rows or column0 + columns > grid.columns:
        raise ValueError(f"The footprint of catalog storm {storm_index} does not lie on the catalog grid.")
    grid_rows = np.arange(row0, row0 + rows, dtype=np.int64)
    grid_columns = np.arange(column0, column0 + columns, dtype=np.int64)
    return grid_rows[:, None] * grid.columns + grid_columns[None, :]


class IsopercentileNormalization:
    """The record of one isopercentile normalization: the climatology-adjustment producer of a catalog.

    Built by ``normalize_catalog``; ``to_dict`` and ``from_dict`` give its JSON form. It names the normal
    grid by content, who applies the ratio to the exported storms, the ratio's orientation, and the content
    and rainfall fingerprints of the catalog before and after, so a consumer can prove which catalog it
    samples and which grid HEC-HMS must receive.

    Parameters
    ----------
    applied_by : {"stochastics", "hec_hms"}
        Who applies the ratio to the storms the runoff model reads.
    ratio_direction : {"destination_over_source", "source_over_destination"}
        The ratio's orientation.
    normal_grid_fingerprint : str
        ``NormalGrid.fingerprint`` of the grid used.
    normal_grid_source : str
        The grid's source description.
    normal_grid_file_sha256 : str
        The SHA-256 of the file the grid was read from, or an empty string.
    duration_hours : float
        The grid's duration, in hours.
    annual_exceedance_probability : float or None
        The AEP of a quantile grid; None for a mean-annual-maximum grid.
    normal_grid_units : str
        The grid's depth units.
    source_catalog_fingerprint : str
        The content fingerprint of the catalog before normalization.
    source_rainfall_fingerprint : str
        The rainfall fingerprint of the catalog before normalization.
    normalized_catalog_fingerprint : str
        The content fingerprint of the normalized catalog.
    normalized_rainfall_fingerprint : str
        The rainfall fingerprint of the normalized catalog.
    producer : str, default "isopercentile"
        The producer name; only ``PRODUCER`` is accepted.
    producer_version : str, default "2.0"
        The record layout version: ``PRODUCER_VERSION``, or ``"1.0"`` for a record written before the statistic field,
        whose statistic is ``quantile``.
    contract : str, default "stochastics.normalization.isopercentile"
        The contract identifier; only ``CONTRACT`` is accepted.
    statistic : {"quantile", "mean-annual-maximum"}, default "quantile"
        What the normal grid holds (``STATISTICS``); a version 1.0 record holds a quantile.

    Raises
    ------
    TypeError
        If a text field is not a string or a scalar is not a real number.
    ValueError
        If a token, the producer or the version is not recognized, or a scalar is outside its domain.
    """

    __slots__ = tuple(f"_{name}" for name in _RECORD_FIELDS)

    def __init__(self, applied_by: str, ratio_direction: str, normal_grid_fingerprint: str, normal_grid_source: str,
                 normal_grid_file_sha256: str, duration_hours: float, annual_exceedance_probability: float | None,
                 normal_grid_units: str, source_catalog_fingerprint: str, source_rainfall_fingerprint: str,
                 normalized_catalog_fingerprint: str, normalized_rainfall_fingerprint: str,
                 producer: str = PRODUCER, producer_version: str = PRODUCER_VERSION,
                 contract: str = CONTRACT, statistic: str = "quantile") -> None:
        """Validate and store the fields."""
        if contract != CONTRACT:
            raise ValueError(f"contract must be {CONTRACT!r}; got {contract!r}.")
        self._contract = contract
        if producer != PRODUCER:
            raise ValueError(f"producer must be {PRODUCER!r}; got {producer!r}.")
        if producer_version not in (PRODUCER_VERSION, "1.0"):
            raise ValueError(f"producer_version must be {PRODUCER_VERSION!r} (or '1.0' for an earlier record); got {producer_version!r}.")
        if producer_version == "1.0" and statistic != "quantile":
            raise ValueError(f"A version 1.0 record holds a quantile grid; got statistic {statistic!r}.")
        self._producer = producer
        self._producer_version = producer_version
        self._applied_by = _token(applied_by, APPLIERS, "applied_by")
        self._ratio_direction = _token(ratio_direction, RATIO_DIRECTIONS, "ratio_direction")
        self._normal_grid_fingerprint = _text(normal_grid_fingerprint, "normal_grid_fingerprint", allow_empty=False)
        self._normal_grid_source = _text(normal_grid_source, "normal_grid_source")
        self._normal_grid_file_sha256 = _text(normal_grid_file_sha256, "normal_grid_file_sha256")
        self._duration_hours = _positive_finite(duration_hours, "duration_hours")
        self._statistic, self._annual_exceedance_probability = _statistic_and_probability(statistic, annual_exceedance_probability)
        self._normal_grid_units = _text(normal_grid_units, "normal_grid_units", allow_empty=False)
        for name, value in (("source_catalog_fingerprint", source_catalog_fingerprint),
                            ("source_rainfall_fingerprint", source_rainfall_fingerprint),
                            ("normalized_catalog_fingerprint", normalized_catalog_fingerprint),
                            ("normalized_rainfall_fingerprint", normalized_rainfall_fingerprint)):
            setattr(self, f"_{name}", _text(value, name, allow_empty=False))

    @property
    def contract(self) -> str:
        """The contract identifier, ``"stochastics.normalization.isopercentile"``."""
        return self._contract

    @property
    def producer(self) -> str:
        """The producer name, ``"isopercentile"``."""
        return self._producer

    @property
    def producer_version(self) -> str:
        """The record layout version."""
        return self._producer_version

    @property
    def applied_by(self) -> str:
        """Who applies the ratio to the exported storms: ``"stochastics"`` or ``"hec_hms"``."""
        return self._applied_by

    @property
    def ratio_direction(self) -> str:
        """The ratio's orientation."""
        return self._ratio_direction

    @property
    def normal_grid_fingerprint(self) -> str:
        """The content fingerprint of the normal grid."""
        return self._normal_grid_fingerprint

    @property
    def normal_grid_source(self) -> str:
        """The normal grid's source description."""
        return self._normal_grid_source

    @property
    def normal_grid_file_sha256(self) -> str:
        """The SHA-256 of the file the normal grid was read from, or an empty string."""
        return self._normal_grid_file_sha256

    @property
    def duration_hours(self) -> float:
        """The normal grid's duration, in hours."""
        return self._duration_hours

    @property
    def statistic(self) -> str:
        """What the normal grid holds: ``"quantile"`` or ``"mean-annual-maximum"``."""
        return self._statistic

    @property
    def annual_exceedance_probability(self) -> float | None:
        """The normal grid's annual exceedance probability; None for a mean-annual-maximum grid."""
        return self._annual_exceedance_probability

    @property
    def normal_grid_units(self) -> str:
        """The normal grid's depth units."""
        return self._normal_grid_units

    @property
    def source_catalog_fingerprint(self) -> str:
        """The content fingerprint of the catalog before normalization."""
        return self._source_catalog_fingerprint

    @property
    def source_rainfall_fingerprint(self) -> str:
        """The rainfall fingerprint of the catalog before normalization."""
        return self._source_rainfall_fingerprint

    @property
    def normalized_catalog_fingerprint(self) -> str:
        """The content fingerprint of the normalized catalog."""
        return self._normalized_catalog_fingerprint

    @property
    def normalized_rainfall_fingerprint(self) -> str:
        """The rainfall fingerprint of the normalized catalog."""
        return self._normalized_rainfall_fingerprint

    def to_dict(self) -> dict[str, Any]:
        """Return the record as a JSON-ready dictionary.

        Returns
        -------
        dict
            Every field by name, in the record's field order; a version 1.0 record keeps its own fields, without
            ``statistic``.
        """
        fields = _RECORD_FIELDS_1_0 if self._producer_version == "1.0" else _RECORD_FIELDS
        return {name: getattr(self, f"_{name}") for name in fields}

    @classmethod
    def from_dict(cls, record: Mapping[str, Any]) -> IsopercentileNormalization:
        """Rebuild a record from its dictionary form.

        Parameters
        ----------
        record : mapping
            The dictionary ``to_dict`` returns: version 2.0, or version 1.0 without ``statistic``.

        Returns
        -------
        IsopercentileNormalization
            The record.

        Raises
        ------
        TypeError
            If ``record`` is not a mapping or a field has the wrong type.
        ValueError
            If a field is missing, unknown or invalid.
        """
        if not isinstance(record, Mapping):
            raise TypeError(f"record must be a mapping; got {type(record).__name__}.")
        fields = _RECORD_FIELDS_1_0 if record.get("producer_version") == "1.0" else _RECORD_FIELDS
        missing = [name for name in fields if name not in record]
        unknown = sorted(set(record) - set(fields))
        if missing or unknown:
            raise ValueError(f"The normalization record has missing fields {missing} and unknown fields {unknown}.")
        return cls(**{name: record[name] for name in fields})

    def __eq__(self, other: object) -> bool:
        """Return True when every field is equal."""
        if not isinstance(other, IsopercentileNormalization):
            return NotImplemented
        return self.to_dict() == other.to_dict()

    def __hash__(self) -> int:
        """Hash the field values."""
        return hash(tuple(self.to_dict().items()))

    def __repr__(self) -> str:
        """Return a short description: who applies the ratio, the grid's duration and statistic."""
        what = ("mean annual maximum" if self._annual_exceedance_probability is None
                else f"AEP {self._annual_exceedance_probability!r}")
        return (f"IsopercentileNormalization(applied_by={self._applied_by!r}, {self._duration_hours!r} h, "
                f"{what}, {self._ratio_direction})")


class NormalizedCatalog:
    """A normalized storm catalog and its normalization record.

    Parameters
    ----------
    catalog : stochastics.catalog.StormCatalog
        The normalized catalog every sampling decision reads.
    record : IsopercentileNormalization
        The record that produced it.

    Raises
    ------
    TypeError
        If an argument has the wrong type.
    NormalizationApplicationError
        If the catalog's content fingerprint is not the record's normalized fingerprint.
    """

    __slots__ = ("_catalog", "_record")

    def __init__(self, catalog: StormCatalog, record: IsopercentileNormalization) -> None:
        """Check that the catalog is the one the record names."""
        if not isinstance(catalog, StormCatalog):
            raise TypeError(f"catalog must be a StormCatalog; got {type(catalog).__name__}.")
        if not isinstance(record, IsopercentileNormalization):
            raise TypeError(f"record must be an IsopercentileNormalization; got {type(record).__name__}.")
        if catalog.content_fingerprint != record.normalized_catalog_fingerprint:
            raise NormalizationApplicationError("The catalog is not the normalized catalog the record names.")
        self._catalog = catalog
        self._record = record

    @property
    def catalog(self) -> StormCatalog:
        """The normalized catalog."""
        return self._catalog

    @property
    def record(self) -> IsopercentileNormalization:
        """The normalization record."""
        return self._record


def require_unnormalized(catalog: StormCatalog) -> None:
    """Refuse a catalog that already carries a climatology adjustment.

    Parameters
    ----------
    catalog : stochastics.catalog.StormCatalog
        The catalog about to be normalized.

    Raises
    ------
    TypeError
        If ``catalog`` is not a ``StormCatalog``.
    NormalizationApplicationError
        If the catalog has a climatology-adjustment grid: it is normalized already (by this producer or
        another), and normalizing it again would apply the ratio twice.
    """
    if not isinstance(catalog, StormCatalog):
        raise TypeError(f"catalog must be a StormCatalog; got {type(catalog).__name__}.")
    if catalog.climatology_adjustment is not None:
        raise NormalizationApplicationError(
            "The catalog already carries a climatology adjustment; normalizing it again would apply the ratio "
            "twice. Normalize the unadjusted catalog instead.")


def normalize_catalog(catalog: StormCatalog, normal: NormalGrid, *, applied_by: str,
                      ratio_direction: str = "destination_over_source") -> NormalizedCatalog:
    """Normalize a storm catalog by a normal grid: the climatology-adjustment producer.

    Each storm block is divided cell by cell by the normal grid at its observed cells (multiplied, for the
    reciprocal direction) and rounded to float32, and the normal grid (its reciprocal) becomes the catalog's
    climatology-adjustment grid, so the kernels' basin-average depth of storm ``j`` at placement offset ``d``
    becomes ``sum_c w_c A(c) / A(c + d) S_j(c + d) / sum_c w_c``. Every other catalog field is kept: the grid,
    the storm footprints, dates, step hours, sources, source basin-average depths and exposure years, the
    record length, the identification settings, the nominal-occurrence grid and the arrival rate.

    Parameters
    ----------
    catalog : stochastics.catalog.StormCatalog
        The unadjusted catalog.
    normal : NormalGrid
        The normal grid on the catalog's grid or on an aligned grid that covers it (its values at the catalog's
        cells are used).
    applied_by : {"stochastics", "hec_hms"}
        Who applies the ratio to the storms the runoff model reads (recorded; the catalog is the same).
    ratio_direction : {"destination_over_source", "source_over_destination"}, default "destination_over_source"
        The ratio's orientation.

    Returns
    -------
    NormalizedCatalog
        The normalized catalog and its record.

    Raises
    ------
    TypeError
        If an argument has the wrong type.
    ValueError
        If the normal grid is not aligned with the catalog's grid or does not cover it, a token is not recognized, a footprint leaves the grid, or
        the catalog's arrival rate is a calibrated one (calibrate after normalizing: a rate calibrated on
        unnormalized depths does not describe normalized ones).
    NormalizationApplicationError
        If the catalog already carries a climatology adjustment.

    Examples
    --------
    >>> from datetime import datetime
    >>> import numpy as np
    >>> from stochastics.catalog import CatalogStorm, StormCatalog
    >>> from stochastics.geometry import Grid
    >>> grid = Grid(0.0, 0.0, 1.0, 1.0, rows=1, columns=2, crs="EPSG:5070")
    >>> storm = CatalogStorm(np.array([[[2.0, 4.0]]], dtype=np.float32), 0, 0, 1.0, datetime(2000, 1, 1),
    ...                      0, 0, 3.0, 10.0)
    >>> catalog = StormCatalog(grid, [storm], 10.0, 1.0, 1.0)
    >>> result = normalize_catalog(catalog, NormalGrid(grid, [8.0, 16.0], 72.0, 0.01, "in"), applied_by="stochastics")
    >>> result.catalog.storms[0].block.ravel().tolist(), result.catalog.climatology_adjustment.tolist()
    ([0.25, 0.25], [8.0, 16.0])
    """
    require_unnormalized(catalog)
    if not isinstance(normal, NormalGrid):
        raise TypeError(f"normal must be a NormalGrid; got {type(normal).__name__}.")
    applier = _token(applied_by, APPLIERS, "applied_by")
    direction = _token(ratio_direction, RATIO_DIRECTIONS, "ratio_direction")
    grid = catalog.grid
    values = _catalog_values(normal, grid)
    if catalog.arrival_rate_source == "calibrated":
        raise ValueError("The catalog carries a calibrated arrival rate, calibrated on unnormalized depths; "
                         "normalize the record-count or user-specified catalog and calibrate afterwards.")
    storms = []
    for j, storm in enumerate(catalog.storms):
        cells = _footprint_cells(grid, storm, j)
        local = values[cells][None, :, :]
        block = storm.block.astype(np.float64)
        scaled = block / local if direction == "destination_over_source" else block * local
        storms.append(CatalogStorm(scaled, storm.footprint_row, storm.footprint_column, storm.step_hours,
                                   storm.storm_date, storm.source_row, storm.source_column,
                                   storm.source_basin_average_depth, storm.exposure_years))
    adjustment = np.array(values, dtype=np.float64) if direction == "destination_over_source" else 1.0 / values
    rate = None if catalog.arrival_rate_source == "record_count" else catalog.arrival_rate
    normalized = StormCatalog(grid, storms, catalog.record_years, catalog.duration_hours,
                              catalog.time_separation_hours, nominal_occurrence=catalog.nominal_occurrence,
                              climatology_adjustment=adjustment, arrival_rate=rate,
                              arrival_rate_source=catalog.arrival_rate_source,
                              rate_coherence_warning_tolerance=catalog.rate_coherence_warning_tolerance,
                              resident_memory_warning_bytes=catalog.resident_memory_warning_bytes,
                              selection_weights=(catalog.selection_weights if catalog.has_selection_weights
                                                 else None),
                              selection_weight_source=catalog.selection_weight_source)
    record = IsopercentileNormalization(
        applier, direction, normal.fingerprint, normal.source, normal.source_file_sha256, normal.duration_hours,
        normal.annual_exceedance_probability, normal.units, catalog.content_fingerprint,
        catalog.rainfall_fingerprint, normalized.content_fingerprint, normalized.rainfall_fingerprint,
        statistic=normal.statistic)
    return NormalizedCatalog(normalized, record)


def _checked_patch(patch: Mapping[int, tuple[Any, Any, Any, Any]] | None,
                   catalog: StormCatalog) -> dict[int, tuple[np.ndarray, ...]]:
    """Return a patch as integer index and float64 value arrays, refusing a storm, cell-hour or depth that cannot apply."""
    if not patch:
        return {}
    out: dict[int, tuple[np.ndarray, ...]] = {}
    for key, (step, row, column, value) in patch.items():
        j = operator.index(key)
        if not 0 <= j < len(catalog.storms):
            raise ValueError(f"The patch names storm {j}; the catalog holds storms 0 to {len(catalog.storms) - 1}.")
        indices = tuple(np.asarray(a, dtype=np.int64).ravel() for a in (step, row, column))
        depths = np.asarray(value, dtype=np.float64).ravel()
        if len({a.size for a in (*indices, depths)}) != 1:
            raise ValueError(f"Storm {j}'s patch must give as many steps, rows, columns and values.")
        shape = catalog.storms[j].block.shape
        if any(np.any((a < 0) | (a >= n)) for a, n in zip(indices, shape, strict=True)):
            raise ValueError(f"A patched cell-hour lies outside storm {j}'s block of shape {shape}.")
        if not np.all(np.isfinite(depths) & (depths >= 0.0)):
            raise ValueError(f"Storm {j}'s patched depths must be finite and not negative.")
        out[j] = (*indices, depths)
    return out


def _patch_text(corrections: Mapping[int, tuple[np.ndarray, ...]]) -> str:
    """Return the provenance's words for a patch: its cell-hours and storms, or nothing without one."""
    if not corrections:
        return ""
    cells = sum(int(c[0].size) for c in corrections.values())
    storms = len(corrections)
    return (f", with a QA/QC patch of {cells} cell-hour{'s' * (cells != 1)} in {storms} storm{'s' * (storms != 1)} written "
            "before the divide")


def _require_whole_cell_gaps(block: np.ndarray, storm_index: int) -> None:
    """Refuse a temperature block holding a cell missing on only some of its days, a gap only hourly counts can fill."""
    missing = np.isnan(block)
    partial = missing.any(axis=0) & ~missing.all(axis=0)
    if partial.any():
        raise UnfilledTemperatureError(f"The temperature block of storm {storm_index} holds {int(partial.sum())} cells missing on some days "
                         "but not all; the hour-day-cell rule fills those from the hourly counts, which the blob does not keep. "
                         "Rebuild the co-catalog with gap_fill hour-day-cell.")


def _fitted_temperature(layout: Any, blocks: Iterable[np.ndarray], catalog: StormCatalog) -> Iterator[np.ndarray]:
    """Yield a replacement member's blocks, refusing one that is not its storm's days and footprint, or that holds a gap its
    layout's gap fill says it filled."""
    for j, (block, storm, days) in enumerate(zip(blocks, catalog.storms, layout.storm_days, strict=True)):
        values = np.asarray(block)
        want = (days, *storm.block.shape[1:])
        if values.shape != want:
            raise ValueError(f"The replacement temperature block of storm {j} is {values.shape}; its storm days and "
                             f"footprint are {want}.")
        if layout.gap_fill is not None and not np.isfinite(values).all():
            raise ValueError(f"The replacement temperature block of storm {j} holds {int(np.count_nonzero(~np.isfinite(values))):,} "
                             f"missing values, though its layout says they were filled by {layout.gap_fill!r}.")
        yield values


def _filled_temperature(block: np.ndarray) -> np.ndarray:
    """Return a temperature block filled by the hour-day-cell rule, each finite cell-day counted as a whole day's mean."""
    from stochastics.gridded.temperature import fill_daily_gaps

    values = np.asarray(block, dtype=np.float32)
    present = np.where(np.isnan(values), 0, 24).astype(np.int64)
    return fill_daily_gaps(np.where(present > 0, values.astype(np.float64) * 24.0, 0.0), present)


def normalize_blob(source: str | os.PathLike[str], path: str | os.PathLike[str], normal: NormalGrid, *,
                   applied_by: str,
                   ratio_direction: str = "destination_over_source", selection: str | None = None,
                   patch: Mapping[int, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] | None = None,
                   codec: str = "float32", temperature_gap_fill: str | None = None,
                   temperature: tuple[Any, Iterable[np.ndarray]] | None = None) -> IsopercentileNormalization:
    """Normalize a catalog blob by a normal grid into a new blob, one storm block at a time.

    The streaming form of ``normalize_catalog`` for catalogs larger than memory: the source is memory-mapped
    (``load_blob(mapped=True)``), each storm block is divided (multiplied, for the reciprocal direction) cell by cell
    by the normal grid at its observed cells in float64 and written as float32 by ``write_blob_stream``, and the normal
    grid (its reciprocal) is written as the blob's climatology-adjustment grid. A version 2.0 source's temperature
    blocks are copied byte for byte. The written blob loads to the catalog ``normalize_catalog`` builds from the
    loaded source: the same blocks, grids, rate and fingerprints, and the returned record is the one it returns.
    Every other header field is the source's; the provenance keeps the source's decode, resample and fingerprints
    with ``selection`` naming the normalization.

    A ``patch`` (the QA/QC corrections a study keeps beside its blob, ``stochastics.study.sst_steps.qaqc``) is
    written into each storm's block before the divide, so the normalized blob holds the corrected storms the study
    measured; the default provenance counts its cell-hours. ``codec`` ``"zstd-f32"`` compresses each block losslessly
    (one zstd frame of its float32 bytes), with the same fingerprints as the float32 blob; ``"zstd-u16"`` is refused,
    because a divided block is no longer whole counts times one scale.

    ``temperature_gap_fill`` ``"hour-day-cell"`` fills an unfilled co-catalog's temperature as
    ``stochastics.gridded.temperature.fill_daily_gaps`` does, so a model that binds only finite temperatures can read
    it: a cell missing from every day of a block (a cell the archive never covers) takes, each day, the nearest cell with a
    value, and the blob records the rule. That is the rule's result exactly, since every finite cell-day of an unfilled block
    is a whole day's mean. A cell missing on only some days needs the hourly counts the rule reads, so a source with one is
    refused before anything is written; a source already filled is copied as it is.

    Parameters
    ----------
    source : str or os.PathLike
        The unadjusted blob (record-count or user-specified arrival rate).
    path : str or os.PathLike
        The normalized blob to write (written as ``write_blob_stream`` writes, never over ``source``).
    normal : NormalGrid
        The normal grid on the catalog's grid or an aligned grid that covers it.
    applied_by : {"stochastics", "hec_hms"}
        Who applies the ratio to the storms the runoff model reads (recorded).
    ratio_direction : {"destination_over_source", "source_over_destination"}, default "destination_over_source"
        The ratio's orientation.
    selection : str, optional
        The provenance's selection text; by default it names the source, its fingerprint and the normal grid.
    patch : mapping, optional
        Storm index to ``(step, row, column, value)`` arrays: cell-hours of the storm's block (its steps, footprint
        rows and footprint columns) and the depths written there, in the blob's depth units, before the divide.
    codec : {"float32", "zstd-f32"}, default "float32"
        The written blocks' payload: float32 (version 1.x/2.0) or zstd-compressed float32 (version 3.0).
    temperature_gap_fill : {None, "hour-day-cell"}, default None
        None copies a co-catalog's temperature as found; ``"hour-day-cell"`` fills an unfilled one (above).
    temperature : tuple, optional
        A ``(TemperatureLayout, blocks)`` member written in place of the source's: a temperature read again from the
        archive (``stochastics.gridded.temperature.DailyTemperatureExtractor.stream``), for instance with the gap fill an
        unfilled source lacks. One ``(days, rows, columns)`` block per storm in catalog order, its days the layout's.
        The rainfall is the source's, normalized as above.

    Returns
    -------
    IsopercentileNormalization
        The normalization record binding the source and the written blob.

    Raises
    ------
    TypeError
        If ``normal`` is not a ``NormalGrid``.
    ValueError
        As ``normalize_catalog`` raises (alignment, coverage, tokens, a calibrated rate), if ``path`` names the
        source, if a patch names a storm the catalog lacks, a cell-hour outside its storm's block or a depth that is
        not finite and not negative, if ``codec`` is not ``"float32"`` or ``"zstd-f32"``, if ``temperature_gap_fill``
        is not None or ``"hour-day-cell"``, if the temperature to fill holds a cell missing on only some days, if both
        ``temperature_gap_fill`` and ``temperature`` are given, or if a replacement member does not have the catalog's
        storms or a block is not its storm's days and footprint (the blob is then removed).
    NormalizationApplicationError
        If the source already carries a climatology adjustment.
    """
    from stochastics.catalog.blob import (
        TEMPERATURE_GAP_FILL,
        BlobProvenance,
        TemperatureLayout,
        _temperature_blocks,
        load_blob,
        read_blob_header,
        write_blob_stream,
    )

    if not isinstance(normal, NormalGrid):
        raise TypeError(f"normal must be a NormalGrid; got {type(normal).__name__}.")
    applier = _token(applied_by, APPLIERS, "applied_by")
    direction = _token(ratio_direction, RATIO_DIRECTIONS, "ratio_direction")
    source, path = Path(source), Path(path)
    if path.resolve() == source.resolve():
        raise ValueError("The normalized blob must not overwrite its source.")
    header = read_blob_header(source)
    catalog, _, _ = load_blob(source, mapped=True)
    require_unnormalized(catalog)
    if catalog.arrival_rate_source == "calibrated":
        raise ValueError("The catalog carries a calibrated arrival rate, calibrated on unnormalized depths; "
                         "normalize the record-count or user-specified catalog and calibrate afterwards.")
    if codec not in NORMALIZED_CODECS:
        raise ValueError(f"codec must be one of {list(NORMALIZED_CODECS)}; got {codec!r} (a normalized block is not counts "
                         "times one scale, so zstd-u16 would round it).")
    grid = catalog.grid
    values = _catalog_values(normal, grid)
    corrections = _checked_patch(patch, catalog)

    def blocks():
        for j, storm in enumerate(catalog.storms):
            local = values[_footprint_cells(grid, storm, j)][None, :, :]
            block = np.array(storm.block, dtype=np.float64)
            if j in corrections:
                step, row, column, value = corrections[j]
                block[step, row, column] = value
            yield block / local if direction == "destination_over_source" else block * local

    def dense(span: Any) -> np.ndarray | None:
        if span is None:
            return None
        return np.fromfile(source, dtype="<f8", count=span.count, offset=header.payload_offset + span.offset)

    if temperature_gap_fill not in (None, TEMPERATURE_GAP_FILL):
        raise ValueError(f"temperature_gap_fill must be None or {TEMPERATURE_GAP_FILL!r}; got {temperature_gap_fill!r}.")
    if temperature is not None and temperature_gap_fill is not None:
        raise ValueError("Give either temperature_gap_fill or a replacement temperature member, not both.")
    layout, members = header.temperature, {}
    if temperature is not None:
        given, given_blocks = temperature
        if not isinstance(given, TemperatureLayout):
            raise TypeError(f"temperature must be a (TemperatureLayout, blocks) pair; got {type(given).__name__}.")
        if len(given.storm_days) != len(catalog.storms):
            raise ValueError(f"The replacement temperature has {len(given.storm_days)} storm days; the catalog holds "
                             f"{len(catalog.storms)} storms.")
        members = {"temperature": given, "temperature_blocks": _fitted_temperature(given, given_blocks, catalog)}
    elif layout is not None:
        fill = temperature_gap_fill is not None and layout.gap_fill is None
        if fill:
            for j, block in enumerate(_temperature_blocks(source, header)):
                _require_whole_cell_gaps(np.asarray(block), j)
        found = _temperature_blocks(source, header)  # decoded one at a time when compressed
        members = {"temperature": TemperatureLayout(
            antecedent_hours=layout.antecedent_hours, days=layout.days,
            storm_days=tuple(entry.days for entry in layout.storms), inputs_fingerprint=layout.inputs_fingerprint,
            gap_fill=TEMPERATURE_GAP_FILL if fill else layout.gap_fill),
            "temperature_blocks": (_filled_temperature(b) for b in found) if fill else found}
    validity = dense(header.data_valid)
    original = header.provenance
    provenance = BlobProvenance(
        selection=selection if selection is not None else
        (f"isopercentile normalization ({direction}, applied by {applier}) of {source.name}, content fingerprint "
         f"{catalog.content_fingerprint}, by the normal grid {normal.fingerprint} ({normal.source}, "
         f"{normal.duration_hours:g} h, {_what(normal)})"
         f"{_patch_text(corrections)}; source selection: {original.get('selection', '')}"),
        decode=original.get("decode", "store-declared"), resample=original.get("resample", "stormhub-nearest"),
        inputs_fingerprint=original.get("inputs_fingerprint"),
        geometry_fingerprint=original.get("geometry_fingerprint"))
    adjustment = np.array(values, dtype=np.float64) if direction == "destination_over_source" else 1.0 / values
    try:
        write_blob_stream(
            path, header.grid, header.storms, blocks(), header.record_years, provenance=provenance,
            duration_hours=header.duration_hours, time_separation_hours=header.time_separation_hours,
            arrival_rate=None if header.arrival_rate_source == "record_count" else header.arrival_rate,
            arrival_rate_source=header.arrival_rate_source, nominal_occurrence=dense(header.nominal_occurrence),
            climatology_adjustment=adjustment, codec=codec,
            data_valid=None if validity is None else validity.reshape(grid.rows, grid.columns) != 0.0, **members)
    except BaseException:
        path.unlink(missing_ok=True)
        raise
    source_identity = (catalog.content_fingerprint, catalog.rainfall_fingerprint)
    normalized, _, _ = load_blob(path, mapped=True)
    return IsopercentileNormalization(
        applier, direction, normal.fingerprint, normal.source, normal.source_file_sha256, normal.duration_hours,
        normal.annual_exceedance_probability, normal.units, *source_identity, normalized.content_fingerprint,
        normalized.rainfall_fingerprint, statistic=normal.statistic)


def _what(normal: NormalGrid) -> str:
    """Return how a provenance text names a normal grid's statistic: its AEP, or the mean annual maximum."""
    if normal.annual_exceedance_probability is None:
        return "mean annual maximum"
    return f"AEP {normal.annual_exceedance_probability:g}"


def require_single_application(record: IsopercentileNormalization, *, hms_applies_bias: bool) -> None:
    """Refuse a run configuration that applies the ratio twice, or not at all.

    Parameters
    ----------
    record : IsopercentileNormalization
        The normalization record of the catalog the run samples.
    hms_applies_bias : bool
        Whether the HEC-HMS meteorologic model of the run applies a bias (normal) grid to the storms.

    Raises
    ------
    TypeError
        If ``record`` is not a record or ``hms_applies_bias`` is not a bool.
    NormalizationApplicationError
        If this package scales the exported storms and HEC-HMS also applies a bias grid (applied twice), or
        HEC-HMS is to apply it and does not (never applied).
    """
    if not isinstance(record, IsopercentileNormalization):
        raise TypeError(f"record must be an IsopercentileNormalization; got {type(record).__name__}.")
    if not isinstance(hms_applies_bias, bool):
        raise TypeError(f"hms_applies_bias must be a bool; got {hms_applies_bias!r}.")
    if record.applied_by == "stochastics" and hms_applies_bias:
        raise NormalizationApplicationError(
            "The exported storms are normalized by this package and HEC-HMS also applies a bias grid: the ratio "
            "would be applied twice. Turn the HEC-HMS bias grid off, or normalize with applied_by='hec_hms'.")
    if record.applied_by == "hec_hms" and not hms_applies_bias:
        raise NormalizationApplicationError(
            "The catalog was normalized for HEC-HMS to apply the bias grid, but the HEC-HMS run does not apply "
            "one: the sampled depths would not be the depths HEC-HMS routes.")


def storm_displacement(placement_region: ValidPlacementRegion, placement_index: int) -> tuple[int, int]:
    """Return how far a placement moves the storm, in rows and columns.

    The kernels move the watershed by the placement offset ``d`` over a fixed storm; the storm, seen from the
    fixed watershed, moves by ``-d``. The identity placement (the anchor cell) moves it by ``(0, 0)``.

    Parameters
    ----------
    placement_region : stochastics.geometry.ValidPlacementRegion
        The valid-placement region of the kernels.
    placement_index : int
        The placement, a flat index of the shifted anchor cell.

    Returns
    -------
    tuple of int
        ``(rows, columns)`` by which each observed storm cell moves.

    Raises
    ------
    TypeError
        If ``placement_region`` is not a ``ValidPlacementRegion`` or the placement is not an integer.
    """
    if not isinstance(placement_region, ValidPlacementRegion):
        raise TypeError(f"placement_region must be a ValidPlacementRegion; got {type(placement_region).__name__}.")
    row_offset, column_offset = placement_region.offset_of(operator.index(placement_index))
    return (-row_offset, -column_offset)


def storm_reach(placement_region: ValidPlacementRegion) -> int:
    """Return the farthest any valid placement moves a storm, in whole cells.

    The reach is the largest ``|rows|`` or ``|columns|`` of ``storm_displacement`` over the region's placements
    (0 for the identity placement alone). A normal grid read that many cells beyond the catalog grid
    (``read_normal_grid``'s ``margin_cells``) holds the normal depth of every cell a valid placement moves a
    storm's footprint to.

    Parameters
    ----------
    placement_region : stochastics.geometry.ValidPlacementRegion
        The valid-placement region of the kernels.

    Returns
    -------
    int
        The reach, not negative.

    Raises
    ------
    TypeError
        If ``placement_region`` is not a ``ValidPlacementRegion``.
    """
    if not isinstance(placement_region, ValidPlacementRegion):
        raise TypeError(f"placement_region must be a ValidPlacementRegion; got {type(placement_region).__name__}.")
    return max((max(abs(rows), abs(columns)) for rows, columns in (
        storm_displacement(placement_region, int(placement)) for placement in placement_region.placement_indices)),
        default=0)


def normalized_storm_block(source_catalog: StormCatalog, storm_index: int, displacement: tuple[int, int],
                           normal: NormalGrid, record: IsopercentileNormalization, *,
                           outside_grid: str = "refuse") -> np.ndarray:
    """Return an observed storm block scaled cell by cell by the ratio of its move, for export.

    Used when this package applies the ratio (``applied_by="stochastics"``): each observed cell ``x`` of the
    unadjusted storm is multiplied by ``A(x + m) / A(x)`` for the displacement ``m`` (or the reciprocal). The
    block stays on the storm's observed footprint, so a writer that places storms by a storm centre shifts it
    as before; HEC-HMS must then apply no bias grid.

    Parameters
    ----------
    source_catalog : stochastics.catalog.StormCatalog
        The unadjusted catalog the record was produced from.
    storm_index : int
        The storm's catalog index.
    displacement : tuple of int
        ``(rows, columns)`` by which the storm moves, for example from ``storm_displacement``.
    normal : NormalGrid
        The normal grid the record names.
    record : IsopercentileNormalization
        The normalization record.
    outside_grid : {"refuse", "unit_ratio"}, default "refuse"
        What to do with a storm cell moved outside the normal grid: refuse, or leave it unscaled.

    Returns
    -------
    numpy.ndarray
        The ``(steps, rows, columns)`` float64 block.

    Raises
    ------
    TypeError
        If an argument has the wrong type.
    ValueError
        If the storm index or a token is invalid, or a cell moves outside the normal grid under ``"refuse"``.
    NormalizationApplicationError
        If HEC-HMS applies the ratio for this record, or the catalog or the normal grid is not the one the
        record names.
    """
    if not isinstance(record, IsopercentileNormalization):
        raise TypeError(f"record must be an IsopercentileNormalization; got {type(record).__name__}.")
    if record.applied_by != "stochastics":
        raise NormalizationApplicationError(
            "HEC-HMS applies the ratio for this record: export the unadjusted storm and hand HEC-HMS the normal "
            "grid unchanged.")
    if not isinstance(source_catalog, StormCatalog):
        raise TypeError(f"source_catalog must be a StormCatalog; got {type(source_catalog).__name__}.")
    if source_catalog.content_fingerprint != record.source_catalog_fingerprint:
        raise NormalizationApplicationError("source_catalog is not the unadjusted catalog the record was produced "
                                            "from; a normalized catalog would be scaled twice.")
    if not isinstance(normal, NormalGrid):
        raise TypeError(f"normal must be a NormalGrid; got {type(normal).__name__}.")
    if normal.fingerprint != record.normal_grid_fingerprint:
        raise NormalizationApplicationError("The normal grid is not the one the record names.")
    j, ratio = _footprint_ratio(source_catalog, storm_index, displacement, normal, record, outside_grid)
    return source_catalog.storms[j].block.astype(np.float64) * ratio[None, :, :]


def _footprint_ratio(catalog: StormCatalog, storm_index: int, displacement: tuple[int, int], normal: NormalGrid,
                     record: IsopercentileNormalization, outside_grid: str) -> tuple[int, np.ndarray]:
    """Return the storm index and the ``(rows, columns)`` ratio of each footprint cell for the storm's move.

    The single computation behind ``normalized_storm_block`` and ``normalized_shg_grids``, so both scale every cell
    by the same binary64 ratio.
    """
    policy = _token(outside_grid, OUTSIDE_GRID_POLICIES, "outside_grid")
    j = operator.index(storm_index)
    if not 0 <= j < len(catalog.storms):
        raise ValueError(f"storm_index must be in [0, {len(catalog.storms)}); got {j}.")
    if not isinstance(displacement, tuple) or len(displacement) != 2:
        raise TypeError(f"displacement must be a (rows, columns) tuple; got {displacement!r}.")
    move_rows, move_columns = (operator.index(value) for value in displacement)
    grid = catalog.grid
    row_offset, column_offset = _catalog_offset(normal, grid)
    extent = normal.grid
    cells = _footprint_cells(grid, catalog.storms[j], j)
    # The observed and moved cells on the normal grid; the observed cells lie on it (it covers the catalog grid).
    source_rows = cells // grid.columns + row_offset
    source_columns = cells % grid.columns + column_offset
    rows = source_rows + move_rows
    columns = source_columns + move_columns
    inside = (rows >= 0) & (rows < extent.rows) & (columns >= 0) & (columns < extent.columns)
    if policy == "refuse" and not bool(inside.all()):
        raise ValueError(f"{int((~inside).sum())} cells of catalog storm {j} move outside the grid the normal grid "
                         "covers; pass outside_grid='unit_ratio' to leave them unscaled.")
    ratio = np.ones(cells.shape, dtype=np.float64)
    destination = rows[inside] * extent.columns + columns[inside]
    source = source_rows[inside] * extent.columns + source_columns[inside]
    ratio[inside] = isopercentile_ratio(normal, destination, source, record.ratio_direction)
    return (j, ratio)


def normalized_shg_grids(grids: Any, catalog: StormCatalog, storm_index: int, displacement: tuple[int, int],
                         normal: NormalGrid, record: IsopercentileNormalization, *,
                         outside_grid: str = "refuse") -> Any:
    """Return a storm's SHG precipitation grids scaled cell by cell by the ratio of its move, for DSS export.

    The grid-level twin of ``normalized_storm_block``, used when this package applies the ratio
    (``applied_by="stochastics"``) to the HEC-DSS storm of an event. ``grids`` are the unadjusted precipitation
    grids of a catalog storm on its footprint, as ``stochastics.exports.dss.grids_from_extracted_storm`` builds
    them: each cell with data holds the binary64 AORC value ``k * 0.10000000149011612`` of a count ``k``.

    Each scaled cell is the binary32 depth that an extraction, and a catalog block extracted in millimetres,
    stores for that value, ``float32(k * 0.10000000149011612)``, widened to binary64 and multiplied by the
    cell's binary64 ratio (the ratio ``normalized_storm_block`` uses). The result therefore equals
    ``normalized_storm_block`` bit for bit on every cell with data whenever the catalog block holds the
    extraction's binary32 millimetres; cells without data stay NaN (the block stores 0 there). Against the
    product of the binary64 AORC value itself, the written binary32 cells differ by at most one binary32 step;
    a cell whose ratio is 1 writes the binary32 cell of the unscaled grids, while the header statistics,
    computed in binary64, may differ in their last bits. Temperature is never scaled.

    The refusal of grids scaled already is a best-effort guard, not a proof: it checks only that every value
    with data is a whole multiple of the AORC scale factor. Grids scaled by a ratio that keeps every value on
    that lattice (an integer ratio such as 2, for example) and grids with no positive value (all zero or all
    NaN) pass it. Callers keep track of which grids are unadjusted; the guard catches the common mistake of
    passing grids that this function, or another ratio, has scaled.

    Parameters
    ----------
    grids : stochastics.exports.dss.ShgGrids
        The unadjusted precipitation grids of the storm, on its catalog footprint.
    catalog : stochastics.catalog.StormCatalog
        The unadjusted catalog the record was produced from, or the normalized catalog it produced; only the
        grid and the storm's footprint are read, and both catalogs share them.
    storm_index : int
        The storm's catalog index.
    displacement : tuple of int
        ``(rows, columns)`` by which the storm moves, for example from ``storm_displacement``.
    normal : NormalGrid
        The normal grid the record names.
    record : IsopercentileNormalization
        The normalization record.
    outside_grid : {"refuse", "unit_ratio"}, default "refuse"
        What to do with a storm cell moved outside the normal grid: refuse, or leave it unscaled.

    Returns
    -------
    stochastics.exports.dss.ShgGrids
        The scaled precipitation grids, with the same window start and SHG cells.

    Raises
    ------
    TypeError
        If an argument has the wrong type.
    ValueError
        If the grids hold temperature, do not cover the storm's footprint on a catalog grid of whole 4-km SHG
        cells, hold a value that is not a decoded AORC value (grids scaled already; a best-effort check, see
        above), the storm index or a token is invalid, or a cell moves outside the normal grid under ``"refuse"``.
    NormalizationApplicationError
        If HEC-HMS applies the ratio for this record, or the catalog or the normal grid is not one the record
        names.
    """
    from stochastics.gridded.conventions import SCALE_FACTOR
    from stochastics.exports.dss import SHG_CELL_SIZE, ShgGrids

    if not isinstance(record, IsopercentileNormalization):
        raise TypeError(f"record must be an IsopercentileNormalization; got {type(record).__name__}.")
    if record.applied_by != "stochastics":
        raise NormalizationApplicationError(
            "HEC-HMS applies the ratio for this record: export the unadjusted grids and hand HEC-HMS the normal "
            "grid unchanged.")
    if not isinstance(grids, ShgGrids):
        raise TypeError(f"grids must be a stochastics.exports.dss.ShgGrids; got {type(grids).__name__}.")
    if grids.variable != "precipitation":
        raise ValueError(f"Only precipitation is normalized; {grids.variable} grids are never scaled.")
    if not isinstance(catalog, StormCatalog):
        raise TypeError(f"catalog must be a StormCatalog; got {type(catalog).__name__}.")
    if catalog.content_fingerprint not in (record.source_catalog_fingerprint, record.normalized_catalog_fingerprint):
        raise NormalizationApplicationError("The catalog is neither the unadjusted nor the normalized catalog the "
                                            "record names.")
    if not isinstance(normal, NormalGrid):
        raise TypeError(f"normal must be a NormalGrid; got {type(normal).__name__}.")
    if normal.fingerprint != record.normal_grid_fingerprint:
        raise NormalizationApplicationError("The normal grid is not the one the record names.")
    j, ratio = _footprint_ratio(catalog, storm_index, displacement, normal, record, outside_grid)
    grid = catalog.grid
    storm = catalog.storms[j]
    origin = (grid.origin_x / SHG_CELL_SIZE, grid.origin_y / SHG_CELL_SIZE)
    if (grid.cell_width != SHG_CELL_SIZE or grid.cell_height != SHG_CELL_SIZE
            or any(value != int(value) for value in origin)):
        raise ValueError(f"The catalog grid must be made of whole 4-km SHG cells to pair it with SHG grids; it has "
                         f"cells of {grid.cell_width:g} by {grid.cell_height:g} from ({grid.origin_x!r}, "
                         f"{grid.origin_y!r}).")
    expected = (int(origin[0]) + storm.footprint_column, int(origin[1]) + storm.footprint_row,
                storm.footprint_rows, storm.footprint_columns)
    actual = (grids.lower_left_x, grids.lower_left_y, grids.rows, grids.columns)
    if actual != expected:
        raise ValueError(f"The grids cover SHG cells {actual} (lower-left x, lower-left y, rows, columns) but catalog "
                         f"storm {j} covers {expected}.")
    values = grids.values
    present = values[~np.isnan(values)]
    if not np.array_equal(np.rint(present / SCALE_FACTOR) * SCALE_FACTOR, present):
        raise ValueError("The grids hold a value that is not a decoded AORC value k * 0.10000000149011612: they were "
                         "scaled already, and scaling them again would apply the ratio twice.")
    stored = values.astype(np.float32).astype(np.float64)
    return ShgGrids(variable="precipitation", window_start=grids.window_start, values=stored * ratio[None, :, :],
                    lower_left_x=grids.lower_left_x, lower_left_y=grids.lower_left_y)


def hms_bias_grid(normal: NormalGrid, record: IsopercentileNormalization) -> np.ndarray:
    """Return the normal grid to hand HEC-HMS as its bias grid, unchanged and never scaled.

    Used when HEC-HMS applies the ratio (``applied_by="hec_hms"``). The values are the normal grid itself;
    a file handed to HEC-HMS should be the file the grid was read from, whose SHA-256 the record holds
    (``record.normal_grid_file_sha256``, checked by ``require_bias_grid_file``).

    HEC-HMS resamples the raw file onto its own grid; it never reads these values. They are the values this
    package sampled (the GDAL-warped cells ``read_normal_grid`` produced), so they show what the record was
    computed from, not what HEC-HMS will apply cell by cell; the two can differ wherever the resampling
    methods differ. The values are indexed on ``normal.grid``, which may be wider than the catalog grid (a
    normal grid read with a margin, or any aligned wider grid): a flat index into them is a row-major index
    of ``normal.grid``, not of the catalog grid.

    Parameters
    ----------
    normal : NormalGrid
        The normal grid the record names.
    record : IsopercentileNormalization
        The normalization record.

    Returns
    -------
    numpy.ndarray
        The read-only flat row-major values on ``normal.grid``, exactly ``normal.values``.

    Raises
    ------
    TypeError
        If an argument has the wrong type.
    NormalizationApplicationError
        If this package applies the ratio for this record, or the grid is not the one the record names.
    """
    if not isinstance(record, IsopercentileNormalization):
        raise TypeError(f"record must be an IsopercentileNormalization; got {type(record).__name__}.")
    if not isinstance(normal, NormalGrid):
        raise TypeError(f"normal must be a NormalGrid; got {type(normal).__name__}.")
    if record.applied_by != "hec_hms":
        raise NormalizationApplicationError(
            "This package applies the ratio for this record; HEC-HMS must receive no bias grid.")
    if normal.fingerprint != record.normal_grid_fingerprint:
        raise NormalizationApplicationError("The normal grid is not the one the record names.")
    return normal.values
