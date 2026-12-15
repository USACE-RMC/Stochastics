"""Co-transposed temperature: per-sub-basin daily-mean temperature and Hamon PET of storm-transposition events.

A storm-transposition event places a catalog storm by a placement index; its temperature block (a version 2.0
catalog's daily means, ``stochastics.catalog.temperature``) moves with it, at the same placement. For a sub-basin
mask with cells ``(r_i, c_i)`` and plain area weights ``w_i``, day ``d`` of the event's temperature is

    T_s[d] = (sum_i w_i * T[d, r_i + dr - fr, c_i + dc - fc]) / sum_i w_i,

with ``(dr, dc)`` the placement's shift of the watershed anchor (``p // C - anchor_row``, ``p % C -
anchor_column``, the arithmetic of ``ResponseKernels``) and ``(fr, fc)`` the storm footprint's origin. Both sums run
sequentially in mask order from 0.0 in binary64; the climatology adjustment and the intensity multiplier, which
belong to precipitation, are not applied. A cell holding NaN makes the sub-basin's day NaN.

With an elevation grid ``Z`` on the catalog grid (``stochastics.geometry.elevation.ElevationGrid``, metres) and a
lapse rate ``Gamma`` in K/m (``LapseRate``), each day is adjusted for the height difference between the watershed
cells and the cells the storm's values were read from:

    T_s[d] - Gamma(month(B + d)) * (Zt_s - Zs_s(p)),

with ``Zt_s = sum_i w_i Z[r_i, c_i] / sum_i w_i`` the sub-basin's mean terrain height (computed once) and ``Zs_s(p)
= sum_i w_i Z[r_i + dr, c_i + dc] / sum_i w_i`` that of the cells read at placement ``p``, both by the gather
above run on the terrain as a one-day block, and ``month(B + d)`` the calendar month of block day ``d``. A positive
rate cools a watershed that is higher than the cells its temperature came from. The gridded form
(``transposed_temperature_grid``) adjusts cell by cell, ``T[d, r + dr, c + dc] - Gamma * (Z[r, c] - Z[r + dr, c +
dc])``; its area-weighted mean over a sub-basin is the sub-basin value. Without elevation, or with
``LapseRate.none()``, nothing is subtracted and the output is the unadjusted one bit for bit. The adjusted path has
package-only; it is verified against closed forms and a brute-force transcription.

Hamon potential evapotranspiration follows the ``HamonEvapotranspiration.ComputeDailyPetInches``:
with ``c = T - 273.15``, ``PET = 0`` for ``c <= 0`` and otherwise

    PET = k * (N / 12)^2 * 216.7 * 6.108 * exp(17.27 c / (c + 237.3)) / (c + 273.15)   [inches per day],

``N`` the day length in hours at the sub-basin's latitude on the real calendar day of event day ``d`` (``B + d``
days, ``B`` 00:00 of the calendar day holding the storm's event window start; ``DayOfYear`` counts 366 days in leap
years), with
the declination ``23.45 pi/180 sin(2 pi (284 + doy) / 365)`` and polar clamps; millimetres per day are
``25.4`` times the inches. Day lengths use Python's ``math`` (the C runtime .NET uses); the exponential is NumPy's,
so PET can differ from another implementation's by a few units in the last place while the temperatures are bit-exact.

``transposed_temperature`` evaluates one event, ``transposed_temperature_grid`` its cell-by-cell grids,
``materialize_temperature`` every event of a recipe (the materialization adapter), and ``hamon_pet`` the PET of daily
means.
"""

from __future__ import annotations

import math
import operator
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime

import numpy as np

from stochastics._dotnet import TICKS_PER_HOUR
from stochastics._kernels import temperature as _compiled
from stochastics._units import MILLIMETRES_PER_INCH
from stochastics.catalog.catalog import StormCatalog
from stochastics.catalog.temperature import CatalogTemperature
from stochastics.geometry.elevation import ElevationGrid, LapseRate
from stochastics.recipe.model import Recipe
from stochastics.transposition.kernels import ResponseKernels

__all__ = ["DEFAULT_HAMON_COEFFICIENT", "TemperatureForcing", "TemperatureTransposer", "hamon_pet",
           "materialize_temperature", "transposed_temperature", "transposed_temperature_grid"]

DEFAULT_HAMON_COEFFICIENT = 0.0055
"""The Hamon coefficient of the ``HamonEvapotranspiration`` default."""

_TICKS_PER_DAY = 24 * TICKS_PER_HOUR
_UNIX_EPOCH_DAY = 719_162
_ZERO_CELSIUS = 273.15
_BOTH = "Supply both elevation and lapse_rate, or neither."


def _checked_adjustment(elevation: ElevationGrid | None, lapse_rate: LapseRate | None) -> bool:
    """Check the two adjustment keywords together; return whether they adjust (a rate other than none)."""
    if (elevation is None) != (lapse_rate is None):
        raise ValueError(_BOTH)
    if elevation is None:
        return False
    if not isinstance(elevation, ElevationGrid):
        raise TypeError(f"elevation must be an ElevationGrid; got {type(elevation).__name__}.")
    if not isinstance(lapse_rate, LapseRate):
        raise TypeError(f"lapse_rate must be a LapseRate; got {type(lapse_rate).__name__}.")
    return lapse_rate.method != "none"


def _check_declared_adjustment(recipe: Recipe, elevation: ElevationGrid | None, lapse_rate: LapseRate | None, *,
                               required: bool) -> bool:
    """Refuse an adjustment that differs from the recipe's declaration; return whether one applies.

    A declared ``inputs.elevation_fingerprint`` must be matched by the elevation given, and a declared
    ``configuration.temperature.elevation_adjustment`` by the lapse rate given. With ``required`` an undeclared
    adjustment is refused as well.
    """
    adjusted = _checked_adjustment(elevation, lapse_rate)
    declared = recipe.manifest.inputs.get("elevation_fingerprint")
    member = recipe.manifest.configuration.get("temperature", {}).get("elevation_adjustment")
    if declared is None and member is None:
        if required and adjusted:
            raise ValueError("The recipe declares no elevation adjustment; an elevation and lapse rate were given.")
        return adjusted
    given = elevation.fingerprint if adjusted else None
    if declared != given:
        raise ValueError(f"The recipe declares elevation {declared}; the elevation given is {given} (pass the "
                         "declared elevation grid and lapse rate).")
    if member is not None:
        stated = {key: value for key, value in member.items() if key not in ("calendar", "elevation_source")}
        if stated != lapse_rate.to_dict():
            raise ValueError(f"The recipe declares the lapse rate {stated}; the lapse rate given is "
                             f"{lapse_rate.to_dict()}.")
    return adjusted


def _block_months(start: datetime, days: int) -> np.ndarray:
    """Return the calendar month (1 to 12) of each block day ``start + d`` days."""
    first = np.datetime64(start.date(), "D") + np.arange(days)
    return first.astype("datetime64[M]").astype(np.int64) % 12 + 1


def _nan_source_message(storm_index: int, placement_index: int, cells: str = "sub-basin source") -> str:
    """Return the refusal of NaN terrain on the cells one storm and placement read."""
    return (f"The elevation is NaN on a {cells} cell read by storm {storm_index} at placement {placement_index}; a "
            "lapse-rate adjustment needs terrain on every cell a placement reads.")


class TemperatureTransposer:
    """The prepared sub-basin cells of a catalog's temperature co-transposition.

    Parameters
    ----------
    kernels : stochastics.transposition.kernels.ResponseKernels
        Prepared kernels whose sub-basin masks are the sub-basins to average over.
    temperature : stochastics.catalog.temperature.CatalogTemperature
        The temperature blocks of the kernels' catalog.
    elevation : stochastics.geometry.elevation.ElevationGrid, optional
        Terrain on the catalog grid, in metres; given together with ``lapse_rate``.
    lapse_rate : stochastics.geometry.elevation.LapseRate, optional
        The lapse rate applied by the calendar month of each block day; given together with ``elevation``.
        ``LapseRate.none()`` leaves the output unadjusted.

    Raises
    ------
    TypeError
        If an argument has the wrong type.
    ValueError
        If the kernels bind no sub-basins, are not prepared, the temperature belongs to another catalog, only one
        of ``elevation`` and ``lapse_rate`` is given, the elevation lies on another grid, or (adjusted) the
        elevation is NaN on a sub-basin cell.

    Notes
    -----
    An adjusted transposer refuses NaN terrain on every cell a placement reads (``elevation_from_raster`` writes NaN
    for partially covered cells): the sub-basin target cells at construction, and the source cells of each storm and
    placement (and the watershed box ``grid`` reads) per event in ``write``, ``write_many`` and ``grid``, so a NaN
    never reaches a temperature or a PET silently.
    """

    def __init__(self, kernels: ResponseKernels, temperature: CatalogTemperature, *,
                 elevation: ElevationGrid | None = None, lapse_rate: LapseRate | None = None) -> None:
        if not isinstance(kernels, ResponseKernels) or not isinstance(temperature, CatalogTemperature):
            raise TypeError("kernels and temperature must be ResponseKernels and CatalogTemperature.")
        adjusted = _checked_adjustment(elevation, lapse_rate)
        if not kernels.is_prepared:
            raise ValueError("Prepare the kernels before transposing temperature.")
        masks = kernels.sub_basin_masks
        if not masks:
            raise ValueError("The kernels bind no sub-basin masks.")
        temperature.check_catalog(kernels.catalog)
        grid = kernels.catalog.grid
        if elevation is not None and elevation.grid != grid:
            raise ValueError("elevation must lie on the catalog's grid.")
        rows, columns, weights, starts, sums = [], [], [], [0], []
        for mask in masks:
            cells = np.asarray(mask.cell_indices, dtype=np.int64)
            rows.append(cells // grid.columns)
            columns.append(cells % grid.columns)
            values = np.asarray(mask.weights, dtype=np.float64)
            weights.append(values)
            starts.append(starts[-1] + cells.size)
            sums.append(_compiled.sequential_sum(np.ascontiguousarray(values)))
        self._kernels, self._temperature = kernels, temperature
        self._rows = np.ascontiguousarray(np.concatenate(rows))
        self._columns = np.ascontiguousarray(np.concatenate(columns))
        self._weights = np.ascontiguousarray(np.concatenate(weights))
        self._starts = np.asarray(starts, dtype=np.int64)
        self._sums = np.asarray(sums, dtype=np.float64)
        if np.any(self._sums <= 0.0):
            raise ValueError("Every sub-basin mask needs a positive weight sum.")
        self._box = (int(self._rows.min()), int(self._rows.max()), int(self._columns.min()), int(self._columns.max()))
        self._grid_columns = grid.columns
        self._anchor = (kernels.placement_region.anchor_row, kernels.placement_region.anchor_column)
        self._grid_rows = grid.rows
        self._lapse = lapse_rate if adjusted else None
        self._terrain: np.ndarray | None = None
        self._target: np.ndarray | None = None
        if adjusted:
            # The terrain is a one-day block on the whole grid; the target heights are its gather at no shift.
            self._terrain = np.ascontiguousarray(elevation.values.reshape(-1))
            for index in range(self.sub_basin_count):
                span = slice(int(self._starts[index]), int(self._starts[index + 1]))
                missing = int(np.count_nonzero(np.isnan(
                    self._terrain[self._rows[span] * grid.columns + self._columns[span]])))
                if missing:
                    raise ValueError(f"The elevation is NaN on {missing} cell(s) of sub-basin {index}; a lapse-rate "
                                     "adjustment needs terrain on every sub-basin cell.")
            target = np.empty((1, self.sub_basin_count))
            _compiled.sub_basin_daily_means(self._terrain, 1, grid.rows, grid.columns, self._rows, self._columns,
                                            self._weights, self._starts, self._sums, 0, 0, target)
            self._target = target[0]

    @property
    def is_adjusted(self) -> bool:
        """Whether a lapse-rate adjustment applies (an elevation grid and a rate other than none)."""
        return self._lapse is not None

    @property
    def watershed_box(self) -> tuple[int, int, int, int]:
        """The sub-basin cells' bounding box on the catalog grid: ``(first_row, rows, first_column, columns)``."""
        box = self._box
        return box[0], box[1] - box[0] + 1, box[2], box[3] - box[2] + 1

    def _rates(self, storm_index: int, days: int) -> np.ndarray:
        """Return the lapse rate of each block day of a storm, by its calendar month."""
        return self._lapse.rate_for_months(_block_months(self._temperature.block_start(storm_index), days))

    @property
    def sub_basin_count(self) -> int:
        """The number of sub-basins."""
        return int(self._sums.size)

    @property
    def weight_sums(self) -> np.ndarray:
        """Each sub-basin's plain weight sum (sequential in mask order)."""
        return self._sums.copy()

    @property
    def temperature(self) -> CatalogTemperature:
        """The temperature blocks."""
        return self._temperature

    def write(self, storm_index: int, placement_index: int, destination: np.ndarray) -> int:
        """Write one placed storm's per-sub-basin daily means into ``destination[:days]``; return the days.

        Parameters
        ----------
        storm_index : int
            The storm's catalog index.
        placement_index : int
            The flat placement index (the precipitation's).
        destination : numpy.ndarray
            A writable C-contiguous float64 ``(days_max, sub_basins)`` buffer with ``days_max`` at least the
            storm's days; rows past the storm's days are set to NaN.

        Returns
        -------
        int
            The days the storm's block holds.

        Raises
        ------
        ValueError
            If an index is out of range, the placement reads outside the storm's footprint, the buffer misfits, or
            (adjusted) the elevation is NaN on a source cell the placement reads.
        """
        catalog = self._kernels.catalog
        j = operator.index(storm_index)
        if not 0 <= j < len(catalog.storms):
            raise ValueError(f"storm_index must be in [0, {len(catalog.storms)}); got {j}.")
        storm = catalog.storms[j]
        placement = operator.index(placement_index)
        row_shift = placement // self._grid_columns - self._anchor[0]
        column_shift = placement % self._grid_columns - self._anchor[1]
        box = self._box
        if (placement < 0 or placement >= catalog.grid.cell_count
                or box[0] + row_shift < storm.footprint_row
                or box[1] + row_shift > storm.footprint_row + storm.footprint_rows - 1
                or box[2] + column_shift < storm.footprint_column
                or box[3] + column_shift > storm.footprint_column + storm.footprint_columns - 1):
            raise ValueError(f"placement_index {placement} places the sub-basins of storm {j} outside its footprint.")
        block = self._temperature.block(j)
        days = int(block.shape[0])
        if (not isinstance(destination, np.ndarray) or destination.dtype != np.float64 or destination.ndim != 2
                or destination.shape[0] < days or destination.shape[1] != self.sub_basin_count
                or not destination.flags.c_contiguous or not destination.flags.writeable):
            raise ValueError(f"destination must be a writable C-contiguous float64 array of at least {days} rows and "
                             f"{self.sub_basin_count} columns.")
        flat = np.ascontiguousarray(block).reshape(-1)
        _compiled.sub_basin_daily_means(flat, days, storm.footprint_rows, storm.footprint_columns, self._rows,
                                        self._columns, self._weights, self._starts, self._sums,
                                        row_shift - storm.footprint_row, column_shift - storm.footprint_column,
                                        destination)
        if self._lapse is not None:
            source = np.empty((1, self.sub_basin_count))
            _compiled.sub_basin_daily_means(self._terrain, 1, self._grid_rows, self._grid_columns, self._rows,
                                            self._columns, self._weights, self._starts, self._sums, row_shift,
                                            column_shift, source)
            if np.isnan(source[0]).any():
                raise ValueError(_nan_source_message(j, placement))
            rise = self._target - source[0]
            destination[:days] = destination[:days] - self._rates(j, days)[:, None] * rise[None, :]
        destination[days:] = np.nan
        return days

    def _shifts(self, storm_index: int, placement_indices: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return the footprint-local shifts of placements of one storm, checking each lies inside its footprint."""
        catalog = self._kernels.catalog
        storm = catalog.storms[storm_index]
        placements = np.asarray(placement_indices, dtype=np.int64)
        row_shift = placements // self._grid_columns - self._anchor[0]
        column_shift = placements % self._grid_columns - self._anchor[1]
        box = self._box
        bad = ((placements < 0) | (placements >= catalog.grid.cell_count)
               | (box[0] + row_shift < storm.footprint_row)
               | (box[1] + row_shift > storm.footprint_row + storm.footprint_rows - 1)
               | (box[2] + column_shift < storm.footprint_column)
               | (box[3] + column_shift > storm.footprint_column + storm.footprint_columns - 1))
        if bad.any():
            raise ValueError(f"placement_index {int(placements[np.flatnonzero(bad)[0]])} places the sub-basins of storm "
                             f"{storm_index} outside its footprint.")
        return (np.ascontiguousarray(row_shift - storm.footprint_row),
                np.ascontiguousarray(column_shift - storm.footprint_column))

    def write_many(self, storm_index: int, placement_indices: np.ndarray, destination: np.ndarray) -> int:
        """Write one storm's daily means at many placements into ``destination[e, :days]``; return the days.

        Parameters
        ----------
        storm_index : int
            The storm's catalog index.
        placement_indices : numpy.ndarray
            The placements, one per destination row.
        destination : numpy.ndarray
            A writable C-contiguous float64 ``(placements, days_max, sub_basins)`` buffer; days past the storm's are
            set to NaN.

        Returns
        -------
        int
            The days the storm's block holds.

        Raises
        ------
        ValueError
            As ``write``.
        """
        j = operator.index(storm_index)
        if not 0 <= j < len(self._kernels.catalog.storms):
            raise ValueError(f"storm_index must be in [0, {len(self._kernels.catalog.storms)}); got {j}.")
        storm = self._kernels.catalog.storms[j]
        block = self._temperature.block(j)
        days = int(block.shape[0])
        placements = np.asarray(placement_indices, dtype=np.int64)
        if (not isinstance(destination, np.ndarray) or destination.dtype != np.float64 or destination.ndim != 3
                or destination.shape[0] != placements.size or destination.shape[1] < days
                or destination.shape[2] != self.sub_basin_count or not destination.flags.c_contiguous
                or not destination.flags.writeable):
            raise ValueError("destination must be a writable C-contiguous float64 (placements, days, sub-basins) array.")
        rows, columns = self._shifts(j, placements)
        flat = np.ascontiguousarray(block).reshape(-1)
        compact = np.empty((placements.size, days, self.sub_basin_count))
        _compiled.placed_daily_means(flat, days, storm.footprint_rows, storm.footprint_columns, self._rows,
                                     self._columns, self._weights, self._starts, self._sums, rows, columns, compact)
        if self._lapse is not None:
            source = np.empty((placements.size, 1, self.sub_basin_count))
            _compiled.placed_daily_means(self._terrain, 1, self._grid_rows, self._grid_columns, self._rows,
                                         self._columns, self._weights, self._starts, self._sums,
                                         np.ascontiguousarray(rows + storm.footprint_row),
                                         np.ascontiguousarray(columns + storm.footprint_column), source)
            missing = np.isnan(source[:, 0, :]).any(axis=1)
            if missing.any():
                raise ValueError(_nan_source_message(j, int(placements[np.flatnonzero(missing)[0]])))
            rise = self._target[None, :] - source[:, 0, :]
            compact = compact - self._rates(j, days)[None, :, None] * rise[:, None, :]
        destination[:, :days] = compact
        destination[:, days:] = np.nan
        return days

    def grid(self, storm_index: int, placement_index: int) -> np.ndarray:
        """Return one placed storm's cell-by-cell daily temperatures over the watershed box, kelvin.

        Cell ``(r, c)`` of the box (``watershed_box``; row 0 its bottom row) on day ``d`` holds ``T[d, r + dr, c +
        dc]``, less ``Gamma(month(B + d)) * (Z[r, c] - Z[r + dr, c + dc])`` when adjusted, every cell of the box
        whether or not a sub-basin covers it.

        Parameters
        ----------
        storm_index : int
            The storm's catalog index.
        placement_index : int
            The flat placement index (the precipitation's).

        Returns
        -------
        numpy.ndarray
            ``(days, box_rows, box_columns)`` float64.

        Raises
        ------
        ValueError
            If an index is out of range, the placement reads outside the storm's footprint, or (adjusted) the
            elevation is NaN on a watershed-box cell the placement reads.
        """
        j = operator.index(storm_index)
        if not 0 <= j < len(self._kernels.catalog.storms):
            raise ValueError(f"storm_index must be in [0, {len(self._kernels.catalog.storms)}); got {j}.")
        storm = self._kernels.catalog.storms[j]
        local_rows, local_columns = self._shifts(j, np.array([operator.index(placement_index)]))
        r0, height, c0, width = self.watershed_box
        block = self._temperature.block(j)
        row, column = r0 + int(local_rows[0]), c0 + int(local_columns[0])
        values = block[:, row:row + height, column:column + width].astype(np.float64)
        if self._lapse is None:
            return values
        dr, dc = int(local_rows[0]) + storm.footprint_row, int(local_columns[0]) + storm.footprint_column
        terrain = self._terrain.reshape(self._grid_rows, self._grid_columns)
        rise = terrain[r0:r0 + height, c0:c0 + width] - terrain[r0 + dr:r0 + dr + height, c0 + dc:c0 + dc + width]
        if np.isnan(rise).any():
            raise ValueError(_nan_source_message(j, operator.index(placement_index), "watershed box"))
        return values - self._rates(j, int(block.shape[0]))[:, None, None] * rise[None, :, :]


def transposed_temperature(kernels: ResponseKernels, temperature: CatalogTemperature, storm_index: int,
                           placement_index: int, *, elevation: ElevationGrid | None = None,
                           lapse_rate: LapseRate | None = None) -> np.ndarray:
    """Return one placed storm's per-sub-basin daily-mean temperatures, ``(days, sub_basins)`` kelvin.

    Parameters
    ----------
    kernels : stochastics.transposition.kernels.ResponseKernels
        Prepared kernels with the sub-basin masks.
    temperature : stochastics.catalog.temperature.CatalogTemperature
        The catalog's temperature blocks.
    storm_index : int
        The storm's catalog index.
    placement_index : int
        The precipitation's placement index.
    elevation : stochastics.geometry.elevation.ElevationGrid, optional
        Terrain on the catalog grid; given together with ``lapse_rate``.
    lapse_rate : stochastics.geometry.elevation.LapseRate, optional
        The lapse rate; given together with ``elevation``.

    Returns
    -------
    numpy.ndarray
        The daily means.
    """
    transposer = TemperatureTransposer(kernels, temperature, elevation=elevation, lapse_rate=lapse_rate)
    out = np.empty((temperature.block(storm_index).shape[0], transposer.sub_basin_count))
    transposer.write(storm_index, placement_index, out)
    return out


def transposed_temperature_grid(kernels: ResponseKernels, temperature: CatalogTemperature, storm_index: int,
                                placement_index: int, *, elevation: ElevationGrid | None = None,
                                lapse_rate: LapseRate | None = None) -> np.ndarray:
    """Return one placed storm's cell-by-cell daily temperatures over the watershed box, ``(days, rows, cols)`` K.

    Cell ``(r, c)`` of the box holds ``T[d, r + dr, c + dc] - Gamma(month(B + d)) * (Z[r, c] - Z[r + dr, c + dc])``,
    the gridded form of the lumped adjustment (``TemperatureTransposer.grid``); the box is the bounding box of the
    sub-basin cells (``TemperatureTransposer.watershed_box``), row 0 its bottom row.

    Parameters
    ----------
    kernels : stochastics.transposition.kernels.ResponseKernels
        Prepared kernels with the sub-basin masks.
    temperature : stochastics.catalog.temperature.CatalogTemperature
        The catalog's temperature blocks.
    storm_index : int
        The storm's catalog index.
    placement_index : int
        The precipitation's placement index.
    elevation : stochastics.geometry.elevation.ElevationGrid, optional
        Terrain on the catalog grid; given together with ``lapse_rate``.
    lapse_rate : stochastics.geometry.elevation.LapseRate, optional
        The lapse rate; given together with ``elevation``. Without both the grids are unadjusted.

    Returns
    -------
    numpy.ndarray
        The daily grids, float64.

    Examples
    --------
    >>> grids = transposed_temperature_grid(kernels, temperature, 0, placement, elevation=terrain,
    ...                                     lapse_rate=LapseRate.constant(0.0065))  # doctest: +SKIP
    """
    transposer = TemperatureTransposer(kernels, temperature, elevation=elevation, lapse_rate=lapse_rate)
    return transposer.grid(storm_index, placement_index)


def _day_of_year(ticks: np.ndarray) -> np.ndarray:
    """Return the calendar day of year (1 to 366) of naive .NET ticks, as ``DateTime.DayOfYear``."""
    days = (np.asarray(ticks, dtype=np.int64) // _TICKS_PER_DAY - _UNIX_EPOCH_DAY).astype("datetime64[D]")
    return (days - days.astype("datetime64[Y]").astype("datetime64[D]")).astype(np.int64) + 1


def _day_length_hours(latitude_degrees: float, day_of_year: int) -> float:
    """Return the Hamon day length, the expression order of ``HamonEvapotranspiration.ComputeDayLengthHours``."""
    declination = 23.45 * math.pi / 180.0 * math.sin(2.0 * math.pi * (284.0 + day_of_year) / 365.0)
    latitude = latitude_degrees * math.pi / 180.0
    cos_omega = -math.tan(latitude) * math.tan(declination)
    if cos_omega <= -1.0:
        return 24.0
    if cos_omega >= 1.0:
        return 0.0
    return 24.0 * math.acos(cos_omega) / math.pi


def hamon_pet(kelvin: np.ndarray, block_start_ticks: np.ndarray, latitudes: Sequence[float], *,
              coefficient: float = DEFAULT_HAMON_COEFFICIENT, unit_system: str = "USCustomary") -> np.ndarray:
    """Return the Hamon PET of daily-mean temperatures, per event, day and sub-basin.

    Parameters
    ----------
    kelvin : numpy.ndarray
        ``(events, days, sub_basins)`` daily means in kelvin (NaN gives NaN).
    block_start_ticks : numpy.ndarray
        Each event's block start ``B`` (00:00) as .NET ticks; day ``d`` is the calendar day ``B + d`` days.
    latitudes : sequence of float
        Each sub-basin's latitude in degrees.
    coefficient : float, default 0.0055
        The Hamon coefficient.
    unit_system : {"USCustomary", "Metric"}, default "USCustomary"
        Inches per day or millimetres per day.

    Returns
    -------
    numpy.ndarray
        The PET, shaped like ``kelvin``.

    Raises
    ------
    ValueError
        If the shapes misfit, the coefficient is not positive, or the unit system is unknown.
    """
    values = np.asarray(kelvin, dtype=np.float64)
    starts = np.asarray(block_start_ticks, dtype=np.int64)
    lats = np.asarray(latitudes, dtype=np.float64)
    if values.ndim != 3 or starts.shape != (values.shape[0],) or lats.shape != (values.shape[2],):
        raise ValueError("kelvin must be (events, days, sub_basins) with one window start per event and one latitude "
                         "per sub-basin.")
    if not (math.isfinite(coefficient) and coefficient > 0.0):
        raise ValueError(f"coefficient must be positive; got {coefficient!r}.")
    if unit_system not in ("USCustomary", "Metric"):
        raise ValueError(f"unit_system must be 'USCustomary' or 'Metric'; got {unit_system!r}.")
    day_ticks = starts[:, None] + np.arange(values.shape[1], dtype=np.int64)[None, :] * _TICKS_PER_DAY
    doy = _day_of_year(day_ticks)
    table = np.array([[_day_length_hours(float(lat), day) for lat in lats.tolist()] for day in range(367)])
    relative = table[doy] / 12.0  # (events, days, sub_basins)
    celsius = values - _ZERO_CELSIUS
    saturation = 6.108 * np.exp(17.27 * celsius / (celsius + 237.3))
    density = 216.7 * saturation / (celsius + 273.15)
    pet = coefficient * relative * relative * density
    pet = np.where(celsius <= 0.0, 0.0, pet)
    pet = np.where(np.isnan(values), np.nan, pet)
    return pet * MILLIMETRES_PER_INCH if unit_system == "Metric" else pet


@dataclass(frozen=True, eq=False)
class TemperatureForcing:
    """The co-transposed temperature of a recipe's events.

    Parameters
    ----------
    event_index : numpy.ndarray
        The events, ``int64``.
    block_start_ticks : numpy.ndarray
        Each event's block start ``B``: 00:00 of the real calendar day holding its storm date minus the antecedent
        offset, .NET ticks.
    days : numpy.ndarray
        The days each event's storm block holds.
    kelvin : numpy.ndarray
        ``(events, days_max, sub_basins)`` daily means, NaN past an event's days.
    pet : numpy.ndarray or None
        Hamon PET of the same shape (inches or millimetres per day), or None without latitudes.
    pet_units : str or None
        ``"in/day"``, ``"mm/day"`` or None.
    """

    event_index: np.ndarray
    block_start_ticks: np.ndarray
    days: np.ndarray
    kelvin: np.ndarray
    pet: np.ndarray | None
    pet_units: str | None

    def degrees(self, unit_system: str = "USCustomary") -> np.ndarray:
        """Return the daily means in degrees Fahrenheit (``1.8 (T - 273.15) + 32``) or Celsius.

        Parameters
        ----------
        unit_system : {"USCustomary", "Metric"}, default "USCustomary"
            Fahrenheit or Celsius.

        Returns
        -------
        numpy.ndarray
            The converted means.
        """
        celsius = self.kelvin - _ZERO_CELSIUS
        return celsius if unit_system == "Metric" else celsius * 1.8 + 32.0


def materialize_temperature(recipe: Recipe, kernels: ResponseKernels, temperature: CatalogTemperature, *,
                            latitudes: Sequence[float] | None = None,
                            coefficient: float = DEFAULT_HAMON_COEFFICIENT, routed_only: bool = True,
                            unit_system: str | None = None, elevation: ElevationGrid | None = None,
                            lapse_rate: LapseRate | None = None) -> TemperatureForcing:
    """Return the co-transposed daily-mean temperature (and Hamon PET) of a storm-transposition recipe's events.

    Parameters
    ----------
    recipe : stochastics.recipe.model.Recipe
        A storm-transposition recipe of the kernels' catalog (``storm_index`` and ``placement_index`` columns).
    kernels : stochastics.transposition.kernels.ResponseKernels
        Prepared kernels whose sub-basin masks are the forcing units, in their declared order.
    temperature : stochastics.catalog.temperature.CatalogTemperature
        The catalog's temperature blocks; when the recipe declares a temperature fingerprint they must match it.
    latitudes : sequence of float, optional
        Each sub-basin's latitude in degrees; when given, Hamon PET is returned too.
    coefficient : float, default 0.0055
        The Hamon coefficient.
    routed_only : bool, default True
        Materialize only the routed events (status 0).
    unit_system : str, optional
        The PET unit system; defaults to the recipe grid's.
    elevation : stochastics.geometry.elevation.ElevationGrid, optional
        Terrain on the catalog grid; given together with ``lapse_rate``, exactly when the recipe declares an
        elevation adjustment, and then matching its elevation fingerprint.
    lapse_rate : stochastics.geometry.elevation.LapseRate, optional
        The declared lapse rate; given together with ``elevation``.

    Returns
    -------
    TemperatureForcing
        The temperatures of the events, in event order.

    Raises
    ------
    ValueError
        If the recipe is not a storm-transposition recipe of this catalog and temperature, the elevation or lapse
        rate differs from the declared adjustment (or is given for a recipe declaring none), or an event places the
        sub-basins outside its storm's footprint.
    """
    if not isinstance(recipe, Recipe):
        raise TypeError("recipe must be a Recipe.")
    if not recipe.manifest.design.startswith("sst-"):
        raise ValueError(f"materialize_temperature applies to storm-transposition recipes; got {recipe.manifest.design}.")
    catalog: StormCatalog = kernels.catalog
    fingerprint = recipe.manifest.inputs.get("catalog_fingerprint")
    if fingerprint is not None and fingerprint != catalog.content_fingerprint:
        raise ValueError("The recipe was decided on another catalog than the kernels'.")
    declared = recipe.manifest.inputs.get("temperature_fingerprint")
    if declared is not None and declared != temperature.fingerprint:
        raise ValueError(f"The recipe declares temperature {declared}; the blocks given are {temperature.fingerprint}.")
    _check_declared_adjustment(recipe, elevation, lapse_rate, required=True)
    transposer = TemperatureTransposer(kernels, temperature, elevation=elevation, lapse_rate=lapse_rate)
    events = recipe.events()
    keep = events["status"] == 0 if routed_only else np.ones(events.rows, dtype=bool)
    index = events["event_index"][keep]
    storms = events["storm_index"][keep].astype(np.int64)
    placements = events["placement_index"][keep].astype(np.int64)
    days_max = int(temperature.storm_days.max())
    kelvin = np.empty((index.size, days_max, transposer.sub_basin_count))
    days = np.empty(index.size, dtype=np.int32)
    # The events of one storm read the same block, so they are evaluated together in one compiled call (the
    # values do not depend on the grouping).
    order = np.argsort(storms, kind="stable")
    breaks = np.flatnonzero(np.diff(storms[order])) + 1
    for group in np.split(order, breaks) if order.size else []:
        out = np.empty((group.size, days_max, transposer.sub_basin_count))
        days[group] = transposer.write_many(int(storms[group[0]]), placements[group], out)
        kelvin[group] = out
    starts = temperature.block_start_ticks()[storms] if index.size else np.zeros(0, dtype=np.int64)
    pet, units = None, None
    if latitudes is not None:
        system = recipe.manifest.grid.unit_system if unit_system is None else unit_system
        pet = hamon_pet(kelvin, starts, latitudes, coefficient=coefficient, unit_system=system)
        units = "mm/day" if system == "Metric" else "in/day"
    return TemperatureForcing(index.astype(np.int64), starts, days, kelvin, pet, units)
