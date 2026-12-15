"""The SST's water-balance inputs against the AORC record: storm rain volume, temperature and Hamon potential ET.

An SST event carries three inputs into the runoff model: its rain, its co-transposed daily-mean temperature and the Hamon
potential ET of that temperature (``use_transposed_temperature``). If all three match the record, a water-balance error
of the simulated flows comes from the model's losses. Nothing here touches the runoff model.

- **SST.** Each catalog storm's temperature block (28 days from the storm, kelvin) gives four fields: the mean temperature
  and the Hamon depth over the first 7 and over all 28 days. Hamon is the HEC-HMS form (``HamonEvapotranspiration.
  ComputeHecHmsDailyPetMillimeters``): C x 25.4 x (daylight / 12) x vapour density, zero at or below 0 C, with the study's
  coefficient and latitude for the daylight, as the POR's. The storm's depth and the four fields
  are correlated with each region's kernel over every placement, so the statistics are exact over the pair measure: all
  pairs, and pairs deeper than ``DEEP_IN`` at the basin; by storm month, for the exposure and seasonal storm laws. A block is
  NaN past the cells its placements read and on a day with a missing hour (``MissingCells``). A pair whose 28 days read a
  missing hour is left out of every statistic and the rest renormalized; the share left out is in the tables' head.
- **Record.** The same statistics from the hourly AORC record, where the study has one: over every day (``climate``), the 28 days from each basin storm
  deeper than ``DEEP_IN`` (``storms``), and over the 28 days from each catalog storm's own date (``same_dates``), the pairing
  of the transposed temperature with the basin's own on the same dates. The record's temperature is the study's ``record_series``,
  or else the one the ``temperature_record`` step forms on the masks (``record_temperature``). The basin reads its own column ``BA``,
  measured on its watershed, where the record has one; a region of sub-basins is their area-weighted mean.
- **Storm rain.** The annual rain volume in storms above each depth at the basin scale: lambda x the exact partial mean of the
  pair depths, against the record's declustered basin storms. Rain at basin scale is a total of events, not a continuous
  annual precipitation: the SST has none.

The distributions behind the means are kept too, as exact histograms over the pairs, so ``met_quantiles.csv`` and
``met_density.csv`` carry the QQ plots and densities of each statistic by season.

Writes ``met_monthly_<variant>.csv``, ``met_quantiles_<variant>.csv``, ``met_density_<variant>.csv`` and ``rain_volume_<variant>.csv``
among the study's tables from the catalog, and needs ``measure.py``'s measure of the variant for its storm laws and rates. The
variant's normal grid sets which pairs are deep; temperature itself is not normalized.

**Lapse rate.** With ``recipe.temperature.lapse_rate`` set, the SST temperature is adjusted for height as
``stochastics.apply.temperature`` adjusts an event's: day ``d`` of a region at placement ``p`` is ``T(p, d) - Gamma(month(B + d)) x
(Zbar_target - Zbar_source(p))``, with ``Zbar_target`` the region's mean terrain height over its own kernel, ``Zbar_source(p)`` that of
the cells the placement reads (the same kernel, correlated with the terrain), and ``month(B + d)`` the calendar month of the block's
day. A positive rate cools a region higher than the cells its temperature came from. Hamon reads the adjusted temperature: each
cell read is moved to the region's mean height, ``T(c, d) + Gamma (Z(c) - Zbar_target)``, before its PET, which the region's kernel
then averages as before. The terrain is an ``ElevationGrid`` area-averaged from the study's DEM onto the catalog grid, built once per
DEM and grid and kept under ``data_dir`` (``cached_elevation``); ``monthly-estimated`` regresses twelve rates from the catalog's own
temperature blocks within the transposition domain (``estimate_monthly_lapse_rates``, months without enough data filled with the
standard atmosphere's 6.5 K/km), also kept. A placement that reads a cell without terrain is left out as a gap is. The rates used
are written to ``met_lapse_rate.csv`` beside the standard atmosphere, and each region's mean heights to ``met_lapse_elevation.csv``.
The record's side is the basin's own temperature and is not adjusted. Without a rate nothing is adjusted and the tables are the
plain gather's, bit for bit.
"""

from __future__ import annotations

import hashlib
import json
from datetime import datetime
from pathlib import Path

import numpy as np

from stochastics.study.sst_steps.common import (
    NO_PROGRESS,
    Table,
    num,
    omit,
    read_commented_csv,
    resolved_grid,
    stored_grid,
)
from stochastics.study.sst_steps.forcing import load_record
from stochastics.study.sst_steps.measure import (
    BIN_IN,
    correlate,
    correlation_spectrum,
    geometry,
    load_grid,
    load_normal,
    scale_table,
    survival_at_edges,
)
from stochastics.study.sst_steps.tables import subbasin_areas
from stochastics.study.sst_study import BASIN_SCALE, SstStudy

__all__ = ["DEEP_IN", "ELEVATION_FOLDER", "LAPSE_ELEVATION_TABLE", "LAPSE_RATE_TABLE", "STANDARD_LAPSE_RATE", "MissingCells", "PlacedTerrain",
           "TERRAIN_FILL", "bin_edges", "block_months", "cached_elevation", "cached_terrain", "fill_missing_terrain", "hamon_mm", "histogram_quantiles", "lapse_rate_of", "met_variants", "pair_moments",
           "partial_volume", "record_temperature", "run", "storm_surfaces", "unread_cells", "write_lapse_tables", "write_variant"]

ELEVATION_FOLDER = "elevation"
"""The folder under ``data_dir`` of the cached elevation grids and estimated lapse rates."""

LAPSE_RATE_TABLE = "met_lapse_rate.csv"
"""The table of the twelve monthly lapse rates used."""

LAPSE_ELEVATION_TABLE = "met_lapse_elevation.csv"
"""The table of each region's mean terrain heights: its own and those of the cells its placements read."""

STANDARD_LAPSE_RATE = 0.0065
"""The U.S. Standard Atmosphere (1976) tropospheric gradient, K/m: the comparison of the rate table and the fill of an estimate."""

SCRIPT = "stochastics.study.sst_steps.met"

DEEP_IN = 2.0
WINDOWS_DAYS = (7, 28)
VOLUME_DEPTHS_IN = (1.0, 2.0, 3.0, 4.0)
FIELDS = {"t7": (0.0, 0.5), "t28": (0.0, 0.5), "pet7": (0.0, 0.02), "pet28": (0.0, 0.05)}
"""The histogram of each statistic: the first edge and the bin width (``HISTOGRAM_BINS`` bins)."""

HISTOGRAM_BINS = 220
DENSITY_MERGE = 4
"""Histogram bins per bin of the written densities."""

QUANTILES = (1, 2, 5, 10, 20, 30, 40, 50, 60, 70, 80, 90, 95, 98, 99)
SEASONS = {"DJF": (12, 1, 2), "MAM": (3, 4, 5), "JJA": (6, 7, 8), "SON": (9, 10, 11)}
def hamon_mm(celsius: np.ndarray, day_of_year: int, latitude_degrees: float, coefficient: float) -> np.ndarray:
    """Return the HEC-HMS daily Hamon depth in millimetres (``ComputeHecHmsDailyPetMillimeters``).

    Parameters
    ----------
    celsius : numpy.ndarray
        The daily mean temperature, °C.
    day_of_year : int
        The day of the year, 1 to 365, that sets the solar declination.
    latitude_degrees : float
        The latitude of the daylight hours, degrees.
    coefficient : float
        The Hamon coefficient.

    Returns
    -------
    numpy.ndarray
        The day's potential ET, mm, in the shape of ``celsius``; zero at or below 0 °C.
    """
    latitude = np.radians(latitude_degrees)
    declination = np.radians(23.45) * np.sin(2.0 * np.pi * day_of_year / 365.0 - 1.39)
    angle = np.arccos(np.clip(-np.tan(latitude) * np.tan(declination), -1.0, 1.0))
    daylight = 24.0 / np.pi * angle
    saturation = 0.6108 * np.exp(17.27 * celsius / (celsius + 237.3)) * 10.0
    density = 216.7 * saturation / (celsius + 273.16)
    return np.where(celsius > 0.0, coefficient * 25.4 * daylight / 12.0 * density, 0.0)


def bin_edges(field: str) -> np.ndarray:
    """Return a statistic's histogram edges.

    Parameters
    ----------
    field : str
        The statistic, a key of ``FIELDS``: ``t7``, ``t28`` (°F), ``pet7`` or ``pet28`` (in).

    Returns
    -------
    numpy.ndarray
        The ``HISTOGRAM_BINS + 1`` edges, in the statistic's units.
    """
    first, width = FIELDS[field]
    return first + width * np.arange(HISTOGRAM_BINS + 1)


def histogram_quantiles(counts: np.ndarray, edges: np.ndarray, percents: tuple[int, ...] = QUANTILES) -> np.ndarray:
    """Return percentiles of a weighted histogram, linear inside the bin.

    Parameters
    ----------
    counts : numpy.ndarray
        The weight of each bin.
    edges : numpy.ndarray
        The bin edges, one more than ``counts``.
    percents : tuple of int, optional
        The percentiles, 0 to 100; ``QUANTILES`` by default.

    Returns
    -------
    numpy.ndarray
        The value at each percentile, in the units of ``edges``.
    """
    cumulative = np.concatenate([[0.0], np.cumsum(counts)])
    return np.interp(np.array(percents) / 100.0 * cumulative[-1], cumulative, edges)


def partial_volume(mass: np.ndarray, depth_in: float) -> float:
    """Return the partial mean of the depth above ``depth_in`` from bin masses (``measure.depth_bins`` layout).

    Each bin whose upper edge is above ``depth_in`` adds its mass times its midpoint.

    Parameters
    ----------
    mass : numpy.ndarray
        The probability mass of each depth bin, bin 0 dry.
    depth_in : float
        The depth, in.

    Returns
    -------
    float
        The partial mean, in: the sum over those bins of mass times midpoint.
    """
    upper = (np.arange(mass.size) * BIN_IN)
    return float(np.sum(mass[upper > depth_in] * (upper[upper > depth_in] - BIN_IN / 2.0)))


def pair_moments(surface: np.ndarray, keep: np.ndarray | None) -> tuple[np.ndarray, np.ndarray]:
    """Return each row's mean and mean square over the placements kept (every one when ``keep`` is None), 0 where none is.

    Parameters
    ----------
    surface : numpy.ndarray
        The ``(rows, placements)`` values.
    keep : numpy.ndarray or None
        The ``(rows, placements)`` placements to keep; None keeps every one.

    Returns
    -------
    tuple of numpy.ndarray
        Each row's mean and mean square.
    """
    if keep is None:
        return surface.mean(axis=1), (surface ** 2).mean(axis=1)
    counts = keep.sum(axis=1)
    values = np.where(keep, surface, 0.0)
    zeros = np.zeros(len(surface))
    return (np.divide(values.sum(axis=1), counts, out=zeros.copy(), where=counts > 0),
            np.divide((values ** 2).sum(axis=1), counts, out=zeros, where=counts > 0))


class MissingCells:
    """``correlate`` for fields with NaN cells: a placement whose kernel reaches one is NaN, every other the direct sum.

    A temperature block is NaN where the extraction holds no value: past the cells the storm's placements read, and on a day with a
    missing hour. One NaN in an FFT spreads to every placement, so the NaN cells are zeroed before the transform and the placements
    that reach one are marked after it. A field with no NaN is correlated as it is.

    Parameters
    ----------
    kernels : numpy.ndarray
        The ``(kernels, rows, columns)`` region kernels; a cell is in a kernel's support where its weight is positive.
    shape : tuple of int
        The grid's ``(rows, columns)``.
    row_shift, column_shift : numpy.ndarray
        The placement shifts, in cells.
    """

    def __init__(self, kernels: np.ndarray, shape: tuple[int, int], row_shift: np.ndarray, column_shift: np.ndarray) -> None:
        self._support = correlation_spectrum((kernels > 0).astype(float), shape)
        self._shift = (row_shift, column_shift)
        self._missing = None
        self._reaches = None

    def reaches(self, missing: np.ndarray) -> np.ndarray:
        """Return ``(kernels, placements)``, True where the kernel covers a missing cell: a count of cells, so no rounding decides it.

        The result of the last ``missing`` is kept and reused while the same cells are asked for.

        Parameters
        ----------
        missing : numpy.ndarray
            The ``(rows, columns)`` cells, True where missing.

        Returns
        -------
        numpy.ndarray
            ``(kernels, placements)``, True where the placed kernel reaches a missing cell.
        """
        if self._missing is None or not np.array_equal(missing, self._missing):
            pad, spectra = self._support
            self._missing, self._reaches = missing, correlate(missing.astype(float), spectra, pad, *self._shift) > 0.5
        return self._reaches

    def correlate(self, field: np.ndarray, spectra: np.ndarray, pad: tuple[int, int]) -> np.ndarray:
        """Return ``correlate(field, ...)`` with the placements that reach a NaN cell NaN.

        Parameters
        ----------
        field : numpy.ndarray
            The ``(rows, columns)`` field, NaN where it holds no value.
        spectra : numpy.ndarray
            The conjugated kernel spectra (``correlation_spectrum``).
        pad : tuple of int
            The padded size of the spectra.

        Returns
        -------
        numpy.ndarray
            ``(kernels, placements)``, each kernel's weighted sum of the field at each placement.
        """
        missing = np.isnan(field)
        if not missing.any():
            return correlate(field, spectra, pad, *self._shift)
        surface = correlate(np.where(missing, 0.0, field), spectra, pad, *self._shift)
        surface[self.reaches(missing)] = np.nan
        return surface

    def correlate_each(self, fields: np.ndarray, spectra: np.ndarray, pad: tuple[int, int]) -> np.ndarray:
        """Return each kernel's correlation with its own field, ``(kernels, placements)``, NaN where it reaches a NaN cell.

        Parameters
        ----------
        fields : numpy.ndarray
            The ``(kernels, rows, columns)`` fields, one per kernel, NaN where they hold no value.
        spectra : numpy.ndarray
            The conjugated kernel spectra (``correlation_spectrum``), one per field.
        pad : tuple of int
            The padded size of the spectra.

        Returns
        -------
        numpy.ndarray
            ``(kernels, placements)``, kernel ``k``'s weighted sum of field ``k`` at each placement.
        """
        out = np.empty((len(fields), self._shift[0].size))
        for k, field in enumerate(fields):
            missing = np.isnan(field)
            out[k] = correlate(np.where(missing, 0.0, field) if missing.any() else field, spectra[k:k + 1], pad, *self._shift)[0]
            if missing.any():
                out[k, self.reaches(missing)[k]] = np.nan
        return out


def unread_cells(block: np.ndarray) -> np.ndarray:
    """Return the cells of a temperature block the extraction never read: NaN on every day.

    A missing hour leaves a cell NaN on its day only; a cell past what the extraction read is NaN on all of them.

    Parameters
    ----------
    block : numpy.ndarray
        The storm's daily temperature, ``(days, rows, columns)``.

    Returns
    -------
    numpy.ndarray
        ``(rows, columns)``, True where the cell holds no day.
    """
    return np.isnan(block).all(axis=0)


def block_months(start: datetime, days: int) -> np.ndarray:
    """Return the calendar month, 1 to 12, of each day ``start + d`` of a block.

    Parameters
    ----------
    start : datetime.datetime
        The block's first day.
    days : int
        The days the block holds.

    Returns
    -------
    numpy.ndarray
        The ``days`` months, as integers.
    """
    first = np.datetime64(start.date(), "D") + np.arange(days)
    return first.astype("datetime64[M]").astype(np.int64) % 12 + 1


class PlacedTerrain:
    """The heights of a lapse-rate adjustment: each region's mean terrain height, and that of the cells each placement reads.

    ``target[k]`` is kernel ``k``'s weighted mean of the terrain on its own cells and ``source[k, p]`` the same mean over the cells
    placement ``p`` reads, the terrain correlated with the kernel as the temperature is; ``target - source`` is the rise ``Zbar_target -
    Zbar_source(p)`` of ``stochastics.apply.temperature``. Both are taken on the terrain less its lowest height and the height added
    back, so a flat terrain gives a rise of exactly zero. A placement that reads a cell without terrain is NaN.

    Parameters
    ----------
    elevation : numpy.ndarray
        The ``(rows, columns)`` terrain on the catalog grid, metres; NaN where it has none.
    kernels : numpy.ndarray
        The ``(kernels, rows, columns)`` region kernels, each summing to one.
    cells : MissingCells
        The correlator of the placements.
    spectra : numpy.ndarray
        The kernels' conjugated spectra.
    pad : tuple of int
        Their padded size.

    Raises
    ------
    ValueError
        If the terrain is NaN on a cell of a region's own kernel.
    """

    def __init__(self, elevation: np.ndarray, kernels: np.ndarray, cells: MissingCells, spectra: np.ndarray, pad: tuple[int, int]) -> None:
        values = np.asarray(elevation, dtype=float)
        inside = kernels > 0
        missing = int(np.count_nonzero(np.isnan(values)[None] & inside))
        if missing:
            raise ValueError(f"The elevation is NaN on {missing} cell(s) of the regions' own masks; a lapse-rate adjustment needs terrain "
                             "on every cell of the basin and its regions.")
        base = float(np.nanmin(values))
        lifted = values - base
        self.elevation = values
        self.target = np.array([float(np.sum(kernel[inside[k]] * lifted[inside[k]])) for k, kernel in enumerate(kernels)]) + base
        self.source = cells.correlate(lifted, spectra, pad) + base


def storm_surfaces(block: np.ndarray, start: datetime, *, latitude: float, coefficient: float, pet_on: bool, cells: MissingCells,
                   spectra: np.ndarray, pad: tuple[int, int], terrain: PlacedTerrain | None = None, lapse=None) -> dict[str, np.ndarray]:
    """Return one storm's statistics at every placement of every region: the mean temperature and the Hamon depth over 7 and 28 days.

    Parameters
    ----------
    block : numpy.ndarray
        The storm's ``(days, rows, columns)`` daily-mean temperature on the catalog grid, kelvin, NaN where it holds none.
    start : datetime.datetime
        The block's first day.
    latitude : float
        The latitude of the Hamon daylight, degrees.
    coefficient : float
        The Hamon coefficient.
    pet_on : bool
        Whether to compute the Hamon depths.
    cells : MissingCells
        The correlator of the placements.
    spectra : numpy.ndarray
        The region kernels' conjugated spectra.
    pad : tuple of int
        Their padded size.
    terrain : PlacedTerrain, optional
        The heights of a lapse-rate adjustment; given with ``lapse``.
    lapse : stochastics.geometry.elevation.LapseRate, optional
        The rate, by the calendar month of each block day. Without both, or with no lapse, the temperature is the gather as read.

    Returns
    -------
    dict of str to numpy.ndarray
        ``t7`` and ``t28`` (°F) and, with ``pet_on``, ``pet7`` and ``pet28`` (in), each ``(regions, placements)``, NaN where a
        placement reads a missing value.
    """
    adjusted = terrain is not None and lapse is not None and lapse.method != "none"
    days = block.shape[0]
    rates = lapse.rate_for_months(block_months(start, days)) if adjusted else None
    offsets = terrain.elevation[None] - terrain.target[:, None, None] if adjusted and pet_on else None
    fields = {}
    start_day = start.timetuple().tm_yday
    shape = block.shape[1:]
    pet = np.zeros(shape) if offsets is None else np.zeros(offsets.shape)
    mean = np.zeros(shape)
    for day in range(days):
        celsius = block[day].astype(float) - 273.15
        if pet_on:
            year_day = (start_day + day - 1) % 365 + 1
            if offsets is None:
                pet += hamon_mm(celsius, year_day, latitude, coefficient) / 25.4
            else:
                for k in range(len(offsets)):
                    pet[k] += hamon_mm(celsius + rates[day] * offsets[k], year_day, latitude, coefficient) / 25.4
        mean += celsius
        if day + 1 in WINDOWS_DAYS:
            fields[f"pet{day + 1}"], fields[f"t{day + 1}"] = pet.copy(), mean * 1.8 / (day + 1) + 32.0
    names = ("t7", "t28", "pet7", "pet28") if pet_on else ("t7", "t28")
    surfaces = {}
    for name in names:
        if name.startswith("pet") and offsets is not None:
            surfaces[name] = cells.correlate_each(fields[name], spectra, pad)
            continue
        surfaces[name] = cells.correlate(fields[name], spectra, pad)
        if adjusted and name.startswith("t"):
            window = int(name[1:])
            surfaces[name] = surfaces[name] - 1.8 * float(np.mean(rates[:window])) * (terrain.target[:, None] - terrain.source)
    return surfaces


def _file_sha256(path: Path) -> str:
    """Return a file's SHA-256, read in chunks."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 22), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _saved(path: Path, write) -> None:
    """Write a file through a temporary beside it, so a reader never sees half of one."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".partial")
    write(temporary)
    temporary.replace(path)


TERRAIN_FILL = "nearest-covered-cell"
"""The rule of a cell the DEM does not cover: its nearest covered cell's elevation (``fill_missing_terrain``)."""


def fill_missing_terrain(elevation):
    """Return a terrain grid with every cell's elevation: a cell without terrain takes its nearest covered cell's.

    ``elevation_from_raster`` leaves NaN in a cell the DEM does not wholly cover: open water (Puget Sound, a lake) and cells past
    the DEM's edge (the Canadian border of PRISM's US grid). A lapse-rate adjustment reads the terrain of every cell a placement
    reads, so each such cell takes the elevation of the nearest cell that has one, by the distance between cell centres on the
    ground (``scipy.ndimage.distance_transform_edt`` with the cell's width and height; a grid is projected): open water the shore's low terrain, a cell past the edge its neighbour's. Sea
    level is not used: past a DEM's edge it would put mountains at 0 m. The grid's ``source`` names the rule and the count.

    Parameters
    ----------
    elevation : stochastics.geometry.elevation.ElevationGrid
        The terrain, NaN where it has none.

    Returns
    -------
    tuple of (stochastics.geometry.elevation.ElevationGrid, int)
        The filled grid (the same grid when no cell is NaN) and the count of cells filled.

    Raises
    ------
    ValueError
        If no cell has terrain.
    """
    from scipy.ndimage import distance_transform_edt

    from stochastics.geometry.elevation import ElevationGrid

    values = np.asarray(elevation.values, dtype=np.float64)
    missing = np.isnan(values)
    count = int(missing.sum())
    if count == 0:
        return elevation, 0
    if missing.all():
        raise ValueError("The terrain grid has no cell with an elevation to fill the others from.")
    grid = elevation.grid
    _, (rows, columns) = distance_transform_edt(missing, sampling=(abs(grid.cell_height), abs(grid.cell_width)), return_indices=True)
    source = (f"{elevation.source}; {count} cells without terrain take their nearest covered cell's elevation "
              f"({TERRAIN_FILL}, stochastics.study.sst_steps.met.fill_missing_terrain)")
    return ElevationGrid(values[rows, columns], elevation.grid, units="m", source=source), count


def _terrain_key(study, grid) -> str:
    """Return the key of the study's terrain: the SHA-256 of its DEM's bytes, the grid and the units."""
    dem = Path(study.elevation_path)
    return hashlib.sha256(json.dumps({"dem_sha256": _file_sha256(dem), "grid": grid.to_dict(), "units": "m"}, sort_keys=True).encode()).hexdigest()


def cached_terrain(study, grid):
    """Return the study's DEM on the catalog grid as the DEM gives it, NaN where it covers no cell: built once, then read.

    The grid is ``elevation_from_raster`` of ``study.elevation_path`` in metres, saved as ``elevation/dem-<key>.npz`` under
    ``data_dir``, the key the SHA-256 of the DEM's bytes and the grid (``ElevationGrid.load`` checks its fingerprint). The lapse
    rate is estimated on it (``lapse_rate_of``), so a filled cell never enters the regression.

    Parameters
    ----------
    study : SstStudy
        The study; its ``elevation_path`` is the DEM.
    grid : stochastics.geometry.grid.Grid
        The catalog grid.

    Returns
    -------
    stochastics.geometry.elevation.ElevationGrid
        The terrain, metres, NaN where the DEM has none.
    """
    from stochastics.geometry import elevation as terrain

    path = Path(study.data_dir) / ELEVATION_FOLDER / f"dem-{_terrain_key(study, grid)[:24]}.npz"
    if path.exists():
        return terrain.ElevationGrid.load(path)
    built = terrain.elevation_from_raster(Path(study.elevation_path), grid, units="m")
    _saved(path, built.save)
    return built


def cached_elevation(study, grid):
    """Return the study's elevation grid: its DEM on the catalog grid with every cell filled, built once, then read.

    The DEM's grid (``cached_terrain``) with each cell it does not cover filled from its nearest covered cell
    (``fill_missing_terrain``), saved as ``elevation/elevation-<key>.npz`` under ``data_dir``, the key the terrain's and the
    rule's. It is the bundle's one elevation grid (contracts Section 50), so every call removes any other ``elevation-*.npz``
    there (an earlier DEM's, a grid saved before the fill, or one an interrupted run left); the lapse adjustment reads it at
    every cell a placement reads.

    Parameters
    ----------
    study : SstStudy
        The study; its ``elevation_path`` is the DEM.
    grid : stochastics.geometry.grid.Grid
        The catalog grid.

    Returns
    -------
    stochastics.geometry.elevation.ElevationGrid
        The terrain, metres, finite at every cell.
    """
    from stochastics.geometry import elevation as terrain

    folder = Path(study.data_dir) / ELEVATION_FOLDER
    key = hashlib.sha256(f"{_terrain_key(study, grid)}|{TERRAIN_FILL}".encode()).hexdigest()
    path = folder / f"elevation-{key[:24]}.npz"
    if path.exists():
        filled = terrain.ElevationGrid.load(path)
    else:
        filled, _ = fill_missing_terrain(cached_terrain(study, grid))
        _saved(path, filled.save)
    for other in folder.glob("elevation-*.npz"):
        if other != path:
            other.unlink()
    return filled


def lapse_rate_of(study: SstStudy, grid, elevation):
    """Return the recipe's lapse rate: its constant, or twelve monthly rates estimated from the catalog's temperature, kept once made.

    An estimate regresses the catalog's daily-mean temperature on the terrain within the transposition domain
    (``estimate_monthly_lapse_rates``, the domain mask of the study's masks file); a month without enough data takes
    ``STANDARD_LAPSE_RATE`` and is listed as filled. It is saved under ``data_dir`` as ``elevation/lapse-<key>.json``, the key the
    catalog's temperature fingerprint, the terrain's fingerprint and the domain mask, and read again by a later run.

    Parameters
    ----------
    study : SstStudy
        The study.
    grid : stochastics.geometry.grid.Grid
        The catalog grid.
    elevation : stochastics.geometry.elevation.ElevationGrid
        The terrain on it.

    Returns
    -------
    stochastics.geometry.elevation.LapseRate
        The rate.
    """
    from stochastics.geometry.elevation import LapseRate

    setting = study.recipe.temperature.lapse_rate
    if setting == "none":
        return LapseRate.none()
    if setting != "monthly-estimated":
        return LapseRate.constant(float(setting))
    from stochastics.catalog.blob import load_blob, read_blob_header
    from stochastics.catalog.temperature import CatalogTemperature
    from stochastics.geometry.elevation import estimate_monthly_lapse_rates
    from stochastics.geometry.mask import CellWeightMask

    source = catalog_of(study)
    header = read_blob_header(source)
    data = np.load(study.geometry)
    cells, weights, area = data["domain_cells"].astype(np.int64), data["domain_weights"].astype(float), float(data["domain_area"][0])
    mask_digest = hashlib.sha256(cells.astype("<i8").tobytes() + weights.astype("<f8").tobytes()).hexdigest()
    key = hashlib.sha256(json.dumps({"temperature": header.temperature.fingerprint, "elevation": elevation.fingerprint, "domain": mask_digest,
                                     "fill_K_per_m": STANDARD_LAPSE_RATE}, sort_keys=True).encode()).hexdigest()
    path = Path(study.data_dir) / ELEVATION_FOLDER / f"lapse-{key[:24]}.json"
    if path.exists():
        return LapseRate.from_dict(json.loads(path.read_text("utf-8")))
    catalog = load_blob(source, mapped=True, verified_fingerprint=header.content_fingerprint)[0]
    temperature = CatalogTemperature.from_blob(source, verified_fingerprint=header.temperature.fingerprint)
    rates = estimate_monthly_lapse_rates(temperature, elevation, catalog=catalog, domain_mask=CellWeightMask(grid, cells, weights, area),
                                         fill=LapseRate.constant(STANDARD_LAPSE_RATE))
    _saved(path, lambda target: target.write_text(json.dumps(rates.to_dict()), "utf-8"))
    return rates


def _lapse_words(lapse) -> str:
    """Return a lapse rate in words for a table's head."""
    if lapse.method == "constant":
        return f"{1000.0 * lapse.rates[0]:g} K/km, constant"
    return "monthly, January to December " + ", ".join(f"{1000.0 * rate:.2f}" for rate in lapse.rates) + " K/km"


def write_lapse_tables(directory: Path, lapse, setting, terrain, regions: list[str], elevation_source: str) -> None:
    """Write the lapse rates used, month by month beside the standard atmosphere, and each region's mean terrain heights.

    ``met_lapse_rate.csv`` holds ``month``, ``rate_K_per_km``, ``standard_K_per_km`` (6.5) and ``source``: ``constant``,
    ``estimated`` or ``filled`` (a month an estimate filled with the standard rate). ``met_lapse_elevation.csv`` holds, per region,
    ``target_m`` (its own mean height), the mean, least and greatest ``source_m`` over the placements (the mean height of the cells
    each reads), and ``without_terrain``, the share of placements that read a cell without terrain and are left out.

    Parameters
    ----------
    directory : pathlib.Path
        The study's tables folder.
    lapse : stochastics.geometry.elevation.LapseRate
        The rate used.
    setting : str or float
        The recipe's ``temperature.lapse_rate``.
    terrain : PlacedTerrain
        The heights, ``target`` per region and ``source`` per region and placement.
    regions : list of str
        The regions, in the order of the heights.
    elevation_source : str
        The terrain's source, for the head.
    """
    head = [f"generator: {SCRIPT}", f"lapse rate: temperature.lapse_rate {setting}, {_lapse_words(lapse)}; terrain {elevation_source}",
            f"standard: the U.S. Standard Atmosphere (1976), {1000.0 * STANDARD_LAPSE_RATE:g} K/km"]
    rates = Table(LAPSE_RATE_TABLE, ["month", "rate_K_per_km", "standard_K_per_km", "source"], head)
    for month, rate in enumerate(lapse.rate_for_months(np.arange(1, 13)), start=1):
        source = "constant" if lapse.method == "constant" else ("filled" if month in lapse.filled_months else "estimated")
        rates.add(month=month, rate_K_per_km=num(round(1000.0 * float(rate), 4)), standard_K_per_km=num(1000.0 * STANDARD_LAPSE_RATE), source=source)
    heights = Table(LAPSE_ELEVATION_TABLE, ["region", "target_m", "source_mean_m", "source_min_m", "source_max_m", "without_terrain"], head + [
        "target: the region's mean terrain height; source: the mean height of the cells a placement reads, over the placements; "
        "the temperature moves by -rate x (target - source)"])
    for k, region in enumerate(regions):
        source = np.asarray(terrain.source[k], dtype=float)
        kept = source[~np.isnan(source)]
        heights.add(region=region, target_m=num(round(float(terrain.target[k]), 2)),
                    source_mean_m=num(round(float(kept.mean()), 2)) if kept.size else "", source_min_m=num(round(float(kept.min()), 2)) if kept.size else "",
                    source_max_m=num(round(float(kept.max()), 2)) if kept.size else "", without_terrain=num(round(1.0 - kept.size / source.size, 6)))
    directory.mkdir(parents=True, exist_ok=True)
    rates.write(directory)
    heights.write(directory)


def record_temperature(study: SstStudy):
    """Return the record's hourly temperature: the study's ``met_record`` or ``record_series``, else what ``temperature_record`` wrote.

    Parameters
    ----------
    study : SstStudy
        The study.

    Returns
    -------
    ForcingRecord or TemperatureRecord or None
        A record with ``stamps()``, ``subbasins`` and ``temperature`` (°F); None when the study has none, and the tables then hold
        no record rows.
    """
    # getattr: a run that loaded SstStudy before met_record existed still imports this module when it reaches the step
    series = getattr(study, "met_record", None) or study.record_series
    if series is not None:
        return load_record(series)
    from stochastics.study.sst_steps import temperature_record

    return temperature_record.load(study)


def catalog_of(study: SstStudy):
    """Return the temperature-attached catalog of a study: its own, or the storm catalog."""
    return study.temperature or study.catalog


def basin_latitude(study: SstStudy, grid) -> float:
    """Return the study's latitude, or that of the basin's mean cell."""
    if study.latitude is not None:
        return float(study.latitude)
    from rasterio.warp import transform

    data = np.load(study.geometry)
    rows, columns = np.divmod(data["watershed_cells"].astype(np.int64), grid.columns)
    x = grid.origin_x + (columns.mean() + 0.5) * grid.cell_width
    y = grid.origin_y + (rows.mean() + 0.5) * grid.cell_height
    return float(transform(grid.crs, "EPSG:4326", [x], [y])[1][0])


def record_members(chosen: list[str], columns: dict[str, int], areas: dict[str, float]) -> list[str]:
    """Return the members of a region the record's side averages: every one, less a member the record lacks that is the whole of the others.

    A sub-basins folder that also holds the watershed polygon lists the basin itself as one more member; the record has no column for it, and
    the other members already tile it.

    Parameters
    ----------
    chosen : list of str
        The region's members.
    columns : dict of str to int
        The record's column of each sub-basin it holds.
    areas : dict of str to float
        Each member's area, mi².

    Returns
    -------
    list of str
        The members to average, in the order given.

    Raises
    ------
    ValueError
        If the record lacks a member that is not the whole of the others.
    """
    present = [m for m in chosen if m in columns]
    total = sum(areas[m] for m in present)
    stray = [m for m in chosen if m not in columns and not (total > 0 and abs(areas[m] - total) <= 1e-3 * total)]
    if stray:
        raise ValueError(f"The met record holds no column for the sub-basins {stray}.")
    return present


def write_variant(study: SstStudy, variant: str, progress=NO_PROGRESS, *, elevation=None, lapse_rate=None):
    """Write the monthly statistics and the storm rain volumes of one variant.

    The temperature blocks are read one at a time through ``stochastics.catalog.blob.temperature_blocks``: mapped from a 2.0 blob,
    decoded from a compressed 3.0 co-catalog. Writes ``met_monthly_<variant>.csv``, ``met_quantiles_<variant>.csv``,
    ``met_density_<variant>.csv`` and ``rain_volume_<variant>.csv`` to the study's tables.

    Parameters
    ----------
    study : SstStudy
        The study; its work folder holds the variant's measure, ``<variant>.npz``.
    variant : str
        The measure, such as ``source-qc`` or ``<grid>-qc``.
    progress : Progress, optional
        Counts the catalog's storms.
    elevation : stochastics.geometry.elevation.ElevationGrid or numpy.ndarray, optional
        The terrain on the catalog grid, metres; given with ``lapse_rate``.
    lapse_rate : stochastics.geometry.elevation.LapseRate, optional
        The rate of the SST temperature's height adjustment; given with ``elevation``. Without both, or with no lapse, the
        tables are the plain gather's.

    Returns
    -------
    tuple
        The adjustment's heights (``PlacedTerrain``) and the region names, or ``(None, regions)`` without an adjustment.

    Raises
    ------
    ValueError
        If only one of ``elevation`` and ``lapse_rate`` is given.
    """
    if (elevation is None) != (lapse_rate is None):
        raise ValueError("Give both elevation and lapse_rate, or neither.")
    adjusted = lapse_rate is not None and lapse_rate.method != "none"
    from stochastics.catalog.blob import read_blob_header, temperature_blocks

    OUT = study.tables
    _, grid = load_grid(study)
    header = read_blob_header(catalog_of(study))
    shape = (grid.rows, grid.columns)
    names, subs, row_shift, column_shift = geometry(study, grid)
    _, members = scale_table(study)
    measure = np.load(study.work / f"{variant}.npz")
    normal = load_normal(study, variant.split("-qc")[0], shape)
    exposure = np.array([1.0 / s.exposure_years for s in header.storms])
    laws = {"exposure": exposure / exposure.sum(), "seasonal": exposure * measure["weights"] / np.sum(exposure * measure["weights"])}
    rates = dict(zip([str(k) for k in measure["laws"]], measure["rates"].tolist(), strict=True))
    labels = [str(s) for s in measure["labels"]]
    coefficient = float(study.hamon_coefficient)
    pet_on = study.recipe.temperature.pet == "hamon"
    latitude = basin_latitude(study, grid)
    REGIONS = {BASIN_SCALE: None} | dict(study.setup.regions)

    index = {n: i for i, n in enumerate(names)}
    regions = {}
    for region, element in REGIONS.items():
        kernel = np.zeros(shape)
        for cells, w in [subs[-1]] if element is None else [subs[index[n]] for n in members[element]]:
            kernel.flat[cells] += w
        regions[region] = kernel / kernel.sum()
    pad, spectra = correlation_spectrum(np.stack(list(regions.values())), shape)
    missing_cells = MissingCells(np.stack(list(regions.values())), shape, row_shift, column_shift)
    terrain = None
    if adjusted:
        terrain = PlacedTerrain(np.asarray(getattr(elevation, "values", elevation), dtype=float), np.stack(list(regions.values())), missing_cells,
                                spectra, pad)
    depth_spectra = spectra[:1] if normal is None else correlation_spectrum(regions[BASIN_SCALE][None] * normal, shape)[1]
    totals = np.load(study.totals_qc, mmap_mode="r")
    storms = header.storms
    layout = header.temperature
    count = len(storms)
    fields_of = ("t7", "t28", "pet7", "pet28") if pet_on else ("t7", "t28")
    mean_of = np.zeros((count, len(regions), len(fields_of), 2))  # storm, region, field, (all, deep)
    second_of = np.zeros_like(mean_of)
    deep_share = np.zeros(count)
    present_of = np.ones((count, len(regions), 2))  # storm, region, (all, deep): the share of the placements kept
    unread_of = np.zeros((count, len(regions)))  # storm, region: the share of the placements that reach a cell never read
    gapless = np.ones(count, dtype=bool)
    season_names = list(SEASONS)
    season_of = {m: k for k, months_of in enumerate(SEASONS.values()) for m in months_of}
    law_names = list(laws)
    fields_list = [name for name in FIELDS if name in fields_of]
    histogram = np.zeros((len(law_names), 2, len(regions), len(fields_list), len(season_names), HISTOGRAM_BINS))
    edges_of = {f: bin_edges(f) for f in fields_list}
    for j, (storm, block) in enumerate(zip(storms, temperature_blocks(catalog_of(study)), strict=True)):
        where = layout.storms[j]
        surfaces = storm_surfaces(block[:where.days], where.start, latitude=latitude, coefficient=coefficient, pet_on=pet_on, cells=missing_cells,
                                  spectra=spectra, pad=pad, terrain=terrain, lapse=lapse_rate)
        total = np.asarray(totals[j]) if normal is None else np.asarray(totals[j]) / normal
        depth = correlate(total, depth_spectra, pad, row_shift, column_shift)[0]
        deep = depth > DEEP_IN
        deep_share[j] = deep.mean()
        # A pair whose 28 days read a missing hour is left out of every statistic; its PET would count the hour as dry.
        gap = np.isnan(surfaces["t28"])
        keep = ~gap if gap.any() else None
        if keep is not None:
            gapless[j] = False
            present_of[j, :, 0], present_of[j, :, 1] = keep.mean(axis=1), (keep & deep).mean(axis=1)
            unread = unread_cells(np.asarray(block, dtype=float))
            if unread.any():
                unread_of[j] = missing_cells.reaches(unread).mean(axis=1)
        for k, name in enumerate(fields_of):
            surface = surfaces[name]
            mean_of[j, :, k, 0], second_of[j, :, k, 0] = pair_moments(surface, keep)
            season = season_of[storm.storm_date.month]
            position = fields_list.index(name)
            for r in range(len(regions)):
                row, row_deep = (surface[r], surface[r, deep]) if keep is None else (surface[r, keep[r]], surface[r, deep & keep[r]])
                every = np.histogram(row, edges_of[name])[0].astype(float)
                only = np.histogram(row_deep, edges_of[name])[0].astype(float)
                for a, law in enumerate(law_names):
                    histogram[a, 0, r, position, season] += laws[law][j] * every / surface.shape[1]
                    histogram[a, 1, r, position, season] += laws[law][j] * only / surface.shape[1]
            if deep.any():
                mean_of[j, :, k, 1], second_of[j, :, k, 1] = pair_moments(surface[:, deep], None if keep is None else keep[:, deep])
        progress.count(j + 1, count)
    present_of[gapless, :, 1] = deep_share[gapless, None]
    months = np.array([s.storm_date.month for s in storms])
    hamon = f"hamon: HEC-HMS daily form, coefficient {coefficient:g}, latitude {latitude:.2f}" if pet_on else "pet: none, the recipe's temperature.pet"
    head = [f"generator: {SCRIPT}", (f"{hamon}; sst statistics exact over "
            f"the pair measure of {variant}; deep: pairs deeper than {DEEP_IN:g} in at BA; month: the storm's")]
    if adjusted:
        source = getattr(elevation, "source", "the given terrain")
        head.append(f"lapse rate: {_lapse_words(lapse_rate)}; the sst temperature is T - rate(month) x (Zbar region - Zbar cells read), terrain "
                    f"{source}; PET of each cell read moved to the region's mean height; pairs that read a cell without terrain are left out as gaps")
    if not gapless.all():
        left_out = 1.0 - laws["exposure"] @ present_of[:, :, 0]
        unread_share = laws["exposure"] @ unread_of
        head.append("temperature gaps: pairs whose 28 days read a missing hour or a cell the extraction did not read are left out and the rest renormalized; "
                    + ", ".join(f"{100.0 * share:.3f} % of the pair measure at {region}, {100.0 * past:.3f} % past the extracted cells"
                                for region, share, past in zip(regions, left_out, unread_share, strict=True))
                    + f" (exposure law; {int((~gapless).sum())} of {count} storms)")
    table = Table(f"met_monthly_{variant}.csv", ["source", "region", "month", "t7_f", "t28_f", "t28_sd_f", "pet7_in", "pet28_in", "weight"], head)
    quantile_table = Table(f"met_quantiles_{variant}.csv", ["source", "region", "season", "field", "percent", "value"], head + [
        "percentiles of the statistic over the source's windows; sst: of the exact pair histogram, linear inside a bin"])
    density_table = Table(f"met_density_{variant}.csv", ["source", "region", "season", "field", "value", "density"], head + [
        f"density: the histogram merged {DENSITY_MERGE} bins to one, per unit of the statistic, bin midpoints"])

    def emit(source: str, region: str, season: str, field: str, counts: np.ndarray) -> None:
        total = counts.sum()
        if total <= 0:
            return
        edges = edges_of[field]
        for percent, value in zip(QUANTILES, histogram_quantiles(counts, edges), strict=True):
            quantile_table.add(source=source, region=region, season=season, field=field, percent=percent, value=num(round(float(value), 3)))
        width = (edges[1] - edges[0]) * DENSITY_MERGE
        merged = counts[:HISTOGRAM_BINS - HISTOGRAM_BINS % DENSITY_MERGE].reshape(-1, DENSITY_MERGE).sum(axis=1) / total / width
        middles = edges[0] + (np.arange(merged.size) + 0.5) * width
        keep = np.flatnonzero(merged > 0)
        for i in range(max(0, keep[0] - 1), min(merged.size, keep[-1] + 2)):
            density_table.add(source=source, region=region, season=season, field=field, value=num(round(float(middles[i]), 3)),
                              density=num(round(float(merged[i]), 5)))

    def emit_seasons(source: str, region: str, field: str, by_season: np.ndarray) -> None:
        for s, season in enumerate(season_names):
            emit(source, region, season, field, by_season[s])
        emit(source, region, "All", field, by_season.sum(axis=0))

    for a, law in enumerate(law_names):
        for c, kind in enumerate(("all", "deep")):
            for r, region in enumerate(regions):
                for f, field in enumerate(fields_list):
                    emit_seasons(f"sst_{kind}_{law}", region, field, histogram[a, c, r, f])

    def add(source: str, region: str, month: int, stats: dict[str, float], weight: float) -> None:
        pet = {name: num(round(stats[name], 4)) if name in stats else "" for name in ("pet7", "pet28")}
        table.add(source=source, region=region, month=month, t7_f=num(round(stats["t7"], 3)), t28_f=num(round(stats["t28"], 3)),
                  t28_sd_f=num(round(stats["sd"], 3)), pet7_in=pet["pet7"], pet28_in=pet["pet28"],
                  weight=num(round(weight, 6)))

    for law, q in laws.items():
        for kind, column, mass in (("all", 0, q), ("deep", 1, q * deep_share)):
            for r, region in enumerate(regions):
                kept = mass if gapless.all() else q * present_of[:, r, column]
                for month in range(1, 13):
                    chosen = months == month
                    if mass[chosen].sum() <= 0:
                        continue
                    w = kept[chosen]
                    if w.sum() <= 0:  # every pair of the month reads a gap
                        add(f"sst_{kind}_{law}", region, month, dict.fromkeys((*fields_of, "sd"), np.nan), float(mass[chosen].sum()))
                        continue
                    w = w / w.sum()
                    stats = {name: float(w @ mean_of[chosen, r, k, column]) for k, name in enumerate(fields_of)}
                    stats["sd"] = float(np.sqrt(max(0.0, w @ second_of[chosen, r, 1, column] - stats["t28"] ** 2)))
                    add(f"sst_{kind}_{law}", region, month, stats, float(mass[chosen].sum()))

    record = record_temperature(study)
    if record is not None:
        stamps = record.stamps()
        days = stamps.astype("datetime64[D]")
        unique, inverse = np.unique(days, return_inverse=True)
        areas = subbasin_areas(study)
        columns = {name: i for i, name in enumerate(record.subbasins)}

        def daily(chosen: list[str] | None) -> tuple[np.ndarray, np.ndarray]:
            if chosen is None and BASIN_SCALE in columns:  # the basin on its own watershed, never the sub-basins' mean
                hourly = record.temperature[:, columns[BASIN_SCALE]]
            else:
                chosen = record_members(names if chosen is None else chosen, columns, areas)
                w = np.array([areas[m] for m in chosen])
                hourly = record.temperature[:, [columns[m] for m in chosen]] @ (w / w.sum())
            mean_f = np.bincount(inverse, hourly) / np.bincount(inverse)
            year_day = (unique - unique.astype("datetime64[Y]")).astype(int) + 1
            return mean_f, np.array([float(hamon_mm(np.array((t - 32.0) / 1.8), int(d), latitude, coefficient))
                                     for t, d in zip(mean_f, year_day, strict=True)]) / 25.4

        deep_storms = [r for r in read_commented_csv(OUT / "por_storms.csv") if r["scale"] == BASIN_SCALE and float(r["depth_in"]) > DEEP_IN]
        day_of = {str(d): i for i, d in enumerate(unique.astype("datetime64[D]"))}
        for region, element in REGIONS.items():
            mean_f, pet_in = daily(None if element is None else members[element])
            month_of = unique.astype("datetime64[M]").astype(int) % 12 + 1
            roll = {w: np.convolve(pet_in, np.ones(w))[w - 1:] for w in WINDOWS_DAYS}
            roll_t = {w: np.convolve(mean_f, np.ones(w))[w - 1:] / w for w in WINDOWS_DAYS}
            size = roll[28].size
            for month in range(1, 13):
                chosen = np.flatnonzero(month_of[:size] == month)
                stats = {"t7": float(roll_t[7][chosen].mean()), "t28": float(roll_t[28][chosen].mean()), "sd": float(roll_t[28][chosen].std()),
                         "pet7": float(roll[7][chosen].mean()), "pet28": float(roll[28][chosen].mean())}
                add("por_climate", region, month, {key: value for key, value in stats.items() if pet_on or not key.startswith("pet")}, float(chosen.size))
            statistics = {key: value for key, value in {"t7": roll_t[7], "t28": roll_t[28], "pet7": roll[7], "pet28": roll[28]}.items() if key in fields_of}

            def distributions(source: str, at: np.ndarray, months: np.ndarray, weights: np.ndarray) -> None:
                for field, values in statistics.items():  # noqa: B023
                    by_season = np.zeros((len(season_names), HISTOGRAM_BINS))
                    for s, picked in enumerate(SEASONS.values()):
                        inside = np.isin(months, picked)
                        by_season[s] = np.histogram(values[at[inside]], edges_of[field], weights=weights[inside])[0]
                    emit_seasons(source, region, field, by_season)  # noqa: B023

            every = np.arange(size)
            distributions("por_climate", every, month_of[:size], np.ones(size))

            def windows(starts: list[tuple[int, int, float]]) -> None:
                for month in range(1, 13):
                    pairs = [(i, w) for i, m, w in starts if m == month]
                    if not pairs:
                        continue
                    at = np.array([i for i, _ in pairs])
                    w = np.array([v for _, v in pairs])
                    w = w / w.sum()
                    stats = {"t7": float(w @ roll_t[7][at]), "t28": float(w @ roll_t[28][at])}  # noqa: B023
                    if pet_on:
                        stats |= {"pet7": float(w @ roll[7][at]), "pet28": float(w @ roll[28][at])}  # noqa: B023
                    stats["sd"] = float(np.sqrt(max(0.0, w @ roll_t[28][at] ** 2 - stats["t28"] ** 2)))  # noqa: B023
                    add(windows.name, region, month, stats, float(len(pairs)))  # noqa: B023

            windows.name = "por_storms"
            items = [(day_of[r["first_step_end_utc"][:10]], int(r["month"]), 1.0) for r in deep_storms if r["first_step_end_utc"][:10] in day_of]
            windows([i for i in items if i[0] < size])
            distributions("por_storms", np.array([i[0] for i in items if i[0] < size]), np.array([i[1] for i in items if i[0] < size]),
                          np.array([i[2] for i in items if i[0] < size]))
            windows.name = "same_dates"
            items = [(day_of[str(s.storm_date.date())], s.storm_date.month, float(laws["exposure"][j])) for j, s in enumerate(storms)
                     if str(s.storm_date.date()) in day_of]
            windows([i for i in items if i[0] < size])
            distributions("same_dates", np.array([i[0] for i in items if i[0] < size]), np.array([i[1] for i in items if i[0] < size]),
                          np.array([i[2] for i in items if i[0] < size]))
    table.write(OUT)
    quantile_table.write(OUT)
    density_table.write(OUT)

    basin = labels.index(BASIN_SCALE)
    counts = measure["counts"]
    volume = Table(f"rain_volume_{variant}.csv", ["source", "depth_above_in", "storms_per_year", "inches_per_year"], [
        f"generator: {SCRIPT}", ("rain in basin storms above each depth, per year: sst lambda x the exact partial mean of the pair depths "
        f"(bin midpoints); por the record's declustered basin storms, {study.years[0]}-{study.years[1]} water years")])
    record_years = float(study.years[1] - study.years[0] + 1)
    observed = np.array([float(r["depth_in"]) for r in read_commented_csv(OUT / "por_storms.csv") if r["scale"] == BASIN_SCALE])
    for depth in VOLUME_DEPTHS_IN:
        kept = observed[observed > depth]
        volume.add(source="por", depth_above_in=num(depth), storms_per_year=num(round(kept.size / record_years, 3)),
                   inches_per_year=num(round(float(kept.sum()) / record_years, 3)))
    for a, law in enumerate(str(k) for k in measure["laws"]):
        mass = counts[a].sum(axis=0)[basin]
        survival = survival_at_edges(mass)
        for depth in VOLUME_DEPTHS_IN:
            edge = round(depth / BIN_IN)
            volume.add(source=f"sst_{law}", depth_above_in=num(depth), storms_per_year=num(round(rates[law] * float(survival[edge]), 3)),
                       inches_per_year=num(round(rates[law] * partial_volume(mass, depth), 3)))
    volume.write(OUT)
    return terrain, list(regions)


def met_variants(study: SstStudy) -> list[str]:
    """Return the measures with a meteorology table: the resolved grid, the catalog as found and the fallback, with the sensitivity rate.

    Parameters
    ----------
    study : SstStudy
        The study.

    Returns
    -------
    list of str
        The corrected measures among them whose ``.npz`` is in the work folder, in that order.
    """
    from stochastics.study.sst import FALLBACK_GRID
    from stochastics.study.sst_steps.measure import SENSITIVITY_RATE

    grid = stored_grid(resolved_grid(study))
    names = dict.fromkeys(["source-qc", f"{grid}-qc", f"{FALLBACK_GRID}-qc", f"{grid}-qc-l{SENSITIVITY_RATE:g}"])
    return [name for name in names if (study.work / f"{name}.npz").exists()]


def run(study: SstStudy, progress=NO_PROGRESS) -> None:
    """Run the ``meteorology`` step: the tables of each measure that has some.

    With a lapse rate the terrain (``cached_elevation``) and the rate (``lapse_rate_of``) are made or read once, every measure's tables
    are adjusted, and ``met_lapse_rate.csv`` and ``met_lapse_elevation.csv`` are written; without one they are removed.

    Parameters
    ----------
    study : SstStudy
        The study.
    progress : Progress, optional
        Counts the catalog's storms once per measure.
    """
    from stochastics.study.sst_steps.common import Offset

    variants = met_variants(study)
    header, grid = load_grid(study)
    total = len(variants) * len(header.storms)
    setting = study.recipe.temperature.lapse_rate
    elevation = lapse = None
    if setting != "none" and variants:
        elevation = cached_elevation(study, grid)
        lapse = lapse_rate_of(study, grid, cached_terrain(study, grid))  # estimated on the DEM's own cells, none filled
    else:
        omit(study.tables, LAPSE_RATE_TABLE, LAPSE_ELEVATION_TABLE)
    written = None
    for k, variant in enumerate(variants):
        written = write_variant(study, variant, Offset(progress, k * total // len(variants), total), elevation=elevation, lapse_rate=lapse)
    if lapse is not None and written is not None:
        terrain, regions = written
        write_lapse_tables(study.tables, lapse, setting, terrain, regions, f"{elevation.source} (fingerprint {elevation.fingerprint[:12]})")
