"""The AORC annual maximum over the critical duration (72 hours by default) of every 4-km catalog cell, read from the chunk cache and the public NOAA store.

Every APCP chunk the catalog grid touches is read once, decoded, reduced and discarded (``archive_pass``): from the
study's chunk cache where it holds the chunk (a POT study's domain tiles are there), otherwise fetched from the public
store, which a study without a cache streams whole. About 1.1 GB per store year at Trinity, 0.3 GB at Duwamish.

- **Sampling.** Each 4-km catalog cell reads the 1-km AORC cell nearest its centre, the catalog's own sampling
  (provenance ``resample: stormhub-nearest``), so a cell's depth has the support of a catalog storm's cell.
- **Reduction.** Trailing 72-hour sums of integer counts (0.1 mm); a window with a missing hour is invalid. The value
  of a store step belongs to the hour ending one hour after its stamp (``forcing.py``), so a window belongs to the
  calendar year of its last step, the convention of ``por_ams.csv``.
- **Output.** One ``ams_<year>.npz`` per calendar year in the study's stack folder: ``ams_in`` (rows x columns,
  float32, NaN where no window is valid), ``end_hour`` (hours from 1 January to the maximum window's last step, int16)
  and ``missing_hours`` (int16). Finished years are skipped, so a stopped run resumes. ``stream.json`` records the
  sampling, the store metadata digests and the bytes read.
- **Reading.** Every tile of every time chunk is queued ahead through one pool of threads, each reading the cache or fetching
  over its own kept-alive connection and decompressing into its own buffer, and the trailing maximum runs on the counts already
  in while the next ones arrive. A POT study's record is gathered from the same buffers (``archive_pass``). The arithmetic is the
  one described above, in exact integers, so the files do not depend on the threads, the queue or where a chunk came from.
- **Hourly cells.** A study with no record of its own also keeps, in one ``hours_<year>.npz`` per store year, the hourly
  counts of the basin's cells and their neighbours: ``counts`` (steps x cells, int16, -1 missing), ``cells`` (flat catalog
  indices) and ``first_end`` (the first step's end). The neighbours hold the sub-basin polygons that reach past the basin
  mask, so sub-basins need no second stream. The year before the record is kept from ``HOURS`` before its October, the
  start of the first water year. ``record.py`` reads these files.

The stack is the input of ``grids.py`` (the AORC normal grids) and the domain homogeneity maps. It needs no model run; the store's first year is read only for the windows that end in the next one.
"""

from __future__ import annotations

import hashlib
import json
import time

import numpy as np

from stochastics.study.sst_steps.common import NO_PROGRESS
from stochastics.study.sst_study import SstStudy

__all__ = [
    "COUNT_TO_IN", "HOURS", "StackBuilder", "TrailingMaximum", "complete_hours", "coordinate", "has_missing_years", "hour_cells", "hours_path", "nearest_index",
    "run", "write_hours",
]

SCRIPT = "stochastics.study.sst_steps.stack"

HOURS = 72
"""The default window; a study's is its critical duration (``SstStudy.duration_hours``), whose stack is ``SstStudy.stack``."""

COUNT_TO_IN = 0.1 / 25.4
"""Inches per AORC count (the exact-decimal convention, the 0.1-mm count the record's depths are in)."""



class TrailingMaximum:
    """The per-cell maximum of trailing window sums over a stream of hourly count blocks.

    Blocks arrive in time order. The sums are exact integers. Counts of the last ``hours - 1`` steps are carried over
    a block boundary; a window holding a missing step (``counts < 0``) is invalid. Windows are binned by the year of
    their last step's end.

    Parameters
    ----------
    cells : int
        The number of cells.
    hours : int
        The window length in steps.
    """

    def __init__(self, cells: int, hours: int = HOURS) -> None:
        self.hours = int(hours)
        self.ring = np.zeros((self.hours, cells), dtype=np.int32)
        self.ring_missing = np.zeros((self.hours, cells), dtype=np.int8)
        self.total = np.zeros(cells, dtype=np.int64)
        self.lost = np.zeros(cells, dtype=np.int32)
        self.head = self.seen = 0
        self.years: dict[int, dict[str, np.ndarray]] = {}

    def _year(self, year: int) -> dict[str, np.ndarray]:
        """Return a year's running arrays."""
        cells = self.total.size
        if year not in self.years:
            self.years[year] = {"best": np.full(cells, -1, dtype=np.int64), "end_hour": np.zeros(cells, dtype=np.int16),
                                "missing_hours": np.zeros(cells, dtype=np.int16)}
        return self.years[year]

    def update(self, block: np.ndarray, end_stamps: np.ndarray) -> None:
        """Take one block of hourly counts ``(steps, cells)`` with each step's end stamp (``datetime64[s]``), in time order.

        Parameters
        ----------
        block : numpy.ndarray
            The counts, steps by cells, 0.1 mm; a negative count is a missing step.
        end_stamps : numpy.ndarray
            Each step's end, ``datetime64[s]``; a window belongs to the year of its last step's end.
        """
        from stochastics.study.sst_steps.kernels import trailing_maximum

        block = np.asarray(block, dtype=np.int16)
        year_of = end_stamps.astype("datetime64[Y]").astype(int) + 1970
        breaks = np.flatnonzero(np.diff(year_of)) + 1
        for low, high in zip(np.r_[0, breaks].tolist(), np.r_[breaks, year_of.size].tolist()):
            year = int(year_of[low])
            state = self._year(year)
            start = np.datetime64(f"{year}-01-01T00:00:00")
            hour = ((end_stamps[low:high] - start) / np.timedelta64(3600, "s")).astype(np.int16)
            trailing_maximum(np.ascontiguousarray(block[low:high]), hour, self.ring, self.ring_missing, self.total, self.lost, self.head,
                             self.seen, self.hours, state["best"], state["end_hour"], state["missing_hours"])
            self.head = (self.head + high - low) % self.hours
            self.seen += high - low

    def result(self, year: int) -> dict[str, np.ndarray]:
        """Return a finished year's maxima in inches (NaN where no window was valid), with its other arrays.

        The year's running arrays are dropped, so a year is returned once.

        Parameters
        ----------
        year : int
            The calendar year.

        Returns
        -------
        dict of str to numpy.ndarray
            ``ams_in`` (float32, in), ``end_hour`` (hours from 1 January to the maximum window's last step) and ``missing_hours``.

        Raises
        ------
        KeyError
            If no window of the year was taken.
        """
        state = self.years.pop(year)
        depth = np.where(state["best"] >= 0, state["best"] * COUNT_TO_IN, np.nan).astype(np.float32)
        return {"ams_in": depth, "end_hour": state["end_hour"], "missing_hours": state["missing_hours"]}


def catalog_cell_centres(study: SstStudy):
    """Return the catalog grid's shape and the longitude and latitude of every cell centre (row 0 the bottom row).

    Parameters
    ----------
    study : SstStudy
        The study, whose catalog header holds the grid.

    Returns
    -------
    tuple
        The (rows, columns) shape, and the flat row-major longitudes and latitudes, degrees.
    """
    from rasterio.warp import transform

    from stochastics.study.sst_steps.measure import load_grid

    _, grid = load_grid(study)  # the catalog's grid, or before it is built the one its sampling map lays
    x = grid.origin_x + (np.arange(grid.columns) + 0.5) * grid.cell_width
    y = grid.origin_y + (np.arange(grid.rows) + 0.5) * grid.cell_height
    xx, yy = np.meshgrid(x, y)
    lon, lat = transform(grid.crs, "EPSG:4326", xx.ravel().tolist(), yy.ravel().tolist())
    return (grid.rows, grid.columns), np.array(lon), np.array(lat)


def nearest_index(values: np.ndarray, axis: np.ndarray) -> np.ndarray:
    """Return each value's nearest index on a regular ascending or descending axis (-1 outside it).

    Parameters
    ----------
    values : numpy.ndarray
        The positions, in the axis's units.
    axis : numpy.ndarray
        The regularly spaced axis.

    Returns
    -------
    numpy.ndarray
        The int64 indices.
    """
    step = (axis[-1] - axis[0]) / (axis.size - 1)
    index = np.rint((values - axis[0]) / step).astype(np.int64)
    index[(index < 0) | (index >= axis.size)] = -1
    return index


def coordinate(source, year: int, metadata, name: str) -> np.ndarray:
    """Read a whole coordinate array of a store.

    Parameters
    ----------
    source : object
        The store reader; ``source.get(year, key)`` returns an object whose ``data`` holds the chunk's bytes.
    year : int
        The store year.
    metadata : object
        The store's metadata; ``metadata.arrays[name]`` is the array's spec with its ``shape`` and ``chunks``.
    name : str
        The coordinate array, such as ``latitude``.

    Returns
    -------
    numpy.ndarray
        The decoded values, every chunk joined and trimmed to the array's length.
    """
    from stochastics.gridded.decode import decode_chunk

    spec = metadata.arrays[name]
    total = spec.shape[0]
    parts = [decode_chunk(source.get(year, f"{name}/{k}").data, spec) for k in range(-(-total // spec.chunks[0]))]
    return np.concatenate(parts)[:total]


def hour_cells(study: SstStudy, shape: tuple[int, int]) -> np.ndarray | None:
    """Return the flat catalog cells whose hours a study keeps: the basin and its neighbours; None for a study with its own record.

    Parameters
    ----------
    study : SstStudy
        The study, whose geometry file holds the watershed cells.
    shape : tuple of int
        The catalog grid's rows and columns.

    Returns
    -------
    numpy.ndarray or None
        The flat indices of the watershed cells dilated by one cell in every direction, or None when the study supplies a record series.
    """
    from scipy import ndimage

    if study.record_series is not None:
        return None
    with np.load(study.geometry) as data:
        cells = data["watershed_cells"]
    basin = np.zeros(shape, dtype=bool)
    basin.flat[cells] = True
    return np.flatnonzero(ndimage.binary_dilation(basin, structure=np.ones((3, 3), dtype=bool)))


def hours_path(study: SstStudy, year: int):
    """Return a store year's file of hourly cell counts.

    Parameters
    ----------
    study : SstStudy
        The study.
    year : int
        The store year.

    Returns
    -------
    pathlib.Path
        ``hours_<year>.npz`` in the study's stack folder.
    """
    return study.stack / f"hours_{year}.npz"


def complete_hours(study: SstStudy, year: int) -> bool:
    """Return whether a store year's hourly cells are written whole, from the year's first hour.

    The lead year before a run's first year keeps only its last hours (``HOURS`` before its October); a run whose first year is later
    writes such a part under a year a fuller run needs whole, so a file that begins after the year's first hour counts as missing.

    Parameters
    ----------
    study : SstStudy
        The study.
    year : int
        The store year.

    Returns
    -------
    bool
        True when the year's file exists and its first step ends at or before 01:00 on 1 January.
    """
    path = hours_path(study, year)
    if not path.exists():
        return False
    with np.load(path) as data:
        return bool(data["first_end"][()] <= np.datetime64(f"{year}-01-01T01:00", "s"))


def write_hours(path, counts: np.ndarray, first_end: np.datetime64, cells: np.ndarray) -> None:
    """Write one store year's hourly cell counts.

    The file is written beside its path and moved into place, so a stopped run leaves no partial file.

    Parameters
    ----------
    path : pathlib.Path
        The year's file (``hours_path``).
    counts : numpy.ndarray
        Steps by cells, int16, -1 missing.
    first_end : numpy.datetime64
        The first step's end.
    cells : numpy.ndarray
        The flat catalog indices of the columns.
    """
    temporary = path.with_name(path.stem + ".tmp.npz")
    np.savez_compressed(temporary, counts=counts, first_end=np.datetime64(first_end, "s"), cells=cells)
    temporary.replace(path)


def catalog_shape(study: SstStudy) -> tuple[int, int]:
    """Return the catalog grid's rows and columns.

    Parameters
    ----------
    study : SstStudy
        The study, whose catalog header holds the grid.

    Returns
    -------
    tuple of int
        The rows and columns.
    """
    from stochastics.study.sst_steps.measure import load_grid

    _, grid = load_grid(study)
    return grid.rows, grid.columns


def has_missing_years(study: SstStudy, first: int, last: int) -> bool:
    """Return whether the stack lacks a year's maxima or hourly cells, from its files and the catalog grid alone.

    Parameters
    ----------
    study : SstStudy
        The study.
    first, last : int
        The first and last calendar years.

    Returns
    -------
    bool
        True when an ``ams_<year>.npz`` is missing, or the study keeps hourly cells and the lead year's file or a year's whole file is missing.
    """
    cells = hour_cells(study, catalog_shape(study))
    if cells is not None and not hours_path(study, first - 1).exists():
        return True
    return any(not (study.stack / f"ams_{y}.npz").exists() or (cells is not None and not complete_hours(study, y)) for y in range(first, last + 1))


class StackBuilder:
    """The stack's reduction and files, fed the time chunks it reads in order; the reading is ``archive_pass.walk``'s.

    Parameters
    ----------
    study : SstStudy
        The study.
    first, last : int
        The first and last calendar years.
    lat_axis, lon_axis : numpy.ndarray
        The store's 1-km latitudes and longitudes.
    chunks : tuple of int
        The precipitation array's chunk shape, steps by rows by columns.
    progress : Progress, optional
        Counts the years.

    Raises
    ------
    ValueError
        If a basin cell lies outside the store.
    """

    def __init__(self, study: SstStudy, first: int, last: int, lat_axis: np.ndarray, lon_axis: np.ndarray, chunks: tuple[int, int, int],
                 progress=NO_PROGRESS) -> None:
        self.study, self.first, self.last, self.progress = study, first, last, progress
        self.out = study.stack
        self.hours = study.duration_hours
        self.out.mkdir(parents=True, exist_ok=True)
        self.shape, lon, lat = catalog_cell_centres(study)
        self.size = lon.size
        rows, columns = nearest_index(lat, lat_axis), nearest_index(lon, lon_axis)
        self.inside = np.flatnonzero((rows >= 0) & (columns >= 0))
        _, tile_rows, tile_columns = chunks
        self.tiles: dict[tuple[int, int], tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
        tile_key = rows[self.inside] // tile_rows * 1_000_000 + columns[self.inside] // tile_columns
        for key in np.unique(tile_key).tolist():
            members = np.flatnonzero(tile_key == key)
            self.tiles[(key // 1_000_000, key % 1_000_000)] = (members, rows[self.inside][members] % tile_rows,
                                                               columns[self.inside][members] % tile_columns)
        print(f"{self.inside.size} of {lon.size} cells inside the store, {len(self.tiles)} tiles per time chunk", flush=True)
        self.stream = self.out / "stream.json"
        self.log = json.loads(self.stream.read_text("utf-8")) if self.stream.exists() else {
            "generator": SCRIPT, "hours": self.hours, "tiles": len(self.tiles), "cells_inside": int(self.inside.size),
            "shape": list(self.shape), "years": {}}
        self.hour_cells = hour_cells(study, self.shape)
        if self.hour_cells is not None:
            self.kept = np.searchsorted(self.inside, self.hour_cells)
            if self.kept.max() >= self.inside.size or not (self.inside[self.kept] == self.hour_cells).all():
                raise ValueError("A basin cell lies outside the store.")
            self.log["hour_cells"] = int(self.hour_cells.size)
        self.pending = [y for y in range(first, last + 1)
                        if not (self.out / f"ams_{y}.npz").exists() or (self.hour_cells is not None and not complete_hours(study, y))]
        self.lead_year = first - 1 if self.hour_cells is not None and not hours_path(study, first - 1).exists() else None
        self.state = TrailingMaximum(self.inside.size, self.hours)
        self._year = None

    @property
    def cells(self) -> int:
        """The catalog cells inside the store, the columns of a block."""
        return int(self.inside.size)

    def years(self) -> list[int]:
        """Return the store years to read: the missing years, the year before each for its carry, and the lead year.

        Returns
        -------
        list of int
            The years, in order.
        """
        return [y for y in range(self.first - 1, self.last + 1) if y in self.pending or y + 1 in self.pending or y == self.lead_year]

    def chunks(self, year: int, stamps: np.ndarray, chunk_steps: int) -> range:
        """Return the time chunks of a store year to read: all of a missing year, the last two of a year read for its carry.

        The lead year reads from the chunk holding the step ``HOURS`` before its October.

        Parameters
        ----------
        year : int
            The store year.
        stamps : numpy.ndarray
            The year's step stamps.
        chunk_steps : int
            The steps of a time chunk.

        Returns
        -------
        range
            The chunk indices.
        """
        chunks = range(-(-stamps.size // chunk_steps))
        if year == self.lead_year:
            return chunks[int(np.searchsorted(stamps, np.datetime64(f"{year}-10-01T00:00:00") - np.timedelta64(self.hours, "h"))) // chunk_steps:]
        if year not in self.pending:
            return chunks[-2:]
        return chunks

    def take(self, year: int, t: int, block: np.ndarray, ends: np.ndarray, size: int, document: bytes) -> None:
        """Reduce one time chunk's counts ``(steps, cells)``, -1 missing, with each step's end and the bytes read.

        A chunk of a new year first finishes the previous one, writing its files.

        Parameters
        ----------
        year : int
            The store year.
        t : int
            The chunk's index in the year; the reduction does not read it.
        block : numpy.ndarray
            The counts of the cells inside the store, steps by ``cells``.
        ends : numpy.ndarray
            Each step's end, ``datetime64[s]``.
        size : int
            The bytes read for the chunk.
        document : bytes
            The store year's metadata document, whose digest is logged.
        """
        if self._year is not None and self._year[0] != year:
            self._finish()
        if self._year is None:
            self._year = [year, document, time.perf_counter(), 0, [], None]
        self._year[3] += size
        self.state.update(block, ends)
        if self.hour_cells is not None:
            self._year[4].append(block[:, self.kept])
            self._year[5] = ends[0] if self._year[5] is None else self._year[5]

    def close(self) -> None:
        """Finish the last year read."""
        if self._year is not None:
            self._finish()

    def _finish(self) -> None:
        year, document, started, read, kept_hours, first_end = self._year
        self._year = None
        if self.hour_cells is not None and (year == self.lead_year or year in self.pending):
            write_hours(hours_path(self.study, year), np.concatenate(kept_hours), first_end, self.hour_cells)
        if year not in self.pending:
            for finished in [y for y in self.state.years if y <= year]:
                del self.state.years[finished]
            if year == self.lead_year:
                self.log["years"][str(year)] = {"metadata_sha256": hashlib.sha256(document).hexdigest(), "bytes_read": read, "seconds": round(time.perf_counter() - started, 1)}
            return
        result = self.state.result(year)
        out = {}
        for name, values in result.items():
            full = np.full(self.size, np.nan if name == "ams_in" else 0, dtype=values.dtype)
            full[self.inside] = values
            out[name] = full.reshape(self.shape)
        temporary = self.out / f"ams_{year}.tmp.npz"
        np.savez_compressed(temporary, **out)
        temporary.replace(self.out / f"ams_{year}.npz")
        self.log["years"][str(year)] = {"metadata_sha256": hashlib.sha256(document).hexdigest(), "bytes_read": read,
                                        "seconds": round(time.perf_counter() - started, 1)}
        self.stream.write_bytes((json.dumps(self.log, indent=1, sort_keys=True) + "\n").encode("utf-8"))
        print(f"{year}: {read / 1e9:.2f} GB in {time.perf_counter() - started:.0f} s, median {np.nanmedian(out['ams_in']):.2f} in", flush=True)
        self.progress.count(year - self.first + 1, self.last - self.first + 1)


def run(study: SstStudy, progress=NO_PROGRESS, workers: int = 32, years: tuple[int, int] | None = None, ahead: int = 8) -> None:
    """Write the stack's missing years, and a POT study's record in the same read; finished years are kept, so a stopped run resumes.

    The stores are read by ``archive_pass``: from the study's chunk cache where it holds the stores, with a tile it lacks fetched from the
    public store, or streamed from the public store. A study that names a sampling map is a POT study, and its POT record, when not
    written, is built in the same read (``archive_pass.run``).

    Parameters
    ----------
    study : SstStudy
        The study.
    progress : Progress, optional
        Counts the years.
    workers : int, optional
        The threads that read and decompress tiles.
    years : tuple of int, optional
        The first and last years. Default the study's.
    ahead : int, optional
        Time chunks whose tiles are read ahead of the one being reduced.
    """
    from stochastics.study.sst_steps import archive_pass

    archive_pass.run(study, progress, workers=workers, ahead=ahead, years=years)
