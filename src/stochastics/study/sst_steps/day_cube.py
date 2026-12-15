"""The complete daily record of a transposition domain and its placement cube: the sample every POT choice reads.

A catalog built by selection cannot test selection, so nothing is selected here. Every UTC day of the AORC store is summed once on the
catalog grid, through the sampling map that extraction uses, so a depth here is the depth a stored storm would hold.

``day_totals``      each day's 24-hour total, ``(days, rows, columns)`` uint16 counts, hours missing from the store counted as dry. The
                    hourly rules of ``qaqc`` run on every day, with a CSV of what they found, so the record is screened and not only its storms.
``placement_cube``  ``C(d, x)``, the masked mean of day ``d``'s total at placement ``x``, inches, float32, one file per normal grid. It is the
                    correlation of ``measure.py``, ``depth(d, x) = sum_c w(c) A(c) F_d(c + x) / sum_c w(c)``, ``F_d = T_d / A``, so a window
                    depth reproduces the exact rainfall measure.
``window_depths``   ``D(d, x) = C(d, x) + C(d + 1, x) + C(d + 2, x)``, the 72-hour depth of the window starting at day ``d`` T00.
``upper_bound``     ``U(d, x) = D(d, x) + C(d + 3, x)``. Rain is not negative and a 72-hour window starting at any hour of day ``d`` lies inside
                    days ``d`` to ``d + 3``, so no start in that day reaches a depth above ``U``. This is what lets the hourly pass read
                    candidates only and miss nothing.

The file sizes are small because only the catalog grid is kept: 750 MB of day totals at Duwamish and 2.3 GB at Kanawha, before any cube.
"""

from __future__ import annotations

import csv
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from stochastics.gridded.conventions import FILL_VALUE, SCALE_FACTOR

from stochastics.study.sst_steps.common import NO_PROGRESS
from stochastics.study.sst_steps.measure import correlation_spectrum
from stochastics.study.sst_steps.pot_stamps import holding_lock
from stochastics.study.sst_steps.qaqc import QaqcSettings, screen_block
from stochastics.study.sst_study import SstStudy

__all__ = ["COUNT_TO_IN", "FIRST_DAY", "LAST_DAY", "day_totals", "home_column", "placement_cube", "run", "screened_hours", "upper_bound", "window_depths"]

COUNT_TO_IN = SCALE_FACTOR / 25.4
"""Inches per AORC count."""

FIRST_DAY = "1979-02-01"
"""The first day of the AORC store, the catalog's first."""

LAST_DAY = "2025-01-02"
"""The last day the record reads: the windows start through 2024-12-31, 16,771 starts and 45.915 years, the catalog's span."""

HOURS_PER_DAY = 24

WINDOW_DAYS = 3
"""The window, in days: the catalog's 72-hour duration."""

CHUNK_DAYS = 6
"""Days read at a time: the store's 144-hour time chunk, so a chunk is decompressed once."""

DRY_IN = 1e-6
"""A cube value under this is transform noise on a dry day and is written as zero."""

FLAG_COLUMNS = ("day", "hour", "row", "column", "rule", "found_in", "written_in")


def screen_counts(counts: np.ndarray, start: np.datetime64, settings: QaqcSettings, sampled: np.ndarray | None = None) -> tuple[np.ndarray, list, np.ndarray]:
    """Return a span's raw grid counts with the ``qaqc`` rules applied, the flags they raised, and each hour's missing cell-hours.

    Each hour is screened alone, so a span's screen does not depend on how the record is cut into spans.

    Parameters
    ----------
    counts : numpy.ndarray
        Raw counts ``(hours, rows, columns)`` int16 as ``StormExtractor.grid_counts`` gives them, the fill value where missing.
    start : numpy.datetime64
        The span's first hour, at a day boundary.
    settings : QaqcSettings
        The hourly rules.
    sampled : numpy.ndarray, optional
        The grid cells that sample the domain, among which missing hours are counted. Default every cell.

    Returns
    -------
    tuple
        The counts ``(hours, rows, columns)`` int32, missing hours as dry; the flag rows of ``FLAG_COLUMNS``, corrected where the written
        value differs from the one found; the missing cell-hours of each hour.

    Raises
    ------
    ValueError
        If a count other than the fill value is negative.
    """
    floor = int(np.floor(min(settings.isolation_floor_in, settings.hourly_review_in, settings.hourly_hard_limit_in) / COUNT_TO_IN))
    missing = counts == FILL_VALUE
    if np.any((counts < 0) & ~missing):
        raise ValueError(f"The span starting {start} holds a negative count other than the fill value.")
    hourly = np.where(missing, 0, counts).astype(np.int32)
    lost = (missing if sampled is None else missing[:, sampled]).reshape(counts.shape[0], -1).sum(axis=1)
    records = []
    peaks = hourly.reshape(hourly.shape[0], -1).max(axis=1)
    for step in np.flatnonzero(peaks >= floor).tolist():
        found, _ = screen_block((hourly[step] * COUNT_TO_IN)[None], settings)
        for _, row, column, rule, value, written in found:
            if written != value:
                hourly[step, row, column] = round(written / COUNT_TO_IN)
            day, hour = divmod(step, HOURS_PER_DAY)
            stamp = start + np.timedelta64(day * 86400, "s")
            records.append((str(stamp)[:10], hour, row, column, rule, value, written))
    return hourly, records, lost


def screened_hours(extractor, start: np.datetime64, hours: int, settings: QaqcSettings, sampled: np.ndarray | None = None) -> tuple[np.ndarray, list, int, int]:
    """Return a span's hourly counts with the ``qaqc`` rules applied, the flags they raised, and the missing and corrected cell-hours.

    Parameters
    ----------
    extractor : stochastics.gridded.mirror.extract.StormExtractor
        The reader of the store through the sampling map.
    start : numpy.datetime64
        The span's first hour, at a day boundary.
    hours : int
        The hours in the span.
    settings : QaqcSettings
        The hourly rules.
    sampled : numpy.ndarray, optional
        The grid cells that sample the domain, among which missing hours are counted. Default every cell.

    Returns
    -------
    tuple
        The counts ``(hours, rows, columns)`` int32, hours missing from the store as dry; the flag rows of ``FLAG_COLUMNS``; the missing
        cell-hours; the corrected cell-hours.

    Raises
    ------
    ValueError
        If a count other than the fill value is negative.
    """
    _, counts = extractor.grid_counts(start, hours)
    hourly, records, lost = screen_counts(counts, start, settings, sampled)
    return hourly, records, int(lost.sum()), sum(written != value for *_, value, written in records)


def day_totals(extractor, first_day: str, days: int, target: Path, flags_path: Path, *, settings: QaqcSettings | None = None,
               sampled: np.ndarray | None = None, progress=NO_PROGRESS) -> dict:
    """Write the daily totals of a span of days and the QC flags found in them.

    Parameters
    ----------
    extractor : stochastics.gridded.mirror.extract.StormExtractor
        The reader of the store through the sampling map.
    first_day : str
        The first day, ``YYYY-MM-DD``.
    days : int
        The days in the span.
    target : pathlib.Path
        The ``.npy`` of the totals, written atomically.
    flags_path : pathlib.Path
        The CSV of the QC flags.
    settings : QaqcSettings, optional
        The hourly rules. Default the recipe's.
    sampled : numpy.ndarray, optional
        The grid cells that sample the domain, among which missing hours are counted. Default every cell.
    progress : Progress
        Counts days.

    Returns
    -------
    dict
        The days, and the missing, flagged and corrected cell-hours.

    Raises
    ------
    ValueError
        If a count other than the fill value is negative, or a day's total does not fit 16 bits.
    """
    settings = QaqcSettings() if settings is None else settings
    first = np.datetime64(f"{first_day}T00", "s")
    temporary = target.with_suffix(".tmp.npy")
    store = None
    missing_cell_hours = corrected = 0
    records = []
    for begin in range(0, days, CHUNK_DAYS):
        span = min(CHUNK_DAYS, days - begin)
        start = first + np.timedelta64(begin * HOURS_PER_DAY * 3600, "s")
        hourly, found, missing, fixed = screened_hours(extractor, start, span * HOURS_PER_DAY, settings, sampled)
        missing_cell_hours += missing
        corrected += fixed
        records.extend(found)
        totals = hourly.reshape(span, HOURS_PER_DAY, *hourly.shape[1:]).sum(axis=1)
        if totals.max(initial=0) > np.iinfo(np.uint16).max:
            raise ValueError(f"A day's total in the span starting {start} does not fit 16 bits.")
        if store is None:
            store = np.lib.format.open_memmap(temporary, "w+", np.uint16, (days, *totals.shape[1:]))
        store[begin:begin + span] = totals
        progress.count(begin + span, days)
    store.flush()
    del store
    temporary.replace(target)
    with flags_path.open("w", encoding="utf-8", newline="\n") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(FLAG_COLUMNS)
        writer.writerows(records)
    return {"days": days, "missing_cell_hours": missing_cell_hours, "flagged_cell_hours": len(records), "corrected_cell_hours": corrected}


def placement_cube(day_path: Path, cells: np.ndarray, weights: np.ndarray, normal: np.ndarray | None, row_shift: np.ndarray, column_shift: np.ndarray,
                   target: Path, *, batch: int = 4, threads: int = 8, progress=NO_PROGRESS) -> None:
    """Write ``C(d, x)``, inches, by one correlation of each day's total with the mask.

    Each batch of days is written into a zeroed buffer of the transform size and transformed on one thread, ``threads`` batches at
    once. A transform's values depend only on its size and its input, so the batches and threads change no bit.

    Parameters
    ----------
    day_path : pathlib.Path
        The daily totals.
    cells, weights : numpy.ndarray
        The mask's flat cell indices on the grid and their weights.
    normal : numpy.ndarray or None
        The normal grid ``A``; None for source depths.
    row_shift, column_shift : numpy.ndarray
        The shift of each placement.
    target : pathlib.Path
        The ``.npy`` of the cube, ``(days, placements)``, float32, written atomically.
    batch : int, default 4
        Days transformed together.
    threads : int, default 8
        Batches transformed at once.
    progress : Progress
        Counts days.
    """
    from scipy import fft

    totals = np.load(day_path, mmap_mode="r")
    days, shape = totals.shape[0], totals.shape[1:]
    kernel = np.zeros(shape)
    kernel.flat[cells] = weights / weights.sum()
    divide = None
    if normal is not None:
        kernel *= normal
        divide = 1.0 / normal
    pad, spectra = correlation_spectrum(kernel[None], shape)
    rows, columns = row_shift % pad[0], column_shift % pad[1]
    temporary = target.with_suffix(".tmp.npy")
    cube = np.lib.format.open_memmap(temporary, "w+", np.float32, (days, row_shift.size))

    def transform(begin: int) -> tuple[int, np.ndarray]:
        count = min(batch, days - begin)
        fields = np.zeros((count, *pad))
        view = fields[:, :shape[0], :shape[1]]
        np.multiply(totals[begin:begin + count], COUNT_TO_IN, out=view)
        if divide is not None:
            view *= divide
        surfaces = fft.rfft2(fields, workers=1)
        surfaces *= spectra
        depths = fft.irfft2(surfaces, s=pad, axes=(-2, -1), workers=1)[:, rows, columns]
        depths[depths < DRY_IN] = 0.0
        return begin, depths

    with ThreadPoolExecutor(threads) as pool:
        for begin, depths in pool.map(transform, range(0, days, batch)):
            cube[begin:begin + depths.shape[0]] = depths
            progress.count(begin + depths.shape[0], days)
    cube.flush()
    del cube
    temporary.replace(target)


def window_depths(cube: np.ndarray) -> np.ndarray:
    """Return ``D(d, x)``, the 72-hour depth of the T00 window of each day that has a full window.

    Parameters
    ----------
    cube : numpy.ndarray
        The placement cube ``C(d, x)``, ``(days, placements)``, inches.

    Returns
    -------
    numpy.ndarray
        ``(days - 2, placements)``, inches, the dtype of ``cube``: row ``d`` is the sum of days ``d`` to ``d + 2``.
    """
    return np.add.reduce([cube[k:cube.shape[0] - WINDOW_DAYS + 1 + k] for k in range(WINDOW_DAYS)], dtype=cube.dtype)


def upper_bound(cube: np.ndarray) -> np.ndarray:
    """Return ``U(d, x)``, which no 72-hour window starting at any hour of day ``d`` can exceed at ``x``.

    Parameters
    ----------
    cube : numpy.ndarray
        The placement cube ``C(d, x)``, ``(days, placements)``, inches.

    Returns
    -------
    numpy.ndarray
        ``(days - 3, placements)``, inches, the dtype of ``cube``: row ``d`` is the sum of days ``d`` to ``d + 3``.
    """
    return np.add.reduce([cube[k:cube.shape[0] - WINDOW_DAYS + k] for k in range(WINDOW_DAYS + 1)], dtype=cube.dtype)


def home_column(row_shift: np.ndarray, column_shift: np.ndarray) -> int:
    """Return the cube column of the basin's own place: the placement with no shift.

    Parameters
    ----------
    row_shift, column_shift : numpy.ndarray
        The row and column shift of each placement, cells.

    Returns
    -------
    int
        The index of the one placement whose shifts are both zero.

    Raises
    ------
    ValueError
        If no placement, or more than one, leaves the basin at home.
    """
    found = np.flatnonzero((row_shift == 0) & (column_shift == 0))
    if found.size != 1:
        raise ValueError("No placement leaves the basin at home.")
    return int(found[0])


def cube_inputs(record: str, variant: str, normal: np.ndarray | None, cells: np.ndarray, weights: np.ndarray, row_shift: np.ndarray,
                column_shift: np.ndarray) -> dict:
    """Return a cube's inputs: the record's digest, the grid's normal values, the basin mask and the placements."""
    from stochastics.study.sst_steps.pot_stamps import arrays_digest

    return {"product": "cube", "record": record, "variant": variant, "normal": arrays_digest(normal), "mask": arrays_digest(cells, weights),
            "placements": arrays_digest(row_shift, column_shift)}


@holding_lock
def run(study: SstStudy, progress=NO_PROGRESS, *, workers: int = 8) -> None:
    """Build a study's daily record and its cubes under ``study.pot_dir``: source depths and, where the recipe names one, the normal grid.

    The daily record is the POT record's (``archive_pass``), which the ``aorc_stack`` step builds in its own read of the archive; when it
    is not current, it is built here in a read of the record's tiles alone. A cube is rebuilt only when its stamp is stale
    (``pot_stamps``).

    Parameters
    ----------
    study : SstStudy
        The study, with ``aorc_cache``, ``sampling_map`` and ``pot_dir``.
    progress : Progress
        Counts hours of the record when it is built here.
    workers : int, default 8
        Threads that transform the cubes' days.
    """
    from stochastics.study.sst_steps import archive_pass, pot_stamps
    from stochastics.study.sst_steps.common import resolved_grid, stored_grid
    from stochastics.study.sst_steps.measure import geometry, load_grid, load_normal

    out = study.pot_dir
    out.mkdir(parents=True, exist_ok=True)
    day_path = out / "day_counts.npy"
    archive_pass.run(study, progress, stack=False, record=True)
    record, _, _ = archive_pass.record_digest(study)
    _, grid = load_grid(study)
    _, _, row_shift, column_shift = geometry(study, grid)
    with np.load(study.geometry) as data:
        cells, weights = data["watershed_cells"].astype(np.int64), data["watershed_weights"].astype(float)
    stale = []
    for variant in dict.fromkeys(("source", stored_grid(resolved_grid(study)))):
        target = out / f"cube_{variant}.npy"
        normal = load_normal(study, variant, (grid.rows, grid.columns))
        inputs = cube_inputs(record, variant, normal, cells, weights, row_shift, column_shift)
        cube_digest = pot_stamps.digest(inputs)
        if not pot_stamps.current(study, f"cube_{variant}", cube_digest, [target, out / "placements.npz"]):
            stale.append((variant, target, normal, inputs, cube_digest))
    if stale or not (out / "placements.npz").exists():
        pot_stamps.clear(study, *(f"cube_{variant}" for variant, *_ in stale))
        temporary = out / "placements.tmp.npz"
        np.savez(temporary, row_shift=row_shift, column_shift=column_shift, home=home_column(row_shift, column_shift))
        temporary.replace(out / "placements.npz")
    for variant, target, normal, inputs, cube_digest in stale:
        placement_cube(day_path, cells, weights, normal, row_shift, column_shift, target, threads=workers)
        pot_stamps.stamp(study, f"cube_{variant}", cube_digest, inputs)
