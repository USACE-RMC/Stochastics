"""Catalog blobs of the POT recipe, read from the hourly record: the top-k domain catalog and the storm-group catalog.

``hour_pass`` writes the screened hourly record and the domain's depths at every start; this step chooses storms from them and writes a
catalog blob the Nonparametric SST recipe reads unchanged. Storms are ranked on the study's normal grid, the field POT runs on, and stored as
the record's precipitation, in inches, so a normal grid is applied downstream as for any catalog:

``top``     the deepest ``k`` storms a year of today's domain list on hourly starts: the deepest window of the whole domain, a 96-hour
            block between kept starts. Each storm is its 72 hours.
``groups``  the deepest ``k`` storm groups a year: today's 4-day list by day, each kept as the 143 hours from the day before the kept day,
            so that every placement can read its own deepest 72 hours inside (the study's critical duration).

Storms are written in date order with their rank by depth (``source_rank``, the rank on the normal grid); the data-validity grid is
the sampling map's cells. Each storm's header depth (``source_basin_average_depth``) is the contract's: the record's as-found
basin-average depth over the storm's block at the basin's home placement, on the watershed mask, the same quantity every other catalog
carries there; ``source_row`` and ``source_column`` name the cell of the storm's largest total. The blob is written as one
stream, one storm in memory at a time, by default in the lossless ``zstd-u16`` payload: each storm's AORC counts and the one scale that
makes them inches, so the reader returns the same float32 depths and the catalog keeps the fingerprint of its float32 form at about a
twentieth of the size; the blob is contract version 3.0, which ``stochastics.catalog.blob`` reads eagerly and on demand.
``payload`` passes other writer options through (``{"codec": "float32"}`` for a version 1.x or 2.0 payload).

With a ``TemperatureSource`` the blob is a co-catalog: each storm's daily-mean 2-m air temperature over its event window (the
contracts' version 2.0 member, here compressed in the same 3.0 file), read from the cached AORC temperature chunks through the same
sampling map, so it transposes with its storm. Rainfall and temperature are written in one pass, a block in memory at a time; there is
no float32 copy of the catalog and no staged temperature file.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np

from stochastics.study.sst_steps.day_cube import COUNT_TO_IN, FIRST_DAY
from stochastics.study.sst_steps.forcing import _area_shares
from stochastics.study.sst_steps.hour_pass import START_DAYS, WINDOW_H, HourlyRecord
from stochastics.study.sst_steps.pot_score import GROUP_HOURS, _domain_list, _group_days
from stochastics.study.sst_study import SstStudy

__all__ = ["KINDS", "TemperatureSource", "build", "chosen_storms", "select_groups", "source_cells", "storm_sources"]

KINDS = ("top", "groups")
"""The catalogs this step writes."""

LIST_BLOCK_H = 96
"""Hours of today's domain block between kept starts."""


def select_groups(day_max: np.ndarray, *, count: int | None = None, threshold_in: float | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Return the kept storm groups' days and marks, deepest first: the first ``count``, or every group whose mark reaches ``threshold_in``.

    A group is a day of the 96-hour declustered list by day (``pot_score._group_days``); its mark is the deepest basin depth any placement
    holds over the group's three days of window starts. Every pair deeper than a threshold belongs to a group whose mark reaches it, so the
    groups at or above ``threshold_in`` hold every pair above it: the catalog is complete there by construction.

    Parameters
    ----------
    day_max : numpy.ndarray
        Each day's deepest 72-hour basin depth at each placement, ``(days, placements)``, inches on the normal grid.
    count : int, optional
        Keep the deepest ``count`` groups.
    threshold_in : float, optional
        Keep every group whose mark is at least this, inches.

    Returns
    -------
    tuple of numpy.ndarray
        The groups' days and marks, deepest first.

    Raises
    ------
    ValueError
        If neither or both of ``count`` and ``threshold_in`` are given.
    """
    if (count is None) == (threshold_in is None):
        raise ValueError("Give count or threshold_in, one of them.")
    days = _group_days(day_max)
    if count is not None:
        days = days[:count]
    marks = np.array([float(np.asarray(day_max[d - 1:d + 2]).max()) for d in days], dtype=np.float64)
    if threshold_in is not None:
        keep = marks >= threshold_in
        days, marks = days[keep], marks[keep]
    return days, marks


def chosen_storms(study: SstStudy, kind: str, k: int | None = None, *, threshold_in: float | None = None) -> tuple[np.ndarray, np.ndarray, int]:
    """Return the chosen storms' first hours and depths, deepest first, and their length in hours.

    The depth is the deepest basin depth any placement holds on the study's normal grid: for a group, over its 72 starts. Storms are kept
    by count, ``k`` a year, or for ``groups`` by depth, every group whose depth reaches ``threshold_in`` (``select_groups``).

    Parameters
    ----------
    study : SstStudy
        The study.
    kind : str
        One of ``KINDS``.
    k : int, optional
        Storms a year.
    threshold_in : float, optional
        ``groups``: keep every group at least this deep, inches on the normal grid, in place of ``k``.

    Returns
    -------
    tuple
        The first hours, the depths (inches) and the hours of each storm.

    Raises
    ------
    ValueError
        If ``kind`` is unknown, ``top`` is given a threshold, or neither or both of ``k`` and ``threshold_in`` are given.
    """
    from stochastics.study.sst_steps.common import resolved_grid, stored_grid

    if (k is None) == (threshold_in is None):
        raise ValueError("Give k (storms a year) or threshold_in, one of them.")
    hourly = study.pot_dir / "hourly"
    grid_name = stored_grid(resolved_grid(study))
    count = None if k is None else int(round(k * START_DAYS / 365.25))
    if kind == "top":
        if threshold_in is not None:
            raise ValueError("The top kind keeps storms by count; a threshold keeps storm groups (kind groups).")
        r = np.load(hourly / f"stream_{grid_name}.npz")["r"]
        starts = _domain_list(r, LIST_BLOCK_H)[:count]
        return starts.astype(np.int64), r[starts].astype(np.float64), WINDOW_H
    if kind == "groups":
        day_max = np.load(hourly / f"day_max_{grid_name}.npy", mmap_mode="r")
        days, depths = select_groups(day_max, count=count, threshold_in=threshold_in)
        return ((days - 1) * 24).astype(np.int64), depths, GROUP_HOURS
    raise ValueError(f"Unknown catalog kind {kind!r}; use one of {KINDS}.")


@dataclass(frozen=True)
class TemperatureSource:
    """Where a co-catalog's temperature is read, and its window.

    Parameters
    ----------
    cache_dir : pathlib.Path
        The chunk cache root to read first (``stochastics.gridded.cache.ChunkCache``).
    read_cache_dirs : tuple of pathlib.Path
        Further cache roots read in order, never written.
    days : int, default 28
        Days of each storm's block, from 00:00 of the day holding its event window start.
    antecedent_hours : int, default 0
        Hours from the event window start to the storm date.
    workers : int, default 8
        Threads that read the chunks of one hourly window.
    gap_fill : {None, "hour-day-cell"}, default None
        None leaves a cell-day with a missing hour NaN; ``"hour-day-cell"`` fills every gap
        (``stochastics.gridded.temperature.fill_daily_gaps``) so a model can bind the temperature, and the blob
        records the rule.
    staging : pathlib.Path, optional
        Default None: every chunk the blocks read is already cached. Otherwise a folder for a catalog whose chunks do not
        fit on disk at once: each store year's temperature chunks are fetched into a cache here (reading ``cache_dir`` and
        ``read_cache_dirs`` first) just before the first storm that reads them and dropped after the last, the blocks
        are staged compressed (``DailyTemperatureExtractor.staged``), and the folder is removed once the blob is written.
        The blob is the same bit for bit.
    fetch_workers : int, default 32
        Download threads of a staged fetch.
    """

    cache_dir: Path
    read_cache_dirs: tuple[Path, ...] = ()
    days: int = 28
    antecedent_hours: int = 0
    workers: int = 8
    gap_fill: str | None = None
    staging: Path | None = None
    fetch_workers: int = 32


READ_WORKERS = 4
"""Threads that read the storms' hours to find their source cells, each with its own reader of the record."""


def storm_sources(folder: Path, starts: np.ndarray, hours: int, cells: np.ndarray | None = None,
                  weights: np.ndarray | None = None) -> list[tuple[int, int, float]]:
    """Return each storm's source cell and its as-found basin-average depth on a mask.

    The source cell is the cell of the storm's largest total over its ``hours`` from ``starts``, the first of equals.

    The storms are read on ``READ_WORKERS`` threads, each with its own ``HourlyRecord`` (a decompressor is not safe to share); the
    totals are integer counts, so the cells are those of reading the storms one at a time.

    Parameters
    ----------
    folder : pathlib.Path
        The hourly record's folder.
    starts : numpy.ndarray
        The storms' first hours.
    hours : int
        The storms' length.
    cells, weights : numpy.ndarray, optional
        The basin mask's flat cells and weights on the record's grid. Default None, which gives a depth of NaN.

    Returns
    -------
    list of tuple
        ``(row, column, depth_in)`` per storm, in the order of ``starts``.
    """
    from concurrent.futures import ThreadPoolExecutor
    from threading import local

    readers = local()
    share = None if cells is None else _area_shares(weights, len(cells))

    def source(start: int) -> tuple[int, int, float]:
        if not hasattr(readers, "record"):
            readers.record = HourlyRecord(folder)
        total = readers.record.hours(int(start), hours).sum(axis=0, dtype=np.int64)
        row, column = np.unravel_index(int(np.argmax(total)), total.shape)
        depth = float("nan") if share is None else float(total.ravel()[cells] @ share * COUNT_TO_IN)
        return int(row), int(column), depth

    with ThreadPoolExecutor(max_workers=READ_WORKERS) as pool:
        return list(pool.map(source, np.asarray(starts, dtype=np.int64).tolist()))


def source_cells(folder: Path, starts: np.ndarray, hours: int) -> list[tuple[int, int]]:
    """Return each storm's source cell, the cell of its largest total over its ``hours`` from ``starts``, the first of equals.

    Parameters
    ----------
    folder : pathlib.Path
        The hourly record's folder.
    starts : numpy.ndarray
        The storms' first hours.
    hours : int
        The storms' length.

    Returns
    -------
    list of tuple of int
        ``(row, column)`` per storm.
    """
    return [(row, column) for row, column, _ in storm_sources(folder, starts, hours)]


def build(study: SstStudy, kind: str, k: int | None, path: Path, *, payload: dict | None = None, progress=None,
          temperature: TemperatureSource | None = None, threshold_in: float | None = None) -> Path:
    """Write the ``kind`` catalog of ``k`` storms a year, or of every storm group at least ``threshold_in`` deep, to ``path`` and return it.

    Parameters
    ----------
    study : SstStudy
        The study, after ``hour_pass.run``; the grid is its catalog's, or before a catalog exists the one its sampling map lays
        (``measure.catalog_grid``).
    kind : str
        ``top`` or ``groups``.
    k : int or None
        Storms a year; None with ``threshold_in``.
    path : pathlib.Path
        The blob to write.
    payload : dict, optional
        Storage options passed to the writer.
    progress : Progress, optional
        Counts storms written.
    temperature : TemperatureSource, optional
        Where to read each storm's daily-mean temperature, for a co-catalog. Default None, rainfall only.
    threshold_in : float, optional
        ``groups``: keep every storm group at least this deep, inches on the normal grid, in place of ``k`` (``select_groups``).

    Returns
    -------
    pathlib.Path
        The blob written.
    """
    from stochastics.gridded.mirror.extract import read_sampling_map
    from stochastics.catalog.blob import BlobProvenance, BlobStorm, ScaledBlock, write_blob_stream

    from stochastics.study.sst_steps.measure import catalog_grid

    record = HourlyRecord(study.pot_dir / "hourly")
    grid, _ = catalog_grid(study)
    starts, _, hours = chosen_storms(study, kind, k, threshold_in=threshold_in)
    order = np.argsort(starts, kind="stable")
    first = datetime.fromisoformat(f"{FIRST_DAY}T00:00:00")
    years = START_DAYS / 365.25
    scale = np.float32(COUNT_TO_IN)

    codec = (payload or {}).get("codec", "zstd-u16")

    def block(start: int):
        counts = record.hours(int(start), hours)
        depths = counts.astype(np.float32) * scale
        return ScaledBlock(depths, counts, float(scale)) if codec == "zstd-u16" else depths

    with np.load(study.geometry) as masks:
        cells, weights = masks["watershed_cells"].astype(np.int64), masks["watershed_weights"].astype(np.float64)
    entries, offset = [], 0
    for i, (row, column, basin) in zip(order, storm_sources(study.pot_dir / "hourly", starts[order], hours, cells, weights), strict=True):
        entry = BlobStorm(first + timedelta(hours=int(starts[i])), 1.0, years, basin, int(row), int(column), 0, 0, hours, grid.rows, grid.columns, offset,
                          source_rank=int(i))
        entries.append(entry)
        offset += entry.block_bytes

    def blocks():
        for n, i in enumerate(order):
            yield block(starts[i])
            if progress is not None:
                progress.count(n + 1, order.size)

    sampling = read_sampling_map(study.sampling_map)
    valid = (sampling.source_index >= 0).reshape(grid.rows, grid.columns)
    if threshold_in is not None:
        what = f"every storm group at least {threshold_in:g} in deep, {hours}-hour blocks of the {LIST_BLOCK_H}-hour list by day"
    else:
        what = {"top": f"the deepest {k} storms a year of the hourly domain list, {LIST_BLOCK_H}-hour block",
                "groups": f"the deepest {k} storm groups a year, {hours}-hour blocks of the {LIST_BLOCK_H}-hour list by day"}[kind]
    provenance = BlobProvenance(selection=f"{what}, ranked on the {study.name} normal grid, from the screened hourly record (the study's POT recipe)",
                                decode="store-declared", resample="stormhub-nearest", generator="stochastics.study.sst_steps.pot_build")
    options = {"codec": codec} | {k: v for k, v in (payload or {}).items() if k != "codec"}
    if temperature is None:
        write_blob_stream(Path(path), grid, entries, blocks(), years, provenance=provenance, duration_hours=float(hours),
                          time_separation_hours=float(LIST_BLOCK_H), data_valid=valid, **options)
        return Path(path)
    from stochastics.gridded.cache import ChunkCache
    from stochastics.gridded.temperature import DailyTemperatureExtractor

    dates = [entry.storm_date for entry in entries]
    if temperature.staging is None:
        cache = ChunkCache(temperature.cache_dir, read_roots=list(temperature.read_cache_dirs))
        with DailyTemperatureExtractor(cache, sampling, days=temperature.days, antecedent_hours=temperature.antecedent_hours,
                                       workers=temperature.workers, gap_fill=temperature.gap_fill) as extractor:
            layout, warm = extractor.stream(dates)
            write_blob_stream(Path(path), grid, entries, blocks(), years, provenance=provenance, duration_hours=float(hours),
                              time_separation_hours=float(LIST_BLOCK_H), data_valid=valid, temperature=layout, temperature_blocks=warm,
                              **options)
        return Path(path)
    import shutil

    from stochastics.gridded.fetch import StoreFetcher

    staging = Path(temperature.staging)
    if staging.exists():
        shutil.rmtree(staging)
    staging.mkdir(parents=True)
    cache = ChunkCache(staging / "cache", read_roots=[temperature.cache_dir, *temperature.read_cache_dirs])
    # The fetcher's own source: the public bucket over kept-alive connections, one a download thread, closed after each year's fetch.
    fetcher = StoreFetcher(cache, max_workers=temperature.fetch_workers)

    def fetch(year: int, keys: list[str]) -> None:
        fetcher.fetch({year: keys})

    try:
        with DailyTemperatureExtractor(cache, sampling, days=temperature.days, antecedent_hours=temperature.antecedent_hours,
                                       workers=temperature.workers, gap_fill=temperature.gap_fill) as extractor:
            layout, warm = extractor.staged(dates, staging / "temperature.zst", fetch=fetch, drop=cache.evict)
        write_blob_stream(Path(path), grid, entries, blocks(), years, provenance=provenance, duration_hours=float(hours),
                          time_separation_hours=float(LIST_BLOCK_H), data_valid=valid, temperature=layout, temperature_blocks=warm, **options)
    finally:
        shutil.rmtree(staging, ignore_errors=True)
    return Path(path)
