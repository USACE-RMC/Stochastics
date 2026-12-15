"""The ``temperature_record`` step: the record's hourly 2-m air temperature at every sub-basin and at the basin, from the AORC archive.

The ``meteorology`` step compares the SST's co-transposed temperature and Hamon PET with the record's over every day, after the
record's deep storms and on the catalog storms' own dates. A study that supplies its record series carries the record's temperature
in it; a study whose record ``record.py`` forms from the stack's cells has rain only, and this step forms its temperature.

- **Support.** The masks and the support of the rain record (``record.stack_record``): each sub-basin's temperature is the
  mask-weighted mean of its catalog cells, each cell read at the 1-km AORC cell nearest its centre, and the basin's, ``BA``, the same
  mean over its own watershed mask, never the sub-basins' mean. A basin-only study has the one column of its watershed.
- **Hours.** Store step ``s`` belongs to the hour ending ``s + 1 h``, as the rain's. The record runs from the hour ending at 01:00 on
  1 October before the first water year through the last hour of the last store year, each hour read from the lowest store year
  that holds it. A count ``k`` is ``k x 0.10000000149011612`` kelvin (``gridded.conventions.SCALE_FACTOR``), written in degrees
  Fahrenheit. A cell missing in an hour is left out of that hour's mean and the rest renormalized; an hour with no cell of a mask
  is linearly interpolated between the hours around it (``forcing.interpolate_gap``, the rule ``forcing.load_record`` follows),
  and one at either end of the record takes its nearest hour. The missing hours of each column are counted in the artifact.
- **Reading.** Only the ``TMP_2maboveground`` chunks of the tiles that hold the masks' cells are read, never the domain's. A store
  year's chunks the study's chunk cache lacks are fetched into a staging cache under the work folder, which reads the study's cache
  and its further roots first, and that year is dropped from the staging cache once read, so the disk holds one year in flight. The
  study's own cache is never evicted. Before anything is fetched the inputs gate's *temperature-record chunks* checks that the
  largest year in flight leaves the build's ``temperature_floor_gb`` free (``CatalogBuild.min_free_gb``, 40 GB, for a study that
  builds no catalog). When it would not, the record is deferred: a warning that retries, nothing fetched, an earlier run's record
  removed, and the ``meteorology`` step drawn without the record's side until a later run has the room.
- **Artifact.** ``temperature_record.npz`` and ``temperature_record.json`` under ``temperature-record`` in ``data_dir``, keyed by
  a fingerprint of the masks, the 1-km cells read, the store versions (each store's metadata digest), the hours and ``VERSION``. A
  run whose fingerprint matches the artifact reads nothing and fetches nothing; ``load`` returns it to the ``meteorology`` step.

The step is skipped when the recipe sets temperature ``none``, when the study supplies its ``met_record`` or record series, and when the
``meteorology`` step would be skipped.
"""

from __future__ import annotations

import hashlib
import json
import shutil
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from stochastics.study.sst_steps.common import NO_PROGRESS
from stochastics.study.sst_steps.forcing import gap_runs, interpolate_gap
from stochastics.study.sst_steps.geometry import WHOLE_BASIN
from stochastics.study.sst_study import BASIN_SCALE, SstStudy

__all__ = ["ARTIFACT", "DEFAULT_FLOOR_GB", "FOLDER", "STAGING", "VERSION", "TemperatureRecord", "artifact_paths", "cell_centres", "floor_gb",
           "load", "record_masks", "record_span", "run", "skip"]

VERSION = 1
"""Raised when the method changes, which rebuilds every artifact."""

FOLDER = "temperature-record"
"""The artifact's folder under ``data_dir``."""

ARTIFACT = "temperature_record"
"""The artifact's file stem: ``.npz`` for the arrays, ``.json`` for the fingerprint and its inputs."""

STAGING = "temperature-record-staging"
"""The staging cache's folder under the work folder, removed once the artifact is written."""

DEFAULT_FLOOR_GB = 40.0
"""The free space a fetch must keep for a study that builds no catalog: ``CatalogBuild.min_free_gb``'s default."""

WORKERS = 8
"""Threads that read and decompress the tiles of one time chunk."""

_HOUR = np.timedelta64(3600, "s")


@dataclass(frozen=True)
class TemperatureRecord:
    """The record's hourly air temperature on the study's masks.

    Parameters
    ----------
    first_end : numpy.datetime64
        The first hour's end-of-interval stamp (``datetime64[s]``, UTC).
    subbasins : tuple of str
        The columns: the sub-basins, then ``BA`` for masks with sub-basins.
    temperature : numpy.ndarray
        The hourly temperature, °F, ``(hours, columns)``, every hour filled.
    fingerprint : str
        The fingerprint of the artifact's inputs.
    missing_hours : tuple of int
        The hours of each column that no cell of its mask held and were filled. Default none.
    """

    first_end: np.datetime64
    subbasins: tuple[str, ...]
    temperature: np.ndarray
    fingerprint: str
    missing_hours: tuple[int, ...] = ()

    def stamps(self) -> np.ndarray:
        """Return the end-of-interval stamp of every hour.

        Returns
        -------
        numpy.ndarray
            ``datetime64[s]`` stamps, UTC, one per hour.
        """
        return np.datetime64(self.first_end, "s") + np.arange(self.temperature.shape[0]) * _HOUR


def skip(study: SstStudy) -> str | None:
    """Return why the step has nothing to do: temperature off, or a supplied record series that carries the record's temperature.

    Parameters
    ----------
    study : SstStudy
        The study.

    Returns
    -------
    str or None
        The reason, or None when the step applies.
    """
    if study.recipe.temperature.mode == "none":
        return "the recipe sets temperature none"
    if study.met_record is not None:
        return "the study supplies its met_record, which carries the record's temperature"
    if study.record_series is not None:
        return "the study supplies its record series, which carries the record's temperature"
    return None


def record_masks(study: SstStudy) -> tuple[tuple[str, ...], list[tuple[np.ndarray, np.ndarray]]]:
    """Return the columns and their masks: each sub-basin's, then the watershed's own as ``BA``; a basin-only study's one watershed mask.

    Parameters
    ----------
    study : SstStudy
        The study, whose ``geometry`` file holds the masks.

    Returns
    -------
    tuple
        The column names and each column's flat catalog cells and weights.
    """
    with np.load(study.geometry) as data:
        names = tuple(str(n) for n in data["names"])
        masks = [(np.asarray(data[f"sub{i}_cells"], dtype=np.int64), np.asarray(data[f"sub{i}_weights"], dtype=np.float64)) for i in range(len(names))]
        if names != (WHOLE_BASIN,):
            names += (BASIN_SCALE,)
            masks.append((np.asarray(data["watershed_cells"], dtype=np.int64), np.asarray(data["watershed_weights"], dtype=np.float64)))
    return names, masks


def record_span(study: SstStudy) -> tuple[np.datetime64, np.datetime64]:
    """Return the record's first and last hour ends: 01:00 on 1 October before the first water year, and 00:00 after the last year.

    Parameters
    ----------
    study : SstStudy
        The study.

    Returns
    -------
    tuple of numpy.datetime64
        The first and last end-of-interval stamps, inclusive.
    """
    first, last = study.years
    return np.datetime64(f"{first - 1}-10-01T01:00", "s"), np.datetime64(f"{last + 1}-01-01T00:00", "s")


def cell_centres(study: SstStudy, cells: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return the longitude and latitude of some catalog cells' centres.

    Parameters
    ----------
    study : SstStudy
        The study, whose catalog or sampling map lays the grid.
    cells : numpy.ndarray
        Flat row-major catalog cell indices.

    Returns
    -------
    tuple of numpy.ndarray
        The longitudes and latitudes, degrees.
    """
    from stochastics.study.sst_steps import stack

    _, lon, lat = stack.catalog_cell_centres(study)
    return lon[cells], lat[cells]


def floor_gb(study: SstStudy) -> float:
    """Return the free space the fetch must keep: the build's ``temperature_floor_gb``, else ``DEFAULT_FLOOR_GB``.

    Parameters
    ----------
    study : SstStudy
        The study.

    Returns
    -------
    float
        Gigabytes.
    """
    return DEFAULT_FLOOR_GB if study.catalog_build is None else float(study.catalog_build.temperature_floor_gb)


def artifact_paths(study: SstStudy) -> tuple[Path, Path]:
    """Return the artifact's arrays and description.

    Parameters
    ----------
    study : SstStudy
        The study.

    Returns
    -------
    tuple of pathlib.Path
        ``temperature_record.npz`` and ``temperature_record.json`` under ``temperature-record`` in ``data_dir``.
    """
    folder = Path(study.data_dir) / FOLDER
    return folder / f"{ARTIFACT}.npz", folder / f"{ARTIFACT}.json"


def _cache(study: SstStudy):
    """Return the study's chunk cache, the one the catalog build reads."""
    from stochastics.study.sst_steps.catalog_build import _cache

    return _cache(study)


def _fetcher(study: SstStudy, cache):
    """Return the anonymous HTTPS fetcher of the AORC stores into ``cache``, over kept-alive connections (``StoreFetcher``'s own source)."""
    from stochastics.gridded.fetch import StoreFetcher

    workers = 8 if study.catalog_build is None else study.catalog_build.fetch_workers
    return StoreFetcher(cache, max_workers=workers)


@dataclass(frozen=True)
class _Year:
    """What the record reads of one store year: its hours' places in the record, its time chunks and their tile keys."""

    year: int
    spec: object
    places: np.ndarray
    indices: np.ndarray
    chunks: tuple[int, ...]
    keys: tuple[str, ...]


def _support(coordinates, lon: np.ndarray, lat: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return the 1-km rows and columns nearest the cell centres, refusing a cell outside the store."""
    from stochastics.study.sst_steps.stack import nearest_index

    rows, columns = nearest_index(lat, np.asarray(coordinates.latitude)), nearest_index(lon, np.asarray(coordinates.longitude))
    if (rows < 0).any() or (columns < 0).any():
        raise ValueError("A cell of the masks lies outside the AORC store.")
    return rows, columns


def _plan(study: SstStudy, cache, rows: np.ndarray, columns: np.ndarray) -> tuple[list[_Year], dict[int, str], int]:
    """Return each store year's reads, every store's metadata digest, and the record's hours."""
    from stochastics.gridded.aorc import TEMPERATURE_VARIABLE, validate_temperature_spec
    from stochastics.gridded.stamps import read_store_coordinates

    first_end, last_end = record_span(study)
    hours = int((last_end - first_end) // _HOUR) + 1
    snapshot = cache.read_snapshot()
    plans, digests, covered = [], {}, -1
    for year in range(study.years[0] - 1, study.years[1] + 1):
        if snapshot.get(year) is None:
            continue
        coordinates = read_store_coordinates(cache, year)
        spec = coordinates.metadata.array(TEMPERATURE_VARIABLE)
        validate_temperature_spec(spec)
        digests[year] = snapshot[year]["zmetadata_sha256"]
        places = ((np.asarray(coordinates.time, dtype="datetime64[s]") + _HOUR - first_end) // _HOUR).astype(np.int64)
        indices = np.flatnonzero((places > covered) & (places < hours))
        if indices.size == 0:
            continue
        covered = int(places[indices[-1]])
        steps, tile_rows, tile_columns = spec.chunks
        chunks = tuple(sorted(set((indices // steps).tolist())))
        tiles = sorted(set(zip((rows // tile_rows).tolist(), (columns // tile_columns).tolist(), strict=True)))
        keys = tuple(spec.chunk_key((t, r, c)) for t in chunks for r, c in tiles)
        plans.append(_Year(year, spec, places[indices], indices, chunks, keys))
    return plans, digests, hours


def _fingerprint(names, masks, rows: np.ndarray, columns: np.ndarray, digests: dict[int, str], study: SstStudy) -> tuple[str, dict]:
    """Return the artifact's fingerprint and the inputs it is taken over."""
    digest = hashlib.sha256()
    for cells, weights in masks:
        digest.update(cells.astype("<i8").tobytes() + weights.astype("<f8").tobytes())
    first_end, last_end = record_span(study)
    inputs = {"version": VERSION, "columns": list(names), "masks_sha256": digest.hexdigest(),
              "support_sha256": hashlib.sha256(rows.astype("<i8").tobytes() + columns.astype("<i8").tobytes()).hexdigest(),
              "stores": {str(year): value for year, value in sorted(digests.items())}, "first_end": str(first_end), "last_end": str(last_end)}
    return hashlib.sha256(json.dumps(inputs, sort_keys=True).encode("utf-8")).hexdigest(), inputs


def _current(study: SstStudy, fingerprint: str) -> bool:
    """Return whether the written artifact carries this fingerprint and its arrays are whole."""
    arrays, description = artifact_paths(study)
    if not (arrays.exists() and description.exists()):
        return False
    document = json.loads(description.read_text("utf-8"))
    return document.get("fingerprint") == fingerprint and document.get("arrays_sha256") == hashlib.sha256(arrays.read_bytes()).hexdigest()


def _year_means(source, plan: _Year, rows: np.ndarray, columns: np.ndarray, weights: np.ndarray, pool: ThreadPoolExecutor) -> np.ndarray:
    """Return the mask means of one store year's hours, kelvin, ``(hours, columns)``, NaN where a mask holds no cell."""
    from stochastics.gridded.conventions import FILL_VALUE, SCALE_FACTOR
    from stochastics.gridded.decode import decode_chunk

    steps, tile_rows, tile_columns = plan.spec.chunks
    tiles: dict[tuple[int, int], np.ndarray] = {}
    for i, key in enumerate(zip((rows // tile_rows).tolist(), (columns // tile_columns).tolist(), strict=True)):
        tiles.setdefault(key, []).append(i)
    tiles = {key: np.array(members) for key, members in tiles.items()}
    out = np.full((plan.indices.size, weights.shape[1]), np.nan)

    def read(t: int, tile: tuple[int, int]) -> np.ndarray | None:
        data = source.read_object(plan.year, plan.spec.chunk_key((t, *tile)))
        if data is None:  # a chunk the store lacks: every cell of the tile is missing
            return None
        members = tiles[tile]
        return decode_chunk(data, plan.spec)[:, rows[members] % tile_rows, columns[members] % tile_columns]

    for t in plan.chunks:
        inside = np.flatnonzero(plan.indices // steps == t)
        local = plan.indices[inside] - t * steps
        counts = np.full((inside.size, rows.size), FILL_VALUE, dtype=np.int16)
        for tile, values in zip(tiles, pool.map(lambda tile, t=t: read(t, tile), tiles), strict=True):
            if values is not None:
                counts[:, tiles[tile]] = values[local]
        present = counts != FILL_VALUE
        kelvin = np.where(present, counts.astype(np.float64) * SCALE_FACTOR, 0.0)
        held = present.astype(np.float64) @ weights
        out[inside] = np.divide(kelvin @ weights, held, out=np.full(held.shape, np.nan), where=held > 0)
    return out


def _filled(temperature: np.ndarray) -> tuple[np.ndarray, tuple[int, ...]]:
    """Return the record with each column's missing hours filled, and each column's count of them."""
    out = temperature.copy()
    counts = []
    for column in range(out.shape[1]):
        values = out[:, column]
        missing = np.isnan(values)
        counts.append(int(missing.sum()))
        for first, last in gap_runs(missing):
            if first == 0 or last == values.size - 1:
                values[first:last + 1] = values[last + 1] if first == 0 else values[first - 1]
                continue
            values[first - 1:last + 2] = interpolate_gap(values[first - 1:last + 2, None])[:, 0]
    return out, tuple(counts)


def _write(study: SstStudy, first_end: np.datetime64, names, temperature: np.ndarray, fingerprint: str, inputs: dict, missing) -> None:
    """Write the artifact, the arrays first, each through a temporary beside it."""
    arrays, description = artifact_paths(study)
    arrays.parent.mkdir(parents=True, exist_ok=True)
    temporary = arrays.with_name(arrays.stem + ".tmp.npz")
    np.savez_compressed(temporary, temperature_f=temperature, first_end=np.datetime64(first_end, "s"), names=np.array(names))
    temporary.replace(arrays)
    document = {"fingerprint": fingerprint, "arrays_sha256": hashlib.sha256(arrays.read_bytes()).hexdigest(), "inputs": inputs,
                "units": "degF", "first_end": str(first_end), "hours": int(temperature.shape[0]),
                "missing_hours": dict(zip(names, missing, strict=True))}
    temporary = description.with_name(description.name + ".tmp")
    temporary.write_bytes((json.dumps(document, indent=1) + "\n").encode("utf-8"))
    temporary.replace(description)


def _verdict(grade: str, value: float | None, detail: str, floor: float):
    """Return the inputs gate's *temperature-record chunks* verdict."""
    from stochastics.study.sst_run import GateVerdict

    return GateVerdict("inputs", "temperature-record-chunks", "The record's temperature chunks fit on disk", grade, value,
                       f"warn and defer when under {floor:g} GB would stay free with the largest year in flight", detail,
                       "" if grade == "pass" else "Free space on the work folder's volume, or point aorc_cache at a cache that holds the stores' "
                       "temperature chunks; the next run forms the record.", retry=grade != "pass")


def run(study: SstStudy, progress=NO_PROGRESS) -> list:
    """Form the record's hourly temperature on the study's masks, or keep the artifact when it is current.

    Parameters
    ----------
    study : SstStudy
        The study, after ``geometry`` and ``record``.
    progress : Progress, optional
        Counts the store years read.

    Returns
    -------
    list of GateVerdict
        The inputs gate's *temperature-record chunks*: ``pass``, or a ``warn`` that retries when the largest year in flight would
        leave less than ``floor_gb`` free: nothing is fetched, an earlier run's record is removed, ``meteorology`` runs without the
        record's side, and the next run tries again.

    Raises
    ------
    ValueError
        If a mask's cell lies outside the store, or no store holds an hour of the record.
    """
    from stochastics.gridded.cache import ChunkCache

    names, masks = record_masks(study)
    union = np.unique(np.concatenate([cells for cells, _ in masks]))
    weights = np.zeros((union.size, len(names)))
    for k, (cells, mask) in enumerate(masks):
        np.add.at(weights[:, k], np.searchsorted(union, cells), mask / mask.sum())
    cache = _cache(study)
    fetcher = _fetcher(study, cache)
    years = list(range(study.years[0] - 1, study.years[1] + 1))
    present = [year for year, entry in fetcher.probe_stores(years).items() if entry is not None]
    for year in present:
        fetcher.ensure_metadata(year)
    from stochastics.gridded.stamps import read_store_coordinates

    lon, lat = cell_centres(study, union)
    rows, columns = _support(read_store_coordinates(cache, present[0]), lon, lat) if present else (np.zeros(0, int), np.zeros(0, int))
    plans, digests, hours = _plan(study, cache, rows, columns)
    if not plans:
        raise ValueError(f"Study {study.name}: no AORC store holds an hour of the record.")
    fingerprint, inputs = _fingerprint(names, masks, rows, columns, digests, study)
    floor = floor_gb(study)
    if _current(study, fingerprint):
        return [_verdict("pass", 0.0, "The record's temperature is current; nothing was read or fetched.", floor)]

    staging_root = study.work / STAGING
    if staging_root.exists():
        shutil.rmtree(staging_root)
    staging = ChunkCache(staging_root / "cache", read_roots=[cache.root, *cache.read_roots])
    staged = _fetcher(study, staging)
    wanted = {plan.year: [key for key in plan.keys if not (staging.is_cached(plan.year, key) or staging.is_absent(plan.year, key))] for plan in plans}
    wanted = {year: keys for year, keys in wanted.items() if keys}
    if wanted:
        budget = staged.budget(wanted)
        per_object = budget.bytes_estimated / budget.objects_to_fetch
        peak = max(len(keys) for keys in wanted.values()) * per_object
        after_gb = (budget.free_disk_bytes - peak) / 1e9
        objects = f"{budget.objects_to_fetch:,} temperature objects, about {budget.bytes_estimated / 1e9:.1f} GB in all and {peak / 1e9:.2f} GB the largest year"
        if after_gb < floor:
            for path in artifact_paths(study):
                path.unlink(missing_ok=True)
            return [_verdict("warn", after_gb, f"{objects}; fetched a year at a time they would leave {after_gb:.1f} GB free, so the "
                             "record's temperature is deferred and the meteorology compares against no observed record.", floor)]
        verdict = _verdict("pass", after_gb, f"{objects}, fetched a year at a time and dropped once read; {after_gb:.1f} GB stays free.", floor)
    else:
        verdict = _verdict("pass", 0.0, "Every temperature chunk the record reads is in the chunk cache; nothing was fetched.", floor)

    first_end, _ = record_span(study)
    temperature = np.full((hours, len(names)), np.nan)
    held = np.zeros(hours, dtype=bool)
    workers = WORKERS if study.catalog_build is None else study.catalog_build.workers
    try:
        with ThreadPoolExecutor(workers) as pool:
            for k, plan in enumerate(plans):
                if plan.year in wanted:
                    staged.fetch({plan.year: wanted[plan.year]})
                temperature[plan.places] = _year_means(staging, plan, rows, columns, weights, pool)
                held[plan.places] = True
                staging.evict(plan.year)
                progress.count(k + 1, len(plans))
    finally:
        shutil.rmtree(staging_root, ignore_errors=True)
    kept = np.flatnonzero(held)
    temperature = temperature[kept[0]:kept[-1] + 1]
    temperature = np.where(np.isnan(temperature), np.nan, (temperature - 273.15) * 1.8 + 32.0)
    filled, missing = _filled(temperature)
    _write(study, first_end + int(kept[0]) * _HOUR, names, filled, fingerprint, inputs, missing)
    return [verdict]


def load(study: SstStudy) -> TemperatureRecord | None:
    """Return the record's temperature the step wrote, or None when the study has none.

    Parameters
    ----------
    study : SstStudy
        The study.

    Returns
    -------
    TemperatureRecord or None
        The artifact, checked against its recorded arrays digest; None when it is not written.

    Raises
    ------
    ValueError
        If the arrays do not match the digest the description records.
    """
    arrays, description = artifact_paths(study)
    if not (arrays.exists() and description.exists()):
        return None
    document = json.loads(description.read_text("utf-8"))
    data = arrays.read_bytes()
    if hashlib.sha256(data).hexdigest() != document["arrays_sha256"]:
        raise ValueError(f"{arrays.name} does not match the digest {description.name} records; rerun the temperature_record step.")
    with np.load(arrays) as values:
        names = tuple(str(n) for n in values["names"])
        return TemperatureRecord(values["first_end"][()], names, np.array(values["temperature_f"]), document["fingerprint"],
                                 tuple(int(document["missing_hours"][n]) for n in names))
