"""One pass over the AORC archive for a study's stack and its POT record: every chunk read once and decompressed once.

The stack (``stack.py``) and the POT record read the same store time chunks: the stack the 1-km cell nearest each catalog cell's
centre, the record the cells of the study's sampling map (``day_cube``, ``hour_pass``). At Duwamish the record's 17 tiles are 17 of the
stack's 31. ``walk`` reads the stores' time chunks in order, reads each tile once and decompresses it once into its thread's buffer, and
gathers every reader's cells from that one buffer; the tiles of the next ``AHEAD`` time chunks are in flight while the current one is
reduced. A study with a chunk cache reads it first and fetches from the public store only a stack tile the cache does not hold; the
record's tiles must be cached, as the extractor requires (``StormExtractor``). A study without a cache streams the stack from the store.

The record is written from the gathered hours exactly as ``day_cube.day_totals`` and ``hour_pass`` wrote it from the extractor's spans:
every 144-hour span from 1979-02-01 T00 (stamps ``S + 1 h`` to ``S + 144 h``), a stamp read from the lowest store year that holds it,
screened by the study's ``qaqc`` rules (``SstStudy.qaqc``, the defaults without one), summed by day into ``day_counts.npy`` with ``day_flags.csv`` and ``day_counts.json``, and written into
``hourly/record.zst`` with its index and manifest. ``hourly/record_screen.json`` keeps the flags the hourly pass reports. The screening
reads each hour alone and the sums are integers, so the files are those of the extractor's spans, bit for bit.
"""

from __future__ import annotations

import csv
import json
import threading
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import numpy as np

from stochastics.study.sst_steps.common import NO_PROGRESS
from stochastics.study.sst_steps.pot_stamps import holding_lock
from stochastics.study.sst_study import SstStudy

__all__ = ["AHEAD", "RECORD_FILES", "RecordBuilder", "YearMeta", "record_digest", "run", "walk"]

AHEAD = 8
"""Time chunks whose tiles are read ahead of the one being reduced."""

WORKERS = 32
"""Threads that read and decompress tiles."""

_HOUR = np.timedelta64(3600, "s")
_THREAD = threading.local()


@dataclass(frozen=True)
class YearMeta:
    """One store year as a reader needs it.

    Parameters
    ----------
    document : bytes
        The ``.zmetadata`` bytes.
    spec : object
        The precipitation array's description.
    stamps : numpy.ndarray
        The steps' stamps (``datetime64[s]``).
    """

    document: bytes
    spec: object
    stamps: np.ndarray


class CacheFirst:
    """Read objects from the chunk cache and, where a stack tile is not cached, from the public store.

    Parameters
    ----------
    cache : stochastics.gridded.cache.ChunkCache
        The cache.
    network : object or None
        The store's object source; None reads the cache alone.
    """

    def __init__(self, cache, network=None) -> None:
        self.cache, self.network = cache, network

    def get(self, year: int, key: str, required: bool = False) -> bytes | None:
        """Return an object's bytes, None for a chunk the store lacks; a required object must be cached."""
        from stochastics.gridded.stamps import MissingChunkError

        try:
            return self.cache.read_object(year, key)
        except (KeyError, ValueError, OSError) as error:
            if required or self.network is None:
                if isinstance(error, KeyError):
                    raise MissingChunkError(f"{year:04d}.zarr/{key} is neither cached nor recorded absent; fetch it first.") from None
                raise
            return self.network.get(year, key).data

    def refetch(self, year: int, key: str) -> bytes | None:
        """Return an object's bytes from the public store, for a cached stack tile that does not decode; None without a store.

        Parameters
        ----------
        year : int
            The store year.
        key : str
            The object's key.

        Returns
        -------
        bytes or None
            The store's bytes, or None when this source reads the cache alone.
        """
        return None if self.network is None else self.network.get(year, key).data


class Network:
    """Read objects from the public store alone."""

    def __init__(self, source) -> None:
        self.source = source

    def get(self, year: int, key: str, required: bool = False) -> bytes | None:
        """Return an object's bytes, None for a chunk the store lacks."""
        return self.source.get(year, key).data

    def refetch(self, year: int, key: str) -> bytes | None:
        """Return nothing: the store's bytes were the ones read, so there is nothing else to fetch."""
        return None


def read_tile(source, year: int, spec, t: int, tile: tuple[int, int], stack_cells, record_cells, steps: int) -> tuple[np.ndarray | None, np.ndarray | None, int]:
    """Read one tile of one time chunk once and gather each reader's cells from it.

    ``stack_cells`` is ``(rows, columns)`` within the tile, ``record_cells`` the sampled cells' offsets in one step of the tile; either may
    be None. Returns the stack's counts ``(steps, cells)`` with -1 missing, the record's raw counts ``(steps, cells)``, and the bytes read;
    the counts are None where the store lacks the chunk. Both are copies (gathered by index), never views of the thread's buffer, which
    the next tile overwrites. A cached stack tile that does not decode is read again from the public store; a record tile must decode
    from the cache, so its error stops the run.
    """
    import zstandard
    from stochastics.gridded.conventions import FILL_VALUE
    from stochastics.gridded.decode import decode_chunk_into

    key = spec.chunk_key((t, tile[0], tile[1]))
    data = source.get(year, key, required=record_cells is not None)
    if data is None:
        return None, None, 0
    size = int(np.prod(spec.chunks))
    buffer = getattr(_THREAD, "buffer", None)
    if buffer is None or buffer.size != size or buffer.dtype != np.dtype(spec.dtype):
        buffer = _THREAD.buffer = np.empty(size, dtype=spec.dtype)
        _THREAD.decompressor = zstandard.ZstdDecompressor()
    try:
        chunk = decode_chunk_into(data, spec, buffer, _THREAD.decompressor)
    except (zstandard.ZstdError, ValueError):
        again = None if record_cells is not None else getattr(source, "refetch", lambda year, key: None)(year, key)
        if again is None:
            raise
        data = again
        chunk = decode_chunk_into(data, spec, buffer, _THREAD.decompressor)
    stack_values = record_values = None
    if stack_cells is not None:
        stack_values = chunk[:steps, stack_cells[0], stack_cells[1]]
        stack_values[stack_values == FILL_VALUE] = -1
    if record_cells is not None:
        record_values = chunk.reshape(spec.chunks[0], -1)[:steps][:, record_cells]
    return stack_values, record_values, len(data)


class RecordSpans:
    """Collect the sampled cells' raw counts stamp by stamp, in order, and hand each whole 144-hour span to the record.

    The record's hour ``h`` is stamp ``FIRST_DAY T00 + (h + 1) h``. A stamp already given by a lower store year is skipped; a stamp no
    store gives raises, as the extractor does.
    """

    def __init__(self, extractor, builder: RecordBuilder) -> None:
        from stochastics.gridded.conventions import FILL_VALUE

        from stochastics.study.sst_steps.day_cube import CHUNK_DAYS, FIRST_DAY, HOURS_PER_DAY

        self.extractor, self.builder = extractor, builder
        self.first = np.datetime64(f"{FIRST_DAY}T00", "s")
        self.hours = builder.record_days * HOURS_PER_DAY
        self.span = CHUNK_DAYS * HOURS_PER_DAY
        self.fill = FILL_VALUE
        self.buffer = np.full((self.span, extractor.sampled_cells + 1), FILL_VALUE, dtype=np.int16)
        self.next = 0

    def add(self, stamps: np.ndarray, counts: np.ndarray) -> None:
        """Take the raw counts ``(steps, sampled cells)`` of consecutive stamps."""
        hour = ((stamps - self.first) // _HOUR - 1).astype(np.int64)
        keep = (hour >= self.next) & (hour < self.hours)
        if not keep.any():
            return
        hour, counts = hour[keep], counts[keep]
        if hour[0] != self.next:
            raise ValueError(f"No present store holds stamp {self.first + (self.next + 1) * _HOUR}, which the record reads.")
        done = 0
        while done < hour.size:
            at = int(hour[done]) % self.span
            take = min(self.span - at, hour.size - done)
            self.buffer[at:at + take, :-1] = counts[done:done + take]
            done += take
            self.next += take
            if self.next % self.span == 0:
                self._emit(self.span)

    def finish(self) -> None:
        """Hand over the last span; every hour of the record must have come."""
        if self.next < self.hours:
            raise ValueError(f"No present store holds stamp {self.first + (self.next + 1) * _HOUR}, which the record reads.")
        if self.next % self.span:
            self._emit(self.next % self.span)
        self.builder.finish()

    def _emit(self, hours: int) -> None:
        day0 = (self.next - hours) // 24
        self.builder.take(day0, self.extractor.to_grid(self.buffer[:hours]))
        self.buffer.fill(self.fill)


class RecordBuilder:
    """Screen the record's spans and write the daily totals, their flags, and the hourly record.

    Parameters
    ----------
    study : SstStudy
        The study, with ``sampling_map`` and ``pot_dir``.
    sampling : stochastics.gridded.mirror.extract.SamplingMap
        The study's sampling map.
    """

    def __init__(self, study: SstStudy, sampling) -> None:
        from stochastics.study.sst_steps.day_cube import FIRST_DAY, LAST_DAY
        from stochastics.study.sst_steps.hour_pass import RECORD_DAYS, RecordWriter
        from stochastics.study.sst_steps.pot_stamps import qaqc_settings

        self.out = study.pot_dir
        self.hourly = self.out / "hourly"
        self.out.mkdir(parents=True, exist_ok=True)
        self.sampling = sampling
        self.shape = tuple(sampling.shape)
        self.first = np.datetime64(f"{FIRST_DAY}T00", "s")
        self.day_days = int((np.datetime64(LAST_DAY, "D") - np.datetime64(FIRST_DAY, "D")).astype(int)) + 1
        self.record_days = RECORD_DAYS
        self.settings = qaqc_settings(study)
        self.sampled = sampling.source_index >= 0
        self.day_path, self.flags_path = self.out / "day_counts.npy", self.out / "day_flags.csv"
        self.temporary = self.day_path.with_suffix(".tmp.npy")
        self.store = np.lib.format.open_memmap(self.temporary, "w+", np.uint16, (self.day_days, *self.shape))
        self.writer = RecordWriter(self.hourly, self.shape)
        self.day_flags: list = []
        self.day_missing = self.day_corrected = 0
        self.record_missing = self.record_corrected = self.record_flagged = 0

    def take(self, day0: int, counts: np.ndarray) -> None:
        """Screen one span of whole days of raw grid counts and write it.

        Parameters
        ----------
        day0 : int
            The span's first day, counted from the record's first.
        counts : numpy.ndarray
            The span's raw hourly counts on the sampling map's grid.

        Raises
        ------
        ValueError
            If a day's total does not fit 16 bits.
        """
        from stochastics.study.sst_steps.day_cube import HOURS_PER_DAY, screen_counts

        start = self.first + np.timedelta64(day0 * 86400, "s")
        hourly, records, missing = screen_counts(counts, start, self.settings, self.sampled)
        span = hourly.shape[0] // HOURS_PER_DAY
        upto = min(span, self.day_days - day0)
        if upto > 0:
            totals = hourly[:upto * HOURS_PER_DAY].reshape(upto, HOURS_PER_DAY, *self.shape).sum(axis=1)
            if totals.max(initial=0) > np.iinfo(np.uint16).max:
                raise ValueError(f"A day's total in the span starting {start} does not fit 16 bits.")
            self.store[day0:day0 + upto] = totals
            self.day_missing += int(missing[:upto * HOURS_PER_DAY].sum())
            cutoff = str(start + np.timedelta64(upto * 86400, "s"))[:10]
            for record in records:
                if record[0] < cutoff:
                    self.day_flags.append(record)
                    self.day_corrected += record[6] != record[5]
        self.writer.write(hourly)
        self.record_missing += int(missing.sum())
        self.record_corrected += sum(record[6] != record[5] for record in records)
        self.record_flagged += len(records)

    def finish(self) -> None:
        """Write the daily totals, their flags and report, and close the hourly record."""
        from stochastics.study.sst_steps.day_cube import FIRST_DAY, FLAG_COLUMNS, LAST_DAY

        self.store.flush()
        del self.store
        self.temporary.replace(self.day_path)
        with self.flags_path.open("w", encoding="utf-8", newline="\n") as handle:
            writer = csv.writer(handle, lineterminator="\n")
            writer.writerow(FLAG_COLUMNS)
            writer.writerows(self.day_flags)
        report = {"days": self.day_days, "missing_cell_hours": self.day_missing, "flagged_cell_hours": len(self.day_flags),
                  "corrected_cell_hours": self.day_corrected, "first_day": FIRST_DAY, "last_day": LAST_DAY, "sampling_map": self.sampling.fingerprint}
        (self.out / "day_counts.json").write_text(json.dumps(report, indent=1, sort_keys=True) + "\n", "utf-8", newline="\n")
        self.writer.close({"sampling_map": self.sampling.fingerprint, "missing_cell_hours": self.record_missing,
                           "corrected_cell_hours": self.record_corrected})
        screen = {"days": self.record_days, "missing_cell_hours": self.record_missing, "corrected_cell_hours": self.record_corrected,
                  "flagged_cell_hours": self.record_flagged}
        (self.hourly / "record_screen.json").write_text(json.dumps(screen, indent=1, sort_keys=True) + "\n", "utf-8", newline="\n")

    def abort(self) -> None:
        """Close and remove the files of a record that stopped part way."""
        store = getattr(self, "store", None)
        if store is not None:
            del self.store, store
            self.temporary.unlink(missing_ok=True)
        self.writer.abort()


def record_plan(extractor) -> dict[int, set[int]]:
    """Return the time chunks of each present store that the record reads, a stamp from the lowest store year that holds it."""
    from stochastics.study.sst_steps.day_cube import FIRST_DAY
    from stochastics.study.sst_steps.hour_pass import RECORD_DAYS

    first, hours = np.datetime64(f"{FIRST_DAY}T00", "s"), RECORD_DAYS * 24
    plan, covered = {}, 0
    for store in extractor.stores:
        hour = (store.times - first) // _HOUR - 1
        wanted = np.flatnonzero((hour >= covered) & (hour < hours))
        if wanted.size:
            plan[store.year] = set((wanted // store.spec.chunks[0]).tolist())
            covered = max(covered, int(hour[wanted[-1]]) + 1)
    return plan


def uncached_chunk(cache, extractor, plan: dict[int, set[int]]) -> str | None:
    """Return the first record chunk the cache neither holds nor records absent, or None."""
    for store in extractor.stores:
        if store.year not in plan:
            continue
        held = cache.cached_keys(store.year)
        tiles = [(row, column) for row, column, _, _ in extractor.sampled_tiles(store.spec)]
        for t in sorted(plan[store.year]):
            for row, column in tiles:
                key = store.spec.chunk_key((t, row, column))
                if key not in held and not cache.is_absent(store.year, key):
                    return f"{store.year:04d}.zarr/{key}"
    return None


RECORD_FILES = ("day_counts.npy", "day_counts.json", "day_flags.csv", "hourly/record.zst", "hourly/record_index.npy", "hourly/record.json",
                "hourly/record_screen.json")
"""The POT record's files, under ``study.pot_dir``."""


def record_digest(study: SstStudy) -> tuple[str, dict, bool]:
    """Return the digest of a study's POT record inputs, the inputs, and whether the written record is current.

    Parameters
    ----------
    study : SstStudy
        The study.

    Returns
    -------
    tuple
        The digest, the inputs (``pot_stamps.record_inputs``) and True when the record's files exist under that digest.
    """
    from stochastics.study.sst_steps import pot_stamps

    inputs = pot_stamps.record_inputs(study)
    value = pot_stamps.digest(inputs)
    return value, inputs, pot_stamps.current(study, "record", value, [study.pot_dir / name for name in RECORD_FILES])


def walk(source, metas: dict[int, YearMeta], plan: list[tuple[int, int]], stack_tiles: dict | None, stack_take, record_tiles, record_take,
         pool: ThreadPoolExecutor, ahead: int = AHEAD) -> None:
    """Read the planned time chunks in order, each tile once, and hand each reader its cells.

    Parameters
    ----------
    source : CacheFirst or Network
        Where the objects come from.
    metas : dict
        ``YearMeta`` of every year in the plan.
    plan : list of (int, int, bool, bool)
        The time chunks, in order: year, chunk, whether the stack reads it, whether the record reads it.
    stack_tiles : dict or None
        The stack's tiles: ``(chunk row, chunk column) -> (members, rows, columns)``.
    stack_take : callable
        ``stack_take(year, t, block, ends, size)`` with the chunk's counts ``(steps, cells)`` (-1 missing), the steps' ends and the bytes read.
    record_tiles : callable or None
        ``record_tiles(spec)``: the record's tiles as ``StormExtractor.sampled_tiles`` gives them.
    record_take : callable
        ``record_take(stamps, counts)`` with the chunk's raw sampled counts ``(steps, sampled cells)``.
    pool : concurrent.futures.ThreadPoolExecutor
        The readers.
    ahead : int
        Time chunks in flight.
    """
    from stochastics.gridded.conventions import FILL_VALUE

    order = iter(plan)
    queue: deque = deque()
    sampled = None

    def top_up() -> None:
        while len(queue) < ahead:
            item = next(order, None)
            if item is None:
                return
            year, t, for_stack, for_record = item
            spec, stamps = metas[year].spec, metas[year].stamps
            steps = min(spec.chunks[0], stamps.size - t * spec.chunks[0])
            wanted: dict[tuple[int, int], list] = {}
            if for_stack:
                for tile, (members, rows, columns) in stack_tiles.items():
                    wanted.setdefault(tile, [None, None, None])[0:2] = [members, (rows, columns)]
            if for_record:
                for row, column, positions, offsets in record_tiles(spec):
                    wanted.setdefault((row, column), [None, None, None])[2] = (positions, offsets)
            queue.append((year, t, steps, for_stack, for_record,
                          [(entry, pool.submit(read_tile, source, year, spec, t, tile, entry[1], None if entry[2] is None else entry[2][1], steps))
                           for tile, entry in wanted.items()]))

    try:
        top_up()
        while queue:
            year, t, steps, for_stack, for_record, reads = queue.popleft()
            stamps = metas[year].stamps[t * metas[year].spec.chunks[0]:][:steps]
            block = np.full((steps, stack_take.cells), -1, dtype=np.int16) if for_stack else None
            if for_record:
                if sampled is None or sampled.shape[0] != steps:
                    sampled = np.empty((steps, record_take.cells), dtype=np.int16)
                sampled.fill(FILL_VALUE)
            size = 0
            for (members, _, record), future in reads:
                stack_values, record_values, read = future.result()
                if members is not None:
                    size += read
                    if stack_values is not None:
                        block[:, members] = stack_values
                if record is not None and record_values is not None:
                    sampled[:, record[0]] = record_values
            top_up()
            if for_stack:
                stack_take(year, t, block, stamps + _HOUR, size)
            if for_record:
                record_take(stamps, sampled)
    finally:
        for *_, reads in queue:
            for _, future in reads:
                future.cancel()


@holding_lock
def run(study: SstStudy, progress=NO_PROGRESS, *, stack: bool = True, record: bool = True, workers: int = WORKERS, ahead: int = AHEAD,
        years: tuple[int, int] | None = None) -> dict:
    """Build what is missing of a study's stack and POT record in one read of the archive.

    Parameters
    ----------
    study : SstStudy
        The study.
    progress : Progress, optional
        Counts the time chunks.
    stack : bool, default True
        Whether to build the stack's missing years.
    record : bool, default True
        Whether to build the POT record when its stamp is not current; it needs the study's chunk cache and sampling map.
    workers : int, optional
        Threads that read and decompress tiles.
    ahead : int, optional
        Time chunks in flight.
    years : tuple of int, optional
        The stack's first and last years. Default the study's.

    Returns
    -------
    dict
        What was read: the time chunks, the stack's and the record's.
    """
    from stochastics.gridded.aorc import decode_time, parse_consolidated_metadata
    from stochastics.gridded.fetch import KeptAliveObjectSource

    from stochastics.study.sst_steps import pot_stamps
    from stochastics.study.sst_steps import stack as stack_module

    first, last = years or study.years
    record = record and study.aorc_cache is not None and study.sampling_map is not None
    if record:
        record_value, record_inputs, built = record_digest(study)
        record = not built
    stack = stack and stack_module.has_missing_years(study, first, last)
    if not stack and not record:
        return {"chunks": 0, "stack": 0, "record": 0}
    network = KeptAliveObjectSource(timeout=60.0, retries=8)
    cache = None
    if study.aorc_cache is not None:
        from stochastics.gridded.cache import ChunkCache

        cache = ChunkCache(study.aorc_cache)
    with ThreadPoolExecutor(workers) as pool:
        builder = None
        snapshot = cache.read_snapshot() if cache is not None else {}
        stack_years = list(range(first - 1, last + 1))
        cached_stack = cache is not None and all(snapshot.get(year) is not None for year in stack_years)
        if cached_stack or record:
            source = CacheFirst(cache, network)
        else:
            source = Network(network)

        def network_meta(year: int) -> YearMeta:
            document = network.get(year, ".zmetadata").data
            metadata = parse_consolidated_metadata(document)
            stamps = decode_time(stack_module.coordinate(network, year, metadata, "time"), metadata.arrays["time"].attributes)
            return YearMeta(document, metadata.arrays["APCP_surface"], stamps)

        def cache_meta(year: int) -> YearMeta:
            from stochastics.gridded.stamps import read_store_coordinates

            try:
                coordinates = read_store_coordinates(cache, year)
                return YearMeta(cache.read_object(year, ".zmetadata"), coordinates.metadata.arrays["APCP_surface"], coordinates.time)
            except (LookupError, OSError, ValueError):
                return network_meta(year)

        metas: dict[int, YearMeta] = {}
        if stack:
            axes = None
            if cached_stack:
                from stochastics.gridded.stamps import read_store_coordinates

                try:
                    coordinates = read_store_coordinates(cache, first)
                    axes = coordinates.latitude, coordinates.longitude, coordinates.metadata.arrays["APCP_surface"].chunks
                except (LookupError, OSError, ValueError):
                    axes = None
            if axes is None:
                document = network.get(first, ".zmetadata").data
                metadata = parse_consolidated_metadata(document)
                lat_axis, lon_axis = pool.map(lambda name: stack_module.coordinate(network, first, metadata, name), ("latitude", "longitude"))
                axes = lat_axis, lon_axis, metadata.arrays["APCP_surface"].chunks
            builder = stack_module.StackBuilder(study, first, last, *axes, progress)
            planned = builder.years()
            metas.update(zip(planned, pool.map(cache_meta if cached_stack else network_meta, planned)))
        stack_chunks = {year: set(builder.chunks(year, metas[year].stamps, metas[year].spec.chunks[0])) for year in builder.years()} if builder else {}
        extractor = spans = None
        record_chunks: dict[int, set] = {}
        if record:
            from stochastics.gridded.mirror.extract import StormExtractor, read_sampling_map
            from stochastics.gridded.stamps import MissingChunkError

            sampling = read_sampling_map(study.sampling_map)
            extractor = StormExtractor(cache, sampling, duration_hours=sampling.band_count)
            record_chunks = record_plan(extractor)
            missing = uncached_chunk(cache, extractor, record_chunks)
            if not record_chunks:
                raise ValueError("No present store holds the POT record's stamps.")
            if missing is not None and not stack:
                raise MissingChunkError(f"{missing} is neither cached nor recorded absent; fetch it first.")
            if missing is not None:
                print(f"{missing}, which the POT record reads, is not cached, so this read builds the stack alone.", flush=True)
                extractor, record_chunks = None, {}
            else:
                for store in extractor.stores:
                    if store.year not in record_chunks:
                        continue
                    if store.year in metas and (not np.array_equal(metas[store.year].stamps, store.times)
                                                or tuple(metas[store.year].spec.chunks) != tuple(store.spec.chunks)):
                        raise ValueError(f"The {store.year} store's time axis or chunks differ between the store and the chunk cache.")
                    metas.setdefault(store.year, YearMeta(b"", store.spec, store.times))
                spans = RecordSpans(extractor, RecordBuilder(study, sampling))
        plan = [(year, t, t in stack_chunks.get(year, ()), t in record_chunks.get(year, ()))
                for year in sorted(set(stack_chunks) | set(record_chunks)) for t in sorted(stack_chunks.get(year, set()) | record_chunks.get(year, set()))]
        if not plan:
            return {"chunks": 0, "stack": 0, "record": 0}

        def stack_take(year, t, block, ends, size):
            builder.take(year, t, block, ends, size, metas[year].document)

        def record_take(stamps, counts):
            spans.add(stamps, counts)
            if builder is None:
                progress.count(spans.next, spans.hours)

        stack_take.cells = builder.cells if builder else 0
        record_take.cells = extractor.sampled_cells if extractor else 0
        if spans is not None:
            pot_stamps.clear(study, "record")
        try:
            walk(source, metas, plan, builder.tiles if builder else None, stack_take, extractor.sampled_tiles if extractor else None, record_take, pool,
                 ahead)
            if builder is not None:
                builder.close()
            if spans is not None:
                spans.finish()
        except BaseException:
            if spans is not None:
                spans.builder.abort()
            raise
        if spans is not None:
            pot_stamps.stamp(study, "record", record_value, record_inputs)
    return {"chunks": len(plan), "stack": sum(p[2] for p in plan), "record": sum(p[3] for p in plan)}
