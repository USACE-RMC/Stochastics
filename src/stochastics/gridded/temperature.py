"""Daily-mean AORC 2-m air temperature blocks of catalog storms, for version 2.0 catalog blobs.

A storm's temperature block covers its own real calendar days, from the calendar day holding the event window
start ``E = storm_date - antecedent_hours``: with ``B`` that day at 00:00, day ``d`` is the mean of the 24 hourly
temperatures stamped ``B + (24 d + 1) h`` through ``B + 24 (d + 1) h`` (the hours that start on calendar day
``B + d``, AORC values being stamped at the end of their hour), on the storm's 4-km footprint, sampled through the
precipitation's sampling map so the field transposes with its storm (contracts Section 9.8). The calendar-day
alignment is the ``CatalogStorm.WithTemperature`` convention: a model step takes the mean of the
real day it starts in.

``DailyTemperatureExtractor`` reads the hourly fields with
``stochastics.gridded.mirror.extract.TemperatureExtractor`` over the span that consecutive windows of the map's band
count cover (72 hours for a stormhub-compatible map; a final shorter remainder is read from a window that
ends at the last hour needed), in runs of one time chunk each, so each chunk is read and decompressed once
and the objects read are the windows'; it sums each cell's hours in time order from 0.0 in binary64 and divides
by 24, then rounds to binary32. A day with a missing hour in a cell is NaN there. The window holds
``days`` days, or fewer when the archive ends inside it (the "up to" of the window length); a window
that starts before the archive's first stamp is refused.

With ``gap_fill=TEMPERATURE_GAP_FILL`` (``"hour-day-cell"``) the block holds no NaN (``fill_daily_gaps``): a day with all
24 hours is the mean above, bit for bit; a day missing one hour is the mean of its 23 hours; a day missing more is linear
in time between the cell's nearest filled days; and a cell with no filled day in the block takes the nearest cell with a
value that day, which also fills the cells the archive never covers.
"""

from __future__ import annotations

import datetime as _datetime
import os
from collections.abc import Callable, Iterable, Iterator, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from stochastics.gridded.cache import ChunkCache
from stochastics.gridded.mirror.extract import SamplingMap, TemperatureExtractor

__all__ = ["DEFAULT_TEMPERATURE_DAYS", "DailyTemperature", "DailyTemperatureExtractor", "fill_daily_gaps"]

DEFAULT_TEMPERATURE_DAYS = 21
"""The default window length of a catalog's temperature blocks, in days."""

_HOUR = np.timedelta64(3600, "s")
_HOURS_PER_DAY = 24


def fill_daily_gaps(sums: np.ndarray, present: np.ndarray) -> np.ndarray:
    """Return the gap-filled daily means of a block from its sums of present hours (the ``"hour-day-cell"`` rule).

    In order: a cell-day with all 24 hours is ``float32(sum / 24)``, the unfilled mean bit for bit, and one with 23 hours
    ``float32(sum / 23)``; a cell-day with fewer is linear in time between the cell's nearest earlier and later
    cell-days with a value, ``float32(v0 + (v1 - v0) * ((d - d0) / (d1 - d0)))`` in binary64, or equal to the nearer one
    when only one side has a value; and a cell with no value on any day takes, each day, the value of the nearest cell
    (Euclidean grid distance, ``scipy.ndimage.distance_transform_edt``) that has one.

    Parameters
    ----------
    sums : numpy.ndarray
        Binary64 ``(days, rows, columns)`` sums of each cell-day's present hours, in time order from 0.0.
    present : numpy.ndarray
        Integer ``(days, rows, columns)`` counts of each cell-day's present hours, from 0 to 24.

    Returns
    -------
    numpy.ndarray
        The float32 ``(days, rows, columns)`` means, finite everywhere.

    Raises
    ------
    ValueError
        If the shapes differ or no cell of the block holds a value with 23 or 24 hours.
    """
    from scipy.ndimage import distance_transform_edt  # noqa: PLC0415 - only a filled block needs it

    if sums.shape != present.shape or sums.ndim != 3:
        raise ValueError(f"sums and present must share one (days, rows, columns) shape; got {sums.shape} and {present.shape}.")
    days = sums.shape[0]
    means = np.full(sums.shape, np.nan, dtype=np.float32)
    for hours in (_HOURS_PER_DAY, _HOURS_PER_DAY - 1):
        chosen = present == hours
        means[chosen] = (sums[chosen] / float(hours)).astype(np.float32)
    flat = means.reshape(days, -1)
    known = ~np.isnan(flat)
    if not known.any():
        raise ValueError("No cell-day of the block holds 23 or 24 hours; its temperature cannot be filled.")
    gaps = ~known & known.any(axis=0)
    if gaps.any():
        index = np.arange(days)[:, None]
        before = np.maximum.accumulate(np.where(known, index, -1), axis=0)
        after = np.minimum.accumulate(np.where(known, index, days)[::-1], axis=0)[::-1]
        day, cell = np.nonzero(gaps)
        first, last = before[day, cell], after[day, cell]
        earlier = flat[np.maximum(first, 0), cell].astype(np.float64)
        later = flat[np.minimum(last, days - 1), cell].astype(np.float64)
        with np.errstate(divide="ignore", invalid="ignore"):
            between = earlier + (later - earlier) * ((day - first) / (last - first))
        flat[day, cell] = np.where(first < 0, later, np.where(last >= days, earlier, between)).astype(np.float32)
    for field in means:
        missing = np.isnan(field)
        if missing.any():
            rows, columns = distance_transform_edt(missing, return_distances=False, return_indices=True)
            field[missing] = field[rows[missing], columns[missing]]
    return means


def _hour(value: object, name: str) -> np.datetime64:
    """Return a naive whole hour as ``datetime64[s]``, or raise ValueError naming it."""
    if isinstance(value, _datetime.datetime) and value.tzinfo is not None:
        raise ValueError(f"{name} must be a naive UTC time; got {value!r}.")
    try:
        moment = np.datetime64(value, "s")
    except (TypeError, ValueError):
        raise ValueError(f"{name} must be a time; got {value!r}.") from None
    if np.isnat(moment) or int(moment.astype(np.int64)) % 3600:
        raise ValueError(f"{name} must be a whole hour; got {value!r}.")
    return moment


@dataclass(frozen=True, eq=False)
class DailyTemperature:
    """One storm's daily-mean temperature block.

    Parameters
    ----------
    start : numpy.datetime64
        The block start ``B``, 00:00 of the calendar day holding the event window start.
    kelvin : numpy.ndarray
        Read-only float32 ``(days, rows, columns)`` daily means in kelvin, NaN where an hour is missing (unless filled).
    missing_values : int
        The number of NaN values in ``kelvin``.
    filled_values : int, default 0
        The number of values ``fill_daily_gaps`` filled: the cell-days missing an hour.
    """

    start: np.datetime64
    kelvin: np.ndarray
    missing_values: int
    filled_values: int = 0

    @property
    def days(self) -> int:
        """The number of days the block holds."""
        return int(self.kelvin.shape[0])


class DailyTemperatureExtractor:
    """Compute the daily-mean temperature blocks of storms from cached AORC chunks.

    Parameters
    ----------
    cache : stochastics.gridded.cache.ChunkCache
        Cache holding the stores' metadata and the temperature chunks the windows read.
    sampling_map : stochastics.gridded.mirror.extract.SamplingMap
        The sampling map the storms' precipitation was extracted with.
    days : int, default 21
        The window length in days, at least 1.
    antecedent_hours : int, default 0
        Hours from the event window start to the storm date, not negative: the storm-transposition
        driver's ``AntecedentOffsetHours`` the catalog serves.
    workers : int, default 1
        Threads that read the chunks of one hourly window.
    gap_fill : {None, "hour-day-cell"}, default None
        None leaves a cell-day with a missing hour NaN; ``stochastics.catalog.blob.TEMPERATURE_GAP_FILL``
        fills every block with ``fill_daily_gaps`` and is recorded in the blob's layout.

    Raises
    ------
    ValueError
        If a count is out of range, ``gap_fill`` is unknown, or ``TemperatureExtractor`` refuses the cache or the map.
    """

    def __init__(self, cache: ChunkCache, sampling_map: SamplingMap, *, days: int = DEFAULT_TEMPERATURE_DAYS,
                 antecedent_hours: int = 0, workers: int = 1, gap_fill: str | None = None) -> None:
        from stochastics.catalog.blob import TEMPERATURE_GAP_FILL  # noqa: PLC0415 - blob imports the archive package

        for name, value, minimum in (("days", days, 1), ("antecedent_hours", antecedent_hours, 0)):
            if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < minimum:
                raise ValueError(f"{name} must be an integer of at least {minimum}; got {value!r}.")
        if gap_fill not in (None, TEMPERATURE_GAP_FILL):
            raise ValueError(f"gap_fill must be None or {TEMPERATURE_GAP_FILL!r}; got {gap_fill!r}.")
        self._gap_fill = gap_fill
        self._days = int(days)
        self._antecedent = int(antecedent_hours)
        self._cache = cache
        self._band = int(sampling_map.band_count)
        self._extractor = TemperatureExtractor(cache, sampling_map, duration_hours=self._band, workers=workers)
        self._first, self._last = self._extractor.stamp_range()

    def __enter__(self) -> DailyTemperatureExtractor:
        """Reuse one worker pool until context exit.

        Returns
        -------
        DailyTemperatureExtractor
            This extractor.
        """
        self._extractor.__enter__()
        return self

    def __exit__(self, *exc: Any) -> None:
        """Release the worker pool."""
        self._extractor.__exit__(*exc)

    @property
    def days(self) -> int:
        """The configured window length in days."""
        return self._days

    @property
    def antecedent_hours(self) -> int:
        """Hours from the event window start to the storm date."""
        return self._antecedent

    @property
    def gap_fill(self) -> str | None:
        """The gap-fill rule of the blocks, or None when a cell-day with a missing hour stays NaN."""
        return self._gap_fill

    def window(self, storm_date: object) -> tuple[np.datetime64, int]:
        """Return the start ``B`` of a storm's temperature block (00:00 of the day holding ``E``) and its days.

        Parameters
        ----------
        storm_date : numpy.datetime64 or datetime.datetime or str
            The storm date, a naive whole hour (the start of its precipitation block).

        Returns
        -------
        tuple of (numpy.datetime64, int)
            ``B`` and ``min(days, floor(hours available after B / 24))``.

        Raises
        ------
        ValueError
            If the block starts before the archive's first stamp or the archive holds no whole day after ``B``.
        """
        window = _hour(storm_date, "storm_date") - self._antecedent * _HOUR
        start = window.astype("datetime64[D]").astype("datetime64[s]")
        if start + _HOUR < self._first:
            raise ValueError(f"The temperature window of storm {storm_date} starts at {start}, before the archive's "
                             f"first stamp {self._first}.")
        available = int((self._last - start) // _HOUR)
        days = min(self._days, available // _HOURS_PER_DAY)
        if days < 1:
            raise ValueError(f"The archive ends at {self._last}, less than one day after the temperature window start "
                             f"{start} of storm {storm_date}.")
        return start, days

    def _reads(self, start: np.datetime64, hours: int) -> list[tuple[np.datetime64, int, int]]:
        """Return the hourly windows to read: ``(window start, first hour used, first hour of E it supplies)``."""
        band = self._band
        reads = []
        covered = 0
        while covered + band <= hours:
            reads.append((start + covered * _HOUR, 0, covered))
            covered += band
        if covered < hours:
            # The remainder reads one more band-long window: from the first uncovered hour when the archive
            # holds the whole band, otherwise the band that ends at the archive's last stamp.
            shift = covered
            if start + (shift + band) * _HOUR > self._last:
                shift = int((self._last - start) // _HOUR) - band
            reads.append((start + shift * _HOUR, covered - shift, covered))
        return reads

    def required_chunks(self, storm_dates: Iterable[object]) -> dict[int, list[str]]:
        """Return the temperature chunk keys the windows of some storms read, by store year.

        Parameters
        ----------
        storm_dates : iterable
            The storm dates.

        Returns
        -------
        dict of int to list of str
            Sorted unique chunk keys per store year.
        """
        starts = []
        for storm_date in storm_dates:
            start, days = self.window(storm_date)
            starts.extend(window for window, _, _ in self._reads(start, days * _HOURS_PER_DAY))
        return self._extractor.required_chunks(starts)

    def extract(self, storm_date: object) -> DailyTemperature:
        """Compute one storm's daily-mean temperature block.

        Parameters
        ----------
        storm_date : numpy.datetime64 or datetime.datetime or str
            The storm date, a naive whole hour.

        Returns
        -------
        DailyTemperature
            The block on the sampling map's cells, ``(days, rows, columns)``.

        Raises
        ------
        ValueError
            If ``window`` refuses the storm or a stamp is held by no present store.
        stochastics.gridded.stamps.MissingChunkError
            If a chunk the windows read is neither cached nor recorded absent.
        """
        start, days = self.window(storm_date)
        hours = days * _HOURS_PER_DAY
        # The span the windows of ``_reads`` cover, read in runs of one time chunk each, so every chunk is read once and the
        # objects read are the windows' (``required_chunks``); each hour of the block is added once, in time order.
        offsets = [int((window - start) // _HOUR) for window, _, _ in self._reads(start, hours)]
        sums = np.zeros((days, *self._extractor.sampling_map.shape), dtype=np.float64)
        flat = sums.reshape(days, -1)
        present = None if self._gap_fill is None else np.zeros(flat.shape, dtype=np.int16)
        for first, kelvin in self._extractor._kelvin_runs(start, min(offsets), max(offsets) + self._band):
            for step in range(max(0, -first), min(kelvin.shape[0], hours - first)):
                day = (first + step) // _HOURS_PER_DAY
                if present is None:
                    flat[day] += kelvin[step]
                else:  # a missing hour adds 0.0 and is not counted; a complete day sums exactly as above
                    held = ~np.isnan(kelvin[step])
                    flat[day] += np.where(held, kelvin[step], 0.0)
                    present[day] += held
        if present is None:
            means = (sums / float(_HOURS_PER_DAY)).astype(np.float32)
            filled = 0
        else:
            means = fill_daily_gaps(sums, present.reshape(sums.shape))
            filled = int(np.count_nonzero(present != _HOURS_PER_DAY))
        means.setflags(write=False)
        return DailyTemperature(start=start, kelvin=means, missing_values=int(np.count_nonzero(np.isnan(means))),
                                filled_values=filled)

    def planned_entries(self, storm_dates: Iterable[object]) -> frozenset[tuple[int, str, str]]:
        """Return every cache object the blocks of some storms read, before any is extracted.

        The stores' metadata and coordinates this extractor read when it was built, and every chunk the windows read
        (``required_chunks``) with its digest, or ``absent`` for a chunk recorded absent: the entries ``input_entries``
        returns once the blocks are extracted.

        Parameters
        ----------
        storm_dates : iterable
            The storm dates.

        Returns
        -------
        frozenset of tuple of (int, str, str)
            ``(year, key, sha256 or "absent")`` per object.

        Raises
        ------
        stochastics.gridded.stamps.MissingChunkError
            If a chunk the windows read is neither cached nor recorded absent.
        """
        from stochastics.gridded.stamps import MissingChunkError  # noqa: PLC0415 - only the planning reads it

        entries = set(self._extractor.input_entries())
        for year, keys in self.required_chunks(storm_dates).items():
            for key in keys:
                if self._cache.is_absent(year, key):
                    entries.add((year, key, "absent"))
                elif self._cache.is_cached(year, key):
                    entries.add((year, key, self._cache.object_record(year, key).sha256))
                else:
                    raise MissingChunkError(f"{year:04d}.zarr/{key} is neither cached nor recorded absent; fetch it first.")
        return frozenset(entries)

    def stream(self, storm_dates: Sequence[object]) -> tuple[Any, Iterator[np.ndarray]]:
        """Return the temperature layout of some storms and a stream of their blocks, for ``write_blob_stream``.

        The layout's day counts come from ``window`` and its inputs fingerprint from ``planned_entries``, so a
        blob's header is known before its first block is extracted; each block is extracted when the writer takes it,
        so memory holds one. When the stream ends it checks that the extraction read exactly the planned objects.

        Parameters
        ----------
        storm_dates : sequence
            The storm dates, in catalog order.

        Returns
        -------
        tuple
            The ``stochastics.catalog.blob.TemperatureLayout`` and an iterator of read-only float32
            ``(days, rows, columns)`` kelvin blocks in the order of ``storm_dates``.

        Raises
        ------
        RuntimeError
            When the stream ends, if the extraction read other objects than the plan.
        """
        from stochastics.gridded.cache import inputs_fingerprint  # noqa: PLC0415 - the cache module's recipe
        from stochastics.catalog.blob import TemperatureLayout  # noqa: PLC0415 - blob imports the archive package

        dates = list(storm_dates)
        planned = self.planned_entries(dates)
        layout = TemperatureLayout(self._antecedent, self._days, tuple(self.window(date)[1] for date in dates),
                                   inputs_fingerprint=inputs_fingerprint(planned), gap_fill=self._gap_fill)

        def blocks() -> Iterator[np.ndarray]:
            for date in dates:
                yield self.extract(date).kelvin
            if self.input_entries() != planned:
                raise RuntimeError("The temperature extraction read other cache objects than its plan, so the layout's "
                                   "inputs fingerprint does not name them.")

        return layout, blocks()

    def staged(self, storm_dates: Sequence[object], path: str | os.PathLike[str], *,
               fetch: Callable[[int, list[str]], None] | None = None,
               drop: Callable[[int], None] | None = None) -> tuple[Any, Iterator[np.ndarray]]:
        """Extract every storm's block once to a compressed staging file and return the layout and a stream of the staged blocks.

        For a catalog whose temperature chunks do not fit on disk at once: the storms are taken in the order given, a
        store year's chunks are fetched (``fetch(year, keys)``, the sorted keys every listed storm reads in that year)
        just before the first block that reads them and dropped (``drop(year)``) just after the last, so the disk holds
        the chunks of the years in flight and the staged blocks, zstd-compressed. The layout and the blocks equal
        ``stream``'s bit for bit: the inputs fingerprint is built from the objects the extraction read.

        Parameters
        ----------
        storm_dates : sequence
            The storm dates, in catalog order; time order keeps the years in flight few.
        path : str or os.PathLike
            The staging file, overwritten; the caller removes it once the blocks are written.
        fetch : callable, optional
            Called with a store year and its keys before the first block that reads them. Default None: the chunks are cached.
        drop : callable, optional
            Called with a store year after the last block that reads it. Default None: nothing is dropped.

        Returns
        -------
        tuple
            The ``stochastics.catalog.blob.TemperatureLayout`` and an iterator of read-only float32
            ``(days, rows, columns)`` kelvin blocks in the order of ``storm_dates``, read back from ``path``.
        """
        import zstandard  # noqa: PLC0415 - only staging compresses

        from stochastics.gridded.cache import inputs_fingerprint  # noqa: PLC0415 - the cache module's recipe
        from stochastics.catalog.blob import TemperatureLayout  # noqa: PLC0415 - blob imports the archive package

        dates = list(storm_dates)
        plans = [self.required_chunks([date]) for date in dates]
        last: dict[int, int] = {}
        wanted: dict[int, set[str]] = {}
        for index, plan in enumerate(plans):
            for year, keys in plan.items():
                last[year] = index
                wanted.setdefault(year, set()).update(keys)
        fetched: set[int] = set()
        records: list[tuple[int, int, tuple[int, ...]]] = []
        compressor = zstandard.ZstdCompressor(level=3)
        with open(path, "wb") as out:
            for index, date in enumerate(dates):
                for year in sorted(plans[index]):
                    if year not in fetched:
                        if fetch is not None:
                            fetch(year, sorted(wanted[year]))
                        fetched.add(year)
                kelvin = np.ascontiguousarray(self.extract(date).kelvin, dtype=np.float32)
                data = compressor.compress(kelvin.tobytes())
                records.append((out.tell(), len(data), kelvin.shape))
                out.write(data)
                if drop is not None:
                    for year in sorted(plans[index]):
                        if last[year] == index:
                            drop(year)
        layout = TemperatureLayout(self._antecedent, self._days, tuple(shape[0] for _, _, shape in records),
                                   inputs_fingerprint=inputs_fingerprint(self.input_entries()), gap_fill=self._gap_fill)

        def blocks() -> Iterator[np.ndarray]:
            decompressor = zstandard.ZstdDecompressor()
            with open(path, "rb") as source:
                for offset, size, shape in records:
                    source.seek(offset)
                    yield np.frombuffer(decompressor.decompress(source.read(size)), dtype=np.float32).reshape(shape)

        return layout, blocks()

    def input_entries(self) -> frozenset[tuple[int, str, str]]:
        """Return every cache object read, for ``stochastics.gridded.cache.inputs_fingerprint``.

        Returns
        -------
        frozenset of tuple of (int, str, str)
            ``(year, key, sha256 or "absent")`` per object.
        """
        return self._extractor.input_entries()
