"""Read hourly precipitation fields of a domain window plus store coordinates from the chunk cache.

``StampReader`` answers one question per hourly stamp: which int16 counts does the cache
hold for the domain window at that stamp? A stamp is seen when a store in the cache's
availability snapshot holds it, and unseen otherwise; unseen stamps read as None, so the
caller can count them as missing. ``read_store_coordinates`` returns one store's
consolidated metadata with its latitude, longitude, and time coordinates, for example to
locate a domain window or the stamps a scan reads. Reads never touch the network: every
object a read needs must be cached, or recorded absent, beforehand, and a store is read
only while its cached consolidated metadata matches the availability snapshot.

The module implements the stamp semantics of Section 2.3, "Missing-data accounting", over
the chunk cache of Section 3, and reports the objects it read for the inputs fingerprint
of Section 3.5, of the forcing contracts.
"""

from __future__ import annotations

import operator
from collections import OrderedDict
from collections.abc import Iterable, Mapping
from dataclasses import dataclass

import numpy as np

from stochastics.gridded.aorc import (
    PRECIPITATION_VARIABLE,
    ArraySpec,
    StoreMetadata,
    _year,
    chunk_keys,
    chunk_ranges,
    decode_time,
    parse_consolidated_metadata,
    validate_aorc_store,
)
from stochastics.gridded.cache import ChunkCache
from stochastics.gridded.conventions import FILL_VALUE
from stochastics.gridded.decode import DomainWindow, decode_chunk, decode_chunk_into

try:
    import zstandard
except ImportError as error:  # pragma: no cover - only without the gridded extra
    raise ImportError('stochastics.gridded.stamps needs zstandard; install "hydrostochastics[gridded]".') from error

__all__ = ["MissingChunkError", "StampReader", "StoreCoordinates", "read_store_coordinates"]

_HOUR = np.timedelta64(3600, "s")


class MissingChunkError(KeyError):
    """Raised when an object a read needs is neither cached nor recorded absent.

    Fetch the object into the cache, or record it absent, and read again.
    """


@dataclass(frozen=True)
class _Store:
    """One present store: its year, precipitation array, and decoded time axis."""

    year: int
    spec: ArraySpec
    times: np.ndarray


def _check_metadata_digest(cache: ChunkCache, year: int, entry: Mapping[str, str]) -> None:
    """Raise ValueError when a store's cached ``.zmetadata`` differs from its availability snapshot entry."""
    if cache.object_record(year, ".zmetadata").sha256 != entry["zmetadata_sha256"]:
        raise ValueError(f"The cached .zmetadata of the {year} store differs from the store availability snapshot; "
                         f"evict the store with ChunkCache.evict({year}) and probe it again with "
                         f"StoreFetcher.probe_stores([{year}], refresh=True).")


def _present_object(cache: ChunkCache, year: int, key: str) -> bytes:
    """Return the cached bytes of an object that reading a present store needs."""
    try:
        data = cache.read_object(year, key)
    except KeyError:
        raise MissingChunkError(f"{year:04d}.zarr/{key} is neither cached nor recorded absent; "
                                "fetch it first.") from None
    if data is None:
        raise ValueError(f"{year:04d}.zarr/{key} is recorded absent at the source, but reading the store needs it.")
    return data


class StampReader:
    """Read hourly int16 precipitation counts of a domain window from the chunk cache.

    The reader loads the store availability snapshot once. For every store the snapshot
    records as present it checks that the cached consolidated metadata has the SHA-256
    that the snapshot records, parses that metadata, and decodes the cached time axis,
    which must be consecutive whole hours; stores the snapshot records as absent, or does
    not list, hold no stamps. A stamp is seen in a store when its hour index ``i``,
    counted from the store's first time value, satisfies ``0 <= i < len(time)`` and
    ``time[i]`` equals the stamp exactly; the lowest store year that sees a stamp supplies
    it. Decoded blocks, one time chunk of the window each, are kept in a small
    least-recently-used cache, so consecutive stamps decode each time chunk once. Chunks are
    decompressed into one buffer that the reader reuses and copied into each new block, so a
    frame keeps its values after its block leaves the cache. A reader is not safe for
    concurrent use by several threads.

    Parameters
    ----------
    cache : ChunkCache
        Cache holding the stores' ``.zmetadata`` objects, time chunks, and the chunks to read.
    window : DomainWindow
        Latitude and longitude index window to read.
    variable : str, default PRECIPITATION_VARIABLE
        Array to read; it must be a 16-bit integer ``(time, latitude, longitude)`` array.
    block_cache_size : int, default 2
        Decoded time-chunk blocks kept in memory; positive.
    years : iterable of int, optional
        Store years whose availability snapshot entries the reader uses; the others are
        treated as unlisted, so their stores hold no stamps and are never read. None, the
        default, uses every entry of the snapshot.
    active_cells : numpy.ndarray, optional
        Boolean mask on the window. Tiles containing no active cells are not read
        and return fill values. None reads the entire window as before.

    Raises
    ------
    MissingChunkError
        If a present store's ``.zmetadata`` or a time chunk is not cached.
    KeyError
        If a present store has no array named ``variable`` or no ``time`` array.
    ValueError
        If ``block_cache_size`` is not positive, the availability snapshot lists no store
        (the cache was never probed; run ``StoreFetcher.probe_stores`` first), a present
        store's cached ``.zmetadata`` differs from the SHA-256 that the snapshot records
        (evict the store, then probe it again with ``StoreFetcher.probe_stores`` and
        ``refresh=True``), a store's array or time axis is unusable, or the window lies
        outside a store's array.
    """

    def __init__(self, cache: ChunkCache, window: DomainWindow, variable: str = PRECIPITATION_VARIABLE,
                 block_cache_size: int = 2, years: Iterable[int] | None = None,
                 active_cells: np.ndarray | None = None) -> None:
        if isinstance(block_cache_size, bool) or operator.index(block_cache_size) < 1:
            raise ValueError(f"block_cache_size must be positive; got {block_cache_size!r}.")
        snapshot = cache.read_snapshot()
        if not snapshot:
            raise ValueError(f"No store has been probed in the cache at {cache.root}; "
                             "run StoreFetcher.probe_stores first.")
        if years is not None:
            selected = {_year(year) for year in years}
            snapshot = {year: entry for year, entry in snapshot.items() if year in selected}
        self._cache = cache
        self._window = window
        self._active_cells = None
        if active_cells is not None:
            active = np.asarray(active_cells)
            if active.dtype != np.bool_ or active.shape != window.shape or not active.any():
                raise ValueError("active_cells must be a nonempty boolean mask with window.shape.")
            self._active_cells = active.copy()
        self._block_cache_size = operator.index(block_cache_size)
        self._blocks: OrderedDict[tuple[int, int], np.ndarray] = OrderedDict()
        self._chunk_values: np.ndarray | None = None
        self._decompressor = zstandard.ZstdDecompressor()
        self._inputs: set[tuple[int, str, str]] = set()
        self._stores: list[_Store] = []
        for year, entry in snapshot.items():
            if entry is None:
                continue
            document = self._read_present(year, ".zmetadata")
            _check_metadata_digest(cache, year, entry)
            metadata = parse_consolidated_metadata(document)
            validate_aorc_store(metadata, variable)
            spec = metadata.array(variable)
            if len(spec.shape) != 3 or np.dtype(spec.dtype).kind != "i" or np.dtype(spec.dtype).itemsize != 2:
                raise ValueError(f"Array {variable!r} of the {year} store must be a 16-bit integer "
                                 "(time, latitude, longitude) array.")
            window.validate(spec)
            time_spec = metadata.array("time")
            keys = chunk_keys(time_spec, [(0, time_spec.shape[0])])
            raw = np.concatenate([decode_chunk(self._read_present(year, key), time_spec) for key in keys])
            times = decode_time(raw[: time_spec.shape[0]], time_spec.attributes)
            if times.shape[0] != spec.shape[0]:
                raise ValueError(f"The {year} store has {times.shape[0]} time values for {spec.shape[0]} stamps.")
            if int(times[0].astype(np.int64)) % 3600 or np.any(np.diff(times) != _HOUR):
                raise ValueError(f"The {year} store's time axis is not consecutive whole hours.")
            self._stores.append(_Store(year=year, spec=spec, times=times))

    def _read(self, year: int, key: str) -> bytes | None:
        """Read one object from the cache and remember it for the inputs fingerprint."""
        try:
            data = self._cache.read_object(year, key)
        except KeyError:
            raise MissingChunkError(f"{year:04d}.zarr/{key} is neither cached nor recorded absent; "
                                    "fetch it first.") from None
        digest = "absent" if data is None else self._cache.object_record(year, key).sha256
        self._inputs.add((year, key, digest))
        return data

    def _read_present(self, year: int, key: str) -> bytes:
        """Read an object that a readable store must hold."""
        data = self._read(year, key)
        if data is None:
            raise ValueError(f"{year:04d}.zarr/{key} is recorded absent at the source, but reading the store needs it.")
        return data

    def _block(self, store: _Store, time_chunk: int) -> np.ndarray:
        """Return the decoded window block of one time chunk, from memory when possible."""
        key = (store.year, time_chunk)
        cached = self._blocks.get(key)
        if cached is not None:
            self._blocks.move_to_end(key)
            return cached
        spec, window = store.spec, self._window
        chunk_t, chunk_y, chunk_x = spec.chunks
        stamps = min(chunk_t, spec.shape[0] - time_chunk * chunk_t)
        size = int(np.prod(spec.chunks, dtype=np.int64))
        values = self._chunk_values
        if values is None or values.dtype != np.dtype(spec.dtype) or values.size != size:
            values = self._chunk_values = np.empty(size, dtype=spec.dtype)
        block = np.empty((stamps, *window.shape), dtype=np.int16)
        for chunk_row in chunk_ranges(window.lat_start, window.lat_stop, chunk_y):
            row0 = chunk_row * chunk_y
            lat_low, lat_high = max(window.lat_start, row0), min(window.lat_stop, row0 + chunk_y)
            for chunk_column in chunk_ranges(window.lon_start, window.lon_stop, chunk_x):
                column0 = chunk_column * chunk_x
                lon_low, lon_high = max(window.lon_start, column0), min(window.lon_stop, column0 + chunk_x)
                target = block[:, lat_low - window.lat_start : lat_high - window.lat_start,
                               lon_low - window.lon_start : lon_high - window.lon_start]
                if self._active_cells is not None and not self._active_cells[
                        lat_low - window.lat_start : lat_high - window.lat_start,
                        lon_low - window.lon_start : lon_high - window.lon_start].any():
                    target.fill(FILL_VALUE)
                    continue
                data = self._read(store.year, spec.chunk_key((time_chunk, chunk_row, chunk_column)))
                if data is None:
                    target.fill(FILL_VALUE)
                    continue
                chunk = decode_chunk_into(data, spec, values, self._decompressor)
                target[...] = chunk[:stamps, lat_low - row0 : lat_high - row0, lon_low - column0 : lon_high - column0]
        block.flags.writeable = False
        self._blocks[key] = block
        while len(self._blocks) > self._block_cache_size:
            self._blocks.popitem(last=False)
        return block

    def frame(self, stamp: np.datetime64) -> np.ndarray | None:
        """Return the window's counts at one hourly stamp, or None when the stamp is unseen.

        Parameters
        ----------
        stamp : numpy.datetime64
            The stamp, a naive UTC time; the value at stamp ``tau`` is the precipitation of
            the hour ``(tau - 1 h, tau]``.

        Returns
        -------
        numpy.ndarray or None
            Read-only int16 array of shape ``window.shape`` holding counts, with
            ``FILL_VALUE`` for missing cells and for cells of absent chunks; None when no
            present store holds the stamp.

        Raises
        ------
        MissingChunkError
            If a chunk the stamp needs is neither cached nor recorded absent.
        ValueError
            If ``stamp`` is NaT or is not a datetime value, such as an integer or an
            unparseable string.
        """
        target = np.datetime64(stamp, "s")
        if np.isnat(target):
            raise ValueError("The stamp must not be NaT.")
        if target != np.datetime64(stamp):
            return None
        for store in self._stores:
            offset = int((target - store.times[0]).astype(np.int64))
            if offset % 3600:
                continue
            index = offset // 3600
            if 0 <= index < store.times.shape[0] and store.times[index] == target:
                length = store.spec.chunks[0]
                return self._block(store, index // length)[index % length]
        return None

    def input_entries(self) -> frozenset[tuple[int, str, str]]:
        """Return every cache object this reader has read, for the inputs fingerprint.

        Returns
        -------
        frozenset of tuple of (int, str, str)
            ``(year, key, sha256)`` for each object read and ``(year, key, "absent")`` for
            each absent chunk read as fill; pass them to
            ``stochastics.gridded.cache.inputs_fingerprint``.
        """
        return frozenset(self._inputs)


@dataclass(frozen=True, eq=False)
class StoreCoordinates:
    """Consolidated metadata and coordinate arrays of one cached store.

    Instances normally come from ``read_store_coordinates``, and the arrays are held as
    read-only copies. AORC coordinates ascend but are not an exact lattice, so quantities
    such as the grid step ``longitude[1] - longitude[0]`` must be read from the arrays
    rather than assumed.

    Parameters
    ----------
    year : int
        Store year, four digits.
    metadata : StoreMetadata
        The store's parsed consolidated metadata.
    latitude : numpy.ndarray
        One-dimensional float64 latitudes in degrees, one per latitude index.
    longitude : numpy.ndarray
        One-dimensional float64 longitudes in degrees, one per longitude index.
    time : numpy.ndarray
        One-dimensional ``datetime64[s]`` stamps, one per time index.

    Raises
    ------
    ValueError
        If ``year`` does not have four digits, ``metadata`` is not a ``StoreMetadata``, or
        an array is not one-dimensional with the stated type.
    """

    year: int
    metadata: StoreMetadata
    latitude: np.ndarray
    longitude: np.ndarray
    time: np.ndarray

    def __post_init__(self) -> None:
        """Validate the fields and keep read-only copies of the arrays."""
        object.__setattr__(self, "year", _year(self.year))
        if not isinstance(self.metadata, StoreMetadata):
            raise ValueError(f"StoreCoordinates.metadata must be a StoreMetadata; got {type(self.metadata).__name__}.")
        for name, dtype in (("latitude", np.dtype(np.float64)), ("longitude", np.dtype(np.float64)),
                            ("time", np.dtype("datetime64[s]"))):
            values = np.asarray(getattr(self, name))
            if values.ndim != 1 or values.dtype != dtype:
                raise ValueError(f"StoreCoordinates.{name} must be a one-dimensional {dtype} array; "
                                 f"got {values.dtype} with shape {values.shape}.")
            copy = values.copy()
            copy.flags.writeable = False
            object.__setattr__(self, name, copy)


def read_store_coordinates(cache: ChunkCache, year: int) -> StoreCoordinates:
    """Read one store's consolidated metadata and coordinates from the chunk cache.

    The store must be recorded as present in the cache's availability snapshot, and its
    ``.zmetadata`` object and every chunk of its ``latitude``, ``longitude``, and ``time``
    arrays must be cached, as ``StoreFetcher.ensure_metadata`` leaves them; the cached
    ``.zmetadata`` must have the SHA-256 that the snapshot records. Each coordinate array is
    decoded from all of its chunks and cut to the array's length, and the time values become
    ``datetime64[s]`` stamps. No precipitation chunk is read and the network is never used.

    Parameters
    ----------
    cache : ChunkCache
        The cache holding the store.
    year : int
        Store year.

    Returns
    -------
    StoreCoordinates
        The store's metadata and its read-only latitude, longitude, and time arrays.

    Raises
    ------
    LookupError
        If the year is not in the availability snapshot; probe the store first.
    FileNotFoundError
        If the snapshot records the store as absent.
    MissingChunkError
        If ``.zmetadata`` or a coordinate chunk is neither cached nor recorded absent.
    KeyError
        If the store has no ``latitude``, ``longitude``, or ``time`` array.
    ValueError
        If ``year`` does not have four digits, the cached ``.zmetadata`` differs from the
        SHA-256 that the snapshot records (evict the store, then probe it again with
        ``StoreFetcher.probe_stores`` and ``refresh=True``), a needed object is recorded
        absent, the metadata is malformed, the latitude or longitude array is not a
        one-dimensional binary64 array, or the time array's units or values are unusable.
    """
    year = _year(year)
    snapshot = cache.read_snapshot()
    if year not in snapshot:
        raise LookupError(f"The {year} store is not in the store availability snapshot of the cache at {cache.root}; "
                          "probe it with StoreFetcher.probe_stores first.")
    entry = snapshot[year]
    if entry is None:
        raise FileNotFoundError(f"The {year} store did not exist when the cache at {cache.root} was probed.")
    document = _present_object(cache, year, ".zmetadata")
    _check_metadata_digest(cache, year, entry)
    metadata = parse_consolidated_metadata(document)
    validate_aorc_store(metadata)
    values: dict[str, np.ndarray] = {}
    for name in ("latitude", "longitude", "time"):
        spec = metadata.array(name)
        dtype = np.dtype(spec.dtype)
        if len(spec.shape) != 1:
            raise ValueError(f"The {name} array of the {year} store must be one-dimensional; got shape {spec.shape}.")
        if name != "time" and (dtype.kind != "f" or dtype.itemsize != 8):
            raise ValueError(f"The {name} array of the {year} store must hold binary64 values; got {spec.dtype}.")
        keys = chunk_keys(spec, [(0, spec.shape[0])])
        raw = np.concatenate([decode_chunk(_present_object(cache, year, key), spec) for key in keys])
        values[name] = raw[: spec.shape[0]]
    for name in ("latitude", "longitude"):
        coordinates = values[name]
        if not np.all(np.isfinite(coordinates)) or np.any(np.diff(coordinates) <= 0):
            raise ValueError(f"The {name} coordinates of the {year} store must be finite and strictly ascending.")
    times = decode_time(values["time"], metadata.array("time").attributes)
    if not times.size or int(times[0].astype(np.int64)) % 3600 or np.any(np.diff(times) != _HOUR):
        raise ValueError(f"The {year} store's time axis is not consecutive whole hours.")
    return StoreCoordinates(year=year, metadata=metadata, latitude=values["latitude"].astype(np.float64),
                            longitude=values["longitude"].astype(np.float64), time=times)
