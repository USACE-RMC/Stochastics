"""Tests for stamp and coordinate reads from the cache: seen and unseen stamps, absent and missing chunks, digests."""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pytest

zstandard = pytest.importorskip("zstandard")

import stochastics.gridded.stamps as stamps_module  # noqa: E402
from stochastics.gridded.aorc import parse_consolidated_metadata  # noqa: E402
from stochastics.gridded.cache import ChunkCache  # noqa: E402
from stochastics.gridded.conventions import FILL_VALUE  # noqa: E402
from stochastics.gridded.decode import DomainWindow, decode_chunk  # noqa: E402
from stochastics.gridded.fetch import HttpObjectSource, StoreFetcher  # noqa: E402
from stochastics.gridded.stamps import (  # noqa: E402
    MissingChunkError,
    StampReader,
    StoreCoordinates,
    read_store_coordinates,
)

LATITUDES, LONGITUDES = 10, 12
CHUNKS = (12, 4, 5)
WINDOW = DomainWindow(2, 9, 3, 11)
HOUR = np.timedelta64(3600, "s")
Builder = Callable[..., dict[str, Any]]


def _counts(seed: int, stamps: int) -> np.ndarray:
    """Return random counts with scattered fill cells and one entirely missing stamp."""
    rng = np.random.default_rng(seed)
    counts = rng.integers(0, 600, size=(stamps, LATITUDES, LONGITUDES)).astype(np.int16)
    counts[rng.random(counts.shape) < 0.05] = FILL_VALUE
    counts[stamps // 2] = FILL_VALUE
    return counts


def _put_store(cache: ChunkCache, builder: Builder, year: int, first_stamp: str, counts: np.ndarray,
               absent: tuple[str, ...] = (), missing: tuple[str, ...] = (),
               time_seconds: np.ndarray | None = None) -> dict[str, str]:
    """Write a synthetic store into the cache and return its availability snapshot entry."""
    stamps = counts.shape[0]
    compressor = zstandard.ZstdCompressor(level=3)
    document = builder(time_length=stamps, latitude_length=LATITUDES, longitude_length=LONGITUDES,
                       chunks=CHUNKS, time_chunk=CHUNKS[0])
    record = cache.put_object(year, ".zmetadata", json.dumps(document, indent=2, sort_keys=True).encode("utf-8"), "", "")
    if time_seconds is None:
        time_seconds = (np.datetime64(first_stamp, "s") + np.arange(stamps) * HOUR).astype(np.int64).astype(np.float64)
    time_chunks = -(-stamps // CHUNKS[0])
    padded_time = np.full(time_chunks * CHUNKS[0], -32767.0)
    padded_time[:stamps] = time_seconds
    for index in range(time_chunks):
        piece = padded_time[index * CHUNKS[0] : (index + 1) * CHUNKS[0]]
        cache.put_object(year, f"time/{index}", compressor.compress(piece.astype("<f8").tobytes()), "", "")
    padded = np.full((time_chunks * CHUNKS[0], 3 * CHUNKS[1], 3 * CHUNKS[2]), FILL_VALUE, dtype="<i2")
    padded[:stamps, :LATITUDES, :LONGITUDES] = counts
    for t in range(time_chunks):
        for y in range(3):
            for x in range(3):
                key = f"APCP_surface/{t}.{y}.{x}"
                if key in missing:
                    continue
                if key in absent:
                    cache.record_absent(year, key)
                    continue
                piece = padded[t * CHUNKS[0] : (t + 1) * CHUNKS[0], y * CHUNKS[1] : (y + 1) * CHUNKS[1],
                               x * CHUNKS[2] : (x + 1) * CHUNKS[2]]
                cache.put_object(year, key, compressor.compress(np.ascontiguousarray(piece).tobytes()), "", "")
    cache.flush(year)
    return {"zmetadata_sha256": record.sha256, "etag": "", "last_modified": ""}


def _expected(counts: np.ndarray, absent: tuple[str, ...] = ()) -> np.ndarray:
    """Return the counts with every absent chunk replaced by fill."""
    expected = counts.copy()
    for key in absent:
        t, y, x = (int(part) for part in key.split("/")[1].split("."))
        expected[t * CHUNKS[0] : (t + 1) * CHUNKS[0], y * CHUNKS[1] : (y + 1) * CHUNKS[1],
                 x * CHUNKS[2] : (x + 1) * CHUNKS[2]] = FILL_VALUE
    return expected


def _two_store_cache(tmp_path: Path, builder: Builder) -> tuple[ChunkCache, dict[int, tuple[str, np.ndarray]]]:
    """Return a cache with consecutive 1980 and 1981 stores, a 1981 absent chunk, and 1982 recorded absent."""
    cache = ChunkCache(tmp_path)
    counts_1980, counts_1981 = _counts(1980, 30), _counts(1981, 30)
    absent_1981 = ("APCP_surface/2.1.1",)
    cache.write_snapshot({
        1980: _put_store(cache, builder, 1980, "1980-12-30T18", counts_1980),
        1981: _put_store(cache, builder, 1981, "1981-01-01T00", counts_1981, absent=absent_1981),
        1982: None,
    })
    return cache, {1980: ("1980-12-30T18", _expected(counts_1980)),
                   1981: ("1981-01-01T00", _expected(counts_1981, absent_1981))}


def test_frames_equal_the_source_counts_for_every_seen_stamp(tmp_path: Path, consolidated_metadata: Builder) -> None:
    """Every stamp of both stores reads back as its window, across chunk and year boundaries."""
    cache, stores = _two_store_cache(tmp_path, consolidated_metadata)
    reader = StampReader(cache, WINDOW)
    for year, (first, expected) in stores.items():
        for index in range(expected.shape[0]):
            frame = reader.frame(np.datetime64(first, "s") + index * HOUR)
            assert frame is not None
            assert frame.dtype == np.int16 and not frame.flags.writeable
            assert np.array_equal(frame, expected[index, 2:9, 3:11]), (year, index)


def test_unseen_stamps_read_as_none(tmp_path: Path, consolidated_metadata: Builder) -> None:
    """Stamps before, after, between, off the hour, or in an absent store are unseen."""
    cache, _ = _two_store_cache(tmp_path, consolidated_metadata)
    reader = StampReader(cache, WINDOW)
    for stamp in ["1980-12-30T17", "1981-01-02T06", "1982-01-01T00", "1981-01-01T00:30"]:
        assert reader.frame(np.datetime64(stamp)) is None, stamp


def test_stores_outside_the_snapshot_hold_no_stamps(tmp_path: Path, consolidated_metadata: Builder) -> None:
    """A store cached after the snapshot was taken is ignored."""
    cache, _ = _two_store_cache(tmp_path, consolidated_metadata)
    _put_store(cache, consolidated_metadata, 1983, "1983-01-01T00", _counts(1983, 30))
    assert StampReader(cache, WINDOW).frame(np.datetime64("1983-01-01T05")) is None


def test_a_reader_limited_to_store_years_neither_reads_nor_records_other_stores(tmp_path: Path,
                                                                               consolidated_metadata: Builder) -> None:
    """With ``years``, stores of other snapshot years hold no stamps and none of their objects enters the inputs."""
    cache, stores = _two_store_cache(tmp_path, consolidated_metadata)
    limited = StampReader(cache, WINDOW, years=[1981, 1982])
    first, expected = stores[1981]
    frame = limited.frame(np.datetime64(first, "s") + 5 * HOUR)
    assert frame is not None and np.array_equal(frame, expected[5, 2:9, 3:11])
    assert limited.frame(np.datetime64(stores[1980][0], "s") + 5 * HOUR) is None
    assert {year for year, _, _ in limited.input_entries()} == {1981}
    assert {year for year, _, _ in StampReader(cache, WINDOW).input_entries()} == {1980, 1981}
    assert StampReader(cache, WINDOW, years=[1983]).frame(np.datetime64(first, "s") + 5 * HOUR) is None


def test_earliest_store_wins_for_a_stamp_two_stores_hold(tmp_path: Path, consolidated_metadata: Builder) -> None:
    """When stores overlap, the lower store year supplies the stamp."""
    cache = ChunkCache(tmp_path)
    early, late = _counts(1, 30), _counts(2, 30)
    cache.write_snapshot({1980: _put_store(cache, consolidated_metadata, 1980, "1980-12-30T18", early),
                          1981: _put_store(cache, consolidated_metadata, 1981, "1980-12-31T23", late)})
    reader = StampReader(cache, WINDOW)
    assert np.array_equal(reader.frame(np.datetime64("1980-12-31T23")), early[29, 2:9, 3:11])
    assert np.array_equal(reader.frame(np.datetime64("1981-01-01T00")), late[1, 2:9, 3:11])


def test_missing_chunk_raises_missing_chunk_error(tmp_path: Path, consolidated_metadata: Builder) -> None:
    """A needed chunk that is neither cached nor absent raises MissingChunkError, a KeyError."""
    cache = ChunkCache(tmp_path)
    counts = _counts(3, 30)
    cache.write_snapshot({1980: _put_store(cache, consolidated_metadata, 1980, "1980-01-01T00", counts,
                                           missing=("APCP_surface/1.2.0",))})
    reader = StampReader(cache, WINDOW)
    assert np.array_equal(reader.frame(np.datetime64("1980-01-01T03")), counts[3, 2:9, 3:11])
    with pytest.raises(MissingChunkError, match=r"APCP_surface/1\.2\.0") as caught:
        reader.frame(np.datetime64("1980-01-01T13"))
    assert isinstance(caught.value, KeyError)


def test_uncached_store_metadata_raises_missing_chunk_error(tmp_path: Path) -> None:
    """A present store whose .zmetadata is not cached cannot be read."""
    cache = ChunkCache(tmp_path)
    cache.write_snapshot({1980: {"zmetadata_sha256": "0" * 64, "etag": "", "last_modified": ""}})
    with pytest.raises(MissingChunkError, match=r"\.zmetadata"):
        StampReader(cache, WINDOW)


def test_each_time_chunk_is_decoded_once_while_cached(tmp_path: Path, consolidated_metadata: Builder,
                                                      monkeypatch: pytest.MonkeyPatch) -> None:
    """Consecutive stamps reuse decoded blocks; a least-recently-used block is decoded again."""
    cache, _ = _two_store_cache(tmp_path, consolidated_metadata)
    reader = StampReader(cache, WINDOW, block_cache_size=2)
    calls: list[str] = []
    original = stamps_module.decode_chunk_into
    monkeypatch.setattr(stamps_module, "decode_chunk_into", lambda data, spec, out, decompressor: (
        calls.append(spec.name), original(data, spec, out, decompressor))[1])
    first = np.datetime64("1980-12-30T18", "s")
    for index in range(12):
        reader.frame(first + index * HOUR)
    assert len(calls) == 9
    for index in list(range(12, 30)) + list(range(12)):
        reader.frame(first + index * HOUR)
    assert len(calls) == 9 * 4


def test_frames_keep_their_values_after_later_blocks_are_decoded(tmp_path: Path, consolidated_metadata: Builder) -> None:
    """Chunks decompress into one reused buffer, yet a frame read earlier keeps its values after its block is evicted."""
    cache, stores = _two_store_cache(tmp_path, consolidated_metadata)
    reader = StampReader(cache, WINDOW, block_cache_size=1)
    first, expected = stores[1980]
    start = np.datetime64(first, "s")
    early = reader.frame(start)
    for index in (12, 24, 29):
        reader.frame(start + index * HOUR)
    reader.frame(np.datetime64(stores[1981][0], "s") + 25 * HOUR)
    assert np.array_equal(early, expected[0, 2:9, 3:11])


def test_input_entries_list_every_object_read(tmp_path: Path, consolidated_metadata: Builder) -> None:
    """The reader reports every object it read, with manifest digests, and absent chunks as absent."""
    cache, _ = _two_store_cache(tmp_path, consolidated_metadata)
    reader = StampReader(cache, WINDOW)

    def recorded(year: int, key: str) -> tuple[int, str, str]:
        return (year, key, cache.object_record(year, key).sha256)

    metadata_entries = {recorded(year, key) for year in (1980, 1981)
                        for key in (".zmetadata", "time/0", "time/1", "time/2")}
    assert reader.input_entries() == frozenset(metadata_entries)
    reader.frame(np.datetime64("1980-12-30T19"))
    reader.frame(np.datetime64("1981-01-02T01"))
    spatial = [(y, x) for y in range(3) for x in range(3)]
    chunk_entries = {recorded(1980, f"APCP_surface/0.{y}.{x}") for y, x in spatial}
    chunk_entries |= {recorded(1981, f"APCP_surface/2.{y}.{x}") for y, x in spatial if (y, x) != (1, 1)}
    chunk_entries.add((1981, "APCP_surface/2.1.1", "absent"))
    assert reader.input_entries() == frozenset(metadata_entries | chunk_entries)


def test_time_axis_with_a_gap_is_rejected(tmp_path: Path, consolidated_metadata: Builder) -> None:
    """A present store must have consecutive whole-hour stamps."""
    cache = ChunkCache(tmp_path)
    seconds = (np.datetime64("1980-01-01T00", "s") + np.arange(30) * HOUR).astype(np.int64).astype(np.float64)
    seconds[20:] += 3600.0
    cache.write_snapshot({1980: _put_store(cache, consolidated_metadata, 1980, "1980-01-01T00", _counts(4, 30),
                                           time_seconds=seconds)})
    with pytest.raises(ValueError, match="consecutive"):
        StampReader(cache, WINDOW)


def test_invalid_windows_and_cache_sizes_are_rejected(tmp_path: Path, consolidated_metadata: Builder) -> None:
    """Windows beyond the store and non-positive block cache sizes raise ValueError."""
    cache, _ = _two_store_cache(tmp_path, consolidated_metadata)
    with pytest.raises(ValueError):
        StampReader(cache, DomainWindow(0, 11, 0, 5))
    with pytest.raises(ValueError):
        StampReader(cache, WINDOW, block_cache_size=0)


def test_stamps_matching_no_time_value_exactly_are_unseen(tmp_path: Path, consolidated_metadata: Builder) -> None:
    """A stamp is seen only when a time value equals it exactly; sub-second and off-hour stamps are unseen."""
    cache = ChunkCache(tmp_path)
    counts = _counts(5, 30)
    cache.write_snapshot({1980: _put_store(cache, consolidated_metadata, 1980, "1980-01-01T00", counts)})
    reader = StampReader(cache, WINDOW)
    assert np.array_equal(reader.frame(np.datetime64("1980-01-01T01:00:00")), counts[1, 2:9, 3:11])
    assert reader.frame(np.datetime64("1980-01-01T01:00:00.5")) is None
    assert reader.frame(np.datetime64("1980-01-01T01:30:00")) is None


def test_a_never_probed_cache_is_refused(tmp_path: Path) -> None:
    """A cache whose snapshot lists no store raises ValueError naming its root; a snapshot of absent stores stays legal."""
    cache = ChunkCache(tmp_path)
    with pytest.raises(ValueError, match="StoreFetcher.probe_stores") as caught:
        StampReader(cache, WINDOW)
    assert str(tmp_path) in str(caught.value)
    cache.write_snapshot({1980: None})
    assert StampReader(cache, WINDOW).frame(np.datetime64("1980-01-01T01")) is None


def test_frame_rejects_nat_and_non_datetime_stamps(tmp_path: Path) -> None:
    """NaT, an integer, and an unparseable string raise ValueError."""
    cache = ChunkCache(tmp_path)
    cache.write_snapshot({1980: None})
    reader = StampReader(cache, WINDOW)
    for stamp in (np.datetime64("NaT", "s"), 5, "not a stamp"):
        with pytest.raises(ValueError):
            reader.frame(stamp)


Store = Callable[..., dict[str, bytes]]
Put = Callable[..., dict[str, str]]
SMALL_COUNTS = np.arange(30 * 5 * 6, dtype=np.int16).reshape(30, 5, 6)


def _coordinates(seed: int, rows: int, columns: int) -> tuple[np.ndarray, np.ndarray]:
    """Return ascending, irregularly spaced latitudes and longitudes that form no exact lattice."""
    rng = np.random.default_rng(seed)
    latitudes = 40.0 + np.cumsum(rng.uniform(0.0083, 0.0084, size=rows))
    longitudes = -122.0 + np.cumsum(rng.uniform(0.0083, 0.0084, size=columns))
    return latitudes, longitudes


def _same_bits(first: np.ndarray, second: np.ndarray) -> bool:
    """Return True when two arrays are float64 and identical bit for bit."""
    return first.dtype == second.dtype == np.float64 and first.tobytes() == second.tobytes()


def _small_store(tmp_path: Path, synthetic_store: Store, synthetic_cache: Put,
                 **put: Any) -> tuple[ChunkCache, dict[str, str]]:
    """Write a 1980 store of 30 stamps on a 5 by 6 grid into a new cache; return the cache and its snapshot entry."""
    latitudes, longitudes = _coordinates(3, 5, 6)
    objects = synthetic_store(1980, "1980-01-01T00", SMALL_COUNTS, latitudes, longitudes)
    cache = ChunkCache(tmp_path)
    return cache, synthetic_cache(cache, 1980, objects, **put)


def test_synthetic_store_objects_follow_the_store_layout_and_read_back(tmp_path: Path, synthetic_store: Store,
                                                                       synthetic_cache: Put) -> None:
    """Built objects pad edge chunks with fill, and a cache written from them reads back through StampReader."""
    rng = np.random.default_rng(20260913)
    counts = rng.integers(0, 900, size=(26, 9, 11)).astype(np.int16)
    counts[rng.random(counts.shape) < 0.05] = FILL_VALUE
    latitudes, longitudes = _coordinates(1, 9, 11)
    objects = synthetic_store(1980, "1980-06-30T20", counts, latitudes, longitudes)
    metadata = parse_consolidated_metadata(objects[".zmetadata"])
    spec, time_spec = metadata.array("APCP_surface"), metadata.array("time")
    assert (spec.shape, spec.chunks, time_spec.shape, time_spec.chunks) == ((26, 9, 11), (12, 4, 5), (26,), (12,))
    precipitation = {f"APCP_surface/{t}.{y}.{x}" for t in range(3) for y in range(3) for x in range(3)}
    documents = {key for key in objects if key.rsplit("/", 1)[-1] in (".zmetadata", ".zgroup", ".zattrs", ".zarray")}
    assert set(objects) - documents == precipitation | {"time/0", "time/1", "time/2", "latitude/0", "longitude/0"}
    edge = decode_chunk(objects["APCP_surface/2.2.2"], spec)
    assert edge.shape == (12, 4, 5) and np.array_equal(edge[:2, :1, :1], counts[24:, 8:, 10:])
    padding = np.ones(edge.shape, dtype=bool)
    padding[:2, :1, :1] = False
    assert np.all(edge[padding] == FILL_VALUE)
    first = np.datetime64("1980-06-30T20", "s")
    last_times = decode_chunk(objects["time/2"], time_spec)
    assert last_times[:2].tolist() == [float((first + index * HOUR).astype(np.int64)) for index in (24, 25)]
    assert np.all(last_times[2:] == -32767.0)
    cache = ChunkCache(tmp_path)
    entry = synthetic_cache(cache, 1980, objects, absent=["APCP_surface/1.2.0"], missing=["APCP_surface/2.0.1"])
    assert entry == {"zmetadata_sha256": hashlib.sha256(objects[".zmetadata"]).hexdigest(), "etag": "",
                     "last_modified": ""}
    reopened = ChunkCache(tmp_path)
    assert reopened.is_absent(1980, "APCP_surface/1.2.0")
    assert reopened.cached_keys(1980) == frozenset(objects) - {"APCP_surface/1.2.0", "APCP_surface/2.0.1"}
    reopened.write_snapshot({1980: entry})
    reader = StampReader(reopened, DomainWindow(0, 9, 0, 11))
    expected = counts.copy()
    expected[12:24, 8:, :5] = FILL_VALUE
    for index in range(24):
        assert np.array_equal(reader.frame(first + index * HOUR), expected[index]), index
    with pytest.raises(MissingChunkError, match=r"APCP_surface/2\.0\.1"):
        reader.frame(first + 24 * HOUR)


def test_read_store_coordinates_returns_the_cached_arrays_exactly(tmp_path: Path, synthetic_store: Store,
                                                                  synthetic_cache: Put) -> None:
    """Metadata, coordinates, and stamps come back exactly, as read-only arrays cut to the array lengths."""
    latitudes, longitudes = _coordinates(2, 7, 13)
    objects = synthetic_store(1981, "1981-01-01T00", np.zeros((30, 7, 13), dtype=np.int16), latitudes, longitudes,
                              chunks=(8, 4, 5))
    cache = ChunkCache(tmp_path)
    cache.write_snapshot({1980: None, 1981: synthetic_cache(cache, 1981, objects)})
    coordinates = read_store_coordinates(cache, 1981)
    assert isinstance(coordinates, StoreCoordinates) and coordinates.year == 1981
    assert coordinates.metadata.array("APCP_surface").shape == (30, 7, 13)
    assert coordinates.metadata.array("time").chunks == (8,)
    assert _same_bits(coordinates.latitude, latitudes) and _same_bits(coordinates.longitude, longitudes)
    assert coordinates.time.dtype == np.dtype("datetime64[s]")
    assert np.array_equal(coordinates.time, np.datetime64("1981-01-01T00", "s") + np.arange(30) * HOUR)
    assert not any(getattr(coordinates, name).flags.writeable for name in ("latitude", "longitude", "time"))


def test_read_store_coordinates_requires_a_probed_present_store(tmp_path: Path, synthetic_store: Store,
                                                                synthetic_cache: Put) -> None:
    """A year the snapshot lacks raises LookupError; a store recorded absent raises FileNotFoundError."""
    cache, entry = _small_store(tmp_path, synthetic_store, synthetic_cache)
    with pytest.raises(LookupError, match="1980") as never_probed:
        read_store_coordinates(cache, 1980)
    cache.write_snapshot({1980: entry, 1981: None})
    with pytest.raises(LookupError, match="1982") as unlisted:
        read_store_coordinates(cache, 1982)
    assert type(never_probed.value) is LookupError and type(unlisted.value) is LookupError
    with pytest.raises(FileNotFoundError, match="1981"):
        read_store_coordinates(cache, 1981)
    assert read_store_coordinates(cache, 1980).year == 1980


@pytest.mark.parametrize("key", [".zmetadata", "latitude/0", "longitude/0", "time/2"])
def test_read_store_coordinates_needs_the_metadata_and_every_coordinate_chunk(tmp_path: Path, synthetic_store: Store,
                                                                              synthetic_cache: Put, key: str) -> None:
    """An uncached ``.zmetadata`` object or coordinate chunk raises MissingChunkError naming it."""
    cache, entry = _small_store(tmp_path, synthetic_store, synthetic_cache, missing=[key])
    cache.write_snapshot({1980: entry})
    with pytest.raises(MissingChunkError, match=re.escape(key)):
        read_store_coordinates(cache, 1980)


def test_read_store_coordinates_rejects_changed_metadata_and_absent_coordinates(tmp_path: Path, synthetic_store: Store,
                                                                                synthetic_cache: Put) -> None:
    """A snapshot digest that differs from the cached ``.zmetadata``, or an absent coordinate chunk, raises ValueError."""
    cache, entry = _small_store(tmp_path / "changed", synthetic_store, synthetic_cache)
    cache.write_snapshot({1980: {**entry, "zmetadata_sha256": hashlib.sha256(b"another document").hexdigest()}})
    with pytest.raises(ValueError, match=r"1980 store.*probe_stores\(\[1980\], refresh=True\)"):
        read_store_coordinates(cache, 1980)
    cache, entry = _small_store(tmp_path / "absent", synthetic_store, synthetic_cache, absent=["longitude/0"])
    cache.write_snapshot({1980: entry})
    with pytest.raises(ValueError, match="longitude/0"):
        read_store_coordinates(cache, 1980)


def test_stamp_reader_refuses_metadata_that_differs_from_the_snapshot(tmp_path: Path, synthetic_store: Store,
                                                                      synthetic_cache: Put) -> None:
    """A present store whose cached ``.zmetadata`` differs from its snapshot digest raises ValueError naming the refresh."""
    cache, entry = _small_store(tmp_path, synthetic_store, synthetic_cache)
    window = DomainWindow(1, 4, 2, 6)
    cache.write_snapshot({1980: {**entry, "zmetadata_sha256": hashlib.sha256(b"another document").hexdigest()}})
    with pytest.raises(ValueError, match=r"1980 store.*probe_stores\(\[1980\], refresh=True\)"):
        StampReader(cache, window)
    cache.write_snapshot({1980: entry})
    assert np.array_equal(StampReader(cache, window).frame(np.datetime64("1980-01-01T03")), SMALL_COUNTS[3, 1:4, 2:6])


def test_store_coordinates_after_probing_and_completing_store_metadata(tmp_path: Path, bucket_server: tuple[Any, str],
                                                                       synthetic_store: Store) -> None:
    """Synthetic store objects in a bucket serve a probe and metadata completion; the coordinates read back exactly."""
    bucket, base_url = bucket_server
    latitudes, longitudes = _coordinates(4, 9, 11)
    objects = synthetic_store(1980, "1980-01-01T00", np.ones((30, 9, 11), dtype=np.int16), latitudes, longitudes)
    bucket.put_store(1980, objects)
    fetcher = StoreFetcher(ChunkCache(tmp_path), HttpObjectSource(base_url, backoff_seconds=0.0))
    assert fetcher.probe_stores([1980, 1981])[1981] is None
    fetcher.ensure_metadata(1980)
    cache = ChunkCache(tmp_path)
    precipitation = {key for key in objects
                     if key.startswith("APCP_surface/") and not key.endswith((".zarray", ".zattrs"))}
    assert cache.cached_keys(1980) == frozenset(objects) - precipitation
    coordinates = read_store_coordinates(cache, 1980)
    assert _same_bits(coordinates.latitude, latitudes) and _same_bits(coordinates.longitude, longitudes)
    assert np.array_equal(coordinates.time, np.datetime64("1980-01-01T00", "s") + np.arange(30) * HOUR)
    with pytest.raises(FileNotFoundError):
        read_store_coordinates(cache, 1981)


def test_store_coordinates_hold_read_only_copies_of_valid_arrays(tmp_path: Path, synthetic_store: Store,
                                                                 synthetic_cache: Put) -> None:
    """Fields are validated and copied read-only, so later changes to the source arrays do not reach them."""
    cache, entry = _small_store(tmp_path, synthetic_store, synthetic_cache)
    cache.write_snapshot({1980: entry})
    read = read_store_coordinates(cache, 1980)
    latitude = np.array(read.latitude)
    built = StoreCoordinates(1980, read.metadata, latitude, read.longitude, read.time)
    latitude[0] = 0.0
    assert built.latitude[0] == read.latitude[0] and not built.latitude.flags.writeable
    fields = {"year": 1980, "metadata": read.metadata, "latitude": read.latitude, "longitude": read.longitude,
              "time": read.time}
    for name, value in [("latitude", read.latitude.astype(np.float32)), ("longitude", read.longitude[None, :]),
                        ("time", read.time.astype("datetime64[h]")), ("metadata", {})]:
        with pytest.raises(ValueError, match=name):
            StoreCoordinates(**{**fields, name: value})
    with pytest.raises(ValueError):
        StoreCoordinates(**{**fields, "year": 980})


@pytest.mark.parametrize(("path", "value"), [
    (("APCP_surface/.zattrs", "scale_factor"), 0.2),
    (("APCP_surface/.zattrs", "units"), "inches"),
    (("APCP_surface/.zattrs", "_ARRAY_DIMENSIONS"), ["latitude", "longitude", "time"]),
    (("APCP_surface/.zattrs", "missing_value"), -9999),
    (("APCP_surface/.zarray", "fill_value"), -9999),
    (("latitude/.zattrs", "units"), "radians"),
])
def test_stamp_reader_refuses_incompatible_store_metadata(tmp_path: Path, synthetic_store, synthetic_cache,
                                                           path: tuple[str, str], value: object) -> None:
    """A count is decoded only under the verified AORC units, scale, fill, and axis layout."""
    cache = ChunkCache(tmp_path)
    counts = np.full((12, 2, 2), 10, dtype=np.int16)
    objects = synthetic_store(1980, "1980-01-01T00", counts, np.array([47.0, 47.01]),
                              np.array([-122.0, -121.99]), chunks=(12, 2, 2))
    metadata = json.loads(objects[".zmetadata"])
    metadata["metadata"][path[0]][path[1]] = value
    objects[".zmetadata"] = json.dumps(metadata).encode("utf-8")
    cache.write_snapshot({1980: synthetic_cache(cache, 1980, objects)})
    with pytest.raises(ValueError, match="APCP_surface|latitude"):
        StampReader(cache, DomainWindow(0, 2, 0, 2))


def test_read_store_coordinates_refuses_gap_in_time_axis(tmp_path: Path, synthetic_store, synthetic_cache) -> None:
    """A missing internal hour cannot be hidden by searchsorted during scan preflight."""
    cache = ChunkCache(tmp_path)
    objects = synthetic_store(1980, "1980-01-01T00", np.ones((12, 2, 2), dtype=np.int16),
                              np.array([47.0, 47.01]), np.array([-122.0, -121.99]), chunks=(12, 2, 2))
    seconds = np.frombuffer(zstandard.ZstdDecompressor().decompress(objects["time/0"]), dtype="<f8").copy()
    seconds[5:] += 3600
    objects["time/0"] = zstandard.ZstdCompressor().compress(seconds.tobytes())
    cache.write_snapshot({1980: synthetic_cache(cache, 1980, objects)})
    with pytest.raises(ValueError, match="consecutive whole hours"):
        read_store_coordinates(cache, 1980)
