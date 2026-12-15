"""Tests for scanning the archive with a scan geometry, against brute-force references on synthetic stores."""

from __future__ import annotations

import hashlib
import json
import math
import platform
import re
import shutil
import threading
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest


pytest.importorskip("zstandard")
pytest.importorskip("psutil")
scipy = pytest.importorskip("scipy")
pa = pytest.importorskip("pyarrow")

import stochastics  # noqa: E402
from stochastics.gridded import scan  # noqa: E402
from stochastics.gridded.cache import ChunkCache  # noqa: E402
from stochastics.gridded.candidates import (  # noqa: E402
    CANDIDATE_CONTRACT,
    CANDIDATE_SCHEMA,
    CONTRACT_VERSION,
    completed_years,
    load_year_checkpoint,
    read_candidates,
    scan_id,
    write_year_checkpoint,
)
from stochastics.gridded.conventions import FILL_VALUE, SCALE_FACTOR, DecodeConvention  # noqa: E402
from stochastics.gridded.decode import DomainWindow  # noqa: E402
from stochastics.gridded.scan_geometry import (  # noqa: E402
    BinaryKernel,
    FractionKernel,
    GeometryGrid,
    GeometryProbe,
    ScanGeometry,
    SourceFile,
)
from stochastics.gridded.placement import (  # noqa: E402
    FFT_DIRECT_GATE,
    HOME_IDENTITY_GATE,
    KernelSpectrum,
    correlate_all_placements,
    correlate_with_kernels,
    fft_pad_shape,
    kernel_spectrum,
    score_surfaces,
)
from stochastics.gridded.scan import (  # noqa: E402
    DEFAULT_BATCH_SIZE,
    SCAN_GENERATOR,
    ScanGateError,
    ScanResult,
    ScanSpectra,
    ScanYear,
    candidates_paths,
    default_work_root,
    default_year_workers,
    numeric_environment,
    parse_hour,
    run_scan,
    scan_chunk_keys,
    scan_memory_estimate,
    scan_year,
    scan_years,
    touched_store_years,
    uncached_objects,
)
from stochastics.gridded.stamps import MissingChunkError, StampReader  # noqa: E402

HOUR = np.timedelta64(3600, "s")
Store = Callable[..., dict[str, bytes]]
Put = Callable[..., dict[str, str]]
ROWS, COLUMNS = 11, 13
CHUNKS = (12, 4, 5)
LATITUDES = 47.0 + 0.00833 * np.arange(ROWS)
LONGITUDES = -122.5 + 0.00833 * np.arange(COLUMNS)
FULL_WINDOW = DomainWindow(0, ROWS, 0, COLUMNS)
STORES = {1980: ("1980-12-30T09", 39), 1981: ("1981-01-01T00", 30)}
"""Two consecutive stores as (first stamp, stamp count); the last time chunk of the 1980 store holds 3 stamps."""
CHUNK_CASES = [
    ("1980-12-30T10", "1980-12-30T20", 6),  # inside the 1980 store, starting and ending inside time chunks
    ("1980-12-31T20", "1980-12-31T23", 6),  # from the partial last time chunk of 1980 into the first of 1981
    ("1980-12-31T00", "1980-12-31T23", 1),  # the last window reads only the first stamp of the 1981 store
    ("1980-12-31T23", "1981-01-01T03", 2),  # no stamp lies in the year of the first start
    ("1979-12-31T23", "1980-12-30T09", 1),  # starts in a year the snapshot lacks; most stamps are unseen
    ("1981-01-01T20", "1981-12-31T23", 2),  # the last windows reach the 1982 store, which is recorded absent
    ("1980-06-01T00", "1980-06-02T00", 3),  # a present store that holds none of the stamps
    ("1982-03-01T00", "1982-03-02T00", 5),  # only the absent store
]
"""Scans over the two stores as (first start, last start, duration in hours)."""
CHUNK_WINDOWS = [FULL_WINDOW, DomainWindow(3, 9, 4, 11), DomainWindow(4, 8, 5, 10)]
"""The whole grid, a window crossing every spatial chunk boundary, and a window inside one spatial chunk."""


def _hours(text: str) -> int:
    """Return a whole hour written as text as a count of hours since 1970-01-01T00."""
    return int(np.datetime64(text, "h").astype(np.int64))


def _precipitation_keys(objects: Mapping[str, bytes]) -> list[str]:
    """Return the sorted precipitation chunk keys among a synthetic store's objects."""
    return sorted(key for key in objects
                  if key.startswith("APCP_surface/") and not key.endswith((".zarray", ".zattrs")))


def _two_store_cache(root: Path, synthetic_store: Store, synthetic_cache: Put,
                     missing: Mapping[int, Sequence[str]] | None = None) -> ChunkCache:
    """Cache the stores of ``STORES``, record the 1982 store absent, and leave every other year out of the snapshot."""
    rng = np.random.default_rng(20260913)
    cache = ChunkCache(root)
    snapshot: dict[int, dict[str, str] | None] = {1982: None}
    for year, (first_stamp, length) in STORES.items():
        counts = rng.integers(0, 400, size=(length, ROWS, COLUMNS)).astype(np.int16)
        objects = synthetic_store(year, first_stamp, counts, LATITUDES, LONGITUDES, chunks=CHUNKS)
        snapshot[year] = synthetic_cache(cache, year, objects, missing=(missing or {}).get(year, ()))
    cache.write_snapshot(snapshot)
    return cache


def _brute_force_chunks(first_start: str, last_start: str, duration: int,
                        window: DomainWindow) -> dict[int, list[str]]:
    """Walk every stamp of every window and collect, store by store, the chunks holding the stamp inside the window."""
    stores = {year: (_hours(first_stamp), length) for year, (first_stamp, length) in STORES.items()}
    found: dict[int, set[str]] = {}
    for start in range(_hours(first_start), _hours(last_start) + 1):
        for stamp in range(start + 1, start + duration + 1):
            for year, (store_first, length) in stores.items():
                index = stamp - store_first
                if not 0 <= index < length:
                    continue
                for row in range(window.lat_start, window.lat_stop):
                    for column in range(window.lon_start, window.lon_stop):
                        found.setdefault(year, set()).add(
                            f"APCP_surface/{index // CHUNKS[0]}.{row // CHUNKS[1]}.{column // CHUNKS[2]}")
    return {year: sorted(keys) for year, keys in sorted(found.items())}


def _reader_chunks(cache: ChunkCache, first_start: str, last_start: str, duration: int,
                   window: DomainWindow) -> dict[int, list[str]]:
    """Read every stamp of the windows with a StampReader; return the precipitation chunks it read, by store."""
    reader = StampReader(cache, window)
    stamp, last_stamp = np.datetime64(first_start, "s") + HOUR, np.datetime64(last_start, "s") + duration * HOUR
    while stamp <= last_stamp:
        reader.frame(stamp)
        stamp = stamp + HOUR
    found: dict[int, set[str]] = {}
    for year, key, _ in reader.input_entries():
        if key.startswith("APCP_surface/"):
            found.setdefault(year, set()).add(key)
    return {year: sorted(keys) for year, keys in sorted(found.items())}


@pytest.mark.parametrize(("text", "expected"), [
    ("1979-02-01T00", "1979-02-01T00:00:00"),
    ("1980-02-29T05:00", "1980-02-29T05:00:00"),
    ("2024-12-31T23:00:00", "2024-12-31T23:00:00"),
    ("1969-12-31T23", "1969-12-31T23:00:00"),
])
def test_parse_hour_reads_each_form_of_a_whole_hour(text: str, expected: str) -> None:
    """An hour written to the hour, the minute, or the second parses to the same ``datetime64[s]`` value."""
    parsed = parse_hour(text)
    assert isinstance(parsed, np.datetime64) and parsed.dtype == np.dtype("datetime64[s]")
    assert str(parsed) == expected
    assert parse_hour(expected[:13]) == parse_hour(expected[:16]) == parse_hour(expected) == parsed


HOUR_REJECTIONS: list[tuple[object, str]] = [
    *[(text, "written YYYY-MM-DDTHH") for text in (
        "1980-01-01", "1980-01-01 00", "1980-01-01T0", "1980-1-01T00", "80-01-01T00", "+1980-01-01T00",
        " 1980-01-01T00", "1980-01-01T00\n", "1980-01-01t00", "1980-01-01T00Z", "1980-01-01T00:00:00+00:00",
        "1980-01-01T00:00:00.000", "1980-01-01T00:00:00:00", "")],
    *[(text, "not a time on the calendar") for text in (
        "1981-02-29T00", "1980-13-01T00", "1980-01-32T00", "1980-01-01T24", "1980-01-01T23:60",
        "1980-01-01T23:59:60")],
    *[(text, "not a whole hour") for text in ("1980-01-01T00:30", "1980-06-18T07:00:01", "1980-12-31T23:59:59")],
    *[(value, "written YYYY-MM-DDTHH") for value in (
        None, 1980, b"1980-01-01T00", np.datetime64("1980-01-01T00", "s"))],
]


@pytest.mark.parametrize(("text", "message"), HOUR_REJECTIONS)
def test_parse_hour_refuses_other_forms_impossible_times_and_parts_of_hours(text: object, message: str) -> None:
    """Only the three text forms are read, and only when they name a whole hour on the calendar."""
    with pytest.raises(ValueError, match=message):
        parse_hour(text)  # type: ignore[arg-type]


def test_scan_year_counts_its_windows_and_the_stamps_they_read() -> None:
    """Window counts equal the hours from the first start through the last; stamps run D hours past the last start."""
    leap = ScanYear(1980, "1980-01-01T00", "1980-12-31T23")
    first_year = ScanYear(1979, np.datetime64("1979-02-01T00", "h"), np.datetime64("1979-12-31T23:00:00", "s"))
    one_hour = ScanYear(np.int64(2024), np.datetime64("2024-06-18T00", "s"), "2024-06-18T00:00")
    for year, windows in ((leap, 8784), (first_year, 8016), (one_hour, 1)):
        assert year.window_count == len(np.arange(year.first_start, year.last_start + HOUR, HOUR)) == windows
        assert year.first_start.dtype == year.last_start.dtype == np.dtype("datetime64[s]")
        assert type(year.year) is int
    assert leap.first_stamp == np.datetime64("1980-01-01T01", "s")
    assert leap.last_stamp(72) == np.datetime64("1981-01-03T23", "s")
    assert leap.first_stamp.dtype == leap.last_stamp(72).dtype == np.dtype("datetime64[s]")
    assert first_year.first_stamp == np.datetime64("1979-02-01T01", "s")
    assert first_year.last_stamp(1) == np.datetime64("1980-01-01T00", "s")
    assert one_hour.first_stamp == one_hour.last_stamp(1) == np.datetime64("2024-06-18T01", "s")
    assert one_hour.last_stamp(np.int16(32767)) == np.datetime64("2024-06-18T00", "s") + 32767 * HOUR
    assert ScanYear(1980, np.datetime64("1980-01-01"), "1980-12-31T23:00:00") == leap
    assert len({leap, ScanYear(1980, "1980-01-01T00:00", np.datetime64("1980-12-31T23", "h"))}) == 1


SHORT_YEAR = ScanYear(1980, "1980-06-01T00", "1980-06-02T00")
SCAN_YEAR_REJECTIONS: list[tuple[str, Callable[[], object]]] = [
    ("three-digit-year", lambda: ScanYear(980, "1980-06-01T00", "1980-06-02T00")),
    ("boolean-year", lambda: ScanYear(True, "1980-06-01T00", "1980-06-02T00")),
    ("float-year", lambda: ScanYear(1980.0, "1980-06-01T00", "1980-06-02T00")),
    ("text-year", lambda: ScanYear("1980", "1980-06-01T00", "1980-06-02T00")),
    ("first-start-in-the-previous-year", lambda: ScanYear(1980, "1979-12-31T23", "1980-01-01T05")),
    ("last-start-in-the-next-year", lambda: ScanYear(1980, "1980-12-31T00", "1981-01-01T00")),
    ("last-start-before-the-first", lambda: ScanYear(1980, "1980-06-02T00", "1980-06-01T23")),
    ("start-within-an-hour", lambda: ScanYear(1980, np.datetime64("1980-06-01T00:30", "m"), "1980-06-02T00")),
    ("start-with-milliseconds", lambda: ScanYear(1980, np.datetime64("1980-06-01T00:00:00.5", "ms"), "1980-06-02T00")),
    ("start-not-a-time", lambda: ScanYear(1980, np.datetime64("NaT", "s"), "1980-06-02T00")),
    ("python-datetime-start", lambda: ScanYear(1980, np.datetime64("1980-06-01T00", "s").item(), "1980-06-02T00")),
    ("start-with-a-space", lambda: ScanYear(1980, "1980-06-01 00", "1980-06-02T00")),
    ("zero-duration", lambda: SHORT_YEAR.last_stamp(0)),
    ("duration-beyond-int16", lambda: SHORT_YEAR.last_stamp(32768)),
    ("boolean-duration", lambda: SHORT_YEAR.last_stamp(True)),
    ("float-duration", lambda: SHORT_YEAR.last_stamp(72.0)),
]


@pytest.mark.parametrize("build", [build for _, build in SCAN_YEAR_REJECTIONS],
                         ids=[name for name, _ in SCAN_YEAR_REJECTIONS])
def test_scan_year_rejects_invalid_fields_and_durations(build: Callable[[], object]) -> None:
    """Years have four digits, starts are whole hours of that year in order, and durations lie in 1..32767."""
    with pytest.raises(ValueError):
        build()


def _brute_force_years(first_start: str, last_start: str) -> list[tuple[int, np.datetime64, np.datetime64, int]]:
    """Group every hourly start from the first through the last by calendar year, as (year, first, last, count)."""
    starts = np.arange(np.datetime64(first_start, "s"), np.datetime64(last_start, "s") + HOUR, HOUR)
    years, first_index, counts = np.unique(starts.astype("datetime64[Y]"), return_index=True, return_counts=True)
    return [(int(str(year)), starts[index], starts[index + count - 1], int(count))
            for year, index, count in zip(years, first_index, counts)]


@pytest.mark.parametrize(("first_start", "last_start"), [
    ("1979-02-01T00", "2024-12-31T23"),
    ("1979-02-01T00", "1982-03-04T05"),
    ("1980-03-01T00", "1980-03-01T23"),
    ("1980-06-18T07", "1980-06-18T07"),
    ("1980-12-31T23", "1981-01-01T00"),
    ("1980-01-01T00", "1981-12-31T23"),
], ids=["published-record", "partial-first-and-last-years", "within-one-year", "one-hour", "one-hour-each-side",
        "whole-years"])
def test_scan_years_put_every_start_in_its_calendar_year(first_start: str, last_start: str) -> None:
    """Years run from the first start or January 1 to the last start or December 31 and hold every start once."""
    years = scan_years(first_start, last_start)
    assert all(type(year) is ScanYear for year in years)
    expected = _brute_force_years(first_start, last_start)
    assert [(year.year, year.first_start, year.last_start, year.window_count) for year in years] == expected
    assert scan_years(np.datetime64(first_start, "h"), np.datetime64(last_start, "s")) == years


@pytest.mark.parametrize(("first_start", "last_start"), [
    ("1980-06-02T00", "1980-06-01T23"),
    ("1980-06-01T00:30", "1980-06-02T00"),
    ("1980-06-01T00", np.datetime64("1980-06-02T00:00:01", "s")),
    (np.datetime64("NaT", "s"), "1980-06-02T00"),
    ("0999-12-31T23", "1980-06-02T00"),
    ("1980-06-01T00", np.datetime64("9999-12-31T23", "s") + 2 * HOUR),
    (1980, "1980-06-02T00"),
    ("1980-06-01", "1980-06-02T00"),
], ids=["last-before-first", "text-within-an-hour", "value-within-an-hour", "not-a-time", "year-before-1000",
        "year-after-9999", "integer", "date-only"])
def test_scan_years_reject_invalid_starts(first_start: object, last_start: object) -> None:
    """Starts are whole hours in the years 1000 through 9999, and the last is not before the first."""
    with pytest.raises(ValueError):
        scan_years(first_start, last_start)  # type: ignore[arg-type]


def _brute_force_store_years(first_start: str, last_start: str, duration: int) -> list[int]:
    """Walk the stamps of every window and return the calendar years they lie in."""
    starts = np.arange(np.datetime64(first_start, "s"), np.datetime64(last_start, "s") + HOUR, HOUR)
    stamps = starts[:, None] + np.arange(1, duration + 1) * HOUR
    return [int(str(year)) for year in np.unique(stamps.astype("datetime64[Y]"))]


@pytest.mark.parametrize(("first_start", "last_start", "duration", "expected"), [
    ("1980-12-31T00", "1980-12-31T23", 72, [1980, 1981]),
    ("1980-12-31T00", "1980-12-31T00", 23, [1980]),
    ("1980-12-31T00", "1980-12-31T00", 24, [1980, 1981]),
    ("1979-12-31T23", "1980-01-01T05", 3, [1980]),
    ("1980-06-18T07", "1980-06-18T07", 1, [1980]),
    ("1979-02-01T00", "1981-06-30T12", 72, [1979, 1980, 1981]),
    ("1980-01-01T00", "1980-01-01T00", 32767, [1980, 1981, 1982, 1983]),
], ids=["last-year-reads-the-next-year", "last-stamp-ends-the-year", "last-stamp-opens-the-next-store",
        "first-start-year-holds-no-stamp", "one-hour", "first-year-starts-mid-year", "longest-window"])
def test_touched_store_years_are_the_years_of_every_stamp_read(first_start: str, last_start: str, duration: int,
                                                               expected: list[int]) -> None:
    """Store years run from the year of ``first_start + 1 h`` through the year of ``last_start + D h``."""
    assert touched_store_years(first_start, last_start, duration) == expected
    assert _brute_force_store_years(first_start, last_start, duration) == expected


@pytest.mark.parametrize(("first_start", "last_start", "duration"), [
    ("1980-06-01T00", "1980-06-02T00", 0),
    ("1980-06-01T00", "1980-06-02T00", 32768),
    ("1980-06-01T00", "1980-06-02T00", True),
    ("1980-06-01T00", "1980-06-02T00", 72.0),
    ("1980-06-01T00", "1980-06-02T00", "72"),
    ("1980-06-02T01", "1980-06-02T00", 72),
    ("1980-06-01T00:30", "1980-06-02T00", 72),
    ("1980-06-01T00", np.datetime64("9999-12-31T23", "s"), 1),
], ids=["zero-duration", "duration-beyond-int16", "boolean-duration", "float-duration", "text-duration",
        "last-before-first", "start-within-an-hour", "stamps-after-9999"])
def test_touched_store_years_reject_invalid_arguments(first_start: object, last_start: object,
                                                      duration: object) -> None:
    """Durations lie in 1..32767, starts are whole hours in order, and every stamp lies before the year 10000."""
    with pytest.raises(ValueError):
        touched_store_years(first_start, last_start, duration)  # type: ignore[arg-type]


def test_planning_the_published_record_window_starts() -> None:
    """The published window starts split into 46 years and 402,504 windows, and their 72-hour windows read 47 stores."""
    years = scan_years("1979-02-01T00", "2024-12-31T23")
    assert (len(years), sum(year.window_count for year in years)) == (46, 402504)
    assert years[0] == ScanYear(1979, "1979-02-01T00", "1979-12-31T23")
    assert years[1] == ScanYear(1980, "1980-01-01T00", "1980-12-31T23")
    assert years[-1] == ScanYear(2024, "2024-01-01T00", "2024-12-31T23")
    assert touched_store_years("1979-02-01T00", "2024-12-31T23", 72) == list(range(1979, 2026))
    assert scan_years("1980-06-18T07", "1980-06-18T07:00:00") == [ScanYear(1980, "1980-06-18T07", "1980-06-18T07")]


def test_scan_chunk_keys_hold_every_stamp_the_windows_read(tmp_path: Path, synthetic_store: Store,
                                                          synthetic_cache: Put) -> None:
    """Planned keys equal a walk over every window's stamps and the chunks a StampReader reads for those stamps."""
    cache = _two_store_cache(tmp_path, synthetic_store, synthetic_cache)
    for first_start, last_start, duration in CHUNK_CASES:
        for window in CHUNK_WINDOWS:
            case = (first_start, last_start, duration, window)
            keys = scan_chunk_keys(cache, window, first_start, last_start, duration)
            assert keys == _brute_force_chunks(first_start, last_start, duration, window), case
            assert keys == _reader_chunks(cache, first_start, last_start, duration, window), case
            assert list(keys) == sorted(keys), case
            assert set(keys) <= set(touched_store_years(first_start, last_start, duration)), case
    assert scan_chunk_keys(cache, DomainWindow(4, 8, 5, 10), "1980-12-31T20", "1980-12-31T23", 6) == {
        1980: ["APCP_surface/3.1.1"], 1981: ["APCP_surface/0.1.1"]}
    assert list(scan_chunk_keys(cache, FULL_WINDOW, "1981-01-01T20", "1981-12-31T23", 2)) == [1981]
    assert scan_chunk_keys(cache, FULL_WINDOW, "1980-06-01T00", "1980-06-02T00", 3) == {}
    assert scan_chunk_keys(cache, FULL_WINDOW, "1982-03-01T00", "1982-03-02T00", 5) == {}
    typed = scan_chunk_keys(cache, FULL_WINDOW, np.datetime64("1980-12-31T20", "h"),
                            np.datetime64("1980-12-31T23:00", "m"), np.int16(6))
    assert typed == scan_chunk_keys(cache, FULL_WINDOW, "1980-12-31T20", "1980-12-31T23", 6)


def test_scan_chunk_keys_need_every_store_year_of_the_stamps_in_the_snapshot(tmp_path: Path, synthetic_store: Store,
                                                                             synthetic_cache: Put) -> None:
    """A year missing from the snapshot raises a plain LookupError naming every such year; absent stores do not."""
    cache = _two_store_cache(tmp_path / "stores", synthetic_store, synthetic_cache)
    for first_start, last_start, duration, missing in [
        ("1979-12-31T22", "1980-12-31T00", 1, [1979]),
        ("1982-12-31T23", "1982-12-31T23", 2, [1983]),
        ("1979-12-31T00", "1983-01-01T00", 72, [1979, 1983]),
    ]:
        with pytest.raises(LookupError, match=re.escape(str(missing))) as raised:
            scan_chunk_keys(cache, FULL_WINDOW, first_start, last_start, duration)
        assert type(raised.value) is LookupError
    with pytest.raises(LookupError, match=re.escape("[1980]")) as raised:
        scan_chunk_keys(ChunkCache(tmp_path / "never-probed"), FULL_WINDOW, "1980-06-01T00", "1980-06-02T00", 1)
    assert type(raised.value) is LookupError
    assert scan_chunk_keys(cache, FULL_WINDOW, "1982-12-31T00", "1982-12-31T22", 1) == {}


@pytest.mark.parametrize("key", [".zmetadata", "latitude/0", "longitude/0", "time/2"])
def test_scan_chunk_keys_need_the_metadata_and_coordinates_of_every_store_read(tmp_path: Path, synthetic_store: Store,
                                                                               synthetic_cache: Put, key: str) -> None:
    """An uncached metadata object or coordinate chunk raises MissingChunkError once every year is in the snapshot."""
    cache = _two_store_cache(tmp_path, synthetic_store, synthetic_cache, missing={1981: [key]})
    assert list(scan_chunk_keys(cache, FULL_WINDOW, "1980-12-30T10", "1980-12-30T20", 6)) == [1980]
    with pytest.raises(MissingChunkError, match=re.escape(f"1981.zarr/{key}")):
        scan_chunk_keys(cache, FULL_WINDOW, "1980-12-31T20", "1980-12-31T23", 6)
    with pytest.raises(LookupError, match=re.escape("[1983]")) as raised:
        scan_chunk_keys(cache, FULL_WINDOW, "1981-01-01T00", "1982-12-31T23", 2)
    assert type(raised.value) is LookupError


def test_scan_chunk_keys_refuse_stores_they_cannot_plan(tmp_path: Path, synthetic_store: Store,
                                                        synthetic_cache: Put) -> None:
    """A store whose time chunk crosses the year boundary, or whose metadata changed, raises ValueError."""
    counts = np.zeros((10, ROWS, COLUMNS), dtype=np.int16)
    for year in (1980, 1981):
        cache = ChunkCache(tmp_path / f"crossing-{year}")
        snapshot: dict[int, dict[str, str] | None] = {1980: None, 1981: None}
        objects = synthetic_store(year, "1980-12-31T20", counts, LATITUDES, LONGITUDES, chunks=CHUNKS)
        snapshot[year] = synthetic_cache(cache, year, objects)
        cache.write_snapshot(snapshot)
        with pytest.raises(ValueError, match=f"{year} store"):
            scan_chunk_keys(cache, FULL_WINDOW, "1980-12-31T18", "1980-12-31T20", 6)
    cache = _two_store_cache(tmp_path / "changed", synthetic_store, synthetic_cache)
    changed = cache.read_snapshot()
    changed[1981] = {"zmetadata_sha256": "0" * 64, "etag": "", "last_modified": ""}
    cache.write_snapshot(changed)
    assert list(scan_chunk_keys(cache, FULL_WINDOW, "1980-12-30T10", "1980-12-30T20", 6)) == [1980]
    with pytest.raises(ValueError, match=re.escape("probe_stores([1981], refresh=True)")):
        scan_chunk_keys(cache, FULL_WINDOW, "1980-12-31T20", "1980-12-31T23", 6)


def test_scan_chunk_keys_reject_invalid_arguments(tmp_path: Path, synthetic_store: Store, synthetic_cache: Put) -> None:
    """The cache, window, starts, and duration are checked, and the window must fit every store read."""
    cache = _two_store_cache(tmp_path, synthetic_store, synthetic_cache)
    calls: list[tuple[str, Callable[[], object]]] = [
        ("ChunkCache", lambda: scan_chunk_keys(tmp_path, FULL_WINDOW, "1980-12-31T00", "1980-12-31T01", 6)),
        ("DomainWindow", lambda: scan_chunk_keys(cache, (0, ROWS, 0, COLUMNS), "1980-12-31T00", "1980-12-31T01", 6)),
        ("whole hour", lambda: scan_chunk_keys(cache, FULL_WINDOW, "1980-12-31T00:30", "1980-12-31T01", 6)),
        ("precedes", lambda: scan_chunk_keys(cache, FULL_WINDOW, "1980-12-31T02", "1980-12-31T01", 6)),
        ("duration_h", lambda: scan_chunk_keys(cache, FULL_WINDOW, "1980-12-31T00", "1980-12-31T01", 0)),
        ("extends beyond", lambda: scan_chunk_keys(cache, DomainWindow(0, ROWS + 1, 0, COLUMNS), "1980-12-31T00",
                                                   "1980-12-31T01", 6)),
    ]
    for message, call in calls:
        with pytest.raises(ValueError, match=message):
            call()


def test_scan_chunk_keys_for_the_first_and_last_years_of_the_published_record(tmp_path: Path, synthetic_store: Store,
                                                                               synthetic_cache: Put) -> None:
    """In 144-stamp time chunks, 1979 reads 56, 2024 reads 61, and each spills one into the next store."""
    cache = ChunkCache(tmp_path)
    latitudes, longitudes = 47.0 + 0.00833 * np.arange(7), -122.5 + 0.00833 * np.arange(3)
    snapshot: dict[int, dict[str, str] | None] = {}
    for year, first_stamp, stamps in [(1979, "1979-02-01T00", 8016), (1980, "1980-01-01T00", 8784),
                                      (2024, "2024-01-01T00", 8784), (2025, "2025-01-01T00", 8760)]:
        objects = synthetic_store(year, first_stamp, np.zeros((stamps, 7, 3), dtype=np.int16), latitudes, longitudes,
                                  chunks=(144, 1, 1))
        snapshot[year] = synthetic_cache(cache, year, objects, missing=_precipitation_keys(objects))
    cache.write_snapshot(snapshot)
    window = DomainWindow(0, 7, 0, 3)
    first = scan_chunk_keys(cache, window, "1979-02-01T00", "1979-12-31T23", 72)
    last = scan_chunk_keys(cache, window, "2024-01-01T00", "2024-12-31T23", 72)
    assert {year: len(keys) for year, keys in first.items()} == {1979: 56 * 21, 1980: 21}
    assert {year: len(keys) for year, keys in last.items()} == {2024: 61 * 21, 2025: 21}
    opening = sorted(f"APCP_surface/0.{row}.{column}" for row in range(7) for column in range(3))
    assert first[1980] == last[2025] == opening
    assert uncached_objects(cache, last) == 61 * 21 + 21


def test_uncached_objects_count_what_is_neither_cached_nor_recorded_absent(tmp_path: Path, synthetic_store: Store,
                                                                            synthetic_cache: Put) -> None:
    """The count falls as chunks are cached or recorded absent, counts each object once, and sees a vanished file."""
    counts = np.random.default_rng(20260913).integers(0, 400, size=(39, ROWS, COLUMNS)).astype(np.int16)
    objects = synthetic_store(1980, "1980-12-30T09", counts, LATITUDES, LONGITUDES, chunks=CHUNKS)
    cache = ChunkCache(tmp_path / "store")
    cache.write_snapshot({1980: synthetic_cache(cache, 1980, objects, missing=_precipitation_keys(objects))})
    plan = scan_chunk_keys(cache, DomainWindow(3, 9, 4, 11), "1980-12-30T10", "1980-12-31T22", 1)
    keys = plan[1980]
    assert len(keys) == 36 and uncached_objects(cache, plan) == 36
    for key in keys[:10]:
        cache.put_object(1980, key, objects[key], "", "")
    for key in keys[10:15]:
        cache.record_absent(1980, key)
    assert uncached_objects(cache, plan) == 21
    assert uncached_objects(cache, {1980: keys + keys[20:], 1981: []}) == 21
    cache.object_path(1980, keys[0]).unlink()
    assert uncached_objects(cache, plan) == 22
    for key in [keys[0], *keys[15:]]:
        cache.put_object(1980, key, objects[key], "", "")
    assert uncached_objects(cache, plan) == 0
    assert uncached_objects(cache, {}) == 0
    assert uncached_objects(ChunkCache(tmp_path / "empty"), {1981: ("APCP_surface/0.0.0",), 1980: keys[:2]}) == 3


@pytest.mark.parametrize(("year_keys", "message"), [
    ([(1980, ["APCP_surface/0.0.0"])], "mapping"),
    ({1980: "APCP_surface/0.0.0"}, "single string"),
    ({980: ["APCP_surface/0.0.0"]}, "four digits"),
    ({"1980": ["APCP_surface/0.0.0"]}, "integer"),
    ({True: ["APCP_surface/0.0.0"]}, "integer"),
    ({1980: ["APCP_surface\\0.0.0"]}, "separators"),
    ({1980: ["APCP_surface/../0.0.0"]}, "segment"),
    ({1980: [7]}, "non-empty string"),
], ids=["not-a-mapping", "keys-as-one-string", "three-digit-year", "text-year", "boolean-year", "backslash-key",
        "parent-segment-key", "integer-key"])
def test_uncached_objects_reject_invalid_plans(tmp_path: Path, year_keys: object, message: str) -> None:
    """Plans map four-digit store years to collections of valid object keys, and the cache must be a ChunkCache."""
    with pytest.raises(ValueError, match=message):
        uncached_objects(ChunkCache(tmp_path), year_keys)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="ChunkCache"):
        uncached_objects(tmp_path, {1980: ["APCP_surface/0.0.0"]})  # type: ignore[arg-type]


SCAN_LATITUDES = 46.5 + 0.00833 * np.arange(28)
SCAN_LONGITUDES = -121.9 + 0.00833 * np.arange(36)
SCAN_CHUNKS = (12, 8, 10)
SCAN_STORES = {1980: ("1980-12-30T00", 47), 1981: ("1981-01-01T00", 36)}
"""Stores of the year-scan tests as (first stamp, stamp count); no store holds the unseen stamp 1980-12-31T23."""
ABSENT_KEY = "APCP_surface/2.1.2"
"""A 1980 chunk recorded absent: stamps 1980-12-31T00 through T11 over grid rows 6-13 and columns 17-26."""
FILLED_STAMPS = {1980: [15], 1981: [1]}
"""Time indices of stamps whose every cell holds the fill value: 1980-12-30T15 and 1981-01-01T01."""
FILL_CELLS = {1981: [(0, 7, 8), (2, 22, 6)]}
"""Single fill cells as (time, latitude, longitude) store indices, on valid cells of 1981-01-01T00 and T02."""
BOUNDARY_CLASSES = {"1980-12-31T23": "missing", "1981-01-01T00": "partial", "1981-01-01T01": "missing",
                    "1981-01-01T02": "partial"}
"""A missing and a partial stamp on each side of the boundary between the hours of 1980 and those of 1981."""
SCAN_1980 = ScanYear(1980, "1980-12-30T10", "1980-12-31T23")
SCAN_1981 = ScanYear(1981, "1981-01-01T00", "1981-01-01T20")
DURATION = 6
BINARY_MASK = np.array([
    [False, True, True, True, False, False, False],
    [True, True, True, True, True, False, False],
    [True, True, True, True, True, True, False],
    [False, True, True, True, True, True, True],
    [False, False, True, True, True, True, False],
])
FRACTION_WEIGHTS = np.array([
    [0.0, 0.12, 0.47, 0.63, 0.21, 0.0, 0.0],
    [0.33, 1.0, 1.0, 1.0, 0.86, 0.09, 0.0],
    [0.58, 1.0, 1.0, 1.0, 1.0, 0.71, 0.0],
    [0.36, 1.0, 1.0, 1.0, 1.0, 1.0, 0.44],
    [0.0, 0.62, 1.0, 1.0, 1.0, 0.93, 0.15],
    [0.0, 0.0, 0.27, 0.38, 0.52, 0.11, 0.0],
])
"""A 6 by 7 area-fraction kernel that fits the FFT size of the 5 by 7 binary kernel on the 24 by 30 grid."""
WIDE_FRACTION_WEIGHTS = np.array([
    [0.0, 0.18, 0.54, 0.77, 0.69, 0.41, 0.08, 0.0, 0.0],
    [0.29, 1.0, 1.0, 1.0, 1.0, 1.0, 0.83, 0.35, 0.0],
    [0.12, 0.96, 1.0, 1.0, 1.0, 1.0, 1.0, 0.72, 0.06],
    [0.0, 0.23, 0.61, 0.88, 0.94, 0.57, 0.31, 0.14, 0.0],
])
"""A 4 by 9 area-fraction kernel two columns wider than the binary kernel, beyond the slack of the binary FFT size."""
SUMMARY_FIELDS = {"n_missing_stamps", "n_partial_stamps", "fft_direct_gate", "home_identity_gate",
                  "fft_direct_gate_binary", "fft_direct_gate_fraction", "home_identity_gate_binary",
                  "home_identity_gate_fraction", "input_entries", "inputs_fingerprint", "environment"}


def _containing(valid: np.ndarray, support: np.ndarray) -> np.ndarray:
    """Return the placements whose every support cell lies on a valid cell, by direct comparison of windows."""
    windows = np.lib.stride_tricks.sliding_window_view(valid, support.shape)
    return np.all(windows | ~support, axis=(2, 3))


def _scan_geometry(fraction_weights: np.ndarray, fraction_home: tuple[int, int]) -> ScanGeometry:
    """Return the 24 by 30 year-scan geometry over store rows 2-25 and columns 3-32 with an area-fraction kernel."""
    valid = np.ones((24, 30), dtype=bool)
    valid[0, :4] = valid[:3, 0] = valid[20:, 26:] = False
    valid[12, 4] = valid[5, 21] = valid[17, 9] = valid[3, 14] = False
    binary_full = _containing(valid, BINARY_MASK)
    lattice = np.zeros(binary_full.shape, dtype=bool)
    lattice[::4, ::4] = True
    grid = GeometryGrid(lat_index0=2, lon_index0=3, rows=24, columns=30, lat_first=float(SCAN_LATITUDES[2]),
                        lon_first=float(SCAN_LONGITUDES[3]), resolution_x=0.00833, resolution_y=0.00833)
    return ScanGeometry(
        grid=grid, domain=SourceFile("transposition-domain.geojson", hashlib.sha256(b"domain").hexdigest()),
        watershed=SourceFile("watershed-boundary.geojson", hashlib.sha256(b"watershed").hexdigest()),
        probe=GeometryProbe(1980, "1980-05-01T00:00:00", "1980-05-04T00:00:00", 73), valid_cells=valid,
        binary=BinaryKernel(BINARY_MASK, 9, 11, binary_full, binary_full & lattice),
        fraction=FractionKernel(fraction_weights, fraction_home[0], fraction_home[1], float(fraction_weights.sum()),
                            _containing(valid, fraction_weights > 0.0)),
        watershed_centroid=(-121.78, 46.62))


GEOMETRIES = {"shared": _scan_geometry(FRACTION_WEIGHTS, (8, 10)),
              "unshared": _scan_geometry(WIDE_FRACTION_WEIGHTS, (10, 12))}


def _same_bits(first: np.ndarray, second: np.ndarray) -> bool:
    """Return True when two arrays have one dtype and shape and identical bytes."""
    first, second = np.ascontiguousarray(first), np.ascontiguousarray(second)
    return first.dtype == second.dtype and first.shape == second.shape and first.tobytes() == second.tobytes()


def _same_table(first: Any, second: Any) -> bool:
    """Return True when two tables have the candidate schema and columns with identical bytes."""
    return (first.schema.equals(CANDIDATE_SCHEMA) and second.schema.equals(CANDIDATE_SCHEMA)
            and all(_same_bits(first.column(name).to_numpy(), second.column(name).to_numpy())
                    for name in CANDIDATE_SCHEMA.names))


def _scan_counts() -> dict[int, np.ndarray]:
    """Return seeded counts of the year-scan stores with scattered fill cells, filled stamps, and single fill cells."""
    rng = np.random.default_rng(20260913)
    counts: dict[int, np.ndarray] = {}
    for year, (_, length) in SCAN_STORES.items():
        values = rng.integers(0, 400, size=(length, len(SCAN_LATITUDES), len(SCAN_LONGITUDES))).astype(np.int16)
        for index in rng.choice(length, size=length // 4, replace=False):
            rows = rng.integers(0, len(SCAN_LATITUDES), 3)
            values[index, rows, rng.integers(0, len(SCAN_LONGITUDES), 3)] = FILL_VALUE
        values[FILLED_STAMPS[year]] = FILL_VALUE
        for index, row, column in FILL_CELLS.get(year, ()):
            values[index, row, column] = FILL_VALUE
        counts[year] = values
    return counts


def _scan_cache(root: Path, synthetic_store: Store, synthetic_cache: Put, unprobed: Sequence[int] = (),
                missing: Mapping[int, Sequence[str]] | None = None,
                ) -> tuple[ChunkCache, dict[int, dict[str, bytes]], dict[int, np.ndarray]]:
    """Cache the year-scan stores with the absent chunk; snapshot every store year not listed as unprobed."""
    counts = _scan_counts()
    cache = ChunkCache(root)
    objects: dict[int, dict[str, bytes]] = {}
    snapshot: dict[int, dict[str, str] | None] = {}
    for year, (first_stamp, _) in SCAN_STORES.items():
        objects[year] = synthetic_store(year, first_stamp, counts[year], SCAN_LATITUDES, SCAN_LONGITUDES,
                                        chunks=SCAN_CHUNKS)
        entry = synthetic_cache(cache, year, objects[year], absent=[ABSENT_KEY] if year == 1980 else [],
                                missing=(missing or {}).get(year, ()))
        if year not in unprobed:
            snapshot[year] = entry
    cache.write_snapshot(snapshot)
    return cache, objects, counts


def _scan_frames(counts: Mapping[int, np.ndarray]) -> dict[np.datetime64, np.ndarray]:
    """Return every stored stamp's counts over the grid window, with the absent chunk's cells read as fill."""
    time_chunk, row_chunk, column_chunk = (int(part) for part in ABSENT_KEY.split("/")[1].split("."))
    frames: dict[np.datetime64, np.ndarray] = {}
    for year, (first_stamp, length) in SCAN_STORES.items():
        values = counts[year].copy()
        if year == 1980:
            t, y, x = SCAN_CHUNKS
            values[time_chunk * t : (time_chunk + 1) * t, row_chunk * y : (row_chunk + 1) * y,
                   column_chunk * x : (column_chunk + 1) * x] = FILL_VALUE
        for index in range(length):
            frames[np.datetime64(first_stamp, "s") + index * HOUR] = values[index, 2:26, 3:33]
    return frames


def _stamp_class(frame: np.ndarray | None, valid: np.ndarray) -> str:
    """Classify one stamp from its counts under the missing-data rule."""
    if frame is None:
        return "missing"
    n_nan = int(np.count_nonzero((frame == FILL_VALUE) & valid))
    if n_nan >= int(valid.sum()):
        return "missing"
    return "partial" if n_nan else "complete"


def _direct_windows(frames: Mapping[np.datetime64, np.ndarray], year: ScanYear, decode: str,
                    valid: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return each window's direct sums in millimetres and its missing and partial stamp counts."""
    fields = np.zeros((year.window_count, *valid.shape))
    missing = np.zeros(year.window_count, dtype=np.int16)
    partial = np.zeros(year.window_count, dtype=np.int16)
    for index in range(year.window_count):
        counts_sum = np.zeros(valid.shape, dtype=np.int64)
        legacy = np.zeros(valid.shape)
        for step in range(1, DURATION + 1):
            frame = frames.get(year.first_start + (index + step) * HOUR)
            kind = _stamp_class(frame, valid)
            missing[index] += kind == "missing"
            partial[index] += kind == "partial"
            if frame is not None:
                fill = frame == FILL_VALUE
                decoded = (frame.astype(np.float64) * SCALE_FACTOR).astype(np.float32).astype(np.float64)
                legacy += np.where(fill, 0.0, decoded)
                counts_sum += np.where(fill, 0, frame.astype(np.int64))
        fields[index] = legacy if decode == "legacy-float32" else counts_sum * SCALE_FACTOR
    return fields, missing, partial


def _composed_columns(geometry: ScanGeometry, fields: np.ndarray, batch_size: int = 24) -> dict[str, np.ndarray]:
    """Apply the placement primitives to window fields batch by batch in the operation order the scan specifies."""
    grid = geometry.grid.shape
    pad = fft_pad_shape(grid, [geometry.binary.shape])
    binary_spectrum = kernel_spectrum(geometry.binary.mask, grid, pad)
    shared = fft_pad_shape(grid, [geometry.binary.shape, geometry.fraction.shape]) == pad
    fraction_spectrum = kernel_spectrum(geometry.fraction.weights, grid,
                                      pad if shared else fft_pad_shape(grid, [geometry.fraction.shape]))
    parts: dict[str, list[np.ndarray]] = {}
    for start in range(0, len(fields), batch_size):
        batch = fields[start : start + batch_size].copy()
        if shared:
            binary_surfaces, fraction_surfaces = correlate_with_kernels(batch, [binary_spectrum, fraction_spectrum])
        else:
            binary_surfaces = correlate_all_placements(batch, binary_spectrum)
            fraction_surfaces = correlate_all_placements(batch, fraction_spectrum)
        full = score_surfaces(binary_surfaces, geometry.binary.valid_full, geometry.binary.home,
                              binary_spectrum.weight_sum)
        stride4 = score_surfaces(binary_surfaces, geometry.binary.valid_stride4, geometry.binary.home, 1.0)
        fraction = score_surfaces(fraction_surfaces, geometry.fraction.valid_full, geometry.fraction.home,
                                fraction_spectrum.weight_sum)
        for suffix, scores in (("binary", full), ("binary_s4", stride4), ("fraction", fraction)):
            if suffix != "binary_s4":
                parts.setdefault(f"home_mean_{suffix}_mm", []).append(scores.home_value)
            parts.setdefault(f"best_mean_{suffix}_mm", []).append(scores.best_value)
            parts.setdefault(f"best_row_{suffix}", []).append(scores.best_row)
            parts.setdefault(f"best_col_{suffix}", []).append(scores.best_col)
    return {name: np.concatenate(values) for name, values in parts.items()}


def _brute_force_best(field: np.ndarray, kernel: np.ndarray, valid: np.ndarray,
                      weight_sum: float) -> tuple[float, int, int, float]:
    """Return the best direct weighted mean over valid placements, its first placement, and the runner-up mean."""
    windows = np.lib.stride_tricks.sliding_window_view(field, kernel.shape)
    means = np.where(valid, np.einsum("rcij,ij->rc", windows, kernel.astype(np.float64)) / weight_sum, -np.inf)
    flat = means.reshape(-1)
    order = np.argsort(-flat, kind="stable")
    best, runner_up = int(order[0]), int(order[1])
    return float(flat[best]), best // valid.shape[1], best % valid.shape[1], float(flat[runner_up])


def _expected_entry_lines(objects: Mapping[int, Mapping[str, bytes]], year: ScanYear) -> list[str]:
    """Return a year scan's input entry lines: each store's metadata and time chunks, and the stamps' chunks."""

    def line(store: int, key: str) -> str:
        digest = "absent" if (store, key) == (1980, ABSENT_KEY) else hashlib.sha256(objects[store][key]).hexdigest()
        return f"{store} {key} {digest}"

    lines: set[str] = set()
    first_hour = _hours(str(year.first_stamp))
    touched = touched_store_years(year.first_start, year.last_start, DURATION)
    for store, (first_stamp, length) in SCAN_STORES.items():
        if store not in touched:
            continue
        lines.add(line(store, ".zmetadata"))
        lines.update(line(store, f"time/{chunk}") for chunk in range(-(-length // SCAN_CHUNKS[0])))
        for step in range(year.window_count + DURATION - 1):
            index = first_hour + step - _hours(first_stamp)
            if 0 <= index < length:
                lines.update(line(store, f"APCP_surface/{index // SCAN_CHUNKS[0]}.{row}.{column}")
                             for row in range(2 // SCAN_CHUNKS[1], 25 // SCAN_CHUNKS[1] + 1)
                             for column in range(3 // SCAN_CHUNKS[2], 32 // SCAN_CHUNKS[2] + 1))
    return sorted(lines)


@pytest.mark.parametrize(("name", "shared", "pads"), [
    ("shared", True, ((30, 36), (30, 36))),
    ("unshared", False, ((30, 36), (27, 40))),
])
def test_scan_spectra_use_the_binary_kernels_own_fft_size(name: str, shared: bool,
                                                          pads: tuple[tuple[int, int], tuple[int, int]]) -> None:
    """The binary size decides a shared transform; an area-fraction kernel beyond its slack uses its own, smaller size."""
    geometry = GEOMETRIES[name]
    spectra = ScanSpectra.for_geometry(geometry)
    assert spectra.shared is shared and (spectra.binary.pad, spectra.fraction.pad) == pads
    assert fft_pad_shape((24, 30), [(5, 7), geometry.fraction.shape]) == ((30, 36) if shared else (30, 40))
    binary = kernel_spectrum(BINARY_MASK, (24, 30), pads[0])
    fraction = kernel_spectrum(geometry.fraction.weights, (24, 30), pads[1])
    for built, direct in ((spectra.binary, binary), (spectra.fraction, fraction)):
        assert _same_bits(built.conj_spectrum, direct.conj_spectrum) and _same_bits(built.kernel, direct.kernel)
        assert (built.weight_sum, built.out_shape) == (direct.weight_sum, direct.out_shape)


def test_scan_spectra_reject_inconsistent_parts() -> None:
    """Spectra are kernel spectra of one grid, and shared is a bool that holds exactly when the FFT sizes agree."""
    shared, unshared = ScanSpectra.for_geometry(GEOMETRIES["shared"]), ScanSpectra.for_geometry(GEOMETRIES["unshared"])
    taller = kernel_spectrum(BINARY_MASK, (25, 30), fft_pad_shape((25, 30), [(5, 7)]))
    assert taller.pad == shared.binary.pad
    calls: list[tuple[str, Callable[[], object]]] = [
        ("KernelSpectrum", lambda: ScanSpectra(BINARY_MASK, shared.fraction, True)),  # type: ignore[arg-type]
        ("KernelSpectrum", lambda: ScanSpectra(shared.binary, None, True)),  # type: ignore[arg-type]
        ("grid", lambda: ScanSpectra(taller, shared.fraction, True)),
        ("bool", lambda: ScanSpectra(shared.binary, shared.fraction, np.True_)),  # type: ignore[arg-type]
        ("bool", lambda: ScanSpectra(shared.binary, shared.fraction, 1)),  # type: ignore[arg-type]
        ("FFT size", lambda: ScanSpectra(unshared.binary, unshared.fraction, True)),
        ("FFT size", lambda: ScanSpectra(shared.binary, shared.fraction, False)),
        ("ScanGeometry", lambda: ScanSpectra.for_geometry(GEOMETRIES["shared"].grid)),  # type: ignore[arg-type]
    ]
    for message, call in calls:
        with pytest.raises(ValueError, match=message):
            call()
    assert isinstance(ScanSpectra(unshared.binary, unshared.fraction, False).fraction, KernelSpectrum)


def test_numeric_environment_names_the_versions_that_decide_the_bits() -> None:
    """The environment maps numpy, pyarrow, stochastics, python, and scipy to the running versions."""
    assert numeric_environment() == {"numpy": np.__version__, "pyarrow": pa.__version__,
                                     "stochastics": stochastics.__version__,
                                     "python": platform.python_version(), "scipy": scipy.__version__}


@pytest.mark.parametrize("decode", ["legacy-float32", "store-declared"])
@pytest.mark.parametrize("name", ["shared", "unshared"])
def test_scan_year_columns_compose_the_placement_primitives_bitwise(tmp_path: Path, synthetic_store: Store,
                                                                   synthetic_cache: Put, name: str,
                                                                   decode: str) -> None:
    """Every column equals the placement primitives applied to directly summed window fields, batch by batch."""
    cache, _, counts = _scan_cache(tmp_path, synthetic_store, synthetic_cache)
    geometry = GEOMETRIES[name]
    frames = _scan_frames(counts)
    spectra = ScanSpectra.for_geometry(geometry)
    for year in (SCAN_1980, SCAN_1981):
        table, _ = scan_year(cache, geometry, spectra, year, DURATION, decode=decode)
        fields, missing, partial = _direct_windows(frames, year, decode, geometry.valid_cells)
        composed = _composed_columns(geometry, fields)
        assert table.schema.equals(CANDIDATE_SCHEMA) and table.num_rows == year.window_count
        starts = table.column("window_start").to_numpy()
        assert _same_bits(starts, np.datetime64(str(year.first_start), "s") + np.arange(year.window_count) * HOUR)
        assert set(table.column("duration_h").to_numpy().tolist()) == {DURATION}
        assert _same_bits(table.column("n_missing_stamps").to_numpy(), missing)
        assert _same_bits(table.column("n_partial_stamps").to_numpy(), partial)
        for column, values in composed.items():
            assert _same_bits(table.column(column).to_numpy(), values), (year.year, column)
        for column, count in (("n_valid_binary", geometry.binary.n_valid_full),
                              ("n_valid_binary_s4", geometry.binary.n_valid_stride4),
                              ("n_valid_fraction", geometry.fraction.n_valid_full)):
            assert set(table.column(column).to_numpy().tolist()) == {count}
    assert missing.max() >= 1 and partial.max() >= 1 and (missing + partial).min() >= 0


@pytest.mark.parametrize("name", ["shared", "unshared"])
def test_scan_year_best_placements_match_brute_force_sums(tmp_path: Path, synthetic_store: Store, synthetic_cache: Put,
                                                          name: str) -> None:
    """Best placements equal direct sums exactly and means agree within 1e-12 relative, on windows without near ties."""
    cache, _, counts = _scan_cache(tmp_path, synthetic_store, synthetic_cache)
    geometry = GEOMETRIES[name]
    frames = _scan_frames(counts)
    spectra = ScanSpectra.for_geometry(geometry)
    binary_weight = float(geometry.binary.cell_count)
    lattices = [("binary", BINARY_MASK, geometry.binary.valid_full, geometry.binary.home, binary_weight),
                ("binary_s4", BINARY_MASK, geometry.binary.valid_stride4, None, binary_weight),
                ("fraction", geometry.fraction.weights, geometry.fraction.valid_full, geometry.fraction.home,
                 geometry.fraction.weight_sum)]
    for year in (SCAN_1980, SCAN_1981):
        table, _ = scan_year(cache, geometry, spectra, year, DURATION)
        fields, _, _ = _direct_windows(frames, year, "legacy-float32", geometry.valid_cells)
        for suffix, kernel, valid, home, weight in lattices:
            means = table.column(f"best_mean_{suffix}_mm").to_numpy()
            rows, columns = table.column(f"best_row_{suffix}").to_numpy(), table.column(f"best_col_{suffix}").to_numpy()
            for index, field in enumerate(fields):
                value, row, column, runner_up = _brute_force_best(field, kernel, valid, weight)
                assert value - runner_up > 1e-9 * max(abs(value), 1.0), (year.year, suffix, index)
                assert (int(rows[index]), int(columns[index])) == (row, column), (year.year, suffix, index)
                assert abs(float(means[index]) - value) <= 1e-12 * max(abs(value), 1.0), (year.year, suffix, index)
            if home is not None:
                height, width = kernel.shape
                direct = np.array([np.sum(field[home[0] : home[0] + height, home[1] : home[1] + width] * kernel)
                                   for field in fields]) / weight
                homes = table.column(f"home_mean_{suffix}_mm").to_numpy()
                assert np.all(np.abs(homes - direct) <= 1e-12 * np.maximum(np.abs(direct), 1.0))


def test_scan_year_counts_each_stamp_toward_the_year_of_the_hour_it_ends(tmp_path: Path, synthetic_store: Store,
                                                                         synthetic_cache: Put) -> None:
    """Stamp tau counts toward the year of tau - 1 h, so the boundary stamps split exactly between 1980 and 1981."""
    cache, _, counts = _scan_cache(tmp_path, synthetic_store, synthetic_cache)
    geometry = GEOMETRIES["shared"]
    valid = geometry.valid_cells
    frames = _scan_frames(counts)
    assert {text: _stamp_class(frames.get(np.datetime64(text, "s")), valid) for text in BOUNDARY_CLASSES} == \
        BOUNDARY_CLASSES
    spectra = ScanSpectra.for_geometry(geometry)
    boundary = set(BOUNDARY_CLASSES)
    counted_boundary: dict[int, set[str]] = {}
    for year in (SCAN_1980, SCAN_1981):
        table, summary = scan_year(cache, geometry, spectra, year, DURATION)
        stamps = [year.first_stamp + step * HOUR for step in range(year.window_count + DURATION - 1)]
        classes = [_stamp_class(frames.get(stamp), valid) for stamp in stamps]
        hour_years = [_hours(str(stamp - HOUR)) for stamp in stamps]
        owners = [int(str(np.datetime64(hour, "h").astype("datetime64[Y]"))) for hour in hour_years]
        expected = tuple(sum(1 for kind, owner in zip(classes, owners) if kind == name and owner == year.year)
                         for name in ("missing", "partial"))
        naive = tuple(sum(1 for kind, stamp in zip(classes, stamps)
                          if kind == name and int(str(stamp.astype("datetime64[Y]"))) == year.year)
                      for name in ("missing", "partial"))
        assert (summary["n_missing_stamps"], summary["n_partial_stamps"]) == expected
        read = {str(stamp)[:13] for stamp in stamps}
        counted_boundary[year.year] = {str(stamp)[:13] for stamp, owner in zip(stamps, owners)
                                       if owner == year.year} & boundary
        assert (read & boundary) >= counted_boundary[year.year]
        _, missing, partial = _direct_windows(frames, year, "legacy-float32", valid)
        assert _same_bits(table.column("n_missing_stamps").to_numpy(), missing)
        assert _same_bits(table.column("n_partial_stamps").to_numpy(), partial)
        if year.year == 1980:
            assert read >= boundary and naive != expected
    assert counted_boundary == {1980: {"1980-12-31T23", "1981-01-01T00"}, 1981: {"1981-01-01T01", "1981-01-01T02"}}


def test_scan_year_summary_records_inputs_gates_and_environment(tmp_path: Path, synthetic_store: Store,
                                                                synthetic_cache: Put) -> None:
    """The summary lists every object read, its fingerprint, both kernels' gates, and the numeric environment."""
    cache, objects, _ = _scan_cache(tmp_path / "cache", synthetic_store, synthetic_cache)
    geometry = GEOMETRIES["shared"]
    spectra = ScanSpectra.for_geometry(geometry)
    for year in (SCAN_1980, SCAN_1981):
        table, summary = scan_year(cache, geometry, spectra, year, DURATION)
        assert set(summary) == SUMMARY_FIELDS
        lines = _expected_entry_lines(objects, year)
        assert summary["input_entries"] == lines and lines == sorted(set(lines))
        assert summary["inputs_fingerprint"] == hashlib.sha256("\n".join(lines).encode("utf-8")).hexdigest()
        for gate, threshold in (("fft_direct_gate", FFT_DIRECT_GATE), ("home_identity_gate", HOME_IDENTITY_GATE)):
            values = (summary[f"{gate}_binary"], summary[f"{gate}_fraction"])
            assert summary[gate] == max(values) and all(type(value) is float and 0.0 <= value <= threshold
                                                        for value in values)
        assert summary["environment"] == numeric_environment()
        assert all(type(summary[name]) is int for name in ("n_missing_stamps", "n_partial_stamps"))
        json.dumps(summary, allow_nan=False)
        write_year_checkpoint(tmp_path / "work", year.year, table, summary)
        loaded, stored = load_year_checkpoint(tmp_path / "work", year.year)
        assert _same_table(loaded, table) and stored["environment"] == summary["environment"]
    assert f"1980 {ABSENT_KEY} absent" in _expected_entry_lines(objects, SCAN_1980)


def test_scan_year_is_independent_of_the_batch_size_and_the_decode_spelling(tmp_path: Path, synthetic_store: Store,
                                                                            synthetic_cache: Put) -> None:
    """Batch sizes give identical tables and summaries; a decode token and its member give identical tables."""
    cache, _, _ = _scan_cache(tmp_path, synthetic_store, synthetic_cache)
    for geometry in GEOMETRIES.values():
        spectra = ScanSpectra.for_geometry(geometry)
        table, summary = scan_year(cache, geometry, spectra, SCAN_1980, DURATION)
        for batch_size in (1, 5, 37, 38, 64):
            other, other_summary = scan_year(cache, geometry, spectra, SCAN_1980, DURATION, batch_size=batch_size)
            assert _same_table(other, table) and other_summary == summary, batch_size
        named, _ = scan_year(cache, geometry, spectra, SCAN_1980, DURATION, decode="legacy-float32")
        assert _same_table(named, table)
        member, _ = scan_year(cache, geometry, spectra, SCAN_1980, DURATION, decode=DecodeConvention.STORE_DECLARED)
        token, _ = scan_year(cache, geometry, spectra, SCAN_1980, DURATION, decode="store-declared", batch_size=7)
        assert _same_table(member, token) and not _same_table(member, table)


def _perturbing(geometry: ScanGeometry, kernel: str, later_batches: bool, calls: list[int]) -> Callable[..., Any]:
    """Return a stand-in for the workspace correlation that the scan calls, shifting one kernel's surfaces afterwards."""
    home = geometry.binary.home if kernel == "binary" else geometry.fraction.home
    correlate = scan._CorrelationWorkspace.correlate

    def shifted(workspace: Any, count: int) -> list[np.ndarray]:
        calls.append(count)
        surfaces = correlate(workspace, count)
        target = surfaces[0 if kernel == "binary" else 1]
        if not later_batches:
            target += 1e-3
        elif len(calls) > 1:
            target[:, home[0], home[1]] += 1e-3
        return surfaces

    return shifted


@pytest.mark.parametrize(("name", "kernel", "later_batches", "message", "batches"), [
    ("shared", "binary", False, "fft_direct_gate of the stormhub-binary kernel for 1980", 1),
    ("shared", "fraction", False, "fft_direct_gate of the area-fraction kernel for 1980", 1),
    ("shared", "binary", True, "home_identity_gate of the stormhub-binary kernel for 1980", 2),
    ("unshared", "binary", False, "fft_direct_gate of the stormhub-binary kernel for 1980", 1),
    ("unshared", "fraction", True, "home_identity_gate of the area-fraction kernel for 1980", 2),
], ids=["binary-fft-direct", "fraction-fft-direct", "binary-home-identity", "unshared-binary-fft-direct",
        "unshared-fraction-home-identity"])
def test_scan_year_gates_its_own_surfaces(tmp_path: Path, synthetic_store: Store, synthetic_cache: Put,
                                          monkeypatch: pytest.MonkeyPatch, name: str, kernel: str, later_batches: bool,
                                          message: str, batches: int) -> None:
    """A shifted correlation inside the scan fails a gate: the first batch's direct check, or every home at year end."""
    cache, _, _ = _scan_cache(tmp_path, synthetic_store, synthetic_cache)
    geometry = GEOMETRIES[name]
    spectra = ScanSpectra.for_geometry(geometry)
    calls: list[int] = []
    monkeypatch.setattr(scan._CorrelationWorkspace, "correlate", _perturbing(geometry, kernel, later_batches, calls))
    with pytest.raises(ScanGateError, match=message) as raised:
        scan_year(cache, geometry, spectra, SCAN_1980, DURATION)
    assert calls == [24, 14][:batches]
    value = float(re.search(r" is ([0-9.e+-]+);", str(raised.value)).group(1))  # type: ignore[union-attr]
    assert value > (FFT_DIRECT_GATE if "fft_direct" in message else HOME_IDENTITY_GATE)


@pytest.mark.parametrize(("gate", "value", "passes"), [
    ("fft_direct_gate", FFT_DIRECT_GATE, True),
    ("fft_direct_gate", float(np.nextafter(FFT_DIRECT_GATE, 1.0)), False),
    ("fft_direct_gate", math.inf, False),
    ("home_identity_gate", HOME_IDENTITY_GATE, True),
    ("home_identity_gate", float(np.nextafter(HOME_IDENTITY_GATE, 1.0)), False),
    ("home_identity_gate", math.nan, False),
], ids=["fft-direct-at-threshold", "fft-direct-above", "fft-direct-infinite", "home-identity-at-threshold",
        "home-identity-above", "home-identity-nan"])
def test_scan_year_gates_pass_at_most_their_thresholds(tmp_path: Path, synthetic_store: Store, synthetic_cache: Put,
                                                       monkeypatch: pytest.MonkeyPatch, gate: str, value: float,
                                                       passes: bool) -> None:
    """A gate value equal to its threshold passes and is recorded; a larger, infinite, or NaN value raises."""
    cache, _, _ = _scan_cache(tmp_path, synthetic_store, synthetic_cache)
    geometry = GEOMETRIES["shared"]
    monkeypatch.setattr(scan, gate, lambda *arguments, **keywords: value)
    spectra = ScanSpectra.for_geometry(geometry)
    if passes:
        _, summary = scan_year(cache, geometry, spectra, SCAN_1980, DURATION)
        assert summary[gate] == summary[f"{gate}_binary"] == summary[f"{gate}_fraction"] == value
    else:
        with pytest.raises(ScanGateError, match=f"{gate} of the stormhub-binary kernel for 1980"):
            scan_year(cache, geometry, spectra, SCAN_1980, DURATION)


def test_scan_year_needs_every_store_year_in_the_snapshot_and_every_chunk(tmp_path: Path, synthetic_store: Store,
                                                                         synthetic_cache: Put) -> None:
    """A store year of the stamps missing from the snapshot raises a plain LookupError; an uncached chunk raises."""
    geometry = GEOMETRIES["shared"]
    spectra = ScanSpectra.for_geometry(geometry)
    cache, _, _ = _scan_cache(tmp_path / "unprobed", synthetic_store, synthetic_cache, unprobed=[1981])
    early = ScanYear(1980, "1980-12-30T10", "1980-12-31T17")
    table, _ = scan_year(cache, geometry, spectra, early, DURATION)
    assert table.num_rows == early.window_count
    with pytest.raises(LookupError, match=re.escape("[1981]")) as raised:
        scan_year(cache, geometry, spectra, SCAN_1980, DURATION)
    assert type(raised.value) is LookupError
    cache, _, _ = _scan_cache(tmp_path / "missing", synthetic_store, synthetic_cache,
                              missing={1981: ["APCP_surface/0.1.2"]})
    with pytest.raises(MissingChunkError, match=re.escape("1981.zarr/APCP_surface/0.1.2")):
        scan_year(cache, geometry, spectra, SCAN_1980, DURATION)


def test_scan_year_rejects_invalid_arguments(tmp_path: Path, synthetic_store: Store, synthetic_cache: Put) -> None:
    """Arguments are type-checked, spectra must belong to the geometry, and sizes and the decode token are validated."""
    cache, _, _ = _scan_cache(tmp_path, synthetic_store, synthetic_cache)
    geometry = GEOMETRIES["shared"]
    spectra = ScanSpectra.for_geometry(geometry)
    other = ScanSpectra.for_geometry(GEOMETRIES["unshared"])
    calls: list[tuple[str, Callable[[], object]]] = [
        ("ChunkCache", lambda: scan_year(tmp_path, geometry, spectra, SCAN_1980, DURATION)),
        ("ScanGeometry", lambda: scan_year(cache, geometry.document(), spectra, SCAN_1980, DURATION)),
        ("ScanSpectra", lambda: scan_year(cache, geometry, (spectra.binary, spectra.fraction), SCAN_1980, DURATION)),
        ("for_geometry", lambda: scan_year(cache, geometry, other, SCAN_1980, DURATION)),
        ("ScanYear", lambda: scan_year(cache, geometry, spectra, (1980, "1980-12-30T10", "1980-12-31T23"), DURATION)),
        ("duration_h", lambda: scan_year(cache, geometry, spectra, SCAN_1980, 0)),
        ("duration_h", lambda: scan_year(cache, geometry, spectra, SCAN_1980, 6.0)),
        ("decode convention", lambda: scan_year(cache, geometry, spectra, SCAN_1980, DURATION, decode="float32")),
        ("decode", lambda: scan_year(cache, geometry, spectra, SCAN_1980, DURATION, decode=None)),
        ("batch_size", lambda: scan_year(cache, geometry, spectra, SCAN_1980, DURATION, batch_size=0)),
        ("batch_size", lambda: scan_year(cache, geometry, spectra, SCAN_1980, DURATION, batch_size=True)),
        ("probe_placements", lambda: scan_year(cache, geometry, spectra, SCAN_1980, DURATION, probe_placements=0)),
    ]
    for message, call in calls:
        with pytest.raises(ValueError, match=message):
            call()


RUN_STORES = {1980: ("1980-12-31T00", 24), 1981: ("1981-01-01T00", 8760), 1982: ("1982-01-01T00", 12)}
"""Stores of the whole-scan tests: every hour of 1981 between the last hours of 1980 and the first hours of 1982."""
RUN_CHUNKS = (744, 16, 20)
RUN_FIRST, RUN_LAST = "1980-12-31T20", "1982-01-01T03"
RUN_YEARS = (1980, 1981, 1982)
"""The whole-scan tests start 4 windows in 1980, 8,760 in 1981, and 4 in 1982."""


def _run_cache(root: Path, synthetic_store: Store, synthetic_cache: Put, unprobed: Sequence[int] = (),
               missing: Mapping[int, Sequence[str]] | None = None) -> ChunkCache:
    """Cache the whole-scan stores with scattered fill cells; snapshot every store year not listed as unprobed."""
    rng = np.random.default_rng(20260914)
    cache = ChunkCache(root)
    snapshot: dict[int, dict[str, str] | None] = {}
    for year, (first_stamp, length) in RUN_STORES.items():
        counts = rng.integers(0, 400, size=(length, len(SCAN_LATITUDES), len(SCAN_LONGITUDES))).astype(np.int16)
        counts[rng.random(counts.shape) < 0.001] = FILL_VALUE
        objects = synthetic_store(year, first_stamp, counts, SCAN_LATITUDES, SCAN_LONGITUDES, chunks=RUN_CHUNKS)
        entry = synthetic_cache(cache, year, objects, missing=(missing or {}).get(year, ()))
        if year not in unprobed:
            snapshot[year] = entry
    cache.write_snapshot(snapshot)
    return cache


def _written_bytes(result: ScanResult) -> list[bytes]:
    """Return the bytes of a scan's candidate files followed by those of every year checkpoint file."""
    years = result.work_dir / "years"
    return [result.candidates_parquet.read_bytes(), result.candidates_csv.read_bytes(),
            *[(years / f"{year}.{suffix}").read_bytes() for year in RUN_YEARS for suffix in ("parquet", "json")]]


def _recording(calls: list[tuple[int, int, int]]) -> Callable[[int, int, int], None]:
    """Return a progress callback that records every call."""

    def progress(done: int, total: int, year: int) -> None:
        calls.append((done, total, year))

    return progress


def _estimate(rows: int, columns: int, sizes: Sequence[tuple[tuple[int, int], int]], valid: int, duration: int,
              batch: int) -> int:
    """Return the per-worker memory formula written out term by term; sizes pair each FFT size with its kernel count."""
    cells = rows * columns
    accumulator = duration * cells * 5 + cells * 19
    reader = 3 * 144 * cells * 2 + 144 * 128 * 256 * 2
    transforms = 0
    for (pad_rows, pad_columns), kernels in sizes:
        spectra = 2 if kernels == 2 else 1
        transforms += (batch * pad_rows * pad_columns * 8 + spectra * batch * pad_rows * (pad_columns // 2 + 1) * 16
                       + kernels * batch * pad_rows * pad_columns * 8)
    return accumulator + reader + transforms + batch * valid * 8


def _valid_placements(geometry: ScanGeometry) -> int:
    """Return the valid placements a scan scores: the binary kernel's on both lattices and the area-fraction kernel's."""
    return geometry.binary.n_valid_full + geometry.binary.n_valid_stride4 + geometry.fraction.n_valid_full


def test_run_scan_writes_identical_files_for_any_year_workers_and_batch_size(tmp_path: Path, synthetic_store: Store,
                                                                             synthetic_cache: Put) -> None:
    """Year workers 1 and 3 and batch sizes 1 and 24 write identical files whose rows are each year's own scan."""
    cache = _run_cache(tmp_path / "cache", synthetic_store, synthetic_cache)
    geometry = GEOMETRIES["shared"]
    identifier = scan_id(geometry.fingerprint, "legacy-float32", DURATION, RUN_FIRST, RUN_LAST)
    calls: dict[tuple[int, int], list[tuple[int, int, int]]] = {}
    results: dict[tuple[int, int], ScanResult] = {}
    for workers, batch_size in ((1, 24), (3, 24), (1, 1), (3, 1)):
        root = tmp_path / f"work-{workers}-{batch_size}"
        progress_calls = calls[(workers, batch_size)] = []
        result = run_scan(cache, geometry, "duwamish", RUN_FIRST, RUN_LAST, DURATION, work_root=root,
                          year_workers=workers, batch_size=batch_size, progress=_recording(progress_calls))
        assert type(result) is ScanResult and result.scan_id == identifier and result.work_dir == root / identifier
        assert (result.candidates_parquet, result.candidates_csv) == (
            root / identifier / "duwamish.6h.candidates.parquet", root / identifier / "duwamish.6h.candidates.csv")
        assert (result.years_computed, result.years_reused, result.year_workers) == (RUN_YEARS, (), workers)
        assert type(result.elapsed_seconds) is float and result.elapsed_seconds > 0.0
        assert type(result.peak_rss_bytes) is int and result.peak_rss_bytes > 0
        results[(workers, batch_size)] = result
    reference = results[(1, 24)]
    for result in results.values():
        assert _written_bytes(result) == _written_bytes(reference)
        assert (result.inputs_fingerprint, result.fft_direct_gate, result.home_identity_gate) == (
            reference.inputs_fingerprint, reference.fft_direct_gate, reference.home_identity_gate)
    assert calls[(1, 24)] == [(1, 3, 1980), (2, 3, 1981), (3, 3, 1982)]
    for recorded in calls.values():
        assert [call[:2] for call in recorded] == [(1, 3), (2, 3), (3, 3)]
        assert {call[2] for call in recorded} == set(RUN_YEARS)
    table, metadata = read_candidates(reference.candidates_parquet)
    assert (DEFAULT_BATCH_SIZE, SCAN_GENERATOR) == (24, "stochastics.forcing.scan")
    assert metadata == {"contract": CANDIDATE_CONTRACT, "version": CONTRACT_VERSION, "decode": "legacy-float32",
                        "duration_h": DURATION, "geometry_fingerprint": geometry.fingerprint,
                        "inputs_fingerprint": reference.inputs_fingerprint, "generator": SCAN_GENERATOR,
                        "generator_version": stochastics.__version__, "first_start": "1980-12-31T20:00:00",
                        "last_start": "1982-01-01T03:00:00"}
    lines = reference.candidates_csv.read_bytes().decode("utf-8").split("\n")
    assert lines[:10] == [f"# {key}: {value}" for key, value in sorted(metadata.items())]
    spectra = ScanSpectra.for_geometry(geometry)
    entries: set[str] = set()
    fft_gates: list[float] = []
    home_gates: list[float] = []
    offset = 0
    for year in scan_years(RUN_FIRST, RUN_LAST):
        year_table, summary = scan_year(cache, geometry, spectra, year, DURATION)
        assert _same_table(table.slice(offset, year_table.num_rows), year_table), year.year
        offset += year_table.num_rows
        entries.update(summary["input_entries"])
        fft_gates.append(summary["fft_direct_gate"])
        home_gates.append(summary["home_identity_gate"])
    assert offset == table.num_rows == 4 + 8760 + 4
    assert reference.inputs_fingerprint == hashlib.sha256("\n".join(sorted(entries)).encode("utf-8")).hexdigest()
    assert (reference.fft_direct_gate, reference.home_identity_gate) == (max(fft_gates), max(home_gates))


def test_run_scan_resumes_incomplete_years_only_and_reports_peak_memory(tmp_path: Path, synthetic_store: Store,
                                                                        synthetic_cache: Put,
                                                                        monkeypatch: pytest.MonkeyPatch) -> None:
    """A year without its JSON is recomputed alone with identical bytes; a complete scan reuses every year."""
    cache = _run_cache(tmp_path / "cache", synthetic_store, synthetic_cache)
    geometry = GEOMETRIES["shared"]
    first = run_scan(cache, geometry, "duwamish", RUN_FIRST, RUN_LAST, DURATION, year_workers=2)
    assert first.work_dir == default_work_root(cache) / first.scan_id == cache.root / "work" / first.scan_id
    written = _written_bytes(first)
    (first.work_dir / "years" / "1981.json").unlink()
    calls: list[tuple[int, int, int]] = []
    resumed = run_scan(cache, geometry, "duwamish", np.datetime64(RUN_FIRST, "h"), np.datetime64(RUN_LAST, "s"),
                       np.int16(DURATION), decode=DecodeConvention.LEGACY_FLOAT32, year_workers=2,
                       progress=_recording(calls))
    assert (resumed.years_computed, resumed.years_reused, calls) == ((1981,), (1980, 1982), [(3, 3, 1981)])
    assert _written_bytes(resumed) == written
    assert (resumed.scan_id, resumed.inputs_fingerprint, resumed.fft_direct_gate, resumed.home_identity_gate) == (
        first.scan_id, first.inputs_fingerprint, first.fft_direct_gate, first.home_identity_gate)
    for memory, peak in ((SimpleNamespace(rss=4096, peak_wset=1 << 40), 1 << 40), (SimpleNamespace(rss=4096), 4096)):
        monkeypatch.setattr(scan.psutil, "Process", lambda memory=memory: SimpleNamespace(memory_info=lambda: memory))
        reused = run_scan(cache, geometry, "duwamish", RUN_FIRST, RUN_LAST, DURATION, year_workers=2,
                          progress=_recording(calls))
        assert (reused.years_computed, reused.years_reused, reused.peak_rss_bytes) == ((), RUN_YEARS, peak)
        assert _written_bytes(reused) == written and len(calls) == 1
    assert not [thread.name for thread in threading.enumerate() if thread.name.startswith("stochastics-scan")]


def test_run_scan_refuses_checkpoints_of_another_numerical_environment(tmp_path: Path, synthetic_store: Store,
                                                                       synthetic_cache: Put) -> None:
    """A complete year recorded under other NumPy or SciPy versions, or none, is refused before any year is scanned."""
    cache = _run_cache(tmp_path / "cache", synthetic_store, synthetic_cache)
    geometry = GEOMETRIES["shared"]
    first = run_scan(cache, geometry, "duwamish", RUN_FIRST, RUN_LAST, DURATION, work_root=tmp_path / "work",
                     year_workers=3)
    changes: list[tuple[str, Callable[[dict[str, Any]], object], bool]] = [
        ("scipy", lambda summary: summary["environment"].update(scipy="1.15.2.post1"), True),
        ("numpy", lambda summary: summary["environment"].update(numpy="2.4.6.post1"), True),
        ("missing", lambda summary: summary.pop("environment"), True),
        ("others", lambda summary: summary["environment"].update(python="3.12.10", pyarrow="22.0.0",
                                                                 zstandard="0.0.1"), False),
    ]
    for name, change, refused in changes:
        root = tmp_path / name
        shutil.copytree(tmp_path / "work", root)
        years = root / first.scan_id / "years"
        summary = json.loads((years / "1982.json").read_bytes().decode("utf-8"))
        change(summary)
        (years / "1982.json").write_bytes((json.dumps(summary, indent=2, sort_keys=True) + "\n").encode("utf-8"))
        (years / "1980.json").unlink()
        if refused:
            with pytest.raises(ValueError, match="work_root") as raised:
                run_scan(cache, geometry, "duwamish", RUN_FIRST, RUN_LAST, DURATION, work_root=root, year_workers=3)
            assert all(text in str(raised.value) for text in ("1982", "NumPy", "SciPy", str(root / first.scan_id)))
            assert completed_years(root / first.scan_id) == frozenset({1981, 1982})
        else:
            result = run_scan(cache, geometry, "duwamish", RUN_FIRST, RUN_LAST, DURATION, work_root=root,
                              year_workers=3)
            assert (result.years_computed, result.years_reused) == ((1980,), (1981, 1982))
            assert _written_bytes(result)[:2] == _written_bytes(first)[:2]


def test_run_scan_refuses_complete_years_whose_inputs_the_cache_no_longer_holds(tmp_path: Path, synthetic_store: Store,
                                                                                synthetic_cache: Put) -> None:
    """A reused year refuses a changed chunk; an unrelated newly present store does not change it."""
    cache = _run_cache(tmp_path / "cache", synthetic_store, synthetic_cache)
    snapshot = cache.read_snapshot()
    cache.write_snapshot({**snapshot, 1983: None})
    geometry = GEOMETRIES["shared"]
    root = tmp_path / "work"
    first = run_scan(cache, geometry, "duwamish", RUN_FIRST, RUN_LAST, DURATION, work_root=root, year_workers=3)
    years = first.work_dir / "years"
    summaries = {year: json.loads((years / f"{year}.json").read_text(encoding="utf-8")) for year in RUN_YEARS}
    assert {line.split(" ")[0] for line in summaries[1982]["input_entries"] if " .zmetadata " in line} == {"1982"}
    store, key, digest = next(line for line in summaries[1982]["input_entries"]
                              if line.startswith("1982 APCP_surface/")).split(" ")
    original = cache.read_object(int(store), key)
    assert original is not None
    cache.put_object(int(store), key, original[:-1] + bytes([original[-1] ^ 1]), "", "",
                     replace_existing=True)
    cache.flush(int(store))
    for year in (1980, 1981):
        (years / f"{year}.json").unlink()
    with pytest.raises(ValueError, match="no longer describes the cache") as raised:
        run_scan(cache, geometry, "duwamish", RUN_FIRST, RUN_LAST, DURATION, work_root=root, year_workers=3)
    assert str(raised.value).startswith(f"The 1982 checkpoint in {first.work_dir} no longer describes the cache: "
                                        f"{store} {key} was read with SHA-256 {digest}, but the cache now holds SHA-256 ")
    assert f"remove {years / '1982.json'} to scan 1982 again, or pass another work_root." in str(raised.value)
    assert completed_years(first.work_dir) == frozenset({1982})

    cache.put_object(int(store), key, original, "", "", replace_existing=True)
    cache.flush(int(store))
    added = synthetic_store(1983, "1983-01-01T00", np.zeros((12, len(SCAN_LATITUDES), len(SCAN_LONGITUDES)), np.int16),
                            SCAN_LATITUDES, SCAN_LONGITUDES, chunks=RUN_CHUNKS)
    cache.write_snapshot({**snapshot, 1983: synthetic_cache(cache, 1983, added)})
    rescanned = run_scan(cache, geometry, "duwamish", RUN_FIRST, RUN_LAST, DURATION, work_root=root, year_workers=3)
    assert (rescanned.scan_id, rescanned.years_computed, rescanned.years_reused) == (
        first.scan_id, (1980, 1981), (1982,))
    assert rescanned.inputs_fingerprint == first.inputs_fingerprint
    assert _same_table(read_candidates(rescanned.candidates_parquet)[0], read_candidates(first.candidates_parquet)[0])


def test_run_scan_checks_the_snapshot_and_the_cache_before_scanning(tmp_path: Path, synthetic_store: Store,
                                                                     synthetic_cache: Put) -> None:
    """Uncached chunks raise ValueError with their count, and a year missing from the snapshot a plain LookupError."""
    geometry = GEOMETRIES["shared"]
    cache = _run_cache(tmp_path / "missing", synthetic_store, synthetic_cache,
                       missing={1981: ["APCP_surface/5.1.0", "APCP_surface/11.0.1"]})
    with pytest.raises(ValueError, match=r"^2 chunk objects .*fetch"):
        run_scan(cache, geometry, "duwamish", RUN_FIRST, RUN_LAST, DURATION, work_root=tmp_path / "work-missing")
    assert not (tmp_path / "work-missing").exists()
    cache = _run_cache(tmp_path / "unprobed", synthetic_store, synthetic_cache, unprobed=[1982])
    with pytest.raises(LookupError, match=re.escape("[1982]")) as raised:
        run_scan(cache, geometry, "duwamish", RUN_FIRST, RUN_LAST, DURATION, work_root=tmp_path / "work-unprobed")
    assert type(raised.value) is LookupError
    assert not (tmp_path / "work-unprobed").exists()


def test_run_scan_writes_no_checkpoint_for_a_year_that_fails_a_gate(tmp_path: Path, synthetic_store: Store,
                                                                     synthetic_cache: Put,
                                                                     monkeypatch: pytest.MonkeyPatch) -> None:
    """A failed gate in 1981 re-raises ScanGateError and leaves no 1981 checkpoint; a later run completes the scan."""
    cache = _run_cache(tmp_path / "cache", synthetic_store, synthetic_cache)
    geometry = GEOMETRIES["shared"]
    real = scan.home_identity_gate
    monkeypatch.setattr(scan, "home_identity_gate",
                        lambda exact, fft: math.inf if len(exact) == 8760 else real(exact, fft))
    root = tmp_path / "work"
    work_dir = root / scan_id(geometry.fingerprint, "legacy-float32", DURATION, RUN_FIRST, RUN_LAST)
    for workers in (1, 3):
        with pytest.raises(ScanGateError, match="home_identity_gate of the stormhub-binary kernel for 1981"):
            run_scan(cache, geometry, "duwamish", RUN_FIRST, RUN_LAST, DURATION, work_root=root, year_workers=workers)
        assert 1980 in completed_years(work_dir) and 1981 not in completed_years(work_dir)
        assert not (work_dir / "years" / "1981.parquet").exists() and not (work_dir / "years" / "1981.json").exists()
        assert not list(work_dir.glob("*.candidates.*"))
    monkeypatch.setattr(scan, "home_identity_gate", real)
    result = run_scan(cache, geometry, "duwamish", RUN_FIRST, RUN_LAST, DURATION, work_root=root, year_workers=3)
    assert 1981 in result.years_computed and set(result.years_computed) | set(result.years_reused) == set(RUN_YEARS)
    assert result.candidates_parquet.is_file() and completed_years(work_dir) == frozenset(RUN_YEARS)


def test_scan_memory_estimate_adds_the_documented_terms() -> None:
    """The estimate sums one worker's accumulator, decoded blocks and chunks, transform buffers, and scoring buffers."""
    valid = np.ones((748, 465), dtype=bool)
    mask = np.ones((56, 128), dtype=bool)
    full = np.ones((693, 338), dtype=bool)
    lattice = np.zeros(full.shape, dtype=bool)
    lattice[::4, ::4] = True
    duwamish = ScanGeometry(
        grid=GeometryGrid(2751, 706, 748, 465, 42.9241495, -124.116902, 0.008332999999993262, 0.008333000000000368),
        domain=SourceFile("transposition-domain.geojson", hashlib.sha256(b"domain").hexdigest()),
        watershed=SourceFile("watershed-boundary.geojson", hashlib.sha256(b"watershed").hexdigest()),
        probe=GeometryProbe(1980, "1980-05-01T00:00:00", "1980-05-04T00:00:00", 73), valid_cells=valid,
        binary=BinaryKernel(mask, 503, 211, full, lattice),
        fraction=FractionKernel(mask.astype(np.float64), 503, 211, 7168.0, full),
        watershed_centroid=(-121.85252820446269, 47.29225952959413))
    assert _valid_placements(duwamish) == 693 * 338 + 174 * 85 + 693 * 338
    assert scan_memory_estimate(duwamish, 72) == _estimate(748, 465, [((810, 600), 2)], _valid_placements(duwamish),
                                                          72, 24) == 1001745060
    shared, unshared = GEOMETRIES["shared"], GEOMETRIES["unshared"]
    assert scan_memory_estimate(shared, DURATION) == _estimate(24, 30, [((30, 36), 2)], _valid_placements(shared),
                                                              DURATION, 24)
    assert scan_memory_estimate(unshared, 72, batch_size=np.int64(5)) == _estimate(
        24, 30, [((30, 36), 1), ((27, 40), 1)], _valid_placements(unshared), 72, 5)
    rejections: list[tuple[tuple[Any, ...], str]] = [((GEOMETRIES["shared"].grid, 6), "ScanGeometry"),
                                                     ((GEOMETRIES["shared"], 0), "duration_h"),
                                                     ((GEOMETRIES["shared"], 6, 0), "batch_size")]
    for arguments, message in rejections:
        with pytest.raises(ValueError, match=message):
            scan_memory_estimate(*arguments)


def test_default_year_workers_follow_processors_and_half_the_available_memory(monkeypatch: pytest.MonkeyPatch) -> None:
    """Workers number at most 20 and the processors, fit in half the available memory, and are at least 1."""
    geometry = GEOMETRIES["shared"]
    estimate = scan_memory_estimate(geometry, DURATION)
    for available, processors, expected in [(10 * estimate, 22, 5), (10 * estimate - 1, 22, 4), (10**15, 22, 20),
                                            (10**15, 3, 3), (0, 22, 1), (2 * estimate, 1, 1)]:
        assert default_year_workers(geometry, DURATION, available_bytes=available, cpu_count=processors) == expected
    larger = scan_memory_estimate(geometry, DURATION, 48)
    assert default_year_workers(geometry, DURATION, 48, available_bytes=6 * larger, cpu_count=np.int64(22)) == 3
    monkeypatch.setattr(scan.psutil, "virtual_memory", lambda: SimpleNamespace(available=14 * estimate))
    monkeypatch.setattr(scan.os, "cpu_count", lambda: None)
    assert default_year_workers(geometry, DURATION) == 1
    monkeypatch.setattr(scan.os, "cpu_count", lambda: 64)
    assert default_year_workers(geometry, DURATION) == 7
    assert default_year_workers(geometry, DURATION, cpu_count=2) == 2
    assert default_year_workers(geometry, DURATION, available_bytes=4 * estimate) == 2
    rejections: list[tuple[dict[str, Any], str]] = [
        ({"available_bytes": -1}, "available_bytes"), ({"available_bytes": 1.5}, "available_bytes"),
        ({"cpu_count": 0}, "cpu_count"), ({"cpu_count": True}, "cpu_count")]
    for keywords, message in rejections:
        with pytest.raises(ValueError, match=message):
            default_year_workers(geometry, DURATION, **keywords)


def test_candidates_paths_and_the_default_work_root(tmp_path: Path) -> None:
    """Candidate files are <geometry>.<D>h.candidates in the work directory, and work roots default to <cache>/work."""
    assert default_work_root(ChunkCache(tmp_path)) == tmp_path / "work"
    assert candidates_paths(tmp_path, "duwamish", 72) == (tmp_path / "duwamish.72h.candidates.parquet",
                                                         tmp_path / "duwamish.72h.candidates.csv")
    assert candidates_paths(str(tmp_path), "Green River", np.int16(24)) == (
        tmp_path / "Green River.24h.candidates.parquet", tmp_path / "Green River.24h.candidates.csv")
    rejections: list[tuple[str, Callable[[], object]]] = [
        ("ChunkCache", lambda: default_work_root(tmp_path)),  # type: ignore[arg-type]
        ("geometry_name", lambda: candidates_paths(tmp_path, "", 72)),
        ("geometry_name", lambda: candidates_paths(tmp_path, "basins/duwamish", 72)),
        ("geometry_name", lambda: candidates_paths(tmp_path, "basins\\duwamish", 72)),
        ("geometry_name", lambda: candidates_paths(tmp_path, "..", 72)),
        ("geometry_name", lambda: candidates_paths(tmp_path, None, 72)),  # type: ignore[arg-type]
        ("duration_h", lambda: candidates_paths(tmp_path, "duwamish", 0)),
        ("work_dir", lambda: candidates_paths(None, "duwamish", 72)),  # type: ignore[arg-type]
    ]
    for message, call in rejections:
        with pytest.raises(ValueError, match=message):
            call()


def test_run_scan_rejects_invalid_arguments_before_touching_the_cache(tmp_path: Path) -> None:
    """Every argument is checked before the cache is touched, from the cache's type to the work root."""
    cache = ChunkCache(tmp_path / "cache")
    geometry = GEOMETRIES["shared"]
    calls: list[tuple[str, Callable[[], object]]] = [
        ("ChunkCache", lambda: run_scan(tmp_path, geometry, "duwamish", RUN_FIRST, RUN_LAST, DURATION)),
        ("ScanGeometry", lambda: run_scan(cache, None, "duwamish", RUN_FIRST, RUN_LAST, DURATION)),
        ("geometry_name", lambda: run_scan(cache, geometry, "basins/duwamish", RUN_FIRST, RUN_LAST, DURATION)),
        ("precedes", lambda: run_scan(cache, geometry, "duwamish", RUN_LAST, RUN_FIRST, DURATION)),
        ("duration_h", lambda: run_scan(cache, geometry, "duwamish", RUN_FIRST, RUN_LAST, 0)),
        ("decode convention", lambda: run_scan(cache, geometry, "duwamish", RUN_FIRST, RUN_LAST, DURATION,
                                               decode="float64")),
        ("year_workers", lambda: run_scan(cache, geometry, "duwamish", RUN_FIRST, RUN_LAST, DURATION, year_workers=0)),
        ("batch_size", lambda: run_scan(cache, geometry, "duwamish", RUN_FIRST, RUN_LAST, DURATION, batch_size=0)),
        ("progress", lambda: run_scan(cache, geometry, "duwamish", RUN_FIRST, RUN_LAST, DURATION, progress="print")),
        ("work_root", lambda: run_scan(cache, geometry, "duwamish", RUN_FIRST, RUN_LAST, DURATION, work_root=5)),
    ]
    for message, call in calls:
        with pytest.raises(ValueError, match=message):
            call()
    assert not (tmp_path / "cache").exists()


def test_scan_chunk_keys_refuses_shifted_coordinates_across_stores(tmp_path: Path, synthetic_store: Store,
                                                                     synthetic_cache: Put) -> None:
    """Equal array shapes do not make two yearly precipitation grids interchangeable."""
    cache = ChunkCache(tmp_path)
    counts = np.full((12, 2, 2), 10, dtype=np.int16)
    latitudes = np.array([47.0, 47.01])
    longitudes = np.array([-122.0, -121.99])
    first = synthetic_store(1980, "1980-12-31T12", counts, latitudes, longitudes, chunks=(12, 2, 2))
    second = synthetic_store(1981, "1981-01-01T00", counts, latitudes + 1.0, longitudes, chunks=(12, 2, 2))
    cache.write_snapshot({1980: synthetic_cache(cache, 1980, first),
                          1981: synthetic_cache(cache, 1981, second)})
    with pytest.raises(ValueError, match="latitude|grid"):
        scan_chunk_keys(cache, DomainWindow(0, 2, 0, 2), "1980-12-31T20", "1980-12-31T23", 2)
