"""Shared fixtures for the forcing tests: synthetic AORC-shaped stores, a cache writer, and a local bucket server."""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
import threading
import urllib.parse
from collections.abc import Callable, Iterable, Iterator, Mapping
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import TYPE_CHECKING, Any
from xml.sax.saxutils import escape

import numpy as np
import pytest

if TYPE_CHECKING:
    from stochastics.gridded.cache import ChunkCache

SMALL_STORE_SHAPE: dict[str, Any] = {
    "time_length": 30,
    "latitude_length": 10,
    "longitude_length": 12,
    "chunks": (12, 4, 5),
    "time_chunk": 12,
}
"""A small store layout: three time chunks, three by three spatial chunks, partial edge chunks."""

LAST_MODIFIED_HTTP = "Thu, 13 Feb 2025 15:43:17 GMT"
LAST_MODIFIED_LISTING = "2025-02-13T15:43:17.000Z"


def _array_entry(shape: tuple[int, ...], chunks: tuple[int, ...], dtype: str, fill_value: float | int,
                 dimension_separator: str | None) -> dict[str, Any]:
    """Return one ``.zarray`` document with the live AORC compressor settings."""
    entry: dict[str, Any] = {
        "chunks": list(chunks),
        "compressor": {"checksum": False, "id": "zstd", "level": 9},
        "dtype": dtype,
        "fill_value": fill_value,
        "filters": None,
        "order": "C",
        "shape": list(shape),
        "zarr_format": 2,
    }
    if dimension_separator is not None:
        entry["dimension_separator"] = dimension_separator
    return entry


def build_consolidated_metadata(time_length: int = 8784, latitude_length: int = 4201,
                                longitude_length: int = 8401,
                                chunks: tuple[int, int, int] = (144, 128, 256),
                                time_chunk: int = 744, temperature: bool = False) -> dict[str, Any]:
    """Return a consolidated metadata object shaped like a live AORC v1.1 store.

    Coordinate arrays omit ``dimension_separator`` exactly as the live ``latitude`` and
    ``longitude`` documents do. ``temperature=True`` adds the ``TMP_2maboveground`` array with the
    attributes every live store declares for it.
    """
    document = {
        "metadata": {
            ".zattrs": {},
            ".zgroup": {"zarr_format": 2},
            "APCP_surface/.zarray": _array_entry(
                (time_length, latitude_length, longitude_length), chunks, "<i2", -32767, "."),
            "APCP_surface/.zattrs": {
                "_ARRAY_DIMENSIONS": ["time", "latitude", "longitude"],
                "missing_value": -32767,
                "scale_factor": 0.10000000149011612,
                "units": "kg/m^2",
            },
            "latitude/.zarray": _array_entry((latitude_length,), (latitude_length,), "<f8", -32767.0, None),
            "latitude/.zattrs": {"_ARRAY_DIMENSIONS": ["latitude"], "units": "degrees_north"},
            "longitude/.zarray": _array_entry((longitude_length,), (longitude_length,), "<f8", -32767.0, None),
            "longitude/.zattrs": {"_ARRAY_DIMENSIONS": ["longitude"], "units": "degrees_east"},
            "time/.zarray": _array_entry((time_length,), (time_chunk,), "<f8", -32767.0, "."),
            "time/.zattrs": {
                "_ARRAY_DIMENSIONS": ["time"],
                "calendar": "proleptic_gregorian",
                "units": "seconds since 1970-01-01",
            },
        },
        "zarr_consolidated_format": 1,
    }
    if temperature:
        document["metadata"]["TMP_2maboveground/.zarray"] = _array_entry(
            (time_length, latitude_length, longitude_length), chunks, "<i2", -32767, ".")
        document["metadata"]["TMP_2maboveground/.zattrs"] = {
            "_ARRAY_DIMENSIONS": ["time", "latitude", "longitude"],
            "missing_value": -32767,
            "scale_factor": 0.10000000149011612,
            "units": "K",
        }
    return document


def store_metadata_objects(**shape: Any) -> dict[str, bytes]:
    """Return the metadata objects of a synthetic store keyed by store-relative key."""
    consolidated = build_consolidated_metadata(**shape)
    objects = {".zmetadata": json.dumps(consolidated, indent=2, sort_keys=True).encode("utf-8")}
    for key, document in consolidated["metadata"].items():
        objects[key] = json.dumps(document, indent=2, sort_keys=True).encode("utf-8")
    return objects


def _etag(data: bytes) -> str:
    """Return the quoted entity tag the synthetic bucket reports for an object."""
    return '"' + hashlib.sha256(data).hexdigest()[:32] + '"'


class SyntheticBucket:
    """Objects served by the local bucket server, with fault injection.

    ``objects`` maps bucket keys such as ``"1980.zarr/APCP_surface/0.0.0"`` to bytes.
    ``fail_next`` maps a bucket key to HTTP statuses returned, in order, before the
    object is served, and ``failure_headers`` maps a bucket key to extra headers sent with
    each of those failures. ``truncate_next`` maps a bucket key to a number of responses
    that declare the full ``Content-Length`` but send half the body. ``requests`` records
    every request path.
    """

    def __init__(self) -> None:
        self.objects: dict[str, bytes] = {}
        self.fail_next: dict[str, list[int]] = {}
        self.failure_headers: dict[str, dict[str, str]] = {}
        self.truncate_next: dict[str, int] = {}
        self.page_size = 1000
        self.requests: list[str] = []
        self.lock = threading.Lock()

    def put_store(self, year: int, objects: dict[str, bytes]) -> None:
        """Add store-relative objects under ``<year>.zarr/``."""
        for key, data in objects.items():
            self.objects[f"{year}.zarr/{key}"] = data

    def object_requests(self, key: str) -> int:
        """Return how many requests asked for one bucket key."""
        with self.lock:
            return sum(1 for path in self.requests
                       if urllib.parse.unquote(urllib.parse.urlsplit(path).path) == f"/{key}")

    def listing_requests(self) -> int:
        """Return how many listing requests arrived."""
        with self.lock:
            return sum(1 for path in self.requests if urllib.parse.urlsplit(path).path == "/")


class _BucketHandler(BaseHTTPRequestHandler):
    """Serve objects and ListObjectsV2 pages from the server's ``SyntheticBucket``."""

    def log_message(self, format: str, *args: Any) -> None:
        """Silence per-request logging."""

    def do_GET(self) -> None:
        """Answer one GET request."""
        bucket: SyntheticBucket = self.server.bucket  # type: ignore[attr-defined]
        parsed = urllib.parse.urlsplit(self.path)
        key = urllib.parse.unquote(parsed.path).lstrip("/")
        with bucket.lock:
            bucket.requests.append(self.path)
            statuses = bucket.fail_next.get(key)
            injected = statuses.pop(0) if statuses else None
            extra_headers = dict(bucket.failure_headers.get(key, {}))
            truncate = injected is None and bucket.truncate_next.get(key, 0) > 0
            if truncate:
                bucket.truncate_next[key] -= 1
            data = bucket.objects.get(key)
        if injected is not None:
            self._send(injected, b"injected failure", {"Content-Type": "text/plain", **extra_headers})
        elif parsed.path == "/":
            self._send_listing(urllib.parse.parse_qs(parsed.query))
        elif data is None:
            self._send(404, b"<Error><Code>NoSuchKey</Code></Error>", {"Content-Type": "application/xml"})
        elif truncate:
            self.send_response(200)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("ETag", _etag(data))
            self.send_header("Last-Modified", LAST_MODIFIED_HTTP)
            self.end_headers()
            self.wfile.write(data[: len(data) // 2])
            self.wfile.flush()
            self.close_connection = True
        else:
            self._send(200, data, {"ETag": _etag(data), "Last-Modified": LAST_MODIFIED_HTTP})

    def _send(self, status: int, body: bytes, headers: dict[str, str]) -> None:
        """Send a complete response."""
        self.send_response(status)
        self.send_header("Content-Length", str(len(body)))
        for name, value in headers.items():
            self.send_header(name, value)
        self.end_headers()
        self.wfile.write(body)

    def _send_listing(self, query: dict[str, list[str]]) -> None:
        """Send one ListObjectsV2 page."""
        bucket: SyntheticBucket = self.server.bucket  # type: ignore[attr-defined]
        prefix = query.get("prefix", [""])[0]
        start = int(query.get("continuation-token", ["0"])[0])
        with bucket.lock:
            keys = sorted(key for key in bucket.objects if key.startswith(prefix))
            page = [(key, bucket.objects[key]) for key in keys[start : start + bucket.page_size]]
            truncated = start + bucket.page_size < len(keys)
            next_token = start + bucket.page_size
        parts = ['<?xml version="1.0" encoding="UTF-8"?>',
                 '<ListBucketResult xmlns="http://s3.amazonaws.com/doc/2006-03-01/">',
                 f"<Name>synthetic</Name><Prefix>{escape(prefix)}</Prefix>"]
        if truncated:
            parts.append(f"<NextContinuationToken>{next_token}</NextContinuationToken>")
        state = "true" if truncated else "false"
        parts.append(f"<KeyCount>{len(page)}</KeyCount><MaxKeys>{bucket.page_size}</MaxKeys><IsTruncated>{state}</IsTruncated>")
        for key, data in page:
            etag = escape(_etag(data), {'"': "&quot;"})
            parts.append(f"<Contents><Key>{escape(key)}</Key><LastModified>{LAST_MODIFIED_LISTING}</LastModified>"
                         f"<ETag>{etag}</ETag><Size>{len(data)}</Size><StorageClass>STANDARD</StorageClass></Contents>")
        parts.append("</ListBucketResult>")
        self._send(200, "".join(parts).encode("utf-8"), {"Content-Type": "application/xml"})


class _BucketServer(ThreadingHTTPServer):
    """Threading HTTP server that carries a ``SyntheticBucket``."""

    daemon_threads = True

    def __init__(self, bucket: SyntheticBucket) -> None:
        super().__init__(("127.0.0.1", 0), _BucketHandler)
        self.bucket = bucket


@pytest.fixture
def consolidated_metadata() -> Callable[..., dict[str, Any]]:
    """Return the builder of AORC-shaped consolidated metadata objects."""
    return build_consolidated_metadata


@pytest.fixture
def small_store_metadata() -> dict[str, bytes]:
    """Return the metadata objects of the small synthetic store layout."""
    return store_metadata_objects(**SMALL_STORE_SHAPE)


@pytest.fixture
def bucket_server() -> Iterator[tuple[SyntheticBucket, str]]:
    """Serve a synthetic bucket on a free localhost port; yield it with its base URL."""
    bucket = SyntheticBucket()
    server = _BucketServer(bucket)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield bucket, f"http://127.0.0.1:{server.server_address[1]}"
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=10)


_FILL_COUNT = -32767
_TIME_FILL = -32767.0


def build_synthetic_store(year: int, first_stamp: str, counts: np.ndarray, latitudes: np.ndarray,
                          longitudes: np.ndarray, chunks: tuple[int, int, int] = (12, 4, 5),
                          temperature_counts: np.ndarray | None = None) -> dict[str, bytes]:
    """Return every object of a synthetic AORC-shaped store, as the ``synthetic_store`` fixture documents."""
    import zstandard

    if isinstance(year, bool) or not 1000 <= int(year) <= 9999:
        raise ValueError(f"The store year must have four digits; got {year!r}.")
    latitude = np.asarray(latitudes, dtype="<f8")
    longitude = np.asarray(longitudes, dtype="<f8")
    if latitude.ndim != 1 or longitude.ndim != 1 or not latitude.size or not longitude.size:
        raise ValueError("latitudes and longitudes must be non-empty one-dimensional arrays.")
    values = np.asarray(counts)
    if values.dtype != np.int16 or values.shape[1:] != (latitude.size, longitude.size) or not values.shape[0]:
        raise ValueError(f"counts of the {year} store must be an int16 array of shape (stamps, {latitude.size}, "
                         f"{longitude.size}) with at least one stamp; got {values.dtype} with shape {values.shape}.")
    chunk_t, chunk_y, chunk_x = (int(size) for size in chunks)
    if min(chunk_t, chunk_y, chunk_x) < 1:
        raise ValueError(f"chunks must be three positive sizes; got {chunks!r}.")
    stamps, rows, columns = values.shape
    objects = store_metadata_objects(time_length=stamps, latitude_length=rows, longitude_length=columns,
                                     chunks=(chunk_t, chunk_y, chunk_x), time_chunk=chunk_t,
                                     temperature=temperature_counts is not None)
    compressor = zstandard.ZstdCompressor(level=3)
    time_chunks, row_chunks, column_chunks = -(-stamps // chunk_t), -(-rows // chunk_y), -(-columns // chunk_x)
    stamp_times = np.datetime64(first_stamp, "s") + np.arange(stamps) * np.timedelta64(3600, "s")
    seconds = np.full(time_chunks * chunk_t, _TIME_FILL, dtype="<f8")
    seconds[:stamps] = stamp_times.astype(np.int64)
    for index in range(time_chunks):
        objects[f"time/{index}"] = compressor.compress(seconds[index * chunk_t : (index + 1) * chunk_t].tobytes())
    objects["latitude/0"] = compressor.compress(latitude.tobytes())
    objects["longitude/0"] = compressor.compress(longitude.tobytes())
    arrays = {"APCP_surface": values}
    if temperature_counts is not None:
        temperature = np.asarray(temperature_counts)
        if temperature.dtype != np.int16 or temperature.shape != values.shape:
            raise ValueError("temperature_counts must be an int16 array shaped like counts.")
        arrays["TMP_2maboveground"] = temperature
    for name, array in arrays.items():
        padded = np.full((time_chunks * chunk_t, row_chunks * chunk_y, column_chunks * chunk_x), _FILL_COUNT,
                         dtype="<i2")
        padded[:stamps, :rows, :columns] = array
        for t in range(time_chunks):
            for y in range(row_chunks):
                for x in range(column_chunks):
                    block = padded[t * chunk_t : (t + 1) * chunk_t, y * chunk_y : (y + 1) * chunk_y,
                                   x * chunk_x : (x + 1) * chunk_x]
                    objects[f"{name}/{t}.{y}.{x}"] = compressor.compress(block.tobytes())
    return objects


def put_synthetic_store(cache: ChunkCache, year: int, objects: Mapping[str, bytes], absent: Iterable[str] = (),
                        missing: Iterable[str] = ()) -> dict[str, str]:
    """Write store objects into a cache and return the snapshot entry, as the ``synthetic_cache`` fixture documents."""
    if isinstance(absent, str) or isinstance(missing, str):
        raise ValueError("absent and missing must be collections of keys, not a single string.")
    absent_keys, missing_keys = set(absent), set(missing)
    if absent_keys & missing_keys:
        raise ValueError(f"A key cannot be both absent and missing; got {sorted(absent_keys & missing_keys)}.")
    if ".zmetadata" not in objects:
        raise ValueError("The objects of a store must include .zmetadata.")
    for key in sorted(objects):
        if key not in absent_keys and key not in missing_keys:
            cache.put_object(year, key, objects[key], "", "")
    for key in sorted(absent_keys):
        cache.record_absent(year, key)
    cache.flush(year)
    return {"zmetadata_sha256": hashlib.sha256(objects[".zmetadata"]).hexdigest(), "etag": "", "last_modified": ""}


@pytest.fixture
def synthetic_store() -> Callable[..., dict[str, bytes]]:
    """Return ``build(year, first_stamp, counts, latitudes, longitudes, chunks=(12, 4, 5)) -> dict[str, bytes]``.

    ``build`` returns every object of a synthetic AORC-shaped Zarr version 2 store, keyed by
    store-relative key, ready for ``SyntheticBucket.put_store`` or the ``synthetic_cache``
    fixture:

    - ``.zmetadata``: ``build_consolidated_metadata`` with the lengths of ``counts``,
      ``latitudes``, and ``longitudes``, ``chunks``, and ``time_chunk=chunks[0]``, plus
      ``.zgroup``, ``.zattrs``, and every ``<array>/.zarray`` and ``<array>/.zattrs`` document
      it lists, each written as ``store_metadata_objects`` writes them;
    - ``time/<i>``: the stamps ``first_stamp + k h`` as binary64 seconds since 1970-01-01,
      ``chunks[0]`` values per chunk, the last chunk padded with ``-32767.0``;
    - ``latitude/0`` and ``longitude/0``: the coordinates verbatim as binary64 values, one
      chunk each;
    - ``APCP_surface/<t>.<y>.<x>``: every chunk of ``counts`` at the full chunk shape
      ``chunks``, edge chunks padded with the fill count ``-32767``;
    - with ``temperature_counts`` (an int16 array shaped like ``counts``), the
      ``TMP_2maboveground`` metadata and chunks laid out the same way.

    Values are little-endian and every chunk is one zstd frame that records its content size.
    ``counts`` is an int16 array of shape ``(stamps, len(latitudes), len(longitudes))`` with
    at least one stamp and may hold ``-32767`` fill counts; ``first_stamp`` is any text that
    ``numpy.datetime64`` parses; ``year`` has four digits and only names the store in error
    messages. Invalid arguments raise ValueError. Tests that request this fixture skip
    without zstandard.
    """
    pytest.importorskip("zstandard")
    return build_synthetic_store


@pytest.fixture
def hold_open() -> Callable[[Path], contextlib.AbstractContextManager[None]]:
    """Return ``hold(path)``, a context manager that keeps an existing file open against writing.

    The file is opened with the Windows ``CreateFileW`` call for reading and shared for reading only, as a
    spreadsheet program holds an open CSV file, so while the context lasts another open for writing and a
    rename over the file are refused. Tests that request this fixture skip on other platforms.
    """
    if os.name != "nt":
        pytest.skip("Holding a file open against writing needs Windows sharing modes.")
    import ctypes
    from ctypes import wintypes

    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    create = kernel32.CreateFileW
    create.argtypes = [wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD, wintypes.LPVOID, wintypes.DWORD,
                       wintypes.DWORD, wintypes.HANDLE]
    create.restype = wintypes.HANDLE
    close = kernel32.CloseHandle
    close.argtypes = [wintypes.HANDLE]
    close.restype = wintypes.BOOL
    generic_read, share_read, open_existing, normal = 0x80000000, 0x1, 3, 0x80

    @contextlib.contextmanager
    def hold(path: Path) -> Iterator[None]:
        handle = create(str(path), generic_read, share_read, None, open_existing, normal, None)
        if handle is None or handle == wintypes.HANDLE(-1).value:
            raise OSError(ctypes.get_last_error(), f"{path} could not be held open")
        try:
            yield
        finally:
            close(handle)

    return hold


@pytest.fixture
def synthetic_cache() -> Callable[..., dict[str, str]]:
    """Return ``put(cache, year, objects, absent=(), missing=()) -> dict[str, str]``.

    ``put`` writes a store's objects, for example those of the ``synthetic_store`` fixture,
    into a ``ChunkCache`` for ``year``. Every key of ``objects`` is stored with ``put_object``
    and an empty entity tag and modification time, except keys in ``missing``, which stay out
    of the cache, and keys in ``absent``, which are recorded with ``record_absent`` instead,
    as chunks the source answered with HTTP 404 (``absent`` keys that ``objects`` lacks are
    recorded too). ``put`` then flushes the store's manifest and returns the store's
    availability snapshot entry
    ``{"zmetadata_sha256": <SHA-256 of objects[".zmetadata"]>, "etag": "", "last_modified": ""}``;
    the caller writes the snapshot, for example with ``cache.write_snapshot({year: entry})``.
    ``objects`` without ``.zmetadata``, a key in both ``absent`` and ``missing``, or a single
    string passed as ``absent`` or ``missing`` raises ValueError.
    """
    return put_synthetic_store
