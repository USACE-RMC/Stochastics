"""Tests for HTTPS acquisition: retries, listings, probing, metadata, budget, and bounded fetch."""

from __future__ import annotations

import email.message
import hashlib
import http.client
import os
import socket
import ssl
import urllib.error
import urllib.request
import threading
from collections.abc import Iterator
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest

import stochastics.gridded.fetch as fetch_module

from stochastics import _https
from stochastics.gridded.aorc import chunk_keys, parse_consolidated_metadata
from stochastics.gridded.cache import ChunkCache
from stochastics.gridded.fetch import BudgetReport, HttpObjectSource, KeptAliveObjectSource, StoreFetcher

live = pytest.mark.skipif(os.environ.get("STOCHASTICS_NETWORK_TESTS", "") != "1",
                          reason="set STOCHASTICS_NETWORK_TESTS=1 to run live AORC reads")

MODIFIED = "2025-02-13T15:43:17Z"
Bucket = Any


def _etag(data: bytes) -> str:
    """Return the entity tag the synthetic bucket reports."""
    return '"' + hashlib.sha256(data).hexdigest()[:32] + '"'


def _precipitation_keys(metadata_objects: dict[str, bytes]) -> list[str]:
    """Return every precipitation chunk key of a synthetic store."""
    spec = parse_consolidated_metadata(metadata_objects[".zmetadata"]).array("APCP_surface")
    return chunk_keys(spec, [(0, size) for size in spec.shape])


def _coordinate_objects(metadata_objects: dict[str, bytes]) -> dict[str, bytes]:
    """Return one opaque object per coordinate chunk of a synthetic store."""
    metadata = parse_consolidated_metadata(metadata_objects[".zmetadata"])
    objects = {}
    for name in ("time", "latitude", "longitude"):
        spec = metadata.array(name)
        for key in chunk_keys(spec, [(0, spec.shape[0])]):
            objects[key] = f"coordinate {key}".encode("ascii")
    return objects


def _chunk_payload(key: str) -> bytes:
    """Return a deterministic opaque payload whose size depends on the chunk index."""
    indices = [int(part) for part in key.split("/")[1].split(".")]
    return (key.encode("ascii") * 40)[: 100 + 7 * sum(indices)]


def _source(base_url: str, **settings: Any) -> HttpObjectSource:
    """Return a source for the synthetic bucket that retries without waiting."""
    settings.setdefault("backoff_seconds", 0.0)
    return HttpObjectSource(base_url, **settings)


def test_get_returns_verbatim_bytes_and_normalized_headers(bucket_server: tuple[Bucket, str]) -> None:
    """Object bytes are verbatim; Last-Modified is normalized to ISO 8601 UTC."""
    bucket, base_url = bucket_server
    payload = bytes(range(256)) * 4
    bucket.objects["1980.zarr/APCP_surface/0.0.0"] = payload
    result = _source(base_url).get(1980, "APCP_surface/0.0.0")
    assert result.key == "APCP_surface/0.0.0"
    assert result.data == payload
    assert result.etag == _etag(payload)
    assert result.last_modified == MODIFIED


def test_get_reports_http_404_as_absent(bucket_server: tuple[Bucket, str]) -> None:
    """A missing object returns no data and is requested once."""
    bucket, base_url = bucket_server
    result = _source(base_url).get(1980, "APCP_surface/61.0.3")
    assert (result.data, result.etag, result.last_modified) == (None, "", "")
    assert bucket.object_requests("1980.zarr/APCP_surface/61.0.3") == 1


@pytest.mark.parametrize("statuses", [[503], [429], [500, 502, 504]])
def test_get_retries_throttling_and_server_errors(bucket_server: tuple[Bucket, str], statuses: list[int]) -> None:
    """HTTP 429 and 5xx responses are retried until the object arrives."""
    bucket, base_url = bucket_server
    key = "1980.zarr/APCP_surface/1.0.0"
    bucket.objects[key] = b"payload"
    bucket.fail_next[key] = list(statuses)
    assert _source(base_url, retries=3).get(1980, "APCP_surface/1.0.0").data == b"payload"
    assert bucket.object_requests(key) == len(statuses) + 1


def test_get_retries_bodies_shorter_than_content_length(bucket_server: tuple[Bucket, str]) -> None:
    """A truncated body is retried."""
    bucket, base_url = bucket_server
    key = "1980.zarr/APCP_surface/2.0.0"
    bucket.objects[key] = bytes(range(250)) * 4
    bucket.truncate_next[key] = 2
    assert _source(base_url, retries=2).get(1980, "APCP_surface/2.0.0").data == bytes(range(250)) * 4
    assert bucket.object_requests(key) == 3


class _DeclaredLengthResponse:
    """A response whose reader returns ``body`` whatever its ``Content-Length`` header declares."""

    status = 200

    def __init__(self, body: bytes, length: str) -> None:
        self._body = body
        self.headers = email.message.Message()
        self.headers["Content-Length"] = length

    def read(self) -> bytes:
        return self._body

    def __enter__(self) -> _DeclaredLengthResponse:
        return self

    def __exit__(self, *exc: object) -> None:
        return None


class _DeclaredLengthSource(HttpObjectSource):
    """A source whose every attempt answers with one fixed body and ``Content-Length``."""

    def __init__(self, length: str) -> None:
        super().__init__("https://example.invalid", retries=2, backoff_seconds=0.0)
        self.length = length
        self.calls = 0

    def _open(self, url: str) -> _DeclaredLengthResponse:
        self.calls += 1
        return _DeclaredLengthResponse(b"abc", self.length)


@pytest.mark.parametrize("length", ["3, 3", "three", "-1", ""])
def test_a_malformed_content_length_is_ignored(length: str) -> None:
    """A Content-Length that is not a byte count checks nothing, as for the Atlas 14 fetch: the body is read once."""
    source = _DeclaredLengthSource(length)
    assert source.get(2020, ".zmetadata").data == b"abc"
    assert source.calls == 1


def test_a_body_shorter_than_its_content_length_is_still_retried() -> None:
    source = _DeclaredLengthSource("4")
    with pytest.raises(ConnectionError, match="received 3 of 4 bytes"):
        source.get(2020, ".zmetadata")
    assert source.calls == 3


def test_a_content_length_with_surrounding_space_is_read() -> None:
    """Optional white space around the field value is not part of it (RFC 9110)."""
    source = _DeclaredLengthSource(" 3 ")
    assert source.get(2020, ".zmetadata").data == b"abc"
    assert source.calls == 1


def test_https_sources_refuse_a_redirect_that_leaves_https(monkeypatch: pytest.MonkeyPatch) -> None:
    """An HTTPS source opens through the HTTPS-only opener, and a refused redirect is not retried."""
    calls = []

    def refuse(request: urllib.request.Request, timeout: float) -> Any:
        calls.append((request.full_url, timeout))
        raise _https.InsecureRedirectError(f"refusing the redirect from {request.full_url} to http://mirror/")

    monkeypatch.setattr(_https, "open_https", refuse)
    with pytest.raises(_https.InsecureRedirectError, match="http://mirror/"):
        _source("https://bucket.example", retries=3, timeout=7.0).get(1980, ".zmetadata")
    assert calls == [("https://bucket.example/1980.zarr/.zmetadata", 7.0)]


def test_the_https_only_opener_refuses_a_downgrade_redirect() -> None:
    """The handler HTTPS sources open through follows no redirect from HTTPS to HTTP."""
    request = urllib.request.Request("https://noaa-nws-aorc-v1-1-1km.s3.amazonaws.com/1980.zarr/.zmetadata")
    with pytest.raises(_https.InsecureRedirectError):
        _https.HttpsOnlyRedirectHandler().redirect_request(request, None, 301, "Moved", {},
                                                           "http://noaa-nws-aorc-v1-1-1km.s3.amazonaws.com/x")


def test_get_retries_transport_errors_raised_while_reading_the_body(monkeypatch: pytest.MonkeyPatch,
                                                                    bucket_server: tuple[Bucket, str]) -> None:
    """A TLS error raised by the first body read, after the connection is up, is retried."""
    bucket, base_url = bucket_server
    key = "1980.zarr/APCP_surface/6.0.0"
    bucket.objects[key] = b"payload"
    original = http.client.HTTPResponse.read
    failures = [ssl.SSLEOFError(8, "EOF occurred in violation of protocol")]

    def read_failing_once(self: http.client.HTTPResponse, *args: Any, **kwargs: Any) -> bytes:
        if failures:
            raise failures.pop()
        return original(self, *args, **kwargs)

    monkeypatch.setattr(http.client.HTTPResponse, "read", read_failing_once)
    assert _source(base_url, retries=2).get(1980, "APCP_surface/6.0.0").data == b"payload"
    assert not failures
    assert bucket.object_requests(key) == 2


def test_get_raises_after_exhausting_retries(bucket_server: tuple[Bucket, str]) -> None:
    """The last transient error propagates once the retries are spent."""
    bucket, base_url = bucket_server
    key = "1980.zarr/APCP_surface/3.0.0"
    bucket.objects[key] = b"payload"
    bucket.fail_next[key] = [503, 503, 503]
    with pytest.raises(urllib.error.HTTPError) as caught:
        _source(base_url, retries=2).get(1980, "APCP_surface/3.0.0")
    assert caught.value.code == 503
    assert bucket.object_requests(key) == 3


def test_get_does_not_retry_other_client_errors(bucket_server: tuple[Bucket, str]) -> None:
    """A 4xx other than 404 and 429 raises at once."""
    bucket, base_url = bucket_server
    key = "1980.zarr/APCP_surface/4.0.0"
    bucket.objects[key] = b"payload"
    bucket.fail_next[key] = [403]
    with pytest.raises(urllib.error.HTTPError) as caught:
        _source(base_url, retries=5).get(1980, "APCP_surface/4.0.0")
    assert caught.value.code == 403
    assert bucket.object_requests(key) == 1


def test_get_retries_connection_failures_then_raises() -> None:
    """Refused connections are retried and finally raise URLError."""
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    with pytest.raises(urllib.error.URLError):
        _source(f"http://127.0.0.1:{port}", timeout=5.0, retries=1).get(1980, ".zmetadata")


def test_retry_delays_double(monkeypatch: pytest.MonkeyPatch, bucket_server: tuple[Bucket, str]) -> None:
    """Retry attempt ``n`` waits ``backoff_seconds * 2**n`` seconds after a server error that is not throttling."""
    bucket, base_url = bucket_server
    key = "1980.zarr/APCP_surface/5.0.0"
    bucket.objects[key] = b"payload"
    bucket.fail_next[key] = [500, 502, 504]
    bucket.failure_headers[key] = {"Retry-After": "7"}
    delays: list[float] = []
    monkeypatch.setattr(fetch_module.time, "sleep", delays.append)
    HttpObjectSource(base_url, retries=3, backoff_seconds=0.5, random_fraction=lambda: 0.9).get(1980, "APCP_surface/5.0.0")
    assert delays == [0.5, 1.0, 2.0]


@pytest.mark.parametrize("status", [429, 503])
def test_throttled_retries_add_bounded_jitter(bucket_server: tuple[Bucket, str], status: int) -> None:
    """After 429 or 503 the doubling wait grows by the drawn fraction of up to one half, clamped to [0, 1]."""
    bucket, base_url = bucket_server
    key = "1980.zarr/APCP_surface/7.0.0"
    bucket.objects[key] = b"payload"
    bucket.fail_next[key] = [status] * 4
    fractions = iter([0.0, 0.5, 1.0, 7.0])
    delays: list[float] = []
    source = HttpObjectSource(base_url, retries=4, backoff_seconds=0.5, sleep=delays.append,
                              random_fraction=lambda: next(fractions))
    assert source.get(1980, "APCP_surface/7.0.0").data == b"payload"
    assert delays == [0.5, 1.25, 3.0, 6.0]


FUTURE_DATE = "Fri, 31 Dec 9999 23:59:59 GMT"
PAST_DATE = "Wed, 21 Oct 2015 07:28:00 GMT"


@pytest.mark.parametrize(("header", "fraction", "expected"), [
    ("7", 0.0, [7.0, 7.0]),
    ("7", 0.5, [8.75, 8.75]),
    ("0", 0.0, [0.5, 1.0]),
    ("3600", 0.0, [30.0, 30.0]),
    ("3600", 1.0, [45.0, 45.0]),
    (FUTURE_DATE, 0.0, [30.0, 30.0]),
    (PAST_DATE, 0.0, [0.5, 1.0]),
    ("soon", 0.0, [0.5, 1.0]),
    ("1.5", 0.0, [0.5, 1.0]),
    ("9" * 400, 0.0, [30.0, 30.0]),
    ("9" * 5000, 1.0, [45.0, 45.0]),
])
def test_retry_after_lengthens_throttled_waits_within_the_limit(bucket_server: tuple[Bucket, str], header: str,
                                                                fraction: float, expected: list[float]) -> None:
    """Retry-After raises the wait, is limited by max_retry_after_seconds, and malformed values are ignored."""
    bucket, base_url = bucket_server
    key = "1980.zarr/APCP_surface/8.0.0"
    bucket.objects[key] = b"payload"
    bucket.fail_next[key] = [503, 429]
    bucket.failure_headers[key] = {"Retry-After": header}
    delays: list[float] = []
    source = HttpObjectSource(base_url, retries=2, backoff_seconds=0.5, max_retry_after_seconds=30.0,
                              sleep=delays.append, random_fraction=lambda: fraction)
    assert source.get(1980, "APCP_surface/8.0.0").data == b"payload"
    assert delays == expected


@pytest.mark.parametrize(("value", "expected"), [
    ("12", 12.0), (" 12 ", 12.0), ("0", 0.0), ("Wed, 21 Oct 2015 07:28:10 GMT", 10.0), (PAST_DATE, 0.0),
    ("Wed, 21 Oct 2015 07:28:00 GMT", 0.0), (None, None), ("", None), ("-5", None), ("1.5", None),
    ("²", None), ("next week", None), ("9" * 300, float("9" * 300)), ("9" * 301, float("inf")),
    ("9" * 309, float("inf")), ("9" * 4301, float("inf")), ("0" * 5000 + "7", 7.0),
])
def test_retry_after_parses_delay_seconds_and_http_dates(value: str | None, expected: float | None) -> None:
    """Delay seconds are ASCII digits, any number of them; an HTTP date counts from now and never goes negative."""
    now = datetime(2015, 10, 21, 7, 28, 0, tzinfo=timezone.utc)
    assert fetch_module._retry_after_seconds(value, now) == expected


@pytest.mark.parametrize("draw", [float("nan"), float("inf"), float("-inf")])
def test_a_jitter_draw_that_is_not_finite_counts_as_zero(bucket_server: tuple[Bucket, str], draw: float) -> None:
    """A random fraction that is NaN or infinite adds no jitter instead of breaking the retry."""
    bucket, base_url = bucket_server
    key = "1980.zarr/APCP_surface/9.0.0"
    bucket.objects[key] = b"payload"
    bucket.fail_next[key] = [429, 503]
    delays: list[float] = []
    source = HttpObjectSource(base_url, retries=2, backoff_seconds=0.5, sleep=delays.append,
                              random_fraction=lambda: draw)
    assert source.get(1980, "APCP_surface/9.0.0").data == b"payload"
    assert delays == [0.5, 1.0]


def test_list_objects_follows_continuation_tokens(bucket_server: tuple[Bucket, str]) -> None:
    """Listings return every matching key of one store across pages."""
    bucket, base_url = bucket_server
    bucket.page_size = 2
    sizes = {f"APCP_surface/1.{y}.{x}": 50 + 10 * y + x for y in range(2) for x in range(3)}
    for key, size in sizes.items():
        bucket.objects[f"1980.zarr/{key}"] = bytes(size)
    bucket.objects["1980.zarr/APCP_surface/10.0.0"] = b"another time chunk"
    bucket.objects["1981.zarr/APCP_surface/1.0.0"] = b"another store"
    listing = _source(base_url).list_objects(1980, "APCP_surface/1.")
    assert listing == {key: (size, _etag(bytes(size)), MODIFIED) for key, size in sizes.items()}
    assert bucket.listing_requests() == 3


def test_probe_stores_records_present_and_absent_stores(tmp_path: Path, bucket_server: tuple[Bucket, str],
                                                        small_store_metadata: dict[str, bytes]) -> None:
    """Present stores are recorded with their .zmetadata digest; missing stores as None."""
    bucket, base_url = bucket_server
    bucket.put_store(1980, small_store_metadata)
    cache = ChunkCache(tmp_path)
    document = small_store_metadata[".zmetadata"]
    expected = {1980: {"zmetadata_sha256": hashlib.sha256(document).hexdigest(), "etag": _etag(document),
                       "last_modified": MODIFIED}, 1981: None}
    assert StoreFetcher(cache, _source(base_url)).probe_stores([1981, 1980]) == expected
    assert cache.read_snapshot() == expected
    assert ChunkCache(tmp_path).read_object(1980, ".zmetadata", verify=True) == document


def test_probe_stores_reuses_the_snapshot_unless_refreshed(tmp_path: Path, bucket_server: tuple[Bucket, str],
                                                           small_store_metadata: dict[str, bytes]) -> None:
    """A store that appears later stays absent until an explicit refresh."""
    bucket, base_url = bucket_server
    bucket.put_store(1980, small_store_metadata)
    fetcher = StoreFetcher(ChunkCache(tmp_path), _source(base_url))
    fetcher.probe_stores([1980, 1981])
    bucket.put_store(1981, small_store_metadata)
    assert fetcher.probe_stores([1980, 1981])[1981] is None
    assert bucket.object_requests("1981.zarr/.zmetadata") == 1
    assert fetcher.probe_stores([1980, 1981, 1982])[1982] is None
    assert fetcher.probe_stores([1981], refresh=True)[1981] is not None
    assert bucket.object_requests("1981.zarr/.zmetadata") == 2


def test_refresh_refuses_a_store_that_changed_while_cached(tmp_path: Path, bucket_server: tuple[Bucket, str],
                                                           small_store_metadata: dict[str, bytes]) -> None:
    """A changed store must be evicted before a refresh records it."""
    bucket, base_url = bucket_server
    bucket.put_store(1980, small_store_metadata)
    cache = ChunkCache(tmp_path)
    fetcher = StoreFetcher(cache, _source(base_url))
    fetcher.probe_stores([1980])
    changed = small_store_metadata[".zmetadata"] + b"\n"
    bucket.objects["1980.zarr/.zmetadata"] = changed
    with pytest.raises(RuntimeError, match="evict"):
        fetcher.probe_stores([1980], refresh=True)
    cache.evict(1980)
    assert fetcher.probe_stores([1980], refresh=True)[1980]["zmetadata_sha256"] == hashlib.sha256(changed).hexdigest()


def test_probe_stores_keeps_entries_probed_before_a_refresh_failure(tmp_path: Path, bucket_server: tuple[Bucket, str],
                                                                    small_store_metadata: dict[str, bytes]) -> None:
    """A refresh that fails on a later year still records the years already probed."""
    bucket, base_url = bucket_server
    coordinates = _coordinate_objects(small_store_metadata)
    bucket.put_store(1980, {**small_store_metadata, **coordinates})
    bucket.put_store(1981, small_store_metadata)
    cache = ChunkCache(tmp_path)
    fetcher = StoreFetcher(cache, _source(base_url))
    fetcher.probe_stores([1980, 1981])
    changed = small_store_metadata[".zmetadata"] + b"\n"
    bucket.objects["1980.zarr/.zmetadata"] = changed
    cache.evict(1980)
    bucket.fail_next["1981.zarr/.zmetadata"] = [403]
    with pytest.raises(urllib.error.HTTPError):
        fetcher.probe_stores([1980, 1981], refresh=True)
    assert cache.read_snapshot()[1980]["zmetadata_sha256"] == hashlib.sha256(changed).hexdigest()
    del bucket.fail_next["1981.zarr/.zmetadata"]
    result = fetcher.probe_stores([1980, 1981], refresh=True)
    assert result[1980] is not None and result[1981] is not None
    assert fetcher.ensure_metadata(1980).array("APCP_surface").shape == (30, 10, 12)


def test_ensure_metadata_caches_metadata_and_coordinates(tmp_path: Path, bucket_server: tuple[Bucket, str],
                                                         small_store_metadata: dict[str, bytes]) -> None:
    """Every metadata object and coordinate chunk is cached verbatim; no precipitation chunk is read."""
    bucket, base_url = bucket_server
    coordinates = _coordinate_objects(small_store_metadata)
    assert sorted(coordinates) == ["latitude/0", "longitude/0", "time/0", "time/1", "time/2"]
    bucket.put_store(1980, {**small_store_metadata, **coordinates})
    cache = ChunkCache(tmp_path)
    fetcher = StoreFetcher(cache, _source(base_url))
    fetcher.probe_stores([1980])
    metadata = fetcher.ensure_metadata(1980)
    assert metadata.array("APCP_surface").shape == (30, 10, 12)
    reopened = ChunkCache(tmp_path)
    assert reopened.cached_keys(1980) == frozenset(small_store_metadata) | frozenset(coordinates)
    for key, data in {**small_store_metadata, **coordinates}.items():
        assert reopened.read_object(1980, key, verify=True) == data
    assert not any(path.startswith("/1980.zarr/APCP_surface/") and not path.endswith((".zarray", ".zattrs"))
                   for path in bucket.requests)


def test_ensure_metadata_needs_a_probed_present_store(tmp_path: Path, bucket_server: tuple[Bucket, str]) -> None:
    """Unprobed years raise LookupError; years recorded absent raise FileNotFoundError."""
    _, base_url = bucket_server
    fetcher = StoreFetcher(ChunkCache(tmp_path), _source(base_url))
    with pytest.raises(LookupError):
        fetcher.ensure_metadata(1980)
    fetcher.probe_stores([1980])
    with pytest.raises(FileNotFoundError):
        fetcher.ensure_metadata(1980)


def test_ensure_metadata_rejects_a_missing_coordinate_chunk(tmp_path: Path, bucket_server: tuple[Bucket, str],
                                                            small_store_metadata: dict[str, bytes]) -> None:
    """Coordinates must be complete."""
    bucket, base_url = bucket_server
    coordinates = _coordinate_objects(small_store_metadata)
    del coordinates["time/2"]
    bucket.put_store(1980, {**small_store_metadata, **coordinates})
    fetcher = StoreFetcher(ChunkCache(tmp_path), _source(base_url))
    fetcher.probe_stores([1980])
    with pytest.raises(FileNotFoundError, match="time/2"):
        fetcher.ensure_metadata(1980)


def test_budget_reports_cached_known_and_estimated_bytes(tmp_path: Path, bucket_server: tuple[Bucket, str],
                                                         small_store_metadata: dict[str, bytes]) -> None:
    """Known bytes come from sampled listings; the estimate scales them to every object to fetch."""
    bucket, base_url = bucket_server
    keys = _precipitation_keys(small_store_metadata)
    absent = {"APCP_surface/0.0.2", "APCP_surface/2.1.1"}
    present = {key: _chunk_payload(key) for key in keys if key not in absent}
    bucket.put_store(1980, present)
    cache = ChunkCache(tmp_path)
    precached = ("APCP_surface/1.0.0", "APCP_surface/1.2.2")
    for key in precached:
        cache.put_object(1980, key, present[key], _etag(present[key]), MODIFIED)
    cache.flush(1980)
    report = StoreFetcher(cache, _source(base_url)).budget({1980: keys}, sample_prefixes_per_year=2)
    pending = [key for key in keys if key not in precached]
    sampled = [key for key in pending if key.startswith(("APCP_surface/0.", "APCP_surface/2."))]
    bytes_known = sum(len(present.get(key, b"")) for key in sampled)
    assert report.stores == (1980,)
    assert (report.objects_cached, report.objects_to_fetch) == (2, 25)
    assert report.bytes_known == bytes_known
    assert report.bytes_estimated == bytes_known + bytes_known * (25 - len(sampled)) // len(sampled)
    assert report.bytes_on_disk == cache.disk_usage()
    assert report.free_disk_bytes > 0
    assert bucket.listing_requests() == 2


def test_budget_report_format_is_human_readable() -> None:
    """The summary lists every quantity, with bytes in gigabytes to two decimals."""
    report = BudgetReport(stores=(1980, 1981), objects_cached=2, objects_to_fetch=25, bytes_known=1_234_567_890,
                          bytes_estimated=2_000_000_000, bytes_on_disk=5_000_000, free_disk_bytes=600_123_456_789)
    assert report.format() == "\n".join([
        "Stores: 1980, 1981",
        "Objects already cached or recorded absent: 2",
        "Objects to fetch: 25",
        "Bytes known from listings: 1.23 GB",
        "Bytes estimated to fetch: 2.00 GB",
        "Bytes on disk under the cache root: 0.01 GB",
        "Free disk space: 600.12 GB",
    ])


def test_fetch_downloads_records_absent_and_skips_cached(tmp_path: Path, bucket_server: tuple[Bucket, str],
                                                         small_store_metadata: dict[str, bytes]) -> None:
    """A fetch stores every present chunk verbatim, records 404s, skips cached keys, and is idempotent."""
    bucket, base_url = bucket_server
    keys = _precipitation_keys(small_store_metadata)
    absent = {"APCP_surface/0.0.2", "APCP_surface/2.1.1"}
    present = {key: _chunk_payload(key) for key in keys if key not in absent}
    bucket.put_store(1980, present)
    cache = ChunkCache(tmp_path)
    precached = ["APCP_surface/0.0.0", "APCP_surface/1.1.1", "APCP_surface/2.2.2"]
    for key in precached:
        cache.put_object(1980, key, present[key], _etag(present[key]), MODIFIED)
    cache.flush(1980)
    calls: list[tuple[int, int]] = []
    fetcher = StoreFetcher(cache, _source(base_url), max_workers=4, flush_every=5)
    result = fetcher.fetch({1980: keys}, progress=lambda done, total: calls.append((done, total)))
    fetched_bytes = sum(len(data) for key, data in present.items() if key not in precached)
    assert (result.fetched, result.absent, result.skipped, result.bytes_fetched) == (22, 2, 3, fetched_bytes)
    assert result.elapsed_seconds >= 0.0
    assert calls == [(done, 24) for done in range(1, 25)]
    reopened = ChunkCache(tmp_path)
    for key in keys:
        if key in absent:
            assert reopened.is_absent(1980, key)
        else:
            assert reopened.read_object(1980, key, verify=True) == present[key]
    assert all(bucket.object_requests(f"1980.zarr/{key}") == 0 for key in precached)
    again = fetcher.fetch({1980: keys})
    assert (again.fetched, again.absent, again.skipped, again.bytes_fetched) == (0, 0, 27, 0)


def test_fetch_flushes_manifests_every_flush_every_objects(tmp_path: Path, bucket_server: tuple[Bucket, str],
                                                           monkeypatch: pytest.MonkeyPatch,
                                                           small_store_metadata: dict[str, bytes]) -> None:
    """Twelve objects with flush_every=5 flush after 5, after 10, and at the end."""
    bucket, base_url = bucket_server
    keys = _precipitation_keys(small_store_metadata)[:12]
    bucket.put_store(1980, {key: _chunk_payload(key) for key in keys})
    cache = ChunkCache(tmp_path)
    flushes: list[int] = []
    original = cache.flush
    monkeypatch.setattr(cache, "flush", lambda year: (flushes.append(year), original(year)))
    StoreFetcher(cache, _source(base_url), max_workers=2, flush_every=5).fetch({1980: keys})
    assert flushes == [1980, 1980, 1980]


def test_fetch_flushes_then_reraises_the_first_unrecoverable_error(tmp_path: Path, bucket_server: tuple[Bucket, str],
                                                                   small_store_metadata: dict[str, bytes]) -> None:
    """Objects recorded before a failure survive it, and a rerun fetches only the rest."""
    bucket, base_url = bucket_server
    keys = sorted(_precipitation_keys(small_store_metadata))[:10]
    bucket.put_store(1980, {key: _chunk_payload(key) for key in keys})
    failing = keys[4]
    bucket.fail_next[f"1980.zarr/{failing}"] = [403]
    fetcher = StoreFetcher(ChunkCache(tmp_path), _source(base_url), max_workers=1, flush_every=1000)
    with pytest.raises(urllib.error.HTTPError):
        fetcher.fetch({1980: keys})
    survived = ChunkCache(tmp_path).cached_keys(1980)
    assert set(keys[:4]) <= survived
    assert failing not in survived
    assert len(survived) in (4, 5)
    resumed = StoreFetcher(ChunkCache(tmp_path), _source(base_url)).fetch({1980: keys})
    assert (resumed.skipped, resumed.fetched) == (len(survived), 10 - len(survived))
    assert ChunkCache(tmp_path).cached_keys(1980) == frozenset(keys)


def test_fetch_rejects_unsafe_keys_before_any_request(tmp_path: Path, bucket_server: tuple[Bucket, str]) -> None:
    """Key validation happens before the first request."""
    bucket, base_url = bucket_server
    with pytest.raises(ValueError):
        StoreFetcher(ChunkCache(tmp_path), _source(base_url)).fetch({1980: ["APCP_surface/0.0.0", "../escape"]})
    assert bucket.requests == []


@pytest.mark.parametrize(("keyword", "value"), [("max_workers", 0), ("flush_every", 0)])
def test_store_fetcher_rejects_non_positive_settings(tmp_path: Path, keyword: str, value: int) -> None:
    """Worker counts and flush intervals are positive."""
    with pytest.raises(ValueError):
        StoreFetcher(ChunkCache(tmp_path), **{keyword: value})


@pytest.mark.parametrize(("keyword", "value"), [("timeout", 0.0), ("retries", -1), ("backoff_seconds", -0.5),
                                                ("max_retry_after_seconds", -1.0)])
def test_http_source_rejects_invalid_settings(keyword: str, value: float) -> None:
    """Timeouts are positive; retries, backoff, and the Retry-After limit are not negative."""
    with pytest.raises(ValueError):
        HttpObjectSource(**{keyword: value})



def test_a_404_without_no_such_key_raises_at_once(bucket_server: tuple[Bucket, str]) -> None:
    """Only NoSuchKey means absent: a 404 without an error code raises, names the root, and is not retried."""
    bucket, base_url = bucket_server
    key = "1980.zarr/APCP_surface/0.0.1"
    bucket.objects[key] = b"payload"
    bucket.fail_next[key] = [404]
    with pytest.raises(urllib.error.HTTPError) as caught:
        _source(base_url, retries=3).get(1980, "APCP_surface/0.0.1")
    assert caught.value.code == 404
    assert "without NoSuchKey" in str(caught.value) and base_url in str(caught.value)
    assert bucket.object_requests(key) == 1


class _MissingBucketHandler(BaseHTTPRequestHandler):
    """Answer every request as an endpoint whose bucket does not exist."""

    def log_message(self, format: str, *args: Any) -> None:
        """Silence per-request logging."""

    def do_GET(self) -> None:
        """Answer NoSuchBucket."""
        body = b"<?xml version='1.0'?><Error><Code>NoSuchBucket</Code><BucketName>aorc</BucketName></Error>"
        self.server.paths.append(self.path)  # type: ignore[attr-defined]
        self.send_response(404)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


@pytest.fixture
def missing_bucket() -> Iterator[tuple[list[str], str]]:
    """Serve an endpoint that answers NoSuchBucket; yield its request paths and root URL."""
    server = ThreadingHTTPServer(("127.0.0.1", 0), _MissingBucketHandler)
    server.paths = []  # type: ignore[attr-defined]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield server.paths, f"http://127.0.0.1:{server.server_address[1]}"  # type: ignore[attr-defined]
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=10)


def test_a_missing_bucket_raises_and_records_nothing_absent(tmp_path: Path,
                                                            missing_bucket: tuple[list[str], str]) -> None:
    """NoSuchBucket raises from get, probe, listing, and fetch; no store or chunk is recorded absent."""
    paths, base_url = missing_bucket
    source = _source(base_url, retries=2)
    with pytest.raises(urllib.error.HTTPError, match="NoSuchBucket") as caught:
        source.get(1980, ".zmetadata")
    assert caught.value.code == 404
    with pytest.raises(urllib.error.HTTPError, match="NoSuchBucket"):
        source.list_objects(1980, "APCP_surface/0.")
    cache = ChunkCache(tmp_path)
    fetcher = StoreFetcher(cache, source, max_workers=2)
    with pytest.raises(urllib.error.HTTPError, match="NoSuchBucket"):
        fetcher.probe_stores([1980, 1981])
    assert cache.read_snapshot() == {}
    with pytest.raises(urllib.error.HTTPError, match="NoSuchBucket"):
        fetcher.fetch({1980: ["APCP_surface/0.0.0", "APCP_surface/0.0.1"]})
    assert not cache.is_absent(1980, "APCP_surface/0.0.0") and not cache.is_absent(1980, "APCP_surface/0.0.1")
    assert len(paths) == 5


def test_a_listing_404_without_no_such_key_raises_an_http_error(bucket_server: tuple[Bucket, str]) -> None:
    """A root that answers listings with a bare 404 raises the HTTP error, not a ValueError."""
    bucket, base_url = bucket_server
    bucket.fail_next[""] = [404]
    with pytest.raises(urllib.error.HTTPError, match="without NoSuchKey"):
        _source(base_url).list_objects(1980, "APCP_surface/0.")


@live
def test_live_listing_and_absent_chunk() -> None:
    """The public bucket lists coordinate chunks and answers 404 for a missing chunk."""
    source = HttpObjectSource()
    listing = source.list_objects(2024, "time/1")
    assert set(listing) == {"time/1", "time/10", "time/11"}
    assert all(size > 0 for size, _, _ in listing.values())
    assert source.get(2024, "APCP_surface/99999.0.0").data is None


def _kept(base_url: str, **settings: Any) -> KeptAliveObjectSource:
    """Return a kept-alive source for the synthetic bucket that retries without waiting."""
    settings.setdefault("backoff_seconds", 0.0)
    return KeptAliveObjectSource(base_url, **settings)


def test_the_kept_alive_source_reads_objects_absences_retries_and_listings_as_the_plain_source(
        bucket_server: tuple[Bucket, str]) -> None:
    """Verbatim bytes and headers, NoSuchKey as absent, 429 and 5xx retried, a short body retried, listings paged."""
    bucket, base_url = bucket_server
    payload = bytes(range(256)) * 4
    bucket.objects["1980.zarr/APCP_surface/0.0.0"] = payload
    bucket.objects["1980.zarr/APCP_surface/1.0.0"] = b"payload"
    bucket.fail_next["1980.zarr/APCP_surface/1.0.0"] = [503, 429, 500]
    bucket.objects["1980.zarr/APCP_surface/2.0.0"] = bytes(range(250)) * 4
    bucket.truncate_next["1980.zarr/APCP_surface/2.0.0"] = 2
    bucket.page_size = 2
    source = _kept(base_url, retries=3)

    got = source.get(1980, "APCP_surface/0.0.0")

    assert (got.data, got.etag, got.last_modified) == (payload, _etag(payload), MODIFIED)
    assert source.get(1980, "APCP_surface/61.0.3").data is None
    assert source.get(1980, "APCP_surface/1.0.0").data == b"payload"
    assert source.get(1980, "APCP_surface/2.0.0").data == bytes(range(250)) * 4
    assert set(source.list_objects(1980, "APCP_surface/")) == {"APCP_surface/0.0.0", "APCP_surface/1.0.0", "APCP_surface/2.0.0"}
    assert [bucket.object_requests(f"1980.zarr/APCP_surface/{k}") for k in ("0.0.0", "61.0.3", "1.0.0", "2.0.0")] == [1, 1, 4, 3]


def test_the_kept_alive_source_raises_what_the_plain_source_raises(bucket_server: tuple[Bucket, str]) -> None:
    """A 4xx other than 404 and 429 raises at once; a 5xx raises once the retries are spent."""
    bucket, base_url = bucket_server
    bucket.objects["1980.zarr/APCP_surface/3.0.0"] = b"payload"
    bucket.fail_next["1980.zarr/APCP_surface/3.0.0"] = [503, 503, 503]
    bucket.objects["1980.zarr/APCP_surface/4.0.0"] = b"payload"
    bucket.fail_next["1980.zarr/APCP_surface/4.0.0"] = [403]
    source = _kept(base_url, retries=2)

    with pytest.raises(urllib.error.HTTPError) as server_error:
        source.get(1980, "APCP_surface/3.0.0")
    with pytest.raises(urllib.error.HTTPError) as client_error:
        source.get(1980, "APCP_surface/4.0.0")

    assert (server_error.value.code, bucket.object_requests("1980.zarr/APCP_surface/3.0.0")) == (503, 3)
    assert (client_error.value.code, bucket.object_requests("1980.zarr/APCP_surface/4.0.0")) == (403, 1)


@pytest.mark.parametrize("base_url", ["file:///srv/aorc", "ftp://example.org/bucket", "data:text/plain,x", "https://",
                                      "/srv/aorc", ""])
def test_the_source_refuses_a_base_url_that_is_not_http_or_https(base_url: str) -> None:
    """The standard opener also reads file, ftp and data URLs; a source reads an HTTP object store only."""
    with pytest.raises(ValueError, match="https or http base URL with a host"):
        HttpObjectSource(base_url)


def test_the_kept_alive_source_refuses_a_base_url_without_a_host() -> None:
    with pytest.raises(ValueError, match="https or http"):
        KeptAliveObjectSource("ftp://example.org/bucket")


class _KeptAliveHandler(BaseHTTPRequestHandler):
    """Answer every GET with its path over HTTP/1.1, counting connections; close silently after the server's ``drop_after``-th answer."""

    protocol_version = "HTTP/1.1"

    def setup(self) -> None:
        super().setup()
        with self.server.lock:  # type: ignore[attr-defined]
            self.server.connections += 1  # type: ignore[attr-defined]

    def do_GET(self) -> None:  # noqa: N802 - the standard library's handler name
        body = self.path.encode("ascii")
        self.send_response(200)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)
        with self.server.lock:  # type: ignore[attr-defined]
            self.server.served += 1  # type: ignore[attr-defined]
            self.close_connection = self.server.served == self.server.drop_after  # type: ignore[attr-defined]

    def log_message(self, *args: Any) -> None:
        return None


def test_the_kept_alive_source_reuses_one_connection_and_reopens_one_the_server_closed_without_a_retry() -> None:
    """Six requests use two connections: the server drops the first after three answers, and the fourth is sent again at once."""
    server = ThreadingHTTPServer(("127.0.0.1", 0), _KeptAliveHandler)
    server.daemon_threads = True
    server.lock, server.connections, server.served, server.drop_after = threading.Lock(), 0, 0, 3  # type: ignore[attr-defined]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    waits: list[float] = []
    try:
        source = KeptAliveObjectSource(f"http://127.0.0.1:{server.server_address[1]}", sleep=waits.append)

        bodies = [source.get(1980, f"APCP_surface/{index}.0.0").data for index in range(6)]

        assert bodies == [f"/1980.zarr/APCP_surface/{index}.0.0".encode("ascii") for index in range(6)]
        assert server.connections == 2  # type: ignore[attr-defined]
        assert waits == []
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=10)


def test_the_kept_alive_source_opens_through_the_standard_library_behind_a_proxy(monkeypatch: pytest.MonkeyPatch) -> None:
    """With a proxy set for the base URL's scheme, every request takes the standard library's opener, which honours it."""
    opened: list[str] = []

    def standard_open(self: HttpObjectSource, url: str) -> Any:
        opened.append(url)
        return fetch_module._KeptResponse(200, b"payload", email.message.Message())

    monkeypatch.setattr(urllib.request, "getproxies", lambda: {"https": "http://proxy.example:3128"})
    monkeypatch.setattr(urllib.request, "proxy_bypass", lambda host: False)
    monkeypatch.setattr(HttpObjectSource, "_open", standard_open)

    data = KeptAliveObjectSource("https://bucket.example").get(1980, "APCP_surface/0.0.0").data

    assert data == b"payload" and opened == ["https://bucket.example/1980.zarr/APCP_surface/0.0.0"]


def test_closing_the_kept_alive_source_closes_every_threads_connection() -> None:
    """Connections opened on two threads are closed by close (and by leaving a with block), with no ResourceWarning."""
    import warnings

    server = ThreadingHTTPServer(("127.0.0.1", 0), _KeptAliveHandler)
    server.daemon_threads = True
    server.lock, server.connections, server.served, server.drop_after = threading.Lock(), 0, 0, -1  # type: ignore[attr-defined]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", ResourceWarning)
            with KeptAliveObjectSource(f"http://127.0.0.1:{server.server_address[1]}") as source:
                held = []

                def fetch(index: int) -> None:
                    source.get(1980, f"APCP_surface/{index}.0.0")
                    held.append(source._local.connection)

                workers = [threading.Thread(target=fetch, args=(index,)) for index in range(2)]
                for worker in workers:
                    worker.start()
                for worker in workers:
                    worker.join()
                assert len(held) == 2 and all(connection.sock is not None for connection in held)
            assert all(connection.sock is None for connection in held)
            assert server.connections == 2  # type: ignore[attr-defined]
            assert source.get(1980, "APCP_surface/9.0.0").data == b"/1980.zarr/APCP_surface/9.0.0"
            source.close()
    finally:
        server.shutdown()
        server.server_close()
