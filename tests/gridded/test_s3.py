"""Tests for the credentialed object-storage source: signing, addressing, errors, redaction, and cache identity.

A local server stands in for an object-storage endpoint. It checks every request's
Signature Version 4 header against the credentials it knows, serves path-style objects and
ListObjectsV2 pages, and injects failures. The signer itself is checked against the
published Amazon test vectors, so the server's own check is not circular.
"""

from __future__ import annotations

import hashlib
import json
import logging
import pickle
import re
import threading
import traceback
import urllib.error
import urllib.parse
from collections.abc import Iterator
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from xml.sax.saxutils import escape

import pytest

from stochastics._https import InsecureRedirectError
from stochastics.gridded.aorc import chunk_keys, parse_consolidated_metadata
from stochastics.gridded.cache import ChunkCache, inputs_fingerprint
from stochastics.gridded.fetch import HttpObjectSource, StoreFetcher
from stochastics.gridded.s3 import S3Credentials, S3ObjectSource, S3RequestError, _signed_headers

BUCKET = "aorc-mirror"
PREFIX = "mirror/aorc"
ACCESS_KEY = "AKIATESTMIRROR000001"
SECRET = "test-secret/0123456789abcdefghijklmnopqrstu"
TEMPORARY_KEY = "ASIATESTMIRROR000002"
TEMPORARY_SECRET = "temporary-secret/abcdefghij0123456789"
TOKEN = "FwoGZXIvYXdzEXAMPLE+session/token=="
LAST_MODIFIED_HTTP = "Thu, 13 Feb 2025 15:43:17 GMT"
LAST_MODIFIED_LISTING = "2025-02-13T15:43:17.000Z"
MODIFIED = "2025-02-13T15:43:17Z"
SECRETS = (ACCESS_KEY, SECRET, TEMPORARY_KEY, TEMPORARY_SECRET, TOKEN, "wrong-secret")


def _md5_etag(data: bytes) -> str:
    """Return the entity tag an object store reports for a single-part upload."""
    return '"' + hashlib.md5(data).hexdigest() + '"'


class FakeObjectStore:
    """Objects, credentials, and injected failures of the local object-storage endpoint.

    ``objects`` maps bucket keys to bytes. ``fail_next`` maps a bucket key, or ``"<listing>"``,
    to ``(status, error code, headers)`` answers sent before the real one. ``requests`` records
    ``(path, headers)`` of every request.
    """

    def __init__(self) -> None:
        self.objects: dict[str, bytes] = {}
        self.keys = {ACCESS_KEY: (SECRET, ""), TEMPORARY_KEY: (TEMPORARY_SECRET, TOKEN)}
        self.fail_next: dict[str, list[tuple[int, str, dict[str, str]]]] = {}
        self.page_size = 1000
        self.requests: list[tuple[str, dict[str, str]]] = []
        self.lock = threading.Lock()

    def put_store(self, year: int, objects: dict[str, bytes], prefix: str = PREFIX) -> None:
        """Add store-relative objects under ``<prefix>/<year>.zarr/``."""
        for key, data in objects.items():
            self.objects[f"{prefix}/{year}.zarr/{key}" if prefix else f"{year}.zarr/{key}"] = data

    def object_requests(self, key: str) -> int:
        """Return how many requests asked for one bucket key."""
        with self.lock:
            return sum(1 for path, _ in self.requests
                       if urllib.parse.unquote(urllib.parse.urlsplit(path).path) == f"/{BUCKET}/{key}")


def _error_body(code: str, extra: str = "") -> bytes:
    """Return an error document."""
    return f"<?xml version='1.0' encoding='UTF-8'?><Error><Code>{code}</Code>{extra}</Error>".encode()


class _StoreHandler(BaseHTTPRequestHandler):
    """Serve the ``FakeObjectStore`` of the server path-style, checking signatures."""

    def log_message(self, format: str, *args: Any) -> None:
        """Silence per-request logging."""

    def _send(self, status: int, body: bytes, headers: dict[str, str]) -> None:
        self.send_response(status)
        self.send_header("Content-Length", str(len(body)))
        for name, value in headers.items():
            self.send_header(name, value)
        self.end_headers()
        self.wfile.write(body)

    def _authenticate(self, store: FakeObjectStore) -> bool:
        """Answer an authentication failure and return False, or return True."""
        authorization = self.headers.get("Authorization", "")
        match = re.fullmatch(r"AWS4-HMAC-SHA256 Credential=([^/]+)/(\d{8})/([^/]+)/s3/aws4_request, "
                             r"SignedHeaders=([a-z0-9;-]+), Signature=([0-9a-f]{64})", authorization)
        if match is None:
            self._send(403, _error_body("AccessDenied"), {})
            return False
        key, _, region, _, signature = match.groups()
        if key not in store.keys:
            self._send(403, _error_body("InvalidAccessKeyId", f"<AWSAccessKeyId>{key}</AWSAccessKeyId>"), {})
            return False
        secret, token = store.keys[key]
        sent_token = self.headers.get("X-Amz-Security-Token", "")
        if sent_token != token:
            self._send(400, _error_body("InvalidToken", f"<Token-0>{escape(sent_token)}</Token-0>"), {})
            return False
        stamp = datetime.strptime(self.headers["X-Amz-Date"], "%Y%m%dT%H%M%SZ").replace(tzinfo=timezone.utc)
        expected = _signed_headers("GET", f"http://{self.headers['Host']}{self.path}", key, secret, token, region,
                                   stamp)["Authorization"]
        if not expected.endswith(f"Signature={signature}"):
            # Real endpoints echo the signed request, token and key id included, in this document.
            echo = (f"<AWSAccessKeyId>{key}</AWSAccessKeyId><StringToSign>x-amz-security-token:"
                    f"{escape(sent_token)}</StringToSign><CanonicalRequest>{escape(authorization)}</CanonicalRequest>")
            self._send(403, _error_body("SignatureDoesNotMatch", echo), {})
            return False
        return True

    def do_GET(self) -> None:
        """Answer one GET request."""
        store: FakeObjectStore = self.server.store  # type: ignore[attr-defined]
        parsed = urllib.parse.urlsplit(self.path)
        with store.lock:
            store.requests.append((self.path, dict(self.headers.items())))
        if not self._authenticate(store):
            return
        segments = parsed.path.split("/", 2)
        if segments[1] != BUCKET:
            self._send(404, _error_body("NoSuchBucket", f"<BucketName>{escape(segments[1])}</BucketName>"), {})
            return
        listing = len(segments) == 2
        key = "<listing>" if listing else urllib.parse.unquote(segments[2])
        with store.lock:
            failures = store.fail_next.get(key)
            injected = failures.pop(0) if failures else None
        if injected is not None:
            status, code, headers = injected
            self._send(status, _error_body(code), headers)
        elif listing:
            self._send_listing(store, urllib.parse.parse_qs(parsed.query))
        elif key not in store.objects:
            self._send(404, _error_body("NoSuchKey", f"<Key>{escape(key)}</Key>"), {})
        else:
            data = store.objects[key]
            self._send(200, data, {"ETag": _md5_etag(data), "Last-Modified": LAST_MODIFIED_HTTP})

    def _send_listing(self, store: FakeObjectStore, query: dict[str, list[str]]) -> None:
        """Send one ListObjectsV2 page; continuation tokens hold characters that need encoding."""
        prefix = query.get("prefix", [""])[0]
        token = query.get("continuation-token", ["page+/=0"])[0]
        start = int(token.rsplit("=", 1)[1])
        with store.lock:
            keys = sorted(key for key in store.objects if key.startswith(prefix))
            page = [(key, store.objects[key]) for key in keys[start:start + store.page_size]]
            truncated = start + store.page_size < len(keys)
        parts = ['<?xml version="1.0" encoding="UTF-8"?>',
                 '<ListBucketResult xmlns="http://s3.amazonaws.com/doc/2006-03-01/">',
                 f"<Name>{BUCKET}</Name><Prefix>{escape(prefix)}</Prefix>"]
        if truncated:
            parts.append(f"<NextContinuationToken>page+/={start + store.page_size}</NextContinuationToken>")
        parts.append(f"<IsTruncated>{'true' if truncated else 'false'}</IsTruncated>")
        for key, data in page:
            parts.append(f"<Contents><Key>{escape(key)}</Key><LastModified>{LAST_MODIFIED_LISTING}</LastModified>"
                         f"<ETag>{escape(_md5_etag(data), {chr(34): '&quot;'})}</ETag><Size>{len(data)}</Size>"
                         "</Contents>")
        parts.append("</ListBucketResult>")
        self._send(200, "".join(parts).encode("utf-8"), {"Content-Type": "application/xml"})


class _StoreServer(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self, store: FakeObjectStore) -> None:
        super().__init__(("127.0.0.1", 0), _StoreHandler)
        self.store = store


@pytest.fixture
def object_store() -> Iterator[tuple[FakeObjectStore, str]]:
    """Serve a fake object store on a free localhost port; yield it with its endpoint URL."""
    store = FakeObjectStore()
    server = _StoreServer(store)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield store, f"http://127.0.0.1:{server.server_address[1]}"
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=10)


def _mirror(endpoint: str, credentials: Any = None, **settings: Any) -> S3ObjectSource:
    """Return a source for the fake store that retries without waiting."""
    settings.setdefault("backoff_seconds", 0.0)
    settings.setdefault("prefix", PREFIX)
    return S3ObjectSource(BUCKET, credentials or S3Credentials(ACCESS_KEY, SECRET), endpoint_url=endpoint,
                          allow_http=True, **settings)


def _assert_no_secret(text: str) -> None:
    """Fail when text holds any credential of the tests."""
    for secret in SECRETS:
        assert secret not in text


# Signing


VECTOR_KEY = "AKIAIOSFODNN7EXAMPLE"
VECTOR_SECRET = "wJalrXUtnFEMI/K7MDENG/bPxRfiCYEXAMPLEKEY"


@pytest.mark.parametrize(("url", "extra", "signature"), [
    ("https://examplebucket.s3.amazonaws.com/test.txt", {"Range": "bytes=0-9"},
     "f0e8bdb87c964420e857bd35b5d6ed310bd44f0170aba48dd91039c6036bdb41"),
    ("https://examplebucket.s3.amazonaws.com/?max-keys=2&prefix=J", None,
     "34b48302e7b5fa45bde8084f4b7868a86f0a534bc59db6670ed5711ef69dc6f7"),
    ("https://examplebucket.s3.amazonaws.com/?lifecycle", None,
     "fea454ca298b7da1c68078a5d1bdbfbbe0d65c699e0f91ac7a200a0136783543"),
])
def test_signatures_match_the_published_signature_version_4_examples(url: str, extra: dict[str, str] | None,
                                                                     signature: str) -> None:
    """The signer reproduces Amazon's published header-signing examples for GET Object, ListObjects and a subresource."""
    headers = _signed_headers("GET", url, VECTOR_KEY, VECTOR_SECRET, "", "us-east-1",
                              datetime(2013, 5, 24, tzinfo=timezone.utc), extra)
    assert headers["Authorization"].endswith(f"Signature={signature}")
    assert headers["Authorization"].startswith(f"AWS4-HMAC-SHA256 Credential={VECTOR_KEY}/20130524/us-east-1/s3/")
    assert headers["X-Amz-Date"] == "20130524T000000Z"


def test_a_session_token_is_sent_and_signed() -> None:
    """Temporary credentials add the token header and sign it."""
    headers = _signed_headers("GET", "https://b.example.org/k", VECTOR_KEY, VECTOR_SECRET, TOKEN, "us-west-2",
                              datetime(2024, 1, 2, 3, 4, 5, tzinfo=timezone.utc))
    assert headers["X-Amz-Security-Token"] == TOKEN
    assert "SignedHeaders=host;x-amz-content-sha256;x-amz-date;x-amz-security-token," in headers["Authorization"]
    assert "/20240102/us-west-2/s3/aws4_request" in headers["Authorization"]


# Reading


def test_get_reads_signed_objects_under_a_prefix(object_store: tuple[FakeObjectStore, str]) -> None:
    """An object under the prefix arrives verbatim with its entity tag and modification time."""
    store, endpoint = object_store
    payload = bytes(range(256)) * 3
    store.put_store(1980, {"APCP_surface/0.0.0": payload})
    result = _mirror(endpoint).get(1980, "APCP_surface/0.0.0")
    assert (result.key, result.data, result.etag, result.last_modified) == (
        "APCP_surface/0.0.0", payload, _md5_etag(payload), MODIFIED)
    path, headers = store.requests[-1]
    assert path == f"/{BUCKET}/{PREFIX}/1980.zarr/APCP_surface/0.0.0"
    assert headers["Authorization"].startswith(f"AWS4-HMAC-SHA256 Credential={ACCESS_KEY}/")
    assert "X-Amz-Security-Token" not in headers


def test_get_reads_the_bucket_root_without_a_prefix(object_store: tuple[FakeObjectStore, str]) -> None:
    """An empty prefix reads ``<year>.zarr`` at the bucket root."""
    store, endpoint = object_store
    store.put_store(1981, {".zmetadata": b"{}"}, prefix="")
    assert _mirror(endpoint, prefix="").get(1981, ".zmetadata").data == b"{}"


def test_session_token_credentials_read_and_a_wrong_token_is_refused(object_store: tuple[FakeObjectStore, str]) -> None:
    """Temporary credentials sign with their token; a token that does not belong is a clear error."""
    store, endpoint = object_store
    store.put_store(1980, {"APCP_surface/0.0.0": b"payload"})
    source = _mirror(endpoint, S3Credentials(TEMPORARY_KEY, TEMPORARY_SECRET, TOKEN))
    assert source.get(1980, "APCP_surface/0.0.0").data == b"payload"
    assert store.requests[-1][1]["X-Amz-Security-Token"] == TOKEN
    with pytest.raises(S3RequestError) as caught:
        _mirror(endpoint, S3Credentials(TEMPORARY_KEY, TEMPORARY_SECRET, "another-token")).get(
            1980, "APCP_surface/0.0.0")
    assert caught.value.code == 400 and caught.value.error_code == "InvalidToken"
    assert "session token" in str(caught.value) and "another-token" not in str(caught.value)


def test_no_such_key_is_an_absent_object(object_store: tuple[FakeObjectStore, str]) -> None:
    """A missing object returns no data and is requested once."""
    store, endpoint = object_store
    result = _mirror(endpoint).get(1980, "APCP_surface/61.0.3")
    assert (result.data, result.etag, result.last_modified) == (None, "", "")
    assert store.object_requests(f"{PREFIX}/1980.zarr/APCP_surface/61.0.3") == 1


def test_a_missing_bucket_raises_at_once_instead_of_reporting_absent_objects(
        object_store: tuple[FakeObjectStore, str]) -> None:
    """NoSuchBucket is a 404 that never records a chunk absent."""
    store, endpoint = object_store
    source = S3ObjectSource("no-such-bucket", S3Credentials(ACCESS_KEY, SECRET), endpoint_url=endpoint,
                            allow_http=True, retries=3, backoff_seconds=0.0)
    with pytest.raises(S3RequestError) as caught:
        source.get(1980, ".zmetadata")
    assert caught.value.code == 404 and caught.value.error_code == "NoSuchBucket"
    assert isinstance(caught.value, urllib.error.HTTPError)
    assert "bucket does not exist" in str(caught.value)
    assert len(store.requests) == 1



def test_a_404_without_no_such_key_raises_at_once(object_store: tuple[FakeObjectStore, str]) -> None:
    """Only NoSuchKey is absent; a 404 without an error code is a clear error and is not retried."""
    store, endpoint = object_store
    store.put_store(1980, {"APCP_surface/0.0.1": b"payload"})
    store.fail_next[f"{PREFIX}/1980.zarr/APCP_surface/0.0.1"] = [(404, "", {})]
    with pytest.raises(S3RequestError) as caught:
        _mirror(endpoint, retries=3).get(1980, "APCP_surface/0.0.1")
    assert caught.value.code == 404 and "without NoSuchKey" in str(caught.value)
    assert store.object_requests(f"{PREFIX}/1980.zarr/APCP_surface/0.0.1") == 1

def test_list_objects_follows_encoded_continuation_tokens_under_a_prefix(
        object_store: tuple[FakeObjectStore, str]) -> None:
    """Every page is read; tokens holding ``+``, ``/`` and ``=`` are signed and sent encoded."""
    store, endpoint = object_store
    store.page_size = 2
    sizes = {f"APCP_surface/1.{y}.{x}": 50 + 10 * y + x for y in range(2) for x in range(3)}
    store.put_store(1980, {key: bytes(size) for key, size in sizes.items()})
    store.put_store(1980, {"APCP_surface/10.0.0": b"another time chunk"})
    store.put_store(1981, {"APCP_surface/1.0.0": b"another store"})
    store.objects["1980.zarr/APCP_surface/1.0.0"] = b"outside the prefix"
    listing = _mirror(endpoint).list_objects(1980, "APCP_surface/1.")
    assert listing == {key: (size, _md5_etag(bytes(size)), MODIFIED) for key, size in sizes.items()}
    paths = [path for path, _ in store.requests]
    assert len(paths) == 3
    assert paths[0] == f"/{BUCKET}?list-type=2&prefix=mirror%2Faorc%2F1980.zarr%2FAPCP_surface%2F1."
    assert "continuation-token=page%2B%2F%3D2" in paths[1]


def test_listing_and_get_through_the_anonymous_and_mirror_sources_agree(
        object_store: tuple[FakeObjectStore, str], bucket_server: tuple[Any, str]) -> None:
    """The same objects listed through either source give the same keys and sizes."""
    store, endpoint = object_store
    bucket, base_url = bucket_server
    objects = {f"APCP_surface/3.{y}.0": bytes(range(y + 5)) for y in range(4)}
    store.put_store(1980, objects)
    bucket.put_store(1980, objects)
    mirrored = _mirror(endpoint).list_objects(1980, "APCP_surface/3.")
    anonymous = HttpObjectSource(base_url).list_objects(1980, "APCP_surface/3.")
    assert {key: value[0] for key, value in mirrored.items()} == {key: value[0] for key, value in anonymous.items()}


# Retries and throttling


@pytest.mark.parametrize(("statuses", "codes", "retry_after", "fractions"), [
    ([503, 429], ["SlowDown", "TooManyRequests"], "7", [0.5, 0.25]),
    ([500, 502, 504], ["InternalError", "", ""], "7", [0.9, 0.9, 0.9]),
    ([503, 503], ["SlowDown", "SlowDown"], "3600", [1.0, 0.0]),
    ([503, 500], ["SlowDown", "InternalError"], "soon", [0.3, 0.3]),
])
def test_retry_waits_equal_the_anonymous_sources(object_store: tuple[FakeObjectStore, str],
                                                 bucket_server: tuple[Any, str], statuses: list[int],
                                                 codes: list[str], retry_after: str, fractions: list[float]) -> None:
    """Back-off, Retry-After, its limit, and jitter follow the anonymous source exactly."""
    store, endpoint = object_store
    bucket, base_url = bucket_server
    key = "APCP_surface/5.0.0"
    store.put_store(1980, {key: b"payload"})
    bucket.put_store(1980, {key: b"payload"})
    store.fail_next[f"{PREFIX}/1980.zarr/{key}"] = [(status, code, {"Retry-After": retry_after})
                                                    for status, code in zip(statuses, codes)]
    bucket.fail_next[f"1980.zarr/{key}"] = list(statuses)
    bucket.failure_headers[f"1980.zarr/{key}"] = {"Retry-After": retry_after}
    settings: dict[str, Any] = dict(retries=len(statuses), backoff_seconds=0.5, max_retry_after_seconds=30.0)
    waits: dict[str, list[float]] = {"mirror": [], "anonymous": []}
    draws = {name: iter(fractions) for name in waits}
    mirrored = _mirror(endpoint, sleep=waits["mirror"].append, random_fraction=lambda: next(draws["mirror"]),
                       **settings)
    anonymous = HttpObjectSource(base_url, sleep=waits["anonymous"].append,
                                 random_fraction=lambda: next(draws["anonymous"]), **settings)
    assert mirrored.get(1980, key).data == anonymous.get(1980, key).data == b"payload"
    assert len(waits["mirror"]) == len(statuses)
    assert waits["mirror"] == waits["anonymous"]
    assert store.object_requests(f"{PREFIX}/1980.zarr/{key}") == len(statuses) + 1


def test_throttle_back_off_sequence_is_the_documented_one(object_store: tuple[FakeObjectStore, str]) -> None:
    """After SlowDown with Retry-After the waits are max(back-off, Retry-After) lengthened by the jitter."""
    store, endpoint = object_store
    store.put_store(1980, {"APCP_surface/8.0.0": b"payload"})
    store.fail_next[f"{PREFIX}/1980.zarr/APCP_surface/8.0.0"] = [(503, "SlowDown", {"Retry-After": "7"}),
                                                                (503, "SlowDown", {}), (500, "InternalError", {})]
    fractions = iter([0.5, 1.0])
    waits: list[float] = []
    source = _mirror(endpoint, retries=3, backoff_seconds=0.5, sleep=waits.append,
                     random_fraction=lambda: next(fractions))
    assert source.get(1980, "APCP_surface/8.0.0").data == b"payload"
    assert waits == [8.75, 1.5, 2.0]


def test_retries_exhausted_raise_an_http_error_naming_the_code(object_store: tuple[FakeObjectStore, str]) -> None:
    """A persistent SlowDown raises S3RequestError, an HTTPError, after every retry."""
    store, endpoint = object_store
    store.put_store(1980, {"APCP_surface/3.0.0": b"payload"})
    store.fail_next[f"{PREFIX}/1980.zarr/APCP_surface/3.0.0"] = [(503, "SlowDown", {})] * 3
    with pytest.raises(urllib.error.HTTPError) as caught:
        _mirror(endpoint, retries=2, random_fraction=lambda: 0.0).get(1980, "APCP_surface/3.0.0")
    assert isinstance(caught.value, S3RequestError)
    assert caught.value.code == 503 and caught.value.error_code == "SlowDown"
    assert store.object_requests(f"{PREFIX}/1980.zarr/APCP_surface/3.0.0") == 3


def test_every_attempt_is_signed_with_the_providers_current_credentials(
        object_store: tuple[FakeObjectStore, str]) -> None:
    """A credential provider is consulted per attempt, so a retry signs with renewed credentials."""
    store, endpoint = object_store
    store.put_store(1980, {"APCP_surface/0.0.0": b"payload"})
    store.fail_next[f"{PREFIX}/1980.zarr/APCP_surface/0.0.0"] = [(500, "InternalError", {})]
    issued = iter([S3Credentials(TEMPORARY_KEY, TEMPORARY_SECRET, TOKEN), S3Credentials(ACCESS_KEY, SECRET)])
    calls: list[int] = []

    def provider() -> S3Credentials:
        calls.append(1)
        return next(issued)

    assert _mirror(endpoint, provider).get(1980, "APCP_surface/0.0.0").data == b"payload"
    assert len(calls) == 2
    assert [headers.get("X-Amz-Security-Token") for _, headers in store.requests] == [TOKEN, None]


@pytest.mark.parametrize("code", ["ExpiredToken", "TokenRefreshRequired"])
def test_an_expired_token_is_retried_once_with_the_providers_fresh_credentials(
        object_store: tuple[FakeObjectStore, str], code: str) -> None:
    """A 400 for an expired session token asks the provider again and repeats the request once."""
    store, endpoint = object_store
    key = f"{PREFIX}/1980.zarr/APCP_surface/0.0.0"
    store.put_store(1980, {"APCP_surface/0.0.0": b"payload"})
    store.fail_next[key] = [(400, code, {})]
    issued = iter([S3Credentials(TEMPORARY_KEY, TEMPORARY_SECRET, TOKEN), S3Credentials(ACCESS_KEY, SECRET)])
    calls: list[int] = []

    def provider() -> S3Credentials:
        calls.append(1)
        return next(issued)

    assert _mirror(endpoint, provider, retries=0).get(1980, "APCP_surface/0.0.0").data == b"payload"
    assert len(calls) == 2 and store.object_requests(key) == 2
    assert [headers.get("X-Amz-Security-Token") for _, headers in store.requests] == [TOKEN, None]


def test_an_expired_token_is_retried_only_once_and_never_for_fixed_credentials(
        object_store: tuple[FakeObjectStore, str]) -> None:
    """Fixed credentials cannot be renewed, and a provider that keeps an expired token is asked once more only."""
    store, endpoint = object_store
    key = f"{PREFIX}/1980.zarr/APCP_surface/0.0.0"
    store.put_store(1980, {"APCP_surface/0.0.0": b"payload"})
    store.fail_next[key] = [(400, "ExpiredToken", {})]
    with pytest.raises(S3RequestError) as caught:
        _mirror(endpoint).get(1980, "APCP_surface/0.0.0")
    assert caught.value.code == 400 and caught.value.error_code == "ExpiredToken"
    assert "renew" in str(caught.value) and store.object_requests(key) == 1
    store.fail_next[key] = [(400, "ExpiredToken", {})] * 3
    with pytest.raises(S3RequestError) as caught:
        _mirror(endpoint, lambda: S3Credentials(ACCESS_KEY, SECRET)).get(1980, "APCP_surface/0.0.0")
    assert caught.value.error_code == "ExpiredToken" and store.object_requests(key) == 3


def test_a_provider_that_returns_something_else_is_refused(object_store: tuple[FakeObjectStore, str]) -> None:
    """The provider must return S3Credentials."""
    _, endpoint = object_store
    with pytest.raises(TypeError, match="must return S3Credentials"):
        _mirror(endpoint, lambda: (ACCESS_KEY, SECRET)).get(1980, ".zmetadata")


# Errors and redaction


def test_a_wrong_secret_is_a_clear_error_without_credentials(object_store: tuple[FakeObjectStore, str],
                                                            caplog: pytest.LogCaptureFixture) -> None:
    """SignatureDoesNotMatch raises at once; neither the message, repr, traceback nor logs carry a credential."""
    store, endpoint = object_store
    store.put_store(1980, {"APCP_surface/0.0.0": b"payload"})
    caplog.set_level(logging.DEBUG)
    source = _mirror(endpoint, S3Credentials(TEMPORARY_KEY, "wrong-secret", TOKEN), retries=4)
    with pytest.raises(S3RequestError) as caught:
        source.get(1980, "APCP_surface/0.0.0")
    error = caught.value
    assert error.code == 403 and error.error_code == "SignatureDoesNotMatch"
    assert "check the secret access key" in str(error)
    assert f"bucket {BUCKET!r}" in str(error)
    assert len(store.requests) == 1
    assert not error.hdrs or "StringToSign" not in str(error.hdrs)
    rendered = "".join(traceback.format_exception(error))
    for text in (str(error), repr(error), rendered, repr(error.args), caplog.text, str(error.headers)):
        _assert_no_secret(text)
    _assert_no_secret(repr(pickle.loads(pickle.dumps(error))))


def test_an_unknown_access_key_is_a_clear_error(object_store: tuple[FakeObjectStore, str]) -> None:
    """InvalidAccessKeyId names the problem, not the key."""
    _, endpoint = object_store
    with pytest.raises(S3RequestError) as caught:
        _mirror(endpoint, S3Credentials("AKIAUNKNOWN000000000", SECRET)).list_objects(1980, "APCP_surface/0.")
    assert caught.value.code == 403 and "does not know the access key id" in str(caught.value)
    assert "AKIAUNKNOWN000000000" not in str(caught.value)


def test_a_redirect_is_refused_and_names_the_buckets_region(object_store: tuple[FakeObjectStore, str]) -> None:
    """A signed request never follows a redirect; the error suggests the region the endpoint names."""
    store, endpoint = object_store
    other = FakeObjectStore()
    server = _StoreServer(other)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        target = f"http://127.0.0.1:{server.server_address[1]}/{BUCKET}/{PREFIX}/1980.zarr/.zmetadata"
        store.fail_next[f"{PREFIX}/1980.zarr/.zmetadata"] = [
            (301, "PermanentRedirect", {"Location": target, "x-amz-bucket-region": "eu-west-1"})]
        with pytest.raises(S3RequestError) as caught:
            _mirror(endpoint).get(1980, ".zmetadata")
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=10)
    assert caught.value.code == 301 and "eu-west-1" in str(caught.value)
    assert other.requests == []


def test_reprs_hide_every_credential(object_store: tuple[FakeObjectStore, str]) -> None:
    """Credentials and sources show no key id, secret or token, and a source is never pickled."""
    _, endpoint = object_store
    credentials = S3Credentials(TEMPORARY_KEY, TEMPORARY_SECRET, TOKEN)
    source = _mirror(endpoint, credentials)
    for text in (repr(credentials), str(credentials), repr(source), str(source), source.base_url,
                 source.source_identity, repr(vars(source).get("_opener"))):
        _assert_no_secret(text)
    assert repr(S3Credentials(ACCESS_KEY, SECRET)) == "S3Credentials(<redacted>, session_token=none)"
    with pytest.raises(TypeError, match="not pickled"):
        pickle.dumps(source)


@pytest.mark.parametrize(("arguments", "message"), [
    (("", SECRET), "access_key_id must not be empty"),
    ((ACCESS_KEY, ""), "secret_access_key must not be empty"),
    ((ACCESS_KEY, "has space"), "secret_access_key must not hold whitespace"),
    ((ACCESS_KEY, SECRET, "line\nbreak"), "session_token must not hold whitespace"),
])
def test_credentials_are_checked_without_echoing_them(arguments: tuple[str, ...], message: str) -> None:
    """Malformed credentials name the field only."""
    with pytest.raises(ValueError, match=message) as caught:
        S3Credentials(*arguments)
    for value in arguments:
        if value:
            assert value not in str(caught.value)


# Addressing and settings


def test_addressing_styles_and_identity() -> None:
    """Virtual-hosted on Amazon by default; path-style with an endpoint or a dotted bucket name."""
    credentials = S3Credentials(ACCESS_KEY, SECRET)
    amazon = S3ObjectSource(BUCKET, credentials, prefix="/mirror/aorc/", region="us-west-2")
    assert amazon.base_url == "https://aorc-mirror.s3.us-west-2.amazonaws.com/mirror/aorc"
    assert amazon._object_location(1980, "APCP_surface/1.2.3") == (
        "https://aorc-mirror.s3.us-west-2.amazonaws.com/mirror/aorc/1980.zarr/APCP_surface/1.2.3")
    assert amazon._listing_location({"prefix": "a/b", "list-type": "2"}) == (
        "https://aorc-mirror.s3.us-west-2.amazonaws.com/?list-type=2&prefix=a%2Fb")
    assert (amazon.prefix, amazon.path_style, amazon.endpoint_url) == (
        "mirror/aorc", False, "https://s3.us-west-2.amazonaws.com")
    assert amazon.source_identity == "s3://aorc-mirror/mirror/aorc at https://s3.us-west-2.amazonaws.com (us-west-2)"
    dotted = S3ObjectSource("aorc.mirror", credentials)
    assert dotted.base_url == "https://s3.us-east-1.amazonaws.com/aorc.mirror"
    custom = S3ObjectSource(BUCKET, credentials, endpoint_url="https://Minio.Example.org:9000/")
    assert custom.base_url == "https://minio.example.org:9000/aorc-mirror"
    virtual = S3ObjectSource(BUCKET, credentials, endpoint_url="https://objects.example.org", path_style=False)
    assert virtual.base_url == "https://aorc-mirror.objects.example.org"


@pytest.mark.parametrize(("settings", "error", "message"), [
    ({"endpoint_url": "http://127.0.0.1:9000"}, InsecureRedirectError, "require https unless allow_http"),
    ({"endpoint_url": "https://user:pass@minio.example.org"}, ValueError, "user information"),
    ({"endpoint_url": "https://minio.example.org/bucket"}, ValueError, "path, query, or fragment"),
    ({"endpoint_url": "ftp://minio.example.org"}, ValueError, "https URL with a host"),
    ({"prefix": "a/../b"}, ValueError, "slash-separated key segments"),
    ({"prefix": "a//b"}, ValueError, "slash-separated key segments"),
    ({"region": "US East"}, ValueError, "region"),
    ({"retries": -1}, ValueError, "retry count"),
    ({"timeout": 0}, ValueError, "timeout"),
])
def test_settings_are_validated(settings: dict[str, Any], error: type[Exception], message: str) -> None:
    """Malformed settings, a plain-HTTP endpoint without consent, and user information are refused."""
    with pytest.raises(error, match=message) as caught:
        S3ObjectSource(BUCKET, S3Credentials(ACCESS_KEY, SECRET), **settings)
    assert "pass" not in str(caught.value).replace("pass credentials", "")


@pytest.mark.parametrize("bucket", ["", "ab", "Upper", "a" * 64, "has_underscore", "a..b", "-start"])
def test_bucket_names_are_validated(bucket: str) -> None:
    """Bucket names follow the naming rules."""
    with pytest.raises(ValueError, match="bucket name"):
        S3ObjectSource(bucket, S3Credentials(ACCESS_KEY, SECRET))


def test_credentials_must_be_credentials_or_a_provider() -> None:
    """A tuple is neither."""
    with pytest.raises(TypeError, match="credentials must be"):
        S3ObjectSource(BUCKET, (ACCESS_KEY, SECRET))  # type: ignore[arg-type]


def test_from_environment_reads_the_stormhub_names() -> None:
    """``AORC_S3_*`` names the credentials, the endpoint, the region, and the bucket with its prefix."""
    source = S3ObjectSource.from_environment({
        "AORC_S3_KEY": ACCESS_KEY, "AORC_S3_SECRET": SECRET, "AORC_S3_SESSION_TOKEN": TOKEN,
        "AORC_S3_ENDPOINT": "https://minio.example.org", "AORC_S3_REGION": "us-west-2",
        "AORC_S3_BASE_URL": "s3://aorc-mirror/mirror/aorc/", "AORC_S3_PATH_STYLE": "false"}, retries=1)
    assert (source.bucket, source.prefix, source.region, source.endpoint_url, source.path_style) == (
        BUCKET, PREFIX, "us-west-2", "https://minio.example.org", False)
    credentials = source._current_credentials()
    assert (credentials.access_key_id, credentials.secret_access_key, credentials.session_token) == (
        ACCESS_KEY, SECRET, TOKEN)


def test_from_environment_reads_a_cloud_compute_profile() -> None:
    """The ``AORC`` profile's ``AORC_AWS_*`` names fill in what ``AORC_S3_*`` leaves unset."""
    source = S3ObjectSource.from_environment({
        "AORC_AWS_ACCESS_KEY_ID": TEMPORARY_KEY, "AORC_AWS_SECRET_ACCESS_KEY": TEMPORARY_SECRET,
        "AORC_AWS_SESSION_TOKEN": TOKEN, "AORC_AWS_DEFAULT_REGION": "us-gov-west-1",
        "AORC_AWS_ENDPOINT": "http://host.docker.internal:9000", "AORC_AWS_S3_BUCKET": BUCKET,
        "AORC_S3_PREFIX": "/mirror/aorc", "AORC_S3_ALLOW_HTTP": "true"})
    assert source.base_url == "http://host.docker.internal:9000/aorc-mirror/mirror/aorc"
    assert source.region == "us-gov-west-1"
    assert source._current_credentials().session_token == TOKEN
    default = S3ObjectSource.from_environment({"AORC_S3_KEY": ACCESS_KEY, "AORC_S3_SECRET": SECRET,
                                               "AORC_AWS_S3_BUCKET": BUCKET})
    assert default.base_url == "https://aorc-mirror.s3.us-east-1.amazonaws.com"


@pytest.mark.parametrize(("environment", "message"), [
    ({"AORC_S3_SECRET": SECRET, "AORC_AWS_S3_BUCKET": BUCKET}, "AORC_S3_KEY or AORC_AWS_ACCESS_KEY_ID"),
    ({"AORC_S3_KEY": ACCESS_KEY, "AORC_AWS_S3_BUCKET": BUCKET}, "AORC_S3_SECRET or AORC_AWS_SECRET_ACCESS_KEY"),
    ({"AORC_S3_KEY": ACCESS_KEY, "AORC_S3_SECRET": SECRET}, "AORC_S3_BASE_URL or AORC_AWS_S3_BUCKET"),
    ({"AORC_S3_KEY": ACCESS_KEY, "AORC_S3_SECRET": SECRET, "AORC_S3_BASE_URL": "https://x/y"}, "s3://<bucket>"),
    ({"AORC_S3_KEY": ACCESS_KEY, "AORC_S3_SECRET": "bad secret", "AORC_AWS_S3_BUCKET": BUCKET}, "malformed"),
    ({"AORC_S3_KEY": ACCESS_KEY, "AORC_S3_SECRET": SECRET, "AORC_AWS_S3_BUCKET": BUCKET,
      "AORC_S3_PATH_STYLE": "maybe"}, "AORC_S3_PATH_STYLE must be true or false"),
    ({"AORC_S3_KEY": ACCESS_KEY, "AORC_S3_SECRET": SECRET, "AORC_AWS_S3_BUCKET": BUCKET,
      "AORC_S3_ENDPOINT": "http://minio:9000"}, "allow_http"),
])
def test_from_environment_names_the_missing_variable_never_a_value(environment: dict[str, str],
                                                                   message: str) -> None:
    """Configuration errors name variables, never credential values."""
    with pytest.raises(ValueError, match=re.escape(message)) as caught:
        S3ObjectSource.from_environment(environment)
    _assert_no_secret(str(caught.value))
    assert "bad secret" not in str(caught.value)


# Cache identity


def _store_objects(metadata: dict[str, bytes]) -> tuple[dict[str, bytes], list[str]]:
    """Return every object of the small synthetic store, two chunks left absent, and its chunk keys."""
    parsed = parse_consolidated_metadata(metadata[".zmetadata"])
    objects = dict(metadata)
    for name in ("time", "latitude", "longitude"):
        spec = parsed.array(name)
        for key in chunk_keys(spec, [(0, spec.shape[0])]):
            objects[key] = f"coordinate {key}".encode("ascii")
    spec = parsed.array("APCP_surface")
    keys = chunk_keys(spec, [(0, size) for size in spec.shape])
    for key in keys:
        if key not in ("APCP_surface/0.0.2", "APCP_surface/2.1.1"):
            indices = [int(part) for part in key.split("/")[1].split(".")]
            objects[key] = (key.encode("ascii") * 40)[: 100 + 7 * sum(indices)]
    return objects, keys


def _fill(cache_root: Path, source: HttpObjectSource, keys: list[str]) -> ChunkCache:
    """Probe, cache metadata, budget, and fetch one store through a source."""
    cache = ChunkCache(cache_root)
    fetcher = StoreFetcher(cache, source, max_workers=4, flush_every=5)
    fetcher.probe_stores([1980])
    fetcher.ensure_metadata(1980)
    report = fetcher.budget({1980: keys})
    assert report.objects_to_fetch == len(keys)
    result = fetcher.fetch({1980: keys})
    assert (result.fetched, result.absent) == (len(keys) - 2, 2)
    return ChunkCache(cache_root)


def _manifest(cache_root: Path) -> dict[str, Any]:
    """Return the 1980 manifest of a cache."""
    path = ChunkCache(cache_root).store_dir(1980) / ".stochastics-manifest.json"
    return json.loads(path.read_text(encoding="utf-8"))


def test_mirror_chunks_are_byte_identical_with_the_same_cache_identity(
        tmp_path: Path, object_store: tuple[FakeObjectStore, str], bucket_server: tuple[Any, str],
        small_store_metadata: dict[str, bytes]) -> None:
    """A store read through the mirror caches the same bytes, digests, source, and inputs fingerprint."""
    store, endpoint = object_store
    bucket, base_url = bucket_server
    objects, keys = _store_objects(small_store_metadata)
    store.put_store(1980, objects)
    bucket.put_store(1980, objects)
    anonymous = _fill(tmp_path / "anonymous", HttpObjectSource(base_url, backoff_seconds=0.0), keys)
    mirrored = _fill(tmp_path / "mirrored", _mirror(endpoint, S3Credentials(TEMPORARY_KEY, TEMPORARY_SECRET, TOKEN)),
                     keys)
    for key in sorted(objects):
        assert mirrored.read_object(1980, key, verify=True) == anonymous.read_object(1980, key, verify=True)
        assert mirrored.object_record(1980, key).sha256 == anonymous.object_record(1980, key).sha256
        assert mirrored.object_record(1980, key).etag == _md5_etag(objects[key])
    entries = {name: [(1980, key, cache.object_record(1980, key).sha256) if cache.is_cached(1980, key)
                      else (1980, key, "absent") for key in keys]
               for name, cache in (("anonymous", anonymous), ("mirrored", mirrored))}
    assert inputs_fingerprint(entries["mirrored"]) == inputs_fingerprint(entries["anonymous"])
    first, second = _manifest(tmp_path / "anonymous"), _manifest(tmp_path / "mirrored")
    assert first["source"] == second["source"] == "https://noaa-nws-aorc-v1-1-1km.s3.amazonaws.com/1980.zarr"
    assert first["absent"] == second["absent"] == ["APCP_surface/0.0.2", "APCP_surface/2.1.1"]
    strip = {key: {name: value for name, value in record.items() if name != "etag"}
             for key, record in first["objects"].items()}
    assert strip == {key: {name: value for name, value in record.items() if name != "etag"}
                     for key, record in second["objects"].items()}
    assert anonymous.read_snapshot()[1980]["zmetadata_sha256"] == mirrored.read_snapshot()[1980]["zmetadata_sha256"]
    for path in (tmp_path / "mirrored").rglob("*"):
        if path.is_file():
            _assert_no_secret(path.read_bytes().decode("utf-8", "replace"))


# Command line


def test_the_fetch_command_reads_a_credentialed_mirror(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                       object_store: tuple[FakeObjectStore, str],
                                                       bucket_server: tuple[Any, str], synthetic_store: Any,
                                                       capsys: pytest.CaptureFixture[str]) -> None:
    """``fetch --source s3`` reads the mirror the environment names into a cache identical to the anonymous one."""
    pytest.importorskip("zstandard")
    pytest.importorskip("pyarrow")
    pytest.importorskip("psutil")
    import test_gridded_cli as cases

    from stochastics.cli import gridded as gridded_cli

    store, endpoint = object_store
    bucket, base_url = bucket_server
    objects = synthetic_store(1980, "1980-01-01T00", cases._counts(), cases.LATITUDES, cases.LONGITUDES)
    store.put_store(1980, objects)
    bucket.put_store(1980, objects)
    for name, value in {"AORC_S3_KEY": ACCESS_KEY, "AORC_S3_SECRET": SECRET, "AORC_S3_ENDPOINT": endpoint,
                        "AORC_S3_BASE_URL": f"s3://{BUCKET}/{PREFIX}", "AORC_S3_ALLOW_HTTP": "true"}.items():
        monkeypatch.setenv(name, value)
    for name in ("anonymous", "mirrored", "again"):
        tmp_path.joinpath(name).mkdir()
    anonymous = cases._fetch_arguments(tmp_path / "anonymous", base_url, "--yes")
    mirrored = cases._fetch_arguments(tmp_path / "mirrored", base_url, "--yes")
    mirrored = [*mirrored[:mirrored.index("--base-url")], "--source", "s3", "--yes"]
    assert gridded_cli.main(anonymous) == 0
    assert gridded_cli.main(mirrored) == 0
    assert "Fetch complete: 8 objects fetched" in capsys.readouterr().out
    first = _manifest(tmp_path / "anonymous" / "cache")
    second = _manifest(tmp_path / "mirrored" / "cache")
    assert first["source"] == second["source"]
    assert {key: record["sha256"] for key, record in first["objects"].items()} == {
        key: record["sha256"] for key, record in second["objects"].items()}
    assert all(path.startswith(f"/{BUCKET}/{PREFIX}/") or path.startswith(f"/{BUCKET}?")
               for path, _ in store.requests)
    assert gridded_cli.main([*mirrored, "--base-url", base_url]) == 1
    error = capsys.readouterr().err
    assert "--base-url names an anonymous root" in error
    monkeypatch.setenv("AORC_S3_SECRET", "wrong-secret")
    again = [*cases._fetch_arguments(tmp_path / "again", base_url)[:-2], "--source", "s3", "--budget-only"]
    assert gridded_cli.main(again) == 1
    error = capsys.readouterr().err
    assert "SignatureDoesNotMatch" in error and "check the secret access key" in error
    _assert_no_secret(error)


def test_basin_scan_reads_the_credentialed_mirror(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                  object_store: tuple[FakeObjectStore, str],
                                                  capsys: pytest.CaptureFixture[str]) -> None:
    """``basin-scan --source s3`` probes the mirror with signed requests; a wrong secret is one clear line."""
    pytest.importorskip("zstandard")
    from stochastics.cli import _common
    from stochastics.cli.gridded import build_parser, main

    store, endpoint = object_store
    for name, value in {"AORC_S3_KEY": ACCESS_KEY, "AORC_S3_SECRET": SECRET, "AORC_S3_ENDPOINT": endpoint,
                        "AORC_S3_BASE_URL": f"s3://{BUCKET}/{PREFIX}", "AORC_S3_ALLOW_HTTP": "true"}.items():
        monkeypatch.setenv(name, value)
    arguments = ["basin-scan", "--watershed", str(tmp_path / "watershed.geojson"), "--first-start", "1980-01-01T00",
                 "--last-start", "1980-01-01T10", "--durations", "6", "--cache-dir", str(tmp_path / "cache"),
                 "--source", "s3", "--budget-only"]
    _, fetcher = _common.fetcher_for(build_parser().parse_args(arguments))
    assert isinstance(fetcher._source, S3ObjectSource)
    assert fetcher._source.base_url == f"{endpoint}/{BUCKET}/{PREFIX}"
    with pytest.raises(ValueError, match="--base-url names an anonymous root"):
        _common.fetcher_for(build_parser().parse_args([*arguments, "--base-url", "https://example.org"]))
    monkeypatch.setenv("AORC_S3_SECRET", "wrong-secret")
    assert main(arguments) == 1
    error = capsys.readouterr().err
    assert error.startswith("stochastics gridded basin-scan:")
    assert "SignatureDoesNotMatch" in error and "check the secret access key" in error
    _assert_no_secret(error)
    assert [path for path, _ in store.requests] == [f"/{BUCKET}/{PREFIX}/1980.zarr/.zmetadata"]
