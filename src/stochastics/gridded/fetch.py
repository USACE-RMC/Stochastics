"""Acquire AORC store objects over HTTPS into the chunk cache.

``HttpObjectSource`` reads single objects and bucket listings from the public AORC
bucket with the Python standard library, retrying transient failures and reporting HTTP
404 with the error code ``NoSuchKey`` as an absent object; any other 404, such as a missing
bucket, raises. ``StoreFetcher`` records which yearly stores exist in the
cache's store availability snapshot, completes store metadata and coordinates, reports
the download budget of a set of chunks before anything is fetched, and fetches chunks
with bounded concurrency while flushing manifests regularly, so an interrupted fetch
resumes where it stopped. Fetch large chunk sets only after reviewing the budget report.

The module implements the acquisition side of Section 3, "Chunk cache", of the forcing
contracts: verbatim objects and their manifest (3.2, 3.3), the store availability
snapshot (3.4), and the budget report (3.6).
"""

from __future__ import annotations

import email.utils
import hashlib
import functools
import http.client
import io
import json
import math
import operator
import random
import re
import shutil
import ssl
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ElementTree
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any

from stochastics import _https
from stochastics._version import __version__
from stochastics.gridded._files import existing_ancestor
from stochastics.gridded.aorc import (
    AORC_BUCKET_URL,
    COORDINATE_VARIABLES,
    StoreMetadata,
    chunk_keys,
    object_url,
    parse_consolidated_metadata,
)
from stochastics.gridded.cache import ChunkCache, _year

__all__ = ["BudgetReport", "FetchResult", "HttpObjectSource", "KeptAliveObjectSource", "SourceObject", "StoreFetcher"]

_S3 = "{http://s3.amazonaws.com/doc/2006-03-01/}"
_THROTTLE_STATUSES = frozenset({429, 503})
_JITTER_SHARE = 0.5
_MAX_DELAY_DIGITS = 300
_ERROR_BODY_LIMIT = 65536
"""Most significant digits of a ``Retry-After`` delay read as a number; a longer delay is infinite, so the limit applies."""


def _retry_after_seconds(value: str | None, now: datetime) -> float | None:
    """Return the wait a ``Retry-After`` value requests, in seconds, or None when absent or malformed.

    The value is delay seconds (ASCII digits) or an HTTP date; a date before ``now``
    requests no wait. Delay seconds with more than 300 significant digits, beyond the
    binary64 range or Python's limit on converting digits to an integer, request an infinite
    wait, which the caller's limit then bounds.
    """
    if value is None:
        return None
    text = value.strip()
    if text.isascii() and text.isdigit():
        digits = text.lstrip("0") or "0"
        return float(int(digits)) if len(digits) <= _MAX_DELAY_DIGITS else math.inf
    try:
        parsed = email.utils.parsedate_to_datetime(text)
    except (TypeError, ValueError, IndexError, OverflowError):
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return max(0.0, (parsed - now).total_seconds())


def _http_date(value: str | None) -> str:
    """Return an RFC 1123 HTTP date as ``YYYY-MM-DDTHH:MM:SSZ``, or an empty string."""
    if not value:
        return ""
    parsed = email.utils.parsedate_to_datetime(value)
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _listing_date(value: str | None) -> str:
    """Return a listing time such as ``2026-03-12T06:51:49.000Z`` as ``YYYY-MM-DDTHH:MM:SSZ``."""
    if not value:
        return ""
    parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    return parsed.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _error_body(error: urllib.error.HTTPError) -> bytes:
    """Return up to the first 64 KiB of an error response's body, or no bytes when it cannot be read."""
    try:
        return error.read(_ERROR_BODY_LIMIT) or b""
    except (OSError, ValueError, http.client.HTTPException):
        return b""


def _error_code(body: bytes) -> str:
    """Return the ``Code`` element of an object-storage error document, or an empty string."""
    try:
        root = ElementTree.fromstring(body)
    except ElementTree.ParseError:
        return ""
    code = root.findtext("Code")
    if code is None:
        code = next((element.text for element in root.iter() if element.tag.endswith("}Code")), None)
    code = (code or "").strip()
    return code if re.fullmatch(r"[A-Za-z][A-Za-z0-9.]{0,63}", code) else ""


def _listing_prefix(key: str) -> str:
    """Return the listing prefix a chunk key shares with the other chunks of its time chunk."""
    slash = key.rfind("/")
    dot = key.find(".", slash + 1)
    return key if dot < 0 else key[: dot + 1]


def _spread(items: Sequence[str], count: int) -> list[str]:
    """Return ``count`` items spread evenly over a sorted sequence, including both ends."""
    if len(items) <= count:
        return list(items)
    if count == 1:
        return [items[len(items) // 2]]
    return [items[index * (len(items) - 1) // (count - 1)] for index in range(count)]


@dataclass(frozen=True)
class SourceObject:
    """One object as the source served it.

    Parameters
    ----------
    key : str
        Store-relative object key.
    data : bytes or None
        The object bytes, or None when the source answered HTTP 404 with the error code
        ``NoSuchKey``.
    etag : str
        Entity tag, verbatim, or an empty string.
    last_modified : str
        Modification time as ``YYYY-MM-DDTHH:MM:SSZ``, or an empty string.
    """

    key: str
    data: bytes | None
    etag: str
    last_modified: str


class HttpObjectSource:
    """Read objects and bucket listings from the AORC bucket over HTTPS.

    Requests use only the Python standard library, so proxy settings follow its rules. A
    request is retried after a connection error, a timeout, a transport error raised while
    reading a response (such as ``ssl.SSLError``), an HTTP 429 or 5xx response, or a body
    shorter than its ``Content-Length`` (a ``Content-Length`` that is not a byte count is ignored); retry ``n``, counting from 0, first waits
    ``backoff_seconds * 2**n`` seconds. After an HTTP 429 or 503 response that wait is
    raised to the delay the response's ``Retry-After`` header requests (delay seconds or
    an HTTP date), with the requested delay limited to ``max_retry_after_seconds``, and is
    then lengthened by a random fraction of up to one half, so workers throttled together
    do not retry in lockstep. A throttled wait therefore never exceeds
    ``1.5 * max(backoff_seconds * 2**n, max_retry_after_seconds)`` seconds. HTTP 404 whose
    error document carries the code ``NoSuchKey`` means the object does not exist; any other
    404 (``NoSuchBucket``, a 404 without an error document, a wrong root URL) raises at once,
    so a misconfigured source never records chunks as absent. An HTTPS source follows a redirect
    only when its target stays on HTTPS (``stochastics._https``); a redirect to HTTP raises
    ``stochastics._https.InsecureRedirectError`` at once, without a retry. A plain ``http`` source (a
    local mirror or test server, which promises no transport security) opens through the standard
    library opener and follows its redirects as that opener does. Instances hold no mutable state of their own
    and may be shared between threads when ``sleep`` and ``random_fraction`` are
    thread-safe, as the defaults are.

    Parameters
    ----------
    base_url : str, default AORC_BUCKET_URL
        Root URL holding the ``<year>.zarr`` stores and answering ListObjectsV2 requests: an ``https`` or
        ``http`` URL with a host. Any other URL (``file``, ``ftp``, ``data``, a bare path) raises ``ValueError``.
    timeout : float, default 60.0
        Socket timeout per request, in seconds; positive.
    retries : int, default 5
        Retries after the first attempt; not negative.
    backoff_seconds : float, default 1.0
        Delay before the first retry, in seconds; not negative.
    user_agent : str, optional
        ``User-Agent`` request header. The default names this package and its version.
    max_retry_after_seconds : float, default 60.0
        Longest ``Retry-After`` delay honored, in seconds; not negative. A longer request
        waits this long before the jitter is added.
    sleep : callable or None, optional
        Called as ``sleep(seconds)`` before each retry. None, the default, uses
        ``time.sleep``.
    random_fraction : callable or None, optional
        Called with no arguments before each retry after HTTP 429 or 503; returns the
        jitter fraction in [0, 1). Finite values outside [0, 1] are clamped, and a value
        that is not finite counts as 0. None, the default, uses ``random.random``.

    Raises
    ------
    ValueError
        If ``base_url`` is not an ``https`` or ``http`` URL with a host, the timeout is not positive, or the retry
        count, the backoff or the Retry-After limit is negative.
    """

    def __init__(self, base_url: str = AORC_BUCKET_URL, timeout: float = 60.0, retries: int = 5,
                 backoff_seconds: float = 1.0, user_agent: str = f"stochastics/{__version__}",
                 max_retry_after_seconds: float = 60.0, sleep: Callable[[float], None] | None = None,
                 random_fraction: Callable[[], float] | None = None) -> None:
        if not timeout > 0:
            raise ValueError(f"The timeout must be positive; got {timeout!r}.")
        if isinstance(retries, bool) or operator.index(retries) < 0:
            raise ValueError(f"The retry count must not be negative; got {retries!r}.")
        if not backoff_seconds >= 0:
            raise ValueError(f"The backoff must not be negative; got {backoff_seconds!r}.")
        if not max_retry_after_seconds >= 0:
            raise ValueError(f"The Retry-After limit must not be negative; got {max_retry_after_seconds!r}.")
        parts = urllib.parse.urlsplit(base_url)
        if parts.scheme.lower() not in ("https", "http") or not parts.hostname:
            # The standard opener would also read file, ftp and data URLs.
            raise ValueError(f"A source needs an https or http base URL with a host; got {base_url!r}.")
        self._base_url = base_url.rstrip("/")
        self._timeout = float(timeout)
        self._retries = operator.index(retries)
        self._backoff_seconds = float(backoff_seconds)
        self._user_agent = user_agent
        self._max_retry_after_seconds = float(max_retry_after_seconds)
        self._sleep = sleep
        self._random_fraction = random_fraction

    @property
    def base_url(self) -> str:
        """Root URL of the bucket, without a trailing slash."""
        return self._base_url

    def _retry_delay(self, attempt: int, throttled: bool, retry_after: str | None) -> float:
        """Return the wait before retry ``attempt`` as the class docstring defines it."""
        delay = self._backoff_seconds * 2**attempt
        if not throttled:
            return delay
        requested = _retry_after_seconds(retry_after, datetime.now(timezone.utc))
        if requested is not None:
            delay = max(delay, min(requested, self._max_retry_after_seconds))
        draw = float((self._random_fraction if self._random_fraction is not None else random.random)())
        fraction = min(max(draw, 0.0), 1.0) if math.isfinite(draw) else 0.0
        return delay * (1.0 + _JITTER_SHARE * fraction)

    def _object_location(self, year: int, key: str) -> str:
        """Return the URL of one store object; a subclass that addresses objects differently overrides it."""
        return object_url(year, key, self._base_url)

    def _listing_location(self, query: Mapping[str, str]) -> str:
        """Return the URL of one ListObjectsV2 page; a subclass that lists differently overrides it."""
        return f"{self._base_url}/?{urllib.parse.urlencode(query)}"

    def _store_prefix(self, year: int) -> str:
        """Return the bucket key prefix of one yearly store, as the listing reports keys."""
        return f"{_year(year):04d}.zarr/"

    def _open(self, url: str) -> Any:
        """Open one GET request attempt; a subclass that signs requests overrides it.

        It is called once per attempt, so a request signed here is signed afresh on every retry.
        """
        request = urllib.request.Request(url, headers={"User-Agent": self._user_agent})
        if urllib.parse.urlsplit(url).scheme.lower() == "https":
            # The standard opener follows a redirect from HTTPS to HTTP; this one refuses it.
            return _https.open_https(request, timeout=self._timeout)
        return urllib.request.urlopen(request, timeout=self._timeout)

    def _http_error(self, error: urllib.error.HTTPError) -> urllib.error.HTTPError:
        """Return the error to handle in place of an HTTP error response, or raise to stop at once.

        The default keeps every error except a 404 whose error document lacks the code
        ``NoSuchKey``, which raises an ``urllib.error.HTTPError`` naming the code and the root
        URL. A subclass may read the error body here and return another
        ``urllib.error.HTTPError``, or raise to stop at once without a retry.
        """
        if error.code != 404:
            return error
        code = _error_code(_error_body(error))
        if code == "NoSuchKey":
            return error
        label = code or "Not Found"
        raise urllib.error.HTTPError(
            error.filename or "", 404, f"{label}: the source answered 404 without NoSuchKey, so the bucket or root "
            f"URL {self._base_url} is wrong or unavailable; nothing was recorded absent", error.headers, None) from None

    def _request(self, url: str) -> tuple[int, bytes, Any]:
        """Send a GET request with retries; return the status, body, and headers (404: empty body)."""
        attempt = 0
        while True:
            throttled = False
            retry_after: str | None = None
            try:
                with self._open(url) as response:
                    body = response.read()
                    declared = response.headers.get("Content-Length")
                    # http.client raises IncompleteRead (retried below) for a short Content-Length
                    # body; this check covers a response reader that returns short data silently.
                    # A value that is not a byte count checks nothing and is ignored, as the Atlas 14
                    # fetch does, rather than raised as a bare ValueError.
                    length = declared.strip() if declared is not None else ""
                    if length.isascii() and length.isdigit() and len(body) < int(length):
                        raise ConnectionError(f"{url}: received {len(body)} of {length} bytes.")
                    return response.status, body, response.headers
            except urllib.error.HTTPError as received:
                try:
                    error = self._http_error(received)
                finally:
                    received.close()
                if error.headers is not None:
                    retry_after = error.headers.get("Retry-After")
                error.close()
                if error.code == 404:
                    return 404, b"", {}
                if error.code != 429 and not 500 <= error.code <= 599:
                    if error is received:
                        raise
                    raise error from None
                failure: Exception = error
                throttled = error.code in _THROTTLE_STATUSES
            except (urllib.error.URLError, http.client.HTTPException, OSError) as error:
                failure = error
            if attempt >= self._retries:
                raise failure
            delay = self._retry_delay(attempt, throttled, retry_after)
            (self._sleep if self._sleep is not None else time.sleep)(delay)
            attempt += 1

    def get(self, year: int, key: str) -> SourceObject:
        """Fetch one store object.

        Parameters
        ----------
        year : int
            Store year.
        key : str
            Store-relative object key, for example ``"APCP_surface/28.0.0"``.

        Returns
        -------
        SourceObject
            The bytes with the response's entity tag and ``Last-Modified`` time, or
            ``data=None`` when the source answered HTTP 404 with the error code ``NoSuchKey``.

        Raises
        ------
        ValueError
            If ``year`` or ``key`` is invalid.
        stochastics._https.InsecureRedirectError
            If an HTTPS source redirects to a URL that is not HTTPS.
        urllib.error.HTTPError
            For a 404 without the error code ``NoSuchKey`` (a missing bucket or a wrong root
            URL), for an HTTP error other than 404, 429, or 5xx, or for 429 or 5xx after
            every retry.
        OSError
            If a connection failure, timeout, short body, or transport error raised while
            reading a response (such as ``ssl.SSLError``) persists after every retry.
        http.client.HTTPException
            If an incomplete read persists after every retry.
        """
        status, body, headers = self._request(self._object_location(year, key))
        if status == 404:
            return SourceObject(key=key, data=None, etag="", last_modified="")
        return SourceObject(key=key, data=body, etag=headers.get("ETag") or "",
                            last_modified=_http_date(headers.get("Last-Modified")))

    def list_objects(self, year: int, prefix: str) -> dict[str, tuple[int, str, str]]:
        """List the objects of one store whose keys start with a prefix.

        Every page of the ListObjectsV2 response is read by following continuation
        tokens.

        Parameters
        ----------
        year : int
            Store year.
        prefix : str
            Store-relative key prefix, for example ``"APCP_surface/12."``.

        Returns
        -------
        dict
            Store-relative key to ``(size, etag, last_modified)``: the size in bytes, the
            entity tag verbatim, and the modification time as ``YYYY-MM-DDTHH:MM:SSZ``.

        Raises
        ------
        ValueError
            If ``year`` does not have four digits, or a page is not a well-formed listing.
        stochastics._https.InsecureRedirectError
            If an HTTPS source redirects to a URL that is not HTTPS.
        urllib.error.HTTPError
            For an HTTP error that is not retried, including a 404 without the error code
            ``NoSuchKey`` (a root that does not answer listings or a missing bucket), or that
            persists after every retry.
        OSError
            If a connection failure, timeout, short body, or transport error raised while
            reading a response (such as ``ssl.SSLError``) persists after every retry.
        """
        store_prefix = self._store_prefix(year)
        listing: dict[str, tuple[int, str, str]] = {}
        token: str | None = None
        while True:
            query = {"list-type": "2", "prefix": store_prefix + prefix}
            if token is not None:
                query["continuation-token"] = token
            status, body, _ = self._request(self._listing_location(query))
            if status == 404:
                raise ValueError(f"{self._base_url} does not answer bucket listings.")
            try:
                root = ElementTree.fromstring(body)
            except ElementTree.ParseError as error:
                raise ValueError(f"A listing page from {self._base_url} is not XML: {error}") from error
            for contents in root.iter(f"{_S3}Contents"):
                full_key = contents.findtext(f"{_S3}Key") or ""
                if full_key.startswith(store_prefix):
                    listing[full_key[len(store_prefix):]] = (
                        int(contents.findtext(f"{_S3}Size") or "0"),
                        contents.findtext(f"{_S3}ETag") or "",
                        _listing_date(contents.findtext(f"{_S3}LastModified")),
                    )
            if (root.findtext(f"{_S3}IsTruncated") or "false") != "true":
                return listing
            token = root.findtext(f"{_S3}NextContinuationToken")
            if not token:
                raise ValueError("A truncated listing page carries no continuation token.")


class _KeptResponse:
    """A response read whole from a kept-alive connection, in the shape ``HttpObjectSource._request`` reads."""

    def __init__(self, status: int, body: bytes, headers: Any) -> None:
        self.status, self._body, self.headers = status, body, headers

    def read(self) -> bytes:
        return self._body

    def __enter__(self) -> _KeptResponse:
        return self

    def __exit__(self, *exception: object) -> None:
        return None


_STALE_CONNECTION = (http.client.RemoteDisconnected, ConnectionResetError, ConnectionAbortedError, BrokenPipeError)
"""What a request sent on a connection the server closed while it sat idle raises before any response."""


class KeptAliveObjectSource(HttpObjectSource):
    """``HttpObjectSource`` that keeps one connection open per thread, so a run of requests pays one TLS handshake a thread.

    A new connection per request costs a handshake each time: on the public AORC bucket a median GET of a 76 kB chunk
    takes 382 ms that way and 115 ms on a kept connection, and 32 threads move 13 MB/s against 37 MB/s. Every rule of
    ``HttpObjectSource`` holds: the retries and their waits, ``NoSuchKey`` as an absent object, any other 404 raised at
    once, and a body shorter than its ``Content-Length`` retried. A thread's first request opens its connection, later
    requests reuse it while the server keeps it open, and a request that fails closes it, so the next attempt opens a new
    one. A request that fails on a reused connection before any response arrives (the server closed it while it sat
    idle) is sent once more at once on a new connection; that is not counted as a retry. Redirects are not followed: a
    3xx answer raises as an HTTP error other than 404, 429 or 5xx. A URL on another scheme or host than ``base_url``, and
    every URL when the standard library's proxy settings name a proxy for the base URL's host (``HTTPS_PROXY`` and the
    like, ``NO_PROXY`` respected), opens as ``HttpObjectSource`` opens it. Instances may be shared between threads; each
    thread holds its own connection. ``close`` closes every thread's connection (a later request opens a new one), and
    the source is a context manager that closes them on leaving, so no socket waits for its thread to end or for the
    garbage collector (which would warn with ``ResourceWarning``).

    Parameters
    ----------
    base_url : str, default AORC_BUCKET_URL
        Root URL holding the ``<year>.zarr`` stores, ``https`` or ``http``.
    **settings
        The other parameters of ``HttpObjectSource``.

    Raises
    ------
    ValueError
        If ``base_url`` is not an ``https`` or ``http`` URL with a host, or a setting is invalid.
    """

    def __init__(self, base_url: str = AORC_BUCKET_URL, **settings: Any) -> None:
        super().__init__(base_url, **settings)
        parts = urllib.parse.urlsplit(self.base_url)
        scheme = parts.scheme.lower()
        if scheme not in ("https", "http") or not parts.hostname:
            raise ValueError(f"A kept-alive source needs an https or http base URL with a host; got {base_url!r}.")
        self._origin = (scheme, parts.netloc)
        self._host, self._port = parts.hostname, parts.port
        self._context = ssl.create_default_context() if scheme == "https" else None
        self._local = threading.local()
        self._opened: list[http.client.HTTPConnection] = []
        self._opened_lock = threading.Lock()
        self._proxied = bool(urllib.request.getproxies().get(scheme)) and not urllib.request.proxy_bypass(parts.netloc)

    def _connection(self) -> tuple[http.client.HTTPConnection, bool]:
        """Return the calling thread's connection, opening one when it has none, and whether it served a request before."""
        held = getattr(self._local, "connection", None)
        if held is not None:
            return held, True
        if self._context is not None:
            connection = http.client.HTTPSConnection(self._host, self._port, timeout=self._timeout, context=self._context)
        else:
            connection = http.client.HTTPConnection(self._host, self._port, timeout=self._timeout)
        self._local.connection = connection
        with self._opened_lock:
            self._opened.append(connection)
        return connection, False

    def _close(self) -> None:
        """Close the calling thread's connection, so the next request opens a new one."""
        connection = getattr(self._local, "connection", None)
        self._local.connection = None
        if connection is not None:
            connection.close()
            with self._opened_lock:
                if connection in self._opened:
                    self._opened.remove(connection)

    def close(self) -> None:
        """Close every thread's connection; a thread's next request opens a new one.

        Call it once no request is in flight (``with`` does, on leaving): a connection closed under a running request
        fails that request, which then retries on a new connection.
        """
        with self._opened_lock:
            opened, self._opened = self._opened, []
        for connection in opened:
            connection.close()
        # A fresh slot per thread, so each thread's next request opens, and registers, a new connection.
        self._local = threading.local()

    def __enter__(self) -> KeptAliveObjectSource:
        """Return the source itself."""
        return self

    def __exit__(self, *exception: object) -> None:
        """Close every thread's connection."""
        self.close()

    def _open(self, url: str) -> Any:
        """Send one GET attempt on the thread's connection and read the whole answer; raise ``HTTPError`` unless it is 2xx."""
        parts = urllib.parse.urlsplit(url)
        if self._proxied or (parts.scheme.lower(), parts.netloc) != self._origin:
            return super()._open(url)
        target = (parts.path or "/") + (f"?{parts.query}" if parts.query else "")
        while True:
            connection, reused = self._connection()
            try:
                connection.request("GET", target, headers={"User-Agent": self._user_agent})
                response = connection.getresponse()
            except _STALE_CONNECTION:
                self._close()
                if reused:
                    continue
                raise
            except BaseException:
                self._close()
                raise
            try:
                body = response.read()
            except BaseException:
                self._close()
                raise
            if response.will_close:
                self._close()
            break
        if 200 <= response.status < 300:
            return _KeptResponse(response.status, body, response.headers)
        raise urllib.error.HTTPError(url, response.status, response.reason, response.headers, io.BytesIO(body))


@dataclass(frozen=True)
class BudgetReport:
    """Download budget of a planned fetch, reported before any chunk is fetched.

    Parameters
    ----------
    stores : tuple of int
        Store years involved, ascending.
    objects_cached : int
        Requested objects already cached or recorded absent.
    objects_to_fetch : int
        Requested objects still to fetch.
    bytes_known : int
        Total size of the objects to fetch that the sampled listings cover; a covered
        object missing from its listing counts as zero bytes.
    bytes_estimated : int
        Estimated total size of every object to fetch: ``bytes_known`` scaled by the
        ratio of objects to fetch to covered objects, rounded down.
    bytes_on_disk : int
        Size of every file under the cache root.
    free_disk_bytes : int
        Free space on the volume holding the cache root.
    """

    stores: tuple[int, ...]
    objects_cached: int
    objects_to_fetch: int
    bytes_known: int
    bytes_estimated: int
    bytes_on_disk: int
    free_disk_bytes: int

    def format(self) -> str:
        """Return a human-readable summary of the report.

        Returns
        -------
        str
            One line per quantity, with byte counts in gigabytes (10**9 bytes) to two
            decimals.
        """
        def gigabytes(value: int) -> str:
            return f"{value / 1e9:.2f} GB"

        stores = ", ".join(str(year) for year in self.stores) if self.stores else "none"
        return "\n".join([
            f"Stores: {stores}",
            f"Objects already cached or recorded absent: {self.objects_cached:,}",
            f"Objects to fetch: {self.objects_to_fetch:,}",
            f"Bytes known from listings: {gigabytes(self.bytes_known)}",
            f"Bytes estimated to fetch: {gigabytes(self.bytes_estimated)}",
            f"Bytes on disk under the cache root: {gigabytes(self.bytes_on_disk)}",
            f"Free disk space: {gigabytes(self.free_disk_bytes)}",
        ])


@dataclass(frozen=True)
class FetchResult:
    """Outcome of one fetch.

    Parameters
    ----------
    fetched : int
        Objects downloaded and cached.
    absent : int
        Chunks the source answered with HTTP 404, now recorded absent.
    skipped : int
        Requested objects already cached or recorded absent.
    bytes_fetched : int
        Bytes downloaded.
    elapsed_seconds : float
        Wall-clock duration of the fetch.
    """

    fetched: int
    absent: int
    skipped: int
    bytes_fetched: int
    elapsed_seconds: float


def _closing_own_source(method):
    """Close the fetcher's own source when ``method`` returns or raises; a source the caller gave stays open."""

    @functools.wraps(method)
    def call(self, *args, **kwargs):
        try:
            return method(self, *args, **kwargs)
        finally:
            if self._owns_source:
                self._source.close()

    return call


class StoreFetcher:
    """Fill a chunk cache from the AORC archive.

    A session probes store availability once with ``probe_stores``, caches the metadata
    and coordinates of each store a scan needs with ``ensure_metadata``, reports what the
    scan's chunks would cost with ``budget``, and, once that report has been reviewed,
    downloads them with ``fetch``. Downloads run on a thread pool while the calling thread
    writes every object to the cache, so at most ``2 * max_workers`` downloaded objects
    wait in memory at once.

    Parameters
    ----------
    cache : ChunkCache
        Destination cache.
    source : HttpObjectSource or None, optional
        Object source. None, the default, reads the public AORC bucket through a ``KeptAliveObjectSource``, one
        connection per download thread, which the fetcher closes when each call of ``probe_stores``,
        ``ensure_metadata``, ``budget`` or ``fetch`` ends, however it ends; a source given here is the caller's to close.
        A kept-alive source follows no redirect (a 3xx answer raises), where ``HttpObjectSource`` follows them; the
        public bucket does not redirect.
    max_workers : int, default 16
        Concurrent downloads; positive.
    flush_every : int, default 200
        Objects recorded for one store between manifest flushes; positive.

    Notes
    -----
    A fetcher that owns its source runs one call at a time: a call that ends closes the connections of another still
    running on it.
    """

    def __init__(self, cache: ChunkCache, source: HttpObjectSource | None = None, max_workers: int = 16,
                 flush_every: int = 200) -> None:
        if isinstance(max_workers, bool) or operator.index(max_workers) < 1:
            raise ValueError(f"max_workers must be positive; got {max_workers!r}.")
        if isinstance(flush_every, bool) or operator.index(flush_every) < 1:
            raise ValueError(f"flush_every must be positive; got {flush_every!r}.")
        self._cache = cache
        self._owns_source = source is None
        self._source = source if source is not None else KeptAliveObjectSource()
        self._max_workers = operator.index(max_workers)
        self._flush_every = operator.index(flush_every)

    @_closing_own_source
    def probe_stores(self, years: Sequence[int], refresh: bool = False) -> dict[int, dict[str, str] | None]:
        """Record which yearly stores exist in the cache's availability snapshot.

        Each requested year missing from the snapshot, or every requested year when
        ``refresh`` is True, is probed by fetching its ``.zmetadata`` object. A present
        store's document is cached verbatim and recorded with its SHA-256, entity tag,
        and modification time; a store that answers HTTP 404 is recorded as None. Other
        entries never change, so a store published after the first probe stays absent
        until a refresh. The snapshot is written after the probes; if a probe fails
        partway through the requested years, the entries of years already probed in
        this call are still written.

        Parameters
        ----------
        years : sequence of int
            Store years to probe.
        refresh : bool, default False
            If True, probe every requested year again and replace its entry.

        Returns
        -------
        dict
            Snapshot entries of the requested years, in ascending year order.

        Raises
        ------
        RuntimeError
            If a refresh finds that a store's ``.zmetadata`` changed while objects of the
            earlier version are cached; evict that store first.
        ValueError
            If a year does not have four digits.
        urllib.error.HTTPError
            For an HTTP error that is not retried, or that persists after every retry.
        OSError
            If a request or a cache write fails.
        """
        snapshot = self._cache.read_snapshot()
        requested = sorted({_year(year) for year in years})
        changed = False
        try:
            for year in requested:
                if year in snapshot and not refresh:
                    continue
                answer = self._source.get(year, ".zmetadata")
                previous = snapshot.get(year)
                digest = None if answer.data is None else hashlib.sha256(answer.data).hexdigest()
                if previous is not None and digest != previous["zmetadata_sha256"] and self._cache.cached_keys(year):
                    raise RuntimeError(f"The {year} store changed at the source after objects of it were cached; "
                                       f"evict it with ChunkCache.evict({year}) and probe it again.")
                if answer.data is None:
                    snapshot[year] = None
                else:
                    record = self._cache.put_object(year, ".zmetadata", answer.data, answer.etag, answer.last_modified)
                    self._cache.flush(year)
                    snapshot[year] = {"zmetadata_sha256": record.sha256, "etag": record.etag,
                                      "last_modified": record.last_modified}
                changed = True
        finally:
            if changed:
                self._cache.write_snapshot(snapshot)
        return {year: snapshot[year] for year in requested}

    def _require(self, year: int, key: str) -> None:
        """Cache one object the store must hold; raise FileNotFoundError when the source lacks it."""
        if self._cache.is_cached(year, key):
            return
        answer = self._source.get(year, key)
        if answer.data is None:
            self._cache.flush(year)
            raise FileNotFoundError(f"The source has no object {year:04d}.zarr/{key}.")
        self._cache.put_object(year, key, answer.data, answer.etag, answer.last_modified)

    @_closing_own_source
    def ensure_metadata(self, year: int) -> StoreMetadata:
        """Cache a store's metadata objects and coordinate chunks and return its metadata.

        The cached objects are ``.zmetadata``, every metadata document the consolidated
        metadata lists (``.zgroup``, ``.zattrs``, and each array's ``.zarray`` and
        ``.zattrs``), and every chunk of the ``time``, ``latitude``, and ``longitude``
        arrays. Objects already cached are not requested again, and no precipitation
        chunk is read.

        Parameters
        ----------
        year : int
            Store year; it must be recorded as present in the availability snapshot.

        Returns
        -------
        StoreMetadata
            The store's parsed consolidated metadata.

        Raises
        ------
        LookupError
            If the year is not in the availability snapshot; probe it first.
        FileNotFoundError
            If the snapshot records the store as absent, or the source lacks an object
            the consolidated metadata declares.
        RuntimeError
            If the cached ``.zmetadata`` differs from the snapshot entry.
        ValueError
            If ``year`` is invalid or the metadata is malformed.
        urllib.error.HTTPError
            For an HTTP error that is not retried, or that persists after every retry.
        OSError
            If a request or a cache write fails.
        """
        year = _year(year)
        snapshot = self._cache.read_snapshot()
        if year not in snapshot:
            raise LookupError(f"The {year} store has not been probed; call probe_stores first.")
        entry = snapshot[year]
        if entry is None:
            raise FileNotFoundError(f"The {year} store did not exist when the cache was probed.")
        self._require(year, ".zmetadata")
        if self._cache.object_record(year, ".zmetadata").sha256 != entry["zmetadata_sha256"]:
            raise RuntimeError(f"The cached {year} .zmetadata differs from the availability snapshot; "
                               f"evict the store and probe it again with refresh=True.")
        document = self._cache.read_object(year, ".zmetadata") or b""
        metadata = parse_consolidated_metadata(document)
        for key in sorted(json.loads(document)["metadata"]):
            self._require(year, key)
        for name in COORDINATE_VARIABLES:
            if name in metadata.arrays:
                spec = metadata.array(name)
                for key in chunk_keys(spec, [(0, size) for size in spec.shape]):
                    self._require(year, key)
        self._cache.flush(year)
        return metadata

    @_closing_own_source
    def budget(self, year_keys: Mapping[int, Sequence[str]], sample_prefixes_per_year: int = 4) -> BudgetReport:
        """Report what fetching a set of objects would download, without fetching them.

        Objects to fetch are grouped by time-chunk listing prefix (for example
        ``"APCP_surface/12."``). For each store, up to ``sample_prefixes_per_year`` prefixes
        spread evenly over the sorted prefixes are listed; the listed sizes of the covered
        objects give ``bytes_known``, and scaling them to every object to fetch gives
        ``bytes_estimated``.

        Parameters
        ----------
        year_keys : collections.abc.Mapping
            Store year to the store-relative keys a fetch would request.
        sample_prefixes_per_year : int, default 4
            Listing prefixes sampled per store; positive.

        Returns
        -------
        BudgetReport
            The report; ``format`` renders it for review.

        Raises
        ------
        ValueError
            If a year or key is invalid, or ``sample_prefixes_per_year`` is not positive.
        urllib.error.HTTPError
            For an HTTP error that is not retried, or that persists after every retry.
        OSError
            If a listing request fails.
        """
        if isinstance(sample_prefixes_per_year, bool) or operator.index(sample_prefixes_per_year) < 1:
            raise ValueError(f"sample_prefixes_per_year must be positive; got {sample_prefixes_per_year!r}.")
        stores = tuple(sorted({_year(year) for year in year_keys}))
        cached = to_fetch = sampled = bytes_known = 0
        for year in stores:
            pending: list[str] = []
            for key in sorted(set(year_keys[year])):
                if self._cache.is_cached(year, key) or self._cache.is_absent(year, key):
                    cached += 1
                else:
                    pending.append(key)
            to_fetch += len(pending)
            groups: dict[str, list[str]] = {}
            for key in pending:
                groups.setdefault(_listing_prefix(key), []).append(key)
            for prefix in _spread(sorted(groups), operator.index(sample_prefixes_per_year)):
                listing = self._source.list_objects(year, prefix)
                for key in groups[prefix]:
                    sampled += 1
                    bytes_known += listing[key][0] if key in listing else 0
        estimated = bytes_known + bytes_known * (to_fetch - sampled) // sampled if sampled else 0
        return BudgetReport(stores=stores, objects_cached=cached, objects_to_fetch=to_fetch,
                            bytes_known=bytes_known, bytes_estimated=estimated,
                            bytes_on_disk=self._cache.disk_usage(),
                            free_disk_bytes=shutil.disk_usage(existing_ancestor(self._cache.root)).free)

    @_closing_own_source
    def fetch(self, year_keys: Mapping[int, Sequence[str]],
              progress: Callable[[int, int], None] | None = None) -> FetchResult:
        """Download every requested object that is not cached or recorded absent.

        Keys are requested in ascending year and key order. Each store's manifest is
        flushed after every ``flush_every`` recorded objects and at the end. After the
        first unrecoverable error no further request is queued; requests already queued
        may still complete, and those that succeed are recorded. Every touched manifest is
        then flushed and the first error is re-raised, so a rerun resumes with the objects
        still missing.

        Parameters
        ----------
        year_keys : collections.abc.Mapping
            Store year to store-relative keys.
        progress : callable, optional
            Called as ``progress(done, total)`` after each object is recorded, where
            ``total`` counts the objects this call requests.

        Returns
        -------
        FetchResult
            Counts of fetched, absent, and skipped objects, bytes, and elapsed time.

        Raises
        ------
        ValueError
            If a year or key is invalid; raised before any request.
        urllib.error.HTTPError
            The first HTTP error that is not retried or that persists after every retry.
        OSError
            The first persistent connection failure, timeout, short body, transport error
            raised while reading a response (such as ``ssl.SSLError``), or cache write
            failure.
        http.client.HTTPException
            The first incomplete read that persists after every retry.
        """
        started = time.perf_counter()
        work: list[tuple[int, str]] = []
        skipped = 0
        for year in sorted({_year(year) for year in year_keys}):
            for key in sorted(set(year_keys[year])):
                if self._cache.is_cached(year, key) or self._cache.is_absent(year, key):
                    skipped += 1
                else:
                    work.append((year, key))
        total = len(work)
        fetched = absent = bytes_fetched = done = position = 0
        unflushed: dict[int, int] = {}
        failure: Exception | None = None
        pending: dict[Future[SourceObject], tuple[int, str]] = {}
        try:
            with ThreadPoolExecutor(max_workers=self._max_workers) as pool:
                while True:
                    while failure is None and position < total and len(pending) < 2 * self._max_workers:
                        year, key = work[position]
                        pending[pool.submit(self._source.get, year, key)] = (year, key)
                        position += 1
                    if not pending:
                        break
                    completed, _ = wait(pending, return_when=FIRST_COMPLETED)
                    for future in completed:
                        year, key = pending.pop(future)
                        try:
                            answer = future.result()
                            if answer.data is None:
                                self._cache.record_absent(year, key)
                                absent += 1
                            else:
                                self._cache.put_object(year, key, answer.data, answer.etag, answer.last_modified)
                                fetched += 1
                                bytes_fetched += len(answer.data)
                        except Exception as error:  # re-raised after the manifests are flushed
                            if failure is None:
                                failure = error
                            continue
                        done += 1
                        unflushed[year] = unflushed.get(year, 0) + 1
                        if unflushed[year] >= self._flush_every:
                            self._cache.flush(year)
                            unflushed[year] = 0
                        if progress is not None:
                            progress(done, total)
        finally:
            for year in sorted(year for year, count in unflushed.items() if count):
                self._cache.flush(year)
        if failure is not None:
            raise failure
        return FetchResult(fetched=fetched, absent=absent, skipped=skipped, bytes_fetched=bytes_fetched,
                           elapsed_seconds=time.perf_counter() - started)
