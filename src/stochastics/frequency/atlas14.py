"""Fetch and cache NOAA Atlas 14 point precipitation-frequency tables with their bounds.

The precipitation frequency data server publishes point depth-duration-frequency
estimates as small text payloads per statistic: the mean curve plus the upper and
lower limits of the 90 percent confidence interval. This module fetches all three
for a point on the annual-maximum-series basis (the default, the basis the GEV
screening fit assumes) or the partial-duration basis, parses the 19 published
durations (5 minutes through 60 days) against the direct AEP column fractions (the
annual maximum series) or the average recurrence intervals (the partial-duration
series, whose columns are converted to annual exceedance probabilities by Langbein's
formula, ``langbein_aep``), and caches the verbatim payloads under the
``stochastics.frequency.atlas14-cache`` 1.0 contract: an inputs-fingerprinted
directory per point holding the three payloads and a manifest that records the
contract, the request inputs, payload digests, and the dataset volume, version,
and project area for reproducibility. Unavailable coverage raises an explicit
error naming the data source. Every payload is parsed, and the three are checked
against one another, before anything is cached, so a server error or a malformed
bound is never replayed. Each point has a single producer: a fetch that misses
the cache holds the point's lock (a thread lock and a lock file under ``.locks``
in the cache root) while it reads the point again, fetches, and writes, so
concurrent first fetches in threads or processes leave one consistent point
rather than payloads that disagree with the manifest. All transfers use the
standard library over HTTPS end to end (a redirect that leaves HTTPS is refused)
with a payload size limit and bounded retries for timeouts, dropped connections,
truncated bodies, throttling, and server errors; any other HTTP client error
fails at once. A ``transport`` callable can replace the network entirely for
fixture-driven tests and offline replay.

The partial-duration series. Atlas 14 publishes its partial-duration (PDS) estimates at average
recurrence intervals (ARIs) of 1 to 1,000 years, and computes them indirectly: each ARI is converted
to an AEP by Langbein's formula ``AEP = 1 - exp(-1 / ARI)`` and the AMS analysis is evaluated there
(Perica et al., 2013, NOAA Atlas 14 Volume 9 Version 2.0, section 4.6.4). Converting the PDS columns
back by the same formula therefore places them on the annual-maximum curve, and adds one node more
frequent than the AMS table's AEP 0.5: the 1-year ARI at AEP ``1 - exp(-1) = 0.632``. The PDS is the
appropriate basis where a frequent event (an ARI below about 20 to 25 years, where the two series
differ) is wanted as the expected number of exceedances per year, for example drainage design; the
GEV screening fit and the expected curve read the annual maximum series, so a PDS table enters them
only through its Langbein AEPs, whose depths are the AMS curve's own.

References: NOAA Atlas 14, Precipitation-Frequency Atlas of the United States, Volumes 1-12 (Bonnin, G.M., et al.,
and Perica, S., et al., 2004-2024), NOAA National Weather Service, Hydrometeorological Design Studies Center,
https://www.weather.gov/owp/hdsc_currentpf; Precipitation Frequency Data Server,
https://hdsc.nws.noaa.gov/hdsc/pfds/index.html. Perica, S., et al. (2013), NOAA Atlas 14 Volume 9
Version 2.0: Southeastern States, NOAA National Weather Service, Silver Spring, Maryland, section 4.6.4.
Langbein, W.B. (1949), Annual floods and the partial-duration flood series, Transactions, American
Geophysical Union 30(6), 879-881, doi:10.1029/TR030i006p00879.
"""

from __future__ import annotations

import hashlib
import http.client
import json
import math
import threading
import time
import urllib.error
import urllib.request
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

from stochastics import _https
from stochastics._version import __version__
from stochastics.gridded._files import (
    canonical_json_bytes,
    process_lock,
    sha256_file,
    write_atomically,
)
from stochastics.gridded.cache import default_cache_root

__all__ = [
    "BASE_URL",
    "CACHE_CONTRACT",
    "CACHE_CONTRACT_VERSION",
    "MAX_PAYLOAD_BYTES",
    "Atlas14CacheError",
    "Atlas14CoverageError",
    "Atlas14OfflineMissError",
    "Atlas14UnavailableError",
    "PointDdfTable",
    "SERIES",
    "fetch_point_table",
    "is_cached",
    "langbein_aep",
]

BASE_URL = "https://hdsc.nws.noaa.gov/cgi-bin/new"
"""Base URL of the precipitation frequency data server's text endpoints."""

# Stable file-format identifier (contracts Section 0.1).
CACHE_CONTRACT = "stochastics.frequency.atlas14-cache"
"""Contract identifier embedded in every cached point's manifest."""

CACHE_CONTRACT_VERSION = "1.0"
"""Contract version this module writes; its readers accept major version 1."""

MAX_PAYLOAD_BYTES = 1 << 20
"""Largest payload the default fetcher accepts, in bytes; the published text
tables are a few kilobytes, so anything larger is not an estimates table."""

_DATASET_DIRECTORY = "atlas14"
"""Cache subdirectory holding every cached point."""

SERIES = ("ams", "pds")
"""The time-series bases: the annual maximum series and the partial-duration series."""

_STATISTICS = ("mean", "uppr", "lwr")
"""Payload statistics fetched per point: mean, upper bound, lower bound."""

_COORDINATE_DECIMALS = 4
"""Request coordinates are normalized to this many decimals (finer than the
roughly 30 arc-second source grids) so cache identities are canonical."""

_LOCK_DIRECTORY = ".locks"
"""Cache subdirectory holding one producer lock file per point; operational state,
never removed and holding no data."""

_POINT_LOCKS: dict[str, threading.Lock] = {}
"""This process's thread lock per point directory, held around the process lock."""

_POINT_LOCKS_GUARD = threading.Lock()
"""Guards the creation of entries in ``_POINT_LOCKS``."""


@dataclass(frozen=True)
class PointDdfTable:
    """A point depth-duration-frequency table with its published 90 percent bounds.

    Parameters
    ----------
    latitude : float
        The normalized request latitude in decimal degrees.
    longitude : float
        The normalized request longitude in decimal degrees.
    series : str
        The time-series basis requested: ``"ams"``, the annual maximum series, or ``"pds"``, the
        partial-duration series.
    units : str
        The depth units requested, ``"english"`` (inches) or ``"metric"``.
    durations_hours : tuple of float
        The published durations in hours, ascending.
    aeps : tuple of float
        The annual exceedance probabilities, descending (frequent to rare): parsed from the
        column fractions of the annual maximum series, or converted from the partial-duration
        series' average recurrence intervals by ``langbein_aep``.
    mean : tuple of tuple of float
        Mean depths, one row per duration and one column per AEP.
    upper : tuple of tuple of float
        Upper 90 percent confidence-interval depths, same shape as ``mean``.
    lower : tuple of tuple of float
        Lower 90 percent confidence-interval depths, same shape as ``mean``.
    metadata : Mapping[str, str]
        Dataset provenance parsed from the payload header: the volume and
        version line, the project area, the time-series type, and the data type.
    fingerprint : str
        The cache inputs fingerprint identifying the request.
    recurrence_intervals : tuple of float, optional
        The partial-duration series' published average recurrence intervals in years, one per
        column of ``aeps``; empty for the annual maximum series.
    """

    latitude: float
    longitude: float
    series: str
    units: str
    durations_hours: tuple[float, ...]
    aeps: tuple[float, ...]
    mean: tuple[tuple[float, ...], ...]
    upper: tuple[tuple[float, ...], ...]
    lower: tuple[tuple[float, ...], ...]
    metadata: Mapping[str, str]
    fingerprint: str
    recurrence_intervals: tuple[float, ...] = ()


class Atlas14CoverageError(ValueError):
    """A point lies outside every NOAA Atlas 14 project area.

    Parameters
    ----------
    latitude : float
        The requested latitude, in decimal degrees.
    longitude : float
        The requested longitude, in decimal degrees.
    statistic : str
        The statistic whose payload carried the server's message (``"mean"``, ``"uppr"`` or ``"lwr"``).
    server_text : str
        The server's error text, verbatim.
    message : str
        The exception message.
    """

    def __init__(self, latitude: float, longitude: float, statistic: str, server_text: str, message: str) -> None:
        super().__init__(message)
        self.latitude = latitude
        self.longitude = longitude
        self.statistic = statistic
        self.server_text = server_text


class Atlas14CacheError(ValueError):
    """A cached NOAA Atlas 14 point is unusable; delete its folder and fetch it again.

    Parameters
    ----------
    directory : Path
        The point's cache folder, the one to delete.
    message : str
        The exception message.
    """

    def __init__(self, directory: Path, message: str) -> None:
        super().__init__(message)
        self.directory = directory


class Atlas14UnavailableError(OSError):
    """NOAA Atlas 14 did not deliver a point's payload: the transport failed.

    Raised only around the transfer itself, so a local disk, lock or cache error is
    never reported as a service outage. Subclasses ``OSError`` for callers that
    catch the broader type.

    Parameters
    ----------
    latitude : float
        The cell's latitude, in decimal degrees, as requested.
    longitude : float
        The cell's longitude, in decimal degrees, as requested.
    url : str
        The payload request that failed.
    attempts : int or None
        Transfer attempts made; None when a replacement transport does not report them.
    http_status : int or None
        The HTTP status of the last answer, or None when no answer arrived.
    message : str
        The exception message.
    """

    def __init__(self, latitude: float, longitude: float, url: str, attempts: int | None,
                 http_status: int | None, message: str) -> None:
        super().__init__(message)
        self.latitude = latitude
        self.longitude = longitude
        self.url = url
        self.attempts = attempts
        self.http_status = http_status


class Atlas14OfflineMissError(OSError):
    """Offline replay requested a point that is not cached.

    Parameters
    ----------
    latitude : float
        The cell's latitude, in decimal degrees, as requested.
    longitude : float
        The cell's longitude, in decimal degrees, as requested.
    directory : Path
        The cache folder the point would occupy.
    message : str
        The exception message.
    """

    def __init__(self, latitude: float, longitude: float, directory: Path, message: str) -> None:
        super().__init__(message)
        self.latitude = latitude
        self.longitude = longitude
        self.directory = directory


class _TransportFailure(OSError):
    """The default fetcher's failure, carrying its attempt count and last HTTP status.

    Parameters
    ----------
    message : str
        The exception message.
    attempts : int
        Transfer attempts made.
    http_status : int or None
        The HTTP status of the last answer, or None when no answer arrived.
    """

    def __init__(self, message: str, attempts: int, http_status: int | None) -> None:
        super().__init__(message)
        self.attempts = attempts
        self.http_status = http_status


def _http_status(error: BaseException) -> int | None:
    """The HTTP status an error or its cause carries, or None.

    Parameters
    ----------
    error : BaseException
        A transport error.

    Returns
    -------
    int or None
        The status code of the first ``HTTPError`` in the error and its cause.
    """
    for candidate in (error, error.__cause__):
        if isinstance(candidate, urllib.error.HTTPError):
            return candidate.code
    return None


def _point_key(latitude: float, longitude: float, series: str, units: str,
               cache_dir: Path | str | None) -> tuple[Path, Path, str, dict[str, str]]:
    """Validate a point request and locate its cache entry.

    Parameters
    ----------
    latitude : float
        The point's latitude, in decimal degrees.
    longitude : float
        The point's longitude, in decimal degrees.
    series : str
        The time-series basis, ``"ams"`` or ``"pds"``.
    units : str
        ``"english"`` or ``"metric"``.
    cache_dir : str or Path or None
        The cache root; None selects the default cache root.

    Returns
    -------
    tuple
        The cache root, the point's directory, the inputs fingerprint and the
        normalized request inputs.

    Raises
    ------
    ValueError
        When a coordinate is out of range, the series is not one of ``SERIES``, or the units
        are not ``"english"`` or ``"metric"``.
    """
    if not -90.0 <= latitude <= 90.0:
        raise ValueError(f"latitude {latitude!r} is outside [-90, 90]")
    if not -180.0 <= longitude <= 180.0:
        raise ValueError(f"longitude {longitude!r} is outside [-180, 180]")
    if series not in SERIES:
        raise ValueError(f"series must be 'ams' (the annual maximum series) or 'pds' (the partial-duration "
                         f"series), not {series!r}")
    if units not in ("english", "metric"):
        raise ValueError(f"units must be 'english' or 'metric', not {units!r}")
    latitude_text = format(latitude, f".{_COORDINATE_DECIMALS}f")
    longitude_text = format(longitude, f".{_COORDINATE_DECIMALS}f")
    inputs = {"latitude": latitude_text, "longitude": longitude_text,
              "series": series, "data": "depth", "units": units}
    fingerprint = hashlib.sha256(canonical_json_bytes(inputs)).hexdigest()
    root = Path(cache_dir) if cache_dir is not None else default_cache_root() / _DATASET_DIRECTORY
    return root, root / fingerprint, fingerprint, inputs


def is_cached(latitude: float, longitude: float, *, series: str = "ams", units: str = "english",
              cache_dir: Path | str | None = None) -> bool:
    """Report whether a point's three tables are in the cache, without fetching.

    Parameters
    ----------
    latitude : float
        The point's latitude, in decimal degrees.
    longitude : float
        The point's longitude, in decimal degrees.
    series : str, default "ams"
        The series, ``"ams"`` or ``"pds"``; each has its own cache entry.
    units : str, default "english"
        ``"english"`` or ``"metric"``; each has its own cache entry.
    cache_dir : str or Path, optional
        The Atlas 14 cache directory, as ``fetch_point_table`` takes it.

    Returns
    -------
    bool
        True when the manifest and the mean, upper and lower payloads exist.

    Raises
    ------
    ValueError
        When the request is invalid, as ``fetch_point_table`` would refuse it.

    Examples
    --------
    >>> is_cached(34.57, -93.19, cache_dir="atlas14")  # doctest: +SKIP
    True
    """
    _, point_dir, _, _ = _point_key(latitude, longitude, series, units, cache_dir)
    return (point_dir / "manifest.json").is_file() and all((point_dir / f"{s}.csv").is_file() for s in _STATISTICS)


def fetch_point_table(latitude: float, longitude: float, *, series: str = "ams",
                      units: str = "english", cache_dir: Path | str | None = None,
                      transport: Callable[[str], bytes] | None = None,
                      offline: bool = False, timeout: float = 60.0,
                      retries: int = 5, backoff_seconds: float = 1.0) -> PointDdfTable:
    """Fetch (or replay) one point's depth-duration-frequency table with bounds.

    Parameters
    ----------
    latitude : float
        Latitude in decimal degrees, normalized to four decimals for the request.
    longitude : float
        Longitude in decimal degrees on [-180, 180], normalized to four decimals.
    series : str, optional
        Time-series basis: ``"ams"`` (the annual maximum series the GEV screening
        fit assumes, the default) or ``"pds"`` (the partial-duration series, whose
        average recurrence intervals become AEPs by ``langbein_aep``).
    units : str, optional
        Depth units: ``"english"`` (inches, default) or ``"metric"``.
    cache_dir : Path or str, optional
        Cache root override; the default resolves the shared cache root and its
        ``atlas14`` dataset directory.
    transport : callable, optional
        Replacement fetcher ``transport(url) -> bytes`` for tests and mirrors;
        when omitted, a bounded-retry standard-library fetcher is used.
    offline : bool, optional
        When True, only cached payloads are read and a miss raises instead of
        touching the network.
    timeout : float, optional
        Per-request timeout in seconds for the default fetcher.
    retries : int, optional
        Retry attempts per payload for the default fetcher.
    backoff_seconds : float, optional
        Exponential-backoff base delay for the default fetcher.

    Returns
    -------
    PointDdfTable
        The parsed table with mean, upper, and lower depths.

    Raises
    ------
    Atlas14CoverageError
        When NOAA Atlas 14 has no coverage at the point (a ``ValueError``).
    Atlas14CacheError
        When the cached point is unusable: its manifest names another contract,
        major version, or fingerprint, a payload's digest disagrees with the
        manifest, or a payload no longer validates (a ``ValueError``; delete its
        ``directory`` and fetch again).
    ValueError
        When an argument is out of range, ``series`` is not one of ``SERIES``, a fetched
        payload carries no usable estimates table, the payloads disagree on their
        duration or AEP axes, a payload exceeds ``MAX_PAYLOAD_BYTES``, or a
        redirect leaves HTTPS.
    Atlas14OfflineMissError
        When ``offline`` is set and the point is not cached (an ``OSError``).
    Atlas14UnavailableError
        When the transfer fails: the server answers with an HTTP client error, or
        the fetch fails after its retries (an ``OSError`` naming the cell, the
        attempts and the last HTTP status).
    OSError
        When the cache cannot be locked or written.

    Examples
    --------
    >>> from stochastics.frequency import fetch_point_table
    >>> table = fetch_point_table(34.57, -93.19)  # doctest: +SKIP
    >>> table.durations_hours[9], table.aeps[-1]  # doctest: +SKIP
    (24.0, 0.001)
    """
    root, point_dir, fingerprint, inputs = _point_key(latitude, longitude, series, units, cache_dir)
    latitude_text, longitude_text = inputs["latitude"], inputs["longitude"]

    payloads = _read_cached_payloads(point_dir, fingerprint)
    tables = None
    if payloads is None:
        if offline:
            raise Atlas14OfflineMissError(float(latitude_text), float(longitude_text), point_dir,
                                          f"offline replay requested but NOAA Atlas 14 point {inputs} is not cached "
                                          f"under {point_dir}")
        # One producer per point: the server stamps every response, so a second concurrent
        # fetch would write payloads that disagree with the first one's manifest. A waiter
        # reads the point again once it holds the lock and uses what the producer cached.
        with _single_producer(root, fingerprint):
            payloads = _read_cached_payloads(point_dir, fingerprint)
            if payloads is None:
                fetcher = transport if transport is not None else _default_transport(timeout, retries,
                                                                                      backoff_seconds)
                payloads = {}
                for statistic in _STATISTICS:
                    url = (f"{BASE_URL}/fe_text_{statistic}.csv?lat={latitude_text}&lon={longitude_text}"
                           f"&data=depth&units={units}&series={series}")
                    try:
                        payloads[statistic] = fetcher(url)
                    except OSError as error:
                        # Only the transfer is a service failure; the lock and the cache write
                        # around it raise plain OSErrors, so a local fault is never an outage.
                        raise Atlas14UnavailableError(
                            float(latitude_text), float(longitude_text), url, getattr(error, "attempts", None),
                            getattr(error, "http_status", None) or _http_status(error),
                            f"NOAA Atlas 14 point ({latitude_text}, {longitude_text}): {error}") from error
                # Contract Section 14.1: payloads reporting a server error are never cached, so
                # every payload is parsed and cross-checked before the write.
                tables = _validate_payloads(payloads, latitude_text, longitude_text)
                _check_series(tables["mean"][3], series, point_dir)
                _write_cache(point_dir, inputs, fingerprint, payloads, tables["mean"][3])
    if tables is None:
        try:
            tables = _validate_payloads(payloads, latitude_text, longitude_text)
        except ValueError as error:
            raise Atlas14CacheError(point_dir, f"the cached NOAA Atlas 14 point under {point_dir} is unusable "
                                    f"({error}); it was cached before every payload was validated, so delete "
                                    f"{point_dir} and fetch again") from error

    durations, aeps, mean_rows, metadata, _ = tables["mean"]
    _check_series(metadata, series, point_dir)
    return PointDdfTable(
        latitude=float(latitude_text), longitude=float(longitude_text), series=series, units=units,
        durations_hours=durations, aeps=aeps, mean=mean_rows,
        upper=tables["uppr"][2], lower=tables["lwr"][2],
        metadata=metadata, fingerprint=fingerprint, recurrence_intervals=tables["mean"][4])


def _check_series(metadata: Mapping[str, str], series: str, point_dir: Path) -> None:
    """Refuse a payload whose time-series type is not the requested series.

    Parameters
    ----------
    metadata : Mapping[str, str]
        The mean payload's header metadata.
    series : str
        The requested series.
    point_dir : Path
        The point's cache directory, for the message.

    Raises
    ------
    ValueError
        When the header names the other series.
    """
    expected = {"ams": "Annual maximum", "pds": "Partial duration"}[series]
    found = metadata.get("time_series_type")
    if found is not None and found != expected:
        raise ValueError(f"NOAA Atlas 14 point under {point_dir} holds the {found!r} series, not the requested "
                         f"{expected!r} series ({series!r})")


@contextmanager
def _single_producer(root: Path, fingerprint: str) -> Iterator[None]:
    """Hold one point's producer lock across this process's threads and other processes.

    The thread lock orders this process's callers; the lock file under ``.locks`` orders
    processes sharing the cache root. Both are held while the caller checks, fetches,
    and writes the point, and the operating system releases the file lock of a process
    that dies while holding it.

    Parameters
    ----------
    root : Path
        The Atlas 14 cache root holding the point directories.
    fingerprint : str
        The point's inputs fingerprint, which names its directory and its lock file.

    Yields
    ------
    None
        While both locks are held.
    """
    with _POINT_LOCKS_GUARD:
        lock = _POINT_LOCKS.setdefault(str((root / fingerprint).absolute()), threading.Lock())
    with lock, process_lock(root / _LOCK_DIRECTORY / f"{fingerprint}.lock"):
        yield


def _default_transport(timeout: float, retries: int,
                       backoff_seconds: float) -> Callable[[str], bytes]:
    """Build the bounded-retry standard-library fetcher.

    Parameters
    ----------
    timeout : float
        Per-request timeout in seconds.
    retries : int
        Retry attempts per request.
    backoff_seconds : float
        Exponential-backoff base delay in seconds.

    Returns
    -------
    callable
        A fetcher mapping a URL to the response bytes.
    """
    def fetch(url: str) -> bytes:
        last: Exception | None = None
        for attempt in range(retries):
            try:
                request = urllib.request.Request(url, headers={"User-Agent": f"stochastics/{__version__}"})
                with _https.open_https(request, timeout) as response:
                    body = response.read(MAX_PAYLOAD_BYTES + 1)
                    headers = response.headers
                    declared = headers.get("Content-Length") if headers is not None else None
                if len(body) > MAX_PAYLOAD_BYTES:
                    raise ValueError(f"NOAA Atlas 14 payload exceeds the {MAX_PAYLOAD_BYTES}-byte limit: {url}")
                # A reader can return a short body silently when the connection drops.
                if declared is not None and declared.strip().isdigit() and len(body) < int(declared):
                    raise ConnectionError(f"received {len(body)} of {declared.strip()} bytes")
                return body
            except urllib.error.HTTPError as error:
                if error.fp is not None:
                    error.close()
                # A client error other than throttling is deterministic: retrying cannot help.
                if error.code != 429 and error.code < 500:
                    raise _TransportFailure(f"NOAA Atlas 14 fetch failed with HTTP {error.code}: {url}",
                                            attempt + 1, error.code) from error
                last = error
            except (urllib.error.URLError, http.client.HTTPException, OSError) as error:
                # Timeouts, dropped connections, and bodies cut short (IncompleteRead) are transient.
                last = error
            if attempt + 1 < retries:
                time.sleep(backoff_seconds * (2.0 ** attempt))
        raise _TransportFailure(f"NOAA Atlas 14 fetch failed after {retries} attempts: {url}", retries,
                                _http_status(last) if last is not None else None) from last
    return fetch


def _validate_payloads(payloads: Mapping[str, bytes], latitude_text: str,
                       longitude_text: str) -> dict[str, tuple]:
    """Parse every statistic's payload and check the bounds against the mean's axes.

    Parameters
    ----------
    payloads : Mapping[str, bytes]
        Payload bytes per statistic.
    latitude_text : str
        The normalized request latitude, for the coverage error message.
    longitude_text : str
        The normalized request longitude, for the coverage error message.

    Returns
    -------
    dict
        The parsed ``(durations_hours, aeps, rows, metadata)`` tuple per statistic.

    Raises
    ------
    ValueError
        When a payload reports no coverage or carries no usable estimates table, or
        a bound disagrees with the mean payload's duration or AEP axes.
    """
    _raise_on_coverage_error(payloads, latitude_text, longitude_text)
    tables = {statistic: _parse_payload(payloads[statistic]) for statistic in _STATISTICS}
    reference = tables["mean"]
    for statistic in ("uppr", "lwr"):
        if tables[statistic][0] != reference[0] or tables[statistic][1] != reference[1]:
            raise ValueError(f"NOAA Atlas 14 {statistic} payload disagrees with the mean payload's "
                             "duration or AEP axes")
    return tables


def _raise_on_coverage_error(payloads: Mapping[str, bytes], latitude_text: str,
                             longitude_text: str) -> None:
    """Raise when any payload carries the server's out-of-coverage error.

    Parameters
    ----------
    payloads : Mapping[str, bytes]
        Payload bytes per statistic.
    latitude_text : str
        The normalized request latitude, for the error message.
    longitude_text : str
        The normalized request longitude, for the error message.

    Raises
    ------
    Atlas14CoverageError
        When a payload reports no coverage, naming NOAA Atlas 14 and the point.
    """
    for statistic, payload in payloads.items():
        text = payload.decode("utf-8", "replace")
        if "ErrorMsg" in text:
            message = text.split("ErrorMsg", 1)[1].strip(" =\r\n;'\"")
            raise Atlas14CoverageError(float(latitude_text), float(longitude_text), statistic, message,
                                       "NOAA Atlas 14 has no coverage at "
                                       f"({latitude_text}, {longitude_text}) [{statistic}]: {message}")


def _read_cached_payloads(point_dir: Path, fingerprint: str) -> dict[str, bytes] | None:
    """Read a cached point's payloads, verifying the manifest and digests.

    Parameters
    ----------
    point_dir : Path
        The point's cache directory.
    fingerprint : str
        The expected inputs fingerprint.

    Returns
    -------
    dict or None
        Payload bytes per statistic, or None when the point is not cached.

    Raises
    ------
    Atlas14CacheError
        When the manifest's contract, version, or fingerprint disagrees, or a
        payload's digest does not match its manifest entry.
    """
    manifest_path = point_dir / "manifest.json"
    if not manifest_path.is_file():
        return None
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (ValueError, UnicodeDecodeError) as error:
        raise Atlas14CacheError(point_dir, f"{manifest_path} is not readable JSON ({error}); delete {point_dir} "
                                "and fetch again") from error
    if not isinstance(manifest, dict):
        raise Atlas14CacheError(point_dir, f"{manifest_path} is not a JSON object; delete {point_dir} and fetch again")
    if manifest.get("contract") != CACHE_CONTRACT:
        raise Atlas14CacheError(point_dir, f"{manifest_path} has contract {manifest.get('contract')!r}; "
                                f"expected {CACHE_CONTRACT}")
    version = manifest.get("version")
    if not isinstance(version, str) or version.split(".")[0] != CACHE_CONTRACT_VERSION.split(".")[0]:
        raise Atlas14CacheError(point_dir, f"{manifest_path} has version {version!r}; "
                                "this reader implements major version 1.")
    if manifest.get("fingerprint") != fingerprint:
        raise Atlas14CacheError(point_dir, f"{manifest_path} fingerprint disagrees with the request inputs")
    payloads: dict[str, bytes] = {}
    for statistic in _STATISTICS:
        payload_path = point_dir / f"{statistic}.csv"
        if not payload_path.is_file():
            return None
        digest = sha256_file(payload_path)
        expected = manifest.get("payloads", {}).get(statistic)
        if digest != expected:
            raise Atlas14CacheError(point_dir, f"{payload_path} is corrupt: sha256 {digest} != manifest {expected}")
        payloads[statistic] = payload_path.read_bytes()
    return payloads


def _write_cache(point_dir: Path, inputs: Mapping[str, str], fingerprint: str,
                 payloads: Mapping[str, bytes], dataset: Mapping[str, str]) -> None:
    """Write a point's validated payloads and manifest atomically.

    Parameters
    ----------
    point_dir : Path
        The point's cache directory (created as needed).
    inputs : Mapping[str, str]
        The canonical request inputs.
    fingerprint : str
        The inputs fingerprint.
    payloads : Mapping[str, bytes]
        Payload bytes per statistic, already validated, written verbatim.
    dataset : Mapping[str, str]
        The dataset metadata parsed from the mean payload's header.
    """
    point_dir.mkdir(parents=True, exist_ok=True)
    digests: dict[str, str] = {}
    for statistic in _STATISTICS:
        target = point_dir / f"{statistic}.csv"
        write_atomically(target, payloads[statistic])
        digests[statistic] = hashlib.sha256(payloads[statistic]).hexdigest()
    manifest = {
        "contract": CACHE_CONTRACT,
        "version": CACHE_CONTRACT_VERSION,
        "inputs": dict(inputs),
        "fingerprint": fingerprint,
        "payloads": digests,
        "dataset": dict(dataset),
    }
    write_atomically(point_dir / "manifest.json",
                     (json.dumps(manifest, indent=2, sort_keys=True) + "\n").encode("utf-8"))


def _parse_payload(payload: bytes) -> tuple[tuple[float, ...], tuple[float, ...],
                                            tuple[tuple[float, ...], ...], dict[str, str], tuple[float, ...]]:
    """Parse one statistic's payload into axes, depth rows, metadata, and recurrence intervals.

    An annual-maximum payload heads its columns ``by duration for AEP:`` with unit fractions; a
    partial-duration payload heads them ``by duration for ARI (years):`` with average recurrence
    intervals, which become AEPs by ``langbein_aep``.

    Parameters
    ----------
    payload : bytes
        The verbatim server payload.

    Returns
    -------
    tuple
        ``(durations_hours, aeps, rows, metadata, recurrence_intervals)`` with
        durations ascending in hours, AEPs descending (frequent to rare), one depth
        row per duration, the header metadata, and the partial-duration series'
        recurrence intervals in years (empty for the annual maximum series).

    Raises
    ------
    ValueError
        When the payload carries no estimates table or a malformed row.
    """
    text = payload.decode("utf-8", "replace")
    lines = text.splitlines()
    metadata: dict[str, str] = {}
    header_index = -1
    partial = False
    for index, line in enumerate(lines):
        if line.startswith(_AMS_HEADER) or line.startswith(_PDS_HEADER):
            header_index = index
            partial = line.startswith(_PDS_HEADER)
            break
        if "NOAA Atlas 14" in line:
            metadata["volume_version"] = line.strip()
        for key, label in (("data_type", "Data type:"), ("time_series_type", "Time series type:"),
                           ("project_area", "Project area:")):
            if line.startswith(label):
                metadata[key] = line.split(":", 1)[1].strip()
    if header_index < 0:
        raise ValueError("NOAA Atlas 14 payload carries no precipitation frequency estimates table")
    tokens = [token for token in lines[header_index].split(",")[1:] if token.strip()]
    intervals = tuple(_parse_interval(token) for token in tokens) if partial else ()
    aeps = tuple(langbein_aep(ari) for ari in intervals) if partial else tuple(_parse_aep(token) for token in tokens)
    durations: list[float] = []
    rows: list[tuple[float, ...]] = []
    for line in lines[header_index + 1:]:
        cells = [token.strip() for token in line.split(",")]
        if not cells or not cells[0].endswith(":") or cells[0] == "Date/time (GMT):":
            break
        durations.append(_parse_duration_hours(cells[0]))
        values = tuple(float(token) for token in cells[1:] if token)
        if len(values) != len(aeps):
            raise ValueError(f"NOAA Atlas 14 row {cells[0]!r} carries {len(values)} depths for {len(aeps)} AEP columns")
        rows.append(values)
    if not rows:
        raise ValueError("NOAA Atlas 14 payload carries an empty estimates table")
    return tuple(durations), aeps, tuple(rows), metadata, intervals


_AMS_HEADER = "by duration for AEP:"
_PDS_HEADER = "by duration for ARI (years):"


def langbein_aep(recurrence_interval: float) -> float:
    """Return the annual exceedance probability of a partial-duration average recurrence interval.

    Langbein's formula, ``AEP = 1 - exp(-1 / ARI)``: with exceedances arriving as a Poisson process of
    ``1 / ARI`` events a year, the probability of at least one in a year. It is how NOAA Atlas 14 relates
    its partial-duration estimates to its annual-maximum analysis (Perica et al., 2013, section 4.6.4).
    ``-expm1(-1 / ARI)`` keeps full precision for long intervals.

    Parameters
    ----------
    recurrence_interval : float
        The average recurrence interval in years, finite and positive.

    Returns
    -------
    float
        The annual exceedance probability, in (0, 1).

    Raises
    ------
    ValueError
        When the interval is not finite and positive.

    References
    ----------
    Langbein, W.B. (1949), Annual floods and the partial-duration flood series, Transactions, American
    Geophysical Union 30(6), 879-881, doi:10.1029/TR030i006p00879.

    Examples
    --------
    >>> round(langbein_aep(1.0), 6), round(langbein_aep(100.0), 8)
    (0.632121, 0.00995017)
    """
    value = float(recurrence_interval)
    if not (math.isfinite(value) and value > 0.0):
        raise ValueError(f"recurrence_interval must be finite and positive, not {recurrence_interval!r}")
    return -math.expm1(-1.0 / value)


def _parse_interval(token: str) -> float:
    """Parse one average recurrence interval column token, in years.

    Parameters
    ----------
    token : str
        The column token, for example ``"100"``.

    Returns
    -------
    float
        The interval in years.

    Raises
    ------
    ValueError
        When the token is not a positive number.
    """
    try:
        value = float(token.strip())
    except ValueError:
        raise ValueError(f"unexpected recurrence interval column token {token!r}") from None
    if not (math.isfinite(value) and value > 0.0):
        raise ValueError(f"unexpected recurrence interval column token {token!r}")
    return value


def _parse_aep(token: str) -> float:
    """Parse one AEP column token of the form ``'1/T``.

    Parameters
    ----------
    token : str
        The column token, for example ``"'1/100"``.

    Returns
    -------
    float
        The annual exceedance probability 1/T.

    Raises
    ------
    ValueError
        When the token is not a unit fraction.
    """
    cleaned = token.strip().lstrip("'")
    numerator, _, denominator = cleaned.partition("/")
    if numerator != "1" or not denominator:
        raise ValueError(f"unexpected AEP column token {token!r}")
    return 1.0 / float(denominator)


def _parse_duration_hours(token: str) -> float:
    """Parse one duration row label into hours.

    Parameters
    ----------
    token : str
        The row label, for example ``"24-hr:"`` or ``"2-day:"``.

    Returns
    -------
    float
        The duration in hours.

    Raises
    ------
    ValueError
        When the label's unit is not minutes, hours, or days.
    """
    cleaned = token.rstrip(":").strip()
    value_text, _, unit = cleaned.partition("-")
    value = float(value_text)
    if unit == "min":
        return value / 60.0
    if unit == "hr":
        return value
    if unit == "day":
        return value * 24.0
    raise ValueError(f"unexpected duration label {token!r}")
