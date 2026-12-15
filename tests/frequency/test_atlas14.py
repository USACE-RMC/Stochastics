"""Fixture-driven tests for the Atlas 14 point acquisition and cache contract."""

from __future__ import annotations

import hashlib
import http.client
import json
import math
import os
import pathlib
import threading
import time
import urllib.error
import urllib.request

import pytest


from stochastics import _https
from stochastics.frequency import atlas14

FIXTURES = pathlib.Path(__file__).parent / "fixtures" / "atlas14"

live = pytest.mark.skipif(os.environ.get("STOCHASTICS_NETWORK_TESTS", "") != "1",
                          reason="set STOCHASTICS_NETWORK_TESTS=1 to run live Atlas 14 reads")


def fixture_transport(calls: list[str]):
    """Build a transport serving the recorded Blakely-area point payloads."""
    def transport(url: str) -> bytes:
        calls.append(url)
        for statistic in ("mean", "uppr", "lwr"):
            if f"fe_text_{statistic}" in url:
                return (FIXTURES / f"blakely_point_{statistic}.csv").read_bytes()
        raise AssertionError(f"unexpected URL {url}")
    return transport


def assert_nothing_cached(root: pathlib.Path) -> None:
    """Assert a cache root holds no point: at most the points' lock files, which carry no data."""
    entries = sorted(path.relative_to(root).as_posix() for path in root.rglob("*"))
    assert all(entry == ".locks" or (entry.startswith(".locks/") and entry.endswith(".lock")
                                     and entry.count("/") == 1) for entry in entries), entries


def test_parser_reads_recorded_payload_exactly(tmp_path):
    """Spot depths, axes, bounds, and metadata come straight from the fixture."""
    calls: list[str] = []
    table = atlas14.fetch_point_table(34.57, -93.19, cache_dir=tmp_path,
                                      transport=fixture_transport(calls))
    assert len(calls) == 3
    assert len(table.durations_hours) == 19
    assert table.durations_hours[0] == pytest.approx(5.0 / 60.0)
    assert table.durations_hours[9] == 24.0
    assert table.durations_hours[-1] == 60.0 * 24.0
    assert table.aeps[0] == 0.5
    assert table.aeps[-1] == 0.001
    # 24-hr row of the mean payload, verbatim
    assert table.mean[9] == (4.24, 5.59, 6.67, 8.17, 9.36, 10.6, 11.9, 13.6, 15.0)
    # 5-min first upper-bound value, verbatim
    assert table.upper[0][0] == 0.567
    assert table.lower[9][0] < table.mean[9][0] < table.upper[9][0]
    assert table.metadata["volume_version"] == "NOAA Atlas 14 Volume 9 Version 2"
    assert table.metadata["time_series_type"] == "Annual maximum"
    assert table.metadata["project_area"] == "Southeastern States"
    assert table.series == "ams"


def test_cache_replays_offline_and_refuses_corruption(tmp_path):
    """The first fetch caches; replay is offline; corruption is refused loudly."""
    calls: list[str] = []
    first = atlas14.fetch_point_table(34.57, -93.19, cache_dir=tmp_path,
                                      transport=fixture_transport(calls))
    assert len(calls) == 3
    # Cached replay touches no transport at all
    replay = atlas14.fetch_point_table(34.57, -93.19, cache_dir=tmp_path, offline=True)
    assert len(calls) == 3
    assert replay.mean == first.mean
    assert replay.fingerprint == first.fingerprint
    # An uncached point refuses offline replay naming the source path
    with pytest.raises(OSError, match="offline replay"):
        atlas14.fetch_point_table(35.0, -94.0, cache_dir=tmp_path, offline=True)
    # Corrupting a payload is refused with the digest named
    point_dir = tmp_path / first.fingerprint
    (point_dir / "mean.csv").write_bytes(b"tampered")
    with pytest.raises(ValueError, match="corrupt"):
        atlas14.fetch_point_table(34.57, -93.19, cache_dir=tmp_path, offline=True)


def test_fingerprint_is_canonical_in_inputs(tmp_path):
    """Identical inputs share a fingerprint; changed units do not."""
    calls: list[str] = []
    table = atlas14.fetch_point_table(34.57, -93.19, cache_dir=tmp_path,
                                      transport=fixture_transport(calls))
    again = atlas14.fetch_point_table(34.570000001, -93.19, cache_dir=tmp_path,
                                      transport=fixture_transport(calls))
    assert again.fingerprint == table.fingerprint  # normalized to four decimals
    metric = atlas14.fetch_point_table(34.57, -93.19, units="metric", cache_dir=tmp_path,
                                       transport=fixture_transport(calls))
    assert metric.fingerprint != table.fingerprint


def test_contract_version_gate(tmp_path):
    """A future-major manifest is refused by this reader."""
    calls: list[str] = []
    table = atlas14.fetch_point_table(34.57, -93.19, cache_dir=tmp_path,
                                      transport=fixture_transport(calls))
    manifest_path = tmp_path / table.fingerprint / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["version"] = "2.0"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ValueError, match="major version 1"):
        atlas14.fetch_point_table(34.57, -93.19, cache_dir=tmp_path, offline=True)


def test_out_of_coverage_names_the_source(tmp_path):
    """The server's coverage error surfaces naming NOAA Atlas 14 and the point."""
    def transport(url: str) -> bytes:
        return (FIXTURES / "out_of_coverage.csv").read_bytes()
    with pytest.raises(ValueError, match="NOAA Atlas 14 has no coverage at \\(30.0000, -140.0000\\)"):
        atlas14.fetch_point_table(30.0, -140.0, cache_dir=tmp_path, transport=transport)
    # Error payloads are never cached (the point's producer lock file holds no data)
    assert_nothing_cached(tmp_path)


@pytest.mark.parametrize("statistic, payload", [
    ("uppr", b"<html><body>Internal Server Error</body></html>"),
    ("lwr", (FIXTURES / "blakely_point_lwr.csv").read_bytes().replace(b"60-day:", b"61-day:")),
])
def test_unusable_payload_is_never_cached(tmp_path, statistic, payload):
    # Regression: a malformed bound or one whose axes disagree
    # with the mean was cached behind a valid manifest before it was parsed, so every
    # later replay failed the same way. Every payload is validated before the write.
    served = fixture_transport([])

    def transport(url: str) -> bytes:
        return payload if f"fe_text_{statistic}" in url else served(url)

    with pytest.raises(ValueError, match="NOAA Atlas 14"):
        atlas14.fetch_point_table(34.57, -93.19, cache_dir=tmp_path, transport=transport)
    assert_nothing_cached(tmp_path)
    # The next online fetch reaches the server again instead of replaying the failure
    table = atlas14.fetch_point_table(34.57, -93.19, cache_dir=tmp_path, transport=served)
    assert len(table.durations_hours) == 19


def test_unusable_cached_payload_names_the_directory_to_delete(tmp_path):
    # A cache written before every payload was validated can hold an unusable bound
    # behind valid digests; replay names the directory to delete instead of failing bare.
    table = atlas14.fetch_point_table(34.57, -93.19, cache_dir=tmp_path,
                                      transport=fixture_transport([]))
    point_dir = tmp_path / table.fingerprint
    (point_dir / "uppr.csv").write_bytes(b"<html>Internal Server Error</html>")
    manifest_path = point_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["payloads"]["uppr"] = hashlib.sha256(b"<html>Internal Server Error</html>").hexdigest()
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ValueError, match="delete .* and fetch again"):
        atlas14.fetch_point_table(34.57, -93.19, cache_dir=tmp_path, offline=True)


class _Response:
    """A minimal urllib response serving fixed bytes."""

    def __init__(self, body: bytes, declared: int | None = None):
        self._body = body
        self.headers = {} if declared is None else {"Content-Length": str(declared)}

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def read(self, size=-1):
        body, self._body = (self._body, b"") if size is None or size < 0 else (self._body[:size], self._body[size:])
        return body


def _patched_opener(monkeypatch, outcome):
    """Route the default transport's HTTPS opener to ``outcome(url)``; return the call log."""
    calls: list[str] = []

    def open_https(request, timeout):
        calls.append(request.full_url)
        return outcome(request.full_url)
    monkeypatch.setattr(_https, "open_https", open_https)
    return calls


def test_default_transport_does_not_retry_client_errors(tmp_path, monkeypatch):
    # Regression: a 4xx answer is deterministic, so it fails
    # at once instead of spending every retry and its backoff.
    def outcome(url):
        raise urllib.error.HTTPError(url, 404, "Not Found", None, None)
    calls = _patched_opener(monkeypatch, outcome)
    with pytest.raises(OSError, match="HTTP 404"):
        atlas14.fetch_point_table(34.57, -93.19, cache_dir=tmp_path, retries=4, backoff_seconds=0.0)
    assert len(calls) == 1
    assert_nothing_cached(tmp_path)


@pytest.mark.parametrize("code", [429, 503])
def test_default_transport_retries_throttling_and_server_errors(tmp_path, monkeypatch, code):
    def outcome(url):
        raise urllib.error.HTTPError(url, code, "Unavailable", None, None)
    calls = _patched_opener(monkeypatch, outcome)
    with pytest.raises(OSError, match="after 3 attempts"):
        atlas14.fetch_point_table(34.57, -93.19, cache_dir=tmp_path, retries=3, backoff_seconds=0.0)
    assert len(calls) == 3


def test_transport_failures_are_typed_with_the_cell_attempts_and_status(tmp_path, monkeypatch):
    """A service that stops answering raises Atlas14UnavailableError naming the cell, attempts and HTTP status."""
    # Arrange
    def outcome(url):
        raise urllib.error.HTTPError(url, 503, "Unavailable", None, None)
    _patched_opener(monkeypatch, outcome)
    # Act
    with pytest.raises(atlas14.Atlas14UnavailableError) as raised:
        atlas14.fetch_point_table(34.57, -93.19, cache_dir=tmp_path, retries=3, backoff_seconds=0.0)
    # Assert
    error = raised.value
    assert isinstance(error, OSError)
    assert (error.latitude, error.longitude, error.attempts, error.http_status) == (34.57, -93.19, 3, 503)
    assert "fe_text_mean" in error.url and "after 3 attempts" in str(error)


def test_client_errors_and_dropped_connections_are_typed(tmp_path, monkeypatch):
    """A 4xx answer stops after one attempt with its status; a dropped connection carries no status."""
    # Arrange
    def client_error(url):
        raise urllib.error.HTTPError(url, 404, "Not Found", None, None)
    _patched_opener(monkeypatch, client_error)
    # Act
    with pytest.raises(atlas14.Atlas14UnavailableError) as raised:
        atlas14.fetch_point_table(34.57, -93.19, cache_dir=tmp_path, retries=4, backoff_seconds=0.0)
    # Assert
    assert (raised.value.attempts, raised.value.http_status) == (1, 404)

    # Arrange
    def dropped(url):
        raise urllib.error.URLError("connection reset")
    _patched_opener(monkeypatch, dropped)
    # Act
    with pytest.raises(atlas14.Atlas14UnavailableError) as raised:
        atlas14.fetch_point_table(34.57, -93.19, cache_dir=tmp_path, retries=2, backoff_seconds=0.0)
    # Assert
    assert (raised.value.attempts, raised.value.http_status) == (2, None)


def test_a_custom_transport_failure_is_typed_without_attempts(tmp_path):
    """A replacement transport's OSError still names the cell; its attempts are unknown."""
    # Arrange
    def transport(url):
        raise ConnectionError("mirror offline")
    # Act
    with pytest.raises(atlas14.Atlas14UnavailableError) as raised:
        atlas14.fetch_point_table(34.57, -93.19, cache_dir=tmp_path, transport=transport)
    # Assert
    assert (raised.value.latitude, raised.value.attempts, raised.value.http_status) == (34.57, None, None)
    assert isinstance(raised.value.__cause__, ConnectionError)


def test_an_offline_miss_is_typed_with_its_cell(tmp_path):
    """Offline replay of an uncached point raises Atlas14OfflineMissError naming the cell and folder."""
    # Act
    with pytest.raises(atlas14.Atlas14OfflineMissError) as raised:
        atlas14.fetch_point_table(35.0, -94.0, cache_dir=tmp_path, offline=True)
    # Assert
    assert isinstance(raised.value, OSError) and (raised.value.latitude, raised.value.longitude) == (35.0, -94.0)
    assert raised.value.directory.parent == tmp_path


def test_a_local_cache_write_failure_is_not_a_transport_failure(tmp_path, monkeypatch):
    """Disk errors writing the cache stay plain OSErrors, never Atlas14UnavailableError."""
    # Arrange
    def refuse(*args, **kwargs):
        raise PermissionError("access denied")
    monkeypatch.setattr(atlas14, "_write_cache", refuse)
    # Act
    with pytest.raises(PermissionError) as raised:
        atlas14.fetch_point_table(34.57, -93.19, cache_dir=tmp_path, transport=fixture_transport([]))
    # Assert
    assert not isinstance(raised.value, (atlas14.Atlas14UnavailableError, atlas14.Atlas14OfflineMissError))


def test_default_transport_retries_a_body_cut_short(tmp_path, monkeypatch):
    # Regression: IncompleteRead is an HTTPException, not an
    # OSError, so it escaped the retry loop; a short body against Content-Length is
    # retried the same way.
    mean = (FIXTURES / "blakely_point_mean.csv").read_bytes()
    attempts = {"count": 0}

    class Truncated(_Response):
        def read(self, size=-1):
            raise http.client.IncompleteRead(b"partial", 100)

    def outcome(url):
        attempts["count"] += 1
        if attempts["count"] == 1:
            return Truncated(b"")
        if attempts["count"] == 2:
            return _Response(mean[:100], declared=len(mean))
        for statistic in ("mean", "uppr", "lwr"):
            if f"fe_text_{statistic}" in url:
                return _Response((FIXTURES / f"blakely_point_{statistic}.csv").read_bytes())
        raise AssertionError(url)
    calls = _patched_opener(monkeypatch, outcome)
    table = atlas14.fetch_point_table(34.57, -93.19, cache_dir=tmp_path, retries=3, backoff_seconds=0.0)
    assert len(calls) == 5  # two retried failures, then the three statistics
    assert table.mean[9][0] == 4.24


def test_default_transport_caps_the_payload_size(tmp_path, monkeypatch):
    # Regression: the response was read without a bound.
    calls = _patched_opener(monkeypatch, lambda url: _Response(b"x" * (atlas14.MAX_PAYLOAD_BYTES + 1)))
    with pytest.raises(ValueError, match="byte limit"):
        atlas14.fetch_point_table(34.57, -93.19, cache_dir=tmp_path, retries=3, backoff_seconds=0.0)
    assert len(calls) == 1
    assert_nothing_cached(tmp_path)


def test_redirects_must_stay_on_https():
    # Regression: urllib's default opener follows an HTTPS to
    # HTTP redirect, so plaintext content was recorded under the HTTPS request.
    handler = _https.HttpsOnlyRedirectHandler()
    request = urllib.request.Request("https://hdsc.nws.noaa.gov/cgi-bin/new/fe_text_mean.csv")
    with pytest.raises(_https.InsecureRedirectError, match="http://mirror.example/fe_text_mean.csv"):
        handler.redirect_request(request, None, 302, "Found", {}, "http://mirror.example/fe_text_mean.csv")
    followed = handler.redirect_request(request, None, 302, "Found", {}, "https://mirror.example/fe_text_mean.csv")
    assert followed.full_url == "https://mirror.example/fe_text_mean.csv"
    with pytest.raises(_https.InsecureRedirectError, match="HTTPS"):
        _https.open_https(urllib.request.Request("http://hdsc.nws.noaa.gov/"), 5.0)


def stamped_fixture_transport(calls: list[str], hold_first_seconds: float = 0.0):
    """Serve the recorded payloads, each stamped with its call number as the server stamps every
    response, holding the first call open for ``hold_first_seconds``."""
    guard = threading.Lock()

    def transport(url: str) -> bytes:
        with guard:
            calls.append(url)
            call = len(calls)
        if call == 1 and hold_first_seconds > 0.0:
            time.sleep(hold_first_seconds)
        for statistic in ("mean", "uppr", "lwr"):
            if f"fe_text_{statistic}" in url:
                payload = (FIXTURES / f"blakely_point_{statistic}.csv").read_bytes()
                return payload + f"response: {call}\n".encode("utf-8")
        raise AssertionError(f"unexpected URL {url}")
    return transport


def test_concurrent_first_fetches_in_one_process_have_one_producer(tmp_path):
    # Regression: nothing ordered two first fetches of one point, and
    # the server stamps every response, so one fetch's payloads could land beside the other's
    # manifest and every later read failed its digest check. The producer holds the point's
    # lock across check, fetch and write, and a waiter reads the point the producer cached.
    calls: list[str] = []
    transport = stamped_fixture_transport(calls, hold_first_seconds=0.5)
    tables: dict[str, atlas14.PointDdfTable] = {}
    errors: list[BaseException] = []

    def fetch(name: str) -> None:
        try:
            tables[name] = atlas14.fetch_point_table(34.57, -93.19, cache_dir=tmp_path, transport=transport)
        except BaseException as error:  # collected and asserted below
            errors.append(error)

    first = threading.Thread(target=fetch, args=("first",))
    first.start()
    deadline = time.monotonic() + 30.0
    while not calls and time.monotonic() < deadline:
        time.sleep(0.01)
    second = threading.Thread(target=fetch, args=("second",))
    second.start()
    first.join(60)
    second.join(60)
    assert not errors, errors
    assert len(calls) == 3  # one producer fetched each statistic once
    assert tables["first"].mean == tables["second"].mean
    replay = atlas14.fetch_point_table(34.57, -93.19, cache_dir=tmp_path, offline=True)  # digests verified
    assert replay.mean == tables["first"].mean


def test_a_fetch_waits_for_another_process_producing_the_point(tmp_path):
    # Regression: the same race across processes sharing a cache root.
    # While another process fetches a point, a fetch of that point waits for it and reads the
    # payloads it cached instead of fetching and writing a second, differently stamped set.
    import subprocess
    import sys
    import textwrap

    cache, marker = tmp_path / "cache", tmp_path / "producing"
    script = textwrap.dedent("""
        import pathlib, sys, time
        from stochastics.frequency import atlas14

        fixtures, cache, marker = (pathlib.Path(argument) for argument in sys.argv[1:4])

        def transport(url):
            if not marker.exists():
                marker.write_text("fetching", encoding="utf-8")
                time.sleep(2.0)
            for statistic in ("mean", "uppr", "lwr"):
                if f"fe_text_{statistic}" in url:
                    return (fixtures / f"blakely_point_{statistic}.csv").read_bytes() + b"producer: child\\n"
            raise AssertionError(url)

        atlas14.fetch_point_table(34.57, -93.19, cache_dir=cache, transport=transport)
    """)
    source = pathlib.Path(atlas14.__file__).resolve().parents[2]
    environment = dict(os.environ, PYTHONPATH=os.pathsep.join(
        [str(source)] + [entry for entry in [os.environ.get("PYTHONPATH")] if entry]))
    child = subprocess.Popen([sys.executable, "-c", script, str(FIXTURES), str(cache), str(marker)],
                             env=environment)
    try:
        deadline = time.monotonic() + 60.0
        while not marker.exists():
            assert child.poll() is None, "the producing process ended before it fetched"
            assert time.monotonic() < deadline, "the producing process never started its fetch"
            time.sleep(0.01)
        calls: list[str] = []
        table = atlas14.fetch_point_table(34.57, -93.19, cache_dir=cache, transport=fixture_transport(calls))
        assert child.wait(60) == 0
    finally:
        if child.poll() is None:
            child.kill()
    assert calls == []  # the waiter read the other process's point
    assert (cache / table.fingerprint / "mean.csv").read_bytes().endswith(b"producer: child\n")
    replay = atlas14.fetch_point_table(34.57, -93.19, cache_dir=cache, offline=True)  # digests verified
    assert replay.mean == table.mean


def pds_transport(calls: list[str]):
    """Build a transport serving the recorded partial-duration payloads of the Blakely-area point."""
    def transport(url: str) -> bytes:
        calls.append(url)
        assert "series=pds" in url
        for statistic in ("mean", "uppr", "lwr"):
            if f"fe_text_{statistic}" in url:
                return (FIXTURES / f"blakely_point_pds_{statistic}.csv").read_bytes()
        raise AssertionError(f"unexpected URL {url}")
    return transport


def test_the_partial_duration_series_is_read_at_its_langbein_aeps(tmp_path):
    # Arrange
    calls: list[str] = []

    # Act
    table = atlas14.fetch_point_table(34.57, -93.19, series="pds", cache_dir=tmp_path, transport=pds_transport(calls))

    # Assert: the recorded payload verbatim, its ARIs kept and converted by 1 - exp(-1 / ARI).
    assert len(calls) == 3 and table.series == "pds"
    assert table.recurrence_intervals == (1.0, 2.0, 5.0, 10.0, 25.0, 50.0, 100.0, 200.0, 500.0, 1000.0)
    for aep, ari in zip(table.aeps, table.recurrence_intervals, strict=True):
        assert aep == pytest.approx(1.0 - math.exp(-1.0 / ari), rel=1e-15)
    assert table.aeps[0] == pytest.approx(0.6321205588285577, rel=1e-15)
    assert table.mean[9] == (3.90, 4.58, 5.74, 6.75, 8.20, 9.37, 10.6, 11.9, 13.6, 15.0)
    assert table.metadata["time_series_type"] == "Partial duration"
    assert table.lower[9][0] < table.mean[9][0] < table.upper[9][0]


def test_partial_duration_depths_lie_on_the_annual_maximum_curve(tmp_path):
    # Arrange: Atlas 14 computes its PDS at the Langbein AEPs of the AMS analysis (Volume 9 section 4.6.4),
    # so the converted PDS points must fall on the AMS curve, within the tables' three-figure rounding.
    pds = atlas14.fetch_point_table(34.57, -93.19, series="pds", cache_dir=tmp_path, transport=pds_transport([]))
    ams = atlas14.fetch_point_table(34.57, -93.19, cache_dir=tmp_path, transport=fixture_transport([]))
    log_ams = [math.log(a) for a in ams.aeps]

    for row in (7, 9, 11):  # 6 hours, 24 hours, 3 days
        for aep, depth in zip(pds.aeps, pds.mean[row], strict=True):
            if not ams.aeps[-1] <= aep <= ams.aeps[0]:
                continue
            # Act: the AMS depth at the PDS point's AEP, linear in log AEP between published columns.
            k = next(i for i in range(len(log_ams) - 1) if log_ams[i] >= math.log(aep) >= log_ams[i + 1])
            weight = (log_ams[k] - math.log(aep)) / (log_ams[k] - log_ams[k + 1])
            interpolated = ams.mean[row][k] + weight * (ams.mean[row][k + 1] - ams.mean[row][k])

            # Assert
            assert depth == pytest.approx(interpolated, rel=0.02)


def test_the_series_have_separate_cache_entries_and_replay_offline(tmp_path):
    # Arrange
    pds = atlas14.fetch_point_table(34.57, -93.19, series="pds", cache_dir=tmp_path, transport=pds_transport([]))
    ams = atlas14.fetch_point_table(34.57, -93.19, cache_dir=tmp_path, transport=fixture_transport([]))

    # Act
    replay = atlas14.fetch_point_table(34.57, -93.19, series="pds", cache_dir=tmp_path, offline=True)

    # Assert
    assert pds.fingerprint != ams.fingerprint
    assert atlas14.is_cached(34.57, -93.19, series="pds", cache_dir=tmp_path)
    assert replay.mean == pds.mean and replay.aeps == pds.aeps and replay.recurrence_intervals == (
        pds.recurrence_intervals)
    assert ams.recurrence_intervals == ()


def test_a_payload_of_the_other_series_is_refused(tmp_path):
    # Arrange: a server answering a PDS request with the AMS payload.
    calls: list[str] = []

    # Act / Assert
    with pytest.raises(ValueError, match="'Annual maximum' series, not the requested 'Partial duration'"):
        atlas14.fetch_point_table(34.57, -93.19, series="pds", cache_dir=tmp_path,
                                  transport=fixture_transport(calls))
    assert_nothing_cached(tmp_path)


def test_langbein_aep_closed_form_and_guards():
    # Arrange / Act / Assert
    assert atlas14.langbein_aep(1.0) == -math.expm1(-1.0)
    assert atlas14.langbein_aep(1e9) == pytest.approx(1e-9, rel=1e-9)
    for bad in (0.0, -1.0, math.inf, math.nan):
        with pytest.raises(ValueError, match="recurrence_interval"):
            atlas14.langbein_aep(bad)


def test_argument_guards(tmp_path):
    """Out-of-range coordinates and unknown options are rejected."""
    with pytest.raises(ValueError, match="latitude"):
        atlas14.fetch_point_table(91.0, 0.0, cache_dir=tmp_path, offline=True)
    with pytest.raises(ValueError, match="longitude"):
        atlas14.fetch_point_table(0.0, 181.0, cache_dir=tmp_path, offline=True)
    with pytest.raises(ValueError, match="series"):
        atlas14.fetch_point_table(34.0, -93.0, series="annual", cache_dir=tmp_path)
    with pytest.raises(ValueError, match="units"):
        atlas14.fetch_point_table(34.0, -93.0, units="si", cache_dir=tmp_path)


@live
def test_live_point_fetch_shape(tmp_path):
    """A live fetch returns the full 19-duration table with bounds."""
    table = atlas14.fetch_point_table(34.57, -93.19, cache_dir=tmp_path)
    assert len(table.durations_hours) == 19
    assert len(table.aeps) >= 9
    assert all(u >= m >= low for row_u, row_m, row_l in zip(table.upper, table.mean, table.lower)
               for u, m, low in zip(row_u, row_m, row_l))


def test_recorded_fixture_payloads_are_protected_from_line_ending_conversion():
    # Regression: each recorded payload is pinned by SHA-256 in
    # its manifest. Without a -text rule a fresh Windows checkout (core.autocrlf=true)
    # writes CRLF payloads, every digest fails, and the offline replays break.
    from pathlib import Path

    repo = Path(__file__).resolve().parents[2]
    if not (repo / ".gitattributes").is_file():
        pytest.skip("no git checkout here (an installed library without the repository)")
    rules = [line.split() for line in (repo / ".gitattributes").read_text(encoding="utf-8").splitlines()
             if line.strip() and not line.lstrip().startswith("#")]
    protected = {rule[0] for rule in rules if "-text" in rule[1:] or "binary" in rule[1:]}
    assert "tests/frequency/fixtures/**" in protected


def test_out_of_coverage_raises_the_typed_error_with_the_point_and_server_text(tmp_path):
    """The coverage error is typed and carries the point and the server's words."""
    from stochastics.frequency import Atlas14CoverageError

    payload = (FIXTURES / "out_of_coverage.csv").read_bytes()

    with pytest.raises(Atlas14CoverageError) as caught:
        atlas14.fetch_point_table(30.0, -140.0, cache_dir=tmp_path, transport=lambda url: payload)

    error = caught.value
    assert isinstance(error, ValueError)
    assert (error.latitude, error.longitude) == (30.0, -140.0)
    assert error.statistic == "mean"
    assert error.server_text == "Error 3.0: Selected location is not within a project area"
    assert str(error) == ("NOAA Atlas 14 has no coverage at (30.0000, -140.0000) [mean]: "
                          "Error 3.0: Selected location is not within a project area")
    assert_nothing_cached(tmp_path)


def test_a_corrupt_cached_payload_raises_the_cache_error_naming_its_folder(tmp_path):
    """A payload whose digest disagrees with its manifest raises Atlas14CacheError."""
    from stochastics.frequency import Atlas14CacheError

    table = atlas14.fetch_point_table(34.57, -93.19, cache_dir=tmp_path, transport=fixture_transport([]))
    point_dir = tmp_path / table.fingerprint
    (point_dir / "mean.csv").write_bytes(b"corrupt")
    with pytest.raises(Atlas14CacheError, match="corrupt") as caught:
        atlas14.fetch_point_table(34.57, -93.19, cache_dir=tmp_path, offline=True)
    assert caught.value.directory == point_dir
    assert isinstance(caught.value, ValueError)


def test_a_cached_payload_that_no_longer_validates_raises_the_cache_error(tmp_path):
    """A payload behind a valid digest that does not parse names its folder too."""
    from stochastics.frequency import Atlas14CacheError

    table = atlas14.fetch_point_table(34.57, -93.19, cache_dir=tmp_path, transport=fixture_transport([]))
    point_dir = tmp_path / table.fingerprint
    broken = b"<html>Internal Server Error</html>"
    (point_dir / "uppr.csv").write_bytes(broken)
    manifest_path = point_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["payloads"]["uppr"] = hashlib.sha256(broken).hexdigest()
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(Atlas14CacheError, match="delete .* and fetch again") as caught:
        atlas14.fetch_point_table(34.57, -93.19, cache_dir=tmp_path, offline=True)
    assert caught.value.directory == point_dir


def test_is_cached_reports_presence_without_fetching(tmp_path):
    """The probe sees a cached point, a missing point, and a different unit system as missing."""
    from stochastics.frequency import is_cached

    assert not is_cached(34.57, -93.19, cache_dir=tmp_path)
    atlas14.fetch_point_table(34.57, -93.19, cache_dir=tmp_path, transport=fixture_transport([]))
    assert is_cached(34.57, -93.19, cache_dir=tmp_path)
    assert is_cached(34.570000001, -93.19, cache_dir=tmp_path)
    assert not is_cached(34.57, -93.19, units="metric", cache_dir=tmp_path)


def test_a_truncated_manifest_raises_the_cache_error_naming_its_folder(tmp_path):
    """An unreadable manifest is an unusable cache entry, typed as such."""
    from stochastics.frequency import Atlas14CacheError

    table = atlas14.fetch_point_table(34.57, -93.19, cache_dir=tmp_path, transport=fixture_transport([]))
    point_dir = tmp_path / table.fingerprint
    manifest_path = point_dir / "manifest.json"
    manifest_path.write_bytes(manifest_path.read_bytes()[:40])
    with pytest.raises(Atlas14CacheError, match="manifest") as caught:
        atlas14.fetch_point_table(34.57, -93.19, cache_dir=tmp_path, offline=True)
    assert caught.value.directory == point_dir
