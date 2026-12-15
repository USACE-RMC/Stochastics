"""The HTTPS-only opener: redirects stay on HTTPS and credentials never follow a redirect to another host."""

from __future__ import annotations

import urllib.request

import pytest

from stochastics import _https
from stochastics.records import _common

CREDENTIALS = {"Authorization": "Bearer SECRET", "X-Api-Key": "SECRET", "Cookie": "session=SECRET",
               "Proxy-Authorization": "Basic SECRET"}


def _redirect(source: str, target: str) -> urllib.request.Request:
    request = urllib.request.Request(source, headers={"User-Agent": "agent", **CREDENTIALS})
    new = _https.HttpsOnlyRedirectHandler().redirect_request(request, None, 302, "Found", {}, target)
    assert new is not None
    return new


@pytest.mark.parametrize("target", ["https://evil.example.org/collect", "https://api.example.gov:8443/x",
                                    "https://sub.api.example.gov/x"])
def test_redirect_to_another_host_drops_credential_headers(target: str) -> None:
    # Act
    new = _redirect("https://api.example.gov/x", target)

    # Assert: no credential travels to the other host; other headers do.
    assert all(new.get_header(name.capitalize()) is None for name in CREDENTIALS)
    assert new.get_header("User-agent") == "agent"


def test_redirect_on_the_same_host_keeps_credential_headers() -> None:
    # Act: the host compares without case and with the default port.
    new = _redirect("https://api.example.gov/x", "https://API.example.gov:443/y")

    # Assert
    assert all(new.get_header(name.capitalize()) == value for name, value in CREDENTIALS.items())


def test_fetch_bytes_credentials_follow_a_same_host_redirect_only(monkeypatch: pytest.MonkeyPatch) -> None:
    # Arrange
    seen = []

    class _Response:
        def read(self) -> bytes:
            return b"payload"

        def __enter__(self) -> _Response:
            return self

        def __exit__(self, *exc: object) -> None:
            return None

    monkeypatch.setattr(_common, "open_https", lambda request, timeout: seen.append(request) or _Response())

    # Act
    _common.fetch_bytes("https://api.example.gov/x", 5.0, headers={"X-Api-Key": "SECRET", "Accept": "text/csv"})
    handler = _https.HttpsOnlyRedirectHandler()
    same = handler.redirect_request(seen[0], None, 302, "Found", {}, "https://api.example.gov/y")
    other = handler.redirect_request(seen[0], None, 302, "Found", {}, "https://elsewhere.example.org/y")

    # Assert: the key is an ordinary header, kept on the same host and port and dropped anywhere else.
    assert seen[0].get_header("X-api-key") == "SECRET" and seen[0].headers["Accept"] == "text/csv"
    assert same.get_header("X-api-key") == "SECRET"
    assert other.get_header("X-api-key") is None and other.get_header("Accept") == "text/csv"


@pytest.mark.parametrize("url", ["http://example.gov/data", "ftp://example.gov/data", "file:///data"])
def test_non_https_initial_requests_never_reach_the_opener(url, monkeypatch):
    from urllib.request import Request

    def forbidden(*args, **kwargs):
        pytest.fail("insecure request reached the transport")

    monkeypatch.setattr(_https._OPENER, "open", forbidden)
    with pytest.raises(_https.InsecureRedirectError):
        _https.open_https(Request(url), 1.0)


def test_https_downgrade_closes_the_redirect_response():
    import io
    from urllib.request import Request

    response = io.BytesIO(b"untrusted redirect body")
    with pytest.raises(_https.InsecureRedirectError):
        _https.HttpsOnlyRedirectHandler().redirect_request(
            Request("https://example.gov/start"), response, 302, "Found", {}, "http://example.gov/end")
    assert response.closed
