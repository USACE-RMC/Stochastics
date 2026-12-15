"""HTTPS-only transfers that refuse redirects leaving HTTPS.

The standard-library opener follows an HTTPS to HTTP redirect without complaint,
so content that arrived in plaintext would be recorded under the HTTPS request
as its provenance. Every provider transfer opens through :func:`open_https`,
whose redirect handler follows a redirect only when its target stays on HTTPS,
and drops the credential headers (``CREDENTIAL_HEADERS``) when the redirect
leaves the host, so a key or token never reaches a host it was not meant for.
"""

from __future__ import annotations

import urllib.parse
import urllib.request

__all__ = ["CREDENTIAL_HEADERS", "HttpsOnlyRedirectHandler", "InsecureRedirectError", "open_https"]

CREDENTIAL_HEADERS = frozenset({"authorization", "x-api-key", "cookie", "proxy-authorization"})
"""The lower-case names of the headers that carry credentials and never follow a redirect to another host."""


def _host(url: str) -> tuple[str, int]:
    """Return the host and port of an HTTPS URL, lower case and with the default port filled in."""
    parts = urllib.parse.urlsplit(url)
    return ((parts.hostname or "").lower(), parts.port or 443)


class InsecureRedirectError(ValueError):
    """Report a request or redirect whose URL is not HTTPS."""


class HttpsOnlyRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Follow redirects only when the target URL stays on HTTPS; drop credentials on a change of host."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        """Return the redirected request, refusing any target that leaves HTTPS.

        The standard handler copies every ordinary header to the redirected request. When the target's host
        or port differs from the request's, the headers named in ``CREDENTIAL_HEADERS`` are removed from it.

        Parameters
        ----------
        req : urllib.request.Request
            The request that was redirected.
        fp : file-like or None
            The redirect response body, closed when the redirect is refused.
        code : int
            The redirect status code.
        msg : str
            The redirect status message.
        headers : Mapping
            The redirect response headers.
        newurl : str
            The absolute redirect target.

        Returns
        -------
        urllib.request.Request or None
            The request for the redirect target, as the standard handler builds it.

        Raises
        ------
        InsecureRedirectError
            When the redirect target is not an HTTPS URL.
        """
        if urllib.parse.urlsplit(newurl).scheme.lower() != "https":
            if fp is not None:
                fp.close()
            raise InsecureRedirectError(f"refusing the redirect from {req.full_url} to {newurl}: "
                                        "transfers must stay on HTTPS")
        new = super().redirect_request(req, fp, code, msg, headers, newurl)
        if new is not None and _host(newurl) != _host(req.full_url):
            for name in [name for name in new.headers if name.lower() in CREDENTIAL_HEADERS]:
                del new.headers[name]
        return new


_OPENER = urllib.request.build_opener(HttpsOnlyRedirectHandler())
"""Opener whose redirect handler refuses targets that leave HTTPS."""


def open_https(request: urllib.request.Request, timeout: float):
    """Open an HTTPS request whose redirects must stay on HTTPS.

    Parameters
    ----------
    request : urllib.request.Request
        The HTTPS request to open.
    timeout : float
        Per-request timeout in seconds.

    Returns
    -------
    http.client.HTTPResponse
        The open response; use it as a context manager to close it.

    Raises
    ------
    InsecureRedirectError
        When the request URL, or any redirect target, is not HTTPS.
    urllib.error.URLError
        When the transfer fails, including HTTP error statuses.
    """
    if urllib.parse.urlsplit(request.full_url).scheme.lower() != "https":
        raise InsecureRedirectError(f"refusing {request.full_url}: transfers require HTTPS URLs")
    return _OPENER.open(request, timeout=timeout)
