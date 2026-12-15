"""Read AORC store objects from a private object-storage mirror with signed requests.

``S3ObjectSource`` reads the same yearly ``<year>.zarr`` stores as
``stochastics.gridded.fetch.HttpObjectSource``, from a bucket that needs credentials: an
Amazon bucket or any service that speaks the same protocol (MinIO, Ceph, a regional
mirror). It is that class with every request signed by AWS Signature Version 4, so
``get``, ``list_objects``, the retries and throttle back-off, the error classes, the
budget report, and the resumable fetch of ``StoreFetcher`` behave identically. Signing
uses only ``hmac`` and ``hashlib`` from the standard library, so the source has no
dependency beyond the package and behaves the same on Windows and Linux.

Provenance is the same as the anonymous source's: each object's bytes, its entity tag,
and its modification time go to the chunk cache, whose manifest names the canonical
AORC store and the SHA-256 of the bytes. The cache identity and every inputs fingerprint
therefore depend on the bytes only, never on the mirror that served them. Credentials
never enter a URL, a manifest, a log, an exception, or a ``repr``: they travel only in
the ``Authorization`` and ``X-Amz-Security-Token`` headers of a request, and an error
response body, which can echo the signed request, is discarded after its error code is
read.
"""

from __future__ import annotations

import hashlib
import hmac
import io
import os
import re
import ssl
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

from stochastics._https import InsecureRedirectError
from stochastics._version import __version__
from stochastics.gridded.aorc import object_url
from stochastics.gridded.cache import _year
from stochastics.gridded.fetch import HttpObjectSource, _error_body, _error_code

__all__ = ["S3Credentials", "S3ObjectSource", "S3RequestError"]

_ALGORITHM = "AWS4-HMAC-SHA256"
_EMPTY_SHA256 = hashlib.sha256(b"").hexdigest()
_UNRESERVED = "-_.~"
_BUCKET = re.compile(r"[a-z0-9][a-z0-9.\-]{1,61}[a-z0-9]")
_REGION = re.compile(r"[a-z0-9][a-z0-9\-]*")
_TRUE = frozenset({"1", "true", "yes"})
_FALSE = frozenset({"0", "false", "no"})

_EXPLANATIONS = {
    "SignatureDoesNotMatch": "the request signature does not match; check the secret access key",
    "InvalidAccessKeyId": "the endpoint does not know the access key id",
    "ExpiredToken": "the session token has expired; renew the temporary credentials",
    "TokenRefreshRequired": "the session token has expired; renew the temporary credentials",
    "InvalidToken": "the session token is malformed or does not belong to the access key id",
    "AccessDenied": ("the credentials may not read this bucket; reading needs s3:GetObject and s3:ListBucket, "
                     "and without s3:ListBucket a missing object answers 403 instead of 404"),
    "AllAccessDisabled": "all access to this bucket has been disabled",
    "RequestTimeTooSkewed": "the local clock differs from the endpoint's by more than 15 minutes",
    "NoSuchBucket": "the bucket does not exist at this endpoint",
    "PermanentRedirect": "the bucket is served from another endpoint or region; set the region or endpoint URL",
    "AuthorizationHeaderMalformed": "the region does not match the bucket's region; set the bucket's region",
    "SlowDown": "the endpoint throttled the requests",
}
"""Plain explanations of the error codes the source reports; any other code is reported as it is."""

_EXPIRED_TOKEN_CODES = frozenset({"ExpiredToken", "TokenRefreshRequired"})
"""Error codes after which a credential provider is asked again and the request is sent once more."""


def _quote(text: str, safe: str = "") -> str:
    """Return text percent-encoded as Signature Version 4 requires: unreserved characters stay."""
    return urllib.parse.quote(text, safe=_UNRESERVED + safe)


def _hmac(key: bytes, message: str) -> bytes:
    """Return the HMAC-SHA256 digest of a UTF-8 message."""
    return hmac.new(key, message.encode("utf-8"), hashlib.sha256).digest()


def _signed_headers(method: str, url: str, access_key_id: str, secret_access_key: str, session_token: str,
                    region: str, now: datetime, extra_headers: Mapping[str, str] | None = None) -> dict[str, str]:
    """Return the headers that sign one request with AWS Signature Version 4 for the ``s3`` service.

    The URL's path must already be percent-encoded once per segment, as the request sends it.
    The canonical query string is the URL's query parameters, encoded and sorted by name and
    then value. The payload is empty, so its hash is the SHA-256 of no bytes. The result holds
    ``Host``, ``X-Amz-Date``, ``X-Amz-Content-Sha256``, ``X-Amz-Security-Token`` when a
    session token is given, every extra header, and ``Authorization``.
    """
    parts = urllib.parse.urlsplit(url)
    stamp = now.astimezone(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    headers = {"host": parts.netloc, "x-amz-content-sha256": _EMPTY_SHA256, "x-amz-date": stamp}
    if session_token:
        headers["x-amz-security-token"] = session_token
    for name, value in (extra_headers or {}).items():
        headers[name.lower()] = value
    names = sorted(headers)
    canonical_headers = "".join(f"{name}:{' '.join(str(headers[name]).split())}\n" for name in names)
    query = sorted((_quote(name), _quote(value))
                   for name, value in urllib.parse.parse_qsl(parts.query, keep_blank_values=True))
    canonical_request = "\n".join([method, parts.path or "/", "&".join(f"{name}={value}" for name, value in query),
                                   canonical_headers, ";".join(names), _EMPTY_SHA256])
    scope = f"{stamp[:8]}/{region}/s3/aws4_request"
    string_to_sign = "\n".join([_ALGORITHM, stamp, scope,
                                hashlib.sha256(canonical_request.encode("utf-8")).hexdigest()])
    key = _hmac(("AWS4" + secret_access_key).encode("utf-8"), stamp[:8])
    for part in (region, "s3", "aws4_request"):
        key = _hmac(key, part)
    signature = hmac.new(key, string_to_sign.encode("utf-8"), hashlib.sha256).hexdigest()
    signed = {name.title(): value for name, value in headers.items()}
    signed["Authorization"] = (f"{_ALGORITHM} Credential={access_key_id}/{scope}, "
                               f"SignedHeaders={';'.join(names)}, Signature={signature}")
    return signed


def _credential_text(value: Any, name: str, allow_empty: bool = False) -> str:
    """Return a credential string after checking it, naming only the field in an error."""
    if not isinstance(value, str):
        raise TypeError(f"{name} must be a string.")
    if not value and not allow_empty:
        raise ValueError(f"{name} must not be empty.")
    if any(character.isspace() or not character.isprintable() for character in value):
        raise ValueError(f"{name} must not hold whitespace or control characters.")
    return value


@dataclass(frozen=True)
class S3Credentials:
    """Credentials that sign object-storage requests.

    Every field is kept out of ``repr`` and ``str``, which name only whether a session
    token is present.

    Parameters
    ----------
    access_key_id : str
        Access key id; not empty.
    secret_access_key : str
        Secret access key; not empty.
    session_token : str, default ""
        Session token of temporary credentials, or an empty string.

    Raises
    ------
    TypeError
        If a field is not a string.
    ValueError
        If the key id or secret is empty, or a field holds whitespace or control characters.
    """

    access_key_id: str = field(repr=False)
    secret_access_key: str = field(repr=False)
    session_token: str = field(default="", repr=False)

    def __post_init__(self) -> None:
        _credential_text(self.access_key_id, "access_key_id")
        _credential_text(self.secret_access_key, "secret_access_key")
        _credential_text(self.session_token, "session_token", allow_empty=True)

    def __repr__(self) -> str:
        return f"S3Credentials(<redacted>, session_token={'<redacted>' if self.session_token else 'none'})"

    __str__ = __repr__


class S3RequestError(urllib.error.HTTPError):
    """An error response of an object-storage endpoint, without the response body.

    It is a ``urllib.error.HTTPError``, so code that handles the anonymous source's
    errors handles it unchanged. The message holds the HTTP status, the endpoint's error
    code, a plain explanation, and the bucket and object URL, never a credential.

    Parameters
    ----------
    url : str
        URL of the request, which holds no credential.
    code : int
        HTTP status.
    error_code : str
        The endpoint's error code, such as ``"SignatureDoesNotMatch"``, or an empty string.
    explanation : str
        Plain explanation of the error.
    headers : email.message.Message or None
        Response headers, which hold no credential.
    """

    def __init__(self, url: str, code: int, error_code: str, explanation: str, headers: Any) -> None:
        label = error_code or "HTTP error"
        super().__init__(url, code, f"{label}: {explanation}" if explanation else label, headers, None)
        self.error_code = error_code

    def __str__(self) -> str:
        return f"HTTP Error {self.code}: {self.msg} ({self.filename})"

    def __reduce__(self) -> tuple[Any, ...]:
        return (_rebuild_error, (self.filename, self.code, self.error_code, self.msg))


def _rebuild_error(url: str, code: int, error_code: str, message: str) -> S3RequestError:
    """Rebuild a pickled ``S3RequestError`` without its headers."""
    error = S3RequestError(url, code, error_code, "", None)
    error.msg = message
    return error


class _RefuseRedirects(urllib.request.HTTPRedirectHandler):
    """Refuse every redirect: a signed request is valid for its own host and path only."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):  # noqa: D102 - standard handler hook
        return None


class S3ObjectSource(HttpObjectSource):
    """Read the yearly AORC stores from a credentialed object-storage bucket.

    The bucket holds ``<prefix>/<year>.zarr/<key>`` objects. Requests address the bucket
    either path-style (``<endpoint>/<bucket>/<prefix>/...``) or virtual-hosted
    (``https://<bucket>.<endpoint host>/<prefix>/...``); without an endpoint URL the
    endpoint is ``https://s3.<region>.amazonaws.com``. Every request attempt is signed
    afresh with AWS Signature Version 4 and the current credentials, so a credential
    provider that renews temporary credentials is consulted on each attempt and a retry
    never reuses an expired signature. An answer that the session token has expired
    (``ExpiredToken``, ``TokenRefreshRequired``) is not retried like a server error, but with
    a provider the request is sent once more, signed with the credentials the provider then
    returns. Redirects are refused, since a signature is valid
    for one host and path only.

    Retries, throttle back-off, ``Retry-After``, jitter, the treatment of HTTP 404, the
    listing pages, and the error classes are those of ``HttpObjectSource``. Error
    responses are reported as ``S3RequestError``, a ``urllib.error.HTTPError`` whose
    message holds the endpoint's error code and a plain explanation and never the
    response body, which can echo the signed request. As for the anonymous source, a 404 is
    an absent object only when its error code is ``NoSuchKey``; ``NoSuchBucket`` or any
    other 404 raises at once, so a misnamed bucket never records chunks as absent.

    Parameters
    ----------
    bucket : str
        Bucket name: 3 to 63 lower-case letters, digits, dots, and hyphens.
    credentials : S3Credentials or callable
        The credentials, or a callable with no arguments that returns the current
        ``S3Credentials``, such as an adapter over a cloud credential provider for an
        instance or task role.
    prefix : str, default ""
        Key prefix that holds the ``<year>.zarr`` stores, without leading or trailing
        slashes; empty for the bucket root.
    region : str, default "us-east-1"
        Signing region.
    endpoint_url : str or None, optional
        Endpoint root such as ``"https://minio.example.org:9000"``, without a path,
        query, or user information. None, the default, uses the regional Amazon endpoint.
    path_style : bool or None, optional
        True for path-style requests, False for virtual-hosted requests. None, the
        default, uses path-style with an endpoint URL or a bucket name holding a dot, and
        virtual-hosted otherwise.
    allow_http : bool, default False
        Allow a plain ``http`` endpoint URL, for a local emulator or an in-cluster
        service. The secret never crosses the network, but the access key id and a session
        token do, in plain text, so the default refuses it.
    ssl_context : ssl.SSLContext or None, optional
        TLS context for an endpoint whose certificate a private authority issued. None,
        the default, verifies against the system's trusted authorities.
    timeout : float, default 60.0
        Socket timeout per request, in seconds; positive.
    retries : int, default 5
        Retries after the first attempt; not negative.
    backoff_seconds : float, default 1.0
        Delay before the first retry, in seconds; not negative.
    user_agent : str, optional
        ``User-Agent`` request header. The default names this package and its version.
    max_retry_after_seconds : float, default 60.0
        Longest ``Retry-After`` delay honored, in seconds; not negative.
    sleep : callable or None, optional
        Called as ``sleep(seconds)`` before each retry. None, the default, uses
        ``time.sleep``.
    random_fraction : callable or None, optional
        Called with no arguments before each retry after HTTP 429 or 503; returns the
        jitter fraction in [0, 1), as ``HttpObjectSource`` defines it. None, the default,
        uses ``random.random``.

    Raises
    ------
    TypeError
        If ``credentials`` is neither ``S3Credentials`` nor callable.
    ValueError
        If the bucket, prefix, region, or endpoint URL is malformed, or a retry setting is
        invalid.
    stochastics._https.InsecureRedirectError
        If the endpoint URL is ``http`` and ``allow_http`` is False. It is a ``ValueError``.
    """

    def __init__(self, bucket: str, credentials: S3Credentials | Callable[[], S3Credentials], *, prefix: str = "",
                 region: str = "us-east-1", endpoint_url: str | None = None, path_style: bool | None = None,
                 allow_http: bool = False, ssl_context: ssl.SSLContext | None = None, timeout: float = 60.0,
                 retries: int = 5, backoff_seconds: float = 1.0, user_agent: str = f"stochastics/{__version__}",
                 max_retry_after_seconds: float = 60.0, sleep: Callable[[float], None] | None = None,
                 random_fraction: Callable[[], float] | None = None) -> None:
        if not isinstance(bucket, str) or not _BUCKET.fullmatch(bucket) or ".." in bucket:
            raise ValueError(f"The bucket name must be 3 to 63 lower-case letters, digits, dots, and hyphens; "
                             f"got {bucket!r}.")
        if not (isinstance(credentials, S3Credentials) or callable(credentials)):
            raise TypeError("credentials must be S3Credentials or a callable that returns them.")
        if not isinstance(prefix, str):
            raise TypeError("prefix must be a string.")
        segments = [segment for segment in prefix.strip("/").split("/") if segment] if prefix.strip("/") else []
        if any(segment in (".", "..") or "\\" in segment for segment in segments) or "//" in prefix.strip("/"):
            raise ValueError(f"The prefix must be slash-separated key segments; got {prefix!r}.")
        if not isinstance(region, str) or not _REGION.fullmatch(region):
            raise ValueError(f"The region must be lower-case letters, digits, and hyphens; got {region!r}.")
        if endpoint_url is None:
            scheme, host = "https", f"s3.{region}.amazonaws.com"
        else:
            parts = urllib.parse.urlsplit(endpoint_url)
            if parts.scheme.lower() not in ("https", "http") or not parts.hostname:
                raise ValueError("The endpoint URL must be an https URL with a host.")
            if parts.username is not None or parts.password is not None:
                raise ValueError("The endpoint URL must not hold user information; pass credentials separately.")
            if parts.path.strip("/") or parts.query or parts.fragment:
                raise ValueError("The endpoint URL must not hold a path, query, or fragment.")
            scheme, host = parts.scheme.lower(), parts.netloc.lower()
            if scheme == "http" and not allow_http:
                raise InsecureRedirectError(f"refusing the endpoint http://{host}: signed requests require https "
                                            "unless allow_http is True")
        if path_style is None:
            path_style = endpoint_url is not None or "." in bucket
        encoded_prefix = "".join(f"/{_quote(segment)}" for segment in segments)
        if path_style:
            self._bucket_root = f"{scheme}://{host}/{bucket}"
        else:
            self._bucket_root = f"{scheme}://{bucket}.{host}"
        super().__init__(self._bucket_root + encoded_prefix, timeout=timeout, retries=retries,
                         backoff_seconds=backoff_seconds, user_agent=user_agent,
                         max_retry_after_seconds=max_retry_after_seconds, sleep=sleep,
                         random_fraction=random_fraction)
        self._bucket = bucket
        self._prefix = "/".join(segments)
        self._region = region
        self._endpoint = f"{scheme}://{host}"
        self._path_style = bool(path_style)
        self._credentials = credentials
        handlers: list[Any] = [_RefuseRedirects()]
        if ssl_context is not None:
            handlers.append(urllib.request.HTTPSHandler(context=ssl_context))
        self._opener = urllib.request.build_opener(*handlers)

    @classmethod
    def from_environment(cls, environment: Mapping[str, str] | None = None, **settings: Any) -> S3ObjectSource:
        """Return the source that environment variables describe.

        The names are those stormhub reads, each falling back to the name under which a
        cloud-compute credential profile called ``AORC`` arrives:

        - access key id: ``AORC_S3_KEY``, else ``AORC_AWS_ACCESS_KEY_ID``;
        - secret access key: ``AORC_S3_SECRET``, else ``AORC_AWS_SECRET_ACCESS_KEY``;
        - session token (optional): ``AORC_S3_SESSION_TOKEN``, else ``AORC_AWS_SESSION_TOKEN``;
        - region (default ``us-east-1``): ``AORC_S3_REGION``, else ``AORC_AWS_DEFAULT_REGION``;
        - endpoint URL (optional): ``AORC_S3_ENDPOINT``, else ``AORC_AWS_ENDPOINT``;
        - bucket and prefix: ``AORC_S3_BASE_URL`` as ``s3://<bucket>[/<prefix>]``, else the
          bucket ``AORC_AWS_S3_BUCKET`` with the prefix ``AORC_S3_PREFIX``;
        - path-style addressing (optional): ``AORC_S3_PATH_STYLE``, ``true`` or ``false``;
        - a plain ``http`` endpoint (optional, for a local emulator or an in-cluster
          service): ``AORC_S3_ALLOW_HTTP``, ``true`` or ``false`` (the default).

        The credentials are read once, when the source is built.

        Parameters
        ----------
        environment : collections.abc.Mapping or None, optional
            The variables. None, the default, reads ``os.environ``.
        **settings
            Further keyword arguments of ``S3ObjectSource``, such as ``retries`` or
            ``allow_http``.

        Returns
        -------
        S3ObjectSource
            The source.

        Raises
        ------
        ValueError
            If a required variable is missing or a value is malformed. The message names
            the variable, never its value.
        """
        values = os.environ if environment is None else environment

        def first(*names: str) -> str:
            return next((values[name] for name in names if values.get(name)), "")

        key = first("AORC_S3_KEY", "AORC_AWS_ACCESS_KEY_ID")
        secret = first("AORC_S3_SECRET", "AORC_AWS_SECRET_ACCESS_KEY")
        if not key:
            raise ValueError("Set AORC_S3_KEY or AORC_AWS_ACCESS_KEY_ID to read a credentialed AORC mirror.")
        if not secret:
            raise ValueError("Set AORC_S3_SECRET or AORC_AWS_SECRET_ACCESS_KEY to read a credentialed AORC mirror.")
        try:
            credentials = S3Credentials(key, secret, first("AORC_S3_SESSION_TOKEN", "AORC_AWS_SESSION_TOKEN"))
        except ValueError as error:
            raise ValueError(f"The AORC mirror credentials are malformed: {error}") from None
        base_url = first("AORC_S3_BASE_URL")
        if base_url:
            parts = urllib.parse.urlsplit(base_url)
            if parts.scheme != "s3" or not parts.netloc or parts.query or parts.fragment:
                raise ValueError("AORC_S3_BASE_URL must be s3://<bucket> or s3://<bucket>/<prefix>.")
            bucket, prefix = parts.netloc, parts.path.strip("/")
        else:
            bucket = first("AORC_AWS_S3_BUCKET").strip("/")
            if not bucket:
                raise ValueError("Set AORC_S3_BASE_URL or AORC_AWS_S3_BUCKET to name the AORC mirror bucket.")
            prefix = first("AORC_S3_PREFIX").strip("/")
        for name, setting in (("AORC_S3_PATH_STYLE", "path_style"), ("AORC_S3_ALLOW_HTTP", "allow_http")):
            text = first(name).strip().lower()
            if text and text not in _TRUE | _FALSE:
                raise ValueError(f"{name} must be true or false.")
            if text:
                settings.setdefault(setting, text in _TRUE)
        settings.setdefault("region", first("AORC_S3_REGION", "AORC_AWS_DEFAULT_REGION") or "us-east-1")
        settings.setdefault("endpoint_url", first("AORC_S3_ENDPOINT", "AORC_AWS_ENDPOINT") or None)
        return cls(bucket, credentials, prefix=prefix, **settings)

    @property
    def bucket(self) -> str:
        """Bucket name."""
        return self._bucket

    @property
    def prefix(self) -> str:
        """Key prefix that holds the yearly stores, without leading or trailing slashes."""
        return self._prefix

    @property
    def region(self) -> str:
        """Signing region."""
        return self._region

    @property
    def endpoint_url(self) -> str:
        """Endpoint root that requests go to, without a path."""
        return self._endpoint

    @property
    def path_style(self) -> bool:
        """True when requests address the bucket path-style."""
        return self._path_style

    @property
    def source_identity(self) -> str:
        """The mirror as ``s3://<bucket>[/<prefix>]`` with its endpoint, for run reports; it holds no credential."""
        location = f"s3://{self._bucket}/{self._prefix}" if self._prefix else f"s3://{self._bucket}"
        return f"{location} at {self._endpoint} ({self._region})"

    def __repr__(self) -> str:
        return (f"S3ObjectSource(bucket={self._bucket!r}, prefix={self._prefix!r}, region={self._region!r}, "
                f"endpoint_url={self._endpoint!r}, path_style={self._path_style!r}, credentials=<redacted>)")

    def __reduce__(self) -> tuple[Any, ...]:
        raise TypeError("S3ObjectSource holds credentials and is not pickled.")

    def _object_location(self, year: int, key: str) -> str:
        """Return the URL of one store object, each key segment percent-encoded once."""
        object_url(year, key)  # validates the year and key
        return f"{self.base_url}/{_year(year):04d}.zarr/{_quote(key, '/')}"

    def _listing_location(self, query: Mapping[str, str]) -> str:
        """Return the URL of one ListObjectsV2 page of the bucket, its query encoded canonically."""
        text = "&".join(f"{_quote(name)}={_quote(value)}" for name, value in sorted(query.items()))
        return f"{self._bucket_root}/?{text}" if not self._path_style else f"{self._bucket_root}?{text}"

    def _store_prefix(self, year: int) -> str:
        """Return the bucket key prefix of one yearly store, the source prefix included."""
        store = f"{_year(year):04d}.zarr/"
        return f"{self._prefix}/{store}" if self._prefix else store

    def _current_credentials(self) -> S3Credentials:
        """Return the credentials to sign the next attempt with."""
        if isinstance(self._credentials, S3Credentials):
            return self._credentials
        credentials = self._credentials()
        if not isinstance(credentials, S3Credentials):
            raise TypeError("The credential provider must return S3Credentials.")
        return credentials

    def _signed_request(self, url: str) -> urllib.request.Request:
        """Return a GET request signed with the current credentials."""
        credentials = self._current_credentials()
        headers = _signed_headers("GET", url, credentials.access_key_id, credentials.secret_access_key,
                                  credentials.session_token, self._region, datetime.now(timezone.utc))
        request = urllib.request.Request(url, headers={"User-Agent": self._user_agent})
        for name, value in headers.items():
            # Unredirected headers are never copied to another request, whatever a handler does.
            request.add_unredirected_header(name, value)
        return request

    def _open(self, url: str) -> Any:
        """Open one signed GET request attempt, refusing redirects.

        When the endpoint answers that the session token has expired and the credentials come from a
        provider, the provider is asked again and the request is sent once more with what it returns; a
        second expiry is reported as it is. Fixed credentials are never resent.
        """
        try:
            return self._opener.open(self._signed_request(url), timeout=self._timeout)
        except urllib.error.HTTPError as error:
            if error.code not in (400, 403) or isinstance(self._credentials, S3Credentials):
                raise
            try:
                body = _error_body(error)
            finally:
                error.close()
            if _error_code(body) not in _EXPIRED_TOKEN_CODES:
                # The body was read to find the code; hand the same answer on with the body restored.
                raise urllib.error.HTTPError(error.filename or url, error.code, error.msg, error.headers,
                                             io.BytesIO(body)) from None
        return self._opener.open(self._signed_request(url), timeout=self._timeout)

    def _http_error(self, error: urllib.error.HTTPError) -> urllib.error.HTTPError:
        """Return an ``S3RequestError`` without the body; raise at once for a missing bucket."""
        headers = error.headers
        code = _error_code(_error_body(error))
        if error.code == 404 and code == "NoSuchKey":
            return S3RequestError(error.filename or "", 404, code, "the object does not exist", headers)
        explanation = _EXPLANATIONS.get(code, "")
        if error.code == 404 and not explanation:
            explanation = "the endpoint answered 404 without NoSuchKey; check the bucket, prefix, and endpoint URL"
        if 300 <= error.code <= 399:
            region = headers.get("x-amz-bucket-region") if headers is not None else None
            explanation = _EXPLANATIONS["PermanentRedirect"] + (f" (the bucket's region is {region})"
                                                               if region and _REGION.fullmatch(region) else "")
            code = code or "Redirect"
        reported = S3RequestError(error.filename or "", error.code, code,
                                  f"{explanation}; bucket {self._bucket!r} at {self._endpoint}" if explanation
                                  else f"bucket {self._bucket!r} at {self._endpoint}", headers)
        if error.code == 404:
            raise reported from None
        return reported
