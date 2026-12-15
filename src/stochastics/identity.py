"""Canonical byte streams and content identities.

Every fingerprint in the package is a SHA-256 over a canonical byte stream, so identical
content produces identical identities on every platform and in every language that
implements the same stream. The catalog, rainfall-measure and event identities arrive with
their modules; this module holds the shared primitives: the incremental little-endian
stream (``CanonicalStream``, matching the ``IncrementalHash`` appenders), .NET
``DateTime`` ticks (``dotnet_ticks``), FNV-1a, canonical JSON and shortest-round-trip text.
"""

from __future__ import annotations

import hashlib
import json
import math
import operator
import struct
from datetime import datetime, timedelta

__all__ = [
    "FNV_OFFSET_BASIS_32",
    "FNV_PRIME_32",
    "TICKS_PER_SECOND",
    "CanonicalStream",
    "canonical_json_bytes",
    "datetime_from_ticks",
    "dotnet_ticks",
    "fnv1a32",
    "format_double",
    "sha256_hex",
]

FNV_OFFSET_BASIS_32: int = 2166136261
"""The FNV-1a 32-bit offset basis."""

FNV_PRIME_32: int = 16777619
"""The FNV-1a 32-bit prime."""

TICKS_PER_SECOND: int = 10_000_000
"""The number of .NET ``DateTime`` ticks (100-nanosecond intervals) in one second."""

_MASK32 = 0xFFFFFFFF
_EPOCH = datetime(1, 1, 1)
_INT32 = struct.Struct("<i")
_INT64 = struct.Struct("<q")
_FLOAT64 = struct.Struct("<d")


class CanonicalStream:
    """An incremental SHA-256 over a canonical little-endian byte stream.

    The appenders match the reference fingerprint helpers (``AppendInt32``,
    ``AppendInt64``, ``AppendDouble``, ``AppendString`` of ``StormCatalog``): integers as
    two's-complement little-endian bytes, doubles as their raw IEEE-754 bits (so negative
    zero, NaN payloads and infinities stay distinct), strings as an int32 UTF-8 byte length
    followed by the bytes, and raw buffers as they are. Length and count prefixes are the
    caller's responsibility; every variable-length part of a canonical stream carries one so
    the encoding is injective.

    Examples
    --------
    >>> stream = CanonicalStream()
    >>> stream.int32(1)
    >>> stream.text("a")
    >>> stream.hexdigest()[:16]
    '1e1a2aaf051e82fe'
    """

    __slots__ = ("_digest",)

    def __init__(self) -> None:
        """Start an empty stream."""
        self._digest = hashlib.sha256()

    def int32(self, value: int) -> None:
        """Append a signed 32-bit integer, little-endian.

        Parameters
        ----------
        value : int
            The value, in ``[-2**31, 2**31)``.

        Raises
        ------
        struct.error
            If ``value`` does not fit in 32 bits.
        """
        self._digest.update(_INT32.pack(value))

    def int64(self, value: int) -> None:
        """Append a signed 64-bit integer, little-endian.

        Parameters
        ----------
        value : int
            The value, in ``[-2**63, 2**63)``.

        Raises
        ------
        struct.error
            If ``value`` does not fit in 64 bits.
        """
        self._digest.update(_INT64.pack(value))

    def float64(self, value: float) -> None:
        """Append the raw IEEE-754 bits of a binary64 value, little-endian.

        Parameters
        ----------
        value : float
            The value; NaN, infinities and negative zero are appended bit for bit.
        """
        self._digest.update(_FLOAT64.pack(value))

    def text(self, value: str) -> None:
        """Append a string as its int32 UTF-8 byte length followed by those bytes.

        Parameters
        ----------
        value : str
            The string.
        """
        data = value.encode("utf-8")
        self.int32(len(data))
        self._digest.update(data)

    def byte(self, value: int) -> None:
        """Append one unsigned byte, for example a presence flag.

        Parameters
        ----------
        value : int
            The byte, in ``[0, 255]``.

        Raises
        ------
        ValueError
            If ``value`` is outside ``[0, 255]``.
        """
        self._digest.update(bytes((value,)))

    def raw(self, data: object) -> None:
        """Append the bytes of a contiguous buffer as they are.

        Parameters
        ----------
        data : bytes-like
            Any object exporting a C-contiguous buffer, for example ``bytes`` or the uint8
            view of a little-endian NumPy array.
        """
        self._digest.update(data)  # type: ignore[arg-type]

    def hexdigest(self) -> str:
        """Return the lower-case hexadecimal SHA-256 of everything appended.

        Returns
        -------
        str
            Sixty-four hexadecimal characters. The stream can keep growing afterwards.
        """
        return self._digest.hexdigest()

    def copy(self) -> CanonicalStream:
        """Return an independent stream holding everything appended so far.

        Returns
        -------
        CanonicalStream
            A copy that can grow separately; appending to either leaves the other unchanged.
        """
        clone = object.__new__(CanonicalStream)
        clone._digest = self._digest.copy()
        return clone


def dotnet_ticks(value: datetime) -> int:
    """Return the .NET ``DateTime.Ticks`` of a naive datetime.

    Ticks count 100-nanosecond intervals since 0001-01-01 00:00:00 on the datetime's own
    clock; no time zone is applied. A Python datetime has microsecond resolution, so the
    result is always a multiple of 10.

    Parameters
    ----------
    value : datetime.datetime
        A naive datetime.

    Returns
    -------
    int
        The tick count.

    Raises
    ------
    TypeError
        If ``value`` is not a ``datetime.datetime``.
    ValueError
        If ``value`` carries time-zone information.

    Examples
    --------
    >>> dotnet_ticks(datetime(2015, 12, 7))
    635850432000000000
    """
    if not isinstance(value, datetime):
        raise TypeError(f"value must be a datetime.datetime; got {value!r}.")
    if value.tzinfo is not None:
        raise ValueError(f"value must be a naive datetime; got {value!r}.")
    delta = value - _EPOCH
    return (delta.days * 86400 + delta.seconds) * TICKS_PER_SECOND + delta.microseconds * 10


_MAX_TICKS = 3155378975999999999  # DateTime.MaxValue.Ticks


def datetime_from_ticks(ticks: int) -> datetime:
    """Return the naive datetime of a .NET ``DateTime.Ticks`` value, the inverse of ``dotnet_ticks``.

    A datetime has microsecond resolution, so the ticks below a microsecond (the last decimal digit) are
    dropped: the result is ``0001-01-01 + ticks // 10`` microseconds.

    Parameters
    ----------
    ticks : int
        A tick count in ``[0, DateTime.MaxValue.Ticks]``; NumPy integers are accepted.

    Returns
    -------
    datetime.datetime
        The naive datetime.

    Raises
    ------
    TypeError
        If ``ticks`` is not an integer, or is a boolean.
    ValueError
        If ``ticks`` lies outside the .NET ``DateTime`` range.

    Examples
    --------
    >>> datetime_from_ticks(635850432000000000)
    datetime.datetime(2015, 12, 7, 0, 0)
    """
    if isinstance(ticks, bool):
        raise TypeError("ticks must be an integer, not a boolean.")
    try:
        count = operator.index(ticks)
    except TypeError:
        raise TypeError(f"ticks must be an integer; got {type(ticks).__name__}.") from None
    if not 0 <= count <= _MAX_TICKS:
        raise ValueError(f"ticks must lie in [0, {_MAX_TICKS}] (the .NET DateTime range); got {count}.")
    return _EPOCH + timedelta(microseconds=count // 10)


def fnv1a32(data: bytes, seed: int = FNV_OFFSET_BASIS_32) -> int:
    """Return the FNV-1a 32-bit hash of ``data``.

    Parameters
    ----------
    data : bytes
        The bytes to hash.
    seed : int, optional
        The starting hash state (default the FNV offset basis).

    Returns
    -------
    int
        The 32-bit hash as a non-negative integer.
    """
    hash_value = seed & _MASK32
    for byte in data:
        hash_value ^= byte
        hash_value = (hash_value * FNV_PRIME_32) & _MASK32
    return hash_value


def sha256_hex(data: bytes) -> str:
    """Return the lower-case hexadecimal SHA-256 digest of ``data``.

    Parameters
    ----------
    data : bytes
        The bytes to digest.

    Returns
    -------
    str
        Sixty-four hexadecimal characters.
    """
    return hashlib.sha256(data).hexdigest()


def canonical_json_bytes(value: object) -> bytes:
    """Return the canonical JSON encoding of a value.

    The encoding is the UTF-8 encoding of
    ``json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)``:
    object keys sorted by Unicode code point, no whitespace between tokens, non-ASCII
    characters unescaped, integers as JSON integers, floats as the shortest decimal text that
    parses back to the same binary64 value, no NaN or infinity, and no trailing newline.
    This is the convention of the forcing contracts (``contracts.md`` section 0).

    Parameters
    ----------
    value : object
        A JSON-compatible value built from dicts with string keys, lists, tuples, strings,
        integers, finite floats, booleans, and None.

    Returns
    -------
    bytes
        The canonical JSON text in UTF-8.

    Raises
    ------
    ValueError
        If the value holds a NaN or an infinite float, or a circular reference.
    TypeError
        If the value holds an object JSON cannot encode.
    """
    text = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)
    return text.encode("utf-8")


def format_double(value: float) -> str:
    """Format a finite binary64 value as its shortest round-trip decimal text.

    ``repr`` yields the shortest text that parses back to the same value. .NET
    writes ``G17`` text instead; the two differ in length, never in value, which is why
    binary fixtures (raw IEEE-754 bytes) are preferred to text wherever bit identity
    matters. Non-finite values are refused so a NaN never enters a contract silently.

    Parameters
    ----------
    value : float
        A finite float.

    Returns
    -------
    str
        The shortest decimal text that round-trips to ``value``.

    Raises
    ------
    ValueError
        If ``value`` is NaN or infinite.
    """
    value = float(value)
    if not math.isfinite(value):
        raise ValueError("format_double requires a finite value.")
    return repr(value)
