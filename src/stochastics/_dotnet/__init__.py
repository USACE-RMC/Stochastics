"""Compatibility helpers for .NET conventions: ``BinaryWriter`` hashes, ``DateTime`` ticks, argument errors.

The observation history, exact rainfall curve, complete-year resamplers, fitted parent and catalog
exposure share their content identities with the reference .NET implementation: each is the lower-case
hexadecimal SHA-256 of a ``BinaryWriter`` stream over a ``MemoryStream`` (UTF-8 strings). ``Write(string)``
is the 7-bit encoded UTF-8 byte count followed by the bytes, ``Write(int)`` four and ``Write(long)`` eight
little-endian bytes, ``Write(double)`` the eight raw little-endian IEEE bytes (negative zero and NaN payloads
kept) and ``Write(bool)`` one byte. ``BinaryHash`` appends those encodings in call order.

``add_hours`` is ``DateTime.AddHours`` on .NET 7 and later (``AddUnits``: the truncated integral hours
times ``TicksPerHour`` plus the truncated product of the fractional part), on .NET ticks; ``year_of`` and
``year_start`` convert between ticks and calendar years; ``format_round_trip`` is the ``"O"`` format of a
``DateTimeKind.Unspecified`` value. ``format_g17`` is ``ToString("G17", CultureInfo.InvariantCulture)`` of a
finite double and ``format_double`` is ``SerializationUtilities.FormatDouble`` (the same text, with ``NaN``,
``Infinity`` and ``-Infinity`` for the non-finite values).

The argument helpers map the .NET argument exceptions onto Python ones
(``ArgumentNullException`` → ``TypeError``, ``ArgumentException`` and ``ArgumentOutOfRangeException`` →
``ValueError``) with the .NET message texts and the Python argument names.

The package holds the other .NET conventions beside these helpers, each in its own module and
imported by path, so importing this package stays light:

- ``netmath``: the .NET ``Math`` edge results over the C runtime's transcendental functions;
- ``introsort``: .NET's ``Array.Sort(keys, items)`` introsort replayed step for step (``sort_pairs``), with the
  readable Python reference ``_intro_sort``;
- ``introsort_kernel``: the numba-compiled replay ``sort_pairs`` runs.
"""

from __future__ import annotations

import hashlib
import math
import struct
from datetime import datetime, timedelta

__all__ = ["ARRIVAL_RATE_SOURCE_NAMES", "DOTNET_NAN", "BinaryHash", "TICKS_PER_HOUR", "MAX_TICKS", "add_hours", "format_double", "format_g17", "format_round_trip", "year_of", "year_start",
           "OUT_OF_RANGE", "out_of_range", "require_not_none", "require_text", "argument_error",
           "is_null_or_white_space"]

ARRIVAL_RATE_SOURCE_NAMES: dict[str, str] = {"record_count": "RecordCount", "calibrated": "Calibrated",
                                             "user_specified": "UserSpecified"}
"""The ``ArrivalRateSource`` member name of each catalog arrival-rate token
(``stochastics.catalog.catalog.ARRIVAL_RATE_SOURCES``, in the same order)."""

DOTNET_NAN = math.copysign(math.nan, -1.0)
""".NET's ``double.NaN`` (the negative quiet NaN ``0xFFF8000000000000``), which saved arrays and hashes keep bit for bit."""

OUT_OF_RANGE = "Specified argument was out of the range of valid values."
"""The default ``ArgumentOutOfRangeException`` message."""


def format_g17(value: float) -> str:
    """Format a double as .NET's ``value.ToString("G17", CultureInfo.InvariantCulture)``.

    Seventeen significant digits, trailing zeros removed, fixed notation for decimal exponents
    from -4 through 16 and otherwise scientific notation with ``E``, a sign and at least two
    exponent digits (``1E+20``, ``1.0000000000000001E-05``); negative zero is ``-0``.

    Parameters
    ----------
    value : float
        A finite double.

    Returns
    -------
    str
        The ``G17`` text.

    Raises
    ------
    ValueError
        If the value is not finite.

    Examples
    --------
    >>> from stochastics._dotnet import format_g17
    >>> format_g17(0.1), format_g17(1e20), format_g17(2.0)
    ('0.10000000000000001', '1E+20', '2')
    """
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"format_g17 requires a finite value; got {value!r}.")
    return format(number, ".17g").replace("e", "E")


def format_double(value: float) -> str:
    """Return ``SerializationUtilities.FormatDouble(value)``: ``G17`` invariant text with the .NET symbols."""
    number = float(value)
    if math.isnan(number):
        return "NaN"
    if math.isinf(number):
        return "Infinity" if number > 0 else "-Infinity"
    return format_g17(number)


def out_of_range(name: str, message: str = OUT_OF_RANGE) -> ValueError:
    """Return the ``ArgumentOutOfRangeException`` of argument ``name``, named first."""
    if message == OUT_OF_RANGE:
        return ValueError(f"{name} is out of the range of valid values.")
    return ValueError(f"{name}: {message}")


def argument_error(message: str, name: str | None = None) -> ValueError:
    """Return the ``ArgumentException`` with ``message``, preceded by the argument's name when given."""
    return ValueError(message if name is None else f"{name}: {message}")


def require_not_none(value: object, name: str) -> object:
    """Return ``value``, refusing ``None`` as ``ArgumentNullException.ThrowIfNull`` refuses null."""
    if value is None:
        raise TypeError(f"{name} must not be None.")
    return value


_DOTNET_WHITESPACE = frozenset(chr(code) for code in (*range(0x09, 0x0E), 0x20, 0x85, 0xA0, 0x1680,
                                                      *range(0x2000, 0x200B), 0x2028, 0x2029, 0x202F, 0x205F,
                                                      0x3000))
"""The characters .NET's ``char.IsWhiteSpace`` accepts (the Unicode White_Space property); Python's ``str.isspace``
also accepts the separators U+001C to U+001F, which .NET does not."""


def is_null_or_white_space(value: str) -> bool:
    """Return ``string.IsNullOrWhiteSpace(value)`` for a string (empty or .NET whitespace only)."""
    return all(character in _DOTNET_WHITESPACE for character in value)


def require_text(value: object, name: str) -> str:
    """Return ``value``, refusing what ``ArgumentException.ThrowIfNullOrWhiteSpace`` refuses."""
    if value is None:
        raise TypeError(f"{name} must not be None.")
    if not isinstance(value, str):
        raise TypeError(f"{name} must be a str; got {type(value).__name__}.")
    if is_null_or_white_space(value):
        raise ValueError(f"{name} cannot be an empty string or composed entirely of whitespace.")
    return value

TICKS_PER_HOUR = 36_000_000_000
"""``TimeSpan.TicksPerHour``."""

MAX_TICKS = 3_155_378_975_999_999_999
"""``DateTime.MaxValue.Ticks`` (9999-12-31 23:59:59.9999999)."""

_MAX_HOURS = MAX_TICKS // TICKS_PER_HOUR
_EPOCH = datetime(1, 1, 1)
_INT32 = struct.Struct("<i")
_INT64 = struct.Struct("<q")
_FLOAT64 = struct.Struct("<d")


class BinaryHash:
    """An incremental SHA-256 over the bytes a .NET ``BinaryWriter`` writes (UTF-8 strings)."""

    __slots__ = ("_digest",)

    def __init__(self) -> None:
        self._digest = hashlib.sha256()

    def string(self, value: str) -> BinaryHash:
        """Append ``Write(string)``: the 7-bit encoded UTF-8 byte count, then the bytes."""
        payload = value.encode("utf-8")
        count = len(payload)
        prefix = bytearray()
        while count >= 0x80:
            prefix.append((count & 0x7F) | 0x80)
            count >>= 7
        prefix.append(count)
        self._digest.update(bytes(prefix))
        self._digest.update(payload)
        return self

    def int32(self, value: int) -> BinaryHash:
        """Append ``Write(int)``: four little-endian bytes."""
        self._digest.update(_INT32.pack(int(value)))
        return self

    def int64(self, value: int) -> BinaryHash:
        """Append ``Write(long)``: eight little-endian bytes."""
        self._digest.update(_INT64.pack(int(value)))
        return self

    def double(self, value: float) -> BinaryHash:
        """Append ``Write(double)``: the eight raw little-endian IEEE bytes."""
        self._digest.update(_FLOAT64.pack(float(value)))
        return self

    def boolean(self, value: bool) -> BinaryHash:
        """Append ``Write(bool)``: one byte, 1 or 0."""
        self._digest.update(b"\x01" if value else b"\x00")
        return self

    def hexdigest(self) -> str:
        """Return the lower-case hexadecimal SHA-256 of the bytes appended (``Convert.ToHexStringLower``)."""
        return self._digest.hexdigest()


def add_hours(ticks: int, hours: float) -> int:
    """Return the ticks of ``new DateTime(ticks).AddHours(hours)`` (.NET 7 and later).

    Raises
    ------
    ValueError
        Where .NET throws ``ArgumentOutOfRangeException``: the hours or the result outside the
        ``DateTime`` range; and for NaN hours, which .NET 10 does not refuse (it returns the date
        unchanged) but which is refused here so that a NaN duration never passes as zero.
    """
    if not abs(hours) <= _MAX_HOURS:
        raise ValueError("value: Value to add was out of range.")
    integral = math.trunc(hours)
    result = ticks + int(integral) * TICKS_PER_HOUR + int((hours - integral) * TICKS_PER_HOUR)
    if not 0 <= result <= MAX_TICKS:
        raise ValueError("value: The added or subtracted value results in an un-representable DateTime.")
    return result


def _datetime(ticks: int) -> datetime:
    """Return the naive datetime of ``ticks`` (floored to the microsecond)."""
    return _EPOCH + timedelta(microseconds=ticks // 10)


def year_of(ticks: int) -> int:
    """Return ``new DateTime(ticks).Year``."""
    return _datetime(ticks).year


def year_start(year: int) -> int:
    """Return the ticks of ``new DateTime(year, 1, 1)``.

    Raises
    ------
    ValueError
        For a year outside 1 to 9999 (``ArgumentOutOfRangeException`` in .NET).
    """
    if not 1 <= year <= 9999:
        raise ValueError("Year, Month, and Day parameters describe an un-representable DateTime.")
    delta = datetime(year, 1, 1) - _EPOCH
    return delta.days * 86_400 * 10_000_000


def format_round_trip(ticks: int) -> str:
    """Return ``new DateTime(ticks).ToString("O")`` for an unspecified-kind value (seven fraction digits)."""
    v = _datetime(ticks)
    return (f"{v.year:04d}-{v.month:02d}-{v.day:02d}T{v.hour:02d}:{v.minute:02d}:{v.second:02d}"
            f".{ticks % 10_000_000:07d}")
