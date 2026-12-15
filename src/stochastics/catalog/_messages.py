"""The .NET number and date text of the catalog validation messages (private).

The catalog's ``validate`` messages use .NET text, so the numbers in them follow
the .NET formatting rules (``en-US`` culture, .NET 5 and later) rather than Python's:

- ``dotnet_number`` is ``Double.ToString()`` / ``Single.ToString()``: the shortest round-trip
  digits, in scientific notation (``1E+20``, ``1E-05``, at least two exponent digits) when the
  decimal point would sit more than 17 (double) or 9 (single) digits to the right of the first
  digit or more than three zeros to its left, integral values without a decimal point, ``-0``
  for negative zero, ``NaN``, and ``∞`` for infinity (the culture's symbol);
- ``dotnet_fixed`` is the custom format ``0.###`` (``decimals`` optional digits): the exact value
  is first rounded to 15 significant digits (ties to even), then to ``decimals`` places (ties away
  from zero), trailing zeros dropped, and a negative value that rounds to zero keeps its sign
  (``-0``);
- ``dotnet_date`` is the ``yyyy-MM-dd`` pattern.
"""

from __future__ import annotations

import math
from datetime import datetime
from decimal import ROUND_HALF_EVEN, ROUND_HALF_UP, Context, Decimal

import numpy as np

__all__ = ["dotnet_date", "dotnet_fixed", "dotnet_number"]

_CONTEXT = Context(prec=800, rounding=ROUND_HALF_UP)
"""Wide enough for every binary64 value, so quantizing never overflows the precision."""


def _non_finite(value: float) -> str | None:
    """Return the .NET text of NaN or an infinity, or None for a finite value."""
    if math.isnan(value):
        return "NaN"
    if math.isinf(value):
        return "∞" if value > 0 else "-∞"
    return None


def dotnet_number(value: float, single: bool = False) -> str:
    """Format a value as .NET ``Double.ToString()`` (or ``Single.ToString()`` when ``single``)."""
    special = _non_finite(value)
    if special is not None:
        return special
    sign = "-" if math.copysign(1.0, value) < 0 else ""
    if value == 0.0:
        return sign + "0"
    scalar = np.float32(value) if single else np.float64(value)
    mantissa, exponent = np.format_float_scientific(abs(scalar), unique=True, trim="-").split("e")
    digits = mantissa.replace(".", "")
    position = int(exponent) + 1
    if position > (9 if single else 17) or position < -3:
        text = digits[0] + ("." + digits[1:] if len(digits) > 1 else "")
        power = int(exponent)
        return f"{sign}{text}E{'+' if power >= 0 else '-'}{abs(power):02d}"
    if position <= 0:
        return f"{sign}0.{'0' * -position}{digits}"
    if position >= len(digits):
        return sign + digits + "0" * (position - len(digits))
    return f"{sign}{digits[:position]}.{digits[position:]}"


def dotnet_fixed(value: float, decimals: int) -> str:
    """Format a value as the .NET custom format ``0.###`` with ``decimals`` optional digits."""
    special = _non_finite(value)
    if special is not None:
        return special
    exact = Decimal(value)
    if exact != 0:
        exact = exact.quantize(Decimal(1).scaleb(exact.adjusted() - 14), rounding=ROUND_HALF_EVEN, context=_CONTEXT)
    rounded = exact.quantize(Decimal(1).scaleb(-decimals), rounding=ROUND_HALF_UP, context=_CONTEXT)
    text = format(abs(rounded), "f")
    if "." in text:
        text = text.rstrip("0").rstrip(".")
    negative = math.copysign(1.0, value) < 0
    return ("-" if negative else "") + text


def dotnet_date(value: datetime) -> str:
    """Format a date as the .NET ``yyyy-MM-dd`` pattern, independently of the platform's ``strftime``."""
    return f"{value.year:04d}-{value.month:02d}-{value.day:02d}"
