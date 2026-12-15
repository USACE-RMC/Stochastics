"""Define the decode conventions for AORC precipitation counts and their exact integer units.

AORC stores hourly precipitation as int16 counts ``k`` with the fill value -32767 and the
scale factor 0.10000000149011612, the binary32 value nearest 0.1, which equals
``13421773 * 2**-27`` exactly. This module names the three ways of turning counts into
millimetres and keeps each of them exact under summation:

- ``legacy-float32``: the binary32 value nearest ``k * 0.10000000149011612``. Every such
  value is a whole multiple of 2**-27 mm, namely ``13421773 * k + r(k)`` units with a
  small residual ``r(k)`` tabulated once for all 65,536 counts. Window sums are carried as
  two int32 running sums, of counts and of residuals, fed by int16 per-stamp buffers
  instead of int64 per-stamp units: that halves buffer memory and still reproduces a
  binary64 sum of binary32 decoded values bit for bit.
- ``store-declared``: ``k * 0.10000000149011612`` in binary64. Window sums of counts are
  exact integers, scaled once at read-out.
- ``exact-decimal``: ``k / 10``. Window sums of counts are exact integers, divided once at
  read-out.

Every convention stays integer-exact until one binary64 operation turns a window sum into
millimetres. The module implements Section 2.1, "Decode conventions", and the inch
conversion of Section 2.4, "Units", of the forcing contracts.
"""

from __future__ import annotations

import enum
import functools

import numpy as np

__all__ = [
    "FILL_VALUE",
    "LEGACY_UNIT_EXPONENT",
    "MM_TO_INCH",
    "SCALE_FACTOR",
    "SCALE_FACTOR_NUMERATOR",
    "DecodeConvention",
    "legacy_residuals",
    "window_millimetres",
]

FILL_VALUE = -32767
"""Stored count of a missing value (the store's ``_FillValue`` and ``missing_value``)."""

SCALE_FACTOR = 0.10000000149011612
"""Millimetres per count as declared by the store: the binary32 value nearest 0.1."""

SCALE_FACTOR_NUMERATOR = 13421773
"""Integer numerator of the scale factor: ``SCALE_FACTOR == 13421773 * 2**-27`` exactly."""

LEGACY_UNIT_EXPONENT = 27
"""The ``legacy-float32`` accumulation unit is ``2**-LEGACY_UNIT_EXPONENT`` millimetres."""

MM_TO_INCH = 0.03937007874015748
"""Inches per millimetre, the binary64 value of ``1 / 25.4``."""

_RESIDUAL_BOUND = 1 << 14
_COUNT_OFFSET = 32768


class DecodeConvention(enum.Enum):  # numpydoc ignore=PR01
    """Decode convention for AORC precipitation counts.

    Each member's value is its token in the forcing contracts, so
    ``DecodeConvention("legacy-float32")`` returns that member. ``LEGACY_FLOAT32`` is the
    default for scan products and candidate-table selection columns; ``STORE_DECLARED`` is
    required for stormhub-compatible statistics and catalogs.
    """

    LEGACY_FLOAT32 = "legacy-float32"
    STORE_DECLARED = "store-declared"
    EXACT_DECIMAL = "exact-decimal"

    @classmethod
    def from_token(cls, token: str) -> DecodeConvention:
        """Return the convention named by a contract token.

        Parameters
        ----------
        token : str
            ``"legacy-float32"``, ``"store-declared"``, or ``"exact-decimal"``.

        Returns
        -------
        DecodeConvention
            The matching member.

        Raises
        ------
        ValueError
            If ``token`` names no convention; the message lists the valid tokens.
        """
        for member in cls:
            if member.value == token:
                return member
        raise ValueError(f"Unknown decode convention {token!r}; expected one of {[member.value for member in cls]}.")


@functools.cache
def _residual_table() -> np.ndarray:
    """Build the residual table once, prove its two exactness properties, and return a read-only view of it."""
    counts = np.arange(-_COUNT_OFFSET, _COUNT_OFFSET, dtype=np.int64)
    decoded = (counts.astype(np.float64) * SCALE_FACTOR).astype(np.float32).astype(np.float64)
    units = decoded * 2.0**LEGACY_UNIT_EXPONENT
    if not np.array_equal(units, np.trunc(units)):
        raise RuntimeError("A binary32 decoded count is not a whole multiple of 2**-27 mm.")
    residuals = units.astype(np.int64) - SCALE_FACTOR_NUMERATOR * counts
    if int(np.abs(residuals).max()) > _RESIDUAL_BOUND:
        raise RuntimeError("A legacy-float32 residual exceeds the binary32 rounding bound of 16384 units.")
    residuals[FILL_VALUE + _COUNT_OFFSET] = 0
    table = residuals.astype(np.int16)
    table.flags.writeable = False
    # Return a view: the owning array could be made writeable again, a view of it cannot.
    return table.view()


def legacy_residuals() -> np.ndarray:
    """Return the ``legacy-float32`` residual of every int16 count.

    Entry ``count + 32768`` holds ``r(count) = u(count) - 13421773 * count``, where
    ``u(count)`` is the binary32 value nearest ``count * SCALE_FACTOR`` in 2**-27 mm units.
    The entry for ``FILL_VALUE`` is 0. The first call builds the table and proves that every
    ``u(count)`` is a whole number and every residual lies within 16384 units, the binary32
    rounding bound at these magnitudes; later calls return the same read-only array, a view
    whose ``writeable`` flag cannot be set to True.

    Returns
    -------
    numpy.ndarray
        Read-only int16 array of length 65,536.

    Raises
    ------
    RuntimeError
        If either proof fails, which means the platform's binary64-to-binary32 conversion
        does not round to nearest.
    """
    return _residual_table()


def window_millimetres(count_sums: np.ndarray, residual_sums: np.ndarray | None,
                       convention: DecodeConvention | str, out: np.ndarray | None = None) -> np.ndarray:
    """Convert integer window sums to millimetres under one decode convention.

    ``legacy-float32`` computes ``(int64(count_sums) * 13421773 + residual_sums) * 2**-27``,
    exact while the integer total stays below 2**53 in magnitude, which holds for any window
    of up to 20,000 hours; a longer window's total is exact in int64 and rounds once on the
    conversion to binary64, so its read-out is the correctly rounded total; ``store-declared`` computes ``count_sums * SCALE_FACTOR``; and
    ``exact-decimal`` computes ``count_sums / 10``. Each is a single correctly rounded
    binary64 operation on exact integers.

    Parameters
    ----------
    count_sums : numpy.ndarray
        Integer sums of counts, with missing counts contributing zero.
    residual_sums : numpy.ndarray or None
        Integer sums of ``legacy_residuals()`` entries with the shape of ``count_sums``;
        required for ``legacy-float32`` and ignored by the other conventions.
    convention : DecodeConvention or str
        The convention, or its contract token.
    out : numpy.ndarray, optional
        A float64 array with the shape of ``count_sums`` that receives the result.

    Returns
    -------
    numpy.ndarray
        Millimetres as float64 values with the shape of ``count_sums``; ``out`` when it is given.

    Raises
    ------
    ValueError
        If the convention is unknown, a sum array is not an integer array of the required
        shape, ``residual_sums`` is None for ``legacy-float32``, or ``out`` is not a float64
        array of the required shape.
    """
    if not isinstance(convention, DecodeConvention):
        convention = DecodeConvention.from_token(convention)
    counts = np.asarray(count_sums)
    if counts.dtype.kind not in "iu":
        raise ValueError(f"count_sums must be an integer array; got dtype {counts.dtype}.")
    if out is None:
        out = np.empty(counts.shape, dtype=np.float64)
    elif out.dtype != np.float64 or out.shape != counts.shape:
        raise ValueError(f"out must be a float64 array of shape {counts.shape}; got {out.dtype} {out.shape}.")
    if convention is DecodeConvention.LEGACY_FLOAT32:
        if residual_sums is None:
            raise ValueError("The legacy-float32 convention needs residual_sums.")
        residuals = np.asarray(residual_sums)
        if residuals.dtype.kind not in "iu" or residuals.shape != counts.shape:
            raise ValueError(f"residual_sums must be an integer array of shape {counts.shape}.")
        units = counts.astype(np.int64)
        np.multiply(units, SCALE_FACTOR_NUMERATOR, out=units)
        np.add(units, residuals, out=units)
        np.multiply(units, 2.0**-LEGACY_UNIT_EXPONENT, out=out)
    elif convention is DecodeConvention.STORE_DECLARED:
        np.multiply(counts, SCALE_FACTOR, out=out)
    else:
        np.divide(counts, 10.0, out=out)
    return out
