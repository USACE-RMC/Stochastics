"""Tests for the decode conventions: exhaustive residual proofs and exact read-out."""

from __future__ import annotations

from fractions import Fraction

import numpy as np
import pytest

from stochastics.gridded.conventions import (
    FILL_VALUE,
    LEGACY_UNIT_EXPONENT,
    MM_TO_INCH,
    SCALE_FACTOR,
    SCALE_FACTOR_NUMERATOR,
    DecodeConvention,
    legacy_residuals,
    window_millimetres,
)


def _binary32_units(count: int) -> int:
    """Return the binary32 value nearest ``count * SCALE_FACTOR`` in 2**-27 mm units, in integers.

    The exact product is ``n = count * 13421773`` units. At a magnitude of ``b``
    significant bits the binary32 spacing is ``2**(b - 24)`` units, and ties round to the
    even multiple of the spacing.
    """
    exact = count * SCALE_FACTOR_NUMERATOR
    magnitude = abs(exact)
    shift = magnitude.bit_length() - 24
    if shift <= 0:
        return exact
    spacing = 1 << shift
    quotient, remainder = divmod(magnitude, spacing)
    if remainder > spacing // 2 or (remainder == spacing // 2 and quotient % 2 == 1):
        quotient += 1
    return quotient * spacing if exact >= 0 else -(quotient * spacing)


def test_scale_factor_constants_are_exact() -> None:
    """The scale factor is 13421773 * 2**-27, the binary32 value of 0.1; inches use 1 / 25.4."""
    assert SCALE_FACTOR == SCALE_FACTOR_NUMERATOR * 2.0**-LEGACY_UNIT_EXPONENT
    assert Fraction(SCALE_FACTOR) == Fraction(SCALE_FACTOR_NUMERATOR, 2**LEGACY_UNIT_EXPONENT)
    assert SCALE_FACTOR == float(np.float32(0.1))
    assert MM_TO_INCH == 1.0 / 25.4
    assert FILL_VALUE == -32767


def test_tokens_round_trip() -> None:
    """Every member round-trips through its contract token."""
    assert [member.value for member in DecodeConvention] == ["legacy-float32", "store-declared", "exact-decimal"]
    for member in DecodeConvention:
        assert DecodeConvention.from_token(member.value) is member
    with pytest.raises(ValueError, match="legacy-float32"):
        DecodeConvention.from_token("float32")


def test_residual_table_matches_exact_binary32_rounding_for_every_count() -> None:
    """All 65,536 residuals equal an integer-only derivation of binary32 rounding."""
    table = legacy_residuals()
    assert table.dtype == np.int16 and table.shape == (65536,)
    expected = np.array([_binary32_units(count) - SCALE_FACTOR_NUMERATOR * count
                         for count in range(-32768, 32768)], dtype=np.int64)
    expected[FILL_VALUE + 32768] = 0
    assert np.array_equal(table.astype(np.int64), expected)
    assert int(np.abs(expected).max()) == 15564


def test_residual_table_reproduces_the_float32_decoding_path() -> None:
    """Counts decoded in binary64, cast to binary32, and widened equal the integer units."""
    counts = np.arange(-32768, 32768, dtype=np.int64)
    decoded = (counts.astype(np.float64) * SCALE_FACTOR).astype(np.float32).astype(np.float64)
    units = SCALE_FACTOR_NUMERATOR * counts + legacy_residuals().astype(np.int64)
    valid = counts != FILL_VALUE
    assert np.array_equal(decoded[valid], units[valid] * 2.0**-LEGACY_UNIT_EXPONENT)


def test_residual_table_is_shared_and_read_only() -> None:
    """The table is computed once and cannot be modified."""
    table = legacy_residuals()
    assert legacy_residuals() is table
    assert not table.flags.writeable
    with pytest.raises(ValueError):
        table[0] = 1
    with pytest.raises(ValueError):
        table.flags.writeable = True


def test_float32_sums_equal_legacy_integer_sums_bitwise() -> None:
    """A binary64 sum of binary32 decoded values equals the legacy read-out of the integer sums."""
    rng = np.random.default_rng(20260912)
    counts = rng.integers(-32768, 32768, size=(72, 6, 7)).astype(np.int16)
    counts[counts == FILL_VALUE] = 0
    counts[0, 0, 0], counts[1, 0, 0] = 32767, -32768
    direct = (counts.astype(np.float64) * SCALE_FACTOR).astype(np.float32).astype(np.float64).sum(axis=0)
    count_sums = counts.astype(np.int32).sum(axis=0, dtype=np.int32)
    residual_sums = legacy_residuals()[counts.astype(np.int64) + 32768].astype(np.int32).sum(axis=0, dtype=np.int32)
    got = window_millimetres(count_sums, residual_sums, DecodeConvention.LEGACY_FLOAT32)
    assert np.array_equal(got.view(np.uint64), direct.view(np.uint64))


def test_window_millimetres_equal_exact_rational_values() -> None:
    """Each convention's read-out is the correctly rounded value of its exact rational sum."""
    rng = np.random.default_rng(20260913)
    count_sums = rng.integers(-72 * 32768, 72 * 32767 + 1, size=200).astype(np.int32)
    residual_sums = rng.integers(-72 * 16384, 72 * 16384 + 1, size=200).astype(np.int32)
    count_sums[:3] = [0, 72 * 32767, -72 * 32768]
    residual_sums[:3] = [0, 72 * 16384, -72 * 16384]
    legacy = window_millimetres(count_sums, residual_sums, DecodeConvention.LEGACY_FLOAT32)
    store = window_millimetres(count_sums, None, DecodeConvention.STORE_DECLARED)
    exact = window_millimetres(count_sums, None, "exact-decimal")
    for index, (count, residual) in enumerate(zip(count_sums.tolist(), residual_sums.tolist())):
        assert legacy[index] == float(Fraction(count * SCALE_FACTOR_NUMERATOR + residual, 2**LEGACY_UNIT_EXPONENT))
        assert store[index] == float(Fraction(count) * Fraction(SCALE_FACTOR))
        assert exact[index] == float(Fraction(count, 10))


def test_window_millimetres_validation_and_out() -> None:
    """Bad inputs raise ValueError and a supplied output array is filled and returned."""
    counts = np.array([[1, 2], [3, 4]], dtype=np.int32)
    residuals = np.zeros((2, 2), dtype=np.int32)
    with pytest.raises(ValueError, match="residual"):
        window_millimetres(counts, None, DecodeConvention.LEGACY_FLOAT32)
    with pytest.raises(ValueError):
        window_millimetres(counts, residuals[:1], DecodeConvention.LEGACY_FLOAT32)
    with pytest.raises(ValueError):
        window_millimetres(counts.astype(np.float64), None, DecodeConvention.EXACT_DECIMAL)
    with pytest.raises(ValueError):
        window_millimetres(counts, None, "float32")
    with pytest.raises(ValueError):
        window_millimetres(counts, None, DecodeConvention.STORE_DECLARED, out=np.empty((2, 2), dtype=np.float32))
    out = np.empty((2, 2))
    assert window_millimetres(counts, residuals, DecodeConvention.LEGACY_FLOAT32, out=out) is out
    assert out.tolist() == [[SCALE_FACTOR, 2 * SCALE_FACTOR], [3 * SCALE_FACTOR, 4 * SCALE_FACTOR]]
