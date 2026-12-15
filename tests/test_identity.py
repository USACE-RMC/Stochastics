"""Canonical bytes, FNV-1a, SHA-256 and shortest-round-trip formatting."""

import math

import pytest

from stochastics.identity import (
    canonical_json_bytes,
    fnv1a32,
    format_double,
    sha256_hex,
)


def test_fnv1a32_known_vectors() -> None:
    # Published FNV-1a 32-bit test vectors.
    assert fnv1a32(b"") == 0x811C9DC5
    assert fnv1a32(b"a") == 0xE40C292C
    assert fnv1a32(b"foobar") == 0xBF9CF968


def test_sha256_hex_known_vector() -> None:
    assert sha256_hex(b"abc") == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"


def test_canonical_json_sorts_keys_and_strips_whitespace() -> None:
    expected = '{"a":[1.5,"é",null,true],"b":1}'.encode()
    assert canonical_json_bytes({"b": 1, "a": [1.5, "é", None, True]}) == expected


def test_canonical_json_refuses_nan() -> None:
    with pytest.raises(ValueError):
        canonical_json_bytes({"x": math.nan})


def test_format_double_round_trips_and_refuses_non_finite() -> None:
    for value in (0.1, 1e-300, 123456789.123456789, -0.0, 2.0**-1074):
        assert float(format_double(value)) == value
    with pytest.raises(ValueError):
        format_double(math.inf)


def test_canonical_stream_appends_little_endian_fields() -> None:
    import hashlib
    import struct

    from stochastics.identity import CanonicalStream

    stream = CanonicalStream()
    stream.int32(-2)
    stream.int64(1 << 40)
    stream.float64(-0.0)
    stream.float64(math.nan)
    stream.text("é")
    stream.byte(1)
    stream.raw(b"\x07\x08")
    expected = (struct.pack("<i", -2) + struct.pack("<q", 1 << 40) + struct.pack("<d", -0.0)
                + struct.pack("<d", math.nan) + struct.pack("<i", 2) + "é".encode() + b"\x01\x07\x08")
    assert stream.hexdigest() == hashlib.sha256(expected).hexdigest()


def test_canonical_stream_refuses_out_of_range_integers() -> None:
    import struct

    from stochastics.identity import CanonicalStream

    with pytest.raises(struct.error):
        CanonicalStream().int32(2**31)
    with pytest.raises(ValueError):
        CanonicalStream().byte(256)


def test_dotnet_ticks_counts_from_year_one_and_keeps_microseconds() -> None:
    from datetime import datetime, timezone

    from stochastics.identity import dotnet_ticks

    assert dotnet_ticks(datetime(1, 1, 1)) == 0
    # DateTime(2015, 12, 7).Ticks and DateTime(2016, 1, 2).Ticks (the interop fixture's storm dates).
    assert dotnet_ticks(datetime(2015, 12, 7)) == 635850432000000000
    assert dotnet_ticks(datetime(2016, 1, 2)) == 635872896000000000
    assert dotnet_ticks(datetime(2000, 1, 1, 0, 0, 0, 1)) - dotnet_ticks(datetime(2000, 1, 1)) == 10
    with pytest.raises(ValueError):
        dotnet_ticks(datetime(2000, 1, 1, tzinfo=timezone.utc))
    with pytest.raises(TypeError):
        dotnet_ticks("2000-01-01")  # type: ignore[arg-type]


def test_datetime_from_ticks_inverts_dotnet_ticks_and_truncates_below_a_microsecond() -> None:
    from datetime import datetime

    import numpy as np

    from stochastics.identity import datetime_from_ticks, dotnet_ticks

    for value in (datetime(1, 1, 1), datetime(2015, 12, 7), datetime(1979, 2, 22, 13), datetime(2000, 1, 1, 0, 0, 0, 1),
                  datetime(9999, 12, 31, 23, 59, 59, 999999)):
        assert datetime_from_ticks(dotnet_ticks(value)) == value
    assert datetime_from_ticks(np.int64(635850432000000009)) == datetime(2015, 12, 7)
    assert datetime_from_ticks(635850432000000019) == datetime(2015, 12, 7, 0, 0, 0, 1)
    for bad in (-1, 3155378976000000000):
        with pytest.raises(ValueError, match="ticks"):
            datetime_from_ticks(bad)
    for bad in (True, 1.5, "0"):
        with pytest.raises(TypeError, match="ticks"):
            datetime_from_ticks(bad)  # type: ignore[arg-type]


def test_canonical_stream_copy_grows_separately() -> None:
    from stochastics.identity import CanonicalStream

    # Arrange
    stream = CanonicalStream()
    stream.text("shared")
    # Act
    copy = stream.copy()
    copy.int32(7)
    stream.int32(8)
    # Assert
    other = CanonicalStream()
    other.text("shared")
    other.int32(7)
    assert copy.hexdigest() == other.hexdigest() != stream.hexdigest()
