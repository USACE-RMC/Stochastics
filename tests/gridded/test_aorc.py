"""Tests for the AORC store model: metadata parsing, chunk arithmetic, and time decoding."""

from __future__ import annotations

import copy
import json
import os
import urllib.request
from collections.abc import Callable
from typing import Any

import numpy as np
import pytest


from stochastics.gridded.aorc import (
    AORC_BUCKET_URL,
    _check_object_key,
    chunk_keys,
    chunk_ranges,
    decode_time,
    object_url,
    parse_consolidated_metadata,
)

Builder = Callable[..., dict[str, Any]]

live = pytest.mark.skipif(os.environ.get("STOCHASTICS_NETWORK_TESTS", "") != "1",
                          reason="set STOCHASTICS_NETWORK_TESTS=1 to run live AORC reads")

TIME_ATTRIBUTES = {"units": "seconds since 1970-01-01", "calendar": "proleptic_gregorian"}

_DELETE = object()


def _mutated(document: dict[str, Any], path: tuple[str, ...], value: Any) -> dict[str, Any]:
    """Return a deep copy of ``document`` with one nested entry replaced or deleted."""
    changed = copy.deepcopy(document)
    target = changed
    for key in path[:-1]:
        target = target[key]
    if value is _DELETE:
        del target[path[-1]]
    else:
        target[path[-1]] = value
    return changed


def test_parse_document_shaped_like_a_live_store(consolidated_metadata: Builder) -> None:
    """Every array of a live-shaped document parses with its declared layout."""
    metadata = parse_consolidated_metadata(json.dumps(consolidated_metadata()))
    assert sorted(metadata.arrays) == ["APCP_surface", "latitude", "longitude", "time"]
    precipitation = metadata.array("APCP_surface")
    assert precipitation.shape == (8784, 4201, 8401)
    assert precipitation.chunks == (144, 128, 256)
    assert precipitation.dtype == "<i2"
    assert precipitation.fill_value == -32767 and isinstance(precipitation.fill_value, int)
    assert precipitation.compressor == "zstd"
    assert precipitation.dimension_separator == "."
    assert precipitation.attributes["scale_factor"] == 0.10000000149011612
    latitude = metadata.array("latitude")
    assert latitude.dimension_separator == "."
    assert latitude.fill_value == -32767.0 and isinstance(latitude.fill_value, float)
    assert metadata.array("time").attributes["units"] == "seconds since 1970-01-01"
    assert dict(metadata.group_attributes) == {}


def test_parse_accepts_utf8_bytes(consolidated_metadata: Builder) -> None:
    """Bytes and text documents parse to the same specifications."""
    text = json.dumps(consolidated_metadata())
    from_bytes = parse_consolidated_metadata(text.encode("utf-8"))
    from_text = parse_consolidated_metadata(text)
    assert sorted(from_bytes.arrays) == sorted(from_text.arrays)
    for name in from_text.arrays:
        assert from_bytes.array(name).shape == from_text.array(name).shape
        assert from_bytes.array(name).chunks == from_text.array(name).chunks


@pytest.mark.parametrize(
    ("path", "value", "message"),
    [
        (("zarr_consolidated_format",), 2, "zarr_consolidated_format"),
        (("metadata", ".zgroup", "zarr_format"), 3, r"\.zgroup"),
        (("metadata", "APCP_surface/.zarray", "zarr_format"), 3, r"APCP_surface/\.zarray: zarr_format"),
        (("metadata", "APCP_surface/.zarray", "order"), "F", r"APCP_surface/\.zarray: order"),
        (("metadata", "APCP_surface/.zarray", "filters"), [{"id": "delta", "dtype": "<i2"}],
         r"APCP_surface/\.zarray: filters"),
        (("metadata", "time/.zarray", "chunks"), [0], r"time/\.zarray"),
        (("metadata", "time/.zarray", "dtype"), 7, r"time/\.zarray: dtype"),
        (("metadata", "latitude/.zarray", "compressor"), "zstd", r"latitude/\.zarray: compressor"),
        (("metadata", "longitude/.zarray", "fill_value"), "blank", r"longitude/\.zarray: fill_value"),
        (("metadata",), _DELETE, "metadata"),
    ],
)
def test_parse_rejects_unsupported_documents(consolidated_metadata: Builder, path: tuple[str, ...],
                                             value: Any, message: str) -> None:
    """Each unsupported feature raises ValueError naming the offending key."""
    document = _mutated(consolidated_metadata(), path, value)
    with pytest.raises(ValueError, match=message):
        parse_consolidated_metadata(json.dumps(document))


def test_parse_rejects_invalid_json() -> None:
    """A document that is not JSON raises ValueError."""
    with pytest.raises(ValueError, match="not valid JSON"):
        parse_consolidated_metadata("{not json")


def test_array_lookup_names_the_missing_array(consolidated_metadata: Builder) -> None:
    """Looking up an absent array raises KeyError with its name."""
    metadata = parse_consolidated_metadata(json.dumps(consolidated_metadata()))
    with pytest.raises(KeyError, match="DLWRF_surface"):
        metadata.array("DLWRF_surface")


def test_chunk_counts_and_keys(consolidated_metadata: Builder) -> None:
    """Chunk counts round up and keys join indices with the separator."""
    metadata = parse_consolidated_metadata(json.dumps(consolidated_metadata()))
    precipitation = metadata.array("APCP_surface")
    assert [precipitation.chunk_count(axis) for axis in range(3)] == [61, 33, 33]
    assert precipitation.chunk_key((28, 0, 0)) == "APCP_surface/28.0.0"
    assert precipitation.chunk_key((60, 32, 32)) == "APCP_surface/60.32.32"
    time = metadata.array("time")
    assert time.chunk_count(0) == 12
    assert time.chunk_key((0,)) == "time/0"


@pytest.mark.parametrize("index", [(61, 0, 0), (-1, 0, 0), (0, 33, 0), (0, 0, 33)])
def test_chunk_key_rejects_indices_outside_the_chunk_grid(consolidated_metadata: Builder,
                                                          index: tuple[int, int, int]) -> None:
    """Chunk indices are bounds-checked on every axis."""
    precipitation = parse_consolidated_metadata(json.dumps(consolidated_metadata())).array("APCP_surface")
    with pytest.raises(IndexError):
        precipitation.chunk_key(index)


def test_chunk_key_and_count_reject_wrong_axes(consolidated_metadata: Builder) -> None:
    """A chunk index needs one entry per axis, and axes are bounds-checked."""
    precipitation = parse_consolidated_metadata(json.dumps(consolidated_metadata())).array("APCP_surface")
    with pytest.raises(ValueError):
        precipitation.chunk_key((0, 0))
    with pytest.raises(IndexError):
        precipitation.chunk_count(3)


def test_chunk_ranges_match_brute_force() -> None:
    """Chunk ranges equal the set of chunk indices of every covered array index."""
    for chunk_size in range(1, 8):
        for start in range(0, 30):
            for stop in range(start + 1, 31):
                expected = sorted({index // chunk_size for index in range(start, stop)})
                assert list(chunk_ranges(start, stop, chunk_size)) == expected, (start, stop, chunk_size)


@pytest.mark.parametrize(("start", "stop", "size"), [(5, 5, 4), (6, 5, 4), (-1, 3, 4), (0, 3, 0)])
def test_chunk_ranges_reject_empty_or_invalid_ranges(start: int, stop: int, size: int) -> None:
    """Empty ranges, negative starts, and non-positive chunk sizes raise ValueError."""
    with pytest.raises(ValueError):
        chunk_ranges(start, stop, size)


def test_chunk_keys_follow_c_order(consolidated_metadata: Builder) -> None:
    """A window spanning two chunks per axis lists eight keys, last axis fastest."""
    precipitation = parse_consolidated_metadata(json.dumps(consolidated_metadata())).array("APCP_surface")
    keys = chunk_keys(precipitation, [(140, 150), (120, 130), (250, 260)])
    assert keys == [f"APCP_surface/{t}.{y}.{x}" for t in (0, 1) for y in (0, 1) for x in (0, 1)]


def test_chunk_keys_reject_windows_beyond_the_array(consolidated_metadata: Builder) -> None:
    """Windows past the array end or with the wrong number of axes raise ValueError."""
    precipitation = parse_consolidated_metadata(json.dumps(consolidated_metadata())).array("APCP_surface")
    with pytest.raises(ValueError, match="axis 2"):
        chunk_keys(precipitation, [(0, 1), (0, 1), (8400, 8402)])
    with pytest.raises(ValueError):
        chunk_keys(precipitation, [(0, 1), (0, 1)])


def test_decode_time_whole_hours() -> None:
    """Seconds since the epoch decode exactly to datetime64[s]."""
    decoded = decode_time(np.array([1704067200.0, 1704070800.0, 1718668800.0]), TIME_ATTRIBUTES)
    assert decoded.dtype == np.dtype("datetime64[s]")
    expected = np.array(["2024-01-01T00:00:00", "2024-01-01T01:00:00", "2024-06-18T00:00:00"],
                        dtype="datetime64[s]")
    assert np.array_equal(decoded, expected)


def test_decode_time_integer_seconds_match_float_seconds() -> None:
    """Integer seconds decode exactly, matching the float path for the same values."""
    raw = np.array([1704067200, 1704070800, 1718668800], dtype=np.int64)
    decoded = decode_time(raw, TIME_ATTRIBUTES)
    assert decoded.dtype == np.dtype("datetime64[s]")
    expected = np.array(["2024-01-01T00:00:00", "2024-01-01T01:00:00", "2024-06-18T00:00:00"],
                        dtype="datetime64[s]")
    assert np.array_equal(decoded, expected)
    assert np.array_equal(decoded, decode_time(raw.astype(np.float64), TIME_ATTRIBUTES))


@pytest.mark.parametrize(
    ("raw", "attributes", "message"),
    [
        ([0.0], {"units": "hours since 1970-01-01", "calendar": "proleptic_gregorian"}, "units"),
        ([0.0], {"units": "seconds since 1970-01-01", "calendar": "noleap"}, "calendar"),
        ([np.nan], TIME_ATTRIBUTES, "finite"),
        ([0.5], TIME_ATTRIBUTES, "whole"),
        (np.array([2**62], dtype=np.int64), TIME_ATTRIBUTES, r"within 2\*\*62 seconds"),
        (np.array([np.iinfo(np.int64).min], dtype=np.int64), TIME_ATTRIBUTES, r"within 2\*\*62 seconds"),
        (np.array([2**63], dtype=np.uint64), TIME_ATTRIBUTES, r"within 2\*\*62 seconds"),
    ],
)
def test_decode_time_rejects_unexpected_values(raw: list[float] | np.ndarray, attributes: dict[str, str],
                                               message: str) -> None:
    """Other units or calendars, non-integral values, and values beyond 2**62 seconds raise ValueError."""
    with pytest.raises(ValueError, match=message):
        decode_time(np.array(raw), attributes)


def test_object_url_joins_bucket_year_and_key() -> None:
    """URLs place the key under the four-digit year store."""
    assert object_url(2015, "APCP_surface/56.25.3") == f"{AORC_BUCKET_URL}/2015.zarr/APCP_surface/56.25.3"
    assert object_url(1980, ".zmetadata", base_url="http://127.0.0.1:8123/") == "http://127.0.0.1:8123/1980.zarr/.zmetadata"


@pytest.mark.parametrize("key", ["", "/APCP_surface/0.0.0", "APCP_surface//0.0.0", "APCP_surface/../x",
                                 "APCP_surface/./x", "APCP_surface\\0.0.0", "C:/x"])
def test_object_keys_reject_unsafe_segments(key: str) -> None:
    """Empty, dot, drive, and backslash segments are rejected."""
    with pytest.raises(ValueError):
        _check_object_key(key)
    with pytest.raises(ValueError):
        object_url(2015, key)


def test_object_url_rejects_years_that_are_not_four_digits() -> None:
    """Store years have four digits."""
    with pytest.raises(ValueError):
        object_url(99, ".zmetadata")


@live
def test_live_2024_metadata_parses() -> None:
    """The live 2024 store's consolidated metadata parses with the documented layout."""
    with urllib.request.urlopen(object_url(2024, ".zmetadata"), timeout=60) as response:
        metadata = parse_consolidated_metadata(response.read())
    precipitation = metadata.array("APCP_surface")
    assert precipitation.chunks == (144, 128, 256)
    assert precipitation.dtype == "<i2"
    assert precipitation.fill_value == -32767
    assert precipitation.compressor == "zstd"
    assert precipitation.attributes["scale_factor"] == 0.10000000149011612
    assert metadata.array("time").shape == (8784,)
    assert metadata.array("time").attributes["calendar"] == "proleptic_gregorian"


@pytest.mark.parametrize("zarr_fill,attribute_fill", [(-32767, None), (-32767, -32767), (None, -32767)])
def test_precipitation_accepts_historical_and_2025_fill_encodings(consolidated_metadata: Builder,
                                                                 zarr_fill, attribute_fill) -> None:
    """The real 2025 store moves its missing sentinel from Zarr fill to the CF attribute."""
    from stochastics.gridded.aorc import validate_precipitation_spec
    document = consolidated_metadata()
    document["metadata"]["APCP_surface/.zarray"]["fill_value"] = zarr_fill
    if attribute_fill is not None:
        document["metadata"]["APCP_surface/.zattrs"]["_FillValue"] = attribute_fill
    validate_precipitation_spec(parse_consolidated_metadata(json.dumps(document)).array("APCP_surface"))


@pytest.mark.parametrize("zarr_fill,attribute_fill", [(None, None), (None, -9999), (-32767, -9999)])
def test_precipitation_refuses_missing_or_conflicting_fill_encoding(consolidated_metadata: Builder,
                                                                  zarr_fill, attribute_fill) -> None:
    """Accepting CF-style fill never permits an unspecified or contradictory sentinel."""
    from stochastics.gridded.aorc import validate_precipitation_spec
    document = consolidated_metadata()
    document["metadata"]["APCP_surface/.zarray"]["fill_value"] = zarr_fill
    if attribute_fill is not None:
        document["metadata"]["APCP_surface/.zattrs"]["_FillValue"] = attribute_fill
    with pytest.raises(ValueError, match="fill|Fill"):
        validate_precipitation_spec(parse_consolidated_metadata(json.dumps(document)).array("APCP_surface"))
