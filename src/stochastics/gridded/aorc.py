"""Model the NOAA AORC v1.1 store: consolidated metadata, chunk keys, and time decoding.

The Analysis of Record for Calibration (AORC) version 1.1 at 1 km resolution is
published as one Zarr version 2 store per calendar year, for example
``"https://noaa-nws-aorc-v1-1-1km.s3.amazonaws.com/2015.zarr"``. This module parses a
store's consolidated metadata document (``.zmetadata``) into immutable array
specifications, lists the chunk keys that cover an index window, decodes the ``time``
coordinate, and builds object URLs. It performs no input or output.

The module implements the store facts of Section 1, "Source dataset: NOAA AORC v1.1,
1 km", of the forcing contracts; the chunk keys it builds are the object keys of
Section 3, "Chunk cache".
"""

from __future__ import annotations

import itertools
import json
import operator
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any

import numpy as np

from stochastics.gridded.conventions import FILL_VALUE, SCALE_FACTOR

__all__ = [
    "AORC_BUCKET_URL",
    "COORDINATE_VARIABLES",
    "FIRST_STORE_YEAR",
    "PRECIPITATION_VARIABLE",
    "TEMPERATURE_VARIABLE",
    "ArraySpec",
    "StoreMetadata",
    "chunk_keys",
    "chunk_ranges",
    "decode_time",
    "object_url",
    "parse_consolidated_metadata",
    "validate_aorc_store",
    "validate_precipitation_spec",
    "validate_temperature_spec",
]

AORC_BUCKET_URL = "https://noaa-nws-aorc-v1-1-1km.s3.amazonaws.com"
"""HTTPS root of the public, anonymously readable AORC v1.1 1-km bucket."""

PRECIPITATION_VARIABLE = "APCP_surface"
"""Name of the hourly precipitation array in every yearly store."""

TEMPERATURE_VARIABLE = "TMP_2maboveground"
"""Name of the hourly 2-m air temperature array in every yearly store (kelvin, the same int16 count encoding)."""

COORDINATE_VARIABLES = ("time", "latitude", "longitude")
"""Names of the coordinate arrays, in the precipitation array's axis order."""

FIRST_STORE_YEAR = 1979
"""Calendar year of the first store, whose time axis starts at 1979-02-01T00."""

_TIME_UNITS = "seconds since 1970-01-01"
_TIME_CALENDAR = "proleptic_gregorian"
_SPECIAL_FILL_VALUES = {"NaN": float("nan"), "Infinity": float("inf"), "-Infinity": float("-inf")}


def _check_object_key(key: str) -> tuple[str, ...]:
    """Validate a store-relative object key and return its ``/``-separated segments."""
    if not isinstance(key, str) or not key:
        raise ValueError("An object key must be a non-empty string.")
    if "\\" in key:
        raise ValueError(f"The object key {key!r} must use '/' separators, not backslashes.")
    segments = tuple(key.split("/"))
    for segment in segments:
        if segment in ("", ".", "..") or ":" in segment:
            raise ValueError(f"The object key {key!r} has an empty, '.', '..', or drive-like segment.")
    return segments


@dataclass(frozen=True)
class ArraySpec:
    """Specification of one array in a Zarr version 2 store.

    Instances normally come from ``parse_consolidated_metadata``. They describe how an
    array is shaped, chunked, typed, and compressed. Chunk indices count chunks along
    each axis from zero, and a chunk key joins the array name and the chunk indices,
    for example ``"APCP_surface/28.0.0"``. Edge chunks are stored at the full chunk
    shape.

    Parameters
    ----------
    name : str
        Array name, for example ``"APCP_surface"``. It must not contain ``/``.
    shape : tuple of int
        Array shape; at least one axis.
    chunks : tuple of int
        Chunk shape, one positive entry per axis.
    dtype : str
        NumPy type string, for example ``"<i2"``.
    fill_value : float or int or None
        Value of cells that were never written, or None when the store declares none.
    compressor : str or None
        Compressor identifier, for example ``"zstd"``, or None for uncompressed chunks.
    dimension_separator : str
        Separator between chunk indices in chunk keys, ``"."`` or ``"/"``.
    attributes : collections.abc.Mapping
        The array's attributes, from its ``.zattrs`` document.
    """

    name: str
    shape: tuple[int, ...]
    chunks: tuple[int, ...]
    dtype: str
    fill_value: float | int | None
    compressor: str | None
    dimension_separator: str
    attributes: Mapping[str, Any] = field(hash=False)

    def __post_init__(self) -> None:
        """Validate the specification and freeze its attributes."""
        if not self.name or "/" in self.name:
            raise ValueError(f"Array name {self.name!r} must be non-empty and contain no '/'.")
        shape = tuple(operator.index(size) for size in self.shape)
        chunks = tuple(operator.index(size) for size in self.chunks)
        if not shape or len(shape) != len(chunks):
            raise ValueError(f"Array {self.name!r}: shape {shape} and chunks {chunks} must have the same, "
                             "non-zero number of axes.")
        if any(size < 0 for size in shape):
            raise ValueError(f"Array {self.name!r}: shape {shape} has a negative size.")
        if any(size <= 0 for size in chunks):
            raise ValueError(f"Array {self.name!r}: chunks {chunks} must be positive.")
        if self.dimension_separator not in (".", "/"):
            raise ValueError(f"Array {self.name!r}: the dimension separator must be '.' or '/'; "
                             f"got {self.dimension_separator!r}.")
        object.__setattr__(self, "shape", shape)
        object.__setattr__(self, "chunks", chunks)
        object.__setattr__(self, "attributes", MappingProxyType(dict(self.attributes)))

    def chunk_count(self, axis: int) -> int:
        """Return the number of chunks along one axis.

        Parameters
        ----------
        axis : int
            Axis index, from 0 to ``len(shape) - 1``.

        Returns
        -------
        int
            ``ceil(shape[axis] / chunks[axis])``.

        Raises
        ------
        IndexError
            If ``axis`` is not a valid axis index.
        """
        axis = operator.index(axis)
        if not 0 <= axis < len(self.shape):
            raise IndexError(f"Axis {axis} is out of range for the {len(self.shape)}-axis array {self.name!r}.")
        return -(-self.shape[axis] // self.chunks[axis])

    def chunk_key(self, index: tuple[int, ...]) -> str:
        """Return the store-relative key of one chunk.

        Parameters
        ----------
        index : tuple of int
            Chunk index along every axis.

        Returns
        -------
        str
            The key, for example ``"APCP_surface/28.0.0"`` or ``"time/0"``.

        Raises
        ------
        ValueError
            If ``index`` does not have one entry per axis.
        IndexError
            If an entry lies outside the array's chunk grid.
        """
        if len(index) != len(self.shape):
            raise ValueError(f"Array {self.name!r} has {len(self.shape)} axes; the chunk index "
                             f"{tuple(index)} has {len(index)} entries.")
        parts = []
        for axis, entry in enumerate(index):
            position = operator.index(entry)
            count = self.chunk_count(axis)
            if not 0 <= position < count:
                raise IndexError(f"Chunk index {position} is outside axis {axis} of array {self.name!r}, "
                                 f"which has {count} chunks.")
            parts.append(str(position))
        return f"{self.name}/{self.dimension_separator.join(parts)}"


@dataclass(frozen=True)
class StoreMetadata:
    """Parsed consolidated metadata of one Zarr version 2 store.

    Parameters
    ----------
    group_attributes : collections.abc.Mapping
        Attributes of the store's root group, from its ``.zattrs`` document.
    arrays : collections.abc.Mapping
        Array specifications keyed by array name.
    """

    group_attributes: Mapping[str, Any] = field(hash=False)
    arrays: Mapping[str, ArraySpec] = field(hash=False)

    def __post_init__(self) -> None:
        """Freeze the mappings."""
        object.__setattr__(self, "group_attributes", MappingProxyType(dict(self.group_attributes)))
        object.__setattr__(self, "arrays", MappingProxyType(dict(self.arrays)))

    def array(self, name: str) -> ArraySpec:
        """Return the specification of one array.

        Parameters
        ----------
        name : str
            Array name, for example ``"APCP_surface"``.

        Returns
        -------
        ArraySpec
            The array's specification.

        Raises
        ------
        KeyError
            If the store holds no array named ``name``.
        """
        try:
            return self.arrays[name]
        except KeyError:
            raise KeyError(f"The store has no array named {name!r}; its arrays are {sorted(self.arrays)}.") from None


def validate_precipitation_spec(spec: ArraySpec) -> None:
    """Require the count encoding consumed by the AORC precipitation decoders.

    Parameters
    ----------
    spec : ArraySpec
        Precipitation array specification from consolidated metadata.

    Raises
    ------
    ValueError
        If axes, integer type, units, scale, offset, or missing count differ from
        the AORC v1.1 encoding that the decoders implement.
    """
    _validate_count_spec(spec, "kg/m^2")


def validate_temperature_spec(spec: ArraySpec) -> None:
    """Require the count encoding consumed by the AORC 2-m temperature decoder.

    Every AORC v1.1 yearly store (1979 through 2025, read from their consolidated metadata)
    declares ``TMP_2maboveground`` exactly as it declares precipitation, except for the units:
    a 16-bit integer ``(time, latitude, longitude)`` array with ``scale_factor``
    0.10000000149011612, no ``add_offset``, ``missing_value`` -32767 and ``units`` ``"K"``. A
    count ``k`` therefore decodes to ``k * 0.10000000149011612`` kelvin.

    Parameters
    ----------
    spec : ArraySpec
        Temperature array specification from consolidated metadata.

    Raises
    ------
    ValueError
        If axes, integer type, units, scale, offset, or missing count differ from that encoding.
    """
    _validate_count_spec(spec, "K")


def _validate_count_spec(spec: ArraySpec, units: str) -> None:
    """Require the AORC int16 count encoding (scale 0.1 in binary32, zero offset, fill -32767) with ``units``."""
    attributes = spec.attributes
    dtype = np.dtype(spec.dtype)
    expected_axes = ["time", "latitude", "longitude"]
    if len(spec.shape) != 3 or dtype.kind != "i" or dtype.itemsize != 2:
        raise ValueError(f"Array {spec.name!r} must be a 16-bit integer (time, latitude, longitude) array.")
    for field_name, actual, expected in (
        ("_ARRAY_DIMENSIONS", attributes.get("_ARRAY_DIMENSIONS"), expected_axes),
        ("units", attributes.get("units"), units),
        ("scale_factor", attributes.get("scale_factor"), SCALE_FACTOR),
        ("missing_value", attributes.get("missing_value"), FILL_VALUE),
    ):
        if actual != expected or isinstance(actual, bool):
            raise ValueError(f"Array {spec.name!r} has {field_name}={actual!r}; expected {expected!r}.")
    if "_FillValue" in attributes and (attributes["_FillValue"] != FILL_VALUE
                                        or isinstance(attributes["_FillValue"], bool)):
        raise ValueError(f"Array {spec.name!r} has _FillValue={attributes['_FillValue']!r}; expected {FILL_VALUE}.")
    # AORC 2025 stores the sentinel in the CF attribute, with null Zarr fill.
    if spec.fill_value is None:
        if attributes.get("_FillValue") != FILL_VALUE:
            raise ValueError(f"Array {spec.name!r} has null fill_value without _FillValue={FILL_VALUE}.")
    elif spec.fill_value != FILL_VALUE or isinstance(spec.fill_value, bool):
        raise ValueError(f"Array {spec.name!r} has fill_value={spec.fill_value!r}; expected {FILL_VALUE}.")
    if "add_offset" in attributes and (attributes["add_offset"] != 0 or isinstance(attributes["add_offset"], bool)):
        raise ValueError(f"Array {spec.name!r} has add_offset={attributes['add_offset']!r}; expected 0.")


def validate_aorc_store(metadata: StoreMetadata, variable: str = PRECIPITATION_VARIABLE) -> None:
    """Require compatible variable and coordinate metadata for one AORC store.

    Parameters
    ----------
    metadata : StoreMetadata
        Parsed consolidated metadata of a yearly store.
    variable : str, default ``"APCP_surface"``
        Name of the array being decoded. ``TEMPERATURE_VARIABLE`` is checked against the
        temperature encoding (``validate_temperature_spec``); every other name against the
        precipitation encoding.

    Raises
    ------
    KeyError
        If a required array is absent.
    ValueError
        If count encoding, dimensions, coordinate units, or lengths differ from
        the supported AORC v1.1 layout.
    """
    precipitation = metadata.array(variable)
    if variable == TEMPERATURE_VARIABLE:
        validate_temperature_spec(precipitation)
    else:
        validate_precipitation_spec(precipitation)
    for axis, name, units in ((0, "time", _TIME_UNITS), (1, "latitude", "degrees_north"),
                               (2, "longitude", "degrees_east")):
        coordinate = metadata.array(name)
        attributes = coordinate.attributes
        dtype = np.dtype(coordinate.dtype)
        if (len(coordinate.shape) != 1 or dtype.kind != "f" or dtype.itemsize != 8
                or coordinate.shape[0] != precipitation.shape[axis]):
            raise ValueError(f"The {name} array must be one-dimensional binary64 with length "
                             f"{precipitation.shape[axis]}; got {coordinate.dtype} {coordinate.shape}.")
        if attributes.get("_ARRAY_DIMENSIONS") != [name] or attributes.get("units") != units:
            raise ValueError(f"The {name} array has incompatible dimensions or units: {dict(attributes)!r}.")
        if name == "time" and attributes.get("calendar") != _TIME_CALENDAR:
            raise ValueError(f"The time calendar must be {_TIME_CALENDAR!r}; got {attributes.get('calendar')!r}.")


def _int_tuple(value: Any, label: str) -> tuple[int, ...]:
    """Return a JSON list of integers as a tuple, rejecting any other value."""
    if not isinstance(value, list) or not all(isinstance(item, int) and not isinstance(item, bool) for item in value):
        raise ValueError(f"{label} must be a list of integers; got {value!r}.")
    return tuple(value)


def _fill_value(value: Any, key: str) -> float | int | None:
    """Return a Zarr version 2 fill value as a Python number or None."""
    if value is None:
        return None
    if isinstance(value, bool):
        raise ValueError(f"{key}: fill_value {value!r} is not supported.")
    if isinstance(value, (int, float)):
        return value
    if isinstance(value, str) and value in _SPECIAL_FILL_VALUES:
        return _SPECIAL_FILL_VALUES[value]
    raise ValueError(f"{key}: fill_value {value!r} is not supported.")


def _parse_array(name: str, document: Any, attributes: Any) -> ArraySpec:
    """Build an ``ArraySpec`` from one ``.zarray`` document and its attributes."""
    key = f"{name}/.zarray"
    if not isinstance(document, dict):
        raise ValueError(f"{key} must be a JSON object.")
    if document.get("zarr_format") != 2:
        raise ValueError(f"{key}: zarr_format must be 2; got {document.get('zarr_format')!r}.")
    if document.get("order") != "C":
        raise ValueError(f"{key}: order must be 'C'; got {document.get('order')!r}.")
    if document.get("filters") not in (None, []):
        raise ValueError(f"{key}: filters are not supported; got {document.get('filters')!r}.")
    shape = _int_tuple(document.get("shape"), f"{key}: shape")
    chunks = _int_tuple(document.get("chunks"), f"{key}: chunks")
    dtype = document.get("dtype")
    if not isinstance(dtype, str):
        raise ValueError(f"{key}: dtype must be a NumPy type string; got {dtype!r}.")
    try:
        np.dtype(dtype)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{key}: dtype {dtype!r} is not a NumPy type string.") from error
    compressor = document.get("compressor")
    if compressor is None:
        compressor_id = None
    elif isinstance(compressor, dict) and isinstance(compressor.get("id"), str):
        compressor_id = compressor["id"]
    else:
        raise ValueError(f"{key}: compressor must be null or an object with a string 'id'; got {compressor!r}.")
    fill_value = _fill_value(document.get("fill_value"), key)
    if not isinstance(attributes, dict):
        raise ValueError(f"{name}/.zattrs must be a JSON object.")
    try:
        return ArraySpec(name=name, shape=shape, chunks=chunks, dtype=dtype, fill_value=fill_value,
                         compressor=compressor_id, dimension_separator=document.get("dimension_separator", "."),
                         attributes=attributes)
    except ValueError as error:
        raise ValueError(f"{key}: {error}") from None


def parse_consolidated_metadata(document: bytes | str) -> StoreMetadata:
    """Parse the consolidated metadata document of a Zarr version 2 store.

    The document is the store's ``.zmetadata`` object: a JSON object whose
    ``zarr_consolidated_format`` is 1 and whose ``metadata`` object is keyed by
    ``.zgroup``, ``.zattrs``, ``<array>/.zarray``, and ``<array>/.zattrs``. Only a flat
    group of C-ordered arrays without filters is accepted, which covers every AORC
    v1.1 store. A ``.zarray`` document without ``dimension_separator`` uses ``"."``,
    the Zarr version 2 default.

    Parameters
    ----------
    document : bytes or str
        The document, as UTF-8 bytes or text.

    Returns
    -------
    StoreMetadata
        The group attributes and one ``ArraySpec`` per array.

    Raises
    ------
    ValueError
        If the document is not valid UTF-8 JSON or violates one of the requirements
        above; the message names the offending key.

    Examples
    --------
    >>> from stochastics.gridded.aorc import parse_consolidated_metadata
    >>> document = (
    ...     '{"zarr_consolidated_format": 1, "metadata": {".zgroup": {"zarr_format": 2},'
    ...     ' "time/.zarray": {"zarr_format": 2, "shape": [8784], "chunks": [744],'
    ...     ' "dtype": "<f8", "fill_value": -32767.0, "order": "C", "filters": null,'
    ...     ' "compressor": {"id": "zstd", "level": 9, "checksum": false}}}}')
    >>> spec = parse_consolidated_metadata(document).array("time")
    >>> spec.chunk_count(0), spec.chunk_key((11,))
    (12, 'time/11')
    """
    text = bytes(document).decode("utf-8") if isinstance(document, (bytes, bytearray)) else document
    try:
        root = json.loads(text)
    except json.JSONDecodeError as error:
        raise ValueError(f"The consolidated metadata is not valid JSON: {error}") from error
    if not isinstance(root, dict):
        raise ValueError("The consolidated metadata must be a JSON object.")
    if root.get("zarr_consolidated_format") != 1:
        raise ValueError(f"zarr_consolidated_format must be 1; got {root.get('zarr_consolidated_format')!r}.")
    entries = root.get("metadata")
    if not isinstance(entries, dict):
        raise ValueError("The consolidated metadata has no 'metadata' object.")
    group = entries.get(".zgroup")
    if not isinstance(group, dict) or group.get("zarr_format") != 2:
        raise ValueError(f".zgroup: zarr_format must be 2; got {group!r}.")
    group_attributes = entries.get(".zattrs", {})
    if not isinstance(group_attributes, dict):
        raise ValueError(".zattrs must be a JSON object.")
    arrays: dict[str, ArraySpec] = {}
    for key in sorted(entries):
        if key.endswith("/.zarray"):
            name = key[: -len("/.zarray")]
            arrays[name] = _parse_array(name, entries[key], entries.get(f"{name}/.zattrs", {}))
    return StoreMetadata(group_attributes=group_attributes, arrays=arrays)


def chunk_ranges(start: int, stop: int, chunk_size: int) -> range:
    """Return the indices of the chunks that intersect an index range.

    Parameters
    ----------
    start : int
        First array index of the half-open range ``[start, stop)``.
    stop : int
        One past the last array index of the range.
    chunk_size : int
        Chunk length along the axis.

    Returns
    -------
    range
        Consecutive chunk indices from ``start // chunk_size`` through
        ``(stop - 1) // chunk_size``.

    Raises
    ------
    ValueError
        If ``chunk_size`` is not positive or the range does not satisfy
        ``0 <= start < stop``.
    """
    start, stop, chunk_size = operator.index(start), operator.index(stop), operator.index(chunk_size)
    if chunk_size <= 0:
        raise ValueError(f"The chunk size must be positive; got {chunk_size}.")
    if not 0 <= start < stop:
        raise ValueError(f"The index range must satisfy 0 <= start < stop; got start={start}, stop={stop}.")
    return range(start // chunk_size, (stop - 1) // chunk_size + 1)


def chunk_keys(spec: ArraySpec, index_ranges: Sequence[tuple[int, int]]) -> list[str]:
    """Return the keys of every chunk that intersects an index window, in C order.

    Parameters
    ----------
    spec : ArraySpec
        The array.
    index_ranges : sequence of tuple of int
        One half-open ``(start, stop)`` array-index range per axis.

    Returns
    -------
    list of str
        Chunk keys ordered with the last axis varying fastest.

    Raises
    ------
    ValueError
        If ``index_ranges`` does not hold one range per axis, or a range is empty,
        starts below zero, or extends beyond the array.
    """
    if len(index_ranges) != len(spec.shape):
        raise ValueError(f"Array {spec.name!r} has {len(spec.shape)} axes; got {len(index_ranges)} index ranges.")
    axes = []
    for axis, (start, stop) in enumerate(index_ranges):
        if stop > spec.shape[axis]:
            raise ValueError(f"The range [{start}, {stop}) on axis {axis} of array {spec.name!r} extends "
                             f"beyond its length {spec.shape[axis]}.")
        axes.append(chunk_ranges(start, stop, spec.chunks[axis]))
    return [spec.chunk_key(index) for index in itertools.product(*axes)]


def decode_time(raw_seconds: np.ndarray, attributes: Mapping[str, Any]) -> np.ndarray:
    """Decode AORC ``time`` coordinate values to ``datetime64[s]`` timestamps.

    AORC stores time as binary64 seconds since 1970-01-01 on the proleptic Gregorian
    calendar, one value per hourly stamp. Values convert exactly: a value that is not a
    whole number of seconds is an error, never a silently rounded stamp.

    Parameters
    ----------
    raw_seconds : numpy.ndarray
        Raw coordinate values, for example the decoded ``time`` chunks cut to the array
        length.
    attributes : collections.abc.Mapping
        The ``time`` array's attributes. ``units`` must be
        ``"seconds since 1970-01-01"`` and ``calendar`` must be
        ``"proleptic_gregorian"``.

    Returns
    -------
    numpy.ndarray
        Timestamps with dtype ``datetime64[s]`` and the shape of ``raw_seconds``.

    Raises
    ------
    ValueError
        If the units or calendar differ, or a value is not numeric, not finite, not a
        whole number of seconds, or beyond 2**62 seconds from the epoch.
    """
    if attributes.get("units") != _TIME_UNITS:
        raise ValueError(f"Time units must be {_TIME_UNITS!r}; got {attributes.get('units')!r}.")
    if attributes.get("calendar") != _TIME_CALENDAR:
        raise ValueError(f"Time calendar must be {_TIME_CALENDAR!r}; got {attributes.get('calendar')!r}.")
    values = np.asarray(raw_seconds)
    if values.dtype.kind in "iu":
        if values.size and max(abs(int(values.min())), abs(int(values.max()))) >= 2.0**62:
            raise ValueError("Time values must lie within 2**62 seconds of the epoch.")
        seconds = values.astype(np.int64)
    elif values.dtype.kind == "f":
        as_float = values.astype(np.float64)
        if not np.all(np.isfinite(as_float)):
            raise ValueError("Time values must be finite.")
        if not np.all(as_float == np.floor(as_float)):
            raise ValueError("Time values must be whole seconds.")
        if np.any(np.abs(as_float) >= 2.0**62):
            raise ValueError("Time values must lie within 2**62 seconds of the epoch.")
        seconds = as_float.astype(np.int64)
    else:
        raise ValueError(f"Time values must be numeric; got dtype {values.dtype}.")
    return seconds.astype("datetime64[s]")


def _year(year: int) -> int:
    """Return a validated four-digit store year."""
    value = operator.index(year)
    if not 1000 <= value <= 9999:
        raise ValueError(f"The store year must have four digits; got {value}.")
    return value


def object_url(year: int, key: str, base_url: str = AORC_BUCKET_URL) -> str:
    """Return the HTTPS URL of one object in a yearly AORC store.

    Parameters
    ----------
    year : int
        Store year, four digits.
    key : str
        Store-relative object key with ``/`` separators, for example
        ``"APCP_surface/56.25.3"`` or ``".zmetadata"``.
    base_url : str, default AORC_BUCKET_URL
        Root URL that holds the ``<year>.zarr`` stores; a trailing ``/`` is ignored.

    Returns
    -------
    str
        ``"<base_url>/<year>.zarr/<key>"``.

    Raises
    ------
    ValueError
        If ``year`` does not have four digits, or ``key`` is empty or holds a
        backslash or an empty, ``.``, ``..``, or drive-like segment.
    """
    year = _year(year)
    _check_object_key(key)
    return f"{base_url.rstrip('/')}/{year:04d}.zarr/{key}"
