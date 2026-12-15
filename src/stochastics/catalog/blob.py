"""Write, verify, and load catalog blobs: storm catalogs stored in one binary file.

A catalog blob holds everything needed to rebuild a ``StormCatalog`` without the files its
storms were read from: the shared grid, the arrival-rate model, the optional dense grids,
every storm's metadata, and every storm's depth block. The file layout is:

- bytes 0 to 7: the ASCII magic ``STORMCAT``;
- bytes 8 to 11: the header length ``L`` in bytes, a little-endian uint32;
- bytes 12 to 15: reserved, written as zero;
- ``L`` bytes of header JSON in UTF-8, padded with spaces to a multiple of 8 bytes;
- the payload, from byte ``P = 16 + ceil(L / 8) * 8``: every storm block as little-endian
  float32 values in C order, in catalog order, followed by the optional float64 grids.

The header describes the grid, the arrival-rate model, and every storm with the payload
offset of its block, and records the content fingerprint and provenance. The content
fingerprint is ``StormCatalog.content_fingerprint`` (the reference
``StormCatalog.ContentFingerprint``, bit for bit), so a blob names the catalog it rebuilds:

- ``write_blob`` writes storms assembled from extracted blocks held in memory;
  ``write_blob_stream`` writes storms whose header entries are known in advance and whose
  blocks arrive one at a time, so memory holds a few blocks rather than the catalog; and
  ``write_catalog_blob`` writes a ``StormCatalog``, for example one read from a stormhub
  build, one storm at a time.
- ``read_blob_header`` reads and checks the header.
- ``blob_fingerprint`` recomputes the content fingerprint from the file in bounded memory,
  ``verify_blob`` compares it with the header, and ``catalog_fingerprint`` computes it from
  blocks held in memory.
- ``load_blob`` rebuilds the ``StormCatalog``, or the catalog of its deepest storms, and
  raises ``BlobIntegrityError`` when the fingerprint of the content it read differs from
  the header; ``data_validity_fingerprint`` is the separate identity of the data-validity
  mask.

Catalog order is ascending storm date, with ties broken by ascending source rank, the
storm's rank in the build it was selected from. Besides the fields every blob carries, the
blobs this module writes record each storm's ``source_rank`` and an optional
``data_valid`` grid marking the grid cells that hold observations; both lie outside the
content fingerprint. Version 1.2 independently protects the header and data-valid
mask with SHA-256 digests, while preserving the content fingerprint. Legacy 1.0
and 1.1 files remain readable.

Version 2.0 adds, per storm, a block of daily-mean 2-m air temperatures (kelvin, float32, C order,
shape ``(days, rows, columns)`` on the storm's own footprint) covering the storm's real calendar days
from the calendar day holding the event window start (the storm date minus the antecedent offset), placed after every other
payload region and described by the header's ``temperature`` member (``BlobTemperature``). The
temperature has its own fingerprint (``temperature_fingerprint``); the content fingerprint, the storm
entries and every precipitation byte are those of the blob without temperature, so a 2.0 blob names
the same ``StormCatalog``. A blob without temperature is still written as 1.2, byte for byte as
before. Readers of major version 1 refuse a 2.0 blob loudly; this module reads both.
``write_blob_stream(..., temperature=..., temperature_blocks=...)`` writes one, and
``add_blob_temperature`` rewrites an existing blob with temperature added, copying its precipitation
unchanged. ``stochastics.catalog.temperature.CatalogTemperature`` reads the temperature blocks.

Version 3.0 compresses the storm blocks losslessly. The header's ``codec`` names the precipitation codec
(``BLOB_CODECS``): ``"zstd-u16"`` stores each block as one zstd frame of little-endian uint16 counts with
a float32 ``scale`` in its storm entry, and decodes as ``counts.astype(np.float32) * np.float32(scale)``;
``"zstd-f32"`` stores one zstd frame of the block's raw float32 bytes. Each storm entry records the frame's
``encoded_bytes``, and ``block_offset`` locates the frame. Temperature blocks, when present, are compressed
too, each as ``"zstd-u16"`` when it is exactly counts times a scale and as ``"zstd-f32"`` otherwise. The
dense grids and the data-validity grid stay raw float64. Every fingerprint is computed on the decoded
float32 values, so a compressed blob and a float32 blob of the same storms carry the same content and
temperature fingerprints. The writers take ``codec="float32"`` by default and then write 1.2 and 2.0
blobs byte for byte as before; with another codec a writer refuses any block whose decoded frame is not
its float32 values bit for bit (``ScaledBlock`` passes a storm's own counts and scale). Every reader
decodes one block at a time, and ``recode_blob`` rewrites a blob in another codec. Readers of major
versions 1 and 2 refuse a 3.0 blob loudly. The compressed codecs need ``zstandard`` (the ``gridded``
extra). The module implements Section 9, "Catalog blob", of the forcing contracts.
"""

from __future__ import annotations

import hashlib
import json
import mmap
import os
import re
import shutil
import struct
import tempfile
import threading
from collections.abc import Callable, Iterable, Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, BinaryIO

import numpy as np

from stochastics._version import __version__
from stochastics.gridded._files import canonical_json_bytes, is_sha256, replace_with_retry, reserved_partial
from stochastics.gridded.assemble import (
    StormBlock,
    _catalog_content,
    _catalog_grid,
    _catalog_model,
    _CatalogContent,
    _dense_grid,
    _finite,
    _grid_from_fields,
    _integer,
    _storm_date,
)
from stochastics.catalog.catalog import (
    ARRIVAL_RATE_SOURCES,
    StormCatalog,
    _retained_share,
    _stream_start,
    _stream_storm,
    _top_indices,
)
from stochastics.catalog.catalog import _stream_grid_presence as _catalog_grid_presence
from stochastics.catalog.storm import CatalogStorm, _freeze
from stochastics.geometry.grid import Grid
from stochastics.identity import CanonicalStream, dotnet_ticks

__all__ = [
    "BLOB_CODECS",
    "BLOB_CODEC_VERSION",
    "BLOB_CONTRACT",
    "BLOB_CONTRACT_VERSION",
    "BLOB_GENERATOR",
    "BLOB_MAGIC",
    "BLOB_TEMPERATURE_VERSION",
    "TEMPERATURE_FINGERPRINT_MAGIC",
    "TEMPERATURE_GAP_FILL",
    "TEMPERATURE_VARIABLE",
    "BlobHeader",
    "BlobIntegrityError",
    "BlobProvenance",
    "BlobStorm",
    "BlobStream",
    "BlobTemperature",
    "BlobTemperatureStorm",
    "PayloadSpan",
    "ScaledBlock",
    "TemperatureLayout",
    "add_blob_temperature",
    "block_start",
    "blob_fingerprint",
    "catalog_fingerprint",
    "check_precipitation_identical",
    "data_validity_fingerprint",
    "load_blob",
    "read_blob_header",
    "recode_blob",
    "temperature_blocks",
    "temperature_fingerprint",
    "verify_blob",
    "write_blob",
    "write_blob_stream",
    "write_catalog_blob",
]

# Stable file-format identifiers (contracts Section 0.1).
BLOB_CONTRACT = "stochastics.forcing.catalog-blob"
"""Contract identifier embedded in every catalog blob header."""

BLOB_CONTRACT_VERSION = "1.2"
"""Contract version this module writes for a blob without temperature; its reader accepts major versions 1 and 2."""

BLOB_TEMPERATURE_VERSION = "2.0"
"""Contract version of a blob that carries daily-mean temperature blocks; readers of major version 1 refuse it."""

TEMPERATURE_FINGERPRINT_MAGIC = "stochastics.catalog.temperature.v1"
"""The string that opens the canonical stream of a blob's temperature fingerprint (contracts Section 9.8)."""

TEMPERATURE_VARIABLE = "TMP_2maboveground"
"""The AORC array the temperature blocks are daily means of."""

TEMPERATURE_GAP_FILL = "hour-day-cell"
"""The temperature member's ``gap_fill`` token of blocks filled by ``stochastics.gridded.temperature.fill_daily_gaps``."""

BLOB_CODEC_VERSION = "3.0"
"""Contract version of a blob whose storm blocks are compressed (a codec other than "float32"), with or without
temperature; readers of major versions 1 and 2 refuse it."""

BLOB_CODECS = ("float32", "zstd-u16", "zstd-f32")
"""The precipitation payload codecs: raw float32 blocks (1.x and 2.0 blobs), one zstd frame of uint16 counts and
a float32 scale per block, and one zstd frame of the block's raw float32 bytes (3.0 blobs)."""

_ENCODED_CODECS = BLOB_CODECS[1:]
_ZSTD_LEVEL = 9
"""The zstd compression level of the encoded codecs; the frames carry their content size and a checksum."""
_SCALE_DIVISORS = 256
"""A derived zstd-u16 scale assumes the smallest positive value (or the smallest step between values) is 1 to
this many counts."""
_COUNT_MAX = 65535

_READABLE_MAJORS = ("1", "2", "3")
"""The contract major versions this reader implements."""

BLOB_MAGIC = b"STORMCAT"
"""The eight bytes that open every catalog blob."""

BLOB_GENERATOR = "stochastics.forcing.blob"
"""Default ``provenance.generator`` of the blobs this module writes."""

_PREAMBLE = struct.Struct("<8sII")
_INT32_MAX = 2**31 - 1
_INT64_MAX = 2**63 - 1
_DEFAULT_CHUNK_BYTES = 8 << 20
_RENAME_BUDGET_SECONDS = 20.0
"""Longest total wait for a refused rename of a complete blob over its destination: 15 attempts across 19.15 s."""
_DECODE_TOKENS = ("store-declared", "legacy-float32", "exact-decimal")
_RESAMPLE_TOKENS = ("stormhub-nearest", "area-weighted")
_PLACEHOLDER_FINGERPRINT = "0" * 64
_VERSION = re.compile(r"([0-9]+)\.([0-9]+)")
_END_OF_BLOCKS = object()


class BlobIntegrityError(ValueError):
    """Raised when the content of a catalog blob does not match the header's content fingerprint.

    The blob's bytes changed after it was written, or it was written incorrectly. The message
    names the fingerprint the header records and the fingerprint of the content that was read.
    """


def _stored_scale(value: object, name: str) -> float:
    """Return a recorded zstd-u16 scale, a positive finite number that is exactly a float32 value, as a float."""
    number = _finite(value, name)
    if not number > 0.0 or float(np.float32(number)) != number:
        raise ValueError(f"{name} must be a positive finite float32 value; got {number!r}.")
    return number


def _writer_scale(value: object, name: str = "scale") -> np.float32:
    """Return a writer's zstd-u16 scale rounded to float32, as the decode rounds it; positive and finite."""
    number = _finite(value, name)
    scale = np.float32(number)
    if not (np.isfinite(scale) and scale > 0):
        raise ValueError(f"{name} must be a positive number that is finite and nonzero in float32; got {number!r}.")
    return scale


@dataclass(frozen=True)
class PayloadSpan:
    """Location of an optional float64 grid in the payload of a catalog blob.

    Parameters
    ----------
    offset : int
        Byte offset of the grid's first value from the start of the payload; not negative.
    count : int
        Number of float64 values, row-major with row 0 at the bottom; from 0 to 2**31 - 1.

    Raises
    ------
    ValueError
        If a field is out of range, or holds a boolean or a float.
    """

    offset: int
    count: int

    def __post_init__(self) -> None:
        """Validate the fields and store them as Python integers."""
        object.__setattr__(self, "offset", _integer(self.offset, "offset", 0, _INT64_MAX))
        object.__setattr__(self, "count", _integer(self.count, "count", 0, _INT32_MAX))

    @property
    def nbytes(self) -> int:
        """Number of payload bytes the grid occupies, ``8 * count``."""
        return 8 * self.count


@dataclass(frozen=True)
class BlobStorm:
    """Header entry of one storm of a catalog blob.

    Parameters
    ----------
    storm_date : datetime.datetime
        Start of the first time step: a naive datetime with whole seconds.
    step_hours : float
        Duration of one time step, in hours; finite.
    exposure_years : float
        Length of record, in years, that the storm's evidence represents; finite.
    source_basin_average_depth : float
        Basin-average depth of the storm at its source placement, in the depth unit; finite.
    source_row : int
        Grid row of the source placement.
    source_column : int
        Grid column of the source placement.
    footprint_row : int
        Grid row of the footprint's bottom row.
    footprint_column : int
        Grid column of the footprint's left column.
    steps : int
        Number of time steps; at least 1.
    rows : int
        Number of footprint rows; at least 1.
    columns : int
        Number of footprint columns; at least 1.
    block_offset : int
        Byte offset of the storm's block (its zstd frame in a compressed blob) from the start of
        the payload; not negative.
    source_rank : int or None, default None
        Rank of the storm in the build it was selected from, or None when the blob does not
        record it; not negative.
    encoded_bytes : int or None, default None
        Length in bytes of the block's zstd frame in a version 3.0 (compressed) blob, at least 1;
        None for a float32 block.
    scale : float or None, default None
        The float32 scale of a ``"zstd-u16"`` block, positive, finite and exactly a float32 value:
        the block is ``counts.astype(np.float32) * np.float32(scale)``. None for any other block.

    Raises
    ------
    ValueError
        If a field violates the constraints above, if the block holds more than 2**31 - 1
        values, or if an integer field holds a boolean or a float. Integer fields other than
        the counts and the offset must fit in 32 bits. A ``scale`` needs ``encoded_bytes``.
    """

    storm_date: datetime
    step_hours: float
    exposure_years: float
    source_basin_average_depth: float
    source_row: int
    source_column: int
    footprint_row: int
    footprint_column: int
    steps: int
    rows: int
    columns: int
    block_offset: int
    source_rank: int | None = None
    encoded_bytes: int | None = None
    scale: float | None = None

    def __post_init__(self) -> None:
        """Validate the fields and store them as Python numbers."""
        object.__setattr__(self, "storm_date", _storm_date(self.storm_date, "storm_date"))
        for name in ("step_hours", "exposure_years", "source_basin_average_depth"):
            object.__setattr__(self, name, _finite(getattr(self, name), name))
        for name in ("source_row", "source_column", "footprint_row", "footprint_column"):
            object.__setattr__(self, name, _integer(getattr(self, name), name))
        for name in ("steps", "rows", "columns"):
            object.__setattr__(self, name, _integer(getattr(self, name), name, 1))
        if self.steps * self.rows * self.columns > _INT32_MAX:
            raise ValueError(f"A storm block holds at most 2**31 - 1 values; got {self.steps} x {self.rows} x "
                             f"{self.columns}.")
        object.__setattr__(self, "block_offset", _integer(self.block_offset, "block_offset", 0, _INT64_MAX))
        if self.source_rank is not None:
            object.__setattr__(self, "source_rank", _integer(self.source_rank, "source_rank", 0, _INT64_MAX))
        if self.encoded_bytes is not None:
            object.__setattr__(self, "encoded_bytes", _integer(self.encoded_bytes, "encoded_bytes", 1, _INT64_MAX))
        if self.scale is not None:
            if self.encoded_bytes is None:
                raise ValueError("A storm's scale belongs to a zstd-u16 block, which needs encoded_bytes.")
            object.__setattr__(self, "scale", _stored_scale(self.scale, "scale"))

    @property
    def shape(self) -> tuple[int, int, int]:
        """Block shape ``(steps, rows, columns)``."""
        return (self.steps, self.rows, self.columns)

    @property
    def value_count(self) -> int:
        """Number of float32 depth values in the storm's block, ``steps * rows * columns``."""
        return self.steps * self.rows * self.columns

    @property
    def block_bytes(self) -> int:
        """Number of bytes of the storm's float32 block, ``4 * value_count``.

        It is the block's payload size in a float32 blob and its decoded size in a compressed one.
        """
        return 4 * self.value_count

    @property
    def payload_bytes(self) -> int:
        """Number of payload bytes the storm's block occupies: its frame's when compressed, else ``block_bytes``."""
        return self.block_bytes if self.encoded_bytes is None else self.encoded_bytes


@dataclass(frozen=True)
class BlobProvenance:
    """Provenance recorded in a catalog blob header, outside the content fingerprint.

    Parameters
    ----------
    selection : str
        Free-form description of how the storms were chosen, for example
        ``"every ranked storm of a stormhub 0.5.0 build"``.
    decode : {"store-declared", "legacy-float32", "exact-decimal"}, default "store-declared"
        Decode convention of the precipitation values behind the depths.
    resample : {"stormhub-nearest", "area-weighted"}, default "stormhub-nearest"
        How the depths were resampled to the catalog grid.
    inputs_fingerprint : str or None, default None
        Inputs fingerprint of the cached archive objects the blocks were extracted from, or
        None when the blocks were not extracted from a chunk cache.
    geometry_fingerprint : str or None, default None
        Fingerprint of the scan geometry the storms were identified with, or None.
    generator : str, default "stochastics.forcing.blob"
        Name of the program that wrote the blob.
    generator_version : str, default ``stochastics.__version__``
        Version of that program.

    Raises
    ------
    ValueError
        If ``selection``, ``generator``, or ``generator_version`` is not a string; if
        ``decode`` or ``resample`` is not one of the listed tokens; or if a fingerprint is
        neither None nor 64 lower-case hexadecimal characters.
    """

    selection: str
    decode: str = "store-declared"
    resample: str = "stormhub-nearest"
    inputs_fingerprint: str | None = None
    geometry_fingerprint: str | None = None
    generator: str = BLOB_GENERATOR
    generator_version: str = __version__

    def __post_init__(self) -> None:
        """Validate the fields."""
        for name in ("selection", "generator", "generator_version"):
            if not isinstance(getattr(self, name), str):
                raise ValueError(f"{name} must be a string; got {getattr(self, name)!r}.")
        if self.decode not in _DECODE_TOKENS:
            raise ValueError(f"decode must be one of {_DECODE_TOKENS}; got {self.decode!r}.")
        if self.resample not in _RESAMPLE_TOKENS:
            raise ValueError(f"resample must be one of {_RESAMPLE_TOKENS}; got {self.resample!r}.")
        for name in ("inputs_fingerprint", "geometry_fingerprint"):
            value = getattr(self, name)
            if value is not None and not is_sha256(value):
                raise ValueError(f"{name} must be None or 64 lower-case hexadecimal characters; got {value!r}.")


@dataclass(frozen=True)
class TemperatureLayout:
    """What a writer is told about the temperature blocks of a version 2.0 blob before it writes them.

    Parameters
    ----------
    antecedent_hours : int
        The event window starts this many whole hours before each storm date; not negative. Day
        ``d`` of a storm's temperature block is the mean of the 24 hourly temperatures stamped
        ``B + (24 d + 1) h`` through ``B + 24 (d + 1) h``, with ``B`` 00:00 of the calendar day holding
        ``storm_date - antecedent_hours`` (``block_start``).
    days : int
        The configured window length in days, at least 1; no storm's block holds more.
    storm_days : sequence of int
        The days each storm's block holds, in catalog order, from 1 to ``days``: fewer than ``days``
        only where the archive ends inside the window.
    inputs_fingerprint : str, optional
        The inputs fingerprint of the cached temperature chunks the blocks were computed from.
    generator : str, default "stochastics"
        The program that computed the blocks.
    generator_version : str, default ``stochastics.__version__``
        Its version.
    gap_fill : {None, "hour-day-cell"}, default None
        None when a cell-day with a missing hour is NaN; ``TEMPERATURE_GAP_FILL`` when the blocks were filled by
        ``stochastics.gridded.temperature.fill_daily_gaps`` (written to the header only then).

    Raises
    ------
    ValueError
        If a count is out of range, a fingerprint is malformed or ``gap_fill`` is unknown.
    """

    antecedent_hours: int
    days: int
    storm_days: tuple[int, ...]
    inputs_fingerprint: str | None = None
    generator: str = "stochastics"
    generator_version: str = __version__
    gap_fill: str | None = None

    def __post_init__(self) -> None:
        """Validate the fields and store the per-storm days as a tuple of Python integers."""
        object.__setattr__(self, "antecedent_hours", _integer(self.antecedent_hours, "antecedent_hours", 0))
        object.__setattr__(self, "days", _integer(self.days, "days", 1))
        try:
            values = tuple(self.storm_days)
        except TypeError:
            raise ValueError("storm_days must be a sequence of integers.") from None
        object.__setattr__(self, "storm_days", tuple(_integer(value, f"storm_days[{index}]", 1, self.days)
                                                     for index, value in enumerate(values)))
        if self.inputs_fingerprint is not None and not is_sha256(self.inputs_fingerprint):
            raise ValueError("inputs_fingerprint must be None or 64 lower-case hexadecimal characters.")
        for name in ("generator", "generator_version"):
            if not isinstance(getattr(self, name), str) or not getattr(self, name):
                raise ValueError(f"{name} must be a non-empty string.")
        if self.gap_fill not in (None, TEMPERATURE_GAP_FILL):
            raise ValueError(f"gap_fill must be None or {TEMPERATURE_GAP_FILL!r}; got {self.gap_fill!r}.")


@dataclass(frozen=True, eq=False)
class ScaledBlock:
    """A storm's depth block with the uint16 counts and float32 scale it decodes from, for the zstd-u16 codec.

    ``write_blob_stream(..., codec="zstd-u16")`` takes one in place of a storm's array and stores
    the counts and the scale as given, instead of deriving them; it refuses the storm (ValueError
    naming it) unless ``counts.astype(np.float32) * np.float32(scale)`` is the float32 block bit for
    bit. The block is what the content fingerprint hashes.

    Parameters
    ----------
    block : array_like
        The ``(steps, rows, columns)`` depths, stored as C-contiguous little-endian float32
        (float64 depths are rounded to float32 first, as every writer rounds them).
    counts : array_like
        Integer counts of the same shape, from 0 to 65535, stored as little-endian uint16.
    scale : float
        The depth of one count, positive; rounded to float32, as the decode rounds it.

    Raises
    ------
    ValueError
        If the shapes differ, a count is not an integer in range, or the scale is not a positive
        number that is finite and nonzero in float32.
    """

    block: np.ndarray
    counts: np.ndarray
    scale: float

    def __post_init__(self) -> None:
        """Store the block as float32, the counts as uint16 and the scale as its float32 value."""
        block = np.ascontiguousarray(self.block, dtype="<f4")
        counts = np.asarray(self.counts)
        if counts.dtype.kind not in "iu":
            raise ValueError(f"counts must be an integer array; got dtype {counts.dtype}.")
        if counts.shape != block.shape:
            raise ValueError(f"counts has shape {counts.shape}; the block has shape {block.shape}.")
        if counts.size and (counts.min() < 0 or counts.max() > _COUNT_MAX):
            raise ValueError(f"counts must lie in [0, {_COUNT_MAX}].")
        object.__setattr__(self, "block", block)
        object.__setattr__(self, "counts", np.ascontiguousarray(counts, dtype="<u2"))
        object.__setattr__(self, "scale", float(_writer_scale(self.scale)))


@dataclass(frozen=True)
class BlobTemperatureStorm:
    """Location of one storm's temperature block in the payload of a version 2.0 blob.

    Parameters
    ----------
    offset : int
        Byte offset of the block from the start of the payload; not negative.
    days : int
        Number of days the block holds, at least 1. The block is ``(days, rows, columns)`` float32 on
        the storm's footprint.
    start : datetime.datetime
        The calendar day (00:00) of the block's first day: ``block_start(storm_date, antecedent_hours)``.
    codec : {"zstd-u16", "zstd-f32"} or None, default None
        The block's codec in a version 3.0 (compressed) blob; None for a float32 block.
    encoded_bytes : int or None, default None
        Length in bytes of the block's zstd frame, at least 1; given exactly with ``codec``.
    scale : float or None, default None
        The float32 scale of a ``"zstd-u16"`` block; given exactly with that codec.
    """

    offset: int
    days: int
    start: datetime
    codec: str | None = None
    encoded_bytes: int | None = None
    scale: float | None = None

    def __post_init__(self) -> None:
        """Validate the fields and store them as Python integers."""
        object.__setattr__(self, "offset", _integer(self.offset, "offset", 0, _INT64_MAX))
        object.__setattr__(self, "days", _integer(self.days, "days", 1))
        start = _storm_date(self.start, "start")
        if (start.hour, start.minute, start.second) != (0, 0, 0):
            raise ValueError(f"start must be 00:00 of a calendar day; got {start.isoformat()}.")
        object.__setattr__(self, "start", start)
        if self.codec is not None and self.codec not in _ENCODED_CODECS:
            raise ValueError(f"codec must be None or one of {_ENCODED_CODECS}; got {self.codec!r}.")
        if (self.codec is None) != (self.encoded_bytes is None):
            raise ValueError("A temperature block has encoded_bytes exactly when it has a codec.")
        if self.encoded_bytes is not None:
            object.__setattr__(self, "encoded_bytes", _integer(self.encoded_bytes, "encoded_bytes", 1, _INT64_MAX))
        if (self.codec == "zstd-u16") != (self.scale is not None):
            raise ValueError("A temperature block has a scale exactly when its codec is zstd-u16.")
        if self.scale is not None:
            object.__setattr__(self, "scale", _stored_scale(self.scale, "scale"))

    def payload_bytes(self, storm: BlobStorm) -> int:
        """Return the number of payload bytes the block of a storm occupies: its frame's or ``4 * value_count``.

        Parameters
        ----------
        storm : BlobStorm
            The storm's header entry.

        Returns
        -------
        int
            The byte count.
        """
        return 4 * self.value_count(storm) if self.encoded_bytes is None else self.encoded_bytes

    def value_count(self, storm: BlobStorm) -> int:
        """Return the number of float32 values of the block of a storm, ``days * rows * columns``.

        Parameters
        ----------
        storm : BlobStorm
            The storm's header entry.

        Returns
        -------
        int
            The value count.
        """
        return self.days * storm.rows * storm.columns


@dataclass(frozen=True)
class BlobTemperature:
    """The ``temperature`` member of a version 2.0 blob header.

    Parameters
    ----------
    antecedent_hours : int
        Hours from the event window start to the storm date (see ``TemperatureLayout``).
    days : int
        The configured window length in days.
    storms : tuple of BlobTemperatureStorm
        One block location per storm, in catalog order.
    fingerprint : str
        The temperature fingerprint (contracts Section 9.8), 64 lower-case hexadecimal characters.
    inputs_fingerprint : str or None
        The inputs fingerprint of the cached temperature chunks, or None.
    generator : str
        The program that computed the blocks.
    generator_version : str
        Its version.
    variable : str, default "TMP_2maboveground"
        The AORC array averaged.
    statistic : str, default "daily-mean"
        The statistic of each value: the mean of a day's 24 hourly values, NaN where any is missing (unless
        ``gap_fill`` names how such values were filled).
    units : str, default "K"
        The unit of the values.
    step_hours : float, default 24.0
        The step of a block, in hours.
    gap_fill : {None, "hour-day-cell"}, default None
        The gap-fill rule of the blocks (``TemperatureLayout.gap_fill``); the member carries ``gap_fill`` only when set.
    """

    antecedent_hours: int
    days: int
    storms: tuple[BlobTemperatureStorm, ...]
    fingerprint: str
    inputs_fingerprint: str | None = None
    generator: str = "stochastics"
    generator_version: str = __version__

    variable: str = TEMPERATURE_VARIABLE
    statistic: str = "daily-mean"
    units: str = "K"
    step_hours: float = 24.0
    gap_fill: str | None = None

    def to_document(self) -> dict[str, Any]:
        """Return the JSON object of the member.

        Returns
        -------
        dict
            The header's ``temperature`` member.
        """
        document = {"variable": self.variable, "statistic": self.statistic, "units": self.units,
                    "step_hours": self.step_hours, "antecedent_hours": self.antecedent_hours, "days": self.days,
                    "fingerprint": self.fingerprint, "inputs_fingerprint": self.inputs_fingerprint,
                    "generator": self.generator, "generator_version": self.generator_version}
        if self.gap_fill is not None:
            document["gap_fill"] = self.gap_fill
        document["storms"] = [_temperature_storm_document(storm) for storm in self.storms]
        return document


def _temperature_storm_document(storm: BlobTemperatureStorm) -> dict[str, Any]:
    """Return the JSON object of one temperature block location, with its codec members when it is compressed."""
    document: dict[str, Any] = {"offset": storm.offset, "days": storm.days,
                                "start": storm.start.isoformat(timespec="seconds")}
    if storm.codec is not None:
        document["codec"] = storm.codec
        document["encoded_bytes"] = storm.encoded_bytes
        if storm.scale is not None:
            document["scale"] = storm.scale
    return document


def block_start(storm_date: datetime, antecedent_hours: int) -> datetime:
    """Return 00:00 of the calendar day holding a storm's event window start ``storm_date - antecedent_hours``.

    Parameters
    ----------
    storm_date : datetime.datetime
        The storm date (the start of its precipitation block).
    antecedent_hours : int
        Hours from the event window start to the storm date.

    Returns
    -------
    datetime.datetime
        The temperature block's first calendar day, at 00:00.
    """
    window = storm_date - timedelta(hours=int(antecedent_hours))
    return datetime(window.year, window.month, window.day)


def _parse_temperature(document: object, storms: Sequence[BlobStorm], encoded: bool = False) -> BlobTemperature:
    """Parse and check the ``temperature`` member of a 2.0 header, or of a 3.0 header (``encoded``)."""
    if not isinstance(document, dict):
        raise ValueError("header.temperature must be a JSON object")
    where = "header.temperature"
    expected = {"variable": TEMPERATURE_VARIABLE, "statistic": "daily-mean", "units": "K"}
    for key, value in expected.items():
        if _json_member(document, key, where) != value:
            raise ValueError(f"{where}.{key} must be {value!r}; got {document[key]!r}")
    if _json_float(document, "step_hours", where) != 24.0:
        raise ValueError(f"{where}.step_hours must be 24")
    antecedent = _integer(_json_member(document, "antecedent_hours", where), f"{where}.antecedent_hours", 0)
    days = _integer(_json_member(document, "days", where), f"{where}.days", 1)
    fingerprint = _json_member(document, "fingerprint", where)
    if not is_sha256(fingerprint):
        raise ValueError(f"{where}.fingerprint must be 64 lower-case hexadecimal characters")
    inputs = document.get("inputs_fingerprint")
    if inputs is not None and not is_sha256(inputs):
        raise ValueError(f"{where}.inputs_fingerprint must be null or 64 lower-case hexadecimal characters")
    generator = document.get("generator", "stochastics")
    version = document.get("generator_version", "")
    if not isinstance(generator, str) or not isinstance(version, str):
        raise ValueError(f"{where}.generator and generator_version must be strings")
    gap_fill = document.get("gap_fill")
    if gap_fill is not None and gap_fill != TEMPERATURE_GAP_FILL:
        raise ValueError(f"{where}.gap_fill must be absent or {TEMPERATURE_GAP_FILL!r}; got {gap_fill!r}")
    entries = _json_member(document, "storms", where)
    if not isinstance(entries, list) or len(entries) != len(storms):
        raise ValueError(f"{where}.storms must be an array of one entry per storm ({len(storms)})")
    located = []
    for index, entry in enumerate(entries):
        label = f"{where}.storms[{index}]"
        if not isinstance(entry, dict):
            raise ValueError(f"{label} must be a JSON object")
        codec: dict[str, Any] = {}
        if encoded:
            codec["codec"] = _json_member(entry, "codec", label)
            if codec["codec"] not in _ENCODED_CODECS:
                raise ValueError(f"{label}.codec must be one of {_ENCODED_CODECS}; got {codec['codec']!r}")
            codec["encoded_bytes"] = _json_member(entry, "encoded_bytes", label)
            if codec["codec"] == "zstd-u16":
                codec["scale"] = _json_member(entry, "scale", label)
            elif entry.get("scale") is not None:
                raise ValueError(f"{label}.scale belongs only to a zstd-u16 block")
        try:
            storm = BlobTemperatureStorm(_json_member(entry, "offset", label), _json_member(entry, "days", label),
                                         _json_date(_json_member(entry, "start", label), label), **codec)
        except ValueError as error:
            raise ValueError(f"{label}: {error}") from None
        if storm.start != block_start(storms[index].storm_date, antecedent):
            raise ValueError(f"{label}.start ({storm.start.isoformat()}) is not 00:00 of the day holding the storm's "
                             "event window start")
        if storm.days > days:
            raise ValueError(f"{label}.days ({storm.days}) exceeds {where}.days ({days})")
        located.append(storm)
    return BlobTemperature(antecedent, days, tuple(located), fingerprint, inputs, generator, version,
                           gap_fill=gap_fill)


def _temperature_stream(content_fingerprint: str, antecedent_hours: int, days: int, storm_count: int
                        ) -> CanonicalStream:
    """Open the canonical stream of a temperature fingerprint (contracts Section 9.8)."""
    stream = CanonicalStream()
    stream.text(TEMPERATURE_FINGERPRINT_MAGIC)
    stream.text(content_fingerprint)
    stream.int32(antecedent_hours)
    stream.int32(days)
    stream.int32(storm_count)
    return stream


def _stream_temperature_storm(stream: CanonicalStream, start: datetime, days: int, rows: int, columns: int) -> None:
    """Append one storm's block start ticks, dimensions and value count; its float32 bytes come next."""
    stream.int64(dotnet_ticks(start))
    for value in (days, rows, columns, days * rows * columns):
        stream.int32(value)


@dataclass(frozen=True, eq=False)
class BlobHeader:
    """Header of a catalog blob: the catalog content it describes and the content fingerprint.

    ``read_blob_header`` builds headers from files, and the writers return the header they
    wrote.

    Parameters
    ----------
    version : str
        Contract version the blob was written under, for example ``"1.2"``.
    payload_offset : int
        Byte offset ``P`` of the payload from the start of the file.
    grid : stochastics.geometry.Grid
        Grid shared by every storm footprint.
    record_years : float
        Length of the record the storms were identified in, in years.
    duration_hours : float
        Storm duration used to identify the storms, in hours.
    time_separation_hours : float
        Separation used to keep identified storms distinct, in hours.
    arrival_rate : float
        Arrival rate of catalog storms, in storms per year.
    arrival_rate_source : str
        Provenance of the arrival rate: ``"record_count"``, ``"calibrated"``, or
        ``"user_specified"``.
    storms : tuple of BlobStorm
        Storm entries in catalog order.
    content_fingerprint : str
        Content fingerprint of the catalog, 64 lower-case hexadecimal characters.
    provenance : dict
        The header's provenance object as written, including members this module does not
        interpret.
    nominal_occurrence : PayloadSpan or None
        Location of the nominal-occurrence grid, or None when the catalog has none.
    climatology_adjustment : PayloadSpan or None
        Location of the climatology-adjustment grid, or None when the catalog has none.
    data_valid : PayloadSpan or None
        Location of the data-validity grid, with 1.0 for cells that hold observations and
        0.0 for cells that do not, or None when the blob has none.
    metadata_sha256 : str or None, default None
        Version 1.2 header integrity digest; None for legacy blobs without it.
    data_valid_sha256 : str or None, default None
        SHA-256 of raw little-endian float64 validity bytes, when protected.
    temperature : BlobTemperature or None, default None
        The daily-mean temperature blocks of a version 2.0 blob, or of a 3.0 blob that carries them;
        None for every 1.x blob.
    codec : {"float32", "zstd-u16", "zstd-f32"}, default "float32"
        The precipitation codec: ``"float32"`` for every 1.x and 2.0 blob, a compressed codec for a
        3.0 blob (``BLOB_CODECS``).
    """

    version: str
    payload_offset: int
    grid: Grid
    record_years: float
    duration_hours: float
    time_separation_hours: float
    arrival_rate: float
    arrival_rate_source: str
    storms: tuple[BlobStorm, ...]
    content_fingerprint: str
    provenance: dict[str, Any]
    nominal_occurrence: PayloadSpan | None
    climatology_adjustment: PayloadSpan | None
    data_valid: PayloadSpan | None
    metadata_sha256: str | None = None
    data_valid_sha256: str | None = None
    temperature: BlobTemperature | None = None
    codec: str = "float32"

    def top_storm_indices(self, count: int) -> list[int]:
        """Return the catalog indices of the storms with the largest source basin-average depths.

        The selection is ``StormCatalog.truncate_to_top``: storms ordered by
        ``source_basin_average_depth`` from largest to smallest, ties broken by the smaller
        catalog index, and the first ``count`` kept.

        Parameters
        ----------
        count : int
            Number of storms to keep, from 1 to the number of storms.

        Returns
        -------
        list of int
            The kept catalog indices in ascending order, which is catalog order.

        Raises
        ------
        ValueError
            If ``count`` is not an integer from 1 to the number of storms.
        """
        total = len(self.storms)
        keep = _integer(count, "count", 1, max(total, 1))
        if keep > total:
            raise ValueError(f"count must lie in [1, {total}]; got {keep}.")
        return _top_indices([storm.source_basin_average_depth for storm in self.storms], keep)

    def resident_bytes(self, top: int | None = None) -> int:
        """Return the resident-size estimate of the catalog that ``load_blob`` builds.

        The estimate is ``StormCatalog.resident_memory_estimate_bytes``: 4 bytes
        per depth value of the loaded storms plus 8 bytes per value of the nominal-occurrence
        and climatology-adjustment grids. The Python process needs a further buffer as large
        as the largest block while it loads.

        Parameters
        ----------
        top : int, optional
            Number of deepest storms to load, as in ``load_blob``. None, the default, counts
            every storm.

        Returns
        -------
        int
            The estimate, in bytes.

        Raises
        ------
        ValueError
            If ``top`` is not None and not an integer from 1 to the number of storms.
        """
        indices = range(len(self.storms)) if top is None else self.top_storm_indices(top)
        grids = sum(span.nbytes for span in (self.nominal_occurrence, self.climatology_adjustment)
                    if span is not None)
        return sum(self.storms[index].block_bytes for index in indices) + grids


_GRID_KEYS = ("origin_x", "origin_y", "cell_width", "cell_height", "rows", "columns", "crs_token")
_STORM_VALUE_KEYS = ("step_hours", "exposure_years", "source_basin_average_depth", "source_row", "source_column",
                     "footprint_row", "footprint_column", "steps", "rows", "columns", "block_offset")


def _byte_view(array: np.ndarray) -> np.ndarray:
    """Return the bytes of a C-contiguous array as a flat uint8 view, without copying."""
    return array.reshape(-1).view(np.uint8)


def _stream_prefix(grid: Grid, record_years: float, arrival_rate: float, arrival_rate_source: str,
                   duration_hours: float, time_separation_hours: float) -> CanonicalStream:
    """Start the content-fingerprint stream with every field that precedes the optional grids."""
    return _stream_start((grid.origin_x, grid.origin_y, grid.cell_width, grid.cell_height, grid.rows, grid.columns,
                          grid.crs), record_years, arrival_rate, ARRIVAL_RATE_SOURCES.index(arrival_rate_source),
                         duration_hours, time_separation_hours)


def _stream_grid_presence(stream: CanonicalStream, count: int | None) -> None:
    """Append an optional grid's presence byte and, when the grid is present, its int32 value count."""
    _catalog_grid_presence(stream, count)


def _stream_storm_fields(stream: CanonicalStream, storm: BlobStorm) -> None:
    """Append one storm's metadata and its block's int32 value count; the block's bytes come next."""
    _stream_storm(stream, dotnet_ticks(storm.storm_date), storm.step_hours, storm.exposure_years,
                  storm.source_basin_average_depth, storm.source_row, storm.source_column, storm.footprint_row,
                  storm.footprint_column, storm.steps, storm.rows, storm.columns)


def _layout(content: _CatalogContent) -> tuple[BlobStorm, ...]:
    """Return the header entries of assembled storms, their blocks contiguous from the payload start."""
    entries = []
    offset = 0
    for storm, exposure in zip(content.storms, content.exposure_years):
        steps, rows, columns = storm.block.shape
        entry = BlobStorm(storm.storm_date, storm.step_hours, exposure, storm.source_basin_average_depth,
                          storm.source_row, storm.source_column, storm.footprint_row, storm.footprint_column,
                          steps, rows, columns, offset, storm.source_rank)
        entries.append(entry)
        offset += entry.block_bytes
    return tuple(entries)


def catalog_fingerprint(grid: Grid, storms: Sequence[StormBlock], record_years: float, *,
                        duration_hours: float = 72.0, time_separation_hours: float | None = None,
                        arrival_rate: float | None = None, arrival_rate_source: str = "record_count",
                        nominal_occurrence: np.ndarray | None = None,
                        climatology_adjustment: np.ndarray | None = None) -> str:
    """Compute the content fingerprint of storm blocks held in memory.

    The result is the content fingerprint of the catalog that
    ``stochastics.gridded.assemble.assemble_catalog`` builds from the same arguments, and
    the ``content_fingerprint`` that ``write_blob`` records for them: the SHA-256 digest of
    the canonical little-endian stream of the grid, the arrival-rate model, the optional
    grids, and every storm's metadata and block, in catalog order.

    Parameters
    ----------
    grid : stochastics.geometry.Grid
        Grid shared by every storm footprint.
    storms : sequence of StormBlock
        Storms in any order, at least one; they are hashed in catalog order.
    record_years : float
        Length of the record the storms were identified in, in years; finite and positive.
    duration_hours : float, default 72.0
        Storm duration used to identify the storms, in hours; finite.
    time_separation_hours : float, optional
        Separation used to keep identified storms distinct, in hours; finite. None, the
        default, uses ``duration_hours``.
    arrival_rate : float, optional
        Arrival rate, in storms per year; finite. None, the default, uses the storm count
        divided by ``record_years``.
    arrival_rate_source : {"record_count", "calibrated", "user_specified"}, default "record_count"
        Provenance of the arrival rate. ``"record_count"`` is required when
        ``arrival_rate`` is None and not allowed otherwise.
    nominal_occurrence : numpy.ndarray, optional
        Nominal-occurrence grid, as a ``(rows, columns)`` array or a flat row-major array.
    climatology_adjustment : numpy.ndarray, optional
        Climatology-adjustment grid, in the layouts of ``nominal_occurrence``.

    Returns
    -------
    str
        The fingerprint, 64 lower-case hexadecimal characters.

    Raises
    ------
    ValueError
        If the content is invalid in the ways that
        ``stochastics.gridded.assemble.assemble_catalog`` rejects.

    See Also
    --------
    blob_fingerprint : Recompute the fingerprint from a blob file.

    Notes
    -----
    Section 9.3, "Content fingerprint", of the forcing contracts specifies the canonical
    stream. Blocks are hashed as the float32 values a catalog stores, so float64 depths are
    rounded to float32 first, as ``make_storm`` rounds them.
    """
    content = _catalog_content(grid, storms, record_years, duration_hours, time_separation_hours, arrival_rate,
                               arrival_rate_source, nominal_occurrence, climatology_adjustment)
    stream = _stream_prefix(content.grid, content.record_years, content.arrival_rate, content.arrival_rate_source,
                            content.duration_hours, content.time_separation_hours)
    for values in (content.nominal_occurrence, content.climatology_adjustment):
        _stream_grid_presence(stream, None if values is None else int(values.size))
        if values is not None:
            stream.raw(_byte_view(values))
    entries = _layout(content)
    stream.int32(len(entries))
    for storm, entry in zip(content.storms, entries):
        _stream_storm_fields(stream, entry)
        stream.raw(_byte_view(storm.block))
    return stream.hexdigest()


def _reject_constant(name: str) -> None:
    """Reject the JSON extensions NaN, Infinity, and -Infinity."""
    raise ValueError(f"the header holds the non-finite number {name}")


def _json_member(document: dict[str, Any], name: str, where: str) -> Any:
    """Return a required member of a JSON object, or raise ValueError naming it."""
    if name not in document:
        raise ValueError(f"{where} lacks the member {name!r}")
    return document[name]


def _json_object(document: dict[str, Any], name: str, where: str) -> dict[str, Any]:
    """Return a required member that is a JSON object."""
    value = _json_member(document, name, where)
    if not isinstance(value, dict):
        raise ValueError(f"{where}.{name} must be a JSON object; got {value!r}")
    return value


def _json_float(document: dict[str, Any], name: str, where: str) -> float:
    """Return a required member that is a finite JSON number, as a float."""
    value = _json_member(document, name, where)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{where}.{name} must be a JSON number; got {value!r}")
    try:
        return _finite(value, f"{where}.{name}")
    except OverflowError:
        raise ValueError(f"{where}.{name} is too large for a binary64 value") from None


def _json_date(value: object, where: str) -> datetime:
    """Parse a storm date written as ``YYYY-MM-DDTHH:MM:SS``."""
    if isinstance(value, str):
        try:
            parsed = datetime.strptime(value, "%Y-%m-%dT%H:%M:%S")
        except ValueError:
            parsed = None
        if parsed is not None and parsed.isoformat(timespec="seconds") == value:
            return parsed
    raise ValueError(f"{where}.storm_date must be text in the layout YYYY-MM-DDTHH:MM:SS; got {value!r}")


def _json_span(document: dict[str, Any], name: str, required: bool) -> PayloadSpan | None:
    """Return an optional grid location, which is null or an object with ``offset`` and ``count``."""
    if name not in document:
        if required:
            raise ValueError(f"header lacks the member {name!r}")
        return None
    value = document[name]
    if value is None:
        return None
    if not isinstance(value, dict):
        raise ValueError(f"header.{name} must be null or an object with offset and count; got {value!r}")
    return PayloadSpan(_json_member(value, "offset", f"header.{name}"), _json_member(value, "count", f"header.{name}"))


def _parse_header(document: object, source: Path, payload_offset: int, file_size: int) -> BlobHeader:
    """Check a decoded header object against the contract and the file size, and build the header."""
    if not isinstance(document, dict):
        raise ValueError(f"The header of {source} is not a JSON object.")
    contract = document.get("contract")
    if contract != BLOB_CONTRACT:
        raise ValueError(f"{source} names contract {contract!r}; expected {BLOB_CONTRACT!r}.")
    version = document.get("version")
    match = _VERSION.fullmatch(version) if isinstance(version, str) else None
    if match is None or match.group(1) not in _READABLE_MAJORS:
        raise ValueError(f"{source} has contract version {version!r}; this reader implements major versions "
                         f"{' and '.join(_READABLE_MAJORS)}.")
    major = match.group(1)
    try:
        codec = "float32"
        if major == "3":
            codec = _json_member(document, "codec", "header")
            if codec not in _ENCODED_CODECS:
                raise ValueError(f"header.codec must be one of {_ENCODED_CODECS}; got {codec!r}")
        elif "codec" in document:
            raise ValueError("a version 1 or 2 header cannot carry the codec member of version 3")
        grid_document = _json_object(document, "grid", "header")
        grid = _grid_from_fields(*(_json_member(grid_document, key, "header.grid") for key in _GRID_KEYS))
        record_years = _json_float(document, "record_years", "header")
        duration_hours = _json_float(document, "duration_hours", "header")
        time_separation_hours = _json_float(document, "time_separation_hours", "header")
        rate_document = _json_object(document, "arrival_rate", "header")
        arrival_rate = _json_float(rate_document, "value", "header.arrival_rate")
        rate_source = _json_member(rate_document, "source", "header.arrival_rate")
        if not isinstance(rate_source, str) or rate_source not in ARRIVAL_RATE_SOURCES:
            raise ValueError(f"header.arrival_rate.source must be one of {ARRIVAL_RATE_SOURCES}; got {rate_source!r}")
        spans = {name: _json_span(document, name, required)
                 for name, required in (("nominal_occurrence", True), ("climatology_adjustment", True),
                                        ("data_valid", False))}
        storm_documents = _json_member(document, "storms", "header")
        if not isinstance(storm_documents, list):
            raise ValueError("header.storms must be a JSON array")
        storms = []
        for index, entry in enumerate(storm_documents):
            label = f"header.storms[{index}]"
            if not isinstance(entry, dict):
                raise ValueError(f"{label} must be a JSON object")
            try:
                encoding: dict[str, Any] = {}
                if codec != "float32":
                    encoding["encoded_bytes"] = _json_member(entry, "encoded_bytes", label)
                    if codec == "zstd-u16":
                        encoding["scale"] = _json_member(entry, "scale", label)
                    elif entry.get("scale") is not None:
                        raise ValueError("scale belongs only to a zstd-u16 block")
                storms.append(BlobStorm(_json_date(_json_member(entry, "storm_date", label), label),
                                        *(_json_member(entry, key, label) for key in _STORM_VALUE_KEYS),
                                        entry.get("source_rank"), **encoding))
            except ValueError as error:
                raise ValueError(f"{label}: {error}") from None
        fingerprint = _json_member(document, "content_fingerprint", "header")
        if not is_sha256(fingerprint):
            raise ValueError(f"header.content_fingerprint must be 64 lower-case hexadecimal characters; "
                             f"got {fingerprint!r}")
        provenance = _json_object(document, "provenance", "header")
        temperature = None
        if major == "2":
            temperature = _parse_temperature(_json_member(document, "temperature", "header"), storms)
        elif major == "3":
            if document.get("temperature") is not None:
                temperature = _parse_temperature(document["temperature"], storms, encoded=True)
        elif "temperature" in document:
            raise ValueError("a version 1 header cannot carry the temperature member of version 2")
    except ValueError as error:
        raise ValueError(f"The header of {source} is invalid: {error}.") from None
    if rate_source == "record_count" and (record_years == 0.0 or arrival_rate != len(storms) / record_years):
        raise ValueError(f"The header of {source} declares a record_count arrival rate of {arrival_rate!r}, which "
                         f"is not the storm count {len(storms)} divided by record_years {record_years!r}.")
    data_valid = spans["data_valid"]
    if data_valid is not None and data_valid.count != grid.rows * grid.columns:
        raise ValueError(f"The data_valid grid of {source} holds {data_valid.count} values; the grid has "
                         f"{grid.rows * grid.columns} cells.")
    payload_bytes = file_size - payload_offset
    if payload_bytes < 0:
        raise ValueError(f"{source} ends inside its header; the blob is truncated.")
    for index, storm in enumerate(storms):
        if storm.block_offset + storm.payload_bytes > payload_bytes:
            raise ValueError(f"The block of storm {index} of {source} ends past the end of the file; the blob is "
                             "truncated.")
    for name, span in spans.items():
        if span is not None and span.offset + span.nbytes > payload_bytes:
            raise ValueError(f"The {name} grid of {source} ends past the end of the file; the blob is truncated.")
    if temperature is not None:
        for index, (storm, entry) in enumerate(zip(storms, temperature.storms)):
            if entry.offset + entry.payload_bytes(storm) > payload_bytes:
                raise ValueError(f"The temperature block of storm {index} of {source} ends past the end of the file; "
                                 "the blob is truncated.")
    return BlobHeader(str(version), payload_offset, grid, record_years, duration_hours, time_separation_hours,
                      arrival_rate, rate_source, tuple(storms), fingerprint, dict(provenance),
                      spans["nominal_occurrence"], spans["climatology_adjustment"], data_valid,
                      document.get("metadata_sha256"), document.get("data_valid_sha256"), temperature, codec)


def read_blob_header(path: str | os.PathLike[str]) -> BlobHeader:
    """Read and check the header of a catalog blob.

    The magic, the contract identifier, and the contract's major version are checked; every
    member the reader needs must be present with the right JSON type, and unknown members are
    ignored; and every storm block and grid the header locates must lie inside the file. The
    payload is not read, so the content fingerprint is not checked: ``verify_blob`` checks it
    in bounded memory, and ``load_blob`` checks it while loading.

    Parameters
    ----------
    path : str or os.PathLike
        Path of the blob file.

    Returns
    -------
    BlobHeader
        The parsed header.

    Raises
    ------
    OSError
        If the file cannot be read.
    ValueError
        If the file does not start with the magic; names another contract or a major version
        other than 1, 2 and 3; holds a header that is not UTF-8 JSON, uses NaN or an infinity, or
        lacks or mistypes a member (a 2.0 header must carry ``temperature``, a 1.x header must
        not; a 3.0 header must carry a compressed ``codec`` and every storm entry its frame's
        ``encoded_bytes`` and, for ``"zstd-u16"``, its float32 ``scale``, and a 1.x or 2.0 header
        must not carry ``codec``); declares a ``"record_count"`` arrival rate other than the storm
        count divided by ``record_years``; or ends before a block, grid or temperature block it
        locates.

    Notes
    -----
    The reserved bytes 12 to 15 and the spaces that pad the header JSON are not checked.
    """
    source = Path(path)
    with open(source, "rb") as handle:
        preamble = handle.read(_PREAMBLE.size)
        if len(preamble) < _PREAMBLE.size or preamble[:8] != BLOB_MAGIC:
            raise ValueError(f"{source} is not a catalog blob: it does not start with {BLOB_MAGIC!r}.")
        _, length, _ = _PREAMBLE.unpack(preamble)
        file_size = os.fstat(handle.fileno()).st_size
        if _PREAMBLE.size + length > file_size:
            raise ValueError(f"{source} ends inside its header; the blob is truncated.")
        text = handle.read(length)
    if len(text) < length:
        raise ValueError(f"{source} ends inside its header; the blob is truncated.")
    try:
        document = json.loads(text.decode("utf-8"), parse_constant=_reject_constant)
    except (UnicodeDecodeError, ValueError) as error:
        raise ValueError(f"The header of {source} is not valid UTF-8 JSON: {error}.") from None
    header = _parse_header(document, source, _PREAMBLE.size + -(-length // 8) * 8, file_size)
    required = tuple(map(int, header.version.split("."))) >= (1, 2)
    digest = header.metadata_sha256
    if required or digest is not None:
        if not is_sha256(digest):
            raise BlobIntegrityError(f"The metadata_sha256 of {source} is missing or malformed.")
        pattern = rb'("metadata_sha256"\s*:\s*")([0-9a-f]{64})(")'
        matches = [match for match in re.finditer(pattern, text) if match.group(2).decode() == digest]
        if len(matches) != 1:
            raise BlobIntegrityError(f"The metadata checksum field of {source} is ambiguous.")
        match = matches[0]
        normalized = text[:match.start(2)] + b"0" * 64 + text[match.end(2):]
        if hashlib.sha256(normalized).hexdigest() != digest:
            raise BlobIntegrityError(f"The metadata of {source} does not match its metadata_sha256.")
    if required or header.data_valid_sha256 is not None:
        if (header.data_valid is None and header.data_valid_sha256 is not None
                or header.data_valid is not None and not is_sha256(header.data_valid_sha256)):
            raise BlobIntegrityError(f"The data_valid_sha256 of {source} is missing or malformed.")
    return header


def _read_region(handle: BinaryIO, offset: int, target: np.ndarray, source: Path) -> None:
    """Fill a uint8 array with the file bytes that start at ``offset``, or raise ValueError when the file ends."""
    handle.seek(offset)
    view = memoryview(target)
    filled = 0
    while filled < len(view):
        count = handle.readinto(view[filled:])
        if not count:
            raise ValueError(f"{source} ends before byte {offset + len(view)}; the blob is truncated.")
        filled += count


def _zstd() -> Any:
    """Import ``zstandard`` (the ``gridded`` extra), which the compressed codecs need, or raise ImportError."""
    try:
        import zstandard  # noqa: PLC0415 - only blobs with a compressed codec need it
    except ImportError as error:  # pragma: no cover - only without the gridded extra
        raise ImportError('Catalog blobs with the zstd-u16 or zstd-f32 codec need zstandard; install '
                          '"hydrostochastics[gridded]".') from error
    return zstandard


def _compressor() -> Any:
    """Return the zstd compressor of the encoded codecs: one deterministic frame per block, with size and checksum."""
    return _zstd().ZstdCompressor(level=_ZSTD_LEVEL, write_checksum=True, write_content_size=True)


def _scaled(counts: np.ndarray, scale: float | np.float32, out: np.ndarray | None = None) -> np.ndarray:
    """Return the zstd-u16 decode ``counts.astype(np.float32) * np.float32(scale)``, into ``out`` when given."""
    return np.multiply(counts, np.float32(scale), out=out, dtype=np.float32)


def _bits_equal(left: np.ndarray, right: np.ndarray) -> bool:
    """Return whether two float32 arrays hold the same bit patterns (so -0.0 differs from 0.0 and NaN matches NaN)."""
    return left.shape == right.shape and np.array_equal(left.view(np.uint32), right.view(np.uint32))


def _counts_at(values: np.ndarray, scale: np.float32) -> np.ndarray | None:
    """Return the uint16 counts whose zstd-u16 decode at ``scale`` is ``values`` bit for bit, or None."""
    quotients = np.rint(values.astype(np.float64) / float(scale))
    if quotients.size and not 0.0 <= quotients.max() <= _COUNT_MAX:
        return None
    counts = quotients.astype("<u2")
    return counts if _bits_equal(_scaled(counts, scale), values) else None


def _exact_counts(values: np.ndarray, scale: np.float32 | None, label: str) -> tuple[np.ndarray, np.float32]:
    """Return the uint16 counts and float32 scale whose zstd-u16 decode is a flat float32 block, or raise ValueError.

    With ``scale`` the counts are those of that scale. Without it the scale is derived. A rough scale (the
    smallest positive value, then the smallest step between distinct values, each divided by 1 to
    ``_SCALE_DIVISORS``) gives the count of the largest value, and that value over its count, rounded to
    float32, and its two float32 neighbours are the candidates; each is tried on a sample of the distinct
    positive values, then on all of them, then on the whole block, and the first that reproduces the block is
    the scale. A block of zeros takes the scale 1.0. A block whose smallest count is larger than
    ``_SCALE_DIVISORS`` may not be found: the caller then passes the scale.
    """
    def refuse(reason: str) -> ValueError:
        return ValueError(f"{label} cannot be stored with the zstd-u16 codec: {reason}. A zstd-u16 block must be "
                          "exactly uint16 counts times one float32 scale; pass the scale of its counts, or write the "
                          "zstd-f32 or float32 codec, which store any float32 block.")

    if not np.isfinite(values).all():
        raise refuse("it holds NaN or an infinity")
    if np.signbit(values).any():
        raise refuse("it holds a negative value or -0.0")
    if scale is not None:
        counts = _counts_at(values, scale)
        if counts is None:
            raise refuse(f"its values are not counts from 0 to {_COUNT_MAX} times the scale {float(scale)!r}")
        return counts, scale
    distinct = np.unique(values[values > 0])
    if distinct.size == 0:
        return np.zeros(values.size, dtype="<u2"), np.float32(1.0)
    smallest, largest, tried = float(distinct[0]), float(distinct[-1]), set()
    bases = [smallest] + ([float(np.diff(distinct.astype(np.float64)).min())] if distinct.size > 1 else [])
    # A cheap first test of each candidate: an even sample of the distinct values, with the smallest and largest.
    probe = np.unique(np.concatenate((distinct[::max(1, distinct.size // 64)], distinct[-1:])))
    for base in bases:
        for divisor in range(1, _SCALE_DIVISORS + 1):
            top = round(largest / (base / divisor))
            if top > _COUNT_MAX:
                break  # larger divisors give larger counts
            if top < 1:
                continue
            nearest = np.float32(largest / top)
            for candidate in (nearest, np.nextafter(nearest, np.float32(0.0)),
                              np.nextafter(nearest, np.float32(np.inf))):
                if not candidate > 0 or float(candidate) in tried:
                    continue
                tried.add(float(candidate))
                if _counts_at(probe, candidate) is not None and _counts_at(distinct, candidate) is not None:
                    counts = _counts_at(values, candidate)
                    if counts is not None:
                        return counts, candidate
    raise refuse(f"no float32 scale derived from its smallest positive value {smallest!r} or its smallest step "
                 f"between values (as 1 to {_SCALE_DIVISORS} counts) reproduces it")


def _decode_frame(frame: Any, codec: str, scale: float | None, count: int, out: np.ndarray | None,
                  what: str) -> np.ndarray:
    """Decode one zstd frame of ``count`` values into flat little-endian float32 (``out[:count]`` when given)."""
    zstandard = _zstd()
    expected = (2 if codec == "zstd-u16" else 4) * count
    try:
        if not zstandard.get_frame_parameters(frame).has_checksum:
            raise BlobIntegrityError(f"{what} carries no zstd content checksum, which every frame of a 3.0 blob carries.")
        declared = zstandard.frame_content_size(frame)
        if declared != expected:
            raise BlobIntegrityError(f"{what} declares {declared} decompressed bytes; its {count} values in the "
                                     f"{codec} codec are {expected} bytes.")
        # The region is exactly one frame (contracts Section 9.9): bytes after it are refused.
        raw = zstandard.ZstdDecompressor().decompress(frame, max_output_size=expected, allow_extra_data=False)
    except zstandard.ZstdError as error:
        raise BlobIntegrityError(f"{what} is not exactly one valid zstd frame ({error}).") from None
    if len(raw) != expected:
        raise BlobIntegrityError(f"{what} decompressed to {len(raw)} bytes; its {count} values in the {codec} codec "
                                 f"are {expected} bytes.")
    target = np.empty(count, dtype="<f4") if out is None else out[:count]
    if codec == "zstd-u16":
        _scaled(np.frombuffer(raw, dtype="<u2"), scale, target)
    else:
        target[...] = np.frombuffer(raw, dtype="<f4")
    return target


def _read_frame(handle: BinaryIO, offset: int, nbytes: int, source: Path) -> np.ndarray:
    """Read the ``nbytes`` bytes of one zstd frame that starts at file byte ``offset``."""
    frame = np.empty(nbytes, dtype=np.uint8)
    _read_region(handle, offset, frame, source)
    return frame


DECODED_CACHE_BYTES = 1 << 30
"""The default decoded bytes an on-demand load of a compressed blob keeps cached (``load_blob(mapped=True)``)."""


class _FrameCache:
    """The decoded blocks of one compressed blob, least recently used first out, at most ``capacity`` bytes.

    A block is decoded when it is first asked for and kept while it is among the most recently used that fit; a block
    larger than the capacity is decoded and returned but not kept. Every block is read-only, so a dropped block a
    caller still holds keeps its values. Each decode reads the frame with a handle of its own and checks the frame's
    declared size and its zstd content checksum, so a corrupted frame is refused when it is read. The file is the one
    loaded: its absolute path is kept, and each decode refuses a file whose size, modification time or file identity
    has changed since. Thread-safe: two threads asking for the same uncached block may both decode it. A pickled cache
    keeps the file and its identity and starts empty.
    """

    def __init__(self, source: Path, capacity: int) -> None:
        self._source = Path(os.path.abspath(source))
        status = os.stat(self._source)
        self._identity = (status.st_size, status.st_mtime_ns, status.st_ino)
        self._capacity = _integer(capacity, "decoded_cache_bytes", 0, _INT64_MAX)
        self._start()

    def _start(self) -> None:
        """Start with no block cached."""
        self._entries: dict[int, np.ndarray] = {}
        self._held = 0
        self._decodes = 0
        self._lock = threading.Lock()

    def __getstate__(self) -> dict[str, Any]:
        """Pickle the file, its identity and the capacity; the blocks and the lock are not pickled."""
        return {"source": self._source, "identity": self._identity, "capacity": self._capacity}

    def __setstate__(self, state: dict[str, Any]) -> None:
        """Rebuild an empty cache of the same file."""
        self._source, self._identity, self._capacity = state["source"], state["identity"], state["capacity"]
        self._start()

    @property
    def decodes(self) -> int:
        """The number of frames decoded so far (cache misses)."""
        return self._decodes

    def block(self, offset: int, nbytes: int, codec: str, scale: float | None, shape: tuple[int, ...],
              what: str) -> np.ndarray:
        """Return the read-only block of the frame at file byte ``offset``, decoding it on a miss."""
        with self._lock:
            values = self._entries.pop(offset, None)
            if values is not None:
                self._entries[offset] = values  # most recently used last
                return values
        count = int(np.prod(shape))
        with open(self._source, "rb", buffering=0) as handle:
            status = os.fstat(handle.fileno())
            if (status.st_size, status.st_mtime_ns, status.st_ino) != self._identity:
                raise BlobIntegrityError(f"{self._source} has changed since it was loaded; load it again.")
            frame = _read_frame(handle, offset, nbytes, self._source)
        values = _decode_frame(frame, codec, scale, count, None, what).reshape(shape)
        values.setflags(write=False)
        with self._lock:
            self._decodes += 1
            if offset not in self._entries and values.nbytes <= self._capacity:
                self._entries[offset] = values
                self._held += values.nbytes
                while self._held > self._capacity:
                    oldest = next(iter(self._entries))
                    self._held -= self._entries.pop(oldest).nbytes
        return values


class _EncodedBlock:
    """A block of a compressed blob read on demand: what a storm (or its temperature) holds instead of an array.

    ``array()`` returns the decoded read-only float32 block through the blob's ``_FrameCache``; ``np.asarray`` gives
    the same array, and ``shape``, ``ndim``, ``size`` and ``dtype`` are known without decoding.
    """

    __slots__ = ("_cache", "_offset", "_nbytes", "_codec", "_scale", "_what", "shape")

    dtype = np.dtype("<f4")

    def __init__(self, cache: _FrameCache, offset: int, nbytes: int, codec: str, scale: float | None,
                 shape: tuple[int, ...], what: str) -> None:
        self._cache, self._offset, self._nbytes, self._codec, self._scale = cache, offset, nbytes, codec, scale
        self._what, self.shape = what, tuple(int(n) for n in shape)

    @property
    def ndim(self) -> int:
        """The number of dimensions."""
        return len(self.shape)

    @property
    def size(self) -> int:
        """The number of values."""
        return int(np.prod(self.shape))

    def array(self) -> np.ndarray:
        """Return the decoded read-only block."""
        return self._cache.block(self._offset, self._nbytes, self._codec, self._scale, self.shape, self._what)

    def __array__(self, dtype: Any = None, copy: bool | None = None) -> np.ndarray:
        """Return the decoded block for ``np.asarray`` (a copy when another dtype is asked for)."""
        values = self.array()
        if dtype is not None and np.dtype(dtype) != values.dtype:
            return values.astype(dtype)
        return values.copy() if copy else values


def _encoded_storm_block(cache: _FrameCache, header: BlobHeader, index: int) -> _EncodedBlock:
    """Return storm ``index``'s depth block of a compressed blob, read on demand."""
    storm = header.storms[index]
    return _EncodedBlock(cache, header.payload_offset + storm.block_offset, int(storm.encoded_bytes), header.codec,
                         storm.scale, storm.shape, f"The block of storm {index} of {cache._source}")


def _encoded_temperature_block(cache: _FrameCache, header: BlobHeader, index: int) -> _EncodedBlock:
    """Return storm ``index``'s temperature block of a compressed blob, read on demand."""
    assert header.temperature is not None
    storm, entry = header.storms[index], header.temperature.storms[index]
    return _EncodedBlock(cache, header.payload_offset + entry.offset, int(entry.encoded_bytes), str(entry.codec),
                         entry.scale, (entry.days, storm.rows, storm.columns),
                         f"The temperature block of storm {index} of {cache._source}")


def _read_block(handle: BinaryIO, header: BlobHeader, index: int, source: Path,
                out: np.ndarray | None = None) -> np.ndarray:
    """Return storm ``index``'s block as flat little-endian float32 values, decoded when it is compressed.

    The values are read (or decoded) into ``out[:value_count]`` when ``out`` is given, and into a new array
    otherwise; memory holds one block and, for a compressed block, its frame and decompressed bytes.
    """
    storm = header.storms[index]
    count = storm.value_count
    if storm.encoded_bytes is None:
        values = np.empty(count, dtype="<f4") if out is None else out[:count]
        _read_region(handle, header.payload_offset + storm.block_offset, _byte_view(values), source)
        return values
    frame = _read_frame(handle, header.payload_offset + storm.block_offset, storm.encoded_bytes, source)
    return _decode_frame(frame, header.codec, storm.scale, count, out, f"The block of storm {index} of {source}")


def _read_temperature_block(handle: BinaryIO, header: BlobHeader, index: int, source: Path,
                            out: np.ndarray | None = None) -> np.ndarray:
    """Return storm ``index``'s temperature block as flat little-endian float32 values, decoded when compressed."""
    assert header.temperature is not None
    storm, entry = header.storms[index], header.temperature.storms[index]
    count = entry.value_count(storm)
    if entry.codec is None:
        values = np.empty(count, dtype="<f4") if out is None else out[:count]
        _read_region(handle, header.payload_offset + entry.offset, _byte_view(values), source)
        return values
    assert entry.encoded_bytes is not None
    frame = _read_frame(handle, header.payload_offset + entry.offset, entry.encoded_bytes, source)
    return _decode_frame(frame, entry.codec, entry.scale, count, out,
                         f"The temperature block of storm {index} of {source}")


def _temperature_blocks(source: Path, header: BlobHeader, indices: Iterable[int] | None = None
                        ) -> Iterator[np.ndarray]:
    """Yield the ``(days, rows, columns)`` temperature blocks of the given storms (every storm by default).

    A float32 block is a read-only memory map of the file, as before; a compressed block is decoded into an
    array of its own, one block at a time.
    """
    layout = header.temperature
    assert layout is not None
    chosen = range(len(header.storms)) if indices is None else indices
    with open(source, "rb", buffering=0) as handle:
        for index in chosen:
            storm, entry = header.storms[index], layout.storms[index]
            shape = (entry.days, storm.rows, storm.columns)
            if entry.codec is None:
                yield np.memmap(source, dtype="<f4", mode="r", offset=header.payload_offset + entry.offset,
                                shape=shape)
            else:
                yield _read_temperature_block(handle, header, index, source).reshape(shape)


def _stream_region(stream: CanonicalStream, handle: BinaryIO, offset: int, nbytes: int, buffer: np.ndarray,
                   source: Path) -> None:
    """Hash ``nbytes`` file bytes from ``offset`` in chunks no larger than ``buffer``."""
    handle.seek(offset)
    view = memoryview(buffer)
    remaining = nbytes
    while remaining:
        count = handle.readinto(view[:min(remaining, len(view))])
        if not count:
            raise ValueError(f"{source} ends before byte {offset + nbytes}; the blob is truncated.")
        stream.raw(view[:count])
        remaining -= count


def _fingerprint_file(header: BlobHeader, source: Path, chunk_bytes: int) -> str:
    """Recompute a blob's content fingerprint from its file in chunks of at most ``chunk_bytes`` bytes."""
    size = _integer(chunk_bytes, "chunk_bytes", 1, _INT64_MAX)
    regions = [storm.block_bytes for storm in header.storms]
    regions += [span.nbytes for span in (header.nominal_occurrence, header.climatology_adjustment) if span is not None]
    buffer = np.empty(max(1, min(size, max(regions, default=1))), dtype=np.uint8)
    stream = _stream_prefix(header.grid, header.record_years, header.arrival_rate, header.arrival_rate_source,
                            header.duration_hours, header.time_separation_hours)
    with open(source, "rb", buffering=0) as handle:
        for span in (header.nominal_occurrence, header.climatology_adjustment):
            _stream_grid_presence(stream, None if span is None else span.count)
            if span is not None:
                _stream_region(stream, handle, header.payload_offset + span.offset, span.nbytes, buffer, source)
        stream.int32(len(header.storms))
        for index, storm in enumerate(header.storms):
            _stream_storm_fields(stream, storm)
            if storm.encoded_bytes is None:
                _stream_region(stream, handle, header.payload_offset + storm.block_offset, storm.block_bytes, buffer,
                               source)
            else:  # a compressed block is hashed as its decoded float32 values, one block in memory
                stream.raw(_byte_view(_read_block(handle, header, index, source)))
    return stream.hexdigest()


def blob_fingerprint(path: str | os.PathLike[str], *, chunk_bytes: int = _DEFAULT_CHUNK_BYTES) -> str:
    """Recompute the content fingerprint of a catalog blob from its file.

    The payload is read once, in chunks of at most ``chunk_bytes`` bytes, and hashed into the
    canonical fingerprint stream in the order that stream defines, so memory use does not grow
    with the catalog. A compressed block (version 3.0) is decoded, one block at a time, and hashed
    as its float32 values, so a compressed blob has the fingerprint of the same storms written as
    float32. For an intact file the result equals the header's
    ``content_fingerprint`` and the ``StormCatalog.ContentFingerprint`` of the catalog that
    ``load_blob`` builds; this function does not compare it with the header.

    Parameters
    ----------
    path : str or os.PathLike
        Path of the blob file.
    chunk_bytes : int, default 8388608
        Largest number of payload bytes read at once; at least 1.

    Returns
    -------
    str
        The recomputed fingerprint, 64 lower-case hexadecimal characters.

    Raises
    ------
    OSError
        If the file cannot be read.
    ValueError
        If ``read_blob_header`` rejects the file, the file ends before a block or grid, or
        ``chunk_bytes`` is not a positive integer.

    See Also
    --------
    verify_blob : Compare the recomputed fingerprint with the header.
    """
    source = Path(path)
    return _fingerprint_file(read_blob_header(source), source, chunk_bytes)


def verify_blob(path: str | os.PathLike[str], *, chunk_bytes: int = _DEFAULT_CHUNK_BYTES) -> BlobHeader:
    """Check that the content of a catalog blob reproduces its header's fingerprint.

    Parameters
    ----------
    path : str or os.PathLike
        Path of the blob file.
    chunk_bytes : int, default 8388608
        Largest number of payload bytes read at once; at least 1.

    Returns
    -------
    BlobHeader
        The header, whose ``content_fingerprint`` the file's content reproduces.

    Raises
    ------
    BlobIntegrityError
        If the fingerprint recomputed from the content differs from the header's
        ``content_fingerprint``.
    OSError
        If the file cannot be read.
    ValueError
        If ``read_blob_header`` rejects the file, the file ends before a block or grid, or
        ``chunk_bytes`` is not a positive integer.

    See Also
    --------
    blob_fingerprint : Recompute the fingerprint without comparing it.
    """
    source = Path(path)
    header = read_blob_header(source)
    recomputed = _fingerprint_file(header, source, chunk_bytes)
    if recomputed != header.content_fingerprint:
        raise BlobIntegrityError(f"The content of {source} has fingerprint {recomputed}, but its header records "
                                 f"{header.content_fingerprint}.")
    if header.data_valid_sha256 is not None:
        digest = hashlib.sha256()
        with source.open("rb") as handle:
            handle.seek(header.payload_offset + header.data_valid.offset)
            remaining = header.data_valid.nbytes
            while remaining:
                data = handle.read(min(remaining, chunk_bytes))
                if not data:
                    raise BlobIntegrityError(f"The data_valid grid of {source} is truncated.")
                digest.update(data)
                remaining -= len(data)
        if digest.hexdigest() != header.data_valid_sha256:
            raise BlobIntegrityError(f"The data_valid grid of {source} does not match its checksum.")
    if header.temperature is not None:
        recomputed = _temperature_fingerprint_file(header, source, chunk_bytes)
        if recomputed != header.temperature.fingerprint:
            raise BlobIntegrityError(f"The temperature of {source} has fingerprint {recomputed}, but its header "
                                     f"records {header.temperature.fingerprint}.")
    return header


def _temperature_fingerprint_file(header: BlobHeader, source: Path, chunk_bytes: int) -> str:
    """Recompute a 2.0 blob's temperature fingerprint from its file in bounded chunks."""
    layout = header.temperature
    assert layout is not None
    size = _integer(chunk_bytes, "chunk_bytes", 1, _INT64_MAX)
    regions = [4 * entry.value_count(storm) for storm, entry in zip(header.storms, layout.storms)]
    buffer = np.empty(max(1, min(size, max(regions, default=1))), dtype=np.uint8)
    stream = _temperature_stream(header.content_fingerprint, layout.antecedent_hours, layout.days, len(header.storms))
    with open(source, "rb", buffering=0) as handle:
        for index, (storm, entry, nbytes) in enumerate(zip(header.storms, layout.storms, regions)):
            _stream_temperature_storm(stream, entry.start, entry.days, storm.rows, storm.columns)
            if entry.codec is None:
                _stream_region(stream, handle, header.payload_offset + entry.offset, nbytes, buffer, source)
            else:  # hashed as the decoded float32 values
                stream.raw(_byte_view(_read_temperature_block(handle, header, index, source)))
    return stream.hexdigest()


def temperature_blocks(path: str | os.PathLike[str], indices: Iterable[int] | None = None) -> Iterator[np.ndarray]:
    """Yield a blob's daily-mean temperature blocks, one at a time, in kelvin.

    A float32 block (version 2.0) is a read-only memory map of the file; a compressed block (version
    3.0) is decoded into an array of its own when its turn comes, so memory holds one block. The
    fingerprint is not checked (``temperature_fingerprint`` recomputes it).

    Parameters
    ----------
    path : str or os.PathLike
        The blob file, of version 2.0 or a 3.0 blob with temperature.
    indices : iterable of int, optional
        The storms whose blocks to read, in the order given. None, the default, reads every storm in
        catalog order.

    Yields
    ------
    numpy.ndarray
        The ``(days, rows, columns)`` float32 block of each storm, NaN where a value is missing.

    Raises
    ------
    ValueError
        If the blob carries no temperature, or ``read_blob_header`` refuses it.
    BlobIntegrityError
        If a compressed block is not a valid frame of its declared size.
    OSError
        If the file cannot be read.

    Examples
    --------
    >>> from stochastics.catalog.blob import temperature_blocks
    >>> first = next(temperature_blocks("catalog.blob"))  # doctest: +SKIP
    """
    source = Path(path)
    header = read_blob_header(source)
    if header.temperature is None:
        raise ValueError(f"{source} is a version {header.version} blob without temperature.")
    yield from _temperature_blocks(source, header, indices)


def temperature_fingerprint(path: str | os.PathLike[str], *, chunk_bytes: int = _DEFAULT_CHUNK_BYTES) -> str:
    """Recompute the temperature fingerprint of a version 2.0 catalog blob from its file.

    The canonical stream (contracts Section 9.8) is the string
    ``TEMPERATURE_FINGERPRINT_MAGIC``, the content fingerprint as a string, the int32 antecedent
    hours, configured days and storm count, then per storm in catalog order the int64 ticks of the
    block's first day, the int32 days, rows, columns and value count, then the block's raw
    little-endian float32 bytes (of the decoded block, in a compressed blob).

    Parameters
    ----------
    path : str or os.PathLike
        Path of the blob file.
    chunk_bytes : int, default 8388608
        Largest number of payload bytes read at once; at least 1.

    Returns
    -------
    str
        The recomputed fingerprint, 64 lower-case hexadecimal characters.

    Raises
    ------
    ValueError
        If the blob carries no temperature, ``read_blob_header`` rejects it, or the file ends early.
    OSError
        If the file cannot be read.
    """
    source = Path(path)
    header = read_blob_header(source)
    if header.temperature is None:
        raise ValueError(f"{source} is a version {header.version} blob without temperature.")
    return _temperature_fingerprint_file(header, source, chunk_bytes)


def add_blob_temperature(source: str | os.PathLike[str], path: str | os.PathLike[str], temperature: TemperatureLayout,
                         temperature_blocks: Iterable[np.ndarray]) -> BlobHeader:
    """Write a copy of a catalog blob with daily-mean temperature blocks added (version 2.0).

    Every storm entry, the provenance, the dense grids, the data-validity grid and every
    precipitation block are copied from ``source`` unchanged, and the content of the copy is
    hashed while it is written: its content fingerprint must equal the source header's, so the
    copy names the same catalog. Only the header gains the ``temperature`` member (and its
    integrity digest changes with it) and the payload gains the temperature blocks after the
    grids, so the precipitation bytes at each storm's ``block_offset`` are those of the source.

    Parameters
    ----------
    source : str or os.PathLike
        The blob to copy, of version 1.x (a 2.0 source is refused: its temperature would be replaced;
        a compressed 3.0 source is refused: recode it to float32 first).
    path : str or os.PathLike
        The blob to write; it must not be ``source``.
    temperature : TemperatureLayout
        One day count per storm of the source, in catalog order.
    temperature_blocks : iterable of numpy.ndarray
        One ``(days, rows, columns)`` block of daily-mean kelvin per storm, in catalog order.

    Returns
    -------
    BlobHeader
        The header written.

    Raises
    ------
    BlobIntegrityError
        If the source's content does not reproduce its fingerprint, or its data-validity grid its checksum.
    ValueError
        If the source is refused by ``read_blob_header``, already carries temperature, is compressed,
        or is the destination; or a temperature block or the layout misfits the storms.
    OSError
        If a file cannot be read or written.
    """
    origin, destination = Path(source), Path(path)
    if destination.exists() and destination.resolve() == origin.resolve():
        raise ValueError(f"The blob with temperature must be written to another file than its source {origin}.")
    stream = BlobStream(origin, verify=True)
    header = stream.header
    if header.temperature is not None:
        raise ValueError(f"{origin} already carries temperature blocks.")
    if header.codec != "float32":
        raise ValueError(f"{origin} is a compressed ({header.codec}) blob; add the temperature to its float32 form "
                         "(recode_blob with codec='float32'), then compress the result with recode_blob.")
    with open(origin, "rb", buffering=0) as handle:
        grids = [None if span is None else _read_doubles(handle, header.payload_offset + span.offset, span.count, origin)
                 for span in (header.nominal_occurrence, header.climatology_adjustment, header.data_valid)]
    spans = [header.nominal_occurrence, header.climatology_adjustment, header.data_valid]
    entries = _stream_entries(header.storms)
    if spans != _grid_spans(entries[-1].block_offset + entries[-1].block_bytes, grids):
        raise ValueError(f"The grids of {origin} do not follow its blocks in the layout this module writes; the "
                         "copy could not keep their offsets.")
    layout, temperature_block = _temperature_draft(header.storms, spans, temperature, temperature_blocks)
    assert temperature_block is not None
    draft = replace(header, version=BLOB_TEMPERATURE_VERSION, payload_offset=0,
                    content_fingerprint=_PLACEHOLDER_FINGERPRINT, metadata_sha256=None, data_valid_sha256=None,
                    temperature=layout)
    blocks = stream.blocks()

    def block(index: int) -> np.ndarray:
        """Return the source's next precipitation block, as read from its file."""
        storm, values = next(blocks)
        if storm is not header.storms[index]:
            raise RuntimeError("The source blob's blocks arrived out of order.")
        return values.reshape(-1)

    def finished() -> None:
        """Run the source stream to its end, which checks the source's content fingerprint."""
        if next(blocks, _END_OF_BLOCKS) is not _END_OF_BLOCKS:
            raise RuntimeError("The source blob yielded more blocks than it has storms.")

    block_of, done = temperature_block
    return _write_file(destination, draft, block, grids, header.content_fingerprint, finished, block_of, done)


def recode_blob(source: str | os.PathLike[str], path: str | os.PathLike[str], *, codec: str,
                scale: float | None = None) -> BlobHeader:
    """Write a copy of a catalog blob with its storm blocks, and any temperature blocks, in another codec.

    The source is read one block at a time and verified as it is read (its content fingerprint, its
    data-validity checksum, and its temperature fingerprint, which the copy's must equal). Every
    storm entry's metadata, the provenance, the dense grids, the data-validity grid and the
    temperature layout are copied, and the blocks are laid out again in the codec asked for, so the
    copy names the same catalog: its content and temperature fingerprints are the source's. With
    ``codec="float32"`` the copy is a 1.2 blob (2.0 with temperature) in the layout ``write_blob``
    writes, so a float32 blob written by this module, compressed and recoded back, is its own bytes.
    Recoding to ``"zstd-u16"`` without ``scale`` keeps the scale of each storm of a ``"zstd-u16"``
    source and derives the others.

    Parameters
    ----------
    source : str or os.PathLike
        The blob to copy, of any version this module reads.
    path : str or os.PathLike
        The blob to write; it must not be ``source``.
    codec : {"float32", "zstd-u16", "zstd-f32"}
        The codec of the copy, as ``write_blob`` describes it. Recode an AORC catalog with
        ``"zstd-f32"``: ``"zstd-u16"`` refuses its depths, as ``write_blob`` explains.
    scale : float, optional
        With ``"zstd-u16"``: the depth of one count for every storm, as ``write_blob`` describes.

    Returns
    -------
    BlobHeader
        The header written.

    Raises
    ------
    BlobIntegrityError
        If the source's content, data-validity grid or temperature does not reproduce its
        fingerprint or checksum; the partial copy is removed.
    ValueError
        If ``read_blob_header`` or ``load_blob`` would refuse the source, the destination is the
        source, ``codec`` or ``scale`` is invalid, or a block cannot be stored losslessly in
        ``"zstd-u16"`` (the message names the storm).
    ImportError
        If a compressed codec is requested, or the source is compressed, without ``zstandard``.
    OSError
        If a file cannot be read or written.
    """
    origin, destination = Path(source), Path(path)
    if destination.exists() and destination.resolve() == origin.resolve():
        raise ValueError(f"The recoded blob must be written to another file than its source {origin}.")
    codec, block_scale = _codec_options(codec, scale)
    stream = BlobStream(origin, verify=True)
    header = stream.header
    with open(origin, "rb", buffering=0) as handle:
        grids = [None if span is None else _read_doubles(handle, header.payload_offset + span.offset, span.count, origin)
                 for span in (header.nominal_occurrence, header.climatology_adjustment, header.data_valid)]
    entries = _stream_entries(header.storms)
    spans = _grid_spans(entries[-1].block_offset + entries[-1].block_bytes, grids)
    layout = header.temperature
    if layout is not None:
        offset, located = _grids_end(entries, spans), []
        for storm, entry in zip(entries, layout.storms):
            located.append(replace(entry, offset=offset, codec=None, encoded_bytes=None, scale=None))
            offset += 4 * entry.value_count(storm)
        layout = replace(layout, storms=tuple(located), fingerprint=_PLACEHOLDER_FINGERPRINT)
    draft = replace(header, version=BLOB_CONTRACT_VERSION if layout is None else BLOB_TEMPERATURE_VERSION,
                    payload_offset=0, storms=entries, content_fingerprint=_PLACEHOLDER_FINGERPRINT,
                    nominal_occurrence=spans[0], climatology_adjustment=spans[1], data_valid=spans[2],
                    metadata_sha256=None, data_valid_sha256=None, temperature=layout, codec="float32")
    blocks = stream.blocks()

    def block(index: int) -> np.ndarray | ScaledBlock:
        """Return the source's next block as read, with the source storm's own counts and scale when kept."""
        storm, values = next(blocks)
        if storm is not header.storms[index]:
            raise RuntimeError("The source blob's blocks arrived out of order.")
        if codec == "zstd-u16" and block_scale is None and storm.scale is not None:
            counts = _counts_at(values.reshape(-1), np.float32(storm.scale))
            if counts is not None:
                return ScaledBlock(values, counts.reshape(storm.shape), storm.scale)
        return values.reshape(-1)

    def finished() -> None:
        """Run the source stream to its end, which checks the source's content fingerprint."""
        if next(blocks, _END_OF_BLOCKS) is not _END_OF_BLOCKS:
            raise RuntimeError("The source blob yielded more blocks than it has storms.")

    if layout is None:
        return _write_file(destination, draft, block, grids, header.content_fingerprint, finished, codec=codec,
                           scale=block_scale)
    warm = _temperature_blocks(origin, header)

    def temperature_block(index: int) -> np.ndarray:
        """Return the source's next temperature block as flat float32 values."""
        return np.ascontiguousarray(next(warm), dtype="<f4").reshape(-1)

    assert header.temperature is not None
    try:
        return _write_file(destination, draft, block, grids, header.content_fingerprint, finished, temperature_block,
                           None, codec=codec, scale=block_scale, expected_temperature=header.temperature.fingerprint)
    finally:
        warm.close()


def check_precipitation_identical(reference: str | os.PathLike[str], path: str | os.PathLike[str], *,
                                  chunk_bytes: int = _DEFAULT_CHUNK_BYTES) -> int:
    """Check that a blob carries the precipitation of another byte for byte (the temperature rebuild gate).

    The content fingerprints, the storm entries and the grid locations must be equal, and the payload
    bytes from the start of the payload to the end of the last grid (every precipitation block, the
    dense grids and the data-validity grid) must be identical; anything after them (the temperature of
    a 2.0 blob) is not compared.

    Parameters
    ----------
    reference : str or os.PathLike
        The blob whose precipitation is the reference, for example the catalog before temperature was added.
    path : str or os.PathLike
        The blob to check.
    chunk_bytes : int, default 8388608
        Largest number of bytes compared at once.

    Returns
    -------
    int
        The number of payload bytes compared.

    Raises
    ------
    BlobIntegrityError
        If a fingerprint, the precipitation codec, a storm entry or grid location differs, or a compared byte
        differs (the message names the first storm or grid region that differs).
    ValueError
        If ``read_blob_header`` refuses either file.
    OSError
        If a file cannot be read.
    """
    left_path, right_path = Path(reference), Path(path)
    left, right = read_blob_header(left_path), read_blob_header(right_path)
    if left.content_fingerprint != right.content_fingerprint:
        raise BlobIntegrityError(f"{right_path} has content fingerprint {right.content_fingerprint}; {left_path} has "
                                 f"{left.content_fingerprint}.")
    if left.codec != right.codec:
        raise BlobIntegrityError(f"{right_path} stores its blocks in the {right.codec} codec; {left_path} in "
                                 f"{left.codec}.")
    if left.storms != right.storms:
        raise BlobIntegrityError(f"The storm entries of {right_path} differ from those of {left_path}.")
    spans = ("nominal_occurrence", "climatology_adjustment", "data_valid")
    if any(getattr(left, name) != getattr(right, name) for name in spans):
        raise BlobIntegrityError(f"The grid locations of {right_path} differ from those of {left_path}.")
    regions = [(f"storm {index}", storm.block_offset, storm.payload_bytes) for index, storm in enumerate(left.storms)]
    regions += [(f"the {name} grid", span.offset, span.nbytes) for name in spans
                if (span := getattr(left, name)) is not None]
    size = _integer(chunk_bytes, "chunk_bytes", 1, _INT64_MAX)
    compared = 0
    with open(left_path, "rb", buffering=0) as first, open(right_path, "rb", buffering=0) as second:
        for label, offset, nbytes in regions:
            first.seek(left.payload_offset + offset)
            second.seek(right.payload_offset + offset)
            remaining = nbytes
            while remaining:
                count = min(remaining, size)
                a, b = first.read(count), second.read(count)
                if len(a) != count or len(b) != count:
                    raise BlobIntegrityError(f"{label} is truncated in one of the blobs.")
                if a != b:
                    raise BlobIntegrityError(f"The bytes of {label} differ between {left_path} and {right_path}.")
                remaining -= count
                compared += count
    return compared


def _span_document(span: PayloadSpan | None) -> dict[str, int] | None:
    """Return the JSON object of an optional grid location."""
    return None if span is None else {"offset": span.offset, "count": span.count}


def _storm_document(storm: BlobStorm) -> dict[str, Any]:
    """Return the JSON object of a storm entry, with its frame size and scale when its block is compressed."""
    document = {"storm_date": storm.storm_date.isoformat(timespec="seconds"), "step_hours": storm.step_hours,
                "exposure_years": storm.exposure_years, "source_basin_average_depth": storm.source_basin_average_depth,
                "source_row": storm.source_row, "source_column": storm.source_column,
                "footprint_row": storm.footprint_row, "footprint_column": storm.footprint_column,
                "steps": storm.steps, "rows": storm.rows, "columns": storm.columns,
                "block_offset": storm.block_offset, "source_rank": storm.source_rank}
    if storm.encoded_bytes is not None:
        document["encoded_bytes"] = storm.encoded_bytes
        if storm.scale is not None:
            document["scale"] = storm.scale
    return document


def _header_document(header: BlobHeader) -> dict[str, Any]:
    """Return the JSON object of a header."""
    grid = header.grid
    document = {
        "contract": BLOB_CONTRACT,
        "version": header.version,
        "grid": {"origin_x": grid.origin_x, "origin_y": grid.origin_y, "cell_width": grid.cell_width,
                 "cell_height": grid.cell_height, "rows": grid.rows, "columns": grid.columns,
                 "crs_token": grid.crs},
        "record_years": header.record_years,
        "duration_hours": header.duration_hours,
        "time_separation_hours": header.time_separation_hours,
        "arrival_rate": {"value": header.arrival_rate, "source": header.arrival_rate_source},
        "nominal_occurrence": _span_document(header.nominal_occurrence),
        "climatology_adjustment": _span_document(header.climatology_adjustment),
        "data_valid": _span_document(header.data_valid),
        "storms": [_storm_document(storm) for storm in header.storms],
        "content_fingerprint": header.content_fingerprint,
        "provenance": dict(header.provenance),
    }
    if header.codec != "float32":
        document["codec"] = header.codec
    if header.metadata_sha256 is not None:
        document["metadata_sha256"] = header.metadata_sha256
        document["data_valid_sha256"] = header.data_valid_sha256
    if header.temperature is not None:
        document["temperature"] = header.temperature.to_document()
    return document


def _provenance_document(provenance: BlobProvenance) -> dict[str, Any]:
    """Return the JSON object of provenance, or raise ValueError when it is not a ``BlobProvenance``."""
    if not isinstance(provenance, BlobProvenance):
        raise ValueError(f"provenance must be a BlobProvenance; got {type(provenance).__name__}.")
    return {"decode": provenance.decode, "generator": provenance.generator,
            "generator_version": provenance.generator_version,
            "geometry_fingerprint": provenance.geometry_fingerprint,
            "inputs_fingerprint": provenance.inputs_fingerprint, "resample": provenance.resample,
            "selection": provenance.selection}


def _data_valid_values(data_valid: np.ndarray | None, grid: Grid) -> np.ndarray | None:
    """Return an optional data-validity mask as flat little-endian float64 values, 1.0 where the mask is true."""
    if data_valid is None:
        return None
    mask = np.asarray(data_valid)
    if mask.shape != grid.shape:
        raise ValueError(f"data_valid must have the grid shape {grid.shape}; got {mask.shape}.")
    return np.ascontiguousarray(np.where(mask.astype(bool).reshape(-1), 1.0, 0.0), dtype="<f8")


def _grid_spans(block_bytes: int, grids: Sequence[np.ndarray | None]) -> list[PayloadSpan | None]:
    """Place the given grids one after another from ``block_bytes``, in order, and return their locations."""
    spans: list[PayloadSpan | None] = []
    offset = block_bytes
    for values in grids:
        if values is None:
            spans.append(None)
        else:
            spans.append(PayloadSpan(offset, int(values.size)))
            offset += 8 * int(values.size)
    return spans


def _rebuilt(header: BlobHeader, payload_offset: int, fingerprint: str) -> BlobHeader:
    """Return a header with a new payload offset and content fingerprint."""
    return replace(header, payload_offset=payload_offset, content_fingerprint=fingerprint)


def _kept_error(error: OSError, message: str) -> OSError:
    """Return an error of the class of ``error`` that carries ``message``, or an OSError when that class refuses it."""
    try:
        return type(error)(message)
    except TypeError:
        return OSError(message)


def _add_note(error: BaseException, note: str) -> None:
    """Attach a note to an exception with ``BaseException.add_note``, or through ``__notes__`` on Python 3.10."""
    add_note = getattr(error, "add_note", None)
    if add_note is None:
        error.__notes__ = [*getattr(error, "__notes__", ()), note]
    else:
        add_note(note)


def _write_file(path: str | os.PathLike[str], draft: BlobHeader, blocks: Callable[[int], np.ndarray],
                grids: Sequence[np.ndarray | None], expected_fingerprint: str | None,
                finished: Callable[[], None] | None = None,
                temperature_blocks: Callable[[int], np.ndarray] | None = None,
                temperature_finished: Callable[[], None] | None = None, codec: str = "float32",
                scale: np.float32 | None = None, expected_temperature: str | None = None) -> BlobHeader:
    """Write a blob, hashing its content on the way, then replace the placeholder fingerprint in its header.

    ``blocks(index)`` returns storm ``index``'s block as a C-contiguous little-endian float32
    array; ``grids`` holds the nominal-occurrence, climatology-adjustment, and data-validity
    values that the draft's spans place after the blocks. ``finished()``, when given, runs
    after the last block is written and before the grids, so it can still refuse the file.
    An error while the partial file is written removes it. Once the partial file is complete
    and synced it is never removed, and its rename over the destination is retried for up to
    ``_RENAME_BUDGET_SECONDS`` while it is refused. When the rename step raises and the partial
    file still exists, an OSError is raised again as an error of its class whose message names
    the kept file, chained from the original, and any other exception, such as a
    KeyboardInterrupt during a wait between attempts, propagates with a note that names the
    kept file. When the partial file is gone, the exception propagates unchanged.

    When the draft carries ``temperature`` (a 2.0 blob), ``temperature_blocks(index)`` returns storm
    ``index``'s temperature block as C-contiguous little-endian float32 values; the blocks are
    written after the grids at the draft's offsets and hashed into the temperature fingerprint,
    which is filled in like the content fingerprint. ``temperature_finished()``, when given, runs
    after the last temperature block, and the temperature fingerprint must equal
    ``expected_temperature`` when that is given (BlobIntegrityError otherwise, before the rename).

    With a ``codec`` other than ``"float32"`` the blob is written by ``_write_encoded_file`` as version
    3.0; the float32 path below is unchanged, byte for byte.
    """
    destination = Path(path)
    if (draft.temperature is None) != (temperature_blocks is None):
        raise ValueError("A blob carries temperature blocks exactly when its header has a temperature member.")
    if codec != "float32":
        return _write_encoded_file(destination, draft, blocks, grids, expected_fingerprint, finished,
                                   temperature_blocks, temperature_finished, codec, scale, expected_temperature)
    draft = replace(draft, metadata_sha256=_PLACEHOLDER_FINGERPRINT,
                    data_valid_sha256=None if grids[2] is None else hashlib.sha256(_byte_view(grids[2])).hexdigest())
    placeholder = canonical_json_bytes(_header_document(draft))
    length = len(placeholder)
    if length > 0xFFFFFFFF:
        raise ValueError(f"The header JSON of {destination} would exceed 4 GiB.")
    payload_offset = _PREAMBLE.size + -(-length // 8) * 8
    stream = _stream_prefix(draft.grid, draft.record_years, draft.arrival_rate, draft.arrival_rate_source,
                            draft.duration_hours, draft.time_separation_hours)
    for values in grids[:2]:
        _stream_grid_presence(stream, None if values is None else int(values.size))
        if values is not None:
            stream.raw(_byte_view(values))
    stream.int32(len(draft.storms))
    with reserved_partial(destination) as temporary:
        with open(temporary, "wb") as handle:
            handle.write(_PREAMBLE.pack(BLOB_MAGIC, length, 0))
            handle.write(placeholder + b" " * (payload_offset - _PREAMBLE.size - length))
            for index, storm in enumerate(draft.storms):
                block = blocks(index)
                if block.dtype != np.dtype("<f4") or block.size != storm.value_count or not block.flags.c_contiguous:
                    raise ValueError(f"Storm {index} supplied a block that is not {storm.value_count} contiguous "
                                     "little-endian float32 values.")
                data = _byte_view(block)
                _stream_storm_fields(stream, storm)
                stream.raw(data)
                handle.write(data)
            if finished is not None:
                finished()
            for values in grids:
                if values is not None:
                    handle.write(_byte_view(values))
            fingerprint = stream.hexdigest()
            if expected_fingerprint is not None and fingerprint != expected_fingerprint:
                raise BlobIntegrityError(f"The content written to {destination} has fingerprint {fingerprint}, but "
                                         f"the catalog reports {expected_fingerprint}.")
            final = _rebuilt(draft, payload_offset, fingerprint)
            if draft.temperature is not None and temperature_blocks is not None:
                layout = draft.temperature
                temperature_stream = _temperature_stream(fingerprint, layout.antecedent_hours, layout.days,
                                                         len(draft.storms))
                position = handle.tell() - payload_offset
                for index, (storm, entry) in enumerate(zip(draft.storms, layout.storms)):
                    if position != entry.offset:
                        raise RuntimeError(f"The temperature block of storm {index} would start at {position}, not at "
                                           f"its header offset {entry.offset}.")
                    block = temperature_blocks(index)
                    count = entry.value_count(storm)
                    if block.dtype != np.dtype("<f4") or block.size != count or not block.flags.c_contiguous:
                        raise ValueError(f"Storm {index} supplied a temperature block that is not {count} contiguous "
                                         "little-endian float32 values.")
                    data = _byte_view(block)
                    _stream_temperature_storm(temperature_stream, entry.start, entry.days, storm.rows, storm.columns)
                    temperature_stream.raw(data)
                    handle.write(data)
                    position += data.size
                if temperature_finished is not None:
                    temperature_finished()
                _check_temperature_fingerprint(temperature_stream.hexdigest(), expected_temperature, destination)
                final = replace(final, temperature=replace(layout, fingerprint=temperature_stream.hexdigest()))
            metadata_digest = hashlib.sha256(canonical_json_bytes(_header_document(final))).hexdigest()
            final = replace(final, metadata_sha256=metadata_digest)
            document = canonical_json_bytes(_header_document(final))
            if len(document) != length:
                raise RuntimeError("The header length changed when the content fingerprint was filled in.")
            handle.seek(_PREAMBLE.size)
            handle.write(document)
            handle.flush()
            os.fsync(handle.fileno())
    _publish(temporary, destination)
    return final


def _check_temperature_fingerprint(fingerprint: str, expected: str | None, destination: Path) -> None:
    """Refuse a written temperature fingerprint that differs from the expected one."""
    if expected is not None and fingerprint != expected:
        raise BlobIntegrityError(f"The temperature written to {destination} has fingerprint {fingerprint}, but its "
                                 f"source records {expected}.")


def _publish(temporary: Path, destination: Path) -> None:
    """Rename a complete, synced partial blob over its destination, keeping it and naming it when that fails."""
    try:
        replace_with_retry(temporary, destination, budget_seconds=_RENAME_BUDGET_SECONDS)
    except BaseException as error:
        if not temporary.exists():
            raise
        kept = f"The complete blob is kept in {temporary}: renaming it over {destination}"
        if isinstance(error, OSError):
            raise _kept_error(error, f"{kept} failed ({error.strerror or error}). Rename the kept file over the "
                                     "destination to finish the write.") from error
        _add_note(error, f"{kept} did not finish. Rename the kept file over the destination to finish the write.")
        raise


def _float32_block(block: object, count: int, label: str) -> np.ndarray:
    """Return a supplied block as flat C-contiguous little-endian float32 values, or raise ValueError."""
    if (not isinstance(block, np.ndarray) or block.dtype != np.dtype("<f4") or block.size != count
            or not block.flags.c_contiguous):
        raise ValueError(f"{label} supplied a block that is not {count} contiguous little-endian float32 values.")
    return block.reshape(-1)


def _encoded_storm(supplied: object, storm: BlobStorm, codec: str, scale: np.float32 | None, compressor: Any,
                   label: str) -> tuple[np.ndarray, bytes, float | None]:
    """Encode one storm's block; return its float32 values (to hash), its zstd frame, and its scale (zstd-u16).

    The frame is decoded again and must reproduce the float32 values bit for bit, or ValueError is raised.
    """
    if isinstance(supplied, ScaledBlock):
        if codec != "zstd-u16":
            raise ValueError(f"{label} supplied a ScaledBlock, which only the zstd-u16 codec stores.")
        values = _float32_block(supplied.block, storm.value_count, label)
        counts = supplied.counts.reshape(-1)
        block_scale: np.float32 | None = np.float32(supplied.scale)
        if not _bits_equal(_scaled(counts, block_scale), values):
            raise ValueError(f"{label} cannot be stored with the zstd-u16 codec: its counts times its scale "
                             f"{supplied.scale!r} do not reproduce its float32 block bit for bit.")
        payload = counts
    else:
        values = _float32_block(supplied, storm.value_count, label)
        if codec == "zstd-u16":
            payload, block_scale = _exact_counts(values, scale, label)
        else:
            payload, block_scale = values, None
    frame = compressor.compress(_byte_view(np.ascontiguousarray(payload)))
    decoded = _decode_frame(frame, codec, block_scale, values.size, None, label)
    if not _bits_equal(decoded, values):  # decode(encode(block)) must be the block itself
        raise ValueError(f"{label}: its {codec} frame does not decode to its float32 block bit for bit.")
    return values, frame, None if block_scale is None else float(block_scale)


_ENCODE_WORKERS = max(1, min(4, os.cpu_count() or 1))
"""Blocks the compressed writer encodes at once, each on its own thread with its own compressor."""


def _encoded_storms(storms: Sequence[BlobStorm], blocks: Callable[[int], Any], codec: str, scale: np.float32 | None
                    ) -> Iterator[tuple[np.ndarray, bytes, float | None]]:
    """Yield ``_encoded_storm`` of every storm in catalog order, encoding up to ``_ENCODE_WORKERS`` blocks at once.

    The blocks are taken from ``blocks`` in catalog order on the calling thread and copied there, since a source may reuse
    one buffer for every block (``BlobStream`` does); each copy is compressed and decoded again on a worker thread by that
    thread's own compressor (a compressor is not safe to share), so every frame is the one a single thread writes. Errors
    keep their order: a storm's error, in its block or its encoding, is raised after every earlier storm has been yielded.
    """
    local = threading.local()

    def encode(index: int, block: Any) -> tuple[np.ndarray, bytes, float | None]:
        if not hasattr(local, "compressor"):
            local.compressor = _compressor()
        storm = storms[index]
        label = f"Storm {index} ({storm.storm_date.isoformat(timespec='seconds')})"
        return _encoded_storm(block, storm, codec, scale, local.compressor, label)

    def owned(block: Any) -> Any:
        # Only an ndarray or a ScaledBlock is accepted (_float32_block refuses anything else), and each is copied here, on
        # the calling thread, before the source can reuse its buffer. A block that is not C-contiguous, bare or inside a
        # ScaledBlock, is passed on uncopied, so _float32_block refuses it exactly as the one-block-at-a-time writer did.
        if isinstance(block, ScaledBlock):
            if not (isinstance(block.block, np.ndarray) and block.block.flags.c_contiguous):
                return block
            return ScaledBlock(block.block.copy(), block.counts.copy(), block.scale)
        return block.copy() if isinstance(block, np.ndarray) and block.flags.c_contiguous else block

    with ThreadPoolExecutor(max_workers=_ENCODE_WORKERS) as pool:
        pending = []
        try:
            for index in range(len(storms)):
                try:
                    block = owned(blocks(index))
                except Exception:
                    while pending:
                        yield pending.pop(0).result()
                    raise
                pending.append(pool.submit(encode, index, block))
                del block
                if len(pending) > _ENCODE_WORKERS:
                    yield pending.pop(0).result()
            while pending:
                yield pending.pop(0).result()
        finally:
            for future in pending:
                future.cancel()


def _encoded_temperatures(storms: Sequence[BlobStorm], layout: TemperatureLayout, blocks: Callable[[int], np.ndarray],
                          stream: CanonicalStream) -> Iterator[tuple[bytes, str, float | None]]:
    """Yield ``_encoded_temperature`` of every storm's temperature block in catalog order, up to ``_ENCODE_WORKERS`` at once.

    Each block is taken from ``blocks`` and hashed into ``stream`` on the calling thread, in catalog order, then copied and
    encoded on a worker thread with that thread's own compressor, as ``_encoded_storms`` encodes the precipitation; the frames
    are those of one block at a time and errors keep their order.
    """
    local = threading.local()

    def encode(index: int, block: np.ndarray) -> tuple[bytes, str, float | None]:
        if not hasattr(local, "compressor"):
            local.compressor = _compressor()
        storm = storms[index]
        label = f"The temperature block of storm {index} ({storm.storm_date.isoformat(timespec='seconds')})"
        return _encoded_temperature(block, local.compressor, label)

    with ThreadPoolExecutor(max_workers=_ENCODE_WORKERS) as pool:
        pending = []
        try:
            for index, (storm, entry) in enumerate(zip(storms, layout.storms, strict=True)):
                try:
                    label = f"The temperature block of storm {index} ({storm.storm_date.isoformat(timespec='seconds')})"
                    block = _float32_block(blocks(index), entry.value_count(storm), label).copy()
                    _stream_temperature_storm(stream, entry.start, entry.days, storm.rows, storm.columns)
                    stream.raw(_byte_view(block))
                except Exception:
                    while pending:
                        yield pending.pop(0).result()
                    raise
                pending.append(pool.submit(encode, index, block))
                del block
                if len(pending) > _ENCODE_WORKERS:
                    yield pending.pop(0).result()
            while pending:
                yield pending.pop(0).result()
        finally:
            for future in pending:
                future.cancel()


def _encoded_temperature(values: np.ndarray, compressor: Any, label: str) -> tuple[bytes, str, float | None]:
    """Encode one temperature block as zstd-u16 when it is exactly counts times a scale, else as zstd-f32."""
    try:
        payload, scale = _exact_counts(values, None, label)
        codec = "zstd-u16"
    except ValueError:
        payload, scale, codec = values, None, "zstd-f32"
    frame = compressor.compress(_byte_view(np.ascontiguousarray(payload)))
    if not _bits_equal(_decode_frame(frame, codec, scale, values.size, None, label), values):
        raise ValueError(f"{label}: its {codec} frame does not decode to its float32 block bit for bit.")
    return frame, codec, None if scale is None else float(scale)


def _write_encoded_file(destination: Path, draft: BlobHeader, blocks: Callable[[int], Any],
                        grids: Sequence[np.ndarray | None], expected_fingerprint: str | None,
                        finished: Callable[[], None] | None,
                        temperature_blocks: Callable[[int], np.ndarray] | None,
                        temperature_finished: Callable[[], None] | None, codec: str,
                        scale: np.float32 | None, expected_temperature: str | None = None) -> BlobHeader:
    """Write a version 3.0 blob: every block compressed in ``codec``, every fingerprint over the float32 values.

    The frame sizes, and with them the header's length, are known only once every block is encoded, so the
    payload (the frames, then the raw grids, then the temperature frames) is spooled to an anonymous file
    beside the destination; the header is then written in full and the spool copied after it. Up to
    ``_ENCODE_WORKERS`` blocks are compressed and checked at once, each by a thread's own compressor, while
    the blocks are taken, hashed and spooled in catalog order, so the frames are those of one block at a
    time, byte for byte; memory holds about ``_ENCODE_WORKERS + 1`` copied blocks and each worker's
    block-sized decode check (on Trinity's 143-hour storms about as much as the serial writer's peak). The draft's offsets are replaced by the encoded layout; its content and temperature
    fingerprints are computed from the float32 values as ``_write_file`` computes them. Any error removes the
    partial file, and a refused rename keeps it as ``_write_file`` keeps it.
    """
    stream = _stream_prefix(draft.grid, draft.record_years, draft.arrival_rate, draft.arrival_rate_source,
                            draft.duration_hours, draft.time_separation_hours)
    for values in grids[:2]:
        _stream_grid_presence(stream, None if values is None else int(values.size))
        if values is not None:
            stream.raw(_byte_view(values))
    stream.int32(len(draft.storms))
    with reserved_partial(destination) as temporary:
        with tempfile.TemporaryFile(dir=destination.parent) as spool:
            entries: list[BlobStorm] = []
            position = 0
            for storm, (values, frame, block_scale) in zip(draft.storms, _encoded_storms(draft.storms, blocks, codec, scale),
                                                           strict=True):
                _stream_storm_fields(stream, storm)
                stream.raw(_byte_view(values))
                spool.write(frame)
                entries.append(replace(storm, block_offset=position, encoded_bytes=len(frame), scale=block_scale))
                position += len(frame)
                del values, frame
            if finished is not None:
                finished()
            spans = _grid_spans(position, grids)
            for values in grids:
                if values is not None:
                    spool.write(_byte_view(values))
            fingerprint = stream.hexdigest()
            if expected_fingerprint is not None and fingerprint != expected_fingerprint:
                raise BlobIntegrityError(f"The content written to {destination} has fingerprint {fingerprint}, but "
                                         f"the catalog reports {expected_fingerprint}.")
            temperature = None
            if draft.temperature is not None and temperature_blocks is not None:
                layout = draft.temperature
                temperature_stream = _temperature_stream(fingerprint, layout.antecedent_hours, layout.days,
                                                         len(draft.storms))
                offset = _grids_end(entries, spans)
                located = []
                for (storm, entry), (frame, block_codec, block_scale) in zip(
                        zip(entries, layout.storms),
                        _encoded_temperatures(entries, layout, temperature_blocks, temperature_stream), strict=True):
                    spool.write(frame)
                    located.append(replace(entry, offset=offset, codec=block_codec, encoded_bytes=len(frame),
                                           scale=block_scale))
                    offset += len(frame)
                    del frame
                if temperature_finished is not None:
                    temperature_finished()
                _check_temperature_fingerprint(temperature_stream.hexdigest(), expected_temperature, destination)
                temperature = replace(layout, storms=tuple(located), fingerprint=temperature_stream.hexdigest())
            final = replace(draft, version=BLOB_CODEC_VERSION, codec=codec, storms=tuple(entries),
                            content_fingerprint=fingerprint, nominal_occurrence=spans[0],
                            climatology_adjustment=spans[1], data_valid=spans[2], temperature=temperature,
                            metadata_sha256=_PLACEHOLDER_FINGERPRINT,
                            data_valid_sha256=None if grids[2] is None else hashlib.sha256(
                                _byte_view(grids[2])).hexdigest())
            final = replace(final, metadata_sha256=hashlib.sha256(
                canonical_json_bytes(_header_document(final))).hexdigest())
            document = canonical_json_bytes(_header_document(final))
            if len(document) > 0xFFFFFFFF:
                raise ValueError(f"The header JSON of {destination} would exceed 4 GiB.")
            payload_offset = _PREAMBLE.size + -(-len(document) // 8) * 8
            final = replace(final, payload_offset=payload_offset)
            with open(temporary, "wb") as handle:
                handle.write(_PREAMBLE.pack(BLOB_MAGIC, len(document), 0))
                handle.write(document + b" " * (payload_offset - _PREAMBLE.size - len(document)))
                spool.flush()
                spool.seek(0)
                shutil.copyfileobj(spool, handle, _DEFAULT_CHUNK_BYTES)
                handle.flush()
                os.fsync(handle.fileno())
    _publish(temporary, destination)
    return final


def _codec_options(codec: object, scale: object) -> tuple[str, np.float32 | None]:
    """Check a writer's ``codec`` and ``scale`` and return them; a compressed codec needs ``zstandard`` now."""
    if not isinstance(codec, str) or codec not in BLOB_CODECS:
        raise ValueError(f"codec must be one of {BLOB_CODECS}; got {codec!r}.")
    if scale is not None and codec != "zstd-u16":
        raise ValueError(f"scale applies only to the zstd-u16 codec; got codec={codec!r}.")
    if codec != "float32":
        _zstd()
    return codec, None if scale is None else _writer_scale(scale)


def write_blob(path: str | os.PathLike[str], grid: Grid, storms: Sequence[StormBlock], record_years: float, *,
               provenance: BlobProvenance, duration_hours: float = 72.0, time_separation_hours: float | None = None,
               arrival_rate: float | None = None, arrival_rate_source: str = "record_count",
               nominal_occurrence: np.ndarray | None = None, climatology_adjustment: np.ndarray | None = None,
               data_valid: np.ndarray | None = None, codec: str = "float32",
               scale: float | None = None) -> BlobHeader:
    """Write storm blocks held in memory to a catalog blob.

    The storms are written in catalog order with their source ranks, their blocks contiguous
    from the start of the payload and followed by whichever of the nominal-occurrence,
    climatology-adjustment, and data-validity grids are given. The content is hashed as it is
    written, and the header, which records the resulting content fingerprint, then replaces a
    placeholder of the same length. The file is written to ``<name>.<token>.partial`` beside
    ``path``, synced to disk, and renamed over ``path``, so a reader never sees a partly
    written blob. An error while the file is written removes the partial file. A refused
    rename, such as Windows gives while another process holds ``path`` open, is retried for
    about 20 seconds. A rename that still fails, or is interrupted, leaves ``path`` as it was
    and keeps the complete partial file, so the blob need not be written again: while the
    partial file exists, an ``OSError`` from the rename is raised again as an error of the same
    class whose message names the kept file, and any other exception, such as a
    ``KeyboardInterrupt``, carries a note that names it. The same arguments give the same bytes.

    Parameters
    ----------
    path : str or os.PathLike
        Destination file; missing parent directories are created.
    grid : stochastics.geometry.Grid
        Grid shared by every storm footprint.
    storms : sequence of StormBlock
        Storms in any order, at least one. Either every storm or no storm carries a source
        rank, and no two storms share a source rank.
    record_years : float
        Length of the record the storms were identified in, in years; finite and positive.
    provenance : BlobProvenance
        Provenance recorded in the header.
    duration_hours : float, default 72.0
        Storm duration used to identify the storms, in hours; finite.
    time_separation_hours : float, optional
        Separation used to keep identified storms distinct, in hours; finite. None, the
        default, uses ``duration_hours``.
    arrival_rate : float, optional
        Arrival rate, in storms per year; finite. None, the default, uses the storm count
        divided by ``record_years``.
    arrival_rate_source : {"record_count", "calibrated", "user_specified"}, default "record_count"
        Provenance of the arrival rate. ``"record_count"`` is required when
        ``arrival_rate`` is None and not allowed otherwise.
    nominal_occurrence : numpy.ndarray, optional
        Nominal-occurrence grid, as a ``(rows, columns)`` array or a flat row-major array.
    climatology_adjustment : numpy.ndarray, optional
        Climatology-adjustment grid, in the layouts of ``nominal_occurrence``.
    data_valid : numpy.ndarray, optional
        Boolean ``(rows, columns)`` array, row 0 at the bottom, true for the grid cells that
        hold observations, such as the mask ``stochastics.catalog.readers.read_stormhub_catalog``
        returns. It is stored as 1.0 and 0.0, outside the content fingerprint. None, the
        default, stores no mask.
    codec : {"float32", "zstd-u16", "zstd-f32"}, default "float32"
        How the storm blocks are stored. ``"float32"`` writes them raw, as every earlier release
        wrote them (version 1.2), byte for byte. ``"zstd-u16"`` writes a version 3.0 blob whose
        blocks are zstd frames of uint16 counts with a float32 scale, and refuses (ValueError
        naming the storm) any block that is not exactly counts from 0 to 65535 times one float32
        scale; ``"zstd-f32"`` writes zstd frames of the raw float32 bytes, which store any block.
        ``"zstd-f32"`` is the codec for AORC catalogs: their depths are 0.1-mm values stored in
        inches, which are not uint16 counts times one float32 scale, so ``"zstd-u16"`` refuses them.
        Every frame is decoded again and must give the float32 block bit for bit, and the content
        fingerprint is computed on the float32 values, so it is the float32 blob's. The
        compressed codecs need ``zstandard`` (the ``gridded`` extra).
    scale : float, optional
        With ``"zstd-u16"``: the depth of one count for every storm (rounded to float32), for
        example ``stochastics.gridded.conventions.SCALE_FACTOR`` for millimetre depths decoded
        from AORC counts. None, the default, derives each storm's scale from its block.

    Returns
    -------
    BlobHeader
        The header written.

    Raises
    ------
    ValueError
        If the content is invalid in the ways that
        ``stochastics.gridded.assemble.assemble_catalog`` rejects, ``provenance`` is not a
        ``BlobProvenance``, ``data_valid`` does not have the grid's shape, ``codec`` is unknown,
        ``scale`` is given without ``"zstd-u16"`` or is not positive, or a block cannot be
        stored losslessly in ``"zstd-u16"``.
    ImportError
        If a compressed codec is requested without ``zstandard``.
    OSError
        If the file cannot be written, or cannot be renamed over ``path``. After a failed
        rename that leaves the complete ``<name>.<token>.partial`` file in place, the error has the
        class of the rename's error, such as ``PermissionError``, and its message names the
        kept file.

    See Also
    --------
    write_catalog_blob : Write a catalog blob.
    load_blob : Load a blob as a ``StormCatalog``.
    """
    provenance_document = _provenance_document(provenance)
    codec, block_scale = _codec_options(codec, scale)
    content = _catalog_content(grid, storms, record_years, duration_hours, time_separation_hours, arrival_rate,
                               arrival_rate_source, nominal_occurrence, climatology_adjustment)
    entries = _layout(content)
    grids = (content.nominal_occurrence, content.climatology_adjustment, _data_valid_values(data_valid, content.grid))
    spans = _grid_spans(sum(entry.block_bytes for entry in entries), grids)
    draft = BlobHeader(BLOB_CONTRACT_VERSION, 0, content.grid, content.record_years, content.duration_hours,
                       content.time_separation_hours, content.arrival_rate, content.arrival_rate_source, entries,
                       _PLACEHOLDER_FINGERPRINT, provenance_document, spans[0], spans[1], spans[2])
    return _write_file(path, draft, lambda index: content.storms[index].block, grids, None, codec=codec,
                       scale=block_scale)


def _stream_entries(storms: Sequence[BlobStorm]) -> tuple[BlobStorm, ...]:
    """Check that header entries are in catalog order with contiguous blocks, and return them as float32 entries.

    Entries of a compressed blob (``BlobHeader.storms`` of a 3.0 blob) are accepted when their frames are
    contiguous, and are returned with float32 offsets and without their frame sizes and scales: the writer
    encodes the blocks again in the codec it is asked for.
    """
    try:
        entries = tuple(storms)
    except TypeError:
        raise ValueError(f"storms must be a sequence of BlobStorm; got {type(storms).__name__}.") from None
    if not entries:
        raise ValueError("A catalog needs at least one storm.")
    for index, entry in enumerate(entries):
        if not isinstance(entry, BlobStorm):
            raise ValueError(f"Storm {index} must be a BlobStorm; got {type(entry).__name__}.")
    ranks = [entry.source_rank for entry in entries]
    ranked = sum(rank is not None for rank in ranks)
    if ranked not in (0, len(entries)):
        raise ValueError(f"Either every storm or no storm must carry a source rank; {ranked} of {len(entries)} do.")
    if ranked and len(set(ranks)) != len(ranks):
        raise ValueError("Source ranks must be distinct.")
    offset = 0
    for index, entry in enumerate(entries):
        if entry.block_offset != offset:
            raise ValueError(f"Storm {index} has block_offset {entry.block_offset}; its block must follow the blocks "
                             f"before it, at {offset}.")
        previous = entries[index - 1] if index else None
        if previous is not None and (entry.storm_date < previous.storm_date or (
                entry.storm_date == previous.storm_date and entry.source_rank is not None
                and previous.source_rank is not None and entry.source_rank < previous.source_rank)):
            raise ValueError(f"Storm {index} is out of catalog order (ascending storm date, then ascending source "
                             "rank).")
        offset += entry.payload_bytes
    encoded = sum(entry.encoded_bytes is not None for entry in entries)
    if encoded not in (0, len(entries)):
        raise ValueError(f"Either every storm or no storm must carry a compressed block size; {encoded} of "
                         f"{len(entries)} do.")
    if encoded:
        offsets = np.cumsum([0] + [entry.block_bytes for entry in entries[:-1]]).tolist()
        entries = tuple(replace(entry, block_offset=int(start), encoded_bytes=None, scale=None)
                        for entry, start in zip(entries, offsets))
    return entries


def write_blob_stream(path: str | os.PathLike[str], grid: Grid, storms: Sequence[BlobStorm],
                      blocks: Iterable[np.ndarray], record_years: float, *, provenance: BlobProvenance,
                      duration_hours: float = 72.0, time_separation_hours: float | None = None,
                      arrival_rate: float | None = None, arrival_rate_source: str = "record_count",
                      nominal_occurrence: np.ndarray | None = None, climatology_adjustment: np.ndarray | None = None,
                      data_valid: np.ndarray | None = None, temperature: TemperatureLayout | None = None,
                      temperature_blocks: Iterable[np.ndarray] | None = None, codec: str = "float32",
                      scale: float | None = None) -> BlobHeader:
    """Write a catalog blob from its storms' header entries and a stream of their blocks.

    Every storm's header entry, and with it the length of the header, is known before any
    block is read, so the header placeholder is written first and each block is converted,
    hashed, and written as ``blocks`` yields it. The writer keeps no reference to a block
    after writing it, so beside whatever ``blocks`` itself keeps, memory holds one block (a
    few with a compressed ``codec``, encoded at once) rather than the catalog. For the same content the file has the bytes that ``write_blob``
    writes: given the header ``write_blob`` returned, ``write_blob_stream(path, header.grid,
    header.storms, blocks, header.record_years, ...)`` with the blocks in catalog order and
    the same keyword arguments rewrites that blob exactly. The file is written to
    ``<name>.<token>.partial`` beside ``path``, synced to disk, and renamed over ``path`` as
    ``write_blob`` renames it. An error while the file is written, including any exception
    that ``blocks`` raises, removes the partial file, and no error changes ``path``; a rename
    that fails or is interrupted keeps the complete partial file, and the error names it as
    ``write_blob`` describes.

    With a compressed ``codec`` the frames' sizes are known only once they are encoded, so the
    payload is spooled to an anonymous file beside ``path`` and copied after the header; the
    blob is version 3.0. A few blocks are compressed at once on worker threads, and the frames
    are byte for byte those of one block at a time.

    Parameters
    ----------
    path : str or os.PathLike
        Destination file; missing parent directories are created.
    grid : stochastics.geometry.Grid
        Grid shared by every storm footprint.
    storms : sequence of BlobStorm
        Header entries of the storms in catalog order, at least one: ascending storm date,
        then ascending source rank. Either every storm or no storm carries a source rank, no
        two storms share a source rank, and each storm's ``block_offset`` is the total
        ``payload_bytes`` of the storms before it, as in ``BlobHeader.storms`` (of a float32
        or a compressed blob; the writer lays the blocks out again in its own codec).
    blocks : iterable of numpy.ndarray or ScaledBlock
        One block per storm in the order of ``storms``, each of shape
        ``(steps, rows, columns)`` equal to its entry's ``shape``, read lazily. A block is
        stored as the C-contiguous little-endian float32 array that
        ``numpy.ascontiguousarray`` makes of it, which rounds float64 depths as
        ``stochastics.gridded.assemble.StormBlock`` rounds them. With ``codec="zstd-u16"`` a
        storm may be a ``ScaledBlock``, whose own counts and scale are stored.
    record_years : float
        Length of the record the storms were identified in, in years; finite and positive.
    provenance : BlobProvenance
        Provenance recorded in the header.
    duration_hours : float, default 72.0
        Storm duration used to identify the storms, in hours; finite.
    time_separation_hours : float, optional
        Separation used to keep identified storms distinct, in hours; finite. None, the
        default, uses ``duration_hours``.
    arrival_rate : float, optional
        Arrival rate, in storms per year; finite. None, the default, uses the storm count
        divided by ``record_years``.
    arrival_rate_source : {"record_count", "calibrated", "user_specified"}, default "record_count"
        Provenance of the arrival rate. ``"record_count"`` is required when
        ``arrival_rate`` is None and not allowed otherwise.
    nominal_occurrence : numpy.ndarray, optional
        Nominal-occurrence grid, as a ``(rows, columns)`` array or a flat row-major array.
    climatology_adjustment : numpy.ndarray, optional
        Climatology-adjustment grid, in the layouts of ``nominal_occurrence``.
    data_valid : numpy.ndarray, optional
        Boolean ``(rows, columns)`` data-validity mask on the grid, stored as ``write_blob``
        stores it. None, the default, stores no mask.
    temperature : TemperatureLayout, optional
        The temperature layout of a version 2.0 blob: one day count per storm. None, the default,
        writes a 1.2 blob without temperature, byte for byte as before.
    temperature_blocks : iterable of numpy.ndarray, optional
        With ``temperature``: one ``(days, rows, columns)`` block of daily-mean kelvin per storm, in
        the order of ``storms``, read lazily after every precipitation block; stored as
        little-endian float32 (NaN marks a missing value). With a compressed ``codec`` each is a
        zstd-u16 frame when it is exactly counts times a scale and a zstd-f32 frame otherwise.
    codec : {"float32", "zstd-u16", "zstd-f32"}, default "float32"
        How the blocks are stored, as ``write_blob`` describes; ``"float32"`` writes 1.2 (2.0
        with temperature) byte for byte as before, a compressed codec writes 3.0.
    scale : float, optional
        With ``"zstd-u16"``: the depth of one count for every storm that is an array, as
        ``write_blob`` describes. None, the default, derives each storm's scale.

    Returns
    -------
    BlobHeader
        The header written.

    Raises
    ------
    ValueError
        If ``storms`` is empty, holds an object that is not a ``BlobStorm``, mixes or
        repeats source ranks, is out of catalog order, or does not lay out its blocks
        contiguously; if the grid, the record length, the durations, the arrival rate, a
        dense grid, ``data_valid``, or ``provenance`` is invalid in the ways that
        ``write_blob`` rejects; if ``blocks`` is not iterable, yields a block whose shape
        differs from its entry's, or yields fewer or more blocks than there are storms; if
        exactly one of ``temperature`` and ``temperature_blocks`` is given, the layout names
        another number of storms, or a temperature block's shape differs from its layout; or if
        ``codec`` or ``scale`` is invalid, a ``ScaledBlock`` arrives without ``"zstd-u16"``, or a
        block cannot be stored losslessly in ``"zstd-u16"`` (the message names the storm).
    ImportError
        If a compressed codec is requested without ``zstandard``.
    OSError
        If the file cannot be written, or cannot be renamed over ``path``. After a failed
        rename that leaves the complete ``<name>.<token>.partial`` file in place, the error has the
        class of the rename's error, such as ``PermissionError``, and its message names the
        kept file.

    See Also
    --------
    write_blob : Write storm blocks held in memory.
    blob_fingerprint : Recompute the content fingerprint of the written file.
    """
    provenance_document = _provenance_document(provenance)
    codec, block_scale = _codec_options(codec, scale)
    grid = _catalog_grid(grid)
    entries = _stream_entries(storms)
    years, duration, separation, rate, source = _catalog_model(len(entries), record_years, duration_hours,
                                                               time_separation_hours, arrival_rate, arrival_rate_source)
    grids = (_dense_grid(nominal_occurrence, grid, "nominal-occurrence"),
             _dense_grid(climatology_adjustment, grid, "climatology-adjustment"), _data_valid_values(data_valid, grid))
    try:
        iterator = iter(blocks)
    except TypeError:
        raise ValueError(f"blocks must be an iterable of arrays; got {type(blocks).__name__}.") from None
    spans = _grid_spans(entries[-1].block_offset + entries[-1].block_bytes, grids)
    layout, temperature_block = _temperature_draft(entries, spans, temperature, temperature_blocks)
    draft = BlobHeader(BLOB_CONTRACT_VERSION if layout is None else BLOB_TEMPERATURE_VERSION, 0, grid, years,
                       duration, separation, rate, source, entries, _PLACEHOLDER_FINGERPRINT, provenance_document,
                       spans[0], spans[1], spans[2], temperature=layout)

    def block(index: int) -> np.ndarray | ScaledBlock:
        """Take the next block from the stream and check its shape against storm ``index``'s entry."""
        value = next(iterator, _END_OF_BLOCKS)
        if value is _END_OF_BLOCKS:
            raise ValueError(f"blocks ended after {index} of {len(entries)} storms.")
        if isinstance(value, ScaledBlock):
            if codec != "zstd-u16":
                raise ValueError(f"Block {index} is a ScaledBlock, which only the zstd-u16 codec stores; got "
                                 f"codec={codec!r}.")
            shape = value.block.shape
        else:
            value = np.ascontiguousarray(value, dtype="<f4")
            shape = value.shape
        if shape != entries[index].shape:
            raise ValueError(f"Block {index} has shape {shape}; storm {index} of the header has shape "
                             f"{entries[index].shape}.")
        return value

    def finished() -> None:
        """Refuse a stream that yields more blocks than there are storms."""
        if next(iterator, _END_OF_BLOCKS) is not _END_OF_BLOCKS:
            raise ValueError(f"blocks yields more than the {len(entries)} blocks of the storms.")

    if temperature_block is None:
        return _write_file(path, draft, block, grids, None, finished, codec=codec, scale=block_scale)
    block_of, done = temperature_block
    return _write_file(path, draft, block, grids, None, finished, block_of, done, codec=codec, scale=block_scale)


def _grids_end(entries: Sequence[BlobStorm], spans: Sequence[PayloadSpan | None]) -> int:
    """Return the payload offset just past the last precipitation block and the last present grid."""
    end = entries[-1].block_offset + entries[-1].payload_bytes
    for span in spans:
        if span is not None:
            end = max(end, span.offset + span.nbytes)
    return end


def _temperature_draft(entries: Sequence[BlobStorm], spans: Sequence[PayloadSpan | None],
                       temperature: TemperatureLayout | None,
                       temperature_blocks: Iterable[np.ndarray] | None
                       ) -> tuple[BlobTemperature | None,
                                  tuple[Callable[[int], np.ndarray], Callable[[], None]] | None]:
    """Return the placeholder temperature member of a 2.0 draft and its block reader, or ``(None, None)``."""
    if temperature is None and temperature_blocks is None:
        return None, None
    if temperature is None or temperature_blocks is None:
        raise ValueError("temperature and temperature_blocks are given together or not at all.")
    if not isinstance(temperature, TemperatureLayout):
        raise ValueError(f"temperature must be a TemperatureLayout; got {type(temperature).__name__}.")
    if len(temperature.storm_days) != len(entries):
        raise ValueError(f"The temperature layout names {len(temperature.storm_days)} storms; the blob has "
                         f"{len(entries)}.")
    try:
        iterator = iter(temperature_blocks)
    except TypeError:
        raise ValueError("temperature_blocks must be an iterable of arrays.") from None
    offset = _grids_end(entries, spans)
    located = []
    for storm, days in zip(entries, temperature.storm_days):
        located.append(BlobTemperatureStorm(offset, days, block_start(storm.storm_date, temperature.antecedent_hours)))
        offset += 4 * days * storm.rows * storm.columns
    layout = BlobTemperature(temperature.antecedent_hours, temperature.days, tuple(located), _PLACEHOLDER_FINGERPRINT,
                             temperature.inputs_fingerprint, temperature.generator, temperature.generator_version,
                             gap_fill=temperature.gap_fill)

    def block(index: int) -> np.ndarray:
        """Take the next temperature block and check its shape against storm ``index``'s layout."""
        value = next(iterator, _END_OF_BLOCKS)
        if value is _END_OF_BLOCKS:
            raise ValueError(f"temperature_blocks ended after {index} of {len(entries)} storms.")
        array = np.ascontiguousarray(value, dtype="<f4")
        shape = (located[index].days, entries[index].rows, entries[index].columns)
        if array.shape != shape:
            raise ValueError(f"Temperature block {index} has shape {array.shape}; its layout is {shape}.")
        return array

    def finished() -> None:
        """Refuse a stream that yields more temperature blocks than there are storms."""
        if next(iterator, _END_OF_BLOCKS) is not _END_OF_BLOCKS:
            raise ValueError(f"temperature_blocks yields more than the {len(entries)} blocks of the storms.")

    return layout, (block, finished)


def write_catalog_blob(catalog: StormCatalog, path: str | os.PathLike[str], *, provenance: BlobProvenance,
                       source_ranks: Sequence[int] | None = None, data_valid: np.ndarray | None = None,
                       codec: str = "float32", scale: float | None = None) -> BlobHeader:
    """Write a storm catalog to a catalog blob, one storm at a time.

    Each storm's block is hashed and written as it is, so the writer needs no memory beside
    the catalog itself. The content fingerprint computed while writing must equal the
    catalog's own ``content_fingerprint``; otherwise the partial file is removed and
    ``BlobIntegrityError`` is raised. The file is written as ``write_blob`` writes files, and
    a catalog that ``load_blob`` read from a blob is written back to the same bytes when
    ``provenance``, ``source_ranks`` and ``data_valid`` are the ones that blob records.

    Parameters
    ----------
    catalog : stochastics.catalog.catalog.StormCatalog
        Catalog to write, with its storms in catalog order and storm dates in whole seconds,
        for example the catalog that ``stochastics.catalog.readers.read_stormhub_catalog``
        returns.
    path : str or os.PathLike
        Destination file; missing parent directories are created.
    provenance : BlobProvenance
        Provenance recorded in the header.
    source_ranks : sequence of int, optional
        Source rank of every storm in catalog order, distinct and not negative, for example
        ``[row["rank"] for row in metadata]`` with the metadata of ``read_stormhub_catalog``.
        None, the default, records no ranks.
    data_valid : numpy.ndarray, optional
        Boolean ``(rows, columns)`` data-validity mask on the catalog grid, stored as
        ``write_blob`` stores it. None, the default, stores no mask.
    codec : {"float32", "zstd-u16", "zstd-f32"}, default "float32"
        How the storm blocks are stored, as ``write_blob`` describes: ``"float32"`` writes
        version 1.2 byte for byte as before, a compressed codec writes 3.0 with the same content
        fingerprint.
    scale : float, optional
        With ``"zstd-u16"``: the depth of one count for every storm, as ``write_blob``
        describes. None, the default, derives each storm's scale from its block.

    Returns
    -------
    BlobHeader
        The header written.

    Raises
    ------
    TypeError
        If ``catalog`` is not a ``StormCatalog``.
    ValueError
        If the catalog holds no storms, its grid is not a valid blob grid, a storm date has a
        fraction of a second, a value that the header records is not finite, the storms are
        out of catalog order, ``source_ranks`` has the wrong length or repeats a rank,
        ``data_valid`` does not have the grid's shape, ``provenance`` is not a
        ``BlobProvenance``, the catalog carries selection weights, which a blob cannot hold,
        ``codec`` or ``scale`` is invalid, or a block cannot be stored losslessly in
        ``"zstd-u16"`` (the message names the storm).
    BlobIntegrityError
        If the content written does not reproduce the catalog's content fingerprint.
    ImportError
        If a compressed codec is requested without ``zstandard``.
    OSError
        If the file cannot be written, or cannot be renamed over ``path``. After a failed
        rename that leaves the complete ``<name>.<token>.partial`` file in place, the error has the
        class of the rename's error, such as ``PermissionError``, and its message names the
        kept file.

    See Also
    --------
    write_blob : Write storm blocks held in memory.
    verify_blob : Check a blob's content.

    Examples
    --------
    Write a stormhub build to a blob, then check the file:

    >>> from stochastics.catalog.readers import read_stormhub_catalog
    >>> from stochastics.catalog.blob import BlobProvenance, verify_blob, write_catalog_blob
    >>> catalog, metadata, data_valid = read_stormhub_catalog(
    ...     "stormhub-build/72hr-events", record_years=45.915)  # doctest: +SKIP
    >>> header = write_catalog_blob(
    ...     catalog, "catalog.blob",
    ...     provenance=BlobProvenance(selection="every ranked storm of a stormhub build"),
    ...     source_ranks=[row["rank"] for row in metadata], data_valid=data_valid)  # doctest: +SKIP
    >>> verify_blob("catalog.blob").content_fingerprint == catalog.content_fingerprint  # doctest: +SKIP
    True
    """
    provenance_document = _provenance_document(provenance)
    codec, block_scale = _codec_options(codec, scale)
    if not isinstance(catalog, StormCatalog):
        raise TypeError(f"catalog must be a StormCatalog; got {type(catalog).__name__}.")
    if catalog.has_selection_weights:
        raise ValueError("A catalog blob has no place for selection weights: write the unweighted catalog and apply "
                         "the weights to the loaded catalog (StormCatalog.with_selection_weights).")
    grid = _catalog_grid(catalog.grid)
    storms = catalog.storms
    count = len(storms)
    if count == 0:
        raise ValueError("The catalog holds no storms.")
    ranks: list[int | None] = [None] * count
    if source_ranks is not None:
        ranks = list(source_ranks)
        if len(ranks) != count:
            raise ValueError(f"source_ranks holds {len(ranks)} ranks for {count} storms.")
        if len(set(ranks)) != count:
            raise ValueError("source_ranks must be distinct.")
    entries: list[BlobStorm] = []
    offset = 0
    for index, storm in enumerate(storms):
        if storm.storm_date.microsecond:
            raise ValueError(f"Storm {index} starts at a fraction of a second; a blob records whole seconds.")
        try:
            entry = BlobStorm(storm.storm_date, storm.step_hours, storm.exposure_years,
                              storm.source_basin_average_depth, storm.source_row, storm.source_column,
                              storm.footprint_row, storm.footprint_column, storm.steps, storm.footprint_rows,
                              storm.footprint_columns, offset, ranks[index])
        except ValueError as error:
            raise ValueError(f"Storm {index} of the catalog: {error}") from None
        if entries:
            previous = entries[-1]
            if entry.storm_date < previous.storm_date or (
                    entry.storm_date == previous.storm_date and entry.source_rank is not None
                    and previous.source_rank is not None and entry.source_rank < previous.source_rank):
                raise ValueError(f"Storm {index} of the catalog is out of catalog order (ascending storm date, then "
                                 "ascending source rank).")
        entries.append(entry)
        offset += entry.block_bytes
    nominal = catalog.nominal_occurrence
    climatology = catalog.climatology_adjustment
    grids = (None if nominal is None else np.ascontiguousarray(nominal, dtype="<f8"),
             None if climatology is None else np.ascontiguousarray(climatology, dtype="<f8"),
             _data_valid_values(data_valid, grid))
    spans = _grid_spans(offset, grids)
    draft = BlobHeader(BLOB_CONTRACT_VERSION, 0, grid, _finite(catalog.record_years, "record_years"),
                       _finite(catalog.duration_hours, "duration_hours"),
                       _finite(catalog.time_separation_hours, "time_separation_hours"),
                       _finite(catalog.arrival_rate, "arrival_rate"), catalog.arrival_rate_source, tuple(entries),
                       _PLACEHOLDER_FINGERPRINT, provenance_document, spans[0], spans[1], spans[2])
    return _write_file(path, draft, lambda index: storms[index].block.reshape(-1), grids, catalog.content_fingerprint,
                       codec=codec, scale=block_scale)


def data_validity_fingerprint(data_valid: np.ndarray) -> str:
    """Return the identity of a data-validity mask: the SHA-256 of one 0 or 1 byte per cell.

    The bytes follow the mask's row-major order (row 0 at the bottom), so the identity is the
    data-validity fingerprint of the same mask. The mask lies outside the
    content fingerprint, so a consumer that relies on it records this identity beside the
    catalog's.

    Parameters
    ----------
    data_valid : numpy.ndarray
        The boolean ``(rows, columns)`` mask that ``load_blob`` returns, or a flat row-major
        boolean array.

    Returns
    -------
    str
        Sixty-four lower-case hexadecimal characters.

    Raises
    ------
    ValueError
        If ``data_valid`` is not a boolean array.

    Examples
    --------
    >>> import numpy as np
    >>> data_validity_fingerprint(np.array([[True, False]]))[:16]
    '47dc540c94ceb704'
    """
    mask = np.asarray(data_valid)
    if mask.dtype != np.bool_:
        raise ValueError(f"data_valid must be a boolean array; got dtype {mask.dtype}.")
    return hashlib.sha256(np.ascontiguousarray(mask, dtype=np.uint8).tobytes()).hexdigest()


def _read_doubles(handle: BinaryIO, offset: int, count: int, source: Path) -> np.ndarray:
    """Read ``count`` little-endian float64 values that start at file byte ``offset``."""
    values = np.empty(count, dtype="<f8")
    _read_region(handle, offset, _byte_view(values), source)
    return values


def _mark_observed(observed: np.ndarray, storm: BlobStorm, block: np.ndarray) -> None:
    """Mark the grid cells where a block holds a nonzero depth in any step, skipping footprint cells off the grid."""
    rows, columns = observed.shape
    row_low, row_high = max(storm.footprint_row, 0), min(storm.footprint_row + storm.rows, rows)
    column_low, column_high = max(storm.footprint_column, 0), min(storm.footprint_column + storm.columns, columns)
    if row_low >= row_high or column_low >= column_high:
        return
    window = block[:, row_low - storm.footprint_row:row_high - storm.footprint_row,
                   column_low - storm.footprint_column:column_high - storm.footprint_column]
    observed[row_low:row_high, column_low:column_high] |= np.any(window != 0.0, axis=0)


def _check_loadable(header: BlobHeader, source: Path) -> None:
    """Refuse what the reference reader refuses beyond the header checks: misfit dense grids, misordered or repeated ranks."""
    cells = header.grid.rows * header.grid.columns
    for name in ("nominal_occurrence", "climatology_adjustment"):
        span = getattr(header, name)
        if span is not None and span.count != cells:
            raise ValueError(f"The {name} grid of {source} holds {span.count} values; the grid has {cells} cells.")
    ranks = [storm.source_rank for storm in header.storms if storm.source_rank is not None]
    if len(set(ranks)) != len(ranks):
        raise ValueError(f"The storms of {source} repeat a source rank.")
    for index in range(1, len(header.storms)):
        previous, storm = header.storms[index - 1], header.storms[index]
        if storm.storm_date < previous.storm_date or (
                storm.storm_date == previous.storm_date and storm.source_rank is not None
                and previous.source_rank is not None and storm.source_rank < previous.source_rank):
            raise ValueError(f"Storm {index} of {source} is out of catalog order (ascending storm date, then "
                             "ascending source rank).")


def load_blob(path: str | os.PathLike[str], *, top: int | None = None, mapped: bool = False,
              verified_fingerprint: str | None = None, decoded_cache_bytes: int = DECODED_CACHE_BYTES
              ) -> tuple[StormCatalog, list[BlobStorm], np.ndarray]:
    """Load a catalog blob into a ``StormCatalog``, checking its content fingerprint.

    With ``top=None`` every block is read into its own array and the content fingerprint of
    the rebuilt catalog must equal the header's ``content_fingerprint``. With ``top=k`` only the
    ``k`` storms with the largest source basin-average depths, as
    ``StormCatalog.truncate_to_top(k)`` selects them, are kept, and the arrival rate is
    rescaled as that method rescales it; every block is still read and hashed, through one
    reused buffer, and the fingerprint of the blob's whole content must equal the header's
    before the catalog is built. The catalog then holds ``BlobHeader.resident_bytes(k)`` bytes
    instead of the full catalog, and the process needs one more buffer as large as the largest
    block.

    With ``mapped=True`` no block is copied: the file is memory-mapped read-only once and every
    storm's block is a read-only view of the mapping, so the operating system pages the blocks
    in on demand and keeps them in its page cache, and a catalog larger than the machine's memory
    loads. The checks, the selection, the fingerprints and every value are those of the default
    load, bit for bit; the views stay valid as long as the catalog (or any block) is referenced,
    and on Windows the file cannot be replaced while they live.

    A compressed (version 3.0) blob is decoded one block at a time, each block into a read-only
    array of its own, and its fingerprint is checked on the decoded float32 values, so the catalog
    is the one the float32 blob of the same storms loads. A zstd frame cannot be mapped: with
    ``mapped=True`` a compressed blob is loaded on demand instead. Every block is decoded once, in
    bounded memory, to hash the content (none with ``verified_fingerprint``), and each kept storm
    holds its frame's location (``CatalogStorm.is_on_demand``): its ``block`` is decoded when read,
    through a cache of at most ``decoded_cache_bytes`` decoded bytes shared by the catalog's storms,
    and each decode checks the frame's zstd content checksum. The catalog then holds the cache
    instead of the decoded catalog, and every value and fingerprint is the resident load's.

    Parameters
    ----------
    path : str or os.PathLike
        Path of the blob file.
    top : int, optional
        Number of deepest storms to load, from 1 to the number of storms. None, the default,
        loads every storm.
    mapped : bool, optional
        Memory-map the blocks instead of reading them into arrays. False, the default, reads
        them.
    verified_fingerprint : str, optional
        The content fingerprint an earlier full verification of this unchanged file recomputed (a
        verification receipt), for a mapped load of every storm. For a compressed blob no block is
        decoded to load it, and each block's frame checksum is checked when the block is read; a
        caller that has no receipt of this file but holds the catalog fingerprint its work was decided
        on (a recipe's, for export-event jobs) may pass that: the header must name it,
        the header's own digest guards the header, and the checksums guard the frames read. Given, the header's
        ``content_fingerprint`` must equal it and no block is hashed: the catalog carries it and is
        deferred, so a catalog derived from it (``with_arrival_rate``,
        ``CatalogTemperature.attach``) hashes nothing until a fingerprint is used, and
        ``StormCatalog.with_verified_fingerprints`` binds the receipt's identities of the derived
        catalog; a further derivation reads the parent's fingerprint, so bind them first. The header and the dense grids are still checked, and a blob without a
        data-validity grid still reads its blocks once (unhashed) to derive the mask. None, the
        default, verifies.
    decoded_cache_bytes : int, default ``DECODED_CACHE_BYTES``
        The decoded bytes the storms of a compressed blob loaded with ``mapped=True`` keep cached; at
        least 0 (0 decodes a block on every read). Ignored by every other load.

    Returns
    -------
    catalog : stochastics.catalog.catalog.StormCatalog
        The rebuilt catalog. With ``top=k`` it is the catalog that truncating the full catalog
        to its ``k`` deepest storms gives, with that catalog's content fingerprint.
    storms : list of BlobStorm
        Header entries of the storms in ``catalog``, in catalog order.
    data_valid : numpy.ndarray
        Boolean ``(rows, columns)`` array on the catalog grid, row 0 at the bottom, for
        ``stochastics.geometry.CellWeightMask.restrict``: the blob's data-validity grid when it
        has one, and otherwise true for every cell where a block of any of the blob's storms
        holds a nonzero depth.

    Raises
    ------
    BlobIntegrityError
        If the fingerprint of the content read differs from the header's
        ``content_fingerprint``, the header's differs from ``verified_fingerprint``, or the
        data-validity grid differs from its checksum.
    ValueError
        If ``read_blob_header`` rejects the file, the blob holds no storms, ``verified_fingerprint``
        is given without ``mapped=True`` or with ``top``, ``top`` is not
        None and not an integer from 1 to the number of storms, a dense grid does not hold one
        value per cell, the storms are out of catalog order or repeat a source rank, the
        data-validity grid holds a value other than 0.0 or 1.0, or the file ends before a block
        or grid.
    OSError
        If the file cannot be read.

    See Also
    --------
    verify_blob : Check a blob's content without building the catalog.
    data_validity_fingerprint : The identity of the returned mask.
    stochastics.catalog.catalog.StormCatalog.truncate_to_top : Truncate a catalog that is already loaded.

    Notes
    -----
    A mask derived from depths marks a cell that holds observations but is dry in every
    storm as false, where a mask derived from missing-data markers in the source files marks
    it true, so write the source mask into the blob when one exists.

    The loader refuses what the ``StormCatalogBlob`` reader refuses, with two exceptions
    that keep the contract of this module: it does not validate the rebuilt catalog (call
    ``StormCatalog.validate``), and it accepts payload extents that do not tile the payload,
    such as a blob whose mask entry was removed from the header. A corrupt payload is refused
    by the fingerprint and checksum checks either way. The blocks of the returned catalog are
    read-only arrays of their own.

    Examples
    --------
    Load a blob, or only its 459 deepest storms, and remove the cells that hold no
    observations from the transposition domain:

    >>> from stochastics.catalog.blob import load_blob
    >>> from stochastics.catalog.readers import read_geopackage_polygon
    >>> from stochastics.geometry import rasterize, valid_placements
    >>> catalog, storms, data_valid = load_blob("catalog.blob")  # doctest: +SKIP
    >>> deepest, kept, _ = load_blob("catalog.blob", top=459)  # doctest: +SKIP
    >>> domain = rasterize(read_geopackage_polygon("TranspositionDomain.gpkg"), catalog.grid)  # doctest: +SKIP
    >>> watershed = rasterize(read_geopackage_polygon("WatershedBoundary.gpkg"), catalog.grid)  # doctest: +SKIP
    >>> region = valid_placements(watershed, domain.restrict(data_valid))  # doctest: +SKIP
    """
    source = Path(path)
    header = read_blob_header(source)
    total = len(header.storms)
    if total == 0:
        raise ValueError(f"{source} holds no storms.")
    _check_loadable(header, source)
    if verified_fingerprint is not None:
        if not mapped or top is not None:
            raise ValueError("verified_fingerprint applies to a mapped load of every storm (mapped=True, top=None).")
        if header.content_fingerprint != verified_fingerprint:
            raise BlobIntegrityError(f"The header of {source} records the content fingerprint "
                                     f"{header.content_fingerprint}, not the verified {verified_fingerprint}; verify "
                                     "the file again.")
    kept = list(range(total)) if top is None else header.top_storm_indices(top)
    kept_set = set(kept)
    on_demand = mapped and header.codec != "float32"
    cache = _FrameCache(source, decoded_cache_bytes) if on_demand else None
    scratch = None if (top is None or mapped) and not on_demand else np.empty(
        max(storm.value_count for storm in header.storms), dtype="<f4")
    observed = np.zeros(header.grid.shape, dtype=bool) if header.data_valid is None else None
    stream = None
    storms: list[CatalogStorm] = []
    with open(source, "rb", buffering=0) as handle:
        mapping = (mmap.mmap(handle.fileno(), 0, access=mmap.ACCESS_READ) if mapped and header.codec == "float32"
                   else None)
        grids = [None if span is None else _read_doubles(handle, header.payload_offset + span.offset, span.count, source)
                 for span in (header.nominal_occurrence, header.climatology_adjustment, header.data_valid)]
        if header.data_valid_sha256 is not None:
            if hashlib.sha256(_byte_view(grids[2])).hexdigest() != header.data_valid_sha256:
                raise BlobIntegrityError(f"The data_valid grid of {source} does not match its checksum.")
        if grids[2] is not None and not np.all((grids[2] == 0.0) | (grids[2] == 1.0)):
            raise ValueError(f"The data_valid grid of {source} holds a value other than 0.0 or 1.0.")
        # An on-demand load hashes each block as it passes, so the catalog is never hashed again from its blocks.
        if top is not None or (on_demand and verified_fingerprint is None):
            stream = _stream_prefix(header.grid, header.record_years, header.arrival_rate, header.arrival_rate_source,
                                    header.duration_hours, header.time_separation_hours)
            for values in grids[:2]:
                _stream_grid_presence(stream, None if values is None else int(values.size))
                if values is not None:
                    stream.raw(_byte_view(values))
            stream.int32(total)
        for index, storm in enumerate(header.storms):
            keep = index in kept_set
            if on_demand:
                assert cache is not None
                if stream is not None or observed is not None:  # hashed or scanned once, never kept
                    values = _read_block(handle, header, index, source, scratch)
                    if stream is not None:
                        _stream_storm_fields(stream, storm)
                        stream.raw(_byte_view(values))
                    if observed is not None:
                        _mark_observed(observed, storm, values.reshape(storm.shape))
                if keep:
                    storms.append(CatalogStorm._on_demand(
                        _encoded_storm_block(cache, header, index), storm.footprint_row, storm.footprint_column,
                        storm.step_hours, storm.storm_date, storm.source_row, storm.source_column,
                        storm.source_basin_average_depth, storm.exposure_years))
                continue
            if mapping is not None and storm.encoded_bytes is None:
                end = header.payload_offset + storm.block_offset + 4 * storm.value_count
                if end > len(mapping):
                    raise ValueError(f"{source} ends before the block of storm {index}.")
                values = np.frombuffer(mapping, dtype="<f4", count=storm.value_count,
                                       offset=header.payload_offset + storm.block_offset)
            else:  # read, or decoded when compressed (a compressed block cannot be mapped), one block at a time
                out = None if keep or scratch is None else scratch
                values = _read_block(handle, header, index, source, out)
            if stream is not None:
                _stream_storm_fields(stream, storm)
                stream.raw(_byte_view(values))
            block = values.reshape(storm.shape)
            if observed is not None:
                _mark_observed(observed, storm, block)
            if keep:
                mapped_block = mapping is not None and storm.encoded_bytes is None
                block = values.reshape(storm.shape) if mapped_block else _freeze(values).reshape(storm.shape)
                storms.append(CatalogStorm(block, storm.footprint_row, storm.footprint_column, storm.step_hours,
                                           storm.storm_date, storm.source_row, storm.source_column,
                                           storm.source_basin_average_depth, storm.exposure_years))
    if stream is not None and stream.hexdigest() != header.content_fingerprint:
        raise BlobIntegrityError(f"The content of {source} has fingerprint {stream.hexdigest()}, but its header "
                                 f"records {header.content_fingerprint}.")
    rate = None
    if header.arrival_rate_source != "record_count":
        rate = header.arrival_rate * _retained_share([storm.exposure_years for storm in header.storms], kept)
    arguments = (header.grid, storms, header.record_years, header.duration_hours,
                 header.time_separation_hours, grids[0], grids[1], rate, header.arrival_rate_source)
    if verified_fingerprint is not None:
        catalog = StormCatalog._deferred(*arguments).with_verified_fingerprints(verified_fingerprint)
    elif on_demand and top is None:  # the stream above verified the whole content
        catalog = StormCatalog._deferred(*arguments).with_verified_fingerprints(header.content_fingerprint)
    else:
        catalog = StormCatalog(*arguments)
    if top is None and catalog.content_fingerprint != header.content_fingerprint:
        raise BlobIntegrityError(f"The catalog loaded from {source} has fingerprint {catalog.content_fingerprint}, "
                                 f"but its header records {header.content_fingerprint}.")
    data_valid = observed if observed is not None else (grids[2] != 0.0).reshape(header.grid.shape)
    return catalog, [header.storms[index] for index in kept], data_valid


class BlobStream:
    """Read a catalog blob's storms one block at a time, with the checks of ``load_blob``.

    The streaming form of ``load_blob`` for a consumer that builds its own catalog from the
    blocks, such as a catalog of tens of gigabytes that must never be held twice: the
    header, the dense grids and the data-validity grid are read and checked when the stream
    opens, and ``blocks`` yields every kept storm's block through one reused buffer. With
    ``verify=True`` every block is hashed and the fingerprint of the blob's whole content must
    equal the header's ``content_fingerprint`` when the iteration ends; with ``verify=False``
    the consumer checks the catalog it builds (the fingerprint of a whole catalog rebuilt from
    every block equals the header's).

    Parameters
    ----------
    path : str or os.PathLike
        Path of the blob file.
    top : int, optional
        Number of deepest storms to keep, selected as ``load_blob`` selects them. None, the
        default, keeps every storm.
    verify : bool, optional
        Whether ``blocks`` hashes the content and checks it against the header. None, the
        default, verifies exactly when ``top`` is given, since a truncated catalog cannot
        reproduce the header's fingerprint.

    Raises
    ------
    BlobIntegrityError
        If the data-validity grid differs from its checksum.
    ValueError
        If ``load_blob`` would refuse the file for its header, its dense grids or its storm
        order, or ``top`` is out of range.
    OSError
        If the file cannot be read.

    See Also
    --------
    load_blob : Load the blob into a ``StormCatalog``.

    Examples
    --------
    >>> from stochastics.catalog.blob import BlobStream
    >>> stream = BlobStream("catalog.blob", top=50)  # doctest: +SKIP
    >>> blocks = [block.copy() for _storm, block in stream.blocks()]  # doctest: +SKIP
    >>> mask = stream.data_valid  # doctest: +SKIP
    """

    def __init__(self, path: str | os.PathLike[str], *, top: int | None = None, verify: bool | None = None) -> None:
        self._source = Path(path)
        header = read_blob_header(self._source)
        if not header.storms:
            raise ValueError(f"{self._source} holds no storms.")
        _check_loadable(header, self._source)
        self._header = header
        self._kept = tuple(range(len(header.storms)) if top is None else header.top_storm_indices(top))
        self._verify = top is not None if verify is None else bool(verify)
        with open(self._source, "rb", buffering=0) as handle:
            grids = [None if span is None else _read_doubles(handle, header.payload_offset + span.offset, span.count,
                                                             self._source)
                     for span in (header.nominal_occurrence, header.climatology_adjustment, header.data_valid)]
        if header.data_valid_sha256 is not None:
            if hashlib.sha256(_byte_view(grids[2])).hexdigest() != header.data_valid_sha256:
                raise BlobIntegrityError(f"The data_valid grid of {self._source} does not match its checksum.")
        if grids[2] is not None and not np.all((grids[2] == 0.0) | (grids[2] == 1.0)):
            raise ValueError(f"The data_valid grid of {self._source} holds a value other than 0.0 or 1.0.")
        for values in grids[:2]:
            if values is not None:
                values.setflags(write=False)
        self._nominal, self._climatology = grids[0], grids[1]
        self._data_valid = None if grids[2] is None else (grids[2] != 0.0).reshape(header.grid.shape)

    @property
    def header(self) -> BlobHeader:
        """The checked header."""
        return self._header

    @property
    def kept(self) -> tuple[int, ...]:
        """The catalog indices of the kept storms, ascending (catalog order)."""
        return self._kept

    @property
    def storms(self) -> tuple[BlobStorm, ...]:
        """The header entries of the kept storms, in catalog order."""
        return tuple(self._header.storms[index] for index in self._kept)

    @property
    def nominal_occurrence(self) -> np.ndarray | None:
        """The nominal-occurrence grid, flat row-major float64 (read-only), or None."""
        return self._nominal

    @property
    def climatology_adjustment(self) -> np.ndarray | None:
        """The climatology-adjustment grid, flat row-major float64 (read-only), or None."""
        return self._climatology

    @property
    def arrival_rate(self) -> float | None:
        """The explicit arrival rate of the kept catalog, or None for a record-count rate.

        A truncated catalog's rate is rescaled as ``StormCatalog.truncate_to_top`` rescales it.
        """
        header = self._header
        if header.arrival_rate_source == "record_count":
            return None
        return header.arrival_rate * _retained_share([storm.exposure_years for storm in header.storms],
                                                     list(self._kept))

    @property
    def data_valid(self) -> np.ndarray:
        """The boolean ``(rows, columns)`` data-validity mask, as ``load_blob`` returns it.

        A blob without a data-validity grid derives the mask from its blocks, so the mask is
        available once ``blocks`` has been iterated to its end.

        Raises
        ------
        RuntimeError
            If the mask is derived from the blocks and their iteration has not finished.
        """
        if self._data_valid is None:
            raise RuntimeError("The data-validity mask is derived from the blocks; iterate blocks() to its end first.")
        return self._data_valid

    def blocks(self) -> Iterator[tuple[BlobStorm, np.ndarray]]:
        """Yield every kept storm's header entry and depth block, in catalog order.

        Every block of the blob is read when the content is verified or the data-validity mask
        is derived from the blocks, and only the kept ones otherwise. A yielded block is a
        read-only view of one reused buffer, valid until the next item, so copy it to keep it.
        A compressed block (version 3.0) is decoded into that buffer when its turn comes, so
        memory holds one decoded block and its frame, and the fingerprint is checked on the
        decoded float32 values.

        Yields
        ------
        tuple of (BlobStorm, numpy.ndarray)
            The storm's header entry and its ``(steps, rows, columns)`` float32 block.

        Raises
        ------
        BlobIntegrityError
            If the content is verified and its fingerprint differs from the header's.
        OSError
            If the file cannot be read or ends before a block.
        """
        header, source = self._header, self._source
        kept = set(self._kept)
        observed = np.zeros(header.grid.shape, dtype=bool) if header.data_valid is None else None
        read_all = self._verify or observed is not None
        buffer = np.empty(max(storm.value_count for storm in header.storms), dtype="<f4")
        stream = None
        if self._verify:
            stream = _stream_prefix(header.grid, header.record_years, header.arrival_rate, header.arrival_rate_source,
                                    header.duration_hours, header.time_separation_hours)
            for values in (self._nominal, self._climatology):
                _stream_grid_presence(stream, None if values is None else int(values.size))
                if values is not None:
                    stream.raw(_byte_view(values))
            stream.int32(len(header.storms))
        with open(source, "rb", buffering=0) as handle:
            for index, storm in enumerate(header.storms):
                if index not in kept and not read_all:
                    continue
                values = _read_block(handle, header, index, source, buffer)  # decoded into the buffer when compressed
                if stream is not None:
                    _stream_storm_fields(stream, storm)
                    stream.raw(_byte_view(values))
                block = values.reshape(storm.shape)
                if observed is not None:
                    _mark_observed(observed, storm, block)
                if index in kept:
                    view = block.view()
                    view.setflags(write=False)
                    yield storm, view
        if stream is not None and stream.hexdigest() != header.content_fingerprint:
            raise BlobIntegrityError(f"The content of {source} has fingerprint {stream.hexdigest()}, but its header "
                                     f"records {header.content_fingerprint}.")
        if observed is not None:
            self._data_valid = observed
