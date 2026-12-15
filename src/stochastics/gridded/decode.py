"""Decompress chunks and assemble domain windows for AORC arrays.

``decode_chunk`` turns one cached, zstd-compressed Zarr chunk into a read-only array of the
full chunk shape; Zarr version 2 stores edge chunks at the full shape too. ``DomainWindow``
names the latitude and longitude index window of a scan domain, and ``assemble_block``
cuts one time chunk of that window out of the decoded spatial chunks it intersects,
filling chunks the source reported absent with the fill value.

The module implements the storage layout of Section 1, "Source dataset: NOAA AORC v1.1,
1 km", and the index window of Section 2.5, "Grid and index conventions", of the forcing
contracts.
"""

from __future__ import annotations

import operator
from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np

from stochastics.gridded.aorc import ArraySpec, chunk_ranges
from stochastics.gridded.conventions import FILL_VALUE

try:
    import zstandard
except ImportError as error:  # pragma: no cover - only without the gridded extra
    raise ImportError('stochastics.gridded.decode needs zstandard; install "hydrostochastics[gridded]".') from error

__all__ = ["DomainWindow", "assemble_block", "decode_chunk", "decode_chunk_into"]


def decode_chunk(data: bytes, spec: ArraySpec) -> np.ndarray:
    """Decompress one Zarr chunk into a read-only array of the full chunk shape.

    Parameters
    ----------
    data : bytes
        The chunk object exactly as stored: one zstd frame.
    spec : ArraySpec
        Specification of the array the chunk belongs to; its compressor must be zstd.

    Returns
    -------
    numpy.ndarray
        Read-only array of shape ``spec.chunks`` and dtype ``spec.dtype``, in C order.

    Raises
    ------
    ValueError
        If the array is not zstd-compressed, the frame header records a content size other
        than the chunk shape times the item size (checked before decompressing), or the
        decompressed length differs from that size.
    zstandard.ZstdError
        If ``data`` is not a valid zstd frame.
    """
    if spec.compressor != "zstd":
        raise ValueError(f"Array {spec.name!r} uses compressor {spec.compressor!r}; only zstd chunks are supported.")
    dtype = np.dtype(spec.dtype)
    expected = int(np.prod(spec.chunks, dtype=np.int64)) * dtype.itemsize
    frame = bytes(data)
    # zstandard applies max_output_size only to frames that record no content size (-1).
    declared = zstandard.frame_content_size(frame)
    if declared not in (-1, expected):
        raise ValueError(f"A chunk of {spec.name!r} declares a decompressed size of {declared} bytes; "
                         f"its chunk shape {spec.chunks} needs {expected}.")
    raw = zstandard.ZstdDecompressor().decompress(frame, max_output_size=expected)
    if len(raw) != expected:
        raise ValueError(f"A chunk of {spec.name!r} decompressed to {len(raw)} bytes; "
                         f"its chunk shape {spec.chunks} needs {expected}.")
    return np.frombuffer(raw, dtype=dtype).reshape(spec.chunks)


@dataclass(frozen=True)
class DomainWindow:
    """Half-open latitude and longitude index window of a scan domain.

    Row ``r`` of the window is latitude index ``lat_start + r`` and column ``c`` is
    longitude index ``lon_start + c``. AORC latitudes ascend, so row 0 is the southernmost
    row, which is the catalog grid's row-0-bottom convention.

    Parameters
    ----------
    lat_start : int
        First latitude index; not negative.
    lat_stop : int
        One past the last latitude index; greater than ``lat_start``.
    lon_start : int
        First longitude index; not negative.
    lon_stop : int
        One past the last longitude index; greater than ``lon_start``.
    """

    lat_start: int
    lat_stop: int
    lon_start: int
    lon_stop: int

    def __post_init__(self) -> None:
        """Validate the bounds."""
        for name in ("lat_start", "lat_stop", "lon_start", "lon_stop"):
            object.__setattr__(self, name, operator.index(getattr(self, name)))
        if not 0 <= self.lat_start < self.lat_stop:
            raise ValueError(f"The latitude window must satisfy 0 <= lat_start < lat_stop; "
                             f"got lat_start={self.lat_start}, lat_stop={self.lat_stop}.")
        if not 0 <= self.lon_start < self.lon_stop:
            raise ValueError(f"The longitude window must satisfy 0 <= lon_start < lon_stop; "
                             f"got lon_start={self.lon_start}, lon_stop={self.lon_stop}.")

    @property
    def shape(self) -> tuple[int, int]:
        """Window shape as ``(rows, columns)``."""
        return (self.lat_stop - self.lat_start, self.lon_stop - self.lon_start)

    def validate(self, spec: ArraySpec) -> None:
        """Check that the window lies inside an array's latitude and longitude axes.

        Parameters
        ----------
        spec : ArraySpec
            A three-axis ``(time, latitude, longitude)`` array.

        Raises
        ------
        ValueError
            If ``spec`` does not have three axes, or the window extends beyond its latitude
            or longitude axis.
        """
        if len(spec.shape) != 3:
            raise ValueError(f"Array {spec.name!r} must have axes (time, latitude, longitude); got shape {spec.shape}.")
        if self.lat_stop > spec.shape[1] or self.lon_stop > spec.shape[2]:
            raise ValueError(f"The window {self} extends beyond the latitude and longitude lengths "
                             f"{spec.shape[1:]} of array {spec.name!r}.")


def assemble_block(spec: ArraySpec, window: DomainWindow, time_chunk: int,
                   chunks: Mapping[tuple[int, int], np.ndarray | None]) -> np.ndarray:
    """Cut one time chunk of a domain window out of decoded spatial chunks.

    Parameters
    ----------
    spec : ArraySpec
        The int16 ``(time, latitude, longitude)`` precipitation array.
    window : DomainWindow
        The domain window.
    time_chunk : int
        Index of the time chunk.
    chunks : collections.abc.Mapping
        ``(latitude_chunk, longitude_chunk)`` to the decoded chunk of shape
        ``spec.chunks``, or to None for a chunk the source reported absent. It must hold
        every spatial chunk the window intersects; other entries are ignored.

    Returns
    -------
    numpy.ndarray
        An int16 array of shape ``(stamps_in_chunk, rows, columns)``, where
        ``stamps_in_chunk = min(chunk_t, shape_t - time_chunk * chunk_t)``; cells of absent
        chunks hold ``FILL_VALUE``.

    Raises
    ------
    KeyError
        If a spatial chunk the window intersects is not in ``chunks``; the message names
        its chunk key.
    ValueError
        If the window lies outside the array, ``time_chunk`` is out of range, or a decoded
        chunk has the wrong shape or is not a 16-bit integer array.
    """
    window.validate(spec)
    time_chunk = operator.index(time_chunk)
    chunk_t, chunk_y, chunk_x = spec.chunks
    if not 0 <= time_chunk < spec.chunk_count(0):
        raise ValueError(f"Time chunk {time_chunk} is outside array {spec.name!r}, "
                         f"which has {spec.chunk_count(0)} time chunks.")
    stamps = min(chunk_t, spec.shape[0] - time_chunk * chunk_t)
    rows, columns = window.shape
    block = np.full((stamps, rows, columns), FILL_VALUE, dtype=np.int16)
    for chunk_row in chunk_ranges(window.lat_start, window.lat_stop, chunk_y):
        row0 = chunk_row * chunk_y
        lat_low, lat_high = max(window.lat_start, row0), min(window.lat_stop, row0 + chunk_y)
        for chunk_column in chunk_ranges(window.lon_start, window.lon_stop, chunk_x):
            if (chunk_row, chunk_column) not in chunks:
                raise KeyError(f"The spatial chunk {spec.chunk_key((time_chunk, chunk_row, chunk_column))} is needed "
                               "but was not supplied.")
            decoded = chunks[(chunk_row, chunk_column)]
            if decoded is None:
                continue
            if decoded.shape != spec.chunks or decoded.dtype.kind != "i" or decoded.dtype.itemsize != 2:
                raise ValueError(f"The decoded chunk {spec.chunk_key((time_chunk, chunk_row, chunk_column))} must be "
                                 f"a 16-bit integer array of shape {spec.chunks}; got {decoded.dtype} {decoded.shape}.")
            column0 = chunk_column * chunk_x
            lon_low, lon_high = max(window.lon_start, column0), min(window.lon_stop, column0 + chunk_x)
            block[:, lat_low - window.lat_start : lat_high - window.lat_start,
                  lon_low - window.lon_start : lon_high - window.lon_start] = \
                decoded[:stamps, lat_low - row0 : lat_high - row0, lon_low - column0 : lon_high - column0]
    return block


def decode_chunk_into(data: bytes, spec: ArraySpec, out: np.ndarray,
                      decompressor: zstandard.ZstdDecompressor) -> np.ndarray:
    """Decompress one Zarr chunk into a preallocated buffer with the checks of ``decode_chunk``.

    The values are those of ``decode_chunk``, about twice as fast, because no output array is
    allocated. A reader that decodes many chunks keeps one buffer and one decompressor a thread.

    Parameters
    ----------
    data : bytes
        The chunk object exactly as stored: one zstd frame.
    spec : ArraySpec
        Specification of the array the chunk belongs to; its compressor must be zstd.
    out : numpy.ndarray
        A writable, C-contiguous, one-dimensional array of ``spec.dtype`` with room for exactly
        one chunk.
    decompressor : zstandard.ZstdDecompressor
        The decompressor; it must not be used by another thread at the same time.

    Returns
    -------
    numpy.ndarray
        A view of ``out`` with shape ``spec.chunks``, which the next call overwrites, so a caller
        that keeps values copies them.

    Raises
    ------
    ValueError
        If the array is not zstd-compressed, ``out`` is not such a buffer, the frame header records
        a content size other than the chunk's (checked before decompressing), or the frame
        decompresses to fewer or more bytes than the chunk.
    zstandard.ZstdError
        If ``data`` is not a valid zstd frame.
    """
    if spec.compressor != "zstd":
        raise ValueError(f"Array {spec.name!r} uses compressor {spec.compressor!r}; only zstd chunks are supported.")
    dtype = np.dtype(spec.dtype)
    expected = int(np.prod(spec.chunks, dtype=np.int64)) * dtype.itemsize
    if (out.dtype != dtype or out.ndim != 1 or out.nbytes != expected or not out.flags.c_contiguous
            or not out.flags.writeable):
        raise ValueError(f"out must be a writable contiguous one-dimensional {dtype} array of {expected} bytes; "
                         f"got {out.dtype} with shape {out.shape}.")
    declared = zstandard.frame_content_size(data)
    if declared not in (-1, expected):
        raise ValueError(f"A chunk of {spec.name!r} declares a decompressed size of {declared} bytes; "
                         f"its chunk shape {spec.chunks} needs {expected}.")
    view = memoryview(out.view(np.uint8))
    filled = 0
    with decompressor.stream_reader(data) as reader:
        while filled < expected:
            count = reader.readinto(view[filled:])
            if count == 0:
                break
            filled += count
        overflow = filled == expected and len(reader.read(1)) > 0
    if filled != expected or overflow:
        size = f"more than {expected}" if overflow else str(filled)
        raise ValueError(f"A chunk of {spec.name!r} decompressed to {size} bytes; "
                         f"its chunk shape {spec.chunks} needs {expected}.")
    return out.reshape(spec.chunks)
