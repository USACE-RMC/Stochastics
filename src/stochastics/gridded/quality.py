"""Report implausible hourly precipitation values, flagging them and never changing them.

The AORC archive holds occasional single-hour values that no storm produces, such as a speckle
of cells with tens of inches in one hour. Such a value passes into every product built from its
window unchanged: a storm statistics table (Section 7.1 of the forcing contracts) and a catalog
blob (Section 9) hold exactly what the archive holds, and filtering would change their bytes and
fingerprints. This module reports those values instead, beside the products:

- ``count_threshold`` turns an hourly threshold in inches into the smallest stored AORC count
  whose depth reaches it, with the store-declared decoding and the millimetre-to-inch factor of
  statistics tables, and ``count_inches`` gives a count's depth in inches.
- ``StampFlag`` describes the flagged values of one hourly stamp read by a storm statistics
  run, and ``write_stats_flags`` writes a run's flags as ``<stem>.stats-flags.csv`` beside its
  statistics table, the name ``stats_flags_path`` gives.
- ``block_flags`` finds the flagged values of each step of a float32 storm block,
  ``storm_flags`` places them on a catalog grid as ``BlockFlag`` rows, and
  ``write_catalog_flags`` writes a blob's flags as ``<name>.catalog-flags.csv`` beside
  ``<name>.catalog``, the name ``catalog_flags_path`` gives.
- ``blob_hourly_flags`` reads an existing catalog blob one storm block at a time, flags its
  values, and checks its content fingerprint in the same pass, so memory holds one block
  rather than the catalog.

A value is flagged when it is at least the threshold; values are never removed or altered.
The module implements Section 7.4, "Implausible hourly values of a statistics run", and
Section 9.7, "Implausible hourly values of a catalog blob", of the forcing contracts.
"""

from __future__ import annotations

import math
import os
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np

from stochastics.gridded._files import is_sha256, write_atomically
from stochastics.catalog.blob import (
    BlobIntegrityError,
    BlobStorm,
    _byte_view,
    _read_block,
    _stream_grid_presence,
    _stream_prefix,
    _stream_region,
    _stream_storm_fields,
    read_blob_header,
)
from stochastics.gridded.conventions import MM_TO_INCH, SCALE_FACTOR
from stochastics.geometry.grid import Grid

__all__ = [
    "CATALOG_FLAGS_HEADER",
    "DEFAULT_THRESHOLD_IN",
    "HOURLY_FLAGS_CONTRACT",
    "HOURLY_FLAGS_VERSION",
    "STATS_FLAGS_HEADER",
    "BlobFlagsReport",
    "BlockFlag",
    "StampFlag",
    "blob_hourly_flags",
    "block_flags",
    "catalog_flags_path",
    "count_inches",
    "count_threshold",
    "stats_flags_path",
    "storm_flags",
    "write_catalog_flags",
    "write_stats_flags",
]

# Stable file-format identifier (contracts Section 0.1).
HOURLY_FLAGS_CONTRACT = "stochastics.forcing.hourly-flags"
"""Contract identifier written in the metadata lines of every hourly flag report."""

HOURLY_FLAGS_VERSION = "1.0"
"""Contract version of the hourly flag reports this module writes."""

DEFAULT_THRESHOLD_IN = 10.0
"""Default hourly threshold, in inches: a single-hour value of at least 10 in is flagged."""

STATS_FLAGS_HEADER = ("stamp", "first_window_start", "last_window_start", "flagged_cells", "max_in", "max_count",
                      "max_row", "max_col", "max_lon", "max_lat")
"""Columns of a statistics run's flag report, ``<stem>.stats-flags.csv``."""

CATALOG_FLAGS_HEADER = ("storm_index", "storm_date", "source_rank", "step", "stamp", "flagged_cells", "max_in",
                        "max_row", "max_col", "center_x", "center_y")
"""Columns of a catalog blob's flag report, ``<name>.catalog-flags.csv``."""

_LARGEST_COUNT = 32767
_STATS_SUFFIX = ".stats-flags.csv"
_CATALOG_SUFFIX = ".catalog-flags.csv"


def _threshold(value: object) -> float:
    """Return a finite positive threshold in inches as a float, or raise ValueError."""
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, float, np.integer, np.floating)):
        raise ValueError(f"The hourly threshold must be a finite positive number of inches; got {value!r}.")
    number = float(value)
    if not (math.isfinite(number) and number > 0.0):
        raise ValueError(f"The hourly threshold must be a finite positive number of inches; got {number!r}.")
    return number


def count_inches(count: int) -> float:
    """Return the depth in inches of a stored AORC count, as a statistics table converts it.

    The depth is ``(count * 0.10000000149011612) * 0.03937007874015748``, two binary64
    products taken in that order: the store-declared decoding of Section 2.1 of the forcing
    contracts followed by the millimetre-to-inch factor of Section 2.4.

    Parameters
    ----------
    count : int
        A stored count; not the fill value when it describes a depth.

    Returns
    -------
    float
        The depth in inches.
    """
    return float(count) * SCALE_FACTOR * MM_TO_INCH


def count_threshold(threshold_in: float) -> int:
    """Return the smallest stored AORC count whose depth reaches an hourly threshold in inches.

    A count ``k`` is flagged when ``count_inches(k)`` is at least ``threshold_in``. The depth
    grows with the count, so the flagged counts are exactly those at or above the returned
    count, which lets a statistics run flag values with one integer comparison. Missing values,
    stored as the negative fill count, are never flagged.

    Parameters
    ----------
    threshold_in : float
        Hourly threshold, in inches; finite and positive.

    Returns
    -------
    int
        The smallest positive count that is flagged, or 32768 when no 16-bit count reaches the
        threshold, that is, when ``threshold_in`` exceeds ``count_inches(32767)``.

    Raises
    ------
    ValueError
        If ``threshold_in`` is not a finite positive number.
    """
    threshold = _threshold(threshold_in)
    if threshold > count_inches(_LARGEST_COUNT):
        return _LARGEST_COUNT + 1
    count = min(max(1, math.floor(threshold / (SCALE_FACTOR * MM_TO_INCH)) - 2), _LARGEST_COUNT + 1)
    while count <= _LARGEST_COUNT and count_inches(count) < threshold:
        count += 1
    while count > 1 and count_inches(count - 1) >= threshold:
        count -= 1
    return min(count, _LARGEST_COUNT + 1)


def _float32_threshold(threshold: float) -> np.float32:
    """Return the smallest float32 value whose binary64 widening is at least ``threshold``."""
    if threshold > float(np.finfo(np.float32).max):
        return np.float32(np.inf)
    value = np.float32(threshold)
    if float(value) < threshold:
        value = np.nextafter(value, np.float32(np.inf), dtype=np.float32)
    return value


def stats_flags_path(statistics_path: str | os.PathLike[str]) -> Path:
    """Return the default path of a statistics run's flag report, beside its statistics table.

    Parameters
    ----------
    statistics_path : str or os.PathLike
        The statistics table, for example ``storm-stats.csv``.

    Returns
    -------
    pathlib.Path
        ``<stem>.stats-flags.csv`` in the table's directory, where ``<stem>`` is the table's
        file name without its last suffix: ``storm-stats.stats-flags.csv`` for
        ``storm-stats.csv``.
    """
    path = Path(statistics_path)
    return path.with_name(f"{path.stem}{_STATS_SUFFIX}")


def catalog_flags_path(blob_path: str | os.PathLike[str]) -> Path:
    """Return the default path of a catalog blob's flag report, beside the blob.

    Parameters
    ----------
    blob_path : str or os.PathLike
        The catalog blob, for example ``trinity.catalog``.

    Returns
    -------
    pathlib.Path
        ``<stem>.catalog-flags.csv`` in the blob's directory, where ``<stem>`` is the blob's
        file name without its last suffix: ``trinity.catalog-flags.csv`` for
        ``trinity.catalog``.
    """
    path = Path(blob_path)
    return path.with_name(f"{path.stem}{_CATALOG_SUFFIX}")


@dataclass(frozen=True)
class StampFlag:
    """The flagged values of one hourly stamp that a storm statistics run read.

    Parameters
    ----------
    stamp : str
        The stamp, written ``YYYY-MM-DDTHH``; its value is the precipitation of the hour that
        ends at the stamp.
    first_window_start : str
        Earliest window start of the run whose window reads the stamp, ``YYYY-MM-DDTHH``.
    last_window_start : str
        Latest window start of the run whose window reads the stamp, ``YYYY-MM-DDTHH``.
    flagged_cells : int
        Number of statistics-region cells whose count is at least the run's count threshold;
        positive.
    max_count : int
        Largest count among those cells.
    max_in : float
        Depth of ``max_count`` in inches, ``count_inches(max_count)``.
    max_row : int
        Domain-grid row of the first cell in row-major order, rows counted from the south,
        that holds ``max_count``.
    max_col : int
        Domain-grid column of that cell.
    max_lon : float
        Longitude of that cell in the archive store, in degrees.
    max_lat : float
        Latitude of that cell in the archive store, in degrees.
    """

    stamp: str
    first_window_start: str
    last_window_start: str
    flagged_cells: int
    max_count: int
    max_in: float
    max_row: int
    max_col: int
    max_lon: float
    max_lat: float


@dataclass(frozen=True)
class BlockFlag:
    """The flagged values of one step of one storm of a catalog blob.

    Parameters
    ----------
    storm_index : int
        Index of the storm in catalog order, from 0.
    storm_date : datetime.datetime
        The storm's date, the start of its first step.
    source_rank : int or None
        The storm's source rank, or None when the blob records none.
    step : int
        Index of the step in the storm's block, from 0.
    stamp : datetime.datetime
        End of the step, ``storm_date + (step + 1) * step_hours``; for hourly AORC storms, the
        stamp whose value the step holds.
    flagged_cells : int
        Number of block cells whose depth is at least the threshold; positive.
    max_in : float
        Largest depth among those cells, the float32 block value widened to binary64, in the
        blob's depth unit (inches for stormhub-compatible blobs).
    max_row : int
        Catalog grid row, row 0 at the bottom, of the first cell in row-major order that holds
        ``max_in``.
    max_col : int
        Catalog grid column of that cell.
    center_x : float
        X coordinate of that cell's centre, ``origin_x + (max_col + 0.5) * cell_width``, in the
        grid's coordinate reference system.
    center_y : float
        Y coordinate of that cell's centre, ``origin_y + (max_row + 0.5) * cell_height``.
    """

    storm_index: int
    storm_date: datetime
    source_rank: int | None
    step: int
    stamp: datetime
    flagged_cells: int
    max_in: float
    max_row: int
    max_col: int
    center_x: float
    center_y: float


def block_flags(block: np.ndarray, threshold_in: float) -> list[tuple[int, int, float, int, int]]:
    """Find the flagged values of each step of a storm block.

    A value is flagged when its binary64 widening is at least ``threshold_in``; NaN is never
    flagged. The comparison is made in float32 against the smallest float32 value whose
    widening reaches the threshold, which flags exactly the same values. The block is only
    read.

    Parameters
    ----------
    block : numpy.ndarray
        Float32 depths of shape ``(steps, rows, columns)``.
    threshold_in : float
        Threshold in the block's depth unit; finite and positive.

    Returns
    -------
    list of tuple of (int, int, float, int, int)
        One ``(step, flagged_cells, max_value, row, column)`` per step that holds a flagged
        value, in ascending step order: the number of flagged cells, the largest flagged value
        widened to binary64, and the block row and column of its first occurrence in row-major
        order.

    Raises
    ------
    ValueError
        If ``block`` is not a three-dimensional float32 array or ``threshold_in`` is not a finite
        positive number.
    """
    values = np.asarray(block)
    if values.dtype != np.float32 or values.ndim != 3:
        raise ValueError(f"block must be a three-dimensional float32 array; got {values.dtype} with shape "
                         f"{values.shape}.")
    limit = _float32_threshold(_threshold(threshold_in))
    steps, _, columns = values.shape
    if values.size == 0:
        return []
    flagged = values >= limit
    counts = np.count_nonzero(flagged.reshape(steps, -1), axis=1)
    groups: list[tuple[int, int, float, int, int]] = []
    for step in np.flatnonzero(counts).tolist():
        masked = np.where(flagged[step], values[step], np.float32(-np.inf))
        position = int(np.argmax(masked))
        row, column = divmod(position, columns)
        groups.append((int(step), int(counts[step]), float(masked.reshape(-1)[position]), row, column))
    return groups


def storm_flags(storm_index: int, storm: BlobStorm, grid: Grid, block: np.ndarray,
                threshold_in: float) -> list[BlockFlag]:
    """Flag the values of one storm's block and place them on the catalog grid.

    Parameters
    ----------
    storm_index : int
        Index of the storm in catalog order.
    storm : BlobStorm
        The storm's header entry, which gives its date, source rank, step length, and footprint.
    grid : stochastics.geometry.Grid
        The catalog grid.
    block : numpy.ndarray
        The storm's float32 block of shape ``storm.shape``.
    threshold_in : float
        Threshold in the blob's depth unit; finite and positive.

    Returns
    -------
    list of BlockFlag
        One row per step that holds a flagged value, in ascending step order.

    Raises
    ------
    ValueError
        If ``storm`` is not a ``BlobStorm``, ``grid`` is not a ``Grid``, the block is not
        a float32 array of the storm's shape, or ``threshold_in`` is not a finite positive number.
    """
    if not isinstance(storm, BlobStorm):
        raise ValueError(f"storm must be a BlobStorm; got {type(storm).__name__}.")
    if not isinstance(grid, Grid):
        raise ValueError(f"grid must be a stochastics.geometry.Grid; got {type(grid).__name__}.")
    values = np.asarray(block)
    if values.shape != storm.shape:
        raise ValueError(f"The block of storm {storm_index} has shape {values.shape}; its entry has shape "
                         f"{storm.shape}.")
    rows: list[BlockFlag] = []
    for step, cells, value, row, column in block_flags(values, threshold_in):
        grid_row, grid_column = storm.footprint_row + row, storm.footprint_column + column
        stamp = storm.storm_date + timedelta(hours=(step + 1) * storm.step_hours)
        rows.append(BlockFlag(storm_index=int(storm_index), storm_date=storm.storm_date, source_rank=storm.source_rank,
                              step=step, stamp=stamp, flagged_cells=cells, max_in=value, max_row=grid_row,
                              max_col=grid_column, center_x=grid.origin_x + (grid_column + 0.5) * grid.cell_width,
                              center_y=grid.origin_y + (grid_row + 0.5) * grid.cell_height))
    return rows


def _metadata_value(key: str, value: object) -> str:
    """Return a metadata value as report text: integers and strings as they are, floats as their shortest repr."""
    if isinstance(value, bool) or not isinstance(value, (int, float, str)):
        raise ValueError(f"Metadata {key} must be a string, an integer, or a float; got {value!r}.")
    text = repr(value) if isinstance(value, float) else str(value)
    if "\n" in text or "\r" in text:
        raise ValueError(f"Metadata {key} must be a single line; got {value!r}.")
    return text


def _write_report(path: Path, metadata: Mapping[str, object], header: Sequence[str], rows: list[list[str]]) -> Path:
    """Write a flag report atomically: sorted ``# key: value`` lines, the header, and the rows, with LF endings."""
    lines = [f"# {key}: {_metadata_value(key, value)}" for key, value in sorted(metadata.items())]
    lines.append(",".join(header))
    lines.extend(",".join(row) for row in rows)
    write_atomically(path, ("\n".join(lines) + "\n").encode("utf-8"))
    return path


def write_stats_flags(path: str | os.PathLike[str], flags: Sequence[StampFlag], *, threshold_in: float,
                      geometry_fingerprint: str, inputs_fingerprint: str, first_start: str, last_start: str,
                      duration_h: int, check_every_h: int) -> Path:
    """Write the flag report of a storm statistics run.

    The file starts with one ``# key: value`` line per metadata entry in sorted key order:
    ``check_every_h``, ``contract``, ``count_threshold``, ``duration_h``, ``first_start``,
    ``flagged_stamps``, ``flagged_values``, ``geometry_fingerprint``, ``inputs_fingerprint``,
    ``last_start``, ``table`` (``statistics``), ``threshold_in``, and ``version``. The header
    ``STATS_FLAGS_HEADER`` follows, then one row per flagged stamp in ascending stamp order, with
    integers in decimal, floats as their shortest repr, and hours written ``YYYY-MM-DDTHH``. The
    file is UTF-8 with LF line endings and is written atomically.

    Parameters
    ----------
    path : str or os.PathLike
        The report to write; its directory is created when needed.
    flags : sequence of StampFlag
        The flagged stamps, in strictly ascending stamp order.
    threshold_in : float
        The run's hourly threshold, in inches.
    geometry_fingerprint : str
        Fingerprint of the run's scan geometry.
    inputs_fingerprint : str
        Inputs fingerprint of the run's statistics table.
    first_start : str
        First window start of the run, ``YYYY-MM-DDTHH:MM:SS``.
    last_start : str
        Last window start of the run, ``YYYY-MM-DDTHH:MM:SS``.
    duration_h : int
        Window duration in hours.
    check_every_h : int
        Hours between window starts.

    Returns
    -------
    pathlib.Path
        The report written.

    Raises
    ------
    ValueError
        If a flag is not a ``StampFlag``, the stamps are not strictly ascending, the threshold is
        not a finite positive number, or a fingerprint is not 64 lower-case hexadecimal characters.
    OSError
        If the file cannot be written.
    """
    threshold = _threshold(threshold_in)
    for name, value in (("geometry_fingerprint", geometry_fingerprint), ("inputs_fingerprint", inputs_fingerprint)):
        if not is_sha256(value):
            raise ValueError(f"{name} must be 64 lower-case hexadecimal characters; got {value!r}.")
    items = list(flags)
    if not all(isinstance(flag, StampFlag) for flag in items):
        raise ValueError("flags must hold StampFlag rows.")
    if any(later.stamp <= earlier.stamp for earlier, later in zip(items, items[1:])):
        raise ValueError("flags must be in strictly ascending stamp order.")
    metadata: dict[str, object] = {
        "contract": HOURLY_FLAGS_CONTRACT, "version": HOURLY_FLAGS_VERSION, "table": "statistics",
        "threshold_in": threshold, "count_threshold": count_threshold(threshold),
        "geometry_fingerprint": geometry_fingerprint, "inputs_fingerprint": inputs_fingerprint,
        "first_start": first_start, "last_start": last_start, "duration_h": int(duration_h),
        "check_every_h": int(check_every_h), "flagged_stamps": len(items),
        "flagged_values": sum(flag.flagged_cells for flag in items),
    }
    rows = [[flag.stamp, flag.first_window_start, flag.last_window_start, str(flag.flagged_cells), repr(flag.max_in),
             str(flag.max_count), str(flag.max_row), str(flag.max_col), repr(flag.max_lon), repr(flag.max_lat)]
            for flag in items]
    return _write_report(Path(path), metadata, STATS_FLAGS_HEADER, rows)


def write_catalog_flags(path: str | os.PathLike[str], flags: Sequence[BlockFlag], *, threshold_in: float,
                        content_fingerprint: str, crs_token: str, storm_count: int) -> Path:
    """Write the flag report of a catalog blob.

    The file starts with one ``# key: value`` line per metadata entry in sorted key order:
    ``content_fingerprint``, ``contract``, ``crs_token``, ``flagged_steps``, ``flagged_storms``,
    ``flagged_values``, ``storms``, ``table`` (``catalog``), ``threshold_in``, and ``version``.
    The header ``CATALOG_FLAGS_HEADER`` follows, then one row per flagged step in catalog order
    and then step order, with integers in decimal, floats as their shortest repr, times written
    ``YYYY-MM-DDTHH:MM:SS``, and an empty ``source_rank`` when the blob records none. The file
    is UTF-8 with LF line endings and is written atomically.

    Parameters
    ----------
    path : str or os.PathLike
        The report to write; its directory is created when needed.
    flags : sequence of BlockFlag
        The flagged steps, ordered by storm index and then by step, each pair once.
    threshold_in : float
        The hourly threshold, in the blob's depth unit.
    content_fingerprint : str
        Content fingerprint of the blob.
    crs_token : str
        Coordinate reference system of the catalog grid, which ``center_x`` and ``center_y`` use.
    storm_count : int
        Number of storms in the blob.

    Returns
    -------
    pathlib.Path
        The report written.

    Raises
    ------
    ValueError
        If a flag is not a ``BlockFlag``, the rows are out of order or repeat a step, the threshold
        is not a finite positive number, or the fingerprint is not 64 lower-case hexadecimal
        characters.
    OSError
        If the file cannot be written.
    """
    threshold = _threshold(threshold_in)
    if not is_sha256(content_fingerprint):
        raise ValueError(f"content_fingerprint must be 64 lower-case hexadecimal characters; got {content_fingerprint!r}.")
    items = list(flags)
    if not all(isinstance(flag, BlockFlag) for flag in items):
        raise ValueError("flags must hold BlockFlag rows.")
    if any((later.storm_index, later.step) <= (earlier.storm_index, earlier.step)
           for earlier, later in zip(items, items[1:])):
        raise ValueError("flags must be ordered by storm index and then by step, each step once.")
    metadata: dict[str, object] = {
        "contract": HOURLY_FLAGS_CONTRACT, "version": HOURLY_FLAGS_VERSION, "table": "catalog",
        "threshold_in": threshold, "content_fingerprint": content_fingerprint, "crs_token": crs_token,
        "storms": int(storm_count), "flagged_steps": len(items),
        "flagged_storms": len({flag.storm_index for flag in items}),
        "flagged_values": sum(flag.flagged_cells for flag in items),
    }
    rows = [[str(flag.storm_index), flag.storm_date.isoformat(timespec="seconds"),
             "" if flag.source_rank is None else str(flag.source_rank), str(flag.step),
             flag.stamp.isoformat(timespec="seconds"), str(flag.flagged_cells), repr(flag.max_in), str(flag.max_row),
             str(flag.max_col), repr(flag.center_x), repr(flag.center_y)] for flag in items]
    return _write_report(Path(path), metadata, CATALOG_FLAGS_HEADER, rows)


@dataclass(frozen=True)
class BlobFlagsReport:
    """The flagged values of a catalog blob, read one storm block at a time.

    Parameters
    ----------
    path : pathlib.Path
        The blob read.
    content_fingerprint : str
        The content fingerprint that the blob's header records.
    verified : bool
        True when the content read reproduced ``content_fingerprint``; False when the check was
        skipped.
    storm_count : int
        Number of storms in the blob.
    crs_token : str
        Coordinate reference system of the catalog grid.
    threshold_in : float
        The threshold, in the blob's depth unit.
    flags : tuple of BlockFlag
        The flagged steps, in catalog order and then step order.
    """

    path: Path
    content_fingerprint: str
    verified: bool
    storm_count: int
    crs_token: str
    threshold_in: float
    flags: tuple[BlockFlag, ...]

    @property
    def flagged_values(self) -> int:
        """Number of flagged values over every storm and step."""
        return sum(flag.flagged_cells for flag in self.flags)

    @property
    def flagged_storms(self) -> int:
        """Number of storms with at least one flagged value."""
        return len({flag.storm_index for flag in self.flags})

    @property
    def largest(self) -> BlockFlag | None:
        """The flagged step with the largest value, the first in report order among equal values, or None."""
        return max(self.flags, key=lambda flag: flag.max_in, default=None)


def blob_hourly_flags(path: str | os.PathLike[str], threshold_in: float = DEFAULT_THRESHOLD_IN, *, verify: bool = True,
                      progress: Callable[[int, int], None] | None = None) -> BlobFlagsReport:
    """Flag the implausible hourly values of an existing catalog blob, reading one storm block at a time.

    The header is read and checked with ``stochastics.catalog.blob.read_blob_header``; then
    every storm's block is read into one reused buffer, in catalog order, and flagged with
    ``storm_flags``. With ``verify`` the same pass hashes the blob's content into the canonical
    stream of Section 9.3 of the forcing contracts, as ``stochastics.catalog.blob.verify_blob``
    does, so flags are reported only for a blob whose content reproduces its fingerprint. Memory
    holds the largest block and its flag mask, never the catalog, and the file is only read.

    Parameters
    ----------
    path : str or os.PathLike
        The catalog blob.
    threshold_in : float, default 10.0
        Threshold in the blob's depth unit; finite and positive.
    verify : bool, default True
        Whether to check the content fingerprint in the same pass.
    progress : callable, optional
        Called as ``progress(done, total)`` after each storm block.

    Returns
    -------
    BlobFlagsReport
        The blob's fingerprint, whether it was verified, its storm count and grid CRS, the
        threshold, and the flagged steps.

    Raises
    ------
    BlobIntegrityError
        If ``verify`` is True and the content read does not reproduce the header's fingerprint.
    OSError
        If the file cannot be read.
    ValueError
        If ``read_blob_header`` rejects the file, the file ends before a block or grid, or
        ``threshold_in`` is not a finite positive number.
    """
    threshold = _threshold(threshold_in)
    if progress is not None and not callable(progress):
        raise ValueError(f"progress must be callable or None; got {progress!r}.")
    source = Path(path)
    header = read_blob_header(source)
    total = len(header.storms)
    buffer = np.empty(max([storm.value_count for storm in header.storms] + [1]), dtype="<f4")
    stream = None
    if verify:
        stream = _stream_prefix(header.grid, header.record_years, header.arrival_rate, header.arrival_rate_source,
                                header.duration_hours, header.time_separation_hours)
    flags: list[BlockFlag] = []
    with open(source, "rb", buffering=0) as handle:
        if stream is not None:
            for span in (header.nominal_occurrence, header.climatology_adjustment):
                _stream_grid_presence(stream, None if span is None else span.count)
                if span is not None:
                    _stream_region(stream, handle, header.payload_offset + span.offset, span.nbytes,
                                   _byte_view(buffer), source)
            stream.int32(total)
        for index, storm in enumerate(header.storms):
            values = _read_block(handle, header, index, source, buffer)  # decoded into the buffer when compressed
            if stream is not None:
                _stream_storm_fields(stream, storm)
                stream.raw(_byte_view(values))
            flags.extend(storm_flags(index, storm, header.grid, values.reshape(storm.shape), threshold))
            if progress is not None:
                progress(index + 1, total)
    if stream is not None and stream.hexdigest() != header.content_fingerprint:
        raise BlobIntegrityError(f"The content of {source} has fingerprint {stream.hexdigest()}, but its header records "
                                 f"{header.content_fingerprint}.")
    return BlobFlagsReport(path=source, content_fingerprint=header.content_fingerprint, verified=bool(verify),
                           storm_count=total, crs_token=header.grid.crs, threshold_in=threshold,
                           flags=tuple(flags))
