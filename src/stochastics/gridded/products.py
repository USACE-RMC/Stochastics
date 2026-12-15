"""Emit published-record scan products: observed annual maxima, transposed maxima, and cross-checks.

A scan's candidate table holds, for every hourly window start, the ``stormhub-binary``
watershed mean at the home placement and the best means over the ``full`` and ``stride-4``
placement lattices. This module turns those columns, the scan geometry, the missing-data
counts of the scan's year checkpoints, and optionally the files of a stormhub build into three
text products for a watershed named by a slug:

- ``observed_ams_<slug>.csv``: the annual maximum of the home-placement mean for every
  complete calendar year, with the year's missing and partial stamp counts;
- ``transposed_max_<slug>.csv``: the declustered best-placement series, one row per peak with
  its placement, its offset from the home placement, and the watershed centroid moved by that
  offset;
- ``scan_crosscheck_<slug>.csv``: checks against a stormhub build's storm statistics and
  ranking and against a caller-supplied reference value.

Millimetre values become inches as the binary64 product ``mm * 0.03937007874015748`` and are
written, like centroid coordinates, in fixed six-decimal notation. This module formats every
line of every product itself with Python string formatting, so the products are byte-identical
across encoding-library versions: their bytes depend only on the input values. Stormhub files
are read with the standard library ``csv`` module. ``write_product`` never replaces a product
with different bytes, and ``compare_with_reference`` reports how a product differs from a
reference file.

The module implements Section 8, "Scan products for published records", of the forcing
contracts, reading stormhub files in the layouts of Sections 7.1 and 7.2.
"""

from __future__ import annotations

import csv
import io
import math
import operator
import os
import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pyarrow as pa

from stochastics.gridded._files import write_atomically
from stochastics.gridded.aorc import _year
from stochastics.gridded.candidates import CANDIDATE_SCHEMA, load_year_checkpoint, read_candidates
from stochastics.gridded.conventions import MM_TO_INCH
from stochastics.gridded.decluster import decluster_peaks, pool_indices
from stochastics.gridded.scan_geometry import GeometryGrid, ScanGeometry
from stochastics.gridded.stamps import StoreCoordinates

__all__ = [
    "POOL_THRESHOLD_IN",
    "ProductFile",
    "ProductIdentityError",
    "RankedStormsTable",
    "ReferenceComparison",
    "ScanSeries",
    "StormStatsTable",
    "compare_with_reference",
    "conventions_block",
    "crosscheck_text",
    "declustered_peaks",
    "emit_scan_products",
    "observed_ams_text",
    "read_ranked_storms",
    "read_storm_stats",
    "transposed_max_text",
    "write_product",
    "year_counts",
]

POOL_THRESHOLD_IN = 1.0
"""Pool threshold in inches: a window enters declustering when its best mean reaches it."""

_SLUG = re.compile(r"[A-Za-z0-9_-]+")
_SOURCE = "s3://noaa-nws-aorc-v1-1-1km"
_STORM_STATS_HEADER = ("storm_date", "min", "mean", "max", "x", "y")
_RANKED_STORMS_HEADER = ("storm_date", "mean", "min", "max", "por_rank", "annual_rank")
_STATUSES = ("written", "reproduced")
_MAX_DURATION_H = 32767


def _fixed(value: float) -> str:
    """Return a number in fixed six-decimal notation, as ``%.6f`` writes it."""
    return f"{value:.6f}"


def _inches(millimetres: float) -> float:
    """Return a millimetre value in inches, the binary64 product ``float(millimetres) * MM_TO_INCH``."""
    return float(millimetres) * MM_TO_INCH


def _hour_text(hours: int) -> str:
    """Return whole hours since 1970-01-01T00 as ``YYYY-MM-DDTHH``."""
    return str(np.datetime_as_string(np.datetime64(int(hours), "h"), unit="h"))


def _year_of(hours: int) -> int:
    """Return the calendar year of whole hours since 1970-01-01T00."""
    return int(np.datetime64(int(hours), "h").astype("datetime64[Y]").astype(np.int64)) + 1970


def _year_start(year: int) -> int:
    """Return ``<year>-01-01T00`` as whole hours since 1970-01-01T00."""
    return int(np.datetime64(year - 1970, "Y").astype("datetime64[h]").astype(np.int64))


def _integer(value: object, name: str, minimum: int, maximum: int | None = None) -> int:
    """Return an integer that is not a boolean and lies in range, or raise ValueError naming it."""
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(f"{name} must be an integer; got {value!r}.")
    try:
        number = operator.index(value)
    except TypeError:
        raise ValueError(f"{name} must be an integer; got {value!r}.") from None
    if number < minimum or (maximum is not None and number > maximum):
        bounds = f"at least {minimum}" if maximum is None else f"in {minimum}..{maximum}"
        raise ValueError(f"{name} must be {bounds}; got {number}.")
    return number


def _finite(value: object, name: str) -> float:
    """Return a finite real number as a Python float, or raise ValueError naming it."""
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, float, np.integer, np.floating)):
        raise ValueError(f"{name} must be a finite number; got {value!r}.")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"{name} must be a finite number; got {number!r}.")
    return number


def _read_only_vector(value: object, name: str, dtype: np.dtype) -> np.ndarray:
    """Return a read-only copy of a one-dimensional array of exactly ``dtype``, or raise ValueError naming it."""
    array = np.asarray(value)
    if array.ndim != 1 or array.dtype != dtype:
        raise ValueError(f"{name} must be a one-dimensional {dtype} array; got {array.dtype} with shape {array.shape}.")
    copy = array.copy()
    copy.flags.writeable = False
    return copy


def _checked_slug(slug: object) -> str:
    """Return a slug of letters, digits, underscores, and hyphens, or raise ValueError."""
    if not isinstance(slug, str) or not _SLUG.fullmatch(slug):
        raise ValueError(f"slug must match [A-Za-z0-9_-]+; got {slug!r}.")
    return slug


def _checked_line(text: object, name: str, allow_empty: bool) -> str:
    """Return single-line text without double quotes, or raise ValueError naming it."""
    if not isinstance(text, str) or (not text and not allow_empty) or any(character in text for character in '\r\n"'):
        kind = "single-line text" if allow_empty else "non-empty single-line text"
        raise ValueError(f"{name} must be {kind} without double quotes; got {text!r}.")
    return text


def _checked_conventions(conventions: object) -> str:
    """Return comment lines that each start with ``#`` and end with LF, or raise ValueError."""
    if (not isinstance(conventions, str) or not conventions.endswith("\n") or "\r" in conventions
            or not all(line.startswith("#") for line in conventions[:-1].split("\n"))):
        raise ValueError(f"conventions must be comment lines that start with '#' and end with LF, as conventions_block "
                         f"returns them; got {conventions!r}.")
    return conventions


def _checked_series(series: object) -> ScanSeries:
    """Return a ``ScanSeries``, or raise ValueError."""
    if not isinstance(series, ScanSeries):
        raise ValueError(f"series must be a ScanSeries; got {type(series).__name__}.")
    return series


@dataclass(frozen=True, eq=False)
class ScanSeries:
    """The ``stormhub-binary`` columns of a scan's candidate table, as the scan products read them.

    ``starts_h[i]`` is the start of window ``i`` in whole hours since 1970-01-01T00, and the
    other arrays hold that window's values. Construction checks the fields and stores read-only
    copies of the arrays; ``from_table`` builds a series from a candidate table.

    Parameters
    ----------
    starts_h : numpy.ndarray
        Int64 window starts increasing by exactly one hour, at least one, in the years 1000
        through 9999.
    duration_h : int
        Window duration ``D`` in hours, from 1 to 32767.
    home_mm : numpy.ndarray
        Float64 means at the home placement in millimetres; finite.
    best_mm : numpy.ndarray
        Float64 maxima over the ``full`` placement lattice in millimetres; finite.
    best_row : numpy.ndarray
        Int32 placement rows of the ``full``-lattice maxima.
    best_col : numpy.ndarray
        Int32 placement columns of the ``full``-lattice maxima.
    best_s4_mm : numpy.ndarray
        Float64 maxima over the ``stride-4`` placement lattice in millimetres; finite.
    first_start : numpy.datetime64
        The first window start, equal to ``starts_h[0]``; stored with unit ``h``.
    last_start : numpy.datetime64
        The last window start, equal to ``starts_h[-1]``; stored with unit ``h``.

    Raises
    ------
    ValueError
        If an array does not have the stated type, is not one-dimensional, differs in length
        from ``starts_h``, or holds a value that is not finite; if the starts are empty, not
        hourly, or outside the years 1000 through 9999; if ``duration_h`` is out of range; or if
        ``first_start`` or ``last_start`` is not the matching window start.
    """

    starts_h: np.ndarray
    duration_h: int
    home_mm: np.ndarray
    best_mm: np.ndarray
    best_row: np.ndarray
    best_col: np.ndarray
    best_s4_mm: np.ndarray
    first_start: np.datetime64
    last_start: np.datetime64

    def __post_init__(self) -> None:
        """Validate the fields and store read-only copies of the arrays."""
        starts = _read_only_vector(self.starts_h, "starts_h", np.dtype(np.int64))
        if starts.size == 0:
            raise ValueError("starts_h must hold at least one window start.")
        if np.any(np.diff(starts) != 1):
            raise ValueError("starts_h must increase by exactly one hour from each window to the next.")
        first_year, last_year = _year_of(starts[0]), _year_of(starts[-1])
        if first_year < 1000 or last_year > 9999:
            raise ValueError(f"The window starts must lie in the years 1000 through 9999; they span {first_year} "
                             f"to {last_year}.")
        object.__setattr__(self, "starts_h", starts)
        object.__setattr__(self, "duration_h", _integer(self.duration_h, "duration_h", 1, _MAX_DURATION_H))
        for name, dtype in (("home_mm", np.float64), ("best_mm", np.float64), ("best_row", np.int32),
                            ("best_col", np.int32), ("best_s4_mm", np.float64)):
            values = _read_only_vector(getattr(self, name), name, np.dtype(dtype))
            if values.size != starts.size:
                raise ValueError(f"{name} holds {values.size} values; starts_h holds {starts.size}.")
            if values.dtype.kind == "f" and not np.all(np.isfinite(values)):
                raise ValueError(f"{name} must hold finite values.")
            object.__setattr__(self, name, values)
        for name, hours in (("first_start", starts[0]), ("last_start", starts[-1])):
            value = getattr(self, name)
            expected = np.datetime64(int(hours), "h")
            if not isinstance(value, np.datetime64) or np.isnat(value) or value != expected:
                raise ValueError(f"{name} must be the window start {_hour_text(hours)}; got {value!r}.")
            object.__setattr__(self, name, expected)

    @classmethod
    def from_table(cls, table: pa.Table) -> ScanSeries:
        """Build a series from a candidate table.

        Parameters
        ----------
        table : pyarrow.Table
            A candidate table with the candidate schema and one duration, for example from
            ``candidates.candidate_table`` or ``candidates.read_candidates``.

        Returns
        -------
        ScanSeries
            The window starts, the duration, and the ``stormhub-binary`` home means, best
            means, best placements, and stride-4 best means.

        Raises
        ------
        ValueError
            If ``table`` is not a candidate table, has no rows, holds nulls, mixes durations, or
            fails the series checks.
        """
        if not isinstance(table, pa.Table) or not table.schema.equals(CANDIDATE_SCHEMA):
            raise ValueError("The table does not have the candidate schema; build it with candidate_table or read it "
                             "with read_candidates.")
        if table.num_rows == 0 or any(column.null_count for column in table.columns):
            raise ValueError("A candidate table for scan products needs at least one row and no nulls.")
        durations = table.column("duration_h").to_numpy()
        if np.any(durations != durations[0]):
            raise ValueError(f"The candidate table mixes durations {sorted(set(durations.tolist()))}.")
        seconds = table.column("window_start").to_numpy().astype("datetime64[s]").astype(np.int64)
        if np.any(seconds % 3600):
            raise ValueError("The candidate window starts must be whole hours.")
        starts = seconds // 3600
        return cls(starts_h=starts, duration_h=int(durations[0]),
                   home_mm=table.column("home_mean_binary_mm").to_numpy(),
                   best_mm=table.column("best_mean_binary_mm").to_numpy(),
                   best_row=table.column("best_row_binary").to_numpy(),
                   best_col=table.column("best_col_binary").to_numpy(),
                   best_s4_mm=table.column("best_mean_binary_s4_mm").to_numpy(),
                   first_start=np.datetime64(int(starts[0]), "h"), last_start=np.datetime64(int(starts[-1]), "h"))


def _parse_hour(text: str, where: str) -> int:
    """Return an hourly time text, read with ``numpy.datetime64(text, "h")``, as whole hours since 1970-01-01T00."""
    try:
        stamp = np.datetime64(text, "h")
    except ValueError:
        raise ValueError(f"{where}: storm_date {text!r} is not a time.") from None
    if np.isnat(stamp):
        raise ValueError(f"{where}: storm_date {text!r} is not a time.")
    return int(stamp.astype(np.int64))


def _parse_mean(text: str, where: str) -> float:
    """Return a mean text read with Python ``float``, which must be finite."""
    try:
        value = float(text)
    except ValueError:
        raise ValueError(f"{where}: mean {text!r} is not a number.") from None
    if not math.isfinite(value):
        raise ValueError(f"{where}: mean {text!r} is not a finite number.")
    return value


@dataclass(frozen=True, eq=False)
class StormStatsTable:
    """Window starts and means of a stormhub storm statistics table, in file order.

    Parameters
    ----------
    starts_h : numpy.ndarray
        Int64 window starts in whole hours since 1970-01-01T00, one per data row.
    means_in : numpy.ndarray
        Float64 means in inches aligned with ``starts_h``; finite.
    row_count : int
        Number of data rows, equal to the length of both arrays and at least 1.

    Raises
    ------
    ValueError
        If an array does not have the stated type or is not one-dimensional, a mean is not
        finite, or ``row_count`` differs from the array lengths.
    """

    starts_h: np.ndarray
    means_in: np.ndarray
    row_count: int

    def __post_init__(self) -> None:
        """Validate the fields and store read-only copies of the arrays."""
        starts = _read_only_vector(self.starts_h, "starts_h", np.dtype(np.int64))
        means = _read_only_vector(self.means_in, "means_in", np.dtype(np.float64))
        count = _integer(self.row_count, "row_count", 1)
        if starts.size != count or means.size != count:
            raise ValueError(f"row_count {count} must equal the lengths of starts_h ({starts.size}) and means_in "
                             f"({means.size}).")
        if not np.all(np.isfinite(means)):
            raise ValueError("means_in must hold finite values.")
        object.__setattr__(self, "starts_h", starts)
        object.__setattr__(self, "means_in", means)
        object.__setattr__(self, "row_count", count)


@dataclass(frozen=True, eq=False)
class RankedStormsTable:
    """Storm dates, window starts, and means of a stormhub storm ranking, in rank order.

    Parameters
    ----------
    dates : tuple of str
        The ``storm_date`` texts exactly as the ranking file writes them, at least one; a list
        is stored as a tuple.
    starts_h : numpy.ndarray
        Int64 window starts in whole hours since 1970-01-01T00: each date read with
        ``numpy.datetime64(date, "h")``.
    means_in : numpy.ndarray
        Float64 means in inches aligned with ``dates``; finite.

    Raises
    ------
    ValueError
        If ``dates`` is not a list or tuple of strings, a date does not read as its window
        start, the lengths differ or are zero, an array does not have the stated type, or a mean
        is not finite.
    """

    dates: tuple[str, ...]
    starts_h: np.ndarray
    means_in: np.ndarray

    def __post_init__(self) -> None:
        """Validate the fields and store a tuple of dates and read-only copies of the arrays."""
        if not isinstance(self.dates, (list, tuple)) or not all(isinstance(date, str) for date in self.dates):
            raise ValueError("dates must be a tuple of storm_date texts.")
        dates = tuple(self.dates)
        starts = _read_only_vector(self.starts_h, "starts_h", np.dtype(np.int64))
        means = _read_only_vector(self.means_in, "means_in", np.dtype(np.float64))
        if not dates or starts.size != len(dates) or means.size != len(dates):
            raise ValueError(f"dates, starts_h, and means_in must share one positive length; got {len(dates)}, "
                             f"{starts.size}, and {means.size}.")
        for date, start in zip(dates, starts.tolist()):
            if _parse_hour(date, "dates") != start:
                raise ValueError(f"The storm_date {date!r} does not read as the window start {_hour_text(start)}.")
        if not np.all(np.isfinite(means)):
            raise ValueError("means_in must hold finite values.")
        object.__setattr__(self, "dates", dates)
        object.__setattr__(self, "starts_h", starts)
        object.__setattr__(self, "means_in", means)


def _parse_rows(source: Path, data: bytes, header: tuple[str, ...]) -> list[tuple[int, list[str]]]:
    """Return the data rows of a stormhub CSV file's bytes with their line numbers after checking the header and fields.

    ``source`` names the file in error messages. The bytes are decoded as UTF-8 and read as the
    ``csv`` module reads a file opened with ``newline=""``.
    """
    rows: list[tuple[int, list[str]]] = []
    try:
        reader = csv.reader(io.StringIO(data.decode("utf-8"), newline=""))
        found = next(reader, None)
        if found is None or tuple(found) != header:
            shown = "no header" if found is None else repr(",".join(found))
            raise ValueError(f"{source} must start with the header {','.join(header)}; got {shown}.")
        for row in reader:
            if len(row) != len(header):
                raise ValueError(f"{source} line {reader.line_num} has {len(row)} fields; the header names "
                                 f"{len(header)}.")
            rows.append((reader.line_num, row))
    except (UnicodeDecodeError, csv.Error) as error:
        raise ValueError(f"{source} is not a UTF-8 CSV file: {error}") from error
    if not rows:
        raise ValueError(f"{source} holds no data rows.")
    return rows


def _read_rows(path: str | os.PathLike[str], header: tuple[str, ...]) -> tuple[Path, list[tuple[int, list[str]]]]:
    """Return a stormhub CSV file's data rows with their line numbers after checking the header and field counts."""
    source = Path(path)
    return source, _parse_rows(source, source.read_bytes(), header)


def read_storm_stats(path: str | os.PathLike[str]) -> StormStatsTable:
    """Read a stormhub storm statistics table, ``storm-stats.csv``.

    The file must be UTF-8 CSV whose header is exactly ``storm_date,min,mean,max,x,y``; LF and
    CRLF line endings are both read. Rows keep file order, which stormhub does not sort. Each
    ``storm_date`` is read with ``numpy.datetime64(text, "h")`` and each ``mean`` with Python
    ``float``; the other columns are not used.

    Parameters
    ----------
    path : str or os.PathLike
        The file.

    Returns
    -------
    StormStatsTable
        The window starts, the means in inches, and the number of data rows.

    Raises
    ------
    FileNotFoundError
        If the file does not exist.
    ValueError
        If the file is not UTF-8 CSV, its header differs, a row has another number of fields, a
        date is not a time, a mean is not a finite number, or there are no data rows; the
        message names the file and, for a row, its line.
    """
    source, rows = _read_rows(path, _STORM_STATS_HEADER)
    starts = np.array([_parse_hour(row[0], f"{source} line {number}") for number, row in rows], dtype=np.int64)
    means = np.array([_parse_mean(row[2], f"{source} line {number}") for number, row in rows], dtype=np.float64)
    return StormStatsTable(starts_h=starts, means_in=means, row_count=len(rows))


def read_ranked_storms(path: str | os.PathLike[str]) -> RankedStormsTable:
    """Read a stormhub storm ranking, ``ranked-storms.csv``.

    The file must be UTF-8 CSV whose header is exactly
    ``storm_date,mean,min,max,por_rank,annual_rank``; LF and CRLF line endings are both read.
    Rows keep file order, which is rank order. Each ``storm_date`` text is kept verbatim and
    read with ``numpy.datetime64(text, "h")``, and each ``mean`` is read with Python ``float``;
    the other columns are not used.

    Parameters
    ----------
    path : str or os.PathLike
        The file.

    Returns
    -------
    RankedStormsTable
        The date texts, their window starts, and the means in inches, in rank order.

    Raises
    ------
    FileNotFoundError
        If the file does not exist.
    ValueError
        If the file is not UTF-8 CSV, its header differs, a row has another number of fields, a
        date is not a time, a mean is not a finite number, or there are no data rows; the
        message names the file and, for a row, its line.
    """
    source, rows = _read_rows(path, _RANKED_STORMS_HEADER)
    starts = np.array([_parse_hour(row[0], f"{source} line {number}") for number, row in rows], dtype=np.int64)
    means = np.array([_parse_mean(row[1], f"{source} line {number}") for number, row in rows], dtype=np.float64)
    return RankedStormsTable(dates=tuple(row[0] for _, row in rows), starts_h=starts, means_in=means)


def conventions_block(geometry: ScanGeometry, series: ScanSeries) -> str:
    """Return the conventions lines that every scan product carries.

    The three comment lines name the stormhub conventions the products mirror, with the window
    duration ``D``; the grid shape, the ``stormhub-binary`` kernel shape and cell count
    ``|J|``, and the kernel's valid placements on the ``full`` and ``stride-4`` lattices, from
    the geometry; and the archive and the first and last window starts, from the series.

    Parameters
    ----------
    geometry : ScanGeometry
        The scan geometry.
    series : ScanSeries
        The scan's series.

    Returns
    -------
    str
        Three lines, each ending with LF.

    Raises
    ------
    ValueError
        If ``geometry`` is not a ``ScanGeometry`` or ``series`` is not a ``ScanSeries``.
    """
    if not isinstance(geometry, ScanGeometry):
        raise ValueError(f"geometry must be a ScanGeometry; got {type(geometry).__name__}.")
    series = _checked_series(series)
    rows, columns = geometry.grid.shape
    height, width = geometry.binary.shape
    return (f"# conventions: stormhub 0.5.0 mirror; all-touched binary masks; window (S, S+{series.duration_h}h]; "
            "missing stamps zero-filled and counted; binary watershed mean; mm->in x 0.03937007874015748\n"
            f"# grid: {rows}x{columns} cells clipped to the transposition domain; watershed kernel {height}x{width}, "
            f"|J|={geometry.binary.cell_count} cells; valid placements: {geometry.binary.n_valid_full} (every shift), "
            f"{geometry.binary.n_valid_stride4} (stormhub stride-4 lattice)\n"
            f"# source: {_SOURCE} (anonymous); window starts {_hour_text(series.starts_h[0])}.."
            f"{_hour_text(series.starts_h[-1])} hourly\n")


def year_counts(work_dir: str | os.PathLike[str], years: Iterable[int]) -> dict[int, tuple[int, int]]:
    """Read the calendar-year missing and partial stamp counts from a scan's year checkpoints.

    Parameters
    ----------
    work_dir : str or os.PathLike
        The scan's work directory.
    years : iterable of int
        The years to read; repeated years are read once.

    Returns
    -------
    dict
        Year to ``(n_missing_stamps, n_partial_stamps)``, in ascending year order.

    Raises
    ------
    FileNotFoundError
        If a year's checkpoint is incomplete or missing.
    ValueError
        If a year does not have four digits, a checkpoint is malformed, or a summary's count is
        not a non-negative integer.
    """
    counts: dict[int, tuple[int, int]] = {}
    for year in sorted({_year(year) for year in years}):
        _, summary = load_year_checkpoint(work_dir, year)
        pair = []
        for name in ("n_missing_stamps", "n_partial_stamps"):
            value = summary.get(name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"The {year} checkpoint in {Path(work_dir)} records {name} {value!r}; expected a "
                                 "non-negative integer.")
            pair.append(value)
        counts[year] = (pair[0], pair[1])
    return counts


def _full_years(series: ScanSeries) -> list[tuple[int, int, int]]:
    """Return ``(year, first index, stop index)`` for every calendar year whose every window start lies in the series."""
    first, last = int(series.starts_h[0]), int(series.starts_h[-1])
    years = []
    for year in range(_year_of(first), _year_of(last) + 1):
        begin, stop = _year_start(year), _year_start(year + 1)
        if begin >= first and stop - 1 <= last:
            years.append((year, begin - first, stop - first))
    return years


def _checked_counts(counts: Mapping[int, tuple[int, int]], year: int) -> tuple[int, int]:
    """Return a year's missing and partial stamp counts, or raise ValueError naming the year."""
    if year not in counts:
        raise ValueError(f"counts has no entry for {year}; year_counts reads it from the scan's year checkpoints.")
    try:
        missing, partial = counts[year]
    except (TypeError, ValueError):
        raise ValueError(f"counts for {year} must be a pair of non-negative integers; got {counts[year]!r}.") from None
    for value in (missing, partial):
        if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)) or value < 0:
            raise ValueError(f"counts for {year} must be a pair of non-negative integers; got {counts[year]!r}.")
    return int(missing), int(partial)


def observed_ams_text(series: ScanSeries, counts: Mapping[int, tuple[int, int]], *, slug: str, generator: str,
                      conventions: str) -> str:
    """Return the text of ``observed_ams_<slug>.csv``, the annual maxima at the home placement.

    The text holds the title and generator lines, the conventions lines, a partial-year line
    when the first window start is after 1 January 00:00 of its year (the maximum home mean
    over that year's windows, in inches), and the column header. One row follows for each
    calendar year whose window starts from 1 January 00:00 through 31 December 23:00 all lie in
    the series, in ascending order: the maximum home mean over the year's windows in inches, the
    start of the first window reaching it, and the year's missing and partial stamp counts.
    Years the series covers only in part get no row.

    Parameters
    ----------
    series : ScanSeries
        The scan's series.
    counts : collections.abc.Mapping
        Year to ``(n_missing_stamps, n_partial_stamps)`` for at least every year with a row,
        for example from ``year_counts``.
    slug : str
        Watershed name in the file name and title; letters, digits, underscores, and hyphens.
    generator : str
        Name of the producing program for the generator line; single-line text without double
        quotes.
    conventions : str
        The conventions lines, from ``conventions_block``.

    Returns
    -------
    str
        The product text, with LF line endings.

    Raises
    ------
    ValueError
        If an argument is malformed, or ``counts`` lacks a year that has a row or holds a count
        that is not a non-negative integer.
    """
    series = _checked_series(series)
    if not isinstance(counts, Mapping):
        raise ValueError(f"counts must be a mapping of year to count pairs; got {type(counts).__name__}.")
    slug = _checked_slug(slug)
    generator = _checked_line(generator, "generator", allow_empty=False)
    conventions = _checked_conventions(conventions)
    duration = series.duration_h
    first = int(series.starts_h[0])
    lines = [f"# observed_ams_{slug}: watershed-average {duration}-h AMS at the HOME position "
             "(the lambda-calibration anchors)\n",
             f"# generated by {generator} (deterministic; reruns must be byte-identical)\n",
             conventions]
    first_year = _year_of(first)
    if first > _year_start(first_year):
        stop = min(series.starts_h.size, _year_start(first_year + 1) - first)
        depth = float(np.max(series.home_mm[:stop])) * MM_TO_INCH
        por_start = np.datetime_as_string(np.datetime64(first, "h"), unit="D")
        lines.append(f"# {first_year} partial year (POR starts {por_start}): scanned, excluded; "
                     f"max home {duration}-h depth {_fixed(depth)} in\n")
    lines.append("year,ams_in,peak_window_start,n_missing_stamps,n_partial_stamps\n")
    for year, begin, stop in _full_years(series):
        peak = begin + int(np.argmax(series.home_mm[begin:stop]))
        missing, partial = _checked_counts(counts, year)
        lines.append(f"{year},{_fixed(_inches(series.home_mm[peak]))},{_hour_text(series.starts_h[peak])},"
                     f"{missing},{partial}\n")
    return "".join(lines)


def declustered_peaks(series: ScanSeries, threshold_in: float = POOL_THRESHOLD_IN) -> np.ndarray:
    """Return the windows of the declustered best-placement peaks, strongest first.

    The pool holds the windows whose ``full``-lattice maximum in inches,
    ``best_mm * 0.03937007874015748``, is at least ``threshold_in``; values are compared before
    any rounding. ``decluster.decluster_peaks`` then visits the pool by value descending and
    start ascending and keeps a window unless a kept window starts within ``D - 1`` hours of
    it, with ``D`` the series duration.

    Parameters
    ----------
    series : ScanSeries
        The scan's series.
    threshold_in : float, default 1.0
        Pool threshold in inches; finite.

    Returns
    -------
    numpy.ndarray
        Integer window indices of the kept peaks in visiting order; empty when the pool is.

    Raises
    ------
    ValueError
        If ``series`` is not a ``ScanSeries`` or ``threshold_in`` is not a finite number.
    """
    series = _checked_series(series)
    threshold = _finite(threshold_in, "threshold_in")
    pool = pool_indices(series.best_mm * MM_TO_INCH, threshold)
    return pool[decluster_peaks(series.starts_h[pool], series.best_mm[pool], min_separation_h=series.duration_h)]


def _checked_peaks(series: ScanSeries, peaks: object) -> np.ndarray:
    """Return peak window indices as int64 after checking them against the series, or raise ValueError."""
    indices = np.asarray(peaks)
    if indices.ndim != 1 or indices.dtype.kind not in "iu":
        raise ValueError(f"peaks must be a one-dimensional integer array of window indices; got {indices.dtype} "
                         f"with shape {indices.shape}.")
    size = series.starts_h.size
    if indices.size:
        if int(indices.min()) < 0 or int(indices.max()) >= size:
            raise ValueError(f"peaks must index the {size} windows of the series.")
        if np.unique(indices).size != indices.size:
            raise ValueError("peaks must not repeat a window.")
        top = int(np.argmax(series.best_mm))
        if int(indices[0]) != top:
            raise ValueError(f"The rank-1 peak at {_hour_text(series.starts_h[int(indices[0])])} must be the global "
                             f"maximum of best_mm, first reached at {_hour_text(series.starts_h[top])}.")
    return indices.astype(np.int64)


def _home_pair(home: object) -> tuple[int, int]:
    """Return a home placement as a pair of non-negative integers, or raise ValueError."""
    try:
        row, column = home  # type: ignore[misc]
    except (TypeError, ValueError):
        raise ValueError(f"home must be a (row, column) pair; got {home!r}.") from None
    return _integer(row, "The home row", 0), _integer(column, "The home column", 0)


def _centroid_pair(centroid: object) -> tuple[float, float]:
    """Return a centroid as a pair of finite floats, or raise ValueError."""
    try:
        longitude, latitude = centroid  # type: ignore[misc]
    except (TypeError, ValueError):
        raise ValueError(f"centroid must be a (longitude, latitude) pair; got {centroid!r}.") from None
    return _finite(longitude, "The centroid longitude"), _finite(latitude, "The centroid latitude")


def _positive(value: object, name: str) -> float:
    """Return a finite positive number as a Python float, or raise ValueError naming it."""
    number = _finite(value, name)
    if number <= 0.0:
        raise ValueError(f"{name} must be positive; got {number!r}.")
    return number


def _transposed_row(rank: int, start_h: int, p_star_in: float, p_star_strided_in: float, place_row: int, place_col: int,
                    home: tuple[int, int], centroid: tuple[float, float], lon_step: float, lat_step: float) -> str:
    """Return one ``transposed_max`` row: rank, start, both maxima in inches, placement, offset, and moved centroid."""
    d_row, d_col = place_row - home[0], place_col - home[1]
    return (f"{rank},{_hour_text(start_h)},{_fixed(p_star_in)},{_fixed(p_star_strided_in)},{place_row},{place_col},"
            f"{d_row},{d_col},{_fixed(centroid[0] + d_col * lon_step)},{_fixed(centroid[1] + d_row * lat_step)}\n")


def transposed_max_text(series: ScanSeries, peaks: np.ndarray, *, slug: str, generator: str, conventions: str,
                        home: tuple[int, int], centroid: tuple[float, float], lon_step: float, lat_step: float) -> str:
    """Return the text of ``transposed_max_<slug>.csv``, the declustered best-placement series.

    The text holds the title and generator lines, the conventions lines, the
    ``BA_D_MAX_STAR_IN`` line (the largest ``full``-lattice maximum in inches and the start of
    the first window reaching it), the column header, and one row per peak in the given order:
    rank, window start, the ``full`` and ``stride-4`` maxima in inches, the placement row and
    column, the offsets ``d_row`` and ``d_col`` of the placement from the home placement, and
    the centroid moved by those offsets, ``centroid[0] + d_col * lon_step`` and
    ``centroid[1] + d_row * lat_step``.

    Parameters
    ----------
    series : ScanSeries
        The scan's series.
    peaks : numpy.ndarray
        Integer window indices of the declustered peaks in rank order, from
        ``declustered_peaks``; the first must be the first window holding the largest
        ``full``-lattice maximum.
    slug : str
        Watershed name in the title; letters, digits, underscores, and hyphens.
    generator : str
        Name of the producing program for the generator line; single-line text without double
        quotes.
    conventions : str
        The conventions lines, from ``conventions_block``.
    home : tuple of int
        The ``stormhub-binary`` home placement ``(row, column)``.
    centroid : tuple of float
        The watershed centroid ``(longitude, latitude)`` in degrees.
    lon_step : float
        The longitude step ``lon[1] - lon[0]`` of the grid's coordinates in degrees; finite and
        positive.
    lat_step : float
        The latitude step ``lat[1] - lat[0]`` of the grid's coordinates in degrees; finite and
        positive.

    Returns
    -------
    str
        The product text, with LF line endings; without peaks, the header lines only.

    Raises
    ------
    ValueError
        If an argument is malformed, a peak index is out of range or repeated, or the rank-1
        peak is not the first window holding the largest maximum.
    """
    series = _checked_series(series)
    order = _checked_peaks(series, peaks)
    slug = _checked_slug(slug)
    generator = _checked_line(generator, "generator", allow_empty=False)
    conventions = _checked_conventions(conventions)
    home_pair, centroid_pair = _home_pair(home), _centroid_pair(centroid)
    lon_step, lat_step = _positive(lon_step, "lon_step"), _positive(lat_step, "lat_step")
    top = int(np.argmax(series.best_mm))
    lines = [f"# transposed_max_{slug}: declustered best-placement {series.duration_h}-h series P*(t) by FFT "
             "cross-correlation over every valid placement\n",
             f"# generated by {generator} (deterministic; reruns must be byte-identical)\n",
             conventions,
             f"# BA_D_MAX_STAR_IN = {_fixed(float(series.best_mm.max()) * MM_TO_INCH)} "
             f"(window {_hour_text(series.starts_h[top])})\n",
             "rank,window_start,p_star_in,p_star_strided_in,place_row,place_col,d_row,d_col,centroid_lon,centroid_lat\n"]
    for rank, index in enumerate(order.tolist(), start=1):
        lines.append(_transposed_row(rank, int(series.starts_h[index]), _inches(series.best_mm[index]),
                                     _inches(series.best_s4_mm[index]), int(series.best_row[index]),
                                     int(series.best_col[index]), home_pair, centroid_pair, lon_step, lat_step))
    return "".join(lines)


def _checked_ranking(ranked: object, ranked_top: object) -> int | None:
    """Return the checked number of top-ranked storms, or None without a ranking; raise ValueError otherwise."""
    if ranked is None:
        if ranked_top is not None:
            raise ValueError("ranked_top needs ranked, the stormhub ranking whose top storms it counts.")
        return None
    if not isinstance(ranked, RankedStormsTable):
        raise ValueError(f"ranked must be a RankedStormsTable; got {type(ranked).__name__}.")
    if ranked_top is None:
        raise ValueError("ranked_top is required with ranked: the ranking checks match the top ranked_top storms.")
    top = _integer(ranked_top, "ranked_top", 1)
    if top > len(ranked.dates):
        raise ValueError(f"ranked_top {top} exceeds the {len(ranked.dates)} storms of the ranking.")
    return top


def _checked_reference(reference_c_geom: object) -> tuple[float, str] | None:
    """Return a checked reference value and detail, or None."""
    if reference_c_geom is None:
        return None
    try:
        value, detail = reference_c_geom  # type: ignore[misc]
    except (TypeError, ValueError):
        raise ValueError(f"reference_c_geom must be a (value, detail) pair; got {reference_c_geom!r}.") from None
    return _finite(value, "The reference_c_geom value"), _checked_line(detail, "The reference_c_geom detail", allow_empty=True)


def _storm_stats_checks(series: ScanSeries, stats: StormStatsTable) -> list[tuple[str, str, str]]:
    """Return the storm statistics rows: matched starts and differences of stride-4 maxima from stormhub means."""
    starts = series.starts_h
    positions = np.searchsorted(starts, stats.starts_h)
    matched = (positions < len(starts)) & (starts[np.clip(positions, 0, len(starts) - 1)] == stats.starts_h)
    if not matched.any():
        raise ValueError("No window start of the storm statistics lies in the series.")
    mine = series.best_s4_mm[positions[matched]] * MM_TO_INCH
    theirs = stats.means_in[matched]
    difference = mine - theirs
    wet = theirs >= POOL_THRESHOLD_IN
    relative = np.abs(difference[wet]) / theirs[wet] if wet.any() else np.array([0.0])
    return [
        ("stormstats_windows_matched", str(int(matched.sum())), f"of {stats.row_count} candidate windows (24 h stride)"),
        ("stormstats_median_absdiff_in", _fixed(float(np.median(np.abs(difference)))),
         "strided-lattice P* vs storm-stats mean (theirs rounded to 0.01)"),
        ("stormstats_p95_absdiff_in", _fixed(float(np.quantile(np.abs(difference), 0.95))), ""),
        ("stormstats_max_absdiff_in", _fixed(float(np.max(np.abs(difference)))),
         f"max relative {_fixed(float(relative.max()))} over windows >= {POOL_THRESHOLD_IN} in"),
    ]


def _ranking_checks(series: ScanSeries, order: np.ndarray, ranked: RankedStormsTable,
                    top: int) -> list[tuple[str, str, str]]:
    """Return the rank-1 rows and the rows matching the top-ranked stormhub storms with declustered peaks."""
    starts = series.starts_h
    rank1 = np.int64(ranked.starts_h[0])
    position = int(np.searchsorted(starts, rank1))
    if position >= len(starts) or starts[position] != rank1:
        raise ValueError(f"The stormhub rank-1 window start {ranked.dates[0]} is not a window start of the series.")
    if order.size == 0:
        raise ValueError("The ranking checks need at least one declustered peak.")
    top_starts = ranked.starts_h[:top]
    kept = np.sort(starts[order])
    after = np.searchsorted(kept, top_starts)
    nearest = np.full(len(top_starts), np.iinfo(np.int64).max)
    for offset in (-1, 0):
        neighbour = np.clip(after + offset, 0, len(kept) - 1)
        nearest = np.minimum(nearest, np.abs(kept[neighbour] - top_starts))
    return [
        ("rank1_stormhub_mean_in", _fixed(float(ranked.means_in[0])), ranked.dates[0]),
        ("rank1_p_star_strided_in", _fixed(float(series.best_s4_mm[position]) * MM_TO_INCH),
         "same window, same lattice (expect ~equal)"),
        ("rank1_p_star_full_in", _fixed(float(series.best_mm[position]) * MM_TO_INCH),
         "every-shift lattice at the same window"),
        (f"ranked{top}_match_24h", _fixed(float(np.mean(nearest <= 24))),
         f"fraction of stormhub top-{top} with a declustered peak within 24 h"),
        (f"ranked{top}_match_48h", _fixed(float(np.mean(nearest <= 48))), ""),
        (f"ranked{top}_median_offset_h", _fixed(float(np.median(nearest))), ""),
    ]


def crosscheck_text(series: ScanSeries, peaks: np.ndarray, *, slug: str, conventions: str,
                    storm_stats: StormStatsTable | None = None, ranked: RankedStormsTable | None = None,
                    ranked_top: int | None = None, reference_c_geom: tuple[float, str] | None = None) -> str:
    """Return the text of ``scan_crosscheck_<slug>.csv``, the stormhub identification cross-checks.

    The text holds the title line, whose parenthetical note is copied verbatim from the
    published record, the conventions lines, the column header ``check,value,detail``, and rows
    ``check,value,"detail"`` in this order, each group only when its inputs are given:

    - always: ``dmax_star_in``, the largest ``full``-lattice maximum in inches with its first
      window, and ``n_declustered_peaks``, the number of peaks;
    - with ``storm_stats``: the number of storm statistics rows whose start is a window start of
      the series, and the median, 95th percentile (linear interpolation), and maximum of the
      absolute differences between the ``stride-4`` maxima in inches and the stormhub means at
      those starts, with the largest relative difference over stormhub means of at least 1.0 in;
    - with ``ranked``: the rank-1 storm's stormhub mean with its date text, and the ``stride-4``
      and ``full`` maxima at its window start; then, over the first ``ranked_top`` storms, the
      fractions whose start lies within 24 and within 48 hours of a declustered peak start and
      the median distance in hours to the nearest peak start;
    - with ``reference_c_geom``: ``reference_c_geom_in``, the value with its detail.

    Parameters
    ----------
    series : ScanSeries
        The scan's series.
    peaks : numpy.ndarray
        Integer window indices of the declustered peaks in rank order, from
        ``declustered_peaks``.
    slug : str
        Watershed name in the title; letters, digits, underscores, and hyphens.
    conventions : str
        The conventions lines, from ``conventions_block``.
    storm_stats : StormStatsTable, optional
        A stormhub storm statistics table, from ``read_storm_stats``.
    ranked : RankedStormsTable, optional
        A stormhub storm ranking, from ``read_ranked_storms``.
    ranked_top : int, optional
        The number of top-ranked storms to match; required with ``ranked``, from 1 to the
        ranking's length.
    reference_c_geom : tuple of (float, str), optional
        A reference value in inches and its detail, single-line text without double quotes.

    Returns
    -------
    str
        The product text, with LF line endings.

    Raises
    ------
    ValueError
        If an argument is malformed, ``ranked`` and ``ranked_top`` are not given together,
        ``peaks`` fails the checks of ``transposed_max_text``, no storm statistics start lies in
        the series, the rank-1 storm's start is not a window start of the series, or a ranking
        is given without any peak.
    """
    series = _checked_series(series)
    order = _checked_peaks(series, peaks)
    slug = _checked_slug(slug)
    conventions = _checked_conventions(conventions)
    if storm_stats is not None and not isinstance(storm_stats, StormStatsTable):
        raise ValueError(f"storm_stats must be a StormStatsTable; got {type(storm_stats).__name__}.")
    top = _checked_ranking(ranked, ranked_top)
    reference = _checked_reference(reference_c_geom)
    first_maximum = int(np.argmax(series.best_mm))
    checks = [("dmax_star_in", _fixed(float(series.best_mm.max()) * MM_TO_INCH),
               f"global hourly best-placement max, window {_hour_text(series.starts_h[first_maximum])}"),
              ("n_declustered_peaks", str(order.size), f"pool >= {POOL_THRESHOLD_IN} in, declustered {series.duration_h} h")]
    if storm_stats is not None:
        checks.extend(_storm_stats_checks(series, storm_stats))
    if ranked is not None and top is not None:
        checks.extend(_ranking_checks(series, order, ranked, top))
    if reference is not None:
        checks.append(("reference_c_geom_in", _fixed(reference[0]), reference[1]))
    lines = [f"# scan_crosscheck_{slug}: stormhub identification cross-checks (see FINDINGS for interpretation)\n",
             conventions, "check,value,detail\n"]
    lines.extend(f'{name},{value},"{detail}"\n' for name, value, detail in checks)
    return "".join(lines)


class ProductIdentityError(RuntimeError):
    """Raised when a scan product already exists with different bytes.

    The existing file is left untouched. Remove it first when the product's inputs changed on
    purpose; otherwise the difference shows that a rerun did not reproduce the product.
    """


@dataclass(frozen=True)
class ProductFile:
    """A scan product file and what writing it did.

    Parameters
    ----------
    path : pathlib.Path
        The product file; a string is stored as a ``pathlib.Path``.
    status : str
        ``"written"`` when the file was written, or ``"reproduced"`` when a file with identical
        bytes already existed and nothing was written.

    Raises
    ------
    ValueError
        If ``path`` is not a path or ``status`` is neither ``"written"`` nor ``"reproduced"``.
    """

    path: Path
    status: str

    def __post_init__(self) -> None:
        """Validate the fields and store the path as a ``pathlib.Path``."""
        if not isinstance(self.path, (str, os.PathLike)):
            raise ValueError(f"path must be a path; got {self.path!r}.")
        if self.status not in _STATUSES:
            raise ValueError(f"status must be 'written' or 'reproduced'; got {self.status!r}.")
        object.__setattr__(self, "path", Path(self.path))


@dataclass(frozen=True)
class ReferenceComparison:
    """How a scan product compares with the reference file of the same name.

    Both files are split into lines that end with LF, keeping the LF, and lines are compared at
    equal positions.

    Parameters
    ----------
    name : str
        The file name shared by the product and its reference; not empty.
    reference_exists : bool
        True when the reference directory holds a file of that name.
    identical : bool
        True when the reference exists and its bytes equal the product's.
    differing_lines : int
        The number of line positions holding different lines, plus the difference in line
        counts; a missing reference compares as an empty file.
    first_difference : int or None
        The 1-based number of the first differing line, or None when no line differs.

    Raises
    ------
    ValueError
        If a field has the wrong type or range, ``identical`` is True without an existing
        reference or with differing lines, or ``first_difference`` is None while lines differ or
        set while none does.
    """

    name: str
    reference_exists: bool
    identical: bool
    differing_lines: int
    first_difference: int | None

    def __post_init__(self) -> None:
        """Validate the fields and their agreement."""
        if not isinstance(self.name, str) or not self.name:
            raise ValueError(f"name must be a non-empty file name; got {self.name!r}.")
        if not isinstance(self.reference_exists, bool) or not isinstance(self.identical, bool):
            raise ValueError("reference_exists and identical must be booleans.")
        differing = _integer(self.differing_lines, "differing_lines", 0)
        first = None if self.first_difference is None else _integer(self.first_difference, "first_difference", 1)
        if self.identical and (not self.reference_exists or differing):
            raise ValueError("identical requires an existing reference without differing lines.")
        if (first is None) != (differing == 0):
            raise ValueError("first_difference must be None exactly when no line differs.")
        object.__setattr__(self, "differing_lines", differing)
        object.__setattr__(self, "first_difference", first)


def _product_bytes(text: object) -> bytes:
    """Return a product's UTF-8 bytes after checking that it is non-empty text with LF line endings and a final LF."""
    if not isinstance(text, str) or not text.endswith("\n") or "\r" in text:
        raise ValueError("A scan product must be non-empty text with LF line endings and a final LF.")
    return text.encode("utf-8")


def _existing_status(path: Path, data: bytes) -> str | None:
    """Return "reproduced" when a file holds exactly these bytes, None when it does not exist, and raise otherwise."""
    if not path.exists():
        return None
    if path.read_bytes() != data:
        raise ProductIdentityError(f"{path} already exists with different bytes, so the product was not written; "
                                   "remove the file first if the product's inputs changed on purpose.")
    return "reproduced"


def write_product(path: str | os.PathLike[str], text: str) -> ProductFile:
    """Write a scan product unless a file with identical bytes already exists.

    An existing file with identical bytes is left alone and reported as reproduced. An existing
    file with other bytes is never replaced: ``ProductIdentityError`` is raised and the file is
    untouched. Otherwise the UTF-8 bytes of ``text`` are written atomically through a
    ``.partial`` file, creating the directory as needed.

    Parameters
    ----------
    path : str or os.PathLike
        The product file.
    text : str
        The product text with LF line endings and a final LF, for example from
        ``observed_ams_text``.

    Returns
    -------
    ProductFile
        The path with status ``"written"`` or ``"reproduced"``.

    Raises
    ------
    ValueError
        If ``text`` is not non-empty text with LF line endings and a final LF, or cannot be
        encoded as UTF-8.
    ProductIdentityError
        If the file exists with different bytes.
    OSError
        If the file cannot be read or written.
    """
    target = Path(path)
    data = _product_bytes(text)
    if _existing_status(target, data) is not None:
        return ProductFile(target, "reproduced")
    write_atomically(target, data)
    return ProductFile(target, "written")


def compare_with_reference(path: str | os.PathLike[str], reference_dir: str | os.PathLike[str]) -> ReferenceComparison:
    """Compare a scan product's bytes with the file of the same name in a reference directory.

    Both files are only read. Each is split into lines that end with LF, keeping the LF, so a
    change of line endings or of the final line feed counts as a difference, and lines are
    compared at equal positions. A missing reference compares as an empty file.

    Parameters
    ----------
    path : str or os.PathLike
        The product file.
    reference_dir : str or os.PathLike
        The directory holding the reference file, for example the directory of a published
        record.

    Returns
    -------
    ReferenceComparison
        Whether the reference exists and is identical, the number of differing lines, and the
        number of the first differing line.

    Raises
    ------
    OSError
        If the product or an existing reference cannot be read, for example
        ``FileNotFoundError`` when the product does not exist.
    """
    product = Path(path)
    data = product.read_bytes()
    reference = Path(reference_dir) / product.name
    exists = reference.is_file()
    expected = reference.read_bytes() if exists else b""
    ours, theirs = io.BytesIO(data).readlines(), io.BytesIO(expected).readlines()
    differing = sum(1 for mine, other in zip(ours, theirs) if mine != other) + abs(len(ours) - len(theirs))
    first = next((number for number, (mine, other) in enumerate(zip(ours, theirs), start=1) if mine != other), None)
    if first is None and len(ours) != len(theirs):
        first = min(len(ours), len(theirs)) + 1
    return ReferenceComparison(name=product.name, reference_exists=exists, identical=exists and data == expected,
                               differing_lines=differing, first_difference=first)


def _coordinate_steps(grid: GeometryGrid, coordinates: StoreCoordinates) -> tuple[float, float]:
    """Return ``(lon_step, lat_step)`` of the store coordinates at the grid's first indices, after checking them."""
    if grid.rows < 2 or grid.columns < 2:
        raise ValueError(f"The coordinate steps need a grid of at least two rows and two columns; the grid has "
                         f"{grid.rows} by {grid.columns}.")
    latitude, longitude = coordinates.latitude, coordinates.longitude
    if grid.lat_index0 + grid.rows > latitude.size or grid.lon_index0 + grid.columns > longitude.size:
        raise ValueError(f"The grid window {grid.window} extends beyond the {latitude.size} latitudes and "
                         f"{longitude.size} longitudes of the {coordinates.year} store coordinates.")
    lat0, lon0 = grid.lat_index0, grid.lon_index0
    if float(latitude[lat0]) != grid.lat_first or float(longitude[lon0]) != grid.lon_first:
        raise ValueError(f"The store coordinates at the grid's first indices, latitude {float(latitude[lat0])!r} and "
                         f"longitude {float(longitude[lon0])!r}, differ from the geometry's lat_first "
                         f"{grid.lat_first!r} and lon_first {grid.lon_first!r}.")
    return float(longitude[lon0 + 1] - longitude[lon0]), float(latitude[lat0 + 1] - latitude[lat0])


def emit_scan_products(candidates_parquet: str | os.PathLike[str], work_dir: str | os.PathLike[str],
                       geometry: ScanGeometry, coordinates: StoreCoordinates, out_dir: str | os.PathLike[str], *,
                       slug: str, generator: str, storm_stats_csv: str | os.PathLike[str] | None = None,
                       ranked_storms_csv: str | os.PathLike[str] | None = None, ranked_top: int | None = None,
                       reference_c_geom: tuple[float, str] | None = None) -> list[ProductFile]:
    """Write the three scan products of a scan into a directory.

    The candidate table is read with ``candidates.read_candidates`` and must record the
    geometry's fingerprint. The observed annual maxima take their missing and partial stamp
    counts from the year checkpoints in ``work_dir``; the transposed maxima take the home
    placement and the watershed centroid from the geometry and the coordinate steps
    ``lon[1] - lon[0]`` and ``lat[1] - lat[0]`` from ``coordinates`` at the grid's first
    indices; the cross-checks use the stormhub files and the reference value that are given. All
    three texts are built, and every existing product is checked, before any file is written.

    Parameters
    ----------
    candidates_parquet : str or os.PathLike
        The scan's combined candidate table.
    work_dir : str or os.PathLike
        The scan's work directory, holding its year checkpoints.
    geometry : ScanGeometry
        The scan geometry; its fingerprint must equal the table's ``geometry_fingerprint``.
    coordinates : StoreCoordinates
        Coordinates of the geometry's probe store, from ``stamps.read_store_coordinates``; the
        values at the grid's first indices must equal the grid's ``lat_first`` and
        ``lon_first``.
    out_dir : str or os.PathLike
        The directory for ``observed_ams_<slug>.csv``, ``transposed_max_<slug>.csv``, and
        ``scan_crosscheck_<slug>.csv``; created as needed.
    slug : str
        Watershed name; letters, digits, underscores, and hyphens.
    generator : str
        Name of the producing program for the generator lines; single-line text without double
        quotes.
    storm_stats_csv : str or os.PathLike, optional
        A stormhub ``storm-stats.csv``; without it the storm statistics checks are omitted.
    ranked_storms_csv : str or os.PathLike, optional
        A stormhub ``ranked-storms.csv``; without it the ranking checks are omitted.
    ranked_top : int, optional
        The number of top-ranked storms to match; required with ``ranked_storms_csv``.
    reference_c_geom : tuple of (float, str), optional
        A reference value in inches and its detail for the ``reference_c_geom_in`` check; the detail
        is single-line text without double quotes.

    Returns
    -------
    list of ProductFile
        The observed annual maxima, transposed maxima, and cross-check files, in that order,
        each ``"written"`` or ``"reproduced"``.

    Raises
    ------
    ValueError
        If an argument is malformed, the candidate table records another geometry, the grid has
        fewer than two rows or columns or does not match the coordinates, or a year checkpoint,
        stormhub file, or product text fails its checks.
    FileNotFoundError
        If the candidate table, the checkpoint of a complete year, or a stormhub file does not
        exist.
    ProductIdentityError
        If a product file exists with different bytes; no file is written then.
    OSError
        If a file cannot be read or written.
    """
    slug = _checked_slug(slug)
    generator = _checked_line(generator, "generator", allow_empty=False)
    reference = _checked_reference(reference_c_geom)
    if (ranked_storms_csv is None) != (ranked_top is None):
        raise ValueError("ranked_storms_csv and ranked_top go together: the ranking checks match the top ranked_top "
                         "storms of the ranking.")
    if not isinstance(geometry, ScanGeometry):
        raise ValueError(f"geometry must be a ScanGeometry; got {type(geometry).__name__}.")
    if not isinstance(coordinates, StoreCoordinates):
        raise ValueError(f"coordinates must be StoreCoordinates; got {type(coordinates).__name__}.")
    lon_step, lat_step = _coordinate_steps(geometry.grid, coordinates)
    table, metadata = read_candidates(candidates_parquet)
    if metadata.get("geometry_fingerprint") != geometry.fingerprint:
        raise ValueError(f"{Path(candidates_parquet)} records the geometry fingerprint "
                         f"{metadata.get('geometry_fingerprint')!r}, not the given geometry's {geometry.fingerprint}.")
    series = ScanSeries.from_table(table)
    counts = year_counts(work_dir, [year for year, _, _ in _full_years(series)])
    peaks = declustered_peaks(series)
    conventions = conventions_block(geometry, series)
    storm_stats = None if storm_stats_csv is None else read_storm_stats(storm_stats_csv)
    ranked = None if ranked_storms_csv is None else read_ranked_storms(ranked_storms_csv)
    texts = {
        f"observed_ams_{slug}.csv": observed_ams_text(series, counts, slug=slug, generator=generator,
                                                      conventions=conventions),
        f"transposed_max_{slug}.csv": transposed_max_text(series, peaks, slug=slug, generator=generator,
                                                          conventions=conventions, home=geometry.binary.home,
                                                          centroid=geometry.watershed_centroid, lon_step=lon_step,
                                                          lat_step=lat_step),
        f"scan_crosscheck_{slug}.csv": crosscheck_text(series, peaks, slug=slug, conventions=conventions,
                                                       storm_stats=storm_stats, ranked=ranked, ranked_top=ranked_top,
                                                       reference_c_geom=reference),
    }
    directory = Path(out_dir)
    for name, text in texts.items():
        _existing_status(directory / name, _product_bytes(text))
    return [write_product(directory / name, text) for name, text in texts.items()]
