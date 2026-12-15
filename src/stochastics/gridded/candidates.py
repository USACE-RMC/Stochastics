"""Build, write, and read candidate tables and per-year scan checkpoints.

A candidate table holds one row per hourly window start of a scan: the window's duration and
missing-data counts and, for each kernel and placement lattice, the home-placement mean and
the best mean with its placement. The Parquet file is the primary artifact and a CSV twin
carries the same rows; both embed the contract metadata and are byte-for-byte reproducible.
A long scan checkpoints each calendar year in a work directory named by the scan's inputs,
so an interrupted scan recomputes incomplete years only and the combined table does not
depend on the resume history. Each year also stores the cache objects it read, so the scan's
inputs fingerprint is computed over every year's objects whatever the resume history.

Parquet has no second-resolution timestamp type: ``window_start`` is stored as a naive
millisecond timestamp, ``TIMESTAMP(MILLIS, isAdjustedToUTC=false)``, and the readers in this
module return it as ``timestamp[s]``.

The module implements Section 5, "Candidate table", and Section 6, "Scan checkpoints", of
the forcing contracts.
"""

from __future__ import annotations

import hashlib
import json
import math
import operator
import os
import re
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

import numpy as np

from stochastics._salts import SCAN_ID_CONTRACT
from stochastics.gridded._files import (
    canonical_json_bytes,
    is_sha256,
    replace_with_retry,
    reserved_partial,
    write_atomically,
)
from stochastics.gridded.aorc import _year
from stochastics.gridded.cache import inputs_fingerprint
from stochastics.gridded.conventions import DecodeConvention

try:
    import pyarrow as pa
    import pyarrow.parquet as pq
except ImportError as error:  # pragma: no cover - only without the gridded extra
    raise ImportError('stochastics.gridded.candidates needs pyarrow; install "hydrostochastics[gridded]".') from error

__all__ = [
    "CANDIDATE_CONTRACT",
    "CANDIDATE_SCHEMA",
    "CHECKPOINT_CONTRACT",
    "CONTRACT_VERSION",
    "candidate_table",
    "combine_years",
    "completed_years",
    "load_year_checkpoint",
    "read_candidates",
    "scan_id",
    "scan_inputs_fingerprint",
    "write_candidates",
    "write_year_checkpoint",
]

# Stable file-format identifiers (contracts Section 0.1).
CANDIDATE_CONTRACT = "stochastics.forcing.candidates"
"""Contract identifier of candidate tables."""

CHECKPOINT_CONTRACT = "stochastics.forcing.scan-checkpoint"
"""Contract identifier of scan checkpoints and scan identifiers."""

CONTRACT_VERSION = "1.0"
"""Version written for both contracts; readers accept major version 1."""

CANDIDATE_SCHEMA = pa.schema([
    ("window_start", pa.timestamp("s")),
    ("duration_h", pa.int16()),
    ("n_missing_stamps", pa.int16()),
    ("n_partial_stamps", pa.int16()),
    ("home_mean_binary_mm", pa.float64()),
    ("best_mean_binary_mm", pa.float64()),
    ("best_row_binary", pa.int32()),
    ("best_col_binary", pa.int32()),
    ("best_mean_binary_s4_mm", pa.float64()),
    ("best_row_binary_s4", pa.int32()),
    ("best_col_binary_s4", pa.int32()),
    ("home_mean_fraction_mm", pa.float64()),
    ("best_mean_fraction_mm", pa.float64()),
    ("best_row_fraction", pa.int32()),
    ("best_col_fraction", pa.int32()),
    ("n_valid_binary", pa.int32()),
    ("n_valid_binary_s4", pa.int32()),
    ("n_valid_fraction", pa.int32()),
])
"""Arrow schema of a candidate table, in contract column order; ``window_start`` is ``timestamp[s]`` in memory and a millisecond timestamp in Parquet files."""

# Stable file-format identifier (contracts Section 0.1).
_METADATA_KEY = "stochastics"
_METADATA_FIELDS = ("contract", "version", "decode", "duration_h", "geometry_fingerprint", "inputs_fingerprint",
                    "generator", "generator_version", "first_start", "last_start")
_SUMMARY_COUNTS = ("n_missing_stamps", "n_partial_stamps")
_SUMMARY_GATES = ("fft_direct_gate", "home_identity_gate")
_SUMMARY_RESERVED = ("contract", "version", "year", "row_count")
_ENTRY_LINE = re.compile(r"([0-9]{4}) (\S+) ([0-9a-f]{64}|absent)")
_CSV_BATCH_ROWS = 8784


def _numpy_type(data_type: Any) -> np.dtype:
    """Return the NumPy dtype a candidate column accepts."""
    if pa.types.is_timestamp(data_type):
        return np.dtype("datetime64[s]")
    if pa.types.is_int16(data_type):
        return np.dtype(np.int16)
    if pa.types.is_int32(data_type):
        return np.dtype(np.int32)
    return np.dtype(np.float64)


_NUMPY_TYPES = {field.name: _numpy_type(field.type) for field in CANDIDATE_SCHEMA}


def _timestamp_text(value: np.datetime64 | str) -> str:
    """Return a whole-hour timestamp as ``YYYY-MM-DDTHH:MM:SS``."""
    stamp = np.datetime64(value, "s")
    if np.isnat(stamp) or stamp != np.datetime64(value) or int(stamp.astype(np.int64)) % 3600:
        raise ValueError(f"Window starts must be whole hours; got {value!r}.")
    return str(stamp)


def _check_hourly(starts: np.ndarray) -> None:
    """Raise ValueError unless window starts are whole hours increasing by exactly one hour."""
    if np.any(np.isnat(starts)):
        raise ValueError("window_start holds NaT.")
    seconds = starts.astype("datetime64[s]").astype(np.int64)
    if np.any(seconds % 3600 != 0):
        raise ValueError("window_start values must be whole hours.")
    if np.any(np.diff(seconds) != 3600):
        raise ValueError("window_start must increase by exactly one hour from each row to the next.")


def candidate_table(columns: Mapping[str, np.ndarray]) -> pa.Table:
    """Build a candidate table from NumPy columns, checking the contract layout.

    Parameters
    ----------
    columns : collections.abc.Mapping
        Column name to one-dimensional array, with exactly the names of ``CANDIDATE_SCHEMA``
        in its order: ``window_start`` as ``datetime64[s]``, counts as int16, means as
        finite float64, and placements and placement counts as int32. Window starts must be
        whole hours increasing by one hour.

    Returns
    -------
    pyarrow.Table
        The table with schema ``CANDIDATE_SCHEMA``.

    Raises
    ------
    ValueError
        If a name is missing, unexpected, or out of order, a column has the wrong dtype or
        dimensions, a float column holds a NaN or an infinite value, the columns differ in
        length, there are no rows, or the window starts are not hourly; the message names
        the problem.
    """
    expected = CANDIDATE_SCHEMA.names
    names = list(columns)
    if names != expected:
        missing = [name for name in expected if name not in columns]
        unexpected = [name for name in names if name not in expected]
        raise ValueError(f"Candidate columns must be exactly {expected} in that order; "
                         f"missing {missing}, unexpected {unexpected}.")
    arrays: list[np.ndarray] = []
    length: int | None = None
    for field in CANDIDATE_SCHEMA:
        values = np.asarray(columns[field.name])
        if values.ndim != 1 or values.dtype != _NUMPY_TYPES[field.name]:
            raise ValueError(f"Column {field.name!r} must be a one-dimensional {_NUMPY_TYPES[field.name]} array; "
                             f"got {values.dtype} with shape {values.shape}.")
        if pa.types.is_floating(field.type) and not np.isfinite(values).all():
            raise ValueError(f"Column {field.name!r} must hold finite values; it holds a NaN or an infinite value.")
        if length is None:
            length = len(values)
        elif len(values) != length:
            raise ValueError(f"Column {field.name!r} has {len(values)} rows; the first column has {length}.")
        arrays.append(values)
    if not length:
        raise ValueError("A candidate table needs at least one row.")
    _check_hourly(arrays[0])
    return pa.Table.from_arrays([pa.array(values, type=field.type) for values, field in zip(arrays, CANDIDATE_SCHEMA)],
                                schema=CANDIDATE_SCHEMA)


def _checked_table(table: pa.Table) -> pa.Table:
    """Return a single-chunk copy of a validated candidate table without schema metadata."""
    if not isinstance(table, pa.Table) or not table.schema.equals(CANDIDATE_SCHEMA):
        raise ValueError("The table does not have the candidate schema; build it with candidate_table.")
    if table.num_rows == 0:
        raise ValueError("A candidate table needs at least one row.")
    combined = table.replace_schema_metadata(None).combine_chunks()
    if any(column.null_count for column in combined.columns):
        raise ValueError("Candidate columns must not hold nulls.")
    _check_hourly(combined.column("window_start").to_numpy())
    return combined


def _checked_metadata(metadata: Mapping[str, str | int], table: pa.Table) -> dict[str, str | int]:
    """Return candidate metadata sorted by key after checking it against the contract and the table."""
    document: dict[str, str | int] = {}
    for key, value in metadata.items():
        if not isinstance(key, str) or "\r" in key or "\n" in key:
            raise ValueError(f"Metadata keys must be single-line strings; got {key!r}.")
        if isinstance(value, (int, np.integer)) and not isinstance(value, (bool, np.bool_)):
            document[key] = int(value)
        elif isinstance(value, str) and "\r" not in value and "\n" not in value:
            document[key] = value
        else:
            raise ValueError(f"Metadata {key} must be a single-line string or an integer; got {value!r}.")
    missing = [key for key in _METADATA_FIELDS if key not in document]
    if missing:
        raise ValueError(f"Candidate metadata lacks {missing}.")
    for key in _METADATA_FIELDS:
        if key != "duration_h" and not isinstance(document[key], str):
            raise ValueError(f"Metadata {key} must be a single-line string; got {document[key]!r}.")
    if document["contract"] != CANDIDATE_CONTRACT or document["version"] != CONTRACT_VERSION:
        raise ValueError(f"Candidate metadata must name contract {CANDIDATE_CONTRACT!r} version {CONTRACT_VERSION!r}; "
                         f"got contract {document['contract']!r} version {document['version']!r}.")
    DecodeConvention.from_token(str(document["decode"]))
    for key in ("geometry_fingerprint", "inputs_fingerprint"):
        if not is_sha256(document[key]):
            raise ValueError(f"Metadata {key} must be 64 lower-case hexadecimal characters.")
    starts = table.column("window_start").to_numpy()
    for key, stamp in (("first_start", starts[0]), ("last_start", starts[-1])):
        if document[key] != _timestamp_text(stamp):
            raise ValueError(f"Metadata {key} {document[key]!r} does not match the table's {_timestamp_text(stamp)!r}.")
    durations = table.column("duration_h").to_numpy()
    duration = document["duration_h"]
    if np.any(durations != durations[0]) or not isinstance(duration, int) or duration != int(durations[0]):
        raise ValueError(f"Metadata duration_h must be an integer equal to the table's single duration; "
                         f"got {duration!r}.")
    return dict(sorted(document.items()))


def _write_parquet(table: pa.Table, path: Path, metadata: Mapping[str, str | int]) -> None:
    """Write a table with JSON metadata under the ``stochastics`` key, atomically and deterministically."""
    annotated = table.replace_schema_metadata({_METADATA_KEY: json.dumps(dict(metadata), sort_keys=True, ensure_ascii=False)})
    with reserved_partial(path) as temporary:
        pq.write_table(annotated, str(temporary), version="2.6", compression="zstd", use_dictionary=False,
                       write_statistics=True, coerce_timestamps="ms", allow_truncated_timestamps=False)
        with open(temporary, "r+b") as handle:
            os.fsync(handle.fileno())
    replace_with_retry(temporary, path)


def _write_csv(table: pa.Table, path: Path, metadata: Mapping[str, str | int]) -> None:
    """Write the CSV twin in row batches: metadata lines, header, then rows, with LF endings."""
    with reserved_partial(path) as temporary:
        columns = [table.column(name).to_numpy() for name in CANDIDATE_SCHEMA.names]
        with open(temporary, "w", encoding="utf-8", newline="\n") as handle:
            for key, value in sorted(metadata.items()):
                handle.write(f"# {key}: {value}\n")
            handle.write(",".join(CANDIDATE_SCHEMA.names) + "\n")
            for start in range(0, table.num_rows, _CSV_BATCH_ROWS):
                stop = min(start + _CSV_BATCH_ROWS, table.num_rows)
                cells: list[list[str]] = []
                for field, values in zip(CANDIDATE_SCHEMA, columns):
                    part = values[start:stop]
                    if field.name == "window_start":
                        cells.append(np.datetime_as_string(part, unit="h").tolist())
                    elif pa.types.is_floating(field.type):
                        cells.append([repr(value) for value in part.tolist()])
                    else:
                        cells.append([str(value) for value in part.tolist()])
                handle.write("".join(",".join(row) + "\n" for row in zip(*cells)))
            handle.flush()
            os.fsync(handle.fileno())
    replace_with_retry(temporary, path)


def write_candidates(table: pa.Table, parquet_path: str | os.PathLike[str], csv_path: str | os.PathLike[str],
                     metadata: Mapping[str, str | int]) -> None:
    """Write a candidate table as Parquet and as its CSV twin.

    The Parquet file stores the metadata as JSON with sorted keys under the key-value entry
    ``stochastics``, compresses with zstd, and writes one chunk per column, so writing
    equal contents always yields identical bytes whatever the table's chunk layout. The
    Parquet footer records the writing library's version, so identical bytes require the
    same pyarrow release. The CSV starts with one ``# key: value`` line per metadata entry
    in sorted key order, then the header, then one row per window with ``YYYY-MM-DDTHH``
    starts, decimal integers, and shortest round-trip floats (Python ``repr``). Both files
    are UTF-8 with LF endings. Each is published atomically from a writer-unique partial,
    but the pair is not a transaction; simultaneous writers may leave a mixed pair.

    Parameters
    ----------
    table : pyarrow.Table
        Table with schema ``CANDIDATE_SCHEMA``, for example from ``candidate_table``.
    parquet_path : str or os.PathLike
        Destination of the Parquet file.
    csv_path : str or os.PathLike
        Destination of the CSV twin.
    metadata : collections.abc.Mapping
        Metadata holding at least ``contract``, ``version``, ``decode``,
        ``geometry_fingerprint``, ``inputs_fingerprint``, ``generator``,
        ``generator_version``, ``first_start``, and ``last_start`` as single-line strings,
        with the starts as ``YYYY-MM-DDTHH:MM:SS``, and ``duration_h`` as an int. Further
        fields may be single-line strings or ints. ``duration_h`` is written as a JSON
        integer in the Parquet entry and as decimal text in the CSV line.

    Raises
    ------
    ValueError
        If the table does not follow the candidate contract, or the metadata lacks a field,
        holds a value of another type, names another contract or version, holds an unknown
        decode token or a malformed fingerprint, or disagrees with the table's first start,
        last start, or duration. Nothing is written in that case.
    OSError
        If a file cannot be written.
    """
    checked = _checked_table(table)
    document = _checked_metadata(metadata, checked)
    _write_parquet(checked, Path(parquet_path), document)
    _write_csv(checked, Path(csv_path), document)


def _contract_metadata(raw: Mapping[bytes, bytes] | None, path: Path, contract: str) -> dict[str, str | int]:
    """Return a Parquet file's string and integer ``stochastics`` metadata after checking its contract and version."""
    value = (raw or {}).get(_METADATA_KEY.encode("utf-8"))
    if value is None:
        raise ValueError(f"{path} carries no {_METADATA_KEY} metadata.")
    try:
        document = json.loads(value.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ValueError(f"{path} has malformed {_METADATA_KEY} metadata: {error}") from error
    named = document.get("contract") if isinstance(document, dict) else None
    if named != contract:
        raise ValueError(f"{path} does not follow contract {contract!r}; its metadata names {named!r}.")
    version = document.get("version")
    if not isinstance(version, str) or version.split(".")[0] != CONTRACT_VERSION.split(".")[0]:
        raise ValueError(f"{path} has contract version {version!r}; this reader implements major version 1.")
    return {str(name): value for name, value in document.items()
            if isinstance(value, str) or (isinstance(value, int) and not isinstance(value, bool))}


def _as_candidates(table: pa.Table, path: Path) -> pa.Table:
    """Select and cast the candidate columns of a table read from Parquet."""
    try:
        selected = table.select(CANDIDATE_SCHEMA.names)
    except KeyError as error:
        raise ValueError(f"{path} lacks candidate columns: {error}") from error
    return selected.cast(CANDIDATE_SCHEMA).combine_chunks()


def read_candidates(parquet_path: str | os.PathLike[str]) -> tuple[pa.Table, dict[str, str | int]]:
    """Read a candidate table and its metadata from Parquet.

    Unknown columns and metadata fields of a newer minor version are ignored.

    Parameters
    ----------
    parquet_path : str or os.PathLike
        Path of a file written by ``write_candidates``.

    Returns
    -------
    table : pyarrow.Table
        The candidate columns with schema ``CANDIDATE_SCHEMA``.
    metadata : dict
        The metadata fields that hold strings or integers: ``duration_h`` is an int and the
        other contract fields are strings. Fields of other JSON types are left out.

    Raises
    ------
    ValueError
        If the file carries no candidate metadata, names another contract or major version,
        or lacks a candidate column.
    OSError
        If the file cannot be read.
    """
    path = Path(parquet_path)
    table = pq.read_table(str(path))
    metadata = _contract_metadata(table.schema.metadata, path, CANDIDATE_CONTRACT)
    return _as_candidates(table, path), metadata


def scan_id(geometry_fingerprint: str, decode: DecodeConvention | str, duration_h: int,
            first_start: np.datetime64 | str, last_start: np.datetime64 | str) -> str:
    """Return the identifier of a scan, which names its checkpoint work directory.

    The identifier is the lower-case hexadecimal SHA-256 of the canonical JSON, as Section 0
    of the forcing contracts defines it, of the contract identifier and version, the geometry
    fingerprint, the decode token, the duration in hours, and the first and last window
    starts as ``YYYY-MM-DDTHH:MM:SS``. The canonical JSON is the UTF-8 encoding of
    ``json.dumps(document, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)``.
    Changing any input selects a different work directory.

    Parameters
    ----------
    geometry_fingerprint : str
        Fingerprint of the scan geometry, 64 lower-case hexadecimal characters.
    decode : DecodeConvention or str
        Decode convention of the scan, or its token.
    duration_h : int
        Window duration in hours, from 1 to 32767.
    first_start : numpy.datetime64 or str
        First window start, a whole hour.
    last_start : numpy.datetime64 or str
        Last window start, a whole hour not before ``first_start``.

    Returns
    -------
    str
        The scan identifier.

    Raises
    ------
    ValueError
        If an input is malformed, a start is not a whole hour, or the last start precedes the
        first.
    """
    if not is_sha256(geometry_fingerprint):
        raise ValueError("geometry_fingerprint must be 64 lower-case hexadecimal characters.")
    token = (decode if isinstance(decode, DecodeConvention) else DecodeConvention.from_token(decode)).value
    duration = operator.index(duration_h)
    if not 1 <= duration <= 32767:
        raise ValueError(f"duration_h must lie in 1..32767; got {duration}.")
    first, last = _timestamp_text(first_start), _timestamp_text(last_start)
    if np.datetime64(last) < np.datetime64(first):
        raise ValueError(f"The last start {last} precedes the first start {first}.")
    document = {"contract": SCAN_ID_CONTRACT, "version": CONTRACT_VERSION, "geometry_fingerprint": geometry_fingerprint,
                "decode": token, "duration_h": duration, "first_start": first, "last_start": last}
    return hashlib.sha256(canonical_json_bytes(document)).hexdigest()


def _checked_entries(lines: Any, fingerprint: Any) -> list[tuple[int, str, str]]:
    """Return input entry lines parsed as ``(year, key, digest)`` after checking their form, order, and fingerprint."""
    if not isinstance(lines, (list, tuple)) or not all(isinstance(line, str) for line in lines):
        raise ValueError("Summary field 'input_entries' must be a list of strings.")
    if list(lines) != sorted(set(lines)):
        raise ValueError("Summary field 'input_entries' must be sorted ascending without duplicates.")
    entries: list[tuple[int, str, str]] = []
    for line in lines:
        match = _ENTRY_LINE.fullmatch(line)
        if match is None:
            raise ValueError(f"Summary field 'input_entries' holds the malformed line {line!r}.")
        entries.append((int(match.group(1)), match.group(2), match.group(3)))
    try:
        expected = inputs_fingerprint(entries)
    except ValueError as error:
        raise ValueError(f"Summary field 'input_entries' holds an invalid line: {error}") from error
    if fingerprint != expected:
        raise ValueError(f"Summary field 'inputs_fingerprint' must be the fingerprint of 'input_entries', {expected}; "
                         f"got {fingerprint!r}.")
    return entries


def _checked_summary(summary: Mapping[str, Any]) -> dict[str, Any]:
    """Return a year summary with typed contract fields, rejecting reserved or malformed fields."""
    document = dict(summary)
    reserved = [key for key in _SUMMARY_RESERVED if key in document]
    if reserved:
        raise ValueError(f"Summary keys {reserved} are reserved; write_year_checkpoint writes them.")
    for key in _SUMMARY_COUNTS:
        value = document.get(key)
        if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < 0:
            raise ValueError(f"Summary field {key!r} must be a non-negative integer; got {value!r}.")
        document[key] = int(value)
    for key in _SUMMARY_GATES:
        value = document.get(key)
        if (isinstance(value, bool) or not isinstance(value, (int, float, np.integer, np.floating))
                or not math.isfinite(value) or value < 0):
            raise ValueError(f"Summary field {key!r} must be a finite non-negative number; got {value!r}.")
        document[key] = float(value)
    _checked_entries(document.get("input_entries"), document.get("inputs_fingerprint"))
    document["input_entries"] = list(document["input_entries"])
    return document


def write_year_checkpoint(work_dir: str | os.PathLike[str], year: int, table: pa.Table,
                          summary: Mapping[str, Any]) -> None:
    """Write one calendar year's candidate rows and summary into a scan work directory.

    The Parquet file ``years/<year>.parquet`` is written first and the JSON summary
    ``years/<year>.json`` last, each atomically, so a year is complete exactly when both files
    exist. Rewriting a year first removes its JSON, so an interrupted rewrite leaves the year
    incomplete. This completion rule assumes one writer per work directory and year;
    simultaneous writers can still mix their two individually atomic files. The JSON holds
    the summary fields plus ``contract``, ``version``, ``year``,
    and ``row_count``, with sorted keys, two-space indentation, and a final LF. The JSON is
    written for people to read and is not a hash input, so it is pretty-printed rather than
    canonical JSON.

    Parameters
    ----------
    work_dir : str or os.PathLike
        The scan's work directory, conventionally ``<work_root>/<scan_id>``.
    year : int
        Calendar year of every window start in ``table``.
    table : pyarrow.Table
        Candidate rows with schema ``CANDIDATE_SCHEMA``.
    summary : collections.abc.Mapping
        The year's summary, holding at least ``n_missing_stamps`` and ``n_partial_stamps``,
        the year's missing and partial stamp counts as non-negative integers;
        ``fft_direct_gate`` and ``home_identity_gate``, the year's worst in-run gate errors;
        ``input_entries``, the cache objects the year read, as ``"<year> <key> <sha256>"``
        and ``"<year> <key> absent"`` lines sorted ascending without duplicates; and
        ``inputs_fingerprint``, the fingerprint of those lines. Further JSON-compatible
        fields are stored as given. The stamp counts attribute stamp ``tau`` to the year of
        ``tau - 1 h``, over the stamps the year's windows read (``Y-01-01T01`` through
        ``(Y+1)-01-01T00`` for a full year).

    Raises
    ------
    ValueError
        If ``year`` is invalid, the table does not follow the candidate contract or holds
        window starts outside ``year``, or the summary lacks a field, has a malformed field,
        uses a reserved key, cannot be encoded as UTF-8 JSON, or holds an
        ``inputs_fingerprint`` that is not the fingerprint of its ``input_entries``.
        Nothing is written or removed in that case.
    OSError
        If a file cannot be written or removed.
    """
    year = _year(year)
    checked = _checked_table(table)
    years = np.unique(checked.column("window_start").to_numpy().astype("datetime64[Y]").astype(np.int64) + 1970)
    if years.tolist() != [year]:
        raise ValueError(f"Checkpoint rows for {year} must start in {year}; found window starts in years {years.tolist()}.")
    document = _checked_summary(summary)
    payload = {**document, "contract": CHECKPOINT_CONTRACT, "version": CONTRACT_VERSION, "year": year,
               "row_count": checked.num_rows}
    try:
        text = json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False) + "\n"
        encoded = text.encode("utf-8")
    except (TypeError, ValueError) as error:  # UnicodeEncodeError is a ValueError
        raise ValueError(f"The summary cannot be written as JSON: {error}") from error
    directory = Path(work_dir) / "years"
    (directory / f"{year:04d}.json").unlink(missing_ok=True)
    _write_parquet(checked, directory / f"{year:04d}.parquet",
                   {"contract": CHECKPOINT_CONTRACT, "version": CONTRACT_VERSION, "year": str(year)})
    write_atomically(directory / f"{year:04d}.json", encoded)


def completed_years(work_dir: str | os.PathLike[str]) -> frozenset[int]:
    """Return the years whose checkpoint Parquet and JSON files both exist.

    Parameters
    ----------
    work_dir : str or os.PathLike
        The scan's work directory.

    Returns
    -------
    frozenset of int
        The complete years; empty when the directory does not exist.
    """
    directory = Path(work_dir) / "years"
    if not directory.is_dir():
        return frozenset()
    years = set()
    for entry in directory.iterdir():
        match = re.fullmatch(r"(\d{4})\.json", entry.name)
        if match and entry.is_file() and (directory / f"{match.group(1)}.parquet").is_file():
            years.add(int(match.group(1)))
    return frozenset(years)


def _read_summary(work_dir: str | os.PathLike[str], year: int) -> tuple[dict[str, Any], Path, Path]:
    """Return a complete year's parsed JSON summary with the paths of its JSON and Parquet files."""
    directory = Path(work_dir) / "years"
    json_path, parquet_path = directory / f"{year:04d}.json", directory / f"{year:04d}.parquet"
    if not (json_path.is_file() and parquet_path.is_file()):
        raise FileNotFoundError(f"The {year} checkpoint in {Path(work_dir)} is incomplete or missing.")
    try:
        summary = json.loads(json_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        raise ValueError(f"{json_path} is not valid JSON: {error}") from error
    if (not isinstance(summary, dict) or summary.get("contract") != CHECKPOINT_CONTRACT
            or str(summary.get("version", "")).split(".")[0] != CONTRACT_VERSION.split(".")[0]
            or summary.get("year") != year):
        raise ValueError(f"{json_path} is not a major version 1 scan checkpoint for {year}.")
    return summary, json_path, parquet_path


def load_year_checkpoint(work_dir: str | os.PathLike[str], year: int) -> tuple[pa.Table, dict[str, Any]]:
    """Load one complete year checkpoint.

    Parameters
    ----------
    work_dir : str or os.PathLike
        The scan's work directory.
    year : int
        The checkpoint year.

    Returns
    -------
    table : pyarrow.Table
        The year's candidate rows with schema ``CANDIDATE_SCHEMA``.
    summary : dict
        The parsed JSON summary.

    Raises
    ------
    FileNotFoundError
        If either checkpoint file is missing.
    ValueError
        If the files name another contract, major version, or year, or the row counts
        disagree.
    """
    year = _year(year)
    summary, json_path, parquet_path = _read_summary(work_dir, year)
    table = pq.read_table(str(parquet_path))
    metadata = _contract_metadata(table.schema.metadata, parquet_path, CHECKPOINT_CONTRACT)
    if metadata.get("year") != str(year):
        raise ValueError(f"{parquet_path} holds year {metadata.get('year')!r}, not {year}.")
    candidates = _as_candidates(table, parquet_path)
    if candidates.num_rows != summary.get("row_count"):
        raise ValueError(f"{parquet_path} holds {candidates.num_rows} rows but {json_path} records "
                         f"{summary.get('row_count')!r}.")
    return candidates, summary


def combine_years(work_dir: str | os.PathLike[str], years: Iterable[int]) -> pa.Table:
    """Combine complete year checkpoints into one candidate table.

    Years are combined in ascending order into a single-chunk table, so equal checkpoints give
    identical tables whatever order they were written in.

    Parameters
    ----------
    work_dir : str or os.PathLike
        The scan's work directory.
    years : iterable of int
        The years to combine.

    Returns
    -------
    pyarrow.Table
        The combined table with schema ``CANDIDATE_SCHEMA``.

    Raises
    ------
    ValueError
        If no year is given, the window starts do not continue hourly across the years (a gap
        or an overlap), or the years mix durations.
    FileNotFoundError
        If a requested year's checkpoint is incomplete or missing.
    """
    ordered = sorted({_year(year) for year in years})
    if not ordered:
        raise ValueError("At least one year is required.")
    combined = pa.concat_tables([load_year_checkpoint(work_dir, year)[0] for year in ordered]).combine_chunks()
    seconds = combined.column("window_start").to_numpy().astype(np.int64)
    steps = np.diff(seconds)
    broken = np.nonzero(steps != 3600)[0]
    if broken.size:
        position = int(broken[0])
        kind = "an overlap" if steps[position] < 3600 else "a gap"
        raise ValueError(f"The years {ordered} do not join hourly: {kind} follows the window start "
                         f"{np.datetime64(int(seconds[position]), 's')}.")
    durations = combined.column("duration_h").to_numpy()
    if np.any(durations != durations[0]):
        raise ValueError(f"The years {ordered} mix durations {sorted(set(durations.tolist()))}.")
    return combined


def scan_inputs_fingerprint(work_dir: str | os.PathLike[str], years: Iterable[int]) -> str:
    """Return a scan's inputs fingerprint over the input entry lines of its year checkpoints.

    Every complete year checkpoint stores the cache objects its year read as input entry
    lines. The scan's fingerprint is the inputs fingerprint of the union of those lines over
    ``years``, with a line that several years share counted once, so it depends neither on
    the order in which the years completed nor on how often a year was recomputed.

    Parameters
    ----------
    work_dir : str or os.PathLike
        The scan's work directory.
    years : iterable of int
        The years whose checkpoints form the scan.

    Returns
    -------
    str
        The lower-case hexadecimal SHA-256 to record as the combined candidate table's
        ``inputs_fingerprint``.

    Raises
    ------
    ValueError
        If no year is given, a checkpoint names another contract, major version, or year, or
        a year's stored lines are malformed or do not match its stored fingerprint.
    FileNotFoundError
        If a requested year's checkpoint is incomplete or missing.
    """
    ordered = sorted({_year(year) for year in years})
    if not ordered:
        raise ValueError("At least one year is required.")
    entries: set[tuple[int, str, str]] = set()
    for year in ordered:
        summary, json_path, _ = _read_summary(work_dir, year)
        try:
            entries.update(_checked_entries(summary.get("input_entries"), summary.get("inputs_fingerprint")))
        except ValueError as error:
            raise ValueError(f"{json_path}: {error}") from error
    return inputs_fingerprint(entries)
