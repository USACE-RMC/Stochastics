"""Write and read event manifests: the frozen exchange table of sampled or enumerated SST events.

An event manifest (contract Section 10, ``stochastics.forcing.event-manifest``
1.0) names one transposition event per row: the catalog storm, the placement of
the shifted watershed anchor, the intensity multiplier, and the probability mass
the event carries under its sampling design (``enumeration``, ``stratified-is``,
or ``uniform-mc``). Producers are the transposition samplers and enumeration tools;
consumers are consequence-model runners (the Layer 2 driver, HMS or RAS batch
tools) and post-processing that joins per-event responses back to events by
``event_id``. Parquet is the primary file and a CSV twin carries the same rows;
both embed the metadata and are byte-for-byte reproducible.

- ``event_id`` and ``event_ids`` compute the canonical event identifiers.
- ``manifest_table`` builds and checks the pyarrow table.
- ``write_event_manifest`` writes the Parquet file and the CSV twin.
- ``read_event_manifest`` reads a manifest back with its metadata.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import struct
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from stochastics._salts import EVENT_ID_CONTEXT as _EVENT_ID_CONTEXT
from stochastics.gridded._files import is_sha256, replace_with_retry, reserved_partial

__all__ = [
    "EVENT_ID_CONTEXT",
    "MANIFEST_CONTRACT",
    "MANIFEST_CONTRACT_VERSION",
    "MANIFEST_DESIGNS",
    "MANIFEST_NORMALIZATIONS",
    "MANIFEST_SCHEMA",
    "event_id",
    "event_ids",
    "manifest_table",
    "read_event_manifest",
    "write_event_manifest",
]

# Stable file-format identifiers (contracts Section 0.1).
MANIFEST_CONTRACT = "stochastics.forcing.event-manifest"
"""Contract identifier of event manifests."""

MANIFEST_CONTRACT_VERSION = "1.0"
"""Version written for the contract; readers accept major version 1."""

EVENT_ID_CONTEXT = _EVENT_ID_CONTEXT
"""Context string opening every event identifier hash."""

MANIFEST_DESIGNS = ("enumeration", "stratified-is", "uniform-mc")
"""The sampling designs a manifest may declare."""

MANIFEST_NORMALIZATIONS = ("self-normalized-within-stratum", "unnormalized")
"""The weight normalizations a manifest may declare."""

MANIFEST_SCHEMA = pa.schema([
    pa.field("event_id", pa.string(), nullable=False),
    pa.field("storm_index", pa.int32(), nullable=False),
    pa.field("storm_date", pa.string(), nullable=False),
    pa.field("placement_index", pa.int32(), nullable=False),
    pa.field("placement_row", pa.int32(), nullable=False),
    pa.field("placement_col", pa.int32(), nullable=False),
    pa.field("multiplier", pa.float64(), nullable=False),
    pa.field("weight", pa.float64(), nullable=False),
    pa.field("stratum", pa.string(), nullable=False),
    pa.field("design", pa.string(), nullable=False),
    pa.field("catalog_fingerprint", pa.string(), nullable=False),
    pa.field("basin_average_depth", pa.float64(), nullable=False),
    pa.field("aep_annual", pa.float64(), nullable=False),
])
"""Schema of the event-manifest table, in contract column order."""

# Stable file-format identifier (contracts Section 0.1).
_METADATA_KEY = "stochastics"
_METADATA_FIELDS = ("contract", "version", "lambda_basin", "basin_hit_probability", "depth_unit",
                    "normalization", "generator", "generator_version")
_FLOAT_METADATA = ("lambda_basin", "basin_hit_probability")
_NUMPY_TYPES = {
    "event_id": np.dtype(object),
    "storm_index": np.dtype(np.int32),
    "storm_date": np.dtype(object),
    "placement_index": np.dtype(np.int32),
    "placement_row": np.dtype(np.int32),
    "placement_col": np.dtype(np.int32),
    "multiplier": np.dtype(np.float64),
    "weight": np.dtype(np.float64),
    "stratum": np.dtype(object),
    "design": np.dtype(object),
    "catalog_fingerprint": np.dtype(object),
    "basin_average_depth": np.dtype(np.float64),
    "aep_annual": np.dtype(np.float64),
}
_STORM_DATE = re.compile(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}$")
_CSV_BATCH_ROWS = 8784


def _id_prefix(catalog_fingerprint: str) -> bytes:
    """Return the hash bytes shared by every event of one catalog."""
    if not is_sha256(catalog_fingerprint):
        raise ValueError("catalog_fingerprint must be 64 lower-case hexadecimal characters; "
                         f"got {catalog_fingerprint!r}.")
    parts = []
    for text in (EVENT_ID_CONTEXT, catalog_fingerprint):
        data = text.encode("utf-8")
        parts.append(struct.pack("<i", len(data)))
        parts.append(data)
    return b"".join(parts)


def event_id(catalog_fingerprint: str, storm_index: int, placement_index: int, multiplier: float) -> str:
    """Compute the canonical identifier of one transposition event.

    The identifier is the lower-hex SHA-256 of the canonical stream: the
    context string ``EVENT_ID_CONTEXT`` and the catalog fingerprint, each
    as an int32 UTF-8 byte length followed by those bytes, then the little-endian
    int32 storm and placement indices and the little-endian binary64 multiplier.

    Parameters
    ----------
    catalog_fingerprint : str
        Content fingerprint of the bound catalog, 64 lower-case hexadecimal
        characters.
    storm_index : int
        Catalog storm index, in the catalog's date-ascending order.
    placement_index : int
        Flat grid index of the shifted watershed anchor cell (the catalog
        convention: row-major with row 0 at the grid's bottom edge).
    multiplier : float
        Intensity multiplier; 1.0 for plain transposition.

    Returns
    -------
    str
        The 64-character lower-case hexadecimal event identifier.
    """
    digest = hashlib.sha256(_id_prefix(catalog_fingerprint))
    digest.update(struct.pack("<iid", int(storm_index), int(placement_index), float(multiplier)))
    return digest.hexdigest()


def event_ids(catalog_fingerprint: str, storm_indices: np.ndarray, placement_indices: np.ndarray,
              multipliers: np.ndarray) -> np.ndarray:
    """Compute the canonical identifiers of many events of one catalog.

    Parameters
    ----------
    catalog_fingerprint : str
        Content fingerprint of the bound catalog.
    storm_indices : numpy.ndarray
        One-dimensional int32 catalog storm indices.
    placement_indices : numpy.ndarray
        One-dimensional int32 flat placement indices, parallel to
        ``storm_indices``.
    multipliers : numpy.ndarray
        One-dimensional float64 intensity multipliers, parallel to
        ``storm_indices``.

    Returns
    -------
    numpy.ndarray
        Object array of 64-character identifiers, one per event.
    """
    storms = np.ascontiguousarray(storm_indices, dtype=np.int32)
    placements = np.ascontiguousarray(placement_indices, dtype=np.int32)
    scales = np.ascontiguousarray(multipliers, dtype=np.float64)
    if storms.ndim != 1 or storms.shape != placements.shape or storms.shape != scales.shape:
        raise ValueError("storm_indices, placement_indices, and multipliers must be parallel "
                         "one-dimensional arrays.")
    prefix = _id_prefix(catalog_fingerprint)
    pack = struct.Struct("<iid").pack
    identifiers = np.empty(len(storms), dtype=object)
    for index in range(len(storms)):
        digest = hashlib.sha256(prefix)
        digest.update(pack(int(storms[index]), int(placements[index]), float(scales[index])))
        identifiers[index] = digest.hexdigest()
    return identifiers


def manifest_table(columns: Mapping[str, np.ndarray]) -> pa.Table:
    """Build an event-manifest table from NumPy columns, checking the contract layout.

    Parameters
    ----------
    columns : collections.abc.Mapping
        Column name to one-dimensional array, with exactly the names of
        ``MANIFEST_SCHEMA`` in its order: indices as int32, depths, weights,
        multipliers, and annual AEPs as finite float64, and strings as object
        arrays. Every ``event_id`` must equal the canonical identifier of its
        row, every ``design`` must be one of ``MANIFEST_DESIGNS``, every
        ``storm_date`` must be ``YYYY-MM-DDTHH:MM:SS``, weights must be
        non-negative, and the ``catalog_fingerprint`` column must hold one
        fingerprint.

    Returns
    -------
    pyarrow.Table
        The table with schema ``MANIFEST_SCHEMA``.

    Raises
    ------
    ValueError
        If a name is missing, unexpected, or out of order, a column has the
        wrong dtype or dimensions, a value violates the contract, or an
        ``event_id`` does not match its row; the message names the problem.
    """
    expected = MANIFEST_SCHEMA.names
    names = list(columns)
    if names != expected:
        missing = [name for name in expected if name not in columns]
        unexpected = [name for name in names if name not in expected]
        raise ValueError(f"Manifest columns must be exactly {expected} in that order; "
                         f"missing {missing}, unexpected {unexpected}.")
    arrays: dict[str, np.ndarray] = {}
    length: int | None = None
    for field in MANIFEST_SCHEMA:
        values = np.asarray(columns[field.name])
        if values.ndim != 1 or values.dtype != _NUMPY_TYPES[field.name]:
            raise ValueError(f"Column {field.name!r} must be a one-dimensional {_NUMPY_TYPES[field.name]} "
                             f"array; got {values.dtype} with shape {values.shape}.")
        if pa.types.is_floating(field.type) and not np.isfinite(values).all():
            raise ValueError(f"Column {field.name!r} must hold finite values; it holds a NaN or an "
                             "infinite value.")
        if length is None:
            length = len(values)
        elif len(values) != length:
            raise ValueError(f"Column {field.name!r} has {len(values)} rows; the first column has {length}.")
        arrays[field.name] = values
    if not length:
        raise ValueError("An event manifest needs at least one row.")
    fingerprints = set(arrays["catalog_fingerprint"].tolist())
    if len(fingerprints) != 1:
        raise ValueError(f"An event manifest names one catalog; it holds {len(fingerprints)} fingerprints.")
    designs = set(arrays["design"].tolist())
    unknown = designs.difference(MANIFEST_DESIGNS)
    if unknown:
        raise ValueError(f"Unknown designs {sorted(unknown)}; a design is one of {MANIFEST_DESIGNS}.")
    if np.any(arrays["weight"] < 0.0):
        raise ValueError("Event weights must be non-negative.")
    bad_dates = [value for value in arrays["storm_date"].tolist() if not _STORM_DATE.match(value)]
    if bad_dates:
        raise ValueError(f"storm_date must be YYYY-MM-DDTHH:MM:SS; got {bad_dates[0]!r}.")
    expected_ids = event_ids(next(iter(fingerprints)), arrays["storm_index"],
                             arrays["placement_index"], arrays["multiplier"])
    mismatched = np.nonzero(arrays["event_id"] != expected_ids)[0]
    if mismatched.size:
        row = int(mismatched[0])
        raise ValueError(f"event_id of row {row} does not match its storm, placement, and multiplier.")
    return pa.Table.from_arrays(
        [pa.array(arrays[field.name], type=field.type) for field in MANIFEST_SCHEMA],
        schema=MANIFEST_SCHEMA)


def _checked_metadata(metadata: Mapping[str, Any]) -> dict[str, str | int]:
    """Return manifest metadata sorted by key after checking it against the contract."""
    document: dict[str, str | int] = {}
    for key, value in metadata.items():
        if not isinstance(key, str) or "\r" in key or "\n" in key:
            raise ValueError(f"Metadata keys must be single-line strings; got {key!r}.")
        if key in _FLOAT_METADATA:
            document[key] = repr(float(value))
        elif isinstance(value, (int, np.integer)) and not isinstance(value, (bool, np.bool_)):
            document[key] = int(value)
        elif isinstance(value, str) and "\r" not in value and "\n" not in value:
            document[key] = value
        else:
            raise ValueError(f"Metadata {key} must be a single-line string or an integer; got {value!r}.")
    missing = [key for key in _METADATA_FIELDS if key not in document]
    if missing:
        raise ValueError(f"Manifest metadata lacks {missing}.")
    if document["contract"] != MANIFEST_CONTRACT or document["version"] != MANIFEST_CONTRACT_VERSION:
        raise ValueError(f"Manifest metadata must name contract {MANIFEST_CONTRACT!r} version "
                         f"{MANIFEST_CONTRACT_VERSION!r}; got contract {document['contract']!r} "
                         f"version {document['version']!r}.")
    if document["normalization"] not in MANIFEST_NORMALIZATIONS:
        raise ValueError(f"Metadata normalization must be one of {MANIFEST_NORMALIZATIONS}; "
                         f"got {document['normalization']!r}.")
    for key in _FLOAT_METADATA:
        parsed = float(str(document[key]))
        if not np.isfinite(parsed) or parsed < 0.0:
            raise ValueError(f"Metadata {key} must be a finite non-negative number; got {document[key]!r}.")
    return dict(sorted(document.items()))


def write_event_manifest(stem: str | os.PathLike[str], table: pa.Table,
                         metadata: Mapping[str, Any]) -> tuple[Path, Path]:
    """Write an event manifest as Parquet and as its CSV twin.

    The Parquet file stores the metadata as JSON with sorted keys under the
    key-value entry ``stochastics``; the CSV twin starts with one
    ``# key: value`` line per metadata entry in sorted key order, then the
    header and the rows with LF line endings, floats as their shortest
    round-trip decimals. Each file is published atomically from a writer-unique
    partial; the pair is not a transaction and simultaneous writers may leave
    a Parquet file and CSV twin from different writers.

    Parameters
    ----------
    stem : str or os.PathLike
        Output stem; the files are ``<stem>.events.parquet`` and
        ``<stem>.events.csv``.
    table : pyarrow.Table
        Manifest table from ``manifest_table``.
    metadata : collections.abc.Mapping
        The contract metadata: ``contract``, ``version``, ``lambda_basin``,
        ``basin_hit_probability``, ``depth_unit``, ``normalization``,
        ``generator``, and ``generator_version``. The two rates may be floats
        and are stored as their ``repr``.

    Returns
    -------
    parquet_path : pathlib.Path
        Path of the Parquet file written.
    csv_path : pathlib.Path
        Path of the CSV twin written.

    Raises
    ------
    ValueError
        If the table does not carry the manifest schema or the metadata
        violates the contract.
    """
    if not isinstance(table, pa.Table) or not table.schema.equals(MANIFEST_SCHEMA):
        raise ValueError("The table does not have the manifest schema; build it with manifest_table.")
    if table.num_rows == 0:
        raise ValueError("An event manifest needs at least one row.")
    checked = table.replace_schema_metadata(None).combine_chunks()
    if any(column.null_count for column in checked.columns):
        raise ValueError("Manifest columns must not hold nulls.")
    document = _checked_metadata(metadata)
    base = Path(stem)
    parquet_path = base.with_name(base.name + ".events.parquet")
    csv_path = base.with_name(base.name + ".events.csv")

    annotated = checked.replace_schema_metadata(
        {_METADATA_KEY: json.dumps(document, sort_keys=True, ensure_ascii=False)})
    with reserved_partial(parquet_path) as temporary:
        pq.write_table(annotated, str(temporary), version="2.6", compression="zstd", use_dictionary=False,
                       write_statistics=True)
        with open(temporary, "r+b") as handle:
            os.fsync(handle.fileno())
    replace_with_retry(temporary, parquet_path)

    columns = [checked.column(name).to_numpy(zero_copy_only=False) for name in MANIFEST_SCHEMA.names]
    with reserved_partial(csv_path) as temporary:
        with open(temporary, "w", encoding="utf-8", newline="\n") as handle:
            for key, value in document.items():
                handle.write(f"# {key}: {value}\n")
            handle.write(",".join(MANIFEST_SCHEMA.names) + "\n")
            for start in range(0, checked.num_rows, _CSV_BATCH_ROWS):
                stop = min(start + _CSV_BATCH_ROWS, checked.num_rows)
                cells: list[list[str]] = []
                for field, values in zip(MANIFEST_SCHEMA, columns):
                    part = values[start:stop]
                    if pa.types.is_floating(field.type):
                        cells.append([repr(value) for value in part.tolist()])
                    else:
                        cells.append([str(value) for value in part.tolist()])
                handle.write("".join(",".join(row) + "\n" for row in zip(*cells)))
            handle.flush()
            os.fsync(handle.fileno())
    replace_with_retry(temporary, csv_path)
    return parquet_path, csv_path


def read_event_manifest(parquet_path: str | os.PathLike[str]) -> tuple[dict[str, np.ndarray],
                                                                       dict[str, Any]]:
    """Read an event manifest and its metadata from Parquet.

    Parameters
    ----------
    parquet_path : str or os.PathLike
        Path of the ``.events.parquet`` file.

    Returns
    -------
    columns : dict
        Column name to NumPy array in contract order: indices as int32,
        floating columns as float64, and string columns as object arrays.
    metadata : dict
        The metadata entries; ``lambda_basin`` and ``basin_hit_probability``
        are parsed back to float.

    Raises
    ------
    ValueError
        If the file carries no manifest metadata, names another contract or
        major version, or lacks a contract column.
    """
    path = Path(parquet_path)
    table = pq.read_table(str(path))
    raw = table.schema.metadata
    if not raw or (raw or {}).get(_METADATA_KEY.encode("utf-8")) is None:
        raise ValueError(f"{path} carries no {_METADATA_KEY} metadata.")
    try:
        document = json.loads((raw or {}).get(_METADATA_KEY.encode("utf-8")).decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ValueError(f"{path} has malformed {_METADATA_KEY} metadata: {error}") from error
    named = document.get("contract")
    if named != MANIFEST_CONTRACT:
        raise ValueError(f"{path} does not follow contract {MANIFEST_CONTRACT!r}; its metadata "
                         f"names {named!r}.")
    version = str(document.get("version", ""))
    if not version.startswith("1."):
        raise ValueError(f"{path} names version {version!r}; this reader accepts major version 1.")
    missing = [name for name in MANIFEST_SCHEMA.names if name not in table.column_names]
    if missing:
        raise ValueError(f"{path} lacks manifest columns {missing}.")
    columns = {name: table.column(name).to_numpy(zero_copy_only=False) for name in MANIFEST_SCHEMA.names}
    metadata: dict[str, Any] = dict(document)
    for key in _FLOAT_METADATA:
        if key in metadata:
            metadata[key] = float(metadata[key])
    return columns, metadata
