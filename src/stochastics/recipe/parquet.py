"""Write and read recipes as a directory: ``recipe.json`` and its Parquet members, byte-deterministic.

A written recipe is a directory holding the canonical-JSON manifest ``recipe.json`` and one Parquet file per
member: ``events-<chunk>.parquet`` (five-digit chunk numbers), ``realizations.parquet``, ``strata.parquet``,
``chains.parquet``, ``patterns.parquet``, ``units.parquet`` and ``slots.parquet``, plus, per copula-linked
secondary, its own pattern summaries ``secondary-patterns-<64 hexadecimal characters>-<occurrence>.parquet``
(member ``secondary_patterns:<token>``; written only when the recipe stores them). Every Parquet file carries the
key-value metadata ``contract``, ``version``, ``recipe_fingerprint``, ``member`` and ``chunk`` (the chunk number,
``-1`` for the side tables) and no time stamp, so rewriting a recipe reproduces its files byte for byte with the
same pyarrow version. The manifest records each file's byte SHA-256 and its canonical content SHA-256, which does
not depend on the Parquet writer; the reader checks both, the contract, the major version and the fingerprint,
and drops columns it does not know (contracts Section 0).
"""

from __future__ import annotations

import json
import os
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from stochastics.gridded._files import replace_with_retry, reserved_partial, sha256_file, write_atomically
from stochastics.recipe._columns import ColumnSpec, TableError
from stochastics.recipe.model import (
    SECONDARY_TOKEN_PATTERN,
    ChainTable,
    ChunkRecord,
    ForcingUnitTable,
    MemberRecord,
    PatternSummaryTable,
    RandomSlotTable,
    RealizationTable,
    Recipe,
    RecipeChunk,
    RecipeManifest,
    StrataTable,
    _resolve_spec,
    _Table,
)
from stochastics.recipe.schema import RECIPE_CONTRACT, RECIPE_VERSION

__all__ = [
    "MANIFEST_FILE",
    "MEMBER_FILES",
    "SECONDARY_PATTERN_MEMBER_PREFIX",
    "arrow_table",
    "chunk_file_name",
    "columns_from_arrow",
    "from_record_batch",
    "read_recipe",
    "secondary_pattern_file_name",
    "to_record_batch",
    "write_parquet",
    "write_recipe",
]

MANIFEST_FILE = "recipe.json"
"""The manifest's file name inside a recipe directory."""

MEMBER_FILES: dict[str, str] = {"realizations": "realizations.parquet", "strata": "strata.parquet",
                                "chains": "chains.parquet", "patterns": "patterns.parquet",
                                "units": "units.parquet", "slots": "slots.parquet"}
"""The side-table members and their file names."""

SECONDARY_PATTERN_MEMBER_PREFIX = "secondary_patterns:"
"""The member name of a secondary's pattern summaries is this prefix followed by the secondary's content token."""

_MEMBER_CLASSES: dict[str, type[_Table]] = {"realizations": RealizationTable, "strata": StrataTable,
                                            "chains": ChainTable, "patterns": PatternSummaryTable,
                                            "units": ForcingUnitTable, "slots": RandomSlotTable}

_ARROW_TYPES: dict[str, pa.DataType] = {
    "int8": pa.int8(), "int32": pa.int32(), "int64": pa.int64(), "float64": pa.float64(),
    "string": pa.string(), "string?": pa.string(), "binary?": pa.binary(),
    "float64x12": pa.list_(pa.float64(), 12), "boolx12": pa.list_(pa.bool_(), 12),
    "list<int32>": pa.list_(pa.int32()), "list<float64>": pa.list_(pa.float64()),
}
"""The Arrow type of each column kind."""

_WRITE_OPTIONS: dict[str, Any] = {"version": "2.6", "compression": "zstd", "use_dictionary": False,
                                  "write_statistics": True}
"""The fixed Parquet writer options; the contract's files are written with exactly these."""


def chunk_file_name(number: int) -> str:
    """Return the file name of an event chunk.

    Parameters
    ----------
    number : int
        The chunk number, from 0.

    Returns
    -------
    str
        ``events-<number>.parquet`` with a five-digit zero-padded number.
    """
    return f"events-{number:05d}.parquet"


def secondary_pattern_file_name(token: str) -> str:
    """Return the file name of a secondary's pattern summaries.

    Parameters
    ----------
    token : str
        The secondary's content token ``{64 lower-case hexadecimal characters}#{occurrence}``.

    Returns
    -------
    str
        ``secondary-patterns-<64 hexadecimal characters>-<occurrence>.parquet``: the token with ``#`` written as
        ``-``, which every file system accepts and which no two tokens share.

    Raises
    ------
    ValueError
        If ``token`` is not a content token.
    """
    if not isinstance(token, str) or not SECONDARY_TOKEN_PATTERN.match(token):
        raise ValueError(f"token must be a content token '<64 lower-case hexadecimal characters>#<occurrence>'; "
                         f"got {token!r}.")
    return f"secondary-patterns-{token.replace('#', '-')}.parquet"


def _arrow_array(kind: str, values: np.ndarray) -> pa.Array:
    """Return the Arrow array of one coerced column."""
    arrow_type = _ARROW_TYPES[kind]
    if kind in ("float64x12", "boolx12"):
        flat = pa.array(np.ascontiguousarray(values).reshape(-1), type=arrow_type.value_type)
        return pa.FixedSizeListArray.from_arrays(flat, 12)
    if kind in ("list<int32>", "list<float64>"):
        lengths = np.array([len(row) for row in values], dtype=np.int64)
        offsets = np.concatenate([[0], np.cumsum(lengths)]).astype(np.int32)
        flat = np.concatenate(list(values)) if len(values) else np.zeros(0)
        return pa.ListArray.from_arrays(pa.array(offsets, type=pa.int32()),
                                        pa.array(np.asarray(flat, dtype=arrow_type.value_type.to_pandas_dtype()),
                                                 type=arrow_type.value_type))
    if kind in ("string", "string?", "binary?"):
        return pa.array(values.tolist(), type=arrow_type)
    return pa.array(values, type=arrow_type)


def arrow_table(table: _Table, metadata: Mapping[str, str] | None = None) -> pa.Table:
    """Return the Arrow table of a recipe or response table, columns in canonical order.

    Parameters
    ----------
    table : object
        A table of ``stochastics.recipe`` or ``stochastics.responses``.
    metadata : collections.abc.Mapping, optional
        Key-value metadata to attach, as strings.

    Returns
    -------
    pyarrow.Table
        The table; only nullable kinds have nullable fields.
    """
    fields, arrays = [], []
    for name in table.names:
        kind = table.kinds[name]
        fields.append(pa.field(name, _ARROW_TYPES[kind], nullable=kind.endswith("?")))
        arrays.append(_arrow_array(kind, table.columns[name]))
    schema = pa.schema(fields, metadata={k.encode(): v.encode() for k, v in (metadata or {}).items()})
    return pa.Table.from_arrays(arrays, schema=schema)


def to_record_batch(table: _Table) -> pa.RecordBatch:
    """Return one ``pyarrow.RecordBatch`` holding a table (zero-copy for the numeric columns).

    Parameters
    ----------
    table : object
        A table of ``stochastics.recipe`` or ``stochastics.responses``.

    Returns
    -------
    pyarrow.RecordBatch
        The batch.
    """
    return arrow_table(table).combine_chunks().to_batches()[0] if table.rows else pa.RecordBatch.from_pylist(
        [], schema=arrow_table(table).schema)


def columns_from_arrow(data: pa.Table | pa.RecordBatch, fixed: tuple[ColumnSpec, ...],
                       prefixes: tuple[ColumnSpec, ...], member: str) -> dict[str, Any]:
    """Return NumPy columns from Arrow data, dropping unknown columns and checking known ones' types.

    Parameters
    ----------
    data : pyarrow.Table or pyarrow.RecordBatch
        The Arrow data.
    fixed : tuple of ColumnSpec
        The fixed columns of the member's schema.
    prefixes : tuple of ColumnSpec
        The column families of the member's schema.
    member : str
        The member name, for messages.

    Returns
    -------
    dict
        Column name to NumPy array (object arrays for strings and lists, ``(n, 12)`` arrays for the fixed-width
        kinds).

    Raises
    ------
    RecipeValidationError
        If a known column has another Arrow type (code ``parquet-type``).
    """
    lookup = {spec.name: spec for spec in fixed}
    columns: dict[str, Any] = {}
    for index, name in enumerate(data.schema.names):
        spec = _resolve_spec(name, lookup, prefixes)
        if spec is None:
            continue
        column = data.column(index)
        if isinstance(column, pa.ChunkedArray):
            column = column.combine_chunks()
        expected = _ARROW_TYPES[spec.kind]
        if not column.type.equals(expected):
            raise TableError("parquet-type", f"Column {name!r} of the {member} member has Arrow type {column.type}; "
                                             f"expected {expected}.")
        if spec.kind in ("float64x12", "boolx12"):
            columns[name] = column.flatten().to_numpy(zero_copy_only=False).reshape(-1, 12)
        elif spec.kind in ("list<int32>", "list<float64>"):
            offsets = column.offsets.to_numpy()
            values = column.flatten().to_numpy(zero_copy_only=False)
            columns[name] = [values[offsets[i]:offsets[i + 1]] for i in range(len(column))]
        elif spec.kind in ("string", "string?", "binary?"):
            columns[name] = np.array(column.to_pylist(), dtype=object)
        else:
            if column.null_count:
                raise TableError("parquet-type", f"Column {name!r} of the {member} member holds nulls.")
            columns[name] = column.to_numpy(zero_copy_only=False)
    return columns


def from_record_batch(batch: pa.RecordBatch | pa.Table) -> RecipeChunk:
    """Return the event chunk held by Arrow data, dropping unknown columns.

    Parameters
    ----------
    batch : pyarrow.RecordBatch or pyarrow.Table
        Event rows.

    Returns
    -------
    RecipeChunk
        The validated chunk.
    """
    return RecipeChunk(columns_from_arrow(batch, RecipeChunk.FIXED + RecipeChunk.OPTIONAL, RecipeChunk.PREFIXES,
                                          "events"))


def write_parquet(path: Path, table: pa.Table) -> str:
    """Write an Arrow table atomically with the contract's fixed writer options and return the file SHA-256.

    Parameters
    ----------
    path : pathlib.Path
        The destination.
    table : pyarrow.Table
        The table with its key-value metadata.

    Returns
    -------
    str
        The SHA-256 of the written bytes.
    """
    with reserved_partial(path) as temporary:
        pq.write_table(table, str(temporary), **_WRITE_OPTIONS)
        with open(temporary, "r+b") as handle:
            os.fsync(handle.fileno())
        replace_with_retry(temporary, path)
    return sha256_file(path)


def _file_metadata(fingerprint: str, member: str, chunk: int) -> dict[str, str]:
    """Return the key-value metadata of one recipe Parquet file."""
    return {"contract": RECIPE_CONTRACT, "version": RECIPE_VERSION, "recipe_fingerprint": fingerprint,
            "member": member, "chunk": str(chunk)}


def write_recipe(directory: str | os.PathLike[str], recipe: Recipe) -> RecipeManifest:
    """Write a recipe into a new or empty directory.

    The members are written first and the manifest last, so a directory holding ``recipe.json`` is complete.

    Parameters
    ----------
    directory : str or os.PathLike
        A new or empty directory.
    recipe : Recipe
        The recipe.

    Returns
    -------
    RecipeManifest
        The manifest as written, with ``chunks`` and ``members`` filled.

    Raises
    ------
    FileExistsError
        If the directory exists and is not empty.
    """
    folder = Path(directory)
    if folder.exists() and any(folder.iterdir()):
        raise FileExistsError(f"Recipe directory is not empty: {folder}")
    folder.mkdir(parents=True, exist_ok=True)
    fingerprint = recipe.fingerprint
    chunk_records = []
    for number, chunk in enumerate(recipe.chunks):
        name = chunk_file_name(number)
        digest = write_parquet(folder / name, arrow_table(chunk, _file_metadata(fingerprint, "events", number)))
        first, last = chunk.realization_range
        chunk_records.append(ChunkRecord(file=name, rows=chunk.rows, realization_first=first, realization_last=last,
                                         content_sha256=chunk.content_sha256, sha256=digest))
    member_records = {}
    for member, file_name in MEMBER_FILES.items():
        table = getattr(recipe, member)
        digest = write_parquet(folder / file_name, arrow_table(table, _file_metadata(fingerprint, member, -1)))
        member_records[member] = MemberRecord(file=file_name, rows=table.rows, content_sha256=table.content_sha256,
                                              sha256=digest)
    for token, table in recipe.secondary_patterns.items():
        member, file_name = SECONDARY_PATTERN_MEMBER_PREFIX + token, secondary_pattern_file_name(token)
        digest = write_parquet(folder / file_name, arrow_table(table, _file_metadata(fingerprint, member, -1)))
        member_records[member] = MemberRecord(file=file_name, rows=table.rows, content_sha256=table.content_sha256,
                                              sha256=digest)
    manifest = recipe.manifest.with_files(chunk_records, member_records)
    write_atomically(folder / MANIFEST_FILE, manifest.to_json_bytes())
    return manifest


def _read_member(path: Path, cls: type[_Table], member: str, fingerprint: str, sha256: str,
                 content_sha256: str, chunk: int) -> _Table:
    """Read and check one Parquet member."""
    if not path.is_file():
        raise TableError("member-missing", f"The recipe member {path.name} is missing.")
    if sha256_file(path) != sha256:
        raise TableError("member-digest", f"{path.name} does not match the SHA-256 the manifest records.")
    table = pq.read_table(str(path))
    raw = table.schema.metadata or {}
    document = {k.decode(): v.decode() for k, v in raw.items() if not k.startswith(b"ARROW:")}
    if document.get("contract") != RECIPE_CONTRACT or document.get("version", "").split(".")[0] != \
            RECIPE_VERSION.split(".")[0]:
        raise TableError("contract", f"{path.name} does not carry contract {RECIPE_CONTRACT} major version "
                                     f"{RECIPE_VERSION.split('.')[0]}.")
    if document.get("recipe_fingerprint") != fingerprint or document.get("member") != member \
            or document.get("chunk") != str(chunk):
        raise TableError("member-metadata", f"{path.name} names another recipe, member or chunk.")
    result = cls(columns_from_arrow(table, cls.FIXED + cls.OPTIONAL, cls.PREFIXES, member))
    if result.content_sha256 != content_sha256:
        raise TableError("member-digest", f"{path.name} does not match the content SHA-256 the manifest records.")
    return result


def read_recipe(directory: str | os.PathLike[str], *, events: bool = True) -> Recipe:
    """Read a recipe directory, checking every digest and the fingerprint.

    Parameters
    ----------
    directory : str or os.PathLike
        A directory written by ``write_recipe``.
    events : bool, default True
        Read the event chunks. Without them the result holds the manifest and every side table and no event rows
        (a declared recipe): what a cloud-compute event job reads beside its slice (``stochastics.recipe.slices``).

    Returns
    -------
    Recipe
        The validated recipe; its manifest records the files read.

    Raises
    ------
    RecipeValidationError
        If the manifest or a member is missing, names another contract or major version, does not match its
        recorded digests, or the recipe fails validation.
    """
    folder = Path(directory)
    path = folder / MANIFEST_FILE
    if not path.is_file():
        raise TableError("member-missing", f"{folder} holds no {MANIFEST_FILE}.")
    try:
        document = json.loads(path.read_bytes().decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise TableError("manifest", f"{path} is not JSON: {error}") from error
    manifest = RecipeManifest.from_document(document)
    fingerprint = manifest.fingerprint
    chunks = tuple(
        _read_member(folder / record.file, RecipeChunk, "events", fingerprint, record.sha256,
                     record.content_sha256, number)
        for number, record in enumerate(manifest.chunks) if events)
    tables: dict[str, _Table] = {}
    for member, cls in _MEMBER_CLASSES.items():
        record = manifest.members.get(member)
        if record is None:
            raise TableError("member-missing", f"The manifest records no {member} member.")
        tables[member] = _read_member(folder / record.file, cls, member, fingerprint, record.sha256,
                                      record.content_sha256, -1)
    secondary_patterns: dict[str, _Table] = {}
    for member, record in manifest.members.items():
        if not member.startswith(SECONDARY_PATTERN_MEMBER_PREFIX):
            continue
        token = member[len(SECONDARY_PATTERN_MEMBER_PREFIX):]
        try:
            expected = secondary_pattern_file_name(token)
        except ValueError as error:
            raise TableError("member-metadata", f"The manifest names a secondary pattern member for {token!r}, "
                                                f"which is not a content token.") from error
        if record.file != expected:
            raise TableError("member-metadata", f"The secondary pattern member of {token!r} must be the file "
                                                f"{expected}; the manifest names {record.file!r}.")
        secondary_patterns[token] = _read_member(folder / record.file, PatternSummaryTable, member, fingerprint,
                                                 record.sha256, record.content_sha256, -1)
    return Recipe(manifest=manifest, chunks=chunks, secondary_patterns=secondary_patterns,
                  **tables)  # type: ignore[arg-type]
