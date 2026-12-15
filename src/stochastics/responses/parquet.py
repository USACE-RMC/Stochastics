"""Write and read routed responses as Parquet, byte-deterministic, in one file or several chunks.

Each file carries the key-value metadata of ``ResponseMetadata.to_strings`` and no time stamp, with the same
fixed writer options as the recipe, so rewriting a response table reproduces its bytes with the same pyarrow
version. The reader accepts the long form and the wide twin (``value__<target>`` columns), drops unknown
columns, refuses another contract or major version, and concatenates chunks that share one metadata.
"""

from __future__ import annotations

import json
import os
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from stochastics.recipe._columns import TableError
from stochastics.recipe.parquet import arrow_table, columns_from_arrow, write_parquet
from stochastics.responses.model import (
    RESPONSES_CONTRACT,
    RESPONSES_VERSION,
    ResponseMetadata,
    ResponseTable,
    RoutedResponses,
)

__all__ = ["read_responses", "write_responses"]


def write_responses(path: str | os.PathLike[str], responses: RoutedResponses) -> str:
    """Write a response table (or one chunk of it) as Parquet, atomically.

    Parameters
    ----------
    path : str or os.PathLike
        The destination file, conventionally ``<name>.responses.parquet``.
    responses : RoutedResponses
        The responses.

    Returns
    -------
    str
        The SHA-256 of the written file.
    """
    return write_parquet(Path(path), arrow_table(responses.table, responses.metadata.to_strings()))


def _metadata(path: Path, raw: dict[bytes, bytes] | None) -> ResponseMetadata:
    """Parse and check one file's response metadata."""
    document = {k.decode(): v.decode() for k, v in (raw or {}).items() if not k.startswith(b"ARROW:")}
    if document.get("contract") != RESPONSES_CONTRACT:
        raise TableError("contract", f"{path.name} does not follow contract {RESPONSES_CONTRACT!r}; it names "
                                     f"{document.get('contract')!r}.")
    if document.get("version", "").split(".")[0] != RESPONSES_VERSION.split(".")[0]:
        raise TableError("contract", f"{path.name} names version {document.get('version')!r}; this reader accepts "
                                     f"major version {RESPONSES_VERSION.split('.')[0]}.")
    try:
        targets = json.loads(document["targets"])
        return ResponseMetadata(recipe_fingerprint=document["recipe_fingerprint"], model=document["model"],
                                model_identity=document["model_identity"], targets=targets,
                                generator=document["generator"], generator_version=document["generator_version"])
    except (KeyError, json.JSONDecodeError) as error:
        raise TableError("metadata", f"{path.name} carries incomplete response metadata: {error}") from error


def read_responses(paths: str | os.PathLike[str] | Sequence[str | os.PathLike[str]]) -> RoutedResponses:
    """Read a response table from one Parquet file or from chunks that share one metadata.

    Parameters
    ----------
    paths : str or os.PathLike or collections.abc.Sequence
        One file or the chunk files, in order.

    Returns
    -------
    RoutedResponses
        The long-form responses.

    Raises
    ------
    ResponsesValidationError
        If a file names another contract or major version, the chunks' metadata differ (code
        ``chunk-metadata``), or the rows violate the contract.
    """
    files = [Path(paths)] if isinstance(paths, (str, os.PathLike)) else [Path(p) for p in paths]
    if not files:
        raise TableError("member-missing", "No response files were given.")
    metadata: ResponseMetadata | None = None
    parts: list[RoutedResponses] = []
    for path in files:
        table = pq.read_table(str(path))
        current = _metadata(path, table.schema.metadata)
        if metadata is not None and current.to_strings() != metadata.to_strings():
            raise TableError("chunk-metadata", f"{path.name} carries metadata that differs from the first chunk's.")
        metadata = current
        if "target_id" in table.column_names:
            columns = columns_from_arrow(table, ResponseTable.FIXED, ResponseTable.PREFIXES, "responses")
            parts.append(RoutedResponses(current, ResponseTable(columns)))
        else:
            wide = {name: table.column(name).to_numpy() for name in table.column_names
                    if name in ("event_index", "realization_id", "status")
                    or name.startswith(("value__", "status__", "aux__"))}
            parts.append(RoutedResponses.from_wide(current, wide))
    assert metadata is not None
    names = parts[0].table.names
    if any(part.table.names != names for part in parts[1:]):
        raise TableError("chunk-columns", "Every response chunk carries the same columns.")
    merged = {name: np.concatenate([part.table[name] for part in parts]) for name in names}
    return RoutedResponses(metadata, ResponseTable(merged))
