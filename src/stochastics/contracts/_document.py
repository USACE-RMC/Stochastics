"""Shared machinery of the standalone interchange documents: manifests, fingerprints and one-table directories.

A standalone table document is a directory holding a canonical-JSON manifest and one Parquet member, written
like a recipe's members (contracts Section 30.1): the member first, atomically, with the recipe's fixed writer
options and no time stamp, and the manifest last, so a directory holding its manifest is complete. The manifest
records the member's byte SHA-256 and its canonical content SHA-256 (contracts Section 30.7), and a document
fingerprint over its decision fields; the reader checks all three, the contract and the major version.

The fingerprint covers the producer's ``name`` only. Every other producer field (a version, a build SHA-256) is
free provenance, written in the manifest but left out of the fingerprint like the file records, so equal content
from two builds of one producer has one fingerprint.
"""

from __future__ import annotations

import json
import os
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

import numpy as np

from stochastics.gridded._files import is_sha256, sha256_file, write_atomically
from stochastics.identity import canonical_json_bytes, sha256_hex
from stochastics.recipe import MemberRecord, RecipeValidationError

__all__: list[str] = []

CONTRACT_VERSION = "1.0"
"""The version every standalone contract of this package writes; readers accept major version 1."""

MAJOR = CONTRACT_VERSION.split(".")[0]


def fail(code: str, message: str) -> None:
    """Raise the contract error for one violated rule.

    Parameters
    ----------
    code : str
        The stable rule name.
    message : str
        The description naming the offending field, row or value.

    Raises
    ------
    RecipeValidationError
        Always.
    """
    raise RecipeValidationError(code, message)


def check_contract(document: Mapping[str, Any], contract: str) -> None:
    """Refuse a manifest of another contract or major version.

    Parameters
    ----------
    document : collections.abc.Mapping
        The parsed manifest.
    contract : str
        The expected contract identifier.

    Raises
    ------
    RecipeValidationError
        With code ``contract``.
    """
    if document.get("contract") != contract:
        fail("contract", f"The manifest names contract {document.get('contract')!r}; expected {contract!r}.")
    if str(document.get("version", "")).split(".")[0] != MAJOR:
        fail("contract", f"The manifest names version {document.get('version')!r}; this reader accepts major "
                         f"version {MAJOR} of {contract}.")


def json_value(value: Any, name: str) -> Any:
    """Return a canonical-JSON round trip of a value, so a stored document never aliases a caller's object.

    Parameters
    ----------
    value : object
        A JSON-compatible value.
    name : str
        The field name, for messages.

    Returns
    -------
    object
        The value after the round trip.

    Raises
    ------
    RecipeValidationError
        With code ``manifest`` when the value is not canonical-JSON compatible.
    """
    try:
        return json.loads(canonical_json_bytes(value).decode("utf-8"))
    except (TypeError, ValueError) as error:
        raise RecipeValidationError("manifest", f"{name} is not canonical-JSON compatible: {error}") from error


def producer_document(producer: Any) -> dict[str, Any]:
    """Return a validated producer object: a JSON object whose ``name`` is a non-empty string.

    Only ``name`` enters the document fingerprint; any other field is the producer's provenance.

    Parameters
    ----------
    producer : collections.abc.Mapping
        The producer description, for example ``{"name": "my-model.export_forcing_units",
        "package_sha256": "..."}``.

    Returns
    -------
    dict
        The canonical-JSON round trip of the object.

    Raises
    ------
    RecipeValidationError
        With code ``manifest`` when the producer is not such an object.
    """
    if not isinstance(producer, Mapping):
        fail("manifest", f"producer must be a JSON object with a non-empty name; got {producer!r}.")
    document = json_value(dict(producer), "producer")
    if not isinstance(document.get("name"), str) or not document["name"].strip():
        fail("manifest", "producer.name must be a non-empty string.")
    return document


def check_sha256(value: Any, name: str, code: str = "manifest") -> str:
    """Return a 64-character lower-case hexadecimal digest, or refuse it.

    Parameters
    ----------
    value : object
        The candidate digest.
    name : str
        The field name, for messages.
    code : str, optional
        The error code (default ``manifest``).

    Returns
    -------
    str
        The digest.

    Raises
    ------
    RecipeValidationError
        If the value is not such a digest.
    """
    if not is_sha256(value):
        fail(code, f"{name} must be 64 lower-case hexadecimal characters; got {value!r}.")
    return value


FINGERPRINTED_PRODUCER_FIELDS = ("name",)
"""The producer fields a document fingerprint covers; every other producer field is provenance."""


def fingerprinted_fields(decision: Mapping[str, Any]) -> dict[str, Any]:
    """Return the fields a document fingerprint covers: the decision fields with the producer reduced to its name.

    Parameters
    ----------
    decision : collections.abc.Mapping
        The manifest without its file records and its fingerprint.

    Returns
    -------
    dict
        A copy of the decision fields whose ``producer`` (when it is a JSON object) keeps only the fields named in
        ``FINGERPRINTED_PRODUCER_FIELDS``.
    """
    covered = dict(decision)
    producer = covered.get("producer")
    if isinstance(producer, Mapping):
        covered["producer"] = {key: producer[key] for key in FINGERPRINTED_PRODUCER_FIELDS if key in producer}
    return covered


def fingerprint(decision: Mapping[str, Any]) -> str:
    """Return the SHA-256 of the canonical JSON of a manifest's fingerprinted decision fields.

    Parameters
    ----------
    decision : collections.abc.Mapping
        The manifest without its file records and its fingerprint.

    Returns
    -------
    str
        The lower-hex SHA-256 over ``fingerprinted_fields(decision)``: the producer's provenance fields are left
        out, so documents that differ only in them share one fingerprint.
    """
    return sha256_hex(canonical_json_bytes(fingerprinted_fields(decision)))


def require(document: Mapping[str, Any], *names: str) -> None:
    """Refuse a manifest that lacks a required field.

    Parameters
    ----------
    document : collections.abc.Mapping
        The parsed manifest.
    *names : str
        The required field names.

    Raises
    ------
    RecipeValidationError
        With code ``manifest``.
    """
    missing = [name for name in names if name not in document]
    if missing:
        fail("manifest", f"The manifest lacks {', '.join(repr(m) for m in missing)}.")


def read_json(path: Path) -> dict[str, Any]:
    """Read a canonical-JSON manifest file.

    Parameters
    ----------
    path : pathlib.Path
        The manifest file.

    Returns
    -------
    dict
        The parsed object.

    Raises
    ------
    RecipeValidationError
        With code ``member-missing`` when the file is absent, ``manifest`` when it is not a JSON object.
    """
    if not path.is_file():
        fail("member-missing", f"{path.parent} holds no {path.name}.")
    try:
        document = json.loads(path.read_bytes().decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise RecipeValidationError("manifest", f"{path} is not JSON: {error}") from error
    if not isinstance(document, dict):
        fail("manifest", f"{path} does not hold a JSON object.")
    return document


def prepare_directory(directory: str | os.PathLike[str]) -> Path:
    """Return a new or empty directory for a document, creating it.

    Parameters
    ----------
    directory : str or os.PathLike
        The destination.

    Returns
    -------
    pathlib.Path
        The directory.

    Raises
    ------
    FileExistsError
        If the directory exists and is not empty.
    """
    folder = Path(directory)
    if folder.exists() and any(folder.iterdir()):
        raise FileExistsError(f"Document directory is not empty: {folder}")
    folder.mkdir(parents=True, exist_ok=True)
    return folder


def _member_metadata(contract: str, document_fingerprint: str, member: str) -> dict[str, str]:
    """Return the key-value metadata of a standalone document's Parquet member."""
    return {"contract": contract, "version": CONTRACT_VERSION, "document_fingerprint": document_fingerprint,
            "member": member}


def write_table_document(directory: str | os.PathLike[str], *, contract: str, manifest_file: str, member: str,
                         member_file: str, table: Any, decision: Mapping[str, Any]) -> dict[str, Any]:
    """Write a one-table document: the Parquet member first, then the manifest.

    Parameters
    ----------
    directory : str or os.PathLike
        A new or empty directory.
    contract : str
        The contract identifier.
    manifest_file : str
        The manifest's file name.
    member : str
        The member name (``units``, ``patterns`` or ``slots``).
    member_file : str
        The member's file name.
    table : object
        The recipe table to store.
    decision : collections.abc.Mapping
        The manifest's decision fields.

    Returns
    -------
    dict
        The manifest as written.

    Raises
    ------
    FileExistsError
        If the directory exists and is not empty.
    """
    from stochastics.recipe.parquet import arrow_table, write_parquet

    folder = prepare_directory(directory)
    document_fingerprint = fingerprint(decision)
    digest = write_parquet(folder / member_file,
                           arrow_table(table, _member_metadata(contract, document_fingerprint, member)))
    record = MemberRecord(file=member_file, rows=table.rows, content_sha256=table.content_sha256, sha256=digest)
    manifest = dict(decision)
    manifest["members"] = {member: record.to_document()}
    manifest["document_fingerprint"] = document_fingerprint
    write_atomically(folder / manifest_file, canonical_json_bytes(manifest))
    return manifest


def read_table_document(directory: str | os.PathLike[str], *, contract: str, manifest_file: str, member: str,
                        table_class: type, build: Callable[[dict[str, Any], Any], Any]) -> Any:
    """Read and check a one-table document.

    Parameters
    ----------
    directory : str or os.PathLike
        A directory the document's writer produced.
    contract : str
        The expected contract identifier.
    manifest_file : str
        The manifest's file name.
    member : str
        The member name.
    table_class : type
        The recipe table class of the member.
    build : callable
        ``build(manifest, table)`` returns the document object; its ``fingerprint`` is checked.

    Returns
    -------
    object
        The document.

    Raises
    ------
    RecipeValidationError
        If the manifest or member is missing (``member-missing``), malformed (``manifest``), names another contract
        or major version (``contract``), was tampered with (``member-digest``, ``member-metadata``,
        ``fingerprint``), or the content breaks a rule of the table or the document.
    """
    import pyarrow.parquet as pq

    from stochastics.recipe.parquet import columns_from_arrow

    folder = Path(directory)
    document = read_json(folder / manifest_file)
    check_contract(document, contract)
    require(document, "members", "document_fingerprint")
    recorded = check_sha256(document["document_fingerprint"], "document_fingerprint")
    members = document["members"]
    if not isinstance(members, Mapping) or not isinstance(members.get(member), Mapping):
        fail("member-missing", f"The manifest records no {member} member.")
    entry = members[member]
    require(entry, "file", "rows", "content_sha256", "sha256")
    if not isinstance(entry["file"], str) or "/" in entry["file"] or "\\" in entry["file"]:
        fail("manifest", f"The {member} member's file name must be a plain file name; got {entry['file']!r}.")
    path = folder / entry["file"]
    if not path.is_file():
        fail("member-missing", f"The document member {entry['file']} is missing.")
    if sha256_file(path) != entry["sha256"]:
        fail("member-digest", f"{path.name} does not match the SHA-256 the manifest records.")
    data = pq.read_table(str(path))
    metadata = {k.decode(): v.decode() for k, v in (data.schema.metadata or {}).items()
                if not k.startswith(b"ARROW:")}
    if metadata.get("contract") != contract or metadata.get("version", "").split(".")[0] != MAJOR:
        fail("contract", f"{path.name} does not carry contract {contract} major version {MAJOR}.")
    table = table_class(columns_from_arrow(data, table_class.FIXED + table_class.OPTIONAL, table_class.PREFIXES,
                                           member))
    if table.content_sha256 != entry["content_sha256"] or table.rows != entry["rows"]:
        fail("member-digest", f"{path.name} does not match the content SHA-256 and row count the manifest records.")
    result = build(document, table)
    if result.fingerprint != recorded:
        fail("fingerprint", "The recorded document_fingerprint does not match the manifest's decision fields.")
    if metadata.get("document_fingerprint") != recorded or metadata.get("member") != member:
        fail("member-metadata", f"{path.name} names another document or member.")
    return result


def bits_equal(first: np.ndarray, second: np.ndarray) -> bool:
    """Return whether two float64 arrays hold identical IEEE-754 bit patterns.

    Parameters
    ----------
    first, second : numpy.ndarray
        Float64 arrays.

    Returns
    -------
    bool
        True when shapes and bits agree.
    """
    a = np.ascontiguousarray(first, dtype="<f8")
    b = np.ascontiguousarray(second, dtype="<f8")
    return a.shape == b.shape and np.array_equal(a.view("<u8"), b.view("<u8"))
