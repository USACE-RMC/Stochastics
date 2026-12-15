"""Column kinds shared by the recipe and response tables: dtypes, coercion and the canonical content stream.

The tables of ``stochastics.recipe`` and ``stochastics.responses`` are structs of NumPy arrays. Each column
has a kind that fixes its NumPy dtype, its Arrow type and its canonical byte encoding, so a table's content
identity does not depend on the Parquet writer that stored it. This module holds that mapping and needs NumPy
only; the Arrow side lives in ``stochastics.recipe.parquet``.
"""

from __future__ import annotations

import struct
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np

from stochastics.identity import CanonicalStream

TABLE_STREAM_CONTEXT = "stochastics.recipe.table.v1"
"""Context string opening every table content stream; a new encoding takes a new context."""

KINDS = ("int8", "int32", "int64", "float64", "string", "string?", "binary?", "float64x12", "boolx12",
         "list<int32>", "list<float64>")
"""The column kinds. A trailing ``?`` marks a nullable kind (``None`` in an object array)."""

_SCALAR_DTYPES = {"int8": np.dtype("<i1"), "int32": np.dtype("<i4"), "int64": np.dtype("<i8"),
                  "float64": np.dtype("<f8")}
_INT32 = struct.Struct("<i")


class TableError(ValueError):
    """A table violates its contract; ``code`` names the rule, the message names the offending column or row.

    Parameters
    ----------
    code : str
        Stable short name of the violated rule, for example ``"column-dtype"``.
    message : str
        Human-readable description naming the offending column, row or value.
    """

    def __init__(self, code: str, message: str) -> None:
        super().__init__(f"[{code}] {message}")
        self.code = code


@dataclass(frozen=True)
class ColumnSpec:
    """One column of a table schema.

    Parameters
    ----------
    name : str
        Column name, or a prefix ending in ``__`` for a family of named columns.
    kind : str
        One of ``KINDS``.
    """

    name: str
    kind: str


def _object_array(values: object, name: str, nullable: bool, kind: str) -> np.ndarray:
    """Return a one-dimensional object array of ``str`` (or ``bytes``) values, ``None`` only where nullable."""
    array = np.asarray(values, dtype=object)
    if array.ndim != 1:
        raise TableError("column-shape", f"Column {name!r} must be one-dimensional; got shape {array.shape}.")
    wanted = bytes if kind == "binary?" else str
    out = np.empty(len(array), dtype=object)
    for index, value in enumerate(array.tolist()):
        if value is None:
            if not nullable:
                raise TableError("column-null", f"Column {name!r} holds a null at row {index}; it is not nullable.")
            out[index] = None
        elif isinstance(value, wanted):
            out[index] = value
        else:
            raise TableError("column-dtype", f"Column {name!r} must hold {wanted.__name__} values; row {index} "
                                             f"holds {type(value).__name__}.")
    return out


def coerce(values: object, spec: ColumnSpec, name: str | None = None) -> np.ndarray:
    """Return a column as the canonical NumPy array of its kind, refusing lossy conversions.

    Integer columns refuse non-integral floats and out-of-range values, so a value written is the value read.

    Parameters
    ----------
    values : object
        Array-like column values.
    spec : ColumnSpec
        The column's schema entry.
    name : str, optional
        The concrete column name (for prefixed families); defaults to ``spec.name``.

    Returns
    -------
    numpy.ndarray
        A read-only array: little-endian scalars, ``(n, 12)`` arrays for the fixed-width kinds, object arrays for
        strings and lists.

    Raises
    ------
    TableError
        If the values do not fit the kind.
    """
    label = name or spec.name
    kind = spec.kind
    if kind in _SCALAR_DTYPES:
        array = np.asarray(values)
        if array.ndim != 1:
            raise TableError("column-shape", f"Column {label!r} must be one-dimensional; got shape {array.shape}.")
        target = _SCALAR_DTYPES[kind]
        if target.kind == "i":
            if array.dtype.kind == "b" or (array.dtype.kind not in "iu" and len(array)):
                raise TableError("column-dtype", f"Column {label!r} must hold integers; got {array.dtype}.")
            info = np.iinfo(target)
            if len(array) and (array.min() < info.min or array.max() > info.max):
                raise TableError("column-range", f"Column {label!r} holds values outside {target}.")
        elif array.dtype.kind not in "fiu" and len(array):
            raise TableError("column-dtype", f"Column {label!r} must hold floating-point values; got {array.dtype}.")
        # A copy, never a view: the table freezes its arrays, which must not freeze the caller's.
        result = np.array(array, dtype=target, order="C", copy=True)
    elif kind in ("float64x12", "boolx12"):
        target = np.dtype("<f8") if kind == "float64x12" else np.dtype("bool")
        array = np.asarray(values)
        if array.ndim != 2 or array.shape[1] != 12:
            raise TableError("column-shape", f"Column {label!r} must have shape (rows, 12); got {array.shape}.")
        if kind == "boolx12" and array.dtype.kind != "b":
            raise TableError("column-dtype", f"Column {label!r} must hold booleans; got {array.dtype}.")
        result = np.array(array, dtype=target, order="C", copy=True)
    elif kind in ("string", "string?", "binary?"):
        result = _object_array(values, label, kind.endswith("?"), kind)
    elif kind in ("list<int32>", "list<float64>"):
        dtype = np.dtype("<i4") if kind == "list<int32>" else np.dtype("<f8")
        rows = list(values)
        result = np.empty(len(rows), dtype=object)
        for index, row in enumerate(rows):
            part = np.asarray(row)
            if part.ndim != 1:
                raise TableError("column-shape", f"Column {label!r} row {index} must be a one-dimensional list.")
            if dtype.kind == "i" and len(part) and part.dtype.kind not in "iu":
                raise TableError("column-dtype", f"Column {label!r} row {index} must hold integers.")
            converted = np.array(part, dtype=dtype, order="C", copy=True)
            converted.setflags(write=False)
            result[index] = converted
    else:
        raise TableError("column-kind", f"Unknown column kind {kind!r} for column {label!r}.")
    result.setflags(write=False)
    return result


def append_column(stream: CanonicalStream, name: str, kind: str, values: np.ndarray) -> None:
    """Append one column to a canonical content stream.

    The column contributes its name and kind as length-prefixed UTF-8, then its values: scalar and fixed-width
    kinds as their little-endian bytes in row-major order (booleans as one byte each), strings and binaries as an
    int32 byte length and the bytes (``-1`` for a null), and lists as an int32 element count and the elements.

    Parameters
    ----------
    stream : stochastics.identity.CanonicalStream
        The stream to extend.
    name : str
        Column name.
    kind : str
        Column kind, one of ``KINDS``.
    values : numpy.ndarray
        The coerced column (see ``coerce``).
    """
    stream.text(name)
    stream.text(kind)
    if kind in _SCALAR_DTYPES or kind == "float64x12":
        stream.raw(np.ascontiguousarray(values).tobytes())
    elif kind == "boolx12":
        stream.raw(np.ascontiguousarray(values, dtype=np.uint8).tobytes())
    elif kind in ("string", "string?", "binary?"):
        parts = []
        for value in values.tolist():
            if value is None:
                parts.append(_INT32.pack(-1))
            else:
                data = value.encode("utf-8") if isinstance(value, str) else value
                parts.append(_INT32.pack(len(data)))
                parts.append(data)
        stream.raw(b"".join(parts))
    else:
        parts = []
        for row in values:
            parts.append(_INT32.pack(len(row)))
            parts.append(np.ascontiguousarray(row).tobytes())
        stream.raw(b"".join(parts))


def table_sha256(table_name: str, columns: Mapping[str, np.ndarray], kinds: Mapping[str, str],
                 order: Sequence[str], rows: int) -> str:
    """Return the canonical content SHA-256 of a table.

    The stream is the context ``stochastics.recipe.table.v1``, the table name, the int64 row count, the int32
    column count, then every column in ``order`` (see ``append_column``).

    Parameters
    ----------
    table_name : str
        The member name, for example ``"events"`` or ``"strata"``.
    columns : collections.abc.Mapping
        Column name to coerced array.
    kinds : collections.abc.Mapping
        Column name to kind.
    order : collections.abc.Sequence
        The canonical column order.
    rows : int
        The row count.

    Returns
    -------
    str
        The lower-hex SHA-256.
    """
    stream = CanonicalStream()
    stream.text(TABLE_STREAM_CONTEXT)
    stream.text(table_name)
    stream.int64(int(rows))
    stream.int32(len(order))
    for name in order:
        append_column(stream, name, kinds[name], columns[name])
    return stream.hexdigest()
