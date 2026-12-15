"""The routed-response table (contract ``stochastics.responses`` 1.0) in memory.

Every model that routes a recipe returns one table: one row per (event, recording target) keyed by the recipe's
positional ``event_index``, with the harvested value, a status (routed, not routed, failed) and optional audit
columns, under metadata naming the recipe fingerprint, the model and its identity, and each target's units and
harvest rule. This module needs NumPy only; ``stochastics.responses.parquet`` writes and reads the Parquet form.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from enum import IntEnum
from types import MappingProxyType
from typing import Any, ClassVar

import numpy as np

from stochastics.identity import canonical_json_bytes
from stochastics._enum import ValueEnumType
from stochastics.recipe._columns import ColumnSpec, TableError
from stochastics.recipe.model import _Table

__all__ = [
    "RESPONSES_CONTRACT",
    "RESPONSES_VERSION",
    "RESPONSE_COLUMNS",
    "ResponseMetadata",
    "ResponseStatus",
    "ResponseTable",
    "ResponsesValidationError",
    "RoutedResponses",
]

RESPONSES_CONTRACT = "stochastics.responses"
"""Contract identifier of the routed responses (contracts Section 29)."""

RESPONSES_VERSION = "1.0"
"""The version written; readers accept major version 1 and ignore unknown columns within it."""

ResponsesValidationError = TableError
"""The error every response rule raises: a ``ValueError`` whose ``code`` attribute names the violated rule."""

RESPONSE_COLUMNS: tuple[ColumnSpec, ...] = (
    ColumnSpec("event_index", "int64"),
    ColumnSpec("realization_id", "int32"),
    ColumnSpec("target_id", "string"),
    ColumnSpec("value", "float64"),
    ColumnSpec("status", "int8"),
)
"""The columns of the long-form response table, in contract order (plus ``aux__<name>`` float64 columns)."""

_SHA256 = re.compile(r"[0-9a-f]{64}\Z")


class ResponseStatus(IntEnum, metaclass=ValueEnumType):
    """Status codes of the response table's ``status`` column."""

    ROUTED = 0
    """The model routed the event; ``value`` is the harvested outcome (NaN when it is missing)."""
    NOT_ROUTED = 1
    """The recipe said skip (recipe status 1, 2 or 3); ``value`` is NaN."""
    FAILED = 2
    """Routing failed (an exception or a model error); the value is treated as missing."""


class ResponseTable(_Table):
    """The long-form routed responses: one row per (event, recording target).

    Parameters
    ----------
    columns : collections.abc.Mapping
        Every column of ``RESPONSE_COLUMNS`` and optional ``aux__<name>`` float64 columns.

    Raises
    ------
    ResponsesValidationError
        If a column is missing, unknown, of the wrong kind or out of its domain (a ``value`` that is infinite
        rather than finite or NaN), or an (event, target) pair repeats (code ``duplicate-response``).
    """

    MEMBER = "responses"
    FIXED = RESPONSE_COLUMNS
    PREFIXES = (ColumnSpec("aux__", "float64"),)

    def _check(self) -> None:
        """Check the response rules."""
        c = self.columns
        if not bool(np.all(c["event_index"] >= 0)):
            raise TableError("column-domain", "event_index must be non-negative.")
        if not bool(np.all(c["realization_id"] >= 0)):
            raise TableError("column-domain", "realization_id must be non-negative.")
        status = c["status"]
        if not bool(np.all((status >= 0) & (status <= 2))):
            raise TableError("column-domain", "status must be 0 (routed), 1 (not routed) or 2 (failed).")
        if bool(np.any(np.isinf(c["value"]))):
            # The value is the harvested outcome or NaN when missing; an overflowed outcome is neither.
            raise TableError("column-domain", "value must be finite or NaN (missing); an infinity is refused.")
        not_routed = status == ResponseStatus.NOT_ROUTED
        if not bool(np.all(np.isnan(c["value"][not_routed]))):
            raise TableError("column-domain", "A not-routed response (status 1) carries value NaN.")
        if any(not value for value in c["target_id"].tolist()):
            raise TableError("column-domain", "target_id must be non-empty.")
        _, codes = np.unique(c["target_id"].astype(str), return_inverse=True)
        keys = np.stack([codes.astype(np.int64), c["event_index"]])
        order = np.lexsort(keys[::-1])
        sorted_keys = keys[:, order]
        repeated = np.flatnonzero(np.all(sorted_keys[:, 1:] == sorted_keys[:, :-1], axis=0))
        if repeated.size:
            row = int(order[repeated[0] + 1])
            raise TableError("duplicate-response", f"The response for event_index {int(c['event_index'][row])} and "
                                                   f"target {c['target_id'][row]!r} repeats.")

    @property
    def target_ids(self) -> tuple[str, ...]:
        """The targets in order of first appearance."""
        seen: dict[str, None] = {}
        for value in self.columns["target_id"].tolist():
            seen.setdefault(value, None)
        return tuple(seen)


@dataclass(frozen=True)
class ResponseMetadata:
    """The metadata of a response table.

    Parameters
    ----------
    recipe_fingerprint : str
        The fingerprint of the recipe the model routed; the join refuses any other recipe.
    model : str
        The routing model, for example ``"hec-hms"``.
    model_identity : str
        The model build's identity (the Release the ``dll`` SHA-256, or an HMS version and project
        digest).
    targets : collections.abc.Mapping
        Target id to a mapping with at least ``units`` and ``harvest`` (the harvest rule, for example
        ``"peak"``); other entries (such as the element ``Guid``) are kept.
    generator : str
        The producer of the table.
    generator_version : str
        The producer's version.

    Raises
    ------
    ResponsesValidationError
        If a field is empty or malformed (code ``metadata``).
    """

    recipe_fingerprint: str
    model: str
    model_identity: str
    targets: Mapping[str, Mapping[str, Any]]
    generator: str
    generator_version: str

    contract: ClassVar[str] = RESPONSES_CONTRACT
    version: ClassVar[str] = RESPONSES_VERSION

    def __post_init__(self) -> None:
        """Check the fields and freeze the targets."""
        if not isinstance(self.recipe_fingerprint, str) or not _SHA256.match(self.recipe_fingerprint):
            raise TableError("metadata", "recipe_fingerprint must be 64 lower-case hexadecimal characters.")
        for name in ("model", "generator", "generator_version"):
            if not isinstance(getattr(self, name), str) or not getattr(self, name):
                raise TableError("metadata", f"{name} must be a non-empty string.")
        if not isinstance(self.model_identity, str):
            raise TableError("metadata", "model_identity must be a string.")
        targets: dict[str, dict[str, Any]] = {}
        for target, entry in dict(self.targets).items():
            if not isinstance(target, str) or not target or not isinstance(entry, Mapping) \
                    or not isinstance(entry.get("units"), str) or not isinstance(entry.get("harvest"), str):
                raise TableError("metadata", f"Target {target!r} needs string units and harvest entries.")
            document = dict(entry)
            try:
                canonical_json_bytes(document)
            except (TypeError, ValueError) as error:
                raise TableError("metadata", f"Target {target!r} is not canonical-JSON compatible: {error}") \
                    from error
            targets[target] = document
        object.__setattr__(self, "targets", MappingProxyType(targets))

    def to_strings(self) -> dict[str, str]:
        """Return the Parquet key-value metadata, every value a string.

        Returns
        -------
        dict
            ``contract``, ``version``, ``recipe_fingerprint``, ``model``, ``model_identity``, ``generator``,
            ``generator_version`` and ``targets`` (canonical JSON).
        """
        return {"contract": self.contract, "version": self.version, "recipe_fingerprint": self.recipe_fingerprint,
                "model": self.model, "model_identity": self.model_identity, "generator": self.generator,
                "generator_version": self.generator_version,
                "targets": canonical_json_bytes({k: dict(v) for k, v in self.targets.items()}).decode("utf-8")}


@dataclass(frozen=True, eq=False)
class RoutedResponses:
    """A response table with its metadata.

    Parameters
    ----------
    metadata : ResponseMetadata
        The metadata.
    table : ResponseTable
        The rows.

    Raises
    ------
    ResponsesValidationError
        If the table names a target the metadata does not describe (code ``target-undeclared``).
    """

    metadata: ResponseMetadata
    table: ResponseTable = field(default_factory=lambda: ResponseTable.empty())

    def __post_init__(self) -> None:
        """Check that every target is described."""
        unknown = [t for t in self.table.target_ids if t not in self.metadata.targets]
        if unknown:
            raise TableError("target-undeclared", f"The metadata describes no target {unknown[0]!r}.")

    @classmethod
    def from_wide(cls, metadata: ResponseMetadata, columns: Mapping[str, Any]) -> RoutedResponses:
        """Build responses from the wide twin: ``event_index``, ``realization_id``, ``value__<target>`` columns.

        The status is ``status__<target>`` when present, otherwise one shared ``status`` column; ``aux__``
        columns repeat on every target's rows. Rows come out event-major, targets in column order.

        Parameters
        ----------
        metadata : ResponseMetadata
            The metadata.
        columns : collections.abc.Mapping
            The wide columns.

        Returns
        -------
        RoutedResponses
            The long-form responses.

        Raises
        ------
        ResponsesValidationError
            If the wide layout is incomplete (code ``wide-layout``).
        """
        targets = [name[len("value__"):] for name in columns if name.startswith("value__")]
        if not targets or "event_index" not in columns or "realization_id" not in columns:
            raise TableError("wide-layout", "A wide response table needs event_index, realization_id and at least "
                                            "one value__<target> column.")
        events = np.asarray(columns["event_index"])
        n, k = len(events), len(targets)
        status = []
        for target in targets:
            key = f"status__{target}"
            if key in columns:
                status.append(np.asarray(columns[key]))
            elif "status" in columns:
                status.append(np.asarray(columns["status"]))
            else:
                raise TableError("wide-layout", f"Target {target!r} has no status__{target} or shared status column.")
        long: dict[str, Any] = {
            "event_index": np.repeat(events, k),
            "realization_id": np.repeat(np.asarray(columns["realization_id"]), k),
            "target_id": np.array(targets * n, dtype=object),
            "value": np.stack([np.asarray(columns[f"value__{t}"], dtype=np.float64) for t in targets], axis=1).ravel(),
            "status": np.stack(status, axis=1).ravel(),
        }
        for name, values in columns.items():
            if name.startswith("aux__"):
                long[name] = np.repeat(np.asarray(values, dtype=np.float64), k)
        return cls(metadata, ResponseTable(long))

