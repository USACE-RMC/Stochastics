"""The standalone random-slot declaration (contract ``stochastics.random-slots`` 1.0).

A model declares here each model-held random input it wants the seed authority to drive: the exact stream
name it would use (for example ``StartingPool:{token}``, ``ReservoirUncertainty:{token}`` and the
like, where ``{token}`` is the model's content token ``{sha256hex64}#{occurrence}``), the kind of value it reads
(a uniform for an inverse CDF, an integer seed for a model-internal sampler, an epistemic percentile or an
ensemble row), the cadence at which it reads one, an optional comonotonic group whose slots share one column of
values, and, for row slots, the ensemble size and optional row weights. The package derives every stream from the
slot name; it never interprets a token, so a name is stored and compared byte for byte. The document is a
directory holding ``random-slots.json`` (the canonical-JSON manifest) and ``slots.parquet`` (the rows, with the
columns of a recipe's ``slots.parquet``). Its ``slot_table_sha256`` is the rows' canonical content SHA-256, the
value a recipe driving these slots records as ``inputs.slot_table_sha256``.

The optional ``per_event_seam`` declares that the model can accept a realization-cadence slot's value per event
(the seam a ``Predictive`` recipe needs to carry ``pct__``/``row__`` values on its events). It enters the manifest
and the fingerprint only when true, so every declaration without it keeps its bytes and fingerprint, and a recipe
driving the declaration echoes it as ``inputs.per_event_seam``.
"""

from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from stochastics.contracts import _document as _doc
from stochastics.recipe import RandomSlotTable, Recipe

__all__ = [
    "RANDOM_SLOTS_CONTRACT",
    "RANDOM_SLOTS_MANIFEST",
    "RANDOM_SLOTS_MEMBER",
    "RANDOM_SLOTS_VERSION",
    "RandomSlotsDocument",
]

RANDOM_SLOTS_CONTRACT = "stochastics.random-slots"
"""The contract identifier of the standalone random-slot declaration."""

RANDOM_SLOTS_VERSION = _doc.CONTRACT_VERSION
"""The version written; readers accept major version 1 and ignore unknown manifest fields and columns."""

RANDOM_SLOTS_MANIFEST = "random-slots.json"
"""The manifest's file name inside a random-slots directory."""

RANDOM_SLOTS_MEMBER = "slots.parquet"
"""The rows' file name inside a random-slots directory."""

_MEMBER = "slots"


def _check_groups(slots: RandomSlotTable) -> None:
    """Refuse a comonotonic group whose slots differ in kind, cadence or row count (they share one column)."""
    seen: dict[str, tuple[str, str, int, int]] = {}
    c = slots.columns
    for index, group in enumerate(c["group"].tolist()):
        if group is None:
            continue
        if not group:
            _doc.fail("slot-group", f"Slot {index} names an empty group; use null for an ungrouped slot.")
        key = (c["kind"][index], c["cadence"][index], int(c["row_count"][index]), index)
        first = seen.setdefault(group, key)
        if first[:3] != key[:3]:
            _doc.fail("slot-group", f"Slots {first[3]} and {index} of comonotonic group {group!r} differ in kind, "
                                    f"cadence or row count; a group shares one column of values.")


@dataclass(frozen=True, eq=False)
class RandomSlotsDocument:
    """A standalone declaration of a model's model-held random inputs.

    Parameters
    ----------
    slots : stochastics.recipe.RandomSlotTable
        The slots, possibly none; slot names are the model's exact stream names.
    producer : collections.abc.Mapping
        A JSON object naming the producer in ``name``, the only producer field the fingerprint covers.
    model_configuration_hash : str or None, optional
        The declaring model's configuration SHA-256 (64 lower-case hexadecimal characters), when it has one.
    per_event_seam : bool, default False
        The model accepts realization-cadence slot values per event (``Predictive`` recipes).

    Raises
    ------
    TypeError
        If ``slots`` has the wrong type.
    RecipeValidationError
        If a comonotonic group mixes kinds, cadences or row counts, or names the empty string (code
        ``slot-group``), or the producer or the configuration hash is malformed (code ``manifest``).

    Examples
    --------
    >>> from stochastics.recipe import RandomSlotTable
    >>> slots = RandomSlotTable({"slot": ["StartingPool:" + "0" * 64 + "#0"], "kind": ["uniform"],
    ...                          "cadence": ["event"], "group": [None], "row_count": [-1], "row_weights": [[]]})
    >>> RandomSlotsDocument(slots, {"name": "example"}).slot_table_sha256 == slots.content_sha256
    True
    """

    slots: RandomSlotTable
    producer: Mapping[str, Any]
    model_configuration_hash: str | None = None
    per_event_seam: bool = False

    def __post_init__(self) -> None:
        """Check the types, the groups, the producer and the configuration hash."""
        if not isinstance(self.slots, RandomSlotTable):
            raise TypeError("slots must be a RandomSlotTable.")
        if not isinstance(self.per_event_seam, bool):
            _doc.fail("manifest", "per_event_seam must be a boolean.")
        _check_groups(self.slots)
        if self.model_configuration_hash is not None:
            _doc.check_sha256(self.model_configuration_hash, "model_configuration_hash")
        object.__setattr__(self, "producer", _doc.producer_document(self.producer))

    @property
    def slot_table_sha256(self) -> str:
        """The canonical content SHA-256 of the rows (``slot_table_sha256``, contracts Section 30.7)."""
        return self.slots.content_sha256

    def _decision_document(self) -> dict[str, Any]:
        """Return the manifest fields the document fingerprint covers."""
        decision = {"contract": RANDOM_SLOTS_CONTRACT, "version": RANDOM_SLOTS_VERSION,
                    "slot_table_sha256": self.slot_table_sha256,
                    "model_configuration_hash": self.model_configuration_hash, "producer": dict(self.producer)}
        if self.per_event_seam:
            # Present only when true, so a declaration without the seam keeps its manifest and fingerprint.
            decision["per_event_seam"] = True
        return decision

    @property
    def fingerprint(self) -> str:
        """The SHA-256 of the canonical JSON of the manifest's decision fields (``document_fingerprint``).

        The producer enters reduced to its ``name``; its other fields are provenance.
        """
        return _doc.fingerprint(self._decision_document())

    def write(self, directory: str | os.PathLike[str]) -> dict[str, Any]:
        """Write the document into a new or empty directory.

        Parameters
        ----------
        directory : str or os.PathLike
            The destination.

        Returns
        -------
        dict
            The manifest as written.

        Raises
        ------
        FileExistsError
            If the directory exists and is not empty.
        """
        return _doc.write_table_document(directory, contract=RANDOM_SLOTS_CONTRACT,
                                         manifest_file=RANDOM_SLOTS_MANIFEST, member=_MEMBER,
                                         member_file=RANDOM_SLOTS_MEMBER, table=self.slots,
                                         decision=self._decision_document())

    @classmethod
    def read(cls, directory: str | os.PathLike[str]) -> RandomSlotsDocument:
        """Read and check a random-slots directory.

        Parameters
        ----------
        directory : str or os.PathLike
            A directory ``write`` produced.

        Returns
        -------
        RandomSlotsDocument
            The document.

        Raises
        ------
        RecipeValidationError
            If the manifest or the rows are missing, malformed, of another contract or major version, tampered
            with, or break a rule; ``slot-table`` when the recorded ``slot_table_sha256`` is not the rows' content
            SHA-256.
        """
        def build(document: dict[str, Any], table: RandomSlotTable) -> RandomSlotsDocument:
            _doc.require(document, "slot_table_sha256", "model_configuration_hash", "producer")
            if document["slot_table_sha256"] != table.content_sha256:
                _doc.fail("slot-table", "slot_table_sha256 is not the content SHA-256 of the rows.")
            seam = document.get("per_event_seam", False)
            if not isinstance(seam, bool):
                _doc.fail("manifest", "per_event_seam must be a boolean.")
            return cls(table, document["producer"], document["model_configuration_hash"], per_event_seam=seam)

        return _doc.read_table_document(Path(directory), contract=RANDOM_SLOTS_CONTRACT,
                                        manifest_file=RANDOM_SLOTS_MANIFEST, member=_MEMBER,
                                        table_class=RandomSlotTable, build=build)

    def check_recipe(self, recipe: Recipe) -> None:
        """Refuse a recipe that does not drive exactly these slots.

        Parameters
        ----------
        recipe : stochastics.recipe.Recipe
            The recipe.

        Raises
        ------
        RecipeValidationError
            With code ``binding`` when the recipe's embedded slot table, a recorded ``inputs.slot_table_sha256``,
            a recorded ``inputs.model_configuration_hash`` or the echoed ``inputs.per_event_seam`` (absent reads
            as false) differs.
        """
        if not recipe.slots.equals(self.slots):
            _doc.fail("binding", "The recipe's embedded slot table differs from the declared slots.")
        inputs = recipe.manifest.inputs
        if inputs.get("slot_table_sha256", self.slot_table_sha256) != self.slot_table_sha256:
            _doc.fail("binding", "The recipe's inputs.slot_table_sha256 is not the declaration's.")
        recorded = inputs.get("model_configuration_hash")
        if self.model_configuration_hash is not None and recorded is not None and \
                recorded != self.model_configuration_hash:
            _doc.fail("binding", "The recipe was decided for another model configuration.")
        if bool(inputs.get("per_event_seam", False)) != self.per_event_seam:
            _doc.fail("binding", "The recipe's inputs.per_event_seam does not echo the declaration's.")

    def equals(self, other: object) -> bool:
        """Return whether another document holds identical content.

        Parameters
        ----------
        other : object
            The document to compare.

        Returns
        -------
        bool
            True when both are random-slots documents with equal fingerprints.
        """
        return isinstance(other, RandomSlotsDocument) and other.fingerprint == self.fingerprint
