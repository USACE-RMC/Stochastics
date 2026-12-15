"""The standalone forcing-unit table (contract ``stochastics.forcing-units`` 1.0).

A forcing-units document declares the units that receive forcing (sub-basins, sources, reservoir pools and
record series) on one model grid, in the holder's declared order, so that pattern summaries, recipes and
materialized products computed elsewhere can name them. It is a directory holding ``forcing-units.json`` (the
canonical-JSON manifest) and ``units.parquet`` (the rows, with the columns of a recipe's ``units.parquet``). Its
``unit_table_fingerprint`` is the canonical content SHA-256 of the rows (contracts Section 30.7): the same value
a recipe embedding these rows records as ``inputs.unit_table_fingerprint``, and the value every
``stochastics.pattern.v1`` content hash of patterns prepared over these units opens with.
"""

from __future__ import annotations

import math
import os
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from stochastics.contracts import _document as _doc
from stochastics.recipe import ForcingUnitTable, GridDeclaration, Recipe

__all__ = [
    "FORCING_UNITS_CONTRACT",
    "FORCING_UNITS_MANIFEST",
    "FORCING_UNITS_MEMBER",
    "FORCING_UNITS_VERSION",
    "ForcingUnitsDocument",
]

FORCING_UNITS_CONTRACT = "stochastics.forcing-units"
"""The contract identifier of the standalone forcing-unit table."""

FORCING_UNITS_VERSION = _doc.CONTRACT_VERSION
"""The version written; readers accept major version 1 and ignore unknown manifest fields and columns."""

FORCING_UNITS_MANIFEST = "forcing-units.json"
"""The manifest's file name inside a forcing-units directory."""

FORCING_UNITS_MEMBER = "units.parquet"
"""The rows' file name inside a forcing-units directory."""

_MEMBER = "units"


def _check_area_fractions(units: ForcingUnitTable) -> None:
    """Refuse sub-basin area fractions other than each area over the declared-order sum of the areas.

    Parameters
    ----------
    units : stochastics.recipe.ForcingUnitTable
        The rows.

    Raises
    ------
    RecipeValidationError
        With code ``area-fraction``.
    """
    kinds = units["kind"].astype(str)
    areas = units["area"][kinds == "subbasin"].tolist()
    fractions = units["area_fraction"][kinds == "subbasin"].tolist()
    total = 0.0
    for area in areas:
        # The holder's sum: one addition per sub-basin, in declared order, from a zero accumulator.
        total += area
    if areas and not math.isfinite(total):
        _doc.fail("area-fraction", "The sub-basin areas do not have a finite sum.")
    for index, (area, fraction) in enumerate(zip(areas, fractions, strict=True)):
        if fraction != area / total:
            _doc.fail("area-fraction", f"Sub-basin {index} (in declared order) has area_fraction {fraction!r}; "
                                       f"the contract requires area / declared-order total = {area / total!r}.")


@dataclass(frozen=True, eq=False)
class ForcingUnitsDocument:
    """A standalone forcing-unit table on a declared model grid.

    Parameters
    ----------
    grid : stochastics.recipe.GridDeclaration
        The model grid the units are declared on.
    units : stochastics.recipe.ForcingUnitTable
        At least one unit, in the holder's declared order. Every sub-basin's ``area_fraction`` equals its area
        over the sum of the sub-basin areas accumulated in declared order from zero.
    producer : collections.abc.Mapping
        A JSON object naming the producer in ``name`` (for example
        ``"my-model.export_forcing_units"``), with any further provenance such as a model build
        SHA-256; only ``name`` enters the document fingerprint.

    Raises
    ------
    TypeError
        If ``grid`` or ``units`` has the wrong type.
    RecipeValidationError
        If the table is empty (code ``empty``), an area fraction differs from its definition (code
        ``area-fraction``) or the producer is malformed (code ``manifest``).

    Examples
    --------
    >>> from stochastics.recipe import ForcingUnitTable, GridDeclaration
    >>> units = ForcingUnitTable({"unit_id": ["a"], "name": ["A"], "kind": ["subbasin"], "area": [2.0],
    ...                           "area_fraction": [1.0], "geometry": [None], "crs": [None],
    ...                           "declared_order": [0]})
    >>> document = ForcingUnitsDocument(GridDeclaration(1.0, 24, 6.0), units, {"name": "example"})
    >>> document.unit_table_fingerprint == units.content_sha256
    True
    """

    grid: GridDeclaration
    units: ForcingUnitTable
    producer: Mapping[str, Any]

    def __post_init__(self) -> None:
        """Check the types, the row count, the area fractions and the producer."""
        if not isinstance(self.grid, GridDeclaration) or not isinstance(self.units, ForcingUnitTable):
            raise TypeError("grid and units must be a GridDeclaration and a ForcingUnitTable.")
        if not self.units.rows:
            _doc.fail("empty", "A forcing-units document declares at least one unit.")
        _check_area_fractions(self.units)
        object.__setattr__(self, "producer", _doc.producer_document(self.producer))

    @property
    def grid_fingerprint(self) -> str:
        """The grid declaration's fingerprint (``grid_fingerprint``)."""
        return self.grid.fingerprint

    @property
    def unit_table_fingerprint(self) -> str:
        """The canonical content SHA-256 of the rows (``unit_table_fingerprint``, contracts Section 30.7)."""
        return self.units.content_sha256

    def _decision_document(self) -> dict[str, Any]:
        """Return the manifest fields the document fingerprint covers."""
        return {"contract": FORCING_UNITS_CONTRACT, "version": FORCING_UNITS_VERSION, "grid": self.grid.to_document(),
                "unit_table_fingerprint": self.unit_table_fingerprint, "producer": dict(self.producer)}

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
        return _doc.write_table_document(directory, contract=FORCING_UNITS_CONTRACT,
                                         manifest_file=FORCING_UNITS_MANIFEST, member=_MEMBER,
                                         member_file=FORCING_UNITS_MEMBER, table=self.units,
                                         decision=self._decision_document())

    @classmethod
    def read(cls, directory: str | os.PathLike[str]) -> ForcingUnitsDocument:
        """Read and check a forcing-units directory.

        Parameters
        ----------
        directory : str or os.PathLike
            A directory ``write`` produced.

        Returns
        -------
        ForcingUnitsDocument
            The document.

        Raises
        ------
        RecipeValidationError
            If the manifest or the rows are missing, malformed, of another contract or major version, tampered
            with, or break a rule; ``unit-table`` when the recorded ``unit_table_fingerprint`` is not the rows'
            content SHA-256.
        """
        def build(document: dict[str, Any], table: ForcingUnitTable) -> ForcingUnitsDocument:
            _doc.require(document, "grid", "unit_table_fingerprint", "producer")
            if document["unit_table_fingerprint"] != table.content_sha256:
                _doc.fail("unit-table", "unit_table_fingerprint is not the content SHA-256 of the rows.")
            if not isinstance(document["grid"], Mapping):
                _doc.fail("manifest", "grid must be a JSON object.")
            return cls(GridDeclaration.from_document(document["grid"]), table, document["producer"])

        return _doc.read_table_document(Path(directory), contract=FORCING_UNITS_CONTRACT,
                                        manifest_file=FORCING_UNITS_MANIFEST, member=_MEMBER,
                                        table_class=ForcingUnitTable, build=build)

    def check_recipe(self, recipe: Recipe) -> None:
        """Refuse a recipe that was not decided on these units and this grid.

        Parameters
        ----------
        recipe : stochastics.recipe.Recipe
            The recipe.

        Raises
        ------
        RecipeValidationError
            With code ``binding`` when the recipe's grid, its embedded units or a recorded
            ``inputs.unit_table_fingerprint`` differ.
        """
        if recipe.manifest.grid.fingerprint != self.grid_fingerprint:
            _doc.fail("binding", "The recipe's grid is not the document's grid.")
        if not recipe.units.equals(self.units):
            _doc.fail("binding", "The recipe's embedded units differ from the document's units.")
        recorded = recipe.manifest.inputs.get("unit_table_fingerprint")
        if recorded is not None and recorded != self.unit_table_fingerprint:
            _doc.fail("binding", "The recipe's inputs.unit_table_fingerprint is not the document's.")

    def equals(self, other: object) -> bool:
        """Return whether another document holds identical content.

        Parameters
        ----------
        other : object
            The document to compare.

        Returns
        -------
        bool
            True when both are forcing-units documents with equal fingerprints.
        """
        return isinstance(other, ForcingUnitsDocument) and other.fingerprint == self.fingerprint

