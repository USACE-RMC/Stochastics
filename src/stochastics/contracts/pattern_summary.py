"""The standalone pattern summary (contract ``stochastics.pattern-summary`` 1.0).

A pattern-summary document carries what a sampler needs to pick a pattern and scale it, without the
hyetographs: one row per pattern with its selection weight, its eligible months, its peak critical-duration
value and that window's first step on the declared grid, and the ``stochastics.pattern.v1`` content hash of its
prepared values (contracts Section 30.7). The summary is computed by whoever holds the prepared patterns, on the
grid and over the units a ``stochastics.forcing-units`` document declares; the document records both
fingerprints and refuses to bind to any other. It is a directory holding ``pattern-summary.json`` (the
canonical-JSON manifest) and ``patterns.parquet`` (the rows, with the columns of a recipe's
``patterns.parquet``). Its ``pattern_table_sha256`` is the rows' canonical content SHA-256, the value a recipe
decided against them records as ``inputs.pattern_table_sha256``.
"""

from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from stochastics.contracts import _document as _doc
from stochastics.contracts.forcing_units import ForcingUnitsDocument
from stochastics.patterns import PreparedStormPatterns
from stochastics.recipe import GridDeclaration, PatternSummaryTable, Recipe

__all__ = [
    "PATTERN_SUMMARY_CONTRACT",
    "PATTERN_SUMMARY_MANIFEST",
    "PATTERN_SUMMARY_MEMBER",
    "PATTERN_SUMMARY_VERSION",
    "PatternSummaryDocument",
]

PATTERN_SUMMARY_CONTRACT = "stochastics.pattern-summary"
"""The contract identifier of the standalone pattern summary."""

PATTERN_SUMMARY_VERSION = _doc.CONTRACT_VERSION
"""The version written; readers accept major version 1 and ignore unknown manifest fields and columns."""

PATTERN_SUMMARY_MANIFEST = "pattern-summary.json"
"""The manifest's file name inside a pattern-summary directory."""

PATTERN_SUMMARY_MEMBER = "patterns.parquet"
"""The rows' file name inside a pattern-summary directory."""

_MEMBER = "patterns"


def _value_units(grid: GridDeclaration) -> dict[str, str]:
    """Return the value unit each pattern kind carries in a grid's unit system.

    Parameters
    ----------
    grid : stochastics.recipe.GridDeclaration
        The model grid.

    Returns
    -------
    dict
        ``storm`` to the depth unit (``in`` or ``mm``) and ``hydrograph`` to the flow unit (``cfs`` or ``m3/s``).
    """
    return {"storm": grid.depth_unit, "hydrograph": "cfs" if grid.unit_system == "USCustomary" else "m3/s"}


@dataclass(frozen=True, eq=False)
class PatternSummaryDocument:
    """A standalone pattern summary, bound to a grid and a forcing-unit table.

    Parameters
    ----------
    grid : stochastics.recipe.GridDeclaration
        The model grid the summaries were computed on.
    unit_table_fingerprint : str
        The ``unit_table_fingerprint`` of the units the storm patterns are prepared over.
    summary : stochastics.recipe.PatternSummaryTable
        At least one pattern. A storm row's ``value_unit`` is the grid's depth unit and a hydrograph row's its
        flow unit; every peak window lies inside the event window.
    producer : collections.abc.Mapping
        A JSON object naming the producer in ``name``, the only producer field the fingerprint covers.

    Raises
    ------
    TypeError
        If ``grid`` or ``summary`` has the wrong type.
    RecipeValidationError
        If the table is empty (code ``empty``), a value unit does not belong to the grid (code ``value-unit``), a
        peak window leaves the event window (code ``peak-window``), the unit-table fingerprint is not a SHA-256
        (code ``manifest``) or the producer is malformed (code ``manifest``).

    Examples
    --------
    >>> from stochastics.patterns import PreparedStormPatterns
    >>> from stochastics.recipe import ForcingUnitTable, GridDeclaration
    >>> grid = GridDeclaration(1.0, 4, 2.0)
    >>> units = ForcingUnitTable({"unit_id": ["a"], "name": ["A"], "kind": ["subbasin"], "area": [2.0],
    ...                           "area_fraction": [1.0], "geometry": [None], "crs": [None],
    ...                           "declared_order": [0]})
    >>> prepared = PreparedStormPatterns(grid, units, [[[0.0, 1.0, 2.0, 0.0]]], pattern_keys=["storm"],
    ...                                  weights=[1.0], eligible_months=[[True] * 12])
    >>> document = PatternSummaryDocument.from_prepared(prepared, {"name": "example"})
    >>> document.summary.equals(prepared.summary)
    True
    """

    grid: GridDeclaration
    unit_table_fingerprint: str
    summary: PatternSummaryTable
    producer: Mapping[str, Any]

    def __post_init__(self) -> None:
        """Check the types, the row count, the value units, the peak windows and the producer."""
        if not isinstance(self.grid, GridDeclaration) or not isinstance(self.summary, PatternSummaryTable):
            raise TypeError("grid and summary must be a GridDeclaration and a PatternSummaryTable.")
        _doc.check_sha256(self.unit_table_fingerprint, "unit_table_fingerprint")
        if not self.summary.rows:
            _doc.fail("empty", "A pattern-summary document summarizes at least one pattern.")
        expected = _value_units(self.grid)
        for index, (kind, unit) in enumerate(zip(self.summary["kind"].tolist(), self.summary["value_unit"].tolist(),
                                                 strict=True)):
            if unit != expected[kind]:
                _doc.fail("value-unit", f"Pattern {index} is a {kind} pattern in {unit!r}; the grid's "
                                        f"{self.grid.unit_system} {kind} unit is {expected[kind]!r}.")
        steps = round(self.grid.critical_duration_hours / self.grid.time_step_hours)
        last = self.summary["peak_start_step"] + steps
        if np.any(last > self.grid.window_steps):
            index = int(np.flatnonzero(last > self.grid.window_steps)[0])
            _doc.fail("peak-window", f"Pattern {index}'s peak window ends after the {self.grid.window_steps}-step "
                                     f"event window.")
        object.__setattr__(self, "producer", _doc.producer_document(self.producer))

    @classmethod
    def from_prepared(cls, prepared: PreparedStormPatterns, producer: Mapping[str, Any]) -> PatternSummaryDocument:
        """Return the summary of prepared storm patterns, on their grid and units.

        Parameters
        ----------
        prepared : stochastics.patterns.PreparedStormPatterns
            The prepared patterns.
        producer : collections.abc.Mapping
            A JSON object naming the producer in ``name``, the only producer field the fingerprint covers.

        Returns
        -------
        PatternSummaryDocument
            The document; its ``summary`` is ``prepared.summary`` itself.

        Raises
        ------
        TypeError
            If ``prepared`` is not a ``PreparedStormPatterns``.
        """
        if not isinstance(prepared, PreparedStormPatterns):
            raise TypeError("prepared must be a PreparedStormPatterns.")
        return cls(prepared.grid, prepared.units.content_sha256, prepared.summary, producer)

    @property
    def grid_fingerprint(self) -> str:
        """The grid declaration's fingerprint."""
        return self.grid.fingerprint

    @property
    def pattern_table_sha256(self) -> str:
        """The canonical content SHA-256 of the rows (``pattern_table_sha256``, contracts Section 30.7)."""
        return self.summary.content_sha256

    def _decision_document(self) -> dict[str, Any]:
        """Return the manifest fields the document fingerprint covers."""
        return {"contract": PATTERN_SUMMARY_CONTRACT, "version": PATTERN_SUMMARY_VERSION,
                "grid": self.grid.to_document(), "unit_table_fingerprint": self.unit_table_fingerprint,
                "pattern_table_sha256": self.pattern_table_sha256, "producer": dict(self.producer)}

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
        return _doc.write_table_document(directory, contract=PATTERN_SUMMARY_CONTRACT,
                                         manifest_file=PATTERN_SUMMARY_MANIFEST, member=_MEMBER,
                                         member_file=PATTERN_SUMMARY_MEMBER, table=self.summary,
                                         decision=self._decision_document())

    @classmethod
    def read(cls, directory: str | os.PathLike[str], *,
             units: ForcingUnitsDocument | None = None) -> PatternSummaryDocument:
        """Read and check a pattern-summary directory, optionally binding it to a forcing-units document.

        Parameters
        ----------
        directory : str or os.PathLike
            A directory ``write`` produced.
        units : ForcingUnitsDocument, optional
            The forcing units the summary must have been computed over (see ``check_units``).

        Returns
        -------
        PatternSummaryDocument
            The document.

        Raises
        ------
        RecipeValidationError
            If the manifest or the rows are missing, malformed, of another contract or major version, tampered
            with, or break a rule; ``pattern-table`` when the recorded ``pattern_table_sha256`` is not the rows'
            content SHA-256; ``binding`` when ``units`` is given and does not match.
        """
        def build(document: dict[str, Any], table: PatternSummaryTable) -> PatternSummaryDocument:
            _doc.require(document, "grid", "unit_table_fingerprint", "pattern_table_sha256", "producer")
            if document["pattern_table_sha256"] != table.content_sha256:
                _doc.fail("pattern-table", "pattern_table_sha256 is not the content SHA-256 of the rows.")
            if not isinstance(document["grid"], Mapping):
                _doc.fail("manifest", "grid must be a JSON object.")
            return cls(GridDeclaration.from_document(document["grid"]), document["unit_table_fingerprint"], table,
                       document["producer"])

        result = _doc.read_table_document(Path(directory), contract=PATTERN_SUMMARY_CONTRACT,
                                          manifest_file=PATTERN_SUMMARY_MANIFEST, member=_MEMBER,
                                          table_class=PatternSummaryTable, build=build)
        if units is not None:
            result.check_units(units)
        return result

    def check_units(self, units: ForcingUnitsDocument) -> None:
        """Refuse a forcing-units document other than the one the summary was computed over.

        Parameters
        ----------
        units : ForcingUnitsDocument
            The forcing units.

        Raises
        ------
        TypeError
            If ``units`` is not a ``ForcingUnitsDocument``.
        RecipeValidationError
            With code ``binding`` when the grid fingerprints or the unit-table fingerprints differ.
        """
        if not isinstance(units, ForcingUnitsDocument):
            raise TypeError("units must be a ForcingUnitsDocument.")
        if units.grid_fingerprint != self.grid_fingerprint:
            _doc.fail("binding", "The forcing units are declared on another grid than the pattern summary.")
        if units.unit_table_fingerprint != self.unit_table_fingerprint:
            _doc.fail("binding", "The pattern summary was computed over another unit table.")

    def check_prepared(self, prepared: PreparedStormPatterns) -> None:
        """Refuse prepared patterns whose own summary is not this document's.

        Parameters
        ----------
        prepared : stochastics.patterns.PreparedStormPatterns
            The prepared patterns the summary claims to describe.

        Raises
        ------
        TypeError
            If ``prepared`` is not a ``PreparedStormPatterns``.
        RecipeValidationError
            With code ``binding`` when the grid, the units or any summary value differs, bit for bit.
        """
        if not isinstance(prepared, PreparedStormPatterns):
            raise TypeError("prepared must be a PreparedStormPatterns.")
        if prepared.grid.fingerprint != self.grid_fingerprint or \
                prepared.units.content_sha256 != self.unit_table_fingerprint:
            _doc.fail("binding", "The prepared patterns lie on another grid or unit table than the summary.")
        if not prepared.summary.equals(self.summary):
            _doc.fail("binding", "The prepared patterns' summary differs from the document's summary.")

    def check_recipe(self, recipe: Recipe) -> None:
        """Refuse a recipe that was not decided against this summary.

        Parameters
        ----------
        recipe : stochastics.recipe.Recipe
            The recipe.

        Raises
        ------
        RecipeValidationError
            With code ``binding`` when the recipe's grid, its embedded pattern table, its embedded units or a
            recorded ``inputs.pattern_table_sha256`` or ``inputs.unit_table_fingerprint`` differ.
        """
        inputs = recipe.manifest.inputs
        if recipe.manifest.grid.fingerprint != self.grid_fingerprint:
            _doc.fail("binding", "The recipe's grid is not the summary's grid.")
        if not recipe.patterns.equals(self.summary):
            _doc.fail("binding", "The recipe's embedded pattern table differs from the summary.")
        if recipe.units.rows and recipe.units.content_sha256 != self.unit_table_fingerprint:
            _doc.fail("binding", "The recipe's embedded units are not the summary's units.")
        if inputs.get("pattern_table_sha256", self.pattern_table_sha256) != self.pattern_table_sha256:
            _doc.fail("binding", "The recipe's inputs.pattern_table_sha256 is not the summary's.")
        if inputs.get("unit_table_fingerprint", self.unit_table_fingerprint) != self.unit_table_fingerprint:
            _doc.fail("binding", "The recipe's inputs.unit_table_fingerprint is not the summary's.")

    def equals(self, other: object) -> bool:
        """Return whether another document holds identical content.

        Parameters
        ----------
        other : object
            The document to compare.

        Returns
        -------
        bool
            True when both are pattern-summary documents with equal fingerprints.
        """
        return isinstance(other, PatternSummaryDocument) and other.fingerprint == self.fingerprint
