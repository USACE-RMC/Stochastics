"""The standalone pattern summary: identity, binding to forcing units, round trips and refusals."""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pytest

from contracts import _fixtures as fx
from stochastics.contracts import ForcingUnitsDocument, PatternSummaryDocument
from stochastics.contracts.pattern_summary import PATTERN_SUMMARY_MANIFEST, PATTERN_SUMMARY_MEMBER
from stochastics.recipe import PatternSummaryTable, RecipeValidationError
from stochastics.recipe.rainfall import generate_rainfall_frequency


def _rows(**changes) -> PatternSummaryTable:
    columns = {"pattern_id": [0, 1], "pattern_key": ["storm", "inflow"], "kind": ["storm", "hydrograph"],
               "weight": [1.0, 3.0], "eligible_months": np.ones((2, 12), dtype=bool), "peak_value": [1.5, 200.0],
               "peak_start_step": [2, 6], "value_unit": ["in", "cfs"], "content_hash": ["a" * 64, "b" * 64]}
    columns.update(changes)
    return PatternSummaryTable(columns)


def test_pattern_content_hash_is_the_pattern_v1_byte_stream() -> None:
    # Arrange
    prepared = fx.prepared()
    prefix = b"stochastics.pattern.v1" + prepared.grid.fingerprint.encode() + prepared.units.content_sha256.encode()

    # Act
    document = PatternSummaryDocument.from_prepared(prepared, fx.PRODUCER)

    # Assert
    expected = [hashlib.sha256(prefix + np.asarray(p, dtype="<f8").tobytes()).hexdigest() for p in fx.depths()]
    assert document.summary["content_hash"].tolist() == expected
    assert document.pattern_table_sha256 == prepared.summary.content_sha256


def test_a_summary_from_prepared_patterns_is_their_embedded_summary_and_the_recipe_table() -> None:
    # Arrange
    for case in fx.CAPTURES.values():
        prepared, kwargs = fx.captured(case)
        recipe = generate_rainfall_frequency(**kwargs)

        # Act
        document = PatternSummaryDocument.from_prepared(prepared, fx.PRODUCER)

        # Assert
        assert document.summary.equals(prepared.summary) and document.summary.equals(recipe.patterns)
        assert document.pattern_table_sha256 == recipe.manifest.inputs["pattern_table_sha256"]
        assert document.unit_table_fingerprint == recipe.manifest.inputs["unit_table_fingerprint"]
        document.check_recipe(recipe)
        document.check_prepared(prepared)


def test_write_read_write_reproduces_every_file_byte_for_byte_and_binds_its_units(tmp_path: Path) -> None:
    # Arrange
    prepared = fx.prepared()
    units = ForcingUnitsDocument(prepared.grid, prepared.units, fx.PRODUCER)
    document = PatternSummaryDocument.from_prepared(prepared, fx.PRODUCER)

    # Act
    written = document.write(tmp_path / "first")
    restored = PatternSummaryDocument.read(tmp_path / "first", units=units)
    restored.write(tmp_path / "second")

    # Assert
    assert fx.files(tmp_path / "first") == fx.files(tmp_path / "second")
    assert set(fx.files(tmp_path / "first")) == {PATTERN_SUMMARY_MANIFEST, PATTERN_SUMMARY_MEMBER}
    assert restored.equals(document) and restored.summary.equals(prepared.summary)
    assert written["unit_table_fingerprint"] == units.unit_table_fingerprint
    assert written["grid"]["grid_fingerprint"] == units.grid_fingerprint


def test_hydrograph_rows_carry_the_grid_flow_unit() -> None:
    # Arrange
    metric = fx.grid(unit_system="Metric")

    # Act
    us = PatternSummaryDocument(fx.grid(), "c" * 64, _rows(), fx.PRODUCER)
    si = PatternSummaryDocument(metric, "c" * 64, _rows(value_unit=["mm", "m3/s"]), fx.PRODUCER)

    # Assert
    assert us.summary.rows == si.summary.rows == 2


@pytest.mark.parametrize(("make", "code"), [
    (lambda: PatternSummaryDocument(fx.grid(), "c" * 64, PatternSummaryTable.empty(), fx.PRODUCER), "empty"),
    (lambda: PatternSummaryDocument(fx.grid(), "c" * 64, _rows(value_unit=["mm", "cfs"]), fx.PRODUCER),
     "value-unit"),
    (lambda: PatternSummaryDocument(fx.grid(), "c" * 64, _rows(value_unit=["in", "m3/s"]), fx.PRODUCER),
     "value-unit"),
    (lambda: PatternSummaryDocument(fx.grid(), "c" * 64, _rows(peak_start_step=[2, 7]), fx.PRODUCER),
     "peak-window"),
    (lambda: PatternSummaryDocument(fx.grid(), "C" * 64, _rows(), fx.PRODUCER), "manifest"),
    (lambda: PatternSummaryDocument(fx.grid(), "c" * 64, _rows(weight=[1.0, 0.0]), fx.PRODUCER), "column-domain"),
], ids=["empty", "storm-unit", "flow-unit", "peak-window", "unit-fingerprint", "weight"])
def test_constructor_refuses_invalid_documents(make, code: str) -> None:
    with pytest.raises(RecipeValidationError) as error:
        make()
    assert error.value.code == code


def test_binding_refuses_units_of_another_table_or_grid(tmp_path: Path) -> None:
    # Arrange
    prepared = fx.prepared()
    PatternSummaryDocument.from_prepared(prepared, fx.PRODUCER).write(tmp_path / "summary")
    other_table = ForcingUnitsDocument(prepared.grid, fx.units(geometry=False), fx.PRODUCER)
    other_grid = ForcingUnitsDocument(fx.grid(window_steps=9), prepared.units, fx.PRODUCER)

    # Act / Assert
    for units in (other_table, other_grid):
        with pytest.raises(RecipeValidationError) as error:
            PatternSummaryDocument.read(tmp_path / "summary", units=units)
        assert error.value.code == "binding"


def test_check_prepared_refuses_patterns_whose_summary_differs() -> None:
    # Arrange
    document = PatternSummaryDocument.from_prepared(fx.prepared(), fx.PRODUCER)
    changed = fx.depths()
    changed[0, 0, 7] += 1e-12
    from stochastics.patterns import PreparedStormPatterns

    other = PreparedStormPatterns(fx.grid(), fx.units(), changed, pattern_keys=["Storm A", "Storm B", "Storm C"],
                                  weights=[1.0, 2.5, 0.5], eligible_months=fx.prepared().summary["eligible_months"])

    # Act / Assert
    with pytest.raises(RecipeValidationError) as error:
        document.check_prepared(other)
    assert error.value.code == "binding"


def test_check_recipe_refuses_a_recipe_decided_against_other_patterns() -> None:
    # Arrange
    cases = list(fx.CAPTURES.values())
    prepared, _ = fx.captured(cases[0])
    _, kwargs = fx.captured(cases[0])
    recipe = generate_rainfall_frequency(**kwargs)
    reweighted = PatternSummaryTable({**dict(prepared.summary.columns),
                                      "weight": prepared.summary["weight"] * 2.0})
    document = PatternSummaryDocument(prepared.grid, prepared.units.content_sha256, reweighted, fx.PRODUCER)

    # Act / Assert
    with pytest.raises(RecipeValidationError) as error:
        document.check_recipe(recipe)
    assert error.value.code == "binding"


@pytest.mark.parametrize(("damage", "code"), [
    (lambda d: fx.rewrite_manifest(d / PATTERN_SUMMARY_MANIFEST, lambda m: m.update(contract="stochastics.patterns")),
     "contract"),
    (lambda d: fx.rewrite_manifest(d / PATTERN_SUMMARY_MANIFEST, lambda m: m.update(version="2.1")), "contract"),
    (lambda d: fx.rewrite_manifest(d / PATTERN_SUMMARY_MANIFEST, lambda m: m.update(pattern_table_sha256="0" * 64)),
     "pattern-table"),
    (lambda d: fx.rewrite_manifest(d / PATTERN_SUMMARY_MANIFEST, lambda m: m.update(unit_table_fingerprint="d" * 64),
                                   refingerprint=False), "fingerprint"),
    (lambda d: fx.rewrite_manifest(d / PATTERN_SUMMARY_MANIFEST, lambda m: m["grid"].update(unit_system="Metric")),
     "grid"),
], ids=["contract", "major-version", "pattern-table", "tampered-field", "grid"])
def test_reader_refuses_damaged_documents(tmp_path: Path, damage, code: str) -> None:
    # Arrange
    PatternSummaryDocument.from_prepared(fx.prepared(), fx.PRODUCER).write(tmp_path / "doc")
    damage(tmp_path / "doc")

    # Act / Assert
    with pytest.raises(RecipeValidationError) as error:
        PatternSummaryDocument.read(tmp_path / "doc")
    assert error.value.code == code
