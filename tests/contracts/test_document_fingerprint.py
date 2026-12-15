"""The document fingerprint covers the producer's name only: every other producer field is free provenance."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from contracts import _fixtures as fx
from stochastics.contracts import ForcingUnitsDocument, PatternsArchive, PatternSummaryDocument, RandomSlotsDocument
from stochastics.contracts.forcing_units import FORCING_UNITS_MANIFEST
from stochastics.contracts.pattern_summary import PATTERN_SUMMARY_MANIFEST
from stochastics.contracts.random_slots import RANDOM_SLOTS_MANIFEST
from stochastics.identity import canonical_json_bytes, sha256_hex
from stochastics.recipe import RandomSlotTable, RecipeValidationError

BUILD_A = {"name": "tests.contracts.export", "version": "1.0", "package_sha256": "a" * 64}
BUILD_B = {"name": "tests.contracts.export", "version": "2.0", "package_sha256": "b" * 64, "host": "linux"}
RENAMED = {"name": "tests.contracts.other", "version": "1.0", "package_sha256": "a" * 64}


def _slots() -> RandomSlotTable:
    return RandomSlotTable({"slot": ["Parameters"], "kind": ["row"], "cadence": ["realization"], "group": [None],
                            "row_count": [3], "row_weights": [[]]})


def _units(producer: dict[str, Any]) -> ForcingUnitsDocument:
    prepared = fx.prepared()
    return ForcingUnitsDocument(prepared.grid, prepared.units, producer)


def _summary(producer: dict[str, Any]) -> PatternSummaryDocument:
    return PatternSummaryDocument.from_prepared(fx.prepared(), producer)


def _slots_document(producer: dict[str, Any]) -> RandomSlotsDocument:
    return RandomSlotsDocument(_slots(), producer, "e" * 64)


TABLE_DOCUMENTS = [
    pytest.param(_units, ForcingUnitsDocument, FORCING_UNITS_MANIFEST, id="forcing-units"),
    pytest.param(_summary, PatternSummaryDocument, PATTERN_SUMMARY_MANIFEST, id="pattern-summary"),
    pytest.param(_slots_document, RandomSlotsDocument, RANDOM_SLOTS_MANIFEST, id="random-slots"),
]


@pytest.mark.parametrize(("build", "cls", "manifest_file"), TABLE_DOCUMENTS)
def test_provenance_fields_change_the_manifest_but_not_the_fingerprint(build: Any, cls: type, manifest_file: str,
                                                                       tmp_path: Path) -> None:
    # Arrange
    first, second = build(BUILD_A), build(BUILD_B)

    # Act
    first.write(tmp_path / "a")
    second.write(tmp_path / "b")
    manifest_a = (tmp_path / "a" / manifest_file).read_bytes()
    manifest_b = (tmp_path / "b" / manifest_file).read_bytes()
    restored = cls.read(tmp_path / "b")

    # Assert: one fingerprint, two manifests, each recording its own full producer.
    assert first.fingerprint == second.fingerprint
    assert manifest_a != manifest_b
    assert json.loads(manifest_a)["document_fingerprint"] == json.loads(manifest_b)["document_fingerprint"]
    assert json.loads(manifest_a)["producer"] == BUILD_A and json.loads(manifest_b)["producer"] == BUILD_B
    assert dict(restored.producer) == BUILD_B and restored.equals(first)
    assert json.loads(manifest_b)["document_fingerprint"] == fx.document_fingerprint(json.loads(manifest_b))


@pytest.mark.parametrize(("build", "cls", "manifest_file"), TABLE_DOCUMENTS)
def test_the_producer_name_enters_the_fingerprint(build: Any, cls: type, manifest_file: str, tmp_path: Path) -> None:
    # Arrange
    document = build(BUILD_A)
    document.write(tmp_path / "doc")

    # Act
    renamed = build(RENAMED)
    fx.rewrite_manifest(tmp_path / "doc" / manifest_file, lambda m: m["producer"].update(name="changed"),
                        refingerprint=False)

    # Assert
    assert renamed.fingerprint != document.fingerprint
    with pytest.raises(RecipeValidationError) as caught:
        cls.read(tmp_path / "doc")
    assert caught.value.code == "fingerprint"


@pytest.mark.parametrize(("build", "cls", "manifest_file"), TABLE_DOCUMENTS)
def test_editing_provenance_in_a_written_manifest_keeps_it_readable(build: Any, cls: type, manifest_file: str,
                                                                    tmp_path: Path) -> None:
    # Arrange
    document = build(BUILD_A)
    document.write(tmp_path / "doc")

    # Act: change a provenance field without recomputing the fingerprint.
    fx.rewrite_manifest(tmp_path / "doc" / manifest_file, lambda m: m["producer"].update(package_sha256="c" * 64),
                        refingerprint=False)
    restored = cls.read(tmp_path / "doc")

    # Assert
    assert restored.fingerprint == document.fingerprint
    assert restored.producer["package_sha256"] == "c" * 64


def test_archive_provenance_changes_the_bytes_but_not_the_fingerprint(tmp_path: Path) -> None:
    # Arrange
    prepared = fx.prepared()
    first, second = PatternsArchive(prepared, BUILD_A), PatternsArchive(prepared, BUILD_B)

    # Act
    path_a, path_b = first.write(tmp_path / "a.npz"), second.write(tmp_path / "b.npz")
    manifest_a, arrays_a = fx.archive_members(path_a)
    manifest_b, arrays_b = fx.archive_members(path_b)
    restored = PatternsArchive.read(path_b)

    # Assert
    assert first.fingerprint == second.fingerprint != PatternsArchive(prepared, RENAMED).fingerprint
    assert path_a.read_bytes() != path_b.read_bytes()
    assert manifest_a["producer"] == BUILD_A and manifest_b["producer"] == BUILD_B
    assert manifest_a["document_fingerprint"] == manifest_b["document_fingerprint"] == fx.document_fingerprint(
        manifest_b)
    assert all(np.array_equal(arrays_a[name], arrays_b[name]) for name in arrays_a)
    assert dict(restored.producer) == BUILD_B and restored.equals(first)


def test_document_fingerprint_matches_the_documented_rule() -> None:
    # Arrange
    document = _units(BUILD_B)

    # Act
    decision = document._decision_document()

    # Assert: the hashlib recomputation reduces the producer to its name; the full producer gives another digest.
    assert decision["producer"] == BUILD_B
    assert document.fingerprint == fx.document_fingerprint(decision)
    assert document.fingerprint != sha256_hex(canonical_json_bytes(decision))
