"""The standalone forcing-unit table: identity, byte-identical round trips and refusals."""

from __future__ import annotations

import hashlib
import json
import struct
from pathlib import Path

import numpy as np
import pytest

from contracts import _fixtures as fx
from stochastics.contracts import FORCING_UNITS_CONTRACT, ForcingUnitsDocument
from stochastics.contracts.forcing_units import FORCING_UNITS_MANIFEST, FORCING_UNITS_MEMBER
from stochastics.recipe import ForcingUnitTable, RecipeValidationError
from stochastics.recipe.rainfall import generate_rainfall_frequency


def _document(**changes) -> ForcingUnitsDocument:
    fields = dict(grid=fx.grid(), units=fx.units(with_source=True), producer=fx.PRODUCER)
    fields.update(changes)
    return ForcingUnitsDocument(**fields)


def _text(value: str) -> bytes:
    data = value.encode("utf-8")
    return struct.pack("<i", len(data)) + data


def test_unit_table_fingerprint_is_the_documented_byte_stream() -> None:
    # Arrange: rebuild the Section 30.7 stream with hashlib alone, column by column.
    table = fx.units(with_source=True)
    stream = _text("stochastics.recipe.table.v1") + _text("units") + struct.pack("<q", 3) + struct.pack("<i", 8)
    strings = {"unit_id": ["9f1c-upper", "9f1c-lower", "inflow-1"], "name": ["Upper", "Lower", "Inflow"],
               "kind": ["subbasin", "subbasin", "source"]}
    for name in ("unit_id", "name", "kind"):
        stream += _text(name) + _text("string") + b"".join(_text(v) for v in strings[name])
    for name, values in (("area", [30.0, 10.0, np.nan]), ("area_fraction", [0.75, 0.25, np.nan])):
        stream += _text(name) + _text("float64") + np.array(values, dtype="<f8").tobytes()
    geometry = b"\x01\x03\x00\x00\x00"
    stream += _text("geometry") + _text("binary?") + struct.pack("<i", len(geometry)) + geometry + \
        struct.pack("<i", -1) * 2
    stream += _text("crs") + _text("string?") + _text("EPSG:5070") + struct.pack("<i", -1) * 2
    stream += _text("declared_order") + _text("int32") + np.arange(3, dtype="<i4").tobytes()

    # Act
    document = _document(units=table)

    # Assert
    assert document.unit_table_fingerprint == hashlib.sha256(stream).hexdigest() == table.content_sha256


def test_write_read_write_reproduces_every_file_byte_for_byte(tmp_path: Path) -> None:
    # Arrange
    document = _document()

    # Act
    written = document.write(tmp_path / "first")
    restored = ForcingUnitsDocument.read(tmp_path / "first")
    restored.write(tmp_path / "second")

    # Assert
    assert fx.files(tmp_path / "first") == fx.files(tmp_path / "second")
    assert set(fx.files(tmp_path / "first")) == {FORCING_UNITS_MANIFEST, FORCING_UNITS_MEMBER}
    assert restored.equals(document) and restored.units.equals(document.units)
    assert restored.grid == document.grid and dict(restored.producer) == fx.PRODUCER
    assert written["document_fingerprint"] == document.fingerprint
    assert written["contract"] == FORCING_UNITS_CONTRACT and written["version"] == "1.0"
    assert written["grid"]["grid_fingerprint"] == document.grid_fingerprint
    assert np.isnan(restored.units["area"][2])


def test_fingerprints_are_the_ones_a_generated_recipe_embeds() -> None:
    # Arrange
    prepared, kwargs = fx.captured(next(iter(fx.CAPTURES.values())))
    recipe = generate_rainfall_frequency(**kwargs)

    # Act
    document = ForcingUnitsDocument(prepared.grid, prepared.units, fx.PRODUCER)

    # Assert
    assert document.unit_table_fingerprint == recipe.manifest.inputs["unit_table_fingerprint"]
    assert document.grid_fingerprint == recipe.manifest.inputs["grid_fingerprint"]
    assert prepared.summary["content_hash"][0].startswith("") and document.unit_table_fingerprint == \
        recipe.units.content_sha256
    document.check_recipe(recipe)


def test_check_recipe_refuses_another_grid_or_other_units() -> None:
    # Arrange
    _, kwargs = fx.captured(next(iter(fx.CAPTURES.values())))
    recipe = generate_rainfall_frequency(**kwargs)
    other_grid = ForcingUnitsDocument(fx.grid(window_steps=48, critical_duration_hours=6.0), recipe.units,
                                      fx.PRODUCER)
    other_units = ForcingUnitsDocument(recipe.manifest.grid, fx.units(), fx.PRODUCER)

    # Act / Assert
    for document in (other_grid, other_units):
        with pytest.raises(RecipeValidationError) as error:
            document.check_recipe(recipe)
        assert error.value.code == "binding"


@pytest.mark.parametrize(("make", "code"), [
    (lambda: _document(units=ForcingUnitTable.empty()), "empty"),
    (lambda: _document(units=ForcingUnitTable({
        "unit_id": ["a", "b"], "name": ["A", "B"], "kind": ["subbasin"] * 2, "area": [1.0, 2.0],
        "area_fraction": [0.5, 0.5], "geometry": [None, None], "crs": [None, None],
        "declared_order": [0, 1]})), "area-fraction"),
    (lambda: _document(producer={"detail": "no name"}), "manifest"),
    (lambda: _document(producer="text"), "manifest"),
], ids=["empty", "fraction-not-declared-order-quotient", "producer-without-name", "producer-not-object"])
def test_constructor_refuses_invalid_documents(make, code: str) -> None:
    with pytest.raises(RecipeValidationError) as error:
        make()
    assert error.value.code == code


def test_area_fraction_rule_uses_the_declared_order_sum() -> None:
    # Arrange: 0.1 + 0.2 + 0.3 is 0.6000000000000001 in binary64; fractions over the exact 0.6 differ.
    areas = [0.1, 0.2, 0.3]
    total = (0.1 + 0.2) + 0.3

    def table(divisor: float) -> ForcingUnitTable:
        return ForcingUnitTable({"unit_id": ["a", "b", "c"], "name": ["A", "B", "C"], "kind": ["subbasin"] * 3,
                                 "area": areas, "area_fraction": [a / divisor for a in areas],
                                 "geometry": [None] * 3, "crs": [None] * 3, "declared_order": [0, 1, 2]})

    # Act
    accepted = _document(units=table(total))

    # Assert
    assert total != 0.6 and [a / total for a in areas] != [a / 0.6 for a in areas]
    assert accepted.units.rows == 3
    with pytest.raises(RecipeValidationError) as error:
        _document(units=table(0.6))
    assert error.value.code == "area-fraction"


def _flip_byte(path: Path) -> None:
    data = bytearray(path.read_bytes())
    data[len(data) // 2] ^= 0xFF
    path.write_bytes(bytes(data))


@pytest.mark.parametrize(("damage", "code"), [
    (lambda d: fx.rewrite_manifest(d / FORCING_UNITS_MANIFEST, lambda m: m.update(contract="stochastics.recipe")),
     "contract"),
    (lambda d: fx.rewrite_manifest(d / FORCING_UNITS_MANIFEST, lambda m: m.update(version="2.0")), "contract"),
    (lambda d: fx.rewrite_manifest(d / FORCING_UNITS_MANIFEST, lambda m: m["producer"].update(name="other"),
                                   refingerprint=False), "fingerprint"),
    (lambda d: fx.rewrite_manifest(d / FORCING_UNITS_MANIFEST,
                                   lambda m: m.update(unit_table_fingerprint="0" * 64)), "unit-table"),
    (lambda d: fx.rewrite_manifest(d / FORCING_UNITS_MANIFEST,
                                   lambda m: m["grid"].update(window_steps=9)), "grid"),
    (lambda d: fx.rewrite_manifest(d / FORCING_UNITS_MANIFEST, lambda m: m.pop("grid")), "manifest"),
    (lambda d: (d / FORCING_UNITS_MANIFEST).write_bytes(b"{not json"), "manifest"),
    (lambda d: (d / FORCING_UNITS_MANIFEST).unlink(), "member-missing"),
    (lambda d: (d / FORCING_UNITS_MEMBER).unlink(), "member-missing"),
    (lambda d: _flip_byte(d / FORCING_UNITS_MEMBER), "member-digest"),
    (lambda d: fx.rewrite_manifest(d / FORCING_UNITS_MANIFEST,
                                   lambda m: m["members"]["units"].update(content_sha256="1" * 64)), "member-digest"),
], ids=["contract", "major-version", "tampered-field", "unit-fingerprint", "grid-fingerprint", "missing-field",
        "not-json", "no-manifest", "no-member", "member-bytes", "member-content"])
def test_reader_refuses_damaged_documents(tmp_path: Path, damage, code: str) -> None:
    # Arrange
    _document().write(tmp_path / "doc")
    damage(tmp_path / "doc")

    # Act / Assert
    with pytest.raises(RecipeValidationError) as error:
        ForcingUnitsDocument.read(tmp_path / "doc")
    assert error.value.code == code


def test_reader_refuses_a_member_written_for_another_document(tmp_path: Path) -> None:
    # Arrange: a valid member of another document, its digests copied into this manifest.
    _document().write(tmp_path / "a")
    _document(producer={"name": "other"}).write(tmp_path / "b")
    other = json.loads((tmp_path / "b" / FORCING_UNITS_MANIFEST).read_bytes())["members"]
    (tmp_path / "a" / FORCING_UNITS_MEMBER).write_bytes((tmp_path / "b" / FORCING_UNITS_MEMBER).read_bytes())
    fx.rewrite_manifest(tmp_path / "a" / FORCING_UNITS_MANIFEST, lambda m: m.update(members=other),
                        refingerprint=False)

    # Act / Assert
    with pytest.raises(RecipeValidationError) as error:
        ForcingUnitsDocument.read(tmp_path / "a")
    assert error.value.code == "member-metadata"


def test_reader_ignores_unknown_manifest_fields(tmp_path: Path) -> None:
    # Arrange
    document = _document()
    document.write(tmp_path / "doc")
    fx.rewrite_manifest(tmp_path / "doc" / FORCING_UNITS_MANIFEST, lambda m: m.update(future_field=[1, 2]),
                        refingerprint=False)

    # Act
    restored = ForcingUnitsDocument.read(tmp_path / "doc")

    # Assert
    assert restored.equals(document)


def test_writer_refuses_a_non_empty_directory(tmp_path: Path) -> None:
    (tmp_path / "taken").mkdir()
    (tmp_path / "taken" / "other.txt").write_text("x")
    with pytest.raises(FileExistsError):
        _document().write(tmp_path / "taken")
