"""The standalone random-slot declaration: verbatim names, groups, row slots, round trips and refusals."""

from __future__ import annotations

from pathlib import Path

import pytest

from contracts import _fixtures as fx
from stochastics.contracts import RandomSlotsDocument
from stochastics.contracts.random_slots import RANDOM_SLOTS_MANIFEST, RANDOM_SLOTS_MEMBER
from stochastics.recipe import RandomSlotTable, RecipeValidationError
from stochastics.recipe.rainfall import generate_rainfall_frequency

TOKEN = "3f" + "0" * 60 + "a1"


def _slots(**changes) -> RandomSlotTable:
    columns = {"slot": [f"StartingPool:{TOKEN}#0", f"StartingPool:{TOKEN}#1", f"ReservoirUncertainty:{TOKEN}#0",
                        "Parameters", "JunctionRating:Bé#0"],
               "kind": ["uniform", "uniform", "seed", "row", "percentile"],
               "cadence": ["event", "event", "event", "realization", "realization"],
               "group": ["StartingPools", "StartingPools", None, None, None],
               "row_count": [-1, -1, -1, 3, -1], "row_weights": [[], [], [], [0.5, 0.25, 0.25], []]}
    columns.update(changes)
    return RandomSlotTable(columns)


def test_write_read_write_reproduces_every_file_and_every_name_byte_for_byte(tmp_path: Path) -> None:
    # Arrange
    document = RandomSlotsDocument(_slots(), fx.PRODUCER, "e" * 64)

    # Act
    written = document.write(tmp_path / "first")
    restored = RandomSlotsDocument.read(tmp_path / "first")
    restored.write(tmp_path / "second")

    # Assert
    assert fx.files(tmp_path / "first") == fx.files(tmp_path / "second")
    assert set(fx.files(tmp_path / "first")) == {RANDOM_SLOTS_MANIFEST, RANDOM_SLOTS_MEMBER}
    assert restored.equals(document)
    assert [s.encode() for s in restored.slots["slot"].tolist()] == [s.encode() for s in _slots()["slot"].tolist()]
    assert restored.slots["row_weights"][3].tolist() == [0.5, 0.25, 0.25]
    assert written["slot_table_sha256"] == _slots().content_sha256
    assert written["model_configuration_hash"] == "e" * 64


def test_an_empty_declaration_is_valid(tmp_path: Path) -> None:
    # Arrange
    document = RandomSlotsDocument(RandomSlotTable.empty(), fx.PRODUCER)

    # Act
    document.write(tmp_path / "empty")
    restored = RandomSlotsDocument.read(tmp_path / "empty")

    # Assert
    assert restored.slots.rows == 0 and restored.model_configuration_hash is None and restored.equals(document)


@pytest.mark.parametrize("name", list(fx.SLOT_CAPTURES))
def test_slot_declarations_bind_to_the_recipe_that_drives_them(tmp_path: Path, name: str) -> None:
    # Arrange: model-held slot names with their content tokens.
    case = fx.SLOT_CAPTURES[name]
    slots = fx.captured_slots(case)
    _, kwargs = fx.captured(next(iter(fx.CAPTURES.values())))
    kwargs.update(slots=slots, master_seed=case["seed"], model_configuration_hash=case["configuration_hash"])
    recipe = generate_rainfall_frequency(**kwargs)

    # Act
    RandomSlotsDocument(slots, fx.PRODUCER, case["configuration_hash"]).write(tmp_path / name)
    restored = RandomSlotsDocument.read(tmp_path / name)

    # Assert
    restored.check_recipe(recipe)
    assert restored.slot_table_sha256 == recipe.manifest.inputs["slot_table_sha256"]
    assert restored.slots["slot"].tolist() == [entry["slot"] for entry in case["slots"]]


def test_check_recipe_refuses_another_model_configuration_or_other_slots() -> None:
    # Arrange
    case = fx.SLOT_CAPTURES["Comonotonic"]
    slots = fx.captured_slots(case)
    _, kwargs = fx.captured(next(iter(fx.CAPTURES.values())))
    kwargs.update(slots=slots, master_seed=case["seed"], model_configuration_hash=case["configuration_hash"])
    recipe = generate_rainfall_frequency(**kwargs)
    other_model = RandomSlotsDocument(slots, fx.PRODUCER, "0" * 64)
    other_slots = RandomSlotsDocument(fx.captured_slots(fx.SLOT_CAPTURES["Independent"]), fx.PRODUCER)

    # Act / Assert
    for document in (other_model, other_slots):
        with pytest.raises(RecipeValidationError) as error:
            document.check_recipe(recipe)
        assert error.value.code == "binding"


@pytest.mark.parametrize(("make", "code"), [
    (lambda: RandomSlotsDocument(_slots(kind=["uniform", "seed", "seed", "row", "percentile"]), fx.PRODUCER),
     "slot-group"),
    (lambda: RandomSlotsDocument(_slots(cadence=["event", "realization", "event", "realization", "realization"]),
                                 fx.PRODUCER), "slot-group"),
    (lambda: RandomSlotsDocument(_slots(group=["", None, None, None, None]), fx.PRODUCER), "slot-group"),
    (lambda: RandomSlotsDocument(_slots(), fx.PRODUCER, "not-a-hash"), "manifest"),
    (lambda: RandomSlotsDocument(_slots(), {"name": ""}), "manifest"),
    (lambda: RandomSlotsDocument(_slots(row_count=[-1, -1, -1, 2, -1]), fx.PRODUCER), "column-domain"),
    (lambda: RandomSlotsDocument(_slots(slot=["a", "a", "b", "c", "d"]), fx.PRODUCER), "slot-names"),
], ids=["group-kind", "group-cadence", "empty-group", "configuration-hash", "producer", "row-weights",
        "duplicate-name"])
def test_constructor_refuses_invalid_declarations(make, code: str) -> None:
    with pytest.raises(RecipeValidationError) as error:
        make()
    assert error.value.code == code


@pytest.mark.parametrize(("damage", "code"), [
    (lambda d: fx.rewrite_manifest(d / RANDOM_SLOTS_MANIFEST, lambda m: m.update(contract="stochastics.recipe")),
     "contract"),
    (lambda d: fx.rewrite_manifest(d / RANDOM_SLOTS_MANIFEST, lambda m: m.update(version="0.9")), "contract"),
    (lambda d: fx.rewrite_manifest(d / RANDOM_SLOTS_MANIFEST, lambda m: m.update(slot_table_sha256="0" * 64)),
     "slot-table"),
    (lambda d: fx.rewrite_manifest(d / RANDOM_SLOTS_MANIFEST, lambda m: m.update(model_configuration_hash=None),
                                   refingerprint=False), "fingerprint"),
    (lambda d: fx.rewrite_manifest(d / RANDOM_SLOTS_MANIFEST, lambda m: m.pop("model_configuration_hash")),
     "manifest"),
], ids=["contract", "major-version", "slot-table", "tampered-field", "missing-field"])
def test_reader_refuses_damaged_documents(tmp_path: Path, damage, code: str) -> None:
    # Arrange
    RandomSlotsDocument(_slots(), fx.PRODUCER, "e" * 64).write(tmp_path / "doc")
    damage(tmp_path / "doc")

    # Act / Assert
    with pytest.raises(RecipeValidationError) as error:
        RandomSlotsDocument.read(tmp_path / "doc")
    assert error.value.code == code
