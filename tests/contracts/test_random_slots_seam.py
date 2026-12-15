"""The random-slot declaration's ``per_event_seam``: absent unless true, fingerprinted only when true, echoed."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from contracts import _fixtures as fx
from stochastics.contracts import RandomSlotsDocument
from stochastics.contracts.random_slots import RANDOM_SLOTS_MANIFEST
from stochastics.recipe import RandomSlotTable, RecipeValidationError
from stochastics.recipe.rainfall import generate_rainfall_frequency

TOKEN = "3f" + "0" * 60 + "a1"


def _slots() -> RandomSlotTable:
    return RandomSlotTable({"slot": [f"StartingPool:{TOKEN}#0", "Parameters"], "kind": ["uniform", "row"],
                            "cadence": ["event", "realization"], "group": [None, None], "row_count": [-1, 3],
                            "row_weights": [[], []]})


def test_a_declaration_without_the_seam_keeps_its_manifest_and_fingerprint(tmp_path: Path) -> None:
    # Arrange
    plain = RandomSlotsDocument(_slots(), fx.PRODUCER, "e" * 64)
    explicit = RandomSlotsDocument(_slots(), fx.PRODUCER, "e" * 64, per_event_seam=False)

    # Act
    plain.write(tmp_path / "plain")
    explicit.write(tmp_path / "explicit")

    # Assert
    assert fx.files(tmp_path / "plain") == fx.files(tmp_path / "explicit")
    manifest = json.loads((tmp_path / "plain" / RANDOM_SLOTS_MANIFEST).read_text(encoding="utf-8"))
    assert "per_event_seam" not in manifest
    assert plain.fingerprint == explicit.fingerprint


def test_the_seam_enters_the_manifest_and_fingerprint_and_round_trips(tmp_path: Path) -> None:
    # Arrange
    seam = RandomSlotsDocument(_slots(), fx.PRODUCER, "e" * 64, per_event_seam=True)

    # Act
    seam.write(tmp_path / "seam")
    restored = RandomSlotsDocument.read(tmp_path / "seam")

    # Assert
    manifest = json.loads((tmp_path / "seam" / RANDOM_SLOTS_MANIFEST).read_text(encoding="utf-8"))
    assert manifest["per_event_seam"] is True
    assert seam.fingerprint != RandomSlotsDocument(_slots(), fx.PRODUCER, "e" * 64).fingerprint
    assert restored.per_event_seam is True and restored.equals(seam)
    with pytest.raises(RecipeValidationError):
        RandomSlotsDocument(_slots(), fx.PRODUCER, per_event_seam=1)  # type: ignore[arg-type]


def test_check_recipe_requires_the_echo() -> None:
    # Arrange: a Mode 2 recipe, which records no seam.
    case = next(iter(fx.SLOT_CAPTURES.values()))
    slots = fx.captured_slots(case)
    _, kwargs = fx.captured(next(iter(fx.CAPTURES.values())))
    kwargs.update(slots=slots, master_seed=case["seed"])
    recipe = generate_rainfall_frequency(**kwargs)

    # Act / Assert
    RandomSlotsDocument(slots, fx.PRODUCER).check_recipe(recipe)
    with pytest.raises(RecipeValidationError) as error:
        RandomSlotsDocument(slots, fx.PRODUCER, per_event_seam=True).check_recipe(recipe)
    assert error.value.code == "binding"
