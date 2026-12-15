"""The recipe directory form: byte-identical round trips, digests, contract checks and the record-batch form."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

import recipe_fixtures as fx
from stochastics.recipe import Recipe, RecipeChunk, RecipeValidationError
from stochastics.recipe.parquet import (
    MANIFEST_FILE,
    MEMBER_FILES,
    arrow_table,
    chunk_file_name,
    from_record_batch,
    read_recipe,
    to_record_batch,
    write_recipe,
)


def _files(folder: Path) -> dict[str, bytes]:
    return {path.name: path.read_bytes() for path in sorted(folder.iterdir())}


@pytest.mark.parametrize("make", [fx.mode2_recipe, fx.full_uncertainty_recipe], ids=["mode2", "full-uncertainty"])
def test_write_read_write_reproduces_every_file_byte_for_byte(tmp_path: Path, make) -> None:
    # Arrange
    recipe: Recipe = make()

    # Act
    written = write_recipe(tmp_path / "first", recipe)
    restored = read_recipe(tmp_path / "first")
    write_recipe(tmp_path / "second", restored)

    # Assert
    assert _files(tmp_path / "first") == _files(tmp_path / "second")
    assert restored.fingerprint == recipe.fingerprint
    assert restored.manifest.to_json_bytes() == written.to_json_bytes()
    assert [c.content_sha256 for c in restored.chunks] == [c.content_sha256 for c in recipe.chunks]
    for member in MEMBER_FILES:
        assert getattr(restored, member).equals(getattr(recipe, member))
    assert (tmp_path / "first" / MANIFEST_FILE).read_bytes() == written.to_json_bytes()


def test_the_written_layout_names_every_member_and_carries_fixed_metadata(tmp_path: Path) -> None:
    # Arrange
    recipe = fx.full_uncertainty_recipe()

    # Act
    manifest = write_recipe(tmp_path / "r", recipe)

    # Assert
    names = set(_files(tmp_path / "r"))
    assert names == {MANIFEST_FILE, *MEMBER_FILES.values(), chunk_file_name(0), chunk_file_name(1)}
    assert [(c.realization_first, c.realization_last) for c in manifest.chunks] == [(0, 1), (2, 2)]
    metadata = pq.read_schema(tmp_path / "r" / chunk_file_name(1)).metadata
    document = {k.decode(): v.decode() for k, v in metadata.items() if not k.startswith(b"ARROW:")}
    assert document == {"contract": "stochastics.recipe", "version": "1.0", "recipe_fingerprint": recipe.fingerprint,
                        "member": "events", "chunk": "1"}
    side = pq.read_schema(tmp_path / "r" / "strata.parquet").metadata
    assert side[b"member"] == b"strata" and side[b"chunk"] == b"-1"
    parsed = json.loads((tmp_path / "r" / MANIFEST_FILE).read_bytes())
    assert parsed["recipe_fingerprint"] == recipe.fingerprint
    assert set(parsed["members"]) == set(MEMBER_FILES)


def test_writer_refuses_a_non_empty_directory(tmp_path: Path) -> None:
    (tmp_path / "taken").mkdir()
    (tmp_path / "taken" / "other.txt").write_text("x")
    with pytest.raises(FileExistsError):
        write_recipe(tmp_path / "taken", fx.mode2_recipe())


@pytest.mark.parametrize(("damage", "code"), [
    (lambda folder: (folder / chunk_file_name(0)).write_bytes((folder / chunk_file_name(0)).read_bytes()[:-9]),
     "member-digest"),
    (lambda folder: (folder / "strata.parquet").unlink(), "member-missing"),
    (lambda folder: (folder / MANIFEST_FILE).unlink(), "member-missing"),
    (lambda folder: (folder / MANIFEST_FILE).write_bytes(b"{not json"), "manifest"),
])
def test_reader_refuses_damaged_or_missing_files(tmp_path: Path, damage, code: str) -> None:
    # Arrange
    folder = tmp_path / "r"
    write_recipe(folder, fx.mode2_recipe())
    damage(folder)

    # Act / Assert
    with pytest.raises(RecipeValidationError) as error:
        read_recipe(folder)
    assert error.value.code == code


def test_reader_refuses_a_member_of_another_recipe(tmp_path: Path) -> None:
    # Arrange: a strata file written for another recipe, with the manifest's digests updated to match it.
    folder = tmp_path / "r"
    write_recipe(folder, fx.mode2_recipe())
    write_recipe(tmp_path / "other", fx.mode2_recipe(configuration={"bins": 3}))
    (folder / "strata.parquet").write_bytes((tmp_path / "other" / "strata.parquet").read_bytes())
    document = json.loads((folder / MANIFEST_FILE).read_bytes())
    other = json.loads((tmp_path / "other" / MANIFEST_FILE).read_bytes())
    document["members"]["strata"] = other["members"]["strata"]
    (folder / MANIFEST_FILE).write_text(json.dumps(document), encoding="utf-8")

    # Act / Assert
    with pytest.raises(RecipeValidationError) as error:
        read_recipe(folder)
    assert error.value.code == "member-metadata"


def test_record_batch_round_trip_keeps_every_bit_and_drops_unknown_columns() -> None:
    # Arrange
    chunk = fx.mode2_recipe().events()
    batch = to_record_batch(chunk)
    extended = batch.append_column("weather_note", pa.array(["dry"] * batch.num_rows))

    # Act
    restored = from_record_batch(extended)

    # Assert
    assert restored.equals(chunk)
    assert "weather_note" not in restored
    assert batch.schema.field("draw_id").nullable and not batch.schema.field("weight").nullable


def test_reader_refuses_a_known_column_of_another_arrow_type() -> None:
    batch = to_record_batch(fx.mode2_recipe().events())
    index = batch.schema.get_field_index("month")
    retyped = batch.set_column(index, "month", pa.array(batch.column(index).to_numpy().astype(np.int32)))
    with pytest.raises(RecipeValidationError) as error:
        from_record_batch(retyped)
    assert error.value.code == "parquet-type"


def test_arrow_table_of_empty_and_fixed_width_columns() -> None:
    # Arrange
    table = fx.full_uncertainty_recipe().realizations

    # Act
    arrow = arrow_table(table)

    # Assert
    assert arrow.schema.field("seasonality").type == pa.list_(pa.float64(), 12)
    np.testing.assert_array_equal(np.asarray(arrow.column("seasonality").combine_chunks().flatten()).reshape(-1, 12),
                                  table["seasonality"])
    empty = to_record_batch(RecipeChunk.empty())
    assert empty.num_rows == 0 and empty.schema.names[0] == "event_index"
