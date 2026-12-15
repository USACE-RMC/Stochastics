"""The optional watershed block of a recipe's configuration: its name, the SHA-256 of its geometry file and its CRS.

A recipe without the block reads as before. A malformed block is refused when the manifest is built, so a recipe read
from disk is checked too. The study geometry step records the study's watershed in ``geometry.npz``, and
``compose_study_recipe`` writes the block from it.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from recipe.study_bundle_cases import GRID_DECLARATION
from recipe.study_bundle_cases import grid as bundle_grid
from recipe.study_bundle_cases import write_bundle
from recipe_fixtures import manifest, mode2_recipe
from stochastics.recipe import RecipeValidationError
from stochastics.recipe.watershed import WATERSHED, WatershedRecord, watershed_record, with_watershed

SHA = "0123456789abcdef" * 4
BLOCK = {"name": "basin.geojson", "sha256": SHA, "crs": "EPSG:4326"}
SQUARE = {"type": "FeatureCollection", "features": [{"type": "Feature", "properties": {"name": "basin"}, "geometry": {
    "type": "Polygon", "coordinates": [[[-122.0, 47.0], [-121.9, 47.0], [-121.9, 47.1], [-122.0, 47.1], [-122.0, 47.0]]]}}]}


def _anchor(folder: Path, record: WatershedRecord) -> None:
    """Add the watershed record to a fixture bundle's ``geometry.npz``, as the study geometry step writes it."""
    with np.load(folder / "geometry.npz") as data:
        arrays = dict(data)
    np.savez(folder / "geometry.npz", **(arrays | record.to_arrays()))


def test_a_recipe_without_the_block_has_no_watershed() -> None:
    recipe = mode2_recipe()
    assert WATERSHED not in recipe.manifest.configuration
    assert WatershedRecord.of(recipe) is None


def test_a_recipe_with_the_block_reads_back_through_its_directory(tmp_path: Path) -> None:
    from stochastics.recipe.parquet import read_recipe, write_recipe

    recipe = with_watershed(mode2_recipe(), WatershedRecord(**BLOCK))
    write_recipe(tmp_path / "recipe", recipe)
    back = read_recipe(tmp_path / "recipe")
    assert dict(back.manifest.configuration[WATERSHED]) == BLOCK
    assert WatershedRecord.of(back) == WatershedRecord(**BLOCK)
    assert back.fingerprint == recipe.fingerprint != mode2_recipe().fingerprint


@pytest.mark.parametrize("block", [
    "basin", ["basin"], {}, {k: v for k, v in BLOCK.items() if k != "crs"}, BLOCK | {"area": 1.0},
    BLOCK | {"name": ""}, BLOCK | {"name": 3}, BLOCK | {"name": "data/basin.geojson"}, BLOCK | {"name": "data\\basin.geojson"},
    BLOCK | {"crs": ""}, BLOCK | {"crs": None},
    BLOCK | {"sha256": SHA.upper()}, BLOCK | {"sha256": SHA[:-1]}, BLOCK | {"sha256": "g" * 64},
])
def test_a_malformed_block_is_refused(block) -> None:
    configuration = {"within_bin_rule": "UniformInVariate", "bins": 2, WATERSHED: block}
    with pytest.raises(RecipeValidationError, match="watershed") as raised:
        manifest(configuration=configuration)
    assert raised.value.code == "watershed"


def test_the_record_of_a_geojson_file_is_its_name_bytes_and_crs(tmp_path: Path) -> None:
    path = tmp_path / "basin.geojson"
    path.write_text(json.dumps(SQUARE), encoding="utf-8")
    record = watershed_record(path)
    assert record.name == "basin.geojson"
    assert record.sha256 == hashlib.sha256(path.read_bytes()).hexdigest()
    assert record.crs == "EPSG:4326"


def test_a_geojson_legacy_crs_member_is_not_the_crs_the_study_reads(tmp_path: Path) -> None:
    # The study's GeoJSON reader reads longitude and latitude (RFC 7946) whatever a legacy crs member says.
    path = tmp_path / "basin.geojson"
    path.write_text(json.dumps(SQUARE | {"crs": {"type": "name", "properties": {"name": "EPSG:3857"}}}), encoding="utf-8")
    assert watershed_record(path).crs == "EPSG:4326"


def test_a_geopackage_is_read_in_its_layers_srs(tmp_path: Path) -> None:
    import sqlite3
    from contextlib import closing

    from stochastics.recipe.watershed import watershed_crs

    path = tmp_path / "basin.gpkg"
    with closing(sqlite3.connect(path)) as connection:
        connection.execute("create table gpkg_geometry_columns (table_name text, column_name text, srs_id integer)")
        connection.execute("insert into gpkg_geometry_columns values ('basin', 'geom', 5070)")
        connection.commit()
    assert watershed_crs(path) == "EPSG:5070"
    with closing(sqlite3.connect(path)) as connection:
        connection.execute("insert into gpkg_geometry_columns values ('other', 'geom', 4326)")
        connection.commit()
    with pytest.raises(ValueError, match="exactly one feature layer"):
        watershed_crs(path)


def test_the_bundle_geometry_reads_the_record_whole_or_not_at_all(tmp_path: Path) -> None:
    from stochastics.recipe.study import read_bundle_geometry

    folder = write_bundle(tmp_path, arm="sop-v1")
    assert read_bundle_geometry(folder / "geometry.npz", bundle_grid()).watershed_record is None
    with np.load(folder / "geometry.npz") as data:
        arrays = dict(data)
    np.savez(folder / "geometry.npz", **arrays, watershed_name=np.array("basin.geojson"))
    with pytest.raises(ValueError, match="watershed_sha256"):
        read_bundle_geometry(folder / "geometry.npz", bundle_grid())
    record = WatershedRecord(**BLOCK)
    _anchor(folder, record)
    assert read_bundle_geometry(folder / "geometry.npz", bundle_grid()).watershed_record == record


@pytest.mark.parametrize(("arm", "layout", "count"), [("sop-v1", "naive", {"years": 2}),
                                                     ("sop-v2", "importance", {"events": 12})])
def test_the_composer_writes_the_block_and_changes_no_decision(tmp_path: Path, arm: str, layout: str,
                                                               count: dict) -> None:
    from stochastics.recipe.study import compose_study_recipe, read_study_bundle

    # Arrange: two copies of one bundle, one of whose geometry records the study's watershed.
    plain = read_study_bundle(write_bundle(tmp_path / "plain", arm=arm))
    folder = write_bundle(tmp_path / "anchored", arm=arm)
    record = WatershedRecord(**BLOCK)
    _anchor(folder, record)
    anchored = read_study_bundle(folder)

    # Act
    without = compose_study_recipe(plain, layout=layout, grid=GRID_DECLARATION, master_seed=7, **count)
    with_block = compose_study_recipe(anchored, layout=layout, grid=GRID_DECLARATION, master_seed=7, **count)

    # Assert: the recipe and its routing view carry the block, and every event column is the same.
    for composed, view in ((without, False), (with_block, True)):
        for recipe in (composed.recipe, composed.routed):
            assert (WatershedRecord.of(recipe) == record) if view else (WATERSHED not in recipe.manifest.configuration)
    for left, right in ((with_block.recipe, without.recipe), (with_block.routed, without.routed)):
        a, b = left.events(), right.events()
        assert a.names == b.names
        for name in a.names:
            assert np.array_equal(np.asarray(a[name]), np.asarray(b[name]), equal_nan=a[name].dtype.kind == "f"), name
