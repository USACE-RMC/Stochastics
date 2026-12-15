"""A study's options from its file to its steps: the schema read and checked at load, the basin inputs, and every option the rainfall path wires.

The schema itself, its defaults, flat keys, round trips and refusals, is tested in Stochastics (``tests/recipe/test_options.py``); these
tests hold what the predecessor package does with it.
"""

from __future__ import annotations

import json
import re
from datetime import datetime
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("stochastics")

from stochastics.gridded.assemble import CatalogGrid, StormBlock
from stochastics.catalog.blob import BlobProvenance, write_blob
from test_study_sst_steps import write_catalog, write_geometry, write_record

from stochastics.study.setup import BasinSetup
from stochastics.study.sst import SstRecipe, recipe_record
from stochastics.study.sst_run import Step, run_study
from stochastics.study.sst_steps import (
    STEPS,
    common,
    erl,
    geometry,
    grids,
    measure,
    normal,
    qaqc,
    tables,
)
from stochastics.study.sst_study import BASIN_SCALE, ErlMeasureSettings, SstStudy

STUDIES = Path(__file__).resolve().parent / "fixtures" / "studies"
STEP = {s.name: s for s in STEPS}
EARLIER = {"arrival": "poisson", "arrival_rate": None, "critical_duration_hours": 72.0, "erl": "computed", "initial_conditions": "per-year", "normal_grid": "default",
           "state_pool": "all-days", "storm_law": "seasonal", "temperature": "co-transposed", "uncertainty": "storm-rate"}
"""The recipe record of a default study before the options schema."""


def write_file(tmp_path, **keys) -> Path:
    catalog = tmp_path / "study.catalog"
    catalog.write_bytes(b"blob")
    document = {"name": "test", "basin": {"basin": "Test Basin", "short_name": "Test", "record": "AORC", "record_period": "1980-2024", "record_years": 45},
                "watershed": "basin.geojson", "domain": "domain.geojson", "data_dir": "data", "out_dir": "out", "catalog": "study.catalog"} | keys
    path = tmp_path / "study.json"
    path.write_text(json.dumps(document), "utf-8")
    return path


STUDY_FILES = sorted(STUDIES.glob("*.json"))
"""Study files of the shapes real studies take: the flat keys only, a recipe section naming the normal grid, and a top-level
Hamon coefficient beside the supplied-geometry and record keys."""


def test_the_study_fixtures_are_present():
    assert [p.name for p in STUDY_FILES] == ["aorc-normal-grid.json", "flat-keys.json", "hamon-coefficient.json"]


@pytest.mark.parametrize("path", STUDY_FILES, ids=[p.stem for p in STUDY_FILES])
def test_every_study_file_loads_with_todays_recipe(path, tmp_path, monkeypatch):
    # Arrange: the file's own keys, with a catalog that exists here and its machine-local folders set.
    text = path.read_text("utf-8")
    for variable in set(re.findall(r"\$\{(\w+)\}", text)):
        monkeypatch.setenv(variable, str(tmp_path / variable))
    document = json.loads(text)
    catalog = tmp_path / "x.catalog"
    catalog.write_bytes(b"blob")
    document["catalog"] = str(catalog)
    copy = tmp_path / path.name
    copy.write_text(json.dumps(document), "utf-8")

    # Act
    study = SstStudy.from_file(copy)

    # Assert: the flat choices earlier programs recorded, nothing beyond them, and the Hamon coefficient the file names.
    expected = EARLIER | {"normal_grid": document.get("recipe", {}).get("normal_grid", "default")}
    assert recipe_record(study.recipe) == expected
    assert study.hamon_coefficient == document.get("hamon_coefficient", 0.0065)
    assert study.stack.name == "aorc-grid" and study.qaqc is None and study.checks is None


def test_a_study_file_reads_sections_beside_the_flat_keys(tmp_path):
    # Act
    study = SstStudy.from_file(write_file(tmp_path, recipe={"storm_law": "exposure", "normal_grid": {"source": "aorc-ari", "return_period": 10, "smoothing": 15},
                                                            "arrivals": {"rate": "counted"}, "critical_duration_hours": 48,
                                                            "initial_conditions": {"mode": "per-event", "window": "date", "half_width_days": 20}}))

    # Assert
    recipe = study.recipe
    assert recipe.storm_law == "exposure" and recipe.normal_grid.name == "aorc-10" and recipe.normal_grid.smoothing == 15.0
    assert recipe.arrivals.rate == "counted" and recipe.initial_conditions.half_width_days == 20.0
    assert study.duration_hours == 48 and study.stack.name == "aorc-grid-48h"
    assert recipe_record(recipe)["options"] == {"normal_grid": {"smoothing": 15.0}, "arrivals": {"rate": "counted"},
                                                "initial_conditions": {"window": "date", "half_width_days": 20.0}}


def test_a_top_level_hamon_coefficient_moves_into_the_recipe_and_a_second_one_must_agree(tmp_path):
    # Act
    study = SstStudy.from_file(write_file(tmp_path, hamon_coefficient=0.006))

    # Assert
    assert study.recipe.temperature.hamon_coefficient == study.hamon_coefficient == 0.006
    assert "options" not in recipe_record(study.recipe)
    assert SstStudy.from_file(write_file(tmp_path, hamon_coefficient=0.006, recipe={"temperature": {"hamon_coefficient": 0.006}})).hamon_coefficient == 0.006
    with pytest.raises(ValueError, match="disagree"):
        SstStudy.from_file(write_file(tmp_path, hamon_coefficient=0.006, recipe={"temperature": {"hamon_coefficient": 0.007}}))


@pytest.mark.parametrize(("recipe", "message"), [
    ({"domain": {"method": "grow", "experimental": True}}, "grow builds the domain in the domain step from domain_source"),
    ({"domain": {"method": "slam", "slam": {"target_area_ratio": 20}}}, "slam builds the domain in the domain step"),
    ({"arrivals": {"process": "block"}}, "block: a synthetic-year layout, not a count law"),
    ({"normal_grid": {"source": "aorc-mean", "return_period": 2}}, "has no return period"),
    ({"storm_law": "uniform"}, "storm_sampling.law"),
    ({"arrival": "coupled"}, "annual-beta or bootstrap"),
    # A parametric study would read its curves from the parent; the rainfall path measures the catalog.
    ({"sampling": {"design": "parametric"}, "parent": {"kind": "user", "user": {"form": "pot-gpd", "threshold": 1, "scale": 0.5,
                                                                              "shape": 0.1, "rate": 5}}}, "sampling.design parametric"),
])
def test_a_study_refuses_at_load_what_the_rainfall_path_cannot_run(tmp_path, recipe, message):
    with pytest.raises(ValueError, match=message):
        SstStudy.from_file(write_file(tmp_path, recipe=recipe))


@pytest.mark.parametrize("recipe", [
    {"arrivals": {"process": "negative-binomial"}},
    {"arrival": "coupled", "uncertainty": {"method": "annual-beta"}},
    # The routed designs sample the law the exact measure reads, so the rainfall path runs them as exact.
    {"sampling": {"design": "importance"}},
    {"sampling": {"design": "stratified"}},
    {"sampling": {"design": "monte-carlo"}},
    {"parent": {"kind": "user", "user": {"form": "pot-gpd", "threshold": 1, "scale": 0.5, "shape": 0.1, "rate": 5}}},
    {"parent": {"kind": "catalog-poisson-gpd", "threshold": 1.0, "experimental": True}},
    {"storm_sampling": {"law": "non-seasonal"}, "uncertainty": {"method": "bootstrap"}},
    {"storm_sampling": {"law": "non-seasonal"}, "uncertainty": {"method": "jackknife", "experimental": True}},
    # The catalog limits under every count law and under the seasonal storm law (formerly refused).
    {"arrivals": {"process": "negative-binomial"}, "uncertainty": {"method": "bootstrap"}},
    {"arrival": "coupled", "uncertainty": {"method": "bootstrap"}},
    {"uncertainty": {"method": "bootstrap"}},
    {"uncertainty": {"method": "bootstrap", "count_law": "fixed-shape", "selection_weights": "fixed"}},
    {"arrivals": {"process": "empirical"}, "uncertainty": {"method": "jackknife", "experimental": True}},
])
def test_count_laws_parents_and_catalog_limits_load(tmp_path, recipe):
    # Act / Assert: what the rainfall path now reads loads, and nothing of it is refused.
    from stochastics.study.sst import refused_options

    assert refused_options(SstStudy.from_file(write_file(tmp_path, recipe=recipe)).recipe) == {}


@pytest.mark.parametrize(("keys", "message"), [
    ({"watershed": "basin.txt"}, "not a polygon file"),
    ({"subbasins": "subbasins.csv"}, "neither a folder"),
    ({"subbasin_field": "HUC12"}, "has no sub-basins"),
    ({"subbasins": "subbasins", "subbasin_field": "HUC12"}, "folder of GeoJSON"),
])
def test_a_basin_input_the_steps_cannot_read_is_refused(tmp_path, keys, message):
    with pytest.raises(ValueError, match=message):
        SstStudy.from_file(write_file(tmp_path, **keys))


def test_a_sub_basin_file_is_labelled_by_name_unless_the_study_names_a_field(tmp_path):
    assert SstStudy.from_file(write_file(tmp_path, subbasins="subbasins.shp")).subbasin_field == "name"
    study = SstStudy.from_file(write_file(tmp_path, watershed="basin.shp", subbasins="subbasins.gpkg", subbasin_field="HUC12"))
    assert study.subbasins_file and study.subbasin_field == "HUC12"
    assert STEP["geometry"].settings(study) == {"subbasin_field": "HUC12"}
    assert STEP["geometry"].settings(SstStudy.from_file(write_file(tmp_path))) is None


def test_the_erl_measure_block_sets_the_measures_seed_and_draws_and_enters_its_digest_only_when_changed(tmp_path):
    # Act
    study = SstStudy.from_file(write_file(tmp_path, erl_measure={"seed": 5, "splits": 10, "resamples": 20, "jackknife": 10}))
    partial = SstStudy.from_file(write_file(tmp_path, erl_measure={"splits": 30}))
    plain = SstStudy.from_file(write_file(tmp_path))
    empty = SstStudy.from_file(write_file(tmp_path, erl_measure={}))

    # Assert: the defaults are the measure's module defaults, and a default block leaves the step's digest as before.
    assert study.erl_measure == ErlMeasureSettings(seed=5, splits=10, resamples=20, jackknife=10)
    assert partial.erl_measure == ErlMeasureSettings(splits=30) and plain.erl_measure == empty.erl_measure == ErlMeasureSettings()
    assert (erl.SEED, erl.SPLITS, erl.SAMPLING_DRAWS, erl.JACKKNIFE_DRAWS) == (2032, 60, 150, 120)
    assert STEP["erl"].settings(study)["erl_measure"] == {"seed": 5, "splits": 10, "resamples": 20, "jackknife": 10}
    assert STEP["erl"].settings(plain) == STEP["erl"].settings(empty) == STEP["measure"].settings(plain)


@pytest.mark.parametrize(("block", "message"), [
    ({"seeds": 5}, r"Unknown erl_measure keys: \['seeds'\]"),
    ({"seed": -1}, "erl_measure.seed must be a whole number, at least 0"),
    ({"splits": 0}, "erl_measure.splits must be a whole number, at least 1"),
    ({"resamples": 2.5}, "erl_measure.resamples must be a whole number"),
    ({"jackknife": True}, "erl_measure.jackknife must be a whole number"),
    ([5, 10], "erl_measure must be an object"),
])
def test_an_erl_measure_block_out_of_range_or_with_an_unknown_key_is_refused(tmp_path, block, message):
    with pytest.raises(ValueError, match=message):
        SstStudy.from_file(write_file(tmp_path, erl_measure=block))


def test_the_measures_keys_under_sampling_rainfall_are_refused_naming_the_erl_measure_block(tmp_path):
    # Arrange: an earlier study file that set the measure's seed and draws in the recipe.
    path = write_file(tmp_path, recipe={"sampling": {"rainfall": {"seed": 7, "erl_seed": 5, "erl_jackknife": 10}}})

    # Act / Assert: refused, never moved silently, with each key's new place named.
    with pytest.raises(ValueError, match=r"top-level erl_measure block \(recipe\.sampling\.rainfall\.erl_jackknife -> erl_measure\.jackknife, "
                                         r"recipe\.sampling\.rainfall\.erl_seed -> erl_measure\.seed\)"):
        SstStudy.from_file(path)


def test_a_setting_enters_its_steps_digest_only_when_it_is_not_the_default(tmp_path):
    # Arrange
    plain = SstStudy.from_file(write_file(tmp_path))
    changed = SstStudy.from_file(write_file(tmp_path, recipe={"critical_duration_hours": 48, "normal_grid": {"source": "atlas14", "return_period": 50, "smoothing": 10}}))

    # Act / Assert
    assert STEP["aorc_stack"].settings(plain) == {"years": (1980, 2024)} and STEP["record"].settings(plain) == {"years": (1980, 2024)}
    assert STEP["normal_grid"].settings(plain) == {"years": (1980, 2024), "atlas14_sha256": None, "atlas14_cut": None, "smoothing": "split-year"}
    assert STEP["aorc_stack"].settings(changed)["critical_duration_hours"] == 48.0
    assert STEP["normal_grid"].settings(changed) | {} == {"years": (1980, 2024), "atlas14_sha256": None, "atlas14_cut": None, "smoothing": 10.0,
                                                         "atlas14_return_period": 50.0, "critical_duration_hours": 48.0}
    assert STEP["measure"].settings(plain)["recipe"] == {k: v for k, v in EARLIER.items() if k != "critical_duration_hours"}
    assert STEP["measure"].settings(changed)["recipe"]["critical_duration_hours"] == 48.0


def test_temperature_off_skips_the_meteorology_and_another_duration_the_gages(tmp_path):
    # Arrange
    off = SstStudy.from_file(write_file(tmp_path, recipe={"temperature": {"mode": "none", "pet": "none"}}, temperature="t.catalog"))
    longer = SstStudy.from_file(write_file(tmp_path, recipe={"critical_duration_hours": 96},
                                           gage_reference={"ghcn_dir": "g", "prism_normal": "p.tif", "prism_dem": "d.bil"}))

    # Act / Assert
    assert STEP["meteorology"].skip(off) == "the recipe sets temperature none"
    assert "96 hours" in STEP["gage_reference"].skip(longer)


def tiny_catalog(path: Path, hours: int = 72, rows: int = 20, columns: int = 20) -> None:
    grid = CatalogGrid(1_000_000.0, 1_000_000.0, 4000.0, 4000.0, rows=rows, columns=columns, crs_token="EPSG:5070")
    block = np.full((hours, rows, columns), 0.01, dtype=np.float32)
    storm = StormBlock(datetime(2000, 6, 1), block, footprint_row=0, footprint_column=0, source_row=5, source_column=5, source_basin_average_depth=0.7,
                       exposure_years=45.0)
    write_blob(path, grid, [storm], 45.0, provenance=BlobProvenance(selection="one storm"), duration_hours=float(hours), data_valid=np.ones((rows, columns), dtype=bool))


def write_polygons(tmp_path: Path) -> dict[str, Path]:
    """Write two sub-basins and their watershed as shapefiles and as GeoJSON, in longitude and latitude, and a domain over the grid."""
    shapely = pytest.importorskip("shapely")
    raw = pytest.importorskip("pyogrio.raw")
    from pyproj import Transformer

    to_degrees = Transformer.from_crs("EPSG:5070", "EPSG:4326", always_xy=True)

    def degrees(box):
        return shapely.transform(box, lambda xy: np.column_stack(to_degrees.transform(xy[:, 0], xy[:, 1])))

    parts = [degrees(shapely.box(1_010_000, 1_010_000, 1_030_000, 1_046_000)), degrees(shapely.box(1_030_000, 1_010_000, 1_053_000, 1_046_000))]
    whole = degrees(shapely.box(1_000_000, 1_000_000, 1_080_000, 1_080_000))
    out = {"sub_shp": tmp_path / "subbasins.shp", "basin_shp": tmp_path / "basin.shp", "folder": tmp_path / "subbasins", "basin_json": tmp_path / "basin.geojson",
           "domain": tmp_path / "domain.geojson"}
    wkb = np.array([shapely.to_wkb(p) for p in parts], dtype=object)
    raw.write(out["sub_shp"], wkb, [np.array(["A", "B"], dtype=object), np.array([1, 2])], fields=["HUC12", "order"], geometry_type="Polygon", crs="EPSG:4326",
              driver="ESRI Shapefile")
    raw.write(out["basin_shp"], wkb, [np.array([1, 2])], fields=["part"], geometry_type="Polygon", crs="EPSG:4326", driver="ESRI Shapefile")
    out["folder"].mkdir()
    for name, part in zip(("A", "B"), parts, strict=True):
        (out["folder"] / f"{name}.geojson").write_text(json.dumps({"type": "Feature", "properties": {}, "geometry": json.loads(shapely.to_geojson(part))}), "utf-8")
    features = [{"type": "Feature", "properties": {}, "geometry": json.loads(shapely.to_geojson(p))} for p in parts]
    out["basin_json"].write_text(json.dumps({"type": "FeatureCollection", "features": features}), "utf-8")
    out["domain"].write_text(json.dumps({"type": "Feature", "properties": {}, "geometry": json.loads(shapely.to_geojson(whole))}), "utf-8")
    return out


def masks_of(tmp_path: Path, name: str, watershed: Path, subbasins: Path, domain: Path, field: str | None = None) -> dict:
    catalog = tmp_path / "tiny.catalog"
    if not catalog.exists():
        tiny_catalog(catalog)
    study = SstStudy(name, BasinSetup("Test Basin", "Test", "AORC", "1980-2024", 45), watershed, domain, tmp_path / name, tmp_path / f"{name}-out", catalog=catalog,
                     subbasins=subbasins, subbasin_field=field, geometry=tmp_path / f"{name}.npz")
    geometry.run(study, common.NO_PROGRESS)
    with np.load(study.geometry) as data:
        return {key: data[key] for key in data.files}


def test_a_shapefile_watershed_and_sub_basin_file_draw_the_masks_their_geojson_does(tmp_path):
    # Arrange
    pytest.importorskip("pyogrio")
    files = write_polygons(tmp_path)

    # Act
    shapes = masks_of(tmp_path, "shapes", files["basin_shp"], files["sub_shp"], files["domain"], "HUC12")
    geojson = masks_of(tmp_path, "geojson", files["basin_json"], files["folder"], files["domain"])

    # Assert: the field labels the sub-basins, and every mask matches the GeoJSON's cell for cell.
    assert shapes["names"].tolist() == geojson["names"].tolist() == ["A", "B"]
    assert shapes.keys() == geojson.keys()
    for key in shapes:
        if key.endswith("_cells"):
            assert np.array_equal(shapes[key], geojson[key]), key
        elif key not in ("names", "watershed_name", "watershed_sha256", "watershed_crs"):  # the files differ, the masks do not
            assert np.allclose(shapes[key], geojson[key], rtol=1e-12, atol=0.0), key
    assert shapes["watershed_cells"].size > shapes["sub0_cells"].size > 0


def test_a_sub_basin_file_without_the_field_or_with_a_repeated_label_is_refused(tmp_path):
    # Arrange
    shapely = pytest.importorskip("shapely")
    raw = pytest.importorskip("pyogrio.raw")

    files = write_polygons(tmp_path)
    repeated = tmp_path / "repeated.shp"
    boxes = np.array([shapely.to_wkb(shapely.box(-96, 30, -95.9, 30.1)), shapely.to_wkb(shapely.box(-95.9, 30, -95.8, 30.1))], dtype=object)
    raw.write(repeated, boxes, [np.array(["A", "A"], dtype=object)], fields=["HUC12"], geometry_type="Polygon", crs="EPSG:4326", driver="ESRI Shapefile")

    # Act / Assert
    with pytest.raises(ValueError, match=r"no field 'name'; its fields are \['HUC12', 'order'\]"):
        geometry.read_named_polygons(files["sub_shp"], "name")
    with pytest.raises(ValueError, match="more than one feature"):
        geometry.read_named_polygons(repeated, "HUC12")
    assert len(geometry.read_polygon(files["basin_shp"]).rings) == 2


def test_a_critical_duration_longer_than_the_catalogs_blocks_is_refused(tmp_path):
    # Arrange
    catalog = tmp_path / "tiny.catalog"
    tiny_catalog(catalog, hours=24)
    study = SstStudy("t", BasinSetup("Test Basin", "Test", "AORC", "1980-2024", 45), tmp_path / "b.geojson", tmp_path / "d.geojson", tmp_path / "data", tmp_path / "out",
                     catalog=catalog)
    storms = measure.load_grid(study)[0].storms

    # Act / Assert
    with pytest.raises(ValueError, match="longer than the catalog's longest storm block, 24 hours"):
        common.catalog_duration_check(study, storms)
    common.catalog_duration_check(SstStudy("t", study.setup, study.watershed, study.domain, study.data_dir, study.out_dir, catalog=catalog,
                                           recipe=SstRecipe(critical_duration_hours=24)), storms)


def test_atlas14_refuses_a_duration_or_return_period_its_file_does_not_hold(tmp_path):
    # Arrange: a CONUS file of two durations.
    netcdf = pytest.importorskip("netCDF4")
    path = tmp_path / "atlas14.nc"
    with netcdf.Dataset(path, "w") as data:
        for name, size in (("lat", 3), ("lon", 3), ("ari", 2)):
            data.createDimension(name, size)
        data.createVariable("lat", "f8", ("lat",))[:] = [30.0, 31.0, 32.0]
        data.createVariable("lon", "f8", ("lon",))[:] = [-96.0, -95.0, -94.0]
        data.createVariable("ari", "f8", ("ari",))[:] = [2.0, 100.0]
        for variable in ("pf_024_hr", "pf_072_hr"):
            data.createVariable(variable, "f4", ("lat", "lon", "ari"))[:] = 1.0
    catalog = tmp_path / "tiny.catalog"
    tiny_catalog(catalog)

    def study(recipe):
        return SstStudy("t", BasinSetup("Test Basin", "Test", "AORC", "1980-2024", 45), tmp_path / "b.geojson", tmp_path / "d.geojson", tmp_path / "data", tmp_path / "out",
                        catalog=catalog, atlas14=path, recipe=SstRecipe.from_dict(recipe))

    # Act / Assert
    with pytest.raises(ValueError, match="at 24, 72 hours; it cannot supply a critical duration of 48 hours"):
        normal.phase_grid(study({"critical_duration_hours": 48}))
    with pytest.raises(ValueError, match="return periods of 2, 100 years; it cannot supply normal_grid.return_period 50"):
        normal.phase_grid(study({"normal_grid": {"source": "atlas14", "return_period": 50}}))
    assert normal.atlas14_variable(72.0) == "pf_072_hr" and normal.atlas14_variable(6) == "pf_006_hr"


def test_an_aorc_return_period_beyond_the_records_years_is_refused(tmp_path):
    study = SstStudy.from_file(write_file(tmp_path, recipe={"normal_grid": {"source": "aorc-ari", "return_period": 100}}))
    with pytest.raises(ValueError, match="record's 45 years; 100 years is beyond them"):
        grids.write_grids(study, ari=100.0)


@pytest.fixture(scope="module")
def wired(tmp_path_factory):
    """A basin-only study through the real steps with every rainfall option away from its default."""
    root = tmp_path_factory.mktemp("wired")
    catalog = root / "catalog.catalog"
    write_catalog(catalog)
    recipe = SstRecipe.from_dict({"normal_grid": "none", "arrivals": {"rate": "counted"}, "storm_sampling": {"harmonics": 3, "target_depth_in": 1.5},
                                  "sampling": {"rainfall": {"years": 500, "seed": 7, "rate_resamples": 100, "null_draws": 200}}})
    study = SstStudy("wired", BasinSetup("Test Basin", "Test", "AORC", "1980-2024", 45, cell_km=4.0), root / "basin.geojson", root / "domain.geojson", root / "data",
                     root / "out", catalog=catalog, geometry=root / "geometry.npz", geometry_supplied=True, recipe=recipe,
                     erl_measure=ErlMeasureSettings(seed=5, splits=10, resamples=20, jackknife=10))
    write_geometry(study.geometry)
    write_record(study)
    run_study(study, [Step("totals", "validating", measure.run_totals), Step("qaqc", "validating", qaqc.run), Step("measure", "running", measure.run),
                      Step("erl", "running", erl.run), Step("tables", "running", tables.run)], emit=lambda *_, **__: None)
    return study


def test_the_counted_rate_is_the_record_count_over_the_exact_share_above_its_depth(wired):
    # Arrange
    rows = [r for r in common.read_commented_csv(wired.tables / "por_storm_counts.csv") if r["scale"] == BASIN_SCALE and float(r["depth_above_in"]) == 2.0]
    counted = tables.Measure(wired, "source-qc-counted")

    # Act: the share of pairs above 2 in, exact at that bin edge of the counted measure's own masses.
    shares = {law: float(counted.survival(law)[counted.index[BASIN_SCALE]][round(2.0 / measure.BIN_IN)]) for law in counted.laws}

    # Assert
    assert "source-qc-counted" in measure.measure_variants(wired) and measure.variant_parts("source-qc-counted") == ("source", True, "counted")
    for law, share in shares.items():
        assert counted.rates[law] == pytest.approx(sum(int(r["storms"]) for r in rows) / (len(rows) * share), rel=1e-9)
    record = json.loads((wired.tables / "recipe.json").read_text("utf-8"))
    assert record["arrival_rate"] == counted.rates["seasonal"] and record["recipe"]["options"]["arrivals"] == {"rate": "counted"}


def test_the_seasonal_fit_and_the_sampled_tables_read_the_recipe(wired):
    # Arrange
    calibrated = tables.Measure(wired, "source-qc")

    # Act
    headers = {name: (wired.tables / f"{name}.csv").read_text("utf-8").splitlines()[:3] for name in ("lambda_scales", "gof", "erl")}

    # Assert: three harmonics, 500 seeded years, and the resample and draw counts named in the tables' provenance.
    assert calibrated.data["theta"].size == 6 and calibrated.data["year_max_seasonal"].shape[0] == 500
    assert any("100 shared year resamples" in line for line in headers["lambda_scales"])
    assert any("against 200 draws" in line for line in headers["gof"])
    assert any("10 half splits" in line for line in headers["erl"])


GAGES = {"ghcn_dir": "g", "prism_normal": "p.tif", "prism_dem": "d.bil"}


def test_a_lapse_rate_reads_the_prism_dem_or_the_studys_own_and_enters_only_the_meteorology_digest(tmp_path):
    # Arrange
    plain = SstStudy.from_file(write_file(tmp_path, gage_reference=GAGES, temperature="t.catalog"))
    prism = SstStudy.from_file(write_file(tmp_path, gage_reference=GAGES, temperature="t.catalog",
                                          recipe={"temperature": {"lapse_rate": "monthly-estimated"}}))
    own = SstStudy.from_file(write_file(tmp_path, elevation_dem="dem.tif", recipe={"temperature": {"lapse_rate": 0.0065, "elevation": "dem"}}))

    # Act
    settings = {name: STEP["meteorology"].settings(study) for name, study in (("plain", plain), ("prism", prism), ("own", own))}

    # Assert: the DEM each reads, the meteorology digest changed only where a rate is set, and no other step's digest moved.
    assert plain.elevation_dem is None and prism.elevation_path == tmp_path / "d.bil" and own.elevation_path == tmp_path / "dem.tif"
    assert settings["plain"] == {"hamon_coefficient": 0.0065, "latitude": None, "regions": plain.setup.regions}
    assert settings["prism"] == settings["plain"] | {"lapse_rate": "monthly-estimated", "elevation": "prism", "terrain_fill": "nearest-covered-cell"}
    assert settings["own"]["lapse_rate"] == 0.0065 and settings["own"]["elevation"] == "dem"
    assert recipe_record(prism.recipe) == recipe_record(plain.recipe) == EARLIER
    assert STEP["measure"].settings(own) == STEP["measure"].settings(plain)


@pytest.mark.parametrize(("keys", "message"), [
    ({"recipe": {"temperature": {"lapse_rate": 0.0065}}}, r"temperature\.elevation prism.*gage_reference\.prism_dem"),
    ({"recipe": {"temperature": {"lapse_rate": 0.0065, "elevation": "dem"}}}, r"temperature\.elevation dem.*elevation_dem"),
    ({"elevation_dem": "dem.tif"}, r"elevation_dem.*temperature\.elevation dem"),
    ({"elevation_dem": "dem.tif", "gage_reference": GAGES, "recipe": {"temperature": {"lapse_rate": 0.0065}}}, r"elevation_dem.*temperature\.elevation dem"),
])
def test_a_lapse_rate_without_its_elevation_is_refused_at_load_by_its_key(tmp_path, keys, message):
    with pytest.raises(ValueError, match=message):
        SstStudy.from_file(write_file(tmp_path, **keys))
