"""``read_study_bundle`` and ``compose_study_recipe``: a study arm's products composed into a routed recipe.

At fixture scale (``recipe.study_bundle_cases``): the bundle's checks; each arm in both layouts; the composition equal,
bit for bit, to the package calls the reference example scripts make in the same order; and the importance layout
agreeing with the naive layout of the same law.
"""

from __future__ import annotations

import json
import shutil
from datetime import date, datetime, timedelta
from pathlib import Path

import numpy as np
import pytest

from stochastics.identity import dotnet_ticks
from recipe.study_bundle_cases import (
    GRID_DECLARATION,
    LAPSE_K_PER_KM,
    STATE_COLUMN,
    state_record,
    storm_dates,
    write_bundle,
)
from stochastics.recipe import GridDeclaration, RandomSlotTable
from stochastics.recipe.cells import cell_years, lay_cells
from stochastics.recipe.importance import routing_recipe
from stochastics.recipe.initial_conditions import (
    BASIN_STATE_COLUMN,
    add_initial_conditions,
    basin_state_record,
    record_water_years,
)
from stochastics.recipe.parquet import write_recipe
from stochastics.recipe.sst import generate_sst_fixed_quota, lay_poisson_years
from stochastics.recipe.study import (
    STUDY_RECIPE,
    STUDY_RECIPE_FORMAT,
    StudyBundle,
    compose_study_recipe,
    read_study_bundle,
    study_catalog,
    subbasin_axes,
)
from stochastics.sampling.site_mixture import SiteMixture
from stochastics.transposition.depth_table import TranspositionDepthTable
from stochastics.transposition.designs import UniformTranspositionDesign
from stochastics.transposition.importance import SiteMixtureDesign
from stochastics.transposition.kernels import ResponseKernels

SEED = 20261125


@pytest.fixture(scope="module")
def bundles(tmp_path_factory) -> dict[str, Path]:
    """The SOP v1 and SOP v2 bundle folders."""
    root = tmp_path_factory.mktemp("bundles")
    return {arm: write_bundle(root, arm=arm) for arm in ("sop-v1", "sop-v2")}


@pytest.fixture(scope="module")
def v1(bundles) -> StudyBundle:
    """The SOP v1 bundle, loaded."""
    return read_study_bundle(bundles["sop-v1"])


@pytest.fixture(scope="module")
def v2(bundles) -> StudyBundle:
    """The SOP v2 bundle, loaded."""
    return read_study_bundle(bundles["sop-v2"])


@pytest.fixture(scope="module")
def record():
    """The daily state record."""
    return state_record()


def _columns_equal(first, second) -> None:
    """Assert two recipes hold the same event columns, bit for bit."""
    a, b = first.events(), second.events()
    assert list(a.names) == list(b.names)
    for name in a.names:
        x, y = np.asarray(a[name]), np.asarray(b[name])
        assert np.array_equal(x, y, equal_nan=x.dtype.kind == "f"), name


def _without_record(recipe) -> dict:
    """The recipe's manifest document without the composition record and the fingerprint that covers it."""
    document = json.loads(recipe.manifest.to_json_bytes())
    document["configuration"].pop(STUDY_RECIPE)
    document.pop("recipe_fingerprint")
    return document


# -- the bundle --------------------------------------------------------------------------------------------------------

def test_the_bundles_read_as_their_arms(v1, v2):
    # Assert
    assert (v1.arm, v1.arrival_rate, v1.options.arrivals.rate) == ("sop-v1", 10.0, "fixed")
    assert v1.storm_weights is None and v1.lapse_rate is None and v1.elevation is None
    assert (v2.arm, v2.arrival_rate, v2.options.arrivals.rate) == ("sop-v2", 3.25, "counted")
    assert v2.storm_weights.shape == (len(storm_dates()),)
    assert v2.lapse_rate.method == "monthly" and v2.elevation.grid == v2.catalog.grid
    assert v2.geometry.names == ("South", "North")
    assert v1.temperature is not None and v2.temperature is not None
    assert set(v2.files) == {"out/rainfall/recipe.json", "out/rainfall/normalized_catalog.json",
                             "catalog/fixture-sop-v2.normalized.catalog", "out/rainfall/storm_weights_atlas14-100.csv",
                             "out/rainfall/met_lapse_rate.csv", "elevation/elevation-0123456789abcdef01234567.npz",
                             "elevation/lapse-0123456789abcdef01234567.json", "geometry.npz",
                             "normal-grid/atlas14-100.npz"}
    assert v2.normal_grid_name == "atlas14-100"
    assert v2.normal_grid.fingerprint == v2.normalization.normal_grid_fingerprint
    assert v2.normalization.normalized_catalog_fingerprint == v2.catalog.content_fingerprint
    assert v2.files["catalog/fixture-sop-v2.normalized.catalog"] == \
        f"content_fingerprint:{v2.catalog.content_fingerprint}"


def test_the_blob_named_by_the_catalog_record_is_read_whatever_recipe_json_names(v2):
    """``recipe.json`` names a catalog file that does not exist (as the studies write it); the reader takes the blob
    ``normalized_catalog.json`` names."""
    # Assert
    resolved = json.loads((v2.root / "out" / "rainfall" / "recipe.json").read_text("utf-8"))
    assert not (v2.root / "catalog" / resolved["catalog"]).exists()
    assert "catalog/fixture-sop-v2.normalized.catalog" in v2.files


@pytest.mark.parametrize("codec", ["zstd-f32"])
def test_a_compressed_blob_composes_as_its_float32_twin(tmp_path, v2, record, codec):
    """The study step writes compressed normalized blobs; mapped, they compose the same recipe as the float32 blob."""
    # Arrange
    compressed = read_study_bundle(write_bundle(tmp_path, arm="sop-v2", codec=codec, name=f"v2-{codec}"))
    # Act
    first = compose_study_recipe(v2, layout="naive", grid=GRID_DECLARATION, master_seed=SEED, years=20,
                                 state_record=record)
    second = compose_study_recipe(compressed, layout="naive", grid=GRID_DECLARATION, master_seed=SEED, years=20,
                                  state_record=record)
    # Assert
    assert compressed.catalog.content_fingerprint == v2.catalog.content_fingerprint
    _columns_equal(first.recipe, second.recipe)


def _copy(bundles, tmp_path: Path, arm: str = "sop-v2") -> Path:
    """A writable copy of a bundle."""
    target = tmp_path / arm
    shutil.copytree(bundles[arm], target)
    return target


def test_a_bundle_without_its_normalized_catalog_is_refused(bundles, tmp_path):
    # Arrange
    folder = _copy(bundles, tmp_path)
    (folder / "out" / "rainfall" / "normalized_catalog.json").unlink()
    # Act / Assert
    with pytest.raises(FileNotFoundError, match="normalized catalog step"):
        read_study_bundle(folder)


def test_another_blob_than_the_record_names_is_refused(bundles, tmp_path):
    # Arrange
    folder = _copy(bundles, tmp_path)
    path = folder / "out" / "rainfall" / "normalized_catalog.json"
    document = json.loads(path.read_text("utf-8"))
    document["normalization"]["normalized_catalog_fingerprint"] = "0" * 64
    path.write_text(json.dumps(document), encoding="utf-8")
    # Act / Assert
    with pytest.raises(ValueError, match="content fingerprint"):
        read_study_bundle(folder)


def test_a_normal_grid_other_than_the_recorded_one_is_refused(bundles, tmp_path):
    # Arrange: the grid the catalog was divided by, replaced
    folder = _copy(bundles, tmp_path)
    path = folder / "normal-grid" / "atlas14-100.npz"
    with np.load(path) as data:
        values, gaps = data["values"] * 1.01, data["gaps"]
    np.savez(path, values=values, gaps=gaps)
    # Act / Assert
    with pytest.raises(ValueError, match="not the grid the catalog was divided by"):
        read_study_bundle(folder)


def test_the_record_names_the_normal_grid_for_the_exporter(v2):
    # Act
    composed = compose_study_recipe(v2, layout="naive", grid=GRID_DECLARATION, master_seed=SEED, years=10)
    # Assert
    assert composed.record["normalization"] == {"normal_grid": "atlas14-100",
                                                "normal_grid_fingerprint": v2.normal_grid.fingerprint,
                                                "applied_by": "stochastics", "ratio_direction": "destination_over_source"}


def test_weights_out_of_storm_order_are_refused(bundles, tmp_path):
    # Arrange
    folder = _copy(bundles, tmp_path)
    path = folder / "out" / "rainfall" / "storm_weights_atlas14-100.csv"
    lines = path.read_text("utf-8").splitlines()
    lines[3], lines[4] = lines[4], lines[3]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    # Act / Assert
    with pytest.raises(ValueError, match="in order"):
        read_study_bundle(folder)


def test_lapse_tables_that_disagree_are_refused(bundles, tmp_path):
    # Arrange
    folder = _copy(bundles, tmp_path)
    path = folder / "out" / "rainfall" / "met_lapse_rate.csv"
    path.write_text(path.read_text("utf-8").replace("1,8.1000,", "1,8.2000,"), encoding="utf-8")
    # Act / Assert
    with pytest.raises(ValueError, match="different lapse rates"):
        read_study_bundle(folder)


def test_the_lapse_file_that_agrees_with_the_studys_table_is_read(bundles, tmp_path, v2):
    """A study rerun on rebuilt temperature keeps its earlier estimate beside the new one; the table names the new."""
    # Arrange: an earlier estimate, other rates, under another cache key
    folder = _copy(bundles, tmp_path)
    stale = {"method": "monthly", "lapse_rate_K_per_m": [r / 1000.0 + 2e-6 for r in LAPSE_K_PER_KM]}
    (folder / "elevation" / "lapse-ffffffffffffffffffffffff.json").write_text(json.dumps(stale), encoding="utf-8")
    # Act
    bundle = read_study_bundle(folder)
    # Assert
    assert bundle.lapse_rate == v2.lapse_rate
    assert "elevation/lapse-0123456789abcdef01234567.json" in bundle.files
    assert "elevation/lapse-ffffffffffffffffffffffff.json" not in bundle.files


def test_lapse_files_that_all_disagree_with_the_table_are_refused(bundles, tmp_path):
    # Arrange: two estimates, neither the table's
    folder = _copy(bundles, tmp_path)
    path = next((folder / "elevation").glob("lapse-*.json"))
    document = json.loads(path.read_text("utf-8"))
    for name, shift in ((path.name, 2e-6), ("lapse-ffffffffffffffffffffffff.json", -2e-6)):
        changed = {**document, "lapse_rate_K_per_m": [r + shift for r in document["lapse_rate_K_per_m"]]}
        (folder / "elevation" / name).write_text(json.dumps(changed), encoding="utf-8")
    # Act / Assert
    with pytest.raises(ValueError, match="different lapse rates"):
        read_study_bundle(folder)


def test_two_lapse_files_that_both_agree_but_differ_are_refused(bundles, tmp_path):
    # Arrange: a second estimate within the table's four decimals of the first, but not equal to it
    folder = _copy(bundles, tmp_path)
    near = {"method": "monthly", "lapse_rate_K_per_m": [r / 1000.0 + 1e-9 for r in LAPSE_K_PER_KM]}
    (folder / "elevation" / "lapse-ffffffffffffffffffffffff.json").write_text(json.dumps(near), encoding="utf-8")
    # Act / Assert
    with pytest.raises(ValueError, match="agree with"):
        read_study_bundle(folder)


def test_without_an_exact_estimate_the_table_is_the_lapse_rate(bundles, tmp_path):
    # Arrange: no lapse-*.json, and a month the estimate filled with the standard rate
    folder = _copy(bundles, tmp_path)
    for path in (folder / "elevation").glob("lapse-*.json"):
        path.unlink()
    table = folder / "out" / "rainfall" / "met_lapse_rate.csv"
    table.write_text(table.read_text("utf-8").replace("7,4.0000,6.5,estimated", "7,6.5000,6.5,filled"), encoding="utf-8")
    # Act
    bundle = read_study_bundle(folder)
    # Assert
    assert bundle.lapse_rate.filled_months == (7,)
    assert bundle.lapse_rate.rate_for_months([7]).tolist() == [0.0065]
    assert not [key for key in bundle.files if key.startswith("elevation/lapse-")]


def test_a_lapse_rate_without_its_elevation_grid_is_refused(bundles, tmp_path):
    # Arrange
    folder = _copy(bundles, tmp_path)
    next((folder / "elevation").glob("elevation-*.npz")).unlink()
    # Act / Assert
    with pytest.raises(FileNotFoundError, match="elevation grid"):
        read_study_bundle(folder)


def test_a_bundle_without_geometry_is_refused(bundles, tmp_path):
    # Arrange
    folder = _copy(bundles, tmp_path)
    (folder / "geometry.npz").unlink()
    # Act / Assert
    with pytest.raises(FileNotFoundError, match="geometry"):
        read_study_bundle(folder)


# -- the arms ----------------------------------------------------------------------------------------------------------

def test_sop_v1_naive_is_the_fixed_rate_over_the_years_asked_unadjusted(v1, record):
    # Act
    composed = compose_study_recipe(v1, layout="naive", grid=GRID_DECLARATION, master_seed=SEED, years=40,
                                    state_record=record)
    # Assert
    recipe = composed.recipe
    events = recipe.events()
    assert recipe.manifest.counts.synthetic_years == 40 and events.rows == 400
    assert recipe.manifest.design == "sst-uniform"
    assert np.all(np.asarray(events["raw_weight"]) == 1.0)
    temperature = recipe.manifest.configuration["temperature"]
    assert "elevation_adjustment" not in temperature and temperature["evapotranspiration"] is None
    assert STATE_COLUMN.name in events.names
    assert composed.routed is recipe
    assert composed.record["format"] == STUDY_RECIPE_FORMAT
    assert (composed.record["arm"], composed.record["layout"], composed.record["arrival_rate"]) == ("sop-v1", "naive", 10.0)
    assert recipe.manifest.configuration[STUDY_RECIPE] == composed.record


def test_sop_v2_naive_is_the_seasonal_law_at_the_counted_rate_with_its_lapse_rate(v2, record):
    # Act
    composed = compose_study_recipe(v2, layout="naive", grid=GRID_DECLARATION, master_seed=SEED, years=40,
                                    state_record=record)
    # Assert
    recipe = composed.recipe
    assert recipe.events().rows == round(3.25 * 40)
    temperature = recipe.manifest.configuration["temperature"]
    assert temperature["elevation_adjustment"]["method"] == "monthly"
    assert temperature["catalog_selection_weights"]["selection_weight_source"].startswith("study storm_weights")
    assert temperature["evapotranspiration"] == "hamon"
    assert recipe.manifest.inputs["elevation_fingerprint"] == v2.elevation.fingerprint
    assert composed.record["starting_states"]["per_year"] is True
    assert recipe.manifest.configuration["event_dependence"]["per_year"]["stream"] == "EventDate.Year"
    assert composed.record["temperature"] == {"declared": True, "lapse_adjusted": True, "evapotranspiration": "hamon"}


def test_the_naive_layout_may_count_events_instead_of_years(v2):
    """The example scripts ask for an event count; the years are then the Poisson layout's ``round(events / rate)``."""
    # Act
    composed = compose_study_recipe(v2, layout="naive", grid=GRID_DECLARATION, master_seed=SEED, events=130)
    # Assert
    assert composed.recipe.events().rows == 130
    assert composed.recipe.manifest.counts.synthetic_years == round(130 / 3.25)
    assert (composed.record["events"], composed.record["synthetic_years"]) == (130, 40)


def test_the_grid_declares_the_holders_own_critical_duration(v2):
    """A holder declares its own grid (1 h); the pair tables read the study's duration."""
    # Act
    composed = compose_study_recipe(v2, layout="importance", grid=GridDeclaration(1.0, 48, 1.0, antecedent_offset_steps=6),
                                    master_seed=SEED, events=50)
    # Assert
    assert composed.recipe.manifest.grid.critical_duration_hours == 1.0
    assert composed.recipe.events().rows == 50


def test_the_importance_layout_draws_the_site_mixture_over_cells_and_routes_the_uniform_view(v2, record):
    # Act
    composed = compose_study_recipe(v2, layout="importance", grid=GRID_DECLARATION, master_seed=SEED, events=300,
                                    state_record=record)
    # Assert
    recipe = composed.recipe
    assert recipe.manifest.design == "sst-site-mixture" and recipe.events().rows == 300
    assert recipe.manifest.configuration["water_year_cells"]["water_years"] == record_water_years(record).tolist()
    assert composed.record["design"]["type"] == "SiteMixtureDesign"
    assert set(composed.record["design"]["mixture"]["axes"]) == {"basin", "South", "North"}
    assert composed.routed.manifest.design == "sst-uniform"
    assert np.all(np.asarray(composed.routed.events()["raw_weight"]) == 1.0)
    assert composed.routed.manifest.configuration[STUDY_RECIPE] == composed.record


def test_the_recorded_design_reproduces_the_importance_recipe(v2, record):
    # Arrange
    first = compose_study_recipe(v2, layout="importance", grid=GRID_DECLARATION, master_seed=SEED, events=200,
                                 state_record=record)
    # Act
    again = compose_study_recipe(v2, layout="importance", grid=GRID_DECLARATION, master_seed=SEED, events=200,
                                 state_record=record, importance_design=first.record["design"])
    # Assert
    _columns_equal(first.recipe, again.recipe)
    assert first.recipe.manifest.to_json_bytes() == again.recipe.manifest.to_json_bytes()


def test_the_same_seed_writes_the_same_bytes(v2, record, tmp_path):
    # Arrange
    paths = []
    for name in ("first", "second"):
        composed = compose_study_recipe(v2, layout="naive", grid=GRID_DECLARATION, master_seed=SEED, years=30,
                                        state_record=record)
        write_recipe(tmp_path / name, composed.recipe)
        paths.append(tmp_path / name)
    # Assert
    names = sorted(p.name for p in paths[0].iterdir())
    assert names == sorted(p.name for p in paths[1].iterdir())
    for name in names:
        assert (paths[0] / name).read_bytes() == (paths[1] / name).read_bytes(), name


def test_a_daily_basin_date_index_draws_dates_per_year_in_both_layouts(v2):
    """A period-of-record run's daily basin files: each event's date drawn in its storm's month, one record water year
    per synthetic year (the importance layout over the water-year cells), and no state column."""
    # Arrange
    days = [date(1984, 10, 1) + timedelta(days=d) for d in range(12 * 365 + 3)]
    record = basin_state_record(days)
    for layout, count in (("naive", {"years": 60}), ("importance", {"events": 200})):
        # Act
        composed = compose_study_recipe(v2, layout=layout, grid=GRID_DECLARATION, master_seed=SEED,
                                        state_record=record, **count)
        # Assert
        events = composed.recipe.events()
        assert BASIN_STATE_COLUMN not in events.names
        assert composed.record["starting_states"] == {"record_fingerprint": record.fingerprint, "basin_states": True,
                                                      "per_year": True, "mode": "season",
                                                      "cells": layout == "importance"}
        assert np.all(np.asarray(events["resampled_date"]) >= 0)


def test_scattered_basin_dates_draw_per_event_when_asked(v2):
    """The storm-date hot starts of a basin-file index cover no complete water year: per event, on request."""
    # Arrange: three dates in every month of four scattered years
    days = [date(y, m, d) for y in (1990, 1993, 1996, 1999) for m in range(1, 13) for d in (5, 15, 25)]
    record = basin_state_record(days)
    # Act
    composed = compose_study_recipe(v2, layout="naive", grid=GRID_DECLARATION, master_seed=SEED, years=30,
                                    state_record=record, state_settings={"per_year": False})
    # Assert
    events = composed.recipe.events()
    drawn = (np.asarray(events["resampled_date"]) - dotnet_ticks(datetime(1970, 1, 1))) // 864_000_000_000
    months = [(date(1970, 1, 1) + timedelta(days=int(d))).month for d in drawn.tolist()]
    assert months == [storm_dates()[s].month for s in np.asarray(events["storm_index"]).tolist()]
    assert composed.record["starting_states"]["per_year"] is False


def test_scattered_basin_dates_refuse_a_per_year_draw(v2):
    # Act / Assert
    with pytest.raises(ValueError, match="complete water years"):
        compose_study_recipe(v2, layout="naive", grid=GRID_DECLARATION, master_seed=SEED, years=10,
                             state_record=basin_state_record([date(1990, 1, 5), date(1993, 2, 5)]))


def test_both_layouts_estimate_one_law(v2):
    """The importance layout's weighted exceedance agrees with the naive layout's share at the same depth."""
    # Arrange
    naive = compose_study_recipe(v2, layout="naive", grid=GRID_DECLARATION, master_seed=SEED, years=4000).recipe
    importance = compose_study_recipe(v2, layout="importance", grid=GRID_DECLARATION, master_seed=SEED + 1,
                                      events=8000).recipe
    depth_n = np.asarray(naive.events()["basin_average_depth"])
    depth_i = np.asarray(importance.events()["basin_average_depth"])
    weight = np.asarray(importance.events()["weight"])
    # Act / Assert
    for level in np.quantile(depth_n, [0.5, 0.9, 0.98]):
        p_naive = float(np.mean(depth_n > level))
        se_naive = np.sqrt(p_naive * (1 - p_naive) / depth_n.size)
        hit = (depth_i > level).astype(float)
        p_is = float(np.sum(weight * hit) / np.sum(weight))
        se_is = float(np.sqrt(np.sum((weight / np.sum(weight)) ** 2 * (hit - p_is) ** 2)))
        assert abs(p_is - p_naive) <= 4.0 * np.hypot(se_naive, se_is), (level, p_is, p_naive)


# -- the example scripts' sequence, at fixture scale ------------------------------------------------------------------

def test_naive_equals_the_example_sequence_bit_for_bit(v1, record):
    """``run_sst.py`` ``phase_recipes``: re-rate, attach, kernels with sub-basins, the uniform fixed quota with temperature
    (empty slots), Poisson years at the rate, initial conditions one water year per synthetic year."""
    # Arrange: the example re-rates every catalog as "calibrated", so the study here has a calibrated rate
    import dataclasses

    calibrated = v1.options.with_options(arrivals={"rate": "calibrated"})
    assert calibrated.arrivals.fixed_rate is None
    study = dataclasses.replace(v1, options=calibrated)
    plain = v1.catalog.with_arrival_rate(10.0, "calibrated")
    catalog = v1.temperature.attach(plain, "USCustomary")
    g = v1.geometry
    kernels = ResponseKernels(catalog, g.watershed, g.region, list(g.sub_basins)).prepare()
    base = generate_sst_fixed_quota(UniformTranspositionDesign(1), catalog, kernels, grid=GRID_DECLARATION,
                                    events_per_stratum=400, master_seed=SEED, slots=RandomSlotTable.empty(),
                                    model_configuration_hash=None, temperature=v1.temperature, refuse_predictive_knowledge=True)
    base = lay_poisson_years(base, arrival_rate=10.0, master_seed=SEED)
    expected = add_initial_conditions(base, catalog, record, mode="seasonal-kernel", per_year=True)
    # Act
    composed = compose_study_recipe(study, layout="naive", grid=GRID_DECLARATION, master_seed=SEED, years=40,
                                    state_record=record, evapotranspiration="hamon")
    # Assert
    _columns_equal(composed.recipe, expected)
    plain = json.loads(expected.manifest.to_json_bytes())
    plain.pop("recipe_fingerprint")
    assert _without_record(composed.recipe) == plain


def test_importance_equals_the_example_sequence_bit_for_bit(v2, record):
    """``run_sst_importance.py`` ``phase_recipes`` (np mode): the mixture over the pair table, the fixed quota of the
    site-mixture design with temperature, water-year cells of the record, initial conditions in each cell's year, and
    the routing view."""
    # Arrange
    catalog = study_catalog(v2, "USCustomary")
    g = v2.geometry
    kernels = ResponseKernels(catalog, g.watershed, g.region, list(g.sub_basins)).prepare()
    table = TranspositionDepthTable.create(kernels, 6.0, method="fft")
    mixture = SiteMixture.build(table.nominal_probabilities, subbasin_axes(catalog, g, table))
    recipe = generate_sst_fixed_quota(SiteMixtureDesign(mixture, table), catalog, kernels, grid=GRID_DECLARATION,
                                      events_per_stratum=250, master_seed=SEED, slots=RandomSlotTable.empty(),
                                      model_configuration_hash=None, refuse_predictive_knowledge=True)
    from stochastics.recipe.temperature import with_temperature

    recipe = with_temperature(recipe, catalog, v2.temperature, elevation=v2.elevation, lapse_rate=v2.lapse_rate)
    laid = lay_cells(recipe, water_years=record_water_years(record))
    expected = add_initial_conditions(laid, catalog, record, mode="seasonal-kernel", per_year=True,
                                      cell_years=cell_years(laid))
    # Act
    composed = compose_study_recipe(v2, layout="importance", grid=GRID_DECLARATION, master_seed=SEED, events=250,
                                    state_record=record)
    # Assert
    _columns_equal(composed.recipe, expected)
    plain = json.loads(expected.manifest.to_json_bytes())
    plain.pop("recipe_fingerprint")
    assert _without_record(composed.recipe) == plain
    _columns_equal(composed.routed, routing_recipe(expected))


def test_a_fixed_rate_is_recorded_as_the_users(v1):
    """SOP v1's fixed rate is a stated rate (``user_specified``), not a calibrated one, unlike the example scripts'."""
    # Act
    composed = compose_study_recipe(v1, layout="naive", grid=GRID_DECLARATION, master_seed=SEED, years=10)
    # Assert
    rate = composed.recipe.manifest.configuration["temperature"]["catalog_rate"]
    assert (rate["arrival_rate"], rate["arrival_rate_source"]) == (10.0, "user_specified")
    assert composed.record["arrival_rate_kind"] == "fixed"


def test_both_layouts_of_an_arm_bind_one_catalog(v2):
    # Act
    naive = compose_study_recipe(v2, layout="naive", grid=GRID_DECLARATION, master_seed=SEED, years=20).recipe
    importance = compose_study_recipe(v2, layout="importance", grid=GRID_DECLARATION, master_seed=SEED, events=50).recipe
    # Assert
    assert naive.manifest.inputs["catalog_fingerprint"] == importance.manifest.inputs["catalog_fingerprint"]
    assert naive.manifest.configuration["temperature"] == importance.manifest.configuration["temperature"]


def test_sub_basins_covered_at_more_placements_than_the_basin(tmp_path):
    """Storms covering the grid's first seven rows reach a one-row sub-basin at placements the basin misses."""
    # Arrange
    bundle = read_study_bundle(write_bundle(tmp_path, footprint_rows=7, name="partial"))
    # Act
    composed = compose_study_recipe(bundle, layout="importance", grid=GRID_DECLARATION, master_seed=SEED, events=80)
    # Assert
    assert set(composed.record["design"]["mixture"]["axes"]) == {"basin", "South", "North"}


def test_a_basin_studied_whole_has_the_basin_axis_alone(tmp_path):
    # Arrange
    bundle = read_study_bundle(write_bundle(tmp_path, whole_basin=True, name="whole"))
    # Act
    composed = compose_study_recipe(bundle, layout="importance", grid=GRID_DECLARATION, master_seed=SEED, events=40)
    # Assert
    assert bundle.geometry.names == ("Whole basin",)
    assert set(composed.record["design"]["mixture"]["axes"]) == {"basin"}


def test_tables_with_a_byte_order_mark_read(bundles, tmp_path):
    # Arrange: the weight and lapse tables saved by a Windows editor
    folder = _copy(bundles, tmp_path)
    for name in ("storm_weights_atlas14-100.csv", "met_lapse_rate.csv"):
        path = folder / "out" / "rainfall" / name
        path.write_bytes(b"\xef\xbb\xbf" + path.read_bytes().replace(b"\n", b"\r\n"))
    # Act
    bundle = read_study_bundle(folder)
    # Assert
    assert bundle.storm_weights.shape == (len(storm_dates()),) and bundle.lapse_rate.method == "monthly"


def _link(target: Path, link: Path) -> None:
    """Make ``link`` another name for the folder ``target``: an NTFS junction on Windows, a symbolic link elsewhere."""
    import os

    if os.name == "nt":
        import _winapi

        _winapi.CreateJunction(str(target), str(link))
    else:
        link.symlink_to(target, target_is_directory=True)


def test_a_bundle_reached_through_a_junction_reads_as_the_folder(bundles, v2, tmp_path):
    """Folders moved to another drive leave a junction at the old path: either name, with tables named either way."""
    # Arrange
    link = tmp_path / "linked"
    _link(bundles["sop-v2"], link)
    # Act
    through_link = read_study_bundle(link, tables=bundles["sop-v2"] / "out" / "rainfall")
    through_real = read_study_bundle(bundles["sop-v2"], tables=link / "out" / "rainfall")
    # Assert
    assert dict(through_link.files) == dict(v2.files) == dict(through_real.files)


def test_the_blob_is_read_from_the_folder_the_record_names(bundles, tmp_path):
    """The study step writes the blob to its overflow folder when the catalog's volume is full, and records it."""
    # Arrange
    folder = _copy(bundles, tmp_path)
    overflow = tmp_path / "overflow"
    overflow.mkdir()
    blob = folder / "catalog" / "fixture-sop-v2.normalized.catalog"
    blob.replace(overflow / blob.name)
    path = folder / "out" / "rainfall" / "normalized_catalog.json"
    document = json.loads(path.read_text("utf-8"))
    document["folder"] = str(overflow)
    path.write_text(json.dumps(document), encoding="utf-8")
    # Act
    bundle = read_study_bundle(folder)
    # Assert
    assert "outside/fixture-sop-v2.normalized.catalog" in bundle.files


def test_a_study_normalized_by_no_grid_composes_its_own_catalog(bundles, tmp_path):
    """``normal_grid: none``: the study writes no normalized blob; the catalog it names is its own."""
    # Arrange
    folder = _copy(bundles, tmp_path, arm="sop-v1")
    tables = folder / "out" / "rainfall"
    resolved = json.loads((tables / "recipe.json").read_text("utf-8"))
    resolved.update(normal_grid="none", catalog="fixture-sop-v1.normalized.catalog", normalization_record="")
    resolved["recipe"] = {**resolved["recipe"], "normal_grid": "none"}
    (tables / "recipe.json").write_text(json.dumps(resolved), encoding="utf-8")
    (tables / "normalized_catalog.json").unlink()
    shutil.rmtree(folder / "normal-grid")
    # Act
    bundle = read_study_bundle(folder)
    composed = compose_study_recipe(bundle, layout="naive", grid=GRID_DECLARATION, master_seed=SEED, years=10)
    # Assert
    assert (bundle.normal_grid_name, bundle.normalization, bundle.normal_grid) == ("none", None, None)
    assert composed.record["normalization"] is None
    assert "out/rainfall/normalized_catalog.json" not in bundle.files


# -- refusals ----------------------------------------------------------------------------------------------------------

def test_a_study_without_temperature_it_co_transposes_is_refused(v2):
    # Arrange
    import dataclasses

    bare = dataclasses.replace(v2, temperature=None)
    # Act / Assert
    with pytest.raises(ValueError, match="carries none"):
        compose_study_recipe(bare, layout="naive", grid=GRID_DECLARATION, master_seed=SEED, years=10)


def test_a_fixed_rate_other_than_the_resolved_one_is_refused(v1):
    # Arrange
    import dataclasses

    other = dataclasses.replace(v1, arrival_rate=7.0)
    # Act / Assert
    with pytest.raises(ValueError, match="fixes the rate at 10.0"):
        compose_study_recipe(other, layout="naive", grid=GRID_DECLARATION, master_seed=SEED, years=10)


@pytest.mark.parametrize("arm", ["sop-v1", "sop-v2"])
def test_sub_basins_that_stray_outside_the_watershed_still_compose_the_importance_layout(tmp_path, arm):
    """A sub-basin layer not clipped to the watershed (the Duwamish study's) does not partition it. The basin's pair
    table reads the watershed alone, so it is the table of the watershed on its own; a stray sub-basin's axis reads
    its part inside the watershed, so it has a depth at every basin placement, the grid's edge included."""
    # Arrange
    import dataclasses

    bundle = read_study_bundle(write_bundle(tmp_path, arm=arm, stray=True, name="stray"))
    catalog = study_catalog(bundle, GRID_DECLARATION.unit_system)
    geometry = bundle.geometry
    assert not ResponseKernels(catalog, geometry.watershed, geometry.region, list(geometry.sub_basins)).validate()[0]
    alone = ResponseKernels(catalog, geometry.watershed, geometry.region, [geometry.watershed]).prepare()
    table = TranspositionDepthTable.create(alone, float(bundle.options.critical_duration_hours), method="fft")
    # Act
    composed = compose_study_recipe(bundle, layout="importance", grid=GRID_DECLARATION, master_seed=SEED, events=40)
    naive = compose_study_recipe(bundle, layout="naive", grid=GRID_DECLARATION, master_seed=SEED, years=10)
    # Assert: the basin axis is the watershed's own table; the stray sub-basin's the part inside the watershed
    from stochastics.transposition.importance import SiteMixtureDesign

    design = SiteMixtureDesign.from_dict(composed.record["design"], table, subbasin_axes(catalog, geometry, table))
    assert design.to_dict() == composed.record["design"]
    assert set(composed.record["design"]["mixture"]["axes"]) >= {"North", "South"}
    np.testing.assert_array_equal(subbasin_axes(catalog, geometry, table)["basin"], table.depths)
    inside = geometry.sub_basins[1].restrict(np.isin(np.arange(100), geometry.watershed.cell_indices))
    clipped = dataclasses.replace(geometry, sub_basins=(geometry.sub_basins[0], inside))
    np.testing.assert_array_equal(subbasin_axes(catalog, geometry, table)["North"],
                                  subbasin_axes(catalog, clipped, table)["North"])
    weights = np.asarray(composed.recipe.events()["weight"])
    assert weights.size == 40 and np.all(np.isfinite(weights)) and np.all(weights > 0)
    assert naive.record["layout"] == "naive"


def test_a_parametric_study_without_its_record_is_refused_not_composed_as_nonparametric(v2):
    """The parametric design draws the parent's magnitudes; without its step's record they cannot be restored."""
    # Arrange
    import dataclasses

    options = v2.options.with_options(parent={"kind": "catalog-pooled-gpd"},
                                      sampling={"design": "parametric", "count": 40})
    parametric = dataclasses.replace(v2, options=options)
    # Act / Assert
    with pytest.raises(ValueError, match="holds no parametric.json"):
        compose_study_recipe(parametric, layout="naive", grid=GRID_DECLARATION, master_seed=SEED, years=10)


def test_a_comparison_parent_composes_as_the_nonparametric_study_it_is(v2):
    """A parent under a nonparametric design is a comparison curve beside the SST curve: no storm changes."""
    # Arrange
    import dataclasses

    with_parent = dataclasses.replace(v2, options=v2.options.with_options(parent={"kind": "catalog-pooled-gpd"}))
    # Act
    plain = compose_study_recipe(v2, layout="naive", grid=GRID_DECLARATION, master_seed=SEED, years=10)
    compared = compose_study_recipe(with_parent, layout="naive", grid=GRID_DECLARATION, master_seed=SEED, years=10)
    # Assert
    _columns_equal(plain.recipe, compared.recipe)


def test_an_arrival_process_other_than_poisson_is_refused(v1):
    # Arrange
    import dataclasses

    other = dataclasses.replace(v1, options=v1.options.with_options(arrival="negative-binomial"))
    # Act / Assert
    with pytest.raises(ValueError, match="Poisson years only"):
        compose_study_recipe(other, layout="naive", grid=GRID_DECLARATION, master_seed=SEED, years=10)


def test_a_catalog_record_without_its_normal_grid_is_refused(bundles, tmp_path):
    # Arrange
    folder = _copy(bundles, tmp_path)
    path = folder / "out" / "rainfall" / "normalized_catalog.json"
    document = json.loads(path.read_text("utf-8"))
    del document["normal_grid"]
    path.write_text(json.dumps(document), encoding="utf-8")
    # Act / Assert
    with pytest.raises(ValueError, match="normalizes to None"):
        read_study_bundle(folder)


def test_a_catalog_record_without_its_normalization_is_refused(bundles, tmp_path):
    # Arrange
    folder = _copy(bundles, tmp_path)
    path = folder / "out" / "rainfall" / "normalized_catalog.json"
    document = json.loads(path.read_text("utf-8"))
    del document["normalization"]
    path.write_text(json.dumps(document), encoding="utf-8")
    # Act / Assert
    with pytest.raises(ValueError, match="no normalization record"):
        read_study_bundle(folder)


def test_a_tables_folder_outside_the_bundle_is_refused(bundles, tmp_path):
    # Arrange
    outside = tmp_path / "elsewhere"
    shutil.copytree(bundles["sop-v2"] / "out" / "rainfall", outside)
    # Act / Assert
    with pytest.raises(ValueError, match="outside the bundle"):
        read_study_bundle(bundles["sop-v2"], tables=outside)


def test_a_grown_geometry_missing_its_columns_is_refused(bundles, tmp_path):
    # Arrange
    folder = _copy(bundles, tmp_path)
    with np.load(folder / "geometry.npz") as data:
        arrays = {k: data[k] for k in data.files}
    arrays["placement_rows"] = np.zeros(3, dtype=np.int64)
    np.savez(folder / "geometry.npz", **arrays)
    # Act / Assert
    with pytest.raises(ValueError, match="placement_columns"):
        read_study_bundle(folder)


def test_a_whole_design_with_axes_is_refused(v2):
    # Arrange
    design = compose_study_recipe(v2, layout="importance", grid=GRID_DECLARATION, master_seed=SEED, events=20)
    from stochastics.transposition.importance import SiteMixtureDesign

    assert design.record["design"]["type"] == SiteMixtureDesign.__name__
    catalog = study_catalog(v2, "USCustomary")
    g = v2.geometry
    kernels = ResponseKernels(catalog, g.watershed, g.region, list(g.sub_basins)).prepare()
    table = TranspositionDepthTable.create(kernels, 6.0, method="fft")
    whole = SiteMixtureDesign(SiteMixture.build(table.nominal_probabilities, {"basin": table.depths}), table)
    # Act / Assert
    with pytest.raises(ValueError, match="already holds its axes"):
        compose_study_recipe(v2, layout="importance", grid=GRID_DECLARATION, master_seed=SEED, events=20,
                             importance_design=whole, importance_axes={"South": table.depths})

@pytest.mark.parametrize("kwargs, message", [
    ({"layout": "stratified"}, "layout"),
    ({"layout": "naive", "arm": "sop-v1"}, "sop-v2 study"),
    ({"layout": "naive", "arm": "sop-v3"}, "arm"),
    ({"layout": "naive", "events": 10, "years": 5}, "not both"),
    ({"layout": "naive", "importance_axes": {}}, "importance layout"),
    ({"layout": "importance", "years": 10}, "naive layout"),
    ({"layout": "naive", "years": 0}, "years"),
    ({"layout": "importance", "events": True}, "events"),
])
def test_bad_arguments_are_refused(v2, kwargs, message):
    # Arrange
    arguments = {"grid": GRID_DECLARATION, "master_seed": SEED, **kwargs}
    # Act / Assert
    with pytest.raises(ValueError, match=message):
        compose_study_recipe(v2, **arguments)


def test_a_record_without_complete_water_years_is_refused_under_per_year(v2):
    # Arrange: a daily record of the year's first half only
    full = state_record()
    keep = np.asarray(full.calendar_ticks)[:150]
    from stochastics.records.states import StateRecord

    partial = StateRecord("USCustomary", (STATE_COLUMN,), keep, {STATE_COLUMN.name: np.arange(150, dtype=np.float64)})
    # Act / Assert
    with pytest.raises(ValueError, match="complete water year"):
        compose_study_recipe(v2, layout="naive", grid=GRID_DECLARATION, master_seed=SEED, years=10, state_record=partial)


def test_the_composer_reserves_its_own_state_settings(v2, record):
    # Act / Assert
    with pytest.raises(ValueError, match="cell_years"):
        compose_study_recipe(v2, layout="naive", grid=GRID_DECLARATION, master_seed=SEED, years=10, state_record=record,
                             state_settings={"cell_years": [1990]})


def test_a_folder_composes_as_its_loaded_bundle(bundles, v1):
    # Act
    from_folder = compose_study_recipe(bundles["sop-v1"], layout="naive", grid=GRID_DECLARATION, master_seed=SEED,
                                       years=20)
    loaded = compose_study_recipe(v1, layout="naive", grid=GRID_DECLARATION, master_seed=SEED, years=20)
    # Assert
    assert from_folder.recipe.manifest.to_json_bytes() == loaded.recipe.manifest.to_json_bytes()
