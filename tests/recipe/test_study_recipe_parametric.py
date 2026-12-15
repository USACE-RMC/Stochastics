"""The SOP v2+ arm of ``compose_study_recipe``: a parametric study's own events, restored from its ``parametric.json``.

At fixture scale (``recipe.study_bundle_cases``, arm ``sop-v2plus``, whose ``parametric.json`` the study's own step
writes): the bundle reader reads the record; the restored design and parent, called through the recorded generator at
the step's grid, count and seed, give the step's own recipe bit for bit; the composition adds the study's temperature
and starting states and records what it restored; and a record that was not fitted on the bundle, or a request the arm
does not serve, is refused.
"""

from __future__ import annotations

import dataclasses
import json
import shutil
from pathlib import Path

import numpy as np
import pytest

from recipe.study_bundle_cases import (
    GRID_DECLARATION,
    PARAMETRIC_THRESHOLD,
    state_record,
    write_bundle,
    write_parametric,
)
from stochastics.recipe import GridDeclaration
from stochastics.recipe.study import (
    StudyBundle,
    _parametric_events,
    compose_study_recipe,
    read_study_bundle,
    study_catalog,
)

SEED = 20261126
ANNUAL = {"design": "parametric", "count": 40, "seed": 11, "bins": 4, "pattern_neighbours": 5}
"""Annual strata: four parent strata of ten rows each."""


@pytest.fixture(scope="module")
def folders(tmp_path_factory) -> dict[str, Path]:
    """The SOP v2+ bundle in Poisson years and in annual strata."""
    root = tmp_path_factory.mktemp("parametric")
    return {"poisson": write_bundle(root, arm="sop-v2plus"),
            "annual": write_bundle(root, arm="sop-v2plus", name="annual", sampling=ANNUAL)}


@pytest.fixture(scope="module")
def plus(folders) -> StudyBundle:
    """The SOP v2+ bundle in Poisson years, loaded."""
    return read_study_bundle(folders["poisson"])


def _record(folder: Path) -> dict:
    return json.loads((folder / "out" / "rainfall" / "parametric.json").read_text("utf-8"))


def _step_grid(bundle: StudyBundle) -> GridDeclaration:
    """The grid the study's parametric step generates its recipe on."""
    storms = bundle.catalog.storms
    hours = float(bundle.options.critical_duration_hours)
    step = float(storms[0].step_hours)
    return GridDeclaration(step, max(max(int(s.steps) for s in storms) + 1, round(hours / step)), hours,
                           unit_system="USCustomary")


def test_the_bundle_reader_reads_the_parametric_record(plus, folders):
    # Arrange / Act: the fixture
    # Assert
    assert plus.arm == "sop-v2plus"
    assert plus.parametric == _record(folders["poisson"])
    assert "out/rainfall/parametric.json" in plus.files


@pytest.mark.parametrize("scope", ["poisson", "annual"])
def test_the_restored_fit_gives_the_steps_own_recipe_bit_for_bit(folders, scope):
    """The design and parent restored, the recorded generator at the step's grid, count and seed: no refit."""
    # Arrange
    bundle = read_study_bundle(folders[scope])
    layout = bundle.parametric["layout"]
    # Act
    recipe, _, record = _parametric_events(bundle, _step_grid(bundle), None, None, layout["master_seed"], None, None)
    # Assert
    assert recipe.manifest.fingerprint == bundle.parametric["recipe_fingerprint"]
    assert record["generator"] == layout["generator"] and record["scope"] == scope


def test_the_arm_composes_the_studys_events_with_its_temperature_and_record(plus):
    # Arrange / Act
    composed = compose_study_recipe(plus, layout="naive", grid=GRID_DECLARATION, master_seed=SEED, years=12)
    # Assert
    record = composed.record
    assert record["arm"] == "sop-v2plus" and record["layout"] == "naive"
    assert record["synthetic_years"] == 12 == composed.recipe.manifest.counts.synthetic_years
    assert record["design"] == json.loads(json.dumps(plus.parametric["design"]))
    assert record["temperature"]["lapse_adjusted"] is True
    member = record["parametric"]
    assert member["generator"] == "generate_sst_poisson_years" and member["scope"] == "poisson"
    assert member["fit_identity"] == plus.parametric["fit_identity"]
    assert member["study_recipe_fingerprint"] == plus.parametric["recipe_fingerprint"]
    assert member["parent"]["kind"] == "catalog-pooled-gpd"
    assert member["parent"]["threshold"] == pytest.approx(PARAMETRIC_THRESHOLD)
    assert composed.routed is composed.recipe
    assert composed.recipe.manifest.configuration["study_recipe"] == record


def test_the_arm_draws_the_parents_magnitudes_not_the_catalogs(plus):
    """The events are the parametric design's: their magnitudes at or above the threshold come from the parent."""
    # Arrange
    options = plus.options.with_options(sampling={"design": "monte-carlo", "scope": None, "pattern_neighbours": None})
    nonparametric = dataclasses.replace(plus, options=options, parametric=None)
    # Act
    parametric = compose_study_recipe(plus, layout="naive", grid=GRID_DECLARATION, master_seed=SEED, years=12)
    catalog = compose_study_recipe(nonparametric, layout="naive", grid=GRID_DECLARATION, master_seed=SEED, years=12)
    # Assert
    assert parametric.recipe.manifest.design == "sst-parametric"
    assert catalog.recipe.manifest.design != "sst-parametric"
    assert parametric.recipe.manifest.fingerprint != catalog.recipe.manifest.fingerprint


def test_the_study_count_is_the_default(plus):
    # Arrange
    years = plus.parametric["layout"]["years"]
    # Act
    composed = compose_study_recipe(plus, layout="naive", grid=GRID_DECLARATION, master_seed=SEED)
    # Assert
    assert composed.record["synthetic_years"] == years


def test_the_same_bundle_and_seed_compose_the_same_recipe(plus):
    # Arrange / Act
    first = compose_study_recipe(plus, layout="naive", grid=GRID_DECLARATION, master_seed=SEED, years=8)
    second = compose_study_recipe(plus, layout="naive", grid=GRID_DECLARATION, master_seed=SEED, years=8)
    # Assert
    assert first.recipe.manifest.fingerprint == second.recipe.manifest.fingerprint


def test_starting_states_are_drawn_per_synthetic_year(plus):
    # Arrange / Act
    composed = compose_study_recipe(plus, layout="naive", grid=GRID_DECLARATION, master_seed=SEED, years=8,
                                    state_record=state_record())
    # Assert
    assert composed.record["starting_states"]["per_year"] is True
    assert any(name.startswith("ic__") for name in composed.recipe.events().names)


def test_annual_strata_compose_their_events_and_refuse_years(folders):
    # Arrange
    bundle = read_study_bundle(folders["annual"])
    # Act
    composed = compose_study_recipe(bundle, layout="naive", grid=GRID_DECLARATION, master_seed=SEED, events=8)
    # Assert
    assert composed.record["events"] == 8 and composed.record["synthetic_years"] is None
    assert composed.record["parametric"]["scope"] == "annual"
    per_event = compose_study_recipe(bundle, layout="naive", grid=GRID_DECLARATION, master_seed=SEED, events=8,
                                     state_record=state_record(), state_settings={"per_year": False})
    assert per_event.record["starting_states"]["per_year"] is False
    with pytest.raises(ValueError, match="annual strata; give events"):
        compose_study_recipe(bundle, layout="naive", grid=GRID_DECLARATION, master_seed=SEED, years=8)
    for count in (3, 10):
        with pytest.raises(ValueError, match="positive multiple of 4"):
            compose_study_recipe(bundle, layout="naive", grid=GRID_DECLARATION, master_seed=SEED, events=count)
    with pytest.raises(ValueError, match="per event"):
        compose_study_recipe(bundle, layout="naive", grid=GRID_DECLARATION, master_seed=SEED, events=8,
                             state_record=state_record())


def test_poisson_years_refuse_an_event_count(plus):
    # Act / Assert
    with pytest.raises(ValueError, match="Poisson years; give years"):
        compose_study_recipe(plus, layout="naive", grid=GRID_DECLARATION, master_seed=SEED, events=30)


def test_the_importance_layout_is_refused(plus):
    # Act / Assert
    with pytest.raises(ValueError, match="composes the naive layout"):
        compose_study_recipe(plus, layout="importance", grid=GRID_DECLARATION, master_seed=SEED, events=30)


@pytest.mark.parametrize("member, key, value, reason", [
    ("fit_identity", "catalog_content_fingerprint", "0" * 64, "the catalog's content fingerprint"),
    ("fit_identity", "catalog_operative_arrival_rate", 1.5, "the catalog's operative arrival rate"),
    ("fit_identity", "pair_table_context_fingerprint", "0" * 64, "the critical-duration pair table"),
    ("layout", "below_threshold", "scale", "the rule below the threshold"),
])
def test_a_record_not_fitted_on_the_bundle_is_refused(plus, member, key, value, reason):
    # Arrange
    document = json.loads(json.dumps(plus.parametric))
    document[member][key] = value
    drifted = dataclasses.replace(plus, parametric=document)
    # Act / Assert
    with pytest.raises(ValueError, match=f"was not fitted on this bundle: {reason}"):
        compose_study_recipe(drifted, layout="naive", grid=GRID_DECLARATION, master_seed=SEED, years=4)


@pytest.mark.parametrize("key, value, reason", [
    ("pattern_neighbours", 3, "the design's pattern pairing"),
    ("pattern_pairing", "rank-band", "the design's pattern pairing"),
    ("minimum_pattern_depth", 0.25, "the design's pattern floor"),
])
def test_a_design_that_is_not_the_studys_is_refused(plus, key, value, reason):
    # Arrange
    document = json.loads(json.dumps(plus.parametric))
    document["design"][key] = value
    drifted = dataclasses.replace(plus, parametric=document)
    # Act / Assert
    with pytest.raises(ValueError, match=reason):
        compose_study_recipe(drifted, layout="naive", grid=GRID_DECLARATION, master_seed=SEED, years=4)


@pytest.mark.parametrize("change, reason", [
    ({"parent": {"threshold": 0.9}}, "the parent's threshold"),
    ({"parent": {"threshold": "score-test", "threshold_candidates": [0.2, 0.3, 0.4]}}, "the threshold's source"),
    ({"sampling": {"scope": None, "bins": 5}}, "the sampling scope"),
    ({"sampling": {"count": 31}}, "the sampling count"),
    ({"sampling": {"seed": 12}}, "the sampling seed"),
    ({"parent": {"below_threshold": "zero-event"}}, "the rule below the threshold"),
])
def test_a_study_file_changed_since_the_fit_is_refused(plus, change, reason):
    """The study's options are read with the record: a threshold, scope, count or seed it was not fitted under."""
    # Arrange
    changed = dataclasses.replace(plus, options=plus.options.with_options(**change))
    # Act / Assert
    with pytest.raises(ValueError, match=f"was not fitted on this bundle: .*{reason}"):
        compose_study_recipe(changed, layout="naive", grid=GRID_DECLARATION, master_seed=SEED, years=4)


@pytest.mark.parametrize("edit, reason", [
    (lambda d: d["parent"].pop("basin_parent"), "the parent's fit"),
    (lambda d: d["parent"].update(kind="catalog-poisson-gpd"), "the parent's kind"),
    (lambda d: d["parent"].update(arrival_rate=2.0), "the parent's rate"),
    (lambda d: d["parent"]["basin_parent"].update(catalog_fingerprint="0" * 64), "the parent's fitted catalog"),
])
def test_a_parent_record_that_is_not_the_fit_is_refused(plus, edit, reason):
    # Arrange
    document = json.loads(json.dumps(plus.parametric))
    edit(document)
    # Act / Assert
    with pytest.raises(ValueError, match=f"was not fitted on this bundle: .*{reason}"):
        compose_study_recipe(dataclasses.replace(plus, parametric=document), layout="naive", grid=GRID_DECLARATION,
                             master_seed=SEED, years=4)


def test_sub_basins_that_do_not_partition_the_watershed_draw_the_basin_alone_as_the_step_does(folders, tmp_path):
    """The step falls back to the watershed as its one mask; the arm restores the same masks, bit for bit."""
    # Arrange: one sub-basin moved off the watershed, and the step's record written again on that geometry
    copy = shutil.copytree(folders["poisson"], tmp_path / "copy")
    with np.load(copy / "geometry.npz") as data:
        arrays = {key: data[key] for key in data.files}
    arrays["sub1_cells"] = np.array([6 * 10 + 4, 6 * 10 + 5], dtype=np.int32)
    np.savez(copy / "geometry.npz", **arrays)
    write_parametric(copy)
    bundle = read_study_bundle(copy)
    # Act
    recipe, _, record = _parametric_events(bundle, _step_grid(bundle), None, None,
                                           bundle.parametric["layout"]["master_seed"], None, None)
    # Assert
    assert bundle.parametric["sub_basins"].startswith("not drawn")
    assert record["masks"] == "watershed"
    assert recipe.manifest.fingerprint == bundle.parametric["recipe_fingerprint"]


def test_an_unknown_generator_is_refused(plus):
    # Arrange
    document = json.loads(json.dumps(plus.parametric))
    document["layout"]["generator"] = "generate_sst_iid"
    # Act / Assert
    with pytest.raises(ValueError, match="'generate_sst_iid'"):
        compose_study_recipe(dataclasses.replace(plus, parametric=document), layout="naive", grid=GRID_DECLARATION,
                             master_seed=SEED, years=4)


def test_a_parametric_bundle_without_its_record_is_refused_by_the_reader(folders, tmp_path):
    # Arrange
    copy = shutil.copytree(folders["poisson"], tmp_path / "copy")
    (copy / "out" / "rainfall" / "parametric.json").unlink()
    # Act / Assert
    with pytest.raises(FileNotFoundError, match="parametric step"):
        read_study_bundle(copy)


def test_a_record_lacking_a_member_is_refused_by_the_reader(folders, tmp_path):
    # Arrange
    copy = shutil.copytree(folders["poisson"], tmp_path / "copy")
    path = copy / "out" / "rainfall" / "parametric.json"
    document = json.loads(path.read_text("utf-8"))
    del document["fit_identity"]
    path.write_text(json.dumps(document), "utf-8")
    # Act / Assert
    with pytest.raises(ValueError, match="fit_identity"):
        read_study_bundle(copy)


def test_the_parent_rate_rates_the_drawn_catalog(plus):
    """The events are drawn from the catalog at the parent's rate (the fit's re-rating), not the study's."""
    # Arrange
    catalog = study_catalog(plus, "USCustomary")
    # Act
    _, rated, _ = _parametric_events(plus, GRID_DECLARATION, 4, None, SEED, None, None)
    # Assert
    assert float(rated.operative_arrival_rate) == plus.parametric["parent"]["arrival_rate"]
    assert np.isclose(float(catalog.operative_arrival_rate), plus.arrival_rate)
