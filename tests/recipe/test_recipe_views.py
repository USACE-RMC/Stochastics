"""Views of a recipe: the event manifest (contracts Section 10) and the sampling products (Section 28).

The event-manifest view of a recipe captured from a storm-transposition event log equals the manifest built from
that log by ``stochastics.results.manifest_from_event_log``, byte for byte once written, after the recipe has
crossed its own Parquet form.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import recipe_fixtures as fx
from sampling.test_products import _sampler

from stochastics.gridded.manifest import write_event_manifest
from stochastics.recipe import EventStatus, RecipeValidationError
from stochastics.recipe.parquet import read_recipe, write_recipe
from stochastics.recipe.views import (
    recipe_from_sst_event_log,
    recipe_from_sst_product,
    to_event_manifest,
    to_sst_product,
)
from stochastics.results import manifest_from_event_log
from stochastics.sampling import events as sst_events
from stochastics.sampling import parent_strata as sst_parent

GENERATOR = {"generator": "stochastics", "generator_version": "0.3.0"}


def _capture(log: dict, design: str = "sst-uniform", **kwargs):
    return recipe_from_sst_event_log(log, design=design, grid=fx.GRID, catalog_fingerprint=kwargs.pop(
        "catalog_fingerprint", fx.FINGERPRINT), lambda_basin=kwargs.pop("lambda_basin", 22.178353), master_seed=42,
        **GENERATOR, **kwargs)


def _written(folder: Path, table, metadata) -> dict[str, bytes]:
    parquet, csv = write_event_manifest(folder / "m", table, metadata)
    return {"parquet": parquet.read_bytes(), "csv": csv.read_bytes()}


def _assert_view_equals_log_manifest(tmp_path: Path, log: dict, recipe, storm_dates, grid_columns: int,
                                     lambda_basin: float, catalog_fingerprint: str, design_label: str,
                                     realization: int = 0) -> None:
    rows = np.asarray(log["realization_indices"]) == realization
    sliced = {key: (np.asarray(value)[rows] if isinstance(value, np.ndarray) and len(value) == len(rows) else value)
              for key, value in log.items()}
    expected = manifest_from_event_log(sliced, catalog_fingerprint=catalog_fingerprint, storm_dates=storm_dates,
                                       grid_columns=grid_columns, lambda_basin=lambda_basin, design=design_label,
                                       depth_unit="in", **GENERATOR)
    actual = to_event_manifest(recipe, storm_dates=storm_dates, grid_columns=grid_columns, realization=realization)
    assert actual[1] == expected[1]
    assert actual[0].equals(expected[0])
    assert _written(tmp_path / f"view{realization}", *actual) == _written(tmp_path / f"log{realization}", *expected)


# -- the event-manifest view -------------------------------------------------------------------------------------

def test_view_of_a_captured_recipe_equals_the_log_manifest_byte_for_byte(tmp_path: Path) -> None:
    # Arrange: repeated draws fold, and a skipped draw keeps its mass in the manifest arithmetic.
    log = fx.sst_log()
    log["skipped"][4] = True
    recipe = _capture(log)

    # Act: the recipe crosses its Parquet form first.
    write_recipe(tmp_path / "recipe", recipe)
    restored = read_recipe(tmp_path / "recipe")

    # Assert
    assert restored.events()["status"].tolist() == [0, 0, 0, 0, EventStatus.SKIPPED_DRAW, 0]
    _assert_view_equals_log_manifest(tmp_path, log, restored, fx.STORM_DATES, 4, 22.178353, fx.FINGERPRINT,
                                     "uniform-mc")


def test_captured_recipe_reads_zero_mass_and_records_its_content() -> None:
    # Arrange: an empty bootstrap band zero-weights two skipped rows; the other four carry the mass.
    log = fx.sst_log()
    log["skipped"][[1, 3]] = True
    log["weights"] = np.array([0.25, 0.0, 0.25, 0.0, 0.25, 0.25])

    # Act
    recipe = _capture(log)

    # Assert
    assert recipe.events()["status"].tolist() == [0, EventStatus.ZERO_MASS, 0, EventStatus.ZERO_MASS, 0, 0]
    assert recipe.manifest.configuration["events_sha256"] == recipe.events().content_sha256
    assert recipe.fingerprint != _capture(fx.sst_log()).fingerprint
    assert recipe.manifest.inputs["catalog_fingerprint"] == fx.FINGERPRINT


def test_capture_refuses_incomplete_logs_and_other_designs() -> None:
    log = fx.sst_log()
    with pytest.raises(RecipeValidationError) as error:
        _capture(log, design="rainfall-frequency")
    assert error.value.code == "manifest"
    broken = {k: (v[:-1] if isinstance(v, np.ndarray) else v) for k, v in log.items()}
    broken["event_indices"] = np.array([0, 1, 2, 3, 5], dtype=np.int32)
    with pytest.raises(RecipeValidationError) as error:
        _capture(broken)
    assert error.value.code == "event-index"


def test_mode2_recipe_has_no_event_manifest_view() -> None:
    with pytest.raises(RecipeValidationError) as error:
        to_event_manifest(fx.mode2_recipe(), storm_dates=fx.STORM_DATES, grid_columns=4)
    assert error.value.code == "view"


# -- the sampling-product view -----------------------------------------------------------------------------------

def _products(tmp_path: Path) -> list[tuple[dict, dict]]:
    sampler, _ = _sampler()
    products = []
    events = sst_events.sample_events(sampler, np.random.default_rng(5).random((64, 4)))
    sst_events.export_events(sampler, events, tmp_path / "events")
    products.append(sst_events.read_product(tmp_path / "events"))
    annual = sst_events.sample_annual_maxima(sampler, np.array([[.01, .5, .5], [.5, .2, .9], [.999999, .8, .3]]),
                                             below_threshold="zero-event")
    sst_events.export_annual_maxima(sampler, annual, tmp_path / "annual")
    products.append(sst_events.read_product(tmp_path / "annual"))
    parent = sst_parent.create_parent_sampler(sampler, sst_parent.make_stratification(number_of_bins=3))
    for scope in ("iid-event", "annual-maximum", "fixed-quota-event", "fixed-quota-annual"):
        batch = sst_parent.sample_parent_events(parent, np.random.default_rng(9).random((12, 3)), weight_scope=scope)
        sst_parent.export_parent_events(parent, batch, tmp_path / scope)
        products.append(sst_events.read_product(tmp_path / scope))
    return products


def test_sampling_products_round_trip_through_recipes(tmp_path: Path) -> None:
    for number, (metadata, arrays) in enumerate(_products(tmp_path)):
        # Act
        recipe = recipe_from_sst_product(metadata, arrays, grid=fx.GRID, master_seed=1021, **GENERATOR)
        write_recipe(tmp_path / f"recipe{number}", recipe)
        restored_metadata, restored = to_sst_product(read_recipe(tmp_path / f"recipe{number}"))

        # Assert
        expected = {k: v for k, v in metadata.items() if k not in ("arrays", "selected_support")}
        assert restored_metadata == expected
        assert list(restored) == list(arrays)
        for name, values in arrays.items():
            assert restored[name].dtype == values.dtype, name
            np.testing.assert_array_equal(restored[name].view(np.uint8), np.asarray(values).view(np.uint8), name)
        assert recipe.manifest.weight_scope == metadata["weight_scope"]
        assert recipe.manifest.annualization["arrival_rate"] == metadata["arrival_rate"]


def test_annual_products_mark_empty_years_as_sampled_non_exceeding_draws(tmp_path: Path) -> None:
    # Arrange
    metadata, arrays = _products(tmp_path)[1]

    # Act
    recipe = recipe_from_sst_product(metadata, arrays, grid=fx.GRID, master_seed=1, **GENERATOR)
    events = recipe.events()

    # Assert
    assert recipe.manifest.design == "sst-annual-maxima"
    assert events["status"].tolist() == [EventStatus.SKIPPED_DRAW, 0, 0]
    assert events["month"].tolist() == [0, 1, 1] and events["event_start"][0] == 0
    np.testing.assert_array_equal(events["year_id"], [0, 1, 2])


def test_product_view_refuses_recipes_from_elsewhere() -> None:
    with pytest.raises(RecipeValidationError) as error:
        to_sst_product(fx.mode2_recipe())
    assert error.value.code == "view"
    with pytest.raises(RecipeValidationError) as error:
        recipe_from_sst_product({"contract": "stochastics.sst.preparation"}, {}, grid=fx.GRID, master_seed=1,
                                **GENERATOR)
    assert error.value.code == "view"
