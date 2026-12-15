"""How a recipe records a catalog that differs from the temperature blocks' catalog in its rate or selection weights."""

from __future__ import annotations

import hashlib

import pytest

from apply.test_temperature_apply import World
from stochastics.catalog import StormCatalog
from stochastics.recipe import GridDeclaration
from stochastics.recipe.sst import generate_sst_fixed_quota
from stochastics.recipe.temperature import with_temperature
from stochastics.transposition.designs import UniformTranspositionDesign
from stochastics.transposition.kernels import ResponseKernels


@pytest.fixture(scope="module")
def world() -> World:
    """The two-storm fixture world of the temperature tests."""
    return World()


def _declared(world: World, catalog: StormCatalog) -> dict:
    """Return the temperature block of a recipe decided on ``catalog`` and declared over the world's blocks."""
    base = world.kernels
    kernels = ResponseKernels(catalog, base.watershed, base.placement_region, base.sub_basin_masks).prepare()
    grid = GridDeclaration(1.0, 48, 1.0, antecedent_offset_steps=6, unit_system="USCustomary")
    recipe = generate_sst_fixed_quota(UniformTranspositionDesign(), catalog, kernels, grid=grid,
                                      events_per_stratum=4, master_seed=7)
    return with_temperature(recipe, catalog, world.temperature).manifest.configuration["temperature"]


def test_the_blocks_own_catalog_records_no_difference(world: World) -> None:
    """The blocks' catalog adds neither member, so such a recipe is unchanged."""
    block = _declared(world, world.catalog)
    assert "catalog_rate" not in block and "catalog_selection_weights" not in block


def test_a_rerated_catalog_records_its_rate(world: World) -> None:
    """A rate change is recorded as the rate, with the blocks' catalog."""
    # Act
    block = _declared(world, world.catalog.with_arrival_rate(0.75, "calibrated"))
    # Assert
    assert block["catalog_rate"] == {"temperature_catalog_fingerprint": world.temperature.content_fingerprint,
                                     "arrival_rate": 0.75, "arrival_rate_source": "calibrated"}
    assert "catalog_selection_weights" not in block


def test_a_weighted_catalog_records_its_weights_and_no_rate(world: World) -> None:
    """Weights leave the rate alone: the recipe records the weights, never a rate change that did not happen."""
    # Arrange
    weighted = world.catalog.with_selection_weights([1.0, 3.0], source="fit")
    # Act
    block = _declared(world, weighted)
    # Assert
    assert "catalog_rate" not in block
    assert block["catalog_selection_weights"] == {
        "temperature_catalog_fingerprint": world.temperature.content_fingerprint,
        "selection_weights_sha256": hashlib.sha256(weighted.selection_weights.tobytes()).hexdigest(),
        "selection_weight_source": "fit"}


def test_a_catalog_rerated_and_weighted_records_both(world: World) -> None:
    """Either order of the two derivations records both differences."""
    # Arrange
    weighted = world.catalog.with_selection_weights([1.0, 3.0], source="fit")
    routes = (weighted.with_arrival_rate(0.75, "calibrated"),
              world.catalog.with_arrival_rate(0.75, "user_specified").with_selection_weights([1.0, 3.0], source="fit"))
    # A calibrated rate is never re-weighted (weight first, then calibrate), so the other order uses a declared rate.
    # Act / Assert
    for catalog in routes:
        block = _declared(world, catalog)
        assert block["catalog_rate"]["arrival_rate"] == 0.75
        assert block["catalog_selection_weights"]["selection_weight_source"] == "fit"
