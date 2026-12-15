"""Site-mixture recipes through the water-year cells: the cell estimator recovers the exact Poisson exceedance.

The fixture's pair law is finite, so the annual exceedance of a basin depth is exact: ``1 - exp(-lambda P_e(q))`` with
``P_e(q) = sum_j p_j 1(D_j > q)``, the same in every cell. A site-mixture recipe laid over cells and read through
``cell_inputs`` and ``estimate_cells`` recovers it within its standard error; its routing view keeps the cell layout.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from apply.test_temperature_apply import World
from stochastics.recipe import GridDeclaration
from stochastics.recipe.cells import WATER_YEAR_CELLS, cell_inputs, lay_cells
from stochastics.recipe.importance import routing_recipe
from stochastics.recipe.sst import generate_sst_fixed_quota
from stochastics.sampling.cells import estimate_cells
from stochastics.sampling.site_mixture import SiteMixture
from stochastics.transposition.depth_table import TranspositionDepthTable
from stochastics.transposition.importance import SiteMixtureDesign

GRID = GridDeclaration(1.0, 48, 1.0, antecedent_offset_steps=6, unit_system="USCustomary")
RATE = 3.0


@pytest.fixture(scope="module")
def world() -> World:
    """The two-storm fixture world."""
    return World()


@pytest.fixture(scope="module")
def design(world: World) -> SiteMixtureDesign:
    """A basin-axis mixture with a heavy tail share."""
    table = TranspositionDepthTable.create(world.kernels, None)
    mixture = SiteMixture.build(table.nominal_probabilities, {"basin": table.depths}, defensive=0.2, tops=(0.05, 0.2),
                                band_shares=(0.2, 0.3, 0.5))
    return SiteMixtureDesign(mixture, table)


def test_the_cell_estimator_recovers_the_exact_annual_exceedance(world, design):
    # Arrange
    recipe = generate_sst_fixed_quota(design, world.catalog, world.kernels, grid=GRID, events_per_stratum=6_000,
                                      master_seed=19)
    laid = lay_cells(recipe, water_years=list(range(1990, 2000)))
    table = design.depth_table
    level_grid = np.quantile(table.depths, [0.5, 0.8, 0.95])
    exact = np.array([-math.expm1(-RATE * math.fsum(table.nominal_probabilities[table.depths > q].tolist()))
                      for q in level_grid])
    # Act
    estimate = estimate_cells(values=np.asarray(laid.events()["basin_average_depth"]), levels=level_grid, rate=RATE,
                              **cell_inputs(laid))
    # Assert
    z = (estimate.probability - exact) / estimate.standard_error
    assert np.all(np.abs(z) <= 4.0), z
    assert np.all(estimate.standard_error > 0.0)


def test_the_routing_view_of_a_cell_laid_recipe_keeps_its_layout(world, design):
    # Arrange
    recipe = generate_sst_fixed_quota(design, world.catalog, world.kernels, grid=GRID, events_per_stratum=200,
                                      master_seed=3)
    laid = lay_cells(recipe, water_years=[1990, 1991], pseudo_years=2)
    # Act
    routed = routing_recipe(laid)
    # Assert
    assert routed.manifest.counts.synthetic_years == 4
    assert routed.manifest.configuration[WATER_YEAR_CELLS] == laid.manifest.configuration[WATER_YEAR_CELLS]
    assert np.array_equal(np.asarray(routed.events()["year_id"]), np.asarray(laid.events()["year_id"]))


def test_ordinary_inputs_carry_the_exact_ratios_and_recover_the_exceedance(world, design):
    # Arrange
    recipe = generate_sst_fixed_quota(design, world.catalog, world.kernels, grid=GRID, events_per_stratum=6_000,
                                      master_seed=23)
    laid = lay_cells(recipe, water_years=list(range(1990, 2000)))
    table = design.depth_table
    level_grid = np.quantile(table.depths, [0.5, 0.8, 0.95])
    exact = np.array([-math.expm1(-RATE * math.fsum(table.nominal_probabilities[table.depths > q].tolist()))
                      for q in level_grid])
    # Act
    inputs = cell_inputs(laid, normalization="ordinary")
    estimate = estimate_cells(values=np.asarray(laid.events()["basin_average_depth"]), levels=level_grid, rate=RATE,
                              **inputs)
    # Assert: the weights are the design's p / q, which average to one; the estimate is centred on the exact value
    assert np.array_equal(inputs["weights"], np.asarray(laid.events()["raw_weight"]))
    assert inputs["normalization"] == "ordinary"
    assert abs(float(np.mean(inputs["weights"])) - 1.0) < 0.05
    assert np.all(np.abs((estimate.probability - exact) / estimate.standard_error) <= 4.0)


def test_ordinary_inputs_refuse_designs_with_relative_weights(world):
    # Arrange
    from stochastics.recipe import RecipeValidationError
    from stochastics.transposition.designs import EnumeratedDepthDesign

    recipe = generate_sst_fixed_quota(EnumeratedDepthDesign(2, 0.5, 0.5), world.catalog, world.kernels, grid=GRID,
                                      events_per_stratum=20, master_seed=3)
    laid = lay_cells(recipe, water_years=[1990, 1991])
    # Act / Assert
    with pytest.raises(RecipeValidationError, match="exact likelihood ratios"):
        cell_inputs(laid, normalization="ordinary")
    with pytest.raises(ValueError, match="normalization"):
        cell_inputs(laid, normalization="exact")
