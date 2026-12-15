"""The water-year cell layout: events spread over enumerated cells and their pseudo-years, ready for the estimator."""

from __future__ import annotations

import numpy as np
import pytest

from apply.test_temperature_apply import World
from recipe.test_initial_conditions import _record
from stochastics.fragility import ResponseCurve
from stochastics.recipe import GridDeclaration, RecipeValidationError
from stochastics.recipe.cells import WATER_YEAR_CELLS, cell_inputs, cell_years, lay_cells
from stochastics.recipe.fragility import FragilityStructure, add_fragility, capacity_column
from stochastics.recipe.initial_conditions import add_initial_conditions, record_water_years
from stochastics.recipe.sst import generate_sst_fixed_quota, lay_poisson_years
from stochastics.sampling.cells import estimate_cells
from stochastics.transposition.designs import UniformTranspositionDesign

GRID = GridDeclaration(1.0, 48, 1.0, antecedent_offset_steps=6, unit_system="USCustomary")
TOKEN = "a" * 64 + "#0"


@pytest.fixture(scope="module")
def world() -> World:
    """The two-storm fixture world of the temperature tests."""
    return World()


def _stratified(world: World, per_stratum: int = 60):
    """A two-stratum uniform-design recipe (depth-rank strata with their exact masses)."""
    return generate_sst_fixed_quota(UniformTranspositionDesign(2), world.catalog, world.kernels, grid=GRID,
                                    events_per_stratum=per_stratum, master_seed=3)


def test_each_stratum_is_spread_over_the_cells_and_their_pseudo_years(world: World) -> None:
    # Arrange
    recipe = _stratified(world)

    # Act: three water years, two pseudo-years each
    laid = lay_cells(recipe, water_years=[1990, 1991, 1992], pseudo_years=2)

    # Assert: 6 pseudo-years; each (cell, stratum) holds 20 events, 10 in each pseudo-year
    events = laid.events()
    year_id = np.asarray(events["year_id"])
    strata = np.asarray(events["stratum_id"])
    assert laid.manifest.counts.synthetic_years == 6
    for pseudo in range(6):
        for s in (0, 1):
            assert np.count_nonzero((year_id == pseudo) & (strata == s)) == 10
    block = laid.manifest.configuration[WATER_YEAR_CELLS]
    assert block["water_years"] == [1990, 1991, 1992] and block["pseudo_years"] == 2
    assert cell_years(laid).tolist() == [1990, 1990, 1991, 1991, 1992, 1992]
    for name in recipe.events().names:
        if name != "year_id":
            before, after = np.asarray(recipe.events()[name]), np.asarray(events[name])
            assert before.tolist() == after.tolist() if before.dtype.kind == "O" else \
                np.array_equal(before, after, equal_nan=True), name


def test_an_allocation_moves_events_between_cells_by_largest_remainder(world: World) -> None:
    # Arrange
    recipe = _stratified(world)

    # Act: cell 1 takes half of each stratum's 60 events
    laid = lay_cells(recipe, water_years=[1990, 1991, 1992], allocation=[0.25, 0.5, 0.25])

    # Assert
    cells = np.asarray(laid.events()["year_id"])
    assert np.bincount(cells).tolist() == [30, 60, 30]


def test_cell_inputs_recover_the_stratum_masses_and_relative_weights(world: World) -> None:
    # Arrange
    recipe = _stratified(world)
    laid = lay_cells(recipe, water_years=[1990, 1991], pseudo_years=3)

    # Act
    inputs = cell_inputs(laid)

    # Assert: the recipe's assembled weights sum to each stratum's mass; pseudo-years group by water year
    weight, strata = np.asarray(recipe.events()["weight"]), np.asarray(recipe.events()["stratum_id"])
    expected = np.array([weight[strata == s].sum() for s in (0, 1)])
    np.testing.assert_allclose(inputs["stratum_masses"], expected, rtol=1e-12)
    assert inputs["groups"].tolist() == [0, 0, 0, 1, 1, 1]
    np.testing.assert_allclose(inputs["cell_masses"], np.full(6, 1.0 / 6.0), rtol=1e-15)
    assert np.array_equal(inputs["cells"], np.asarray(laid.events()["year_id"]))
    assert np.all(inputs["weights"] == 1.0)
    estimate = estimate_cells(values=np.asarray(laid.events()["basin_average_depth"]), levels=np.array([0.5]),
                              rate=2.0, **inputs)
    assert np.all(np.isfinite(estimate.probability))


def test_initial_conditions_and_fragility_ride_on_the_cell_layout(world: World) -> None:
    # Arrange
    record = _record()
    water_years = record_water_years(record)[:3]
    laid = lay_cells(_stratified(world), water_years=water_years, pseudo_years=2)

    # Act: given water years, then one capacity uniform per pseudo-year
    warm = add_initial_conditions(laid, world.catalog, record, mode="season", per_year=True,
                                  cell_years=cell_years(laid))
    curve = ResponseCurve(np.array([0.0, 1.0, 2.0]), np.array([0.0, 0.5, 1.0]), load_units="ft", structure="dam")
    fragile = add_fragility(warm, [FragilityStructure(TOKEN, curve)])

    # Assert: the uniform is shared by every event of a pseudo-year and differs between pseudo-years
    events = fragile.events()
    u, year_id = np.asarray(events[capacity_column(TOKEN)]), np.asarray(events["year_id"])
    per_year = [np.unique(u[year_id == y]) for y in range(6)]
    assert all(values.size == 1 for values in per_year)
    assert len({float(values[0]) for values in per_year}) == 6


def test_the_layout_refuses_laid_multi_pass_and_thin_recipes(world: World) -> None:
    # Arrange
    recipe = _stratified(world, per_stratum=6)

    # Act / Assert
    with pytest.raises(RecipeValidationError, match="already laid"):
        lay_cells(lay_poisson_years(generate_sst_fixed_quota(UniformTranspositionDesign(), world.catalog,
                                                             world.kernels, grid=GRID, events_per_stratum=20,
                                                             master_seed=3), arrival_rate=2.0),
                  water_years=[1990])
    with pytest.raises(RecipeValidationError, match="at least two"):
        lay_cells(recipe, water_years=[1990, 1991], pseudo_years=2)
    with pytest.raises(ValueError, match="allocation"):
        lay_cells(_stratified(world), water_years=[1990, 1991], allocation=[0.9, 0.2])
    with pytest.raises(ValueError, match="water_years"):
        lay_cells(_stratified(world), water_years=[1990, 1990])
