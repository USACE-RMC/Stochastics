"""Initial conditions of enumerated water-year cells: each synthetic year reads a water year it is given, not drawn."""

from __future__ import annotations

import numpy as np
import pytest

from apply.test_temperature_apply import World
from recipe.test_initial_conditions import SLOTS, _record, _sst, _ticks
from stochastics.random import MersenneTwister, derive_seed
from stochastics.recipe import RecipeValidationError
from stochastics.recipe.initial_conditions import (
    EVENT_DATE_YEAR_STREAM,
    INITIAL_CONDITIONS,
    add_initial_conditions,
    anchor_water_years,
    record_water_years,
)
from stochastics.recipe.sst import lay_poisson_years
from stochastics.records.states import StateRecord


@pytest.fixture(scope="module")
def world() -> World:
    """The two-storm fixture world of the temperature tests."""
    return World()


@pytest.fixture(scope="module")
def record() -> StateRecord:
    """The synthetic forty-year state record."""
    return _record()


def _drawn_years(laid, record: StateRecord) -> np.ndarray:
    """The water years ``per_year=True`` draws for the laid recipe's synthetic years."""
    water_years = record_water_years(record)
    years = laid.manifest.counts.synthetic_years
    u = MersenneTwister(derive_seed(laid.manifest.seeds.master_seed, EVENT_DATE_YEAR_STREAM)).next_doubles(years)
    return water_years[np.minimum((u * water_years.size).astype(np.int64), water_years.size - 1)]


@pytest.mark.parametrize("mode", ["season", "date", "seasonal-kernel"])
def test_cells_given_the_drawn_years_reproduce_the_per_year_draw_bit_for_bit(world: World, record: StateRecord,
                                                                             mode: str) -> None:
    """Fixing each year's water year to the one the plain law draws leaves every state value unchanged."""
    # Arrange
    laid = lay_poisson_years(_sst(world), arrival_rate=3.0, master_seed=5)
    plain = add_initial_conditions(laid, world.catalog, record, mode=mode, per_year=True)

    # Act
    cells = add_initial_conditions(laid, world.catalog, record, mode=mode, per_year=True,
                                   cell_years=_drawn_years(laid, record))

    # Assert: the cell path is the per-year law conditioned on the water year
    for name in ["driver_date", "resampled_date", *[column.name for column in SLOTS]]:
        assert np.array_equal(cells.events()[name], plain.events()[name], equal_nan=True), name


def test_every_event_reads_the_water_year_of_its_cell(world: World, record: StateRecord) -> None:
    """An enumerated layout (water years in turn) anchors each event in its own cell's year."""
    # Arrange: synthetic year k takes the k-th record water year, cyclically
    laid = lay_poisson_years(_sst(world), arrival_rate=3.0, master_seed=5)
    water_years = record_water_years(record)
    cell_years = water_years[np.arange(laid.manifest.counts.synthetic_years) % water_years.size]

    # Act
    warm = add_initial_conditions(laid, world.catalog, record, mode="season", per_year=True, cell_years=cell_years)

    # Assert
    events = warm.events()
    day = (events["resampled_date"] - _ticks(0)) // 864_000_000_000
    for row in range(events.rows):
        anchor = anchor_water_years(record, np.array([day[row]]), int(events["driver_date"][row]))[0]
        assert anchor == cell_years[events["year_id"][row]]
    block = warm.manifest.configuration["event_dependence"]
    assert EVENT_DATE_YEAR_STREAM not in block["streams"]
    assert EVENT_DATE_YEAR_STREAM not in {stream.name for stream in warm.manifest.streams}
    assert block["per_year"]["cell_years"] == cell_years.tolist()
    assert "stream" not in block["per_year"]


def test_cell_years_need_per_year_and_one_record_year_per_synthetic_year(world: World, record: StateRecord) -> None:
    """Refusals: no per_year, the wrong length, and a year the record does not hold complete."""
    # Arrange
    laid = lay_poisson_years(_sst(world), arrival_rate=3.0, master_seed=5)
    years = laid.manifest.counts.synthetic_years
    water_years = record_water_years(record)

    # Act / Assert
    with pytest.raises(ValueError, match="per_year"):
        add_initial_conditions(laid, world.catalog, record, mode="season", cell_years=np.full(years, water_years[0]))
    with pytest.raises(RecipeValidationError) as refused:
        add_initial_conditions(laid, world.catalog, record, mode="season", per_year=True,
                               cell_years=np.full(years + 1, water_years[0]))
    assert refused.value.code == INITIAL_CONDITIONS
    with pytest.raises(RecipeValidationError, match="1980"):
        add_initial_conditions(laid, world.catalog, record, mode="season", per_year=True,
                               cell_years=np.full(years, 1980))


def test_a_cell_laid_recipe_reads_the_water_years_of_its_layout(world: World, record: StateRecord) -> None:
    """A recipe laid over water-year cells takes its cells' water years by default and refuses any other layout."""
    # Arrange
    from recipe.test_cells import _stratified
    from stochastics.recipe.cells import cell_years, lay_cells

    water_years = record_water_years(record)[:3]
    laid = lay_cells(_stratified(world), water_years=water_years, pseudo_years=2)
    other = np.asarray(record_water_years(record)[10:13]).repeat(2)

    # Act
    warm = add_initial_conditions(laid, world.catalog, record, mode="season", per_year=True)

    # Assert
    assert warm.manifest.configuration["event_dependence"]["per_year"]["cell_years"] == cell_years(laid).tolist()
    with pytest.raises(RecipeValidationError, match="laid over water-year cells"):
        add_initial_conditions(laid, world.catalog, record, mode="season", per_year=True, cell_years=other)
    with pytest.raises(RecipeValidationError, match="per_year=True"):
        add_initial_conditions(laid, world.catalog, record, mode="season")
