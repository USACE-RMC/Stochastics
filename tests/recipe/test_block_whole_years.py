"""The block and whole water-year layouts: ``lay_block_years``, ``whole_year_layout`` and ``lay_whole_years``.

The references below are the Upper Trinity example's functions (the predecessor package's ``examples/trinity_above_dallas_2026``
``run_sst.py``: ``lay_block_years``, ``whole_year_layout``), copied with only their recipe plumbing removed. The year
draw (``EventDate.Year``) is the example's; the slot choice follows the package's stream policy, the PCG64 stream
``generator(master_seed, "BlockYears.Layout")``, where the script seeded ``default_rng`` with ``derive_seed``.
"""

from __future__ import annotations

import numpy as np
import pytest

from apply.test_temperature_apply import World
from recipe.test_initial_conditions import _record, _sst
from stochastics.random import MersenneTwister, derive_seed, generator
from stochastics.recipe import RecipeValidationError
from stochastics.recipe.initial_conditions import EVENT_DATE_YEAR_STREAM, record_water_years
from stochastics.recipe.sst import BLOCK_YEARS_STREAM, lay_block_years, lay_whole_years, whole_year_layout
from stochastics.streams import resolve


def _reference_block(storm_index, storm_years, water_years, *, rate, master_seed):
    """The example's ``lay_block_years`` year assignment, its slot choice on the package's PCG64 stream."""
    years = max(1, round(storm_index.size / rate))
    uniforms = MersenneTwister(derive_seed(int(master_seed), EVENT_DATE_YEAR_STREAM)).next_doubles(years)
    chosen = water_years[np.minimum((uniforms * water_years.size).astype(np.int64), water_years.size - 1)]
    event_years = storm_years[storm_index]
    rng = generator(int(master_seed), "BlockYears.Layout")
    year_id = np.zeros(storm_index.size, dtype=np.int32)
    unplaced = 0
    for w in np.unique(event_years).tolist():
        rows = np.flatnonzero(event_years == w)
        slots = np.flatnonzero(chosen == w)
        if slots.size == 0:
            unplaced += rows.size
            year_id[rows] = rng.integers(0, years, rows.size)
        else:
            year_id[rows] = rng.choice(slots, rows.size)
    return year_id, years, unplaced, chosen


def _reference_whole(storm_years, water_years, events):
    """The example's ``whole_year_layout``."""
    members = [np.flatnonzero(storm_years == w) for w in water_years.tolist()]
    counts = np.array([m.size for m in members])
    cycles, rest = divmod(int(events), int(counts.sum()))
    if rest or not cycles:
        raise ValueError("not a whole number of cycles")
    year_id = np.repeat(np.arange(cycles * water_years.size), np.tile(counts, cycles))
    return np.concatenate(members * cycles), year_id, np.tile(water_years, cycles)


@pytest.fixture(scope="module")
def world() -> World:
    return World()


@pytest.mark.parametrize(("storm_years", "rate", "seed"), [([1990, 2003], 3.0, 11), ([1990, 1975], 1.5, 2026)])
def test_lay_block_years_matches_the_example_draw_for_draw(world: World, storm_years, rate: float, seed: int) -> None:
    recipe = _sst(world)
    water_years = record_water_years(_record())
    storm_years = np.array(storm_years, dtype=np.int64)  # 1975 is outside the record: its events are unplaced
    laid = lay_block_years(recipe, storm_water_years=storm_years, water_years=water_years, rate=rate, master_seed=seed)
    storm_index = np.asarray(recipe.events()["storm_index"], dtype=np.int64)
    expected, years, unplaced, chosen = _reference_block(storm_index, storm_years, water_years, rate=rate, master_seed=seed)
    assert np.array_equal(laid.events()["year_id"], expected)
    block = laid.manifest.configuration["block_years"]
    assert laid.manifest.counts.synthetic_years == years == block["years"]
    assert block["unplaced_events"] == unplaced and block["stream"] == BLOCK_YEARS_STREAM
    assert (block["generator"], block["master_seed"]) == ("PCG64", seed)
    # the year draw is the example's, the EventDate.Year water year of every synthetic year
    uniforms = MersenneTwister(derive_seed(seed, EVENT_DATE_YEAR_STREAM)).next_doubles(years)
    assert np.array_equal(chosen, water_years[np.minimum((uniforms * water_years.size).astype(np.int64), water_years.size - 1)])
    # each event is placed once, inside the years
    assert expected.shape == storm_index.shape and expected.min() >= 0 and expected.max() < years
    # every placed event sits in a year whose record water year is its storm's own
    placed = np.isin(storm_years[storm_index], chosen)
    assert np.array_equal(chosen[expected[placed]], storm_years[storm_index][placed])
    assert resolve(BLOCK_YEARS_STREAM).status == "normative"


def test_lay_block_years_refuses_a_bad_rate_and_a_short_storm_table(world: World) -> None:
    recipe = _sst(world)
    water_years = record_water_years(_record())
    with pytest.raises(ValueError, match="rate"):
        lay_block_years(recipe, storm_water_years=[1990, 1991], water_years=water_years, rate=0.0)
    with pytest.raises(ValueError, match="storm_water_years"):
        lay_block_years(recipe, storm_water_years=[1990], water_years=water_years, rate=2.0)


def test_whole_year_layout_matches_the_example_and_places_every_storm_of_each_year() -> None:
    storm_years = np.array([2001, 2003, 2001, 1999, 2003, 2003, 2002])  # 1999 is outside the record and left out
    water_years = np.array([2001, 2002, 2003, 2004])  # 2004 holds no storm: an empty whole year
    storms, year_id, year_water = whole_year_layout(storm_years, water_years, 12)
    expected = _reference_whole(storm_years, water_years, 12)
    for got, want in zip((storms, year_id, year_water), expected, strict=True):
        assert np.array_equal(got, want)
    assert year_water.size == 8 and np.array_equal(year_water, np.tile(water_years, 2))
    for y, w in enumerate(year_water.tolist()):
        # each synthetic year holds every storm of its water year exactly once
        assert sorted(storms[year_id == y].tolist()) == np.flatnonzero(storm_years == w).tolist()
    with pytest.raises(ValueError, match="cycles"):
        whole_year_layout(storm_years, water_years, 13)


def test_lay_whole_years_writes_the_layout(world: World) -> None:
    recipe = _sst(world)  # 60 events
    storms, year_id, year_water = whole_year_layout(np.array([1990, 1991]), np.array([1990, 1991, 1992]), 60)
    own = np.asarray(recipe.events()["storm_index"], dtype=np.int64)  # the fixture's events stand in for the layout's order
    laid = lay_whole_years(recipe, year_id, year_water, storms=own, left_out=0)
    assert np.array_equal(laid.events()["year_id"], year_id)
    assert laid.manifest.counts.synthetic_years == 90
    assert laid.manifest.configuration["whole_years"]["water_years"] == year_water.tolist()
    with pytest.raises(ValueError, match="year_id"):
        lay_whole_years(recipe, year_id[:-1], year_water, storms=own, left_out=0)
    with pytest.raises(ValueError, match="storm order"):
        lay_whole_years(recipe, year_id, year_water, storms=storms, left_out=0)
    with pytest.raises(RecipeValidationError):
        lay_whole_years(laid, year_id, year_water, storms=own, left_out=0)  # already laid over years
    with pytest.raises(RecipeValidationError):
        lay_whole_years(_sst(world, realizations=2), year_id, year_water, storms=own, left_out=0)


def test_lay_whole_years_records_a_named_layout(world: World) -> None:
    # Arrange
    recipe = _sst(world)  # 60 events
    _, year_id, year_water = whole_year_layout(np.array([1990, 1991]), np.array([1990, 1991, 1992]), 60)
    own = np.asarray(recipe.events()["storm_index"], dtype=np.int64)

    # Act
    plain = lay_whole_years(recipe, year_id, year_water, storms=own, left_out=0)
    named = lay_whole_years(recipe, year_id, year_water, storms=own, left_out=0, layout="seasonal whole water years")

    # Assert
    assert plain.manifest.configuration["whole_years"]["layout"] == "balanced cycles of whole record water years"
    assert named.manifest.configuration["whole_years"]["layout"] == "seasonal whole water years"
    with pytest.raises(ValueError, match="layout"):
        lay_whole_years(recipe, year_id, year_water, storms=own, left_out=0, layout="")
