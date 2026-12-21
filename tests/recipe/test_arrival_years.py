"""Synthetic years of the arrival models: ``lay_years``, the direct year counts and the water-year coupling.

Poisson is ``lay_poisson_years`` and ``poisson_year_counts`` bit for bit (the Poisson reduction); the negative-binomial, binomial and
empirical layouts follow their stated streams; the water-year-coupled layout draws each synthetic year's water year
exactly as ``add_initial_conditions(per_year=True)`` later does, and refuses per-event initial conditions.
"""

from __future__ import annotations

import math

import numpy as np
import pytest
from apply.test_temperature_apply import World
from kernel_cases import NAMES
from recipe.test_initial_conditions import _record, _sst, _ticks
from recipe.test_sst_generators import Bound, _fixture_sampler
from scipy import special

from stochastics.random import MersenneTwister, derive_seed
from stochastics.recipe import RecipeValidationError
from stochastics.recipe.initial_conditions import (
    add_initial_conditions,
    anchor_water_years,
    record_water_years,
    synthetic_water_years,
)
from stochastics.recipe.sst import (
    ARRIVAL_ACTIVITY_STREAM,
    INDEPENDENT_YEAR_COUNT_STREAM,
    POISSON_YEAR_ASSIGN_STREAM,
    arrival_year_counts,
    generate_sst_iid,
    lay_poisson_years,
    lay_years,
    poisson_year_counts,
)
from stochastics.records.states import StateRecord
from stochastics.transposition.arrivals import (
    BinomialArrivals,
    EmpiricalYearArrivals,
    NegativeBinomialArrivals,
    PoissonArrivals,
    WaterYearCoupledArrivals,
)


@pytest.fixture(scope="module")
def world() -> World:
    """The two-storm fixture world of the temperature tests."""
    return World()


@pytest.fixture(scope="module")
def record() -> StateRecord:
    """The synthetic forty-year state record (water years 1981-2019)."""
    return _record()


def _coupled(record: StateRecord, rate: float = 6.0, activity: str = "gamma") -> WaterYearCoupledArrivals:
    """A two-class coupled model on the record's 39 water years."""
    years = record_water_years(record)
    rng = np.random.default_rng(5)
    counts = np.column_stack([rng.poisson(2.0, years.size), rng.negative_binomial(1.6, 0.5, years.size)])
    return WaterYearCoupledArrivals(rate, [1.0, 2.0], [0.4, 0.2], counts, years, [8.0, 1.6], activity=activity)


def _depths(world: World, recipe) -> np.ndarray:
    """Each event's storm source depth, a stand-in reference-scale depth."""
    storms = np.asarray(recipe.events()["storm_index"])
    return np.array([world.catalog.storms[j].source_basin_average_depth for j in storms], dtype=np.float64)


def test_poisson_lay_years_is_lay_poisson_years_bit_for_bit(world: World) -> None:
    """The Poisson reduction: a Poisson model (or an infinite shape) takes the Poisson layout and writes nothing new."""
    recipe = _sst(world)
    reference = lay_poisson_years(recipe, arrival_rate=7.0, master_seed=11)
    for model in (PoissonArrivals(7.0), NegativeBinomialArrivals(7.0, math.inf), BinomialArrivals(7.0, math.inf)):
        laid = lay_years(recipe, arrivals=model, master_seed=11)
        assert laid.fingerprint == reference.fingerprint
        assert "arrival_model" not in laid.manifest.configuration


def test_negative_binomial_years_are_a_dirichlet_multinomial_layout(world: World) -> None:
    """eps_y = gammaincinv(k, u_y) on ArrivalYears.Activity; event i in the year its Assign uniform reaches."""
    # Arrange
    recipe = _sst(world)  # 60 events
    model = NegativeBinomialArrivals(6.0, 1.5)
    # Act
    laid = lay_years(recipe, arrivals=model, master_seed=11)
    # Assert
    years = round(60 / 6.0)
    eps = special.gammaincinv(1.5, MersenneTwister(derive_seed(11, ARRIVAL_ACTIVITY_STREAM)).next_doubles(years))
    u = MersenneTwister(derive_seed(11, POISSON_YEAR_ASSIGN_STREAM)).next_doubles(60)
    cumulative = np.cumsum(eps)
    expected = np.minimum(np.searchsorted(cumulative, u * cumulative[-1], side="right"), years - 1)
    assert np.array_equal(laid.events()["year_id"], expected)
    block = laid.manifest.configuration["arrival_model"]
    assert block["family"] == "negative-binomial" and block["layout"] == "dirichlet-multinomial"
    assert block["parameters"]["shape"] == "1.5" and block["years"] == years
    assert {s.name for s in laid.manifest.streams} >= {ARRIVAL_ACTIVITY_STREAM, POISSON_YEAR_ASSIGN_STREAM}
    assert "poisson_years" not in laid.manifest.configuration


def test_binomial_and_empirical_years_respect_their_slots(world: World) -> None:
    """Binomial years hold at most n events; empirical years at most their resampled record count."""
    recipe = _sst(world)
    binomial = lay_years(recipe, arrivals=BinomialArrivals(6.0, 8), master_seed=3)
    counts = np.bincount(binomial.events()["year_id"], minlength=binomial.manifest.counts.synthetic_years)
    assert counts.max() <= 8 and counts.sum() == 60
    assert binomial.manifest.configuration["arrival_model"]["layout"] == "hypergeometric"
    empirical = lay_years(recipe, arrivals=EmpiricalYearArrivals(6.0, [3, 9, 0, 12, 6]), master_seed=3)
    assert empirical.manifest.configuration["arrival_model"]["layout"] == "empirical-slots"
    assert np.bincount(empirical.events()["year_id"]).max() <= 12
    with pytest.raises(ValueError, match="cannot hold"):
        lay_years(recipe, arrivals=BinomialArrivals(11.0, 11), master_seed=3)  # round(60 / 11) = 5 years: 55 slots


def test_coupled_years_share_their_water_year_with_the_initial_conditions(world: World, record: StateRecord) -> None:
    """The layout's water years are the EventDate.Year draws the per-year initial conditions read."""
    # Arrange
    recipe = _sst(world)
    model = _coupled(record)
    depths = _depths(world, recipe)
    # Act
    laid = lay_years(recipe, arrivals=model, master_seed=5, water_years=record_water_years(record),
                     class_depths=depths)
    warm = add_initial_conditions(laid, world.catalog, record, mode="season", per_year=True, master_seed=5)
    # Assert
    years = laid.manifest.counts.synthetic_years
    drawn = synthetic_water_years(record_water_years(record), years, 5)
    u = MersenneTwister(derive_seed(5, "EventDate.Year")).next_doubles(years)
    water = record_water_years(record)
    assert np.array_equal(drawn, water[np.minimum((u * water.size).astype(np.int64), water.size - 1)])
    events = warm.events()
    day = (events["resampled_date"] - _ticks(0)) // 864_000_000_000
    for row in range(events.rows):
        anchor = anchor_water_years(record, np.array([day[row]]), int(events["driver_date"][row]))[0]
        assert anchor == drawn[events["year_id"][row]]
    block = laid.manifest.configuration["arrival_model"]
    assert block["family"] == "water-year-coupled" and block["water_year_draw"]["master_seed"] == 5
    assert sum(block["class_event_counts"]) == 60


def test_coupled_years_refuse_per_event_initial_conditions_and_another_seed(world: World,
                                                                            record: StateRecord) -> None:
    """No per-event initial conditions under the coupling; the IC water years must be the layout's."""
    recipe = _sst(world)
    laid = lay_years(recipe, arrivals=_coupled(record), master_seed=5, water_years=record_water_years(record),
                     class_depths=_depths(world, recipe))
    with pytest.raises(RecipeValidationError, match="per-event initial conditions"):
        add_initial_conditions(laid, world.catalog, record, mode="season")
    with pytest.raises(RecipeValidationError, match="another seed"):
        add_initial_conditions(laid, world.catalog, record, mode="season", per_year=True, master_seed=6)
    with pytest.raises(ValueError, match="water years must be the arrival model's"):
        lay_years(recipe, arrivals=_coupled(record), master_seed=5, water_years=[1990, 1991],
                  class_depths=_depths(world, recipe))
    with pytest.raises(ValueError, match="class_depths"):
        lay_years(recipe, arrivals=_coupled(record), master_seed=5, water_years=record_water_years(record))


def test_coupled_posterior_mean_layout_draws_no_activity_uniform(world: World, record: StateRecord) -> None:
    """The posterior-mean mode lays the classes on E[eps | W] and records no activity stream."""
    recipe = _sst(world)
    laid = lay_years(recipe, arrivals=_coupled(record, activity="posterior-mean"), master_seed=5,
                     water_years=record_water_years(record), class_depths=_depths(world, recipe))
    assert ARRIVAL_ACTIVITY_STREAM not in laid.manifest.configuration["arrival_model"]["streams"]


def test_direct_year_counts_invert_the_same_uniforms() -> None:
    """The Poisson reduction and the model ppf on the IndependentEvents:YearCounts stream; the coupled family is refused."""
    sampler = _fixture_sampler()
    assert np.array_equal(arrival_year_counts(sampler, 40, master_seed=17, arrivals=PoissonArrivals(1.0)),
                          poisson_year_counts(sampler, 40, master_seed=17))
    model = NegativeBinomialArrivals(1.0, 1.2)
    counts = arrival_year_counts(sampler, 40, master_seed=17, arrivals=model)
    u = MersenneTwister(derive_seed(17, INDEPENDENT_YEAR_COUNT_STREAM)).next_doubles(40)
    assert np.array_equal(counts, model.with_mean(sampler.arrival_rate).count_ppf(u))
    with pytest.raises(ValueError, match="lay_years"):
        arrival_year_counts(sampler, 40, master_seed=17,
                            arrivals=WaterYearCoupledArrivals(1.0, [1.0], [0.3], [[0], [2]], [1, 2], [1.0]))


def test_generate_sst_iid_takes_an_arrival_model() -> None:
    """The NB years of generate_sst_iid record configuration.arrival_model; Poisson stays configuration.poisson_years."""
    sampler, grid = _fixture_sampler(), Bound(NAMES[0]).grid(2.0)
    recipe = generate_sst_iid(sampler, grid=grid, master_seed=17, years=25,
                              arrivals=NegativeBinomialArrivals(1.0, 2.0))
    counts = arrival_year_counts(sampler, 25, master_seed=17, arrivals=NegativeBinomialArrivals(1.0, 2.0))
    assert np.array_equal(recipe.events()["year_id"], np.repeat(np.arange(25), counts))
    assert recipe.manifest.configuration["arrival_model"]["layout"] == "direct-year-counts"
    poisson = generate_sst_iid(sampler, grid=grid, master_seed=17, years=25, arrivals=PoissonArrivals(1.0))
    assert poisson.fingerprint == generate_sst_iid(sampler, grid=grid, master_seed=17, years=25).fingerprint


def test_coupled_years_draw_from_the_ascending_water_years_whatever_the_order_given(world: World,
                                                                                   record: StateRecord) -> None:
    """The water years in any order lay the same years, so the initial conditions read the years the layout drew."""
    # Arrange
    recipe = _sst(world)
    water = record_water_years(record)
    depths = _depths(world, recipe)
    # Act
    ascending = lay_years(recipe, arrivals=_coupled(record), master_seed=5, water_years=water, class_depths=depths)
    descending = lay_years(recipe, arrivals=_coupled(record), master_seed=5, water_years=water[::-1].copy(),
                           class_depths=depths)
    # Assert
    assert descending.fingerprint == ascending.fingerprint
    warm = add_initial_conditions(descending, world.catalog, record, mode="season", per_year=True, master_seed=5)
    drawn = synthetic_water_years(water, descending.manifest.counts.synthetic_years, 5)
    events = warm.events()
    day = (events["resampled_date"] - _ticks(0)) // 864_000_000_000
    for row in range(events.rows):
        anchor = anchor_water_years(record, np.array([day[row]]), int(events["driver_date"][row]))[0]
        assert anchor == drawn[events["year_id"][row]]


def test_initial_conditions_refuse_a_layout_whose_synthetic_water_years_differ(world: World,
                                                                              record: StateRecord) -> None:
    """The recorded synthetic water-year hash must be the years the initial conditions draw."""
    from dataclasses import replace
    recipe = _sst(world)
    laid = lay_years(recipe, arrivals=_coupled(record), master_seed=5, water_years=record_water_years(record),
                     class_depths=_depths(world, recipe))
    configuration = dict(laid.manifest.configuration)
    arrival = dict(configuration["arrival_model"])
    arrival["water_year_draw"] = {**arrival["water_year_draw"], "synthetic_water_years_sha256": "0" * 64}
    configuration["arrival_model"] = arrival
    forged = laid._with_events(replace(laid.manifest, configuration=configuration, chunks=(), members={}),
                               {name: laid.events()[name] for name in laid.events().names})
    with pytest.raises(RecipeValidationError, match="synthetic water years"):
        add_initial_conditions(forged, world.catalog, record, mode="season", per_year=True, master_seed=5)


def test_coupled_allocation_conditions_on_drawn_years_and_class_totals(world):
    from scipy import stats

    recipe = _sst(world)
    law = WaterYearCoupledArrivals(30., [0], [1], [[0], [8]], [2000, 2001], [.5], activity="posterior-mean")
    # Enumerate the four equally likely record pairs. Conditioning on 60 alone changes their probabilities.
    activity = np.array([[1, 1], [1, 17], [17, 1], [17, 17]]) / 9
    allocation = stats.binom.sf(44, 60, activity[:, 0] / activity.sum(axis=1))
    likelihood = stats.poisson.pmf(60, 30 * activity.sum(axis=1))
    assert allocation.mean() == pytest.approx(.250034, abs=1e-6)
    assert np.average(allocation, weights=likelihood) == pytest.approx(.5, abs=1e-6)
    seen = set()
    for seed in range(32):
        years = synthetic_water_years(np.array([2000, 2001]), 2, seed)
        pair = int(years[0] - 2000) * 2 + int(years[1] - 2000)
        seen.add(pair)
        laid = lay_years(recipe, arrivals=law, water_years=[2000, 2001], class_depths=np.ones(60), master_seed=seed)
        assert laid.manifest.configuration["arrival_model"]["conditioning"] == "drawn-water-years-activities-and-class-totals"
        uniforms = MersenneTwister(derive_seed(seed, POISSON_YEAR_ASSIGN_STREAM)).next_doubles(60)
        expected = np.asarray(uniforms) >= activity[pair, 0] / activity[pair].sum()
        np.testing.assert_array_equal(laid.events()["year_id"], expected)
    assert seen == set(range(4))
