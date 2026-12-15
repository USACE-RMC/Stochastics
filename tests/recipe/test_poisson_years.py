"""Poisson synthetic years over IID storm-transposition events, and one record water year per synthetic year."""

from __future__ import annotations

from datetime import datetime, timedelta
from types import SimpleNamespace

import numpy as np
import pytest

from apply.test_temperature_apply import World
from recipe.test_initial_conditions import FIRST, SLOTS, _record, _sst, _ticks
from stochastics.identity import dotnet_ticks
from stochastics.random import MersenneTwister, derive_seed
from stochastics.recipe import GridDeclaration, RecipeValidationError
from stochastics.recipe.initial_conditions import (
    COMPLETE_WATER_YEAR_DAYS,
    EVENT_DATE_YEAR_STREAM,
    INITIAL_CONDITIONS,
    add_initial_conditions,
    anchor_water_years,
    candidate_days,
    record_water_years,
    season_window,
)
from stochastics.recipe.parquet import read_recipe, write_recipe
from stochastics.recipe.sst import (
    FIXED_QUOTA_AS_IID,
    POISSON_YEAR_ASSIGN_STREAM,
    SST_WEIGHT_SCOPE,
    _check_layable,
    generate_sst_fixed_quota,
    lay_poisson_years,
)
from stochastics.records.states import StateRecord
from stochastics.streams import resolve
from stochastics.transposition.designs import UniformTranspositionDesign


@pytest.fixture(scope="module")
def world() -> World:
    """The two-storm fixture world of the temperature tests."""
    return World()


@pytest.fixture(scope="module")
def record() -> StateRecord:
    """The synthetic forty-year state record."""
    return _record()


def test_events_are_laid_uniformly_over_round_n_over_lambda_years(world: World) -> None:
    """Y = round(N / lambda); row i in year floor(u_i Y) with u from the PoissonYears.Assign stream."""
    # Arrange
    recipe = _sst(world)  # 60 events of one stratum
    # Act
    laid = lay_poisson_years(recipe, arrival_rate=7.0, master_seed=11)
    # Assert
    years = round(60 / 7.0)
    u = MersenneTwister(derive_seed(11, POISSON_YEAR_ASSIGN_STREAM)).next_doubles(60)
    assert laid.manifest.counts.synthetic_years == years
    assert np.array_equal(laid.events()["year_id"], np.minimum((u * years).astype(np.int64), years - 1))
    block = laid.manifest.configuration["poisson_years"]
    assert block["layout"] == "multinomial" and block["effective_rate"] == 60 / years
    assert POISSON_YEAR_ASSIGN_STREAM in {s.name for s in laid.manifest.streams}
    for name in recipe.events().names:
        if name != "year_id":
            assert np.array_equal(laid.events()[name], recipe.events()[name])


def test_stratified_laid_and_full_uncertainty_recipes_are_refused(world: World) -> None:
    """Only IID target-law rows compose into Poisson years."""
    # Arrange
    grid = GridDeclaration(1.0, 48, 1.0, antecedent_offset_steps=6, unit_system="USCustomary")
    stratified = generate_sst_fixed_quota(UniformTranspositionDesign(2), world.catalog, world.kernels, grid=grid,
                                          events_per_stratum=30, master_seed=3)
    laid = lay_poisson_years(_sst(world), arrival_rate=5.0)
    # Act / Assert
    with pytest.raises(RecipeValidationError) as refused:
        lay_poisson_years(stratified, arrival_rate=5.0)
    assert refused.value.code == FIXED_QUOTA_AS_IID
    with pytest.raises(RecipeValidationError, match="already laid"):
        lay_poisson_years(laid, arrival_rate=5.0)
    with pytest.raises(RecipeValidationError, match="several realizations"):
        lay_poisson_years(_sst(world, mode="FullUncertainty", realizations=2), arrival_rate=5.0)
    with pytest.raises(ValueError, match="arrival_rate"):
        lay_poisson_years(_sst(world), arrival_rate=0.0)


def test_record_water_years_are_the_complete_october_to_september_years(record: StateRecord) -> None:
    """The 1980-2019 calendar record holds water years 1981 through 2019 complete (1980 and 2020 are partial)."""
    assert record_water_years(record).tolist() == list(range(1981, 2020))


@pytest.mark.parametrize("mode", ["season", "date"])
def test_every_event_of_a_synthetic_year_reads_one_record_water_year(world: World, record: StateRecord,
                                                                     mode: str, tmp_path) -> None:
    """A year's events anchor in the water year its EventDate.Year uniform picks; each date stays in its window."""
    # Arrange
    laid = lay_poisson_years(_sst(world), arrival_rate=3.0, master_seed=5)
    # Act
    warm = add_initial_conditions(laid, world.catalog, record, mode=mode, per_year=True)
    # Assert
    events = warm.events()
    day = (events["resampled_date"] - _ticks(0)) // 864_000_000_000
    water_years = record_water_years(record)
    years = laid.manifest.counts.synthetic_years
    u = MersenneTwister(derive_seed(laid.manifest.seeds.master_seed, EVENT_DATE_YEAR_STREAM)).next_doubles(years)
    expected = water_years[np.minimum((u * water_years.size).astype(np.int64), water_years.size - 1)]
    for row in range(events.rows):
        storm_ticks = int(events["driver_date"][row])
        anchor = anchor_water_years(record, np.array([day[row]]), storm_ticks)[0]
        assert anchor == expected[events["year_id"][row]]
        assert day[row] in set(candidate_days(record, storm_ticks, season_window(mode)).tolist())
    for column in SLOTS:
        assert np.array_equal(events[column.name], record.values(column.name)[day])
    block = warm.manifest.configuration["event_dependence"]
    assert block["per_year"]["water_years"] == water_years.tolist()
    assert EVENT_DATE_YEAR_STREAM in block["streams"]
    # the shared water year survives a Parquet round trip
    write_recipe(tmp_path / "r", warm)
    assert read_recipe(tmp_path / "r").manifest.configuration["event_dependence"]["per_year"] == block["per_year"]


def test_per_year_needs_a_recipe_laid_over_years(world: World, record: StateRecord) -> None:
    """Without synthetic years there is no year to share."""
    with pytest.raises(RecipeValidationError) as refused:
        add_initial_conditions(_sst(world), world.catalog, record, mode="season", per_year=True)
    assert refused.value.code == INITIAL_CONDITIONS


def test_without_per_year_the_dates_are_unchanged_by_the_years(world: World, record: StateRecord) -> None:
    """Laying years moves no date draw of the per-event rule."""
    # Act
    plain = add_initial_conditions(_sst(world), world.catalog, record, mode="date")
    laid = add_initial_conditions(lay_poisson_years(_sst(world), arrival_rate=3.0), world.catalog, record,
                                  mode="date")
    # Assert
    assert np.array_equal(plain.events()["resampled_date"], laid.events()["resampled_date"])


def test_laying_years_keeps_every_table_of_the_recipe(world: World, record: StateRecord) -> None:
    """A recipe that already carries initial conditions keeps its slots and state columns."""
    # Arrange
    warm = add_initial_conditions(_sst(world), world.catalog, record, mode="date")
    # Act
    laid = lay_poisson_years(warm, arrival_rate=4.0)
    # Assert
    assert laid.slots.content_sha256 == warm.slots.content_sha256
    for column in SLOTS:
        assert np.array_equal(laid.events()[column.name], warm.events()[column.name])


def test_anchors_shift_in_leap_free_days_across_29_february(record: StateRecord) -> None:
    """A candidate's anchor is the anchor's day of year in every record year, whatever a leap day between them does."""
    # Arrange: 1 March lies 152 leap-free days after 30 September, with a 29 February between them in 2016 only.
    days = np.array([(datetime(year, 3, 1) - FIRST).days for year in (2015, 2016)])
    driver = dotnet_ticks(datetime(2010, 9, 30))
    # Act
    anchors = anchor_water_years(record, days, driver)
    # Assert: 30 September of 2014 and 2015 close the water years 2014 and 2015.
    assert anchors.tolist() == [2014, 2015]


def test_anchors_wrap_the_year_and_keep_a_window_across_the_water_year_boundary(record: StateRecord) -> None:
    """A storm's window that crosses 1 October, or the new year, stays in the storm's own water year."""
    # Arrange
    october = np.array([(datetime(2000, 10, 5) - FIRST).days])
    december = np.array([(datetime(1999, 12, 28) - FIRST).days])
    # Act / Assert
    assert anchor_water_years(record, october, dotnet_ticks(datetime(2010, 9, 30))).tolist() == [2000]
    assert anchor_water_years(record, december, dotnet_ticks(datetime(2010, 1, 3))).tolist() == [2000]
    assert anchor_water_years(record, october, dotnet_ticks(datetime(2010, 10, 1))).tolist() == [2001]


def test_a_water_year_needs_its_complete_days() -> None:
    """A water year short of ``COMPLETE_WATER_YEAR_DAYS`` complete days cannot be drawn."""
    # Arrange: 1 October 2000 is record day 7579; water year 2001 keeps 364 complete days.
    missing = (datetime(2000, 11, 1) - FIRST).days
    # Act
    years = record_water_years(_record(missing=(missing,)))
    # Assert
    assert COMPLETE_WATER_YEAR_DAYS == 365
    assert 2001 not in years.tolist() and 2000 in years.tolist()


def test_the_new_streams_are_normative_rows_of_the_registry() -> None:
    """Both streams resolve as ratified normative rows, with the layout their generators draw."""
    assert resolve(POISSON_YEAR_ASSIGN_STREAM).status == "normative"
    assert resolve(EVENT_DATE_YEAR_STREAM).layout.startswith("SP table")


def test_at_least_one_year_is_laid(world: World) -> None:
    """A rate above the event count lays every event in the one year."""
    # Act
    laid = lay_poisson_years(_sst(world), arrival_rate=1000.0)
    # Assert
    assert laid.manifest.counts.synthetic_years == 1
    assert np.all(laid.events()["year_id"] == 0)
    assert laid.manifest.configuration["poisson_years"]["effective_rate"] == 60.0


def test_the_seed_defaults_to_the_recipes_own(world: World) -> None:
    """The recipe's master seed, recorded with the stream's derived seed and the layout's hash."""
    # Arrange
    recipe = _sst(world)
    # Act
    block = lay_poisson_years(recipe, arrival_rate=3.0).manifest.configuration["poisson_years"]
    # Assert
    assert block["master_seed"] == recipe.manifest.seeds.master_seed
    assert block["stream_seed"] == derive_seed(block["master_seed"], POISSON_YEAR_ASSIGN_STREAM)
    assert len(block["year_id_sha256"]) == 64


@pytest.mark.parametrize(("arguments", "kind", "message"), [
    ({"arrival_rate": -1.0}, ValueError, "arrival_rate"),
    ({"arrival_rate": float("nan")}, ValueError, "arrival_rate"),
    ({"arrival_rate": float("inf")}, ValueError, "arrival_rate"),
    ({"arrival_rate": 1.0, "master_seed": -1}, ValueError, "master_seed"),
    ({"arrival_rate": 1.0, "master_seed": 2 ** 31}, ValueError, "master_seed"),
    ({"arrival_rate": 1.0, "master_seed": True}, ValueError, "master_seed")])
def test_laying_refuses_a_rate_or_seed_out_of_its_domain(world: World, arguments: dict, kind: type,
                                                         message: str) -> None:
    """The refusals name the argument."""
    with pytest.raises(kind, match=message):
        lay_poisson_years(_sst(world), **arguments)


def test_laying_refuses_anything_but_a_recipe() -> None:
    """A manifest or a path is not a recipe."""
    with pytest.raises(TypeError, match="Recipe"):
        lay_poisson_years("recipe", arrival_rate=1.0)  # type: ignore[arg-type]


def test_laying_refuses_a_weight_scope_other_than_iid_events() -> None:
    """A scope outside the IID events and the fixed quotas is refused by name."""
    # Arrange
    counts = SimpleNamespace(realizations=1, synthetic_years=None)
    annual = SimpleNamespace(manifest=SimpleNamespace(counts=counts, weight_scope="annual-maximum"))
    # Act / Assert
    with pytest.raises(RecipeValidationError) as refused:
        _check_layable(annual)
    assert refused.value.code == SST_WEIGHT_SCOPE


def test_per_year_refuses_a_record_of_no_complete_water_year(world: World) -> None:
    """Every water year misses more days than the rule allows."""
    # Arrange
    gappy = _record(missing=tuple(range(0, 14_610, 100)))
    laid = lay_poisson_years(_sst(world), arrival_rate=3.0)
    # Act / Assert
    with pytest.raises(RecipeValidationError, match="no water year") as refused:
        add_initial_conditions(laid, world.catalog, gappy, mode="season", per_year=True)
    assert refused.value.code == INITIAL_CONDITIONS


def test_per_year_refuses_a_water_year_with_no_day_in_the_window(world: World) -> None:
    """The drawn year holds no complete day in a storm's window, though another year does."""
    # Arrange: water year 2016 alone is complete, and it misses the first storm's day; 2015 holds that day.
    start = datetime(2014, 12, 1)
    count = (datetime(2016, 10, 1) - start).days
    ticks = np.array([dotnet_ticks(start + timedelta(days=day)) for day in range(count)], dtype=np.int64)
    values = {column.name: np.arange(count, dtype=np.float64) for column in SLOTS}
    values[SLOTS[0].name][(datetime(2015, 12, 30) - start).days] = np.nan
    short = StateRecord("USCustomary", SLOTS, ticks, values)
    laid = lay_poisson_years(_sst(world), arrival_rate=3.0)
    # Act / Assert
    assert record_water_years(short).tolist() == [2016]
    with pytest.raises(RecipeValidationError, match="water year 2016") as refused:
        add_initial_conditions(laid, world.catalog, short, mode="date", half_width=0, per_year=True)
    assert refused.value.code == INITIAL_CONDITIONS


def test_per_year_works_under_the_seasonal_kernel(world: World, record: StateRecord) -> None:
    """The default mode's probabilities are renormalized over the shared year's candidates."""
    # Arrange
    laid = lay_poisson_years(_sst(world), arrival_rate=3.0, master_seed=5)
    # Act
    warm = add_initial_conditions(laid, world.catalog, record, per_year=True)
    # Assert
    events = warm.events()
    day = (events["resampled_date"] - _ticks(0)) // 864_000_000_000
    for year in np.unique(events["year_id"]):
        rows = np.flatnonzero(events["year_id"] == year)
        anchors = {int(anchor_water_years(record, day[[row]], int(events["driver_date"][row]))[0]) for row in rows}
        assert len(anchors) == 1


def test_per_year_refuses_a_recipe_that_already_records_the_stream(world: World, record: StateRecord) -> None:
    """A recipe laid twice over the year stream would draw it twice."""
    # Arrange
    warm = add_initial_conditions(lay_poisson_years(_sst(world), arrival_rate=3.0), world.catalog, record,
                                  mode="date", per_year=True)
    # Act / Assert
    with pytest.raises(RecipeValidationError):
        add_initial_conditions(warm, world.catalog, record, mode="date", per_year=True)
