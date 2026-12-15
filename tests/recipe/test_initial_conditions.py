"""Initial conditions of storm-transposition events, resampled coherently from a state record (season and date arms;
the seasonal-kernel default is tested in ``test_seasonal_window``)."""

from __future__ import annotations

from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pytest

from apply.test_temperature_apply import World
from stochastics.chains.season import day_of_year, month_of
from stochastics.identity import dotnet_ticks
from stochastics.random import INT32_MAX, MersenneTwister, derive_seed
from stochastics.recipe import GridDeclaration, RecipeValidationError
from stochastics.recipe.initial_conditions import (
    EVENT_DATE_WINDOW_STREAM,
    INITIAL_CONDITIONS,
    add_initial_conditions,
    candidate_days,
    season_window,
)
from stochastics.recipe.parquet import read_recipe, write_recipe
from stochastics.recipe.sst import generate_sst_fixed_quota
from stochastics.records.states import StateColumn, StateRecord
from stochastics.transposition.designs import UniformTranspositionDesign

FIRST = datetime(1980, 1, 1)
DAYS = 14_610  # 1980-01-01 through 2019-12-31: forty years, ten of them leap years
LEAP_YEARS = 10
GUID = "6f1c2a5e-0000-4000-8000-000000000001"
SLOTS = (StateColumn("ic__" + "a" * 64 + "#0.InitialDeficit", "initial-condition", GUID, "a" * 64 + "#0",
                     "InitialDeficit", "in", "SB1"),
         StateColumn("ic__" + "b" * 64 + "#0.InitialDischarge", "initial-condition", GUID, "b" * 64 + "#0",
                     "InitialDischarge", "cfs", "SB1"),
         StateColumn("pool__" + "c" * 64 + "#0", "record", GUID, "c" * 64 + "#0", "InitialElevation", "ft", "Lake"))


def _ticks(day: int) -> int:
    """Ticks of 00:00 of record day ``day``."""
    return dotnet_ticks(FIRST + timedelta(days=day))


def _record(missing: tuple[int, ...] = ()) -> StateRecord:
    """A forty-year daily record whose values encode their day (so a read value names the day it came from)."""
    ticks = np.array([_ticks(day) for day in range(DAYS)], dtype=np.int64)
    day = np.arange(DAYS, dtype=np.float64)
    values = {SLOTS[0].name: day * 0.001, SLOTS[1].name: 100.0 + day, SLOTS[2].name: 500.0 + day / 1e4}
    for index in missing:
        values[SLOTS[1].name][index] = np.nan
    return StateRecord("USCustomary", SLOTS, ticks, values)


@pytest.fixture(scope="module")
def world() -> World:
    """The two-storm fixture world of the temperature tests."""
    return World()


@pytest.fixture(scope="module")
def record() -> StateRecord:
    """The synthetic state record."""
    return _record()


@pytest.mark.parametrize(("mode", "date", "expected"), [
    ("date", datetime(2015, 6, 15), 29 * 40),
    ("date", datetime(2015, 12, 30, 6), 29 * 40),  # day 364: 16 December days and 13 January days, every year
    ("date", datetime(2016, 2, 28), 29 * 40 + LEAP_YEARS),  # 29 February counts as day 59, inside every window
    ("date", datetime(2016, 2, 29), 29 * 40 + LEAP_YEARS),
    ("date", datetime(2015, 1, 3), 29 * 40),  # the window wraps to the previous December
    ("season", datetime(2015, 6, 15), 30 * 40),
    ("season", datetime(2016, 2, 10), 28 * 40 + LEAP_YEARS),
    ("season", datetime(2015, 12, 30, 6), 31 * 40),
])
def test_window_counts_equal_their_closed_forms(record: StateRecord, mode: str, date: datetime, expected: int) -> None:
    """A month pool is the month's days of every year; a date pool is 29 leap-free days of every year."""
    # Act
    pool = candidate_days(record, dotnet_ticks(date), season_window(mode, 14))
    # Assert
    assert pool.size == expected
    assert np.all(np.diff(pool) > 0)
    if mode == "season":
        assert np.all(month_of(record.calendar_ticks[pool]) == date.month)


def test_half_width_and_incomplete_days_change_the_counts() -> None:
    """2w + 1 days per year; a day missing any slot's state is never a candidate."""
    # Arrange
    gappy = _record(missing=(_day(datetime(1990, 6, 20)),))
    # Act and Assert
    for half_width in (0, 7, 30):
        pool = candidate_days(gappy, dotnet_ticks(datetime(2001, 6, 15)), season_window("date", half_width))
        assert pool.size == (2 * half_width + 1) * 40 - (half_width >= 5)  # 20 June 1990 lies 5 days off
    assert candidate_days(gappy, dotnet_ticks(datetime(2001, 6, 15)), season_window("season")).size == 30 * 40 - 1


def _day(date: datetime) -> int:
    """The record day of a date."""
    return (date - FIRST).days


def _sst(world: World, mode: str = "PointEstimate", realizations: int = 1, seed: int = 2026):
    """A uniform-design recipe of the fixture catalog."""
    grid = GridDeclaration(1.0, 48, 1.0, antecedent_offset_steps=6, unit_system="USCustomary")
    return generate_sst_fixed_quota(UniformTranspositionDesign(), world.catalog, world.kernels, grid=grid,
                                    events_per_stratum=60, master_seed=seed, mode=mode, realizations=realizations)


@pytest.mark.parametrize("mode", ["season", "date"])
def test_every_slot_of_an_event_reads_one_resampled_date_in_its_window(world: World, record: StateRecord,
                                                                       mode: str) -> None:
    """One D' per event, inside the storm date's window, and every ic__/pool__ value is the record's at D'."""
    # Arrange
    recipe = _sst(world)
    # Act
    warm = add_initial_conditions(recipe, world.catalog, record, mode=mode)
    # Assert
    events = warm.events()
    storms = events["storm_index"]
    storm_ticks = np.array([dotnet_ticks(storm.storm_date) for storm in world.catalog.storms])
    assert np.array_equal(events["driver_date"], storm_ticks[storms])
    assert np.all(events["driver_source"] == 3) and np.all(events["driver_position"] == -1)
    day = (events["resampled_date"] - _ticks(0)) // 864_000_000_000
    for column in SLOTS:
        assert np.array_equal(events[column.name], record.values(column.name)[day])
    for j in np.unique(storms).tolist():
        pool = set(candidate_days(record, int(storm_ticks[j]), season_window(mode)).tolist())
        assert set(day[storms == j].tolist()) <= pool
    if mode == "date":
        delta = np.abs(day_of_year(events["resampled_date"]) - day_of_year(events["driver_date"]))
        assert np.all(np.minimum(delta, 365 - delta) <= 14)
    # every decision column is unchanged
    for name in recipe.events().names:
        assert np.array_equal(events[name], recipe.events()[name])


def test_the_stream_is_derived_by_the_seed_authority_and_picks_floor_u_n(world: World, record: StateRecord) -> None:
    """D' = pool[min(floor(u n), n - 1)] with u from MersenneTwister(derive_seed(master, 'EventDate.Window'))."""
    # Arrange
    recipe = _sst(world)
    # Act
    warm = add_initial_conditions(recipe, world.catalog, record, mode="date")
    # Assert
    events = warm.events()
    uniforms = MersenneTwister(derive_seed(2026, EVENT_DATE_WINDOW_STREAM)).next_doubles(events.rows)
    for row in range(events.rows):
        pool = candidate_days(record, int(events["driver_date"][row]), season_window("date"))
        assert events["resampled_date"][row] == record.calendar_ticks[pool[min(int(uniforms[row] * pool.size),
                                                                               pool.size - 1)]]
    streams = [stream.name for stream in warm.manifest.streams]
    assert streams[-1] == EVENT_DATE_WINDOW_STREAM and streams[:-1] == [s.name for s in recipe.manifest.streams]
    declared = warm.manifest.configuration["event_dependence"]
    assert declared["mode"] == "date" and declared["window"] == {"kind": "day_of_year", "half_width": 14}
    assert declared["records"]["state"]["fingerprint"] == record.fingerprint
    assert warm.manifest.inputs["record_fingerprints"][record.record_id] == record.fingerprint
    assert {row: kind for row, kind in zip(warm.slots["slot"].tolist(), warm.slots["kind"].tolist())} == {
        SLOTS[0].slot: "initial-condition", SLOTS[1].slot: "initial-condition", SLOTS[2].slot: "record"}
    assert SLOTS[2].slot == "c" * 64 + "#0" and SLOTS[0].slot == "a" * 64 + "#0.InitialDeficit"


def test_seeds_are_stable_and_values_never_move_the_dates(world: World, record: StateRecord) -> None:
    """Same seed, same dates; another seed, other dates; another record content, the same dates; renamed record too."""
    # Arrange
    recipe = _sst(world)
    # Act
    first = add_initial_conditions(recipe, world.catalog, record).events()["resampled_date"]
    again = add_initial_conditions(recipe, world.catalog, record).events()["resampled_date"]
    other = add_initial_conditions(recipe, world.catalog, record, master_seed=7).events()["resampled_date"]
    scaled = StateRecord("USCustomary", SLOTS, record.calendar_ticks,
                         {column.name: record.values(column.name) * 2.0 for column in SLOTS})
    moved = add_initial_conditions(recipe, world.catalog, scaled).events()
    # Assert
    assert np.array_equal(first, again)
    assert not np.array_equal(first, other)
    assert np.array_equal(moved["resampled_date"], first)
    assert np.array_equal(moved[SLOTS[1].name],
                          add_initial_conditions(recipe, world.catalog, record).events()[SLOTS[1].name] * 2.0)


def test_full_uncertainty_draws_one_generator_per_realization(world: World, record: StateRecord) -> None:
    """Under the full-uncertainty layout realization r's uniforms come from the r-th entry of the stream's seed vector."""
    # Arrange
    recipe = _sst(world, mode="FullUncertainty", realizations=3)
    # Act
    events = add_initial_conditions(recipe, world.catalog, record, mode="season").events()
    # Assert
    per = recipe.manifest.counts.events_per_realization
    seeds = MersenneTwister(derive_seed(2026, EVENT_DATE_WINDOW_STREAM)).next_integers(1, INT32_MAX, 3)
    for r, seed in enumerate(seeds.tolist()):
        uniforms = MersenneTwister(int(seed)).next_doubles(per)
        for k in range(0, per, 17):
            row = r * per + k
            pool = candidate_days(record, int(events["driver_date"][row]), season_window("season"))
            assert events["resampled_date"][row] == record.calendar_ticks[pool[min(int(uniforms[k] * pool.size),
                                                                                   pool.size - 1)]]


def test_recipes_with_initial_conditions_round_trip_through_parquet(world: World, record: StateRecord,
                                                                    tmp_path: Path) -> None:
    """The contract accepts the event-date and state columns and their slots."""
    # Arrange
    warm = add_initial_conditions(_sst(world), world.catalog, record)
    # Act
    write_recipe(tmp_path / "recipe", warm)
    back = read_recipe(tmp_path / "recipe")
    # Assert
    assert back.events().content_sha256 == warm.events().content_sha256
    assert back.manifest.configuration["event_dependence"] == warm.manifest.configuration["event_dependence"]


def test_conflicts_and_empty_windows_are_refused(world: World, record: StateRecord) -> None:
    """Twice, a non-SST recipe's design, and a record that holds no day in a storm's window are refused."""
    # Arrange
    warm = add_initial_conditions(_sst(world), world.catalog, record)
    short = StateRecord("USCustomary", SLOTS, record.calendar_ticks[:120],
                        {column.name: record.values(column.name)[:120] for column in SLOTS})  # no June, no December
    # Act and Assert
    with pytest.raises(RecipeValidationError, match="already carries event dates") as error:
        add_initial_conditions(warm, world.catalog, record)
    assert error.value.code == INITIAL_CONDITIONS
    with pytest.raises(RecipeValidationError, match="No complete day"):
        add_initial_conditions(_sst(world), world.catalog, short, mode="season")
    with pytest.raises(ValueError, match="mode"):
        add_initial_conditions(_sst(world), world.catalog, record, mode="month")


def test_a_subset_of_columns_and_configured_values(world: World, record: StateRecord) -> None:
    """columns= leaves a sampled pool out without moving a date; a column NaN throughout supplies NaN (configured)."""
    # Arrange
    recipe = _sst(world)
    blank = StateRecord("USCustomary", SLOTS, record.calendar_ticks,
                        {**{column.name: record.values(column.name) for column in SLOTS},
                         SLOTS[2].name: np.full(record.calendar_ticks.size, np.nan)})
    # Act
    # mode="date": the seasonal-kernel window reads every column of the record, so a column NaN throughout moves it
    subset = add_initial_conditions(recipe, world.catalog, record, mode="date",
                                    columns=[SLOTS[0].name, SLOTS[1].name]).events()
    configured = add_initial_conditions(recipe, world.catalog, blank, mode="date").events()
    full = add_initial_conditions(recipe, world.catalog, record, mode="date").events()
    # Assert
    assert SLOTS[2].name not in subset.names and np.array_equal(subset["resampled_date"], full["resampled_date"])
    assert np.isnan(configured[SLOTS[2].name]).all()
    assert np.array_equal(configured["resampled_date"], full["resampled_date"])
    with pytest.raises(ValueError, match="unknown"):
        add_initial_conditions(recipe, world.catalog, record, columns=["ic__nope"])



def _declarations() -> list[dict]:
    """A model's declare_initial_condition_slots rows for the three columns."""
    return [{"slot": column.slot, "kind": column.kind, "cadence": "event", "column": column.name,
             "element_id": GUID, "parameter": column.parameter, "units": column.units} for column in SLOTS]


def test_slot_declarations_load_pass_the_generator_and_check_the_columns(world: World, record: StateRecord) -> None:
    """A model's rows become a slot table the generator carries undrawn; the IC sampler fills those slots."""
    # Arrange
    from stochastics.recipe import RandomSlotTable

    slots = RandomSlotTable.from_declarations(_declarations())
    grid = GridDeclaration(1.0, 48, 1.0, antecedent_offset_steps=6)
    # Act
    recipe = generate_sst_fixed_quota(UniformTranspositionDesign(), world.catalog, world.kernels, grid=grid,
                                      events_per_stratum=20, master_seed=5, slots=slots)
    warm = add_initial_conditions(recipe, world.catalog, record, declarations=_declarations(),
                                  columns=[SLOTS[0].name, SLOTS[1].name])
    # Assert
    assert recipe.slots.content_sha256 == slots.content_sha256 and not any(
        name.startswith(("ic__", "pool__")) for name in recipe.events().names)  # declared, absent = configured
    assert set(warm.slots["slot"].tolist()) == {column.slot for column in SLOTS}  # no duplicate rows
    assert SLOTS[2].name not in warm.events().names
    with pytest.raises(RecipeValidationError, match="declares no slot"):
        add_initial_conditions(recipe, world.catalog, record, declarations=_declarations()[:1])
    with pytest.raises(RecipeValidationError, match="travels in"):
        RandomSlotTable.from_declarations([{**_declarations()[2], "column": "ic__" + SLOTS[2].slot}])


def test_a_pool_with_a_sampler_keeps_its_uniform(world: World, record: StateRecord) -> None:
    """A recipe carrying u__StartingPool:{token} refuses that reservoir's pool__ column."""
    # Arrange
    from stochastics.recipe import RandomSlotTable

    uniform = RandomSlotTable.from_declarations([{"slot": "StartingPool:" + SLOTS[2].slot, "kind": "uniform",
                                                  "cadence": "event"}])
    recipe = generate_sst_fixed_quota(UniformTranspositionDesign(), world.catalog, world.kernels,
                                      grid=GridDeclaration(1.0, 48, 1.0), events_per_stratum=10, master_seed=5,
                                      slots=uniform)
    # Act and Assert
    with pytest.raises(RecipeValidationError, match="a record-read state replaces it"):
        add_initial_conditions(recipe, world.catalog, record)
    add_initial_conditions(recipe, world.catalog, record, columns=[SLOTS[0].name, SLOTS[1].name])


def test_recipes_decided_on_a_catalog_carrying_temperature_name_the_bound_catalog(world: World) -> None:
    """Decisions are those of the plain catalog; the recipe records the fingerprint a model binds."""
    # Arrange
    warm_catalog = world.temperature.attach(world.catalog, "USCustomary")
    grid = GridDeclaration(1.0, 48, 1.0, antecedent_offset_steps=6, unit_system="USCustomary")
    # Act
    plain = generate_sst_fixed_quota(UniformTranspositionDesign(), world.catalog, world.kernels, grid=grid,
                                     events_per_stratum=20, master_seed=9)
    from stochastics.transposition.kernels import ResponseKernels

    kernels = ResponseKernels(warm_catalog, world.kernels.watershed, world.kernels.placement_region,
                              world.kernels.sub_basin_masks).prepare()
    warm = generate_sst_fixed_quota(UniformTranspositionDesign(), warm_catalog, kernels, grid=grid,
                                    events_per_stratum=20, master_seed=9, temperature=world.temperature)
    # Assert
    assert warm.manifest.inputs["catalog_fingerprint"] == warm_catalog.content_fingerprint
    assert warm_catalog.precipitation_fingerprint == world.catalog.content_fingerprint
    for name in ("storm_index", "placement_index", "multiplier", "weight", "basin_average_depth"):
        assert np.array_equal(warm.events()[name], plain.events()[name])



def test_record_units_must_match_recipe(world: World, record: StateRecord) -> None:
    """Raw state values cannot cross unit systems without an explicit conversion."""
    metric = StateRecord("Metric", SLOTS, record.calendar_ticks,
                         {column.name: record.values(column.name) for column in SLOTS})
    with pytest.raises(RecipeValidationError, match="unit_system"):
        add_initial_conditions(_sst(world), world.catalog, metric, mode="date")


def test_declared_slot_units_must_match_record(world: World, record: StateRecord) -> None:
    """A matching column name and kind do not establish compatible units."""
    declarations = _declarations()
    declarations[0]["units"] = "mm"
    with pytest.raises(RecipeValidationError, match="units"):
        add_initial_conditions(_sst(world), world.catalog, record, mode="date", declarations=declarations)


@pytest.mark.parametrize("seed", [None, 55, 56])
def test_actual_window_seed_is_recorded_and_reproduces_dates(world: World, record: StateRecord,
                                                            seed: int | None, tmp_path: Path) -> None:
    """Override provenance survives serialization without relabeling other forcing streams."""
    recipe = _sst(world)
    warm = add_initial_conditions(recipe, world.catalog, record, mode="date", master_seed=seed)
    actual = recipe.manifest.seeds.master_seed if seed is None else seed
    provenance = warm.manifest.configuration["event_dependence"]["seed"]
    assert provenance == {"master_seed": actual, "stream_seed": derive_seed(actual, EVENT_DATE_WINDOW_STREAM),
                          "stream_layout": recipe.manifest.seeds.stream_layout}
    assert warm.manifest.seeds == recipe.manifest.seeds
    events = warm.events()
    uniforms = MersenneTwister(provenance["stream_seed"]).next_doubles(events.rows)
    for row in range(events.rows):
        pool = candidate_days(record, int(events["driver_date"][row]), season_window("date"))
        assert events["resampled_date"][row] == record.calendar_ticks[pool[int(uniforms[row] * pool.size)]]
    write_recipe(tmp_path / "recipe", warm)
    back = read_recipe(tmp_path / "recipe")
    assert back.manifest.configuration["event_dependence"]["seed"] == provenance
