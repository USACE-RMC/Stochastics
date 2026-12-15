"""State pools: the record days an event may read, closed forms on a day-encoded record and the recipe's guarantees."""

from __future__ import annotations

from datetime import datetime, timedelta

import hashlib

import numpy as np
import pytest

from apply.test_temperature_apply import World
from stochastics.identity import dotnet_ticks
from stochastics.recipe import GridDeclaration, RecipeValidationError
from stochastics.recipe.initial_conditions import add_initial_conditions, anchor_water_years, draw_state_row
from stochastics.recipe.seasonal_window import day_keys, derive_seasonal_kernel_window
from stochastics.recipe.sst import generate_sst_fixed_quota, lay_poisson_years
from stochastics.recipe.state_pools import FALLBACK_DEPTH_DAYS, StatePool, _pool_pick, _storm_rows, gated_pool, storm_start_pool
from stochastics.records.states import StateColumn, StateRecord
from stochastics.transposition.designs import UniformTranspositionDesign

FIRST = datetime(1980, 1, 1)
DAYS = 14_610
GUID = "6f1c2a5e-0000-4000-8000-000000000001"
SLOT = StateColumn("ic__" + "a" * 64 + "#0.InitialDeficit", "initial-condition", GUID, "a" * 64 + "#0", "InitialDeficit", "in", "SB1")
DAY = 864_000_000_000
NO_POOL_PIN = "7c3ec28f63fd32fdde9c88283605342139ed0fdd1d3ba741fdd2f8a17de5c258"
"""The SHA-256 of the fixture's resampled dates, taken on the commit before pools existed."""


def _ticks(day: int, hours: int = 0) -> int:
    """Ticks of a record day and hour."""
    return dotnet_ticks(FIRST + timedelta(days=day, hours=hours))


def _record() -> StateRecord:
    """A forty-year daily record with a seasonal cycle, whose rows read their own day through the column."""
    ticks = np.array([_ticks(day) for day in range(DAYS)], dtype=np.int64)
    values = {SLOT.name: 2.0 + np.sin(2 * np.pi * np.arange(DAYS) / 365.25) + 1e-5 * np.arange(DAYS)}
    return StateRecord("USCustomary", (SLOT,), ticks, values)


@pytest.fixture(scope="module")
def record() -> StateRecord:
    """The synthetic state record."""
    return _record()


@pytest.fixture(scope="module")
def world() -> World:
    """The two-storm fixture world of the temperature tests."""
    return World()


def _laid(world: World):
    """A recipe of the fixture catalog laid over synthetic years."""
    grid = GridDeclaration(1.0, 48, 1.0, antecedent_offset_steps=6, unit_system="USCustomary")
    recipe = generate_sst_fixed_quota(UniformTranspositionDesign(), world.catalog, world.kernels, grid=grid, events_per_stratum=60,
                                      master_seed=2026)
    return lay_poisson_years(recipe, arrival_rate=3.0, master_seed=5)


def test_a_storms_row_is_the_last_day_strictly_before_its_first_stamp(record: StateRecord) -> None:
    """The state at a stamp holds that step's rain, so a storm whose first rain ends at 00:00 reads the day before."""
    # Arrange
    ticks = [_ticks(10, 5), _ticks(10), _ticks(0), _ticks(DAYS + 5)]
    # Act
    rows = _storm_rows(record, ticks)
    # Assert
    assert rows.tolist() == [10, 9, -1, DAYS - 1]


def test_a_gate_closes_exactly_the_days_after_a_deep_storm(record: StateRecord) -> None:
    """A 2-unit storm closes its next five days; a 1-unit storm closes none; overlapping gates merge."""
    # Arrange
    ticks = [_ticks(100, 6), _ticks(103, 6), _ticks(200, 6)]
    # Act
    pool = gated_pool(record, ticks, [2.0, 2.0, 1.0], gate_depth=2.0, gate_days=5)
    # Assert
    closed = np.flatnonzero(~pool.eligible)
    assert closed.tolist() == list(range(101, 109))
    assert pool.eligible[100] and pool.eligible[200]


def test_a_storm_start_pool_holds_each_storms_day_and_the_deeper_of_a_tie(record: StateRecord) -> None:
    """The floor drops the shallow storm; two storms on one day keep the deeper depth."""
    # Arrange
    ticks = [_ticks(50, 2), _ticks(50, 20), _ticks(60, 2), _ticks(70, 2)]
    # Act
    pool = storm_start_pool(record, ticks, [1.0, 3.0, 0.2, 0.5], floor=0.5)
    # Assert
    assert np.flatnonzero(pool.eligible).tolist() == [50, 70]
    assert pool.storm_depth[50] == 3.0
    assert pool.name == "storm-starts"


def test_the_fingerprint_binds_the_days_and_the_settings(record: StateRecord) -> None:
    """Another storm or another gate is another pool."""
    # Arrange
    ticks = [_ticks(100, 6)]
    # Act
    base = gated_pool(record, ticks, [2.0], gate_depth=2.0, gate_days=5).fingerprint
    # Assert
    assert base != gated_pool(record, ticks, [2.0], gate_depth=2.0, gate_days=6).fingerprint
    assert base != gated_pool(record, [_ticks(101, 6)], [2.0], gate_depth=2.0, gate_days=5).fingerprint


def test_pick_keeps_the_kernel_within_the_pool(record: StateRecord) -> None:
    """Among pool days the uniform walks the renormalized kernel."""
    # Arrange
    pool = storm_start_pool(record, [_ticks(11, 3), _ticks(13, 3)], [1.0, 1.0], floor=0.5)
    days = np.arange(9, 14)
    probabilities = np.array([0.1, 0.3, 0.2, 0.3, 0.1])
    keys = day_keys(record.calendar_ticks)
    # Act
    low = _pool_pick(pool, days, probabilities, np.array([11, 13]), int(keys[11]), 0.0, 0.25, keys)
    high = _pool_pick(pool, days, probabilities, np.array([11, 13]), int(keys[11]), 0.0, 0.75, keys)
    # Assert
    assert low == (11, False)
    assert high == (13, False)


def test_an_empty_window_falls_back_on_the_years_nearest_pool_day(record: StateRecord) -> None:
    """With no pool day in the window, the nearest day of the water year on the circle is read, ties to the earlier."""
    # Arrange
    pool = storm_start_pool(record, [_ticks(10, 3), _ticks(20, 3), _ticks(30, 3), _ticks(70, 3)], np.ones(4), floor=0.5)
    keys = day_keys(record.calendar_ticks)
    # Act
    near = _pool_pick(pool, np.arange(40, 45), np.full(5, 0.2), np.array([30, 70]), int(keys[42]), 0.0, 0.5, keys)
    tie = _pool_pick(pool, np.arange(13, 17), np.full(4, 0.2), np.array([10, 20]), int(keys[15]), 0.0, 0.5, keys)
    # Assert
    assert near == (30, True)
    assert tie == (10, True)


def test_a_depth_weight_prefers_the_storm_of_the_events_size(record: StateRecord) -> None:
    """Under a narrow ln-depth kernel a deep event reads the deep storm's day and a shallow one the shallow storm's."""
    # Arrange
    pool = storm_start_pool(record, [_ticks(11, 3), _ticks(13, 3)], [0.6, 6.0], floor=0.5, depth_bandwidth=0.2, depth_units="in")
    days = np.arange(9, 14)
    probabilities = np.full(5, 0.2)
    keys = day_keys(record.calendar_ticks)
    # Act
    deep = _pool_pick(pool, days, probabilities, np.array([11, 13]), int(keys[11]), 6.0, 0.5, keys)
    shallow = _pool_pick(pool, days, probabilities, np.array([11, 13]), int(keys[11]), 0.6, 0.5, keys)
    # Assert
    assert pool.name == "storm-starts-depth"
    assert deep[0] == 13
    assert shallow[0] == 11


def test_no_pool_leaves_the_recipe_as_it_was(world: World, record: StateRecord) -> None:
    """Without a pool every date is the draw the code made before pools existed (the pin) and no pool block is written."""
    # Act
    plain = add_initial_conditions(_laid(world), world.catalog, record, per_year=True)
    # Assert
    dates = np.asarray(plain.events()["resampled_date"], dtype="<i8")
    assert hashlib.sha256(dates.tobytes()).hexdigest() == NO_POOL_PIN
    assert "state_pool" not in plain.manifest.configuration["event_dependence"]


def test_every_event_reads_a_pool_day_of_its_one_water_year(world: World, record: StateRecord) -> None:
    """Pool days only, and the year rule holds: one record water year per synthetic year, its window kept where it can be."""
    # Arrange
    laid = _laid(world)
    ticks = [_ticks(day, 6) for day in range(3, DAYS, 9)]
    pool = storm_start_pool(record, ticks, np.full(len(ticks), 1.0), floor=0.5)
    # Act
    warm = add_initial_conditions(laid, world.catalog, record, per_year=True, state_pool=pool)
    # Assert
    events = warm.events()
    day = (events["resampled_date"] - _ticks(0)) // DAY
    assert pool.eligible[day].all()
    block = warm.manifest.configuration["event_dependence"]
    assert block["state_pool"]["name"] == "storm-starts"
    assert block["state_pool"]["fallback_events"] == 0
    years = {}
    for row in range(events.rows):
        anchor = int(anchor_water_years(record, np.array([day[row]]), int(events["driver_date"][row]))[0])
        years.setdefault(int(events["year_id"][row]), set()).add(anchor)
    assert all(len(found) == 1 for found in years.values())


def test_a_pool_of_another_record_or_mode_is_refused(world: World, record: StateRecord) -> None:
    """A pool binds its record and the kernel mode."""
    # Arrange
    laid = _laid(world)
    other = storm_start_pool(record, [_ticks(11, 3)], [1.0], floor=0.5)
    foreign = type(other)(other.name, other.eligible, other.storm_depth, "0" * 64)
    # Act / Assert
    with pytest.raises(RecipeValidationError):
        add_initial_conditions(laid, world.catalog, record, per_year=True, state_pool=foreign)
    with pytest.raises(RecipeValidationError, match="seasonal-kernel"):
        add_initial_conditions(laid, world.catalog, record, mode="date", per_year=True, state_pool=other)


def test_the_fingerprint_binds_the_depths_and_their_units(record: StateRecord) -> None:
    """Inches and millimetres of one pool are two pools, and the fallback reach is hashed with a depth weight."""
    # Arrange
    ticks = [_ticks(11, 3), _ticks(13, 3)]
    # Act
    inches = storm_start_pool(record, ticks, [1.0, 2.0], floor=0.5, depth_bandwidth=0.3, depth_units="in")
    millimetres = storm_start_pool(record, ticks, [25.4, 50.8], floor=0.5, depth_bandwidth=0.3, depth_units="mm")
    relabeled = storm_start_pool(record, ticks, [1.0, 2.0], floor=0.5, depth_bandwidth=0.3, depth_units="mm")
    # Assert
    assert len({inches.fingerprint, millimetres.fingerprint, relabeled.fingerprint}) == 3
    assert inches.settings["fallback_depth_days"] == FALLBACK_DEPTH_DAYS


def test_a_depth_weight_needs_units(record: StateRecord) -> None:
    """Depths compared with the events' must say what they are in."""
    with pytest.raises(ValueError, match="depth_units"):
        storm_start_pool(record, [_ticks(11, 3)], [1.0], floor=0.5, depth_bandwidth=0.3)


@pytest.mark.parametrize(("kwargs", "match"), [({"gate_depth": 0.0, "gate_days": 5}, "positive"), ({"gate_depth": 2.0, "gate_days": 0}, "positive")])
def test_a_bad_gate_is_refused(record: StateRecord, kwargs: dict, match: str) -> None:
    """The gate's depth and length are positive."""
    with pytest.raises(ValueError, match=match):
        gated_pool(record, [_ticks(11, 3)], [3.0], **kwargs)


def test_a_fractional_gate_is_refused_not_truncated(record: StateRecord) -> None:
    """A gate of 2.7 days has no meaning here."""
    with pytest.raises(TypeError):
        gated_pool(record, [_ticks(11, 3)], [3.0], gate_depth=2.0, gate_days=2.7)


def test_depths_must_match_the_storms(record: StateRecord) -> None:
    """One finite, positive depth per storm."""
    with pytest.raises(ValueError, match="one finite"):
        storm_start_pool(record, [_ticks(11, 3)], [1.0, 2.0], floor=0.5)


def test_an_empty_pool_is_refused(record: StateRecord) -> None:
    """A floor no storm reaches holds no day."""
    with pytest.raises(ValueError, match="at least one day"):
        storm_start_pool(record, [_ticks(11, 3)], [1.0], floor=5.0)


def test_an_unknown_name_or_shape_is_refused(record: StateRecord) -> None:
    """The constructor checks what it is given, and the arrays cannot drift from the fingerprint."""
    pool = storm_start_pool(record, [_ticks(11, 3)], [1.0], floor=0.5)
    with pytest.raises(ValueError, match="name"):
        StatePool("other", pool.eligible, pool.storm_depth, pool.record_fingerprint)
    with pytest.raises(ValueError, match="equal"):
        StatePool("gated", pool.eligible, pool.storm_depth[:-1], pool.record_fingerprint)
    with pytest.raises(ValueError):
        pool.eligible[0] = True


def test_a_gate_keeps_the_last_row_and_reaches_back_past_the_first(record: StateRecord) -> None:
    """A storm just after the record closes nothing; one before it closes the days its gate reaches."""
    # Act
    after = gated_pool(record, [_ticks(DAYS, 6)], [3.0], gate_depth=2.0, gate_days=5)
    before = gated_pool(record, [_ticks(-1, 6)], [3.0], gate_depth=2.0, gate_days=3)
    # Assert
    assert after.eligible.all()
    assert np.flatnonzero(~before.eligible).tolist() == [0, 1, 2]


def test_a_year_with_no_pool_day_is_refused(record: StateRecord, world: World) -> None:
    """The year rule cannot hold in a year the pool does not reach, so the recipe says so before any draw."""
    # Arrange
    pool = storm_start_pool(record, [_ticks(11, 3)], [1.0], floor=0.5)
    # Act / Assert
    with pytest.raises(RecipeValidationError, match="holds no day"):
        add_initial_conditions(_laid(world), world.catalog, record, per_year=True, state_pool=pool)


def test_an_event_reads_the_nearest_pool_day_when_its_window_holds_none(record: StateRecord, world: World) -> None:
    """Each water year holds one pool day, so most events fall back, and the count is recorded."""
    # Arrange
    ticks = [_ticks(day, 6) for day in range(100, DAYS, 365)]
    pool = storm_start_pool(record, ticks, np.ones(len(ticks)), floor=0.5)
    # Act
    warm = add_initial_conditions(_laid(world), world.catalog, record, per_year=True, state_pool=pool)
    # Assert
    day = (warm.events()["resampled_date"] - _ticks(0)) // DAY
    assert pool.eligible[day].all()
    assert warm.manifest.configuration["event_dependence"]["state_pool"]["fallback_events"] > 0


def test_the_depth_weight_reaches_the_recipe(record: StateRecord, world: World) -> None:
    """A depth pool reads the events' depths and draws only its own days."""
    # Arrange
    ticks = [_ticks(day, 6) for day in range(3, DAYS, 9)]
    depths = 0.5 + np.arange(len(ticks)) % 7
    pool = storm_start_pool(record, ticks, depths, floor=0.5, depth_bandwidth=0.5, depth_units="in")
    # Act
    warm = add_initial_conditions(_laid(world), world.catalog, record, per_year=True, state_pool=pool)
    # Assert
    day = (warm.events()["resampled_date"] - _ticks(0)) // DAY
    assert pool.eligible[day].all()
    assert warm.manifest.configuration["event_dependence"]["state_pool"]["name"] == "storm-starts-depth"


def test_a_depth_far_from_the_pool_reads_the_nearest_depth(record: StateRecord) -> None:
    """When every Gaussian weight underflows the event takes the storm of the closest size."""
    # Arrange
    pool = storm_start_pool(record, [_ticks(11, 3), _ticks(13, 3)], [0.6, 6.0], floor=0.5, depth_bandwidth=0.001, depth_units="in")
    keys = day_keys(record.calendar_ticks)
    # Act
    row, fell = _pool_pick(pool, np.arange(9, 14), np.full(5, 0.2), np.array([11, 13]), int(keys[11]), 1000.0, 0.5, keys)
    # Assert
    assert (row, fell) == (13, False)


def test_a_depth_fallback_stays_within_its_reach(record: StateRecord) -> None:
    """With no pool day in the window the depth draw reaches no further than the named days past the nearest."""
    # Arrange
    far = 11 + FALLBACK_DEPTH_DAYS + 20
    pool = storm_start_pool(record, [_ticks(11, 3), _ticks(far, 3)], [0.6, 6.0], floor=0.5, depth_bandwidth=0.2, depth_units="in")
    keys = day_keys(record.calendar_ticks)
    # Act
    row, fell = _pool_pick(pool, np.arange(5, 9), np.full(4, 0.25), np.array([11, far]), int(keys[7]), 6.0, 0.5, keys)
    # Assert
    assert (row, fell) == (11, True)


def test_no_pool_day_in_the_year_stops_the_pick(record: StateRecord) -> None:
    """The seam refuses what the recipe's check should have caught."""
    pool = storm_start_pool(record, [_ticks(11, 3)], [1.0], floor=0.5)
    keys = day_keys(record.calendar_ticks)
    with pytest.raises(ValueError, match="holds no day"):
        _pool_pick(pool, np.arange(40, 44), np.full(4, 0.25), np.zeros(0, dtype=np.int64), int(keys[42]), 0.0, 0.5, keys)


def test_one_draw_matches_the_recipe(record: StateRecord) -> None:
    """``draw_state_row`` reads a pool day of the asked water year."""
    # Arrange
    ticks = [_ticks(day, 6) for day in range(3, DAYS, 9)]
    pool = storm_start_pool(record, ticks, np.ones(len(ticks)), floor=0.5)
    window = derive_seasonal_kernel_window(record)
    # Act
    row, fell = draw_state_row(record, pool, window, _ticks(400), 1985, 1.0, 0.5)
    # Assert
    assert pool.eligible[row]
    assert not fell
    assert int(anchor_water_years(record, np.array([row]), _ticks(400))[0]) == 1985


def test_a_fallback_reads_a_pool_day_anchored_in_the_asked_water_year(record: StateRecord) -> None:
    """The fallback keeps the year rule: the nearest pool day whose anchor, not whose own date, lies in the water year."""
    # Arrange: 25 September 1985 is of water year 1985 but anchors a 3 October driver in 1986; 15 December 1984
    # anchors it in 1985 and lies beyond any window.
    late = (datetime(1985, 9, 25) - FIRST).days
    early = (datetime(1984, 12, 15) - FIRST).days
    pool = storm_start_pool(record, [_ticks(late, 6), _ticks(early, 6)], [1.0, 1.0], floor=0.5)
    window = derive_seasonal_kernel_window(record)
    driver = dotnet_ticks(datetime(1990, 10, 3))
    # Act
    row, fell = draw_state_row(record, pool, window, driver, 1985, 1.0, 0.5)
    # Assert
    assert fell
    assert row == early
    assert int(anchor_water_years(record, np.array([row]), driver)[0]) == 1985


def test_a_depth_pool_in_other_units_than_the_recipe_is_refused(record: StateRecord, world: World) -> None:
    """The pool's depth units must be the recipe's grid depth unit (inches here)."""
    # Arrange
    ticks = [_ticks(day, 6) for day in range(3, DAYS, 9)]
    depths = 25.4 * (0.5 + np.arange(len(ticks)) % 7)
    pool = storm_start_pool(record, ticks, depths, floor=12.7, depth_bandwidth=0.5, depth_units="mm")
    # Act / Assert
    with pytest.raises(RecipeValidationError, match="'mm'"):
        add_initial_conditions(_laid(world), world.catalog, record, per_year=True, state_pool=pool)


def test_a_missing_event_depth_is_refused_and_a_dry_one_takes_no_depth_weight(record: StateRecord, world: World) -> None:
    """A NaN depth never picks the last candidate; depth 0 reads the window's kernel probabilities alone."""
    # Arrange
    ticks = [_ticks(day, 6) for day in range(3, DAYS, 9)]
    pool = storm_start_pool(record, ticks, 0.5 + np.arange(len(ticks)) % 7, floor=0.5, depth_bandwidth=0.5,
                            depth_units="in")
    keys = day_keys(record.calendar_ticks)
    days = np.arange(2, 60)
    probabilities = np.full(days.size, 1.0 / days.size)
    unweighted = StatePool(pool.name, pool.eligible, pool.storm_depth, pool.record_fingerprint)
    laid = _laid(world)
    events = laid.events()
    depth = np.array(events["basin_average_depth"], dtype=np.float64)
    # Act / Assert
    for value in (float("nan"), float("inf"), -1.0):
        with pytest.raises(ValueError, match="finite non-negative"):
            _pool_pick(pool, days, probabilities, days, int(keys[30]), value, 0.99, keys)
    for u in (0.1, 0.5, 0.99):
        assert _pool_pick(pool, days, probabilities, days, int(keys[30]), 0.0, u, keys) ==             _pool_pick(unweighted, days, probabilities, days, int(keys[30]), 0.0, u, keys)
    depth[3] = float("nan")  # a routed row's NaN depth is refused by the recipe itself
    with pytest.raises(RecipeValidationError, match="basin_average_depth"):
        laid._with_events(laid.manifest, {**{n: events[n] for n in events.names}, "basin_average_depth": depth})
    depth[3] = 0.0
    dry = laid._with_events(laid.manifest, {**{n: events[n] for n in events.names}, "basin_average_depth": depth})
    warm = add_initial_conditions(dry, world.catalog, record, per_year=True, state_pool=pool)
    assert warm.manifest.configuration["event_dependence"]["state_pool"]["dry_events"] == 1
