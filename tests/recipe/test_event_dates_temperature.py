"""Rainfall-frequency event dates, the record-read temperature at the event date, and initial conditions of
rainfall-frequency recipes (contracts Sections 30.11 and 30.15)."""

from __future__ import annotations

import calendar
import hashlib
import json
from datetime import datetime, timedelta

import numpy as np
import pytest

from apply.test_temperature_apply import World
from pynumerics.distributions import Uniform
from stochastics.chains.record import ChainRecord
from stochastics.chains.season import day_of_year
from stochastics.frequency.curve import FrequencyCurve
from stochastics.identity import canonical_json_bytes, dotnet_ticks
from stochastics.random import INT32_MAX, MersenneTwister, derive_seed
from stochastics.recipe import ForcingUnitTable, GridDeclaration, RecipeValidationError
from stochastics.recipe.initial_conditions import EVENT_DATE_WINDOW_STREAM, add_initial_conditions
from stochastics.recipe.parquet import read_recipe, write_recipe
from stochastics.recipe.rainfall import EVENT_DATE_DAY_STREAM, generate_rainfall_frequency
from stochastics.recipe.sst import generate_sst_fixed_quota
from stochastics.recipe.temperature import (
    RECORD_AT_EVENT_DATE,
    RECORD_TEMPERATURE,
    STORM_DATE,
    STORM_DATES,
    TEMPERATURE_APPLICATIONS,
    with_record_temperature,
    with_storm_dates,
)
from stochastics.records.states import (
    HRU_STATE_STEMS,
    STATE_PARAMETER_STEMS,
    StateColumn,
    StateRecord,
    hru_state_parameter,
    read_state_record,
    write_state_record,
)
from stochastics.sampling.stratify import MagnitudeStratification
from stochastics.streams import resolve
from stochastics.transposition.designs import UniformTranspositionDesign

DAY = 864_000_000_000
HOUR = 36_000_000_000
FIRST = datetime(1980, 1, 1)
RECORD_DAYS = 14_610  # 1980-01-01 through 2019-12-31
GUID = "6f1c2a5e-0000-4000-8000-000000000001"
HRU_A = "0F8FAD5B-D9CB-469F-A165-70867728950E"
HRU_B = "7c9e6679-7425-40de-944b-e07fc1f90ae7"
TOKEN = "a" * 64 + "#0"


def _same(a, b) -> bool:
    """Whether two event columns are equal (NaN equal to NaN; object columns compared as lists)."""
    a, b = np.asarray(a), np.asarray(b)
    if a.dtype == object or b.dtype == object:
        return a.tolist() == b.tolist()
    return np.array_equal(a, b, equal_nan=a.dtype.kind == "f")


def _prepared():
    """One unit and one two-hour pulse on a four-hour window."""
    from stochastics.patterns import PreparedStormPatterns

    grid = GridDeclaration(1.0, 4, 2.0)
    units = ForcingUnitTable({"unit_id": ["upper"], "name": ["Upper"], "kind": ["subbasin"], "area": [10.0],
                              "area_fraction": [1.0], "geometry": [None], "crs": [None], "declared_order": [0]})
    return PreparedStormPatterns(grid, units, [[[0.0, 1.0, 1.0, 0.0]]], pattern_keys=["pulse"], weights=[1.0],
                                 eligible_months=[[True] * 12])


def _generate(**changes):
    """A two-bin rainfall recipe whose months spread over the year."""
    data = _prepared()
    kwargs = dict(curve=FrequencyCurve.from_distribution(Uniform(10.0, 20.0), "PrecipitationDepth", "USCustomary", 2.0),
                  magnitude=MagnitudeStratification(.1, .9, 2, "uniform", "midpoint"), grid=data.grid,
                  patterns=data.summary, units=data.units, events_per_bin=200, master_seed=12345,
                  seasonality=[1.0] * 12)
    kwargs.update(changes)
    return generate_rainfall_frequency(**kwargs)


def _state_columns() -> tuple[StateColumn, ...]:
    """A lumped deficit and a two-unit column snow pack."""
    columns = [StateColumn(f"ic__{TOKEN}.InitialDeficit", "initial-condition", GUID, TOKEN, "InitialDeficit", "in",
                           "SB1")]
    for hru in (HRU_A, HRU_B):
        for stem, units in (("SnowWaterEquivalent", "in"), ("ColdContent", "in"), ("LiquidWater", "in"),
                            ("ColdContentAti", "deg F"), ("MeltRateAti", "deg F-day")):
            parameter = hru_state_parameter(stem, hru)
            columns.append(StateColumn(f"ic__{TOKEN}.{parameter}", "initial-condition", GUID, TOKEN, parameter, units,
                                       "SB1"))
    return tuple(columns)


def _state_record() -> StateRecord:
    """Forty years of daily states whose values encode their day."""
    ticks = np.array([dotnet_ticks(FIRST + timedelta(days=d)) for d in range(RECORD_DAYS)], dtype=np.int64)
    day = np.arange(RECORD_DAYS, dtype=np.float64)
    values = {column.name: day * 0.001 + index for index, column in enumerate(_state_columns())}
    return StateRecord("USCustomary", _state_columns(), ticks, values)


def _temperature_record(first: datetime = FIRST, days: int = RECORD_DAYS, step_hours: float = 1.0,
                        invalid: tuple[datetime, ...] = ()) -> ChainRecord:
    """An hourly (or daily) temperature calendar with optional gaps."""
    start = dotnet_ticks(first)
    step = int(step_hours * HOUR)
    ticks = start + np.arange(int(days * 24 / step_hours), dtype=np.int64) * step
    valid = np.ones(ticks.size, dtype=bool)
    for moment in invalid:
        valid[(dotnet_ticks(moment) - start) // step] = False
    return ChainRecord(ticks, step_hours, valid=valid, record_id="temperature")


@pytest.fixture(scope="module")
def plain():
    """The recipe without event dates."""
    return _generate()


@pytest.fixture(scope="module")
def dated():
    """The recipe with event dates."""
    return _generate(event_dates=True)


@pytest.fixture(scope="module")
def states() -> StateRecord:
    """The state record with per-unit snow states."""
    return _state_record()


# Event dates


def test_without_the_option_the_recipe_is_unchanged_byte_for_byte(plain, tmp_path) -> None:
    # Arrange
    explicit = _generate(event_dates=False)
    # Act
    write_recipe(tmp_path / "a", plain)
    write_recipe(tmp_path / "b", explicit)
    # Assert
    assert explicit.fingerprint == plain.fingerprint
    files = sorted(p.relative_to(tmp_path / "a") for p in (tmp_path / "a").rglob("*") if p.is_file())
    for name in files:
        assert (tmp_path / "a" / name).read_bytes() == (tmp_path / "b" / name).read_bytes()
    assert "event_dates" not in plain.manifest.configuration
    assert EVENT_DATE_DAY_STREAM not in {s.name for s in plain.manifest.streams}
    assert "driver_date" not in plain.events().columns


def _content_pin(recipe) -> str:
    """SHA-256 of the manifest's decision fields (generator and Numerics versions left out) and every event column."""
    digest = hashlib.sha256(canonical_json_bytes(_versionless(recipe)))
    events = recipe.events()
    for name in sorted(events.names):
        values = events[name]
        digest.update(name.encode() + b"|")
        if np.asarray(values).dtype == object:
            digest.update(json.dumps(list(values)).encode())
        else:
            array = np.ascontiguousarray(values)
            digest.update(array.dtype.str.encode() + array.tobytes())
    return digest.hexdigest()


def _versionless(recipe) -> dict:
    """The manifest's decision document without the generator and Numerics versions (which a release moves)."""
    document = recipe.manifest._decision_document()
    for key in ("generator_version", "numerics_version"):
        document.pop(key)
    document["inputs"] = {k: v for k, v in document["inputs"].items() if k != "numerics_assembly_sha256"}
    if "sampling_plan" in document["inputs"]:  # the plan records its process's numpy and pynumerics, and its identity hashes them
        document["inputs"]["sampling_plan"] = {k: v for k, v in document["inputs"]["sampling_plan"].items()
                                              if k not in ("software", "identity")}
    return document


BASE_PINS = {
    "rainfall-point": "76c3298d8f1872d69f375a9037024a31dd1e6cb4662702c7ceaa2f6ebf24cbac",
    "rainfall-full": "c375bf7fbfea8f922915242e83c1c7d0ccdcf62e60f2236dd68c44f2d96b7050",
    "rainfall-plan": "dffeef0a393a18efb25bf0c0dae20a35eba93b2b31fbbf1f967d723650bc3c22",
    "sst": "c993d5a40bcf3c61b26846ceffd250231e829441c82cfc74f28e269851105393",
    "sst-ic-date": "98077ff804839de8a8f7b8d1a53d9a26997827022c6114bc839457780448e179",
    "sst-ic-season": "9b274c06e1581c3ca6e3e432e57f71122d0b721782a4cf65c470571a76c69387",
}
"""Content pins of the same inputs without the options. The storm-transposition pins cover the catalog fingerprint and
the event identifiers, so they follow the fixed hash constants (contracts Section 0.1)."""

PLAN = {"design_id": "event-dates", "revision": 1, "ku_method": "MonteCarlo", "nv_method": "MonteCarlo"}


@pytest.mark.filterwarnings("ignore::stochastics.recipe.rainfall.RrftBoundsWarning")
def test_recipes_without_the_options_keep_the_base_commits_content(plain, world) -> None:
    # Arrange: a forty-year-free state record around the fixture storms (2005 to 2018).
    first = datetime(2005, 1, 1)
    column = StateColumn(f"ic__{TOKEN}.InitialDeficit", "initial-condition", GUID, TOKEN, "InitialDeficit", "in")
    ticks = np.array([dotnet_ticks(first + timedelta(days=d)) for d in range(5000)], dtype=np.int64)
    states = StateRecord("USCustomary", (column,), ticks, {column.name: np.arange(5000, dtype=float)})
    sst = _sst(world)
    # Act
    pins = {"rainfall-point": _content_pin(plain),
            "rainfall-full": _content_pin(_generate(events_per_bin=3, mode="FullUncertainty", realizations=2)),
            "rainfall-plan": _content_pin(_generate(sampling_plan=PLAN)),
            "sst": _content_pin(sst),
            "sst-ic-date": _content_pin(add_initial_conditions(sst, world.catalog, states, mode="date")),
            "sst-ic-season": _content_pin(add_initial_conditions(sst, world.catalog, states, mode="season"))}
    # Assert
    assert pins == BASE_PINS


def test_event_dates_change_only_the_dates(plain, dated) -> None:
    # Arrange
    events, base = dated.events(), plain.events()
    # Act / Assert: every decision but the window start is the plain recipe's.
    for name in base.names:
        if name != "event_start":
            assert _same(events[name], base[name]), name
    assert np.array_equal(events["event_start"], events["driver_date"])
    assert np.all(events["driver_source"] == 0) and np.all(events["driver_position"] == -1)
    assert dated.manifest.configuration["event_dates"] == {"day": "uniform-in-month", "year": 2001}
    assert [s.name for s in dated.manifest.streams][3] == EVENT_DATE_DAY_STREAM
    assert {s.name for s in dated.manifest.streams} - {s.name for s in plain.manifest.streams} == {EVENT_DATE_DAY_STREAM}


def test_the_day_is_uniform_in_the_drawn_month_on_its_own_stream(dated) -> None:
    # Arrange
    events = dated.events()
    u = MersenneTwister(derive_seed(12345, EVENT_DATE_DAY_STREAM)).next_doubles(events.rows)
    # Act
    dates = [datetime(1, 1, 1) + timedelta(microseconds=int(t) // 10) for t in events["driver_date"]]
    # Assert
    for date, month, ui in zip(dates, events["month"].tolist(), u.tolist(), strict=True):
        n = calendar.monthrange(2001, month)[1]
        assert (date.year, date.month, date.hour, date.minute) == (2001, month, 0, 0)
        assert date.day == 1 + min(int(ui * n), n - 1)
        assert 1 <= date.day <= n
    assert max(d.day for d in dates if d.month == 2) <= 28  # 2001 has no 29 February
    assert {d.month for d in dates} == set(range(1, 13))
    assert len({d.day for d in dates if d.month == 1}) > 20


def test_the_day_draws_are_pinned(dated) -> None:
    # Act
    first = dated.events()["driver_date"][:6].tolist()
    # Assert: the first six dates at master seed 12345.
    assert first == [dotnet_ticks(datetime(2001, m, d)) for m, d in ((3, 16), (2, 11), (5, 5), (6, 22), (10, 6), (9, 1))]
    assert first == [631202976000000000, 631174464000000000, 631246176000000000, 631287648000000000,
                     631379232000000000, 631348992000000000]


@pytest.mark.filterwarnings("ignore::stochastics.recipe.rainfall.RrftBoundsWarning")
def test_full_uncertainty_draws_one_generator_per_realization() -> None:
    # Arrange
    curve = FrequencyCurve.from_distribution(Uniform(10.0, 20.0), "PrecipitationDepth", "USCustomary", 2.0)
    recipe = _generate(curve=curve, events_per_bin=3, mode="FullUncertainty", realizations=2, event_dates=True)
    events = recipe.events()
    seeds = MersenneTwister(derive_seed(12345, EVENT_DATE_DAY_STREAM)).next_integers(1, INT32_MAX, 2)
    u = np.concatenate([MersenneTwister(int(s)).next_doubles(6) for s in seeds.tolist()])
    # Act
    days = [(datetime(1, 1, 1) + timedelta(microseconds=int(t) // 10)).day for t in events["driver_date"]]
    # Assert
    n = np.array([calendar.monthrange(2001, m)[1] for m in events["month"].tolist()])
    assert days == (1 + np.minimum((u * n).astype(int), n - 1)).tolist()


def test_event_dates_round_trip_through_parquet(dated, tmp_path) -> None:
    # Act
    write_recipe(tmp_path / "r", dated)
    back = read_recipe(tmp_path / "r")
    # Assert
    assert back.fingerprint == dated.fingerprint
    assert np.array_equal(back.events()["driver_date"], dated.events()["driver_date"])


def test_event_dates_must_be_a_boolean() -> None:
    with pytest.raises(TypeError, match="event_dates"):
        _generate(event_dates="yes")


# Initial conditions of a rainfall-frequency recipe


def test_rainfall_initial_conditions_read_one_resampled_date_per_event(dated, states) -> None:
    # Act
    warm = add_initial_conditions(dated, None, states, mode="date")
    # Assert
    events = warm.events()
    u = MersenneTwister(derive_seed(12345, EVENT_DATE_WINDOW_STREAM)).next_doubles(events.rows)
    assert u.size == events.rows
    day = (events["resampled_date"] - dotnet_ticks(FIRST)) // DAY
    for column in states.columns:
        assert np.array_equal(events[column.name], states.values(column.name)[day])
    delta = np.abs(day_of_year(events["resampled_date"]) - day_of_year(events["driver_date"]))
    assert np.all(np.minimum(delta, 365 - delta) <= 14)
    for name in dated.events().names:
        assert _same(events[name], dated.events()[name]), name
    block = warm.manifest.configuration["event_dependence"]
    assert block["driver_source"] == "synthetic" and block["streams"] == [EVENT_DATE_WINDOW_STREAM]
    snow = [c.name for c in states.columns if "SnowWaterEquivalent[" in c.name]
    assert snow == [f"ic__{TOKEN}.SnowWaterEquivalent[{HRU_A.lower()}]",
                    f"ic__{TOKEN}.SnowWaterEquivalent[{HRU_B}]"]


def test_rainfall_initial_conditions_draw_the_kernel_window_too(dated, states) -> None:
    # Act
    warm = add_initial_conditions(dated, None, states)
    # Assert
    assert warm.manifest.configuration["event_dependence"]["mode"] == "seasonal-kernel"
    assert np.all(warm.events()["resampled_date"] >= dotnet_ticks(FIRST))


def test_rainfall_initial_conditions_refusals(plain, dated, states, world) -> None:
    with pytest.raises(RecipeValidationError, match="event_dates=True"):
        add_initial_conditions(plain, None, states)
    with pytest.raises(ValueError, match="catalog=None"):
        add_initial_conditions(dated, world.catalog, states)
    with pytest.raises(RecipeValidationError, match="water year"):
        add_initial_conditions(dated, None, states, per_year=True)
    warm = add_initial_conditions(dated, None, states, mode="date")
    with pytest.raises(RecipeValidationError, match="already carries event dates"):
        add_initial_conditions(warm, None, states, mode="date")
    hot = with_record_temperature(dated, _temperature_record())
    with pytest.raises(RecipeValidationError, match="add the initial conditions first"):
        add_initial_conditions(hot, None, states, mode="date")


# Temperature at the event date: rainfall frequency


def test_rainfall_temperature_reads_the_initial_condition_date(dated, states) -> None:
    # Arrange
    warm = add_initial_conditions(dated, None, states, mode="date")
    record = _temperature_record()
    # Act
    hot = with_record_temperature(warm, record)
    # Assert
    events = hot.events()
    assert np.array_equal(events["temperature_date"], events["resampled_date"])
    assert hot.manifest.configuration["temperature"] == {"application": RECORD_AT_EVENT_DATE, "statistic": "record",
                                                          "antecedent_hours": 0.0, "date": "resampled-date"}
    assert hot.manifest.inputs["record_fingerprints"]["temperature"] == record.fingerprint
    assert hot.manifest.inputs["record_fingerprints"][states.record_id] == states.fingerprint
    assert [s.name for s in hot.manifest.streams] == [s.name for s in warm.manifest.streams]
    for name in warm.events().names:
        assert _same(events[name], warm.events()[name]), name


def test_rainfall_temperature_without_initial_conditions_draws_the_window_date(dated) -> None:
    # Arrange: a record whose 1990s alone are present, so the draw must stay inside it.
    record = _temperature_record(datetime(1990, 1, 1), 3652)
    # Act
    hot = with_record_temperature(dated, record)
    # Assert
    events = hot.events()
    u = MersenneTwister(derive_seed(12345, EVENT_DATE_WINDOW_STREAM)).next_doubles(events.rows)
    # The span of a candidate d is [d - 1 day, d + 1 day): the first record day is never a candidate.
    days = dotnet_ticks(datetime(1990, 1, 1)) + np.arange(1, 3652, dtype=np.int64) * DAY
    keys = day_of_year(days)
    for row in range(0, events.rows, 37):
        target = int(day_of_year(np.array([events["driver_date"][row]]))[0])
        distance = np.abs(keys - target)
        pool = days[np.minimum(distance, 365 - distance) <= 14]
        assert events["temperature_date"][row] == pool[min(int(u[row] * pool.size), pool.size - 1)]
    assert np.array_equal(events["temperature_date"], events["resampled_date"])
    assert hot.manifest.configuration["temperature"]["date_draw"]["stream"] == EVENT_DATE_WINDOW_STREAM
    assert EVENT_DATE_WINDOW_STREAM in {s.name for s in hot.manifest.streams}
    assert hot.events()["temperature_date"].dtype == np.int64


def test_rainfall_temperature_refuses_an_uncovered_date(dated, states) -> None:
    # Arrange: the states reach 2019, the temperature only to 2009.
    warm = add_initial_conditions(dated, None, states, mode="date")
    short = _temperature_record(FIRST, 10_958)
    # Act / Assert
    with pytest.raises(RecipeValidationError, match="does not cover the window") as caught:
        with_record_temperature(warm, short)
    assert caught.value.code == RECORD_TEMPERATURE


def test_rainfall_temperature_refuses_a_gap_inside_a_window(dated, states) -> None:
    # Arrange: one invalid hour on the first event's temperature day.
    warm = add_initial_conditions(dated, None, states, mode="date")
    day = int(warm.events()["resampled_date"][0])
    moment = datetime(1, 1, 1) + timedelta(microseconds=day // 10) + timedelta(hours=13)
    # Act / Assert
    with pytest.raises(RecipeValidationError, match="does not cover the window"):
        with_record_temperature(warm, _temperature_record(invalid=(moment,)))


def test_rainfall_temperature_refusals(plain, dated) -> None:
    record = _temperature_record()
    with pytest.raises(RecipeValidationError, match="event_dates=True"):
        with_record_temperature(plain, record)
    hot = with_record_temperature(dated, record)
    with pytest.raises(RecipeValidationError, match="already declares"):
        with_record_temperature(hot, record)
    with pytest.raises(TypeError, match="ChainRecord"):
        with_record_temperature(dated, object())


# Temperature at the event date: storm transposition


@pytest.fixture(scope="module")
def world() -> World:
    """The two-storm fixture world."""
    return World()


def _sst(world: World):
    """A uniform-design recipe of the fixture catalog."""
    grid = GridDeclaration(1.0, 48, 1.0, antecedent_offset_steps=6, unit_system="USCustomary")
    return generate_sst_fixed_quota(UniformTranspositionDesign(), world.catalog, world.kernels, grid=grid,
                                    events_per_stratum=60, master_seed=2026)


def _storm_record(world: World) -> ChainRecord:
    """An hourly record around the fixture storms."""
    dates = [storm.storm_date for storm in world.catalog.storms]
    first = datetime(min(dates).year - 1, 1, 1)
    return _temperature_record(first, (datetime(max(dates).year + 2, 1, 1) - first).days)


def test_sst_temperature_reads_the_storm_day_exactly(world) -> None:
    # Arrange
    recipe = _sst(world)
    record = _storm_record(world)
    # Act
    hot = with_record_temperature(recipe, record, catalog=world.catalog)
    # Assert
    events = hot.events()
    storm_ticks = np.array([dotnet_ticks(s.storm_date) for s in world.catalog.storms])
    driver = storm_ticks[events["storm_index"]]
    assert np.array_equal(events["driver_date"], driver)
    assert np.array_equal(events["temperature_date"], driver - driver % DAY)
    assert np.all(events["driver_source"] == 3)
    assert "resampled_date" not in events.columns
    assert hot.manifest.configuration["temperature"]["date"] == "driver-date"
    assert hot.manifest.streams == recipe.manifest.streams
    # The storm-date calendar is declared with it: each event starts at its storm date less the six-hour offset.
    assert hot.manifest.configuration["event_dates"] == {"day": STORM_DATE, "antecedent_hours": 6.0}
    assert np.array_equal(events["event_start"], driver - 6 * HOUR)
    for name in recipe.events().names:
        if name != "event_start":
            assert _same(events[name], recipe.events()[name]), name


def test_sst_temperature_after_initial_conditions_keeps_the_storm_day(world) -> None:
    # Arrange: a state record around the storms.
    dates = [storm.storm_date for storm in world.catalog.storms]
    first = datetime(min(dates).year - 5, 1, 1)
    days = (datetime(max(dates).year + 5, 1, 1) - first).days
    column = StateColumn(f"ic__{TOKEN}.InitialDeficit", "initial-condition", GUID, TOKEN, "InitialDeficit", "in")
    ticks = np.array([dotnet_ticks(first + timedelta(days=d)) for d in range(days)], dtype=np.int64)
    states = StateRecord("USCustomary", (column,), ticks, {column.name: np.arange(days, dtype=float)})
    warm = add_initial_conditions(_sst(world), world.catalog, states, mode="date")
    # Act
    hot = with_record_temperature(warm, _storm_record(world))
    # Assert
    events = hot.events()
    assert np.array_equal(events["temperature_date"], events["driver_date"] - events["driver_date"] % DAY)
    assert not np.array_equal(events["temperature_date"], events["resampled_date"])
    with pytest.raises(RecipeValidationError, match="add the initial conditions first"):
        add_initial_conditions(with_record_temperature(_sst(world), _storm_record(world), catalog=world.catalog),
                               world.catalog, states, mode="date")


def test_sst_temperature_needs_its_catalog_and_a_covering_record(world) -> None:
    recipe = _sst(world)
    with pytest.raises(ValueError, match="pass the catalog"):
        with_record_temperature(recipe, _storm_record(world))
    late = _temperature_record(datetime(max(s.storm_date for s in world.catalog.storms).year + 1, 1, 1), 400)
    with pytest.raises(RecipeValidationError, match="does not cover"):
        with_record_temperature(recipe, late, catalog=world.catalog)


def test_sst_temperature_window_includes_the_antecedent_days(world) -> None:
    # Arrange: the storms fall at 06:00 on 2015-12-30 and 2016-02-28; each 48-step hourly window starts six hours
    # earlier, at t0 = 00:00. The span is [day(t0 - 1 h), ceil_day(t0 + 47 h)): from 2015-12-29 (the day before the
    # window) to 2016-03-01 00:00, the record ending at that midnight.
    recipe = _sst(world)
    assert [s.storm_date for s in world.catalog.storms] == [datetime(2015, 12, 30, 6), datetime(2016, 2, 28, 6)]
    exact = _temperature_record(datetime(2015, 12, 29), 63)
    late_start = ChainRecord(exact.calendar_ticks[1:], 1.0)
    early_end = ChainRecord(exact.calendar_ticks[:-1], 1.0)
    # Act
    hot = with_record_temperature(recipe, exact, catalog=world.catalog)
    # Assert
    assert hot.manifest.inputs["record_fingerprints"]["temperature"] == exact.fingerprint
    for short in (late_start, early_end):
        with pytest.raises(RecipeValidationError, match="does not cover"):
            with_record_temperature(recipe, short, catalog=world.catalog)


def test_storm_dates_start_each_event_at_its_storm(world) -> None:
    # Arrange
    recipe = _sst(world)
    # Act
    dated_sst = with_storm_dates(recipe, catalog=world.catalog)
    # Assert
    events, before = dated_sst.events(), recipe.events()
    storm_ticks = np.array([dotnet_ticks(s.storm_date) for s in world.catalog.storms])
    driver = storm_ticks[events["storm_index"]]
    assert np.array_equal(events["driver_date"], driver) and np.all(events["driver_source"] == 3)
    assert np.array_equal(events["event_start"], driver - 6 * HOUR)
    assert np.array_equal(events["month"], before["month"])
    assert dated_sst.manifest.configuration["event_dates"] == {"day": STORM_DATE, "antecedent_hours": 6.0}
    assert dated_sst.manifest.streams == recipe.manifest.streams
    for name in before.names:
        if name != "event_start":
            assert _same(events[name], before[name]), name


def test_storm_dates_refusals_and_order(world, dated, states) -> None:
    recipe = _sst(world)
    with pytest.raises(ValueError, match="pass the catalog"):
        with_storm_dates(recipe)
    with pytest.raises(RecipeValidationError, match="storm-transposition recipes") as refused:
        with_storm_dates(dated)
    assert refused.value.code == STORM_DATES
    once = with_storm_dates(recipe, catalog=world.catalog)
    with pytest.raises(RecipeValidationError, match="already declares its event dates"):
        with_storm_dates(once, catalog=world.catalog)
    # Initial conditions come first; a record temperature afterwards keeps the declared calendar.
    with pytest.raises(RecipeValidationError, match="add the initial conditions first"):
        add_initial_conditions(once, world.catalog, _sst_states(world), mode="date")
    hot = with_record_temperature(once, _storm_record(world))
    assert hot.manifest.configuration["event_dates"] == once.manifest.configuration["event_dates"]
    assert np.array_equal(hot.events()["event_start"], once.events()["event_start"])


def test_storm_dates_after_initial_conditions_keep_the_states(world) -> None:
    # Arrange
    warm = add_initial_conditions(_sst(world), world.catalog, _sst_states(world), mode="date")
    # Act
    dated_sst = with_storm_dates(warm)
    # Assert: only event_start and the configuration move.
    events = dated_sst.events()
    assert np.array_equal(events["event_start"], events["driver_date"] - 6 * HOUR)
    for name in warm.events().names:
        if name != "event_start":
            assert _same(events[name], warm.events()[name]), name


def _sst_states(world: World) -> StateRecord:
    """A daily deficit record around the fixture storms."""
    dates = [storm.storm_date for storm in world.catalog.storms]
    first = datetime(min(dates).year - 5, 1, 1)
    days = (datetime(max(dates).year + 5, 1, 1) - first).days
    column = StateColumn(f"ic__{TOKEN}.InitialDeficit", "initial-condition", GUID, TOKEN, "InitialDeficit", "in")
    ticks = np.array([dotnet_ticks(first + timedelta(days=d)) for d in range(days)], dtype=np.int64)
    return StateRecord("USCustomary", (column,), ticks, {column.name: np.arange(days, dtype=float)})


def test_unit_deficits_join_the_deficit_wetness_index() -> None:
    from stochastics.recipe.seasonal_window import column_group, wetness_indices

    # Arrange: a lumped deficit and two unit deficits, then a record of unit deficits only.
    unit = [f"{(i + 1):08d}-0000-0000-0000-000000000000" for i in range(2)]
    lumped = StateColumn(f"ic__{TOKEN}.InitialDeficit", "initial-condition", GUID, TOKEN, "InitialDeficit", "in")
    units = tuple(StateColumn(f"ic__{TOKEN}.{hru_state_parameter('InitialDeficit', u)}", "initial-condition", GUID,
                              TOKEN, hru_state_parameter("InitialDeficit", u), "in") for u in unit)
    swe = StateColumn(f"ic__{TOKEN}.{hru_state_parameter('SnowWaterEquivalent', unit[0])}", "initial-condition", GUID,
                      TOKEN, hru_state_parameter("SnowWaterEquivalent", unit[0]), "in")
    days = 3 * 365
    ticks = np.array([dotnet_ticks(datetime(2000, 1, 1) + timedelta(days=d)) for d in range(days)], dtype=np.int64)
    wave = ((np.arange(days) * 7919) % 1000).astype(float)  # exact, so a strictly increasing map keeps every rank
    only_units = StateRecord("USCustomary", units, ticks, {c.name: (k + 1) * wave + k for k, c in enumerate(units)})
    # Act / Assert
    assert [column_group(c) for c in (lumped, *units, swe)] == ["deficit", "deficit", "deficit", None]
    index = wetness_indices(only_units)["deficit"]
    lone = wetness_indices(StateRecord("USCustomary", units[:1], ticks, {units[0].name: wave}))["deficit"]
    assert np.isfinite(index).any() and np.allclose(index, lone, equal_nan=True)


def test_a_daily_record_needs_the_midnight_after_the_window(world) -> None:
    # Arrange: the hourly windows run 00:00 on 2015-12-30 and 2016-02-28 to 23:00 the next day. A daily-stamped record
    # covers the span by its steps once it holds 2016-02-29 00:00, but the holder interpolates its step temperatures
    # and reads each required day's samples in (d, d + 1 day], so it needs the stamp of 2016-03-01 00:00 too.
    recipe = _sst(world)
    short = _temperature_record(datetime(2015, 12, 29), 63, step_hours=24.0)  # 2015-12-29 to 2016-02-29
    enough = _temperature_record(datetime(2015, 12, 29), 64, step_hours=24.0)  # to 2016-03-01
    # Act / Assert
    with pytest.raises(RecipeValidationError, match="does not cover"):
        with_record_temperature(recipe, short, catalog=world.catalog)
    assert with_record_temperature(recipe, enough, catalog=world.catalog).manifest.inputs["record_fingerprints"][
        "temperature"] == enough.fingerprint


# The state record's per-unit stems and the stream registry


def test_state_record_round_trips_per_unit_snow_states(states, tmp_path) -> None:
    # Act
    back = read_state_record(write_state_record(tmp_path / "states.csv", states))
    # Assert
    assert back.fingerprint == states.fingerprint
    assert [c.parameter for c in back.columns] == [c.parameter for c in states.columns]
    for column in states.columns:
        assert np.array_equal(back.values(column.name), states.values(column.name))


def test_the_per_unit_stems_and_their_form() -> None:
    assert set(HRU_STATE_STEMS) <= set(STATE_PARAMETER_STEMS)
    assert STATE_PARAMETER_STEMS[-6:] == ("InitialCanopyStorage", "SnowWaterEquivalent", "ColdContent", "LiquidWater",
                                          "ColdContentAti", "MeltRateAti")
    assert hru_state_parameter("MeltRateAti", HRU_A) == "MeltRateAti[0f8fad5b-d9cb-469f-a165-70867728950e]"
    with pytest.raises(ValueError, match="stem"):
        hru_state_parameter("InitialDischarge", HRU_A)
    with pytest.raises(ValueError, match="GUID"):
        hru_state_parameter("ColdContent", "not-a-guid")
    with pytest.raises(ValueError, match="non-empty"):
        hru_state_parameter("ColdContent", "00000000-0000-0000-0000-000000000000")


def test_the_new_stream_resolves_to_its_registry_row() -> None:
    spec = resolve(EVENT_DATE_DAY_STREAM)
    assert (spec.pattern, spec.table, spec.status) == ("EventDate.Day", "forcing", "normative")
    assert TEMPERATURE_APPLICATIONS == ("co-transposed", "record-at-event-date")



@pytest.mark.parametrize(("start", "step_hours", "steps", "first", "last"), [
    (datetime(2001, 6, 10), 24.0, 2, datetime(2001, 6, 9), datetime(2001, 6, 11)),   # last step at midnight: its day
    (datetime(2001, 6, 10), 1.0, 24, datetime(2001, 6, 9), datetime(2001, 6, 11)),   # last step 23:00
    (datetime(2001, 6, 10), 1.0, 25, datetime(2001, 6, 9), datetime(2001, 6, 11)),   # last step the next 00:00
    (datetime(2001, 6, 10, 6), 6.0, 3, datetime(2001, 6, 10), datetime(2001, 6, 11)),  # t0 - dt still that day
])
def test_the_required_days_span_the_window(start, step_hours, steps, first, last) -> None:
    from stochastics.recipe.temperature import _day_spans

    # Act
    lo, hi = _day_spans(np.array([dotnet_ticks(start)]), int(step_hours * HOUR), steps)
    # Assert: [day(t0 - dt), ceil_day(t0 + (n - 1) dt)), ceil_day(x) = x at midnight.
    assert (int(lo[0]), int(hi[0])) == (dotnet_ticks(first), dotnet_ticks(last))


def test_a_daily_window_needs_the_stamp_of_its_last_step() -> None:
    # Arrange: daily steps, three per window; the last step starts on a midnight, so the span of required days ends
    # there, [D' - 1 day, D' + 2 days), and the holder, which interpolates its step temperatures, also needs a valid
    # stamp at that last step's start, D' + 2 days.
    data_grid = GridDeclaration(24.0, 3, 24.0)
    from stochastics.patterns import PreparedStormPatterns

    units = ForcingUnitTable({"unit_id": ["upper"], "name": ["Upper"], "kind": ["subbasin"], "area": [10.0],
                              "area_fraction": [1.0], "geometry": [None], "crs": [None], "declared_order": [0]})
    prepared = PreparedStormPatterns(data_grid, units, [[[0.0, 1.0, 0.0]]], pattern_keys=["day"], weights=[1.0],
                                     eligible_months=[[True] * 12])
    recipe = _generate(curve=FrequencyCurve.from_distribution(Uniform(10.0, 20.0), "PrecipitationDepth",
                                                              "USCustomary", 24.0),
                       grid=data_grid, patterns=prepared.summary, units=units, events_per_bin=2,
                       seasonality=[0] * 5 + [1] + [0] * 6, event_dates=True)
    record = _temperature_record(datetime(1990, 1, 1), 3652, step_hours=24.0)
    dates = with_record_temperature(recipe, record).events()["temperature_date"]
    lo, hi = int(dates.min()) - DAY, int(dates.max()) + 3 * DAY
    # Act / Assert: exactly the stamps min - 1 day to max + 2 days cover; one day fewer at either end does not.
    exact = ChainRecord(np.arange(lo, hi, DAY, dtype=np.int64), 24.0)
    assert with_record_temperature(_with_resampled(recipe, dates), exact).events()["temperature_date"].size == 4
    for short in (ChainRecord(exact.calendar_ticks[1:], 24.0), ChainRecord(exact.calendar_ticks[:-1], 24.0)):
        if short.length >= 2:
            with pytest.raises(RecipeValidationError, match="does not cover"):
                with_record_temperature(_with_resampled(recipe, dates), short)


def _with_resampled(recipe, dates):
    """The recipe with given resampled dates, as initial conditions would leave it."""
    events = recipe.events()
    return recipe._with_events(recipe.manifest, {**dict(events.columns), "resampled_date": np.asarray(dates)})


def test_a_plan_recipe_records_the_layout_the_window_stream_is_drawn_in(states) -> None:
    # Arrange
    planned = _generate(sampling_plan=PLAN, event_dates=True)
    # Act
    hot = with_record_temperature(planned, _temperature_record())
    warm = add_initial_conditions(planned, None, states, mode="date")
    # Assert: the day stream is the plan's; the window stream is a single-pass table and records it.
    layouts = {s.name: s.layout for s in hot.manifest.streams}
    assert layouts[EVENT_DATE_DAY_STREAM] == "stochastics-plan-v1"
    assert layouts[EVENT_DATE_WINDOW_STREAM] == "stochastics-single-pass-v1"
    assert hot.manifest.configuration["temperature"]["date_draw"]["seed"]["stream_layout"] == "stochastics-single-pass-v1"
    assert {s.name: s.layout for s in warm.manifest.streams}[EVENT_DATE_WINDOW_STREAM] == "stochastics-single-pass-v1"
    assert warm.manifest.configuration["event_dependence"]["seed"]["stream_layout"] == "stochastics-single-pass-v1"
    u = MersenneTwister(derive_seed(12345, EVENT_DATE_WINDOW_STREAM)).next_doubles(warm.events().rows)
    assert u.size == warm.events().rows
    days = planned.events()["driver_date"]
    assert np.all((days - days % DAY) == days)


def test_the_temperature_block_records_the_antecedent_hours(world) -> None:
    # Act
    sst = with_record_temperature(_sst(world), _storm_record(world), catalog=world.catalog)
    rain = with_record_temperature(_generate(event_dates=True), _temperature_record())
    # Assert
    assert sst.manifest.configuration["temperature"]["antecedent_hours"] == 6.0
    assert rain.manifest.configuration["temperature"]["antecedent_hours"] == 0.0


def test_a_leap_anchor_year_is_refused_with_event_dates() -> None:
    data = _prepared()
    leap = GridDeclaration(1.0, 4, 2.0, anchor_year=2004)
    with pytest.raises(ValueError, match="leap year"):
        _generate(grid=leap, patterns=data.summary, event_dates=True)
    assert _generate(grid=leap, patterns=data.summary).manifest.grid.anchor_year == 2004


def test_predictive_recipes_take_event_dates() -> None:
    # Act
    recipe = _generate(mode="Predictive", event_dates=True, events_per_bin=20)
    # Assert
    events = recipe.events()
    u = MersenneTwister(derive_seed(12345, EVENT_DATE_DAY_STREAM)).next_doubles(events.rows)
    n = np.array([calendar.monthrange(2001, m)[1] for m in events["month"].tolist()])
    days = [(datetime(1, 1, 1) + timedelta(microseconds=int(t) // 10)).day for t in events["driver_date"]]
    assert days == (1 + np.minimum((u * n).astype(int), n - 1)).tolist()
    assert np.array_equal(events["event_start"], events["driver_date"])


@pytest.mark.filterwarnings("ignore::stochastics.recipe.rainfall.RrftBoundsWarning")
@pytest.mark.parametrize("mode", ["Predictive", "FullUncertainty"])
def test_event_dates_follow_the_months_of_a_seasonality_source(mode) -> None:
    from stochastics.knowledge.sources import SeasonalitySource

    # Arrange: per-draw month PMFs from a Wilson-score source.
    source = SeasonalitySource("WilsonScore", month_counts=np.array([3, 1, 4, 1, 5, 9, 2, 6, 5, 3, 5, 8]),
                               confidence_level=0.9)
    kwargs = dict(mode=mode, seasonality_uncertainty=source, events_per_bin=10, event_dates=True)
    if mode == "FullUncertainty":
        kwargs["realizations"] = 3
    # Act
    dated_recipe, plain_recipe = _generate(**kwargs), _generate(**{**kwargs, "event_dates": False})
    # Assert: the months are the undated recipe's, and each date lies in its event's month on 2001.
    events = dated_recipe.events()
    assert np.array_equal(events["month"], plain_recipe.events()["month"])
    dates = [datetime(1, 1, 1) + timedelta(microseconds=int(t) // 10) for t in events["driver_date"]]
    assert [d.month for d in dates] == events["month"].tolist() and {d.year for d in dates} == {2001}


def test_seasonal_secondary_chains_keep_their_draws_under_event_dates() -> None:
    from stochastics.recipe.secondaries import SeasonalSecondary, add_secondaries

    # Arrange: a daily record and a block secondary; the chain starts at each event's event_start.
    origin = dotnet_ticks(datetime(2000, 1, 1))
    values = np.random.default_rng(3).gamma(0.6, 3.0, (4 * 365, 1))
    record = ChainRecord(origin + np.arange(values.shape[0], dtype=np.int64) * DAY, 24.0, features=values)
    secondary = SeasonalSecondary("b" * 64 + "#0", "block", record, block_steps=2)
    daily = GridDeclaration(24.0, 4, 48.0)
    from stochastics.patterns import PreparedStormPatterns

    units = ForcingUnitTable({"unit_id": ["upper"], "name": ["Upper"], "kind": ["subbasin"], "area": [10.0],
                              "area_fraction": [1.0], "geometry": [None], "crs": [None], "declared_order": [0]})
    prepared = PreparedStormPatterns(daily, units, [[[1.0, 1.0, 0.0, 0.0]]], pattern_keys=["pulse"], weights=[1.0],
                                     eligible_months=[[True] * 12])
    kwargs = dict(curve=FrequencyCurve.from_distribution(Uniform(10.0, 20.0), "PrecipitationDepth", "USCustomary",
                                                         48.0),
                  grid=daily, patterns=prepared.summary, units=units, events_per_bin=6)
    # Act
    dated_recipe = add_secondaries(_generate(event_dates=True, **kwargs), [secondary])
    plain_recipe = add_secondaries(_generate(**kwargs), [secondary])
    # Assert: the chain starts at event_start, now the event date; a secondary's pools are keyed by the month of the
    # chain start (the event anchor), which the event date keeps, so the chains are the undated recipe's.
    column = f"chain__secondary:{'b' * 64}#0"
    assert not np.array_equal(dated_recipe.events()["event_start"], plain_recipe.events()["event_start"])
    dated_chains = [tuple(dated_recipe.chains.chain(int(c))) for c in dated_recipe.events()[column]]
    plain_chains = [tuple(plain_recipe.chains.chain(int(c))) for c in plain_recipe.events()[column]]
    assert dated_chains == plain_chains and all(dated_chains)
