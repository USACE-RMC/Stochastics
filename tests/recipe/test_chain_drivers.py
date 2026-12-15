"""The nonparametric drivers: chain recipes over an inflow record and a meteorologic record.

What the tests establish, and of what kind:

- Contract and structure (exact): the recipes validate as ``stochastics.recipe`` 1.0, round-trip through the
  Parquet directory form with their fingerprint, carry ``year_id``, ``event_start``, ``month`` and the
  ``nominal-year`` weights as specified, record their streams, and are deterministic for a seed and
  prefix-consistent in the horizon, the years and the realizations.
- Properties (exact): every chain step is a valid record step drawn under the documented season rule (a block
  or restart start in the pool of its target date, a continuation one step on, a kNN state the successor of a
  pool member); every series gathered by an event's chain comes from the same record dates (multi-site
  coherence); record variants are year-block index maps of valid steps, composed into the source indices.
- Regression (exact, against this implementation): the annual-maximum assembly of a recipe joined with
  responses a toy model computes equals the plotting-position read of those year maxima.
- Verification against independent implementations (distributional): event windows driven through the
  inflow driver with no season conditioning reproduce the law of R ``boot::tsboot``, ``tseries::tsbootstrap``
  and Python ``arch`` stationary and moving-block bootstraps on the committed benchmark series
  (``tests/chains/assets``), with the driver's seeding in place of the sampler benchmark's.
"""

from __future__ import annotations

import math
import re
from functools import cache
from pathlib import Path

import numpy as np
import pytest
from scipy import stats

from chains import test_benchmarks as benchmarks
from chains._records import TICKS_PER_DAY, daily_calendar, ticks
from stochastics.chains import ChainRecord, DateIndexChainSampler, SeasonWindow, chain_generator, gather
from stochastics.random import INT32_MAX, MersenneTwister, seed_vector
from stochastics.recipe import GridDeclaration, Recipe
from stochastics.recipe.chain_drivers import (
    CONTINUOUS_ROLE,
    INFLOW_ROLE,
    generate_continuous_met,
    generate_inflow_record_events,
    source_indices,
    step_year_ids,
)
from stochastics.records import RecordSeries, align_records

RECORD_ID = "test:record"
YEARS = 12
"""The synthetic record spans 2000 to 2011, daily."""


@cache
def met_record() -> RecordSeries:
    """Return a daily record with seasonal precipitation, temperature and a routed flow, with gaps."""
    calendar = daily_calendar(2000, YEARS)
    n = calendar.size
    rng = np.random.default_rng(20261022)
    phase = 2.0 * np.pi * (np.arange(n) % 365.25) / 365.25
    season = np.sin(phase - 1.7)
    temperature = 12.0 + 10.0 * season + rng.normal(0.0, 2.0, n)
    wet = rng.random(n) < 0.3 + 0.1 * season
    precipitation = np.where(wet, rng.gamma(0.7, 8.0, n), 0.0)
    flow = np.empty(n)
    level = 5.0
    for i in range(n):
        level = 0.85 * level + 0.6 * precipitation[i] + 0.75
        flow[i] = level
    flow[ticks_index(calendar, 2003, 4, 1):ticks_index(calendar, 2003, 5, 11)] = np.nan
    precipitation[ticks_index(calendar, 2006, 8, 3):ticks_index(calendar, 2006, 8, 13)] = np.nan
    return RecordSeries(calendar, 24.0, {"precipitation": precipitation, "temperature": temperature, "flow": flow},
                        {"precipitation": "mm", "temperature": "degC", "flow": "m3/s"}, record_id=RECORD_ID,
                        default_features=("precipitation", "temperature"))


def ticks_index(calendar: np.ndarray, year: int, month: int, day: int) -> int:
    """Return the position of a date in a daily calendar."""
    return int((ticks(year, month, day) - int(calendar[0])) // TICKS_PER_DAY)


def flow_record() -> ChainRecord:
    """Return the chain record of the flow alone, with the flow as its kNN feature."""
    return met_record().chain_record(features=["flow"], names=["flow"])


def inflow_windows(**overrides: object) -> Recipe:
    """Return a small event-window inflow recipe."""
    options: dict[str, object] = dict(method="block", block_steps=5, years=6, window_steps=40, months=[3, 6, 9],
                                      master_seed=11)
    options.update(overrides)
    return generate_inflow_record_events(flow_record(), **options)


def continuous(**overrides: object) -> Recipe:
    """Return a small continuous recipe over the met record."""
    options: dict[str, object] = dict(years=6, horizon_years=3, master_seed=5, method="block", block_steps=7)
    options.update(overrides)
    return generate_continuous_met(met_record(), **options)


def chain_of(recipe: Recipe, event_index: int, role: str) -> np.ndarray:
    """Return the chain table indices an event references (positions, before any variant)."""
    events = recipe.events()
    return recipe.chains.chain(int(events[f"chain__{role}"][event_index])).astype(np.int64)


# --------------------------------------------------------------------------------------------- #
# Contract: validity, Parquet, structure
# --------------------------------------------------------------------------------------------- #

@pytest.mark.parametrize("build", [
    lambda: inflow_windows(),
    lambda: inflow_windows(structure="horizons", window_steps=None, months=None, horizon_years=2,
                           method="stationary", block_steps=None, mean_block_steps=6.0),
    lambda: continuous(method="knn", block_steps=None),
    lambda: continuous(mode="FullUncertainty", realizations=3, record_uncertainty=True),
    lambda: inflow_windows(mode="Predictive", record_uncertainty=True),
], ids=["inflow-windows", "inflow-horizons", "continuous-knn", "continuous-full-uncertainty",
        "inflow-predictive"])
def test_recipes_validate_and_round_trip_through_parquet(build, tmp_path: Path) -> None:
    pytest.importorskip("pyarrow")
    from stochastics.recipe.parquet import read_recipe, write_recipe

    # Arrange
    recipe = build()

    # Act
    write_recipe(tmp_path / "recipe", recipe)
    back = read_recipe(tmp_path / "recipe")

    # Assert
    assert back.fingerprint == recipe.fingerprint
    assert back.events().equals(recipe.events())
    assert back.chains.equals(recipe.chains)
    assert back.realizations.equals(recipe.realizations)
    assert recipe.manifest.weight_scope == "nominal-year"
    assert recipe.manifest.normalization == "unnormalized"


def test_event_window_rows_carry_their_year_month_anchor_and_weight() -> None:
    # Arrange
    grid = GridDeclaration(time_step_hours=6.0, window_steps=160, critical_duration_hours=24.0, anchor_day_of_month=10)

    # Act
    recipe = inflow_windows(grid=grid)
    events = recipe.events()

    # Assert: three windows per synthetic year, in the listed month order, at the grid's anchor date
    assert recipe.manifest.design == "chain-inflow-events"
    assert recipe.manifest.counts.synthetic_years == 6
    assert events["year_id"].tolist() == np.repeat(np.arange(6), 3).tolist()
    assert events["month"].tolist() == [3, 6, 9] * 6
    assert events["event_start"].tolist() == [ticks(2001, m, 10) for m in (3, 6, 9)] * 6
    assert np.all(events["weight"] == 1.0 / 6) and np.all(events["log_weight"] == 0.0)
    assert np.all(events["stratum_id"] == -1) and np.all(events["status"] == 0)
    assert sorted(set(events[f"chain__{INFLOW_ROLE}"].tolist())) == recipe.chains["chain_id"].tolist()
    assert np.all(recipe.chains["length"] == 40)
    for e in range(events.rows):
        assert np.all(step_year_ids(recipe, e) == events["year_id"][e])


@pytest.mark.parametrize(("start_month", "expected"), [(1, [365, 365, 365, 366]), (10, [365, 365, 366, 365])])
def test_horizon_rows_and_step_year_ids_follow_the_calendar_years(start_month: int, expected: list[int]) -> None:
    # Act: horizons of four years from 2001 (2004 is a leap year)
    recipe = continuous(years=8, horizon_years=4, horizon_start_month=start_month)
    events = recipe.events()

    # Assert
    assert recipe.manifest.design == "chain-continuous"
    assert events["year_id"].tolist() == list(range(8))
    assert events[f"chain__{CONTINUOUS_ROLE}"].tolist() == [0] * 4 + [1] * 4
    first = ticks(2001, start_month, 1)
    assert events["event_start"].tolist() == [ticks(2001 + h, start_month, 1) for h in range(4)] * 2
    assert np.all(events["month"] == start_month)
    assert recipe.chains.chain(0).size == (ticks(2005, start_month, 1) - first) // TICKS_PER_DAY
    for event in (0, 6):
        years = step_year_ids(recipe, event)
        offset = 0 if event < 4 else 4
        assert np.bincount(years - offset).tolist() == expected
        assert np.all(np.diff(years) >= 0)


def test_the_manifest_records_its_streams_record_and_configuration() -> None:
    # Act
    recipe = continuous(mode="FullUncertainty", realizations=2, record_uncertainty=True)
    manifest = recipe.manifest

    # Assert
    assert [(s.name, s.layout, s.consumer) for s in manifest.streams] == [
        ("Chain:met", "stochastics-full-uncertainty-v1", "chain__met"),
        ("Chain:met.Variant", "stochastics-full-uncertainty-v1", f"variant__{RECORD_ID}")]
    assert manifest.inputs["record_fingerprints"] == {RECORD_ID: met_record().chain_record(features=()).fingerprint}
    assert manifest.configuration["season_window"] == {"kind": "day_of_year", "width": 15}
    assert manifest.configuration["season_anchor"] == "position"
    assert manifest.configuration["record_uncertainty"]["block_steps"] == 365
    assert manifest.numerics_version is None
    windows = inflow_windows(method="knn", block_steps=None).manifest
    assert windows.configuration["season_window"] == {"kind": "month", "width": 1}
    assert windows.configuration["season_anchor"] == "event"
    assert windows.numerics_version is not None
    assert [s.name for s in windows.streams] == ["Chain:primary"]


# --------------------------------------------------------------------------------------------- #
# Determinism and prefix consistency
# --------------------------------------------------------------------------------------------- #

def test_recipes_are_deterministic_for_a_seed() -> None:
    # Act
    first, again, other = continuous(method="knn", block_steps=None), continuous(method="knn", block_steps=None), \
        continuous(method="knn", block_steps=None, master_seed=6)

    # Assert
    assert first.fingerprint == again.fingerprint
    assert first.chains.equals(again.chains)
    assert not np.array_equal(first.chains.chain(0), other.chains.chain(0))


def test_single_pass_chain_seeds_are_the_seed_vector_of_the_stream() -> None:
    # Arrange
    recipe = inflow_windows()
    record = flow_record()
    sampler = DateIndexChainSampler(record, SeasonWindow.month(1), season_anchor="event")
    seeds = seed_vector(11, "Chain:primary", 18)

    # Act
    expected = [sampler.block(ticks(2001, (3, 6, 9)[c % 3], 15), 40, 5, MersenneTwister(int(seeds[c]))).indices
                for c in range(18)]

    # Assert
    for c in range(18):
        assert np.array_equal(recipe.chains.chain(c), expected[c])


@pytest.mark.parametrize("method", ["block", "stationary", "knn"])
def test_horizons_are_prefix_consistent_and_more_years_extend_fewer(method: str) -> None:
    # Arrange
    settings = {"block": {"block_steps": 7}, "stationary": {"mean_block_steps": 5.0}, "knn": {}}[method]
    short = continuous(years=4, horizon_years=2, method=method, **{"block_steps": None, **settings})
    long = continuous(years=6, horizon_years=3, method=method, **{"block_steps": None, **settings})
    more = continuous(years=8, horizon_years=2, method=method, **{"block_steps": None, **settings})

    # Assert: a longer horizon extends a shorter one step for step; more horizons extend fewer
    for c in range(2):
        head = short.chains.chain(c)
        assert np.array_equal(long.chains.chain(c)[:head.size], head)
        assert np.array_equal(more.chains.chain(c), head)


def test_full_uncertainty_realizations_extend_with_more_realizations() -> None:
    # Act
    two = continuous(mode="FullUncertainty", realizations=2, record_uncertainty=True)
    three = continuous(mode="FullUncertainty", realizations=3, record_uncertainty=True)

    # Assert
    rows = two.chains.rows
    for c in range(rows):
        assert np.array_equal(two.chains.chain(c), three.chains.chain(c))


# --------------------------------------------------------------------------------------------- #
# Season conditioning, validity, coherence
# --------------------------------------------------------------------------------------------- #

def assert_season_rule(recipe: Recipe, record: ChainRecord, window: SeasonWindow, anchor: str, method: str,
                       settings: dict[str, object]) -> int:
    """Check every chain step against the documented season rule; return the steps checked."""
    sampler = DateIndexChainSampler(record, window, season_anchor=anchor)
    events = recipe.events()
    role = next(n for n in events.names if n.startswith("chain__"))
    checked = 0
    seen: set[int] = set()
    for row in range(events.rows):
        chain_id = int(events[role][row])
        if chain_id in seen:
            continue
        seen.add(chain_id)
        indices = recipe.chains.chain(chain_id).astype(np.int64)
        start = int(events["event_start"][events[role] == chain_id].min())
        targets = start + np.arange(indices.size, dtype=np.int64) * record.step_ticks
        keys = window.keys(np.full(indices.size, start) if anchor == "event" else targets)
        assert np.all(record.valid[indices])
        for k, index in enumerate(indices.tolist()):
            if method == "block":
                block = int(settings["block_steps"])
                if k % block == 0:
                    assert index in sampler.pool(int(keys[k]), block)
                else:
                    assert index == indices[k - 1] + 1
            elif method == "stationary":
                assert (k > 0 and index == indices[k - 1] + 1) or index in sampler.pool(int(keys[k]), 1)
            elif k == 0:
                assert index in sampler.pool(int(keys[0]), 2)
            else:
                assert index - 1 in sampler.pool(int(keys[k - 1]), 2)
            checked += 1
    return checked


@pytest.mark.parametrize("method", ["block", "stationary", "knn"])
def test_event_window_steps_follow_the_month_rule_of_their_anchor(method: str) -> None:
    # Arrange
    settings = {"block": {"block_steps": 5}, "stationary": {"mean_block_steps": 4.0}, "knn": {}}[method]

    # Act
    recipe = inflow_windows(method=method, **{"block_steps": None, **settings})

    # Assert: the anchor month's pool (month +/- 1) holds every start; the whole record gap of 2003 is avoided
    checked = assert_season_rule(recipe, flow_record(), SeasonWindow.month(1), "event", method, settings)
    assert checked == 18 * 40


@pytest.mark.parametrize("method", ["block", "stationary", "knn"])
def test_horizon_steps_follow_the_day_of_year_rule_at_every_position(method: str) -> None:
    # Arrange
    settings = {"block": {"block_steps": 7}, "stationary": {"mean_block_steps": 5.0}, "knn": {}}[method]
    record = met_record().chain_record()

    # Act
    recipe = generate_continuous_met(record, years=4, horizon_years=2, master_seed=9, method=method, **settings)

    # Assert
    checked = assert_season_rule(recipe, record, SeasonWindow.day_of_year(15), "position", method, settings)
    assert checked == 2 * 730


def test_one_chain_gathers_every_series_from_the_same_record_dates() -> None:
    # Arrange: two records with their own calendars, merged on their common span
    full = met_record()
    rain = full.select(["precipitation", "temperature"]).window(None, ticks(2010, 1, 1))
    rain = RecordSeries(rain.calendar_ticks, 24.0, dict(rain.values), dict(rain.units), record_id="met",
                        default_features=("precipitation",))
    flows = full.select(["flow"]).window(ticks(2001, 1, 1), None)
    flows = RecordSeries(flows.calendar_ticks, 24.0, dict(flows.values), dict(flows.units), record_id="gauge")
    merged = align_records([rain, flows])

    # Act
    recipe = generate_continuous_met(merged, years=2, horizon_years=2, master_seed=4, method="knn")
    indices = source_indices(recipe, 0)
    values = merged.gather(indices)
    dates = merged.calendar_ticks[indices]

    # Assert: every gathered value is the value its own record holds at the chain's date
    for name, source in (("met/precipitation", rain["precipitation"]), ("met/temperature", rain["temperature"]),
                         ("gauge/flow", flows["flow"])):
        record = rain if name.startswith("met") else flows
        positions = (dates - int(record.calendar_ticks[0])) // TICKS_PER_DAY
        assert np.array_equal(values[name], source[positions])
    assert np.all(np.isfinite(values["gauge/flow"]))


def test_one_shared_chain_keeps_the_cross_correlation_independent_chains_lose() -> None:
    # Arrange
    record = met_record()
    recipe = generate_continuous_met(record, years=20, horizon_years=10, master_seed=13, method="block",
                                     block_steps=10)
    other = generate_continuous_met(record, years=20, horizon_years=10, master_seed=14, method="block",
                                    block_steps=10)
    precipitation, temperature = [], []
    independent = []
    for event in (0, 10):
        shared = record.gather(source_indices(recipe, event))
        precipitation.append(shared["precipitation"])
        temperature.append(shared["temperature"])
        independent.append(record.gather(source_indices(other, event))["temperature"])
    precipitation = np.concatenate(precipitation)
    temperature = np.concatenate(temperature)
    independent = np.concatenate(independent)
    valid = record.valid_mask()
    observed = np.corrcoef(record["precipitation"][valid], record["temperature"][valid])[0, 1]
    deseason = lambda x: x - np.convolve(x, np.ones(31) / 31, mode="same")  # noqa: E731

    # Act
    shared_r = np.corrcoef(precipitation, temperature)[0, 1]
    crossed_r = np.corrcoef(deseason(precipitation), deseason(independent))[0, 1]
    n = precipitation.size

    # Assert: the shared chain keeps the record's lag-0 dependence; anomalies under independent chains have none
    assert abs(shared_r - observed) < 5.0 * (1.0 - observed ** 2) / math.sqrt(n / 10)
    assert abs(crossed_r) < 5.0 / math.sqrt(n / 10)


# --------------------------------------------------------------------------------------------- #
# Record knowledge uncertainty
# --------------------------------------------------------------------------------------------- #

def test_full_uncertainty_variants_are_year_blocks_referenced_per_realization() -> None:
    # Act
    recipe = continuous(mode="FullUncertainty", realizations=3, record_uncertainty=True)
    record = met_record().chain_record(features=())
    column = f"variant__{RECORD_ID}"

    # Assert
    variant_ids = recipe.realizations[column].tolist()
    assert len(set(variant_ids)) == 3
    window = SeasonWindow.day_of_year(15)
    keys = window.keys(record.calendar_ticks)
    sampler = DateIndexChainSampler(record, window)
    maps = []
    for r, variant_id in enumerate(variant_ids):
        variant = recipe.chains.chain(variant_id).astype(np.int64)
        assert variant.size == record.length and np.all(record.valid[variant])
        for p in range(0, record.length, 365):
            assert variant[p] in sampler.pool(int(keys[p]), 365)
            stop = min(p + 365, record.length)
            assert np.array_equal(variant[p:stop], variant[p] + np.arange(stop - p))
        seeds = chain_generator(5, "met", variant=True).next_integers(1, INT32_MAX, 3)
        assert np.array_equal(variant, sampler.variant_map(365, MersenneTwister(int(seeds[r]))))
        maps.append(variant)
        events = np.flatnonzero(recipe.events()["realization_id"] == r)
        chain = chain_of(recipe, int(events[0]), "met")
        assert np.array_equal(source_indices(recipe, int(events[0])), variant[chain])
    assert not np.array_equal(maps[0], maps[1])


def test_predictive_variants_follow_the_knowledge_groups() -> None:
    # Act
    windows = inflow_windows(mode="Predictive", record_uncertainty=True)
    horizons = continuous(mode="Predictive", record_uncertainty=True)

    # Assert: one variant per synthetic year of windows, one per horizon, shared by the group's rows
    column = f"variant__{RECORD_ID}"
    events = windows.events()
    assert events["ku_group"].tolist() == events["year_id"].tolist()
    assert len(set(events[column].tolist())) == 6
    for group in range(6):
        assert len(set(events[column][events["ku_group"] == group].tolist())) == 1
    events = horizons.events()
    assert events["ku_group"].tolist() == [0, 0, 0, 1, 1, 1]
    variant = horizons.chains.chain(int(events[column][4])).astype(np.int64)
    assert np.array_equal(source_indices(horizons, 4), variant[chain_of(horizons, 4, "met")])


# --------------------------------------------------------------------------------------------- #
# Refusals
# --------------------------------------------------------------------------------------------- #

def short_record(months: tuple[int, ...] = (1, 2), years: int = 3, step_days: float = 1.0) -> ChainRecord:
    """Return a record that holds only the given months of each year."""
    calendar = daily_calendar(2000, years)
    if step_days != 1.0:
        calendar = calendar[0] + np.arange(calendar.size // 2, dtype=np.int64) * int(step_days * TICKS_PER_DAY)
    from stochastics.chains import month_of

    valid = np.isin(month_of(calendar), months)
    return ChainRecord(calendar, 24.0 * step_days, valid=valid, features=np.arange(calendar.size, dtype=float),
                       record_id="short")


@pytest.mark.parametrize(("call", "error", "match"), [
    (lambda: generate_inflow_record_events(ChainRecord(daily_calendar(2000, 3), 24.0), method="knn", years=2,
                                   window_steps=5, master_seed=1), ValueError, "requires a record with features"),
    (lambda: inflow_windows(block_steps=None), ValueError, "requires block_steps"),
    (lambda: inflow_windows(mean_block_steps=4.0), ValueError, "does not use"),
    (lambda: inflow_windows(method="stationary", block_steps=None, mean_block_steps=0.5), ValueError,
     "at least 1"),
    (lambda: inflow_windows(method="stationary", block_steps=None, mean_block_steps=3.0, circular=True),
     ValueError, "circular continuation requires"),
    (lambda: inflow_windows(method="other"), ValueError, "method must be one of"),
    (lambda: inflow_windows(window_steps=None), ValueError, "requires window_steps"),
    (lambda: inflow_windows(months=[13]), ValueError, "calendar months"),
    (lambda: inflow_windows(months=[3, 3]), ValueError, "repeat"),
    (lambda: inflow_windows(horizon_years=2), ValueError, "horizons structure only"),
    (lambda: inflow_windows(structure="horizons", window_steps=None, months=None, horizon_years=4), ValueError,
     "whole number of horizons"),
    (lambda: inflow_windows(structure="horizons", months=None, horizon_years=2), ValueError,
     "event-windows structure only"),
    (lambda: inflow_windows(structure="spans"), ValueError, "structure must be one of"),
    (lambda: inflow_windows(years=0), ValueError, "years must be a positive integer"),
    (lambda: inflow_windows(years=2.5), TypeError, "years must be an integer"),
    (lambda: inflow_windows(master_seed=-1), ValueError, "master_seed"),
    (lambda: inflow_windows(record_uncertainty=True), ValueError, "Predictive' or 'FullUncertainty"),
    (lambda: inflow_windows(mode="Predictive"), ValueError, "set record_uncertainty=True"),
    (lambda: inflow_windows(realizations=2), ValueError, "one realization"),
    (lambda: inflow_windows(mode="Mode3"), ValueError, "mode must be"),
    (lambda: inflow_windows(variant_block_steps=100), ValueError, "only with record_uncertainty"),
    (lambda: generate_inflow_record_events(ChainRecord(daily_calendar(2000, 3), 24.0), method="block",
                                           block_steps=3, years=2, window_steps=5, master_seed=1,
                                           mode="FullUncertainty", record_uncertainty=True), ValueError,
     "non-empty record_id"),
    (lambda: generate_inflow_record_events(short_record(), method="block", block_steps=3, years=2, window_steps=5,
                                           master_seed=1, mode="FullUncertainty", record_uncertainty=True,
                                           variant_block_steps=5000), ValueError, "shorter than one variant block"),
    (lambda: generate_inflow_record_events(short_record(), method="block", block_steps=3, years=2, window_steps=5,
                                           months=[7], master_seed=1), ValueError, "season pool of month July"),
    (lambda: generate_inflow_record_events(short_record(), method="knn", years=2, window_steps=5, months=[7],
                                           master_seed=1), ValueError, "season pool of month July"),
    (lambda: generate_continuous_met(short_record(), years=2, horizon_years=1, master_seed=1), ValueError,
     "season pool of day of year"),
    (lambda: generate_continuous_met(short_record(step_days=1.5), years=2, horizon_years=1, master_seed=1),
     ValueError, "divides a day"),
    (lambda: inflow_windows(block_steps=10 ** 6), ValueError, "must not exceed the record length"),
    (lambda: inflow_windows(grid=GridDeclaration(time_step_hours=24.0, window_steps=41,
                                                 critical_duration_hours=24.0)), ValueError, "grid.window_steps"),
    (lambda: inflow_windows(grid=GridDeclaration(time_step_hours=48.0, window_steps=20,
                                                 critical_duration_hours=48.0)), ValueError, "whole multiple"),
    (lambda: generate_inflow_record_events(np.zeros(4), method="block", block_steps=2, years=1, window_steps=2,
                                           master_seed=1), TypeError, "RecordSeries or a ChainRecord"),
    (lambda: generate_inflow_record_events(flow_record(), method="block", block_steps=2, years=1, window_steps=2,
                                           master_seed=1, features=["flow"]), ValueError, "apply to method 'knn'"),
    (lambda: generate_inflow_record_events(flow_record(), method="knn", years=1, window_steps=2, master_seed=1,
                                           features=["flow"]), ValueError, "apply to a RecordSeries"),
    (lambda: continuous(season_window="doy"), TypeError, "SeasonWindow"),
], ids=lambda value: value if isinstance(value, str) else "")
def test_invalid_configurations_are_refused_with_a_named_reason(call, error: type, match: str) -> None:
    with pytest.raises(error, match=re.escape(match)):
        call()


def test_chains_never_visit_a_gap() -> None:
    # Act: the flow gap of April 2003 lies inside the pools of the March and June windows
    recipe = inflow_windows(method="stationary", block_steps=None, mean_block_steps=20.0, years=30)
    record = flow_record()

    # Assert
    assert not record.valid.all()
    visited = np.concatenate([recipe.chains.chain(int(c)) for c in recipe.chains["chain_id"]])
    assert np.all(record.valid[visited])


# --------------------------------------------------------------------------------------------- #
# Regression: routed responses assembled by the annual-maximum measure
# --------------------------------------------------------------------------------------------- #

def toy_responses(recipe: Recipe, values: np.ndarray):
    """Return the routed responses of one target holding ``values`` per event row."""
    from stochastics.responses import ResponseMetadata, RoutedResponses

    events = recipe.events()
    metadata = ResponseMetadata(recipe.fingerprint, "toy", "", {"peak": {"units": "m3/s", "harvest": "peak"}},
                                "tests", "0")
    return RoutedResponses.from_wide(metadata, {"event_index": events["event_index"],
                                                "realization_id": events["realization_id"],
                                                "value__peak": values, "status": np.zeros(events.rows, np.int8)})


@pytest.mark.parametrize("structure", ["event-windows", "horizons"])
def test_annual_maximum_assembly_reads_the_year_maxima_of_the_routed_rows(structure: str) -> None:
    from stochastics.postprocess.assemble import assemble
    from stochastics.postprocess.measures import from_weight_scope
    from stochastics.postprocess.table import EventTable

    # Arrange: a toy model whose response is the maximum flow its row's steps visit
    if structure == "event-windows":
        recipe = inflow_windows(years=20)
    else:
        recipe = inflow_windows(structure="horizons", window_steps=None, months=None, horizon_years=5, years=20)
    record = met_record()
    events = recipe.events()
    values = np.empty(events.rows)
    for e in range(events.rows):
        flows = record.gather(source_indices(recipe, e), names="flow")["flow"]
        values[e] = flows[step_year_ids(recipe, e) == events["year_id"][e]].max()
    maxima = np.zeros(20)
    np.maximum.at(maxima, events["year_id"], values)
    levels = np.quantile(maxima, [0.1, 0.5, 0.9])
    aeps = np.array([0.5, 0.2, 0.1])

    # Act
    table = EventTable.from_recipe(recipe, toy_responses(recipe, values))
    measure = from_weight_scope(recipe.manifest.weight_scope)
    result = assemble(table, measure, levels=levels, aeps=aeps)

    # Assert: the strict fraction of years exceeding each level, and the plotting-position read of the maxima
    direct = measure.curve(maxima, levels, aeps)
    assert np.array_equal(result.aep_at_level[0], direct.aep_at_level)
    assert np.array_equal(result.level_at_aep[0], direct.level_at_aep)
    assert result.aep_at_level[0] == pytest.approx([float(np.mean(maxima > x)) for x in levels], rel=1e-12)


# --------------------------------------------------------------------------------------------- #
# Verification: the driver's event windows against independent bootstrap implementations
# --------------------------------------------------------------------------------------------- #

@cache
def driver_bootstrap(method: str) -> tuple[np.ndarray, np.ndarray]:
    """Return the replicate statistics and pooled run lengths of 2,000 driver event windows over the series."""
    x = benchmarks.series()["ar1_p06_n500"]
    calendar = ticks(2000, 1, 1) + np.arange(x.size, dtype=np.int64) * TICKS_PER_DAY
    record = ChainRecord(calendar, 24.0, record_id="benchmark")
    settings = {"method": "stationary", "mean_block_steps": float(benchmarks.MEAN_BLOCK), "circular": True} \
        if method == "stationary" else {"method": "block", "block_steps": benchmarks.MEAN_BLOCK}
    recipe = generate_inflow_record_events(record, years=benchmarks.BOOTSTRAP_REPLICATES, window_steps=x.size,
                                           months=[1], season_window=SeasonWindow.none(), master_seed=20261022,
                                           **settings)
    indices = [recipe.chains.chain(c).astype(np.int64) for c in recipe.chains["chain_id"].tolist()]
    statistics = np.array([benchmarks.replicate_statistics(x, index) for index in indices])
    runs = np.concatenate([benchmarks.run_lengths(index, x.size, method == "stationary") for index in indices])
    return statistics, np.minimum(runs, benchmarks.MAX_RUN)


@pytest.mark.parametrize("reference", benchmarks.STATIONARY_REFERENCES + benchmarks.BLOCK_REFERENCES)
def test_driver_windows_agree_in_law_with_the_reference_bootstraps(reference: str) -> None:
    # Arrange
    method = "stationary" if reference in benchmarks.STATIONARY_REFERENCES else "block"
    ours, our_runs = driver_bootstrap(method)
    references, reference_runs = benchmarks.reference_bootstrap()
    theirs = references[reference]

    # Act
    p_mean = stats.ks_2samp(ours[:, 0], theirs[:, 0]).pvalue
    p_acf = stats.ks_2samp(ours[:, 1], theirs[:, 1]).pvalue
    p_runs = stats.ks_2samp(our_runs, reference_runs[reference]).pvalue

    # Assert
    assert p_mean > benchmarks.KS_MINIMUM_P, p_mean
    assert p_acf > benchmarks.KS_MINIMUM_P, p_acf
    assert p_runs > benchmarks.KS_MINIMUM_P, p_runs
    for column in (0, 1):
        combined = math.sqrt(ours[:, column].var(ddof=1) / ours.shape[0]
                             + theirs[:, column].var(ddof=1) / theirs.shape[0])
        assert abs(ours[:, column].mean() - theirs[:, column].mean()) < benchmarks.STANDARD_ERRORS * combined


def test_gather_by_source_indices_matches_the_chain_gather_with_the_variant() -> None:
    # Arrange
    recipe = continuous(mode="FullUncertainty", realizations=2, record_uncertainty=True)
    record = met_record()
    variant = recipe.chains.chain(int(recipe.realizations[f"variant__{RECORD_ID}"][1]))

    # Act
    event = int(np.flatnonzero(recipe.events()["realization_id"] == 1)[0])
    composed = record.gather(source_indices(recipe, event))
    direct = gather(chain_of(recipe, event, "met"), dict(record.values), variant=variant)

    # Assert
    for name in record.names:
        assert np.array_equal(composed[name], direct[name], equal_nan=True)


# --------------------------------------------------------------------------------------------- #
# The guide's worked example runs
# --------------------------------------------------------------------------------------------- #

def test_the_guide_worked_example_runs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys) -> None:
    # Arrange
    guide = Path(__file__).resolve().parents[2] / "docs" / "guides" / "nonparametric-drivers.md"
    text = guide.read_text(encoding="utf-8")
    section = text[text.index("## Worked example"):]
    code = re.search(r"```python\n(.*?)```", section, re.S).group(1)
    monkeypatch.chdir(tmp_path)

    # Act
    exec(compile(code, str(guide), "exec"), {"__name__": "guide_example"})  # noqa: S102 - the committed guide

    # Assert
    out = capsys.readouterr().out
    assert "chain-inflow-events 800 rows, 800 chains" in out
    assert "annual maxima at AEP 0.5, 0.1, 0.02:" in out
