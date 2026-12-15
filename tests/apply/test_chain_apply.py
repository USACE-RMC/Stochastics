"""Gathering a nonparametric chain recipe's forcing: ``stochastics.apply.chains``.

What the tests establish, and of what kind:

- Exactness (bitwise): every gathered series and column equals the record indexed directly by the source indices
  the recipe names (``source_indices``, composed through the record variant), in PointEstimate, Predictive and
  FullUncertainty, for horizons and event windows; a daily chain refined into an hourly record equals the hourly
  record indexed by ``subdaily_indices``.
- Multi-site coherence (exact): every series and every sub-basin column is read at the same record step, so values
  that encode (site, step) decode to one record step per chain step across all sites.
- Layout (exact): the groups are one per (realization, chain), their rows ordered by ``event_start``; a horizon's
  year ids partition its steps as ``step_year_ids`` does.
- Refusals: a record whose content differs from the one the recipe was decided on, a gathered step other than the
  grid step, an unknown design, series or event.
"""

from __future__ import annotations

from functools import cache

import numpy as np
import pytest

from chains._records import TICKS_PER_HOUR, daily_calendar, ticks
from stochastics.apply.chains import ChainGroup, GatheredChain, chain_groups, gather_chain
from stochastics.recipe.chain_drivers import (
    generate_continuous_met,
    generate_inflow_record_events,
    source_indices,
    step_year_ids,
)
from stochastics.records import RecordSeries, subdaily_indices

YEARS = 8
SUBBASINS = ("north", "south", "east")


def _encoded(n: int, site: int) -> np.ndarray:
    """Return values that encode a record step and a site exactly: ``step * 8 + site`` as float64."""
    return np.arange(n, dtype=np.float64) * 8.0 + float(site)


@cache
def coded_record() -> RecordSeries:
    """Return a daily record whose every value encodes its record step and its site."""
    calendar = daily_calendar(2000, YEARS)
    n = calendar.size
    precipitation = np.column_stack([_encoded(n, s) for s in range(len(SUBBASINS))])
    rng = np.random.default_rng(5)
    feature = rng.gamma(0.6, 5.0, n)
    return RecordSeries(calendar, 24.0,
                        {"precipitation": precipitation, "temperature": _encoded(n, 3), "flow": _encoded(n, 4),
                         "feature": feature},
                        {"precipitation": "mm", "temperature": "degC", "flow": "m3/s", "feature": "mm"},
                        columns={"precipitation": SUBBASINS}, record_id="test:coded",
                        default_features=("feature",))


@cache
def hourly_record() -> RecordSeries:
    """Return the hourly twin of the coded record: each hour encodes its hourly step."""
    first = int(coded_record().calendar_ticks[0])
    n = coded_record().length * 24
    hours = first + np.arange(n, dtype=np.int64) * TICKS_PER_HOUR
    return RecordSeries(hours, 1.0, {"precipitation": np.column_stack([_encoded(n, s) for s in range(3)])},
                        {"precipitation": "mm"}, columns={"precipitation": SUBBASINS}, record_id="test:hourly")


def continuous(**overrides: object):
    """Return a small continuous met recipe over the coded record."""
    options: dict[str, object] = dict(years=4, horizon_years=2, master_seed=17)
    options.update(overrides)
    return generate_continuous_met(coded_record(), **options)


def _bits(array: np.ndarray) -> np.ndarray:
    """Return the IEEE bit patterns of a float64 array."""
    return np.ascontiguousarray(array, dtype=np.float64).view(np.uint64)


# --------------------------------------------------------------------------------------------- #
# Groups
# --------------------------------------------------------------------------------------------- #

def test_a_horizon_group_holds_its_years_in_order():
    # Arrange
    recipe = continuous()

    # Act
    groups = chain_groups(recipe)

    # Assert
    events = recipe.events()
    assert len(groups) == 2
    for group in groups:
        assert isinstance(group, ChainGroup)
        assert group.event_indices.dtype == np.int64 and group.event_indices.size == 2
        assert np.all(np.diff(group.event_starts) > 0)
        rows = events["event_index"].tolist()
        positions = [rows.index(int(e)) for e in group.event_indices]
        assert len({int(events["chain__met"][p]) for p in positions}) == 1
        assert group.chain_id == int(events["chain__met"][positions[0]])
        assert group.year_ids.tolist() == [int(events["year_id"][p]) for p in positions]
    assert sorted(int(e) for g in groups for e in g.event_indices) == list(range(events.rows))


def test_event_windows_are_one_group_per_row_and_realizations_stay_apart():
    # Arrange
    recipe = generate_inflow_record_events(coded_record(), method="block", block_steps=4, years=3, window_steps=20,
                                           months=[4, 9], master_seed=3, series="flow", mode="FullUncertainty",
                                           realizations=2, record_uncertainty=True)

    # Act
    groups = chain_groups(recipe)

    # Assert
    assert len(groups) == recipe.events().rows == 12
    assert [g.realization_id for g in groups] == [0] * 6 + [1] * 6
    assert all(g.event_indices.size == 1 for g in groups)


# --------------------------------------------------------------------------------------------- #
# Exactness and coherence
# --------------------------------------------------------------------------------------------- #

@pytest.mark.parametrize("mode", ["PointEstimate", "Predictive", "FullUncertainty"])
def test_every_gathered_series_is_the_record_indexed_by_the_recipe(mode: str):
    # Arrange
    options = {} if mode == "PointEstimate" else {"record_uncertainty": True}
    if mode == "FullUncertainty":
        options["realizations"] = 2
    recipe = continuous(mode=mode, **options)
    record = coded_record()

    for group in chain_groups(recipe):
        # Act
        gathered = gather_chain(recipe, record, group)

        # Assert
        indices = source_indices(recipe, int(group.event_indices[0]))
        assert isinstance(gathered, GatheredChain)
        assert np.array_equal(gathered.source_indices, indices)
        assert np.array_equal(gathered.indices, indices)
        assert set(gathered.values) == set(record.names)
        for name in record.names:
            assert np.array_equal(_bits(gathered.values[name]), _bits(record[name][indices]))
            assert not gathered.values[name].flags.writeable
        assert gathered.start_ticks == int(group.event_starts[0])
        assert gathered.step_hours == 24.0
        assert np.array_equal(gathered.year_ids, step_year_ids(recipe, int(group.event_indices[0])))
        assert gathered.units == dict(record.units)


def test_every_site_and_variable_is_read_at_the_same_record_step():
    # Arrange
    recipe = continuous(mode="FullUncertainty", realizations=2, record_uncertainty=True)

    for group in chain_groups(recipe):
        # Act
        gathered = gather_chain(recipe, coded_record(), group, names=["precipitation", "temperature", "flow"])

        # Assert: value = step * 8 + site, so the floor division by 8 recovers the record step of every site.
        steps = [gathered.series("precipitation", column) // 8.0 for column in SUBBASINS]
        steps += [gathered.series("temperature") // 8.0, gathered.series("flow") // 8.0]
        for site, values in enumerate(steps):
            assert np.array_equal(values, gathered.source_indices.astype(np.float64))
            if site < 3:
                assert np.array_equal(gathered.series("precipitation", SUBBASINS[site]) % 8.0,
                                      np.full(values.size, float(site)))


def test_a_daily_chain_refines_into_the_hourly_record_bitwise():
    # Arrange
    record = coded_record()
    fine = hourly_record()
    grid_recipe = continuous()
    from stochastics.recipe import GridDeclaration

    grid = GridDeclaration(time_step_hours=1.0, window_steps=grid_recipe.manifest.grid.window_steps * 24,
                           critical_duration_hours=1.0, anchor_year=2001, anchor_day_of_month=15,
                           unit_system="Metric")
    recipe = continuous(grid=grid, unit_system="Metric")

    for group in chain_groups(recipe):
        # Act
        gathered = gather_chain(recipe, record, group, fine_record=fine)

        # Assert
        coarse = source_indices(recipe, int(group.event_indices[0]))
        hourly = subdaily_indices(coarse, record, fine)
        assert np.array_equal(gathered.indices, hourly)
        assert np.array_equal(gathered.source_indices, coarse)
        assert gathered.step_hours == 1.0
        assert np.array_equal(_bits(gathered.values["precipitation"]), _bits(fine["precipitation"][hourly]))
        assert np.array_equal(gathered.year_ids, np.repeat(step_year_ids(recipe, int(group.event_indices[0])), 24))
        assert gathered.steps == grid.window_steps


def test_an_event_index_selects_its_group():
    # Arrange
    recipe = continuous()
    group = chain_groups(recipe)[1]

    # Act
    by_event = gather_chain(recipe, coded_record(), int(group.event_indices[1]), names="flow")

    # Assert
    assert by_event.group == group
    assert set(by_event.values) == {"flow"}


def test_an_inflow_window_starts_at_its_anchor_date():
    # Arrange
    recipe = generate_inflow_record_events(coded_record(), method="knn", years=2, window_steps=30, months=[5],
                                           master_seed=8, features="flow", series="flow")

    for group in chain_groups(recipe):
        # Act
        gathered = gather_chain(recipe, coded_record(), group, names="flow", features="flow", series="flow")

        # Assert
        assert gathered.start_ticks == ticks(2001, 5, 15)
        assert gathered.steps == 30
        assert np.array_equal(gathered.year_ids, np.full(30, group.year_ids[0], dtype=np.int32))


# --------------------------------------------------------------------------------------------- #
# Refusals
# --------------------------------------------------------------------------------------------- #

def test_a_record_that_differs_from_the_decided_one_is_refused():
    # Arrange
    recipe = continuous()
    record = coded_record()
    changed = RecordSeries(record.calendar_ticks, 24.0,
                           {"feature": np.where(np.arange(record.length) == 9, 1e9, record["feature"])},
                           {"feature": "mm"}, record_id="test:coded", default_features=("feature",))

    # Act / Assert
    with pytest.raises(ValueError, match="fingerprint"):
        gather_chain(recipe, changed, 0)


def test_a_gathered_step_other_than_the_grid_step_is_refused():
    # Arrange
    from stochastics.recipe import GridDeclaration

    grid = GridDeclaration(time_step_hours=1.0, window_steps=continuous().manifest.grid.window_steps * 24,
                           critical_duration_hours=1.0, anchor_year=2001, anchor_day_of_month=15,
                           unit_system="USCustomary")
    recipe = continuous(grid=grid)

    # Act / Assert
    with pytest.raises(ValueError, match="grid step"):
        gather_chain(recipe, coded_record(), 0)


def test_unknown_series_and_events_and_non_recipes_are_refused():
    # Arrange
    recipe = continuous()

    # Act / Assert
    with pytest.raises(ValueError):
        gather_chain(recipe, coded_record(), 0, names="snow")
    with pytest.raises(ValueError, match="event_index"):
        gather_chain(recipe, coded_record(), 99)
    with pytest.raises(TypeError):
        chain_groups("recipe")
    with pytest.raises(TypeError):
        gather_chain(recipe, "record", 0)


def test_a_recipe_of_another_design_is_refused():
    # Arrange
    from recipe_fixtures import mode2_recipe

    # Act / Assert
    with pytest.raises(ValueError, match="design"):
        chain_groups(mode2_recipe())
