"""The seasonal whole-year layout: ``seasonal_whole_year_layout``.

Synthetic years cycle through the record's water years as in ``whole_year_layout``. Each storm of a year's water year
enters that year a Poisson(``Y * storm_rates[j]``) number of times, ``Y`` the number of record water years, so over a
cycle each storm's expected count a year is its target-law rate and a year's storms all come from one record year.
"""

from __future__ import annotations

import numpy as np
import pytest

from stochastics.random import generator
from stochastics.recipe.sst import (
    SEASONAL_WHOLE_YEARS_STREAM,
    seasonal_whole_year_layout,
    whole_year_layout,
)
from stochastics.streams import resolve

STORM_YEARS = np.array([2001, 2001, 2002, 1999, 2003, 2003, 2003, 2002])
WATER_YEARS = np.array([2001, 2002, 2003])
RATES = np.array([0.4, 1.1, 0.2, 5.0, 0.7, 0.05, 1.6, 0.9])  # storm 3 lies outside the record


def _reference(storm_years, water_years, storm_rates, cycles, seed):
    """The documented draw: per cycle and water year in order, Poisson counts of the water year's storms in index order."""
    rng = generator(int(seed), SEASONAL_WHOLE_YEARS_STREAM)
    members = [np.flatnonzero(storm_years == w) for w in water_years.tolist()]
    storms, year_id = [], []
    for c in range(cycles):
        for k, m in enumerate(members):
            counts = rng.poisson(water_years.size * storm_rates[m])
            storms.append(np.repeat(m, counts))
            year_id.append(np.full(int(counts.sum()), c * water_years.size + k))
    return np.concatenate(storms), np.concatenate(year_id), np.tile(water_years, cycles)


def test_the_layout_is_the_documented_draw() -> None:
    # Act
    storms, year_id, water = seasonal_whole_year_layout(STORM_YEARS, WATER_YEARS, RATES, cycles=4, master_seed=7)

    # Assert
    expected = _reference(STORM_YEARS, WATER_YEARS, RATES, 4, 7)
    assert np.array_equal(storms, expected[0]) and np.array_equal(year_id, expected[1]) and np.array_equal(water, expected[2])
    assert storms.dtype == np.int64 and year_id.dtype == np.int64


def test_every_event_keeps_its_storms_water_year_and_storms_outside_the_record_never_enter() -> None:
    # Act
    storms, year_id, water = seasonal_whole_year_layout(STORM_YEARS, WATER_YEARS, RATES, cycles=20, master_seed=3)

    # Assert
    assert np.array_equal(water[year_id], STORM_YEARS[storms])
    assert not np.any(storms == 3)
    assert np.all(np.diff(year_id) >= 0)
    assert water.size == 20 * WATER_YEARS.size


def test_each_storms_count_a_year_is_its_rate() -> None:
    # Arrange
    cycles = 20_000

    # Act
    storms, _, water = seasonal_whole_year_layout(STORM_YEARS, WATER_YEARS, RATES, cycles=cycles, master_seed=11)

    # Assert: a storm's mean count a synthetic year is its rate, within five standard errors of a Poisson mean
    years = water.size
    for j in np.flatnonzero(np.isin(STORM_YEARS, WATER_YEARS)):
        mean = np.count_nonzero(storms == j) / years
        se = np.sqrt(WATER_YEARS.size * RATES[j] / cycles) / WATER_YEARS.size
        assert abs(mean - RATES[j]) < 5 * se


def test_unit_rates_at_one_storm_a_record_year_reproduce_the_whole_layout_in_mean() -> None:
    # Arrange: a rate of 1/Y per storm is one expected appearance in its own year, the whole layout's count
    rates = np.full(STORM_YEARS.size, 1.0 / WATER_YEARS.size)

    # Act
    storms, _, water = seasonal_whole_year_layout(STORM_YEARS, WATER_YEARS, rates, cycles=5_000, master_seed=5)
    whole, _, _ = whole_year_layout(STORM_YEARS, WATER_YEARS, 5_000 * 7)

    # Assert
    assert water.size == 5_000 * WATER_YEARS.size
    assert abs(storms.size - whole.size) < 5 * np.sqrt(whole.size)


def test_the_same_seed_repeats_and_another_seed_differs() -> None:
    # Act
    a = seasonal_whole_year_layout(STORM_YEARS, WATER_YEARS, RATES, cycles=6, master_seed=9)
    b = seasonal_whole_year_layout(STORM_YEARS, WATER_YEARS, RATES, cycles=6, master_seed=9)
    c = seasonal_whole_year_layout(STORM_YEARS, WATER_YEARS, RATES, cycles=6, master_seed=10)

    # Assert
    assert all(np.array_equal(x, y) for x, y in zip(a, b, strict=True))
    assert not np.array_equal(a[0], c[0])


@pytest.mark.parametrize(("kwargs", "match"), [
    ({"storm_rates": RATES[:-1]}, "storm_rates"),
    ({"storm_rates": np.where(np.arange(8) == 2, -0.1, RATES)}, "storm_rates"),
    ({"storm_rates": np.where(np.arange(8) == 2, np.nan, RATES)}, "storm_rates"),
    ({"cycles": 0}, "cycles"),
    ({"master_seed": -1}, "master_seed"),
])
def test_bad_inputs_are_refused(kwargs, match) -> None:
    # Arrange
    args = {"storm_rates": RATES, "cycles": 2, "master_seed": 1} | kwargs

    # Act / Assert
    with pytest.raises(ValueError, match=match):
        seasonal_whole_year_layout(STORM_YEARS, WATER_YEARS, **args)


def test_a_cycle_without_events_is_refused() -> None:
    # Act / Assert
    with pytest.raises(ValueError, match="no events"):
        seasonal_whole_year_layout(STORM_YEARS, WATER_YEARS, np.zeros(STORM_YEARS.size), cycles=2, master_seed=1)


def test_the_stream_is_registered() -> None:
    # Act / Assert
    assert resolve(SEASONAL_WHOLE_YEARS_STREAM).status == "normative"
