"""The starting-pool kernel: ``starting_pool`` (arrays) and ``starting_pools`` (a recipe's pool slot)."""

from __future__ import annotations

import numpy as np
import pytest

from stochastics.apply.pool import starting_pool, starting_pools
from stochastics.frequency.curve import FrequencyCurve
from stochastics.hydrograph_preparation import (
    FlowSeries,
    HydrographEntry,
    prepare_hydrograph_patterns,
    primary_source_units,
)
from pynumerics.distributions import Uniform
from stochastics.recipe import GridDeclaration, RandomSlotTable
from stochastics.recipe.volume import generate_volume_frequency
from stochastics.records import PoolDuration
from stochastics.sampling.stratify import MagnitudeStratification

TOKEN = "3f" + "0" * 60 + "a1"


def _pools() -> PoolDuration:
    """Twelve months of stages at the dyadic probabilities 0.25, 0.5, 0.75: month m holds 100+m, 110+m, 130+m."""
    months = np.arange(1, 13, dtype=np.float64)[:, None]
    stages = months + np.array([100.0, 110.0, 130.0])
    return PoolDuration(probabilities=np.array([0.25, 0.5, 0.75]), stages=stages,
                        excluded_days=np.array([], dtype="datetime64[s]"),
                        month_day_counts=np.full(12, 30, dtype=np.int64), missing_day_count=0,
                        unchecked_day_count=0, change_threshold=1.0, high_pool_days=0, record_id="pool",
                        series="elevation", units="ft")


def test_interpolation_hand_value():
    # month 1 at u 0.3125: a quarter of the way from 101 to 111 is 103.5;
    # month 12 at u 0.625: halfway from 122 to 142 is 132.
    values = starting_pool([0.3125, 0.625], [1, 12], _pools())
    assert values.tolist() == [103.5, 132.0]


def test_bounds_clamp():
    pools = _pools()
    values = starting_pool([0.0, 0.1, np.nextafter(1.0, 0.0), 1.0], [3, 3, 3, 3], pools)
    assert values.tolist() == [103.0, 103.0, 133.0, 133.0]


def test_months_are_one_based_and_batched_per_month():
    pools = _pools()
    u = np.array([0.5, 0.5, 0.5, 0.375])
    month = np.array([2, 7, 2, 7], dtype=np.int8)
    np.testing.assert_array_equal(starting_pool(u, month, pools), [112.0, 117.0, 112.0, 112.0])
    for bad in ([0, 1, 1, 1], [1, 13, 1, 1]):
        with pytest.raises(ValueError, match="month"):
            starting_pool(u, bad, pools)
    with pytest.raises(TypeError, match="month"):
        starting_pool(u, [1.0, 2.0, 3.0, 4.0], pools)
    with pytest.raises(ValueError, match="u"):
        starting_pool([0.5, 1.5, 0.5, 0.5], month, pools)
    with pytest.raises(ValueError, match="shape"):
        starting_pool(u, [1, 2], pools)
    with pytest.raises(TypeError, match="pools"):
        starting_pool(u, month, object())


def _recipe(slots: RandomSlotTable):
    """A two-bin volume recipe (first bin skipped) driving the given model slots."""
    grid = GridDeclaration(1.0, 4, 2.0)
    entry = HydrographEntry("pulse", series=FlowSeries.regular(0, 1.0, [1.0, 2.0, 4.0, 1.0]))
    patterns = prepare_hydrograph_patterns([entry], time_step_hours=1.0, window_steps=4,
                                           critical_duration_hours=2.0).to_prepared(grid, primary_source_units("In"))
    return generate_volume_frequency(
        curve=FrequencyCurve.from_distribution(Uniform(10.0, 20.0), "AverageFlow", "USCustomary", 2.0),
        magnitude=MagnitudeStratification(.1, .9, 2, "uniform", "midpoint", .5), grid=grid,
        patterns=patterns.summary, units=patterns.units, events_per_bin=4, master_seed=5,
        seasonality=[1] * 12, slots=slots)


def _slots(names, groups) -> RandomSlotTable:
    count = len(names)
    return RandomSlotTable({"slot": list(names), "kind": ["uniform"] * count, "cadence": ["event"] * count,
                            "group": list(groups), "row_count": [-1] * count, "row_weights": [[]] * count})


def _expected(events, column, pools):
    routed = events["status"] == 0
    expected = np.full(events.rows, np.nan)
    for row in np.flatnonzero(routed).tolist():
        expected[row] = float(pools.quantile(int(events["month"][row]), events[column][row]))
    return routed, expected


def test_recipe_columns_used():
    pools = _pools()
    recipe = _recipe(_slots([f"StartingPool:{TOKEN}#0", f"ReservoirUncertainty:{TOKEN}#0"], [None, None]))
    events = recipe.events()
    values = starting_pools(recipe, pools, token=f"{TOKEN}#0")
    routed, expected = _expected(events, f"u__StartingPool:{TOKEN}#0", pools)
    assert routed.any() and not routed.all()
    np.testing.assert_array_equal(values, expected)
    assert np.isnan(values[~routed]).all()
    # The array form gives the same routed values.
    np.testing.assert_array_equal(
        values[routed], starting_pool(events[f"u__StartingPool:{TOKEN}#0"][routed], events["month"][routed], pools))


def test_comonotonic_group_shares_one_uniform():
    pools = _pools()
    recipe = _recipe(_slots([f"StartingPool:{TOKEN}#0", f"StartingPool:{TOKEN}#1"], ["StartingPools"] * 2))
    first = starting_pools(recipe, pools, token=f"{TOKEN}#0")
    second = starting_pools(recipe, pools, token=f"{TOKEN}#1")
    np.testing.assert_array_equal(first, second)


def test_shared_starting_pools_slot_is_used_for_every_token():
    pools = _pools()
    recipe = _recipe(_slots(["StartingPools"], [None]))
    events = recipe.events()
    values = starting_pools(recipe, pools, token=f"{TOKEN}#0")
    _, expected = _expected(events, "u__StartingPools", pools)
    np.testing.assert_array_equal(values, expected)


def test_missing_slot_refused():
    pools = _pools()
    recipe = _recipe(_slots([f"StartingPool:{TOKEN}#0"], [None]))
    with pytest.raises(ValueError, match=f"u__StartingPool:{TOKEN}#1"):
        starting_pools(recipe, pools, token=f"{TOKEN}#1")
    with pytest.raises(TypeError, match="token"):
        starting_pools(recipe, pools, token=3)
    with pytest.raises(ValueError, match="token"):
        starting_pools(recipe, pools, token="")
    with pytest.raises(TypeError, match="recipe"):
        starting_pools(object(), pools, token=f"{TOKEN}#0")


def test_shared_slot_that_is_not_one_uniform_refused():
    pools = _pools()
    slots = RandomSlotTable({"slot": ["StartingPools"], "kind": ["seed"], "cadence": ["event"], "group": [None],
                             "row_count": [-1], "row_weights": [[]]})
    with pytest.raises(ValueError, match="StartingPools"):
        starting_pools(_recipe(slots), pools, token=f"{TOKEN}#0")
