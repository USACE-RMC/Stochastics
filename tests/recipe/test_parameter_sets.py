"""Each event's parameter set, drawn uniformly from a small ensemble of calibrated sets, recorded model-agnostically.

The same recipe is replayed by HEC-HMS (through the basin files) and by any other model, so the draw lives in
the recipe: the event column ``parameter_set``, the ordered labels in ``inputs.parameter_set_labels``, and the stream
``ParameterSet.Event``.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from apply.test_temperature_apply import World
from recipe.test_initial_conditions import _sst
from stochastics.random import MersenneTwister, derive_seed
from stochastics.recipe.parameter_sets import PARAMETER_SET_STREAM, add_parameter_sets, parameter_set_labels
from stochastics.recipe.parquet import read_recipe, write_recipe

LABELS = ["1996_Feb", "2001_Nov", "2009_Jan", "2015_Dec", "2020_Feb", "2022_Mar"]


@pytest.fixture(scope="module")
def world() -> World:
    """The two-storm world of the temperature tests."""
    return World()


def test_each_event_draws_set_floor_u_n_from_its_stream(world: World) -> None:
    # Arrange
    recipe = _sst(world)

    # Act
    out = add_parameter_sets(recipe, LABELS)

    # Assert: the set of the event's ParameterSet.Event uniform; every set used; nothing else changes.
    events = out.events()
    assert recipe.manifest.seeds.stream_layout != "stochastics-full-uncertainty-v1"
    u = MersenneTwister(derive_seed(recipe.manifest.seeds.master_seed, PARAMETER_SET_STREAM)).next_doubles(events.rows)
    expected = np.minimum((u * 6).astype(np.int64), 5)
    routed = np.asarray(events["status"]) == 0
    assert np.asarray(events["parameter_set"]).dtype == np.int32
    assert np.array_equal(np.asarray(events["parameter_set"])[routed], expected[routed])
    assert set(np.asarray(events["parameter_set"])[routed].tolist()) == set(range(6))
    before = recipe.events()
    for name in before.columns:
        old, new = np.asarray(before[name]), np.asarray(events[name])
        assert np.array_equal(old, new, equal_nan=old.dtype.kind == "f"), name
    assert out.manifest.streams[-1].name == PARAMETER_SET_STREAM
    assert parameter_set_labels(out) == tuple(LABELS) and parameter_set_labels(recipe) is None
    assert out.manifest.configuration["parameter_sets"]["seed"]["stream_seed"] == derive_seed(
        recipe.manifest.seeds.master_seed, PARAMETER_SET_STREAM)


def test_the_draw_is_reproducible_and_moves_with_the_seed(world: World) -> None:
    recipe = _sst(world)
    first = np.asarray(add_parameter_sets(recipe, LABELS).events()["parameter_set"])
    again = np.asarray(add_parameter_sets(recipe, LABELS).events()["parameter_set"])
    other = np.asarray(add_parameter_sets(recipe, LABELS, master_seed=7).events()["parameter_set"])
    assert np.array_equal(first, again) and not np.array_equal(first, other)
    single = np.asarray(add_parameter_sets(recipe, ["only"]).events()["parameter_set"])
    assert set(single.tolist()) <= {0, -1}


def test_parameter_sets_round_trip_through_parquet(world: World, tmp_path: Path) -> None:
    out = add_parameter_sets(_sst(world), LABELS)
    write_recipe(tmp_path / "recipe", out)
    again = read_recipe(tmp_path / "recipe")
    assert np.array_equal(np.asarray(again.events()["parameter_set"]), np.asarray(out.events()["parameter_set"]))
    assert parameter_set_labels(again) == tuple(LABELS)


def test_parameter_set_refusals(world: World) -> None:
    recipe = _sst(world)
    with pytest.raises(ValueError, match="at least one"):
        add_parameter_sets(recipe, [])
    with pytest.raises(ValueError, match="twice"):
        add_parameter_sets(recipe, ["a", "a"])
    with pytest.raises(ValueError, match="label"):
        add_parameter_sets(recipe, ["a,b"])
    with pytest.raises(ValueError, match="master_seed"):
        add_parameter_sets(recipe, LABELS, master_seed=-1)
    once = add_parameter_sets(recipe, LABELS)
    with pytest.raises(ValueError, match="already"):
        add_parameter_sets(once, LABELS)
    with pytest.raises(TypeError):
        add_parameter_sets(object(), LABELS)  # type: ignore[arg-type]


def test_labels_are_checked_against_the_column(world: World) -> None:
    from dataclasses import replace

    out = add_parameter_sets(_sst(world), LABELS)
    events = out.events()
    columns = dict(events.columns)
    columns["parameter_set"] = np.where(np.arange(events.rows) == 0, 9, columns["parameter_set"]).astype(np.int32)
    broken = out._with_events(replace(out.manifest, chunks=(), members={}), columns)
    with pytest.raises(ValueError, match="outside"):
        parameter_set_labels(broken)
    columns["parameter_set"] = np.where(np.arange(events.rows) == 0, -1, out.events()["parameter_set"]).astype(np.int32)
    with pytest.raises(ValueError, match="out of its domain"):  # the recipe itself refuses a routed row without one
        out._with_events(replace(out.manifest, chunks=(), members={}), columns)
    stale = _sst(world)
    stale = stale._with_events(replace(stale.manifest, inputs={**stale.manifest.inputs, "parameter_set_labels": ["x"]},
                                       chunks=(), members={}), dict(stale.events().columns))
    with pytest.raises(ValueError, match="or neither"):
        add_parameter_sets(stale, LABELS)
