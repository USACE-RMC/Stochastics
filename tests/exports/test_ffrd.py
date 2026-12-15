"""The files the cloud-compute FFRD plugins read: ``blocks.json``, ``seeds.json`` and ``failure_elevations``.

Layouts are those of the plugins Stochastics replaces, read from their sources: the seed generator
(seed-generator-plugin bedc5f7, ``internal/compute/block-generator-model.go`` and ``seed-generator-model.go``) and
the fragility sampler (fragility-curve-plugin, ``internal/actions/all-samples.go``, ``internal/compute/model.go``).
Their readers are consequences-runner (``blocks.json``) and ras-runner and ressim-runner (the per-event
``failure_elevations.json``). One event numbering is shared by every file and by ``storms.csv``.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from recipe.test_fragility import _normal_curve, _token
from stochastics.apply.fragility import failure_elevations, trigger_elevations
from stochastics.exports.ffrd import (
    FfrdBlock,
    blocks_json_text,
    ffrd_blocks,
    ffrd_event_numbers,
    ffrd_seeds,
    go_json_float_text,
    read_blocks_json,
    seeds_json_text,
    write_blocks_json,
    write_failure_elevations,
    write_seeds_json,
)
from stochastics.fragility import ResponseCurve
from stochastics.recipe import GridDeclaration, Recipe, RecipeCounts, RecipeManifest, SeedDeclaration
from stochastics.recipe.fragility import FragilityStructure, add_fragility
from stochastics.recipe.views import anchor_ticks

FIXTURES = Path(__file__).parent / "fixtures" / "ffrd"
GRID = GridDeclaration(time_step_hours=1.0, window_steps=72, critical_duration_hours=24.0)


def _recipe(year_id: list[int], years: int, *, status: list[int] | None = None, seed: int = 20261125) -> Recipe:
    """A single-pass IID recipe laid over ``years`` synthetic years; ``status`` marks unrouted rows."""
    n = len(year_id)
    states = np.zeros(n, dtype=np.int8) if status is None else np.asarray(status, dtype=np.int8)
    months = np.where(states == 0, 6, 0).astype(np.int8)
    manifest = RecipeManifest(
        design="sst-iid", mode="PointEstimate", weight_scope="iid-event", normalization="unnormalized",
        counts=RecipeCounts(1, n, 0, None, years), grid=GRID,
        seeds=SeedDeclaration("stochastics-single-pass-v1", master_seed=seed), generator="stochastics",
        generator_version="0.3.0", configuration={}, inputs={"grid_fingerprint": GRID.fingerprint},
        annualization={"arrival_rate": 1.0})
    columns = {
        "event_index": np.arange(n), "realization_id": np.zeros(n, dtype=np.int32),
        "event_in_realization": np.arange(n, dtype=np.int32), "stratum_id": np.full(n, -1, dtype=np.int32),
        "weight": np.full(n, 1.0 / n), "log_weight": np.zeros(n), "status": states,
        "month": months, "event_start": np.where(states == 0, anchor_ticks(GRID, np.full(n, 6, dtype=np.int8)), 0),
        "year_id": np.asarray(year_id, dtype=np.int32),
        "block_id": np.full(n, -1, dtype=np.int32), "draw_id": np.full(n, None, dtype=object),
        "storm_index": np.where(states == 0, 0, -1).astype(np.int32),
        "placement_index": np.where(states == 0, 0, -1).astype(np.int32),
        "multiplier": np.ones(n), "basin_average_depth": np.ones(n), "pair_index": np.arange(n)}
    return Recipe.build(manifest, columns)


# -- the shared event numbering --------------------------------------------------------------------------------------

def test_exported_numbering_counts_routed_events_only() -> None:
    # Arrange: rows 1 and 4 are sampled non-exceeding draws (status 2), never routed.
    recipe = _recipe([0, 0, 1, 1, 2, 2], 3, status=[0, 2, 0, 0, 2, 0])

    # Act
    exported = ffrd_event_numbers(recipe, numbering="exported")
    legacy = ffrd_event_numbers(recipe, numbering="event-index")

    # Assert: one number per routed event, contiguous from 1; or every row's event index plus one, unrouted
    # rows included (numbers no runner produces).
    assert exported.event_index.tolist() == [0, 2, 3, 5]
    assert exported.numbers.tolist() == [1, 2, 3, 4]
    assert legacy.event_index.tolist() == [0, 1, 2, 3, 4, 5]
    assert legacy.numbers.tolist() == [1, 2, 3, 4, 5, 6]
    with pytest.raises(ValueError, match="numbering"):
        ffrd_event_numbers(recipe, numbering="row")


# -- blocks.json ---------------------------------------------------------------------------------------------------

def test_blocks_json_of_the_seed_generator_round_trips_byte_for_byte() -> None:
    # Arrange: blocks 399 to 506 of seed-generator-plugin's own test data (a zero-count block and a realization edge).
    raw = (FIXTURES / "seed-generator-blocks-398-505.json").read_bytes()

    # Act
    blocks = read_blocks_json(raw.decode("utf-8"))

    # Assert
    assert len(blocks) == 108
    assert blocks_json_text(blocks).encode("utf-8") == raw
    empty = [block for block in blocks if block.block_event_count == 0]
    assert empty and all(block.block_event_end == block.block_event_start - 1 for block in empty)


def test_every_synthetic_year_is_a_block_including_empty_years() -> None:
    # Arrange: five years; years 2 and 4 hold no event.
    recipe = _recipe([0, 0, 1, 3, 3, 3], 5)

    # Act
    blocks = ffrd_blocks(recipe, numbering="exported")

    # Assert
    assert [(b.realization_index, b.block_index, b.block_event_count, b.block_event_start, b.block_event_end)
            for b in blocks] == [(1, 1, 2, 1, 2), (1, 2, 1, 3, 3), (1, 3, 0, 4, 3), (1, 4, 3, 4, 6), (1, 5, 0, 7, 6)]
    assert blocks_json_text(blocks) == (
        '[{"realization_index":1,"block_index":1,"block_event_count":2,"block_event_start":1,"block_event_end":2},'
        '{"realization_index":1,"block_index":2,"block_event_count":1,"block_event_start":3,"block_event_end":3},'
        '{"realization_index":1,"block_index":3,"block_event_count":0,"block_event_start":4,"block_event_end":3},'
        '{"realization_index":1,"block_index":4,"block_event_count":3,"block_event_start":4,"block_event_end":6},'
        '{"realization_index":1,"block_index":5,"block_event_count":0,"block_event_start":7,"block_event_end":6}]')


def test_blocks_cover_the_exported_numbers_as_consequences_runner_reads_them() -> None:
    # Arrange: unrouted rows in years 0 and 2.
    recipe = _recipe([0, 0, 1, 2, 2, 2, 4], 5, status=[0, 2, 0, 2, 0, 0, 0])
    numbers = ffrd_event_numbers(recipe, numbering="exported").numbers.tolist()

    # Act: consequences-runner iterates block_event_start..block_event_end of every block of a realization.
    blocks = ffrd_blocks(recipe, numbering="exported")
    seen = [n for block in blocks for n in range(block.block_event_start, block.block_event_end + 1)]

    # Assert: each exported event once, in order.
    assert seen == numbers == [1, 2, 3, 4, 5]


def test_blocks_refusals() -> None:
    with pytest.raises(ValueError, match="synthetic years"):
        ffrd_blocks(_recipe([-1, -1], 0), numbering="exported")
    with pytest.raises(ValueError, match="order"):
        ffrd_blocks(_recipe([1, 0], 2), numbering="exported")
    with pytest.raises(ValueError):
        FfrdBlock(1, 1, 2, 5, 5)


def test_write_blocks_json(tmp_path: Path) -> None:
    path = write_blocks_json(_recipe([0, 1], 2), tmp_path / "out" / "blocks.json", numbering="exported")
    assert json.loads(path.read_bytes())[1]["block_event_start"] == 2


# -- seeds.json ----------------------------------------------------------------------------------------------------

def test_seeds_follow_the_generators_cadence() -> None:
    # Arrange
    recipe = _recipe([0, 0, 0, 1, 2, 2], 3)
    plugins = ["ressim-runner", "fragilitycurveplugin", "hms-runner"]

    # Act
    seeds = ffrd_seeds(recipe, plugins, master_seed=4321, numbering="exported")

    # Assert: one entry per exported event; event seeds differ, block seeds constant in a block, realization
    # seeds constant in the realization; every seed a non-negative int63.
    assert len(seeds) == 6
    for plugin in plugins:
        events = [entry[plugin]["event_seed"] for entry in seeds]
        blocks = [entry[plugin]["block_seed"] for entry in seeds]
        realizations = {entry[plugin]["realization_seed"] for entry in seeds}
        assert len(set(events)) == 6
        assert blocks[0] == blocks[1] == blocks[2] and len({blocks[0], blocks[3], blocks[4]}) == 3
        assert blocks[4] == blocks[5] and len(realizations) == 1
        assert all(0 <= value < 2 ** 63 for value in events + blocks + list(realizations))
    assert seeds[0]["hms-runner"]["event_seed"] != seeds[0]["ressim-runner"]["event_seed"]
    assert ffrd_seeds(recipe, plugins, master_seed=4321, numbering="exported") == seeds
    assert ffrd_seeds(recipe, plugins, master_seed=4322, numbering="exported") != seeds


def test_seeds_json_is_the_generators_layout() -> None:
    # Arrange
    recipe = _recipe([0, 1], 2)
    seeds = ffrd_seeds(recipe, ["zeta", "alpha"], master_seed=1, numbering="exported")

    # Act
    text = seeds_json_text(seeds)

    # Assert: compact, plugins sorted as Go writes a map, the seed fields in struct order.
    document = json.loads(text)
    assert list(document[0]) == ["seeds"]
    assert list(document[0]["seeds"]) == ["alpha", "zeta"]
    assert list(document[0]["seeds"]["alpha"]) == ["event_seed", "block_seed", "realization_seed"]
    assert " " not in text and text.startswith('[{"seeds":{"alpha":{"event_seed":')
    assert document[1]["seeds"]["zeta"]["event_seed"] == seeds[1]["zeta"]["event_seed"]


def test_seeds_refusals(tmp_path: Path) -> None:
    recipe = _recipe([0], 1)
    with pytest.raises(ValueError, match="plugins"):
        ffrd_seeds(recipe, [], master_seed=1, numbering="exported")
    with pytest.raises(ValueError, match="twice"):
        ffrd_seeds(recipe, ["a", "a"], master_seed=1, numbering="exported")
    with pytest.raises(ValueError, match="master_seed"):
        ffrd_seeds(recipe, ["a"], master_seed=-1, numbering="exported")
    path = write_seeds_json(recipe, ["a"], tmp_path / "seeds.json", master_seed=1, numbering="exported")
    assert json.loads(path.read_bytes())[0]["seeds"]["a"]["event_seed"] >= 0


# -- failure elevations --------------------------------------------------------------------------------------------

def test_go_json_float_text_is_go_encoding_json() -> None:
    assert go_json_float_text(100.0) == "100"
    assert go_json_float_text(100.87824735121977) == "100.87824735121977"
    assert go_json_float_text(-0.5) == "-0.5"
    assert go_json_float_text(1e-7) == "1e-7"
    assert go_json_float_text(0.000001) == "0.000001"
    assert go_json_float_text(1e21) == "1e+21"
    assert go_json_float_text(123456789012345680000.0) == "123456789012345680000"
    with pytest.raises(ValueError):
        go_json_float_text(float("inf"))


def _fragile(year_id: list[int], years: int, status: list[int] | None = None):
    """Two structures on a recipe: a dam that always can fail and a levee that fails with probability 0.6."""
    dam = FragilityStructure(_token("dam"), _normal_curve(140.0, 30.0, "dam"))
    levee = FragilityStructure(_token("levee"), ResponseCurve([100.0, 200.0], [0.0, 0.6], load_units="ft",
                                                              structure="levee"))
    recipe = add_fragility(_recipe(year_id, years, status=status), [dam, levee])
    return recipe, dam, levee


def test_failure_elevations_are_the_trigger_kernels_values() -> None:
    # Arrange
    recipe, dam, levee = _fragile(list(range(40)), 40, status=[2 if k % 7 == 3 else 0 for k in range(40)])
    triggers = trigger_elevations(recipe)

    # Act
    table = failure_elevations(recipe, {levee.token: "LeveeA", dam.token: "Dam1"})

    # Assert: the routed events, locations in the order given, a never-fail year at the curve's highest load.
    routed = np.asarray(recipe.events()["status"]) == 0
    assert table.locations == ("LeveeA", "Dam1")
    assert table.event_index.tolist() == np.flatnonzero(routed).tolist()
    assert np.array_equal(table.values[:, 1], triggers[dam.token][routed])
    levee_triggers = triggers[levee.token][routed]
    never = np.isposinf(levee_triggers)
    assert never.any() and (~never).any()
    assert np.array_equal(table.values[~never, 0], levee_triggers[~never])
    assert np.all(table.values[never, 0] == 200.0)
    assert np.array_equal(table.no_failure[:, 0], never) and not table.no_failure[:, 1].any()


def test_failure_elevations_no_failure_rules() -> None:
    recipe, dam, levee = _fragile(list(range(40)), 40)
    locations = {dam.token: "Dam1", levee.token: "LeveeA"}
    given = failure_elevations(recipe, locations, no_failure={levee.token: 999.0, dam.token: 500.0})
    assert np.all(given.values[given.no_failure[:, 1], 1] == 999.0)
    with pytest.raises(ValueError, match="cannot fail"):
        failure_elevations(recipe, locations, no_failure="refuse")
    with pytest.raises(ValueError, match="no_failure"):
        failure_elevations(recipe, locations, no_failure={dam.token: 1.0})
    with pytest.raises(ValueError, match="location"):
        failure_elevations(recipe, {dam.token: "a,b"})
    with pytest.raises(ValueError, match="twice"):
        failure_elevations(recipe, {dam.token: "X", levee.token: "X"})
    with pytest.raises(ValueError, match="carry"):
        failure_elevations(recipe, {_token("other"): "X"})


def test_failure_elevation_files_are_the_fragility_plugins(tmp_path: Path) -> None:
    # Arrange: routed events 1, 2 and 4 of five; elevations chosen to show Go's number text.
    recipe, dam, levee = _fragile([0, 0, 1, 2, 2], 3, status=[0, 0, 2, 0, 0])
    table = failure_elevations(recipe, {dam.token: "2", levee.token: "levee1"}, no_failure={levee.token: 1.0,
                                                                                             dam.token: 1.0})
    table = type(table)(table.event_index, table.locations,
                        np.array([[100.87824735121977, 1.0], [100.0, 1e-7], [150.25, 210.0], [0.5, 2.0]]),
                        table.no_failure)

    # Act
    written = write_failure_elevations(tmp_path, recipe, table, numbering="exported")

    # Assert: the CSV, every line ending in LF; one compact JSON per event under its exported number.
    csv_text = (tmp_path / "system-response" / "failure_elevations.csv").read_bytes().decode("utf-8")
    assert csv_text == ("event_number,2,levee1\n1,100.87824735121977,1\n2,100,1e-07\n3,150.25,210\n4,0.5,2\n")
    first = (tmp_path / "event-data" / "1" / "system-response" / "failure_elevations.json").read_bytes()
    assert first == b'{"results":[{"location":"2","failure_elevation":100.87824735121977},' \
                    b'{"location":"levee1","failure_elevation":1}]}'
    second = (tmp_path / "event-data" / "2" / "system-response" / "failure_elevations.json").read_bytes()
    assert second == b'{"results":[{"location":"2","failure_elevation":100},' \
                     b'{"location":"levee1","failure_elevation":1e-7}]}'
    # ras-runner decodes the documented example and ours alike.
    example = json.loads('{"results":[\n    {"location":"2","failure_elevation":100.87824735121977}\n    ]}')
    assert json.loads(first)["results"][0] == example["results"][0]
    assert len(written.event_files) == 4
    sidecar = json.loads((tmp_path / "system-response" / "failure_elevations.no-failure.json").read_bytes())
    assert sidecar["numbering"] == "exported"


def test_seed_streams_are_registered_rows() -> None:
    from stochastics.exports.ffrd import seed_stream_name
    from stochastics.streams import resolve

    for cadence in ("event", "block", "realization"):
        name = seed_stream_name("consequences_clear-creek", cadence)
        spec = resolve(name)
        assert spec.pattern == f"CloudCompute:{{name}}/{cadence.capitalize()}"
        assert (spec.table, spec.owner, spec.status) == ("diagnostic", "forcing", "normative")
    with pytest.raises(ValueError):
        seed_stream_name("a b", "event")


def test_every_ffrd_writer_takes_the_numbering_explicitly(tmp_path: Path) -> None:
    # storms.csv defaults to the event-index numbering; a default here could disagree with it silently.
    recipe = _recipe([0, 1], 2)
    with pytest.raises(TypeError, match="numbering"):
        ffrd_blocks(recipe)  # type: ignore[call-arg]
    with pytest.raises(TypeError, match="numbering"):
        ffrd_seeds(recipe, ["a"], master_seed=1)  # type: ignore[call-arg]
    with pytest.raises(TypeError, match="numbering"):
        ffrd_event_numbers(recipe)  # type: ignore[call-arg]
    with pytest.raises(TypeError, match="numbering"):
        write_blocks_json(recipe, tmp_path / "b.json")  # type: ignore[call-arg]
    with pytest.raises(TypeError, match="numbering"):
        write_seeds_json(recipe, ["a"], tmp_path / "s.json", master_seed=1)  # type: ignore[call-arg]
    with pytest.raises(TypeError, match="numbering"):
        write_failure_elevations(tmp_path, recipe, None)  # type: ignore[call-arg]


def test_location_and_plugin_names_are_quoted_as_go_encoding_json(tmp_path: Path) -> None:
    from stochastics.exports.ffrd import _go_json_string

    assert _go_json_string("Dam1") == '"Dam1"'
    assert _go_json_string("Lévee") == '"Lévee"'
    assert _go_json_string("a<b>&c") == r'"a\u003cb\u003e\u0026c"'
    assert _go_json_string("x" + chr(0x2028)) == r'"x\u2028"'
    assert json.loads(_go_json_string("a<b>&c")) == "a<b>&c"
