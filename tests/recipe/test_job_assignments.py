"""Per-event jobs consume the fixed plan; numbering never changes randomness."""
from copy import deepcopy

import numpy as np
import pytest

from recipe.test_rainfall_knowledge_generator import generate
from recipe.test_sampling_plan_generator import SETTINGS
from stochastics.recipe.parquet import read_recipe, write_recipe
from stochastics.recipe.slices import write_slices


def api():
    from stochastics.sampling import jobs
    return jobs


@pytest.mark.parametrize("first", [1, 2, 17])
def test_assignment_job_replay_is_whole_recipe_in_arbitrary_order(tmp_path, first):
    recipe = generate(sampling_plan=SETTINGS)
    write_recipe(tmp_path / "recipe", recipe)
    index = write_slices(recipe, tmp_path / "slices", first_job_number=first, events_per_slice=7)
    jobs = api().JobAssignments.from_recipe(recipe, index)
    jobs.write(tmp_path / "seeds.json")
    restored = api().JobAssignments.read(tmp_path / "seeds.json")
    side_tables = read_recipe(tmp_path / "recipe", events=False)
    expected = recipe.events()
    for position in list(reversed(range(expected.rows))) + [12, 0]:
        assigned = restored.assignment(first + position, recipe=side_tables, index=index)
        assert assigned["event_index"] == position
        assert assigned["realization_id"] == position // 12
        assert assigned["sample_id"].endswith(":" + str(position))
        assert assigned["seeds"]["ReservoirUncertainty:a#0"] == int(expected["seed__ReservoirUncertainty:a#0"][position])
        rows = restored.read_job(tmp_path / "slices", first + position, recipe=side_tables, index=index)
        for name in expected.names:
            np.testing.assert_array_equal(rows.events()[name], expected[name][position:position+1])
    assert restored.identity == jobs.identity


def test_assignment_refuses_wrong_recipe_numbering_and_unbound_documents(tmp_path):
    recipe = generate(sampling_plan=SETTINGS)
    index = write_slices(recipe, tmp_path / "slices", first_job_number=1)
    jobs = api().JobAssignments.from_recipe(recipe, index)
    for number in [0, 61, True, 1.5]:
        with pytest.raises(ValueError):
            jobs.assignment(number, recipe=recipe, index=index)
    changed = generate(sampling_plan={**SETTINGS, "revision": 2})
    with pytest.raises(ValueError, match="identity"):
        jobs.assignment(1, recipe=changed, index=index)
    altered = deepcopy(jobs.to_document())
    altered["assignments"][0]["seeds"]["ReservoirUncertainty:a#0"] += 1
    with pytest.raises(ValueError, match="identity"):
        api().JobAssignments.from_document(altered)
    with pytest.raises(ValueError):
        api().JobAssignments.from_document({"event_seed": 1, "realization_seed": 2})


def test_assignment_requires_fixed_plan_and_one_positive_numbered_job_per_sample(tmp_path):
    legacy = generate()
    index = write_slices(legacy, tmp_path / "legacy", first_job_number=1)
    with pytest.raises(ValueError, match="sampling plan"):
        api().JobAssignments.from_recipe(legacy, index)
    recipe = generate(sampling_plan=SETTINGS)
    for first, size in [(0, 1), (1, 2)]:
        index = write_slices(recipe, tmp_path / f"slices-{first}-{size}", first_job_number=first, rows_per_job=size)
        with pytest.raises(ValueError):
            api().JobAssignments.from_recipe(recipe, index)


def test_assignment_refuses_recipe_slots_that_disagree_with_the_bound_plan(tmp_path):
    from stochastics.recipe import Recipe
    recipe = generate(sampling_plan=SETTINGS)
    columns = {k: np.array(v, copy=True) for k, v in recipe.events().columns.items()}
    columns["seed__ReservoirUncertainty:a#0"][0] += 1
    changed = Recipe.build(recipe.manifest, columns, realizations=recipe.realizations,
                           strata=recipe.strata, patterns=recipe.patterns, units=recipe.units, slots=recipe.slots)
    index = write_slices(changed, tmp_path / "slices", first_job_number=1)
    with pytest.raises(ValueError, match="slot"):
        api().JobAssignments.from_recipe(changed, index)


def test_assignment_persistence_retries_same_identity_and_preserves_other_document(tmp_path):
    recipe = generate(sampling_plan=SETTINGS)
    first = write_slices(recipe, tmp_path / "first", first_job_number=1)
    second = write_slices(recipe, tmp_path / "second", first_job_number=2)
    jobs = api().JobAssignments.from_recipe(recipe, first)
    path = tmp_path / "seeds.json"
    jobs.write(path)
    before = path.read_bytes()
    jobs.write(path)
    assert path.read_bytes() == before
    with pytest.raises(FileExistsError):
        api().JobAssignments.from_recipe(recipe, second).write(path)
    assert path.read_bytes() == before


def test_shared_model_uniform_group_is_preserved_by_every_job(tmp_path):
    from recipe.test_rainfall_knowledge_generator import KNOWLEDGE_SLOTS, _slots
    from stochastics.recipe import RandomSlotTable
    columns = dict(_slots(*KNOWLEDGE_SLOTS, ("StartingPool:c#0", "uniform", "event", -1, [])).columns)
    columns["group"] = ["StartingPools"] + [None] * (len(KNOWLEDGE_SLOTS) - 1) + ["StartingPools"]
    recipe = generate(sampling_plan=SETTINGS, slots=RandomSlotTable(columns))
    index = write_slices(recipe, tmp_path / "slices", first_job_number=2)
    jobs = api().JobAssignments.from_recipe(recipe, index)
    for row in range(recipe.events().rows):
        values = jobs.assignment(row + 2, recipe=recipe, index=index)["uniforms"]
        view = jobs.read_job(tmp_path / "slices", row + 2, recipe=recipe, index=index)
        for name in ["StartingPool:a#0", "StartingPool:c#0"]:
            assert view.events()["u__" + name][0] == values["StartingPools"]
