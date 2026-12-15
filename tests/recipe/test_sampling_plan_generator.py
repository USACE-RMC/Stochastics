"""Recipes consume explicit assignments and preserve the established default path."""
from dataclasses import replace

import numpy as np
import pytest

from stochastics.sampling.plan import SamplingPlan
from stochastics.sampling.stratify import MagnitudeStratification
from recipe.test_rainfall_generator import generate
from recipe.test_rainfall_knowledge_generator import generate as knowledge_recipe

SETTINGS = {"design_id": "run-plan", "revision": 1, "ku_method": "LatinHypercube", "nv_method": "LatinHypercube"}


def test_point_recipe_uses_persisted_lhs_and_replays_exactly():
    magnitude = MagnitudeStratification(.1, .9, 2, "uniform", "uniform_in_probability")
    recipe = generate(magnitude=magnitude, events_per_bin=8, sampling_plan=SETTINGS)
    assert recipe.manifest.seeds.stream_layout == "stochastics-plan-v1"
    plan = SamplingPlan.from_document(recipe.manifest.inputs["sampling_plan"])
    uniforms = plan.nv_uniforms("Magnitude")
    # Literal uniform bins [.1,.5] and [.5,.9]; expected from the documented affine law.
    expected = np.concatenate([.1+.4*uniforms[:8], .5+.4*uniforms[8:]])
    np.testing.assert_allclose(recipe.events()["nonexceedance"], expected, rtol=0, atol=1e-15)
    np.testing.assert_array_equal(recipe.events()["weight"], np.full(16, 1/16))
    replay = generate(magnitude=magnitude, events_per_bin=8, sampling_plan=plan)
    assert replay.fingerprint == recipe.fingerprint
    assert generate().manifest.seeds.stream_layout == "stochastics-single-pass-v1"


def test_recipe_refuses_plan_for_other_inputs_seed_or_allocation():
    recipe = generate(sampling_plan=SETTINGS)
    plan = SamplingPlan.from_document(recipe.manifest.inputs["sampling_plan"])
    for changes in ({"events_per_bin": 3}, {"master_seed": 7}, {"seasonality": [1]*12}):
        with pytest.raises(ValueError, match="plan"):
            generate(sampling_plan=plan, **changes)


def test_full_knowledge_uses_plan_percentiles_rows_and_seed_assignments():
    recipe = knowledge_recipe(sampling_plan=SETTINGS)
    plan = SamplingPlan.from_document(recipe.manifest.inputs["sampling_plan"])
    np.testing.assert_array_equal(recipe.realizations["pct__ReservoirSrf:a#0"], plan.ku_uniforms("ReservoirSrf:a#0"))
    np.testing.assert_array_equal(recipe.events()["seed__ReservoirUncertainty:a#0"],
                                  plan.nv_seeds("ReservoirUncertainty:a#0"))
    rows = plan.nv_uniforms("Magnitude").reshape(5, 3, 4)
    assert all(not np.array_equal(rows[0], row) for row in rows[1:])
    # Existing importance semantics survive plan assignment and recipe persistence.
    for r in range(5):
        assert np.all(recipe.events()["weight"][recipe.events()["realization_id"] == r] > 0)
    assert knowledge_recipe(sampling_plan=plan).fingerprint == recipe.fingerprint


def test_plan_ku_method_controls_stream_declaration_independently_of_legacy_default():
    recipe = knowledge_recipe(sampling_plan={**SETTINGS, "ku_method": "MonteCarlo"})
    names = {s.name for s in recipe.manifest.streams}
    assert "Epistemic:ReservoirSrf:a#0" in names
    assert "Epistemic" not in names


def test_plan_layout_requires_valid_plan_and_rejects_predictive_flattening():
    recipe = generate(sampling_plan=SETTINGS)
    with pytest.raises(ValueError, match="plan"):
        replace(recipe.manifest, inputs={k: v for k, v in recipe.manifest.inputs.items() if k != "sampling_plan"})
    with pytest.raises(ValueError, match="Predictive"):
        knowledge_recipe(mode="Predictive", realizations=None, sampling_plan=SETTINGS)


def test_secondary_expansion_cannot_add_undeclared_randomness_to_fixed_plan():
    from stochastics.recipe.secondaries import SeasonalSecondary, add_secondaries
    from stochastics.chains import ChainRecord
    recipe = generate(sampling_plan=SETTINGS)
    calendar = 630822816000000000 + np.arange(2*365*24, dtype=np.int64)*36000000000
    record = ChainRecord(calendar, 1., features=np.ones((calendar.size, 1)))
    secondary = SeasonalSecondary("a"*64+"#0", "block", record, block_steps=4)
    with pytest.raises(ValueError, match="sampling plan"):
        add_secondaries(recipe, [secondary])


def test_sst_fixed_quota_uses_plan_assignments_and_keeps_mass_and_slots():
    from stochastics.recipe import GridDeclaration, RandomSlotTable
    from stochastics.recipe.sst import generate_sst_fixed_quota
    from stochastics.transposition.designs import UniformTranspositionDesign
    from stochastics.transposition.kernels import ResponseKernels
    from stochastics.geometry import valid_placements
    from transposition.test_external_package_oracles import one_cell_catalog
    catalog, cell = one_cell_catalog([1., 2., 3., 4.], [40.]*4)
    kernels = ResponseKernels(catalog, cell, valid_placements(cell, cell), [cell]).prepare()
    slots = RandomSlotTable({"slot": ["Runoff"], "kind": ["seed"], "cadence": ["event"],
                            "group": [None], "row_count": [-1], "row_weights": [[]]})
    kwargs = dict(grid=GridDeclaration(1., 2, 1., unit_system="Metric"), events_per_stratum=8,
                  master_seed=12345, mode="FullUncertainty", realizations=3, slots=slots)
    recipe = generate_sst_fixed_quota(UniformTranspositionDesign(2), catalog, kernels,
                                      sampling_plan=SETTINGS, **kwargs)
    plan = SamplingPlan.from_document(recipe.manifest.inputs["sampling_plan"])
    np.testing.assert_array_equal(recipe.events()["seed__Runoff"], plan.nv_seeds("Runoff"))
    for r in range(3):
        assert recipe.events()["weight"][recipe.events()["realization_id"] == r].sum() == pytest.approx(1.)
    replay = generate_sst_fixed_quota(UniformTranspositionDesign(2), catalog, kernels, sampling_plan=plan, **kwargs)
    assert replay.fingerprint == recipe.fingerprint
