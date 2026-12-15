"""Fixed design assignments survive execution order and reject ambiguous resampling."""
import copy
import hashlib
import json
import importlib
import importlib.util

import numpy as np
import pytest


def api():
    assert importlib.util.find_spec("stochastics.sampling.plan") is not None, "sampling-plan API is missing"
    return importlib.import_module("stochastics.sampling.plan")


def make(**changes):
    kwargs = dict(design_id="rainfall-study", revision=1, master_seed=12345,
                  ku_count=4, nv_counts=[8, 8], stratum_masses=[.25, .75],
                  ku_method="LatinHypercube", nv_method="LatinHypercube",
                  ku_streams=["FrequencyCurve"], nv_streams=["Magnitude", "Patterns"],
                  seed_streams=["Runoff"], binding={"family": "fixed-quota-rainfall"})
    kwargs.update(changes)
    return api().build_sampling_plan(**kwargs)


def test_lhs_occupancy_and_independent_nv_randomization_within_each_ku():
    plan = make()
    np.testing.assert_array_equal(np.sort((plan.ku_uniforms("FrequencyCurve")*4).astype(int)), range(4))
    rows = plan.nv_uniforms("Magnitude").reshape(4, 2, 8)
    for row in rows.reshape(-1, 8):
        np.testing.assert_array_equal(np.sort((row*8).astype(int)), range(8))
    assert all(not np.array_equal(rows[0], row) for row in rows[1:])
    assert not np.array_equal(plan.nv_uniforms("Magnitude"), plan.nv_uniforms("Patterns"))


def test_replay_batch_retry_and_execution_order_keep_assignments(tmp_path):
    plan = make()
    path = tmp_path / "plan.json"
    plan.write(path)
    restored = api().SamplingPlan.read(path)
    order = [63, 0, 32, 1, 63, 17]
    assert restored.identity == plan.identity
    assert [restored.sample_id(i) for i in order] == [plan.sample_id(i) for i in order]
    np.testing.assert_array_equal(restored.nv_uniforms("Magnitude")[order], plan.nv_uniforms("Magnitude")[order])
    np.testing.assert_array_equal(restored.nv_seeds("Runoff"), plan.nv_seeds("Runoff"))
    assert len({plan.sample_id(i) for i in range(64)}) == 64
    plan.write(path)  # exact replay is idempotent
    with pytest.raises(FileExistsError):
        make(revision=2).write(path)


def test_plan_growth_and_configuration_change_require_new_identity():
    plan = make()
    assert plan.identity != make(revision=2).identity
    assert plan.identity != make(nv_counts=[9, 8]).identity
    assert plan.identity != make(binding={"family": "other"}).identity
    assert plan.to_document()["nv"]["stratum_masses"] == [.25, .75]
    with pytest.raises(KeyError):
        plan.nv_uniforms("undeclared")
    values = plan.nv_uniforms("Magnitude")
    values[:] = 0  # callers cannot mutate the persisted assignment
    assert np.any(plan.nv_uniforms("Magnitude") != 0)


def test_document_edits_and_invalid_sample_identity_refuse():
    plan = make()
    document = plan.to_document()
    document["nv"]["uniforms"]["Magnitude"][0] = .123
    with pytest.raises(ValueError, match="identity"):
        api().SamplingPlan.from_document(document)
    for bad in (-1, 64, True):
        with pytest.raises((ValueError, TypeError)):
            plan.sample_id(bad)


@pytest.mark.parametrize("changes", [
    {"ku_method": "Importance"}, {"ku_method": "Stratified"},
    {"nv_method": "AdaptiveImportance"}, {"master_seed": True},
    {"revision": 0}, {"ku_count": 0}, {"nv_counts": [0]},
    {"stratum_masses": [.2, .2]}, {"nv_streams": ["Magnitude", "Magnitude"]},
    {"seed_streams": ["Magnitude"]},
])
def test_invalid_or_deferred_designs_refuse(changes):
    with pytest.raises((ValueError, TypeError)):
        make(**changes)


def test_bootstrap_preserves_full_monte_carlo_variability_and_jackknife_deletions():
    boot = make(ku_method="Bootstrap", ku_streams=[], population_size=5, ku_count=100)
    indices = np.asarray(boot.to_document()["ku"]["resampling_indices"])
    assert indices.shape == (100, 5)
    assert np.all((indices >= 0) & (indices < 5))
    assert any(len(set(row)) < 5 for row in indices.tolist())
    jack = make(ku_method="Jackknife", ku_streams=[], population_size=4)
    assert jack.to_document()["ku"]["resampling_indices"] == [[1, 2, 3], [0, 2, 3], [0, 1, 3], [0, 1, 2]]
    with pytest.raises(ValueError):
        make(ku_method="Jackknife", ku_streams=[], population_size=5)
    with pytest.raises(ValueError):
        make(ku_method="Bootstrap", population_size=5)


def test_schema_validation_is_not_only_a_hash_check():
    plan = make()
    doc = copy.deepcopy(plan.to_document())
    doc["version"] = "99.0"
    with pytest.raises(ValueError):
        api().SamplingPlan.from_document(doc)


@pytest.mark.parametrize("edit", ["occupancy", "stream", "seed"])
def test_rehashed_documents_still_require_coherent_assignments(edit):
    doc = make().to_document()
    if edit == "occupancy":
        doc["ku"]["uniforms"]["FrequencyCurve"] = [.1]*4
    elif edit == "stream":
        doc["streams"].pop(next(iter(doc["streams"])))
    else:
        doc["streams"][next(iter(doc["streams"]))]["seed"] += 1
    doc.pop("identity")
    doc["identity"] = hashlib.sha256(json.dumps(doc, sort_keys=True, separators=(",", ":"),
                                               ensure_ascii=False, allow_nan=False).encode()).hexdigest()
    with pytest.raises(ValueError):
        api().SamplingPlan.from_document(doc)
