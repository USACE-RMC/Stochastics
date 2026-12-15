"""Known-parent cases predeclared in verification/python/fixed-plan-benchmarks.md."""
import json

import numpy as np
import pytest
import scipy
from scipy import stats

from stochastics.sampling.plan import build_sampling_plan


def record(record_property, plan, actual, target):
    record_property("scipy_version", scipy.__version__)
    record_property("plan_identity", plan.identity)
    record_property("software", json.dumps(plan.to_document()["software"], sort_keys=True))
    record_property("actual", json.dumps(actual))
    record_property("target", json.dumps(target))


@pytest.mark.parametrize("method", ["MonteCarlo", "LatinHypercube"])
def test_ku_recovers_external_normal_parent(method, record_property):
    plan = build_sampling_plan(design_id="normal-parent", revision=1, master_seed=20261028,
        ku_count=10000, nv_counts=[1], stratum_masses=[1.], ku_method=method,
        ku_streams=["x", "y"], binding={"parent": "scipy-normal-location2-scale3"})
    x, y = plan.ku_uniforms("x"), plan.ku_uniforms("y")
    sample = stats.norm(loc=2., scale=3.).ppf(x)
    actual = [float(sample.mean()), float(sample.var(ddof=1)), float(np.corrcoef(x, y)[0, 1])]
    record(record_property, plan, actual, [2., 9., 0.])
    assert abs(actual[0]-2.) <= .13
    assert abs(actual[1]-9.) <= .55
    assert abs(actual[2]) <= .06


@pytest.mark.parametrize("method", ["MonteCarlo", "LatinHypercube"])
def test_nv_recovers_external_categories_independently_for_each_ku(method, record_property):
    plan = build_sampling_plan(design_id="normal-parent", revision=1, master_seed=20261028,
        ku_count=2, nv_counts=[10000], stratum_masses=[1.], nv_method=method,
        nv_streams=["x"], binding={"parent": "scipy-categorical"})
    draws = plan.nv_uniforms("x").reshape(2, 10000)
    parent = stats.rv_discrete(values=([1, 3, 8], [.125, .25, .625]))
    frequencies = [[float(np.mean(parent.ppf(row) == value)) for value in (1, 3, 8)] for row in draws]
    correlation = float(np.corrcoef(draws)[0, 1])
    record(record_property, plan, {"probabilities": frequencies, "correlation": correlation},
           {"probabilities": [[.125, .25, .625]]*2, "correlation": 0.})
    np.testing.assert_allclose(frequencies, [[.125, .25, .625]]*2, rtol=0, atol=.025)
    assert abs(correlation) <= .06
