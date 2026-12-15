"""Explicit diagnostic cases for remaining rate contracts; not default test discovery."""
import json

import numpy as np
import pytest
import scipy
from scipy import differentiate, stats

from stochastics.transposition import rate


@pytest.fixture(autouse=True)
def versions(record_property):
    record_property("scipy", scipy.__version__)


@pytest.mark.parametrize("shape", [-2e-10, -5e-11, 0., 5e-11, 2e-10])
@pytest.mark.parametrize("arrival_rate", [.2, 20.])
@pytest.mark.parametrize("preserve", [False, True])
def test_inverse_near_shape_threshold(shape, arrival_rate, preserve, record_property):
    supported_shape = shape if preserve or abs(shape) >= 1e-10 else 0.
    external = stats.genextreme(c=-supported_shape, loc=10., scale=3.)
    expected = np.array([.05, .25, .5, .9, .99])
    depths = external.ppf(stats.poisson.pmf(0, mu=arrival_rate*expected))
    threshold, scale, actual_shape = rate.poisson_gpd_from_gev(10., 3., shape, arrival_rate,
                                                            preserve_shape=preserve)
    actual = stats.genpareto(c=actual_shape, loc=threshold, scale=scale).sf(depths)
    record_property("comparison", json.dumps({"shape": shape, "rate": arrival_rate,
        "preserve": preserve, "threshold": threshold, "scale": scale,
        "actual": actual.tolist(), "expected": expected.tolist(),
        "max_absolute_error": float(np.max(np.abs(actual-expected)))}, allow_nan=False))
    assert actual_shape == supported_shape
    np.testing.assert_allclose(actual, expected, rtol=2e-10, atol=2e-12)


@pytest.mark.parametrize("arrival_rate", [.01, 1., 20.])
def test_max_estimable_against_external_poisson(arrival_rate, record_property):
    expected = stats.poisson.sf(0, mu=arrival_rate)
    actual = rate.max_estimable_annual_aep(arrival_rate)
    record_property("comparison", json.dumps({"actual": actual, "expected": expected}))
    assert actual == pytest.approx(expected, rel=2e-10, abs=2e-14)


@pytest.mark.parametrize("arrival_rate", [.1, 1., 10.])
@pytest.mark.parametrize("probability", [.2, .5, .8])
def test_delta_mapping_against_external_numerical_derivative(arrival_rate, probability, record_property):
    derivative = differentiate.derivative(lambda p: stats.poisson.sf(0, mu=arrival_rate*p), probability,
        initial_step=.05, tolerances={"rtol": 1e-10, "atol": 1e-12})
    assert derivative.success and derivative.error <= 1e-9
    expected = float(derivative.df)*.001
    actual = rate.annual_aep_standard_error(arrival_rate, probability, .001)
    record_property("comparison", json.dumps({"actual": actual, "expected": expected,
        "derivative_error": float(derivative.error)}))
    assert actual == pytest.approx(expected, rel=1e-8, abs=1e-11)
