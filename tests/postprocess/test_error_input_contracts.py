"""Refuse inputs that otherwise silently turn invalid error diagnostics into zeros/NaNs."""

import numpy as np
import pytest

from stochastics.postprocess.errors import (
    importance_sampling_standard_errors,
    kish_effective_sample_size,
)


@pytest.mark.parametrize("weights", [[1, np.inf], [np.inf], [[1, 2], [3, 4]], 1.0])
def test_kish_refuses_nonfinite_or_nonvector_weights(weights):
    with pytest.raises(ValueError, match="(?i)weight"):
        kish_effective_sample_size(weights)


@pytest.mark.parametrize("logs", [[0, np.inf], [np.inf], [[0, 1], [2, 3]], 1.0])
def test_kish_refuses_positive_infinity_or_nonvector_log_weights(logs):
    with pytest.raises(ValueError, match="(?i)weight"):
        kish_effective_sample_size(log_weights=logs)


@pytest.mark.parametrize("maxima,weights,levels", [
    ([1, 2], [1, -0.5], [1]),
    ([1, 2], [1, np.inf], [1]),
    ([1, 2], [1, np.nan], [1]),
    ([1, np.nan], [1, 1], [1]),
    ([1, np.inf], [1, 1], [1]),
    ([1, 2], [1, 1], [np.nan]),
    ([1, 2], [1, 1], [[1]]),
    ([[1, 2]], [[1, 1]], [1]),
])
def test_standard_errors_refuse_invalid_vectors(maxima, weights, levels):
    with pytest.raises(ValueError):
        importance_sampling_standard_errors(maxima, weights, levels)


def test_kish_zero_weights_and_large_finite_log_weights_remain_supported():
    assert kish_effective_sample_size([]) == 0
    assert kish_effective_sample_size([0, 0]) == 0
    assert kish_effective_sample_size(log_weights=[-np.inf, -np.inf]) == 0
    assert kish_effective_sample_size(log_weights=[1000, 1000, -np.inf]) == 2


@pytest.mark.parametrize("weight", [1e200, 1e-200, 1e160, 1e-160])
@pytest.mark.parametrize("ratio", [1.0, 2.0])
def test_finite_weight_scale_preserves_analytic_errors(weight, ratio):
    ordinary, normalized = importance_sampling_standard_errors([0, 2], [weight, ratio*weight], [1])
    np.testing.assert_allclose(ordinary, [ratio*weight/2], rtol=2e-15, atol=0)
    np.testing.assert_allclose(normalized, [np.sqrt(2)*ratio/(1+ratio)**2], rtol=2e-15, atol=0)


@pytest.mark.parametrize("weights,expected_ordinary,expected_normalized", [
    ([1e200, 1], 0.5, np.sqrt(2)*1e-200),
    ([1, 1e-200], 5e-201, np.sqrt(2)*1e-200),
    ([1e-200, 1e-300], 5e-301, np.sqrt(2)*1e-100),
    ([1, 1e200], 5e199, np.sqrt(2)*1e-200),
    ([1e-200, 1], 0.5, np.sqrt(2)*1e-200),
    ([1e-12, 1], 0.5, np.sqrt(2)*1e-12/(1+1e-12)**2),
])
def test_mixed_weight_scales_preserve_representable_tail_errors(weights, expected_ordinary, expected_normalized):
    ordinary, normalized = importance_sampling_standard_errors([0, 2], weights, [1, 2])
    np.testing.assert_allclose(ordinary, [expected_ordinary, 0], rtol=2e-15, atol=0)
    np.testing.assert_allclose(normalized, [expected_normalized, 0], rtol=2e-15, atol=0)
