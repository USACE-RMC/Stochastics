"""External Poisson consumers retain every event ratio and every empty year."""
import numpy as np
import pytest
from stochastics.sampling.annual import accumulate_years, estimate_exceedance


def test_year_products_include_nonmaximum_events_and_empty_years():
    years = accumulate_years([2, 0, 1], [20, 10, 30], np.log([.2, 1.8, .2]), event_failures=[False, True, False])
    np.testing.assert_allclose(np.exp(years["log_weight"]), [.36, 1, .2])
    np.testing.assert_array_equal(years["maximum"], [20, 0, 30])
    np.testing.assert_array_equal(years["failure"], [True, False, False])
    result = estimate_exceedance(years, [15, 25])
    np.testing.assert_allclose(result["ordinary_is"], [.56 / 3, .2 / 3])
    assert result["weight_sum"] == pytest.approx(1.56)
    assert result["ordinary_is"][0] != pytest.approx(result["self_normalized_is"][0])


@pytest.mark.parametrize("counts,values,logs", [([1, -1], [], []), ([1.5], [1], [0]), ([2], [1], [0]), ([1], [np.nan], [0])])
def test_inconsistent_event_years_fail(counts, values, logs):
    with pytest.raises(ValueError):
        accumulate_years(counts, values, logs)


def test_zero_years_have_unit_weight_and_probability_estimation_needs_replicates():
    years = accumulate_years([0, 0], [], [])
    result = estimate_exceedance(years, [1])
    assert result["ordinary_is"][0] == 0
    assert result["year_ess"] == 2
    with pytest.raises(ValueError):
        estimate_exceedance(accumulate_years([0], [], []), [1])



@pytest.mark.parametrize("weights", [[1e200, 1e200], [1e-200, 1e-200], [1e200, 1],
                                      [1, 1e-200], [1, 1e200], [1e-200, 1]])
def test_annual_standard_error_preserves_representable_weight_scales(weights):
    years = {"maximum": [0, 2], "log_weight": np.log(weights)}
    result = estimate_exceedance(years, [1, 2])
    np.testing.assert_allclose(result["ordinary_is"], [weights[1]/2, 0], rtol=5e-14, atol=0)
    np.testing.assert_allclose(result["standard_error"], [weights[1]/2, 0], rtol=5e-14, atol=0)


def test_annual_safe_multicolumn_reduction_preserves_established_order():
    rng = np.random.default_rng(22)
    maxima, logs = rng.uniform(0, 10, 1000), rng.normal(0, 0.5, 1000)
    levels = np.arange(10)
    # Frozen normal-range reduction contract: preserve the original matrix layout.
    terms = np.exp(logs)[:, None] * (maxima[:, None] > levels)
    expected = terms.std(axis=0, ddof=1) / np.sqrt(len(logs))
    result = estimate_exceedance({"maximum": maxima, "log_weight": logs}, levels)
    np.testing.assert_array_equal(result["standard_error"], expected)


def test_annual_nearly_equal_tiny_weights_keep_centered_variance():
    logs = np.log([1e-153, 1.000000001e-153])
    actual_weights = np.exp(logs)
    result = estimate_exceedance({"maximum": [1, 2], "log_weight": logs}, [0])
    np.testing.assert_allclose(result["standard_error"], [abs(actual_weights[1]-actual_weights[0])/2],
                               rtol=1e-12, atol=0)


def test_self_normalized_estimate_is_scale_free_and_ordinary_overflow_is_a_value_error():
    maxima = np.array([1.0, 2.0, 3.0, 0.5])
    logs = np.log([0.5, 1.5, 1.0, 1.0])
    base = estimate_exceedance({"maximum": maxima, "log_weight": logs}, [1.5])
    np.testing.assert_allclose(base["self_normalized_is"], [2.5 / 4.0], rtol=1e-15)
    with pytest.raises(ValueError, match="representable"):
        estimate_exceedance({"maximum": maxima, "log_weight": logs + 800.0}, [1.5])
