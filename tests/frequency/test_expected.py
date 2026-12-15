"""The ensemble summaries and the expected curve, its result and the summary's own contracts."""

from __future__ import annotations

import dataclasses
import math

import numpy as np
import pytest

from stochastics._dotnet import format_g17
from stochastics.frequency.expected import (
    REFIT_DEVIATION_WARNING_THRESHOLD,
    ExpectedCurveResult,
    default_output_aeps,
    expected_curve,
    mean_curve,
    summarize_ensemble,
)
from stochastics.frequency.fit import fit_gev_to_quantiles
from stochastics.frequency.sampler import sample_gev_parameter_sets, validity_mask
from pynumerics.distributions import GeneralizedExtremeValue, Gumbel, LogNormal, Normal

FITTED = GeneralizedExtremeValue(4.0, 1.0, -0.1)


def bits(value: float) -> int:
    """Return the IEEE bit pattern of a double."""
    return int(np.float64(value).view(np.int64))


def test_default_output_aeps_exact_grid() -> None:
    ladder = default_output_aeps()
    assert ladder.size == 39
    assert ladder[:3].tolist() == [0.99, 0.9, 0.5]
    for k in range(36):
        assert ladder[3 + k] == pytest.approx(math.pow(10.0, -1.0 - 0.2 * k), rel=1e-12)
    assert ladder[38] == pytest.approx(1e-8, abs=1e-20)


def test_expected_curve_matches_a_hand_rolled_pipeline() -> None:
    sets = sample_gev_parameter_sets(FITTED, 80.0, 1500, 321)
    aeps = default_output_aeps()
    summary = summarize_ensemble(FITTED, sets, 1.0 - aeps, valid=validity_mask(FITTED, sets))
    window = [(a, d) for a, d in zip(aeps.tolist(), summary.mean_curve.tolist()) if 1e-7 <= a <= 0.5]
    refit = fit_gev_to_quantiles([a for a, _ in window], [d for _, d in window], relative=True)
    result = expected_curve(FITTED, 80.0, 1500, 321)
    assert [bits(v) for v in result.mean_depths] == [bits(v) for v in summary.mean_curve.tolist()]
    assert (bits(result.refit_xi), bits(result.refit_alpha), bits(result.refit_kappa)) == (
        bits(refit.xi), bits(refit.alpha), bits(refit.kappa))
    assert result.failed_realizations == 0


def test_expected_curve_is_deterministic_with_a_tail_faithful_refit() -> None:
    first = expected_curve(FITTED, 100.0, 2000, 55)
    second = expected_curve(FITTED, 100.0, 2000, 55)
    assert [bits(v) for v in first.mean_depths] == [bits(v) for v in second.mean_depths]
    refit = first.refit_distribution
    aeps = first.output_aeps
    anchor = next(i for i, a in enumerate(aeps) if abs(a - 0.001) < 1e-12)
    rarest = len(aeps) - 1
    depths = first.mean_depths
    assert abs(refit.inverse_cdf(1.0 - aeps[anchor]) - depths[anchor]) / depths[anchor] < 0.06
    # The relative refit weighs the window's decades alike: the frequent end is close, and the rarest ladder row
    # (beyond the [1e-7, 0.5] window) is an extrapolation within 20 percent.
    half = next(i for i, a in enumerate(aeps) if a == 0.5)
    assert abs(refit.inverse_cdf(1.0 - aeps[half]) - depths[half]) / depths[half] < 0.15
    assert abs(refit.inverse_cdf(1.0 - aeps[rarest]) - depths[rarest]) / depths[rarest] < 0.20
    parent_tail = FITTED.inverse_cdf(1.0 - aeps[rarest])
    assert depths[rarest] > 2.0 * parent_tail and refit.inverse_cdf(1.0 - aeps[rarest]) > 2.0 * parent_tail
    assert 0.0 < first.maximum_refit_relative_deviation < 0.5


def test_tabulated_curve_is_exact_at_every_node_where_the_refit_departs() -> None:
    result = expected_curve(FITTED, 100.0, 2000, 55)
    curve = result.tabulated_curve
    refit = result.refit_distribution
    worst = 0.0
    for aep, depth in zip(result.output_aeps, result.mean_depths):
        assert curve.inverse_cdf(1.0 - aep) == pytest.approx(depth, abs=depth * 1e-12)
        assert curve.cdf(depth) == pytest.approx(1.0 - aep, abs=1e-12)
        worst = max(worst, abs(refit.inverse_cdf(1.0 - aep) - depth) / depth)
    assert worst > 0.1
    assert curve is not result.tabulated_curve


def test_small_record_length_with_a_heavy_tail_counts_failed_realizations() -> None:
    result = expected_curve(GeneralizedExtremeValue(4.0, 1.0, -0.4), 10.0, 10000, 12345)
    assert 0 < result.failed_realizations < 5000


def test_extrapolation_gate() -> None:
    with pytest.raises(ValueError, match="0.001"):
        expected_curve(FITTED, 100.0, 1000, 7, fitted_minimum_aep=0.001, fitted_maximum_aep=0.5)
    allowed = expected_curve(FITTED, 100.0, 1000, 7, allow_extrapolation_beyond_fit=True, fitted_minimum_aep=0.001,
                             fitted_maximum_aep=0.5)
    assert any("0.001" in w for w in allowed.warnings) and any("0.5" in w for w in allowed.warnings)
    with pytest.raises(ValueError):
        expected_curve(FITTED, 100.0, 1000, 7, fitted_minimum_aep=0.001)


def test_without_a_fitted_range_the_ladder_is_reported_unchecked() -> None:
    unchecked = expected_curve(FITTED, 100.0, 1000, 7)
    covered = expected_curve(FITTED, 100.0, 1000, 7, fitted_minimum_aep=1e-9, fitted_maximum_aep=0.995)
    warning = next(w for w in unchecked.warnings if "No fitted AEP range" in w)
    assert warning.startswith("Warning:")
    assert format_g17(default_output_aeps().min()) in warning
    assert not any("No fitted AEP range" in w for w in covered.warnings)
    nan_ends = expected_curve(FITTED, 100.0, 1000, 7, fitted_minimum_aep=math.nan, fitted_maximum_aep=math.nan)
    assert nan_ends.warnings == unchecked.warnings


def test_invalid_inputs_raise() -> None:
    with pytest.raises(TypeError):
        expected_curve(None, 150.0, 1000, 7)
    for arguments in ((FITTED, 9.0, 1000, 7), (FITTED, 150.0, 99, 7), (FITTED, 150.0, 1000, 0),
                      (FITTED, 150.0, 1000, 7, [0.5, math.nan])):
        with pytest.raises(ValueError):
            expected_curve(*arguments)
    with pytest.raises(ValueError, match="distinct"):
        expected_curve(FITTED, 150.0, 200, 7, [0.5, 0.1, 0.1])


@pytest.mark.parametrize("kappa", [0.6, 0.4999999])
def test_irregular_shape_error_gives_actionable_advice(kappa: float) -> None:
    with pytest.raises(RuntimeError) as failure:
        expected_curve(GeneralizedExtremeValue(4.0, 1.0, kappa), 150.0, 200, 7)
    message = str(failure.value)
    assert format_g17(kappa) in message
    for phrase in ("every record length", "fitted distribution itself", "parametric bootstrap"):
        assert phrase in message


def test_custom_ladder_keeps_the_callers_order() -> None:
    ladder = [0.01, 0.5, 0.001, 0.1]
    result = expected_curve(FITTED, 100.0, 500, 9, ladder)
    assert list(result.output_aeps) == ladder
    by_aep = dict(zip(result.output_aeps, result.mean_depths))
    assert by_aep[0.5] < by_aep[0.1] < by_aep[0.01] < by_aep[0.001]


def test_result_members_fresh_refit_round_trip_and_replace() -> None:
    aeps, depths = [0.5, 0.01], [4.5, 7.2]
    result = ExpectedCurveResult(4.1, 1.05, -0.11, aeps, depths, 0, 0.0, [])
    aeps[0], depths[0] = -1.0, -1.0
    assert result.refit_distribution.parameters.tolist() == [4.1, 1.05, -0.11]
    assert result.output_aeps[0] == 0.5 and result.mean_depths[0] == 4.5
    assert result.failed_realizations == 0 and result.maximum_refit_relative_deviation == 0.0 and result.warnings == ()
    assert result.refit_distribution is not result.refit_distribution
    full = ExpectedCurveResult(4.1, 1.05, -0.11, [0.5, 0.01, 0.001], [4.5, 7.2, 9.4], 3, 0.004, ["Warning: example."])
    assert ExpectedCurveResult.from_dict(full.to_dict()) == full
    assert dataclasses.replace(full).mean_depths[2] == 9.4


def test_summary_of_a_gumbel_ensemble() -> None:
    rows = np.array([[1000.0 + 10.0 * i, 200.0 + i] for i in range(8)])
    probabilities = np.array([0.5, 0.9, 0.99])
    summary = summarize_ensemble(Gumbel(1100.0, 210.0), rows, probabilities, alpha=0.1, record_parameter_sets=True)
    assert np.array_equal(summary.mode_curve, Gumbel(1100.0, 210.0).inverse_cdf(probabilities))
    assert np.all(summary.confidence_intervals[:, 0] < summary.confidence_intervals[:, 1])
    assert np.all(np.diff(summary.mean_curve) > 0.0)
    assert np.array_equal(summary.parameter_sets, rows)
    with pytest.raises(ValueError):
        summary.mode_curve[0] = 1.0


def test_summary_excludes_invalid_rows_and_records_them_as_nan() -> None:
    rows = np.array([[1000.0, 200.0], [1010.0, -1.0], [1020.0, 202.0]])
    summary = summarize_ensemble(Gumbel(1100.0, 210.0), rows, [0.5, 0.9], record_parameter_sets=True)
    assert np.all(np.isnan(summary.parameter_sets[1])) and np.isfinite(summary.parameter_sets[0]).all()
    reference = summarize_ensemble(Gumbel(1100.0, 210.0), rows[[0, 2]], [0.5, 0.9])
    assert np.array_equal(summary.confidence_intervals, reference.confidence_intervals)


def test_summary_guards() -> None:
    rows = np.array([[0.0, 1.0]])
    with pytest.raises(TypeError):
        summarize_ensemble(None, rows, [0.5])
    with pytest.raises(ValueError):
        summarize_ensemble(Normal(0.0, 1.0), rows, [])
    with pytest.raises(ValueError):
        summarize_ensemble(Normal(0.0, 1.0), rows, [0.5], alpha=1.0)
    with pytest.raises(RuntimeError, match="At least one sampled distribution must be non-null."):
        summarize_ensemble(Normal(0.0, 1.0), np.array([[0.0, -1.0]]), [0.5])


def test_mean_curve_of_identical_members_reproduces_the_member() -> None:
    rows = np.tile([4.0, 1.0, -0.1], (64, 1))
    probabilities = np.array([0.5, 0.9, 0.99, 0.999])
    values = mean_curve(FITTED, rows, np.ones(64, dtype=bool), probabilities)
    np.testing.assert_allclose(values, FITTED.inverse_cdf(probabilities), rtol=1e-4)


@pytest.mark.parametrize(("parent", "row"), [(GeneralizedExtremeValue(4.0, 1.0, -40.0), [4.0, 1.0, -40.0]),
                                             (LogNormal(300.0, 2.0), [300.0, 2.0])], ids=["gev_overflow", "log_normal"])
def test_mean_curve_on_a_degenerate_grid_raises_as_the_oracle_does(parent: object, row: list[float]) -> None:
    # An overflowing upper quantile makes the grid NaN (the GEV) or its lower end non-positive under
    # the log transform (the LogNormal); UncertaintyAnalysisResults then throws on its knot list.
    with pytest.raises(ValueError, match="The x list is too small. It must have at least 2 values."):
        mean_curve(parent, np.tile(row, (8, 1)), np.ones(8, dtype=bool), np.array([0.5, 0.01]))


def test_an_output_aep_whose_non_exceedance_rounds_to_one_is_refused() -> None:
    with pytest.raises(ValueError, match="rounds to 1"):
        expected_curve(FITTED, 80.0, 100, 321, [0.5, 0.01, 1e-17], allow_extrapolation_beyond_fit=True)


def test_the_refit_honours_the_frequent_end_and_warns_past_the_threshold() -> None:
    # A short record: the mean curve's tail is far heavier than any GEV over [1e-7, 0.5]. The relative refit keeps
    # the frequent end (an absolute least-squares fit in depth is 54 percent off at AEP 0.5 here) and a departure
    # beyond the documented threshold is reported.
    parent = GeneralizedExtremeValue(4.0, 1.0, -0.1)
    result = expected_curve(parent, 80.0, 2000, 7)
    half = result.output_aeps.index(0.5)
    refit_half = result.refit_distribution.inverse_cdf(0.5)
    assert abs(refit_half - result.mean_depths[half]) / result.mean_depths[half] < 0.2
    assert REFIT_DEVIATION_WARNING_THRESHOLD < result.maximum_refit_relative_deviation < 0.2
    assert any("refit departs" in w for w in result.warnings)
    long_record = expected_curve(parent, 1000.0, 2000, 7)
    assert long_record.maximum_refit_relative_deviation < REFIT_DEVIATION_WARNING_THRESHOLD
    assert not any("refit departs" in w for w in long_record.warnings)


def test_the_relative_quantile_fit_recovers_an_exact_gev() -> None:
    parent = GeneralizedExtremeValue(4.0, 1.0, -0.1)
    aeps = [0.5, 0.2, 0.1, 0.01, 1e-3, 1e-5, 1e-7]
    fit = fit_gev_to_quantiles(aeps, [parent.inverse_cdf(1.0 - a) for a in aeps], relative=True)
    assert fit.xi == pytest.approx(4.0, rel=1e-8) and fit.alpha == pytest.approx(1.0, rel=1e-8)
    assert fit.kappa == pytest.approx(-0.1, abs=1e-8) and fit.root_mean_square_error < 1e-10


# ---------------------------------------------------------------------------------------------------------------------
# Monte Carlo standard errors of the expected curve
# ---------------------------------------------------------------------------------------------------------------------


def test_standard_errors_equal_an_independent_member_by_member_computation() -> None:
    # Arrange: the kernel's own rows, evaluated member by member with fresh distributions and NumPy moments.
    sets = sample_gev_parameter_sets(FITTED, 80.0, 1500, 321)
    rows = sets[validity_mask(FITTED, sets)]
    result = expected_curve(FITTED, 80.0, 1500, 321)
    depths = np.asarray(result.mean_depths)
    exceedance = np.array([GeneralizedExtremeValue(*row).ccdf(depths) for row in rows.tolist()])
    density = np.array([GeneralizedExtremeValue(*row).pdf(depths) for row in rows.tolist()])

    # Act
    expected_se = exceedance.std(axis=0, ddof=1) / math.sqrt(rows.shape[0])
    expected_depth_se = expected_se / density.mean(axis=0)

    # Assert
    assert np.allclose(result.exceedance_standard_errors, expected_se, rtol=1e-12, atol=0.0)
    assert np.allclose(result.depth_standard_errors, expected_depth_se, rtol=1e-12, atol=0.0)
    assert np.allclose(result.relative_exceedance_standard_errors, expected_se / np.asarray(result.output_aeps),
                       rtol=1e-12, atol=0.0)


def test_standard_errors_leave_every_existing_value_unchanged() -> None:
    # Arrange: the hand-rolled pipeline of the first test, the reference for the existing fields.
    sets = sample_gev_parameter_sets(FITTED, 80.0, 1500, 321)
    aeps = default_output_aeps()
    summary = summarize_ensemble(FITTED, sets, 1.0 - aeps, valid=validity_mask(FITTED, sets))

    # Act
    result = expected_curve(FITTED, 80.0, 1500, 321)

    # Assert
    assert [bits(v) for v in result.mean_depths] == [bits(v) for v in summary.mean_curve.tolist()]
    assert len(result.exceedance_standard_errors) == len(result.output_aeps) == len(result.depth_standard_errors)
    assert all(se > 0.0 and math.isfinite(se) for se in result.exceedance_standard_errors)


def test_standard_errors_shrink_as_one_over_root_realizations() -> None:
    # Arrange
    small = expected_curve(FITTED, 100.0, 1000, 11)
    large = expected_curve(FITTED, 100.0, 16000, 11)
    node = small.output_aeps.index(0.01)

    # Act
    ratio = small.exceedance_standard_errors[node] / large.exceedance_standard_errors[node]

    # Assert: sqrt(16) = 4, within the sampling noise of the two standard deviations.
    assert 3.4 < ratio < 4.6


def test_result_with_standard_errors_round_trips_and_checks_lengths() -> None:
    # Arrange
    full = ExpectedCurveResult(4.1, 1.05, -0.11, [0.5, 0.01, 0.001], [4.5, 7.2, 9.4], 3, 0.004, [],
                               [1e-3, 2e-4, 5e-5], [0.01, 0.05, 0.2])

    # Act
    restored = ExpectedCurveResult.from_dict(full.to_dict())
    legacy = {key: value for key, value in full.to_dict().items() if not key.endswith("standard_errors")}

    # Assert
    assert restored == full
    assert ExpectedCurveResult.from_dict(legacy).exceedance_standard_errors == ()
    with pytest.raises(ValueError, match="one value per output AEP"):
        ExpectedCurveResult(4.1, 1.05, -0.11, [0.5, 0.01], [4.5, 7.2], 0, 0.0, [], [1e-3])


def test_monte_carlo_standard_errors_refuses_fewer_than_two_rows() -> None:
    # Arrange
    from stochastics.frequency.expected import monte_carlo_standard_errors

    # Act / Assert
    with pytest.raises(ValueError, match="two valid parameter rows"):
        monte_carlo_standard_errors(FITTED, np.array([[4.0, 1.0, -0.1]]), [6.0])
    with pytest.raises(ValueError, match="depths"):
        monte_carlo_standard_errors(FITTED, np.array([[4.0, 1.0, -0.1], [4.1, 1.0, -0.1]]), [])
