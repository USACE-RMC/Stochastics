"""The GEV quantile fit, its result and the AEP-range check."""

from __future__ import annotations

import dataclasses
import math

import numpy as np
import pytest

from stochastics.frequency.fit import (
    KAPPA_UPPER_BOUND,
    AepRangeValidation,
    GevQuantileFitResult,
    fit_gev_to_quantiles,
    validate_aep_range,
)
from pynumerics.distributions import GeneralizedExtremeValue

LADDER_AEPS = [0.5, 0.2, 0.1, 0.04, 0.02, 0.01, 0.004, 0.002, 0.001]
"""An Atlas 14-shaped AEP ladder, frequent to rare."""


def ladder_depths(parent: GeneralizedExtremeValue, aeps: list[float]) -> list[float]:
    """Return a parent's exact quantiles at the ladder."""
    return [float(parent.inverse_cdf(1.0 - aep)) for aep in aeps]


def bits(value: float) -> int:
    """Return the IEEE bit pattern of a double."""
    return int(np.float64(value).view(np.int64))


def test_heavy_tail_exact_table_recovers_parameters_at_nine_digits() -> None:
    fit = fit_gev_to_quantiles(LADDER_AEPS, ladder_depths(GeneralizedExtremeValue(4.2, 1.1, -0.12), LADDER_AEPS))
    assert fit.xi == pytest.approx(4.2, abs=4.2e-9)
    assert fit.alpha == pytest.approx(1.1, abs=1.1e-9)
    assert fit.kappa == pytest.approx(-0.12, abs=1e-9)
    assert fit.root_mean_square_error == pytest.approx(0.0, abs=1e-9)
    assert fit.point_count == len(LADDER_AEPS)
    assert not fit.kappa_at_bound


def test_bounded_tail_exact_table_recovers_parameters_at_nine_digits() -> None:
    fit = fit_gev_to_quantiles(LADDER_AEPS, ladder_depths(GeneralizedExtremeValue(10.0, 2.5, 0.15), LADDER_AEPS))
    assert fit.xi == pytest.approx(10.0, abs=1e-8)
    assert fit.alpha == pytest.approx(2.5, abs=2.5e-9)
    assert fit.kappa == pytest.approx(0.15, abs=1e-9)


def test_gumbel_exact_table_recovers_zero_shape() -> None:
    fit = fit_gev_to_quantiles(LADDER_AEPS, ladder_depths(GeneralizedExtremeValue(6.0, 1.5, 0.0), LADDER_AEPS))
    assert fit.xi == pytest.approx(6.0, abs=6e-9)
    assert fit.alpha == pytest.approx(1.5, abs=1.5e-9)
    assert fit.kappa == pytest.approx(0.0, abs=1e-9)


def test_ascending_input_order_is_bitwise_the_same() -> None:
    depths = ladder_depths(GeneralizedExtremeValue(4.2, 1.1, -0.12), LADDER_AEPS)
    forward = fit_gev_to_quantiles(LADDER_AEPS, depths)
    reversed_ = fit_gev_to_quantiles(LADDER_AEPS[::-1], depths[::-1])
    for name in ("xi", "alpha", "kappa"):
        assert bits(getattr(forward, name)) == bits(getattr(reversed_, name))


def test_depth_scaling_is_equivariant() -> None:
    depths = ladder_depths(GeneralizedExtremeValue(4.2, 1.1, -0.12), LADDER_AEPS)
    us = fit_gev_to_quantiles(LADDER_AEPS, depths)
    si = fit_gev_to_quantiles(LADDER_AEPS, [d * 25.4 for d in depths])
    assert si.xi == pytest.approx(us.xi * 25.4, abs=abs(us.xi) * 25.4 * 1e-9)
    assert si.alpha == pytest.approx(us.alpha * 25.4, abs=us.alpha * 25.4 * 1e-9)
    assert si.kappa == pytest.approx(us.kappa, abs=1e-9)


def test_noisy_table_has_positive_rmse_near_parent() -> None:
    depths = ladder_depths(GeneralizedExtremeValue(4.2, 1.1, -0.12), LADDER_AEPS)
    depths = [d * (1.001 if i % 2 == 0 else 0.999) for i, d in enumerate(depths)]
    fit = fit_gev_to_quantiles(LADDER_AEPS, depths)
    assert 0.0 < fit.root_mean_square_error < 0.05
    assert fit.xi == pytest.approx(4.2, abs=0.1)
    assert fit.kappa == pytest.approx(-0.12, abs=0.1)


def test_refit_of_own_ladder_is_idempotent_at_nine_digits() -> None:
    first = fit_gev_to_quantiles(LADDER_AEPS, ladder_depths(GeneralizedExtremeValue(4.2, 1.1, -0.12), LADDER_AEPS))
    second = fit_gev_to_quantiles(LADDER_AEPS, ladder_depths(first.distribution, LADDER_AEPS))
    assert second.xi == pytest.approx(first.xi, abs=abs(first.xi) * 1e-9)
    assert second.alpha == pytest.approx(first.alpha, abs=first.alpha * 1e-9)
    assert second.kappa == pytest.approx(first.kappa, abs=1e-9)


def test_shape_beyond_bounds_clamps_and_flags() -> None:
    frequent = [0.8, 0.6, 0.5, 0.4, 0.3, 0.2]
    fit = fit_gev_to_quantiles(frequent, ladder_depths(GeneralizedExtremeValue(30.0, 1.0, 12.0), frequent))
    assert fit.kappa == pytest.approx(KAPPA_UPPER_BOUND, abs=1e-12)
    assert fit.kappa_at_bound


def test_records_covered_aep_range() -> None:
    fit = fit_gev_to_quantiles(LADDER_AEPS, ladder_depths(GeneralizedExtremeValue(4.2, 1.1, -0.12), LADDER_AEPS))
    assert fit.maximum_aep == 0.5
    assert fit.minimum_aep == 0.001


@pytest.mark.parametrize(("aeps", "depths"), [
    ([0.5, 0.1], [1.0, 2.0]),
    (LADDER_AEPS, [1.0, 2.0, 3.0]),
    ([0.5, 0.1, 0.0], [1.0, 2.0, 3.0]),
    ([0.5, 0.1, 1.0], [1.0, 2.0, 3.0]),
    ([0.5, 0.1, math.nan], [1.0, 2.0, 3.0]),
    ([0.5, 0.1, 0.1], [1.0, 2.0, 3.0]),
    ([0.5, 0.1, 0.01], [1.0, 2.0, 2.0]),
    ([0.5, 0.1, 0.01], [1.0, 3.0, 2.0]),
    ([0.5, 0.1, 0.01], [1.0, 2.0, math.inf]),
])
def test_invalid_inputs_raise(aeps: list[float], depths: list[float]) -> None:
    with pytest.raises(ValueError, match="^(aeps|depths): "):
        fit_gev_to_quantiles(aeps, depths)


def test_null_series_raises_type_error() -> None:
    with pytest.raises(TypeError):
        fit_gev_to_quantiles(None, [1.0, 2.0, 3.0])


def test_numpy_input_matches_list_input() -> None:
    depths = ladder_depths(GeneralizedExtremeValue(4.2, 1.1, -0.12), LADDER_AEPS)
    assert fit_gev_to_quantiles(np.array(LADDER_AEPS), np.array(depths)) == fit_gev_to_quantiles(LADDER_AEPS, depths)


def test_validate_aep_range_ladder_short_on_both_ends_names_the_onsets() -> None:
    verdict = validate_aep_range(LADDER_AEPS)
    assert not verdict.is_sufficient and verdict.frequent_end_short and verdict.rare_end_short
    assert verdict.covered_frequent_aep == 0.5
    assert verdict.covered_rare_aep == 0.001
    assert len(verdict.messages) == 2
    assert all(m.startswith("Warning:") for m in verdict.messages)
    assert any("0.5" in m for m in verdict.messages) and any("0.001" in m for m in verdict.messages)
    assert verdict.messages[0] == ("Warning: The supplied curve begins at AEP 0.5; GEV extrapolation begins there "
                                   "toward the required frequent AEP 0.90000000000000002.")


def test_validate_aep_range_full_coverage_is_sufficient() -> None:
    verdict = validate_aep_range([0.9, 0.5, 0.01, 1e-8])
    assert verdict.is_sufficient and not verdict.frequent_end_short and not verdict.rare_end_short
    assert verdict.messages == ()


def test_validate_aep_range_single_end_short() -> None:
    rare_short = validate_aep_range([0.9, 0.001], 0.9, 1e-8)
    frequent_short = validate_aep_range([0.5, 1e-8], 0.9, 1e-8)
    assert (rare_short.is_sufficient, rare_short.frequent_end_short, rare_short.rare_end_short) == (False, False, True)
    assert (frequent_short.is_sufficient, frequent_short.frequent_end_short,
            frequent_short.rare_end_short) == (False, True, False)


def test_validate_aep_range_invalid_inputs_raise() -> None:
    with pytest.raises(TypeError):
        validate_aep_range(None)
    for aeps, frequent, rare in (([], 0.9, 1e-8), ([0.5, math.nan], 0.9, 1e-8), ([0.5, 0.0], 0.9, 1e-8),
                                 ([0.5, 0.1], 1e-8, 0.9)):
        with pytest.raises(ValueError):
            validate_aep_range(aeps, frequent, rare)


def test_fit_result_captures_members_and_serves_fresh_distributions() -> None:
    result = GevQuantileFitResult(4.2, 1.1, -0.12, 0.0034, 9, False, 0.001, 0.5)
    assert (result.xi, result.alpha, result.kappa, result.root_mean_square_error) == (4.2, 1.1, -0.12, 0.0034)
    assert (result.point_count, result.kappa_at_bound, result.minimum_aep, result.maximum_aep) == (9, False, 0.001, 0.5)
    first, second = result.distribution, result.distribution
    assert first is not second
    assert second.parameters.tolist() == [4.2, 1.1, -0.12]


def test_fit_result_round_trips_exactly() -> None:
    result = GevQuantileFitResult(1.0 / 3.0, math.pi, -0.1234567890123456, 1.7e-9, 12, True, 1e-8, 0.99)
    assert GevQuantileFitResult.from_dict(result.to_dict()) == result
    assert dataclasses.replace(result) == result


def test_aep_range_validation_copies_messages_and_round_trips() -> None:
    source = ["Warning: frequent end short.", "Warning: rare end short."]
    verdict = AepRangeValidation(False, True, True, 0.5, 0.001, 0.9, 1e-8, source)
    source[0] = "mutated"
    assert verdict.messages[0] == "Warning: frequent end short."
    assert (verdict.covered_frequent_aep, verdict.covered_rare_aep) == (0.5, 0.001)
    assert (verdict.required_frequent_aep, verdict.required_rare_aep) == (0.9, 1e-8)
    assert AepRangeValidation.from_dict(verdict.to_dict()) == verdict
    clone = dataclasses.replace(verdict)
    assert clone == verdict and clone.messages[1] == verdict.messages[1]


def test_an_aep_whose_non_exceedance_rounds_to_one_is_refused() -> None:
    # 1 - 1e-17 is 1.0 in binary64: the node would sit at non-exceedance one.
    with pytest.raises(ValueError, match="rounds to 1"):
        fit_gev_to_quantiles([0.5, 0.01, 1e-17], [3.0, 6.0, 12.0])
