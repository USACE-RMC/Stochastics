"""The Atlas 14 width-matching record-length solve, its options, result and width diagnostics."""

from __future__ import annotations

import dataclasses
import math

import numpy as np
import pytest

from stochastics._dotnet import format_g17
from stochastics.frequency.enums import FrequencyUncertaintyMethod, ParameterDrawDesign
from stochastics.frequency.record_length import (
    ASSUMED_EQUIVALENT_RECORD_LENGTH,
    EquivalentRecordLengthOptions,
    EquivalentRecordLengthResult,
    WidthDiagnosticRow,
    solve_equivalent_record_length,
)
from stochastics.frequency.sampler import sample_gev_parameter_sets, sample_parameter_sets, validity_mask
from pynumerics.distributions import GeneralizedExtremeValue
from pynumerics.statistics import percentile

BOUND_AEPS = [0.5, 0.1, 0.01, 0.001]
"""The bound-table rows of the solve tests, frequent to rare."""


def bits(value: float) -> int:
    """Return the IEEE bit pattern of a double."""
    return int(np.float64(value).view(np.int64))


def make_bound_table(fitted: GeneralizedExtremeValue, record_length: float,
                     options: EquivalentRecordLengthOptions) -> tuple[list[float], list[float]]:
    """Build bounds whose widths equal the sampler's own spread at a known record length, on the solver's pool."""
    pool = sample_gev_parameter_sets(fitted, options.minimum_record_length, options.realizations, options.seed)
    mask = validity_mask(fitted, pool)
    sets = sample_gev_parameter_sets(fitted, record_length, options.realizations, options.seed)
    lower, upper = [], []
    for aep in BOUND_AEPS:
        quantiles = [float(GeneralizedExtremeValue(*row).inverse_cdf(1.0 - aep)) for row in sets[mask].tolist()]
        center = float(fitted.inverse_cdf(1.0 - aep))
        width = percentile(quantiles, 0.95) - percentile(quantiles, 0.05)
        lower.append(center - width / 2.0)
        upper.append(center + width / 2.0)
    return lower, upper


def test_pool_refix_pass_succeeds() -> None:
    fitted = GeneralizedExtremeValue(4.0, 1.0, -0.3)
    sets = sample_gev_parameter_sets(fitted, 30.0, 100, 2)
    lower, upper = [], []
    for aep in BOUND_AEPS:
        quantiles = sorted(float(GeneralizedExtremeValue(*row).inverse_cdf(1.0 - aep)) for row in sets.tolist() if row[1] > 0.0)
        lower.append(percentile(quantiles, 0.05, data_is_sorted=True))
        upper.append(percentile(quantiles, 0.95, data_is_sorted=True))
    result = solve_equivalent_record_length(fitted, BOUND_AEPS, lower, upper,
                                            EquivalentRecordLengthOptions(realizations=100, seed=2))
    assert result.solve_passes == 2
    assert not (result.clamped_at_minimum or result.clamped_at_maximum)
    assert result.achieved_width == pytest.approx(result.target_width, abs=result.target_width * 1e-3)


def test_round_trip_identity_recovers_the_known_length() -> None:
    fitted = GeneralizedExtremeValue(4.0, 1.0, -0.1)
    options = EquivalentRecordLengthOptions()
    lower, upper = make_bound_table(fitted, 75.0, options)
    result = solve_equivalent_record_length(fitted, BOUND_AEPS, lower, upper, options)
    assert result.record_length == pytest.approx(75.0, abs=75.0e-3)
    assert not result.clamped_at_minimum and not result.clamped_at_maximum
    assert result.achieved_width == pytest.approx(result.target_width, abs=result.target_width * 1e-4)
    assert len(result.width_diagnostics) == len(BOUND_AEPS)


def test_solve_is_bit_deterministic() -> None:
    fitted = GeneralizedExtremeValue(4.0, 1.0, -0.1)
    options = EquivalentRecordLengthOptions(realizations=2000)
    lower, upper = make_bound_table(fitted, 60.0, options)
    first = solve_equivalent_record_length(fitted, BOUND_AEPS, lower, upper, options)
    second = solve_equivalent_record_length(fitted, BOUND_AEPS, lower, upper, options)
    assert bits(first.record_length) == bits(second.record_length)
    assert bits(first.achieved_width) == bits(second.achieved_width)
    for a, b in zip(first.width_diagnostics, second.width_diagnostics):
        assert bits(a.implied_width) == bits(b.implied_width)


def test_halved_target_roughly_quadruples_the_length() -> None:
    fitted = GeneralizedExtremeValue(4.0, 1.0, -0.1)
    options = EquivalentRecordLengthOptions(realizations=2000)
    lower, upper = make_bound_table(fitted, 75.0, options)
    centers = [(lo + up) / 2.0 for lo, up in zip(lower, upper)]
    widths = [up - lo for lo, up in zip(lower, upper)]
    baseline = solve_equivalent_record_length(fitted, BOUND_AEPS, lower, upper, options)
    halved = solve_equivalent_record_length(fitted, BOUND_AEPS, [c - w / 4.0 for c, w in zip(centers, widths)],
                                            [c + w / 4.0 for c, w in zip(centers, widths)], options)
    assert halved.record_length == pytest.approx(4.0 * baseline.record_length, abs=4.0 * baseline.record_length * 0.12)
    assert halved.record_length > 3.0 * baseline.record_length


def test_clamp_matrix() -> None:
    fitted = GeneralizedExtremeValue(4.0, 1.0, -0.1)
    options = EquivalentRecordLengthOptions(realizations=1000)
    lower, upper = make_bound_table(fitted, 75.0, options)
    anchor = BOUND_AEPS.index(0.001)
    center = (lower[anchor] + upper[anchor]) / 2.0
    wide_lower, wide_upper = list(lower), list(upper)
    wide_lower[anchor], wide_upper[anchor] = 0.01 * center, 5.0 * center
    clamped_low = solve_equivalent_record_length(fitted, BOUND_AEPS, wide_lower, wide_upper, options)
    half = 0.01 * (upper[anchor] - lower[anchor])
    narrow_lower, narrow_upper = list(lower), list(upper)
    narrow_lower[anchor], narrow_upper[anchor] = center - half, center + half
    clamped_high = solve_equivalent_record_length(fitted, BOUND_AEPS, narrow_lower, narrow_upper, options)
    assert clamped_low.clamped_at_minimum and clamped_low.record_length == options.minimum_record_length
    assert any(w.startswith("Warning:") for w in clamped_low.warnings)
    assert clamped_high.clamped_at_maximum and clamped_high.record_length == options.maximum_record_length
    assert any(w.startswith("Warning:") for w in clamped_high.warnings)


def test_nudged_target_moves_the_length_smoothly() -> None:
    fitted = GeneralizedExtremeValue(4.0, 1.0, -0.1)
    options = EquivalentRecordLengthOptions(realizations=2000, solver_tolerance=1e-9)
    lower, upper = make_bound_table(fitted, 75.0, options)
    anchor = BOUND_AEPS.index(0.001)
    nudged = list(upper)
    nudged[anchor] += (upper[anchor] - lower[anchor]) * 1e-6
    baseline = solve_equivalent_record_length(fitted, BOUND_AEPS, lower, upper, options)
    moved = solve_equivalent_record_length(fitted, BOUND_AEPS, lower, nudged, options)
    assert moved.record_length == pytest.approx(baseline.record_length, abs=baseline.record_length * 1e-5)


def test_invalid_inputs_raise() -> None:
    fitted = GeneralizedExtremeValue(4.0, 1.0, -0.1)
    options = EquivalentRecordLengthOptions(realizations=200)
    lower, upper = make_bound_table(fitted, 75.0, options)
    with pytest.raises(ValueError, match="anchor"):
        solve_equivalent_record_length(fitted, [0.5, 0.1, 0.01, 0.002], lower, upper, options)
    inverted = list(lower)
    inverted[3] = upper[3] + 1.0
    with pytest.raises(ValueError):
        solve_equivalent_record_length(fitted, BOUND_AEPS, inverted, upper, options)
    with pytest.raises(ValueError):
        solve_equivalent_record_length(fitted, BOUND_AEPS, [1.0], upper, options)
    with pytest.raises(ValueError):
        solve_equivalent_record_length(fitted, BOUND_AEPS, lower, upper, EquivalentRecordLengthOptions(seed=0))
    with pytest.raises(RuntimeError, match="1/2"):
        solve_equivalent_record_length(GeneralizedExtremeValue(4.0, 1.0, 0.6), BOUND_AEPS, lower, upper, options)
    with pytest.raises(TypeError):
        solve_equivalent_record_length(None, BOUND_AEPS, lower, upper, options)
    with pytest.raises(ValueError, match="more than one"):
        solve_equivalent_record_length(fitted, [0.001, 0.001], [1.0, 1.0], [2.0, 2.0], options)


def test_assumed_equivalent_record_length_constant() -> None:
    assert ASSUMED_EQUIVALENT_RECORD_LENGTH == 150.0


def test_linked_latin_hypercube_round_trip_identity() -> None:
    fitted = GeneralizedExtremeValue(4.0, 1.0, -0.1)
    aeps = [0.5, 0.2, 0.1, 0.04, 0.02, 0.01, 0.005, 0.002, 0.001]
    options = EquivalentRecordLengthOptions(realizations=2000, seed=77, method="LinkedAsymptoticNormal",
                                            draw_design="LatinHypercube")
    sets = sample_parameter_sets(options.method, options.draw_design, fitted, 75.0, options.realizations, options.seed)
    lower, upper = [], []
    for aep in aeps:
        quantiles = sorted(float(GeneralizedExtremeValue(*row).inverse_cdf(1.0 - aep)) for row in sets.tolist())
        lower.append(percentile(quantiles, 0.05, data_is_sorted=True))
        upper.append(percentile(quantiles, 0.95, data_is_sorted=True))
    result = solve_equivalent_record_length(fitted, aeps, lower, upper, options)
    assert result.record_length == pytest.approx(75.0, abs=75.0e-3)
    assert result.invalid_draw_count == 0


@pytest.mark.parametrize("kappa", [0.6, 0.4999999])
def test_irregular_shape_error_gives_actionable_advice(kappa: float) -> None:
    options = EquivalentRecordLengthOptions(realizations=200)
    lower, upper = make_bound_table(GeneralizedExtremeValue(4.0, 1.0, -0.1), 75.0, options)
    with pytest.raises(RuntimeError) as failure:
        solve_equivalent_record_length(GeneralizedExtremeValue(4.0, 1.0, kappa), BOUND_AEPS, lower, upper, options)
    message = str(failure.value)
    assert format_g17(kappa) in message
    for phrase in ("every record length", "fitted distribution itself", "parametric bootstrap"):
        assert phrase in message
    assert "Use the assumed equivalent record length" not in message


def test_options_defaults_and_validation_matrix() -> None:
    options = EquivalentRecordLengthOptions()
    assert (options.anchor_aep, options.realizations, options.seed) == (0.001, 10000, 12345)
    assert (options.minimum_record_length, options.maximum_record_length, options.solver_tolerance) == (10.0, 5000.0,
                                                                                                         1e-6)
    assert options.method is FrequencyUncertaintyMethod.ASYMPTOTIC_NORMAL
    assert options.draw_design is ParameterDrawDesign.SIMPLE_RANDOM
    assert options.validate()[0]
    is_valid, messages = EquivalentRecordLengthOptions(anchor_aep=0.0).validate()
    assert not is_valid and any("AnchorAep" in m for m in messages)
    assert not EquivalentRecordLengthOptions(realizations=99).validate()[0]
    assert EquivalentRecordLengthOptions(realizations=100).validate()[0]
    for changes in ({"seed": 0}, {"seed": -5}, {"minimum_record_length": 9.0}, {"maximum_record_length": 10.0},
                    {"solver_tolerance": 0.0}, {"solver_tolerance": math.nan}):
        assert not EquivalentRecordLengthOptions(**changes).validate()[0], changes
    is_valid, messages = EquivalentRecordLengthOptions(method="Bootstrap").validate()
    assert not is_valid and any(m.startswith("Error:") and "Method" in m for m in messages)


def test_options_round_trip_and_replace() -> None:
    options = EquivalentRecordLengthOptions(anchor_aep=0.002, realizations=2500, seed=98765, minimum_record_length=15.0,
                                            maximum_record_length=800.0, solver_tolerance=1e-9,
                                            method=FrequencyUncertaintyMethod.LINKED_ASYMPTOTIC_NORMAL,
                                            draw_design=ParameterDrawDesign.LATIN_HYPERCUBE)
    assert EquivalentRecordLengthOptions.from_dict(options.to_dict()) == options
    legacy = EquivalentRecordLengthOptions.from_dict({})
    assert legacy.method is FrequencyUncertaintyMethod.ASYMPTOTIC_NORMAL
    assert legacy.draw_design is ParameterDrawDesign.SIMPLE_RANDOM
    changed = dataclasses.replace(options, seed=7, anchor_aep=0.01)
    assert (options.seed, options.anchor_aep, changed.seed) == (98765, 0.002, 7)


def test_result_captures_members_round_trips_and_copies_rows() -> None:
    rows = [WidthDiagnosticRow(0.01, 1.0, 1.0)]
    warnings = ["Warning: one."]
    result = EquivalentRecordLengthResult(50.0, 1.5, 1.5, 0.001, 200, 7, 0, 0.0, True, False, 2, rows, warnings)
    rows.clear()
    warnings.clear()
    assert (result.record_length, result.target_width, result.achieved_width, result.anchor_aep) == (50.0, 1.5, 1.5,
                                                                                                     0.001)
    assert (result.realizations, result.seed, result.invalid_draw_count, result.invalid_draw_fraction) == (200, 7, 0,
                                                                                                           0.0)
    assert (result.clamped_at_minimum, result.clamped_at_maximum, result.solve_passes) == (True, False, 2)
    assert len(result.width_diagnostics) == 1 and len(result.warnings) == 1
    full = EquivalentRecordLengthResult(87.3, 2.4, 2.4000001, 0.001, 10000, 12345, 3, 0.0003, False, False, 1,
                                        [WidthDiagnosticRow(0.01, 1.1, 1.05), WidthDiagnosticRow(0.001, 2.4, 2.4)],
                                        ["Warning: example."])
    assert EquivalentRecordLengthResult.from_dict(full.to_dict()) == full


def test_width_diagnostic_row_round_trips() -> None:
    row = WidthDiagnosticRow(1.0 / 3000.0, math.e, math.pi)
    assert (row.aep, row.published_width, row.implied_width) == (1.0 / 3000.0, math.e, math.pi)
    assert WidthDiagnosticRow.from_dict(row.to_dict()) == row
    assert dataclasses.replace(row) == row
