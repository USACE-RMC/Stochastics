"""``transposition.assembler``: the total-probability assembler against the counting loop, policies, levels, errors.

Covers the assembler (the bit-level equivalence with the classic
per-stratum counting loop, the missing-event policies, the non-exceeding mass, the Z-space level inversion
with the floor atom, the stratified standard errors, the grid builders, buffer reuse and argument
validation) and a six-draw closed form.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from pynumerics.distributions import standard_z
from stochastics.random import MersenneTwister
from stochastics.transposition.assembler import (
    MISSING_EVENT_POLICIES,
    TotalProbabilityAssembler,
    create_aep_grid,
    create_level_grid,
)


def make_event_set(events_per_bin: int = 17) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[float]]:
    """A five-bin event set: exhaustive bin weights and a fixed Mersenne Twister stream."""
    bin_weights = [0.55, 0.30, 0.10, 0.04, 0.01]
    random = MersenneTwister(42)
    total = len(bin_weights) * events_per_bin
    values = np.zeros(total)
    weights = np.zeros(total)
    bins = np.zeros(total, dtype=np.int64)
    index = 0
    for j, bin_weight in enumerate(bin_weights):
        for _ in range(events_per_bin):
            values[index] = 100.0 * (j + 1) + 250.0 * random.next_double()
            weights[index] = bin_weight / events_per_bin
            bins[index] = j
            index += 1
    return values, weights, bins, bin_weights


def brute_force_exceedance(values: np.ndarray, weights: np.ndarray, level: float) -> float:
    """The reference estimator ``sum_e w_e 1(v_e > level)`` over every valid event."""
    total = 0.0
    for v, w in zip(values.tolist(), weights.tolist(), strict=True):
        if not math.isnan(v) and v > level:
            total += w
    return total


def test_add_non_exceeding_event_retains_variance_and_resets() -> None:
    for policy in MISSING_EVENT_POLICIES:
        assembler = TotalProbabilityAssembler(policy)
        for _ in range(3):
            assembler.add_non_exceeding_event(1.0 / 6, 0)
        assembler.add(2, 1.0 / 6, 0)
        assembler.add(3, 1.0 / 6, 0)
        assembler.add(4, 1.0 / 6, 0)
        assert assembler.event_count == 6
        assert assembler.compute_exceedance_probabilities([2.0])[0] == pytest.approx(1.0 / 3, abs=1e-15)
        assert assembler.compute_standard_errors([2.0])[0] == pytest.approx(0.21081851067789195, abs=1e-15)
        assert assembler.non_exceeding_mass == pytest.approx(0.5, abs=1e-15)
        assembler.reset()
        assembler.add(3, 0.5, 0)
        assembler.add(4, 0.5, 0)
        assert assembler.event_count == 2
        assert assembler.non_exceeding_mass == 0.0
        assert assembler.compute_standard_errors([2.0])[0] == 0.0


def test_add_non_exceeding_event_missing_redistribution_and_empty_support() -> None:
    assembler = TotalProbabilityAssembler()
    assembler.add_non_exceeding_event(0.25, 0)
    assembler.add(10, 0.25, 0)
    assembler.add(math.nan, 0.5, 0)
    assert assembler.compute_exceedance_probabilities([5.0])[0] == 0.5
    assert assembler.non_exceeding_mass == 0.5
    assert assembler.compute_standard_errors([5.0])[0] == 0.5
    assembler.reset()
    assembler.add_non_exceeding_event(0.5, 2)
    assembler.add_non_exceeding_event(0.5, 2)
    assert assembler.compute_exceedance_probabilities([-1.0])[0] == 0.0
    assert assembler.compute_standard_errors([-1.0])[0] == 0.0
    assert assembler.non_exceeding_mass == 1.0
    assert assembler.unaccounted_mass == 0.0
    with pytest.raises(ValueError):
        assembler.add_non_exceeding_event(math.nan, 0)
    with pytest.raises(ValueError):
        assembler.add_non_exceeding_event(1, -1)


def test_six_draw_closed_form_variance() -> None:
    assembler = TotalProbabilityAssembler()
    for _ in range(3):
        assembler.add_non_exceeding_event(1.0 / 6.0, 0)
    for depth in (2.0, 3.0, 4.0):
        assembler.add(depth, 1.0 / 6.0, 0)
    error = assembler.compute_standard_errors([2.0])[0]
    assert error * error == pytest.approx(0.044444444444444444, abs=1e-15)


# -- counting-loop equivalence -----------------------------------------------------------------------

def test_compute_exceedance_probabilities_equal_shares_matches_counting_loop() -> None:
    values, weights, bins, _ = make_event_set()
    assembler = TotalProbabilityAssembler()
    for v, w, b in zip(values.tolist(), weights.tolist(), bins.tolist(), strict=True):
        assembler.add(v, w, b)
    levels = create_level_grid(50, 900, 23)
    result = assembler.compute_exceedance_probabilities(levels)
    for level, value in zip(levels.tolist(), result.tolist(), strict=True):
        assert value == pytest.approx(brute_force_exceedance(values, weights, level), abs=1e-15), level


def test_compute_exceedance_probabilities_unequal_weights_matches_brute_force() -> None:
    random = MersenneTwister(7)
    count = 60
    values = np.zeros(count)
    weights = np.zeros(count)
    total = 0.0
    for e in range(count):
        values[e] = 500.0 * random.next_double()
        weights[e] = 0.01 + random.next_double()
        total += weights[e]
    assembler = TotalProbabilityAssembler()
    for e in range(count):
        weights[e] /= total
        assembler.add(values[e], weights[e], e % 4)
    levels = create_level_grid(0, 520, 40)
    result = assembler.compute_exceedance_probabilities(levels)
    for level, value in zip(levels.tolist(), result.tolist(), strict=True):
        assert value == pytest.approx(brute_force_exceedance(values, weights, level), abs=1e-15)


def test_compute_exceedance_probabilities_level_equals_value_strict_exceedance() -> None:
    assembler = TotalProbabilityAssembler()
    assembler.add(10.0, 0.5, 0)
    assembler.add(20.0, 0.5, 0)
    assert assembler.compute_exceedance_probabilities([5.0, 10.0, 20.0]).tolist() == [1.0, 0.5, 0.0]


# -- missing-event policies --------------------------------------------------------------------------

def test_renormalize_within_bin_matches_valid_count_form() -> None:
    bin_weights = (0.7, 0.3)
    assembler = TotalProbabilityAssembler()
    assembler.add(10.0, bin_weights[0] / 4, 0)
    assembler.add(30.0, bin_weights[0] / 4, 0)
    assembler.add(math.nan, bin_weights[0] / 4, 0)
    assembler.add(50.0, bin_weights[0] / 4, 0)
    assembler.add(40.0, bin_weights[1] / 3, 1)
    assembler.add(60.0, bin_weights[1] / 3, 1)
    assembler.add(20.0, bin_weights[1] / 3, 1)
    result = assembler.compute_exceedance_probabilities([35.0])
    expected = bin_weights[0] * 1.0 / 3.0 + bin_weights[1] * 2.0 / 3.0
    assert result[0] == pytest.approx(expected, abs=1e-15)
    assert assembler.unaccounted_mass == pytest.approx(0.0, abs=1e-15)


def test_renormalize_within_bin_fully_missing_bin_surrenders_mass() -> None:
    assembler = TotalProbabilityAssembler()
    assembler.add(math.nan, 0.2, 0)
    assembler.add(math.nan, 0.2, 0)
    assembler.add(10.0, 0.6, 1)
    assert assembler.compute_exceedance_probabilities([0.0])[0] == pytest.approx(0.6, abs=1e-15)
    assert assembler.unaccounted_mass == pytest.approx(0.4, abs=1e-15)


def test_treat_as_non_exceeding_missing_mass_joins_pool() -> None:
    assembler = TotalProbabilityAssembler("treat_as_non_exceeding")
    assembler.add(10.0, 0.25, 0)
    assembler.add(math.nan, 0.25, 0)
    assembler.add(30.0, 0.5, 1)
    result = assembler.compute_exceedance_probabilities([0.0, 20.0])
    assert result[0] == pytest.approx(0.75, abs=1e-15)
    assert result[1] == pytest.approx(0.5, abs=1e-15)
    assert assembler.non_exceeding_mass == pytest.approx(0.25, abs=1e-15)
    assert assembler.unaccounted_mass == pytest.approx(0.0, abs=1e-15)


def test_policy_switch_recomputes_results() -> None:
    assembler = TotalProbabilityAssembler()
    assembler.add(10.0, 0.5, 0)
    assembler.add(math.nan, 0.5, 0)
    renormalized = assembler.compute_exceedance_probabilities([5.0])[0]
    assembler.missing_event_policy = "treat_as_non_exceeding"
    treated = assembler.compute_exceedance_probabilities([5.0])[0]
    assert renormalized == pytest.approx(1.0, abs=1e-15)
    assert treated == pytest.approx(0.5, abs=1e-15)
    with pytest.raises(ValueError):
        assembler.missing_event_policy = "drop"


# -- non-exceeding (skip) mass -----------------------------------------------------------------------

def test_add_non_exceeding_mass_caps_exceedance_below_one() -> None:
    assembler = TotalProbabilityAssembler()
    assembler.add_non_exceeding_mass(0.10)
    assembler.add(10.0, 0.45, 0)
    assembler.add(20.0, 0.45, 1)
    assert assembler.compute_exceedance_probabilities([0.0])[0] == pytest.approx(0.9, abs=1e-15)
    assert assembler.non_exceeding_mass == pytest.approx(0.10, abs=1e-15)


# -- compute_levels ----------------------------------------------------------------------------------

def test_compute_levels_two_points_z_space_interpolation() -> None:
    # 20 and 10 interpolate in Z space; the floor 5 holds mass, so every probability above S(5) = 0.3 reads it.
    assembler = TotalProbabilityAssembler()
    assembler.add(20.0, 0.1, 1)
    assembler.add(10.0, 0.2, 0)
    assembler.add(5.0, 0.1, 0)
    assembler.add_non_exceeding_mass(0.6)
    result = assembler.compute_levels([0.1, 0.3, 0.2, 0.05, 0.9])
    assert result[0] == pytest.approx(20.0, abs=1e-12)
    assert result[1] == pytest.approx(10.0, abs=1e-12)
    z1, z2, z = (float(standard_z(p)) for p in (0.1, 0.3, 0.2))
    assert result[2] == pytest.approx(20.0 + (10.0 - 20.0) * (z - z1) / (z2 - z1), abs=1e-10)
    assert result[3] == pytest.approx(20.0, abs=1e-12)
    assert result[4] == 5.0


def test_compute_levels_tied_values_merge_support_points() -> None:
    assembler = TotalProbabilityAssembler()
    assembler.add(20.0, 0.1, 0)
    assembler.add(20.0, 0.1, 1)
    assembler.add(10.0, 0.3, 2)
    assembler.add_non_exceeding_mass(0.5)
    result = assembler.compute_levels([0.2, 0.5])
    assert result[0] == pytest.approx(20.0, abs=1e-12)
    assert result[1] == pytest.approx(10.0, abs=1e-12)


def test_compute_levels_tied_smallest_value_held_above_its_exceedance_probability() -> None:
    atom = TotalProbabilityAssembler()
    atom.add(30.0, 0.005, 0)
    atom.add(20.0, 0.005, 0)
    for _ in range(98):
        atom.add(0.0, 0.99 / 98.0, 1)
    single = TotalProbabilityAssembler()
    single.add(30.0, 0.005, 0)
    single.add(20.0, 0.005, 0)
    single.add(0.0, 0.99, 1)
    held = atom.compute_levels([0.005, 0.01, 0.0100001, 0.5, 0.99])
    lone = single.compute_levels([0.005, 0.01, 0.0100001, 0.5, 0.99])
    assert held[0] == pytest.approx(30.0, abs=1e-12)
    assert held[1] == pytest.approx(20.0, abs=1e-12)
    assert held[2] == 0.0 and held[3] == 0.0 and held[4] == 0.0
    # The atom follows mass, not the tie count: one event holding the same mass reads the same levels.
    np.testing.assert_array_equal(lone, held)


def test_compute_levels_lone_point_holding_mass_is_its_value_and_otherwise_nan() -> None:
    # A lone event holding mass is the floor atom with no larger outcome: its value at every AEP.
    assembler = TotalProbabilityAssembler()
    assembler.add(20.0, 1.0, 0)
    assert assembler.compute_levels([0.999, 0.5, 1e-8]).tolist() == [20.0, 20.0, 20.0]
    massless = TotalProbabilityAssembler()
    massless.add(20.0, 0.0, 0)
    assert math.isnan(massless.compute_levels([0.5])[0])
    empty = TotalProbabilityAssembler()
    assert math.isnan(empty.compute_levels([0.5])[0])


def test_compute_levels_logarithmic_interpolates_in_log_space() -> None:
    assembler = TotalProbabilityAssembler()
    assembler.add(100.0, 0.1, 0)
    assembler.add(1.0, 0.2, 0)
    assembler.add(0.5, 0.1, 0)
    assembler.add_non_exceeding_mass(0.6)
    linear = assembler.compute_levels([0.2])[0]
    logarithmic = assembler.compute_levels([0.2], is_logarithmic=True)[0]
    z1, z2, z = (float(standard_z(p)) for p in (0.1, 0.3, 0.2))
    fraction = (z - z1) / (z2 - z1)
    assert linear == pytest.approx(100.0 + (1.0 - 100.0) * fraction, rel=1e-12)
    assert logarithmic == pytest.approx(10.0 ** (2.0 + (0.0 - 2.0) * fraction), rel=1e-12)


# -- standard errors ---------------------------------------------------------------------------------

def test_compute_standard_errors_two_bins_matches_hand_computation() -> None:
    assembler = TotalProbabilityAssembler()
    for value in (10.0, 20.0, 40.0, 50.0):
        assembler.add(value, 0.15, 0)
    for value in (30.0, 31.0, 32.0, 60.0):
        assembler.add(value, 0.10, 1)
    expected = math.sqrt(0.36 * 0.25 / 3.0 + 0.16 * 0.1875 / 3.0)
    assert assembler.compute_standard_errors([35.0])[0] == pytest.approx(expected, abs=1e-15)


def test_compute_standard_errors_single_event_bin_contributes_zero() -> None:
    assembler = TotalProbabilityAssembler()
    assembler.add(100.0, 1.0, 0)
    assert assembler.compute_standard_errors([50.0])[0] == 0.0


def test_compute_standard_errors_treat_as_non_exceeding_missing_counts_as_zero() -> None:
    assembler = TotalProbabilityAssembler("treat_as_non_exceeding")
    assembler.add(50.0, 0.1, 0)
    assembler.add(10.0, 0.1, 0)
    assembler.add(20.0, 0.1, 0)
    assembler.add(math.nan, 0.1, 0)
    expected = math.sqrt(0.4 * 0.4 * 0.25 * 0.75 / 3.0)
    assert assembler.compute_standard_errors([30.0])[0] == pytest.approx(expected, abs=1e-15)


# -- grid builders -----------------------------------------------------------------------------------

def test_create_level_grid_linear_and_log_spaced_correctly() -> None:
    linear = create_level_grid(0, 100, 11)
    log = create_level_grid(1, 1000, 4, is_logarithmic=True)
    two = create_level_grid(5, 6, 2)
    assert linear.shape == (11,)
    for i in range(11):
        assert linear[i] == pytest.approx(10.0 * i, abs=1e-9)
    assert log.shape == (4,)
    assert log[0] == pytest.approx(1.0, abs=1e-9)
    assert log[1] == pytest.approx(10.0, abs=1e-6)
    assert log[2] == pytest.approx(100.0, abs=1e-6)
    assert log[3] == pytest.approx(1000.0, abs=1e-6)
    assert two.tolist() == [5.0, 6.0]


def test_create_level_grid_invalid_arguments_throw() -> None:
    with pytest.raises(ValueError):
        create_level_grid(0, 1, 1)
    with pytest.raises(ValueError):
        create_level_grid(1, 1, 5)
    with pytest.raises(ValueError):
        create_level_grid(math.nan, 1, 5)
    with pytest.raises(ValueError):
        create_level_grid(0, 10, 5, is_logarithmic=True)


def test_create_aep_grid_uniform_in_z_descending_with_exact_endpoints() -> None:
    grid = create_aep_grid(1e-8, 0.99, 5)
    assert grid.shape == (5,)
    assert grid[0] == 0.99 and grid[4] == 1e-8
    assert bool(np.all(np.diff(grid) < 0))
    z0 = float(standard_z(0.99))
    z4 = float(standard_z(1e-8))
    from pynumerics.distributions import standard_cdf

    assert grid[2] == pytest.approx(float(standard_cdf(z0 + (z4 - z0) * 0.5)), abs=1e-12)


def test_create_aep_grid_invalid_arguments_throw() -> None:
    for arguments in ((0.5, 0.5, 5), (0, 0.5, 5), (0.1, 1.0, 5), (0.1, 0.9, 1)):
        with pytest.raises(ValueError):
            create_aep_grid(*arguments)


# -- reuse and validation ----------------------------------------------------------------------------

def test_reset_reused_matches_fresh_instance() -> None:
    reused = TotalProbabilityAssembler()
    reused.add(999.0, 0.5, 3)
    reused.add_non_exceeding_mass(0.5)
    reused.compute_exceedance_probabilities([1.0])
    reused.reset()
    values, weights, bins, _ = make_event_set()
    fresh = TotalProbabilityAssembler()
    for v, w, b in zip(values.tolist(), weights.tolist(), bins.tolist(), strict=True):
        reused.add(v, w, b)
        fresh.add(v, w, b)
    levels = create_level_grid(50, 900, 12)
    assert fresh.compute_exceedance_probabilities(levels).tolist() == reused.compute_exceedance_probabilities(levels).tolist()
    assert reused.non_exceeding_mass == 0.0


def test_add_invalid_arguments_throw() -> None:
    assembler = TotalProbabilityAssembler()
    with pytest.raises(ValueError):
        assembler.add(1.0, -0.1, 0)
    with pytest.raises(ValueError):
        assembler.add(1.0, math.nan, 0)
    with pytest.raises(ValueError):
        assembler.add(1.0, 0.1, -1)
    with pytest.raises(ValueError):
        assembler.add(math.inf, 0.1, 0)
    with pytest.raises(ValueError):
        assembler.add_non_exceeding_mass(-0.1)
    assembler.add(math.nan, 0.1, 0)
    assert assembler.event_count == 1


def test_compute_invalid_grids_throw() -> None:
    assembler = TotalProbabilityAssembler()
    assembler.add(1.0, 1.0, 0)
    with pytest.raises(TypeError):
        assembler.compute_exceedance_probabilities(None)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        assembler.compute_exceedance_probabilities([math.nan])
    with pytest.raises(TypeError):
        assembler.compute_levels(None)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        assembler.compute_levels([0.0])
    with pytest.raises(ValueError):
        assembler.compute_levels([1.0])
    with pytest.raises(ValueError):
        assembler.compute_standard_errors([[1.0]])
    assert "events=1" in repr(assembler)
