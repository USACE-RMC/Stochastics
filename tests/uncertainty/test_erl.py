"""The pooled-exceedance terms of the SST effective record length: worked by hand, at their limits and under the guard.

Card 11 (the ERL derivation, 2026-11-17) defines the measure: X_t(z) = sum over year t's storms of F_i(z), F_i(z) the share of
placements where storm i exceeds z; rho_eff(z) = Var_t X_t(z) / E_t X_t(z); rho_bar_eff the weighted mean at the seven graded AEPs;
and at H = 0 the ERL is max(Y, Y / rho_bar_eff). kappa(z) = E[F^2] / E[F] over the storms that reach z is the overlap curve.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from stochastics.uncertainty import erl as E

# Five storms on four placements over four years; year 2 holds no storm.
DEPTHS = [np.array([1.0, 2.0, 3.0, 4.0]), np.array([0.0, 0.0, 2.0, 2.0]), np.array([4.0, 4.0, 4.0, 4.0]),
          np.array([0.0, 1.0, 0.0, 1.0]), np.array([2.0, 0.0, 0.0, 0.0])]
YEARS = np.array([0, 0, 1, 3, 3])
LEVELS = np.array([1.5, 3.5])


def table() -> np.ndarray:
    return np.stack([E.exceedance(d, LEVELS) for d in DEPTHS])


def test_the_graded_weights_are_the_trapezoid_and_sum_to_one():
    assert E.GRADED_AEPS == (0.95, 0.9, 0.8, 0.5, 0.2, 0.1, 0.05)
    assert math.isclose(sum(E.GRADED_WEIGHTS), 1.0, rel_tol=0.0, abs_tol=1e-15)
    assert np.allclose(E.GRADED_WEIGHTS, np.array([0.025, 0.075, 0.2, 0.3, 0.2, 0.075, 0.025]) / 0.9)


def test_the_exceedance_is_the_share_of_placements_strictly_above_each_level():
    assert np.array_equal(table(), [[0.75, 0.25], [0.5, 0.0], [1.0, 1.0], [0.0, 0.0], [0.25, 0.0]])


def test_placement_weights_weight_the_share():
    assert np.allclose(E.exceedance(np.array([1.0, 2.0, 3.0, 4.0]), LEVELS, np.array([1.0, 1.0, 1.0, 5.0])), [7.0 / 8.0, 5.0 / 8.0])


def test_the_pooled_exceedance_sums_each_year_and_an_empty_year_reads_zero():
    x = E.yearly_exceedance(table(), YEARS, 4)
    assert np.allclose(x, [[1.25, 0.25], [1.0, 1.0], [0.0, 0.0], [0.25, 0.0]])


def test_storms_outside_the_record_years_are_left_out():
    x = E.yearly_exceedance(table(), np.array([0, 0, 1, 3, -1]), 4)
    assert np.allclose(x[3], [0.0, 0.0])


def test_storm_weights_enter_the_pooled_exceedance():
    x = E.yearly_exceedance(table(), YEARS, 4, storm_weights=np.array([2.0, 1.0, 1.0, 1.0, 1.0]))
    assert np.allclose(x[0], [2.0, 0.5])


def test_the_dispersion_is_worked_by_hand():
    # X(1.5) = 1.25, 1, 0, 0.25: mean 0.625, variance 1.0625 / 3; X(3.5) = 0.25, 1, 0, 0: mean 0.3125, variance 0.671875 / 3.
    per = E.pooled_dispersion(E.yearly_exceedance(table(), YEARS, 4))
    assert np.allclose(per, [(1.0625 / 3.0) / 0.625, (0.671875 / 3.0) / 0.3125], rtol=0.0, atol=1e-15)


def test_a_level_no_storm_exceeds_reads_one():
    per = E.pooled_dispersion(np.zeros((4, 2)))
    assert np.array_equal(per, [1.0, 1.0])


def test_the_overlap_curve_is_worked_by_hand():
    # z = 1.5: storms reaching it are A, B, C, E with F .75, .5, 1, .25; z = 3.5: A and C with .25 and 1.
    kappa = E.overlap_curve(table(), np.array([d.max() for d in DEPTHS]), LEVELS)
    assert np.allclose(kappa, [0.46875 / 0.625, 0.53125 / 0.625], rtol=0.0, atol=1e-15)


def test_the_overlap_curve_is_nan_where_no_storm_reaches_the_level():
    kappa = E.overlap_curve(table(), np.array([d.max() for d in DEPTHS]), np.array([9.0]))
    assert np.isnan(kappa[0])


def test_the_storm_rate_factor_is_the_rate_over_the_catalog_storm_rate():
    # Every storm exposed 45 years: the catalog holds N / 45 storms a year, and c = rate * 45 / N.
    exposure = np.full(1350, 1.0 / 45.0)
    assert math.isclose(E.storm_rate_c(36.0, exposure), 36.0 * 45.0 / 1350.0, rel_tol=1e-15)


def test_the_h_zero_record_is_y_over_rho_and_never_below_y():
    assert E.dependence_years(45, 0.25) == 180.0
    assert E.dependence_years(45, 1.3) == 45.0
    assert E.dependence_years(45, 1.0) == 45.0


@pytest.mark.parametrize("rho", [0.0, -0.1, math.nan, math.inf])
def test_the_h_zero_record_refuses_a_dispersion_outside_its_range(rho):
    with pytest.raises(ValueError, match="rho"):
        E.dependence_years(45, rho)


def test_the_form_with_h_reads_min_one_rho():
    assert E.effective_years(45, 1.4, 0.5) == 45.0
    assert E.effective_years(45, 1.4, 0.0) == 45.0
    assert math.isclose(E.effective_years(45, 0.25, 0.0), 180.0, rel_tol=1e-15)
    assert E.effective_years(45, 0.25, 0.5) >= 45.0


def test_the_weighted_dispersion_reads_the_graded_weights():
    assert math.isclose(E.weighted_dispersion(np.full(7, 0.4)), 0.4, rel_tol=1e-15)


def poisson_world(rng, years, rate, placements, shared):
    counts = rng.poisson(rate, years)
    year_index = np.repeat(np.arange(years), counts)
    if shared:
        f = np.ones((year_index.size, 7))
    else:
        f = np.zeros((year_index.size, 7))
        f[:] = 1.0 / placements
    return f, year_index


def test_independent_placements_read_about_k_times_y():
    # One placement of K per storm: X = count / K, so Var / E = 1 / K and the ERL is K Y.
    rng = np.random.default_rng(11)
    f, years = poisson_world(rng, 20000, 30.0, 8, shared=False)
    rho = E.weighted_dispersion(E.pooled_dispersion(E.yearly_exceedance(f, years, 20000)))
    assert rho == pytest.approx(1.0 / 8.0, rel=0.03)


def test_shared_storms_read_y():
    rng = np.random.default_rng(12)
    f, years = poisson_world(rng, 20000, 30.0, 8, shared=True)
    rho = E.weighted_dispersion(E.pooled_dispersion(E.yearly_exceedance(f, years, 20000)))
    assert rho == pytest.approx(1.0, rel=0.03)


def test_over_dispersed_counts_read_exactly_y():
    rng = np.random.default_rng(13)
    counts = rng.poisson(rng.gamma(2.0, 15.0, 5000))
    year_index = np.repeat(np.arange(5000), counts)
    rho = E.weighted_dispersion(E.pooled_dispersion(E.yearly_exceedance(np.ones((year_index.size, 7)), year_index, 5000)))
    assert rho > 1.0
    assert E.dependence_years(45, rho) == 45.0


def test_one_placement_reads_y_by_rule():
    # Under-dispersed counts (one or two storms a year, alternating) would read far above Y; the domain that is the basin reads Y
    # by rule, and its dispersion is still reported.
    year_index = np.repeat(np.arange(44), np.tile([1, 2], 22))
    f = np.ones((year_index.size, 7))
    basin = E.pooled_record(f, year_index, 44, placements=1)
    free = E.pooled_record(f, year_index, 44, placements=2)
    assert basin["years_h0"] == 44.0 and basin["basin_rule"]
    assert basin["rho_eff"] == free["rho_eff"] < 1.0
    assert free["years_h0"] > 44.0 and not free["basin_rule"]


def test_a_level_without_variance_reads_its_dispersion_as_zero_and_the_record_refuses_it():
    per = E.pooled_dispersion(np.ones((45, 7)))
    assert np.array_equal(per, np.zeros(7))
    with pytest.raises(ValueError, match="rho"):
        E.dependence_years(45, float(E.weighted_dispersion(per)))


def blobs(rng, storms, side):
    """A smooth synthetic field: Gaussian storms on the unit square, read on a side x side lattice."""
    centres = rng.uniform(-0.2, 1.2, (storms, 2))
    amplitude = rng.gamma(2.0, 1.0, storms)
    width = rng.uniform(0.05, 0.25, storms)
    axis = (np.arange(side) + 0.5) / side
    gx, gy = np.meshgrid(axis, axis)
    points = np.column_stack([gx.ravel(), gy.ravel()])
    out = []
    for c, a, s in zip(centres, amplitude, width, strict=True):
        d2 = ((points - c) ** 2).sum(axis=1)
        out.append(a * np.exp(-d2 / (2.0 * s * s)))
    return out


def test_a_denser_lattice_moves_the_h_zero_record_by_at_most_two_percent():
    rng = np.random.default_rng(14)
    years = 45
    counts = rng.poisson(25.0, years)
    year_index = np.repeat(np.arange(years), counts)
    state = rng.bit_generator.state
    readings = []
    for side in (12, 48):
        rng.bit_generator.state = state
        depths = blobs(rng, year_index.size, side)
        levels = E.curve_levels(depths, rate=25.0, aeps=np.array(E.GRADED_AEPS))
        f = np.stack([E.exceedance(d, levels) for d in depths])
        readings.append(E.pooled_record(f, year_index, years, placements=side * side)["years_h0"])
    assert readings[1] == pytest.approx(readings[0], rel=0.02)


def test_the_curve_levels_are_the_smallest_pair_depth_at_or_below_each_rate():
    # Two storms on two placements, rate 1 a year: Lambda(z) = (F_1(z) + F_2(z)) / 2.
    depths = [np.array([1.0, 3.0]), np.array([2.0, 4.0])]
    # Lambda above 0 is 1, above 1 is .75, above 2 is .5, above 3 is .25, above 4 is 0.
    levels = E.curve_levels(depths, rate=1.0, aeps=1.0 - np.exp(-np.array([0.75, 0.5, 0.3, 0.1])))
    assert np.array_equal(levels, [1.0, 2.0, 3.0, 4.0])


def test_the_guard_keeps_placements_wet_in_enough_years():
    values = np.zeros((45, 3))
    values[:, 0] = 1.0 + np.arange(45)
    values[:9, 1] = 2.0
    values[:10, 2] = 3.0 + np.arange(10)
    kept, removed = E.guarded(values)
    assert removed == 1 and kept.shape == (45, 2)


def test_the_guarded_sampling_variance_skips_resamples_that_leave_a_placement_dry():
    values = np.zeros((20, 2))
    values[:, 0] = np.arange(1.0, 21.0)
    values[:10, 1] = np.arange(1.0, 11.0)
    draws = np.vstack([np.arange(20), np.repeat(np.arange(10, 20), 2), np.arange(20)[::-1]])  # the second leaves placement 1 dry
    variance, skipped = E.guarded_sampling_variance(values, draws)
    assert skipped == 1 and math.isfinite(variance)


def test_the_overlap_pools_down_to_the_deepest_level_with_enough_capable_storms():
    # Levels ascending in depth; capable storms fall with depth.
    levels = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    capable = np.array([200, 90, 41, 12, 3])
    kappa = np.array([0.5, 0.4, 0.3, 0.2, 0.1])
    used, depth = E.pooled_overlap(kappa, capable, levels, minimum=40)
    assert np.array_equal(used, [0.5, 0.4, 0.3, 0.3, 0.3])
    assert np.array_equal(depth, [1.0, 2.0, 3.0, 3.0, 3.0])


def test_the_overlap_falls_back_to_the_shallowest_level_when_none_holds_enough():
    levels = np.array([3.0, 1.0, 2.0])  # any order: the rule reads depths, not positions
    used, depth = E.pooled_overlap(np.array([0.3, 0.6, 0.4]), np.array([5, 30, 10]), levels, minimum=40)
    assert np.array_equal(used, [0.6, 0.6, 0.6]) and np.array_equal(depth, [1.0, 1.0, 1.0])


def test_the_overlap_guard_never_binds_where_every_level_holds_enough():
    kappa = np.array([0.5, 0.4, 0.3])
    used, depth = E.pooled_overlap(kappa, np.array([300, 200, 40]), np.array([1.0, 2.0, 3.0]))
    assert np.array_equal(used, kappa) and np.array_equal(depth, [1.0, 2.0, 3.0])
    assert E.KAPPA_MIN_CAPABLE == 40


def test_the_overlap_guard_skips_levels_the_curve_does_not_reach():
    used, depth = E.pooled_overlap(np.array([0.5, np.nan, 0.2]), np.array([100, 0, 10]), np.array([1.0, np.nan, 3.0]))
    assert used[0] == 0.5 and np.isnan(used[1]) and used[2] == 0.5 and depth[2] == 1.0


def test_weighted_exceedance_keeps_small_strict_tails_and_validates_exposure():
    assert E.exceedance([1, 2], [1], [1, 1e-20])[0] == pytest.approx(1e-20, abs=0.)
    assert E.exceedance([1, 2], [1], [1e308, 1e308])[0] == .5
    assert E.effective_years(10., .5, math.inf) == 10.
    for bad in [-1., math.inf, math.nan]:
        with pytest.raises(ValueError, match="placement_weights"):
            E.exceedance([1, 2], [1], [2, bad])
        with pytest.raises(ValueError, match="exposure_rates"):
            E.storm_rate_c(1., [2., bad])
