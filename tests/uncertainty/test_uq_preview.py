"""Synthetic tests of the labeled year-block reweighting preview, on the pure ``uq`` module.

These functions never start .NET.
"""

from __future__ import annotations

import numpy as np
import pytest

from stochastics.uncertainty import uq


def test_year_block_multiplicities_are_year_draw_counts():
    # Three storms in two occupied years: with the two years alone the multiplicities are one of the three
    # resample outcomes {A,B}, {A,A}, {B,B} applied to the storms' years.
    storm_years = np.array([1998, 1998, 2004])
    draws = uq.year_block_multiplicities(storm_years, n_bootstrap=64, seed=7, observation_years=[1998, 2004])
    assert draws.shape == (64, 3)
    allowed = {(1, 1, 1), (2, 2, 0), (0, 0, 2)}
    assert {tuple(row) for row in draws} <= allowed
    # Both non-identity outcomes appear over 64 replicates
    assert len({tuple(row) for row in draws}) == 3
    # Seeded reproducibility
    np.testing.assert_array_equal(draws, uq.year_block_multiplicities(storm_years, 64, 7, observation_years=2))
    assert not np.array_equal(draws, uq.year_block_multiplicities(storm_years, 64, 8, observation_years=2))


def test_year_block_multiplicities_resample_the_empty_observed_years():
    # Twenty one-storm years among forty observed: the replicate storm count varies with standard deviation
    # sqrt(40 * 0.5 * 0.5) = 3.16, as a complete-year bootstrap's does.
    storm_years = 1980 + 2 * np.arange(20)
    draws = uq.year_block_multiplicities(storm_years, 2000, 1, observation_years=40)
    counts = draws.sum(axis=1)
    assert 2.8 < float(counts.std()) < 3.5 and abs(float(counts.mean()) - 20.0) < 0.4
    labelled = uq.year_block_multiplicities(storm_years, 2000, 1, observation_years=range(1980, 2020))
    assert 2.8 < float(labelled.sum(axis=1).std()) < 3.5


def test_year_block_multiplicities_validate_arguments():
    with pytest.raises(ValueError):
        uq.year_block_multiplicities(np.array([], dtype=int), 10, 1, observation_years=5)
    with pytest.raises(ValueError):
        uq.year_block_multiplicities(np.array([2000]), 0, 1, observation_years=5)
    with pytest.raises(ValueError, match="observation_years"):
        uq.year_block_multiplicities(np.array([2000, 2001]), 10, 1, observation_years=1)
    with pytest.raises(ValueError, match="observation_years"):
        uq.year_block_multiplicities(np.array([2000, 2001]), 10, 1, observation_years=[2000, 2002])
    with pytest.raises(TypeError):
        uq.year_block_multiplicities(np.array([2000, 2001]), 10, 1)  # type: ignore[call-arg]
    with pytest.raises(ValueError, match="observation_years"):
        # Unequal exposure windows declare no common record: the preview needs the observation years.
        uq.year_block_bootstrap_preview(np.array([1.0]), np.array([0]), np.array([2000, 2001]),
                                        np.array([30.0, 40.0]), np.array([0.5]), n_bootstrap=4, seed=1)


def test_effective_sample_size_hand_values():
    assert uq.effective_sample_size(np.array([1.0, 1.0, 1.0, 1.0])) == pytest.approx(4.0)
    # (1+3)^2 / (1+9) = 1.6
    assert uq.effective_sample_size(np.array([1.0, 3.0])) == pytest.approx(1.6)
    assert uq.effective_sample_size(np.array([0.0, 0.0])) == 0.0


def test_identity_multiplicities_reproduce_the_base_curve():
    # Four events over three storms, uniform exposure: the identity replicate's
    # curve must equal the direct base computation exactly.
    responses = np.array([10.0, 20.0, 30.0, 40.0])
    storm_indices = np.array([0, 1, 2, 0])
    exposure = np.array([40.0, 40.0, 40.0])
    levels = np.array([5.0, 15.0, 25.0, 35.0, 45.0])
    identity = np.ones((1, 3), dtype=np.int64)

    curves, rates, ess = uq.reweighted_annual_curves(
        responses, storm_indices, identity, exposure, levels)

    lam = 3.0 / 40.0
    p_hat = np.array([1.0, 0.75, 0.5, 0.25, 0.0])
    np.testing.assert_allclose(curves[0], -np.expm1(-lam * p_hat), rtol=0, atol=1e-15)
    assert rates[0] == pytest.approx(lam, abs=1e-15)
    assert ess[0] == pytest.approx(4.0)


def test_reweighting_drops_and_weights_storms():
    # Dropping storm 0 removes its events' mass; doubling storm 2 doubles its.
    responses = np.array([10.0, 20.0, 30.0, 40.0])
    storm_indices = np.array([0, 1, 2, 0])
    exposure = np.array([40.0, 40.0, 40.0])
    levels = np.array([25.0])
    multiplicities = np.array([[0, 1, 2]], dtype=np.int64)

    curves, rates, _ = uq.reweighted_annual_curves(
        responses, storm_indices, multiplicities, exposure, levels)

    # Raw event weights: [0, 1, 2, 0] -> omega = [0, 1/3, 2/3, 0]; only the
    # 30.0 response exceeds 25.0, so p = 2/3 at lambda = 3/40.
    lam = 3.0 / 40.0
    assert rates[0] == pytest.approx(lam, abs=1e-15)
    assert curves[0][0] == pytest.approx(-np.expm1(-lam * (2.0 / 3.0)), abs=1e-15)


def test_basin_rate_scales_with_multiplicity_and_hit_probability():
    responses = np.array([1.0])
    storm_indices = np.array([0])
    exposure = np.array([40.0, 20.0])
    levels = np.array([0.5])
    multiplicities = np.array([[2, 3]], dtype=np.int64)

    _, rates, _ = uq.reweighted_annual_curves(
        responses, storm_indices, multiplicities, exposure, levels,
        basin_hit_probability=0.5)

    assert rates[0] == pytest.approx(0.5 * (2.0 / 40.0 + 3.0 / 20.0), abs=1e-15)


def test_nan_responses_count_as_non_exceeding():
    responses = np.array([np.nan, 30.0])
    storm_indices = np.array([0, 1])
    exposure = np.array([40.0, 40.0])
    levels = np.array([5.0])
    identity = np.ones((1, 2), dtype=np.int64)

    curves, rates, _ = uq.reweighted_annual_curves(
        responses, storm_indices, identity, exposure, levels)

    # The NaN (skipped/failed) event keeps its 0.5 mass but never exceeds.
    assert curves[0][0] == pytest.approx(-np.expm1(-rates[0] * 0.5), abs=1e-15)


def test_stratified_reweighting_uses_variant_stratum_masses():
    # Two strata of one storm each, one event per stratum, uniform exposure.
    responses = np.array([10.0, 30.0])
    storm_indices = np.array([0, 1])
    exposure = np.array([40.0, 40.0])
    levels = np.array([20.0])
    stratum_of_storm = np.array([0, 1])
    bin_indices = np.array([0, 1])
    multiplicities = np.array([[3, 1]], dtype=np.int64)

    curves, rates, _ = uq.reweighted_annual_curves(
        responses, storm_indices, multiplicities, exposure, levels,
        stratum_of_storm=stratum_of_storm, bin_indices=bin_indices)

    # Variant stratum masses are 3/4 and 1/4; only the stratum-1 event exceeds.
    lam = 4.0 / 40.0
    assert rates[0] == pytest.approx(lam, abs=1e-15)
    assert curves[0][0] == pytest.approx(-np.expm1(-lam * 0.25), abs=1e-15)

    # A replicate that drops every storm of one stratum is an error.
    with pytest.raises(ValueError, match="stratum 0"):
        uq.reweighted_annual_curves(
            responses, storm_indices, np.array([[0, 1]], dtype=np.int64), exposure,
            levels, stratum_of_storm=stratum_of_storm, bin_indices=bin_indices)
    # The stratified path requires the events' bins.
    with pytest.raises(ValueError, match="bin_indices"):
        uq.reweighted_annual_curves(
            responses, storm_indices, multiplicities, exposure, levels,
            stratum_of_storm=stratum_of_storm)
    # A replicate with no storms at all is an error.
    with pytest.raises(ValueError, match="no storms"):
        uq.reweighted_annual_curves(
            responses, storm_indices, np.array([[0, 0]], dtype=np.int64), exposure, levels)


def test_percentile_bands_order_and_degenerate_case():
    curves = np.array([[0.1, 0.5], [0.2, 0.6], [0.3, 0.7]])
    lower, median, upper, mean = uq.percentile_bands(curves, lower=0.1, upper=0.9)
    assert np.all(lower <= median) and np.all(median <= upper)
    np.testing.assert_allclose(median, [0.2, 0.6], rtol=0, atol=1e-15)
    np.testing.assert_allclose(mean, [0.2, 0.6], rtol=0, atol=1e-15)

    single = uq.percentile_bands(np.array([[0.4, 0.8]]))
    for band in single:
        np.testing.assert_allclose(band, [0.4, 0.8], rtol=0, atol=1e-15)

    with pytest.raises(ValueError):
        uq.percentile_bands(curves, lower=0.9, upper=0.1)


def test_year_block_bootstrap_preview_end_to_end():
    rng = np.random.default_rng(11)
    n_storms = 12
    storm_years = np.repeat(np.arange(1990, 1996), 2)
    exposure = np.full(n_storms, 30.0)
    storm_indices = rng.integers(0, n_storms, size=200)
    responses = 10.0 + 5.0 * storm_indices + rng.normal(0.0, 1.0, size=200)
    levels = np.linspace(5.0, 70.0, 14)

    preview = uq.year_block_bootstrap_preview(
        responses, storm_indices, storm_years, exposure, levels,
        n_bootstrap=200, seed=3)

    assert preview.curves.shape == (200, levels.size)
    assert preview.basin_rates.shape == (200,)
    assert np.all(preview.lower <= preview.median + 1e-15)
    assert np.all(preview.median <= preview.upper + 1e-15)
    # Curves are exceedance curves: non-increasing in the level
    assert np.all(np.diff(preview.curves, axis=1) <= 1e-15)
    assert preview.band_probabilities == (0.05, 0.95)
    assert np.all(preview.effective_sample_sizes > 0)
    # Deterministic under the same seed
    twin = uq.year_block_bootstrap_preview(
        responses, storm_indices, storm_years, exposure, levels,
        n_bootstrap=200, seed=3)
    np.testing.assert_array_equal(preview.curves, twin.curves)


def test_pair_strata_weights_use_base_masses_and_zero_empty_bands():
    # Two pair-strata bands with base masses 0.9/0.1; two equal-exposure storms.
    exposure = np.array([40.0, 40.0])
    masses = np.array([0.9, 0.1])
    storms = np.array([0, 1, 0, 1])
    bins = np.array([0, 0, 1, 1])

    weights, rates, _ = uq.replicate_event_weights(
        storms, np.array([[2, 0]], dtype=np.int64), exposure,
        bin_indices=bins, stratum_masses=masses)
    # Variant masses stay 0.9/0.1 (both bands keep mean multiplicity 1); the
    # dropped storm's events carry zero weight inside each band.
    np.testing.assert_allclose(weights[0], [0.9, 0.0, 0.1, 0.0], atol=1e-15)
    assert rates[0] == pytest.approx(2.0 / 40.0, abs=1e-15)

    # A band whose every cached event lost its storm carries exactly zero mass
    # and the surviving band renormalizes to 1 (the empty-band rule).
    lopsided = np.array([0, 0, 1, 1])
    weights, _, _ = uq.replicate_event_weights(
        lopsided, np.array([[1, 0]], dtype=np.int64), exposure,
        bin_indices=bins, stratum_masses=masses)
    np.testing.assert_allclose(weights[0], [0.5, 0.5, 0.0, 0.0], atol=1e-15)
    assert float(weights[0].sum()) == pytest.approx(1.0, abs=1e-15)

    # Zeroing every band's cached events is an error.
    with pytest.raises(ValueError, match="zeroes every stratum"):
        uq.replicate_event_weights(
            np.array([0, 0, 1, 1]), np.array([[0, 0, 5]], dtype=np.int64),
            np.array([40.0, 40.0, 40.0]), bin_indices=bins,
            stratum_masses=masses)


def test_pair_strata_argument_matrix():
    exposure = np.array([40.0, 40.0])
    storms = np.array([0, 1])
    multiplicities = np.array([[1, 1]], dtype=np.int64)
    with pytest.raises(ValueError, match="mutually exclusive"):
        uq.replicate_event_weights(
            storms, multiplicities, exposure, stratum_of_storm=np.array([0, 1]),
            bin_indices=np.array([0, 1]), stratum_masses=np.array([0.5, 0.5]))
    with pytest.raises(ValueError, match="bin_indices"):
        uq.replicate_event_weights(
            storms, multiplicities, exposure, stratum_masses=np.array([0.5, 0.5]))
    with pytest.raises(ValueError, match="stratum masses"):
        uq.replicate_event_weights(
            storms, multiplicities, exposure, bin_indices=np.array([0, 3]),
            stratum_masses=np.array([0.5, 0.5]))
    with pytest.raises(ValueError, match="basin_rate"):
        uq.replicate_event_weights(
            storms, multiplicities, exposure, basin_rate=0.0)


def test_ratio_first_replicate_rate_scales_the_base_rate():
    # Three draws of one 40-year storm against two: the exposure-mass ratio is
    # 1.5, so a declared base rate of 22 rescales ratio-first to 33.
    exposure = np.array([40.0, 40.0])
    storms = np.array([0, 1])
    _, rates, _ = uq.replicate_event_weights(
        storms, np.array([[3, 0]], dtype=np.int64), exposure, basin_rate=22.0)
    assert rates[0] == pytest.approx(33.0, abs=1e-12)
    # The identity multiset reproduces the base rate exactly.
    _, rates, _ = uq.replicate_event_weights(
        storms, np.array([[1, 1]], dtype=np.int64), exposure, basin_rate=22.0)
    assert rates[0] == 22.0


def test_levels_at_exceedance_mirrors_the_assembler_inversion():
    responses = np.array([1.0, 2.0])
    weights = np.array([0.6, 0.4])
    # Reads at the support positions return the support levels exactly; reads
    # rarer than the deepest support clamp to its level.
    reads = uq.levels_at_exceedance(responses, weights, np.array([0.4, 0.01]))
    assert reads[0] == pytest.approx(2.0, abs=1e-12)
    assert reads[1] == pytest.approx(2.0, abs=1e-12)
    # With skipped mass the cumulative stops short of 1, and more frequent
    # reads clamp to the smallest support level (the end clamp).
    short = uq.levels_at_exceedance(np.array([1.0, 2.0, np.nan]),
                                    np.array([0.5, 0.4, 0.1]),
                                    np.array([0.95]))
    assert short[0] == pytest.approx(1.0, abs=1e-12)
    # Interpolation is monotone non-increasing in the probability.
    grid = np.linspace(0.01, 0.99, 25)
    curve = uq.levels_at_exceedance(responses, weights, grid)
    assert np.all(np.diff(curve) <= 1e-12)

    # Ties merge into one support point.
    tied = uq.levels_at_exceedance(np.array([2.0, 1.0, 2.0]),
                                   np.array([0.2, 0.6, 0.2]), grid)
    np.testing.assert_allclose(tied, curve, atol=1e-12)
    # NaN responses never form support points; their mass never accumulates.
    with_nan = uq.levels_at_exceedance(np.array([1.0, np.nan, 2.0]),
                                       np.array([0.6, 0.3, 0.4]), grid)
    np.testing.assert_allclose(with_nan, curve, atol=1e-12)

    # Logarithmic interpolation reproduces a two-point read in log space (between 1000 at 0.25 and 10 at 0.75;
    # above 0.75 the floor 5, which holds mass, is read).
    logs = uq.levels_at_exceedance(np.array([10.0, 1000.0, 5.0]),
                                   np.array([0.5, 0.25, 0.25]), np.array([0.5, 0.9]),
                                   logarithmic=True)
    assert logs[0] > 10.0 and logs[0] < 1000.0 and logs[1] == 5.0

    # An all-tied sample, or a single event holding mass, reads its value, as the assembler does; a single event
    # without mass reads NaN.
    assert uq.levels_at_exceedance(np.array([5.0, 5.0]), np.array([0.5, 0.5]), np.array([0.5])).tolist() == [5.0]
    assert uq.levels_at_exceedance(np.array([5.0]), np.array([0.5]), np.array([0.5])).tolist() == [5.0]
    assert np.isnan(uq.levels_at_exceedance(np.array([5.0]), np.array([0.0]), np.array([0.5]))).all()
    with pytest.raises(ValueError, match="open interval"):
        uq.levels_at_exceedance(responses, weights, np.array([0.0]))
    with pytest.raises(ValueError, match="one shape"):
        uq.levels_at_exceedance(responses, np.array([1.0]), np.array([0.5]))


def test_monotone_map_identity_between_orientations():
    # Reading levels at the aep-at-level curve's own probabilities reproduces
    # the level grid (inside the supported range): the two orientations are the
    # same monotone step function.
    rng = np.random.default_rng(5)
    responses = rng.gamma(4.0, 2.0, size=400)
    weights = np.full(400, 1.0 / 400)
    levels = np.quantile(responses, np.linspace(0.2, 0.98, 9))
    exceedance = np.array([(weights * (responses > level)).sum() for level in levels])
    reads = uq.levels_at_exceedance(responses, weights, exceedance)
    assert np.all(np.abs(reads - levels) / levels < 0.02)


def test_levels_at_exceedance_reads_through_the_numerics_standard_normal_quantile():
    from pynumerics.distributions import standard_z  # noqa: PLC0415

    responses = np.random.default_rng(1).gamma(2.0, 3.0, 400)
    weights = np.full(400, 1.0 / 400)
    exceedance = np.logspace(-3, -0.4, 25)
    descending = np.sort(responses)[::-1]
    positions = np.minimum(np.cumsum(weights), 1.0 - 1e-16)
    expected = np.interp(np.asarray(standard_z(exceedance)), np.asarray(standard_z(positions)), descending)
    assert uq.levels_at_exceedance(responses, weights, exceedance).tolist() == expected.tolist()


def test_effective_sample_size_reads_the_weights_the_replicate_uses():
    # Two pair-strata bands with base masses 0.9/0.1: the used weights are 0.9, 0, 0.1, 0, so the effective
    # sample size is 1 / (0.81 + 0.01), not the 2 of the raw multiplicities 2, 0, 2, 0.
    weights, _, ess = uq.replicate_event_weights(
        np.array([0, 1, 0, 1]), np.array([[2, 0]], dtype=np.int64), np.array([40.0, 40.0]),
        bin_indices=np.array([0, 0, 1, 1]), stratum_masses=np.array([0.9, 0.1]))
    assert ess[0] == pytest.approx(1.0 / 0.82, rel=1e-12)
    assert ess[0] == uq.effective_sample_size(weights[0])


def test_year_block_draws_come_from_the_named_pcg64_stream_and_are_recorded():
    from stochastics.random import generator

    storm_years = np.array([1998, 1998, 2004, 2007])
    draws = uq.year_block_multiplicities(storm_years, 16, 5, observation_years=30)
    expected = generator(5, uq.YEAR_BLOCK_STREAM).integers(0, 30, size=(16, 30))
    year_of_storm = np.array([0, 0, 1, 2])
    np.testing.assert_array_equal(draws, np.stack([np.bincount(row, minlength=30)[year_of_storm] for row in expected]))
    preview = uq.year_block_bootstrap_preview(np.array([1.0, 2.0]), np.array([0, 2]), storm_years,
                                              np.full(4, 30.0), np.array([1.5]), n_bootstrap=4, seed=5,
                                              observation_years=[1998, 2004, 2007])
    assert preview.random_stream == {"generator": "PCG64", "master_seed": 5, "stream": uq.YEAR_BLOCK_STREAM}
