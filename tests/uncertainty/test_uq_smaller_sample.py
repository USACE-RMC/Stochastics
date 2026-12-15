"""Smaller-sample year exposure, root diagnostics and bulk access on the pure objects.

The dotnet-free counterpart of the retired ``tests/parity/test_rainfall_smaller_sample.py``, test for test, on the pure world of
``uncertainty.test_uq_bootstrap`` (and, for the declared smooth-interior test, a four-placement world built from
the pure catalog builders, full-weight unit-cell masks, ``valid_placements`` and ``ResponseKernels``).
"""

from __future__ import annotations

import json

import numpy as np
import pytest

from stochastics.uncertainty import exact_curve as enumeration
from stochastics.uncertainty import uq
from uncertainty.test_uq_bootstrap import _world, unit_mask


@pytest.mark.parametrize("sampling", ["with_replacement", "without_replacement"])
def test_complete_year_draw_uses_its_own_exposure(sampling):
    curve = _world()
    sampler = uq.prepare_rainfall_smaller_sample(curve, rate_policy="record_count", sampling=sampling, experimental=True)
    replicate = uq.resample_rainfall_smaller_sample(sampler, [2000, 2003])
    result = uq.evaluate_rainfall_smaller_sample(replicate, [0., 2., 4., 8.])
    np.testing.assert_array_equal(result["sampled_years"], [2000, 2003])
    np.testing.assert_array_equal(result["year_multiplicities"], [1, 0, 1])
    np.testing.assert_allclose(result["exceedance_intensity"], [.75, .5, 0., 0.], atol=2e-15)
    np.testing.assert_allclose(result["annual_exceedance"], -np.expm1(-np.array([.75, .5, 0., 0.])), atol=2e-15)
    assert result["metadata"]["sample_year_count"] == 2
    assert result["metadata"]["arrival_rate"] == 1.
    assert result["metadata"]["exposure_sum"] == 1.
    assert result["metadata"]["sampler"]["years"] == [2000, 2001, 2003]
    assert result["metadata"]["sampler"]["original_curve"]["metric_fingerprint"] == curve.depth_table.metric_fingerprint
    json.dumps(result["metadata"])
    for value in result.values():
        if isinstance(value, np.ndarray):
            assert not value.flags.writeable


def test_replacement_duplicates_and_subsample_duplicates_are_distinct():
    curve = _world()
    bootstrap = uq.prepare_rainfall_smaller_sample(curve, rate_policy="record_count", sampling="with_replacement", experimental=True)
    replicate = uq.resample_rainfall_smaller_sample(bootstrap, [2000, 2000])
    result = uq.evaluate_rainfall_smaller_sample(replicate, [2.])
    assert result["metadata"]["storm_count"] == 4
    assert result["metadata"]["arrival_rate"] == 2.
    np.testing.assert_allclose(result["exceedance_intensity"], [1.], atol=2e-15)
    subsample = uq.prepare_rainfall_smaller_sample(curve, rate_policy="record_count", sampling="without_replacement", experimental=True)
    with pytest.raises(ValueError, match="duplicate|distinct|replacement|unique"):
        uq.resample_rainfall_smaller_sample(subsample, [2000, 2000])
    with pytest.raises(ValueError, match="year|Year"):
        uq.resample_rainfall_smaller_sample(bootstrap, [2002])


def test_empty_observed_year_remains_a_zero_occurrence_draw():
    sampler = uq.prepare_rainfall_smaller_sample(_world(), rate_policy="record_count", sampling="with_replacement", experimental=True)
    replicate = uq.resample_rainfall_smaller_sample(sampler, [2003])
    result = uq.evaluate_rainfall_smaller_sample(replicate, [0., 1.])
    np.testing.assert_array_equal(result["annual_exceedance"], [0., 0.])
    assert result["metadata"]["is_empty"]
    assert result["metadata"]["arrival_rate"] == 0.
    inclusive = uq.evaluate_rainfall_smaller_sample(replicate, [0., 1.], convention="inclusive")
    np.testing.assert_array_equal(inclusive["annual_exceedance"], [1., 0.])
    np.testing.assert_array_equal(uq.rainfall_smaller_sample_quantiles(replicate, [0., .5, 1.])["depth"], 0.)


@pytest.mark.parametrize("sampling", ["with_replacement", "without_replacement"])
def test_bulk_draws_replay_and_are_read_only(sampling):
    sampler = uq.prepare_rainfall_smaller_sample(_world(), rate_policy="record_count", sampling=sampling, experimental=True)
    result = uq.run_rainfall_smaller_sample(sampler, [0., 2., 4., 8.], sample_year_count=2, n_replicates=64, seed=7)
    repeated = uq.run_rainfall_smaller_sample(sampler, [0., 2., 4., 8.], sample_year_count=2, n_replicates=64, seed=7)
    assert result["annual_exceedance"].shape == (64, 4)
    assert result["sampled_years"].shape == (64, 2)
    assert result["year_multiplicities"].shape == (64, 3)
    np.testing.assert_array_equal(result["year_multiplicities"].sum(axis=1), 2)
    np.testing.assert_allclose(result["arrival_rate"], result["storm_count"] / 2, atol=2e-15)
    for key, value in result.items():
        if isinstance(value, np.ndarray):
            assert not value.flags.writeable
            np.testing.assert_array_equal(value, repeated[key])
    for index, draw in enumerate(result["sampled_years"]):
        if sampling == "without_replacement":
            assert len(set(draw)) == 2
        explicit = uq.evaluate_rainfall_smaller_sample(uq.resample_rainfall_smaller_sample(sampler, draw),
                                                       result["depth"])
        np.testing.assert_allclose(result["annual_exceedance"][index], explicit["annual_exceedance"], atol=2e-15)


def test_conditional_rate_factor_and_original_ordinary_bootstrap_contract():
    curve = _world(rate=6., rate_source="calibrated")
    sampler = uq.prepare_rainfall_smaller_sample(curve, rate_policy="scale_catalog_rate", sampling="with_replacement", experimental=True)
    result = uq.evaluate_rainfall_smaller_sample(uq.resample_rainfall_smaller_sample(sampler, [2000, 2003]), [2.])
    assert result["metadata"]["rate_source"] == "Calibrated"
    assert result["metadata"]["arrival_rate"] == 6.
    np.testing.assert_allclose(result["exceedance_intensity"], [3.], atol=2e-15)
    ordinary = uq.prepare_rainfall_bootstrap(_world(), rate_policy="record_count")
    with pytest.raises(ValueError, match="year|Year"):
        uq.resample_rainfall_bootstrap(ordinary, [2000, 2003])
    identity = uq.evaluate_rainfall_smaller_sample(
        uq.resample_rainfall_smaller_sample(
            uq.prepare_rainfall_smaller_sample(_world(), rate_policy="record_count", sampling="with_replacement", experimental=True),
            [2000, 2001, 2003]), [2.])
    np.testing.assert_allclose(identity["annual_exceedance"],
                               enumeration.evaluate_rainfall_curve(_world(), [2.])["annual_exceedance"], atol=2e-15)


def _assumptions(**kwargs):
    declared = dict(independent_stationary_complete_years=True, positive_finite_year_variance=True,
                    fixed_rate_factor=True, evidence="Synthetic iid observed-year construction; rate factor is fixed.",
                    missingness_ignorable=True, year_boundary_independence=True)
    declared.update(kwargs)
    return uq.make_rainfall_root_assumptions(**declared)


@pytest.mark.parametrize("statistic,key", [("intensity", "exceedance_intensity"), ("annual_aep", "annual_exceedance")])
def test_normalized_fixed_depth_roots_center_at_full_estimate_and_invert(statistic, key):
    curve = _world()
    sampler = uq.prepare_rainfall_smaller_sample(curve, rate_policy="record_count", sampling="with_replacement", experimental=True)
    result = uq.run_rainfall_smaller_sample(sampler, [2.], sample_year_count=2, n_replicates=128, seed=12345)
    roots = uq.rainfall_normalized_roots(result, statistic=statistic, ordinate=2., assumptions=_assumptions(),
                                         alpha=.1)
    full = enumeration.evaluate_rainfall_curve(curve, [2.])[key][0]
    np.testing.assert_allclose(roots["estimate"], result[key][:, 0], atol=2e-15)
    np.testing.assert_allclose(roots["root"], np.sqrt(2.) * (result[key][:, 0] - full), atol=2e-15)
    assert roots["metadata"]["is_available"]
    assert roots["metadata"]["full_estimate"] == pytest.approx(full)
    # Independent empirical type-7 quantiles verify sign, reversed endpoints, and the original n rate in interval
    # inversion. No percentile rescaling.
    root_limits = np.quantile(roots["root"], [.05, .95], method="linear")
    np.testing.assert_allclose(roots["interval"], full - root_limits[::-1] / np.sqrt(3.), atol=2e-15)
    assert roots["root"].shape == (128,)
    assert not roots["root"].flags.writeable
    assert roots["metadata"]["assumptions"]["missingness_ignorable"]
    json.dumps(roots["metadata"], allow_nan=False)


def test_unavailable_root_preserves_all_draws_and_failure_diagnostics():
    sampler = uq.prepare_rainfall_smaller_sample(_world(), rate_policy="record_count", sampling="with_replacement", experimental=True)
    result = uq.run_rainfall_smaller_sample(sampler, [2.], sample_year_count=2, n_replicates=16, seed=7)
    unavailable = uq.rainfall_normalized_roots(result, statistic="intensity", ordinate=2.,
                                               assumptions=_assumptions(independent_stationary_complete_years=False))
    assert not unavailable["metadata"]["is_available"]
    assert unavailable["metadata"]["status"] != "Available"
    assert unavailable["estimate"].shape == unavailable["root"].shape == (16,)
    assert unavailable["replicate_status"].shape == (16,)
    assert np.all(np.isnan(unavailable["interval"]))
    depth = uq.rainfall_normalized_roots(result, statistic="depth", ordinate=.1, assumptions=_assumptions())
    assert not depth["metadata"]["is_available"]
    assert np.all(np.isnan(depth["interval"]))
    ceiling = uq.rainfall_normalized_roots(result, statistic="depth", ordinate=0.,
                                           assumptions=_assumptions(smooth_interior_slope_magnitude=1.,
                                                                    smooth_interior_evidence="Declared smooth parent"))
    assert not ceiling["metadata"]["is_available"]


def test_candidate_grids_and_selection_retain_native_adjacent_diagnostics():
    np.testing.assert_array_equal(uq.rainfall_sample_size_candidates(9), [3, 4, 7])
    np.testing.assert_array_equal(uq.rainfall_sample_size_candidates(9, rule="geometric"), [9, 7, 6, 4, 3, 2, 1])
    assert not uq.rainfall_sample_size_candidates(9).flags.writeable
    sampler = uq.prepare_rainfall_smaller_sample(_world(), rate_policy="record_count", sampling="with_replacement", experimental=True)
    selected = uq.select_rainfall_sample_size(sampler, statistic="intensity", ordinate=2., assumptions=_assumptions(),
                                              n_replicates=64, seed=7)
    sizes = [item["metadata"]["result"]["sample_year_count"] for item in selected["candidates"]]
    np.testing.assert_array_equal(sizes, uq.rainfall_sample_size_candidates(3, rule="geometric"))
    np.testing.assert_array_equal(selected["adjacent_larger_m"], sizes[:-1])
    np.testing.assert_array_equal(selected["adjacent_smaller_m"], sizes[1:])
    assert selected["adjacent_status"].shape == selected["adjacent_ks"].shape
    valid = np.isfinite(selected["adjacent_ks"])
    if valid.any():
        distances = selected["adjacent_ks"]
        tied_sizes = selected["adjacent_larger_m"][distances == np.min(distances[valid])]
        np.testing.assert_array_equal(selected["minimizing_sample_year_counts"], tied_sizes)
        assert selected["metadata"]["selected_sample_year_count"] == max(tied_sizes)
    for candidate in selected["candidates"]:
        assert candidate["root"].shape == (64,)
        assert candidate["draws"]["sampled_years"].shape == (64, candidate["metadata"]["result"]["sample_year_count"])
    json.dumps(selected["metadata"], allow_nan=False)


def test_selection_unavailable_candidates_are_not_filtered_or_bridged():
    sampler = uq.prepare_rainfall_smaller_sample(_world(), rate_policy="record_count", sampling="without_replacement", experimental=True)
    selected = uq.select_rainfall_sample_size(sampler, statistic="intensity", ordinate=2.,
                                              assumptions=_assumptions(independent_stationary_complete_years=False),
                                              n_replicates=16, seed=7)
    assert selected["metadata"]["selected_sample_year_count"] == 0
    assert selected["metadata"]["selection_scope"]
    assert len(selected["candidates"]) == len(uq.rainfall_sample_size_candidates(3, rule="geometric"))
    assert np.all(np.isnan(selected["adjacent_ks"]))
    assert all(candidate["estimate"].shape == (16,) for candidate in selected["candidates"])


@pytest.mark.parametrize("kwargs", [{"record_years": 4.}, {"exposure_years": 4.}, {"partial": True}])
def test_smaller_sample_preserves_complete_year_eligibility(kwargs):
    with pytest.raises(ValueError, match="RecordYears|ExposureYears|complete|partial|Partial"):
        uq.prepare_rainfall_smaller_sample(_world(**kwargs), rate_policy="record_count", sampling="with_replacement", experimental=True)


def test_gap_and_zero_log_failures_are_explicit_and_json_exportable():
    sampler = uq.prepare_rainfall_smaller_sample(_world(), rate_policy="record_count", sampling="with_replacement", experimental=True)
    result = uq.run_rainfall_smaller_sample(sampler, [2.], sample_year_count=2, n_replicates=16, seed=7)
    gap = uq.rainfall_normalized_roots(result, statistic="intensity", ordinate=2.,
                                       assumptions=_assumptions(missingness_ignorable=False))
    assert not gap["metadata"]["is_available"]
    assert "gap" in gap["metadata"]["status"]
    zero = uq.rainfall_normalized_roots(result, statistic="log_depth", ordinate=1., assumptions=_assumptions())
    np.testing.assert_array_equal(zero["raw_estimate"], 0.)
    assert zero["metadata"]["raw_full_estimate"] == 0.
    assert zero["metadata"]["full_estimate"] is None
    assert not zero["metadata"]["is_available"]
    assert all("zero" in reason for reason in zero["replicate_status"])
    assert np.all(np.isnan(zero["interval"]))
    json.dumps(zero["metadata"], allow_nan=False)


def test_empty_reporting_grid_keeps_year_draw_shapes():
    sampler = uq.prepare_rainfall_smaller_sample(_world(), rate_policy="record_count", sampling="without_replacement", experimental=True)
    result = uq.run_rainfall_smaller_sample(sampler, [], sample_year_count=2, n_replicates=3, seed=7)
    assert result["depth"].shape == (0,)
    assert result["annual_exceedance"].shape == (3, 0)
    assert result["sampled_years"].shape == (3, 2)
    assert result["year_multiplicities"].shape == (3, 3)


def test_declared_smooth_interior_depth_and_log_depth_roots_match_physical_rank_oracle():
    from datetime import datetime

    from stochastics.catalog import make_catalog, make_grid, make_storm
    from stochastics.catalog.observation import make_observation_history
    from stochastics.geometry import valid_placements
    from stochastics.transposition.kernels import ResponseKernels

    # A finite arithmetic fixture tests the explicit declaration path. Its empirical atoms do not independently
    # establish a smooth limiting law.
    physical_depths = {2000 + index: np.array([low, low + 1., low + 2., 100.])
                       for index, low in enumerate([1., 5., 9., 13.])}
    grid = make_grid(0., 0., 1., 1., 1, 4, "TEST")
    storms = [make_storm(np.array([[depths]], dtype=np.float32), 0, 0, 1., datetime(year, 6, 1), 0, 0,
                         float(depths.mean()), 4.)
              for year, depths in physical_depths.items()]
    catalog = make_catalog(grid, storms, 4., 1., 1.)
    watershed, domain = unit_mask(grid, 1), unit_mask(grid, 4)
    kernels = ResponseKernels(catalog, watershed, valid_placements(watershed, domain)).prepare()
    history = make_observation_history(catalog, [
        dict(year=year, coverage="complete", source_identity="synthetic-iid-years",
             spatial_support_fingerprint="four-equal-placements", validity_evidence="Complete synthetic year",
             selection_threshold=0.)
        for year in physical_depths
    ], start_month=1)
    curve = enumeration.prepare_exact_rainfall_curve(kernels, depth_units="mm", history=history)
    sampler = uq.prepare_rainfall_smaller_sample(curve, rate_policy="record_count", sampling="with_replacement", experimental=True)
    result = uq.run_rainfall_smaller_sample(sampler, [], sample_year_count=2, n_replicates=256, seed=73)
    assumptions = _assumptions(smooth_interior_slope_magnitude=.1,
                               smooth_interior_evidence="Declared positive unique interior smooth-parent target and "
                                                        "local regularity.")
    aep, alpha = .5, .05
    # The rate is one storm per year for both original and m-year draws. The Poisson annual CDF inverse therefore
    # has event-CDF target 1+log(1-AEP). Each physical placement is equally weighted; inversion is an exact ceiling
    # rank on the original atoms, independent of the quantile calls.
    event_cdf = 1. + np.log1p(-aep)

    def physical_quantile(years):
        atoms = np.sort(np.concatenate([physical_depths[int(year)] for year in years]))
        return atoms[int(np.ceil(event_cdf * len(atoms))) - 1]

    full = physical_quantile(physical_depths)
    assert full == 6.
    expected_depths = np.array([physical_quantile(draw) for draw in result["sampled_years"]])
    assert np.all((expected_depths > 0.) & (expected_depths < 100.))
    for statistic in ("depth", "log_depth"):
        roots = uq.rainfall_normalized_roots(result, statistic=statistic, ordinate=aep, assumptions=assumptions,
                                             alpha=alpha)
        full_estimate = np.log(full) if statistic == "log_depth" else full
        estimates = np.log(expected_depths) if statistic == "log_depth" else expected_depths
        expected_roots = np.sqrt(2.) * (estimates - full_estimate)
        root_limits = np.quantile(expected_roots, [alpha / 2., 1. - alpha / 2.], method="linear")
        interval = full_estimate - root_limits[::-1] / np.sqrt(4.)
        if statistic == "log_depth":
            interval = np.exp(interval)
        assert roots["metadata"]["is_available"]
        assert roots["metadata"]["full_estimate"] == pytest.approx(full_estimate)
        assert roots["metadata"]["raw_full_estimate"] == full
        np.testing.assert_array_equal(roots["replicate_status"], "finite")
        np.testing.assert_allclose(roots["raw_estimate"], expected_depths, rtol=0, atol=2e-15)
        np.testing.assert_allclose(roots["estimate"], estimates, rtol=0, atol=2e-15)
        np.testing.assert_allclose(roots["root"], expected_roots, rtol=0, atol=2e-15)
        np.testing.assert_allclose(roots["interval"], interval, rtol=0, atol=2e-14)
