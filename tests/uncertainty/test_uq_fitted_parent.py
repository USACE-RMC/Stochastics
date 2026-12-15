"""Original-storm coupled Poisson-GPD refits and bulk contracts on the pure objects.

The dotnet-free counterpart of the retired ``tests/parity/test_rainfall_fitted_parent.py``, test for test: the one-cell original
storm worlds are built from the pure catalog builders and ``make_observation_history``, the pattern table from a
full-weight unit-cell mask, ``valid_placements``, ``ResponseKernels`` and ``TranspositionDepthTable``, and the
same-record binding's ``native`` handle is a pure ``stochastics.sampling.events.SstEventSampler`` sampled through
``sample_events``.
"""

from __future__ import annotations

import json
from datetime import datetime

import numpy as np
import pytest

from stochastics.catalog import make_catalog, make_grid, make_storm
from stochastics.catalog.observation import make_observation_history
from stochastics.geometry import valid_placements
from stochastics.sampling.events import SstEventSampler, sample_events
from stochastics.transposition.depth_table import TranspositionDepthTable
from stochastics.transposition.kernels import ResponseKernels
from stochastics.uncertainty import uq
from uncertainty.test_uq_bootstrap import unit_mask


def _pattern_table(parent):
    mask = unit_mask(parent.catalog.grid, 1)
    kernels = ResponseKernels(parent.catalog, mask, valid_placements(mask, mask)).prepare()
    return TranspositionDepthTable.create(kernels, 1.)


def _parent_world(excesses, years, *, n_years=4, threshold=5., hit_probability=.25):
    grid = make_grid(0., 0., 1., 1., 1, 1, "TEST")
    day_counts = {}
    storms = []
    for excess, year in zip(excesses, years, strict=True):
        day_counts[year] = day_counts.get(year, 0) + 1
        magnitude = threshold + excess
        storms.append(make_storm(np.array([[[magnitude]]], np.float32), 0, 0, 1., datetime(year, 6, day_counts[year]),
                                 0, 0, magnitude, float(n_years)))
    catalog = make_catalog(grid, storms, float(n_years), 1., 1.)
    history = make_observation_history(catalog, [
        dict(year=2000 + index, coverage="complete", source_identity="original-magnitudes-v1",
             spatial_support_fingerprint="fixed-domain", validity_evidence="Complete generated year",
             selection_threshold=threshold)
        for index in range(n_years)
    ], start_month=1)
    assumptions = uq.make_rainfall_parent_assumptions(
        complete_above_threshold_observation=True, independent_stationary_years=True,
        poisson_gpd_observation_law=True, evidence="Declared complete iid Poisson–GPD observation design.")
    return uq.prepare_rainfall_fitted_parent(
        catalog, history, np.asarray(excesses) + threshold, threshold=threshold,
        source_identity="original-magnitudes-v1",
        magnitude_definition="Original domain scalar storm mark with separately declared independent basin hit",
        depth_units="mm", hit_probability=hit_probability, assumptions=assumptions, experimental=True)


def _two_lmoments(values):
    ordered = np.sort(values)
    n = len(ordered)
    l1 = ordered.mean()
    l2 = np.dot(2 * np.arange(1, n + 1) - n - 1, ordered) / (n * (n - 1))
    return l1 * (l1 / l2 - 1), 2 - l1 / l2


@pytest.mark.parametrize("excesses,scale,shape", [
    ([1., 3., 6., 10.], 5., 0.),
    ([1., 2., 3., 4.], 5., -1.),
    ([1., 2., 3., 20.], 65/29, 19/29),
])
def test_source_two_lmoment_estimator_and_coupled_count_rate(excesses, scale, shape):
    parent = _parent_world(excesses, [2000, 2001, 2002, 2003])
    data = uq.evaluate_rainfall_parent_refit(parent.source_fit, [0., 5., 10.], aeps=[.1])
    assert data["metadata"]["is_available"]
    assert data["metadata"]["storm_count"] == 4
    assert data["metadata"]["observation_year_count"] == 4
    assert data["metadata"]["domain_arrival_rate"] == 1.
    assert data["metadata"]["effective_arrival_rate"] == .25
    assert data["metadata"]["scale"] == pytest.approx(scale)
    assert data["metadata"]["shape"] == pytest.approx(shape)
    assert data["metadata"]["parent"]["hit_probability"] == .25
    json.dumps(data["metadata"], allow_nan=False)


def test_annual_poisson_lower_tail_atom_and_exponential_quantile_oracle():
    parent = _parent_world([1., 3., 6., 10.], [2000, 2001, 2002, 2003])
    depths = np.array([-1., 0., 4., 5., 10.])
    data = uq.evaluate_rainfall_parent_refit(parent.source_fit, depths, aeps=[.1, .3])
    expected = np.array([0., np.exp(-.25), np.exp(-.25), np.exp(-.25), np.exp(-.25 * np.exp(-1.))])
    np.testing.assert_allclose(data["annual_cdf"], expected, atol=2e-15)
    np.testing.assert_allclose(data["annual_quantile"], [5. + 5. * np.log(.25 / -np.log1p(-.1)), 0.], atol=2e-14)
    np.testing.assert_array_equal(data["raw_annual_cdf"], data["annual_cdf"])
    assert not data["annual_cdf"].flags.writeable


def test_explicit_draw_keeps_scalar_identity_and_refits_same_record():
    parent = _parent_world([1., 3., 6., 10.], [2000, 2001, 2002, 2003])
    draw = uq.resample_rainfall_fitted_parent(parent, [2000, 2000, 2001, 2002])
    data = uq.evaluate_rainfall_parent_refit(draw, [10.])
    scale, shape = _two_lmoments([1., 1., 3., 6.])
    assert data["metadata"]["scale"] == pytest.approx(scale)
    assert data["metadata"]["shape"] == pytest.approx(shape)
    np.testing.assert_array_equal(data["sampled_years"], [2000, 2000, 2001, 2002])
    np.testing.assert_array_equal(data["year_multiplicities"], [2, 1, 1, 0])
    np.testing.assert_array_equal(np.sort(data["magnitudes"]), [6., 6., 8., 11.])
    with pytest.raises(ValueError, match="year|Year"):
        uq.resample_rainfall_fitted_parent(parent, [2000, 2001])


def test_complete_year_coupling_and_mean_annual_cdf_preserve_every_row():
    # Every year contains balanced repeats of four excesses, so all refits have adequate counts and support while
    # year counts and occurrence rates vary.
    excesses, years = [], []
    for index in range(4):
        block = [1., 3., 6., 10.] * (index + 1)
        excesses.extend(block)
        years.extend([2000 + index] * len(block))
    parent = _parent_world(excesses, years)
    result = uq.run_rainfall_fitted_parent(parent, [0., 5., 10., 20.], aeps=[.01, .1], method="coupled_year",
                                           n_replicates=128, seed=23)
    np.testing.assert_array_equal(result["year_multiplicities"].sum(axis=1), 4)
    np.testing.assert_array_equal(result["storm_count"], result["year_multiplicities"] @ [4, 8, 12, 16])
    np.testing.assert_allclose(result["domain_arrival_rate"], result["storm_count"] / 4., atol=2e-15)
    np.testing.assert_allclose(result["effective_arrival_rate"], .25 * result["domain_arrival_rate"], atol=2e-15)
    assert np.all(result["fit_available"])
    np.testing.assert_allclose(result["mean_annual_cdf"], result["raw_annual_cdf"].mean(axis=0), atol=2e-15)
    assert result["raw_annual_cdf"].shape == (128, 4)
    assert result["raw_annual_quantile"].shape == (128, 2)
    assert result["annual_quantile_interval"].shape == (2, 2)
    for value in result.values():
        if isinstance(value, np.ndarray):
            assert not value.flags.writeable
    repeated = uq.run_rainfall_fitted_parent(parent, [0., 5., 10., 20.], aeps=[.01, .1], method="coupled_year",
                                             n_replicates=128, seed=23)
    np.testing.assert_array_equal(result["sampled_years"], repeated["sampled_years"])
    json.dumps(result["metadata"], allow_nan=False)


def test_empty_year_fit_failure_and_parametric_failures_are_not_dropped():
    parent = _parent_world([1., 3., 6., 10.], [2000, 2001, 2002, 2003], n_years=5)
    empty = uq.evaluate_rainfall_parent_refit(uq.resample_rainfall_fitted_parent(parent, [2004] * 5), [0., 5., 10.],
                                              aeps=[.1])
    assert not empty["metadata"]["is_available"]
    assert empty["metadata"]["storm_count"] == 0
    assert empty["metadata"]["domain_arrival_rate"] == 0.
    np.testing.assert_array_equal(empty["raw_annual_cdf"], 1.)
    assert np.all(np.isnan(empty["annual_cdf"]))
    result = uq.run_rainfall_fitted_parent(parent, [0., 5., 10.], aeps=[.1], method="parametric", n_replicates=256,
                                           seed=41)
    assert result["fit_available"].shape == (256,)
    assert np.any(~result["fit_available"])
    assert result["raw_annual_cdf"].shape == (256, 3)
    assert result["sampled_years"].shape == result["year_multiplicities"].shape == (256, 0)
    assert np.all(np.isnan(result["mean_annual_cdf"]))
    assert np.all(np.isnan(result["annual_quantile_interval"]))
    assert result["metadata"]["mean_annual_cdf_status"]
    json.dumps(result["metadata"], allow_nan=False)


def test_original_scalar_audit_retains_equal_and_below_threshold_observations():
    parent = _parent_world([1., 3., 6., 10., 0., -1.], [2000, 2001, 2002, 2003, 2001, 2002])
    audit = uq.rainfall_fitted_parent_observations(parent)
    np.testing.assert_array_equal(audit["storm_index"], np.arange(6))
    np.testing.assert_array_equal(audit["magnitude"], [6., 8., 11., 15., 5., 4.])
    np.testing.assert_array_equal(audit["selected"], [True, True, True, True, False, False])
    np.testing.assert_array_equal(audit["years"], [2000, 2001, 2002, 2003])
    assert audit["metadata"]["threshold_policy"] == "fixed"
    assert audit["metadata"]["source_identity"] == "original-magnitudes-v1"
    assert audit["metadata"]["shape_convention"] == "hydrologic-xi;Numerics-kappa=-xi"
    assert not audit["magnitude"].flags.writeable
    json.dumps(audit["metadata"], allow_nan=False)


def test_observed_support_failure_retains_raw_source_fit_without_usable_law():
    parent = _parent_world([100., 101., 102., 200.], [2000, 2001, 2002, 2003])
    result = uq.evaluate_rainfall_parent_refit(parent.source_fit, [0., 5., 105., 205.], aeps=[.1])
    expected_scale, expected_shape = _two_lmoments([100., 101., 102., 200.])
    assert result["metadata"]["has_valid_parameters"]
    assert not result["metadata"]["is_available"]
    assert result["metadata"]["scale"] == pytest.approx(expected_scale)
    assert result["metadata"]["shape"] == pytest.approx(expected_shape)
    assert result["metadata"]["upper_endpoint"] < 205.
    assert result["metadata"]["warnings"]
    assert np.all(np.isnan(result["annual_cdf"]))
    assert np.all(np.isfinite(result["raw_annual_cdf"]))
    json.dumps(result["metadata"], allow_nan=False)


def test_ungenerated_parametric_refit_retains_nan_rows_and_strict_json_metadata():
    parent = _parent_world([1., 3., 6.], [2000, 2001, 2002])
    assert not parent.source_fit.is_available
    ungenerated = parent.run_parametric(2, 9).refits[0]
    result = uq.evaluate_rainfall_parent_refit(ungenerated, [0., 5., 10.], aeps=[.1])
    assert result["metadata"]["storm_count"] is None
    assert result["metadata"]["domain_arrival_rate"] is None
    assert result["metadata"]["effective_arrival_rate"] is None
    assert "no-parametric-world-generated" in result["metadata"]["status"]
    assert np.isnan(result["fit_parameters"][0])
    assert np.all(np.isnan(result["fit_parameters"][2:4]))
    assert np.all(np.isnan(result["raw_annual_cdf"]))
    assert len(result["magnitudes"]) == 0
    json.dumps(result["metadata"], allow_nan=False)


def test_same_record_pattern_binding_retains_selected_original_counts_and_provenance(tmp_path):
    from stochastics.uncertainty import products as rainfall_products
    parent = _parent_world([-1., 0., 1., 3., 5., 7., 9., 11.], [2000, 2000, 2000, 2000, 2002, 2003, 2003, 2003],
                           hit_probability=1.)
    refit = uq.resample_rainfall_fitted_parent(parent, [2000, 2001, 2000, 2003])
    table = _pattern_table(parent)
    product = uq.bind_rainfall_parent_patterns(
        refit, table, critical_duration_hours=1., depth_units="mm",
        basin_magnitude_evidence="Original scalars are the one-hour basin metric of these original patterns.",
        band_probability_ends=[1.])
    np.testing.assert_array_equal(product["storm_multiplicities"], [0, 0, 2, 2, 0, 1, 1, 1])
    assert product["metadata"]["arrival_rate"] == 7/4
    assert product["metadata"]["refit"]["fingerprint"] == refit.fingerprint
    assert not product["storm_multiplicities"].flags.writeable
    assert isinstance(product["native"], SstEventSampler)
    draws = sample_events(product["native"], np.random.default_rng(17).random((50, 4)))
    assert np.all(product["storm_multiplicities"][draws["storm_index"]] > 0)
    receipt = rainfall_products.save_rainfall_product(product, tmp_path / "binding.zip")
    loaded = rainfall_products.load_rainfall_product(receipt["path"], expected_sha256=receipt["sha256"])
    assert loaded["metadata"] == product["metadata"]
    assert "native" not in loaded
    with pytest.raises(NotImplementedError, match="[Hh]it|[Dd]omain"):
        domain = _parent_world([1., 3., 6., 10.], [2000, 2001, 2002, 2003], hit_probability=.25)
        uq.bind_rainfall_parent_patterns(domain.source_fit, _pattern_table(domain), critical_duration_hours=1.,
                                         depth_units="mm", basin_magnitude_evidence="Domain marks need a separate "
                                                                                    "mapping.",
                                         band_probability_ends=[1.])
