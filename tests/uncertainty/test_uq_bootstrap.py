"""Complete-year rainfall bootstrap access, provenance and bulk replay on the pure objects.

The dotnet-free counterpart of the retired ``tests/parity/test_rainfall_bootstrap.py``, test for test: the same three-complete-year
world with a declared gap is built from the pure catalog builders, full-weight unit-cell masks (the rasterized
unit rectangles of the parity world), ``valid_placements`` and ``ResponseKernels``, and the history through
``make_observation_history``; ``uq`` and ``exact_curve`` are the pure modules.
"""

from __future__ import annotations

import json
from datetime import datetime

import numpy as np
import pytest

from stochastics.catalog import make_catalog, make_grid, make_storm
from stochastics.catalog.observation import make_observation_history
from stochastics.geometry import CellWeightMask, valid_placements
from stochastics.transposition.kernels import ResponseKernels
from stochastics.uncertainty import exact_curve as enumeration
from stochastics.uncertainty import uq


def unit_mask(grid: object, cells: int) -> CellWeightMask:
    """The rasterized unit rectangle ``[0, cells] x [0, 1]``: full-weight cells ``0 .. cells - 1``."""
    return CellWeightMask(grid, list(range(cells)), [1.0] * cells, float(cells))


def _world(*, rate=None, rate_source="record_count", record_years=3., exposure_years=3., partial=False):
    """Three complete years, one declared gap, and two storms sharing a year."""
    grid = make_grid(0, 0, 1, 1, 1, 2, "TEST")
    storms = [
        make_storm(np.array([[depths]], np.float32), 0, 0, 1., datetime(year, month, 1), 0, 0, float(depths[0]),
                   exposure_years)
        for depths, year, month in [([0., 2.], 2000, 1), ([4., 4.], 2000, 6), ([8., 0.], 2001, 1)]
    ]
    catalog = make_catalog(grid, storms, record_years, 1., 1., arrival_rate=rate, arrival_rate_source=rate_source)
    watershed, domain = unit_mask(grid, 1), unit_mask(grid, 2)
    kernels = ResponseKernels(catalog, watershed, valid_placements(watershed, domain)).prepare()
    records = [dict(year=year, coverage="unobserved" if year == 2002 else "complete",
                    source_identity="archive-v1", spatial_support_fingerprint="domain-v1",
                    validity_evidence="hour-cell audit", selection_threshold=0.)
               for year in range(2000, 2004)]
    if partial:
        records[-1].update(coverage="partial", observed_start=datetime(2003, 1, 1),
                           observed_end_exclusive=datetime(2003, 7, 1))
    history = make_observation_history(catalog, records, candidate_archive_fingerprint="candidates-v1", start_month=1)
    return enumeration.prepare_exact_rainfall_curve(kernels, depth_units="mm", history=history)


def test_resample_preserves_within_year_storms_and_exact_depths():
    curve = _world()
    prepared = uq.prepare_rainfall_bootstrap(curve, rate_policy="record_count")
    replicate = uq.resample_rainfall_bootstrap(prepared, [2000, 2000, 2003])
    result = uq.evaluate_rainfall_replicate(replicate, [0., 2., 4., 8.])

    np.testing.assert_array_equal(result["sampled_years"], [2000, 2000, 2003])
    np.testing.assert_array_equal(result["year_multiplicities"], [2, 0, 1])
    np.testing.assert_allclose(result["event_survival"], [.75, .5, 0., 0.], atol=1e-15)
    np.testing.assert_allclose(result["exceedance_intensity"], [1., 2/3, 0., 0.], atol=1e-15)
    np.testing.assert_allclose(result["annual_exceedance"], -np.expm1(-np.array([1., 2/3, 0., 0.])), atol=1e-15)
    metadata = json.loads(json.dumps(result["metadata"]))
    assert metadata["storm_count"] == 4
    assert metadata["arrival_rate"] == pytest.approx(4/3)
    assert metadata["exposure_sum"] == pytest.approx(4/3)
    assert metadata["rate_source"] == "RecordCount"
    assert metadata["qualification_status"] == "unqualified-rainfall-bootstrap"
    assert metadata["bootstrap"]["years"] == [2000, 2001, 2003]
    assert metadata["bootstrap"]["original_curve"]["metric_fingerprint"] == curve.depth_table.metric_fingerprint
    assert metadata["bootstrap"]["original_curve"]["observation_history"]["fingerprint"] == curve.history.fingerprint
    quantiles = uq.rainfall_replicate_quantiles(replicate, [0., .1, .6, 1.])
    np.testing.assert_array_equal(quantiles["depth"], [4., 4., 2., 0.])
    assert quantiles["metadata"] == result["metadata"]


def test_identity_draw_reproduces_original_curve_without_repreparing_physics():
    curve = _world()
    prepared = uq.prepare_rainfall_bootstrap(curve, rate_policy="record_count")
    replicate = uq.resample_rainfall_bootstrap(prepared, [2000, 2001, 2003])
    depths = [0., 2., 4., 8.]
    actual = uq.evaluate_rainfall_replicate(replicate, depths, convention="inclusive")
    expected = enumeration.evaluate_rainfall_curve(curve, depths, convention="inclusive")
    for key in ("depth", "event_survival", "exceedance_intensity", "annual_exceedance"):
        np.testing.assert_allclose(actual[key], expected[key], rtol=0, atol=2e-15)
    assert actual["metadata"]["bootstrap"]["original_curve"]["context_fingerprint"] == \
        curve.depth_table.context_fingerprint


def test_observed_empty_years_form_zero_occurrence_replicates():
    prepared = uq.prepare_rainfall_bootstrap(_world(), rate_policy="record_count")
    replicate = uq.resample_rainfall_bootstrap(prepared, [2003, 2003, 2003])
    strict = uq.evaluate_rainfall_replicate(replicate, [0., 1., 8.])
    inclusive = uq.evaluate_rainfall_replicate(replicate, [0., 1., 8.], convention="inclusive")
    for key in ("event_survival", "exceedance_intensity", "annual_exceedance"):
        np.testing.assert_array_equal(strict[key], [0., 0., 0.])
    np.testing.assert_array_equal(inclusive["annual_exceedance"], [1., 0., 0.])
    assert strict["metadata"]["is_empty"]
    assert strict["metadata"]["storm_count"] == 0
    assert strict["metadata"]["arrival_rate"] == 0.
    assert strict["metadata"]["zero_annual_mass"] == 1.
    assert strict["metadata"]["maximum_depth"] == 0.
    assert strict["metadata"]["support_count"] == 0
    np.testing.assert_array_equal(uq.rainfall_replicate_quantiles(replicate, [0., 1e-18, .5, 1.])["depth"], 0.)
    with pytest.raises(ValueError, match="year|Year"):
        uq.resample_rainfall_bootstrap(prepared, [2002, 2002, 2002])
    with pytest.raises(ValueError, match="year|Year"):
        uq.resample_rainfall_bootstrap(prepared, [2000, 2003])


def test_bulk_bootstrap_is_deterministic_and_each_draw_replays_exactly():
    prepared = uq.prepare_rainfall_bootstrap(_world(), rate_policy="record_count")
    result = uq.run_rainfall_bootstrap(prepared, [0., 2., 4., 8.], n_bootstrap=128, seed=12345,
                                       convention="inclusive")
    repeated = uq.run_rainfall_bootstrap(prepared, [0., 2., 4., 8.], n_bootstrap=128, seed=12345,
                                         convention="inclusive")
    assert result["annual_exceedance"].shape == (128, 4)
    assert result["sampled_years"].shape == (128, 3)
    assert not np.any(result["sampled_years"] == 2002)
    assert np.any(result["storm_count"] == 0)
    np.testing.assert_array_equal(result["year_multiplicities"].sum(axis=1), 3)
    np.testing.assert_array_equal(result["storm_count"], result["year_multiplicities"] @ [2, 1, 0])
    np.testing.assert_allclose(result["arrival_rate"], result["storm_count"] / 3, atol=2e-15)
    for key in ("sampled_years", "year_multiplicities", "annual_exceedance", "arrival_rate"):
        np.testing.assert_array_equal(result[key], repeated[key])
    assert result["metadata"] == repeated["metadata"]
    assert result["metadata"]["seed"] == 12345
    assert result["metadata"]["convention"] == "inclusive"
    json.dumps(result["metadata"])
    for index, draw in enumerate(result["sampled_years"]):
        explicit = uq.evaluate_rainfall_replicate(uq.resample_rainfall_bootstrap(prepared, draw),
                                                  result["depth"], convention="inclusive")
        for key in ("event_survival", "exceedance_intensity", "annual_exceedance"):
            np.testing.assert_allclose(result[key][index], explicit[key], rtol=0, atol=2e-15)


@pytest.mark.parametrize("source", ["calibrated", "user_specified"])
def test_external_rate_requires_explicit_scaling_and_retains_source(source):
    curve = _world(rate=6., rate_source=source)
    with pytest.raises(ValueError, match="ScaleCatalogRate|record.count"):
        uq.prepare_rainfall_bootstrap(curve, rate_policy="record_count")
    prepared = uq.prepare_rainfall_bootstrap(curve, rate_policy="scale_catalog_rate")
    replicate = uq.resample_rainfall_bootstrap(prepared, [2000, 2000, 2003])
    result = uq.evaluate_rainfall_replicate(replicate, [2.])
    assert result["metadata"]["arrival_rate"] == 8.
    assert result["metadata"]["rate_scale"] == 6.
    assert result["metadata"]["rate_source"] == ("Calibrated" if source == "calibrated" else "UserSpecified")
    assert result["metadata"]["rate_policy"] == "ScaleCatalogRate"
    np.testing.assert_allclose(result["exceedance_intensity"], [4.], rtol=0, atol=1e-15)
    np.testing.assert_allclose(result["annual_exceedance"], [-np.expm1(-4.)], rtol=0, atol=1e-15)
    empty = uq.resample_rainfall_bootstrap(prepared, [2003, 2003, 2003])
    assert uq.evaluate_rainfall_replicate(empty, [1.])["metadata"]["arrival_rate"] == 0.


@pytest.mark.parametrize("kwargs", [{"record_years": 4.}, {"exposure_years": 4.}, {"partial": True}])
def test_incoherent_or_partial_records_are_refused(kwargs):
    with pytest.raises(ValueError, match="RecordYears|ExposureYears|complete|partial|Partial"):
        uq.prepare_rainfall_bootstrap(_world(**kwargs), rate_policy="record_count")


def test_empty_bulk_grid_preserves_resampling_shapes():
    prepared = uq.prepare_rainfall_bootstrap(_world(), rate_policy="record_count")
    result = uq.run_rainfall_bootstrap(prepared, [], n_bootstrap=2, seed=7)
    assert result["depth"].shape == (0,)
    assert result["annual_exceedance"].shape == (2, 0)
    assert result["sampled_years"].shape == (2, 3)
    replicate = uq.resample_rainfall_bootstrap(prepared, [2000, 2001, 2003])
    assert uq.evaluate_rainfall_replicate(replicate, [])["annual_exceedance"].shape == (0,)
    assert uq.rainfall_replicate_quantiles(replicate, [])["depth"].shape == (0,)
