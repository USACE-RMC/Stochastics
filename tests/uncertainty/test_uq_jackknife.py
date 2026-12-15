"""Circular complete-year rainfall deletions, intervals and influence access on the pure objects.

A hand-counted two-placement world with an explicit missing calendar year is built from the pure catalog builders, full-weight
unit-cell masks, ``valid_placements`` and ``ResponseKernels``; the bulk sensitivity test compares the ``uq``
product with the pure ``CircularYearRainfallJackknife.run``.
"""

from __future__ import annotations

import json
from datetime import datetime

import numpy as np
import pytest

from stochastics.catalog import make_catalog, make_grid, make_storm
from stochastics.catalog.observation import make_observation_history
from stochastics.geometry import valid_placements
from stochastics.transposition.kernels import ResponseKernels
from stochastics.uncertainty import exact_curve as enumeration
from stochastics.uncertainty import uq
from uncertainty.test_uq_bootstrap import unit_mask

_YEARS = [2000, 2001, 2003, 2004, 2005, 2006, 2007, 2008]


def _world(*, year_count=8, sparse=False, rate=None, rate_source="record_count"):
    """A hand-counted two-placement catalog with an explicit missing calendar year."""
    years = _YEARS[:year_count]
    grid = make_grid(0, 0, 1, 1, 1, 2, "TEST")
    if sparse:
        specs = [([0., 2.], 2000), ([4., 4.], 2000), ([8., 0.], 2001), ([0., 0.], 2004)]
        specs = [(depths, year) for depths, year in specs if year in years]
    else:
        specs = [([depth, depth], year) for depth, year in zip([2., 4., 8., 12., 16., 20., 24., 28.], years)]
        if year_count == 8:
            specs.append(([4., 4.], 2000))
    storms = [make_storm(np.array([[depths]], np.float32), 0, 0, 1., datetime(year, 1, 1), 0, 0, max(depths),
                         float(year_count))
              for depths, year in specs]
    catalog = make_catalog(grid, storms, float(year_count), 1., 1., arrival_rate=rate, arrival_rate_source=rate_source)
    watershed, domain = unit_mask(grid, 1), unit_mask(grid, 2)
    kernels = ResponseKernels(catalog, watershed, valid_placements(watershed, domain)).prepare()
    history = make_observation_history(catalog, [
        dict(year=year, coverage="complete" if year in years else "unobserved",
             source_identity="archive-v1", spatial_support_fingerprint="domain-v1",
             validity_evidence="complete hour-cell audit", selection_threshold=0.)
        for year in range(years[0], years[-1] + 1)
    ], candidate_archive_fingerprint="candidates-v1", start_month=1)
    return enumeration.prepare_exact_rainfall_curve(kernels, depth_units="mm", history=history)


def test_wrapped_deletion_keeps_original_labels_and_uses_retained_exposure():
    curve = _world()
    prepared = uq.prepare_rainfall_jackknife(curve, rate_policy="record_count", experimental=True)
    deletion = uq.delete_rainfall_years(prepared, start_index=6)
    result = uq.evaluate_rainfall_deletion(deletion, [0., 12., 16., 20.])

    np.testing.assert_array_equal(result["deleted_years"], [2007, 2008, 2000, 2001, 2003])
    np.testing.assert_array_equal(result["retained_years"], [2004, 2005, 2006])
    np.testing.assert_array_equal(result["year_multiplicities"], [0, 0, 0, 1, 1, 1, 0, 0])
    np.testing.assert_allclose(result["event_survival"], [1., 2/3, 1/3, 0.], atol=2e-15)
    np.testing.assert_allclose(result["exceedance_intensity"], [1., 2/3, 1/3, 0.], atol=2e-15)
    metadata = json.loads(json.dumps(result["metadata"]))
    assert metadata["retained_year_count"] == 3
    assert metadata["storm_count"] == 3
    assert metadata["exposure_sum"] == 1.
    assert metadata["arrival_rate"] == 1.
    assert metadata["rate_source"] == "RecordCount"
    assert metadata["rate_scale"] == 1.
    assert metadata["maximum_depth"] == 20.
    assert metadata["jackknife"]["years"] == _YEARS
    assert metadata["jackknife"]["original_curve"]["metric_fingerprint"] == curve.depth_table.metric_fingerprint
    assert metadata["jackknife"]["original_curve"]["observation_history"]["fingerprint"] == curve.history.fingerprint
    quantiles = uq.rainfall_deletion_quantiles(deletion, [.5, .2, .01, 0.])
    np.testing.assert_array_equal(quantiles["depth"], [12., 20., 20., 20.])
    assert quantiles["metadata"] == metadata


@pytest.mark.parametrize("delete_count", [3, 5, 7])
def test_bulk_sensitivity_preserves_every_deletion_and_exact_quantile(delete_count):
    prepared = uq.prepare_rainfall_jackknife(_world(), rate_policy="record_count", experimental=True)
    aeps = np.array([.5, .2, .01, 0.])
    result = uq.run_rainfall_jackknife(prepared, aeps, delete_count=delete_count)
    native = prepared.run(aeps, delete_count, .95)
    native_rows = native.intervals.copy_rows().reshape(4, 10)

    np.testing.assert_array_equal(result["full_estimate"], [8., 24., 28., 28.])
    assert result["deleted_years"].shape == (8, delete_count)
    assert result["retained_years"].shape == (8, 8 - delete_count)
    assert result["deletion_quantiles"].shape == (8, 4)
    assert not np.any(result["deleted_years"] == 2002)
    assert not np.any(result["retained_years"] == 2002)
    np.testing.assert_array_equal(result["retained_year_count"], 8 - delete_count)
    np.testing.assert_allclose(result["exposure_sum"], result["storm_count"] / (8 - delete_count), atol=1e-15)
    np.testing.assert_array_equal(result["arrival_rate"], result["exposure_sum"])
    for column, key in enumerate(("aep", "full_estimate", "mean_deletion_log", "se_log_raw", "se_log",
                                  "lower_raw", "upper_raw", "lower", "upper", "status_code")):
        np.testing.assert_array_equal(result[key], native_rows[:, column])
    assert set(result["status"]) == {"Available"}
    assert np.all(result["upper"] <= 28.)
    metadata = json.loads(json.dumps(result["metadata"]))
    assert metadata["delete_count"] == delete_count
    assert metadata["deletion_count"] == 8
    assert metadata["confidence_level"] == .95
    assert metadata["qualification_status"] == "unqualified-rainfall-jackknife"
    assert metadata["method_version"] == "sst-circular-year-jackknife-v1"
    assert metadata["maximum_depth"] == 28.
    assert metadata["fingerprint"] == native.fingerprint
    for index in range(8):
        deletion = uq.delete_rainfall_years(prepared, start_index=index, delete_count=delete_count)
        explicit = uq.rainfall_deletion_quantiles(deletion, aeps)
        np.testing.assert_array_equal(result["deletion_quantiles"][index], explicit["depth"])
    if delete_count == 5:
        default = uq.run_rainfall_jackknife(prepared, aeps)
        assert default["metadata"] == metadata
        np.testing.assert_array_equal(result["deletion_quantiles"][0], [20., 28., 28., 28.])


@pytest.mark.parametrize("source", ["calibrated", "user_specified"])
def test_deletion_rate_holds_original_scale_and_provenance(source):
    curve = _world(rate=4.5, rate_source=source)
    with pytest.raises(ValueError, match="ScaleCatalogRate|record.count"):
        uq.prepare_rainfall_jackknife(curve, rate_policy="record_count", experimental=True)
    prepared = uq.prepare_rainfall_jackknife(curve, rate_policy="scale_catalog_rate", experimental=True)
    result = uq.evaluate_rainfall_deletion(uq.delete_rainfall_years(prepared, start_index=6), [12.])
    assert result["metadata"]["arrival_rate"] == 4.
    assert result["metadata"]["exposure_sum"] == 1.
    assert result["metadata"]["rate_scale"] == 4.
    assert result["metadata"]["rate_policy"] == "ScaleCatalogRate"
    assert result["metadata"]["rate_source"] == ("Calibrated" if source == "calibrated" else "UserSpecified")
    np.testing.assert_allclose(result["exceedance_intensity"], [8/3], atol=2e-15)


def test_zero_occurrence_and_dry_only_deletions_remain_distinct():
    prepared = uq.prepare_rainfall_jackknife(_world(sparse=True), rate_policy="record_count", experimental=True)
    empty = uq.delete_rainfall_years(prepared, start_index=0)
    dry = uq.delete_rainfall_years(prepared, start_index=6)
    for deletion, storm_count, rate, support_count, is_empty in (
            (empty, 0, 0., 0, True), (dry, 1, 1/3, 1, False)):
        strict = uq.evaluate_rainfall_deletion(deletion, [0., 1.])
        inclusive = uq.evaluate_rainfall_deletion(deletion, [0., 1.], convention="inclusive")
        np.testing.assert_array_equal(strict["annual_exceedance"], [0., 0.])
        np.testing.assert_array_equal(inclusive["annual_exceedance"], [1., 0.])
        np.testing.assert_array_equal(uq.rainfall_deletion_quantiles(deletion, [0., .1, 1.])["depth"], 0.)
        assert strict["metadata"]["storm_count"] == storm_count
        assert strict["metadata"]["arrival_rate"] == rate
        assert strict["metadata"]["support_count"] == support_count
        assert strict["metadata"]["is_empty"] is is_empty
        assert strict["metadata"]["zero_annual_mass"] == 1.


def test_unavailable_log_intervals_keep_zero_deletions_and_explicit_reasons():
    prepared = uq.prepare_rainfall_jackknife(_world(sparse=True), rate_policy="record_count", experimental=True)
    result = uq.run_rainfall_jackknife(prepared, [1., .1, .01, 0.])

    assert result["deletion_quantiles"].shape == (8, 4)
    np.testing.assert_array_equal(result["deletion_quantiles"][0], 0.)
    assert result["status"].tolist() == ["NonPositiveFullEstimate", "NonPositiveDeletionEstimate",
                                         "NonPositiveDeletionEstimate", "NonPositiveDeletionEstimate"]
    np.testing.assert_array_equal(result["status_code"], [2, 4, 4, 4])
    for key in ("mean_deletion_log", "se_log_raw", "se_log", "lower_raw", "upper_raw", "lower", "upper"):
        assert np.isnan(result[key]).all()


def test_short_record_exports_zero_rows_without_fabricated_intervals():
    prepared = uq.prepare_rainfall_jackknife(_world(year_count=5), rate_policy="record_count", experimental=True)
    result = uq.run_rainfall_jackknife(prepared, [.1, .01])
    assert result["deleted_years"].shape == (0, 5)
    assert result["retained_years"].shape == (0, 0)
    assert result["deletion_quantiles"].shape == (0, 2)
    assert result["storm_count"].shape == (0,)
    assert result["status"].tolist() == ["ShortRecord", "ShortRecord"]
    assert np.isnan(result["lower"]).all()
    np.testing.assert_array_equal(result["full_estimate"], [16., 16.])
    with pytest.raises(ValueError, match="year|Year|count|Count"):
        uq.delete_rainfall_years(prepared, start_index=0)


def test_delete_one_influence_is_separate_and_uses_depth_units():
    prepared = uq.prepare_rainfall_jackknife(_world(year_count=3), rate_policy="record_count", experimental=True)
    result = uq.rainfall_year_influence(prepared, [0.])
    np.testing.assert_array_equal(result["deleted_years"], [2000, 2001, 2003])
    np.testing.assert_array_equal(result["full_estimate"], [8.])
    np.testing.assert_array_equal(result["deletion_quantiles"], [[8.], [8.], [4.]])
    np.testing.assert_allclose(result["influence"], [[-8/3], [-8/3], [16/3]], atol=3e-15)
    assert result["status"].tolist() == ["Available"]
    assert not {"lower", "upper", "se_log", "se_log_raw"}.intersection(result)
    assert result["metadata"]["qualification_status"] == "rainfall-influence-diagnostic"
    assert result["metadata"]["jackknife"]["years"] == [2000, 2001, 2003]
    json.dumps(result["metadata"])
    explicit = uq.rainfall_deletion_quantiles(uq.delete_rainfall_years(prepared, start_index=2, delete_count=1), [0.])
    np.testing.assert_array_equal(explicit["depth"], [4.])
    with pytest.raises(ValueError, match="delete|Delete|3|5|7"):
        uq.run_rainfall_jackknife(prepared, [.1], delete_count=1)


def test_influence_accepts_zero_depth_estimates_and_reports_short_records():
    prepared = uq.prepare_rainfall_jackknife(_world(year_count=3, sparse=True), rate_policy="record_count", experimental=True)
    result = uq.rainfall_year_influence(prepared, [1.])
    assert result["status"].tolist() == ["Available"]
    np.testing.assert_array_equal(result["deletion_quantiles"], 0.)
    np.testing.assert_array_equal(result["influence"], 0.)
    short = uq.rainfall_year_influence(uq.prepare_rainfall_jackknife(_world(year_count=1), rate_policy="record_count", experimental=True),
                                       [.1])
    assert short["status"].tolist() == ["ShortRecord"]
    assert short["deletion_quantiles"].shape == (0, 1)
    assert short["influence"].shape == (0, 1)
    assert short["deleted_years"].shape == (0,)


@pytest.mark.parametrize("aeps", [[], [.1, .5], [.1, .1], [np.nan], [np.inf], [-.1], [1.1], [[.1]]])
def test_invalid_aep_grids_are_refused_without_sorting(aeps):
    prepared = uq.prepare_rainfall_jackknife(_world(), rate_policy="record_count", experimental=True)
    with pytest.raises(ValueError, match="AEP|aep|probabil|grid|dimensional|one-dimensional"):
        uq.run_rainfall_jackknife(prepared, aeps)


@pytest.mark.parametrize("confidence", [0., 1., np.nan, np.inf])
def test_invalid_confidence_is_refused(confidence):
    prepared = uq.prepare_rainfall_jackknife(_world(), rate_policy="record_count", experimental=True)
    with pytest.raises(ValueError, match="confidence|Confidence"):
        uq.run_rainfall_jackknife(prepared, [.1], confidence_level=confidence)


@pytest.mark.parametrize("argument, value", [("start_index", True), ("start_index", 1.5),
                                             ("delete_count", True), ("delete_count", 5.5)])
def test_deletion_indices_refuse_silent_integer_truncation(argument, value):
    prepared = uq.prepare_rainfall_jackknife(_world(), rate_policy="record_count", experimental=True)
    kwargs = {"start_index": 0, "delete_count": 5, argument: value}
    with pytest.raises(ValueError, match=argument):
        uq.delete_rainfall_years(prepared, **kwargs)


def test_reporting_grid_changes_identity_without_changing_atom_inversion():
    prepared = uq.prepare_rainfall_jackknife(_world(), rate_policy="record_count", experimental=True)
    sparse = uq.run_rainfall_jackknife(prepared, [.5, .01])
    dense = uq.run_rainfall_jackknife(prepared, [.5, .2, .01, 0.])
    assert sparse["metadata"]["fingerprint"] != dense["metadata"]["fingerprint"]
    assert sparse["metadata"]["jackknife"] == dense["metadata"]["jackknife"]
    np.testing.assert_array_equal(sparse["full_estimate"], dense["full_estimate"][[0, 2]])
    np.testing.assert_array_equal(sparse["deletion_quantiles"], dense["deletion_quantiles"][:, [0, 2]])
    sparse["deletion_quantiles"][:] = -1.
    repeated = uq.run_rainfall_jackknife(prepared, [.5, .01])
    np.testing.assert_array_equal(repeated["deletion_quantiles"], dense["deletion_quantiles"][:, [0, 2]])
