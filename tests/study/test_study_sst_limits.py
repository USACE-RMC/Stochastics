"""The catalog limits and the parent of the rainfall path: Stochastics' exact curve built from the measure, its estimators, and a parent
beside the nonparametric curve, on the basin-only synthetic study."""

from __future__ import annotations

import copy
import dataclasses
import json

import numpy as np
import pytest

pytest.importorskip("stochastics")

from test_study_sst_steps import write_catalog, write_geometry, write_record

from stochastics.study.setup import BasinSetup
from stochastics.study.sst import SstRecipe
from stochastics.study.sst_run import Step, run_study
from stochastics.study.sst_steps import (
    erl,
    limits,
    measure,
    parent,
    qaqc,
    tables,
)
from stochastics.study.sst_study import BASIN_SCALE, ObservationSettings, SstStudy

REPLICATES = 40
SITE_MAXIMA = np.array([[2.1, 3.4, 2.8, 4.0, 3.1, 2.6, 3.7, 2.9, 3.3, 2.4, 3.9, 3.0],
                        [2.3, 3.1, 2.7, 3.8, np.nan, 2.5, 3.5, 3.0, 3.6, 2.2, 4.2, 2.8],
                        [1.9, 3.6, 2.9, 4.4, 3.2, 2.7, 3.4, 2.6, 3.1, 2.5, 3.8, 3.3]])
"""Three grown-domain sites' annual maxima, (sites, years), one year without a positive maximum: the region whose Z chooses the family."""

GEV = {"kind": "user", "user": {"form": "annual", "family": "GeneralizedExtremeValue", "parameters": [3.0, 0.8, -0.1]}}


def make_study(root, recipe: dict, **keys) -> SstStudy:
    catalog = root / "catalog.catalog"
    write_catalog(catalog)
    study = SstStudy("test", BasinSetup("Test Basin", "Test", "AORC", "1980-2024", 45, cell_km=4.0), root / "basin.geojson", root / "domain.geojson",
                     root / "data", root / "out", catalog=catalog, geometry=root / "geometry.npz", geometry_supplied=True,
                     recipe=SstRecipe.from_dict({"normal_grid": "none", **recipe}), **keys)
    write_geometry(study.geometry)
    write_record(study)
    return study


def run_steps(study: SstStudy, *, with_tables: bool = True) -> None:
    steps = [Step("totals", "validating", measure.run_totals), Step("qaqc", "validating", qaqc.run), Step("measure", "running", measure.run),
             Step("erl", "running", erl.run)]
    if with_tables:
        steps += [Step("tables", "running", tables.run)]
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(limits, "REPLICATES", REPLICATES)
        run_study(study, steps, emit=lambda *_, **__: None)


@pytest.fixture(scope="module")
def bootstrapped(tmp_path_factory):
    study = make_study(tmp_path_factory.mktemp("bootstrap"), {"storm_sampling": {"law": "non-seasonal"}, "uncertainty": {"method": "bootstrap"}, "parent": GEV})
    run_steps(study)
    return study


@pytest.fixture(scope="module")
def basin_curve(bootstrapped):
    """Return the source measure's exact curve of the basin, as the step builds it."""
    from stochastics.catalog.blob import load_blob

    study = bootstrapped
    m = tables.Measure(study, "source")
    header, grid = measure.load_grid(study)
    catalog = load_blob(study.catalog, mapped=True)[0]
    region, index = limits._region(study, grid)
    depths = np.zeros((len(header.storms), index.size))
    for j, depth in measure.scale_depths(study, "source"):
        depths[j] = depth[m.index[BASIN_SCALE]]
    exposure = np.array([1.0 / s.exposure_years for s in header.storms])
    rate = m.rates["exposure"]
    curve = limits.exact_curve(catalog.with_arrival_rate(rate, "calibrated"), limits.observation_history(study, catalog),
                               limits.scale_mask(study, grid, BASIN_SCALE), region, index, depths, exposure / exposure.sum(), None)
    return curve, m.survival("exposure")[m.index[BASIN_SCALE]], rate


def test_the_exact_curve_is_the_measures_at_every_bin_edge(basin_curve):
    # Arrange
    curve, survival, rate = basin_curve

    # Act / Assert: the same AEP at every bin edge to 1e-12; a measure that differs is refused.
    assert limits.check_curve(curve, survival, rate) <= 1e-12
    shifted = survival.copy()
    shifted[100] += 1e-6
    with pytest.raises(RuntimeError, match="differs from the measure"):
        limits.check_curve(curve, shifted, rate)


def test_the_bootstrap_limits_are_stochastics_called_directly(basin_curve):
    from stochastics.uncertainty.bootstrap import CompleteYearRainfallBootstrap
    from stochastics.uncertainty.uq import percentile_bands

    # Arrange
    curve, _, _ = basin_curve
    aeps = np.array([0.5, 0.2, 0.1, 0.04])

    # Act
    lower, upper = limits.bootstrap_limits(curve, aeps, REPLICATES, 77)

    # Assert
    bootstrap = CompleteYearRainfallBootstrap(curve, "scale_catalog_rate")
    draws = bootstrap.run(REPLICATES, 77, [0.0]).copy_sampled_year_rows()
    expected = percentile_bands(np.array([bootstrap.resample(row.tolist()).quantiles(aeps) for row in draws]), lower=0.05, upper=0.95)
    assert np.array_equal(lower, expected[0]) and np.array_equal(upper, expected[2])
    assert np.all(lower <= upper)


def test_the_jackknife_limits_are_its_enforced_rows(basin_curve):
    from stochastics.uncertainty.jackknife import CircularYearRainfallJackknife

    # Arrange
    curve, _, _ = basin_curve
    aeps = np.array([0.5, 0.2, 0.1])

    # Act
    lower, upper = limits.jackknife_limits(curve, aeps)

    # Assert
    rows = CircularYearRainfallJackknife(curve, "scale_catalog_rate", experimental=True).run(aeps, 5, 0.90).intervals.copy_rows()
    good = rows[:, 9] == 0
    assert np.array_equal(lower[good], rows[good, 7]) and np.array_equal(upper[good], rows[good, 8])
    assert np.all(np.isnan(lower[~good]))


def test_the_bootstrap_replaces_the_band_and_is_recorded(bootstrapped):
    # Arrange
    study = bootstrapped
    bands = (study.tables / "bands.csv").read_text("utf-8")
    record = json.loads((study.tables / "limits.json").read_text("utf-8"))

    # Assert: the method is named, both storm laws have rows (as the order-statistics band has), and the run records the resolver's
    # result and the curves.
    assert "complete-year bootstrap" in bands and ",seasonal," in bands and ",exposure," in bands
    assert record["method"] == "bootstrap" and record["qualification"] == "unqualified-rainfall-bootstrap" and record["replicates"] == REPLICATES
    assert all(c["aep_difference"] <= 1e-12 for c in record["curves"].values())


def test_a_regional_parent_reads_the_grown_domains_ratios_and_the_basin_index(tmp_path, monkeypatch):
    from stochastics.recipe.study import DomainResult, resolve_parent

    # Arrange: a grown domain's regional ratios, as the domain step keeps them, and the study's basin index.
    study = make_study(tmp_path, {}, basin_index=3.2)
    recipe = SstRecipe.from_dict({"normal_grid": "none", "parent": {"kind": "regional"},
                                  "domain": {"method": "grow", "experimental": True, "grow": {"rate": 10.0, "homogeneity_simulations": 20, "lattice_km": 8.0}}})
    grown = DomainResult("grow", None, None, {}, qualification="unqualified", regional=(0.21, 0.15, 0.12), site_maxima=SITE_MAXIMA)
    monkeypatch.setattr(parent, "_grown_domain", lambda s: grown)
    object.__setattr__(study, "recipe", recipe)

    # Act
    found = parent.resolve(study)

    # Assert
    aeps = np.array([0.5, 0.01])
    expected = resolve_parent(recipe, catalog=None, domain=grown, basin_index=3.2)
    assert np.array_equal(found.quantile(aeps), expected.quantile(aeps)) and found.qualification == "unqualified"
    assert found.record["distribution"] == expected.record["distribution"]
    assert found.record["family_selection"] == expected.record["family_selection"] and found.record["family_selection"]["rule"] != "stated"


def test_the_basin_curve_is_the_recipes_exact_curve_of_the_basin(bootstrapped, basin_curve):
    # Arrange
    study = bootstrapped
    measures = {variant: tables.Measure(study, variant) for variant in ("source", "source-qc")}

    # Act
    curve = limits.basin_curve(study, measures)

    # Assert: the recipe's corrected measure at the basin, checked against the measure at every bin edge; the fixture's uncorrected
    # curve has the same storms, so the two agree wherever the corrections leave the basin's depths alone.
    m = measures["source-qc"]
    assert limits.check_curve(curve, m.survival("exposure")[m.index[BASIN_SCALE]], m.rates["exposure"]) <= limits.TOLERANCE
    assert curve.depth_units == "in" and curve.annual_maximum_mean() > 0.0


def test_a_regional_parent_without_a_stated_index_reads_the_basin_curve(bootstrapped, basin_curve, monkeypatch):
    from stochastics.recipe.study import DomainResult, resolve_parent

    # Arrange: the study's exact basin curve and a grown domain with its sites; no basin_index.
    study = bootstrapped
    curve = basin_curve[0]
    recipe = SstRecipe.from_dict({"normal_grid": "none", "parent": {"kind": "regional"},
                                  "domain": {"method": "grow", "experimental": True, "grow": {"rate": 10.0, "homogeneity_simulations": 20, "lattice_km": 8.0}}})
    grown = DomainResult("grow", None, None, {}, qualification="unqualified", regional=(0.21, 0.15, 0.12), site_maxima=SITE_MAXIMA)
    monkeypatch.setattr(parent, "_grown_domain", lambda s: grown)
    study = copy.copy(study)
    object.__setattr__(study, "recipe", recipe)

    # Act
    found = parent.resolve(study, rainfall_curve=curve)

    # Assert: the index is the curve's mean annual maximum, recorded with the curve's fingerprint.
    expected = resolve_parent(recipe, catalog=None, domain=grown, rainfall_curve=curve)
    aeps = np.array([0.5, 0.01])
    assert np.array_equal(found.quantile(aeps), expected.quantile(aeps))
    assert found.record["basin_index"] == curve.annual_maximum_mean() and found.record["basin_index_curve"] == curve.fingerprint
    with pytest.raises(ValueError, match="basin_index or rainfall_curve"):
        parent.resolve(study)


def test_a_fitted_parent_needs_the_declared_observation_law(tmp_path):
    # Arrange
    study = make_study(tmp_path, {"parent": {"kind": "catalog-poisson-gpd", "threshold": 1.0, "experimental": True}},
                       observation=ObservationSettings())

    # Act / Assert
    with pytest.raises(ValueError, match="observation.parent_assumptions"):
        parent.resolve(study)


# -- the limits under every count law and both storm laws -------------------------------------------------------------

LAW_RECIPES = {
    "seasonal-poisson": {"uncertainty": {"method": "bootstrap"}},
    "non-seasonal-negative-binomial": {"storm_sampling": {"law": "non-seasonal"}, "arrivals": {"process": "negative-binomial"},
                                       "uncertainty": {"method": "bootstrap"}},
    "seasonal-coupled-held": {"arrival": "coupled", "uncertainty": {"method": "bootstrap", "count_law": "fixed-shape",
                                                                    "selection_weights": "fixed"}},
}


@pytest.fixture(scope="module", params=list(LAW_RECIPES))
def lawful(request, tmp_path_factory):
    study = make_study(tmp_path_factory.mktemp(request.param), {**LAW_RECIPES[request.param], "parent": GEV})
    run_steps(study)
    return request.param, study


def _direct_limits(study, law: str, aeps: np.ndarray):
    """The basin's limits of one law from Stochastics called directly: the curve as the step builds it, the sequential resample."""
    from stochastics.catalog.blob import load_blob
    from stochastics.uncertainty.bootstrap import CompleteYearRainfallBootstrap
    from stochastics.uncertainty.uq import percentile_bands

    m = tables.Measure(study, "source", link=__import__("stochastics.study.sst_steps.links", fromlist=["study_link"]).study_link(study))
    header, grid = measure.load_grid(study)
    catalog = load_blob(study.catalog, mapped=True)[0]
    region, index = limits._region(study, grid)
    depths = np.zeros((len(header.storms), index.size))
    for j, depth in measure.scale_depths(study, "source"):
        depths[j] = depth[m.index[BASIN_SCALE]]
    exposure = np.array([1.0 / s.exposure_years for s in header.storms])
    bound, q, rate = limits.curve_laws(study, m, law, catalog, exposure)
    curve = limits.exact_curve(bound, limits.observation_history(study, catalog), limits.scale_mask(study, grid, BASIN_SCALE), region,
                               index, depths, q, None, arrivals=m.link.model, basin_depths=depths)
    laws = limits._laws(study, law, m.link, {}, header, limits.observation_history(study, catalog))
    bootstrap = CompleteYearRainfallBootstrap(curve, limits.RATE_POLICY, **laws)
    draws = bootstrap.run(REPLICATES, int(study.recipe.sampling.rainfall.seed), [0.0]).copy_sampled_year_rows()
    quantiles = np.array([bootstrap.resample(row.tolist()).quantiles(aeps) for row in draws])
    lower, _, upper, _ = percentile_bands(quantiles, lower=0.05, upper=0.95)
    return lower, upper, curve, laws


def test_the_limits_are_stochastics_called_directly_under_each_law(lawful):
    # Arrange
    name, study = lawful
    rows = [line.split(",") for line in (study.tables / "bands.csv").read_text("utf-8").splitlines() if not line.startswith("#")][1:]
    record = json.loads((study.tables / "limits.json").read_text("utf-8"))

    # Act / Assert: every storm law of the run has rows, each the direct limits rounded as the table writes them.
    laws = {r[1] for r in rows}
    assert laws == set(record["laws"]) == {"exposure", "seasonal"}
    for law in laws:
        basin = [r for r in rows if r[0] == "source" and r[1] == law and r[2] == BASIN_SCALE]
        aeps = np.array([float(r[3]) for r in basin])
        lower, upper, curve, _ = _direct_limits(study, law, aeps)
        assert [float(r[4]) for r in basin] == [round(float(v), 3) for v in lower]
        assert [float(r[5]) for r in basin] == [round(float(v), 3) for v in upper]
        assert record["curves"][f"source/{law}/{BASIN_SCALE}"]["fingerprint"] == curve.fingerprint


def test_the_policies_and_the_law_are_recorded_and_named(lawful):
    # Arrange
    name, study = lawful
    record = json.loads((study.tables / "limits.json").read_text("utf-8"))
    bands = (study.tables / "bands.csv").read_text("utf-8")

    # Assert
    held = name.endswith("held")
    assert record["count_law"]["policy"] == ("fixed-shape" if held else "refit")
    assert record["selection_weights"] == ("fixed" if held else "refit") and record["year_pairing"] == "label"
    from stochastics.study.sst_steps.links import study_link

    # The family the study resolves from its record (a negative binomial fitted at the Poisson boundary reads as Poisson).
    family = study_link(study).family
    assert record["count_law"]["family"] == family
    assert family == ("water-year-coupled" if name == "seasonal-coupled-held" else family)
    assert f"count law {family}" in bands and "seasonal weights" in bands
    assert all(c["aep_difference"] <= limits.TOLERANCE for c in record["curves"].values())
    if not held:
        # The seasonal refit of the full record is the measure's own fit (two solvers of one convex problem).
        assert all(d < 1e-6 for d in record["seasonal_identity_difference"].values())


# -- the year blocks: water years by default, partial years from the observed span ----------------------------------

def test_the_history_is_of_october_water_years_by_default(bootstrapped):
    from stochastics.catalog.blob import load_blob

    # Arrange
    study = bootstrapped
    catalog = load_blob(study.catalog, mapped=True)[0]

    # Act
    history = limits.observation_history(study, catalog)

    # Assert: the study's years are water years, every one complete; no partial year without a declared span.
    assert history.start_month == 10 and history.complete_years == tuple(range(study.years[0], study.years[1] + 1))
    assert all(y.coverage == "complete" for y in history.years)


def test_an_observed_span_beyond_the_years_adds_partial_years(bootstrapped):
    from datetime import datetime

    from stochastics.catalog.blob import load_blob

    # Arrange: the archive observed from 1 February of the first year's start to the end of the last calendar year.
    study = bootstrapped
    first, last = study.years
    span = ObservationSettings(observed_start=f"{first - 1}-02-01T00:00:00", observed_end_exclusive=f"{last + 1}-01-01T00:00:00")
    catalog = load_blob(study.catalog, mapped=True)[0]

    # Act
    history = limits.observation_history(dataclasses.replace(study, observation=span), catalog)

    # Assert: a partial water year at each end, each weighing its observed share.
    head, tail = history.years[0], history.years[-1]
    assert (head.year, head.coverage, tail.year, tail.coverage) == (first - 1, "partial", last + 1, "partial")
    assert head.observed_start == datetime(first - 1, 2, 1) and tail.observed_end_exclusive == datetime(last + 1, 1, 1)
    head_days = (head.period_end_exclusive - head.period_start).days
    assert head.observed_fraction == pytest.approx((head.period_end_exclusive - datetime(first - 1, 2, 1)).days / head_days,
                                                   rel=1e-12)
    tail_days = (tail.period_end_exclusive - tail.period_start).days
    assert tail.observed_fraction == pytest.approx(92 / tail_days, rel=1e-12)


@pytest.mark.parametrize("span", [{"observed_start": "{before}-10-01T00:00:00"},
                                  {"observed_end_exclusive": "{after}-10-01T00:00:00"}])
def test_a_span_observing_a_whole_neighbour_year_asks_for_it_among_the_complete_years(bootstrapped, span):
    from stochastics.catalog.blob import load_blob

    # Arrange: the span covers all of the water year before the first (or after the last), which is then a complete year.
    study = bootstrapped
    first, last = study.years
    settings = ObservationSettings(**{k: v.format(before=first - 2, after=last + 1) for k, v in span.items()})
    catalog = load_blob(study.catalog, mapped=True)[0]

    # Act / Assert
    with pytest.raises(ValueError, match="widen observation.years"):
        limits.observation_history(dataclasses.replace(study, observation=settings), catalog)


def test_the_observation_settings_refuse_a_bad_start_month_or_span():
    with pytest.raises(ValueError, match="start_month"):
        ObservationSettings(start_month=13)
    with pytest.raises(ValueError, match="observed_start"):
        ObservationSettings(observed_start="not a date")
    with pytest.raises(ValueError, match="observed_end_exclusive"):
        ObservationSettings(observed_start="2000-01-01T00:00:00", observed_end_exclusive="1999-01-01T00:00:00")
    assert ObservationSettings().start_month == 10 and ObservationSettings(start_month=1).start_month == 1


def test_the_record_labels_its_storms_by_the_history_start_month(bootstrapped):
    from stochastics.study.sst_steps.links import POISSON

    # Act
    water = limits.record(bootstrapped, POISSON)
    calendar = limits.record(bootstrapped, POISSON, start_month=1)

    # Assert
    assert water.start_month == 10 and calendar.start_month == 1
    # A storm whose last step ends in October to December is in the next water year, any other in its calendar year.
    from stochastics.study.sst_steps.common import read_commented_csv

    first, last = bootstrapped.years
    ends = [r["last_step_end_utc"] for r in read_commented_csv(bootstrapped.climatology / "basin_storms.csv")]
    water_labels = [int(e[:4]) + (int(e[5:7]) >= 10) for e in ends]
    calendar_labels = [int(e[:4]) for e in ends]
    assert water.storm_water_years.tolist() == [y for y in water_labels if first <= y <= last]
    assert calendar.storm_water_years.tolist() == [y for y in calendar_labels if first <= y <= last]
    assert water_labels != calendar_labels


def test_the_record_labels_a_storm_by_its_last_step_as_the_count_law_fit_does(bootstrapped, monkeypatch):
    from stochastics.study.sst_steps import links
    from stochastics.study.sst_steps.links import POISSON

    # Arrange: a storm whose window straddles 1 October (first step in water year first + 1, last step in first + 2), and one
    # inside a year.
    first, _ = bootstrapped.years
    rows = [{"water_year": str(first + 2), "first_step_end_utc": f"{first + 1}-09-30T01:00:00Z",
             "last_step_end_utc": f"{first + 1}-10-02T00:00:00Z", "month": "9", "depth_in": "3.5"},
            {"water_year": str(first + 2), "first_step_end_utc": f"{first + 2}-01-10T01:00:00Z",
             "last_step_end_utc": f"{first + 2}-01-13T00:00:00Z", "month": "1", "depth_in": "2.0"}]
    monkeypatch.setattr(limits, "read_commented_csv", lambda path: rows)
    monkeypatch.setattr(links, "read_commented_csv", lambda path: rows)

    # Act
    record = limits.record(bootstrapped, POISSON)
    years, depths, _ = links.record_storms(bootstrapped)

    # Assert: the replicate record pairs each storm with the year the recipe's count law was fitted on; the seasonal day stays
    # the first step's.
    assert record.storm_water_years.tolist() == years.tolist() == [first + 2, first + 2]
    assert record.storm_depths.tolist() == depths.tolist()
    assert record.storm_days[0] < 273
