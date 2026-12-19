"""Regressions for composing forcing weights with shared water years and capacities."""

from datetime import date, timedelta

import numpy as np
import pytest

from apply.test_temperature_apply import World
from parametric_catalog import CRITICAL_DURATION_HOURS, parametric_kernels
from recipe.test_event_sampler_years import _responses
from recipe.test_parametric_cells import GRID, _design, _poisson
from recipe.test_rainfall_generator import generate
from stochastics.apply.fragility import trigger_elevations
from stochastics.cli.main import main
from stochastics.cli.postprocess import _measure
from stochastics.fragility import ResponseCurve
from stochastics.postprocess.assemble import assemble
from stochastics.postprocess.measures import WaterYearCells
from stochastics.postprocess.results import read_frequency_curves
from stochastics.postprocess.table import CatalogYears, EventTable
from stochastics.postprocess.uncertainty._replicates import ReplicateContext, replicate_read
from stochastics.recipe import GridDeclaration, RecipeValidationError
from stochastics.recipe.cells import cell_inputs, lay_cells
from stochastics.recipe.fragility import FragilityStructure, add_fragility
from stochastics.recipe.importance import routing_recipe
from stochastics.recipe.initial_conditions import add_initial_conditions, anchor_water_years, basin_state_record
from stochastics.recipe.parquet import write_recipe
from stochastics.recipe.sst import generate_sst_fixed_quota, generate_sst_parent_events, generate_sst_poisson_years
from stochastics.responses.parquet import write_responses
from stochastics.sampling.cells import estimate_cells
from stochastics.sampling.parent import RainfallParentDefinition
from stochastics.sampling.site_mixture import SiteMixture
from stochastics.sampling.stratify import MagnitudeStratification
from stochastics.transposition.arrivals import NegativeBinomialArrivals
from stochastics.transposition.depth_table import TranspositionDepthTable
from stochastics.transposition.designs import ParametricTranspositionDesign
from stochastics.transposition.importance import SiteMixtureDesign


def _parent_design(rule, exponent):
    parent = RainfallParentDefinition.annual_gev(2.0, 0.6, 0.1, CRITICAL_DURATION_HOURS, "mm")
    return ParametricTranspositionDesign(
        parent, "mm", (0.5, 1.0), magnitude=MagnitudeStratification(.0001, .99, 4, "normal", rule),
        pattern_pairing="knn", pattern_neighbours=5, pattern_depth_exponent=exponent)


def _annual_sst(rule, exponent=0.0):
    kernels = parametric_kernels()
    design = _parent_design(rule, exponent)
    return generate_sst_fixed_quota(design, kernels.catalog, kernels, grid=GRID, events_per_stratum=300,
                                    master_seed=6, weight_scope="fixed-quota-annual", below_threshold="zero-event")


def _rrft(rule):
    return generate(magnitude=MagnitudeStratification(.0001, .99, 4, "normal", rule),
                    events_per_bin=300, event_dates=True)


def _table(recipe):
    return EventTable.from_recipe(recipe, _responses(recipe))


@pytest.mark.parametrize("source", [_annual_sst, _rrft], ids=["sst", "rrft"])
def test_one_cell_integrates_all_within_bin_magnitude_weights(source):
    recipe = source("importance_weighted")
    laid = lay_cells(recipe, water_years=[2001], replace_years=source is _annual_sst)
    events = recipe.events()
    hits = np.asarray(events["nonexceedance"]) > .9
    expected = events["weight"] @ hits
    assert .08 < expected < .12
    result = estimate_cells(values=hits.astype(float), levels=[.5], count_law="annual", **cell_inputs(laid))
    assert result.probability[0] == pytest.approx(expected, abs=1e-12)
    # Independently verify the joined response path on the actual depth scale.
    depth = events["basin_average_depth"] if source is _annual_sst else events["target"]
    level = np.quantile(depth, .7)
    curve = assemble(_table(laid), WaterYearCells(count_law="annual"), levels=[level], aeps=[.1])
    assert curve.aep_at_level[0, 0] == pytest.approx(events["weight"] @ (depth > level), abs=1e-12)


@pytest.mark.parametrize("direct", [False, True])
def test_conditional_pattern_ratio_alone_cannot_undo_a_magnitude_tilt(direct):
    recipe = _annual_sst("importance_weighted")
    laid = lay_cells(recipe, water_years=[2001], replace_years=True)
    # The within-bin magnitude correction is self-normalized. It is not an exact likelihood ratio.
    with pytest.raises(ValueError, match="exact likelihood ratios"):
        if direct:
            cell_inputs(laid, normalization="ordinary")
        else:
            assemble(_table(laid), WaterYearCells(count_law="annual", normalization="ordinary"),
                     levels=[2.0], aeps=[.1])


@pytest.mark.parametrize("normalization", ["ordinary", "self-normalized"])
def test_pattern_tilt_keeps_design_bin_masses_for_cell_estimation(normalization):
    recipe = _annual_sst("uniform_in_probability", exponent=2.0)
    laid = lay_cells(recipe, water_years=[2001], replace_years=True)
    events = recipe.events()
    depth = events["basin_average_depth"]
    level = np.quantile(depth, .7)
    expected = 0.0
    for s, mass in enumerate(recipe.strata["mass"]):
        at = events["stratum_id"] == s
        ratios = events["raw_weight"][at]
        divisor = len(ratios) if normalization == "ordinary" else ratios.sum()
        expected += mass * (ratios @ (depth[at] > level)) / divisor
    direct = estimate_cells(values=depth, levels=[level], count_law="annual",
                            **cell_inputs(laid, normalization=normalization))
    assert direct.probability[0] == pytest.approx(expected, abs=1e-12)
    curve = assemble(_table(laid), WaterYearCells(count_law="annual", normalization=normalization),
                     levels=[level], aeps=[.1])
    assert curve.aep_at_level[0, 0] == pytest.approx(expected, abs=1e-12)


def test_ordered_rrft_slices_are_not_assigned_to_water_years_in_severity_order():
    recipe = _rrft("stratified_in_probability")
    laid = lay_cells(recipe, water_years=[2001, 2002], pseudo_years=2)
    events = laid.events()
    assert laid.fingerprint == lay_cells(recipe, water_years=[2001, 2002], pseudo_years=2).fingerprint
    for col in ("weight", "nonexceedance", "event_index", "stratum_id"):
        np.testing.assert_array_equal(events[col], recipe.events()[col])
    for s in range(4):
        # Every cell must see both halves of each bin, including its lower and upper tails.
        cells = events["year_id"][events["stratum_id"] == s]
        assert np.bincount(cells).tolist() == [75] * 4
        for half in np.split(cells, 2):
            assert set(half) == set(range(4))


@pytest.mark.parametrize("state", ["fragility", "antecedent"])
def test_year_assignment_must_precede_shared_draws(state):
    kernels = parametric_kernels()
    recipe = _poisson(kernels, 100, 5)
    if state == "fragility":
        curve = ResponseCurve(np.array([0., 1.]), np.array([0., 1.]), load_units="m", structure="dam")
        recipe = add_fragility(recipe, [FragilityStructure("a" * 64 + "#0", curve)])
    else:
        record = basin_state_record([date(1999, 1, 1) + timedelta(days=i) for i in range(1461)], unit_system="Metric")
        recipe = add_initial_conditions(recipe, kernels.catalog, record, mode="season", columns=(), per_year=True)
    with pytest.raises(RecipeValidationError, match="before"):
        lay_cells(recipe, water_years=[2001, 2002], replace_years=True)


def _state_record(source):
    return basin_state_record([date(1999, 1, 1) + timedelta(days=i) for i in range(1461)],
                              unit_system="Metric" if source is _annual_sst else "USCustomary")


@pytest.mark.parametrize("source", [_annual_sst, _rrft], ids=["sst", "rrft"])
def test_cannot_assign_cells_to_antecedent_dates_drawn_without_the_layout(source):
    recipe = source("importance_weighted")
    catalog = parametric_kernels().catalog if source is _annual_sst else None
    warm = add_initial_conditions(recipe, catalog, _state_record(source), mode="season", columns=())
    with pytest.raises(RecipeValidationError, match="before"):
        lay_cells(warm, water_years=[2001, 2002], replace_years=source is _annual_sst)


@pytest.mark.parametrize("source", [_annual_sst, _rrft], ids=["sst", "rrft"])
def test_weighted_failure_with_antecedent_dates_and_shared_capacities(source):
    recipe = source("importance_weighted")
    catalog = parametric_kernels().catalog if source is _annual_sst else None
    record = _state_record(source)
    laid = lay_cells(recipe, water_years=[2001, 2002], pseudo_years=2, allocation=[.25, .75],
                     replace_years=source is _annual_sst)
    warm = add_initial_conditions(laid, catalog, record, mode="season", columns=(), per_year=True)
    token = "a" * 64 + "#0"
    curve = ResponseCurve(np.array([0., 1.]), np.array([0., 1.]), load_units="m", structure="dam")
    ready = add_fragility(warm, [FragilityStructure(token, curve)])
    events = ready.events()
    np.testing.assert_array_equal(events["weight"], recipe.events()["weight"])
    np.testing.assert_array_equal(events["year_id"], laid.events()["year_id"])
    year = events["year_id"]
    # A below-threshold annual SST draw has no storm and reads no state.
    dated = events["resampled_date"] >= 0
    for driver in np.unique(events["driver_date"][dated]):
        at = (events["driver_date"] == driver) & dated
        days = np.searchsorted(record.calendar_ticks, events["resampled_date"][at])
        np.testing.assert_array_equal(anchor_water_years(record, days, int(driver)), 2001 + year[at] // 2)

    # One shared capacity per pseudo-year. Use a larger load in the second water year.
    trigger = trigger_elevations(ready)[token]
    assert np.unique(trigger).size == 4
    assert all(np.unique(trigger[year == k]).size == 1 for k in range(4))
    failed = dated & (events["nonexceedance"] + .1 * (year >= 2) >= trigger)
    expected = 0.
    source_weight = recipe.events()["weight"]
    for k in range(4):
        for s, mass in enumerate(recipe.strata["mass"]):
            at = (year == k) & (events["stratum_id"] == s)
            expected += .25 * mass * np.average(failed[at], weights=source_weight[at])
    result = estimate_cells(values=failed.astype(float), levels=[.5], count_law="annual", **cell_inputs(ready))
    assert 0. < expected < 1.
    assert result.probability[0] == pytest.approx(expected, abs=1e-12)


@pytest.fixture(scope="module")
def mixture():
    world = World()
    table = TranspositionDepthTable.create(world.kernels, None)
    law = SiteMixture.build(table.nominal_probabilities, {"basin": table.depths}, defensive=.2,
                            tops=(.05, .2), band_shares=(.2, .3, .5))
    grid = GridDeclaration(1., 48, 1., antecedent_offset_steps=6, unit_system="USCustomary")
    recipe = generate_sst_fixed_quota(SiteMixtureDesign(law, table), world.catalog, world.kernels, grid=grid,
                                      events_per_stratum=600, master_seed=19)
    return lay_cells(recipe, water_years=[2001, 2002], allocation=[.25, .75], pseudo_years=2)


@pytest.mark.parametrize("reader", [cell_inputs, _table])
def test_routing_view_cannot_supply_estimation_weights(mixture, reader):
    routed = routing_recipe(mixture)
    assert not np.array_equal(routed.events()["weight"], mixture.events()["weight"])
    with pytest.raises(ValueError, match="source recipe"):
        reader(routed)


def test_resampling_one_water_year_keeps_the_parent_bin_masses():
    recipe = _annual_sst("uniform_in_probability", exponent=2.0)
    laid = lay_cells(recipe, water_years=[2001, 2002], replace_years=True)
    events = laid.events()
    years = CatalogYears.from_storm_years([2001, 2002], [2001, 2002])
    context = ReplicateContext.build(_table(laid), WaterYearCells(count_law="annual"), years, 0)
    depth = events["basin_average_depth"]
    level = np.quantile(depth, .7)
    expected = 0.
    for s, mass in enumerate(recipe.strata["mass"]):
        at = (events["stratum_id"] == s) & (events["year_id"] == 0)
        expected += mass * np.average(depth[at] > level, weights=events["raw_weight"][at])
    aep, *_ = replicate_read(context, np.array([2, 0]), 2, np.array([level]), np.array([.1]))
    assert aep[0] == pytest.approx(expected, abs=1e-12)


@pytest.mark.parametrize("source", ["mixture", "annual", "rrft", "iid"])
def test_auto_measure_integrates_shared_cells_before_averaging(mixture, source):
    if source == "mixture":
        laid = mixture
    elif source == "iid":
        laid = lay_cells(_poisson(parametric_kernels(), 100, 5), water_years=[2001, 2002],
                         pseudo_years=2, replace_years=True)
    elif source == "annual":
        laid = lay_cells(_annual_sst("uniform_in_probability"), water_years=[2001, 2002],
                         pseudo_years=2, replace_years=True)
    else:
        laid = lay_cells(_rrft("uniform_in_probability"), water_years=[2001, 2002], pseudo_years=2)
    table = _table(laid)
    measure = _measure("auto", table, "renormalize_within_bin", False)
    assert isinstance(measure, WaterYearCells)
    assert measure.pseudo_years == 2
    for flat in ("stratified-annual", "poisson-events", "annual-maximum", "enumerated-pairs"):
        with pytest.raises(ValueError, match="water-year"):
            _measure(flat, table, "renormalize_within_bin", False)
    from stochastics.postprocess.measures import StratifiedAnnual
    with pytest.raises(ValueError, match="WaterYearCells"):
        assemble(table, StratifiedAnnual(), levels=[.5], aeps=[.1])
    other = "annual" if measure.count_law == "poisson" else "poisson"
    with pytest.raises(ValueError, match="annual|count_law"):
        assemble(table, WaterYearCells(2, other), levels=[.5], aeps=[.1])
    assert measure.count_law == ("poisson" if source in ("mixture", "iid") else "annual")
    if source == "mixture":
        result = assemble(table, measure, levels=[.5], aeps=[.1])
        # Unequal cell sizes change effort but each of four cells still has mass 1/4.
        events = laid.events()
        expected = []
        for y in range(4):
            at = events["year_id"] == y
            p = np.average(events["basin_average_depth"][at] > .5, weights=events["raw_weight"][at])
            expected.append(-np.expm1(-table.lambda_basin * p))
        assert result.aep_at_level[0, 0] == pytest.approx(np.mean(expected), abs=1e-12)


def test_cli_integrates_iid_parent_bins_at_the_recipe_arrival_rate(tmp_path):
    # The parent rate is recorded as arrival_rate. Exercise default assembly, including both Parquet reads.
    source = _poisson(parametric_kernels(), 300, 19, proposal=np.full(6, 1 / 6))
    recipe = lay_cells(source, water_years=[2001, 2002], allocation=[.25, .75], pseudo_years=2, replace_years=True)
    write_recipe(tmp_path / "recipe", recipe)
    write_responses(tmp_path / "responses.parquet", _responses(recipe))
    assert main(["postprocess", "assemble", "--recipe", str(tmp_path / "recipe"), "--responses",
                 str(tmp_path / "responses.parquet"), "--out", str(tmp_path / "output")]) == 0
    assert main(["postprocess", "assemble", "--recipe", str(tmp_path / "recipe"), "--responses",
                 str(tmp_path / "responses.parquet"), "--measure", "poisson-events",
                 "--out", str(tmp_path / "refused")]) == 2
    assert not (tmp_path / "refused.curves.parquet").exists()
    data, metadata = read_frequency_curves(tmp_path / "output.curves.parquet")
    assert metadata["measure"] == "water-year-cells"
    rate = source.manifest.annualization["arrival_rate"]
    assert metadata["lambda_basin"] == rate
    rows = data["axis"] == "aep-at-level"
    levels = data["x"][rows]
    events = recipe.events()
    expected = np.zeros(len(levels))
    for k in range(4):
        at = events["year_id"] == k
        hit = events["basin_average_depth"][at, None] > levels
        p = np.average(hit, weights=np.exp(events["log_weight"][at]), axis=0)
        expected += .25 * -np.expm1(-rate * p)
    assert np.ptp(expected) > 0.
    np.testing.assert_allclose(data["value"][rows], expected, rtol=0., atol=1e-12)


def test_parent_product_cell_table_reads_the_event_rate():
    kernels = parametric_kernels()
    design = _design()
    design.prepare(kernels.catalog, kernels)
    recipe = generate_sst_parent_events(design.parent_sampler, weight_scope="fixed-quota-event",
                                        grid=GRID, master_seed=8, events=120)
    laid = lay_cells(recipe, water_years=[2001, 2002])
    table = _table(laid)
    assert table.lambda_basin == recipe.manifest.annualization["arrival_rate"]


def test_cell_layout_cannot_replace_a_declared_non_poisson_count_law():
    kernels = parametric_kernels()
    recipe = generate_sst_poisson_years(_design(), kernels.catalog, kernels, grid=GRID, years=100,
                                        master_seed=19, below_threshold="zero-event",
                                        arrivals=NegativeBinomialArrivals(1., 2.))
    assert recipe.manifest.configuration["arrival_model"]["family"] == "negative-binomial"
    with pytest.raises(RecipeValidationError, match="Poisson"):
        lay_cells(recipe, water_years=[2001, 2002], replace_years=True)


@pytest.mark.parametrize("path", ["direct", "joined", "ordinary"])
def test_parent_product_keeps_its_quadrature_masses_and_needs_exact_ratios(path):
    kernels = parametric_kernels()
    design = _parent_design("importance_weighted", exponent=2.0)
    design.prepare(kernels.catalog, kernels)
    recipe = generate_sst_parent_events(design.parent_sampler, weight_scope="fixed-quota-event", grid=GRID,
                                        master_seed=8, events=400)
    laid = lay_cells(recipe, water_years=[2001])
    events = recipe.events()
    # The product's parent contributions carry the fixed mass before the random pattern ratios.
    expected = np.bincount(events["stratum_id"], weights=events["diag__parent_weight"])
    if path == "ordinary":
        with pytest.raises(RecipeValidationError, match="exact likelihood ratios"):
            cell_inputs(laid, normalization="ordinary")
    elif path == "direct":
        np.testing.assert_allclose(cell_inputs(laid)["stratum_masses"], expected, rtol=1e-12)
    else:
        table = _table(laid)
        np.testing.assert_allclose(table.stratum_mass, expected[table.stratum_id], rtol=1e-12)
