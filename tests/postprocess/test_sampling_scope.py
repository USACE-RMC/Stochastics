"""Sampling scope, uncertainty, annualization and metadata regressions."""

from dataclasses import replace
from datetime import date, timedelta

import numpy as np
import pytest

from pynumerics.distributions import Uniform

from apply.test_temperature_apply import World
from postprocess.test_cell_weight_regressions import _annual_sst, _rrft, _table
from recipe.test_event_dates_temperature import _temperature_record
from recipe.test_initial_conditions import _sst
from recipe.test_slices import _fixed_quota
from stochastics.apply.fragility import annual_failure_flags, trigger_elevations
from stochastics.catalog.bootstrap import PoissonRateSource
from stochastics.cli.postprocess import _measure
from stochastics.fragility import ResponseCurve
from stochastics.postprocess.assemble import assemble
from stochastics.postprocess.measures import AnnualMaximum, StratifiedAnnual, WaterYearCells
from stochastics.postprocess.results import metadata_for
from stochastics.recipe import RecipeValidationError
from stochastics.recipe.cells import cell_inputs, lay_cells
from stochastics.recipe.fragility import FragilityStructure, add_fragility, capacity_column
from stochastics.recipe.sst import lay_poisson_years, lay_years
from stochastics.recipe.temperature import with_record_temperature
from stochastics.sampling.cells import estimate_cells
from stochastics.transposition.arrivals import NegativeBinomialArrivals


def _auto(table):
    return _measure("auto", table, "renormalize_within_bin", False)


def test_uniform_quota_laid_over_actual_years_retains_the_layout_rate():
    table = _table(lay_poisson_years(_sst(World()), arrival_rate=3.))
    assert table.lambda_basin == 3.


@pytest.mark.parametrize("auto", [False, True])
def test_actual_poisson_years_read_the_realized_annual_maxima(auto):
    recipe = lay_poisson_years(_sst(World()), arrival_rate=3.)
    table = _table(recipe)
    values = recipe.events()["basin_average_depth"]
    maxima = np.full(table.synthetic_years, -np.inf)
    np.maximum.at(maxima, table.year_id, values)
    level = float(np.median(values))
    result = assemble(table, _auto(table) if auto else AnnualMaximum(), levels=[level], aeps=[.1])
    assert result.aep_at_level[0, 0] == pytest.approx(np.mean(maxima > level))


@pytest.mark.parametrize("exponent", [0., 2.])
def test_sst_standard_error_includes_the_magnitude_denominator(exponent):
    recipe = _annual_sst("importance_weighted", exponent=exponent)
    table = _table(recipe)
    y, s = table.values[:, 0], table.stratum_id
    q = .5 * (np.nanmax(y[s == 1]) + np.nanmin(y[s == 2]))
    result = assemble(table, _auto(table), levels=[q], aeps=[.1])
    # Each bin uses sum(a_i b_i I_i) / sum(a_i), where a is the parent density
    # and b is the conditional pattern ratio. Rebuild the denominator independently.
    parent = _annual_sst("importance_weighted").events()["weight"]
    variance = 0.
    for j in np.unique(s):
        at = s == j
        numerator = table.weight[at] * (y[at] > q)
        residual = numerator - numerator.sum() * parent[at] / parent[at].sum()
        variance += len(residual) * np.var(residual, ddof=1)
    assert result.standard_error[0, 0] == pytest.approx(np.sqrt(variance), abs=1e-13)


def test_integration_rows_cannot_be_reduced_to_any_hit_flags():
    r = lay_cells(_rrft("importance_weighted"), water_years=[2001, 2002], pseudo_years=2)
    token = "a" * 64 + "#0"
    curve = ResponseCurve([0., 1.], [0., 1.], load_units="ft", structure="dam")
    ready = add_fragility(r, [FragilityStructure(token, curve)])
    with pytest.raises(ValueError, match="cell"):
        annual_failure_flags(ready, {token: ready.events()["nonexceedance"]})


def test_cell_metadata_distinguishes_normalizations_and_mass_overrides():
    t = _table(lay_cells(_annual_sst("uniform_in_probability", exponent=2.), water_years=[2001],
                          replace_years=True))
    records = []
    for mode in ("ordinary", "self-normalized"):
        m = WaterYearCells(count_law="annual", normalization=mode, stratum_masses=(.1, .2, .3, .4))
        result = assemble(t, m, levels=[2.5], aeps=[.1])
        meta = metadata_for(result, t)
        assert meta.get("normalization") == mode
        assert meta["count_law"] == "annual" and meta["pseudo_years"] == 1
        assert "stratum_masses" in meta and "stratum_masses" in result.provenance
        records.append(meta)
    assert records[0] != records[1]


def test_cell_metadata_identifies_effective_rate_and_pseudo_year_count():
    t = _table(lay_cells(_sst(World()), water_years=[2001, 2002], pseudo_years=2))
    with pytest.warns(UserWarning, match="replaces the recipe's rate"):
        warned = assemble(t, WaterYearCells(pseudo_years=2, rate=3.), levels=[1.], aeps=[.1])
    scenario = WaterYearCells(pseudo_years=2, rate=3., allow_rate_override=True)
    result = assemble(t, scenario, levels=[1.], aeps=[.1])
    np.testing.assert_array_equal(warned.aep_at_level, result.aep_at_level)
    meta = metadata_for(result, t)
    assert meta.get("cell_rate") == 3. and meta["pseudo_years"] == 2 and meta["count_law"] == "poisson"


def test_standalone_rrft_record_temperature_respects_shared_year():
    r = lay_cells(_rrft("importance_weighted"), water_years=[2001, 2002], pseudo_years=2)
    hot = with_record_temperature(r, _temperature_record(), mode="season")
    events = hot.events()
    dates = [date(1, 1, 1) + timedelta(days=int(t) // 864000000000) for t in events["temperature_date"]]
    np.testing.assert_array_equal([d.year + (d.month >= 10) for d in dates], 2001 + events["year_id"] // 2)
    np.testing.assert_array_equal(events["weight"], r.events()["weight"])


def test_predictive_mixture_cannot_be_silently_collapsed_to_a_single_rate():
    recipe = _fixed_quota("uniform", mode="Predictive", knowledge_groups=5, events_per_stratum=100,
                          rate_uncertainty=PoissonRateSource(Uniform(.1, 8.)))
    with pytest.raises(RecipeValidationError, match="PointEstimate"):
        lay_cells(recipe, water_years=[2001, 2002])


def test_ordered_layout_cannot_reassign_standalone_temperature_dates():
    hot = with_record_temperature(_rrft("importance_weighted"), _temperature_record(), mode="season")
    with pytest.raises(RecipeValidationError, match="temperature"):
        lay_cells(hot, water_years=[2001, 2002])


def test_temperature_with_no_covered_window_in_assigned_year_refuses_other_years():
    r = lay_cells(_rrft("importance_weighted"), water_years=[1801, 1802])
    with pytest.raises(RecipeValidationError, match="water year"):
        with_record_temperature(r, _temperature_record(), mode="season")


def test_fixed_quota_laid_over_nonpoisson_years_also_reads_realized_maxima():
    r = lay_years(_sst(World()), arrivals=NegativeBinomialArrivals(3., 2.))
    t = _table(r)
    assert isinstance(_auto(t), AnnualMaximum)
    assert t.lambda_basin == 3.


def test_preexisting_predictive_layout_is_refused_by_direct_reader():
    laid = lay_cells(_sst(World()), water_years=[2001, 2002])
    legacy = replace(laid, manifest=replace(laid.manifest, mode="Predictive"))
    with pytest.raises(RecipeValidationError, match="PointEstimate"):
        cell_inputs(legacy)


def test_iid_cell_recipe_cannot_lose_a_whole_year_to_log_underflow():
    from recipe.test_parametric_cells import _poisson, parametric_kernels

    laid = lay_cells(_poisson(parametric_kernels(), 100, 5), water_years=[2001, 2002], replace_years=True)
    columns = dict(laid.events().columns)
    columns["log_weight"] = np.where(columns["year_id"] == 0, -800., 0.)
    shifted = laid._with_events(laid.manifest, columns)
    weights = cell_inputs(shifted)["weights"]
    assert np.all(weights > 0.)


def test_sst_nominal_pattern_declares_a_self_normalized_magnitude():
    assert _annual_sst("importance_weighted").manifest.normalization == "self-normalized-within-stratum"


def test_joint_sst_standard_error_with_a_missing_response_in_each_bin():
    t = _table(_annual_sst("importance_weighted", exponent=2.))
    v = t.values.copy()
    c = t.channel.copy()
    from stochastics.postprocess.table import CHANNEL_MISSING, CHANNEL_ROUTED
    for s in np.unique(t.stratum_id):
        at = np.flatnonzero((t.stratum_id == s) & (c[:, 0] == CHANNEL_ROUTED))
        if at.size:
            v[at[0], 0] = np.nan
            c[at[0], 0] = CHANNEL_MISSING
    t = replace(t, values=v, channel=c)
    level = 2.5
    result = assemble(t, StratifiedAnnual(weighted_errors=True), levels=[level], aeps=[.1])
    # Check the linearization by finite differences of unnormalized draw multiplicities.
    variance = 0.
    for s in np.unique(t.stratum_id):
        mask = t.stratum_id == s
        w = t.weight[mask]
        parent = w / t.raw_weight[mask]
        hit = v[mask, 0] > level
        observed = c[mask, 0] != CHANNEL_MISSING
        def estimate(m):
            return (w @ m) * parent.sum() / (parent @ m) * ((w * hit) @ m) / ((w * observed) @ m)
        eps = 1e-5
        perturb = np.eye(len(w)) * eps
        slope = (estimate(1. + perturb) - estimate(1. - perturb)) / (2. * eps)
        variance += len(w) * np.var(slope, ddof=1)
    assert result.standard_error[0, 0] == pytest.approx(np.sqrt(variance), abs=1e-9)


def test_poisson_layout_records_the_overridden_rate_for_recipe_consumers():
    r = lay_poisson_years(_sst(World()), arrival_rate=3.)
    assert r.manifest.annualization["lambda_basin"] == 3.


def test_old_poisson_layout_with_catalog_rate_uses_explicit_assignment_rate():
    r = lay_poisson_years(_sst(World()), arrival_rate=3.)
    manifest = replace(r.manifest, annualization={**r.manifest.annualization, "lambda_basin": .2})
    assert _table(replace(r, manifest=manifest)).lambda_basin == 3.


@pytest.mark.parametrize("source", [_annual_sst, _rrft], ids=["sst", "rrft"])
def test_weighted_segment_breaches_recover_the_cell_integral(source):
    original = source("importance_weighted")
    cells = lay_cells(original, water_years=[2001, 2002], pseudo_years=2, allocation=[.25, .75],
                      replace_years=source is _annual_sst)
    tokens = ["a" * 64 + "#0", "b" * 64 + "#0"]
    segment = ResponseCurve([0., 1.], [0., 1.], load_units="m", structure="reach")
    sites = [FragilityStructure(token, segment, segment="reach", sites=2) for token in tokens]
    ready = add_fragility(cells, sites, design="segment-downscale")
    events = ready.events()
    year, s = events["year_id"], events["stratum_id"]
    peak = events["nonexceedance"]
    routed = np.zeros(len(year), dtype=bool)
    exact = np.zeros(len(year), dtype=bool)
    triggers = trigger_elevations(ready)
    for token, load in zip(tokens, (peak, .8 * peak)):
        u = events[capacity_column(token)]
        assert all(np.unique(u[year == k]).size == 1 for k in range(4))
        routed |= load >= triggers[token]
        # Derive the exact per-site event directly from the source uniform and the load.
        exact |= u <= 1. - np.sqrt(1. - load)
    np.testing.assert_array_equal(routed, exact)
    expected = 0.
    for k in range(4):
        for j, mass in enumerate(original.strata["mass"]):
            rows = (year == k) & (s == j)
            expected += .25 * mass * np.average(exact[rows], weights=original.events()["weight"][rows])
    result = estimate_cells(values=routed.astype(float), levels=[.5], count_law="annual", **cell_inputs(ready))
    assert 0. < expected < 1.
    assert result.probability[0] == pytest.approx(expected, abs=1e-12)
