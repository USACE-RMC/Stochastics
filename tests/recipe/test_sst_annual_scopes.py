"""The parametric storm-transposition recipes of the annual scopes: fixed-quota annual strata and Poisson years.

``generate_sst_fixed_quota(..., weight_scope="fixed-quota-annual")`` draws one annual maximum per row in strata of
the annual non-exceedance; ``generate_sst_poisson_years`` lays a parametric design's IID events over Poisson
synthetic years. Both keep the replay columns of the event-scope parametric recipe, and the post-processor reads
each by its declared scope only.
"""

from __future__ import annotations

import math
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pytest
from pynumerics.distributions import Uniform

from parametric_catalog import CRITICAL_DURATION_HOURS, parametric_kernels, rebind
from stochastics.postprocess import measures
from stochastics.postprocess.assemble import assemble
from stochastics.postprocess.table import EventTable
from stochastics.catalog.bootstrap import PoissonRateSource
from stochastics.identity import dotnet_ticks
from stochastics.random import MersenneTwister, derive_seed
from stochastics.recipe import EventStatus, GridDeclaration, RandomSlotTable, RecipeValidationError
from stochastics.recipe.initial_conditions import (
    EVENT_DATE_YEAR_STREAM,
    add_initial_conditions,
    anchor_water_years,
    record_water_years,
    synthetic_water_years,
)
from stochastics.recipe.parquet import read_recipe, write_recipe
from stochastics.recipe.sst import (
    BELOW_THRESHOLD_COUNT_STREAM,
    BELOW_THRESHOLD_PAIR_STREAM,
    SST_KNOWLEDGE,
    SST_MODE,
    SST_SOURCES,
    SST_WEIGHT_SCOPE,
    generate_sst_fixed_quota,
    generate_sst_iid,
    generate_sst_parent_events,
    generate_sst_poisson_years,
)
from stochastics.records.states import StateColumn, StateRecord
from stochastics.responses import ResponseMetadata, RoutedResponses
from stochastics.sampling.parent import RainfallParentDefinition
from stochastics.sampling.stratify import MagnitudeStratification
from stochastics.transposition.basin_parent import fit_basin_parent
from stochastics.transposition.depth_table import TranspositionDepthTable
from stochastics.transposition.designs import ParametricTranspositionDesign
from stochastics.transposition.scaling import compute_scale_factor

GRID = GridDeclaration(1.0, 8, CRITICAL_DURATION_HOURS, unit_system="Metric")
"""The model grid of the synthetic catalog (hourly, eight steps, the parent's duration)."""

HASH = "0123456789abcdef" * 4
"""A model configuration hash."""

PER_STRATUM = 6
"""The fixed quota per stratum."""


@pytest.fixture(scope="module")
def kernels():
    """The synthetic catalog's kernels."""
    return parametric_kernels()


def _annual_design(**kwargs) -> ParametricTranspositionDesign:
    """A parametric design over an annual GEV parent with six magnitude strata."""
    parent = RainfallParentDefinition.annual_gev(2.0, 0.6, 0.1, CRITICAL_DURATION_HOURS, "mm")
    magnitude = MagnitudeStratification(min_aep=1e-4, max_aep=0.9, number_of_bins=6, scale="uniform",
                                        rule="uniform_in_probability")
    return ParametricTranspositionDesign(parent, "mm", (0.5, 1.0), magnitude=magnitude, **kwargs, pattern_pairing="rank-band")


def _bits(values) -> np.ndarray:
    """The float64 bit patterns."""
    return np.asarray(values, dtype=np.float64).view(np.uint64)


def _annual_recipe(kernels, **kwargs):
    """The fixed-quota-annual recipe of the annual design."""
    return generate_sst_fixed_quota(_annual_design(), kernels.catalog, kernels, grid=GRID,
                                    events_per_stratum=PER_STRATUM, master_seed=7, weight_scope="fixed-quota-annual",
                                    model_configuration_hash=HASH, **kwargs)


# -- fixed-quota annual strata ----------------------------------------------------------------------------------------

def test_annual_rows_are_the_parent_strata_annual_draws(kernels):
    # Arrange
    work = _annual_design()
    work.prepare(kernels.catalog, kernels)
    count = 6 * PER_STRATUM
    patterns = MersenneTwister(derive_seed(7, "Storms")).next_doubles(count)
    magnitudes = MersenneTwister(derive_seed(7, "Multipliers")).next_doubles(count)
    rows = np.concatenate([work.parent_sampler.sample_fixed_quota_bin(
        s, magnitudes[s * PER_STRATUM:(s + 1) * PER_STRATUM], patterns[s * PER_STRATUM:(s + 1) * PER_STRATUM],
        True, True) for s in range(6)])

    # Act
    recipe = _annual_recipe(kernels)
    events = recipe.events()

    # Assert: the decisions are the sampler's annual rows on the stream uniforms
    for column, j in (("storm_index", 1), ("placement_index", 2), ("multiplier", 7), ("raw_weight", 12),
                      ("weight", 13), ("target", 6), ("nonexceedance", 8), ("pair_index", 0)):
        assert np.array_equal(_bits(events[column]), _bits(rows[:, j])), column
    m = recipe.manifest
    assert m.weight_scope == "fixed-quota-annual" and m.design == "sst-parametric"
    assert m.counts.synthetic_years == count and m.configuration["below_threshold"] == "empirical"
    assert m.inputs["model_configuration_hash"] == HASH
    assert np.array_equal(events["year_id"], np.arange(count))


def test_annual_targets_are_parent_annual_quantiles_and_empty_years_are_not_routed(kernels):
    # Arrange
    work = _annual_design()
    work.prepare(kernels.catalog, kernels)
    gev = work.parent_definition.distribution
    rate = kernels.catalog.operative_arrival_rate

    # Act
    events = _annual_recipe(kernels).events()

    # Assert
    p = np.asarray(events["nonexceedance"])
    target = np.asarray(events["target"])
    empty = p <= math.exp(-rate)
    assert empty.any() and not empty.all()
    np.testing.assert_allclose(target[~empty], np.asarray(gev.inverse_cdf(p[~empty])), rtol=1e-12)
    status = np.asarray(events["status"])
    assert np.all(status[empty] == EventStatus.SKIPPED_DRAW) and np.all(status[~empty] == EventStatus.ROUTE)
    for name in ("storm_index", "placement_index", "pair_index"):
        assert np.all(np.asarray(events[name])[empty] == -1)
    assert np.all(target[empty] == 0.0) and np.all(np.asarray(events["basin_average_depth"])[empty] == 0.0)
    assert all(v is None for v in np.asarray(events["draw_id"])[empty])
    assert np.all(np.asarray(events["month"])[empty] == 0)


def test_annual_rows_carry_the_replay_identities(kernels):
    # Arrange
    work = _annual_design()
    work.prepare(kernels.catalog, kernels)
    events = _annual_recipe(kernels).events()
    routed = np.flatnonzero(np.asarray(events["status"]) == EventStatus.ROUTE)

    # Act / Assert: the multiplier is the target over the pair's depth, the depth the design's, bit for bit
    table = work.sampler.depth_table
    for i in routed.tolist():
        storm, placement = int(events["storm_index"][i]), int(events["placement_index"][i])
        pair = int(events["pair_index"][i])
        assert pair == work.scaler.find_pair_index(storm, placement)
        assert _bits(compute_scale_factor(table.pair_peak(pair)[0], float(events["target"][i]))) == \
            _bits(events["multiplier"][i])
        assert _bits(work.evaluate_basin_depth(kernels, storm, placement, float(events["multiplier"][i]))) == \
            _bits(events["basin_average_depth"][i])


def test_annual_recipes_round_trip_and_repeat(tmp_path: Path, kernels):
    # Arrange
    recipe = _annual_recipe(kernels)

    # Act
    again = _annual_recipe(kernels)
    write_recipe(tmp_path / "annual", recipe)
    restored = read_recipe(tmp_path / "annual")

    # Assert
    assert again.fingerprint == recipe.fingerprint
    assert restored.fingerprint == recipe.fingerprint


def test_the_event_scope_recipe_declares_no_annual_entries(kernels):
    # Act
    recipe = generate_sst_fixed_quota(_annual_design(), kernels.catalog, kernels, grid=GRID,
                                      events_per_stratum=PER_STRATUM, master_seed=7)

    # Assert
    assert recipe.manifest.weight_scope == "fixed-quota-event"
    assert recipe.manifest.counts.synthetic_years is None
    assert "below_threshold" not in recipe.manifest.configuration
    assert np.all(np.asarray(recipe.events()["year_id"]) == -1)


@pytest.mark.parametrize(("kwargs", "code"), [
    ({"design": "no-magnitude"}, SST_WEIGHT_SCOPE),
    ({"mode": "Predictive"}, SST_MODE),
    ({"mode": "FullUncertainty", "realizations": 2}, SST_MODE),
    ({"rate_uncertainty": "source"}, SST_KNOWLEDGE),
    ({"sampling_plan": {}}, SST_SOURCES),
])
def test_the_annual_scope_refuses_what_it_does_not_take(kernels, kwargs, code):
    # Arrange
    design = _annual_design()
    if kwargs.pop("design", None):
        design = ParametricTranspositionDesign(design.parent_definition, "mm", (0.5, 1.0), pattern_pairing="rank-band")
    if kwargs.get("rate_uncertainty") == "source":
        kwargs["rate_uncertainty"] = PoissonRateSource(Uniform(1.0, 3.0))

    # Act / Assert
    with pytest.raises(RecipeValidationError) as error:
        generate_sst_fixed_quota(design, kernels.catalog, kernels, grid=GRID, events_per_stratum=PER_STRATUM,
                                 master_seed=7, weight_scope="fixed-quota-annual", **kwargs)
    assert error.value.code == code


def test_an_unknown_lower_tail_policy_is_refused(kernels):
    with pytest.raises(ValueError, match="below_threshold"):
        _annual_recipe(kernels, below_threshold="drop")


# -- Poisson years ------------------------------------------------------------------------------------------------------

@pytest.fixture(scope="module")
def pooled(kernels):
    """The pooled POT parent of the catalog, its re-rated catalog and kernels, and its design."""
    fit = fit_basin_parent(kernels, threshold=1.0, depth_units="mm", critical_duration_hours=CRITICAL_DURATION_HOURS)
    rated = rebind(kernels, fit.rated_catalog(kernels.catalog))
    design = ParametricTranspositionDesign(fit.definition(), "mm", (0.5, 1.0),
                                           minimum_pattern_depth=fit.minimum_pattern_depth, pattern_pairing="rank-band")
    return fit, rated, design


def test_poisson_years_lay_the_iid_batch_out_as_replay_rows(pooled):
    # Arrange
    fit, rated, design = pooled
    work = design.clone()
    work.prepare(rated.catalog, rated)
    iid = generate_sst_iid(work.sampler, grid=GRID, master_seed=5, years=200).events()

    # Act
    recipe = generate_sst_poisson_years(design, rated.catalog, rated, grid=GRID, years=200, master_seed=5,
                                        below_threshold="zero-event", model_configuration_hash=HASH)
    events = recipe.events()

    # Assert: the decisions are the IID sampler's, the columns the replay rows without diagnostics
    for name in ("storm_index", "placement_index", "multiplier", "target", "pair_index", "year_id", "weight",
                 "log_weight", "stratum_id"):
        assert np.array_equal(np.asarray(events[name]), np.asarray(iid[name])), name
    assert not [name for name in events.names if name.startswith("diag__")]
    assert "nonexceedance" not in events.names
    m = recipe.manifest
    assert (m.design, m.weight_scope, m.counts.synthetic_years) == ("sst-parametric", "iid-event", 200)
    assert m.inputs["model_configuration_hash"] == HASH and "poisson_years" in m.configuration
    assert m.annualization["arrival_rate"] == fit.rate
    assert np.all(np.diff(np.asarray(events["year_id"])) >= 0)
    assert np.all(np.asarray(events["raw_weight"]) == 1.0)
    table = work.sampler.depth_table
    for i in range(events.rows):
        storm, placement = int(events["storm_index"][i]), int(events["placement_index"][i])
        multiplier = float(events["multiplier"][i])
        pair = int(events["pair_index"][i])
        assert _bits(compute_scale_factor(table.pair_peak(pair)[0], float(events["target"][i]))) == _bits(multiplier)
        assert _bits(work.evaluate_basin_depth(rated, storm, placement, multiplier)) == \
            _bits(events["basin_average_depth"][i])


def test_poisson_years_under_parent_strata_carry_the_event_nonexceedance(pooled):
    # Arrange
    fit, rated, design = pooled
    magnitude = MagnitudeStratification(min_aep=1e-4, max_aep=0.9, number_of_bins=4, scale="uniform",
                                        rule="uniform_in_probability")
    stratified = ParametricTranspositionDesign(fit.definition(), "mm", (0.5, 1.0), magnitude=magnitude,
                                               minimum_pattern_depth=fit.minimum_pattern_depth, pattern_pairing="rank-band")
    work = stratified.clone()
    work.prepare(rated.catalog, rated)
    parent = generate_sst_parent_events(work.parent_sampler, weight_scope="iid-event", grid=GRID, master_seed=5,
                                        years=100).events()

    # Act
    events = generate_sst_poisson_years(stratified, rated.catalog, rated, grid=GRID, years=100, master_seed=5,
                                        below_threshold="zero-event").events()

    # Assert
    assert np.array_equal(_bits(events["nonexceedance"]), _bits(parent["nonexceedance"]))
    assert np.array_equal(_bits(events["weight"]), _bits(parent["weight"]))
    raw = [work.compute_raw_weight(int(s), int(p), 1.0) for s, p in zip(events["storm_index"],
                                                                         events["placement_index"], strict=True)]
    assert np.array_equal(_bits(events["raw_weight"]), _bits(raw))


def test_poisson_years_refuse_another_design(kernels):
    from stochastics.transposition.designs import UniformTranspositionDesign
    with pytest.raises(TypeError, match="ParametricTranspositionDesign"):
        generate_sst_poisson_years(UniformTranspositionDesign(1), kernels.catalog, kernels, grid=GRID, years=10,
                                   master_seed=1)


# -- the post-processor honours the declared scope ----------------------------------------------------------------

def _rainfall_table(recipe) -> EventTable:
    """The recipe joined with its own basin-average depths as the routed outcome."""
    events = recipe.events()
    status = np.where(np.asarray(events["status"]) == EventStatus.ROUTE, 0, 1).astype(np.int8)
    metadata = ResponseMetadata(recipe.fingerprint, "rainfall", "", {"basin": {"units": "mm", "harvest": "peak"}},
                                "tests", "0")
    responses = RoutedResponses.from_wide(metadata, {"event_index": events["event_index"],
                                                     "realization_id": events["realization_id"],
                                                     "value__basin": np.where(status == 0,
                                                                              events["basin_average_depth"], np.nan),
                                                     "status": status})
    return EventTable.from_recipe(recipe, responses)


def test_annual_rows_are_read_as_weighted_annual_draws(kernels):
    # Arrange
    recipe = _annual_recipe(kernels)
    table = _rainfall_table(recipe)
    events = recipe.events()
    routed = np.asarray(events["status"]) == EventStatus.ROUTE
    levels = np.array([1.5, 2.5, 4.0])

    # Act
    measure = measures.from_weight_scope(recipe.manifest.weight_scope)
    result = assemble(table, measure, levels=levels, aeps=[0.5, 0.1, 0.01])

    # Assert: AEP(x) is the weight of the rows above x, with no Poisson link
    assert isinstance(measure, measures.StratifiedAnnual) and math.isnan(table.lambda_basin)
    depth = np.asarray(events["basin_average_depth"])
    weight = np.asarray(events["weight"])
    expected = [math.fsum(weight[routed & (depth > x)].tolist()) for x in levels]
    np.testing.assert_allclose(result.aep_at_level[0], expected, rtol=1e-12, atol=1e-15)
    assert np.all(np.isfinite(result.standard_error[0]))


@pytest.mark.parametrize("measure", [measures.AnnualMaximum(), measures.PoissonEvents()])
def test_annual_rows_are_never_read_as_synthetic_years_or_iid_events(kernels, measure):
    table = _rainfall_table(_annual_recipe(kernels))
    with pytest.raises(ValueError, match="stratum contributions"):
        assemble(table, measure, levels=[2.0], aeps=[0.1])


def test_poisson_years_are_read_by_their_year_maxima(pooled):
    # Arrange
    fit, rated, design = pooled
    recipe = generate_sst_poisson_years(design, rated.catalog, rated, grid=GRID, years=400, master_seed=5,
                                        storm_rate=fit.operative_storm_rate)
    table = _rainfall_table(recipe)
    events = recipe.events()

    # Act
    result = assemble(table, measures.from_weight_scope("iid-event"), levels=[2.0, 4.0], aeps=[0.1])

    # Assert: the fraction of years whose largest event exceeds the level
    maxima = np.full(400, -np.inf)
    np.maximum.at(maxima, np.asarray(events["year_id"]), np.asarray(events["basin_average_depth"]))
    np.testing.assert_allclose(result.aep_at_level[0], [np.mean(maxima > 2.0), np.mean(maxima > 4.0)], rtol=1e-12)


# -- the empirical rule below the threshold -------------------------------------------------------------------------

def test_poisson_years_keep_the_catalog_pairs_below_the_threshold_at_their_rates(pooled):
    # Arrange: the re-rated catalog, whose operative rate is the fitted exceedance rate of the parent events
    fit, rated, design = pooled
    zero = generate_sst_poisson_years(design, rated.catalog, rated, grid=GRID, years=2000, master_seed=5,
                                      below_threshold="zero-event").events()

    # Act
    recipe = generate_sst_poisson_years(design, rated.catalog, rated, grid=GRID, years=2000, master_seed=5,
                                        storm_rate=fit.operative_storm_rate)
    events = recipe.events()

    # Assert: the parent events are unchanged; the catalog events lie at or below u, unscaled, at R * mass(D <= u)
    catalog_rows = np.asarray(events["stratum_id"]) == -1
    assert int((~catalog_rows).sum()) == zero.rows
    assert np.array_equal(np.sort(np.asarray(events["target"])[~catalog_rows]), np.sort(np.asarray(zero["target"])))
    targets = np.asarray(events["target"])[catalog_rows]
    assert targets.size and np.all((targets > 0.0) & (targets <= fit.threshold))
    assert np.all(np.asarray(events["multiplier"])[catalog_rows] == 1.0)
    assert np.all(np.asarray(events["weight"])[catalog_rows] == 1.0)
    depth_table = TranspositionDepthTable.create(rated, CRITICAL_DURATION_HOURS)
    depths, mass = depth_table.depths, depth_table.nominal_probabilities
    pair_rate = (fit.operative_storm_rate - fit.rate) / math.fsum(mass[depths <= fit.threshold].tolist())
    assert pair_rate == pytest.approx(fit.operative_storm_rate, rel=1e-12)  # the pairs keep their catalog rates
    rate = pair_rate * math.fsum(mass[(depths > 0.0) & (depths <= fit.threshold)].tolist())
    record = recipe.manifest.configuration["below_threshold_events"]
    assert record["rate"] == pytest.approx(rate, rel=1e-12)
    assert abs(targets.size / 2000 - rate) <= 5.0 * math.sqrt(rate / 2000)
    names = [s.name for s in recipe.manifest.streams]
    assert names[-2:] == [BELOW_THRESHOLD_COUNT_STREAM, BELOW_THRESHOLD_PAIR_STREAM]
    assert np.all(np.diff(np.asarray(events["year_id"])) >= 0)


def test_annual_strata_of_an_annual_parent_at_the_catalog_rate_add_no_catalog_year(kernels):
    # Arrange: the annual parent resolves at the catalog's own rate, so it leaves no rate below its threshold
    work = _annual_design()
    work.prepare(kernels.catalog, kernels)
    assert work.sampler.parent.arrival_rate == kernels.catalog.operative_arrival_rate
    depths = work.sampler.depth_table.depths
    assert np.any((depths > 0.0) & (depths <= work.sampler.parent.threshold))

    # Act
    events = _annual_recipe(kernels).events()  # the empirical rule is the default
    zero = _annual_recipe(kernels, below_threshold="zero-event").events()

    # Assert: every year below exp(-lambda) stays without rain, exactly as under zero-event
    assert np.array_equal(np.asarray(events["status"]), np.asarray(zero["status"]))
    assert np.array_equal(_bits(events["target"]), _bits(zero["target"]))


def test_the_empirical_rule_on_a_re_rated_catalog_needs_the_storm_rate(pooled):
    # Arrange: the catalog re-rated to the parent's exceedance rate, whose own rate would leave no rate below u
    fit, rated, design = pooled
    magnitude = MagnitudeStratification(min_aep=1e-3, max_aep=0.99, number_of_bins=4, scale="uniform",
                                        rule="uniform_in_probability")
    annual = ParametricTranspositionDesign(fit.definition(), "mm", (0.5, 1.0), magnitude=magnitude,
                                           minimum_pattern_depth=fit.minimum_pattern_depth, pattern_pairing="rank-band")

    # Act / Assert: without storm_rate both layouts refuse rather than add no catalog event below u
    with pytest.raises(ValueError, match="storm_rate"):
        generate_sst_poisson_years(design, rated.catalog, rated, grid=GRID, years=20, master_seed=5)
    with pytest.raises(ValueError, match="storm_rate"):
        generate_sst_fixed_quota(annual, rated.catalog, rated, grid=GRID, events_per_stratum=4, master_seed=3,
                                 weight_scope="fixed-quota-annual")
    recipe = generate_sst_poisson_years(design, rated.catalog, rated, grid=GRID, years=20, master_seed=5,
                                        below_threshold="zero-event")
    assert recipe.manifest.counts.synthetic_years == 20


def test_annual_strata_of_a_peaks_over_threshold_parent_take_catalog_maxima_below_it(pooled):
    # Arrange: the pooled parent's annual law over the re-rated catalog, stratified from AEP 0.99
    fit, rated, _ = pooled
    magnitude = MagnitudeStratification(min_aep=1e-3, max_aep=0.99, number_of_bins=4, scale="uniform",
                                        rule="uniform_in_probability")
    design = ParametricTranspositionDesign(fit.definition(), "mm", (0.5, 1.0), magnitude=magnitude,
                                           minimum_pattern_depth=fit.minimum_pattern_depth, pattern_pairing="rank-band")

    # Act
    recipe = generate_sst_fixed_quota(design, rated.catalog, rated, grid=GRID, events_per_stratum=40, master_seed=3,
                                      weight_scope="fixed-quota-annual", storm_rate=fit.operative_storm_rate)
    events = recipe.events()

    # Assert: a year below exp(-lambda) and above exp(-R) takes an unscaled pair at or below u whose depth is the
    # empirical annual quantile, R * mass(x < D <= u) <= -log F - lambda < R * mass(x <= D <= u)
    p = np.asarray(events["nonexceedance"])
    target = np.asarray(events["target"])
    filled = (p <= math.exp(-fit.rate)) & (np.asarray(events["status"]) == EventStatus.ROUTE)
    assert filled.any()
    table = TranspositionDepthTable.create(rated, CRITICAL_DURATION_HOURS)
    depths, mass = table.depths, table.nominal_probabilities
    pairs = (depths > 0.0) & (depths <= fit.threshold)
    storm_rate = fit.operative_storm_rate
    c = (storm_rate - fit.rate) / math.fsum(mass[depths <= fit.threshold].tolist())
    for i in np.flatnonzero(filled).tolist():
        x, excess = target[i], -math.log(p[i]) - fit.rate
        assert x <= fit.threshold and float(events["multiplier"][i]) == 1.0 and float(events["raw_weight"][i]) == 1.0
        assert c * math.fsum(mass[pairs & (depths > x)].tolist()) <= excess + 1e-12
        assert c * math.fsum(mass[pairs & (depths >= x)].tolist()) > excess - 1e-12
    assert recipe.manifest.configuration["below_threshold_storm_rate"] == storm_rate


# -- the holder's minimum basin depth, model-held slots and per-year initial conditions -----------------------------

SLOTS = RandomSlotTable({"slot": ["StartingPool:pool#0", "ReservoirUncertainty:dam#0"], "kind": ["uniform", "seed"],
                         "cadence": ["event", "event"], "group": [None, None], "row_count": [-1, -1],
                         "row_weights": [[], []]})
"""A holder's event-cadence slots: a starting-pool uniform and an uncertain reservoir's seed."""

STATE_GUID = "6f1c2a5e-0000-4000-8000-000000000001"
"""The owner element of the state-record columns."""

STATE_COLUMNS = (StateColumn("ic__" + "a" * 64 + "#0.InitialDeficit", "initial-condition", STATE_GUID,
                             "a" * 64 + "#0", "InitialDeficit", "mm", "SB1"),
                 StateColumn("pool__" + "c" * 64 + "#0", "record", STATE_GUID, "c" * 64 + "#0", "InitialElevation",
                             "m", "Lake"))
"""The state record's columns (a loss deficit and a pool elevation)."""

STATE_FIRST = datetime(1980, 1, 1)
"""The first day of the state record."""


@pytest.fixture(scope="module")
def state_record() -> StateRecord:
    """A forty-year daily Metric state record whose values encode their day."""
    days = 14_610
    ticks = np.array([dotnet_ticks(STATE_FIRST + timedelta(days=d)) for d in range(days)], dtype=np.int64)
    day = np.arange(days, dtype=np.float64)
    return StateRecord("Metric", STATE_COLUMNS, ticks,
                       {STATE_COLUMNS[0].name: day * 0.001, STATE_COLUMNS[1].name: 500.0 + day / 1e4})


def _record_days(ticks) -> np.ndarray:
    """The record day of each resampled date."""
    return (np.asarray(ticks, dtype=np.int64) - dotnet_ticks(STATE_FIRST)) // 864_000_000_000


def test_poisson_years_mark_events_below_the_minimum_basin_depth_as_skipped_draws(pooled):
    # Arrange
    fit, rated, design = pooled
    plain = generate_sst_poisson_years(design, rated.catalog, rated, grid=GRID, years=200, master_seed=5,
                                       storm_rate=fit.operative_storm_rate)
    depth = np.asarray(plain.events()["basin_average_depth"])
    minimum = float(np.median(depth))

    # Act
    skipped = generate_sst_poisson_years(design, rated.catalog, rated, grid=GRID, years=200, master_seed=5,
                                         storm_rate=fit.operative_storm_rate, minimum_basin_depth=minimum)

    # Assert: the event-scope rule, status 2 below the minimum, every decision and weight unchanged
    a, b = plain.events(), skipped.events()
    assert np.all(np.asarray(a["status"]) == EventStatus.ROUTE)
    below = depth < minimum
    assert below.any() and not below.all()
    assert np.asarray(b["status"]).tolist() == np.where(below, EventStatus.SKIPPED_DRAW, EventStatus.ROUTE).tolist()
    for column in ("weight", "log_weight", "storm_index", "placement_index", "multiplier", "target", "year_id"):
        assert np.asarray(a[column]).tobytes() == np.asarray(b[column]).tobytes(), column
    assert skipped.manifest.configuration["minimum_basin_depth"] == minimum
    assert plain.manifest.configuration["minimum_basin_depth"] == 0.0
    with pytest.raises(ValueError, match="minimum_basin_depth"):
        generate_sst_poisson_years(design, rated.catalog, rated, grid=GRID, years=10, master_seed=5,
                                   minimum_basin_depth=-1.0)


def test_annual_strata_mark_years_below_the_minimum_basin_depth_as_skipped_draws(kernels):
    # Arrange
    plain = _annual_recipe(kernels).events()
    routed = np.asarray(plain["status"]) == EventStatus.ROUTE
    depth = np.asarray(plain["basin_average_depth"])
    minimum = float(np.median(depth[routed]))

    # Act
    events = _annual_recipe(kernels, minimum_basin_depth=minimum).events()

    # Assert: empty years stay status 2; routed years below the minimum become sampled non-exceeding draws
    expected = np.where(~routed | (depth < minimum), EventStatus.SKIPPED_DRAW, EventStatus.ROUTE)
    assert np.asarray(events["status"]).tolist() == expected.tolist()
    assert np.asarray(events["weight"]).tobytes() == np.asarray(plain["weight"]).tobytes()


def test_poisson_years_carry_the_slots_the_event_scope_generator_derives(pooled, kernels):
    # Arrange: the event-scope generator's slot columns at the same master seed
    fit, rated, design = pooled
    event_scope = generate_sst_fixed_quota(_annual_design(), kernels.catalog, kernels, grid=GRID,
                                           events_per_stratum=PER_STRATUM, master_seed=5, slots=SLOTS).events()

    # Act
    recipe = generate_sst_poisson_years(design, rated.catalog, rated, grid=GRID, years=200, master_seed=5,
                                        storm_rate=fit.operative_storm_rate, slots=SLOTS)
    events = recipe.events()

    # Assert: one table per slot stream, one value per row in row order, the single-pass derivation of the event scope
    n = events.rows
    pool = np.asarray(events["u__StartingPool:pool#0"])
    seeds = np.asarray(events["seed__ReservoirUncertainty:dam#0"])
    assert pool.tobytes() == MersenneTwister(derive_seed(5, "StartingPool:pool#0")).next_doubles(n).tobytes()
    shared = min(n, event_scope.rows)
    assert pool[:shared].tobytes() == np.asarray(event_scope["u__StartingPool:pool#0"])[:shared].tobytes()
    assert seeds[:shared].tobytes() == np.asarray(event_scope["seed__ReservoirUncertainty:dam#0"])[:shared].tobytes()
    streams = {s.name: s for s in recipe.manifest.streams}
    assert {streams[name].consumer for name in ("StartingPool:pool#0", "ReservoirUncertainty:dam#0")} == {"model-slot"}
    assert recipe.slots.content_sha256 == SLOTS.content_sha256
    assert recipe.manifest.inputs["slot_table_sha256"] == SLOTS.content_sha256
    # the decisions do not depend on the slots
    plain = generate_sst_poisson_years(design, rated.catalog, rated, grid=GRID, years=200, master_seed=5,
                                       storm_rate=fit.operative_storm_rate).events()
    for column in plain.names:
        assert np.array_equal(np.asarray(plain[column]), np.asarray(events[column])), column


def test_annual_strata_carry_one_slot_value_per_synthetic_year(kernels):
    # Act
    events = _annual_recipe(kernels, slots=SLOTS).events()

    # Assert
    pool = MersenneTwister(derive_seed(7, "StartingPool:pool#0")).next_doubles(events.rows)
    assert np.asarray(events["u__StartingPool:pool#0"]).tobytes() == pool.tobytes()
    assert "seed__ReservoirUncertainty:dam#0" in events.names


def test_poisson_years_refuse_a_slot_named_like_their_own_stream(pooled):
    # Arrange
    fit, rated, design = pooled
    clash = RandomSlotTable({"slot": [BELOW_THRESHOLD_PAIR_STREAM], "kind": ["uniform"], "cadence": ["event"],
                             "group": [None], "row_count": [-1], "row_weights": [[]]})

    # Act / Assert
    with pytest.raises(RecipeValidationError, match="collides"):
        generate_sst_poisson_years(design, rated.catalog, rated, grid=GRID, years=50, master_seed=5,
                                   storm_rate=fit.operative_storm_rate, slots=clash)


def test_poisson_year_initial_conditions_are_keyed_by_synthetic_year(pooled, state_record):
    # Arrange
    fit, rated, design = pooled
    recipe = generate_sst_poisson_years(design, rated.catalog, rated, grid=GRID, years=120, master_seed=5,
                                        storm_rate=fit.operative_storm_rate, slots=SLOTS)

    # Act
    warm = add_initial_conditions(recipe, rated.catalog, state_record, mode="season", per_year=True)

    # Assert: every event of a synthetic year reads its state in that year's one drawn record water year
    events = warm.events()
    drawn = synthetic_water_years(record_water_years(state_record), 120, 5)
    day = _record_days(events["resampled_date"])
    year_id = np.asarray(events["year_id"])
    for row in range(events.rows):
        anchor = anchor_water_years(state_record, np.array([day[row]]), int(events["driver_date"][row]))[0]
        assert anchor == drawn[year_id[row]]
    assert np.asarray(events[STATE_COLUMNS[0].name]).tobytes() == (day * 0.001).tobytes()
    slot = "u__StartingPool:pool#0"
    assert np.asarray(events[slot]).tobytes() == np.asarray(recipe.events()[slot]).tobytes()
    assert EVENT_DATE_YEAR_STREAM in {s.name for s in warm.manifest.streams}


def test_annual_strata_take_per_year_initial_conditions_and_leave_empty_years_unread(kernels, state_record):
    # Arrange
    recipe = _annual_recipe(kernels, slots=SLOTS)
    years = recipe.manifest.counts.synthetic_years

    # Act
    warm = add_initial_conditions(recipe, kernels.catalog, state_record, mode="season", per_year=True)

    # Assert: a routed year reads its drawn water year; an empty year (no storm, never routed) reads no state
    events = warm.events()
    empty = np.asarray(events["storm_index"]) == -1
    assert empty.any() and not empty.all()
    for name in ("driver_date", "resampled_date"):
        assert np.all(np.asarray(events[name])[empty] == -1)
    for column in STATE_COLUMNS:
        assert np.all(np.isnan(np.asarray(events[column.name])[empty]))
    drawn = synthetic_water_years(record_water_years(state_record), years, 7)
    day = _record_days(events["resampled_date"])
    for row in np.flatnonzero(~empty).tolist():
        anchor = anchor_water_years(state_record, np.array([day[row]]), int(events["driver_date"][row]))[0]
        assert anchor == drawn[int(events["year_id"][row])]
