"""The outer loop: knowledge draws, their recipe layouts, and the Predictive = FullUncertainty-mean identity.

The identity: a ``Predictive`` pass whose G knowledge groups each own an equal
quota of every stratum reads as the mean of the groups' conditional annual curves, and that mean equals the
``FullUncertainty`` mean over the same G draws. The storm-transposition generator draws both forms from the same
knowledge draws (``draw_knowledge`` at count G and seed), so the groups' masses, rates and catalog multisets are the
realizations' bit for bit. The responses here are the events' own basin-average depths, and an independent NumPy
evaluation of ``mean_g (1 - exp(-lambda_g S_g(x)))`` checks both reads. The uniform-exposure two-storm catalog is the
case the former by-value grouping got wrong: every replicate's rate scale is exactly 1, so every group carries the
same rate.
"""

from __future__ import annotations

import math

import numpy as np
import pytest
import recipe_fixtures as fx
from kernel_cases import Case
from pynumerics.distributions import LogNormal, Normal

from stochastics.catalog.bootstrap import PoissonRateSource, StormCatalogSource
from stochastics.frequency.arf_table import ArealReductionSource
from stochastics.frequency.tabular import UncertainPairedData
from stochastics.knowledge import (
    KnowledgeConfig,
    KnowledgeError,
    PercentileConsumer,
    RowSlot,
    SeasonalitySource,
    assign_epistemic_percentiles,
    balanced_groups,
    chain_table,
    draw_knowledge,
    per_event_groups,
    predictive_columns,
    realization_table,
)
from stochastics.postprocess import measures
from stochastics.postprocess.assemble import assemble
from stochastics.postprocess.table import CHANNEL_NONE, CHANNEL_ROUTED, CHANNEL_SKIPPED_DRAW, EventTable
from stochastics.recipe import EventStatus, GridDeclaration, RandomSlotTable, Recipe, RecipeValidationError
from stochastics.recipe.parquet import read_recipe, write_recipe
from stochastics.recipe.sst import SST_KNOWLEDGE, SST_MODE, generate_sst_fixed_quota
from stochastics.transposition.designs import EnumeratedDepthDesign, UniformTranspositionDesign

TOKEN = "ab" * 32 + "#1"


# -- the draws ---------------------------------------------------------------------------------------------------

def test_draws_follow_the_named_streams_and_the_consumer_sort_key() -> None:
    # Arrange: the pool's percentile slot sorts at its consumer name.
    consumers = (PercentileConsumer("FrequencyCurve"), PercentileConsumer("StartingPool:" + TOKEN,
                                                                         "StartingPool:" + TOKEN + ".Percentile"),
                 PercentileConsumer("ReservoirSrf:" + TOKEN, "ReservoirSrf:" + TOKEN))
    config = KnowledgeConfig(percentile_consumers=consumers,
                             row_slots=(RowSlot("Parameters", "Parameters.Uncertainty", 3, (1.0, 0.0, 2.0)),),
                             curve_weights=np.zeros(5),
                             seasonality=SeasonalitySource("WilsonScore", month_counts=np.arange(12) + 1.0))

    # Act
    draws = draw_knowledge(config, 6, 2026)

    # Assert
    design = assign_epistemic_percentiles([c.consumer for c in consumers], 6, 2026)
    assert design.names == ("FrequencyCurve", "ReservoirSrf:" + TOKEN, "StartingPool:" + TOKEN)
    assert draws.slot_columns["pct__StartingPool:" + TOKEN + ".Percentile"].tobytes() == \
        design.column("StartingPool:" + TOKEN).tobytes()
    assert draws.slot_columns["pct__ReservoirSrf:" + TOKEN].tobytes() == design.column("ReservoirSrf:" + TOKEN).tobytes()
    assert 1 not in draws.slot_columns["row__Parameters"].tolist()
    assert draws.curve_row.min() >= 0 and draws.curve_row.max() < 5
    np.testing.assert_allclose(draws.seasonality.sum(axis=1), 1.0, atol=1e-15)
    assert draws.streams == ("Epistemic", "Parameters.Uncertainty", "FrequencyCurve.Uncertainty",
                             "Seasonality.Uncertainty")
    assert draws.drawn == {"curve_row", "seasonality"}
    table = realization_table(draws)
    assert table.rows == 6 and table["curve_row"].tobytes() == draws.curve_row.tobytes()


def test_areal_reduction_reads_the_realization_factor_at_the_critical_duration() -> None:
    # Arrange
    source = ArealReductionSource(UncertainPairedData([6.0, 24.0, 72.0],
                                                      [Normal(m, 0.05 * m) for m in (0.70, 0.85, 0.95)]))
    config = KnowledgeConfig(percentile_consumers=(PercentileConsumer("ArealReduction"),), areal_reduction=source,
                             critical_duration_hours=24.0)

    # Act
    draws = draw_knowledge(config, 5, 3)

    # Assert
    reference = source.clone()
    reference.assign_percentiles(assign_epistemic_percentiles(["ArealReduction"], 5, 3).column("ArealReduction"))
    reference.initialize(5, 0)
    assert draws.areal_factor.tolist() == [reference.get_realization(i).get_factor(24.0) for i in range(5)]
    assert "areal_factor" in draws.drawn
    with pytest.raises(KnowledgeError):
        draw_knowledge(KnowledgeConfig(areal_reduction=source, critical_duration_hours=24.0), 5, 3)


def test_rate_and_catalog_sources_are_exclusive_and_pool_names_single_use() -> None:
    # Arrange
    rate = PoissonRateSource(LogNormal(0.5, 0.1))
    catalog_source = StormCatalogSource()

    # Act / Assert
    with pytest.raises(KnowledgeError) as error:
        draw_knowledge(KnowledgeConfig(catalog_uncertainty=catalog_source, rate_uncertainty=rate), 3, 1)
    assert error.value.code == "ku-sources"
    pool = "StartingPool:" + TOKEN + ".Uncertainty"
    row_slot = "StartingPool:" + TOKEN + ".Row"
    slot = "StartingPool:" + TOKEN + ".Percentile"
    with pytest.raises(KnowledgeError) as error:
        draw_knowledge(KnowledgeConfig(percentile_consumers=(PercentileConsumer("StartingPool:" + TOKEN, slot),),
                                       row_slots=(RowSlot(row_slot, pool, 4, method="pool"),)), 3, 1)
    assert error.value.code == "pool-dual-use"
    other = "StartingPool:" + "cd" * 32 + "#1"
    two_pools = draw_knowledge(KnowledgeConfig(
        percentile_consumers=(PercentileConsumer(other, other + ".Percentile"),),
        row_slots=(RowSlot(row_slot, pool, 4, method="pool"),)), 3, 1)
    assert set(two_pools.slot_columns) == {"pct__" + other + ".Percentile", "row__" + row_slot}
    assert pool in two_pools.streams
    draws = draw_knowledge(KnowledgeConfig(rate_uncertainty=rate, basin_hit_probability=0.25), 4, 8)
    assert len(set(draws.lambda_basin.tolist())) == 4 and np.all(draws.rate_scale == 1.0)
    assert draws.drawn == {"lambda_basin"}  # a rate draw leaves rate_scale at 1: it is not a drawn column


def test_group_layouts() -> None:
    # Act / Assert
    assert balanced_groups(3, 6, 3).tolist() == [0, 0, 1, 1, 2, 2] * 3
    assert per_event_groups(4).tolist() == [0, 1, 2, 3]
    with pytest.raises(KnowledgeError) as error:
        balanced_groups(2, 5, 2)
    assert error.value.code == "ku-groups"
    draws = draw_knowledge(KnowledgeConfig(curve_weights=np.zeros(3)), 2, 4)
    columns = predictive_columns(draws, np.array([1, 0, 1], dtype=np.int32))
    assert set(columns) == {"curve_row", "ku_group"}
    assert columns["curve_row"].tolist() == [draws.curve_row[1], draws.curve_row[0], draws.curve_row[1]]
    with pytest.raises(KnowledgeError):
        predictive_columns(draws, np.array([2], dtype=np.int32))


def test_per_event_predictive_recipe_with_the_seam_validates() -> None:
    # Arrange: Predictive: one knowledge draw per event, ku_group the event index.
    slot = "Parameters"
    slots = RandomSlotTable({"slot": [fx.POOL_SLOT, slot], "kind": ["uniform", "row"],
                             "cadence": ["event", "realization"], "group": [None, None],
                             "row_count": np.array([-1, 3], dtype=np.int32),
                             "row_weights": [np.zeros(0), np.zeros(0)]})
    draws = draw_knowledge(KnowledgeConfig(row_slots=(RowSlot(slot, "Parameters.Uncertainty", 3),),
                                           curve_weights=np.zeros(4)), 6, 77)
    events = fx.mode2_events()
    events.update(predictive_columns(draws, per_event_groups(6)))
    seam = {"grid_fingerprint": fx.GRID.fingerprint, "per_event_seam": True}

    # Act
    recipe = Recipe.build(fx.manifest(mode="Predictive", inputs=seam), events, strata=fx.mode2_strata(),
                          patterns=fx.patterns(), slots=slots)

    # Assert
    assert recipe.events()["ku_group"].tolist() == list(range(6))
    assert recipe.events()["row__Parameters"].tobytes() == draws.slot_columns["row__Parameters"].tobytes()


# -- storm transposition: FullUncertainty with knowledge sources, Predictive groups, the identity -------------------

class _Bound:
    """A kernels-fixture catalog with prepared kernels and a grid holding every storm."""

    def __init__(self, name: str) -> None:
        case = Case(name)
        self.catalog = case.catalog
        self.kernels = case.kernels.prepare()
        steps = max(int(storm.steps) for storm in self.catalog.storms)
        self.grid = GridDeclaration(1.0, steps + 2, 1.0, unit_system="Metric")

    def recipe(self, design: object, **kwargs: object) -> Recipe:
        """Generate a fixed-quota recipe."""
        arguments: dict[str, object] = dict(grid=self.grid, events_per_stratum=12, master_seed=20261021)
        arguments.update(kwargs)
        return generate_sst_fixed_quota(design, self.catalog, self.kernels, **arguments)  # type: ignore[arg-type]


@pytest.fixture(scope="module")
def two_storm() -> _Bound:
    """The uniform-exposure two-storm catalog (one storm in each of 2015 and 2016)."""
    return _Bound("interop-two-storm")


def _occupied_years(bound: _Bound) -> StormCatalogSource:
    """The year-block bootstrap over the storm years alone: every resampled year holds one storm, so every
    replicate keeps two storms and its rate scale is exactly 1."""
    return StormCatalogSource(sorted({storm.storm_date.year for storm in bound.catalog.storms}))


@pytest.fixture(scope="module")
def forty_storm() -> _Bound:
    """The forty-storm catalog (replicate rate scales differ)."""
    return _Bound("synthetic-forty-storm")


def _channels(status: np.ndarray) -> np.ndarray:
    """The post-processor channel of each recipe status (routed, sampled draw, weightless)."""
    return np.select([status == EventStatus.ROUTE, status == EventStatus.SKIPPED_DRAW],
                     [CHANNEL_ROUTED, CHANNEL_SKIPPED_DRAW], CHANNEL_NONE).astype(np.int8)


def _predictive_table(recipe: Recipe, *, groups: bool = True) -> EventTable:
    """The Predictive pass with each event's basin-average depth as its response."""
    e = recipe.events()
    return EventTable.from_arrays(e["basin_average_depth"], e["weight"], stratum_id=e["stratum_id"],
                                  channel=_channels(e["status"]), mode="Predictive",
                                  event_lambda=e["lambda_basin"], ku_group=e["ku_group"] if groups else None)


def _matched_full_table(recipe: Recipe, groups: int) -> tuple[EventTable, np.ndarray]:
    """The FullUncertainty form of the same draws: group g as realization g, weights its conditional weights."""
    e = recipe.events()
    order = np.argsort(e["ku_group"], kind="stable")
    group = e["ku_group"][order]
    lam = np.array([e["lambda_basin"][e["ku_group"] == g][0] for g in range(groups)])
    table = EventTable.from_arrays(e["basin_average_depth"][order], e["weight"][order] * groups,
                                   stratum_id=e["stratum_id"][order], channel=_channels(e["status"][order]),
                                   realization_id=group, event_index=np.arange(e.rows), mode="FullUncertainty",
                                   realization_lambda=lam)
    return table, lam


def _independent_mixture(recipe: Recipe, levels: np.ndarray) -> np.ndarray:
    """mean_g (1 - exp(-lambda_g S_g(x))), S_g the group's normalized strict exceedance, in plain NumPy."""
    e = recipe.events()
    out = np.zeros(levels.size)
    groups = np.unique(e["ku_group"])
    for g in groups:
        rows = e["ku_group"] == g
        weights = e["weight"][rows]
        values = np.where(e["status"][rows] == EventStatus.ROUTE, e["basin_average_depth"][rows], -np.inf)
        survival = np.array([weights[values > x].sum() for x in levels]) / weights.sum()
        out += -np.expm1(-e["lambda_basin"][rows][0] * survival)
    return out / groups.size


@pytest.mark.parametrize("source", ["catalog", "rate"])
@pytest.mark.parametrize("name", ["two_storm", "forty_storm"])
def test_predictive_mixture_equals_the_full_uncertainty_mean_on_matched_draws(
        request: pytest.FixtureRequest, name: str, source: str) -> None:
    # Arrange
    bound: _Bound = request.getfixturevalue(name)
    groups = 4
    catalog_source = _occupied_years(bound) if name == "two_storm" else StormCatalogSource()
    knowledge = {"catalog_uncertainty": catalog_source} if source == "catalog" else {
        "rate_uncertainty": PoissonRateSource(LogNormal(math.log10(bound.catalog.operative_arrival_rate), 0.1))}
    design = UniformTranspositionDesign(2)
    full = bound.recipe(design, mode="FullUncertainty", realizations=groups, **knowledge)
    predictive = bound.recipe(design, mode="Predictive", knowledge_groups=groups, **knowledge)
    events = predictive.events()

    # Assert: the groups are the realizations' knowledge draws, bit for bit.
    lam_full = full.realizations["lambda_basin"]
    lam_groups = np.array([events["lambda_basin"][events["ku_group"] == g][0] for g in range(groups)])
    assert lam_groups.tobytes() == lam_full.tobytes()
    if source == "catalog":
        assert predictive.chains.equals(full.chains)
        assert np.unique(events["multiplicities_ref"][events["ku_group"] == 2]).tolist() == [2]
        full_masses = full.strata["mass"].reshape(groups, -1)
        for g in range(groups):
            rows = (events["ku_group"] == g)
            per_stratum = np.bincount(events["stratum_id"][rows], weights=events["weight"][rows], minlength=2) * groups
            np.testing.assert_allclose(per_stratum, full_masses[g], rtol=1e-14, atol=1e-15)
    if name == "two_storm" and source == "catalog":
        assert np.all(full.realizations["rate_scale"] == 1.0) and len(np.unique(lam_groups)) == 1
        assert len({tuple(full.chains.chain(g).tolist()) for g in range(groups)}) > 1

    # Act
    levels = np.quantile(events["basin_average_depth"], [0.1, 0.3, 0.5, 0.7, 0.9, 0.97])
    aeps = np.array([0.3, 0.1, 0.03, 0.01])
    measure = measures.StratifiedAnnual()
    mixture = assemble(_predictive_table(predictive), measure, levels=levels, aeps=aeps)
    matched, _ = _matched_full_table(predictive, groups)
    ensemble = assemble(matched, measure, levels=levels, aeps=aeps)

    # Assert: the identity, and an independent evaluation of the mean of conditional curves.
    expected = _independent_mixture(predictive, levels)
    np.testing.assert_allclose(mixture.aep_at_level[0], ensemble.aep_at_level[0], rtol=1e-13, atol=1e-16)
    np.testing.assert_allclose(mixture.aep_at_level[0], expected, rtol=1e-13, atol=1e-16)
    with pytest.raises(ValueError, match="ku_group"):
        assemble(_predictive_table(predictive, groups=False), measure, levels=levels, aeps=aeps)


def test_by_value_grouping_would_pool_distinct_replicates_of_equal_rate(two_storm: _Bound) -> None:
    # Arrange: every replicate's rate is the base rate, yet their catalogs differ.
    predictive = two_storm.recipe(UniformTranspositionDesign(2), mode="Predictive", knowledge_groups=4,
                                  catalog_uncertainty=_occupied_years(two_storm))
    events = predictive.events()
    levels = np.quantile(events["basin_average_depth"], [0.2, 0.5, 0.8])
    pooled = EventTable.from_arrays(events["basin_average_depth"], events["weight"], stratum_id=events["stratum_id"],
                                    channel=_channels(events["status"]), mode="Predictive",
                                    event_lambda=events["lambda_basin"], ku_group=np.zeros(events.rows, np.int32))

    # Act
    grouped = assemble(_predictive_table(predictive), measures.StratifiedAnnual(), levels=levels, aeps=[0.1])
    merged = assemble(pooled, measures.StratifiedAnnual(), levels=levels, aeps=[0.1])

    # Assert: one merged group annualizes the pooled survival, which is not the mean of conditional curves.
    np.testing.assert_allclose(grouped.aep_at_level[0], _independent_mixture(predictive, levels), rtol=1e-13)
    assert not np.allclose(merged.aep_at_level[0], grouped.aep_at_level[0], rtol=1e-6)


def test_catalog_variants_empty_strata_into_weightless_rows_and_round_trip(tmp_path, two_storm: _Bound) -> None:
    # Arrange
    full = two_storm.recipe(UniformTranspositionDesign(2), mode="FullUncertainty", realizations=6,
                            catalog_uncertainty=_occupied_years(two_storm))
    events = full.events()

    # Act
    write_recipe(tmp_path / "recipe", full)
    restored = read_recipe(tmp_path / "recipe")

    # Assert
    masses = full.strata["mass"].reshape(6, -1)
    empty = np.argwhere(masses == 0.0)
    assert empty.size, "the fixture no longer empties a stratum"
    for r, s in empty.tolist():
        rows = (events["realization_id"] == r) & (events["stratum_id"] == s)
        assert np.all(events["status"][rows] == EventStatus.ZERO_MASS) and np.all(events["weight"][rows] == 0.0)
    assert restored.fingerprint == full.fingerprint and restored.chains.equals(full.chains)
    assert [s.name for s in full.manifest.streams][-1] == "Catalog.Uncertainty"
    assert full.manifest.configuration["catalog_uncertainty"] == _occupied_years(two_storm).to_dict()
    for g in range(6):
        np.testing.assert_array_equal(np.bincount(full.chains.chain(g), minlength=2).sum(), 2)


def test_full_uncertainty_without_sources_is_unchanged(forty_storm: _Bound) -> None:
    # The null path: no knowledge source gives the generator's former recipe (its fingerprint covers every field).
    design = EnumeratedDepthDesign(2, 0.4, 0.4)
    first = forty_storm.recipe(design, mode="FullUncertainty", realizations=3)
    assert "catalog_uncertainty" not in first.manifest.configuration and first.chains.rows == 0
    assert np.all(first.realizations["multiplicities_ref"] == -1)


def test_knowledge_refusals(two_storm: _Bound) -> None:
    design = UniformTranspositionDesign(2)
    catalog = {"catalog_uncertainty": StormCatalogSource()}
    rate = {"rate_uncertainty": PoissonRateSource(LogNormal(0.0, 0.1))}
    cases = [
        (dict(mode="Predictive", knowledge_groups=4, refuse_predictive_knowledge=True, **catalog), SST_MODE),
        (dict(mode="Predictive", **catalog), SST_KNOWLEDGE),
        (dict(mode="PointEstimate", **catalog), SST_KNOWLEDGE),
        (dict(mode="FullUncertainty", realizations=2, **catalog, **rate), SST_KNOWLEDGE),
        (dict(mode="FullUncertainty", realizations=2, knowledge_groups=2, **rate), SST_KNOWLEDGE),
        (dict(mode="Predictive", knowledge_groups=5, **rate), "ku-groups"),
    ]
    for changes, code in cases:
        with pytest.raises((RecipeValidationError, KnowledgeError)) as error:
            two_storm.recipe(design, **changes)
        assert error.value.code == code, changes


def test_chain_table_of_draws_without_a_catalog_is_empty() -> None:
    assert chain_table(draw_knowledge(KnowledgeConfig(), 2, 1)).rows == 0


def test_fixed_areal_factor_and_seasonality_fill_the_draws_without_a_source() -> None:
    # Arrange
    from stochastics.knowledge import KnowledgeConfig, draw_knowledge

    weights = [1.0, 1.0, 2.0, 3.0, 3.0, 2.0, 2.0, 2.0, 1.0, 1.0, 1.0, 1.0]

    # Act
    draws = draw_knowledge(KnowledgeConfig(fixed_areal_factor=0.88, fixed_seasonality=weights), 3, 5)
    default = draw_knowledge(KnowledgeConfig(), 3, 5)

    # Assert: the run's fixed values; the defaults keep 1 and zeros.
    assert draws.areal_factor.tolist() == [0.88] * 3
    assert draws.seasonality.tolist() == [[w / 20.0 for w in weights]] * 3
    assert default.areal_factor.tolist() == [1.0] * 3 and not default.seasonality.any()


def test_basin_arrival_rate_and_the_storm_transposition_config(forty_storm: _Bound) -> None:
    # Arrange
    from stochastics.knowledge import KnowledgeConfig, basin_arrival_rate

    catalog = forty_storm.catalog
    expected = 0.375 * float(catalog.operative_arrival_rate)

    # Act
    rate = basin_arrival_rate(catalog, 0.375)
    config = KnowledgeConfig.storm_transposition(catalog, 0.375, catalog_uncertainty=StormCatalogSource())

    # Assert: the generator's annualizing rate p * lambda, bit for bit, and the draws of an explicit config.
    assert rate == expected
    assert config.lambda_basin == expected and config.basin_hit_probability == 0.375
    assert config.catalog is catalog and isinstance(config.catalog_uncertainty, StormCatalogSource)
    explicit = KnowledgeConfig(catalog_uncertainty=StormCatalogSource(), catalog=catalog, lambda_basin=expected,
                               basin_hit_probability=0.375)
    assert (draw_knowledge(config, 3, 11).lambda_basin.tobytes()
            == draw_knowledge(explicit, 3, 11).lambda_basin.tobytes())
    for probability in (0.0, 1.5, math.nan, True):
        with pytest.raises((ValueError, TypeError), match="basin_hit_probability"):
            basin_arrival_rate(catalog, probability)
    with pytest.raises(TypeError, match="catalog"):
        basin_arrival_rate(object(), 0.5)


def test_predictive_columns_refuse_a_group_outside_int32_before_casting() -> None:
    # Arrange: 2**32 + 1 wraps to 1 in int32.
    draws = draw_knowledge(KnowledgeConfig(curve_weights=np.array([0.5, 0.5])), 3, 1)

    # Act / Assert
    with pytest.raises(KnowledgeError) as error:
        predictive_columns(draws, np.array([2**32 + 1, 0], dtype=np.int64))
    assert error.value.code == "ku-groups"
    with pytest.raises(KnowledgeError):
        predictive_columns(draws, np.array([1.5]))


def test_the_catalog_bootstrap_carries_the_year_count_variance_into_the_rate() -> None:
    # Twenty storms, one in every other year, over a 40-year record: resampling the forty observed years (the
    # twenty empty ones included) gives a storm count of standard deviation sqrt(40 / 4) = 3.16, so the replicate
    # rate scale (count / 20) has standard deviation about 0.158. Resampling only the occupied years gave 0.
    from datetime import datetime

    from stochastics.catalog.catalog import StormCatalog
    from stochastics.catalog.storm import CatalogStorm
    from stochastics.geometry import Grid

    grid = Grid(0.0, 0.0, 1.0, 1.0, rows=1, columns=2, crs="T")
    storms = [CatalogStorm(np.array([[[1, 2]]], dtype=np.float32), 0, 0, 1.0, datetime(1980 + 2 * i, 6, 1), 0, 1,
                           3.0, 40.0) for i in range(20)]
    catalog = StormCatalog(grid, storms, 40.0, 1.0, 1.0)
    config = KnowledgeConfig.storm_transposition(catalog, catalog_uncertainty=StormCatalogSource())
    draws = draw_knowledge(config, 1000, 12345)
    assert 0.14 < float(draws.rate_scale.std()) < 0.18
    assert abs(float(draws.rate_scale.mean()) - 1.0) < 0.02


@pytest.mark.parametrize("design", [UniformTranspositionDesign(2), EnumeratedDepthDesign(2, 0.4, 0.4)],
                         ids=["uniform", "enumerated"])
def test_a_sparse_catalog_carries_zero_rate_replicates_end_to_end(two_storm: _Bound, design: object) -> None:
    # Two storm years in a 40-year record: a complete-year replicate draws no storm-bearing year with probability
    # (38/40)^40 = 0.13. Such a replicate is a realization of rate 0: no events (every row weightless) and AEP 0 at
    # every level, carried through the knowledge draws, the designs, the recipe and assembly.
    source = StormCatalogSource(range(1990, 2030))
    realizations = 40
    full = two_storm.recipe(design, mode="FullUncertainty", realizations=realizations, catalog_uncertainty=source)
    scale = full.realizations["rate_scale"]
    zero = np.flatnonzero(scale == 0.0)
    assert 1 <= zero.size < realizations, "the fixture no longer draws a zero-rate replicate"
    assert np.all(full.realizations["lambda_basin"][zero] == 0.0)
    events = full.events()
    masses = full.strata["mass"].reshape(realizations, -1)
    for r in zero.tolist():
        rows = events["realization_id"] == r
        assert np.all(events["weight"][rows] == 0.0)
        assert np.all(events["status"][rows] == EventStatus.ZERO_MASS)
        assert masses[r].tolist() == [0.0, 0.0]
    table = EventTable.from_arrays(events["basin_average_depth"], events["weight"], stratum_id=events["stratum_id"],
                                   channel=_channels(events["status"]), realization_id=events["realization_id"],
                                   event_index=np.arange(events.rows), mode="FullUncertainty",
                                   realization_lambda=full.realizations["lambda_basin"])
    levels = np.quantile(events["basin_average_depth"], [0.2, 0.5, 0.8])
    result = assemble(table, measures.StratifiedAnnual(), levels=levels, aeps=[0.1])
    curves = result.realizations[0]
    for r in zero.tolist():
        assert curves[r].aep_at_level.tolist() == [0.0] * levels.size
    assert any(curves[r].aep_at_level[0] > 0.0 for r in range(realizations) if scale[r] > 0.0)
    # The ensemble mean counts the zero-rate realizations as realizations of AEP 0.
    mean = np.mean([curves[r].aep_at_level for r in range(realizations)], axis=0)
    np.testing.assert_allclose(result.aep_at_level[0], mean, rtol=1e-12)


def test_a_predictive_pass_counts_its_zero_rate_groups_as_groups_of_aep_zero(two_storm: _Bound) -> None:
    # The Predictive form of the sparse catalog: a zero-rate knowledge group carries no events and its conditional
    # curve is 0, so the mixture is the mean over every group, the zero-rate ones included.
    groups = 40
    predictive = two_storm.recipe(UniformTranspositionDesign(2), mode="Predictive", knowledge_groups=groups,
                                  events_per_stratum=groups, catalog_uncertainty=StormCatalogSource(range(1990, 2030)))
    e = predictive.events()
    rates = np.array([e["lambda_basin"][e["ku_group"] == g][0] for g in range(groups)])
    assert 1 <= int(np.count_nonzero(rates == 0.0)) < groups, "the fixture no longer draws a zero-rate group"
    levels = np.quantile(e["basin_average_depth"], [0.2, 0.5, 0.8])
    mixture = assemble(_predictive_table(predictive), measures.StratifiedAnnual(), levels=levels, aeps=[0.1])
    expected = np.zeros(levels.size)
    for g in np.flatnonzero(rates > 0.0).tolist():
        rows = e["ku_group"] == g
        weights = e["weight"][rows]
        values = np.where(e["status"][rows] == EventStatus.ROUTE, e["basin_average_depth"][rows], -np.inf)
        expected += -np.expm1(-rates[g] * np.array([weights[values > x].sum() for x in levels]) / weights.sum())
    np.testing.assert_allclose(mixture.aep_at_level[0], expected / groups, rtol=1e-13, atol=1e-16)
