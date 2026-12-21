"""The year-block bootstrap by reweighting: the complete-year bootstrap's draws and curves, the weight images."""

from __future__ import annotations

import math

import numpy as np
import pytest

from stochastics.postprocess import measures
from stochastics.postprocess.table import CatalogYears, EventTable
from stochastics.postprocess.uncertainty import bootstrap, enforce
from stochastics.random import MersenneTwister


def _pair_table(curve) -> tuple[EventTable, CatalogYears]:
    """The exact curve's storm-placement pairs as an event table, with its complete-year universe."""
    depth_table = curve.depth_table
    table = EventTable.from_arrays(depth_table.depths, depth_table.nominal_probabilities,
                                   storm_id=depth_table.storm_indices, lambda_basin=curve.arrival_rate)
    catalog = depth_table.catalog
    return table, CatalogYears.from_storm_years(curve.history.complete_years,
                                                [s.storm_date.year for s in catalog.storms])


def test_draws_are_the_complete_year_bootstrap_stream() -> None:
    expected = MersenneTwister(97531)
    draws = bootstrap.draw_years(97531, 3, 5)
    assert draws.ravel().tolist() == [expected.next_int(5) for _ in range(15)]


def test_zero_occurrence_replicates_are_kept() -> None:
    # Storms only in the first of three years: replicates that never draw it read zero everywhere.
    table = EventTable.from_arrays([5.0, 7.0], [0.5, 0.5], storm_id=[0, 1], lambda_basin=2.0)
    years = CatalogYears.from_storm_years([2000, 2001, 2002], [2000, 2000])
    result = bootstrap.year_block_bootstrap(table, measures.EnumeratedPairs(), years, levels=[1.0], aeps=[0.5, 0.01],
                                            seed=11, n_replicates=40)
    empty = result.multiplicities[:, 0] == 0
    assert empty.any() and (~empty).any()
    assert bool(np.all(result.rates[empty] == 0.0)) and bool(np.all(result.level_at_aep[empty] == 0.0))
    assert bool(np.all(result.support_failure_fraction >= empty.mean()))
    assert bool(np.all(result.lower <= result.upper))


def test_the_bands_and_means_cross_in_one_column_call_bitwise_the_per_node_calls() -> None:
    # Arrange: a world with ties and zero-occurrence replicates on a 30-node AEP grid
    from pynumerics.statistics import mean, percentile

    rng = np.random.default_rng(3)
    table = EventTable.from_arrays(rng.gamma(2.0, 3.0, 60), np.full(60, 1 / 60), storm_id=np.arange(60) % 12,
                                   lambda_basin=3.0)
    years = CatalogYears.from_storm_years(list(range(2000, 2010)), [2000 + (s % 7) for s in range(12)])
    aeps = np.geomspace(0.9, 1e-3, 30)
    # Act
    result = bootstrap.year_block_bootstrap(table, measures.EnumeratedPairs(), years, levels=[1.0, 4.0, 9.0],
                                            aeps=aeps, seed=29, n_replicates=200, level=0.8)
    # Assert: each node is the per-node Numerics call, bit for bit
    rows, tail = result.level_at_aep, (1.0 - 0.8) / 2.0
    assert result.lower.tolist() == [percentile(rows[:, j], tail) for j in range(aeps.size)]
    assert result.upper.tolist() == [percentile(rows[:, j], 1.0 - tail) for j in range(aeps.size)]
    assert result.mean_level.tolist() == [mean(rows[:, j]) for j in range(aeps.size)]
    assert result.mean_aep.tolist() == [mean(result.aep_at_level[:, j]) for j in range(3)]


def test_the_column_bands_keep_the_per_node_calls_for_a_non_finite_entry() -> None:
    # A NaN entry is sorted in by the per-node calls; the column form would exclude it, so it is not used.
    from pynumerics.statistics import mean, percentile

    rows = np.array([[1.0, 2.0], [np.nan, 5.0], [3.0, 4.0]])
    lower, upper = bootstrap._column_bands(rows, 0.1)
    expected = [percentile(rows[:, 0], 0.1), percentile(rows[:, 1], 0.1)]
    assert np.array_equal(lower, expected, equal_nan=True)
    assert np.array_equal(upper, [percentile(rows[:, 0], 0.9), percentile(rows[:, 1], 0.9)], equal_nan=True)
    assert np.array_equal(bootstrap._column_means(rows), [mean(rows[:, 0]), mean(rows[:, 1])], equal_nan=True)


def test_annual_maximum_replicates_weigh_years_by_their_events_multiplicities() -> None:
    # Five synthetic years, each holding one catalog storm's response; the replicate year weight is the storm's
    # catalog-year multiplicity.
    table = EventTable.from_arrays([1.0, 2.0, 3.0, 4.0, 5.0], [1.0] * 5, year_id=[0, 1, 2, 3, 4], synthetic_years=5,
                                   storm_id=[0, 1, 2, 3, 4], weight_scope="annual-maximum")
    years = CatalogYears.from_storm_years([2000, 2001, 2002, 2003, 2004], [2000, 2001, 2002, 2003, 2004])
    result = bootstrap.year_block_bootstrap(table, measures.AnnualMaximum(), years, levels=[2.5], aeps=[0.5],
                                            seed=5, n_replicates=8)
    for b in range(8):
        m = result.multiplicities[b]
        assert result.aep_at_level[b, 0] == pytest.approx(m[2:].sum() / m.sum(), rel=1e-15)


def test_poisson_event_replicates_carry_the_count_likelihood_ratio() -> None:
    # Identity multiplicities change nothing; a doubled year doubles its events' weight and moves the rate.
    table = EventTable.from_arrays([1.0, 2.0, 3.0], [1.0] * 3, log_weight=[0.0, 0.0, 0.0], year_id=[0, 1, 2],
                                   synthetic_years=4, storm_id=[0, 1, 2], lambda_basin=1.0)
    years = CatalogYears.from_storm_years([2000, 2001, 2002], [2000, 2001, 2002])
    from stochastics.postprocess.uncertainty._replicates import ReplicateContext, replicate_read
    context = ReplicateContext.build(table, measures.PoissonEvents(), years, 0)
    identity = replicate_read(context, np.array([1, 1, 1]), 3, np.array([0.5, 2.5]), np.array([0.5]))
    np.testing.assert_allclose(identity[0], [3 / 4, 1 / 4], rtol=1e-15)
    assert identity[2] == 1.0
    doubled = replicate_read(context, np.array([2, 0, 1]), 3, np.array([0.5, 2.5]), np.array([0.5]))
    assert doubled[2] == 1.0
    # Year 1's event is dropped (weight 0); year 0's event doubles.
    weights = np.array([2.0, 0.0, 1.0, 1.0])
    assert doubled[0][0] == pytest.approx((weights[0] + weights[2]) / weights.sum(), rel=1e-15)


def test_enforcement_is_a_running_maximum_capped_at_the_ceiling() -> None:
    lower, upper = enforce.enforce_limits([0.01, 0.1, 0.5], [2.0, 0.8, 1.0], [3.0, 1.9, 2.0], ceiling=2.5)
    assert lower.tolist() == [2.0, 1.0, 1.0] and upper.tolist() == [2.5, 2.0, 2.0]
    lo, hi = enforce.enforce_limits([0.5, 0.1], [math.nan, 1.0], [math.nan, 2.0])
    assert math.isnan(lo[0]) and hi[1] == 2.0


def test_bootstrap_refuses_bad_arguments() -> None:
    table = EventTable.from_arrays([5.0], [1.0], storm_id=[0], lambda_basin=1.0)
    years = CatalogYears.from_storm_years([2000], [2000])
    with pytest.raises(ValueError):
        bootstrap.year_block_bootstrap(table, measures.EnumeratedPairs(), years, levels=[1.0], aeps=[0.5], seed=1,
                                       rate_policy="other")
    with pytest.raises(ValueError):
        bootstrap.year_block_bootstrap(EventTable.from_arrays([5.0], [1.0], storm_id=[0]), measures.EnumeratedPairs(),
                                       years, levels=[1.0], aeps=[0.5], seed=1)
    with pytest.raises(ValueError):
        bootstrap.draw_years(2 ** 31, 1, 1)


def _guide_pairs() -> tuple[EventTable, CatalogYears]:
    """The post-processor guide's six storm-placement pairs over four complete years."""
    depths = np.array([0.0, 1.0, 2.0, 3.0, 5.0, 8.0])
    masses = np.array([0.3, 0.2, 0.2, 0.15, 0.1, 0.05])
    table = EventTable.from_arrays(depths, masses, storm_id=np.arange(6), lambda_basin=2.0)
    return table, CatalogYears.from_storm_years([2000, 2001, 2002, 2003], [2000, 2000, 2001, 2002, 2003, 2003])


def _result_sha256(result: bootstrap.BootstrapResult) -> str:
    """The SHA-256 of a bootstrap's draws, replicate reads and bands, as little-endian bytes."""
    import hashlib  # noqa: PLC0415
    digest = hashlib.sha256()
    for array, dtype in ((result.draws, "<i8"), (result.aep_at_level, "<f8"), (result.level_at_aep, "<f8"),
                         (result.lower, "<f8"), (result.upper, "<f8"), (result.lower_enforced, "<f8"),
                         (result.upper_enforced, "<f8"), (result.support_failure_fraction, "<f8")):
        digest.update(np.ascontiguousarray(array, dtype=dtype).tobytes())
    return digest.hexdigest()


def test_an_explicit_seed_keeps_the_pinned_draws_bands_and_provenance() -> None:
    # Pinned on the implementation before the master-seed derivation existed: an explicit seed is unchanged.
    table, years = _guide_pairs()
    result = bootstrap.year_block_bootstrap(table, measures.EnumeratedPairs(), years, levels=[1.0, 3.0],
                                            aeps=[0.5, 0.1], seed=17, n_replicates=200)
    assert _result_sha256(result) == "7d9032204272361a313baaf1409429121fdc661d86ddb3607dbe3b21f8967c48"
    assert result.provenance["seed"] == 17
    assert "master_seed" not in result.provenance and "seed_stream" not in result.provenance
    assert result.provenance["seeds_sha256"] == "365db246bed428501a5ab1ea9a0288f04f9fff6aadf981172e1dd6115fc180c4"


@pytest.mark.parametrize("master_seed", [12345, 0, -1, 2 ** 40 + 7])
def test_a_master_seed_derives_the_seed_under_postprocess_bootstrap(master_seed: int) -> None:
    # The derived seed is derive_seed(master_seed, "postprocess:bootstrap") exactly, and the draws are the ones an
    # explicit seed of that value gives.
    from stochastics.random import derive_seed  # noqa: PLC0415
    table, years = _guide_pairs()
    expected_seed = derive_seed(master_seed, "postprocess:bootstrap")
    derived = bootstrap.year_block_bootstrap(table, measures.EnumeratedPairs(), years, levels=[1.0, 3.0],
                                             aeps=[0.5, 0.1], master_seed=master_seed, n_replicates=50)
    explicit = bootstrap.year_block_bootstrap(table, measures.EnumeratedPairs(), years, levels=[1.0, 3.0],
                                              aeps=[0.5, 0.1], seed=expected_seed, n_replicates=50)
    assert bootstrap.BOOTSTRAP_STREAM == "postprocess:bootstrap"
    assert bootstrap.bootstrap_seed(master_seed=master_seed)[0] == expected_seed
    assert _result_sha256(derived) == _result_sha256(explicit)
    assert derived.provenance["seed"] == expected_seed
    assert derived.provenance["master_seed"] == master_seed
    assert derived.provenance["seed_stream"] == "postprocess:bootstrap"


def test_the_seed_arguments_are_refused_together_absent_or_mistyped() -> None:
    table, years = _guide_pairs()
    common = {"levels": [1.0], "aeps": [0.5], "n_replicates": 4}
    with pytest.raises(ValueError, match="seed.*master_seed.*both"):
        bootstrap.year_block_bootstrap(table, measures.EnumeratedPairs(), years, seed=1, master_seed=2, **common)
    with pytest.raises(ValueError, match="seed.*master_seed.*neither"):
        bootstrap.year_block_bootstrap(table, measures.EnumeratedPairs(), years, **common)
    with pytest.raises(ValueError, match="32-bit"):
        bootstrap.year_block_bootstrap(table, measures.EnumeratedPairs(), years, seed=2 ** 31, **common)
    with pytest.raises(TypeError, match="master_seed"):
        bootstrap.year_block_bootstrap(table, measures.EnumeratedPairs(), years, master_seed=1.5, **common)
    with pytest.raises(TypeError, match="seed"):
        bootstrap.year_block_bootstrap(table, measures.EnumeratedPairs(), years, seed=True, **common)


def test_the_bootstrap_stream_is_a_drawn_forcing_row_of_the_registry() -> None:
    from stochastics.streams import resolve  # noqa: PLC0415
    spec = resolve("postprocess:bootstrap")
    assert (spec.pattern, spec.table, spec.status) == ("postprocess:bootstrap", "forcing", "normative")
    assert "year_block_bootstrap" in spec.consumer and "not drawn" not in spec.drawn_when


def test_the_results_metadata_records_the_seed_derivation() -> None:
    from stochastics.postprocess import assemble as assemble_module  # noqa: PLC0415
    from stochastics.postprocess import results  # noqa: PLC0415
    table, years = _guide_pairs()
    curve = assemble_module.assemble(table, measures.EnumeratedPairs(), levels=[1.0], aeps=[0.5, 0.1])
    derived = bootstrap.year_block_bootstrap(table, measures.EnumeratedPairs(), years, levels=[1.0],
                                             aeps=[0.5, 0.1], master_seed=2026, n_replicates=10)
    metadata = results.metadata_for(curve, table, uncertainty=derived)
    assert metadata["uncertainty_method"] == "year-block-bootstrap"
    assert (metadata["seed"], metadata["master_seed"], metadata["seed_stream"]) == (
        derived.provenance["seed"], 2026, "postprocess:bootstrap")
    explicit = bootstrap.year_block_bootstrap(table, measures.EnumeratedPairs(), years, levels=[1.0],
                                              aeps=[0.5, 0.1], seed=17, n_replicates=10)
    metadata = results.metadata_for(curve, table, uncertainty=explicit)
    assert metadata["seed"] == 17 and "master_seed" not in metadata and "seed_stream" not in metadata


def _poisson_world(rate: float, mark_law: np.ndarray, years: int, seed: int) -> EventTable:
    """Poisson synthetic years of storms drawn uniformly, each carrying log(nominal / proposal)."""
    rng = np.random.default_rng(seed)
    counts = rng.poisson(rate, years)
    storms = rng.integers(0, mark_law.size, int(counts.sum()))
    proposal = 1.0 / mark_law.size
    return EventTable.from_arrays(storms + 1.0, np.full(storms.size, 1.0), log_weight=np.log(mark_law[storms] / proposal),
                                  year_id=np.repeat(np.arange(years), counts), synthetic_years=years, storm_id=storms,
                                  lambda_basin=rate)


@pytest.mark.parametrize("multiplicities", [[1, 1, 1], [2, 0, 1], [0, 1, 2]])
def test_poisson_event_replicates_normalize_by_the_nominal_mark_law(multiplicities: list[int]) -> None:
    # Storms 0, 1, 2 (values 1, 2, 3) in years 2000-2002 with the non-uniform nominal mark law (0.6, 0.3, 0.1).
    # The replicate's mark law is m p / sum(m p); its exact annual curve is 1 - exp(-lambda_b S_b(x)).
    from stochastics.postprocess.uncertainty._replicates import ReplicateContext, replicate_read

    law = np.array([0.6, 0.3, 0.1])
    table = _poisson_world(1.0, law, 40000, 29)
    years = CatalogYears.from_storm_years([2000, 2001, 2002], [2000, 2001, 2002], storm_weights=law)
    context = ReplicateContext.build(table, measures.PoissonEvents(), years, 0)
    m = np.array(multiplicities)
    levels = np.array([0.5, 1.5, 2.5])
    aep, _, rate, _ = replicate_read(context, m, 3, levels, np.array([0.5]))
    replicate_law = m * law / np.dot(m, law)
    brute = np.array([1.0 - math.exp(-rate * replicate_law[np.arange(3) + 1.0 > x].sum()) for x in levels])
    np.testing.assert_allclose(aep, brute, atol=0.01)


def test_catalog_years_refuse_bad_storm_weights() -> None:
    with pytest.raises(ValueError, match="storm_weights"):
        CatalogYears.from_storm_years([2000], [2000, 2000], storm_weights=[1.0])
    with pytest.raises(ValueError, match="storm_weights"):
        CatalogYears.from_storm_years([2000], [2000], storm_weights=[-1.0])


def test_replicate_year_maxima_include_events_as_assembly_does() -> None:
    # A routed event of zero weight enters its year's maximum in assembly; the identity replicate agrees.
    from stochastics.postprocess.assemble import assemble
    from stochastics.postprocess.uncertainty._replicates import ReplicateContext, replicate_read

    table = EventTable.from_arrays([9.0, 1.0, 2.0, 3.0], [0.0, 1.0, 1.0, 1.0], year_id=[0, 1, 2, 3], synthetic_years=4,
                                   storm_id=[0, 1, 2, 3], log_weight=np.zeros(4), weight_scope="annual-maximum")
    years = CatalogYears.from_storm_years([2000, 2001, 2002, 2003], [2000, 2001, 2002, 2003])
    assembled = assemble(table, measures.AnnualMaximum(), levels=[5.0], aeps=[0.5])
    context = ReplicateContext.build(table, measures.AnnualMaximum(), years, 0)
    identity = replicate_read(context, np.ones(4, dtype=np.int64), 4, np.array([5.0]), np.array([0.5]))
    assert identity[0][0] == assembled.aep_at_level[0, 0] == 0.25


def test_replicate_year_maxima_keep_negative_responses() -> None:
    from stochastics.postprocess.uncertainty._replicates import ReplicateContext, replicate_read

    table = EventTable.from_arrays([-3.0, -1.0, -2.0], [1.0] * 3, year_id=[0, 1, 2], synthetic_years=3,
                                   storm_id=[0, 1, 2], weight_scope="annual-maximum")
    years = CatalogYears.from_storm_years([2000, 2001, 2002], [2000, 2001, 2002])
    context = ReplicateContext.build(table, measures.AnnualMaximum(), years, 0)
    identity = replicate_read(context, np.ones(3, dtype=np.int64), 3, np.array([-2.5, -1.5]), np.array([0.5]))
    np.testing.assert_allclose(identity[0], [2 / 3, 1 / 3], rtol=1e-15)


def test_replicate_year_maxima_read_non_routed_events_and_empty_years_below_every_level() -> None:
    # A skipped event never raises its year's maximum and an empty year exceeds no level: replicates agree with
    # assembly at negative levels.
    from stochastics.postprocess.assemble import assemble
    from stochastics.postprocess.table import CHANNEL_SKIPPED_MASS
    from stochastics.postprocess.uncertainty._replicates import ReplicateContext, replicate_read

    channel = np.array([0, CHANNEL_SKIPPED_MASS, 0, 0])
    table = EventTable.from_arrays([-3.0, 0.0, -1.0, -2.0], [1.0] * 4, channel=channel, year_id=[0, 0, 1, 2],
                                   synthetic_years=4, storm_id=[0, 0, 1, 2], weight_scope="annual-maximum")
    years = CatalogYears.from_storm_years([2000, 2001, 2002], [2000, 2000, 2001, 2002])
    levels = np.array([-3.5, -2.5, -0.5])
    assembled = assemble(table, measures.AnnualMaximum(), levels=levels, aeps=[0.5])
    np.testing.assert_allclose(assembled.aep_at_level[0], [3 / 4, 2 / 4, 0.0], rtol=1e-15)
    context = ReplicateContext.build(table, measures.AnnualMaximum(), years, 0)
    identity = replicate_read(context, np.ones(3, dtype=np.int64), 3, levels, np.array([0.5]))
    np.testing.assert_allclose(identity[0], [3 / 4, 2 / 4, 0.0], rtol=1e-15)
