"""Realization ensembles: weighted percentiles, the expected curve, the predictive mixture and determinism."""

from __future__ import annotations

import math

import numpy as np
import pytest
from pynumerics.bootstrap import UncertaintyAnalysisResults
from pynumerics.statistics import percentile

from stochastics.postprocess import errors, measures
from stochastics.postprocess.assemble import assemble
from stochastics.postprocess.table import CHANNEL_NONE, CHANNEL_ROUTED, EventTable
from stochastics.postprocess.uncertainty import ensemble
from stochastics.results import _percentile_rows, _ensemble_mean


def _full_table(realizations: int = 6, events: int = 40, seed: int = 2) -> EventTable:
    """A full-uncertainty table: two strata per realization, realization-dependent responses."""
    rng = np.random.default_rng(seed)
    n = realizations * events
    r = np.repeat(np.arange(realizations), events)
    strata = np.tile(np.repeat([0, 1], events // 2), realizations)
    weights = np.where(strata == 0, 0.8, 0.2) / (events // 2)
    values = rng.gamma(2.0, 10.0 + 2.0 * r, n)
    return EventTable.from_arrays(values, weights, stratum_id=strata, realization_id=r, mode="FullUncertainty")


def test_weighted_percentiles_equal_type_seven_at_unit_weights_to_rounding() -> None:
    # Numerics' weighted positions A(i)/(A(i)+B(i)) equal Type 7's (n-1)k at unit weights in exact arithmetic;
    # the two interpolation fractions round differently, so the agreement is to a few ulps, and an unweighted
    # ensemble keeps the Type-7 routine.
    curves = np.random.default_rng(4).normal(100.0, 15.0, (12, 7))
    plain = ensemble.summarize_curves(np.zeros((12, 1)), curves)
    weighted = ensemble.summarize_curves(np.zeros((12, 1)), curves, weights=np.ones(12))
    for name in ensemble.BAND_PERCENTILES:
        np.testing.assert_allclose(plain[name], weighted[name], rtol=1e-14)


def test_unweighted_bands_are_the_per_node_numerics_percentiles_bit_for_bit() -> None:
    # One ColumnPercentiles call gathers each node's finite members in realization order and applies
    # Statistics.Percentile to them, so every band equals the per-node call over the finite members.
    from pynumerics.statistics import percentile

    levels = np.random.default_rng(11).normal(100.0, 15.0, (40, 9))
    levels[3, 2], levels[7, 2], levels[5, 4] = np.nan, np.inf, -np.inf
    levels[:, 6] = np.nan
    levels[:, 8] = [0.0, -0.0] * 20
    summary = ensemble.summarize_curves(np.zeros((40, 1)), levels, percentiles=[0.01, 0.999])
    for name, k in list(ensemble.BAND_PERCENTILES.items()) + [("percentile_0.01", 0.01), ("percentile_0.999", 0.999)]:
        expected = [percentile(c[np.isfinite(c)], k) if np.isfinite(c).any() else np.nan for c in levels.T]
        np.testing.assert_array_equal(summary[name].view(np.int64)[np.isfinite(expected)],
                                      np.asarray(expected).view(np.int64)[np.isfinite(expected)])
        assert np.isnan(summary[name][6])
    assert summary["nonfinite_levels"].tolist() == [0, 0, 2, 0, 1, 0, 40, 0, 0]


def test_weighted_percentiles_follow_the_weights() -> None:
    curves = np.array([[1.0], [2.0], [3.0], [100.0]])
    weighted = ensemble.summarize_curves(np.zeros((4, 1)), curves, weights=[1.0, 1.0, 1.0, 0.0])
    assert weighted["p95"][0] < 100.0
    assert weighted["p50"][0] == percentile([1.0, 2.0, 3.0, 100.0], 0.5, [1.0, 1.0, 1.0, 0.0], True)


def test_full_uncertainty_assembly_summaries_and_flags() -> None:
    table = _full_table()
    aeps = np.array([0.5, 0.1, 0.01, 0.001])
    result = assemble(table, measures.StratifiedAnnual(), levels=np.linspace(1.0, 150.0, 12), aeps=aeps)
    curves = result.realizations[0]
    np.testing.assert_array_equal(result.aep_at_level[0], _ensemble_mean([c.aep_at_level for c in curves]))
    np.testing.assert_array_equal(result.summaries["mean_of_levels"][0],
                                  _ensemble_mean([c.level_at_aep for c in curves]))
    assert result.provenance["level_value_definition"] == "expected-probability"
    assert bool(np.all(np.isnan(result.standard_error)))
    np.testing.assert_array_equal(result.level_at_aep[0], result.summaries["expected"][0])
    assert bool(np.all(np.diff(result.level_at_aep[0]) >= 0.0))
    assert result.realization_count == 6


def test_expected_curve_is_uncertainty_analysis_results_on_the_survival_members() -> None:
    table = _full_table()
    aeps = np.array([0.4, 0.05, 0.002])
    result = assemble(table, measures.StratifiedAnnual(), levels=[10.0], aeps=aeps)
    members = [ensemble.realization_distribution(c) for c in result.realizations[0]]
    direct = UncertaintyAnalysisResults().process_mean_curve(members, 1.0 - aeps, 0.001, 1.0 - 1e-9)
    np.testing.assert_array_equal(result.summaries["expected"][0], direct)


def test_band_percentiles_agree_with_uncertainty_analysis_results() -> None:
    # The bands read the members' levels at the AEP itself; UncertaintyAnalysisResults reads the same members at
    # 1 - AEP, which differs only by the 1 - (1 - a) rounding.
    table = _full_table()
    aeps = np.array([0.5, 0.1, 0.01])
    result = assemble(table, measures.StratifiedAnnual(), levels=[10.0], aeps=aeps)
    members = [ensemble.realization_distribution(c) for c in result.realizations[0]]
    band = UncertaintyAnalysisResults().process_confidence_intervals(members, 1.0 - aeps, 0.1)
    np.testing.assert_allclose(band[:, 0], result.summaries["p05"][0], rtol=1e-9)
    np.testing.assert_allclose(band[:, 1], result.summaries["p95"][0], rtol=1e-9)


def test_a_realization_without_support_is_excluded_and_counted() -> None:
    table = _full_table(realizations=4)
    values = table.values.copy()
    values[table.realization_rows(2), 0] = math.nan  # no routed outcome: NaN levels
    single = EventTable.from_arrays(values, table.weight, stratum_id=table.stratum_id,
                                    realization_id=table.realization_id, mode="FullUncertainty")
    result = assemble(single, measures.StratifiedAnnual(), levels=[10.0], aeps=[0.5, 0.05])
    np.testing.assert_array_equal(result.summaries["nonfinite_levels"][0], [1, 1])
    np.testing.assert_allclose(result.summaries["support_failure_fraction"][0], [0.25, 0.25])
    assert bool(np.all(result.flags[0] & errors.FLAG_SUPPORT_FAILURE))
    assert bool(np.all(np.isfinite(result.summaries["p05"][0])))


def test_results_summaries_exclude_non_finite_members() -> None:
    curves = [np.array([1.0, 2.0]), np.array([np.nan, 4.0]), np.array([3.0, np.nan])]
    np.testing.assert_array_equal(_ensemble_mean(curves), [2.0, 3.0])
    rows = _percentile_rows(curves)
    assert rows[2].tolist() == [2.0, 3.0]
    assert np.isnan(_ensemble_mean([np.array([np.nan])])[0])


def test_predictive_mixture_averages_conditional_annual_curves() -> None:
    values = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
    weights = np.full(6, 1.0 / 6.0)
    rates = np.array([2.0, 2.0, 2.0, 5.0, 5.0, 5.0])
    table = EventTable.from_arrays(values, weights, mode="Predictive", event_lambda=rates, ku_group=[0, 0, 0, 1, 1, 1])
    result = assemble(table, measures.StratifiedAnnual(), levels=[2.5, 4.5], aeps=[0.9, 0.5])
    low = measures.annualize([1.0 / 3.0, 0.0], 2.0)
    high = measures.annualize([1.0, 2.0 / 3.0], 5.0)
    np.testing.assert_allclose(result.aep_at_level[0], 0.5 * low + 0.5 * high, rtol=1e-15)
    assert bool(np.all(np.isfinite(result.level_at_aep[0])))
    # The explicit groups are the former by-value groups of this fixture, so the curves are bit-identical.
    by_value = np.unique(rates, return_inverse=True)[1].ravel()
    again = assemble(EventTable.from_arrays(values, weights, mode="Predictive", event_lambda=rates, ku_group=by_value),
                     measures.StratifiedAnnual(), levels=[2.5, 4.5], aeps=[0.9, 0.5])
    assert result.aep_at_level.tobytes() == again.aep_at_level.tobytes()
    assert result.level_at_aep.tobytes() == again.level_at_aep.tobytes()


def test_predictive_mixture_with_one_rate_is_the_linked_curve() -> None:
    rng = np.random.default_rng(8)
    values = rng.gamma(2.0, 3.0, 50)
    weights = np.full(50, 1.0 / 50.0)
    pooled = EventTable.from_arrays(values, weights, mode="Predictive", lambda_basin=4.0)
    drawn = EventTable.from_arrays(values, weights, mode="Predictive", event_lambda=np.full(50, 4.0),
                                   ku_group=np.zeros(50, dtype=np.int32))
    levels, aeps = np.linspace(0.5, 15.0, 8), np.array([0.9, 0.3, 0.05])
    a = assemble(pooled, measures.StratifiedAnnual(), levels=levels, aeps=aeps)
    b = assemble(drawn, measures.StratifiedAnnual(), levels=levels, aeps=aeps)
    np.testing.assert_allclose(b.aep_at_level, a.aep_at_level, rtol=1e-14)
    # The mixture interpolates in the Z space of annual positions, the linked read in that of per-storm positions.
    np.testing.assert_allclose(b.level_at_aep, a.level_at_aep, rtol=2e-3)
    # One group is the former by-value grouping of one shared rate.
    by_value = np.unique(np.full(50, 4.0), return_inverse=True)[1].ravel()
    c = assemble(EventTable.from_arrays(values, weights, mode="Predictive", event_lambda=np.full(50, 4.0),
                                        ku_group=by_value), measures.StratifiedAnnual(), levels=levels, aeps=aeps)
    assert b.aep_at_level.tobytes() == c.aep_at_level.tobytes()


def test_predictive_mixture_refuses_negative_rates() -> None:
    table = EventTable.from_arrays([1.0, 2.0], [0.5, 0.5], mode="Predictive", event_lambda=[1.0, -1.0],
                                   ku_group=[0, 1])
    with pytest.raises(ValueError, match="rate"):
        assemble(table, measures.StratifiedAnnual(), levels=[1.5], aeps=[0.5])


def test_predictive_mixture_reads_a_zero_rate_group_as_aep_zero() -> None:
    # Group 1 has rate 0 and no events: the mixture is (curve of group 0 + 0) / 2.
    table = EventTable.from_arrays([1.0, 2.0, 2.0], [0.25, 0.25, 0.0], mode="Predictive",
                                   event_lambda=[1.0, 1.0, 0.0], ku_group=[0, 0, 1],
                                   channel=[CHANNEL_ROUTED, CHANNEL_ROUTED, CHANNEL_NONE])
    result = assemble(table, measures.StratifiedAnnual(), levels=[1.5], aeps=[0.5])
    np.testing.assert_allclose(result.aep_at_level[0], [-np.expm1(-0.5) / 2], rtol=1e-15)


def test_assembly_is_deterministic_and_target_order_free() -> None:
    rng = np.random.default_rng(1)
    values = rng.gamma(2.0, 3.0, (60, 3))
    table = EventTable.from_arrays(values, np.full(60, 1.0 / 60.0), stratum_id=np.repeat([0, 1, 2], 20),
                                   targets=["a", "b", "c"])
    together = assemble(table, measures.StratifiedAnnual(), aeps=[0.5, 0.1, 0.01])
    for j, target in enumerate(table.targets):
        alone = assemble(table, measures.StratifiedAnnual(), aeps=[0.5, 0.1, 0.01], targets=[target])
        np.testing.assert_array_equal(together.aep_at_level[j], alone.aep_at_level[0])
        np.testing.assert_array_equal(together.level_at_aep[j], alone.level_at_aep[0])
    again = assemble(table, measures.StratifiedAnnual(), aeps=[0.5, 0.1, 0.01])
    np.testing.assert_array_equal(together.level_at_aep, again.level_at_aep)


def test_summarize_curves_validates_its_inputs() -> None:
    with pytest.raises(ValueError):
        ensemble.summarize_curves(np.zeros((2, 1)), np.zeros((3, 1)))
    with pytest.raises(ValueError):
        ensemble.summarize_curves(np.zeros((2, 1)), np.zeros((2, 1)), weights=[1.0, -1.0])
    with pytest.raises(ValueError):
        ensemble.summarize_curves(np.zeros((2, 1)), np.zeros((2, 1)), percentiles=[1.5])
    assert math.isnan(ensemble.summarize_curves([[math.nan]], [[math.nan]])["p50"][0])


def test_annual_maximum_expected_curve_of_identical_realizations_is_the_realization_curve() -> None:
    # E[F] = F for identical realizations: the expected-probability level is each realization's own Weibull read,
    # up to the interpolation error of the expected curve's value grid.
    years = 30
    maxima = np.random.default_rng(11).gamma(2.0, 10.0, years)
    realizations = 4
    values = np.tile(maxima, realizations)
    r = np.repeat(np.arange(realizations), years)
    table = EventTable.from_arrays(values, np.full(values.size, 1.0 / years), realization_id=r,
                                   year_id=np.tile(np.arange(years), realizations), mode="FullUncertainty",
                                   weight_scope="annual-maximum", synthetic_years=years)
    result = assemble(table, measures.AnnualMaximum(), aeps=[0.5, 0.2, 0.1])
    np.testing.assert_allclose(result.level_at_aep[0], result.realizations[0][0].level_at_aep, rtol=2e-3)


def test_importance_weighted_annual_maximum_expected_curve_uses_the_weighted_positions() -> None:
    rng = np.random.default_rng(4)
    maxima = rng.gamma(2.0, 10.0, 40)
    logs = rng.normal(0.0, 0.5, 40)
    aeps = np.array([0.5, 0.2, 0.1])
    curve = measures.AnnualMaximum().curve(maxima, [1.0], aeps, year_log_weights=logs)
    expected = ensemble.expected_curve([curve, curve, curve], aeps)
    # The kernel's inclusive positions i/n missed by about 5 %; the weighted positions agree to the grid error.
    np.testing.assert_allclose(expected, curve.level_at_aep, rtol=5e-3)


def test_realization_weights_weigh_the_expected_level_and_equal_weights_keep_it_bit_for_bit() -> None:
    # The weighted ProcessMeanCurve averages sum(w F) / sum(w), so the headline level describes the same weighted
    # ensemble as the mean AEP and the bands; equal weights take the unweighted computation.
    table = _full_table()
    aeps = [0.5, 0.1, 0.01]
    plain = assemble(table, measures.StratifiedAnnual(), aeps=aeps)
    uniform = assemble(table, measures.StratifiedAnnual(), aeps=aeps, realization_weights=np.full(6, 2.0))
    assert uniform.level_at_aep.tolist() == plain.level_at_aep.tolist()
    np.testing.assert_allclose(uniform.aep_at_level, plain.aep_at_level, rtol=1e-12)
    curves = plain.realizations[0]
    # One positive weight: the expected level is that realization's own mean curve, and its mean AEP its own.
    single = assemble(table, measures.StratifiedAnnual(), aeps=aeps, realization_weights=[0.0, 0.0, 1.0, 0.0, 0.0, 0.0])
    assert single.level_at_aep[0].tolist() == ensemble.expected_curve(curves[2:3], aeps).tolist()
    np.testing.assert_array_equal(single.aep_at_level[0], curves[2].aep_at_level)
    # Integer weights: the expected level of the ensemble with each realization repeated by its weight.
    counts = [3, 1, 1, 2, 1, 1]
    weighted = assemble(table, measures.StratifiedAnnual(), aeps=aeps, realization_weights=np.asarray(counts, float))
    replicated = [curve for curve, count in zip(curves, counts, strict=True) for _ in range(count)]
    np.testing.assert_allclose(weighted.level_at_aep[0], ensemble.expected_curve(replicated, aeps), rtol=1e-12)
    assert not np.array_equal(weighted.level_at_aep[0], plain.level_at_aep[0])


def test_expected_curve_refuses_weights_that_reach_no_member() -> None:
    curves = assemble(_full_table(), measures.StratifiedAnnual(), aeps=[0.5, 0.1]).realizations[0]
    with pytest.raises(ValueError, match="positive weight"):
        ensemble.expected_curve(curves, [0.5, 0.1], weights=np.zeros(len(curves)))
    for bad in (np.ones(len(curves) - 1), np.r_[-1.0, np.ones(len(curves) - 1)], np.r_[np.nan, np.ones(len(curves) - 1)]):
        with pytest.raises(ValueError, match="one finite, non-negative weight per realization"):
            ensemble.expected_curve(curves, [0.5, 0.1], weights=bad)


@pytest.mark.parametrize("rate", [math.nan, 2.0])
def test_all_tied_realizations_remain_in_ensemble_summaries(rate) -> None:
    table = EventTable.from_arrays(np.full(12, 4.0), np.full(12, 0.25),
                                   realization_id=np.repeat([0, 1, 2], 4),
                                   mode="FullUncertainty", lambda_basin=rate)
    result = assemble(table, measures.StratifiedAnnual(), levels=[3.0, 4.0, 5.0], aeps=[0.5, 0.1])
    np.testing.assert_array_equal(result.level_at_aep[0], [4.0, 4.0])
    np.testing.assert_array_equal(result.summaries["nonfinite_levels"][0], [0, 0])
    np.testing.assert_array_equal(result.summaries["support_failure_fraction"][0], [0.0, 0.0])
    for curve in result.realizations[0]:
        np.testing.assert_array_equal(curve.level_at_aep, [4.0, 4.0])
        distribution = ensemble.realization_distribution(curve)
        assert distribution is not None
        assert distribution.inverse_cdf(0.5) == 4.0
        assert distribution.inverse_cdf(0.9) == 4.0


def test_constant_expected_curve_respects_weights_and_rejects_invalid_weights() -> None:
    table = EventTable.from_arrays([4.0, 4.0, 9.0, 9.0], [0.5] * 4,
                                   realization_id=[0, 0, 1, 1], mode="FullUncertainty")
    result = assemble(table, measures.StratifiedAnnual(), levels=[3.0, 10.0], aeps=[0.5, 0.1])
    curves = result.realizations[0]
    np.testing.assert_array_equal(ensemble.expected_curve(curves, [0.5, 0.1], weights=[1.0, 0.0]), [4.0, 4.0])
    for weights in ([0.0, 0.0], [-1.0, 1.0], [1.0], [math.nan, 1.0]):
        with pytest.raises(ValueError):
            ensemble.expected_curve(curves, [0.5], weights=weights)


def test_logarithmic_expected_curve_leaves_the_stored_distribution_untouched() -> None:
    from stochastics.postprocess.uncertainty.ensemble import expected_curve

    rng = np.random.default_rng(3)
    curve = measures.AnnualMaximum().curve(rng.gumbel(10.0, 2.0, 50), np.array([5.0]), np.array([0.5, 0.1]))
    before = curve.distribution.x_transform
    expected_curve([curve], [0.5, 0.1], is_logarithmic=True)
    assert curve.distribution.x_transform == before
