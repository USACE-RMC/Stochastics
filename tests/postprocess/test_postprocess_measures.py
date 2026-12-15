"""The measures: the analyzer's annual-maximum read, importance-sampled annual maxima, the link and assembly."""

from __future__ import annotations

import math

import numpy as np
import pytest

from stochastics.postprocess import errors, measures
from stochastics.postprocess.assemble import assemble, default_aep_grid
from stochastics.postprocess.table import EventTable
from stochastics.sampling.annual import estimate_exceedance

AMS_RUNS = ("point", "interop-two-storm.analyzer", "interop-two-storm.analyzer_skip", "synthetic-six-storm.analyzer",
            "synthetic-forty-storm.analyzer", "synthetic-forty-storm.analyzer_skip")


def test_naive_annual_maximum_counts_strict_exceedance() -> None:
    maxima = np.array([0.0, 0.0, 3.0, 5.0, 5.0, 9.0])
    curve = measures.AnnualMaximum().curve(maxima, [0.0, 3.0, 5.0, 10.0], [0.5])
    np.testing.assert_allclose(curve.aep_at_level, [4 / 6, 3 / 6, 1 / 6, 0.0], rtol=1e-15)
    assert curve.aep_at_level_alternative is None


def test_importance_sampled_annual_maximum_is_estimate_exceedance_bit_for_bit() -> None:
    rng = np.random.default_rng(5)
    maxima = rng.gamma(2.0, 3.0, 200)
    logs = rng.normal(0.0, 0.4, 200)
    levels = np.array([1.0, 5.0, 10.0, 20.0])
    expected = estimate_exceedance({"maximum": maxima, "log_weight": logs}, levels)
    ordinary = measures.AnnualMaximum().curve(maxima, levels, [0.1], year_log_weights=logs)
    np.testing.assert_array_equal(ordinary.aep_at_level, expected["ordinary_is"])
    np.testing.assert_array_equal(ordinary.standard_error, expected["standard_error"])
    np.testing.assert_array_equal(ordinary.aep_at_level_alternative, expected["self_normalized_is"])
    self_normalized = measures.AnnualMaximum(normalization="self-normalized").curve(maxima, levels, [0.1],
                                                                                     year_log_weights=logs)
    np.testing.assert_array_equal(self_normalized.aep_at_level, expected["self_normalized_is"])


def test_weighted_positions_reduce_to_numerics_positions_at_equal_weights() -> None:
    from pynumerics.statistics import plotting_positions
    for name, alpha in measures.PLOTTING_POSITIONS.items():
        np.testing.assert_allclose(measures.weighted_plotting_positions(np.full(9, 0.3), alpha),
                                   plotting_positions(9, name), rtol=1e-15)


def test_weighted_positions_are_the_numerics_positions_and_stay_in_the_unit_interval() -> None:
    # Unit weights give PlottingPositions.Function(n, alpha) bit for bit; any weights keep every position in
    # [0, 1] for alpha up to one half, the range the positions are refused outside of.
    from pynumerics.statistics import plotting_positions
    for name, alpha in measures.PLOTTING_POSITIONS.items():
        assert measures.weighted_plotting_positions(np.ones(11), alpha).tolist() == plotting_positions(11, name).tolist()
    rng = np.random.default_rng(21)
    for alpha in (0.0, 0.44, 0.5):
        weights = rng.uniform(0.0, 2.0, 400)
        weights[-1] = 1e-9
        f = measures.weighted_plotting_positions(weights, alpha)
        assert np.all(np.diff(f) >= 0.0) and f[0] >= 0.0 and f[-1] <= 1.0
        c = np.cumsum(weights)
        np.testing.assert_allclose(f, (c - alpha * weights) / (c[-1] + (1.0 - 2.0 * alpha) * c[-1] / c.size),
                                   rtol=1e-13)
    for alpha in (-0.1, 0.75):
        with pytest.raises(ValueError, match="alpha"):
            measures.weighted_plotting_positions(np.ones(3), alpha)
    for weights in ([], [0.0, 0.0], [1.0, -1.0], [1.0, np.inf]):
        with pytest.raises(ValueError, match="(?i)weight"):
            measures.weighted_plotting_positions(weights, 0.0)


def test_weighted_positions_match_the_self_normalized_survival_up_to_the_correction() -> None:
    # At the sorted maxima, Weibull 1 - F_i = (W + w_bar - c_i) / (W + w_bar), while the self-normalized survival
    # of estimate_exceedance is S_sn(M_i) = (W - c_i) / W: they differ only by the continuity correction w_bar.
    rng = np.random.default_rng(9)
    maxima = np.sort(rng.gamma(2.0, 3.0, 50))
    logs = np.log(rng.uniform(0.2, 2.0, 50))
    weights = np.exp(logs)
    total, mean = weights.sum(), weights.mean()
    f = measures.weighted_plotting_positions(weights, 0.0)
    s_sn = estimate_exceedance({"maximum": maxima, "log_weight": logs}, maxima)["self_normalized_is"]
    np.testing.assert_allclose((1.0 - f) * (total + mean) - mean, total * s_sn, rtol=1e-12, atol=1e-12)


def test_importance_sampled_level_read_inverts_the_weighted_positions() -> None:
    maxima = np.array([1.0, 2.0, 4.0, 8.0])
    logs = np.log(np.array([1.0, 2.0, 1.0, 0.5]))
    curve = measures.AnnualMaximum().curve(maxima, [0.0], [0.5, 0.01], year_log_weights=logs)
    f = measures.weighted_plotting_positions(np.exp(logs) / 2.0, 0.0)
    assert curve.level_at_aep[1] == 8.0 and (curve.flags[1] & errors.FLAG_AT_CEILING)
    assert 1.0 <= curve.level_at_aep[0] <= 8.0 and f[-1] < 1.0


def test_order_statistic_inversion() -> None:
    curve = measures.AnnualMaximum(inversion="order-statistic").curve([5.0, 1.0, 3.0, 2.0], [0.0], [0.5, 0.2, 0.01])
    # ceil((1 - AEP) n) - 1: 0.5 -> index 1, 0.2 -> ceil(3.2) - 1 = 3, 0.01 -> 3.
    np.testing.assert_array_equal(curve.level_at_aep, [2.0, 5.0, 5.0])


def test_annual_maximum_refuses_fewer_than_three_years() -> None:
    with pytest.raises(ValueError, match="three years"):
        measures.AnnualMaximum().curve([1.0, 2.0], [0.0], [0.5])


@pytest.mark.parametrize("option", [{"positions": "x"}, {"normalization": "x"}, {"inversion": "x"}])
def test_annual_maximum_refuses_unknown_options(option: dict) -> None:
    with pytest.raises(ValueError):
        measures.AnnualMaximum(**option)


def test_annualize_and_its_standard_error_follow_the_poisson_link() -> None:
    s = np.array([0.0, 1e-6, 0.3, 1.0 + 2e-16])
    np.testing.assert_allclose(measures.annualize(s, 2.0), -np.expm1(-2.0 * np.minimum(s, 1.0)), rtol=1e-14)
    se = measures.annualize_standard_error(s, [0.1, math.nan, 0.01, 0.0], 2.0)
    assert math.isnan(se[1]) and se[2] == pytest.approx(2.0 * math.exp(-0.6) * 0.01, rel=1e-15)


def test_annualize_is_bitwise_the_scalar_poisson_link_on_both_branches() -> None:
    # Arrange: probabilities on both sides of the 1e-4 intensity switch, the clamp past 1 and an exact zero
    from stochastics.transposition.rate import annual_exceedance_probability

    rng = np.random.default_rng(8)
    s = np.concatenate([[0.0, 1.0, 1.0 + 2e-16, 5e-5, 5.000000000000001e-5], 10.0 ** rng.uniform(-9, 0, 4000)])
    for rate in (2.0, 0.37, 1e3):
        # Act
        values = measures.annualize(s.reshape(5, -1) if s.size % 5 == 0 else s, rate).ravel()
        # Assert
        expected = [annual_exceedance_probability(rate, min(float(p), 1.0)) for p in s]
        assert values.view(np.int64).tolist() == np.array(expected).view(np.int64).tolist()
    assert measures.annualize([], -1.0).shape == (0,)
    with pytest.raises(ValueError, match="per_storm_exceedance"):
        measures.annualize([0.2, -0.1], 2.0)
    with pytest.raises(ValueError, match="basin_rate"):
        measures.annualize([0.2], 0.0)
    with pytest.raises(ValueError, match="per_storm_exceedance"):
        measures.annualize([math.nan], 2.0)


def test_stratified_measure_refuses_an_unknown_policy() -> None:
    with pytest.raises(ValueError):
        measures.StratifiedAnnual(missing_event_policy="drop")


def test_assemble_annual_maximum_from_year_ids_with_empty_years() -> None:
    # Five synthetic years, two of them empty (maximum 0); events of one year reduce to its maximum.
    table = EventTable.from_arrays([3.0, 7.0, 2.0, 9.0], [1.0] * 4, year_id=[0, 0, 2, 4], synthetic_years=5,
                                   weight_scope="annual-maximum")
    result = assemble(table, measures.AnnualMaximum(), levels=[0.0, 2.5, 8.0], aeps=[0.5])
    np.testing.assert_allclose(result.aep_at_level[0], [3 / 5, 2 / 5, 1 / 5], rtol=1e-15)
    expected = measures.AnnualMaximum().curve([7.0, 0.0, 2.0, 0.0, 9.0], [0.0], [0.5]).level_at_aep
    np.testing.assert_array_equal(result.level_at_aep[0], expected)


def test_assemble_stratified_with_a_rate_reads_the_annual_grid() -> None:
    table = EventTable.from_arrays([1.0, 2.0, 3.0, 4.0], [0.25] * 4, lambda_basin=3.0)
    measure = measures.StratifiedAnnual()
    aeps = default_aep_grid(table, measure, nodes=5)
    assert aeps[0] == 1e-4 and aeps[-1] == 0.5
    result = assemble(table, measure, levels=[0.5, 2.5], aeps=aeps)
    np.testing.assert_allclose(result.aep_at_level[0], measures.annualize([1.0, 0.5], 3.0), rtol=1e-15)


def test_assemble_refuses_stratified_events_without_a_stratum() -> None:
    table = EventTable.from_arrays([1.0, 2.0], [0.5, 0.5], stratum_id=[0, -1])
    with pytest.raises(ValueError, match="stratum"):
        assemble(table, measures.StratifiedAnnual(), levels=[1.5], aeps=[0.5])


def _annual_table_with_a_missing_year() -> EventTable:
    """Five synthetic years; year 1 holds a routed 6.0 and a missing value (NaN), year 3 is empty."""
    return EventTable.from_arrays([3.0, 6.0, math.nan, 2.0, 9.0], [1.0] * 5, year_id=[0, 1, 1, 2, 4],
                                  synthetic_years=5, weight_scope="annual-maximum")


@pytest.mark.parametrize("measure", [measures.AnnualMaximum(), measures.PoissonEvents(), measures.StratifiedAnnual()],
                         ids=["annual-maximum", "poisson-events", "stratified-annual"])
@pytest.mark.parametrize("policy", ["drop", "", "Renormalize_Within_Bin"])
def test_assemble_refuses_an_unknown_missing_event_policy(measure: object, policy: str) -> None:
    # Checked at entry whatever the measure: an unknown policy once behaved as treat_as_non_exceeding.
    with pytest.raises(ValueError, match=rf"missing_event_policy must be one of .*; got {policy!r}\."):
        assemble(_annual_table_with_a_missing_year(), measure, levels=[2.5], aeps=[0.5], missing_event_policy=policy)


def test_every_missing_event_policy_reads_the_annual_measures() -> None:
    table = _annual_table_with_a_missing_year()
    levels, aeps = [0.0, 2.5, 8.0], [0.5]
    # renormalize_within_bin drops the year holding the missing value; treat_as_non_exceeding counts the value as 0,
    # so year 1 keeps its routed maximum 6.0.
    expected = {"renormalize_within_bin": [3.0, 2.0, 0.0, 9.0], "treat_as_non_exceeding": [3.0, 6.0, 2.0, 0.0, 9.0]}
    for policy, maxima in expected.items():
        result = assemble(table, measures.AnnualMaximum(), levels=levels, aeps=aeps, missing_event_policy=policy)
        direct = measures.AnnualMaximum().curve(maxima, levels, aeps)
        np.testing.assert_array_equal(result.aep_at_level[0], direct.aep_at_level)
        np.testing.assert_array_equal(result.level_at_aep[0], direct.level_at_aep)
        result = assemble(table, measures.PoissonEvents(), levels=levels, aeps=aeps, missing_event_policy=policy)
        direct = measures.PoissonEvents().curve(maxima, np.zeros(len(maxima)), levels, aeps)
        np.testing.assert_array_equal(result.aep_at_level[0], direct.aep_at_level)
        # The stratified measure carries its own policy; the assembly's argument is checked and passes through.
        stratified = assemble(EventTable.from_arrays([1.0, 2.0], [0.5, 0.5]), measures.StratifiedAnnual(),
                              levels=[1.5], aeps=[0.5], missing_event_policy=policy)
        np.testing.assert_array_equal(stratified.aep_at_level[0], [0.5])


def _two_realization_table(mode: str, **columns: object) -> EventTable:
    """Two realizations of two events each."""
    return EventTable.from_arrays([1.0, 2.0, 3.0, 4.0], [0.5] * 4, realization_id=[0, 0, 1, 1], mode=mode, **columns)


@pytest.mark.parametrize(("mode", "columns"), [
    ("PointEstimate", {}),
    ("Predictive", {}),
    ("Predictive", {"event_lambda": [2.0, 2.0, 3.0, 3.0], "ku_group": [0, 0, 1, 1]}),
], ids=["point-estimate", "predictive-pooled", "predictive-mixture"])
def test_assemble_refuses_a_single_pass_table_with_several_realizations(mode: str, columns: dict) -> None:
    # Only realization 0 was once read, while realization_count reported every realization.
    table = _two_realization_table(mode, **columns)
    with pytest.raises(ValueError, match=rf"table is a {mode} pass and holds 2 realizations; a single pass holds one"):
        assemble(table, measures.StratifiedAnnual(), levels=[1.5], aeps=[0.5])


def test_single_pass_tables_of_one_realization_and_full_uncertainty_ensembles_still_assemble() -> None:
    for mode in ("PointEstimate", "Predictive"):
        table = EventTable.from_arrays([1.0, 2.0], [0.5, 0.5], realization_id=[3, 3], mode=mode)
        assert assemble(table, measures.StratifiedAnnual(), levels=[1.5], aeps=[0.5]).realization_count == 1
    result = assemble(_two_realization_table("FullUncertainty"), measures.StratifiedAnnual(), levels=[1.5], aeps=[0.5])
    assert result.realization_count == 2


def test_kish_effective_sample_size_from_weights_and_log_weights() -> None:
    assert errors.kish_effective_sample_size([2.0, 2.0]) == 2.0
    assert errors.kish_effective_sample_size(log_weights=[0.0, -np.inf, 0.0]) == 2.0
    assert errors.kish_effective_sample_size([0.0]) == 0.0
    with pytest.raises(ValueError):
        errors.kish_effective_sample_size()


def test_annual_maximum_assembly_keeps_negative_year_maxima() -> None:
    # Responses relative to a datum can be negative: a year's maximum is the largest of its events, not 0.
    values = np.array([-5.0, -3.0, -1.0, 2.0, -4.0, -2.0])
    table = EventTable.from_arrays(values, np.ones(6), year_id=np.arange(6), synthetic_years=6,
                                   weight_scope="annual-maximum")
    levels = np.array([-4.5, -2.5, 0.0])
    result = assemble(table, measures.AnnualMaximum(), levels=levels, aeps=np.array([0.5]))
    np.testing.assert_allclose(result.aep_at_level[0], [(values > x).mean() for x in levels], rtol=1e-15)


def test_annual_maximum_assembly_reads_an_empty_year_below_every_level() -> None:
    # Year 2 holds no event: it exceeds no level, negative levels included (strict exceedance of -inf).
    table = EventTable.from_arrays([-3.0, -1.0, 4.0], np.ones(3), year_id=[0, 1, 3], synthetic_years=4,
                                   weight_scope="annual-maximum")
    result = assemble(table, measures.AnnualMaximum(), levels=np.array([-3.5, -2.0, -0.5, 1.0]),
                      aeps=np.array([0.5]))
    np.testing.assert_allclose(result.aep_at_level[0], [3 / 4, 2 / 4, 1 / 4, 1 / 4], rtol=1e-15)


def test_an_empty_year_reads_its_documented_zero_level_on_non_negative_responses() -> None:
    # With non-negative responses an empty year at -inf and one at 0 read the same curve, its level 0 included.
    table = EventTable.from_arrays([3.0, 1.0, 4.0], np.ones(3), year_id=[0, 1, 3], synthetic_years=4,
                                   weight_scope="annual-maximum")
    aeps = np.array([0.9, 0.5, 0.2])
    result = assemble(table, measures.AnnualMaximum(), levels=np.array([0.0, 2.0]), aeps=aeps)
    direct = measures.AnnualMaximum().curve([3.0, 1.0, 0.0, 4.0], [0.0, 2.0], aeps)
    np.testing.assert_array_equal(result.aep_at_level[0], direct.aep_at_level)
    np.testing.assert_array_equal(result.level_at_aep[0], direct.level_at_aep)


@pytest.mark.parametrize("channel_name", ["CHANNEL_SKIPPED_MASS", "CHANNEL_SKIPPED_DRAW"])
def test_a_non_routed_event_never_raises_its_years_maximum(channel_name: str) -> None:
    # Routed -3, -1, -2, -4 in years 0..3 and a skipped event in year 0: year 0 keeps its maximum -3.
    from stochastics.postprocess import table as table_module

    channel = np.array([0, getattr(table_module, channel_name), 0, 0, 0])
    table = EventTable.from_arrays([-3.0, np.nan, -1.0, -2.0, -4.0], np.ones(5), channel=channel,
                                   year_id=[0, 0, 1, 2, 3], synthetic_years=4, weight_scope="annual-maximum")
    result = assemble(table, measures.AnnualMaximum(), levels=np.array([-2.5, -0.5]), aeps=np.array([0.5]))
    np.testing.assert_allclose(result.aep_at_level[0], [0.5, 0.0], rtol=1e-15)


def test_a_missing_value_treated_as_non_exceeding_is_below_every_level() -> None:
    from stochastics.postprocess.table import CHANNEL_MISSING

    channel = np.array([0, CHANNEL_MISSING, 0, 0])
    table = EventTable.from_arrays([-3.0, np.nan, -2.0, -4.0], np.ones(4), channel=channel, year_id=[0, 1, 2, 3],
                                   synthetic_years=4, weight_scope="annual-maximum")
    result = assemble(table, measures.AnnualMaximum(), levels=np.array([-5.0, -2.5]), aeps=np.array([0.5]),
                      missing_event_policy="treat_as_non_exceeding")
    np.testing.assert_allclose(result.aep_at_level[0], [3 / 4, 1 / 4], rtol=1e-15)


def test_poisson_events_read_an_empty_year_below_every_level() -> None:
    maxima = np.array([-5.0, -np.inf, -1.0, 2.0, -np.inf, -2.0])
    logs = np.array([0.1, 0.0, 0.0, 0.3, 0.0, 0.05])
    levels = np.array([-6.0, -1.5, 0.0])
    curve = measures.PoissonEvents().curve(maxima, logs, levels, [0.5])
    w = np.exp(logs)
    np.testing.assert_allclose(curve.aep_at_level, [(w * (maxima > x)).mean() for x in levels], rtol=1e-14)


@pytest.mark.parametrize("normalization", ["self-normalized"])
def test_self_normalized_poisson_events_are_scale_free_in_the_log_weights(normalization: str) -> None:
    # Adding a constant to every year log weight leaves the self-normalized estimator unchanged, even past exp's range.
    rng = np.random.default_rng(11)
    maxima = rng.exponential(1.0, 40)
    logs = rng.normal(0.0, 0.3, 40)
    measure = measures.PoissonEvents(normalization=normalization)
    base = measure.curve(maxima, logs, [0.5, 1.0], [0.5, 0.2])
    shifted = measure.curve(maxima, logs + 800.0, [0.5, 1.0], [0.5, 0.2])
    np.testing.assert_allclose(shifted.aep_at_level, base.aep_at_level, rtol=1e-12)
    np.testing.assert_allclose(shifted.level_at_aep, base.level_at_aep, rtol=1e-12)
    assert np.all(np.isinf(shifted.aep_at_level_alternative))
    annual = measures.AnnualMaximum(normalization=normalization)
    a_base = annual.curve(maxima, [0.5, 1.0], [0.5, 0.2], year_log_weights=logs)
    a_shift = annual.curve(maxima, [0.5, 1.0], [0.5, 0.2], year_log_weights=logs + 800.0)
    np.testing.assert_allclose(a_shift.aep_at_level, a_base.aep_at_level, rtol=1e-12)


def test_ordinary_poisson_events_refuse_unrepresentable_weights_with_a_value_error() -> None:
    maxima = np.array([1.0, 2.0, 3.0])
    with pytest.raises(ValueError, match="representable"):
        measures.PoissonEvents().curve(maxima, [800.0, 0.0, 0.0], [1.5], [0.5])


@pytest.mark.parametrize("n", [10, 20, 30, 100])
def test_order_statistic_is_exact_at_aeps_of_whole_counts(n: int) -> None:
    # At AEP = k/n the read is the (n - k)-th smallest year maximum: ceil((1 - k/n) n) = n - k exactly.
    sorted_maxima = np.arange(1.0, n + 1.0)
    k = np.arange(1, n)
    read = measures.AnnualMaximum._order_statistic(sorted_maxima, k / n)
    np.testing.assert_array_equal(read, sorted_maxima[n - k - 1])
    # Just above the whole count the read keeps that order statistic; just below it, the next one up.
    above = np.nextafter(k / n, 1.0)
    below = np.nextafter(k / n, 0.0)
    np.testing.assert_array_equal(measures.AnnualMaximum._order_statistic(sorted_maxima, above),
                                  sorted_maxima[n - k - 1])
    np.testing.assert_array_equal(measures.AnnualMaximum._order_statistic(sorted_maxima, below),
                                  sorted_maxima[n - k])


def test_weighted_annual_measures_accept_negative_responses() -> None:
    # The importance-sampling estimators hold for any real response: strict exceedance, brute-force checked.
    maxima = np.array([-5.0, -3.0, -1.0, 2.0, -4.0, -2.0])
    logs = np.array([0.1, -0.2, 0.0, 0.3, -0.1, 0.05])
    levels = np.array([-2.5, 0.0])
    w = np.exp(logs)
    ordinary = np.array([(w * (maxima > x)).mean() for x in levels])
    self_normalized = np.array([(w * (maxima > x)).sum() / w.sum() for x in levels])
    annual = measures.AnnualMaximum().curve(maxima, levels, [0.5], year_log_weights=logs)
    np.testing.assert_allclose(annual.aep_at_level, ordinary, rtol=1e-14)
    poisson = measures.PoissonEvents().curve(maxima, logs, levels, [0.5])
    np.testing.assert_allclose(poisson.aep_at_level, ordinary, rtol=1e-14)
    poisson_self = measures.PoissonEvents(normalization="self-normalized").curve(maxima, logs, levels, [0.5])
    np.testing.assert_allclose(poisson_self.aep_at_level, self_normalized, rtol=1e-14)
    for scope, measure in (("annual-maximum", measures.AnnualMaximum()), ("poisson-events", measures.PoissonEvents())):
        table = EventTable.from_arrays(maxima, np.ones(6), log_weight=logs, year_id=np.arange(6), synthetic_years=6,
                                       weight_scope=scope, lambda_basin=1.0)
        result = assemble(table, measure, levels=levels, aeps=np.array([0.5]))
        np.testing.assert_allclose(result.aep_at_level[0], ordinary, rtol=1e-14)


def test_from_weight_scope_points_single_quantile_to_the_distribution_summary() -> None:
    with pytest.raises(ValueError, match=r"stochastics\.postprocess\.distribution"):
        measures.from_weight_scope("fixed-aep-realization")
    with pytest.raises(ValueError, match="Unknown weight scope"):
        measures.from_weight_scope("no-such-scope")
