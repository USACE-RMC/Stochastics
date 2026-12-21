"""Known answers for extreme tails, cell inverses and year-block resampling."""

import numpy as np
import pytest

from stochastics.postprocess import measures, survival
from stochastics.postprocess.assemble import assemble
from stochastics.postprocess.table import CatalogYears, EventTable
from stochastics.postprocess.uncertainty._replicates import ReplicateContext, replicate_read
from stochastics.postprocess.uncertainty.bootstrap import year_block_bootstrap
from stochastics.postprocess.uncertainty.jackknife import circular_jackknife
from stochastics.transposition.arrivals import EmpiricalYearArrivals, NegativeBinomialArrivals


@pytest.mark.parametrize("column,value", [("year_id", 2**32), ("year_id", -2**31 - 1), ("channel", 256),
                                           ("channel", .5), ("channel", True), ("channel", 1 + 0j), ("channel", 5)])
def test_invalid_integer_columns_are_refused_before_narrowing(column, value):
    with pytest.raises(ValueError, match=column):
        EventTable.from_arrays([1.], [1.], **{column: [value]})
    if column == "channel":
        with pytest.raises(ValueError, match="Channel"):
            survival.prepare([1.], [1.], [0], [value])


def test_annual_likelihoods_warn_without_an_explicit_choice():
    weights = [.2, .2, 2.6]
    options = dict(year_id=[0, 1, 2], synthetic_years=3, weight_scope="annual-maximum")
    with pytest.warns(UserWarning, match="log_weight"):
        nominal = EventTable.from_arrays([1., 2., 10.], weights, **options)
    np.testing.assert_array_equal(nominal.log_weight, np.zeros(3))
    for logs, expected in [(np.zeros(3), 1 / 3), (np.log(weights), 2.6 / 3)]:
        table = EventTable.from_arrays([1., 2., 10.], weights, log_weight=logs, **options)
        result = assemble(table, measures.AnnualMaximum(), levels=[5], aeps=[.5])
        assert result.aep_at_level[0, 0] == pytest.approx(expected)


@pytest.mark.parametrize("normalization", ["ordinary", "self-normalized"])
@pytest.mark.parametrize("heights", [[1., 2., 10.], [-4., -3., -2.], [0., 0., 0.]])
def test_resampling_multiplies_baseline_likelihoods_and_keeps_signed_years(normalization, heights):
    years = CatalogYears.from_storm_years([2000, 2001, 2002], [2000, 2001, 2002])
    weights = np.array([.2, .2, 2.6])
    table = EventTable.from_arrays(heights, weights, year_id=[0, 1, 2], block_id=[0, 1, 2],
                                   log_weight=np.log(weights), synthetic_years=3, weight_scope="annual-maximum")
    result = year_block_bootstrap(table, measures.AnnualMaximum(normalization=normalization), years,
                                  levels=[5], aeps=[.5], seed=17, n_replicates=100)
    image = result.multiplicities * weights
    expected = image[:, np.array(heights) > 5].sum(axis=1) / image.sum(axis=1)
    np.testing.assert_allclose(result.aep_at_level[:, 0], expected, atol=1e-14)
    assert result.support_failure_fraction[0] == 0.


@pytest.mark.parametrize("law", [NegativeBinomialArrivals(1., 3.), EmpiricalYearArrivals(1., [0, 1000])])
def test_replicate_identical_count_tails_cancel_in_log_space(law):
    years = CatalogYears.from_storm_years([2000, 2001, 2002], [2000, 2001, 2002])
    ids = np.repeat(np.arange(3), 1000)
    table = EventTable.from_arrays((ids == 2).astype(float), np.ones(ids.size), year_id=ids, block_id=ids,
                                   synthetic_years=3, weight_scope="iid-event", lambda_basin=1.)
    measure = measures.PoissonEvents(normalization="self-normalized", proposal_arrivals=law, target_arrivals=law)
    context = ReplicateContext.build(table, measure, years, 0)
    read = replicate_read(context, np.ones(3, int), 3, np.array([.5]), np.array([.1]))
    assert read[0][0] == pytest.approx(1 / 3)


def test_cell_intervals_read_atoms_independently_of_the_reporting_grid():
    labels = np.arange(2000, 2012)
    years = CatalogYears.from_storm_years(labels, labels)
    table = EventTable.from_arrays(np.tile([1., 2., 3., 4.], 12), np.ones(48), year_id=np.repeat(np.arange(12), 4),
                                   stratum_id=np.full(48, -1), cell_water_years=labels, cell_pseudo_years=1,
                                   synthetic_years=12)
    measure = measures.WaterYearCells(1, "annual")
    p = [.75, .5, .25]
    jack = circular_jackknife(table, measure, years, aeps=p, d=3, experimental=True)
    np.testing.assert_array_equal(jack.full, [1., 2., 3.])
    np.testing.assert_array_equal(jack.deletions, np.tile([1., 2., 3.], (12, 1)))
    boot = year_block_bootstrap(table, measure, years, aeps=p, levels=[1.5, 2.5, 3.5], seed=11, n_replicates=20)
    np.testing.assert_array_equal(boot.level_at_aep, np.tile([1., 2., 3.], (20, 1)))
    assert boot.provenance["inversion"] == "atom"


@pytest.mark.parametrize("channel", [survival.CHANNEL_MISSING, survival.CHANNEL_SKIPPED_MASS])
def test_predictive_mixture_preserves_group_mass_diagnostics(channel):
    values = []
    for options in [{}, dict(mode="Predictive", event_lambda=[1.] * 4, ku_group=[0] * 4)]:
        table = EventTable.from_arrays([0, 1, 0, 0], [.25] * 4, channel=[0, 0, channel, channel],
                                       lambda_basin=1., stratum_id=[0, 0, 1, 1], **options)
        curve = assemble(table, measures.StratifiedAnnual(), levels=[.5], aeps=[.1])
        values.append([curve.non_exceeding_mass[0], curve.unaccounted_mass[0]])
    assert sum(values[0]) >= .5
    np.testing.assert_allclose(values[0], values[1])


def test_a_large_miss_does_not_set_the_scale_for_a_rare_hit():
    for log in [710., 800.]:
        curve = measures.AnnualMaximum(normalization="self-normalized").curve(
            [1., 2., 10.], [5.], [.5], year_log_weights=[log, 0., 0.])
        assert curve.aep_at_level_alternative[0] == pytest.approx(1 / 3)
    prepared = survival.prepare([1., 10.], [1., 1e-200], [0, 0])
    assert survival.tail_effective_sample_size(prepared, [5.])[0] == 1.
    assert measures.simulation_effective_years([1e-200], [1e-200])[0] == pytest.approx(1e200)
    with pytest.raises(ValueError, match="shape"):
        measures.annualize_standard_error([.1, .2], [.1], 1.)


def test_raw_order_statistic_and_weighted_tail_are_separate_reads():
    curve = measures.AnnualMaximum(normalization="self-normalized", inversion="order-statistic").curve(
        [1., 2., 10.], [5.], [.5], year_log_weights=np.log([1., 1., 98.]))
    assert curve.level_at_aep[0] == 2.
    assert curve.aep_at_level[0] == pytest.approx(.98)


@pytest.mark.parametrize("scope,expected", [
    ("fixed-quota-event", measures.StratifiedAnnual), ("fixed-quota-annual", measures.StratifiedAnnual),
    ("iid-event", measures.PoissonEvents), ("nominal-year", measures.AnnualMaximum),
    ("annual-maximum", measures.AnnualMaximum),
])
def test_noncell_measure_dispatch(scope, expected):
    assert isinstance(measures.from_weight_scope(scope), expected)


def test_rare_empirical_counts_retain_finite_log_likelihood():
    law = EmpiricalYearArrivals(1., [0, 1000])
    assert law.count_log_likelihood([1000]) == pytest.approx(1000 * np.log(.002) - np.log(2.), abs=1e-10)
    assert law.count_log_likelihood([1001]) == -np.inf


def test_replicate_rejects_a_total_only_for_a_coupled_count_law():
    from stochastics.transposition.arrivals import WaterYearCoupledArrivals

    law = WaterYearCoupledArrivals(1., [0], [1], [[1], [1]], [2000, 2001], [np.inf])
    measure = measures.PoissonEvents(target_arrivals=law)
    years = CatalogYears.from_storm_years([2000, 2001], [2000, 2001])
    table = EventTable.from_arrays([1., 2.], [1., 1.], year_id=[0, 1], block_id=[0, 1],
                                   synthetic_years=2, weight_scope="iid-event", lambda_basin=1.)
    with pytest.raises(ValueError, match="class likelihoods"):
        ReplicateContext.build(table, measure, years, 0)


def test_integer_year_limits_and_channel_membership():
    for year in [True, .5]:
        with pytest.raises(TypeError, match="year_id"):
            EventTable.from_arrays([1.], [1.], year_id=[year])
    years = [-2**31, 2**31 - 1]
    table = EventTable.from_arrays([1., 1.], [1., 1.], year_id=years, channel=[0, 4])
    assert table.year_id.tolist() == years
    assert table.channel[:, 0].tolist() == [0, 4]
