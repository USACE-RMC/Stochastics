"""Analytic/enumerated worlds and original NOAA records; independent of native implementation.

Statistical worlds validate their stated IID assumptions, not real-basin prediction
or uncertainty coverage. The real record path checks observed empirical statistics.
"""

import itertools
from pathlib import Path

import numpy as np
import pytest
from scipy import stats

from stochastics.postprocess import errors, grids, measures, results
from stochastics.postprocess.assemble import assemble
from stochastics.postprocess.table import CatalogYears, EventTable
from stochastics.postprocess.uncertainty import bootstrap, enforce, ensemble, jackknife
from stochastics.postprocess.uncertainty.beta import beta_limits_at_erl
from stochastics.records import read_ghcn_daily
from stochastics.sampling.annual import accumulate_years, estimate_exceedance


def test_ordinary_and_self_normalized_errors_match_enumerated_year_terms():
    # Strict exceedance at 2: weighted indicators [0, 0, 4, 1].
    ordinary, normalized = errors.importance_sampling_standard_errors([0, 2, 4, 8], [1, 2, 4, 1], [2, 8])
    assert ordinary[0] == pytest.approx(np.sqrt(10.75 / 3) / 2)
    assert normalized[0] == pytest.approx(np.sqrt(5 * (5/8)**2 + 17 * (3/8)**2) / 8)
    assert ordinary[1] == normalized[1] == 0
    assert errors.kish_effective_sample_size([1, 2, 4, 1]) == pytest.approx(64/22)


def test_iid_poisson_exponential_world_recovers_analytic_annual_law():
    # Independent NumPy Poisson/exponential generation; probability of no event
    # above x is exp(-lambda * exp(-x/scale)), including the empty-year atom.
    rng = np.random.default_rng(83119)
    counts = rng.poisson(1.7, 60000)
    values = rng.exponential(3.0, int(counts.sum()))
    years = accumulate_years(counts, values, np.zeros(values.size))
    levels = np.array([0, 1, 3, 6, 12.0])
    estimate = estimate_exceedance(years, levels)
    truth = -np.expm1(-1.7 * np.exp(-levels / 3))
    # Five fixed nodes, six binomial standard deviations: predeclared conservative
    # Monte Carlo acceptance, not a data-fitted tolerance or coverage claim.
    np.testing.assert_array_less(np.abs(estimate["ordinary_is"] - truth),
                                 6 * np.sqrt(truth * (1-truth) / counts.size))
    expected_maxima = np.array([max(row, default=0) for row in np.split(values, np.cumsum(counts)[:-1])])
    np.testing.assert_array_equal(years["maximum"], expected_maxima)
    curve = measures.PoissonEvents().curve(years["maximum"], years["log_weight"], levels, [0.5, 0.1])
    np.testing.assert_allclose(curve.aep_at_level, truth, atol=0.012)


def test_quadrature_is_exact_and_is_not_reported_as_iid_sampling_error():
    value, mass = [0, 2, 5, 9], [0.1, 0.2, 0.3, 0.4]
    curve = measures.EnumeratedPairs().curve(value, mass, 2, [0, 2, 5, 9], [0.5, 0.1])
    np.testing.assert_allclose(curve.aep_at_level, -np.expm1(-2 * np.array([0.9, 0.7, 0.4, 0])))
    np.testing.assert_array_equal(curve.standard_error, np.zeros(4))
    assert measures.from_weight_scope("iid-event").name == "poisson-events"
    assert measures.from_weight_scope("fixed-quota-event").name == "stratified-annual"
    with pytest.raises(ValueError):
        measures.from_weight_scope("enumerated-pair")  # Quadrature is not an IID recipe stream.


def test_ordinate_grids_match_independent_normal_and_log_transforms():
    actual = grids.aep_grid_driver(0.9, 0.001, 13)
    expected = stats.norm.sf(np.linspace(stats.norm.ppf(0.1), stats.norm.ppf(0.999), 13))
    np.testing.assert_allclose(actual, expected, atol=3e-15)
    annual = grids.annual_grid_sst(0.001, 0.5, 13)
    np.testing.assert_allclose(annual, np.geomspace(0.001, 0.5, 13), rtol=2e-14)
    np.testing.assert_allclose(grids.per_storm_grid(annual, 2), -np.log1p(-annual) / 2, rtol=2e-14)


def test_beta_probability_transform_matches_scipy_without_claiming_coverage():
    measure = measures.EnumeratedPairs()
    curve = measure.curve([0, 2, 5, 9], [0.1, 0.2, 0.3, 0.4], 2, [0, 2, 5], [0.5, 0.1])
    aeps = np.array([0.1, 0.05, 0.01])
    product = beta_limits_at_erl(curve, measure, erl_years=40, aeps=aeps, level=0.9,
                                 erl_provenance="Explicit hypothetical input; not estimated")
    # The annual-scale order-statistic law of 40 maxima: Beta(41 (1 - p), 41 p) on the annual non-exceedance.
    lo, hi = stats.beta.ppf(0.05, 41*(1-aeps), 41*aeps), stats.beta.ppf(0.95, 41*(1-aeps), 41*aeps)
    np.testing.assert_allclose(product.lower_probability, lo, atol=2e-10)
    np.testing.assert_allclose(product.upper_probability, hi, atol=2e-10)
    np.testing.assert_allclose(product.aep_common, 1 - lo, atol=2e-10)
    assert product.erl_years == 40


def test_year_resampling_law_matches_enumeration_and_arch_iid():
    arch = pytest.importorskip("arch.bootstrap")  # the test extra pins it
    # All 3^3 equally likely draws. Zero-storm years remain in the universe.
    values = np.array([0.0, 1.0, 4.0])
    enumerated = np.array([values[list(draw)].mean() for draw in itertools.product(range(3), repeat=3)])
    native = values[bootstrap.draw_years(719, 20000, 3)].mean(axis=1)
    independent = arch.IIDBootstrap(values, seed=921).apply(np.mean, reps=20000).ravel()
    for sample in (native, independent):
        assert sample.mean() == pytest.approx(enumerated.mean(), abs=0.04)
        assert sample.var() == pytest.approx(enumerated.var(), abs=0.04)
        assert np.mean(sample == 0) == pytest.approx(1/27, abs=0.006)


def test_bootstrap_rate_and_survival_from_literal_year_counts():
    table = EventTable.from_arrays([2, 8], [0.5, 0.5], storm_id=[0, 1], lambda_basin=2/3)
    years = CatalogYears.from_storm_years([2000, 2001, 2002], [2000, 2001])
    result = bootstrap.year_block_bootstrap(table, measures.EnumeratedPairs(), years,
                                            levels=[0, 2, 8], aeps=[0.1], seed=41, n_replicates=128, level=0.95)
    counts = result.multiplicities
    np.testing.assert_allclose(result.rates, (counts[:, 0] + counts[:, 1]) / 3)
    np.testing.assert_allclose(result.aep_at_level[:, 0], -np.expm1(-(counts[:, 0] + counts[:, 1])/3))
    np.testing.assert_allclose(result.aep_at_level[:, 1], -np.expm1(-counts[:, 1]/3))
    np.testing.assert_array_equal(result.aep_at_level[:, 2], np.zeros(128))
    np.testing.assert_allclose(result.lower, np.quantile(result.level_at_aep, 0.025, axis=0, method="linear"))
    np.testing.assert_allclose(result.upper, np.quantile(result.level_at_aep, 0.975, axis=0, method="linear"))


def test_circular_deletions_and_influence_use_literal_exceedance_counts():
    values = np.arange(1, 9, dtype=float)
    table = EventTable.from_arrays(values, np.full(8, 1/8), storm_id=np.arange(8), lambda_basin=1)
    years = CatalogYears.from_storm_years(range(2000, 2008), range(2000, 2008))
    aeps = [0.3, 0.1]
    result = jackknife.circular_jackknife(table, measures.EnumeratedPairs(), years, aeps=aeps, d=3, experimental=True)
    expected = []
    for start in range(8):
        kept = [v for j, v in enumerate(values) if j not in {(start+k) % 8 for k in range(3)}]
        expected.append([next(v for v in kept if -np.expm1(-sum(x > v for x in kept)/5) <= p) for p in aeps])
    np.testing.assert_array_equal(result.deletions, expected)
    influence = jackknife.influence(table, measures.EnumeratedPairs(), years, aeps=aeps)
    np.testing.assert_allclose(influence.influence.sum(axis=0), 0, atol=1e-12)


def test_limit_enforcement_preserves_unavailable_nodes_and_input_order():
    low, high = enforce.enforce_limits([0.01, 0.5, 0.1, 0.05], [1, 2, np.nan, 4], [5, 3, 9, 8], ceiling=6)
    np.testing.assert_allclose(low, [4, 2, np.nan, 4], equal_nan=True)
    np.testing.assert_allclose(high, [6, 3, np.nan, 6], equal_nan=True)


def test_realization_summaries_against_literal_means_and_type7_quantiles():
    aeps = np.array([[0.2, 0.1], [0.4, 0.2], [0.6, 0.3], [0.8, 0.4]])
    levels = np.array([[1, 10], [2, 20], [3, 30], [4, 40]])
    summary = ensemble.summarize_curves(aeps, levels)
    np.testing.assert_allclose(summary["mean_aep"], [0.5, 0.25])
    np.testing.assert_allclose(summary["mean_of_levels"], [2.5, 25])
    np.testing.assert_allclose(summary["p05"], [1.15, 11.5])
    np.testing.assert_allclose(summary["p95"], [3.85, 38.5])


def test_predictive_groups_mix_annual_probabilities_before_inverting():
    # Equal-mass scenarios with rates 1 and 3. At x=2 each has half its
    # response mass above x. Mixing rates first would incorrectly give 1-exp(-1).
    table = EventTable.from_arrays([1, 5, 1, 5], [0.25]*4, event_lambda=[1, 1, 3, 3],
                                   ku_group=[0, 0, 1, 1], mode="Predictive")
    curve = assemble(table, measures.StratifiedAnnual(), levels=[2], aeps=[0.1])
    assert curve.aep_at_level[0, 0] == pytest.approx((-np.expm1(-0.5) - np.expm1(-1.5))/2)
    assert abs(curve.aep_at_level[0, 0] - (-np.expm1(-1))) > 0.04


def test_real_noaa_complete_year_maxima_to_independently_read_results(tmp_path):
    # No gaps are filled. Only whole calendar years with every observed daily
    # precipitation value present are used; no claim of IID real-world years.
    source = Path(__file__).resolve().parents[1] / "fixtures/records/real/USW00003927.dly"
    record = read_ghcn_daily(source, start="2010-01-01", end="2023-12-31")
    year_ids = record.dates.astype("datetime64[Y]")
    maxima = []
    for year in np.unique(year_ids):
        selected = record["prcp"][year_ids == year]
        expected_days = int((year + np.timedelta64(1, "Y")).astype("datetime64[D]").astype(int)
                            - year.astype("datetime64[D]").astype(int))
        if selected.size == expected_days and np.isfinite(selected).all():
            maxima.append(float(max(selected)))
    assert len(maxima) >= 8
    levels = [0, 25, 50, 100, 200]
    table = EventTable.from_arrays(maxima, np.ones(len(maxima)), year_id=np.arange(len(maxima)),
                                   synthetic_years=len(maxima), weight_scope="annual-maximum",
                                   targets=["USW00003927/annual-max-daily-mm"])
    curve = assemble(table, measures.AnnualMaximum(), levels=levels, aeps=[0.5, 0.1])
    expected = [sum(v > x for v in maxima) / len(maxima) for x in levels]
    np.testing.assert_allclose(curve.aep_at_level[0], expected)
    ordinary, normalized = errors.importance_sampling_standard_errors(maxima, np.ones(len(maxima)), levels)
    p = np.asarray(expected)
    np.testing.assert_allclose(ordinary, np.sqrt(p * (1-p)/(len(maxima)-1)))
    np.testing.assert_allclose(normalized, np.sqrt(p * (1-p)/len(maxima)))
    # Treat the observed values as a finite empirical population with exact
    # equal mass; this tests stratified/survival arithmetic, not IID rain years.
    empirical = EventTable.from_arrays(maxima, np.full(len(maxima), 1/len(maxima)))
    fixed = assemble(empirical, measures.StratifiedAnnual(), levels=levels, aeps=[0.5, 0.1])
    np.testing.assert_allclose(fixed.aep_at_level[0], expected)
    # Two explicitly artificial response scenarios over the unchanged observations.
    # Their equal weights are input scenario weights, not estimated probabilities.
    scenario = EventTable.from_arrays(np.r_[maxima, np.asarray(maxima)*2],
                                      np.full(2*len(maxima), 1/len(maxima)),
                                      realization_id=np.repeat([0, 1], len(maxima)), mode="FullUncertainty")
    combined = assemble(scenario, measures.StratifiedAnnual(), levels=levels, aeps=[0.5, 0.1])
    expected_scenario = [(sum(v > x for v in maxima) + sum(2*v > x for v in maxima))/(2*len(maxima))
                         for x in levels]
    np.testing.assert_allclose(combined.aep_at_level[0], expected_scenario)
    raw_low, raw_high = combined.summaries["p05"][0], combined.summaries["p95"][0]
    lo, hi = enforce.enforce_limits([0.5, 0.1], raw_low, raw_high, ceiling=2*max(maxima))
    assert np.all(lo <= hi) and np.all(np.diff(lo) >= 0) and np.all(np.diff(hi) >= 0)
    files = results.write_frequency_curves(tmp_path / "observed", results.curves_table(curve),
                                          results.metadata_for(curve, table))
    import duckdb
    with duckdb.connect() as reader:
        rows = reader.execute("SELECT x, value, ess_annual, flags FROM read_parquet(?) WHERE axis = 'aep-at-level' ORDER BY x",
                              [str(files[0])]).fetchall()
    np.testing.assert_allclose([r[1] for r in rows], expected)
    assert all(np.isnan(r[2]) and r[3] & errors.FLAG_ESS_ANNUAL_UNAVAILABLE for r in rows)


def test_real_noaa_year_blocks_feed_annual_accumulation_and_generated_grids():
    # Daily observations are year-block inputs for arithmetic validation only;
    # daily counts are not claimed to be Poisson storm counts or independent years.
    source = Path(__file__).resolve().parents[1] / "fixtures/records/real/USW00003927.dly"
    record = read_ghcn_daily(source, start="2010-01-01", end="2023-12-31")
    year_ids = record.dates.astype("datetime64[Y]")
    blocks = []
    for year in np.unique(year_ids):
        values = record["prcp"][year_ids == year]
        days = int((year + np.timedelta64(1, "Y")).astype("datetime64[D]").astype(int)
                   - year.astype("datetime64[D]").astype(int))
        if values.size == days and np.isfinite(values).all():
            blocks.append(values)
    assert len(blocks) >= 8
    values = np.concatenate(blocks)
    years = accumulate_years([len(b) for b in blocks], values, np.zeros(values.size))
    expected_maxima = np.array([max(b) for b in blocks])
    np.testing.assert_array_equal(years["maximum"], expected_maxima)
    np.testing.assert_array_equal(years["counts"], [len(b) for b in blocks])
    np.testing.assert_array_equal(years["log_weight"], np.zeros(len(blocks)))
    low, high = min(expected_maxima), max(expected_maxima)
    levels = grids.level_grid_driver(low, high, 8)
    edges = np.linspace(low, high, 9)
    np.testing.assert_allclose(levels, (edges[:-1]+edges[1:])/2, rtol=2e-15)
    aeps = grids.aep_grid_driver(0.9, 0.01, 7)
    np.testing.assert_allclose(aeps, stats.norm.sf(np.linspace(stats.norm.ppf(0.1), stats.norm.ppf(0.99), 7)), atol=3e-15)
    estimate = estimate_exceedance(years, levels)
    expected = np.array([sum(v > x for v in expected_maxima)/len(blocks) for x in levels])
    np.testing.assert_allclose(estimate["ordinary_is"], expected)
    np.testing.assert_allclose(estimate["self_normalized_is"], expected)
    np.testing.assert_allclose(estimate["standard_error"], np.sqrt(expected*(1-expected)/(len(blocks)-1)))
    table = EventTable.from_arrays(years["maximum"], np.ones(len(blocks)), year_id=np.arange(len(blocks)),
                                   synthetic_years=len(blocks), weight_scope="annual-maximum")
    curve = assemble(table, measures.AnnualMaximum(), levels=levels, aeps=aeps)
    np.testing.assert_allclose(curve.aep_at_level[0], expected)
