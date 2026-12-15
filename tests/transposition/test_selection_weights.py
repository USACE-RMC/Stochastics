"""Per-storm selection weights: closed forms and invariants on small synthetic catalogs.

A selection-weighted catalog (``StormCatalog.with_selection_weights``) selects storm ``j`` with probability
``q_j = a_j s_j / sum(a s)`` and keeps every storm's date, field and exposure. The tests pin that unit weights
reproduce the unweighted catalog bit for bit, that a constant rescaling of ``s`` changes nothing, that the normalization
``sum a s = sum a`` keeps the record-count rate, that the pair masses are the law ``q`` and sum to 1, the truncation and
calibration closed forms, the fingerprint binding, the seasonal fit's moments, the Monte Carlo storm frequencies, the
caps, and the refusals of the uncertainty methods the weights make ill-defined.
"""

from __future__ import annotations

import math
import pickle
from datetime import datetime, timedelta

import numpy as np
import pytest

from stochastics.catalog import CatalogStorm, StormCatalog
from stochastics.catalog.seasonal import fit_seasonal_selection_weights, harmonic_features
from stochastics.catalog.stratification import StormCatalogStratification
from stochastics.geometry import CellWeightMask, Grid, valid_placements
from stochastics.random import MersenneTwister, derive_seed
from stochastics.transposition.analyzer import StormTranspositionAnalyzer
from stochastics.transposition.depth_table import TranspositionDepthTable
from stochastics.transposition.enumeration import (
    TranspositionEnumeration,
    pair_weights,
    pooled_exceedance,
    step_exceedance,
)
from stochastics.transposition.kernels import ResponseKernels
from stochastics.transposition.rate import ArrivalRateCalibrator
from stochastics.transposition.selection import build_selection_table, search_cumulative

ROW = Grid(0.0, 0.0, 1.0, 1.0, 1, 4, "TEST")
"""A 1 x 4 grid: a one-cell watershed has four placements over the full-grid domain."""

WATERSHED = CellWeightMask(ROW, [0], [1.0], 1.0)
DOMAIN = CellWeightMask(ROW, range(4), [1.0] * 4, 4.0)


def _storm(values: list[float], date: datetime, years: float, source: float | None = None) -> CatalogStorm:
    """A one-step storm whose 1 x 4 footprint holds the given depths (its four placement depths)."""
    block = np.array([[values]], dtype=np.float32)
    return CatalogStorm(block, 0, 0, 1.0, date, 0, 0, max(values) if source is None else source, years)


def toy_catalog(rate: float | None = None, years: tuple[float, ...] = (10.0, 10.0, 10.0, 10.0)) -> StormCatalog:
    """Storm j (1..4) with placement depths {j, j, 0, 0}: storms 1-2 dated day 15, storms 3-4 day 196."""
    days = (15, 15, 196, 196)
    storms = [_storm([float(j), float(j), 0.0, 0.0], datetime(2000, 1, 1) + timedelta(days=days[j - 1] - 1) +
                     timedelta(hours=j), years[j - 1]) for j in (1, 2, 3, 4)]
    if rate is None:
        return StormCatalog(ROW, storms, 10.0, 24.0, 24.0)
    return StormCatalog(ROW, storms, 10.0, 24.0, 24.0, arrival_rate=rate, arrival_rate_source="user_specified")


def analyzer_for(catalog: StormCatalog) -> StormTranspositionAnalyzer:
    """A bound analyzer over the 1 x 4 world (basin hit probability setting 1)."""
    analyzer = StormTranspositionAnalyzer(events_per_stratum=200, synthetic_years=200, min_annual_aep=0.01,
                                          max_annual_aep=0.5, aep_grid_nodes=10, prng_seed=20261029)
    analyzer.bind_storm_catalog(catalog)
    analyzer.bind_geometry(WATERSHED, DOMAIN)
    return analyzer


def kernels_for(catalog: StormCatalog) -> ResponseKernels:
    """Prepared kernels over the 1 x 4 world."""
    return ResponseKernels(catalog, WATERSHED, valid_placements(WATERSHED, DOMAIN)).prepare()


def _bits(values: object) -> bytes:
    return np.asarray(values, dtype=np.float64).tobytes()


# -- unit weights are the unweighted catalog ------------------------------------------------------

def test_unit_weights_reproduce_the_unweighted_catalog_bit_for_bit() -> None:
    base = toy_catalog(years=(10.0, 20.0, 10.0, 40.0))
    for unit in (base.with_selection_weights(None), base.with_selection_weights([1.0] * 4, source="unit")):
        assert not unit.has_selection_weights and unit.selection_weight_source is None
        assert unit.content_fingerprint == base.content_fingerprint
        assert unit.precipitation_fingerprint == base.precipitation_fingerprint
        assert unit.rainfall_fingerprint == base.rainfall_fingerprint
        assert _bits([unit.selection_sum]) == _bits([base.exposure_sum])
        assert _bits(build_selection_table(unit, [0, 1, 2, 3])) == _bits(build_selection_table(base, [0, 1, 2, 3]))
        assert _bits(TranspositionDepthTable.create(kernels_for(unit)).nominal_probabilities) == \
            _bits(TranspositionDepthTable.create(kernels_for(base)).nominal_probabilities)
        assert _bits(TranspositionEnumeration.enumerate(kernels_for(unit)).exceedance_masses([0.5, 1.0, 2.5])) == \
            _bits(TranspositionEnumeration.enumerate(kernels_for(base)).exceedance_masses([0.5, 1.0, 2.5]))
    assert np.all(base.selection_weights == 1.0)
    assert _bits(base.selection_probabilities) == _bits([1.0 / y / base.exposure_sum for y in (10.0, 20.0, 10.0, 40.0)])


def test_unit_weights_reproduce_the_calibration_bit_for_bit() -> None:
    base = toy_catalog(rate=0.4)
    unit = base.with_selection_weights(np.ones(4), source="unit")
    calibrator = ArrivalRateCalibrator(anchor_return_periods=[5.0, 10.0], anchor_depths=[1.5, 2.5])
    first, second = calibrator.calibrate(analyzer_for(base)), calibrator.calibrate(analyzer_for(unit))
    assert first.to_dict() == second.to_dict()


# -- scale invariance and the normalization ------------------------------------------------

def test_scale_invariance_of_q_masses_and_the_calibrated_rate() -> None:
    weights = np.array([0.5, 1.0, 2.0, 3.0])
    catalog = toy_catalog(rate=0.4)
    one, seven = catalog.with_selection_weights(weights, "s"), catalog.with_selection_weights(7.0 * weights, "7s")
    np.testing.assert_allclose(seven.selection_probabilities, one.selection_probabilities, rtol=1e-15, atol=0.0)
    np.testing.assert_allclose(TranspositionDepthTable.create(kernels_for(seven)).nominal_probabilities,
                               TranspositionDepthTable.create(kernels_for(one)).nominal_probabilities, rtol=1e-15)
    calibrator = ArrivalRateCalibrator(anchor_return_periods=[5.0, 10.0], anchor_depths=[1.5, 2.5])
    assert calibrator.calibrate(analyzer_for(seven)).calibrated_rate == pytest.approx(
        calibrator.calibrate(analyzer_for(one)).calibrated_rate, rel=1e-15)


def test_normalization_keeps_the_record_count_rate_and_coherence() -> None:
    base = toy_catalog(years=(10.0, 20.0, 10.0, 40.0))
    weighted = base.with_selection_weights([3.0, 1.0, 0.25, 2.0], source="fit")
    assert weighted.selection_sum == pytest.approx(base.exposure_sum, rel=1e-15)
    assert sum(1.0 / s.exposure_years * w for s, w in zip(weighted.storms, weighted.selection_weights)) == \
        pytest.approx(base.exposure_sum, rel=1e-15)
    assert weighted.exposure_sum == base.exposure_sum
    assert weighted.operative_arrival_rate == base.operative_arrival_rate
    assert _bits([weighted.rate_coherence_delta]) == _bits([base.rate_coherence_delta])
    assert weighted.arrival_rate_source == "record_count" and weighted.selection_weight_source == "fit"
    # The ratios are kept: q_j proportional to a_j s_j.
    raw = np.array([3.0 / 10, 1.0 / 20, 0.25 / 10, 2.0 / 40])
    np.testing.assert_allclose(weighted.selection_probabilities, raw / raw.sum(), rtol=1e-15)
    # Idempotent: the normalized weights are kept bit for bit, and so is the fingerprint.
    again = base.with_selection_weights(weighted.selection_weights, source="again")
    assert _bits(again.selection_weights) == _bits(weighted.selection_weights)
    assert again.content_fingerprint == weighted.content_fingerprint
    # Derived catalogs carry the weights; pickling round-trips them.
    rated = weighted.with_arrival_rate(0.3, "calibrated")
    assert _bits(rated.selection_weights) == _bits(weighted.selection_weights)
    restored = pickle.loads(pickle.dumps(weighted))
    assert restored.content_fingerprint == weighted.content_fingerprint
    assert restored.selection_weight_source == "fit"


def test_selection_weight_arguments_are_validated() -> None:
    base = toy_catalog()
    for bad in ([1.0, 1.0, 1.0], [1.0, 0.0, 1.0, 1.0], [1.0, -1.0, 1.0, 1.0], [1.0, math.nan, 1.0, 1.0],
                [1.0, math.inf, 1.0, 1.0]):
        with pytest.raises(ValueError):
            base.with_selection_weights(bad, source="x")
    with pytest.raises(ValueError, match="provenance"):
        base.with_selection_weights([1.0, 2.0, 1.0, 1.0])
    with pytest.raises(TypeError):
        base.with_selection_weights("weights", source="x")


# -- the pair masses --------------------------------------------------------------------------

def test_pair_masses_sum_to_one_and_the_ladder_matches_the_pooled_step_function() -> None:
    catalog = toy_catalog(years=(10.0, 20.0, 10.0, 40.0)).with_selection_weights([3.0, 1.0, 0.25, 2.0], "fit")
    kernels = kernels_for(catalog)
    table = TranspositionDepthTable.create(kernels)
    assert float(np.sum(table.nominal_probabilities)) == pytest.approx(1.0, abs=1e-15)
    enumeration = TranspositionEnumeration.enumerate(kernels)
    counts = np.diff(enumeration.segment_offsets)
    weights = pair_weights(counts, catalog.selection_probabilities)
    assert float(np.sum(weights * counts)) == pytest.approx(1.0, abs=1e-15)
    depth_arrays = [enumeration.segment(j)[0] for j in range(4)]
    z_desc, cumulative = pooled_exceedance(depth_arrays, weights)
    levels = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 4.5])
    np.testing.assert_allclose(enumeration.exceedance_masses(levels), step_exceedance(z_desc, cumulative, levels),
                               rtol=0.0, atol=1e-15)
    # The closed form: S(z) = sum_j q_j * #{depths >= z} / 4.
    q = catalog.selection_probabilities
    for z in levels:
        expected = sum(q[j] * (sum(1 for d in (j + 1, j + 1, 0, 0) if d >= z) / 4.0) for j in range(4))
        assert enumeration.exceedance_mass(float(z)) == pytest.approx(expected, abs=1e-15)
        assert table.survival(float(z), "inclusive") == pytest.approx(expected, abs=1e-15)


def test_step_exceedance_declares_its_tie_convention() -> None:
    z_desc, cumulative = pooled_exceedance([np.array([1.0, 2.0, 2.0, 3.0])], np.array([0.25]))
    assert step_exceedance(z_desc, cumulative, np.array([2.0])).tolist() == [0.75]
    assert step_exceedance(z_desc, cumulative, np.array([2.0]), "strict").tolist() == [0.25]
    assert step_exceedance(z_desc, cumulative, np.array([2.5]), "strict").tolist() == \
        step_exceedance(z_desc, cumulative, np.array([2.5])).tolist()
    with pytest.raises(ValueError):
        step_exceedance(z_desc, cumulative, np.array([2.0]), "above")


# -- calibration --------------------------------------------------------------------

def test_calibration_closed_form_with_both_conventions_at_a_tied_anchor() -> None:
    weights = np.array([1.0, 1.0, 4.0, 4.0])
    catalog = toy_catalog(rate=4.0).with_selection_weights(weights, "two-season")
    q = catalog.selection_probabilities
    np.testing.assert_allclose(q, [0.1, 0.1, 0.4, 0.4], rtol=1e-15)
    periods, depths = [2.0, 5.0, 10.0], [0.5, 2.5, 3.5]
    # S_s(Q) = sum_j q_j * #{depth > Q} / 4 (no ties at these anchors).
    severities = [sum(q[j] * (2 if j + 1 > d else 0) / 4.0 for j in range(4)) for d in depths]
    expected = sorted(-math.log1p(-1.0 / t) / s for t, s in zip(periods, severities))[1]
    for convention in ("strict", "inclusive"):
        record = ArrivalRateCalibrator(anchor_return_periods=periods, anchor_depths=depths,
                                       exceedance_convention=convention).calibrate(analyzer_for(catalog))
        np.testing.assert_allclose(record.anchor_severities, severities, rtol=1e-15)
        assert record.calibrated_rate == pytest.approx(expected, rel=1e-14)
    # A tied anchor (Q = 3, an enumerated depth): strict counts storm 4 only, inclusive storms 3 and 4.
    tied = {convention: ArrivalRateCalibrator(anchor_return_periods=[10.0], anchor_depths=[3.0],
                                              exceedance_convention=convention).calibrate(analyzer_for(catalog))
            for convention in ("strict", "inclusive")}
    assert tied["strict"].anchor_severities[0] == pytest.approx(q[3] * 0.5, rel=1e-15)
    assert tied["inclusive"].anchor_severities[0] == pytest.approx((q[2] + q[3]) * 0.5, rel=1e-15)
    # The pooled step function reproduces either convention when it is named.
    enumeration = TranspositionEnumeration.enumerate(kernels_for(catalog))
    counts = np.diff(enumeration.segment_offsets)
    z_desc, cumulative = pooled_exceedance([enumeration.segment(j)[0] for j in range(4)], pair_weights(counts, q))
    for convention, record in tied.items():
        assert step_exceedance(z_desc, cumulative, np.array([3.0]), convention)[0] == pytest.approx(
            record.anchor_severities[0], abs=1e-15)


def test_the_fit_is_rate_free_and_the_rate_is_lambda_over_severity() -> None:
    days = [15, 15, 196, 196]
    observed = [15, 196, 196]
    fits = []
    for rate in (0.4, 2.5):
        catalog = toy_catalog(rate=rate)
        enumeration = TranspositionEnumeration.enumerate(kernels_for(catalog))
        # The baseline share a_j u_j(z0) at z0 = 1.5 (storms 2-4 above it): the rate never enters.
        baseline = [catalog.selection_rate(j) * enumeration.count_at_or_above(j, 1.5000001) / 4.0 for j in range(4)]
        fits.append(fit_seasonal_selection_weights(days, baseline, observed))
    assert _bits(fits[0].weights) == _bits(fits[1].weights)
    catalog = toy_catalog(rate=0.4).with_selection_weights(fits[0].weights, fits[0].source("fit"))
    q = catalog.selection_probabilities
    severity = sum(q[j] * (2 if j + 1 > 2.5 else 0) / 4.0 for j in range(4))
    record = ArrivalRateCalibrator(anchor_return_periods=[10.0], anchor_depths=[2.5]).calibrate(analyzer_for(catalog))
    assert record.calibrated_rate == pytest.approx(-math.log1p(-0.1) / severity, rel=1e-12)
    scaled = toy_catalog(rate=0.4).with_selection_weights(7.0 * fits[0].weights, "7s")
    assert ArrivalRateCalibrator(anchor_return_periods=[10.0], anchor_depths=[2.5]).calibrate(
        analyzer_for(scaled)).calibrated_rate == pytest.approx(record.calibrated_rate, rel=1e-15)


def test_truncation_invariance_under_weights() -> None:
    # Storm j has depths {j, j, 0, 0}; the top four by source depth carry every exceedance above 4.5.
    storms = [_storm([float(j), float(j), 0.0, 0.0], datetime(2000, 1, j), 10.0) for j in range(1, 9)]
    catalog = StormCatalog(ROW, storms, 10.0, 24.0, 24.0, arrival_rate=0.8, arrival_rate_source="user_specified")
    weights = np.array([0.5, 2.0, 1.0, 3.0, 0.25, 1.5, 4.0, 0.75])
    weighted = catalog.with_selection_weights(weights, "fit")
    truncated = weighted.truncate_to_top(4)
    share = float(np.sum(weights[4:]) / np.sum(weights))
    assert truncated.arrival_rate == pytest.approx(weighted.arrival_rate * share, rel=1e-15)
    np.testing.assert_allclose(truncated.selection_probabilities, weights[4:] / np.sum(weights[4:]), rtol=1e-15)
    calibrator = ArrivalRateCalibrator(anchor_return_periods=[5.0, 10.0], anchor_depths=[5.5, 6.5])
    full = calibrator.calibrate(analyzer_for(weighted)).calibrated_rate
    kept = calibrator.calibrate(analyzer_for(truncated)).calibrated_rate
    assert kept == pytest.approx(full * share, rel=1e-14)
    # A weighted record-count catalog has no exact truncation; full width is the identity.
    record_count = StormCatalog(ROW, storms, 10.0, 24.0, 24.0).with_selection_weights(weights, "fit")
    with pytest.raises(ValueError, match="truncated"):
        record_count.truncate_to_top(4)
    assert record_count.truncate_to_top(8).content_fingerprint == record_count.content_fingerprint


def test_the_fingerprint_and_calibration_binding_change_with_the_weights() -> None:
    catalog = toy_catalog(rate=0.4)
    one = catalog.with_selection_weights([1.0, 1.0, 4.0, 4.0], "a")
    two = catalog.with_selection_weights([1.0, 1.0, 2.0, 2.0], "b")
    same = catalog.with_selection_weights([2.0, 2.0, 8.0, 8.0], "c")
    fingerprints = {catalog.content_fingerprint, one.content_fingerprint, two.content_fingerprint}
    assert len(fingerprints) == 3
    assert same.content_fingerprint == one.content_fingerprint  # normalized: the same law, the same content
    assert one.rainfall_fingerprint == catalog.rainfall_fingerprint
    calibrator = ArrivalRateCalibrator(anchor_return_periods=[10.0], anchor_depths=[2.5])
    record = calibrator.calibrate(analyzer_for(one))
    assert record.catalog_fingerprint == one.content_fingerprint
    assert record.context_fingerprint != calibrator.calibrate(analyzer_for(two)).context_fingerprint
    assert record.apply_to(one).arrival_rate == record.calibrated_rate
    with pytest.raises(RuntimeError):
        record.apply_to(two)
    with pytest.raises(RuntimeError):
        record.apply_to(catalog)


# -- the seasonal fit -------------------------------------------------------------------------

def test_two_season_fit_recovers_the_closed_form_ratio() -> None:
    fit = fit_seasonal_selection_weights([15, 15, 196, 196], [0.5, 0.5, 0.25, 0.25], [15, 196, 196])
    assert float(fit.weights[2] / fit.weights[0]) == pytest.approx(4.0, rel=1e-10)
    assert float(fit.weights[1] / fit.weights[0]) == pytest.approx(1.0, rel=1e-14)
    assert float(np.sum(fit.shares[2:])) == pytest.approx(2.0 / 3.0, rel=1e-12)


def test_the_fit_reproduces_the_four_harmonic_moments() -> None:
    rng = np.random.default_rng(20261029)
    days = rng.uniform(0.0, 365.0, 200)
    baseline = rng.uniform(0.1, 1.0, 200)
    observed = np.concatenate([rng.normal(150.0, 40.0, 120), rng.normal(300.0, 30.0, 45)]) % 365.0
    fit = fit_seasonal_selection_weights(days, baseline, observed)
    target = harmonic_features(observed).mean(axis=0)
    np.testing.assert_allclose(fit.target_moments, target, rtol=0.0, atol=1e-15)
    shares = baseline * fit.weights / np.sum(baseline * fit.weights)
    np.testing.assert_allclose(shares @ harmonic_features(days), target, rtol=0.0, atol=1e-11)
    np.testing.assert_allclose(fit.weight(days), fit.weights, rtol=1e-15)
    with pytest.raises(ValueError, match="convex hull"):
        fit_seasonal_selection_weights([10.0, 20.0], [1.0, 1.0], [200.0])


# -- Monte Carlo storm frequencies -------------------------------------------------------------------

def test_monte_carlo_storm_frequencies_converge_to_q() -> None:
    storms = [_storm([1.0, 1.0, 0.0, 0.0], datetime(2000, 1, 1 + j), years) for j, years in
              enumerate((10.0, 20.0, 10.0, 40.0, 15.0))]
    catalog = StormCatalog(ROW, storms, 10.0, 24.0, 24.0).with_selection_weights([0.2, 3.0, 1.0, 5.0, 0.5], "fit")
    table = build_selection_table(catalog, np.arange(5))
    rng = MersenneTwister(97)
    draws = 200000
    counts = np.zeros(5)
    for _ in range(draws):
        counts[search_cumulative(table, rng.next_double() * float(table[-1]))] += 1
    expected = draws * catalog.selection_probabilities
    chi_square = float(np.sum((counts - expected) ** 2 / expected))
    assert chi_square < 18.47  # the 0.999 quantile of chi-square with 4 degrees of freedom
    # The stratum masses are the weighted shares of the law q.
    stratification = StormCatalogStratification(catalog, 2)
    for s in range(2):
        members = stratification.storms_in_stratum(s)
        assert stratification.stratum_masses[s] == pytest.approx(float(np.sum(catalog.selection_probabilities[members])),
                                                               abs=1e-15)


# -- a direct weighted run against the exact law and against importance weights ------------------

def test_direct_weighted_run_matches_the_exact_severity_and_the_importance_estimate() -> None:
    storms = [_storm([float(j), float(j) / 2.0, 0.0, 0.0], datetime(2000, 1, 1 + j), 10.0) for j in range(1, 11)]
    base = StormCatalog(ROW, storms, 10.0, 24.0, 24.0, arrival_rate=1.0, arrival_rate_source="user_specified")
    weights = np.linspace(0.3, 3.0, 10)
    weighted = base.with_selection_weights(weights, "tilt")
    q, p = weighted.selection_probabilities, base.selection_probabilities
    level = 4.25
    # u_j(x) = #{j, j/2 > x} / 4.
    exact = sum(q[j - 1] * (int(j > level) + int(j / 2.0 > level)) / 4.0 for j in range(1, 11))
    hits = 40000
    calibrator = ArrivalRateCalibrator(method="monte_carlo", simulated_hits=hits, verification_years=50,
                                       anchor_return_periods=[10.0], anchor_depths=[level], prng_seed=11)
    direct = calibrator.calibrate(analyzer_for(weighted)).anchor_severities[0]
    standard_error = math.sqrt(exact * (1.0 - exact) / hits)
    assert abs(direct - exact) < 3.0 * standard_error
    # Ordinary importance sampling on the unweighted hit sample: w_j = q_j / p_j, E_p[w] = 1 exactly.
    sample = calibrator._simulate_hits(base, kernels_for(base))
    # Recover each hit's storm from the sampler's own stream (the storms stream is independent of placements).
    table = build_selection_table(base, np.arange(10))
    rng = MersenneTwister(derive_seed(11, "CalibrationStorms"))
    storms_drawn = np.array([search_cumulative(table, rng.next_double() * float(table[-1])) for _ in range(hits)])
    ratio = (q / p)[storms_drawn]
    estimate = float(np.mean(ratio * (sample > level)))
    spread = float(np.std(ratio * (sample > level))) / math.sqrt(hits)
    assert abs(estimate - exact) < 3.0 * spread
    assert float(np.mean(ratio)) == pytest.approx(1.0, abs=4.0 * float(np.std(ratio)) / math.sqrt(hits))


# -- the caps and the refused diagnostics ------------------------------------------------------

def test_caps_carry_the_weights_and_the_beta_ceiling_is_refused() -> None:
    base = toy_catalog(rate=0.4)
    weights = np.array([1.0, 1.0, 1.0, 0.5])  # j* = storm 4 (the deepest), down-weighted to 0.5 before normalization
    weighted = base.with_selection_weights(weights, "winter")
    plain, tilted = analyzer_for(base).compute_diagnostics(), analyzer_for(weighted).compute_diagnostics()
    p = tilted.basin_hit_probability_geometric
    assert p == 0.25
    s_star = weighted.selection_weight(3)
    q_star = weighted.selection_probabilities[3]
    assert q_star == pytest.approx(0.5 / 3.5, rel=1e-15)
    assert tilted.weighted_return_period_cap == pytest.approx(1.0 / (weighted.arrival_rate * p * q_star), rel=1e-15)
    assert tilted.exposure_window_return_period_cap == pytest.approx(10.0 / (s_star * p), rel=1e-15)
    assert tilted.weighted_floor_aep == pytest.approx(weighted.arrival_rate * p * q_star, rel=1e-15)
    assert tilted.return_period_cap_point == plain.return_period_cap_point == 10.0 / p
    assert _bits([tilted.c_geom_empirical]) == _bits([plain.c_geom_empirical])
    assert tilted.c_geom_storm_index == plain.c_geom_storm_index == 3
    assert _bits(tilted.per_storm_best_depths) == _bits(plain.per_storm_best_depths)
    for name in ("beta_ceiling_mean", "beta_ceiling_median", "beta_ceiling_lower05", "beta_ceiling_upper95"):
        assert math.isnan(getattr(tilted, name)) and math.isfinite(getattr(plain, name))
    # Unit weights: the unweighted diagnostics bit for bit.
    unit = analyzer_for(base.with_selection_weights(np.ones(4), "unit")).compute_diagnostics()
    assert _bits([unit.weighted_return_period_cap, unit.weighted_floor_aep, unit.beta_ceiling_mean]) == \
        _bits([plain.weighted_return_period_cap, plain.weighted_floor_aep, plain.beta_ceiling_mean])


# -- the exposure methods that assume equal storm probabilities refuse the weights -------------------

def test_catalog_exposure_refuses_a_weighted_catalog() -> None:
    from stochastics.uncertainty.beta_intervals import from_curve
    from stochastics.uncertainty.exact_curve import prepare_exact_rainfall_curve

    base = toy_catalog(rate=4.0)
    assert from_curve(prepare_exact_rainfall_curve(kernels_for(base), depth_units="mm"), [10.0]) is not None
    weighted = base.with_selection_weights([1.0, 1.0, 4.0, 4.0], "two-season")
    curve = prepare_exact_rainfall_curve(kernels_for(weighted), depth_units="mm")
    # The exact curve itself carries the weights: its pair masses are the law q.
    np.testing.assert_allclose(curve.depth_table.nominal_probabilities,
                               np.repeat(weighted.selection_probabilities, 4) / 4.0, rtol=1e-15)
    with pytest.raises(ValueError, match="selection weights"):
        from_curve(curve, [10.0])


def test_a_weighted_catalog_is_refused_by_name_at_the_blob_writer(tmp_path) -> None:
    from stochastics.catalog.blob import BlobProvenance, read_blob_header, write_catalog_blob

    # Arrange
    path = tmp_path / "weighted.blob"
    weighted = toy_catalog(rate=0.4).with_selection_weights([1.0, 1.0, 4.0, 4.0], "two-season")
    # Act / Assert: nothing is written, and the refusal says why.
    with pytest.raises(ValueError, match="selection weights"):
        write_catalog_blob(weighted, path, provenance=BlobProvenance(selection="toy"))
    assert not path.exists()
    write_catalog_blob(toy_catalog(rate=0.4), path, provenance=BlobProvenance(selection="toy"))
    assert read_blob_header(path).content_fingerprint == toy_catalog(rate=0.4).content_fingerprint


# -- the per-storm accessors ------------------------------------------------------------------------------------------

def test_the_accessors_of_an_unweighted_catalog_are_its_exposure_terms() -> None:
    # Arrange
    catalog = toy_catalog(years=(10.0, 20.0, 10.0, 40.0))
    # Act / Assert
    assert not catalog.has_selection_weights and catalog.selection_weight_source is None
    assert catalog.selection_weight(1) == 1.0
    assert catalog.selection_rate(1) == 1.0 / 20.0
    assert _bits([catalog.selection_sum]) == _bits([catalog.exposure_sum])
    assert not catalog.selection_weights.flags.writeable
    assert not catalog.selection_probabilities.flags.writeable


def test_the_accessors_of_a_weighted_catalog_read_the_normalized_weights() -> None:
    # Arrange
    catalog = toy_catalog().with_selection_weights([1.0, 1.0, 4.0, 4.0], source="two-season")
    # Act / Assert: the sum of the weights keeps sum a s = sum a.
    assert catalog.selection_weight(2) == pytest.approx(1.6, rel=1e-15)
    assert catalog.selection_rate(2) == pytest.approx(0.16, rel=1e-15)
    assert catalog.selection_sum == pytest.approx(catalog.exposure_sum, rel=1e-15)


def test_the_enumeration_selection_rates_are_the_exposure_rates_times_the_weights() -> None:
    # Arrange
    base = toy_catalog(years=(10.0, 20.0, 10.0, 40.0))
    weighted = base.with_selection_weights([3.0, 1.0, 0.25, 2.0], "fit")
    # Act
    plain = TranspositionEnumeration.enumerate(kernels_for(base))
    tilted = TranspositionEnumeration.enumerate(kernels_for(weighted))
    # Assert
    assert plain.selection_rates is plain.exposure_rates
    np.testing.assert_array_equal(tilted.selection_rates, tilted.exposure_rates * weighted.selection_weights)
    assert not tilted.selection_rates.flags.writeable


def test_the_constructor_takes_weights_and_needs_their_source() -> None:
    # Arrange
    base = toy_catalog()
    arguments = (ROW, base.storms, 10.0, 24.0, 24.0)
    # Act
    built = StormCatalog(*arguments, selection_weights=[1.0, 1.0, 4.0, 4.0], selection_weight_source="fit")
    # Assert
    derived = base.with_selection_weights([1.0, 1.0, 4.0, 4.0], "fit")
    assert built.content_fingerprint == derived.content_fingerprint
    with pytest.raises(ValueError, match="provenance"):
        StormCatalog(*arguments, selection_weights=[1.0, 1.0, 4.0, 4.0], selection_weight_source=" ")


def test_the_weight_tag_and_tolerance_are_the_published_rule() -> None:
    from stochastics.catalog.catalog import SELECTION_WEIGHT_NORMALIZATION_TOLERANCE, SELECTION_WEIGHTS_TAG

    assert SELECTION_WEIGHTS_TAG == "SelectionWeights.v1"
    base = toy_catalog()
    # Inside the tolerance the weights are kept as given; outside it they are rescaled.
    near = 1.0 + SELECTION_WEIGHT_NORMALIZATION_TOLERANCE / 2.0
    kept = base.with_selection_weights([near, near, near, 1.0 + 1e-13], "near")
    assert _bits(kept.selection_weights[:3]) == _bits([near] * 3)
    assert base.with_selection_weights([2.0] * 4, "flat").has_selection_weights is False


def test_the_weights_enter_the_content_stream_after_the_storms_and_before_the_temperature() -> None:
    # Arrange
    base = toy_catalog(rate=0.4)
    weighted = base.with_selection_weights([1.0, 1.0, 4.0, 4.0], "two-season")
    # Act
    stream = base._precipitation_stream(False)
    stream.text("SelectionWeights.v1")
    stream.int32(4)
    stream.raw(np.asarray(weighted.selection_weights, dtype="<f8").view(np.uint8))
    # Assert
    assert stream.hexdigest() == weighted.content_fingerprint == weighted.precipitation_fingerprint


# -- constant weights are the unweighted law (the rule every design applies) ----------------------

SHARED_VECTOR_UNWEIGHTED = "8226cb3c36aa4181d6b102de89fa87c8a56c3a83ee951d709e4c27bf5bcf4067"
"""The content fingerprint of ``toy_catalog(years=(10, 20, 10, 40))``, unweighted."""

SHARED_VECTOR_WEIGHTED = "8625c0c1b78ad15d49bad3836d416277ee2c0c886aa086434b8223e644bdaeec"
"""The content fingerprint of the same catalog weighted ``[3, 1, 0.25, 2]``."""


def test_constant_weights_give_the_unweighted_catalog_whatever_the_exposures() -> None:
    """Equal weights are refused as a tilt before the normalization: 7 and 0.3 used to round to 1 + 1 ulp."""
    # Arrange
    base = toy_catalog(years=(10.0, 20.0, 10.0, 40.0))
    # Act / Assert
    assert base.content_fingerprint == SHARED_VECTOR_UNWEIGHTED
    for constant in (7.0, 0.3, 2.5, 1.0 / 3.0, 1e-300, 1e300):
        flat = base.with_selection_weights([constant] * 4, source="flat")
        assert not flat.has_selection_weights and flat.selection_weight_source is None
        assert flat.content_fingerprint == SHARED_VECTOR_UNWEIGHTED
        assert flat.precipitation_fingerprint == base.precipitation_fingerprint
    weighted = base.with_selection_weights([3.0, 1.0, 0.25, 2.0], source="fit")
    assert [w.hex() for w in weighted.selection_weights.tolist()] == [
        "0x1.f0f0f0f0f0f10p+0", "0x1.4b4b4b4b4b4b5p-1", "0x1.4b4b4b4b4b4b5p-3", "0x1.4b4b4b4b4b4b5p+0"]
    assert weighted.content_fingerprint == SHARED_VECTOR_WEIGHTED


SHARED_VECTOR_REFERENCE = "323957aeca69200bc040034675eb49723cd0b216bfcac294e7a4f6b8020da229"
"""The reference vector: the toy catalog at a user-specified 4 per year, exposures (10, 20, 10, 40), weights (3, 3, 3, 3)."""


def test_the_reference_constant_weight_vector_is_the_unweighted_fingerprint() -> None:
    """Equal weights give the unweighted catalog bit for bit."""
    # Arrange
    base = toy_catalog(rate=4.0, years=(10.0, 20.0, 10.0, 40.0))
    # Act
    flat = base.with_selection_weights([3.0] * 4, source="flat")
    # Assert
    assert base.content_fingerprint == SHARED_VECTOR_REFERENCE
    assert flat.content_fingerprint == SHARED_VECTOR_REFERENCE and not flat.has_selection_weights


def test_a_weight_that_normalizes_to_zero_or_a_subnormal_is_refused() -> None:
    """An extreme ratio cannot select a storm with probability zero."""
    # Arrange
    base = toy_catalog()
    # Act / Assert
    for weights in ([1e-320, 1.0, 1.0, 1.0], [1e-300, 1e10, 1e10, 1e10]):
        with pytest.raises(ValueError, match="subnormal"):
            base.with_selection_weights(weights, source="extreme")


def test_weighting_a_calibrated_catalog_is_refused_unless_the_law_is_unchanged() -> None:
    """Weight first, then calibrate: the calibrated rate was solved under the old law."""
    # Arrange
    calibrated = toy_catalog().with_arrival_rate(0.3, "calibrated")
    weighted_then_calibrated = toy_catalog().with_selection_weights([1.0, 1.0, 4.0, 4.0], "fit") \
        .with_arrival_rate(0.3, "calibrated")
    # Act / Assert
    with pytest.raises(ValueError, match="Weight the catalog first"):
        calibrated.with_selection_weights([1.0, 1.0, 4.0, 4.0], "fit")
    assert calibrated.with_selection_weights([2.0] * 4, "flat").content_fingerprint == calibrated.content_fingerprint
    again = weighted_then_calibrated.with_selection_weights(weighted_then_calibrated.selection_weights, "again")
    assert again.content_fingerprint == weighted_then_calibrated.content_fingerprint
    with pytest.raises(ValueError, match="Weight the catalog first"):
        weighted_then_calibrated.with_selection_weights(None)
