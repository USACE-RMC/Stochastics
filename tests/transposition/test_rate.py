"""``transposition.rate``: the Poisson-GPD mapping, the arrival-rate calibrator and the calibration record.

The tests run on single-cell calibration worlds (depth-only catalogs with declared rates); the round trip of the
record and the settings is the dictionary round trip.
"""

from __future__ import annotations

import math
from datetime import datetime, timedelta

import numpy as np
import pytest

from stochastics._dotnet import format_double
from stochastics.catalog.catalog import StormCatalog
from stochastics.catalog.storm import CatalogStorm
from stochastics.geometry import CellWeightMask, Grid
from pynumerics.distributions import GeneralizedExtremeValue, GeneralizedPareto
from stochastics.transposition import rate as rt
from stochastics.transposition.analyzer import StormTranspositionAnalyzer
from stochastics.transposition.depth_table import TranspositionDepthTable
from stochastics.transposition.rate import ArrivalRateCalibration, ArrivalRateCalibrator

PARENTS = [(0.5, 0.25, 0.15, 1.0), (0.5, 0.25, 0.15, 10.0), (2.0, 1.5, -0.1, 0.37), (0.0, 3.0, 0.4, 30.01)]
"""The manuscript's parent parameters (u, sigma, xi, lambda_eff)."""

GRID = Grid(0.0, 0.0, 1.0, 1.0, 1, 1, "TEST")


def make_catalog(depths: list[float], arrival_rate: float) -> StormCatalog:
    """A single-cell catalog whose storms carry the given (float-representable) depths under a declared rate."""
    storms = [CatalogStorm(np.array([[[d]]], dtype=np.float32), 0, 0, 1.0, datetime(2000, 1, 1) + timedelta(days=i),
                           0, 0, d, 40.0) for i, d in enumerate(depths)]
    return StormCatalog(GRID, storms, 40.0, 72.0, 24.0, arrival_rate=arrival_rate, arrival_rate_source="user_specified")


def make_analyzer(catalog: StormCatalog) -> StormTranspositionAnalyzer:
    """A bound analyzer over a single-cell catalog."""
    cell = CellWeightMask(GRID, [0], [1.0], 1.0)
    analyzer = StormTranspositionAnalyzer(events_per_stratum=500, synthetic_years=500, min_annual_aep=0.01,
                                          max_annual_aep=0.5, aep_grid_nodes=20, prng_seed=20260911)
    analyzer.bind_storm_catalog(catalog)
    analyzer.bind_geometry(cell, cell)
    return analyzer


# -- the mapping -------------------------------------------------------------------------------------

def test_madsen_round_trip_is_exact() -> None:
    for u, sigma, xi, rate in PARENTS:
        mu, psi, shape = rt.gev_from_poisson_gpd(rate, u, sigma, xi)
        u2, sigma2, xi2 = rt.poisson_gpd_from_gev(mu, psi, shape, rate)
        assert u2 == pytest.approx(u, abs=1e-12 * max(1.0, abs(u)))
        assert sigma2 == pytest.approx(sigma, abs=1e-12 * sigma)
        assert xi2 == xi  # the shape crosses as -shape and back, so it round-trips exactly
        mu2, psi2, shape2 = rt.gev_from_poisson_gpd(rate, u2, sigma2, xi2)
        assert mu2 == pytest.approx(mu, abs=1e-12 * max(1.0, abs(mu)))
        assert psi2 == pytest.approx(psi, abs=1e-12 * psi)
        assert shape2 == pytest.approx(shape, abs=1e-12)


def test_shape_zero_limit_is_continuous() -> None:
    rate, u, sigma = 10.0, 0.5, 0.25
    mu_zero, psi_zero, shape_zero = rt.gev_from_poisson_gpd(rate, u, sigma, 0.0)
    assert mu_zero == pytest.approx(u + sigma * math.log(rate), abs=1e-15)
    assert psi_zero == sigma and shape_zero == 0.0
    mu_tiny, psi_tiny, shape_tiny = rt.gev_from_poisson_gpd(rate, u, sigma, 1e-12)
    assert shape_tiny == 1e-12  # the shape is kept: the expm1 form is accurate at any small shape
    # First order in the shape: location + sigma (log rate)^2 shape / 2, scale sigma (1 + shape log rate).
    assert mu_tiny == pytest.approx(mu_zero + sigma * math.log(rate) ** 2 * 1e-12 / 2, abs=1e-15)
    assert psi_tiny == pytest.approx(sigma * (1.0 + math.log(rate) * 1e-12), abs=1e-16)
    mu_near, psi_near, _ = rt.gev_from_poisson_gpd(rate, u, sigma, 1e-8)
    assert mu_near == pytest.approx(mu_zero, abs=1e-7)
    assert psi_near == pytest.approx(psi_zero, abs=1e-7)
    u_tiny, sigma_tiny, xi_tiny = rt.poisson_gpd_from_gev(mu_tiny, psi_tiny, 1e-12, rate)
    assert xi_tiny == 1e-12
    assert u_tiny == pytest.approx(u, abs=1e-15) and sigma_tiny == pytest.approx(sigma, abs=1e-15)
    u_near, sigma_near, xi_near = rt.poisson_gpd_from_gev(mu_near, psi_near, 1e-8, rate)
    assert xi_near == 1e-8
    assert u_near == pytest.approx(u, abs=1e-15) and sigma_near == pytest.approx(sigma, abs=1e-15)


def test_lambda_shift_identity_and_composition_are_exact() -> None:
    for u, sigma, xi, rate in PARENTS:
        mu, psi, shape = rt.gev_from_poisson_gpd(rate, u, sigma, xi)
        identity = rt.shift_gev_rate(mu, psi, shape, rate, rate)
        assert identity[0] == pytest.approx(mu, abs=1e-12 * max(1.0, abs(mu)))
        assert identity[1] == pytest.approx(psi, abs=1e-12 * psi)
        assert identity[2] == pytest.approx(shape, abs=1e-12)
        two = rt.shift_gev_rate(mu, psi, shape, rate, 0.2 * rate)
        chained = rt.shift_gev_rate(two[0], two[1], two[2], 0.2 * rate, 3.0 * rate)
        direct = rt.shift_gev_rate(mu, psi, shape, rate, 3.0 * rate)
        assert chained[0] == pytest.approx(direct[0], abs=1e-12 * max(1.0, abs(direct[0])))
        assert chained[1] == pytest.approx(direct[1], abs=1e-12 * direct[1])
        assert chained[2] == pytest.approx(direct[2], abs=1e-12)


def test_lambda_shift_matches_direct_thinned_mapping() -> None:
    u, sigma, xi, lambda_, p_hit = 0.5, 0.25, 0.15, 10.0, 0.1
    domain = rt.gev_from_poisson_gpd(lambda_, u, sigma, xi)
    shifted = rt.shift_gev_rate(domain[0], domain[1], domain[2], lambda_, lambda_ * p_hit)
    direct = rt.gev_from_poisson_gpd(lambda_ * p_hit, u, sigma, xi)
    for s, d in zip(shifted, direct, strict=True):
        assert s == pytest.approx(d, abs=1e-12)


def test_parent_identity_gev_matches_poisson_gpd() -> None:
    for u, sigma, xi, rate in PARENTS:
        gpd = GeneralizedPareto(u, sigma, -xi)
        mu, psi, shape = rt.gev_from_poisson_gpd(rate, u, sigma, xi)
        gev = GeneralizedExtremeValue(mu, psi, -shape)
        for i in range(1, 41):
            x = u + 0.25 * sigma * i
            assert math.exp(-rate * float(gpd.ccdf(x))) == pytest.approx(float(gev.cdf(x)), abs=1e-10)


MADSEN_GRID = [(rate, threshold, scale, shape) for rate in (0.3, 2.0, 25.0) for threshold in (0.0, 1.5)
               for scale in (0.4, 2.0) for shape in (-0.3, -1e-9, 0.0, 1e-9, 0.3)]
"""The (lambda, u, sigma, xi) grid of the exact Madsen identity, both shape signs, zero and near zero included."""


@pytest.mark.parametrize(("rate", "threshold", "scale", "shape"), MADSEN_GRID)
def test_madsen_identity_is_exact_above_the_threshold(rate: float, threshold: float, scale: float,
                                                      shape: float) -> None:
    # Arrange
    gpd = GeneralizedPareto(threshold, scale, -shape)
    mu, psi, gev_shape = rt.gev_from_poisson_gpd(rate, threshold, scale, shape)
    gev = GeneralizedExtremeValue(mu, psi, -gev_shape)
    upper = threshold - scale / shape if shape < 0.0 else threshold + 40.0 * scale
    # Act / Assert: exp(-lambda S_GPD(x)) is the GEV CDF at every depth above the threshold
    for x in np.linspace(threshold, upper, 41)[1:-1].tolist():
        assert math.exp(-rate * float(gpd.ccdf(x))) == pytest.approx(float(gev.cdf(x)), rel=1e-12, abs=0)
    # The inverse map recovers the margin and keeps the shape
    u2, sigma2, xi2 = rt.poisson_gpd_from_gev(mu, psi, gev_shape, rate)
    assert xi2 == shape and gev_shape == shape
    assert u2 == pytest.approx(threshold, rel=1e-12, abs=1e-12) and sigma2 == pytest.approx(scale, rel=1e-12)


def test_annualization_round_trips_and_matches_closed_form() -> None:
    rate = 3.7
    for p in (1e-9, 1e-6, 1e-3, 0.05, 0.4, 1.0):
        aep = rt.annual_exceedance_probability(rate, p)
        assert aep == pytest.approx(1.0 - math.exp(-rate * p), abs=1e-15)
        if aep < 1.0:
            assert rt.per_storm_exceedance_probability(rate, aep) == pytest.approx(p, abs=1e-14 * max(1.0, p))
    assert rt.max_estimable_annual_aep(rate) == pytest.approx(1.0 - math.exp(-rate), abs=1e-15)
    assert rt.per_storm_exceedance_probability(10.0, 1e-18) == pytest.approx(1e-19, abs=1e-34)
    assert rt.annual_exceedance_probability(10.0, 1e-19) == pytest.approx(1e-18, abs=1e-33)


def test_annual_aep_standard_error_matches_delta_method() -> None:
    rate, p, se = 2.5, 0.01, 3e-4
    expected = rate * math.exp(-rate * p) * se
    assert rt.annual_aep_standard_error(rate, p, se) == pytest.approx(expected, abs=1e-18)
    assert rt.annual_aep_standard_error(rate, p, 2.0 * se) == pytest.approx(2.0 * expected, abs=1e-18)
    assert rt.annual_aep_standard_error(rate, p, 0.0) == 0.0


def test_mapping_arguments_are_validated() -> None:
    for call in (lambda: rt.gev_from_poisson_gpd(0.0, 0.5, 0.25, 0.15), lambda: rt.gev_from_poisson_gpd(1.0, 0.5, 0.0, 0.15),
                 lambda: rt.poisson_gpd_from_gev(1.0, 1.0, 0.1, math.nan), lambda: rt.annual_exceedance_probability(1.0, 1.5),
                 lambda: rt.annual_exceedance_probability(-1.0, 0.5), lambda: rt.per_storm_exceedance_probability(1.0, 1.0),
                 lambda: rt.annual_aep_standard_error(1.0, 0.5, -1e-3), lambda: rt.max_estimable_annual_aep(0.0),
                 lambda: rt.poisson_gpd_from_gev(1.0, 0.0, 0.1, 2.0), lambda: rt.poisson_gpd_from_gev(math.nan, 1.0, 0.1, 2.0),
                 lambda: rt.poisson_gpd_from_gev(math.inf, 1.0, 0.1, 2.0), lambda: rt.poisson_gpd_from_gev(1.0, 1.0, math.nan, 2.0),
                 lambda: rt.poisson_gpd_from_gev(1.0, 1.0, math.inf, 2.0), lambda: rt.poisson_gpd_from_gev(1.0, 1.0, -50.0, 1e10)):
        with pytest.raises(ValueError):
            call()


# -- the calibrator ----------------------------------------------------------------------------------

def test_exact_calibration_ties_and_context_guard() -> None:
    analyzer = make_analyzer(make_catalog([1.0, 2.0, 3.0, 4.0], 2.0))
    settings = ArrivalRateCalibrator(anchor_return_periods=[10.0], anchor_depths=[3.0], critical_duration_hours=1,
                                     depth_units="mm", anchor_source_identity="observed:strict:hourly",
                                     exceedance_convention="Inclusive")
    exact = settings.calibrate(analyzer)
    restored = ArrivalRateCalibration.from_dict(exact.to_dict())
    assert exact.method == "exact_enumeration" and exact.method_name == "ExactEnumeration"
    assert exact.anchor_severities[0] == 0.5
    assert exact.anchor_relative_standard_errors[0] == 0.0
    assert exact.evaluated_pair_count == 4
    assert abs(exact.anchor_aep_residuals[0]) < 1e-15
    assert exact.context_fingerprint == restored.context_fingerprint and len(exact.context_fingerprint) == 64
    assert restored.apply_to(analyzer, settings).arrival_rate == exact.calibrated_rate
    assert restored.to_dict() == exact.to_dict()
    changed = settings.clone()
    changed.critical_duration_hours = 0.5
    with pytest.raises(RuntimeError):
        restored.apply_to(analyzer, changed)
    changed = settings.clone()
    changed.anchor_depths[0] += 0.1
    with pytest.raises(RuntimeError):
        restored.apply_to(analyzer, changed)
    changed = settings.clone()
    changed.anchor_source_identity = "observed:daily:legacy"
    with pytest.raises(RuntimeError):
        restored.apply_to(analyzer, changed)
    other_geometry = make_analyzer(analyzer.catalog)
    other_geometry.bind_geometry(CellWeightMask(GRID, [0], [0.5], 0.5), CellWeightMask(GRID, [0], [1.0], 1.0))
    with pytest.raises(RuntimeError):
        restored.apply_to(other_geometry, settings)
    settings.exceedance_convention = "strict"
    with pytest.raises(RuntimeError):
        restored.apply_to(analyzer, settings)
    strict = settings.calibrate(analyzer)
    assert strict.anchor_severities[0] == 0.25
    settings.method = "MonteCarlo"
    settings.simulated_hits = 40000
    settings.verification_years = 100
    assert settings.calibrate(analyzer).anchor_severities[0] == pytest.approx(0.25, abs=0.015)
    # The prepared table is reused when its context matches and refused otherwise.
    settings.method = "exact_enumeration"
    table = TranspositionDepthTable.create(analyzer.prepare_kernels(), 1.0)
    assert settings.calibrate(analyzer, table).calibrated_rate == strict.calibrated_rate
    with pytest.raises(RuntimeError):
        settings.calibrate(analyzer, TranspositionDepthTable.create(analyzer.prepare_kernels(), None))
    with pytest.raises(TypeError):
        settings.calibrate(analyzer, "table")  # type: ignore[arg-type]


def test_zero_severity_anchor_rejects_entire_calibration() -> None:
    analyzer = make_analyzer(make_catalog([1.0, 2.0, 3.0, 4.0], 2.0))
    calibrator = ArrivalRateCalibrator(anchor_return_periods=[5.0, 10.0, 20.0], anchor_depths=[2.5, 3.5, 10.0],
                                       simulated_hits=10000, verification_years=100)
    with pytest.raises(RuntimeError, match="zero severity"):
        calibrator.calibrate(analyzer)


def test_extreme_exposure_ratios_keep_median_finite_or_reject_overflow() -> None:
    for exposure in (2e306, 1e308):
        storms = [CatalogStorm(np.array([[[1.0]]], np.float32), 0, 0, 1.0, datetime(2000, 1, 1), 0, 0, 1.0, 0.01),
                  CatalogStorm(np.array([[[10.0]]], np.float32), 0, 0, 1.0, datetime(2000, 1, 2), 0, 0, 10.0, exposure)]
        analyzer = make_analyzer(StormCatalog(GRID, storms, 40.0, 1.0, 1.0, arrival_rate=2.0,
                                              arrival_rate_source="user_specified"))
        settings = ArrivalRateCalibrator(anchor_return_periods=[2.0, 2.0], anchor_depths=[5.0, 5.0])
        if exposure == 1e308:
            with pytest.raises(RuntimeError):
                settings.calibrate(analyzer)
        else:
            assert math.isfinite(settings.calibrate(analyzer).calibrated_rate)


def test_calibrate_back_solve_and_median_are_consistent() -> None:
    analyzer = make_analyzer(make_catalog([1.0, 2.0, 3.0, 4.0], 2.0))
    calibrator = ArrivalRateCalibrator(method="monte_carlo", anchor_return_periods=[5.0, 10.0, 20.0],
                                       anchor_depths=[2.5, 3.5, 3.75], simulated_hits=40000, verification_years=2000,
                                       prng_seed=7)
    calibration = calibrator.calibrate(analyzer)
    for i in range(3):
        assert calibration.anchor_feasible[i]
        observed_rate = -math.log(1.0 - 1.0 / calibration.anchor_return_periods[i])
        assert calibration.anchor_rates[i] == pytest.approx(observed_rate / calibration.anchor_severities[i],
                                                            abs=1e-15 * calibration.anchor_rates[i])
    assert calibration.anchor_severities[0] == pytest.approx(0.5, abs=5.0 * math.sqrt(0.25 / 40000))
    assert calibration.anchor_severities[1] == pytest.approx(0.25, abs=5.0 * math.sqrt(0.1875 / 40000))
    assert calibration.calibrated_rate == sorted(calibration.anchor_rates.tolist())[1]
    assert calibration.verification_residuals.shape == (3,)
    assert bool(np.all(np.isfinite(calibration.verification_residuals)))
    assert math.isfinite(calibration.anchor_rate_spread)
    assert calibration.simulated_hits == 40000 and calibration.verification_years == 2000
    assert calibration.method == "monte_carlo" and calibration.exceedance_convention_name == "Strict"


def test_calibrate_feasibility_matrix() -> None:
    analyzer = make_analyzer(make_catalog([1.0, 2.0, 3.0, 4.0], 0.2))
    calibrator = ArrivalRateCalibrator(method="monte_carlo", anchor_return_periods=[2.0, 10.0], anchor_depths=[2.5, 0.5],
                                       simulated_hits=20000, verification_years=500, prng_seed=7)
    with pytest.raises(RuntimeError, match="below the model floor"):
        calibrator.calibrate(analyzer)
    calibrator.anchor_return_periods = [10.0]
    calibrator.anchor_depths = [0.5]
    calibration = calibrator.calibrate(analyzer)
    assert calibration.anchor_feasible[0]
    assert calibration.anchor_severities[0] == 1.0
    assert any("interior threshold" in m for m in calibration.messages)
    demanding = ArrivalRateCalibrator(method="monte_carlo", anchor_return_periods=[5.0], anchor_depths=[3.5],
                                      simulated_hits=20000, verification_years=500, prng_seed=7)
    demanded = demanding.calibrate(make_analyzer(make_catalog([1.0, 2.0, 3.0, 4.0], 0.5)))
    assert demanded.calibrated_rate > 0.5
    assert any("Calibrate downward only" in m for m in demanded.messages)


def test_calibrate_all_infeasible_raises() -> None:
    analyzer = make_analyzer(make_catalog([1.0, 2.0], 0.2))
    calibrator = ArrivalRateCalibrator(method="monte_carlo", anchor_return_periods=[2.0], anchor_depths=[1.5],
                                       simulated_hits=1000, verification_years=100)
    with pytest.raises(RuntimeError, match="Extend the catalog"):
        calibrator.calibrate(analyzer)


def test_apply_to_guards_fingerprint_sets_provenance() -> None:
    catalog = make_catalog([1.0, 2.0, 3.0, 4.0], 2.0)
    calibrator = ArrivalRateCalibrator(method="monte_carlo", anchor_return_periods=[10.0], anchor_depths=[2.5],
                                       simulated_hits=5000, verification_years=200, prng_seed=7)
    calibration = calibrator.calibrate(make_analyzer(catalog))
    applied = calibration.apply_to(catalog)
    assert applied.arrival_rate == calibration.calibrated_rate
    assert applied.arrival_rate_source == "calibrated"
    assert applied.content_fingerprint != catalog.content_fingerprint
    assert applied.storms[0] is catalog.storms[0]
    with pytest.raises(RuntimeError):
        calibration.apply_to(make_catalog([9.0, 8.0], 2.0))
    with pytest.raises(TypeError):
        calibration.apply_to(None)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        calibration.apply_to(make_analyzer(catalog), "settings")  # type: ignore[arg-type]
    blank = ArrivalRateCalibration.from_dict({**calibration.to_dict(), "context_fingerprint": ""})
    with pytest.raises(RuntimeError, match="context differs"):
        blank.apply_to(make_analyzer(catalog), calibrator)


def test_truncation_invariance_through_calibration() -> None:
    depths = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]
    catalog = make_catalog(depths, 2.0)
    calibrator = ArrivalRateCalibrator(method="monte_carlo", anchor_return_periods=[5.0, 10.0], anchor_depths=[6.5, 7.5],
                                       simulated_hits=20000, verification_years=200, prng_seed=7)
    calibrated = calibrator.calibrate(make_analyzer(catalog)).apply_to(catalog)
    truncated = calibrated.truncate_to_top(4)
    assert truncated.arrival_rate == calibrated.arrival_rate * 4.0 / 8.0
    for level in (4.5, 5.0, 5.5, 6.5, 7.5):
        full_count = sum(1 for d in depths if d > level)
        kept_count = sum(1 for d in depths if d >= 5.0 and d > level)
        full_rate = calibrated.arrival_rate * full_count / 8.0
        truncated_rate = truncated.arrival_rate * kept_count / 4.0
        assert truncated_rate == pytest.approx(full_rate, abs=1e-12 * max(full_rate, 1e-300))


def test_validate_serialize_clone() -> None:
    calibrator = ArrivalRateCalibrator()
    assert not calibrator.validate()[0]
    calibrator.anchor_depths = [2.0, 3.0, 4.0]
    assert calibrator.validate()[0]
    calibrator.anchor_return_periods = [0.5, 5.0, 10.0]
    assert not calibrator.validate()[0]
    calibrator.anchor_return_periods = [2.0, 5.0, 10.0]
    calibrator.simulated_hits = 0
    assert not calibrator.validate()[0]
    calibrator.simulated_hits = 5000
    is_valid, messages = calibrator.validate()
    assert is_valid and any("guidance" in m for m in messages)
    calibrator.verification_years = 0
    assert not calibrator.validate()[0]
    calibrator.verification_years = 3000
    calibrator.critical_duration_hours = -1.0
    assert not calibrator.validate()[0]
    calibrator.critical_duration_hours = None
    calibrator.depth_units = " "
    assert not calibrator.validate()[0]
    calibrator.depth_units = "in"
    calibrator.prng_seed = 99
    restored = ArrivalRateCalibrator.from_dict(calibrator.to_dict())
    assert restored.anchor_return_periods.tolist() == calibrator.anchor_return_periods.tolist()
    assert restored.anchor_depths.tolist() == calibrator.anchor_depths.tolist()
    assert restored.simulated_hits == 5000 and restored.verification_years == 3000 and restored.prng_seed == 99
    assert restored.to_dict() == calibrator.to_dict()
    clone = calibrator.clone()
    assert clone.anchor_depths.tolist() == calibrator.anchor_depths.tolist()
    clone.anchor_depths[0] = 99.0
    assert calibrator.anchor_depths[0] == 2.0
    with pytest.raises(ValueError):
        calibrator.method = "guess"
    with pytest.raises(ValueError):
        ArrivalRateCalibrator(exceedance_convention="ties")
    with pytest.raises(ValueError):
        ArrivalRateCalibrator.from_dict({"type": "StormTranspositionAnalyzer"})
    # A missing method reads as Monte Carlo (the XML element's legacy default), not the constructor's.
    assert ArrivalRateCalibrator().method == "exact_enumeration"
    assert ArrivalRateCalibrator.from_dict({"type": "ArrivalRateCalibrator"}).method == "monte_carlo"
    assert ArrivalRateCalibrator.from_dict({"method": "ExactEnumeration"}).method == "exact_enumeration"
    assert ArrivalRateCalibrator.from_dict({"type": "ArrivalRateCalibrator"}).exceedance_convention == "strict"
    with pytest.raises(RuntimeError, match="invalid"):
        ArrivalRateCalibrator().calibrate(make_analyzer(make_catalog([1.0, 2.0], 2.0)))
    with pytest.raises(TypeError):
        calibrator.calibrate(None)  # type: ignore[arg-type]
    unready = StormTranspositionAnalyzer()
    with pytest.raises(RuntimeError, match="not ready"):
        calibrator.calibrate(unready)
    assert "anchors=3" in repr(calibrator)


def test_record_round_trip_and_spread() -> None:
    record = ArrivalRateCalibration(
        calibrated_rate=2.0, catalog_arrival_rate=3.0, catalog_fingerprint="abc", basin_hit_probability=1.0,
        simulated_hits=10, prng_seed=1, anchor_return_periods=[2.0, 5.0], anchor_depths=[1.0, 2.0],
        anchor_severities=[0.5, 0.2], anchor_relative_standard_errors=[0.1, 0.2], anchor_rates=[1.5, 2.5],
        anchor_feasible=[True, True], verification_return_periods=[2.0, 5.0], verification_residuals=[0.1, -0.1],
        verification_years=100, messages=["one"], method="MonteCarlo", exceedance_convention="Inclusive",
        critical_duration_hours=6, context_fingerprint="ctx", evaluated_pair_count=0, anchor_aep_residuals=[0.0, 0.0])
    assert record.anchor_rate_spread == pytest.approx(0.5)
    assert record.method == "monte_carlo" and record.exceedance_convention == "inclusive"
    assert record.critical_duration_hours == 6.0 and record.messages == ("one",)
    restored = ArrivalRateCalibration.from_dict(record.to_dict())
    assert restored.to_dict() == record.to_dict()
    assert record.to_dict()["contract"] == rt.CALIBRATION_CONTRACT
    infeasible = ArrivalRateCalibration.from_dict({**record.to_dict(), "anchor_feasible": [False, False]})
    assert math.isnan(infeasible.anchor_rate_spread)
    with pytest.raises(ValueError):
        ArrivalRateCalibration.from_dict({**record.to_dict(), "contract": "other"})
    with pytest.raises(ValueError):
        ArrivalRateCalibration.from_dict({**record.to_dict(), "version": "2.0"})
    with pytest.raises(TypeError):
        ArrivalRateCalibration.from_dict(None)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="catalog_arrival_rate"):
        ArrivalRateCalibration.from_dict({k: v for k, v in record.to_dict().items() if k != "catalog_arrival_rate"})


@pytest.mark.parametrize(("value", "text"), [
    (math.inf, "Infinity"), (-math.inf, "-Infinity"), (math.nan, "NaN"), (0.1, "0.10000000000000001"), (2.0, "2"),
])
def test_context_number_text_matches_dotnet_format_double(value: float, text: str) -> None:
    # SerializationUtilities.FormatDouble is value.ToString("G17", CultureInfo.InvariantCulture), whose
    # invariant infinity symbols are "Infinity" and "-Infinity" on .NET Core 3.0 and later.
    assert format_double(value) == text


@pytest.mark.parametrize(("arguments", "message"), [((10.0, math.nan, 0.25, 0.0), "threshold must be finite"),
                                                    ((10.0, 0.5, 0.25, math.inf), "shape must be finite")])
def test_the_poisson_gpd_map_names_a_non_finite_threshold_or_shape(arguments, message):
    # Act / Assert
    with pytest.raises(ValueError, match=message):
        rt.gev_from_poisson_gpd(*arguments)


@pytest.mark.parametrize(("arguments", "message"), [((math.nan, 0.25, 0.0, 10.0), "location must be finite"),
                                                    ((1.0, 0.25, math.nan, 10.0), "shape must be finite")])
def test_the_inverse_map_names_a_non_finite_location_or_shape(arguments, message):
    # Act / Assert
    with pytest.raises(ValueError, match=message):
        rt.poisson_gpd_from_gev(*arguments)
