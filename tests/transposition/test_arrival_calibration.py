"""The arrival models in the calibrator, the analyzer and the post-process links.

Poisson (None, a Poisson model or an infinite shape) reproduces the calibration record, the context fingerprint,
the analyzer result and the post-process curves bit for bit (the Poisson reduction); a non-Poisson family back-solves its anchors in
closed form, floors at ``1/T < 1 - G_basin(0)``, binds its identity into the context fingerprint, reads its AMS on
the same streams and fills the exact-form ceiling columns; C_geom does not move.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from stochastics.postprocess.measures import EnumeratedPairs, PoissonEvents, StratifiedAnnual, annualize
from stochastics.transposition.arrivals import (
    NegativeBinomialArrivals,
    PoissonArrivals,
    WaterYearCoupledArrivals,
)
from stochastics.transposition.rate import ArrivalRateCalibration, ArrivalRateCalibrator
from transposition.test_rate import make_analyzer, make_catalog

DEPTHS = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]


def _calibrator(**options) -> ArrivalRateCalibrator:
    """Two anchors between the catalog depths, exact enumeration."""
    return ArrivalRateCalibrator(anchor_return_periods=[2.0, 5.0], anchor_depths=[2.5, 5.5], **options)


def test_poisson_calibration_is_bitwise_for_none_poisson_and_infinite_shape() -> None:
    """The Poisson reduction: the record and the context fingerprint are today's for every Poisson spelling."""
    analyzer = make_analyzer(make_catalog(DEPTHS, 4.0))
    reference = _calibrator().calibrate(analyzer)
    for model in (PoissonArrivals(1.0), NegativeBinomialArrivals(1.0, math.inf)):
        record = _calibrator(arrival_model=model).calibrate(analyzer)
        assert record.to_dict() == reference.to_dict()
        assert "arrival_model" not in record.to_dict()


def test_negative_binomial_calibration_back_solves_in_closed_form() -> None:
    """Each anchor's rate is k expm1(-log1p(-1/T)/k) / (p S); the median is the calibrated rate."""
    analyzer = make_analyzer(make_catalog(DEPTHS, 4.0))
    model = NegativeBinomialArrivals(1.0, 1.6)
    analyzer.arrival_model = model
    record = _calibrator(arrival_model=model).calibrate(analyzer)
    for i, t in enumerate((2.0, 5.0)):
        severity = float(record.anchor_severities[i])
        assert record.anchor_rates[i] == pytest.approx(1.6 * math.expm1(-math.log1p(-1 / t) / 1.6) / severity,
                                                       rel=1e-15)
    assert record.calibrated_rate == pytest.approx(float(np.median(record.anchor_rates)), rel=1e-15)
    assert record.arrival_model["family"] == "negative-binomial"
    poisson_analyzer = make_analyzer(make_catalog(DEPTHS, 4.0))
    poisson = _calibrator().calibrate(poisson_analyzer)
    assert record.context_fingerprint != poisson.context_fingerprint
    # A Poisson record refuses the NB context and vice versa.
    with pytest.raises(RuntimeError, match="Calibration context differs"):
        poisson.apply_to(analyzer, _calibrator(arrival_model=model))
    with pytest.raises(RuntimeError, match="Calibration context differs"):
        record.apply_to(poisson_analyzer, _calibrator())
    assert record.apply_to(analyzer, _calibrator(arrival_model=model)).arrival_rate == record.calibrated_rate
    # The calibrator without a model takes the analyzer's law: the same record and fingerprint.
    assert _calibrator().calibrate(analyzer).to_dict() == record.to_dict()
    assert ArrivalRateCalibration.from_dict(record.to_dict()).to_dict() == record.to_dict()
    calibrated = model.with_mean(record.calibrated_rate)
    for i, t in enumerate((2.0, 5.0)):
        assert record.anchor_aep_residuals[i] == pytest.approx(
            float(calibrated.annual_aep(float(record.anchor_severities[i]))) - 1 / t, rel=1e-12)


def test_negative_binomial_floor_binds_sooner_than_poisson() -> None:
    """At lambda p = 1 a 1.8-year anchor passes under Poisson (T_min 1.58) and fails under NB k = 1 (T_min 2)."""
    analyzer = make_analyzer(make_catalog(DEPTHS, 1.0))
    settings = ArrivalRateCalibrator(anchor_return_periods=[1.8], anchor_depths=[1.5])
    assert math.isfinite(settings.calibrate(analyzer).calibrated_rate)
    settings.arrival_model = NegativeBinomialArrivals(1.0, 1.0)
    analyzer.arrival_model = settings.arrival_model
    with pytest.raises(RuntimeError, match="return period is 2 yr under the negative-binomial"):
        settings.calibrate(analyzer)


def test_calibrator_and_analyzer_with_different_count_laws_are_refused() -> None:
    """One count law per calibration: the analyzer's, which a calibrator's own model must match (mean aside)."""
    # Arrange
    analyzer = make_analyzer(make_catalog(DEPTHS, 4.0))
    negative_binomial = NegativeBinomialArrivals(1.0, 1.6)
    # Act / Assert: an NB calibrator on a Poisson analyzer, and the reverse with another shape
    with pytest.raises(RuntimeError, match="different count laws"):
        _calibrator(arrival_model=negative_binomial).calibrate(analyzer)
    analyzer.arrival_model = NegativeBinomialArrivals(1.0, 2.0)
    with pytest.raises(RuntimeError, match="different count laws"):
        _calibrator(arrival_model=negative_binomial).calibrate(analyzer)
    with pytest.raises(RuntimeError, match="different count laws"):
        _calibrator(arrival_model=negative_binomial).create_context_fingerprint(analyzer)
    # The mean is not part of the law: a model at another mean is the same law.
    analyzer.arrival_model = NegativeBinomialArrivals(7.0, 1.6)
    assert _calibrator(arrival_model=negative_binomial).resolve_arrival_model(analyzer) is analyzer.arrival_model


def test_monte_carlo_verification_runs_under_a_count_model() -> None:
    """Both Monte Carlo verification paths read their year counts from the model."""
    analyzer = make_analyzer(make_catalog(DEPTHS, 4.0))
    analyzer.arrival_model = NegativeBinomialArrivals(1.0, 2.0)
    for duration in (None, 1.0):
        settings = _calibrator(arrival_model=NegativeBinomialArrivals(1.0, 2.0), method="monte_carlo",
                               simulated_hits=20000, verification_years=2000, critical_duration_hours=duration)
        record = settings.calibrate(analyzer)
        assert record.verification_residuals.shape == (2,)
        assert bool(np.all(np.isfinite(record.verification_residuals)))


def test_coupled_calibration_solves_a_monotone_root_on_its_class_masses() -> None:
    """The coupled anchors solve F_rain(Q_T) = 1 - 1/T with the class masses re-read from the depth table."""
    analyzer = make_analyzer(make_catalog(DEPTHS, 4.0))
    model = WaterYearCoupledArrivals(1.0, [4.0, 6.0], [0.5, 0.5], [[0, 1], [2, 0], [1, 3]], [1, 2, 3], [2.0, 1.2])
    analyzer.arrival_model = model
    record = _calibrator(arrival_model=model).calibrate(analyzer)
    rebuilt = model.with_class_masses([2 / 8, 3 / 8])  # [4, 6) holds 4 and 5, [6, inf) holds 6, 7 and 8
    for i, t in enumerate((2.0, 5.0)):
        mean = float(record.anchor_rates[i])
        assert float(rebuilt.with_mean(mean).annual_aep(float(record.anchor_severities[i]))) \
            == pytest.approx(1 / t, rel=1e-10)


def test_analyzer_poisson_is_bitwise_and_negative_binomial_reads_its_ams() -> None:
    """The Poisson reduction and the fixed C_geom on the analyzer; the NB run fills the exact ceiling columns and reads AMS counts from the model."""
    analyzer = make_analyzer(make_catalog(DEPTHS, 4.0))
    reference = analyzer.run()
    analyzer.arrival_model = PoissonArrivals(1.0)
    same = analyzer.run()
    assert analyzer.arrival_model is None
    assert np.array_equal(same.sorted_annual_maxima, reference.sorted_annual_maxima)
    assert np.array_equal(same.per_storm_depths, reference.per_storm_depths, equal_nan=True)
    assert same.diagnostics.to_dict().keys() == reference.diagnostics.to_dict().keys()
    model = NegativeBinomialArrivals(1.0, 1.5)
    analyzer.arrival_model = model
    result = analyzer.run()
    basin = model.with_mean(result.basin_rate)
    diagnostics = result.diagnostics
    assert diagnostics.c_geom_empirical == reference.diagnostics.c_geom_empirical  # C_geom does not move
    assert diagnostics.arrival_family == "negative-binomial"
    n = diagnostics.storm_count
    assert diagnostics.beta_ceiling_median_exact == pytest.approx(basin.beta_ceiling_quantile(n, 0.5), rel=1e-15)
    assert diagnostics.aep_min_from_count_exact == pytest.approx(float(basin.annual_aep(1 / (n + 1))), rel=1e-15)
    assert "beta_ceiling_mean_exact" in diagnostics.to_dict()
    assert result.max_estimable_annual_aep == pytest.approx(basin.max_annual_aep)
    # The NB AMS has more empty years than Poisson at the same mean.
    assert result.zero_hit_year_count > reference.zero_hit_year_count
    assert analyzer.clone().arrival_model is model


def test_analyzer_dictionary_round_trips_its_arrival_model() -> None:
    """to_dict carries every family's law and from_dict rebuilds it; a Poisson analyzer's dictionary is unchanged."""
    # Arrange
    from stochastics.transposition.analyzer import StormTranspositionAnalyzer
    from stochastics.transposition.arrivals import BinomialArrivals, EmpiricalYearArrivals

    reference = StormTranspositionAnalyzer().to_dict()
    models = (NegativeBinomialArrivals(2.5, 1.6), BinomialArrivals(2.0, 5.0),
              EmpiricalYearArrivals(1.5, [0, 3, 1, 2, 4]),
              WaterYearCoupledArrivals(1.0, [4.0, 6.0], [0.5, 0.5], [[0, 1], [2, 0], [1, 3]], [1, 2, 3], [2.0, 1.2]))
    for model in models:
        analyzer = StormTranspositionAnalyzer()
        analyzer.arrival_model = model
        # Act
        rebuilt = StormTranspositionAnalyzer.from_dict(analyzer.to_dict())
        # Assert
        assert rebuilt.arrival_model.same_law(model), model.family
        assert rebuilt.to_dict() == analyzer.to_dict()
    assert "arrival_model" not in reference
    assert StormTranspositionAnalyzer.from_dict(reference).arrival_model is None
    tampered = analyzer.to_dict()
    tampered["arrival_model"]["record_counts"][0][0] += 1
    with pytest.raises(ValueError, match="do not match"):
        StormTranspositionAnalyzer.from_dict(tampered)


def test_post_process_links_take_the_arrival_model() -> None:
    """annualize, StratifiedAnnual and EnumeratedPairs read 1 - G(1 - s); PoissonEvents refuses count-law IS."""
    s = np.array([0.001, 0.05, 0.2])
    model = NegativeBinomialArrivals(1.0, 2.0)
    np.testing.assert_array_equal(annualize(s, 3.0, model), model.with_mean(3.0).annual_aep(s))
    assert np.array_equal(annualize(s, 3.0, PoissonArrivals(9.0)), annualize(s, 3.0))
    values = np.array([1.0, 2.0, 3.0, 4.0])
    weights = np.full(4, 0.25)
    curve = EnumeratedPairs(arrivals=model).curve(values, weights, 3.0, [0.5, 2.5], [0.5, 0.2])
    basin = model.with_mean(3.0)
    assert curve.aep_at_level[0] == pytest.approx(float(basin.annual_aep(1.0)), rel=1e-15)
    assert curve.aep_at_level[1] == pytest.approx(float(basin.annual_aep(0.5)), rel=1e-15)
    for a, level in zip((0.5, 0.2), curve.level_at_aep, strict=True):
        survival = float(np.mean(values > level))
        assert float(basin.annual_aep(survival)) <= a + 1e-15
    poisson = EnumeratedPairs().curve(values, weights, 3.0, [0.5, 2.5], [0.5, 0.2])
    assert np.array_equal(EnumeratedPairs(arrivals=PoissonArrivals(3.0)).curve(values, weights, 3.0, [0.5, 2.5],
                                                                                [0.5, 0.2]).aep_at_level,
                          poisson.aep_at_level)
    stratified = StratifiedAnnual(arrivals=model).curve(values, weights, np.zeros(4, dtype=np.int64), None,
                                                        [0.5, 2.5], [0.5, 0.2], rate=3.0)
    assert stratified.aep_at_level[1] == pytest.approx(float(basin.annual_aep(0.5)), rel=1e-12)
    with pytest.raises(ValueError, match="Count-law importance sampling"):
        PoissonEvents(proposal_arrivals=PoissonArrivals(3.0), target_arrivals=model.with_mean(3.0))
    PoissonEvents(proposal_arrivals=model, target_arrivals=NegativeBinomialArrivals(1.0, 2.0))


def test_flow_measures_refuse_the_coupled_count_law() -> None:
    """The coupled link holds for the reference-scale depth only: the flow measures refuse it, the pairs need the declaration."""
    # Arrange
    model = WaterYearCoupledArrivals(1.0, [4.0, 6.0], [0.5, 0.5], [[0, 1], [2, 0], [1, 3]], [1, 2, 3], [2.0, 1.2])
    values = np.array([1.0, 3.0, 5.0, 7.0])
    weights = np.full(4, 0.25)
    # Act / Assert
    with pytest.raises(ValueError, match="water-year-coupled"):
        StratifiedAnnual(arrivals=model)
    with pytest.raises(ValueError, match="water-year-coupled"):
        annualize([0.5], 2.0, model)
    with pytest.raises(ValueError, match="water-year-coupled"):
        EnumeratedPairs(arrivals=model)
    declared = EnumeratedPairs(arrivals=model, reference_scale_response=True).curve(values, weights, 2.0, [4.5],
                                                                                    [0.5])
    exact = float(model.with_mean(2.0).annual_aep(0.5))  # S(4.5) = 0.5 under the strict convention
    assert declared.aep_at_level[0] == pytest.approx(exact, rel=1e-15)
