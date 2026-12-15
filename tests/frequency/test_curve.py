"""The frequency-curve hazard: the curve, its estimation, realizations and uncertainty options.

Not covered: the property-change notifications (not implemented), the XML form (replaced by the
``stochastics.frequency.curve`` JSON record, whose round trips are tested instead) and the bootstrap
delegation (``BootstrapAnalysis`` is not implemented; a bootstrap curve refuses ``estimate``).
"""

from __future__ import annotations

import dataclasses
import math
import sys
from pathlib import Path

import numpy as np
import pytest
from pynumerics.distributions import GeneralizedExtremeValue, Gumbel, LogNormal, LogPearsonTypeIII, Normal

from stochastics.frequency.curve import (
    EstimationCancelled,
    FrequencyCurve,
    FrequencyCurveUncertaintyOptions,
    unit_factor,
)
from stochastics.frequency.ensemble import ParameterEnsemble
from stochastics.frequency.enums import (
    DepthBasis,
    FrequencyUncertaintyMethod,
    FrequencyVariable,
    ParameterDrawDesign,
    UnitSystem,
)
from stochastics.frequency.expected import default_output_aeps, expected_curve

GEV = GeneralizedExtremeValue(4.0, 1.0, -0.1)
DEFAULT = FrequencyCurveUncertaintyOptions.DEFAULT
LEGACY = FrequencyCurveUncertaintyOptions.LEGACY


def bits(values: object) -> list[int]:
    """Return the bit patterns of a float array."""
    return np.ascontiguousarray(values, dtype=np.float64).view(np.int64).ravel().tolist()


def make_curve(method: str, design: str, record_length: float, realizations: int, seed: int) -> FrequencyCurve:
    """Return an uncertain GEV(4, 1, -0.1) precipitation curve with the given sampler."""
    curve = FrequencyCurve.from_distribution(GEV, FrequencyVariable.PRECIPITATION_DEPTH, UnitSystem.US_CUSTOMARY, 72.0,
                                             DepthBasis.POINT)
    curve.is_uncertain = True
    curve.method = method
    curve.draw_design = design
    curve.effective_record_length = record_length
    curve.realizations = realizations
    curve.prng_seed = seed
    return curve


def gumbel_rows(*weights: float) -> ParameterEnsemble:
    """Return the Gumbel rows ``(1000 + 10 r, 200 + r)`` with the given weights."""
    values = [[1000.0 + 10.0 * r, 200.0 + r] for r in range(len(weights))]
    return ParameterEnsemble("Gumbel", values, list(weights))


def gumbel_curve() -> FrequencyCurve:
    """Return a certain Gumbel flow curve."""
    return FrequencyCurve.from_distribution(Gumbel(1100.0, 210.0), FrequencyVariable.AVERAGE_FLOW,
                                            UnitSystem.US_CUSTOMARY, 72.0)


def estimated_named() -> FrequencyCurve:
    """Return the estimated, named Blakely curve (linked Latin hypercube, 1,000 sets)."""
    curve = FrequencyCurve.from_distribution(GeneralizedExtremeValue(4.8294, 1.2409, -0.1136),
                                             FrequencyVariable.PRECIPITATION_DEPTH, UnitSystem.US_CUSTOMARY, 72.0,
                                             DepthBasis.POINT)
    curve.name = "Blakely 72-h Atlas 14"
    curve.description = "Areal average of 153 cells."
    curve.is_uncertain = True
    curve.method = FrequencyUncertaintyMethod.LINKED_ASYMPTOTIC_NORMAL
    curve.draw_design = ParameterDrawDesign.LATIN_HYPERCUBE
    curve.effective_record_length = 121.4
    curve.realizations = 1000
    curve.estimate()
    return curve


# ---------------------------------------------------------------------------- FrequencyCurveTests


def test_constructor_defaults() -> None:
    curve = FrequencyCurve()
    assert curve.id
    assert (curve.variable, curve.unit_system, curve.depth_basis) == (
        FrequencyVariable.PRECIPITATION_DEPTH, UnitSystem.US_CUSTOMARY, DepthBasis.BASIN_AVERAGE)
    assert isinstance(curve.parent_distribution, GeneralizedExtremeValue)
    assert curve.is_uncertain
    assert curve.method is FrequencyUncertaintyMethod.LINKED_ASYMPTOTIC_NORMAL
    assert curve.draw_design is ParameterDrawDesign.LATIN_HYPERCUBE
    assert (curve.effective_record_length, curve.realizations, curve.prng_seed) == (150.0, 10000, 12345)
    assert curve.confidence_interval_width == 0.9
    assert np.array_equal(curve.probability_ordinates, default_output_aeps())
    assert not curve.is_estimated and not curve.ensemble_imported
    assert FrequencyCurve.DEFAULT_EFFECTIVE_RECORD_LENGTH == 150.0


def test_from_distribution_is_a_certain_copy() -> None:
    gumbel = Gumbel(1500.0, 400.0)
    curve = FrequencyCurve.from_distribution(gumbel, FrequencyVariable.AVERAGE_FLOW, UnitSystem.METRIC, 72.0)
    assert not curve.is_uncertain
    assert (curve.variable, curve.unit_system, curve.duration_hours, curve.depth_basis) == (
        FrequencyVariable.AVERAGE_FLOW, UnitSystem.METRIC, 72.0, DepthBasis.BASIN_AVERAGE)
    assert curve.method is FrequencyUncertaintyMethod.LINKED_ASYMPTOTIC_NORMAL
    assert curve.draw_design is ParameterDrawDesign.LATIN_HYPERCUBE
    assert curve.parent_distribution.parameters.tolist() == gumbel.parameters.tolist()
    assert curve.validate()[0]


def test_validate_matrix() -> None:
    def certain() -> FrequencyCurve:
        return FrequencyCurve.from_distribution(GEV, FrequencyVariable.PRECIPITATION_DEPTH, UnitSystem.US_CUSTOMARY, 72.0)

    assert certain().validate()[0]
    negative = certain()
    negative.duration_hours = -1.0
    assert "DurationHours" in " ".join(negative.validate()[1])
    uncertain = certain()
    uncertain.is_uncertain = True
    valid, messages = uncertain.validate()
    assert not valid and any(m.startswith("Error:") and "not estimated" in m for m in messages)

    def messages_of(**changes: object) -> list[str]:
        curve = certain()
        curve.is_uncertain = True
        for name, value in changes.items():
            setattr(curve, name, value)
        return curve.validate()[1]

    assert any("EffectiveRecordLength" in m for m in messages_of(effective_record_length=9.0))
    assert any("whole-year" in m for m in messages_of(method="Bootstrap", effective_record_length=80.5))
    assert any("Realizations" in m for m in messages_of(realizations=99))
    assert any("PRNGSeed" in m for m in messages_of(prng_seed=0))
    assert any("ConfidenceIntervalWidth" in m for m in messages_of(confidence_interval_width=1.0))
    linked_gumbel = FrequencyCurve.from_distribution(Gumbel(10.0, 2.0), FrequencyVariable.PRECIPITATION_DEPTH,
                                                     UnitSystem.US_CUSTOMARY, 24.0)
    linked_gumbel.is_uncertain = True
    linked_gumbel.method = FrequencyUncertaintyMethod.LINKED_ASYMPTOTIC_NORMAL
    assert any("GEV" in m for m in linked_gumbel.validate()[1])
    unsorted = certain()
    unsorted.probability_ordinates = [0.01, 0.1, 0.5]
    assert any("ProbabilityOrdinates" in m for m in unsorted.validate()[1])
    beyond = certain()
    beyond.probability_ordinates = [0.5, 0.1, 1e-10]
    assert any("1E-09" in m for m in beyond.validate()[1])
    point_flow = FrequencyCurve.from_distribution(Gumbel(1500.0, 400.0), FrequencyVariable.AVERAGE_FLOW,
                                                  UnitSystem.US_CUSTOMARY, 72.0, DepthBasis.POINT)
    flow_valid, flow_messages = point_flow.validate()
    assert flow_valid and any(m.startswith("Warning:") and "DepthBasis" in m for m in flow_messages)


def test_clone_keeps_identity_and_is_independent() -> None:
    curve = FrequencyCurve.from_distribution(GEV, FrequencyVariable.PRECIPITATION_DEPTH, UnitSystem.US_CUSTOMARY, 72.0,
                                             DepthBasis.POINT)
    curve.name = "Original"
    clone = curve.clone()
    clone.name = "Changed"
    clone.duration_hours = 24.0
    clone.probability_ordinates = [0.5, 0.1, 0.01]
    clone.parent_distribution = GeneralizedExtremeValue(9.0, 2.0, 0.0)
    assert clone.id == curve.id
    assert (curve.name, curve.duration_hours, curve.probability_ordinates.size) == ("Original", 72.0, 39)
    assert curve.parent_distribution.location == 4.0


def test_assign_new_id_changes_identity() -> None:
    curve = FrequencyCurve()
    before = curve.id
    curve.assign_new_id()
    assert curve.id != before


def test_json_round_trip_of_the_configuration_is_exact() -> None:
    curve = FrequencyCurve.from_distribution(Gumbel(1500.0, 400.0), FrequencyVariable.VOLUME, UnitSystem.METRIC, 48.0)
    curve.name = "n"
    curve.probability_ordinates = [0.5, 0.1, 0.01, 0.001]
    first = curve.to_json()
    assert FrequencyCurve.from_json(first).to_json() == first


def test_json_round_trip_with_results_is_bit_identical() -> None:
    curve = estimated_named()
    restored = FrequencyCurve.from_json(curve.to_json())
    assert restored.is_estimated and restored.id == curve.id
    assert bits(restored.results.mean_curve) == bits(curve.results.mean_curve)
    assert bits(restored.results.mode_curve) == bits(curve.results.mode_curve)
    assert bits(restored.results.confidence_intervals) == bits(curve.results.confidence_intervals)
    assert restored.results.parameter_sets.shape == curve.results.parameter_sets.shape
    assert bits(restored.results.parameter_sets[17]) == bits(curve.results.parameter_sets[17])
    assert restored.to_json() == curve.to_json()


def test_json_round_trip_of_an_imported_ensemble(tmp_path: object) -> None:
    curve = gumbel_curve()
    curve.estimate_ensemble(ParameterEnsemble("Gumbel", [[1000.0 + r, 200.0 + r] for r in range(30)],
                                              [1.0 + (r % 2) for r in range(30)]))
    path = tmp_path / "curve.json"  # type: ignore[operator]
    curve.to_json(path)
    restored = FrequencyCurve.from_json(path)
    assert restored.ensemble_imported and restored.ensemble_digest == curve.ensemble_digest
    assert restored.imported_ensemble.size == 30 and restored.imported_ensemble.weights[29] == 2.0
    assert bits(restored.results.mean_curve) == bits(curve.results.mean_curve)
    record = curve.to_dict()
    record["ensemble_digest"] = "0" * 64
    with pytest.raises(ValueError, match="digest"):
        FrequencyCurve.from_dict(record)


def test_record_without_members_takes_the_defaults() -> None:
    curve = FrequencyCurve.from_dict({})
    assert curve.method is FrequencyUncertaintyMethod.LINKED_ASYMPTOTIC_NORMAL
    assert (curve.effective_record_length, curve.realizations, curve.prng_seed) == (150.0, 10000, 12345)
    assert curve.confidence_interval_width == 0.9 and curve.probability_ordinates.size == 39
    assert not curve.is_estimated
    with pytest.raises(ValueError):
        FrequencyCurve.from_dict({"contract": "something.else"})


def test_content_hash_rules() -> None:
    curve = estimated_named()
    digest = curve.content_hash()
    renamed = curve.clone()
    renamed.name = "Other"
    renamed.description = "Other"
    renamed.assign_new_id()
    unestimated = curve.clone()
    unestimated.invalidate_estimate()
    edited = curve.clone()
    edited.effective_record_length = 80.0
    assert renamed.content_hash() == digest
    assert unestimated.content_hash() == digest
    assert edited.content_hash() != digest
    a = gumbel_curve()
    b = a.clone()
    a.estimate_ensemble(ParameterEnsemble("Gumbel", [[1000.0 + r, 200.0] for r in range(5)], [1.0] * 5))
    b.estimate_ensemble(ParameterEnsemble("Gumbel", [[1001.0 + r, 200.0] for r in range(5)], [1.0] * 5))
    assert a.content_hash() != b.content_hash()


@pytest.mark.parametrize("parent", [LogNormal(1.0, 0.2, math.e), LogPearsonTypeIII(1.0, 0.2, 0.3, math.e)],
                         ids=["log_normal", "log_pearson_type_iii"])
def test_a_non_default_log_base_survives_estimation_realizations_json_and_hash(parent: object) -> None:
    def curve_of(distribution: object) -> FrequencyCurve:
        curve = FrequencyCurve.from_distribution(distribution, FrequencyVariable.PRECIPITATION_DEPTH,
                                                 UnitSystem.US_CUSTOMARY, 24.0)
        curve.is_uncertain = True
        curve.method = FrequencyUncertaintyMethod.ASYMPTOTIC_NORMAL
        curve.draw_design = ParameterDrawDesign.SIMPLE_RANDOM
        curve.effective_record_length = 10000.0
        curve.realizations = 200
        return curve

    curve = curve_of(parent)
    curve.estimate()
    # At the longest record the members cluster at the parent, so the mean curve is near the
    # base-e mode curve; a member rebuilt in base 10 would differ by orders of magnitude.
    np.testing.assert_allclose(curve.results.mean_curve, curve.results.mode_curve, rtol=0.05)
    curve.initialize(5, 1)
    assert curve.get_realization(0).base == math.e
    restored = FrequencyCurve.from_json(curve.to_json())
    assert restored.parent_distribution.base == math.e
    assert restored.to_json() == curve.to_json()
    base_ten = curve_of(LogNormal(1.0, 0.2) if isinstance(parent, LogNormal) else LogPearsonTypeIII(1.0, 0.2, 0.3))
    assert restored.content_hash() == curve.content_hash() != base_ten.content_hash()
    certain = FrequencyCurve.from_distribution(parent, FrequencyVariable.PRECIPITATION_DEPTH, UnitSystem.US_CUSTOMARY,
                                               24.0)
    certain.initialize(2, 1)
    assert certain.get_realization(1).base == math.e


def test_the_source_label_does_not_enter_the_content_hash() -> None:
    rows = [[1000.0 + r, 200.0] for r in range(5)]
    a = gumbel_curve()
    b = a.clone()
    a.estimate_ensemble(ParameterEnsemble("Gumbel", rows, [1.0] * 5, source="first run"))
    b.estimate_ensemble(ParameterEnsemble("Gumbel", rows, [1.0] * 5, source="second run"))
    assert a.content_hash() == b.content_hash()


def test_a_record_flagged_imported_without_rows_is_refused() -> None:
    record = gumbel_curve().to_dict()
    record["ensemble_imported"] = True
    record["imported_ensemble"] = None
    with pytest.raises(ValueError, match="imported ensemble is empty"):
        FrequencyCurve.from_dict(record)


def test_summarize_at_without_recorded_parameter_sets_raises() -> None:
    record = estimated_named().to_dict()
    record["results"]["parameter_sets"] = None
    restored = FrequencyCurve.from_dict(record)
    assert restored.is_estimated and restored.stored_ensemble is None
    with pytest.raises(ValueError, match="sampled_distributions"):
        restored.summarize_at([0.5, 0.1])


def test_convert_to_scales_location_and_scale_and_keeps_the_shape() -> None:
    curve = FrequencyCurve.from_distribution(GEV, FrequencyVariable.PRECIPITATION_DEPTH, UnitSystem.US_CUSTOMARY, 72.0)
    metric = curve.convert_to(UnitSystem.METRIC)
    gev = metric.parent_distribution
    assert metric.unit_system is UnitSystem.METRIC
    assert gev.location == pytest.approx(4.0 * 25.4, abs=1e-12) and gev.scale == pytest.approx(25.4, abs=1e-12)
    assert gev.shape == -0.1 and curve.unit_system is UnitSystem.US_CUSTOMARY
    assert curve.convert_to("USCustomary").parent_distribution.parameters.tolist() == curve.parent_distribution.parameters.tolist()


def test_convert_to_rebuilds_an_estimate_and_round_trips() -> None:
    curve = estimated_named()
    metric = curve.convert_to(UnitSystem.METRIC)
    back = metric.convert_to(UnitSystem.US_CUSTOMARY)
    np.testing.assert_allclose(metric.results.mean_curve, curve.results.mean_curve * 25.4, rtol=1e-9)
    np.testing.assert_allclose(back.results.mean_curve, curve.results.mean_curve, rtol=1e-12)


def test_convert_to_an_unsupported_family_raises() -> None:
    curve = FrequencyCurve.from_distribution(LogNormal(1.0, 0.2), FrequencyVariable.PRECIPITATION_DEPTH,
                                             UnitSystem.US_CUSTOMARY, 24.0)
    with pytest.raises(ValueError, match="location"):
        curve.convert_to(UnitSystem.METRIC)


def test_convert_gumbel_flow_and_normal_volume() -> None:
    flow = 0.3048 * 0.3048 * 0.3048
    volume = 43560.0 * flow
    gumbel = FrequencyCurve.from_distribution(Gumbel(1500.0, 400.0), FrequencyVariable.AVERAGE_FLOW,
                                              UnitSystem.US_CUSTOMARY, 72.0).convert_to(UnitSystem.METRIC)
    normal = FrequencyCurve.from_distribution(Normal(100.0, 10.0), FrequencyVariable.VOLUME, UnitSystem.US_CUSTOMARY,
                                              72.0).convert_to(UnitSystem.METRIC)
    assert gumbel.parent_distribution.location == pytest.approx(1500.0 * flow, abs=1e-12)
    assert gumbel.parent_distribution.scale == pytest.approx(400.0 * flow, abs=1e-12)
    assert normal.parent_distribution.mean == pytest.approx(100.0 * volume, abs=1e-9)
    assert normal.parent_distribution.standard_deviation == pytest.approx(10.0 * volume, abs=1e-10)
    assert unit_factor(FrequencyVariable.AVERAGE_FLOW, UnitSystem.METRIC, UnitSystem.US_CUSTOMARY) == 1.0 / flow


# ---------------------------------------------------------------------------- FrequencyCurveEstimationTests


def test_plain_simple_random_mean_curve_is_bit_identical_to_the_expected_curve() -> None:
    curve = make_curve("AsymptoticNormal", "SimpleRandom", 80.0, 1500, 321)
    expected = expected_curve(GEV, 80.0, 1500, 321)
    curve.estimate()
    tabulated = curve.sample_function()
    assert bits(curve.results.mean_curve) == bits(expected.mean_depths)
    probabilities = 1.0 - default_output_aeps()
    assert bits(tabulated.inverse_cdf(probabilities)) == bits(expected.tabulated_curve.inverse_cdf(probabilities))


def test_results_carry_the_mode_intervals_and_parameter_sets() -> None:
    curve = make_curve("LinkedAsymptoticNormal", "LatinHypercube", 100.0, 2000, 12345)
    curve.estimate()
    results = curve.results
    ladder = curve.probability_ordinates
    assert bits(results.mode_curve) == bits(curve.parent_distribution.inverse_cdf(1.0 - ladder))
    assert np.all((results.confidence_intervals[:, 0] < results.mode_curve)
                  & (results.mode_curve < results.confidence_intervals[:, 1]))
    assert results.parameter_sets.shape == (2000, 3)
    assert curve.estimation_warnings == ()


def test_estimate_is_deterministic_and_seed_sensitive() -> None:
    first = make_curve("LinkedAsymptoticNormal", "LatinHypercube", 100.0, 1000, 7)
    again = make_curve("LinkedAsymptoticNormal", "LatinHypercube", 100.0, 1000, 7)
    other = make_curve("LinkedAsymptoticNormal", "LatinHypercube", 100.0, 1000, 8)
    for curve in (first, again, other):
        curve.estimate()
    assert bits(first.results.mean_curve) == bits(again.results.mean_curve)
    assert bits(first.results.mean_curve) != bits(other.results.mean_curve)


def test_estimate_reports_progress_in_blocks() -> None:
    curve = make_curve("AsymptoticNormal", "SimpleRandom", 100.0, 1200, 3)
    values: list[int] = []
    curve.estimate(progress=values.append)
    assert values == [500, 1000, 1200]


def test_cancelled_estimate_leaves_the_curve_unestimated() -> None:
    curve = make_curve("AsymptoticNormal", "SimpleRandom", 100.0, 1200, 3)
    reported: list[int] = []
    with pytest.raises(EstimationCancelled):
        curve.estimate(progress=reported.append, cancel=lambda: bool(reported))
    assert not curve.is_estimated and curve.results is None


SAMPLER_COMPARISON = Path(__file__).resolve().parents[1] / "fixtures" / "inputs" / "frequency" / "sampler_comparison.csv"
"""The reference sampler study, whose bootstrap columns come from ``FrequencyCurve`` with ``Method = Bootstrap``."""


def test_bootstrap_curve_reproduces_the_sampler_study_row() -> None:
    # The seed-12345 plain simple-random row: the sampler study refit 10,000 maximum-likelihood bootstrap replicates of
    # round(115.53...) = 116 values and summarized them; Numerics' BootstrapAnalysis seeds every replicate from
    # the curve seed, so the run reproduces the published row exactly on Windows (the study's platform).
    header, row = None, None
    for line in SAMPLER_COMPARISON.read_text(encoding="utf-8").splitlines():
        if line.startswith("#"):
            continue
        cells = line.split(",")
        if header is None:
            header = cells
        elif cells[:4] == ["blakely_72h", "SimpleRandom", "AsymptoticNormal", "12345"]:
            row = dict(zip(header, cells))
    assert row is not None
    curve = FrequencyCurve.from_distribution(GeneralizedExtremeValue(4.829416469541475, 1.2409349285791116,
                                                                     -0.11361339315050872),
                                             FrequencyVariable.PRECIPITATION_DEPTH, UnitSystem.US_CUSTOMARY, 72.0,
                                             DepthBasis.POINT)
    curve.is_uncertain = True
    curve.method = FrequencyUncertaintyMethod.BOOTSTRAP
    curve.effective_record_length = float(round(float(row["record_length"])))
    curve.realizations = 10000
    curve.prng_seed = 12345
    curve.estimation_method = "MaximumLikelihood"
    reported: list[int] = []
    curve.estimate(progress=reported.append)
    results = curve.results
    computed = [results.mean_curve[-1], results.confidence_intervals[-1, 0], results.confidence_intervals[-1, 1]]
    published = [float(row[name]) for name in ("bootstrap_mean_1e8", "bootstrap_ci_lower_1e8", "bootstrap_ci_upper_1e8")]
    # Exact on the platform that wrote the study; elsewhere the maximum-likelihood refits run on another C runtime.
    np.testing.assert_allclose(computed, published, rtol=0.0 if sys.platform == "win32" else 1e-6, atol=0.0)
    assert reported == [0, 10000]
    assert curve.is_estimated and curve.stored_ensemble is not None


def test_bootstrap_curve_records_its_replicates() -> None:
    curve = FrequencyCurve.from_distribution(Gumbel(1000.0, 200.0), FrequencyVariable.AVERAGE_FLOW,
                                             UnitSystem.US_CUSTOMARY, 72.0)
    curve.is_uncertain = True
    curve.method = FrequencyUncertaintyMethod.BOOTSTRAP
    curve.effective_record_length = 60.0
    curve.realizations = 150
    curve.estimation_method = "MethodOfMoments"
    curve.estimate()
    assert curve.is_estimated
    rows = curve.results.parameter_sets
    assert rows.shape == (150, 2) and np.all(np.isfinite(rows))
    assert curve.results.mean_curve.shape == curve.probability_ordinates.shape


def test_invalid_draws_are_excluded_with_a_warning() -> None:
    plain = FrequencyCurve.from_distribution(GeneralizedExtremeValue(4.0, 1.0, -0.4), FrequencyVariable.PRECIPITATION_DEPTH,
                                             UnitSystem.US_CUSTOMARY, 72.0, DepthBasis.BASIN_AVERAGE, LEGACY)
    plain.is_uncertain = True
    plain.effective_record_length = 10.0
    plain.realizations = 10000
    linked = plain.clone()
    linked.method = FrequencyUncertaintyMethod.LINKED_ASYMPTOTIC_NORMAL
    plain.estimate()
    linked.estimate()
    nan_rows = int(np.count_nonzero(np.isnan(plain.results.parameter_sets[:, 1])))
    assert nan_rows > 0
    assert len(plain.estimation_warnings) == 1 and str(nan_rows) in plain.estimation_warnings[0]
    assert linked.estimation_warnings == ()


def test_invalid_configuration_raises_naming_the_member() -> None:
    curve = make_curve("AsymptoticNormal", "SimpleRandom", 100.0, 50, 1)
    with pytest.raises(RuntimeError, match="Realizations"):
        curve.estimate()


def test_certain_curve_estimates_the_mode_only() -> None:
    curve = FrequencyCurve.from_distribution(GEV, FrequencyVariable.PRECIPITATION_DEPTH, UnitSystem.US_CUSTOMARY, 72.0)
    curve.estimate()
    assert curve.is_estimated and curve.results.mode_curve is not None and curve.results.mean_curve is None
    assert curve.sample_function().parameters.tolist() == GEV.parameters.tolist()


def test_sample_function_of_an_unestimated_uncertain_curve_raises() -> None:
    with pytest.raises(RuntimeError):
        make_curve("AsymptoticNormal", "SimpleRandom", 100.0, 500, 1).sample_function()


def test_only_hashed_changes_invalidate_the_estimate() -> None:
    curve = make_curve("AsymptoticNormal", "SimpleRandom", 100.0, 500, 1)
    curve.estimate()
    curve.name = "Renamed"
    after_rename = curve.is_estimated
    curve.effective_record_length = 100.0
    after_same_value = curve.is_estimated
    curve.effective_record_length = 120.0
    assert after_rename and after_same_value and not curve.is_estimated


def test_equal_weight_import_summarizes_and_aligns() -> None:
    curve = gumbel_curve()
    curve.estimate_ensemble(gumbel_rows(*([1.0] * 25)))
    assert curve.ensemble_imported and curve.is_uncertain and curve.realizations == 25
    assert curve.results.mean_curve is not None and len(curve.ensemble_digest) == 64


def test_imports_smaller_than_the_sampling_minimum_validate() -> None:
    one, eight = gumbel_curve(), gumbel_curve()
    one.estimate_ensemble(gumbel_rows(1.0))
    eight.estimate_ensemble(gumbel_rows(*([1.0] * 8)))
    assert one.validate()[0], one.validate()[1]
    assert eight.validate()[0], eight.validate()[1]
    assert one.realizations == 1


def test_weighted_import_resamples_deterministically() -> None:
    weights = (5.0, 1.0, 1.0, 3.0, 0.5, 2.0)
    first, again, other = gumbel_curve(), gumbel_curve(), gumbel_curve()
    other.prng_seed = 999
    for curve in (first, again, other):
        curve.estimate_ensemble(gumbel_rows(*weights))
    assert bits(first.results.mean_curve) == bits(again.results.mean_curve)
    assert bits(first.results.mean_curve) != bits(other.results.mean_curve)


def test_digest_tracks_rows_and_weights() -> None:
    a, b, c = gumbel_curve(), gumbel_curve(), gumbel_curve()
    a.estimate_ensemble(gumbel_rows(1, 1, 1))
    b.estimate_ensemble(gumbel_rows(1, 1, 1))
    c.estimate_ensemble(gumbel_rows(1, 1, 2))
    assert a.ensemble_digest == b.ensemble_digest != c.ensemble_digest


def test_invalid_imports_raise() -> None:
    curve = gumbel_curve()
    with pytest.raises(TypeError):
        curve.estimate_ensemble(None)
    with pytest.raises(TypeError):
        curve.estimate_ensemble([[1.0, 2.0]])
    with pytest.raises(ValueError):
        curve.estimate_ensemble(ParameterEnsemble("GeneralizedExtremeValue", [[1.0, 2.0, 0.0]]))
    for build in (lambda: ParameterEnsemble("Gumbel", np.zeros((0, 2))),
                  lambda: ParameterEnsemble("Gumbel", [[math.nan, 200.0], [1010.0, 201.0]], [1.0, 1.0]),
                  lambda: gumbel_rows(1, -1), lambda: gumbel_rows(1, math.inf)):
        with pytest.raises(ValueError):
            build()


def test_reestimate_uses_the_stored_rows() -> None:
    curve = gumbel_curve()
    curve.estimate_ensemble(gumbel_rows(*([1.0] * 40)))
    mean = curve.results.mean_curve.copy()
    lower = curve.results.confidence_intervals[10, 0]
    curve.confidence_interval_width = 0.5
    curve.estimate()
    assert curve.ensemble_imported
    assert bits(curve.results.mean_curve) == bits(mean)
    assert curve.results.confidence_intervals[10, 0] != lower


def test_clear_imported_ensemble_returns_to_drawing() -> None:
    curve = gumbel_curve()
    curve.estimate_ensemble(gumbel_rows(1, 1, 1))
    curve.clear_imported_ensemble()
    assert not curve.ensemble_imported and not curve.is_estimated
    assert curve.ensemble_digest == "" and curve.imported_ensemble is None
    assert curve.realizations == FrequencyCurve.DEFAULT_REALIZATIONS
    assert all("Realizations" not in m for m in curve.validate()[1])


def test_unequal_weights_serve_the_summarized_resample() -> None:
    curve = gumbel_curve()
    curve.estimate_ensemble(gumbel_rows(1.0, 0.0, 0.0, 0.0))
    curve.initialize(4, 2026)
    display = curve.summarize_at(curve.probability_ordinates)
    for i in range(4):
        assert curve.get_realization(i).parameters.tolist() == [1000.0, 200.0]
    assert curve.stored_ensemble.size == 4
    assert bits(curve.results.mean_curve) == bits(display.mean_curve)
    assert curve.imported_ensemble.size == 4 and curve.imported_ensemble.weights[1] == 0.0


def test_a_finite_invalid_row_is_never_served() -> None:
    curve = gumbel_curve()
    curve.estimate_ensemble(ParameterEnsemble("Gumbel", [[1000.0, 200.0], [1000.0, -5.0], [1020.0, 202.0]],
                                              [1.0, 1.0, 1.0]))
    curve.initialize(3, 2026)
    assert curve.stored_ensemble.size == 2
    assert any(w.startswith("Warning:") and "invalid" in w for w in curve.estimation_warnings)
    assert all(curve.get_realization(i).parameters[1] > 0.0 for i in range(3))
    assert bits(curve.results.mean_curve) == bits(curve.summarize_at(curve.probability_ordinates).mean_curve)


def test_an_import_with_every_row_invalid_leaves_the_curve_unchanged() -> None:
    certain, imported = gumbel_curve(), gumbel_curve()
    imported.estimate_ensemble(gumbel_rows(1, 1, 1))
    digest, results = imported.ensemble_digest, imported.results
    invalid = ParameterEnsemble("Gumbel", [[1000.0, -1.0], [1000.0, -2.0]], [1.0, 1.0])
    with pytest.raises(RuntimeError):
        certain.estimate_ensemble(invalid)
    with pytest.raises(RuntimeError):
        imported.estimate_ensemble(invalid)
    assert not certain.ensemble_imported and not certain.is_uncertain
    assert certain.imported_ensemble is None and certain.realizations == FrequencyCurve.DEFAULT_REALIZATIONS
    assert imported.ensemble_digest == digest and imported.results is results and imported.imported_ensemble.size == 3


# ---------------------------------------------------------------------------- FrequencyCurveRealizationTests


def estimated(realizations: int) -> FrequencyCurve:
    """Return the realization tests' estimated curve (linked Latin hypercube at 100 years)."""
    curve = make_curve("LinkedAsymptoticNormal", "LatinHypercube", 100.0, realizations, 12345)
    curve.estimate()
    return curve


def test_initialize_with_matching_counts_is_the_identity() -> None:
    curve = estimated(300)
    curve.initialize(300, 5)
    stored = curve.stored_ensemble.values
    for i in range(300):
        assert curve.get_realization(i).parameters.tolist() == stored[i].tolist()


def test_initialize_with_differing_counts_resamples_deterministically() -> None:
    curve = estimated(300)
    stored = {tuple(row) for row in curve.stored_ensemble.values.tolist()}
    curve.initialize(77, 2026)
    first = [curve.get_realization(i).parameters.tolist() for i in range(77)]
    curve.initialize(77, 2026)
    again = [curve.get_realization(i).parameters.tolist() for i in range(77)]
    assert first == again and all(tuple(row) in stored for row in first)


def test_realizations_are_distinct_instances_with_stable_lookup() -> None:
    curve = estimated(200)
    curve.initialize(200, 1)
    assert curve.get_realization(0) is not curve.get_realization(1)
    assert curve.get_realization(3) is curve.get_realization(3)


def test_realization_guards() -> None:
    unestimated = FrequencyCurve.from_distribution(GEV, FrequencyVariable.PRECIPITATION_DEPTH, UnitSystem.US_CUSTOMARY,
                                                   72.0)
    unestimated.is_uncertain = True
    curve = estimated(200)
    with pytest.raises(RuntimeError):
        unestimated.initialize(10, 1)
    with pytest.raises(RuntimeError):
        curve.get_realization(0)
    curve.initialize(10, 1)
    with pytest.raises(IndexError):
        curve.get_realization(10)
    with pytest.raises(ValueError):
        curve.initialize(0, 1)
    with pytest.raises(TypeError):
        curve.assign_percentiles(None)
    assert not curve.requires_percentiles


def test_a_certain_curve_serves_parent_copies() -> None:
    curve = FrequencyCurve.from_distribution(GEV, FrequencyVariable.PRECIPITATION_DEPTH, UnitSystem.US_CUSTOMARY, 72.0)
    curve.initialize(3, 1)
    assert curve.get_realization(0) is not curve.get_realization(1)
    assert curve.get_realization(2).parameters.tolist() == GEV.parameters.tolist()


def test_summarize_at_uses_the_stored_ensemble() -> None:
    curve = estimated(1000)
    fine = [math.pow(10.0, -0.1 * k - 0.01) for k in range(80)]
    same = curve.summarize_at(curve.probability_ordinates)
    display = curve.summarize_at(fine)
    assert bits(curve.results.mean_curve) == bits(same.mean_curve)
    assert np.all(np.diff(display.mean_curve) >= 0.0)
    with pytest.raises(ValueError):
        curve.summarize_at([0.5, 0.6])
    with pytest.raises(RuntimeError):
        FrequencyCurve().summarize_at([0.5, 0.1])


# ---------------------------------------------------------------------------- FrequencyCurveUncertaintyOptionsTests


def test_default_options_match_the_model_defaults() -> None:
    model = FrequencyCurve()
    assert not DEFAULT.is_uncertain
    assert (DEFAULT.method, DEFAULT.draw_design) == (model.method, model.draw_design)
    assert (DEFAULT.effective_record_length, DEFAULT.estimation_method, DEFAULT.realizations) == (
        model.effective_record_length, model.estimation_method, model.realizations)
    assert (DEFAULT.confidence_interval_width, DEFAULT.prng_seed) == (model.confidence_interval_width, model.prng_seed)
    assert DEFAULT == FrequencyCurveUncertaintyOptions()


def test_legacy_options_are_plain_simple_random() -> None:
    assert LEGACY.method is FrequencyUncertaintyMethod.ASYMPTOTIC_NORMAL
    assert LEGACY.draw_design is ParameterDrawDesign.SIMPLE_RANDOM
    assert LEGACY == dataclasses.replace(DEFAULT, method="AsymptoticNormal", draw_design="SimpleRandom")


def test_options_validation_matrix() -> None:
    assert DEFAULT.validate()[0] and LEGACY.validate()[0]
    cases = [({"effective_record_length": 9.0}, "EffectiveRecordLength"),
             ({"effective_record_length": 10001.0}, "EffectiveRecordLength"),
             ({"effective_record_length": math.nan}, "EffectiveRecordLength"),
             ({"method": "Bootstrap", "effective_record_length": 80.5}, "whole-year"),
             ({"realizations": 99}, "Realizations"), ({"realizations": 1000001}, "Realizations"),
             ({"confidence_interval_width": 0.0}, "ConfidenceIntervalWidth"),
             ({"confidence_interval_width": 1.0}, "ConfidenceIntervalWidth"), ({"prng_seed": 0}, "PRNGSeed")]
    for changes, text in cases:
        is_valid, messages = dataclasses.replace(DEFAULT, **changes).validate()
        assert not is_valid and any(m.startswith("Error:") and text in m for m in messages), text
    with pytest.raises(ValueError):
        dataclasses.replace(DEFAULT, method="NotAMethod")
    with pytest.raises(ValueError):
        dataclasses.replace(DEFAULT, draw_design="NotADesign")
    assert dataclasses.replace(DEFAULT, method="Bootstrap", effective_record_length=80.0).validate()[0]


def test_from_distribution_with_invalid_options_raises() -> None:
    with pytest.raises(ValueError, match="Realizations"):
        FrequencyCurve.from_distribution(GEV, FrequencyVariable.PRECIPITATION_DEPTH, UnitSystem.US_CUSTOMARY, 24.0,
                                         DepthBasis.POINT, dataclasses.replace(DEFAULT, realizations=10))
    with pytest.raises(TypeError):
        FrequencyCurve.from_distribution(None, FrequencyVariable.PRECIPITATION_DEPTH, UnitSystem.US_CUSTOMARY, 24.0)


def test_from_distribution_without_options_applies_the_default() -> None:
    implicit = FrequencyCurve.from_distribution(GEV, FrequencyVariable.PRECIPITATION_DEPTH, UnitSystem.US_CUSTOMARY, 24.0)
    explicit = FrequencyCurve.from_distribution(GEV, FrequencyVariable.PRECIPITATION_DEPTH, UnitSystem.US_CUSTOMARY, 24.0,
                                                DepthBasis.BASIN_AVERAGE, DEFAULT)
    assert not implicit.is_uncertain
    assert implicit.method is FrequencyUncertaintyMethod.LINKED_ASYMPTOTIC_NORMAL
    assert implicit.draw_design is ParameterDrawDesign.LATIN_HYPERCUBE
    assert implicit.content_hash() == explicit.content_hash()


def test_legacy_options_reproduce_the_previous_factory_members() -> None:
    legacy = FrequencyCurve.from_distribution(Gumbel(1500.0, 400.0), FrequencyVariable.AVERAGE_FLOW, UnitSystem.METRIC,
                                              72.0, DepthBasis.BASIN_AVERAGE, LEGACY)
    record = legacy.to_dict()
    assert (record["is_uncertain"], record["method"], record["draw_design"]) == (False, "AsymptoticNormal",
                                                                                 "SimpleRandom")
    assert (record["effective_record_length"], record["estimation_method"], record["realizations"]) == (
        150.0, "MethodOfMoments", 10000)
    assert (record["prng_seed"], record["confidence_interval_width"]) == (12345, 0.9)
    assert legacy.validate()[0]


def test_uncertain_options_honour_every_member() -> None:
    options = FrequencyCurveUncertaintyOptions(is_uncertain=True, method="AsymptoticNormal",
                                               draw_design="LatinHypercube", effective_record_length=87.5,
                                               estimation_method="MaximumLikelihood", realizations=400,
                                               confidence_interval_width=0.8, prng_seed=777)
    manual = FrequencyCurve.from_distribution(GEV, FrequencyVariable.PRECIPITATION_DEPTH, UnitSystem.US_CUSTOMARY, 24.0,
                                              DepthBasis.POINT, LEGACY)
    manual.is_uncertain = True
    manual.draw_design = "LatinHypercube"
    manual.effective_record_length = 87.5
    manual.estimation_method = "MaximumLikelihood"
    manual.realizations = 400
    manual.confidence_interval_width = 0.8
    manual.prng_seed = 777
    curve = FrequencyCurve.from_distribution(GEV, FrequencyVariable.PRECIPITATION_DEPTH, UnitSystem.US_CUSTOMARY, 24.0,
                                             DepthBasis.POINT, options)
    curve.estimate()
    manual.estimate()
    assert curve.is_uncertain and curve.method is FrequencyUncertaintyMethod.ASYMPTOTIC_NORMAL
    assert curve.draw_design is ParameterDrawDesign.LATIN_HYPERCUBE
    assert (curve.effective_record_length, curve.estimation_method, curve.realizations) == (87.5, "MaximumLikelihood",
                                                                                             400)
    assert (curve.confidence_interval_width, curve.prng_seed) == (0.8, 777)
    assert curve.content_hash() == manual.content_hash()
    assert bits(curve.results.mean_curve) == bits(manual.results.mean_curve)


def test_default_uncertain_options_equal_a_new_curve() -> None:
    fresh = FrequencyCurve()
    fresh.parent_distribution = GEV
    fresh.duration_hours = 24.0
    fresh.realizations = 300
    curve = FrequencyCurve.from_distribution(GEV, FrequencyVariable.PRECIPITATION_DEPTH, UnitSystem.US_CUSTOMARY, 24.0,
                                             DepthBasis.BASIN_AVERAGE,
                                             dataclasses.replace(DEFAULT, is_uncertain=True, realizations=300))
    curve.estimate()
    fresh.estimate()
    assert bits(fresh.results.mean_curve) == bits(curve.results.mean_curve)
    assert bits(fresh.results.mode_curve) == bits(curve.results.mode_curve)


def test_summary_table_and_parquet(tmp_path: object) -> None:
    pytest.importorskip("pyarrow")
    import pyarrow.parquet as pq

    curve = make_curve("AsymptoticNormal", "SimpleRandom", 100.0, 300, 5)
    with pytest.raises(RuntimeError):
        curve.summary_table()
    curve.estimate()
    table = curve.summary_table()
    assert sorted(table) == ["aep", "lower", "mean", "mode", "upper"]
    path = curve.to_parquet(tmp_path / "curve.parquet")  # type: ignore[operator]
    read = pq.read_table(path)
    assert read.schema.metadata[b"contract"] == b"stochastics.frequency.curve"
    assert np.array_equal(read.column("mean").to_numpy(), table["mean"])


def test_imported_weights_decide_the_realizations_when_the_count_equals_the_rows() -> None:
    # The served ensemble is the equal-weight resample of the import (drawn by weight with prng_seed), so the
    # identity map at an equal count already serves the rows in proportion to their weights.
    shares = []
    for seed in range(200):
        curve = gumbel_curve()
        curve.prng_seed = seed
        curve.estimate_ensemble(gumbel_rows(0.98, 0.01, 0.01))
        curve.initialize(3, seed)
        served = [curve.get_realization(i).parameters.tolist() for i in range(3)]
        assert curve.stored_ensemble.row_weights.tolist() == [1.0, 1.0, 1.0]
        shares.append(sum(row == [1000.0, 200.0] for row in served) / 3.0)
    assert float(np.mean(shares)) > 0.9
