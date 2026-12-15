"""Certain empirical hazards retain their source support without introducing uncertainty."""

import dataclasses

import numpy as np
import pytest

from stochastics.frequency.curve import FrequencyCurve, FrequencyCurveUncertaintyOptions
from stochastics.frequency.enums import ExtrapolationSides
from stochastics.frequency.tabular import EmpiricalDistribution, create_tabulated_curve
from stochastics.frequency.ensemble import ParameterEnsemble
from pynumerics.enums import Transform


def make_curve(table):
    return FrequencyCurve.from_distribution(table, "PrecipitationDepth", "Metric", 72.0, "Point")


def test_certain_table_point_estimate_and_realizations_preserve_nodes():
    table = create_tabulated_curve([0.9, 0.1, 1e-8], [3.0, 8.0, 20.0])
    curve = make_curve(table)
    assert curve.validate() == (True, [])
    assert not curve.is_uncertain and not curve.requires_percentiles
    point = curve.sample_function()
    assert point is not table
    np.testing.assert_array_equal(point.inverse_cdf(table.probabilities), [3.0, 8.0, 20.0])
    # Normal-Z symmetry gives the midpoint at p=.5 independently of the implementation.
    assert point.inverse_cdf(0.5) == pytest.approx(5.5, abs=1e-14)
    curve.initialize(3, 153)
    for i in range(3):
        np.testing.assert_array_equal(curve.get_realization(i).inverse_cdf(table.probabilities), table.x_values)
    curve.estimate()
    assert curve.results.mean_curve is None
    assert curve.results.confidence_intervals is None
    assert curve.stored_ensemble is None


def test_table_clone_and_json_retain_transforms_and_exact_source_aeps():
    table = create_tabulated_curve([0.9, 0.1, 1e-8], [3.0, 8.0, 20.0])
    table.x_transform = Transform.LOGARITHMIC
    table.extrapolation = ExtrapolationSides.BOTH
    curve = make_curve(table)
    curve.estimate()
    clone = curve.clone()
    restored = FrequencyCurve.from_json(curve.to_json())
    for other in (clone, restored):
        assert other.id == curve.id
        assert other.content_hash() == curve.content_hash()
        assert other.parent_distribution is not table
        assert other.parent_distribution.x_transform == Transform.LOGARITHMIC
        assert other.parent_distribution.extrapolation == ExtrapolationSides.BOTH
        assert other.parent_distribution.source_aeps.tolist() == [0.9, 0.1, 1e-8]
        np.testing.assert_array_equal(other.sample_function().inverse_cdf([0.01, 0.5, 0.99]), table.inverse_cdf([0.01, 0.5, 0.99]))
    replacement = clone.parent_distribution
    replacement.x_transform = Transform.NONE
    clone.parent_distribution = replacement
    assert table.x_transform == Transform.LOGARITHMIC
    assert clone.content_hash() != curve.content_hash()
    restored.name = "Renamed"
    assert restored.content_hash() == curve.content_hash()


def test_empirical_parent_rejects_uncertainty_without_mutating_the_curve():
    table = EmpiricalDistribution([3.0, 8.0], [0.1, 0.9])
    curve = make_curve(table)
    with pytest.raises(ValueError, match="empirical.*certain"):
        curve.is_uncertain = True
    with pytest.raises(ValueError, match="empirical.*certain"):
        FrequencyCurve.from_distribution(
            table, "PrecipitationDepth", "Metric", 72.0,
            uncertainty=dataclasses.replace(FrequencyCurveUncertaintyOptions.DEFAULT, is_uncertain=True))
    with pytest.raises(ValueError, match="empirical.*parameter ensemble"):
        curve.estimate_ensemble(ParameterEnsemble("Gumbel", [[3.0, 1.0]]))
    assert not curve.is_uncertain and curve.imported_ensemble is None


def test_empirical_record_refuses_forged_uncertainty():
    curve = make_curve(EmpiricalDistribution([3.0, 8.0], [0.1, 0.9]))
    record = curve.to_dict()
    record["is_uncertain"] = True
    with pytest.raises(ValueError, match="empirical.*certain"):
        FrequencyCurve.from_dict(record)


def test_empirical_record_refuses_invented_spread_in_a_certain_result():
    curve = make_curve(EmpiricalDistribution([3.0, 8.0], [0.1, 0.9]))
    curve.estimate()
    record = curve.to_dict()
    record["results"]["mean_curve"] = [1.0] * len(curve.probability_ordinates)
    with pytest.raises(ValueError, match="empirical.*uncertainty"):
        FrequencyCurve.from_dict(record)


def test_empirical_clone_estimate_does_not_share_a_mutable_parent():
    curve = make_curve(EmpiricalDistribution([3.0, 8.0], [0.1, 0.9]))
    curve.estimate()
    clone = curve.clone()
    clone.results.parent.x_transform = Transform.LOGARITHMIC
    assert curve.results.parent.x_transform == Transform.NONE


@pytest.mark.parametrize("construction", ["factory", "assignment", "clone", "json"])
def test_empirical_parent_ownership_prevents_stale_summaries_and_realizations(construction):
    table = EmpiricalDistribution([3.0, 8.0], [0.1, 0.9])
    curve = make_curve(table)
    if construction == "assignment":
        curve.parent_distribution = table
    elif construction == "clone":
        curve = curve.clone()
    elif construction == "json":
        curve = FrequencyCurve.from_json(curve.to_json())
    curve.estimate()
    curve.initialize(1, 123)
    original_hash = curve.content_hash()
    original_mode = curve.results.mode_curve.copy()
    original_values = curve.sample_function().inverse_cdf([0.1, 0.5, 0.9])
    for exposed in (table, curve.parent_distribution, curve.results.parent, curve.get_realization(0)):
        exposed.x_transform = Transform.LOGARITHMIC
        assert curve.content_hash() == original_hash
        assert curve.parent_distribution.x_transform == Transform.NONE
        assert curve.results.parent.x_transform == Transform.NONE
        np.testing.assert_array_equal(curve.results.mode_curve, original_mode)
        np.testing.assert_array_equal(curve.sample_function().inverse_cdf([0.1, 0.5, 0.9]), original_values)
        np.testing.assert_array_equal(curve.get_realization(0).inverse_cdf([0.1, 0.5, 0.9]), original_values)

    replacement = curve.parent_distribution
    replacement.x_transform = Transform.LOGARITHMIC
    curve.parent_distribution = replacement
    assert curve.content_hash() != original_hash
    assert curve.results is None
    with pytest.raises(RuntimeError, match="initialized"):
        curve.get_realization(0)
    replacement.x_transform = Transform.NONE
    assert curve.parent_distribution.x_transform == Transform.LOGARITHMIC
    curve.estimate()
    np.testing.assert_array_equal(
        curve.results.mode_curve, curve.sample_function().inverse_cdf(1.0 - curve.probability_ordinates))
