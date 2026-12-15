"""Tabulated curves: ``EmpiricalDistribution``, ``create_tabulated_curve`` and ``TabularFrequencyCurve`` (the JSON
form and content hash replace an XML form)."""

from __future__ import annotations

import math
import re

import numpy as np
import pytest

from stochastics.frequency.enums import DepthBasis, ExtrapolationSides, FrequencyVariable
from stochastics.frequency.tabular import (
    EmpiricalDistribution,
    TabularFrequencyCurve,
    UncertainPairedData,
    create_tabulated_curve,
)
from pynumerics.distributions import LogNormal, Normal
from pynumerics.enums import Transform


def make_tabular_curve() -> TabularFrequencyCurve:
    """Return a curve: non-exceedance 0.5 to 0.999 with normal uncertainty at 10 percent."""
    probabilities = [0.5, 0.9, 0.99, 0.999]
    means = [1000.0, 1800.0, 2600.0, 3400.0]
    return TabularFrequencyCurve(UncertainPairedData(probabilities, [Normal(m, 0.1 * m) for m in means]))


def test_create_tabulated_curve_exact_monotone_and_validated() -> None:
    aeps = [0.5, 0.1, 0.01, 0.001]
    depths = [3.0, 4.5, 6.8, 9.2]
    curve = create_tabulated_curve(aeps, depths)
    for aep, depth in zip(aeps, depths):
        assert curve.inverse_cdf(1.0 - aep) == pytest.approx(depth, abs=1e-12)
    probabilities = np.arange(0.5, 0.999, 0.0005)
    assert np.all(np.diff(curve.inverse_cdf(probabilities)) >= 0.0)
    assert curve.inverse_cdf(1.0 - 1e-6) == 9.2
    assert curve.inverse_cdf(0.1) == 3.0
    assert create_tabulated_curve(aeps[::-1], depths[::-1]).inverse_cdf(0.95) == curve.inverse_cdf(0.95)
    with pytest.raises(TypeError):
        create_tabulated_curve(None, depths)
    for bad_aeps, bad_depths in (([0.5], [3.0]), (aeps, [3.0, 4.5]), ([0.5, 1.0], [3.0, 4.5]), ([0.5, 0.5], [3.0, 4.5]),
                                 ([0.5, 0.1], [4.5, 3.0]), ([0.5, 0.1], [3.0, math.nan])):
        with pytest.raises(ValueError):
            create_tabulated_curve(bad_aeps, bad_depths)


def test_tabulated_curve_is_exact_at_every_node_in_both_directions() -> None:
    aeps = [0.99, 0.5, 0.1, 0.01, 1e-4]
    depths = [1.0, 2.0, 3.5, 6.0, 11.0]
    curve = create_tabulated_curve(aeps, depths)
    for aep, depth in zip(aeps, depths):
        assert curve.inverse_cdf(1.0 - aep) == pytest.approx(depth, rel=1e-12)
        assert curve.cdf(depth) == pytest.approx(1.0 - aep, abs=1e-12)
    assert curve.cdf(0.5) == pytest.approx(0.01, abs=1e-12) and curve.cdf(20.0) == pytest.approx(1.0 - 1e-4, abs=1e-12)


def test_empirical_distribution_far_tail_floors_and_extrapolation() -> None:
    table = EmpiricalDistribution([3.0, 4.5, 6.8], [0.5, 0.9, 0.99])
    assert table.inverse_cdf(0.0) == 3.0 and table.inverse_cdf(1.0) == 6.8
    assert table.inverse_cdf(1e-17) == 3.0 and table.inverse_cdf(1.0 - 1e-17) == 6.8
    assert table.cdf(2.0) == 0.5 and table.cdf(7.0) == 0.99
    open_table = EmpiricalDistribution([3.0, 4.5, 6.8], [0.5, 0.9, 0.99], extrapolation=ExtrapolationSides.BOTH)
    assert open_table.inverse_cdf(0.999) > 6.8 and open_table.inverse_cdf(0.2) < 3.0
    assert open_table.cdf(7.0) > 0.99
    with pytest.raises(ValueError):
        table.inverse_cdf(1.5)
    invalid = EmpiricalDistribution([3.0, 2.0], [0.5, 0.9])
    assert not invalid.parameters_valid
    with pytest.raises(ValueError):
        invalid.cdf(2.5)
    with pytest.raises(ValueError):
        EmpiricalDistribution([1.0, 2.0], [0.5])
    assert EmpiricalDistribution([1.0, 2.0], [0.1, 0.9], x_transform=Transform.LOGARITHMIC).inverse_cdf(0.5) > 1.0


def test_empirical_nodes_follow_the_ordered_paired_data_rule() -> None:
    infinite = EmpiricalDistribution([1.0, math.inf, 3.0], [0.1, 0.5, 0.9])
    tied = EmpiricalDistribution([1.0, 2.0, 3.0], [0.1, 0.5, 0.5])
    falling = EmpiricalDistribution([1.0, 2.0, 3.0], [0.1, 0.5, 0.4])
    outside = EmpiricalDistribution([1.0, 2.0, 3.0], [0.1, 0.5, 1.5])
    assert not infinite.parameters_valid
    # Numerics reports the OrderedPairedData messages when an invalid table is evaluated.
    for table, message in ((infinite, "X value can not be infinity. X values must increase."),
                           (tied, "Y values must be strictly increasing."), (falling, "Y values must increase."),
                           (outside, "Empirical probabilities must be finite and between zero and one.")):
        assert not table.parameters_valid
        with pytest.raises(ValueError, match="^" + re.escape(message)):
            table.inverse_cdf(0.5)
    # The last node is checked like every other node.
    assert not EmpiricalDistribution([1.0, 2.0, math.inf], [0.1, 0.5, 0.9]).parameters_valid
    with pytest.raises(ValueError, match="^Probability must be between 0 and 1."):
        EmpiricalDistribution([1.0, 2.0], [0.1, 0.9]).inverse_cdf(math.nan)


def test_percentiles_outside_the_open_unit_interval_are_refused() -> None:
    # Percentiles 0 and 1 give infinite quantiles of an unbounded node distribution: validate and initialize refuse
    # them before any realization exists.
    for percentiles in ([0.0, 0.5], [0.5, 1.0], [-0.1, 0.5], [0.5, math.nan]):
        curve = make_tabular_curve()
        curve.assign_percentiles(percentiles)
        is_valid, messages = curve.validate()
        assert not is_valid and any("percentiles must lie in (0, 1)" in m for m in messages), percentiles
        with pytest.raises(RuntimeError, match=r"percentiles must lie in \(0, 1\)"):
            curve.initialize(2, 1)


def test_initialize_refuses_a_realization_whose_node_quantiles_cross() -> None:
    # The wide lower node crosses the narrow upper one at high percentiles: 10 + 5 z > 12 + 0.5 z for z > 0.44.
    curve = TabularFrequencyCurve(UncertainPairedData([0.5, 0.9], [Normal(10.0, 5.0), Normal(12.0, 0.5)]))
    curve.assign_percentiles([0.05, 0.5, 0.95])
    with pytest.raises(ValueError, match="realization 2 .*strictly increasing"):
        curve.initialize(3, 1)
    curve.assign_percentiles([0.05, 0.5, 0.6])
    curve.initialize(3, 1)
    assert all(curve.get_realization(i).parameters_valid for i in range(3))


def test_validate_matrix() -> None:
    none_valid, none_messages = TabularFrequencyCurve().validate()
    one_valid, one_messages = TabularFrequencyCurve(UncertainPairedData([0.5], [Normal(10.0, 1.0)])).validate()
    bad_valid, bad_messages = TabularFrequencyCurve(
        UncertainPairedData([0.5, 1.5], [Normal(10.0, 1.0), Normal(20.0, 2.0)])).validate()
    assert not none_valid and any("at least two tabulated nodes" in m for m in none_messages)
    assert not one_valid and any("at least two tabulated nodes" in m for m in one_messages)
    assert not bad_valid and any("strictly increasing non-exceedance probabilities in (0, 1)" in m for m in bad_messages)
    assert make_tabular_curve().validate()[0]


def test_validate_descriptors() -> None:
    negative = make_tabular_curve()
    negative.duration_hours = -1.0
    point_flow = make_tabular_curve()
    point_flow.variable = FrequencyVariable.AVERAGE_FLOW
    point_flow.depth_basis = DepthBasis.POINT
    assert not negative.validate()[0]
    point_valid, point_messages = point_flow.validate()
    assert point_valid and any(m.startswith("Warning:") for m in point_messages)


def test_initialize_draws_co_monotonic_percentile_curves() -> None:
    curve = make_tabular_curve()
    curve.assign_percentiles([0.5] * 5 + [0.95])
    curve.initialize(6, seed=99)
    median = curve.get_realization(0)
    assert median.inverse_cdf(0.5) == pytest.approx(1000.0, abs=1e-9)
    assert median.inverse_cdf(0.99) == pytest.approx(2600.0, abs=1e-9)
    upper = curve.get_realization(5)
    assert upper.inverse_cdf(0.5) > median.inverse_cdf(0.5) and upper.inverse_cdf(0.999) > median.inverse_cdf(0.999)
    with pytest.raises(RuntimeError):
        make_tabular_curve().initialize(4, 1)


def test_sample_function_is_the_co_monotonic_median() -> None:
    curve = make_tabular_curve()
    median = curve.sample_function()
    curve.assign_percentiles([0.5])
    curve.initialize(1, 1)
    for p in np.arange(0.05, 1.0, 0.1):
        assert curve.get_realization(0).inverse_cdf(p) == median.inverse_cdf(p)
    with pytest.raises(RuntimeError):
        TabularFrequencyCurve().sample_function()


def test_initialize_with_a_percentile_count_mismatch_raises() -> None:
    curve = make_tabular_curve()
    curve.assign_percentiles([0.2, 0.8])
    with pytest.raises(RuntimeError):
        curve.initialize(3, 1)


def test_get_realization_guards_and_reset() -> None:
    curve = make_tabular_curve()
    curve.assign_percentiles([0.5, 0.6])
    with pytest.raises(RuntimeError):
        curve.get_realization(0)
    curve.initialize(2, 1)
    with pytest.raises(IndexError):
        curve.get_realization(2)
    with pytest.raises(ValueError):
        curve.initialize(0, 1)
    curve.duration_hours = 72.0
    assert curve.get_realization(1) is not None
    curve.curve = make_tabular_curve().curve
    with pytest.raises(RuntimeError):
        curve.get_realization(0)


def test_json_round_trip_and_clone() -> None:
    curve = make_tabular_curve()
    curve.name = "Legacy"
    curve.variable = FrequencyVariable.AVERAGE_FLOW
    curve.duration_hours = 72.0
    restored = TabularFrequencyCurve.from_dict(curve.to_dict())
    assert restored.to_dict() == curve.to_dict()
    clone = curve.clone()
    clone.name = "Changed"
    assert clone.id == curve.id and curve.name == "Legacy"
    assert curve.requires_percentiles and curve.is_uncertain


def test_uncertain_nodes_keep_a_non_default_log_base() -> None:
    def curve_with_base(base: float) -> TabularFrequencyCurve:
        return TabularFrequencyCurve(UncertainPairedData([0.5, 0.9], [LogNormal(3.0, 0.1, base),
                                                                    LogNormal(3.2, 0.1, base)]))

    natural = curve_with_base(math.e)
    restored = TabularFrequencyCurve.from_dict(natural.to_dict())
    assert [d.base for d in restored.curve.distributions] == [math.e, math.e]
    assert restored.to_dict() == natural.to_dict()
    assert restored.content_hash() == natural.content_hash() != curve_with_base(10.0).content_hash()
    assert restored.sample_function().inverse_cdf(0.5) == pytest.approx(math.exp(3.0), rel=1e-12)


def test_clone_has_an_independent_curve_and_percentiles() -> None:
    curve = make_tabular_curve()
    curve.assign_percentiles([0.5])
    clone = curve.clone()
    clone_curve = clone.curve
    clone.initialize(1, 1)
    clone.curve = None
    assert curve.curve is not None and curve.curve is not clone_curve
    with pytest.raises(RuntimeError):
        curve.get_realization(0)


def test_content_hash_rules() -> None:
    curve = make_tabular_curve()
    digest = curve.content_hash()
    renamed = curve.clone()
    renamed.name = "Other"
    renamed.description = "Other"
    renamed.assign_new_id()
    longer = curve.clone()
    longer.duration_hours = 72.0
    assert renamed.content_hash() == digest
    assert longer.content_hash() != digest


def test_missing_fields_take_the_defaults() -> None:
    curve = TabularFrequencyCurve.from_dict({})
    assert curve.variable is FrequencyVariable.PRECIPITATION_DEPTH
    assert curve.duration_hours == 24.0 and curve.depth_basis is DepthBasis.BASIN_AVERAGE
    assert curve.curve is None
    with pytest.raises(TypeError):
        TabularFrequencyCurve.from_dict(None)


def test_a_tabulated_aep_whose_non_exceedance_rounds_to_one_is_refused() -> None:
    with pytest.raises(ValueError, match="rounds to 1"):
        create_tabulated_curve([0.5, 0.01, 1e-17], [3.0, 6.0, 12.0])
