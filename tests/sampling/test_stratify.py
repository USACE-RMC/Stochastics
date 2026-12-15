"""``sampling.stratify.MagnitudeStratification``: exhaustive importance-scale bins and the four within-bin rules.

Covers the module's behaviour (the configuration
round trip is the dictionary round trip; ``sample_bin`` returns the probabilities and weights instead of
filling caller buffers, so the buffer-length guards become the empty-input guard), and replays
the ``StratifiedSampling`` verification against the RMC 2022 R routine's CSVs (byte-identical copies under
``tests/fixtures/inputs/simulation``) at the verification's tolerances: bins and probabilities at 1e-12,
variate bounds at 1e-9, the Pearson III log10 flows at 1e-8 and the rating stages at 1e-6. The
verification's total-probability assembly needs the assembler and is replayed with it.
"""

from __future__ import annotations

import csv
import math
from pathlib import Path

import numpy as np
import pytest
from pynumerics.data import Linear
from pynumerics.distributions import Normal, PearsonTypeIII
from pynumerics.enums import ImportanceDistribution

from stochastics.sampling.stratify import WITHIN_BIN_RULES, MagnitudeStratification

SIMULATION = Path(__file__).resolve().parents[1] / "fixtures" / "inputs" / "simulation"


def columns(name: str) -> dict[str, np.ndarray]:
    """Read a commented benchmark CSV into float columns."""
    with (SIMULATION / name).open(encoding="utf-8", newline="") as handle:
        rows = [row for row in csv.reader(handle) if row and not row[0].startswith("#")]
    return {key: np.array([float(row[i]) for row in rows[1:]]) for i, key in enumerate(rows[0])}


def test_constructor_default_has_documented_defaults() -> None:
    sampler = MagnitudeStratification()
    assert sampler.min_aep == 1e-8
    assert sampler.max_aep == 0.99
    assert sampler.number_of_bins == 20
    assert sampler.scale is ImportanceDistribution.NORMAL
    assert sampler.rule == "stratified_in_probability"
    assert math.isnan(sampler.skip_event_aep)
    assert not sampler.is_initialized
    assert WITHIN_BIN_RULES.index("importance_weighted") == 3


def test_property_change_after_initialize_resets_is_initialized() -> None:
    for name, value in (("number_of_bins", 25), ("min_aep", 1e-6), ("max_aep", 0.5), ("scale", "gumbel")):
        sampler = MagnitudeStratification()
        sampler.initialize()
        assert sampler.is_initialized
        setattr(sampler, name, value)
        assert not sampler.is_initialized, name
    kept = MagnitudeStratification()
    kept.initialize()
    kept.rule = "midpoint"
    kept.skip_event_aep = 0.5
    kept.number_of_bins = 20
    assert kept.is_initialized


def test_validate_invalid_configurations_return_false() -> None:
    for kwargs in ({"min_aep": 0.0}, {"min_aep": math.nan}, {"max_aep": 1.0}, {"min_aep": 0.5, "max_aep": 0.5},
                   {"min_aep": 0.6, "max_aep": 0.5}, {"number_of_bins": 1}, {"skip_event_aep": 0.0},
                   {"skip_event_aep": 1.0}):
        assert not MagnitudeStratification(**kwargs).validate()[0], kwargs
    assert MagnitudeStratification().validate() == (True, [])
    assert MagnitudeStratification(skip_event_aep=0.99).validate()[0]
    messages = MagnitudeStratification(min_aep=0.6, max_aep=0.5).validate()[1]
    assert messages == ["Error: MinAep must be smaller than MaxAep for the magnitude stratification."]


def test_initialize_invalid_configuration_throws() -> None:
    with pytest.raises(RuntimeError, match="invalid"):
        MagnitudeStratification(number_of_bins=1).initialize()


def test_unknown_scale_and_rule_are_refused() -> None:
    with pytest.raises(ValueError):
        MagnitudeStratification(scale="cauchy")
    with pytest.raises(ValueError):
        MagnitudeStratification(rule="stratified")
    sampler = MagnitudeStratification()
    with pytest.raises(ValueError):
        sampler.rule = "UniformInVariate"


@pytest.mark.parametrize("scale", list(ImportanceDistribution))
def test_initialize_all_scales_weights_sum_to_one(scale: ImportanceDistribution) -> None:
    sampler = MagnitudeStratification(scale=scale)
    sampler.initialize()
    total = 0.0
    for bin_ in sampler.stratification_bins:
        total += bin_.weight
    assert len(sampler.stratification_bins) == sampler.number_of_bins
    assert total == pytest.approx(1.0, abs=1e-12)


def test_initialize_bins_ordered_frequent_to_rare() -> None:
    sampler = MagnitudeStratification()
    sampler.initialize()
    bins = sampler.stratification_bins
    assert bins[0].lower_bound == pytest.approx(1.0 - 0.99, abs=1e-9)
    assert bins[-1].upper_bound == pytest.approx(1.0 - 1e-8, abs=1e-9)
    for i in range(1, len(bins)):
        assert bins[i].lower_bound >= bins[i - 1].lower_bound


def test_initialize_normal_scale_equal_variate_widths() -> None:
    sampler = MagnitudeStratification()
    sampler.initialize()
    normal = Normal(0.0, 1.0)
    z_min = float(normal.inverse_cdf(0.01))
    z_max = float(normal.inverse_cdf(1.0 - 1e-8))
    delta = (z_max - z_min) / 20
    assert sampler.variate_lower_bound(0) == pytest.approx(z_min, abs=1e-9)
    assert sampler.variate_upper_bound(19) == pytest.approx(z_max, abs=1e-6)
    for i in range(20):
        assert sampler.variate_upper_bound(i) - sampler.variate_lower_bound(i) == pytest.approx(delta, abs=1e-6)


def test_initialize_gumbel_scale_evi_reduced_variate() -> None:
    sampler = MagnitudeStratification(scale="gumbel")
    sampler.initialize()
    assert sampler.variate_lower_bound(0) == pytest.approx(-math.log(-math.log(0.01)), abs=1e-9)


def test_log10_uniform_scale_offset_and_density() -> None:
    sampler = MagnitudeStratification(min_aep=1e-6, max_aep=0.9, number_of_bins=4, scale="log10_uniform",
                                      rule="importance_weighted")
    sampler.initialize()
    bin_ = sampler.stratification_bins[1]
    assert sampler.variate_lower_bound(1) == pytest.approx(math.log10(bin_.lower_bound), rel=1e-14)
    probabilities, weights = sampler.sample_bin(1, [0.2, 0.8])
    assert probabilities[0] == pytest.approx(10.0 ** (sampler.variate_lower_bound(1) + 0.2 * (
        sampler.variate_upper_bound(1) - sampler.variate_lower_bound(1))), rel=1e-14)
    assert weights[0] / weights[1] == pytest.approx(probabilities[0] / probabilities[1], rel=1e-12)
    assert float(weights.sum()) == pytest.approx(bin_.weight, abs=1e-15)


def test_sample_bin_guard_clauses_throw() -> None:
    sampler = MagnitudeStratification()
    with pytest.raises(RuntimeError):
        sampler.sample_bin(0, [0.5] * 4)
    with pytest.raises(RuntimeError):
        sampler.variate_lower_bound(0)
    sampler.initialize()
    for index in (-1, 20):
        with pytest.raises(ValueError):
            sampler.sample_bin(index, [0.5] * 4)
        with pytest.raises(ValueError):
            sampler.variate_upper_bound(index)
    with pytest.raises(ValueError):
        sampler.sample_bin(0, [])
    with pytest.raises(ValueError):
        sampler.sample_bin(0, [[0.5]])


def test_sample_bin_midpoint_rule_uses_probability_midpoint() -> None:
    sampler = MagnitudeStratification(rule="midpoint")
    sampler.initialize()
    probabilities, weights = sampler.sample_bin(5, [0.1, 0.9, 0.5])
    bin_ = sampler.stratification_bins[5]
    assert probabilities.tolist() == [bin_.midpoint] * 3
    assert weights == pytest.approx([bin_.weight / 3.0] * 3, abs=1e-15)


def test_sample_bin_uniform_in_probability_linear_in_mass() -> None:
    sampler = MagnitudeStratification(rule="uniform_in_probability")
    sampler.initialize()
    probabilities, weights = sampler.sample_bin(7, [0.0, 0.5, 1.0])
    bin_ = sampler.stratification_bins[7]
    assert probabilities == pytest.approx([bin_.lower_bound, bin_.midpoint, bin_.upper_bound], abs=1e-15)
    assert weights == pytest.approx([bin_.weight / 3.0] * 3, abs=1e-15)


def test_sample_bin_uniform_in_variate_matches_variate_arithmetic() -> None:
    sampler = MagnitudeStratification(rule="uniform_in_variate")
    sampler.initialize()
    normal = Normal(0.0, 1.0)
    uniforms = [0.0, 0.25, 0.5, 1.0]
    probabilities, weights = sampler.sample_bin(15, uniforms)
    lower, upper = sampler.variate_lower_bound(15), sampler.variate_upper_bound(15)
    for i, u in enumerate(uniforms):
        assert probabilities[i] == float(normal.cdf(lower + u * (upper - lower)))
        assert weights[i] == sampler.stratification_bins[15].weight / 4.0
    assert sampler.stratification_bins[15].midpoint != probabilities[2]


def test_sample_bin_importance_weighted_self_normalized_density_weights() -> None:
    sampler = MagnitudeStratification(rule="importance_weighted")
    sampler.initialize()
    normal = Normal(0.0, 1.0)
    uniforms = [0.05, 0.35, 0.65, 0.95]
    _, weights = sampler.sample_bin(18, uniforms)
    lower, upper = sampler.variate_lower_bound(18), sampler.variate_upper_bound(18)
    batch = 0.0
    for weight in weights:
        batch += weight
    assert batch == pytest.approx(sampler.stratification_bins[18].weight, abs=1e-15)
    ratio = float(normal.pdf(lower + uniforms[0] * (upper - lower))) / float(
        normal.pdf(lower + uniforms[3] * (upper - lower)))
    assert weights[0] / weights[3] == pytest.approx(ratio, abs=1e-10)
    assert weights[3] < weights[0]


def test_sample_bin_uniform_scale_rules_coincide() -> None:
    results = {}
    for rule in ("uniform_in_variate", "uniform_in_probability", "importance_weighted"):
        sampler = MagnitudeStratification(scale="uniform", rule=rule)
        sampler.initialize()
        results[rule] = sampler.sample_bin(3, [0.1, 0.4, 0.8])
    for rule in ("uniform_in_variate", "importance_weighted"):
        assert results[rule][0] == pytest.approx(results["uniform_in_probability"][0], abs=1e-12)
    assert results["importance_weighted"][1] == pytest.approx(results["uniform_in_probability"][1], abs=1e-15)


def test_should_skip_threshold_applied_to_aep() -> None:
    assert not MagnitudeStratification().should_skip(0.3)
    enabled = MagnitudeStratification(skip_event_aep=0.5)
    assert enabled.should_skip(0.3)
    assert not enabled.should_skip(0.6)


def test_dictionary_round_trip_preserves_configuration() -> None:
    original = MagnitudeStratification(1e-6, 0.5, 33, "gumbel", "importance_weighted", 0.45)
    restored = MagnitudeStratification.from_dict(original.to_dict())
    assert restored.to_dict() == original.to_dict()
    assert (restored.min_aep, restored.max_aep, restored.number_of_bins, restored.scale, restored.rule,
            restored.skip_event_aep) == (1e-6, 0.5, 33, ImportanceDistribution.GUMBEL, "importance_weighted", 0.45)
    nan_skip = MagnitudeStratification.from_dict(MagnitudeStratification().to_dict())
    assert math.isnan(nan_skip.skip_event_aep)
    assert MagnitudeStratification().to_dict()["skip_event_aep"] is None
    with pytest.raises(TypeError):
        MagnitudeStratification.from_dict([])  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        MagnitudeStratification.from_dict({"type": "StormCatalogSource"})


def test_clone_mutate_clone_original_unchanged() -> None:
    original = MagnitudeStratification(number_of_bins=40)
    original.initialize()
    clone = original.clone()
    clone.number_of_bins = 10
    clone.max_aep = 0.5
    assert original.number_of_bins == 40
    assert original.max_aep == 0.99
    assert not clone.is_initialized
    assert "number_of_bins=40" in repr(original)


# -- StratifiedSamplingVerification: the RMC 2022 R routine ------------------------------------------

@pytest.mark.parametrize(("scale", "name", "lower", "upper"), [
    ("normal", "stratified_bins_normal.csv", "ZLower", "ZUpper"),
    ("gumbel", "stratified_bins_gumbel.csv", "YLower", "YUpper"),
])
def test_bins_match_the_r_routine(scale: str, name: str, lower: str, upper: str) -> None:
    data = columns(name)
    sampler = MagnitudeStratification(scale=scale)
    sampler.initialize()
    bins = sampler.stratification_bins
    assert [b.lower_bound for b in bins] == pytest.approx(data["PLower"].tolist(), abs=1e-12)
    assert [b.upper_bound for b in bins] == pytest.approx(data["PUpper"].tolist(), abs=1e-12)
    assert [b.weight for b in bins] == pytest.approx(data["Weight"].tolist(), abs=1e-12)
    assert [sampler.variate_lower_bound(j) for j in range(20)] == pytest.approx(data[lower].tolist(), abs=1e-9)
    assert [sampler.variate_upper_bound(j) for j in range(20)] == pytest.approx(data[upper].tolist(), abs=1e-9)


def test_event_chain_matches_the_r_routine() -> None:
    events = columns("stratified_events.csv")
    rating = columns("stratified_rating.csv")
    sampler = MagnitudeStratification(rule="uniform_in_variate")
    sampler.initialize()
    pearson = PearsonTypeIII(4.232, 0.153, 0.401)
    interpolator = Linear(rating["Log10Flow"], rating["Stage"])
    for j in range(20):
        rows = slice(j * 500, (j + 1) * 500)
        uniforms = events["Uniform"][rows]
        probabilities, _ = sampler.sample_bin(j, uniforms)
        lower = sampler.variate_lower_bound(j)
        span = sampler.variate_upper_bound(j) - lower
        assert (lower + uniforms * span).tolist() == pytest.approx(events["Z"][rows].tolist(), abs=1e-9)
        assert probabilities.tolist() == pytest.approx(events["P"][rows].tolist(), abs=1e-12)
        flows = np.asarray(pearson.inverse_cdf(probabilities))
        assert flows.tolist() == pytest.approx(events["Log10Flow"][rows].tolist(), abs=1e-8)
        stages = np.asarray(interpolator.interpolate(flows))
        assert stages.tolist() == pytest.approx(events["Stage"][rows].tolist(), abs=1e-6)
