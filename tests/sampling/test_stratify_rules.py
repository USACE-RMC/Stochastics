"""The stratified-in-probability and unbiased importance within-bin rules, and the default for new stratifications.

The statistical checks share one problem with a closed-form truth: a GEV(0, 1, -0.1) annual magnitude stratified on
the Gumbel reduced variate between AEPs 0.99 and 1e-8, ``EVENTS_PER_BIN`` events per bin, ``SEEDS`` independent
replications. A replication's estimate of ``P(X > x)`` is the weight of its events above ``x``; the truth at the
parent quantile of AEP ``q`` is ``q``. Each bin's uniforms for every replication come from one array draw, and the
replications' magnitudes from one Numerics ``InverseCDF`` call per rule.
"""

from __future__ import annotations

import math
from functools import cache

import numpy as np
import pytest

from pynumerics.distributions import GeneralizedExtremeValue
from stochastics.sampling.stratify import WITHIN_BIN_RULES, MagnitudeStratification

K_SE = 4.0
"""The number of standard errors the agreement assertions allow, declared before any draw."""
SEEDS = 2000
"""Independent replications per rule."""
EVENTS_PER_BIN = 10
"""Events per bin in each replication."""
TARGET_AEPS = (1e-2, 1e-4, 1e-6)
"""The annual exceedance probabilities of the checked parent quantiles."""
SEED = 20261111
"""The seed of the test's uniform generator."""
PARENT = GeneralizedExtremeValue(0.0, 1.0, -0.1)
"""The annual magnitude distribution."""
_LAST_UNIFORM = 1.0 - 2.0**-53


def _strata(rule: str, bins: int = 20) -> MagnitudeStratification:
    strata = MagnitudeStratification(1e-8, 0.99, bins, "gumbel", rule)
    strata.initialize()
    return strata


@cache
def _estimates(rule: str, bins: int) -> np.ndarray:
    """The ``(SEEDS, len(TARGET_AEPS))`` estimates of ``P(X > x)`` at the parent quantiles under a rule."""
    strata = _strata(rule, bins)
    rng = np.random.default_rng(SEED + bins)
    probabilities = np.empty((SEEDS, bins, EVENTS_PER_BIN), dtype=np.float64)
    weights = np.empty_like(probabilities)
    for b in range(bins):
        uniforms = rng.random((SEEDS, EVENTS_PER_BIN))  # one array draw per bin for every replication
        for s in range(SEEDS):
            probabilities[s, b], weights[s, b] = strata.sample_bin(b, uniforms[s])
    magnitudes = np.asarray(PARENT.inverse_cdf(probabilities.ravel()), dtype=np.float64).reshape(probabilities.shape)
    levels = np.asarray(PARENT.inverse_cdf(1.0 - np.asarray(TARGET_AEPS)), dtype=np.float64)
    return np.stack([np.where(magnitudes > level, weights, 0.0).sum(axis=(1, 2)) for level in levels], axis=1)


# -- the rule tokens and the default -----------------------------------------------------------------------------

def test_rule_tokens_append_the_two_new_rules() -> None:
    assert WITHIN_BIN_RULES == ("uniform_in_variate", "uniform_in_probability", "midpoint", "importance_weighted",
                                "stratified_in_probability", "importance_unbiased")


def test_new_stratifications_default_to_stratified_in_probability() -> None:
    assert MagnitudeStratification().rule == "stratified_in_probability"
    assert MagnitudeStratification.with_tail_bin(1e-8, 0.99, 20, "gumbel").rule == "stratified_in_probability"


def test_old_dict_without_rule_reads_uniform_in_variate() -> None:
    element = MagnitudeStratification(1e-6, 0.5, 7, "gumbel", "midpoint", 0.45).to_dict()
    del element["rule"]
    assert MagnitudeStratification.from_dict(element).rule == "uniform_in_variate"
    assert MagnitudeStratification.from_dict({"type": "MagnitudeStratification"}).rule == "uniform_in_variate"
    for rule in ("stratified_in_probability", "importance_unbiased"):
        original = MagnitudeStratification(1e-6, 0.5, 7, "gumbel", rule)
        assert MagnitudeStratification.from_dict(original.to_dict()).rule == rule


def test_new_rule_refused_for_the_xml_element() -> None:
    # A reader of the XML element falls back to UniformInVariate on an unknown token, so the element (the parent
    # strata's identity) refuses the two rules without a WithinBinRule code.
    from stochastics.sampling.parent import RainfallParentDefinition
    from stochastics.sampling.events import SstEventSampler
    from stochastics.sampling.parent_strata import SstParentSampler
    from stochastics.transposition.depth_table import TranspositionDepthTable
    from stochastics.transposition.designs import ParametricTranspositionDesign
    from transposition.test_depth_table import make_kernels

    parent = RainfallParentDefinition.pot_gpd(10, 2, 0, 2, 1.5, "mm")
    aligned = SstEventSampler(TranspositionDepthTable.create(make_kernels(), 1.5), "mm", [1.0], parent)
    for rule in ("stratified_in_probability", "importance_unbiased"):
        strata = MagnitudeStratification(0.01, 0.9, 3, "uniform", rule)
        with pytest.raises(ValueError, match="no WithinBinRule code"):
            strata.to_xml()
        with pytest.raises(ValueError, match="no WithinBinRule code"):
            SstParentSampler(aligned, strata)
        with pytest.raises(ValueError, match="no WithinBinRule code"):
            ParametricTranspositionDesign(parent, "mm", [1.0], magnitude=strata, pattern_pairing="rank-band")
    for rule in WITHIN_BIN_RULES[:4]:
        assert 'Rule="' in MagnitudeStratification(0.01, 0.9, 3, "uniform", rule).to_xml()


# -- stratified_in_probability -------------------------------------------------------------------------------------

@pytest.mark.parametrize("index", [0, 7, 19])
def test_stratified_points_one_per_subslice(index: int) -> None:
    strata = _strata("stratified_in_probability")
    bin_ = strata.stratification_bins[index]
    count = 16
    uniforms = np.random.default_rng(SEED).random(count)
    uniforms[0], uniforms[-1] = 0.0, _LAST_UNIFORM
    probabilities, weights = strata.sample_bin(index, uniforms)
    lower, width = bin_.lower_bound, bin_.upper_bound - bin_.lower_bound
    edges = [lower + (j / count) * width for j in range(count + 1)]
    for j, p in enumerate(probabilities.tolist()):
        assert edges[j] <= p <= edges[j + 1], (j, p)
        assert p < edges[j + 1] or j == count - 1
    assert np.all(weights == bin_.weight / count)
    assert math.isclose(math.fsum(weights.tolist()), bin_.weight, rel_tol=1e-15)


def test_stratified_m1_equals_uniform_in_probability() -> None:
    stratified, plain = _strata("stratified_in_probability"), _strata("uniform_in_probability")
    for index in range(20):
        for u in (0.0, 0.25, 0.618, _LAST_UNIFORM):
            got, expected = stratified.sample_bin(index, [u]), plain.sample_bin(index, [u])
            assert got[0].view(np.uint64).tolist() == expected[0].view(np.uint64).tolist()
            assert got[1].view(np.uint64).tolist() == expected[1].view(np.uint64).tolist()


# -- importance_unbiased -------------------------------------------------------------------------------------------

@pytest.mark.parametrize("scale", ["gumbel", "normal", "log10_uniform", "uniform"])
@pytest.mark.parametrize("index", [0, 9, 19])
def test_importance_unbiased_mean_weight(scale: str, index: int) -> None:
    strata = MagnitudeStratification(1e-8 if scale != "uniform" else 0.01, 0.99, 20, scale, "importance_unbiased")
    strata.initialize()
    count = 2**16
    uniforms = (np.arange(count, dtype=np.float64) + 0.5) / count
    probabilities, weights = strata.sample_bin(index, uniforms)
    weight = strata.stratification_bins[index].weight
    assert math.isclose(math.fsum(weights.tolist()), weight, rel_tol=1e-9)
    # The draws are the uniform-in-variate draws; the weights are not rescaled to the batch.
    reference = MagnitudeStratification(strata.min_aep, 0.99, 20, scale, "uniform_in_variate")
    reference.initialize()
    assert np.array_equal(probabilities, reference.sample_bin(index, uniforms)[0])
    if scale != "uniform":  # a non-constant density: one event's weight is not forced to the bin weight
        assert strata.sample_bin(index, [0.5])[1][0] != weight


def test_tail_bin_keeps_its_draws_under_the_new_rules() -> None:
    uniforms = [0.0, 0.3, 0.9]
    reference = MagnitudeStratification.with_tail_bin(1e-8, 0.99, 20, "gumbel", "uniform_in_variate")
    reference.initialize()
    expected = reference.sample_bin(19, uniforms)
    for rule in ("stratified_in_probability", "importance_unbiased"):
        strata = MagnitudeStratification.with_tail_bin(1e-8, 0.99, 20, "gumbel", rule)
        strata.initialize()
        got = strata.sample_bin(19, uniforms)
        assert np.array_equal(got[0], expected[0]) and np.array_equal(got[1], expected[1])


# -- the closed-form statistical checks ----------------------------------------------------------------------------

@pytest.mark.parametrize("rule", ["uniform_in_probability", "stratified_in_probability", "importance_unbiased"])
def test_rules_unbiased_closed_form(rule: str) -> None:
    estimates = _estimates(rule, 20)
    mean = estimates.mean(axis=0)
    standard_error = estimates.std(axis=0, ddof=1) / math.sqrt(SEEDS)
    for q, m, se in zip(TARGET_AEPS, mean.tolist(), standard_error.tolist()):
        assert abs(m - q) <= K_SE * se + 1e-15 * q, (rule, q, m, se)


def test_uniform_in_variate_bias_visible() -> None:
    estimates = _estimates("uniform_in_variate", 5)
    error = estimates[:, -1].mean() - TARGET_AEPS[-1]
    standard_error = estimates[:, -1].std(ddof=1) / math.sqrt(SEEDS)
    assert error > 0.0
    assert error > K_SE * standard_error


def test_stratified_variance_not_larger() -> None:
    stratified = _estimates("stratified_in_probability", 20).var(axis=0, ddof=1)
    plain = _estimates("uniform_in_probability", 20).var(axis=0, ddof=1)
    assert np.all(stratified <= plain), (stratified, plain)


# -- importance_unbiased is refused by the recipe generators -------------------------------------------------------

def _flow_curve():
    from pynumerics.distributions import Uniform
    from stochastics.frequency.curve import FrequencyCurve

    return FrequencyCurve.from_distribution(Uniform(10.0, 20.0), "AverageFlow", "USCustomary", 2.0)


def test_rainfall_frequency_refuses_importance_unbiased() -> None:
    from stochastics.recipe.rainfall import generate_rainfall_frequency

    strata = MagnitudeStratification(1e-4, 0.99, 5, "normal", "importance_unbiased")
    with pytest.raises(ValueError, match="sample_bin-level rule for direct stratified estimation"):
        generate_rainfall_frequency(curve=_flow_curve(), magnitude=strata, grid=None, patterns=None, units=None,
                                    events_per_bin=4, master_seed=5, seasonality=[1] * 12)


def test_volume_frequency_refuses_importance_unbiased() -> None:
    from stochastics.recipe.volume import generate_volume_frequency

    strata = MagnitudeStratification(1e-4, 0.99, 5, "normal", "importance_unbiased")
    with pytest.raises(ValueError, match="sample_bin-level rule for direct stratified estimation"):
        generate_volume_frequency(curve=_flow_curve(), magnitude=strata, grid=None, patterns=None, units=None,
                                  events_per_bin=4, master_seed=5, seasonality=[1] * 12)


def test_sst_fixed_quota_refuses_importance_unbiased() -> None:
    # The parametric design's constructor already refuses the rule (no WithinBinRule code); the generator refuses it at
    # entry as well, before any binding check, should a design carry it.
    from stochastics.recipe.sst import generate_sst_fixed_quota
    from stochastics.sampling.parent import RainfallParentDefinition
    from stochastics.transposition.designs import ParametricTranspositionDesign

    parent = RainfallParentDefinition.pot_gpd(10, 2, 0, 2, 1.5, "mm")
    design = ParametricTranspositionDesign(parent, "mm", [1.0],
                                           magnitude=MagnitudeStratification(0.01, 0.9, 3, "uniform", "midpoint"), pattern_pairing="rank-band")
    design._magnitude = MagnitudeStratification(0.01, 0.9, 3, "uniform", "importance_unbiased")
    with pytest.raises(ValueError, match="sample_bin-level rule for direct stratified estimation"):
        generate_sst_fixed_quota(design, None, None, grid=None, events_per_stratum=1, master_seed=1)


@pytest.mark.parametrize("rule", ["stratified_in_probability", "importance_weighted"])
def test_recipe_rule_check_passes_other_rules(rule: str) -> None:
    MagnitudeStratification(1e-4, 0.99, 5, "normal", rule).require_recipe_rule()


def test_make_stratification_refuses_rules_without_a_withinbinrule_code() -> None:
    from stochastics.sampling.parent_strata import make_stratification

    for rule in ("stratified_in_probability", "importance_unbiased"):
        with pytest.raises(ValueError, match="no WithinBinRule code"):
            make_stratification(number_of_bins=3, rule=rule)
    assert make_stratification(number_of_bins=3).rule == "uniform_in_probability"
