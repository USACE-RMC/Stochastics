"""The Poisson-event and enumerated-pair measures: estimator identities, closed forms and the sampling checks."""

from __future__ import annotations

import math

import numpy as np
import pytest
from pynumerics.distributions import GeneralizedPareto, Normal

from stochastics.postprocess import errors, measures
from stochastics.postprocess.assemble import assemble
from stochastics.postprocess.table import CHANNEL_SKIPPED_DRAW, EventTable
from stochastics.sampling.annual import accumulate_years, estimate_exceedance
from stochastics.uncertainty.exact_curve import ExactRainfallMeasure
from uncertainty.test_bootstrap import count_mixture_annual_tail


def _years(seed: int = 3, n: int = 400) -> tuple[np.ndarray, np.ndarray]:
    """Synthetic Poisson years with importance log ratios, through the package's year accumulation."""
    rng = np.random.default_rng(seed)
    counts = rng.poisson(2.0, n)
    values = rng.gamma(2.0, 4.0, counts.sum())
    logs = rng.normal(-0.05, 0.3, counts.sum())
    years = accumulate_years(counts, values, logs)
    return years["maximum"], years["log_weight"]


def test_poisson_events_is_estimate_exceedance_bit_for_bit() -> None:
    maxima, logs = _years()
    levels = np.array([0.0, 4.0, 10.0, 25.0])
    expected = estimate_exceedance({"maximum": maxima, "log_weight": logs}, levels)
    curve = measures.PoissonEvents().curve(maxima, logs, levels, [0.5, 0.1, 0.01])
    np.testing.assert_array_equal(curve.aep_at_level, expected["ordinary_is"])
    np.testing.assert_array_equal(curve.standard_error, expected["standard_error"])
    np.testing.assert_array_equal(curve.aep_at_level_alternative, expected["self_normalized_is"])
    sn = measures.PoissonEvents(normalization="self-normalized").curve(maxima, logs, levels, [0.5])
    np.testing.assert_array_equal(sn.aep_at_level, expected["self_normalized_is"])


def test_ordinary_and_self_normalized_coincide_at_unit_weights() -> None:
    maxima, _ = _years()
    zero = np.zeros(maxima.size)
    levels = np.array([1.0, 5.0, 12.0])
    aeps = np.array([0.6, 0.2, 0.05])
    ordinary = measures.PoissonEvents().curve(maxima, zero, levels, aeps)
    self_normalized = measures.PoissonEvents(normalization="self-normalized").curve(maxima, zero, levels, aeps)
    np.testing.assert_allclose(ordinary.aep_at_level, self_normalized.aep_at_level, rtol=1e-15)
    np.testing.assert_allclose(ordinary.level_at_aep, self_normalized.level_at_aep, rtol=1e-14)
    # Unit weights are the annual-maximum read of the same years (a mean against a suffix sum of 1/n).
    np.testing.assert_allclose(ordinary.aep_at_level, measures.AnnualMaximum().curve(maxima, levels, aeps).aep_at_level,
                               rtol=1e-13)


def test_poor_proposal_positions_clamp_and_flag() -> None:
    maxima = np.array([1.0, 2.0, 3.0, 4.0])
    logs = np.log(np.array([3.0, 2.0, 1.0, 1.0]))
    curve = measures.PoissonEvents().curve(maxima, logs, [0.5], [0.9, 0.3])
    assert curve.flags[0] & errors.FLAG_CLAMPED_INTERPOLATION


def test_algorithm_nine_failure_probability_within_one_percent() -> None:
    # Poisson events at lambda = 10 from GEV(70, 15, 0.05) mapped to the GPA by the Madsen relations, sampled from a
    # heavier proposal (scale x 1.2, shape 0.1), with a Normal(140, 30) capacity per year: the self-normalized
    # annual failure probability integrates the year survival against the capacity distribution
    # (sum_y W_y F_R(M_y) / sum_y W_y) and must land within 1% of 0.0522145425679118.
    lam, location, scale, shape = 10.0, 70.0, 15.0, 0.05
    gpa_location = location - scale / shape * (1.0 - lam ** (-shape))
    gpa_scale = scale * lam ** (-shape)
    target = GeneralizedPareto(gpa_location, gpa_scale, -shape)
    proposal = GeneralizedPareto(gpa_location, gpa_scale * 1.2, -0.1)
    capacity = Normal(140.0, 30.0)
    rng = np.random.default_rng(12345)
    n = 400_000
    counts = rng.poisson(lam, n)
    marks = np.asarray(proposal.inverse_cdf(rng.uniform(size=int(counts.sum()))), dtype=np.float64)
    logs = np.log(np.asarray(target.pdf(marks), dtype=np.float64)) - np.log(np.asarray(proposal.pdf(marks),
                                                                                      dtype=np.float64))
    years = accumulate_years(counts, marks, logs)
    curve = measures.PoissonEvents(normalization="self-normalized").curve(years["maximum"], years["log_weight"],
                                                                         [140.0], [0.05])
    weights = np.exp(years["log_weight"])
    apf = float(np.dot(weights, np.asarray(capacity.cdf(years["maximum"]), dtype=np.float64)) / weights.sum())
    assert apf == pytest.approx(0.0522145425679118, rel=0.01)
    # The curve at the capacity mean is the same estimator family read at one level.
    assert 0.0 < curve.aep_at_level[0] < 0.2


# -- enumerated pairs ----------------------------------------------------------------------------------------------

DEPTHS = np.array([0.0, 0.0, 1.5, 2.0, 2.0, 3.25, 5.0, 0.75])
MASSES = np.array([0.2, 0.1, 0.15, 0.1, 0.05, 0.2, 0.05, 0.15])
RATE = 3.5


def test_enumerated_pairs_match_the_exact_measure_and_the_count_mixture() -> None:
    curve = measures.EnumeratedPairs().curve(DEPTHS, MASSES, RATE, [0.0, 1.0, 2.0, 4.0, 6.0], [0.9, 0.5, 0.2, 0.05])
    for x, aep in zip([0.0, 1.0, 2.0, 4.0, 6.0], curve.aep_at_level):
        survival = MASSES[DEPTHS > x].sum()
        assert aep == pytest.approx(count_mixture_annual_tail(1.0 - survival, RATE), abs=5e-14)
    exact = measures.EnumeratedPairs().measure(DEPTHS, MASSES, RATE)
    assert isinstance(exact, ExactRainfallMeasure)
    np.testing.assert_array_equal(curve.level_at_aep, [exact.annual_quantile(a) for a in [0.9, 0.5, 0.2, 0.05]])
    assert bool(np.all(curve.flags & errors.FLAG_ATOM)) and bool(np.all(curve.standard_error == 0.0))


def test_enumerated_pairs_generalized_inverse_lands_on_atoms() -> None:
    exact = measures.EnumeratedPairs().measure(DEPTHS, MASSES, RATE)
    for depth in sorted(set(DEPTHS.tolist()) - {0.0}):
        boundary = exact.annual_exceedance_probability(depth)
        assert measures.EnumeratedPairs().read(exact, [0.0], [boundary]).level_at_aep[0] == depth


def test_enumerated_pairs_flag_the_empty_year_mass_and_the_ceiling() -> None:
    curve = measures.EnumeratedPairs().curve(DEPTHS, MASSES, RATE, [0.0], [0.999, 1e-9])
    assert curve.flags[0] & errors.FLAG_BELOW_SUPPORT and curve.level_at_aep[0] == 0.0
    assert curve.flags[1] & errors.FLAG_AT_CEILING and curve.level_at_aep[1] == 5.0


def test_enumerated_pairs_refuse_missing_responses() -> None:
    with pytest.raises(ValueError, match="response"):
        measures.EnumeratedPairs().curve([1.0, math.nan], [0.5, 0.5], 1.0, [0.0], [0.5])
    with pytest.raises(ValueError):
        measures.EnumeratedPairs(convention="other")


def test_assemble_enumerated_pairs_treats_skipped_draws_as_dry_pairs() -> None:
    channel = np.zeros(DEPTHS.size, dtype=np.int8)
    channel[DEPTHS == 0.0] = CHANNEL_SKIPPED_DRAW
    table = EventTable.from_arrays(np.where(DEPTHS == 0.0, np.nan, DEPTHS), MASSES, channel=channel,
                                   lambda_basin=RATE)
    result = assemble(table, measures.EnumeratedPairs(), levels=[1.0, 2.0], aeps=[0.3])
    direct = measures.EnumeratedPairs().curve(DEPTHS, MASSES, RATE, [1.0, 2.0], [0.3])
    np.testing.assert_array_equal(result.aep_at_level[0], direct.aep_at_level)
    np.testing.assert_array_equal(result.level_at_aep[0], direct.level_at_aep)


def test_assemble_poisson_events_from_year_ids() -> None:
    table = EventTable.from_arrays([3.0, 7.0, 2.0, 9.0], [1.0] * 4, log_weight=[0.1, -0.2, 0.0, 0.3],
                                   year_id=[0, 0, 2, 4], synthetic_years=5, weight_scope="iid-event")
    result = assemble(table, measures.from_weight_scope("iid-event"), levels=[2.5], aeps=[0.5])
    expected = estimate_exceedance({"maximum": np.array([7.0, 0.0, 2.0, 0.0, 9.0]),
                                    "log_weight": np.array([-0.1, 0.0, 0.0, 0.0, 0.3])}, [2.5])
    assert result.aep_at_level[0, 0] == expected["ordinary_is"][0]


def test_from_weight_scope_refuses_unknown_scopes() -> None:
    assert measures.from_weight_scope("nominal-year").name == "annual-maximum"
    assert measures.from_weight_scope("fixed-quota-event").name == "stratified-annual"
    with pytest.raises(ValueError):
        measures.from_weight_scope("other")


@pytest.mark.parametrize("carried", ["rates", "groups", "both"])
def test_enumerated_pairs_refuse_a_predictive_pass_with_knowledge_groups(carried: str) -> None:
    # A pooled read at the manifest rate is not the mean of the groups' conditional annual curves: refused by name.
    rng = np.random.default_rng(7)
    values = rng.gamma(2.0, 5.0, 200)
    groups = np.repeat([0, 1], 100)
    rates = np.where(groups == 0, 0.5, 8.0)
    table = EventTable.from_arrays(values, np.full(200, 1.0 / 200), mode="Predictive", lambda_basin=1.0,
                                   event_lambda=None if carried == "groups" else rates,
                                   ku_group=None if carried == "rates" else groups)
    with pytest.raises(ValueError, match="measure 'enumerated-pairs' cannot read a Predictive pass"):
        assemble(table, measures.EnumeratedPairs(), levels=[5.0, 10.0], aeps=[0.1])
    pooled = EventTable.from_arrays(values, np.full(200, 1.0 / 200), mode="Predictive", lambda_basin=1.0)
    assert assemble(pooled, measures.EnumeratedPairs(), levels=[5.0], aeps=[0.1]).aep_at_level.shape == (1, 1)
