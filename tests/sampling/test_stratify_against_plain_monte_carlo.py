"""The magnitude stratification's within-bin rules against plain Monte Carlo on a problem with a closed-form truth.

The problem is the rainfall- and volume-frequency recipes' magnitude read: an annual magnitude with a known
distribution (Gumbel, location 30, scale 8) whose annual exceedance probability at a level ``x`` is
``S(x) = 1 - F(x)``. The stratification is the screening configuration: 20 bins on the Gumbel reduced variate
between AEPs 0.99 and 1e-8, ``EVENTS_PER_BIN`` events in each, read by the post-processor's ``StratifiedAnnual``
measure with the bins as strata (the recipes' weights, ``weight-is-final``). Plain Monte Carlo draws the same
number of uniform non-exceedance probabilities with equal weights. The levels sit inside bins, away from the bin
edges, where the four rules differ.

With ``K_SE`` declared before any draw, over ``REPLICATIONS`` replications:

- ``uniform_in_probability`` and ``importance_weighted`` are the truth within ``K_SE`` standard errors of the mean,
  agree with plain Monte Carlo within ``K_SE`` combined standard errors where plain Monte Carlo sees the level,
  report honest errors (``uniform_in_probability``; the binomial form assumes equal weights within a bin), and
  reduce the variance at the tail levels by at least ``TAIL_REDUCTION`` against the exact plain variance
  ``S (1 - S) / n`` at the same budget;
- ``uniform_in_variate`` draws its probabilities uniformly in the reduced variate with equal weights, so inside a
  bin its expectation is ``w_b (v_U - v(x)) / (v_U - v_L)``, not the bin's true conditional share. The test
  checks that the estimate equals that exact expectation within ``K_SE`` standard errors and that the
  expectation's departure from the truth falls by more than ``REFINEMENT_GAIN`` when the bins are refined
  fourfold: the rule is a quadrature convention whose error at a level inside a bin is systematic;
- ``midpoint`` is deterministic: the estimate is exactly the sum of the weights of the bins whose midpoint lies
  above the level, exact at a bin edge and a step function between edges.
"""

from __future__ import annotations

import numpy as np
import pytest

from pynumerics.distributions import Gumbel
from stochastics.postprocess.measures import StratifiedAnnual
from stochastics.sampling.stratify import MagnitudeStratification

K_SE = 5.0
"""The number of standard errors every agreement assertion allows, declared before any draw."""
VARIANCE_BAND = 3.0
"""Reported over between-replication variance must lie in ``[1 / VARIANCE_BAND, VARIANCE_BAND]``."""
TAIL_REDUCTION = 10.0
"""The smallest exact-plain-to-stratified variance ratio asserted at AEPs at and below 1e-3."""
REFINEMENT_GAIN = 4.0
"""The smallest factor by which the uniform-in-variate departure must fall when the bins are refined fourfold."""
REPLICATIONS = 200
"""Independent replications per rule."""
BINS = 20
"""The screening configuration's bin count."""
EVENTS_PER_BIN = 50
"""Events per bin; plain Monte Carlo draws ``BINS * EVENTS_PER_BIN`` events per replication."""
TARGET_AEPS = np.array([0.05, 5e-3, 5e-4, 5e-5, 5e-6, 5e-7])
"""The annual exceedance probabilities of the test levels."""
PLAIN_VISIBLE = 1e-4
"""Plain Monte Carlo is compared at AEPs at and above this value (below it a plain replication sees no event)."""
SEED = 20261024
"""The seed of the replications' generator."""

MAGNITUDE = Gumbel(30.0, 8.0)
"""The annual magnitude distribution."""
REDUCED = Gumbel(0.0, 1.0)
"""The stratification's reduced variate."""


def levels() -> np.ndarray:
    """The levels, the magnitude quantiles at the target AEPs."""
    return np.asarray(MAGNITUDE.inverse_cdf(1.0 - TARGET_AEPS), dtype=np.float64)


def stratification(rule: str, bins: int = BINS) -> MagnitudeStratification:
    """The screening stratification under a rule."""
    strata = MagnitudeStratification(1e-8, 0.99, bins, "gumbel", rule)
    strata.initialize()
    return strata


def stratified_run(strata: MagnitudeStratification, rng: np.random.Generator,
                   events_per_bin: int = EVENTS_PER_BIN) -> tuple[np.ndarray, np.ndarray]:
    """One stratified replication read by ``StratifiedAnnual``: the AEP estimates and their standard errors."""
    values, weights, bins = [], [], []
    for b in range(len(strata.stratification_bins)):
        probabilities, share = strata.sample_bin(b, rng.random(events_per_bin))
        values.append(np.asarray(MAGNITUDE.inverse_cdf(probabilities), dtype=np.float64))
        weights.append(share)
        bins.append(np.full(events_per_bin, b))
    curve = StratifiedAnnual().curve(np.concatenate(values), np.concatenate(weights), np.concatenate(bins), None,
                                     levels(), [0.5])
    return curve.aep_at_level, curve.standard_error


def replicate(rule: str) -> dict[str, np.ndarray]:
    """Replicate a rule and summarize per level."""
    strata = stratification(rule)
    rng = np.random.default_rng(SEED)
    runs = [stratified_run(strata, rng) for _ in range(REPLICATIONS)]
    estimates = np.array([run[0] for run in runs])
    variance = estimates.var(axis=0, ddof=1)
    return {"mean": estimates.mean(axis=0), "variance": variance,
            "standard_error_of_mean": np.sqrt(variance / REPLICATIONS),
            "reported_variance": (np.array([run[1] for run in runs]) ** 2).mean(axis=0)}


def uniform_in_variate_expectation(strata: MagnitudeStratification, aeps: np.ndarray) -> np.ndarray:
    """The exact expectation of the uniform-in-variate estimate at each AEP (levels inside interior bins)."""
    result = np.zeros(aeps.size)
    for i, aep in enumerate(aeps.tolist()):
        q = 1.0 - aep
        for b, bin_ in enumerate(strata.stratification_bins):
            if bin_.lower_bound >= q:
                result[i] += bin_.weight
            elif bin_.upper_bound > q:
                lower, upper = strata.variate_lower_bound(b), strata.variate_upper_bound(b)
                result[i] += bin_.weight * (upper - float(REDUCED.inverse_cdf(q))) / (upper - lower)
    return result


@pytest.fixture(scope="module")
def plain() -> dict[str, np.ndarray]:
    """Plain Monte Carlo at the shared budget."""
    rng = np.random.default_rng(SEED)
    n = BINS * EVENTS_PER_BIN
    estimates = []
    for _ in range(REPLICATIONS):
        values = np.asarray(MAGNITUDE.inverse_cdf(rng.random(n)), dtype=np.float64)
        estimates.append((values[:, None] > levels()[None, :]).mean(axis=0))
    estimates = np.array(estimates)
    variance = estimates.var(axis=0, ddof=1)
    return {"mean": estimates.mean(axis=0), "standard_error_of_mean": np.sqrt(variance / REPLICATIONS)}


def test_the_levels_sit_inside_bins_away_from_the_edges() -> None:
    strata = stratification("uniform_in_probability")
    edges = np.array([b.upper_bound for b in strata.stratification_bins[:-1]])
    for aep in TARGET_AEPS.tolist():
        inside = next(b for b in strata.stratification_bins if b.lower_bound < 1.0 - aep <= b.upper_bound)
        fraction = (1.0 - aep - inside.lower_bound) / (inside.upper_bound - inside.lower_bound)
        assert 0.05 < fraction < 0.95, (aep, fraction)
    assert not np.any(np.isin(1.0 - TARGET_AEPS, edges))


@pytest.mark.parametrize("rule", ["uniform_in_probability", "importance_weighted"])
def test_unbiased_rules_agree_with_the_truth_and_plain_monte_carlo(rule: str, plain: dict[str, np.ndarray]) -> None:
    result = replicate(rule)
    assert np.all(np.abs(result["mean"] - TARGET_AEPS) <= K_SE * result["standard_error_of_mean"]), result["mean"]
    visible = TARGET_AEPS >= PLAIN_VISIBLE
    combined = np.sqrt(result["standard_error_of_mean"] ** 2 + plain["standard_error_of_mean"] ** 2)
    assert np.all(np.abs(result["mean"] - plain["mean"])[visible] <= K_SE * combined[visible])
    assert np.all(np.abs(plain["mean"] - TARGET_AEPS)[visible] <= K_SE * plain["standard_error_of_mean"][visible])
    if rule == "uniform_in_probability":
        ratio = result["reported_variance"] / result["variance"]
        assert np.all((ratio >= 1.0 / VARIANCE_BAND) & (ratio <= VARIANCE_BAND)), ratio
    exact_plain = TARGET_AEPS * (1.0 - TARGET_AEPS) / (BINS * EVENTS_PER_BIN)
    tail = TARGET_AEPS <= 1e-3
    assert np.all(exact_plain[tail] / result["variance"][tail] >= TAIL_REDUCTION)


def test_uniform_in_variate_is_its_quadrature_expectation_and_converges_with_refinement() -> None:
    result = replicate("uniform_in_variate")
    expectation = uniform_in_variate_expectation(stratification("uniform_in_variate"), TARGET_AEPS)
    assert np.all(np.abs(result["mean"] - expectation) <= K_SE * result["standard_error_of_mean"])
    coarse = np.abs(expectation / TARGET_AEPS - 1.0)
    fine = np.abs(uniform_in_variate_expectation(stratification("uniform_in_variate", 4 * BINS), TARGET_AEPS)
                  / TARGET_AEPS - 1.0)
    assert float(coarse.max()) > REFINEMENT_GAIN * float(fine.max()), (coarse, fine)


def test_midpoint_is_the_deterministic_bin_sum() -> None:
    strata = stratification("midpoint")
    estimate, _ = stratified_run(strata, np.random.default_rng(SEED))
    expected = np.array([sum(b.weight for b in strata.stratification_bins if b.midpoint > 1.0 - aep)
                         for aep in TARGET_AEPS.tolist()])
    np.testing.assert_allclose(estimate, expected, rtol=1e-12)
    edges = np.array([b.upper_bound for b in strata.stratification_bins[1:-2]])
    at_edges = StratifiedAnnual().curve(*_midpoint_events(strata), None,
                                        np.asarray(MAGNITUDE.inverse_cdf(edges), dtype=np.float64), [0.5]).aep_at_level
    np.testing.assert_allclose(at_edges, 1.0 - edges, rtol=1e-9)


def _midpoint_events(strata: MagnitudeStratification) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """One event per bin at its midpoint with the bin weight."""
    probabilities = np.array([b.midpoint for b in strata.stratification_bins])
    weights = np.array([b.weight for b in strata.stratification_bins])
    return (np.asarray(MAGNITUDE.inverse_cdf(probabilities), dtype=np.float64), weights,
            np.arange(len(strata.stratification_bins)))
