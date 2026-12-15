"""The tail bin of ``sampling.stratify.MagnitudeStratification``: the last bin drawn over its full mass.

The exhaustive last bin weighs ``1 - p_{K-1}``, the mass of ``[p_{K-1}, 1)``, but the four within-bin rules draw
inside ``[p_{K-1}, p_max]``; an AEP read inside or beyond that bin is therefore biased under every rule (it reads 0
at and below ``min_aep``). With ``tail_bin`` set the last bin draws uniformly in probability on ``[p_{K-1}, 1)``
with equal weights, which makes every read in the bin unbiased. ``with_tail_bin`` places the tail bin's inner edge
at a chosen AEP, so the interior bins tile the reporting range and the event count is unchanged.

The reads are checked against their exact expectations at the screening configuration (20 Gumbel bins, interior
range AEP 0.99 to 1e-8, 50 events per bin). For a response monotone in the magnitude the read at AEP ``a`` with
``a`` in bin ``j`` is ``sum_{k>j} pi_k + pi_j B/M`` with ``B ~ Binomial(M, q)``: ``q = a / (1 - p_{K-1})`` in the
tail bin, ``q = (p_{j+1} - p_x)/(p_{j+1} - p_j)`` under ``uniform_in_probability``. So the read is unbiased, its
standard deviation is ``pi_j sqrt(q (1 - q) / M)``, and it is exact with zero variance at every bin edge. A Monte
Carlo pass through the post-processor's assembler confirms both moments within ``K_SE`` standard errors.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from pynumerics.distributions import Gumbel
from stochastics.postprocess.survival import TotalProbabilityAssembler
from stochastics.sampling.stratify import WITHIN_BIN_RULES, MagnitudeStratification

K_SE = 5.0
"""The number of standard errors every Monte Carlo agreement allows, declared before any draw."""
VARIANCE_BAND = 3.0
"""The observed over exact variance must lie in ``[1 / VARIANCE_BAND, VARIANCE_BAND]``."""
EVENTS_PER_BIN = 50
"""The screening configuration's quota; 20 bins times 50 events is 1,000 events."""
REPLICATIONS = 300
"""Independent replications of the Monte Carlo pass."""
SEED = 20261024
"""The seed of the replications' generator."""
LAST_UNIFORM = 1.0 - 2.0**-53
"""The largest double below one."""
MAGNITUDE = Gumbel(30.0, 8.0)
"""The annual magnitude whose quantiles are the response."""
TAIL_AEPS = (8e-9, 5e-9, 2e-9, 1e-9)
"""AEPs inside the tail bin, where the Monte Carlo pass has events to read."""


def screening(tail: bool = True) -> MagnitudeStratification:
    """Return the initialized screening stratification: 19 interior bins plus the tail, or the legacy 20 bins."""
    strata = (MagnitudeStratification.with_tail_bin(1e-8, 0.99, 20, "gumbel", "uniform_in_probability") if tail
              else MagnitudeStratification(1e-8, 0.99, 20, "gumbel", "uniform_in_probability"))
    strata.initialize()
    return strata


def exact_read(strata: MagnitudeStratification, aep: float) -> tuple[float, float]:
    """Return the exact expectation and standard deviation of the ``uniform_in_probability`` read at ``aep``."""
    bins = strata.stratification_bins
    p = 1.0 - aep
    j = next((i for i, b in enumerate(bins) if p < b.upper_bound), len(bins) - 1)
    above = math.fsum(b.weight for b in bins[j + 1:])
    if strata.tail_bin and j == len(bins) - 1:
        q = aep / (1.0 - bins[j].lower_bound)
    else:
        q = (bins[j].upper_bound - p) / (bins[j].upper_bound - bins[j].lower_bound)
    q = min(max(q, 0.0), 1.0)
    weight = bins[j].weight
    return above + weight * q, weight * math.sqrt(q * (1.0 - q) / EVENTS_PER_BIN)


def test_tail_bin_is_off_by_default_and_leaves_no_trace() -> None:
    strata = MagnitudeStratification(1e-8, 0.99, 20, "gumbel", "uniform_in_variate")
    assert strata.tail_bin is False
    assert "tail_bin" not in strata.to_dict()
    assert MagnitudeStratification(1e-8, 0.99, 20, "gumbel", "uniform_in_variate", tail_bin=False).to_dict() == \
        strata.to_dict()
    assert "TailBin" not in strata.to_xml() and "tail" not in repr(strata)


def test_tail_bin_round_trips_and_keeps_the_xml_element() -> None:
    strata = MagnitudeStratification.with_tail_bin(1e-8, 0.99, 20, "gumbel", "uniform_in_variate")
    element = strata.to_dict()
    assert element["tail_bin"] is True
    again = MagnitudeStratification.from_dict(element)
    assert again.to_dict() == element and again.tail_bin
    assert strata.clone().tail_bin and "tail_bin=True" in repr(strata)
    plain = MagnitudeStratification(strata.min_aep, 0.99, 20, "gumbel", "uniform_in_variate")
    assert strata.to_xml() == plain.to_xml()


def test_tail_bin_must_be_a_bool() -> None:
    with pytest.raises(TypeError, match="tail_bin"):
        MagnitudeStratification(tail_bin=1)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="tail_bin"):
        MagnitudeStratification.from_dict({"type": "MagnitudeStratification", "tail_bin": "yes"})
    strata = MagnitudeStratification()
    with pytest.raises(TypeError, match="tail_bin"):
        strata.tail_bin = None  # type: ignore[assignment]


def test_with_tail_bin_places_the_inner_edge_and_keeps_the_bin_count() -> None:
    strata = screening()
    bins = strata.stratification_bins
    assert len(bins) == 20
    assert strata.min_aep == pytest.approx(3.4997715836482257e-09, rel=1e-12)
    assert 1.0 - bins[-1].lower_bound == pytest.approx(1e-8, rel=1e-8)
    assert 1.0 - bins[0].lower_bound == pytest.approx(0.99, rel=1e-12)
    assert bins[-1].weight == 1.0 - bins[-1].lower_bound
    for scale in ("normal", "gumbel"):
        other = MagnitudeStratification.with_tail_bin(1e-6, 0.9, 10, scale)
        other.initialize()
        assert 1.0 - other.stratification_bins[-1].lower_bound == pytest.approx(1e-6, rel=1e-6)


def test_with_tail_bin_refuses_an_extension_beyond_the_probability_range() -> None:
    with pytest.raises(ValueError, match="one bin width"):
        MagnitudeStratification.with_tail_bin(0.05, 0.9, 2, "uniform")
    with pytest.raises(ValueError, match="one bin width"):
        MagnitudeStratification.with_tail_bin(1e-6, 0.9, 10, "log10_uniform")
    with pytest.raises(ValueError, match="inner_min_aep"):
        MagnitudeStratification.with_tail_bin(0.9, 0.5, 10)
    with pytest.raises(ValueError, match="at least 2"):
        MagnitudeStratification.with_tail_bin(1e-8, 0.99, 1)


@pytest.mark.parametrize("rule", WITHIN_BIN_RULES)
def test_tail_draws_are_uniform_in_probability_under_every_rule(rule: str) -> None:
    strata = MagnitudeStratification.with_tail_bin(1e-8, 0.99, 20, "gumbel", rule)
    strata.initialize()
    last = strata.stratification_bins[-1]
    uniforms = [0.0, 0.25, 0.5, 0.75, LAST_UNIFORM]
    probabilities, weights = strata.sample_bin(19, uniforms)
    expected = [min(last.lower_bound + u * (1.0 - last.lower_bound), LAST_UNIFORM) for u in uniforms]
    np.testing.assert_array_equal(probabilities, expected)
    np.testing.assert_array_equal(weights, [last.weight / 5] * 5)
    assert probabilities[-1] == LAST_UNIFORM and probabilities[3] > last.upper_bound
    np.testing.assert_array_equal(strata.variate_densities(19, uniforms), np.ones(5))
    # The interior bins keep the rule's own draws.
    plain = MagnitudeStratification(strata.min_aep, 0.99, 20, "gumbel", rule)
    plain.initialize()
    for index in (0, 18):
        for a, b in zip(strata.sample_bin(index, uniforms[:-1]), plain.sample_bin(index, uniforms[:-1]), strict=True):
            np.testing.assert_array_equal(a, b)


def test_exact_reads_are_unbiased_through_the_tail_and_exact_at_the_inner_edge() -> None:
    tail, legacy = screening(), screening(tail=False)
    edge = 1.0 - tail.stratification_bins[-1].lower_bound
    for aep in (0.5, 1e-2, 1e-4, 1e-6, 1e-7, 2e-8, edge, 5e-9, 2e-9, 1e-9, 1e-10, 1e-12):
        mean, _ = exact_read(tail, aep)
        assert mean == pytest.approx(aep, rel=1e-9)
    mean, sd = exact_read(tail, edge)
    assert sd == 0.0 and mean == pytest.approx(1e-8, rel=1e-8)
    # The relative standard deviation in the tail is sqrt((1 - q) / (q M)), q = a / 1e-8.
    for aep, want in ((5e-9, 0.1414), (2e-9, 0.2828), (1e-9, 0.4243), (1e-10, 1.4071)):
        assert exact_read(tail, aep)[1] / aep == pytest.approx(want, abs=5e-4)
    # The bounded last bin reads nothing at and beyond min_aep, and 21 % low at 2e-8.
    for aep in (1e-8, 1e-9):
        assert exact_read(legacy, aep)[0] == pytest.approx(0.0, abs=1e-20)
    assert exact_read(legacy, 2e-8)[0] / 2e-8 - 1.0 == pytest.approx(-0.2078, abs=5e-4)


def test_monte_carlo_reads_match_the_exact_moments() -> None:
    strata = screening()
    rng = np.random.default_rng(SEED)
    aeps = np.array((1e-2, 1e-6, 2e-8) + TAIL_AEPS)
    levels = np.asarray(MAGNITUDE.inverse_cdf(1.0 - aeps), dtype=np.float64)
    reads = np.empty((REPLICATIONS, aeps.size))
    for r in range(REPLICATIONS):
        assembler = TotalProbabilityAssembler()
        for index in range(strata.number_of_bins):
            probabilities, weights = strata.sample_bin(index, rng.random(EVENTS_PER_BIN))
            values = np.asarray(MAGNITUDE.inverse_cdf(probabilities), dtype=np.float64)
            assembler.add_events(values, float(weights[0]), index)
        reads[r] = assembler.compute_exceedance_probabilities(levels)
    for k, aep in enumerate(aeps.tolist()):
        mean, sd = exact_read(strata, aep)
        observed = reads[:, k]
        assert abs(observed.mean() - mean) <= K_SE * sd / math.sqrt(REPLICATIONS) + 1e-15 * aep
        if sd > 0:
            assert 1.0 / VARIANCE_BAND <= observed.var(ddof=1) / sd**2 <= VARIANCE_BAND
