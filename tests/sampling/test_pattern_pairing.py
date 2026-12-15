"""kNN pattern pairing: the severity axis, donor sets, donor weights and the conditional pattern law.

Every expectation is computed here by brute force over a hand-built pair table: the distance of every pair from the
target on the log-severity axis, the smallest radius whose ball holds ``K`` distinct storms, and the donor law
``q(j | d) = m_j / sum_{i in N_K(d)} m_i``.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from stochastics.sampling.pattern_pairing import (
    DEFAULT_PATTERN_NEIGHBOURS,
    DEFAULT_PATTERN_PAIRING,
    PATTERN_PAIRINGS,
    PatternPairing,
    check_pattern_pairing,
    donor_masses,
    severity,
)

# Six storms; storm 2 holds many placements at nearly one severity, storm 5 one deep pair.
DEPTHS = np.array([1.0, 1.2, 2.0, 2.0, 2.01, 2.02, 2.03, 3.0, 4.0, 4.0, 6.0, 9.0, 0.5, 2.5])
STORMS = np.array([0, 0, 1, 2, 2, 2, 2, 3, 3, 4, 4, 5, 1, 0])
MASSES = np.array([1.0, 2.0, 1.5, 0.5, 0.5, 0.5, 0.5, 3.0, 1.0, 2.0, 1.0, 0.25, 0.0, 1.0])


def brute_force(target: float, neighbours: int) -> np.ndarray:
    """The donor set by definition: every eligible pair within the smallest radius holding ``K`` storms."""
    eligible = np.flatnonzero(MASSES > 0)
    logs = np.log(DEPTHS[eligible])
    a = min(max(math.log(target), float(logs.min())), float(logs.max()))
    distance = np.where(logs >= a, logs - a, a - logs)
    for radius in np.unique(distance):
        inside = eligible[distance <= radius]
        if np.unique(STORMS[inside]).size >= neighbours:
            return np.sort(inside)
    raise AssertionError("too few storms")


def make(neighbours: int = 3) -> PatternPairing:
    return PatternPairing(DEPTHS, STORMS, MASSES, neighbours)


def test_constants_and_option_check() -> None:
    assert PATTERN_PAIRINGS == ("knn", "rank-band")
    assert DEFAULT_PATTERN_PAIRING == "knn" and DEFAULT_PATTERN_NEIGHBOURS == 50
    assert check_pattern_pairing("knn", 7) == ("knn", 7)
    assert check_pattern_pairing("rank-band", 7) == ("rank-band", 7)
    for pairing, neighbours in (("nearest", 5), ("knn", 0), ("knn", 2.5), ("knn", True)):
        with pytest.raises(ValueError):
            check_pattern_pairing(pairing, neighbours)


def test_severity_is_the_log_depth_and_refuses_nonpositive_depths() -> None:
    assert np.array_equal(severity(np.array([1.0, math.e])), np.log(np.array([1.0, math.e])))
    for bad in ([0.0], [-1.0], [math.nan]):
        with pytest.raises(ValueError):
            severity(np.array(bad))


def test_donor_masses_are_exposure_times_placement_mass_times_multiplicity_share() -> None:
    nominal = np.array([0.1, 0.2, 0.3, 0.4])
    storms = np.array([0, 0, 1, 2])
    masses = donor_masses(nominal, storms, [2, 1, 0])
    assert np.array_equal(masses, nominal * (np.array([2, 2, 1, 0]) / 2.0))


@pytest.mark.parametrize("neighbours", [1, 2, 3, 4, 5, 6])
@pytest.mark.parametrize("target", [0.1, 0.5, 1.0, 1.1, 2.0, 2.015, 2.6, 3.5, 4.0, 5.0, 9.0, 40.0])
def test_donor_sets_match_the_definition_and_hold_at_least_k_storms(target: float, neighbours: int) -> None:
    pairing = make(neighbours)
    donors = np.sort(pairing.donor_set(target))
    assert np.array_equal(donors, brute_force(target, neighbours))
    pairs, storms = pairing.donor_counts([target])
    assert pairs[0] == donors.size and storms[0] == np.unique(STORMS[donors]).size >= neighbours
    assert not np.any(MASSES[donors] == 0.0)


def test_ties_at_the_boundary_are_all_included() -> None:
    # Storm 4 and storm 3 both sit at depth 4.0: one neighbour from 4.0 reaches both, and both pairs at 2.0 tie.
    pairing = make(1)
    assert set(pairing.donor_set(4.0).tolist()) == {8, 9}
    assert set(pairing.donor_set(2.0).tolist()) == {2, 3}
    _, storms = pairing.donor_counts([4.0, 2.0])
    assert storms.tolist() == [2, 2]


def test_many_placements_of_one_storm_count_once() -> None:
    pairing = make(2)
    donors = pairing.donor_set(2.015)
    assert np.unique(STORMS[donors]).size >= 2
    assert {3, 4, 5, 6} <= set(donors.tolist())


def test_out_of_range_targets_reach_the_top_and_bottom_k_storms() -> None:
    pairing = make(2)
    assert np.array_equal(np.sort(pairing.donor_set(1e6)), np.sort(pairing.donor_set(9.0)))
    assert set(pairing.donor_set(1e6).tolist()) == {10, 11}
    assert set(pairing.donor_set(1e-6).tolist()) == {0, 1, 2, 3}
    assert set(pairing.donor_set(0.0).tolist()) == {0, 1, 2, 3}
    assert pairing.deepest_depth == 9.0 and pairing.shallowest_depth == 1.0


@pytest.mark.parametrize("neighbours", [1, 3, 6])
def test_conditional_law_sums_to_one_for_every_target(neighbours: int) -> None:
    pairing = make(neighbours)
    targets = np.geomspace(0.05, 50.0, 97)
    mass = pairing.conditional_mass(targets)
    for target, total in zip(targets.tolist(), mass.tolist(), strict=True):
        donors = brute_force(target, neighbours)
        assert total == pytest.approx(math.fsum(MASSES[donors].tolist()), rel=1e-15)
        q = MASSES[donors] / total
        assert math.fsum(q.tolist()) == pytest.approx(1.0, abs=1e-15)
        nominal, proposal = pairing.conditional_probabilities(np.full(donors.size, target), donors)
        assert np.allclose(nominal, q, rtol=1e-15, atol=0) and np.array_equal(nominal, proposal)


def test_selection_without_a_tilt_has_a_zero_log_ratio_and_recovers_q() -> None:
    pairing = make(3)
    target = 2.6
    donors = brute_force(target, 3)
    count = 200_000
    uniforms = np.random.default_rng(7).random(count)
    selection = pairing.select(np.full(count, target), uniforms)
    assert np.array_equal(selection.log_conditional_ratio, np.zeros(count))
    assert np.array_equal(selection.nominal_probability, selection.proposal_probability)
    assert set(np.unique(selection.pair_index).tolist()) == set(donors.tolist())
    q = MASSES[donors] / MASSES[donors].sum()
    frequency = np.array([(selection.pair_index == j).mean() for j in donors])
    assert np.all(np.abs(frequency - q) <= 6.0 * np.sqrt(q * (1 - q) / count))
    assert np.all(selection.donor_pairs == donors.size)
    assert np.all(selection.donor_storms == np.unique(STORMS[donors]).size)
    assert np.all(selection.conditional_mass == pytest.approx(MASSES[donors].sum(), rel=1e-15))


def test_a_tilt_inside_the_donor_set_is_reweighted_back_to_q_not_to_p() -> None:
    pairing = make(4)
    target = 2.6
    donors = brute_force(target, 4)
    count = 200_000
    uniforms = np.random.default_rng(11).random(count)
    selection = pairing.select(np.full(count, target), uniforms, depth_exponent=3.0)
    tilt = MASSES[donors] * DEPTHS[donors] ** 3.0
    expected_proposal = tilt / tilt.sum()
    q = MASSES[donors] / MASSES[donors].sum()
    position = {int(j): k for k, j in enumerate(donors.tolist())}
    chosen = np.array([position[int(j)] for j in selection.pair_index.tolist()])
    assert np.allclose(selection.proposal_probability, expected_proposal[chosen], rtol=1e-13)
    assert np.allclose(selection.nominal_probability, q[chosen], rtol=1e-13)
    assert np.allclose(selection.log_conditional_ratio, np.log(q[chosen] / expected_proposal[chosen]), atol=1e-13)
    ratio = np.exp(selection.log_conditional_ratio)
    recovered = np.array([ratio[chosen == k].sum() / count for k in range(donors.size)])
    assert np.all(np.abs(recovered - q) <= 0.02)
    # The unconditional pair law p(j) is not what the reweighted draws recover.
    p = MASSES[donors] / MASSES[MASSES > 0].sum()
    assert np.abs(recovered - p).max() > 0.05


def test_one_donor_storm_gives_that_storms_placement_law() -> None:
    pairing = make(1)
    donors = pairing.donor_set(2.015)
    assert set(STORMS[donors].tolist()) == {2}
    selection = pairing.select(np.full(4, 2.015), [0.1, 0.3, 0.6, 0.9])
    assert np.allclose(selection.nominal_probability, MASSES[selection.pair_index] / MASSES[donors].sum())


def test_selection_is_deterministic_and_order_free_of_the_batch() -> None:
    pairing = make(3)
    targets = np.geomspace(0.5, 20.0, 41)
    uniforms = np.linspace(0.0, 0.999, 41)
    first = pairing.select(targets, uniforms)
    order = np.random.default_rng(3).permutation(41)
    second = pairing.select(targets[order], uniforms[order])
    assert np.array_equal(first.pair_index[order], second.pair_index)
    assert np.array_equal(first.nominal_probability[order], second.nominal_probability)


def test_refusals() -> None:
    with pytest.raises(ValueError, match="neighbours"):
        PatternPairing(DEPTHS, STORMS, MASSES, 7)
    with pytest.raises(ValueError, match="neighbours"):
        PatternPairing(DEPTHS, STORMS, MASSES, 0)
    with pytest.raises(ValueError, match="same length"):
        PatternPairing(DEPTHS[:-1], STORMS, MASSES, 2)
    with pytest.raises(ValueError):
        PatternPairing(np.r_[DEPTHS[:-1], 0.0], STORMS, MASSES, 2)
    pairing = make(2)
    with pytest.raises(ValueError, match="target"):
        pairing.select([math.nan], [0.5])
    with pytest.raises(ValueError, match="uniform"):
        pairing.select([2.0], [1.0])
    with pytest.raises(ValueError, match="donor"):
        pairing.conditional_probabilities([9.0], [0])


def test_a_donor_share_below_double_precision_is_refused_naming_the_target_and_share():
    # Arrange: two donors, one of a share of 1e-20 of the set's mass
    pairing = PatternPairing(np.array([1.0, 2.0]), np.array([0, 1]), np.array([1.0, 1e-20]), 2)

    # Act / Assert
    with pytest.raises(ValueError, match=r"target 0 \(depth 1\.5, 2 pairs\).*share of the donor masses is 1e-20"):
        pairing.select([1.5, 1.5], [0.1, 0.99999999])
