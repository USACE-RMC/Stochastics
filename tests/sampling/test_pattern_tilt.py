"""A site tilt within the kNN donor sets: the draw follows ``m_j h_j`` over ``N_K(d)``, the ratio restores ``q(j | d)``.

``PatternPairing.select(..., tilt=mixture)`` draws each target's pattern with probability proportional to its donor
mass times the mixture's factor ``h_j``, normalized over the target's donor set, and records
``log[q(j | d) / q_tilt(j | d)]``. A flat tilt is the untilted draw exactly.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from stochastics.sampling.pattern_pairing import PatternPairing
from stochastics.sampling.site_mixture import SiteMixture

DEPTHS = np.array([1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 8.0, 12.0])
STORMS = np.array([0, 1, 2, 3, 4, 5, 6, 7])
MASSES = np.array([0.1, 0.2, 0.1, 0.15, 0.05, 0.2, 0.1, 0.1])


def _pairing(neighbours: int = 3) -> PatternPairing:
    """Eight one-pair storms on an increasing severity axis."""
    return PatternPairing(DEPTHS, STORMS, MASSES, neighbours)


def _tilt(values: np.ndarray) -> SiteMixture:
    """A one-axis mixture over the eight pairs."""
    return SiteMixture.build(MASSES, {"site": values}, defensive=0.2, tops=(0.25,), band_shares=(0.3, 0.7))


def test_a_flat_tilt_is_the_untilted_draw_exactly():
    # Arrange
    pairing = _pairing()
    flat = SiteMixture.build(MASSES, {"site": np.zeros(8)})
    targets = [1.2, 2.5, 5.0, 20.0]
    uniforms = [0.1, 0.5, 0.7, 0.99]
    # Act
    plain = pairing.select(targets, uniforms)
    tilted = pairing.select(targets, uniforms, tilt=flat)
    # Assert
    assert np.array_equal(plain.pair_index, tilted.pair_index)
    assert np.array_equal(tilted.nominal_probability, tilted.proposal_probability)
    assert np.array_equal(tilted.log_conditional_ratio, np.zeros(4))


def test_the_tilted_probability_is_the_mass_times_the_factor_over_the_donor_set():
    # Arrange
    pairing = _pairing()
    tilt = _tilt(np.array([0.0, 9.0, 1.0, 8.0, 2.0, 7.0, 3.0, 6.0]))
    target = 3.0
    donors = pairing.donor_set(target)
    # Act
    nominal, proposal = pairing.conditional_probabilities([target] * donors.size, donors, tilt=tilt)
    selection = pairing.select([target] * 3, [0.0, 0.5, 0.999], tilt=tilt)
    # Assert
    m, h = MASSES[donors], tilt.ratio[donors]
    assert nominal == pytest.approx(m / m.sum(), rel=1e-14)
    assert proposal == pytest.approx(m * h / (m * h).sum(), rel=1e-14)
    assert selection.log_conditional_ratio == pytest.approx(
        np.log(selection.nominal_probability) - np.log(selection.proposal_probability), rel=1e-14, abs=1e-15)
    assert set(selection.pair_index.tolist()) <= set(donors.tolist())


def test_reweighting_the_tilted_draws_recovers_the_donor_law():
    # Arrange
    pairing = _pairing(neighbours=4)
    tilt = _tilt(np.array([5.0, 0.0, 4.0, 1.0, 3.0, 2.0, 6.0, 0.5]))
    target = 4.0
    donors = pairing.donor_set(target)
    rng = np.random.default_rng(29)
    count = 200_000
    # Act
    selection = pairing.select(np.full(count, target), rng.random(count), tilt=tilt)
    weights = np.exp(selection.log_conditional_ratio)
    estimate = np.array([weights[selection.pair_index == j].sum() for j in donors]) / count
    # Assert
    exact = MASSES[donors] / MASSES[donors].sum()
    assert estimate == pytest.approx(exact, abs=5 * math.sqrt(0.25 / count) / 0.2)


def test_a_tilt_refuses_an_exponent_and_a_foreign_item_set():
    # Arrange
    pairing = _pairing()
    tilt = _tilt(np.arange(8.0))
    # Act / Assert
    with pytest.raises(ValueError, match="exponent"):
        pairing.select([2.0], [0.5], depth_exponent=1.0, tilt=tilt)
    with pytest.raises(ValueError, match="pairs"):
        pairing.select([2.0], [0.5], tilt=SiteMixture.build([0.5, 0.5], {"v": [0.0, 1.0]}))
    with pytest.raises(TypeError, match="SiteMixture"):
        pairing.select([2.0], [0.5], tilt=np.ones(8))
