"""The exact measure's atoms and tails equal the pair-by-pair walk they replaced, bit for bit."""

from __future__ import annotations

import struct

import numpy as np
import pytest

from stochastics.uncertainty.exact_curve import ExactRainfallMeasure, _clamp_unit, _kahan_running_sums


def _walk(sorted_depths: np.ndarray, weights: np.ndarray) -> tuple[list[float], list[float], list[float]]:
    """The pair-by-pair construction (the reference: the loop the vectorized constructor replaced)."""
    sorted_list = np.asarray(sorted_depths, dtype=np.float64).ravel().tolist()
    weight_list = np.asarray(weights, dtype=np.float64).ravel().tolist()
    unique = sum(1 for i in range(len(sorted_list)) if i == 0 or sorted_list[i] != sorted_list[i - 1])
    depths, inclusive, strict = [0.0] * unique, [0.0] * unique, [0.0] * unique
    count = len(sorted_list)
    running = _kahan_running_sums(weight_list[::-1])
    tail, atom, pair = 0.0, unique - 1, count - 1
    while pair >= 0:
        depth = sorted_list[pair]
        depths[atom] = depth
        strict[atom] = _clamp_unit(tail)
        pair -= 1
        while pair >= 0 and sorted_list[pair] == depth:
            pair -= 1
        tail = running[count - 2 - pair]
        inclusive[atom] = _clamp_unit(tail)
        atom -= 1
    return depths, inclusive, strict


def _bits(values: list[float]) -> list[bytes]:
    return [struct.pack("<d", v) for v in values]


@pytest.mark.parametrize("size", [0, 1, 7, 511, 512, 5000])
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_the_constructor_equals_the_pair_walk(size: int, seed: int) -> None:
    # Arrange: depths with many ties (rounded draws) and masses summing past one so the clamp acts.
    rng = np.random.default_rng(seed)
    depths = np.sort(np.round(rng.gamma(2.0, 1.5, size), 1))
    weights = rng.random(size) * (2.5 / max(size, 1))

    # Act
    measure = ExactRainfallMeasure(depths, weights, 3.0)
    expected = _walk(depths, weights)

    # Assert
    assert _bits(measure._depth_list) == _bits(expected[0])
    assert _bits(measure._inclusive) == _bits(expected[1])
    assert _bits(measure._strict) == _bits(expected[2])
    assert _bits(measure.support_depths.tolist()) == _bits(expected[0])
    assert not measure.support_depths.flags.writeable


def test_signed_zeros_nans_and_negative_masses_follow_the_walk() -> None:
    # Arrange: a signed zero tied with zero (the run's last pair names the atom), a NaN (its own atom), a negative mass.
    depths = np.array([-0.0, 0.0, 0.0, 1.0, 1.0, np.nan, np.nan])
    weights = np.array([0.1, -0.3, 0.2, 0.5, 0.7, 0.05, -0.0])

    # Act
    measure = ExactRainfallMeasure(depths, weights, 1.0)
    expected = _walk(depths, weights)

    # Assert
    assert _bits(measure._depth_list) == _bits(expected[0])
    assert _bits(measure._inclusive) == _bits(expected[1])
    assert _bits(measure._strict) == _bits(expected[2])
