"""Unit tests of the Politis-White automatic block length (``stochastics.chains.block_length``).

The reference-implementation benchmarks (R ``np::b.star``, Python ``arch``) live in
``test_benchmarks.py``; these tests pin the closed-form pieces and the validation.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from stochastics.chains import BlockLengthSelection, optimal_block_length
from pynumerics.statistics import autocorrelation


def ar1(phi: float, n: int, seed: int) -> np.ndarray:
    """Return a stationary AR(1) series."""
    rng = np.random.default_rng(seed)
    eps = rng.standard_normal(n)
    x = np.empty(n)
    x[0] = eps[0] / math.sqrt(1.0 - phi * phi)
    for t in range(1, n):
        x[t] = phi * x[t - 1] + eps[t]
    return x


def test_block_lengths_follow_the_corrected_formulas_from_the_flat_top_sums() -> None:
    # Arrange
    x = ar1(0.6, 800, 7)
    selection = optimal_block_length(x)
    m = selection.bandwidth
    covariance = autocorrelation(x, m, "covariance")[1]

    def window(t: float) -> float:
        return 1.0 if abs(t) <= 0.5 else max(0.0, 2.0 * (1.0 - abs(t)))

    # Act: G and g(0) by direct summation over k = -M..M
    big_g = math.fsum(window(k / m) * abs(k) * covariance[abs(k)] for k in range(-m, m + 1))
    small_g = math.fsum(window(k / m) * covariance[abs(k)] for k in range(-m, m + 1))
    stationary = (2.0 * big_g**2 / (2.0 * small_g**2)) ** (1.0 / 3.0) * 800 ** (1.0 / 3.0)
    circular = (2.0 * big_g**2 / (4.0 / 3.0 * small_g**2)) ** (1.0 / 3.0) * 800 ** (1.0 / 3.0)

    # Assert: D_SB = 2 g^2 (the 2009 correction) and D_CB = (4/3) g^2
    assert isinstance(selection, BlockLengthSelection)
    assert selection.stationary == pytest.approx(stationary, rel=1e-12)
    assert selection.circular == pytest.approx(circular, rel=1e-12)
    assert selection.circular / selection.stationary == pytest.approx(1.5 ** (1.0 / 3.0), rel=1e-12)


def test_bandwidth_is_twice_the_first_lag_of_the_insignificant_run() -> None:
    # Arrange: an AR(1) with phi = 0.6 at n = 500 has significant lags 1..5 and then a quiet run
    x = ar1(0.6, 500, 11)
    n = x.size
    k_n = max(5, math.ceil(math.sqrt(math.log10(n))))
    bound = 2.0 * math.sqrt(math.log10(n) / n)
    covariance = autocorrelation(x, 40, "covariance")[1]
    rho = covariance / covariance[0]

    # Act
    selection = optimal_block_length(x)

    # Assert
    m = selection.m_hat
    assert np.all(np.abs(rho[m:m + k_n]) < bound)
    assert all(not np.all(np.abs(rho[j:j + k_n]) < bound) for j in range(1, m))
    assert selection.bandwidth == min(2 * m, math.ceil(math.sqrt(n)) + k_n)


def test_cap_applies_to_a_random_walk() -> None:
    # Arrange: a random walk has no insignificant run, so M = m_max and the length is large
    x = np.cumsum(np.random.default_rng(3).standard_normal(400))

    # Act
    selection = optimal_block_length(x)

    # Assert
    assert selection.max_block == math.ceil(min(3.0 * math.sqrt(400), 400 / 3.0))
    assert selection.m_hat == math.ceil(math.sqrt(400)) + 5
    assert selection.circular <= selection.max_block
    assert selection.stationary <= selection.max_block


def test_white_noise_reports_a_length_below_one_unfloored() -> None:
    # Arrange
    x = np.random.default_rng(1).standard_normal(3000)  # a seed whose lag-1 estimate is small

    # Act
    selection = optimal_block_length(x)

    # Assert: reported as computed; the caller raises it to 1 before using it as a mean block length
    assert selection.m_hat == 1
    assert 0.0 < selection.stationary < 1.0


@pytest.mark.parametrize("bad", [np.zeros(20), np.arange(9.0), np.ones((4, 5)), [1.0, np.nan] * 10])
@pytest.mark.parametrize("convention", ["paper", "lag-subsample"])
def test_rejects_short_constant_or_non_finite_series(bad: object, convention: str) -> None:
    # Act / Assert
    with pytest.raises(ValueError):
        optimal_block_length(bad, convention)


def test_lag_subsample_bandwidth_is_twice_the_first_lag_of_its_insignificant_run() -> None:
    # Arrange: the lag-subsample correlations |n R(i)| / sqrt(v1 v2) and K_N = max(5, floor(log10 n))
    x = ar1(0.6, 500, 11)
    n = x.size
    k_n = max(5, int(math.log10(n)))
    m_max = math.ceil(math.sqrt(n)) + k_n
    bound = 2.0 * math.sqrt(math.log10(n) / n)
    e = x - x.mean()
    covariance = autocorrelation(x, m_max, "covariance")[1]
    correlation = np.array([abs(n * covariance[i]) / math.sqrt((e[i + 1:] @ e[i + 1:]) * (e[:-(i + 1)] @ e[:-(i + 1)]))
                            for i in range(m_max + 1)])

    # Act
    selection = optimal_block_length(x, convention="lag-subsample")

    # Assert
    m = selection.m_hat
    assert np.all(correlation[m:m + k_n] < bound)
    assert all(not np.all(correlation[j:j + k_n] < bound) for j in range(0, m))
    assert selection.bandwidth == min(2 * m, m_max)
    assert selection.convention == "lag-subsample" and optimal_block_length(x).convention == "paper"


def test_lag_subsample_reads_lags_past_a_short_series_as_significant() -> None:
    # Arrange: n = 12 searches lags up to m_max = 9 + 5 = 14, past n - 1, where the ratio is undefined
    x = np.random.default_rng(5).standard_normal(12)

    # Act
    selection = optimal_block_length(x, convention="lag-subsample")

    # Assert
    assert 1 <= selection.m_hat <= math.ceil(math.sqrt(12)) + 5
    assert math.isfinite(selection.stationary) and math.isfinite(selection.circular)


def test_unknown_convention_is_rejected() -> None:
    # Act / Assert
    with pytest.raises(ValueError, match="convention"):
        optimal_block_length(ar1(0.6, 500, 11), convention="arch")


def test_autocovariance_uses_divisor_n_at_every_lag() -> None:
    # Arrange
    x = np.array([1.0, 3.0, 2.0, 5.0, 4.0])
    d = x - x.mean()

    # Act
    covariance = autocorrelation(x, 3, "covariance")[1]

    # Assert
    expected = [np.dot(d[k:], d[:x.size - k]) / x.size for k in range(4)]
    np.testing.assert_allclose(covariance, expected, rtol=1e-15, atol=1e-15)


@pytest.mark.parametrize("lag", [0, 5, True])
def test_autocovariance_rejects_lags_outside_the_series(lag: object) -> None:
    # Act / Assert
    with pytest.raises(ValueError):
        autocorrelation([1.0, 2.0, 3.0, 4.0, 5.0], lag, "covariance")
