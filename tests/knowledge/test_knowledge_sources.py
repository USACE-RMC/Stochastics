"""The knowledge sources: ensemble rows, pool picks, the seasonality source and the dual-use refusal."""

from __future__ import annotations

import math

import numpy as np
import pytest

from stochastics.knowledge.sources import (
    KnowledgeError,
    SeasonalitySource,
    check_pool_source_use,
    curve_rows,
    ensemble_rows,
    monthly_cumulative,
    parameter_rows,
    pool_variant_rows,
    sample_month,
    wilson_score_interval,
)
from pynumerics.distributions import Normal
from stochastics.frequency.ensemble import ParameterEnsemble, draw_weighted_rows
from stochastics.random import MersenneTwister, derive_seed


def test_ensemble_rows_are_the_curve_walk_at_every_count() -> None:
    # Arrange
    weights = np.array([2.0, 0.0, 1.0])
    ensemble = ParameterEnsemble("Gumbel", [[1.0, 1.0], [2.0, 1.0], [3.0, 1.0]], weights)

    # Act
    equal_count = ensemble_rows(weights, 3, 5)
    drawn = ensemble_rows(weights, 40, 5)

    # Assert: the walk is the frequency curve's own (one function), and a zero-weight row is never drawn, also when
    # the realization count equals the row count.
    assert equal_count.tolist() == draw_weighted_rows(weights, 3, 5).tolist()
    assert 1 not in equal_count.tolist()
    assert drawn.tolist() == ensemble.draw_weighted_rows(40, 5).tolist()
    assert drawn.tolist() == draw_weighted_rows(weights, 40, 5).tolist()
    assert 1 not in drawn.tolist()
    assert drawn.dtype == np.int32


@pytest.mark.parametrize("weights", [[1.0] * 10, [0.0] * 10, [2.5] * 10])
def test_equal_weights_at_an_equal_count_map_the_identity(weights: list[float]) -> None:
    # Equal (or all-zero, read as uniform) weights at count == rows: every row once, the MapEnsembleRows rule.
    assert ensemble_rows(weights, 10, 7).tolist() == list(range(10))
    assert parameter_rows(weights, 10, 3).tolist() == list(range(10))
    assert curve_rows(weights, 10, 3).tolist() == list(range(10))


def test_equal_weights_at_another_count_draw_the_walk() -> None:
    assert ensemble_rows([1.0] * 4, 9, 7).tolist() == draw_weighted_rows(np.ones(4), 9, 7).tolist()


def test_the_walk_selects_the_first_row_whose_cumulative_weight_exceeds_the_uniform() -> None:
    # Arrange
    weights = [1.0, 3.0]
    uniforms = MersenneTwister(9).next_doubles(20)

    # Act
    rows = ensemble_rows(weights, 20, 9)

    # Assert
    assert rows.tolist() == [0 if u < 0.25 else 1 for u in uniforms.tolist()]


def test_named_streams_derive_their_seeds() -> None:
    weights = [1.0, 1.0]
    assert parameter_rows(weights, 7, 3).tolist() == ensemble_rows(weights, 7,
                                                                   derive_seed(3, "Parameters.Uncertainty")).tolist()
    assert curve_rows(weights, 7, 3).tolist() == ensemble_rows(weights, 7,
                                                               derive_seed(3, "FrequencyCurve.Uncertainty")).tolist()


def test_pool_rows_draw_next_int_only_when_counts_differ() -> None:
    # Act
    identity = pool_variant_rows(4, 4, 11)
    drawn = pool_variant_rows(4, 6, 11)

    # Assert
    random = MersenneTwister(11)
    assert identity.tolist() == [0, 1, 2, 3]
    assert drawn.tolist() == [random.next_int(4) for _ in range(6)]
    with pytest.raises(ValueError):
        pool_variant_rows(0, 3, 1)


def test_a_pool_source_is_never_both_a_curve_ensemble_and_a_percentile_slot() -> None:
    check_pool_source_use(curve_ensemble=True, percentile_slot=False)
    check_pool_source_use(curve_ensemble=False, percentile_slot=True)
    with pytest.raises(KnowledgeError) as error:
        check_pool_source_use(curve_ensemble=True, percentile_slot=True)
    assert error.value.code == "pool-dual-use"


def test_month_sampling_and_cumulative() -> None:
    # Arrange
    pmf = np.zeros(12)
    pmf[[0, 5, 11]] = [1.0, 2.0, 1.0]

    # Act
    cumulative = monthly_cumulative(pmf)
    months = sample_month(pmf, [0.0, 0.2499, 0.25, 0.7499, 0.75, 0.999999])

    # Assert
    assert cumulative[-1] == 1.0 and cumulative[0] == 0.25
    assert months.tolist() == [1, 1, 6, 6, 12, 12]
    with pytest.raises(ValueError):
        monthly_cumulative(np.zeros(12))
    with pytest.raises(ValueError):
        monthly_cumulative(np.ones(11))


def test_wilson_box_draws_renormalized_pmfs_inside_the_intervals() -> None:
    # Arrange
    counts = np.arange(12, dtype=np.float64) + 1.0
    source = SeasonalitySource("WilsonScore", month_counts=counts, confidence_level=0.9)

    # Act
    pmf = source.initialize(200, 17)

    # Assert
    np.testing.assert_allclose(pmf.sum(axis=1), 1.0, rtol=0, atol=1e-15)
    bounds = [wilson_score_interval(c, counts.sum(), 0.9) for c in counts]
    raw_upper = np.array([b[1] for b in bounds])
    assert np.all(pmf >= 0.0)
    assert np.all(pmf <= raw_upper / np.array([b[0] for b in bounds]).sum() + 1e-12)
    assert source.initialize(200, 17).tobytes() == pmf.tobytes()


def test_wilson_interval_is_numerics_bit_for_bit_and_refuses_invalid_counts() -> None:
    # Statistics.WilsonScoreInterval evaluates the SeasonalitySource.WilsonScoreInterval expression in its order.
    rng = np.random.default_rng(8)
    for _ in range(300):
        trials = float(rng.integers(1, 5000))
        successes = float(rng.integers(0, int(trials) + 1))
        level = float(rng.uniform(0.5, 0.999))
        z = float(Normal(0.0, 1.0).inverse_cdf(0.5 + level / 2.0))
        p_hat = successes / trials
        z_squared_over_n = z * z / trials
        denominator = 1.0 + z_squared_over_n
        center = (p_hat + z_squared_over_n / 2.0) / denominator
        half = z * math.sqrt(p_hat * (1.0 - p_hat) / trials + z_squared_over_n / (4.0 * trials)) / denominator
        assert wilson_score_interval(successes, trials, level) == (max(0.0, center - half), min(1.0, center + half))
    for successes, trials, level in ((1.0, 0.0, 0.9), (11.0, 10.0, 0.9), (-1.0, 10.0, 0.9), (1.0, 10.0, 1.0)):
        with pytest.raises(ValueError):
            wilson_score_interval(successes, trials, level)


def test_wilson_interval_closed_form() -> None:
    # Arrange: z = 1.959963984540054 at 95 %.
    z = 1.959963984540054
    p, n = 3.0 / 10.0, 10.0

    # Act
    low, high = wilson_score_interval(3.0, 10.0, 0.95)

    # Assert
    center = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    assert low == pytest.approx(center - half, rel=1e-12)
    assert high == pytest.approx(center + half, rel=1e-12)


def test_dirichlet_draws_through_numerics_and_bad_configurations_are_refused() -> None:
    draws = SeasonalitySource("Dirichlet").initialize(3, 1)
    assert draws.shape == (3, 12)
    assert np.all(draws > 0.0)
    np.testing.assert_allclose(draws.sum(axis=1), 1.0, rtol=0, atol=1e-12)
    from pynumerics.multivariate import Dirichlet

    assert draws.tobytes() == np.asarray(Dirichlet(np.ones(12)).generate_random_values(3, 1)).tobytes()
    with pytest.raises(KnowledgeError) as error:
        SeasonalitySource("WilsonScore").initialize(3, 1)
    assert error.value.code == "seasonality-invalid"
    assert SeasonalitySource("Dirichlet", alpha=np.zeros(12)).validate()[0] is False
    with pytest.raises(ValueError):
        SeasonalitySource("Kernel")


def test_the_weights_are_honoured_when_the_count_equals_the_rows() -> None:
    # A configuration means the same with and without a sampling plan: the weights decide the rows at any count.
    weights = [0.98, 0.01, 0.01]
    shares = [float(np.mean(ensemble_rows(weights, 3, seed) == 0)) for seed in range(200)]
    assert float(np.mean(shares)) > 0.9
