"""stochastics.domain.similarity: the bootstrap L-moments, its random stream and the two-sided p-values."""

from __future__ import annotations

import numpy as np
import pytest
from scipy.stats import percentileofscore

from stochastics.domain import (
    BOOTSTRAP_STREAM,
    BootstrapLMoments,
    LMomentField,
    WatershedAnnualMaxima,
    bootstrap_l_moments,
    l_coefficient_of_variation,
    l_moment_statistics,
    similarity_p_values,
)
from stochastics.domain.similarity import _two_sided
from pynumerics.statistics import linear_moments
from stochastics.random import generator


def test_l_moments_are_numerics_values() -> None:
    sample = np.random.RandomState(11).gamma(1.5, 10.0, 120)
    assert l_moment_statistics(sample) == tuple(float(value) for value in linear_moments(sample))
    assert all(np.isnan(value) for value in l_moment_statistics([1.0, 2.0, 3.0]))
    with pytest.raises(ValueError, match="one-dimensional"):
        l_moment_statistics(np.ones((2, 4)))
    l1, l2, _, _ = l_moment_statistics(sample)
    assert l_coefficient_of_variation(l1, l2) == l2 / l1
    assert np.isnan(l_coefficient_of_variation(0.0, 0.0))


def test_two_sided_p_values_follow_scipy_rank_percentiles() -> None:
    trials = np.round(np.random.RandomState(5).normal(size=400), 1)  # many ties
    scores = np.concatenate([trials[:50], [-10.0, 10.0, 0.05, np.nan]])
    expected = [0.5 - abs((percentileofscore(trials, score) - 50) / 100) for score in scores]
    np.testing.assert_array_equal(_two_sided(trials, scores), expected)
    assert np.all(np.isnan(_two_sided(np.array([1.0, np.nan]), np.array([0.5]))))


def _storms(totals: np.ndarray | None = None, years: int = 5) -> WatershedAnnualMaxima:
    if totals is None:
        values = np.random.RandomState(9).gamma(2.0, 1.0, (years, 3, 3, 3))
        values[:, :, 0, 0] = np.nan
    else:
        values = totals[:, None, :, :]
        years = totals.shape[0]
    return WatershedAnnualMaxima(years=np.arange(2000, 2000 + years), values=values,
                                 stamps=np.zeros((years, values.shape[1]), dtype="datetime64[ns]"),
                                 latitude=np.arange(float(values.shape[2])), longitude=np.arange(float(values.shape[3])))


def _trial(storms: WatershedAnnualMaxima, years: np.ndarray) -> tuple[float, ...]:
    """One trial written out: the composite of the drawn years, its non-missing non-zero cells, Numerics."""
    field = np.mean(storms.totals[years].transpose(1, 2, 0), axis=2).flatten()
    field = field[~np.isnan(field)]
    l1, l2, t3, t4 = l_moment_statistics(field[field != 0])
    return l1, l2, t3, t4, l2 / l1


def test_bootstrap_draws_from_the_named_stream_of_the_callers_seed() -> None:
    storms = _storms()
    moments = bootstrap_l_moments(storms, "mean", seed=20261022, trials=30)
    assert moments.metadata == {"generator": "PCG64", "master_seed": 20261022, "stream": BOOTSTRAP_STREAM,
                                "seed": 20261022}
    assert BOOTSTRAP_STREAM == "TranspositionDomain:Bootstrap"
    draws = generator(20261022, BOOTSTRAP_STREAM).integers(0, 5, size=(30, 5))
    assert tuple(moments.values[:, 4]) == _trial(storms, draws[4])
    again = bootstrap_l_moments(storms, "mean", seed=20261022, trials=30)
    np.testing.assert_array_equal(again.values, moments.values)
    other = bootstrap_l_moments(storms, "mean", seed=7, trials=30)
    assert not np.array_equal(other.values, moments.values)
    assert moments.excluded_trials == 0 and moments.compatibility == "corrected"


def test_a_cloud_compute_seed_folds_its_high_bits_into_the_stream_name() -> None:
    seed = 2**31 + 5
    moments = bootstrap_l_moments(_storms(), seed=seed, trials=3)
    assert moments.metadata == {"generator": "PCG64", "master_seed": 5, "stream": BOOTSTRAP_STREAM + "#1",
                                "seed": seed}


def test_slam_compatible_bootstrap_draws_slams_years() -> None:
    storms = _storms()
    moments = bootstrap_l_moments(storms, "mean", trials=30, compatibility="slam-compatible")
    draws = np.random.RandomState(42).randint(0, 5, size=[5, 30])
    assert tuple(moments.values[:, 4]) == _trial(storms, draws[:, 4])
    assert moments.metadata == {"generator": "RandomState", "master_seed": 42, "stream": None, "seed": 42}
    median = bootstrap_l_moments(storms, "median", trials=30, compatibility="slam-compatible")
    assert median.values.shape == (5, 30) and not np.array_equal(median.values, moments.values)


def test_undefined_trials_are_set_aside_and_counted() -> None:
    # One year with rain in every cell, two dry years: a trial that draws only dry years has no non-zero cell.
    totals = np.zeros((3, 2, 4))
    totals[0] = np.arange(1.0, 9.0).reshape(2, 4)
    storms = _storms(totals)
    corrected = bootstrap_l_moments(storms, seed=3, trials=200)
    draws = generator(3, BOOTSTRAP_STREAM).integers(0, 3, size=(200, 3))
    dry = int(np.count_nonzero(np.all(draws != 0, axis=1)))
    assert dry > 0 and corrected.excluded_trials == dry
    np.testing.assert_array_equal(corrected.usable, ~np.all(draws != 0, axis=1))
    field = LMomentField(np.array([[4.5]]), np.array([[0.3]]), np.array([[0.0]]), np.array([[0.1]]))
    p_values = similarity_p_values(field, corrected)
    assert p_values.excluded_trials == dry and np.isfinite(p_values.total[0, 0])
    slam = bootstrap_l_moments(storms, trials=200, compatibility="slam-compatible")
    assert slam.excluded_trials == 0 and slam.usable.all()
    assert np.all(np.isnan(similarity_p_values(field, slam).total))


def test_bootstrap_checks_its_arguments() -> None:
    with pytest.raises(TypeError, match="WatershedAnnualMaxima"):
        bootstrap_l_moments(np.ones((2, 2)), seed=1)
    with pytest.raises(ValueError, match="composite"):
        bootstrap_l_moments(_storms(), "mode", seed=1)
    with pytest.raises(ValueError, match="trials"):
        bootstrap_l_moments(_storms(), seed=1, trials=0)
    with pytest.raises(ValueError, match="seed is required"):
        bootstrap_l_moments(_storms())
    with pytest.raises(ValueError, match="fixed seed 42"):
        bootstrap_l_moments(_storms(), seed=42, compatibility="slam-compatible")
    with pytest.raises(ValueError, match="compatibility"):
        bootstrap_l_moments(_storms(), seed=1, compatibility="slam")
    with pytest.raises(TypeError, match="integer"):
        bootstrap_l_moments(_storms(), seed=1.5)


def test_p_values_test_the_anchors_with_an_l_cv() -> None:
    bootstrap = BootstrapLMoments(values=np.vstack([np.linspace(0, 1, 11)] * 5), composite="mean",
                                  compatibility="corrected")
    nan = np.nan
    field = LMomentField(l_location=np.array([[0.5, nan, 0.2]]),
                         l_coefficient_of_variation=np.array([[0.5, nan, nan]]),
                         l_skewness=np.array([[nan, 0.1, 0.9]]), l_kurtosis=np.array([[0.5, 0.5, 0.5]]))
    p_values = similarity_p_values(field, bootstrap)
    np.testing.assert_array_equal(p_values.tested, [[True, False, False]])
    middle = 0.5 - abs((percentileofscore(bootstrap.values[0], 0.5) - 50) / 100)
    assert p_values.l_location[0, 0] == middle and np.isnan(p_values.l_location[0, 2])
    assert np.isnan(p_values.l_skewness[0, 0])
    assert p_values.total[0, 0] == (middle + middle) + middle
    assert np.all(np.isnan(p_values.total[0, 1:]))
    with pytest.raises(TypeError, match="BootstrapLMoments"):
        similarity_p_values(field, bootstrap.values)
    with pytest.raises(ValueError, match="shape"):
        similarity_p_values(field, BootstrapLMoments(values=bootstrap.values[:4], composite="mean",
                                                     compatibility="corrected"))


@pytest.mark.parametrize(("zero_cells", "zeros_in_sample"), [("kept-at-anchors", False), ("kept", True),
                                                             ("dropped", False)])
def test_the_bootstrap_keeps_zero_cells_only_when_asked(zero_cells: str, zeros_in_sample: bool) -> None:
    # Every year holds the same field with two dry cells, so every trial's composite is that field.
    field = np.array([0.0, 0.0, 1.0, 2.0, 3.0, 5.0, 8.0, 13.0]).reshape(2, 4)
    storms = _storms(np.repeat(field[None], 3, axis=0))
    moments = bootstrap_l_moments(storms, seed=5, trials=4, zero_cells=zero_cells)
    sample = field.ravel() if zeros_in_sample else field.ravel()[field.ravel() != 0]
    l1, l2, t3, t4 = linear_moments(sample)
    np.testing.assert_array_equal(moments.values[:4, 0], [l1, l2, t3, t4])


def test_the_bootstrap_refuses_an_unknown_zero_cell_rule() -> None:
    with pytest.raises(ValueError, match="zero_cells"):
        bootstrap_l_moments(_storms(), seed=1, zero_cells="ignored")
