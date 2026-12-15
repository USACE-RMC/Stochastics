"""The harmonic features, the seasonal selection fit and its refusals."""

from __future__ import annotations

import math

import numpy as np
import pytest

from stochastics.catalog import SeasonalSelectionFit, fit_seasonal_selection_weights, harmonic_features

DAYS = [15, 15, 196, 196]
MASS = [0.5, 0.5, 0.25, 0.25]
OBSERVED = [15, 196, 196]


def test_harmonic_features_hold_cosine_then_sine_per_harmonic() -> None:
    # Act
    features = harmonic_features([0.0, 91.25], harmonics=2, period=365.0)
    # Assert
    assert features.shape == (2, 4)
    np.testing.assert_allclose(features[0], [1.0, 0.0, 1.0, 0.0], atol=1e-15)
    np.testing.assert_allclose(features[1], [0.0, 1.0, -1.0, 0.0], atol=1e-15)
    np.testing.assert_allclose(harmonic_features([10.0], period=20.0), harmonic_features([30.0], period=20.0),
                               rtol=0.0, atol=1e-14)


@pytest.mark.parametrize(("arguments", "message"), [
    (([1.0], 0), "harmonics"), (([1.0], 1.5), "harmonics"), (([1.0], 2, 0.0), "period"),
    (([1.0], 2, math.inf), "period"), (([math.nan],), "finite"), (([math.inf],), "finite")])
def test_harmonic_features_refuse_their_domain(arguments: tuple, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        harmonic_features(*arguments)


def test_the_fit_reports_its_weight_function_and_provenance() -> None:
    # Act
    fit = fit_seasonal_selection_weights(DAYS, MASS, OBSERVED)
    # Assert
    assert isinstance(fit, SeasonalSelectionFit)
    assert (fit.harmonics, fit.period) == (2, 365.0) and fit.iterations >= 1
    np.testing.assert_array_equal(fit.weight(DAYS), fit.weights)
    np.testing.assert_allclose(fit.fitted_moments, fit.target_moments, rtol=0.0, atol=1e-12)
    text = fit.source("fit-file")
    assert text.startswith("fit-file;K=2;period=365.0;coefficients=[")
    assert repr(float(fit.coefficients[0])) in text


def test_a_storm_of_zero_mass_takes_no_part_but_receives_a_weight() -> None:
    # Act
    fit = fit_seasonal_selection_weights([*DAYS, 100.0], [*MASS, 0.0], OBSERVED)
    plain = fit_seasonal_selection_weights(DAYS, MASS, OBSERVED)
    # Assert
    assert fit.shares[4] == 0.0 and fit.weights[4] > 0.0
    np.testing.assert_array_equal(fit.coefficients, plain.coefficients)


def test_observed_weights_are_the_repeated_storms() -> None:
    # Act
    weighted = fit_seasonal_selection_weights(DAYS, MASS, [15, 196], observed_weights=[1.0, 2.0])
    repeated = fit_seasonal_selection_weights(DAYS, MASS, OBSERVED)
    # Assert
    np.testing.assert_allclose(weighted.target_moments, repeated.target_moments, rtol=0.0, atol=1e-15)


@pytest.mark.parametrize(("arguments", "keywords", "message"), [
    ((DAYS, MASS[:3], OBSERVED), {}, "baseline_mass"),
    ((DAYS, [1.0, -1.0, 1.0, 1.0], OBSERVED), {}, "baseline_mass"),
    ((DAYS, [0.0] * 4, OBSERVED), {}, "baseline_mass"),
    ((DAYS, [math.nan, 1.0, 1.0, 1.0], OBSERVED), {}, "baseline_mass"),
    ((DAYS, MASS, []), {}, "observed_days"),
    ((DAYS, MASS, OBSERVED), {"observed_weights": [1.0]}, "observed_weights"),
    ((DAYS, MASS, OBSERVED), {"observed_weights": [1.0, -1.0, 1.0]}, "observed_weights"),
    ((DAYS, MASS, OBSERVED), {"observed_weights": [0.0, 0.0, 0.0]}, "observed_weights")])
def test_the_fit_refuses_inconsistent_inputs(arguments: tuple, keywords: dict, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        fit_seasonal_selection_weights(*arguments, **keywords)


def test_the_fit_refuses_moments_outside_the_storms_convex_hull() -> None:
    with pytest.raises(ValueError, match="convex hull"):
        fit_seasonal_selection_weights([10.0, 20.0], [1.0, 1.0], [200.0], max_iterations=20)


def _sequential(pairs) -> float:
    """Left-to-right binary64 sum of products from 0.0."""
    total = 0.0
    for left, right in pairs:
        total += float(left) * float(right)
    return total


def test_the_fit_reduces_in_a_declared_sequential_order() -> None:
    """Moments, tilts and weights are sequential sums over storms, independent of the BLAS build."""
    rng = np.random.default_rng(42)
    storm_days = rng.uniform(0.0, 365.0, size=700)
    mass = rng.gamma(0.7, 1.0, size=700)
    observed_days = rng.normal(200.0, 40.0, size=900) % 365.0
    observed_weights = rng.uniform(0.2, 1.0, size=900)
    fit = fit_seasonal_selection_weights(storm_days, mass, observed_days, observed_weights=observed_weights)
    features = harmonic_features(storm_days)
    observed = harmonic_features(observed_days)
    w = observed_weights / observed_weights.sum()
    target = [_sequential(zip(w, observed[:, k])) for k in range(4)]
    assert fit.target_moments.tolist() == target
    moments = [_sequential(zip(fit.shares, features[:, k])) for k in range(4)]
    assert fit.fitted_moments.tolist() == moments
    weights = [np.exp(_sequential(zip(row, fit.coefficients))) for row in features]
    assert fit.weights.tolist() == weights
    np.testing.assert_allclose(fit.fitted_moments, fit.target_moments, rtol=0, atol=1e-12)


def test_a_fit_stalled_at_the_numerical_floor_converges_and_reports_its_residual() -> None:
    # Arrange: a fit asked for a moment match below what floating point reaches; its line search stalls near the solution.
    rng = np.random.default_rng(12)
    days = rng.uniform(0.0, 365.0, 800)
    mass = rng.gamma(0.5, 1.0, 800) * rng.integers(0, 4, 800)
    observed = rng.uniform(100.0, 300.0, 90)
    weights = rng.integers(1, 4, 90).astype(float)

    # Act
    fit = fit_seasonal_selection_weights(days, mass, observed, observed_weights=weights, tolerance=1e-30)
    reference = fit_seasonal_selection_weights(days, mass, observed, observed_weights=weights)

    # Assert: the stalled fit is the converged one, within the floor, and says how close it came.
    assert fit.residual <= 1e-8 and reference.residual <= 1e-12
    np.testing.assert_allclose(fit.weights, reference.weights, rtol=1e-6)
    with pytest.raises(ValueError, match="convex hull"):
        fit_seasonal_selection_weights([15, 15, 196, 196], [0.5, 0.5, 0.25, 0.25], [300, 300])
