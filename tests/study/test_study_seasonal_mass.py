"""Tests for the seasonal storm weight normalized over the mass above the matched depth, so the tilt moves season but not the rate above it."""

from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("scipy")
pytest.importorskip("stochastics")

from stochastics.study.sst_steps.measure import fixed_rates, law_rate_factors, storm_laws, weights_over_mass_above


def _catalog(seed=4):
    rng = np.random.default_rng(seed)
    exposure = 1.0 / rng.uniform(30.0, 50.0, 40)
    raw = np.exp(rng.normal(0.0, 0.6, 40))
    above = rng.uniform(0.0, 0.3, 40)
    above[:5] = 0.0
    return exposure, raw, above


def test_the_weights_keep_the_exposure_mass_above_the_depth():
    # Arrange
    exposure, raw, above = _catalog()
    # Act
    weights = weights_over_mass_above(exposure, raw, above)
    # Assert: the seasonal weights move mass among storms but keep the total mass above the depth.
    assert np.sum(exposure * weights * above) == pytest.approx(np.sum(exposure * above), rel=1e-14)
    assert np.allclose(weights / raw, (weights / raw)[0], rtol=1e-14)


def test_a_fixed_rate_under_the_seasonal_law_keeps_the_rate_above_the_depth():
    # Arrange: storm laws from the normalized weights, one fixed rate for both laws.
    exposure, raw, above = _catalog()
    weights = weights_over_mass_above(exposure, raw, above)
    laws = storm_laws(exposure, weights)
    factors = law_rate_factors(exposure, weights)
    # Act
    rates = fixed_rates({"laws": laws, "rate_factors": factors}, 10.0)
    # Assert: the identity, Lambda_D above the depth is the exposure law's under the seasonal law.
    above_exposure = rates["exposure"] * np.sum(laws["exposure"] * above)
    above_seasonal = rates["seasonal"] * np.sum(laws["seasonal"] * above)
    assert above_seasonal == pytest.approx(above_exposure, rel=1e-13)
    assert rates["exposure"] == 10.0 and factors["exposure"] == 1.0


def test_total_mass_weights_inflate_the_rate_above_the_depth_and_these_do_not():
    # Arrange: a tilt toward the storms with mass above the depth, as the season of deep storms gives.
    exposure, _, above = _catalog()
    raw = 1.0 + 4.0 * above
    total = raw * exposure.sum() / np.sum(exposure * raw)
    # Act
    inflation = np.sum(storm_laws(exposure, total)["seasonal"] * above) / np.sum(storm_laws(exposure, total)["exposure"] * above)
    weights = weights_over_mass_above(exposure, raw, above)
    rates = fixed_rates({"laws": storm_laws(exposure, weights), "rate_factors": law_rate_factors(exposure, weights)}, 10.0)
    # Assert: the old normalization moves the rate above the depth; the new one moves it back by exactly that factor.
    assert inflation > 1.05
    assert rates["seasonal"] == pytest.approx(10.0 / inflation, rel=1e-13)


def test_the_weights_refuse_a_catalog_with_no_mass_above_the_depth():
    exposure, raw, _ = _catalog()
    with pytest.raises(ValueError, match="above"):
        weights_over_mass_above(exposure, raw, np.zeros(exposure.size))
