"""The per-storm grid of the Poisson link: one array crossing, bitwise the scalar inverse."""

from __future__ import annotations

import math

import numpy as np
import pytest

from stochastics.postprocess import grids
from stochastics.transposition.rate import per_storm_exceedance_probability


def test_per_storm_grid_is_bitwise_the_scalar_inverse_with_its_cap() -> None:
    # Arrange: AEPs on both sides of the 1e-4 switch inside Tools.Log1p, zero, and AEPs whose inverse reaches 1
    rng = np.random.default_rng(21)
    annual = np.concatenate([[0.0, 1e-4, -0.0, 0.999999, math.nextafter(1.0, 0.0)], rng.uniform(0.0, 0.99, 3000),
                             10.0 ** rng.uniform(-12, -1, 3000)])
    cap = math.nextafter(1.0, 0.0)
    for rate in (0.5, 3.0, 40.0):
        # Act
        values = grids.per_storm_grid(annual, rate)
        # Assert
        expected = np.array([min(per_storm_exceedance_probability(rate, float(a)), cap) for a in annual])
        assert values.view(np.int64).tolist() == expected.view(np.int64).tolist()


def test_per_storm_grid_keeps_the_scalar_refusals() -> None:
    assert grids.per_storm_grid([], 0.0).shape == (0,)
    with pytest.raises(ValueError, match="annual_exceedance_probability"):
        grids.per_storm_grid([0.1, 1.0], 2.0)
    with pytest.raises(ValueError, match="basin_rate"):
        grids.per_storm_grid([0.1], -2.0)
    with pytest.raises(ValueError, match="annual_exceedance_probability"):
        grids.per_storm_grid([math.nan], 2.0)
