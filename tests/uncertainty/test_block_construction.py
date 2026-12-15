"""The blocks' placement counts and year maxima equal the pair-by-pair walk they replaced, bit for bit."""

from __future__ import annotations

import math
import struct

import numpy as np
import pytest

from stochastics._dotnet import DOTNET_NAN
from stochastics.uncertainty.bootstrap import _placement_counts_and_year_maxima


def _walk(storms, depths, storm_years, storm_count, year_count):
    """The pair-by-pair walk (the reference loop)."""
    counts, maxima = [0] * storm_count, [0.0] * year_count
    for storm, depth in zip(storms.tolist(), depths.tolist(), strict=True):
        counts[storm] += 1
        year = int(storm_years[storm])
        current = maxima[year]
        maxima[year] = DOTNET_NAN if math.isnan(depth) or math.isnan(current) else max(current, depth)
    return counts, maxima


def _bits(values):
    return [struct.pack("<d", v) for v in values]


@pytest.mark.parametrize("seed", [0, 1, 2, 3])
def test_the_counts_and_maxima_equal_the_walk(seed: int) -> None:
    # Arrange: storms in unsorted pair order, some years without storms, zero and signed-zero depths, a NaN in one year.
    rng = np.random.default_rng(seed)
    storm_count, year_count = 40, 12
    storm_years = rng.integers(0, year_count - 2, storm_count)
    storms = rng.integers(0, storm_count, 3000)
    depths = np.where(rng.random(3000) < 0.2, 0.0, rng.gamma(2.0, 1.0, 3000))
    depths[rng.integers(0, 3000, 5)] = -0.0
    if seed % 2:
        depths[17] = np.nan

    # Act
    counts, maxima = _placement_counts_and_year_maxima(storms, depths, storm_years, storm_count, year_count)
    expected_counts, expected_maxima = _walk(storms, depths, storm_years, storm_count, year_count)

    # Assert
    assert counts == expected_counts
    assert _bits(maxima) == _bits(expected_maxima)
