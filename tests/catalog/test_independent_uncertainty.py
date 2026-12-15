"""Independent distribution laws for catalog multiplicities and positive rate draws.

These tests deliberately do not infer catalog representativeness or uncertainty
coverage. The catalog source's universe contains storm-bearing years only.
"""

from datetime import datetime

import numpy as np
import pytest

from stochastics.catalog import CatalogStorm, StormCatalog
from stochastics.catalog.bootstrap import PoissonRateSource, StormCatalogSource
from stochastics.geometry import Grid
from pynumerics.distributions import Uniform


def test_year_multiplicities_follow_multinomial_law_with_exposure_scaling():
    grid = Grid(0, 0, 1, 1, 1, 1, "TEST")
    storms = [CatalogStorm(np.ones((1, 1, 1), dtype=np.float32), 0, 0, 1,
                           datetime(y, 1, 1), 0, 0, 1, exposure)
              for y, exposure in [(2000, 10), (2000, 20), (2002, 40), (2005, 80)]]
    catalog = StormCatalog(grid, storms, 10, 1, 1)
    source = StormCatalogSource()
    source.initialize(catalog, 12000, 819)
    rows = np.array([source.multiplicities(i) for i in range(12000)])
    np.testing.assert_array_equal(rows[:, 0], rows[:, 1])
    # The ten observed years 2000-2009 (seven of them empty) are resampled: Multinomial(10; 1/10 each), so each
    # storm year has mean 1 and variance 10 (0.1)(0.9) = 0.9, and the storm years' total is Binomial(10, 0.3).
    totals = rows[:, [0, 2, 3]].sum(axis=1)
    assert abs(float(totals.mean()) - 3.0) < 0.05 and abs(float(totals.var()) - 2.1) < 0.1
    np.testing.assert_allclose(rows[:, [0, 2, 3]].mean(axis=0), 1, atol=0.03)
    np.testing.assert_allclose(rows[:, [0, 2, 3]].var(axis=0), 0.9, atol=0.04)
    expected = (rows[:, 0]/10 + rows[:, 1]/20 + rows[:, 2]/40 + rows[:, 3]/80) / (1/10+1/20+1/40+1/80)
    np.testing.assert_allclose([source.rate_scale(i) for i in range(12000)], expected, rtol=3e-15)
    assert source.year_universe.tolist() == list(range(2000, 2010))


def test_rate_source_uniform_law_and_serialization_preserve_declared_model():
    source = PoissonRateSource(Uniform(1, 3))
    source.initialize(12000, 983)
    values = np.array([source.rate(i) for i in range(12000)])
    assert values.min() >= 1 and values.max() <= 3
    assert values.mean() == pytest.approx(2, abs=0.025)
    assert values.var() == pytest.approx(1/3, abs=0.015)
    restored = PoissonRateSource.from_dict(source.to_dict())
    restored.initialize(12000, 983)
    np.testing.assert_array_equal(values, [restored.rate(i) for i in range(12000)])
