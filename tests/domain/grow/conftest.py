"""A small synthetic world the region tests share: a 96 km basin, a divide to its east and forty years of storms."""

from __future__ import annotations

import pytest

from stochastics.domain.grow import synthetic_env

SMALL = synthetic_env.Environment(name="small", basin_km=96.0, alike_km=200.0, strip_km=160.0, wall_km=184.0, years=40, lattice_km=16.0, coarse_km=32.0)
"""A world small enough to build in about a second."""

SEED = 3
"""A storm record in which the homogeneous world is accepted whole."""


@pytest.fixture(scope="session")
def small_world():
    """The small world's layout, basin area, soft spill and storm record."""
    lay, area, soft = synthetic_env.geometry(SMALL)
    return lay, area, soft, synthetic_env.storm_field(SMALL, lay, SEED)


YEARS = 30
"""The water years of ``tables``."""

EVENTS = 6
"""The events a year ``tables`` keeps."""


def tables(r, c, seed: int, scale=None):
    """Correlated exceedance tables at the given shifts: one storm timing for every site, GPA depths with a shared latent field."""
    import numpy as np
    from scipy.stats import norm

    from stochastics.domain.grow.exceedances import Sites

    rng = np.random.default_rng(seed)
    p = r.size
    common = rng.standard_normal((YEARS, EVENTS))
    own = rng.standard_normal((p, YEARS, EVENTS))
    probability = norm.cdf(0.8 * common[None] + 0.6 * own)
    a = np.full(p, 0.45) if scale is None else scale
    k = 0.03
    events = 2.0 * (1.0 + a[:, None, None] * (1.0 - (1.0 - probability) ** k) / k)
    month = np.broadcast_to(rng.integers(0, 12, (YEARS, EVENTS)), (p, YEARS, EVENTS)).astype(np.int8).copy()
    lnr = np.stack([-60.0 / 500.0 + 0.3 * rng.standard_normal((p, YEARS, EVENTS)),
                    -120.0 / 500.0 + 0.3 * rng.standard_normal((p, YEARS, EVENTS))], axis=1)
    return Sites(events, month, lnr, np.array([60.0, 120.0]), np.full(p, 2.0), float(EVENTS), np.arange(p), np.arange(YEARS))
