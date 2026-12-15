"""A small synthetic storm catalog for the parametric storm-transposition tests.

One row of twelve unit cells; the watershed is the first two cells, each its own sub-basin, and every column shift
that keeps the watershed in the row is a valid placement (eleven per storm). Each storm is four hourly steps of
gamma-distributed cell depths times a Pareto storm severity, dated uniformly over the record, so the pooled
(storm, placement) depths have a heavy upper tail. The ``pythonpath`` setting of the pytest configuration puts this
directory on the import path.
"""

from __future__ import annotations

from datetime import datetime, timedelta

import numpy as np

from stochastics.catalog import CatalogStorm, StormCatalog
from stochastics.geometry import CellWeightMask, Grid, valid_placements
from stochastics.transposition.kernels import ResponseKernels

__all__ = ["CRITICAL_DURATION_HOURS", "parametric_kernels", "rebind"]

CRITICAL_DURATION_HOURS = 2.0
"""The critical duration the parametric tests read the catalog at."""


def parametric_kernels(storms: int = 60, record_years: float = 30.0, seed: int = 3) -> ResponseKernels:
    """Return prepared kernels of the synthetic catalog (declared rate ``storms / record_years``).

    Parameters
    ----------
    storms : int, default 60
        The catalog's storm count.
    record_years : float, default 30
        The record length.
    seed : int, default 3
        The generator seed of the storm fields and dates.

    Returns
    -------
    stochastics.transposition.kernels.ResponseKernels
        The kernels with two sub-basin masks.
    """
    width, steps = 12, 4
    rng = np.random.default_rng(seed)
    grid = Grid(0.0, 0.0, 1.0, 1.0, rows=1, columns=width, crs="TEST")
    out = []
    for _ in range(storms):
        field = rng.gamma(2.0, 1.0, size=(steps, 1, width)) * rng.pareto(4.0) * 0.5
        date = datetime(1990, 1, 1) + timedelta(days=int(rng.integers(0, int(record_years * 365))))
        out.append(CatalogStorm(field.astype(np.float32), 0, 0, 1.0, date, 0, 0, float(field.sum(0).max()),
                                record_years))
    catalog = StormCatalog(grid, out, record_years, 2.0, 1.0)
    basin = CellWeightMask(grid, [0, 1], [1.0, 1.0], 2.0)
    sub_basins = [CellWeightMask(grid, [0], [1.0], 1.0), CellWeightMask(grid, [1], [1.0], 1.0)]
    domain = CellWeightMask(grid, list(range(width)), [1.0] * width, float(width))
    return ResponseKernels(catalog, basin, valid_placements(basin, domain), sub_basins).prepare()


def rebind(kernels: ResponseKernels, catalog: StormCatalog) -> ResponseKernels:
    """Return the same watershed, placements and sub-basins prepared on another catalog instance.

    Parameters
    ----------
    kernels : stochastics.transposition.kernels.ResponseKernels
        The kernels to copy the geometry from.
    catalog : stochastics.catalog.StormCatalog
        The catalog to bind (for example a re-rated copy of the kernels' catalog).

    Returns
    -------
    stochastics.transposition.kernels.ResponseKernels
        Prepared kernels bound to ``catalog``.
    """
    return ResponseKernels(catalog, kernels.watershed, kernels.placement_region, kernels.sub_basin_masks).prepare()
