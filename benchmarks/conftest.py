"""Synthetic fixtures for the hot-kernel micro-benchmarks.

Every fixture is built from a fixed NumPy seed, so two runs time the same work. The world is
small enough for a CI runner (a few seconds per kernel) and large enough that each kernel's
inner loop, not Python call overhead, dominates: a 64 by 64 domain, a concave watershed of
about two hundred cells, and twenty 72-step storms on 40 by 40 footprints.
"""

from __future__ import annotations

import math
from datetime import datetime, timedelta

import numpy as np
import pytest

from stochastics.catalog import CatalogStorm, StormCatalog
from stochastics.geometry import CellWeightMask, Grid, valid_placements
from stochastics.geometry.polygon import Polygon, Ring
from stochastics.geometry.rasterize import rasterize
from stochastics.transposition.depth_table import TranspositionDepthTable
from stochastics.transposition.kernels import ResponseKernels

ROWS = COLUMNS = 64
STORMS = 20
STEPS = 72
FOOTPRINT = 40


def star_polygon(cx: float, cy: float, radius: float, points: int) -> Polygon:
    """A star-shaped (concave) ring with ``2 * points`` vertices, counter-clockwise."""
    angles = np.linspace(0.0, 2.0 * math.pi, 2 * points, endpoint=False)
    radii = np.where(np.arange(2 * points) % 2 == 0, radius, 0.55 * radius)
    return Polygon([Ring((cx + radii * np.cos(angles)).tolist(), (cy + radii * np.sin(angles)).tolist())])


@pytest.fixture(scope="session")
def grid() -> Grid:
    """The benchmark grid (unit cells)."""
    return Grid(0.0, 0.0, 1.0, 1.0, rows=ROWS, columns=COLUMNS, crs="BENCH")


@pytest.fixture(scope="session")
def watershed_polygon() -> Polygon:
    """A 256-vertex star of radius 9 cells near the domain center."""
    return star_polygon(31.3, 30.7, 9.0, 128)


@pytest.fixture(scope="session")
def domain_polygon() -> Polygon:
    """A 2,000-vertex star covering most of the grid."""
    return star_polygon(32.0, 32.0, 30.0, 1000)


@pytest.fixture(scope="session")
def world(grid, watershed_polygon, domain_polygon):
    """The catalog, masks and placement region of the benchmark world."""
    rng = np.random.default_rng(20261017)
    storms = []
    for j in range(STORMS):
        block = rng.gamma(0.6, 2.0, size=(STEPS, FOOTPRINT, FOOTPRINT)).astype(np.float32)
        block[rng.random(block.shape) < 0.3] = 0.0
        row = int(rng.integers(0, ROWS - FOOTPRINT + 1))
        column = int(rng.integers(0, COLUMNS - FOOTPRINT + 1))
        storms.append(CatalogStorm(block, row, column, 1.0, datetime(1980, 1, 1) + timedelta(days=30 * j),
                                   row + 20, column + 20, float(block.sum(axis=0).mean()), 40.0))
    catalog = StormCatalog(grid, storms, 40.0, float(STEPS), 24.0)
    watershed = rasterize(watershed_polygon, grid)
    domain = rasterize(domain_polygon, grid)
    region = valid_placements(watershed, domain)
    return catalog, watershed, domain, region


@pytest.fixture(scope="session")
def kernels(world) -> ResponseKernels:
    """Prepared response kernels over the world."""
    catalog, watershed, _, region = world
    return ResponseKernels(catalog, watershed, region).prepare()


@pytest.fixture(scope="session")
def whole_table(kernels) -> TranspositionDepthTable:
    """The whole-block depth table."""
    return TranspositionDepthTable.create(kernels, None)


@pytest.fixture(scope="session")
def peak_table(kernels) -> TranspositionDepthTable:
    """The 24-hour peak-duration depth table."""
    return TranspositionDepthTable.create(kernels, 24.0)


@pytest.fixture(scope="session")
def mask_pair(grid):
    """A dense watershed and domain mask pair for the placement benchmark."""
    rng = np.random.default_rng(7)
    domain_cells = np.arange(ROWS * COLUMNS, dtype=np.int64)
    domain_weights = np.where(rng.random(domain_cells.size) < 0.995, 1.0, 0.3)
    domain = CellWeightMask(grid, domain_cells, domain_weights, float(domain_weights.sum()))
    rows, cols = np.meshgrid(np.arange(20, 34), np.arange(18, 36), indexing="ij")
    cells = (rows * COLUMNS + cols).ravel().astype(np.int64)
    weights = np.full(cells.size, 0.4)
    return CellWeightMask(grid, cells, weights, float(weights.sum())), domain
