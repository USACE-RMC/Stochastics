"""The isopercentile test scenario: a catalog on the Blakely Atlas 14 lattice and its normal grids.

The grid is a fully covered 5 x 16 block of the 0.05-degree lattice behind the recorded Blakely Atlas 14
fixtures (``tests/frequency/fixtures/atlas14/blakely``): cell (r, c) is centred on latitude
``34.475 + 0.05 r`` and longitude ``-94.225 + 0.05 c``, so its normal-grid value is the recorded Atlas 14
mean depth of that point, replayed offline. The six storms are smooth bumps (float32, inches, three 24-hour
steps) with full and clipped footprints and unequal exposure years; the watershed is a 2 x 3 block of unit
weights and the domain the full grid.
"""

from __future__ import annotations

import math
from datetime import datetime
from functools import lru_cache
from pathlib import Path

import numpy as np

from stochastics.catalog.catalog import StormCatalog
from stochastics.catalog.storm import CatalogStorm
from stochastics.frequency.atlas14 import fetch_point_table
from stochastics.geometry import CellWeightMask, Grid, valid_placements
from stochastics.normalization import NormalGrid
from stochastics.transposition.kernels import ResponseKernels

ATLAS14_CACHE = Path(__file__).resolve().parents[1] / "frequency" / "fixtures" / "atlas14" / "blakely"
"""The recorded Blakely Atlas 14 point fixtures (offline replay)."""

GRID = Grid(-94.25, 34.45, 0.05, 0.05, 5, 16, "EPSG:4326")
"""The 5 x 16 lattice block, row 0 at latitude 34.475."""

MATRIX: tuple[tuple[float, float], ...] = ((24.0, 0.01), (72.0, 0.01), (72.0, 0.1), (72.0, 0.5))
"""The (duration hours, AEP) cases of the test matrix; (72, 0.01) is the HEC-HMS runner's 72-hour 100-year grid."""

STORMS: tuple[tuple[int, int, int, int, float, float, float, float, float], ...] = (
    # (footprint row, footprint column, rows, columns, centre row, centre column, peak, exposure years, source depth)
    (0, 0, 5, 16, 2.0, 3.0, 4.0, 40.0, 7.5),
    (0, 3, 5, 10, 3.5, 8.0, 3.2, 40.0, 6.1),
    (0, 0, 5, 16, 1.0, 12.5, 5.1, 25.0, 9.8),
    (1, 0, 4, 16, 2.5, 7.0, 2.6, 40.0, 4.9),
    (0, 0, 5, 16, 3.0, 14.0, 6.3, 12.0, 11.7),
    (0, 5, 4, 11, 1.5, 10.0, 3.8, 40.0, 6.6),
)
"""The storms; the block is ``peak * share_t * exp(-d^2 / 8) + 0.05`` over the footprint, in inches."""

STEP_SHARES = (0.25, 0.5, 0.25)
"""The share of each 24-hour step."""


def lattice_point(row: int, column: int) -> tuple[float, float]:
    """Return the (latitude, longitude) of a grid cell centre, at the fixtures' four decimals."""
    return (round(34.475 + 0.05 * row, 4), round(-94.225 + 0.05 * column, 4))


@lru_cache(maxsize=None)
def atlas14_values(duration_hours: float, aep: float) -> np.ndarray:
    """Return the ``(rows, columns)`` Atlas 14 mean depths of one (duration, AEP), replayed offline."""
    values = np.empty(GRID.shape, dtype=np.float64)
    for row in range(GRID.rows):
        for column in range(GRID.columns):
            latitude, longitude = lattice_point(row, column)
            table = fetch_point_table(latitude, longitude, cache_dir=ATLAS14_CACHE, offline=True)
            d = next(i for i, hours in enumerate(table.durations_hours) if hours == duration_hours)
            p = next(i for i, value in enumerate(table.aeps) if math.isclose(value, aep, rel_tol=1e-12))
            values[row, column] = table.mean[d][p]
    values.flags.writeable = False
    return values


def normal_grid(duration_hours: float, aep: float) -> NormalGrid:
    """Return the Atlas 14 normal grid of one (duration, AEP) on the scenario grid."""
    return NormalGrid(GRID, atlas14_values(duration_hours, aep), duration_hours, aep, "in",
                      source=f"NOAA Atlas 14 Volume 9 points, {duration_hours:g} h, AEP {aep:g}")


def storm_block(footprint_rows: int, footprint_columns: int, footprint_row: int, footprint_column: int,
                centre_row: float, centre_column: float, peak: float) -> np.ndarray:
    """Return one storm's float32 block over its footprint."""
    rows = np.arange(footprint_row, footprint_row + footprint_rows, dtype=np.float64)[:, None]
    columns = np.arange(footprint_column, footprint_column + footprint_columns, dtype=np.float64)[None, :]
    bump = np.exp(-((rows - centre_row) ** 2 + (columns - centre_column) ** 2) / 8.0)
    return np.stack([peak * share * bump + 0.05 for share in STEP_SHARES]).astype(np.float32)


def make_catalog() -> StormCatalog:
    """Return the six-storm record-count catalog (40 years, 72-hour storms)."""
    storms = []
    for i, (row, column, rows, columns, centre_row, centre_column, peak, years, depth) in enumerate(STORMS):
        block = storm_block(rows, columns, row, column, centre_row, centre_column, peak)
        storms.append(CatalogStorm(block, row, column, 24.0, datetime(1980 + 7 * i, 5 + i, 3), 2, 7, depth, years))
    return StormCatalog(GRID, storms, 40.0, 72.0, 24.0)


def make_watershed() -> CellWeightMask:
    """Return the 2 x 3 unit-weight watershed (rows 2-3, columns 7-9)."""
    cells = [GRID.flat_index(row, column) for row in (2, 3) for column in (7, 8, 9)]
    return CellWeightMask(GRID, cells, [1.0] * len(cells), float(len(cells)))


def make_domain() -> CellWeightMask:
    """Return the full-grid unit-weight domain."""
    return CellWeightMask(GRID, list(range(GRID.cell_count)), [1.0] * GRID.cell_count, float(GRID.cell_count))


def make_kernels(catalog: StormCatalog) -> ResponseKernels:
    """Return prepared kernels over the watershed and the full-grid domain."""
    watershed = make_watershed()
    return ResponseKernels(catalog, watershed, valid_placements(watershed, make_domain())).prepare()
