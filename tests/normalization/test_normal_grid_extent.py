"""A normal grid wider than the catalog grid: moved storm cells are refused only when they leave the normal grid."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

import numpy as np
import pytest

from normalization import scenario as sc
from stochastics.gridded.conventions import SCALE_FACTOR
from stochastics.gridded.mirror.extract import ExtractedStorm
from stochastics.catalog.catalog import StormCatalog
from stochastics.catalog.storm import CatalogStorm
from stochastics.exports.dss import grids_from_extracted_storm
from stochastics.geometry import Grid
from stochastics.normalization import (
    NormalGrid,
    isopercentile_ratio,
    normalize_catalog,
    normalized_shg_grids,
    normalized_storm_block,
)

ROW0, COLUMN0, ROWS, COLUMNS = 1, 2, 3, 12
"""The catalog grid is rows 1-3 and columns 2-13 of the 5 x 16 scenario lattice the normal grid covers."""

CATALOG_GRID = Grid(sc.GRID.origin_x + COLUMN0 * sc.GRID.cell_width, sc.GRID.origin_y + ROW0 * sc.GRID.cell_height,
                    sc.GRID.cell_width, sc.GRID.cell_height, ROWS, COLUMNS, sc.GRID.crs)
"""The catalog grid: its origin lies two columns and one row from the normal grid's, to floating-point rounding."""


def wide_normal() -> NormalGrid:
    """The Atlas 14 72-hour 1-percent normal grid on the whole 5 x 16 lattice."""
    return sc.normal_grid(72.0, 0.01)


def window_normal() -> NormalGrid:
    """The same values on the catalog grid alone."""
    values = sc.atlas14_values(72.0, 0.01)[ROW0:ROW0 + ROWS, COLUMN0:COLUMN0 + COLUMNS]
    return NormalGrid(CATALOG_GRID, values, 72.0, 0.01, "in", source=wide_normal().source)


def make_catalog(grid: Grid = CATALOG_GRID) -> StormCatalog:
    """Two storms covering the whole catalog grid (the catalog grid is their covering grid)."""
    storms = []
    for i in range(2):
        block = sc.storm_block(ROWS, COLUMNS, 0, 0, 1.0 + i, 4.0 + 5 * i, 3.0 + i)
        storms.append(CatalogStorm(block, 0, 0, 24.0, datetime(1990 + i, 6, 1), 1, 5, 5.0, 40.0))
    return StormCatalog(grid, storms, 40.0, 72.0, 24.0)


def bits(values: np.ndarray) -> np.ndarray:
    """Binary64 bit patterns."""
    return np.ascontiguousarray(values, dtype=np.float64).view(np.uint64)


def test_the_catalog_is_normalized_by_the_values_at_its_own_cells() -> None:
    catalog = make_catalog()
    wide = normalize_catalog(catalog, wide_normal(), applied_by="stochastics")
    window = normalize_catalog(catalog, window_normal(), applied_by="stochastics")
    assert wide.catalog.content_fingerprint == window.catalog.content_fingerprint
    assert wide.record.normal_grid_fingerprint == wide_normal().fingerprint
    assert wide.record.to_dict() | {"normal_grid_fingerprint": ""} == window.record.to_dict() | {
        "normal_grid_fingerprint": ""}


def test_moves_inside_the_catalog_grid_are_unchanged_bit_for_bit() -> None:
    catalog = make_catalog()
    wide = normalize_catalog(catalog, wide_normal(), applied_by="stochastics").record
    window = normalize_catalog(catalog, window_normal(), applied_by="stochastics").record
    for move in ((0, 0), (0, 1), (-1, 0), (0, -3)):
        for j in range(2):
            expected = normalized_storm_block(catalog, j, move, window_normal(), window, outside_grid="unit_ratio")
            actual = normalized_storm_block(catalog, j, move, wide_normal(), wide, outside_grid="unit_ratio")
            # Cells kept on the catalog grid get the same ratio; cells moved off it now get theirs instead of 1.
            rows = np.arange(ROWS)[:, None] + move[0]
            columns = np.arange(COLUMNS)[None, :] + move[1]
            kept = (rows >= 0) & (rows < ROWS) & (columns >= 0) & (columns < COLUMNS)
            assert np.array_equal(bits(actual[:, kept]), bits(expected[:, kept]))


def test_cells_moved_off_the_catalog_grid_take_the_ratio_of_the_normal_grid() -> None:
    catalog = make_catalog()
    normal = wide_normal()
    record = normalize_catalog(catalog, normal, applied_by="stochastics").record
    with pytest.raises(ValueError, match="move outside the grid"):
        normalized_storm_block(catalog, 0, (1, 0), window_normal(),
                               normalize_catalog(catalog, window_normal(), applied_by="stochastics").record)
    for move in ((1, 2), (-1, -2), (0, 1)):
        block = normalized_storm_block(catalog, 0, move, normal, record)
        rows = np.arange(ROWS)[:, None] + ROW0
        columns = np.arange(COLUMNS)[None, :] + COLUMN0
        source = rows * sc.GRID.columns + columns
        destination = (rows + move[0]) * sc.GRID.columns + columns + move[1]
        ratio = isopercentile_ratio(normal, destination, source)
        assert np.array_equal(bits(block), bits(catalog.storms[0].block.astype(np.float64) * ratio[None, :, :]))


def test_only_cells_leaving_the_normal_grid_are_refused_or_left_unscaled() -> None:
    catalog = make_catalog()
    normal = wide_normal()
    record = normalize_catalog(catalog, normal, applied_by="stochastics").record
    with pytest.raises(ValueError, match=r"^12 cells of catalog storm 0 move outside the grid"):
        normalized_storm_block(catalog, 0, (2, 0), normal, record)
    unit = normalized_storm_block(catalog, 0, (2, 0), normal, record, outside_grid="unit_ratio")
    raw = catalog.storms[0].block.astype(np.float64)
    assert np.array_equal(bits(unit[:, -1, :]), bits(raw[:, -1, :]))
    assert not np.array_equal(unit[:, :-1, :], raw[:, :-1, :])


def test_misaligned_or_short_normal_grids_are_refused() -> None:
    catalog = make_catalog()
    values = sc.atlas14_values(72.0, 0.01)
    half = Grid(sc.GRID.origin_x + 0.025, sc.GRID.origin_y, 0.05, 0.05, 5, 16, sc.GRID.crs)
    with pytest.raises(ValueError, match="whole number of cells"):
        normalize_catalog(catalog, NormalGrid(half, values, 72.0, 0.01, "in"), applied_by="stochastics")
    coarse = Grid(sc.GRID.origin_x, sc.GRID.origin_y, 0.1, 0.05, 5, 16, sc.GRID.crs)
    with pytest.raises(ValueError, match="catalog's grid"):
        normalize_catalog(catalog, NormalGrid(coarse, values, 72.0, 0.01, "in"), applied_by="stochastics")
    short = Grid(sc.GRID.origin_x + 0.2, sc.GRID.origin_y, 0.05, 0.05, 5, 12, sc.GRID.crs)
    with pytest.raises(ValueError, match="must cover"):
        normalize_catalog(catalog, NormalGrid(short, values[:, :12], 72.0, 0.01, "in"), applied_by="stochastics")


def test_shg_grids_moved_off_the_catalog_grid_equal_the_storm_block() -> None:
    catalog_grid = Grid(-48 * 4000.0, 401 * 4000.0, 4000.0, 4000.0, ROWS, COLUMNS, "EPSG:5070")
    normal_grid = Grid(-50 * 4000.0, 400 * 4000.0, 4000.0, 4000.0, 5, 16, "EPSG:5070")
    normal = NormalGrid(normal_grid, sc.atlas14_values(72.0, 0.01), 72.0, 0.01, "in")
    counts = (np.arange(2 * ROWS * COLUMNS).reshape(2, ROWS, COLUMNS) * 41) % 211
    storm = CatalogStorm((counts * SCALE_FACTOR).astype(np.float32), 0, 0, 1.0, datetime(2001, 6, 1), 0, 0, 1.0, 40.0)
    catalog = StormCatalog(catalog_grid, [storm], 40.0, 2.0, 24.0)
    record = normalize_catalog(catalog, normal, applied_by="stochastics").record
    extracted = ExtractedStorm(start=np.datetime64(storm.storm_date, "s"), depths=storm.block, lower_left_x=-48,
                               lower_left_y=401, observed=np.ones((ROWS, COLUMNS), dtype=bool), fill_cells=0,
                               depth_unit="mm")
    grids = grids_from_extracted_storm(extracted)
    for move in ((1, 2), (-1, -2), (0, 0)):
        scaled = normalized_shg_grids(grids, catalog, 0, move, normal, record)
        block = normalized_storm_block(catalog, 0, move, normal, record)
        assert np.array_equal(bits(scaled.values), bits(block))


def test_a_raster_read_with_a_margin_covers_the_moved_cells(tmp_path: Path) -> None:
    pytest.importorskip("rasterio")
    from normalization.test_raster import write_raster
    from stochastics.normalization import read_normal_grid

    path = write_raster(tmp_path / "normal.tif", sc.atlas14_values(72.0, 0.01), sc.GRID)
    normal = read_normal_grid(path, CATALOG_GRID, duration_hours=72.0, annual_exceedance_probability=0.01, units="in",
                              margin_cells=1)
    assert normal.grid.shape == (ROWS + 2, COLUMNS + 2)
    expected = sc.atlas14_values(72.0, 0.01)[ROW0 - 1:ROW0 + ROWS + 1, COLUMN0 - 1:COLUMN0 + COLUMNS + 1]
    assert np.array_equal(normal.values, expected.reshape(-1))
    catalog = make_catalog()
    record = normalize_catalog(catalog, normal, applied_by="stochastics").record
    block = normalized_storm_block(catalog, 1, (1, -1), normal, record)
    reference = normalized_storm_block(catalog, 1, (1, -1), wide_normal(),
                                       normalize_catalog(catalog, wide_normal(), applied_by="stochastics").record)
    assert np.array_equal(bits(block), bits(reference))
    same = read_normal_grid(path, CATALOG_GRID, duration_hours=72.0, annual_exceedance_probability=0.01, units="in")
    assert same.grid == CATALOG_GRID
    with pytest.raises(ValueError, match="margin_cells"):
        read_normal_grid(path, CATALOG_GRID, duration_hours=72.0, annual_exceedance_probability=0.01, units="in",
                         margin_cells=-1)
    with pytest.raises(TypeError, match="margin_cells"):
        read_normal_grid(path, CATALOG_GRID, duration_hours=72.0, annual_exceedance_probability=0.01, units="in",
                         margin_cells=1.0)  # type: ignore[arg-type]
