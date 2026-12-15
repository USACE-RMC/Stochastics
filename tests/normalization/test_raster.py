"""Reading a precipitation-frequency raster onto a catalog grid, and the bias-grid file guard (the geo extra)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from normalization import scenario as sc
from stochastics.geometry import Grid
from stochastics.normalization import (
    NormalizationApplicationError,
    file_sha256,
    normalize_catalog,
    read_normal_grid,
    require_bias_grid_file,
)

rasterio = pytest.importorskip("rasterio")
from rasterio.transform import from_origin  # noqa: E402


def write_raster(path: Path, values: np.ndarray, grid: Grid, nodata: float | None = None) -> Path:
    """Write a ``(rows, columns)`` array (row 0 at the bottom) as a one-band float64 GeoTIFF on ``grid``."""
    transform = from_origin(grid.origin_x, grid.origin_y + grid.rows * grid.cell_height, grid.cell_width,
                            grid.cell_height)
    with rasterio.open(path, "w", driver="GTiff", height=grid.rows, width=grid.columns, count=1, dtype="float64",
                       crs=grid.crs, transform=transform, nodata=nodata) as raster:
        raster.write(values[::-1], 1)
    return path


def test_a_raster_on_the_catalog_grid_reads_back_exactly(tmp_path: Path) -> None:
    values = sc.atlas14_values(72.0, 0.01)
    path = write_raster(tmp_path / "trinity_72hr_100yr_in.tif", values, sc.GRID)
    # GDAL's bilinear kernel on aligned cells reproduces the values to rounding only.
    bilinear = read_normal_grid(path, sc.GRID, duration_hours=72.0, annual_exceedance_probability=0.01, units="in",
                                resampling="bilinear")
    assert np.allclose(bilinear.values, values.reshape(-1), rtol=1e-12, atol=0.0)
    for method in ("average", "nearest"):
        normal = read_normal_grid(path, sc.GRID, duration_hours=72.0, annual_exceedance_probability=0.01,
                                  units="in", resampling=method)
        assert normal.values.tobytes() == np.ascontiguousarray(values).reshape(-1).tobytes(), method
        assert normal.fingerprint == sc.normal_grid(72.0, 0.01).fingerprint
    assert normal.source == "trinity_72hr_100yr_in.tif"
    assert normal.source_file_sha256 == file_sha256(path) and len(normal.source_file_sha256) == 64


def test_average_resampling_averages_the_raster_cells_under_a_coarser_cell(tmp_path: Path) -> None:
    values = sc.atlas14_values(24.0, 0.01)
    path = write_raster(tmp_path / "fine.tif", values, sc.GRID)
    coarse = Grid(sc.GRID.origin_x, sc.GRID.origin_y + 0.05, 0.1, 0.1, 2, 8, sc.GRID.crs)
    normal = read_normal_grid(path, coarse, duration_hours=24.0, annual_exceedance_probability=0.01, units="in")
    expected = values[1:5].reshape(2, 2, 8, 2).mean(axis=(1, 3)).reshape(-1)
    assert np.allclose(normal.values, expected, rtol=1e-12, atol=0.0)


def test_a_raster_that_does_not_cover_the_grid_is_refused(tmp_path: Path) -> None:
    values = np.array(sc.atlas14_values(72.0, 0.01))
    values[0, 0] = -9999.0
    path = write_raster(tmp_path / "gap.tif", values, sc.GRID, nodata=-9999.0)
    with pytest.raises(ValueError, match="positive and finite on every cell"):
        read_normal_grid(path, sc.GRID, duration_hours=72.0, annual_exceedance_probability=0.01, units="in",
                         resampling="nearest")
    with pytest.raises(ValueError, match="resampling"):
        read_normal_grid(path, sc.GRID, duration_hours=72.0, annual_exceedance_probability=0.01, units="in",
                         resampling="cubic")
    with pytest.raises(TypeError):
        read_normal_grid(path, "grid", duration_hours=72.0, annual_exceedance_probability=0.01,  # type: ignore[arg-type]
                         units="in")


def test_hec_hms_must_receive_the_file_the_catalog_was_normalized_with(tmp_path: Path) -> None:
    path = write_raster(tmp_path / "normal.tif", sc.atlas14_values(72.0, 0.01), sc.GRID)
    other = write_raster(tmp_path / "other.tif", sc.atlas14_values(24.0, 0.01), sc.GRID)
    normal = read_normal_grid(path, sc.GRID, duration_hours=72.0, annual_exceedance_probability=0.01, units="in")
    catalog = sc.make_catalog()
    theirs = normalize_catalog(catalog, normal, applied_by="hec_hms").record
    assert theirs.normal_grid_file_sha256 == file_sha256(path)
    require_bias_grid_file(theirs, path)
    with pytest.raises(NormalizationApplicationError, match="not the normal-grid file"):
        require_bias_grid_file(theirs, other)
    ours = normalize_catalog(catalog, normal, applied_by="stochastics").record
    with pytest.raises(NormalizationApplicationError, match="no bias grid"):
        require_bias_grid_file(ours, path)
    unnamed = normalize_catalog(catalog, sc.normal_grid(72.0, 0.01), applied_by="hec_hms").record
    with pytest.raises(NormalizationApplicationError, match="names no normal-grid file"):
        require_bias_grid_file(unnamed, path)
    with pytest.raises(TypeError):
        require_bias_grid_file(None, path)  # type: ignore[arg-type]
