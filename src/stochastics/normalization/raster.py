"""Read a precipitation-frequency raster (an Atlas 14 GeoTIFF or ASCII grid) onto a catalog grid.

The NOAA Atlas 14 GIS grids, and the 72-hour 100-year file the HEC-HMS runner stages beside its models,
are rasters in their own coordinate system and resolution. ``read_normal_grid`` warps one band onto the
catalog grid with ``rasterio.warp.reproject`` (GDAL) and wraps it as a ``NormalGrid``, recording the file's
SHA-256 so the file HEC-HMS receives as its bias grid can be proven to be the file the catalog was
normalized with (``require_bias_grid_file``). It needs the ``geo`` extra; the rest of
``stochastics.normalization`` does not.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from stochastics.gridded._files import sha256_file as file_sha256
from stochastics.geometry.grid import Grid
from stochastics.normalization.isopercentile import (
    IsopercentileNormalization,
    NormalGrid,
    NormalizationApplicationError,
)

__all__ = ["RESAMPLING_METHODS", "file_sha256", "read_normal_grid", "require_bias_grid_file"]

RESAMPLING_METHODS: tuple[str, ...] = ("average", "bilinear", "nearest")
"""The GDAL resampling methods ``read_normal_grid`` accepts: the area average of the source cells over each
catalog cell (the default, for a catalog grid coarser than the raster), bilinear interpolation, or the nearest
source cell."""


def read_normal_grid(path: Path | str, grid: Grid, *, duration_hours: float, annual_exceedance_probability: float | None,
                     units: str, resampling: str = "average", band: int = 1,
                     destination_crs: str | None = None, margin_cells: int = 0, statistic: str = "quantile") -> NormalGrid:
    """Warp one band of a precipitation-frequency raster onto a catalog grid, optionally widened by a margin.

    With ``margin_cells`` the raster is warped onto the catalog grid widened by that many cells on every side
    (aligned with it), so a storm moved up to that far off the catalog grid still finds the normal depths of its
    new cells (``normalize_catalog`` reads the values at the catalog's own cells).

    Parameters
    ----------
    path : path-like
        The raster, any format GDAL reads (GeoTIFF, Arc/Info ASCII grid).
    grid : stochastics.geometry.Grid
        The catalog grid to warp onto.
    duration_hours : float
        The raster's duration, in hours (recorded, not read from the file).
    annual_exceedance_probability : float or None
        The raster's annual exceedance probability (recorded); None for a grid of mean annual maxima.
    units : str
        The raster's depth units (recorded; the ratio does not depend on them).
    resampling : {"average", "bilinear", "nearest"}, default "average"
        The GDAL resampling method.
    band : int, default 1
        The band to read.
    destination_crs : str, optional
        The catalog grid's coordinate reference system as GDAL reads it; by default ``grid.crs``.
    margin_cells : int, default 0
        Cells added on every side of the catalog grid; 0 warps onto the catalog grid itself.
    statistic : {"quantile", "mean-annual-maximum"}, default "quantile"
        What the raster holds (``NormalGrid``).

    Returns
    -------
    NormalGrid
        The warped values, with the file's name as the source and its SHA-256.

    Raises
    ------
    ImportError
        If rasterio is not installed (the ``geo`` extra).
    TypeError
        If ``grid`` is not a ``Grid`` or ``margin_cells`` is not an integer.
    ValueError
        If the resampling method is not recognized, the margin is negative, or a cell receives no value (the raster does not
        cover the grid); see ``NormalGrid``.
    """
    try:
        import rasterio
        from rasterio.transform import from_origin
        from rasterio.warp import Resampling, reproject
    except ImportError as error:  # pragma: no cover - exercised only without the extra
        raise ImportError("read_normal_grid needs rasterio; install the geo extra: "
                          "pip install 'hydrostochastics[geo]'.") from error
    if not isinstance(grid, Grid):
        raise TypeError(f"grid must be a stochastics.geometry.Grid; got {type(grid).__name__}.")
    if resampling not in RESAMPLING_METHODS:
        raise ValueError(f"resampling must be one of {RESAMPLING_METHODS}; got {resampling!r}.")
    if isinstance(margin_cells, bool) or not isinstance(margin_cells, (int, np.integer)):
        raise TypeError(f"margin_cells must be an integer; got {margin_cells!r}.")
    margin = int(margin_cells)
    if margin < 0:
        raise ValueError(f"margin_cells must not be negative; got {margin}.")
    if margin:
        grid = Grid(grid.origin_x - margin * grid.cell_width, grid.origin_y - margin * grid.cell_height,
                    grid.cell_width, grid.cell_height, grid.rows + 2 * margin, grid.columns + 2 * margin, grid.crs)
    source_path = Path(path)
    # GDAL rows run from the top; the catalog grid's row 0 is the bottom row.
    top = grid.origin_y + grid.rows * grid.cell_height
    transform = from_origin(grid.origin_x, top, grid.cell_width, grid.cell_height)
    warped = np.full(grid.shape, np.nan, dtype=np.float64)
    with rasterio.open(source_path) as source:
        reproject(source=rasterio.band(source, band), destination=warped, src_nodata=source.nodata,
                  dst_transform=transform, dst_crs=destination_crs if destination_crs is not None else grid.crs,
                  dst_nodata=np.nan, resampling=getattr(Resampling, resampling))
    return NormalGrid(grid, warped[::-1], duration_hours, annual_exceedance_probability, units,
                      source=source_path.name, source_file_sha256=file_sha256(source_path), statistic=statistic)


def require_bias_grid_file(record: IsopercentileNormalization, path: Path | str) -> None:
    """Refuse a bias-grid file for HEC-HMS that is not the file the catalog was normalized with.

    Parameters
    ----------
    record : IsopercentileNormalization
        The normalization record, with ``applied_by="hec_hms"``.
    path : path-like
        The file staged for HEC-HMS (for example the runner's ``normalization-file``).

    Raises
    ------
    TypeError
        If ``record`` is not a record.
    NormalizationApplicationError
        If this package applies the ratio for this record, the record names no file, or the file's SHA-256
        differs from the record's.
    """
    if not isinstance(record, IsopercentileNormalization):
        raise TypeError(f"record must be an IsopercentileNormalization; got {type(record).__name__}.")
    if record.applied_by != "hec_hms":
        raise NormalizationApplicationError(
            "This package applies the ratio for this record; HEC-HMS must receive no bias grid.")
    if not record.normal_grid_file_sha256:
        raise NormalizationApplicationError("The record names no normal-grid file; read the grid with "
                                            "read_normal_grid so the file HEC-HMS receives can be checked.")
    if file_sha256(path) != record.normal_grid_file_sha256:
        raise NormalizationApplicationError(f"{Path(path).name} is not the normal-grid file the catalog was "
                                            "normalized with; HEC-HMS would apply another ratio.")
