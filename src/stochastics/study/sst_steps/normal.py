"""The Atlas 14 normal grid of a catalog, from the NOAA Atlas 14 CONUS file.

NOAA Atlas 14 (``NOAA_Atlas_14_CONUS.nc``, HDSC) is read at the recipe's critical duration and Atlas 14 return period (``pf_072_hr`` at ARI
100 years by default), cut to the catalog's region and written as a GeoTIFF, then warped onto the catalog grid (average resampling). Cells
with no Atlas 14 value take the nearest valid value. A data-valid cell without one is recorded in the grid's ``gaps``, so the recipe's
default falls back to an AORC grid (``common.normal_covers``). A duration or a return period the file does not hold is refused, naming
the ones it does.

Writes ``atlas14-<years>.npz`` (``values``, ``gaps``) and the GeoTIFF in the study's normal grids, and the grid's record ``normal_grid.json``.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from stochastics.study.sst import normal_aep
from stochastics.study.sst_steps.common import NO_PROGRESS
from stochastics.study.sst_study import SstStudy

__all__ = ["ARI_YEARS", "DURATION_HOURS", "GEOTIFF_NAME", "VARIABLE", "atlas14_variable", "catalog_cut", "catalog_grid", "phase_grid"]

SCRIPT = "stochastics.study.sst_steps.normal"

VARIABLE, ARI_YEARS, DURATION_HOURS = "pf_072_hr", 100.0, 72.0
"""The default normal grid: 72-hour depth at the 100-year average recurrence interval (partial duration)."""

AEP_RECORDED = normal_aep("atlas14-100")
"""The AEP the record carries for ARI 100 years (the partial-duration ARI read as the 1-percent depth)."""

GEOTIFF_NAME = "atlas14_pf_072h_100yr.tif"
"""The cut of the CONUS grid at the defaults."""


def atlas14_variable(hours: float) -> str:
    """Return the CONUS file's variable of a duration.

    Parameters
    ----------
    hours : float
        The duration, hours.

    Returns
    -------
    str
        ``pf_<hours>_hr`` with three digits.
    """
    return f"pf_{round(hours):03d}_hr"

CUT_MARGIN_DEGREES = 1.0
"""The margin of the cut around the catalog grid, so the warp's edge cells have whole source cells."""

CELL_DEGREES = 1.0 / 120.0
"""The Atlas 14 grid spacing."""


def catalog_grid(study: SstStudy):
    """Return the catalog's grid as a Stochastics ``Grid``, with the data-valid mask.

    Parameters
    ----------
    study : SstStudy
        The study.

    Returns
    -------
    tuple
        The ``stochastics.geometry.grid.Grid`` and the data-valid mask (rows x columns).
    """
    from stochastics.study.sst_steps.measure import catalog_grid

    return catalog_grid(study)


def catalog_cut(grid) -> tuple[float, float, float, float]:
    """Return the latitude and longitude cut that covers a grid, with ``CUT_MARGIN_DEGREES``.

    Parameters
    ----------
    grid : stochastics.geometry.grid.Grid
        The grid.

    Returns
    -------
    tuple of float
        South, north, west and east, degrees.
    """
    from rasterio.warp import transform

    x = grid.origin_x + np.linspace(0.0, grid.columns, 33) * grid.cell_width
    y = grid.origin_y + np.linspace(0.0, grid.rows, 33) * grid.cell_height
    edge_x = np.concatenate([x, x, np.full(33, x[0]), np.full(33, x[-1])])
    edge_y = np.concatenate([np.full(33, y[0]), np.full(33, y[-1]), y, y])
    lon, lat = transform(grid.crs, "EPSG:4326", edge_x.tolist(), edge_y.tolist())
    return (float(np.floor(min(lat) - CUT_MARGIN_DEGREES)), float(np.ceil(max(lat) + CUT_MARGIN_DEGREES)),
            float(np.floor(min(lon) - CUT_MARGIN_DEGREES)), float(np.ceil(max(lon) + CUT_MARGIN_DEGREES)))


def phase_grid(study: SstStudy, progress=NO_PROGRESS, cut: tuple[float, float, float, float] | None = None, record_dir: Path | None = None) -> np.ndarray:
    """Cut the Atlas 14 band to a GeoTIFF, warp it onto the catalog grid, fill the gaps and write the normal grid.

    Parameters
    ----------
    study : SstStudy
        The study; ``study.atlas14_sha256``, when set, must match the file.
    progress : Progress, optional
        Counts the stages.
    cut : tuple of float, optional
        South, north, west and east of the cut. Default the study's, or the catalog grid's bounds with a margin. The warp reads the cut's
        extent, so two cuts differ in the fourth decimal of an inch.
    record_dir : pathlib.Path, optional
        The folder of ``normal_grid.json``. Default the study's tables.

    Returns
    -------
    numpy.ndarray
        The grid.

    Raises
    ------
    RuntimeError
        If the Atlas 14 file is not the study's.
    ValueError
        If the file holds no grid at the critical duration or the Atlas 14 return period.
    """
    import netCDF4
    import rasterio
    from rasterio.transform import from_origin
    from rasterio.warp import Resampling, reproject
    from scipy import ndimage
    from stochastics.normalization import NormalGrid
    from pynumerics.identity import file_sha256

    hours, ari = study.recipe.critical_duration_hours, study.recipe.normal_grid.atlas14_return_period
    name = study.recipe.normal_grid.preferred
    digest = file_sha256(study.atlas14)
    if study.atlas14_sha256 is not None and digest != study.atlas14_sha256:
        raise RuntimeError(f"{study.atlas14} has SHA-256 {digest}, not the study's {study.atlas14_sha256}.")
    grid, valid = catalog_grid(study)
    cut = cut or study.atlas14_cut or catalog_cut(grid)
    with netCDF4.Dataset(study.atlas14) as data:
        durations = sorted(int(v[3:6]) for v in data.variables if v.startswith("pf_") and v.endswith("_hr"))
        if hours != round(hours) or atlas14_variable(hours) not in data.variables:
            raise ValueError(f"{study.atlas14.name} holds Atlas 14 depths at {', '.join(map(str, durations))} hours; it cannot supply a "
                             f"critical duration of {hours:g} hours. Choose one of those durations, or normal_grid aorc-mean.")
        aris = [float(v) for v in np.asarray(data["ari"][:], float)]
        if ari not in aris:
            raise ValueError(f"{study.atlas14.name} holds Atlas 14 return periods of {', '.join(f'{v:g}' for v in aris)} years; it cannot supply "
                             f"normal_grid.return_period {ari:g}.")
        lat, lon = np.asarray(data["lat"][:], float), np.asarray(data["lon"][:], float)
        i0, i1 = np.searchsorted(lat, cut[0]), np.searchsorted(lat, cut[1])
        j0, j1 = np.searchsorted(lon, cut[2]), np.searchsorted(lon, cut[3])
        band = aris.index(ari)
        values = np.ma.filled(data[atlas14_variable(hours)][i0:i1, j0:j1, band].astype(float), np.nan)[::-1]
    progress.count(1, 3)
    transform = from_origin(lon[j0] - CELL_DEGREES / 2, lat[i1 - 1] + CELL_DEGREES / 2, CELL_DEGREES, CELL_DEGREES)
    study.normals.mkdir(parents=True, exist_ok=True)
    geotiff = study.normals / f"atlas14_pf_{round(hours):03d}h_{ari:g}yr.tif"
    with rasterio.open(geotiff, "w", driver="GTiff", height=values.shape[0], width=values.shape[1], count=1,
                       dtype="float64", crs="EPSG:4326", transform=transform, nodata=np.nan) as target:
        target.write(values, 1)
    warped = np.full((grid.rows, grid.columns), np.nan)
    with rasterio.open(geotiff) as source:
        reproject(source=rasterio.band(source, 1), destination=warped, src_nodata=source.nodata,
                  dst_transform=from_origin(grid.origin_x, grid.origin_y + grid.rows * grid.cell_height,
                                            grid.cell_width, grid.cell_height),
                  dst_crs=grid.crs, dst_nodata=np.nan, resampling=Resampling.average)
    progress.count(2, 3)
    warped = warped[::-1]  # GDAL rows run from the top; the catalog's row 0 is the bottom row
    gaps = ~np.isfinite(warped)
    nearest = ndimage.distance_transform_edt(gaps, return_distances=False, return_indices=True)
    filled = warped[tuple(nearest)]
    recorded = normal_aep(name)
    normal = NormalGrid(grid, filled, float(hours), recorded, "in", source=geotiff.name, source_file_sha256=file_sha256(geotiff))
    np.savez(study.normals / f"{name}.npz", values=filled, gaps=gaps)
    inside = filled[valid]
    document = {"generator": SCRIPT, "source": study.atlas14.name, "source_sha256": digest,
                "variable": atlas14_variable(hours), "ari_years": ari, "duration_hours": float(hours),
                "annual_exceedance_probability_recorded": recorded, "units": "in",
                "geotiff": geotiff.name, "geotiff_sha256": file_sha256(geotiff), "cut_lat_lon": list(cut),
                "resampling": "average", "catalog_grid": [grid.origin_x, grid.origin_y, grid.cell_width,
                                                          grid.cell_height, grid.rows, grid.columns, grid.crs],
                "gap_cells": int(gaps.sum()), "gap_cells_data_valid": int((gaps & valid).sum()), "gap_fill": "nearest valid cell",
                "fingerprint": normal.fingerprint, "data_valid_min_in": float(inside.min()),
                "data_valid_max_in": float(inside.max()), "data_valid_median_in": float(np.median(inside))}
    record = (record_dir or study.tables) / "normal_grid.json"
    record.parent.mkdir(parents=True, exist_ok=True)
    record.write_bytes((json.dumps(document, indent=1, sort_keys=True, default=str) + "\n").encode("utf-8"))
    progress.count(3, 3)
    return filled
