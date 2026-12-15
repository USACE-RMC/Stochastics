"""The normal grid GROW reads its level on: the AORC mean by cell, NOAA Atlas 14 warped to the search grid, and the ratio
of the basin's footprint mean to each placement's, with the study's rule for which grid is read."""

from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("stochastics")

from stochastics.geometry.grid import Grid
from stochastics.geometry.mask import CellWeightMask
from stochastics.domain.grow import layout as layout_mod

from stochastics.study.sst_steps import grow_domain
from stochastics.study.sst_steps.day_cube import COUNT_TO_IN, FIRST_DAY

CELL = 4000.0


def _layout(rows: int = 12, columns: int = 16, wall_from: int = 13):
    """Return a layout of a 2 by 2 cell basin whose barrier leaves the columns from ``wall_from`` outside."""
    grid = Grid(0.0, 0.0, CELL, CELL, rows, columns, "EPSG:5070")
    cells = [grid.flat_index(5 + r, 4 + c) for r in range(2) for c in range(2)]
    mask = CellWeightMask(grid, cells, np.ones(len(cells)), len(cells) * grid.cell_area)
    outside = np.zeros((rows, columns))
    outside[:, wall_from:] = 1.0
    return layout_mod.layout(mask, outside, np.ones((rows, columns), dtype=bool))


def test_the_cell_mean_is_the_largest_three_day_total_of_each_water_year_averaged_over_the_years(tmp_path):
    # Arrange: three water years of day totals on a 2 by 3 grid, one cell without data.
    first = np.datetime64(FIRST_DAY, "D")
    days = int((np.datetime64("1982-10-05", "D") - first).astype(int))
    counts = np.random.default_rng(11).integers(0, 400, size=(days, 2, 3)).astype(np.uint16)
    wet = np.ones((2, 3), dtype=bool)
    wet[1, 2] = False
    np.save(tmp_path / "day_counts.npy", counts)
    np.save(tmp_path / "wet.npy", wet)
    years = np.arange(1980, 1983)

    # Act
    out = grow_domain.cell_mean_annual_maximum(tmp_path, years=years, window_days=3, rows_at_a_time=1)

    # Assert: a window belongs to the water year (October to September) of its first day.
    dates = first + np.arange(days - 2)
    month = dates.astype("datetime64[M]").astype(int) % 12 + 1
    water_year = dates.astype("datetime64[Y]").astype(int) + 1970 + (month >= 10)
    totals = counts[:-2].astype(float) + counts[1:-1] + counts[2:]
    expected = np.mean([totals[water_year == year].max(axis=0) for year in years], axis=0) * COUNT_TO_IN
    assert np.isnan(out[1, 2]) and np.allclose(out[wet], expected[wet], rtol=1e-6)


def test_day_totals_that_do_not_hold_the_water_years_are_refused(tmp_path):
    # Arrange: a record that ends inside water year 1981.
    days = int((np.datetime64("1981-03-01", "D") - np.datetime64(FIRST_DAY, "D")).astype(int))
    np.save(tmp_path / "day_counts.npy", np.ones((days, 1, 1), dtype=np.uint16))
    np.save(tmp_path / "wet.npy", np.ones((1, 1), dtype=bool))

    # Act / Assert
    with pytest.raises(ValueError, match="do not hold the water years 1980 to 1982"):
        grow_domain.cell_mean_annual_maximum(tmp_path, years=np.arange(1980, 1983))


def _atlas_file(path, south: float, north: float, west: float, east: float):
    """Write a small Atlas 14 file: the 2-year band holds each cell's latitude, the 100-year band its longitude plus 200."""
    netcdf = pytest.importorskip("netCDF4")
    step = 1.0 / 120.0
    lat = south + (np.arange(round((north - south) / step)) + 0.5) * step
    lon = west + (np.arange(round((east - west) / step)) + 0.5) * step
    with netcdf.Dataset(path, "w") as data:
        for name, size in (("lat", lat.size), ("lon", lon.size), ("ari", 2)):
            data.createDimension(name, size)
        data.createVariable("lat", "f8", ("lat",))[:] = lat
        data.createVariable("lon", "f8", ("lon",))[:] = lon
        data.createVariable("ari", "f8", ("ari",))[:] = [2.0, 100.0]
        band = data.createVariable("pf_072_hr", "f4", ("lat", "lon", "ari"))
        band[:, :, 0] = np.repeat(lat[:, None], lon.size, axis=1)
        band[:, :, 1] = np.repeat(lon[None, :], lat.size, axis=0) + 200.0


def test_atlas_14_is_warped_onto_the_grid_with_row_zero_at_the_bottom(tmp_path):
    # Arrange: a 40 km grid near 40 N on the Albers central meridian, inside the file.
    pytest.importorskip("rasterio")
    from rasterio.warp import transform

    grid = Grid(-20000.0, 1_900_000.0, CELL, CELL, 10, 10, "EPSG:5070")
    _atlas_file(tmp_path / "atlas.nc", 37.0, 43.0, -99.0, -93.0)
    x = grid.origin_x + (np.arange(10) + 0.5) * CELL
    y = grid.origin_y + (np.arange(10) + 0.5) * CELL
    lon, lat = transform("EPSG:5070", "EPSG:4326", np.tile(x, 10).tolist(), np.repeat(y, 10).tolist())

    # Act
    by_latitude = grow_domain.atlas14_field(tmp_path / "atlas.nc", grid, hours=72.0, ari=2.0)
    by_longitude = grow_domain.atlas14_field(tmp_path / "atlas.nc", grid, hours=72.0, ari=100.0)

    # Assert: each cell reads the band at its own place, to within a source cell.
    assert by_latitude.shape == (10, 10) and by_latitude[0].mean() < by_latitude[-1].mean()
    assert np.allclose(by_latitude, np.reshape(lat, (10, 10)), atol=0.02)
    assert np.allclose(by_longitude, np.reshape(lon, (10, 10)) + 200.0, atol=0.02)


def test_atlas_14_away_from_the_grid_reads_no_value_and_a_missing_duration_or_return_period_is_refused(tmp_path):
    pytest.importorskip("rasterio")
    grid = Grid(-20000.0, 1_900_000.0, CELL, CELL, 4, 4, "EPSG:5070")
    _atlas_file(tmp_path / "far.nc", 25.0, 27.0, -82.0, -80.0)
    assert np.isnan(grow_domain.atlas14_field(tmp_path / "far.nc", grid)).all()
    with pytest.raises(ValueError, match="no Atlas 14 depths at 48 hours"):
        grow_domain.atlas14_field(tmp_path / "far.nc", grid, hours=48.0)
    with pytest.raises(ValueError, match="return periods of 2, 100 years, not 25"):
        grow_domain.atlas14_field(tmp_path / "far.nc", grid, ari=25.0)


def test_the_ratio_is_the_basins_footprint_mean_over_the_placements_and_one_at_the_basin(tmp_path, monkeypatch):
    # Arrange: a normal that rises by one inch a column from 10 at column 0.
    lay = _layout()
    field = 10.0 + np.tile(np.arange(lay.grid.columns, dtype=float), (lay.grid.rows, 1))
    seen = {}
    monkeypatch.setattr(grow_domain, "cell_mean_annual_maximum", lambda grid_dir, **kwargs: seen.update(kwargs) or field)

    # Act
    ratio, record = grow_domain.normal_ratio(tmp_path, lay, source="aorc-mean", hours=48.0, years=np.arange(1990, 2001))

    # Assert: the basin's own footprint reads 14.5, and a placement moved east reads that many inches more.
    assert ratio[lay.home] == 1.0 and np.allclose(ratio, 14.5 / (14.5 + lay.column_shift))
    assert record == {"source": "aorc-mean", "grid": "aorc-mean", "statistic": "mean annual maximum 48-hour depth, water years 1990 to 2000",
                      "uncovered_share": 0.0, "basin_normal_in": 14.5}
    assert seen["window_days"] == 2 and seen["years"].tolist() == list(range(1990, 2001))


def test_no_normal_grid_gives_no_ratio(tmp_path):
    ratio, record = grow_domain.normal_ratio(tmp_path, _layout(), source="none")
    assert ratio is None and record == {"source": "none", "grid": "none", "statistic": None, "uncovered_share": None}


def test_the_default_reads_atlas_14_where_it_covers_the_placements_within_the_walls_and_the_record_elsewhere(tmp_path, monkeypatch):
    # Arrange: an Atlas 14 with no value from a column on, and the record's mean everywhere.
    lay = _layout(wall_from=13)
    (tmp_path / "atlas.nc").write_bytes(b"atlas")
    atlas = np.full(lay.grid.shape, 6.0)
    monkeypatch.setattr(grow_domain, "atlas14_field", lambda path, grid, *, hours, ari: atlas)
    monkeypatch.setattr(grow_domain, "cell_mean_annual_maximum", lambda grid_dir, **kwargs: np.full(lay.grid.shape, 3.0))

    # Act: the gap lies wholly behind the wall, then reaches within it.
    atlas[:, 13:] = np.nan
    _, covered = grow_domain.normal_ratio(tmp_path, lay, source="default", atlas14=tmp_path / "atlas.nc", ari=25.0)
    atlas[:, 8:] = np.nan
    ratio, fallen = grow_domain.normal_ratio(tmp_path, lay, source="default", atlas14=tmp_path / "atlas.nc")
    _, absent = grow_domain.normal_ratio(tmp_path, lay, source="default", atlas14=tmp_path / "missing.nc")

    # Assert
    assert covered["grid"] == "atlas14-25" and covered["file"] == "atlas.nc" and len(covered["sha256"]) == 64
    assert covered["uncovered_share"] <= 0.10 and covered["basin_normal_in"] == 6.0
    assert fallen["grid"] == "aorc-mean" and absent["grid"] == "aorc-mean" and np.allclose(ratio, 1.0)


def test_a_named_atlas_14_that_is_missing_or_does_not_cover_the_placements_is_refused(tmp_path, monkeypatch):
    lay = _layout()
    with pytest.raises(FileNotFoundError, match="is missing"):
        grow_domain.normal_ratio(tmp_path, lay, source="atlas14", atlas14=tmp_path / "missing.nc")
    (tmp_path / "atlas.nc").write_bytes(b"atlas")
    monkeypatch.setattr(grow_domain, "atlas14_field", lambda path, grid, *, hours, ari: np.full(lay.grid.shape, np.nan))
    with pytest.raises(FileNotFoundError, match="does not cover the search grid"):
        grow_domain.normal_ratio(tmp_path, lay, source="atlas14", atlas14=tmp_path / "atlas.nc")


def test_a_normal_grid_with_no_value_under_the_basin_is_refused(tmp_path, monkeypatch):
    lay = _layout()
    monkeypatch.setattr(grow_domain, "cell_mean_annual_maximum", lambda grid_dir, **kwargs: np.full(lay.grid.shape, np.nan))
    with pytest.raises(ValueError, match="holds no value on the search grid"):
        grow_domain.normal_ratio(tmp_path, lay, source="aorc-mean")
