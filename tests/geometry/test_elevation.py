"""Elevation grids on the catalog grid and the lapse-rate options: units, the raster area average, the estimator."""

from __future__ import annotations

import hashlib
from datetime import datetime
from pathlib import Path

import numpy as np
import pytest

from stochastics.catalog.catalog import StormCatalog
from stochastics.catalog.storm import CatalogStorm
from stochastics.catalog.temperature import CatalogTemperature
from stochastics.geometry import CellWeightMask, Grid
from stochastics.geometry.elevation import (
    ElevationGrid,
    LapseRate,
    elevation_from_array,
    elevation_from_raster,
    estimate_monthly_lapse_rates,
)

GRID = Grid(0.0, 0.0, 4.0, 4.0, rows=1, columns=1, crs="EPSG:5070")


def _write_raster(path: Path, values: np.ndarray, *, left: float, top: float, size: float, crs: str,
                  nodata: float | None = None) -> Path:
    """Write a north-up single-band float64 GeoTIFF (row 0 is the northern row)."""
    rasterio = pytest.importorskip("rasterio")
    from rasterio.transform import from_origin  # noqa: PLC0415

    with rasterio.open(path, "w", driver="GTiff", height=values.shape[0], width=values.shape[1], count=1,
                       dtype="float64", crs=crs, transform=from_origin(left, top, size, size),
                       nodata=nodata) as dataset:
        dataset.write(values.astype(np.float64), 1)
    return path


def test_feet_converted_and_fingerprint_stable() -> None:
    """Feet become metres (0.3048 exactly); the fingerprint hashes the little-endian float64 metres."""
    grid = Grid(0.0, 0.0, 1.0, 1.0, rows=2, columns=2, crs="EPSG:5070")
    feet = np.array([[0.0, 1000.0], [2500.0, 13.5]])

    elevation = elevation_from_array(feet, grid, units="ft", source="test")
    flat = ElevationGrid(feet.reshape(-1), grid, units="ft", source="test")
    metres = ElevationGrid(feet * 0.3048, grid, units="m", source="test")

    expected = feet * 0.3048
    assert elevation.units == "m" and elevation.values.dtype == np.float64
    assert np.array_equal(elevation.values, expected)
    assert not elevation.values.flags.writeable
    assert elevation.fingerprint == hashlib.sha256(expected.astype("<f8").tobytes()).hexdigest()
    assert flat.fingerprint == elevation.fingerprint == metres.fingerprint
    assert elevation.source == "test" and elevation.grid == grid


def test_unknown_units_refused() -> None:
    """Elevation in anything but metres or feet, or a lapse rate in other units, is refused by name."""
    with pytest.raises(ValueError, match="units"):
        elevation_from_array(np.zeros((1, 1)), GRID, units="km", source="test")
    with pytest.raises(ValueError, match="units"):
        LapseRate.constant(0.0065, units="F/1000ft")
    with pytest.raises(ValueError, match="values"):
        elevation_from_array(np.zeros((2, 2)), GRID, units="m", source="test")
    with pytest.raises(ValueError, match="values"):
        elevation_from_array(np.array([[np.inf]]), GRID, units="m", source="test")
    with pytest.raises(ValueError, match="source"):
        elevation_from_array(np.zeros((1, 1)), GRID, units="m", source="")


def test_raster_area_average_hand_value(tmp_path: Path) -> None:
    """A 2x2 raster of 3-unit cells offset over one 4-unit cell: overlap weights 2, 6, 2, 6 give 275."""
    # Arrange: raster columns span x [-2, 1] and [1, 4]; rows span y [2, 5] (north) and [-1, 2].
    values = np.array([[100.0, 200.0], [300.0, 400.0]])
    path = _write_raster(tmp_path / "dem.tif", values, left=-2.0, top=5.0, size=3.0, crs="EPSG:5070")

    # Act
    elevation = elevation_from_raster(path, GRID)
    in_feet = elevation_from_raster(path, GRID, units="ft")

    # Assert: (2*100 + 6*200 + 2*300 + 6*400) / 16 = 275.
    assert elevation.values.tolist() == [[275.0]]
    assert in_feet.values.tolist() == [[275.0 * 0.3048]]
    assert elevation.source.startswith("raster:dem.tif")


def test_raster_partial_cover_is_nan(tmp_path: Path) -> None:
    """A catalog cell the valid raster cells do not wholly cover is NaN, never a partial mean."""
    values = np.array([[100.0, -9999.0], [300.0, 400.0]])
    path = _write_raster(tmp_path / "dem.tif", values, left=-2.0, top=5.0, size=3.0, crs="EPSG:5070",
                         nodata=-9999.0)

    elevation = elevation_from_raster(path, Grid(0.0, 0.0, 4.0, 4.0, rows=1, columns=2, crs="EPSG:5070"))

    assert np.isnan(elevation.values).all()


def test_raster_in_another_crs_is_reprojected(tmp_path: Path) -> None:
    """A geographic DEM over a projected grid: a constant field averages to the constant."""
    pytest.importorskip("pyproj")
    grid = Grid(0.0, 1_000_000.0, 4000.0, 4000.0, rows=2, columns=3, crs="EPSG:5070")
    values = np.full((250, 100), 812.5)
    path = _write_raster(tmp_path / "geo.tif", values, left=-96.5, top=33.5, size=0.01, crs="EPSG:4326")

    elevation = elevation_from_raster(path, grid)

    assert elevation.values == pytest.approx(np.full((2, 3), 812.5), rel=1e-12)


def test_lapse_units() -> None:
    """0.65 C/100m is 0.0065 K/m; a constant rate applies to every month, no lapse to none."""
    rate = LapseRate.constant(0.65, units="C/100m")
    months = np.arange(1, 13)

    assert rate.rate_for_months(months) == pytest.approx(np.full(12, 0.0065), rel=1e-15)
    assert LapseRate.constant(0.0065).rate_for_months([7]).tolist() == [0.0065]
    assert LapseRate.none().rate_for_months(months).tolist() == [0.0] * 12
    monthly = LapseRate.monthly([0.4 + 0.01 * k for k in range(12)], units="C/100m")
    assert monthly.rate_for_months([12, 1]) == pytest.approx([0.0051, 0.004], rel=1e-15)
    for lapse in (LapseRate.none(), rate, monthly):
        assert LapseRate.from_dict(lapse.to_dict()) == lapse
    with pytest.raises(ValueError, match="months"):
        rate.rate_for_months([0])
    with pytest.raises(ValueError, match="rate"):
        LapseRate.constant(float("nan"))


def test_monthly_requires_twelve() -> None:
    """A monthly table holds exactly twelve rates."""
    with pytest.raises(ValueError, match="12"):
        LapseRate.monthly([0.0065] * 11)
    with pytest.raises(ValueError, match="12"):
        LapseRate.from_dict({"method": "monthly", "lapse_rate_K_per_m": [0.0065] * 13})


def test_estimator_recovers_planted_rates() -> None:
    """T = T0(month) - Gamma_m z on every cell-day returns Gamma_m to 1e-12 relative, one storm per month.

    The rates are dyadic (k / 1024 K/m) and the elevations multiples of 16 m, so every planted
    temperature is exact in the blocks' float32.
    """
    # Arrange: a 6 x 8 catalog grid, a 4 x 5 footprint per storm moved around the grid, three days each.
    grid = Grid(0.0, 0.0, 4000.0, 4000.0, rows=6, columns=8, crs="EPSG:5070")
    z = 16.0 * ((np.arange(48).reshape(6, 8) * 7) % 23)
    elevation = elevation_from_array(z, grid, units="m", source="test")
    gammas = np.array([3, 4, 5, 6, 7, 8, 7, 6, 5, 4, 3, 2], dtype=np.float64) / 1024.0
    storms, blocks = [], []
    for month in range(1, 13):
        row, column = month % 3, month % 4
        storms.append(CatalogStorm(np.ones((3, 4, 5), dtype=np.float32), row, column, 1.0,
                                   datetime(2015, month, 3), row, column, 1.0, 10.0))
        local = z[row:row + 4, column:column + 5]
        blocks.append(np.stack([(260.0 + month + day) - gammas[month - 1] * local for day in range(3)])
                      .astype(np.float32))
    catalog = StormCatalog(grid, storms, 10.0, 3.0, 3.0)
    temperature = CatalogTemperature.from_arrays(catalog, blocks, antecedent_hours=0, days=3)
    for block, month in zip(blocks, range(1, 13)):
        assert np.array_equal(block.astype(np.float64)[0], 260.0 + month - gammas[month - 1]
                              * z[month % 3:month % 3 + 4, month % 4:month % 4 + 5])

    # Act: the day offsets are the same on every cell of a storm-day, so they are uncorrelated with z.
    estimated = estimate_monthly_lapse_rates(temperature, elevation, catalog=catalog)

    # Assert
    assert estimated.method == "monthly"
    assert estimated.rate_for_months(np.arange(1, 13)) == pytest.approx(gammas, rel=1e-12, abs=0.0)


def test_estimator_domain_mask_and_thin_months() -> None:
    """The domain mask restricts the cell-days; a month without enough cell-days is refused by name."""
    grid = Grid(0.0, 0.0, 1.0, 1.0, rows=2, columns=2, crs="EPSG:5070")
    elevation = elevation_from_array(np.array([[0.0, 16.0], [32.0, 48.0]]), grid, units="m", source="test")
    storm = CatalogStorm(np.ones((1, 2, 2), dtype=np.float32), 0, 0, 1.0, datetime(2015, 1, 3), 0, 0, 1.0, 10.0)
    catalog = StormCatalog(grid, [storm], 10.0, 1.0, 1.0)
    block = (270.0 - (5.0 / 1024.0) * elevation.values)[None].astype(np.float32)
    temperature = CatalogTemperature.from_arrays(catalog, [block], antecedent_hours=0, days=1)

    with pytest.raises(ValueError, match="February"):
        estimate_monthly_lapse_rates(temperature, elevation, catalog=catalog)
    with pytest.raises(ValueError, match="domain_mask"):
        estimate_monthly_lapse_rates(temperature, elevation, catalog=catalog,
                                     domain_mask=CellWeightMask(Grid(0.0, 0.0, 1.0, 1.0, rows=3, columns=3,
                                                                     crs="EPSG:5070"), [0], [1.0], 1.0))


def test_negative_zero_and_nan_have_one_fingerprint() -> None:
    """-0.0 and 0.0, and every NaN payload, hash alike."""
    grid = Grid(0.0, 0.0, 1.0, 1.0, rows=1, columns=2, crs="EPSG:5070")
    other_nan = np.frombuffer(np.uint64(0x7FF8000000000001).tobytes(), dtype=np.float64)[0]

    negative = elevation_from_array([[-0.0, other_nan]], grid, units="m", source="test")
    positive = elevation_from_array([[0.0, np.nan]], grid, units="ft", source="test")

    assert negative.fingerprint == positive.fingerprint
    assert not np.signbit(negative.values[0, 0])


def test_raster_scale_offset_applied_and_geographic_grid_refused(tmp_path: Path) -> None:
    """Stored values are scale * value + offset; a geographic grid CRS is refused by name."""
    rasterio = pytest.importorskip("rasterio")
    path = _write_raster(tmp_path / "scaled.tif", np.array([[100.0, 200.0], [300.0, 400.0]]), left=-2.0, top=5.0,
                         size=3.0, crs="EPSG:5070")
    with rasterio.open(path, "r+") as dataset:
        dataset.scales = (0.5,)
        dataset.offsets = (10.0,)

    elevation = elevation_from_raster(path, GRID)

    assert elevation.values.tolist() == [[0.5 * 275.0 + 10.0]]
    with pytest.raises(ValueError, match="geographic"):
        elevation_from_raster(path, Grid(-97.0, 32.0, 0.01, 0.01, rows=1, columns=1, crs="EPSG:4326"))


def test_lapse_from_dict_types_and_filled_months() -> None:
    """A wrongly typed document is a ValueError; filled months round-trip and apply to monthly tables only."""
    with pytest.raises(ValueError, match="rate"):
        LapseRate.from_dict({"method": "constant", "lapse_rate_K_per_m": "0.0065"})
    with pytest.raises(ValueError, match="mapping"):
        LapseRate.from_dict([("method", "none")])  # type: ignore[arg-type]
    filled = LapseRate.monthly([0.005] * 12, filled_months=[7, 2])
    assert filled.filled_months == (2, 7)
    assert filled.to_dict()["filled_months"] == [2, 7]
    assert LapseRate.from_dict(filled.to_dict()) == filled
    assert "filled_months" not in LapseRate.monthly([0.005] * 12).to_dict()
    with pytest.raises(ValueError, match="filled_months"):
        LapseRate("constant", (0.005,), (1,))
    with pytest.raises(ValueError, match="filled_months"):
        LapseRate.monthly([0.005] * 12, filled_months=[13])


def _weather_world(seed: int) -> tuple:
    """Two storms a month at footprints of different mean elevation, with large random day offsets.

    Base temperatures sit on the float32 lattice (multiples of 2**-10 K in [280, 300]); the elevations are
    ``(300 - base) / 0.0065`` (not dyadic), and the month's rate is ``0.0065 * q`` with ``q`` dyadic, so
    ``T = 300 + offset - rate * z`` is exact in float32 up to the float64 rounding of ``z``.
    """
    generator = np.random.default_rng(seed)
    grid = Grid(0.0, 0.0, 4000.0, 4000.0, rows=10, columns=12, crs="EPSG:5070")
    steps = generator.integers(0, 20 * 1024, size=grid.shape).astype(np.float64)
    steps[:, 6:] = np.minimum(steps[:, 6:] + 8 * 1024, 20 * 1024)  # the east half sits higher
    z = steps / 1024.0 / 0.0065
    elevation = elevation_from_array(z, grid, units="m", source="test")
    q = np.array([0.5, 0.625, 0.75, 0.875, 1.0, 1.125, 1.25, 1.125, 1.0, 0.875, 0.75, 0.625])
    rates = 0.0065 * q
    storms, blocks = [], []
    for month in range(1, 13):
        for row, column in ((month % 3, 0), (4 + month % 2, 6)):
            storms.append(CatalogStorm(np.ones((2, 5, 6), dtype=np.float32), row, column, 1.0,
                                       datetime(2015, month, 3 + row), row, column, 1.0, 10.0))
            local = steps[row:row + 5, column:column + 6] / 1024.0
            offsets = generator.integers(-640, 640, size=4) / 64.0  # up to 10 K of weather a day
            blocks.append(np.stack([300.0 + offset - q[month - 1] * local for offset in offsets]).astype(np.float32))
    catalog = StormCatalog(grid, storms, 10.0, 2.0, 2.0)
    temperature = CatalogTemperature.from_arrays(catalog, blocks, antecedent_hours=0, days=4)
    return z, elevation, rates, catalog, temperature, blocks


def test_estimator_fits_within_each_day_under_weather() -> None:
    """Realistic rates on non-dyadic elevations come back to 1e-9 relative; the pooled fit would not."""
    # Arrange
    z, elevation, rates, catalog, temperature, blocks = _weather_world(7)

    # Act
    estimated = estimate_monthly_lapse_rates(temperature, elevation, catalog=catalog)

    # Assert
    assert estimated.rate_for_months(np.arange(1, 13)) == pytest.approx(rates, rel=1e-9, abs=0.0)
    assert estimated.filled_months == ()
    pooled_errors = []
    for month in range(1, 13):
        xs, ys = [], []
        for storm, block in zip(catalog.storms[2 * month - 2:2 * month], blocks[2 * month - 2:2 * month]):
            local = z[storm.footprint_row:storm.footprint_row + 5, storm.footprint_column:storm.footprint_column + 6]
            for day in block:
                xs.append(local.reshape(-1))
                ys.append(day.astype(np.float64).reshape(-1))
        slope = np.polyfit(np.concatenate(xs), np.concatenate(ys), 1)[0]
        pooled_errors.append(abs(-slope - rates[month - 1]) / rates[month - 1])
    assert max(pooled_errors) > 0.01


def test_estimator_fill_records_months() -> None:
    """Months without data take the fill rate (with units) and are recorded; a non-constant fill is refused."""
    grid = Grid(0.0, 0.0, 1.0, 1.0, rows=2, columns=2, crs="EPSG:5070")
    elevation = elevation_from_array(np.array([[0.0, 16.0], [32.0, 48.0]]), grid, units="m", source="test")
    storm = CatalogStorm(np.ones((1, 2, 2), dtype=np.float32), 0, 0, 1.0, datetime(2015, 1, 3), 0, 0, 1.0, 10.0)
    catalog = StormCatalog(grid, [storm], 10.0, 1.0, 1.0)
    block = (270.0 - (5.0 / 1024.0) * elevation.values)[None].astype(np.float32)
    temperature = CatalogTemperature.from_arrays(catalog, [block], antecedent_hours=0, days=1)

    estimated = estimate_monthly_lapse_rates(temperature, elevation, catalog=catalog,
                                             fill=LapseRate.constant(0.65, units="C/100m"))

    assert estimated.filled_months == tuple(range(2, 13))
    assert estimated.rates[0] == pytest.approx(5.0 / 1024.0, rel=1e-12)
    assert estimated.rates[1:] == pytest.approx([0.0065] * 11, rel=1e-15)
    with pytest.raises(ValueError, match="constant"):
        estimate_monthly_lapse_rates(temperature, elevation, catalog=catalog, fill=LapseRate.none())


def test_estimator_clips_footprints_off_the_grid() -> None:
    """Footprint cells past any edge are skipped with their block cells, never wrapped or broadcast."""
    grid = Grid(0.0, 0.0, 1.0, 1.0, rows=3, columns=3, crs="EPSG:5070")
    z = np.array([[0.0, 16.0, 32.0], [48.0, 64.0, 80.0], [96.0, 112.0, 128.0]])
    elevation = elevation_from_array(z, grid, units="m", source="test")
    gamma = 3.0 / 1024.0
    storms, blocks = [], []
    # Off the bottom-left (a negative origin) and off the top-right (past the last row and column).
    for row, column, day in ((-1, -1, 3), (1, 1, 5)):
        storms.append(CatalogStorm(np.ones((1, 3, 3), dtype=np.float32), row, column, 1.0,
                                   datetime(2015, 1, day), row, column, 1.0, 10.0))
        padded = np.full((5, 5), 1.0e4)  # far from the planted field, so a wrapped or misplaced read shows
        padded[1:4, 1:4] = z
        local = padded[row + 1:row + 4, column + 1:column + 4]
        blocks.append((280.0 - gamma * local)[None].astype(np.float32))
    catalog = StormCatalog(grid, storms, 10.0, 1.0, 1.0)
    temperature = CatalogTemperature.from_arrays(catalog, blocks, antecedent_hours=0, days=1)

    estimated = estimate_monthly_lapse_rates(temperature, elevation, catalog=catalog,
                                             fill=LapseRate.constant(0.0065))

    assert estimated.rates[0] == pytest.approx(gamma, rel=1e-12)


def test_estimator_skips_a_flat_storm_day() -> None:
    """A footprint at one non-dyadic elevation (100.3 m) with noisy temperatures carries no rate.

    Centring 100.3 on its computed mean can leave rounding residue, which must not count as spread.
    """
    grid = Grid(0.0, 0.0, 1.0, 1.0, rows=3, columns=3, crs="EPSG:5070")
    elevation = elevation_from_array(np.full((3, 3), 100.3), grid, units="m", source="test")
    storm = CatalogStorm(np.ones((1, 3, 3), dtype=np.float32), 0, 0, 1.0, datetime(2015, 1, 3), 0, 0, 1.0, 10.0)
    catalog = StormCatalog(grid, [storm], 10.0, 1.0, 1.0)
    block = (280.0 + np.random.default_rng(1).normal(size=(1, 3, 3))).astype(np.float32)
    temperature = CatalogTemperature.from_arrays(catalog, [block], antecedent_hours=0, days=1)

    filled = estimate_monthly_lapse_rates(temperature, elevation, catalog=catalog, fill=LapseRate.constant(0.0065))

    assert filled.filled_months == tuple(range(1, 13))
    assert filled.rates == (0.0065,) * 12
    with pytest.raises(ValueError, match="January"):
        estimate_monthly_lapse_rates(temperature, elevation, catalog=catalog)


def test_save_load_round_trip(tmp_path) -> None:
    grid = Grid(10.0, -20.0, 4000.0, 4000.0, rows=2, columns=3, crs="EPSG:5070")
    values = np.array([[150.25, np.nan, -3.5], [1e-300, 2.0 / 3.0, 4321.0]])
    elevation = elevation_from_array(values, grid, units="m", source="survey, sha256 abc")
    path = elevation.save(tmp_path / "terrain.npz")
    loaded = ElevationGrid.load(path)
    assert loaded == elevation and loaded.fingerprint == elevation.fingerprint
    assert loaded.grid == grid and loaded.units == "m" and loaded.source == elevation.source
    assert loaded.values.tobytes() == elevation.values.tobytes()
    with np.load(path, allow_pickle=False) as archive:
        assert sorted(archive.files) == ["fingerprint", "grid", "source", "units", "values"]
        assert archive["values"].dtype == np.dtype("<f8")
        members = {name: archive[name] for name in archive.files}
    members["values"] = members["values"].copy()
    members["values"][0, 0] = np.nextafter(members["values"][0, 0], np.inf)  # one bit off
    tampered = tmp_path / "tampered.npz"
    with tampered.open("wb") as handle:
        np.savez(handle, **members)
    with pytest.raises(ValueError, match="recorded fingerprint"):
        ElevationGrid.load(tampered)
