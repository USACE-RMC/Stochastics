"""The meteorology step's lapse-rate adjustment: the transposed temperature less the rate times the rise from the cells read to the region.

Closed forms on a linear terrain, a flat terrain that moves nothing, a block that crosses a month, the tables of a run without a rate
unchanged, and the elevation grid built once per DEM and catalog grid.
"""

from __future__ import annotations

import hashlib
from datetime import datetime
from types import SimpleNamespace

import met_fixture
import numpy as np
import pytest

from stochastics.geometry.elevation import ElevationGrid, LapseRate
from stochastics.geometry.grid import Grid
from stochastics.study.sst_steps import measure, met

LATITUDE, COEFFICIENT = 38.5, 0.0065


def regions() -> np.ndarray:
    """Return the fixture's two region kernels, the watershed and the first sub-basin, each summing to one."""
    _, subs = met_fixture.masks()
    kernels = np.zeros((2, *met_fixture.SHAPE))
    for k, (cells, weights) in enumerate((subs[-1], subs[0])):
        kernels[k].flat[cells] += weights
    return kernels / kernels.sum(axis=(1, 2), keepdims=True)


def surfaces(block, start, terrain_values=None, lapse=None, pet_on=True):
    kernels = regions()
    rows, columns = met_fixture.placements()
    pad, spectra = measure.correlation_spectrum(kernels, met_fixture.SHAPE)
    cells = met.MissingCells(kernels, met_fixture.SHAPE, rows, columns)
    terrain = None if terrain_values is None else met.PlacedTerrain(terrain_values, kernels, cells, spectra, pad)
    found = met.storm_surfaces(block, start, latitude=LATITUDE, coefficient=COEFFICIENT, pet_on=pet_on, cells=cells, spectra=spectra, pad=pad,
                               terrain=terrain, lapse=lapse)
    return found, terrain, kernels, rows, columns


def linear_terrain(slope_m_per_cell: float = 20.0) -> np.ndarray:
    return 150.0 + slope_m_per_cell * np.arange(met_fixture.SHAPE[1])[None, :] + np.zeros(met_fixture.SHAPE)


def test_a_constant_field_on_a_linear_terrain_moves_by_minus_the_rate_times_the_rise():
    # Arrange: 10 C everywhere, terrain rising 20 m a column, so a placement dc columns east reads cells 20 dc m higher.
    block = np.full((met_fixture.DAYS, *met_fixture.SHAPE), 283.15, dtype=np.float32)
    rate = 0.0065
    start = datetime(2004, 7, 1)

    # Act
    plain, _, _, _, _ = surfaces(block, start)
    lapsed, terrain, kernels, rows, columns = surfaces(block, start, linear_terrain(), LapseRate.constant(rate))

    # Assert: the region's mean less the cells' mean is -20 dc m, and each statistic moves by -rate x that rise, in F.
    rise = terrain.target[:, None] - terrain.source
    np.testing.assert_allclose(rise, np.broadcast_to(-20.0 * columns, rise.shape), rtol=0.0, atol=1e-9)
    for name in ("t7", "t28"):
        np.testing.assert_allclose((lapsed[name] - plain[name]) / 1.8, -rate * rise, rtol=0.0, atol=1e-9)
    # PET reads each source cell's temperature at the region's mean height: a direct sum over the kernel's cells and the days.
    for k, kernel in enumerate(kernels):
        r, c = np.nonzero(kernel)
        for p in range(0, rows.size, 37):
            heights = linear_terrain()[r + rows[p], c + columns[p]]
            celsius = float(np.float32(283.15)) - 273.15 + rate * (heights - terrain.target[k])
            expected = sum(np.sum(kernel[r, c] * met.hamon_mm(celsius, start.timetuple().tm_yday + d, LATITUDE, COEFFICIENT)) for d in range(28)) / 25.4
            assert lapsed["pet28"][k, p] == pytest.approx(expected, rel=1e-10)


def test_a_flat_terrain_leaves_every_statistic_unchanged():
    # Arrange
    block = met_fixture.blocks()[0]

    # Act
    plain, _, _, _, _ = surfaces(block, datetime(2001, 1, 19))
    lapsed, terrain, _, _, _ = surfaces(block, datetime(2001, 1, 19), np.full(met_fixture.SHAPE, 412.5), LapseRate.constant(0.0065))

    # Assert
    assert not np.any(terrain.target[:, None] - terrain.source)
    for name in ("t7", "t28"):
        assert lapsed[name].tobytes() == plain[name].tobytes()
    for name in ("pet7", "pet28"):
        np.testing.assert_allclose(lapsed[name], plain[name], rtol=1e-13, atol=0.0)


def test_a_block_that_crosses_a_month_takes_each_days_own_rate():
    # Arrange: the block starts on 30 January, two January days then twenty-six February days.
    block = np.full((met_fixture.DAYS, *met_fixture.SHAPE), 278.15, dtype=np.float32)
    rates = [0.002 + 0.0003 * k for k in range(12)]
    january, february = rates[0], rates[1]

    # Act
    plain, _, _, _, _ = surfaces(block, datetime(2003, 1, 30), pet_on=False)
    lapsed, terrain, _, _, _ = surfaces(block, datetime(2003, 1, 30), linear_terrain(), LapseRate.monthly(rates), pet_on=False)

    # Assert
    rise = terrain.target[:, None] - terrain.source
    for name, mean_rate in (("t7", (2 * january + 5 * february) / 7), ("t28", (2 * january + 26 * february) / 28)):
        np.testing.assert_allclose((lapsed[name] - plain[name]) / 1.8, -mean_rate * rise, rtol=0.0, atol=1e-9)
    assert met.block_months(datetime(2003, 1, 30), 4).tolist() == [1, 1, 2, 2]


def digests(tables) -> dict[str, str]:
    return {name: hashlib.sha256((tables / name).read_bytes()).hexdigest() for name in met_fixture.OUTPUTS}


def test_no_lapse_rate_writes_the_tables_of_the_plain_gather(tmp_path, monkeypatch):
    # Arrange
    met_fixture.install(monkeypatch)
    plain, none = met_fixture.study(tmp_path / "plain"), met_fixture.study(tmp_path / "none")

    # Act
    met.write_variant(plain, met_fixture.VARIANT)
    met_fixture.install(monkeypatch)
    met.write_variant(none, met_fixture.VARIANT, elevation=linear_terrain(), lapse_rate=LapseRate.none())

    # Assert
    assert digests(plain.tables) == digests(none.tables)


def test_a_lapse_rate_moves_the_sst_rows_only_and_states_itself(tmp_path, monkeypatch):
    # Arrange
    met_fixture.install(monkeypatch)
    plain, lapsed = met_fixture.study(tmp_path / "plain"), met_fixture.study(tmp_path / "lapsed")
    met.write_variant(plain, met_fixture.VARIANT)
    met_fixture.install(monkeypatch)

    # Act
    met.write_variant(lapsed, met_fixture.VARIANT, elevation=linear_terrain(), lapse_rate=LapseRate.constant(0.0065))

    # Assert: the storm rain is the same; the monthly temperatures move, and the head names the adjustment.
    name = f"met_monthly_{met_fixture.VARIANT}.csv"
    assert (plain.tables / f"rain_volume_{met_fixture.VARIANT}.csv").read_bytes() == (lapsed.tables / f"rain_volume_{met_fixture.VARIANT}.csv").read_bytes()
    before, after = (plain.tables / name).read_text("utf-8"), (lapsed.tables / name).read_text("utf-8")
    assert before != after and "lapse rate: 6.5 K/km" in after and "lapse" not in before


def test_the_lapse_tables_hold_twelve_rates_beside_the_standard_atmosphere_and_the_heights(tmp_path):
    # Arrange
    tables = tmp_path / "tables"
    rates = LapseRate.monthly([0.004 + 0.0001 * k for k in range(12)], filled_months=[7])
    terrain = SimpleNamespace(target=np.array([300.0, 310.0]), source=np.array([[250.0, 350.0, np.nan], [260.0, 380.0, 300.0]]))

    # Act
    met.write_lapse_tables(tables, rates, "monthly-estimated", terrain, ["BA", "West"], "PRISM 800-m DEM d.bil")

    # Assert
    from stochastics.study.sst_steps.common import read_commented_csv

    rows = read_commented_csv(tables / met.LAPSE_RATE_TABLE)
    assert [int(r["month"]) for r in rows] == list(range(1, 13))
    assert rows[0] == {"month": "1", "rate_K_per_km": "4", "standard_K_per_km": "6.5", "source": "estimated"}
    assert rows[6]["source"] == "filled"
    heights = read_commented_csv(tables / met.LAPSE_ELEVATION_TABLE)
    assert heights[0] == {"region": "BA", "target_m": "300", "source_mean_m": "300", "source_min_m": "250", "source_max_m": "350",
                          "without_terrain": "0.333333"}


def test_the_elevation_grid_is_built_once_per_dem_and_grid_and_then_read(tmp_path, monkeypatch):
    # Arrange
    import stochastics.geometry.elevation as elevation

    dem = tmp_path / "dem.bil"
    dem.write_bytes(b"terrain one")
    grid = Grid(0.0, 0.0, 1000.0, 1000.0, rows=2, columns=3, crs="EPSG:5070")
    built = []

    def build(path, on, units="m"):
        built.append(path)
        return ElevationGrid(np.arange(6.0).reshape(2, 3) + len(built), on, source=f"{path}")

    monkeypatch.setattr(elevation, "elevation_from_raster", build)
    study = SimpleNamespace(data_dir=tmp_path / "data", elevation_path=dem)

    # Act
    first = met.cached_elevation(study, grid)
    second = met.cached_elevation(study, grid)
    dem.write_bytes(b"terrain two")
    third = met.cached_elevation(study, grid)

    # Assert: the second call reads the saved grid; a changed DEM is a new grid.
    assert len(built) == 2
    assert second == first and second.values.tobytes() == first.values.tobytes()
    assert third.fingerprint != first.fingerprint
    assert len(list((tmp_path / "data" / met.ELEVATION_FOLDER).glob("dem-*.npz"))) == 2  # one DEM grid each
    assert len(list((tmp_path / "data" / met.ELEVATION_FOLDER).glob("elevation-*.npz"))) == 1  # the bundle reads one


def test_a_cell_without_terrain_takes_its_nearest_covered_cells_elevation():
    # Arrange: open water and an edge of the DEM, as NaN cells beside covered ones
    grid = Grid(0.0, 0.0, 1000.0, 1000.0, rows=1, columns=6, crs="EPSG:5070")
    values = np.array([[np.nan, 3.0, 4.0, np.nan, np.nan, 1300.0]])
    raw = ElevationGrid(values, grid, source="raster:dem.bil#sha256=ab")

    # Act
    filled, count = met.fill_missing_terrain(raw)

    # Assert: every cell has terrain, each filled cell its nearest covered cell's, the covered cells unchanged, and the
    # record names the rule and the count
    assert count == 3 and np.isfinite(filled.values).all()
    np.testing.assert_array_equal(filled.values[np.isfinite(values)], values[np.isfinite(values)])
    assert filled.values.tolist() == [[3.0, 3.0, 4.0, 4.0, 1300.0, 1300.0]]
    assert filled.source.startswith(raw.source) and "3 cells without terrain" in filled.source and met.TERRAIN_FILL in filled.source
    assert met.fill_missing_terrain(filled) == (filled, 0)


def test_the_study_keeps_one_filled_elevation_grid_and_estimates_the_lapse_rate_on_the_dem_alone(tmp_path, monkeypatch):
    # Arrange: a DEM that misses one cell, and an older unfilled grid of the same study in the folder
    import stochastics.geometry.elevation as elevation

    dem = tmp_path / "dem.bil"
    dem.write_bytes(b"terrain")
    grid = Grid(0.0, 0.0, 1000.0, 1000.0, rows=1, columns=3, crs="EPSG:5070")
    monkeypatch.setattr(elevation, "elevation_from_raster",
                        lambda path, on, units="m": ElevationGrid([[np.nan, 100.0, 200.0]], on, source="raster:dem.bil"))
    study = SimpleNamespace(data_dir=tmp_path / "data", elevation_path=dem)
    folder = tmp_path / "data" / met.ELEVATION_FOLDER
    folder.mkdir(parents=True)
    ElevationGrid([[np.nan, 100.0, 200.0]], grid, source="older").save(folder / "elevation-0123456789abcdef01234567.npz")

    # Act
    product = met.cached_elevation(study, grid)
    terrain = met.cached_terrain(study, grid)

    # Assert: the bundle's one elevation grid has terrain everywhere; the DEM's own grid keeps the gap for the estimate
    assert [p.name for p in folder.glob("elevation-*.npz")] == [next(folder.glob("elevation-*.npz")).name]
    assert ElevationGrid.load(next(folder.glob("elevation-*.npz"))).fingerprint == product.fingerprint
    assert product.values.tolist() == [[100.0, 100.0, 200.0]]
    assert np.isnan(terrain.values[0, 0]) and len(list(folder.glob("dem-*.npz"))) == 1

    # And: a grid an interrupted run left beside the study's is removed on the next call, which reads the cache
    ElevationGrid([[1.0, 2.0, 3.0]], grid, source="stray").save(folder / "elevation-ffffffffffffffffffffffff.npz")
    assert met.cached_elevation(study, grid).fingerprint == product.fingerprint
    assert len(list(folder.glob("elevation-*.npz"))) == 1


def test_the_nearest_covered_cell_is_nearest_on_the_ground():
    # Arrange: cells four times as tall as they are wide; the gap's covered neighbours one column and one row away
    grid = Grid(0.0, 0.0, 1000.0, 4000.0, rows=2, columns=2, crs="EPSG:5070")
    raw = ElevationGrid([[np.nan, 10.0], [500.0, 20.0]], grid, source="raster:dem.bil")

    # Act
    filled, _ = met.fill_missing_terrain(raw)

    # Assert: the neighbour 1 km east, not the one 4 km north
    assert filled.values[0, 0] == 10.0


def test_a_lapse_adjusted_study_reruns_its_meteorology_for_the_terrain_fill(tmp_path):
    # Arrange
    from stochastics.study.sst_steps import STEPS

    step = {s.name: s for s in STEPS}["meteorology"]
    recipe = SimpleNamespace(temperature=SimpleNamespace(lapse_rate="monthly-estimated", elevation_source="prism"))
    plain = SimpleNamespace(temperature=SimpleNamespace(lapse_rate="none", elevation_source="prism"))
    common = {"hamon_coefficient": 0.0055, "latitude": 47.0, "setup": SimpleNamespace(regions=None)}

    # Act
    adjusted = step.settings(SimpleNamespace(recipe=recipe, **common))
    unadjusted = step.settings(SimpleNamespace(recipe=plain, **common))

    # Assert: the fill enters the digest of a lapse-adjusted study only
    assert adjusted["terrain_fill"] == met.TERRAIN_FILL and "terrain_fill" not in unadjusted
