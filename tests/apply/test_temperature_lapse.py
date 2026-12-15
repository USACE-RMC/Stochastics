"""The lapse-rate adjustment of co-transposed temperature: analytic cases, brute force and the recipe member.

The adjusted path is verified against closed forms (a constant temperature field over a
linear terrain shifts by exactly minus the rate times the mean height difference) and against a brute-force
cell-by-cell transcription of the formula. The unadjusted path keeps the fixture's expected values, bit for bit.
"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

import numpy as np
import pytest

from apply.test_temperature_apply import World, _oracle
from apply.test_temperature_apply import _recipe as _fixture_recipe
from stochastics.apply.temperature import (
    TemperatureTransposer,
    materialize_temperature,
    transposed_temperature,
    transposed_temperature_grid,
)
from stochastics.catalog import CatalogStorm, StormCatalog
from stochastics.catalog.temperature import CatalogTemperature
from stochastics.geometry import CellWeightMask, Grid, valid_placements
from stochastics.geometry.elevation import LapseRate, elevation_from_array
from stochastics.recipe import ForcingUnitTable, GridDeclaration, RecipeValidationError
from stochastics.recipe.sst import generate_sst_fixed_quota
from stochastics.recipe.temperature import with_temperature
from stochastics.transposition.designs import UniformTranspositionDesign
from stochastics.transposition.kernels import ResponseKernels

ROWS, COLUMNS, CELL = 6, 8, 4000.0
JANUARY, FEBRUARY = 0.0061, 0.0042
MONTHLY = LapseRate.monthly([JANUARY, FEBRUARY] + [0.005] * 10)
CONSTANT = LapseRate.constant(0.0065)


def _linear_terrain() -> np.ndarray:
    """``Z[r, c] = 150 + 37 r + 11 c`` metres, row 0 the bottom row."""
    rows, columns = np.meshgrid(np.arange(ROWS), np.arange(COLUMNS), indexing="ij")
    return 150.0 + 37.0 * rows + 11.0 * columns


class Basin:
    """A one-storm catalog on a 4-km grid whose block runs 31 January to 2 February 2016, two sub-basins.

    ``start`` moves the storm date; ``wide`` makes each sub-basin three cells wide, a 2 by 3 watershed box.
    """

    def __init__(self, field: np.ndarray | None = None, terrain: np.ndarray | None = None, *,
                 start: datetime = datetime(2016, 1, 31, 6), wide: bool = False) -> None:
        self.grid = Grid(0.0, 0.0, CELL, CELL, rows=ROWS, columns=COLUMNS, crs="EPSG:5070")
        rain = np.ones((3, ROWS, COLUMNS), dtype=np.float32)
        storm = CatalogStorm(rain, 0, 0, 1.0, start, 0, 0, 1.0, 10.0)
        self.catalog = StormCatalog(self.grid, [storm], 10.0, 3.0, 3.0)
        self.field = (np.full((3, ROWS, COLUMNS), 280.0, dtype=np.float32) if field is None
                      else np.asarray(field, dtype=np.float32))
        self.temperature = CatalogTemperature.from_arrays(self.catalog, [self.field], antecedent_hours=6, days=3)
        # The watershed sits in the middle so placements move it both up- and downslope.
        span = 3 if wide else 2
        north = [2 * COLUMNS + 3 + k for k in range(span)]
        south = [3 * COLUMNS + 3 + k for k in range(span)]
        north_weights = [0.5, 1.0, 0.75][:span]
        south_weights = [0.25, 0.75, 0.5][:span]
        self.sub_basins = [CellWeightMask(self.grid, north, north_weights, float(sum(north_weights))),
                           CellWeightMask(self.grid, south, south_weights, float(sum(south_weights)))]
        watershed = CellWeightMask(self.grid, north + south, north_weights + south_weights,
                                   float(sum(north_weights + south_weights)))
        domain = CellWeightMask(self.grid, list(range(ROWS * COLUMNS)), [1.0] * (ROWS * COLUMNS),
                                float(ROWS * COLUMNS))
        self.kernels = ResponseKernels(self.catalog, watershed, valid_placements(watershed, domain),
                                       self.sub_basins).prepare()
        values = _linear_terrain() if terrain is None else terrain
        self.elevation = elevation_from_array(values, self.grid, units="m", source="linear test terrain")

    def shift(self, placement: int) -> tuple[int, int]:
        """The placement's shift of the watershed."""
        region = self.kernels.placement_region
        return placement // COLUMNS - region.anchor_row, placement % COLUMNS - region.anchor_column


@pytest.fixture(scope="module")
def basin() -> Basin:
    """The constant-field basin."""
    return Basin()


def _mean_height(basin: Basin, mask: CellWeightMask, dr: int, dc: int) -> float:
    """Sequential area-weighted mean terrain height of a mask shifted by ``(dr, dc)``."""
    total, weights = 0.0, 0.0
    for cell, weight in zip(mask.cell_indices.tolist(), mask.weights.tolist()):
        total += weight * float(basin.elevation.values[cell // COLUMNS + dr, cell % COLUMNS + dc])
        weights += weight
    return total / weights


@pytest.mark.parametrize("rate", [CONSTANT, MONTHLY], ids=["constant", "monthly"])
def test_constant_field_linear_dem_exact(basin: Basin, rate: LapseRate) -> None:
    """A constant field over a linear terrain shifts by exactly minus the rate times the mean height difference."""
    # Arrange
    rates = rate.rate_for_months(np.array([1, 2, 2]))
    # Act and Assert
    for placement in basin.kernels.valid_placements(0).tolist():
        dr, dc = basin.shift(placement)
        out = transposed_temperature(basin.kernels, basin.temperature, 0, placement, elevation=basin.elevation,
                                     lapse_rate=rate)
        for s, mask in enumerate(basin.sub_basins):
            # The mask's mean height is linear in the shift: Z_tgt - Z_src = -(37 dr + 11 dc).
            dz = -(37.0 * dr + 11.0 * dc)
            for d in range(3):
                expected = -rates[d] * dz
                if expected == 0.0:
                    assert out[d, s] == 280.0
                else:
                    assert out[d, s] - 280.0 == pytest.approx(expected, rel=1e-12, abs=0.0)


def test_zero_dz_unchanged(basin: Basin) -> None:
    """At the anchor placement, and over flat terrain anywhere, the adjusted output equals the plain one bit for bit."""
    # Arrange
    region = basin.kernels.placement_region
    anchor = region.anchor_row * COLUMNS + region.anchor_column
    field = np.random.default_rng(3).uniform(260.0, 290.0, (3, ROWS, COLUMNS)).astype(np.float32)
    rough = Basin(field)
    flat = Basin(field, np.full((ROWS, COLUMNS), 812.5))
    # Act and Assert
    plain = transposed_temperature(rough.kernels, rough.temperature, 0, anchor)
    adjusted = transposed_temperature(rough.kernels, rough.temperature, 0, anchor, elevation=rough.elevation,
                                      lapse_rate=MONTHLY)
    assert np.array_equal(plain.view(np.uint64), adjusted.view(np.uint64))
    for placement in flat.kernels.valid_placements(0).tolist():
        plain = transposed_temperature(flat.kernels, flat.temperature, 0, placement)
        adjusted = transposed_temperature(flat.kernels, flat.temperature, 0, placement, elevation=flat.elevation,
                                          lapse_rate=CONSTANT)
        assert np.array_equal(plain.view(np.uint64), adjusted.view(np.uint64))


def test_none_bit_identical() -> None:
    """The fixture's outputs are unchanged without elevation and with no lapse, bit for bit."""
    # Arrange
    world = World()
    terrain = np.arange(world.grid.cell_count, dtype=np.float64).reshape(world.grid.shape) * 13.0
    elevation = elevation_from_array(terrain, world.grid, units="m", source="ramp")
    plain = TemperatureTransposer(world.kernels, world.temperature)
    none = TemperatureTransposer(world.kernels, world.temperature, elevation=elevation, lapse_rate=LapseRate.none())
    one, other = np.empty((3, 2)), np.empty((3, 2))
    # Act and Assert
    for j in range(len(world.catalog.storms)):
        placements = world.kernels.valid_placements(j)
        many_plain, many_none = np.empty((placements.size, 3, 2)), np.empty((placements.size, 3, 2))
        plain.write_many(j, placements, many_plain)
        none.write_many(j, placements, many_none)
        assert np.array_equal(many_plain.view(np.uint64), many_none.view(np.uint64))
        for placement in placements.tolist():
            days = plain.write(j, placement, one)
            none.write(j, placement, other)
            expected = _oracle(world, j, placement)
            assert np.array_equal(one[:days].view(np.uint64), expected.view(np.uint64))
            assert np.array_equal(one.view(np.uint64), other.view(np.uint64))
    recipe = with_temperature(_fixture_recipe(world), world.catalog, world.temperature)
    base = materialize_temperature(recipe, world.kernels, world.temperature)
    lapsed = materialize_temperature(recipe, world.kernels, world.temperature, elevation=elevation,
                                     lapse_rate=LapseRate.none())
    assert np.array_equal(base.kelvin.view(np.uint64), lapsed.kelvin.view(np.uint64))


def _brute_grid(basin: Basin, placement: int, rate: LapseRate) -> np.ndarray:
    """The gridded formula cell by cell over the watershed box."""
    dr, dc = basin.shift(placement)
    rows = [cell // COLUMNS for mask in basin.sub_basins for cell in mask.cell_indices.tolist()]
    columns = [cell % COLUMNS for mask in basin.sub_basins for cell in mask.cell_indices.tolist()]
    r0, r1, c0, c1 = min(rows), max(rows), min(columns), max(columns)
    rates = rate.rate_for_months(np.array([1, 2, 2]))
    z = basin.elevation.values
    out = np.empty((3, r1 - r0 + 1, c1 - c0 + 1))
    for d in range(3):
        for r in range(r0, r1 + 1):
            for c in range(c0, c1 + 1):
                out[d, r - r0, c - c0] = (float(basin.field[d, r + dr, c + dc])
                                          - rates[d] * (z[r, c] - z[r + dr, c + dc]))
    return out


def test_lumped_equals_mean_of_grid() -> None:
    """The sub-basin value equals the area-weighted mean of the grid, and the grid equals the brute force."""
    # Arrange
    rng = np.random.default_rng(11)
    field = rng.uniform(255.0, 295.0, (3, ROWS, COLUMNS)).astype(np.float32)
    terrain = rng.uniform(100.0, 2500.0, (ROWS, COLUMNS))
    basin = Basin(field, terrain)
    rows = [cell // COLUMNS for mask in basin.sub_basins for cell in mask.cell_indices.tolist()]
    columns = [cell % COLUMNS for mask in basin.sub_basins for cell in mask.cell_indices.tolist()]
    r0, c0 = min(rows), min(columns)
    for rate in (CONSTANT, MONTHLY):
        for placement in basin.kernels.valid_placements(0).tolist():
            # Act
            grid = transposed_temperature_grid(basin.kernels, basin.temperature, 0, placement,
                                               elevation=basin.elevation, lapse_rate=rate)
            lumped = transposed_temperature(basin.kernels, basin.temperature, 0, placement,
                                            elevation=basin.elevation, lapse_rate=rate)
            # Assert
            np.testing.assert_allclose(grid, _brute_grid(basin, placement, rate), rtol=1e-12, atol=0.0)
            for s, mask in enumerate(basin.sub_basins):
                for d in range(3):
                    total, weights = 0.0, 0.0
                    for cell, weight in zip(mask.cell_indices.tolist(), mask.weights.tolist()):
                        total += weight * grid[d, cell // COLUMNS - r0, cell % COLUMNS - c0]
                        weights += weight
                    assert lumped[d, s] == pytest.approx(total / weights, rel=1e-12, abs=0.0)


def test_month_boundary(basin: Basin) -> None:
    """A block running 31 January into February uses January's rate on day 0 and February's after."""
    # Arrange
    placement = next(p for p in basin.kernels.valid_placements(0).tolist() if basin.shift(p) == (1, 0))
    # Act
    out = transposed_temperature(basin.kernels, basin.temperature, 0, placement, elevation=basin.elevation,
                                 lapse_rate=MONTHLY)
    grid = transposed_temperature_grid(basin.kernels, basin.temperature, 0, placement, elevation=basin.elevation,
                                       lapse_rate=MONTHLY)
    # Assert: the source is 37 m higher, so the target warms by rate * 37 m.
    assert basin.temperature.block_start(0) == datetime(2016, 1, 31)
    np.testing.assert_allclose(out[0] - 280.0, JANUARY * 37.0, rtol=1e-12)
    np.testing.assert_allclose(out[1:] - 280.0, FEBRUARY * 37.0, rtol=1e-12)
    np.testing.assert_allclose(grid[0] - 280.0, JANUARY * 37.0, rtol=1e-12)
    np.testing.assert_allclose(grid[1:] - 280.0, FEBRUARY * 37.0, rtol=1e-12)


def test_upslope_cools_downslope_warms(basin: Basin) -> None:
    """Temperature read from a lower cell cools on the higher watershed; from a higher cell it warms."""
    placements = basin.kernels.valid_placements(0).tolist()
    up = next(p for p in placements if basin.shift(p) == (-1, 0))  # source lower: the storm moves upslope
    down = next(p for p in placements if basin.shift(p) == (2, 1))  # source higher: the storm moves downslope
    cool = transposed_temperature(basin.kernels, basin.temperature, 0, up, elevation=basin.elevation,
                                  lapse_rate=CONSTANT)
    warm = transposed_temperature(basin.kernels, basin.temperature, 0, down, elevation=basin.elevation,
                                  lapse_rate=CONSTANT)
    assert (cool < 280.0).all() and (warm > 280.0).all()


def test_one_keyword_refused(basin: Basin) -> None:
    """Elevation without a lapse rate, or a lapse rate without elevation, is refused everywhere."""
    with pytest.raises(ValueError, match="elevation and lapse_rate"):
        TemperatureTransposer(basin.kernels, basin.temperature, elevation=basin.elevation)
    with pytest.raises(ValueError, match="elevation and lapse_rate"):
        TemperatureTransposer(basin.kernels, basin.temperature, lapse_rate=CONSTANT)
    with pytest.raises(ValueError, match="elevation and lapse_rate"):
        transposed_temperature(basin.kernels, basin.temperature, 0, 0, lapse_rate=CONSTANT)
    recipe = _recipe(basin)
    with pytest.raises(ValueError, match="elevation and lapse_rate"):
        with_temperature(recipe, basin.catalog, basin.temperature, elevation=basin.elevation)
    with pytest.raises(TypeError, match="lapse_rate"):
        TemperatureTransposer(basin.kernels, basin.temperature, elevation=basin.elevation, lapse_rate=0.0065)
    other = Grid(0.0, 0.0, CELL, CELL, rows=ROWS, columns=COLUMNS + 1, crs="EPSG:5070")
    stray = elevation_from_array(np.zeros((ROWS, COLUMNS + 1)), other, units="m", source="elsewhere")
    with pytest.raises(ValueError, match="catalog's grid"):
        TemperatureTransposer(basin.kernels, basin.temperature, elevation=stray, lapse_rate=CONSTANT)


def test_nan_terrain_refused_on_cells_a_placement_reads() -> None:
    """NaN terrain on a sub-basin cell is refused at construction; on a source cell, per event, naming both."""
    target = _linear_terrain()
    target[2, 3] = np.nan  # a cell of the north sub-basin
    inside = Basin(terrain=target)
    with pytest.raises(ValueError, match=r"NaN on 1 cell\(s\) of sub-basin 0"):
        TemperatureTransposer(inside.kernels, inside.temperature, elevation=inside.elevation, lapse_rate=CONSTANT)
    source = _linear_terrain()
    source[0, 0] = np.nan  # outside the watershed: read only when a placement shifts the north-west cell onto it
    basin = Basin(terrain=source)
    transposer = TemperatureTransposer(basin.kernels, basin.temperature, elevation=basin.elevation,
                                       lapse_rate=CONSTANT)
    region = basin.kernels.placement_region
    anchor = region.anchor_row * COLUMNS + region.anchor_column
    reads_nan = (region.anchor_row - 2) * COLUMNS + (region.anchor_column - 3)
    out = np.empty((3, transposer.sub_basin_count))
    assert transposer.write(0, anchor, out) == 3 and np.isfinite(out).all()
    message = f"NaN on a sub-basin source cell read by storm 0 at placement {reads_nan}"
    with pytest.raises(ValueError, match=message):
        transposer.write(0, reads_nan, out)
    with pytest.raises(ValueError, match=message):
        transposer.write_many(0, np.array([anchor, reads_nan]), np.empty((2, 3, transposer.sub_basin_count)))
    with pytest.raises(ValueError, match=f"watershed box cell read by storm 0 at placement {reads_nan}"):
        transposer.grid(0, reads_nan)
    assert np.isfinite(transposer.grid(0, anchor)).all()
    unadjusted = TemperatureTransposer(basin.kernels, basin.temperature)
    assert unadjusted.write(0, reads_nan, out) == 3  # the terrain is not read without an adjustment


def _recipe(basin: Basin):
    """A uniform-design recipe on a one-day window of the basin catalog."""
    grid = GridDeclaration(1.0, 24, 1.0, antecedent_offset_steps=6, unit_system="Metric")
    return generate_sst_fixed_quota(UniformTranspositionDesign(), basin.catalog, basin.kernels, grid=grid,
                                    events_per_stratum=8, master_seed=2026)


def _units() -> ForcingUnitTable:
    """The basin's two sub-basins as forcing units."""
    return ForcingUnitTable({"unit_id": ["north", "south"], "name": ["North", "South"], "kind": ["subbasin"] * 2,
                             "area": [1.0, 1.0], "area_fraction": [0.5, 0.5], "geometry": [None] * 2,
                             "crs": [None] * 2, "declared_order": [0, 1]})


def test_recipe_member_absent_when_unused(basin: Basin) -> None:
    """Without an adjustment the declaration is unchanged; with one it records the member and the fingerprint."""
    # Arrange
    world = World()
    plain = with_temperature(_fixture_recipe(world), world.catalog, world.temperature)
    explicit = with_temperature(_fixture_recipe(world), world.catalog, world.temperature, elevation=None,
                                lapse_rate=None)
    terrain = elevation_from_array(np.zeros(world.grid.shape), world.grid, units="m", source="flat")
    none = with_temperature(_fixture_recipe(world), world.catalog, world.temperature, elevation=terrain,
                            lapse_rate=LapseRate.none())
    # Assert: the pinned declaration of the temperature tests, byte for byte.
    expected = {"application": "co-transposed", "placement": "precipitation", "statistic": "daily-mean",
                "units": "K", "antecedent_hours": 6, "days": 2, "evapotranspiration": "hamon"}
    for recipe in (plain, explicit, none):
        assert recipe.manifest.configuration["temperature"] == expected
        assert "elevation_fingerprint" not in recipe.manifest.inputs
        assert recipe.manifest.to_json_bytes() == plain.manifest.to_json_bytes()
    # Act: an adjusted declaration.
    adjusted = with_temperature(_recipe(basin), basin.catalog, basin.temperature, elevation=basin.elevation,
                                lapse_rate=MONTHLY)
    member = adjusted.manifest.configuration["temperature"]["elevation_adjustment"]
    assert member == {"method": "monthly", "lapse_rate_K_per_m": list(MONTHLY.rates),
                      "calendar": "block-day-month", "elevation_source": "linear test terrain"}
    assert adjusted.manifest.inputs["elevation_fingerprint"] == basin.elevation.fingerprint
    constant = with_temperature(_recipe(basin), basin.catalog, basin.temperature, elevation=basin.elevation,
                                lapse_rate=CONSTANT)
    assert constant.manifest.configuration["temperature"]["elevation_adjustment"]["lapse_rate_K_per_m"] == 0.0065
    assert constant.events().content_sha256 == adjusted.events().content_sha256


def test_holders_apply_the_declared_adjustment(basin: Basin) -> None:
    """materialize_temperature and temperature_event give the adjusted values of the declared rate."""
    from stochastics.apply.materialized import temperature_event

    recipe = with_temperature(_recipe(basin), basin.catalog, basin.temperature, elevation=basin.elevation,
                              lapse_rate=MONTHLY)
    forcing = materialize_temperature(recipe, basin.kernels, basin.temperature, elevation=basin.elevation,
                                      lapse_rate=MONTHLY)
    events = recipe.events()
    routed = events["status"] == 0
    for row, placement in enumerate(events["placement_index"][routed].tolist()):
        expected = transposed_temperature(basin.kernels, basin.temperature, 0, placement,
                                          elevation=basin.elevation, lapse_rate=MONTHLY)
        assert np.array_equal(forcing.kelvin[row, :3], expected)
    field = temperature_event(recipe, 0, basin.kernels, basin.temperature, _units(), elevation=basin.elevation,
                              lapse_rate=MONTHLY)
    first = transposed_temperature(basin.kernels, basin.temperature, int(events["storm_index"][0]),
                                   int(events["placement_index"][0]), elevation=basin.elevation,
                                   lapse_rate=MONTHLY)
    np.testing.assert_array_equal(field.values, first.T)
    assert field.metadata["source_fingerprints"]["elevation"] == basin.elevation.fingerprint


def test_fingerprint_mismatch_refused(basin: Basin) -> None:
    """A holder refuses another elevation, another rate, or no adjustment where the recipe declares one."""
    from stochastics.apply.materialized import temperature_event

    recipe = with_temperature(_recipe(basin), basin.catalog, basin.temperature, elevation=basin.elevation,
                              lapse_rate=CONSTANT)
    other = elevation_from_array(_linear_terrain() + 1.0, basin.grid, units="m", source="linear test terrain")
    with pytest.raises(ValueError, match="declares elevation"):
        materialize_temperature(recipe, basin.kernels, basin.temperature, elevation=other, lapse_rate=CONSTANT)
    with pytest.raises(ValueError, match="declares elevation"):
        materialize_temperature(recipe, basin.kernels, basin.temperature)
    with pytest.raises(ValueError, match="lapse rate"):
        materialize_temperature(recipe, basin.kernels, basin.temperature, elevation=basin.elevation,
                                lapse_rate=MONTHLY)
    with pytest.raises(ValueError, match="elevation"):
        temperature_event(recipe, 0, basin.kernels, basin.temperature, _units(), elevation=other,
                          lapse_rate=CONSTANT)
    with pytest.raises(ValueError, match="elevation"):
        temperature_event(recipe, 0, basin.kernels, basin.temperature, _units())
    plain = with_temperature(_recipe(basin), basin.catalog, basin.temperature)
    with pytest.raises(ValueError, match="elevation"):
        temperature_event(plain, 0, basin.kernels, basin.temperature, _units(), elevation=basin.elevation,
                          lapse_rate=CONSTANT)
    with pytest.raises(RecipeValidationError, match="catalog's grid"):
        stray = elevation_from_array(np.zeros((ROWS, COLUMNS + 1)),
                                     Grid(0.0, 0.0, CELL, CELL, rows=ROWS, columns=COLUMNS + 1, crs="EPSG:5070"),
                                     units="m", source="elsewhere")
        with_temperature(_recipe(basin), basin.catalog, basin.temperature, elevation=stray, lapse_rate=CONSTANT)


def test_dss_grid_round_trip(basin: Basin, tmp_path: Path) -> None:
    """One event's adjusted daily grids on a 2 by 3 box are written as DEG C records and read back to binary32."""
    pytest.importorskip("hecdss")
    pytest.importorskip("pyproj")
    from hecdss import HecDss

    from stochastics.exports.dss import write_transposed_temperature_grids

    rng = np.random.default_rng(5)
    field = rng.uniform(255.0, 295.0, (3, ROWS, COLUMNS)).astype(np.float32)
    rough = Basin(field, rng.uniform(100.0, 2500.0, (ROWS, COLUMNS)), wide=True)
    recipe = with_temperature(_recipe(rough), rough.catalog, rough.temperature, elevation=rough.elevation,
                              lapse_rate=MONTHLY)
    events = recipe.events()
    event = int(events["event_index"][0])
    path = tmp_path / "temperature.dss"
    written = write_transposed_temperature_grids(path, recipe, rough.kernels, rough.temperature,
                                                 elevation=rough.elevation, lapse_rate=MONTHLY, event_ids=[event],
                                                 area_name="Basin")
    assert written == (f"/SHG4K/BASIN/TEMPERATURE/31JAN2016:0000/31JAN2016:2400/EVENT{event}/",
                       f"/SHG4K/BASIN/TEMPERATURE/01FEB2016:0000/01FEB2016:2400/EVENT{event}/",
                       f"/SHG4K/BASIN/TEMPERATURE/02FEB2016:0000/02FEB2016:2400/EVENT{event}/")
    expected = transposed_temperature_grid(rough.kernels, rough.temperature, int(events["storm_index"][0]),
                                           int(events["placement_index"][0]), elevation=rough.elevation,
                                           lapse_rate=MONTHLY)
    HecDss.set_global_debug_level(1)
    dss = HecDss(str(path))
    try:
        for day, pathname in enumerate(written):
            record = dss.get(pathname)
            assert record.dataUnits == "DEG C" and record.data_type == 0 and record.isInterval == 0
            assert (record.lowerLeftCellX, record.lowerLeftCellY) == (3, 2)
            assert (record.numberOfCellsX, record.numberOfCellsY) == (3, 2)  # columns, rows of a 2 by 3 box
            cells = np.asarray(record.data, dtype=np.float32).reshape(2, 3)
            assert np.array_equal(cells, (expected[day] - 273.15).astype(np.float32))
    finally:
        dss.close()
    with pytest.raises(FileExistsError):
        write_transposed_temperature_grids(path, recipe, rough.kernels, rough.temperature,
                                           elevation=rough.elevation, lapse_rate=MONTHLY, event_ids=[event])
    with pytest.raises(ValueError, match="declares elevation"):
        write_transposed_temperature_grids(tmp_path / "other.dss", recipe, rough.kernels, rough.temperature,
                                           elevation=Basin().elevation, lapse_rate=MONTHLY)


def test_filled_months_carried_by_the_member(basin: Basin) -> None:
    """A monthly table with filled months is declared with them, and the holder needs the same table."""
    filled = LapseRate.monthly([JANUARY, FEBRUARY] + [0.005] * 10, filled_months=[3])
    recipe = with_temperature(_recipe(basin), basin.catalog, basin.temperature, elevation=basin.elevation,
                              lapse_rate=filled)
    member = recipe.manifest.configuration["temperature"]["elevation_adjustment"]
    assert member["filled_months"] == [3]
    forcing = materialize_temperature(recipe, basin.kernels, basin.temperature, elevation=basin.elevation,
                                      lapse_rate=filled)
    assert forcing.kelvin.shape[0] > 0
    with pytest.raises(ValueError, match="lapse rate"):
        materialize_temperature(recipe, basin.kernels, basin.temperature, elevation=basin.elevation,
                                lapse_rate=MONTHLY)


def test_december_to_january_crossing() -> None:
    """A block from 31 December into January uses December's rate on day 0 and January's after, lumped and gridded."""
    # Arrange
    rates = LapseRate.monthly([JANUARY] + [0.005] * 10 + [0.0031])
    crossing = Basin(start=datetime(2015, 12, 31, 6))
    placement = next(p for p in crossing.kernels.valid_placements(0).tolist() if crossing.shift(p) == (-1, 1))
    # Act
    lumped = transposed_temperature(crossing.kernels, crossing.temperature, 0, placement,
                                    elevation=crossing.elevation, lapse_rate=rates)
    grid = transposed_temperature_grid(crossing.kernels, crossing.temperature, 0, placement,
                                       elevation=crossing.elevation, lapse_rate=rates)
    # Assert: the source is 37 m lower and 11 m higher, a rise of 26 m to the watershed, so it cools.
    assert crossing.temperature.block_start(0) == datetime(2015, 12, 31)
    for values in (lumped, grid):
        np.testing.assert_allclose(values[0] - 280.0, -0.0031 * 26.0, rtol=1e-12)
        np.testing.assert_allclose(values[1:] - 280.0, -JANUARY * 26.0, rtol=1e-12)


def test_undeclared_adjustment_refused(basin: Basin, tmp_path: Path) -> None:
    """Every holder refuses an adjustment that the recipe does not declare."""
    plain = with_temperature(_recipe(basin), basin.catalog, basin.temperature)
    with pytest.raises(ValueError, match="declares no elevation adjustment"):
        materialize_temperature(plain, basin.kernels, basin.temperature, elevation=basin.elevation,
                                lapse_rate=CONSTANT)
    pytest.importorskip("hecdss")
    pytest.importorskip("pyproj")
    from stochastics.exports.dss import write_transposed_temperature_grids

    with pytest.raises(ValueError, match="declares no elevation adjustment"):
        write_transposed_temperature_grids(tmp_path / "plain.dss", plain, basin.kernels, basin.temperature,
                                           elevation=basin.elevation, lapse_rate=CONSTANT)
    with pytest.raises(TypeError, match="kernels must be ResponseKernels"):
        write_transposed_temperature_grids(tmp_path / "plain.dss", plain, object(), basin.temperature)
    assert not (tmp_path / "plain.dss").exists()
