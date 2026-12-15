"""Temperature co-transposition: per-sub-basin daily means at the precipitation's placement, Hamon PET, recipes."""

from __future__ import annotations

import json
import math
from datetime import datetime

import numpy as np
import pytest
from inputs import FIXTURES_ROOT

from stochastics.apply.temperature import (
    TemperatureTransposer,
    hamon_pet,
    materialize_temperature,
    transposed_temperature,
)
from stochastics.catalog import CatalogStorm, StormCatalog
from stochastics.catalog.temperature import CatalogTemperature
from stochastics.geometry import CellWeightMask, Grid, valid_placements
from stochastics.identity import dotnet_ticks
from stochastics.recipe import GridDeclaration, RecipeValidationError
from stochastics.recipe.sst import generate_sst_fixed_quota
from stochastics.recipe.temperature import TEMPERATURE_BINDING, with_temperature
from stochastics.transposition.designs import UniformTranspositionDesign
from stochastics.transposition.kernels import ResponseKernels

FIXTURE = json.loads((FIXTURES_ROOT / "temperature.json").read_text(encoding="utf-8"))


class World:
    """The fixture's catalog, kernels and temperature blocks."""

    def __init__(self) -> None:
        g = FIXTURE["grid"]
        self.grid = Grid(g["origin_x"], g["origin_y"], g["cell_width"], g["cell_height"], rows=g["rows"],
                         columns=g["columns"], crs=g["crs_token"])
        storms, blocks = [], []
        for entry in FIXTURE["storms"]:
            shape = (entry["rows"], entry["columns"])
            rain = np.array(entry["precipitation"], dtype=np.float32).reshape((3,) + shape)
            storms.append(CatalogStorm(rain, entry["footprint_row"], entry["footprint_column"], 1.0,
                                       datetime.fromisoformat(entry["storm_date"]), entry["footprint_row"],
                                       entry["footprint_column"], 1.0, 10.0))
            blocks.append(np.array(entry["temperature"], dtype=np.float32).reshape((entry["days"],) + shape))
        self.catalog = StormCatalog(self.grid, storms, 10.0, 3.0, 3.0)
        self.blocks = blocks

        def mask(document: dict) -> CellWeightMask:
            return CellWeightMask(self.grid, document["cells"], document["weights"], float(sum(document["weights"])))

        self.sub_basins = [mask(entry) for entry in FIXTURE["sub_basins"]]
        self.kernels = ResponseKernels(self.catalog, mask(FIXTURE["watershed"]),
                                       valid_placements(mask(FIXTURE["watershed"]), mask(FIXTURE["domain"])),
                                       self.sub_basins).prepare()
        self.temperature = CatalogTemperature.from_arrays(self.catalog, blocks,
                                                          antecedent_hours=FIXTURE["antecedent_hours"],
                                                          days=FIXTURE["days"])


@pytest.fixture(scope="module")
def world() -> World:
    """The fixture world."""
    return World()


def _oracle(world: World, storm_index: int, placement: int) -> np.ndarray:
    """The triple loop: day, sub-basin, then cells in mask order, summed from 0.0 and divided by the weight sum."""
    storm = world.catalog.storms[storm_index]
    block = world.blocks[storm_index]
    region = world.kernels.placement_region
    columns = world.grid.columns
    dr = placement // columns - region.anchor_row
    dc = placement % columns - region.anchor_column
    out = np.empty((block.shape[0], len(world.sub_basins)))
    for s, mask in enumerate(world.sub_basins):
        weight_sum = 0.0
        for weight in mask.weights.tolist():
            weight_sum += weight
        for d in range(block.shape[0]):
            total = 0.0
            for cell, weight in zip(mask.cell_indices.tolist(), mask.weights.tolist()):
                r, c = cell // columns + dr - storm.footprint_row, cell % columns + dc - storm.footprint_column
                total += weight * float(block[d, r, c])
            out[d, s] = total / weight_sum
    return out


def test_daily_means_equal_the_triple_loop_at_every_valid_placement(world: World) -> None:
    """Bit for bit at every placement of every storm (the precipitation's placement set)."""
    # Arrange
    transposer = TemperatureTransposer(world.kernels, world.temperature)
    out = np.empty((3, 2))
    for j in range(len(world.catalog.storms)):
        for placement in world.kernels.valid_placements(j).tolist():
            # Act
            days = transposer.write(j, placement, out)
            # Assert
            expected = _oracle(world, j, placement)
            assert days == expected.shape[0]
            assert np.array_equal(out[:days].view(np.uint64), expected.view(np.uint64))
            assert np.isnan(out[days:]).all()


def test_a_placement_outside_the_footprint_is_refused(world: World) -> None:
    """The footprint test of the precipitation kernels applies to the temperature."""
    with pytest.raises(ValueError, match="outside its footprint"):
        transposed_temperature(world.kernels, world.temperature, 1, 0)


def _hamon_scalar(kelvin: float, latitude: float, doy: int, coefficient: float = 0.0055) -> float:
    """A scalar transcription of Hamon's daily PET (Hamon 1961): saturated vapour density from the Tetens pressure,
    the day length from the declination and the latitude, in inches a day from the temperature in degrees Celsius."""
    celsius = kelvin - 273.15
    if celsius <= 0.0:
        return 0.0
    declination = 23.45 * math.pi / 180.0 * math.sin(2.0 * math.pi * (284.0 + doy) / 365.0)
    cos_omega = -math.tan(latitude * math.pi / 180.0) * math.tan(declination)
    day_length = 24.0 if cos_omega <= -1.0 else 0.0 if cos_omega >= 1.0 else 24.0 * math.acos(cos_omega) / math.pi
    saturation = 6.108 * math.exp(17.27 * celsius / (celsius + 237.3))
    density = 216.7 * saturation / (celsius + 273.15)
    relative = day_length / 12.0
    return coefficient * relative * relative * density


def test_hamon_pet_follows_the_scalar_formula_on_real_calendar_days() -> None:
    """Leap-year days of year, the freezing cutoff, NaN propagation and millimetres."""
    # Arrange: a window from 2016-02-27T18:00 crosses 29 February (day 60) and 1 March (day 61)
    kelvin = np.array([[[290.0, 250.0], [300.5, 273.15], [np.nan, 280.0]]])
    start = np.array([dotnet_ticks(datetime(2016, 2, 27, 18))])
    latitudes = [32.75, 66.9]
    # Act
    inches = hamon_pet(kelvin, start, latitudes)
    millimetres = hamon_pet(kelvin, start, latitudes, unit_system="Metric")
    # Assert
    for day, doy in enumerate((58, 59, 60)):
        for s, latitude in enumerate(latitudes):
            value = kelvin[0, day, s]
            if math.isnan(value):
                assert math.isnan(inches[0, day, s])
                continue
            assert inches[0, day, s] == pytest.approx(_hamon_scalar(value, latitude, doy), rel=1e-15, abs=0.0)
    assert inches[0, 0, 1] == 0.0 and inches[0, 1, 1] == 0.0  # at or below freezing
    assert np.allclose(millimetres, inches * 25.4, equal_nan=True, rtol=0.0, atol=0.0)


def _recipe(world: World, window_steps: int = 48):
    """A uniform-design recipe of the fixture catalog on a two-day window (storm 1 holds two days)."""
    design = UniformTranspositionDesign()
    grid = GridDeclaration(1.0, window_steps, 1.0, antecedent_offset_steps=6, unit_system="USCustomary")
    return generate_sst_fixed_quota(design, world.catalog, world.kernels, grid=grid, events_per_stratum=40,
                                    master_seed=2026)


def test_a_recipe_declares_its_temperature_without_changing_a_decision(world: World) -> None:
    """with_temperature records the application and the fingerprint; the events hash as before."""
    # Arrange
    plain = _recipe(world)
    # Act
    warm = generate_sst_fixed_quota(UniformTranspositionDesign(), world.catalog, world.kernels,
                                    grid=plain.manifest.grid, events_per_stratum=40, master_seed=2026,
                                    temperature=world.temperature)
    # Assert
    assert warm.events().content_sha256 == plain.events().content_sha256
    declared = warm.manifest.configuration["temperature"]
    assert declared == {"application": "co-transposed", "placement": "precipitation", "statistic": "daily-mean",
                        "units": "K", "antecedent_hours": 6, "days": 2, "evapotranspiration": "hamon"}
    assert warm.manifest.inputs["temperature_fingerprint"] == world.temperature.fingerprint
    assert "temperature" not in plain.manifest.configuration


def test_materialization_returns_each_routed_events_transposed_temperature(world: World) -> None:
    """The adapter equals the triple loop at every routed event's storm and placement, and its PET the Hamon law."""
    # Arrange
    recipe = with_temperature(_recipe(world), world.catalog, world.temperature)
    # Act
    forcing = materialize_temperature(recipe, world.kernels, world.temperature, latitudes=FIXTURE["latitudes"])
    # Assert
    events = recipe.events()
    routed = events["status"] == 0
    assert np.array_equal(forcing.event_index, events["event_index"][routed])
    for row, (j, p) in enumerate(zip(events["storm_index"][routed].tolist(),
                                     events["placement_index"][routed].tolist())):
        expected = _oracle(world, j, p)
        days = expected.shape[0]
        assert forcing.days[row] == days
        assert np.array_equal(forcing.kelvin[row, :days].view(np.uint64), expected.view(np.uint64))
        assert forcing.block_start_ticks[row] == world.temperature.block_start_ticks()[j]
    assert forcing.pet_units == "in/day" and forcing.pet.shape == forcing.kelvin.shape
    assert np.allclose(forcing.degrees("Metric"), forcing.kelvin - 273.15, equal_nan=True)


def test_temperature_that_does_not_cover_the_window_is_refused(world: World) -> None:
    """The antecedent offset must match and every routed storm must hold the window's days."""
    # Arrange
    recipe = _recipe(world)
    other = CatalogTemperature.from_arrays(world.catalog, world.blocks, antecedent_hours=0, days=3)
    # Act and Assert
    with pytest.raises(RecipeValidationError, match="start 0 h before") as error:
        with_temperature(recipe, world.catalog, other)
    assert error.value.code == TEMPERATURE_BINDING
    with pytest.raises(RecipeValidationError, match="fewer days of temperature than their windows span"):
        with_temperature(_recipe(world, 72), world.catalog, world.temperature)  # storm 1 holds 2 days
    with pytest.raises(ValueError, match="declares temperature"):
        declared = generate_sst_fixed_quota(UniformTranspositionDesign(), world.catalog, world.kernels,
                                            grid=GridDeclaration(1.0, 48, 1.0, antecedent_offset_steps=6),
                                            events_per_stratum=10, master_seed=1, temperature=world.temperature)
        materialize_temperature(declared, world.kernels, other)


def test_the_fixture_cases_replay_the_independent_oracle() -> None:
    """Each fixture case's daily means equal the triple loop bit for bit and its PET the scalar Hamon transcription.

    The fixture's cases name storm and placement pairs; the means are summed by ``_oracle`` (cells in mask order from
    0.0, divided by the weight sum) and the PET follows ``_hamon_scalar`` on each event's real days of year.
    """
    world = World()
    transposer = TemperatureTransposer(world.kernels, world.temperature)
    for case in FIXTURE["cases"]:
        out = np.empty((len(case["events"]), FIXTURE["days"], 2))
        for row, event in enumerate(case["events"]):
            days = transposer.write(event["storm"], event["placement"], out[row])
            expected = _oracle(world, event["storm"], event["placement"])
            assert days == expected.shape[0]
            assert np.array_equal(out[row, :days].view(np.uint64), expected.view(np.uint64))
            assert np.isnan(out[row, days:]).all()
        starts = np.array([dotnet_ticks(datetime.fromisoformat(FIXTURE["block_starts"][event["storm"]]))
                           for event in case["events"]])
        ours = hamon_pet(out, starts, FIXTURE["latitudes"], coefficient=FIXTURE["coefficient"])
        for row, event in enumerate(case["events"]):
            first = datetime.fromisoformat(FIXTURE["block_starts"][event["storm"]]).timetuple().tm_yday
            for day in range(FIXTURE["days"]):
                for s, latitude in enumerate(FIXTURE["latitudes"]):
                    value = out[row, day, s]
                    if math.isnan(value):
                        assert math.isnan(ours[row, day, s])
                        continue
                    hamon = _hamon_scalar(value, latitude, first + day, FIXTURE["coefficient"])
                    assert ours[row, day, s] == pytest.approx(hamon, rel=1e-12, abs=0.0)


def test_hamon_pet_at_the_equinox_follows_the_tabulated_saturated_vapour_density() -> None:
    """At day 81 the declination is zero, so the day is 12 h at every latitude and PET = k * rho_sat.

    The saturated water-vapour density at 20 deg C is 17.30 g/m^3 (CRC Handbook of Chemistry and Physics, vapour
    pressure of water, 23.39 hPa, over R_v T); Hamon's 0.0055 in/day per g/m^3 gives 0.0952 in/day. The formula's
    Tetens saturation pressure agrees with the table to 0.2 %.
    """
    kelvin = np.array([[[293.15, 293.15]]])
    start = np.array([dotnet_ticks(datetime(2015, 3, 22))])  # day 81 of a common year
    inches = hamon_pet(kelvin, start, [0.0, 47.5])
    np.testing.assert_allclose(inches, 0.0055 * 17.30, rtol=2e-3, atol=0.0)
    assert inches[0, 0, 0] == pytest.approx(inches[0, 0, 1], rel=1e-12)  # the declination is zero to rounding


def test_many_placements_equal_one_placement_at_a_time(world: World) -> None:
    """write_many runs the same sums as write, placement by placement, and refuses a placement off the footprint."""
    # Arrange
    transposer = TemperatureTransposer(world.kernels, world.temperature)
    placements = world.kernels.valid_placements(1)
    many = np.empty((placements.size, 3, 2))
    # Act
    days = transposer.write_many(1, placements, many)
    # Assert
    single = np.empty((3, 2))
    for row, placement in enumerate(placements.tolist()):
        transposer.write(1, placement, single)
        assert np.array_equal(many[row], single, equal_nan=True)
    assert days == 2 and np.isnan(many[:, 2]).all()
    with pytest.raises(ValueError, match="outside its footprint"):
        transposer.write_many(1, np.array([placements[0], 0]), np.empty((2, 3, 2)))



def test_in_memory_temperature_owns_fingerprinted_bytes() -> None:
    """Caller mutation cannot change catalog temperatures behind their stored fingerprint."""
    local = World()
    expected = local.temperature.block(0).copy()
    fingerprint = local.temperature.fingerprint
    local.blocks[0][...] += 20.0
    np.testing.assert_array_equal(local.temperature.block(0), expected)
    assert local.temperature.fingerprint == fingerprint
    assert not np.shares_memory(local.blocks[0], local.temperature.block(0))
    with pytest.raises(ValueError, match="read-only"):
        local.temperature.block(0)[0, 0, 0] = 0.0
