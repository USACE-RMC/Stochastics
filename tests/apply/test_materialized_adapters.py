"""Dense adapters must preserve the original kernels and refuse missing identities."""

import numpy as np
import pytest


def test_sst_replays_original_placement_without_resampling():
    from stochastics.apply.materialized import sst_event
    from stochastics.recipe import ForcingUnitTable
    from apply.test_temperature_apply import World, _recipe
    world = World()
    recipe = _recipe(world)
    units = ForcingUnitTable({"unit_id": ["north", "south"], "name": ["North", "South"],
        "kind": ["subbasin"] * 2, "area": [1., 1.], "area_fraction": [.5, .5],
        "geometry": [None] * 2, "crs": [None] * 2, "declared_order": [0, 1]})
    field = sst_event(recipe, 0, world.kernels, units, depth_units="in")
    expected = np.empty((2, 48))
    row = recipe.events()
    for unit in range(2):
        world.kernels.write_transposed_hyetograph(int(row["storm_index"][0]), int(row["placement_index"][0]),
            unit, float(row["multiplier"][0]), expected[unit], 6)
    np.testing.assert_array_equal(field.values, expected)
    with pytest.raises(ValueError, match="units"):
        sst_event(recipe, 0, world.kernels, units, depth_units="mm")


def test_volume_replays_original_kernel():
    from stochastics.apply.materialized import volume_event
    from stochastics.apply.hydrograph import write_volume_event
    from recipe.test_volume_generator import generate, prepared
    recipe, patterns = generate(), prepared()
    expected = np.empty(4)
    write_volume_event(recipe, 0, patterns, expected)
    np.testing.assert_array_equal(volume_event(recipe, 0, patterns).values[0], expected)


def test_chain_preserves_gathered_indices_and_explicit_units():
    from stochastics.apply.materialized import chain_group
    from stochastics.apply.chains import gather_chain
    from stochastics.hydrograph_preparation import primary_source_units
    from apply.test_chain_apply import coded_record, continuous
    recipe, record = continuous(), coded_record()
    field = chain_group(recipe, 0, record, "flow", primary_source_units("flow"), variable="flow")
    expected = gather_chain(recipe, record, 0, names="flow")
    np.testing.assert_array_equal(field.values[0], expected.values["flow"])
    assert field.metadata["source_fingerprints"]["record"] == record.fingerprint()
    assert field.metadata["provenance"]["group_events"] == expected.group.event_indices.tolist()
    with pytest.raises(ValueError, match="budget"):
        chain_group(recipe, 0, record, "flow", primary_source_units("flow"), variable="flow", max_bytes=1)


def test_changed_chain_decisions_are_refused_on_both_readers(tmp_path):
    from dataclasses import replace
    from stochastics.recipe import ChainTable
    from stochastics.apply.materialized import chain_group
    from stochastics.contracts.materialized import MaterializedForcing
    from stochastics.exports.materialized import write_netcdf, read_netcdf
    from stochastics.hydrograph_preparation import primary_source_units
    from apply.test_chain_apply import coded_record, continuous
    recipe, record = continuous(), coded_record()
    field = chain_group(recipe, 0, record, "flow", primary_source_units("flow"), variable="flow")
    columns = {name: array.copy() for name, array in recipe.chains.columns.items()}
    indices = columns["source_index"][0].copy()
    indices[0] += 1
    columns["source_index"][0] = indices
    changed = replace(recipe, chains=ChainTable(columns))
    assert changed.fingerprint == recipe.fingerprint
    changed_field = chain_group(changed, 0, record, "flow", primary_source_units("flow"), variable="flow")
    assert changed_field.values[0, 0] != field.values[0, 0]
    archive = field.write(tmp_path / "chain.npz")
    netcdf = write_netcdf(field, tmp_path / "chain.nc")
    for check in (field.validate_recipe, lambda r: MaterializedForcing.read(archive, recipe=r),
                  lambda r: read_netcdf(netcdf, recipe=r)):
        with pytest.raises(ValueError, match="identity"):
            check(changed)


def test_copula_and_seasonal_secondary_replay():
    from stochastics.apply.materialized import secondary_event
    from stochastics.apply.secondaries import write_copula_secondary_event, write_seasonal_secondary_event
    from stochastics.hydrograph_preparation import primary_source_units
    from apply.test_secondary_apply import _recipe, _prepared, COPULA, CREEK
    recipe, record = _recipe()
    event = int(recipe.events()["event_index"][recipe.events()["status"] == 0][0])
    patterns = _prepared()
    expected = np.empty(recipe.manifest.grid.window_steps)
    write_copula_secondary_event(recipe, event, COPULA, patterns, expected)
    field = secondary_event(recipe, event, COPULA, patterns=patterns)
    np.testing.assert_array_equal(field.values[0], expected)
    series = record.features[:, 0].copy()
    write_seasonal_secondary_event(recipe, event, CREEK, series, expected, record=record)
    field = secondary_event(recipe, event, CREEK, record=record, series=series,
                            forcing_units=primary_source_units("creek"))
    np.testing.assert_array_equal(field.values[0], expected)
    with pytest.raises(ValueError, match="record"):
        secondary_event(recipe, event, CREEK, series=series, forcing_units=primary_source_units("creek"))


def test_temperature_has_original_daily_support_and_no_padding():
    from stochastics.apply.materialized import temperature_event
    from stochastics.apply.temperature import transposed_temperature
    from stochastics.recipe.temperature import with_temperature
    from stochastics.recipe import ForcingUnitTable
    from apply.test_temperature_apply import World, _recipe
    world = World()
    recipe = with_temperature(_recipe(world), world.catalog, world.temperature)
    units = ForcingUnitTable({"unit_id": ["north", "south"], "name": ["North", "South"],
        "kind": ["subbasin"] * 2, "area": [1., 1.], "area_fraction": [.5, .5],
        "geometry": [None] * 2, "crs": [None] * 2, "declared_order": [0, 1]})
    field = temperature_event(recipe, 0, world.kernels, world.temperature, units)
    row = recipe.events()
    expected = transposed_temperature(world.kernels, world.temperature, int(row["storm_index"][0]),
                                     int(row["placement_index"][0]))
    np.testing.assert_array_equal(field.values, expected.T)
    assert np.all(np.diff(field.time_bounds, axis=1) == 864000000000)
    assert field.metadata["units"] == "K"


def test_rainfall_values_are_labelled_with_period_ending_intervals():
    from stochastics.apply.materialized import rainfall_event
    from recipe.test_rainfall_generator import generate, prepared
    recipe, patterns = generate(), prepared()
    start = int(recipe.events()["event_start"][0])
    hour = 36000000000
    field = rainfall_event(recipe, 0, patterns)
    steps = recipe.manifest.grid.window_steps
    # Value i is the depth over the interval ending i steps after the event start; value 0 is the start instant.
    np.testing.assert_array_equal(field.time_bounds[:, 1], start + np.arange(steps, dtype=np.int64) * hour)
    np.testing.assert_array_equal(field.time_bounds[:, 0], start + np.arange(-1, steps - 1, dtype=np.int64) * hour)
    assert field.values[0, 0] == 0.0


def test_sst_values_keep_the_storm_first_hour_after_the_antecedent_offset():
    from stochastics.apply.materialized import sst_event
    from stochastics.recipe import ForcingUnitTable
    from apply.test_temperature_apply import World, _recipe
    world = World()
    recipe = _recipe(world)
    units = ForcingUnitTable({"unit_id": ["north", "south"], "name": ["North", "South"],
        "kind": ["subbasin"] * 2, "area": [1., 1.], "area_fraction": [.5, .5],
        "geometry": [None] * 2, "crs": [None] * 2, "declared_order": [0, 1]})
    field = sst_event(recipe, 0, world.kernels, units, depth_units="in")
    start = int(recipe.events()["event_start"][0])
    offset, hour = recipe.manifest.grid.antecedent_offset_steps, 36000000000
    # A model writes the storm's first hour at index offset + 1, the interval ending (offset + 1) steps after the
    # window start; the materialized value at offset carries that same interval.
    assert tuple(field.time_bounds[offset]) == (start + offset * hour, start + (offset + 1) * hour)


def test_a_single_quantile_event_is_its_pattern_scaled_like_a_rainfall_frequency_one():
    # Both rainfall designs store one pattern and one scale factor per event; the single-quantile recipe is
    # materialized by the same kernel.
    from pynumerics.distributions import GeneralizedExtremeValue
    from stochastics.apply.materialized import rainfall_event
    from stochastics.frequency.curve import FrequencyCurve
    from stochastics.patterns import PreparedStormPatterns
    from stochastics.recipe import ForcingUnitTable, GridDeclaration
    from stochastics.recipe.single_quantile import generate_rainfall_single_quantile

    grid = GridDeclaration(1.0, 4, 2.0)
    units = ForcingUnitTable({"unit_id": ["upper"], "name": ["Upper"], "kind": ["subbasin"], "area": [10.0],
                              "area_fraction": [1.0], "geometry": [None], "crs": [None], "declared_order": [0]})
    data = PreparedStormPatterns(grid, units, [[[1.0, 1.0, 0.0, 0.0]], [[0.5, 1.5, 0.5, 0.0]]],
                                 pattern_keys=["a", "b"], weights=[1.0, 2.0], eligible_months=[[True] * 12] * 2)
    curve = FrequencyCurve.from_distribution(GeneralizedExtremeValue(2.2, 0.5, -0.1), "PrecipitationDepth",
                                             "USCustomary", 2.0, "BasinAverage")
    recipe = generate_rainfall_single_quantile(curve=curve, aep=1e-2, realizations=100, patterns=data.summary,
                                               grid=data.grid, master_seed=4242, mode="PointEstimate",
                                               units=data.units)
    events = recipe.events()
    assert int(events["pattern_id"][0]) != int(events["pattern_id"][57])  # both patterns are exercised
    for index in (0, 57):
        field = rainfall_event(recipe, index, data)
        pattern, factor = int(events["pattern_id"][index]), float(events["scale_factor"][index])
        # The event's rainfall is its stored pattern times its stored scale factor, step by step.
        np.testing.assert_allclose(field.values[0], np.asarray(data.values[pattern][0]) * factor, rtol=0, atol=1e-12)

    unbound = generate_rainfall_single_quantile(curve=curve, aep=1e-2, realizations=100, patterns=data.summary,
                                                grid=data.grid, master_seed=4242, mode="PointEstimate")
    with pytest.raises(ValueError, match="no forcing-unit table"):
        rainfall_event(unbound, 0, data)
