"""Consumer behavior of point-estimate Mode 2 decisions and prepared-pattern application."""

from dataclasses import replace

import numpy as np
import pytest

from stochastics.frequency.curve import FrequencyCurve
from pynumerics.distributions import Uniform
from stochastics.recipe import ForcingUnitTable, GridDeclaration, RandomSlotTable, RecipeValidationError
from stochastics.sampling.stratify import MagnitudeStratification


def prepared():
    """One unit, one two-hour pulse; the independently known peak is two inches."""
    from stochastics.patterns import PreparedStormPatterns

    grid = GridDeclaration(1.0, 4, 2.0)
    units = ForcingUnitTable({
        "unit_id": ["upper"], "name": ["Upper"], "kind": ["subbasin"],
        "area": [10.0], "area_fraction": [1.0], "geometry": [None], "crs": [None],
        "declared_order": [0],
    })
    return PreparedStormPatterns(grid, units, [[[0.0, 1.0, 1.0, 0.0]]],
                                 pattern_keys=["pulse"], weights=[1.0],
                                 eligible_months=[[True] * 12])


def generate(**changes):
    """A literal two-bin configuration with a certain uniform depth curve."""
    from stochastics.recipe.rainfall import generate_rainfall_frequency

    data = prepared()
    kwargs = dict(curve=FrequencyCurve.from_distribution(
        Uniform(10.0, 20.0), "PrecipitationDepth", "USCustomary", 2.0),
        magnitude=MagnitudeStratification(.1, .9, 2, "uniform", "midpoint"),
        grid=data.grid, patterns=data.summary, units=data.units,
        events_per_bin=2, master_seed=12345, seasonality=[0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0])
    kwargs.update(changes)
    return generate_rainfall_frequency(**kwargs)


def test_point_recipe_has_actual_magnitudes_calendar_weights_and_identity():
    recipe = generate()
    events = recipe.events()
    np.testing.assert_array_equal(events["weight"], [.25] * 4)
    np.testing.assert_array_equal(events["month"], [6] * 4)
    np.testing.assert_array_equal(events["event_start"], [631281600000000000] * 4)
    np.testing.assert_array_equal(events["magnitude"], [13., 13., 17., 17.])
    np.testing.assert_array_equal(events["target"], [13., 13., 17., 17.])
    np.testing.assert_array_equal(events["scale_factor"], [6.5, 6.5, 8.5, 8.5])
    assert recipe.manifest.inputs["pattern_table_sha256"] == recipe.patterns.content_sha256
    assert recipe.manifest.inputs["unit_table_fingerprint"] == recipe.units.content_sha256
    assert recipe.manifest.seeds.master_seed == 12345


def test_skip_threshold_keeps_mass_and_does_not_shift_later_draws():
    baseline = generate()
    skipped = generate(magnitude=MagnitudeStratification(.1, .9, 2, "uniform", "midpoint", .5))
    np.testing.assert_array_equal(skipped.events()["status"], [1, 1, 0, 0])
    for column in ("weight", "nonexceedance", "target", "pattern_id", "month"):
        np.testing.assert_array_equal(skipped.events()[column], baseline.events()[column])


def test_slot_groups_share_draws_and_content_edit_changes_only_its_stream():
    names = ["StartingPool:a#0", "StartingPool:b#0", "ReservoirUncertainty:c#0"]
    slots = RandomSlotTable({"slot": names, "kind": ["uniform", "uniform", "seed"],
                             "cadence": ["event"] * 3, "group": ["StartingPools", "StartingPools", None],
                             "row_count": [-1] * 3, "row_weights": [[], [], []]})
    recipe = generate(slots=slots)
    events = recipe.events()
    np.testing.assert_array_equal(events[f"u__{names[0]}"], events[f"u__{names[1]}"])
    edited = RandomSlotTable({**slots.columns, "slot": names[:2] + ["ReservoirUncertainty:d#0"]})
    changed = generate(slots=edited).events()
    np.testing.assert_array_equal(events["target"], changed["target"])
    assert not np.array_equal(events[f"seed__{names[2]}"], changed["seed__ReservoirUncertainty:d#0"])


def test_slot_group_cannot_alias_an_independent_stream():
    slots = RandomSlotTable({"slot": ["StartingPools", "reservoir"], "kind": ["seed", "uniform"],
                            "cadence": ["event"] * 2, "group": [None, "StartingPools"],
                            "row_count": [-1] * 2, "row_weights": [[], []]})
    with pytest.raises(ValueError, match="group.*slot"):
        generate(slots=slots)


def test_manifest_records_the_actual_numerics_assembly():
    from pynumerics import numerics_identity

    recipe = generate()
    native = numerics_identity()
    assert recipe.manifest.numerics_version == native.version
    assert recipe.manifest.inputs["numerics_assembly_sha256"] == native.sha256


def test_holder_configuration_hash_is_persisted_or_refused_explicitly():
    assert generate(model_configuration_hash="a" * 64).manifest.inputs["model_configuration_hash"] == "a" * 64
    assert "model_configuration_hash" not in generate().manifest.inputs
    for invalid in ("", "x" * 64, "A" * 64, True):
        with pytest.raises((TypeError, ValueError), match="model_configuration_hash"):
            generate(model_configuration_hash=invalid)


@pytest.mark.parametrize("changes,match", [
    ({"mode": "Bayesian"}, "mode"),
    ({"mode": "FullUncertainty"}, "realizations"),
    ({"mode": "Predictive", "realizations": 4}, "realizations"),
    ({"seasonality": [0] * 12}, "seasonality"),
    ({"events_per_bin": True}, "events_per_bin"),
    ({"master_seed": 2**40}, "master_seed"),
    ({"scaling_mode": "automatic"}, "scaling_mode"),
])
def test_unsupported_or_invalid_generator_inputs_refuse(changes, match):
    with pytest.raises((ValueError, TypeError), match=match):
        generate(**changes)


def test_curve_units_duration_and_quantity_are_not_reinterpreted():
    for variable, units, duration in [("Volume", "USCustomary", 2.),
                                      ("PrecipitationDepth", "Metric", 2.),
                                      ("PrecipitationDepth", "USCustomary", 24.)]:
        curve = FrequencyCurve.from_distribution(Uniform(10., 20.), variable, units, duration)
        with pytest.raises(ValueError, match="curve"):
            generate(curve=curve)


@pytest.mark.parametrize("mode,want", [("entire_pattern", [0., 6.5, 6.5, 0.]),
                                      ("peak_duration_window", [0., 6.5, 6.5, 0.])])
def test_materialization_applies_recipe_factor_without_new_draws(mode, want):
    from stochastics.apply import write_rainfall_event

    data = prepared()
    recipe = generate(scaling_mode=mode)
    output = np.full((1, 4), -99.)
    write_rainfall_event(recipe, 0, data, output)
    np.testing.assert_array_equal(output[0], want)
    np.testing.assert_array_equal(data.values[0, 0], [0., 1., 1., 0.])


def test_materialization_refuses_changed_input_grid_skips_and_wrong_destination():
    from stochastics.apply import write_rainfall_event
    from stochastics.patterns import PreparedStormPatterns

    data = prepared()
    changed = PreparedStormPatterns(data.grid, data.units, [[[0., 2., 2., 0.]]],
                                   pattern_keys=["pulse"], weights=[1.], eligible_months=[[True]*12])
    output = np.full((1, 4), -99.)
    with pytest.raises(ValueError, match="pattern"):
        write_rainfall_event(generate(), 0, changed, output)
    np.testing.assert_array_equal(output, [[-99.] * 4])
    with pytest.raises(ValueError, match="routed"):
        write_rainfall_event(generate(magnitude=MagnitudeStratification(.1, .9, 2, "uniform", "midpoint", .5)),
                             0, data, output)
    with pytest.raises((TypeError, ValueError), match="destination"):
        write_rainfall_event(generate(), 0, data, np.zeros((1, 4), dtype=np.float32))
    foreign = replace(data.grid, anchor_day_of_month=10)
    with pytest.raises(ValueError, match="grid"):
        write_rainfall_event(generate(grid=foreign), 0, data, output)


def test_prepared_pattern_owns_immutable_data_and_respects_declared_unit_order():
    from stochastics.patterns import PreparedStormPatterns

    data = prepared()
    values = np.array([[[0., 1., 1., 0.]]])
    copied = PreparedStormPatterns(data.grid, data.units, values,
                                  pattern_keys=["pulse"], weights=[1.], eligible_months=[[True]*12])
    values[0, 0, 0] = 77.
    assert copied.summary["peak_value"].tolist() == [2.]
    with pytest.raises(ValueError):
        copied.values.setflags(write=True)
    assert copied.summary["content_hash"].tolist() == data.summary["content_hash"].tolist()


def test_stored_point_mean_uses_exact_table_and_keeps_source_provenance():
    from stochastics.recipe.rainfall import StoredPointMean
    from stochastics.frequency.tabular import create_tabulated_curve
    mean = StoredPointMean([.9, .5, .1], [12., 18., 31.], 'USCustomary', 2., 'BasinAverage',
                           'a' * 64, 'b' * 64)
    recipe = generate(curve=mean)
    expected = create_tabulated_curve([.9, .5, .1], [12., 18., 31.]).inverse_cdf(recipe.events()['nonexceedance'])
    np.testing.assert_array_equal(recipe.events()['magnitude'].view(np.uint64), np.asarray(expected).view(np.uint64))
    assert recipe.manifest.inputs['frequency_point_mean'] == mean.provenance
    assert mean.provenance['source_is_uncertain'] is True
    assert recipe.manifest.inputs['frequency_curve_content_hash'] == mean.content_hash()
    for field in ('source_content_hash', 'source_ensemble_sha256'):
        changed = replace(mean, **{field: 'c' * 64})
        assert changed.content_hash() != mean.content_hash()
    with pytest.raises(ValueError, match='PointEstimate'):
        generate(curve=mean, mode='FullUncertainty')


@pytest.mark.parametrize('aeps,values', [([.9, .1], [12., float('nan')]), ([.9, .1], [12., 10.]),
                                        ([.1, .9], [12., 20.]), ([.9], [12.])])
def test_stored_point_mean_refuses_invalid_tables(aeps, values):
    from stochastics.recipe.rainfall import StoredPointMean
    with pytest.raises(ValueError):
        StoredPointMean(aeps, values, 'USCustomary', 2., 'BasinAverage', 'a' * 64, 'b' * 64)


@pytest.mark.parametrize("seed", [-5, -(2**31), 2**31])
def test_a_master_seed_outside_the_recipe_range_is_refused_at_entry(seed: int) -> None:
    with pytest.raises(ValueError, match=r"master_seed must be an integer in \[0, 2\*\*31\)") as error:
        generate(master_seed=seed)
    assert not isinstance(error.value, RecipeValidationError)


def test_magnitude_events_per_realization_is_the_bins_times_the_events_per_bin():
    from stochastics.recipe.rainfall import magnitude_events_per_realization

    magnitude = MagnitudeStratification(.1, .9, 3, "uniform", "midpoint")
    assert magnitude_events_per_realization(magnitude, 4) == 12
    recipe = generate(magnitude=magnitude, events_per_bin=4)
    assert recipe.manifest.counts.events_per_realization == 12
    with pytest.raises(ValueError, match="events_per_bin"):
        magnitude_events_per_realization(magnitude, 0)


def test_a_full_window_critical_duration_is_a_hydrograph_grid_but_not_a_rainfall_one():
    # A grid may declare a critical duration of window_steps steps: hydrograph patterns are instantaneous flows
    # and use the whole window. Rainfall forcing is period-ending, so the rainfall preparation and generator refuse it.
    from stochastics.hydrograph_preparation import FlowSeries, HydrographEntry, prepare_hydrograph_patterns
    from stochastics.patterns import PreparedStormPatterns

    grid = GridDeclaration(1.0, 4, 4.0)
    assert grid.critical_steps == grid.window_steps
    entry = HydrographEntry("flood", series=FlowSeries.regular(0, 1.0, [1.0, 5.0, 3.0, 2.0]))
    hydrograph = prepare_hydrograph_patterns([entry], time_step_hours=1.0, window_steps=4, critical_duration_hours=4.0)
    assert hydrograph.peak_mean_flows.tolist() == [2.75]
    data = prepared()
    with pytest.raises(ValueError, match="start instant"):
        PreparedStormPatterns(grid, data.units, [[[0.0, 1.0, 1.0, 0.0]]], pattern_keys=["pulse"], weights=[1.0],
                              eligible_months=[[True] * 12])
    with pytest.raises(ValueError, match="start instant"):
        generate(grid=grid)
