"""The volume-frequency (Mode 1) recipe generator: decisions, refusals, modes, slots and persistence."""

from __future__ import annotations

import math

import numpy as np
import pytest

from stochastics.contracts.random_slots import RandomSlotsDocument
from stochastics.frequency.curve import FrequencyCurve
from stochastics.hydrograph_preparation import (
    FlowSeries,
    HydrographEntry,
    prepare_hydrograph_patterns,
    primary_source_units,
)
from stochastics.knowledge import SeasonalitySource
from pynumerics.distributions import Gumbel, Uniform
from stochastics.frequency.ensemble import ParameterEnsemble
from stochastics.random import MersenneTwister, derive_seed, seed_vector
from stochastics.recipe import GridDeclaration, RandomSlotTable, RecipeValidationError
from stochastics.recipe.parquet import read_recipe, write_recipe
from stochastics.recipe.volume import (
    generate_volume_frequency,
    storage_per_flow_hour,
    target_mean_flows,
)
from stochastics.sampling.stratify import MagnitudeStratification

SEED = 20261022


def prepared(unit_system: str = "USCustomary"):
    """Two hydrographs on a four-step grid: a pulse (peak-window mean 2) and a summer-only ramp (mean 3)."""
    grid = GridDeclaration(1.0, 4, 2.0, unit_system=unit_system)
    entries = [HydrographEntry("pulse", series=FlowSeries.regular(0, 1.0, [2.0, 2.0, 0.0, 0.0])),
               HydrographEntry("ramp", series=FlowSeries.regular(0, 1.0, [0.0, 1.0, 2.0, 4.0]), weight=3.0,
                               eligible_months=[m in (6, 7, 8) for m in range(1, 13)])]
    preparation = prepare_hydrograph_patterns(entries, time_step_hours=1.0, window_steps=4, critical_duration_hours=2.0)
    return preparation.to_prepared(grid, primary_source_units("Inflow"))


def curve(variable: str = "AverageFlow", unit_system: str = "USCustomary", uncertain: bool = False) -> FrequencyCurve:
    """A uniform flow or volume curve at the two-hour critical duration."""
    parent = Uniform(10.0, 20.0) if not uncertain else Gumbel(15.0, 2.0)
    result = FrequencyCurve.from_distribution(parent, variable, unit_system, 2.0)
    if uncertain:
        result.estimate_ensemble(ParameterEnsemble("Gumbel", [[14.0, 2.0], [15.0, 2.5], [16.0, 1.5]],
                                                   [1.0, 2.0, 1.0]))
    return result


def generate(**changes):
    """A literal two-bin configuration."""
    data = prepared(changes.pop("unit_system", "USCustomary"))
    kwargs = dict(curve=curve(), magnitude=MagnitudeStratification(.1, .9, 2, "uniform", "midpoint"),
                  grid=data.grid, patterns=data.summary, units=data.units, events_per_bin=2, master_seed=SEED,
                  seasonality=[0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0])
    kwargs.update(changes)
    return generate_volume_frequency(**kwargs)


def slots(*rows) -> RandomSlotTable:
    """A slot table from (slot, kind, cadence, row_count, row_weights) rows."""
    return RandomSlotTable({"slot": [r[0] for r in rows], "kind": [r[1] for r in rows],
                            "cadence": [r[2] for r in rows], "group": [None] * len(rows),
                            "row_count": [r[3] for r in rows], "row_weights": [r[4] for r in rows]})


def test_point_recipe_carries_the_flow_target_and_scale_factor():
    recipe = generate()
    events = recipe.events()
    assert recipe.manifest.design == "volume-frequency"
    np.testing.assert_array_equal(events["weight"], [.25] * 4)
    np.testing.assert_array_equal(events["month"], [6] * 4)
    np.testing.assert_array_equal(events["magnitude"], [13., 13., 17., 17.])
    np.testing.assert_array_equal(events["target"], [13., 13., 17., 17.])
    np.testing.assert_array_equal(events["areal_factor"], [1.0] * 4)
    peaks = recipe.patterns["peak_value"][events["pattern_id"]]
    np.testing.assert_array_equal(events["scale_factor"], events["target"] / peaks)
    assert recipe.manifest.configuration["basis"] == "AverageFlow"
    assert recipe.patterns["kind"].tolist() == ["hydrograph", "hydrograph"]


def test_june_pool_holds_both_patterns_and_january_only_the_pulse():
    june = generate(events_per_bin=50).events()
    assert set(june["pattern_id"].tolist()) == {0, 1}
    january = generate(events_per_bin=50, seasonality=[1] + [0] * 11).events()
    assert set(january["pattern_id"].tolist()) == {0}


def test_volume_curve_target_is_the_mean_flow_over_the_critical_duration():
    for system in ("USCustomary", "Metric"):
        recipe = generate(curve=curve("Volume", system), unit_system=system)
        events = recipe.events()
        k = storage_per_flow_hour(system)
        expected = np.array([v / (2.0 * k) for v in events["magnitude"].tolist()])
        np.testing.assert_array_equal(events["target"], expected)
        assert recipe.manifest.configuration["storage_per_flow_hour"] == k
        assert recipe.patterns["value_unit"][0] == ("cfs" if system == "USCustomary" else "m3/s")


def test_storage_constants_and_target_conversion():
    assert storage_per_flow_hour("USCustomary") == 3600.0 / 43560.0
    assert storage_per_flow_hour("Metric") == 3600.0
    np.testing.assert_array_equal(target_mean_flows([5.0], "AverageFlow", 6.0, "Metric"), [5.0])
    with pytest.raises(ValueError, match="AverageFlow or Volume"):
        target_mean_flows([1.0], "PrecipitationDepth", 6.0, "Metric")


def test_streams_are_the_single_pass_tables():
    recipe = generate()
    events = recipe.events()
    uniforms = MersenneTwister(derive_seed(SEED, "Seasonality")).next_doubles(4)
    assert np.all(uniforms >= 0) and events.rows == 4
    assert [s.name for s in recipe.manifest.streams] == ["Magnitude", "Seasonality", "Patterns"]
    assert recipe.manifest.seeds.stream_layout == "stochastics-single-pass-v1"


def test_skip_status_marks_frequent_events_without_shifting_draws():
    baseline = generate()
    skipped = generate(magnitude=MagnitudeStratification(.1, .9, 2, "uniform", "midpoint", .5))
    np.testing.assert_array_equal(skipped.events()["status"], [1, 1, 0, 0])
    np.testing.assert_array_equal(skipped.events()["pattern_id"], baseline.events()["pattern_id"])


def test_event_slots_draw_the_named_streams():
    table = slots(("StartingPool:a#0", "uniform", "event", -1, []), ("ReservoirUncertainty:a#0", "seed", "event", -1, []))
    events = generate(slots=table).events()
    np.testing.assert_array_equal(events["u__StartingPool:a#0"],
                                  MersenneTwister(derive_seed(SEED, "StartingPool:a#0")).next_doubles(4))
    np.testing.assert_array_equal(events["seed__ReservoirUncertainty:a#0"],
                                  seed_vector(SEED, "ReservoirUncertainty:a#0", 4))
    with pytest.raises(ValueError, match="collides"):
        generate(slots=slots(("Patterns", "uniform", "event", -1, [])))


def test_full_uncertainty_draws_one_curve_row_per_realization():
    recipe = generate(curve=curve(uncertain=True), mode="FullUncertainty", realizations=5,
                      magnitude=MagnitudeStratification(1e-3, .9, 3, "normal", "importance_weighted"))
    assert recipe.manifest.seeds.stream_layout == "stochastics-full-uncertainty-v1"
    assert recipe.realizations.rows == 5
    assert "FrequencyCurve.Uncertainty" in [s.name for s in recipe.manifest.streams]
    assert set(recipe.realizations["curve_row"].tolist()) <= {0, 1, 2}
    assert "frequency_ensemble_sha256" in recipe.manifest.inputs


def test_predictive_carries_event_cadence_knowledge_columns():
    source = SeasonalitySource("WilsonScore", month_counts=[1, 1, 1, 1, 1, 5, 4, 3, 1, 1, 1, 1])
    recipe = generate(curve=curve(uncertain=True), mode="Predictive", seasonality_uncertainty=source,
                      seasonality=[1] * 12, events_per_bin=10)
    events = recipe.events()
    np.testing.assert_array_equal(events["ku_group"], np.arange(events.rows))
    assert events["seasonality"].shape == (events.rows, 12)
    assert np.all(events["curve_row"] >= 0)


def test_dirichlet_seasonality_source_draws_months():
    source = SeasonalitySource("Dirichlet", alpha=[2.0] * 12)
    recipe = generate(mode="FullUncertainty", realizations=3, seasonality_uncertainty=source, seasonality=[1] * 12)
    assert recipe.realizations["seasonality"].shape == (3, 12)


def test_realization_cadence_slots_need_a_knowledge_mode_and_a_seam_in_predictive():
    table = slots(("ReservoirSrf:a#0", "percentile", "realization", -1, []),
                  ("Parameters", "row", "realization", 3, [1.0, 2.0, 1.0]))
    with pytest.raises(ValueError, match="PointEstimate"):
        generate(slots=table)
    with pytest.raises(RecipeValidationError) as error:
        generate(slots=table, mode="Predictive")
    assert error.value.code == "cadence-seam"
    document = RandomSlotsDocument(table, {"name": "tests"}, per_event_seam=True)
    recipe = generate(slots=document, mode="Predictive")
    assert recipe.manifest.inputs["per_event_seam"] is True
    full = generate(slots=table, mode="FullUncertainty", realizations=4)
    assert "pct__ReservoirSrf:a#0" in full.realizations and "row__Parameters" in full.realizations


def test_uncertain_curve_point_estimate_uses_the_mean_curve():
    uncertain = curve(uncertain=True)
    recipe = generate(curve=uncertain)
    expected = uncertain.sample_function().inverse_cdf(recipe.events()["nonexceedance"])
    np.testing.assert_array_equal(recipe.events()["magnitude"], expected)


@pytest.mark.parametrize(("changes", "error", "match"), [
    ({"mode": "Annual"}, ValueError, "mode must be one of"),
    ({"curve": "flow"}, TypeError, "FrequencyCurve"),
    ({"curve": FrequencyCurve.from_distribution(Uniform(1.0, 2.0), "PrecipitationDepth", "USCustomary", 2.0)},
     ValueError, "precipitation-depth"),
    ({"curve": FrequencyCurve.from_distribution(Uniform(1.0, 2.0), "AverageFlow", "USCustomary", 3.0)},
     ValueError, "duration"),
    ({"curve": FrequencyCurve.from_distribution(Uniform(1.0, 2.0), "AverageFlow", "Metric", 2.0)},
     ValueError, "units"),
    ({"magnitude": object()}, TypeError, "MagnitudeStratification"),
    ({"events_per_bin": 0}, ValueError, "events_per_bin"),
    ({"events_per_bin": True}, TypeError, "events_per_bin"),
    ({"master_seed": -1}, ValueError, "master_seed"),
    ({"scaling_mode": "peak"}, ValueError, "scaling_mode"),
    ({"seasonality": [1] * 11}, ValueError, "twelve"),
    ({"seasonality": [0] * 12}, ValueError, "positive total"),
    ({"mode": "FullUncertainty"}, ValueError, "realizations"),
    ({"realizations": 3}, ValueError, "one realization"),
    ({"seasonality_uncertainty": SeasonalitySource("WilsonScore", month_counts=[1] * 12)}, ValueError,
     "PointEstimate"),
    ({"model_configuration_hash": "ABC"}, ValueError, "SHA-256"),
    ({"units": primary_source_units("Inflow").take(np.array([], dtype=np.int64))}, ValueError, "one source row"),
    ({"frequency_curve_identity": {"a": "b"}}, ValueError, "Predictive and FullUncertainty"),
])
def test_refusals(changes, error, match):
    with pytest.raises(error, match=match):
        generate(**changes)


def test_storm_summaries_and_unserved_months_are_refused():
    data = prepared()
    with pytest.raises(ValueError, match="hydrograph summaries"):
        from stochastics.patterns import PreparedStormPatterns
        from stochastics.recipe import ForcingUnitTable

        units = ForcingUnitTable({"unit_id": ["u"], "name": ["U"], "kind": ["subbasin"], "area": [1.0],
                                  "area_fraction": [1.0], "geometry": [None], "crs": [None], "declared_order": [0]})
        storms = PreparedStormPatterns(data.grid, units, [[[1.0, 1.0, 0.0, 0.0]]], pattern_keys=["s"],
                                       weights=[1.0], eligible_months=[[True] * 12])
        generate(patterns=storms.summary)
    ramp = HydrographEntry("ramp", series=FlowSeries.regular(0, 1.0, [0.0, 1.0, 2.0, 4.0]),
                           eligible_months=[m in (6, 7, 8) for m in range(1, 13)])
    summer = prepare_hydrograph_patterns([ramp], time_step_hours=1.0, window_steps=4, critical_duration_hours=2.0)
    with pytest.raises(ValueError, match="month 1"):
        generate(patterns=summer.to_prepared(data.grid, data.units).summary, seasonality=[1] * 12)


def test_uncertain_curve_must_be_estimated():
    unestimated = FrequencyCurve.from_distribution(Gumbel(15.0, 2.0), "AverageFlow", "USCustomary", 2.0)
    unestimated.is_uncertain = True
    with pytest.raises(ValueError, match="estimated"):
        generate(curve=unestimated)


@pytest.mark.parametrize("mode", ["PointEstimate", "Predictive", "FullUncertainty"])
def test_recipe_round_trips_through_parquet(tmp_path, mode):
    recipe = generate(curve=curve("Volume", uncertain=True), mode=mode,
                      realizations=3 if mode == "FullUncertainty" else None)
    write_recipe(tmp_path / "recipe", recipe)
    restored = read_recipe(tmp_path / "recipe")
    assert restored.fingerprint == recipe.fingerprint
    assert restored.events().content_sha256 == recipe.events().content_sha256
    assert restored.patterns.content_sha256 == recipe.patterns.content_sha256
    assert restored.units.content_sha256 == recipe.units.content_sha256


def test_identical_inputs_give_identical_recipes():
    assert generate().fingerprint == generate().fingerprint
    assert generate().events().content_sha256 != generate(master_seed=SEED + 1).events().content_sha256
    assert math.isfinite(float(generate().events()["scale_factor"].sum()))


@pytest.mark.parametrize("name", ["Seasonality.Uncertainty", "Epistemic", "Epistemic:FrequencyCurve",
                                  "FrequencyCurve.Uncertainty", "Parameters.Uncertainty"])
def test_a_slot_stream_named_after_a_knowledge_stream_is_refused(name: str) -> None:
    with pytest.raises(RecipeValidationError, match="knowledge-uncertainty stream") as error:
        generate(slots=slots((name, "uniform", "event", -1, [])))
    assert error.value.code == "slot-stream-collision"


def test_a_slot_stream_named_after_a_drawn_row_stream_is_refused() -> None:
    table = slots(("Gate", "row", "realization", 2, [1.0, 1.0]), ("Gate.Uncertainty", "uniform", "event", -1, []))
    with pytest.raises(RecipeValidationError, match="knowledge-uncertainty stream") as error:
        generate(slots=table, mode="FullUncertainty", realizations=2)
    assert error.value.code == "slot-stream-collision"
