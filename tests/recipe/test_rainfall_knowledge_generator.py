"""Mode 2 recipes in FullUncertainty and Predictive: layouts, knowledge columns, slots and refusals.

These tests pin the
generator's contract on small literal configurations: the stochastics-full-uncertainty-v1 layout's per-realization
generators (contracts Section 30.3), the per-event knowledge draws of Predictive with ``ku_group``, the
realization-cadence slots, the per-event seam and the refusals.
"""

from __future__ import annotations

import numpy as np
import pytest

from stochastics.contracts import RandomSlotsDocument
from stochastics.frequency.arf_table import ArealReductionFactor, ArealReductionSource
from stochastics.frequency.curve import FrequencyCurve
from stochastics.frequency.tabular import TabularFrequencyCurve, UncertainPairedData
from stochastics.knowledge import KnowledgeError, SeasonalitySource, assign_epistemic_percentiles
from pynumerics.distributions import Gumbel, Normal, Uniform
from stochastics.frequency.ensemble import ParameterEnsemble
from stochastics.random import MersenneTwister, derive_seed, seed_vector
from stochastics.recipe import ForcingUnitTable, GridDeclaration, RandomSlotTable, RecipeValidationError
from stochastics.recipe.rainfall import StoredPointMean, generate_rainfall_frequency
from stochastics.sampling.stratify import MagnitudeStratification

# Small literal realization counts sit outside the RRFT interface range by design; that warning is tested elsewhere.
pytestmark = pytest.mark.filterwarnings("ignore::stochastics.recipe.rainfall.RrftBoundsWarning")

SEED = 4242


def _prepared():
    """One unit and two two-hour pulses: a winter pattern and a summer pattern."""
    from stochastics.patterns import PreparedStormPatterns

    grid = GridDeclaration(1.0, 4, 2.0)
    units = ForcingUnitTable({"unit_id": ["upper"], "name": ["Upper"], "kind": ["subbasin"], "area": [10.0],
                              "area_fraction": [1.0], "geometry": [None], "crs": [None], "declared_order": [0]})
    winter = [m in (1, 2, 3, 10, 11, 12) for m in range(1, 13)]
    return PreparedStormPatterns(grid, units, [[[1.0, 1.0, 0.0, 0.0]], [[0.5, 1.5, 0.5, 0.0]]],
                                 pattern_keys=["winter", "summer"], weights=[1.0, 2.0],
                                 eligible_months=[winter, [not w for w in winter]])


def _curve(uncertain: bool = False, basis: str = "Point") -> FrequencyCurve:
    """A Gumbel depth curve; uncertain with a stored four-row ensemble."""
    curve = FrequencyCurve.from_distribution(Gumbel(2.2, 0.5), "PrecipitationDepth", "USCustomary", 2.0, basis)
    if uncertain:
        curve.estimate_ensemble(ParameterEnsemble("Gumbel", [[2.1, 0.45], [2.2, 0.5], [2.3, 0.55], [2.4, 0.6]],
                                                  [1.0, 3.0, 2.0, 1.0]))
    return curve


def _slots(*rows) -> RandomSlotTable:
    """A slot table from (slot, kind, cadence, row_count, row_weights) rows."""
    return RandomSlotTable({"slot": [r[0] for r in rows], "kind": [r[1] for r in rows],
                            "cadence": [r[2] for r in rows], "group": [None] * len(rows),
                            "row_count": [r[3] for r in rows], "row_weights": [r[4] for r in rows]})


KNOWLEDGE_SLOTS = (("StartingPool:a#0", "uniform", "event", -1, []), ("ReservoirUncertainty:a#0", "seed", "event", -1, []),
                   ("StartingPool:a#0.Row", "row", "realization", 3, []),
                   ("StartingPool:b#0.Percentile", "percentile", "realization", -1, []),
                   ("ReservoirSrf:a#0", "percentile", "realization", -1, []),
                   ("Parameters", "row", "realization", 3, [1.0, 2.0, 1.0]))


def generate(**changes):
    """A literal three-bin configuration with every Stochastics-held knowledge source."""
    data = _prepared()
    kwargs = dict(curve=_curve(uncertain=True), magnitude=MagnitudeStratification(1e-3, 0.9, 3, "normal",
                                                                                   "importance_weighted", 0.2),
                  grid=data.grid, patterns=data.summary, units=data.units, events_per_bin=4, master_seed=SEED,
                  seasonality=[1, 1, 2, 3, 3, 2, 2, 2, 1, 1, 1, 1],
                  areal_reduction=ArealReductionFactor(durations_hours=[1.0, 6.0], factors=[0.8, 0.9]),
                  areal_reduction_uncertainty=ArealReductionSource(UncertainPairedData(
                      [1.0, 6.0], [Normal(0.8, 0.03), Normal(0.9, 0.02)])),
                  seasonality_uncertainty=SeasonalitySource("Dirichlet", alpha=np.arange(2.0, 14.0)),
                  slots=_slots(*KNOWLEDGE_SLOTS), mode="FullUncertainty", realizations=5)
    kwargs.update(changes)
    return generate_rainfall_frequency(**kwargs)


def test_full_uncertainty_draws_each_realization_from_its_own_seeded_generators():
    # Arrange / Act
    recipe = generate()
    events, realizations = recipe.events(), recipe.realizations

    # Assert: section 9.3, stochastics-full-uncertainty-v1: u_{r,e} = MT(seed_vector(master, name, R)[r]) in event order.
    assert recipe.manifest.seeds.stream_layout == "stochastics-full-uncertainty-v1"
    assert recipe.manifest.counts.realizations == 5 and events.rows == 5 * 12
    for name in ("StartingPool:a#0",):
        seeds = seed_vector(SEED, name, 5)
        for r in range(5):
            rows = events["realization_id"] == r
            np.testing.assert_array_equal(events["u__" + name][rows],
                                          MersenneTwister(int(seeds[r])).next_doubles(12))
    seeds = seed_vector(SEED, "ReservoirUncertainty:a#0", 5)
    for r in range(5):
        rows = events["realization_id"] == r
        np.testing.assert_array_equal(events["seed__ReservoirUncertainty:a#0"][rows],
                                      MersenneTwister(int(seeds[r])).next_integers(1, 2**31 - 1, 12))
    # Weights sum to one per realization; the strata repeat the bin masses per realization.
    for r in range(5):
        assert abs(events["weight"][events["realization_id"] == r].sum() - 1.0) < 1e-12
    assert recipe.strata.rows == 15
    # Realization-cadence slots and knowledge values live in realizations.parquet.
    assert {"row__StartingPool:a#0.Row", "pct__StartingPool:b#0.Percentile", "pct__ReservoirSrf:a#0",
            "row__Parameters"} <= set(realizations.names)
    assert "ku_group" not in events.names and "curve_row" not in events.names
    np.testing.assert_array_equal(events["areal_factor"], np.repeat(realizations["areal_factor"], 12))


def test_epistemic_columns_follow_the_ordinal_consumer_order():
    # Arrange
    recipe = generate(epistemic_scheme="MonteCarlo")

    # Act
    design = assign_epistemic_percentiles(["StartingPool:b#0", "ReservoirSrf:a#0", "ArealReduction"], 5, SEED,
                                          "MonteCarlo")

    # Assert: the pool percentile slot sorts at its consumer StartingPool:b#0.
    realizations = recipe.realizations
    np.testing.assert_array_equal(realizations["pct__StartingPool:b#0.Percentile"], design.column("StartingPool:b#0"))
    np.testing.assert_array_equal(realizations["pct__ReservoirSrf:a#0"], design.column("ReservoirSrf:a#0"))
    names = [s.name for s in recipe.manifest.streams]
    assert "Epistemic:ArealReduction" in names and "Epistemic" not in names


def test_curve_rows_drive_the_realization_magnitudes_as_the_curve_serves_them():
    # Arrange
    curve = _curve(uncertain=True)
    recipe = generate(curve=curve)
    events = recipe.events()

    # Act
    twin = curve.clone()
    twin.initialize(5, derive_seed(SEED, "FrequencyCurve.Uncertainty"))

    # Assert
    rows = recipe.realizations["curve_row"]
    assert rows.min() >= 0 and rows.max() < 4
    for r in range(5):
        mask = events["realization_id"] == r
        expected = twin.get_realization(r).inverse_cdf(events["nonexceedance"][mask])
        np.testing.assert_array_equal(events["magnitude"][mask], expected)
    assert recipe.manifest.inputs["frequency_ensemble_sha256"] == curve.ensemble_digest
    assert recipe.manifest.inputs["frequency_curve_content_hash"] == curve.content_hash()
    assert recipe.manifest.configuration["knowledge"]["scheme"] == "LatinHypercube"


def test_the_uncertain_curve_is_identified_by_its_own_content_hash_and_ensemble_digest():
    # Arrange / Act: the binder computes the same identity from the holder's curve; no declared override exists.
    curve = _curve(uncertain=True)
    recipe = generate(curve=curve)

    # Assert
    inputs = recipe.manifest.inputs
    assert inputs["frequency_curve_content_hash"] == curve.content_hash()
    assert inputs["frequency_ensemble_sha256"] == curve.ensemble_digest
    with pytest.raises(TypeError, match="frequency_curve_identity"):
        generate(frequency_curve_identity={"frequency_curve_content_hash": "a" * 64})


def test_level_grids_travel_in_the_assembly_block_of_a_full_uncertainty_recipe():
    # Arrange
    grids = [{"target": {"element_token": "a#0", "output_type": "Elevation"}, "levels": [1.0, 2.0, 4.0]},
             {"target": {"element_token": "a#0", "output_type": "Outflow"}, "levels": [0.0, 10.0, 25.0]}]

    # Act
    plain, carried = generate(), generate(level_grids=grids)

    # Assert: the block is additive; the decisions are unchanged and the fingerprint moves with the block.
    assert plain.manifest.assembly is None and plain.manifest.level_grids is None
    assert "assembly" not in plain.manifest.to_document()
    assert carried.manifest.assembly["level_grids"] == grids
    assert [levels.tolist() for _, levels in carried.manifest.level_grids] == [g["levels"] for g in grids]
    assert carried.events().content_sha256 == plain.events().content_sha256
    assert carried.fingerprint != plain.fingerprint
    with pytest.raises(RecipeValidationError, match="FullUncertainty") as error:
        generate(mode="Predictive", realizations=None, per_event_seam=True, level_grids=grids)
    assert error.value.code == "assembly"


def test_predictive_gives_every_event_its_own_knowledge_draw():
    # Arrange / Act
    recipe = generate(mode="Predictive", realizations=None, per_event_seam=True)
    events = recipe.events()

    # Assert
    assert recipe.manifest.seeds.stream_layout == "stochastics-single-pass-v1"
    assert recipe.manifest.inputs["per_event_seam"] is True
    np.testing.assert_array_equal(events["ku_group"], np.arange(events.rows))
    assert {"curve_row", "seasonality", "row__Parameters", "pct__ReservoirSrf:a#0"} <= set(events.names)
    certain = generate(mode="Predictive", realizations=None, per_event_seam=True, curve=_curve(),
                       seasonality_uncertainty=None).events()
    assert "curve_row" not in certain.names and "seasonality" not in certain.names
    np.testing.assert_array_equal(events["seasonality"].sum(axis=1).round(12), np.ones(events.rows))
    # Single-pass slot draws: one table of all events.
    np.testing.assert_array_equal(events["u__StartingPool:a#0"],
                                  MersenneTwister(derive_seed(SEED, "StartingPool:a#0")).next_doubles(events.rows))
    assert recipe.realizations.rows == 1


def test_predictive_realization_cadence_slots_need_the_declared_per_event_seam():
    # Arrange / Act / Assert: the per-event seam
    with pytest.raises(RecipeValidationError) as error:
        generate(mode="Predictive", realizations=None)
    assert error.value.code == "cadence-seam"
    document = RandomSlotsDocument(_slots(*KNOWLEDGE_SLOTS), {"name": "tests"}, per_event_seam=True)
    recipe = generate(mode="Predictive", realizations=None, slots=document)
    assert recipe.manifest.inputs["per_event_seam"] is True
    document.check_recipe(recipe)
    with pytest.raises(ValueError, match="per_event_seam"):
        generate(mode="Predictive", realizations=None, slots=document, per_event_seam=False)
    # Without realization-cadence slots no seam is needed.
    plain = generate(mode="Predictive", realizations=None, slots=_slots(*KNOWLEDGE_SLOTS[:2]))
    assert "per_event_seam" not in plain.manifest.inputs


def test_certain_inputs_without_sources_keep_the_fixed_values():
    # Arrange / Act
    recipe = generate(curve=_curve(), areal_reduction_uncertainty=None, seasonality_uncertainty=None,
                      slots=_slots(*KNOWLEDGE_SLOTS[:2]))

    # Assert
    realizations = recipe.realizations
    np.testing.assert_array_equal(realizations["curve_row"], -1)
    np.testing.assert_array_equal(realizations["areal_factor"], ArealReductionFactor(
        durations_hours=[1.0, 6.0], factors=[0.8, 0.9]).get_factor(2.0))
    pmf = np.array([1, 1, 2, 3, 3, 2, 2, 2, 1, 1, 1, 1], dtype=float)
    np.testing.assert_allclose(realizations["seasonality"], np.tile(pmf / pmf.sum(), (5, 1)), rtol=0, atol=1e-16)
    assert "Epistemic" not in [s.name for s in recipe.manifest.streams]


def test_tabular_curves_are_percentile_consumers():
    # Arrange
    tabular = TabularFrequencyCurve(UncertainPairedData([0.05, 0.5, 0.9, 0.99, 0.9999],
                                                        [Normal(1.0, 0.1), Normal(2.0, 0.2), Normal(3.0, 0.3),
                                                         Normal(4.0, 0.4), Normal(6.0, 0.6)]),
                                    unit_system="USCustomary", duration_hours=2.0, depth_basis="Point")

    slots = _slots(*KNOWLEDGE_SLOTS, ("FrequencyCurve", "percentile", "realization", -1, []))

    # Act
    recipe = generate(curve=tabular, slots=slots)

    # Assert: realization r's magnitudes come from the table sampled at its FrequencyCurve percentile, which the
    # recipe carries as pct__FrequencyCurve; there is no ensemble row and no ensemble digest.
    design = assign_epistemic_percentiles(["StartingPool:b#0", "ReservoirSrf:a#0", "ArealReduction",
                                           "FrequencyCurve"], 5, SEED)
    twin = tabular.clone()
    twin.assign_percentiles(design.column("FrequencyCurve"))
    twin.initialize(5, 0)
    events = recipe.events()
    for r in range(5):
        mask = events["realization_id"] == r
        np.testing.assert_array_equal(events["magnitude"][mask], twin.get_realization(r).inverse_cdf(events["nonexceedance"][mask]))
    np.testing.assert_array_equal(recipe.realizations["pct__FrequencyCurve"], design.column("FrequencyCurve"))
    np.testing.assert_array_equal(recipe.realizations["curve_row"], -1)
    assert recipe.manifest.inputs["frequency_curve_content_hash"] == tabular.content_hash()
    assert "frequency_ensemble_sha256" not in recipe.manifest.inputs
    predictive = generate(curve=tabular, slots=slots, mode="Predictive", realizations=None, per_event_seam=True)
    events = predictive.events()
    assert "curve_row" not in events.names
    np.testing.assert_array_equal(events["pct__FrequencyCurve"], assign_epistemic_percentiles(
        ["StartingPool:b#0", "ReservoirSrf:a#0", "ArealReduction", "FrequencyCurve"], events.rows, SEED
    ).column("FrequencyCurve"))
    # The declared slot is the curve's: a tabular curve without it, or the slot without a tabular curve, is refused.
    with pytest.raises(ValueError, match="declared FrequencyCurve percentile slot"):
        generate(curve=tabular)
    with pytest.raises(ValueError, match="not tabular"):
        generate(slots=slots)
    with pytest.raises(ValueError, match="StoredPointMedian"):
        generate(curve=tabular, mode="PointEstimate", realizations=None, areal_reduction_uncertainty=None,
                 seasonality_uncertainty=None, slots=None)


def test_seasonality_realizations_must_find_an_eligible_pattern():
    # Arrange: only a winter pattern, and a seasonality source that draws summer months.
    from stochastics.patterns import PreparedStormPatterns

    data = _prepared()
    winter = PreparedStormPatterns(data.grid, data.units, [[[1.0, 1.0, 0.0, 0.0]]], pattern_keys=["winter"],
                                   weights=[1.0], eligible_months=[[m in (1, 2, 12) for m in range(1, 13)]])

    # Act / Assert
    with pytest.raises(ValueError, match="month"):
        generate(patterns=winter.summary, seasonality=[1] + [0] * 10 + [1])


@pytest.mark.parametrize("changes,error,match", [
    ({"mode": "PointEstimate", "realizations": None, "curve": _curve(), "areal_reduction_uncertainty": None,
      "seasonality_uncertainty": None}, ValueError, "realization-cadence"),
    ({"mode": "PointEstimate", "realizations": None, "slots": None}, ValueError, "certain"),
    ({"mode": "PointEstimate", "realizations": None, "slots": None, "curve": _curve()}, ValueError,
     "Predictive and FullUncertainty"),
    ({"realizations": 0}, ValueError, "realizations"),
    ({"epistemic_scheme": "Sobol"}, ValueError, "epistemic_scheme"),
    ({"curve": _curve(basis="BasinAverage"), "areal_reduction": None}, ValueError, "basin-average"),
    ({"curve": StoredPointMean([.9, .5, .1], [1., 2., 3.], "USCustomary", 2., "Point", "a" * 64, "b" * 64)},
     ValueError, "PointEstimate"),
    ({"seasonality_uncertainty": "Dirichlet"}, TypeError, "SeasonalitySource"),
    ({"slots": _slots(("StartingPool:a#0", "uniform", "realization", -1, []))}, ValueError, "realization-cadence"),
    ({"slots": _slots(("Parameters", "row", "event", 3, []))}, ValueError, "event-cadence row"),
])
def test_invalid_knowledge_configurations_are_refused(changes, error, match):
    with pytest.raises(error, match=match):
        generate(**changes)


def test_a_pool_source_cannot_be_both_an_ensemble_and_an_uncertain_curve():
    slots = _slots(("StartingPool:a#0.Row", "row", "realization", 3, []),
                   ("StartingPool:a#0.Percentile", "percentile", "realization", -1, []))
    with pytest.raises(KnowledgeError) as error:
        generate(slots=slots)
    assert error.value.code == "pool-dual-use"


def test_generation_is_deterministic_and_the_modes_record_different_decisions():
    a, b = generate(), generate()
    assert a.manifest.fingerprint == b.manifest.fingerprint
    assert a.events().content_sha256 == b.events().content_sha256
    predictive = generate(mode="Predictive", realizations=None, per_event_seam=True)
    assert predictive.manifest.fingerprint != a.manifest.fingerprint
    assert generate(master_seed=SEED + 1).events().content_sha256 != a.events().content_sha256


def test_certain_uniform_curve_needs_no_knowledge_source_in_either_mode():
    data = _prepared()
    for mode, count in (("FullUncertainty", 2), ("Predictive", None)):
        recipe = generate_rainfall_frequency(
            curve=FrequencyCurve.from_distribution(Uniform(10.0, 20.0), "PrecipitationDepth", "USCustomary", 2.0),
            magnitude=MagnitudeStratification(.1, .9, 2, "uniform", "midpoint"), grid=data.grid,
            patterns=data.summary, units=data.units, events_per_bin=2, master_seed=12345,
            seasonality=[0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0], mode=mode, realizations=count)
        assert set(recipe.events()["magnitude"].tolist()) == {13.0, 17.0}


KNOWLEDGE_STREAM_NAMES = ("Epistemic", "Epistemic:FrequencyCurve", "FrequencyCurve.Uncertainty",
                          "ArealReduction.Uncertainty", "Seasonality.Uncertainty", "Parameters.Uncertainty",
                          "Catalog.Uncertainty", "PoissonRate.Uncertainty", "StartingPool:" + "a" * 64 + "#0.Uncertainty")


@pytest.mark.parametrize("name", KNOWLEDGE_STREAM_NAMES)
@pytest.mark.parametrize("grouped", [False, True])
def test_a_slot_stream_named_after_a_knowledge_stream_is_refused(name: str, grouped: bool) -> None:
    rows = (*KNOWLEDGE_SLOTS, ("Gate:a#0" if grouped else name, "uniform", "event", -1, []))
    slots = RandomSlotTable({"slot": [r[0] for r in rows], "kind": [r[1] for r in rows],
                             "cadence": [r[2] for r in rows],
                             "group": [None] * len(KNOWLEDGE_SLOTS) + [name if grouped else None],
                             "row_count": [r[3] for r in rows], "row_weights": [r[4] for r in rows]})
    with pytest.raises(RecipeValidationError, match="knowledge-uncertainty stream") as error:
        generate(slots=slots)
    assert error.value.code == "slot-stream-collision"


def test_a_slot_stream_named_after_a_drawn_row_stream_is_refused() -> None:
    # A weighted row slot Gate draws its rows from Gate.Uncertainty; an event slot cannot take that name.
    slots = _slots(*KNOWLEDGE_SLOTS, ("Gate", "row", "realization", 2, [1.0, 1.0]),
                   ("Gate.Uncertainty", "uniform", "event", -1, []))
    with pytest.raises(RecipeValidationError, match="knowledge-uncertainty stream") as error:
        generate(slots=slots)
    assert error.value.code == "slot-stream-collision"
