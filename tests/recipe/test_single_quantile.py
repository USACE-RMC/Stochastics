"""The rainfall single-quantile design: one fixed-AEP event per realization (RRFT Algorithm 1).

Each realization's magnitude is its parameter row's quantile at the fixed AEP, ``parameter_quantiles(parent, rows,
1 - aep)``; the month, pattern and scale factor are drawn as the rainfall-frequency generator draws them, from its
stream names. The rainfall-frequency pins prove the shared template draw left that generator's recipes unchanged.
"""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import pytest

from pynumerics.distributions import GeneralizedExtremeValue, Gumbel, Uniform
from stochastics.frequency.arf_table import ArealReductionFactor
from stochastics.frequency.curve import FrequencyCurve
from stochastics.frequency.enums import FrequencyUncertaintyMethod
from stochastics.frequency.ensemble import ParameterEnsemble
from stochastics.frequency.sampler import parameter_quantiles
from stochastics.knowledge import SeasonalitySource
from stochastics.random import MersenneTwister, derive_seed, seed_vector
from stochastics.recipe import ForcingUnitTable, GridDeclaration, RecipeValidationError
from stochastics.recipe.parquet import read_recipe, write_recipe
from stochastics.recipe.rainfall import generate_rainfall_frequency
from stochastics.recipe.single_quantile import generate_rainfall_single_quantile
from stochastics.sampling.stratify import MagnitudeStratification

# Small literal realization counts sit outside the RRFT interface range by design; that warning is tested elsewhere.
pytestmark = pytest.mark.filterwarnings("ignore::stochastics.recipe.rainfall.RrftBoundsWarning")

SEED = 4242
AEP = 1e-3
SEASONALITY = [1, 1, 2, 3, 3, 2, 2, 2, 1, 1, 1, 1]


def _prepared():
    """One unit and three two-hour storms: a winter, a summer and an all-year pattern."""
    from stochastics.patterns import PreparedStormPatterns

    grid = GridDeclaration(1.0, 4, 2.0)
    units = ForcingUnitTable({"unit_id": ["upper"], "name": ["Upper"], "kind": ["subbasin"], "area": [10.0],
                              "area_fraction": [1.0], "geometry": [None], "crs": [None], "declared_order": [0]})
    winter = [m in (1, 2, 3, 10, 11, 12) for m in range(1, 13)]
    return PreparedStormPatterns(grid, units, [[[1.0, 1.0, 0.0, 0.0]], [[0.5, 1.5, 0.5, 0.0]], [[0.2, 2.0, 0.1, 0.0]]],
                                 pattern_keys=["winter", "summer", "any"], weights=[1.0, 2.0, 0.5],
                                 eligible_months=[winter, [not w for w in winter], [True] * 12])


_BOOTSTRAP: dict[str, FrequencyCurve] = {}


def _bootstrap_curve(basis: str = "BasinAverage") -> FrequencyCurve:
    """A bootstrap-estimated GEV depth curve: 1,000 replicates at an ERL of 150 (estimated once per basis)."""
    if basis not in _BOOTSTRAP:
        curve = FrequencyCurve.from_distribution(GeneralizedExtremeValue(2.2, 0.5, -0.1), "PrecipitationDepth",
                                                 "USCustomary", 2.0, basis)
        curve.is_uncertain = True
        curve.method = FrequencyUncertaintyMethod.BOOTSTRAP
        curve.effective_record_length = 150.0
        curve.realizations = 1000
        curve.prng_seed = 12345
        curve.estimation_method = "MethodOfMoments"
        curve.estimate()
        _BOOTSTRAP[basis] = curve
    return _BOOTSTRAP[basis]


def generate(**changes):
    """A FullUncertainty single-quantile recipe at AEP 1e-3 over the bootstrap curve's 1,000 rows."""
    data = _prepared()
    kwargs = dict(curve=_bootstrap_curve(), aep=AEP, realizations=1000, patterns=data.summary, grid=data.grid,
                  master_seed=SEED, mode="FullUncertainty", seasonality=SEASONALITY)
    kwargs.update(changes)
    return generate_rainfall_single_quantile(**kwargs)


# -- magnitudes ------------------------------------------------------------------------------------------------------

def test_magnitudes_equal_parameter_quantiles():
    # Arrange
    curve = _bootstrap_curve()
    rows = curve.stored_ensemble.values
    assert rows.shape[0] == 1000

    # Act
    recipe = generate()
    events = recipe.events()

    # Assert: q*_i = F^-1(1 - p | theta*_i), bit for bit, one event per realization.
    expected = parameter_quantiles(curve.parent_distribution, rows, 1.0 - AEP)
    assert events.rows == 1000 and recipe.manifest.counts.realizations == 1000
    assert recipe.manifest.counts.events_per_realization == 1
    np.testing.assert_array_equal(events["realization_id"], np.arange(1000))
    np.testing.assert_array_equal(events["magnitude"], expected)
    np.testing.assert_array_equal(events["nonexceedance"], np.full(1000, 1.0 - AEP))
    np.testing.assert_array_equal(recipe.realizations["curve_row"], np.arange(1000))
    np.testing.assert_array_equal(events["target"], expected)  # basin-average depths: no areal reduction
    assert np.all(events["status"] == 0)


def test_point_depths_take_the_areal_factor_at_the_critical_duration():
    # Arrange
    curve = _bootstrap_curve("Point")
    arf = ArealReductionFactor(durations_hours=[1.0, 6.0], factors=[0.8, 0.9])

    # Act
    events = generate(curve=curve, areal_reduction=arf).events()

    # Assert
    factor = arf.get_factor(2.0)
    np.testing.assert_array_equal(events["areal_factor"], np.full(1000, factor))
    np.testing.assert_array_equal(events["target"], events["magnitude"] * factor)


def test_point_estimate_all_equal():
    # Arrange
    curve = FrequencyCurve.from_distribution(Gumbel(2.2, 0.5), "PrecipitationDepth", "USCustomary", 2.0)

    # Act
    recipe = generate(curve=curve, mode="PointEstimate", realizations=50)
    events = recipe.events()

    # Assert: one realization of R events, each at the point quantile.
    point = float(curve.parent_distribution.inverse_cdf(np.array([1.0 - AEP]))[0])
    assert recipe.manifest.counts.realizations == 1 and recipe.manifest.counts.events_per_realization == 50
    np.testing.assert_array_equal(events["magnitude"], np.full(50, point))
    assert recipe.manifest.seeds.stream_layout == "stochastics-single-pass-v1"


def test_point_estimate_of_an_uncertain_curve_is_the_parent_quantile():
    # Arrange
    curve = _bootstrap_curve()

    # Act
    events = generate(mode="PointEstimate", realizations=10).events()

    # Assert: the parent's quantile, not the expected-probability mean curve's.
    point = float(curve.parent_distribution.inverse_cdf(np.array([1.0 - AEP]))[0])
    np.testing.assert_array_equal(events["magnitude"], np.full(10, point))


# -- weights and manifest ----------------------------------------------------------------------------------------------

@pytest.mark.parametrize("mode", ["FullUncertainty", "PointEstimate"])
def test_weights_sum_to_one_and_scope(mode):
    # Act
    recipe = generate(mode=mode, realizations=40)
    events = recipe.events()

    # Assert
    np.testing.assert_array_equal(events["weight"], np.full(40, 1.0 / 40))
    assert abs(float(events["weight"].sum()) - 1.0) < 1e-12
    m = recipe.manifest
    assert (m.design, m.weight_scope, m.normalization) == ("rainfall-single-quantile", "fixed-aep-realization",
                                                          "unnormalized")
    assert m.configuration["aep"] == AEP
    assert m.counts.strata == 0 and recipe.strata.rows == 0
    assert np.all(events["stratum_id"] == -1)


def test_the_schema_admits_the_design_and_scope():
    from stochastics.recipe.schema import DESIGN_REQUIRED_COLUMNS, DESIGN_WEIGHT_SCOPES, DESIGNS, WEIGHT_SCOPES

    assert "rainfall-single-quantile" in DESIGNS and "fixed-aep-realization" in WEIGHT_SCOPES
    assert DESIGN_WEIGHT_SCOPES["rainfall-single-quantile"] == ("fixed-aep-realization",)
    assert DESIGN_REQUIRED_COLUMNS["rainfall-single-quantile"] == DESIGN_REQUIRED_COLUMNS["rainfall-frequency"]


def test_weights_that_do_not_sum_to_one_are_refused():
    # Arrange
    recipe = generate(realizations=20)
    events = recipe.events()
    columns = {name: events[name] for name in events.names}
    columns["weight"] = np.full(20, 0.04)

    # Act / Assert
    with pytest.raises(RecipeValidationError, match="weight"):
        type(recipe).build(recipe.manifest, columns, realizations=recipe.realizations, patterns=recipe.patterns)


# -- the template draws ----------------------------------------------------------------------------------------------

def test_month_and_pattern_draws_follow_the_rainfall_streams():
    # Arrange: the stochastics-full-uncertainty-v1 layout, one draw per realization from each stream's seed vector.
    data = _prepared()
    recipe = generate(realizations=200)
    events = recipe.events()
    from pynumerics.multivariate import Multinomial

    from stochastics.recipe._generator import _cumulative

    # Act
    season = np.array([MersenneTwister(int(s)).next_doubles(1)[0] for s in seed_vector(SEED, "Seasonality", 200)])
    pattern_u = np.array([MersenneTwister(int(s)).next_doubles(1)[0] for s in seed_vector(SEED, "Patterns", 200)])
    months = Multinomial.categorical_indices(_cumulative(np.asarray(SEASONALITY, float), "s")[1], season) + 1
    expected = np.empty(200, dtype=np.int32)
    for e in range(200):
        eligible = np.flatnonzero(data.summary["eligible_months"][:, months[e] - 1])
        cdf = _cumulative(data.summary["weight"][eligible], "w")[1]
        expected[e] = eligible[Multinomial.categorical_indices(cdf, pattern_u[e:e + 1])[0]]

    # Assert
    np.testing.assert_array_equal(events["month"], months)
    np.testing.assert_array_equal(events["pattern_id"], expected)
    names = [s.name for s in recipe.manifest.streams]
    assert names[:2] == ["Seasonality", "Patterns"] and "Magnitude" not in names
    assert set(names) <= {"Seasonality", "Patterns", "FrequencyCurve.Uncertainty"}
    peaks = data.summary["peak_value"][events["pattern_id"]]
    np.testing.assert_allclose(events["scale_factor"] * peaks, events["target"], rtol=1e-15)


def test_point_estimate_draws_are_the_single_pass_tables():
    # Act
    events = generate(mode="PointEstimate", realizations=30).events()

    # Assert: MT(derive_seed(master, name)).next_doubles(R), as the single-pass rainfall generator draws them.
    from pynumerics.multivariate import Multinomial

    from stochastics.recipe._generator import _cumulative
    season = MersenneTwister(derive_seed(SEED, "Seasonality")).next_doubles(30)
    months = Multinomial.categorical_indices(_cumulative(np.asarray(SEASONALITY, float), "s")[1], season) + 1
    np.testing.assert_array_equal(events["month"], months)


def test_without_seasonality_the_template_is_drawn_by_weight():
    # Act
    recipe = generate(seasonality=None, realizations=600)
    events = recipe.events()

    # Assert: every pattern can be drawn; each month lies in its pattern's eligible months.
    data = _prepared()
    eligible = data.summary["eligible_months"]
    assert set(events["pattern_id"].tolist()) == {0, 1, 2}
    assert all(eligible[p, m - 1] for p, m in zip(events["pattern_id"].tolist(), events["month"].tolist()))
    assert recipe.manifest.configuration["seasonality"] is None


# -- refusals --------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("aep", [0.995, 1e-9, 0.0, 1.0, -0.1, float("nan")])
def test_refuses_aep_outside_ensemble_range(aep):
    with pytest.raises(ValueError, match="aep"):
        generate(aep=aep, realizations=10)


def test_refuses_full_uncertainty_without_ensemble():
    # Arrange
    certain = FrequencyCurve.from_distribution(Gumbel(2.2, 0.5), "PrecipitationDepth", "USCustomary", 2.0)
    unestimated = FrequencyCurve.from_distribution(GeneralizedExtremeValue(2.2, 0.5, -0.1), "PrecipitationDepth",
                                                   "USCustomary", 2.0)
    unestimated.is_uncertain = True

    # Act / Assert
    for curve in (certain, unestimated):
        with pytest.raises(ValueError, match="curve.*ensemble"):
            generate(curve=curve, realizations=10)


def test_refuses_predictive():
    with pytest.raises(ValueError, match="Predictive"):
        generate(mode="Predictive", realizations=10)


@pytest.mark.parametrize("changes, error, match", [
    ({"realizations": 0}, ValueError, "realizations"),
    ({"realizations": True}, ValueError, "realizations"),
    ({"master_seed": 2**31}, ValueError, "master_seed"),
    ({"aep": "0.01"}, TypeError, "aep"),
    ({"seasonality": [1.0] * 11}, ValueError, "seasonality"),
    ({"seasonality": [0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0], "patterns": "x"}, TypeError, "patterns"),
    ({"mode": "Other"}, ValueError, "mode"),
    ({"areal_reduction": ArealReductionFactor(durations_hours=[1.0, 6.0], factors=[0.8, 0.9])}, ValueError,
     "areal_reduction"),
])
def test_invalid_inputs_are_refused(changes, error, match):
    with pytest.raises(error, match=match):
        generate(**changes)


def test_a_point_curve_needs_its_areal_reduction():
    with pytest.raises(ValueError, match="areal_reduction"):
        generate(curve=_bootstrap_curve("Point"), realizations=10)


def test_a_curve_on_another_duration_is_refused():
    curve = FrequencyCurve.from_distribution(Uniform(1.0, 3.0), "PrecipitationDepth", "USCustomary", 6.0)
    with pytest.raises(ValueError, match="curve"):
        generate(curve=curve, mode="PointEstimate", realizations=10)


# -- persistence and the post-processor ------------------------------------------------------------------------------

def test_recipe_round_trip(tmp_path: Path):
    # Arrange
    recipe = generate(realizations=64)

    # Act
    write_recipe(tmp_path / "recipe", recipe)
    restored = read_recipe(tmp_path / "recipe")

    # Assert
    assert restored.fingerprint == recipe.fingerprint
    assert restored.manifest.design == "rainfall-single-quantile"
    original, read = recipe.events(), restored.events()
    for name in original.names:
        np.testing.assert_array_equal(read[name], original[name])
    np.testing.assert_array_equal(restored.realizations["curve_row"], recipe.realizations["curve_row"])


def test_the_post_processor_loads_the_recipe():
    # Arrange
    from stochastics.postprocess.table import EventTable
    from stochastics.responses import ResponseMetadata, ResponseTable, RoutedResponses

    recipe = generate(realizations=25)
    events = recipe.events()
    metadata = ResponseMetadata(recipe_fingerprint=recipe.fingerprint, model="toy", model_identity="a" * 64,
                                targets={"peak": {"units": "cfs", "harvest": "peak"}}, generator="tests",
                                generator_version="0")
    responses = RoutedResponses(metadata, ResponseTable({
        "event_index": events["event_index"], "realization_id": events["realization_id"],
        "target_id": np.array(["peak"] * 25, dtype=object), "value": 10.0 * events["magnitude"],
        "status": np.zeros(25, np.int8)}))

    # Act
    table = EventTable.from_recipe(recipe, responses)

    # Assert
    assert (table.design, table.weight_scope, table.mode) == ("rainfall-single-quantile", "fixed-aep-realization",
                                                              "FullUncertainty")
    np.testing.assert_array_equal(table.realization_id, np.arange(25))
    np.testing.assert_array_equal(table.values[:, 0], 10.0 * events["magnitude"])


# -- the rainfall-frequency generator is unchanged -------------------------------------------------------------------

_RAINFALL_PINS = {
    # The events chunk content SHA-256 of each case on Windows: recorded before the shared template draw existed and
    # re-pinned at origin/main c6a38d3, whose bytes the shared draw reproduces file for file.
    "win32": {
        "point": "db1078bbafec3d836fe82e34d73138731ff6b61410eea7356b9045ee00f9cb3b",
        "full": "fb05a62d4ed66e045246f93ae4f1b8049dfb593e8ce9ada1b09745784933b641",
        "full-seasonal": "50dc82fc7912dda683d6c60bce3e0edcf4e3100bf552966e73c8b096e6dca20b",
        "predictive-seasonal": "2bdf2980fdd8bf9392f6e0a0f21b22c909f13d5288430a3c3a08ad158ecdcaee",
    },
}


def _rainfall(mode: str, uncertain: bool, seasonal_source: bool):
    """A three-pattern, multi-month rainfall-frequency recipe."""
    data = _prepared()
    curve = FrequencyCurve.from_distribution(Gumbel(2.2, 0.5) if uncertain else Uniform(1.0, 3.0),
                                             "PrecipitationDepth", "USCustomary", 2.0, "Point")
    if uncertain:
        curve.estimate_ensemble(ParameterEnsemble("Gumbel", [[2.1, 0.45], [2.2, 0.5], [2.3, 0.55], [2.4, 0.6]],
                                                  [1.0, 3.0, 2.0, 1.0]))
    return generate_rainfall_frequency(
        curve=curve, magnitude=MagnitudeStratification(1e-3, 0.9, 3, "normal", "importance_weighted", 0.2),
        grid=data.grid, patterns=data.summary, units=data.units, events_per_bin=7, master_seed=SEED,
        seasonality=SEASONALITY, areal_reduction=ArealReductionFactor(durations_hours=[1.0, 6.0], factors=[0.8, 0.9]),
        seasonality_uncertainty=SeasonalitySource("Dirichlet", alpha=np.arange(2.0, 14.0)) if seasonal_source
        else None, mode=mode, realizations=5 if mode == "FullUncertainty" else None)


_RAINFALL_CASES = {
    "point": lambda: _rainfall("PointEstimate", False, False),
    "full": lambda: _rainfall("FullUncertainty", True, False),
    "full-seasonal": lambda: _rainfall("FullUncertainty", True, True),
    "predictive-seasonal": lambda: _rainfall("Predictive", True, True),
}


@pytest.mark.parametrize("name", list(_RAINFALL_CASES))
def test_rainfall_frequency_bytes_unchanged(name):
    pins = _RAINFALL_PINS.get(sys.platform)
    if pins is None:
        pytest.skip(f"the template-draw pins were recorded on win32; the identity-file pins cover {sys.platform}")
    with tempfile.TemporaryDirectory() as directory:
        manifest = write_recipe(Path(directory) / name, _RAINFALL_CASES[name]())
    assert [record.content_sha256 for record in manifest.chunks] == [pins[name]]


@pytest.mark.usefixtures("pinned_generator_version")
def test_rainfall_point_identity_pin_is_unchanged(tmp_path: Path):
    # The recorded identity of the point-estimate rainfall recipe (every platform the identity file holds).
    from recipe.secondary_pattern_cases import CASES, IDENTITY_FILE, identity, platform_key

    recorded = json.loads(IDENTITY_FILE.read_text(encoding="utf-8")).get(platform_key())
    if recorded is None:
        pytest.skip(f"no identities were recorded on {platform_key()}")
    actual = identity(CASES["rainfall-point"](), tmp_path / "rainfall-point")
    assert actual["content"] == recorded["cases"]["rainfall-point"]["content"]
    assert actual["recipe_fingerprint"] == recorded["cases"]["rainfall-point"]["recipe_fingerprint"]
