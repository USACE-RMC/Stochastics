"""Mode 1 and Mode 2 input limits: what the frequency generators take, and what each refuses by a stable code.

Each limit either works (zero-weight hydrograph entries, recipe chunking) or is refused by a ``RecipeValidationError``
whose ``code`` names it, so a caller can tell a documented limit from a bad input. The RRFT realization bounds
(R in 100 to 10,000 for single-quantile sampling, 10 to 1,000 for full-uncertainty sampling) are the
RRFT interface's limits, not statistical ones: outside them the generators warn and still generate.
"""

from __future__ import annotations

import warnings

import pytest

from recipe import test_rainfall_generator as mode2
from recipe import test_volume_generator as mode1
from recipe.test_rainfall_full_uncertainty_bootstrap import _depth_curve, _rainfall
from recipe.test_single_quantile import generate as single_quantile
from stochastics.frequency.tabular import TabularFrequencyCurve, UncertainPairedData
from stochastics.hydrograph_preparation import FlowSeries, HydrographEntry, prepare_hydrograph_patterns, primary_source_units
from stochastics.recipe import ForcingUnitTable, GridDeclaration, RecipeValidationError
from stochastics.recipe.point_table import StoredPointMedian
from stochastics.recipe.rainfall import RRFT_FULL_UNCERTAINTY_REALIZATIONS, RrftBoundsWarning
from stochastics.recipe.single_quantile import RRFT_SINGLE_QUANTILE_REALIZATIONS
from stochastics.recipe.volume import generate_volume_frequency


def _code(error: pytest.ExceptionInfo) -> str:
    return error.value.code


# -- the antecedent offset ------------------------------------------------------------------------------------------

def test_a_nonzero_antecedent_offset_is_refused_by_code_in_every_frequency_generator() -> None:
    offset = GridDeclaration(1.0, 4, 2.0, antecedent_offset_steps=1)
    data = mode2.prepared()
    with pytest.raises(RecipeValidationError, match="antecedent") as error:
        mode2.generate(grid=offset, patterns=data.summary)
    assert _code(error) == "antecedent-offset"
    with pytest.raises(RecipeValidationError, match="antecedent") as error:
        mode1.generate(grid=GridDeclaration(1.0, 4, 2.0, antecedent_offset_steps=1))
    assert _code(error) == "antecedent-offset"
    with pytest.raises(RecipeValidationError, match="antecedent") as error:
        single_quantile(grid=GridDeclaration(1.0, 4, 2.0, antecedent_offset_steps=1), realizations=100)
    assert _code(error) == "antecedent-offset"


# -- pool rain ------------------------------------------------------------------------------------------------------

def test_pool_rain_is_refused_by_code() -> None:
    units = ForcingUnitTable({"unit_id": ["pool"], "name": ["Pool"], "kind": ["reservoir_pool"], "area": [1.0],
                              "area_fraction": [float("nan")], "geometry": [None], "crs": [None], "declared_order": [0]})
    with pytest.raises(RecipeValidationError, match="reservoir pool") as error:
        mode2.generate(units=units)
    assert _code(error) == "pool-rain"
    with pytest.raises(RecipeValidationError, match="reservoir pool") as error:
        single_quantile(units=units, realizations=100)
    assert _code(error) == "pool-rain"


# -- copula secondaries on rainfall ---------------------------------------------------------------------------------

def test_copula_secondaries_on_a_rainfall_recipe_are_refused_by_code() -> None:
    from recipe.test_secondaries import copula_secondary, events  # noqa: PLC0415
    from stochastics.recipe.secondaries import add_secondaries  # noqa: PLC0415

    with pytest.raises(RecipeValidationError, match="volume-frequency") as error:
        add_secondaries(events(design="rainfall-frequency"), [copula_secondary()])
    assert _code(error) == "copula-secondary-design"


# -- Mode 1 point estimates from tables -----------------------------------------------------------------------------

def test_mode1_point_estimate_from_a_tabular_or_stored_point_curve_is_refused_by_code() -> None:
    from pynumerics.distributions import Normal  # noqa: PLC0415

    tabular = TabularFrequencyCurve(UncertainPairedData([0.1, 0.5, 0.9], [Normal(10.0, 1.0), Normal(14.0, 1.0),
                                                                        Normal(20.0, 2.0)]),
                                    variable="AverageFlow", unit_system="USCustomary", duration_hours=2.0)
    with pytest.raises(RecipeValidationError, match="Predictive and FullUncertainty") as error:
        mode1.generate(curve=tabular)
    assert _code(error) == "point-estimate-curve"
    median = StoredPointMedian([0.1, 0.5, 0.9], [10.0, 14.0, 20.0], "USCustomary", 2.0, "BasinAverage", "a" * 64)
    with pytest.raises(RecipeValidationError, match="precipitation") as error:
        mode1.generate(curve=median)
    assert _code(error) == "stored-point-curve"


# -- zero-weight hydrographs ----------------------------------------------------------------------------------------

def test_zero_weight_hydrograph_entries_are_prepared_and_never_sampled() -> None:
    grid = GridDeclaration(1.0, 4, 2.0)
    entries = [HydrographEntry("pulse", series=FlowSeries.regular(0, 1.0, [2.0, 2.0, 0.0, 0.0])),
               HydrographEntry("retired", series=FlowSeries.regular(0, 1.0, [1.0, 3.0, 1.0, 0.0]), weight=0.0),
               HydrographEntry("ramp", series=FlowSeries.regular(0, 1.0, [0.0, 1.0, 2.0, 4.0]), weight=3.0)]
    preparation = prepare_hydrograph_patterns(entries, time_step_hours=1.0, window_steps=4,
                                              critical_duration_hours=2.0)
    prepared = preparation.to_prepared(grid, primary_source_units("Inflow"))
    assert prepared.summary["pattern_key"].tolist() == ["pulse", "ramp"]
    assert preparation.unsampled == ("retired",)
    recipe = mode1.generate(grid=prepared.grid, patterns=prepared.summary, units=prepared.units, events_per_bin=50,
                            seasonality=[1.0] * 12)
    assert set(recipe.patterns["pattern_key"].tolist()) == {"pulse", "ramp"}
    without = [entries[0], entries[2]]
    twin = prepare_hydrograph_patterns(without, time_step_hours=1.0, window_steps=4,
                                       critical_duration_hours=2.0).to_prepared(grid, primary_source_units("Inflow"))
    assert twin.summary.content_sha256 == prepared.summary.content_sha256  # the zero-weight entry leaves no trace
    with pytest.raises(ValueError, match="positive"):
        prepare_hydrograph_patterns([HydrographEntry("only", series=entries[1].series, weight=0.0)],
                                    time_step_hours=1.0, window_steps=4,
                                    critical_duration_hours=2.0).to_prepared(grid, primary_source_units("Inflow"))


# -- chunking -------------------------------------------------------------------------------------------------------

def test_realizations_per_chunk_cuts_whole_realizations_and_keeps_the_fingerprint() -> None:
    plain = _rainfall(realizations=100)
    chunked = _rainfall_chunked(100, 30)
    assert chunked.fingerprint == plain.fingerprint
    assert chunked.events().content_sha256 == plain.events().content_sha256
    assert [chunk.realization_range for chunk in chunked.chunks] == [(0, 29), (30, 59), (60, 89), (90, 99)]
    volume = _volume_chunked(25, 10)
    assert [chunk.realization_range for chunk in volume.chunks] == [(0, 9), (10, 19), (20, 24)]
    with pytest.raises(ValueError, match="realizations_per_chunk"):
        mode2.generate(realizations_per_chunk=10)  # a single pass has no realizations to cut
    for bad in (0, -1, True, 2.5):
        with pytest.raises((TypeError, ValueError), match="realizations_per_chunk"):
            _rainfall_chunked(100, bad)


def _rainfall_chunked(realizations: int, per_chunk):
    from recipe.test_rainfall_full_uncertainty_bootstrap import SEASONALITY, SEED, _storms  # noqa: PLC0415
    from stochastics.recipe.rainfall import generate_rainfall_frequency  # noqa: PLC0415
    from stochastics.sampling.stratify import MagnitudeStratification  # noqa: PLC0415

    data = _storms()
    return generate_rainfall_frequency(
        curve=_depth_curve(), magnitude=MagnitudeStratification(1e-4, 0.9, 5, "normal", "importance_weighted", 0.2),
        grid=data.grid, patterns=data.summary, units=data.units, events_per_bin=4, master_seed=SEED,
        seasonality=SEASONALITY, mode="FullUncertainty", realizations=realizations,
        realizations_per_chunk=per_chunk)


def _volume_chunked(realizations: int, per_chunk: int):
    from recipe.test_rainfall_full_uncertainty_bootstrap import SEASONALITY, SEED, _flow_curve, _hydrographs  # noqa: PLC0415
    from stochastics.sampling.stratify import MagnitudeStratification  # noqa: PLC0415

    data = _hydrographs()
    return generate_volume_frequency(curve=_flow_curve(), magnitude=MagnitudeStratification(1e-4, 0.9, 5, "normal",
                                                                                            "importance_weighted", 0.2),
                                     grid=data.grid, patterns=data.summary, units=data.units, events_per_bin=4,
                                     master_seed=SEED, seasonality=SEASONALITY, mode="FullUncertainty",
                                     realizations=realizations, realizations_per_chunk=per_chunk)


# -- the RRFT realization bounds ------------------------------------------------------------------------------------

def test_rrft_realization_bounds_warn_and_still_generate() -> None:
    assert RRFT_SINGLE_QUANTILE_REALIZATIONS == (100, 10000)
    assert RRFT_FULL_UNCERTAINTY_REALIZATIONS == (10, 1000)
    with pytest.warns(RrftBoundsWarning, match=r"100 to 10,000"):
        recipe = single_quantile(realizations=50)
    assert recipe.manifest.counts.realizations == 50
    with pytest.warns(RrftBoundsWarning, match=r"10 to 1,000"):
        recipe = _rainfall(realizations=1200, events_per_bin=1, bins=2)
    assert recipe.manifest.counts.realizations == 1200
    with warnings.catch_warnings():
        warnings.simplefilter("error", RrftBoundsWarning)
        single_quantile(realizations=100)
        _rainfall(realizations=100)
    assert issubclass(RrftBoundsWarning, UserWarning)


@pytest.mark.usefixtures("pinned_generator_version")
def test_the_limits_leave_the_supported_inputs_unchanged() -> None:
    # Codes and warnings are added to refusals only: an accepted configuration gives the recipe it gave before the
    # limits, byte for byte (these fingerprints are those of the generators before this change, checked against them).
    # Only point recipes of literal curves are pinned: a bootstrap-estimated curve's rows, and so its recipes'
    # fingerprints, differ across platforms (the bootstrap recipes were checked equal to main on Windows).
    import warnings as _warnings  # noqa: PLC0415

    with _warnings.catch_warnings():
        _warnings.simplefilter("ignore", RrftBoundsWarning)
        assert mode1.generate().fingerprint == "769701a50bd6e072791f1acd6d9f22410d87d444eaaa8e559c9e8240957289af"
        assert mode2.generate().fingerprint == "cba20c33738a54735a2a6241b702bc3be75d8b3be1500cd45690b6e622760e2b"


def test_a_refused_call_does_not_warn_about_its_realizations() -> None:
    with warnings.catch_warnings():
        warnings.simplefilter("error", RrftBoundsWarning)
        with pytest.raises(RecipeValidationError):
            single_quantile(grid=GridDeclaration(1.0, 4, 2.0, antecedent_offset_steps=1), realizations=50)


# -- the named error for an unrepresentable quantile ----------------------------------------------------------------

def test_an_unrepresentable_quantile_raises_the_named_error_which_is_a_value_error() -> None:
    from pynumerics.distributions import Normal  # noqa: PLC0415

    from stochastics.apply.frequency import UnrepresentableQuantileError as from_apply  # noqa: PLC0415
    from stochastics.frequency.curve import FrequencyCurve  # noqa: PLC0415
    from stochastics.recipe import UnrepresentableQuantileError  # noqa: PLC0415

    assert from_apply is UnrepresentableQuantileError and issubclass(UnrepresentableQuantileError, ValueError)
    negative = FrequencyCurve.from_distribution(Normal(0.5, 1.0), "PrecipitationDepth", "USCustomary", 2.0,
                                                "BasinAverage")
    with pytest.raises(UnrepresentableQuantileError, match="finite and nonnegative"):
        mode2.generate(curve=negative)
    try:  # an existing ``except ValueError`` caller is unchanged
        mode2.generate(curve=negative)
    except ValueError as error:
        assert str(error) == "Frequency magnitude must be finite and nonnegative at every sampled probability."


def test_the_error_module_imports_nothing_from_the_package() -> None:
    import ast  # noqa: PLC0415
    import inspect  # noqa: PLC0415

    import stochastics._magnitude_errors as leaf  # noqa: PLC0415

    imports = [node for node in ast.walk(ast.parse(inspect.getsource(leaf))) if isinstance(node, (ast.Import,
                                                                                                    ast.ImportFrom))]
    assert all(getattr(node, "module", "") == "__future__" for node in imports)


def test_single_quantile_full_uncertainty_raises_the_named_error_and_does_not_warn() -> None:
    from pynumerics.distributions import Normal  # noqa: PLC0415

    from stochastics.frequency.curve import FrequencyCurve  # noqa: PLC0415
    from stochastics.frequency.ensemble import ParameterEnsemble  # noqa: PLC0415
    from stochastics.recipe import UnrepresentableQuantileError  # noqa: PLC0415

    curve = FrequencyCurve.from_distribution(Normal(0.5, 1.0), "PrecipitationDepth", "USCustomary", 2.0,
                                             "BasinAverage")
    curve.estimate_ensemble(ParameterEnsemble("Normal", [[0.5, 1.0], [0.4, 1.1]], [1.0, 1.0]))
    with warnings.catch_warnings():
        warnings.simplefilter("error", RrftBoundsWarning)  # 50 realizations: a warning would raise here
        with pytest.raises(UnrepresentableQuantileError, match="finite and nonnegative"):
            single_quantile(curve=curve, aep=0.9, realizations=50)


def test_generators_record_the_live_package_version() -> None:
    # The identity pins generate under the version they were recorded at (pinned_generator_version); unpinned, every
    # generator writes the running package's version into its manifest.
    import warnings as _warnings  # noqa: PLC0415

    import stochastics  # noqa: PLC0415

    with _warnings.catch_warnings():
        _warnings.simplefilter("ignore", RrftBoundsWarning)
        recipes = [mode1.generate(), mode2.generate(), single_quantile(realizations=100)]
    assert [recipe.manifest.generator_version for recipe in recipes] == [stochastics.__version__] * 3
