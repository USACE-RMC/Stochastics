"""The response-distribution product: moments, Type 7 percentiles, the Rice-rule histogram and single-quantile recipes."""

from __future__ import annotations

import copy
import json
import math
import pickle

import numpy as np
import pytest
from scipy import stats

import recipe_fixtures as fx
from pynumerics.distributions import GeneralizedExtremeValue
from stochastics.frequency.curve import FrequencyCurve
from stochastics.frequency.enums import FrequencyUncertaintyMethod
from stochastics.postprocess.distribution import (
    RESPONSE_DISTRIBUTION_CONTRACT,
    RESPONSE_DISTRIBUTION_VERSION,
    ResponseDistribution,
    summarize_response_distribution,
    summarize_single_quantile,
)
from stochastics.recipe import ForcingUnitTable, GridDeclaration
from stochastics.recipe.single_quantile import generate_rainfall_single_quantile
from stochastics.responses import ResponseMetadata, RoutedResponses

TARGETS = {"Dam/Outflow": {"units": "cfs", "harvest": "peak"}, "Dam/Stage": {"units": "ft", "harvest": "peak"}}


def _sample() -> np.ndarray:
    """A fixed 1,000-value lognormal sample."""
    return np.random.default_rng(20261111).lognormal(mean=1.0, sigma=0.6, size=1000)


_CURVE: list[FrequencyCurve] = []


def _curve() -> FrequencyCurve:
    """A bootstrap-estimated GEV depth curve: 200 replicates at an ERL of 150 (estimated once)."""
    if not _CURVE:
        curve = FrequencyCurve.from_distribution(GeneralizedExtremeValue(2.2, 0.5, -0.1), "PrecipitationDepth",
                                                 "USCustomary", 2.0, "BasinAverage")
        curve.is_uncertain = True
        curve.method = FrequencyUncertaintyMethod.BOOTSTRAP
        curve.effective_record_length = 150.0
        curve.realizations = 200
        curve.prng_seed = 12345
        curve.estimation_method = "MethodOfMoments"
        curve.estimate()
        _CURVE.append(curve)
    return _CURVE[0]


def _recipe(mode: str = "FullUncertainty"):
    """A single-quantile recipe at AEP 1e-3: 200 realizations of one event each (or one realization of 200)."""
    from stochastics.patterns import PreparedStormPatterns

    grid = GridDeclaration(1.0, 4, 2.0)
    units = ForcingUnitTable({"unit_id": ["upper"], "name": ["Upper"], "kind": ["subbasin"], "area": [10.0],
                              "area_fraction": [1.0], "geometry": [None], "crs": [None], "declared_order": [0]})
    data = PreparedStormPatterns(grid, units, [[[1.0, 1.0, 0.0, 0.0]], [[0.5, 1.5, 0.5, 0.0]]],
                                 pattern_keys=["a", "b"], weights=[1.0, 2.0], eligible_months=[[True] * 12] * 2)
    return generate_rainfall_single_quantile(curve=_curve(), aep=1e-3, realizations=200, patterns=data.summary,
                                             grid=data.grid, master_seed=4242, mode=mode)


def _responses(recipe, outflow: np.ndarray, stage: np.ndarray) -> RoutedResponses:
    """Two targets' routed responses for every event of a recipe."""
    events = recipe.events()
    metadata = ResponseMetadata(recipe.fingerprint, "toy", "", TARGETS, "tests", "0")
    return RoutedResponses.from_wide(metadata, {"event_index": events["event_index"],
                                                "realization_id": events["realization_id"],
                                                "value__Dam/Outflow": outflow, "value__Dam/Stage": stage,
                                                "status": np.zeros(events.rows, np.int8)})


# -- the single-sample summary ---------------------------------------------------------------------------------------

def test_moments_match_reference():
    # Arrange
    values = _sample()

    # Act
    summary = summarize_response_distribution(values)

    # Assert: Numerics' sample (bias-corrected) statistics, the kurtosis in excess of 3
    assert summary.count == 1000
    assert summary.mean == pytest.approx(np.mean(values), rel=1e-12)
    assert summary.standard_deviation == pytest.approx(np.std(values, ddof=1), rel=1e-12)
    assert summary.skewness == pytest.approx(stats.skew(values, bias=False), rel=1e-12)
    assert summary.kurtosis == pytest.approx(stats.kurtosis(values, fisher=True, bias=False), rel=1e-12)


def test_percentiles_type7():
    # Arrange
    values = _sample()
    levels = (0.0, 1.0, 5.0, 25.0, 50.0, 75.0, 95.0, 99.9, 100.0)

    # Act
    summary = summarize_response_distribution(values, percentiles=levels)

    # Assert
    assert tuple(summary.percentiles) == levels
    expected = np.percentile(values, levels, method="linear")
    np.testing.assert_allclose([summary.percentiles[p] for p in levels], expected, rtol=1e-14, atol=0.0)


def test_default_percentiles():
    summary = summarize_response_distribution(_sample())
    assert tuple(summary.percentiles) == (5.0, 25.0, 50.0, 75.0, 95.0)


def test_rice_bins():
    # Arrange
    values = _sample()

    # Act
    summary = summarize_response_distribution(values)

    # Assert
    assert len(summary.histogram_counts) == 20
    assert len(summary.histogram_edges) == 21
    assert int(np.sum(summary.histogram_counts)) == 1000
    assert summary.histogram_edges[0] == values.min()
    assert summary.histogram_edges[-1] == values.max()
    assert np.all(np.diff(summary.histogram_edges) > 0)


@pytest.mark.parametrize(("n", "bins"), [(1, 2), (7, 4), (8, 4), (9, 5), (125, 10), (126, 11), (1000, 20)])
def test_rice_bin_count_is_exact(n, bins):
    summary = summarize_response_distribution(np.arange(1.0, n + 1.0))
    assert len(summary.histogram_counts) == bins
    assert int(np.sum(summary.histogram_counts)) == n


def test_equal_weights_match_the_unweighted_summary():
    # Arrange
    values = _sample()

    # Act
    plain = summarize_response_distribution(values)
    weighted = summarize_response_distribution(values, np.full(values.size, 1.0 / values.size))

    # Assert
    assert weighted.mean == pytest.approx(plain.mean, rel=1e-12)
    assert weighted.standard_deviation == pytest.approx(plain.standard_deviation, rel=1e-12)
    assert weighted.skewness == pytest.approx(plain.skewness, rel=1e-10)
    assert weighted.kurtosis == pytest.approx(plain.kurtosis, rel=1e-10)
    for p, value in plain.percentiles.items():
        assert weighted.percentiles[p] == pytest.approx(value, rel=1e-12)
    np.testing.assert_array_equal(weighted.histogram_counts, plain.histogram_counts)


@pytest.mark.parametrize("weights", [None, np.full(50, 0.02)])
def test_a_constant_sample_has_zero_deviation_and_undefined_shape(weights):
    summary = summarize_response_distribution(np.full(50, 7.175812563781603), weights)
    assert summary.mean == 7.175812563781603
    assert summary.standard_deviation == 0.0
    assert np.isnan(summary.skewness) and np.isnan(summary.kurtosis)
    assert set(summary.percentiles.values()) == {7.175812563781603}
    assert int(np.sum(summary.histogram_counts)) == 50


def test_round_trip_dict():
    # Arrange
    summary = summarize_response_distribution(_sample())

    # Act
    document = summary.to_dict()
    back = ResponseDistribution.from_dict(document)

    # Assert
    assert document["contract"] == RESPONSE_DISTRIBUTION_CONTRACT == "stochastics.results.response-distribution"
    assert document["version"] == RESPONSE_DISTRIBUTION_VERSION == "1.0"
    assert back.to_dict() == document
    assert back.percentiles == summary.percentiles
    np.testing.assert_array_equal(back.histogram_edges, summary.histogram_edges)
    np.testing.assert_array_equal(back.histogram_counts, summary.histogram_counts)


def _same(a: dict, b: dict) -> bool:
    """NaN-aware equality of two ``to_dict`` documents (None and NaN both stand for a non-finite value)."""
    def norm(value):
        if isinstance(value, float) and math.isnan(value):
            return None
        if isinstance(value, list):
            return [norm(v) for v in value]
        return value
    return {k: norm(v) for k, v in a.items()} == {k: norm(v) for k, v in b.items()}


@pytest.mark.parametrize("values", [np.full(50, 7.175812563781603), np.array([1.0, 3.0])])
def test_round_trip_dict_with_undefined_statistics(values):
    # Arrange
    summary = summarize_response_distribution(values)

    # Act
    document = summary.to_dict()
    text = json.dumps(document, allow_nan=False)
    back = ResponseDistribution.from_dict(json.loads(text))

    # Assert: the undefined statistics are written as None and read back as NaN
    assert document["skewness"] is None and document["kurtosis"] is None
    assert math.isnan(back.skewness) and math.isnan(back.kurtosis)
    for name in ("count", "mean", "standard_deviation"):
        assert getattr(back, name) == getattr(summary, name)
    assert back.percentiles == summary.percentiles
    assert _same(back.to_dict(), document)
    np.testing.assert_array_equal(back.histogram_edges, summary.histogram_edges)
    np.testing.assert_array_equal(back.histogram_counts, summary.histogram_counts)


def test_percentiles_are_read_only():
    summary = summarize_response_distribution(_sample())
    with pytest.raises(TypeError):
        summary.percentiles[50.0] = 0.0
    with pytest.raises(ValueError):
        summary.histogram_counts[0] = 0


@pytest.mark.parametrize("values", [_sample(), np.array([1.0, 3.0])])
def test_pickle_and_deepcopy_round_trip(values):
    # Arrange
    summary = summarize_response_distribution(values)

    for back in (pickle.loads(pickle.dumps(summary)), copy.deepcopy(summary)):
        # Assert: the same record, still read-only
        assert type(back) is ResponseDistribution
        assert _same(back.to_dict(), summary.to_dict())
        assert back.percentiles == summary.percentiles
        with pytest.raises(TypeError):
            back.percentiles[50.0] = 0.0
        with pytest.raises(ValueError):
            back.histogram_counts[0] = 0


def test_a_string_of_percentiles_is_refused():
    with pytest.raises(TypeError, match="percentiles"):
        summarize_response_distribution([1.0, 2.0], percentiles="50")


def test_from_dict_refuses_another_contract():
    document = summarize_response_distribution(_sample()).to_dict()
    with pytest.raises(ValueError, match="contract"):
        ResponseDistribution.from_dict({**document, "contract": "other"})
    with pytest.raises(ValueError, match="version"):
        ResponseDistribution.from_dict({**document, "version": "2.0"})


@pytest.mark.parametrize(("values", "weights", "kwargs", "error", "match"), [
    ([], None, {}, ValueError, "values"),
    ([[1.0, 2.0]], None, {}, ValueError, "values"),
    ([1.0, np.nan], None, {}, ValueError, "values"),
    ([1.0, np.inf], None, {}, ValueError, "values"),
    ([1.0, 2.0], [1.0], {}, ValueError, "weights"),
    ([1.0, 2.0], [1.0, -1.0], {}, ValueError, "weights"),
    ([1.0, 2.0], [0.0, 0.0], {}, ValueError, "weights"),
    ([1.0, 2.0], [1.0, np.nan], {}, ValueError, "weights"),
    ([1.0, 2.0], None, {"percentiles": (101.0,)}, ValueError, "percentiles"),
    ([1.0, 2.0], None, {"percentiles": (5.0, 5.0)}, ValueError, "percentiles"),
    ([1.0, 2.0], None, {"percentiles": ()}, ValueError, "percentiles"),
])
def test_invalid_inputs_are_refused(values, weights, kwargs, error, match):
    with pytest.raises(error, match=match):
        summarize_response_distribution(values, weights, **kwargs)


# -- single-quantile recipes -----------------------------------------------------------------------------------------

def test_single_quantile_summary_keys():
    # Arrange
    recipe = _recipe()
    events = recipe.events()
    outflow = 1000.0 * events["magnitude"]
    stage = 10.0 + np.sqrt(events["magnitude"])

    # Act
    summaries = summarize_single_quantile(recipe, _responses(recipe, outflow, stage))

    # Assert
    assert tuple(summaries) == ("magnitude", "Dam/Outflow", "Dam/Stage")
    assert summaries["magnitude"].count == 200
    assert summaries["magnitude"].mean == pytest.approx(np.mean(events["magnitude"]), rel=1e-12)
    assert summaries["Dam/Outflow"].mean == pytest.approx(np.mean(outflow), rel=1e-12)
    assert summaries["Dam/Stage"].percentiles[50.0] == pytest.approx(np.percentile(stage, 50.0), rel=1e-12)


def test_single_quantile_magnitude_only_and_mapping():
    # Arrange
    recipe = _recipe()
    magnitude = recipe.events()["magnitude"]

    # Act
    alone = summarize_single_quantile(recipe)
    mapped = summarize_single_quantile(recipe, {"flow": 2.0 * magnitude}, percentiles=(10, 90))

    # Assert
    assert tuple(alone) == ("magnitude",)
    assert tuple(mapped) == ("magnitude", "flow")
    assert tuple(mapped["flow"].percentiles) == (10.0, 90.0)
    assert mapped["flow"].mean == pytest.approx(2.0 * alone["magnitude"].mean, rel=1e-12)


def test_refuses_other_design():
    recipe = fx.mode2_recipe()
    with pytest.raises(ValueError, match="rainfall-single-quantile"):
        summarize_single_quantile(recipe)


def test_refuses_missing_or_non_finite_responses():
    # Arrange
    recipe = _recipe()
    magnitude = recipe.events()["magnitude"]
    stage = magnitude.copy()
    stage[3] = np.nan
    flow = magnitude.copy()
    flow[5] = np.inf

    # Act / Assert
    with pytest.raises(ValueError, match="Dam/Stage"):
        summarize_single_quantile(recipe, _responses(recipe, magnitude, stage))
    with pytest.raises(ValueError, match="flow"):
        summarize_single_quantile(recipe, {"flow": flow})
    with pytest.raises(ValueError, match="flow"):
        summarize_single_quantile(recipe, {"flow": magnitude[:-1]})
    with pytest.raises(ValueError, match="magnitude"):
        summarize_single_quantile(recipe, {"magnitude": magnitude})


def test_refuses_responses_with_an_absent_row():
    # Arrange
    recipe = _recipe()
    events = recipe.events()
    metadata = ResponseMetadata(recipe.fingerprint, "toy", "", TARGETS, "tests", "0")
    keep = slice(1, None)
    responses = RoutedResponses.from_wide(metadata, {"event_index": events["event_index"][keep],
                                                     "realization_id": events["realization_id"][keep],
                                                     "value__Dam/Outflow": events["magnitude"][keep],
                                                     "status": np.zeros(events.rows - 1, np.int8)})

    # Act / Assert
    with pytest.raises(ValueError, match="Dam/Outflow"):
        summarize_single_quantile(recipe, responses)


def test_refuses_a_non_recipe():
    with pytest.raises(TypeError, match="recipe"):
        summarize_single_quantile({"design": "rainfall-single-quantile"})


def test_point_estimate_summarizes_every_event_of_its_one_realization():
    # Arrange: PointEstimate is one realization of R events, every magnitude the point quantile
    recipe = _recipe(mode="PointEstimate")
    events = recipe.events()

    # Act
    summary = summarize_single_quantile(recipe, {"flow": 3.0 * events["magnitude"]})

    # Assert
    assert np.unique(events["realization_id"]).size == 1
    assert summary["magnitude"].count == summary["flow"].count == events.rows == 200
    assert summary["magnitude"].standard_deviation == 0.0
    assert summary["magnitude"].percentiles[50.0] == events["magnitude"][0]
