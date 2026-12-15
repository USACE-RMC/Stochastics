"""Expected-probability table persistence and deterministic application contracts."""
from copy import deepcopy
import numpy as np
import pytest
from stochastics.recipe.rainfall import StoredPointMean
from stochastics.apply.frequency import frequency_magnitudes, validate_frequency_decisions
from stochastics.sampling.stratify import MagnitudeStratification
from test_rainfall_generator import generate


def table():
    return StoredPointMean((.99, .5, .01), (1., 10., 30.), "USCustomary", 2., "BasinAverage", "a"*64, "b"*64)


def test_exact_expected_table_reopens_without_any_ensemble_or_estimator(tmp_path):
    from stochastics.recipe.parquet import write_recipe, read_recipe
    source = table()
    recipe = generate(curve=source)
    write_recipe(tmp_path / "recipe", recipe)
    reopened = read_recipe(tmp_path / "recipe")
    document = reopened.manifest.inputs["frequency_point_mean_document"]
    restored = StoredPointMean.from_document(document)
    assert restored.to_document() == source.to_document()
    np.testing.assert_array_equal(frequency_magnitudes(restored, reopened.events()["nonexceedance"]).view(np.uint64),
                                  recipe.events()["magnitude"].view(np.uint64))
    assert "parameter_sets" not in document
    assert recipe.fingerprint == reopened.fingerprint


@pytest.mark.parametrize("field", ["values", "aeps", "source_content_hash", "source_ensemble_sha256", "version"])
def test_changed_expected_table_document_is_refused(field):
    document = deepcopy(table().to_document())
    if field in ("values", "aeps"):
        document[field][1] *= .99
    else:
        document[field] = "changed"
    with pytest.raises(ValueError):
        StoredPointMean.from_document(document)


def test_owner_validator_refuses_consistent_depth_replacement_and_changed_skip():
    from stochastics.recipe import Recipe
    source = table()
    recipe = generate(curve=source)
    magnitude = MagnitudeStratification(.1, .9, 2, "uniform", "midpoint")
    validate_frequency_decisions(recipe, source, magnitude)
    for field in ("magnitude", "status"):
        columns = {k: np.array(v, copy=True) for k,v in recipe.events().columns.items()}
        if field == "magnitude":
            for name in ("magnitude", "target", "scale_factor"):
                columns[name][0] *= 2
        else:
            columns[field][0] = 1
        changed = Recipe.build(recipe.manifest, columns, realizations=recipe.realizations, strata=recipe.strata,
                               units=recipe.units, patterns=recipe.patterns, slots=recipe.slots)
        with pytest.raises(ValueError, match="magnitude|skip"):
            validate_frequency_decisions(changed, source, magnitude)


def test_owner_validator_refuses_valid_depth_under_the_wrong_stratum_mass():
    from stochastics.recipe import Recipe
    source = table()
    recipe = generate(curve=source)
    columns = {k: np.array(v, copy=True) for k,v in recipe.events().columns.items()}
    for name in ("nonexceedance", "magnitude", "target", "scale_factor"):
        columns[name][0] = columns[name][2]
    changed = Recipe.build(recipe.manifest, columns, realizations=recipe.realizations, strata=recipe.strata,
                           units=recipe.units, patterns=recipe.patterns, slots=recipe.slots)
    with pytest.raises(ValueError, match="stratum"):
        validate_frequency_decisions(changed, source, MagnitudeStratification(.1, .9, 2, "uniform", "midpoint"))


def test_exact_declared_bin_endpoints_remain_valid_without_tolerance_or_clamping():
    from stochastics.recipe import Recipe
    source = table()
    recipe = generate(curve=source)
    magnitude = MagnitudeStratification(.1, .9, 2, "uniform", "midpoint")
    magnitude.initialize()
    columns = {k: np.array(v, copy=True) for k,v in recipe.events().columns.items()}
    columns["nonexceedance"] = np.array([v for b in magnitude.stratification_bins for v in (b.lower_bound,b.upper_bound)])
    columns["magnitude"] = frequency_magnitudes(source, columns["nonexceedance"])
    columns["target"] = columns["magnitude"].copy()
    columns["scale_factor"] = columns["target"]/2
    changed = Recipe.build(recipe.manifest, columns, realizations=recipe.realizations, strata=recipe.strata,
                           units=recipe.units, patterns=recipe.patterns, slots=recipe.slots)
    validate_frequency_decisions(changed, source, magnitude)


def test_expected_probability_is_not_arithmetic_mean_of_parameter_quantiles():
    from stochastics.frequency.expected import summarize_ensemble
    from pynumerics.distributions import Gumbel
    from stochastics.frequency.tabular import create_tabulated_curve
    aeps = np.array([.9, .5, .1, .01, .001])
    rows = np.array([[2., .3], [8., 2.]])
    summary = summarize_ensemble(Gumbel(5., 1.), rows, 1-aeps)
    expected = create_tabulated_curve(aeps, summary.mean_curve)
    np.testing.assert_array_equal(np.asarray(expected.inverse_cdf(1-aeps)).view(np.uint64), summary.mean_curve.view(np.uint64))
    quantile_mean = np.mean([Gumbel(*row).inverse_cdf(1-aeps) for row in rows], axis=0)
    assert not np.array_equal(summary.mean_curve, quantile_mean)
    assert summary.mean_curve[-1] > quantile_mean[-1]


class _Events:
    """A recipe stand-in holding only the event columns the validator reads."""

    def __init__(self, columns):
        self.columns = columns

    def events(self):
        return self.columns


def _decisions(source, magnitude, ids, probabilities):
    probabilities = np.asarray(probabilities, dtype=np.float64)
    return _Events({"stratum_id": np.asarray(ids, dtype=np.int32), "nonexceedance": probabilities,
                    "magnitude": frequency_magnitudes(source, probabilities),
                    "status": np.asarray([int(magnitude.should_skip(float(p))) for p in probabilities])})


def test_normal_scale_edge_draws_inside_the_reachable_range_are_accepted():
    # On the normal scale cdf(ppf(bound)) does not round-trip: the draws at u = 0 and u = 1 - 2**-53 can land a few
    # ulps outside the declared bin (bin 3 here lies 4 ulps above its upper bound). They are the sampler's own bits.
    source = table()
    magnitude = MagnitudeStratification(1e-3, 0.9, 40, "normal", "uniform_in_variate")
    magnitude.initialize()
    bins = magnitude.stratification_bins
    edges = [(3, 1 - 2**-53), (5, 0.0), (12, 0.0), (16, 0.0), (25, 0.0)]
    probabilities = [float(magnitude.sample_bin(i, [u])[0][0]) for i, u in edges]
    outside = [p < bins[i].lower_bound or p > bins[i].upper_bound for (i, _), p in zip(edges, probabilities)]
    assert all(outside)
    validate_frequency_decisions(_decisions(source, magnitude, [i for i, _ in edges], probabilities), source,
                                 magnitude)


@pytest.mark.parametrize(("index", "u", "direction"), [(3, 1 - 2**-53, 1.0), (10, 0.0, 0.0)])
def test_one_ulp_beyond_the_reachable_range_is_refused(index, u, direction):
    source = table()
    magnitude = MagnitudeStratification(1e-3, 0.9, 40, "normal", "uniform_in_variate")
    magnitude.initialize()
    beyond = float(np.nextafter(magnitude.sample_bin(index, [u])[0][0], direction))
    with pytest.raises(ValueError, match="stratum bounds"):
        validate_frequency_decisions(_decisions(source, magnitude, [index], [beyond]), source, magnitude)


def test_skipped_events_need_no_table_coverage_and_hold_the_end_node():
    """A skipped event is never routed: its probability may lie outside the table, whose end node it holds (the
    tabular inverse), while a routed probability outside the table is still refused."""
    source = StoredPointMean((.5, .3, .1), (5., 10., 20.), "USCustomary", 2., "BasinAverage", "a"*64, "b"*64)
    magnitude = MagnitudeStratification(.1, .9, 2, "uniform", "midpoint", skip_event_aep=.5)
    recipe = generate(curve=source, magnitude=magnitude)
    events = recipe.events()
    skipped = events["status"] == 1
    assert skipped.tolist() == [True, True, False, False]
    assert np.all(events["nonexceedance"][skipped] < .5)
    np.testing.assert_array_equal(events["magnitude"][skipped], [5., 5.])
    validate_frequency_decisions(recipe, source, magnitude)
    with pytest.raises(ValueError, match="cover"):
        frequency_magnitudes(source, events["nonexceedance"])
    np.testing.assert_array_equal(frequency_magnitudes(source, events["nonexceedance"], skipped=skipped),
                                  events["magnitude"])
