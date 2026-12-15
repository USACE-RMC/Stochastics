"""Mode 2 recipes recover their inputs: the magnitude law, the seasonality, the pattern selection and the scaling.

``generate_rainfall_frequency`` turns a frequency curve, an areal-reduction factor, twelve month weights and a
weighted, month-eligible pattern set into event decisions. These tests read the decisions back, on a synthetic
problem whose truth is known exactly, and check that they reproduce what went in:

- **The magnitude law.** Each replication is one recipe (its own master seed) whose routed response is taken to
  be the event's basin-average target depth, read by the post-processor (``EventTable.from_recipe`` and
  ``assemble`` with ``StratifiedAnnual``). The truth at a level ``x`` is ``S(x / f)``, the curve's exceedance
  probability at the level over the fixed areal factor ``f``. Under ``uniform_in_probability`` and
  ``importance_weighted`` the replication mean is the truth within ``K_SE`` standard errors of the mean, and under
  ``uniform_in_probability`` the reported variance matches the spread of the replications. ``uniform_in_variate``
  and ``midpoint`` are quadrature rules: the first equals its own quadrature expectation within ``K_SE`` standard
  errors and sits above the truth at levels inside a bin; the second is deterministic, every event at its bin's
  midpoint, and the estimate is the sum of the masses of the bins whose midpoint lies above the level. They are
  not asserted unbiased (``docs/reference/sampling-verification.md``).
- **The seasonality.** The month counts of a large recipe follow the normalized month weights (Pearson's
  chi-squared at ``ALPHA``, family-wise over the tests of the module); a zero-weight month is never drawn.
- **The pattern selection.** In each drawn month the pattern counts follow the normalized weights of the patterns
  eligible in that month (chi-squared, same family), and an ineligible pattern is never drawn.
- **The scaling identities**, exact: the areal factor is the fixed factor or the duration curve's factor at the
  critical duration, ``target = magnitude * areal_factor`` and ``scale_factor = target / peak_value`` bit for bit,
  the materialized event is the prepared pattern times the factor (the whole pattern, or the peak window only),
  and the materialized basin-average depth over the peak window is the target to round-off.

The month and pattern streams are independent of the magnitude stream, so their columns are the same bits under
the four within-bin rules at one seed (asserted). The problem is synthetic; this is numerical verification of the
generator, not a scientific validation of any rainfall-frequency study.
"""

from __future__ import annotations

import numpy as np
import pytest
from pynumerics.distributions import create_distribution, GeneralizedExtremeValue, Gumbel

from stochastics.apply import write_rainfall_event
from stochastics.frequency.arf_table import ArealReductionFactor
from stochastics.frequency.curve import FrequencyCurve
from stochastics.patterns import PreparedStormPatterns
from stochastics.postprocess.assemble import assemble
from stochastics.postprocess.measures import StratifiedAnnual
from stochastics.postprocess.table import EventTable
from stochastics.recipe import ForcingUnitTable, GridDeclaration
from stochastics.recipe.rainfall import generate_rainfall_frequency
from stochastics.responses import ResponseMetadata, ResponseStatus, ResponseTable, RoutedResponses
from stochastics.sampling.stratify import MagnitudeStratification
from stochastics.transposition.patterns import find_peak
from stochastics.transposition.scaling import compute_scale_factor

K_SE = 5.0
"""The number of standard errors every agreement assertion allows, declared before any draw."""
VARIANCE_BAND = 3.0
"""Reported over between-replication variance must lie in ``[1 / VARIANCE_BAND, VARIANCE_BAND]``."""
ALPHA = 1e-3
"""The family-wise false-alarm probability of the module's chi-squared tests (Bonferroni over ``CHI2_TESTS``)."""
CHI2_TESTS = 12
"""The chi-squared tests of the module: the month counts and the pattern counts of each of eleven drawn months."""
DEPTH_RELATIVE = 1e-12
"""The relative round-off allowed between a materialized peak-window depth and its target."""
REPLICATIONS = 200
"""Independent recipes per within-bin rule."""
BINS = 20
"""The screening configuration's bin count."""
EVENTS_PER_BIN = 50
"""Events per bin of a replication."""
LARGE_EVENTS_PER_BIN = 500
"""Events per bin of the recipe whose months and patterns are counted."""
TARGET_AEPS = np.array([0.05, 5e-3, 5e-4, 5e-5, 5e-6, 5e-7])
"""The annual exceedance probabilities of the test levels, inside bins away from the edges."""
SEED = 20261024
"""The first replication's master seed; replication ``r`` uses ``SEED + r``."""

AREAL_FACTOR = 0.85
"""The fixed areal-reduction factor of the point curve."""
DISTRIBUTION = GeneralizedExtremeValue(2.0, 0.6, -0.1)
"""The point-depth parent, inches over the critical duration."""
REDUCED = Gumbel(0.0, 1.0)
"""The stratification's reduced variate."""
SEASONALITY = np.array([1.0, 1.0, 2.0, 3.0, 4.0, 6.0, 8.0, 6.0, 4.0, 2.0, 0.0, 1.0])
"""Month weights, January first; November has none."""
PATTERN_WEIGHTS = np.array([1.0, 2.0, 3.0, 0.5])
"""Selection weights of the four patterns."""
ELIGIBLE = np.zeros((4, 12), dtype=bool)
"""Month eligibility: pattern 0 always, 1 April to September, 2 October to March, 3 June to August."""
ELIGIBLE[0] = True
ELIGIBLE[1, 3:9] = True
ELIGIBLE[2, [9, 10, 11, 0, 1, 2]] = True
ELIGIBLE[3, 5:8] = True
TARGET = "Basin/Depth"
"""The response target: the event's basin-average depth over the critical duration."""


def prepared() -> PreparedStormPatterns:
    """Four two-subbasin patterns on a 24-step hourly window with a six-hour critical duration."""
    grid = GridDeclaration(1.0, 24, 6.0)
    units = ForcingUnitTable({"unit_id": ["a", "b"], "name": ["A", "B"], "kind": ["subbasin"] * 2,
                              "area": [30.0, 70.0], "area_fraction": [0.3, 0.7], "geometry": [None] * 2,
                              "crs": [None] * 2, "declared_order": [0, 1]})
    values = np.random.default_rng(7).random((4, 2, 24))
    return PreparedStormPatterns(grid, units, values, pattern_keys=["a", "b", "c", "d"],
                                 weights=PATTERN_WEIGHTS.tolist(), eligible_months=ELIGIBLE)


PATTERNS = prepared()
"""The prepared patterns every recipe of the module uses."""


def point_curve() -> FrequencyCurve:
    """The certain point-depth curve."""
    return FrequencyCurve.from_distribution(DISTRIBUTION, "PrecipitationDepth", "USCustomary", 6.0, "Point")


def generate(rule: str, seed: int, *, events_per_bin: int = EVENTS_PER_BIN, bins: int = BINS,
             curve: FrequencyCurve | None = None, areal_reduction: ArealReductionFactor | None = None,
             scaling_mode: str = "entire_pattern"):
    """One PointEstimate recipe of the module's problem."""
    curve = point_curve() if curve is None else curve
    if areal_reduction is None and curve.depth_basis.value == "Point":
        areal_reduction = ArealReductionFactor(AREAL_FACTOR)
    return generate_rainfall_frequency(
        curve=curve, magnitude=MagnitudeStratification(1e-8, 0.99, bins, "gumbel", rule), grid=PATTERNS.grid,
        patterns=PATTERNS.summary, units=PATTERNS.units, events_per_bin=events_per_bin, master_seed=seed,
        seasonality=SEASONALITY.tolist(), areal_reduction=areal_reduction, scaling_mode=scaling_mode)


def responses(recipe) -> RoutedResponses:
    """The routed responses of a model whose response is the event's target depth."""
    events = recipe.events()
    status = np.where(events["status"] == 0, ResponseStatus.ROUTED, ResponseStatus.NOT_ROUTED).astype(np.int8)
    metadata = ResponseMetadata(recipe_fingerprint=recipe.fingerprint, model="target-depth",
                                model_identity="0" * 64, targets={TARGET: {"units": "in", "harvest": "peak"}},
                                generator="stochastics", generator_version="0")
    return RoutedResponses(metadata, ResponseTable({
        "event_index": events["event_index"], "realization_id": events["realization_id"],
        "target_id": np.array([TARGET] * events.rows, dtype=object),
        "value": np.where(status == ResponseStatus.ROUTED, events["target"], np.nan), "status": status}))


def levels() -> np.ndarray:
    """The target-depth levels at the target AEPs: the areal factor times the curve's quantiles."""
    return AREAL_FACTOR * np.asarray(DISTRIBUTION.inverse_cdf(1.0 - TARGET_AEPS), dtype=np.float64)


def read(recipe) -> tuple[np.ndarray, np.ndarray]:
    """The post-processor's AEP estimates and standard errors at the levels."""
    curve = assemble(EventTable.from_recipe(recipe, responses(recipe)), StratifiedAnnual(), levels=levels(),
                     aeps=[0.5])
    return curve.aep_at_level[0], curve.standard_error[0]


def replicate(rule: str) -> dict[str, np.ndarray]:
    """Replicate a rule over independent master seeds and summarize per level."""
    runs = [read(generate(rule, SEED + r)) for r in range(REPLICATIONS)]
    estimates = np.array([run[0] for run in runs])
    variance = estimates.var(axis=0, ddof=1)
    return {"mean": estimates.mean(axis=0), "variance": variance,
            "standard_error_of_mean": np.sqrt(variance / REPLICATIONS),
            "reported_variance": (np.array([run[1] for run in runs]) ** 2).mean(axis=0)}


def strata(rule: str, bins: int = BINS) -> MagnitudeStratification:
    """The initialized stratification of a rule."""
    result = MagnitudeStratification(1e-8, 0.99, bins, "gumbel", rule)
    result.initialize()
    return result


def chi_squared_critical(degrees_of_freedom: int) -> float:
    """The chi-squared quantile at ``1 - ALPHA / CHI2_TESTS`` (Numerics ``ChiSquared``)."""
    return float(create_distribution("ChiSquared", [degrees_of_freedom]).inverse_cdf(1.0 - ALPHA / CHI2_TESTS))


def pearson(counts: np.ndarray, probabilities: np.ndarray) -> float:
    """Pearson's statistic of observed counts against category probabilities (all positive)."""
    expected = counts.sum() * probabilities
    return float(((counts - expected) ** 2 / expected).sum())


@pytest.fixture(scope="module")
def large():
    """A ten-thousand-event recipe for the month and pattern counts."""
    return generate("uniform_in_probability", SEED, events_per_bin=LARGE_EVENTS_PER_BIN)


# -- the magnitude law ---------------------------------------------------------------------------------------------

def test_the_levels_sit_inside_bins_away_from_the_edges() -> None:
    bins = strata("uniform_in_probability").stratification_bins
    for aep in TARGET_AEPS.tolist():
        inside = next(b for b in bins if b.lower_bound < 1.0 - aep <= b.upper_bound)
        fraction = (1.0 - aep - inside.lower_bound) / (inside.upper_bound - inside.lower_bound)
        assert 0.05 < fraction < 0.95, (aep, fraction)


def test_the_post_processor_read_is_the_stratified_measure_on_the_recipe_columns() -> None:
    recipe = generate("importance_weighted", SEED)
    events = recipe.events()
    direct = StratifiedAnnual().curve(events["target"], events["weight"], events["stratum_id"], None, levels(),
                                      [0.5])
    estimate, standard_error = read(recipe)
    np.testing.assert_array_equal(estimate, direct.aep_at_level)
    np.testing.assert_array_equal(standard_error, direct.standard_error)


@pytest.mark.parametrize("rule", ["uniform_in_probability", "importance_weighted"])
def test_unbiased_rules_recover_the_frequency_curve(rule: str) -> None:
    result = replicate(rule)
    deviation = np.abs(result["mean"] - TARGET_AEPS)
    assert np.all(deviation <= K_SE * result["standard_error_of_mean"]), (result["mean"], TARGET_AEPS)
    if rule == "uniform_in_probability":
        # The stratified binomial form assumes equal weights within a bin, which importance weighting breaks.
        ratio = result["reported_variance"] / result["variance"]
        assert np.all((ratio >= 1.0 / VARIANCE_BAND) & (ratio <= VARIANCE_BAND)), ratio


def uniform_in_variate_expectation(aeps: np.ndarray) -> np.ndarray:
    """The exact expectation of the uniform-in-variate estimate at each AEP (levels inside interior bins)."""
    stratification = strata("uniform_in_variate")
    result = np.zeros(aeps.size)
    for i, aep in enumerate(aeps.tolist()):
        q = 1.0 - aep
        for b, bin_ in enumerate(stratification.stratification_bins):
            if bin_.lower_bound >= q:
                result[i] += bin_.weight
            elif bin_.upper_bound > q:
                lower = stratification.variate_lower_bound(b)
                upper = stratification.variate_upper_bound(b)
                result[i] += bin_.weight * (upper - float(REDUCED.inverse_cdf(q))) / (upper - lower)
    return result


def test_uniform_in_variate_recovers_its_quadrature_expectation_not_the_curve() -> None:
    result = replicate("uniform_in_variate")
    expectation = uniform_in_variate_expectation(TARGET_AEPS)
    assert np.all(np.abs(result["mean"] - expectation) <= K_SE * result["standard_error_of_mean"])
    # Uniform draws in the reduced variate over-weight a bin's upper end: the expectation lies above the truth
    # inside a bin (the documented quadrature error), by more than the replications can resolve.
    assert np.all(expectation - TARGET_AEPS > K_SE * result["standard_error_of_mean"]), expectation / TARGET_AEPS


def test_midpoint_places_every_event_at_its_bin_midpoint_and_reads_the_bin_sum() -> None:
    recipe = generate("midpoint", SEED)
    events = recipe.events()
    bins = strata("midpoint").stratification_bins
    midpoints = np.array([b.midpoint for b in bins])
    np.testing.assert_array_equal(events["nonexceedance"], midpoints[events["stratum_id"]])
    np.testing.assert_array_equal(events["magnitude"],
                                  np.asarray(DISTRIBUTION.inverse_cdf(events["nonexceedance"]), dtype=np.float64))
    expected = np.array([sum(b.weight for b in bins if b.midpoint > 1.0 - aep) for aep in TARGET_AEPS.tolist()])
    np.testing.assert_allclose(read(recipe)[0], expected, rtol=1e-12)
    # A second seed changes nothing in the magnitudes: the rule draws no magnitude uniform.
    np.testing.assert_array_equal(generate("midpoint", SEED + 1).events()["magnitude"], events["magnitude"])


# -- the seasonality and the pattern selection ----------------------------------------------------------------------

def test_month_counts_follow_the_seasonality(large) -> None:
    months = large.events()["month"].astype(np.int64)
    counts = np.bincount(months - 1, minlength=12).astype(np.float64)
    positive = SEASONALITY > 0
    assert np.all(counts[~positive] == 0)
    probabilities = SEASONALITY[positive] / SEASONALITY.sum()
    statistic = pearson(counts[positive], probabilities)
    assert statistic <= chi_squared_critical(int(positive.sum()) - 1), statistic


def test_pattern_counts_follow_the_eligible_weights_in_each_month(large) -> None:
    events = large.events()
    months = events["month"].astype(np.int64)
    pattern_ids = events["pattern_id"].astype(np.int64)
    tested = 0
    for month in range(1, 13):
        drawn = pattern_ids[months == month]
        if not drawn.size:
            continue
        eligible = ELIGIBLE[:, month - 1]
        counts = np.bincount(drawn, minlength=len(PATTERN_WEIGHTS)).astype(np.float64)
        assert np.all(counts[~eligible] == 0), (month, counts)
        if eligible.sum() > 1:
            probabilities = PATTERN_WEIGHTS[eligible] / PATTERN_WEIGHTS[eligible].sum()
            statistic = pearson(counts[eligible], probabilities)
            assert statistic <= chi_squared_critical(int(eligible.sum()) - 1), (month, statistic)
        tested += 1
    assert tested == CHI2_TESTS - 1


def test_month_and_pattern_draws_do_not_depend_on_the_within_bin_rule() -> None:
    reference = generate("uniform_in_probability", SEED).events()
    for rule in ("importance_weighted", "uniform_in_variate", "midpoint"):
        events = generate(rule, SEED).events()
        for column in ("month", "pattern_id", "event_start"):
            np.testing.assert_array_equal(events[column], reference[column])


# -- the areal-reduction and scaling identities ---------------------------------------------------------------------

def test_a_fixed_areal_factor_scales_the_basin_average_magnitudes_exactly() -> None:
    point = generate("importance_weighted", SEED).events()
    basin_curve = FrequencyCurve.from_distribution(DISTRIBUTION, "PrecipitationDepth", "USCustomary", 6.0)
    basin = generate("importance_weighted", SEED, curve=basin_curve).events()
    for column in ("nonexceedance", "magnitude", "weight", "month", "pattern_id"):
        np.testing.assert_array_equal(point[column], basin[column])
    np.testing.assert_array_equal(point["areal_factor"], np.full(point.rows, AREAL_FACTOR))
    np.testing.assert_array_equal(point["target"], point["magnitude"] * AREAL_FACTOR)
    np.testing.assert_array_equal(basin["areal_factor"], np.ones(basin.rows))
    np.testing.assert_array_equal(basin["target"], basin["magnitude"])


def test_a_duration_curve_applies_its_factor_at_the_critical_duration() -> None:
    curve = ArealReductionFactor(durations_hours=[1.0, 24.0], factors=[0.7, 0.95])
    events = generate("uniform_in_probability", SEED, areal_reduction=curve).events()
    factor = curve.get_factor(PATTERNS.grid.critical_duration_hours)
    assert 0.7 < factor < 0.95
    np.testing.assert_array_equal(events["areal_factor"], np.full(events.rows, factor))
    np.testing.assert_array_equal(events["target"], events["magnitude"] * factor)


@pytest.mark.parametrize("mode", ["entire_pattern", "peak_duration_window"])
def test_the_scale_factor_maps_each_pattern_peak_to_the_target(mode: str) -> None:
    recipe = generate("importance_weighted", SEED, scaling_mode=mode)
    events = recipe.events()
    peaks = PATTERNS.summary["peak_value"]
    starts = PATTERNS.summary["peak_start_step"]
    steps = int(PATTERNS.grid.critical_duration_hours / PATTERNS.grid.time_step_hours)
    fractions = PATTERNS.units["area_fraction"].tolist()
    factors = events["target"] / peaks[events["pattern_id"]]
    np.testing.assert_array_equal(events["scale_factor"], factors)
    output = np.empty((PATTERNS.units.rows, PATTERNS.grid.window_steps))
    for row in range(events.rows):
        if events["status"][row] != 0:
            continue
        pattern, factor = int(events["pattern_id"][row]), float(events["scale_factor"][row])
        assert factor == compute_scale_factor(float(peaks[pattern]), float(events["target"][row]))
        write_rainfall_event(recipe, int(events["event_index"][row]), PATTERNS, output)
        source = PATTERNS.values[pattern]
        start = int(starts[pattern])
        window = slice(start, start + steps)
        if mode == "entire_pattern":
            np.testing.assert_array_equal(output, source * factor)
        else:
            np.testing.assert_array_equal(output[:, window], source[:, window] * factor)
            outside = np.ones(PATTERNS.grid.window_steps, dtype=bool)
            outside[window] = False
            np.testing.assert_array_equal(output[:, outside], source[:, outside])
        basin = np.zeros(PATTERNS.grid.window_steps)
        for fraction, series in zip(fractions, output, strict=True):
            basin += fraction * series
        target = float(events["target"][row])
        assert abs(float(basin[window].sum()) - target) <= DEPTH_RELATIVE * target
        if mode == "entire_pattern":
            assert abs(find_peak(basin[1:], 1.0, 6.0)[0] - target) <= DEPTH_RELATIVE * target
