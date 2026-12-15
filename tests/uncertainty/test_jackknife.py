"""``CircularYearRainfallJackknife``: circular deletions, the frozen interval algebra and the delete-one influence.

Covers the module's behaviour (deleting an
observed empty year changes exposure, refused configurations), ``RainfallJackknifeDeletion`` (the fixed
calibrated rate scale, defensive copies), ``RainfallJackknifeIntervals`` (unavailable rows keep distinct
statuses, input and output copies, dimension and ceiling checks), ``RainfallJackknifeResult`` (short
records, audit matrices, configuration fingerprints) and ``RainfallYearInfluenceResult`` (the depth-scale
influence, isolated copies) on the pure objects, with ``curve`` the shared helper of the bootstrap tests.
In the verification, every circular deletion at d = 1, 3, 5 and 7 is compared with a catalog rebuilt from
the physically copied retained storms (exposure and record length n - d, the declared rate times the fixed
rate-to-count factor) and a Poisson count mixture over the raw three-cell fields; the frozen SERRA interval anchors,
grid refinement, unavailable statuses and the influence pseudovalues are checked against independent arithmetic.
"""

from __future__ import annotations

import math
from datetime import datetime
from functools import lru_cache

import numpy as np
import pytest

from stochastics.catalog.catalog import StormCatalog
from stochastics.catalog.observation import CatalogObservationHistory, CatalogObservationYear
from stochastics.catalog.storm import CatalogStorm
from stochastics.geometry import CellWeightMask, Grid, valid_placements
from stochastics.transposition.depth_table import TranspositionDepthTable
from stochastics.transposition.kernels import ResponseKernels
from stochastics.uncertainty.bootstrap import CompleteYearRainfallBootstrap
from stochastics.uncertainty.exact_curve import ExactRainfallFrequencyCurve
from stochastics.uncertainty.jackknife import (
    JACKKNIFE_STATUS_NAMES,
    JACKKNIFE_STATUSES,
    METHOD_VERSION,
    CircularYearRainfallJackknife,
    RainfallJackknifeDeletion,
    RainfallJackknifeIntervals,
)
from uncertainty.test_bootstrap import curve

CONVENTIONS = ("strict", "inclusive")
EPSILON = 5e-324
"""``double.Epsilon``."""
MAX_VALUE = 1.7976931348623157e308
"""``double.MaxValue``."""


def down(value: float) -> float:
    """``double.BitDecrement``."""
    return math.nextafter(value, -math.inf)


# -- CircularYearRainfallJackknifeTests ---------------------------------------------------------------

def test_delete_empty_year_uses_retained_exposure_and_preserves_bootstrap_size() -> None:
    original = curve()
    jk = CircularYearRainfallJackknife(original, "record_count", experimental=True)
    deletion = jk.delete(1, 1)
    assert deletion.retained_year_count == 2
    assert deletion.storm_count == 3
    assert deletion.arrival_rate == pytest.approx(1.5, abs=1e-15)
    assert deletion.exposure_sum == pytest.approx(1.5, abs=1e-15)
    assert deletion.retained_years.tolist() == [2000, 2003]
    assert deletion.support_depths.tolist() == original.support_depths.tolist()
    assert deletion.annual_quantile(EPSILON) == 10
    with pytest.raises(ValueError, match="exactly n complete-year draws"):
        CompleteYearRainfallBootstrap(original, "record_count").resample([2000, 2003])
    # The identity surface.
    assert jk.METHOD_VERSION == METHOD_VERSION == "sst-circular-year-jackknife-v1"
    assert jk.qualification_status == "unqualified-rainfall-jackknife"
    assert jk.copy_years().tolist() == [2000, 2001, 2003] and jk.years == (2000, 2001, 2003)
    assert isinstance(deletion, RainfallJackknifeDeletion) and deletion.jackknife is jk
    assert (deletion.start_index, deletion.delete_count, deletion.deleted_years.tolist()) == (1, 1, [2001])
    assert JACKKNIFE_STATUSES[0] == "available" and JACKKNIFE_STATUS_NAMES[4] == "NonPositiveDeletionEstimate"


def six_year_curve() -> ExactRainfallFrequencyCurve:
    """Six complete years and three storms for result-shape and immutability contracts (``SixYearCurve``)."""
    grid = Grid(0.0, 0.0, 1.0, 1.0, rows=1, columns=2, crs="TEST")
    storms = [CatalogStorm(np.array([[[i, 2 + i]]], dtype=np.float32), 0, 0, 1.0, datetime(y, 1, 1), 0, 1,
                           float(2 + i), 6.0) for i, y in enumerate([2000, 2002, 2004])]
    catalog = StormCatalog(grid, storms, 6.0, 1.0, 1.0)
    basin = CellWeightMask(grid, [0], [1.0], 1.0)
    domain = CellWeightMask(grid, [0, 1], [1.0, 1.0], 2.0)
    table = TranspositionDepthTable.create(ResponseKernels(catalog, basin, valid_placements(basin, domain)).prepare())
    history = CatalogObservationHistory(catalog, [CatalogObservationYear(y, "complete", "archive", "grid", "audit")
                                                  for y in range(2000, 2006)])
    return ExactRainfallFrequencyCurve(table, "mm", history)


def test_invalid_configurations_are_explicitly_refused() -> None:
    jk = CircularYearRainfallJackknife(six_year_curve(), "record_count", experimental=True)
    with pytest.raises(ValueError, match=r"^delete_count\b"):
        jk.run([.1], 1)
    with pytest.raises(ValueError, match=r"^delete_count\b"):
        jk.delete(0, 6)
    with pytest.raises(ValueError, match=r"^start_index\b"):
        jk.delete(6, 3)
    with pytest.raises(ValueError, match="strictly decreasing"):
        jk.run([.1, .5])
    with pytest.raises(ValueError, match="strictly decreasing"):
        jk.run([.1, .1])
    with pytest.raises(ValueError, match="nonempty"):
        jk.run([])
    with pytest.raises(ValueError, match=r"^confidence_level\b"):
        jk.run([.1], 5, 1)
    # The remaining guards.
    with pytest.raises(ValueError, match=r"^delete_count\b"):
        jk.delete(0, 2)
    with pytest.raises(ValueError, match=r"^start_index\b"):
        jk.delete(-1, 3)
    with pytest.raises(ValueError, match=r"^delete_count\b"):
        jk.run([.1], 4)
    with pytest.raises(ValueError, match="strictly decreasing"):
        jk.influence([.1, float("nan")])


# -- RainfallJackknifeDeletionTests -------------------------------------------------------------------

def test_calibrated_deletion_preserves_conditional_rate_scale() -> None:
    jk = CircularYearRainfallJackknife(curve(source="calibrated"), "scale_catalog_rate", experimental=True)
    deletion = jk.delete(0, 1)
    assert deletion.exposure_sum == pytest.approx(.5, abs=1e-15)
    assert deletion.arrival_rate == pytest.approx(1.0, abs=1e-15)
    assert deletion.rate_scale == pytest.approx(2.0, abs=1e-15)
    assert deletion.rate_source == "calibrated"
    assert deletion.rate_policy == "scale_catalog_rate"


def test_exported_copies_do_not_mutate_deletion() -> None:
    jk = CircularYearRainfallJackknife(curve(), "record_count", experimental=True)
    deletion = jk.delete(0, 1)
    fingerprint = deletion.fingerprint
    probability = deletion.annual_exceedance_probability(6)
    deletion.copy_deleted_years()[0] = 999
    deletion.copy_retained_years()[0] = 999
    deletion.copy_year_multiplicities()[0] = 999
    deletion.copy_support_rows(0, 1)[0, 0] = 999
    assert deletion.deleted_years[0] == 2000
    assert deletion.retained_years[0] == 2001
    assert deletion.year_multiplicities[0] == 0
    assert deletion.annual_exceedance_probability(6) == probability
    assert deletion.fingerprint == fingerprint
    assert jk.delete(0, 1).fingerprint == fingerprint
    assert jk.delete(1, 1).fingerprint != fingerprint
    # The exposed arrays are read-only.
    for array in (deletion.deleted_years, deletion.retained_years, deletion.year_multiplicities,
                  deletion.support_depths):
        with pytest.raises(ValueError):
            array[0] = 1


# -- RainfallJackknifeIntervalsTests ------------------------------------------------------------------

def test_interval_unavailable_does_not_fill_invalid_estimates() -> None:
    aeps = [.8, .4, .2, .1, .01]
    full = [0, 2, 4, float("nan"), 8]
    deleted = [0.0, 2.0, math.inf, 4.0, 8.0] * 6
    deleted[1] = 0
    result = RainfallJackknifeIntervals(aeps, full, deleted, 6, 5, 8.0, .95)
    rows = result.copy_rows()
    assert rows.shape == (5, 10)
    assert rows[:, 9].tolist() == [2.0, 4.0, 5.0, 3.0, 0.0]
    for q in range(4):
        assert math.isnan(rows[q, 8])
    assert rows[4, 8] == pytest.approx(8, abs=1e-13)
    assert rows[4, 3] == pytest.approx(0, abs=1e-14)
    assert result.statuses == ("non_positive_full_estimate", "non_positive_deletion_estimate",
                               "non_finite_deletion_estimate", "non_finite_full_estimate", "available")
    assert result.status_codes == (2, 4, 5, 3, 0)


def test_input_and_output_copies_preserve_computed_evidence() -> None:
    aeps = np.array([.5, .1])
    full = np.array([2.0, 4])
    deleted = np.array([2.0, 4.0] * 6)
    result = RainfallJackknifeIntervals(aeps, full, deleted, 6, 5, 4)
    original = result.copy_rows()
    aeps[0] = .2
    full[0] = 999
    deleted[0] = 0
    result.copy_rows()[0, 7] = 999
    assert result.aeps[0] == .5
    assert result.full_estimates[0] == 2
    assert np.array_equal(original, result.copy_rows(), equal_nan=True)
    assert result.statuses[0] == "available"
    with pytest.raises(ValueError):
        result.aeps[0] = .3
    # The configuration surface.
    assert (result.observation_year_count, result.delete_count, result.maximum_depth, result.confidence_level) == \
        (6, 5, 4.0, 0.95)
    assert np.array_equal(RainfallJackknifeIntervals(aeps.tolist(), full.tolist(), deleted.reshape(6, 2), 6, 5,
                                                     999).copy_rows()[:, :7],
                          RainfallJackknifeIntervals(aeps.tolist(), full.tolist(), deleted.tolist(), 6, 5,
                                                     999).copy_rows()[:, :7], equal_nan=True)


def test_invalid_dimensions_and_ceiling_are_refused() -> None:
    aeps, full, deleted = [.1], [2.0], [2.0] * 6
    with pytest.raises(ValueError, match="must match Q and n by Q"):
        RainfallJackknifeIntervals(aeps, full, [2.0], 6, 5, 2)
    with pytest.raises(ValueError, match="cannot exceed the declared full physical ceiling"):
        RainfallJackknifeIntervals(aeps, full, deleted, 6, 5, 1)
    with pytest.raises(ValueError, match=r"^maximum_depth\b"):
        RainfallJackknifeIntervals(aeps, full, deleted, 6, 5, float("nan"))
    with pytest.raises(ValueError, match=r"^delete_count\b"):
        RainfallJackknifeIntervals(aeps, full, deleted, 6, 1, 2)
    with pytest.raises(ValueError, match=r"^observation_year_count\b"):
        RainfallJackknifeIntervals(aeps, full, [], 0, 5, 2)


# -- RainfallJackknifeResultTests ---------------------------------------------------------------------

def test_short_record_preserves_full_estimates_and_nan_intervals() -> None:
    jk = CircularYearRainfallJackknife(curve(), "record_count", experimental=True)
    result = jk.run([.5, .01], 5, .95)
    rows = result.intervals.copy_rows()
    assert result.deletion_count == 0
    assert rows[1, 1] == 10
    assert rows[0, 9] == 1
    assert math.isnan(rows[0, 3])
    assert math.isnan(rows[1, 7])
    assert result.intervals.statuses == ("short_record", "short_record")
    assert result.copy_deletion_quantile_rows().shape == (0, 2)


def test_audit_matrices_and_fingerprint_include_all_states_and_configuration() -> None:
    jk = CircularYearRainfallJackknife(six_year_curve(), "record_count", experimental=True)
    result = jk.run([.5, .1], 5)
    original = result.copy_deletion_summary_rows()
    first_year = result.copy_retained_year_rows()[0, 0]
    result.copy_deletion_summary_rows()[0, 0] = 999
    result.copy_deletion_quantile_rows()[0, 0] = 999
    result.copy_deleted_year_rows()[0, 0] = 999
    result.copy_retained_year_rows()[0, 0] = 999
    assert result.deletion_count == 6
    assert result.copy_deleted_year_rows().size == 30
    assert result.copy_retained_year_rows().size == 6
    assert result.copy_deletion_quantile_rows().size == 12
    assert original.size == 36
    assert sum(1 for j in range(6) if original[j, 1] == 0) == 3
    assert np.array_equal(original, result.copy_deletion_summary_rows())
    assert result.copy_retained_year_rows()[0, 0] == first_year
    assert jk.run([.5, .1], 5).fingerprint == result.fingerprint
    assert jk.run([.5, .2, .1], 5).fingerprint != result.fingerprint
    assert jk.run([.5, .1], 5, .9).fingerprint != result.fingerprint
    assert jk.run([.5, .1], 3).fingerprint != result.fingerprint
    # The result surface.
    assert (result.delete_count, result.confidence_level, result.jackknife) == (5, .95, jk)
    assert result.qualification_status == "unqualified-rainfall-jackknife"
    assert result.copy_deleted_year_rows().shape == (6, 5) and result.copy_retained_year_rows().shape == (6, 1)


# -- RainfallYearInfluenceResultTests -----------------------------------------------------------------

def test_influence_depth_scale_and_original_labels() -> None:
    jk = CircularYearRainfallJackknife(curve(), "record_count", experimental=True)
    result = jk.influence([.9, .2, 0.0])
    reads = result.copy_deletion_quantile_rows()
    influence = result.copy_influence_rows()
    assert result.qualification_status == "rainfall-influence-diagnostic"
    assert result.copy_deleted_years().tolist() == [2000, 2001, 2003]
    for q in range(3):
        mean = (reads[0, q] + reads[1, q] + reads[2, q]) / 3
        for j in range(3):
            assert influence[j, q] == pytest.approx(2 * (mean - reads[j, q]), abs=1e-13)
    assert result.deletion_count == 3 and result.jackknife is jk


def test_exported_evidence_is_immutable_and_grid_identified() -> None:
    jk = CircularYearRainfallJackknife(curve(), "record_count", experimental=True)
    result = jk.influence([.9, .1])
    first_influence = result.copy_influence_rows()[0, 0]
    result.copy_influence_rows()[0, 0] = 999
    result.copy_full_estimates()[0] = 999
    result.copy_status_codes()[0] = 999
    result.copy_deleted_years()[0] = 999
    assert result.copy_influence_rows()[0, 0] == first_influence
    assert result.full_estimates[0] == 0
    assert result.statuses[0] == "available"
    assert result.copy_deleted_years()[0] == 2000
    assert jk.influence([.9, .2, .1]).fingerprint != result.fingerprint
    assert result.copy_status_codes().tolist() == [0, 0]
    with pytest.raises(ValueError):
        result.full_estimates[0] = 1.0


# -- CircularYearRainfallJackknifeVerification --------------------------------------------------------

PROBABILITY_TOLERANCE = 5e-14
"""Absolute probability tolerance covering independent summation orders."""

RATE_TOLERANCE = 2e-14
"""Absolute exposure and arrival-rate tolerance for independent arithmetic order."""

INTERVAL_TOLERANCE = 2e-11
"""Absolute interval tolerance covering the independent SciPy and Numerics Normal quantiles."""

OBSERVED_YEARS = (2000, 2001, 2002, 2004, 2005, 2006, 2007, 2008, 2009, 2010)
"""The genuinely observed years; 2003 is declared missing rather than silently inserted as a zero."""

THRESHOLDS = (0, .5, 1, 2, 3, 4, 6, 8, 9, 10, 12, 14, 16, 18, 20, 24, 25)
"""Thresholds exercising dry and positive atoms, ties, off-atom reads and values above all support."""

AEPS = (1, .99, .75, .5, .3, .2, .1, .05, .02, .01, 1e-12, EPSILON, 0)
"""Annual probabilities spanning zero mass, finite atoms and the smallest representable positive tail."""

NORMAL_975 = 1.959963984540054


def create_storm(year: int, block: list[float], cross_year: bool) -> CatalogStorm:
    """A two-step original storm whose source and exposure are explicit (``CreateStorm``)."""
    values = np.array(block, dtype=np.float32)
    date = datetime(year, 12, 31, 23, 0, 0) if cross_year else datetime(year, 6, 1)
    return CatalogStorm(values.reshape(2, 1, 3), 0, 0, 1.0, date, 0, 2, float(values[2] + values[5]),
                        float(len(OBSERVED_YEARS)))


def create_depth_table(catalog: StormCatalog, duration: float | None) -> TranspositionDepthTable:
    """Prepare all three uniform cell placements for a one-cell basin."""
    basin = CellWeightMask(catalog.grid, [0], [1.0], 1.0)
    domain = CellWeightMask(catalog.grid, [0, 1, 2], [1.0, 1.0, 1.0], 3.0)
    return TranspositionDepthTable.create(ResponseKernels(catalog, basin, valid_placements(basin, domain)).prepare(),
                                          duration)


def create_curve(source: str, duration: float | None, sparse: bool = False) -> ExactRainfallFrequencyCurve:
    """Ten complete observed years with a real missing gap and a two-hour storm crossing January 1."""
    grid = Grid(0.0, 0.0, 1.0, 1.0, rows=1, columns=3, crs="F03-RECONSTRUCTION")
    storms = [create_storm(2000, [0, 2, 4, 0, 0, 4], False)]
    if sparse:
        storms.append(create_storm(2006, [0.0] * 6, False))
    else:
        storms += [create_storm(2000, [1, 2, 2, 1, 0, 2], True),
                   create_storm(2002, [0, 2, 6, 0, 2, 6], False),
                   create_storm(2005, [0, 1, 5, 0, 1, 5], False),
                   create_storm(2006, [1, 3, 7, 1, 1, 7], False),
                   create_storm(2007, [0, 3, 8, 0, 3, 8], False),
                   create_storm(2008, [0, 4, 9, 0, 4, 9], False),
                   create_storm(2009, [1, 5, 10, 1, 5, 10], False),
                   create_storm(2010, [0, 6, 12, 0, 6, 12], False)]
    rate = None if source == "record_count" else 2.75 if source == "calibrated" else 4.5
    catalog = StormCatalog(grid, storms, float(len(OBSERVED_YEARS)), 2.0, 2.0, arrival_rate=rate,
                           arrival_rate_source=source)
    years = [CatalogObservationYear(y, "unobserved" if y == 2003 else "complete", "analytic-fields-v1",
                                    "three-cell-footprint", "source absent" if y == 2003 else "complete time-cell audit")
             for y in range(2000, 2011)]
    return ExactRainfallFrequencyCurve(create_depth_table(catalog, duration), "mm",
                                       CatalogObservationHistory(catalog, years))


def policy_for(source: str) -> str:
    """The explicit rate policy appropriate for the provenance."""
    return "record_count" if source == "record_count" else "scale_catalog_rate"


def deleted_years(start: int, d: int) -> list[int]:
    """Circular original-year labels, computed without the production deletion."""
    return [OBSERVED_YEARS[(start + offset) % len(OBSERVED_YEARS)] for offset in range(d)]


def copy_retained_storms(original: StormCatalog, retained: list[int]) -> list[CatalogStorm]:
    """Physically copy every retained full field, with the n - d exposure assigned independently."""
    return [CatalogStorm(np.array(storm.block, copy=True), storm.footprint_row, storm.footprint_column,
                         storm.step_hours, storm.storm_date, storm.source_row, storm.source_column,
                         storm.source_basin_average_depth, float(len(retained)))
            for storm in original.storms if storm.storm_date.year in retained]


def reconstruct_curve(original: ExactRainfallFrequencyCurve, storms: list[CatalogStorm],
                      retained_year_count: int) -> ExactRainfallFrequencyCurve:
    """Re-enumerate a physically rebuilt catalog, keeping the declared rate-to-count factor fixed."""
    source = original.depth_table.catalog
    count_rate = len(storms) / float(retained_year_count)
    rate = (None if source.arrival_rate_source == "record_count"
            else original.arrival_rate / (len(source.storms) / float(len(OBSERVED_YEARS))) * count_rate)
    catalog = StormCatalog(source.grid, storms, float(retained_year_count), source.duration_hours,
                           source.time_separation_hours, arrival_rate=rate,
                           arrival_rate_source=source.arrival_rate_source)
    return ExactRainfallFrequencyCurve(create_depth_table(catalog, original.depth_table.critical_duration_hours),
                                       original.depth_units)


@lru_cache(maxsize=None)
def count_mixture_tail(event_cdf: float, rate: float) -> float:
    """The annual tail by explicit Poisson count mixing over 200 counts (``CountMixtureTail``)."""
    if event_cdf == 1:
        return 0.0
    count_mass = math.exp(-rate)
    annual_cdf = count_mass
    for count in range(1, 201):
        count_mass *= rate / count
        annual_cdf += count_mass * math.pow(event_cdf, count)
    return min(max(1 - annual_cdf, 0.0), 1.0)


def assert_deletion(original: ExactRainfallFrequencyCurve, deleted: list[int], retained: list[int],
                    actual: RainfallJackknifeDeletion) -> None:
    """Labels, rates, support and tails against fresh catalog preparation and raw field-cell counts."""
    storms = copy_retained_storms(original.depth_table.catalog, retained)
    direct = reconstruct_curve(original, storms, len(retained))
    peak = original.depth_table.critical_duration_hours is not None
    raw_depths = []
    for storm in storms:
        flat = storm.block.reshape(-1)
        for cell in range(3):
            first, second = flat[cell], flat[3 + cell]
            raw_depths.append(float(max(first, second)) if peak else float(np.float32(first + second)))
    support = sorted(set(raw_depths))
    assert actual.deleted_years.tolist() == deleted
    assert actual.retained_years.tolist() == retained
    assert actual.year_multiplicities.tolist() == [1 if y in retained else 0 for y in OBSERVED_YEARS]
    assert actual.retained_year_count == len(retained)
    assert actual.storm_count == len(storms)
    assert actual.exposure_sum == pytest.approx(len(storms) / len(retained), abs=RATE_TOLERANCE)
    assert actual.arrival_rate == pytest.approx(direct.arrival_rate, abs=RATE_TOLERANCE)
    assert actual.rate_source == original.depth_table.catalog.arrival_rate_source
    assert actual.rate_policy == policy_for(actual.rate_source)
    assert actual.support_depths.tolist() == support
    assert actual.maximum_depth == direct.maximum_depth
    assert actual.zero_annual_mass == pytest.approx(direct.zero_annual_mass, abs=PROBABILITY_TOLERANCE)
    for threshold in THRESHOLDS:
        for convention in CONVENTIONS:
            survival = sum(1 for d in raw_depths
                           if (d > threshold if convention == "strict" else d >= threshold)) / len(raw_depths)
            annual = (1.0 if threshold == 0 and convention == "inclusive"
                      else count_mixture_tail(1 - survival, direct.arrival_rate))
            assert actual.survival(threshold, convention) == pytest.approx(survival, abs=PROBABILITY_TOLERANCE)
            assert actual.annual_exceedance_probability(threshold, convention) == pytest.approx(
                annual, abs=PROBABILITY_TOLERANCE)
            assert actual.annual_exceedance_probability(threshold, convention) == pytest.approx(
                direct.annual_exceedance_probability(threshold, convention), abs=PROBABILITY_TOLERANCE)
    for aep in AEPS:
        expected = next(depth for depth in [0.0, *support] if count_mixture_tail(
            sum(1 for v in raw_depths if v <= depth) / len(raw_depths), direct.arrival_rate) <= aep)
        assert actual.annual_quantile(aep) == expected
        assert actual.annual_quantile(aep) == direct.annual_quantile(aep)
    for atom, depth in enumerate(support):
        boundary = actual.annual_exceedance_probability(depth)
        assert actual.annual_quantile(boundary) == depth
        if boundary > 0 and atom + 1 < len(support):
            assert actual.annual_quantile(down(boundary)) == support[atom + 1]


def frozen_algebra_deletion_rows() -> list[float]:
    """The small tied-atom deletion matrix evaluated independently by the frozen SERRA implementation."""
    return [value for row in range(8) for value in (0.0, 6 if row < 4 else 7, 2 if row < 4 else 16, 12, 24)]


def assert_frozen_algebra(aeps: list[float], full: list[float], deletions: list[float], d: int, maximum: float,
                          actual: RainfallJackknifeIntervals) -> None:
    """The frozen variance and enforcement equations on independently reconstructed deletion depths."""
    rows = actual.copy_rows()
    running_se = running_lower = running_upper = 0.0
    n = len(OBSERVED_YEARS)
    for q, aep in enumerate(aeps):
        values = [deletions[row * len(aeps) + q] for row in range(n)]
        if full[q] <= 0 or any(value <= 0 for value in values):
            assert actual.statuses[q] == ("non_positive_full_estimate" if full[q] <= 0
                                          else "non_positive_deletion_estimate")
            assert math.isnan(rows[q, 3])
            continue
        logs = [math.log(value) for value in values]
        mean = sum(logs) / len(logs)
        raw_se = math.sqrt((n - d) / float(d * n) * sum((value - mean) ** 2 for value in logs))
        running_se = max(running_se, raw_se)
        raw_lower = math.exp(math.log(full[q]) - NORMAL_975 * raw_se)
        raw_upper = math.exp(math.log(full[q]) + NORMAL_975 * raw_se)
        running_lower = max(running_lower, math.exp(math.log(full[q]) - NORMAL_975 * running_se))
        running_upper = max(running_upper, math.exp(math.log(full[q]) + NORMAL_975 * running_se))
        expected = [aep, full[q], mean, raw_se, running_se, raw_lower, raw_upper, min(maximum, running_lower),
                    min(maximum, running_upper), 0.0]
        np.testing.assert_allclose(rows[q], expected, rtol=0, atol=INTERVAL_TOLERANCE)
        assert actual.statuses[q] == "available"


def test_circular_deletions_match_reconstructed_catalogs_and_direct_counts() -> None:
    # Two observed empty years and a missing year are deliberately present in the calendar span.
    for duration in (None, 1.0):
        for source in ("record_count", "calibrated", "user_specified"):
            original = create_curve(source, duration)
            jackknife = CircularYearRainfallJackknife(original, policy_for(source), experimental=True)
            source_depths = original.depth_table.depths.copy()
            fingerprint = original.fingerprint
            assert jackknife.years == OBSERVED_YEARS
            # Each circular start, including wraparound across the original year-label boundary.
            for d in (1, 3, 5, 7):
                for start in range(len(OBSERVED_YEARS)):
                    deleted = deleted_years(start, d)
                    retained = [y for y in OBSERVED_YEARS if y not in deleted]
                    assert_deletion(original, deleted, retained, jackknife.delete(start, d))
            assert np.array_equal(original.depth_table.depths, source_depths)
            assert original.fingerprint == fingerprint


def test_wraparound_deletion_matches_hand_counted_cross_year_anchor() -> None:
    # Deleting positions 3 through 9 retains 2000, empty 2001 and 2002: three years, three storms.
    jackknife = CircularYearRainfallJackknife(create_curve("record_count", None), "record_count", experimental=True)
    support = [0.0, 2, 4, 8, 12]
    strict_intensities = [7.0 / 9, 4.0 / 9, 2.0 / 9, 1.0 / 9, 0]
    # The full December 31 23:00 two-hour storm belongs to start year 2000.
    actual = jackknife.delete(3, 7)
    assert actual.retained_years.tolist() == [2000, 2001, 2002]
    assert actual.support_depths.tolist() == support
    assert actual.retained_year_count == 3
    assert actual.storm_count == 3
    assert actual.exposure_sum == 1
    assert actual.arrival_rate == 1
    for depth, intensity in zip(support, strict_intensities, strict=True):
        assert actual.arrival_rate * actual.survival(depth) == pytest.approx(intensity, abs=PROBABILITY_TOLERANCE)
    assert actual.zero_annual_mass == pytest.approx(math.exp(-7.0 / 9), abs=PROBABILITY_TOLERANCE)
    assert actual.quantiles([.9, .5, .2, .05, 0]).tolist() == [0.0, 2, 4, 12, 12]
    wrapped = jackknife.delete(8, 5)
    assert wrapped.deleted_years.tolist() == [2009, 2010, 2000, 2001, 2002]
    assert 2003 not in wrapped.deleted_years.tolist(), "An unobserved gap is never a deletion unit."


def test_empty_and_dry_only_deletions_are_not_fabricated_positive_log_estimates() -> None:
    # Only 2000 is wet; a dry storm occurs in 2006, and all other observed years are empty.
    for source in ("record_count", "calibrated", "user_specified"):
        original = create_curve(source, None, sparse=True)
        jackknife = CircularYearRainfallJackknife(original, policy_for(source), experimental=True)
        # Deleting positions 9,0,1,2,3,4,5 removes all storms; positions 0,1,2 remove only the wet storm.
        empty = jackknife.delete(9, 7)
        dry = jackknife.delete(0, 3)
        intervals = jackknife.run([.001, 1e-12, 0], 7).intervals
        assert empty.is_empty
        assert empty.storm_count == 0
        assert empty.arrival_rate == 0
        assert empty.exposure_sum == 0
        assert empty.support_depths.size == 0
        assert not dry.is_empty
        assert dry.storm_count == 1
        assert dry.exposure_sum == pytest.approx(1.0 / 7, abs=RATE_TOLERANCE)
        assert dry.arrival_rate == pytest.approx(jackknife.rate_scale / 7, abs=RATE_TOLERANCE)
        assert dry.support_depths.tolist() == [0.0]
        for deletion in (empty, dry):
            assert deletion.rate_source == source
            assert deletion.zero_annual_mass == 1
            assert deletion.maximum_depth == 0
            for aep in AEPS:
                assert deletion.annual_quantile(aep) == 0
            assert deletion.annual_exceedance_probability(0) == 0
            assert deletion.annual_exceedance_probability(0, "inclusive") == 1
        assert empty.survival(0, "inclusive") == 0
        assert dry.survival(0, "inclusive") == 1
        rows = intervals.copy_rows()
        for q in range(3):
            assert intervals.statuses[q] == "non_positive_deletion_estimate"
            for column in range(2, 9):
                assert math.isnan(rows[q, column])


def test_bulk_curves_use_full_retained_support_and_frozen_log_algebra() -> None:
    # A sparse AEP grid deliberately omits all intermediate physical atoms.
    original = create_curve("calibrated", 1.0)
    jackknife = CircularYearRainfallJackknife(original, "scale_catalog_rate", experimental=True)
    grid = [.75, .2, .02, 1e-12, EPSILON, 0]
    n = len(OBSERVED_YEARS)
    # All thirty circular retained catalogs against independently recalculated physical depths.
    for d in (3, 5, 7):
        result = jackknife.run(grid, d)
        quantiles = result.copy_deletion_quantile_rows()
        summaries = result.copy_deletion_summary_rows()
        retained_rows = result.copy_retained_year_rows()
        deleted_rows = result.copy_deleted_year_rows()
        expected_quantiles = [0.0] * (n * len(grid))
        assert result.deletion_count == n
        assert deleted_rows.size == n * d
        assert retained_rows.size == n * (n - d)
        for start in range(n):
            deleted = deleted_years(start, d)
            retained = [y for y in OBSERVED_YEARS if y not in deleted]
            storms = copy_retained_storms(original.depth_table.catalog, retained)
            direct = reconstruct_curve(original, storms, len(retained))
            assert deleted_rows[start].tolist() == deleted
            assert retained_rows[start].tolist() == retained
            expected_summary = [len(retained), len(storms), len(storms) / float(len(retained)), direct.arrival_rate,
                                direct.zero_annual_mass, direct.maximum_depth]
            np.testing.assert_allclose(summaries[start], expected_summary, rtol=0, atol=PROBABILITY_TOLERANCE)
            for q, aep in enumerate(grid):
                expected_quantiles[start * len(grid) + q] = direct.annual_quantile(aep)
                assert quantiles[start, q] == expected_quantiles[start * len(grid) + q]
        # The interval reference receives only independently reconstructed depth estimates.
        assert_frozen_algebra(grid, original.quantiles(grid).tolist(), expected_quantiles, d, original.maximum_depth,
                              result.intervals)


def test_frozen_serra_algebra_matches_pinned_raw_and_enforced_limits() -> None:
    # Eight deletion curves contain atom locking after a variance spike; their geometric centers differ from the full.
    aeps = [1, .4, .2, .1, .01]
    full = [0, 8, 9, 12, 24]
    deleted = frozen_algebra_deletion_rows()
    raw_se = [math.nan, .05970230157775229, .805364246033788, 0, 0]
    raw_lower = [math.nan, 7.1165793441849035, 1.8565866375224245, 12, 24]
    raw_upper = [math.nan, 8.993084585264358, 43.62845146192197, 12, 24]
    final_lower = [math.nan, 7.1165793441849035, 7.1165793441849035, 7.1165793441849035, 7.1165793441849035]
    final_upper = [math.nan, 8.993084585264358, 24, 24, 24]
    actual = RainfallJackknifeIntervals(aeps, full, deleted, 8, 5, 24)
    rows = actual.copy_rows()
    for q in range(len(aeps)):
        assert rows[q, 0] == aeps[q]
        assert rows[q, 1] == full[q]
        if q == 0:
            assert actual.statuses[q] == "non_positive_full_estimate"
            for column in range(2, 9):
                assert math.isnan(rows[0, column])
            continue
        assert actual.statuses[q] == "available"
        assert rows[q, 3] == pytest.approx(raw_se[q], abs=INTERVAL_TOLERANCE)
        assert rows[q, 4] == pytest.approx(raw_se[1] if q == 1 else raw_se[2], abs=INTERVAL_TOLERANCE)
        assert rows[q, 5] == pytest.approx(raw_lower[q], abs=INTERVAL_TOLERANCE)
        assert rows[q, 6] == pytest.approx(raw_upper[q], abs=INTERVAL_TOLERANCE)
        assert rows[q, 7] == pytest.approx(final_lower[q], abs=INTERVAL_TOLERANCE)
        assert rows[q, 8] == pytest.approx(final_upper[q], abs=INTERVAL_TOLERANCE)
        assert (math.log(rows[q, 5]) + math.log(rows[q, 6])) / 2 == pytest.approx(math.log(full[q]),
                                                                                abs=INTERVAL_TOLERANCE)
    assert rows[1, 2] == pytest.approx(1.8688348091416842, abs=INTERVAL_TOLERANCE)
    assert rows[2, 2] == pytest.approx(1.7328679513998633, abs=INTERVAL_TOLERANCE)
    assert abs(rows[2, 2] - math.log(full[2])) > .4, "The full estimate cannot be substituted for the mean deletion log."
    assert rows[2, 6] > 24, "Raw limits must retain the support-ceiling exceedance."
    assert rows[3, 7] > full[3] * math.exp(-1.959963984540054 * rows[3, 4]), \
        "Limit monotonicity must run after SE monotonicity."


def test_grid_refinement_preserves_raw_values_and_exposes_enforcement_dependence() -> None:
    # The coarse grid omits the atom-driven SE spike at AEP .2.
    full = [0, 8, 9, 12, 24]
    deleted = frozen_algebra_deletion_rows()
    kept = [1, 3, 4]
    coarse_deleted = [deleted[row * 5 + q] for row in range(8) for q in kept]
    # Each result enforces on its own explicit common-to-rare grid.
    fine = RainfallJackknifeIntervals([1.0, .4, .2, .1, .01], full, deleted, 8, 5, 24)
    coarse = RainfallJackknifeIntervals([.4, .1, .01], [full[q] for q in kept], coarse_deleted, 8, 5, 24)
    fine_rows, coarse_rows = fine.copy_rows(), coarse.copy_rows()
    # No interpolation through the reporting grid alters full/mean/raw inference at a shared ordinate.
    for q, kept_q in enumerate(kept):
        for column in (1, 2, 3, 5, 6):
            assert coarse_rows[q, column] == pytest.approx(fine_rows[kept_q, column], abs=INTERVAL_TOLERANCE)
    assert fine_rows[3, 4] > coarse_rows[1, 4] + .7
    assert abs(fine_rows[3, 7] - coarse_rows[1, 7]) > 1


def test_exact_rainfall_grid_refinement_preserves_atoms_and_changes_enforced_errors() -> None:
    # Direct cell-count reconstruction gives the raw SE spike .6212093967305856 at AEP .3.
    jackknife = CircularYearRainfallJackknife(create_curve("record_count", None), "record_count", experimental=True)
    fine_grid, coarse_grid = [.35, .3, .2, .1, .01], [.35, .2, .1, .01]
    shared = [0, 2, 3, 4]
    # Both runs invert every deletion on its full physical support.
    fine = jackknife.run(fine_grid, 5)
    coarse = jackknife.run(coarse_grid, 5)
    fine_rows, coarse_rows = fine.intervals.copy_rows(), coarse.intervals.copy_rows()
    reads = fine.copy_deletion_quantile_rows()
    # The example itself is a physically monotone rainfall curve for every deletion.
    for j in range(fine.deletion_count):
        for q in range(1, len(fine_grid)):
            assert reads[j, q] >= reads[j, q - 1]
    for q, shared_q in enumerate(shared):
        for column in (1, 2, 3, 5, 6):
            assert coarse_rows[q, column] == pytest.approx(fine_rows[shared_q, column], abs=INTERVAL_TOLERANCE)
    assert coarse_rows[1, 3] == pytest.approx(.48304074660039875, abs=INTERVAL_TOLERANCE)
    assert fine_rows[1, 3] == pytest.approx(.6212093967305856, abs=INTERVAL_TOLERANCE)
    assert coarse_rows[1, 4] == pytest.approx(.6031871946830301, abs=INTERVAL_TOLERANCE)
    assert fine_rows[2, 4] > coarse_rows[1, 4] + .018
    assert fine_rows[2, 7] < coarse_rows[1, 7]
    assert fine.fingerprint != coarse.fingerprint


def test_unavailable_inference_preserves_statuses_and_nonfinite_raw_evidence() -> None:
    # An interior zero deletion estimate between valid ordinates, plus nonfinite full/deletion inputs.
    aeps = [.9, .8, .7, .6, .5, .4, .3]
    full = [0, math.nan, math.inf, 4, 5, 6, 7]
    deleted = [1.0, 2, 3, 4, 5, 6, 7] * 8
    deleted[4] = 0
    deleted[5] = math.nan
    # Unavailable rows remain unavailable even after a preceding finite lower/upper limit exists.
    actual = RainfallJackknifeIntervals(aeps, full, deleted, 8, 5, 7)
    short_record = RainfallJackknifeIntervals([.1], [2.0], [], 5, 5, 2)
    overflow_deleted = [EPSILON, MAX_VALUE] * 4
    overflow = RainfallJackknifeIntervals([.1], [MAX_VALUE], overflow_deleted, 8, 5, MAX_VALUE)
    assert actual.statuses == ("non_positive_full_estimate", "non_finite_full_estimate", "non_finite_full_estimate",
                               "available", "non_positive_deletion_estimate", "non_finite_deletion_estimate",
                               "available")
    rows = actual.copy_rows()
    for q in (0, 1, 2, 4, 5):
        for column in range(2, 9):
            assert math.isnan(rows[q, column])
    assert short_record.statuses[0] == "short_record"
    assert math.isnan(short_record.copy_rows()[0, 3])
    assert overflow.statuses[0] == "non_finite_limits"
    assert overflow.copy_rows()[0, 6] == math.inf, \
        "An overflowed raw upper limit is evidence, not a finite support-capped success."


def test_delete_one_influence_matches_independent_depth_pseudovalues() -> None:
    # This grid includes a full zero-depth estimate; influence remains a depth-scale diagnostic.
    original = create_curve("record_count", None)
    jackknife = CircularYearRainfallJackknife(original, "record_count", experimental=True)
    grid = [.99, .5, .2, .01, 0]
    n = len(OBSERVED_YEARS)
    expected = np.zeros((n, len(grid)))
    for start in range(n):
        retained = [y for y in OBSERVED_YEARS if y != OBSERVED_YEARS[start]]
        direct = reconstruct_curve(original, copy_retained_storms(original.depth_table.catalog, retained),
                                   len(retained))
        for q, aep in enumerate(grid):
            expected[start, q] = direct.annual_quantile(aep)
    # No log confidence interval or delete-one standard error is requested.
    actual = jackknife.influence(grid)
    influence = actual.copy_influence_rows()
    # Pseudovalue centering equals (n-1)*(mean deletion depth - this deletion depth), and columns sum to zero.
    assert actual.copy_deleted_years().tolist() == list(OBSERVED_YEARS)
    assert np.array_equal(actual.copy_deletion_quantile_rows(), expected)
    for q in range(len(grid)):
        mean = sum(expected[row, q] for row in range(n)) / n
        total = 0.0
        for row in range(n):
            assert influence[row, q] == pytest.approx((n - 1) * (mean - expected[row, q]), abs=INTERVAL_TOLERANCE)
            total += influence[row, q]
        assert total == pytest.approx(0, abs=INTERVAL_TOLERANCE)
        assert actual.statuses[q] == "available"
    assert actual.qualification_status == "rainfall-influence-diagnostic"
