"""``CompleteYearRainfallBootstrap``: complete observation years, rate provenance, replicates and seeded results.

Covers the module's behaviour (whole years
travel intact, missing years are never zero blocks, eligibility refuses partial, mixed and incoherent histories,
declared rates need the explicit catalog scaling), ``RainfallBootstrapReplicate`` (the all-empty and
dry-only draws, the selected support, multiset fingerprints, defensive copies, the refused rate underflow) and
``RainfallBootstrapResult`` (bulk rows replay the full-support replicates and extend a seeded prefix,
canonical near-integral exposure) on the pure objects; ``curve`` is the shared ``Curve`` helper.
In the verification, every ordered draw is compared with a catalog rebuilt from physically copied storms
(each carrying the draw's year count as its exposure, the declared rate scaled by the storm-count ratio) and with a
separate Poisson count mixture read from the raw three-cell fields.
"""

from __future__ import annotations

import math
from collections.abc import Iterator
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
from stochastics.uncertainty.bootstrap import (
    METHOD_VERSION,
    RATE_POLICIES,
    CompleteYearRainfallBootstrap,
    RainfallBootstrapReplicate,
)
from stochastics.uncertainty.exact_curve import ExactRainfallFrequencyCurve

CONVENTIONS = ("strict", "inclusive")


def up(value: float) -> float:
    """``Math.BitIncrement``."""
    return math.nextafter(value, math.inf)


def down(value: float) -> float:
    """``double.BitDecrement``."""
    return math.nextafter(value, -math.inf)


def curve(record_years: float = 3, exposure: float = 3, source: str = "record_count", partial: bool = False,
          different_support: bool = False, unequal_exposure: bool = False, declared_rate: float | None = None,
          dry_last_storm: bool = False) -> ExactRainfallFrequencyCurve:
    """Two storms travel together in 2000; 2001 is observed empty and 2002 is missing (``Curve``)."""
    grid = Grid(0.0, 0.0, 1.0, 1.0, rows=1, columns=2, crs="TEST")
    last = [[[0, 0]]] if dry_last_storm else [[[6, 10]]]
    storms = [
        CatalogStorm(np.array([[[0, 2]]], dtype=np.float32), 0, 0, 1.0, datetime(2000, 1, 1), 0, 1, 2.0, exposure),
        CatalogStorm(np.array([[[2, 4]]], dtype=np.float32), 0, 0, 1.0, datetime(2000, 6, 1), 0, 1, 4.0, exposure),
        CatalogStorm(np.array(last, dtype=np.float32), 0, 0, 1.0, datetime(2003, 1, 1), 0, 1, 10.0,
                     up(exposure) if unequal_exposure else exposure),
    ]
    rate = None if source == "record_count" else (2.0 if declared_rate is None else declared_rate)
    catalog = StormCatalog(grid, storms, record_years, 1.0, 1.0, arrival_rate=rate, arrival_rate_source=source)
    basin = CellWeightMask(grid, [0], [1.0], 1.0)
    domain = CellWeightMask(grid, [0, 1], [1.0, 1.0], 2.0)
    table = TranspositionDepthTable.create(ResponseKernels(catalog, basin, valid_placements(basin, domain)).prepare())
    history = CatalogObservationHistory(catalog, [
        CatalogObservationYear(2000, "complete", "archive", "grid", "audit"),
        CatalogObservationYear(2001, "partial" if partial else "complete", "archive", "grid", "audit",
                               datetime(2001, 1, 1), datetime(2002, 1, 1)),
        CatalogObservationYear(2002, "unobserved", "archive", "grid", "gap"),
        CatalogObservationYear(2003, "complete", "archive", "other" if different_support else "grid", "audit")])
    return ExactRainfallFrequencyCurve(table, "mm", history)


# -- CompleteYearRainfallBootstrapTests ---------------------------------------------------------------

def test_resample_preserves_whole_years_and_physical_depths() -> None:
    original = curve()
    bootstrap = CompleteYearRainfallBootstrap(original, "record_count")
    result = bootstrap.resample([2000, 2001, 2000])
    assert bootstrap.years == (2000, 2001, 2003)
    assert result.year_multiplicities.tolist() == [2, 1, 0]
    assert result.bootstrap.original_curve is original
    assert result.storm_count == 4
    assert result.exposure_sum == pytest.approx(4.0 / 3, abs=1e-15)
    assert result.arrival_rate == pytest.approx(4.0 / 3, abs=1e-15)
    assert result.survival(2) == pytest.approx(0.25, abs=1e-15)
    assert result.annual_exceedance_probability(2) == pytest.approx(1 - math.exp(-1.0 / 3), abs=1e-15)
    assert result.maximum_depth == 4
    with pytest.raises(ValueError, match="Year 2002 is not a complete observed sampling unit"):
        bootstrap.resample([2000, 2001, 2002])
    with pytest.raises(ValueError, match="exactly n complete-year draws"):
        bootstrap.resample([2000, 2001])
    # The identity surface.
    assert bootstrap.METHOD_VERSION == METHOD_VERSION == "sst-complete-year-bootstrap-v1"
    assert bootstrap.qualification_status == "unqualified-rainfall-bootstrap"
    assert bootstrap.rate_policy == "record_count" and bootstrap.rate_scale == 1.0
    assert bootstrap.observation_year_count == 3 and isinstance(result, RainfallBootstrapReplicate)
    assert RATE_POLICIES == ("record_count", "scale_catalog_rate")


def test_eligibility_refuses_partial_mixed_and_incoherent_histories() -> None:
    for bad in (curve(record_years=4), curve(exposure=4), curve(partial=True), curve(different_support=True)):
        with pytest.raises(ValueError, match=r"^curve\b"):
            CompleteYearRainfallBootstrap(bad, "record_count")
    original = curve()
    with pytest.raises(ValueError, match="Explicit observation history is required"):
        CompleteYearRainfallBootstrap(ExactRainfallFrequencyCurve(original.depth_table, "mm"), "record_count")
    with pytest.raises(ValueError, match=r"^rate_policy\b"):
        CompleteYearRainfallBootstrap(original, "sideways")
    with pytest.raises(TypeError):
        CompleteYearRainfallBootstrap(None, "record_count")


def test_rate_provenance_requires_explicit_catalog_scaling() -> None:
    original = curve(source="calibrated")
    bootstrap = CompleteYearRainfallBootstrap(original, "scale_catalog_rate")
    result = bootstrap.resample([2000, 2001, 2000])
    with pytest.raises(ValueError, match="ScaleCatalogRate"):
        CompleteYearRainfallBootstrap(original, "record_count")
    assert bootstrap.rate_scale == 2
    assert result.arrival_rate == pytest.approx(8.0 / 3, abs=1e-15)
    assert result.rate_source == "calibrated"
    assert result.annual_exceedance_probability(2) == pytest.approx(1 - math.exp(-2.0 / 3), abs=1e-15)
    assert bootstrap.resample([2001, 2001, 2001]).arrival_rate == 0
    assert result.rate_policy == "scale_catalog_rate" and result.rate_scale == 2
    # The member names are accepted for the policy; the fingerprint holds the policy and its scale.
    assert CompleteYearRainfallBootstrap(original, "ScaleCatalogRate").fingerprint == bootstrap.fingerprint
    assert CompleteYearRainfallBootstrap(curve(), "scale_catalog_rate").fingerprint != \
        CompleteYearRainfallBootstrap(curve(), "record_count").fingerprint


def test_nearly_equal_but_mixed_exposures_are_refused() -> None:
    with pytest.raises(ValueError, match="identical ExposureYears"):
        CompleteYearRainfallBootstrap(curve(unequal_exposure=True), "record_count")


# -- RainfallBootstrapReplicateTests ------------------------------------------------------------------

def test_all_empty_represents_degenerate_annual_zero() -> None:
    bootstrap = CompleteYearRainfallBootstrap(curve(), "record_count")
    result = bootstrap.resample([2001, 2001, 2001])
    assert result.is_empty
    assert result.storm_count == 0
    assert result.exposure_sum == 0
    assert result.arrival_rate == 0
    assert result.zero_annual_mass == 1
    assert result.maximum_depth == 0
    assert result.support_depths.size == 0
    assert result.survival(0, "inclusive") == 0
    assert result.annual_exceedance_probability(0, "inclusive") == 1
    assert result.quantiles([0.0, 1e-100, .5, 1]).tolist() == [0.0] * 4
    assert result.copy_depth_rows([0.0, 5]).tolist() == [[0.0, 0, 0, 0], [5, 0, 0, 0]]
    with pytest.raises(ValueError, match=r"^depth\b"):
        result.survival(float("nan"))
    with pytest.raises(ValueError, match=r"^aep\b"):
        result.annual_quantile(-1)


def test_replicate_uses_selected_support_and_defensive_copies() -> None:
    bootstrap = CompleteYearRainfallBootstrap(curve(), "record_count")
    years = np.array([2000, 2001, 2000])
    result = bootstrap.resample(years)
    years[0] = 2003
    assert result.sampled_years[0] == 2000
    assert result.support_depths.tolist() == [0.0, 2, 4]
    assert result.annual_quantile(0) == 4
    boundary = result.annual_exceedance_probability(2)
    assert result.annual_quantile(boundary) == 2
    assert result.annual_quantile(down(boundary)) == 4
    assert result.fingerprint == bootstrap.resample([2001, 2000, 2000]).fingerprint
    assert result.fingerprint != bootstrap.resample([2000, 2001, 2003]).fingerprint
    assert np.array_equal(result.copy_depth_rows([2.0, 4]), result.copy_support_rows(1, 2))
    # The sampled labels and multiplicities are read-only.
    with pytest.raises(ValueError):
        result.sampled_years[0] = 2003
    with pytest.raises(ValueError):
        result.year_multiplicities[0] = 5


def test_dry_only_draw_is_not_empty_occurrence() -> None:
    bootstrap = CompleteYearRainfallBootstrap(curve(dry_last_storm=True), "record_count")
    result = bootstrap.resample([2003, 2003, 2003])
    assert not result.is_empty
    assert result.storm_count == 3
    assert result.arrival_rate == 1
    assert result.support_depths.tolist() == [0.0]
    assert result.survival(0, "inclusive") == 1
    assert result.survival(0) == 0
    assert result.zero_annual_mass == 1
    assert result.annual_quantile(0) == 0


def test_positive_count_rate_underflow_is_refused() -> None:
    bootstrap = CompleteYearRainfallBootstrap(curve(source="calibrated", declared_rate=5e-324), "scale_catalog_rate")
    with pytest.raises(RuntimeError, match="outside representable numeric support"):
        bootstrap.resample([2003, 2001, 2001])
    with pytest.raises(RuntimeError, match="outside representable numeric support"):
        bootstrap.run(100, 12345, [0.0, 1])
    assert bootstrap.resample([2001, 2001, 2001]).arrival_rate == 0


# -- RainfallBootstrapResultTests ---------------------------------------------------------------------

def test_bulk_result_replays_exact_curves_and_prefix() -> None:
    bootstrap = CompleteYearRainfallBootstrap(curve(), "record_count")
    depths = np.array([0.0, 2, 4, 10])
    result = bootstrap.run(50, 12345, depths, "inclusive")
    prefix = bootstrap.run(10, 12345, depths, "inclusive")
    years = result.copy_sampled_year_rows()
    rows = result.copy_depth_rows()
    summary = result.copy_summary_rows()
    assert years.shape == (50, 3) and rows.shape == (50, 4, 4) and summary.shape == (50, 5)
    assert np.array_equal(prefix.copy_depth_rows(), rows[:10])
    assert np.array_equal(prefix.copy_sampled_year_rows(), years[:10])
    for i in range(50):
        replicate = bootstrap.resample(years[i])
        expected = replicate.copy_depth_rows(depths, "inclusive")
        np.testing.assert_allclose(rows[i], expected, rtol=0, atol=1e-14)
        assert summary[i, 2] == pytest.approx(replicate.arrival_rate, abs=1e-15)
        assert summary[i, 3] == pytest.approx(replicate.zero_annual_mass, abs=1e-15)
        assert summary[i, 4] == replicate.maximum_depth
    years[0, 0] = -1
    rows[0, 0, 0] = -1
    depths[0] = -1
    assert result.copy_sampled_year_rows()[0, 0] > 0
    assert result.copy_depth_rows()[0, 0, 0] == 0
    assert result.depths[0] == 0
    assert bootstrap.run(50, 12345, [0.0, 2, 4, 10], "inclusive").fingerprint == result.fingerprint
    assert bootstrap.run(50, 12346, [0.0, 2, 4, 10], "inclusive").fingerprint != result.fingerprint
    with pytest.raises(ValueError, match=r"^replicate_count\b"):
        bootstrap.run(0, 1, [1.0])
    with pytest.raises(ValueError, match=r"^depth\b"):
        bootstrap.run(1, 1, [float("nan")])
    # The result surface.
    assert (result.replicate_count, result.seed, result.convention) == (50, 12345, "inclusive")
    assert result.bootstrap is bootstrap and result.copy_year_multiplicity_rows().shape == (50, 3)
    assert np.array_equal(result.copy_year_multiplicity_rows().sum(axis=1), np.full(50, 3))
    assert bootstrap.run(50, 12345, [0.0, 2, 4, 10]).fingerprint != result.fingerprint
    with pytest.raises(ValueError):
        result.depths[0] = 1.0


def test_common_near_integral_exposure_replays_canonical_year_law() -> None:
    bootstrap = CompleteYearRainfallBootstrap(curve(exposure=up(3.0), record_years=down(3.0)), "record_count")
    identity = bootstrap.resample([2000, 2001, 2003])
    grid = [0.0, 2, 4, 6, 10]
    result = bootstrap.run(20, 16, grid)
    draws = result.copy_sampled_year_rows()
    rows = result.copy_depth_rows()
    assert identity.exposure_sum == 1
    assert identity.arrival_rate == 1
    assert identity.survival(2) == pytest.approx(0.5, abs=1e-15)
    for i in range(20):
        expected = bootstrap.resample(draws[i]).copy_depth_rows(grid)
        np.testing.assert_allclose(rows[i], expected, rtol=0, atol=1e-14)


# -- CompleteYearRainfallBootstrapVerification --------------------------------------------------------

PROBABILITY_TOLERANCE = 5e-14
"""Absolute bound covering independent summation orders and the count-mixture calculation."""

RATE_TOLERANCE = 1e-14
"""Absolute rate/exposure tolerance for the distinct reconstruction arithmetic order."""

OBSERVED_YEARS = (2000, 2001, 2002, 2004)
"""The four genuinely observed years; 2003 is an explicit unobserved gap."""

THRESHOLDS = (0, .5, 1, 2, 3, 4, 6, 7, 8, 10, 12, 13)
"""Off-atom and on-atom thresholds, including zero and values beyond all support."""

ANNUAL_PROBABILITIES = (1, .99, .9, .75, .5, .2, .05, 1e-12, 5e-324, 0)
"""Annual probabilities spanning the zero atom, interior atoms and the catalog ceiling."""


def create_curve(source: str, duration: float | None) -> ExactRainfallFrequencyCurve:
    """Three original storms: two in 2000 (one crossing into 2001), one in 2002; 2001 and 2004 empty, 2003 missing."""
    grid = Grid(0.0, 0.0, 1.0, 1.0, rows=1, columns=3, crs="F02-RECONSTRUCTION")

    def storm(block: list[float], date: datetime, depth: float) -> CatalogStorm:
        return CatalogStorm(np.array(block, dtype=np.float32).reshape(2, 1, 3), 0, 0, 1.0, date, 0, 2, depth, 4.0)

    storms = [storm([0, 2, 4, 0, 0, 4], datetime(2000, 6, 1), 8.0),
              storm([1, 2, 2, 1, 0, 2], datetime(2000, 12, 31, 23, 0, 0), 4.0),
              storm([0, 2, 6, 0, 2, 6], datetime(2002, 6, 1), 12.0)]
    rate = None if source == "record_count" else 2.75 if source == "calibrated" else 4.5
    catalog = StormCatalog(grid, storms, 4.0, 2.0, 2.0, arrival_rate=rate, arrival_rate_source=source)
    years = [CatalogObservationYear(y, "unobserved" if y == 2003 else "complete", "analytic-fields-v1",
                                    "three-cell-footprint", "source absent" if y == 2003 else "complete time-cell audit")
             for y in range(2000, 2005)]
    history = CatalogObservationHistory(catalog, years)
    return ExactRainfallFrequencyCurve(create_depth_table(catalog, duration), "mm", history)


def create_depth_table(catalog: StormCatalog, duration: float | None) -> TranspositionDepthTable:
    """Physically prepare a point watershed over all three nominally uniform cell placements."""
    basin = CellWeightMask(catalog.grid, [0], [1.0], 1.0)
    domain = CellWeightMask(catalog.grid, [0, 1, 2], [1.0, 1.0, 1.0], 3.0)
    kernels = ResponseKernels(catalog, basin, valid_placements(basin, domain)).prepare()
    return TranspositionDepthTable.create(kernels, duration)


def enumerate_year_draws() -> Iterator[list[int]]:
    """Every ordered four-year sample once, so empty-year probability is checked without sampling variability."""
    for code in range(256):
        remaining = code
        selected = [0] * 4
        for slot in range(4):
            selected[slot] = OBSERVED_YEARS[remaining % len(OBSERVED_YEARS)]
            remaining //= len(OBSERVED_YEARS)
        yield selected


def copy_selected_storms(catalog: StormCatalog, sampled_years: list[int]) -> list[CatalogStorm]:
    """Copy actual rainfall blocks in sampled-year order, each storm with its original full window."""
    storms = []
    for selected in sampled_years:
        for storm in catalog.storms:
            if storm.storm_date.year == selected:
                storms.append(CatalogStorm(np.array(storm.block, copy=True), storm.footprint_row,
                                           storm.footprint_column, storm.step_hours, storm.storm_date,
                                           storm.source_row, storm.source_column, storm.source_basin_average_depth,
                                           float(len(sampled_years))))
    return storms


def reconstruct_curve(original: ExactRainfallFrequencyCurve, storms: list[CatalogStorm]) -> ExactRainfallFrequencyCurve:
    """A new nonempty catalog with recalculated physical depths, built without the bootstrap weights."""
    source = original.depth_table.catalog
    rate = (None if source.arrival_rate_source == "record_count"
            else source.operative_arrival_rate * len(storms) / len(source.storms))
    catalog = StormCatalog(source.grid, storms, 4.0, source.duration_hours, source.time_separation_hours,
                           arrival_rate=rate, arrival_rate_source=source.arrival_rate_source)
    return ExactRainfallFrequencyCurve(create_depth_table(catalog, original.depth_table.critical_duration_hours),
                                       original.depth_units)


def copy_raw_field_depths(storms: list[CatalogStorm], peak_hour: bool) -> list[float]:
    """The point-watershed depths read directly from the two-step, three-cell field blocks."""
    depths = []
    for storm in storms:
        flat = storm.block.reshape(-1)
        for cell in range(3):
            first, second = flat[cell], flat[3 + cell]
            depths.append(float(max(first, second)) if peak_hour else float(np.float32(first + second)))
    return depths


@lru_cache(maxsize=None)
def count_mixture_annual_tail(event_cdf: float, rate: float) -> float:
    """The annual strict tail from an explicit Poisson count mixture over 200 counts."""
    if event_cdf == 1:
        return 0.0
    count_mass = math.exp(-rate)
    annual_cdf = count_mass
    for count in range(1, 201):
        count_mass *= rate / count
        annual_cdf += count_mass * math.pow(event_cdf, count)
    return min(max(1 - annual_cdf, 0.0), 1.0)


def assert_matches_reconstruction(original: ExactRainfallFrequencyCurve, sampled_years: list[int],
                                  actual: RainfallBootstrapReplicate) -> None:
    """Replicate rates, support, atoms and quantiles against physical reconstruction and a count mixture."""
    storms = copy_selected_storms(original.depth_table.catalog, sampled_years)
    assert actual.sampled_years.tolist() == sampled_years
    assert actual.year_multiplicities.tolist() == [sampled_years.count(y) for y in OBSERVED_YEARS]
    assert actual.storm_count == len(storms)
    assert actual.exposure_sum == pytest.approx(len(storms) / 4.0, abs=RATE_TOLERANCE)
    assert actual.rate_source == original.depth_table.catalog.arrival_rate_source
    if not storms:
        assert_empty_annual_measure(actual)
        return
    direct = reconstruct_curve(original, storms)
    assert not actual.is_empty
    assert actual.arrival_rate == pytest.approx(direct.arrival_rate, abs=RATE_TOLERANCE)
    assert actual.support_depths.tolist() == direct.support_depths.tolist()
    assert actual.maximum_depth == direct.maximum_depth
    assert actual.zero_annual_mass == pytest.approx(direct.zero_annual_mass, abs=PROBABILITY_TOLERANCE)
    raw_depths = copy_raw_field_depths(storms, original.depth_table.critical_duration_hours is not None)
    raw_support = sorted(set(raw_depths))
    assert actual.support_depths.tolist() == raw_support
    for threshold in THRESHOLDS:
        for convention in CONVENTIONS:
            exceedances = sum(1 for d in raw_depths if (d > threshold if convention == "strict" else d >= threshold))
            expected_survival = exceedances / len(raw_depths)
            expected_annual = (1.0 if threshold == 0 and convention == "inclusive"
                               else count_mixture_annual_tail(1 - expected_survival, direct.arrival_rate))
            assert actual.survival(threshold, convention) == pytest.approx(expected_survival, abs=PROBABILITY_TOLERANCE)
            assert actual.annual_exceedance_probability(threshold, convention) == pytest.approx(
                expected_annual, abs=PROBABILITY_TOLERANCE)
            assert actual.annual_exceedance_probability(threshold, convention) == pytest.approx(
                direct.annual_exceedance_probability(threshold, convention), abs=PROBABILITY_TOLERANCE)
    for aep in ANNUAL_PROBABILITIES:
        expected = next(depth for depth in [0.0, *raw_support] if count_mixture_annual_tail(
            sum(1 for v in raw_depths if v <= depth) / len(raw_depths), direct.arrival_rate) <= aep)
        assert actual.annual_quantile(aep) == expected
        assert actual.annual_quantile(aep) == direct.annual_quantile(aep)
    assert actual.quantiles(ANNUAL_PROBABILITIES).tolist() == [actual.annual_quantile(a) for a in ANNUAL_PROBABILITIES]
    for atom, depth in enumerate(raw_support):
        boundary = actual.annual_exceedance_probability(depth)
        assert actual.annual_quantile(boundary) == depth
        if boundary > 0 and atom + 1 < len(raw_support):
            assert actual.annual_quantile(down(boundary)) == raw_support[atom + 1]


def assert_empty_annual_measure(actual: RainfallBootstrapReplicate) -> None:
    """The mathematical zero-occurrence case, asserted without building an empty base catalog."""
    assert actual.is_empty
    assert actual.storm_count == 0
    assert actual.exposure_sum == 0
    assert actual.arrival_rate == 0
    assert actual.zero_annual_mass == 1
    assert actual.maximum_depth == 0
    assert actual.support_depths.size == 0
    for threshold in THRESHOLDS:
        for convention in CONVENTIONS:
            assert actual.survival(threshold, convention) == 0
            annual = 1.0 if threshold == 0 and convention == "inclusive" else 0.0
            assert actual.annual_exceedance_probability(threshold, convention) == annual
            assert actual.copy_depth_rows([threshold], convention).tolist() == [[threshold, 0, 0, annual]]
    for aep in ANNUAL_PROBABILITIES:
        assert actual.annual_quantile(aep) == 0
    assert actual.copy_support_rows(0, 0).size == 0


def test_all_year_draws_record_count_matches_direct_catalog_reconstruction() -> None:
    # The chronology spans five calendar years but has only four complete observed years.
    for duration in (None, 1.0):
        original = create_curve("record_count", duration)
        bootstrap = CompleteYearRainfallBootstrap(original, "record_count")
        original_depths = original.depth_table.depths.copy()
        original_fingerprint = original.fingerprint
        assert bootstrap.years == OBSERVED_YEARS
        assert bootstrap.observation_year_count == 4
        empty_count = 0
        # All 4^4 equally likely ordered year selections, without Monte Carlo error.
        for selected in enumerate_year_draws():
            replicate = bootstrap.resample(selected)
            assert_matches_reconstruction(original, selected, replicate)
            empty_count += replicate.is_empty
        assert empty_count == 16, "The two observed empty years give 2^4 all-empty draws out of 4^4."
        assert np.array_equal(original.depth_table.depths, original_depths)
        assert original.fingerprint == original_fingerprint


def test_repeated_years_match_hand_counted_depth_masses() -> None:
    # The three physical fields give multiplicities {3,6,3,2,1} at depths {0,2,4,8,12}.
    bootstrap = CompleteYearRainfallBootstrap(create_curve("record_count", None), "record_count")
    support = [0.0, 2, 4, 8, 12]
    strict_intensities = [1, .5, .25, 1.0 / 12, 0]
    # Selecting 2000 twice retains both of its storms twice, including the full cross-year storm.
    actual = bootstrap.resample([2000, 2000, 2001, 2002])
    assert actual.storm_count == 5
    assert actual.arrival_rate == 1.25
    assert actual.support_depths.tolist() == support
    for depth, intensity in zip(support, strict_intensities, strict=True):
        assert actual.arrival_rate * actual.survival(depth) == pytest.approx(intensity, abs=PROBABILITY_TOLERANCE)
        assert actual.annual_exceedance_probability(depth) == pytest.approx(1 - math.exp(-intensity),
                                                                            abs=PROBABILITY_TOLERANCE)
    assert actual.zero_annual_mass == pytest.approx(math.exp(-1), abs=PROBABILITY_TOLERANCE)
    assert actual.quantiles([.9, .5, .2, .05, 0]).tolist() == [0.0, 2, 8, 12, 12]


def test_declared_rates_match_direct_reconstruction_with_fixed_rate_factor() -> None:
    # Neither a calibrated nor a user-specified rate is mislabeled as record-count evidence.
    for source in ("calibrated", "user_specified"):
        original = create_curve(source, 1.0)
        bootstrap = CompleteYearRainfallBootstrap(original, "scale_catalog_rate")
        for selected in enumerate_year_draws():
            replicate = bootstrap.resample(selected)
            assert_matches_reconstruction(original, selected, replicate)
            assert replicate.rate_source == source
            assert replicate.rate_policy == "scale_catalog_rate"


def test_all_empty_replicate_is_zero_occurrence_under_every_rate_provenance() -> None:
    # All four selected blocks are observed and have no storms assigned by original start year.
    selected = [2001, 2004, 2001, 2004]
    for source in ("record_count", "calibrated", "user_specified"):
        original = create_curve(source, None)
        policy = "record_count" if source == "record_count" else "scale_catalog_rate"
        replicate = CompleteYearRainfallBootstrap(original, policy).resample(selected)
        # N = 0 with probability one, so M = 0 at every annual probability, including AEP zero.
        assert_empty_annual_measure(replicate)
        assert replicate.rate_source == source
        assert replicate.year_multiplicities.tolist() == [0, 2, 0, 2]


def test_bulk_seeded_curves_match_direct_reconstruction_and_preserve_empty_rows() -> None:
    # Sparse reporting depths deliberately omit positive support atoms.
    replicate_count = 256
    sparse_depths = [0.0, 3, 10, 13]
    original = create_curve("calibrated", None)
    bootstrap = CompleteYearRainfallBootstrap(original, "scale_catalog_rate")
    strict = bootstrap.run(replicate_count, 97531, sparse_depths, "strict")
    # Changing the reporting convention must leave the sampled year blocks untouched.
    inclusive = bootstrap.run(replicate_count, 97531, sparse_depths, "inclusive")
    sampled_rows = strict.copy_sampled_year_rows()
    multiplicity_rows = strict.copy_year_multiplicity_rows()
    summaries = strict.copy_summary_rows()
    strict_rows = strict.copy_depth_rows()
    inclusive_rows = inclusive.copy_depth_rows()
    # Only the sampled labels are reference inputs, never the bulk path's exported rate or weights.
    assert np.array_equal(sampled_rows, inclusive.copy_sampled_year_rows())
    assert sampled_rows.size == replicate_count * 4
    assert multiplicity_rows.size == replicate_count * 4
    assert summaries.size == replicate_count * 5
    assert strict_rows.size == replicate_count * len(sparse_depths) * 4
    catalog = original.depth_table.catalog
    empty_count = 0
    for b in range(replicate_count):
        sampled = sampled_rows[b].tolist()
        storms = copy_selected_storms(catalog, sampled)
        direct = reconstruct_curve(original, storms) if storms else None
        expected_rate = original.arrival_rate * len(storms) / len(catalog.storms)
        expected_zero_mass = direct.zero_annual_mass if direct is not None else 1.0
        assert summaries[b, 0] == pytest.approx(len(storms), abs=RATE_TOLERANCE)
        assert summaries[b, 1] == pytest.approx(len(storms) / 4.0, abs=RATE_TOLERANCE)
        assert summaries[b, 2] == pytest.approx(expected_rate, abs=RATE_TOLERANCE)
        assert summaries[b, 3] == pytest.approx(expected_zero_mass, abs=PROBABILITY_TOLERANCE)
        assert summaries[b, 4] == (direct.maximum_depth if direct is not None else 0)
        for y, observed in enumerate(OBSERVED_YEARS):
            assert multiplicity_rows[b, y] == sampled.count(observed)
        for q, depth in enumerate(sparse_depths):
            for convention in CONVENTIONS:
                actual = (strict_rows if convention == "strict" else inclusive_rows)[b, q]
                survival = direct.survival(depth, convention) if direct is not None else 0.0
                annual = (direct.annual_exceedance_probability(depth, convention) if direct is not None
                          else 1.0 if depth == 0 and convention == "inclusive" else 0.0)
                assert actual[0] == depth
                assert actual[1] == pytest.approx(survival, abs=PROBABILITY_TOLERANCE)
                assert actual[2] == pytest.approx(expected_rate * survival, abs=PROBABILITY_TOLERANCE)
                assert actual[3] == pytest.approx(annual, abs=PROBABILITY_TOLERANCE)
        empty_count += not storms
    assert empty_count > 0, "The fixed seed must exercise the bulk all-empty branch."
