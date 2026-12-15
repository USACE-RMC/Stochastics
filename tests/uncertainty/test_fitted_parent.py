"""``FixedThresholdRainfallParent``: known-threshold GPD and count-rate refits of explicit original storms.

Covers the module's behaviour (empty years in
n, coupled magnitude and rate, the strict threshold), ``RainfallParentRefit`` (two L-moments against the
exponential reference, retained support and low-count failures, original pattern identity, the same-record pattern
binding to a pure ``SstEventSampler`` and its refusals), ``RainfallParentBootstrapResult`` (failed rows
in every denominator, parametric prefixes, the mean conditional annual CDF, original pattern rows) and
``RainfallParentObservationAssumptions`` on the pure objects.
The fixed-threshold parent is verified with its independent moment, Poisson-GPD CDF and quantile references, and
the ``RainfallParentWorkerDeterminism`` verification as bitwise snapshots of independent parent jobs scheduled
serially and on thread pools of two, eight and the default number of workers.
"""

from __future__ import annotations

import hashlib
import math
import struct
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta

import numpy as np
import pytest

from stochastics.catalog.catalog import StormCatalog
from stochastics.catalog.observation import CatalogObservationHistory, CatalogObservationYear
from stochastics.catalog.storm import CatalogStorm
from stochastics.geometry import CellWeightMask, Grid, valid_placements
from stochastics.sampling.events import SstEventSampler
from stochastics.transposition.depth_table import TranspositionDepthTable
from stochastics.transposition.kernels import ResponseKernels
from stochastics.uncertainty.fitted_parent import (
    METHOD_VERSION,
    FixedThresholdRainfallParent,
    RainfallParentBootstrapResult,
    RainfallParentObservationAssumptions,
)

DEFAULT_EXCESS = [[1.0, 3], [], [5.0], [7.0, 9, 11]]
"""The default excesses of ``FixedThresholdRainfallParentTests.Parent``."""


def parent(excess_by_year: list[list[float]] | None = None, hit: float = .2) -> FixedThresholdRainfallParent:
    """Original one-cell storms built independently of any placement table (``Parent``)."""
    excess_by_year = DEFAULT_EXCESS if excess_by_year is None else excess_by_year
    grid = Grid(0.0, 0.0, 1.0, 1.0, rows=1, columns=1, crs="TEST")
    storms, magnitudes = [], []
    for y, excesses in enumerate(excess_by_year):
        for j, excess in enumerate(excesses):
            magnitude = 10 + excess
            magnitudes.append(magnitude)
            storms.append(CatalogStorm(np.array([[[magnitude]]], dtype=np.float32), 0, 0, 1.0,
                                       datetime(2000 + y, 1, 1) + timedelta(days=j * 2), 0, 0, magnitude,
                                       float(len(excess_by_year))))
    catalog = StormCatalog(grid, storms, float(len(excess_by_year)), 1.0, 1.0)
    years = [CatalogObservationYear(y, "complete", "archive", "grid", "complete time-cell audit", selection_threshold=10)
             for y in range(2000, 2000 + len(excess_by_year))]
    history = CatalogObservationHistory(catalog, years)
    return FixedThresholdRainfallParent(catalog, history, magnitudes, 10, "archive",
                                        "independently supplied original-storm scalar", "mm", hit,
                                        RainfallParentObservationAssumptions(
                                            True, True, True, "Synthetic complete stationary independent Poisson-GPD "
                                                              "observation declaration."), experimental=True)


def pattern_table(source: FixedThresholdRainfallParent) -> TranspositionDepthTable:
    """The original one-hour single-placement fields, without any fitting or scalar inference (``PatternTable``)."""
    basin = CellWeightMask(source.catalog.grid, [0], [1.0], 1.0)
    placements = valid_placements(basin, basin)
    return TranspositionDepthTable.create(ResponseKernels(source.catalog, basin, placements).prepare(), 1.0)


# -- FixedThresholdRainfallParentTests ----------------------------------------------------------------

def test_source_and_coupled_refit_keep_magnitude_and_rate_record_together() -> None:
    source = parent()
    assert source.observation_year_count == 4
    assert source.storm_count == 6
    assert source.source_fit.domain_arrival_rate == 1.5
    refit = source.resample([2000, 2001, 2000, 2003])
    assert refit.storm_count == 7
    assert refit.domain_arrival_rate == 7.0 / 4
    assert refit.copy_magnitudes().tolist() == [x + 10 for x in [1.0, 3, 1, 3, 7, 9, 11]]
    assert refit.copy_year_multiplicities().tolist() == [2, 1, 0, 1]
    with pytest.raises(ValueError, match="exactly n complete observation-year labels"):
        source.resample([2000, 2001])
    with pytest.raises(ValueError, match="Year 1999 is not a complete observed year"):
        source.resample([2000, 2001, 2002, 1999])
    # The identity surface.
    assert source.METHOD_VERSION == METHOD_VERSION == "sst-fixed-threshold-parent-refit-v1"
    assert "coverage-unqualified" in source.qualification_status
    assert source.copy_years().tolist() == [2000, 2001, 2002, 2003]
    assert refit.copy_sampled_years().tolist() == [2000, 2001, 2000, 2003]


def test_strict_threshold_excludes_equality_without_inventing_missing_magnitudes() -> None:
    source = parent([[-1.0, 0, 1, 3], [], [5.0], [7.0, 9, 11]])
    assert source.storm_count == 6
    rows = source.copy_original_storm_rows()
    assert rows.size == 8 * 4
    assert rows[0, 3] == 0
    assert rows[1, 3] == 0
    assert rows[2, 3] == 1
    assert rows[:, 0].tolist() == list(range(8)) and rows[:, 1].tolist() == [2000] * 4 + [2002] + [2003] * 3


def test_parent_guards() -> None:
    source = parent()
    catalog, history, assumptions = source.catalog, source.history, source.assumptions
    magnitudes = source.copy_original_storm_rows()[:, 2]
    with pytest.raises(ValueError, match="one explicit scalar magnitude per original catalog storm"):
        FixedThresholdRainfallParent(catalog, history, magnitudes[:-1], 10, "archive", "m", "mm", 1, assumptions, experimental=True)
    bad = magnitudes.copy()
    bad[0] = math.nan
    with pytest.raises(ValueError, match="Original storm 0 has a missing"):
        FixedThresholdRainfallParent(catalog, history, bad, 10, "archive", "m", "mm", 1, assumptions, experimental=True)
    with pytest.raises(ValueError, match="Source identity"):
        FixedThresholdRainfallParent(catalog, history, magnitudes, 10, "other", "m", "mm", 1, assumptions, experimental=True)
    with pytest.raises(ValueError, match="below the declared observation threshold"):
        FixedThresholdRainfallParent(catalog, history, magnitudes, 9, "archive", "m", "mm", 1, assumptions, experimental=True)
    with pytest.raises(ValueError, match=r"^hit_probability\b"):
        FixedThresholdRainfallParent(catalog, history, magnitudes, 10, "archive", "m", "mm", 1.5, assumptions, experimental=True)
    undeclared = RainfallParentObservationAssumptions(True, False, True, "dependence unspecified")
    with pytest.raises(ValueError, match="must be explicitly declared"):
        FixedThresholdRainfallParent(catalog, history, magnitudes, 10, "archive", "m", "mm", 1, undeclared, experimental=True)


# -- RainfallParentRefitTests -------------------------------------------------------------------------

def test_two_linear_moments_and_annual_law_match_exponential_oracle() -> None:
    fit = parent([[1.0], [3.0], [6.0], [10.0]]).source_fit
    assert fit.is_available, fit.status
    assert fit.scale == pytest.approx(5, abs=1e-14)
    assert fit.shape == pytest.approx(0, abs=1e-14)
    assert fit.domain_arrival_rate == 1
    assert fit.effective_arrival_rate == .2
    assert fit.annual_cdf(-1) == 0
    assert fit.annual_cdf(0) == pytest.approx(math.exp(-.2), abs=1e-14)
    assert fit.annual_cdf(0) == fit.annual_cdf(9)
    assert fit.annual_quantile(.5) == 0
    assert fit.annual_quantile(.1) == pytest.approx(10 - 5 * math.log(-math.log(.9) / .2), abs=1e-12)
    assert fit.status == "conditional-two-linear-moment-refit-available-unqualified" and fit.warnings == ()


def test_bounded_support_and_low_count_retain_explicit_failures() -> None:
    fit = parent([[100.0], [101.0], [102.0], [200.0]]).source_fit
    assert fit.has_valid_parameters
    assert not fit.is_available
    assert "observed-support" in fit.status
    assert fit.upper_endpoint < 210
    assert math.isnan(fit.annual_cdf(120))
    assert math.isfinite(fit.raw_annual_cdf(120))
    empty = parent().resample([2001, 2001, 2001, 2001])
    assert empty.storm_count == 0
    assert empty.domain_arrival_rate == 0
    assert not empty.is_available
    assert "fewer-than-four" in empty.status
    assert empty.raw_annual_cdf(0) == 1
    assert math.isnan(empty.annual_cdf(0))


def test_original_pattern_identity_preserves_scalar_selection_and_year_multiset() -> None:
    # Two original scalar observations do not exceed the known threshold.
    source = parent([[-1.0, 0, 1, 3], [], [5.0], [7.0, 9, 11]], hit=1)
    fit = source.resample([2000, 2001, 2000, 2003])
    # Original storm indices, not transposed placements, carry the fitted-record multiplicities.
    assert fit.has_original_pattern_identity
    assert fit.copy_original_storm_multiplicities().tolist() == [0, 0, 2, 2, 0, 1, 1, 1]
    assert fit.copy_original_storm_multiplicities().sum() == fit.storm_count
    copy = fit.copy_original_storm_multiplicities()
    copy[2] = 0
    assert fit.copy_original_storm_multiplicities()[2] == 2
    parametric = source.run_parametric(1, 82).refits[0]
    assert not parametric.has_original_pattern_identity
    with pytest.raises(NotImplementedError):
        parametric.copy_original_storm_multiplicities()


def test_same_record_binding_preserves_physical_table_and_coupled_rate() -> None:
    # Count and pattern selection refer to the same selected complete-year record.
    source = parent([[-1.0, 0, 1, 3], [], [5.0], [7.0, 9, 11]], hit=1)
    fit = source.resample([2000, 2001, 2000, 2003])
    table = pattern_table(source)
    # The explicit evidence declares supplied scalars to be the same one-hour basin-average metric.
    sampler = fit.bind_same_record_patterns(table, 1, "mm", "Original scalars are this fixed basin's one-hour depths.",
                                            [1.0])
    # Physics is unchanged, and excluded original patterns never enter the event sampler.
    assert isinstance(sampler, SstEventSampler)
    assert sampler.depth_table is table
    assert sampler.depth_table.catalog is source.catalog
    assert sampler.arrival_rate == pytest.approx(fit.domain_arrival_rate, abs=1e-14)
    assert sampler.parent.arrival_rate == pytest.approx(fit.domain_arrival_rate, abs=1e-14)
    assert list(sampler.storm_multiplicities) == fit.copy_original_storm_multiplicities().tolist()
    counts = fit.copy_original_storm_multiplicities()
    for j in range(100):
        assert counts[sampler.sample(.5, j / 100.0, .5, .5).storm_index] > 0
    assert (fit.pattern_binding_fingerprint(sampler, "Original scalars are one-hour basin-average depths.")
            != fit.pattern_binding_fingerprint(sampler, "Independent evidence for the same declared basin metric."))


def test_same_record_binding_refuses_unsupported_mapping_and_provenance() -> None:
    # A hit probability below one is a domain law, not a silently converted basin law.
    domain = parent()
    with pytest.raises(NotImplementedError):
        domain.source_fit.bind_same_record_patterns(pattern_table(domain), 1, "mm", "Domain original marks.", [1.0])
    basin = parent(hit=1)
    table = pattern_table(basin)
    with pytest.raises(NotImplementedError):
        basin.run_parametric(1, 41).refits[0].bind_same_record_patterns(table, 1, "mm", "Basin metric.", [1.0])
    with pytest.raises(ValueError, match=r"^depth_table\b"):
        basin.source_fit.bind_same_record_patterns(table, .5, "mm", "Basin metric.", [1.0])
    with pytest.raises(ValueError, match=r"^depth_table\b"):
        basin.source_fit.bind_same_record_patterns(table, 1, "in", "Basin metric.", [1.0])
    with pytest.raises(ValueError, match=r"^depth_table\b"):
        basin.source_fit.bind_same_record_patterns(pattern_table(parent(hit=1)), 1, "mm", "Basin metric.", [1.0])
    with pytest.raises(RuntimeError):
        basin.resample([2001, 2001, 2001, 2001]).bind_same_record_patterns(table, 1, "mm", "Basin metric.", [1.0])
    catalog = StormCatalog(basin.catalog.grid, basin.catalog.storms, 4.0, 1.0, 1.0,
                           arrival_rate=basin.catalog.arrival_rate, arrival_rate_source="user_specified")
    declared = FixedThresholdRainfallParent(catalog, basin.history, basin.copy_original_storm_rows()[:, 2], 10,
                                            "archive", "one-hour basin scalar", "mm", 1, basin.assumptions, experimental=True)
    with pytest.raises(NotImplementedError):
        declared.source_fit.bind_same_record_patterns(pattern_table(declared), 1, "mm", "Basin metric.", [1.0])


# -- RainfallParentBootstrapResultTests ---------------------------------------------------------------

def test_failed_rows_make_aggregates_unavailable_without_filtering() -> None:
    result = parent().run_coupled(128, 43)
    assert len(result.refits) == 128
    assert any(not fit.is_available for fit in result.refits)
    assert np.all(np.isnan(result.mean_annual_cdf([0.0, 12, 20])))
    assert np.all(np.isnan(result.annual_quantile_intervals([.01, .1])))
    assert result.copy_fit_rows().size == 128 * 8
    assert result.copy_sampled_year_rows().size == 128 * 4
    assert result.status.startswith("failed-required-refits:") and not result.is_available
    assert all(s == result.status for s in result.annual_quantile_interval_statuses([.01, .1]))
    assert result.mean_annual_cdf_status([0.0]) == result.status


def test_parametric_counts_and_prefix_preserve_actual_exposure_and_coupling() -> None:
    source = parent()
    a = source.run_parametric(32, 74)
    b = source.run_parametric(64, 74)
    assert np.array_equal(a.copy_fit_rows(), b.copy_fit_rows()[:32], equal_nan=True)
    assert a.copy_sampled_year_rows().size == 0
    for fit in a.refits:
        assert fit.observation_year_count == 4
        assert fit.domain_arrival_rate == fit.storm_count / 4.0
        assert fit.effective_arrival_rate == fit.domain_arrival_rate * .2
        assert fit.storm_count == fit.copy_magnitudes().size
    assert a.method == "poisson-gpd-parametric" and a.replicate_count == 32 and a.seed == 74


def test_parametric_marks_are_bitwise_the_per_mark_scalar_draws() -> None:
    # Arrange: the per-mark form, one next_double and one scalar InverseCDF per mark, as the reference
    from pynumerics.distributions import GeneralizedPareto, Poisson
    from stochastics.random import MersenneTwister

    source = parent()
    fit = source.source_fit
    counts = Poisson(fit.domain_arrival_rate * source.observation_year_count)
    gpd = GeneralizedPareto(source._threshold, fit.scale, -fit.shape)
    random = MersenneTwister(91)
    # Act
    result = source.run_parametric(48, 91)
    # Assert
    for refit in result.refits:
        drawn = int(counts.inverse_cdf(random.next_double()))
        expected = np.array([float(gpd.inverse_cdf(random.next_double())) for _ in range(drawn)])
        assert refit.copy_magnitudes().view(np.int64).tolist() == expected.view(np.int64).tolist()


def test_mean_annual_cdf_averages_complete_conditional_laws() -> None:
    source = parent([[x * k for x in (1.0, 2, 3, 20)] for k in range(1, 5)])
    result = source.run_coupled(128, 24)
    assert result.is_available, result.status
    depths = [0.0, 15, 30, 80]
    expected = [sum(fit.annual_cdf(q) for fit in result.refits) / len(result.refits) for q in depths]
    actual = result.mean_annual_cdf(depths)
    np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-14)
    assert abs(actual[2] - source.source_fit.annual_cdf(30)) > 1e-6
    assert result.mean_annual_cdf_status(depths) == "conditional-mean-annual-cdf-unqualified"


def test_original_pattern_rows_keep_every_coupled_world_and_refuse_parametric_mapping() -> None:
    source = parent(hit=1)
    coupled = source.run_coupled(32, 72)
    storms = len(source.catalog.storms)
    rows = coupled.copy_original_storm_multiplicity_rows()
    assert rows.size == 32 * storms
    for r in range(32):
        assert rows[r * storms:(r + 1) * storms].sum() == coupled.refits[r].storm_count
    with pytest.raises(NotImplementedError):
        source.run_parametric(1, 72).copy_original_storm_multiplicity_rows()


# -- RainfallParentObservationAssumptionsTests --------------------------------------------------------

def test_assumptions_fingerprint_binds_observation_evidence() -> None:
    a = RainfallParentObservationAssumptions(True, True, True, "iid complete record")
    b = RainfallParentObservationAssumptions(True, True, True, "iid complete record", True,
                                             support_justification="independent archive outage")
    assert a.fingerprint != b.fingerprint
    assert not a.missingness_ignorable
    with pytest.raises(ValueError, match="evidence"):
        RainfallParentObservationAssumptions(True, True, True, "")
    # A support declaration needs its justification.
    with pytest.raises(ValueError, match="support_justification"):
        RainfallParentObservationAssumptions(True, True, True, "iid complete record", True)
    assert b.missingness_ignorable and b.support_justification == "independent archive outage"


# -- FixedThresholdRainfallParentVerification ---------------------------------------------------------

TOLERANCE = 2e-11
"""Bound for independently ordered moment sums and exponential mappings."""


def verification_parent(excess_by_year: list[list[float]], threshold: float, hit: float) -> FixedThresholdRainfallParent:
    """One original physical storm per explicit scalar, with a complete homogeneous four-year history (``Parent``)."""
    identity = "F07-INDEPENDENT-ORIGINAL-MARKS"
    grid = Grid(0.0, 0.0, 1.0, 1.0, rows=1, columns=1, crs=identity)
    rows = [(threshold + mark, 2000 + y, j) for y, marks in enumerate(excess_by_year) for j, mark in enumerate(marks)]
    storms = [CatalogStorm(np.array([[[depth]]], dtype=np.float32), 0, 0, 1.0,
                           datetime(year, 6, 1) + timedelta(hours=index * 3), 0, 0, depth, 4.0)
              for depth, year, index in rows]
    catalog = StormCatalog(grid, storms, 4.0, 1.0, 1.0)
    history = CatalogObservationHistory(catalog, [
        CatalogObservationYear(y, "complete", identity, "one-cell", "complete synthetic observation record",
                               selection_threshold=0) for y in range(2000, 2004)])
    assumptions = RainfallParentObservationAssumptions(
        True, True, True, "Known complete iid synthetic fixed-threshold Poisson-GPD observation law; verification only.")
    return FixedThresholdRainfallParent(catalog, history, [depth for depth, _, _ in rows], threshold, identity,
                                        "one scalar depth per original storm", "mm", hit, assumptions, experimental=True)


def moments(values: object) -> tuple[float, float]:
    """``(scale, hydrologic shape)`` from two unbiased sample L-moments by direct sorted rank weights."""
    ordered = sorted(float(v) for v in np.asarray(values, dtype=np.float64).ravel())
    n = len(ordered)
    l1 = sum(ordered) / n
    l2 = sum((2 * (i + 1) - n - 1) * v for i, v in enumerate(ordered)) / (n * (n - 1))
    shape = 2 - l1 / l2
    return l1 * (1 - shape), shape


def cdf(depth: float, threshold: float, scale: float, shape: float, rate: float) -> float:
    """The thresholded Poisson-GPD annual CDF, the exact zero-event atom included."""
    if depth < 0:
        return 0.0
    if depth < threshold:
        return math.exp(-rate)
    argument = 1 + shape * (depth - threshold) / scale
    survival = (math.exp(-(depth - threshold) / scale) if shape == 0
                else 0.0 if argument <= 0 else math.pow(argument, -1 / shape))
    return math.exp(-rate * survival)


def quantile(aep: float, threshold: float, scale: float, shape: float, rate: float) -> float:
    """The thresholded annual law inverted independently, annual zero mass and endpoint support kept."""
    if aep >= 1 - math.exp(-rate):
        return 0.0
    survival = -math.log(1 - aep) / rate
    return (threshold - scale * math.log(survival) if shape == 0
            else threshold + scale * (math.pow(survival, -shape) - 1) / shape)


def test_two_moment_fits_match_exact_zero_positive_and_negative_shapes() -> None:
    # Independent unbiased rank-weight moments pin scale and hydrologic xi.
    cases = [([1.0, 3, 6, 10], 5.0, 0.0), ([1.0, 2, 3, 4], 5.0, -1.0), ([1.0, 2, 3, 20], 65.0 / 29, 19.0 / 29)]
    for values, scale, shape in cases:
        for unit_factor in (1.0, 25.4):
            source = verification_parent([[v * unit_factor] for v in values], 2 * unit_factor, .25)
            # One original complete-year block each preserves the fixed threshold and all four excesses.
            fit = source.resample([2000, 2001, 2002, 2003])
            # The rate comes from four storms over four actual years; p_hit thins the rate once, not the depth.
            assert fit.is_available, fit.status
            assert fit.scale == pytest.approx(scale * unit_factor, abs=TOLERANCE)
            assert fit.shape == pytest.approx(shape, abs=TOLERANCE)
            assert fit.domain_arrival_rate == 1
            assert fit.effective_arrival_rate == .25
            assert fit.threshold == 2 * unit_factor


def test_annual_laws_match_closed_forms_and_thinning_at_all_support_regimes() -> None:
    # Rational fitted shapes include an exact exponential limit and a finite upper endpoint.
    for values in ([1.0, 3, 6, 10], [1.0, 2, 3, 4], [1.0, 2, 3, 20]):
        fit = verification_parent([[v] for v in values], 2, .5).resample([2000, 2001, 2002, 2003])
        scale, shape = moments(values)
        # The explicit scalar Poisson/GPD law at negative, zero, gap, tail and endpoint depths.
        for q in (-1.0, 0, 1, 2, 3, 7, 12, 40):
            assert fit.annual_cdf(q) == pytest.approx(cdf(q, 2, scale, shape, .5), abs=TOLERANCE)
        assert fit.annual_cdf(0) == pytest.approx(math.exp(-.5), abs=TOLERANCE)
        assert fit.annual_cdf(0) == fit.annual_cdf(1)
        for p in (.9, .5, .2, .01):
            q = quantile(p, 2, scale, shape, .5)
            assert fit.annual_quantile(p) == pytest.approx(q, abs=TOLERANCE)
            if q > 0:
                assert fit.annual_cdf(q) == pytest.approx(1 - p, abs=TOLERANCE)
        mapped = fit.copy_gev_parameters()
        growth = math.pow(.5, shape)
        assert mapped[0] == pytest.approx(2 + scale * math.log(.5) if shape == 0 else 2 + scale * (growth - 1) / shape,
                                          abs=TOLERANCE)
        assert mapped[1] == pytest.approx(scale if shape == 0 else scale * growth, abs=TOLERANCE)
        assert mapped[2] == pytest.approx(shape, abs=TOLERANCE)


def test_all_complete_year_draws_match_independent_moments_and_retain_failures() -> None:
    # Counts {2,0,1,3}; all 256 ordered n=4 draws are equally likely.
    years = [[1.0, 3], [], [5.0], [7.0, 9, 11]]
    source = verification_parent(years, 2, .5)
    failed = degenerate = 0
    for code in range(256):
        value = code
        labels = []
        for _ in range(4):
            labels.append(2000 + value % 4)
            value //= 4
        excesses = [x for y in labels for x in years[y - 2000]]
        # The same selected years determine both fitted marks and the occurrence denominator.
        actual = source.resample(labels)
        # Independent scalar rank moments, and no replacement or retry of sparse draws.
        assert actual.storm_count == len(excesses)
        assert actual.observation_year_count == 4
        assert actual.domain_arrival_rate == len(excesses) / 4.0
        assert actual.effective_arrival_rate == len(excesses) / 8.0
        assert actual.copy_sampled_years().tolist() == labels
        if len(excesses) < 4:
            failed += 1
            assert not actual.is_available
            assert math.isnan(actual.annual_cdf(5))
            continue
        if all(v == excesses[0] for v in excesses):
            degenerate += 1
            assert not actual.is_available
            assert not actual.has_valid_parameters
            continue
        scale, shape = moments(excesses)
        assert actual.scale == pytest.approx(scale, abs=TOLERANCE)
        assert actual.shape == pytest.approx(shape, abs=TOLERANCE)
    assert failed == 35, "Every sparse draw must remain in the original 256-row denominator."
    assert degenerate == 1, "Four repetitions of the single-mark year give one constant, invalid fit."


def test_expected_cdf_matches_direct_conditional_average_and_differs_from_average_quantile() -> None:
    # Exact enumeration established every possible year draw has a supported fitted endpoint.
    years = [[1.0 * s, 3.0 * s, 6.0 * s, 10.0 * s] for s in range(1, 5)]
    result = verification_parent(years, 0, .25).run_coupled(256, 871)
    grid = [0.0, 1, 3, 10, 30]
    # The Poisson law evaluated independently from the moments of each actual selected mark sample.
    fits = [moments(row.copy_magnitudes()) for row in result.refits]
    expected = [sum(cdf(q, 0, s, k, 1) for s, k in fits) / len(fits) for q in grid]
    actual = result.mean_annual_cdf(grid)
    # One fixed rate per complete-year realization; CDF averaging remains nonlinear under inversion.
    assert result.is_available, result.status
    np.testing.assert_allclose(actual, expected, rtol=0, atol=TOLERANCE)
    mean_quantile = sum(quantile(.1, 0, s, k, 1) for s, k in fits) / len(fits)
    cdf_at_mean_quantile = sum(cdf(mean_quantile, 0, s, k, 1) for s, k in fits) / len(fits)
    assert abs(cdf_at_mean_quantile - .9) > 1e-5, "A mean quantile must not be substituted for expected-CDF inversion."


def test_failures_retain_sparse_and_observed_support_rows_without_filtering() -> None:
    # Sparse year resampling and a known source two-moment fit whose endpoint misses the observed maximum.
    sparse = [[1.0, 3], [], [5.0], [7.0, 9, 11]]
    result = verification_parent(sparse, 2, .5).run_coupled(256, 731)
    bounded = verification_parent([[100.0], [101.0], [102.0], [200.0]], 0, 1).resample([2000, 2001, 2002, 2003])
    # Raw fitted parameters remain inspectable, whereas inferential aggregate calls refuse failed rows.
    assert len(result.refits) == 256
    assert any(r.storm_count < 4 for r in result.refits)
    assert not result.is_available
    assert np.all(np.isnan(result.mean_annual_cdf([0.0, 5, 10])))
    assert np.all(np.isnan(result.annual_quantile_intervals([.1, .01], .05)))
    # A four-event source generates sparse Poisson worlds without retrying until four events exist.
    low_count = verification_parent([[1.0], [3.0], [6.0], [10.0]], 2, .5).run_parametric(128, 319)
    assert len(low_count.refits) == 128
    assert any(row.storm_count < 4 for row in low_count.refits)
    assert not low_count.is_available
    assert np.all(np.isnan(low_count.mean_annual_cdf([0.0, 5, 10])))
    for empty in (row for row in low_count.refits if row.storm_count == 0):
        assert not empty.is_available
        assert empty.domain_arrival_rate == 0
        assert empty.raw_annual_cdf(0) == 1
        assert empty.raw_annual_quantile(.1) == 0
    scale, shape = moments([100.0, 101, 102, 200])
    assert bounded.scale == pytest.approx(scale, abs=TOLERANCE)
    assert bounded.shape == pytest.approx(shape, abs=TOLERANCE)
    assert bounded.has_valid_parameters
    assert not bounded.is_available
    assert bounded.upper_endpoint < 200
    assert math.isnan(bounded.annual_cdf(150))
    assert bounded.raw_annual_cdf(150) == pytest.approx(cdf(150, 0, scale, shape, 1), abs=TOLERANCE)


def test_parametric_refits_match_scalar_moment_replay_and_actual_observation_years() -> None:
    # A fixed threshold and one observation-year denominator shared by every Poisson/GPD refit.
    source = verification_parent([[1.0 * s, 3.0 * s, 6.0 * s, 10.0 * s] for s in range(1, 5)], 2, .25)
    result = source.run_parametric(256, 577)
    # Actual generated marks are inputs to an independent fit, never fitted outputs as expectations.
    assert len(result.refits) == 256
    assert result.copy_sampled_year_rows().size == 0
    # The Poisson mean is the domain lambda n = 16, not the thinned 4; the bound is eight standard errors.
    assert sum(row.storm_count for row in result.refits) / 256 == pytest.approx(16, abs=2.0)
    for row in result.refits:
        assert row.observation_year_count == 4
        assert row.domain_arrival_rate == row.storm_count / 4.0
        assert row.effective_arrival_rate == row.storm_count / 16.0
        excesses = row.copy_magnitudes() - 2
        assert excesses.size == row.storm_count
        if row.storm_count < 4:
            assert not row.is_available
            continue
        scale, shape = moments(excesses)
        assert row.scale == pytest.approx(scale, abs=TOLERANCE)
        assert row.shape == pytest.approx(shape, abs=TOLERANCE)


def test_same_record_pattern_binding_matches_independent_counts_fit_and_physical_identity() -> None:
    # At or below threshold observations remain in the physical table but have zero inferential pattern count.
    blocks = [[-1.0, 0, 1, 3, 6, 10], [2.0, 6, 12, 20], [3.0, 9, 18, 30], [4.0, 12, 24, 40, 4, 12, 24, 40]]
    source = verification_parent(blocks, 2, 1)
    basin = CellWeightMask(source.catalog.grid, [0], [1.0], 1.0)
    kernels = ResponseKernels(source.catalog, basin, valid_placements(basin, basin)).prepare()
    table = TranspositionDepthTable.create(kernels, 1.0)
    original_depths = table.depths.copy()
    original_masses = table.nominal_probabilities.copy()
    original_context, original_metric = table.context_fingerprint, table.metric_fingerprint
    fit = source.resample([2000, 2000, 2003, 2003])
    expected_counts = [0, 0, 2, 2, 2, 2, 0, 0, 0, 0, 0, 0, 0, 0, 2, 2, 2, 2, 2, 2, 2, 2]
    selected_excesses = [1.0, 3, 6, 10, 1, 3, 6, 10] + [4.0, 12, 24, 40] * 4
    scale, shape = moments(selected_excesses)
    # This synthetic fixture has exactly matching one-hour fixed-basin scalar and physical marks.
    evidence = "Independent one-cell one-hour original fields equal the supplied fixed-basin scalar marks in mm."
    sampler = fit.bind_same_record_patterns(table, 1, "mm", evidence, [1.0])
    # The rate changes from the source 20/4 to the selected 24/4 and shares the exact selected scalar multiset.
    assert source.source_fit.storm_count == 20
    assert fit.storm_count == 24
    assert fit.domain_arrival_rate == 6
    assert sampler.arrival_rate == pytest.approx(6, abs=TOLERANCE)
    assert sampler.parent.arrival_rate == pytest.approx(6, abs=TOLERANCE)
    assert fit.scale == pytest.approx(scale, abs=TOLERANCE)
    assert fit.shape == pytest.approx(shape, abs=TOLERANCE)
    assert sampler.parent.scale == pytest.approx(scale, abs=TOLERANCE)
    assert sampler.parent.shape == pytest.approx(shape, abs=TOLERANCE)
    assert fit.copy_original_storm_multiplicities().tolist() == expected_counts
    assert list(sampler.storm_multiplicities) == expected_counts
    assert sampler.depth_table is table
    assert sampler.depth_table.catalog is source.catalog
    assert np.array_equal(table.depths, original_depths)
    assert np.array_equal(table.nominal_probabilities, original_masses)
    assert table.context_fingerprint == original_context
    assert table.metric_fingerprint == original_metric
    assert fit.pattern_binding_fingerprint(sampler, evidence) == fit.pattern_binding_fingerprint(sampler, evidence)
    with pytest.raises(NotImplementedError):
        source.run_parametric(1, 319).refits[0].bind_same_record_patterns(table, 1, "mm", evidence, [1.0])


def test_direct_predictive_storm_maxima_match_mean_annual_cdf_within_hoeffding_bound() -> None:
    # All 256 ordered year draws of this variable-count fixture have supported exact two-moment fits.
    blocks = [[1.0 * s, 3.0 * s, 6.0 * s, 10.0 * s] * (2 if s % 2 == 0 else 1) for s in range(1, 5)]
    ensemble = verification_parent(blocks, 2, .25).run_coupled(128, 8417)
    assert ensemble.is_available
    assert len({row.effective_arrival_rate for row in ensemble.refits}) > 1
    depths = [0.0, 2, 5, 10, 30]
    synthetic_years = 100000
    simultaneous_failure_probability = 1e-6
    # Hoeffding and a union bound across all five declared depths, frozen before executing the test.
    bound = math.sqrt(math.log(2.0 * len(depths) / simultaneous_failure_probability) / (2 * synthetic_years))
    fits = [moments(row.copy_magnitudes() - 2) for row in ensemble.refits]
    expected = [sum(cdf(q, 2, s, k, row.storm_count / 16.0) for (s, k), row in zip(fits, ensemble.refits, strict=True))
                / len(fits) for q in depths]
    np.testing.assert_allclose(ensemble.mean_annual_cdf(depths), expected, rtol=0, atol=TOLERANCE)
    # Each synthetic year picks a refit, then a Poisson count and every storm mark (closed-form GPD inverse). The
    # The stream is immaterial to the Hoeffding bound, so a vectorized NumPy stream runs the Monte Carlo check.
    rng = np.random.default_rng(17071)
    rates = np.array([row.effective_arrival_rate for row in ensemble.refits])
    scales = np.array([row.scale for row in ensemble.refits])
    shapes = np.array([row.shape for row in ensemble.refits])
    selected = rng.integers(0, len(ensemble.refits), synthetic_years)
    counts = rng.poisson(rates[selected])
    owner = np.repeat(np.arange(synthetic_years), counts)
    u = rng.random(owner.size)
    s, k = scales[selected][owner], shapes[selected][owner]
    with np.errstate(divide="ignore", invalid="ignore"):
        marks = np.where(k == 0, 2 - s * np.log1p(-u), 2 + s * np.expm1(-k * np.log1p(-u)) / k)
    maxima = np.zeros(synthetic_years)
    np.maximum.at(maxima, owner, marks)
    # A predictive mixture computation, never rainfall interval coverage or an equivalent record length.
    for depth, value in zip(depths, expected, strict=True):
        empirical = float(np.mean(maxima <= depth))
        assert abs(empirical - value) <= bound, f"Depth {depth}: empirical CDF {empirical}, mean CDF {value}, bound {bound}."


# -- RainfallParentWorkerDeterminismVerification ------------------------------------------------------

def run_job(sparse: bool, parametric: bool, seed: int) -> RainfallParentBootstrapResult:
    """An isolated same-record parent and one serial batch (``RunJob``): fresh catalog, history and parent."""
    identity = "synthetic-parent-independent-worker-record"
    excess_by_year = ([[1.0, 3], [], [5.0], [7.0, 9, 11]] if sparse
                      else [[1.0, 3, 6, 10] * count for count in range(1, 5)])
    grid = Grid(0.0, 0.0, 1.0, 1.0, rows=1, columns=1, crs=identity)
    marks = [(5 + value, 2000 + year, index) for year, values in enumerate(excess_by_year)
             for index, value in enumerate(values)]
    storms = [CatalogStorm(np.array([[[magnitude]]], dtype=np.float32), 0, 0, 1.0,
                           datetime(year, 6, 1) + timedelta(hours=3 * index), 0, 0, magnitude, 4.0)
              for magnitude, year, index in marks]
    catalog = StormCatalog(grid, storms, 4.0, 1.0, 1.0)
    history = CatalogObservationHistory(catalog, [
        CatalogObservationYear(y, "complete", identity, "one-cell",
                               "Entire synthetic observation year including zero-event years", selection_threshold=5)
        for y in range(2000, 2004)])
    assumptions = RainfallParentObservationAssumptions(
        True, True, True, "Explicit conditional complete iid marked-Poisson fixture for scheduling verification only.")
    source = FixedThresholdRainfallParent(catalog, history, [m for m, _, _ in marks], 5, identity,
                                          "Original synthetic fixed-basin one-hour scalar", "mm", 1, assumptions, experimental=True)
    return source.run_parametric(64, seed) if parametric else source.run_coupled(64, seed)


def snapshot(result: RainfallParentBootstrapResult) -> str:
    """The exact public result state with raw array bits, without a numerical comparison tolerance (``Snapshot``)."""
    parts: list[str] = []

    def text(*values: str) -> None:
        parts.append(f"S{len(values)}:" + "".join(f"{len(v)}:{v}" for v in values))

    def doubles(values: object) -> None:
        array = np.asarray(values, dtype=np.float64).ravel()
        parts.append(f"D{array.size}:" + "".join(struct.pack("<d", x).hex() for x in array.tolist()))

    def integers(values: object) -> None:
        array = np.asarray(values).ravel()
        parts.append(f"I{array.size}:" + "".join(f"{int(x)}," for x in array.tolist()))

    depths, aeps = [0.0, 5, 10, 30], [.1, .01]
    text(result.parent.fingerprint, result.parent.source_fit.fingerprint, result.fingerprint, result.method,
         result.status, result.qualification_status, str(result.is_available))
    doubles(result.parent.source_fit.copy_fit_row())
    doubles(result.parent.copy_original_storm_rows())
    doubles(result.copy_fit_rows())
    integers(result.copy_fit_availability())
    integers(result.copy_sampled_year_rows())
    integers(result.copy_year_multiplicity_rows())
    if all(row.has_original_pattern_identity for row in result.refits):
        integers(result.copy_original_storm_multiplicity_rows())
    doubles(result.copy_annual_cdf_rows(depths))
    doubles(result.copy_annual_quantile_rows(aeps))
    doubles(result.mean_annual_cdf(depths))
    doubles(result.annual_quantile_intervals(aeps, .05))
    text(result.mean_annual_cdf_status(depths))
    text(*result.annual_quantile_interval_statuses(aeps, .05))
    for row in result.refits:
        text(row.fingerprint, row.status, row.qualification_status, str(row.is_available),
             str(row.has_valid_parameters), str(row.has_original_pattern_identity))
        text(*row.warnings)
        doubles(row.copy_magnitudes())
        integers(row.copy_sampled_years())
        integers(row.copy_year_multiplicities())
        doubles(row.copy_annual_cdfs(depths))
        doubles(row.copy_annual_quantiles(aeps))
        doubles(row.copy_gev_parameters())
    return "".join(parts)


def test_independent_parent_jobs_are_bitwise_identical_at_every_worker_limit() -> None:
    # Both a populated fixture and sparse and empty years, both methods, eight independent seeds.
    jobs = [(sparse, parametric, 731 + 17 * index) for sparse in (False, True) for parametric in (False, True)
            for index in range(8)]
    serial = [snapshot(run_job(*job)) for job in jobs]
    assert any(not row.is_available for job in jobs if job[0] for row in run_job(*job).refits), \
        "The comparison must include actual failed rows, not only successful fits."
    # Independent callable jobs scheduled externally; the slot is the stable job index, not completion order.
    for workers in (2, 8, None):
        with ThreadPoolExecutor(max_workers=workers) as pool:
            scheduled = list(pool.map(lambda job: snapshot(run_job(*job)), jobs))
        # NaN and infinite diagnostic bits are compared unchanged; nothing is filtered or clamped.
        assert scheduled == serial, f"Independent-job scheduling changed a retained product at workers={workers}."
        assert hashlib.sha256("\n".join(scheduled).encode()).hexdigest() == \
            hashlib.sha256("\n".join(serial).encode()).hexdigest()
