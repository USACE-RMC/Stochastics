"""``CompleteYearRainfallSmallerSample``: m-year draws, grouped qualification laws, normalized roots, size selection.

Covers the module's behaviour (the m
exposure denominator, replayable prefixes, unnormalized integer qualifications, placement-denominator groups),
``RainfallSmallerSampleReplicate`` (scale, multiset fingerprints, the coherent annual atom inverse),
``RainfallSmallerSampleResult``, ``RainfallSmallerSampleSelection``,
``RainfallSampleSizeSelectionResult``, ``RainfallNormalizedRoots`` and
``RainfallRootAssumptions`` on the pure objects, with ``curve`` the shared ``Curve`` helper of the
bootstrap tests. The verification covers exhaustive enumerations of every draw, rational rates and placement tails, roots
and their signed type-7 inversion from year labels and physical atoms, the exact KS fixtures and the
largest-minimizer selection, and the explicit failure states.
"""

from __future__ import annotations

import math
from collections.abc import Iterator
from datetime import datetime, timedelta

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
from stochastics.uncertainty.smaller_sample import (
    METHOD_VERSION,
    ROOT_STATISTICS,
    SAMPLING_MODES,
    CompleteYearRainfallSmallerSample,
    RainfallNormalizedRoots,
    RainfallRootAssumptions,
    fixed_candidates,
    geometric_candidates,
    select,
    two_sample_distance,
)
from uncertainty.test_bootstrap import curve

CONVENTIONS = ("strict", "inclusive")


def up(value: float) -> float:
    """``Math.BitIncrement``."""
    return math.nextafter(value, math.inf)


def down(value: float) -> float:
    """``Math.BitDecrement``."""
    return math.nextafter(value, -math.inf)


def one_cell_curve(storms: list[CatalogStorm], n: int, rate: float, crs: str = "TEST", source: str = "archive",
                   selection_threshold: float | None = None) -> ExactRainfallFrequencyCurve:
    """A one-cell, one-placement exact curve over ``n`` complete years from 2000 with a declared rate."""
    grid = Grid(0.0, 0.0, 1.0, 1.0, rows=1, columns=1, crs=crs)
    catalog = StormCatalog(grid, storms, float(n), 1.0, 1.0, arrival_rate=rate, arrival_rate_source="user_specified")
    mask = CellWeightMask(grid, [0], [1.0], 1.0)
    table = TranspositionDepthTable.create(ResponseKernels(catalog, mask, valid_placements(mask, mask)).prepare())
    years = [CatalogObservationYear(y, "complete", source, "grid", "audit", selection_threshold=selection_threshold)
             for y in range(2000, 2000 + n)]
    return ExactRainfallFrequencyCurve(table, "mm", CatalogObservationHistory(catalog, years))


def scalar_storm(depth: float, date: datetime, exposure: float) -> CatalogStorm:
    """A one-cell, one-step storm of one depth."""
    value = np.float32(depth)
    return CatalogStorm(np.array([[[value]]], dtype=np.float32), 0, 0, 1.0, date, 0, 0, float(value), exposure)


def boundary_curve(qualifying_count: int) -> ExactRainfallFrequencyCurve:
    """47 complete scalar years with all qualifying marks in one year (``BoundaryCurve``)."""
    n = 47
    storms = [scalar_storm(2.0, datetime(2000, 1, 1) + timedelta(hours=i), float(n)) for i in range(qualifying_count)]
    storms += [scalar_storm(0.0, datetime(2000 + i, 1, 1), float(n)) for i in range(1, n)]
    return one_cell_curve(storms, n, .05 * (len(storms) / float(n)))


def denominator_curve() -> ExactRainfallFrequencyCurve:
    """Physical fields with two, three and one valid placement denominators (``DenominatorCurve``)."""
    grid = Grid(0.0, 0.0, 1.0, 1.0, rows=1, columns=3, crs="TEST")
    fields = [[0.0, 1.0], [0.0, 1.0, 2.0], [0.0]]
    storms = [CatalogStorm(np.array([[field]], dtype=np.float32), 0, 0, 1.0, datetime(2000 + i, 1, 1), 0,
                           len(field) - 1, max(field), 3.0) for i, field in enumerate(fields)]
    catalog = StormCatalog(grid, storms, 3.0, 1.0, 1.0)
    basin = CellWeightMask(grid, [0], [1.0], 1.0)
    domain = CellWeightMask(grid, [0, 1, 2], [1.0, 1.0, 1.0], 3.0)
    table = TranspositionDepthTable.create(ResponseKernels(catalog, basin, valid_placements(basin, domain)).prepare())
    years = [CatalogObservationYear(y, "complete", "archive", "grid", "audit") for y in range(2000, 2003)]
    return ExactRainfallFrequencyCurve(table, "mm", CatalogObservationHistory(catalog, years))


def atom_boundary_sampler(n: int, rate_scale: float) -> CompleteYearRainfallSmallerSample:
    """Five scalar marks at depths one and two with real declared empty synthetic years (``AtomBoundarySampler``)."""
    storms = [scalar_storm(depth, datetime(2000 + i, 1, 1), float(n)) for i, depth in enumerate([1, 1, 1, 1, 2])]
    original = one_cell_curve(storms, n, rate_scale * (5.0 / n), source="synthetic")
    return CompleteYearRainfallSmallerSample(original, "scale_catalog_rate", "with_replacement", experimental=True)


def interior_curve() -> ExactRainfallFrequencyCurve:
    """Four complete-year fields with different low atoms and a common separate ceiling (``InteriorCurve``)."""
    grid = Grid(0.0, 0.0, 1.0, 1.0, rows=1, columns=4, crs="TEST")
    storms = [CatalogStorm(np.array([[[low, low + 1, low + 2, 100.0]]], dtype=np.float32), 0, 0, 1.0,
                           datetime(2000 + i, 1, 1), 0, 0, low, 4.0) for i, low in enumerate([1.0, 5.0, 9.0, 13.0])]
    catalog = StormCatalog(grid, storms, 4.0, 1.0, 1.0)
    basin = CellWeightMask(grid, [0], [1.0], 1.0)
    domain = CellWeightMask(grid, [0, 1, 2, 3], [1.0] * 4, 4.0)
    table = TranspositionDepthTable.create(ResponseKernels(catalog, basin, valid_placements(basin, domain)).prepare())
    years = [CatalogObservationYear(y, "complete", "archive", "grid", "audit") for y in range(2000, 2004)]
    return ExactRainfallFrequencyCurve(table, "mm", CatalogObservationHistory(catalog, years))


# -- CompleteYearRainfallSmallerSampleTests -----------------------------------------------------------

def test_resample_uses_m_and_retains_empty_years() -> None:
    original = curve()
    sampler = CompleteYearRainfallSmallerSample(original, "record_count", "with_replacement", experimental=True)
    draw = sampler.resample([2000, 2000])
    assert draw.sample_year_count == 2
    assert draw.storm_count == 4
    assert draw.arrival_rate == 2
    assert draw.copy_depth_rows([2.0])[0, 2] == pytest.approx(.5, abs=1e-14)
    empty = sampler.resample([2001])
    assert empty.is_empty
    assert empty.annual_exceedance_probability(2) == 0
    assert empty.zero_annual_mass == 1
    assert empty.annual_quantile(.01) == 0
    with pytest.raises(ValueError, match="Year 2002 is not a complete observed sampling unit"):
        sampler.resample([2002])
    with pytest.raises(ValueError, match="exactly n complete-year draws"):
        CompleteYearRainfallBootstrap(original, "record_count").resample([2000])
    # The identity surface and the size guard.
    assert sampler.METHOD_VERSION == METHOD_VERSION and sampler.mode == "with_replacement"
    assert sampler.qualification_status == "unqualified-rainfall-smaller-sample"
    assert SAMPLING_MODES == ("with_replacement", "without_replacement")
    assert ROOT_STATISTICS == ("intensity", "annual_aep", "depth", "log_depth")
    with pytest.raises(ValueError, match=r"^sample_year_count\b"):
        sampler.resample([2000, 2001, 2003, 2000])
    with pytest.raises(ValueError, match=r"^mode\b"):
        CompleteYearRainfallSmallerSample(original, "record_count", "sideways", experimental=True)


def test_run_replay_prefix_and_subset_distinctness() -> None:
    for mode in SAMPLING_MODES:
        sampler = CompleteYearRainfallSmallerSample(curve(), "record_count", mode, experimental=True)
        a = sampler.run(2, 10, 43, [0.0, 2, 6])
        b = sampler.run(2, 20, 43, [0.0, 2, 6])
        assert np.array_equal(a.copy_sampled_year_rows(), b.copy_sampled_year_rows()[:10])
        for r in range(10):
            draw = a.get_replicate(r)
            if mode == "without_replacement":
                assert len(set(draw.sampled_years.tolist())) == 2
            expected = draw.copy_depth_rows(a.depths)
            np.testing.assert_allclose(a.copy_depth_rows()[r], expected, rtol=0, atol=1e-14)
        if mode == "without_replacement":
            with pytest.raises(ValueError, match="cannot repeat a year"):
                sampler.resample([2000, 2000])


def test_unnormalized_qualification_counts_remove_total_count_and_year_grouping_roundoff() -> None:
    # Three qualifying marks travel in one year; all other years contain dry marks.
    sampler = CompleteYearRainfallSmallerSample(boundary_curve(3), "scale_catalog_rate", "with_replacement", experimental=True)
    sample = sampler.run(47, 512, 73, [1.0])
    multiplicities = sample.copy_year_multiplicity_rows()
    rows = sample.copy_depth_rows()
    counts = sample.copy_summary_rows()
    by_qualification: dict[int, float] = {}
    # Count cancellation occurs before normalization, not through separately rounded rate and survival.
    assert sampler.rate_scale == .05
    assert len(set(counts[:, 0].tolist())) > 1
    for r in range(sample.replicate_count):
        qualifying = 3 * int(multiplicities[r, 0])
        expected = sampler.rate_scale * qualifying / 47
        assert rows[r, 0, 2] == expected, f"replicate {r}, qualifying count {qualifying}"
        if qualifying in by_qualification:
            assert by_qualification[qualifying] == rows[r, 0, 2]
        else:
            by_qualification[qualifying] = float(rows[r, 0, 2])
        assert sample.get_replicate(r).copy_depth_rows([1.0])[0, 2] == expected
    assert 6 in by_qualification


def test_placement_denominator_groups_preserve_both_exceedance_conventions() -> None:
    # One year has a two-placement storm, another a three-placement storm, and the last a dry singleton.
    sampler = CompleteYearRainfallSmallerSample(denominator_curve(), "record_count", "with_replacement", experimental=True)
    assert np.bincount(sampler.original_curve.depth_table.storm_indices, minlength=3).tolist() == [2, 3, 1]
    for convention in CONVENTIONS:
        # The same draw identity feeds all reporting APIs and the independently counted placement fractions.
        sample = sampler.run(2, 80, 73, [0.0, 1.0], convention)
        multiplicities = sample.copy_year_multiplicity_rows()
        rows = sample.copy_depth_rows()
        for r in range(sample.replicate_count):
            two, three, one = (int(x) for x in multiplicities[r])
            mass = three / 3.0 if convention == "strict" else two / 2.0 + (2 * three) / 3.0
            expected = sampler.rate_scale * mass / 2
            # No post-hoc rounding or domain tolerance is used to make these rows agree.
            assert rows[r, 1, 2] == expected
            draw = sample.get_replicate(r)
            replay = draw.copy_depth_rows(sample.depths, convention)
            assert np.array_equal(replay, rows[r])
            assert rows[r, 1, 3] == draw.annual_exceedance_probability(1, convention)
            assert rows[r, 1, 1] == draw.survival(1, convention)
            if convention == "inclusive":
                assert rows[r, 0, 3] == 1
                assert rows[r, 0, 2] == (two + three + one) / 2.0


# -- RainfallSmallerSampleReplicateTests --------------------------------------------------------------

def test_scale_and_fingerprint_use_m_and_preserve_order_independent_identity() -> None:
    sampler = CompleteYearRainfallSmallerSample(curve(source="calibrated"), "scale_catalog_rate", "with_replacement", experimental=True)
    a = sampler.resample([2000, 2001])
    b = sampler.resample([2001, 2000])
    assert a.rate_scale == 2
    assert a.arrival_rate == 2
    assert a.fingerprint == b.fingerprint
    assert a.rate_source == "calibrated"
    years = a.copy_sampled_years()
    years[0] = 1990
    assert a.sampled_years[0] == 2000
    assert a.support_depths.tolist() == [0.0, 2, 4]
    assert a.copy_depth_rows([2.0])[0, 2] == pytest.approx(.5, abs=1e-14)
    assert a.rate_policy == "scale_catalog_rate" and a.sampler is sampler
    with pytest.raises(ValueError):
        a.sampled_years[0] = 1990


def test_annual_atom_round_trip_uses_the_same_tail_without_tolerance() -> None:
    # Five scalar source marks occupy five years; every other year is explicitly observed empty.
    for years, scale in ((17, .0005), (53, .0005), (53, .005)):
        sampler = atom_boundary_sampler(years, scale)
        draw = sampler.resample(sampler.copy_years())
        atom_tail = draw.annual_exceedance_probability(1)
        zero_tail = draw.annual_exceedance_probability(0)
        # Invert the actual forward result and its adjacent representable probabilities.
        aeps = [atom_tail, down(atom_tail), up(atom_tail), zero_tail, 0]
        quantiles = draw.quantiles(aeps)
        # At equality, the first admissible atom is one; immediately below it the next atom is two.
        assert sampler.rate_scale == scale
        assert 0 < atom_tail < zero_tail
        assert draw.annual_quantile(atom_tail) == 1, f"n={years}, k={scale}"
        assert quantiles.tolist() == [1.0, 2, 1, 0, 2]
        assert draw.copy_depth_rows([1.0])[0, 3] == atom_tail


def test_full_depth_center_uses_coherent_atom_inverse() -> None:
    # The rounded legacy normalized tail lies one ulp above the public grouped tail at depth one.
    sampler = atom_boundary_sampler(17, .0005)
    probability = sampler.resample(sampler.copy_years()).annual_exceedance_probability(1)
    result = sampler.run(17, 16, 42, [])
    assumptions = RainfallRootAssumptions(
        True, True, True, "Hypothetical independent stationary observation years, finite positive variance and fixed "
        "scale.", smooth_interior_slope_magnitude=1,
        smooth_interior_evidence="Declared unique positive interior limiting solution and a finite nonzero slope.")
    # Empirical atom discreteness does not silently change the full center's annual-law arithmetic.
    for statistic in ("depth", "log_depth"):
        root = RainfallNormalizedRoots.create(result, statistic, probability, assumptions)
        assert root.raw_full_estimate == 1
        assert root.full_estimate == (0.0 if statistic == "log_depth" else 1.0)


# -- RainfallSmallerSampleResultTests -----------------------------------------------------------------

def test_copy_and_fingerprint_preserve_owned_arrays_and_rule_identity() -> None:
    original = curve()
    sampler = CompleteYearRainfallSmallerSample(original, "record_count", "with_replacement", experimental=True)
    result = sampler.run(1, 10, 12, [2.0])
    assert result.sampler.original_curve.depth_table is original.depth_table
    assert result.copy_sampled_year_rows().size == 10
    assert result.copy_year_multiplicity_rows().size == 30
    assert result.copy_summary_rows().size == 50
    assert result.copy_depth_rows().size == 40
    rows = result.copy_depth_rows()
    rows[0, 0, 0] = -1
    assert result.copy_depth_rows()[0, 0, 0] == 2
    grid = result.copy_depths()
    grid[0] = -1
    assert result.depths[0] == 2
    assert result.fingerprint != sampler.run(2, 10, 12, [2.0]).fingerprint
    with pytest.raises(ValueError, match=r"^index\b"):
        result.get_replicate(10)
    # The result surface.
    assert (result.sample_year_count, result.replicate_count, result.seed, result.convention) == (1, 10, 12, "strict")
    assert result.qualification_status == sampler.qualification_status
    assert result.read_depth_value(0, 0, 0) == 2.0


# -- RainfallSmallerSampleSelectionTests --------------------------------------------------------------

def test_grid_and_ks_preserve_original_adjacency_and_jumps() -> None:
    assert geometric_candidates(8).tolist() == [8, 6, 5, 4, 3, 2, 1]
    assert fixed_candidates(9).tolist() == [3, 4, 7]
    assert two_sample_distance([0.0, 1, 1], [1.0, 1, 1]) == two_sample_distance([0.0, 0, 0], [0.0, 0, 1])
    assert two_sample_distance([0.0, 0], [0.0, 1]) == .5
    assert two_sample_distance([1.0, 1, 2], [1.0, 2, 1]) == 0
    with pytest.raises(ValueError, match="entirely finite"):
        two_sample_distance([1.0, math.nan], [1.0])
    with pytest.raises(ValueError, match="nonempty"):
        two_sample_distance([], [1.0])
    with pytest.raises(ValueError, match=r"^n\b"):
        geometric_candidates(0)


def test_unknown_law_retains_every_candidate_and_unavailable_comparison() -> None:
    sampler = CompleteYearRainfallSmallerSample(curve(), "record_count", "with_replacement", experimental=True)
    result = select(sampler, 12, 13, "depth", .01, RainfallRootAssumptions(False, False, True, "unknown depth law"))
    assert len(result.candidates) == 3
    assert len(result.adjacent_statuses) == 2
    assert result.selected_sample_year_count == 0
    assert np.all(np.isnan(result.copy_adjacent_rows()[:, 2]))
    assert all(status.startswith("adjacent-root-unavailable") for status in result.adjacent_statuses)


def test_fixed_power_candidates_respect_exact_integer_boundaries() -> None:
    # 1024^(5/10)=32, ^(7/10)=128 and ^(9/10)=512 exactly.
    assert fixed_candidates(1024).tolist() == [32, 128, 512]
    assert fixed_candidates(1023).tolist() == [31, 127, 511]
    assert fixed_candidates(1025).tolist() == [32, 128, 512]


# -- RainfallSampleSizeSelectionResultTests -----------------------------------------------------------

def test_subset_selection_keeps_full_subset_and_heuristic_scope() -> None:
    sampler = CompleteYearRainfallSmallerSample(curve(), "record_count", "without_replacement", experimental=True)
    result = select(sampler, 64, 42, "intensity", 2,
                    RainfallRootAssumptions(True, True, True, "iid complete years; ignorable gaps", True))
    assert result.candidates[0].result.sample_year_count == 3
    assert not result.candidates[0].is_available
    assert math.isnan(result.copy_adjacent_rows()[0, 2])
    assert "heuristic" in result.selection_scope
    assert result.candidates[0].copy_roots().size == 64
    rows = result.copy_adjacent_rows()
    rows[0, 0] = -1
    assert result.copy_adjacent_rows()[0, 0] == 3
    assert "unqualified-size-selection" in result.qualification_status


# -- RainfallNormalizedRootsTests ---------------------------------------------------------------------

def test_intensity_root_centered_at_full_and_scaled_at_m() -> None:
    sampler = CompleteYearRainfallSmallerSample(curve(), "record_count", "with_replacement", experimental=True)
    result = sampler.run(2, 80, 42, [2.0])
    roots = RainfallNormalizedRoots.create(result, "intensity", 2, RainfallRootAssumptions(
        True, True, True, "iid complete years; gap independent of rainfall", True))
    assert roots.is_available, roots.status
    values = roots.copy_estimates()
    normalized = roots.copy_roots()
    for value, root in zip(values, normalized, strict=True):
        assert root == pytest.approx(math.sqrt(2) * (value - .5), abs=1e-14)
    assert 0 in values.tolist()
    unknown = RainfallNormalizedRoots.create(result, "intensity", 2, RainfallRootAssumptions(True, True, True, "iid"))
    assert not unknown.is_available
    assert math.isnan(unknown.invert()[0])
    assert "gap-missingness-law-unavailable" in unknown.status


def test_full_subset_and_depth_law_are_unavailable() -> None:
    sampler = CompleteYearRainfallSmallerSample(curve(), "record_count", "without_replacement", experimental=True)
    result = sampler.run(3, 8, 42, [2.0])
    assumptions = RainfallRootAssumptions(True, True, True, "iid with ignorable gap", True)
    root = RainfallNormalizedRoots.create(result, "intensity", 2, assumptions)
    assert not root.is_available
    assert "full-subset" in root.status
    assert np.all(np.abs(root.copy_roots()) < 1e-14)
    depth = RainfallNormalizedRoots.create(result, "log_depth", 0, assumptions)
    assert not depth.is_available
    assert len(depth.replicate_statuses) == 8
    assert depth.copy_roots().size == 8


def test_declared_interior_law_depth_and_log_depth_remain_conditional_and_available() -> None:
    # Each year has positive interior support and a shared separate finite ceiling.
    sampler = CompleteYearRainfallSmallerSample(interior_curve(), "record_count", "with_replacement", experimental=True)
    sample = sampler.run(2, 256, 73, [])
    declared = RainfallRootAssumptions(
        True, True, True, "Hypothetical iid smooth limiting intensity, positive finite year variance.",
        smooth_interior_slope_magnitude=1,
        smooth_interior_evidence="Unique positive interior solution at AEP .5, no limiting atom, negative finite slope "
                                 "and local stochastic regularity.")
    unknown = RainfallRootAssumptions(True, True, True, "Year law declared; limiting quantile law unknown.")
    for statistic in ("depth", "log_depth"):
        # Both statistics use the same untransformed exact depths and distinct declared transformations.
        roots = RainfallNormalizedRoots.create(sample, statistic, .5, declared)
        unavailable = RainfallNormalizedRoots.create(sample, statistic, .5, unknown)
        # Conditional availability does not infer smoothness or coverage from finite atoms.
        assert roots.is_available, roots.status
        assert not unavailable.is_available
        assert roots.raw_full_estimate == pytest.approx(6, abs=1e-14)
        raw = roots.copy_raw_estimates()
        assert np.all((raw > 0) & (raw < 100))
        assert len(set(raw.tolist())) > 1
        assert all(status == "finite" for status in roots.replicate_statuses)
        assert np.all(np.isfinite(roots.invert()))
        assert "unqualified" in roots.qualification_status
        assert roots.statistic == statistic and roots.ordinate == .5


def test_intensity_boundary_count_three_and_thirteen_invert_to_exact_zero() -> None:
    # Binomial year multiplicities have a high type-7 count quantile exactly twice the full count.
    for full_count in (3, 13):
        sampler = CompleteYearRainfallSmallerSample(boundary_curve(full_count), "scale_catalog_rate",
                                                    "with_replacement", experimental=True)
        sample = sampler.run(47, 512, 73, [1.0])
        multiplicities = sample.copy_year_multiplicity_rows()
        count_values = sorted(full_count * int(multiplicities[r, 0]) for r in range(512))
        h = 511 * .9
        weight = h - math.floor(h)
        upper_count = count_values[math.floor(h)] + weight * (count_values[math.ceil(h)] - count_values[math.floor(h)])
        assert upper_count == 2 * full_count
        # The signed normalized-root method is inverted without multiplying and dividing rounded roots.
        roots = RainfallNormalizedRoots.create(sample, "intensity", 1, RainfallRootAssumptions(
            True, True, True, "Independent stationary complete years and an explicit fixed multiplier."))
        interval = roots.invert(.2)
        # Exact zero is a valid raw endpoint, not an outside-domain limit softened by a tolerance.
        assert roots.is_available, roots.status
        assert roots.full_estimate == sampler.rate_scale * full_count / 47
        assert interval[0] == 0.0, f"full count {full_count}"
        assert roots.interval_status(.2) == "conditional-raw-interval-unqualified"
        assert np.all(np.isfinite(roots.copy_roots()))


def test_intensity_equal_year_means_have_exact_zero_roots_across_m() -> None:
    # Year qualifications [2,0,1,...,1] have full mean one and positive observed variance.
    storms = [scalar_storm(0.0 if y == 1 else 2.0, datetime(2000 + y, 1, 1) + timedelta(hours=i), 47.0)
              for y in range(47) for i in range(2 if y == 0 else 1)]
    sampler = CompleteYearRainfallSmallerSample(one_cell_curve(storms, 47, .05 * (len(storms) / 47.0)),
                                                "scale_catalog_rate", "with_replacement", experimental=True)
    for m in (2, 7, 13, 36):
        # Identify exact mean-one draws through original year multiplicities.
        result = sampler.run(m, 256, 73, [1.0])
        roots = RainfallNormalizedRoots.create(result, "intensity", 1, RainfallRootAssumptions(
            True, True, True, "Independent complete years and fixed rate multiplier."))
        multiplicities = result.copy_year_multiplicity_rows()
        values = roots.copy_roots()
        matches = 0
        for r in range(result.replicate_count):
            if multiplicities[r, 0] == multiplicities[r, 1]:
                # The exact centered numerator is zero; no tolerance can merge near-zero roots.
                assert values[r] == 0.0, f"m={m}, replicate={r}"
                matches += 1
        assert matches > 0


# -- RainfallRootAssumptionsTests ---------------------------------------------------------------------

def test_declaration_fingerprint_includes_evidence_and_missingness() -> None:
    a = RainfallRootAssumptions(True, True, True, "known iid law")
    b = RainfallRootAssumptions(True, True, True, "known iid law", True)
    assert a.fingerprint != b.fingerprint
    assert not a.missingness_ignorable
    with pytest.raises(ValueError, match="evidence"):
        RainfallRootAssumptions(True, True, True, "")
    # The remaining declarations and guards.
    assert math.isnan(a.smooth_interior_slope_magnitude) and not a.has_smooth_interior_law
    smooth = RainfallRootAssumptions(True, True, True, "known iid law", smooth_interior_slope_magnitude=2.0,
                                     smooth_interior_evidence="declared smooth interior law")
    assert smooth.has_smooth_interior_law and smooth.fingerprint != a.fingerprint
    with pytest.raises(ValueError, match="smooth_interior_evidence"):
        RainfallRootAssumptions(True, True, True, "known iid law", smooth_interior_slope_magnitude=2.0)
    with pytest.raises(ValueError, match=r"^smooth_interior_slope_magnitude\b"):
        RainfallRootAssumptions(True, True, True, "known iid law", smooth_interior_slope_magnitude=-1.0,
                                smooth_interior_evidence="x")


# -- SmallerSampleRainfallVerification ----------------------------------------------------------------

ARITHMETIC_TOLERANCE = 2e-12
"""Bound for floating-point sums, square roots, exponentials and independent percentile evaluation."""


def fields_curve(fields: list[tuple[int, list[float]]], columns: int, rate: float | None, gap: bool = False,
                 boundary: bool = False) -> ExactRainfallFrequencyCurve:
    """Physical fields with an explicitly complete homogeneous observation history (the verification ``Curve``)."""
    grid = Grid(0.0, 0.0, 1.0, 1.0, rows=1, columns=columns, crs="F06-INDEPENDENT-FIELDS")
    exposure = 3.0 if gap else 4.0
    storms = [CatalogStorm(np.array([[field]], dtype=np.float32), 0, 0, 1.0,
                           datetime(2000, 12, 31, 23, 30) if boundary and i == 0
                           else datetime(year, 6, 1) + timedelta(hours=i * 3), 0, 0, 2.0, exposure)
              for i, (year, field) in enumerate(fields)]
    catalog = StormCatalog(grid, storms, exposure, 1.0, 1.0, arrival_rate=rate,
                           arrival_rate_source="record_count" if rate is None else "user_specified")
    basin = CellWeightMask(grid, [0], [1.0], 1.0)
    domain = CellWeightMask(grid, list(range(columns)), [1.0] * columns, float(columns))
    kernels = ResponseKernels(catalog, basin, valid_placements(basin, domain)).prepare()
    years = [CatalogObservationYear(y, "unobserved" if gap and y == 2001 else "complete", "independent-finite-fixture",
                                    "fixed-footprint", "specified complete-year world") for y in range(2000, 2004)]
    return ExactRainfallFrequencyCurve(TranspositionDepthTable.create(kernels), "mm",
                                       CatalogObservationHistory(catalog, years))


def count_curve(counts: list[int]) -> ExactRainfallFrequencyCurve:
    """Specified count-years with every storm above the verification threshold (``CountCurve``)."""
    return fields_curve([(2000 + y, [2.0]) for y, count in enumerate(counts) for _ in range(count)], 1, None)


def fractional_curve() -> ExactRainfallFrequencyCurve:
    """Hand-counted four-placement storms with one empty year and rate factor three (``FractionalCurve``)."""
    return fields_curve([(2001, [0, 0, 2, 2]), (2001, [0, 0, 2, 2]), (2002, [0, 0, 0, 2]), (2003, [0, 0, 2, 2])], 4, 3.0)


def interior_fields_curve(lows: list[float]) -> ExactRainfallFrequencyCurve:
    """One four-placement storm per complete year with a common upper support atom (the verification ``InteriorCurve``)."""
    return fields_curve([(2000 + y, [low, low + 1, low + 2, 100.0]) for y, low in enumerate(lows)], 4, None)


def boundary_count_curve(counts: list[int], qualifying: list[int], rate_factor: float,
                         lower_mark: float = .5) -> ExactRainfallFrequencyCurve:
    """One-cell fields with independently specified total and qualifying counts (``BoundaryCountCurve``)."""
    n = len(counts)
    storms = [scalar_storm(2.0 if j < qualifying[y] else lower_mark, datetime(2000 + y, 6, 1) + timedelta(hours=j * 3),
                           float(n)) for y in range(n) for j in range(counts[y])]
    grid = Grid(0.0, 0.0, 1.0, 1.0, rows=1, columns=1, crs="F06-EXACT-COUNT-BOUNDARY")
    catalog = StormCatalog(grid, storms, float(n), 1.0, 1.0, arrival_rate=rate_factor * sum(counts) / n,
                           arrival_rate_source="user_specified")
    mask = CellWeightMask(grid, [0], [1.0], 1.0)
    kernels = ResponseKernels(catalog, mask, valid_placements(mask, mask)).prepare()
    years = [CatalogObservationYear(y, "complete", "independent-exact-count-boundary", "one-cell",
                                    "Explicit complete synthetic count record.", selection_threshold=0)
             for y in range(2000, 2000 + n)]
    return ExactRainfallFrequencyCurve(TranspositionDepthTable.create(kernels), "mm",
                                       CatalogObservationHistory(catalog, years))


def interior_assumptions() -> RainfallRootAssumptions:
    """A hypothetical smooth interior limiting target, without claiming the fixture proves it."""
    return RainfallRootAssumptions(True, True, True, "Conditional iid finite-variance year law for API algebra only.",
                                   smooth_interior_slope_magnitude=1,
                                   smooth_interior_evidence="Caller asserts unique positive smooth interior limit and "
                                                            "local stochastic regularity; finite atomic data do not "
                                                            "establish it.")


def physical_quantile(lows: list[float]) -> float:
    """A left quantile at p=.5 by physical sorted-atom rank under independent rate-one Poisson annualization."""
    atoms = sorted(value for low in lows for value in (low, low + 1, low + 2, 100.0))
    # P(M<=q)=exp(-(1-F(q))); P(M<=q)=.5 requires F(q)>=1-ln(2).
    rank = math.ceil(len(atoms) * (1 - math.log(2)))
    return atoms[rank - 1]


def physical_draw_quantiles(result: object, lows: list[float]) -> list[float]:
    """Every raw draw quantile from year labels and physical atoms, never the curve."""
    labels = result.copy_sampled_year_rows()
    return [physical_quantile([lows[y - 2000] for y in row.tolist()]) for row in labels]


def enumerate_draws(n: int, m: int, subset: bool) -> Iterator[list[int]]:
    """Ordered replacement draws, or strictly increasing subsets."""
    for code in range(n ** m):
        rest = code
        indices = []
        for _ in range(m):
            indices.append(rest % n)
            rest //= n
        if not subset or all(a < b for a, b in zip(indices, indices[1:])):
            yield indices


def percentile(ordered: list[float], p: float) -> float:
    """An independent type-7 percentile of sorted observations."""
    index = (len(ordered) - 1) * p
    lower = math.floor(index)
    return ordered[lower] + (index - lower) * (ordered[min(lower + 1, len(ordered) - 1)] - ordered[lower])


def assert_unavailable(roots: RainfallNormalizedRoots, count: int) -> None:
    """Failure cannot silently reduce the retained draw denominator."""
    assert not roots.is_available
    assert roots.copy_roots().size == count
    assert roots.copy_estimates().size == count
    assert len(roots.replicate_statuses) == count
    assert np.all(np.isnan(roots.invert()))


def count_roots(result: object) -> list[float]:
    """Roots from physical year counts and labels, independent of the root arrays."""
    m = result.sample_year_count
    return [math.sqrt(m) * (sum(2 * (y - 2000) + 1 for y in row.tolist()) / float(m) - 4)
            for row in result.copy_sampled_year_rows()]


def test_enumerated_mean_laws_match_known_replacement_and_subset_variance() -> None:
    # All retained storms exceed depth 1; year counts are the known sample {1,3,5,7}.
    original = count_curve([1, 3, 5, 7])
    for mode in SAMPLING_MODES:
        sampler = CompleteYearRainfallSmallerSample(original, "record_count", mode, experimental=True)
        for m in (1, 2, 3, 4):
            # Each equally likely ordered draw, or each equally likely unordered subset.
            values = []
            for draw in enumerate_draws(4, m, mode == "without_replacement"):
                actual = sampler.resample([2000 + i for i in draw])
                expected_mean = sum(2 * i + 1 for i in draw) / float(m)
                intensity = actual.arrival_rate * actual.survival(1)
                assert intensity == pytest.approx(expected_mean, abs=ARITHMETIC_TOLERANCE)
                values.append(math.sqrt(m) * (intensity - 4))
            # Analytical conditional variance; no generic finite-population correction is applied.
            expected_variance = 5 if mode == "with_replacement" else (1 - m / 4.0) * 20 / 3
            assert sum(values) / len(values) == pytest.approx(0, abs=ARITHMETIC_TOLERANCE)
            assert sum(v * v for v in values) / len(values) == pytest.approx(expected_variance, abs=ARITHMETIC_TOLERANCE)
            assert len(values) == (4 ** m if mode == "with_replacement" else [0, 4, 6, 4, 1][m])


def test_all_sixteen_rainfall_draws_match_rational_rate_and_placement_tails() -> None:
    # The four years contribute {0,1,1/4,1/2} above depth 1, at fixed k=3.
    original = fractional_curve()
    sampler = CompleteYearRainfallSmallerSample(original, "scale_catalog_rate", "with_replacement", experimental=True)
    counts = [0, 2, 1, 1]
    contributions = [0, 1, .25, .5]
    assert original.arrival_rate * original.survival(1) == pytest.approx(21.0 / 16, abs=ARITHMETIC_TOLERANCE)
    empty = 0
    for indices in enumerate_draws(4, 2, False):
        actual = sampler.resample([i + 2000 for i in indices])
        expected_count = float(sum(counts[i] for i in indices))
        expected_intensity = 1.5 * sum(contributions[i] for i in indices)
        # Rate and exposure use m=2 and the fixed factor is applied once.
        assert actual.storm_count == expected_count
        assert actual.exposure_sum == pytest.approx(expected_count / 2, abs=ARITHMETIC_TOLERANCE)
        assert actual.arrival_rate == pytest.approx(3 * expected_count / 2, abs=ARITHMETIC_TOLERANCE)
        assert actual.arrival_rate * actual.survival(1) == pytest.approx(expected_intensity, abs=ARITHMETIC_TOLERANCE)
        assert actual.annual_exceedance_probability(1) == pytest.approx(1 - math.exp(-expected_intensity),
                                                                        abs=ARITHMETIC_TOLERANCE)
        if actual.is_empty:
            empty += 1
            assert actual.zero_annual_mass == 1
            assert actual.annual_quantile(.01) == 0
    assert empty == 1


def test_seeded_native_roots_match_counted_means_and_signed_inversion() -> None:
    # Full intensity=4 and full AEP=1-exp(-4), independent of implementation summaries.
    sampler = CompleteYearRainfallSmallerSample(count_curve([1, 3, 5, 7]), "record_count", "with_replacement", experimental=True)
    sample = sampler.run(2, 97, 871, [1.0])
    assumptions = RainfallRootAssumptions(True, True, True, "Synthetic independent complete-year mean with positive "
                                                            "finite variance.")
    draws = sample.copy_sampled_year_rows()
    for statistic in ("intensity", "annual_aep"):
        # Expectations come only from sampled year labels and the specified physical year counts.
        actual = RainfallNormalizedRoots.create(sample, statistic, 1, assumptions)
        full = 4.0 if statistic == "intensity" else 1 - math.exp(-4)
        expected_roots = []
        for r in range(97):
            mean = ((2 * (int(draws[r, 0]) - 2000) + 1) + (2 * (int(draws[r, 1]) - 2000) + 1)) / 2.0
            estimate = mean if statistic == "intensity" else 1 - math.exp(-mean)
            expected_roots.append(math.sqrt(2) * (estimate - full))
        # All roots and both reversed signed endpoints are independently pinned.
        assert actual.is_available, actual.status
        np.testing.assert_allclose(actual.copy_roots(), expected_roots, rtol=0, atol=ARITHMETIC_TOLERANCE)
        expected_roots.sort()
        interval = actual.invert(.2)
        assert interval[0] == pytest.approx(full - percentile(expected_roots, .9) / 2, abs=ARITHMETIC_TOLERANCE)
        assert interval[1] == pytest.approx(full - percentile(expected_roots, .1) / 2, abs=ARITHMETIC_TOLERANCE)


def test_candidate_grid_and_ks_match_exact_rational_fixtures() -> None:
    # Rational CDF jump fixtures; duplicated observations cannot be advanced one at a time.
    cases = [([0.0, 0, 1, 1], [0.0, 1, 1, 1], .25), ([0.0, 0, 0, 1], [0.0, 1, 1, 1], .5),
             ([0.0, 0, 1], [0.0, 1, 1, 1], 5.0 / 12), ([0.0, 0], [0.0, 0, 0], 0), ([-2.0, -1], [1.0, 2], 1)]
    for left, right, expected in cases:
        assert two_sample_distance(left, right) == pytest.approx(expected, abs=ARITHMETIC_TOLERANCE)
    assert geometric_candidates(8).tolist() == [8, 6, 5, 4, 3, 2, 1]
    assert fixed_candidates(16).tolist() == [4, 6, 12]
    # Exact powers: 1024=2^10, hence n^(1/2)=32, n^(7/10)=128 and n^(9/10)=512.
    assert fixed_candidates(1024).tolist() == [32, 128, 512]


def test_unavailable_laws_keep_all_draws_and_refuse_intervals() -> None:
    # A positive-variance physical mean, with separately withheld scientific conditions.
    sampler = CompleteYearRainfallSmallerSample(count_curve([1, 3, 5, 7]), "record_count", "with_replacement", experimental=True)
    sample = sampler.run(2, 32, 22, [1.0])
    declarations = [RainfallRootAssumptions(False, True, True, "Dependence unspecified."),
                    RainfallRootAssumptions(True, False, True, "Finite positive variance unspecified."),
                    RainfallRootAssumptions(True, True, False, "Rate multiplier estimated on the same record.")]
    # Withholding any required condition preserves the full denominator.
    for declaration in declarations:
        assert_unavailable(RainfallNormalizedRoots.create(sample, "intensity", 1, declaration), 32)
    declared = RainfallRootAssumptions(True, True, True, "Conditional iid finite variance law.")
    assert_unavailable(RainfallNormalizedRoots.create(sample, "depth", .1, declared), 32)
    subsets = CompleteYearRainfallSmallerSample(sampler.original_curve, "record_count", "without_replacement", experimental=True)
    assert_unavailable(RainfallNormalizedRoots.create(subsets.run(4, 32, 22, [1.0]), "intensity", 1, declared), 32)


def test_failure_states_keep_zeros_gaps_boundary_and_degeneracy_visible() -> None:
    # A sparse physical rainfall measure, including an observed empty year.
    assumptions = RainfallRootAssumptions(True, True, True, "Conditional iid law for finite fixtures.",
                                          smooth_interior_slope_magnitude=1,
                                          smooth_interior_evidence="Hypothetical smooth interior limit, subject to "
                                                                   "support diagnostics.")
    sparse = CompleteYearRainfallSmallerSample(fractional_curve(), "scale_catalog_rate", "with_replacement", experimental=True)
    draws = sparse.run(1, 128, 728, [0.0, 1])
    # Zero and ceiling failures remain in all B rows, even with a declared smooth law.
    zero = RainfallNormalizedRoots.create(draws, "log_depth", .99, assumptions)
    assert_unavailable(zero, 128)
    assert "full-annual-zero-mass" in zero.status
    assert any("zero-log-depth" in s for s in zero.replicate_statuses)
    assert 0 in zero.copy_raw_estimates().tolist()
    assert np.any(np.isnan(zero.copy_estimates()))
    ceiling = RainfallNormalizedRoots.create(draws, "depth", .001, assumptions)
    assert_unavailable(ceiling, 128)
    assert "full-ceiling" in ceiling.status
    assert any("replicate-ceiling" in s for s in ceiling.replicate_statuses)
    endpoint = RainfallNormalizedRoots.create(draws, "depth", 0, assumptions)
    assert_unavailable(endpoint, 128)
    assert "annual-probability-endpoint" in endpoint.status

    constant = CompleteYearRainfallSmallerSample(count_curve([1, 1, 1, 1]), "record_count", "with_replacement", experimental=True)
    degenerate = RainfallNormalizedRoots.create(constant.run(2, 16, 13, [1.0]), "intensity", 1, assumptions)
    assert_unavailable(degenerate, 16)
    assert "observed-year-contributions-degenerate" in degenerate.status
    too_few = RainfallNormalizedRoots.create(sparse.run(1, 1, 13, [1.0]), "intensity", 1, assumptions)
    assert_unavailable(too_few, 1)
    assert "too-few-root-replicates" in too_few.status
    inclusive = RainfallNormalizedRoots.create(sparse.run(1, 16, 13, [0.0], "inclusive"), "annual_aep", 0, assumptions)
    assert_unavailable(inclusive, 16)
    assert "inclusive-annual-zero-is-constant" in inclusive.status

    for boundary in (False, True):
        original = fields_curve([(2000, [2.0]), (2002, [2.0])], 1, None, gap=not boundary, boundary=boundary)
        sampler = CompleteYearRainfallSmallerSample(original, "record_count", "with_replacement", experimental=True)
        result = RainfallNormalizedRoots.create(sampler.run(1, 32, 13, [1.0]), "intensity", 1, assumptions)
        assert_unavailable(result, 32)
        assert (("year-boundary-block-independence-unavailable" if boundary else "gap-missingness-law-unavailable")
                in result.status)


def test_native_selection_matches_independent_rational_cdf_and_largest_minimizer() -> None:
    # Three-replicate empirical laws expose exact rational ties and occasional degenerate candidates.
    sampler = CompleteYearRainfallSmallerSample(count_curve([1, 3, 5, 7]), "record_count", "with_replacement", experimental=True)
    assumptions = RainfallRootAssumptions(True, True, True, "Conditional synthetic iid finite-variance count law.")
    tied_runs = failed_edges = 0
    for seed in range(1, 41):
        # The declared geometric grid; both ECDFs are counted independently at every root value.
        actual = select(sampler, 3, seed, "intensity", 1, assumptions)
        ledger = actual.copy_adjacent_rows()
        expected_distances = []
        for j in range(len(actual.candidates) - 1):
            left, right = actual.candidates[j], actual.candidates[j + 1]
            assert ledger[j, 0] == left.result.sample_year_count
            assert ledger[j, 1] == right.result.sample_year_count
            if not left.is_available or not right.is_available:
                assert math.isnan(ledger[j, 2])
                failed_edges += 1
                continue
            a, b = count_roots(left.result), count_roots(right.result)
            maximum = max(abs(sum(1 for v in a if v <= x) - sum(1 for v in b if v <= x)) for x in a + b)
            assert ledger[j, 2] == maximum / 3.0
            expected_distances.append((left.result.sample_year_count, maximum))
        # Integer numerators determine all exact ties before selecting the largest m.
        smallest = min((numerator for _, numerator in expected_distances), default=None)
        minima = [size for size, numerator in expected_distances if numerator == smallest]
        assert list(actual.minimizing_sample_year_counts) == minima
        assert actual.selected_sample_year_count == (max(minima) if minima else 0)
        if len(minima) > 1:
            tied_runs += 1
    assert tied_runs > 0, "The bounded fixed-seed panel must exercise minimizer ties."
    assert failed_edges > 0, "The bounded fixed-seed panel must retain unavailable original edges."


def test_declared_interior_depth_roots_match_atom_quantiles_and_log_inversion() -> None:
    # p=.5 and lambda=1 imply event CDF 1-ln(2); rank 5 of 16 is depth 6. The smooth law is a hypothetical caller
    # assertion, not established by this atomic fixture.
    lows = [1.0, 5, 9, 13]
    sampler = CompleteYearRainfallSmallerSample(interior_fields_curve(lows), "record_count", "with_replacement", experimental=True)
    assumptions = interior_assumptions()
    full_quantile = 6.0
    assert physical_quantile(lows) == full_quantile
    # Every ordered m=2 draw before the seeded root container.
    for indices in enumerate_draws(4, 2, False):
        expected = physical_quantile([lows[i] for i in indices])
        draw = sampler.resample([2000 + i for i in indices])
        assert draw.annual_quantile(.5) == expected
        assert 0 < expected < 100
    result = sampler.run(2, 256, 73, [])
    for statistic in ("depth", "log_depth"):
        actual = RainfallNormalizedRoots.create(result, statistic, .5, assumptions)
        raw = physical_draw_quantiles(result, lows)
        log = statistic == "log_depth"
        transformed_full = math.log(full_quantile) if log else full_quantile
        estimates = [math.log(q) if log else q for q in raw]
        expected_roots = [math.sqrt(2) * (q - transformed_full) for q in estimates]
        # Raw depth, transformed estimate, normalized root and both signed limits are independent pins.
        assert actual.is_available, actual.status
        assert actual.raw_full_estimate == full_quantile
        assert actual.full_estimate == pytest.approx(transformed_full, abs=ARITHMETIC_TOLERANCE)
        assert actual.copy_raw_estimates().tolist() == raw
        np.testing.assert_allclose(actual.copy_estimates(), estimates, rtol=0, atol=ARITHMETIC_TOLERANCE)
        np.testing.assert_allclose(actual.copy_roots(), expected_roots, rtol=0, atol=ARITHMETIC_TOLERANCE)
        assert all(status == "finite" for status in actual.replicate_statuses)
        expected_roots.sort()
        low = transformed_full - percentile(expected_roots, .975) / 2
        high = transformed_full - percentile(expected_roots, .025) / 2
        # Reversing the quantiles gives the lower endpoint from the upper root quantile.
        expected_limits = [math.exp(low), math.exp(high)] if log else [low, high]
        np.testing.assert_allclose(actual.invert(), expected_limits, rtol=0, atol=ARITHMETIC_TOLERANCE)
        assert actual.interval_status() == "conditional-raw-interval-unqualified"


def test_conditional_root_availability_remains_distinct_from_raw_interval_status() -> None:
    # The first fixture has a large high draw; the second has low log draws far below the full quantile.
    cases = [([1.0, 2, 3, 90], "depth", 3.0, "raw-limits-outside-statistic-domain"),
             ([1.0, 75, 80, 85], "log_depth", 76.0, "raw-upper-limit-beyond-finite-catalog-support")]
    for lows, statistic, full_value, status in cases:
        sampler = CompleteYearRainfallSmallerSample(interior_fields_curve(lows), "record_count", "with_replacement", experimental=True)
        result = sampler.run(2, 256, 73, [])
        # Expected limits directly from physical atoms and order statistics.
        assert physical_quantile(lows) == full_value
        log = statistic == "log_depth"
        full = math.log(full_value) if log else full_value
        expected_roots = sorted(math.sqrt(2) * ((math.log(q) if log else q) - full)
                                for q in physical_draw_quantiles(result, lows))
        low = full - percentile(expected_roots, .975) / 2
        high = full - percentile(expected_roots, .025) / 2
        if log:
            low, high = math.exp(low), math.exp(high)
        actual = RainfallNormalizedRoots.create(result, statistic, .5, interior_assumptions())
        # The raw limit is kept and its failure reported separately from root availability.
        assert actual.is_available, actual.status
        assert actual.invert()[0] == pytest.approx(low, abs=ARITHMETIC_TOLERANCE)
        assert actual.invert()[1] == pytest.approx(high, abs=1e-10)
        assert (high > 100 if log else low < 0), "The fixture must exercise its declared status."
        assert actual.interval_status() == status
        assert actual.is_available


def test_integer_count_boundary_inversion_preserves_exact_zero_for_three_and_thirteen() -> None:
    # Scalar one-placement marks give intensity (1/20)*C/47 exactly in real arithmetic. The first year-count
    # pattern is retained from the independent frozen f1 parity input.
    source_counts = [12, 5, 12, 16, 8, 3, 11, 10, 7, 8, 8, 8, 11, 7, 8, 11, 9, 11, 9, 9, 14, 9, 9, 8,
                     5, 11, 9, 14, 11, 9, 9, 8, 5, 14, 10, 10, 10, 9, 7, 11, 11, 9, 12, 16, 5, 9, 12]
    three = [1 if y in (25, 30, 35) else 0 for y in range(47)]
    thirteen = [13 if y == 0 else 0 for y in range(47)]
    cases = [(source_counts, three, .05, 3), ([23 if y == 0 else 10 for y in range(47)], thirteen, .4, 13)]
    for counts, qualifying, alpha, full_count in cases:
        sampler = CompleteYearRainfallSmallerSample(boundary_count_curve(counts, qualifying, .05),
                                                    "scale_catalog_rate", "with_replacement", experimental=True)
        sample = sampler.run(47, 1000, 537191, [1.0])
        assumptions = RainfallRootAssumptions(True, True, True, "Known synthetic scalar complete-year counts; fixed "
                                                                "1/20 factor and nonzero finite year variance.")
        draws = sample.copy_sampled_year_rows()
        draw_counts = [sum(qualifying[y - 2000] for y in row.tolist()) for row in draws]
        # The count order statistics come from physical year labels, never estimates or roots.
        upper_count = percentile(sorted(float(c) for c in draw_counts), 1 - alpha / 2)
        assert upper_count == 2 * full_count, \
            "The fixture must put the upper type-7 count quantile exactly at twice the full count."
        # At m=n, L=(1/20)*(2*C-Q)/47; 2*C-Q is the integer zero for both fixtures.
        assert (2 * full_count - upper_count) / 940.0 == 0
        roots = RainfallNormalizedRoots.create(sample, "intensity", 1, assumptions)
        # Mathematical equality is preserved through the operator and inversion, with the strict status gate.
        assert roots.is_available, roots.status
        assert roots.raw_full_estimate == pytest.approx(full_count / 940.0, abs=ARITHMETIC_TOLERANCE)
        assert roots.invert(alpha)[0] == 0
        assert roots.interval_status(alpha) == "conditional-raw-interval-unqualified"
        estimates = roots.copy_raw_estimates().tolist()
        for count in set(draw_counts):
            assert len({estimates[i] for i, c in enumerate(draw_counts) if c == count}) == 1, \
                "The same qualifying count cannot split into different intensity atoms."


def test_finite_atom_inverse_uses_same_tail_and_full_root_center() -> None:
    # Five one-placement storms {1,1,1,1,2}; all other years are explicitly empty.
    for n in (17, 53):
        counts = [1 if y < 5 else 0 for y in range(n)]
        qualifying = [1 if y == 4 else 0 for y in range(n)]
        sampler = CompleteYearRainfallSmallerSample(boundary_count_curve(counts, qualifying, .0005, lower_mark=1.0),
                                                    "scale_catalog_rate", "with_replacement", experimental=True)
        full_draw = sampler.resample(list(range(2000, 2000 + n)))
        # The Poisson tail at depth one has exactly one qualifying storm out of n years.
        intensity = sampler.rate_scale / n
        independent_tail = intensity - intensity ** 2 / 2 + intensity ** 3 / 6 - math.pow(intensity, 4) / 24
        requested = full_draw.annual_exceedance_probability(1)
        assert requested == pytest.approx(independent_tail, abs=2e-20)
        # A left inverse at equality, without a next-atom or ceiling shift.
        assert full_draw.annual_quantile(requested) == 1
        assert full_draw.quantiles([requested])[0] == 1
        result = sampler.run(n, 8, 31219, [])
        for statistic in ("depth", "log_depth"):
            roots = RainfallNormalizedRoots.create(result, statistic, requested, interior_assumptions())
            assert roots.raw_full_estimate == 1
            assert roots.full_estimate == (0 if statistic == "log_depth" else 1)
