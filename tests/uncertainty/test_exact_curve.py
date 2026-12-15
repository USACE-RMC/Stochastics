"""``ExactRainfallFrequencyCurve``: exact atoms, annualization, quantiles, contributions and the functional surface.

Covers the module's behaviour (strict and
inclusive tails at tied atoms, the operative rate applied once, generalized annual and event quantiles without
interpolation, the annual zero atom, the top-hat catalog rate before placement thinning, unnormalized storm and
complete-year contributions, clipping and rate rebinding, partial-year refusal, zero-weight atoms kept in the
support) and the verification of the exact curve
(an independent Poisson count mixture, the Duwamish tail counts) on the pure objects. The functional surface
(``prepare_exact_rainfall_curve``, ``evaluate_rainfall_curve``, ``rainfall_quantiles``, ``rainfall_contributions``,
``iter_rainfall_support``) is checked on the same worlds, and ``sort_with_items`` against the replayed introsort ``transposition.assembler.sort_pairs``.
"""

from __future__ import annotations

import json
import math
from datetime import datetime

import numpy as np
import pytest
from transposition.test_depth_table import make_kernels

from stochastics.catalog.catalog import StormCatalog
from stochastics.catalog.observation import (
    CatalogObservationHistory,
    CatalogObservationYear,
    make_observation_history,
    observation_history_metadata,
)
from stochastics.catalog.storm import CatalogStorm
from stochastics.geometry import CellWeightMask, Grid, valid_placements
from stochastics.transposition.assembler import sort_pairs
from stochastics.transposition.depth_table import TranspositionDepthTable
from stochastics.transposition.kernels import ResponseKernels
from stochastics.uncertainty import exact_curve
from stochastics.uncertainty.exact_curve import (
    METHOD_VERSION,
    ExactRainfallFrequencyCurve,
    ExactRainfallMeasure,
    evaluate_rainfall_curve,
    iter_rainfall_support,
    prepare_exact_rainfall_curve,
    rainfall_contributions,
    rainfall_quantiles,
    sort_with_items,
)


def down(value: float) -> float:
    """``double.BitDecrement``."""
    return math.nextafter(value, -math.inf)


def year(value: int, coverage: str = "complete", evidence: str = "audited") -> CatalogObservationYear:
    """One explicit calendar-year declaration (``CatalogObservationHistoryTests.Year``)."""
    return CatalogObservationYear(value, coverage, "archive-v1", "mask-v1", evidence)


def make_curve() -> ExactRainfallFrequencyCurve:
    """The two-storm peak-duration measure with an explicit empty complete year and a gap (``MakeCurve``)."""
    table = TranspositionDepthTable.create(make_kernels(), 1.5)
    history = CatalogObservationHistory(table.catalog, [year(2000), year(2001), year(2002, "unobserved"), year(2003)])
    return ExactRainfallFrequencyCurve(table, "mm", history)


# -- ExactRainfallFrequencyCurveTests -----------------------------------------------------------------

def test_exact_tails_and_annualization_respect_atoms_and_exposure() -> None:
    curve = make_curve()
    assert curve.support_depths.tolist() == [2.0, 6.0, 14.0]
    assert curve.survival(6) == pytest.approx(1.0 / 3, abs=1e-15)
    assert curve.survival(6, "inclusive") == pytest.approx(2.0 / 3, abs=1e-15)
    assert curve.annual_exceedance_probability(6) == pytest.approx(0.486582880967408, abs=1e-15)
    assert curve.annual_exceedance_probability(6, "inclusive") == pytest.approx(0.7364028618842733, abs=1e-15)
    assert curve.annual_exceedance_probability(14) == 0
    assert curve.survival(15) == 0
    assert curve.survival(0) == 1
    rows = curve.copy_depth_rows([6.0], "strict")
    assert rows.tolist() == [[6.0, curve.survival(6), 2 * curve.survival(6), curve.annual_exceedance_probability(6)]]
    assert curve.maximum_depth == 14
    # The read-only support and identity surface.
    with pytest.raises(ValueError):
        curve.support_depths[0] = 0.0
    assert curve.METHOD_VERSION == METHOD_VERSION == "sst-exact-rainfall-v1"
    assert curve.qualification_status == "conditional-finite-catalog"
    assert curve.arrival_rate == 2.0 and curve.depth_units == "mm"
    assert isinstance(curve.measure, ExactRainfallMeasure) and curve.measure.rate == 2.0


def test_quantiles_handle_atom_boundaries_and_rare_probabilities() -> None:
    curve = make_curve()
    boundary = curve.annual_exceedance_probability(6)
    assert curve.annual_quantile(boundary) == 6
    assert curve.annual_quantile(down(boundary)) == 14
    assert curve.annual_quantile(1e-18) == 14
    assert curve.annual_quantile(0) == 14
    assert curve.annual_quantile(0.8) == 2
    assert curve.annual_quantile(0.9) == 0
    assert curve.annual_quantile(1) == 0
    assert curve.quantiles([1e-18, boundary, 1.0]).tolist() == [14.0, 6.0, 0.0]
    with pytest.raises(ValueError, match=r"^aep\b"):
        curve.annual_quantile(float("nan"))
    with pytest.raises(ValueError, match=r"^depth\b"):
        curve.survival(-1)
    with pytest.raises(ValueError, match=r"^convention\b"):
        curve.survival(6, "sideways")


def test_event_quantile_inverts_strict_survival_on_atoms() -> None:
    # Atoms 2, 6 and 14 of mass one third each, at two storms per year.
    curve = make_curve()
    boundary = curve.survival(6)
    assert curve.event_quantile(1) == 0
    assert curve.event_quantile(0.7) == 2
    assert curve.event_quantile(0.5) == 6
    assert curve.event_quantile(boundary) == 6
    assert curve.event_quantile(down(boundary)) == 14
    assert curve.event_quantile(0) == 14
    assert curve.annual_quantile(0.3) == curve.event_quantile(-math.log(1 - 0.3) / curve.arrival_rate)
    for bad in (-0.1, 1.1, float("nan")):
        with pytest.raises(ValueError, match=r"^survival\b"):
            curve.event_quantile(bad)


def _two_cell_world(rate: float = 2.0) -> tuple[StormCatalog, CellWeightMask, object]:
    """One storm with a dry and a 10 mm placement (``Test_AnnualZeroAtom``)."""
    grid = Grid(0.0, 0.0, 1.0, 1.0, rows=1, columns=2, crs="TEST")
    storm = CatalogStorm(np.array([[[0, 10]]], dtype=np.float32), 0, 0, 1.0, datetime(2000, 1, 1), 0, 1, 10.0, 1.0)
    catalog = StormCatalog(grid, [storm], 1.0, 1.0, 1.0, arrival_rate=rate, arrival_rate_source="user_specified")
    basin = CellWeightMask(grid, [0], [1.0], 1.0)
    domain = CellWeightMask(grid, [0, 1], [1.0, 1.0], 2.0)
    return catalog, basin, valid_placements(basin, domain)


def test_annual_zero_atom_does_not_double_thin_dry_placements() -> None:
    catalog, basin, region = _two_cell_world()
    table = TranspositionDepthTable.create(ResponseKernels(catalog, basin, region).prepare())
    curve = ExactRainfallFrequencyCurve(table, "mm")
    assert curve.zero_annual_mass == pytest.approx(0.36787944117144233, abs=1e-15)
    assert curve.annual_exceedance_probability(0) == pytest.approx(0.6321205588285577, abs=1e-15)
    assert curve.annual_exceedance_probability(0, "inclusive") == 1
    assert curve.annual_quantile(0.7) == 0
    assert curve.annual_quantile(0.5) == 10
    tiny = ExactRainfallFrequencyCurve(table.rebind(ResponseKernels(
        catalog.with_arrival_rate(1e-18, "calibrated"), basin, region).prepare()), "mm")
    assert tiny.annual_exceedance_probability(0) == pytest.approx(5e-19, abs=1e-32)
    assert tiny.annual_quantile(1e-19) == 10


def test_top_hat_catalog_rate_is_the_rate_before_placement_thinning() -> None:
    # 20 placements with one wet (hit fraction 0.05) and six storms in three years (2 storms per year).
    tiles = 20
    hit_fraction = 1.0 / tiles
    storm_depths = [1.0, 2, 3, 4, 5, 6]
    grid = Grid(0.0, 0.0, 1.0, 1.0, rows=1, columns=tiles, crs="TEST")
    storms = []
    for i, depth in enumerate(storm_depths):
        block = np.zeros((1, 1, tiles), dtype=np.float32)
        block[0, 0, tiles - 1] = depth
        storms.append(CatalogStorm(block, 0, 0, 1.0, datetime(2000 + i // 2, 1 + 6 * (i % 2), 1), 0, tiles - 1,
                                   depth, 3.0))
    catalog = StormCatalog(grid, storms, 3.0, 1.0, 1.0)
    basin = CellWeightMask(grid, [0], [1.0], 1.0)
    domain = CellWeightMask(grid, list(range(tiles)), [1.0] * tiles, float(tiles))
    region = valid_placements(basin, domain)
    table = TranspositionDepthTable.create(ResponseKernels(catalog, basin, region).prepare())
    curve = ExactRainfallFrequencyCurve(table, "mm")
    basin_hit_rate = curve.arrival_rate * hit_fraction
    thinned_twice = ExactRainfallFrequencyCurve(table.rebind(ResponseKernels(
        catalog.with_arrival_rate(basin_hit_rate, "user_specified"), basin, region).prepare()), "mm")
    assert curve.arrival_rate == pytest.approx(2, abs=1e-15)
    assert curve.zero_annual_mass == pytest.approx(math.exp(-basin_hit_rate), abs=1e-15)
    for depth in (0.0, 2.5, 5.5):
        hit_survival = sum(1 for d in storm_depths if d > depth) / len(storm_depths)
        assert curve.survival(depth) == pytest.approx(hit_fraction * hit_survival, abs=1e-15)
        assert curve.annual_exceedance_probability(depth) == pytest.approx(
            -(math.exp(-basin_hit_rate * hit_survival) - 1), abs=1e-15)
        assert thinned_twice.annual_exceedance_probability(depth) == pytest.approx(
            -(math.exp(-basin_hit_rate * hit_fraction * hit_survival) - 1), abs=1e-15)
        assert thinned_twice.annual_exceedance_probability(depth) < 0.06 * curve.annual_exceedance_probability(depth)


def test_contributions_aggregate_years_without_fabricating_gap_zeros() -> None:
    curve = make_curve()
    depths = [2.0, 6, 14]
    # Rows: storm index, original year, a_i, then a_i u_i(q).
    assert curve.copy_storm_contribution_rows(depths).tolist() == [[0.0, 2000, .1, .05, .05, 0],
                                                                   [1, 2001, .05, .05, 0, 0]]
    # Rows: complete year, storm count, sum(a_i), then sum(a_i u_i(q)).
    assert curve.copy_year_contribution_rows(depths).tolist() == [[2000.0, 1, .1, .05, .05, 0],
                                                                  [2001, 1, .05, .05, 0, 0],
                                                                  [2003, 0, 0, 0, 0, 0]]
    assert curve.copy_storm_contribution_rows([6.0], "inclusive")[1, 3] == .05
    no_history = ExactRainfallFrequencyCurve(curve.depth_table, "mm")
    with pytest.raises(RuntimeError, match="Explicit observation history"):
        no_history.copy_year_contribution_rows(depths)
    assert curve.fingerprint != no_history.fingerprint
    assert curve.fingerprint != ExactRainfallFrequencyCurve(curve.depth_table, "in", curve.history).fingerprint
    assert curve.fingerprint == ExactRainfallFrequencyCurve(curve.depth_table, "mm", curve.history).fingerprint
    with pytest.raises(ValueError, match="Depth must be finite and nonnegative"):
        curve.copy_storm_contribution_rows([-1.0])


def test_clipping_and_rate_rebinding_preserve_correct_tail_intensity() -> None:
    kernels = make_kernels()
    table = TranspositionDepthTable.create(kernels)
    full = ExactRainfallFrequencyCurve(table, "mm")
    clipped_catalog = kernels.catalog.truncate_to_top(1)
    clipped = ExactRainfallFrequencyCurve(TranspositionDepthTable.create(ResponseKernels(
        clipped_catalog, kernels.watershed, kernels.placement_region).prepare()), "mm")
    for depth in (8.0, 10, 17, 18, 19):
        assert clipped.annual_exceedance_probability(depth) == pytest.approx(full.annual_exceedance_probability(depth),
                                                                             abs=1e-15)
    rebound = table.rebind(ResponseKernels(kernels.catalog.with_arrival_rate(4.0, "calibrated"), kernels.watershed,
                                           kernels.placement_region).prepare())
    rated = ExactRainfallFrequencyCurve(rebound, "mm")
    assert rebound.depths is table.depths
    assert full.fingerprint != rated.fingerprint
    assert full.survival(10) == rated.survival(10)
    assert rated.annual_exceedance_probability(10) == pytest.approx(
        1 - (1 - full.annual_exceedance_probability(10)) ** 2, abs=1e-15)


def test_year_contributions_refuse_partial_storm_support() -> None:
    table = TranspositionDepthTable.create(make_kernels())
    history = CatalogObservationHistory(table.catalog, [
        year(2000), CatalogObservationYear(2001, "partial", "A", "M", "missing later months", datetime(2001, 1, 1),
                                           datetime(2001, 6, 1))])
    curve = ExactRainfallFrequencyCurve(table, "mm", history)
    with pytest.raises(RuntimeError, match="partial-year support"):
        curve.copy_year_contribution_rows([2.0])
    assert curve.copy_storm_contribution_rows([2.0]).size == 8


def test_base_support_retains_legacy_zero_weight_atoms() -> None:
    grid = Grid(0.0, 0.0, 1.0, 1.0, rows=1, columns=1, crs="TEST")
    storms = [CatalogStorm(np.array([[[2]]], dtype=np.float32), 0, 0, 1.0, datetime(2000, 1, 1), 0, 0, 2.0, 1e-300),
              CatalogStorm(np.array([[[10]]], dtype=np.float32), 0, 0, 1.0, datetime(2001, 1, 1), 0, 0, 10.0, 1e300)]
    catalog = StormCatalog(grid, storms, 2.0, 1.0, 1.0, arrival_rate=1.0, arrival_rate_source="calibrated")
    mask = CellWeightMask(grid, [0], [1.0], 1.0)
    table = TranspositionDepthTable.create(ResponseKernels(catalog, mask, valid_placements(mask, mask)).prepare())
    curve = ExactRainfallFrequencyCurve(table, "mm")
    assert table.nominal_probabilities[1] == 0
    assert curve.support_depths.tolist() == [2.0, 10.0]
    assert curve.maximum_depth == 10
    assert curve.copy_support_rows(1, 1)[0, 1] == 0


@pytest.mark.parametrize("size", [1, 2, 17, exact_curve._NET_RUNNING_SUM_MINIMUM - 1,
                                  exact_curve._NET_RUNNING_SUM_MINIMUM, 5000])
def test_measure_tails_are_the_python_kahan_loop_on_both_running_sum_paths(size: int) -> None:
    """Below the crossing length the tails are summed in Python, above it by RMC.Numerics; both bit for bit the loop."""
    rng = np.random.default_rng(size)
    depths = np.sort(np.round(rng.gamma(2.0, 3.0, size), 1))  # one decimal: many tied atoms
    weights = rng.random(size) * 10.0 ** rng.integers(-12, 0, size)
    weights /= weights.sum()
    measure = ExactRainfallMeasure(depths, weights, 2.0)
    depth_list, weight_list = depths.tolist(), weights.tolist()
    strict, inclusive = [], []
    tail = correction = 0.0
    pair = size - 1
    while pair >= 0:
        depth = depth_list[pair]
        strict.append(min(max(tail, 0.0), 1.0))
        while pair >= 0 and depth_list[pair] == depth:
            tail, correction = exact_curve.add_compensated(tail, correction, weight_list[pair])
            pair -= 1
        inclusive.append(min(max(tail, 0.0), 1.0))
    assert np.array(measure._strict).tobytes() == np.array(strict[::-1]).tobytes()
    assert np.array(measure._inclusive).tobytes() == np.array(inclusive[::-1]).tobytes()


def test_curve_guards() -> None:
    curve = make_curve()
    with pytest.raises(TypeError):
        ExactRainfallFrequencyCurve(None, "mm")
    with pytest.raises(TypeError):
        ExactRainfallFrequencyCurve(curve.depth_table, None)
    with pytest.raises(ValueError, match="depth_units"):
        ExactRainfallFrequencyCurve(curve.depth_table, "  ")
    other = TranspositionDepthTable.create(ResponseKernels(*_two_cell_world()).prepare())
    with pytest.raises(ValueError, match="different physical catalog"):
        ExactRainfallFrequencyCurve(other, "mm", curve.history)
    with pytest.raises(ValueError, match=r"^start\b"):
        curve.copy_support_rows(2, 2)
    assert curve.copy_support_rows(3, 0).shape == (0, 4)


# -- ExactRainfallFrequencyCurveVerification ----------------------------------------------------------

def atom_curve(depths: list[float], masses: list[float], rate: float) -> ExactRainfallFrequencyCurve:
    """One-placement atoms whose reciprocal exposures specify unnormalized occurrence masses (``AtomCurve``)."""
    grid = Grid(0.0, 0.0, 1.0, 1.0, rows=1, columns=1, crs="TEST")
    values = np.asarray(depths, dtype=np.float32)
    storms = [CatalogStorm(np.array([[[d]]], dtype=np.float32), 0, 0, 1.0, datetime(2000 + i, 1, 1), 0, 0, float(d),
                           1 / masses[i]) for i, d in enumerate(values)]
    catalog = StormCatalog(grid, storms, 45.0, 1.0, 1.0, arrival_rate=rate, arrival_rate_source="calibrated")
    mask = CellWeightMask(grid, [0], [1.0], 1.0)
    return ExactRainfallFrequencyCurve(TranspositionDepthTable.create(
        ResponseKernels(catalog, mask, valid_placements(mask, mask)).prepare()), "in")


def test_annual_atoms_match_independent_count_mixture() -> None:
    # Event masses at depths 0, 2 and 8 are 1/4, 1/4 and 1/2; N ~ Poisson(2).
    curve = atom_curve([0, 2, 8], [.25, .25, .5], 2.0)
    thresholds = [0, 1, 2, 7, 8, 9]
    event_cdfs = [.25, .25, .5, .5, 1, 1]
    for q, threshold in enumerate(thresholds):
        count_mass = math.exp(-2)
        cdf = count_mass
        for n in range(1, 61):
            count_mass *= 2.0 / n
            cdf += count_mass * math.pow(event_cdfs[q], n)
        assert curve.annual_exceedance_probability(threshold) == pytest.approx(1 - cdf, abs=2e-15)
    assert curve.zero_annual_mass == pytest.approx(math.exp(-1.5), abs=1e-15)
    assert curve.annual_quantile(.9) == 0
    assert curve.annual_quantile(.7) == 2
    assert curve.annual_quantile(.6) == 8


def test_duwamish_counts_reproduce_exact_rainfall_and_rate_scaling() -> None:
    counts = [4741698 - 77718, 77718 - 72050, 72050 - 35571, 35571 - 34804, 34804]
    masses = [n / 4741698.0 for n in counts]
    tails = [77718, 72050, 35571, 34804]
    thresholds = [5.623649823726919, 5.729912418876124, 6.7107556135291455, 6.742044292828803]
    for rate in (10.0, 13.82957268030836, 14.519833953381514):
        curve = atom_curve([5, 5.68, 6, 6.72, 7], masses, rate)
        for i, threshold in enumerate(thresholds):
            tail = tails[i] / 4741698.0
            assert curve.survival(threshold, "inclusive") == pytest.approx(tail, abs=1e-15)
            assert curve.annual_exceedance_probability(threshold) == pytest.approx(1 - math.exp(-rate * tail),
                                                                                   abs=1e-15)


# -- the functional surface ---------------------------------------------------------------------------

def history_records() -> list[dict]:
    """Declare archive validity explicitly, including a missing year (the parity tests' records)."""
    return [dict(year=y, coverage="unobserved" if y == 2002 else "complete", source_identity="archive-v1",
                 spatial_support_fingerprint="mask-v1", validity_evidence="hour-cell audit", selection_threshold=1.0)
            for y in range(2000, 2004)]


def test_curve_bulk_surface_and_zero_years() -> None:
    kernels = make_kernels()
    catalog = kernels.catalog
    history = make_observation_history(catalog, history_records(), candidate_archive_fingerprint="candidates-v1", start_month=1)
    curve = prepare_exact_rainfall_curve(kernels, depth_units="mm", critical_duration_hours=1.5, history=history)
    assert curve.depth_table.critical_duration_hours == 1.5 and curve.history is history
    result = evaluate_rainfall_curve(curve, [2.0, 6.0, 14.0])
    np.testing.assert_allclose(result["event_survival"], [2 / 3, 1 / 3, 0], rtol=0, atol=1e-15)
    np.testing.assert_allclose(result["annual_exceedance"], [0.7364028618842733, 0.486582880967408, 0], rtol=0,
                               atol=1e-15)
    np.testing.assert_array_equal(result["depth"], [2.0, 6.0, 14.0])
    np.testing.assert_array_equal(result["exceedance_intensity"], 2.0 * result["event_survival"])
    assert result["convention"] == "strict"
    metadata = result["metadata"]
    assert metadata["metric_fingerprint"] == curve.depth_table.metric_fingerprint
    assert metadata["context_fingerprint"] == curve.depth_table.context_fingerprint
    assert metadata["qualification_status"] == "conditional-finite-catalog"
    assert metadata["maximum_depth"] == 14.0
    assert metadata["arrival_rate_source"] == "UserSpecified"
    assert metadata["catalog_record_years"] == 40.0
    assert metadata["exposure_sum"] == pytest.approx(0.15)
    assert metadata["catalog_fingerprint"] == catalog.content_fingerprint
    assert metadata["method_version"] == "sst-exact-rainfall-v1" and metadata["fingerprint"] == curve.fingerprint
    assert metadata["depth_units"] == "mm" and metadata["metric"] == "peak-duration"
    assert metadata["critical_duration_hours"] == 1.5 and metadata["arrival_rate"] == 2.0
    assert metadata["hit_convention"] == "full-placement" and metadata["support_count"] == 3
    assert metadata["zero_annual_mass"] == curve.zero_annual_mass
    assert metadata["observation_history"] == observation_history_metadata(history)
    assert json.loads(json.dumps(metadata)) == metadata
    annual = rainfall_quantiles(curve, [1e-18, curve.annual_exceedance_probability(6), 0.9])
    np.testing.assert_array_equal(annual["depth"], [14.0, 6.0, 0.0])
    np.testing.assert_array_equal(annual["aep"], [1e-18, curve.annual_exceedance_probability(6), 0.9])
    years = rainfall_contributions(curve, [2.0, 6.0, 14.0], by="year")
    np.testing.assert_array_equal(years["unit"], [2000, 2001, 2003])
    np.testing.assert_array_equal(years["storm_count"], [1, 1, 0])
    np.testing.assert_allclose(years["exposure_mass"], [0.1, 0.05, 0])
    np.testing.assert_allclose(years["tail_numerator"], [[0.05, 0.05, 0], [0.05, 0, 0], [0, 0, 0]])
    assert years["by"] == "year" and "year" not in years
    storms = rainfall_contributions(curve, [6.0], convention="inclusive")
    np.testing.assert_allclose(storms["tail_numerator"], [[0.05], [0.05]])
    np.testing.assert_array_equal(storms["year"], [2000, 2001])
    np.testing.assert_array_equal(storms["unit"], [0, 1])
    assert storms["by"] == "storm" and storms["convention"] == "inclusive" and "storm_count" not in storms
    pieces = list(iter_rainfall_support(curve, chunk_size=2))
    assert [p["depth"].size for p in pieces] == [2, 1]
    np.testing.assert_array_equal(np.concatenate([p["depth"] for p in pieces]), [2.0, 6.0, 14.0])
    assert pieces[0]["annual_exceedance"][1] == curve.annual_exceedance_probability(6)
    inclusive = list(iter_rainfall_support(curve, convention="inclusive"))
    assert len(inclusive) == 1
    np.testing.assert_array_equal(inclusive[0]["event_survival"], [1.0, curve.survival(6, "inclusive"),
                                                                   curve.survival(14, "inclusive")])
    # The whole-block metric, and the rebinding of a reused table after a rate edit.
    whole = prepare_exact_rainfall_curve(kernels, depth_units="mm")
    whole_metadata = evaluate_rainfall_curve(whole, [0.0])["metadata"]
    assert whole_metadata["metric"] == "whole-block" and whole_metadata["critical_duration_hours"] is None
    assert whole_metadata["observation_history"] is None
    rated_kernels = ResponseKernels(catalog.with_arrival_rate(4.0, "calibrated"), kernels.watershed,
                                    kernels.placement_region).prepare()
    rated = prepare_exact_rainfall_curve(rated_kernels, depth_units="mm", critical_duration_hours=1.5,
                                         depth_table=curve.depth_table, history=history)
    assert rated.depth_table.depths is curve.depth_table.depths and rated.arrival_rate == 4.0
    assert evaluate_rainfall_curve(rated, [6.0])["metadata"]["arrival_rate_source"] == "Calibrated"
    assert rated.survival(6) == curve.survival(6) and rated.fingerprint != curve.fingerprint


def test_partial_dates_and_query_guards() -> None:
    kernels = make_kernels()
    records = history_records()
    records[1].update(coverage="partial", observed_start=datetime(2001, 1, 1),
                      observed_end_exclusive=datetime(2001, 6, 1, 0, 0, 0, 123456))
    history = make_observation_history(kernels.catalog, records, start_month=1)
    curve = prepare_exact_rainfall_curve(kernels, depth_units="mm", history=history)
    with pytest.raises(RuntimeError, match="partial-year"):
        rainfall_contributions(curve, [2.0], by="year")
    assert rainfall_contributions(curve, [2.0])["tail_numerator"].shape == (2, 1)
    with pytest.raises(ValueError, match="convention"):
        evaluate_rainfall_curve(curve, [2.0], convention="anything")
    with pytest.raises(ValueError, match="convention"):
        rainfall_contributions(curve, [2.0], convention="anything")
    with pytest.raises(ValueError, match="one-dimensional"):
        evaluate_rainfall_curve(curve, [[2.0]])
    with pytest.raises(ValueError, match="one-dimensional"):
        rainfall_quantiles(curve, 0.5)
    with pytest.raises(ValueError, match="by must be storm or year"):
        rainfall_contributions(curve, [2.0], by="basin")
    with pytest.raises(ValueError, match="positive integer"):
        list(iter_rainfall_support(curve, chunk_size=0))
    with pytest.raises(ValueError, match="positive integer"):
        list(iter_rainfall_support(curve, chunk_size=True))
    with pytest.raises(ValueError, match="duration"):
        prepare_exact_rainfall_curve(kernels, depth_units="mm", critical_duration_hours=1.5,
                                     depth_table=curve.depth_table)
    with pytest.raises(ValueError, match=r"^depth\b"):
        evaluate_rainfall_curve(curve, [-1.0])
    with pytest.raises(ValueError, match=r"^aep\b"):
        rainfall_quantiles(curve, [1.5])


# -- sort_with_items ----------------------------------------------------------------------------------

@pytest.mark.parametrize("size", [0, 1, 2, 5, 16, 17, 40, 257, 1000])
def test_sort_with_items_matches_the_replayed_introsort(size: int) -> None:
    rng = np.random.default_rng(20261016 + size)
    keys = rng.integers(0, max(1, size // 4), size=size).astype(np.float64)
    items = rng.random(size)
    expected_keys, expected_items = sort_pairs(keys, items)
    actual_keys, actual_items = sort_with_items(keys, items)
    assert np.array_equal(actual_keys, expected_keys) and np.array_equal(actual_items, expected_items)
    assert np.array_equal(actual_keys, np.sort(keys))
    # Distinct keys have one sorted order.
    distinct = rng.permutation(size).astype(np.float64)
    actual_keys, actual_items = sort_with_items(distinct, distinct * 3.0)
    assert np.array_equal(actual_keys, np.arange(size, dtype=np.float64))
    assert np.array_equal(actual_items, 3.0 * np.arange(size, dtype=np.float64))


def test_sort_with_items_takes_the_stable_path_when_tied_items_are_equal(monkeypatch: pytest.MonkeyPatch) -> None:
    rng = np.random.default_rng(7)
    keys = rng.integers(0, 10, size=300).astype(np.float64)
    items = 0.5 * keys + 1.0  # every run of tied keys carries equal items
    expected_keys, expected_items = sort_pairs(keys, items)

    def refuse(*_: object) -> None:
        raise AssertionError("the introsort replay must not run when tied items are equal")

    monkeypatch.setattr(exact_curve, "sort_pairs", refuse)
    actual_keys, actual_items = sort_with_items(keys, items)
    assert np.array_equal(actual_keys, expected_keys) and np.array_equal(actual_items, expected_items)
    order = np.argsort(keys, kind="stable")
    assert np.array_equal(actual_items, items[order])
    # Unequal items riding on tied keys take the replay.
    calls = []
    monkeypatch.setattr(exact_curve, "sort_pairs", lambda k, v: calls.append(1) or sort_pairs(k, v))
    unequal = items.copy()
    unequal[np.flatnonzero(keys == keys[0])[0]] += 0.25
    actual_keys, actual_items = sort_with_items(keys, unequal)
    assert calls == [1]
    expected_keys, expected_items = sort_pairs(keys, unequal)
    assert np.array_equal(actual_keys, expected_keys) and np.array_equal(actual_items, expected_items)


def test_storm_contributions_do_not_depend_on_the_pair_order() -> None:
    # Arrange: the same pairs with the storms interleaved (reversed order).
    curve = make_curve()
    table = curve.depth_table
    order = np.arange(table.depths.size)[::-1]
    reversed_table = TranspositionDepthTable(table.kernels, table.critical_duration_hours, table.storm_indices[order],
                                             table.placement_indices[order], table.depths[order],
                                             table.peak_start_hours[order], table.nominal_probabilities[order])
    depths = [2.0, 6, 14]

    # Act
    shuffled = ExactRainfallFrequencyCurve(reversed_table, "mm", curve.history)

    # Assert
    assert shuffled.copy_storm_contribution_rows(depths).tolist() == curve.copy_storm_contribution_rows(depths).tolist()


# -- the mean annual maximum (the regional parent's basin index) ---------------------------------------------------

def test_annual_maximum_mean_is_the_closed_form_over_the_atoms() -> None:
    # Arrange: atoms 0, 1 and 3 carrying 0.5, 0.3 and 0.2 at two storms a year. Annual non-exceedance is
    # F(x) = exp(-2 S(x)) with S = 0.5 on [0, 1), 0.2 on [1, 3) and 0 above, so E[M] is the integral of 1 - F.
    measure = ExactRainfallMeasure([0.0, 1.0, 3.0], [0.5, 0.3, 0.2], 2.0)
    expected = (1.0 - math.exp(-2.0 * 0.5)) + 2.0 * (1.0 - math.exp(-2.0 * 0.2))

    # Act
    mean = measure.annual_maximum_mean()

    # Assert
    assert mean == pytest.approx(expected, rel=1e-15, abs=0.0)


def test_annual_maximum_mean_with_a_positive_lowest_atom_and_ties() -> None:
    # Arrange: no dry placement; tied atoms at 2 merge; the first segment [0, 2) carries the whole survival.
    measure = ExactRainfallMeasure([2.0, 2.0, 5.0], [0.25, 0.25, 0.5], 0.7)
    expected = 2.0 * (1.0 - math.exp(-0.7)) + 3.0 * (1.0 - math.exp(-0.7 * 0.5))

    # Act / Assert
    assert measure.annual_maximum_mean() == pytest.approx(expected, rel=1e-15, abs=0.0)


def test_annual_maximum_mean_is_zero_without_rainfall() -> None:
    assert ExactRainfallMeasure([], [], 3.0).annual_maximum_mean() == 0.0
    assert ExactRainfallMeasure([0.0, 0.0], [0.5, 0.5], 3.0).annual_maximum_mean() == 0.0
    assert ExactRainfallMeasure([1.0, 4.0], [0.5, 0.5], 0.0).annual_maximum_mean() == 0.0


def test_annual_maximum_mean_equals_the_mean_of_simulated_annual_maxima() -> None:
    # Arrange: 400,000 marked-Poisson years drawn from the curve's own atoms at its operative rate.
    curve = make_curve()
    measure = curve.measure
    table = curve.depth_table
    rate = curve.arrival_rate
    rng = np.random.default_rng(20261113)
    years = 400_000
    counts = rng.poisson(rate, years)
    draws = rng.choice(table.depths, size=int(counts.sum()), p=table.nominal_probabilities / table.nominal_probabilities.sum())
    maxima = np.zeros(years)
    np.maximum.at(maxima, np.repeat(np.arange(years), counts), draws)

    # Act
    mean = curve.annual_maximum_mean()

    # Assert
    standard_error = maxima.std(ddof=1) / math.sqrt(years)
    assert mean == measure.annual_maximum_mean()
    assert abs(maxima.mean() - mean) <= 4.0 * standard_error
