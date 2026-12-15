"""``transposition.analyzer``: the analyzer, its result and diagnostics records, and the ceiling predictors.

The fixtures are the 6 by 7 unit-cell grid, the four full-footprint storms with the
``0.6 + 0.5 sin(0.7 i + phase)`` blocks, the 2 by 2 watershed and the full-coverage domain. Two runs of equal
configurations are compared for determinism (this implementation is serial); the configuration round trip is the
dictionary round trip.
"""

from __future__ import annotations

import dataclasses
import math
from datetime import datetime

import numpy as np
import pytest
from scipy import stats

from stochastics.catalog.catalog import StormCatalog
from stochastics.catalog.storm import CatalogStorm
from stochastics.geometry import CellWeightMask, Grid, Polygon, valid_placements
from stochastics.transposition import analyzer as an
from stochastics.transposition.analyzer import (
    CredibleRangeDiagnostics,
    StormTranspositionAnalyzer,
    StormTranspositionAnalyzerResult,
    SweepCache,
)
from stochastics.transposition.kernels import ResponseKernels
from transposition.test_designs import block

GRID = Grid(0.0, 0.0, 1.0, 1.0, 6, 7, "TEST")


def make_watershed() -> CellWeightMask:
    """The uniform 2 by 2 watershed mask (rows 2 to 3, columns 2 to 3)."""
    cells = [GRID.flat_index(2, 2), GRID.flat_index(2, 3), GRID.flat_index(3, 2), GRID.flat_index(3, 3)]
    return CellWeightMask(GRID, cells, [1.0] * 4, 4.0)


def make_domain() -> CellWeightMask:
    """The full-coverage transposition-domain mask."""
    return CellWeightMask(GRID, list(range(GRID.cell_count)), [1.0] * GRID.cell_count, float(GRID.cell_count))


def make_catalog(exposure_years: float = 40.0, arrival_rate: float | None = None) -> StormCatalog:
    """The four-storm full-footprint catalog with a uniform exposure window and an optional declared rate."""
    storms = [CatalogStorm(block(3, 6, 7, 0.9 * j, 0.6, 0.5), 0, 0, 1.0, datetime(2000 + j, 1, 1), 2, 2, 5.0 + j,
                           exposure_years) for j in range(4)]
    return StormCatalog(GRID, storms, 40.0, 72.0, 24.0, arrival_rate=arrival_rate,
                        arrival_rate_source="record_count" if arrival_rate is None else "user_specified")


def make_bound_analyzer(catalog: StormCatalog | None = None) -> StormTranspositionAnalyzer:
    """A bound analyzer over the test catalog and geometry with small deterministic settings."""
    analyzer = StormTranspositionAnalyzer(events_per_stratum=2000, synthetic_years=3000, min_annual_aep=1e-3,
                                          max_annual_aep=0.5, aep_grid_nodes=60, prng_seed=20260911)
    analyzer.bind_storm_catalog(catalog if catalog is not None else make_catalog(arrival_rate=2.0))
    analyzer.bind_geometry(make_watershed(), make_domain())
    return analyzer


# -- the analyzer ------------------------------------------------------------------------------------

def test_validate_matrix() -> None:
    analyzer = StormTranspositionAnalyzer()
    is_valid, messages = analyzer.validate()
    assert not is_valid
    assert any("No storm catalog" in m for m in messages)
    assert any("No transposition geometry" in m for m in messages)

    bound = make_bound_analyzer()
    assert bound.validate()[0]
    bound.events_per_stratum = 0
    assert not bound.validate()[0]
    bound.events_per_stratum = 2000
    bound.synthetic_years = 0
    assert not bound.validate()[0]
    bound.synthetic_years = 3000
    bound.basin_hit_probability = 1.5
    assert not bound.validate()[0]
    bound.basin_hit_probability = 1.0
    bound.min_annual_aep = 0.6
    assert not bound.validate()[0]
    bound.min_annual_aep = 1e-3
    bound.strata_count = 5
    assert not bound.validate()[0]
    bound.strata_count = 1
    bound.minimum_basin_depth = math.nan
    assert not bound.validate()[0]
    bound.minimum_basin_depth = 0.0
    assert bound.validate()[0]
    for setting, bad in (("aep_grid_nodes", 1), ("alpha_level_count", 0), ("flat_tail_slope_tolerance", 0.0)):
        before = getattr(bound, setting)
        setattr(bound, setting, bad)
        assert not bound.validate()[0], setting
        setattr(bound, setting, before)
    assert bound.validate()[0]


def test_validate_warns_above_the_maximum_estimable_aep() -> None:
    bound = make_bound_analyzer(make_catalog(arrival_rate=0.2))
    is_valid, messages = bound.validate()
    assert is_valid
    assert any(m.startswith("Warning: MaxAnnualAep (0.5) exceeds the maximum estimable annual AEP") for m in messages)


def test_fingerprint_warns_by_default_errors_when_required() -> None:
    analyzer = make_bound_analyzer()
    analyzer.expected_content_fingerprint = "0" * 64
    is_valid, messages = analyzer.validate()
    assert is_valid
    assert any(m.startswith("Warning") and "fingerprint" in m for m in messages)
    analyzer.require_fingerprint_match = True
    assert not analyzer.validate()[0]
    with pytest.raises(RuntimeError):
        analyzer.bind_storm_catalog(make_catalog())
    assert analyzer.catalog is not None
    analyzer.expected_content_fingerprint = analyzer.catalog.content_fingerprint.upper()
    assert analyzer.validate()[0]


def test_serialization_round_trips() -> None:
    analyzer = StormTranspositionAnalyzer(
        strata_count=3, events_per_stratum=1234, synthetic_years=5678, basin_hit_probability=0.25, min_annual_aep=2e-4,
        max_annual_aep=0.4, aep_grid_nodes=77, alpha_level_count=13, minimum_basin_depth=0.05,
        flat_tail_slope_tolerance=0.02, prng_seed=424242, max_degree_of_parallelism=4,
        expected_content_fingerprint="abc123", require_fingerprint_match=True,
        watershed_polygon=Polygon.from_arrays([2.0, 4.0, 4.0, 2.0], [2.0, 2.0, 4.0, 4.0]),
        domain_polygon=Polygon.from_arrays([0.0, 7.0, 7.0, 0.0], [0.0, 0.0, 6.0, 6.0]))
    restored = StormTranspositionAnalyzer.from_dict(analyzer.to_dict())
    for name in ("strata_count", "events_per_stratum", "synthetic_years", "basin_hit_probability", "min_annual_aep",
                 "max_annual_aep", "aep_grid_nodes", "alpha_level_count", "minimum_basin_depth",
                 "flat_tail_slope_tolerance", "prng_seed", "max_degree_of_parallelism", "expected_content_fingerprint",
                 "require_fingerprint_match"):
        assert getattr(restored, name) == getattr(analyzer, name), name
    assert restored.watershed_polygon is not None and restored.domain_polygon is not None
    assert restored.watershed_polygon.area == pytest.approx(analyzer.watershed_polygon.area, abs=1e-12)
    assert restored.domain_polygon.area == pytest.approx(analyzer.domain_polygon.area, abs=1e-12)
    assert restored.catalog is None
    assert restored.to_dict() == analyzer.to_dict()
    defaults = StormTranspositionAnalyzer.from_dict({"type": "StormTranspositionAnalyzer"})
    assert defaults.to_dict() == StormTranspositionAnalyzer().to_dict()
    with pytest.raises(ValueError):
        StormTranspositionAnalyzer.from_dict({"type": "ArrivalRateCalibrator"})
    with pytest.raises(TypeError):
        StormTranspositionAnalyzer.from_dict(None)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="ring 0"):
        StormTranspositionAnalyzer.from_dict({"type": "StormTranspositionAnalyzer",
                                              "watershed_polygon": [{"x": [0.0, 1.0, 1.0]}]})


def test_rasterize_and_bind_geometry_uses_the_polygons() -> None:
    analyzer = StormTranspositionAnalyzer(
        events_per_stratum=200, synthetic_years=300, min_annual_aep=1e-2, aep_grid_nodes=10,
        watershed_polygon=Polygon.from_arrays([2.0, 4.0, 4.0, 2.0], [2.0, 2.0, 4.0, 4.0]),
        domain_polygon=Polygon.from_arrays([0.0, 7.0, 7.0, 0.0], [0.0, 0.0, 6.0, 6.0]))
    with pytest.raises(RuntimeError):
        analyzer.rasterize_and_bind_geometry()
    analyzer.bind_storm_catalog(make_catalog(arrival_rate=2.0))
    analyzer.rasterize_and_bind_geometry()
    assert analyzer.watershed_mask is not None and analyzer.domain_mask is not None
    assert analyzer.watershed_mask.total_area == pytest.approx(4.0)
    assert analyzer.domain_mask.total_area == pytest.approx(42.0)
    assert analyzer.validate()[0]
    analyzer.domain_polygon = None
    with pytest.raises(RuntimeError):
        analyzer.rasterize_and_bind_geometry()


def test_binding_refuses_other_grids_and_unbinds_stale_geometry() -> None:
    analyzer = make_bound_analyzer()
    other = Grid(0.0, 0.0, 1.0, 1.0, 6, 7, "OTHER")
    with pytest.raises(ValueError):
        analyzer.bind_geometry(CellWeightMask(other, [0], [1.0], 1.0), make_domain())
    with pytest.raises(ValueError):
        analyzer.bind_geometry(make_watershed(), CellWeightMask(other, [0], [1.0], 1.0))
    with pytest.raises(TypeError):
        analyzer.bind_geometry(None, make_domain())  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        analyzer.bind_storm_catalog(None)  # type: ignore[arg-type]
    unbound = StormTranspositionAnalyzer()
    with pytest.raises(RuntimeError):
        unbound.bind_geometry(make_watershed(), make_domain())
    with pytest.raises(RuntimeError):
        unbound.compute_diagnostics()
    with pytest.raises(RuntimeError):
        unbound.prepare_kernels()
    # A catalog on another grid unbinds the geometry.
    storms = [CatalogStorm(np.ones((1, 1, 1), np.float32), 0, 0, 1.0, datetime(2001, 1, 1), 0, 0, 1.0, 40.0)]
    analyzer.bind_storm_catalog(StormCatalog(Grid(0.0, 0.0, 1.0, 1.0, 1, 1, "TEST"), storms, 40.0, 72.0, 24.0))
    assert analyzer.watershed_mask is None and analyzer.placement_region is None
    assert not analyzer.validate()[0]


def test_clone_shares_bindings_copies_configuration() -> None:
    analyzer = make_bound_analyzer()
    clone = analyzer.clone()
    assert clone.catalog is analyzer.catalog
    assert clone.watershed_mask is analyzer.watershed_mask
    assert clone.placement_region is analyzer.placement_region
    assert clone.prng_seed == analyzer.prng_seed
    clone.events_per_stratum = 99
    assert analyzer.events_per_stratum == 2000
    assert clone.run().annual_aep_grid.tolist() == analyzer.run().annual_aep_grid.tolist()


def test_equal_exposure_equals_uniform_bit_for_bit() -> None:
    uniform = make_bound_analyzer(make_catalog(exposure_years=40.0, arrival_rate=2.0))
    scaled = make_bound_analyzer(make_catalog(exposure_years=123.0, arrival_rate=2.0))
    a = uniform.run()
    b = scaled.run()
    assert a.per_storm_depths.tolist() == b.per_storm_depths.tolist()
    assert a.ams_depths.tolist() == b.ams_depths.tolist()
    assert a.sorted_annual_maxima.tolist() == b.sorted_annual_maxima.tolist()
    assert a.basin_rate == b.basin_rate


def test_runs_are_reproducible() -> None:
    reference = None
    for _ in range(2):
        analyzer = make_bound_analyzer()
        analyzer.events_per_stratum = 6000
        analyzer.synthetic_years = 30000
        result = analyzer.run()
        if reference is None:
            reference = result
            continue
        assert reference.per_storm_depths.tolist() == result.per_storm_depths.tolist()
        assert reference.ams_depths.tolist() == result.ams_depths.tolist()
        assert reference.sorted_annual_maxima.tolist() == result.sorted_annual_maxima.tolist()
        assert reference.diagnostics.c_geom_empirical == result.diagnostics.c_geom_empirical


def test_hard_cap_at_empirical_ceiling_is_exact() -> None:
    result = make_bound_analyzer().run()
    ceiling = result.diagnostics.c_geom_empirical
    assert bool(np.all(result.sorted_annual_maxima <= ceiling))
    assert bool(np.all(result.per_storm_depths <= ceiling))
    assert result.max_annual_maximum <= ceiling


def test_zero_hit_years_are_real_zeros() -> None:
    analyzer = make_bound_analyzer(make_catalog(arrival_rate=2.0))
    analyzer.synthetic_years = 30000
    result = analyzer.run()
    assert result.zero_hit_year_count > 0
    assert result.sorted_annual_maxima[0] == 0.0
    assert result.sorted_annual_maxima[result.zero_hit_year_count - 1] == 0.0
    assert result.sorted_annual_maxima[result.zero_hit_year_count] != 0.0
    expected = math.exp(-result.basin_rate) * analyzer.synthetic_years
    assert abs(expected - result.zero_hit_year_count) <= 5.0 * math.sqrt(expected)


def test_ams_clamp_flags_mark_support_edges() -> None:
    analyzer = make_bound_analyzer()
    analyzer.synthetic_years = 100
    analyzer.min_annual_aep = 1e-4
    result = analyzer.run()
    assert result.ams_clamp_flags[0] == 2
    assert result.ams_depths[0] == result.max_annual_maximum
    assert 0 in result.ams_clamp_flags.tolist()
    assert result.ams_clamp_flags[-1] == 0
    assert an.QUANTILE_CLAMPS[2] == "above_support"


def test_minimum_basin_depth_routes_skip_mass() -> None:
    baseline = make_bound_analyzer().run()
    assert baseline.skipped_event_mass == 0.0
    thresholded = make_bound_analyzer()
    thresholded.minimum_basin_depth = float(baseline.sorted_annual_maxima[baseline.sorted_annual_maxima.size // 2])
    result = thresholded.run()
    assert result.skipped_event_mass > 0.0
    assert baseline.per_storm_depths[0] == result.per_storm_depths[0]


def test_streams_are_separated_between_reads() -> None:
    result_a = make_bound_analyzer().run()
    b = make_bound_analyzer()
    b.synthetic_years = 5000
    result_b = b.run()
    assert result_a.per_storm_depths.tolist() == result_b.per_storm_depths.tolist()
    c = make_bound_analyzer()
    c.events_per_stratum = 3333
    result_c = c.run()
    assert result_a.sorted_annual_maxima.tolist() == result_c.sorted_annual_maxima.tolist()


def test_diagnostics_match_independent_enumeration() -> None:
    analyzer = make_bound_analyzer(make_catalog())
    diagnostics = analyzer.compute_diagnostics()
    catalog = analyzer.catalog
    assert catalog is not None
    assert diagnostics.basin_area == pytest.approx(4.0, abs=1e-12)
    assert diagnostics.domain_area == pytest.approx(42.0, abs=1e-12)
    assert diagnostics.basin_hit_probability_geometric == pytest.approx(4.0 / 42.0, abs=1e-15)
    assert diagnostics.return_period_cap_point == pytest.approx(40.0 / (4.0 / 42.0), abs=1e-9)
    assert diagnostics.aep_min_point == pytest.approx(4.0 / 42.0 / 40.0, abs=1e-15)
    cap = diagnostics.return_period_cap_point
    assert diagnostics.weighted_return_period_cap == pytest.approx(cap, abs=1e-12 * cap)
    assert diagnostics.exposure_window_return_period_cap == pytest.approx(cap, abs=1e-12 * cap)
    assert diagnostics.weighted_floor_aep == pytest.approx(1.0 / diagnostics.weighted_return_period_cap,
                                                           abs=1e-12 * diagnostics.weighted_floor_aep)
    kernels = ResponseKernels(catalog, make_watershed(), valid_placements(make_watershed(), make_domain())).prepare()
    reference = -math.inf
    for j in range(len(catalog.storms)):
        placements = kernels.valid_placements(j)
        assert placements.size == diagnostics.per_storm_valid_placement_counts[j]
        best = -math.inf
        for placement in placements.tolist():
            best = max(best, kernels.basin_average_depth(j, placement, 1.0))
        assert best == diagnostics.per_storm_best_depths[j]
        reference = max(reference, best)
    assert reference == diagnostics.c_geom_empirical
    assert diagnostics.beta_ceiling_mean == an.beta_ceiling_mean(diagnostics.basin_rate, 4)
    assert diagnostics.beta_ceiling_median == an.beta_ceiling_median(diagnostics.basin_rate, 4)
    assert diagnostics.beta_ceiling_upper95 == an.beta_ceiling_quantile(diagnostics.basin_rate, 4, 0.95)
    for alpha in diagnostics.alpha_values.tolist():
        assert math.isnan(alpha) or 0.0 <= alpha <= 1.0
    assert diagnostics.alpha_qualifying_storm_counts[-1] == 0
    assert math.isnan(diagnostics.alpha_values[-1])
    assert math.isnan(diagnostics.flat_tail_onset_aep)
    assert diagnostics.content_fingerprint == catalog.content_fingerprint
    assert diagnostics.grid_crs_token == "TEST" and diagnostics.grid_rows == 6 and diagnostics.grid_columns == 7
    assert diagnostics.master_seed == 20260911
    assert diagnostics.arrival_rate_source == "RecordCount"
    assert an.ARRIVAL_RATE_SOURCE_NAMES["user_specified"] == "UserSpecified"


def test_basin_rate_honors_rate_provenance() -> None:
    record_count = make_bound_analyzer(make_catalog())
    assert record_count.run().basin_rate == record_count.catalog.exposure_sum
    calibrated = make_bound_analyzer(make_catalog().with_arrival_rate(0.7, "calibrated"))
    assert calibrated.run().basin_rate == 0.7
    thinned = make_bound_analyzer(make_catalog(arrival_rate=2.0))
    thinned.basin_hit_probability = 0.25
    assert thinned.run().basin_rate == pytest.approx(0.5, abs=1e-15)
    assert thinned.resolve_basin_rate() == pytest.approx(0.5, abs=1e-15)
    with pytest.raises(RuntimeError):
        StormTranspositionAnalyzer().resolve_basin_rate()


def test_stratified_run_wires_masses_and_diagnostics() -> None:
    analyzer = make_bound_analyzer()
    analyzer.strata_count = 2
    result = analyzer.run()
    assert result.stratum_masses.size == 2
    assert float(result.stratum_masses.sum()) == 1.0
    assert result.events_per_stratum.tolist() == [2000, 2000]
    assert result.stratum_effective_sample_sizes[0] == pytest.approx(2000.0, abs=1e-9)
    assert result.stratum_raw_weight_means[0] == 1.0
    assert result.run_level_effective_sample_size > 0.0
    assert bool(np.all(np.isfinite(result.per_storm_depths)))
    dictionary = result.to_dict()
    assert dictionary["events_per_stratum"].dtype == np.int32 and dictionary["ams_clamp_flags"].dtype == np.int32
    assert an.result_to_dict(result)["diagnostics"]["c_geom"] == dictionary["diagnostics"]["c_geom"]
    assert an.diagnostics_to_dict(result.diagnostics)["c_geom"] == result.diagnostics.c_geom_empirical


def test_run_raises_when_invalid() -> None:
    with pytest.raises(RuntimeError, match="invalid"):
        StormTranspositionAnalyzer().run()


def test_sweep_cache_can_be_bound_and_is_guarded() -> None:
    analyzer = make_bound_analyzer()
    sweep = analyzer.prepare_sweep()
    assert isinstance(sweep, SweepCache) and sweep.alpha_level_count == 25
    assert analyzer.prepare_sweep() is sweep
    other = make_bound_analyzer()
    other.bind_sweep(sweep)
    assert other.compute_diagnostics().c_geom_empirical == analyzer.compute_diagnostics().c_geom_empirical
    assert other.clone().prepare_sweep() is sweep
    other.alpha_level_count = 7
    with pytest.raises(RuntimeError, match="rebuild"):
        other.prepare_sweep()
    mismatched = make_bound_analyzer()
    mismatched.alpha_level_count = 7
    with pytest.raises(RuntimeError, match="alpha-level"):
        mismatched.bind_sweep(sweep)
    with pytest.raises(TypeError):
        mismatched.bind_sweep("sweep")  # type: ignore[arg-type]
    with pytest.raises(RuntimeError):
        StormTranspositionAnalyzer().bind_sweep(sweep)
    # Re-binding discards a restored sweep and never replaces it by a silent sweep
    # (StormPreparationBundleTests.BoundAnalyzerRejectsStaleGeometry): only a current preparation lifts the guard.
    other.alpha_level_count = 25
    other.bind_geometry(make_watershed(), make_domain())
    with pytest.raises(RuntimeError, match="explicitly rebuild"):
        other.compute_diagnostics()
    other.bind_storm_catalog(make_catalog(arrival_rate=2.0))
    other.bind_geometry(make_watershed(), make_domain())
    with pytest.raises(RuntimeError, match="explicitly rebuild"):
        other.prepare_sweep()
    assert other.clone()._restored_sweep
    kernels = ResponseKernels(make_catalog(arrival_rate=2.0), make_watershed(),
                              valid_placements(make_watershed(), make_domain())).prepare()
    other.bind_prepared_kernels(kernels, make_domain())
    fresh = other.prepare_sweep()
    assert fresh is not sweep and fresh.c_geom == sweep.c_geom
    with pytest.raises(ValueError):
        SweepCache(3, 1.0, 0, 0, [1.0], [0], [1], 1.0, 0, [1.0], [1.0], [1])


def test_sweep_skips_missing_cells() -> None:
    """A NaN cell never wins the strict point-depth scan and never counts as reaching an alpha level.

    The strict scan ``collapsed[c] > point_max`` skips NaN, the sort puts NaN first and the lower bound steps
    past them, so a NaN placement depth counts only in the favorable-placement denominator: the sweep of a
    catalog with a NaN cell equals, field by field, the sweep of the same catalog with ``-inf`` there.
    """
    def catalog_with(value: float) -> StormCatalog:
        storms = []
        for j in range(4):
            depths = block(3, 6, 7, 0.9 * j, 0.6, 0.5)
            if j == 1:
                depths[0, 2, 3] = value
            storms.append(CatalogStorm(depths, 0, 0, 1.0, datetime(2000 + j, 1, 1), 2, 2, 5.0 + j, 40.0))
        return StormCatalog(GRID, storms, 40.0, 72.0, 24.0, arrival_rate=2.0, arrival_rate_source="user_specified")

    missing = make_bound_analyzer(catalog_with(math.nan)).prepare_sweep()
    sentinel = make_bound_analyzer(catalog_with(-math.inf)).prepare_sweep()
    collapsed = ResponseKernels(catalog_with(math.nan), make_watershed(),
                                valid_placements(make_watershed(), make_domain())).prepare().collapsed_field(1)[:42]
    assert math.isnan(collapsed[2 * 7 + 3])
    assert missing.point_depth_max >= float(np.nanmax(collapsed)) and math.isfinite(missing.point_depth_max)
    for field in dataclasses.fields(SweepCache):
        left, right = getattr(missing, field.name), getattr(sentinel, field.name)
        if isinstance(left, np.ndarray):
            assert np.array_equal(left, right, equal_nan=True), field.name
        else:
            assert left == right or (math.isnan(left) and math.isnan(right)), field.name
    assert not np.isnan(missing.alpha_values[missing.alpha_qualifying_counts > 0]).any()
    assert math.isfinite(missing.c_geom) and missing.best_depths.min() > -math.inf


def test_bind_prepared_kernels_keeps_the_kernels() -> None:
    catalog = make_catalog(arrival_rate=2.0)
    watershed = make_watershed()
    kernels = ResponseKernels(catalog, watershed, valid_placements(watershed, make_domain())).prepare()
    analyzer = StormTranspositionAnalyzer(events_per_stratum=200, synthetic_years=300, min_annual_aep=1e-2)
    analyzer.bind_prepared_kernels(kernels, make_domain())
    assert analyzer.prepare_kernels() is kernels
    assert analyzer.catalog is catalog
    assert analyzer.run().basin_rate == 2.0
    with pytest.raises(TypeError):
        analyzer.bind_prepared_kernels("kernels", make_domain())  # type: ignore[arg-type]


def test_keyword_surface_wraps_the_class() -> None:
    catalog = make_catalog(arrival_rate=2.0)
    analyzer = an.create_analyzer(catalog, make_watershed(), make_domain(), events_per_stratum=500, synthetic_years=500,
                                  min_annual_aep=1e-2, aep_grid_nodes=20, seed=7)
    assert analyzer.prng_seed == 7 and analyzer.events_per_stratum == 500
    result = an.run_analyzer(analyzer)
    assert result["annual_aep_grid"].shape == (20,) and result["basin_rate"] == 2.0
    diagnostics = an.compute_diagnostics(analyzer)
    assert math.isnan(diagnostics["flat_tail_onset_aep"]) and diagnostics["storm_count"] == 4
    with pytest.raises(TypeError):
        an.run_analyzer("analyzer")  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        an.compute_diagnostics(None)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        an.result_to_dict(diagnostics)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        an.diagnostics_to_dict(result)  # type: ignore[arg-type]
    assert "bound" in repr(analyzer)


def test_flat_tail_onset_rules() -> None:
    aep = np.array([1e-4, 1e-3, 1e-2, 1e-1])
    assert an.measure_flat_tail_onset(aep, [10.0, 10.0, 10.0, 1.0], 0.01) == pytest.approx(1e-2)
    assert math.isnan(an.measure_flat_tail_onset(aep, [10.0, 9.0, 5.0, 1.0], 0.01))
    assert math.isnan(an.measure_flat_tail_onset(aep, [10.0, 0.0, 1.0, 1.0], 0.01))
    with pytest.raises(ValueError):
        an.measure_flat_tail_onset(aep, [1.0, 2.0], 0.01)


# -- the records ---------------------------------------------------------------------------------------

def make_diagnostics(**overrides: object) -> CredibleRangeDiagnostics:
    """A diagnostics record for the round trip."""
    fields: dict[str, object] = dict(
        basin_area=4.0, domain_area=42.0, basin_hit_probability_geometric=4.0 / 42.0, record_years=40.0, storm_count=4,
        arrival_rate=2.0, arrival_rate_source="UserSpecified", exposure_sum=0.1, rate_coherence_delta=0.95,
        basin_rate=2.0, max_storm_exposure_years=40.0, aep_min_point=0.0025, return_period_cap_point=420.0,
        weighted_return_period_cap=420.0, exposure_window_return_period_cap=420.0, weighted_floor_aep=1.0 / 420.0,
        c_geom_empirical=3.3, c_geom_storm_index=2, c_geom_placement_index=17, per_storm_best_depths=[1.0, 2.0, 3.3, 3.0],
        per_storm_best_placements=[4, 5, 17, 6], per_storm_valid_placement_counts=[30, 30, 30, 30], point_depth_max=1.1,
        point_depth_max_storm_index=3, alpha_levels=[0.5, 1.1], alpha_values=[0.4, math.nan],
        alpha_qualifying_storm_counts=[3, 0], beta_ceiling_mean=0.4, beta_ceiling_median=0.31,
        beta_ceiling_lower05=0.02, beta_ceiling_upper95=1.1, flat_tail_onset_aep=0.004, flat_tail_slope_tolerance=0.01,
        content_fingerprint="abc", master_seed=7, grid_crs_token="TEST", grid_rows=6, grid_columns=7)
    fields.update(overrides)
    return CredibleRangeDiagnostics(**fields)  # type: ignore[arg-type]


def test_diagnostics_initialization_round_trips_members() -> None:
    diagnostics = make_diagnostics()
    assert diagnostics.basin_area == 4.0
    assert diagnostics.arrival_rate_source == "UserSpecified"
    assert diagnostics.c_geom_empirical == 3.3 and diagnostics.c_geom_placement_index == 17
    assert diagnostics.alpha_levels.size == 2 and math.isnan(diagnostics.alpha_values[1])
    assert diagnostics.flat_tail_onset_aep == 0.004
    assert diagnostics.grid_crs_token == "TEST" and diagnostics.grid_columns == 7
    assert not diagnostics.per_storm_best_depths.flags.writeable
    assert diagnostics.per_storm_best_placements.dtype == np.int32
    with pytest.raises(AttributeError):
        diagnostics.basin_area = 1.0  # type: ignore[misc]
    dictionary = diagnostics.to_dict()
    assert dictionary["p_hit_geometric"] == 4.0 / 42.0 and dictionary["t_cap_point"] == 420.0
    assert dictionary["c_geom_storm"] == 2 and dictionary["point_depth_max_storm"] == 3


def test_result_initialization_round_trips_members() -> None:
    diagnostics = make_diagnostics()
    result = StormTranspositionAnalyzerResult(
        annual_aep_grid=[0.001, 0.5], per_storm_depths=[2.0, 0.5], per_storm_annual_aep_standard_errors=[1e-4, 1e-3],
        ams_depths=[2.1, 0.4], ams_clamp_flags=[2, 0], sorted_annual_maxima=[0.0, 0.4, 2.1], max_annual_maximum=2.1,
        zero_hit_year_count=1, synthetic_years=3, basin_rate=1.0, max_estimable_annual_aep=0.632,
        events_per_stratum=[100], stratum_masses=[1.0], stratum_raw_weight_means=[1.0],
        stratum_effective_sample_sizes=[100.0], stratum_max_weight_shares=[0.01], run_level_effective_sample_size=100.0,
        skipped_event_mass=0.0, diagnostics=diagnostics)
    assert result.annual_aep_grid.size == 2
    assert result.per_storm_depths[0] == 2.0
    assert result.ams_clamp_flags[0] == 2
    assert result.max_annual_maximum == 2.1 and result.zero_hit_year_count == 1
    assert result.run_level_effective_sample_size == 100.0
    assert result.diagnostics is diagnostics
    assert result.to_dict()["per_storm_annual_aep_se"].tolist() == [1e-4, 1e-3]
    with pytest.raises(TypeError):
        StormTranspositionAnalyzerResult(
            annual_aep_grid=[0.001, 0.5], per_storm_depths=[2.0, 0.5], per_storm_annual_aep_standard_errors=[1e-4, 1e-3],
            ams_depths=[2.1, 0.4], ams_clamp_flags=[2, 0], sorted_annual_maxima=[0.0], max_annual_maximum=2.1,
            zero_hit_year_count=1, synthetic_years=3, basin_rate=1.0, max_estimable_annual_aep=0.632,
            events_per_stratum=[100], stratum_masses=[1.0], stratum_raw_weight_means=[1.0],
            stratum_effective_sample_sizes=[100.0], stratum_max_weight_shares=[0.01],
            run_level_effective_sample_size=100.0, skipped_event_mass=0.0, diagnostics="diagnostics")  # type: ignore[arg-type]


# -- the ceiling predictors ----------------------------------------------------------------------------

def test_point_and_count_floors_match_closed_forms() -> None:
    assert an.aep_min_point(0.1, 40.0) == 0.1 / 40.0
    assert an.aep_min_from_count(10.0, 0.1, 400) == pytest.approx(10.0 * 0.1 / 401.0, abs=1e-18)
    assert an.expected_survival_at_max_given_count(400) == 1.0 / 401.0


def test_beta_ceiling_law_matches_scipy_beta() -> None:
    rate = 1.0
    for n in (5, 40, 400):
        assert an.beta_ceiling_mean(rate, n) == pytest.approx(rate / (n + 1.0), abs=1e-18)
        assert an.beta_ceiling_median(rate, n) == pytest.approx(rate * (1.0 - math.pow(2.0, -1.0 / n)), abs=1e-15)
        assert an.beta_ceiling_median(rate, n) == an.beta_ceiling_quantile(rate, n, 0.5)
        for q in (0.05, 0.25, 0.5, 0.75, 0.95):
            assert an.beta_ceiling_quantile(rate, n, q) == pytest.approx(rate * stats.beta(1.0, n).ppf(q), abs=1e-12)


def test_poisson_marginalized_mean_matches_direct_summation() -> None:
    for m in (0.5, 5.0, 20.0):
        direct = sum(stats.poisson(m).pmf(n) / (n + 1.0) for n in range(221))
        assert an.expected_survival_at_max_poisson(m) == pytest.approx(direct, abs=1e-12)
    assert an.expected_linearized_aep_min(10.0, 0.1, 40.0) == pytest.approx(0.1 / 40.0 * (1.0 - math.exp(-400.0)),
                                                                            abs=1e-15)


def test_weighted_cap_uniform_reduction_is_exact() -> None:
    years, p_hit, n = 40.0, 0.1, 400
    a = 1.0 / years
    exposure_sum = n * a
    lambda_ = n / years
    weighted = an.weighted_return_period_cap(lambda_, p_hit, exposure_sum, a)
    point = years / p_hit
    assert weighted == pytest.approx(point, abs=1e-12 * point)
    window = an.exposure_window_return_period_cap(years, p_hit)
    assert window == pytest.approx(point, abs=1e-12 * point)
    floor = lambda_ * p_hit * a / exposure_sum
    assert 1.0 / weighted == pytest.approx(floor, abs=1e-12 * floor)


def test_weighted_cap_historical_maximum_extends_by_exposure_ratio() -> None:
    years, y_hist, p_hit = 40.0, 150.0, 0.1
    exposure_sum = 400 / years + 1.0 / y_hist
    weighted = an.weighted_return_period_cap(exposure_sum, p_hit, exposure_sum, 1.0 / y_hist)
    window = an.exposure_window_return_period_cap(y_hist, p_hit)
    assert weighted == pytest.approx(window, abs=1e-12 * window)
    assert window == y_hist / p_hit


def test_return_period_cap_is_reciprocal() -> None:
    assert an.return_period_cap(0.0025) == pytest.approx(400.0, abs=1e-12)


def test_ceiling_arguments_are_validated() -> None:
    for call in (lambda: an.aep_min_point(0.0, 40.0), lambda: an.aep_min_point(1.5, 40.0),
                 lambda: an.aep_min_point(0.1, 0.0), lambda: an.aep_min_from_count(10.0, 0.1, 0),
                 lambda: an.expected_survival_at_max_poisson(0.0), lambda: an.beta_ceiling_quantile(1.0, 10, 1.5),
                 lambda: an.return_period_cap(0.0), lambda: an.weighted_return_period_cap(1.0, 0.1, 0.0, 0.1),
                 lambda: an.exposure_window_return_period_cap(-1.0, 0.1), lambda: an.beta_ceiling_mean(0.0, 3),
                 lambda: an.expected_survival_at_max_given_count(0), lambda: an.expected_linearized_aep_min(0.0, 0.1, 1.0)):
        with pytest.raises(ValueError):
            call()


def test_rasterize_and_bind_geometry_keeps_every_placement_on_a_geographic_grid() -> None:
    # Longitude and latitude cells: the rasterized interior weights are exactly 1, so the cover rule admits every
    # placement of the 2 by 2 watershed on the 6 by 7 domain (5 * 6), not a single one.
    size = 1.0 / 120.0
    grid = Grid(-105.0, 30.0, size, size, 6, 7, "EPSG:4326")
    storms = [CatalogStorm(block(3, 6, 7, 0.9 * j, 0.6, 0.5), 0, 0, 1.0, datetime(2000 + j, 1, 1), 2, 2, 5.0 + j, 40.0)
              for j in range(4)]
    catalog = StormCatalog(grid, storms, 40.0, 72.0, 24.0, arrival_rate=2.0, arrival_rate_source="user_specified")

    def rectangle(c0: int, r0: int, c1: int, r1: int) -> Polygon:
        xs = [grid.origin_x + c0 * size, grid.origin_x + c1 * size, grid.origin_x + c1 * size, grid.origin_x + c0 * size]
        ys = [grid.origin_y + r0 * size, grid.origin_y + r0 * size, grid.origin_y + r1 * size, grid.origin_y + r1 * size]
        return Polygon.from_arrays(xs, ys)

    analyzer = StormTranspositionAnalyzer(events_per_stratum=200, synthetic_years=300, min_annual_aep=1e-2,
                                          aep_grid_nodes=10, watershed_polygon=rectangle(2, 2, 4, 4),
                                          domain_polygon=rectangle(0, 0, 7, 6))
    analyzer.bind_storm_catalog(catalog)
    analyzer.rasterize_and_bind_geometry()
    assert np.all(analyzer.watershed_mask.weights == 1.0)
    assert analyzer.placement_region.count == 5 * 6


# -- the improvement predictor -------------------------------------------------------------------------

# Reference values: ``sstcap.geometry.predicted_improvement_aep`` of the credible-range paper's analysis package
# (analysis/src/sstcap/geometry.py, run read-only with numpy) on these (rate, exceedance
# fractions) pairs, printed with repr.
SSTCAP_IMPROVEMENT_REFERENCES = (
    (10.0, (0.0, 0.2, 0.4), 0.8646647167633874),
    (2.5, (0.01, 0.003, 0.0, 0.2, 1.0), 0.45474407097357195),
    (0.37, (1e-9, 1e-9, 1e-9), 3.6999999993155e-10),
    (40.0, (1.0, 1.0), 1.0),
    (7.3, (0.0, 0.0, 0.0, 0.0), 0.0),
    (12.0, (0.0125, 0.0, 0.0, 0.05, 0.003125, 0.0, 0.0), 0.1064026528914843),
)


def test_improvement_predictor_reproduces_the_reference_values() -> None:
    for rate, fractions, expected in SSTCAP_IMPROVEMENT_REFERENCES:
        assert an.predicted_improvement_aep(rate, fractions) == pytest.approx(expected, rel=1e-14, abs=1e-300)


def test_improvement_predictor_closed_form_and_limits() -> None:
    fractions = np.array([0.0, 0.2, 0.4])
    assert an.predicted_improvement_aep(10.0, fractions) == pytest.approx(1.0 - math.exp(-2.0), rel=1e-14)
    # No storm can improve on the record: the improvement is impossible.
    assert an.predicted_improvement_aep(3.0, np.zeros(5)) == 0.0
    # Every event improves on the record: the probability of at least one arrival in a year.
    assert an.predicted_improvement_aep(0.5, np.ones(3)) == pytest.approx(-math.expm1(-0.5), rel=1e-15)
    # Small rates linearize to lambda * mean(zeta) with no cancellation.
    assert an.predicted_improvement_aep(1e-6, [1e-6, 3e-6]) == pytest.approx(2e-12, rel=1e-6)


def test_improvement_predictor_is_monotone() -> None:
    fractions = np.array([0.01, 0.05, 0.0, 0.3])
    rates = [0.1, 0.5, 1.0, 4.0, 20.0]
    values = [an.predicted_improvement_aep(rate, fractions) for rate in rates]
    assert all(a < b for a, b in zip(values, values[1:], strict=False))
    raised = fractions.copy()
    raised[2] = 0.2
    assert an.predicted_improvement_aep(2.0, raised) > an.predicted_improvement_aep(2.0, fractions)


def test_improvement_predictor_weights_reduce_to_the_uniform_mean() -> None:
    fractions = np.array([0.01, 0.05, 0.0, 0.3])
    uniform = an.predicted_improvement_aep(2.0, fractions)
    equal = an.predicted_improvement_aep(2.0, fractions, storm_weights=np.full(4, 0.7))
    assert equal == pytest.approx(uniform, rel=1e-15)
    # Exposure weights a_j with the record-count rate sum(a) give 1 - exp(-sum(a_j zeta_j)).
    exposure = np.array([1.0 / 40.0, 1.0 / 150.0, 1.0 / 40.0, 1.0 / 12.0])
    weighted = an.predicted_improvement_aep(float(exposure.sum()), fractions, storm_weights=exposure)
    assert weighted == pytest.approx(-math.expm1(-float(np.dot(exposure, fractions))), rel=1e-14)
    # A storm with zero weight is never drawn and cannot move the prediction.
    masked = an.predicted_improvement_aep(2.0, [0.01, 0.05, 0.0, 0.9], storm_weights=[1.0, 1.0, 1.0, 0.0])
    assert masked == pytest.approx(an.predicted_improvement_aep(2.0, [0.01, 0.05, 0.0]), rel=1e-15)


def test_improvement_predictor_refuses_invalid_arguments() -> None:
    cases = (
        (lambda: an.predicted_improvement_aep(0.0, [0.1]), "arrival_rate:"),
        (lambda: an.predicted_improvement_aep(math.inf, [0.1]), "arrival_rate:"),
        (lambda: an.predicted_improvement_aep(1.0, []), "exceedance_probabilities:"),
        (lambda: an.predicted_improvement_aep(1.0, [[0.1, 0.2]]), "exceedance_probabilities:"),
        (lambda: an.predicted_improvement_aep(1.0, [0.1, 1.5]), "exceedance_probabilities:"),
        (lambda: an.predicted_improvement_aep(1.0, [0.1, -0.1]), "exceedance_probabilities:"),
        (lambda: an.predicted_improvement_aep(1.0, [0.1, math.nan]), "exceedance_probabilities:"),
        (lambda: an.predicted_improvement_aep(1.0, [0.1, 0.2], storm_weights=[1.0]), "storm_weights:"),
        (lambda: an.predicted_improvement_aep(1.0, [0.1, 0.2], storm_weights=[1.0, -1.0]), "storm_weights:"),
        (lambda: an.predicted_improvement_aep(1.0, [0.1, 0.2], storm_weights=[0.0, 0.0]), "storm_weights:"),
        (lambda: an.predicted_improvement_aep(1.0, [0.1, 0.2], storm_weights=[1.0, math.inf]), "storm_weights:"),
    )
    for call, prefix in cases:
        with pytest.raises(ValueError, match=f"^{prefix}"):
            call()
    with pytest.raises(TypeError, match="^exceedance_probabilities must not be None."):
        an.predicted_improvement_aep(1.0, None)  # type: ignore[arg-type]


def make_prepared_kernels() -> ResponseKernels:
    """The prepared kernels of the four-storm catalog on the 2 by 2 watershed and the full domain."""
    return ResponseKernels(make_catalog(), make_watershed(), valid_placements(make_watershed(), make_domain())).prepare()


def test_improvement_fractions_match_direct_enumeration() -> None:
    kernels = make_prepared_kernels()
    storm_count = len(kernels.catalog.storms)
    threshold = 0.6
    fractions = an.improvement_exceedance_fractions(kernels, threshold)
    assert fractions.shape == (storm_count,)
    for j in range(storm_count):
        placements = kernels.valid_placements(j).tolist()
        hits = sum(kernels.basin_average_depth(j, placement, 1.0) > threshold for placement in placements)
        assert fractions[j] == hits / len(placements)
    # A threshold at or above every storm's best placement leaves nothing to improve on (strict exceedance).
    best = max(float(kernels.enumerate_basin_average_depths(j).max()) for j in range(storm_count))
    assert np.all(an.improvement_exceedance_fractions(kernels, best) == 0.0)
    assert np.all(an.improvement_exceedance_fractions(kernels, -1.0) == 1.0)
    # The multiplier scales every depth before the comparison (doubling is exact in binary floating point).
    doubled = an.improvement_exceedance_fractions(kernels, 2.0 * threshold, multiplier=2.0)
    np.testing.assert_array_equal(doubled, fractions)


def test_improvement_fractions_refuse_invalid_arguments() -> None:
    kernels = ResponseKernels(make_catalog(), make_watershed(), valid_placements(make_watershed(), make_domain()))
    with pytest.raises(TypeError, match="^kernels must not be None."):
        an.improvement_exceedance_fractions(None, 1.0)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="^kernels must be a ResponseKernels"):
        an.improvement_exceedance_fractions("kernels", 1.0)  # type: ignore[arg-type]
    with pytest.raises(RuntimeError):
        an.improvement_exceedance_fractions(kernels, 1.0)
    kernels.prepare()
    with pytest.raises(ValueError, match="^threshold:"):
        an.improvement_exceedance_fractions(kernels, math.nan)
    with pytest.raises(ValueError, match="^multiplier:"):
        an.improvement_exceedance_fractions(kernels, 1.0, multiplier=0.0)


def test_improvement_prediction_matches_simulated_record_improvements() -> None:
    # The predictor and a Poisson synthetic-year simulation describe the same event: an annual maximum above a
    # fixed threshold, each event a storm drawn by exposure (uniform here) at a uniform valid placement.
    kernels = make_prepared_kernels()
    storm_count = len(kernels.catalog.storms)
    threshold, rate, years = 0.75, 2.0, 200_000
    predicted = an.predicted_improvement_aep(rate, an.improvement_exceedance_fractions(kernels, threshold))
    rng = np.random.default_rng(20261116)
    counts = rng.poisson(rate, size=years)
    storms = rng.integers(0, storm_count, size=int(counts.sum()))
    depths = np.empty(storms.size)
    for j in range(storm_count):
        selected = np.flatnonzero(storms == j)
        enumerated = kernels.enumerate_basin_average_depths(j)
        depths[selected] = enumerated[rng.integers(0, enumerated.size, size=selected.size)]
    year_of_event = np.repeat(np.arange(years), counts)
    exceeded = np.zeros(years, dtype=bool)
    exceeded[year_of_event[depths > threshold]] = True
    empirical = float(exceeded.mean())
    standard_error = math.sqrt(predicted * (1.0 - predicted) / years)
    assert 0.0 < predicted < 1.0
    assert abs(empirical - predicted) < 5.0 * standard_error
