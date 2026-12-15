"""``TranspositionEnumeration``: segment completeness, best pairs, the exceedance ladder, snap and bound evaluators.

Covers the module's behaviour on
its five-storm fixture (non-uniform exposure years, mixed footprints): the pair count equals the
sum of the placement-set sizes, each segment ascends with every depth bitwise equal to the scalar
kernel, the per-storm best products equal the strictly-greater scan in placement order (the
credible-range diagnostics sweep, which the analyzer implements; the brute-force scan stands in
for it here) with the maximum the geometric ceiling, the ladder equals a direct recount at 1e-12
with exact pair counts, and the snap and bound evaluators split segments by value. The restored-array constructor and the vectorized ladder are
checked bitwise against the sweep instead. The hand-value tests of the pooled step function and
the flat-tail onset come from the predecessor package's enumeration tests.
"""

from __future__ import annotations

import math
from datetime import datetime

import numpy as np
import pytest

from stochastics.catalog import CatalogStorm, StormCatalog
from stochastics.geometry import CellWeightMask, Grid, valid_placements
from pynumerics.distributions import standard_z
from stochastics.transposition import enumeration
from stochastics.transposition.enumeration import TranspositionEnumeration
from stochastics.transposition.kernels import ResponseKernels

GRID = Grid(0.0, 0.0, 1.0, 1.0, rows=6, columns=7, crs="TEST")


def make_block(steps: int, rows: int, columns: int, phase: float) -> np.ndarray:
    """A deterministic positive float32 block."""
    length = steps * rows * columns
    values = np.array([0.6 + 0.5 * math.sin(0.7 * i + phase) for i in range(length)], dtype=np.float32)
    return values.reshape(steps, rows, columns)


def make_catalog() -> StormCatalog:
    """Five storms with non-uniform exposure years and mixed footprints."""
    storms = [
        CatalogStorm(make_block(2, 6, 7, 0.0), 0, 0, 1.0, datetime(1998, 5, 1), 2, 2, 6.0, 40.0),
        CatalogStorm(make_block(3, 4, 5, 1.3), 1, 1, 1.0, datetime(2001, 9, 1), 3, 3, 9.0, 150.0),
        CatalogStorm(make_block(2, 6, 7, 2.1), 0, 0, 1.0, datetime(2005, 6, 1), 2, 3, 3.0, 40.0),
        CatalogStorm(make_block(2, 5, 6, 0.4), 0, 0, 1.0, datetime(2010, 8, 1), 2, 2, 12.0, 33.0),
        CatalogStorm(make_block(2, 6, 7, 3.0), 0, 0, 1.0, datetime(2015, 4, 1), 3, 2, 1.5, 12.0),
    ]
    return StormCatalog(GRID, storms, 40.0, 72.0, 24.0)


def make_watershed() -> CellWeightMask:
    """The four-cell unit-weight watershed."""
    cells = [GRID.flat_index(2, 2), GRID.flat_index(2, 3), GRID.flat_index(3, 2), GRID.flat_index(3, 3)]
    return CellWeightMask(GRID, cells, [1.0] * 4, 4.0)


def make_domain() -> CellWeightMask:
    """The full-grid unit-weight domain."""
    return CellWeightMask(GRID, range(GRID.cell_count), [1.0] * GRID.cell_count, float(GRID.cell_count))


@pytest.fixture(scope="module")
def kernels() -> ResponseKernels:
    """Prepared kernels over the shared fixture."""
    return ResponseKernels(make_catalog(), make_watershed(), valid_placements(make_watershed(), make_domain())).prepare()


@pytest.fixture(scope="module")
def sweep(kernels: ResponseKernels) -> TranspositionEnumeration:
    """The enumeration of the shared fixture."""
    return TranspositionEnumeration.enumerate(kernels)


def _bits(value: float) -> bytes:
    return np.float64(value).tobytes()


def test_enumerate_segments_complete_sorted_and_exact(kernels: ResponseKernels, sweep: TranspositionEnumeration) -> None:
    catalog = kernels.catalog
    expected_pairs = sum(kernels.valid_placements(j).size for j in range(len(catalog.storms)))
    assert sweep.pair_count == expected_pairs
    assert sweep.segment_offsets.shape == (len(catalog.storms) + 1,)
    assert sweep.catalog is catalog
    for j in range(len(catalog.storms)):
        depths, placements = sweep.segment(j)
        valid = kernels.valid_placements(j)
        assert depths.size == placements.size == valid.size
        assert np.all(np.diff(depths) >= 0.0)
        for depth, placement in zip(depths, placements):
            assert _bits(depth) == _bits(kernels.basin_average_depth(j, int(placement), 1.0))
        assert sorted(placements.tolist()) == valid.tolist()
    for array in (sweep.sorted_depths, sweep.sorted_placements, sweep.segment_offsets, sweep.per_storm_best_depths,
                  sweep.per_storm_best_placements, sweep.exposure_rates):
        assert not array.flags.writeable


def test_enumerate_best_products_match_the_strictly_greater_scan(kernels: ResponseKernels, sweep: TranspositionEnumeration) -> None:
    ceiling = -math.inf
    for j in range(len(kernels.catalog.storms)):
        placements = kernels.valid_placements(j)
        best = -math.inf
        best_placement = -1
        for placement in placements:
            depth = kernels.basin_average_depth(j, int(placement), 1.0)
            if depth > best:
                best, best_placement = depth, int(placement)
        assert _bits(sweep.per_storm_best_depths[j]) == _bits(best)
        assert sweep.per_storm_best_placements[j] == best_placement
        assert sweep.segment_offsets[j + 1] - sweep.segment_offsets[j] == placements.size
        ceiling = max(ceiling, best)
    assert _bits(sweep.max_depth) == _bits(ceiling)


def test_exceedance_ladder_matches_direct_recount(kernels: ResponseKernels, sweep: TranspositionEnumeration) -> None:
    catalog = kernels.catalog
    for k in range(25):
        z = sweep.min_depth + (sweep.max_depth - sweep.min_depth) * (k - 1) / 22.0
        direct_mass = 0.0
        direct_count = 0
        for j in range(len(catalog.storms)):
            placements = kernels.valid_placements(j)
            above = sum(1 for p in placements if kernels.basin_average_depth(j, int(p), 1.0) >= z)
            direct_count += above
            direct_mass += 1.0 / catalog.storms[j].exposure_years * above / placements.size
        direct_mass /= catalog.exposure_sum
        assert sweep.pairs_at_or_above(z) == direct_count
        assert sweep.exceedance_mass(z) == pytest.approx(direct_mass, rel=1e-12, abs=1e-300)
    assert sweep.exceedance_mass(-math.inf) == pytest.approx(1.0, abs=1e-12)
    assert sweep.exceedance_mass(sweep.max_depth * 1.5) == 0.0


def test_vectorized_ladder_is_bitwise_the_scalar_one(sweep: TranspositionEnumeration) -> None:
    thresholds = np.concatenate([[-math.inf, 0.0, math.inf, math.nan], sweep.sorted_depths[::7],
                                 sweep.sorted_depths[1::5] * 1.0000001])
    vector = sweep.exceedance_masses(thresholds)
    for threshold, mass in zip(thresholds, vector):
        assert _bits(mass) == _bits(sweep.exceedance_mass(float(threshold)))
    with pytest.raises(ValueError, match="one-dimensional"):
        sweep.exceedance_masses(np.zeros((2, 2)))


def test_restored_arrays_reproduce_the_sweep(kernels: ResponseKernels, sweep: TranspositionEnumeration) -> None:
    restored = TranspositionEnumeration(kernels.catalog, sweep.segment_offsets, sweep.sorted_depths,
                                        sweep.sorted_placements, sweep.per_storm_best_depths,
                                        sweep.per_storm_best_placements)
    assert restored.sorted_depths.tobytes() == sweep.sorted_depths.tobytes()
    assert restored.sorted_placements.tobytes() == sweep.sorted_placements.tobytes()
    assert _bits(restored.min_depth) == _bits(sweep.min_depth) and _bits(restored.max_depth) == _bits(sweep.max_depth)
    assert restored.exposure_rates.tolist() == [1.0 / s.exposure_years for s in kernels.catalog.storms]
    for z in sweep.sorted_depths[::3]:
        assert _bits(restored.exceedance_mass(float(z))) == _bits(sweep.exceedance_mass(float(z)))
    assert "pairs=" in repr(restored)


def test_snap_and_bound_evaluators(kernels: ResponseKernels, sweep: TranspositionEnumeration) -> None:
    assert _bits(sweep.min_depth) == _bits(float(np.min(sweep.sorted_depths)))
    assert _bits(sweep.max_depth) == _bits(float(np.max(sweep.sorted_depths)))
    existing = float(sweep.sorted_depths[sweep.pair_count // 2])
    assert _bits(sweep.smallest_depth_at_or_above(existing)) == _bits(existing)
    assert math.isinf(sweep.smallest_depth_at_or_above(math.nextafter(sweep.max_depth, math.inf)))
    z = 0.5 * (sweep.min_depth + sweep.max_depth)
    for j in range(len(kernels.catalog.storms)):
        depths, _ = sweep.segment(j)
        manual = int(np.sum(depths >= z))
        assert sweep.count_at_or_above(j, z) == manual
        assert sweep.lower_bound(j, z) == sweep.segment_offsets[j + 1] - manual
    assert sweep.lower_bound(0, math.nan) == sweep.segment_offsets[0]
    assert sweep.count_at_or_above(0, math.nan) == sweep.segment_offsets[1] - sweep.segment_offsets[0]


def test_enumerate_argument_matrix(kernels: ResponseKernels) -> None:
    with pytest.raises(TypeError, match="kernels"):
        TranspositionEnumeration.enumerate(None)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="kernels"):
        enumeration.enumerate_depths(None)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="catalog"):
        TranspositionEnumeration(None, [0], [], [], [], [])  # type: ignore[arg-type]
    catalog = kernels.catalog
    with pytest.raises(ValueError, match="segment_offsets"):
        TranspositionEnumeration(catalog, [0, 1], [1.0], [0], [1.0] * 5, [0] * 5)
    with pytest.raises(ValueError, match="length 2"):
        TranspositionEnumeration(catalog, [0, 1, 1, 1, 1, 2], [1.0], [0], [1.0] * 5, [0] * 5)
    with pytest.raises(ValueError, match="best_depths"):
        TranspositionEnumeration(catalog, [0, 1, 1, 1, 1, 2], [1.0, 2.0], [0, 1], [1.0], [0])


def test_enumerate_prepares_unprepared_kernels() -> None:
    fresh = ResponseKernels(make_catalog(), make_watershed(), valid_placements(make_watershed(), make_domain()))
    assert not fresh.is_prepared
    sweep = TranspositionEnumeration.enumerate(fresh)
    assert fresh.is_prepared and sweep.pair_count > 0


def test_ties_sort_by_placement_and_the_first_attainer_wins() -> None:
    grid = Grid(0.0, 0.0, 1.0, 1.0, rows=1, columns=4, crs="T")
    storm = CatalogStorm(np.array([[[2.0, 1.0, 2.0, 1.0]]], dtype=np.float32), 0, 0, 1.0, datetime(2000, 1, 1),
                         0, 0, 2.0, 40.0)
    catalog = StormCatalog(grid, [storm], 40.0, 72.0, 24.0)
    watershed = CellWeightMask(grid, [0], [1.0], 1.0)
    kernels = ResponseKernels(catalog, watershed, valid_placements(watershed, CellWeightMask(grid, range(4), [1.0] * 4, 4.0)))
    sweep = TranspositionEnumeration.enumerate(kernels)
    assert sweep.sorted_depths.tolist() == [1.0, 1.0, 2.0, 2.0]
    assert sweep.sorted_placements.tolist() == [1, 3, 0, 2]
    assert sweep.per_storm_best_placements.tolist() == [0] and sweep.per_storm_best_depths.tolist() == [2.0]
    assert sweep.smallest_depth_at_or_above(1.5) == 2.0 and sweep.pairs_at_or_above(2.0) == 2


def test_nan_depths_sort_first_and_never_win() -> None:
    grid = Grid(0.0, 0.0, 1.0, 1.0, rows=1, columns=3, crs="T")
    storm = CatalogStorm(np.array([[[math.nan, 1.0, 3.0]]], dtype=np.float32), 0, 0, 1.0, datetime(2000, 1, 1),
                         0, 0, 2.0, 40.0)
    catalog = StormCatalog(grid, [storm], 40.0, 72.0, 24.0)
    watershed = CellWeightMask(grid, [0], [1.0], 1.0)
    kernels = ResponseKernels(catalog, watershed, valid_placements(watershed, CellWeightMask(grid, range(3), [1.0] * 3, 3.0)))
    sweep = TranspositionEnumeration.enumerate(kernels)
    assert math.isnan(sweep.sorted_depths[0]) and sweep.sorted_depths[1:].tolist() == [1.0, 3.0]
    assert sweep.sorted_placements.tolist() == [0, 1, 2]
    assert sweep.per_storm_best_depths.tolist() == [3.0] and sweep.per_storm_best_placements.tolist() == [2]
    assert math.isnan(sweep.min_depth) and sweep.max_depth == 3.0


def test_storm_without_placements_has_an_empty_segment() -> None:
    tiny = CatalogStorm(np.ones((1, 1, 1), dtype=np.float32), 0, 0, 1.0, datetime(2002, 1, 1), 0, 0, 1.0, 40.0)
    wide = CatalogStorm(make_block(1, 6, 7, 0.0), 0, 0, 1.0, datetime(2003, 1, 1), 0, 0, 1.0, 40.0)
    catalog = StormCatalog(GRID, [tiny, wide], 40.0, 72.0, 24.0)
    kernels = ResponseKernels(catalog, make_watershed(), valid_placements(make_watershed(), make_domain()))
    sweep = TranspositionEnumeration.enumerate(kernels)
    assert sweep.segment_offsets.tolist()[:2] == [0, 0]
    assert math.isnan(sweep.per_storm_best_depths[0]) and sweep.per_storm_best_placements[0] == -1
    assert sweep.count_at_or_above(0, 0.0) == 0 and sweep.exceedance_mass(-math.inf) == pytest.approx(0.5)


# -- the strip world of the predecessor package's enumeration tests -------------------------------------

@pytest.fixture(scope="module")
def strip_world() -> ResponseKernels:
    """A 1 by 4 strip: a one-cell watershed, two storms with 4 and 2 valid placements."""
    grid = Grid(0.0, 0.0, 1.0, 1.0, rows=1, columns=4, crs="TEST")
    storm_a = CatalogStorm(np.array([[[1.0, 2.0, 3.0, 4.0]]], dtype=np.float32), 0, 0, 1.0, datetime(2000, 6, 1),
                           0, 3, 4.0, 40.0)
    storm_b = CatalogStorm(np.array([[[10.0, 20.0]]], dtype=np.float32), 0, 1, 1.0, datetime(2001, 6, 1),
                           0, 2, 20.0, 40.0)
    catalog = StormCatalog(grid, [storm_a, storm_b], 40.0, 72.0, 24.0)
    watershed = CellWeightMask(grid, [0], [1.0], 1.0)
    domain = CellWeightMask(grid, range(4), [1.0] * 4, 4.0)
    return ResponseKernels(catalog, watershed, valid_placements(watershed, domain)).prepare()


def test_enumerate_depths_matches_hand_values(strip_world: ResponseKernels) -> None:
    depths, placements = enumeration.enumerate_depths(strip_world)
    assert [len(d) for d in depths] == [4, 2]
    np.testing.assert_array_equal(placements[0], np.array([0, 1, 2, 3]))
    np.testing.assert_array_equal(placements[1], np.array([1, 2]))
    np.testing.assert_array_equal(depths[0], np.array([1.0, 2.0, 3.0, 4.0]))
    np.testing.assert_array_equal(depths[1], np.array([10.0, 20.0]))
    subset, _ = enumeration.enumerate_depths(strip_world, [1])
    assert len(subset) == 1 and subset[0].tolist() == [10.0, 20.0]


def test_enumerate_depths_matches_scalar_kernel_loop(strip_world: ResponseKernels) -> None:
    depths, placements = enumeration.enumerate_depths(strip_world)
    for j, (values, cells) in enumerate(zip(depths, placements)):
        direct = np.array([strip_world.basin_average_depth(j, int(p), 1.0) for p in cells])
        np.testing.assert_array_equal(values, direct)


def test_pair_weights_sum_to_one(strip_world: ResponseKernels) -> None:
    _, placements = enumeration.enumerate_depths(strip_world)
    counts = np.array([len(p) for p in placements])
    weights = enumeration.pair_weights(counts)
    np.testing.assert_allclose(weights, [1.0 / 8.0, 1.0 / 4.0])
    assert float(np.sum(weights * counts)) == pytest.approx(1.0, abs=1e-15)
    with pytest.raises(ValueError, match="positive counts"):
        enumeration.pair_weights(np.array([0, 2]))
    with pytest.raises(ValueError, match="parallel"):
        enumeration.pair_weights(counts, np.array([1.0]))


def test_pooled_exceedance_hand_values(strip_world: ResponseKernels) -> None:
    depths, placements = enumeration.enumerate_depths(strip_world)
    weights = enumeration.pair_weights(np.array([len(p) for p in placements]))
    z_desc, cumw = enumeration.pooled_exceedance(depths, weights)
    np.testing.assert_array_equal(z_desc, np.array([20.0, 10.0, 4.0, 3.0, 2.0, 1.0]))
    np.testing.assert_allclose(cumw, np.array([0.25, 0.5, 0.625, 0.75, 0.875, 1.0]), rtol=0, atol=1e-15)


def test_step_functions_invert_each_other(strip_world: ResponseKernels) -> None:
    depths, placements = enumeration.enumerate_depths(strip_world)
    weights = enumeration.pair_weights(np.array([len(p) for p in placements]))
    z_desc, cumw = enumeration.pooled_exceedance(depths, weights)
    queries = np.array([25.0, 20.0, 10.5, 4.0, 0.5])
    np.testing.assert_allclose(enumeration.step_exceedance(z_desc, cumw, queries),
                               np.array([0.0, 0.25, 0.25, 0.625, 1.0]), rtol=0, atol=1e-15)
    targets = np.array([0.2, 0.25, 0.6, 1.0, 1.1])
    quantiles = enumeration.step_quantile(z_desc, cumw, targets)
    np.testing.assert_array_equal(quantiles[:4], np.array([20.0, 20.0, 4.0, 1.0]))
    assert np.isnan(quantiles[4])


def test_ladder_agrees_with_the_pooled_step_function(strip_world: ResponseKernels) -> None:
    depths, placements = enumeration.enumerate_depths(strip_world)
    weights = enumeration.pair_weights(np.array([len(p) for p in placements]))
    z_desc, cumw = enumeration.pooled_exceedance(depths, weights)
    sweep = TranspositionEnumeration.enumerate(strip_world)
    queries = np.array([25.0, 20.0, 10.5, 4.0, 0.5])
    np.testing.assert_allclose(sweep.exceedance_masses(queries), enumeration.step_exceedance(z_desc, cumw, queries),
                               rtol=1e-12, atol=0.0)


def test_select_depth_grid_snaps_to_enumerated_depths(strip_world: ResponseKernels) -> None:
    depths, placements = enumeration.enumerate_depths(strip_world)
    weights = enumeration.pair_weights(np.array([len(p) for p in placements]))
    z_desc, cumw = enumeration.pooled_exceedance(depths, weights)
    grid = enumeration.select_depth_grid(z_desc, cumw, top_rungs=2, shallow_nodes=4, s_limit=1.0)
    assert set(grid.tolist()) <= set(z_desc.tolist())
    assert grid[0] == 20.0 and grid[1] == 10.0
    assert np.all(np.diff(grid) < 0)


def test_flat_tail_slopes_use_the_as241_quantile() -> None:
    assert standard_z(0.5) == 0.0
    assert standard_z(0.975) == pytest.approx(1.959963984540054, abs=1e-8)


def test_storm_index_is_range_checked(sweep: TranspositionEnumeration) -> None:
    for call in (lambda: sweep.segment(-1), lambda: sweep.lower_bound(5, 0.0), lambda: sweep.count_at_or_above(-1, 0.0)):
        with pytest.raises(ValueError, match="storm_index"):
            call()


def test_restored_segments_must_ascend(kernels: ResponseKernels, sweep: TranspositionEnumeration) -> None:
    depths = np.array(sweep.sorted_depths)
    depths[0], depths[1] = depths[1], depths[0]
    if depths[0] != depths[1]:
        with pytest.raises(ValueError, match="ascend"):
            TranspositionEnumeration(kernels.catalog, sweep.segment_offsets, depths, sweep.sorted_placements,
                                     sweep.per_storm_best_depths, sweep.per_storm_best_placements)
    trailing_nan = np.array(sweep.sorted_depths)
    trailing_nan[int(sweep.segment_offsets[1]) - 1] = math.nan
    with pytest.raises(ValueError, match="ascend"):
        TranspositionEnumeration(kernels.catalog, sweep.segment_offsets, trailing_nan, sweep.sorted_placements,
                                 sweep.per_storm_best_depths, sweep.per_storm_best_placements)


def test_zero_exposure_years_give_an_infinite_rate_not_an_error() -> None:
    grid = Grid(0.0, 0.0, 1.0, 1.0, rows=1, columns=2, crs="T")
    storm = CatalogStorm(np.array([[[1.0, 2.0]]], dtype=np.float32), 0, 0, 1.0, datetime(2000, 1, 1), 0, 0, 1.0, 0.0)
    catalog = StormCatalog(grid, [storm], 40.0, 72.0, 24.0)
    watershed = CellWeightMask(grid, [0], [1.0], 1.0)
    kernels = ResponseKernels(catalog, watershed, valid_placements(watershed, CellWeightMask(grid, [0, 1], [1.0, 1.0], 2.0)))
    assert TranspositionEnumeration.enumerate(kernels).exposure_rates.tolist() == [math.inf]
