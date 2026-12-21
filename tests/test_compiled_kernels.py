"""The compiled kernels against the readable Python loops they replace, bit for bit.

These cases drive the kernels through inputs the other tests
reach rarely (tie-heavy and adversarial sorts that hit the heapsort fallback, every branch of the
peak metric, holes and slivers in the clipper, NaN depths in the compensated sum).
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from stochastics._kernels import geometry as compiled_geometry
from stochastics._dotnet import introsort_kernel as compiled_sorting
from stochastics._kernels import transposition as compiled_transposition
from stochastics.geometry.rasterize import _clip_x, _clip_y, _local_signed_area
from stochastics._dotnet.introsort import _intro_sort


def _python_intro_sort(keys: np.ndarray, values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    key_list, value_list = keys.tolist(), values.tolist()
    _intro_sort(key_list, value_list, 0, len(key_list), 2 * (len(key_list).bit_length() - 1 + 1))
    return np.array(key_list), np.array(value_list)


@pytest.mark.parametrize("size", [2, 3, 5, 16, 17, 40, 1000, 5000])
@pytest.mark.parametrize("distinct", [1, 2, 7, 50])
def test_intro_sort_matches_the_python_replay(size, distinct):
    rng = np.random.default_rng(size * 100 + distinct)
    keys = rng.integers(0, distinct, size).astype(np.float64)
    values = np.arange(size, dtype=np.float64)
    expected = _python_intro_sort(keys, values)
    sorted_keys, sorted_values = keys.copy(), values.copy()
    compiled_sorting.intro_sort(sorted_keys, sorted_values, 2 * (size.bit_length() - 1 + 1))
    assert sorted_keys.tobytes() == expected[0].tobytes()
    assert sorted_values.tobytes() == expected[1].tobytes()


@pytest.mark.parametrize("seed", range(40))
def test_intro_sort_numba_and_python_agree_on_random_float_keys_with_ties(seed):
    # Real-valued keys drawn from a small pool (signed zeros, negatives, subnormals, large values) so every span
    # holds ties, at random lengths around the insertion-sort and heapsort thresholds; the values tag positions.
    rng = np.random.default_rng(seed)
    pool = np.array([-0.0, 0.0, -1.5, 2.5, 5e-324, 1e300, -1e-300, 3.0, 3.0 + 2.0 ** -51])
    size = int(rng.choice([2, 3, 4, 16, 17, 18, 33, int(rng.integers(19, 4000))]))
    keys = np.where(rng.random(size) < 0.5, rng.choice(pool, size), np.round(rng.standard_normal(size), 1))
    values = rng.permutation(size).astype(np.float64)
    depth = 2 * (size.bit_length() - 1 + 1) if seed % 4 else int(rng.integers(0, 3))
    key_list, value_list = keys.tolist(), values.tolist()
    _intro_sort(key_list, value_list, 0, size, depth)
    got_keys, got_values = keys.copy(), values.copy()
    compiled_sorting.intro_sort(got_keys, got_values, depth)
    assert got_keys.tobytes() == np.array(key_list).tobytes()
    assert got_values.tobytes() == np.array(value_list).tobytes()
    assert np.all(np.diff(got_keys) >= 0.0)


def test_intro_sort_heapsort_fallback_matches():
    # A zero depth budget forces the heapsort on the whole span; a budget of one forces it below the first split.
    rng = np.random.default_rng(1)
    keys = rng.integers(0, 9, 3000).astype(np.float64)
    values = rng.random(3000)
    for depth in (0, 1, 2):
        key_list, value_list = keys.tolist(), values.tolist()
        _intro_sort(key_list, value_list, 0, len(key_list), depth)
        got_keys, got_values = keys.copy(), values.copy()
        compiled_sorting.intro_sort(got_keys, got_values, depth)
        assert got_keys.tobytes() == np.array(key_list).tobytes()
        assert got_values.tobytes() == np.array(value_list).tobytes()


def _python_peak(record: list[float], step: float, duration: float) -> tuple[float, float]:
    length = len(record)
    steps = min(float(length), duration / step)
    whole = int(math.floor(steps))
    fraction = steps - whole
    total = 0.0
    for i in range(whole):
        total += record[i]
    best, best_start = total, 0.0
    if fraction == 0.0:
        for start in range(1, length - whole + 1):
            total += record[start + whole - 1] - record[start - 1]
            if total > best:
                best, best_start = total, float(start)
    elif whole == 0:
        for start in range(length):
            candidate = fraction * record[start]
            if candidate > best:
                best, best_start = candidate, float(start)
    else:
        for start in range(length - whole):
            candidate = total + fraction * record[start + whole]
            if candidate > best:
                best, best_start = candidate, float(start)
            total += record[start + whole] - record[start]
            candidate = total + fraction * record[start]
            if candidate > best:
                best, best_start = candidate, start + 1 - fraction
    return best, best_start * step


@pytest.mark.parametrize("duration", [0.25, 0.5, 1.0, 2.5, 7.0, 7.75, 23.0, 24.0])
@pytest.mark.parametrize("step", [0.25, 1.0])
def test_find_peak_matches_every_branch(duration, step):
    rng = np.random.default_rng(int(duration * 100 + step * 10))
    record = rng.gamma(0.4, 2.0, 96)
    record[rng.random(96) < 0.3] = 0.0
    best, start, status = compiled_transposition.find_peak(record, record.size, step, duration)
    assert status == compiled_transposition.PEAK_OK
    expected = _python_peak(record.tolist(), step, duration)
    assert (best, start) == expected
    assert np.float64(best).tobytes() == np.float64(expected[0]).tobytes()


def test_find_peak_statuses():
    assert compiled_transposition.find_peak(np.array([1.0, math.nan]), 2, 1.0, 1.0)[2] == 1
    assert compiled_transposition.find_peak(np.array([1.0, -1.0]), 2, 1.0, 1.0)[2] == 1
    assert compiled_transposition.find_peak(np.array([1e308, 1e308]), 2, 1.0, 2.0)[2] == 2
    assert compiled_transposition.find_peak(np.array([1.0, 2.0]), 2, 1e300, 1e-300)[2] == 3


def test_compensated_selected_sum_matches_the_python_loop():
    rng = np.random.default_rng(4)
    depths = np.round(rng.random(5000) * 10.0, 1)
    depths[::97] = math.nan
    mass = rng.random(5000) * 1e-3
    for threshold in (0.0, 2.5, 5.0, 9.9, 20.0):
        for strict in (True, False):
            total = correction = 0.0
            skipped = (depths < threshold) | (depths == threshold) if strict else depths < threshold
            for i in np.flatnonzero(~skipped).tolist():
                adjusted = float(mass[i]) - correction
                following = total + adjusted
                correction = (following - total) - adjusted
                total = following
            got = compiled_transposition.compensated_selected_sum(depths, mass, threshold, strict)
            assert np.float64(got).tobytes() == np.float64(total).tobytes()


def _python_cell_areas(rings, min_row, max_row, min_column, max_column, ox, oy, cw, ch, cell_local):
    areas = np.zeros((max_row - min_row + 1, max_column - min_column + 1))
    for column in range(min_column, max_column + 1):
        cell_min_x = ox + column * cw
        cell_max_x = ox + (column + 1) * cw if cell_local else cell_min_x + cw
        for row in range(min_row, max_row + 1):
            cell_min_y = oy + row * ch
            cell_max_y = oy + (row + 1) * ch if cell_local else cell_min_y + ch
            clipped = 0.0
            for xs, ys in rings:
                if len(xs) < 3:
                    continue
                bx, by = _clip_x(xs, ys, cell_min_x, True)
                bx, by = _clip_x(bx, by, cell_max_x, False)
                cx, cy = _clip_y(bx, by, cell_min_y, True)
                cx, cy = _clip_y(cx, cy, cell_max_y, False)
                if cell_local:
                    clipped += _local_signed_area(cx, cy, cell_min_x, cell_min_y)
                else:
                    clipped += _local_signed_area(cx, cy, 0.0, 0.0)
            if cell_local:
                clipped /= (cell_max_x - cell_min_x) * (cell_max_y - cell_min_y)
            areas[row - min_row, column - min_column] = clipped
    return areas


@pytest.mark.parametrize("cell_local", [True, False])
def test_clipped_fractions_match_the_python_clipper(cell_local):
    rng = np.random.default_rng(12)
    angles = np.sort(rng.random(301)) * 2.0 * math.pi
    radii = 5.0 + 3.0 * rng.random(301)
    outer = ((10.3 + radii * np.cos(angles)).tolist(), (9.7 + radii * np.sin(angles)).tolist())
    hole_angles = np.linspace(2.0 * math.pi, 0.0, 40, endpoint=False)
    hole = ((10.0 + 2.0 * np.cos(hole_angles)).tolist(), (10.0 + 2.0 * np.sin(hole_angles)).tolist())
    sliver = ([3.0, 3.0000001, 3.00000005], [3.0, 3.0, 18.0])
    degenerate = ([1.0, 2.0], [1.0, 2.0])
    rings = [outer, hole, sliver, degenerate]
    expected = _python_cell_areas(rings, 0, 19, 0, 20, 0.25, -0.5, 1.0, 1.0, cell_local)
    offsets = np.cumsum([0] + [len(r[0]) for r in rings]).astype(np.int64)
    xs = np.concatenate([np.array(r[0]) for r in rings])
    ys = np.concatenate([np.array(r[1]) for r in rings])
    got = compiled_geometry.clipped_fractions(xs, ys, offsets, 0, 19, 0, 20, 0.25, -0.5, 1.0, 1.0, cell_local)
    assert got.tobytes() == expected.tobytes()


@pytest.mark.parametrize("duration", [1.0, 5.0, 5.5, 0.5, 12.0])
def test_peak_depth_table_matches_the_per_pair_hyetograph_loop(duration):
    from datetime import datetime

    from stochastics.catalog import CatalogStorm, StormCatalog
    from stochastics.geometry import CellWeightMask, Grid, valid_placements
    from stochastics.transposition.depth_table import TranspositionDepthTable
    from stochastics.transposition.kernels import ResponseKernels

    rng = np.random.default_rng(int(duration * 10))
    grid = Grid(0.0, 0.0, 1.0, 1.0, rows=14, columns=15, crs="T")
    storms = []
    for j in range(4):
        block = rng.gamma(0.5, 2.0, size=(12, 9 + j % 2, 10)).astype(np.float32)
        block[rng.random(block.shape) < 0.4] = 0.0
        storms.append(CatalogStorm(block, j % 3, 1 + j % 2, 1.0, datetime(2000, 1, 1 + j), 3, 3,
                                   float(block.sum(axis=0).mean()), 10.0 + j))
    catalog = StormCatalog(grid, storms, 40.0, 12.0, 1.0)
    cells = np.array([16, 17, 31, 32, 33, 47], dtype=np.int64)
    weights = np.array([0.3, 1.0, 1.0, 0.7, 1.0, 0.45])
    watershed = CellWeightMask(grid, cells, weights, float(weights.sum()))
    domain = CellWeightMask(grid, np.arange(grid.cell_count), np.ones(grid.cell_count), float(grid.cell_count))
    kernels = ResponseKernels(catalog, watershed, valid_placements(watershed, domain)).prepare()
    table = TranspositionDepthTable.create(kernels, duration)
    pair = 0
    for j, storm in enumerate(catalog.storms):
        buffer = np.zeros(storm.steps)
        for placement in kernels.valid_placements(j).tolist():
            kernels.write_basin_average_hyetograph(j, placement, buffer)
            depth, start = _python_peak(buffer.tolist(), storm.step_hours, duration)
            assert np.float64(table.depths[pair]).tobytes() == np.float64(depth).tobytes()
            assert table.peak_start_hours[pair] == start
            pair += 1
    assert pair == table.pair_count > 0


def test_enumeration_sweep_matches_the_per_storm_python_path():
    from datetime import datetime

    from stochastics.catalog import CatalogStorm, StormCatalog
    from stochastics.geometry import CellWeightMask, Grid, valid_placements
    from stochastics.transposition.enumeration import TranspositionEnumeration, _best_pair, _sort_segment
    from stochastics.transposition.kernels import ResponseKernels

    rng = np.random.default_rng(31)
    grid = Grid(0.0, 0.0, 1.0, 1.0, rows=16, columns=17, crs="T")
    storms = []
    for j in range(6):
        block = np.round(rng.gamma(0.5, 2.0, size=(5, 8 + j % 3, 9 + j % 2)), 1).astype(np.float32)
        block[rng.random(block.shape) < 0.5] = 0.0
        storms.append(CatalogStorm(block, j % 4, j % 3, 1.0, datetime(2000, 1, 1 + j), 3, 3,
                                   float(block.sum(axis=0).mean()), 10.0 + j))
    storms.append(CatalogStorm(np.zeros((5, 2, 2), dtype=np.float32), 0, 0, 1.0, datetime(2001, 1, 1), 0, 0, 0.0, 9.0))
    catalog = StormCatalog(grid, storms, 40.0, 5.0, 1.0)
    cells = np.array([19, 20, 36, 37, 38], dtype=np.int64)
    weights = np.array([0.5, 1.0, 1.0, 0.25, 1.0])
    watershed = CellWeightMask(grid, cells, weights, float(weights.sum()))
    domain = CellWeightMask(grid, np.arange(grid.cell_count), np.ones(grid.cell_count), float(grid.cell_count))
    kernels = ResponseKernels(catalog, watershed, valid_placements(watershed, domain)).prepare()
    enumeration = TranspositionEnumeration.enumerate(kernels)
    offsets = enumeration.segment_offsets
    for j in range(len(storms)):
        depths = kernels.enumerate_basin_average_depths(j)
        placements = kernels.valid_placements(j)
        expected_depths, expected_placements = _sort_segment(depths, placements)
        start, stop = int(offsets[j]), int(offsets[j + 1])
        assert enumeration.sorted_depths[start:stop].tobytes() == expected_depths.tobytes()
        assert enumeration.sorted_placements[start:stop].tolist() == expected_placements.tolist()
        best, best_placement = _best_pair(depths, placements)
        assert np.float64(enumeration.per_storm_best_depths[j]).tobytes() == np.float64(best).tobytes()
        assert int(enumeration.per_storm_best_placements[j]) == best_placement
    assert kernels.storms_without_placements == (6,)


def test_concurrent_catalog_fingerprints_equal_the_sequential_ones(monkeypatch):
    from datetime import datetime

    from stochastics.catalog import CatalogStorm, StormCatalog
    from stochastics.catalog import catalog as catalog_module
    from stochastics.geometry import Grid

    rng = np.random.default_rng(8)
    grid = Grid(0.0, 0.0, 1.0, 1.0, rows=12, columns=12, crs="T")
    storms = [CatalogStorm(rng.random((6, 5, 4)).astype(np.float32), j, j, 1.0, datetime(2000, 1, 1 + j), j, j,
                           1.0, 10.0 + j) for j in range(5)]
    sequential = StormCatalog(grid, storms, 40.0, 6.0, 1.0, climatology_adjustment=rng.random(144) + 0.5)
    monkeypatch.setattr(catalog_module, "_CONCURRENT_FINGERPRINT_BYTES", 0)
    concurrent = StormCatalog(grid, storms, 40.0, 6.0, 1.0, climatology_adjustment=sequential.climatology_adjustment)
    assert concurrent.content_fingerprint == sequential.content_fingerprint
    assert concurrent.rainfall_fingerprint == sequential.rainfall_fingerprint


def test_parallel_kernels_are_safe_and_bit_identical_from_many_threads():
    # Under numba's workqueue layer two threads inside parallel regions abort the process; the
    # process-wide lock makes concurrent callers take turns, and the results cannot depend on that.
    from concurrent.futures import ThreadPoolExecutor

    from stochastics._kernels import PARALLEL_LOCK

    rng = np.random.default_rng(17)
    collapsed = rng.random(200 * 210)
    rows = rng.integers(0, 20, 300)
    columns = rng.integers(0, 20, 300)
    weighted = rng.random(300)
    row_offsets = rng.integers(0, 180, 5000)
    column_offsets = rng.integers(0, 190, 5000)
    expected = np.empty(5000)
    compiled_transposition.basin_average_depths(collapsed, weighted, rows, columns, row_offsets, column_offsets, 210,
                                                1.5, 7.0, expected)

    def run(_):
        out = np.empty(5000)
        compiled_transposition.basin_average_depths(collapsed, weighted, rows, columns, row_offsets, column_offsets,
                                                    210, 1.5, 7.0, out)
        values = np.ones(300_000, dtype=np.float32)
        values[123_456] = -1.0
        return out, compiled_transposition.first_invalid_depth(values)

    with ThreadPoolExecutor(max_workers=8) as executor:
        results = list(executor.map(run, range(32)))
    assert all(out.tobytes() == expected.tobytes() and first == 123_456 for out, first in results)
    assert not PARALLEL_LOCK.locked()


def test_parallel_kernels_from_many_threads_under_the_workqueue_layer():
    # The layer numba falls back to without OpenMP or TBB; forcing it here covers every platform.
    import os
    import subprocess
    import sys

    script = ("import numpy as np, numba\n"
              "from concurrent.futures import ThreadPoolExecutor\n"
              "from stochastics._kernels.transposition import first_invalid_depth\n"
              "values = np.ones(2_000_000, dtype=np.float32); values[1_999_000] = np.nan\n"
              "with ThreadPoolExecutor(8) as executor:\n"
              "    found = set(executor.map(lambda _: int(first_invalid_depth(values)), range(48)))\n"
              "assert numba.threading_layer() == 'workqueue', numba.threading_layer()\n"
              "print(sorted(found))\n")
    env = dict(os.environ, NUMBA_THREADING_LAYER="workqueue")
    completed = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, env=env, timeout=600)
    assert completed.returncode == 0, completed.stderr
    assert completed.stdout.strip() == "[1999000]"


def test_the_fragility_segment_inverse_matches_its_python_loop():
    # Arrange: three modes over six segments, deviates read on both sides, jumps and flat stretches included.
    from stochastics._kernels import fragility as compiled_fragility

    rng = np.random.default_rng(31)
    loads = np.cumsum(rng.uniform(0.5, 3.0, size=7))
    start = np.sort(rng.uniform(0.0, 0.6, size=(3, 6)), axis=1)
    end = np.minimum(start + rng.uniform(0.0, 0.3, size=(3, 6)), 1.0)
    end[1, 2] = start[1, 2]
    count = 1500
    segment = rng.integers(0, 6, size=count)
    target = rng.random(count)
    upper = target > 0.5
    arguments = (target, 1.0 - target, upper, segment, start, end, loads, 2.0 ** -50, 12)
    compiled, replayed = np.empty(count), np.empty(count)
    # Act
    compiled_fragility.de_morgan_segment_inverse(*arguments, compiled)
    compiled_fragility.de_morgan_segment_inverse.py_func(*arguments, replayed)
    # Assert
    assert compiled.tobytes() == replayed.tobytes()
    assert np.all((compiled >= loads[segment]) & (compiled <= loads[segment + 1]))
