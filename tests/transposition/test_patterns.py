"""``find_peak`` and the historic storm patterns: hand-integrated windows, ranking, extraction, guards.

Covers the module's behaviour (both families
of fractional-window endpoints, earliest ties, invalid inputs),
the ``RainfallDurationMetrics`` verification (direct interval-overlap integration of every endpoint
candidate over four steps and nine durations, with the metric unit scaling),
``HistoricStormPatterns`` (the maximum-depth ranking against a brute-force maximum with the
earliest placement on ties, the native ranking skipping uncovered storms, extraction equal to the
kernel output bit for bit with the entry name, interval and start, the explicit-selection overload,
the guards) and the ``HistoricStormPatterns`` verification (a seeded ten-storm catalog against an
independent triple-loop reference over the float32 blocks).
"""

from __future__ import annotations

import math
from datetime import datetime, timedelta

import numpy as np
import pytest

from stochastics.catalog import CatalogStorm, StormCatalog
from stochastics.geometry import CellWeightMask, Grid, valid_placements
from stochastics.random import MersenneTwister
from stochastics.transposition.kernels import ResponseKernels
from stochastics.transposition.patterns import (
    ALGORITHM_VERSION,
    HISTORIC_PLACEMENTS,
    SUPPORTED_INTERVALS,
    HistoricStormPattern,
    HistoricStormSelection,
    extract_historic_patterns,
    find_peak,
    rank_historic_storms,
    time_interval_of,
)

# -- RainfallDurationMetrics ---------------------------------------------------------------------


def test_find_peak_fractional_windows_exact_depth_and_start() -> None:
    assert find_peak([0.0, 10.0, 8.0, 0.0], 1.0, 1.5) == pytest.approx((14.0, 1.0), abs=1e-14)
    assert find_peak([0.0, 8.0, 10.0, 0.0], 1.0, 1.5) == pytest.approx((14.0, 1.5), abs=1e-14)
    assert find_peak([2.0, 8.0, 8.0], 2.0, 0.5) == pytest.approx((2.0, 2.0), abs=1e-14)
    depth, start = find_peak([6.0, 4.0, 0.0, 5.0, 4.0], 1.0, 2.0)
    assert depth == pytest.approx(10.0, abs=1e-14) and start == 0.0
    assert ALGORITHM_VERSION == "piecewise-constant-peak-v1"


def test_find_peak_invalid_inputs_throw() -> None:
    with pytest.raises(ValueError, match="finite and non-negative"):
        find_peak([1.0, math.nan], 1.0, 1.0)
    with pytest.raises(ValueError, match="finite and non-negative"):
        find_peak([1.0, math.inf], 1.0, 1.0)
    with pytest.raises(ValueError, match="finite and non-negative"):
        find_peak([-1.0], 1.0, 1.0)
    with pytest.raises(ValueError, match="duration_hours"):
        find_peak([1.0], 1.0, 2.0)
    with pytest.raises(ValueError, match="step_hours"):
        find_peak([1.0], math.nan, 1.0)
    with pytest.raises(ValueError, match="step_hours"):
        find_peak([1.0], 0.0, 1.0)
    with pytest.raises(ValueError, match="duration_hours"):
        find_peak([1.0], 1.0, 0.0)
    with pytest.raises(ValueError, match="record is required"):
        find_peak([], 1.0, 1.0)
    with pytest.raises(ValueError, match="one-dimensional"):
        find_peak([[1.0]], 1.0, 1.0)
    assert find_peak(np.zeros(3), 1.0, 2.5)[0] == 0.0


def test_find_peak_overflow_raises() -> None:
    with pytest.raises(ValueError, match="numeric range"):
        find_peak([1.7e308, 1.7e308], 1.0, 2.0)


@pytest.mark.parametrize("step", [0.25, 0.3, 1.0, 2.0])
@pytest.mark.parametrize("duration_steps", [0.1, 0.5, 1.0, 1.5, 2.25, 3.9, 4.0, 5.1, 9.0])
def test_find_peak_direct_interval_integration(step: float, duration_steps: float) -> None:
    depths = [0.0, 3.0, 1.0, 8.0, 0.0, 5.0, 2.0, 9.0, 0.0]
    duration = step * duration_steps
    expected = 0.0
    for boundary in range(len(depths) + 1):
        for start in (boundary * step, boundary * step - duration):
            if start < 0.0 or start + duration > len(depths) * step:
                continue
            value = 0.0
            for cell, depth in enumerate(depths):
                overlap = max(0.0, min(start + duration, (cell + 1) * step) - max(start, cell * step))
                value += depth * overlap / step
            expected = max(expected, value)
    actual = find_peak(depths, step, duration)
    assert actual[0] == pytest.approx(expected, abs=1e-12)
    metric = find_peak([d * 25.4 for d in depths], step, duration)
    assert metric[0] == pytest.approx(actual[0] * 25.4, abs=1e-9)


# -- HistoricStormPatterns -----------------------------------------------------------------------

GRID = Grid(0.0, 0.0, 1.0, 1.0, rows=6, columns=7, crs="TEST")


def make_block(steps: int, rows: int, columns: int, phase: float) -> np.ndarray:
    """A deterministic positive float32 block."""
    length = steps * rows * columns
    values = np.array([0.6 + 0.5 * math.sin(0.7 * i + phase) for i in range(length)], dtype=np.float32)
    return values.reshape(steps, rows, columns)


def make_kernels(step_hours: float = 1.0, prepare: bool = True) -> ResponseKernels:
    """A four-cell watershed partitioned into sub-basins A and B, over three storms (one excludes the native placement)."""
    cells = [GRID.flat_index(2, 2), GRID.flat_index(2, 3), GRID.flat_index(3, 2), GRID.flat_index(3, 3)]
    weights = [0.5, 1.0, 0.25, 0.8]
    watershed = CellWeightMask(GRID, cells, weights, sum(weights))
    domain = CellWeightMask(GRID, range(GRID.cell_count), [1.0] * GRID.cell_count, float(GRID.cell_count))
    sub_basins = [CellWeightMask(GRID, [GRID.flat_index(2, 2), GRID.flat_index(2, 3)], [0.5, 1.0], 1.5),
                  CellWeightMask(GRID, [GRID.flat_index(3, 2), GRID.flat_index(3, 3)], [0.25, 0.8], 1.05)]
    storms = [
        CatalogStorm(make_block(4, 6, 7, 0.0), 0, 0, step_hours, datetime(2000, 1, 1), 2, 2, 9.0, 40.0),
        CatalogStorm(make_block(3, 4, 5, 1.3), 1, 1, step_hours, datetime(2001, 6, 15), 3, 3, 7.0, 40.0),
        CatalogStorm(make_block(2, 3, 7, 2.1), 0, 0, step_hours, datetime(2002, 9, 1), 1, 1, 5.0, 40.0),
    ]
    catalog = StormCatalog(GRID, storms, 40.0, 72.0, 24.0)
    kernels = ResponseKernels(catalog, watershed, valid_placements(watershed, domain), sub_basins)
    return kernels.prepare() if prepare else kernels


def test_rank_maximum_depth_matches_brute_force() -> None:
    kernels = make_kernels()
    expected = []
    for j in range(len(kernels.catalog.storms)):
        placements = kernels.valid_placements(j)
        depths = kernels.enumerate_basin_average_depths(j)
        best = 0
        for p in range(1, depths.size):
            if depths[p] > depths[best]:
                best = p
        expected.append(HistoricStormSelection(j, int(placements[best]), float(depths[best])))
    expected.sort(key=lambda s: (-s.basin_average_depth, s.storm_index))
    ranked = rank_historic_storms(kernels, 3)
    assert ranked == expected
    assert len(rank_historic_storms(kernels, 1)) == 1
    assert rank_historic_storms(kernels, 1)[0] == expected[0]
    assert len(rank_historic_storms(kernels, 10)) == 3
    assert HISTORIC_PLACEMENTS == ("maximum_depth", "native")


def test_rank_native_identity_placement_skips_uncovered() -> None:
    kernels = make_kernels()
    region = kernels.placement_region
    native = GRID.flat_index(region.anchor_row, region.anchor_column)
    ranked = rank_historic_storms(kernels, 3, "native")
    assert len(ranked) == 2
    assert not any(s.storm_index == 2 for s in ranked)
    for selection in ranked:
        assert selection.placement_index == native
        assert selection.basin_average_depth == kernels.basin_average_depth(selection.storm_index, native, 1.0)


def test_extract_series_equal_kernel_output_bitwise() -> None:
    kernels = make_kernels()
    ranked = rank_historic_storms(kernels, 2)
    patterns = extract_historic_patterns(kernels, ["A", "B"], 2)
    assert len(patterns) == 2
    for k, selection in enumerate(ranked):
        storm = kernels.catalog.storms[selection.storm_index]
        pattern = patterns[k]
        assert isinstance(pattern, HistoricStormPattern)
        assert pattern.name == f"Catalog storm {selection.storm_index} ({storm.storm_date.strftime('%Y-%m-%d')})"
        assert pattern.interval == "one_hour" and pattern.step_hours == 1.0
        assert pattern.start == storm.storm_date
        assert (pattern.storm_index, pattern.placement_index) == (selection.storm_index, selection.placement_index)
        assert list(pattern.series) == ["A", "B"]
        for s, name in enumerate(["A", "B"]):
            direct = kernels.transposed_hyetograph(selection.storm_index, selection.placement_index, s, 1.0)
            assert pattern.series[name].shape == (storm.steps,)
            assert pattern.series[name].tobytes() == direct.tobytes()
            assert not pattern.series[name].flags.writeable


def test_extract_explicit_selection_uses_chosen_placement() -> None:
    kernels = make_kernels()
    chosen = int(kernels.valid_placements(0)[1])
    selection = HistoricStormSelection(0, chosen, kernels.basin_average_depth(0, chosen, 1.0))
    patterns = extract_historic_patterns(kernels, ["A", "B"], [selection])
    direct = kernels.transposed_hyetograph(0, chosen, 1, 1.0)
    assert len(patterns) == 1
    assert patterns[0].series["B"][2] == direct[2]
    assert patterns[0].placement_index == chosen


def test_extract_native_rule_through_the_count_overload() -> None:
    kernels = make_kernels()
    patterns = extract_historic_patterns(kernels, ["A", "B"], 3, placement="native")
    ranked = rank_historic_storms(kernels, 3, "native")
    assert [(p.storm_index, p.placement_index) for p in patterns] == [(s.storm_index, s.placement_index) for s in ranked]


def test_time_interval_tokens() -> None:
    assert [token for _, token in SUPPORTED_INTERVALS] == ["one_minute", "five_minute", "fifteen_minute",
                                                           "thirty_minute", "one_hour", "six_hour", "twelve_hour",
                                                           "one_day"]
    assert time_interval_of(1.0 / 60.0) == "one_minute" and time_interval_of(24.0) == "one_day"
    assert time_interval_of(0.5 * (1 + 5e-10)) == "thirty_minute"
    with pytest.raises(ValueError, match="Catalog storm 4 has a 2.0 h step"):
        time_interval_of(2.0, 4)


def test_guards_throw() -> None:
    kernels = make_kernels()
    names = ["A", "B"]
    with pytest.raises(RuntimeError, match="Prepare"):
        rank_historic_storms(make_kernels(prepare=False), 1)
    with pytest.raises(RuntimeError, match="Prepare"):
        extract_historic_patterns(make_kernels(prepare=False), names, 1)
    with pytest.raises(ValueError, match="count"):
        rank_historic_storms(kernels, 0)
    with pytest.raises(TypeError, match="kernels"):
        rank_historic_storms(None, 1)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="kernels"):
        extract_historic_patterns(None, names, 1)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="placement"):
        rank_historic_storms(kernels, 1, "deepest")
    with pytest.raises(ValueError, match="Expected 2 sub-basin names"):
        extract_historic_patterns(kernels, ["A"], 1)
    with pytest.raises(ValueError, match="non-blank and unique"):
        extract_historic_patterns(kernels, ["A", "A"], 1)
    with pytest.raises(ValueError, match="non-blank and unique"):
        extract_historic_patterns(kernels, ["A", " "], 1)
    with pytest.raises(TypeError, match="sub_basin_names"):
        extract_historic_patterns(kernels, "AB", 1)
    with pytest.raises(ValueError, match="not a valid placement of catalog storm 1"):
        extract_historic_patterns(kernels, names, [HistoricStormSelection(1, GRID.flat_index(0, 0), 0.0)])
    with pytest.raises(ValueError, match="outside the catalog"):
        extract_historic_patterns(kernels, names, [HistoricStormSelection(9, 0, 0.0)])
    with pytest.raises(TypeError, match="HistoricStormSelection"):
        extract_historic_patterns(kernels, names, [(0, 0, 0.0)])  # type: ignore[list-item]
    with pytest.raises(ValueError, match="no regular time-series interval"):
        extract_historic_patterns(make_kernels(step_hours=2.0), names, 1)
    no_sub_basins = ResponseKernels(kernels.catalog, kernels.watershed, kernels.placement_region).prepare()
    with pytest.raises(ValueError, match="no sub-basin masks"):
        extract_historic_patterns(no_sub_basins, [], 1)


# -- HistoricStormPatternsVerification: the seeded reference -------------------------------------------

VERIFY_GRID = Grid(0.0, 0.0, 1.0, 1.0, rows=10, columns=12, crs="VERIFY")
WEST = [(4, 4, 1.0), (5, 4, 0.6), (6, 4, 0.35)]
EAST = [(4, 5, 0.8), (4, 6, 0.45)]
ORACLE_TOLERANCE = 1e-12


def _mask(cells: list[tuple[int, int, float]]) -> CellWeightMask:
    ordered = sorted(cells, key=lambda c: VERIFY_GRID.flat_index(c[0], c[1]))
    weights = [c[2] for c in ordered]
    return CellWeightMask(VERIFY_GRID, [VERIFY_GRID.flat_index(c[0], c[1]) for c in ordered], weights, sum(weights))


def _seeded_catalog() -> StormCatalog:
    """Random footprints at least 4 by 4, 3 to 8 hourly steps, depths in [0, 2) with about a fifth of the cells dry."""
    random = MersenneTwister(20261001)
    storms = []
    for j in range(10):
        rows = random.next_int_range(4, 11)
        columns = random.next_int_range(4, 13)
        row = random.next_int_range(0, VERIFY_GRID.rows - rows + 1)
        column = random.next_int_range(0, VERIFY_GRID.columns - columns + 1)
        steps = random.next_int_range(3, 9)
        block = np.empty(steps * rows * columns, dtype=np.float32)
        for i in range(block.size):
            u = random.next_double()
            block[i] = 0.0 if u < 0.2 else np.float32(2.0 * random.next_double())
        storms.append(CatalogStorm(block.reshape(steps, rows, columns), row, column, 1.0,
                                   datetime(2000, 1, 1) + timedelta(days=37 * j), row, column, 1.0, 40.0))
    return StormCatalog(VERIFY_GRID, storms, 40.0, 72.0, 24.0)


def _read(storm: CatalogStorm, step: int, row: int, column: int, row_offset: int, column_offset: int) -> float | None:
    r = row + row_offset - storm.footprint_row
    c = column + column_offset - storm.footprint_column
    if r < 0 or r >= storm.footprint_rows or c < 0 or c >= storm.footprint_columns:
        return None
    return float(storm.block[step, r, c])


def _oracle_mean(storm: CatalogStorm, cells: list[tuple[int, int, float]], step: int,
                 offset: tuple[int, int]) -> float | None:
    total = 0.0
    weights = 0.0
    for row, column, weight in cells:
        cell_depth = 0.0
        for t in (range(storm.steps) if step < 0 else range(step, step + 1)):
            value = _read(storm, t, row, column, offset[0], offset[1])
            if value is None:
                return None
            cell_depth += value
        total += weight * cell_depth
        weights += weight
    return total / weights


def test_top_storms_match_independent_oracle() -> None:
    watershed = _mask(WEST + EAST)
    domain = CellWeightMask(VERIFY_GRID, range(VERIFY_GRID.cell_count), [1.0] * VERIFY_GRID.cell_count,
                            float(VERIFY_GRID.cell_count))
    kernels = ResponseKernels(_seeded_catalog(), watershed, valid_placements(watershed, domain),
                              [_mask(WEST), _mask(EAST)]).prepare()
    catalog = kernels.catalog
    oracle = []
    for j, storm in enumerate(catalog.storms):
        best = None
        for placement in kernels.placement_region.placement_indices:
            depth = _oracle_mean(storm, WEST + EAST, -1, kernels.placement_region.offset_of(int(placement)))
            if depth is not None and (best is None or depth > best.basin_average_depth):
                best = HistoricStormSelection(j, int(placement), depth)
        if best is not None:
            oracle.append(best)
    oracle.sort(key=lambda s: (-s.basin_average_depth, s.storm_index))
    oracle = oracle[:5]

    ranked = rank_historic_storms(kernels, 5)
    patterns = extract_historic_patterns(kernels, ["West", "East"], 5)
    assert len(ranked) == len(oracle) == 5
    for k, expected in enumerate(oracle):
        assert ranked[k].storm_index == expected.storm_index
        assert ranked[k].placement_index == expected.placement_index
        assert ranked[k].basin_average_depth == pytest.approx(expected.basin_average_depth, rel=ORACLE_TOLERANCE)
    for k, selection in enumerate(ranked):
        storm = catalog.storms[selection.storm_index]
        offset = kernels.placement_region.offset_of(selection.placement_index)
        for s, (name, cells) in enumerate((("West", WEST), ("East", EAST))):
            series = patterns[k].series[name]
            direct = kernels.transposed_hyetograph(selection.storm_index, selection.placement_index, s, 1.0)
            for t in range(storm.steps):
                expected_value = _oracle_mean(storm, cells, t, offset)
                assert series[t] == pytest.approx(expected_value, abs=max(1e-15, ORACLE_TOLERANCE * abs(expected_value)))
            assert series.tobytes() == direct.tobytes()


def test_rank_orders_a_nan_depth_last_and_accepts_numpy_counts() -> None:
    grid = Grid(0.0, 0.0, 1.0, 1.0, rows=1, columns=1, crs="T")
    storms = [CatalogStorm(np.array([[[math.nan]]], dtype=np.float32), 0, 0, 1.0, datetime(2000, 1, 1), 0, 0, 1.0, 40.0),
              CatalogStorm(np.array([[[4.0]]], dtype=np.float32), 0, 0, 1.0, datetime(2001, 1, 1), 0, 0, 4.0, 40.0),
              CatalogStorm(np.array([[[40.0]]], dtype=np.float32), 0, 0, 1.0, datetime(2002, 1, 1), 0, 0, 40.0, 40.0)]
    catalog = StormCatalog(grid, storms, 40.0, 72.0, 24.0)
    mask = CellWeightMask(grid, [0], [1.0], 1.0)
    kernels = ResponseKernels(catalog, mask, valid_placements(mask, mask), [mask]).prepare()
    ranked = rank_historic_storms(kernels, 3)
    assert [s.storm_index for s in ranked] == [2, 1, 0]
    assert math.isnan(ranked[-1].basin_average_depth)
    patterns = extract_historic_patterns(kernels, ["all"], np.int64(2))
    assert [p.storm_index for p in patterns] == [2, 1]
