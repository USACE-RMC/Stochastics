"""Pattern scaling and the storm scaler: common factors, windows, synchronized sub-basin series.

Covers the pattern scaling, the storm scaler and the bulk scaled peaks against the actual hyetographs; reusing the
caller's buffers reproduces the same series.
"""

from __future__ import annotations

from datetime import datetime

import numpy as np
import pytest

from stochastics.catalog.catalog import StormCatalog
from stochastics.catalog.storm import CatalogStorm
from stochastics.geometry import CellWeightMask, Grid, valid_placements
from stochastics.transposition.depth_table import TranspositionDepthTable
from stochastics.transposition.kernels import ResponseKernels
from stochastics.transposition.patterns import find_peak
from stochastics.transposition.scaling import (
    PATTERN_SCALING_MODES,
    SstStormScaler,
    compute_scale_factor,
    write_scaled,
)
from transposition.test_depth_table import make_kernels as make_depth_table_kernels


def make_kernels(unit: float = 1.0) -> ResponseKernels:
    """A two-sub-basin fixture with all rainfall over half the watershed (``SstStormScalerTests.MakeKernels``)."""
    grid = Grid(0.0, 0.0, 1.0, 1.0, rows=1, columns=2, crs="TEST")
    rain = (np.array([12, 0, 8, 0, 0, 0, 10, 0, 8, 0], dtype=np.float64) * unit).astype(np.float32).reshape(5, 1, 2)
    storm = CatalogStorm(rain, 0, 0, 1.0, datetime(2000, 1, 1), 0, 0, 19.0 * unit, 10.0)
    catalog = StormCatalog(grid, [storm], 10.0, 5.0, 1.0, arrival_rate=2.0, arrival_rate_source="user_specified")
    basin = CellWeightMask(grid, [0, 1], [1.0, 1.0], 2.0)
    parts = [CellWeightMask(grid, [0], [1.0], 1.0), CellWeightMask(grid, [1], [1.0], 1.0)]
    return ResponseKernels(catalog, basin, valid_placements(basin, basin), parts).prepare()


def test_common_factor_and_selected_window_keep_distinct_guarantees() -> None:
    source = [6.0, 4.0, 0.0, 5.0, 4.0]
    whole = np.zeros(5)
    inner = np.zeros(5)
    factor = compute_scale_factor(10, 5)
    write_scaled(source, whole, factor, "entire_pattern")
    write_scaled(source, inner, factor, "peak_duration_window", 0, 2)
    assert find_peak(whole, 1, 2)[0] == 5
    assert find_peak(inner, 1, 2)[0] == 9
    assert inner.tolist() == [3.0, 2.0, 0.0, 5.0, 4.0]
    with pytest.raises(ValueError, match="peak_depth"):
        compute_scale_factor(0, 5)
    with pytest.raises(ValueError, match="target_depth"):
        compute_scale_factor(10, float("nan"))
    with pytest.raises(RuntimeError, match="not representable"):
        compute_scale_factor(1e308, 5e-324)


def test_write_scaled_validates_and_writes_up_to_the_failing_step() -> None:
    destination = np.full(4, -1.0)
    with pytest.raises(ValueError, match="source"):
        write_scaled([1.0, 2.0, -3.0, 4.0], destination, 2.0)
    assert destination.tolist() == [2.0, 4.0, -1.0, -1.0]
    with pytest.raises(RuntimeError, match="representable range"):
        write_scaled([1.0, 1e308], np.zeros(2), 10.0)
    with pytest.raises(ValueError, match="destination"):
        write_scaled([1.0, 2.0], np.zeros(1), 1.0)
    with pytest.raises(ValueError, match="factor"):
        write_scaled([1.0], np.zeros(1), -1.0)
    with pytest.raises(ValueError, match="factor"):
        write_scaled([1.0], np.zeros(1), 1.0, "unknown")
    with pytest.raises(ValueError, match="window_start"):
        write_scaled([1.0, 2.0], np.zeros(2), 1.0, "peak_duration_window", 1, 2)
    aliased = np.array([1.0, 2.0, 3.0])
    write_scaled(aliased, aliased, 2.0, "peak_duration_window", 1, 1)
    assert aliased.tolist() == [1.0, 4.0, 3.0]
    assert PATTERN_SCALING_MODES == ("entire_pattern", "peak_duration_window")


def test_write_event_preserves_basin_average_and_reports_global_peak() -> None:
    kernels = make_kernels()
    table = TranspositionDepthTable.create(kernels, 2)
    whole = SstStormScaler(kernels, table)
    inner = SstStormScaler(kernels, table, "peak_duration_window")
    buffers = [np.zeros(7), np.zeros(7)]
    scratch = np.zeros(5)
    depth, _ = whole.write_event(0, 5, buffers, scratch, 1)
    assert depth == 5
    assert compute_scale_factor(table.depths[0], 5) == 0.5
    for i in range(5):
        assert scratch[i] == (buffers[0][i + 1] + buffers[1][i + 1]) / 2
    assert buffers[0][0] == 0 and buffers[0][6] == 0
    depth, start = inner.write_event(0, 5, buffers, scratch, 1)
    assert depth == 9 and start == 3
    assert (buffers[0][1] + buffers[0][2]) / 2 == 5
    with pytest.raises(ValueError, match="step boundaries"):
        SstStormScaler(kernels, TranspositionDepthTable.create(kernels, 1.5), "PeakDurationWindow")
    fractional = SstStormScaler(kernels, TranspositionDepthTable.create(kernels, 1.5))
    assert fractional.write_event(0, 5, buffers, scratch, 1)[0] == pytest.approx(5, abs=1e-14)


def test_write_event_reuses_caller_buffers_identically() -> None:
    kernels = make_kernels()
    scaler = SstStormScaler(kernels, TranspositionDepthTable.create(kernels, 2))
    outputs = [np.zeros(5), np.zeros(5)]
    scratch = np.zeros(5)
    first = scaler.write_event(0, 5, outputs, scratch)
    snapshot = [o.copy() for o in outputs] + [scratch.copy()]
    for _ in range(10):
        assert scaler.write_event(0, 5, outputs, scratch) == first
    for before, after in zip(snapshot, [*outputs, scratch], strict=True):
        assert np.array_equal(before, after)


def test_write_event_refuses_bad_buffers() -> None:
    kernels = make_kernels()
    scaler = SstStormScaler(kernels, TranspositionDepthTable.create(kernels, 2))
    scratch = np.zeros(5)
    with pytest.raises(ValueError, match="one output buffer per subbasin"):
        scaler.write_event(0, 5, [np.zeros(5)], scratch)
    with pytest.raises(ValueError, match="separate from basin scratch"):
        scaler.write_event(0, 5, [np.zeros(5), scratch], scratch)
    shared = np.zeros(5)
    with pytest.raises(ValueError, match="distinct"):
        scaler.write_event(0, 5, [shared, shared], scratch)
    with pytest.raises(ValueError, match="long enough"):
        scaler.write_event(0, 5, [np.zeros(5), np.zeros(5)], scratch, 1)
    with pytest.raises(ValueError, match="Scratch length"):
        scaler.write_event(0, 5, [np.zeros(5), np.zeros(5)], np.zeros(4))
    with pytest.raises(ValueError, match="pair_index"):
        scaler.write_event(1, 5, [np.zeros(5), np.zeros(5)], scratch)


def test_scaler_requires_matching_metrics_and_a_complete_partition() -> None:
    kernels = make_kernels()
    other = make_kernels()
    with pytest.raises(ValueError, match="must match the bound catalog"):
        SstStormScaler(kernels, TranspositionDepthTable.create(other, 2))
    with pytest.raises(ValueError, match="must match the bound catalog"):
        SstStormScaler(kernels, TranspositionDepthTable.create(kernels))
    with pytest.raises(ValueError, match="scaling_mode"):
        SstStormScaler(kernels, TranspositionDepthTable.create(kernels, 2), "unknown")
    partial = ResponseKernels(kernels.catalog, kernels.watershed, kernels.placement_region,
                              [kernels.sub_basin_masks[0]]).prepare()
    with pytest.raises(ValueError, match="kernels"):
        SstStormScaler(partial, TranspositionDepthTable.create(partial, 2))


def test_bulk_scaled_peaks_evaluate_actual_hyetographs() -> None:
    source = make_depth_table_kernels()
    kernels = ResponseKernels(source.catalog, source.watershed, source.placement_region, [source.watershed]).prepare()
    scaler = SstStormScaler(kernels, TranspositionDepthTable.create(kernels, 1.5))
    peaks = scaler.evaluate_scaled_peaks([0, 1, 2], [10.0, 100.0, 1000.0])
    for i in range(3):
        assert peaks[i] == pytest.approx(10.0 ** (i + 1), abs=1e-10)
    with pytest.raises(ValueError, match="equal lengths"):
        scaler.evaluate_scaled_peaks([0], [])
    with pytest.raises(ValueError, match="pair_indices"):
        scaler.evaluate_scaled_peaks([-1], [10.0])


def test_find_pair_index_is_the_native_binary_search() -> None:
    source = make_depth_table_kernels()
    kernels = ResponseKernels(source.catalog, source.watershed, source.placement_region, [source.watershed]).prepare()
    table = TranspositionDepthTable.create(kernels, 1.5)
    scaler = SstStormScaler(kernels, table)
    for pair in range(table.pair_count):
        assert scaler.find_pair_index(int(table.storm_indices[pair]), int(table.placement_indices[pair])) == pair
    with pytest.raises(ValueError, match="absent"):
        scaler.find_pair_index(0, 7)
