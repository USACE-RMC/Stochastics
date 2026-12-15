"""``ResponseKernels``: kernel exactness against direct triple loops, composed placements, validation, contracts.

Covers the module's behaviour on the
same 6 by 7 unit-cell fixture: the basin-average and sub-basin kernels against direct enumeration
of the kernel equations at 1e-12 (with and without climatology, on non-uniform masks), the bulk
enumeration bitwise against the scalar kernel, the composed per-storm placement sets with the
share-by-reference pin, the zero-placement and composition errors, the destination-buffer and
preparation contracts, and the offset overload of the hyetograph writer. The hot methods are checked not to touch
the shared prepared state.
"""

from __future__ import annotations

import math
from datetime import datetime

import numpy as np
import pytest

from stochastics.catalog import CatalogStorm, StormCatalog
from stochastics.geometry import CellWeightMask, Grid, valid_placements
from stochastics.transposition.kernels import ResponseKernels

GRID = Grid(0.0, 0.0, 1.0, 1.0, rows=6, columns=7, crs="TEST")
MULTIPLIER = 1.7


def make_block(steps: int, rows: int, columns: int, phase: float) -> np.ndarray:
    """A deterministic positive float32 block, ``0.6 + 0.5 sin(0.7 i + phase)`` over the flat index."""
    length = steps * rows * columns
    values = np.array([0.6 + 0.5 * math.sin(0.7 * i + phase) for i in range(length)], dtype=np.float32)
    return values.reshape(steps, rows, columns)


def make_watershed() -> CellWeightMask:
    """The non-uniform four-cell watershed (rows 2 to 3, columns 2 to 3)."""
    cells = [GRID.flat_index(2, 2), GRID.flat_index(2, 3), GRID.flat_index(3, 2), GRID.flat_index(3, 3)]
    weights = [0.5, 1.0, 0.25, 0.8]
    return CellWeightMask(GRID, cells, weights, sum(weights))


def make_domain() -> CellWeightMask:
    """The full-coverage domain mask."""
    return CellWeightMask(GRID, range(GRID.cell_count), [1.0] * GRID.cell_count, float(GRID.cell_count))


def make_catalog(with_climatology: bool) -> StormCatalog:
    """Storm 0 with a full-grid footprint, storm 1 clipped to rows 1 to 4 and columns 1 to 5."""
    storm_a = CatalogStorm(make_block(4, 6, 7, 0.0), 0, 0, 1.0, datetime(2000, 1, 1), 2, 2, 9.0, 40.0)
    storm_b = CatalogStorm(make_block(3, 4, 5, 1.3), 1, 1, 1.0, datetime(2001, 1, 1), 3, 3, 7.0, 40.0)
    climatology = None
    if with_climatology:
        climatology = np.array([0.5 + 0.01 * i for i in range(GRID.cell_count)])
    return StormCatalog(GRID, [storm_a, storm_b], 40.0, 72.0, 24.0, climatology_adjustment=climatology)


def make_sub_basins() -> list[CellWeightMask]:
    """The two in-watershed sub-basin masks."""
    return [CellWeightMask(GRID, [GRID.flat_index(2, 2), GRID.flat_index(3, 3)], [0.5, 0.4], 0.9),
            CellWeightMask(GRID, [GRID.flat_index(2, 3)], [1.0], 1.0)]


def make_prepared(with_climatology: bool) -> ResponseKernels:
    """Prepared kernels over the test catalog, watershed, domain and sub-basins."""
    watershed = make_watershed()
    region = valid_placements(watershed, make_domain())
    return ResponseKernels(make_catalog(with_climatology), watershed, region, make_sub_basins()).prepare()


def reference_basin_average(storm: CatalogStorm, mask: CellWeightMask, climatology: np.ndarray | None,
                            row_offset: int, column_offset: int, multiplier: float) -> float:
    """Direct triple-loop enumeration of eq. 1, independent of the collapsed fields and premultiplied weights."""
    total = 0.0
    weight_sum = 0.0
    for t in range(storm.steps):
        for i in range(mask.count):
            row, column = GRID.cell_of(int(mask.cell_indices[i]))
            local_row = row + row_offset - storm.footprint_row
            local_column = column + column_offset - storm.footprint_column
            g = 1.0 if climatology is None else float(climatology[int(mask.cell_indices[i])])
            total += float(mask.weights[i]) * g * float(storm.block[t, local_row, local_column])
    for i in range(mask.count):
        weight_sum += float(mask.weights[i])
    return multiplier * total / weight_sum


def reference_map_ordinate(storm: CatalogStorm, mask: CellWeightMask, climatology: np.ndarray | None,
                           row_offset: int, column_offset: int, multiplier: float, step: int) -> float:
    """Direct enumeration of one eq. 2 ordinate."""
    total = 0.0
    weight_sum = 0.0
    for i in range(mask.count):
        row, column = GRID.cell_of(int(mask.cell_indices[i]))
        local_row = row + row_offset - storm.footprint_row
        local_column = column + column_offset - storm.footprint_column
        g = 1.0 if climatology is None else float(climatology[int(mask.cell_indices[i])])
        total += float(mask.weights[i]) * g * float(storm.block[step, local_row, local_column])
        weight_sum += float(mask.weights[i])
    return multiplier * total / weight_sum


def test_validate_sub_basin_partition_complete_and_subset_masks() -> None:
    subset = make_prepared(False)
    watershed = make_watershed()
    complete = ResponseKernels(make_catalog(False), watershed, valid_placements(watershed, make_domain()), [watershed])
    assert subset.validate()[0]
    assert not subset.validate_sub_basin_partition()[0]
    assert complete.validate_sub_basin_partition() == (True, [])


def test_validate_sub_basin_partition_reports_overlaps_gaps_and_outside_cells() -> None:
    watershed = make_watershed()
    region = valid_placements(watershed, make_domain())
    catalog = make_catalog(False)
    outside = CellWeightMask(GRID, [GRID.flat_index(0, 0)], [1.0], 1.0)
    assert "outside the watershed" in ResponseKernels(catalog, watershed, region, [outside]).validate_sub_basin_partition()[1][0]
    gap = CellWeightMask(GRID, [GRID.flat_index(2, 2)], [0.5], 0.5)
    assert "overlap or gap" in ResponseKernels(catalog, watershed, region, [gap]).validate_sub_basin_partition()[1][0]
    none = ResponseKernels(catalog, watershed, region)
    assert none.validate_sub_basin_partition() == (False, ["Error: A complete sub-basin partition is required."])
    bad_area = CellWeightMask(GRID, watershed.cell_indices, watershed.weights, 99.0)
    messages = ResponseKernels(catalog, bad_area, region, [bad_area]).validate_sub_basin_partition()[1]
    assert any("area must equal" in m for m in messages)
    bad_weight = CellWeightMask(GRID, [GRID.flat_index(2, 2)], [1.5], 1.5)
    messages = ResponseKernels(catalog, watershed, region, [bad_weight]).validate_sub_basin_partition()[1]
    assert any("invalid cell indices or fractions" in m for m in messages)


@pytest.mark.parametrize("with_climatology", [False, True])
def test_basin_average_depth_matches_enumeration_1e12(with_climatology: bool) -> None:
    kernels = make_prepared(with_climatology)
    climatology = kernels.catalog.climatology_adjustment
    for storm_index, storm in enumerate(kernels.catalog.storms):
        placements = kernels.valid_placements(storm_index)
        assert placements.size > 0
        for placement in placements:
            row_offset, column_offset = kernels.placement_region.offset_of(int(placement))
            actual = kernels.basin_average_depth(storm_index, int(placement), MULTIPLIER)
            expected = reference_basin_average(storm, kernels.watershed, climatology, row_offset, column_offset,
                                               MULTIPLIER)
            assert actual == pytest.approx(expected, rel=1e-12, abs=0.0), (storm_index, placement)


@pytest.mark.parametrize("with_climatology", [False, True])
def test_write_transposed_hyetograph_matches_enumeration_1e12(with_climatology: bool) -> None:
    kernels = make_prepared(with_climatology)
    climatology = kernels.catalog.climatology_adjustment
    buffer = np.zeros(6)
    for storm_index, storm in enumerate(kernels.catalog.storms):
        placements = kernels.valid_placements(storm_index)
        for placement in (placements[0], placements[placements.size // 2], placements[-1]):
            row_offset, column_offset = kernels.placement_region.offset_of(int(placement))
            for sub_basin, mask in enumerate(kernels.sub_basin_masks):
                kernels.write_transposed_hyetograph(storm_index, int(placement), sub_basin, MULTIPLIER, buffer)
                for t in range(storm.steps):
                    expected = reference_map_ordinate(storm, mask, climatology, row_offset, column_offset,
                                                      MULTIPLIER, t)
                    assert buffer[t] == pytest.approx(expected, rel=1e-12, abs=0.0), (storm_index, placement, sub_basin, t)
                assert np.all(buffer[storm.steps:] == 0.0)


@pytest.mark.parametrize("with_climatology", [False, True])
def test_basin_average_hyetograph_sums_to_the_whole_block_depth(with_climatology: bool) -> None:
    kernels = make_prepared(with_climatology)
    for storm_index in range(len(kernels.catalog.storms)):
        for placement in kernels.valid_placements(storm_index):
            series = kernels.basin_average_hyetograph(storm_index, int(placement))
            depth = kernels.basin_average_depth(storm_index, int(placement), 1.0)
            assert float(series.sum()) == pytest.approx(depth, rel=1e-12)


def test_kernel_contracts_throw() -> None:
    prepared = make_prepared(False)
    watershed = make_watershed()
    region = valid_placements(watershed, make_domain())
    unprepared = ResponseKernels(make_catalog(False), watershed, region)
    placement = int(prepared.valid_placements(0)[0])
    with pytest.raises(TypeError, match="destination"):
        prepared.write_transposed_hyetograph(0, placement, 0, 1.0, None)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="float64"):
        prepared.write_transposed_hyetograph(0, placement, 0, 1.0, np.zeros(8, dtype=np.float32))
    with pytest.raises(ValueError, match="destination length"):
        prepared.write_transposed_hyetograph(0, placement, 0, 1.0, np.zeros(2))
    with pytest.raises(ValueError, match="does not cover"):
        prepared.write_basin_average_hyetograph(0, placement, np.zeros(2))
    with pytest.raises(ValueError, match="sub_basin_index"):
        prepared.write_transposed_hyetograph(0, placement, 2, 1.0, np.zeros(8))
    for call in (lambda: unprepared.basin_average_depth(0, 0, 1.0),
                 lambda: unprepared.write_transposed_hyetograph(0, 0, 0, 1.0, np.zeros(8)),
                 lambda: unprepared.write_basin_average_hyetograph(0, 0, np.zeros(8)),
                 lambda: unprepared.valid_placements(0),
                 lambda: unprepared.enumerate_basin_average_depths(0),
                 lambda: unprepared.collapsed_field(0),
                 lambda: unprepared.sub_basin_cells(0)):
        with pytest.raises(RuntimeError, match="prepare"):
            call()
    assert not unprepared.is_prepared and unprepared.watershed_weight_sum == 0.0


def test_constructor_checks_types() -> None:
    watershed = make_watershed()
    region = valid_placements(watershed, make_domain())
    catalog = make_catalog(False)
    with pytest.raises(TypeError, match="catalog"):
        ResponseKernels(None, watershed, region)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="watershed"):
        ResponseKernels(catalog, None, region)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="placement_region"):
        ResponseKernels(catalog, watershed, None)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="sub-basin mask at index 1"):
        ResponseKernels(catalog, watershed, region, [watershed, None])  # type: ignore[list-item]
    with pytest.raises(TypeError, match="iterable"):
        ResponseKernels(catalog, watershed, region, watershed)  # type: ignore[arg-type]
    kernels = ResponseKernels(catalog, watershed, region)
    assert kernels.catalog is catalog and kernels.watershed is watershed and kernels.placement_region is region
    assert kernels.sub_basin_masks == ()
    assert "prepared=False" in repr(kernels)


def test_placement_outside_the_footprint_is_refused() -> None:
    kernels = make_prepared(False)
    # Storm 1's footprint spans rows 1 to 4 and columns 1 to 5; the anchor is (2, 2), so the
    # placement at (0, 2) shifts the watershed box above row 4 and reads outside the footprint.
    outside = GRID.flat_index(0, 2)
    assert outside not in kernels.valid_placements(1)
    with pytest.raises(ValueError, match="not a valid placement of catalog storm 1"):
        kernels.basin_average_depth(1, outside, 1.0)
    with pytest.raises(ValueError, match="not a valid placement"):
        kernels.write_basin_average_hyetograph(1, outside, np.zeros(4))
    with pytest.raises(ValueError, match="not a valid placement"):
        kernels.basin_average_depth(0, GRID.cell_count, 1.0)


def test_write_transposed_hyetograph_offset_overload() -> None:
    kernels = make_prepared(True)
    baseline = np.zeros(9)
    shifted = np.zeros(9)
    placement = int(kernels.valid_placements(1)[0])
    steps = kernels.catalog.storms[1].steps
    kernels.write_transposed_hyetograph(1, placement, 0, MULTIPLIER, baseline)
    kernels.write_transposed_hyetograph(1, placement, 0, MULTIPLIER, shifted, 0)
    assert baseline.tobytes() == shifted.tobytes()
    kernels.write_transposed_hyetograph(1, placement, 0, MULTIPLIER, shifted, 4)
    assert np.all(shifted[:4] == 0.0)
    assert shifted[4:4 + steps].tobytes() == baseline[:steps].tobytes()
    assert np.all(shifted[4 + steps:] == 0.0)
    with pytest.raises(ValueError, match="negative"):
        kernels.write_transposed_hyetograph(1, placement, 0, MULTIPLIER, shifted, -1)
    with pytest.raises(ValueError, match="destination length"):
        kernels.write_transposed_hyetograph(1, placement, 0, MULTIPLIER, shifted, shifted.size - steps + 1)
    assert kernels.transposed_hyetograph(1, placement, 0, MULTIPLIER).tobytes() == baseline[:steps].tobytes()


@pytest.mark.parametrize("with_climatology", [False, True])
def test_enumerate_basin_average_depths_bitwise_scalar_parity(with_climatology: bool) -> None:
    kernels = make_prepared(with_climatology)
    for storm_index in range(len(kernels.catalog.storms)):
        placements = kernels.valid_placements(storm_index)
        unit = kernels.enumerate_basin_average_depths(storm_index)
        scaled = kernels.enumerate_basin_average_depths(storm_index, MULTIPLIER)
        assert unit.shape == scaled.shape == placements.shape
        for slot, placement in enumerate(placements):
            assert unit[slot].tobytes() == np.float64(kernels.basin_average_depth(storm_index, int(placement), 1.0)).tobytes()
            assert scaled[slot].tobytes() == np.float64(kernels.basin_average_depth(storm_index, int(placement), MULTIPLIER)).tobytes()


def test_parallel_gather_is_bitwise_identical_at_any_thread_count_and_placement_order() -> None:
    # Placements are spread over threads and each placement's sum runs in one thread, so neither the
    # thread count nor the order or repetition of the requested placements may move a bit.
    import numba

    kernels = make_prepared(True)
    whole = [kernels.enumerate_basin_average_depths(j, MULTIPLIER) for j in range(2)]
    threads = numba.get_num_threads()
    try:
        numba.set_num_threads(1)
        serial = [kernels.enumerate_basin_average_depths(j, MULTIPLIER) for j in range(2)]
    finally:
        numba.set_num_threads(threads)
    for j, (a, b) in enumerate(zip(whole, serial)):
        assert a.tobytes() == b.tobytes()
        placements = kernels.valid_placements(j)
        shuffled = np.concatenate([placements[::-1], placements[:3]])
        picked = kernels.basin_average_depths_at(j, shuffled, MULTIPLIER)
        assert picked.tobytes() == np.concatenate([a[::-1], a[:3]]).tobytes()


def test_composed_placements_footprint_exclusion() -> None:
    kernels = make_prepared(False)
    clipped = kernels.catalog.storms[1]
    # The watershed box spans rows 2 to 3 and columns 2 to 3; storm 1's footprint spans rows 1 to 4
    # and columns 1 to 5, so offsets are limited to rows -1..1 and columns -1..2.
    expected = []
    for placement in kernels.placement_region.placement_indices:
        row_offset, column_offset = kernels.placement_region.offset_of(int(placement))
        if -1 <= row_offset <= 1 and -1 <= column_offset <= 2:
            expected.append(int(placement))
    full = kernels.valid_placements(0)
    subset = kernels.valid_placements(1)
    assert full is kernels.placement_region.placement_indices
    assert kernels.placement_region.count == 30
    assert subset.size == 12 and subset.tolist() == expected
    assert not subset.flags.writeable and subset.dtype == np.int64
    assert clipped.footprint_rows < GRID.rows


def test_validate_zero_placement_storm_error() -> None:
    tiny = CatalogStorm(np.ones((1, 1, 1), dtype=np.float32), 0, 0, 1.0, datetime(2002, 1, 1), 0, 0, 1.0, 40.0)
    catalog = StormCatalog(GRID, [tiny], 40.0, 72.0, 24.0)
    watershed = make_watershed()
    kernels = ResponseKernels(catalog, watershed, valid_placements(watershed, make_domain()))
    is_valid, messages = kernels.validate()
    assert not is_valid
    assert any("admits no valid placement" in m for m in messages)
    assert messages == ["Error: Storm 0 (2002-01-01) admits no valid placement; its footprint never covers the "
                        "shifted watershed."]
    assert kernels.valid_placements(0).size == 0
    assert kernels.storms_without_placements == (0,)
    assert kernels.enumerate_basin_average_depths(0).size == 0


def test_validate_composition_errors() -> None:
    watershed = make_watershed()
    region = valid_placements(watershed, make_domain())
    other_grid = Grid(0.0, 0.0, 1.0, 1.0, rows=6, columns=7, crs="OTHER")
    mismatched = CellWeightMask(other_grid, [16], [1.0], 1.0)
    outside = CellWeightMask(GRID, [GRID.flat_index(0, 0)], [1.0], 1.0)
    catalog = make_catalog(False)
    bad_grid = ResponseKernels(catalog, mismatched, region)
    bad_sub_basin = ResponseKernels(catalog, watershed, region, [outside])
    is_valid, messages = bad_grid.validate()
    assert not is_valid and any("does not match the catalog grid" in m for m in messages)
    with pytest.raises(ValueError, match="composition is invalid"):
        bad_grid.prepare()
    is_valid, messages = bad_sub_basin.validate()
    assert not is_valid and any("outside the watershed" in m for m in messages)
    assert bad_sub_basin.sub_basins_outside_watershed == (0,)
    empty_sub = ResponseKernels(catalog, watershed, region, [CellWeightMask(GRID, [], [], 0.0)])
    assert "Error: Sub-basin mask 0 is empty." in empty_sub.validate()[1]
    empty_watershed = ResponseKernels(catalog, CellWeightMask(GRID, [], [], 0.0), region)
    assert "Error: The watershed mask is empty." in empty_watershed.validate()[1]
    from stochastics.geometry import ValidPlacementRegion
    empty_region = ResponseKernels(catalog, watershed, ValidPlacementRegion(GRID, [], 2, 2, 1e-12))
    assert any("placement region is empty" in m for m in empty_region.validate()[1])


def test_validate_clean_composition_no_messages() -> None:
    kernels = make_prepared(True)
    assert kernels.validate() == (True, [])
    assert kernels.is_prepared
    assert kernels.watershed_weight_sum == pytest.approx(2.55, abs=1e-15)
    assert kernels.watershed_bounding_box == (2, 3, 2, 3)
    assert kernels.watershed_rows.tolist() == [2, 2, 3, 3] and kernels.watershed_columns.tolist() == [2, 3, 2, 3]
    climatology = kernels.catalog.climatology_adjustment
    expected = [w * climatology[c] for w, c in zip(kernels.watershed.weights, kernels.watershed.cell_indices)]
    assert kernels.watershed_weighted.tolist() == expected
    rows, columns, weighted = kernels.sub_basin_cells(0)
    assert rows.tolist() == [2, 3] and columns.tolist() == [2, 3]
    assert kernels.sub_basin_weight_sums.tolist() == [0.9, 1.0]
    assert kernels.prepare() is kernels
    assert "prepared=True" in repr(kernels)


def test_prepared_state_is_read_only_and_untouched_by_the_hot_path() -> None:
    kernels = make_prepared(True)
    placement_a = int(kernels.valid_placements(0)[3])
    placement_b = int(kernels.valid_placements(1)[5])
    before = (kernels.collapsed_field(1).tobytes(), kernels.watershed_weighted.tobytes(),
              kernels.valid_placements(1).tobytes())
    buffer = np.zeros(8)
    total = 0.0
    for _ in range(64):
        total += kernels.basin_average_depth(0, placement_a, MULTIPLIER)
        kernels.write_transposed_hyetograph(1, placement_b, 1, MULTIPLIER, buffer)
    assert math.isfinite(total)
    after = (kernels.collapsed_field(1).tobytes(), kernels.watershed_weighted.tobytes(),
             kernels.valid_placements(1).tobytes())
    assert before == after
    for array in (kernels.collapsed_field(0), kernels.watershed_weighted, kernels.watershed_rows,
                  kernels.sub_basin_weight_sums, kernels.valid_placements(1)):
        assert not array.flags.writeable


def test_collapsed_field_is_the_sequential_time_sum() -> None:
    kernels = make_prepared(False)
    storm = kernels.catalog.storms[1]
    field = kernels.collapsed_field(1)
    assert field.dtype == np.float64 and field.shape == (storm.footprint_rows * storm.footprint_columns,)
    flat = storm.block.reshape(storm.steps, -1)
    for c in range(flat.shape[1]):
        total = 0.0
        for t in range(storm.steps):
            total += float(flat[t, c])
        assert field[c] == total


def test_storm_and_sub_basin_indices_are_range_checked() -> None:
    kernels = make_prepared(False)
    for call in (lambda: kernels.valid_placements(-1), lambda: kernels.collapsed_field(2),
                 lambda: kernels.basin_average_depth(-1, 0, 1.0), lambda: kernels.enumerate_basin_average_depths(5),
                 lambda: kernels.write_basin_average_hyetograph(-2, 0, np.zeros(4)),
                 lambda: kernels.basin_average_hyetograph(2, 0)):
        with pytest.raises(ValueError, match="storm_index"):
            call()
    with pytest.raises(ValueError, match="sub_basin_index"):
        kernels.sub_basin_cells(-1)
    with pytest.raises(ValueError, match="sub_basin_index"):
        kernels.transposed_hyetograph(0, int(kernels.valid_placements(0)[0]), -1)


def test_sub_basin_outside_the_watershed_box_is_refused_by_the_hyetograph_kernel() -> None:
    watershed = make_watershed()
    region = valid_placements(watershed, make_domain())
    outside = CellWeightMask(GRID, [GRID.flat_index(0, 0)], [1.0], 1.0)
    kernels = ResponseKernels(make_catalog(False), watershed, region, [outside]).prepare()
    assert kernels.sub_basins_outside_watershed == (0,)
    native = GRID.flat_index(region.anchor_row, region.anchor_column)
    with pytest.raises(ValueError, match="outside the watershed"):
        kernels.write_transposed_hyetograph(1, native, 0, 1.0, np.zeros(3))
