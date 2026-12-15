"""Barrier-wide search grids: the footprint radius, the label extent on the SHG lattice and the outside-rain cube."""

from __future__ import annotations

import math

import numpy as np
import pytest

pytest.importorskip("stochastics")


from stochastics.study.sst_steps.day_cube import COUNT_TO_IN, placement_cube
from stochastics.study.sst_steps.search_grid import footprint_radius_m, label_extent, outside_cube, strip_wedges, wet_cells
from stochastics.geometry.grid import Grid
from stochastics.geometry.mask import CellWeightMask


def block_mask(grid: Grid, row: int, column: int, size: int) -> CellWeightMask:
    cells = [grid.flat_index(row + r, column + c) for r in range(size) for c in range(size)]
    return CellWeightMask(grid, cells, np.ones(len(cells)), float(len(cells)) * grid.cell_area)


def test_footprint_radius_is_the_farthest_cell_corner_from_the_centroid():
    grid = Grid(0.0, 0.0, 1000.0, 1000.0, 20, 20, "EPSG:5070")
    assert footprint_radius_m(block_mask(grid, 3, 4, 10)) == pytest.approx(math.sqrt(50.0) * 1000.0)


def test_label_extent_pads_one_cell_on_the_shg_lattice():
    col0, row0, rows, columns = label_extent((10_500.0, -3_000.0, 21_000.0, 7_999.0), 4000.0)
    assert (col0, row0) == (1, -2)
    assert (col0 + columns) * 4000.0 >= 21_000.0 + 4000.0 and (row0 + rows) * 4000.0 >= 7_999.0 + 4000.0
    assert col0 * 4000.0 <= 10_500.0 - 4000.0 and row0 * 4000.0 <= -3_000.0 - 4000.0


def test_outside_cube_is_the_rain_landing_across_the_barrier(tmp_path):
    rng = np.random.default_rng(3)
    totals = rng.integers(0, 400, size=(4, 8, 9)).astype(np.uint16)
    day_path = tmp_path / "day_counts.npy"
    np.save(day_path, totals)
    outside = np.zeros((8, 9))
    outside[:, 6:] = 1.0
    outside[:, 5] = 0.25
    cells = np.array([r * 9 + c for r in range(2, 5) for c in range(1, 4)])
    weights = np.linspace(0.5, 1.0, cells.size)
    row_shift = np.array([0, 0, 1, -1])
    column_shift = np.array([0, 3, 4, 5])
    placement_cube(day_path, cells, weights, None, row_shift, column_shift, tmp_path / "cube.npy")
    outside_cube(day_path, cells, weights, outside, row_shift, column_shift, tmp_path / "outside.npy")
    depth = np.load(tmp_path / "cube.npy")
    across = np.load(tmp_path / "outside.npy")
    r, c = np.divmod(cells, 9)
    for p in range(row_shift.size):
        rr, cc = r + row_shift[p], c + column_shift[p]
        field = totals[:, rr, cc].astype(np.float64) * COUNT_TO_IN
        expected = (field * weights * outside[rr, cc]).sum(axis=1) / weights.sum()
        assert np.allclose(across[:, p], expected, atol=1e-6)
        assert (across[:, p] <= depth[:, p] + 1e-6).all()
    assert (across[:, 0] == 0.0).all()


def test_cells_never_wet_in_the_record_hold_no_data(tmp_path):
    totals = np.zeros((50, 3, 4), dtype=np.uint16)
    totals[7, 0, 0] = 5
    totals[49, 2, 3] = 1
    totals[:, 1, 1] = 3
    np.save(tmp_path / "day_counts.npy", totals)
    wet = wet_cells(tmp_path / "day_counts.npy", batch=8)
    assert wet.tolist() == [[True, False, False, False], [False, True, False, False], [False, False, False, True]]


def test_outside_cube_with_every_cell_across_is_the_placement_cube_bit_for_bit(tmp_path):
    rng = np.random.default_rng(4)
    np.save(tmp_path / "d.npy", rng.integers(0, 900, size=(11, 10, 12)).astype(np.uint16))
    cells = np.array([r * 12 + c for r in range(3, 6) for c in range(2, 6)])
    weights = np.linspace(0.3, 1.0, cells.size)
    row_shift, column_shift = np.array([0, 1, -2, 3]), np.array([0, 2, 5, -1])
    placement_cube(tmp_path / "d.npy", cells, weights, None, row_shift, column_shift, tmp_path / "c.npy", batch=3, threads=2)
    outside_cube(tmp_path / "d.npy", cells, weights, np.ones((10, 12)), row_shift, column_shift, tmp_path / "o.npy", batch=3, threads=2)
    assert np.array_equal(np.load(tmp_path / "c.npy"), np.load(tmp_path / "o.npy"))


def test_strip_wedges_cover_the_grid_bound_sectors_only():
    import shapely

    wedge = strip_wedges((0.0, 0.0), [2], 1000.0)
    assert wedge.contains(shapely.Point(500.0, 10.0)) and not wedge.contains(shapely.Point(10.0, 500.0))
    both = strip_wedges((0.0, 0.0), [0, 2], 1000.0)
    assert both.contains(shapely.Point(10.0, 500.0)) and both.contains(shapely.Point(500.0, 10.0))
    assert not both.contains(shapely.Point(-500.0, -10.0))


def _square(x: float, y: float, half: float) -> list:
    """A closed square ring in longitude and latitude."""
    return [[x - half, y - half], [x + half, y - half], [x + half, y + half], [x - half, y + half], [x - half, y - half]]


def test_plan_grid_records_each_members_barrier_buffer_scope_lattice_and_placements(tmp_path, monkeypatch):
    # Arrange: a basin inside one barrier unit near (-96, 40), an alignment map far off the grid, the AORC store's coordinates.
    pytest.importorskip("pyogrio")
    import json
    from types import SimpleNamespace

    import stochastics.gridded.cache as cache_mod
    import stochastics.gridded.mirror.extract as extract_mod
    import stochastics.gridded.stamps as stamps_mod

    from stochastics.study.sst_steps import search_grid

    feature = lambda ring, code: {"type": "Feature", "properties": {"code": code}, "geometry": {"type": "Polygon", "coordinates": [ring]}}  # noqa: E731
    (tmp_path / "basin.geojson").write_text(json.dumps({"type": "FeatureCollection", "features": [feature(_square(-96.0, 40.0, 0.1), "b")]}), "utf-8")
    (tmp_path / "units.geojson").write_text(json.dumps({"type": "FeatureCollection", "features": [feature(_square(-96.0, 40.0, 0.5), "u")]}), "utf-8")
    spec = {"layer": str(tmp_path / "units.geojson"), "field": "code", "codes": ["u"]}
    (tmp_path / "barrier.json").write_text(json.dumps(spec), "utf-8")
    far = SimpleNamespace(transform=(4000.0, 0.0, -4.0e6, 0.0, -4000.0, -3.996e6), lower_left_x=-1000, lower_left_y=-1000, shape=(1, 1),
                          source_index=np.zeros((1, 1), dtype=np.int32), grid=SimpleNamespace(lat_index0=0, lon_index0=0, columns=1),
                          fingerprint="map", band_count=72)
    store = SimpleNamespace(latitude=np.arange(35.0, 45.0, 1.0 / 30.0), longitude=np.arange(-101.0, -91.0, 1.0 / 30.0))
    monkeypatch.setattr(extract_mod, "read_sampling_map", lambda path: far)
    monkeypatch.setattr(stamps_mod, "read_store_coordinates", lambda cache, year: store)
    monkeypatch.setattr(cache_mod, "ChunkCache", lambda root: None)
    member = search_grid.Member("b", tmp_path / "basin.geojson", tmp_path / "barrier.json")

    # Act
    plan = search_grid.plan_grid("g", [member], tmp_path / "align.shg4k", tmp_path / "cache")

    # Assert: the member records the barrier it was planned on, the local buffer of one cell, the lattice the build reads,
    # and its placements; the data covers the basin and nothing of the far alignment map is kept.
    record = plan.record["members"]["b"]
    from stochastics.domain.grow import barrier as barrier_mod

    assert record["barrier_spec"] == spec | {"layer": "units.geojson", "layer_sha256": barrier_mod.layer_sha256(tmp_path / "units.geojson")}
    assert record["barrier"] == "barrier.json"
    assert json.dumps(str(tmp_path))[1:-1] not in json.dumps(plan.record)  # names and digests, no machine path
    assert record["buffer_scope"] == "local" == search_grid.BUFFER_SCOPE
    assert record["buffer_km"] == pytest.approx(4.0) and record["lattice_km"] == search_grid.LATTICE_KM
    assert record["placements"] == member.layout.count > 0 and record["lattice_placements"] == search_grid.lattice_placements(member.layout).size
    assert record["home_spill"] == 0.0 and record["mask_cells"] == member.mask.count
    assert plan.record["alignment_cells_kept"] == 0 and plan.sampled.any()
    assert plan.data_polygon.contains(member.basin)
