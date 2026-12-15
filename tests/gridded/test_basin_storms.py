"""Historical ranking must use complete basin windows and preserve source interval timing."""

import numpy as np
import pytest


def test_greedy_selection_matches_global_order_and_earliest_ties():
    from stochastics.gridded.storms import _select_indices

    starts = np.arange(14, dtype=np.int64)
    depths = np.array([0, 10, 9, 8, 0, np.nan, 10, 10, 0, 7, 0, 0, 6, 0.0])
    np.testing.assert_array_equal(_select_indices(starts, depths, 5, 3), [1, 6, 9, 12])


def test_separation_is_checked_before_any_extraction():
    from stochastics.gridded.storms import _select_indices

    with pytest.raises(ValueError):
        _select_indices(np.arange(3), np.ones(3), 0, 3)


def test_extract_uses_only_selected_windows_and_returns_end_stamps(tmp_path, synthetic_store, synthetic_cache):
    from stochastics.gridded.basin import plan_basin_scan, scan_basin
    from stochastics.gridded.basin_geometry import BasinDefinition
    from stochastics.gridded.cache import ChunkCache
    from stochastics.gridded.scan_geometry import GeometryGrid
    from stochastics.gridded.conventions import SCALE_FACTOR
    from stochastics.gridded.storms import select_top_storms, extract_storm_templates

    cache = ChunkCache(tmp_path / "cache")
    values = np.zeros((30, 2, 2), dtype=np.int16)
    values[5:8, 0, 0] = 100
    values[5:8, 0, 1] = 200
    values[20:23, 0, 0] = 50
    values[20:23, 0, 1] = 100
    entry = synthetic_cache(
        cache,
        1980,
        synthetic_store(1980, "1980-01-01T00", values, np.array([0.5, 1.5]), np.array([0.5, 1.5]), chunks=(12, 2, 2)),
    )
    cache.write_snapshot({1980: entry})
    basin = BasinDefinition(
        GeometryGrid(0, 0, 2, 2, 0.5, 0.5, 1.0, 1.0),
        [[1.0, 1.0], [0.0, 0.0]],
        np.ones((2, 2)),
        {"A": [[1.0, 0.0], [0.0, 0.0]], "B": [[0.0, 1.0], [0.0, 0.0]]},
    )
    plan = plan_basin_scan(
        basin, first_start="1980-01-01T00", last_start="1980-01-02T02", durations_h=(3,), cache=cache
    )
    result = scan_basin(plan, cache=cache, work_root=tmp_path / "work")
    selected = select_top_storms(result, duration_h=3, count=2)
    templates = extract_storm_templates(selected, basin=basin, cache=cache)
    assert selected.starts.tolist() == [np.datetime64("1980-01-01T04", "s"), np.datetime64("1980-01-01T19", "s")]
    np.testing.assert_allclose(templates.basin_mm[0], np.full(3, 150 * SCALE_FACTOR))
    np.testing.assert_allclose(templates.subbasin_mm["A"][0], np.full(3, 100 * SCALE_FACTOR))
    assert templates.end_stamps[0, 0] == np.datetime64("1980-01-01T05", "s")
    assert templates.basin_mm.shape == (2, 3)
    from stochastics.gridded.storms import write_storm_templates, read_storm_templates

    write_storm_templates(templates, tmp_path / "templates")
    restored = read_storm_templates(tmp_path / "templates")
    np.testing.assert_array_equal(restored.end_stamps, templates.end_stamps)
    np.testing.assert_array_equal(restored.basin_mm, templates.basin_mm)
    assert restored.basin.fingerprint == basin.fingerprint


def test_template_means_sum_cells_in_order_like_the_basin_series(tmp_path, synthetic_store, synthetic_cache):
    """Template hourly means equal the sequential cell-order kernel of the basin series, bit for bit."""
    from stochastics.gridded.basin import plan_basin_scan, scan_basin
    from stochastics.gridded.basin_geometry import BasinDefinition
    from stochastics.gridded.cache import ChunkCache
    from stochastics.gridded.conventions import SCALE_FACTOR
    from stochastics.gridded.scan_geometry import GeometryGrid
    from stochastics.gridded.storms import extract_storm_templates, select_top_storms

    rng = np.random.default_rng(3)
    rows, columns, hours = 12, 14, 40
    counts = rng.integers(0, 400, size=(hours, rows, columns)).astype(np.int16)
    cache = ChunkCache(tmp_path / "cache")
    latitudes, longitudes = np.arange(rows) + 0.5, np.arange(columns) + 0.5
    entry = synthetic_cache(
        cache, 1990, synthetic_store(1990, "1990-01-01T00", counts, latitudes, longitudes, chunks=(12, rows, columns))
    )
    cache.write_snapshot({1990: entry})
    areas = rng.random((rows, columns)) + 0.5
    basin = BasinDefinition(
        GeometryGrid(0, 0, rows, columns, 0.5, 0.5, 1.0, 1.0),
        np.ones((rows, columns)),
        areas,
        {"A": (half := (rng.random((rows, columns)) < 0.5).astype(float)), "B": 1.0 - half},
    )
    plan = plan_basin_scan(
        basin, first_start="1990-01-01T00", last_start="1990-01-01T20", durations_h=(6,), cache=cache
    )
    scan = scan_basin(plan, cache=cache, work_root=tmp_path / "work")
    templates = extract_storm_templates(select_top_storms(scan, duration_h=6, count=1), cache=cache)
    start = int((templates.end_stamps[0, 0] - np.datetime64("1990-01-01T00", "s")) // np.timedelta64(3600, "s"))
    cells = counts.reshape(hours, -1)[start : start + 6][:, basin.cell_indices] * SCALE_FACTOR

    def sequential(weights):
        out = []
        for row in cells:
            total = 0.0
            for value, weight in zip(row.tolist(), weights.tolist()):
                total += value * weight
            out.append(total)
        return np.array(out)

    expected = sequential(basin.weights)
    np.testing.assert_array_equal(templates.basin_mm[0], expected)
    np.testing.assert_array_equal(templates.subbasin_mm["A"][0], sequential(basin.subbasin_weights["A"]))
