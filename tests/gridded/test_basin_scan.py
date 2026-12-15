"""Basin scans compared with direct time/cell enumeration and source-aware resume."""

import numpy as np
import pytest

from stochastics.gridded.basin_geometry import BasinDefinition
from stochastics.gridded.cache import ChunkCache
from stochastics.gridded.conventions import FILL_VALUE, SCALE_FACTOR
from stochastics.gridded.scan_geometry import GeometryGrid


@pytest.fixture
def basin_record(tmp_path, synthetic_store, synthetic_cache):
    cache = ChunkCache(tmp_path / "cache")
    values = np.arange(48 * 4, dtype=np.int16).reshape(48, 2, 2) % 17
    values[15, 0, 0] = FILL_VALUE
    entries = {}
    for year, first, data in [(1980, "1980-12-31T00", values[:24]), (1981, "1981-01-01T00", values[24:])]:
        objects = synthetic_store(year, first, data, np.array([0.5, 1.5]), np.array([0.5, 1.5]), chunks=(12, 2, 2))
        entries[year] = synthetic_cache(cache, year, objects)
    cache.write_snapshot(entries)
    basin = BasinDefinition(
        GeometryGrid(0, 0, 2, 2, 0.5, 0.5, 1.0, 1.0),
        [[1.0, 0.5], [0.0, 1.0]],
        [[4.0, 4.0], [2.0, 2.0]],
        {"A": [[1.0, 0.5], [0.0, 0.0]], "B": [[0.0, 0.0], [0.0, 1.0]]},
    )
    return cache, basin, values


@pytest.mark.parametrize("cell_maxima", [True, False])
def test_scan_matches_direct_windows_and_excludes_missing_support(basin_record, tmp_path, cell_maxima):
    from stochastics.gridded.basin import plan_basin_scan, scan_basin

    cache, basin, values = basin_record
    plan = plan_basin_scan(
        basin,
        first_start="1980-12-31T00",
        last_start="1981-01-01T20",
        durations_h=(2, 3),
        cache=cache,
        include_cell_maxima=cell_maxima,
    )
    result = scan_basin(plan, cache=cache, work_root=tmp_path / "work", workers=2)
    cells = values.reshape(48, -1)[:, [0, 1, 3]]
    for duration in (2, 3):
        expected = []
        for start in range(45):
            block = cells[start + 1 : start + duration + 1]
            expected.append(
                np.nan if np.any(block == FILL_VALUE) else np.sum(block.sum(axis=0) * [0.5, 0.25, 0.25]) * SCALE_FACTOR
            )
        np.testing.assert_allclose(result.depths_mm[duration], expected, atol=1e-12, rtol=0)
    assert not result.eligible_years.any()
    assert (result.cell_maxima_mm is None) == (not cell_maxima)


def test_24_48_72_hour_summaries_use_hourly_starts_and_complete_year_halo(tmp_path, synthetic_store, synthetic_cache):
    """Compare home-basin and independently timed point maxima with direct sums."""
    from stochastics.gridded.basin import plan_basin_scan, scan_basin

    cache = ChunkCache(tmp_path / "cache")
    values = np.zeros((144, 2, 2), dtype=np.int16)
    values[20:29, 0, 0] = 100
    values[34:43, 0, 1] = 80
    values[110, 0, 1] = FILL_VALUE
    entries = {}
    for year, first, data in [(2000, "2000-12-31T00", values[:24]), (2001, "2001-01-01T00", values[24:])]:
        entries[year] = synthetic_cache(
            cache,
            year,
            synthetic_store(year, first, data, np.array([0.5, 1.5]), np.array([0.5, 1.5]), chunks=(12, 2, 2)),
        )
    cache.write_snapshot(entries)
    basin = BasinDefinition(
        GeometryGrid(0, 0, 2, 2, 0.5, 0.5, 1.0, 1.0), [[1.0, 1.0], [0.0, 0.0]], [[3.0, 1.0], [1.0, 1.0]]
    )
    plan = plan_basin_scan(
        basin, first_start="2000-12-31T00", last_start="2001-01-02T23", durations_h=(24, 48, 72), cache=cache
    )
    result = scan_basin(plan, cache=cache, work_root=tmp_path / "work")
    for di, duration in enumerate((24, 48, 72)):
        blocks = [values[i + 1 : i + 1 + duration, 0, :] for i in range(72)]
        valid = [not np.any(block == FILL_VALUE) for block in blocks]
        point = np.array([block.sum(axis=0) * SCALE_FACTOR for block in blocks])
        expected = np.where(valid, point @ [0.75, 0.25], np.nan)
        np.testing.assert_allclose(result.depths_mm[duration], expected, atol=1e-12, rtol=0)
        for yi, indices in enumerate((np.arange(24), np.arange(24, 72))):
            complete = indices[np.asarray(valid)[indices]]
            np.testing.assert_allclose(result.basin_maxima_mm[yi, di], np.max(expected[complete]))
            np.testing.assert_allclose(result.cell_maxima_mm[yi, di], point[complete].max(axis=0))
    assert not result.eligible_years.any()  # Partial calendar years cannot supply AMS anchors.


def test_resume_worker_counts_and_serialized_summary_preserve_results(basin_record, tmp_path):
    from stochastics.gridded.basin import plan_basin_scan, scan_basin, read_basin_scan

    cache, basin, _ = basin_record
    plan = plan_basin_scan(
        basin, first_start="1980-12-31T00", last_start="1981-01-01T20", durations_h=(3,), cache=cache
    )
    first = scan_basin(plan, cache=cache, work_root=tmp_path / "work", workers=1)
    second = scan_basin(plan, cache=cache, work_root=tmp_path / "work", workers=2)
    assert second.years_reused == (1980, 1981)
    np.testing.assert_array_equal(first.depths_mm[3], second.depths_mm[3])
    loaded = read_basin_scan(first.work_dir)
    np.testing.assert_array_equal(loaded.depths_mm[3], first.depths_mm[3])
    assert loaded.plan.basin.fingerprint == basin.fingerprint
    assert loaded.fingerprint == first.fingerprint


def test_changed_precipitation_source_refuses_checkpoint(basin_record, tmp_path):
    from stochastics.gridded.basin import plan_basin_scan, scan_basin

    cache, basin, _ = basin_record
    plan = plan_basin_scan(
        basin, first_start="1980-12-31T00", last_start="1980-12-31T20", durations_h=(3,), cache=cache
    )
    scan_basin(plan, cache=cache, work_root=tmp_path / "work")
    key = "APCP_surface/0.0.0"
    cache.put_object(1980, key, b"changed source bytes", "", "", replace_existing=True)
    cache.flush(1980)
    with pytest.raises(ValueError, match="checkpoint|changed"):
        scan_basin(plan, cache=cache, work_root=tmp_path / "work")


def test_leap_year_cell_maxima_are_independent_in_time(tmp_path, synthetic_store, synthetic_cache):
    from stochastics.gridded.basin import plan_basin_scan, scan_basin

    cache = ChunkCache(tmp_path / "cache")
    counts = np.zeros((8784, 2, 2), dtype=np.int16)
    counts[100, 0, 0] = 100
    counts[200, 0, 1] = 200
    entries = {}
    for year, data in [(2000, counts), (2001, np.zeros((3, 2, 2), dtype=np.int16))]:
        entries[year] = synthetic_cache(
            cache,
            year,
            synthetic_store(
                year, f"{year}-01-01T00", data, np.array([0.5, 1.5]), np.array([0.5, 1.5]), chunks=(144, 2, 2)
            ),
        )
    cache.write_snapshot(entries)
    basin = BasinDefinition(GeometryGrid(0, 0, 2, 2, 0.5, 0.5, 1.0, 1.0), [[1.0, 1.0], [0.0, 0.0]], np.ones((2, 2)))
    plan = plan_basin_scan(
        basin, first_start="2000-01-01T00", last_start="2000-12-31T23", durations_h=(2, 3), cache=cache
    )
    result = scan_basin(plan, cache=cache, work_root=tmp_path / "work")
    assert result.eligible_years.tolist() == [True]
    np.testing.assert_allclose(result.cell_maxima_mm[0], [[100 * SCALE_FACTOR, 200 * SCALE_FACTOR]] * 2)
    np.testing.assert_allclose(result.basin_maxima_mm[0], [100 * SCALE_FACTOR] * 2)


def test_memory_budget_refuses_before_scanning(basin_record, tmp_path):
    from stochastics.gridded.basin import plan_basin_scan, scan_basin

    cache, basin, _ = basin_record
    plan = plan_basin_scan(
        basin, first_start="1980-12-31T00", last_start="1980-12-31T20", cache=cache, durations_h=(3,)
    )
    with pytest.raises(ValueError, match="memory"):
        scan_basin(plan, cache=cache, work_root=tmp_path / "work", memory_budget_mb=0.001)


def test_absent_following_store_makes_halo_ineligible(basin_record, tmp_path):
    from stochastics.gridded.basin import plan_basin_scan, scan_basin

    cache, basin, _ = basin_record
    snapshot = cache.read_snapshot()
    snapshot[1981] = None
    cache.write_snapshot(snapshot)
    plan = plan_basin_scan(
        basin, first_start="1980-12-31T22", last_start="1980-12-31T23", durations_h=(3,), cache=cache
    )
    result = scan_basin(plan, cache=cache, work_root=tmp_path / "work")
    assert np.isnan(result.depths_mm[3]).all()
    assert not result.eligible_years.any()


def test_corrupted_summary_is_refused(basin_record, tmp_path):
    from stochastics.gridded.basin import plan_basin_scan, scan_basin, read_basin_scan

    cache, basin, _ = basin_record
    plan = plan_basin_scan(
        basin, first_start="1980-12-31T00", last_start="1980-12-31T20", durations_h=(3,), cache=cache
    )
    result = scan_basin(plan, cache=cache, work_root=tmp_path / "work")
    (result.work_dir / "summary.npz").write_bytes(b"interrupted or corrupted")
    with pytest.raises(ValueError, match="digest"):
        read_basin_scan(result.work_dir)


@pytest.mark.parametrize("convention", ["store-declared", "exact-decimal", "legacy-float32"])
def test_decode_conventions_and_separate_worker_runs(basin_record, tmp_path, convention):
    from stochastics.gridded.basin import plan_basin_scan, scan_basin

    cache, basin, values = basin_record
    plan = plan_basin_scan(
        basin,
        first_start="1980-12-31T00",
        last_start="1981-01-01T20",
        durations_h=(1, 3),
        cache=cache,
        decode_convention=convention,
    )
    serial = scan_basin(plan, cache=cache, work_root=tmp_path / "serial", workers=1)
    parallel = scan_basin(plan, cache=cache, work_root=tmp_path / "parallel", workers=2)
    np.testing.assert_array_equal(serial.depths_mm[3], parallel.depths_mm[3])
    np.testing.assert_array_equal(serial.cell_maxima_mm, parallel.cell_maxima_mm)
    raw = values[1:4].reshape(3, 4)[:, [0, 1, 3]].astype(float)
    decoded = raw / 10 if convention == "exact-decimal" else raw * SCALE_FACTOR
    if convention == "legacy-float32":
        decoded = decoded.astype(np.float32).astype(float)
    assert serial.depths_mm[3][0] == pytest.approx(np.sum(decoded * [0.5, 0.25, 0.25]), abs=1e-12)


@pytest.mark.parametrize("resume", [False, True])
def test_changed_coordinate_objects_refuse_existing_plan(basin_record, tmp_path, synthetic_store, resume):
    from stochastics.gridded.basin import plan_basin_scan, scan_basin

    cache, basin, values = basin_record
    plan = plan_basin_scan(
        basin, first_start="1980-12-31T00", last_start="1980-12-31T20", durations_h=(3,), cache=cache
    )
    if resume:
        scan_basin(plan, cache=cache, work_root=tmp_path / "work")
    changed = synthetic_store(
        1980, "1980-12-31T00", values[:24], np.array([10.5, 11.5]), np.array([0.5, 1.5]), chunks=(12, 2, 2)
    )
    cache.put_object(1980, "latitude/0", changed["latitude/0"], "", "", replace_existing=True)
    cache.flush(1980)
    with pytest.raises(ValueError, match="changed"):
        scan_basin(plan, cache=cache, work_root=tmp_path / "work")


def test_plan_source_pins_and_chunk_lists_are_immutable(basin_record):
    from stochastics.gridded.basin import plan_basin_scan

    cache, basin, _ = basin_record
    plan = plan_basin_scan(
        basin, first_start="1980-12-31T00", last_start="1980-12-31T20", durations_h=(3,), cache=cache
    )
    with pytest.raises(TypeError):
        plan.environment["numpy"] = "changed"
    with pytest.raises(TypeError):
        plan.availability["1980"]["etag"] = "changed"
    with pytest.raises(TypeError):
        plan.chunk_keys[1980][0] = "changed"


def test_padding_pins_coordinates_from_stores_outside_original_scan(basin_record, tmp_path):
    from stochastics.gridded.basin import plan_basin_scan, scan_basin
    from stochastics.gridded.storms import select_top_storms, extract_storm_templates

    cache, basin, _ = basin_record
    plan = plan_basin_scan(
        basin, first_start="1980-12-31T20", last_start="1980-12-31T20", durations_h=(1,), cache=cache
    )
    result = scan_basin(plan, cache=cache, work_root=tmp_path / "work")
    assert not any(e[0] == 1981 for e in result.input_entries)
    selection = select_top_storms(result, duration_h=1, count=1)
    templates = extract_storm_templates(selection, cache=cache, padding_after_h=4)
    assert any(e[:2] == (1981, "latitude/0") for e in templates.input_entries)
    assert any(e[:2] == (1981, "longitude/0") for e in templates.input_entries)


@pytest.mark.parametrize("count", [5000, -1])
def test_hourly_quality_flags_retain_large_values_and_refuse_negative_observations(
    tmp_path, synthetic_store, synthetic_cache, count
):
    from stochastics.gridded.basin import plan_basin_scan, scan_basin

    cache = ChunkCache(tmp_path / "cache")
    values = np.zeros((3, 2, 2), dtype=np.int16)
    values[1, 0, 0] = count
    entry = synthetic_cache(
        cache,
        2000,
        synthetic_store(2000, "2000-01-01T00", values, np.array([0.5, 1.5]), np.array([0.5, 1.5]), chunks=(12, 2, 2)),
    )
    cache.write_snapshot({2000: entry})
    basin = BasinDefinition(GeometryGrid(0, 0, 2, 2, 0.5, 0.5, 1, 1), [[1, 0], [0, 0]], np.ones((2, 2)))
    plan = plan_basin_scan(
        basin, first_start="2000-01-01T00", last_start="2000-01-01T00", durations_h=(1,), cache=cache
    )
    if count < 0:
        with pytest.raises(ValueError, match="Negative observed"):
            scan_basin(plan, cache=cache, work_root=tmp_path / "work")
    else:
        result = scan_basin(plan, cache=cache, work_root=tmp_path / "work")
        assert result.depths_mm[1][0] == count * SCALE_FACTOR
        assert result.quality[0]["flagged_cell_hours"] == 1


def test_the_arf_command_assesses_a_summary_without_dotnet(basin_record, tmp_path):
    """``stochastics gridded arf`` reads a cell-maxima summary and writes the assessment, dotnet-free."""
    import json

    from stochastics.gridded.basin import plan_basin_scan, scan_basin
    from stochastics.cli.gridded import main

    cache, basin, _ = basin_record
    plan = plan_basin_scan(
        basin,
        first_start="1980-12-31T00",
        last_start="1981-01-01T20",
        durations_h=(3,),
        cache=cache,
        include_cell_maxima=True,
    )
    result = scan_basin(plan, cache=cache, work_root=tmp_path / "work", workers=1)
    assert main(["arf", "--scan", str(result.work_dir), "--out", str(tmp_path / "arf")]) == 0
    document = json.loads((tmp_path / "arf.json").read_text(encoding="utf-8"))
    assert document["kind"] == "grid-cell-to-basin-arf" and document["method"] == "empirical-weibull"
    assert [row["status"] for row in document["rows"]] == ["insufficient_years"] * 4


def _left_to_right(values):
    """Plain left-to-right binary64 sum from 0.0, the declared reduction order."""
    total = 0.0
    for value in values:
        total += float(value)
    return total


def test_window_depths_are_sequential_sums_of_sequential_cell_means(tmp_path, synthetic_store, synthetic_cache):
    """Hourly means sum cells in order and window totals sum hours in order, bit for bit."""
    from stochastics.gridded.basin import plan_basin_scan, scan_basin

    rng = np.random.default_rng(1)
    hours = 600
    counts = (rng.gamma(0.3, 60.0, size=(hours, 2, 2)) * (rng.random((hours, 2, 2)) < 0.6)).astype(np.int16)
    cache = ChunkCache(tmp_path / "cache")
    entry = synthetic_cache(
        cache,
        2003,
        synthetic_store(2003, "2003-01-01T00", counts, np.array([0.5, 1.5]), np.array([0.5, 1.5]), chunks=(48, 2, 2)),
    )
    cache.write_snapshot({2003: entry})
    basin = BasinDefinition(
        GeometryGrid(0, 0, 2, 2, 0.5, 0.5, 1.0, 1.0), [[1.0, 0.7], [0.3, 1.0]], [[3.0, 7.0], [11.0, 13.0]]
    )
    durations = (24, 72)
    starts = hours - max(durations)
    plan = plan_basin_scan(
        basin,
        first_start="2003-01-01T00",
        last_start=str(np.datetime64("2003-01-01T00") + np.timedelta64(starts - 1, "h")),
        durations_h=durations,
        cache=cache,
        include_cell_maxima=False,
    )
    result = scan_basin(plan, cache=cache, work_root=tmp_path / "work")
    cells = counts.reshape(hours, -1)[:, basin.cell_indices].astype(np.int64)
    hourly = [_left_to_right(row * basin.weights) for row in cells]
    differs = 0
    for duration in durations:
        expected = np.array([_left_to_right(hourly[s + 1 : s + 1 + duration]) for s in range(starts)]) * SCALE_FACTOR
        np.testing.assert_array_equal(result.depths_mm[duration], expected)
        differs += int(np.count_nonzero(np.convolve(hourly, np.ones(duration), "valid")[1 : starts + 1] * SCALE_FACTOR
                                        != expected))
    assert differs > 0  # the record exercises a case where a vectorized sum rounds differently
