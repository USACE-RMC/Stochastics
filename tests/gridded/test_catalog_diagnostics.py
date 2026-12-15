"""Catalog concentration diagnostics preserve placement, support and integrity."""

from datetime import datetime
import numpy as np
import pytest
from stochastics.gridded.assemble import StormBlock
from stochastics.geometry import Grid
from stochastics.catalog.blob import BlobProvenance, write_blob, BlobIntegrityError


def test_recorded_table_ratios_retain_native_provenance_and_are_not_frequency_arf():
    from stochastics.gridded.catalog_diagnostics import catalog_table_diagnostics

    rows = catalog_table_diagnostics(
        [{"storm_date": "2000-01-01T00", "mean": 2, "max": 4}], basin_fingerprint="a", expected_basin_fingerprint="a"
    )
    assert rows[0]["event_ratio"] == 0.5
    assert rows[0]["kind"] == "recorded_event_ratio"
    assert rows[0]["completeness"] == "unknown"
    with pytest.raises(ValueError, match="basin"):
        catalog_table_diagnostics([], basin_fingerprint="a", expected_basin_fingerprint="b")


def test_blob_diagnostics_use_home_or_explicit_offset_and_verify_whole_blob(tmp_path):
    from stochastics.gridded.catalog_diagnostics import catalog_storm_diagnostics

    grid = Grid(0, 0, 1, 1, 1, 3, "test")
    # SourceRow/Column are informational and must not silently translate the basin.
    block = np.array([[[1, 3, 8]], [[1, 3, 8]], [[0, 0, 0]]], dtype=np.float32)
    storm = StormBlock(datetime(2000, 1, 1), block, 0, 0, 0, 2, 24)
    path = tmp_path / "s.catalog"
    write_blob(path, grid, [storm], 10, provenance=BlobProvenance(selection="test"))
    args = dict(grid=grid, weights=np.array([[0.5, 0.5, 0.0]]), duration_h=2, basin_fingerprint="a", depth_unit="mm")
    rows = catalog_storm_diagnostics(path, **args)
    assert rows[0]["basin_depth"] == 4 and rows[0]["maximum_cell_depth"] == 6
    assert rows[0]["event_ratio"] == pytest.approx(2 / 3)
    assert rows[0]["completeness"] == "unknown"
    shifted = catalog_storm_diagnostics(path, offset=(0, 1), **args)
    assert shifted[0]["basin_depth"] == 11
    short = catalog_storm_diagnostics(path, **dict(args, duration_h=4))
    assert short[0]["status"] == "insufficient_duration"
    cropped = catalog_storm_diagnostics(path, offset=(0, 2), **args)
    assert cropped[0]["status"] == "insufficient_footprint"
    with path.open("r+b") as handle:
        handle.seek(-1, 2)
        handle.write(b"z")
    with pytest.raises(BlobIntegrityError):
        catalog_storm_diagnostics(path, **args)


def test_known_unobserved_catalog_support_is_not_treated_as_zero(tmp_path):
    from stochastics.gridded.catalog_diagnostics import catalog_storm_diagnostics

    grid = Grid(0, 0, 1, 1, 1, 2, "test")
    storm = StormBlock(datetime(2000, 1, 1), np.array([[[4, 0]], [[4, 0]]], dtype=np.float32), 0, 0, 0, 0, 4)
    args = dict(grid=grid, weights=np.ones((1, 2)), duration_h=2, basin_fingerprint="b", depth_unit="mm")
    path = tmp_path / "known.catalog"
    write_blob(
        path, grid, [storm], 10, provenance=BlobProvenance(selection="test"), data_valid=np.array([[True, False]])
    )
    row = catalog_storm_diagnostics(path, **args)[0]
    assert row["status"] == "known_unobserved_support" and row["event_ratio"] is None
    assert row["completeness"] == "known_incomplete"
    first = row["validity_fingerprint"]
    write_blob(
        path, grid, [storm], 10, provenance=BlobProvenance(selection="test"), data_valid=np.ones((1, 2), dtype=bool)
    )
    changed = catalog_storm_diagnostics(path, **args)[0]
    assert changed["catalog_fingerprint"] == row["catalog_fingerprint"]
    assert changed["validity_fingerprint"] != first


def test_invalid_native_step_returns_deliberate_status(tmp_path):
    from stochastics.gridded.catalog_diagnostics import catalog_storm_diagnostics

    grid = Grid(0, 0, 1, 1, 1, 1, "test")
    storm = StormBlock(datetime(2000, 1, 1), np.ones((2, 1, 1), dtype=np.float32), 0, 0, 0, 0, 2, step_hours=0)
    path = tmp_path / "bad-step.catalog"
    write_blob(path, grid, [storm], 10, provenance=BlobProvenance(selection="test"))
    assert (
        catalog_storm_diagnostics(path, grid=grid, weights=[[1]], duration_h=2, basin_fingerprint="b", depth_unit="mm")[
            0
        ]["status"]
        == "incompatible_time_step"
    )


def test_a_loaded_catalog_reduces_as_its_blob_does(tmp_path):
    from stochastics.gridded.catalog_diagnostics import catalog_storm_diagnostics
    from stochastics.catalog.blob import load_blob

    grid = Grid(0, 0, 1, 1, 1, 3, "test")
    storms = [
        StormBlock(
            datetime(2000, 1, 1), np.array([[[1, 3, 8]], [[1, 3, 8]], [[0, 0, 0]]], dtype=np.float32), 0, 0, 0, 2, 24
        ),
        StormBlock(datetime(2001, 6, 1, 6), np.array([[[2, 0]], [[5, 1]]], dtype=np.float32), 0, 1, 0, 1, 8),
    ]
    path = tmp_path / "two.catalog"
    write_blob(path, grid, storms, 10, provenance=BlobProvenance(selection="test"))
    args = dict(grid=grid, weights=np.array([[0.5, 0.5, 0.0]]), duration_h=2, basin_fingerprint="a", depth_unit="mm")
    catalog = load_blob(path)[0]
    for offset in ((0, 0), (0, 1)):
        assert catalog_storm_diagnostics(catalog, offset=offset, **args) == catalog_storm_diagnostics(
            path, offset=offset, **args
        )
    with pytest.raises(ValueError, match="grid"):
        catalog_storm_diagnostics(catalog, **dict(args, grid=Grid(0, 0, 1, 1, 1, 3, "other")))


def test_window_and_basin_sums_follow_the_declared_sequential_order(tmp_path):
    """Each cell's window is summed afresh in time order and cells are weighted in cell order."""
    from stochastics.gridded.catalog_diagnostics import catalog_storm_diagnostics

    rng = np.random.default_rng(7)
    steps, columns, duration = 60, 200, 24
    scale = 10.0 ** rng.uniform(-9, 4, size=(steps, 1, columns))
    block = (rng.gamma(0.4, 3.0, size=(steps, 1, columns)) * scale).astype(np.float32)
    grid = Grid(0, 0, 1, 1, 1, columns, "test")
    path = tmp_path / "seq.catalog"
    write_blob(path, grid, [StormBlock(datetime(2000, 1, 1), block, 0, 0, 0, 0, 24)], 10,
               provenance=BlobProvenance(selection="test"))
    raw = rng.random((1, columns)) + 0.1
    row = catalog_storm_diagnostics(path, grid=grid, weights=raw, duration_h=duration, basin_fingerprint="s",
                                    depth_unit="mm")[0]
    weights = raw[0] / raw.sum()
    values = block[:, 0, :].astype(np.float64)
    sums = np.zeros((steps - duration + 1, columns))
    for s in range(sums.shape[0]):
        for c in range(columns):
            total = 0.0
            for k in range(duration):
                total += values[s + k, c]
            sums[s, c] = total
    means = []
    for s in range(sums.shape[0]):
        total = 0.0
        for c in range(columns):
            total += sums[s, c] * weights[c]
        means.append(total)
    best = int(np.argmax(means))
    assert row["basin_depth"] == means[best]
    assert row["maximum_cell_depth"] == sums[best].max()
