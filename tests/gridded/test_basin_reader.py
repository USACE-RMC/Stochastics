"""Sparse block reads must not require archive tiles outside positive basin support."""

import numpy as np

from stochastics.gridded.cache import ChunkCache
from stochastics.gridded.scan_geometry import GeometryGrid


def test_sparse_reader_skips_uncached_tiles_and_keeps_hourly_counts(tmp_path, synthetic_store, synthetic_cache):
    from stochastics.gridded.basin_geometry import BasinDefinition
    from stochastics.gridded.basin_reader import BasinBlockReader, basin_chunk_keys

    cache = ChunkCache(tmp_path / "cache")
    counts = np.arange(30 * 4 * 6, dtype=np.int16).reshape(30, 4, 6)
    objects = synthetic_store(
        1980, "1980-01-01T00", counts, np.arange(4.0) + 0.5, np.arange(6.0) + 0.5, chunks=(12, 2, 2)
    )
    missing = [k for k in objects if k.startswith("APCP_surface/") and k.split(".")[-1] == "1"]
    entry = synthetic_cache(cache, 1980, objects, missing=missing)
    cache.write_snapshot({1980: entry})
    mask = np.zeros((4, 6))
    mask[0, 0] = mask[3, 5] = 1
    basin = BasinDefinition(GeometryGrid(0, 0, 4, 6, 0.5, 0.5, 1.0, 1.0), mask, np.ones((4, 6)))
    plan = basin_chunk_keys(cache, basin, "1980-01-01T00", "1980-01-01T20", 3)
    assert plan == {1980: ["APCP_surface/0.0.0", "APCP_surface/0.1.2", "APCP_surface/1.0.0", "APCP_surface/1.1.2"]}
    reader = BasinBlockReader(cache, basin, years=[1980])
    blocks = list(reader.blocks("1980-01-01T01", "1980-01-01T23", block_hours=7))
    values = np.concatenate([v for _, v in blocks])
    np.testing.assert_array_equal(values, counts[1:24].reshape(23, -1)[:, [0, 23]])
    read = {k for _, k, _ in reader.input_entries() if k.startswith("APCP_surface/")}
    assert read == set(plan[1980])


def test_sparse_reader_marks_unseen_and_absent_observations(tmp_path, synthetic_store, synthetic_cache):
    from stochastics.gridded.basin_geometry import BasinDefinition
    from stochastics.gridded.basin_reader import BasinBlockReader
    from stochastics.gridded.conventions import FILL_VALUE

    cache = ChunkCache(tmp_path / "cache")
    objects = synthetic_store(
        1980, "1980-01-01T00", np.ones((3, 2, 2), dtype=np.int16), np.arange(2.0) + 0.5, np.arange(2.0) + 0.5
    )
    entry = synthetic_cache(cache, 1980, objects, absent=["APCP_surface/0.0.0"])
    cache.write_snapshot({1980: entry})
    basin = BasinDefinition(GeometryGrid(0, 0, 2, 2, 0.5, 0.5, 1.0, 1.0), np.ones((2, 2)), np.ones((2, 2)))
    blocks = list(BasinBlockReader(cache, basin, years=[1980]).blocks("1980-01-01T01", "1980-01-01T05"))
    assert np.all(np.concatenate([v for _, v in blocks]) == FILL_VALUE)
