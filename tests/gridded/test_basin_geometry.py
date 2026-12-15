"""Physical basin weights and geometry identities, independent of rainfall processing."""

import json

import numpy as np
import pytest

from stochastics.gridded.scan_geometry import GeometryGrid


def test_physical_weights_use_overlap_times_area_and_are_immutable():
    from stochastics.gridded.basin_geometry import BasinDefinition

    grid = GeometryGrid(0, 0, 2, 2, 40., -100., .5, .5)
    fractions = np.array([[1., .5], [0., 1.]])
    areas = np.array([[4., 4.], [2., 2.]])
    basin = BasinDefinition(grid, fractions, areas)
    np.testing.assert_allclose(basin.weights, [.5, .25, .25])
    np.testing.assert_array_equal(basin.cell_indices, [0, 1, 3])
    assert basin.area_m2 == 8.
    fractions[:] = 0
    assert basin.area_m2 == 8.
    with pytest.raises(ValueError):
        basin.weights[0] = 0


def test_compatibility_weights_and_fingerprints_distinguish_area_policy():
    from stochastics.gridded.basin_geometry import BasinDefinition

    grid = GeometryGrid(0, 0, 1, 2, 40., -100., .5, .5)
    physical = BasinDefinition(grid, [[1., .5]], [[2., 1.]])
    compatible = BasinDefinition(grid, [[1., .5]], [[2., 1.]], weighting="area-fraction")
    np.testing.assert_allclose(compatible.weights, [2/3, 1/3])
    assert physical.fingerprint != compatible.fingerprint
    assert physical.fingerprint == BasinDefinition(grid, [[1., .5]], [[2., 1.]]).fingerprint


def test_subbasin_partition_cannot_extend_beyond_basin_or_overlap():
    from stochastics.gridded.basin_geometry import BasinDefinition

    grid = GeometryGrid(0, 0, 1, 2, 40., -100., .5, .5)
    with pytest.raises(ValueError, match="partition"):
        BasinDefinition(grid, [[1., .5]], [[2., 1.]], subbasin_fractions={"A": [[1., 1.]]})
    good = BasinDefinition(grid, [[1., .5]], [[2., 1.]],
                           subbasin_fractions={"A": [[1., 0.]], "B": [[0., .5]]})
    np.testing.assert_allclose(good.subbasin_weights["B"], [0., 1.])
    assert dict(good.subbasin_areas_m2) == {"A": 2., "B": .5}


@pytest.mark.parametrize("fractions", [[[0., 0.]], [[1.1, 0.]], [[np.nan, 1.]], [[-1., 1.]]])
def test_invalid_overlap_is_rejected(fractions):
    from stochastics.gridded.basin_geometry import BasinDefinition

    with pytest.raises(ValueError):
        BasinDefinition(GeometryGrid(0, 0, 1, 2, 40., -100., .5, .5), fractions, [[1., 1.]])


def test_geojson_hole_and_disjoint_part_use_real_rasterizer(tmp_path, synthetic_store, synthetic_cache):
    from stochastics.gridded.basin_geometry import prepare_basin
    from stochastics.gridded.cache import ChunkCache
    from stochastics.gridded.stamps import read_store_coordinates

    cache = ChunkCache(tmp_path / "cache")
    coords = np.arange(5, dtype=float) + .5
    objects = synthetic_store(1980, "1980-01-01T00", np.zeros((2, 5, 5), dtype=np.int16), coords, coords)
    entry = synthetic_cache(cache, 1980, objects)
    cache.write_snapshot({1980: entry})
    polygon = {"type": "MultiPolygon", "coordinates": [
        [[[0,0],[3,0],[3,3],[0,3],[0,0]], [[1,1],[1,2],[2,2],[2,1],[1,1]]],
        [[[4,4],[5,4],[5,5],[4,5],[4,4]]]]}
    path = tmp_path / "basin.geojson"
    path.write_text(json.dumps(polygon))
    basin = prepare_basin(path, coordinates=read_store_coordinates(cache, 1980))
    assert basin.cell_indices.size == 9
    assert basin.fractions[1, 1] == 0
    assert basin.fractions[4, 4] == 1
    assert basin.cell_areas_m2[0, 0] > basin.cell_areas_m2[4, 0]


def test_subbasin_outside_cropped_grid_is_not_silently_truncated(tmp_path,synthetic_store,synthetic_cache):
    from stochastics.gridded.basin_geometry import prepare_basin
    from stochastics.gridded.cache import ChunkCache
    cache=ChunkCache(tmp_path/"cache")
    entry=synthetic_cache(cache,1980,synthetic_store(1980,"1980-01-01T00",np.zeros((2,2,2),dtype=np.int16),
                         np.array([.5,1.5]),np.array([.5,1.5])))
    cache.write_snapshot({1980:entry})
    for name,width in [("basin",1),("sub",2)]:
        (tmp_path/f"{name}.geojson").write_text(json.dumps({"type":"Polygon","coordinates":[
                       [[0,0],[width,0],[width,1],[0,1],[0,0]]]}))
    with pytest.raises(ValueError,match="outside"):
        prepare_basin(tmp_path/"basin.geojson",subbasins={"A":tmp_path/"sub.geojson"},cache=cache)
