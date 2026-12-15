"""Reconciling digitized sub-basin polygons into an exact partition of their watershed."""

import json

import numpy as np
import pytest

shapely = pytest.importorskip("shapely")
from shapely.geometry import Polygon, box  # noqa: E402
from shapely.geometry.polygon import orient  # noqa: E402


def _reconcile(parts, **kwargs):
    from stochastics.gridded.basin_partition import reconcile_partition

    return reconcile_partition(parts, **kwargs)


def _assert_partition(result):
    """The reconciled pieces tile the watershed: no overlap, no gap, total area conserved."""
    geoms = list(result.subbasins.values())
    total = sum(g.area for g in geoms)
    assert total == pytest.approx(result.watershed.area, rel=1e-12)
    for i in range(len(geoms)):
        for j in range(i + 1, len(geoms)):
            assert geoms[i].intersection(geoms[j]).area == pytest.approx(0.0, abs=1e-12)
    assert len(result.watershed.interiors if result.watershed.geom_type == "Polygon" else []) == 0


def test_exact_partition_is_returned_unchanged():
    # Arrange
    parts = {"A": box(0, 0, 1, 1), "B": box(1, 0, 2, 1)}
    # Act
    result = _reconcile(parts)
    # Assert
    assert result.pieces == ()
    for name, geometry in parts.items():
        assert result.subbasins[name].symmetric_difference(geometry).area == 0.0
    assert result.moved_area == 0.0
    _assert_partition(result)


def test_overlap_stays_with_the_smaller_covering_subbasin():
    # Arrange: A (area 1.1) and B (area 1.0) overlap on the strip x in [1, 1.1].
    parts = {"A": box(0, 0, 1.1, 1), "B": box(1.0, 0, 2.0, 1)}
    # Act
    result = _reconcile(parts, max_moved_fraction=0.1)
    # Assert: B (1.0) is smaller than A (1.1), so B keeps the strip and A loses it.
    assert result.subbasins["A"].area == pytest.approx(1.0, rel=1e-12)
    assert result.subbasins["B"].area == pytest.approx(1.0, rel=1e-12)
    (piece,) = result.pieces
    assert piece.kind == "overlap" and piece.owner == "B" and piece.candidates == ("A", "B")
    assert piece.area == pytest.approx(0.1, rel=1e-12)
    rows = {row["name"]: row for row in result.area_table()}
    assert rows["A"]["overlap_released"] == pytest.approx(0.1, rel=1e-12)
    assert rows["B"]["overlap_released"] == 0.0
    assert rows["A"]["final_area"] == pytest.approx(1.0, rel=1e-12)
    _assert_partition(result)


def test_equal_area_overlap_ties_break_by_name():
    # Arrange: two equal squares overlapping on a strip.
    parts = {"Z": box(0, 0, 1.1, 1), "M": box(1.0, 0, 2.1, 1)}
    # Act
    result = _reconcile(parts, max_moved_fraction=0.1)
    # Assert
    assert result.pieces[0].owner == "M"


def test_interior_gap_goes_to_the_neighbour_with_the_longest_shared_boundary():
    # Arrange: a 0.1-wide uncovered strip x in [1, 1.1], y in [0, 0.5], enclosed by A (left),
    # B (right) and C (above, sharing only the strip's 0.1 top edge).
    parts = {
        "A": box(0, 0, 1.0, 0.5),
        "B": box(1.1, 0, 2.1, 0.5),
        "C": box(0, 0.5, 2.1, 1.0),
        "D": box(0, -1.0, 2.1, 0),
    }
    # Act
    result = _reconcile(parts, max_moved_fraction=0.1)
    # Assert: A and B each share 0.5 with the gap; the tie goes to the smaller (equal) then by name: A.
    (piece,) = result.pieces
    assert piece.kind == "gap" and piece.owner == "A"
    assert piece.area == pytest.approx(0.05, rel=1e-12)
    assert result.subbasins["A"].area == pytest.approx(0.55, rel=1e-12)
    rows = {row["name"]: row for row in result.area_table()}
    assert rows["A"]["gap_received"] == pytest.approx(0.05, rel=1e-12)
    _assert_partition(result)


def test_gap_prefers_longest_boundary_over_size():
    # Arrange: the gap x in [1, 1.1], y in [0, 0.5] touches A along 0.5 and the larger E along 0.1 only.
    parts = {
        "A": box(0, 0, 1.0, 0.5),
        "B": box(1.1, 0, 2.1, 0.2),
        "E": Polygon([(1.0, 0.5), (1.0, 3.0), (3.0, 3.0), (3.0, 0.2), (1.1, 0.2), (1.1, 0.5)]),
        "D": box(0, -1.0, 3.0, 0),
        "F": box(0, 0.5, 1.0, 3.0),
        "G": box(2.1, 0, 3.0, 0.2),
    }
    # Act
    result = _reconcile(parts, max_moved_fraction=0.1)
    # Assert: E shares the 0.1 top edge and 0.3 of the right edge (0.4 < 0.5): A wins.
    (piece,) = result.pieces
    assert piece.owner == "A"
    _assert_partition(result)


def test_hole_inside_one_subbasin_is_filled_by_it():
    # Arrange
    outer = Polygon([(0, 0), (4, 0), (4, 4), (0, 4)], [[(1, 1), (1, 1.1), (1.1, 1.1), (1.1, 1)]])
    parts = {"A": outer, "B": box(4, 0, 5, 4)}
    # Act
    result = _reconcile(parts)
    # Assert
    assert result.subbasins["A"].area == pytest.approx(16.0, rel=1e-12)
    assert result.pieces[0].kind == "gap" and result.pieces[0].owner == "A"
    _assert_partition(result)


def test_result_is_independent_of_input_order():
    # Arrange
    parts = {"A": box(0, 0, 1.1, 1), "B": box(1.0, 0, 2.0, 1), "C": box(0, 1, 2.0, 2.0)}
    reversed_parts = dict(reversed(list(parts.items())))
    # Act
    first, second = _reconcile(parts, max_moved_fraction=0.1), _reconcile(reversed_parts, max_moved_fraction=0.1)
    # Assert
    assert [(p.kind, p.owner, p.candidates, p.area) for p in first.pieces] == \
        [(p.kind, p.owner, p.candidates, p.area) for p in second.pieces]
    for name in parts:
        assert first.subbasins[name].equals_exact(second.subbasins[name], 0.0) or \
            first.subbasins[name].symmetric_difference(second.subbasins[name]).area == 0.0
    assert list(second.subbasins) == list(reversed_parts)


def test_reconciliation_is_idempotent():
    # Arrange
    parts = {"A": box(0, 0, 1.1, 1), "B": box(1.0, 0, 2.0, 1)}
    once = _reconcile(parts, max_moved_fraction=0.1)
    # Act
    twice = _reconcile(dict(once.subbasins))
    # Assert
    assert twice.pieces == ()
    for name in parts:
        assert twice.subbasins[name].symmetric_difference(once.subbasins[name]).area == 0.0


def test_disconnected_part_stays_with_its_subbasin():
    # Arrange: B owns an island touching A only at a corner.
    parts = {"A": box(0, 0, 1, 1), "B": shapely.MultiPolygon([box(1, 0, 2, 1), box(2, 1, 2.01, 1.01)])}
    # Act
    result = _reconcile(parts)
    # Assert
    assert result.pieces == ()
    assert result.subbasins["B"].area == pytest.approx(1.0001, rel=1e-12)


def test_moved_area_above_the_limit_is_refused():
    # Arrange
    parts = {"A": box(0, 0, 1.5, 1), "B": box(1.0, 0, 2.0, 1)}
    # Act / Assert
    with pytest.raises(ValueError, match="max_moved_fraction"):
        _reconcile(parts)


@pytest.mark.parametrize("bad", [
    Polygon([(0, 0), (1, 1), (1, 0), (0, 1)]),
    Polygon(),
    shapely.Point(0, 0),
])
def test_invalid_empty_or_non_polygon_inputs_are_refused(bad):
    with pytest.raises(ValueError):
        _reconcile({"A": box(0, 0, 1, 1), "B": bad})


def test_names_must_be_nonempty_strings_and_at_least_one_part():
    with pytest.raises(ValueError):
        _reconcile({})
    with pytest.raises(ValueError):
        _reconcile({"": box(0, 0, 1, 1)})


def test_reconciled_masks_partition_the_watershed_on_the_index_grid():
    """Shared edges keep identical vertices, so the exact rasterizer's sub-masks sum to the watershed mask."""
    from stochastics.gridded.basin_geometry import BasinDefinition
    from stochastics.gridded.scan_geometry import GeometryGrid
    from stochastics.geometry.grid import Grid
    from stochastics.geometry.spatial import make_polygon, mask_to_dense, rasterize

    # Arrange: irregular overlapping and gapped polygons on a 6 by 6 index grid.
    a = Polygon([(0.3, 0.2), (3.17, 0.4), (3.31, 2.9), (2.9, 5.6), (0.2, 5.1)])
    b = Polygon([(3.1, 0.35), (5.8, 0.1), (5.7, 5.7), (2.95, 5.55), (3.22, 2.8)])
    result = _reconcile({"A": a, "B": b}, max_moved_fraction=0.05)
    grid = Grid(0.0, 0.0, 1.0, 1.0, 6, 6, "grid-index")

    def mask(geometry):
        rings = []
        for part in getattr(geometry, "geoms", [geometry]):
            part = orient(part, 1.0)
            rings.append(np.asarray(part.exterior.coords)[:-1])
            rings.extend(np.asarray(r.coords)[:-1] for r in part.interiors)
        return mask_to_dense(rasterize(make_polygon([(r[:, 0], r[:, 1]) for r in rings]), grid))

    # Act
    basin = BasinDefinition(GeometryGrid(0, 0, 6, 6, 0.5, 0.5, 1.0, 1.0), mask(result.watershed), np.ones((6, 6)),
                            {name: mask(g) for name, g in result.subbasins.items()})
    # Assert
    total = sum(np.asarray(v) for v in basin.subbasin_fractions.values())
    np.testing.assert_allclose(total, basin.fractions, atol=1e-12, rtol=0)


def test_write_partition_geojson_round_trips_through_prepare_basin(tmp_path, synthetic_store, synthetic_cache):
    from stochastics.gridded.basin_geometry import prepare_basin
    from stochastics.gridded.basin_partition import write_partition_geojson
    from stochastics.gridded.cache import ChunkCache
    from stochastics.gridded.stamps import read_store_coordinates

    # Arrange: overlapping, gapped longitude/latitude polygons on a 5 by 5 one-degree archive grid.
    cache = ChunkCache(tmp_path / "cache")
    coords = np.arange(5, dtype=float) + .5
    entry = synthetic_cache(cache, 1980, synthetic_store(1980, "1980-01-01T00", np.zeros((2, 5, 5), dtype=np.int16),
                                                         coords, coords))
    cache.write_snapshot({1980: entry})
    a = Polygon([(0.3, 0.2), (2.57, 0.4), (2.61, 2.9), (2.4, 4.6), (0.2, 4.1)])
    b = Polygon([(2.5, 0.35), (4.8, 0.1), (4.7, 4.7), (2.35, 4.55), (2.62, 2.8)])
    result = _reconcile({"A": a, "B": b}, max_moved_fraction=0.05)
    # Act
    written = write_partition_geojson(result, tmp_path / "gis")
    basin = prepare_basin(written["watershed"], subbasins=written["subbasins"],
                          coordinates=read_store_coordinates(cache, 1980))
    # Assert
    assert set(basin.subbasin_weights) == {"A", "B"}
    report = json.loads((tmp_path / "gis" / "partition.json").read_text(encoding="utf-8"))
    assert report["contract"] == "stochastics.gridded.basin-partition"
    assert {row["name"] for row in report["subbasins"]} == {"A", "B"}
    assert report["moved_area"] == pytest.approx(result.moved_area, rel=1e-15)
    write_partition_geojson(result, tmp_path / "again")
    assert (tmp_path / "gis" / "A.geojson").read_bytes() == (tmp_path / "again" / "A.geojson").read_bytes()


def test_write_partition_geojson_refuses_path_like_names(tmp_path):
    from stochastics.gridded.basin_partition import write_partition_geojson

    result = _reconcile({"a/b": box(0, 0, 1, 1)})
    with pytest.raises(ValueError, match="file name"):
        write_partition_geojson(result, tmp_path)
