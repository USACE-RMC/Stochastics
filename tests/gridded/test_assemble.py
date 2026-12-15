"""Tests for catalog assembly records: the catalog grid, storm blocks, catalog order, and stormhub source metadata."""

from __future__ import annotations

import json
import math
from datetime import datetime, timezone

import numpy as np
import pytest

from stochastics.gridded.assemble import (
    CatalogGrid,
    SourceFields,
    StormBlock,
    _catalog_grid,
    _grid_from_fields,
    assemble_catalog,
    catalog_order,
    combine_observed,
    covering_grid,
    stormhub_source_fields,
)
from stochastics.geometry import Grid

RANK_ONE_ROW = {"storm_date": "2015-12-07T00", "min": "6.38", "mean": "15.91", "max": "25.37",
                "x": "-121.94616766750755", "y": "46.26862658740092"}
"""The statistics row of the deepest storm of a published Duwamish stormhub build, as its CSV prints it."""

RANK_ONE_ITEM = ('{"properties": {"aorc:statistics": {"mean": 15.91}}, '
                 '"geometry": {"type": "Point", "coordinates": [-121.94616766750755, 46.26862658740092]}}')
"""The same storm's item fields, as the build's STAC item JSON writes them."""


def _storm(date: datetime, rank: int | None = None, depth: float = 1.0) -> StormBlock:
    """Return a one-cell, two-step storm."""
    return StormBlock(date, np.ones((2, 1, 1), dtype=np.float32), 0, 0, 0, 0, depth, source_rank=rank)


class _FixedTransformer:
    """A transformer stand-in that records its input and returns fixed projected coordinates."""

    def __init__(self, x: float, y: float) -> None:
        self.calls: list[tuple[float, float]] = []
        self.result = (x, y)

    def transform(self, longitude: float, latitude: float) -> tuple[float, float]:
        """Record the call and return the fixed coordinates."""
        self.calls.append((longitude, latitude))
        return self.result


def test_cell_containing_floors_without_clamping() -> None:
    """Lower and left cell edges belong to the cell, and points outside the grid give indices outside it."""
    grid = Grid(-100.0, 50.0, 4.0, 2.0, rows=3, columns=5, crs="TEST")
    assert grid.cell_containing(-100.0, 50.0) == (0, 0)
    assert grid.cell_containing(-96.0, 52.0) == (1, 1)
    assert grid.cell_containing(-96.000001, 51.999999) == (0, 0)
    assert grid.cell_containing(-100.5, 49.5) == (-1, -1)
    assert grid.cell_containing(1000.0, 1000.0) == (475, 275)


def test_catalog_grid_validates_and_normalizes_fields() -> None:
    """A catalog refuses grids it cannot hold, and stores NumPy scalars as Python numbers."""
    with pytest.raises(ValueError, match="cell sizes"):
        _catalog_grid(Grid(0.0, 0.0, 0.0, 1.0, 1, 1, "T"))
    with pytest.raises(ValueError, match="rows"):
        _catalog_grid(Grid(0.0, 0.0, 1.0, 1.0, 0, 1, "T"))
    with pytest.raises(ValueError, match="integer"):
        _grid_from_fields(0.0, 0.0, 1.0, 1.0, 1.0, 1, "T")
    with pytest.raises(ValueError, match="CRS token"):
        _catalog_grid(Grid(0.0, 0.0, 1.0, 1.0, 1, 1, ""))
    with pytest.raises(ValueError, match="finite"):
        _catalog_grid(Grid(float("inf"), 0.0, 1.0, 1.0, 1, 1, "T"))
    with pytest.raises(ValueError, match="stochastics.geometry.Grid"):
        _catalog_grid((0.0, 0.0, 1.0, 1.0, 1, 1, "T"))
    with pytest.raises(ValueError, match="cell sizes"):
        assemble_catalog(Grid(0.0, 0.0, -1.0, 1.0, 1, 1, "T"), [_storm(datetime(2000, 1, 1))], 1.0)
    grid = _grid_from_fields(np.float32(0.5), 0, 1, 1, np.int64(2), 3, "T")
    assert type(grid.origin_x) is float and type(grid.origin_y) is float and type(grid.rows) is int
    assert grid == Grid(0.5, 0.0, 1.0, 1.0, 2, 3, "T")


def test_catalog_grid_builds_a_checked_geometry_grid() -> None:
    """CatalogGrid keeps the blob header's field name and returns the geometry Grid, refusing what a catalog cannot hold."""
    grid = CatalogGrid(-100.0, 50.0, 4.0, 2.0, rows=3, columns=5, crs_token="TEST")
    assert type(grid) is Grid and grid == Grid(-100.0, 50.0, 4.0, 2.0, 3, 5, "TEST")
    assert grid.crs_token == grid.crs == "TEST"
    with pytest.raises(ValueError, match="cell sizes"):
        CatalogGrid(0.0, 0.0, 0.0, 1.0, 1, 1, "T")
    with pytest.raises(ValueError, match="integer"):
        CatalogGrid(0.0, 0.0, 1.0, 1.0, 1.0, 1, "T")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="CRS token"):
        CatalogGrid(0.0, 0.0, 1.0, 1.0, 1, 1, "")


def test_storm_block_rounds_to_float32_and_keeps_float32_input_uncopied() -> None:
    """Float64 depths round to the nearest float32, and a C-contiguous float32 block is not copied."""
    depths = np.array([[[0.1, 1.0 / 3.0]], [[2.5e-8, 7.0]]])
    storm = StormBlock(datetime(2020, 1, 1), depths, 0, 0, 0, 0, 1.0)
    assert storm.block.dtype == np.dtype("<f4") and storm.block.flags.c_contiguous
    assert storm.block.tobytes() == depths.astype(np.float32).tobytes()
    float32_block = np.zeros((1, 2, 2), dtype=np.float32)
    assert np.shares_memory(StormBlock(datetime(2020, 1, 1), float32_block, 0, 0, 0, 0, 1.0).block, float32_block)
    reversed_block = np.arange(8, dtype=np.float32).reshape((2, 2, 2))[:, ::-1, :]
    assert StormBlock(datetime(2020, 1, 1), reversed_block, 0, 0, 0, 0, 1.0).block.tolist() == reversed_block.tolist()


@pytest.mark.parametrize(("changes", "message"), [
    ({"block": np.ones((2, 2), dtype=np.float32)}, "shape"),
    ({"block": np.ones((0, 2, 2), dtype=np.float32)}, "shape"),
    ({"storm_date": datetime(2020, 1, 1, tzinfo=timezone.utc)}, "naive"),
    ({"storm_date": datetime(2020, 1, 1, 0, 0, 0, 500)}, "whole seconds"),
    ({"storm_date": "2020-01-01"}, "datetime"),
    ({"footprint_row": True}, "integer"),
    ({"source_column": 2**31}, "lie in"),
    ({"source_basin_average_depth": float("nan")}, "finite"),
    ({"exposure_years": float("inf")}, "finite"),
    ({"source_rank": -1}, "lie in"),
])
def test_storm_block_rejects_invalid_fields(changes: dict[str, object], message: str) -> None:
    """Every field is checked when a storm is built."""
    fields: dict[str, object] = {"storm_date": datetime(2020, 1, 1), "block": np.ones((1, 1, 1), dtype=np.float32),
                                 "footprint_row": 0, "footprint_column": 0, "source_row": 0, "source_column": 0,
                                 "source_basin_average_depth": 1.0}
    fields.update(changes)
    with pytest.raises(ValueError, match=message):
        StormBlock(**fields)  # type: ignore[arg-type]


def test_storm_block_normalizes_dates_and_numbers() -> None:
    """Datetime subclasses become plain datetimes, and NumPy numbers become Python numbers."""

    class _Stamp(datetime):
        """A datetime subclass, as data-frame libraries return."""

    storm = StormBlock(_Stamp(2020, 5, 6, 7), np.ones((1, 1, 1), dtype=np.float32), np.int32(1), 2, 3, 4,
                       np.float32(1.5), exposure_years=np.float64(40.0), step_hours=np.int64(1), source_rank=np.int64(9))
    assert type(storm.storm_date) is datetime and storm.storm_date == datetime(2020, 5, 6, 7)
    assert type(storm.footprint_row) is int and type(storm.source_rank) is int
    assert type(storm.source_basin_average_depth) is float and type(storm.step_hours) is float


def test_catalog_order_sorts_by_date_then_source_rank() -> None:
    """Storms sort by ascending date, and storms that share a date by ascending source rank."""
    late_high = _storm(datetime(2001, 5, 1), rank=7)
    early = _storm(datetime(2000, 1, 1), rank=9)
    late_low = _storm(datetime(2001, 5, 1), rank=3)
    ordered = catalog_order([late_high, early, late_low])
    assert [storm.source_rank for storm in ordered] == [9, 3, 7]
    assert catalog_order([]) == []


def test_catalog_order_keeps_input_order_for_unranked_storms_with_one_date() -> None:
    """Without source ranks, storms that share a date keep their input order."""
    first, second = _storm(datetime(2001, 5, 1), depth=2.0), _storm(datetime(2001, 5, 1), depth=1.0)
    earliest = _storm(datetime(1999, 1, 1))
    ordered = catalog_order([first, second, earliest])
    assert ordered[0] is earliest and ordered[1] is first and ordered[2] is second


def test_catalog_order_rejects_mixed_or_repeated_ranks_and_other_objects() -> None:
    """Ranks are all or nothing and distinct, and only storm blocks are accepted."""
    with pytest.raises(ValueError, match="Either every storm"):
        catalog_order([_storm(datetime(2000, 1, 1), rank=1), _storm(datetime(2001, 1, 1))])
    with pytest.raises(ValueError, match="distinct"):
        catalog_order([_storm(datetime(2000, 1, 1), rank=1), _storm(datetime(2001, 1, 1), rank=1)])
    with pytest.raises(ValueError, match="StormBlock"):
        catalog_order([object()])  # type: ignore[list-item]


def test_source_fields_project_the_centroid_and_locate_its_cell() -> None:
    """The transformer receives the parsed centroid, and the cell comes from the projected point."""
    grid = Grid(-1000.0, 2000.0, 4000.0, 4000.0, rows=10, columns=10, crs="TEST")
    transformer = _FixedTransformer(13_000.0, 2000.0)
    fields = stormhub_source_fields(RANK_ONE_ROW, grid, transformer=transformer)
    assert transformer.calls == [(-121.94616766750755, 46.26862658740092)]
    assert fields == SourceFields(datetime(2015, 12, 7), 15.91, 0, 3)


def test_source_fields_from_printed_rows_equal_those_from_item_numbers() -> None:
    """Printed statistics text and the item's JSON numbers parse to identical binary64 values."""
    item = json.loads(RANK_ONE_ITEM)
    item_row = {"storm_date": datetime(2015, 12, 7), "mean": item["properties"]["aorc:statistics"]["mean"],
                "x": item["geometry"]["coordinates"][0], "y": item["geometry"]["coordinates"][1]}
    grid = Grid(0.0, 0.0, 1.0e-6, 1.0e-6, rows=1, columns=1, crs="TEST")
    identity = _FixedTransformer(0.0, 0.0)
    identity.transform = lambda longitude, latitude: (longitude, latitude)  # type: ignore[method-assign]
    assert stormhub_source_fields(RANK_ONE_ROW, grid, transformer=identity) == stormhub_source_fields(
        item_row, grid, transformer=identity)


def test_source_fields_match_a_direct_pyproj_projection() -> None:
    """Without a transformer, the centroid is projected from EPSG:4326 to the grid's CRS with pyproj."""
    pyproj = pytest.importorskip("pyproj")
    grid = Grid(-2_088_000.0, 2_756_000.0, 4000.0, 4000.0, rows=100, columns=120, crs="EPSG:5070")
    x, y = pyproj.Transformer.from_crs("EPSG:4326", "EPSG:5070", always_xy=True).transform(
        -121.94616766750755, 46.26862658740092)
    fields = stormhub_source_fields(RANK_ONE_ROW, grid)
    assert (fields.source_row, fields.source_column) == (math.floor((y - 2_756_000.0) / 4000.0),
                                                         math.floor((x + 2_088_000.0) / 4000.0))


@pytest.mark.parametrize("text", ["2015-12-07T00", "2015-12-07T00:00:00", "2015-12-07 00:00:00", "2015-12-07",
                                  "2015-12-07T00:00:00Z", " 2015-12-07T00 "])
def test_source_fields_accept_stormhub_date_layouts(text: str) -> None:
    """Hourly statistics dates, item timestamps, and plain dates all parse."""
    grid = Grid(0.0, 0.0, 1.0, 1.0, rows=1, columns=1, crs="TEST")
    row = dict(RANK_ONE_ROW, storm_date=text)
    assert stormhub_source_fields(row, grid, transformer=_FixedTransformer(0.5, 0.5)).storm_date == datetime(2015, 12, 7)


@pytest.mark.parametrize(("changes", "message"), [
    ({"mean": "abc"}, "not a number"),
    ({"x": "nan"}, "finite"),
    ({"y": True}, "finite"),
    ({"storm_date": "07/12/2015"}, "layout"),
    ({"storm_date": 20151207}, "text or a datetime"),
])
def test_source_fields_reject_invalid_rows(changes: dict[str, object], message: str) -> None:
    """Unparseable dates and numbers raise ValueError."""
    grid = Grid(0.0, 0.0, 1.0, 1.0, rows=1, columns=1, crs="TEST")
    with pytest.raises(ValueError, match=message):
        stormhub_source_fields(dict(RANK_ONE_ROW, **changes), grid, transformer=_FixedTransformer(0.5, 0.5))


def test_source_fields_name_missing_keys() -> None:
    """A row without the centroid is refused before any projection."""
    grid = Grid(0.0, 0.0, 1.0, 1.0, rows=1, columns=1, crs="TEST")
    transformer = _FixedTransformer(0.5, 0.5)
    with pytest.raises(ValueError, match="lacks the keys"):
        stormhub_source_fields({"storm_date": "2015-12-07T00", "mean": "1.0"}, grid, transformer=transformer)
    assert transformer.calls == []


def test_covering_grid_spans_every_extent_from_the_smallest_lower_left_cell() -> None:
    """The grid starts at the smallest lower-left indices, reaches the largest upper edges, and places each footprint."""
    extents = [(-560, 616, 50, 40), (-555, 610, 30, 60), (-570, 620, 10, 5)]
    grid, footprints = covering_grid(extents, 4000.0)
    assert grid == Grid(-570 * 4000.0, 610 * 4000.0, 4000.0, 4000.0, rows=60, columns=60,
                               crs="EPSG:5070")
    assert footprints == [(6, 10), (0, 15), (10, 0)]
    single, (footprint,) = covering_grid([(3, 4, 2, 1)], np.float32(2.5), crs_token="TEST")
    assert single == Grid(7.5, 10.0, 2.5, 2.5, rows=1, columns=2, crs="TEST") and footprint == (0, 0)


@pytest.mark.parametrize(("extents", "cell_size", "message"), [
    ([], 4000.0, "at least one extent"),
    ([(1, 2, 3)], 4000.0, "must be"),
    ([(1, 2, 0, 3)], 4000.0, "columns"),
    ([(1, 2, 3, 4.0)], 4000.0, "integer"),
    ([(1, 2, 3, 4)], 0.0, "positive"),
    ([(1, 2, 3, 4)], float("nan"), "finite"),
])
def test_covering_grid_rejects_invalid_extents(extents: list[tuple[int, ...]], cell_size: float, message: str) -> None:
    """Empty input, malformed extents, and invalid cell sizes raise ValueError."""
    with pytest.raises(ValueError, match=message):
        covering_grid(extents, cell_size)  # type: ignore[arg-type]


def test_combine_observed_marks_cells_that_any_covering_storm_observed() -> None:
    """Masks combine with a logical or on their footprints, and cells outside every footprint stay invalid."""
    grid = Grid(0.0, 0.0, 1.0, 1.0, rows=3, columns=4, crs="T")
    first = np.array([[True, False], [False, False]])
    second = np.array([[0.0, 2.0, 1.0]])
    valid = combine_observed(grid, [(0, 0), (1, 1)], [first, second])
    expected = np.zeros((3, 4), dtype=bool)
    expected[0, 0] = expected[1, 2] = expected[1, 3] = True
    assert valid.dtype == np.bool_ and valid.tolist() == expected.tolist()
    with pytest.raises(ValueError, match="does not lie"):
        combine_observed(grid, [(2, 3)], [first])
    with pytest.raises(ValueError, match="does not lie"):
        combine_observed(grid, [(-1, 0)], [first])
    with pytest.raises(ValueError, match="entries"):
        combine_observed(grid, [(0, 0)], [first, second])
    with pytest.raises(ValueError, match="two-dimensional"):
        combine_observed(grid, [(0, 0)], [np.ones(2, dtype=bool)])
