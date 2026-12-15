"""``Grid``: lower-left-origin cell addressing, coordinate mapping, CRS identity, validation, round trips.

Covers the module's behaviour.
"""

from __future__ import annotations

import math

import pytest

from stochastics.geometry import Grid


def make_grid() -> Grid:
    """A 3-row by 4-column grid with 2 by 0.5 cells at origin (10, 20)."""
    return Grid(10.0, 20.0, 2.0, 0.5, rows=3, columns=4, crs="EPSG:5070")


def test_constructor_sets_properties() -> None:
    grid = make_grid()
    assert (grid.origin_x, grid.origin_y, grid.cell_width, grid.cell_height) == (10.0, 20.0, 2.0, 0.5)
    assert (grid.rows, grid.columns, grid.crs) == (3, 4, "EPSG:5070")
    assert grid.cell_area == 1.0
    assert grid.cell_count == 12
    assert grid.shape == (3, 4)


def test_constructor_coerces_numbers_and_refuses_wrong_types() -> None:
    grid = Grid(1, 2, 3, 4, rows=5.0, columns=6, crs="T")
    assert isinstance(grid.origin_x, float) and isinstance(grid.rows, int)
    with pytest.raises(TypeError, match="crs"):
        Grid(0.0, 0.0, 1.0, 1.0, 1, 1, None)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="rows"):
        Grid(0.0, 0.0, 1.0, 1.0, 1.5, 1, "T")
    with pytest.raises(TypeError, match="rows"):
        Grid(0.0, 0.0, 1.0, 1.0, True, 1, "T")
    with pytest.raises(TypeError, match="origin_x"):
        Grid("a", 0.0, 1.0, 1.0, 1, 1, "T")  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="origin_x"):
        Grid("1.0", 0.0, 1.0, 1.0, 1, 1, "T")  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="cell_width"):
        Grid(0.0, 0.0, True, 1.0, 1, 1, "T")


def test_flat_index_row_major_round_trip() -> None:
    grid = make_grid()
    assert grid.flat_index(0, 0) == 0
    assert grid.flat_index(0, 3) == 3
    assert grid.flat_index(1, 0) == 4
    assert grid.flat_index(2, 3) == 11
    for flat in range(grid.cell_count):
        row, column = grid.cell_of(flat)
        assert grid.flat_index(row, column) == flat
    with pytest.raises(ValueError, match="flat_index"):
        grid.cell_of(-1)
    with pytest.raises(ValueError, match="flat_index"):
        grid.cell_of(12)


def test_cell_containing_floor_semantics() -> None:
    grid = make_grid()
    # Interior point.
    assert grid.cell_containing(10.5, 20.1) == (0, 0)
    # A cell's shared boundary belongs to the upper/right neighbour (half-open cells).
    assert grid.cell_containing(12.0, 20.0) == (0, 1)
    assert grid.cell_containing(10.0, 20.5) == (1, 0)
    # Outside the extent the indices are unclamped.
    assert grid.cell_containing(9.9, 19.9) == (-1, -1)
    assert grid.cell_containing(18.5, 21.6) == (3, 4)
    assert not grid.contains_cell(-1, 0)
    assert not grid.contains_cell(0, 4)
    assert grid.contains_cell(2, 3)


def test_cell_bounds_centers_extent_match_hand_values() -> None:
    grid = make_grid()
    assert grid.cell_bounds(1, 2) == (14.0, 20.5, 16.0, 21.0)
    assert grid.cell_center(1, 2) == (15.0, 20.75)
    assert grid.extent() == (10.0, 20.0, 18.0, 21.5)


def test_has_same_crs_is_an_ordinal_identity() -> None:
    grid = make_grid()
    same = Grid(0.0, 0.0, 1.0, 1.0, 1, 1, "EPSG:5070")
    different_case = Grid(0.0, 0.0, 1.0, 1.0, 1, 1, "epsg:5070")
    assert grid.has_same_crs(same)
    assert not grid.has_same_crs(different_case), "The token is opaque; no case-insensitive equivalence is inferred."
    assert not grid.has_same_crs(None)  # type: ignore[arg-type]


def test_validate_matrix_reports_each_defect() -> None:
    assert make_grid().validate() == (True, [])

    is_valid, messages = Grid(math.nan, 0.0, 1.0, 1.0, 1, 1, "T").validate()
    assert not is_valid and any("origin" in m for m in messages)

    is_valid, messages = Grid(0.0, 0.0, 0.0, 1.0, 1, 1, "T").validate()
    assert not is_valid and any("positive finite" in m for m in messages)

    is_valid, messages = Grid(0.0, 0.0, 1.0, math.inf, 1, 1, "T").validate()
    assert not is_valid and any("positive finite" in m for m in messages)

    is_valid, messages = Grid(0.0, 0.0, 1.0, 1.0, 0, 3, "T").validate()
    assert not is_valid and any("at least one row" in m for m in messages)

    is_valid, messages = Grid(0.0, 0.0, 1.0, 1.0, 1, 1, "  ").validate()
    assert not is_valid and any("CRS token" in m for m in messages)
    assert all(m.startswith("Error: ") for m in messages)


def test_dict_round_trip_is_exact() -> None:
    grid = Grid(math.pi * 1e5, -math.e * 1e4, 1.0 / 3.0, 2000.0 / 7.0, rows=587, columns=913,
                crs='PROJCS["USA_Contiguous_Albers", UNIT["Meter",1.0]]')
    payload = grid.to_dict()
    assert list(payload) == ["origin_x", "origin_y", "cell_width", "cell_height", "rows", "columns", "crs"]
    restored = Grid.from_dict(payload)
    assert restored == grid
    assert restored.origin_x.hex() == grid.origin_x.hex()
    assert restored.cell_height.hex() == grid.cell_height.hex()


def test_from_dict_matches_the_fixture_layout(geometry_fixtures: dict) -> None:
    grid = Grid.from_dict(geometry_fixtures["cases"][0]["grid"])
    assert (grid.origin_x, grid.origin_y, grid.cell_width, grid.cell_height) == (-3.7, 2.9, 0.23, 0.17)
    assert (grid.rows, grid.columns, grid.crs) == (90, 80, "V")


def test_from_dict_refuses_missing_or_extra_keys() -> None:
    payload = make_grid().to_dict()
    del payload["rows"]
    with pytest.raises(ValueError, match="rows"):
        Grid.from_dict(payload)
    payload = make_grid().to_dict()
    payload["extra"] = 1
    with pytest.raises(ValueError, match="extra"):
        Grid.from_dict(payload)


def test_grids_are_immutable_values() -> None:
    grid = make_grid()
    assert grid == make_grid()
    assert hash(grid) == hash(make_grid())
    with pytest.raises(AttributeError):
        grid.rows = 5  # type: ignore[misc]
