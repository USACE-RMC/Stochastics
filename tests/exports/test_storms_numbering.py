"""storms.csv under the exported numbering: the event numbers blocks.json, seeds.json and failure_elevations use.

hms-runner names its outputs by the storms-table event number, consequences-runner reads the block ranges and the
runners read ``event-data/<n>``, so every file of one run must number an event alike. The ``"event-index"``
numbering stays the default for existing callers.
"""

from __future__ import annotations

import numpy as np
import pytest

from exports.test_storms_csv import CENTRES, GRID, STORM_PATHS, _recipe
from stochastics.exports.ffrd import ffrd_event_numbers
from stochastics.exports.storms_csv import crs_sidecar, storms_rows_from_recipe


def test_exported_numbers_are_the_ffrd_numbers_across_realizations() -> None:
    # Arrange: two realizations, one skipped draw in each.
    recipe = _recipe(realizations=2)
    numbers = ffrd_event_numbers(recipe, numbering="exported")

    # Act
    rows = storms_rows_from_recipe(recipe, grid=GRID, storm_paths=STORM_PATHS, basin_path="b/{event_number}",
                                   numbering="exported", **CENTRES)
    second = storms_rows_from_recipe(recipe, grid=GRID, storm_paths=STORM_PATHS, basin_path="b/{event_number}",
                                     numbering="exported", realization=1, **CENTRES)

    # Assert: numbers 1..N with no gap at the skipped draws; one realization keeps its global numbers.
    assert [row.event_number for row in rows] == numbers.numbers.tolist() == list(range(1, len(rows) + 1))
    routed_realization = np.asarray(recipe.events()["realization_id"])[np.asarray(recipe.events()["status"]) == 0]
    assert [row.event_number for row in second] == numbers.numbers[routed_realization == 1].tolist()
    assert rows[0].basin_path == "b/1"


def test_event_index_numbering_is_unchanged_by_default() -> None:
    recipe = _recipe()
    default = storms_rows_from_recipe(recipe, grid=GRID, storm_paths=STORM_PATHS, basin_path="b", **CENTRES)
    assert [row.event_number for row in default] == [1, 2, 3, 4, 6]


def test_numbering_refusals() -> None:
    recipe = _recipe()
    with pytest.raises(ValueError, match="numbering"):
        storms_rows_from_recipe(recipe, grid=GRID, storm_paths=STORM_PATHS, basin_path="b", numbering="rank",
                                **CENTRES)
    with pytest.raises(ValueError, match="starts at 1"):
        storms_rows_from_recipe(recipe, grid=GRID, storm_paths=STORM_PATHS, basin_path="b", numbering="exported",
                                event_number_offset=0, **CENTRES)
    assert crs_sidecar(source_crs=GRID.crs, storm_center_unit="metre", numbering="exported")["event_number"].startswith(
        "rank")
    with pytest.raises(ValueError, match="numbering"):
        crs_sidecar(source_crs=GRID.crs, storm_center_unit="metre", numbering="rank")


def test_the_sidecar_names_the_storms_table_contract() -> None:
    from stochastics.exports.storms_csv import STORMS_TABLE_FORMAT, STORMS_TABLE_VERSION

    document = crs_sidecar(source_crs=GRID.crs, storm_center_unit="metre", numbering="exported")
    assert (document["format"], document["version"]) == (STORMS_TABLE_FORMAT, STORMS_TABLE_VERSION)
    assert (STORMS_TABLE_FORMAT, STORMS_TABLE_VERSION) == ("stochastics.hms.storms-table", "1.0")
