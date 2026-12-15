"""``storms.csv`` against hms-mutator's writer, and its rows from a storm-transposition recipe."""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

import numpy as np
import pytest

import recipe_fixtures as fx
from stochastics.exports.hms_grid import storm_center_from_lonlat
from stochastics.exports.storms_csv import (
    STORMS_COLUMNS,
    WEIGHT_COLUMNS,
    WEIGHTS_TABLE_COLUMNS,
    StormsRow,
    crs_sidecar,
    format_storms_csv,
    format_weights_csv,
    go_float_text,
    read_storms_csv,
    read_weights_csv,
    storms_rows_from_recipe,
    write_storms_csv,
)
from stochastics.geometry.grid import Grid

FIXTURES = Path(__file__).parent / "fixtures" / "hms"
STORM_PATHS = ["20010601_72hr_st1_r001.dss", "20050702_72hr_st2_r002.dss", "20100903_72hr_st1_r003.dss"]
GRID = Grid(-98.0, 32.0, 0.25, 0.25, rows=4, columns=4, crs="EPSG:4326")
# The watershed's anchor cell (the valid-placement region's anchor_row, anchor_column): placement 5 is its identity
# placement. Each catalog storm's source placement, whose cell centre is the storm's .grid centre.
ANCHOR = (1, 1)
SOURCES = [5, 5, 10]
CENTRES = {"watershed_anchor": ANCHOR, "source_placements": SOURCES, "storm_center_unit": "us-survey-foot"}


def _text(relative: str) -> str:
    return (FIXTURES / relative).read_bytes().decode("utf-8")


def test_format_equals_hms_mutator_byte_for_byte() -> None:
    # Arrange
    job = json.loads(_text("source/hms-mutator-job.json"))
    rows = [StormsRow(r["event_number"], r["storm_path"], float.fromhex(r["x"]), float.fromhex(r["y"]),
                      r["storm_type"], r["storm_date"], r["basin_path"]) for r in job["storm_rows"]]

    # Act
    text = format_storms_csv(rows, include_weight_columns=False)

    # Assert
    assert text.encode("utf-8") == (FIXTURES / "reference/hms-mutator-storms.csv").read_bytes()


def test_go_float_text_equals_go_percent_v_on_the_corpus() -> None:
    run = json.loads(_text("reference/hms-mutator-run.json"))
    for hex_value, go_text, _ in run["float_text_v_and_f"]:
        assert go_float_text(float.fromhex(hex_value)) == go_text, hex_value


def _recipe(realizations: int = 1):
    pytest.importorskip("pyarrow")
    from stochastics.recipe.views import recipe_from_sst_event_log

    log = fx.sst_log(rows=6, realizations=realizations)
    log["skipped"][4] = True
    return recipe_from_sst_event_log(log, design="sst-uniform", grid=fx.GRID, catalog_fingerprint=fx.FINGERPRINT,
                                     lambda_basin=2.0, master_seed=42, generator="stochastics",
                                     generator_version="0.3.0")


def test_rows_from_a_recipe_decode_placements_row_major() -> None:
    # Arrange
    recipe = _recipe()

    # Act
    rows = storms_rows_from_recipe(recipe, grid=GRID, storm_paths=STORM_PATHS,
                                   basin_path="basins/{storm_date:%Y-%m-%d}_Trinity_calibration1", **CENTRES)

    # Assert: the skipped draw (event 5) is not routed; placement 14 is row 3, column 2.
    events = recipe.events()
    assert [row.event_number for row in rows] == [1, 2, 3, 4, 6]
    assert [row.storm_path for row in rows] == [STORM_PATHS[i] for i in (0, 1, 0, 2, 0)]
    assert [row.storm_type for row in rows] == ["st1", "st2", "st1", "st1", "st1"]
    # Event 4 is storm 2 (source cell row 2, column 2) at placement 14 (row 3, column 2): the watershed moves
    # 2 rows up and 1 column right of its anchor, so the storm moves 2 rows down and 1 column left of its source.
    x, y = storm_center_from_lonlat(-98.0 + (2.5 - 1) * 0.25, 32.0 + (2.5 - 2) * 0.25, unit="us-survey-foot")
    assert (rows[3].x, rows[3].y) == pytest.approx((x, y), abs=1e-6)
    start = datetime(1, 1, 1) + (np.asarray(events["event_start"])[0] // 10) * np.timedelta64(1, "us").astype(object)
    assert rows[0].storm_date == start.strftime("%Y%m%d")
    assert rows[0].basin_path == f"basins/{start:%Y-%m-%d}_Trinity_calibration1"
    assert rows[0].weight == float(events["weight"][0]) and rows[0].multiplier == 1.0


def test_grid_center_minus_offset_rule() -> None:
    # Arrange: each storm's own centre.
    recipe = _recipe()
    centres = [(-97.5, 32.5), (-97.4, 32.6), (-97.3, 32.7)]

    # Act
    rows = storms_rows_from_recipe(recipe, grid=GRID, storm_paths=STORM_PATHS, basin_path="b/{event_number}",
                                   storm_center_rule="grid-center-minus-offset", storm_centers=centres,
                                   watershed_anchor=ANCHOR, storm_center_unit="metre")

    # Assert: the centre moves from the storm's own by (anchor - placement) cells, the inverse of the
    # watershed's move, so a placement equal to the anchor leaves the storm where it fell.
    # Event 4 (storm 2, placement 14 = row 3, column 2) moves the storm 2 rows down and 1 column left.
    x, y = storm_center_from_lonlat(-97.3 - 0.25, 32.7 - 2 * 0.25, unit="metre")
    assert (rows[3].x, rows[3].y) == pytest.approx((x, y), abs=1e-6)
    # The identity placement leaves the storm where it fell (event 1: storm 0 at placement 5, the anchor).
    assert (rows[0].x, rows[0].y) == pytest.approx(storm_center_from_lonlat(-97.5, 32.5, unit="metre"), abs=1e-6)
    with pytest.raises(ValueError, match="required"):
        storms_rows_from_recipe(recipe, grid=GRID, storm_paths=STORM_PATHS, basin_path="b",
                                storm_center_rule="grid-center-minus-offset", watershed_anchor=ANCHOR,
                                storm_center_unit="metre")
    with pytest.raises(ValueError, match="watershed_anchor"):
        storms_rows_from_recipe(recipe, grid=GRID, storm_paths=STORM_PATHS, basin_path="b",
                                storm_center_rule="grid-center-minus-offset", storm_centers=centres,
                                storm_center_unit="metre")


@pytest.mark.parametrize("rule", ["placement-cell-center", "grid-center-minus-offset"])
def test_the_identity_placement_keeps_the_storm_where_it_fell(rule: str) -> None:
    # Arrange: storm 0's source cell (row 1, column 1) is not the anchor (row 2, column 2) here.
    grid = Grid(0.0, 0.0, 4000.0, 4000.0, rows=4, columns=4, crs="EPSG:5070")
    centre = (grid.origin_x + 1.5 * 4000.0, grid.origin_y + 1.5 * 4000.0)
    recipe = _recipe()
    identity = np.flatnonzero(np.asarray(recipe.events()["placement_index"]) == 5)

    # Act
    rows = storms_rows_from_recipe(recipe, grid=grid, storm_paths=STORM_PATHS, basin_path="b",
                                   storm_center_rule=rule, storm_center_unit="metre", watershed_anchor=(1, 1),
                                   storm_centers=[centre] * 3, source_placements=[5, 5, 5])
    moved = storms_rows_from_recipe(recipe, grid=grid, storm_paths=STORM_PATHS, basin_path="b",
                                    storm_center_rule=rule, storm_center_unit="metre", watershed_anchor=(2, 2),
                                    storm_centers=[centre] * 3, source_placements=[5, 5, 5])

    # Assert: with the anchor at placement 5 the storm stays put; with the anchor one cell up and right of
    # placement 5 the storm moves one cell up and right.
    from pyproj import Transformer

    from stochastics.exports.hms_grid import STORM_CENTER_UNITS

    to_hms = Transformer.from_crs("EPSG:5070", STORM_CENTER_UNITS["metre"], always_xy=True)
    for index in identity.tolist():
        assert (rows[index].x, rows[index].y) == pytest.approx(to_hms.transform(*centre), abs=1e-6)
        assert (moved[index].x, moved[index].y) == pytest.approx(
            to_hms.transform(centre[0] + 4000.0, centre[1] + 4000.0), abs=1e-6)


def test_realization_filter_and_event_number_offset() -> None:
    recipe = _recipe(realizations=2)
    rows = storms_rows_from_recipe(recipe, grid=GRID, storm_paths=STORM_PATHS, basin_path="b", realization=1,
                                   event_number_offset=0, storm_types=["a", "b", "c"], **CENTRES)
    assert [row.event_number for row in rows] == [3, 5]
    assert [row.storm_type for row in rows] == ["c", "a"]


def test_write_defaults_to_seven_columns_and_a_weights_table(tmp_path: Path) -> None:
    # Arrange
    recipe = _recipe()
    rows = storms_rows_from_recipe(recipe, grid=GRID, storm_paths=STORM_PATHS, basin_path="b/{event_number}",
                                   **CENTRES)
    sidecar = crs_sidecar(source_crs=GRID.crs, storm_center_unit="us-survey-foot", recipe=recipe)

    # Act
    table, side, weights = write_storms_csv(tmp_path / "storms.csv", rows, sidecar=sidecar)

    # Assert: hms-runner's seven columns, and the weights keyed by event number beside them.
    text = table.read_bytes().decode("utf-8")
    assert [len(line.split(",")) for line in text.split("\n")] == [7] * (len(rows) + 1)
    assert text.split("\n")[0] == ",".join(STORMS_COLUMNS)
    assert not text.endswith("\n") and "\r" not in text
    restored = read_storms_csv(text)
    assert [(r.event_number, r.x, r.y) for r in restored] == [(r.event_number, r.x, r.y) for r in rows]
    assert weights is not None and weights.name == "storms.weights.csv"
    weights_text = weights.read_bytes().decode("utf-8")
    assert weights_text.split("\n")[0] == ",".join(WEIGHTS_TABLE_COLUMNS) == "event_number,weight,multiplier"
    assert read_weights_csv(weights_text) == {r.event_number: (r.weight, r.multiplier) for r in rows}
    document = json.loads(side.read_text(encoding="utf-8"))
    assert side.name == "storms.crs.json"
    assert document["columns"] == list(STORMS_COLUMNS)
    assert document["linear_unit"] == "US survey foot"
    assert document["recipe_fingerprint"] == recipe.manifest.fingerprint
    assert document["catalog_fingerprint"] == fx.FINGERPRINT
    with pytest.raises(ValueError, match="disagree"):
        write_storms_csv(tmp_path / "s.csv", rows, sidecar=sidecar, include_weight_columns=True)


def test_nine_column_option_for_a_future_hms_runner(tmp_path: Path) -> None:
    # Arrange
    recipe = _recipe()
    rows = storms_rows_from_recipe(recipe, grid=GRID, storm_paths=STORM_PATHS, basin_path="b/{event_number}",
                                   **CENTRES)
    sidecar = crs_sidecar(source_crs=GRID.crs, storm_center_unit="us-survey-foot", include_weight_columns=True)

    # Act
    table, _, weights = write_storms_csv(tmp_path / "storms.csv", rows, sidecar=sidecar, include_weight_columns=True,
                                         write_weights_table=False)

    # Assert
    text = table.read_bytes().decode("utf-8")
    assert text.split("\n")[0] == ",".join(STORMS_COLUMNS + WEIGHT_COLUMNS)
    assert read_storms_csv(text) == rows
    assert weights is None and not (tmp_path / "storms.weights.csv").exists()


def test_table_texts() -> None:
    rows = [StormsRow(1, "a_b_st1.dss", 2016990.0, -0.5, "st1", "20000101", "r/2000-01-01_b_c", 1.0, 0.5),
            StormsRow(3, "a_b_st1.dss", 1.0, 2.0, "st1", "20000102", "r/2000-01-02_b_c", 1.25, 1e-07)]
    assert format_storms_csv(rows).split("\n") == [
        ",".join(STORMS_COLUMNS), "1,a_b_st1.dss,2.01699e+06,-0.5,st1,20000101,r/2000-01-01_b_c",
        "3,a_b_st1.dss,1,2,st1,20000102,r/2000-01-02_b_c"]
    assert format_storms_csv(rows, include_weight_columns=True).split("\n")[1] == (
        "1,a_b_st1.dss,2.01699e+06,-0.5,st1,20000101,r/2000-01-01_b_c,1,0.5")
    assert format_weights_csv(rows) == "event_number,weight,multiplier\n1,0.5,1\n3,1e-07,1.25"
    bare = [StormsRow(1, "a.dss", 0.0, 0.0, "st1", "20000101", "b")]
    with pytest.raises(ValueError, match="multiplier or weight"):
        format_weights_csv(bare)
    with pytest.raises(ValueError, match="multiplier or weight"):
        format_storms_csv(bare, include_weight_columns=True)
    with pytest.raises(ValueError, match="twice"):
        format_weights_csv([rows[0], rows[0]])
    with pytest.raises(ValueError, match="header"):
        read_weights_csv("event_number,multiplier,weight\n1,1,1")


def test_row_refusals() -> None:
    with pytest.raises(ValueError, match="commas"):
        StormsRow(1, "a,b.dss", 0.0, 0.0, "st1", "20000101", "b")
    with pytest.raises(ValueError, match="YYYYMMDD"):
        StormsRow(1, "a.dss", 0.0, 0.0, "st1", "2000-01-01", "b")
    with pytest.raises(ValueError, match="finite"):
        StormsRow(1, "a.dss", float("inf"), 0.0, "st1", "20000101", "b")
    with pytest.raises(ValueError, match="third"):
        storms_rows_from_recipe(_recipe(), grid=GRID, storm_paths=["a.dss", "b.dss", "c.dss"], basin_path="b",
                                **CENTRES)
