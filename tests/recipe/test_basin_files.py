"""The index of dated HEC-HMS basin files and each event's basin file, keyed by date and base basin model.

The date of an event's basin file is not drawn here. It is the starting-state date ``add_initial_conditions`` draws
over a date-only record of the index's dates, or, for an index of pairs built per storm, the catalog storm's own
date. The base basin model is the index's only one, a named one, or the event's parameter set
(``stochastics.recipe.parameter_sets``), drawn model-agnostically before the basin files are mapped.
"""

from __future__ import annotations

import hashlib
from datetime import date, datetime, timedelta
from pathlib import Path

import numpy as np
import pytest

from apply.test_temperature_apply import World
from recipe.test_initial_conditions import _sst
from stochastics.identity import datetime_from_ticks, dotnet_ticks
from stochastics.recipe.basin_files import (
    BasinFile,
    BasinFileIndex,
    add_basin_files,
    basin_paths,
    read_basin_index,
    read_basin_index_csv,
    write_basin_index_csv,
)
from stochastics.recipe.initial_conditions import add_initial_conditions
from stochastics.recipe.parameter_sets import add_parameter_sets
from stochastics.recipe.parquet import read_recipe, write_recipe
from stochastics.records.states import StateColumn, StateRecord

GUID = "6f1c2a5e-0000-4000-8000-000000000001"
DUWAMISH_BASES = ("1996_Feb", "2001_Nov", "2009_Jan", "2015_Dec", "2020_Feb", "2022_Mar")
DECEMBER_AND_FEBRUARY = tuple(date(2015, 12, 1) + timedelta(days=k) for k in range(31)) + tuple(
    date(2016, 2, 1) + timedelta(days=k) for k in range(29))


def _basin_text(description: str, name: str = "Duwamish_SST") -> str:
    """The head of a HEC-HMS 4.12 basin file, CRLF, as the Duwamish pairs hold it."""
    return (f"Basin: {name}\r\n"
            f"     Description: {description}\r\n"
            "     Last Modified Date: 14 June 2024\r\n"
            "     Version: 4.12\r\n"
            "End:\r\n\r\n"
            "Subbasin: Upper\r\n     Description: \r\nEnd:\r\n")


def _numbered_pairs(root: Path, storms: tuple[str, ...]) -> Path:
    """Storm x base numbered pairs, <n>.basin and <n>.control, base-major as the Duwamish tar numbers them."""
    folder = root / "basinmodels" / "2024-08-05"
    folder.mkdir(parents=True)
    number = 0
    for base in DUWAMISH_BASES:
        for storm in storms:
            (folder / f"{number}.basin").write_bytes(_basin_text(f"Storm - {storm} |Basin - {base}").encode())
            (folder / f"{number}.control").write_bytes(b"Control: x\r\nEnd:\r\n")
            number += 1
    return root


def _basin_record_gen(root: Path, days: tuple[date, ...], bases: tuple[str, ...] = ("trinity_apr_may_1990",)) -> Path:
    """basin-record-gen's layout: data/basinmodels/<YYYY-MM-DD>_<base>.basin, data/controlspecs/<date>.control."""
    basins, controls = root / "data" / "basinmodels", root / "data" / "controlspecs"
    basins.mkdir(parents=True)
    controls.mkdir(parents=True)
    for day in days:
        for base in bases:
            name = f"{day.isoformat()}_{base}"
            (basins / f"{name}.basin").write_bytes(
                _basin_text(f"POR Date - {day:%d%b%Y} |Basin - {base}", name).encode())
        (controls / f"{day.isoformat()}.control").write_bytes(b"Control: x\r\nEnd:\r\n")
    return root


def _date_record(index: BasinFileIndex) -> StateRecord:
    """A date-only state record of the index's dates (one placeholder slot valued by the day's ordinal)."""
    column = StateColumn("ic__basin-state.Ordinal", "initial-condition", GUID, "basin-state", "Ordinal", "-", "basin")
    ticks = np.array([dotnet_ticks(datetime(d.year, d.month, d.day)) for d in index.dates], dtype=np.int64)
    return StateRecord("USCustomary", (column,), ticks, {column.name: np.arange(ticks.size, dtype=np.float64)})


@pytest.fixture(scope="module")
def world() -> World:
    """The two-storm world of the temperature tests (storms of 30 December 2015 and 28 February 2016)."""
    return World()


# -- the index -------------------------------------------------------------------------------------------------------

def test_numbered_pairs_index_storm_dates_and_bases(tmp_path: Path) -> None:
    # Arrange
    root = _numbered_pairs(tmp_path, ("07DEC2015", "05NOV2006"))

    # Act
    index = read_basin_index(root)

    # Assert: 2 storm dates x 6 bases, each pair with its own control file.
    assert len(index.files) == 12
    assert index.bases == DUWAMISH_BASES
    assert index.dates == (date(2006, 11, 5), date(2015, 12, 7))
    pair = index.files[index.lookup(date(2015, 12, 7), "2015_Dec")]
    assert pair.basin_path == "basinmodels/2024-08-05/6"  # base 2015_Dec (the 4th), storm 07DEC2015 (the 1st)
    assert pair.control_path == "basinmodels/2024-08-05/6.control"


def test_basin_record_gen_layout_shares_one_control_per_date(tmp_path: Path) -> None:
    # Arrange: two base models hot-started on three dates.
    days = (date(2015, 12, 30), date(2001, 11, 2), date(2016, 2, 27))
    root = _basin_record_gen(tmp_path, days, bases=("calib_a", "calib_b"))

    # Act
    index = read_basin_index(root)

    # Assert
    assert index.dates == tuple(sorted(days)) and index.bases == ("calib_a", "calib_b")
    found = index.files[index.lookup(date(2015, 12, 30), "calib_b")]
    assert found.basin_path == "data/basinmodels/2015-12-30_calib_b"
    assert found.control_path == "data/controlspecs/2015-12-30.control"
    # hms-runner's control name is the basin file name before its first "_": the date.
    assert found.basin_path.rsplit("/", 1)[1].split("_")[0] + ".control" == found.control_path.rsplit("/", 1)[1]


def test_a_dated_name_without_description_is_indexed(tmp_path: Path) -> None:
    folder = tmp_path / "data" / "basinmodels"
    folder.mkdir(parents=True)
    (folder / "2020-02-03_base.basin").write_bytes(_basin_text("calibration run").encode())
    index = read_basin_index(tmp_path)
    assert (index.files[0].date, index.files[0].base, index.files[0].control_path) == (date(2020, 2, 3), "base", None)


def test_index_csv_round_trips_and_its_hash_is_its_bytes(tmp_path: Path) -> None:
    index = read_basin_index(_numbered_pairs(tmp_path / "m", ("07DEC2015",)))
    path = write_basin_index_csv(index, tmp_path / "basin-index.csv")
    again = read_basin_index_csv(path)
    assert again == index and again.sha256 == index.sha256
    assert index.sha256 == hashlib.sha256(path.read_bytes()).hexdigest()
    assert path.read_bytes().split(b"\n")[0] == b"date,base,basin_path,control_path,base_order"


def test_index_refusals(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="no .basin"):
        read_basin_index(tmp_path)
    odd = tmp_path / "odd"
    odd.mkdir()
    (odd / "0.basin").write_bytes(_basin_text("calibration run").encode())
    with pytest.raises(ValueError, match="date"):
        read_basin_index(odd)
    twice = _numbered_pairs(tmp_path / "twice", ("07DEC2015",))
    (twice / "basinmodels" / "2024-08-05" / "99.basin").write_bytes(
        _basin_text("Storm - 07DEC2015 |Basin - 1996_Feb").encode())
    with pytest.raises(ValueError, match="two basin files"):
        read_basin_index(twice)
    with pytest.raises(ValueError, match="date"):
        BasinFile(datetime(2020, 1, 1), "b", "p")  # type: ignore[arg-type]


# -- the event column ------------------------------------------------------------------------------------------------

def test_each_event_reads_the_file_of_its_resampled_date(world: World, tmp_path: Path) -> None:
    # Arrange: one base, every day of the world's two storm months.
    index = read_basin_index(_basin_record_gen(tmp_path, DECEMBER_AND_FEBRUARY))
    warm = add_initial_conditions(_sst(world), world.catalog, _date_record(index), mode="season")

    # Act
    recipe = add_basin_files(warm, index)

    # Assert: the file of the drawn day; every other column and the streams unchanged.
    events = recipe.events()
    routed = np.asarray(events["status"]) == 0
    rows = np.asarray(events["basin_file"])
    assert rows.dtype == np.int32 and (rows[routed] >= 0).all()
    for row, ticks in zip(rows[routed].tolist(), np.asarray(events["resampled_date"])[routed].tolist(), strict=True):
        assert index.files[row].date == datetime_from_ticks(int(ticks)).date()
    before = warm.events()
    for name in before.columns:
        old, new = np.asarray(before[name]), np.asarray(events[name])
        assert np.array_equal(old, new, equal_nan=old.dtype.kind == "f"), name
    assert recipe.manifest.streams == warm.manifest.streams
    assert recipe.manifest.inputs["basin_index_sha256"] == index.sha256
    assert recipe.manifest.configuration["basin_files"]["base"] == "trinity_apr_may_1990"
    assert basin_paths(recipe, index) == tuple(index.files[row].basin_path for row in rows[routed].tolist())


def test_each_event_takes_the_base_of_its_parameter_set(world: World, tmp_path: Path) -> None:
    # Arrange: three base models on every day; the parameter sets staged in an order other than the index's.
    index = read_basin_index(_basin_record_gen(tmp_path, DECEMBER_AND_FEBRUARY, bases=("a", "b", "c")))
    warm = add_initial_conditions(_sst(world), world.catalog, _date_record(index), mode="season")
    sets = add_parameter_sets(warm, ["c", "a", "b"])

    # Act
    recipe = add_basin_files(sets, index)

    # Assert: the base is the label of the event's set, the date the drawn one; no stream is added here.
    events = recipe.events()
    for row, member, ticks in zip(np.asarray(events["basin_file"]).tolist(),
                                  np.asarray(events["parameter_set"]).tolist(),
                                  np.asarray(events["resampled_date"]).tolist(), strict=True):
        assert index.files[row].base == ("c", "a", "b")[member]
        assert index.files[row].date == datetime_from_ticks(int(ticks)).date()
    assert recipe.manifest.streams == sets.manifest.streams
    assert recipe.manifest.configuration["basin_files"]["base"] == "parameter-set"
    fixed = add_basin_files(warm, index, base="b")
    assert {index.files[row].base for row in np.asarray(fixed.events()["basin_file"]).tolist()} == {"b"}


def test_pairs_built_per_storm_are_read_at_the_storm_date(world: World, tmp_path: Path) -> None:
    # Arrange: pairs for the world's two storms (30 December 2015, 28 February 2016), six bases each.
    index = read_basin_index(_numbered_pairs(tmp_path, ("30DEC2015", "28FEB2016")))
    storm_dates = [storm.storm_date for storm in world.catalog.storms]
    recipe = _sst(world)

    # Act
    out = add_basin_files(add_parameter_sets(recipe, list(DUWAMISH_BASES)), index, date_source="storm-date",
                          storm_dates=storm_dates)

    # Assert
    events = out.events()
    for row, storm in zip(np.asarray(events["basin_file"]).tolist(), np.asarray(events["storm_index"]).tolist(),
                          strict=True):
        assert index.files[row].date == storm_dates[storm].date()
    assert out.manifest.configuration["basin_files"]["date_source"] == "storm-date"


def test_the_basin_file_column_round_trips_through_parquet(world: World, tmp_path: Path) -> None:
    index = read_basin_index(_basin_record_gen(tmp_path / "m", DECEMBER_AND_FEBRUARY, bases=("a", "b")))
    warm = add_initial_conditions(_sst(world), world.catalog, _date_record(index), mode="season")
    recipe = add_basin_files(add_parameter_sets(warm, ["a", "b"]), index)
    write_recipe(tmp_path / "recipe", recipe)
    again = read_recipe(tmp_path / "recipe")
    assert np.array_equal(np.asarray(again.events()["basin_file"]), np.asarray(recipe.events()["basin_file"]))
    assert again.manifest.inputs["basin_index_sha256"] == index.sha256


def test_basin_file_refusals(world: World, tmp_path: Path) -> None:
    index = read_basin_index(_basin_record_gen(tmp_path / "a", DECEMBER_AND_FEBRUARY, bases=("a", "b")))
    warm = add_initial_conditions(_sst(world), world.catalog, _date_record(index), mode="season")
    # No starting state drawn.
    with pytest.raises(ValueError, match="resampled_date"):
        add_basin_files(_sst(world), index, base="a")
    # Several bases and none named; a base the index lacks; an unknown date source.
    with pytest.raises(ValueError, match="name one"):
        add_basin_files(warm, index)
    with pytest.raises(ValueError, match="not a base"):
        add_basin_files(warm, index, base="z")
    with pytest.raises(ValueError, match="date_source"):
        add_basin_files(warm, index, base="a", date_source="today")
    # A drawn day the index does not hold.
    december = read_basin_index(_basin_record_gen(tmp_path / "b", DECEMBER_AND_FEBRUARY[:31]))
    with pytest.raises(ValueError, match="no basin file"):
        add_basin_files(warm, december)
    # Pairs per storm: the storm dates are needed, and a storm without a pair is refused.
    pairs = read_basin_index(_numbered_pairs(tmp_path / "c", ("30DEC2015",)))
    with pytest.raises(ValueError, match="storm_dates"):
        add_basin_files(_sst(world), pairs, date_source="storm-date", base="1996_Feb")
    with pytest.raises(ValueError, match="2016-02-28"):
        add_basin_files(_sst(world), pairs, date_source="storm-date", base="1996_Feb",
                        storm_dates=[storm.storm_date for storm in world.catalog.storms])
    # Twice, and paths read against another index.
    once = add_basin_files(warm, index, base="a")
    with pytest.raises(ValueError, match="basin_file"):
        add_basin_files(once, index, base="a")
    with pytest.raises(ValueError, match="basin_index_sha256"):
        basin_paths(once, december)
    # A base besides the parameter sets, and a set the index does not hold.
    with pytest.raises(ValueError, match="must not"):
        add_basin_files(add_parameter_sets(warm, ["a", "b"]), index, base="a")
    with pytest.raises(ValueError, match="not a base"):
        add_basin_files(add_parameter_sets(warm, ["a", "z"]), index)


def test_a_day_tolerance_finds_the_nearest_pair_and_records_it(world: World, tmp_path: Path) -> None:
    # Arrange: pairs one day before the first storm (29 Dec 2015) and one day after the second (29 Feb 2016).
    index = read_basin_index(_numbered_pairs(tmp_path, ("29DEC2015", "29FEB2016")))
    storm_dates = [storm.storm_date for storm in world.catalog.storms]
    recipe = _sst(world)

    # Act / Assert: no tolerance refuses; one day finds both and records each use.
    with pytest.raises(ValueError, match="no basin file"):
        add_basin_files(recipe, index, date_source="storm-date", storm_dates=storm_dates, base="1996_Feb")
    out = add_basin_files(recipe, index, date_source="storm-date", storm_dates=storm_dates, base="1996_Feb",
                          day_tolerance=1)
    events = out.events()
    for row, storm in zip(np.asarray(events["basin_file"]).tolist(), np.asarray(events["storm_index"]).tolist(),
                          strict=True):
        expected = storm_dates[storm].date() + timedelta(days=-1 if storm == 0 else 1)
        assert index.files[row].date == expected
    member = out.manifest.configuration["basin_files"]
    assert member["day_tolerance"] == 1
    assert member["day_offsets"] == [{"storm_index": 0, "base": "1996_Feb", "days": -1},
                                     {"storm_index": 1, "base": "1996_Feb", "days": 1}]


def test_a_tie_takes_the_later_date_and_an_exact_date_needs_no_offset(world: World, tmp_path: Path) -> None:
    index = read_basin_index(_numbered_pairs(tmp_path, ("29DEC2015", "31DEC2015", "28FEB2016")))
    storm_dates = [storm.storm_date for storm in world.catalog.storms]
    out = add_basin_files(_sst(world), index, date_source="storm-date", storm_dates=storm_dates, base="2001_Nov",
                          day_tolerance=2)
    assert out.manifest.configuration["basin_files"]["day_offsets"] == [
        {"storm_index": 0, "base": "2001_Nov", "days": 1}]


def test_day_tolerance_refusals(world: World, tmp_path: Path) -> None:
    index = read_basin_index(_basin_record_gen(tmp_path, DECEMBER_AND_FEBRUARY))
    warm = add_initial_conditions(_sst(world), world.catalog, _date_record(index), mode="season")
    with pytest.raises(ValueError, match="storm-date"):
        add_basin_files(warm, index, day_tolerance=1)
    with pytest.raises(ValueError, match="non-negative"):
        add_basin_files(warm, index, day_tolerance=-1)
    assert "day_tolerance" not in add_basin_files(warm, index).manifest.configuration["basin_files"]


def test_a_pair_beyond_the_tolerance_is_refused(world: World, tmp_path: Path) -> None:
    # Pairs two days from each storm: a tolerance of one day finds neither.
    index = read_basin_index(_numbered_pairs(tmp_path, ("28DEC2015", "01MAR2016")))
    storm_dates = [storm.storm_date for storm in world.catalog.storms]
    with pytest.raises(ValueError, match="no basin file"):
        add_basin_files(_sst(world), index, date_source="storm-date", storm_dates=storm_dates, base="1996_Feb",
                        day_tolerance=1)
    found = add_basin_files(_sst(world), index, date_source="storm-date", storm_dates=storm_dates,
                            base="1996_Feb", day_tolerance=2)
    assert [entry["days"] for entry in found.manifest.configuration["basin_files"]["day_offsets"]] == [-2, 2]


def test_the_staged_base_order_is_kept_and_round_trips(tmp_path: Path) -> None:
    # Arrange: the staged order differs from the sorted one.
    root = _basin_record_gen(tmp_path / "m", DECEMBER_AND_FEBRUARY[:3], bases=("calib_a", "calib_b", "calib_c"))
    staged = ("calib_c", "calib_a", "calib_b")

    # Act
    index = read_basin_index(root, base_order=staged)
    again = read_basin_index_csv(write_basin_index_csv(index, tmp_path / "index.csv"))

    # Assert
    assert index.base_order == staged and index.bases == ("calib_a", "calib_b", "calib_c")
    assert again.base_order == staged and again == index
    assert read_basin_index(root).base_order is None
    assert read_basin_index_csv(write_basin_index_csv(read_basin_index(root), tmp_path / "plain.csv")).base_order is None
    with pytest.raises(ValueError, match="base_order"):
        read_basin_index(root, base_order=("calib_a", "calib_b"))
    with pytest.raises(ValueError, match="base_order"):
        read_basin_index(root, base_order=("calib_a", "calib_a", "calib_b", "calib_c"))


def test_base_order_positions_must_be_each_base_once(tmp_path: Path) -> None:
    root = _basin_record_gen(tmp_path / "m", DECEMBER_AND_FEBRUARY[:2], bases=("a", "b"))
    good = write_basin_index_csv(read_basin_index(root, base_order=("b", "a")), tmp_path / "good.csv").read_text()
    for name, text in (("tie", good.replace(",1\n", ",0\n")), ("gap", good.replace(",1\n", ",9\n")),
                       ("blank", good.replace(",1\n", ",\n", 1))):
        path = tmp_path / f"{name}.csv"
        path.write_text(text, encoding="utf-8", newline="")
        with pytest.raises(ValueError, match="base_order"):
            read_basin_index_csv(path)


def test_an_index_file_written_before_base_order_still_reads(tmp_path: Path) -> None:
    index = read_basin_index(_basin_record_gen(tmp_path / "m", DECEMBER_AND_FEBRUARY[:2]))
    text = write_basin_index_csv(index, tmp_path / "new.csv").read_text(encoding="utf-8")
    legacy = "\n".join(line.rsplit(",", 1)[0] for line in text.splitlines()) + "\n"
    (tmp_path / "old.csv").write_text(legacy, encoding="utf-8", newline="")
    assert legacy.startswith("date,base,basin_path,control_path\n")
    again = read_basin_index_csv(tmp_path / "old.csv")
    assert again == index and again.base_order is None
