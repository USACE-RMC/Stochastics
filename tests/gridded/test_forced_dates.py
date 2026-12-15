"""Tests for forced storm dates: parsing, resolution, selection, the forced-storms record, and its helpers."""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from stochastics.gridded.assemble import (
    FORCED_STORMS_CONTRACT,
    FORCED_WINDOW_RULE,
    ForcedDate,
    ForcedStorm,
    ForcedStormsRecord,
    forced_candidate_mask,
    forced_storms_path,
    parse_forced_dates,
    read_forced_storms,
    resolve_forced_dates,
    select_forced_storms,
    statistical_arrival_rate,
    statistical_storm_mask,
    write_forced_storms,
)

STATS_STARTS = np.array(["1980-06-02T12", "1980-06-04T12", "1980-06-01T00", "1980-06-03T12", "1980-06-05T00",
                         "1980-06-02T00"], dtype="datetime64[s]")
STATS_MEANS = np.array([1.07, 3.95, 5.12, 6.25, 0.88, 2.51])
RANKING_STARTS = np.array(["1980-06-03T12", "1980-06-01T00", "1980-06-04T12", "1980-06-02T00"], dtype="datetime64[s]")
RANKING_RANKS = np.arange(1, 5, dtype=np.int64)


def _hours(values: np.ndarray) -> list[str]:
    """Return window starts as ``YYYY-MM-DDTHH`` text."""
    return [np.datetime_as_string(value, unit="h") for value in values]


# Parsing ------------------------------------------------------------------------------------------------------------

def test_parse_reads_starts_windows_json_and_comma_lists() -> None:
    """Dates, hours, full stamps and windows parse; a JSON array and a comma list give the same dates."""
    dates = parse_forced_dates("2015-12-07, 2015-12-07T06,2015-12-08T00:00:00 , 2015-12-06T00/2015-12-09T23")
    assert [date.text for date in dates] == ["2015-12-07", "2015-12-07T06", "2015-12-08T00:00:00",
                                             "2015-12-06T00/2015-12-09T23"]
    assert dates[0].first_start == dates[0].last_start == np.datetime64("2015-12-07T00", "s")
    assert dates[1].first_start == np.datetime64("2015-12-07T06", "s") and not dates[1].is_window
    assert dates[3].is_window and dates[3].last_start == np.datetime64("2015-12-09T23", "s")
    assert parse_forced_dates('["2015-12-07", "2015-12-07T06"]') == parse_forced_dates(["2015-12-07", "2015-12-07T06"])


@pytest.mark.parametrize(("values", "message"), [
    ("", "At least one forced date"),
    ("[]", "At least one forced date"),
    ("2015-12-07T06:30:00", "is not a whole hour"),
    ("12/07/2015", "recognized layout"),
    ("2015-12-08T00/2015-12-07T00", "ends before it begins"),
    ("2015-12-07,2015-12-07", "repeats"),
    ('["2015-12-07", 3]', "only strings"),
    ("[2015", "not a valid JSON array"),
])
def test_parse_refuses_malformed_dates(values: str, message: str) -> None:
    """Malformed, partial-hour, reversed, repeated and mistyped dates are refused with a message naming them."""
    with pytest.raises(ValueError, match=message):
        parse_forced_dates(values)


@pytest.mark.parametrize("values", ["2015-12-07,2015-12-07T00", "2015-12-07T00,2015-12-07T00:00:00",
                                    "2015-12-07/2015-12-08,2015-12-07T00/2015-12-08T00"])
def test_parse_refuses_equivalent_dates_as_repeats(values: str) -> None:
    """Two texts for the same start, or the same window, repeat one date; the message names both."""
    with pytest.raises(ValueError, match="repeats") as caught:
        parse_forced_dates(values)
    first, second = values.split(",")
    assert repr(first) in str(caught.value) and repr(second) in str(caught.value)


# Resolution and candidates -------------------------------------------------------------------------------------------

def test_resolve_takes_exact_starts_and_the_largest_mean_in_a_window_earliest_on_a_tie() -> None:
    """An exact start is its own row; a window takes its largest mean, and equal means go to the earliest start."""
    dates = parse_forced_dates("1980-06-02T12,1980-06-01T00/1980-06-03T00,1980-06-02T00/1980-06-04T23")
    assert resolve_forced_dates(dates, STATS_STARTS, STATS_MEANS).tolist() == [0, 2, 3]
    tied = np.array([2.0, 2.0, 1.0])
    starts = np.array(["1980-06-03T00", "1980-06-02T00", "1980-06-01T00"], dtype="datetime64[s]")
    assert resolve_forced_dates(parse_forced_dates("1980-06-01T00/1980-06-03T00"), starts, tied).tolist() == [1]
    assert "earliest start" in FORCED_WINDOW_RULE


def test_resolve_refuses_a_date_without_a_row_and_a_start_with_two_rows() -> None:
    """A date with no statistics row, and a selected start that two rows share, are refused."""
    with pytest.raises(ValueError, match="names a start that no statistics row has"):
        resolve_forced_dates(parse_forced_dates("1980-06-02T13"), STATS_STARTS, STATS_MEANS)
    with pytest.raises(ValueError, match="names a window that no statistics row has"):
        resolve_forced_dates(parse_forced_dates("1981-01-01/1981-01-02"), STATS_STARTS, STATS_MEANS)
    doubled = np.concatenate([STATS_STARTS, STATS_STARTS[:1]])
    with pytest.raises(ValueError, match="more than one row for 1980-06-02T12"):
        resolve_forced_dates(parse_forced_dates("1980-06-02T12"), doubled, np.append(STATS_MEANS, 1.0))


def test_candidate_mask_admits_every_row_in_a_forced_window_or_at_a_forced_start() -> None:
    """The replace-candidates mask admits exact starts and every row inside a window."""
    mask = forced_candidate_mask(parse_forced_dates("1980-06-05T00,1980-06-02T00/1980-06-03T23"), STATS_STARTS)
    assert _hours(STATS_STARTS[mask]) == ["1980-06-02T12", "1980-06-03T12", "1980-06-05T00", "1980-06-02T00"]
    with pytest.raises(ValueError, match="admits no statistics row"):
        forced_candidate_mask(parse_forced_dates("1990-01-01"), STATS_STARTS)


# Selection ----------------------------------------------------------------------------------------------------------

def test_a_forced_storm_that_would_not_rank_enters_and_the_ranking_fills_the_rest() -> None:
    """Forced storms come first; the ranking fills by rank; unranked forced storms get ranks past the ranking's last."""
    dates = parse_forced_dates("1980-06-05T00, 1980-06-02T12")
    selection = select_forced_storms(dates, STATS_STARTS, STATS_MEANS, RANKING_STARTS, RANKING_RANKS, top=3,
                                     separation_hours=6)
    assert _hours(selection.starts) == ["1980-06-05T00", "1980-06-02T12", "1980-06-03T12"]
    assert selection.source_ranks.tolist() == [6, 5, 1]
    assert selection.forced.tolist() == [True, True, False]
    assert selection.would_have_ranked.tolist() == [False, False, True]
    assert selection.statistical.tolist() == [False, False, True]
    assert selection.forced_dates == ("1980-06-05T00", "1980-06-02T12", None)


def test_a_forced_storm_that_would_have_ranked_keeps_its_rank_and_counts() -> None:
    """A forced storm whose start is that of a top-ranked storm keeps that rank and counts in the statistics."""
    selection = select_forced_storms(parse_forced_dates("1980-06-01T00"), STATS_STARTS, STATS_MEANS, RANKING_STARTS,
                                     RANKING_RANKS, top=3, separation_hours=6)
    assert sorted(zip(_hours(selection.starts), selection.source_ranks.tolist())) == [
        ("1980-06-01T00", 2), ("1980-06-03T12", 1), ("1980-06-04T12", 3)]
    assert selection.statistical.all() and selection.forced.tolist() == [True, False, False]
    forced_below = select_forced_storms(parse_forced_dates("1980-06-02T00"), STATS_STARTS, STATS_MEANS,
                                        RANKING_STARTS, RANKING_RANKS, top=3, separation_hours=6)
    assert forced_below.source_ranks.tolist() == [4, 1, 2] and forced_below.would_have_ranked.tolist() == [False,
                                                                                                          True, True]


def test_the_fill_skips_ranked_storms_near_a_forced_storm() -> None:
    """A ranked storm that starts fewer than the separation from a forced storm is skipped, not displaced silently."""
    selection = select_forced_storms(parse_forced_dates("1980-06-03T00"), np.array(["1980-06-03T00"], dtype="datetime64[s]"),
                                     np.array([0.5]), RANKING_STARTS, RANKING_RANKS, top=3, separation_hours=24)
    assert _hours(selection.starts) == ["1980-06-03T00", "1980-06-01T00", "1980-06-04T12"]


@pytest.mark.parametrize(("dates", "top", "separation", "message"), [
    ("1980-06-02T12,1980-06-01T00,1980-06-05T00", 2, 6, "3 forced dates do not fit in a catalog of 2 storms"),
    ("1980-06-02T00,1980-06-02T12", 3, 24, "12 hours apart, fewer than the 24"),
    ("1980-06-02T12,1980-06-05T00", 7, 6, "The ranking supplies 4 storms beside the 2 forced storms"),
])
def test_selection_refuses_what_it_cannot_meet(dates: str, top: int, separation: int, message: str) -> None:
    """Too many forced dates, forced dates too close together, and a ranking too short to fill are refused."""
    with pytest.raises(ValueError, match=message):
        select_forced_storms(parse_forced_dates(dates), STATS_STARTS, STATS_MEANS, RANKING_STARTS, RANKING_RANKS,
                             top=top, separation_hours=separation)


# The forced-storms record --------------------------------------------------------------------------------------------

def _record() -> ForcedStormsRecord:
    """Return a record of three storms, the middle one forced and not ranked."""
    storms = (ForcedStorm(datetime(1980, 6, 1), 2, False, None, True),
              ForcedStorm(datetime(1980, 6, 2, 12), 5, True, "1980-06-02T12", False),
              ForcedStorm(datetime(1980, 6, 3, 12), 1, True, "1980-06-03T12", True))
    return ForcedStormsRecord("ab" * 32, "enter", ("1980-06-02T12", "1980-06-03T12"), 3, 6, "statistical",
                              2.0 / 40.0, storms)


def test_the_record_round_trips_and_names_its_contract(tmp_path: Path) -> None:
    """The record is sorted JSON with the contract, read back equal; the path sits beside the blob."""
    path = forced_storms_path(tmp_path / "basin.catalog")
    assert path.name == "basin.catalog-forced.json"
    record = _record()
    write_forced_storms(path, record)
    assert read_forced_storms(path) == record
    document = json.loads(path.read_text(encoding="utf-8"))
    assert (document["contract"], document["version"]) == (FORCED_STORMS_CONTRACT, "1.0")
    assert [storm["statistical"] for storm in document["storms"]] == [True, False, True]
    assert path.read_bytes().endswith(b"}\n") and b"\r" not in path.read_bytes()


def test_the_helpers_leave_out_forced_storms_that_would_not_rank() -> None:
    """The mask and the rate leave out the forced storm that would not rank; no record keeps every storm."""
    storms = [SimpleNamespace(storm_date=storm.storm_date, exposure_years=40.0) for storm in _record().storms]
    assert statistical_storm_mask(storms, _record()).tolist() == [True, False, True]
    assert statistical_arrival_rate(storms, _record()) == 0.0 + 1.0 / 40.0 + 1.0 / 40.0
    assert statistical_storm_mask(storms, None).tolist() == [True, True, True]
    assert statistical_arrival_rate(storms, None) == 0.0 + 1.0 / 40.0 + 1.0 / 40.0 + 1.0 / 40.0
    with pytest.raises(ValueError, match="lists other storm dates"):
        statistical_storm_mask(storms[:2], _record())


def test_the_record_refuses_bad_fields_and_foreign_files(tmp_path: Path) -> None:
    """Bad tokens, an empty storm list, another contract and a missing field are refused."""
    with pytest.raises(ValueError, match="mode must be one of"):
        ForcedStormsRecord("ab" * 32, "union", (), 1, 6, "statistical", 0.0, _record().storms)
    with pytest.raises(ValueError, match="at least one ForcedStorm"):
        ForcedStormsRecord("ab" * 32, "enter", (), 1, 6, "statistical", 0.0, ())
    other = tmp_path / "other.json"
    other.write_text('{"contract": "something.else"}', encoding="utf-8")
    with pytest.raises(ValueError, match="is not a stochastics.forcing.forced-storms record"):
        read_forced_storms(other)
    document = _record().to_dict()
    del document["top"]
    other.write_text(json.dumps(document), encoding="utf-8")
    with pytest.raises(ValueError, match="lacks or mistypes a field"):
        read_forced_storms(other)


# Fixed-basin storm selection ------------------------------------------------------------------------------------------

def _basin_scan() -> SimpleNamespace:
    """Return a basin scan stand-in: hourly starts with three-hour depths, one incomplete window."""
    starts = np.datetime64("1980-01-01T00", "s") + np.arange(14) * np.timedelta64(3600, "s")
    depths = np.array([0, 10, 9, 8, 0, np.nan, 10, 10, 0, 7, 0, 0, 6, 0.0])
    return SimpleNamespace(starts=starts, depths_mm={3: depths})


def test_basin_selection_without_forced_dates_is_unchanged() -> None:
    """Without forced dates the selection is the greedy ranking with no flags."""
    from stochastics.gridded.storms import select_top_storms

    selection = select_top_storms(_basin_scan(), duration_h=3, count=3)
    assert _hours(selection.starts) == ["1980-01-01T01", "1980-01-01T06", "1980-01-01T09"]
    assert (selection.forced, selection.would_have_ranked, selection.forced_mode) == ((), (), "")
    assert selection.statistical.tolist() == [True, True, True]


def test_basin_selection_enters_forced_windows_and_fills_by_rank() -> None:
    """A forced window enters, the fill avoids it, and the selection stays in descending depth order."""
    from stochastics.gridded.storms import select_top_storms

    selection = select_top_storms(_basin_scan(), duration_h=3, count=3, forced_dates="1980-01-01T12/1980-01-01T13")
    assert _hours(selection.starts) == ["1980-01-01T01", "1980-01-01T06", "1980-01-01T12"]
    assert selection.forced == (False, False, True) and selection.would_have_ranked == (True, True, False)
    assert selection.forced_dates == (None, None, "1980-01-01T12/1980-01-01T13") and selection.forced_mode == "enter"
    assert selection.statistical.tolist() == [True, True, False]
    with pytest.raises(ValueError, match="complete windows are the rows searched"):
        select_top_storms(_basin_scan(), duration_h=3, count=3, forced_dates="1980-01-01T05")


def test_basin_replace_candidates_ranks_only_the_admitted_windows() -> None:
    """replace-candidates ranks the admitted windows and can leave a forced window out."""
    from stochastics.gridded.storms import select_top_storms

    selection = select_top_storms(_basin_scan(), duration_h=3, count=1, forced_dates="1980-01-01T08/1980-01-01T13",
                                  forced_mode="replace-candidates")
    assert _hours(selection.starts) == ["1980-01-01T09"] and selection.forced == (False,)
    assert selection.forced_dates == ("1980-01-01T08/1980-01-01T13",)
    with pytest.raises(ValueError, match="forced_mode must be one of"):
        select_top_storms(_basin_scan(), duration_h=3, count=1, forced_dates="1980-01-01T08", forced_mode="union")


def test_forced_flags_survive_the_template_product(tmp_path, synthetic_store, synthetic_cache) -> None:
    """The template product keeps the forced flags, and a product without forced dates has no forced fields."""
    from stochastics.gridded._basin_artifacts import read_product
    from stochastics.gridded.basin import plan_basin_scan, scan_basin
    from stochastics.gridded.basin_geometry import BasinDefinition
    from stochastics.gridded.cache import ChunkCache
    from stochastics.gridded.scan_geometry import GeometryGrid
    from stochastics.gridded.storms import (
        extract_storm_templates,
        read_storm_templates,
        select_top_storms,
        write_storm_templates,
    )

    pytest.importorskip("zstandard")
    cache = ChunkCache(tmp_path / "cache")
    values = np.zeros((30, 2, 2), dtype=np.int16)
    values[5:8, 0, 0] = 100
    values[20:23, 0, 0] = 50
    entry = synthetic_cache(cache, 1980, synthetic_store(1980, "1980-01-01T00", values, np.array([0.5, 1.5]),
                                                         np.array([0.5, 1.5]), chunks=(12, 2, 2)))
    cache.write_snapshot({1980: entry})
    basin = BasinDefinition(GeometryGrid(0, 0, 2, 2, 0.5, 0.5, 1.0, 1.0), [[1.0, 1.0], [0.0, 0.0]], np.ones((2, 2)),
                            {"A": [[1.0, 0.0], [0.0, 0.0]], "B": [[0.0, 1.0], [0.0, 0.0]]})
    plan = plan_basin_scan(basin, first_start="1980-01-01T00", last_start="1980-01-02T02", durations_h=(3,),
                           cache=cache)
    result = scan_basin(plan, cache=cache, work_root=tmp_path / "work")
    plain = extract_storm_templates(select_top_storms(result, duration_h=3, count=2), basin=basin, cache=cache)
    write_storm_templates(plain, tmp_path / "plain")
    assert "forced" not in read_product(tmp_path / "plain", "storm-templates")[0]
    forced = select_top_storms(result, duration_h=3, count=2, forced_dates="1980-01-01T12")
    assert _hours(forced.starts) == ["1980-01-01T04", "1980-01-01T12"] and forced.forced == (False, True)
    write_storm_templates(extract_storm_templates(forced, basin=basin, cache=cache), tmp_path / "forced")
    restored = read_storm_templates(tmp_path / "forced").selection
    assert (restored.forced, restored.would_have_ranked) == ((False, True), (True, False))
    assert restored.forced_dates == (None, "1980-01-01T12") and restored.forced_mode == "enter"


def test_parsed_dates_pass_through_selection_unchanged() -> None:
    """Parsed ForcedDate values are accepted wherever date text is."""
    from stochastics.gridded.storms import select_top_storms

    dates = (ForcedDate("1980-01-01T12", np.datetime64("1980-01-01T12", "s"), np.datetime64("1980-01-01T12", "s")),)
    assert select_top_storms(_basin_scan(), duration_h=3, count=3, forced_dates=dates).forced == (False, False, True)


def test_a_forced_storm_that_displaces_a_top_storm_counts_in_its_place() -> None:
    """A forced date-only start (00 h) 6 hours after a rank-2 start displaces that storm and would have ranked."""
    origin = np.datetime64("2015-11-01T00:00:00", "s")
    starts = origin + np.arange(0, 60 * 24, 6) * np.timedelta64(3600, "s")
    means = np.full(starts.size, 0.5)
    ranked = np.array(["2015-11-01T00", "2015-12-06T18", "2015-11-20T00", "2015-12-20T00"], dtype="datetime64[s]")
    for start, mean in zip(ranked, (4.0, 3.0, 2.0, 1.5)):
        means[starts == start] = mean
    means[starts == np.datetime64("2015-12-07T00", "s")] = 2.9
    chosen = select_forced_storms(parse_forced_dates("2015-12-07"), starts, means, ranked,
                                  np.array([1, 2, 3, 4], dtype=np.int64), top=3, separation_hours=96)
    assert np.datetime64("2015-12-06T18", "s") not in chosen.starts
    assert chosen.would_have_ranked.tolist() == [True, True, True]
    assert int(chosen.statistical.sum()) == 3
    far = select_forced_storms(parse_forced_dates("2015-12-30"), starts, means, ranked,
                               np.array([1, 2, 3, 4], dtype=np.int64), top=3, separation_hours=96)
    assert far.would_have_ranked.tolist() == [False, True, True]


def test_a_forced_basin_window_that_displaces_a_ranked_one_counts_in_its_place() -> None:
    """The fixed-basin selection applies the same rule: a forced window next to a ranked window would have ranked."""
    from stochastics.gridded.storms import select_top_storms

    selection = select_top_storms(_basin_scan(), duration_h=3, count=3, forced_dates="1980-01-01T07")
    flags = dict(zip(_hours(selection.starts), zip(selection.forced, selection.would_have_ranked)))
    assert flags["1980-01-01T07"] == (True, True)
    assert selection.statistical.all()
