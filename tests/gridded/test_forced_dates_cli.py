"""Tests for forced storm dates in the stochastics gridded catalog command."""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("zstandard")
pytest.importorskip("scipy")
pytest.importorskip("pyarrow")
pytest.importorskip("psutil")
pytest.importorskip("pyproj")

import test_cli_catalog as base  # the catalog command's fixtures and inputs, beside this file

from stochastics.gridded.assemble import (
    StormBlock,
    combine_observed,
    covering_grid,
    forced_storms_path,
    read_forced_storms,
    statistical_arrival_rate,
    statistical_storm_mask,
    stormhub_source_fields,
)
from stochastics.gridded.mirror.extract import SHG_CELL_SIZE, StormExtractor
from stochastics.catalog.blob import BlobProvenance, blob_fingerprint, read_blob_header, verify_blob, write_blob
from stochastics.cli.gridded import main

pytestmark = pytest.mark.filterwarnings("ignore:Use `@` matmul instead of `\\*` mul operator:PendingDeprecationWarning")

ROWS = {row[0]: dict(zip(("storm_date", "min", "mean", "max", "x", "y"), row)) for row in base.STATISTICS}


def _expected_blob(tmp_path: Path, inputs: base._Inputs, selected: list[tuple[str, int]], provenance: dict,
                   **rate: object) -> bytes:
    """Return the bytes write_blob writes for the storms of ``selected`` extracted as ranked storms are."""
    grid, (footprint,) = covering_grid([inputs.sampling_map.extent], SHG_CELL_SIZE)
    extractor = StormExtractor(inputs.cache, inputs.sampling_map, duration_hours=base.DURATION)
    storms, valid = [], np.zeros(grid.shape, dtype=bool)
    for text, rank in selected:
        block = extractor.extract(np.datetime64(text, "s"))
        fields = stormhub_source_fields(ROWS[text], grid)
        storms.append(StormBlock(fields.storm_date, block.depths, *footprint, fields.source_row, fields.source_column,
                                 fields.source_basin_average_depth, source_rank=rank))
        valid |= combine_observed(grid, [footprint], [block.observed])
    path = tmp_path / "expected.catalog"
    write_blob(path, grid, storms, base.RECORD_YEARS, provenance=BlobProvenance(**provenance),
               duration_hours=float(base.DURATION), data_valid=valid, **rate)
    return path.read_bytes()


def test_a_forced_storm_that_displaces_a_top_storm_enters_and_counts_in_its_place(
        tmp_path, synthetic_store, synthetic_cache, capsys) -> None:
    """The forced storm is extracted as a ranked one and flagged in the record; it displaces por_rank 1 and counts.

    A forced storm that displaces a top-ranked storm would have ranked, so every storm counts and the catalog
    keeps the record-count rate.
    """
    inputs = base._inputs(tmp_path, synthetic_store, synthetic_cache)
    out, report = tmp_path / "out" / "basin.catalog", tmp_path / "catalog.json"
    assert main(base._arguments(inputs, out, "--forced-dates", "1980-06-02T12", "--report", str(report))) == 0
    record_path = forced_storms_path(out)
    assert sorted(entry.name for entry in out.parent.iterdir()) == ["basin.catalog", "basin.catalog-flags.csv",
                                                                    "basin.catalog-forced.json"]
    header = verify_blob(out)
    # 1980-06-03T12 (por_rank 1) starts 24 hours after the forced storm, inside the 6 + 24 hours the ranking blocks.
    assert [storm.storm_date for storm in header.storms] == [datetime(1980, 6, 1), datetime(1980, 6, 2, 12),
                                                            datetime(1980, 6, 4, 12)]
    assert [storm.source_rank for storm in header.storms] == [2, 5, 3]
    assert (header.arrival_rate, header.arrival_rate_source) == (3 / base.RECORD_YEARS, "record_count")
    rate = 0.0 + 1.0 / base.RECORD_YEARS + 1.0 / base.RECORD_YEARS + 1.0 / base.RECORD_YEARS  # the exposure sum
    provenance = dict(header.provenance)
    assert provenance["selection"].startswith("1 forced storms (1980-06-02T12) and the storms by por_rank of the storm "
                                              "ranking ranked-storms.csv (SHA-256 ")
    assert provenance["selection"].endswith("that fill 3 storms (forced storms are recorded in "
                                            "basin.catalog-forced.json)")
    expected = _expected_blob(tmp_path, inputs, [("1980-06-01T00", 2), ("1980-06-02T12", 5), ("1980-06-04T12", 3)],
                              provenance)
    assert out.read_bytes() == expected

    record = read_forced_storms(record_path)
    assert record.content_fingerprint == header.content_fingerprint == blob_fingerprint(out)
    assert (record.mode, record.forced_dates, record.top, record.separation_hours) == ("enter", ("1980-06-02T12",), 3,
                                                                                      base.DURATION + 24)
    assert [(storm.forced, storm.would_have_ranked, storm.forced_date) for storm in record.storms] == [
        (False, True, None), (True, True, "1980-06-02T12"), (False, True, None)]
    assert statistical_storm_mask(header.storms, record).tolist() == [True, True, True]
    assert record.statistical_arrival_rate == statistical_arrival_rate(header.storms, record) == rate
    assert record.arrival_rate_rule == "statistical"

    lines = capsys.readouterr().out.splitlines()
    assert lines[0].startswith("Selected 1 forced storms and 2 storms of ranked-storms.csv; the cache holds")
    assert lines[7] == (f"Forced dates (enter): 1 forced storms, 1 of which would have ranked; statistical arrival rate "
                        f"{rate!r} per year (statistical rule); wrote {record_path}.")
    forced = json.loads(report.read_text(encoding="utf-8"))["result"]["forced_storms"]
    assert forced == {"path": str(record_path), "mode": "enter", "forced_dates": ["1980-06-02T12"], "forced": 1,
                      "forced_would_have_ranked": 1, "arrival_rate_rule": "statistical",
                      "statistical_arrival_rate": rate}


def test_the_record_count_rule_keeps_the_rate_of_every_storm(tmp_path, synthetic_store, synthetic_cache) -> None:
    """--forced-arrival-rate record-count declares the record-count rate; the record still holds the statistical one."""
    inputs = base._inputs(tmp_path, synthetic_store, synthetic_cache)
    out = tmp_path / "out" / "basin.catalog"
    assert main(base._arguments(inputs, out, "--forced-dates", "1980-06-02T00/1980-06-02T23",
                                "--forced-arrival-rate", "record-count")) == 0
    header = read_blob_header(out)
    assert (header.arrival_rate, header.arrival_rate_source) == (3 / base.RECORD_YEARS, "record_count")
    assert [storm.source_rank for storm in header.storms] == [4, 1, 3]
    record = read_forced_storms(forced_storms_path(out))
    assert record.arrival_rate_rule == "record-count" and record.forced_dates == ("1980-06-02T00/1980-06-02T23",)
    assert [storm.forced for storm in record.storms] == [True, False, False]
    # The forced storm displaces por_rank 2 (1980-06-01T00, 24 hours away) and counts in its place.
    assert record.statistical_arrival_rate == 0.0 + 1.0 / base.RECORD_YEARS + 1.0 / base.RECORD_YEARS +         1.0 / base.RECORD_YEARS


def test_a_forced_storm_that_would_have_ranked_leaves_the_catalog_content_unchanged(
        tmp_path, synthetic_store, synthetic_cache) -> None:
    """Forcing a top-ranked storm gives the unforced catalog's content fingerprint and counts the storm."""
    inputs = base._inputs(tmp_path, synthetic_store, synthetic_cache)
    plain, forced = tmp_path / "plain" / "basin.catalog", tmp_path / "forced" / "basin.catalog"
    assert main(base._arguments(inputs, plain)) == 0
    assert not forced_storms_path(plain).exists()
    assert main(base._arguments(inputs, forced, "--forced-dates", "1980-06-01")) == 0
    assert read_blob_header(forced).content_fingerprint == read_blob_header(plain).content_fingerprint
    assert read_blob_header(forced).arrival_rate_source == "record_count"
    record = read_forced_storms(forced_storms_path(forced))
    assert [(storm.forced, storm.would_have_ranked) for storm in record.storms] == [(True, True), (False, True),
                                                                                    (False, True)]
    assert statistical_storm_mask(read_blob_header(forced).storms, record).all()


def test_replace_candidates_ranks_only_the_forced_windows_and_can_leave_one_out(
        tmp_path, synthetic_store, synthetic_cache) -> None:
    """replace-candidates ranks the admitted rows as the rank command does; the stormhub profile never ranks the latest
    start."""
    inputs = base._inputs(tmp_path, synthetic_store, synthetic_cache)
    out = tmp_path / "out" / "basin.catalog"
    arguments = base._arguments(inputs, out, "--forced-dates", '["1980-06-02T00/1980-06-03T23"]', "--forced-mode",
                                "replace-candidates", "--profile", "stormhub")
    position = arguments.index("--ranked-storms")
    del arguments[position:position + 2]
    assert main(arguments) == 0
    header = verify_blob(out)
    assert [storm.storm_date for storm in header.storms] == [datetime(1980, 6, 2)]
    assert [storm.source_rank for storm in header.storms] == [1]
    assert (header.arrival_rate, header.arrival_rate_source) == (1 / base.RECORD_YEARS, "record_count")
    assert "of the 3 rows of the storm statistics table storm-stats.csv" in header.provenance["selection"]
    record = read_forced_storms(forced_storms_path(out))
    assert record.mode == "replace-candidates" and record.arrival_rate_rule == "record-count"
    assert [(storm.forced, storm.forced_date) for storm in record.storms] == [(False, "1980-06-02T00/1980-06-03T23")]


@pytest.mark.parametrize(("extra", "message"), [
    (("--forced-mode", "enter"), "--forced-mode and --forced-arrival-rate need --forced-dates."),
    (("--forced-dates", "1980-06-02T13"), "names a start that no statistics row has"),
    (("--forced-dates", "1980-06-02T12,1980-06-05T00,1980-06-02T00,1980-06-04T12"),
     "4 forced dates do not fit in a catalog of 3 storms."),
    (("--forced-dates", "1980-06-02T12", "--forced-mode", "replace-candidates"),
     "replace-candidates ranks the forced windows itself; leave out --ranked-storms."),
    (("--forced-dates", "1980-06-02T12", "--forced-mode", "replace-candidates", "--forced-arrival-rate",
      "statistical"), "--forced-arrival-rate applies to --forced-mode enter"),
    (("--forced-dates", "1980-06-02T12:30:00"), "is not a whole hour"),
])
def test_forced_dates_that_cannot_be_met_are_refused_before_any_work(
        tmp_path, synthetic_store, synthetic_cache, capsys, extra: tuple[str, ...], message: str) -> None:
    """Refused forced dates exit 1 with one line and write nothing."""
    inputs = base._inputs(tmp_path, synthetic_store, synthetic_cache)
    out = tmp_path / "out" / "basin.catalog"
    before = base._tree(tmp_path)
    assert main(base._arguments(inputs, out, *extra)) == 1
    captured = capsys.readouterr()
    assert captured.err.startswith("stochastics gridded catalog: ") and message in captured.err
    assert captured.err.count("\n") == 1 and captured.out == ""
    assert base._tree(tmp_path) == before


def test_every_storm_forced_and_unranked_needs_the_record_count_rule(tmp_path, synthetic_store, synthetic_cache,
                                                                     capsys) -> None:
    """A catalog of forced storms none of which would rank has no statistical rate to declare."""
    inputs = base._inputs(tmp_path, synthetic_store, synthetic_cache)
    out = tmp_path / "out" / "basin.catalog"
    # Without the rank buffer the forced storm is 24 hours from por_rank 1, beyond the 6-hour separation: it
    # displaces no top-ranked storm.
    arguments = base._arguments(inputs, out, "--forced-dates", "1980-06-02T12", "--rank-buffer", "0", top=1)
    before = base._tree(tmp_path)
    assert main(arguments) == 1
    assert "statistical arrival rate is zero" in capsys.readouterr().err
    assert base._tree(tmp_path) == before
    assert main(arguments + ["--forced-arrival-rate", "record-count"]) == 0
    assert read_blob_header(out).arrival_rate_source == "record_count"


def test_the_fill_separation_is_the_duration_plus_the_rank_buffer(tmp_path, synthetic_store, synthetic_cache) -> None:
    """With --rank-buffer 0 the fill keeps a ranked storm 24 hours from a forced one; the default buffer skips it."""
    inputs = base._inputs(tmp_path, synthetic_store, synthetic_cache)
    out = tmp_path / "out" / "basin.catalog"
    assert main(base._arguments(inputs, out, "--forced-dates", "1980-06-02T12", "--rank-buffer", "0")) == 0
    assert [storm.source_rank for storm in read_blob_header(out).storms] == [2, 5, 1]
    assert read_forced_storms(forced_storms_path(out)).separation_hours == base.DURATION


def test_replace_candidates_that_rank_no_window_are_refused_before_any_work(
        tmp_path, synthetic_store, synthetic_cache, capsys) -> None:
    """One exact forced start admits one row, the latest, which the stormhub profile never ranks: a clear refusal."""
    inputs = base._inputs(tmp_path, synthetic_store, synthetic_cache)
    out = tmp_path / "out" / "basin.catalog"
    arguments = base._arguments(inputs, out, "--forced-dates", "1980-06-02T12", "--forced-mode", "replace-candidates",
                                "--profile", "stormhub")
    position = arguments.index("--ranked-storms")
    del arguments[position:position + 2]
    before = base._tree(tmp_path)
    assert main(arguments) == 1
    captured = capsys.readouterr()
    assert "ranked none of the 1 statistics rows that 1 forced dates admit" in captured.err
    assert captured.err.count("\n") == 1 and captured.out == ""
    assert base._tree(tmp_path) == before


def test_replace_candidates_rank_the_latest_start_under_the_default_profile(
        tmp_path, synthetic_store, synthetic_cache) -> None:
    """The default stormhub-6819c65 profile extends the blocking span, so the one admitted latest start is ranked."""
    inputs = base._inputs(tmp_path, synthetic_store, synthetic_cache)
    out = tmp_path / "out" / "basin.catalog"
    arguments = base._arguments(inputs, out, "--forced-dates", "1980-06-02T12", "--forced-mode", "replace-candidates")
    position = arguments.index("--ranked-storms")
    del arguments[position:position + 2]
    assert main(arguments) == 0
    assert [storm.storm_date for storm in verify_blob(out).storms] == [datetime(1980, 6, 2, 12)]
