"""Tests for implausible hourly value reports: count thresholds, block flags, report files, and blob reading."""

from __future__ import annotations

import math
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from stochastics.gridded.assemble import StormBlock
from stochastics.geometry import Grid
from stochastics.catalog.blob import BlobIntegrityError, BlobProvenance, BlobStorm, read_blob_header, write_blob
from stochastics.gridded.conventions import MM_TO_INCH, SCALE_FACTOR
from stochastics.gridded.quality import (
    CATALOG_FLAGS_HEADER,
    DEFAULT_THRESHOLD_IN,
    HOURLY_FLAGS_CONTRACT,
    STATS_FLAGS_HEADER,
    BlobFlagsReport,
    BlockFlag,
    StampFlag,
    blob_hourly_flags,
    block_flags,
    catalog_flags_path,
    count_inches,
    count_threshold,
    stats_flags_path,
    storm_flags,
    write_catalog_flags,
    write_stats_flags,
)

GRID = Grid(-2248000.0, 2464000.0, 4000.0, 4000.0, 20, 30, "EPSG:5070")


@pytest.mark.parametrize("threshold", [1e-6, 0.00393, 0.5, 1.1, 9.999999, 10.0, 47.03, 128.9, 129.0, 129.1, 1e9, 1e306,
                                       1.7976931348623157e308])
def test_count_threshold_is_the_smallest_count_whose_depth_reaches_the_threshold(threshold: float) -> None:
    """Every count from the returned count upward reaches the threshold, and the count below it does not."""
    count = count_threshold(threshold)
    assert 1 <= count <= 32768
    if count <= 32767:
        assert count_inches(count) >= threshold
    if count > 1:
        assert count_inches(count - 1) < threshold


def test_the_default_threshold_flags_counts_from_2540_and_invalid_thresholds_are_refused() -> None:
    """Ten inches is the count 2540 under the store-declared decoding, and thresholds must be finite positive numbers."""
    assert DEFAULT_THRESHOLD_IN == 10.0 and count_threshold(DEFAULT_THRESHOLD_IN) == 2540
    assert count_inches(2540) == 2540.0 * SCALE_FACTOR * MM_TO_INCH
    assert count_threshold(130.0) == 32768
    largest = count_inches(32767)
    assert (count_threshold(largest), count_threshold(math.nextafter(largest, math.inf))) == (32767, 32768)
    assert count_threshold(1e306) == count_threshold(1.7976931348623157e308) == 32768
    for value in (0.0, -1.0, math.nan, math.inf, True, "10"):
        with pytest.raises(ValueError, match="hourly threshold"):
            count_threshold(value)  # type: ignore[arg-type]


def test_block_flags_compare_widened_float32_values_and_report_the_first_largest_cell() -> None:
    """A float32 value just below the threshold is not flagged, NaN never is, and ties go to the first cell."""
    just_below = np.nextafter(np.float32(1.1), np.float32(0.0))
    at_or_above = np.float32(1.1)
    assert float(just_below) < 1.1 <= float(at_or_above)
    block = np.zeros((3, 2, 3), dtype=np.float32)
    block[0] = [[just_below, 0.5, np.nan], [1.0, 0.0, just_below]]
    block[1] = [[at_or_above, 2.0, np.nan], [2.0, just_below, 1.5]]
    block[2] = 3.0
    before = block.copy()
    assert block_flags(block, 1.1) == [(1, 4, 2.0, 0, 1), (2, 6, 3.0, 0, 0)]
    assert np.array_equal(block, before, equal_nan=True)
    assert block_flags(block, 5.0) == [] and block_flags(block, 1e300) == []
    with pytest.raises(ValueError, match="float32"):
        block_flags(block.astype(np.float64), 1.1)
    with pytest.raises(ValueError, match="hourly threshold"):
        block_flags(block, -1.0)


def test_storm_flags_place_steps_on_the_catalog_grid() -> None:
    """A flagged cell's grid row and column add the footprint, its stamp ends the step, and its centre is in metres."""
    storm = BlobStorm(datetime(2024, 6, 8), 1.0, 45.915, 3.2, 5, 6, 7, 8, 3, 2, 3, 0, 1079)
    block = np.zeros((3, 2, 3), dtype=np.float32)
    block[2, 1, 2] = 47.03
    assert storm_flags(12, storm, GRID, block, 10.0) == [
        BlockFlag(12, datetime(2024, 6, 8), 1079, 2, datetime(2024, 6, 8, 3), 1, float(np.float32(47.03)), 8, 10,
                  -2248000.0 + 10.5 * 4000.0, 2464000.0 + 8.5 * 4000.0)]
    with pytest.raises(ValueError, match="shape"):
        storm_flags(12, storm, GRID, block[:2], 10.0)
    with pytest.raises(ValueError, match="BlobStorm"):
        storm_flags(12, "storm", GRID, block, 10.0)  # type: ignore[arg-type]


def test_write_stats_flags_writes_sorted_metadata_the_header_and_one_row_per_stamp(tmp_path: Path) -> None:
    """The statistics report holds sorted metadata lines, the header, and rows with repr floats, ending with LF."""
    flag = StampFlag("2024-06-10T05", "2024-06-07T06", "2024-06-10T00", 131, 11946, count_inches(11946), 400, 812, -97.5,
                     32.75)
    path = write_stats_flags(tmp_path / "nested" / "storm-stats.stats-flags.csv", [flag], threshold_in=10.0,
                             geometry_fingerprint="a" * 64, inputs_fingerprint="b" * 64,
                             first_start="1979-02-01T00:00:00", last_start="2024-12-31T00:00:00", duration_h=72,
                             check_every_h=24)
    assert path.read_bytes() == (
        "# check_every_h: 24\n"
        f"# contract: {HOURLY_FLAGS_CONTRACT}\n"
        "# count_threshold: 2540\n"
        "# duration_h: 72\n"
        "# first_start: 1979-02-01T00:00:00\n"
        "# flagged_stamps: 1\n"
        "# flagged_values: 131\n"
        f"# geometry_fingerprint: {'a' * 64}\n"
        f"# inputs_fingerprint: {'b' * 64}\n"
        "# last_start: 2024-12-31T00:00:00\n"
        "# table: statistics\n"
        "# threshold_in: 10.0\n"
        "# version: 1.0\n"
        f"{','.join(STATS_FLAGS_HEADER)}\n"
        f"2024-06-10T05,2024-06-07T06,2024-06-10T00,131,{count_inches(11946)!r},11946,400,812,-97.5,32.75\n"
    ).encode("utf-8")
    arguments: dict[str, Any] = {"threshold_in": 10.0, "geometry_fingerprint": "a" * 64, "inputs_fingerprint": "b" * 64,
                                 "first_start": "1979-02-01T00:00:00", "last_start": "2024-12-31T00:00:00",
                                 "duration_h": 72, "check_every_h": 24}
    with pytest.raises(ValueError, match="ascending"):
        write_stats_flags(tmp_path / "never.csv", [flag, flag], **arguments)
    with pytest.raises(ValueError, match="inputs_fingerprint"):
        write_stats_flags(tmp_path / "never.csv", [flag], **{**arguments, "inputs_fingerprint": "B" * 64})
    assert not (tmp_path / "never.csv").exists()


def test_write_catalog_flags_writes_rows_in_catalog_order_with_empty_ranks(tmp_path: Path) -> None:
    """The catalog report writes seconds-resolution times and an empty source rank, and refuses rows out of order."""
    first = BlockFlag(0, datetime(2021, 1, 1, 6), None, 1, datetime(2021, 1, 1, 8), 2, 11.5, 3, 4, 18.0, 14.0)
    second = BlockFlag(1, datetime(2024, 6, 8), 1079, 0, datetime(2024, 6, 8, 1), 131, 47.0, 5, 6, 26.0, 22.0)
    path = write_catalog_flags(tmp_path / "basin.catalog-flags.csv", [first, second], threshold_in=10.0,
                               content_fingerprint="c" * 64, crs_token="EPSG:5070", storm_count=1378)
    assert path.read_text(encoding="utf-8").split("\n") == [
        f"# content_fingerprint: {'c' * 64}", f"# contract: {HOURLY_FLAGS_CONTRACT}", "# crs_token: EPSG:5070",
        "# flagged_steps: 2", "# flagged_storms: 2", "# flagged_values: 133", "# storms: 1378", "# table: catalog",
        "# threshold_in: 10.0", "# version: 1.0", ",".join(CATALOG_FLAGS_HEADER),
        "0,2021-01-01T06:00:00,,1,2021-01-01T08:00:00,2,11.5,3,4,18.0,14.0",
        "1,2024-06-08T00:00:00,1079,0,2024-06-08T01:00:00,131,47.0,5,6,26.0,22.0", ""]
    with pytest.raises(ValueError, match="ordered by storm index"):
        write_catalog_flags(tmp_path / "never.csv", [second, first], threshold_in=10.0, content_fingerprint="c" * 64,
                            crs_token="EPSG:5070", storm_count=2)
    assert not (tmp_path / "never.csv").exists()


def test_default_report_paths_sit_beside_their_products() -> None:
    """Reports replace the product's last suffix: storm-stats.stats-flags.csv and basin.catalog-flags.csv."""
    assert stats_flags_path(Path("out") / "storm-stats.csv") == Path("out") / "storm-stats.stats-flags.csv"
    assert catalog_flags_path(Path("out") / "trinity.catalog") == Path("out") / "trinity.catalog-flags.csv"


def _blob(tmp_path: Path) -> tuple[Path, list[StormBlock]]:
    """Write a two-storm blob with seeded depths, a nominal-occurrence grid, and a data-valid mask."""
    rng = np.random.default_rng(20260915)
    grid = Grid(0.0, 0.0, 4000.0, 4000.0, 6, 7, "EPSG:5070")
    storms = [StormBlock(datetime(2024, 6, 8), rng.uniform(0.0, 12.0, (4, 3, 4)).astype(np.float32), 1, 2, 2, 3, 5.5,
                         source_rank=2),
              StormBlock(datetime(2021, 1, 1, 6), rng.uniform(0.0, 12.0, (2, 5, 6)).astype(np.float32), 0, 0, 1, 1,
                         7.25, source_rank=1)]
    path = tmp_path / "basin.catalog"
    write_blob(path, grid, storms, 45.915, provenance=BlobProvenance(selection="two seeded storms"),
               nominal_occurrence=np.full(grid.shape, 0.5), data_valid=np.ones(grid.shape, dtype=bool))
    return path, storms


def test_blob_hourly_flags_reads_every_block_verifies_the_content_and_changes_nothing(tmp_path: Path) -> None:
    """Flags equal storm_flags over the blocks in catalog order, the file is unchanged, and damage is detected."""
    path, storms = _blob(tmp_path)
    before = path.read_bytes()
    header = read_blob_header(path)
    calls: list[tuple[int, int]] = []
    report = blob_hourly_flags(path, 10.0, progress=lambda done, total: calls.append((done, total)))
    blocks = {storm.storm_date: storm.block for storm in storms}
    expected = [flag for index, entry in enumerate(header.storms)
                for flag in storm_flags(index, entry, header.grid, blocks[entry.storm_date], 10.0)]
    assert isinstance(report, BlobFlagsReport) and report.flags == tuple(expected)
    assert (report.verified, report.storm_count, report.crs_token, report.threshold_in) == (True, 2, "EPSG:5070", 10.0)
    assert report.content_fingerprint == header.content_fingerprint and report.path == path
    assert report.flagged_storms == 2 and report.flagged_values == sum(flag.flagged_cells for flag in expected)
    assert report.largest == max(expected, key=lambda flag: flag.max_in)
    assert calls == [(1, 2), (2, 2)] and path.read_bytes() == before

    assert header.nominal_occurrence is not None
    damaged = tmp_path / "damaged.catalog"
    data = bytearray(before)
    data[header.payload_offset + header.nominal_occurrence.offset + 3] ^= 0x01
    damaged.write_bytes(bytes(data))
    with pytest.raises(BlobIntegrityError, match="fingerprint"):
        blob_hourly_flags(damaged)
    unverified = blob_hourly_flags(damaged, verify=False)
    assert unverified.flags == report.flags and not unverified.verified
    assert blob_hourly_flags(path, 1000.0).flags == () and blob_hourly_flags(path, 1000.0).largest is None
    with pytest.raises(ValueError, match="progress"):
        blob_hourly_flags(path, progress=5)  # type: ignore[arg-type]
