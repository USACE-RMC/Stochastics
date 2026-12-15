"""Tests for the stochastics gridded catalog command: the blob it writes, its report, and refusals before any work."""

from __future__ import annotations

import contextlib
import dataclasses
import hashlib
import json
import os
import re
import stat
from collections.abc import Callable
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pytest

pytest.importorskip("zstandard")
pytest.importorskip("scipy")
pytest.importorskip("pyarrow")
pytest.importorskip("psutil")
pytest.importorskip("pyproj")

import stochastics.cli._common as common_module
import stochastics.cli.catalog as cli_module
from stochastics.gridded.assemble import (
    StormBlock,
    combine_observed,
    covering_grid,
    stormhub_source_fields,
)
from stochastics.catalog.blob import (
    BlobProvenance,
    blob_fingerprint,
    load_blob,
    read_blob_header,
    recode_blob,
    verify_blob,
    write_blob,
)
from stochastics.gridded.cache import ChunkCache, inputs_fingerprint
from stochastics.cli.gridded import main
from stochastics.gridded.conventions import FILL_VALUE
from stochastics.gridded.scan_geometry import (
    BinaryKernel,
    FractionKernel,
    GeometryGrid,
    GeometryProbe,
    ScanGeometry,
    SourceFile,
    write_geometry,
)
from stochastics.gridded.mirror.extract import (
    SHG_CELL_SIZE,
    SamplingMap,
    StormExtractor,
    write_sampling_map,
)
from stochastics.gridded.mirror.ranking import (
    RankedStorms,
    write_ranked_storms,
)
from stochastics.gridded.quality import CATALOG_FLAGS_HEADER, BlockFlag, write_catalog_flags

pytestmark = pytest.mark.filterwarnings("ignore:Use `@` matmul instead of `\\*` mul operator:PendingDeprecationWarning")

Store = Callable[..., dict[str, bytes]]
Put = Callable[..., dict[str, str]]

STEP = 1.0 / 120.0
LATITUDES = 46.0 + STEP * np.arange(40)
LONGITUDES = -121.5 + STEP * np.arange(50)
CHUNKS = (12, 16, 32)
FIRST_STAMP, STAMP_COUNT = "1980-06-01T00", 120
DURATION = 6
RECORD_YEARS = 45.915
TOP = 3
GRID = GeometryGrid(lat_index0=3, lon_index0=5, rows=31, columns=37, lat_first=float(LATITUDES[3]),
                    lon_first=float(LONGITUDES[5]), resolution_x=STEP, resolution_y=STEP)

RANKING = ("1980-06-03T12", "1980-06-01T00", "1980-06-04T12", "1980-06-02T00")
"""Window starts in rank order, por_rank 1 through 4; catalog order puts the storm of por_rank 2 first."""
SHORT_START, SHORT_STEPS = "1980-06-04T12", 3
"""The selected window whose fourth stamp is missing in every sampled cell, so its block has three steps."""
STATISTICS = (
    ("1980-06-02T12", "0.41", "1.07", "2.3", "-121.36244167", "46.14353"),
    ("1980-06-04T12", "1.62", "3.95", "7.81", "-121.28316", "46.21904"),
    ("1980-06-01T00", "2.4", "5.12", "9.07", "-121.42117", "46.10222"),
    ("1980-06-03T12", "3.18", "6.25", "11.94", "-121.30059", "46.19871"),
    ("1980-06-05T00", "0.2", "0.88", "1.9", "-121.4", "46.3"),
    ("1980-06-02T00", "1.05", "2.51", "4.4", "-121.33733", "46.25016"),
)
"""Statistics rows in the order a build's workers might write them, with rows the ranking does not select."""


@dataclasses.dataclass(frozen=True)
class _Inputs:
    """The files and cache of a catalog run."""

    geometry: Path
    geometry_fingerprint: str
    sampling_map: SamplingMap
    cache: ChunkCache
    statistics: Path
    ranking: Path


def _geometry() -> ScanGeometry:
    """Return a scan geometry over ``GRID`` with a two-by-two kernel whose every placement is valid."""
    mask = np.ones((2, 2), dtype=bool)
    placements = np.ones((GRID.rows - 1, GRID.columns - 1), dtype=bool)
    stride4 = np.zeros_like(placements)
    stride4[::4, ::4] = True
    return ScanGeometry(grid=GRID, domain=SourceFile("domain.geojson", "d" * 64),
                        watershed=SourceFile("watershed.geojson", "a" * 64),
                        probe=GeometryProbe(1980, "1980-05-01T00:00:00", "1980-05-04T00:00:00", 73),
                        valid_cells=np.ones(GRID.shape, dtype=bool), binary=BinaryKernel(mask, 0, 0, placements, stride4),
                        fraction=FractionKernel(mask.astype(np.float64), 0, 0, 4.0, placements),
                        watershed_centroid=(-121.4, 46.1))


def _sampling_map(geometry_fingerprint: str) -> SamplingMap:
    """Return a seven-by-nine map of ``GRID`` with an unsampled column and an unsampled corner."""
    index = np.random.default_rng(20260914).integers(0, GRID.rows * GRID.columns, size=(7, 9)).astype(np.int32)
    index[:, 0] = -1
    index[6, 5:] = -1
    latitudes = LATITUDES[GRID.lat_index0 : GRID.lat_index0 + GRID.rows].astype("<f8")
    longitudes = LONGITUDES[GRID.lon_index0 : GRID.lon_index0 + GRID.columns].astype("<f8")
    return SamplingMap(domain=SourceFile("domain.geojson", "d" * 64), grid=GRID, geometry_fingerprint=geometry_fingerprint,
                       coordinates_sha256=hashlib.sha256(latitudes.tobytes() + longitudes.tobytes()).hexdigest(),
                       band_count=DURATION, lower_left_x=-560, lower_left_y=610,
                       transform=(4000.0, 0.0, -2240000.5, 0.0, -4000.0, 2468000.25), source_index=index,
                       environment={"gdal": "test"})


def _sampled_store_cells(sampling_map: SamplingMap) -> tuple[np.ndarray, np.ndarray]:
    """Return the store latitude and longitude indices of the domain cells that a map samples."""
    index = sampling_map.source_index[sampling_map.source_index >= 0].astype(np.int64)
    return GRID.lat_index0 + index // GRID.columns, GRID.lon_index0 + index % GRID.columns


def _stamp_index(text: str) -> int:
    """Return the store index of an hourly stamp."""
    return int((np.datetime64(text, "h") - np.datetime64(FIRST_STAMP, "h")) // np.timedelta64(1, "h"))


def _counts(sampling_map: SamplingMap) -> np.ndarray:
    """Return seeded counts with scattered fill values and every sampled cell missing four hours into SHORT_START."""
    rng = np.random.default_rng(7)
    counts = rng.integers(0, 400, size=(STAMP_COUNT, LATITUDES.size, LONGITUDES.size)).astype(np.int16)
    counts[rng.random(counts.shape) < 0.05] = FILL_VALUE
    rows, columns = _sampled_store_cells(sampling_map)
    counts[_stamp_index(SHORT_START) + SHORT_STEPS + 1, rows, columns] = FILL_VALUE
    return counts


def _write_statistics(path: Path, skip: str | None = None) -> Path:
    """Write the statistics rows as a CRLF stormhub table, leaving out the row of ``skip``."""
    lines = ["storm_date,min,mean,max,x,y"] + [",".join(row) for row in STATISTICS if row[0] != skip]
    path.write_bytes(("\r\n".join(lines) + "\r\n").encode("utf-8"))
    return path


def _write_ranking(path: Path) -> Path:
    """Write the ranking of ``RANKING`` with the means of its statistics rows."""
    means = {row[0]: row for row in STATISTICS}
    count = len(RANKING)
    ranked = RankedStorms(starts=np.array(RANKING, dtype="datetime64[s]"),
                          mean_in=np.array([float(means[start][2]) for start in RANKING]),
                          min_in=np.array([float(means[start][1]) for start in RANKING]),
                          max_in=np.array([float(means[start][3]) for start in RANKING]),
                          por_rank=np.arange(1, count + 1, dtype=np.int64),
                          annual_rank=np.arange(1, count + 1, dtype=np.int64))
    return write_ranked_storms(path, ranked)


def _inputs(tmp_path: Path, synthetic_store: Store, synthetic_cache: Put, *, missing: tuple[str, ...] = (),
            skip: str | None = None, temperature: bool = False, temperature_gaps: bool = False) -> _Inputs:
    """Write a geometry with its sampling map beside it, a one-store cache, and the statistics and ranking tables."""
    folder = tmp_path / "inputs"
    geometry = _geometry()
    geometry_path = write_geometry(folder / "basin.geometry", geometry)
    sampling_map = _sampling_map(geometry.fingerprint)
    write_sampling_map(folder / "basin.shg4k", sampling_map)
    cache = ChunkCache(tmp_path / "cache")
    counts = _counts(sampling_map)
    kelvin = (2700 + np.abs(counts.astype(np.int32)) % 300).astype(np.int16) if temperature else None
    if kelvin is not None and temperature_gaps:
        kelvin[::5, 1, 1] = FILL_VALUE  # one cell missing every fifth hour, inside every storm's window
    objects = synthetic_store(1980, FIRST_STAMP, counts, LATITUDES, LONGITUDES, chunks=CHUNKS,
                              **({} if kelvin is None else {"temperature_counts": kelvin}))
    cache.write_snapshot({1980: synthetic_cache(cache, 1980, objects, missing=missing)})
    return _Inputs(geometry_path, geometry.fingerprint, sampling_map, cache,
                   _write_statistics(folder / "storm-stats.csv", skip), _write_ranking(folder / "ranked-storms.csv"))


def _arguments(inputs: _Inputs, out: Path, *extra: str, top: int = TOP) -> list[str]:
    """Return catalog arguments for 6-hour storms on two extraction threads, the sampling map found beside the geometry."""
    return ["catalog", "--geometry", str(inputs.geometry), "--storm-stats", str(inputs.statistics),
            "--ranked-storms", str(inputs.ranking), "--top", str(top), "--record-years", str(RECORD_YEARS),
            "--duration", str(DURATION), "--cache-dir", str(inputs.cache.root), "--workers", "2", "--out", str(out),
            *extra]


def _tree(root: Path) -> list[str]:
    """Return the path of every file and directory under ``root``, relative to it, in sorted order."""
    return sorted(path.relative_to(root).as_posix() for path in root.rglob("*"))


def test_catalog_writes_the_blob_of_the_top_ranked_storms_and_reports_the_run(
        tmp_path: Path, synthetic_store: Store, synthetic_cache: Put, capsys: pytest.CaptureFixture[str]) -> None:
    """catalog writes the bytes that write_blob writes for the extracted storms, in catalog order with source ranks."""
    inputs = _inputs(tmp_path, synthetic_store, synthetic_cache)
    out, report = tmp_path / "out" / "basin.catalog", tmp_path / "catalog.json"
    assert main(_arguments(inputs, out, "--report", str(report))) == 0
    assert sorted(entry.name for entry in out.parent.iterdir()) == ["basin.catalog", "basin.catalog-flags.csv"]
    assert sorted(entry.name for entry in tmp_path.iterdir()) == ["cache", "catalog.json", "inputs", "out"]

    header = read_blob_header(out)
    assert blob_fingerprint(out) == header.content_fingerprint == verify_blob(out).content_fingerprint
    selected = sorted((np.datetime64(start, "s"), rank) for rank, start in enumerate(RANKING[:TOP], start=1))
    assert [storm.storm_date for storm in header.storms] == [start.astype(datetime) for start, _ in selected]
    assert [storm.source_rank for storm in header.storms] == [2, 1, 3]
    assert [storm.steps for storm in header.storms] == [DURATION, DURATION, SHORT_STEPS]
    grid, (footprint,) = covering_grid([inputs.sampling_map.extent], SHG_CELL_SIZE)
    assert header.grid == grid and header.record_years == RECORD_YEARS
    assert (header.arrival_rate, header.arrival_rate_source) == (TOP / RECORD_YEARS, "record_count")

    provenance = header.provenance
    extractor = StormExtractor(inputs.cache, inputs.sampling_map, duration_hours=DURATION)
    rows = {row[0]: dict(zip(("storm_date", "min", "mean", "max", "x", "y"), row)) for row in STATISTICS}
    storms, valid = [], np.zeros(grid.shape, dtype=bool)
    for start, rank in selected:
        block = extractor.extract(start)
        fields = stormhub_source_fields(rows[np.datetime_as_string(start, unit="h")], grid)
        storms.append(StormBlock(fields.storm_date, block.depths, *footprint, fields.source_row, fields.source_column,
                                 fields.source_basin_average_depth, source_rank=rank))
        valid |= combine_observed(grid, [footprint], [block.observed])
    assert valid.any() and not valid.all()
    assert (provenance["generator"], provenance["decode"], provenance["resample"]) == (
        "stochastics-forcing", "store-declared", "stormhub-nearest")
    assert provenance["inputs_fingerprint"] == inputs_fingerprint(extractor.input_entries())
    assert provenance["geometry_fingerprint"] == inputs.geometry_fingerprint
    digest = hashlib.sha256(inputs.ranking.read_bytes()).hexdigest()
    assert provenance["selection"] == f"the top {TOP} storms by por_rank of the storm ranking ranked-storms.csv (SHA-256 {digest})"
    expected = write_blob(tmp_path / "expected.catalog", grid, storms, RECORD_YEARS,
                          provenance=BlobProvenance(**provenance), duration_hours=float(DURATION), data_valid=valid)
    assert out.read_bytes() == (tmp_path / "expected.catalog").read_bytes()

    lines = capsys.readouterr().out.splitlines()
    assert lines[0].startswith(f"Selected the top {TOP} storms of ranked-storms.csv;")
    assert f"Sized {TOP} of {TOP} storms" in lines[1] and f"Wrote {TOP} of {TOP} storms" in lines[2]
    assert lines[3] == f"Wrote {out}: {TOP} storms, content fingerprint {expected.content_fingerprint}."
    assert lines[4] == (f"Catalog grid: 7 by 9 cells of 4000 m from SHG cell (-560, 610) in EPSG:5070; 1 storms end "
                        f"before step {DURATION}.")
    assert lines[5] == f"Blob size: {out.stat().st_size:,} bytes; inputs fingerprint {provenance['inputs_fingerprint']}."
    flags = out.parent / "basin.catalog-flags.csv"
    assert lines[6] == f"Hourly values of at least 10 in: 0 in 0 steps of 0 storms; wrote {flags}."
    assert flags.read_bytes() == write_catalog_flags(tmp_path / "no-flags.csv", [], threshold_in=10.0,
                                                     content_fingerprint=expected.content_fingerprint,
                                                     crs_token="EPSG:5070", storm_count=TOP).read_bytes()
    document = json.loads(report.read_text(encoding="utf-8"))
    result = document["result"]
    assert document["command"] == "catalog" and "numpy" in document["environment"]
    assert (result["path"], result["content_fingerprint"], result["storms"]) == (out.name, expected.content_fingerprint,
                                                                                TOP)
    assert (result["blob_bytes"], result["payload_offset"]) == (out.stat().st_size, header.payload_offset)
    assert result["grid"] == dataclasses.asdict(grid) and result["provenance"] == provenance
    assert result["steps"] == {str(SHORT_STEPS): 1, str(DURATION): 2}
    assert result["data_valid_cells"] == int(valid.sum()) and result["workers"] == 2
    assert result["sampling_map"]["fingerprint"] == inputs.sampling_map.fingerprint
    assert result["peak_rss_bytes"] > 0 and document["elapsed_seconds"] >= 0.0
    assert result["hourly_flags"] == {"path": flags.name, "written": True, "threshold_in": 10.0, "flagged_values": 0,
                                      "flagged_steps": 0, "flagged_storms": 0, "max_in": None, "max_storm_date": None,
                                      "max_stamp": None}


FLAG_THRESHOLD = 1.2
"""A block threshold, in inches, that the synthetic counts from about 305 through 399 reach."""


def _expected_flags(path: Path, threshold: float) -> list[BlockFlag]:
    """Flag every step of every block of a blob, reading each block with NumPy directly and comparing in binary64."""
    header = read_blob_header(path)
    grid = header.grid
    flags = []
    for index, storm in enumerate(header.storms):
        block = np.fromfile(path, dtype="<f4", count=storm.value_count,
                            offset=header.payload_offset + storm.block_offset).reshape(storm.shape)
        for step in range(storm.steps):
            values = block[step].reshape(-1)
            flagged = values.astype(np.float64) >= threshold
            if not flagged.any():
                continue
            largest = values[flagged].max()
            row, column = divmod(int(np.flatnonzero(flagged & (values == largest))[0]), storm.columns)
            grid_row, grid_column = storm.footprint_row + row, storm.footprint_column + column
            flags.append(BlockFlag(index, storm.storm_date, storm.source_rank, step,
                                   storm.storm_date + timedelta(hours=step + 1), int(flagged.sum()), float(largest),
                                   grid_row, grid_column, grid.origin_x + (grid_column + 0.5) * grid.cell_width,
                                   grid.origin_y + (grid_row + 0.5) * grid.cell_height))
    return flags


def test_catalog_reports_flagged_block_values_without_changing_the_blob(
        tmp_path: Path, synthetic_store: Store, synthetic_cache: Put) -> None:
    """A low --flag-threshold writes the blob's same bytes and a report equal to a direct reading of its blocks."""
    inputs = _inputs(tmp_path, synthetic_store, synthetic_cache)
    plain, flagged = tmp_path / "plain" / "basin.catalog", tmp_path / "flagged" / "basin.catalog"
    flags, report = tmp_path / "reports" / "flags.csv", tmp_path / "catalog.json"
    assert main(_arguments(inputs, plain)) == 0
    assert main(_arguments(inputs, flagged, "--flag-threshold", str(FLAG_THRESHOLD), "--flags-out", str(flags),
                           "--report", str(report))) == 0
    assert flagged.read_bytes() == plain.read_bytes()
    assert sorted(entry.name for entry in flagged.parent.iterdir()) == ["basin.catalog"]
    header = read_blob_header(flagged)
    expected = _expected_flags(flagged, FLAG_THRESHOLD)
    assert len(expected) > TOP and {flag.storm_index for flag in expected} == set(range(TOP))
    values = sum(flag.flagged_cells for flag in expected)
    assert flags.read_bytes() == write_catalog_flags(tmp_path / "expected.csv", expected, threshold_in=FLAG_THRESHOLD,
                                                     content_fingerprint=header.content_fingerprint,
                                                     crs_token="EPSG:5070", storm_count=TOP).read_bytes()
    assert flags.read_text(encoding="utf-8").split("\n")[:11] == [
        f"# content_fingerprint: {header.content_fingerprint}", "# contract: stochastics.forcing.hourly-flags",
        "# crs_token: EPSG:5070", f"# flagged_steps: {len(expected)}", f"# flagged_storms: {TOP}",
        f"# flagged_values: {values}", f"# storms: {TOP}", "# table: catalog", f"# threshold_in: {FLAG_THRESHOLD!r}",
        "# version: 1.0", ",".join(CATALOG_FLAGS_HEADER)]
    largest = max(expected, key=lambda flag: flag.max_in)
    assert json.loads(report.read_text(encoding="utf-8"))["result"]["hourly_flags"] == {
        "path": flags.name, "written": True, "threshold_in": FLAG_THRESHOLD, "flagged_values": values,
        "flagged_steps": len(expected),
        "flagged_storms": TOP, "max_in": largest.max_in, "max_storm_date": largest.storm_date.isoformat(),
        "max_stamp": largest.stamp.isoformat()}


def test_quality_reports_an_existing_blob_as_catalog_does_and_refuses_a_damaged_blob(
        tmp_path: Path, synthetic_store: Store, synthetic_cache: Put, capsys: pytest.CaptureFixture[str]) -> None:
    """quality writes the report that catalog wrote, leaves the blob unchanged, and fails in one line on damaged content."""
    inputs = _inputs(tmp_path, synthetic_store, synthetic_cache)
    blob, flags = tmp_path / "out" / "basin.catalog", tmp_path / "reports" / "catalog-flags.csv"
    assert main(_arguments(inputs, blob, "--flag-threshold", str(FLAG_THRESHOLD), "--flags-out", str(flags))) == 0
    before = blob.read_bytes()
    capsys.readouterr()
    report = tmp_path / "quality.json"
    assert main(["quality", "--blob", str(blob), "--flag-threshold", str(FLAG_THRESHOLD), "--report", str(report)]) == 0
    default = tmp_path / "out" / "basin.catalog-flags.csv"
    assert default.read_bytes() == flags.read_bytes() and blob.read_bytes() == before
    header = read_blob_header(blob)
    lines = capsys.readouterr().out.splitlines()
    assert lines[0].startswith(f"Read {TOP} of {TOP} storms (")
    assert lines[1] == f"Verified {blob}: {TOP} storms, content fingerprint {header.content_fingerprint}."
    expected = _expected_flags(blob, FLAG_THRESHOLD)
    assert lines[2].startswith(f"Hourly values of at least {FLAG_THRESHOLD:g} in: "
                               f"{sum(flag.flagged_cells for flag in expected):,} in {len(expected):,} steps of {TOP} "
                               "storms, the largest ")
    document = json.loads(report.read_text(encoding="utf-8"))
    assert document["command"] == "quality" and "numpy" in document["environment"]
    result = document["result"]
    assert (result["blob"], result["content_fingerprint"], result["verified"], result["storms"]) == (
        blob.name, header.content_fingerprint, True, TOP)
    assert result["hourly_flags"]["flagged_steps"] == len(expected) and result["peak_rss_bytes"] > 0

    damaged = tmp_path / "damaged" / "basin.catalog"
    damaged.parent.mkdir()
    data = bytearray(before)
    data[header.payload_offset + 1] ^= 0x40
    damaged.write_bytes(bytes(data))
    assert main(["quality", "--blob", str(damaged)]) == 1
    captured = capsys.readouterr()
    assert captured.err.startswith("stochastics gridded quality: BlobIntegrityError: The content of ")
    assert captured.err.count("\n") == 1 and captured.out.count("Verified") == 0
    assert sorted(path.name for path in damaged.parent.iterdir()) == ["basin.catalog"]
    assert main(["quality", "--blob", str(blob), "--out", str(blob)]) == 1
    assert "would replace" in capsys.readouterr().err and blob.read_bytes() == before
    from stochastics.gridded.quality import DEFAULT_THRESHOLD_IN

    assert common_module.DEFAULT_FLAG_THRESHOLD_IN == DEFAULT_THRESHOLD_IN


def test_a_flag_report_held_open_stops_catalog_and_quality_before_any_storm_is_read(
        tmp_path: Path, synthetic_store: Store, synthetic_cache: Put, capsys: pytest.CaptureFixture[str],
        monkeypatch: pytest.MonkeyPatch, hold_open: Callable[[Path], contextlib.AbstractContextManager[None]]) -> None:
    """A report that another program holds open is refused with the blob's checks, before extraction or blob reading."""
    inputs = _inputs(tmp_path, synthetic_store, synthetic_cache)
    out = tmp_path / "out" / "basin.catalog"
    flags = out.parent / "basin.catalog-flags.csv"
    flags.parent.mkdir()
    flags.write_bytes(b"open in a spreadsheet")
    extracted: list[np.datetime64] = []
    real_extract = StormExtractor.extract
    monkeypatch.setattr(StormExtractor, "extract", lambda self, start: extracted.append(start) or real_extract(self, start))
    refusal = f"{flags} cannot be replaced: another program may hold it open ("
    with hold_open(flags):
        assert main(_arguments(inputs, out, "--report", str(tmp_path / "catalog.json"))) == 1
        captured = capsys.readouterr()
        assert captured.err.startswith(f"stochastics gridded catalog: OSError: {refusal}")
        assert captured.err.endswith("). Close it before writing the flag report.\n") and captured.err.count("\n") == 1
        assert main(["quality", "--blob", str(tmp_path / "missing.catalog"), "--out", str(flags)]) == 1
        assert capsys.readouterr().err.startswith(f"stochastics gridded quality: OSError: {refusal}")
    assert extracted == [] and captured.out == "" and not (tmp_path / "catalog.json").exists()
    assert sorted(entry.name for entry in out.parent.iterdir()) == ["basin.catalog-flags.csv"]
    assert flags.read_bytes() == b"open in a spreadsheet"


def test_catalog_warns_in_one_line_and_succeeds_when_the_report_fails_after_the_blob(
        tmp_path: Path, synthetic_store: Store, synthetic_cache: Put, capsys: pytest.CaptureFixture[str],
        monkeypatch: pytest.MonkeyPatch) -> None:
    """A report that cannot be written once the blob is final leaves the blob, prints the quality command, and exits 0."""
    import stochastics.gridded.quality as quality_module

    inputs = _inputs(tmp_path, synthetic_store, synthetic_cache)
    out, report = tmp_path / "out" / "basin.catalog", tmp_path / "catalog.json"
    flags = out.parent / "basin.catalog-flags.csv"

    def refuse(path: Path, *arguments: Any, **keywords: Any) -> Path:
        raise PermissionError(13, "Permission denied", str(path))

    with monkeypatch.context() as patch:
        patch.setattr(quality_module, "write_catalog_flags", refuse)
        assert main(_arguments(inputs, out, "--report", str(report))) == 0
    captured = capsys.readouterr()
    header = read_blob_header(out)
    assert verify_blob(out).content_fingerprint == header.content_fingerprint and not flags.exists()
    assert captured.out.splitlines()[6] == (f"Hourly values of at least 10 in: 0 in 0 steps of 0 storms; the report "
                                            f"{flags} was not written.")
    assert captured.err == (f"stochastics gridded catalog: warning: the blob is complete, but its flag report {flags} "
                            f"could not be written (Permission denied); write it with: stochastics gridded quality "
                            f"--blob {out} --out {flags} --flag-threshold 10.0\n")
    assert json.loads(report.read_text(encoding="utf-8"))["result"]["hourly_flags"]["written"] is False
    assert main(["quality", "--blob", str(out), "--out", str(flags), "--flag-threshold", "10.0"]) == 0
    assert flags.read_bytes() == write_catalog_flags(tmp_path / "expected.csv", [], threshold_in=10.0,
                                                     content_fingerprint=header.content_fingerprint,
                                                     crs_token="EPSG:5070", storm_count=TOP).read_bytes()


@pytest.mark.parametrize("value", ["nan", "inf", "-inf", "1e400", "0", "-2.5", "ten"])
@pytest.mark.parametrize("command", ["catalog", "quality"])
def test_flag_thresholds_that_are_not_finite_positive_numbers_are_argument_errors(
        tmp_path: Path, capsys: pytest.CaptureFixture[str], command: str, value: str) -> None:
    """Every --flag-threshold that is not a finite positive number exits 2 before any file is read or written."""
    if command == "quality":
        arguments = ["quality", "--blob", str(tmp_path / "basin.catalog")]
    else:
        arguments = ["catalog", "--geometry", "g", "--storm-stats", "s", "--ranked-storms", "r", "--top", "1",
                     "--record-years", "1", "--out", str(tmp_path / "basin.catalog")]
    with pytest.raises(SystemExit) as caught:
        main([*arguments, f"--flag-threshold={value}"])
    assert caught.value.code == 2
    assert f"argument --flag-threshold: must be a finite positive number of inches; got '{value}'" in capsys.readouterr().err
    assert list(tmp_path.iterdir()) == []


def _other_map(tmp_path: Path) -> Path:
    """Write the sampling map under the fingerprint of another scan geometry."""
    return write_sampling_map(tmp_path / "other" / "other.shg4k", _sampling_map("e" * 64))


RANKING_EDITS = {
    "duplicate": (b"\r\n1980-06-01T00,", b"\r\n1980-06-03T12,"),
    "mean": (b",5.12,", b",5.13,"),
    "unselected mean": (b",2.51,", b",2.5,"),
}
"""Ranking byte edits: por_rank 2 takes the window start of por_rank 1, or por_rank 2 or 4 changes its mean."""

OUTPUTS = {"name": "out/basin.blob", "unwritable": "occupied/basin.catalog",
           "file ancestor": "occupied/nested/basin.catalog"}
"""Output paths, relative to the test directory, of the refusal cases that do not write ``out/basin.catalog``."""


@pytest.mark.parametrize(("case", "message"), [
    ("uncached", "ValueError: 1 chunk objects that the windows from 1980-06-01T00:00:00 through 1980-06-04T12:00:00 "),
    ("top", "ValueError: "),
    ("statistics", "has no row for 1980-06-03T12, the window start of por_rank 1."),
    ("map", "was built for the scan geometry with fingerprint " + "e" * 64),
    ("name", "ValueError: A catalog blob file must be named <name>.catalog"),
    ("duplicate", "ranked-storms.csv line 3 repeats the window start 1980-06-03T12 of line 2."),
    ("mean", "storm-stats.csv line 4 gives the window start 1980-06-01T00 the mean 5.12, but "),
    ("unselected mean", "storm-stats.csv line 7 gives the window start 1980-06-02T00 the mean 2.51, but "),
    ("unwritable", "basin.catalog cannot be written: a new directory cannot be created in "),
    ("file ancestor", "basin.catalog cannot be written: a new directory cannot be created in "),
    ("read-only", "basin.catalog is read-only, so a new blob cannot replace it."),
])
def test_catalog_refuses_before_extracting_and_writes_nothing(
        tmp_path: Path, synthetic_store: Store, synthetic_cache: Put, capsys: pytest.CaptureFixture[str], case: str,
        message: str) -> None:
    """Refused inputs and output locations exit 1 before any storm is extracted and leave no file or probe behind."""
    if case == "read-only" and os.name != "nt":
        pytest.skip("Only Windows refuses to rename a file over a read-only file.")
    sampling_map = _sampling_map("0" * 64)
    rows, columns = _sampled_store_cells(sampling_map)
    uncached = f"APCP_surface/0.{int(rows[0]) // CHUNKS[1]}.{int(columns[0]) // CHUNKS[2]}"
    inputs = _inputs(tmp_path, synthetic_store, synthetic_cache, missing=(uncached,) if case == "uncached" else (),
                     skip=RANKING[0] if case == "statistics" else None)
    if case in RANKING_EDITS:
        old, new = RANKING_EDITS[case]
        data = inputs.ranking.read_bytes()
        assert data.count(old) == 1
        inputs.ranking.write_bytes(data.replace(old, new))
    occupied, report = tmp_path / "occupied", tmp_path / "catalog.json"
    out = tmp_path / OUTPUTS.get(case, "out/basin.catalog")
    if case in ("unwritable", "file ancestor"):
        occupied.write_bytes(b"a file where the output directory belongs")
    elif case == "read-only":
        out.parent.mkdir()
        out.write_bytes(b"an older blob")
        out.chmod(stat.S_IREAD)
    extra = ["--report", str(report)]
    if case == "map":
        extra += ["--sampling-map", str(_other_map(tmp_path))]
    top = len(RANKING) + 1 if case == "top" else TOP
    before = _tree(tmp_path)
    assert main(_arguments(inputs, out, *extra, top=top)) == 1
    captured = capsys.readouterr()
    assert captured.err.startswith("stochastics gridded catalog: ") and message in captured.err
    if case == "top":
        assert f"ranks {len(RANKING)} storms, fewer than the {top} that --top selects." in captured.err
    elif case == "mean":
        assert "ranked-storms.csv line 3 ranks it at por_rank 2 with the mean 5.13." in captured.err
    elif case == "unselected mean":
        assert "ranked-storms.csv line 5 ranks it at por_rank 4 with the mean 2.5." in captured.err
    elif case in ("unwritable", "file ancestor"):
        assert f"a new directory cannot be created in {occupied} (" in captured.err
    assert captured.err.count("\n") == 1 and captured.out == "" and not report.exists()
    if case in ("unwritable", "file ancestor"):
        assert occupied.read_bytes() == b"a file where the output directory belongs"
    elif case == "read-only":
        out.chmod(stat.S_IREAD | stat.S_IWRITE)
        assert out.read_bytes() == b"an older blob"
    assert _tree(tmp_path) == before


@pytest.mark.parametrize(("output", "refusal", "message"), [
    ("basin.catalog", None, None),
    ("new/deeper/basin.catalog", None, None),
    ("catalogs/basin.catalog", ("open", 1), None),
    ("basin.catalog", ("open", 1), "a new file cannot be created in {root} (Access is denied)."),
    ("catalogs/basin.catalog", ("mkdir", 1), "a new directory cannot be created in {root} (Access is denied)."),
    ("catalogs/basin.catalog", ("open", 2),
     "a new file cannot be created in a new directory in {root} (Access is denied)."),
])
def test_the_output_check_probes_where_the_writer_creates_its_directory_and_file(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, output: str, refusal: tuple[str, int] | None,
        message: str | None) -> None:
    """The check passes or fails as the writer would, for existing and missing directories, and leaves no probe."""
    root = tmp_path / "root"
    root.mkdir()
    target = root / output
    with monkeypatch.context() as patch:
        if refusal is not None:
            name, depth = refusal
            original = getattr(os, name)

            def refuse(path: Any, *args: Any, **kwargs: Any) -> Any:
                """Refuse a path ``depth`` levels below ``root`` as access denied, and pass any other path on."""
                if Path(path).parents[depth - 1] == root:
                    raise PermissionError(13, "Access is denied", str(path))
                return original(path, *args, **kwargs)

            patch.setattr(os, name, refuse)
        if message is None:
            cli_module._check_writable(target)
        else:
            with pytest.raises(OSError, match=re.escape(f"{target} cannot be written: {message.format(root=root)}")):
                cli_module._check_writable(target)
    assert list(root.iterdir()) == []


def test_catalog_compares_means_by_value_and_records_the_ranking_bytes_it_selected_from(
        tmp_path: Path, synthetic_store: Store, synthetic_cache: Put, monkeypatch: pytest.MonkeyPatch) -> None:
    """Means compare by value, and the recorded digest is that of the ranking bytes read, not of a later file."""
    inputs = _inputs(tmp_path, synthetic_store, synthetic_cache)
    data = inputs.ranking.read_bytes()
    assert data.count(b",6.25,") == 1
    data = data.replace(b",6.25,", b",6.250,")
    inputs.ranking.write_bytes(data)
    measure = cli_module._free_bytes

    def replace_ranking_then_measure(target: Path) -> int:
        inputs.ranking.write_bytes(b"storm_date,mean,min,max,por_rank,annual_rank\r\n")
        return measure(target)

    monkeypatch.setattr(cli_module, "_free_bytes", replace_ranking_then_measure)
    out = tmp_path / "out" / "basin.catalog"
    assert main(_arguments(inputs, out)) == 0
    assert read_blob_header(out).provenance["selection"] == (
        f"the top {TOP} storms by por_rank of the storm ranking ranked-storms.csv "
        f"(SHA-256 {hashlib.sha256(data).hexdigest()})")
    assert inputs.ranking.read_bytes() != data


def test_catalog_preflight_needs_only_selected_windows(tmp_path, synthetic_store, synthetic_cache):
    """A gap between selected storms is not a required input."""
    inputs = _inputs(tmp_path, synthetic_store, synthetic_cache, missing=("APCP_surface/3.0.0",))
    out = tmp_path / "sparse.catalog"
    assert main(_arguments(inputs, out)) == 0
    assert len(verify_blob(out).storms) == TOP


def test_catalog_extracts_each_storm_once(tmp_path, synthetic_store, synthetic_cache, monkeypatch):
    """Staging preserves variable-length blocks without rereading source storms."""
    inputs = _inputs(tmp_path, synthetic_store, synthetic_cache)
    seen = []
    original = StormExtractor.extract
    def extract(self, start):
        seen.append(start)
        return original(self, start)
    monkeypatch.setattr(StormExtractor, "extract", extract)
    out = tmp_path / "once.catalog"
    assert main(_arguments(inputs, out)) == 0
    assert len(seen) == TOP
    assert [storm.steps for storm in verify_blob(out).storms] == [DURATION, DURATION, SHORT_STEPS]


def test_catalog_reuses_one_extraction_pool(tmp_path, synthetic_store, synthetic_cache, monkeypatch):
    """Workers and decompression buffers survive between storms and are closed once."""
    import stochastics.gridded.mirror.extract as module
    original = module.ThreadPoolExecutor
    pools = []
    def pool(*args, **kwargs):
        created = original(*args, **kwargs)
        pools.append(created)
        return created
    monkeypatch.setattr(module, "ThreadPoolExecutor", pool)
    inputs = _inputs(tmp_path, synthetic_store, synthetic_cache)
    assert main(_arguments(inputs, tmp_path / "pool.catalog")) == 0
    assert len(pools) == 1
    assert pools[0]._shutdown


def test_strict_catalog_rejects_incomplete_observations(tmp_path, synthetic_store, synthetic_cache, capsys):
    """Strict coverage fails explicitly; it never silently drops storms or alters exposure."""
    inputs = _inputs(tmp_path, synthetic_store, synthetic_cache)
    out = tmp_path / "strict.catalog"
    assert main(_arguments(inputs, out, "--profile", "strict")) == 1
    assert "strict" in capsys.readouterr().err
    assert not out.exists()


def test_catalog_with_temperature_days_equals_catalog_temperature_on_its_plain_blob(
        tmp_path: Path, synthetic_store: Store, synthetic_cache: Put) -> None:
    """--temperature-days writes, in one pass, the bytes catalog-temperature writes from the plain blob."""
    # Arrange
    inputs = _inputs(tmp_path, synthetic_store, synthetic_cache, temperature=True)
    plain, warm, rebuilt = (tmp_path / "out" / f"{name}.catalog" for name in ("plain", "warm", "rebuilt"))
    # Act
    assert main(_arguments(inputs, plain)) == 0
    assert main(_arguments(inputs, warm, "--temperature-days", "2")) == 0
    assert main(["catalog-temperature", "--blob", str(plain), "--sampling-map", str(inputs.geometry.parent /
                 "basin.shg4k"), "--cache-dir", str(inputs.cache.root), "--out", str(rebuilt), "--days", "2",
                 "--antecedent-hours", "0", "--workers", "2"]) == 0
    # Assert
    header = verify_blob(warm)
    assert header.version == "2.0" and [entry.days for entry in header.temperature.storms] == [2, 2, 1]
    assert warm.read_bytes() == rebuilt.read_bytes()
    assert header.content_fingerprint == read_blob_header(plain).content_fingerprint
    assert read_blob_header(plain).version == "1.2"


def test_catalog_with_a_compressed_codec_writes_the_recoded_blob_of_the_default_build(
        tmp_path: Path, synthetic_store: Store, synthetic_cache: Put) -> None:
    """--codec zstd-f32 writes, in one pass, the blob recode_blob makes of the default float32 build."""
    # Arrange
    inputs = _inputs(tmp_path, synthetic_store, synthetic_cache)
    plain, compressed, recoded = (tmp_path / "out" / f"{name}.catalog" for name in ("plain", "compressed", "recoded"))
    report = tmp_path / "compressed.json"
    # Act
    assert main(_arguments(inputs, plain)) == 0
    assert main(_arguments(inputs, compressed, "--codec", "zstd-f32", "--report", str(report))) == 0
    recode_blob(plain, recoded, codec="zstd-f32")
    # Assert
    header = verify_blob(compressed)
    assert (header.version, header.codec) == ("3.0", "zstd-f32")
    assert read_blob_header(plain).codec == "float32"
    assert compressed.read_bytes() == recoded.read_bytes()
    catalog, _, _ = load_blob(compressed)
    reference, _, _ = load_blob(plain)
    assert catalog.content_fingerprint == reference.content_fingerprint == header.content_fingerprint
    assert catalog.precipitation_fingerprint == reference.precipitation_fingerprint
    for storm, expected in zip(catalog.storms, reference.storms, strict=True):
        assert np.asarray(storm.block).tobytes() == np.asarray(expected.block).tobytes()
    assert json.loads(report.read_text(encoding="utf-8"))["result"]["codec"] == "zstd-f32"


def test_catalog_refuses_an_unknown_codec_before_reading_anything(
        tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """A --codec that is not a blob codec exits 2, naming the codecs, before any file is read or written."""
    # Arrange
    arguments = ["catalog", "--geometry", "g", "--storm-stats", "s", "--ranked-storms", "r", "--top", "1",
                 "--record-years", "1", "--out", str(tmp_path / "basin.catalog")]
    # Act
    with pytest.raises(SystemExit) as caught:
        main([*arguments, "--codec", "zstd"])
    # Assert
    assert caught.value.code == 2
    error = capsys.readouterr().err
    assert "argument --codec: invalid choice: 'zstd'" in error
    assert all(codec in error for codec in ("float32", "zstd-u16", "zstd-f32"))
    assert list(tmp_path.iterdir()) == []



def test_catalog_temperature_gap_fill_writes_the_filled_blocks_and_the_default_keeps_them_as_found(
        tmp_path: Path, synthetic_store: Store, synthetic_cache: Put, capsys) -> None:
    """--temperature-gap-fill hour-day-cell writes the extractor's filled blocks and records the rule; without it, nothing changes."""
    from stochastics.gridded.mirror.extract import read_sampling_map
    from stochastics.gridded.temperature import DailyTemperatureExtractor
    from stochastics.catalog.temperature import CatalogTemperature

    # Arrange
    inputs = _inputs(tmp_path, synthetic_store, synthetic_cache, temperature=True, temperature_gaps=True)
    warm, filled = (tmp_path / "out" / f"{name}.catalog" for name in ("warm", "filled"))
    # Act
    assert main(_arguments(inputs, warm, "--temperature-days", "2")) == 0
    assert main(_arguments(inputs, filled, "--temperature-days", "2", "--temperature-gap-fill", "hour-day-cell")) == 0
    refused = main(_arguments(inputs, tmp_path / "out" / "alone.catalog", "--temperature-gap-fill", "hour-day-cell"))
    # Assert
    plain_header, filled_header = read_blob_header(warm), read_blob_header(filled)
    assert plain_header.temperature.gap_fill is None and filled_header.temperature.gap_fill == "hour-day-cell"
    assert filled_header.content_fingerprint == plain_header.content_fingerprint
    extractor = DailyTemperatureExtractor(ChunkCache(inputs.cache.root), read_sampling_map(inputs.geometry.parent / "basin.shg4k"),
                                          days=2, gap_fill="hour-day-cell")
    temperature, plain = CatalogTemperature.from_blob(filled), CatalogTemperature.from_blob(warm)
    for index, storm in enumerate(filled_header.storms):
        expected = extractor.extract(storm.storm_date).kelvin
        assert np.array_equal(temperature.block(index).view(np.uint32), expected.view(np.uint32))
        assert np.isfinite(temperature.block(index)).all()
    # the fixture's gaps reach the blocks as found, so the option did the filling
    assert any(np.isnan(plain.block(index)).any() for index in range(len(filled_header.storms)))
    assert refused != 0 and "--temperature-gap-fill needs --temperature-days" in capsys.readouterr().err


def test_the_catalog_report_names_its_files_and_reads_the_same_from_any_folder(tmp_path: Path, synthetic_store: Store,
                                                                               synthetic_cache: Put) -> None:
    """The report names the catalog, its flag report and its sampling map by file name, so it carries no machine path."""
    reports = []
    for folder in ("here", "elsewhere"):
        # Arrange
        root = tmp_path / folder
        inputs = _inputs(root, synthetic_store, synthetic_cache)
        report = root / "catalog.json"
        # Act
        assert main(_arguments(inputs, root / "out" / "basin.catalog", "--report", str(report))) == 0
        reports.append(json.loads(report.read_text(encoding="utf-8")))
    # Assert: the same report but for what the run itself measured, and no folder of either run in it
    run_dependent = ("sizing_seconds", "writing_seconds", "peak_rss_bytes")
    for document in reports:
        document.pop("elapsed_seconds")
        for key in run_dependent:
            document["result"].pop(key)
    assert reports[0] == reports[1]
    text = json.dumps(reports[0])
    assert json.dumps(str(tmp_path))[1:-1] not in text and str(tmp_path).replace("\\", "/") not in text
    assert reports[0]["result"]["path"] == "basin.catalog" and reports[0]["result"]["sampling_map"]["path"] == "basin.shg4k"
