"""Tests for the stochastics gridded stats, rank, and sampling-map commands: files, reports, and failures."""

from __future__ import annotations

import dataclasses
import json
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("zstandard")
pytest.importorskip("scipy")
pytest.importorskip("pyarrow")
pytest.importorskip("psutil")

from stochastics.gridded.cache import ChunkCache
from stochastics.cli.gridded import main
from stochastics.gridded.conventions import FILL_VALUE
from stochastics.gridded.scan_geometry import (
    BinaryKernel,
    FractionKernel,
    GeometryGrid,
    GeometryProbe,
    ScanGeometry,
    SourceFile,
    read_geometry,
    write_geometry,
)
from stochastics.gridded.mirror.extract import build_sampling_map, read_sampling_map
from stochastics.gridded.mirror.ranking import run_storm_ranking
from stochastics.gridded.stamps import read_store_coordinates

pytestmark = pytest.mark.filterwarnings("ignore:Use `@` matmul instead of `\\*` mul operator:PendingDeprecationWarning")

Store = Callable[..., dict[str, bytes]]
Put = Callable[..., dict[str, str]]

STATS_HEADER = "storm_date,min,mean,max,x,y"
RANK_KEYWORDS: dict[str, float | int] = {"threshold_in": 1.2, "duration_h": 48, "buffer_h": 12}
"""The ranking arguments the rank test passes; each differs from the command's default."""
RANK_DEFAULTS: tuple[dict[str, float | int], ...] = ({"threshold_in": 1.0}, {"duration_h": 72}, {"buffer_h": 24})

STATS_LATITUDES = 46.0 + 0.01 * np.arange(34) + 1e-11 * (np.arange(34) % 3)
STATS_LONGITUDES = -121.5 + 0.01 * np.arange(46) + 1e-11 * (np.arange(46) % 5)
LAT_INDEX0, LON_INDEX0, ROWS, COLUMNS = 2, 3, 30, 40
STATS_CHUNKS = (12, 8, 16)
KERNEL = np.array([[0, 1, 1, 1, 0, 0], [1, 1, 1, 1, 1, 0], [1, 1, 1, 1, 1, 1], [0, 1, 1, 1, 1, 1], [0, 0, 1, 1, 1, 0]],
                  dtype=bool)
HOME = (9, 13)
STATS_FIRST_STAMP, STATS_FIRST, STATS_LAST = "1980-12-29T00", "1980-12-29T00", "1980-12-31T00"
UNCACHED_CHUNK = "APCP_surface/2.1.1"
"""A chunk that the statistics windows read: stamps 1980-12-30T00 through T11, store rows 8-15, columns 16-31."""

STEP = 1.0 / 120.0
MAP_LAT0, MAP_LON0 = 46.0, -121.5
MAP_LATITUDES = MAP_LAT0 + STEP * np.arange(40)
MAP_LONGITUDES = MAP_LON0 + STEP * np.arange(50)
MAP_GRID = GeometryGrid(lat_index0=3, lon_index0=5, rows=31, columns=37, lat_first=float(MAP_LATITUDES[3]),
                        lon_first=float(MAP_LONGITUDES[5]), resolution_x=STEP, resolution_y=STEP)
"""The label window of ``DOMAIN_RING``, whose every row and column the polygon touches."""
DOMAIN_RING = ((4.8, 2.8), (41.8, 2.8), (41.8, 22.8), (30.8, 22.8), (30.8, 33.8), (4.8, 33.8), (4.8, 2.8))
"""The domain polygon in cell units, column then row, with every edge 0.3 of a cell inside a grid cell."""


def _require_stormhub_mirror() -> None:
    """Skip the test unless the GDAL stack of the geo extra is installed."""
    for name in ("rasterio", "rioxarray", "shapely"):
        pytest.importorskip(name)


def _write_stats_table(path: Path) -> Path:
    """Write a seeded CRLF statistics table of 60 shuffled daily starts across a year boundary with tied means."""
    rng = np.random.default_rng(20260914)
    base = np.datetime64("1979-11-20T00", "h")
    lines = [STATS_HEADER]
    for offset in rng.permutation(rng.choice(np.arange(0, 24 * 120, 24), size=60, replace=False)).tolist():
        mean = round(int(rng.integers(80, 160)) / 100, 2)
        low, high = round(mean * float(rng.uniform(0.1, 0.9)), 2), round(mean * float(rng.uniform(1.1, 3.0)), 2)
        date = np.datetime_as_string(base + np.timedelta64(offset, "h"), unit="h")
        lines.append(f"{date},{low},{mean},{high},-122.17949166750748,46.13529858740092")
    path.write_bytes(("\r\n".join(lines) + "\r\n").encode("utf-8"))
    return path


def test_rank_writes_the_ranking_table_of_its_arguments_and_reports_the_counts(
        tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """rank writes run_storm_ranking's bytes for its threshold, duration, and buffer and reports the row counts."""
    stats = _write_stats_table(tmp_path / "storm-stats.csv")
    out, report = tmp_path / "out" / "ranked-storms.csv", tmp_path / "rank.json"
    assert main(["rank", "--stats", str(stats), "--out", str(out), "--threshold", "1.2", "--duration", "48",
                 "--buffer", "12", "--report", str(report)]) == 0
    expected = run_storm_ranking(stats, tmp_path / "expected.csv", **RANK_KEYWORDS)
    written = out.read_bytes()
    assert written == expected.output.read_bytes() and written.endswith(b"\r\n")
    for default in RANK_DEFAULTS:
        other = run_storm_ranking(stats, tmp_path / "other.csv", **{**RANK_KEYWORDS, **default})
        assert other.output.read_bytes() != written, f"the ranking does not depend on {default}"
    assert capsys.readouterr().out.splitlines()[0] == (
        f"Wrote {out}: {expected.rows_ranked:,} ranked windows from {expected.rows_at_threshold:,} of 60 rows at or "
        f"above 1.2 in.")
    document = json.loads(report.read_text(encoding="utf-8"))
    result = document["result"]
    assert document["command"] == "rank" and "numpy" in document["environment"]
    assert (result["output"], result["rows_read"]) == (str(out), 60)
    assert (result["rows_at_threshold"], result["rows_ranked"]) == (expected.rows_at_threshold, expected.rows_ranked)
    assert result["elapsed_seconds"] >= 0.0 and result["peak_rss_bytes"] > 0


def test_rank_without_a_duration_exits_2_and_without_its_statistics_file_exits_1(
        tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """No --duration is an argument error with status 2; a missing statistics file prints one line and exits 1."""
    stats = _write_stats_table(tmp_path / "storm-stats.csv")
    out, report = tmp_path / "ranked-storms.csv", tmp_path / "rank.json"
    with pytest.raises(SystemExit) as caught:
        main(["rank", "--stats", str(stats), "--out", str(out), "--report", str(report)])
    assert caught.value.code == 2
    assert "--duration" in capsys.readouterr().err
    assert main(["rank", "--stats", str(tmp_path / "missing.csv"), "--out", str(out), "--duration", "48",
                 "--report", str(report)]) == 1
    captured = capsys.readouterr()
    assert captured.err.startswith("stochastics gridded rank: FileNotFoundError: ") and "missing.csv" in captured.err
    assert captured.err.count("\n") == 1 and captured.out == ""
    assert not out.exists() and not report.exists()


def _stats_geometry() -> ScanGeometry:
    """Return a 30 by 40 domain grid over the statistics store with a corner block and a hole, and a 5 by 6 kernel."""
    valid = np.ones((ROWS, COLUMNS), dtype=bool)
    valid[0:6, 0:8] = False
    valid[14:17, 18:21] = False
    height, width = KERNEL.shape
    full = np.array([[bool(np.all(valid[row : row + height, column : column + width][KERNEL]))
                      for column in range(COLUMNS - width + 1)] for row in range(ROWS - height + 1)], dtype=bool)
    lattice = np.zeros(full.shape, dtype=bool)
    lattice[::4, ::4] = True
    latitude = STATS_LATITUDES[LAT_INDEX0 : LAT_INDEX0 + ROWS]
    longitude = STATS_LONGITUDES[LON_INDEX0 : LON_INDEX0 + COLUMNS]
    grid = GeometryGrid(lat_index0=LAT_INDEX0, lon_index0=LON_INDEX0, rows=ROWS, columns=COLUMNS,
                        lat_first=float(latitude[0]), lon_first=float(longitude[0]),
                        resolution_x=(float(longitude[-1]) - float(longitude[0])) / (COLUMNS - 1),
                        resolution_y=(float(latitude[-1]) - float(latitude[0])) / (ROWS - 1))
    return ScanGeometry(grid=grid, domain=SourceFile("domain.geojson", "0" * 64),
                        watershed=SourceFile("watershed.geojson", "1" * 64),
                        probe=GeometryProbe(1980, "1980-05-01T00:00:00", "1980-05-04T00:00:00", 73), valid_cells=valid,
                        binary=BinaryKernel(KERNEL, HOME[0], HOME[1], full, full & lattice),
                        fraction=FractionKernel(KERNEL.astype(np.float64), HOME[0], HOME[1], float(KERNEL.sum()), full),
                        watershed_centroid=(-121.3, 46.1))


def _stats_cache(root: Path, synthetic_store: Store, synthetic_cache: Put, missing: tuple[str, ...] = ()) -> ChunkCache:
    """Return a cache holding 60 hourly stamps of the 1980 store from 1980-12-29T00, leaving ``missing`` keys uncached.

    Cells the geometry marks invalid are missing in every stamp, and every cell is missing from 1980-12-30T13 through
    T18, so the 6-hour window starting 1980-12-30T12 has no valid placement.
    """
    counts = np.random.default_rng(20260914).integers(0, 300, size=(60, STATS_LATITUDES.size, STATS_LONGITUDES.size))
    counts = counts.astype(np.int16)
    counts[:, LAT_INDEX0 : LAT_INDEX0 + 6, LON_INDEX0 : LON_INDEX0 + 8] = FILL_VALUE
    counts[:, LAT_INDEX0 + 14 : LAT_INDEX0 + 17, LON_INDEX0 + 18 : LON_INDEX0 + 21] = FILL_VALUE
    counts[37:43] = FILL_VALUE
    cache = ChunkCache(root)
    objects = synthetic_store(1980, STATS_FIRST_STAMP, counts, STATS_LATITUDES, STATS_LONGITUDES, chunks=STATS_CHUNKS)
    cache.write_snapshot({1980: synthetic_cache(cache, 1980, objects, missing=missing)})
    return cache


def _stats_arguments(geometry: Path, cache: ChunkCache, out: Path, *extra: str) -> list[str]:
    """Return stats arguments for 6-hour windows every 6 hours through 1980-12-31T00 on two workers."""
    return ["stats", "--geometry", str(geometry), "--first-start", STATS_FIRST, "--last-start", STATS_LAST,
            "--duration", "6", "--check-every", "6", "--workers", "2", "--cache-dir", str(cache.root),
            "--out", str(out), *extra]


def test_stats_writes_the_statistics_table_and_reports_the_run(tmp_path: Path, synthetic_store: Store,
                                                               synthetic_cache: Put,
                                                               capsys: pytest.CaptureFixture[str]) -> None:
    """stats writes run_storm_stats's CRLF table for the same arguments and reports the run with the GDAL stack."""
    _require_stormhub_mirror()
    from stochastics.gridded.mirror.stats import run_storm_stats  # needs the geo extra

    geometry = write_geometry(tmp_path / "basin.geometry", _stats_geometry())
    cache = _stats_cache(tmp_path / "cache", synthetic_store, synthetic_cache)
    out, report = tmp_path / "out" / "storm-stats.csv", tmp_path / "stats.json"
    assert main(_stats_arguments(geometry, cache, out, "--report", str(report))) == 0
    expected = run_storm_stats(geometry, cache.root, STATS_FIRST, STATS_LAST, tmp_path / "expected.csv", duration_h=6,
                               check_every_h=6, workers=2)
    assert (expected.rows, expected.windows, expected.omitted) == (8, 9, ("1980-12-30T12",))
    written = out.read_bytes()
    assert written == expected.output.read_bytes()
    assert written.endswith(b"\r\n") and written.count(b"\r\n") == written.count(b"\n") == expected.rows + 1
    lines = capsys.readouterr().out.splitlines()
    flags = out.parent / "storm-stats.stats-flags.csv"
    assert lines[0].startswith("Computed 1980: 1 of 1 years complete")
    assert lines[1] == f"Wrote {out}: 8 rows for 9 candidate windows; 1 windows without a valid placement."
    assert lines[3] == f"Inputs fingerprint: {expected.inputs_fingerprint}."
    assert lines[4] == f"Checkpoints in {expected.work_dir}: 1 years computed, 0 reused."
    assert lines[5] == f"Hourly values of at least 10 in: 0 in 0 stamps; wrote {flags}."
    document = json.loads(report.read_text(encoding="utf-8"))
    result = document["result"]
    assert document["command"] == "stats" and {"gdal", "numpy"} <= set(document["environment"])
    run_fields = ("output", "elapsed_seconds", "peak_rss_bytes", "years_computed", "years_reused", "flags_output")
    assert {name: value for name, value in result.items() if name not in run_fields} == {
        name: str(value) if isinstance(value, Path) else list(value) if isinstance(value, tuple) else value
        for name, value in dataclasses.asdict(expected).items() if name not in run_fields}
    assert (result["rows"], result["workers"], result["output"]) == (8, 2, str(out))
    assert (result["years_computed"], result["years_reused"], expected.years_reused) == ([1980], [], (1980,))
    assert result["work_dir"] == str(cache.root / "work" / expected.stats_id)
    assert result["flags_output"] == str(flags) and flags.read_bytes() == expected.flags_output.read_bytes()


def test_stats_interrupted_exits_1_with_one_line_and_a_rerun_resumes(tmp_path: Path, synthetic_store: Store,
                                                                     synthetic_cache: Put,
                                                                     capsys: pytest.CaptureFixture[str],
                                                                     monkeypatch: pytest.MonkeyPatch) -> None:
    """Ctrl+C prints one line naming the kept years and exits 1; reruns compute, then reuse, the year with equal files."""
    _require_stormhub_mirror()
    import stochastics.gridded.mirror.stats as stats_module  # needs the geo extra
    from stochastics.gridded.quality import STATS_FLAGS_HEADER

    geometry = write_geometry(tmp_path / "basin.geometry", _stats_geometry())
    cache = _stats_cache(tmp_path / "cache", synthetic_store, synthetic_cache)
    out, flags, work_root = tmp_path / "out" / "storm-stats.csv", tmp_path / "flags" / "flags.csv", tmp_path / "work"
    report = tmp_path / "stats.json"
    arguments = _stats_arguments(geometry, cache, out, "--work-root", str(work_root), "--flag-threshold", "1.1",
                                 "--flags-out", str(flags), "--report", str(report))

    def interrupt(*positional: object, **keywords: object) -> None:
        raise KeyboardInterrupt

    with monkeypatch.context() as patch:
        patch.setattr(stats_module, "_year_windows", interrupt)
        assert main(arguments) == 1
    interrupted = capsys.readouterr()
    assert interrupted.out == "" and not out.parent.exists() and not flags.parent.exists() and not report.exists()

    assert main(arguments) == 0
    first_lines = capsys.readouterr().out.splitlines()
    result = json.loads(report.read_text(encoding="utf-8"))["result"]
    work_dir = work_root / result["stats_id"]
    assert interrupted.err == (f"stochastics gridded stats: StormStatsCancelledError: Interrupted; 0 of 1 calendar "
                               f"years are complete in {work_dir}; rerunning with the same arguments computes only the "
                               "others.\n")
    assert first_lines[4] == f"Checkpoints in {work_dir}: 1 years computed, 0 reused."
    assert (result["years_computed"], result["years_reused"], result["work_dir"]) == ([1980], [], str(work_dir))
    assert result["flagged_stamps"] > 0 and result["flagged_values"] >= result["flagged_stamps"]
    assert first_lines[5].startswith(f"Hourly values of at least 1.1 in: {result['flagged_values']:,} in "
                                     f"{result['flagged_stamps']:,} stamps, the largest ")
    table, report_bytes = out.read_bytes(), flags.read_bytes()
    text = report_bytes.decode("utf-8").split("\n")
    assert text[0] == "# check_every_h: 6" and text[13] == ",".join(STATS_FLAGS_HEADER)
    assert len(text) == 14 + result["flagged_stamps"] + 1 and text[-1] == ""

    assert main(arguments) == 0
    assert capsys.readouterr().out.splitlines()[3] == f"Checkpoints in {work_dir}: 0 years computed, 1 reused."
    assert out.read_bytes() == table and flags.read_bytes() == report_bytes


def test_stats_warns_about_an_unwritten_report_names_kept_years_on_failure_and_refuses_bad_thresholds(
        tmp_path: Path, synthetic_store: Store, synthetic_cache: Put, capsys: pytest.CaptureFixture[str],
        monkeypatch: pytest.MonkeyPatch) -> None:
    """A report that fails after the table warns in one line and exits 0; a failed year's line carries its note."""
    _require_stormhub_mirror()
    import stochastics.gridded.mirror.stats as stats_module  # needs the geo extra

    geometry = write_geometry(tmp_path / "basin.geometry", _stats_geometry())
    cache = _stats_cache(tmp_path / "cache", synthetic_store, synthetic_cache)
    out = tmp_path / "out" / "storm-stats.csv"
    flags = out.parent / "storm-stats.stats-flags.csv"

    def damaged(*positional: object, **keywords: object) -> None:
        raise ValueError("a damaged year")

    with monkeypatch.context() as patch:
        patch.setattr(stats_module, "_year_windows", damaged)
        assert main(_stats_arguments(geometry, cache, out)) == 1
    err = capsys.readouterr().err
    assert err.startswith("stochastics gridded stats: ValueError: a damaged year 0 of 1 calendar years are complete in ")
    assert err.endswith("; rerunning with the same arguments computes only the others.\n") and err.count("\n") == 1

    def refuse(path: Path, *positional: object, **keywords: object) -> Path:
        raise PermissionError(13, "Access is denied", str(path))

    with monkeypatch.context() as patch:
        patch.setattr(stats_module, "write_stats_flags", refuse)
        assert main(_stats_arguments(geometry, cache, out)) == 0
    captured = capsys.readouterr()
    assert out.is_file() and not flags.exists()
    assert captured.out.splitlines()[5] == f"Hourly values of at least 10 in: 0 in 0 stamps; the report {flags} was not written."
    assert captured.err == (f"stochastics gridded stats: warning: the statistics table is complete, but its flag report "
                            f"{flags} could not be written (Access is denied); rerun the same stats "
                            "command to write it from the checkpoints.\n")
    assert main(_stats_arguments(geometry, cache, out)) == 0 and flags.is_file()
    assert capsys.readouterr().err == ""
    for value in ("nan", "inf", "0", "-1", "ten"):
        with pytest.raises(SystemExit) as caught:
            main(_stats_arguments(geometry, cache, tmp_path / "never" / "storm-stats.csv", "--flag-threshold", value))
        assert caught.value.code == 2
        assert "argument --flag-threshold: must be a finite positive number of inches" in capsys.readouterr().err
    assert not (tmp_path / "never").exists()


def test_stats_with_an_uncached_chunk_exits_1_and_writes_no_file(tmp_path: Path, synthetic_store: Store,
                                                                 synthetic_cache: Put,
                                                                 capsys: pytest.CaptureFixture[str]) -> None:
    """A chunk the windows read that the cache lacks fails with one line and status 1 before any file is written."""
    _require_stormhub_mirror()
    geometry = write_geometry(tmp_path / "basin.geometry", _stats_geometry())
    cache = _stats_cache(tmp_path / "cache", synthetic_store, synthetic_cache, missing=(UNCACHED_CHUNK,))
    out, report = tmp_path / "out" / "storm-stats.csv", tmp_path / "stats.json"
    assert main(_stats_arguments(geometry, cache, out, "--report", str(report))) == 1
    err = capsys.readouterr().err
    assert err.startswith("stochastics gridded stats: ValueError: 1 chunk objects that the windows read ")
    assert err.count("\n") == 1
    assert not out.parent.exists() and not report.exists()


def _write_domain(path: Path, indent: int | None = None) -> Path:
    """Write the domain polygon as a GeoJSON FeatureCollection; ``indent`` changes the bytes but not the polygon."""
    ring = [[float(MAP_LON0 + column * STEP), float(MAP_LAT0 + row * STEP)] for column, row in DOMAIN_RING]
    document = {"type": "FeatureCollection", "features": [
        {"type": "Feature", "properties": {}, "geometry": {"type": "Polygon", "coordinates": [ring]}}]}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(document, indent=indent), encoding="utf-8")
    return path


def _map_geometry(domain: SourceFile) -> ScanGeometry:
    """Return a scan geometry over the domain's grid with a two-by-two kernel whose every placement is valid."""
    mask = np.ones((2, 2), dtype=bool)
    placements = np.ones((MAP_GRID.rows - 1, MAP_GRID.columns - 1), dtype=bool)
    stride4 = np.zeros_like(placements)
    stride4[::4, ::4] = True
    return ScanGeometry(grid=MAP_GRID, domain=domain, watershed=SourceFile("watershed.geojson", "a" * 64),
                        probe=GeometryProbe(1980, "1980-05-01T00:00:00", "1980-05-04T00:00:00", 73),
                        valid_cells=np.ones(MAP_GRID.shape, dtype=bool),
                        binary=BinaryKernel(mask, 0, 0, placements, stride4),
                        fraction=FractionKernel(mask.astype(np.float64), 0, 0, 4.0, placements),
                        watershed_centroid=(-121.4, 46.1))


def _map_cache(root: Path, synthetic_store: Store, synthetic_cache: Put) -> ChunkCache:
    """Return a cache holding a one-stamp 1980 store, the probe store whose coordinates the sampling map reads."""
    cache = ChunkCache(root)
    counts = np.zeros((1, MAP_LATITUDES.size, MAP_LONGITUDES.size), dtype=np.int16)
    objects = synthetic_store(1980, "1980-05-01T01", counts, MAP_LATITUDES, MAP_LONGITUDES, chunks=(12, 16, 32))
    cache.write_snapshot({1980: synthetic_cache(cache, 1980, objects)})
    return cache


def test_sampling_map_writes_name_shg4k_beside_the_geometry_by_default(tmp_path: Path, synthetic_store: Store,
                                                                       synthetic_cache: Put,
                                                                       capsys: pytest.CaptureFixture[str]) -> None:
    """Without --out, sampling-map writes <name>.shg4k beside the geometry, equal to build_sampling_map's map."""
    _require_stormhub_mirror()
    domain = _write_domain(tmp_path / "inputs" / "domain.geojson")
    geometry = write_geometry(tmp_path / "artifacts" / "basin.geometry", _map_geometry(SourceFile.from_path(domain)))
    cache = _map_cache(tmp_path / "cache", synthetic_store, synthetic_cache)
    report = tmp_path / "map.json"
    assert main(["sampling-map", "--geometry", str(geometry), "--domain", str(domain), "--duration", "6",
                 "--cache-dir", str(cache.root), "--report", str(report)]) == 0
    target = tmp_path / "artifacts" / "basin.shg4k"
    assert sorted(path.name for path in target.parent.iterdir()) == ["basin.geometry", "basin.shg4k"]
    coordinates = read_store_coordinates(cache, 1980)
    expected = build_sampling_map(read_geometry(geometry), domain, coordinates.latitude, coordinates.longitude,
                                  band_count=6)
    written = read_sampling_map(target)
    assert written.fingerprint == expected.fingerprint and written.band_count == 6
    assert np.array_equal(written.source_index, expected.source_index)
    lines = capsys.readouterr().out.splitlines()
    assert lines[0] == f"Wrote {target} (fingerprint {expected.fingerprint})."
    document = json.loads(report.read_text(encoding="utf-8"))
    assert (document["command"], document["path"], document["fingerprint"]) == ("sampling-map", str(target),
                                                                               expected.fingerprint)
    assert (document["extent"], document["sampled_cells"]) == (list(expected.extent), expected.sampled_cells)
    assert expected.sampled_cells > 0 and document["environment"] == dict(expected.environment)
    assert {"gdal", "numpy"} <= set(document["environment"])


def test_sampling_map_refuses_a_domain_file_whose_bytes_differ(tmp_path: Path, synthetic_store: Store,
                                                               synthetic_cache: Put,
                                                               capsys: pytest.CaptureFixture[str]) -> None:
    """A domain file whose SHA-256 differs from the geometry's fails with one line and status 1 and writes no map."""
    _require_stormhub_mirror()
    domain = _write_domain(tmp_path / "domain.geojson")
    geometry = write_geometry(tmp_path / "basin.geometry", _map_geometry(SourceFile.from_path(domain)))
    cache = _map_cache(tmp_path / "cache", synthetic_store, synthetic_cache)
    reformatted = _write_domain(tmp_path / "reformatted" / "domain.geojson", indent=2)
    report = tmp_path / "map.json"
    assert main(["sampling-map", "--geometry", str(geometry), "--domain", str(reformatted), "--duration", "6",
                 "--cache-dir", str(cache.root), "--report", str(report)]) == 1
    err = capsys.readouterr().err
    assert err.startswith("stochastics gridded sampling-map: ValueError: The domain file ")
    assert SourceFile.from_path(domain).sha256 in err and err.count("\n") == 1
    assert not (tmp_path / "basin.shg4k").exists() and not report.exists()


def test_run_command_prints_to_its_stream_and_raises_failures(tmp_path: Path) -> None:
    """run_command writes the command's lines to the given stream and raises what main reports as status 1."""
    import io

    from stochastics.cli.gridded import run_command

    stats = _write_stats_table(tmp_path / "storm-stats.csv")
    out = io.StringIO()
    ranked = tmp_path / "ranked-storms.csv"
    assert run_command(["rank", "--stats", str(stats), "--out", str(ranked), "--duration", "48"], out) == 0
    assert out.getvalue().startswith(f"Wrote {ranked}: ")
    with pytest.raises(FileNotFoundError, match="missing.csv"):
        run_command(["rank", "--stats", str(tmp_path / "missing.csv"), "--out", str(tmp_path / "other.csv"),
                     "--duration", "48"], io.StringIO())
