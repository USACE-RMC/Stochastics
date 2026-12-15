"""Tests for the stochastics gridded command line: arguments, budget approval, fetches, scans, and products."""

from __future__ import annotations

import json
import re
import subprocess
import sys
import zipfile
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("zstandard")
pytest.importorskip("scipy")
pytest.importorskip("pyarrow")
pytest.importorskip("psutil")

import stochastics.cli.gridded as cli_module
from stochastics.gridded.cache import ChunkCache
from stochastics.cli.gridded import main
from stochastics.gridded.decode import DomainWindow
from stochastics.gridded.scan_geometry import (
    BinaryKernel,
    FractionKernel,
    GeometryGrid,
    GeometryProbe,
    ScanGeometry,
    SourceFile,
    write_geometry,
)
from stochastics.gridded.scan import scan_chunk_keys, uncached_objects

Store = Callable[..., dict[str, bytes]]
Put = Callable[..., dict[str, str]]

LATITUDES = 40.0 + 0.01 * np.arange(10)
LONGITUDES = -120.0 + 0.01 * np.arange(12)
FIRST_START, LAST_START, DURATION = "1980-01-01T00", "1980-01-01T10", 3
CHUNK_REQUEST = re.compile(r"/1980\.zarr/APCP_surface/[0-9]+\.[0-9]+\.[0-9]+$")
PRODUCT_NAMES = ["observed_ams_grid.csv", "transposed_max_grid.csv", "scan_crosscheck_grid.csv"]


def _geometry(path: Path) -> Path:
    """Write a small scan geometry over the first 6 rows and 8 columns of the synthetic store."""
    rows, columns = 6, 8
    placements = np.ones((rows - 1, columns - 2), dtype=bool)
    lattice = np.zeros(placements.shape, dtype=bool)
    lattice[::4, ::4] = True
    mask = np.ones((2, 3), dtype=bool)
    grid = GeometryGrid(lat_index0=0, lon_index0=0, rows=rows, columns=columns, lat_first=float(LATITUDES[0]),
                        lon_first=float(LONGITUDES[0]), resolution_x=0.01, resolution_y=0.01)
    geometry = ScanGeometry(
        grid=grid, domain=SourceFile("domain.geojson", "0" * 64), watershed=SourceFile("watershed.geojson", "1" * 64),
        probe=GeometryProbe(1980, "1980-01-01T00:00:00", "1980-01-01T02:00:00", 3),
        valid_cells=np.ones((rows, columns), dtype=bool),
        binary=BinaryKernel(mask=mask, row0=0, col0=0, valid_full=placements, valid_stride4=placements & lattice),
        fraction=FractionKernel(weights=mask.astype(np.float64), row0=0, col0=0, weight_sum=6.0, valid_full=placements),
        watershed_centroid=(-119.99, 40.005))
    return write_geometry(path, geometry)


def _counts() -> np.ndarray:
    """Return the seeded counts of the synthetic 1980 store: 30 hourly stamps over 10 by 12 cells."""
    return np.random.default_rng(20260913).integers(0, 50, size=(30, len(LATITUDES), len(LONGITUDES))).astype(np.int16)


@pytest.fixture
def served(bucket_server, synthetic_store):
    """Serve one synthetic 1980 store of 30 hourly stamps from the local bucket."""
    bucket, url = bucket_server
    bucket.put_store(1980, synthetic_store(1980, "1980-01-01T00", _counts(), LATITUDES, LONGITUDES))
    return bucket, url


def _fetch_arguments(tmp_path: Path, url: str, *extra: str) -> list[str]:
    """Return fetch command arguments for the small geometry and a scan of 11 window starts."""
    geometry = tmp_path / "grid.geometry"
    if not geometry.exists():
        _geometry(geometry)
    return ["fetch", "--geometry", str(geometry), "--first-start", FIRST_START, "--last-start", LAST_START,
            "--duration", str(DURATION), "--cache-dir", str(tmp_path / "cache"), "--base-url", url, *extra]


def _chunk_requests(bucket) -> int:
    """Count requests for precipitation chunks."""
    return sum(1 for path in bucket.requests if CHUNK_REQUEST.search(path))


def test_budget_only_prints_the_report_and_fetches_no_chunk(tmp_path: Path, served, capsys) -> None:
    """--budget-only prints the budget and writes the report without requesting any precipitation chunk."""
    bucket, url = served
    report = tmp_path / "report.json"
    assert main(_fetch_arguments(tmp_path, url, "--budget-only", "--report", str(report))) == 0
    assert "Objects to fetch: 8" in capsys.readouterr().out
    assert _chunk_requests(bucket) == 0
    document = json.loads(report.read_text(encoding="utf-8"))
    assert document["command"] == "fetch" and document["fetch"] is None
    assert document["budget"]["stores"] == [1980] and document["budget"]["objects_to_fetch"] == 8


def test_an_unconfirmed_fetch_exits_2_and_fetches_nothing(tmp_path: Path, served, capsys) -> None:
    """Without --yes or --budget-only the command prints the budget, fetches nothing, and writes no report."""
    bucket, url = served
    report = tmp_path / "report.json"
    assert main(_fetch_arguments(tmp_path, url, "--report", str(report))) == 2
    assert "rerun with --yes" in capsys.readouterr().out
    assert _chunk_requests(bucket) == 0 and not report.exists()


def test_a_confirmed_fetch_caches_every_chunk_the_scan_reads(tmp_path: Path, served, capsys) -> None:
    """--yes fetches the 8 chunks the windows read; a second budget has nothing left to fetch."""
    bucket, url = served
    report = tmp_path / "report.json"
    assert main(_fetch_arguments(tmp_path, url, "--yes", "--report", str(report))) == 0
    assert "Fetch complete: 8 objects fetched" in capsys.readouterr().out
    assert json.loads(report.read_text(encoding="utf-8"))["fetch"]["fetched"] == 8
    cache = ChunkCache(tmp_path / "cache")
    keys = scan_chunk_keys(cache, DomainWindow(0, 6, 0, 8), FIRST_START, LAST_START, DURATION)
    assert uncached_objects(cache, keys) == 0
    assert main(_fetch_arguments(tmp_path, url, "--budget-only")) == 0
    assert "Objects to fetch: 0" in capsys.readouterr().out
    assert _chunk_requests(bucket) == 8


def test_budget_only_and_yes_cannot_be_combined(tmp_path: Path, served) -> None:
    """The two confirmation flags are mutually exclusive argument errors."""
    _, url = served
    with pytest.raises(SystemExit) as caught:
        main(_fetch_arguments(tmp_path, url, "--budget-only", "--yes"))
    assert caught.value.code == 2


def test_a_failing_command_prints_one_line_and_exits_1(tmp_path: Path, capsys) -> None:
    """A missing geometry fails with status 1 and a one-line message naming the command."""
    arguments = ["fetch", "--geometry", str(tmp_path / "missing.geometry"), "--first-start", FIRST_START,
                 "--last-start", LAST_START, "--duration", "3", "--cache-dir", str(tmp_path / "cache"), "--budget-only"]
    assert main(arguments) == 1
    assert capsys.readouterr().err.startswith("stochastics gridded fetch: ")


def _cached(tmp_path: Path, synthetic_store: Store, synthetic_cache: Put) -> None:
    """Cache and snapshot the synthetic 1980 store under ``tmp_path / "cache"`` without the network."""
    cache = ChunkCache(tmp_path / "cache")
    objects = synthetic_store(1980, "1980-01-01T00", _counts(), LATITUDES, LONGITUDES)
    cache.write_snapshot({1980: synthetic_cache(cache, 1980, objects)})


def _scan_arguments(tmp_path: Path, *extra: str) -> list[str]:
    """Return scan command arguments for the small geometry over the cached store with one year worker."""
    geometry = tmp_path / "grid.geometry"
    if not geometry.exists():
        _geometry(geometry)
    return ["scan", "--geometry", str(geometry), "--first-start", FIRST_START, "--last-start", LAST_START,
            "--duration", str(DURATION), "--cache-dir", str(tmp_path / "cache"), "--work-root", str(tmp_path / "work"),
            "--year-workers", "1", *extra]


def test_scan_writes_the_candidate_table_and_a_rerun_reuses_the_year(tmp_path: Path, synthetic_store: Store,
                                                                     synthetic_cache: Put, capsys) -> None:
    """scan prints its workers, years, and files and writes its report; a rerun reuses the year and keeps the bytes."""
    _cached(tmp_path, synthetic_store, synthetic_cache)
    report = tmp_path / "scan.json"
    assert main(_scan_arguments(tmp_path, "--report", str(report))) == 0
    out = capsys.readouterr().out
    assert "Year workers: 1;" in out and "Scanned 1980: 1 of 1 years complete" in out
    assert "Years computed: 1; years reused: 0." in out
    document = json.loads(report.read_text(encoding="utf-8"))
    result = document["result"]
    assert document["command"] == "scan" and document["memory_estimate_bytes"] > 0
    assert {"numpy", "scipy"} <= set(document["environment"])
    assert (result["years_computed"], result["years_reused"], result["year_workers"]) == ([1980], [], 1)
    assert result["fft_direct_gate"] <= 1e-10 and result["home_identity_gate"] <= 1e-8
    parquet, csv = Path(result["candidates_parquet"]), Path(result["candidates_csv"])
    assert parquet == Path(result["work_dir"]) / "grid.3h.candidates.parquet"
    written = parquet.read_bytes(), csv.read_bytes()
    assert main(_scan_arguments(tmp_path)) == 0
    assert "Years computed: 0; years reused: 1." in capsys.readouterr().out
    assert (parquet.read_bytes(), csv.read_bytes()) == written


def test_products_writes_the_scan_products_and_compares_them_with_references(tmp_path: Path, synthetic_store: Store,
                                                                             synthetic_cache: Put, capsys) -> None:
    """products writes three files; with references it exits 0 when all are identical and 1 otherwise."""
    _cached(tmp_path, synthetic_store, synthetic_cache)
    scan_report = tmp_path / "scan.json"
    assert main(_scan_arguments(tmp_path, "--report", str(scan_report))) == 0
    result = json.loads(scan_report.read_text(encoding="utf-8"))["result"]
    out_dir = tmp_path / "products"
    common = ["products", "--geometry", str(tmp_path / "grid.geometry"), "--candidates", result["candidates_parquet"],
              "--work-dir", result["work_dir"], "--slug", "grid", "--generator", "tests/forcing/test_cli.py",
              "--cache-dir", str(tmp_path / "cache"), "--out", str(out_dir)]
    capsys.readouterr()
    assert main(common) == 0
    assert capsys.readouterr().out.splitlines() == [f"written: {out_dir / name}" for name in PRODUCT_NAMES]
    references = tmp_path / "references"
    references.mkdir()
    for name in PRODUCT_NAMES:
        (references / name).write_bytes((out_dir / name).read_bytes())
    report = tmp_path / "products.json"
    assert main([*common, "--reference-dir", str(references), "--report", str(report)]) == 0
    lines = capsys.readouterr().out.splitlines()
    assert lines == ([f"reproduced: {out_dir / name}" for name in PRODUCT_NAMES]
                     + [f"{name}: identical to the reference file" for name in PRODUCT_NAMES])
    document = json.loads(report.read_text(encoding="utf-8"))
    assert document["command"] == "products" and [item["status"] for item in document["files"]] == ["reproduced"] * 3
    assert [item["identical"] for item in document["comparisons"]] == [True, True, True]
    (references / PRODUCT_NAMES[1]).write_bytes(b"a different reference\n")
    (references / PRODUCT_NAMES[2]).unlink()
    assert main([*common, "--reference-dir", str(references), "--report", str(report)]) == 1
    lines = capsys.readouterr().out.splitlines()[3:]
    assert lines[0] == f"{PRODUCT_NAMES[0]}: identical to the reference file"
    assert lines[1].startswith(f"{PRODUCT_NAMES[1]}: differs from the reference file at ")
    assert lines[2] == f"{PRODUCT_NAMES[2]}: no reference file"
    assert [item["identical"] for item in json.loads(report.read_text(encoding="utf-8"))["comparisons"]] == [
        True, False, False]
    (out_dir / PRODUCT_NAMES[0]).write_bytes(b"changed\n")
    assert main(common) == 1
    assert capsys.readouterr().err.startswith("stochastics gridded products: ProductIdentityError: ")


def test_scan_and_products_failures_print_one_line_and_exit_1(tmp_path: Path, capsys) -> None:
    """A scan over an empty cache and a reference ceiling without its detail each fail with one line and status 1."""
    assert main(_scan_arguments(tmp_path)) == 1
    assert capsys.readouterr().err.startswith("stochastics gridded scan: ")
    arguments = ["products", "--geometry", str(tmp_path / "grid.geometry"), "--candidates", str(tmp_path / "a.parquet"),
                 "--work-dir", str(tmp_path / "work"), "--slug", "grid", "--generator", "g", "--reference-c-geom", "15.8"]
    assert main(arguments) == 1
    assert capsys.readouterr().err == ("stochastics gridded products: ValueError: --reference-c-geom and "
                                       "--reference-c-geom-detail must be given together.\n")


def test_a_corrupt_cached_chunk_fails_the_scan_with_one_line(tmp_path: Path, synthetic_store: Store,
                                                              synthetic_cache: Put, capsys) -> None:
    """A cached chunk whose bytes are not a zstd frame ends the scan with a one-line ZstdError and status 1."""
    _cached(tmp_path, synthetic_store, synthetic_cache)
    chunk = ChunkCache(tmp_path / "cache").object_path(1980, "APCP_surface/0.0.0")
    chunk.write_bytes(bytes(len(chunk.read_bytes())))
    assert main(_scan_arguments(tmp_path)) == 1
    err = capsys.readouterr().err
    assert err.startswith("stochastics gridded scan: ZstdError: ") and err.count("\n") == 1


@pytest.mark.parametrize(("error", "line"), [
    (zipfile.BadZipFile("File is not a zip file"), "BadZipFile: File is not a zip file"),
    (MemoryError(), "MemoryError"),
])
def test_archive_and_memory_errors_print_one_line_and_exit_1(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys,
                                                             error: Exception, line: str) -> None:
    """A damaged ZIP archive or exhausted memory ends a command with one line naming the error, not a traceback."""

    def fail(path: object) -> None:
        raise error

    monkeypatch.setattr(cli_module, "read_geometry", fail)
    assert main(_scan_arguments(tmp_path)) == 1
    assert capsys.readouterr().err == f"stochastics gridded scan: {line}\n"


def test_a_numpy_allocation_failure_is_reported_as_memory_error(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                                capsys) -> None:
    """NumPy's allocation error is named by its public class, MemoryError, and keeps NumPy's message."""

    def allocate(path: object) -> np.ndarray:
        return np.empty(1 << 50, dtype=np.uint8)

    monkeypatch.setattr(cli_module, "read_geometry", allocate)
    assert main(_scan_arguments(tmp_path)) == 1
    err = capsys.readouterr().err
    assert err.startswith("stochastics gridded scan: MemoryError: Unable to allocate ") and err.count("\n") == 1


def test_python_m_runs_the_command_line() -> None:
    """python -m stochastics.gridded, the alias of stochastics gridded, lists every command in its help."""
    completed = subprocess.run([sys.executable, "-m", "stochastics.gridded", "--help"], capture_output=True,
                               text=True, check=False)
    assert completed.returncode == 0
    assert completed.stdout.startswith("usage: stochastics gridded ")
    assert all(command in completed.stdout for command in ("geometry", "fetch", "scan", "products"))
