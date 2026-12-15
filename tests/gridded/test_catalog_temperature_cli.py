"""The ``catalog-temperature`` command: a version 2.0 copy of a catalog with its storms' daily-mean temperature."""

from __future__ import annotations

import csv
import io
import json
from collections.abc import Callable
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pytest

pytest.importorskip("zstandard")

from stochastics.gridded.assemble import StormBlock  # noqa: E402
from stochastics.geometry import Grid  # noqa: E402
from stochastics.gridded.cache import ChunkCache  # noqa: E402
from stochastics.gridded.conventions import FILL_VALUE  # noqa: E402
from stochastics.gridded.mirror.extract import read_sampling_map  # noqa: E402
from stochastics.gridded.temperature import DailyTemperatureExtractor  # noqa: E402
from stochastics.catalog.blob import (  # noqa: E402
    BlobIntegrityError,
    BlobProvenance,
    BlobStream,
    check_precipitation_identical,
    read_blob_header,
    verify_blob,
    write_blob,
    write_blob_stream,
)
from stochastics.catalog.temperature import CatalogTemperature  # noqa: E402
from stochastics.cli.gridded import main, run_command  # noqa: E402

pytestmark = pytest.mark.filterwarnings("ignore:Use `@` matmul instead of `\\*` mul operator:PendingDeprecationWarning")

FIXTURES = Path(__file__).resolve().parent / "fixtures" / "temperature"
MAP = FIXTURES / "test-domain.shg4k"
YEAR = 2015
STAMPS = 106

Store = Callable[..., dict[str, bytes]]
Put = Callable[..., dict[str, str]]


@pytest.fixture
def cache_dir(tmp_path: Path, synthetic_store: Store, synthetic_cache: Put) -> Path:
    """Return a cache root holding one synthetic store of hourly temperature over the fixture domain."""
    with np.load(FIXTURES / "inputs.npz") as archive:
        latitude, longitude = archive["latitude"], archive["longitude"]
    t, y, x = np.meshgrid(np.arange(STAMPS), np.arange(latitude.size), np.arange(longitude.size), indexing="ij")
    counts = (2700 + (t * 11 + y + x * 2) % 300).astype(np.int16)
    counts[50, 3, 4] = FILL_VALUE
    objects = synthetic_store(YEAR, "2015-12-31T00", np.zeros_like(counts), latitude, longitude, chunks=(12, 16, 32),
                              temperature_counts=counts)
    cache = ChunkCache(tmp_path / "cache")
    cache.write_snapshot({YEAR: synthetic_cache(cache, YEAR, objects)})
    return tmp_path / "cache"


def _source(path: Path) -> Any:
    """Write a two-storm 1.2 blob on the sampling map's 9 x 9 footprint."""
    grid = Grid(0.0, 0.0, 4000.0, 4000.0, rows=9, columns=9, crs="EPSG:5070")
    rng = np.random.default_rng(7)
    storms = [StormBlock(datetime(2015, 12, 31, 20), rng.random((6, 9, 9)).astype(np.float32), 0, 0, 4, 4, 1.25),
              StormBlock(datetime(2016, 1, 2, 3), rng.random((6, 9, 9)).astype(np.float32), 0, 0, 4, 5, 2.5)]
    return write_blob(path, grid, storms, 10.0, provenance=BlobProvenance(selection="two synthetic storms"),
                      duration_hours=6.0, data_valid=np.ones((9, 9), dtype=bool))


def test_the_command_writes_a_temperature_blob_with_identical_precipitation(tmp_path: Path, cache_dir: Path) -> None:
    """The copy is 2.0, keeps the fingerprint and every precipitation byte, and holds the extractor's daily means."""
    # Arrange
    source = tmp_path / "source.catalog"
    _source(source)
    target = tmp_path / "out" / "warm.catalog"
    report = tmp_path / "report.json"
    out = io.StringIO()
    # Act
    status = run_command(["catalog-temperature", "--blob", str(source), "--sampling-map", str(MAP), "--cache-dir",
                          str(cache_dir), "--out", str(target), "--days", "4", "--antecedent-hours", "1",
                          "--workers", "2", "--report", str(report)], out)
    # Assert
    assert status == 0
    header = verify_blob(target)
    assert header.version == "2.0" and header.content_fingerprint == read_blob_header(source).content_fingerprint
    assert check_precipitation_identical(source, target) > 0
    assert [entry.days for entry in header.temperature.storms] == [4, 2]  # the second ends with the archive
    extractor = DailyTemperatureExtractor(ChunkCache(cache_dir), read_sampling_map(MAP), days=4, antecedent_hours=1)
    temperature = CatalogTemperature.from_blob(target)
    for index, date in enumerate(["2015-12-31T20", "2016-01-02T03"]):
        expected = extractor.extract(date).kelvin
        assert np.array_equal(temperature.block(index).view(np.uint32), expected.view(np.uint32))
    document = json.loads(report.read_text(encoding="utf-8"))["result"]
    assert document["storms_shortened"] == 1 and document["temperature_fingerprint"] == header.temperature.fingerprint
    with (target.parent / "timings.csv").open(encoding="utf-8") as handle:
        stages = [row["stage"] for row in csv.DictReader(handle)]
    assert stages == ["temperature-plan", "temperature-extract", "catalog-write", "precipitation-gate",
                      "catalog-temperature-total"]
    assert "unchanged" in out.getvalue()


def test_a_co_catalog_streamed_in_one_pass_carries_the_command_s_temperature(tmp_path: Path, cache_dir: Path) -> None:
    """``DailyTemperatureExtractor.stream`` feeds ``write_blob_stream`` a compressed co-catalog in one pass.

    Its temperature blocks, temperature fingerprint and inputs fingerprint are the command's, which extracts every
    block first and adds them to a float32 copy; the layout's inputs are planned before any block is extracted.
    """
    # Arrange
    source = tmp_path / "source.catalog"
    _source(source)
    reference = tmp_path / "warm.catalog"
    assert run_command(["catalog-temperature", "--blob", str(source), "--sampling-map", str(MAP), "--cache-dir",
                        str(cache_dir), "--out", str(reference), "--days", "4", "--antecedent-hours", "1"],
                       io.StringIO()) == 0
    stream = BlobStream(source)
    header = stream.header
    extractor = DailyTemperatureExtractor(ChunkCache(cache_dir), read_sampling_map(MAP), days=4, antecedent_hours=1,
                                          workers=2)
    # Act
    with extractor:
        layout, warm = extractor.stream([storm.storm_date for storm in header.storms])
        written = write_blob_stream(tmp_path / "co.catalog", header.grid, header.storms,
                                    (block.copy() for _, block in stream.blocks()), header.record_years,
                                    provenance=BlobProvenance(selection="two synthetic storms"), duration_hours=6.0,
                                    data_valid=stream.data_valid, codec="zstd-f32", temperature=layout,
                                    temperature_blocks=warm)
    # Assert
    expected = read_blob_header(reference)
    assert written.version == "3.0" and written.content_fingerprint == expected.content_fingerprint
    assert written.temperature.fingerprint == expected.temperature.fingerprint
    assert written.temperature.inputs_fingerprint == expected.temperature.inputs_fingerprint is not None
    co, warm_reference = CatalogTemperature.from_blob(tmp_path / "co.catalog"), CatalogTemperature.from_blob(reference)
    for index in range(len(header.storms)):
        assert co.block(index).tobytes() == warm_reference.block(index).tobytes()


def test_the_gate_detects_a_changed_precipitation_byte(tmp_path: Path) -> None:
    """check_precipitation_identical names the storm whose bytes differ."""
    # Arrange
    _source(tmp_path / "a.catalog")
    data = bytearray((tmp_path / "a.catalog").read_bytes())
    header = read_blob_header(tmp_path / "a.catalog")
    data[header.payload_offset + header.storms[1].block_offset] ^= 0x10
    (tmp_path / "b.catalog").write_bytes(bytes(data))
    # Act and Assert
    with pytest.raises(BlobIntegrityError, match="storm 1"):
        check_precipitation_identical(tmp_path / "a.catalog", tmp_path / "b.catalog")


def test_uncached_temperature_chunks_and_misfit_footprints_are_refused(tmp_path: Path, cache_dir: Path,
                                                                        synthetic_store: Store,
                                                                        synthetic_cache: Put) -> None:
    """The command checks the chunk plan and the footprints before it extracts anything."""
    # Arrange
    source = tmp_path / "source.catalog"
    _source(source)
    grid = Grid(0.0, 0.0, 4000.0, 4000.0, rows=9, columns=9, crs="EPSG:5070")
    small = tmp_path / "small.catalog"
    write_blob(small, grid, [StormBlock(datetime(2015, 12, 31, 20), np.ones((6, 2, 2), np.float32), 0, 0, 0, 0, 1.0)],
               10.0, provenance=BlobProvenance(selection="one small storm"), duration_hours=6.0)
    arguments = ["--sampling-map", str(MAP), "--cache-dir", str(cache_dir), "--days", "3"]
    # Act and Assert
    assert main(["catalog-temperature", "--blob", str(small), "--out", str(tmp_path / "x.catalog"), *arguments]) == 1
    empty = tmp_path / "empty-cache"
    with np.load(FIXTURES / "inputs.npz") as archive:
        objects = synthetic_store(YEAR, "2015-12-31T00", np.zeros((STAMPS, 40, 50), np.int16), archive["latitude"],
                                  archive["longitude"], chunks=(12, 16, 32),
                                  temperature_counts=np.zeros((STAMPS, 40, 50), np.int16))
    missing = tuple(key for key in objects if key.startswith("TMP_2maboveground/") and not key.endswith((".zarray",
                                                                                                         ".zattrs")))
    store = ChunkCache(empty)
    store.write_snapshot({YEAR: synthetic_cache(store, YEAR, objects, missing=missing)})
    with pytest.raises(ValueError, match="neither cached nor recorded absent"):
        run_command(["catalog-temperature", "--blob", str(source), "--out", str(tmp_path / "y.catalog"),
                     "--sampling-map", str(MAP), "--cache-dir", str(empty), "--days", "3"], io.StringIO())
    assert not (tmp_path / "y.catalog").exists()


def test_the_temperature_can_live_in_a_second_cache_root(tmp_path: Path, cache_dir: Path) -> None:
    """--read-cache-dir reads the chunks from a further root; nothing is written there."""
    # Arrange
    source = tmp_path / "source.catalog"
    _source(source)
    before = sorted(path.name for path in cache_dir.rglob("*"))
    # Act
    status = run_command(["catalog-temperature", "--blob", str(source), "--sampling-map", str(MAP), "--cache-dir",
                          str(tmp_path / "empty-root"), "--read-cache-dir", str(cache_dir), "--out",
                          str(tmp_path / "warm.catalog"), "--days", "4", "--antecedent-hours", "1"], io.StringIO())
    # Assert
    assert status == 0 and verify_blob(tmp_path / "warm.catalog").version == "2.0"
    assert sorted(path.name for path in cache_dir.rglob("*")) == before

