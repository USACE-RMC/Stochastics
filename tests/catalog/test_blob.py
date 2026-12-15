"""Tests for catalog blobs : layout, header checks, fingerprints, and bounded-memory helpers."""

from __future__ import annotations

import dataclasses
import json
import math
import os
import struct
from collections.abc import Callable, Iterator
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pytest

import stochastics._platform as platform_module
import stochastics.gridded._files as files_module
from stochastics.gridded._files import PARTIAL_SUFFIX, canonical_json_bytes
from stochastics.gridded.assemble import StormBlock, catalog_order
from stochastics.geometry import Grid
from stochastics.catalog.blob import (
    BLOB_CONTRACT,
    BLOB_CONTRACT_VERSION,
    BLOB_MAGIC,
    BlobIntegrityError,
    BlobProvenance,
    blob_fingerprint,
    catalog_fingerprint,
    read_blob_header,
    verify_blob,
    write_blob,
    write_blob_stream,
)

from tied_storms import TIED_STORMS, TIED_TOP

FIXTURE_FINGERPRINT = "74b611c39e4217f36e2d419b891bf8743d69c8df9bc93bb654b14749f40a08ed"
"""The pinned fingerprint of the fixture catalog."""

PROVENANCE = BlobProvenance(selection="the interop fixture catalog")


def _fixture() -> tuple[Grid, list[StormBlock]]:
    """Return the grid and storms of the interop fixture catalog, the storms out of catalog order."""
    grid = Grid(10.0, 20.0, 4.0, 4.0, rows=3, columns=4, crs="EPSG:5070")
    first = StormBlock(datetime(2015, 12, 7), (0.25 * np.arange(12, dtype=np.float32)).reshape((2, 2, 3)),
                       footprint_row=0, footprint_column=1, source_row=2, source_column=3,
                       source_basin_average_depth=15.91, exposure_years=45.915)
    second = StormBlock(datetime(2016, 1, 2), np.array([[[1.5, 2.5]]], dtype=np.float32), footprint_row=1,
                        footprint_column=0, source_row=0, source_column=0, source_basin_average_depth=3.5)
    return grid, [second, first]


def _write_fixture(path: Path, **options: Any) -> Any:
    """Write the fixture catalog to ``path`` and return the header."""
    grid, storms = _fixture()
    return write_blob(path, grid, storms, 45.915, provenance=PROVENANCE, time_separation_hours=24.0, **options)


def _assert_unique_partial_path(destination: Path, temporary: Path) -> None:
    """A blob writer owns a distinct partial sibling of its destination."""
    assert temporary.parent == destination.parent
    assert temporary.name.startswith(f"{destination.name}.")
    assert temporary.name.endswith(PARTIAL_SUFFIX)
    assert temporary.name[len(destination.name) + 1:-len(PARTIAL_SUFFIX)]


def _split(path: Path) -> tuple[bytes, int, dict[str, Any], bytes]:
    """Return a blob's magic, header length, header object, and payload."""
    data = path.read_bytes()
    length = struct.unpack_from("<I", data, 8)[0]
    payload_offset = 16 + -(-length // 8) * 8
    return data[:8], length, json.loads(data[16:16 + length]), data[payload_offset:]


def _repack(path: Path, change: Callable[[dict[str, Any]], None] | None = None, *, magic: bytes = BLOB_MAGIC,
            text: bytes | None = None) -> None:
    """Rewrite a blob with a changed header object, keeping its payload."""
    _, _, document, payload = _split(path)
    if change is not None:
        change(document)
    header = text if text is not None else json.dumps(document, sort_keys=True, separators=(",", ":")).encode()
    path.write_bytes(magic + struct.pack("<II", len(header), 0) + header + b" " * (-len(header) % 8) + payload)


def test_fingerprint_of_blocks_in_memory_matches_the_pin() -> None:
    """The canonical stream hashed in Python reproduces the pinned fixture fingerprint."""
    grid, storms = _fixture()
    assert catalog_fingerprint(grid, storms, 45.915, time_separation_hours=24.0) == FIXTURE_FINGERPRINT


def test_fingerprint_hashes_float64_depths_as_rounded_float32() -> None:
    """Float64 depths are hashed as the float32 values a catalog stores."""
    grid, storms = _fixture()
    widened = [StormBlock(storm.storm_date, np.nextafter(storm.block.astype(np.float64), np.inf), storm.footprint_row,
                          storm.footprint_column, storm.source_row, storm.source_column,
                          storm.source_basin_average_depth, storm.exposure_years) for storm in storms]
    assert catalog_fingerprint(grid, widened, 45.915, time_separation_hours=24.0) == FIXTURE_FINGERPRINT


def test_blob_layout_matches_the_contract(tmp_path: Path) -> None:
    """Magic, header length, reserved bytes, space padding, and contiguous little-endian blocks in catalog order."""
    path = tmp_path / "fixture.blob"
    header = _write_fixture(path)
    data = path.read_bytes()
    assert data[:8] == BLOB_MAGIC == b"STORMCAT"
    length, reserved = struct.unpack_from("<II", data, 8)
    assert reserved == 0
    assert header.payload_offset == 16 + math.ceil(length / 8) * 8 and header.payload_offset % 8 == 0
    assert set(data[16 + length:header.payload_offset]) <= {0x20}
    text = data[16:16 + length]
    document = json.loads(text)
    assert canonical_json_bytes(document) == text
    assert document["contract"] == BLOB_CONTRACT and document["version"] == BLOB_CONTRACT_VERSION
    assert document["content_fingerprint"] == header.content_fingerprint == FIXTURE_FINGERPRINT
    assert [storm["storm_date"] for storm in document["storms"]] == ["2015-12-07T00:00:00", "2016-01-02T00:00:00"]
    assert [storm["block_offset"] for storm in document["storms"]] == [0, 48]
    assert document["storms"][1]["exposure_years"] == 45.915
    assert document["arrival_rate"] == {"value": 2 / 45.915, "source": "record_count"}
    assert document["nominal_occurrence"] is None and document["data_valid"] is None
    assert document["provenance"] == {"decode": "store-declared", "generator": "stochastics.forcing.blob",
                                      "generator_version": PROVENANCE.generator_version, "geometry_fingerprint": None,
                                      "inputs_fingerprint": None, "resample": "stormhub-nearest",
                                      "selection": "the interop fixture catalog"}
    payload = data[header.payload_offset:]
    expected = (0.25 * np.arange(12, dtype="<f4")).tobytes() + np.array([1.5, 2.5], dtype="<f4").tobytes()
    assert payload == expected
    assert [entry.source_rank for entry in header.storms] == [None, None]


def test_header_read_back_equals_the_header_written(tmp_path: Path) -> None:
    """``read_blob_header`` returns what the writer reported."""
    path = tmp_path / "fixture.blob"
    written = _write_fixture(path)
    read = read_blob_header(path)
    for name in ("version", "payload_offset", "grid", "record_years", "duration_hours", "time_separation_hours",
                 "arrival_rate", "arrival_rate_source", "storms", "content_fingerprint", "provenance",
                 "nominal_occurrence", "climatology_adjustment", "data_valid"):
        assert getattr(read, name) == getattr(written, name), name


def test_streaming_fingerprint_matches_the_pin_at_every_chunk_size(tmp_path: Path) -> None:
    """Chunk boundaries anywhere inside blocks and grids leave the streamed fingerprint unchanged."""
    path = tmp_path / "fixture.blob"
    _write_fixture(path, nominal_occurrence=np.arange(12.0).reshape((3, 4)))
    expected = verify_blob(path).content_fingerprint
    for chunk_bytes in (1, 3, 4, 5, 7, 8, 64, 1 << 20):
        assert blob_fingerprint(path, chunk_bytes=chunk_bytes) == expected
    with pytest.raises(ValueError, match="chunk_bytes"):
        blob_fingerprint(path, chunk_bytes=0)


def test_rewriting_the_same_content_gives_identical_bytes(tmp_path: Path) -> None:
    """The writer is deterministic, and no partial file remains."""
    _write_fixture(tmp_path / "one.blob", data_valid=np.ones((3, 4), dtype=bool))
    _write_fixture(tmp_path / "two.blob", data_valid=np.ones((3, 4), dtype=bool))
    assert (tmp_path / "one.blob").read_bytes() == (tmp_path / "two.blob").read_bytes()
    assert sorted(entry.name for entry in tmp_path.iterdir()) == ["one.blob", "two.blob"]


def test_verify_blob_detects_a_flipped_block_bit(tmp_path: Path) -> None:
    """One changed payload bit raises BlobIntegrityError, never a warning."""
    path = tmp_path / "fixture.blob"
    header = _write_fixture(path)
    data = bytearray(path.read_bytes())
    data[header.payload_offset + 50] ^= 0x01
    path.write_bytes(bytes(data))
    with pytest.raises(BlobIntegrityError, match=FIXTURE_FINGERPRINT):
        verify_blob(path)


@pytest.mark.parametrize("change", [
    lambda document: document["storms"][0].update(source_row=5),
    lambda document: document["storms"][1].update(storm_date="2016-01-02T00:00:01"),
    lambda document: document["grid"].update(crs_token="EPSG:5071"),
    lambda document: document.update(duration_hours=48.0),
    lambda document: document.update(content_fingerprint="0" * 64),
])
def test_verify_blob_detects_changed_metadata(tmp_path: Path, change: Callable[[dict[str, Any]], None]) -> None:
    """Header content that the fingerprint covers cannot change unnoticed."""
    path = tmp_path / "fixture.blob"
    _write_fixture(path)
    _repack(path, change)
    with pytest.raises(BlobIntegrityError):
        verify_blob(path)


def test_changes_outside_the_fingerprint_keep_the_blob_valid(tmp_path: Path) -> None:
    """Provenance, source ranks, the data-validity mask, unknown members, and minor versions lie outside the fingerprint."""
    path = tmp_path / "fixture.blob"
    _write_fixture(path, data_valid=np.eye(3, 4, dtype=bool))

    def change(document: dict[str, Any]) -> None:
        document["version"] = "1.0"
        document.pop("metadata_sha256", None)
        document.pop("data_valid_sha256", None)
        document["provenance"]["selection"] = "edited"
        document["provenance"]["future_member"] = [1, 2]
        document["future_member"] = {"nested": True}
        document["storms"][0]["source_rank"] = 17
        document["storms"][1].pop("source_rank")
        document["storms"][1]["future_member"] = "ignored"
        document.pop("data_valid")

    _repack(path, change)
    header = verify_blob(path)
    assert header.version == "1.0" and header.data_valid is None
    assert [storm.source_rank for storm in header.storms] == [17, None]
    assert header.provenance["future_member"] == [1, 2]


def test_optional_grids_enter_the_fingerprint_and_the_mask_does_not(tmp_path: Path) -> None:
    """Both dense grids change the fingerprint and follow the blocks in order; the mask follows them."""
    grid, storms = _fixture()
    nominal = np.arange(12.0).reshape((3, 4))
    climatology = np.full(12, 1.25)
    mask = np.zeros((3, 4), dtype=bool)
    mask[0, 1] = mask[2, 3] = True
    path = tmp_path / "grids.blob"
    header = write_blob(path, grid, storms, 45.915, provenance=PROVENANCE, time_separation_hours=24.0,
                        nominal_occurrence=nominal, climatology_adjustment=climatology, data_valid=mask)
    expected = catalog_fingerprint(grid, storms, 45.915, time_separation_hours=24.0, nominal_occurrence=nominal,
                                   climatology_adjustment=climatology)
    assert header.content_fingerprint == expected != FIXTURE_FINGERPRINT
    assert catalog_fingerprint(grid, storms, 45.915, time_separation_hours=24.0,
                               nominal_occurrence=nominal) not in (expected, FIXTURE_FINGERPRINT)
    assert (header.nominal_occurrence.offset, header.climatology_adjustment.offset, header.data_valid.offset) == (
        56, 152, 248)
    payload = path.read_bytes()[header.payload_offset:]
    assert len(payload) == 248 + 96
    assert payload[56:152] == nominal.astype("<f8").tobytes() and payload[152:248] == climatology.astype("<f8").tobytes()
    assert np.frombuffer(payload[248:], dtype="<f8").tolist() == np.where(mask.reshape(-1), 1.0, 0.0).tolist()
    assert verify_blob(path).content_fingerprint == expected
    unmasked = write_blob(tmp_path / "unmasked.blob", grid, storms, 45.915, provenance=PROVENANCE,
                          time_separation_hours=24.0, nominal_occurrence=nominal, climatology_adjustment=climatology)
    assert unmasked.content_fingerprint == expected


def test_source_ranks_and_calibrated_rates_are_recorded(tmp_path: Path) -> None:
    """Ranks break date ties in catalog order, and an explicit rate is stored with its provenance."""
    grid = Grid(0.0, 0.0, 1.0, 1.0, rows=2, columns=2, crs="TEST")
    storms = [StormBlock(datetime(2000, 1, 1), np.full((1, 1, 1), value, dtype=np.float32), 0, 0, 0, 0, value,
                         source_rank=rank) for value, rank in ((1.0, 5), (2.0, 2), (3.0, 9))]
    header = write_blob(tmp_path / "ranked.blob", grid, storms, 10.0, provenance=PROVENANCE, arrival_rate=12.5,
                        arrival_rate_source="calibrated")
    assert [storm.source_rank for storm in header.storms] == [2, 5, 9]
    assert (header.arrival_rate, header.arrival_rate_source) == (12.5, "calibrated")
    assert verify_blob(tmp_path / "ranked.blob").content_fingerprint == catalog_fingerprint(
        grid, storms, 10.0, arrival_rate=12.5, arrival_rate_source="calibrated")


def _options(**changes: Any) -> dict[str, Any]:
    """Return the fixture's writer options with changes."""
    options: dict[str, Any] = {"time_separation_hours": 24.0}
    options.update(changes)
    return options


@pytest.mark.parametrize(("changes", "message"), [
    ({"arrival_rate_source": "calibrated"}, "record_count"),
    ({"arrival_rate": 2.0}, "explicit arrival rate"),
    ({"arrival_rate": 2.0, "arrival_rate_source": "bogus"}, "arrival_rate_source"),
    ({"nominal_occurrence": np.ones((4, 3))}, "nominal-occurrence"),
    ({"climatology_adjustment": np.ones((1, 1, 12))}, "climatology-adjustment"),
    ({"duration_hours": float("nan")}, "finite"),
])
def test_invalid_content_is_refused(changes: dict[str, Any], message: str) -> None:
    """The rate provenance rules and the dense-grid shapes are checked."""
    grid, storms = _fixture()
    with pytest.raises(ValueError, match=message):
        catalog_fingerprint(grid, storms, 45.915, **_options(**changes))


def test_empty_catalogs_and_nonpositive_record_lengths_are_refused(tmp_path: Path) -> None:
    """A catalog needs storms and a positive record length; nothing is written for refused content."""
    grid, storms = _fixture()
    with pytest.raises(ValueError, match="at least one storm"):
        write_blob(tmp_path / "empty.blob", grid, [], 45.915, provenance=PROVENANCE)
    with pytest.raises(ValueError, match="positive"):
        write_blob(tmp_path / "years.blob", grid, storms, 0.0, provenance=PROVENANCE)
    with pytest.raises(ValueError, match="grid shape"):
        write_blob(tmp_path / "mask.blob", grid, storms, 45.915, provenance=PROVENANCE, data_valid=np.ones((4, 3)))
    with pytest.raises(ValueError, match="BlobProvenance"):
        write_blob(tmp_path / "provenance.blob", grid, storms, 45.915, provenance={"selection": "x"})  # type: ignore[arg-type]
    assert list(tmp_path.iterdir()) == []


def test_a_failed_write_removes_the_partial_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """An error after the payload is written leaves neither the partial file nor the destination."""

    def refuse(descriptor: int) -> None:
        raise OSError("disk refused the sync")

    monkeypatch.setattr(os, "fsync", refuse)
    with pytest.raises(OSError, match="refused"):
        _write_fixture(tmp_path / "fixture.blob")
    assert list(tmp_path.iterdir()) == []
    assert PARTIAL_SUFFIX == ".partial"


@pytest.mark.parametrize(("kwargs", "message"), [
    ({"decode": "float16"}, "decode"),
    ({"resample": "bilinear"}, "resample"),
    ({"inputs_fingerprint": "ABC"}, "inputs_fingerprint"),
    ({"geometry_fingerprint": "f" * 63}, "geometry_fingerprint"),
    ({"selection": None}, "selection"),
    ({"generator_version": 1}, "generator_version"),
])
def test_provenance_fields_are_checked(kwargs: dict[str, Any], message: str) -> None:
    """Provenance tokens and fingerprints are validated when the provenance is built."""
    fields: dict[str, Any] = {"selection": "storms"}
    fields.update(kwargs)
    with pytest.raises(ValueError, match=message):
        BlobProvenance(**fields)


@pytest.mark.parametrize(("change", "message"), [
    (lambda document: document.update(contract="stochastics.forcing.scan-geometry"), "names contract"),
    (lambda document: document.update(version="4.0"), "major version"),
    (lambda document: document.update(version="2.0"), "lacks the member 'temperature'"),
    (lambda document: document.update(temperature={}), "cannot carry the temperature member"),
    (lambda document: document.update(version="3.0"), "lacks the member 'codec'"),
    (lambda document: document.update(version="3.0", codec="float32"), "header.codec must be one of"),
    (lambda document: document.update(version="3.0", codec="zstd-f32"), "lacks the member 'encoded_bytes'"),
    (lambda document: document.update(codec="zstd-u16"), "cannot carry the codec member"),
    (lambda document: document.update(version="1"), "major version"),
    (lambda document: document.pop("grid"), "lacks the member 'grid'"),
    (lambda document: document["grid"].update(rows=3.0), "integer"),
    (lambda document: document.update(record_years="45.915"), "JSON number"),
    (lambda document: document.pop("climatology_adjustment"), "lacks the member 'climatology_adjustment'"),
    (lambda document: document["storms"][0].update(storm_date="2015-12-07 00:00:00"), "layout"),
    (lambda document: document["storms"][0].update(storm_date="2015-12-7T00:00:00"), "layout"),
    (lambda document: document["storms"][1].update(steps=True), r"storms\[1\]"),
    (lambda document: document["arrival_rate"].update(value=0.05), "record_count"),
    (lambda document: document["arrival_rate"].update(source="RecordCount"), "arrival_rate.source"),
    (lambda document: document.update(content_fingerprint="0" * 63), "content_fingerprint"),
    (lambda document: document.update(provenance="text"), "provenance"),
    (lambda document: document.update(data_valid={"offset": 56, "count": 11}), "data_valid grid"),
    (lambda document: document["storms"][1].update(block_offset=52), "truncated"),
    (lambda document: document.update(nominal_occurrence={"offset": 0, "count": 8}), "truncated"),
    (lambda document: document.update(storms={}), "JSON array"),
    (lambda document: document["storms"][0].update(duration=float("nan"), step_hours=float("nan")), "non-finite"),
])
def test_invalid_headers_are_refused(tmp_path: Path, change: Callable[[dict[str, Any]], None], message: str) -> None:
    """Contract identity, major version, member types, rate coherence, and extents are checked."""
    path = tmp_path / "fixture.blob"
    _write_fixture(path)
    _repack(path, change)
    with pytest.raises(ValueError, match=message):
        read_blob_header(path)


def test_files_that_are_not_blobs_or_are_truncated_are_refused(tmp_path: Path) -> None:
    """Wrong magic, a short file, a truncated header, invalid JSON, and a truncated payload raise ValueError."""
    path = tmp_path / "fixture.blob"
    _write_fixture(path)
    good = path.read_bytes()
    _repack(path, magic=b"STORMCAX")
    with pytest.raises(ValueError, match="not a catalog blob"):
        read_blob_header(path)
    path.write_bytes(good[:12])
    with pytest.raises(ValueError, match="not a catalog blob"):
        read_blob_header(path)
    path.write_bytes(good[:40])
    with pytest.raises(ValueError, match="inside its header"):
        read_blob_header(path)
    path.write_bytes(good)
    _repack(path, text=b"{not json")
    with pytest.raises(ValueError, match="not valid UTF-8 JSON"):
        read_blob_header(path)
    path.write_bytes(good[:-1])
    with pytest.raises(ValueError, match="truncated"):
        read_blob_header(path)


def test_top_storm_indices_follow_the_truncation_rule(tmp_path: Path) -> None:
    """Deepest first, ties to the smaller catalog index, returned in catalog order, with resident sizes to match."""
    grid = Grid(0.0, 0.0, 1.0, 1.0, rows=2, columns=2, crs="TEST")
    depths = [3.0, 9.0, 5.0, 9.0, 5.0]
    storms = [StormBlock(datetime(2000 + index, 1, 1), np.ones((index + 1, 1, 1), dtype=np.float32), 0, 0, 0, 0, depth)
              for index, depth in enumerate(depths)]
    header = write_blob(tmp_path / "ties.blob", grid, storms, 10.0, provenance=PROVENANCE,
                        nominal_occurrence=np.ones((2, 2)))
    assert header.top_storm_indices(1) == [1]
    assert header.top_storm_indices(2) == [1, 3]
    assert header.top_storm_indices(3) == [1, 2, 3]
    assert header.top_storm_indices(5) == [0, 1, 2, 3, 4]
    assert header.resident_bytes() == 4 * (1 + 2 + 3 + 4 + 5) + 8 * 4
    assert header.resident_bytes(top=3) == 4 * (2 + 3 + 4) + 8 * 4
    for count in (0, 6, 2.0, True):
        with pytest.raises(ValueError):
            header.top_storm_indices(count)  # type: ignore[arg-type]


def test_streamed_blocks_rewrite_the_bytes_of_write_blob(tmp_path: Path) -> None:
    """Header entries plus blocks yielded one at a time give write_blob's file, dense grid, mask, and ranks included."""
    grid, storms = _fixture()
    ranked = [dataclasses.replace(storm, source_rank=rank) for storm, rank in zip(storms, (8, 3))]
    options: dict[str, Any] = {"time_separation_hours": 24.0, "nominal_occurrence": np.arange(12.0).reshape((3, 4)),
                               "data_valid": np.eye(3, 4, dtype=bool)}
    header = write_blob(tmp_path / "memory.blob", grid, ranked, 45.915, provenance=PROVENANCE, **options)
    blocks = (storm.block.astype(np.float64) for storm in catalog_order(ranked))
    streamed = write_blob_stream(tmp_path / "stream.blob", grid, header.storms, blocks, 45.915, provenance=PROVENANCE,
                                 **options)
    assert (tmp_path / "stream.blob").read_bytes() == (tmp_path / "memory.blob").read_bytes()
    assert streamed.content_fingerprint == header.content_fingerprint == blob_fingerprint(tmp_path / "stream.blob")
    assert streamed.storms == header.storms and [storm.source_rank for storm in streamed.storms] == [3, 8]
    assert sorted(entry.name for entry in tmp_path.iterdir()) == ["memory.blob", "stream.blob"]


@pytest.mark.parametrize(("case", "error", "message"), [
    ("short", ValueError, "ended after 1 of 2 storms"),
    ("long", ValueError, "more than the 2 blocks"),
    ("shape", ValueError, r"Block 1 has shape \(1, 2, 1\)"),
    ("offset", ValueError, "block_offset 52"),
    ("order", ValueError, "catalog order"),
    ("ranks", ValueError, "Either every storm"),
    ("empty", ValueError, "at least one storm"),
    ("failing", RuntimeError, "extraction failed"),
])
def test_streamed_writes_refuse_misfit_streams_and_entries_and_leave_no_file(tmp_path: Path, case: str,
                                                                            error: type[Exception],
                                                                            message: str) -> None:
    """Short, long, or misshapen streams, entries out of layout or order, and a failing stream leave no partial file."""
    grid, storms = _fixture()
    header = write_blob(tmp_path / "memory.blob", grid, storms, 45.915, provenance=PROVENANCE)
    entries = list(header.storms)
    blocks = [storm.block for storm in catalog_order(storms)]
    if case == "short":
        blocks = blocks[:1]
    elif case == "long":
        blocks.append(blocks[0])
    elif case == "shape":
        blocks[1] = blocks[1].reshape((1, 2, 1))
    elif case == "offset":
        entries[1] = dataclasses.replace(entries[1], block_offset=52)
    elif case == "order":
        entries[0] = dataclasses.replace(entries[0], storm_date=datetime(2017, 1, 1))
    elif case == "ranks":
        entries[0] = dataclasses.replace(entries[0], source_rank=4)
    elif case == "empty":
        entries = []

    def stream() -> Iterator[np.ndarray]:
        """Yield the blocks, raising after the first one in the failing case."""
        yield blocks[0]
        if case == "failing":
            raise RuntimeError("extraction failed")
        yield from blocks[1:]

    with pytest.raises(error, match=message):
        write_blob_stream(tmp_path / "stream.blob", grid, entries, stream(), 45.915, provenance=PROVENANCE)
    assert sorted(entry.name for entry in tmp_path.iterdir()) == ["memory.blob"]


def test_failed_reentrant_writer_cannot_remove_another_writers_partial_file(tmp_path: Path) -> None:
    """A failed same-destination writer leaves the first writer's open partial alone."""
    grid, storms = _fixture()
    expected_path = tmp_path / "expected.blob"
    expected = _write_fixture(expected_path)
    blocks = [storm.block for storm in catalog_order(storms)]
    destination = tmp_path / "fixture.blob"

    def failing_inner_stream() -> Iterator[np.ndarray]:
        yield blocks[0]
        raise RuntimeError("inner stream failed")

    def outer_stream() -> Iterator[np.ndarray]:
        yield blocks[0]
        with pytest.raises(RuntimeError, match="inner stream failed"):
            write_blob_stream(destination, grid, expected.storms, failing_inner_stream(), 45.915,
                              provenance=PROVENANCE, time_separation_hours=24.0)
        yield blocks[1]

    written = write_blob_stream(destination, grid, expected.storms, outer_stream(), 45.915,
                                provenance=PROVENANCE, time_separation_hours=24.0)
    assert written.content_fingerprint == expected.content_fingerprint
    assert destination.read_bytes() == expected_path.read_bytes()
    assert sorted(entry.name for entry in tmp_path.iterdir()) == ["expected.blob", "fixture.blob"]


def test_a_refused_final_rename_keeps_the_complete_partial_file_and_names_it(tmp_path: Path,
                                                                             monkeypatch: pytest.MonkeyPatch) -> None:
    """A refused rename keeps this writer's complete, uniquely named partial and identifies it."""
    path = tmp_path / "fixture.blob"
    _write_fixture(path)
    previous = path.read_bytes()
    mask = np.eye(3, 4, dtype=bool)
    expected = _write_fixture(tmp_path / "expected.blob", data_valid=mask)
    delays: list[float] = []
    sources: list[Path] = []

    def refuse(source: Path, destination: Path) -> None:
        sources.append(Path(source))
        raise PermissionError(13, "Access is denied")

    monkeypatch.setattr(files_module.os, "replace", refuse)
    monkeypatch.setattr(platform_module.time, "sleep", delays.append)
    with pytest.raises(PermissionError, match="The complete blob is kept in") as caught:
        _write_fixture(path, data_valid=mask)
    monkeypatch.undo()
    partial = sources[0]
    _assert_unique_partial_path(path, partial)
    assert set(sources) == {partial}
    kept = f"The complete blob is kept in {partial}: renaming it over {path}"
    assert kept in str(caught.value)
    assert "(Access is denied)" in str(caught.value) and isinstance(caught.value.__cause__, PermissionError)
    assert delays == [0.05, 0.1, 0.2, 0.4, 0.8, 1.6] + [2.0] * 8 and math.isclose(sum(delays), 19.15)
    assert path.read_bytes() == previous
    assert partial.read_bytes() == (tmp_path / "expected.blob").read_bytes()
    assert verify_blob(partial).content_fingerprint == expected.content_fingerprint


def test_another_rename_error_keeps_the_partial_file_and_is_raised_as_its_class(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A non-refusal rename error keeps this writer's unique partial and retains its error class."""
    path = tmp_path / "fixture.blob"
    _write_fixture(tmp_path / "expected.blob")
    delays: list[float] = []
    sources: list[Path] = []

    def fail(source: Path, destination: Path) -> None:
        sources.append(Path(source))
        raise IsADirectoryError(21, "Is a directory")

    monkeypatch.setattr(files_module.os, "replace", fail)
    monkeypatch.setattr(platform_module.time, "sleep", delays.append)
    with pytest.raises(IsADirectoryError, match="The complete blob is kept in") as caught:
        _write_fixture(path)
    monkeypatch.undo()
    partial = sources[0]
    _assert_unique_partial_path(path, partial)
    assert sources == [partial]
    kept = (f"The complete blob is kept in {partial}: renaming it over {path} failed (Is a directory). "
            "Rename the kept file over the destination to finish the write.")
    assert kept in str(caught.value)
    assert isinstance(caught.value.__cause__, IsADirectoryError) and delays == []
    assert not path.exists() and partial.read_bytes() == (tmp_path / "expected.blob").read_bytes()


def test_an_interrupted_wait_between_rename_attempts_keeps_the_partial_file_and_notes_it(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A KeyboardInterrupt identifies the unique complete partial kept for manual recovery."""
    path = tmp_path / "fixture.blob"
    _write_fixture(tmp_path / "expected.blob")
    sources: list[Path] = []

    def refuse(source: Path, destination: Path) -> None:
        sources.append(Path(source))
        raise PermissionError(13, "Access is denied")

    def interrupt(seconds: float) -> None:
        raise KeyboardInterrupt

    monkeypatch.setattr(files_module.os, "replace", refuse)
    monkeypatch.setattr(platform_module.time, "sleep", interrupt)
    with pytest.raises(KeyboardInterrupt) as caught:
        _write_fixture(path)
    monkeypatch.undo()
    partial = sources[0]
    _assert_unique_partial_path(path, partial)
    assert sources == [partial]
    assert caught.value.__notes__ == [f"The complete blob is kept in {partial}: renaming it over {path} did not "
                                      "finish. Rename the kept file over the destination to finish the write."]
    assert not path.exists() and partial.read_bytes() == (tmp_path / "expected.blob").read_bytes()


@pytest.mark.parametrize("failure", [FileNotFoundError, PermissionError, KeyboardInterrupt])
def test_a_partial_file_that_vanished_is_not_claimed_as_kept(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                             failure: type[BaseException]) -> None:
    """When the partial file is gone, the rename step's exception propagates as it was, naming no kept file."""

    def vanish(source: Path, destination: Path) -> None:
        Path(source).unlink(missing_ok=True)
        if failure is FileNotFoundError:
            raise FileNotFoundError(2, "No such file or directory")
        raise PermissionError(13, "Access is denied")

    def wait(seconds: float) -> None:
        if failure is KeyboardInterrupt:
            raise KeyboardInterrupt

    monkeypatch.setattr(files_module.os, "replace", vanish)
    monkeypatch.setattr(platform_module.time, "sleep", wait)
    with pytest.raises(failure) as caught:
        _write_fixture(tmp_path / "fixture.blob")
    monkeypatch.undo()
    assert type(caught.value) is failure and "kept" not in str(caught.value)
    assert caught.value.__cause__ is None and not getattr(caught.value, "__notes__", [])
    assert list(tmp_path.iterdir()) == []


def test_depth_ties_across_the_top_k_cutoff_keep_the_earlier_catalog_storms(tmp_path: Path) -> None:
    """Ties across the cutoff go to catalog order, not the smaller source rank, and sizes count the kept blocks."""
    grid = Grid(0.0, 0.0, 1.0, 1.0, rows=2, columns=2, crs="TEST")
    storms = [StormBlock(date, np.full((index + 1, 1, 1), depth, dtype=np.float32), 0, 0, 0, 0, depth, source_rank=rank)
              for index, (date, rank, depth) in enumerate(TIED_STORMS)]
    header = write_blob(tmp_path / "ties.blob", grid, storms[::-1], 10.0, provenance=PROVENANCE,
                        nominal_occurrence=np.ones((2, 2)))
    assert [(storm.storm_date, storm.source_rank) for storm in header.storms] == [
        (date, rank) for date, rank, _ in TIED_STORMS]
    by_rank = sorted(range(len(TIED_STORMS)), key=lambda index: TIED_STORMS[index][1])
    for count, kept in TIED_TOP.items():
        assert header.top_storm_indices(count) == kept, count
        assert header.resident_bytes(top=count) == 4 * sum(index + 1 for index in kept) + 8 * 4, count
        assert (sorted(by_rank[:count]) == kept) == (count in (2, 6, 7)), count
    level = write_blob(tmp_path / "level.blob", grid,
                       [dataclasses.replace(storm, source_basin_average_depth=2.5) for storm in storms], 10.0,
                       provenance=PROVENANCE)
    assert [level.top_storm_indices(count) for count in range(1, 8)] == [list(range(count)) for count in range(1, 8)]


def test_integrity_covers_validity_mask_outside_content_fingerprint(tmp_path):
    """A mask edit must not silently change admissible SST placements."""
    path = tmp_path / "mask.blob"
    header = _write_fixture(path, data_valid=np.eye(3, 4, dtype=bool))
    with path.open("r+b") as f:
        f.seek(header.payload_offset + header.data_valid.offset)
        f.write(np.array([0.0], dtype="<f8").tobytes())
    with pytest.raises(BlobIntegrityError, match="data.valid"):
        verify_blob(path)


def test_integrity_covers_provenance_and_source_rank(tmp_path):
    """Metadata identity is independent of the scientific fingerprint."""
    path = tmp_path / "metadata.blob"
    _write_fixture(path)
    _repack(path, lambda d: d["provenance"].update(selection="changed"))
    with pytest.raises(BlobIntegrityError, match="metadata"):
        verify_blob(path)
