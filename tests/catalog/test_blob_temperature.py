"""Version 2.0 catalog blobs: daily-mean temperature blocks beside unchanged precipitation."""

from __future__ import annotations

import dataclasses
import json
import struct
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pytest

import stochastics.catalog.blob as blob_module
from stochastics.gridded.assemble import StormBlock
from stochastics.geometry import Grid
from stochastics.catalog.blob import (
    BLOB_CONTRACT_VERSION,
    BLOB_TEMPERATURE_VERSION,
    BlobIntegrityError,
    BlobProvenance,
    BlobStream,
    TemperatureLayout,
    add_blob_temperature,
    blob_fingerprint,
    load_blob,
    read_blob_header,
    recode_blob,
    temperature_blocks,
    temperature_fingerprint,
    verify_blob,
    write_blob,
    write_blob_stream,
)
from stochastics.catalog.temperature import CatalogTemperature
from stochastics.identity import dotnet_ticks

PROVENANCE = BlobProvenance(selection="the interop fixture catalog")
FIXTURE_FINGERPRINT = "74b611c39e4217f36e2d419b891bf8743d69c8df9bc93bb654b14749f40a08ed"


def _fixture() -> tuple[Grid, list[StormBlock]]:
    """Return the interop fixture catalog of ``test_blob`` (its storms out of catalog order)."""
    grid = Grid(10.0, 20.0, 4.0, 4.0, rows=3, columns=4, crs="EPSG:5070")
    first = StormBlock(datetime(2015, 12, 7), (0.25 * np.arange(12, dtype=np.float32)).reshape((2, 2, 3)),
                       footprint_row=0, footprint_column=1, source_row=2, source_column=3,
                       source_basin_average_depth=15.91, exposure_years=45.915)
    second = StormBlock(datetime(2016, 1, 2), np.array([[[1.5, 2.5]]], dtype=np.float32), footprint_row=1,
                        footprint_column=0, source_row=0, source_column=0, source_basin_average_depth=3.5)
    return grid, [second, first]


def _temperature_blocks(days: tuple[int, ...] = (3, 2)) -> list[np.ndarray]:
    """Return one kelvin block per storm in catalog order (2015-12-07 is 2 x 3, 2016-01-02 is 1 x 2), one NaN."""
    first = 270.0 + np.arange(days[0] * 6, dtype=np.float64).reshape((days[0], 2, 3)) / 8.0
    first[0, 1, 2] = np.nan
    second = 280.0 + np.arange(days[1] * 2, dtype=np.float64).reshape((days[1], 1, 2)) / 4.0
    return [first, second]


def _write_both(tmp_path: Path, **options: Any) -> tuple[Any, Any]:
    """Write the fixture without temperature (1.2) and with it (2.0); return both headers."""
    grid, storms = _fixture()
    plain = write_blob(tmp_path / "plain.blob", grid, storms, 45.915, provenance=PROVENANCE,
                       time_separation_hours=24.0, **options)
    blocks = [storm.block for storm in sorted(storms, key=lambda storm: storm.storm_date)]
    layout = TemperatureLayout(antecedent_hours=6, days=3, storm_days=(3, 2))
    warm = write_blob_stream(tmp_path / "warm.blob", grid, plain.storms, blocks, 45.915, provenance=PROVENANCE,
                             time_separation_hours=24.0, temperature=layout,
                             temperature_blocks=_temperature_blocks(), **options)
    return plain, warm


def _payload(path: Path) -> tuple[dict[str, Any], bytes]:
    """Return a blob's header object and payload bytes."""
    data = path.read_bytes()
    length = struct.unpack_from("<I", data, 8)[0]
    return json.loads(data[16:16 + length]), data[16 + -(-length // 8) * 8:]


def test_temperature_blob_keeps_every_precipitation_byte_and_the_content_fingerprint(tmp_path: Path) -> None:
    """The gate: a 2.0 blob carries the 1.2 blob's precipitation, grids and fingerprint unchanged."""
    # Arrange
    options = {"nominal_occurrence": np.arange(12.0).reshape((3, 4)), "data_valid": np.eye(3, 4, dtype=bool)}
    # Act
    plain, warm = _write_both(tmp_path, **options)
    # Assert
    assert plain.version == BLOB_CONTRACT_VERSION and warm.version == BLOB_TEMPERATURE_VERSION
    assert warm.content_fingerprint == plain.content_fingerprint == FIXTURE_FINGERPRINT or \
        warm.content_fingerprint == plain.content_fingerprint
    assert warm.storms == plain.storms
    _, plain_payload = _payload(tmp_path / "plain.blob")
    _, warm_payload = _payload(tmp_path / "warm.blob")
    assert warm_payload[:len(plain_payload)] == plain_payload  # blocks, then the grids, at the same payload offsets
    assert blob_fingerprint(tmp_path / "warm.blob") == plain.content_fingerprint
    catalog_plain, _, valid_plain = load_blob(tmp_path / "plain.blob")
    catalog_warm, _, valid_warm = load_blob(tmp_path / "warm.blob")
    assert catalog_warm.content_fingerprint == catalog_plain.content_fingerprint
    assert np.array_equal(valid_plain, valid_warm)


def test_temperature_round_trips_through_the_header_and_the_memory_map(tmp_path: Path) -> None:
    """Header member, fingerprint, blocks and window starts read back as written."""
    # Arrange
    _, warm = _write_both(tmp_path)
    expected = _temperature_blocks()
    # Act
    header = read_blob_header(tmp_path / "warm.blob")
    temperature = CatalogTemperature.from_blob(tmp_path / "warm.blob")
    # Assert
    assert header.temperature == warm.temperature
    assert header.content_fingerprint == FIXTURE_FINGERPRINT  # the pinned precipitation catalog fingerprint
    assert header.temperature.antecedent_hours == 6 and header.temperature.days == 3
    assert [entry.days for entry in header.temperature.storms] == [3, 2]
    assert temperature_fingerprint(tmp_path / "warm.blob") == header.temperature.fingerprint
    assert verify_blob(tmp_path / "warm.blob").temperature.fingerprint == header.temperature.fingerprint
    for index, block in enumerate(expected):
        np.testing.assert_array_equal(temperature.block(index), block.astype(np.float32))
    assert temperature.window_start(0) == datetime(2015, 12, 7) - timedelta(hours=6)
    assert temperature.block_start(0) == datetime(2015, 12, 6)  # 00:00 of the day holding 2015-12-06T18
    assert temperature.block_start_ticks()[1] == dotnet_ticks(datetime(2016, 1, 1))
    assert [entry.start for entry in header.temperature.storms] == [datetime(2015, 12, 6), datetime(2016, 1, 1)]
    catalog, _, _ = load_blob(tmp_path / "warm.blob")
    temperature.check_catalog(catalog)
    in_memory = CatalogTemperature.from_arrays(catalog, expected, antecedent_hours=6, days=3)
    assert in_memory.fingerprint == header.temperature.fingerprint


def test_readers_of_major_version_1_refuse_a_temperature_blob_loudly(tmp_path: Path,
                                                                       monkeypatch: pytest.MonkeyPatch) -> None:
    """A 1.x-only reader (an older package or a native reader) refuses 2.0 instead of ignoring it."""
    # Arrange
    _write_both(tmp_path)
    monkeypatch.setattr(blob_module, "_READABLE_MAJORS", ("1",))
    # Act and Assert
    with pytest.raises(ValueError, match=r"contract version '2\.0'.*major version"):
        read_blob_header(tmp_path / "warm.blob")
    read_blob_header(tmp_path / "plain.blob")


def test_a_flipped_temperature_bit_fails_verification_but_not_the_catalog(tmp_path: Path) -> None:
    """The temperature fingerprint protects the temperature; the precipitation fingerprint is unaffected."""
    # Arrange
    _write_both(tmp_path)
    path = tmp_path / "warm.blob"
    data = bytearray(path.read_bytes())
    data[-1] ^= 0x01
    path.write_bytes(bytes(data))
    # Act and Assert
    with pytest.raises(BlobIntegrityError, match="temperature"):
        verify_blob(path)
    with pytest.raises(BlobIntegrityError, match="temperature"):
        CatalogTemperature.from_blob(path)
    load_blob(path)
    CatalogTemperature.from_blob(path, verify=False)


def test_adding_temperature_to_an_existing_blob_copies_its_precipitation(tmp_path: Path) -> None:
    """add_blob_temperature rewrites a 1.2 blob as 2.0 with every precipitation byte and grid unchanged."""
    # Arrange
    grid, storms = _fixture()
    ranked = [dataclasses.replace(storm, source_rank=rank) for storm, rank in zip(storms, (8, 3))]
    plain = write_blob(tmp_path / "plain.blob", grid, ranked, 45.915, provenance=PROVENANCE,
                       climatology_adjustment=np.full(12, 1.5), data_valid=np.ones((3, 4), dtype=bool))
    layout = TemperatureLayout(0, 3, (3, 2), inputs_fingerprint="ab" * 32)
    # Act
    warm = add_blob_temperature(tmp_path / "plain.blob", tmp_path / "warm.blob", layout, _temperature_blocks())
    # Assert
    plain_header, plain_payload = _payload(tmp_path / "plain.blob")
    warm_header, warm_payload = _payload(tmp_path / "warm.blob")
    assert warm_payload[:len(plain_payload)] == plain_payload
    for key in ("storms", "content_fingerprint", "provenance", "climatology_adjustment", "data_valid", "grid",
                "data_valid_sha256"):
        assert warm_header[key] == plain_header[key]
    assert warm.content_fingerprint == plain.content_fingerprint
    assert warm_header["temperature"]["inputs_fingerprint"] == "ab" * 32
    verify_blob(tmp_path / "warm.blob")
    with pytest.raises(ValueError, match="already carries temperature"):
        add_blob_temperature(tmp_path / "warm.blob", tmp_path / "again.blob", layout, _temperature_blocks())
    with pytest.raises(ValueError, match="another file"):
        add_blob_temperature(tmp_path / "plain.blob", tmp_path / "plain.blob", layout, _temperature_blocks())


def test_top_storms_map_the_temperature_of_the_storms_load_blob_keeps(tmp_path: Path) -> None:
    """``top`` keeps the same storms as ``load_blob(top=...)``, with their own temperature blocks."""
    # Arrange
    _write_both(tmp_path)
    # Act
    catalog, kept, _ = load_blob(tmp_path / "warm.blob", top=1)
    temperature = CatalogTemperature.from_blob(tmp_path / "warm.blob", top=1)
    # Assert
    assert temperature.storm_count == 1 and kept[0].storm_date == datetime(2015, 12, 7)
    np.testing.assert_array_equal(temperature.block(0), _temperature_blocks()[0].astype(np.float32))
    with pytest.raises(ValueError, match="content fingerprint"):
        temperature.check_catalog(catalog)  # a truncated catalog has a fingerprint of its own


@pytest.mark.parametrize(("change", "message"), [
    ({"temperature_blocks": None}, "together"),
    ({"temperature_blocks": [np.zeros((3, 2, 3))]}, "ended after 1 of 2"),
    ({"temperature_blocks": [np.zeros((3, 2, 3)), np.zeros((2, 1, 2)), np.zeros((1, 1, 1))]}, "more than the 2"),
    ({"temperature_blocks": [np.zeros((2, 2, 3)), np.zeros((2, 1, 2))]}, r"Temperature block 0 has shape"),
    ({"temperature": TemperatureLayout(0, 3, (3,))}, "names 1 storms"),
])
def test_misfit_temperature_streams_are_refused_and_leave_no_file(tmp_path: Path, change: dict[str, Any],
                                                                   message: str) -> None:
    """Missing, short, long or misshapen temperature streams are refused before the blob exists."""
    # Arrange
    grid, storms = _fixture()
    plain = write_blob(tmp_path / "plain.blob", grid, storms, 45.915, provenance=PROVENANCE)
    blocks = [storm.block for storm in sorted(storms, key=lambda storm: storm.storm_date)]
    arguments: dict[str, Any] = {"temperature": TemperatureLayout(0, 3, (3, 2)),
                                 "temperature_blocks": _temperature_blocks()}
    arguments.update(change)
    # Act and Assert
    with pytest.raises(ValueError, match=message):
        write_blob_stream(tmp_path / "warm.blob", grid, plain.storms, blocks, 45.915, provenance=PROVENANCE,
                          **arguments)
    assert not (tmp_path / "warm.blob").exists()


@pytest.mark.parametrize(("arguments", "message"), [
    ((-1, 3, (1,)), "antecedent_hours"),
    ((0, 0, (1,)), "days"),
    ((0, 3, (4,)), r"storm_days\[0\]"),
    ((0, 3, (0,)), r"storm_days\[0\]"),
])
def test_temperature_layouts_are_checked(arguments: tuple[Any, ...], message: str) -> None:
    """Counts out of range are refused at construction."""
    with pytest.raises(ValueError, match=message):
        TemperatureLayout(*arguments)


def test_a_header_whose_storm_holds_more_days_than_the_window_is_refused(tmp_path: Path) -> None:
    """A tampered day count fails the header check (and the integrity digest)."""
    # Arrange
    _write_both(tmp_path)
    path = tmp_path / "warm.blob"
    data = path.read_bytes()
    length = struct.unpack_from("<I", data, 8)[0]
    document = json.loads(data[16:16 + length])
    document["temperature"]["storms"][1]["days"] = 4
    text = json.dumps(document, sort_keys=True, separators=(",", ":")).encode()
    payload = data[16 + -(-length // 8) * 8:]
    path.write_bytes(data[:8] + struct.pack("<II", len(text), 0) + text + b" " * (-len(text) % 8) + payload)
    # Act and Assert
    with pytest.raises(ValueError, match="exceeds header.temperature.days"):
        read_blob_header(path)


def test_the_temperature_blocks_read_alike_from_a_mapped_and_a_compressed_blob(tmp_path: Path) -> None:
    """``temperature_blocks`` yields each storm's kelvin, mapped from 2.0 and decoded from 3.0, bit for bit, in any order."""
    # Arrange
    _, warm = _write_both(tmp_path)
    recode_blob(tmp_path / "warm.blob", tmp_path / "warm-zstd.blob", codec="zstd-f32")
    expected = [np.asarray(block, dtype="<f4") for block in _temperature_blocks()]

    # Act
    mapped = [np.asarray(block) for block in temperature_blocks(tmp_path / "warm.blob")]
    decoded = [np.asarray(block) for block in temperature_blocks(tmp_path / "warm-zstd.blob")]
    picked = [np.asarray(block) for block in temperature_blocks(tmp_path / "warm-zstd.blob", [1, 0])]

    # Assert
    assert read_blob_header(tmp_path / "warm-zstd.blob").version == "3.0" and warm.version == BLOB_TEMPERATURE_VERSION
    for found in (mapped, decoded, picked[::-1]):
        assert [block.tobytes() for block in found] == [block.tobytes() for block in expected]
    with pytest.raises(ValueError, match="without temperature"):
        next(temperature_blocks(tmp_path / "plain.blob"))


def test_the_stream_reader_ignores_the_temperature(tmp_path: Path) -> None:
    """BlobStream verifies and yields the precipitation of a 2.0 blob as of its 1.2 twin."""
    # Arrange
    _write_both(tmp_path)
    # Act
    plain = [block.copy() for _, block in BlobStream(tmp_path / "plain.blob", verify=True).blocks()]
    warm = [block.copy() for _, block in BlobStream(tmp_path / "warm.blob", verify=True).blocks()]
    # Assert
    assert all(np.array_equal(left, right) for left, right in zip(plain, warm))


def test_a_gap_fill_is_recorded_in_the_header_and_kept_by_a_recode(tmp_path: Path) -> None:
    """``gap_fill`` reaches the header only when set, reads back, survives ``recode_blob``, and an unknown token is refused."""
    # Arrange
    grid, storms = _fixture()
    blocks = [storm.block for storm in sorted(storms, key=lambda storm: storm.storm_date)]
    filled = [np.nan_to_num(block, nan=271.0) for block in _temperature_blocks()]
    layout = TemperatureLayout(antecedent_hours=6, days=3, storm_days=(3, 2), gap_fill=blob_module.TEMPERATURE_GAP_FILL)
    plain, _ = _write_both(tmp_path)
    # Act
    write_blob_stream(tmp_path / "filled.blob", grid, plain.storms, blocks, 45.915, provenance=PROVENANCE,
                      time_separation_hours=24.0, temperature=layout, temperature_blocks=filled)
    recode_blob(tmp_path / "filled.blob", tmp_path / "filled-zstd.blob", codec="zstd-f32")
    # Assert
    assert "gap_fill" not in _payload(tmp_path / "warm.blob")[0]["temperature"]
    assert _payload(tmp_path / "filled.blob")[0]["temperature"]["gap_fill"] == "hour-day-cell"
    for name in ("filled.blob", "filled-zstd.blob"):
        assert read_blob_header(tmp_path / name).temperature.gap_fill == "hour-day-cell"
    assert read_blob_header(tmp_path / "warm.blob").temperature.gap_fill is None
    with pytest.raises(ValueError, match="gap_fill"):
        TemperatureLayout(antecedent_hours=6, days=3, storm_days=(3, 2), gap_fill="spline")
