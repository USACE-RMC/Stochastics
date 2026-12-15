"""Version 3.0 catalog blobs: lossless zstd-compressed storm blocks behind the same values and fingerprints.

A compressed blob (codec ``zstd-u16``: uint16 counts and a float32 scale per block; codec ``zstd-f32``: raw float32
bytes) decodes, one block at a time, to the float32 blocks of the same storms written as float32, bit for bit, and
carries the same content and temperature fingerprints. A block the codec cannot store exactly is refused, never
rounded; the default writer output is the float32 blob of every earlier release, byte for byte.
"""

from __future__ import annotations

import json
import struct
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from inputs import CATALOG_FIXTURES

import stochastics.catalog.blob as blob_module
from stochastics.gridded.assemble import StormBlock
from stochastics.gridded.catalog_diagnostics import catalog_storm_diagnostics
from stochastics.gridded.conventions import SCALE_FACTOR
from stochastics.gridded.quality import blob_hourly_flags
from stochastics.catalog.blob import (
    BLOB_CODEC_VERSION,
    BLOB_CONTRACT_VERSION,
    BLOB_TEMPERATURE_VERSION,
    BlobIntegrityError,
    BlobProvenance,
    BlobStream,
    ScaledBlock,
    TemperatureLayout,
    add_blob_temperature,
    blob_fingerprint,
    load_blob,
    read_blob_header,
    recode_blob,
    temperature_fingerprint,
    verify_blob,
    write_blob,
    write_blob_stream,
    write_catalog_blob,
)
from stochastics.catalog.inspection import CatalogReader
from stochastics.catalog.temperature import CatalogTemperature
from stochastics.geometry import Grid

PROVENANCE = BlobProvenance(selection="synthetic storms of the codec tests")
GRID = Grid(0.0, 0.0, 4000.0, 4000.0, rows=10, columns=12, crs="EPSG:5070")
CODECS = ("zstd-u16", "zstd-f32")


def _sparse_counts(rng: np.random.Generator, shape: tuple[int, int, int], maximum: int = 4000) -> np.ndarray:
    """Return AORC-like counts: about 90 % of cell-hours zero, wet cells clustered in space and time, up to ``maximum``."""
    steps, rows, columns = shape
    coarse = rng.standard_normal((steps // 4 + 2, rows // 4 + 2, columns // 4 + 2))
    field = np.kron(coarse, np.ones((4, 4, 4)))[:steps, :rows, :columns] + 0.3 * rng.standard_normal(shape)
    wet = field > np.quantile(field, 0.9)
    counts = np.zeros(shape, dtype=np.uint16)
    counts[wet] = np.clip(rng.lognormal(3.0, 1.3, int(wet.sum())), 1, maximum).astype(np.uint16)
    return counts


def _millimetres(counts: np.ndarray) -> np.ndarray:
    """Return the ``legacy-float32`` millimetres of counts: the binary32 value nearest ``k * SCALE_FACTOR``."""
    return (counts.astype(np.float64) * SCALE_FACTOR).astype(np.float32)


def _storms(seed: int = 3) -> list[StormBlock]:
    """Return four storms of millimetre depths on ``GRID``, in catalog order, one of them dry."""
    rng = np.random.default_rng(seed)
    storms = []
    for index, (steps, rows, columns) in enumerate([(12, 6, 8), (9, 10, 12), (5, 4, 4), (12, 6, 8)]):
        counts = _sparse_counts(rng, (steps, rows, columns))
        if index == 2:
            counts[...] = 0
        storms.append(StormBlock(datetime(2015, 12, 7) + timedelta(days=3 * index), _millimetres(counts),
                                 footprint_row=10 - rows, footprint_column=12 - columns, source_row=index,
                                 source_column=index, source_basin_average_depth=10.0 - index, exposure_years=45.915,
                                 source_rank=index))
    return storms


def _write_pair(tmp_path: Path, codec: str, **options: Any) -> tuple[Any, Any]:
    """Write ``_storms`` as float32 and in ``codec``; return both headers."""
    storms = _storms()
    plain = write_blob(tmp_path / "plain.blob", GRID, storms, 45.915, provenance=PROVENANCE, **options)
    packed = write_blob(tmp_path / f"{codec}.blob", GRID, storms, 45.915, provenance=PROVENANCE, codec=codec,
                        **options)
    return plain, packed


def _document(path: Path) -> dict[str, Any]:
    """Return a blob's header object."""
    data = path.read_bytes()
    return json.loads(data[16:16 + struct.unpack_from("<I", data, 8)[0]])


def _bits(array: np.ndarray) -> bytes:
    """Return the raw bytes of a float32 array (bit patterns, so NaN and -0.0 compare exactly)."""
    return np.ascontiguousarray(array, dtype="<f4").tobytes()


@pytest.mark.parametrize("codec", CODECS)
def test_compressed_round_trip_is_bit_identical_with_equal_fingerprints(tmp_path: Path, codec: str) -> None:
    """Every block reads back bit for bit through every reader, and every fingerprint equals the float32 blob's."""
    # Arrange
    options = {"nominal_occurrence": np.arange(120.0).reshape((10, 12)), "data_valid": np.eye(10, 12, dtype=bool)}
    # Act
    plain, packed = _write_pair(tmp_path, codec, **options)
    path = tmp_path / f"{codec}.blob"
    # Assert
    assert (plain.version, plain.codec) == (BLOB_CONTRACT_VERSION, "float32")
    assert (packed.version, packed.codec) == (BLOB_CODEC_VERSION, codec)
    assert packed.content_fingerprint == plain.content_fingerprint
    assert read_blob_header(path).storms == packed.storms
    assert verify_blob(path).content_fingerprint == blob_fingerprint(path) == plain.content_fingerprint
    document = _document(path)
    assert document["version"] == "3.0" and document["codec"] == codec
    assert all(("scale" in entry) == (codec == "zstd-u16") and entry["encoded_bytes"] > 0
               for entry in document["storms"])
    assert (tmp_path / f"{codec}.blob").stat().st_size < (tmp_path / "plain.blob").stat().st_size
    eager, _, valid = load_blob(tmp_path / "plain.blob")
    for loaded in (load_blob(path), load_blob(path, mapped=True)):
        catalog, entries, mask = loaded
        assert catalog.content_fingerprint == eager.content_fingerprint
        assert catalog.rainfall_fingerprint == eager.rainfall_fingerprint
        assert entries == list(packed.storms) and np.array_equal(mask, valid)
        for ours, theirs in zip(catalog.storms, eager.storms, strict=True):
            assert _bits(ours.block) == _bits(theirs.block) and not ours.block.flags.writeable
    deepest, _, _ = load_blob(path, top=2)
    assert deepest.content_fingerprint == load_blob(tmp_path / "plain.blob", top=2)[0].content_fingerprint
    streamed = [(storm, _bits(block)) for storm, block in BlobStream(path, verify=True).blocks()]
    assert [block for _, block in streamed] == [_bits(storm.block) for storm in eager.storms]


def test_zstd_u16_records_the_scale_and_decodes_by_the_literal_formula(tmp_path: Path) -> None:
    """The derived scale of millimetre depths is the AORC scale factor, and decoding is counts * float32(scale)."""
    # Arrange
    _, packed = _write_pair(tmp_path, "zstd-u16")
    counts = np.arange(65536, dtype=np.uint16)
    # Act
    scales = [storm.scale for storm in packed.storms]
    # Assert
    assert scales == [float(np.float32(SCALE_FACTOR))] * 2 + [1.0, float(np.float32(SCALE_FACTOR))]  # storm 2 is dry
    for scale in (SCALE_FACTOR, 0.25, 1.0 / 25.4, 3.0e-7):
        expected = counts.astype(np.float32) * np.float32(scale)
        assert _bits(blob_module._scaled(counts, scale)) == _bits(expected)


@pytest.mark.parametrize(("low", "scale"), [(1, SCALE_FACTOR), (65, SCALE_FACTOR), (200, 0.01), (1080, 0.25)])
def test_the_derived_scale_is_found_when_the_smallest_count_is_large(low: int, scale: float) -> None:
    """Without a caller's scale, the scale of counts from ``low`` upward is derived exactly (or refused, never rounded)."""
    # Arrange
    counts = np.random.default_rng(low).integers(low, low + 3000, 500).astype(np.uint16)
    values = counts.astype(np.float32) * np.float32(scale)
    # Act
    derived_counts, derived_scale = blob_module._exact_counts(values, None, "Storm 0")
    # Assert
    assert _bits(blob_module._scaled(derived_counts, derived_scale)) == _bits(values)


def test_write_catalog_blob_compresses_with_the_catalog_fingerprint(tmp_path: Path) -> None:
    """A loaded catalog written compressed, with the caller's scale, names the same catalog and loads back equal."""
    # Arrange
    plain = write_blob(tmp_path / "plain.blob", GRID, _storms(), 45.915, provenance=PROVENANCE)
    catalog, entries, _ = load_blob(tmp_path / "plain.blob")
    # Act
    packed = write_catalog_blob(catalog, tmp_path / "packed.blob", provenance=PROVENANCE, codec="zstd-u16",
                                scale=SCALE_FACTOR, source_ranks=[entry.source_rank for entry in entries])
    loaded, _, _ = load_blob(tmp_path / "packed.blob")
    # Assert
    assert packed.content_fingerprint == plain.content_fingerprint == catalog.content_fingerprint
    assert loaded.content_fingerprint == catalog.content_fingerprint
    assert {storm.scale for storm in packed.storms} == {float(np.float32(SCALE_FACTOR))}


def _inches(storms: list[StormBlock]) -> list[StormBlock]:
    """Return the storms with stormhub-compatible inch depths ``float32(mm / 25.4)``, not counts times one scale."""
    return [StormBlock(storm.storm_date, (storm.block.astype(np.float64) / 25.4).astype(np.float32),
                       storm.footprint_row, storm.footprint_column, storm.source_row, storm.source_column,
                       storm.source_basin_average_depth, storm.exposure_years, source_rank=storm.source_rank)
            for storm in storms]


def _refused(tmp_path: Path, storms: list[StormBlock], match: str, **options: Any) -> None:
    """Writing the storms in zstd-u16 raises ValueError matching ``match`` and leaves no file behind."""
    with pytest.raises(ValueError, match=match):
        write_blob(tmp_path / "refused.blob", GRID, storms, 45.915, provenance=PROVENANCE, codec="zstd-u16",
                   **options)
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("case", ["inches", "nan", "negative_zero", "beyond_uint16", "wrong_scale"])
def test_a_block_that_is_not_counts_times_a_scale_is_refused(tmp_path: Path, case: str) -> None:
    """No silent loss: zstd-u16 refuses, naming the storm, any block its counts and scale cannot reproduce."""
    # Arrange
    storms = _storms()
    options: dict[str, Any] = {}
    if case == "inches":
        storms = _inches(storms)
    else:
        block = storms[1].block.copy()
        if case == "nan":
            block[0, 0, 0] = np.nan
        elif case == "negative_zero":
            block[0, 0, 0] = -0.0
        elif case == "beyond_uint16":
            block[0, 0, 0] = np.float32(70000.0) * np.float32(SCALE_FACTOR)
        else:
            options["scale"] = 0.3
        storms[1] = StormBlock(storms[1].storm_date, block, storms[1].footprint_row, storms[1].footprint_column,
                               storms[1].source_row, storms[1].source_column, storms[1].source_basin_average_depth,
                               storms[1].exposure_years, source_rank=1)
    message = r"Storm 0 \(2015-12-07T00:00:00\) cannot be stored with the zstd-u16 codec" if case in (
        "inches", "wrong_scale") else r"Storm 1 \(2015-12-10T00:00:00\) cannot be stored with the zstd-u16 codec"
    # Act and Assert
    _refused(tmp_path, storms, message, **options)


def test_inch_depths_compress_losslessly_as_raw_float32(tmp_path: Path) -> None:
    """zstd-f32 stores any float32 block, so stormhub-compatible inches round trip with their fingerprint."""
    # Arrange
    storms = _inches(_storms())
    # Act
    plain = write_blob(tmp_path / "plain.blob", GRID, storms, 45.915, provenance=PROVENANCE)
    packed = write_blob(tmp_path / "packed.blob", GRID, storms, 45.915, provenance=PROVENANCE, codec="zstd-f32")
    # Assert
    assert packed.content_fingerprint == plain.content_fingerprint == verify_blob(tmp_path / "packed.blob").content_fingerprint
    for ours, theirs in zip(load_blob(tmp_path / "packed.blob")[0].storms, load_blob(tmp_path / "plain.blob")[0].storms):
        assert _bits(ours.block) == _bits(theirs.block)


def test_a_scaled_block_is_stored_as_given_and_checked(tmp_path: Path) -> None:
    """A stream may pass each storm's own counts and scale; counts that do not reproduce the block are refused."""
    # Arrange
    rng = np.random.default_rng(11)
    counts = _sparse_counts(rng, (6, 4, 5))
    block = counts.astype(np.float32) * np.float32(0.01)
    entry = blob_module.BlobStorm(datetime(2020, 5, 1), 1.0, 30.0, 1.0, 0, 0, 0, 0, 6, 4, 5, 0)
    stream = {"grid": GRID, "storms": [entry], "record_years": 30.0, "provenance": PROVENANCE, "codec": "zstd-u16"}
    # Act
    header = write_blob_stream(tmp_path / "given.blob", blocks=[ScaledBlock(block, counts, 0.01)], **stream)
    wrong = counts.copy()
    wrong[0, 0, 0] += 1
    # Assert
    assert header.storms[0].scale == float(np.float32(0.01))
    assert _bits(load_blob(tmp_path / "given.blob")[0].storms[0].block) == _bits(block)
    with pytest.raises(ValueError, match=r"Storm 0 \(2020-05-01T00:00:00\).*do not reproduce its float32 block"):
        write_blob_stream(tmp_path / "wrong.blob", blocks=[ScaledBlock(block, wrong, 0.01)], **stream)
    with pytest.raises(ValueError, match="only the zstd-u16 codec"):
        write_blob_stream(tmp_path / "plain.blob", blocks=[ScaledBlock(block, counts, 0.01)],
                          **{**stream, "codec": "float32"})
    assert sorted(path.name for path in tmp_path.iterdir()) == ["given.blob"]


def test_codec_arguments_are_checked(tmp_path: Path) -> None:
    """An unknown codec, or a scale without zstd-u16, is refused before anything is written."""
    for options, match in (({"codec": "zstd"}, "codec must be one of"),
                           ({"codec": "zstd-f32", "scale": 0.1}, "only to the zstd-u16 codec"),
                           ({"codec": "zstd-u16", "scale": 0.0}, "positive")):
        with pytest.raises(ValueError, match=match):
            write_blob(tmp_path / "x.blob", GRID, _storms(), 45.915, provenance=PROVENANCE, **options)
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("name", ["interop-two-storm", "synthetic-six-storm", "synthetic-forty-storm"])
def test_float32_output_and_recoding_keep_the_committed_bytes(tmp_path: Path, name: str) -> None:
    """The default (and explicit float32) writer reproduces each committed 1.2 blob, also after a compressed trip."""
    # Arrange
    source = CATALOG_FIXTURES / f"{name}.stormcat"
    header = read_blob_header(source)
    catalog, entries, _ = load_blob(source)
    ranks = [entry.source_rank for entry in entries]
    # Act
    write_catalog_blob(catalog, tmp_path / "default.blob", provenance=BlobProvenance(**header.provenance),
                       source_ranks=ranks)
    write_catalog_blob(catalog, tmp_path / "explicit.blob", provenance=BlobProvenance(**header.provenance),
                       source_ranks=ranks, codec="float32")
    packed = recode_blob(source, tmp_path / "packed.blob", codec="zstd-f32")
    restored = recode_blob(tmp_path / "packed.blob", tmp_path / "restored.blob", codec="float32")
    # Assert
    expected = source.read_bytes()
    assert (tmp_path / "default.blob").read_bytes() == expected
    assert (tmp_path / "explicit.blob").read_bytes() == expected
    assert (tmp_path / "restored.blob").read_bytes() == expected
    assert packed.content_fingerprint == restored.content_fingerprint == header.content_fingerprint


def test_a_reader_of_major_versions_1_and_2_refuses_a_compressed_blob(tmp_path: Path,
                                                                     monkeypatch: pytest.MonkeyPatch) -> None:
    """The codec is versioned as major 3, so an older reader refuses it loudly instead of misreading it."""
    # Arrange
    _write_pair(tmp_path, "zstd-u16")
    monkeypatch.setattr(blob_module, "_READABLE_MAJORS", ("1", "2"))
    # Act and Assert
    with pytest.raises(ValueError, match=r"contract version '3\.0'.*major version"):
        read_blob_header(tmp_path / "zstd-u16.blob")
    read_blob_header(tmp_path / "plain.blob")


def test_a_damaged_frame_is_refused(tmp_path: Path) -> None:
    """A changed byte inside a frame fails its checksum or the content fingerprint; it never reads as data."""
    # Arrange
    _, packed = _write_pair(tmp_path, "zstd-u16")
    path = tmp_path / "zstd-u16.blob"
    data = bytearray(path.read_bytes())
    storm = packed.storms[1]
    data[packed.payload_offset + storm.block_offset + storm.encoded_bytes // 2] ^= 0x5A
    path.write_bytes(bytes(data))
    # Act and Assert
    for read in (verify_blob, load_blob, lambda target: list(BlobStream(target, verify=True).blocks())):
        with pytest.raises(BlobIntegrityError):
            read(path)


def test_streaming_decodes_one_block_at_a_time(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """BlobStream decodes a storm only when its turn comes, into one reused buffer."""
    # Arrange
    _write_pair(tmp_path, "zstd-u16", data_valid=np.ones((10, 12), dtype=bool))
    decoded: list[int] = []
    original = blob_module._decode_frame

    def counting(*arguments: Any, **options: Any) -> np.ndarray:
        decoded.append(arguments[3])
        return original(*arguments, **options)

    monkeypatch.setattr(blob_module, "_decode_frame", counting)
    yielded: list[np.ndarray] = []
    # Act
    for index, (storm, block) in enumerate(BlobStream(tmp_path / "zstd-u16.blob", verify=True).blocks()):
        # Assert: exactly this storm's frame has been decoded, and nothing ahead of it
        assert decoded == [entry.value_count for entry in read_blob_header(tmp_path / "zstd-u16.blob").storms[:index + 1]]
        assert block.shape == storm.shape and not block.flags.writeable
        yielded.append(block)
    assert all(np.shares_memory(yielded[0], block) for block in yielded[1:])


def test_single_storm_reads_of_a_compressed_blob_equal_the_float32_reads(tmp_path: Path) -> None:
    """The inspection reader, the hourly flags and the catalog diagnostics read compressed blocks bit for bit."""
    # Arrange
    _write_pair(tmp_path, "zstd-u16", data_valid=np.ones((10, 12), dtype=bool))
    plain = CatalogReader(tmp_path / "plain.blob", depth_units="mm")
    packed = CatalogReader(tmp_path / "zstd-u16.blob", depth_units="mm")
    # Act and Assert
    plain_row, packed_row = plain.storm_page(limit=1)[0], packed.storm_page(limit=1)[0]
    assert "encoded_bytes" not in plain_row and "scale" not in plain_row
    assert packed_row["encoded_bytes"] > 0 and packed_row["scale"] == float(np.float32(SCALE_FACTOR))
    for index in range(4):
        storm = plain.storm(index)
        assert _bits(packed.frame(index, storm.steps - 1)) == _bits(plain.frame(index, storm.steps - 1))
        assert _bits(packed.cell_series(index, 1, 2)) == _bits(plain.cell_series(index, 1, 2))
        assert np.array_equal(packed.accumulated(index), plain.accumulated(index))
        coordinates = [(0, 0), (storm.rows - 1, storm.columns - 1), (1, 1)]
        for mode, frame in (("step", 0), ("accumulated", storm.steps - 1), ("total", None)):
            ours = packed.pixels(index, coordinates, mode=mode, frame_index=frame)["depths"]
            theirs = plain.pixels(index, coordinates, mode=mode, frame_index=frame)["depths"]
            assert ours.tobytes() == theirs.tobytes()
        ours, theirs = packed.display_summary(index), plain.display_summary(index)
        assert ours["display_step_mean"].tobytes() == theirs["display_step_mean"].tobytes()
        assert ours["display_total_maximum"] == theirs["display_total_maximum"]
    flags = [blob_hourly_flags(tmp_path / name, threshold_in=1.0) for name in ("plain.blob", "zstd-u16.blob")]
    assert flags[0].flags == flags[1].flags and flags[0].flags
    weights = np.zeros((10, 12))
    weights[6:, 8:] = 1.0  # cells inside every footprint
    diagnostics = [catalog_storm_diagnostics(tmp_path / name, grid=GRID, weights=weights, basin_fingerprint="basin",
                                             depth_unit="mm", duration_h=3) for name in ("plain.blob", "zstd-u16.blob")]
    assert diagnostics[0] == diagnostics[1] and [row["status"] for row in diagnostics[0]].count("ok") == 3


def _temperature(storms: list[StormBlock]) -> list[np.ndarray]:
    """Return one kelvin block per storm: daily means (inexact, one NaN) and one block of exact quarter kelvins."""
    blocks = []
    for index, storm in enumerate(storms):
        rows, columns = storm.block.shape[1:]
        values = 270.0 + np.arange(3 * rows * columns, dtype=np.float64).reshape((3, rows, columns)) / 24.0
        if index == 0:
            values[0, 0, 0] = np.nan
        if index == 1:
            values = 270.0 + np.arange(3 * rows * columns, dtype=np.float64).reshape((3, rows, columns)) / 4.0
        blocks.append(values)
    return blocks


def test_temperature_blob_compresses_losslessly_with_its_fingerprints(tmp_path: Path) -> None:
    """A 2.0 blob recoded, or written compressed, keeps every kelvin bit and both fingerprints."""
    # Arrange
    storms = _storms()
    plain = write_blob(tmp_path / "plain.blob", GRID, storms, 45.915, provenance=PROVENANCE)
    layout = TemperatureLayout(antecedent_hours=6, days=3, storm_days=(3, 3, 3, 3))
    common = {"provenance": PROVENANCE, "temperature": layout}
    # Act
    warm = write_blob_stream(tmp_path / "warm.blob", GRID, plain.storms, [storm.block for storm in storms], 45.915,
                             temperature_blocks=_temperature(storms), **common)
    packed = write_blob_stream(tmp_path / "packed.blob", GRID, plain.storms, [storm.block for storm in storms],
                               45.915, temperature_blocks=_temperature(storms), codec="zstd-u16", **common)
    recoded = recode_blob(tmp_path / "warm.blob", tmp_path / "recoded.blob", codec="zstd-u16")
    restored = recode_blob(tmp_path / "recoded.blob", tmp_path / "restored.blob", codec="float32")
    # Assert
    assert (warm.version, packed.version, restored.version) == (BLOB_TEMPERATURE_VERSION, "3.0",
                                                                BLOB_TEMPERATURE_VERSION)
    assert [entry.codec for entry in packed.temperature.storms] == ["zstd-f32", "zstd-u16", "zstd-f32", "zstd-f32"]
    assert packed.temperature.storms[1].scale == 0.25
    for header in (packed, recoded, restored):
        assert header.content_fingerprint == warm.content_fingerprint
        assert header.temperature.fingerprint == warm.temperature.fingerprint
    assert (tmp_path / "restored.blob").read_bytes() == (tmp_path / "warm.blob").read_bytes()
    assert (tmp_path / "recoded.blob").read_bytes() == (tmp_path / "packed.blob").read_bytes()
    for name in ("packed.blob", "recoded.blob"):
        assert verify_blob(tmp_path / name).temperature.fingerprint == warm.temperature.fingerprint
        assert temperature_fingerprint(tmp_path / name) == warm.temperature.fingerprint
        ours, theirs = CatalogTemperature.from_blob(tmp_path / name), CatalogTemperature.from_blob(tmp_path / "warm.blob")
        assert ours.fingerprint == theirs.fingerprint
        for index in range(4):
            assert _bits(ours.block(index)) == _bits(theirs.block(index))
    recode_blob(tmp_path / "plain.blob", tmp_path / "plain-packed.blob", codec="zstd-u16")
    with pytest.raises(ValueError, match=r"compressed \(zstd-u16\) blob; add the temperature to its float32 form"):
        add_blob_temperature(tmp_path / "plain-packed.blob", tmp_path / "again.blob", layout, _temperature(storms))


def test_compression_ratio_of_a_sparse_catalog(tmp_path: Path) -> None:
    """Report the size of a compressed catalog of AORC-like storms against float32 (about 90 % of cell-hours dry)."""
    # Arrange
    rng = np.random.default_rng(2026)
    storms = [StormBlock(datetime(2000, 1, 1) + timedelta(days=5 * index), _millimetres(_sparse_counts(rng, (72, 64, 80))),
                         0, 0, 10, 10, 50.0, 45.915, source_rank=index) for index in range(8)]
    grid = Grid(0.0, 0.0, 4000.0, 4000.0, rows=64, columns=80, crs="EPSG:5070")
    # Act
    sizes = {}
    for codec in ("float32", *CODECS):
        path = tmp_path / f"{codec}.blob"
        header = write_blob(path, grid, storms, 45.915, provenance=PROVENANCE, codec=codec)
        sizes[codec] = (path.stat().st_size, header.content_fingerprint)
    # Assert
    assert len({fingerprint for _, fingerprint in sizes.values()}) == 1
    ratios = {codec: sizes["float32"][0] / sizes[codec][0] for codec in CODECS}
    print(f"\nfloat32 {sizes['float32'][0]:,} bytes; " + "; ".join(
        f"{codec} {sizes[codec][0]:,} bytes ({ratio:.1f}x smaller)" for codec, ratio in ratios.items()))
    assert ratios["zstd-u16"] > 15.0 and ratios["zstd-f32"] > 10.0


def _counting_decodes(monkeypatch: pytest.MonkeyPatch) -> list[int]:
    """Count every frame decode (its value count) from now on."""
    decoded: list[int] = []
    original = blob_module._decode_frame

    def counting(*arguments: Any, **options: Any) -> np.ndarray:
        decoded.append(arguments[3])
        return original(*arguments, **options)

    monkeypatch.setattr(blob_module, "_decode_frame", counting)
    return decoded


@pytest.mark.parametrize("codec", CODECS)
def test_a_mapped_load_of_a_compressed_blob_reads_its_storms_on_demand(tmp_path: Path, codec: str,
                                                                      monkeypatch: pytest.MonkeyPatch) -> None:
    """``load_blob(mapped=True)`` decodes each block once to verify, keeps none, and decodes a storm when it is read; with
    the verified fingerprint it decodes nothing to load. Every value and fingerprint is the resident load's."""
    # Arrange
    plain, packed = _write_pair(tmp_path, codec, data_valid=np.eye(10, 12, dtype=bool))
    path = tmp_path / f"{codec}.blob"
    resident, entries, valid = load_blob(path)
    decoded = _counting_decodes(monkeypatch)
    # Act
    catalog, mapped_entries, mapped_valid = load_blob(path, mapped=True)
    at_load = len(decoded)
    blocks = [_bits(storm.block) for storm in catalog.storms]
    trusted, _, _ = load_blob(path, mapped=True, verified_fingerprint=packed.content_fingerprint, decoded_cache_bytes=0)
    at_trusted_load = len(decoded)
    again = [_bits(storm.block) for storm in trusted.storms] + [_bits(storm.block) for storm in trusted.storms]
    # Assert
    assert at_load == len(packed.storms) and all(storm.is_on_demand for storm in catalog.storms)
    assert len(decoded) == at_trusted_load + 2 * len(packed.storms)  # a cache of 0 bytes decodes on every read
    assert at_trusted_load == len(packed.storms) * 2  # the trusted load decoded nothing; the reads above, one each
    assert blocks == [_bits(storm.block) for storm in resident.storms] == again[:len(blocks)]
    assert catalog.content_fingerprint == trusted.content_fingerprint == resident.content_fingerprint
    assert catalog.rainfall_fingerprint == resident.rainfall_fingerprint
    assert mapped_entries == entries and np.array_equal(mapped_valid, valid)
    assert not catalog.storms[0].block.flags.writeable and catalog.storms[0].block_bytes == resident.storms[0].block_bytes
    deepest, _, _ = load_blob(path, mapped=True, top=2)
    assert all(storm.is_on_demand for storm in deepest.storms)
    assert deepest.content_fingerprint == load_blob(tmp_path / "plain.blob", top=2)[0].content_fingerprint


def test_an_on_demand_storm_refuses_a_damaged_frame_when_it_is_read(tmp_path: Path) -> None:
    """A trusted on-demand load decodes nothing, so a damaged frame is caught by its checksum when its storm is read."""
    # Arrange
    _, packed = _write_pair(tmp_path, "zstd-u16", data_valid=np.ones((10, 12), dtype=bool))
    path = tmp_path / "zstd-u16.blob"
    data = bytearray(path.read_bytes())
    storm = packed.storms[1]
    data[packed.payload_offset + storm.block_offset + storm.encoded_bytes // 2] ^= 0x5A
    path.write_bytes(bytes(data))
    # Act
    catalog, _, _ = load_blob(path, mapped=True, verified_fingerprint=packed.content_fingerprint)
    # Assert
    assert _bits(catalog.storms[0].block)  # an intact frame reads
    with pytest.raises(BlobIntegrityError):
        catalog.storms[1].block
    with pytest.raises(BlobIntegrityError):
        load_blob(path, mapped=True)


def test_compressed_temperature_is_read_on_demand_with_the_float32_values(tmp_path: Path,
                                                                           monkeypatch: pytest.MonkeyPatch) -> None:
    """``CatalogTemperature.from_blob`` of a compressed blob decodes no block until one is read, and attaches the same
    working-unit values and fingerprint as the float32 blob."""
    # Arrange
    storms = _storms()
    plain = write_blob(tmp_path / "plain.blob", GRID, storms, 45.915, provenance=PROVENANCE)
    layout = TemperatureLayout(antecedent_hours=6, days=3, storm_days=(3, 3, 3, 3))
    kelvin = [np.nan_to_num(block, nan=271.0) for block in _temperature(storms)]
    for name, codec in (("warm.blob", "float32"), ("packed.blob", "zstd-u16")):
        write_blob_stream(tmp_path / name, GRID, plain.storms, [storm.block for storm in storms], 45.915,
                          provenance=PROVENANCE, temperature=layout, temperature_blocks=kelvin, codec=codec)
    decoded = _counting_decodes(monkeypatch)
    # Act
    ours = CatalogTemperature.from_blob(tmp_path / "packed.blob", verify=False)
    before = len(decoded)
    theirs = CatalogTemperature.from_blob(tmp_path / "warm.blob")
    catalog, _, _ = load_blob(tmp_path / "plain.blob")
    attached = ours.attach(catalog, "USCustomary")
    # Assert
    assert before == 0 and ours.fingerprint == theirs.fingerprint
    for index in range(4):
        assert _bits(ours.block(index)) == _bits(theirs.block(index))
    assert attached.content_fingerprint == theirs.attach(catalog, "USCustomary").content_fingerprint
    assert _bits(attached.storms[2].temperature_block) == _bits(theirs.attach(catalog, "USCustomary").storms[2].temperature_block)


def test_on_demand_storms_refuse_a_replaced_file_and_a_frame_without_a_checksum(tmp_path: Path) -> None:
    """An on-demand storm reads only the file it was loaded from (a file replaced since is refused), and a frame without
    a zstd content checksum is refused."""
    import os

    import zstandard

    # Arrange
    _, packed = _write_pair(tmp_path, "zstd-f32", data_valid=np.ones((10, 12), dtype=bool))
    path = tmp_path / "zstd-f32.blob"
    catalog, _, _ = load_blob(path, mapped=True)
    expected = _bits(catalog.storms[1].block)
    replacement = tmp_path / "other.blob"
    write_blob(replacement, GRID, _storms(seed=4), 45.915, provenance=PROVENANCE, codec="zstd-f32",
               data_valid=np.ones((10, 12), dtype=bool))
    # Act and Assert
    os.replace(replacement, path)
    with pytest.raises(BlobIntegrityError, match="changed since it was loaded"):
        catalog.storms[2].block
    assert _bits(catalog.storms[1].block) == expected  # a block cached before the change stays the one loaded
    plain = zstandard.ZstdCompressor(write_checksum=False).compress(np.arange(6, dtype="<f4").tobytes())
    with pytest.raises(BlobIntegrityError, match="checksum"):
        blob_module._decode_frame(plain, "zstd-f32", None, 6, None, "A frame")


def test_the_decoded_cache_keeps_at_most_its_capacity_and_pickles_empty(tmp_path: Path) -> None:
    """The cache drops the least recently used blocks beyond its capacity, keeps none larger than it, and a compressed
    blob's on-demand temperature pickles (its cache rebuilt empty)."""
    import pickle

    # Arrange
    _, packed = _write_pair(tmp_path, "zstd-u16", data_valid=np.ones((10, 12), dtype=bool))
    path = tmp_path / "zstd-u16.blob"
    largest = max(storm.block_bytes for storm in packed.storms)
    catalog, _, _ = load_blob(path, mapped=True, verified_fingerprint=packed.content_fingerprint,
                              decoded_cache_bytes=largest)
    cache = catalog.storms[0]._lazy._cache
    # Act
    for storm in catalog.storms:
        storm.block
    held = cache._held
    catalog.storms[-1].block  # the last storm read is still cached
    # Assert
    assert held <= largest and cache.decodes == len(catalog.storms)
    storms = _storms()
    layout = TemperatureLayout(antecedent_hours=6, days=3, storm_days=(3, 3, 3, 3))
    plain = write_blob(tmp_path / "plain2.blob", GRID, storms, 45.915, provenance=PROVENANCE)
    write_blob_stream(tmp_path / "warm.blob", GRID, plain.storms, [storm.block for storm in storms], 45.915,
                      provenance=PROVENANCE, temperature=layout, codec="zstd-u16",
                      temperature_blocks=[np.nan_to_num(block, nan=271.0) for block in _temperature(storms)])
    temperature = CatalogTemperature.from_blob(tmp_path / "warm.blob")
    copy = pickle.loads(pickle.dumps(temperature))
    assert all(_bits(copy.block(index)) == _bits(temperature.block(index)) for index in range(4))


def test_a_frame_region_with_bytes_after_its_frame_is_refused() -> None:
    """An encoded region is exactly one zstd frame: trailing bytes are refused."""
    # Arrange
    import zstandard

    values = np.arange(6, dtype="<f4")
    frame = zstandard.ZstdCompressor(level=9, write_checksum=True, write_content_size=True).compress(values.tobytes())
    # Act and Assert
    assert np.array_equal(blob_module._decode_frame(frame, "zstd-f32", None, 6, None, "A block"), values)
    with pytest.raises(BlobIntegrityError, match="exactly one valid zstd frame"):
        blob_module._decode_frame(frame + b"\x00\x01", "zstd-f32", None, 6, None, "A block")


def _reused_buffer_blocks(blocks: list[np.ndarray]) -> Any:
    """Yield every block through one buffer the source overwrites for the next storm, as ``BlobStream`` does."""
    buffer = np.empty(max(block.size for block in blocks), dtype="<f4")
    for block in blocks:
        view = buffer[:block.size].reshape(block.shape)
        view[...] = block
        yield view


@pytest.mark.parametrize("codec", CODECS)
def test_the_threaded_writer_writes_the_bytes_of_one_block_at_a_time(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                                     codec: str) -> None:
    """One encoding thread and four write the same file byte for byte from a source that reuses one buffer."""
    # Arrange
    storms = _storms()
    plain = write_blob(tmp_path / "plain.blob", GRID, storms, 45.915, provenance=PROVENANCE)
    blocks = [np.asarray(storm.block, dtype="<f4") for storm in storms]
    written = {}
    # Act
    for workers in (1, 4):
        monkeypatch.setattr(blob_module, "_ENCODE_WORKERS", workers)
        path = tmp_path / f"{workers}.blob"
        write_blob_stream(path, GRID, plain.storms, _reused_buffer_blocks(blocks), 45.915, provenance=PROVENANCE, codec=codec)
        written[workers] = path.read_bytes()
    # Assert
    assert written[1] == written[4]
    for ours, theirs in zip(load_blob(tmp_path / "4.blob")[0].storms, storms, strict=True):
        assert _bits(ours.block) == _bits(theirs.block)


def test_the_threaded_writer_raises_errors_in_catalog_order(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A storm whose block cannot be read and an earlier one that cannot be encoded fail in catalog order."""
    # Arrange
    monkeypatch.setattr(blob_module, "_ENCODE_WORKERS", 4)
    storms = _storms()
    plain = write_blob(tmp_path / "plain.blob", GRID, storms, 45.915, provenance=PROVENANCE)
    blocks = [np.asarray(storm.block, dtype="<f4") for storm in storms]

    def source(bad_encoding: int, bad_read: int) -> Any:
        for index, block in enumerate(blocks):
            if index == bad_read:
                raise RuntimeError(f"storm {index} could not be read")
            # values no float32 scale reproduces as counts: refused by the zstd-u16 encoder on its worker thread
            yield np.random.default_rng(index).uniform(0.1, 9.0, block.shape).astype("<f4") if index == bad_encoding else block

    # Act and Assert: storm 1's encoding error comes before storm 2's read error, and storm 2's alone surfaces as such
    with pytest.raises(ValueError, match="Storm 1 "):
        write_blob_stream(tmp_path / "a.blob", GRID, plain.storms, source(1, 2), 45.915, provenance=PROVENANCE, codec="zstd-u16")
    with pytest.raises(RuntimeError, match="storm 2 could not be read"):
        write_blob_stream(tmp_path / "b.blob", GRID, plain.storms, source(-1, 2), 45.915, provenance=PROVENANCE, codec="zstd-u16")


def test_the_threaded_writer_refuses_a_scaled_block_that_is_not_contiguous(tmp_path: Path) -> None:
    """A ScaledBlock whose block is not C-contiguous is refused, as the one-block-at-a-time writer refused it."""
    # Arrange
    rng = np.random.default_rng(12)
    counts = _sparse_counts(rng, (6, 4, 5))
    block = counts.astype(np.float32) * np.float32(0.01)
    scaled = ScaledBlock(block, counts, 0.01)
    object.__setattr__(scaled, "block", np.asfortranarray(block))
    entry = blob_module.BlobStorm(datetime(2020, 5, 1), 1.0, 30.0, 1.0, 0, 0, 0, 0, 6, 4, 5, 0)
    stream = {"grid": GRID, "storms": [entry], "record_years": 30.0, "provenance": PROVENANCE, "codec": "zstd-u16"}
    # Act and Assert
    with pytest.raises(ValueError, match="not 120 contiguous little-endian float32 values"):
        write_blob_stream(tmp_path / "loose.blob", blocks=[scaled], **stream)
