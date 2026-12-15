"""The streaming blob normalizer: ``normalize_blob`` writes the blob of ``normalize_catalog``'s catalog."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

import numpy as np
import pytest

from stochastics.gridded.assemble import StormBlock
from stochastics.catalog.blob import (
    BlobProvenance,
    TemperatureLayout,
    load_blob,
    read_blob_header,
    recode_blob,
    temperature_fingerprint,
    write_blob,
    write_blob_stream,
)
from stochastics.geometry import Grid
from stochastics.normalization import (
    NormalGrid,
    NormalizationApplicationError,
    normalize_blob,
    normalize_catalog,
)

PROVENANCE = BlobProvenance(selection="the normalization fixture")


def _source(tmp_path: Path, temperature: bool = True) -> Path:
    """Write a two-storm 3 x 4 blob (version 2.0 with temperature by default) and return its path."""
    grid = Grid(10.0, 20.0, 4.0, 4.0, rows=3, columns=4, crs="EPSG:5070")
    first = StormBlock(datetime(2015, 12, 7), (0.25 * np.arange(1, 13, dtype=np.float32)).reshape((2, 2, 3)),
                       footprint_row=0, footprint_column=1, source_row=2, source_column=3,
                       source_basin_average_depth=15.91, exposure_years=45.915)
    second = StormBlock(datetime(2016, 1, 2), np.array([[[1.5, 2.5]]], dtype=np.float32), footprint_row=1,
                        footprint_column=0, source_row=0, source_column=0, source_basin_average_depth=3.5)
    plain = write_blob(tmp_path / "plain.blob", grid, [first, second], 45.915, provenance=PROVENANCE,
                       time_separation_hours=24.0)
    if not temperature:
        return tmp_path / "plain.blob"
    blocks = [first.block, second.block]
    kelvin = [270.0 + np.arange(18, dtype=np.float64).reshape((3, 2, 3)) / 8.0,
              280.0 + np.arange(4, dtype=np.float64).reshape((2, 1, 2)) / 4.0]
    write_blob_stream(tmp_path / "warm.blob", grid, plain.storms, blocks, 45.915, provenance=PROVENANCE,
                      time_separation_hours=24.0, temperature=TemperatureLayout(6, 3, (3, 2)),
                      temperature_blocks=kelvin)
    return tmp_path / "warm.blob"


def _normal(catalog_grid: Grid) -> NormalGrid:
    """A positive normal grid on the catalog grid."""
    values = 5.0 + np.arange(catalog_grid.rows * catalog_grid.columns, dtype=np.float64) / 3.0
    return NormalGrid(catalog_grid, values, 72.0, 0.01, "in", source="fixture normal")


@pytest.mark.parametrize("direction", ["destination_over_source", "source_over_destination"])
@pytest.mark.parametrize("temperature", [True, False])
def test_the_streamed_blob_loads_to_the_in_memory_normalized_catalog(tmp_path: Path, direction: str,
                                                                     temperature: bool) -> None:
    source = _source(tmp_path, temperature)
    catalog, _, _ = load_blob(source)
    normal = _normal(catalog.grid)
    expected = normalize_catalog(catalog, normal, applied_by="stochastics", ratio_direction=direction)
    record = normalize_blob(source, tmp_path / "normalized.blob", normal, applied_by="stochastics",
                            ratio_direction=direction)
    written, _, _ = load_blob(tmp_path / "normalized.blob")
    assert record == expected.record
    assert written.content_fingerprint == expected.catalog.content_fingerprint
    assert written.rainfall_fingerprint == expected.catalog.rainfall_fingerprint
    np.testing.assert_array_equal(written.climatology_adjustment, expected.catalog.climatology_adjustment)
    for left, right in zip(written.storms, expected.catalog.storms, strict=True):
        np.testing.assert_array_equal(left.block, right.block)
    assert (written.arrival_rate, written.arrival_rate_source) == (catalog.arrival_rate, catalog.arrival_rate_source)
    header = read_blob_header(tmp_path / "normalized.blob")
    assert "isopercentile normalization" in header.provenance["selection"]
    if temperature:
        original = read_blob_header(source)
        for storm, a, b in zip(original.storms, original.temperature.storms, header.temperature.storms, strict=True):
            left = np.memmap(source, dtype="<u4", mode="r", offset=original.payload_offset + a.offset,
                             shape=(a.days, storm.rows, storm.columns))
            right = np.memmap(tmp_path / "normalized.blob", dtype="<u4", mode="r",
                              offset=header.payload_offset + b.offset, shape=left.shape)
            np.testing.assert_array_equal(left, right)
            del left, right
        assert temperature_fingerprint(tmp_path / "normalized.blob")


def test_a_compressed_source_normalizes_to_the_float32_sources_catalog(tmp_path: Path) -> None:
    """A version 3.0 (zstd) source is decoded one block at a time and gives the same normalized catalog."""
    source = _source(tmp_path)
    recode_blob(source, tmp_path / "packed.blob", codec="zstd-u16")
    catalog, _, _ = load_blob(source)
    normal = _normal(catalog.grid)
    normalize_blob(source, tmp_path / "from-float32.blob", normal, applied_by="stochastics")
    record = normalize_blob(tmp_path / "packed.blob", tmp_path / "from-packed.blob", normal, applied_by="stochastics")
    ours, theirs = (read_blob_header(tmp_path / name) for name in ("from-packed.blob", "from-float32.blob"))
    assert record.source_catalog_fingerprint == catalog.content_fingerprint
    assert ours.content_fingerprint == theirs.content_fingerprint
    assert ours.temperature.fingerprint == theirs.temperature.fingerprint


def test_a_patch_is_written_into_its_storm_before_the_divide(tmp_path: Path) -> None:
    """Each patched cell-hour takes its written value, then the block is divided; unpatched storms are unchanged."""
    source = _source(tmp_path, temperature=False)
    catalog, _, _ = load_blob(source)
    normal = _normal(catalog.grid)
    plain = normalize_catalog(catalog, normal, applied_by="stochastics").catalog
    patch = {0: (np.array([1]), np.array([0]), np.array([2]), np.array([0.125]))}
    normalize_blob(source, tmp_path / "patched.blob", normal, applied_by="stochastics", patch=patch)
    written, _, _ = load_blob(tmp_path / "patched.blob")
    expected = np.array(plain.storms[0].block, dtype=np.float64)
    footprint = normal.values.reshape(catalog.grid.rows, catalog.grid.columns)[0:2, 1:4]
    expected[1, 0, 2] = np.float32(0.125 / footprint[0, 2])
    np.testing.assert_allclose(written.storms[0].block, expected, rtol=2.0 ** -23)
    np.testing.assert_array_equal(written.storms[1].block, plain.storms[1].block)
    assert "QA/QC patch of 1 cell-hour in 1 storm" in read_blob_header(tmp_path / "patched.blob").provenance["selection"]


@pytest.mark.parametrize("patch, message", [
    ({0: (np.array([2]), np.array([0]), np.array([0]), np.array([1.0]))}, "outside storm 0's block"),
    ({0: (np.array([0]), np.array([0]), np.array([3]), np.array([1.0]))}, "outside storm 0's block"),
    ({5: (np.array([0]), np.array([0]), np.array([0]), np.array([1.0]))}, "storm 5"),
    ({0: (np.array([0]), np.array([0]), np.array([0]), np.array([-1.0]))}, "finite and not negative"),
])
def test_a_patch_off_its_block_or_catalog_is_refused(tmp_path: Path, patch: dict, message: str) -> None:
    source = _source(tmp_path, temperature=False)
    normal = _normal(load_blob(source)[0].grid)
    with pytest.raises(ValueError, match=message):
        normalize_blob(source, tmp_path / "x.blob", normal, applied_by="stochastics", patch=patch)
    assert not (tmp_path / "x.blob").exists()


@pytest.mark.parametrize("temperature", [True, False])
def test_a_compressed_normalized_blob_keeps_the_float32_blobs_catalog(tmp_path: Path, temperature: bool) -> None:
    """``codec="zstd-f32"`` writes the same storms, grids and fingerprints as the float32 blob, in fewer bytes for a dry block."""
    source = _source(tmp_path, temperature)
    normal = _normal(load_blob(source)[0].grid)
    normalize_blob(source, tmp_path / "float32.blob", normal, applied_by="stochastics")
    record = normalize_blob(source, tmp_path / "packed.blob", normal, applied_by="stochastics", codec="zstd-f32")
    plain, packed = (load_blob(tmp_path / name)[0] for name in ("float32.blob", "packed.blob"))
    assert read_blob_header(tmp_path / "packed.blob").codec == "zstd-f32"
    assert record.normalized_catalog_fingerprint == plain.content_fingerprint == packed.content_fingerprint
    np.testing.assert_array_equal(packed.climatology_adjustment, plain.climatology_adjustment)
    for left, right in zip(packed.storms, plain.storms, strict=True):
        np.testing.assert_array_equal(left.block, right.block)


def test_a_normalized_blob_refuses_the_counts_codec(tmp_path: Path) -> None:
    """A divided block is no longer counts times one scale, so ``zstd-u16`` would round it; it is refused."""
    source = _source(tmp_path, temperature=False)
    normal = _normal(load_blob(source)[0].grid)
    with pytest.raises(ValueError, match="zstd-u16"):
        normalize_blob(source, tmp_path / "x.blob", normal, applied_by="stochastics", codec="zstd-u16")


def _uncovered_source(tmp_path: Path, partial: bool = False) -> Path:
    """The fixture's co-catalog with grid cell (0, 1) missing from every day of storm 0's temperature, as the archive
    leaves a cell it never covers; ``partial`` also blanks one day of cell (1, 2), a gap only hourly counts can fill."""
    plain = _source(tmp_path, temperature=False)
    header = read_blob_header(plain)
    catalog = load_blob(plain)[0]
    kelvin = [270.0 + np.arange(18, dtype=np.float64).reshape((3, 2, 3)) / 8.0,
              280.0 + np.arange(4, dtype=np.float64).reshape((2, 1, 2)) / 4.0]
    kelvin[0][:, 0, 0] = np.nan
    if partial:
        kelvin[0][1, 1, 2] = np.nan
    write_blob_stream(tmp_path / "gappy.blob", catalog.grid, header.storms, [s.block for s in catalog.storms], 45.915,
                      provenance=PROVENANCE, time_separation_hours=24.0, temperature=TemperatureLayout(6, 3, (3, 2)),
                      temperature_blocks=kelvin)
    return tmp_path / "gappy.blob"


def _temperatures(path: Path) -> list[np.ndarray]:
    from stochastics.catalog.blob import _temperature_blocks
    header = read_blob_header(path)
    return [np.array(block) for block in _temperature_blocks(path, header)]


def test_a_cell_missing_from_every_day_takes_its_nearest_cell_under_the_hour_day_cell_rule(tmp_path: Path) -> None:
    # Arrange: a co-catalog whose storm 0 lacks one cell on every day, its temperature unfilled
    source = _uncovered_source(tmp_path)
    normal = _normal(load_blob(source)[0].grid)
    before = _temperatures(source)

    # Act
    normalize_blob(source, tmp_path / "kept.blob", normal, applied_by="stochastics")
    normalize_blob(source, tmp_path / "filled.blob", normal, applied_by="stochastics", temperature_gap_fill="hour-day-cell",
                   codec="zstd-f32")

    # Assert: kept as found by default; filled, each day from the nearest covered cell, with the rule recorded
    assert np.isnan(_temperatures(tmp_path / "kept.blob")[0][:, 0, 0]).all()
    filled = _temperatures(tmp_path / "filled.blob")
    assert all(np.isfinite(block).all() for block in filled)
    np.testing.assert_array_equal(filled[0][:, 0, 0], before[0][:, 1, 0])  # (0, 1) and (1, 0) are equally near; the transform takes (1, 0)
    np.testing.assert_array_equal(filled[0][:, 1:, :], before[0][:, 1:, :])
    np.testing.assert_array_equal(filled[1], before[1])
    assert read_blob_header(tmp_path / "filled.blob").temperature.gap_fill == "hour-day-cell"
    assert read_blob_header(tmp_path / "kept.blob").temperature.gap_fill is None


def test_a_gap_on_only_some_days_or_an_unknown_rule_is_refused(tmp_path: Path) -> None:
    source = _uncovered_source(tmp_path, partial=True)
    normal = _normal(load_blob(source)[0].grid)
    with pytest.raises(ValueError, match="some days"):
        normalize_blob(source, tmp_path / "x.blob", normal, applied_by="stochastics", temperature_gap_fill="hour-day-cell")
    with pytest.raises(ValueError, match="temperature_gap_fill"):
        normalize_blob(source, tmp_path / "y.blob", normal, applied_by="stochastics", temperature_gap_fill="nearest")
    assert not (tmp_path / "x.blob").exists() and not (tmp_path / "y.blob").exists()


def test_a_reextracted_temperature_member_replaces_the_sources(tmp_path: Path) -> None:
    # Arrange: the gappy co-catalog, and a filled member of the same layout read again from the archive
    source = _uncovered_source(tmp_path, partial=True)
    normal = _normal(load_blob(source)[0].grid)
    layout = TemperatureLayout(6, 3, (3, 2), gap_fill="hour-day-cell")
    blocks = [np.full((3, 2, 3), 271.0, dtype=np.float32), np.full((2, 1, 2), 281.0, dtype=np.float32)]

    # Act
    normalize_blob(source, tmp_path / "out.blob", normal, applied_by="stochastics", temperature=(layout, blocks))

    # Assert: the rainfall is the plain normalization's; the temperature is the member given, with its rule
    plain = normalize_catalog(load_blob(source)[0], normal, applied_by="stochastics").catalog
    written = load_blob(tmp_path / "out.blob")[0]
    assert written.rainfall_fingerprint == plain.rainfall_fingerprint
    for got, want in zip(_temperatures(tmp_path / "out.blob"), blocks, strict=True):
        np.testing.assert_array_equal(got, want)
    assert read_blob_header(tmp_path / "out.blob").temperature.gap_fill == "hour-day-cell"


def test_a_replacement_member_that_does_not_fit_or_claims_a_fill_it_lacks_or_a_fill_beside_it_is_refused(tmp_path: Path) -> None:
    source = _uncovered_source(tmp_path)
    normal = _normal(load_blob(source)[0].grid)
    blocks = [np.zeros((3, 2, 3), np.float32), np.zeros((2, 1, 2), np.float32)]
    with pytest.raises(ValueError, match="storm days"):
        normalize_blob(source, tmp_path / "x.blob", normal, applied_by="stochastics",
                       temperature=(TemperatureLayout(6, 3, (3, 3)), blocks))
    with pytest.raises(ValueError, match="either"):
        normalize_blob(source, tmp_path / "y.blob", normal, applied_by="stochastics", temperature_gap_fill="hour-day-cell",
                       temperature=(TemperatureLayout(6, 3, (3, 2)), blocks))
    gappy = [np.full((3, 2, 3), np.nan, np.float32), np.zeros((2, 1, 2), np.float32)]
    with pytest.raises(ValueError, match="filled"):
        normalize_blob(source, tmp_path / "z.blob", normal, applied_by="stochastics",
                       temperature=(TemperatureLayout(6, 3, (3, 2), gap_fill="hour-day-cell"), gappy))
    assert not any((tmp_path / name).exists() for name in ("x.blob", "y.blob", "z.blob"))


def test_a_normalized_or_calibrated_source_and_an_overwrite_are_refused(tmp_path: Path) -> None:
    source = _source(tmp_path, temperature=False)
    catalog, _, _ = load_blob(source)
    normal = _normal(catalog.grid)
    with pytest.raises(ValueError, match="overwrite its source"):
        normalize_blob(source, source, normal, applied_by="stochastics")
    normalize_blob(source, tmp_path / "once.blob", normal, applied_by="stochastics")
    with pytest.raises(NormalizationApplicationError):
        normalize_blob(tmp_path / "once.blob", tmp_path / "twice.blob", normal, applied_by="stochastics")
    with pytest.raises(TypeError, match="NormalGrid"):
        normalize_blob(source, tmp_path / "x.blob", [1.0], applied_by="stochastics")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="applied_by"):
        normalize_blob(source, tmp_path / "x.blob", normal, applied_by="nobody")
    assert not (tmp_path / "x.blob").exists()
