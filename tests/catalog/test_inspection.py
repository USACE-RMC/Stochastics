"""Bounded native catalog inspection never materializes a catalog."""

from datetime import datetime
import os

import numpy as np
import pytest

from stochastics.catalog import make_catalog, make_grid, make_storm
from stochastics.catalog.blob import BlobIntegrityError, BlobProvenance, verify_blob, write_catalog_blob
from stochastics.catalog.inspection import CatalogReader


@pytest.fixture
def blob(tmp_path):
    block = np.arange(71 * 3 * 4, dtype=np.float32).reshape(71, 3, 4) / 8
    block[0, 0, 0] = np.nan
    storm = make_storm(block, 0, 0, 1, datetime(2000, 1, 1), 0, 0, 1, 10)
    catalog = make_catalog(make_grid(0, 0, 1, 1, 3, 4, "TEST"), [storm], 10, 72, 24)
    path = tmp_path / "native.blob"
    valid = np.ones((3, 4), dtype=bool)
    valid[0, 0] = False
    write_catalog_blob(catalog, path, provenance=BlobProvenance("inspection"), source_ranks=[612], data_valid=valid)
    return path, block, valid


def test_native_orientation_window_series_and_non72_clock(blob, monkeypatch):
    path, block, valid = blob
    import stochastics.catalog.blob as blob_module

    monkeypatch.setattr(blob_module, "load_blob", lambda *a, **k: pytest.fail("full catalog load"))
    reader = CatalogReader(path, depth_units="mm")
    assert reader.header.content_fingerprint
    assert reader.storm(0).steps == 71
    assert reader.storm(0).storm_date.tzinfo is None
    assert reader.storm_page()[0]["source_rank"] == 612
    assert reader.storm_page()[0]["storm_index"] == 0
    np.testing.assert_array_equal(reader.frame(0, 3), block[3])
    np.testing.assert_array_equal(reader.frame(0, 3, window=(0, 1, 2, 2)), block[3, :2, 1:3])
    np.testing.assert_array_equal(reader.cell_series(0, 2, 3), block[:, 2, 3])
    np.testing.assert_array_equal(reader.validity(0), valid)
    assert np.isnan(reader.cell_series(0, 0, 0)[0])
    path.rename(path.with_suffix(".renamed"))  # No lingering handles on Windows.


def test_exact_accumulation_summary_and_missing_values(blob):
    path, block, _ = blob
    reader = CatalogReader(path, depth_units="in")
    assert reader.depth_units == "in"  # Declared units, no implicit conversion.
    np.testing.assert_array_equal(reader.accumulated(0, through_frame=5), block[:6].sum(axis=0, dtype=np.float64))
    np.testing.assert_array_equal(reader.accumulated(0), block.sum(axis=0, dtype=np.float64))
    summary = reader.summary(0, window=(1, 0, 2, 4))
    expected = block[:, 1:, :].astype(np.float64)
    np.testing.assert_array_equal(summary["step_mean"], expected.mean(axis=(1, 2)))
    assert summary["step_minimum"] == expected.min()
    assert summary["step_maximum"] == expected.max()
    assert summary["accumulated_maximum"] == expected.sum(axis=0).max()
    assert summary["total_minimum"] == expected.sum(axis=0).min()
    assert np.isnan(reader.summary(0)["total_minimum"])


@pytest.mark.parametrize("call", [
    lambda r: r.storm(-1), lambda r: r.storm(True), lambda r: r.storm(1),
    lambda r: r.frame(0, 71), lambda r: r.frame(0, -1),
    lambda r: r.frame(0, 0, window=(0, 0, 0, 1)),
    lambda r: r.frame(0, 0, window=(0, 0, 4, 4)),
    lambda r: r.frame(0, 0, window=(0.5, 0, 1, 1)),
    lambda r: r.cell_series(0, 3, 0), lambda r: r.storm_page(limit=1001),
])
def test_bounds(blob, call):
    with pytest.raises((ValueError, TypeError)):
        call(CatalogReader(blob[0], depth_units="mm"))


def test_request_limits_and_integrity(blob):
    path, _, _ = blob
    reader = CatalogReader(path, depth_units="mm", max_cells=4, max_steps=20)
    with pytest.raises(ValueError, match="max_cells"):
        reader.frame(0, 0)
    with pytest.raises(ValueError, match="max_steps"):
        reader.cell_series(0, 0, 0)
    offset = reader.header.payload_offset
    before = path.stat()
    with path.open("r+b") as handle:
        handle.seek(offset + 4)
        handle.write(b"\x00\x00\x80\x3f")
    # A same-tick write may keep mtime unchanged on a coarse-clock filesystem.
    # Exercise the stat guard deterministically, independently of the full hash.
    os.utime(path, ns=(before.st_atime_ns, before.st_mtime_ns + 2_000_000_000))
    assert path.stat().st_mtime_ns != before.st_mtime_ns
    with pytest.raises(BlobIntegrityError):
        reader.frame(0, 0, window=(0, 0, 1, 1))


def test_full_hash_detects_payload_corruption_with_original_mtime(blob):
    path, _, _ = blob
    reader = CatalogReader(path, depth_units="mm")
    before = path.stat()
    offset = reader.header.payload_offset + 4
    with path.open("r+b") as handle:
        handle.seek(offset)
        original = handle.read(4)
        handle.seek(offset)
        handle.write(b"\x00\x00\x80\x3f")
    os.utime(path, ns=(before.st_atime_ns, before.st_mtime_ns))
    assert path.stat().st_mtime_ns == before.st_mtime_ns
    with path.open("rb") as handle:
        handle.seek(offset)
        assert handle.read(4) != original
    with pytest.raises(BlobIntegrityError):
        verify_blob(path)
    with pytest.raises(BlobIntegrityError):
        CatalogReader(path, depth_units="mm")
    assert CatalogReader(path, depth_units="mm", verify=False).verified is False


def test_no_full_integrity_scan_per_frame(blob, monkeypatch):
    import stochastics.catalog.inspection as inspection

    original = inspection.verify_blob
    calls = []

    def verify(*args, **kwargs):
        calls.append(1)
        return original(*args, **kwargs)

    monkeypatch.setattr(inspection, "verify_blob", verify)
    reader = CatalogReader(blob[0], depth_units="mm")
    reader.frame(0, 0)
    reader.frame(0, 1)
    assert len(calls) == 1


def test_frame_reads_only_requested_pixels(blob, monkeypatch):
    reader = CatalogReader(blob[0], depth_units="mm")
    reads = []
    original = reader._values

    def values(handle, offset, count, dtype):
        reads.append((offset, count * np.dtype(dtype).itemsize))
        return original(handle, offset, count, dtype)

    monkeypatch.setattr(reader, "_values", values)
    reader.frame(0, 50, window=(1, 1, 2, 2))
    assert sum(count for _, count in reads) == 4 * 4
    assert len(reads) == 2


def test_absent_mask_is_unknown_and_zero_remains_dry(tmp_path):
    grid = make_grid(0, 0, 1, 1, 1, 2, "TEST")
    storm = make_storm(np.array([[[0, 1]]], dtype=np.float32), 0, 0, 1, datetime(2000, 1, 1), 0, 0, 1, 10)
    catalog = make_catalog(grid, [storm], 10, 1, 1)
    path = tmp_path / "no-mask.blob"
    write_catalog_blob(catalog, path, provenance=BlobProvenance("no mask"))
    reader = CatalogReader(path, depth_units="mm")
    assert reader.validity(0) is None
    assert reader.frame(0, 0)[0, 0] == 0


def _reader_for_values(tmp_path, block, valid=None):
    block = np.asarray(block, dtype=np.float32)
    grid = make_grid(0, 0, 1, 1, block.shape[1], block.shape[2], "TEST")
    storm = make_storm(block, 0, 0, 1, datetime(2000, 1, 1), 0, 0, 1, 10)
    catalog = make_catalog(grid, [storm], 10, 72, 24)
    path = tmp_path / "display.blob"
    write_catalog_blob(catalog, path, provenance=BlobProvenance("display"), data_valid=valid)
    return CatalogReader(path, depth_units="mm"), block


def test_display_summary_excludes_missing_and_masked_finite_pixels_preserving_raw_bytes(tmp_path):
    from pynumerics.statistics import mean

    reader, block = _reader_for_values(tmp_path, [[[0, 2, np.nan, 100]], [[1, 3, 4, 200]]],
                                       np.array([[True, True, True, False]]))
    summary = reader.summary(0)
    expected_mean = np.array([mean(values.ravel().astype(np.float64)) for values in block])
    assert summary["step_mean"].tobytes() == expected_mean.tobytes()
    total = np.zeros((1, 4), dtype=np.float64)
    step_min, step_max, acc_min, acc_max = np.inf, -np.inf, np.inf, -np.inf
    for values in block:
        total += values
        step_min, step_max = np.minimum(step_min, values.min()), np.maximum(step_max, values.max())
        acc_min, acc_max = np.minimum(acc_min, total.min()), np.maximum(acc_max, total.max())
    names = ["step_minimum", "step_maximum", "accumulated_minimum", "accumulated_maximum",
             "total_minimum", "total_maximum"]
    expected = np.array([step_min, step_max, acc_min, acc_max, total.min(), total.max()])
    assert np.array([summary[k] for k in names]).tobytes() == expected.tobytes()
    assert summary["display_step_minimum"] == 0
    assert summary["display_step_maximum"] == 4
    assert summary["display_accumulated_minimum"] == 0
    assert summary["display_accumulated_maximum"] == 5
    assert summary["display_total_minimum"] == 1
    assert summary["display_total_maximum"] == 5
    np.testing.assert_array_equal(summary["display_step_observed_count"], [2, 3])
    np.testing.assert_array_equal(summary["display_step_mean"], [1, 8 / 3])
    assert summary["display_support_basis"] == "explicit-validity-mask-and-finite"


@pytest.mark.parametrize("block,valid,available", [
    ([[[np.nan, np.inf, 10]]], [[True, True, False]], False),
    ([[[1, 2, 10]]], [[False, False, False]], False),
    ([[[0, 0, 0]]], [[True, True, True]], True),
])
def test_display_summary_all_missing_masked_and_observed_dry(tmp_path, block, valid, available):
    reader, _ = _reader_for_values(tmp_path, block, np.array(valid))
    summary = reader.summary(0)
    for prefix in ("step", "accumulated", "total"):
        for end in ("minimum", "maximum"):
            assert summary[f"display_{prefix}_{end}"] == (0.0 if available else None)
    assert summary["display_step_observed_count"].tolist() == ([3] if available else [0])
    if available:
        assert summary["display_step_mean"].tolist() == [0.0]
    else:
        assert np.isnan(summary["display_step_mean"]).all()


def test_display_summary_without_mask_states_finite_only_basis_and_obeys_window(tmp_path):
    reader, _ = _reader_for_values(tmp_path, [[[100, np.nan, 2]], [[200, 3, 4]]])
    summary = reader.summary(0, window=(0, 1, 1, 2))
    assert summary["display_support_basis"] == "finite-only-no-explicit-mask"
    assert summary["display_step_maximum"] == 4
    assert summary["display_total_maximum"] == 6
    np.testing.assert_array_equal(summary["display_step_observed_count"], [1, 2])
    np.testing.assert_array_equal(summary["display_step_mean"], [2, 3.5])
    assert reader.validity(0) is None


def test_display_summary_reads_one_bounded_native_pass_and_one_support_window(blob, monkeypatch):
    reader = CatalogReader(blob[0], depth_units="mm")
    reads = []
    original = reader._values

    def values(handle, offset, count, dtype):
        reads.append((count, dtype))
        return original(handle, offset, count, dtype)

    monkeypatch.setattr(reader, "_values", values)
    result = reader.summary(0, window=(1, 1, 2, 2))
    assert sum(count for count, dtype in reads if dtype == "<f4") == 71 * 4
    assert sum(count for count, dtype in reads if dtype == "<f8") == 4
    assert result["display_step_observed_count"].tolist() == [4] * 71
    with pytest.raises(ValueError, match="max_steps"):
        CatalogReader(blob[0], depth_units="mm", max_steps=70).summary(0, window=(1, 1, 2, 2))


@pytest.mark.parametrize("column,expected_support", [(0, True), (1, True), (2, False)])
def test_cell_projection_reads_once_per_native_step_with_exact_prefix_nan(tmp_path, monkeypatch,
                                                                         column, expected_support):
    reader, block = _reader_for_values(tmp_path, [[[1, 0, 100]], [[np.nan, 2, 200]], [[3, 4, 300]]],
                                       np.array([[True, True, False]]))
    reads = []
    original = reader._values

    def values(handle, offset, count, dtype):
        if dtype == "<f4":
            reads.append(count)
        return original(handle, offset, count, dtype)

    monkeypatch.setattr(reader, "_values", values)
    monkeypatch.setattr(reader, "accumulated", lambda *a, **k: pytest.fail("repeated spatial accumulation"))
    result = reader.cell_projection(0, 0, column)
    series = block[:, 0, column]
    np.testing.assert_array_equal(result["depths"], series)
    np.testing.assert_array_equal(result["accumulated_depths"], np.add.accumulate(series, dtype=np.float64))
    assert result["depths"].dtype == np.float32 and result["accumulated_depths"].dtype == np.float64
    assert len(result["depths"]) == len(result["accumulated_depths"]) == 3
    np.testing.assert_array_equal(result["total_depth"], np.sum(series, dtype=np.float64))
    assert result["observation_valid"] is expected_support
    assert reads == [1, 1, 1]


def test_cell_projection_actual_short_length_unknown_support_and_limits(blob, tmp_path):
    reader = CatalogReader(blob[0], depth_units="mm")
    result = reader.cell_projection(0, 1, 1)
    assert len(result["depths"]) == 71
    assert result["total_depth"] == reader.accumulated(0)[1, 1]
    with pytest.raises(ValueError, match="max_steps"):
        CatalogReader(blob[0], depth_units="mm", max_steps=70).cell_projection(0, 0, 0)
    for row, column in ((-1, 0), (3, 0), (0, 4), (True, 0)):
        with pytest.raises((ValueError, TypeError)):
            reader.cell_projection(0, row, column)
    reader_without_mask, _ = _reader_for_values(tmp_path, [[[0]]])
    assert reader_without_mask.cell_projection(0, 0, 0)["observation_valid"] is None
