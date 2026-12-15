"""Whole display scans and sparse native gathers retain bounded working arrays."""

from contextlib import contextmanager
import os

import numpy as np
import pytest

from stochastics.catalog.blob import BlobIntegrityError
from stochastics.catalog.inspection import CatalogReader
from catalog.test_inspection import _reader_for_values


def _reference(block, valid):
    """Independent full-array reference, not the bounded implementation."""
    from pynumerics.statistics import mean

    observed = np.ones(block.shape[1:], dtype=bool) if valid is None else valid
    total = np.zeros(block.shape[1:], dtype=np.float64)
    steps, prefixes, counts, means = [], [], [], []
    with np.errstate(invalid="ignore"):
        for frame in block:
            total += frame
            finite = frame[observed & np.isfinite(frame)]
            steps.extend(finite.tolist())
            counts.append(len(finite))
            means.append(mean(finite.astype(np.float64)) if len(finite) else np.nan)
            prefixes.extend(total[observed & np.isfinite(total)].tolist())
    totals = total[observed & np.isfinite(total)]
    result = {"display_step_mean": np.array(means), "display_step_observed_count": np.array(counts),
              "display_support_basis": ("finite-only-no-explicit-mask" if valid is None
                                        else "explicit-validity-mask-and-finite")}
    for name, values in (("step", steps), ("accumulated", prefixes), ("total", totals)):
        result[f"display_{name}_minimum"] = min(values) if len(values) else None
        result[f"display_{name}_maximum"] = max(values) if len(values) else None
    return result


@pytest.mark.parametrize("shape,cap,mask", [((513, 512), 262144, True), ((513, 512), 17, True),
                                          ((3, 19), 7, False), ((9, 5), 10, True)])
def test_whole_display_above_cap_matches_reference_and_bounded_reads(tmp_path, monkeypatch, shape, cap, mask):
    block = (np.arange(3 * np.prod(shape)) % 23).astype(np.float32).reshape(3, *shape) / 8
    block[0, 0, :4] = [0, np.nan, np.inf, -np.inf]
    block[1, 0, 2:4] = [-np.inf, np.inf]
    block[:, -1, -1] = 1e20
    valid = np.ones(shape, dtype=bool) if mask else None
    if valid is not None:
        valid[-1, -1] = False
    original, _ = _reader_for_values(tmp_path, block, valid)
    reader = CatalogReader(original._path, depth_units="mm", max_cells=cap)
    reads, arrays = [], []
    values = reader._values

    def read(handle, offset, count, dtype):
        reads.append((count, dtype))
        assert count <= cap
        return values(handle, offset, count, dtype)

    import stochastics.catalog.inspection as inspection
    zeros = inspection.np.zeros

    def bounded_zeros(shape, *args, **kwargs):
        arrays.append(np.prod(shape))
        assert np.prod(shape) <= max(cap, 3)
        return zeros(shape, *args, **kwargs)

    monkeypatch.setattr(reader, "_values", read)
    monkeypatch.setattr(inspection.np, "zeros", bounded_zeros)
    monkeypatch.setattr(reader, "summary", lambda *a, **k: pytest.fail("bounded-window summary"))
    monkeypatch.setattr(reader, "_frame", lambda *a, **k: pytest.fail("full frame"))
    with np.errstate(invalid="ignore"):
        actual = reader.display_summary(0)
    monkeypatch.undo()
    expected = _reference(block, valid)
    for key in expected:
        np.testing.assert_equal(actual[key], expected[key], err_msg=key)
    assert sum(n for n, dtype in reads if dtype == "<f4") == block.size
    assert sum(n for n, dtype in reads if dtype == "<f8") == (np.prod(shape) if mask else 0)
    assert arrays
    original._path.rename(original._path.with_suffix(".closed"))


@pytest.mark.parametrize("valid", [None, np.array([[False, False, False]]), np.array([[True, True, True]])])
def test_whole_display_missing_dry_and_sequential_mean(tmp_path, valid):
    reader, block = _reader_for_values(tmp_path, [[[1e20, 1, -1e20]], [[0, 0, 0]],
                                               [[np.nan, np.inf, -np.inf]]], valid)
    reader._max_cells = 1
    with np.errstate(invalid="ignore"):
        actual = reader.display_summary(0)
    for key, value in _reference(block, valid).items():
        np.testing.assert_equal(actual[key], value)


@pytest.mark.parametrize("mode,frame", [("step", 0), ("step", 1), ("accumulated", 0),
                                       ("accumulated", 1), ("total", None)])
def test_sparse_pixels_large_separated_duplicate_exact_values(tmp_path, monkeypatch, mode, frame):
    block = np.arange(3 * 513 * 512, dtype=np.float32).reshape(3, 513, 512) / 7
    block[0, 0, 0] = -0.0
    block[0, -1, -1] = np.nan
    block[1, 1, 1] = np.inf
    valid = np.ones((513, 512), dtype=bool)
    valid[-1, 0] = False
    original, _ = _reader_for_values(tmp_path, block, valid)
    reader = CatalogReader(original._path, depth_units="mm", max_cells=6)
    coords = [(512, 511), (0, 0), (512, 0), (0, 511), (0, 0), (1, 1)]
    calls = []
    opened = reader._open

    @contextmanager
    def one_open():
        calls.append(1)
        with opened() as handle:
            yield handle

    monkeypatch.setattr(reader, "_open", one_open)
    monkeypatch.setattr(reader, "_frame", lambda *a, **k: pytest.fail("enclosing rectangle"))
    monkeypatch.setattr(reader, "_values", lambda *a, **k: pytest.fail("scalar file reads"))
    result = reader.pixels(0, coords, mode=mode, frame_index=frame)
    assert calls == [1]
    for i, (row, column) in enumerate(coords):
        scalar = original.cell_projection(0, row, column)
        expected = (scalar["depths"][frame] if mode == "step" else scalar["total_depth"] if mode == "total"
                    else scalar["accumulated_depths"][frame])
        assert result["depths"][i].tobytes() == np.asarray(expected, dtype=result["depths"].dtype).tobytes()
        assert result["observation_valid"][i] == valid[row, column]
    assert result["depths"].dtype == (np.float32 if mode == "step" else np.float64)
    original._path.rename(original._path.with_suffix(".closed"))


@pytest.mark.parametrize("coords,kwargs", [
    ([(True, 0)], {}), ([(0.0, 0)], {}), ([(-1, 0)], {}), ([(1, 0)], {}), ([(0, 3)], {}),
    ([(0,)], {}), ([(0, 0, 0)], {}), (None, {}), ([(0, 0)] * 4, {}),
    ([], {"mode": "bad"}), ([], {"frame_index": True}), ([], {"frame_index": 2}),
    ([], {"frame_index": 0.0}), ([], {"mode": "total", "frame_index": 0}),
    ([], {"frame_index": None}), ([], {"mode": "accumulated", "frame_index": None}),
])
def test_sparse_pixels_strict_validation(tmp_path, coords, kwargs):
    reader, _ = _reader_for_values(tmp_path, [[[0, 1, 2]], [[1, 2, 3]]])
    reader._max_cells = 3
    with pytest.raises((ValueError, TypeError)):
        reader.pixels(0, coords, **dict({"frame_index": 0}, **kwargs))


def test_sparse_empty_unknown_support_limits_and_guards(tmp_path, monkeypatch):
    reader, _ = _reader_for_values(tmp_path, [[[0, 1]], [[1, 2]], [[2, 3]]])
    assert reader.pixels(0, [], frame_index=0)["depths"].shape == (0,)
    assert reader.pixels(0, [(0, 0)], frame_index=0)["observation_valid"] is None
    reader._max_steps = 1
    reader.pixels(0, [(0, 0)], mode="step", frame_index=2)
    for call in (lambda: reader.display_summary(0),
                 lambda: reader.pixels(0, [(0, 0)], mode="accumulated", frame_index=1),
                 lambda: reader.pixels(0, [], mode="total")):
        with pytest.raises(ValueError, match="max_steps"):
            call()
    reader._max_steps = 3
    before = reader._path.stat()
    os.utime(reader._path, ns=(before.st_atime_ns, before.st_mtime_ns + 2_000_000_000))
    for call in (lambda: reader.display_summary(0), lambda: reader.pixels(0, [], frame_index=0)):
        with pytest.raises(BlobIntegrityError):
            call()


def test_new_reads_after_stat_guard_and_error_cleanup(tmp_path, monkeypatch):
    reader, _ = _reader_for_values(tmp_path, [[[0, 1]], [[1, 2]]], np.ones((1, 2), dtype=bool))
    unchanged = reader._unchanged
    calls = []

    def checked(stat):
        calls.append(1)
        unchanged(stat)

    monkeypatch.setattr(reader, "_unchanged", checked)
    reader.display_summary(0)
    assert len(calls) >= 4  # metadata + before handle + after handle/path
    calls.clear()
    reader.pixels(0, [(0, 1)], mode="total")
    assert len(calls) >= 4
    reader._path.rename(reader._path.with_suffix(".closed"))


@pytest.mark.parametrize("block,valid", [([[[np.nan, np.inf]]], None),
                                       ([[[100, 200]]], np.array([[False, False]])),
                                       ([[[0, 0]]], np.array([[True, True]]))])
def test_whole_display_all_missing_or_observed_dry(tmp_path, block, valid):
    reader, block = _reader_for_values(tmp_path, block, valid)
    reader._max_cells = 1
    for key, value in _reference(block, valid).items():
        np.testing.assert_equal(reader.display_summary(0)[key], value)


def test_sparse_coordinates_bounded_consumption_and_numpy_inputs(tmp_path):
    reader, _ = _reader_for_values(tmp_path, [[[0, 1]]])
    reader._max_cells = 2
    count = []

    def infinite():
        while True:
            count.append(1)
            yield (0, 0)

    with pytest.raises(ValueError, match="max_cells"):
        reader.pixels(0, infinite(), frame_index=0)
    assert len(count) == 3
    result = reader.pixels(0, np.array([[0, 1], [0, 0]], dtype=np.int64), frame_index=0)
    np.testing.assert_array_equal(result["depths"], [1, 0])
    with pytest.raises(ValueError, match="integer"):
        reader.pixels(0, [(np.bool_(False), 0)], frame_index=0)


@pytest.mark.parametrize("method", ["display_summary", "pixels"])
def test_after_read_mutation_refused_and_resources_closed(tmp_path, monkeypatch, method):
    reader, _ = _reader_for_values(tmp_path, [[[0, 1]], [[1, 2]]])
    original = reader._unchanged
    calls = []
    before = reader._path.stat()

    def checked(stat):
        calls.append(1)
        original(stat)
        if len(calls) == 2:  # Mutate after metadata/pre-handle checks but before reading.
            os.utime(reader._path, ns=(before.st_atime_ns, before.st_mtime_ns + 2_000_000_000))

    monkeypatch.setattr(reader, "_unchanged", checked)
    with pytest.raises(BlobIntegrityError):
        if method == "pixels":
            reader.pixels(0, [(0, 0)], mode="total")
        else:
            reader.display_summary(0)
    reader._path.rename(reader._path.with_suffix(".closed"))


@pytest.mark.parametrize("method", ["display_summary", "pixels"])
def test_invalid_support_closes_mapping_and_handle(tmp_path, method):
    reader, _ = _reader_for_values(tmp_path, [[[0, 1]]], np.ones((1, 2), dtype=bool))
    with reader._path.open("r+b") as handle:
        handle.seek(reader.header.payload_offset + reader.header.data_valid.offset)
        handle.write(np.array([2], dtype="<f8").tobytes())
    reader = CatalogReader(reader._path, depth_units="mm", verify=False)
    with pytest.raises(ValueError, match="data_valid"):
        if method == "pixels":
            reader.pixels(0, [(0, 0)], frame_index=0)
        else:
            reader.display_summary(0)
    reader._path.rename(reader._path.with_suffix(".closed"))


def test_support_outside_grid_remains_false(tmp_path):
    from datetime import datetime

    from stochastics.catalog import make_catalog, make_grid, make_storm
    from stochastics.catalog.blob import BlobProvenance, write_catalog_blob

    block = np.array([[[10, 20, 30], [40, 50, 60], [70, 80, 90]]], dtype=np.float32)
    grid = make_grid(0, 0, 1, 1, 1, 1, "TEST")
    storm = make_storm(block, -1, -1, 1, datetime(2000, 1, 1), 0, 0, 1, 10)
    path = tmp_path / "offgrid.blob"
    write_catalog_blob(make_catalog(grid, [storm], 10, 72, 24), path,
                       provenance=BlobProvenance("offgrid"), data_valid=np.ones((1, 1), dtype=bool))
    reader = CatalogReader(path, depth_units="mm", max_cells=3)
    result = reader.pixels(0, [(0, 0), (1, 1), (2, 2)], frame_index=0)
    np.testing.assert_array_equal(result["depths"], [10, 50, 90])
    np.testing.assert_array_equal(result["observation_valid"], [False, True, False])
    summary = reader.display_summary(0)
    assert summary["display_step_minimum"] == summary["display_step_maximum"] == 50
    np.testing.assert_array_equal(summary["display_step_observed_count"], [1])
