"""Tests for the streaming window accumulator against direct window computations."""

from __future__ import annotations

import tracemalloc
from fractions import Fraction

import numpy as np
import pytest

from stochastics.gridded.accumulate import StampClass, WindowAccumulator, _LegacyUnitsAccumulator, _window_accumulator
from stochastics.gridded.conventions import (
    FILL_VALUE,
    SCALE_FACTOR,
    SCALE_FACTOR_NUMERATOR,
    DecodeConvention,
    legacy_residuals,
)


def _same_bits(first: np.ndarray, second: np.ndarray) -> bool:
    """Return True when two float64 arrays are identical bit for bit."""
    return bool(np.array_equal(np.ascontiguousarray(first).view(np.uint64),
                               np.ascontiguousarray(second).view(np.uint64)))


def _stream(seed: int, length: int, shape: tuple[int, int]) -> list[np.ndarray | None]:
    """Return seeded frames over the full int16 range with fill cells, fully missing frames, and unseen stamps."""
    rng = np.random.default_rng(seed)
    frames: list[np.ndarray | None] = []
    for _ in range(length):
        roll = rng.random()
        if roll < 0.08:
            frames.append(None)
            continue
        frame = rng.integers(-32768, 32768, size=shape).astype(np.int16)
        frame[rng.random(shape) < 0.15] = FILL_VALUE
        if roll < 0.14:
            frame[:] = FILL_VALUE
        frames.append(frame)
    return frames


def _direct(frames: list[np.ndarray | None], duration: int, valid: np.ndarray) -> dict[str, object]:
    """Compute the last window directly: binary32 decoded sums, count sums, and missing accounting."""
    legacy = np.zeros(valid.shape)
    count_sums = np.zeros(valid.shape, dtype=np.int64)
    missing_cells = np.zeros(valid.shape, dtype=np.int64)
    missing = partial = 0
    for frame in frames[-duration:]:
        if frame is None:
            missing_cells += 1
            missing += 1
            continue
        fill = frame == FILL_VALUE
        decoded = (frame.astype(np.float64) * SCALE_FACTOR).astype(np.float32).astype(np.float64)
        legacy += np.where(fill, 0.0, decoded)
        count_sums += np.where(fill, 0, frame.astype(np.int64))
        missing_cells += fill
        n_nan = int(np.count_nonzero(fill & valid))
        if n_nan >= int(valid.sum()):
            missing += 1
        elif n_nan > 0:
            partial += 1
    return {"legacy": legacy, "store": count_sums * SCALE_FACTOR, "exact": count_sums / 10.0,
            "count_sums": count_sums, "missing_cells": missing_cells, "missing": missing, "partial": partial}


def _expected_class(frame: np.ndarray | None, valid: np.ndarray) -> StampClass:
    """Classify one frame directly from the missing-data rule."""
    if frame is None:
        return StampClass.MISSING
    n_nan = int(np.count_nonzero((frame == FILL_VALUE) & valid))
    if n_nan >= int(valid.sum()):
        return StampClass.MISSING
    return StampClass.PARTIAL if n_nan else StampClass.COMPLETE


@pytest.mark.parametrize("duration", [1, 3, 72])
def test_window_sums_match_direct_computation_after_every_push(duration: int) -> None:
    """Every convention's read-out and every counter equal the direct computation after each push."""
    shape = (4, 5)
    rng = np.random.default_rng(20260912 + duration)
    valid = rng.random(shape) < 0.7
    valid[0, 0] = True
    accumulator = WindowAccumulator(duration, valid)
    pushed: list[np.ndarray | None] = []
    for frame in _stream(20260912 + duration, 3 * duration + 40, shape):
        assert accumulator.push(frame) is _expected_class(frame, valid)
        pushed.append(frame)
        expected = _direct(pushed, duration, valid)
        assert accumulator.pushed == len(pushed)
        assert accumulator.ready == (len(pushed) >= duration)
        assert _same_bits(accumulator.window_millimetres(DecodeConvention.LEGACY_FLOAT32), expected["legacy"])
        assert _same_bits(accumulator.window_millimetres(DecodeConvention.STORE_DECLARED), expected["store"])
        assert _same_bits(accumulator.window_millimetres("exact-decimal"), expected["exact"])
        assert accumulator.count_sums.dtype == np.int32
        assert np.array_equal(accumulator.count_sums, expected["count_sums"])
        assert accumulator.missing_cells.dtype == np.int16
        assert np.array_equal(accumulator.missing_cells, expected["missing_cells"])
        assert (accumulator.missing_stamps, accumulator.partial_stamps) == (expected["missing"], expected["partial"])


def test_stamp_classes_follow_the_valid_cell_rule() -> None:
    """Fill in invalid cells is ignored; some valid fill is partial; all valid fill is missing."""
    valid = np.array([[True, False], [True, True]])
    accumulator = WindowAccumulator(5, valid)
    complete = np.full((2, 2), 5, dtype=np.int16)
    invalid_only = complete.copy()
    invalid_only[0, 1] = FILL_VALUE
    partial = complete.copy()
    partial[1, 0] = FILL_VALUE
    all_valid = np.full((2, 2), FILL_VALUE, dtype=np.int16)
    all_valid[0, 1] = 7
    assert accumulator.push(complete) is StampClass.COMPLETE
    assert accumulator.push(invalid_only) is StampClass.COMPLETE
    assert accumulator.push(partial) is StampClass.PARTIAL
    assert accumulator.push(all_valid) is StampClass.MISSING
    assert accumulator.push(None) is StampClass.MISSING
    assert (accumulator.missing_stamps, accumulator.partial_stamps) == (2, 1)
    assert accumulator.missing_cells.tolist() == [[2, 2], [3, 2]]
    assert accumulator.count_sums.tolist() == [[15, 17], [10, 15]]


def test_sums_before_the_window_fills_cover_the_pushed_stamps() -> None:
    """Until ready, sums and counters cover every pushed stamp."""
    accumulator = WindowAccumulator(3, np.ones((1, 2), dtype=bool))
    accumulator.push(np.array([[1, 2]], dtype=np.int16))
    accumulator.push(None)
    assert not accumulator.ready and accumulator.pushed == 2
    assert accumulator.count_sums.tolist() == [[1, 2]]
    assert (accumulator.missing_stamps, accumulator.missing_cells.tolist()) == (1, [[1, 1]])
    accumulator.push(np.array([[3, 4]], dtype=np.int16))
    assert accumulator.ready
    accumulator.push(np.array([[10, 20]], dtype=np.int16))
    assert accumulator.count_sums.tolist() == [[13, 24]]
    assert (accumulator.missing_stamps, accumulator.missing_cells.tolist()) == (1, [[1, 1]])


def test_views_are_read_only_and_follow_later_pushes() -> None:
    """Sum properties are read-only views of the running state."""
    accumulator = WindowAccumulator(2, np.ones((1, 1), dtype=bool))
    view = accumulator.count_sums
    with pytest.raises(ValueError):
        view[0, 0] = 1
    for name in ("residual_sums", "missing_cells"):
        with pytest.raises(ValueError):
            getattr(accumulator, name)[0, 0] = 1
    accumulator.push(np.array([[9]], dtype=np.int16))
    assert view.tolist() == [[9]]


def test_longest_window_stays_within_its_integer_types() -> None:
    """At 32767 hours of extreme counts and of unseen stamps, integer sums stay exact; the read-out is correctly rounded."""
    duration = 32767
    accumulator = WindowAccumulator(duration, np.ones((1, 1), dtype=bool))
    frame = np.array([[32767]], dtype=np.int16)
    for _ in range(duration):
        accumulator.push(frame)
    residual = int(legacy_residuals()[32767 + 32768])
    assert int(accumulator.count_sums[0, 0]) == duration * 32767
    assert int(accumulator.residual_sums[0, 0]) == duration * residual
    units = duration * (32767 * SCALE_FACTOR_NUMERATOR + residual)
    assert accumulator.window_millimetres(DecodeConvention.LEGACY_FLOAT32)[0, 0] == float(Fraction(units, 2**27))
    for _ in range(duration):
        accumulator.push(None)
    assert int(accumulator.missing_cells[0, 0]) == duration
    assert accumulator.missing_stamps == duration
    assert int(accumulator.count_sums[0, 0]) == 0 and int(accumulator.residual_sums[0, 0]) == 0


@pytest.mark.parametrize(("duration", "valid"), [
    (0, np.ones((2, 2), dtype=bool)),
    (32768, np.ones((2, 2), dtype=bool)),
    (3, np.ones(4, dtype=bool)),
    (3, np.zeros((2, 2), dtype=bool)),
    (3, np.ones((2, 2))),
])
def test_constructor_rejects_invalid_arguments(duration: int, valid: np.ndarray) -> None:
    """Durations lie in 1..32767 and the valid-cell grid is a two-dimensional boolean array with a True cell."""
    with pytest.raises(ValueError):
        WindowAccumulator(duration, valid)


def test_push_rejects_frames_of_the_wrong_shape_or_type() -> None:
    """Frames must be int16 arrays of the valid-cell shape."""
    accumulator = WindowAccumulator(3, np.ones((2, 2), dtype=bool))
    with pytest.raises(ValueError):
        accumulator.push(np.zeros((2, 3), dtype=np.int16))
    with pytest.raises(ValueError):
        accumulator.push(np.zeros((2, 2), dtype=np.float32))
    assert accumulator.pushed == 0


def test_push_allocates_no_grid_sized_temporary() -> None:
    """A push on a 1000x1000 grid traces no grid-sized temporary array."""
    shape = (1000, 1000)
    accumulator = WindowAccumulator(3, np.ones(shape, dtype=bool))
    rng = np.random.default_rng(20260912)
    frames = [rng.integers(-32766, 32768, size=shape, dtype=np.int16) for _ in range(6)]
    for frame in frames[:4]:
        accumulator.push(frame)
    tracemalloc.start()
    try:
        base = tracemalloc.get_traced_memory()[0]
        for frame in frames[4:]:
            accumulator.push(frame)
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert peak - base < 1_000_000


def _legacy_stream(seed: int, length: int, shape: tuple[int, int], valid: np.ndarray) -> list[np.ndarray | None]:
    """Return seeded frames with extreme counts, fill on exactly the valid cells or the others, and a big-endian frame."""
    frames = _stream(seed, length, shape)
    frames[5] = np.full(shape, 32767, dtype=np.int16)
    frames[6] = np.full(shape, -32768, dtype=np.int16)
    frames[7] = np.where(valid, FILL_VALUE, 12).astype(np.int16)
    frames[8] = np.where(valid, 7, FILL_VALUE).astype(np.int16)
    frames[9] = np.arange(shape[0] * shape[1], dtype=np.int16).reshape(shape).astype(">i2")
    return frames


@pytest.mark.parametrize("duration", [1, 3, 72])
def test_legacy_units_accumulator_matches_window_accumulator_bitwise(duration: int) -> None:
    """Every push gives the stamp class, stamp counts, and legacy-float32 millimetres of WindowAccumulator bit for bit."""
    shape = (9, 11)
    valid = np.random.default_rng(20260913).random(shape) < 0.7
    reference, units = WindowAccumulator(duration, valid), _LegacyUnitsAccumulator(duration, valid)
    expected = np.empty(shape)
    padded = np.zeros((shape[0] + 3, shape[1] + 5))
    for frame in _legacy_stream(20260914 + duration, 240, shape, valid):
        assert units.push(frame) is reference.push(frame)
        assert (units.ready, units.missing_stamps, units.partial_stamps) == (
            reference.ready, reference.missing_stamps, reference.partial_stamps)
        reference.window_millimetres("legacy-float32", out=expected)
        assert _same_bits(units.window_millimetres(DecodeConvention.LEGACY_FLOAT32), expected)
        assert _same_bits(units.window_millimetres("legacy-float32", out=padded[: shape[0], : shape[1]]), expected)


def test_legacy_units_accumulator_is_exact_at_its_longest_window() -> None:
    """At 16,384 hours of the largest-magnitude counts the float64 unit sums still read out as the integer sums do."""
    valid = np.ones((2, 3), dtype=bool)
    duration = 16384
    reference, units = WindowAccumulator(duration, valid), _LegacyUnitsAccumulator(duration, valid)
    lowest = np.full((2, 3), -32768, dtype=np.int16)
    mixed = np.array([[32767, -32768, 32767], [-32768, 32767, 1]], dtype=np.int16)
    for step in range(duration + 50):
        frame = lowest if step < duration else mixed
        assert units.push(frame) is reference.push(frame)
    expected = reference.window_millimetres("legacy-float32")
    assert _same_bits(units.window_millimetres("legacy-float32"), expected)


def test_scans_use_the_units_accumulator_only_where_it_is_exact() -> None:
    """legacy-float32 windows of up to 16,384 hours use the units accumulator, and it rejects what it cannot read."""
    valid = np.ones((2, 3), dtype=bool)
    assert type(_window_accumulator(72, valid, DecodeConvention.LEGACY_FLOAT32)) is _LegacyUnitsAccumulator
    assert type(_window_accumulator(16384, valid, DecodeConvention.LEGACY_FLOAT32)) is _LegacyUnitsAccumulator
    assert type(_window_accumulator(16385, valid, DecodeConvention.LEGACY_FLOAT32)) is WindowAccumulator
    for convention in (DecodeConvention.STORE_DECLARED, DecodeConvention.EXACT_DECIMAL):
        assert type(_window_accumulator(72, valid, convention)) is WindowAccumulator
    accumulator = _LegacyUnitsAccumulator(3, valid)
    calls = [lambda: accumulator.window_millimetres("store-declared"),
             lambda: accumulator.window_millimetres("legacy-float32", out=np.empty((2, 3), dtype=np.float32)),
             lambda: accumulator.push(np.zeros((2, 2), dtype=np.int16)),
             lambda: accumulator.push(np.zeros((2, 3), dtype=np.float32)),
             lambda: _LegacyUnitsAccumulator(0, valid),
             lambda: _LegacyUnitsAccumulator(16385, valid),
             lambda: _LegacyUnitsAccumulator(3, np.zeros((2, 3), dtype=bool)),
             lambda: _LegacyUnitsAccumulator(3, np.ones((2, 3), dtype=np.int8))]
    for call in calls:
        with pytest.raises(ValueError):
            call()
    assert not accumulator.ready and (accumulator.missing_stamps, accumulator.partial_stamps) == (0, 0)
