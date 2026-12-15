"""Tests for chunk decoding and domain-window assembly."""

from __future__ import annotations

import numpy as np
import pytest

zstandard = pytest.importorskip("zstandard")

from stochastics.gridded.aorc import ArraySpec  # noqa: E402
from stochastics.gridded.conventions import FILL_VALUE  # noqa: E402
from stochastics.gridded.decode import DomainWindow, assemble_block, decode_chunk, decode_chunk_into  # noqa: E402

SHAPE = (30, 10, 12)
CHUNKS = (12, 4, 5)


def _spec(name: str = "APCP_surface", shape: tuple[int, ...] = SHAPE, chunks: tuple[int, ...] = CHUNKS,
          dtype: str = "<i2", compressor: str | None = "zstd") -> ArraySpec:
    """Return an array specification for the synthetic layout."""
    return ArraySpec(name=name, shape=shape, chunks=chunks, dtype=dtype, fill_value=FILL_VALUE,
                     compressor=compressor, dimension_separator=".", attributes={})


def _full_array(seed: int) -> np.ndarray:
    """Return random counts with scattered fill cells."""
    rng = np.random.default_rng(seed)
    counts = rng.integers(0, 700, size=SHAPE).astype(np.int16)
    counts[rng.random(SHAPE) < 0.1] = FILL_VALUE
    return counts


def _decoded_chunks(full: np.ndarray, time_chunk: int) -> dict[tuple[int, int], np.ndarray]:
    """Return every spatial chunk of one time chunk at the full chunk shape, padded with fill."""
    padded = np.full((3 * CHUNKS[0], 3 * CHUNKS[1], 3 * CHUNKS[2]), FILL_VALUE, dtype=np.int16)
    padded[: SHAPE[0], : SHAPE[1], : SHAPE[2]] = full
    t0 = time_chunk * CHUNKS[0]
    return {
        (y, x): padded[t0 : t0 + CHUNKS[0], y * CHUNKS[1] : (y + 1) * CHUNKS[1], x * CHUNKS[2] : (x + 1) * CHUNKS[2]].copy()
        for y in range(3) for x in range(3)
    }


def test_decode_chunk_round_trips_int16_chunks() -> None:
    """A zstd frame of a full chunk decodes to a read-only array of the chunk shape."""
    chunk = np.random.default_rng(20260912).integers(-32768, 32768, size=CHUNKS).astype("<i2")
    frame = zstandard.ZstdCompressor(level=9).compress(chunk.tobytes())
    decoded = decode_chunk(frame, _spec())
    assert decoded.shape == CHUNKS and decoded.dtype == np.dtype("<i2")
    assert np.array_equal(decoded, chunk)
    assert not decoded.flags.writeable


def test_decode_chunk_round_trips_float64_coordinates() -> None:
    """Coordinate chunks decode with their binary64 values intact."""
    values = np.arange(12, dtype="<f8") * 3600.0 + 1704067200.0
    frame = zstandard.ZstdCompressor(level=9).compress(values.tobytes())
    decoded = decode_chunk(frame, _spec(name="time", shape=(30,), chunks=(12,), dtype="<f8"))
    assert np.array_equal(decoded, values)


def test_decode_chunk_rejects_wrong_sizes_and_compressors() -> None:
    """A frame of the wrong length or a non-zstd array raises ValueError."""
    short = zstandard.ZstdCompressor(level=9).compress(np.zeros(10, dtype="<i2").tobytes())
    with pytest.raises(ValueError, match="decompressed"):
        decode_chunk(short, _spec())
    with pytest.raises(ValueError, match="zstd"):
        decode_chunk(short, _spec(compressor=None))


def test_decode_chunk_checks_the_recorded_content_size_before_decompressing(monkeypatch: pytest.MonkeyPatch) -> None:
    """A frame recording a content size other than the chunk's raises ValueError before any decompression."""
    chunk = np.random.default_rng(20260913).integers(-32768, 32768, size=CHUNKS).astype("<i2")
    oversized = zstandard.ZstdCompressor(level=9).compress(chunk.tobytes() * 2)
    assert zstandard.frame_content_size(oversized) == 960
    original = zstandard.ZstdDecompressor
    created: list[tuple[object, ...]] = []
    monkeypatch.setattr(zstandard, "ZstdDecompressor",
                        lambda *args, **kwargs: (created.append(args), original(*args, **kwargs))[1])
    with pytest.raises(ValueError, match=r"declares a decompressed size of 960 bytes; its chunk shape \(12, 4, 5\) needs 480"):
        decode_chunk(oversized, _spec())
    assert created == []


def test_decode_chunk_accepts_frames_without_a_recorded_size() -> None:
    """A frame that records no content size decodes, and a short one fails the length check after decompression."""
    chunk = np.random.default_rng(20260914).integers(-32768, 32768, size=CHUNKS).astype("<i2")
    compressor = zstandard.ZstdCompressor(level=9, write_content_size=False)
    frame = compressor.compress(chunk.tobytes())
    assert zstandard.frame_content_size(frame) == -1
    assert np.array_equal(decode_chunk(frame, _spec()), chunk)
    with pytest.raises(ValueError, match="decompressed to 20 bytes"):
        decode_chunk(compressor.compress(chunk.tobytes()[:20]), _spec())


def test_decode_chunk_into_matches_decode_chunk_in_its_reused_buffer() -> None:
    """Decoding into a buffer gives decode_chunk's values as a view of the buffer, with or without a recorded size."""
    spec = _spec()
    out = np.empty(int(np.prod(CHUNKS)), dtype="<i2")
    decompressor = zstandard.ZstdDecompressor()
    for seed, compressor in ((1, zstandard.ZstdCompressor(level=9)),
                             (2, zstandard.ZstdCompressor(level=3, write_content_size=False))):
        chunk = np.random.default_rng(seed).integers(-32768, 32768, size=CHUNKS).astype("<i2")
        frame = compressor.compress(chunk.tobytes())
        decoded = decode_chunk_into(frame, spec, out, decompressor)
        assert decoded.shape == CHUNKS and np.shares_memory(decoded, out)
        assert np.array_equal(decoded, decode_chunk(frame, spec))


def test_decode_chunk_into_applies_the_checks_of_decode_chunk() -> None:
    """Other compressors, recorded sizes, decompressed lengths, and output buffers raise ValueError."""
    spec = _spec()
    out = np.empty(int(np.prod(CHUNKS)), dtype="<i2")
    decompressor = zstandard.ZstdDecompressor()
    chunk = np.random.default_rng(3).integers(-32768, 32768, size=CHUNKS).astype("<i2")
    sized = zstandard.ZstdCompressor(level=9)
    unsized = zstandard.ZstdCompressor(level=9, write_content_size=False)
    cases = [
        (sized.compress(chunk.tobytes()), _spec(compressor=None), out, "zstd"),
        (sized.compress(chunk.tobytes() * 2), spec, out, "declares a decompressed size of 960 bytes"),
        (unsized.compress(chunk.tobytes()[:20]), spec, out, "decompressed to 20 bytes"),
        (unsized.compress(chunk.tobytes() * 2), spec, out, "decompressed to more than 480 bytes"),
        (sized.compress(chunk.tobytes()), spec, np.empty(240, dtype="<i4"), "out must be"),
        (sized.compress(chunk.tobytes()), spec, np.empty((2, 120), dtype="<i2"), "out must be"),
    ]
    for frame, case_spec, buffer, message in cases:
        with pytest.raises(ValueError, match=message):
            decode_chunk_into(frame, case_spec, buffer, decompressor)
    assert np.array_equal(decode_chunk_into(sized.compress(chunk.tobytes()), spec, out, decompressor), chunk)


def test_domain_window_validation() -> None:
    """Windows are non-empty, non-negative, and inside the latitude and longitude axes."""
    window = DomainWindow(2, 9, 3, 11)
    assert window.shape == (7, 8)
    window.validate(_spec())
    for bounds in [(3, 3, 0, 1), (-1, 2, 0, 1), (0, 1, 5, 5)]:
        with pytest.raises(ValueError):
            DomainWindow(*bounds)
    with pytest.raises(ValueError):
        DomainWindow(0, 11, 0, 1).validate(_spec())
    with pytest.raises(ValueError):
        DomainWindow(0, 1, 0, 13).validate(_spec())
    with pytest.raises(ValueError):
        DomainWindow(0, 1, 0, 1).validate(_spec(name="time", shape=(30,), chunks=(12,), dtype="<f8"))


def test_assemble_block_matches_direct_slicing_for_every_window() -> None:
    """Every window of every time chunk equals the direct slice of the full array."""
    full = _full_array(20260912)
    spec = _spec()
    for time_chunk in range(3):
        chunks = _decoded_chunks(full, time_chunk)
        t0 = time_chunk * CHUNKS[0]
        stamps = min(CHUNKS[0], SHAPE[0] - t0)
        for lat_start in range(SHAPE[1]):
            for lat_stop in range(lat_start + 1, SHAPE[1] + 1):
                for lon_start in range(SHAPE[2]):
                    for lon_stop in range(lon_start + 1, SHAPE[2] + 1):
                        window = DomainWindow(lat_start, lat_stop, lon_start, lon_stop)
                        block = assemble_block(spec, window, time_chunk, chunks)
                        expected = full[t0 : t0 + stamps, lat_start:lat_stop, lon_start:lon_stop]
                        assert block.dtype == np.int16
                        assert np.array_equal(block, expected), (time_chunk, window)


def test_absent_chunks_read_as_fill() -> None:
    """A chunk recorded absent contributes only fill values."""
    full = _full_array(20260913)
    chunks = _decoded_chunks(full, 1)
    chunks[(1, 1)] = None
    block = assemble_block(_spec(), DomainWindow(0, 10, 0, 12), 1, chunks)
    expected = full[12:24].copy()
    expected[:, 4:8, 5:10] = FILL_VALUE
    assert np.array_equal(block, expected)


def test_missing_spatial_chunk_names_its_key() -> None:
    """A spatial chunk absent from the mapping raises KeyError with its chunk key."""
    chunks = _decoded_chunks(_full_array(1), 1)
    del chunks[(2, 2)]
    with pytest.raises(KeyError, match=r"APCP_surface/1\.2\.2"):
        assemble_block(_spec(), DomainWindow(0, 10, 0, 12), 1, chunks)


def test_assemble_block_rejects_bad_inputs() -> None:
    """Out-of-range time chunks and decoded chunks of the wrong shape or type raise ValueError."""
    full = _full_array(2)
    chunks = _decoded_chunks(full, 0)
    with pytest.raises(ValueError):
        assemble_block(_spec(), DomainWindow(0, 4, 0, 5), 3, chunks)
    wrong_shape = dict(chunks)
    wrong_shape[(0, 0)] = chunks[(0, 0)][:, :, :4]
    with pytest.raises(ValueError):
        assemble_block(_spec(), DomainWindow(0, 4, 0, 5), 0, wrong_shape)
    wrong_type = dict(chunks)
    wrong_type[(0, 0)] = chunks[(0, 0)].astype(np.float64)
    with pytest.raises(ValueError):
        assemble_block(_spec(), DomainWindow(0, 4, 0, 5), 0, wrong_type)
