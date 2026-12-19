"""Tests for the hourly pass: the record, the hourly transform, and the streaming state against brute force."""

from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("scipy")
pytest.importorskip("zstandard")
pytest.importorskip("stochastics")

from stochastics.study.sst_steps.day_cube import placement_cube, window_depths
from stochastics.study.sst_steps.hour_pass import (
    PEAK_FLOOR_IN,
    SEPARATIONS_H,
    TIE_DECIMALS,
    WINDOW_H,
    HourlyRecord,
    HourStream,
    RecordWriter,
    hour_depths,
    hour_spectra,
    window_rows,
)
from stochastics.study.sst_steps.site_pot import BIN_IN, BINS


def test_the_record_reads_back_any_span_of_hours(tmp_path):
    rng = np.random.default_rng(1)
    hourly = rng.integers(0, 3000, size=(24 * 5, 6, 7)) * (rng.random((24 * 5, 6, 7)) < 0.2)
    writer = RecordWriter(tmp_path, (6, 7))
    writer.write(hourly[:48])
    writer.write(hourly[48:])
    writer.close({"note": "test"})
    record = HourlyRecord(tmp_path)
    assert record.days == 5 and record.manifest["note"] == "test"
    assert np.array_equal(record.hours(0, 120), hourly)
    assert np.array_equal(record.hours(37, 50), hourly[37:87])
    with pytest.raises(ValueError):
        record.hours(100, 30)


def test_the_record_refuses_counts_past_16_bits(tmp_path):
    writer = RecordWriter(tmp_path, (2, 2))
    with pytest.raises(ValueError):
        writer.write(np.full((24, 2, 2), 70000))


def test_hourly_depths_summed_over_72_hours_equal_the_daily_cube(tmp_path):
    rng = np.random.default_rng(2)
    shape, days = (14, 16), 5
    hourly = (rng.integers(0, 400, size=(24 * days, *shape)) * (rng.random((24 * days, *shape)) < 0.3)).astype(np.int32)
    cells = np.array([r * shape[1] + c for r in range(3, 6) for c in range(4, 8)])
    weights = rng.random(cells.size) + 0.5
    row_shift, column_shift = np.array([0, -3, 2, 8, -3]), np.array([0, -4, 5, 8, 7])
    normal = rng.random(shape) + 0.5
    np.save(tmp_path / "days.npy", hourly.reshape(days, 24, *shape).sum(axis=1).astype(np.uint16))
    for grid in (None, normal):
        placement_cube(tmp_path / "days.npy", cells, weights, grid, row_shift, column_shift, tmp_path / "cube.npy")
        daily = window_depths(np.load(tmp_path / "cube.npy"))
        pad, spectra, divisors = hour_spectra(cells, weights, [grid], shape)
        per_hour = hour_depths(hourly, pad, spectra[0], divisors[0], row_shift % pad[0], column_shift % pad[1])
        windows = np.array([per_hour[24 * d:24 * d + WINDOW_H].sum(axis=0) for d in range(days - 2)])
        np.testing.assert_allclose(windows, daily, atol=1e-5)


def test_window_rows_read_back_from_the_record_equal_the_hourly_sum(tmp_path):
    rng = np.random.default_rng(4)
    shape = (12, 13)
    hourly = (rng.integers(0, 500, size=(24 * 4, *shape)) * (rng.random((24 * 4, *shape)) < 0.3)).astype(np.int32)
    writer = RecordWriter(tmp_path, shape)
    writer.write(hourly)
    writer.close()
    cells = np.array([r * shape[1] + c for r in range(2, 5) for c in range(3, 6)])
    weights = rng.random(cells.size) + 0.5
    row_shift, column_shift = np.array([0, 4, -2, 6]), np.array([0, 5, -3, 6])
    normal = rng.random(shape) + 0.5
    pad, spectra, divisors = hour_spectra(cells, weights, [normal], shape)
    rows, columns = row_shift % pad[0], column_shift % pad[1]
    per_hour = hour_depths(hourly, pad, spectra[0], divisors[0], rows, columns)
    starts = np.array([0, 5, 23])
    got = window_rows(HourlyRecord(tmp_path), starts, pad, spectra[0], divisors[0], rows, columns)
    np.testing.assert_allclose(got, [per_hour[s:s + WINDOW_H].sum(axis=0) for s in starts], atol=1e-5)


def brute_force(per_hour, start_days, blocks, home, sampled):
    """Every quantity of the stream, the slow way."""
    starts = start_days * 24
    depths = np.zeros((starts, per_hour.shape[1]), dtype=np.float32)
    for s in range(starts):
        if s + WINDOW_H <= per_hour.shape[0]:
            depths[s] = per_hour[s:s + WINDOW_H].sum(axis=0)
    compared = np.round(depths, TIE_DECIMALS)
    out = {"depths": depths, "hist": {}, "events": {}}
    for separation in SEPARATIONS_H:
        reach = separation - 1
        hist = np.zeros((int(blocks.max()) + 1, BINS + 1), dtype=np.int64)
        events = set()
        for s in range(starts):
            lo, hi = max(0, s - reach), min(starts, s + reach + 1)
            for x in range(depths.shape[1]):
                value = compared[s, x]
                if value > 0 and value == compared[lo:hi, x].max() and (s == lo or value > compared[lo:s, x].max()):
                    hist[blocks[s // 24], int(np.ceil(np.round(float(depths[s, x]) / BIN_IN, 6)))] += 1
                    if x in sampled:
                        events.add((s, int(np.flatnonzero(sampled == x)[0])))
        out["hist"][separation], out["events"][separation] = hist, events
    peak = np.round(depths.max(axis=1), TIE_DECIMALS)
    reach = min(SEPARATIONS_H) - 1
    out["peaks"] = [s for s in range(starts) if peak[s] >= PEAK_FLOOR_IN and peak[s] == peak[max(0, s - reach):s + reach + 1].max()
                    and (s == 0 or peak[s] > peak[max(0, s - reach):s].max())]
    by_day = depths.reshape(start_days, 24, -1)
    out["day_max"], out["day_hour"] = by_day.max(axis=1), by_day.argmax(axis=1)
    out["home"] = depths[:, home]
    return out


@pytest.mark.parametrize("chunks", [[24 * 13], [48, 24, 96, 72, 24, 48]])
def test_the_stream_matches_brute_force_in_any_chunking(chunks):
    rng = np.random.default_rng(3)
    start_days, record_days, placements = 10, 13, 6
    per_hour = rng.gamma(0.3, 0.05, size=(24 * record_days, placements)) * (rng.random((24 * record_days, placements)) < 0.15)
    per_hour[100:140] = 0.0  # a dry spell makes plateaus
    per_hour[60, 2] = 3.0  # one deep storm at one placement
    blocks = np.array([0] * 4 + [1] * 6)
    sampled = np.array([0, 2, 5])
    stream = HourStream(placements, start_days, blocks, 2, sampled, None, "test")
    hour = 0
    for size in chunks:
        stream.push(hour, per_hour[hour:hour + size])
        hour += size
    stream.finish()
    truth = brute_force(per_hour, start_days, blocks, 2, sampled)
    for separation in SEPARATIONS_H:
        assert np.array_equal(stream.hist[separation], truth["hist"][separation])
        starts, sites, depths = stream.events[separation]
        assert set(zip(starts.tolist(), sites.tolist())) == truth["events"][separation]
    np.testing.assert_allclose(stream.r, truth["depths"].max(axis=1), atol=1e-6)
    np.testing.assert_allclose(stream.home_series, truth["home"], atol=1e-6)
    assert stream.peak_starts == truth["peaks"]
    np.testing.assert_allclose(stream.peak_rows, truth["depths"][truth["peaks"]], atol=1e-6)
    np.testing.assert_allclose(stream.day_max, truth["day_max"], atol=1e-6)
    assert np.array_equal(stream.day_hour, truth["day_hour"])
    assert stream.hist[72].sum() >= stream.hist[96].sum() > 0


def test_the_stream_refuses_hours_out_of_order():
    stream = HourStream(2, 4, np.zeros(4, dtype=np.int64), 0, np.array([0]), None, "test")
    stream.push(0, np.zeros((24, 2)))
    with pytest.raises(ValueError):
        stream.push(48, np.zeros((24, 2)))


def test_record_never_narrows_invalid_counts_or_reads_negative_spans(tmp_path):
    from stochastics.study.sst_steps.pot_build import storm_sources

    writer = RecordWriter(tmp_path, (1, 2))
    for value in [.9, np.nan, np.inf, -1., 65536.]:
        with pytest.raises(ValueError):
            writer.write(np.full((24, 1, 2), value))
    writer.write(np.ones((24, 1, 2), dtype=np.uint16))
    writer.close()
    record = HourlyRecord(tmp_path)
    assert record.hours(24, 0).shape == (0, 1, 2)
    for count in [-1, 1.5, True]:
        with pytest.raises(ValueError, match="count"):
            record.hours(8, count)
    with pytest.raises(ValueError, match="weights"):
        storm_sources(tmp_path, np.array([0]), 12, np.array([0, 1]), np.array([2., -1.]))
