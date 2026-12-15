"""Daily-mean temperature blocks of catalog storms from cached AORC chunks."""

from __future__ import annotations

import dataclasses
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pytest

pytest.importorskip("zstandard")

from stochastics.gridded.cache import ChunkCache  # noqa: E402
from stochastics.gridded.conventions import FILL_VALUE  # noqa: E402
from stochastics.gridded.mirror.extract import TemperatureExtractor, read_sampling_map  # noqa: E402
from stochastics.gridded.temperature import DailyTemperatureExtractor  # noqa: E402

pytestmark = pytest.mark.filterwarnings("ignore:Use `@` matmul instead of `\\*` mul operator:PendingDeprecationWarning")

FIXTURES = Path(__file__).resolve().parent / "fixtures" / "temperature"
YEAR = 2015
FIRST = "2015-12-31T00"
STAMPS = 106
"""Stamps 2015-12-31T00 through 2016-01-04T09: four whole days from 2015-12-31 and nine hours more."""

Store = Callable[..., dict[str, bytes]]
Put = Callable[..., dict[str, str]]


def _counts() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return varied temperature counts over the fixture's coordinates, with one missing count."""
    with np.load(FIXTURES / "inputs.npz") as archive:
        latitude, longitude = archive["latitude"], archive["longitude"]
    t, y, x = np.meshgrid(np.arange(STAMPS), np.arange(latitude.size), np.arange(longitude.size), indexing="ij")
    counts = (2600 + (t * 7 + y * 3 + x * 5) % 400).astype(np.int16)
    counts[30, :, :] = FILL_VALUE  # one hour missing everywhere (2016-01-01T06): day 1 of a block from 2015-12-31 is NaN
    return counts, latitude, longitude


@pytest.fixture
def cache(tmp_path: Path, synthetic_store: Store, synthetic_cache: Put) -> ChunkCache:
    """Return a cache holding one synthetic store of ``STAMPS`` hourly stamps."""
    counts, latitude, longitude = _counts()
    objects = synthetic_store(YEAR, FIRST, np.zeros_like(counts), latitude, longitude, chunks=(12, 16, 32),
                              temperature_counts=counts)
    store = ChunkCache(tmp_path / "cache")
    store.write_snapshot({YEAR: synthetic_cache(store, YEAR, objects)})
    return store


@pytest.fixture(scope="module")
def sampling_map() -> Any:
    """Return the committed six-hour sampling map of the fixture domain."""
    return read_sampling_map(FIXTURES / "test-domain.shg4k")


def _hourly(cache: ChunkCache, sampling_map: Any, start: np.datetime64, hours: int) -> np.ndarray:
    """Return the hourly kelvin fields stamped ``start + 1 h`` through ``start + hours h``, one window per hour."""
    extractor = TemperatureExtractor(cache, sampling_map, duration_hours=sampling_map.band_count)
    return np.stack([extractor.extract(start + np.timedelta64(hour, "h")).kelvin[0] for hour in range(hours)])


def _oracle(hourly: np.ndarray) -> np.ndarray:
    """Sum each day's hours in time order from 0.0 in binary64, divide by 24, round to binary32."""
    days = hourly.shape[0] // 24
    out = np.zeros((days,) + hourly.shape[1:], dtype=np.float64)
    for day in range(days):
        total = np.zeros(hourly.shape[1:], dtype=np.float64)
        for hour in range(24):
            total = total + hourly[24 * day + hour]
        out[day] = total / 24.0
    return out.astype(np.float32)


def test_daily_means_equal_the_sequential_hourly_mean_bit_for_bit(cache: ChunkCache, sampling_map: Any) -> None:
    """Day d is the mean of stamps B + (24d + 1) h through B + 24(d + 1) h, B 00:00 of the day holding E."""
    # Arrange
    extractor = DailyTemperatureExtractor(cache, sampling_map, days=3, antecedent_hours=2)
    # Act
    block = extractor.extract("2015-12-31T21")
    # Assert
    start = np.datetime64("2015-12-31T00", "s")  # E = 19:00, its calendar day starts at 00:00
    assert block.start == start and block.days == 3
    expected = _oracle(_hourly(cache, sampling_map, start, 72))
    assert np.array_equal(block.kelvin.view(np.uint32), expected.view(np.uint32))
    unsampled = np.isnan(block.kelvin[0])  # output cells the map samples from no domain cell
    assert np.isnan(block.kelvin[1]).all() and 0 < np.count_nonzero(~unsampled)
    assert np.array_equal(np.isnan(block.kelvin[2]), unsampled)
    assert block.missing_values == block.kelvin[1].size + 2 * int(np.count_nonzero(unsampled))
    assert not block.kelvin.flags.writeable


def test_the_window_shortens_where_the_archive_ends(cache: ChunkCache, sampling_map: Any) -> None:
    """``days`` is an upper bound: a window the archive ends inside holds only its whole days."""
    # Arrange
    extractor = DailyTemperatureExtractor(cache, sampling_map, days=21)
    # Act
    start, days = extractor.window("2015-12-31T19")
    block = extractor.extract("2015-12-31T19")
    # Assert
    assert days == 4 and block.days == 4  # 105 hours after 2015-12-31T00
    expected = _oracle(_hourly(cache, sampling_map, np.datetime64(start, "s"), 96))
    assert np.array_equal(block.kelvin.view(np.uint32), expected.view(np.uint32))


def test_a_band_that_does_not_divide_the_window_reads_a_remainder_window(cache: ChunkCache, sampling_map: Any) -> None:
    """With a nine-hour band the last day comes from a window that starts or ends inside the day; values are unchanged."""
    # Arrange
    nine = dataclasses.replace(sampling_map, band_count=9)
    six = DailyTemperatureExtractor(cache, sampling_map, days=4)
    # Act
    near_start = DailyTemperatureExtractor(cache, nine, days=2).extract("2015-12-31T19")  # remainder reads forward
    at_end = DailyTemperatureExtractor(cache, nine, days=4).extract("2015-12-31T19")  # remainder ends at the archive
    # Assert
    reference = six.extract("2015-12-31T19").kelvin
    assert np.array_equal(near_start.kelvin.view(np.uint32), reference[:2].view(np.uint32))
    assert np.array_equal(at_end.kelvin.view(np.uint32), reference.view(np.uint32))


def test_windows_before_the_archive_or_without_a_whole_day_are_refused(cache: ChunkCache, sampling_map: Any) -> None:
    """A window that starts before the first stamp, or holds no whole day, cannot be built."""
    # Arrange
    extractor = DailyTemperatureExtractor(cache, sampling_map, days=2, antecedent_hours=24)
    # Act and Assert
    with pytest.raises(ValueError, match="before the archive's first stamp"):
        extractor.window("2015-12-31T23")
    with pytest.raises(ValueError, match="less than one day"):
        DailyTemperatureExtractor(cache, sampling_map).window("2016-01-04T10")
    with pytest.raises(ValueError, match="days"):
        DailyTemperatureExtractor(cache, sampling_map, days=0)


def test_required_chunks_name_only_temperature_chunks_of_the_windows(cache: ChunkCache, sampling_map: Any) -> None:
    """The chunk plan covers every hour the daily means read, and only temperature chunks."""
    # Arrange
    extractor = DailyTemperatureExtractor(cache, sampling_map, days=3)
    # Act
    keys = extractor.required_chunks(["2015-12-31T19"])
    # Assert
    assert list(keys) == [YEAR]
    assert all(key.startswith("TMP_2maboveground/") for key in keys[YEAR])
    time_chunks = {int(key.split("/")[1].split(".")[0]) for key in keys[YEAR]}
    assert time_chunks == set(range(7))  # stamps 01:00 to 72 h later reach time index 72, chunk 6 of 12-stamp chunks


def test_filled_gaps_follow_the_hour_day_cell_rule() -> None:
    """24 hours: the unfilled mean; 23: their mean; fewer: linear in time; a cell with no value: the nearest cell's."""
    # Arrange
    from stochastics.gridded.temperature import fill_daily_gaps

    days, rows, columns = 5, 3, 4
    rng = np.random.default_rng(7)
    hourly = 270.0 + 10.0 * rng.random((days, 24, rows, columns))
    present = np.full((days, rows, columns), 24, dtype=np.int16)
    present[1, 0, 0] = 23  # one missing hour
    present[2, 0, 1] = 5  # most hours missing: interpolated between days 1 and 3
    present[0, 0, 2] = present[1, 0, 2] = 0  # missing at the block's start: the nearest later day
    present[:, 2, 3] = 0  # a cell with no day: the nearest cell, (2, 2)
    sums = np.zeros((days, rows, columns))
    for hour in range(24):
        sums += np.where(hour < present, hourly[:, hour], 0.0)
    # Act
    means = fill_daily_gaps(sums, present)
    # Assert
    complete = present == 24
    assert np.array_equal(means[complete].view(np.uint32), (sums[complete] / 24.0).astype(np.float32).view(np.uint32))
    assert means[1, 0, 0] == np.float32(sums[1, 0, 0] / 23.0)
    v1, v3 = float(means[1, 0, 1]), float(means[3, 0, 1])
    assert means[2, 0, 1] == np.float32(v1 + (v3 - v1) * ((2 - 1) / (3 - 1)))
    assert means[0, 0, 2] == means[2, 0, 2] and means[1, 0, 2] == means[2, 0, 2]
    assert np.array_equal(means[:, 2, 3], means[:, 2, 2])
    assert np.isfinite(means).all() and means.dtype == np.float32


def test_a_filled_block_changes_only_the_cell_days_missing_an_hour(cache: ChunkCache, sampling_map: Any) -> None:
    """The fixture misses one hour of day 1 everywhere: filled, that day is the mean of 23 hours; every other value is as before."""
    # Arrange
    from stochastics.catalog.blob import TEMPERATURE_GAP_FILL

    plain = DailyTemperatureExtractor(cache, sampling_map, days=3, antecedent_hours=2)
    filled = DailyTemperatureExtractor(cache, sampling_map, days=3, antecedent_hours=2, gap_fill=TEMPERATURE_GAP_FILL)
    # Act
    before = plain.extract("2015-12-31T21")
    after = filled.extract("2015-12-31T21")
    # Assert
    hourly = _hourly(cache, sampling_map, np.datetime64("2015-12-31T00", "s"), 72)
    sampled = ~np.isnan(before.kelvin[0])
    assert np.array_equal(after.kelvin[0][sampled].view(np.uint32), before.kelvin[0][sampled].view(np.uint32))
    assert np.array_equal(after.kelvin[2][sampled].view(np.uint32), before.kelvin[2][sampled].view(np.uint32))
    day = hourly[24:48]
    total = np.zeros(day.shape[1:])
    for hour in day:
        total = total + np.where(np.isnan(hour), 0.0, hour)
    assert np.array_equal(after.kelvin[1][sampled].view(np.uint32), (total / 23.0).astype(np.float32)[sampled].view(np.uint32))
    assert after.missing_values == 0 and np.isfinite(after.kelvin).all()
    assert after.filled_values == before.missing_values
    with pytest.raises(ValueError, match="gap_fill"):
        DailyTemperatureExtractor(cache, sampling_map, gap_fill="nearest")


def test_staged_blocks_and_layout_equal_the_stream_bit_for_bit(cache: ChunkCache, sampling_map: Any, tmp_path: Path) -> None:
    """Staging extracts every block once to a file; its layout (fingerprint included) and blocks are the stream's."""
    # Arrange
    dates = ["2015-12-31T19", "2016-01-01T05", "2016-01-02T11"]
    with DailyTemperatureExtractor(cache, sampling_map, days=2) as extractor:
        layout, blocks = extractor.stream(dates)
        expected = [block.copy() for block in blocks]
    # Act
    with DailyTemperatureExtractor(cache, sampling_map, days=2) as extractor:
        staged_layout, staged = extractor.staged(dates, tmp_path / "temperature.zst")
        got = list(staged)
    # Assert
    assert staged_layout == layout
    assert len(got) == len(expected)
    for block, reference in zip(got, expected, strict=True):
        assert block.shape == reference.shape and not block.flags.writeable
        assert np.array_equal(block.view(np.uint32), reference.view(np.uint32))


def test_staging_fetches_a_year_before_its_first_storm_and_drops_it_after_its_last(cache: ChunkCache, sampling_map: Any,
                                                                                   tmp_path: Path) -> None:
    """``fetch`` gets a store year's keys once, before any block reads it; ``drop`` runs once, after the last block that reads it."""
    # Arrange
    dates = ["2015-12-31T19", "2016-01-01T05"]
    calls: list[tuple[str, int, int]] = []
    with DailyTemperatureExtractor(cache, sampling_map, days=2) as extractor:
        wanted = extractor.required_chunks(dates)

        def fetch(year: int, keys: list[str]) -> None:
            assert keys == wanted[year]
            calls.append(("fetch", year, len(keys)))

        def drop(year: int) -> None:
            calls.append(("drop", year, 0))
            cache.evict(year)

        # Act
        _, blocks = extractor.staged(dates, tmp_path / "temperature.zst", fetch=fetch, drop=drop)
        got = list(blocks)
    # Assert
    assert calls == [("fetch", YEAR, len(wanted[YEAR])), ("drop", YEAR, 0)]
    assert not cache.store_dir(YEAR).exists() and len(got) == 2
