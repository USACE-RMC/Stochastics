"""Tests for the RainyDay2 rainfall archive: decode, validation, file layout, round trip, determinism, cache export.

The cache export is checked against the daily files the slam-plugin writer (``zarr_to_daily_netcdf``
at acb2edd) wrote from the same counts, stored under ``fixtures/rainyday`` with the record of the
run (``evidence.json``) and the script that produced it (``reference_run.py``).
"""

from __future__ import annotations

import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import pytest

from stochastics.exports import rainyday
from stochastics.exports.rainyday import (
    CALENDAR,
    FILL_VALUE,
    RAINRATE_UNITS,
    TIME_UNITS,
    VARIABLES,
    DailyRainfall,
    day_file_name,
    rainrate_from_counts,
    rainyday_configuration,
)

FIXTURES = Path(__file__).parent / "fixtures" / "rainyday"
SCALE_FACTOR = 0.10000000149011612
DAYS = ("1980-05-01", "1980-05-02")


def _grid(rows: int = 5, columns: int = 6) -> tuple[np.ndarray, np.ndarray]:
    """Return AORC-like ascending coordinates one 120th of a degree apart."""
    return 37.004166666666666 + np.arange(rows) / 120.0, -105.99583333333334 + np.arange(columns) / 120.0


def _day(day: str = "1980-05-01", seed: int = 7) -> DailyRainfall:
    """Return one day of random rates with a few missing cells."""
    latitude, longitude = _grid()
    rng = np.random.default_rng(seed)
    rate = rng.uniform(0.0, 12.0, (24, latitude.size, longitude.size)).astype(np.float32)
    rate[rng.random(rate.shape) < 0.05] = np.float32(FILL_VALUE)
    return DailyRainfall(day, latitude, longitude, rate)


def _bits(values: np.ndarray) -> np.ndarray:
    """Return the raw bits of a binary32 or binary64 array."""
    return values.view(np.uint32 if values.dtype == np.float32 else np.uint64)


# Decode


def test_rainrate_from_counts_is_legacy_float32_for_every_count() -> None:
    # Arrange
    counts = np.arange(-32768, 32768, dtype=np.int64).astype(np.int16)
    expected = (counts.astype(np.float64) * SCALE_FACTOR).astype(np.float32)
    expected[counts == -32767] = np.float32(FILL_VALUE)

    # Act
    rate = rainrate_from_counts(counts)

    # Assert
    assert rate.dtype == np.float32
    assert np.array_equal(_bits(rate), _bits(expected))


def test_rainrate_from_counts_refuses_other_integer_types() -> None:
    # Act / Assert
    with pytest.raises(ValueError, match="16-bit signed"):
        rainrate_from_counts(np.zeros(3, dtype=np.int32))


# Validation


def test_daily_rainfall_stores_nan_as_fill_and_read_only_copies() -> None:
    # Arrange
    latitude, longitude = _grid()
    rate = np.zeros((24, 5, 6), dtype=np.float32)
    rate[2, 1, 1] = np.nan

    # Act
    day = DailyRainfall("1980-05-01", latitude, longitude, rate)

    # Assert
    assert day.rainrate[2, 1, 1] == np.float32(FILL_VALUE)
    assert np.isnan(rate[2, 1, 1])
    assert not day.rainrate.flags.writeable and not day.latitude.flags.writeable
    assert day.day == np.datetime64("1980-05-01")
    assert day.stamps[0] == np.datetime64("1980-05-01T00:00:00") and day.stamps[-1] == np.datetime64("1980-05-01T23")
    assert day.time_minutes[1] - day.time_minutes[0] == 60.0


@pytest.mark.parametrize(("change", "message"), [
    ({"rainrate": np.zeros((24, 5, 6), dtype=np.float64)}, "float32"),
    ({"rainrate": np.zeros((23, 5, 6), dtype=np.float32)}, "shape"),
    ({"rainrate": np.full((24, 5, 6), -1.0, dtype=np.float32)}, "not negative"),
    ({"rainrate": np.full((24, 5, 6), np.inf, dtype=np.float32)}, "finite"),
    ({"latitude": _grid()[0][::-1].copy()}, "ascending"),
    ({"latitude": _grid()[0].astype(np.float32)}, "float64"),
    ({"longitude": -106.0 + np.arange(6) / 60.0}, "square"),
    ({"day": "1980-05-01T03"}, "whole calendar day"),
    ({"day": 5}, "calendar date"),
    ({"day": "0999-12-31"}, "four-digit"),
])
def test_daily_rainfall_refuses_invalid_fields(change: dict, message: str) -> None:
    # Arrange
    latitude, longitude = _grid()
    fields = {"day": "1980-05-01", "latitude": latitude, "longitude": longitude,
              "rainrate": np.zeros((24, 5, 6), dtype=np.float32)}
    fields.update(change)

    # Act / Assert
    with pytest.raises(ValueError, match=message):
        DailyRainfall(**fields)


def test_day_file_name_and_configuration() -> None:
    # Act
    name = day_file_name("AORC", "1980-05-01")
    configuration = rainyday_configuration(Path("archive") / "daily", "AORC")

    # Assert
    assert name == "AORC.19800501.nc"
    assert configuration == {"RAINPATH": "archive/daily/AORC.*.nc",
                             "VARIABLES": {"rainname": "rainrate", "latname": "latitude", "longname": "longitude"}}
    assert list(configuration["VARIABLES"].values()) == ["rainrate", "latitude", "longitude"]
    configuration["VARIABLES"]["rainname"] = "changed"
    assert VARIABLES["rainname"] == "rainrate"


@pytest.mark.parametrize("prefix", ["", "AORC*", "a/b", "a b", "AORC201905", "x123456"])
def test_prefix_refuses_what_rainyday_or_a_glob_misreads(prefix: str) -> None:
    # Act / Assert
    with pytest.raises(ValueError, match="prefix"):
        day_file_name(prefix, "1980-05-01")


@pytest.mark.parametrize("prefix", ["D:AORC", "AORC:x", "a\\b", "a<b", "a>b", "a|b", 'a"b'])
def test_prefix_refuses_characters_windows_reserves(prefix: str) -> None:
    # Act / Assert: "D:AORC" joins to a path on drive D, "AORC:x" names an NTFS stream of the file "AORC".
    with pytest.raises(ValueError, match="prefix"):
        day_file_name(prefix, "1980-05-01")
    with pytest.raises(ValueError, match="prefix"):
        rainyday_configuration("archive", prefix)


@pytest.mark.parametrize("directory", ["arch*ive", "archive?", "archive/[daily]"])
def test_configuration_refuses_a_directory_a_glob_misreads(directory: str) -> None:
    # Act / Assert: RainyDay2 globs RAINPATH, so the directory must match only itself.
    with pytest.raises(ValueError, match="directory"):
        rainyday_configuration(directory, "AORC")


def test_configuration_accepts_a_drive_colon() -> None:
    # Act / Assert: a colon is no glob character, so a drive-qualified directory is kept as it is.
    assert rainyday_configuration("D:archive", "AORC")["RAINPATH"] == "D:archive/AORC.*.nc"


def test_prefix_accepts_short_digit_runs() -> None:
    # Act / Assert
    assert day_file_name("aorc-v1.1", "2024-01-31") == "aorc-v1.1.20240131.nc"
    assert day_file_name("AORC2019", "2019-07-04") == "AORC2019.20190704.nc"


def test_module_imports_without_netcdf_and_names_the_extra(monkeypatch: pytest.MonkeyPatch) -> None:
    # Arrange
    monkeypatch.setitem(sys.modules, "netCDF4", None)

    # Act / Assert
    with pytest.raises(ImportError, match=r"hydrostochastics\[netcdf\]"):
        rainyday.read_rainyday_day("missing.nc")


# Files


def test_written_file_follows_the_contract(tmp_path: Path) -> None:
    # Arrange
    netcdf = pytest.importorskip("netCDF4")
    day = _day()

    # Act
    path = rainyday.write_rainyday_day(tmp_path / day_file_name("AORC", day.day), day)

    # Assert
    with netcdf.Dataset(path) as dataset:
        dataset.set_auto_maskandscale(False)
        assert dataset.data_model == "NETCDF4"
        assert {name: len(dim) for name, dim in dataset.dimensions.items()} == {"time": 24, "latitude": 5,
                                                                                 "longitude": 6}
        assert list(dataset.variables) == ["time", "latitude", "longitude", "rainrate"]
        time_variable, rain = dataset.variables["time"], dataset.variables["rainrate"]
        assert time_variable.dtype == np.float64 and time_variable.dimensions == ("time",)
        assert {key: time_variable.getncattr(key) for key in time_variable.ncattrs()} == {
            "units": TIME_UNITS, "calendar": CALENDAR}
        assert dataset.variables["latitude"].dtype == np.float64 and dataset.variables["longitude"].dtype == np.float64
        assert rain.dtype == np.float32 and rain.dimensions == ("time", "latitude", "longitude")
        assert rain.units == RAINRATE_UNITS
        assert rain.getncattr("_FillValue").dtype == np.float32 and rain.getncattr("_FillValue") == -9999.0
        minutes = time_variable[:]
        assert minutes[0] == (np.datetime64("1980-05-01T00:00", "m") - np.datetime64("1970-01-01T00:00", "m")).astype(
            np.int64)
        assert np.array_equal(np.diff(minutes), np.full(23, 60.0))
        assert np.array_equal(_bits(dataset.variables["latitude"][:]), _bits(day.latitude))
        assert np.array_equal(_bits(rain[:]), _bits(day.rainrate))
    assert not list(tmp_path.glob("*.partial"))


def test_round_trip_is_bit_for_bit(tmp_path: Path) -> None:
    # Arrange
    pytest.importorskip("netCDF4")
    day = _day()

    # Act
    back = rainyday.read_rainyday_day(rainyday.write_rainyday_day(tmp_path / "AORC.19800501.nc", day))

    # Assert
    assert back.day == day.day
    for name in ("latitude", "longitude", "rainrate"):
        assert np.array_equal(_bits(getattr(back, name)), _bits(getattr(day, name)))


def test_two_writes_of_the_same_input_are_identical(tmp_path: Path) -> None:
    # Arrange
    pytest.importorskip("netCDF4")
    day = _day()

    # Act: the pause would expose any creation or modification time recorded in the file.
    first = rainyday.write_rainyday_day(tmp_path / "first" / "AORC.19800501.nc", day)
    time.sleep(1.1)
    second = rainyday.write_rainyday_day(tmp_path / "second" / "AORC.19800501.nc", day)

    # Assert
    assert hashlib.sha256(first.read_bytes()).digest() == hashlib.sha256(second.read_bytes()).digest()


def test_compression_changes_bytes_never_values(tmp_path: Path) -> None:
    # Arrange
    pytest.importorskip("netCDF4")
    day = _day()

    # Act
    plain = rainyday.write_rainyday_day(tmp_path / "plain.nc", day, compression_level=0)
    packed = rainyday.write_rainyday_day(tmp_path / "packed.nc", day, compression_level=9)

    # Assert
    assert np.array_equal(_bits(rainyday.read_rainyday_day(plain).rainrate),
                          _bits(rainyday.read_rainyday_day(packed).rainrate))
    with pytest.raises(ValueError, match="compression_level"):
        rainyday.write_rainyday_day(tmp_path / "bad.nc", day, compression_level=10)


def test_reader_refuses_a_file_outside_the_contract(tmp_path: Path) -> None:
    # Arrange
    netcdf = pytest.importorskip("netCDF4")
    path = rainyday.write_rainyday_day(tmp_path / "AORC.19800501.nc", _day())
    with netcdf.Dataset(path, "a") as dataset:
        dataset.variables["time"].units = "hours since 1970-01-01"

    # Act / Assert
    with pytest.raises(ValueError, match="time must have units"):
        rainyday.read_rainyday_day(path)


def test_write_archive_names_files_and_refuses_mixed_input(tmp_path: Path) -> None:
    # Arrange
    pytest.importorskip("netCDF4")
    first, second = _day("1980-05-01", 1), _day("1980-05-02", 2)
    latitude, longitude = _grid(5, 7)
    other_grid = DailyRainfall("1980-05-03", latitude[:5], longitude[:6] + 0.5, np.zeros((24, 5, 6), np.float32))

    # Act
    paths = rainyday.write_rainyday_archive(tmp_path / "archive", "AORC", [first, second])

    # Assert
    assert [path.name for path in paths] == ["AORC.19800501.nc", "AORC.19800502.nc"]
    with pytest.raises(ValueError, match="more than once"):
        rainyday.write_rainyday_archive(tmp_path / "again", "AORC", [first, first])
    with pytest.raises(ValueError, match="grid"):
        rainyday.write_rainyday_archive(tmp_path / "again", "AORC", [first, other_grid])
    with pytest.raises(TypeError, match="DailyRainfall"):
        rainyday.write_rainyday_archive(tmp_path / "again", "AORC", [first, "1980-05-02"])
    assert not (tmp_path / "again").exists()


# Export from the chunk cache


def _cache_from_fixture(tmp_path: Path, first_stamp: str | None = None):
    """Write the fixture counts as a 1980 store into a new cache; return the cache, grid and input."""
    pytest.importorskip("zstandard")
    from gridded.conftest import build_synthetic_store, put_synthetic_store

    from stochastics.gridded.cache import ChunkCache
    from stochastics.gridded.scan_geometry import GeometryGrid

    data = np.load(FIXTURES / "input.npz")
    stamp = first_stamp if first_stamp is not None else str(data["first_stamp"])
    objects = build_synthetic_store(1980, stamp, data["counts"], data["latitude"], data["longitude"])
    cache = ChunkCache(tmp_path / "cache")
    cache.write_snapshot({1980: put_synthetic_store(cache, 1980, objects, absent=[str(data["absent_chunk"])])})
    lat0, lat1, lon0, lon1 = (int(value) for value in data["window"])
    grid = GeometryGrid(lat0, lon0, lat1 - lat0, lon1 - lon0, float(data["latitude"][lat0]),
                        float(data["longitude"][lon0]), 1 / 120, 1 / 120)
    return cache, grid, data


def test_export_matches_the_reference_writer_bit_for_bit(tmp_path: Path) -> None:
    # Arrange
    netcdf = pytest.importorskip("netCDF4")
    cache, grid, _ = _cache_from_fixture(tmp_path)

    # Act
    written = rainyday.export_rainyday_archive(cache, grid, DAYS, tmp_path / "ours", "AORC")

    # Assert: same dimensions, coordinates and stamps; every value is the binary32 conversion of the reference
    # writer's binary64 value (legacy-float32 is the binary32 rounding of the store-declared product), and the
    # missing cells coincide.
    assert [item.path.name for item in written] == ["AORC.19800501.nc", "AORC.19800502.nc"]
    assert all(item.unseen_stamps == () for item in written)
    for item in written:
        ours = rainyday.read_rainyday_day(item.path)
        with netcdf.Dataset(FIXTURES / "slam-plugin-acb2edd" / item.path.name) as reference:
            reference.set_auto_maskandscale(False)
            assert {name: len(dim) for name, dim in reference.dimensions.items()} == {
                "time": 24, "latitude": grid.rows, "longitude": grid.columns}
            assert np.array_equal(_bits(reference.variables["latitude"][:]), _bits(ours.latitude))
            assert np.array_equal(_bits(reference.variables["longitude"][:]), _bits(ours.longitude))
            seconds = reference.variables["time"][:]
            assert reference.variables["time"].units == "seconds since 1970-01-01"
            assert np.array_equal(seconds.astype(np.int64).astype("datetime64[s]"), ours.stamps)
            values = np.asarray(reference.variables["APCP_surface"][:], dtype=np.float64)
        missing = np.isnan(values)
        assert np.array_equal(ours.rainrate == np.float32(FILL_VALUE), missing)
        assert np.array_equal(_bits(values[~missing].astype(np.float32)), _bits(ours.rainrate[~missing]))
        assert missing.any() and (~missing).any()


def test_recorded_evidence_shows_rainyday_accepts_the_archive() -> None:
    # Arrange
    evidence = json.loads((FIXTURES / "evidence.json").read_text(encoding="utf-8"))

    # Act
    runs = evidence["rainyday"]

    # Assert
    assert set(runs) == {"90d88d0", "1b6397a"}
    for run in runs.values():
        assert run["accepted"] is True
        assert run["createfilelist"] == {"files": ["AORC.19800501.nc", "AORC.19800502.nc"], "nyears": 1}
        assert run["rainprop_setup"]["timeres_minutes"] == 60
        assert all(all(read[key] for key in read if key.endswith("equal")) for read in run["readnetcdf"])
    for comparison in evidence["comparison"]:
        assert comparison["ours_equal_binary32_of_reference_bitwise"] is True
        assert comparison["missing_cells_coincide"] is True


def test_export_fills_unseen_stamps_and_refuses_days_without_data(tmp_path: Path) -> None:
    # Arrange: the store starts five hours into the first day.
    pytest.importorskip("netCDF4")
    cache, grid, _ = _cache_from_fixture(tmp_path, first_stamp="1980-05-01T05:00:00")

    # Act
    (written,) = rainyday.export_rainyday_archive(cache, grid, ["1980-05-01"], tmp_path / "ours")

    # Assert
    assert written.unseen_stamps == tuple(np.datetime64(f"1980-05-01T0{hour}:00:00") for hour in range(5))
    day = rainyday.read_rainyday_day(written.path)
    assert np.all(day.rainrate[:5] == np.float32(FILL_VALUE))
    assert not np.all(day.rainrate[5:] == np.float32(FILL_VALUE))
    with pytest.raises(LookupError, match="any stamp of 1980-04-30"):
        rainyday.export_rainyday_archive(cache, grid, ["1980-04-30"], tmp_path / "none")


def test_export_refuses_bad_requests(tmp_path: Path) -> None:
    # Arrange
    pytest.importorskip("netCDF4")
    from stochastics.gridded.scan_geometry import GeometryGrid

    cache, grid, data = _cache_from_fixture(tmp_path)
    shifted = GeometryGrid(grid.lat_index0, grid.lon_index0, grid.rows, grid.columns, grid.lat_first + 0.001,
                           grid.lon_first, grid.resolution_x, grid.resolution_y)

    # Act / Assert
    with pytest.raises(LookupError, match="1981"):
        rainyday.export_rainyday_archive(cache, grid, ["1981-01-01"], tmp_path / "out")
    with pytest.raises(ValueError, match="differ from the grid"):
        rainyday.export_rainyday_archive(cache, shifted, DAYS, tmp_path / "out")
    with pytest.raises(ValueError, match="repeat"):
        rainyday.export_rainyday_archive(cache, grid, [DAYS[0], DAYS[0]], tmp_path / "out")
    with pytest.raises(ValueError, match="at least one"):
        rainyday.export_rainyday_archive(cache, grid, [], tmp_path / "out")
    with pytest.raises(TypeError, match="ScanGeometry"):
        rainyday.export_rainyday_archive(cache, data, DAYS, tmp_path / "out")
    assert not (tmp_path / "out").exists()


def test_storm_days_day_range_and_the_day_windows() -> None:
    from datetime import datetime

    from stochastics.exports.rainyday import day_range, day_scan_ranges, day_windows, storm_days

    # A 48-hour storm from 22:00 reads the stamps 23:00 of its first day through 22:00 two days later.
    assert storm_days(datetime(2015, 12, 6, 22), 48) == [datetime(2015, 12, 6), datetime(2015, 12, 7),
                                                         datetime(2015, 12, 8)]
    # A storm starting at 23:00 begins with the 00 stamp of the next day; one ending at 23:00 stays in its day.
    assert storm_days(datetime(2015, 12, 6, 23), 24) == [datetime(2015, 12, 7)]
    assert storm_days(datetime(2015, 12, 7), 6, step_hours=2.0) == [datetime(2015, 12, 7)]
    assert day_range(datetime(2015, 12, 30, 7), datetime(2016, 1, 1, 3)) == [
        datetime(2015, 12, 30), datetime(2015, 12, 31), datetime(2016, 1, 1)]
    with pytest.raises(ValueError, match="precedes"):
        day_range(datetime(2016, 1, 2), datetime(2016, 1, 1, 23))
    assert day_windows([datetime(2015, 12, 7), datetime(2016, 1, 1)]) == [
        (datetime(2015, 12, 6, 23), 24), (datetime(2015, 12, 31, 23), 24)]
    days = [np.datetime64("2001-06-03"), np.datetime64("2000-06-01"), np.datetime64("2001-06-01"),
            np.datetime64("2000-06-02")]
    ranges = day_scan_ranges(days)
    assert ranges == [(np.datetime64("2000-05-31T23:00:00"), np.datetime64("2000-06-01T23:00:00"), 24),
                      (np.datetime64("2001-05-31T23:00:00"), np.datetime64("2001-06-02T23:00:00"), 24)]
    assert all(first.dtype == np.dtype("datetime64[s]") for first, _, _ in ranges)
    with pytest.raises(ValueError, match="steps"):
        storm_days(datetime(2015, 12, 7), 0)


def test_day_stamps_are_the_hours_00_through_23_of_each_day() -> None:
    from stochastics.exports.rainyday import day_stamps

    stamps = day_stamps([np.datetime64("2000-02-29"), "2001-01-01"])
    assert stamps.shape == (2, 24) and stamps.dtype == np.dtype("datetime64[s]")
    assert stamps[0, 0] == np.datetime64("2000-02-29T00:00:00") and stamps[1, 23] == np.datetime64("2001-01-01T23:00:00")
    assert day_stamps([]).shape == (0, 24)
    with pytest.raises(ValueError, match="NaT"):
        day_stamps([np.datetime64("NaT", "D")])
