"""stochastics.domain.grid: the search window and the trimmed block resample of aorc_to_daily_nc."""

from __future__ import annotations

import numpy as np
import pytest

from stochastics.domain import coarsen, coarsening_factor, search_window

LATITUDE = 30.0 + 0.25 * np.arange(9)
LONGITUDE = -100.0 + 0.25 * np.arange(11)


def test_search_window_is_inclusive_and_buffered() -> None:
    rows, columns = search_window(LATITUDE, LONGITUDE, (-99.5, 30.5, -99.0, 31.0), 0.25)
    assert (rows.start, rows.stop, columns.start, columns.stop) == (1, 6, 1, 6)
    assert search_window(LATITUDE, LONGITUDE, (10.0, 10.0, 11.0, 11.0), 0.0) is None
    with pytest.raises(ValueError, match="buffer"):
        search_window(LATITUDE, LONGITUDE, (0, 0, 1, 1), -1.0)


def test_coarsening_factor_rounds_the_spacing_ratio() -> None:
    assert coarsening_factor(LATITUDE, None) == 1
    assert coarsening_factor(LATITUDE, 0) == 1
    assert coarsening_factor(LATITUDE, 4) == 1
    assert coarsening_factor(LATITUDE, 4 * 0.25 * 111.32) == 4
    with pytest.raises(ValueError, match="target"):
        coarsening_factor(LATITUDE, -4)


def test_coarsen_trims_and_skips_missing_values() -> None:
    values = np.arange(2 * 9 * 11, dtype=np.float32).reshape(2, 9, 11)
    values[0, 0:2, 0:2] = np.nan
    values[1, 0, 0] = np.nan
    mean, latitude, longitude = coarsen(values, LATITUDE, LONGITUDE, 2)
    assert mean.shape == (2, 4, 5) and mean.dtype == np.float32
    assert np.isnan(mean[0, 0, 0])
    assert mean[1, 0, 0] == np.float32(np.mean(values[1, 0:2, 0:2][~np.isnan(values[1, 0:2, 0:2])]))
    np.testing.assert_array_equal(latitude, (LATITUDE[0:8:2] + LATITUDE[1:8:2]) / 2)
    np.testing.assert_array_equal(longitude, (LONGITUDE[0:10:2] + LONGITUDE[1:10:2]) / 2)
    total, _, _ = coarsen(values, LATITUDE, LONGITUDE, 2, "sum")
    assert total[0, 0, 0] == 0.0
    peak, _, _ = coarsen(values, LATITUDE, LONGITUDE, 2, "max")
    assert np.isnan(peak[0, 0, 0]) and peak[1, 3, 4] == values[1, 7, 9]
    same, _, _ = coarsen(values, LATITUDE, LONGITUDE, 1)
    np.testing.assert_array_equal(same, values)


def test_coarsen_checks_its_arguments() -> None:
    values = np.zeros((1, 9, 11), dtype=np.float32)
    with pytest.raises(ValueError, match="factor"):
        coarsen(values, LATITUDE, LONGITUDE, 0)
    with pytest.raises(ValueError, match="exceeds"):
        coarsen(values, LATITUDE, LONGITUDE, 10)
    with pytest.raises(ValueError, match="reducer"):
        coarsen(values, LATITUDE, LONGITUDE, 2, "median")
    with pytest.raises(ValueError, match="shape"):
        coarsen(values[:, 1:], LATITUDE, LONGITUDE, 2)


def test_search_window_grid_takes_the_window_and_its_coordinate_resolutions() -> None:
    from stochastics.domain import search_window_grid

    grid = search_window_grid(LATITUDE, LONGITUDE, (-99.5, 30.5, -99.0, 31.0), 0.25)
    lat, lon = LATITUDE[1:6], LONGITUDE[1:6]
    assert (grid.lat_index0, grid.lon_index0, grid.rows, grid.columns) == (1, 1, 5, 5)
    assert (grid.lat_first, grid.lon_first) == (float(lat[0]), float(lon[0]))
    assert grid.resolution_x == float((lon[-1] - lon[0]) / (lon.size - 1))
    assert grid.resolution_y == float((lat[-1] - lat[0]) / (lat.size - 1))
    assert grid.latitudes.tolist() == (grid.lat_first + np.arange(5) * grid.resolution_y).tolist()
    assert search_window_grid(LATITUDE, LONGITUDE, (10.0, 10.0, 11.0, 11.0), 0.0) is None
    with pytest.raises(ValueError, match="fewer than two"):
        search_window_grid(LATITUDE, LONGITUDE, (-99.5, 30.5, -99.5, 30.5), 0.0)


def test_coarsened_day_reader_reads_the_fill_value_as_missing_before_the_block_mean() -> None:
    from types import SimpleNamespace

    from stochastics.domain import coarsened_day_reader

    values = np.arange(24 * 4 * 4, dtype=np.float32).reshape(24, 4, 4)
    values[0, 0, 0] = -9999.0
    day = SimpleNamespace(rainrate=values, latitude=LATITUDE[:4], longitude=LONGITUDE[:4], fill_value=-9999.0)
    calls = []

    def read_day(value):
        calls.append(value)
        return day

    assert coarsened_day_reader(read_day, 1)("2001-06-01") is day
    coarse = coarsened_day_reader(read_day, 2, "max")("2001-06-02")
    assert calls == ["2001-06-01", "2001-06-02"] and values[0, 0, 0] == -9999.0
    expected_values = values.copy()
    expected_values[0, 0, 0] = np.nan
    expected = coarsen(expected_values, LATITUDE[:4], LONGITUDE[:4], 2, "max")
    assert coarse.rainrate.tobytes() == expected[0].tobytes()
    assert coarse.latitude.tolist() == expected[1].tolist() and coarse.longitude.tolist() == expected[2].tolist()
    assert np.isnan(coarse.fill_value)
    with pytest.raises(ValueError, match="factor"):
        coarsened_day_reader(read_day, 0)
