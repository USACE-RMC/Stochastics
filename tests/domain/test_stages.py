"""stochastics.domain.stages: PP2WAP, AMC and LMC on hand-sized records, and their argument checks."""

from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("rasterio")
pytest.importorskip("shapely")
pytest.importorskip("pyproj")

from domain import slam_fixture as fixture  # noqa: E402
from stochastics.domain import (  # noqa: E402
    AnnualMaxima,
    WatershedMask,
    annual_maxima,
    fill_basin_gaps,
    fill_in_domain_gaps,
    read_watershed,
    spatial_l_moments,
    watershed_annual_maxima,
    watershed_average_precipitation,
)
from stochastics.domain.stages import _blocked_cumulative_sum, _file_day  # noqa: E402

LATITUDE = 30.0 + 0.5 * np.arange(6)
LONGITUDE = -100.0 + 0.5 * np.arange(6)
# The cell centres at (-98.5, 31.5), (-98.0, 31.5), (-98.5, 32.0), (-98.0, 32.0) and nothing else touched.
BLOCK = read_watershed({"type": "Polygon", "coordinates": [[[-98.7, 31.3], [-97.8, 31.3], [-97.8, 32.2],
                                                            [-98.7, 32.2], [-98.7, 31.3]]]})


def _hours(day: str, count: int) -> np.ndarray:
    return np.datetime64(f"{day}T00:00", "ns") + np.arange(count) * np.timedelta64(3600, "s")


def test_gap_fill_keeps_the_off_domain_cells() -> None:
    days = [np.ones((2, 3, 3), dtype=np.float32) for _ in range(3)]
    for day in days:
        day[:, 0, 0] = np.nan  # off the domain in every day
    days[1] = days[1].copy()
    days[1][1, 2, 2] = np.nan  # a gap
    filled, count = fill_in_domain_gaps(days)
    assert count == 1
    assert filled[1][1, 2, 2] == 0.0 and np.isnan(filled[1][0, 0, 0])
    assert np.isnan(days[1][1, 2, 2])
    assert filled[0] is days[0]
    single, count = fill_in_domain_gaps(days[1:2])
    assert count == 0 and single[0] is days[1]
    with pytest.raises(ValueError, match="same grid"):
        fill_in_domain_gaps([days[0], days[0][:, :2]])


def test_basin_fill_touches_only_the_watershed() -> None:
    record = np.ones((2, LATITUDE.size, LONGITUDE.size), dtype=np.float32)
    record[0, 3, 3] = np.nan
    record[0, 0, 0] = np.nan
    filled, cells = fill_basin_gaps(record, LATITUDE, LONGITUDE, BLOCK)
    assert cells == 4 and filled[0, 3, 3] == 0.0 and np.isnan(filled[0, 0, 0])
    unchanged, cells = fill_basin_gaps(np.ones_like(record), LATITUDE, LONGITUDE, BLOCK)
    assert cells == 0
    with pytest.raises(ValueError, match="shape"):
        fill_basin_gaps(record[:, 1:], LATITUDE, LONGITUDE, BLOCK)


def test_placement_averages_round_and_respect_missing_cells() -> None:
    record = np.zeros((2, LATITUDE.size, LONGITUDE.size), dtype=np.float32)
    record[0] = np.arange(36, dtype=np.float32).reshape(6, 6) / np.float32(3)
    record[1] = 1.0
    record[1, 1, 1] = -5.0  # negative: missing at the second stamp only
    averages = watershed_average_precipitation(record, LATITUDE, LONGITUDE, BLOCK)
    mask_rows, mask_columns = averages.mask.shape
    assert averages.mask.cell_count == mask_rows * mask_columns
    assert averages.values.dtype == np.float32
    # Anchor (row 4, column 0) covers rows 4 - mask_rows + 1 .. 4 and columns 0 .. mask_columns - 1.
    footprint = record[0, 5 - mask_rows : 5, 0:mask_columns]
    expected = np.float32(np.round(np.mean(footprint.astype(np.float32), dtype=np.float32), 1))
    assert averages.values[0, 4, 0] == expected
    assert np.isnan(averages.values[1, 2, 1])  # covers the missing cell at the second stamp
    assert averages.values[1, 4, 2] == np.float32(1.0)
    assert np.all(np.isnan(averages.values[:, 0, :]))  # the footprint leaves the grid to the south
    assert averages.recovered_anchors == 0


def test_placement_recovers_anchors_on_missing_corner_cells() -> None:
    # An L-shaped watershed whose north-west mask cell is outside it: an anchor on a missing cell still
    # has a complete footprint.
    shape = read_watershed({"type": "Polygon", "coordinates": [[[-98.7, 31.3], [-97.8, 31.3], [-97.8, 32.2],
                                                                [-98.2, 32.2], [-98.2, 31.7], [-98.7, 31.7],
                                                                [-98.7, 31.3]]]})
    record = np.ones((1, LATITUDE.size, LONGITUDE.size), dtype=np.float32)
    record[0, 4, 1] = np.nan
    averages = watershed_average_precipitation(record, LATITUDE, LONGITUDE, shape)
    np.testing.assert_array_equal(averages.mask.values, [[1.0, 1.0], [np.nan, 1.0]])
    assert averages.recovered_anchors == 1
    assert averages.values[0, 4, 1] == np.float32(1.0)
    assert np.isnan(averages.values[0, 4, 0])  # its footprint holds the missing cell


def _maxima_inputs():
    stamps = _hours("2001-01-01", 72)
    values = np.zeros((72, 1, 2), dtype=np.float32)
    values[:, 0, 0] = (np.arange(72) % 7).astype(np.float32) * np.float32(0.1)
    values[30:34, 0, 0] = 3.0
    values[:, 0, 1] = np.nan
    return values, stamps


def test_annual_maxima_finds_the_largest_window() -> None:
    values, stamps = _maxima_inputs()
    maxima = annual_maxima(values, stamps, 2001, 4)
    totals = [values[start : start + 4, 0, 0].sum(dtype=np.float64) for start in range(1, 69)]
    assert maxima.depth[0, 0] == pytest.approx(max(totals), rel=1e-6)
    assert maxima.window_start[0, 0] == stamps[30] and maxima.window_end[0, 0] == stamps[33]
    assert np.isnan(maxima.depth[0, 1]) and np.isnat(maxima.window_start[0, 1])
    assert maxima.file_days.shape == (2, 1, 2)
    # SLAM's files run 01:00 through 00:00: stamps 05:00 to 09:00 of the second day are one file.
    np.testing.assert_array_equal(maxima.file_days[:, 0, 0], np.array(["2001-01-02", "NaT"], dtype="datetime64[D]"))
    assert isinstance(maxima, AnnualMaxima) and maxima.duration_hours == 4


def test_slam_compatible_maxima_skip_the_first_window_and_propagate_gaps() -> None:
    stamps = _hours("2001-01-01", 48)
    values = np.zeros((48, 1, 1), dtype=np.float32)
    values[0:3, 0, 0] = 9.0
    values[10, 0, 0] = 1.0
    slam = "slam-compatible"
    assert annual_maxima(values, stamps, 2001, 3, compatibility=slam).depth[0, 0] == np.float32(18.0)
    values[20, 0, 0] = np.nan
    gapped = annual_maxima(values, stamps, 2001, 3, compatibility=slam)
    assert gapped.depth[0, 0] == np.float32(18.0)
    # numpy.argmax takes the first NaN total, as SLAM does: the window right after the gap.
    assert gapped.window_start[0, 0] == stamps[18]


def test_corrected_maxima_form_the_first_window_and_void_only_the_windows_with_a_gap() -> None:
    stamps = _hours("2001-01-01", 48)
    values = np.zeros((48, 1, 2), dtype=np.float32)
    values[0:3, 0, 0] = 9.0
    values[30:33, 0, 1] = 2.0
    values[20, 0, :] = np.nan
    maxima = annual_maxima(values, stamps, 2001, 3)
    assert maxima.depth[0, 0] == np.float32(27.0)
    assert maxima.window_start[0, 0] == stamps[0] and maxima.window_end[0, 0] == stamps[2]
    # The first window's file days start with the file of the hour before it, SLAM's rule.
    assert maxima.file_days[0, 0, 0] == np.datetime64("2000-12-31")
    # After the gap the later windows are complete, and the window named is the one the depth came from.
    assert maxima.depth[0, 1] == np.float32(6.0)
    assert maxima.window_start[0, 1] == stamps[30] and maxima.window_end[0, 1] == stamps[32]
    slam = annual_maxima(values, stamps, 2001, 3, compatibility="slam-compatible")
    assert slam.depth[0, 1] == np.float32(0.0) and slam.window_start[0, 1] == stamps[18]
    whole_gap = np.full((48, 1, 1), np.nan, dtype=np.float32)
    empty = annual_maxima(whole_gap, stamps, 2001, 3)
    assert np.isnan(empty.depth[0, 0]) and np.isnat(empty.window_start[0, 0])


def test_annual_maxima_season_and_blocks() -> None:
    values, stamps = _maxima_inputs()
    whole = annual_maxima(values, stamps, 2001, 4)
    blocked = annual_maxima(values, stamps, 2001, 4, block_lengths=[24, 24, 24])
    np.testing.assert_array_equal(whole.depth, blocked.depth)
    season = annual_maxima(values, stamps, 2001, 4, season_start="0102", season_end="0102")
    assert season.window_start[0, 0] >= stamps[24]
    with pytest.raises(ValueError, match="block_lengths"):
        annual_maxima(values, stamps, 2001, 4, block_lengths=[24, 24])
    with pytest.raises(ValueError, match="MMDD"):
        annual_maxima(values, stamps, 2001, 4, season_start="Jan1")
    with pytest.raises(ValueError, match="is not a day"):
        annual_maxima(values, stamps, 2001, 4, season_end="0230")
    with pytest.raises(ValueError, match="duration_hours"):
        annual_maxima(values, stamps, 2001, 0)
    with pytest.raises(ValueError, match="at least 73"):
        annual_maxima(values, stamps, 2001, 72, compatibility="slam-compatible")
    assert annual_maxima(values, stamps, 2001, 72).window_start[0, 0] == stamps[0]
    with pytest.raises(ValueError, match="at least 73"):
        annual_maxima(values, stamps, 2001, 73)
    with pytest.raises(ValueError, match="compatibility"):
        annual_maxima(values, stamps, 2001, 4, compatibility="SLAM")
    with pytest.raises(ValueError, match="ascending"):
        annual_maxima(values, stamps[::-1], 2001, 4)
    with pytest.raises(ValueError, match="datetime64"):
        annual_maxima(values, np.arange(72), 2001, 4)
    with pytest.raises(ValueError, match="floating-point"):
        annual_maxima(values[0], stamps, 2001, 4)


def test_long_windows_hold_more_file_days() -> None:
    stamps = _hours("2001-01-01", 24 * 6)
    values = np.ones((stamps.size, 1, 1), dtype=np.float32)
    maxima = annual_maxima(values, stamps, 2001, 72)
    assert maxima.file_days.shape[0] == 4


def test_blocked_running_sum_carries_each_block_total() -> None:
    values = np.random.RandomState(3).random_sample((10, 2, 2)).astype(np.float32)
    np.testing.assert_array_equal(_blocked_cumulative_sum(values, [10]), np.cumsum(values, axis=0))
    blocked = _blocked_cumulative_sum(values, [4, 6])
    expected = np.concatenate([np.cumsum(values[:4], axis=0),
                               np.cumsum(values[:4], axis=0)[-1:] + np.cumsum(values[4:], axis=0)])
    np.testing.assert_array_equal(blocked, expected)


def test_file_day_rule() -> None:
    assert _file_day(np.datetime64("2001-01-02T00:00", "ns")) == np.datetime64("2001-01-01")
    assert _file_day(np.datetime64("2001-01-02T00:30", "ns")) == np.datetime64("2001-01-01")
    assert _file_day(np.datetime64("2001-01-02T01:00", "ns")) == np.datetime64("2001-01-02")


@pytest.fixture(scope="module")
def fixture_stage_inputs():
    watershed = read_watershed(fixture.WATERSHED)
    maxima = []
    records = []
    for year in fixture.YEARS:
        days, _ = fill_in_domain_gaps([fixture.daily_precipitation(year, index)
                                       for index in range(fixture.DAYS_PER_YEAR)])
        record = np.concatenate(days)
        records.append(record)
        averages = watershed_average_precipitation(record, fixture.LATITUDE, fixture.LONGITUDE, watershed)
        maxima.append(annual_maxima(averages.values, fixture.stamps(year), year, 24))
    stamps = np.concatenate([fixture.stamps(year) for year in fixture.YEARS])
    return watershed, maxima, np.concatenate(records), stamps, averages.mask


def test_spatial_l_moments_agree_with_numerics(fixture_stage_inputs) -> None:
    from pynumerics.statistics import linear_moments

    watershed, maxima, record, stamps, mask = fixture_stage_inputs
    moments = spatial_l_moments(record, stamps, fixture.LATITUDE, fixture.LONGITUDE, maxima, mask)
    assert moments.anchors > 100
    row, column = np.argwhere(~np.isnan(moments.mean.l_location))[7]
    rows, columns = mask.shape
    totals = []
    for item in maxima:
        start = int(np.searchsorted(stamps, item.window_start[row, column]))
        window = record[start : start + 24, row - rows + 1 : row + 1, column : column + columns]
        totals.append(window.sum(axis=0, dtype=np.float64).ravel()[mask.flat_indices])
    composite = np.mean(totals, axis=0)
    l1, l2, t3, t4 = linear_moments(composite)
    assert moments.mean.l_location[row, column] == pytest.approx(l1, rel=1e-6)
    assert moments.mean.l_coefficient_of_variation[row, column] == pytest.approx(l2 / l1, rel=1e-5)
    assert moments.mean.l_skewness[row, column] == pytest.approx(t3, rel=1e-4, abs=1e-6)
    assert moments.mean.l_kurtosis[row, column] == pytest.approx(t4, rel=1e-4, abs=1e-6)
    assert moments.composite("median") is moments.median
    with pytest.raises(ValueError, match="method"):
        moments.composite("mode")


def test_stage_inputs_are_checked(fixture_stage_inputs) -> None:
    watershed, maxima, record, stamps, mask = fixture_stage_inputs
    with pytest.raises(ValueError, match="ascending year"):
        spatial_l_moments(record, stamps, fixture.LATITUDE, fixture.LONGITUDE, maxima[::-1], mask)
    with pytest.raises(ValueError, match="at least one"):
        spatial_l_moments(record, stamps, fixture.LATITUDE, fixture.LONGITUDE, [], mask)
    with pytest.raises(TypeError, match="AnnualMaxima"):
        spatial_l_moments(record, stamps, fixture.LATITUDE, fixture.LONGITUDE, [object()], mask)
    with pytest.raises(ValueError, match="holds no stamp"):
        spatial_l_moments(record[:24], stamps[:24], fixture.LATITUDE, fixture.LONGITUDE, maxima, mask)
    with pytest.raises(ValueError, match="shape"):
        spatial_l_moments(record[:, :-1], stamps, fixture.LATITUDE, fixture.LONGITUDE, maxima, mask)
    storms = watershed_annual_maxima(record, stamps, fixture.LATITUDE, fixture.LONGITUDE, maxima, mask)
    np.testing.assert_array_equal(storms.totals, np.sum(storms.values, axis=1))
    stray = WatershedMask(mask.values, mask.latitude + 0.01, mask.longitude)
    with pytest.raises(ValueError, match="north-west corner"):
        watershed_annual_maxima(record, stamps, fixture.LATITUDE, fixture.LONGITUDE, maxima, stray)
    with pytest.raises(ValueError, match="stamps of the"):
        watershed_annual_maxima(record[:288], stamps[:288], fixture.LATITUDE, fixture.LONGITUDE, maxima, mask)


def test_stages_refuse_a_descending_latitude() -> None:
    # The same field on a north-up grid would average the mirrored footprint: refused, never shifted.
    record = np.ones((3, LATITUDE.size, LONGITUDE.size), dtype=np.float32)
    north_up = LATITUDE[::-1].copy()
    with pytest.raises(ValueError, match="latitude must strictly ascend"):
        watershed_average_precipitation(record, north_up, LONGITUDE, BLOCK)
    with pytest.raises(ValueError, match="latitude must strictly ascend"):
        fill_basin_gaps(record, north_up, LONGITUDE, BLOCK)
    with pytest.raises(ValueError, match="longitude must strictly ascend"):
        watershed_average_precipitation(record, LATITUDE, LONGITUDE[::-1].copy(), BLOCK)


def test_corrected_windows_never_span_missing_hours() -> None:
    # A 24-hour hole between 1 and 3 January: a 3-stamp window across it is not 3 consecutive hours.
    stamps = np.concatenate([_hours("2001-01-01", 24), _hours("2001-01-03", 24)])
    values = np.zeros((48, 1, 1), dtype=np.float32)
    values[22:26, 0, 0] = 5.0  # 22:00 and 23:00 on 1 January, 00:00 and 01:00 on 3 January
    result = annual_maxima(values, stamps, 2001, 3)
    assert result.depth[0, 0] == 10.0
    assert result.window_start[0, 0] == np.datetime64("2001-01-01T21:00", "ns")
    assert result.window_end[0, 0] - result.window_start[0, 0] == np.timedelta64(2, "h")
    hole = np.zeros((48, 1, 1), dtype=np.float32)
    hole[23:25, 0, 0] = 5.0  # only the two stamps around the hole: no complete window holds both
    assert annual_maxima(hole, stamps, 2001, 3).depth[0, 0] == 5.0


@pytest.mark.parametrize(("zero_cells", "zeros_in_sample"), [("kept-at-anchors", True), ("kept", True),
                                                             ("dropped", False)])
def test_anchor_l_moments_keep_zero_cells_unless_dropped(fixture_stage_inputs, zero_cells: str,
                                                         zeros_in_sample: bool) -> None:
    from pynumerics.statistics import linear_moments

    watershed, maxima, record, stamps, mask = fixture_stage_inputs
    default = spatial_l_moments(record, stamps, fixture.LATITUDE, fixture.LONGITUDE, maxima, mask)
    row, column = np.argwhere(~np.isnan(default.mean.l_location))[7]
    rows, columns = mask.shape
    dry = record.copy()
    inside = np.flatnonzero(mask.values.ravel() == 1)[:3]
    for flat in inside.tolist():  # three of the anchor's watershed cells stay dry in every hour
        dry[:, row - rows + 1 + flat // columns, column + flat % columns] = 0.0
    moments = spatial_l_moments(dry, stamps, fixture.LATITUDE, fixture.LONGITUDE, maxima, mask,
                                zero_cells=zero_cells)
    totals = []
    for item in maxima:
        start = int(np.searchsorted(stamps, item.window_start[row, column]))
        window = dry[start : start + 24, row - rows + 1 : row + 1, column : column + columns]
        totals.append(window.sum(axis=0, dtype=np.float64).ravel()[mask.flat_indices])
    composite = np.mean(totals, axis=0)
    assert np.count_nonzero(composite == 0) >= 3
    l1, _, _, _ = linear_moments(composite if zeros_in_sample else composite[composite != 0])
    assert moments.mean.l_location[row, column] == pytest.approx(l1, rel=1e-6)
    with pytest.raises(ValueError, match="zero_cells"):
        spatial_l_moments(record, stamps, fixture.LATITUDE, fixture.LONGITUDE, maxima, mask, zero_cells="none")


def test_composites_of_an_anchor_whose_footprint_leaves_the_grid_stay_nan() -> None:
    # Arrange: a 2 x 2 mask on a 4 x 4 grid; anchor (0, 0) reaches row -1, anchor (3, 3) reaches column 4.
    from stochastics.domain._kernels import composite_fields

    precipitation = np.arange(3 * 4 * 4, dtype=np.float32).reshape(3, 4, 4)
    starts = np.zeros((2, 4, 4), dtype=np.int64)
    ends = np.full((2, 4, 4), 2, dtype=np.int64)
    mask_indices = np.arange(4, dtype=np.int64)

    # Act
    composites = composite_fields(precipitation, starts, ends, mask_indices, 2, 2, np.array([0, 3, 1]),
                                  np.array([0, 3, 0]))

    # Assert
    assert np.isnan(composites[0]).all() and np.isnan(composites[1]).all()
    window = precipitation[:, 0:2, 0:2].sum(0).ravel()
    np.testing.assert_array_equal(composites[2, 0], window)
