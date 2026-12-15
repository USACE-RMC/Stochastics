"""The empirical annual-maximum overlay: observed D-day annual maxima of a flow or stage record and their AEPs."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from stochastics.postprocess.overlay import (
    OVERLAY_CONTRACT,
    OVERLAY_PLOTTING_POSITIONS,
    EmpiricalOverlay,
    empirical_overlay,
    read_empirical_overlay,
    write_empirical_overlay,
)
from stochastics.records.series import RecordSeries, datetime64_to_ticks


def _record(values_by_date: dict[str, float], start: str = "2000-10-01", end: str = "2003-09-30", *,
            missing: tuple[str, ...] = (), name: str = "discharge", base: float = 1.0):
    """A daily record of ``base`` with chosen values and missing days."""
    dates = np.arange(np.datetime64(start, "D"), np.datetime64(end, "D") + np.timedelta64(1, "D"), dtype="datetime64[D]")
    values = np.full(dates.size, base)
    for date, value in values_by_date.items():
        values[dates == np.datetime64(date)] = value
    valid = np.ones(dates.size, dtype=bool)
    for date in missing:
        valid[dates == np.datetime64(date)] = False
    values[~valid] = np.nan
    return RecordSeries(datetime64_to_ticks(dates.astype("datetime64[s]")), 24.0, {name: values},
                        {name: "cfs"}, valid={name: valid}, record_id="gauge-1")


PEAKS = {"2001-02-10": 40.0, "2001-02-11": 10.0, "2002-06-01": 25.0, "2002-06-02": 26.0, "2003-01-05": 90.0}


def test_one_day_maxima_of_each_water_year_with_weibull_positions() -> None:
    overlay = empirical_overlay(_record(PEAKS), days=1)
    assert isinstance(overlay, EmpiricalOverlay)
    assert overlay.years.tolist() == [2001, 2002, 2003] and overlay.values.tolist() == [40.0, 26.0, 90.0]
    assert overlay.dates.astype("datetime64[D]").astype(str).tolist() == ["2001-02-10", "2002-06-02", "2003-01-05"]
    # Weibull: rank i of n = 3 by descending value has AEP i / (n + 1).
    np.testing.assert_allclose(overlay.aeps, [2 / 4, 3 / 4, 1 / 4])
    assert overlay.units == "cfs" and overlay.days == 1 and overlay.name == "discharge"


def test_d_day_means_are_trailing_windows_dated_by_their_last_day() -> None:
    overlay = empirical_overlay(_record(PEAKS), days=2)
    # 2001: (40 + 10) / 2 on 2001-02-11; 2002: (25 + 26) / 2 on 2002-06-02; 2003: the windows ending 5 and 6 January
    # tie at (1 + 90) / 2, and the first is kept.
    assert overlay.values.tolist() == [25.0, 25.5, 45.5]
    assert overlay.dates.astype("datetime64[D]").astype(str).tolist() == ["2001-02-11", "2002-06-02", "2003-01-05"]


@pytest.mark.parametrize(("position", "alpha"), [("weibull", 0.0), ("rfa-median", 0.3), ("hazen", 0.5),
                                                 ("gringorten", 0.44)])
def test_plotting_positions(position: str, alpha: float) -> None:
    overlay = empirical_overlay(_record(PEAKS), days=1, plotting_position=position)
    rank = np.array([2, 3, 1])  # 40, 26 and 90 ranked by descending value
    np.testing.assert_allclose(overlay.aeps, (rank - alpha) / (3 + 1 - 2 * alpha))
    assert OVERLAY_PLOTTING_POSITIONS[position] == alpha


def test_an_incomplete_year_is_skipped_and_a_gap_voids_its_windows() -> None:
    missing = tuple(str(d) for d in np.arange(np.datetime64("2002-01-01"), np.datetime64("2002-03-01")))
    overlay = empirical_overlay(_record(PEAKS, missing=missing), days=1)
    assert overlay.years.tolist() == [2001, 2003] and overlay.skipped_years.tolist() == [2002]
    gap = empirical_overlay(_record(PEAKS, missing=("2001-02-11",)), days=2)
    assert gap.values[0] == pytest.approx((1.0 + 40.0) / 2)  # the window across the gap is not complete


def test_calendar_years() -> None:
    overlay = empirical_overlay(_record(PEAKS, start="2001-01-01", end="2003-12-31"), days=1, year="calendar")
    assert overlay.years.tolist() == [2001, 2002, 2003] and overlay.values.tolist() == [40.0, 26.0, 90.0]


def test_ties_rank_by_date_and_the_overlay_round_trips(tmp_path: Path) -> None:
    overlay = empirical_overlay(_record({"2001-03-01": 50.0, "2002-03-01": 50.0, "2003-03-01": 10.0}), days=1)
    np.testing.assert_allclose(overlay.aeps, [1 / 4, 2 / 4, 3 / 4])
    first = write_empirical_overlay(tmp_path / "a", overlay)
    second = write_empirical_overlay(tmp_path / "b", overlay)
    assert [p.name for p in first] == ["a.overlay.parquet", "a.overlay.csv"]
    assert first[0].read_bytes() == second[0].read_bytes() and first[1].read_bytes() == second[1].read_bytes()
    back = read_empirical_overlay(first[0])
    assert back.metadata["contract"] == OVERLAY_CONTRACT
    np.testing.assert_array_equal(back.values, overlay.values)
    np.testing.assert_array_equal(back.aeps, overlay.aeps)
    np.testing.assert_array_equal(back.years, overlay.years)
    assert back.plotting_position == "weibull" and back.days == 1 and back.units == "cfs"


def test_refusals() -> None:
    hours = np.arange(np.datetime64("2001-01-01T00"), np.datetime64("2001-01-03T00"), dtype="datetime64[h]")
    hourly = RecordSeries(datetime64_to_ticks(hours.astype("datetime64[s]")), 1.0, {"discharge": np.ones(hours.size)},
                          {"discharge": "cfs"})
    with pytest.raises(ValueError, match="daily"):
        empirical_overlay(hourly, days=1)
    with pytest.raises(ValueError, match="plotting_position"):
        empirical_overlay(_record(PEAKS), days=1, plotting_position="california")
    with pytest.raises(ValueError, match="name"):
        empirical_overlay(_record(PEAKS), days=1, name="stage")
    with pytest.raises(ValueError, match="days"):
        empirical_overlay(_record(PEAKS), days=0)
    with pytest.raises(ValueError, match="year"):
        empirical_overlay(_record(PEAKS), days=1, year="fiscal")
    with pytest.raises(TypeError):
        empirical_overlay(object(), days=1)
