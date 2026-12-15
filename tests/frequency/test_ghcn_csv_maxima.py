"""``frequency.ghcn_regional``: annual maxima from a ``by_station`` CSV file, and the annual block of ``regional_curve``."""

from __future__ import annotations

import gzip
from pathlib import Path

import numpy as np
import pytest

from stochastics.frequency import ghcn_regional
from stochastics.frequency.ghcn_regional import csv_annual_maxima, regional_curve

HERE = Path(__file__).resolve().parent
BLAKELY = HERE / "assets" / "blakely-watershed-boundary.geojson"
GHCN = HERE / "fixtures" / "ghcn" / "blakely"


def _write(path: Path, rows: list[tuple[str, int]]) -> None:
    with gzip.open(path, "wt", encoding="utf-8") as out:
        out.write("".join(f"USC00000001,{day},PRCP,{tenths},,,X,\n" for day, tenths in rows))


def _days(first: str, last: str) -> np.ndarray:
    return np.arange(np.datetime64(first), np.datetime64(last) + np.timedelta64(1, "D"))


def test_calendar_maxima_are_the_largest_complete_three_day_sums_ending_in_the_year(tmp_path):
    # Arrange: two full years of 0.1 mm a day, a 3-day storm across New Year (ends in 1981), and one in mid-1981.
    days = _days("1980-01-01", "1981-12-31")
    depth = {str(d).replace("-", ""): 1 for d in days}
    depth.update({"19801231": 254, "19810101": 254, "19810102": 254, "19810601": 508})
    path = tmp_path / "USC00000001.csv.gz"
    _write(path, sorted(depth.items()))

    # Act
    found = csv_annual_maxima(path, "USC00000001", days=3, year="calendar")

    # Assert: inches; 1980's largest window ends on the storm's first day, 1981's is the storm across New Year.
    assert found.site == "USC00000001" and found.days == 3 and found.units == "in"
    assert found.years.tolist() == [1980, 1981]
    assert found.values[0] == pytest.approx(256 / 254, rel=1e-9)
    assert found.values[1] == pytest.approx(3.0, rel=1e-6)


def test_a_year_short_of_ninety_percent_of_its_days_is_skipped(tmp_path):
    days = _days("1990-01-01", "1991-12-31")
    rows = [(str(d).replace("-", ""), 10) for d in days if not (np.datetime64("1990-03-01") <= d < np.datetime64("1990-05-01"))]
    path = tmp_path / "USC00000001.csv.gz"
    _write(path, rows)

    found = csv_annual_maxima(path, "USC00000001", days=3, year="calendar")

    assert found.years.tolist() == [1991] and found.skipped_years.tolist() == [1990]


def test_the_water_year_block_is_named_for_the_year_it_ends(tmp_path):
    days = _days("1990-10-01", "1991-09-30")
    path = tmp_path / "USC00000001.csv.gz"
    _write(path, [(str(d).replace("-", ""), 10) for d in days])

    found = csv_annual_maxima(path, "USC00000001", days=3, year="water")

    assert found.years.tolist() == [1991]


def test_regional_curve_refuses_an_unknown_annual_block_before_reading_anything(tmp_path):
    with pytest.raises(ghcn_regional.RegionalInputError, match="year"):
        regional_curve(BLAKELY, duration_hours=72.0, cache_dir=tmp_path, offline=True, year="fiscal")


def test_regional_curve_records_its_annual_block():
    found = regional_curve(BLAKELY, duration_hours=72.0, cache_dir=GHCN, offline=True, year="calendar", realizations=20, simulations=10)

    assert found.record["source"]["year"] == "calendar"
    assert all(int(s.years[-1]) <= 2026 for s in found.screening.sites)
