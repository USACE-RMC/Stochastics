"""GHCN-Daily ``by_station`` CSV files, the peak-season annual maxima, file-order station lists and cache-keeping fetches.

The first and the peak-season tests are ported with the functions from the predecessor package's SST recipe's GHCN step,
which now calls them.
"""

from __future__ import annotations

import gzip
from pathlib import Path

import numpy as np
import pytest

from stochastics.frequency.regional import annual_maxima_peak_months
from stochastics.records import fetch_ghcn_metadata, fetch_ghcn_station_csv, read_ghcn_csv_precipitation, read_ghcn_stations

DAYS_1980 = np.arange(np.datetime64("1890-01-01"), np.datetime64("1981-01-01"))


def _csv(path: Path, text: str) -> Path:
    with gzip.open(path, "wt", encoding="utf-8") as out:
        out.write(text)
    return path


def test_a_flagged_or_presumed_zero_day_is_missing_and_the_first_of_two_values_stands(tmp_path: Path) -> None:
    # Arrange
    path = _csv(tmp_path / "x.csv.gz", "X,19800101,PRCP,254,,,X,\nX,19800102,PRCP,508,,G,X,\nX,19800103,PRCP,762,P,,X,\n"
                                       "X,19800104,PRCP,1016,,,X,\nX,19800104,PRCP,9,,,X,\nX,19800105,TMAX,99,,,X,\n")

    # Act
    depths = read_ghcn_csv_precipitation(path, DAYS_1980)
    millimetres = read_ghcn_csv_precipitation(path, DAYS_1980, units="mm")

    # Assert
    first = int((np.datetime64("1980-01-01") - DAYS_1980[0]).astype(int))
    assert depths[first] == 254.0 * (1.0 / 254.0) and depths[first + 3] == 1016.0 * (1.0 / 254.0)
    assert np.isnan(depths[first + 1]) and np.isnan(depths[first + 2]) and np.isnan(depths[first + 4])
    assert millimetres[first] == 25.4 and millimetres[first + 3] == 101.6
    assert np.isnan(depths[:first]).all()


def test_the_csv_reader_reads_a_plain_file_drops_days_off_the_axis_and_refuses_bad_arguments(tmp_path: Path) -> None:
    # Arrange
    path = tmp_path / "x.csv"
    path.write_text("X,19791231,PRCP,10,,,X,\nX,19800101,PRCP,20,,,X,\n", encoding="utf-8")
    days = np.arange(np.datetime64("1980-01-01"), np.datetime64("1980-01-03"))

    # Act
    depths = read_ghcn_csv_precipitation(path, days, units="mm")

    # Assert
    np.testing.assert_array_equal(depths, [2.0, np.nan])
    assert np.isnan(read_ghcn_csv_precipitation(_csv(tmp_path / "e.csv.gz", "X,19800101,TMAX,1,,,X,\n"), days)).all()
    with pytest.raises(ValueError, match="units"):
        read_ghcn_csv_precipitation(path, days, units="cm")
    with pytest.raises(ValueError, match="one-dimensional"):
        read_ghcn_csv_precipitation(path, days.reshape(1, 2))


def test_a_year_short_of_days_has_no_annual_maximum() -> None:
    # Arrange
    days = np.arange(np.datetime64("1890-01-01"), np.datetime64("1996-01-01"))
    depths = np.ones(days.size)
    calendar = days.astype("datetime64[Y]").astype(int) + 1970
    depths[calendar == 1990] = np.nan
    depths[(calendar == 1991) & (days.astype("datetime64[M]").astype(int) % 12 < 3)] = np.nan

    # Act
    maxima = annual_maxima_peak_months(depths, days)

    # Assert
    years = np.arange(1890, 1996)
    assert np.isnan(maxima[years == 1990]).all() and np.isnan(maxima[years == 1991]).all()
    assert maxima[years == 1992] == pytest.approx(3.0)


def test_peak_months_excuse_gaps_outside_the_flood_season_and_need_enough_votes() -> None:
    # Arrange: one storm a year in June, and a copy missing every other July day
    days = np.arange(np.datetime64("2000-01-01"), np.datetime64("2010-01-01"))
    depths = np.full(days.size, 0.1)
    months = days.astype("datetime64[M]").astype(int) % 12 + 1
    depths[(months == 6) & (days.astype("datetime64[D]").astype(int) % 30 == 0)] = 5.0
    gappy = depths.copy()
    gappy[(months == 7) & (days.astype("datetime64[D]").astype(int) % 2 == 0)] = np.nan

    # Act
    whole = annual_maxima_peak_months(depths, days)
    july_gaps = annual_maxima_peak_months(gappy, days)
    too_few = annual_maxima_peak_months(depths, days, min_peak_years=11)

    # Assert: half of July missing is under 15 % of the year and outside the June peak season
    np.testing.assert_allclose(whole, 5.2, rtol=0, atol=1e-12)
    np.testing.assert_allclose(july_gaps, 5.2, rtol=0, atol=1e-12)
    assert np.isnan(too_few).all()


def test_window_sums_add_the_newest_day_first() -> None:
    # Arrange
    days = np.arange(np.datetime64("2001-01-01"), np.datetime64("2007-01-01"))
    depths = np.random.default_rng(3).exponential(1.0, days.size)

    # Act
    maxima = annual_maxima_peak_months(depths, days, window=3, min_peak_years=1, complete_share=0.0, peak_share=1.0)

    # Assert
    sums = np.full(days.size, np.nan)
    sums[2:] = depths[2:] + depths[1:-1] + depths[:-2]
    years = days.astype("datetime64[Y]").astype(int) + 1970
    expected = [np.nanmax(sums[years == year]) for year in range(2001, 2007)]
    assert maxima.tolist() == expected
    assert annual_maxima_peak_months(depths, days, window=1, min_peak_years=1).tolist() == \
        [float(np.max(depths[years == year])) for year in range(2001, 2007)]


def test_peak_month_refusals() -> None:
    # Arrange
    days = np.arange(np.datetime64("2001-01-01"), np.datetime64("2001-01-05"))

    # Act / Assert
    with pytest.raises(ValueError, match="one length"):
        annual_maxima_peak_months(np.ones(3), days)
    with pytest.raises(ValueError, match="window"):
        annual_maxima_peak_months(np.ones(4), days, window=0)


def test_station_lists_keep_the_file_order_on_request(tmp_path: Path) -> None:
    # Arrange: the published list is grouped by country, not sorted
    lines = [f"{name:11} {30.0:8.4f} {-97.0:9.4f} {100.0:6.1f}    {name[-1]:30}" for name in
             ("USC0000000B", "CA00000000A", "USC0000000A")]
    path = tmp_path / "ghcnd-stations.txt"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    # Act / Assert
    assert read_ghcn_stations(path).ids == ("CA00000000A", "USC0000000A", "USC0000000B")
    assert read_ghcn_stations(path, sort=False).ids == ("USC0000000B", "CA00000000A", "USC0000000A")


def test_published_identifiers_with_lower_case_hyphens_and_underscores_are_read(tmp_path: Path) -> None:
    # Arrange: identifiers of the published station list and inventory (CoCoRaHS and Brazilian stations)
    ids = ("BR00A6-0010", "US10adam001", "US10box_001")
    stations = tmp_path / "ghcnd-stations.txt"
    stations.write_text("".join(f"{name:11} {30.0:8.4f} {-97.0:9.4f} {100.0:6.1f}    {'X':30}\n" for name in ids),
                        encoding="utf-8")
    inventory = tmp_path / "ghcnd-inventory.txt"
    inventory.write_text("".join(f"{name:11} {30.0:8.4f} {-97.0:9.4f} PRCP 1959 1997\n" for name in ids),
                         encoding="utf-8")

    # Act
    from stochastics.records import read_ghcn_inventory

    table = read_ghcn_stations(stations)
    rows = read_ghcn_inventory(inventory)

    # Assert
    assert table.ids == ids and rows.ids == ids
    with pytest.raises(ValueError, match="eleven"):
        fetch_ghcn_station_csv("US10box 001", tmp_path / "x.csv.gz")


def test_metadata_fetch_keeps_cached_files_and_station_csv_urls(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # Arrange
    from stochastics.records import ghcn

    fetched: list[str] = []

    def fake_download(url: str, path: Path, timeout: float) -> Path:
        fetched.append(url)
        Path(path).write_text("new", encoding="utf-8")
        return Path(path)

    monkeypatch.setattr(ghcn, "download", fake_download)
    (tmp_path / "ghcnd-stations.txt").write_text("cached", encoding="utf-8")

    # Act
    kept = fetch_ghcn_metadata(tmp_path, overwrite=False)
    csv = fetch_ghcn_station_csv("USC00012345", tmp_path / "x.csv.gz", base_url="https://example.org/daily/")

    # Assert
    assert fetched == ["https://www.ncei.noaa.gov/pub/data/ghcn/daily/ghcnd-inventory.txt",
                       "https://example.org/daily/by_station/USC00012345.csv.gz"]
    assert kept[0].read_text(encoding="utf-8") == "cached" and kept[1].read_text(encoding="utf-8") == "new"
    assert csv == tmp_path / "x.csv.gz"
    with pytest.raises(ValueError, match="eleven"):
        fetch_ghcn_station_csv("bad", tmp_path / "y.csv.gz")
    with pytest.raises(TypeError, match="base_url"):
        fetch_ghcn_station_csv("USC00012345", tmp_path / "y.csv.gz", base_url=3)  # type: ignore[arg-type]
