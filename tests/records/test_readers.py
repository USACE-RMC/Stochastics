"""NWIS, GHCN-Daily and CSV readers on recorded-format fixtures (no network), and the optional fetches."""

from __future__ import annotations

import io
from pathlib import Path

import numpy as np
import pytest

from stochastics.records import (
    fetch_ghcn_daily,
    fetch_nwis,
    read_csv_record,
    read_ghcn_daily,
    read_nwis_daily,
    read_nwis_instantaneous,
)

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures" / "records"
DAY = 864_000_000_000
HOUR = 36_000_000_000
FEB_27_2020 = 637183584000000000
CUBIC_FOOT = 0.3048 ** 3


@pytest.mark.parametrize("name", ["nwis_dv_06752000.rdb", "nwis_dv_06752000.json"])
def test_nwis_daily_values_land_on_local_dates_with_gaps(name: str) -> None:
    # Arrange / Act
    record = read_nwis_daily(FIXTURES / name, units="us")

    # Assert: 27 February to 3 March 2020 incl. the leap day; 1 March (Ice) and 2 March (absent) are gaps
    assert record.time_basis == "local" and record.step_hours == 24.0
    assert record.calendar_ticks[0] == FEB_27_2020 and record.length == 6
    np.testing.assert_array_equal(record.valid["discharge"], [True, True, True, False, False, True])
    np.testing.assert_array_equal(record["discharge"][[0, 1, 2, 5]], [45.2, 46.0, 47.5, 50.0])
    assert record.units["discharge"] == "cfs" and record.record_id == "usgs:06752000"
    assert record.default_features == ("discharge",) and record.sources["site"] == "06752000"


def test_nwis_daily_values_convert_to_si_and_filter_qualifiers() -> None:
    # Arrange / Act
    si = read_nwis_daily(FIXTURES / "nwis_dv_06752000.rdb")
    approved = read_nwis_daily(FIXTURES / "nwis_dv_06752000.rdb", approved_only=True)
    measured = read_nwis_daily(FIXTURES / "nwis_dv_06752000.json", exclude_qualifiers=("e",))

    # Assert
    assert si.units["discharge"] == "m3/s"
    assert si["discharge"][0] == 45.2 * CUBIC_FOOT
    np.testing.assert_array_equal(approved.valid["discharge"], [True, True, True, False, False, False])
    np.testing.assert_array_equal(measured.valid["discharge"], [True, True, False, False, False, True])


def test_nwis_readers_refuse_unknown_series() -> None:
    # Act / Assert
    with pytest.raises(ValueError, match="no column for parameter 00065"):
        read_nwis_daily(FIXTURES / "nwis_dv_06752000.rdb", parameter="00065")
    with pytest.raises(ValueError, match="no series for parameter 00010"):
        read_nwis_daily(FIXTURES / "nwis_dv_06752000.json", parameter="00010", parameter_units="degC")
    with pytest.raises(ValueError, match="units="):
        read_nwis_daily(FIXTURES / "nwis_dv_06752000.rdb", parameter="00010")


@pytest.mark.parametrize("name", ["nwis_iv_06752000.rdb", "nwis_iv_06752000.json"])
def test_nwis_instantaneous_values_average_into_utc_hours(name: str) -> None:
    # Arrange / Act
    record = read_nwis_instantaneous(FIXTURES / name, units="us")

    # Assert: 23:00 and 23:30 CST are 05:00Z and 05:30Z; 00:00 CST is 06:00Z (the 00:30 reading is a
    # gap); 03:00 CDT is 08:00Z; 07:00Z holds no reading
    start = FEB_27_2020 + 10 * DAY + 5 * HOUR
    assert record.time_basis == "utc" and record.calendar_ticks[0] == start
    np.testing.assert_array_equal(record.valid["discharge"], [True, True, False, True])
    np.testing.assert_array_equal(record["discharge"][[0, 1, 3]], [15.0, 30.0, 40.0])


def test_nwis_instantaneous_minimum_readings_and_step() -> None:
    # Arrange / Act
    strict = read_nwis_instantaneous(FIXTURES / "nwis_iv_06752000.rdb", units="us", min_readings=2)
    daily = read_nwis_instantaneous(FIXTURES / "nwis_iv_06752000.rdb", units="us", step_hours=24.0)

    # Assert
    np.testing.assert_array_equal(strict.valid["discharge"], [True, False, False, False])
    assert daily.length == 1 and daily["discharge"][0] == (10 + 20 + 30 + 40) / 4
    with pytest.raises(ValueError, match="divide a day"):
        read_nwis_instantaneous(FIXTURES / "nwis_iv_06752000.rdb", step_hours=5.0)


def test_ghcn_daily_reads_elements_with_quality_flags_and_leap_day() -> None:
    # Arrange / Act
    record = read_ghcn_daily(FIXTURES / "USC00012345.dly")

    # Assert: February and March 2000 (29 + 31 days)
    assert record.length == 60 and record.time_basis == "local" and record.record_id == "ghcn:USC00012345"
    assert record.names == ("prcp", "tmax", "tmin") and record.default_features == ("prcp", "tmax", "tmin")
    prcp, valid = record["prcp"], record.valid["prcp"]
    assert prcp[0] == 25 / 10 and not valid[1] and not valid[2]  # missing, then quality flag D
    assert prcp[3] == 0.0 and valid[3]  # a trace is a zero value
    assert prcp[28] == 7 / 10 and valid[28]  # 29 February
    assert record["tmax"][0] == 101 / 10 and record.units["tmax"] == "degC"
    assert not record.valid["tmin"][29:].any()  # no TMIN line for March
    flagged = read_ghcn_daily(FIXTURES / "USC00012345.dly", elements=["PRCP"], accept_quality_flags="D")
    assert flagged["prcp"][2] == 10.0


def test_ghcn_daily_units_bounds_and_errors() -> None:
    # Arrange / Act
    us = read_ghcn_daily(FIXTURES / "USC00012345.dly", units="us", start="2000-02-28", end="2000-03-02")

    # Assert
    assert us.length == 4 and us.units["prcp"] == "in" and us.units["tmax"] == "degF"
    assert us["tmax"][0] == (128 / 10) * 1.8 + 32.0
    with pytest.raises(ValueError, match="no \\['TAVG'\\]"):
        read_ghcn_daily(FIXTURES / "USC00012345.dly", elements=["TAVG"])
    with pytest.raises(ValueError, match="distinct members"):
        read_ghcn_daily(FIXTURES / "USC00012345.dly", elements=["WIND"])


def test_csv_wide_and_long_forms_read_the_same_record() -> None:
    # Arrange
    units = {"flow": "cfs", "stage": "ft"}

    # Act
    wide = read_csv_record(FIXTURES / "gauge_wide.csv", step_hours=24.0, units=units, time_basis="local")
    long = read_csv_record(FIXTURES / "gauge_long.csv", step_hours=24.0, units=units, time_basis="local",
                           form="long")

    # Assert: four days; 3 January absent from both tables
    for record in (wide, long):
        assert record.length == 4 and record.names == ("flow", "stage")
        np.testing.assert_array_equal(record.valid["flow"], [True, False, False, True])
        np.testing.assert_array_equal(record.valid["stage"], [True, True, False, False])
        assert record["flow"][3] == 12.0 and record["stage"][1] == 1.1
    assert wide.fingerprint() != long.fingerprint()  # their record identities (file names) differ
    np.testing.assert_array_equal(wide.calendar_ticks, long.calendar_ticks)


def test_csv_reader_refuses_off_grid_repeated_and_unlabelled_input(tmp_path: Path) -> None:
    # Arrange
    off_grid = tmp_path / "off.csv"
    off_grid.write_text("date,flow\n2001-01-01T00:00,1\n2001-01-01T05:00,2\n", encoding="utf-8")
    repeated = tmp_path / "repeat.csv"
    repeated.write_text("date,flow\n2001-01-01,1\n2001-01-01,2\n", encoding="utf-8")
    aware = tmp_path / "aware.csv"
    aware.write_text("date,flow\n2001-01-01T00:00-06:00,1\n2001-01-01T01:00-06:00,2\n", encoding="utf-8")

    # Act / Assert
    with pytest.raises(ValueError, match="regular grid"):
        read_csv_record(off_grid, step_hours=2.0, units={"flow": "cfs"}, time_basis="local")
    with pytest.raises(ValueError, match="repeats"):
        read_csv_record(repeated, step_hours=24.0, units={"flow": "cfs"}, time_basis="local")
    with pytest.raises(ValueError, match="time_basis='utc'"):
        read_csv_record(aware, step_hours=1.0, units={"flow": "cfs"}, time_basis="local")
    utc = read_csv_record(aware, step_hours=1.0, units={"flow": "cfs"}, time_basis="utc")
    assert utc.dates[0] == np.datetime64("2001-01-01T06:00")
    with pytest.raises(ValueError, match="units must give"):
        read_csv_record(off_grid, step_hours=1.0, units={"flow": "cfs"}, series=["flow", "stage"], time_basis="utc")


class _Response(io.BytesIO):
    """A context-manager response holding fixed bytes."""

    def __enter__(self) -> _Response:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()


def test_fetches_build_https_requests_and_write_files_without_network(tmp_path: Path,
                                                                       monkeypatch: pytest.MonkeyPatch) -> None:
    # Arrange
    import stochastics.records._common as common

    seen = []

    def fake_open(request, timeout):
        seen.append((request.full_url, request.get_header("User-agent"), timeout))
        return _Response(b"payload")

    monkeypatch.setattr(common, "open_https", fake_open)

    # Act
    nwis = fetch_nwis("06752000", "2020-01-01", "2020-12-31", tmp_path / "dv.rdb", profile="legacy")
    ghcn = fetch_ghcn_daily("USC00012345", tmp_path / "station.dly")

    # Assert
    assert nwis.read_bytes() == b"payload" and ghcn.read_bytes() == b"payload"
    assert seen[0][0] == ("https://waterservices.usgs.gov/nwis/dv/?format=rdb&sites=06752000&startDT=2020-01-01"
                          "&endDT=2020-12-31&parameterCd=00060&statCd=00003")
    assert seen[1][0] == "https://www.ncei.noaa.gov/pub/data/ghcn/daily/all/USC00012345.dly"
    assert seen[0][1].startswith("stochastics/")
    with pytest.raises(ValueError, match="site"):
        fetch_nwis("6752000", "2020-01-01", "2020-12-31", tmp_path / "x")
    with pytest.raises(ValueError, match="station"):
        fetch_ghcn_daily("bad", tmp_path / "x")
