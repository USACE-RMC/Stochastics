"""The NWIS RDB text parsers: the annual peak file, daily values and instantaneous readings, kept as reported.

The fixtures (``fixtures/records/nwis_rdb_*.rdb``) follow the NWIS RDB layouts; ``nwis_rdb_peak.rdb`` is an excerpt
of a real peak file with two constructed rows.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from stochastics.records.nwis import (
    PEAK_CODES,
    parse_nwis_daily_values,
    parse_nwis_peaks,
    parse_nwis_readings,
    read_nwis_peaks,
)

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures" / "records"


def _text(name: str) -> str:
    return (FIXTURES / f"nwis_rdb_{name}.rdb").read_text(encoding="utf-8")


# --- peak file ----------------------------------------------------------------------------


def test_peaks_carry_codes_water_years_and_missing_discharge() -> None:
    # Arrange
    text = _text("peak")

    # Act
    records = parse_nwis_peaks(text)

    # Assert
    assert [r.water_year for r in records] == [1908, 1915, 1916, 2016]
    assert records[0].discharge == 145000.0 and records[0].codes == ("7",) and records[0].gage_height == 19.0
    assert records[1].codes == ("2", "5") and not records[1].month_known and records[0].month_known
    assert math.isnan(records[2].discharge) and records[2].gage_height == 12.3
    assert records[2].gage_height_codes == ("5",)
    assert records[3].peak_time == "14:15" and records[3].codes == ("6", "C") and records[3].site == "08055500"


def test_read_nwis_peaks_reads_the_file_as_the_parser_reads_its_text() -> None:
    # Arrange / Act
    from_file = read_nwis_peaks(FIXTURES / "nwis_rdb_peak.rdb")

    # Assert
    assert [r.peak_date for r in from_file] == [r.peak_date for r in parse_nwis_peaks(_text("peak"))]


def test_peaks_with_a_january_year_keep_the_calendar_year() -> None:
    # Arrange / Act
    records = parse_nwis_peaks(_text("peak"), start_month=1)

    # Assert
    assert [r.water_year for r in records] == [1908, 1915, 1916, 2015]


def test_peaks_refuse_text_without_a_header_or_a_required_column() -> None:
    # Arrange / Act / Assert
    with pytest.raises(ValueError, match="header"):
        parse_nwis_peaks("# only a comment\n")
    with pytest.raises(ValueError, match="peak_va"):
        parse_nwis_peaks("agency_cd\tsite_no\tpeak_dt\n5s\t15s\t10d\n")


def test_peak_codes_explain_regulation_and_historic_peaks() -> None:
    # Arrange / Act / Assert
    assert "regulation" in PEAK_CODES["6"].lower()
    assert "historic" in PEAK_CODES["7"].lower()
    with pytest.raises(TypeError):
        PEAK_CODES["Z"] = "changed"  # type: ignore[index]


# --- daily values -------------------------------------------------------------------------


def test_daily_values_fill_absent_days_and_non_numeric_values_with_nan() -> None:
    # Arrange / Act
    record = parse_nwis_daily_values(_text("daily"))

    # Assert
    assert record.site == "08057000"
    np.testing.assert_array_equal(record.dates, np.arange("2015-09-28", "2015-10-05", dtype="datetime64[D]"))
    np.testing.assert_array_equal(record.values, [100, 400, 700, 1000, np.nan, np.nan, 250])
    assert record.qualifiers == ("A", "A", "A", "A:e", "", "P", "P")


def test_daily_values_refuse_mixed_site_identity_and_no_rows() -> None:
    # Arrange
    text = _text("daily").replace("08057000", "99999999", 1)

    # Act / Assert
    with pytest.raises(ValueError, match="site"):
        parse_nwis_daily_values(text)
    with pytest.raises(ValueError, match="no data rows"):
        parse_nwis_daily_values("agency_cd\tsite_no\tdatetime\n5s\t15s\t20d\n")


def test_a_day_reported_twice_keeps_its_later_row() -> None:
    # Arrange
    text = _text("daily") + "USGS\t08057000\t2015-09-28\t111\tP\n"

    # Act
    record = parse_nwis_daily_values(text)

    # Assert
    assert record.values[0] == 111.0 and record.qualifiers[0] == "P"


# --- instantaneous readings ---------------------------------------------------------------


def test_readings_separate_the_repeated_daylight_saving_hour_and_merge_files() -> None:
    # Arrange
    texts = [_text("iv_a"), _text("iv_b")]

    # Act
    record = parse_nwis_readings(texts)

    # Assert
    expected_utc = np.array(["2015-11-01T05:30", "2015-11-01T06:00", "2015-11-01T06:30", "2015-11-01T07:00",
                             "2015-11-01T07:30", "2015-11-01T09:15", "2015-11-01T09:45"], dtype="datetime64[m]")
    np.testing.assert_array_equal(record.utc, expected_utc)
    np.testing.assert_array_equal(record.values, [10, 20, 30, 40, np.nan, 70, 90])
    assert record.standard_offset_hours == -6.0
    assert record.qualifiers[5] == "P"


def test_readings_on_standard_and_daylight_clocks() -> None:
    # Arrange
    record = parse_nwis_readings([_text("iv_a"), _text("iv_b")])

    # Act
    standard = record.standard_times()
    daylight = record.standard_times(-5)

    # Assert
    assert standard[0] == np.datetime64("2015-10-31T23:30") and daylight[0] == np.datetime64("2015-11-01T00:30")
    assert standard.dtype == np.dtype("datetime64[m]")


@pytest.mark.parametrize("separate_files", [False, True])
def test_readings_refuse_mixed_site_identity(separate_files: bool) -> None:
    # Arrange
    original = _text("iv_a")
    texts = [original, original.replace("08055500", "99999999")] if separate_files \
        else original.replace("08055500", "99999999", 1)

    # Act / Assert
    with pytest.raises(ValueError, match="site"):
        parse_nwis_readings(texts)


def test_readings_refuse_an_unknown_time_zone_code_and_empty_files() -> None:
    # Arrange
    text = _text("iv_b").replace("CST", "XYZ")

    # Act / Assert
    with pytest.raises(ValueError, match="time-zone"):
        parse_nwis_readings(text)
    with pytest.raises(ValueError, match="no data rows"):
        parse_nwis_readings("agency_cd\tsite_no\tdatetime\ttz_cd\n5s\t15s\t20d\t6s\n")
