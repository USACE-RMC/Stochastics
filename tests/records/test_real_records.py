"""Original USGS/NOAA bytes: literal source values, calendars and derived CSV alignment.

These are data-interchange checks, not rainfall/runoff or basin qualification.
"""

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from stochastics.records import (
    align_records,
    read_csv_record,
    read_ghcn_daily,
    read_nwis_daily,
    read_nwis_instantaneous,
)

REAL = Path(__file__).resolve().parents[1] / "fixtures/records/real"


def test_original_provider_bytes_match_acquisition_manifest():
    for item in json.loads((REAL / "provenance.json").read_text()):
        raw = (REAL / item["file"]).read_bytes()
        assert item["status"] == "downloaded"
        assert len(raw) == item["bytes"]
        assert hashlib.sha256(raw).hexdigest() == item["sha256"]


def test_usgs_daily_leap_day_literal_values_and_si_conversion():
    us = read_nwis_daily(REAL / "usgs-daily.rdb", units="us", approved_only=True)
    si = read_nwis_daily(REAL / "usgs-daily.rdb", units="si")
    np.testing.assert_array_equal(us["discharge"], [4950, 4660, 3370, 2060, 1820])
    np.testing.assert_allclose(si["discharge"], np.array([4950, 4660, 3370, 2060, 1820]) * 0.028316846592,
                               rtol=5e-16)  # Literal exact conversion vs the production 0.3048**3 reduction.
    assert us.dates[2] == np.datetime64("2020-02-29")
    assert us.time_basis == "local" and us.valid_mask().all()
    with pytest.raises(ValueError):
        us["discharge"][0] = 0


def test_real_instantaneous_dst_day_is_23_contiguous_utc_hours():
    record = read_nwis_instantaneous(REAL / "usgs-instantaneous.rdb", units="us", min_readings=4)
    assert record.length == 23 and record.time_basis == "utc"
    assert record.dates[0] == np.datetime64("2020-03-08T06:00")
    assert record.dates[-1] == np.datetime64("2020-03-09T04:00")
    assert record["discharge"][0] == 2000
    assert record["discharge"][-1] == 1885
    assert record.valid_mask().all()
    np.testing.assert_array_equal(np.diff(record.calendar_ticks), [36_000_000_000] * 22)


def test_noaa_literal_leap_day_and_observed_storm_depth():
    record = read_ghcn_daily(REAL / "USW00003927.dly", start="2020-02-01", end="2020-02-29")
    assert record.length == 29 and record.time_basis == "local"
    assert record["prcp"][11] == 42.2  # NOAA fixed-width VALUE12 = 422 tenths of mm.
    assert record["tmax"][-1] == 23.9 and record["tmin"][-1] == 6.7
    assert record.units == {"prcp": "mm", "tmax": "degC", "tmin": "degC"}


def test_real_alignment_and_derived_csv_keep_gaps_and_time_basis(tmp_path):
    flow = read_nwis_daily(REAL / "usgs-daily.rdb", units="us")
    rain = read_ghcn_daily(REAL / "USW00003927.dly", start="2020-02-27", end="2020-03-02")
    merged = align_records([flow, rain])
    assert merged.length == 5 and len(merged.names) == 4
    np.testing.assert_array_equal(merged["usgs:08057000/discharge"], flow["discharge"])
    # This CSV is explicitly derived, with one deliberately omitted source row.
    path = tmp_path / "derived.csv"
    path.write_text("date,flow\n2020-02-27,4950\n2020-02-29,3370\n2020-03-01,2060\n2020-03-02,1820\n")
    csv = read_csv_record(path, step_hours=24, units={"flow": "cfs"}, time_basis="local", record_id="derived")
    np.testing.assert_array_equal(csv.valid_mask(), [True, False, True, True, True])
    aligned = align_records([csv, rain])
    np.testing.assert_array_equal(aligned.valid_mask(), [True, False, True, True, True])
    utc = read_csv_record(path, step_hours=24, units={"flow": "cfs"}, time_basis="utc", record_id="utc")
    with pytest.raises(ValueError, match="time bases"):
        align_records([utc, rain])
