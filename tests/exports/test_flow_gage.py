"""Flow series and gage files for HEC-HMS source elements, against records and text HEC-HMS 4.13 wrote itself.

The reference is the routing verification project of HEC-HMS 4.13 (``tests/exports/fixtures/hms-gage/``): its DSS
file holds three flow gages HEC-HMS wrote (``INST-VAL``, ``CFS``, hourly and 30-minute), its ``.gage`` file the gage
definitions, and two tables read from the same DSS files by a second library, HEC's ``Hec.Dss`` for .NET: the gage
values, and the outflow of the source element HEC-HMS routed from gage 1. The writers here must reproduce the
records field for field and value for value, and the gage file byte for byte.
"""

from __future__ import annotations

import csv
import datetime
import hashlib
from functools import partial
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("hecdss")

from hecdss import HecDss  # noqa: E402

from stochastics.exports.dss import (  # noqa: E402
    DSS_UNDEFINED,
    FLOW_DATA_TYPES,
    FLOW_UNITS,
    flow_pathname,
    flow_series_window,
    flow_stamps,
    write_flow_series,
    write_gage_series,
)
from stochastics.exports.hms_gage import GageRecord, gage_time_text, write_gage_file  # noqa: E402
from stochastics.exports.hms_met import read_control_start  # noqa: E402

FIXTURES = Path(__file__).resolve().parent / "fixtures" / "hms-gage"
SHA256 = {
    "RMC_Verification.dss": "fc8902c9ce5f219f0c5e35f28b24a209637998777b470c0e7e3da0700af8d174",
    "RMC_Verification.gage": "53b9de856d5435216892741c329f57625b62fb2e174ad22b992dfdc361175ac1",
    "Control_1.control": "1a840fa01bfa55600503a5febebaaa715fb16293c014924aa69bd49dbde210a0",
    "trinity-flow-gage.gage": "fee41ac96fb05247738a71ec13ab15c77eb1d7867281a95809baf83244f2f18b",
}
# The three HEC-HMS flow gages: B part, interval in hours, the E part HEC-HMS writes in the gage file, and the
# E part the DSS library stores.
GAGES = {"gage1_flow": ("Gage 1", 1.0, "1HOUR", "1Hour"), "gage2_flow": ("Gage 2", 1.0, "1HOUR", "1Hour"),
         "gage3_flow": ("Gage 3", 0.5, "30MIN", "30Minute")}
HOUR = datetime.timedelta(hours=1)


def _net_rows(name: str) -> dict[str, list[dict[str, str]]]:
    """The rows of a ``Hec.Dss`` table, grouped by record id."""
    lines = [line for line in (FIXTURES / name).read_text(encoding="utf-8").splitlines() if not line.startswith("#")]
    groups: dict[str, list[dict[str, str]]] = {}
    for row in csv.DictReader(lines):
        groups.setdefault(row["record_id"] if "record_id" in row else row["run_id"], []).append(row)
    return groups


def _net_values(rows: list[dict[str, str]]) -> tuple[list[datetime.datetime], np.ndarray]:
    """The timestamps and values of one record as ``Hec.Dss`` read them."""
    times = [datetime.datetime.fromisoformat(row["timestamp"][:19]) for row in rows]
    return times, np.array([float(row["value"]) for row in rows], dtype=np.float64)


def _record(path: Path, pathname: str):
    """Read one regular time series."""
    HecDss.set_global_debug_level(1)
    dss = HecDss(str(path))
    try:
        return dss.get(pathname)
    finally:
        dss.close()


def _catalog(path: Path, location: str) -> list[str]:
    """The stored flow pathnames of one location, sorted."""
    HecDss.set_global_debug_level(1)
    dss = HecDss(str(path))
    try:
        return sorted(p for p in dss.get_catalog().uncondensed_paths if p.split("/")[2:4] == [location, "FLOW"])
    finally:
        dss.close()


def test_the_reference_files_are_the_recorded_bytes() -> None:
    for name, digest in SHA256.items():
        assert hashlib.sha256((FIXTURES / name).read_bytes()).hexdigest() == digest, name


def test_both_libraries_read_the_hms_flow_gages_alike() -> None:
    """hecdss reads HEC-HMS's records as Hec.Dss for .NET read them: INST-VAL, CFS, every time and value."""
    rows = _net_rows("hecdss-net-flow-gages.csv")
    assert sorted(rows) == sorted(GAGES)
    for record_id, (location, _, e_part, stored_e) in GAGES.items():
        assert {row["pathname"] for row in rows[record_id]} == {f"//{location}/FLOW//{e_part}/GAGE/"}
        assert {(row["units"], row["data_type"]) for row in rows[record_id]} == {("CFS", "INST-VAL")}
        series = _record(FIXTURES / "RMC_Verification.dss", f"//{location}/FLOW//{stored_e}/GAGE/")
        times, values = _net_values(rows[record_id])
        assert (series.units, series.data_type) == ("CFS", "INST-VAL")
        assert list(series.times) == times
        assert np.array_equal(np.asarray(series.values, dtype=np.float64), values)


@pytest.mark.parametrize("record_id", sorted(GAGES))
@pytest.mark.parametrize("shared_api", [False, True])
def test_the_writer_reproduces_hms_flow_gage_records(tmp_path: Path, record_id: str, shared_api: bool) -> None:
    """Given HEC-HMS's values, the writer stores the same record: pathname, blocks, type, units, times, values."""
    location, hours, e_part, stored_e = GAGES[record_id]
    reference = _record(FIXTURES / "RMC_Verification.dss", f"//{location}/FLOW//{stored_e}/GAGE/")
    values = np.asarray(reference.values, dtype=np.float64)
    path = tmp_path / "flow.dss"
    writer = partial(write_gage_series, variable="flow") if shared_api else write_flow_series
    (written,) = writer(path, window_start=reference.times[0], values=values[np.newaxis, :],
                                   locations=[location], value_unit="cfs", version="GAGE", interval_hours=hours)
    assert written == f"//{location}/FLOW//{e_part}/GAGE/"
    assert written == _net_rows("hecdss-net-flow-gages.csv")[record_id][0]["pathname"]
    assert _catalog(path, location) == _catalog(FIXTURES / "RMC_Verification.dss", location)
    series = _record(path, f"//{location}/FLOW//{stored_e}/GAGE/")
    assert (series.units, series.data_type, series.interval) == (reference.units, reference.data_type,
                                                                 reference.interval)
    assert list(series.times) == list(reference.times)
    assert list(series.times) == list(flow_stamps(reference.times[0], values.size, interval_hours=hours))
    assert np.array_equal(np.asarray(series.values, dtype=np.float64).view(np.uint64), values.view(np.uint64))


def test_hms_routes_an_inst_val_gage_instant_for_instant() -> None:
    """The HEC-HMS source fed by gage 1 releases the gage's value at each instant, from the run start on.

    This is why a hydrograph whose step value is the flow at the step's start is written as INST-VAL at each step
    start: HEC-HMS then reads back exactly the flows the recipe decided.
    """
    gage_times, gage = _net_values(_net_rows("hecdss-net-flow-gages.csv")["gage1_flow"])
    source_times, source = _net_values(_net_rows("hecdss-net-source-flow.csv")["muskingum"])
    assert source_times == gage_times
    assert np.allclose(source, gage, rtol=1e-12, atol=0.0)
    start = read_control_start((FIXTURES / "Control_1.control").read_bytes().decode("utf-8"))
    assert (start, start + 456 * HOUR) == flow_series_window(gage_times[0], gage.size) == (gage_times[0],
                                                                                         gage_times[-1])


def test_the_gage_file_is_hms_own_text() -> None:
    """The four gages of the routing verification project come out byte for byte as HEC-HMS 4.13 wrote them."""
    def window(start: datetime.datetime, steps: int, hours: float) -> tuple[datetime.datetime, datetime.datetime]:
        return flow_series_window(start, steps, interval_hours=hours)

    january = datetime.datetime(2000, 1, 1)
    common = {"dss_file_name": "RMC_Verification.dss", "data_source_type": "Manual Entry"}
    records = [
        GageRecord(name="Gage 1", gage_type="Precipitation", dss_pathname="//Gage 1/PRECIP-INC//1DAY/GAGE/",
                   windows=[(datetime.datetime(1996, 1, 1), datetime.datetime(1998, 12, 31))],
                   last_modified=datetime.datetime(2026, 7, 14, 17, 21, 41), **common),
        GageRecord(name="Gage 1", gage_type="Flow", dss_pathname=flow_pathname("Gage 1", version="GAGE"),
                   windows=[window(january, 457, 1)], last_modified=datetime.datetime(2026, 7, 14, 15, 17, 24),
                   **common),
        GageRecord(name="Gage 3", gage_type="Flow",
                   dss_pathname=flow_pathname("Gage 3", version="GAGE", interval_hours=0.5),
                   windows=[window(january, 25, 0.5)], last_modified=datetime.datetime(2026, 7, 14, 15, 17, 26),
                   **common),
        GageRecord(name="Gage 2", gage_type="Flow", dss_pathname=flow_pathname("Gage 2", version="GAGE"),
                   windows=[window(january, 457, 1)], last_modified=datetime.datetime(2026, 7, 14, 15, 17, 25),
                   **common),
    ]
    text = write_gage_file(records, manager_name="RMC Verification", modified=datetime.datetime(2000, 1, 1))
    assert text.encode("utf-8") == (FIXTURES / "RMC_Verification.gage").read_bytes()


def test_an_external_dss_flow_gage_is_hms_own_text() -> None:
    """An External DSS flow gage of the Trinity River model (HEC-HMS 4.13) comes out byte for byte."""
    record = GageRecord(name="Clear Fk nr Aledo TX", gage_type="Flow", dss_file_name="data\\Observed.dss",
                        dss_pathname="/CLEAR FK TRINITY RV/ALEDO TX/FLOW/01OCT2010 - 01JAN2017/1HOUR/USGS/",
                        windows=[(datetime.datetime(2000, 1, 1), datetime.datetime(2000, 1, 2))])
    text = write_gage_file([record], manager_name="Trinity_River_Abv_Dallas",
                           modified=datetime.datetime(2018, 3, 27, 12, 44, 41))
    assert text.encode("utf-8") == (FIXTURES / "trinity-flow-gage.gage").read_bytes()


def test_a_description_and_several_windows_follow_the_hms_layout() -> None:
    record = GageRecord(name="Inflow", gage_type="Flow", dss_file_name="inflow.dss", description="Event 3 inflow",
                        dss_pathname="//Inflow/FLOW//1HOUR/E3/",
                        windows=[(datetime.datetime(2004, 6, 18), datetime.datetime(2004, 6, 23)),
                                 (datetime.datetime(2004, 6, 28), datetime.datetime(2004, 7, 2, 1))])
    lines = write_gage_file([record], manager_name="M", modified=datetime.datetime(2026, 1, 2, 3, 4, 5),
                            line_ending="\n").split("\n")
    assert lines[7:10] == ["     Gage: Inflow", "     Gage Type: Flow", "     Description: Event 3 inflow"]
    assert lines[-6:] == ["       Start Time: 18 June 2004, 00:00", "       End Time: 23 June 2004, 00:00",
                          "       Start Time: 28 June 2004, 00:00", "       End Time: 2 July 2004, 01:00",
                          "     End Variant: Variant-1", "End: "]


def test_gage_records_validate_their_fields() -> None:
    good = {"name": "a", "gage_type": "Flow", "dss_file_name": "a.dss", "dss_pathname": "//a/FLOW//1HOUR//",
            "windows": [(datetime.datetime(2000, 1, 1), datetime.datetime(2000, 1, 2))]}
    cases = (({"gage_type": "Temperature"}, ValueError, "gage_type"),
             ({"data_source_type": "Manual"}, ValueError, "data_source_type"),
             ({"name": ""}, ValueError, "name"), ({"name": "a\nb"}, ValueError, "name"),
             ({"windows": []}, ValueError, "at least one"),
             ({"windows": [(datetime.datetime(2000, 1, 2), datetime.datetime(2000, 1, 1))]}, ValueError, "before"),
             ({"windows": [(datetime.datetime(2000, 1, 1, 0, 0, 30), datetime.datetime(2000, 1, 2))]}, ValueError,
              "whole minute"),
             ({"windows": [("2000-01-01", datetime.datetime(2000, 1, 2))]}, TypeError, "datetime"),
             ({"description": ""}, ValueError, "description"),
             ({"reference_height": float("nan")}, ValueError, "finite"))
    for changes, error, message in cases:
        with pytest.raises(error, match=message):
            GageRecord(**{**good, **changes})
    record = GageRecord(**good)
    assert isinstance(record.windows, tuple)
    with pytest.raises(ValueError, match="two Flow gages"):
        write_gage_file([record, record], manager_name="M", modified=datetime.datetime(2026, 1, 1))
    with pytest.raises(TypeError, match="GageRecord"):
        write_gage_file(["a"], manager_name="M", modified=datetime.datetime(2026, 1, 1))  # type: ignore[list-item]
    with pytest.raises(ValueError, match="line_ending"):
        write_gage_file([record], manager_name="M", modified=datetime.datetime(2026, 1, 1), line_ending="\r")
    assert gage_time_text(datetime.datetime(2016, 4, 16, 1)) == "16 April 2016, 01:00"


def test_flow_pathnames_name_every_dss_interval() -> None:
    assert flow_pathname("Inflow", basin="B", version="E 1") == "/B/Inflow/FLOW//1HOUR/E 1/"
    for hours, e_part in ((1 / 60, "1MIN"), (0.25, "15MIN"), (0.5, "30MIN"), (2, "2HOUR"), (12, "12HOUR"),
                          (24, "1DAY"), (np.float64(6.0), "6HOUR")):
        assert flow_pathname("x", interval_hours=hours).split("/")[5] == e_part
    for kwargs, message in (({"interval_hours": 7}, "interval"), ({"interval_hours": 48}, "interval"),
                            ({"interval_hours": True}, "interval"), ({"interval_hours": "1"}, "interval"),
                            ({"interval_hours": float("nan")}, "interval"), ({"location": ""}, "empty"),
                            ({"location": "a/b"}, "separator"), ({"version": "a/b"}, "separator")):
        with pytest.raises(ValueError, match=message):
            flow_pathname(**{"location": "x", **kwargs})


def test_flow_stamps_and_windows_by_data_type() -> None:
    start = datetime.datetime(2016, 4, 16, 6)
    assert flow_stamps(start, 3) == (start, start + HOUR, start + 2 * HOUR)
    assert flow_stamps(start, 2, data_type="PER-AVER") == (start + HOUR, start + 2 * HOUR)
    assert flow_stamps(np.datetime64("2016-04-16T06:15"), 1, interval_hours=0.25) == (
        datetime.datetime(2016, 4, 16, 6, 15),)
    assert flow_stamps(start, 0) == ()
    assert flow_series_window(start, 1) == (start, start)
    assert flow_series_window(start, 4, data_type="PER-AVER") == (start, start + 4 * HOUR)
    day = datetime.datetime(2001, 3, 1)
    assert flow_series_window(day, 3, interval_hours=24, data_type="PER-AVER") == (day, datetime.datetime(2001, 3, 4))
    for kwargs, message in (({"data_type": "PER-CUM"}, "data_type"), ({"window_start": start + 0.5 * HOUR},
                                                                         "boundary"),
                            ({"window_start": day + 6 * HOUR, "interval_hours": 24}, "boundary"),
                            ({"window_start": "2016-01-01"}, "datetime"),
                            ({"window_start": datetime.datetime(2016, 1, 1, tzinfo=datetime.UTC)}, "naive"),
                            ({"window_start": np.datetime64("NaT", "s")}, "NaT"), ({"steps": -1}, "steps")):
        with pytest.raises(ValueError, match=message):
            flow_stamps(**{"window_start": start, "steps": 2, **kwargs})
    with pytest.raises(ValueError, match="steps"):
        flow_series_window(start, 0)


@pytest.mark.parametrize(("hours", "data_type", "unit", "stored_e"), [
    (1.0, "INST-VAL", "cfs", "1Hour"), (1.0, "PER-AVER", "m3/s", "1Hour"), (24.0, "PER-AVER", "cfs", "1Day"),
    (0.25, "INST-VAL", "m3/s", "15Minute"), (24.0, "INST-VAL", "m3/s", "1Day")])
def test_flow_series_round_trip(tmp_path: Path, hours: float, data_type: str, unit: str, stored_e: str) -> None:
    """Every value comes back bitwise at its stamp, NaN as the undefined value, under HEC-HMS's unit label."""
    rng = np.random.default_rng(11)
    values = rng.gamma(2.0, 300.0, size=(2, 50))
    values[1, 7] = np.nan
    start = datetime.datetime(1999, 12, 31) if hours == 24 else datetime.datetime(1999, 12, 31, 18)
    path = tmp_path / "flows.dss"
    written = write_flow_series(path, window_start=start, values=values, locations=["Upper", "Lower"],
                                value_unit=unit, data_type=data_type, basin="BASIN", version="EVENT 4",
                                interval_hours=hours)
    e_part = written[0].split("/")[5]
    assert written == (f"/BASIN/Upper/FLOW//{e_part}/EVENT 4/", f"/BASIN/Lower/FLOW//{e_part}/EVENT 4/")
    stamps = flow_stamps(start, 50, interval_hours=hours, data_type=data_type)
    for row, location in enumerate(("Upper", "Lower")):
        series = _record(path, f"/BASIN/{location}/FLOW//{stored_e}/EVENT 4/")
        assert (series.units, series.data_type) == (FLOW_UNITS[unit], data_type)
        assert tuple(series.times) == stamps
        expected = np.where(np.isnan(values[row]), DSS_UNDEFINED, values[row])
        assert np.array_equal(np.asarray(series.values, dtype=np.float64).view(np.uint64), expected.view(np.uint64))
    write_flow_series(path, window_start=start, values=values[:1] * 2.0, locations=["Upper"], value_unit=unit,
                      data_type=data_type, basin="BASIN", version="EVENT 4", interval_hours=hours, append=True)
    series = _record(path, f"/BASIN/Upper/FLOW//{stored_e}/EVENT 4/")
    assert np.array_equal(np.asarray(series.values, dtype=np.float64), values[0] * 2.0)


def test_flow_series_validate_their_inputs(tmp_path: Path) -> None:
    start = datetime.datetime(2016, 1, 1)
    good = {"window_start": start, "values": np.ones((2, 3)), "locations": ["a", "b"], "value_unit": "cfs"}
    cases = (({"values": np.ones(3)}, "shape"), ({"values": np.ones((2, 0))}, "shape"),
             ({"values": np.array([["a", "b"]])}, "shape"), ({"values": np.full((2, 3), np.inf)}, "finite"),
             ({"locations": ["a"]}, "rows"), ({"locations": "ab"}, "rows"), ({"locations": ["a", "a"]}, "distinct"),
             ({"value_unit": "CFS"}, "value_unit"), ({"value_unit": "cms"}, "value_unit"),
             ({"data_type": "INST-CUM"}, "data_type"), ({"interval_hours": 5}, "interval"),
             ({"window_start": start + datetime.timedelta(minutes=30)}, "boundary"), ({"basin": "a/b"}, "separator"))
    for changes, message in cases:
        with pytest.raises(ValueError, match=message):
            write_flow_series(tmp_path / "bad.dss", **{**good, **changes})
    assert not (tmp_path / "bad.dss").exists()
    write_flow_series(tmp_path / "ok.dss", **good)
    with pytest.raises(FileExistsError):
        write_flow_series(tmp_path / "ok.dss", **good)
    assert FLOW_DATA_TYPES == ("INST-VAL", "PER-AVER")
    assert FLOW_UNITS == {"cfs": "CFS", "m3/s": "M3/S"}
