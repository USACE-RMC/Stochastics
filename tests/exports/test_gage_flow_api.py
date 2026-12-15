"""Native flow records through the shared gage API, with the existing variable clocks preserved."""

import datetime as dt

import numpy as np
import pytest

pytest.importorskip("hecdss")

from hecdss import HecDss  # noqa: E402

from stochastics.exports.dss import GAGE_VARIABLES, gage_pathname, write_gage_series  # noqa: E402


@pytest.mark.parametrize("unit,stored_unit", [("cfs", "CFS"), ("m3/s", "M3/S")])
@pytest.mark.parametrize("data_type", [None, "INST-VAL", "PER-AVER"])
@pytest.mark.parametrize("hours,e_part,stored_e", [(0.5, "30MIN", "30Minute"), (1, "1HOUR", "1Hour"),
                                               (24, "1DAY", "1Day")])
def test_shared_gage_api_writes_native_flow_with_literal_clocks(
    tmp_path, unit, stored_unit, data_type, hours, e_part, stored_e,
):
    assert "flow" in GAGE_VARIABLES
    start = dt.datetime(2015, 5, 1)
    values = np.array([[0.0, 1.25, 32.5]])
    path = tmp_path / "flow.dss"
    kwargs = {} if data_type is None else {"data_type": data_type}
    pathname, = write_gage_series(path, window_start=start, values=values, locations=["Gage"],
                                  variable="flow", value_unit=unit, output_unit=stored_unit,
                                  interval_hours=hours, **kwargs)
    assert pathname == gage_pathname("Gage", "flow", interval_hours=hours) == f"//Gage/FLOW//{e_part}//"
    dss = HecDss(str(path))
    try:
        record = dss.get(pathname.replace(f"/{e_part}/", f"/{stored_e}/"))
    finally:
        dss.close()
    offset = 1 if data_type == "PER-AVER" else 0
    assert list(record.times) == [start + dt.timedelta(hours=(i + offset) * hours) for i in range(3)]
    assert (record.units, record.data_type) == (stored_unit, data_type or "INST-VAL")
    assert np.array_equal(np.asarray(record.values, dtype=np.float64).view(np.uint64), values[0].view(np.uint64))


@pytest.mark.parametrize("changes,message", [
    ({"value_unit": "cms"}, "value_unit"), ({"output_unit": "M3/S"}, "output_unit"),
    ({"data_type": "PER-CUM"}, "data_type"), ({"data_type": ""}, "data_type"),
    ({"interval_hours": 5}, "interval_hours"), ({"locations": ["Gage", "Extra"]}, "rows"),
    ({"values": np.array([[np.inf]])}, "finite"), ({"values": np.ones(3)}, "shape"),
    ({"window_start": dt.datetime(2015, 5, 1, 0, 1)}, "boundary"),
])
def test_shared_flow_api_refuses_invalid_inputs_before_writing(tmp_path, changes, message):
    arguments = dict(window_start=dt.datetime(2015, 5, 1), values=np.array([[1.0, 2.0]]), locations=["Gage"],
                     variable="flow", value_unit="cfs")
    with pytest.raises(ValueError, match=message):
        write_gage_series(tmp_path / "invalid.dss", **(arguments | changes))
    assert not (tmp_path / "invalid.dss").exists()


def test_shared_flow_api_retains_existing_file_and_append_behavior(tmp_path):
    path = tmp_path / "flow.dss"
    arguments = dict(window_start=dt.datetime(2015, 5, 1), values=np.array([[-1.0, 2.0]]), locations=["Gage"],
                     variable="flow", value_unit="cfs")
    pathname, = write_gage_series(path, **arguments)
    with pytest.raises(FileExistsError):
        write_gage_series(path, **arguments)
    write_gage_series(path, **(arguments | {"values": np.array([[-2.0, 3.0]])}), append=True)
    dss = HecDss(str(path))
    try:
        record = dss.get(pathname)
    finally:
        dss.close()
    assert list(record.values) == [-2.0, 3.0]


@pytest.mark.parametrize("variable,unit,fixed_type,bad_type", [
    ("precipitation", "mm", "PER-CUM", "INST-VAL"), ("temperature", "DEG C", "INST-VAL", "PER-AVER"),
])
def test_legacy_gage_variables_retain_end_stamps_and_fixed_types(tmp_path, variable, unit, fixed_type, bad_type):
    start = dt.datetime(2015, 5, 1)
    arguments = dict(window_start=start, values=np.array([[1.0, 2.0]]), locations=["Gage"], variable=variable,
                     value_unit=unit)
    for label,extra in [("default", {}), ("explicit", {"data_type": fixed_type})]:
        path = tmp_path / f"{label}.dss"
        pathname, = write_gage_series(path, **arguments, **extra)
        dss = HecDss(str(path))
        try:
            record = dss.get(pathname)
        finally:
            dss.close()
        assert list(record.times) == [start + dt.timedelta(hours=i) for i in (1, 2)]
        assert record.data_type == fixed_type
        assert list(record.values) == [1.0, 2.0]
    with pytest.raises(ValueError, match="data_type"):
        write_gage_series(tmp_path / "invalid.dss", **arguments, data_type=bad_type)
    assert not (tmp_path / "invalid.dss").exists()
