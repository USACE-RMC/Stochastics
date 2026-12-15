"""State records: the ``stochastics.state-record`` 1.0 layout, its fingerprint and its checks."""

from __future__ import annotations

import hashlib
import struct
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pytest

from stochastics.identity import dotnet_ticks
from stochastics.records.states import (
    STATE_COLUMN_KINDS,
    STATE_PARAMETER_STEMS,
    STATE_PREFIXES,
    StateColumn,
    StateRecord,
    read_state_record,
    write_state_record,
)

TOKEN = "ab" * 32 + "#0"
GUID = "0f1e2d3c-4b5a-4968-8776-655443322110"
COLUMNS = (StateColumn(f"ic__{TOKEN}.InitialDeficit", "initial-condition", GUID, TOKEN, "InitialDeficit", "in",
                       'Sub "A", north'),
           StateColumn(f"pool__{TOKEN}", "record", GUID, TOKEN, "InitialElevation", "ft", "Lake"))


def _record() -> StateRecord:
    """Ten days across 29 February with one NaN state."""
    ticks = [dotnet_ticks(datetime(2000, 2, 25) + timedelta(days=day)) for day in range(10)]
    deficit = np.linspace(0.1, 1.0, 10) / 3.0
    deficit[4] = np.nan
    return StateRecord("USCustomary", COLUMNS, ticks, {COLUMNS[0].name: deficit,
                                                       COLUMNS[1].name: 512.25 + np.arange(10) / 7.0})


def _fingerprint(record: StateRecord) -> str:
    """An independent transcription of the record's fingerprint."""
    digest = hashlib.sha256(b"stochastics.state-record/1.0\nUSCustomary\n")
    for column in record.columns:
        digest.update(column.name.encode() + b"\n")
    for row, tick in enumerate(record.calendar_ticks.tolist()):
        digest.update(struct.pack("<q", tick))
        for column in record.columns:
            value = float(record.values(column.name)[row])
            digest.update(bytes.fromhex("000000000000f8ff") if value != value else struct.pack("<d", value))
    return digest.hexdigest()


def test_the_fingerprint_is_pinned_and_names_carry_no_identity() -> None:
    """The §5.3 stream, NaN as .NET's double.NaN; renaming an element or its identifier changes nothing."""
    # Arrange
    record = _record()
    renamed = StateRecord("USCustomary", [StateColumn(c.name, c.kind, "11111111-2222-3333-4444-555555555555", c.token,
                                                      c.parameter, c.units, "renamed") for c in COLUMNS],
                          record.calendar_ticks, {c.name: record.values(c.name) for c in COLUMNS})
    # Act and Assert
    assert record.fingerprint == _fingerprint(record)
    assert renamed.fingerprint == record.fingerprint
    assert np.array_equal(record.complete_days(), np.arange(10) != 4)
    assert COLUMNS[0].slot == f"{TOKEN}.InitialDeficit" and COLUMNS[1].slot == TOKEN


def test_a_record_round_trips_through_the_text_layout(tmp_path: Path) -> None:
    """Write then read: the same columns, rows, NaN and fingerprint; the text is pinned."""
    # Arrange
    record = _record()
    # Act
    path = write_state_record(tmp_path / "por.state.csv", record)
    back = read_state_record(path)
    # Assert
    lines = path.read_text(encoding="utf-8").split("\n")
    assert lines[:5] == ["# stochastics.state-record,1.0", "# unit_system,USCustomary", "# interval_hours,24",
                         "# rows,10", f"# fingerprint,{record.fingerprint}"]
    assert lines[5] == (f"# column,ic__{TOKEN}.InitialDeficit,initial-condition,{GUID},{TOKEN},InitialDeficit,in,"
                        '"Sub ""A"", north"')
    assert lines[7] == f"time,ticks,ic__{TOKEN}.InitialDeficit,pool__{TOKEN}"
    assert lines[8].startswith(f"2000-02-25T00:00:00,{dotnet_ticks(datetime(2000, 2, 25))},")
    assert ",NaN," in lines[12] and lines[12].startswith("2000-02-29T00:00:00,")
    assert back.fingerprint == record.fingerprint and back.columns == record.columns
    for column in COLUMNS:
        assert np.array_equal(back.values(column.name), record.values(column.name), equal_nan=True)


def test_tampered_records_are_refused(tmp_path: Path) -> None:
    """A changed value, a missing row, a foreign first line or a misnamed column is refused."""
    # Arrange
    path = write_state_record(tmp_path / "por.state.csv", _record())
    original = path.read_text(encoding="utf-8")
    # Act and Assert
    path.write_text(original.replace(",512.25\n", ",512.5\n", 1), encoding="utf-8", newline="\n")
    with pytest.raises(ValueError, match="fingerprint"):
        read_state_record(path)
    path.write_text(original.rsplit("\n", 2)[0] + "\n", encoding="utf-8", newline="\n")
    with pytest.raises(ValueError, match="declares 10 rows"):
        read_state_record(path)
    path.write_text(original.replace("# stochastics.state-record,1.0", "# stochastics.state-record,2.0"),
                    encoding="utf-8", newline="\n")
    with pytest.raises(ValueError, match="not a stochastics.state-record"):
        read_state_record(path)
    with pytest.raises(ValueError, match="named pool__"):
        StateColumn(f"ic__{TOKEN}", "record", GUID, TOKEN, "InitialElevation", "ft")


@pytest.mark.parametrize(("ticks", "message"), [
    ([dotnet_ticks(datetime(2000, 1, 1, 6))], "00:00"),
    ([dotnet_ticks(datetime(2000, 1, 2)), dotnet_ticks(datetime(2000, 1, 1))], "increasing"),
])
def test_rows_are_increasing_midnights(ticks: list[int], message: str) -> None:
    """A record holds 00:00 rows only."""
    values = {column.name: np.zeros(len(ticks)) for column in COLUMNS}
    with pytest.raises(ValueError, match=message):
        StateRecord("USCustomary", COLUMNS, ticks, values)


def test_the_column_kinds_prefixes_and_parameters_are_pinned() -> None:
    """Pinned: the column kinds, the ic__/pool__ names and the initial-condition parameters."""
    assert STATE_COLUMN_KINDS == ("initial-condition", "record")
    assert STATE_PREFIXES == {"initial-condition": "ic__", "record": "pool__"}
    assert STATE_PARAMETER_STEMS == ("InitialDeficit", "InitialDischarge", "InitialOutflow", "RoutingState",
                                     "InitialElevation", "OutletSetting", "OutletHoldAge", "InitialCanopyStorage",
                                     "SnowWaterEquivalent", "ColdContent", "LiquidWater", "ColdContentAti",
                                     "MeltRateAti")
    token = "ab" * 32 + "#1"
    for parameter in ("InitialOutflow", "RoutingState@3600s[2]", f"OutletSetting[{token}_0]", f"OutletHoldAge[{token}_0_1]"):
        assert StateColumn(f"ic__{token}.{parameter}", "initial-condition", "g", token, parameter, "u").slot == \
            f"{token}.{parameter}"
