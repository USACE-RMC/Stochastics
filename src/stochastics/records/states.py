"""Continuous-simulation state records: the daily model states initial conditions are resampled from.

A state record (``stochastics.state-record`` 1.0, written by a model's continuous run or by ``write_state_record``)
holds, for every initial-condition slot of a model, the state a continuous run reached at 00:00 of each day. A model
writes, element by element in basin order (``STATE_PARAMETER_STEMS`` lists the parameters):

- ``ic__{token}.InitialDeficit`` (kind ``initial-condition``): a Deficit+Constant sub-basin's deficit, in or mm;
- ``ic__{token}.InitialDischarge`` (``initial-condition``): a Recession sub-basin's baseflow, cfs or m3/s;
- ``ic__{token}.InitialOutflow`` (``initial-condition``): a routing reach's outflow, cfs or m3/s, followed, for a
  method that restores its routing state, by ``ic__{token}.RoutingState@{seconds}s[{index}]``, one per value of
  the method's state at the run's time step, in the method's units;
- ``pool__{token}`` (kind ``record``, parameter ``InitialElevation``): a reservoir's pool elevation entering the
  step, ft or m, followed, per controlled device, by ``ic__{token}.OutletSetting[{path}]`` (its set point, in the
  device's units) and, for a device with a minimum time between moves, ``ic__{token}.OutletHoldAge[{path}]``
  (hours since it last moved). A device's ``{path}`` is its waterway's content token followed by its outlet index
  within the waterway (``{waterway token}_{index}``, with ``_{index}`` again inside a composite outlet);
- for a sub-basin run by hydrologic response units, one ``ic__{token}.{stem}[{hru-guid}]`` column per unit state
  (``HRU_STATE_STEMS``: the unit's deficit and canopy storage, and its column snow pack's ``SnowWaterEquivalent``,
  ``ColdContent``, ``LiquidWater``, ``ColdContentAti`` and ``MeltRateAti``), ``{hru-guid}`` the unit's identifier in
  the lower-case ``D`` form (``hru_state_parameter``); a lumped sub-basin with a canopy writes
  ``ic__{token}.InitialCanopyStorage``.

``{token}`` is the owner's seed-identity content token ``{sha256 hex64}#{occurrence}``. A column's name is the recipe
column its values travel in (``stochastics.recipe.initial_conditions``), so nothing is renamed. ``NaN`` means "run
the configured value".

The text layout (UTF-8, LF):

    # stochastics.state-record,1.0
    # unit_system,USCustomary
    # interval_hours,24
    # rows,<N>
    # fingerprint,<sha256 hex64>
    # column,<name>,<kind>,<element_id>,<token>,<parameter>,<units>,"<element display name>"   (one per column)
    time,ticks,<name 1>,...
    2001-01-01T00:00:00,631139040000000000,<G17>,...

The fingerprint is the SHA-256 of the UTF-8 bytes ``<format name>/1.0\\n`` (the name the first line declares), the
unit-system name and
``\\n``, each column name and ``\\n`` in column order, then row by row the little-endian int64 ticks followed by each
value's little-endian binary64 bits (``NaN`` as .NET's ``double.NaN``, the bits a ``"NaN"`` cell parses to).
Element identifiers and display names are excluded. ``read_state_record`` refuses a record whose content does not
reproduce its declared fingerprint; ``write_state_record`` writes one (tests and Python producers).
"""

from __future__ import annotations

import hashlib
import io
import os
import struct
import uuid
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np


from stochastics._dotnet import DOTNET_NAN, format_double

__all__ = ["HRU_STATE_STEMS", "STATE_COLUMN_KINDS", "STATE_PARAMETER_STEMS", "STATE_PREFIXES", "STATE_RECORD_FORMAT",
           "STATE_RECORD_VERSION", "StateColumn", "StateRecord", "hru_state_parameter", "read_state_record",
           "write_state_record"]

STATE_RECORD_FORMAT = "stochastics.state-record"
"""The format name of the first line."""

STATE_RECORD_VERSION = "1.0"
"""The format version read and written."""

STATE_COLUMN_KINDS = ("initial-condition", "record")
"""Column kinds: an initial-condition value or a record-read starting pool elevation."""

STATE_PREFIXES = {"initial-condition": "ic__", "record": "pool__"}
"""The recipe column prefix of each kind."""

STATE_PARAMETER_STEMS = ("InitialDeficit", "InitialDischarge", "InitialOutflow", "RoutingState", "InitialElevation",
                         "OutletSetting", "OutletHoldAge", "InitialCanopyStorage", "SnowWaterEquivalent",
                         "ColdContent", "LiquidWater", "ColdContentAti", "MeltRateAti")
"""The state parameters a model records, in its column order within an element;
``RoutingState`` is written ``RoutingState@{seconds}s[{index}]`` and the two outlet stems ``{stem}[{path}]``.
``InitialElevation`` is the parameter of the ``record`` (``pool__``) column, every other one of an
``initial-condition`` (``ic__``) column. A sub-basin run by hydrologic response units writes its per-unit states
``{stem}[{hru-guid}]`` (``HRU_STATE_STEMS``, ``hru_state_parameter``)."""

HRU_STATE_STEMS = ("InitialDeficit", "InitialCanopyStorage", "SnowWaterEquivalent", "ColdContent", "LiquidWater",
                   "ColdContentAti", "MeltRateAti")
"""The per-unit states of a sub-basin run by hydrologic response units, written ``{stem}[{hru-guid}]``: a Deficit and
Constant unit's deficit and its canopy storage (in or mm), and the column snow pack's water equivalent, cold content
and liquid water (in or mm) with, for a temperature-index pack, its cold-content and melt-rate antecedent temperature
indices (deg F or deg C, deg F-day or deg C-day)."""


def hru_state_parameter(stem: str, hru_id: str | uuid.UUID) -> str:
    """Return the parameter of one hydrologic response unit's state, ``{stem}[{hru-guid}]``.

    Parameters
    ----------
    stem : str
        One of ``HRU_STATE_STEMS``.
    hru_id : str or uuid.UUID
        The unit's persistent identifier, in any form ``uuid.UUID`` reads; written in the lower-case ``D`` form
        (``8-4-4-4-12`` hexadecimal digits).

    Returns
    -------
    str
        The parameter, for example ``SnowWaterEquivalent[0f8fad5b-d9cb-469f-a165-70867728950e]``.

    Raises
    ------
    ValueError
        If the stem is not a per-unit state, or the identifier is not a non-empty GUID.

    Examples
    --------
    >>> hru_state_parameter("ColdContent", "0F8FAD5B-D9CB-469F-A165-70867728950E")
    'ColdContent[0f8fad5b-d9cb-469f-a165-70867728950e]'
    """
    if stem not in HRU_STATE_STEMS:
        raise ValueError(f"stem must be one of {HRU_STATE_STEMS}; got {stem!r}.")
    try:
        guid = hru_id if isinstance(hru_id, uuid.UUID) else uuid.UUID(str(hru_id))
    except ValueError:
        raise ValueError(f"hru_id must be a GUID; got {hru_id!r}.") from None
    if guid.int == 0:
        raise ValueError("hru_id must be a non-empty GUID.")
    return f"{stem}[{guid}]"


_TICKS_PER_DAY = 864_000_000_000
_TICKS_TO_UNIX = 621_355_968_000_000_000
_NAN_BITS = struct.unpack("<q", struct.pack("<d", DOTNET_NAN))[0]


@dataclass(frozen=True)
class StateColumn:
    """One column of a state record.

    Parameters
    ----------
    name : str
        The column (and recipe column) name, ``ic__{token}.{Parameter}`` or ``pool__{token}``.
    kind : {"initial-condition", "record"}
        The kind; it must match the name's prefix.
    element_id : str
        The owner element's persistent ``Guid`` (``D`` format).
    token : str
        The owner's seed-identity content token.
    parameter : str
        One of the state parameters (``STATE_PARAMETER_STEMS``, with a routing-state or outlet suffix where it
        takes one); any name without commas, quotes or line breaks is accepted.
    units : str
        The unit label.
    element_name : str
        The owner's display name.

    Raises
    ------
    ValueError
        If the kind is unknown, the name does not start with the kind's prefix, or a field holds a comma or line break.
    """

    name: str
    kind: str
    element_id: str
    token: str
    parameter: str
    units: str
    element_name: str = ""

    def __post_init__(self) -> None:
        """Check the fields."""
        if self.kind not in STATE_COLUMN_KINDS:
            raise ValueError(f"kind must be one of {STATE_COLUMN_KINDS}; got {self.kind!r}.")
        prefix = STATE_PREFIXES[self.kind]
        if not isinstance(self.name, str) or not self.name.startswith(prefix) or len(self.name) == len(prefix):
            raise ValueError(f"A {self.kind} column is named {prefix}<slot>; got {self.name!r}.")
        for field in ("name", "element_id", "token", "parameter", "units"):
            value = getattr(self, field)
            if not isinstance(value, str) or any(ch in value for ch in ",\n\r\""):
                raise ValueError(f"{field} must be a string without commas, quotes or line breaks; got {value!r}.")
        if not isinstance(self.element_name, str) or any(ch in self.element_name for ch in "\n\r"):
            raise ValueError("element_name must be a string without line breaks.")

    @property
    def slot(self) -> str:
        """The random-slot name: the column name without its prefix."""
        return self.name[len(STATE_PREFIXES[self.kind]):]


class StateRecord:
    """Model states at 00:00 of each day, one series per column.

    Parameters
    ----------
    unit_system : {"USCustomary", "Metric"}
        The model's unit system.
    columns : sequence of StateColumn
        The columns, in order; names unique.
    ticks : array_like of int
        .NET ticks of every row, each at 00:00, strictly increasing.
    values : Mapping of str to array_like of float
        One series per column name, one value per row; ``NaN`` means the configured value.
    format_name : str, default STATE_RECORD_FORMAT
        The format name the record declares and its fingerprint covers.

    Raises
    ------
    ValueError
        If the unit system is unknown, a name repeats, the ticks are not strictly increasing midnights, or a series
        has the wrong length.
    """

    def __init__(self, unit_system: str, columns: Sequence[StateColumn], ticks: object,
                 values: Mapping[str, object], format_name: str = STATE_RECORD_FORMAT) -> None:
        if format_name != STATE_RECORD_FORMAT:
            raise ValueError(f"format_name must name the {STATE_RECORD_FORMAT} format; got {format_name!r}.")
        self._format = format_name
        if unit_system not in ("USCustomary", "Metric"):
            raise ValueError(f"unit_system must be 'USCustomary' or 'Metric'; got {unit_system!r}.")
        columns = tuple(columns)
        names = [column.name for column in columns]
        if not columns or len(set(names)) != len(names) or set(names) != set(values):
            raise ValueError("values must hold exactly one series per column, column names unique.")
        stamps = np.asarray(ticks, dtype=np.int64)
        if stamps.ndim != 1 or stamps.size == 0 or np.any(stamps % _TICKS_PER_DAY) or np.any(np.diff(stamps) <= 0):
            raise ValueError("ticks must be strictly increasing .NET ticks at 00:00.")
        series = {}
        for name in names:
            array = np.array(values[name], dtype=np.float64)
            if array.shape != stamps.shape:
                raise ValueError(f"values[{name!r}] must hold one value per row.")
            array.setflags(write=False)
            series[name] = array
        stamps.setflags(write=False)
        self._unit_system, self._columns, self._ticks, self._values = unit_system, columns, stamps, series
        self._fingerprint = self._compute_fingerprint()

    @property
    def format_name(self) -> str:
        """The format name the record declares, which its fingerprint covers.

        A record read from a file is written back under the same name.
        """
        return self._format

    def _compute_fingerprint(self) -> str:
        """Return the §5.3 fingerprint."""
        digest = hashlib.sha256(f"{self._format}/{STATE_RECORD_VERSION}\n{self._unit_system}\n".encode())
        for column in self._columns:
            digest.update((column.name + "\n").encode("utf-8"))
        bits = np.empty((self._ticks.size, len(self._columns) + 1), dtype="<i8")
        bits[:, 0] = self._ticks
        for index, column in enumerate(self._columns):
            values = self._values[column.name]
            column_bits = values.astype("<f8").view("<i8").copy()
            column_bits[np.isnan(values)] = _NAN_BITS
            bits[:, index + 1] = column_bits
        digest.update(bits.tobytes())
        return digest.hexdigest()

    @property
    def unit_system(self) -> str:
        """The model's unit system."""
        return self._unit_system

    @property
    def columns(self) -> tuple[StateColumn, ...]:
        """The columns, in order."""
        return self._columns

    @property
    def calendar_ticks(self) -> np.ndarray:
        """The rows' ticks at 00:00."""
        return self._ticks

    @property
    def fingerprint(self) -> str:
        """The record's fingerprint ."""
        return self._fingerprint

    @property
    def record_id(self) -> str:
        """The record's identity in a recipe: ``state-record:`` and the first twelve fingerprint characters."""
        return f"state-record:{self._fingerprint[:12]}"

    def values(self, name: str) -> np.ndarray:
        """Return one column's read-only values.

        Parameters
        ----------
        name : str
            The column name.

        Returns
        -------
        numpy.ndarray
            One value per row (``NaN`` = configured value).
        """
        return self._values[name]

    def complete_days(self) -> np.ndarray:
        """Return the rows an event may resample: finite in every column that holds any finite value.

        Returns
        -------
        numpy.ndarray
            A boolean mask over the rows. A column that is ``NaN`` throughout (a state the run never had) does not
            exclude a row; its recipe values are ``NaN``, the configured value.
        """
        mask = np.ones(self._ticks.size, dtype=bool)
        for array in self._values.values():
            finite = np.isfinite(array)
            if finite.any():
                mask &= finite
        return mask

    def __repr__(self) -> str:
        return (f"StateRecord(rows={self._ticks.size}, columns={len(self._columns)}, unit_system={self._unit_system}, "
                f"fingerprint={self._fingerprint[:12]}...)")


def _split(line: str) -> list[str]:
    """Split one CSV metadata line, honouring double-quoted fields with doubled quotes."""
    fields, field, quoted, index = [], [], False, 0
    while index < len(line):
        ch = line[index]
        if quoted:
            if ch == '"' and index + 1 < len(line) and line[index + 1] == '"':
                field.append('"')
                index += 1
            elif ch == '"':
                quoted = False
            else:
                field.append(ch)
        elif ch == '"':
            quoted = True
        elif ch == ",":
            fields.append("".join(field))
            field = []
        else:
            field.append(ch)
        index += 1
    if quoted:
        raise ValueError(f"Unclosed quoted field in {line!r}.")
    fields.append("".join(field))
    return fields


def _iso(ticks: int) -> str:
    """Return ``yyyy-MM-ddTHH:mm:ss`` of .NET ticks."""
    seconds = (int(ticks) - _TICKS_TO_UNIX) // 10_000_000
    return str(np.datetime64(seconds, "s"))


def read_state_record(path: str | os.PathLike[str]) -> StateRecord:
    """Read a ``stochastics.state-record`` 1.0 file and check its fingerprint.

    Parameters
    ----------
    path : str or os.PathLike
        The CSV file.

    Returns
    -------
    StateRecord
        The record.

    Raises
    ------
    ValueError
        If the first line names another format or version, a metadata line is malformed, the header does not match
        the columns, a row is malformed, the row count differs from the declared one, or the values do not reproduce
        the declared fingerprint.
    OSError
        If the file cannot be read.
    """
    text = Path(path).read_bytes().decode("utf-8")
    lines = text.split("\n")
    if lines and lines[-1] == "":
        lines.pop()
    declared = lines[0][2:].split(",") if lines and lines[0].startswith("# ") else []
    if (len(declared) != 2 or declared[0] != STATE_RECORD_FORMAT
            or declared[1] != STATE_RECORD_VERSION):
        raise ValueError(f"{path} is not a {STATE_RECORD_FORMAT} {STATE_RECORD_VERSION} record.")
    unit_system, fingerprint, rows, columns = None, None, -1, []
    index = 1
    while index < len(lines) and lines[index].startswith("# "):
        fields = _split(lines[index][2:])
        key = fields[0]
        if key == "unit_system" and len(fields) == 2:
            unit_system = fields[1]
        elif key == "interval_hours" and fields == ["interval_hours", "24"]:
            pass
        elif key == "rows" and len(fields) == 2 and fields[1].isdigit():
            rows = int(fields[1])
        elif key == "fingerprint" and len(fields) == 2:
            fingerprint = fields[1]
        elif key == "column" and len(fields) == 8:
            columns.append(StateColumn(fields[1], fields[2], fields[3], fields[4], fields[5], fields[6], fields[7]))
        else:
            raise ValueError(f"Malformed state record metadata line {lines[index]!r}.")
        index += 1
    if unit_system is None or fingerprint is None or rows < 0 or index >= len(lines):
        raise ValueError(f"{path} lacks its unit system, row count, fingerprint or header.")
    if lines[index] != "time,ticks" + "".join("," + column.name for column in columns):
        raise ValueError(f"The header of {path} does not match its column metadata.")
    body = lines[index + 1:]
    if len(body) != rows:
        raise ValueError(f"{path} declares {rows} rows and holds {len(body)}.")
    ticks = np.empty(rows, dtype=np.int64)
    matrix = np.empty((len(columns), rows))
    for row, line in enumerate(body):
        fields = line.split(",")
        if len(fields) != len(columns) + 2:
            raise ValueError(f"Malformed state record row {row}.")
        ticks[row] = int(fields[1])
        for column in range(len(columns)):
            matrix[column, row] = float(fields[column + 2])
    record = StateRecord(unit_system, columns, ticks, {column.name: matrix[k] for k, column in enumerate(columns)},
                         format_name=declared[0])
    if record.fingerprint != fingerprint:
        raise ValueError(f"The values of {path} do not match its declared fingerprint.")
    return record


def write_state_record(path: str | os.PathLike[str], record: StateRecord) -> Path:
    """Write a record in the ``stochastics.state-record`` 1.0 layout.

    Parameters
    ----------
    path : str or os.PathLike
        The CSV file to write.
    record : StateRecord
        The record.

    Returns
    -------
    pathlib.Path
        The path written.
    """
    out = io.StringIO()
    out.write(f"# {record.format_name},{STATE_RECORD_VERSION}\n# unit_system,{record.unit_system}\n"
              f"# interval_hours,24\n# rows,{record.calendar_ticks.size}\n# fingerprint,{record.fingerprint}\n")
    for column in record.columns:
        name = '"' + column.element_name.replace('"', '""') + '"'
        out.write(f"# column,{column.name},{column.kind},{column.element_id},{column.token},{column.parameter},"
                  f"{column.units},{name}\n")
    out.write("time,ticks" + "".join("," + column.name for column in record.columns) + "\n")
    series = [record.values(column.name) for column in record.columns]
    for row, tick in enumerate(record.calendar_ticks.tolist()):
        out.write(_iso(tick) + "," + str(tick) + "".join("," + format_double(float(values[row])) for values in series) + "\n")
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(out.getvalue().encode("utf-8"))
    return target
