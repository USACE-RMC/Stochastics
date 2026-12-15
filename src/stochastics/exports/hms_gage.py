"""The HEC-HMS time-series gage file (``.gage``): flow and precipitation gages over HEC-DSS records.

``write_gage_file`` writes the gage file of an HEC-HMS 4.13 project in the layout HEC-HMS 4.13 writes itself
(the gage files of the routing verification project and of the Trinity River above Dallas model): a
``Gage Manager`` block with the manager name repeated on an indented second line, ``Version`` and
``Filepath Separator``, then one block per ``GageRecord`` with the gage name repeated, ``Gage Type``, an optional
``Description``, the modified date and time, ``Reference Height Units`` and ``Reference Height``, the data source
(``Data Source Type``, ``Filename``, ``Pathname``) and one ``Variant`` holding the time windows of the record.
Blocks end with ``End: `` (a trailing space) and are joined by one blank line, lines end in CRLF and the file has
no line break after its last block.

A flow gage names the DSS record a source element reads with the gage flow method (``Flow Method: GAGE_FLOW``
and ``Flow Gage: <name>`` in the basin model, which the caller's project holds): for example the series
``stochastics.exports.dss.write_flow_series`` writes, whose time window ``flow_series_window`` gives. A
precipitation gage names a series of ``write_gage_series``. Records in an exported file are ``External DSS``
sources; ``Manual Entry`` is how HEC-HMS records values entered in its own project file.

The module is formatting code: it samples nothing and never reads the clock; the modified time is the caller's.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from datetime import datetime

from stochastics.exports.hms_grid import hms_date_text, hms_time_text, java_double_text

__all__ = ["DATA_SOURCE_TYPES", "GAGE_TYPES", "GageRecord", "gage_time_text", "write_gage_file"]

GAGE_TYPES = ("Flow", "Precipitation")
"""The gage types ``write_gage_file`` writes: the two whose HEC-HMS 4.13 layout the reference files show."""

DATA_SOURCE_TYPES = ("External DSS", "Manual Entry", "Modifiable DSS")
"""The HEC-HMS data source types of a gage held in HEC-DSS."""

_INDENT = "     "
_VARIANT_INDENT = "       "


def _require_line(value: object, name: str) -> str:
    """Refuse a non-string, an empty string or one holding a line break."""
    if not isinstance(value, str):
        raise TypeError(f"{name} must be a string; got {type(value).__name__}.")
    if not value or "\n" in value or "\r" in value:
        raise ValueError(f"{name} must be a non-empty single line; got {value!r}.")
    return value


def _require_datetime(value: object, name: str) -> datetime:
    """Refuse anything but a naive ``datetime``."""
    if not isinstance(value, datetime):
        raise TypeError(f"{name} must be a datetime.datetime; got {type(value).__name__}.")
    if value.tzinfo is not None:
        raise ValueError(f"{name} must be a naive time; got {value!r}.")
    return value


def gage_time_text(value: datetime) -> str:
    """Format a time window bound the way HEC-HMS gage variants write it: ``d MMMM yyyy, HH:mm``.

    Midnight is written ``00:00`` of its own day (a control specification writes ``24:00`` of the day before).

    Parameters
    ----------
    value : datetime.datetime
        The time, a whole minute.

    Returns
    -------
    str
        The text, for example ``1 January 2000, 00:00``.

    Raises
    ------
    TypeError
        If ``value`` is not a ``datetime``.
    ValueError
        If ``value`` carries a time zone, seconds or microseconds.

    Examples
    --------
    >>> gage_time_text(datetime(2000, 1, 20))
    '20 January 2000, 00:00'
    """
    _require_datetime(value, "value")
    if value.second or value.microsecond:
        raise ValueError(f"a gage time must be a whole minute; got {value!r}.")
    return f"{hms_date_text(value)}, {hms_time_text(value, seconds=False)}"


@dataclass(frozen=True)
class GageRecord:
    """One gage of an HEC-HMS gage file: a DSS series HEC-HMS reads as a flow or precipitation gage.

    Parameters
    ----------
    name : str
        The gage name, which a source element's ``Flow Gage`` (or a meteorologic model) names.
    gage_type : {"Flow", "Precipitation"}
        The gage type.
    dss_file_name : str
        The DSS file, relative to the HEC-HMS project, with the project's file-path separator
        (``data\\Observed.dss``).
    dss_pathname : str
        The record's pathname, the D part empty (``//Inflow/FLOW//1HOUR/EVENT 7/``).
    windows : sequence of (datetime.datetime, datetime.datetime)
        The time windows of the gage's variant, each a start and an end not before it; at least one.
    last_modified : datetime.datetime, optional
        This gage's modified date and time; the file's when omitted.
    data_source_type : str, default "External DSS"
        One of ``DATA_SOURCE_TYPES``.
    description : str, optional
        The ``Description`` line, written after the gage type when given.
    variant_name : str, default "Variant-1"
        The variant's name.
    reference_height_units : str, default "Feet"
        The ``Reference Height Units`` HEC-HMS writes for every gage.
    reference_height : float, default 32.808
        The ``Reference Height`` (10 metres in feet, HEC-HMS's default), written as Java's
        ``Double.toString`` text.

    Raises
    ------
    TypeError
        If a field has the wrong type.
    ValueError
        If the gage type or data source type is unknown, a text field is empty or holds a line break, or a
        window is empty or ends before it starts.
    """

    name: str
    gage_type: str
    dss_file_name: str
    dss_pathname: str
    windows: Sequence[tuple[datetime, datetime]]
    last_modified: datetime | None = None
    data_source_type: str = "External DSS"
    description: str | None = None
    variant_name: str = "Variant-1"
    reference_height_units: str = "Feet"
    reference_height: float = 32.808

    def __post_init__(self) -> None:
        """Check the fields and freeze the windows as a tuple."""
        for field_name in ("name", "gage_type", "dss_file_name", "dss_pathname", "data_source_type",
                           "variant_name", "reference_height_units"):
            _require_line(getattr(self, field_name), field_name)
        if self.gage_type not in GAGE_TYPES:
            raise ValueError(f"gage_type must be one of {GAGE_TYPES}; got {self.gage_type!r}.")
        if self.data_source_type not in DATA_SOURCE_TYPES:
            raise ValueError(f"data_source_type must be one of {DATA_SOURCE_TYPES}; got {self.data_source_type!r}.")
        if self.description is not None:
            _require_line(self.description, "description")
        if self.last_modified is not None:
            _require_datetime(self.last_modified, "last_modified")
        windows = tuple(tuple(window) for window in self.windows)
        if not windows:
            raise ValueError("windows must hold at least one (start, end) window.")
        for index, window in enumerate(windows):
            if len(window) != 2:
                raise ValueError(f"windows[{index}] must be a (start, end) pair; got {window!r}.")
            start = _require_datetime(window[0], f"windows[{index}] start")
            end = _require_datetime(window[1], f"windows[{index}] end")
            if end < start:
                raise ValueError(f"windows[{index}] ends ({end}) before it starts ({start}).")
            gage_time_text(start)
            gage_time_text(end)
        object.__setattr__(self, "windows", windows)
        java_double_text(self.reference_height)


def write_gage_file(records: Iterable[GageRecord], *, manager_name: str, modified: datetime,
                    filepath_separator: str = "\\", version: str = "4.13", line_ending: str = "\r\n") -> str:
    """Write an HEC-HMS gage file for the given gages, in the order given, in the HEC-HMS 4.13 layout.

    Parameters
    ----------
    records : iterable of GageRecord
        The gages, in file order.
    manager_name : str
        The gage manager name (HEC-HMS writes the project name).
    modified : datetime.datetime
        The modified date and time written on every gage that carries none of its own; supplied by the caller so
        the file is deterministic.
    filepath_separator : str, default "\\\\"
        The ``Filepath Separator`` value (HEC-HMS on Windows writes a backslash).
    version : str, default "4.13"
        The ``Version`` value.
    line_ending : {"\\r\\n", "\\n"}, default "\\r\\n"
        The line ending; HEC-HMS writes CRLF.

    Returns
    -------
    str
        The file text, without a line break after the last block (write it with ``newline=""`` so the line
        endings stay as given).

    Raises
    ------
    TypeError
        If a record is not a ``GageRecord`` or ``modified`` is not a ``datetime``.
    ValueError
        If the line ending is unknown, a name holds a line break, or two gages of one type share a name.

    Examples
    --------
    >>> record = GageRecord(name="Inflow", gage_type="Flow", dss_file_name="inflow.dss",
    ...                     dss_pathname="//Inflow/FLOW//1HOUR/EVENT 1/",
    ...                     windows=[(datetime(2000, 1, 1), datetime(2000, 1, 2))])
    >>> lines = write_gage_file([record], manager_name="Study", modified=datetime(2026, 1, 1, 8)).splitlines()
    >>> lines[4:9]
    ['End: ', '', 'Gage: Inflow', '     Gage: Inflow', '     Gage Type: Flow']
    >>> lines[-3:]
    ['       End Time: 2 January 2000, 00:00', '     End Variant: Variant-1', 'End: ']
    """
    _require_datetime(modified, "modified")
    _require_line(manager_name, "manager_name")
    _require_line(filepath_separator, "filepath_separator")
    _require_line(version, "version")
    if line_ending not in ("\n", "\r\n"):
        raise ValueError(f"line_ending must be '\\n' or '\\r\\n'; got {line_ending!r}.")
    items = list(records)
    seen: set[tuple[str, str]] = set()
    for item in items:
        if not isinstance(item, GageRecord):
            raise TypeError(f"records must hold GageRecord values; got {type(item).__name__}.")
        key = (item.gage_type, item.name)
        if key in seen:
            raise ValueError(f"two {item.gage_type} gages are named {item.name!r}.")
        seen.add(key)
    blocks = [[f"Gage Manager: {manager_name}", f"{_INDENT}Gage Manager: {manager_name}",
               f"{_INDENT}Version: {version}", f"{_INDENT}Filepath Separator: {filepath_separator}", "End: "]]
    for record in items:
        stamp = record.last_modified or modified
        block = [f"Gage: {record.name}", f"{_INDENT}Gage: {record.name}", f"{_INDENT}Gage Type: {record.gage_type}"]
        if record.description is not None:
            block.append(f"{_INDENT}Description: {record.description}")
        block += [f"{_INDENT}Last Modified Date: {hms_date_text(stamp)}",
                  f"{_INDENT}Last Modified Time: {hms_time_text(stamp)}",
                  f"{_INDENT}Reference Height Units: {record.reference_height_units}",
                  f"{_INDENT}Reference Height: {java_double_text(record.reference_height)}",
                  f"{_INDENT}Data Source Type: {record.data_source_type}",
                  f"{_INDENT}Filename: {record.dss_file_name}",
                  f"{_INDENT}Pathname: {record.dss_pathname}",
                  f"{_INDENT}Variant: {record.variant_name}"]
        for start, end in record.windows:
            block += [f"{_VARIANT_INDENT}Start Time: {gage_time_text(start)}",
                      f"{_VARIANT_INDENT}End Time: {gage_time_text(end)}"]
        block += [f"{_INDENT}End Variant: {record.variant_name}", "End: "]
        blocks.append(block)
    return (line_ending + line_ending).join(line_ending.join(block) for block in blocks)
