"""Records from delimited text: long or wide CSV tables with explicit units, step and time basis.

A model-held or hand-assembled series enters a chain through ``read_csv_record``. Nothing is
inferred that could silently change a value: the step, the unit label of every series and the
calendar basis are arguments, and the timestamps must fall on that step's regular grid.

- **Wide form**: one time column and one column per series (``date,flow,stage``).
- **Long form**: one time column, one series-name column and one value column
  (``date,series,value``), one row per series and step.

Timestamps are ISO 8601 (``2000-01-01`` or ``2000-01-01T06:00``). A timestamp with a UTC offset is
converted to UTC and requires ``time_basis="utc"``; naive timestamps are taken as given. Each
timestamp is the start of its step's interval. Empty cells and the ``missing`` tokens are gaps, as
are steps absent from the table; a series' gaps are its own (validity is per series). Numbers are
parsed with Python's locale-independent ``float``.
"""

from __future__ import annotations

import csv
import io
import os
from collections.abc import Mapping, Sequence
from datetime import datetime
from pathlib import Path

import numpy as np

from stochastics.records._common import datetime_ticks, grid, read_text, to_utc_naive
from stochastics.records.series import TIME_BASES, RecordSeries, _step_ticks

__all__ = ["read_csv_record"]

_MISSING = ("", "NA", "NaN", "nan", "null", "-9999")


def _ticks(text: str, time_basis: str, label: str) -> int:
    """Return the ticks of one ISO 8601 timestamp under the basis rule."""
    try:
        moment = datetime.fromisoformat(text.strip())
    except ValueError:
        raise ValueError(f"{label}: {text!r} is not an ISO 8601 timestamp.") from None
    if moment.tzinfo is not None:
        if time_basis != "utc":
            raise ValueError(f"{label}: a timestamp with a UTC offset needs time_basis='utc'.")
        moment = to_utc_naive(moment)
    return datetime_ticks(moment)


def _number(text: str, missing: frozenset[str], label: str) -> float:
    """Return a cell's number, NaN for a missing token."""
    cell = text.strip()
    if cell in missing:
        return float("nan")
    try:
        return float(cell)
    except ValueError:
        raise ValueError(f"{label}: {text!r} is not a number.") from None


def read_csv_record(path: str | os.PathLike[str], *, step_hours: float, units: Mapping[str, str],
                    time_basis: str, form: str = "wide", time_column: str = "date",
                    series_column: str = "series", value_column: str = "value",
                    series: Sequence[str] | None = None, missing: Sequence[str] = _MISSING,
                    delimiter: str = ",", record_id: str = "",
                    default_features: Sequence[str] | None = None) -> RecordSeries:
    """Read a long or wide CSV table into a record on its regular calendar.

    Parameters
    ----------
    path : path-like
        The table (UTF-8, a header row first).
    step_hours : float
        The record step in hours; every timestamp lies on its grid from the first timestamp.
    units : Mapping of str to str
        The unit label of every series read (for example ``{"flow": "cfs"}``); required.
    time_basis : {"utc", "local"}
        The calendar basis of the timestamps.
    form : {"wide", "long"}, default "wide"
        The table layout.
    time_column : str, default "date"
        The timestamp column.
    series_column, value_column : str, default "series", "value"
        The long form's name and value columns.
    series : sequence of str, optional
        The series to read; every series named in ``units`` by default.
    missing : sequence of str, default ("", "NA", "NaN", "nan", "null", "-9999")
        Cell texts read as gaps.
    delimiter : str, default ","
        The field delimiter.
    record_id : str, default ""
        The record identity; the file name when empty.
    default_features : sequence of str, optional
        The default kNN features; every series read by default.

    Returns
    -------
    RecordSeries
        One one-dimensional series per name, from the first to the last timestamp.

    Raises
    ------
    ValueError
        If a column is missing, a timestamp is off the grid or repeated, a cell is not a number, a
        series has no unit, or an argument is invalid.
    """
    path = Path(path)
    if time_basis not in TIME_BASES:
        raise ValueError(f"time_basis must be one of {TIME_BASES}; got {time_basis!r}.")
    if form not in ("wide", "long"):
        raise ValueError(f"form must be 'wide' or 'long'; got {form!r}.")
    step, step_ticks = _step_ticks(step_hours)
    names = tuple(units) if series is None else tuple(series)
    if not names:
        raise ValueError("units must name at least one series.")
    absent = [name for name in names if name not in units]
    if absent:
        raise ValueError(f"units must give a label for every series read; missing {absent}.")
    tokens = frozenset(missing)
    reader = csv.reader(io.StringIO(read_text(path)), delimiter=delimiter)
    try:
        header = [cell.strip() for cell in next(reader)]
    except StopIteration:
        raise ValueError(f"{path.name} is empty.") from None
    if time_column not in header:
        raise ValueError(f"{path.name} has no {time_column!r} column.")
    when = header.index(time_column)
    observations: dict[str, dict[int, float]] = {name: {} for name in names}
    if form == "wide":
        missing_columns = [name for name in names if name not in header]
        if missing_columns:
            raise ValueError(f"{path.name} has no columns {missing_columns}.")
        columns = {name: header.index(name) for name in names}
        for number, row in enumerate(reader, start=2):
            if not any(cell.strip() for cell in row):
                continue
            label = f"{path.name} row {number}"
            tick = _ticks(row[when], time_basis, label)
            for name, column in columns.items():
                if tick in observations[name]:
                    raise ValueError(f"{label}: timestamp {row[when]!r} repeats.")
                observations[name][tick] = _number(row[column] if column < len(row) else "", tokens, label)
    else:
        for column in (series_column, value_column):
            if column not in header:
                raise ValueError(f"{path.name} has no {column!r} column.")
        name_column, number_column = header.index(series_column), header.index(value_column)
        for number, row in enumerate(reader, start=2):
            if not any(cell.strip() for cell in row):
                continue
            label = f"{path.name} row {number}"
            name = row[name_column].strip()
            if name not in observations:
                continue
            tick = _ticks(row[when], time_basis, label)
            if tick in observations[name]:
                raise ValueError(f"{label}: series {name!r} repeats timestamp {row[when]!r}.")
            observations[name][tick] = _number(row[number_column], tokens, label)
    empty = [name for name in names if not observations[name]]
    if empty:
        raise ValueError(f"{path.name} holds no rows for series {empty}.")
    all_ticks = np.array(sorted({tick for rows in observations.values() for tick in rows}), dtype=np.int64)
    calendar, _ = grid(all_ticks, step_ticks, path.name)
    values = {}
    for name in names:
        ticks = np.fromiter(observations[name].keys(), dtype=np.int64)
        data = np.full(calendar.size, np.nan)
        data[(ticks - calendar[0]) // step_ticks] = np.fromiter(observations[name].values(), dtype=np.float64)
        values[name] = data
    features = names if default_features is None else tuple(default_features)
    return RecordSeries(calendar, step, values, {name: units[name] for name in names}, time_basis=time_basis,
                        record_id=record_id or path.name, default_features=features, sources={"file": path.name})
