"""Committed report tables: UTF-8 CSV files with ``#`` provenance lines, read with no model run and no network."""

from __future__ import annotations

import csv
import io
import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

__all__ = ["Table", "header_value", "num", "read_table"]


@dataclass
class Table:
    """One committed CSV table.

    Parameters
    ----------
    name : str
        The file's name.
    header : list of str, optional
        The ``#`` provenance lines, without the mark.
    rows : list of dict, optional
        The rows, each a column name to its text.
    present : bool, optional
        False for a table whose file does not exist. Default True.
    """

    name: str
    header: list[str] = field(default_factory=list)
    rows: list[dict[str, str]] = field(default_factory=list)
    present: bool = True


class TableWriter:
    """Collect a table's rows and write them with ``#`` provenance lines (UTF-8, LF, a comma or quote quoted)."""

    def __init__(self, name: str, columns: Sequence[str], header: Sequence[str]) -> None:
        self.name, self.columns, self.header, self.rows = name, list(columns), list(header), []

    def add(self, **values: object) -> None:
        """Append one row; a column not given stays empty."""
        unknown = set(values) - set(self.columns)
        if unknown:
            raise KeyError(f"Unknown columns {sorted(unknown)} for {self.name}.")
        row = [str(values.get(c, "")) for c in self.columns]
        if any("\n" in cell for cell in row):
            raise ValueError(f"A cell of {self.name} holds a newline: {row}")
        self.rows.append(row)

    def text(self) -> str:
        """Return the file's text."""
        buffer = io.StringIO()
        for line in self.header:
            buffer.write(f"# {line}\n")
        writer = csv.writer(buffer, lineterminator="\n")
        writer.writerow(self.columns)
        writer.writerows(self.rows)
        return buffer.getvalue()

    def write(self, directory: Path) -> Path:
        """Write the file and return its path."""
        path = Path(directory) / self.name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(self.text().encode("utf-8"))
        return path


def cell(value: float | None) -> str:
    """Format a number for a table: shortest round-trip text, empty for a missing or non-finite value."""
    if value is None:
        return ""
    value = float(value)
    if not math.isfinite(value):
        return ""
    return repr(int(value)) if value.is_integer() and abs(value) < 1e15 else repr(value)


def read_table(path: Path) -> Table:
    """Read a committed table.

    Parameters
    ----------
    path : pathlib.Path
        The CSV file.

    Returns
    -------
    Table
        The table; a missing file gives an empty table marked absent.

    Raises
    ------
    ValueError
        If the file is not UTF-8.
    """
    if not path.exists():
        return Table(path.name, present=False)
    try:
        text = path.read_bytes().decode("utf-8")
    except UnicodeDecodeError as error:
        raise ValueError(f"The table '{path}' is not UTF-8: {error}.") from error
    header = []
    body = []
    for line in text.splitlines():
        if line.startswith("#"):
            header.append(line[1:].strip())
        elif line.strip():
            body.append(line)
    rows = list(csv.DictReader(io.StringIO("\n".join(body)))) if body else []
    return Table(path.name, header, rows)


def num(text: str | None) -> float:
    """Parse a table cell.

    Parameters
    ----------
    text : str or None
        The cell.

    Returns
    -------
    float
        The value; NaN for an empty, missing or unreadable cell.
    """
    if text is None or text.strip() == "":
        return math.nan
    try:
        return float(text)
    except ValueError:
        return math.nan


def header_value(table: Table, key: str) -> str:
    """Return the text of a ``# key: text`` provenance line.

    Parameters
    ----------
    table : Table
        The table.
    key : str
        The line's key.

    Returns
    -------
    str
        The text after the key, or an empty string when no line has it.
    """
    for line in table.header:
        if line.startswith(key + ":"):
            return line[len(key) + 1:].strip()
    return ""
