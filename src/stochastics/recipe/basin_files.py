"""The index of dated HEC-HMS basin files, and each storm-transposition event's basin file.

A HEC-HMS model run through hms-runner holds one basin model (and control specification) per antecedent date and base
basin model. The storms table names the one each event runs, in its ``basin_path`` column. A basin file is a base
basin model (a parameter set: its transform and loss parameters) hot-started at one date. Its initial deficits,
canopy storages, baseflows, reach outflows and reservoir elevations are one period-of-record run's values at that
date, shared by every parameter set: in the Duwamish model the six sets carry identical hot-start values at each
date. Snow states are not in the basin file; they come from dated grids named in the grid file. This module
indexes such files by **(date, base)**, chooses each event's file, records it as the event column ``basin_file``
with the input ``basin_index_sha256``, and refuses what it cannot map.

- **The date** is not drawn here. By default it is the event's ``resampled_date``, the starting-state date that
  ``stochastics.recipe.initial_conditions.add_initial_conditions`` draws over a date-only state record of the index's
  dates (``BasinFileIndex.dates``). This keeps the basin state coherent with every other starting-state slot, with
  no second draw of the same date. An index built for given storms (the Duwamish model's pairs) is read at the
  catalog storm's own date instead (``date_source="storm-date"``).
- **The base** is the event's parameter set when the recipe carries parameter sets
  (``stochastics.recipe.parameter_sets.add_parameter_sets``: one member of a small ensemble of calibrated
  transform and loss parameters per event, model-agnostic, so every model applies the same set to the
  same event). Otherwise it is a base the caller names, or the index's only base. This module maps
  (date, set) to a basin file and makes no draw.

Two layouts are read:

- **basin-record-gen-plugin** (``b72a54e``, ``actions/hot_start_basin_file.py`` and ``control_spec_generator.py``)
  writes ``data/basinmodels/<YYYY-MM-DD>_<base>.basin``, described ``POR Date - %d%b%Y |Basin - <base>``. Its control
  specification, ``data/controlspecs/<YYYY-MM-DD>.control``, is one per date, shared by every base.
- **The Duwamish model's numbered pairs** (``basinmodels/2024-08-05/<n>.basin`` and ``<n>.control``: 434 storms x 6
  calibrated base models) are described ``Storm - <ddMMMyyyy> |Basin - <base>``: the date is the storm's.

hms-runner 6ebfd39 fetches ``<basin-prefix>/<basin_path>.basin`` and the control
``<control-prefix>/<first "_" field of the basin file name>.control``. So ``<YYYY-MM-DD>_<base>`` reads the date's
control file, and a numbered pair ``basinmodels/2024-08-05/3`` reads ``3.control``.
"""

from __future__ import annotations

import csv
import hashlib
import io
import operator
import os
import re
from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np

from stochastics.identity import datetime_from_ticks
from stochastics.recipe.model import Recipe

__all__ = [
    "BASIN_DATE_SOURCES",
    "BASIN_INDEX_COLUMNS",
    "BasinFile",
    "BasinFileIndex",
    "add_basin_files",
    "basin_paths",
    "read_basin_index",
    "read_basin_index_csv",
    "write_basin_index_csv",
]

BASIN_DATE_SOURCES = ("resampled-date", "storm-date")
"""Where an event's basin-file date comes from: its drawn starting-state date, or its catalog storm's date."""

BASIN_INDEX_COLUMNS = ("date", "base", "basin_path", "control_path", "base_order")
"""The columns of the index file ``write_basin_index_csv`` writes, in order."""

_MONTHS = {name: number for number, name in enumerate(
    ("JAN", "FEB", "MAR", "APR", "MAY", "JUN", "JUL", "AUG", "SEP", "OCT", "NOV", "DEC"), start=1)}
_DESCRIBED = re.compile(r"(?:POR Date|Storm) - (\d{2})([A-Za-z]{3})(\d{4})\s*\|\s*Basin - (.+?)\s*$")
_DATED_NAME = re.compile(r"^(\d{4})-(\d{2})-(\d{2})_(.+)$")


@dataclass(frozen=True)
class BasinFile:
    """One basin model of the index: a base basin model hot-started at one date.

    Parameters
    ----------
    date : datetime.date
        The antecedent date the file's initial conditions hold.
    base : str
        The base basin model (a calibration of the watershed).
    basin_path : str
        The basin model, relative to the index root, ``/``-separated and without ``.basin``. This is the storms
        table's ``basin_path``.
    control_path : str or None
        Its control specification, relative to the index root, when one was found.

    Raises
    ------
    ValueError
        If a text field is empty, holds a comma, a backslash or a line break, or the date is not a date.
    """

    date: date
    base: str
    basin_path: str
    control_path: str | None = None

    def __post_init__(self) -> None:
        """Check the fields."""
        if not isinstance(self.date, date) or isinstance(self.date, datetime):
            raise ValueError(f"date must be a datetime.date; got {self.date!r}.")
        for name in ("base", "basin_path", "control_path"):
            value = getattr(self, name)
            if value is None and name == "control_path":
                continue
            if not isinstance(value, str) or not value or any(ch in value for ch in ",\r\n\\"):
                raise ValueError(f"{name} must be a non-empty '/'-separated text without commas or line breaks; "
                                 f"got {value!r}.")


@dataclass(frozen=True)
class BasinFileIndex:
    """The basin files of a HEC-HMS model, each keyed by its date and base basin model.

    Parameters
    ----------
    files : sequence of BasinFile
        The files, stored sorted by date, base and path.
    base_order : sequence of str, optional
        The bases in their staged order (the parameter sets' order, index 0 first), when the source gives one:
        exactly the index's bases. ``add_parameter_sets`` takes its labels from it. Files alone give no order.

    Raises
    ------
    ValueError
        If the index is empty or holds two files for one date and base (a choice between them would need a draw of
        its own, which this index does not make), or ``base_order`` is not exactly its bases.
    """

    files: tuple[BasinFile, ...]
    base_order: tuple[str, ...] | None = None
    _keys: dict[tuple[date, str], int] = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        """Sort the files and check the keys."""
        files = tuple(sorted(self.files, key=lambda f: (f.date, f.base, f.basin_path)))
        if not files:
            raise ValueError("a basin index needs at least one basin file.")
        keys: dict[tuple[date, str], int] = {}
        for row, item in enumerate(files):
            key = (item.date, item.base)
            if key in keys:
                raise ValueError(f"two basin files hold base {item.base!r} at {item.date}: "
                                 f"{files[keys[key]].basin_path} and {item.basin_path}. Choosing between them would "
                                 "need a draw of its own, which this index does not make.")
            keys[key] = row
        object.__setattr__(self, "files", files)
        object.__setattr__(self, "_keys", keys)
        if self.base_order is not None:
            order = tuple(self.base_order)
            if len(set(order)) != len(order) or set(order) != {item.base for item in files}:
                raise ValueError(f"base_order {order} must list each of the index's bases {self.bases} once.")
            object.__setattr__(self, "base_order", order)

    @property
    def dates(self) -> tuple[date, ...]:
        """The distinct dates, ascending: the days of the date-only state record a starting-state draw reads."""
        return tuple(sorted({item.date for item in self.files}))

    @property
    def bases(self) -> tuple[str, ...]:
        """The distinct base basin models, sorted (the order of the index, not of the staged parameter sets)."""
        return tuple(sorted({item.base for item in self.files}))

    @property
    def sha256(self) -> str:
        """The SHA-256 of the index file's bytes (``write_basin_index_csv``)."""
        return hashlib.sha256(self.to_csv().encode("utf-8")).hexdigest()

    def lookup(self, day: date, base: str) -> int:
        """Return the row of the file of ``base`` at ``day``.

        Parameters
        ----------
        day : datetime.date
            The date.
        base : str
            The base basin model.

        Returns
        -------
        int
            The row in ``files``.

        Raises
        ------
        ValueError
            If no file holds that date and base.
        """
        row = self._keys.get((day, base))
        if row is None:
            raise ValueError(f"no basin file holds base {base!r} at {day.isoformat()}.")
        return row

    def to_csv(self) -> str:
        """Return the index file text: ``BASIN_INDEX_COLUMNS``, LF line breaks, one row per file in index order.

        ``base_order`` is the position of the row's base in ``base_order``, empty when the index has none.

        Returns
        -------
        str
            The text; an empty field for a missing control path.
        """
        buffer = io.StringIO()
        writer = csv.writer(buffer, lineterminator="\n")
        writer.writerow(BASIN_INDEX_COLUMNS)
        for item in self.files:
            position = "" if self.base_order is None else str(self.base_order.index(item.base))
            writer.writerow([item.date.isoformat(), item.base, item.basin_path, item.control_path or "", position])
        return buffer.getvalue()


def _description(path: Path) -> str:
    """Return the first ``Description:`` of the basin model block (the lines before its first ``End:``)."""
    with path.open("r", encoding="utf-8", errors="replace", newline="") as handle:
        for line in handle:
            text = line.strip()
            if text.startswith("End:"):
                break
            if text.startswith("Description:"):
                return text.removeprefix("Description:").strip()
    return ""


def _entry(path: Path, root: Path) -> BasinFile:
    """Index one basin file from its description, else from a ``<YYYY-MM-DD>_<base>`` file name."""
    relative = path.relative_to(root).as_posix().removesuffix(".basin")
    description = _description(path)
    described = _DESCRIBED.search(description)
    named = _DATED_NAME.match(path.stem)
    if described is not None:
        day_text, month_text, year_text, base = described.groups()
        month = _MONTHS.get(month_text.upper())
        if month is None:
            raise ValueError(f"{path}: unknown month in {description!r}.")
        day = date(int(year_text), month, int(day_text))
    elif named is not None:
        day = date(int(named.group(1)), int(named.group(2)), int(named.group(3)))
        base = named.group(4)
    else:
        raise ValueError(f"{path}: no date in its description ({description!r}) or its name.")
    control = path.with_suffix(".control")
    if not control.exists():
        control = path.parent.parent / "controlspecs" / f"{day.isoformat()}.control"
    try:
        control_path = control.relative_to(root).as_posix() if control.exists() else None
    except ValueError:  # a controlspecs folder above the index root
        control_path = None
    return BasinFile(day, base, relative, control_path)


def read_basin_index(directory: str | os.PathLike[str], *, base_order: Sequence[str] | None = None) -> BasinFileIndex:
    """Index every ``.basin`` file below a directory by its date and base basin model.

    A file described ``POR Date - <ddMMMyyyy> |Basin - <base>`` (basin-record-gen-plugin) or ``Storm -
    <ddMMMyyyy> |Basin - <base>`` (the Duwamish pairs) takes its date and base from that line. A file named
    ``<YYYY-MM-DD>_<base>.basin`` takes them from its name. The control specification is the file of the same stem,
    else ``controlspecs/<YYYY-MM-DD>.control`` beside the basin folder.

    Parameters
    ----------
    directory : str or os.PathLike
        The index root; paths in the index are relative to it.
    base_order : sequence of str, optional
        The bases in their staged order (``BasinFileIndex.base_order``).

    Returns
    -------
    BasinFileIndex
        The index.

    Raises
    ------
    ValueError
        If no basin file is found, a file names no date, or two files hold one date and base.
    """
    root = Path(directory)
    paths = sorted(root.rglob("*.basin"))
    if not paths:
        raise ValueError(f"{root} holds no .basin file.")
    return BasinFileIndex(tuple(_entry(path, root) for path in paths), base_order=base_order)


def write_basin_index_csv(index: BasinFileIndex, path: str | os.PathLike[str]) -> Path:
    """Write the index file (``BasinFileIndex.to_csv``), whose SHA-256 is ``index.sha256``.

    Parameters
    ----------
    index : BasinFileIndex
        The index.
    path : str or os.PathLike
        The file to write; its parent directories are created.

    Returns
    -------
    pathlib.Path
        The file written.
    """
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_bytes(index.to_csv().encode("utf-8"))
    return output


def read_basin_index_csv(path: str | os.PathLike[str]) -> BasinFileIndex:
    """Read an index file written by ``write_basin_index_csv``.

    Parameters
    ----------
    path : str or os.PathLike
        The index file.

    Returns
    -------
    BasinFileIndex
        The index.

    Raises
    ------
    ValueError
        If the header is not ``BASIN_INDEX_COLUMNS`` (or the four columns before ``base_order``, read as an index
        without it), a row is malformed, or the ``base_order`` positions are not ``0`` to ``n - 1`` once each.
    """
    rows = list(csv.reader(io.StringIO(Path(path).read_bytes().decode("utf-8"))))
    if rows and tuple(rows[0]) == BASIN_INDEX_COLUMNS[:-1]:
        rows = [list(rows[0]) + ["base_order"]] + [list(row) + [""] for row in rows[1:]]  # written before base_order
    if not rows or tuple(rows[0]) != BASIN_INDEX_COLUMNS:
        raise ValueError(f"the basin index header must be {','.join(BASIN_INDEX_COLUMNS)}.")
    files = []
    positions: dict[str, set[str]] = {}
    for row in rows[1:]:
        if len(row) != len(BASIN_INDEX_COLUMNS):
            raise ValueError(f"a basin index row holds {len(row)} fields: {row!r}.")
        day, base, basin_path, control_path, position = row
        files.append(BasinFile(date.fromisoformat(day), base, basin_path, control_path or None))
        positions.setdefault(base, set()).add(position)
    if any(len(values) != 1 for values in positions.values()):
        raise ValueError("a base carries two base_order positions in the index file.")
    marks = {base: next(iter(values)) for base, values in positions.items()}
    if all(mark == "" for mark in marks.values()):
        return BasinFileIndex(tuple(files))
    if any(mark == "" or not mark.isdigit() for mark in marks.values()):
        raise ValueError("base_order positions must be given for every base or for none.")
    if sorted(int(mark) for mark in marks.values()) != list(range(len(marks))):
        raise ValueError(f"base_order positions must be 0 to {len(marks) - 1}, each once; got "
                         f"{sorted(int(mark) for mark in marks.values())}.")
    return BasinFileIndex(tuple(files), base_order=tuple(sorted(marks, key=lambda base: int(marks[base]))))


def _as_date(value: Any) -> date:
    """Return the calendar date of a datetime or date."""
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    raise TypeError(f"storm_dates must hold dates or datetimes; got {type(value).__name__}.")


def _nearest_offset(index: BasinFileIndex, day: date, base: str, tolerance: int) -> int:
    """Return the smallest day offset within the tolerance at which ``base`` has a file, the later one on a tie."""
    for distance in range(tolerance + 1):
        for offset in ((distance, -distance) if distance else (0,)):
            if (day + timedelta(days=offset), base) in index._keys:
                return offset
    return 0  # nothing within the tolerance: the lookup at the storm's own date refuses


def add_basin_files(recipe: Recipe, index: BasinFileIndex, *, date_source: str = "resampled-date",
                    base: str | None = None, storm_dates: Sequence[Any] | None = None,
                    day_tolerance: int = 0) -> Recipe:
    """Return the recipe with each event's basin file: the indexed file of its date and base basin model.

    The date of a routed event is its ``resampled_date`` (``date_source="resampled-date"``, the starting state that
    ``add_initial_conditions`` drew over a date-only record of ``index.dates``). Alternatively it is the calendar date
    of its catalog storm (``"storm-date"``, for an index of pairs built per storm). The base is one of three:

    - the label of the event's parameter set, when the recipe carries parameter sets
      (``stochastics.recipe.parameter_sets.add_parameter_sets``), each label a base of the index;
    - the base named;
    - the index's only base.

    No draw is made here.

    The recipe gains the event column ``basin_file`` (int32, the row in ``index.files``; -1 on an unrouted row), the
    input ``basin_index_sha256`` and the configuration member ``basin_files``. Nothing else changes.

    Parameters
    ----------
    recipe : stochastics.recipe.model.Recipe
        A materialized storm-transposition recipe.
    index : BasinFileIndex
        The basin files.
    date_source : {"resampled-date", "storm-date"}, default "resampled-date"
        Where each event's date comes from.
    base : str, optional
        A base of the index for every event. It is refused on a recipe that carries parameter sets, whose labels
        name the bases, and required when the index holds several bases and the recipe carries none.
    storm_dates : sequence of datetime.datetime, optional
        Each catalog storm's date, by ``storm_index``; required by ``"storm-date"``.
    day_tolerance : int, default 0
        With ``'storm-date'``, how many days from the storm's date a file may be when the storm's own date has
        none. The nearest such date is taken, the later one on a tie, and every use is recorded in the
        configuration member (``day_offsets``). It is refused above 0 with ``'resampled-date'``, whose dates are the
        index's own.

    Returns
    -------
    stochastics.recipe.model.Recipe
        The recipe with its basin files.

    Raises
    ------
    TypeError
        If an argument has the wrong type.
    ValueError
        In any of these cases:

        - The date source is unknown, or the recipe lacks the columns it needs.
        - The recipe already names basin files.
        - The base is missing, conflicts with the recipe's parameter sets, or is not a base of the index.
        - A routed event has no date, or no file holds its date and base.
        - A storm is out of range of the storm dates.
        - The day tolerance is negative, or above 0 with ``"resampled-date"``.
    """
    from stochastics.recipe.parameter_sets import parameter_set_labels

    if not isinstance(recipe, Recipe):
        raise TypeError("recipe must be a Recipe.")
    if not isinstance(index, BasinFileIndex):
        raise TypeError("index must be a BasinFileIndex.")
    if date_source not in BASIN_DATE_SOURCES:
        raise ValueError(f"date_source must be one of {BASIN_DATE_SOURCES}; got {date_source!r}.")
    if isinstance(day_tolerance, bool) or operator.index(day_tolerance) < 0:
        raise ValueError(f"day_tolerance must be a non-negative integer; got {day_tolerance!r}.")
    tolerance = operator.index(day_tolerance)
    if tolerance and date_source != "storm-date":
        raise ValueError("day_tolerance applies to date_source 'storm-date' only; a resampled date is the index's own.")
    events = recipe.events()
    needed = ("resampled_date",) if date_source == "resampled-date" else ("storm_index",)
    for name in needed:
        if name not in events:
            raise ValueError(f"the recipe events carry no {name!r} column"
                             + (": draw the starting state first (add_initial_conditions over a date-only record of "
                                "the index's dates)." if name == "resampled_date" else "."))
    if "basin_file" in events:
        raise ValueError("the recipe already names its basin files (column 'basin_file').")
    bases = index.bases
    labels = parameter_set_labels(recipe)
    if labels is not None:
        if base is not None:
            raise ValueError("the recipe carries parameter sets, whose labels name each event's base; base must not "
                             "also be given.")
        missing = [label for label in labels if label not in bases]
        if missing:
            raise ValueError(f"parameter set {missing[0]!r} is not a base of the index {bases}.")
        per_event = [labels[k] if k >= 0 else None for k in np.asarray(events["parameter_set"]).tolist()]
    else:
        if base is None:
            if len(bases) != 1:
                raise ValueError(f"the index holds {len(bases)} base basin models {bases}; name one, or give the "
                                 "recipe its parameter sets (add_parameter_sets).")
            base = bases[0]
        if base not in bases:
            raise ValueError(f"base {base!r} is not a base of the index {bases}.")
        per_event = [base] * events.rows
    if date_source == "storm-date":
        if storm_dates is None:
            raise ValueError("date_source 'storm-date' needs storm_dates, each catalog storm's date by storm_index.")
        dates = [_as_date(value) for value in storm_dates]
    status = np.asarray(events["status"])
    rows = np.full(events.rows, -1, dtype=np.int32)
    used: dict[tuple[int, str], int] = {}
    for position in np.flatnonzero(status == 0).tolist():
        chosen = per_event[position]
        if chosen is None:
            raise ValueError(f"routed event row {position} carries no parameter set.")
        if date_source == "resampled-date":
            ticks = int(np.asarray(events["resampled_date"])[position])
            if ticks < 0:
                raise ValueError(f"routed event row {position} carries no resampled date.")
            day = datetime_from_ticks(ticks).date()
        else:
            storm = int(np.asarray(events["storm_index"])[position])
            if not 0 <= storm < len(dates):
                raise ValueError(f"event row {position} names storm {storm}, outside the {len(dates)} storm dates.")
            day = dates[storm]
            offset = _nearest_offset(index, day, chosen, tolerance)
            if offset:
                used[(storm, chosen)] = offset
                day = day + timedelta(days=offset)
        rows[position] = index.lookup(day, chosen)
    manifest = recipe.manifest
    inputs = dict(manifest.inputs)
    inputs["basin_index_sha256"] = index.sha256
    configuration = dict(manifest.configuration)
    member: dict[str, Any] = {"index_sha256": index.sha256, "files": len(index.files), "date_source": date_source,
                              "bases": list(bases),
                              "base": "parameter-set" if labels is not None else base}
    if tolerance:
        member["day_tolerance"] = tolerance
        member["day_offsets"] = [{"storm_index": storm, "base": name, "days": days}
                                 for (storm, name), days in sorted(used.items())]
    configuration["basin_files"] = member
    new_manifest = replace(manifest, inputs=inputs, configuration=configuration, chunks=(), members={})
    return recipe._with_events(new_manifest, {**dict(events.columns), "basin_file": rows})


def basin_paths(recipe: Recipe, index: BasinFileIndex, *, realization: int | None = None) -> tuple[str, ...]:
    """Return the basin path of every routed event, in event order: the storms table's ``basin_path`` column.

    The rows are those of ``stochastics.exports.storms_csv.storms_rows_from_recipe`` (status 0, of one realization
    when given), so the result is that function's ``basin_path`` argument.

    Parameters
    ----------
    recipe : stochastics.recipe.model.Recipe
        A recipe from ``add_basin_files``.
    index : BasinFileIndex
        The index it was built on.
    realization : int, optional
        One realization only.

    Returns
    -------
    tuple of str
        The basin paths.

    Raises
    ------
    ValueError
        If the recipe names no basin files or was built on another index.
    """
    events = recipe.events()
    if "basin_file" not in events:
        raise ValueError("the recipe names no basin files (column 'basin_file'); call add_basin_files.")
    if recipe.manifest.inputs.get("basin_index_sha256") != index.sha256:
        raise ValueError("the recipe's basin_index_sha256 is not this index's.")
    selected = np.asarray(events["status"]) == 0
    if realization is not None:
        selected &= np.asarray(events["realization_id"]) == int(realization)
    return tuple(index.files[int(row)].basin_path for row in np.asarray(events["basin_file"])[selected].tolist())
