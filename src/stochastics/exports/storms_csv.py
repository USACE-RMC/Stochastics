"""The ``storms.csv`` table hms-runner routes, written from the rows of a storm-transposition recipe.

hms-runner (6ebfd39, ``model/SSTTable.java``) reads ``storms.csv`` as hms-mutator's ``full-simulation-sst``
action writes it (``writeResultsToCSV``, bfd7459): the header
``event_number,storm_path,x,y,storm_type,storm_date,basin_path``, then each row as LF and the fields joined by
commas without quoting, and no line break after the last row. hms-runner splits the file on LF, skips the
header and keeps a row only when it has exactly seven fields; it parses ``event_number`` as an integer and
``x`` and ``y`` as doubles, takes ``storm_path`` minus its last four characters (``.dss``) as the storm name,
writes ``x`` and ``y`` into the ``.met`` as the storm centre, keys the control specification on the text
before the first ``_`` of the last ``/`` component of ``basin_path``, and never reads ``storm_type`` or
``storm_date``. Fields are formatted as Go's ``%v``: integers in decimal, strings verbatim, and doubles as the
shortest round-trip digits, in exponent form ``d.ddde+XX`` when the decimal exponent is below -4 or at least
6 (``2016990`` is ``2.01699e+06``), which ``go_float_text`` reproduces.

Rows come from a recipe: every routed row (status 0) of the chosen realizations, in ``event_index`` order,
joined to the catalog by ``storm_index`` and decoded by ``placement_index``. The table carries no sampling
decision of its own: the storm file names, storm types and antecedent basin paths are supplied by the caller,
and the placement becomes coordinates through the catalog grid. Two choices are
explicit parameters:

- ``storm_center_rule``: both rules write the storm's own centre ``C`` (its ``.grid`` storm centre) moved by
  the inverse of the watershed's move, ``C + (anchor - placement) * cell`` in the grid's coordinates, where
  ``anchor`` is the watershed's anchor cell (the valid-placement region's ``anchor_row, anchor_column``, whose
  flat index is the identity placement) and ``placement`` the event's ``placement_index`` decoded row-major
  (contracts Section 10, ``row, column = divmod(placement_index, grid.columns)``). A placement moves the
  watershed by ``placement - anchor`` cells over a storm field that stays where it fell; HEC-HMS instead moves
  the storm by the met centre minus the grid centre, so this centre gives HEC-HMS the recipe's relative
  position, and the identity placement leaves the storm in place. The rules differ only in ``C``:
  ``"placement-cell-center"`` takes the centre of the storm's source-placement cell, and
  ``"grid-center-minus-offset"`` a centre the caller supplies per storm.
- ``storm_center_unit``: the projection of ``x`` and ``y`` (``stochastics.exports.hms_grid.STORM_CENTER_UNITS``),
  required, with no default: storm-cloud-plugin's ``.grid`` files are in US survey feet, and a model whose storm
  centres are SHG coordinates (Duwamish's ``SST_normalized.met``) is in metres.

``storms.csv`` holds hms-runner's seven columns only: hms-runner 6ebfd39 keeps a row only when it splits into
exactly seven fields (``model/SSTTable.java:19``) and leaves a null event otherwise, which fails as soon as the
action reads the event (``ComputeSimulationAllPlacementsAction.java:154``, ``SSTTable.java:45``). The event
weight and intensity multiplier go to a separate table beside it, ``<stem>.weights.csv`` with the header
``event_number,weight,multiplier``, keyed by ``event_number`` (``format_weights_csv``). For an hms-runner that
accepts them, ``include_weight_columns=True`` appends ``multiplier`` and ``weight`` to ``storms.csv`` itself.
``write_storms_csv`` writes the table, the weights table and a JSON sidecar that states the coordinate
reference system, the rule and the provenance.
"""

from __future__ import annotations

import json
import operator
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np

from stochastics.exports.hms_grid import STORM_CENTER_UNITS, _shortest_decimal, _transformer, _unit_wkt
from stochastics.identity import datetime_from_ticks

__all__ = [
    "STORMS_TABLE_FORMAT",
    "STORMS_TABLE_VERSION",
    "WEIGHTS_TABLE_COLUMNS",
    "WEIGHT_COLUMNS",
    "STORM_CENTER_RULES",
    "STORMS_COLUMNS",
    "StormsRow",
    "crs_sidecar",
    "format_storms_csv",
    "format_weights_csv",
    "go_float_text",
    "read_storms_csv",
    "read_weights_csv",
    "storms_rows_from_recipe",
    "write_storms_csv",
]

STORMS_TABLE_FORMAT = "stochastics.hms.storms-table"
"""The contract identifier of ``storms.csv`` with its weights table and sidecar (contracts Section 49), recorded in
the sidecar: the table itself holds hms-runner's seven columns only."""

STORMS_TABLE_VERSION = "1.0"
"""The contract version the sidecar records."""

STORMS_COLUMNS = ("event_number", "storm_path", "x", "y", "storm_type", "storm_date", "basin_path")
"""The columns hms-runner reads, in order, spelled as hms-mutator writes them."""

WEIGHT_COLUMNS = ("multiplier", "weight")
"""The columns ``include_weight_columns=True`` appends to ``storms.csv`` (multiplier, then weight)."""

WEIGHTS_TABLE_COLUMNS = ("event_number", "weight", "multiplier")
"""The columns of the weights table ``<stem>.weights.csv``, keyed by ``event_number``."""

STORM_CENTER_RULES = ("placement-cell-center", "grid-center-minus-offset")
"""How a placement becomes the storm centre written in ``x`` and ``y``."""


def go_float_text(value: float) -> str:
    """Format a double as Go's ``fmt.Sprintf("%v", value)`` does.

    The shortest round-trip digits; exponent form ``d.ddde+XX`` (at least two exponent digits) when the
    decimal exponent is below -4 or at least 6, plain otherwise, without a trailing ``.0``.

    Parameters
    ----------
    value : float
        The number.

    Returns
    -------
    str
        The Go text (``361986``, ``-380608.057096264``, ``1.234567e+06``, ``1e-05``).

    Raises
    ------
    ValueError
        If ``value`` is not finite.
    """
    number = float(value)
    if number != number or abs(number) == float("inf"):
        raise ValueError(f"value must be finite; got {number!r}.")
    negative, digits, exponent = _shortest_decimal(number)
    sign = "-" if negative else ""
    if digits == "0":
        return sign + "0"
    if exponent < -4 or exponent >= 6:
        mantissa = digits[0] + ("." + digits[1:] if len(digits) > 1 else "")
        return f"{sign}{mantissa}e{'-' if exponent < 0 else '+'}{abs(exponent):02d}"
    if exponent < 0:
        return f"{sign}0.{'0' * (-exponent - 1)}{digits}"
    whole = (digits + "0" * (exponent + 1 - len(digits)))[: exponent + 1]
    fraction = digits[exponent + 1:]
    return f"{sign}{whole}.{fraction}" if fraction else f"{sign}{whole}"


@dataclass(frozen=True)
class StormsRow:
    """One row of ``storms.csv``: one routed event.

    Parameters
    ----------
    event_number : int
        The event number hms-runner matches against the cloud-compute event identifier.
    storm_path : str
        The storm's DSS file name with its ``.dss`` suffix.
    x, y : float
        The storm centre in the sidecar's projection.
    storm_type : str
        The storm type label.
    storm_date : str
        The event date, ``YYYYMMDD``.
    basin_path : str
        The antecedent basin model path, without ``.basin``.
    multiplier : float, optional
        The intensity multiplier (1.0 for plain transposition).
    weight : float, optional
        The event weight under the recipe's weight scope.

    Raises
    ------
    ValueError
        If a text field is empty or holds a comma or a line break, or a number is not finite.
    """

    event_number: int
    storm_path: str
    x: float
    y: float
    storm_type: str
    storm_date: str
    basin_path: str
    multiplier: float | None = None
    weight: float | None = None

    def __post_init__(self) -> None:
        """Check the fields."""
        object.__setattr__(self, "event_number", int(self.event_number))
        for name in ("storm_path", "storm_type", "storm_date", "basin_path"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value or any(ch in value for ch in ",\r\n"):
                raise ValueError(f"{name} must be a non-empty string without commas or line breaks; got {value!r}.")
        if len(self.storm_date) != 8 or not self.storm_date.isdigit():
            raise ValueError(f"storm_date must be YYYYMMDD; got {self.storm_date!r}.")
        for name in ("x", "y", "multiplier", "weight"):
            value = getattr(self, name)
            if value is None and name in ("multiplier", "weight"):
                continue
            number = float(value)
            if number != number or abs(number) == float("inf"):
                raise ValueError(f"{name} must be finite; got {value!r}.")
            object.__setattr__(self, name, number)


def _ticks_to_datetime(ticks: int) -> datetime:
    """Convert naive .NET ticks (100 ns since 0001-01-01) to a datetime (microsecond resolution)."""
    return datetime_from_ticks(int(ticks))


def storms_rows_from_recipe(
    recipe: Any,
    *,
    grid: Any,
    storm_paths: Sequence[str],
    basin_path: str | Sequence[str],
    storm_types: Sequence[str] | None = None,
    realization: int | None = None,
    storm_center_unit: str,
    storm_center_rule: str = "placement-cell-center",
    storm_centers: Sequence[tuple[float, float]] | None = None,
    source_placements: Sequence[int] | None = None,
    event_number_offset: int = 1,
    watershed_anchor: tuple[int, int] | None = None,
    numbering: str = "event-index",
) -> tuple[StormsRow, ...]:
    """Build the ``storms.csv`` rows of the routed events of a storm-transposition recipe.

    Parameters
    ----------
    recipe : stochastics.recipe.Recipe
        A materialized recipe whose events carry ``storm_index``, ``placement_index`` and ``multiplier``.
    grid : stochastics.geometry.grid.Grid
        The catalog grid the placements index (its ``crs`` is the source of the projection).
    storm_paths : sequence of str
        The DSS file name of each catalog storm, by ``storm_index`` (``19790222_72hr_st1_r001.dss``).
    basin_path : str or sequence of str
        A ``str.format`` template with the fields ``storm_date`` (a datetime), ``event_number``,
        ``storm_index`` and ``realization`` (``"basins/{storm_date:%Y-%m-%d}_Trinity_calibration1"``), or one
        path per output row.
    storm_types : sequence of str, optional
        The storm type of each catalog storm; by default the third ``_`` field of the storm path, as
        hms-mutator derives it.
    realization : int, optional
        Write one realization only; every realization by default.
    storm_center_unit : {"us-survey-foot", "metre"}
        The unit of the HEC-HMS model's storm centres, required (no default): ``"us-survey-foot"`` for storm-cloud
        catalogs, ``"metre"`` for a model whose centres are SHG coordinates, such as Duwamish.
    storm_center_rule : str, default "placement-cell-center"
        ``"placement-cell-center"`` or ``"grid-center-minus-offset"`` (see the module text).
    storm_centers : sequence of tuple of float, optional
        Each catalog storm's centre in the grid's coordinates; required by ``"grid-center-minus-offset"``.
    source_placements : sequence of int, optional
        Each catalog storm's source placement (flat index), whose cell centre is the storm's centre; required
        by ``"placement-cell-center"``.
    event_number_offset : int, default 1
        ``event_number = event_index + event_number_offset`` (hms-mutator numbers events from 1), under the
        ``"event-index"`` numbering.
    watershed_anchor : tuple of int
        ``(anchor_row, anchor_column)`` of the valid-placement region the placements index: the watershed's
        anchor cell, whose flat index is the identity placement (``stochastics.geometry.watershed_anchor`` of the
        watershed mask on ``grid``). Required.
    numbering : {"event-index", "exported"}, default "event-index"
        ``"exported"`` numbers the routed events 1, 2, ... across realizations, the numbering that
        ``stochastics.exports.ffrd`` gives ``blocks.json``, ``seeds.json`` and ``failure_elevations``, so every
        number names an event a runner computes (``event_number_offset`` must then be 1); ``"event-index"`` is
        ``event_index + event_number_offset``.

    Returns
    -------
    tuple of StormsRow
        The rows in ``event_index`` order, with the multiplier and weight filled.

    Raises
    ------
    ValueError
        If a required column or input is missing, an index is out of range, a routed row has no window start,
        or a rule or unit is unknown.
    """
    if numbering not in ("event-index", "exported"):
        raise ValueError(f"numbering must be 'event-index' or 'exported'; got {numbering!r}.")
    if numbering == "exported" and int(event_number_offset) != 1:
        raise ValueError("the exported numbering starts at 1; event_number_offset applies to 'event-index'.")
    if storm_center_rule not in STORM_CENTER_RULES:
        raise ValueError(f"storm_center_rule must be one of {STORM_CENTER_RULES}; got {storm_center_rule!r}.")
    _unit_wkt(storm_center_unit)
    if watershed_anchor is None or isinstance(watershed_anchor, (str, bytes)) or len(watershed_anchor) != 2:
        raise ValueError("watershed_anchor must be the (anchor_row, anchor_column) of the valid-placement region the "
                         "placements index; the storm centre is measured from it.")
    anchor_row, anchor_column = (operator.index(value) for value in watershed_anchor)
    if not (0 <= anchor_row < grid.rows and 0 <= anchor_column < grid.columns):
        raise ValueError(f"watershed_anchor {(anchor_row, anchor_column)} lies outside the {grid.rows} x "
                         f"{grid.columns} grid.")
    events = recipe.events()
    for column in ("event_index", "realization_id", "status", "event_start", "weight", "storm_index",
                   "placement_index", "multiplier"):
        if column not in events:
            raise ValueError(f"the recipe events carry no {column!r} column; storms.csv needs a "
                             f"storm-transposition recipe.")
    selected = np.asarray(events["status"]) == 0
    if realization is not None:
        selected &= np.asarray(events["realization_id"]) == int(realization)
    order = np.flatnonzero(selected)
    storms = np.asarray(events["storm_index"], dtype=np.int64)[order]
    placements = np.asarray(events["placement_index"], dtype=np.int64)[order]
    if len(order) and (storms.min() < 0 or storms.max() >= len(storm_paths)):
        raise ValueError(f"a storm_index lies outside the {len(storm_paths)} storm paths.")
    if len(order) and (placements.min() < 0 or placements.max() >= grid.rows * grid.columns):
        raise ValueError(f"a placement_index lies outside the {grid.rows} x {grid.columns} grid.")
    rows_, columns = np.divmod(placements, grid.columns)
    if storm_center_rule == "placement-cell-center":
        if source_placements is None:
            raise ValueError("source_placements is required by 'placement-cell-center'.")
        if len(source_placements) != len(storm_paths):
            raise ValueError("source_placements needs one entry per storm path.")
        sources = np.asarray(source_placements, dtype=np.int64)
        if sources.size and (sources.min() < 0 or sources.max() >= grid.rows * grid.columns):
            raise ValueError(f"a source placement lies outside the {grid.rows} x {grid.columns} grid.")
        source_rows, source_columns = np.divmod(sources[storms], grid.columns)
        center_x = grid.origin_x + (source_columns + 0.5) * grid.cell_width
        center_y = grid.origin_y + (source_rows + 0.5) * grid.cell_height
    else:
        if storm_centers is None:
            raise ValueError("storm_centers is required by 'grid-center-minus-offset'.")
        if len(storm_centers) != len(storm_paths):
            raise ValueError("storm_centers needs one entry per storm path.")
        centers = np.asarray(storm_centers, dtype=np.float64).reshape(len(storm_paths), 2)[storms]
        center_x, center_y = centers[:, 0], centers[:, 1]
    # The watershed moves by (placement - anchor) cells over a fixed storm; the storm moves by the inverse.
    source_x = center_x + (anchor_column - columns) * grid.cell_width
    source_y = center_y + (anchor_row - rows_) * grid.cell_height
    if len(order):
        projected_x, projected_y = _transformer(grid.crs, storm_center_unit).transform(source_x, source_y)
        projected_x, projected_y = np.atleast_1d(projected_x), np.atleast_1d(projected_y)
    else:
        projected_x = projected_y = np.zeros(0)
    starts = np.asarray(events["event_start"], dtype=np.int64)[order]
    if (starts <= 0).any():
        raise ValueError("a routed event carries no window start (event_start 0).")
    if not isinstance(basin_path, str) and len(basin_path) != len(order):
        raise ValueError(f"basin_path holds {len(basin_path)} paths for {len(order)} rows.")
    event_index = np.asarray(events["event_index"], dtype=np.int64)[order]
    # The exported numbering ranks every routed event of every realization (stochastics.exports.ffrd).
    exported = np.searchsorted(np.flatnonzero(np.asarray(events["status"]) == 0), order) + 1
    realizations = np.asarray(events["realization_id"], dtype=np.int64)[order]
    multipliers = np.asarray(events["multiplier"], dtype=np.float64)[order]
    weights = np.asarray(events["weight"], dtype=np.float64)[order]
    result = []
    for position in range(len(order)):
        storm = int(storms[position])
        storm_path = storm_paths[storm]
        if storm_types is not None:
            storm_type = storm_types[storm]
        else:
            fields = storm_path.split("_")
            if len(fields) < 3:
                raise ValueError(f"storm path {storm_path!r} has no third '_' field to read a storm type from; "
                                 f"pass storm_types.")
            storm_type = fields[2]
        event_date = _ticks_to_datetime(int(starts[position]))
        number = (int(exported[position]) if numbering == "exported"
                  else int(event_index[position]) + int(event_number_offset))
        if isinstance(basin_path, str):
            path = basin_path.format(storm_date=event_date, event_number=number, storm_index=storm,
                                     realization=int(realizations[position]))
        else:
            path = basin_path[position]
        result.append(StormsRow(number, storm_path, float(projected_x[position]), float(projected_y[position]),
                                storm_type, f"{event_date.year:04d}{event_date.month:02d}{event_date.day:02d}",
                                path, float(multipliers[position]), float(weights[position])))
    return tuple(result)


def format_storms_csv(rows: Sequence[StormsRow], *, include_weight_columns: bool = False) -> str:
    """Format ``storms.csv`` byte for byte as hms-mutator writes it.

    Parameters
    ----------
    rows : sequence of StormsRow
        The rows, in file order.
    include_weight_columns : bool, default False
        Append ``multiplier`` and ``weight`` (nine columns, for an hms-runner that accepts them); by default the
        seven columns hms-runner 6ebfd39 requires.

    Returns
    -------
    str
        The header and one LF-prefixed line per row; no line break at the end.

    Raises
    ------
    ValueError
        If the weight columns are requested and a row lacks them.
    """
    columns = STORMS_COLUMNS + (WEIGHT_COLUMNS if include_weight_columns else ())
    parts = [",".join(columns)]
    for row in rows:
        if not isinstance(row, StormsRow):
            raise TypeError(f"rows must hold StormsRow values; got {type(row).__name__}.")
        fields = [str(row.event_number), row.storm_path, go_float_text(row.x), go_float_text(row.y), row.storm_type,
                  row.storm_date, row.basin_path]
        if include_weight_columns:
            if row.multiplier is None or row.weight is None:
                raise ValueError(f"event {row.event_number} has no multiplier or weight.")
            fields += [go_float_text(row.multiplier), go_float_text(row.weight)]
        parts.append(",".join(fields))
    return "\n".join(parts)


def read_storms_csv(text: str) -> tuple[StormsRow, ...]:
    """Read ``storms.csv`` as hms-runner does, with the multiplier and weight when present.

    Lines are split on LF and the header is skipped; a row must have seven fields, or nine with the weight
    columns (hms-runner 6ebfd39 accepts seven only).

    Parameters
    ----------
    text : str
        The table text.

    Returns
    -------
    tuple of StormsRow
        The rows.

    Raises
    ------
    ValueError
        If the header is not the expected one or a row has the wrong number of fields.
    """
    lines = text.split("\n")
    header = tuple(lines[0].split(","))
    if header not in (STORMS_COLUMNS, STORMS_COLUMNS + WEIGHT_COLUMNS):
        raise ValueError(f"unexpected storms.csv header {lines[0]!r}.")
    rows = []
    for number, line in enumerate(lines[1:], start=2):
        if line == "":
            continue
        fields = line.split(",")
        if len(fields) != len(header):
            raise ValueError(f"line {number} has {len(fields)} fields; the header has {len(header)}.")
        extra = (float(fields[7]), float(fields[8])) if len(fields) == 9 else (None, None)
        rows.append(StormsRow(int(fields[0]), fields[1], float(fields[2]), float(fields[3]), fields[4], fields[5],
                              fields[6], *extra))
    return tuple(rows)


def crs_sidecar(*, source_crs: str, storm_center_unit: str,
                storm_center_rule: str = "placement-cell-center", include_weight_columns: bool = False,
                event_number_offset: int = 1, recipe: Any = None, numbering: str = "event-index") -> dict[str, Any]:
    """Describe the coordinates and provenance of a ``storms.csv`` table (the sidecar's JSON content).

    The document names the contract, ``stochastics.hms.storms-table`` 1.0 (``format`` and ``version``).

    Parameters
    ----------
    source_crs : str
        The catalog grid's CRS token.
    storm_center_unit : {"us-survey-foot", "metre"}
        The projection of ``x`` and ``y``.
    storm_center_rule : str, default "placement-cell-center"
        The rule the coordinates were computed with.
    include_weight_columns : bool, default False
        Whether ``storms.csv`` itself carries the multiplier and weight.
    event_number_offset : int, default 1
        ``event_number - event_index``.
    recipe : stochastics.recipe.Recipe, optional
        The recipe the rows came from; its manifest fingerprint and catalog fingerprint are recorded.
    numbering : {"event-index", "exported"}, default "event-index"
        The event numbering of the rows (``storms_rows_from_recipe``).

    Returns
    -------
    dict
        The sidecar document.
    """
    if storm_center_rule not in STORM_CENTER_RULES:
        raise ValueError(f"storm_center_rule must be one of {STORM_CENTER_RULES}; got {storm_center_rule!r}.")
    if numbering not in ("event-index", "exported"):
        raise ValueError(f"numbering must be 'event-index' or 'exported'; got {numbering!r}.")
    document: dict[str, Any] = {
        "format": STORMS_TABLE_FORMAT,
        "version": STORMS_TABLE_VERSION,
        "columns": list(STORMS_COLUMNS + (WEIGHT_COLUMNS if include_weight_columns else ())),
        "coordinate_reference_system": STORM_CENTER_UNITS[_unit_check(storm_center_unit)],
        "linear_unit": "US survey foot" if storm_center_unit == "us-survey-foot" else "metre",
        "axis_order": ["x easting", "y northing"],
        "storm_center_rule": storm_center_rule,
        "source_coordinate_reference_system": str(source_crs),
        "event_number": ("rank of the routed event across realizations, from 1 (exported)" if numbering == "exported"
                         else f"event_index + {int(event_number_offset)}"),
        "storm_date": "YYYYMMDD of the event window start (recipe event_start)",
    }
    if recipe is not None:
        document["recipe_fingerprint"] = recipe.manifest.fingerprint
        document["catalog_fingerprint"] = recipe.manifest.inputs.get("catalog_fingerprint")
    return document


def _unit_check(unit: str) -> str:
    """Return a known storm-centre unit or raise."""
    _unit_wkt(unit)
    return unit


def format_weights_csv(rows: Sequence[StormsRow]) -> str:
    """Format the weights table: ``event_number,weight,multiplier``, one row per event, keyed by event number.

    The layout is ``storms.csv``'s: LF between lines, no quoting, no line break after the last row, doubles as
    Go's ``%v`` text.

    Parameters
    ----------
    rows : sequence of StormsRow
        The rows of the matching ``storms.csv``, in the same order.

    Returns
    -------
    str
        The table text.

    Raises
    ------
    ValueError
        If a row lacks its weight or multiplier, or two rows share an event number.
    """
    lines = [",".join(WEIGHTS_TABLE_COLUMNS)]
    seen: set[int] = set()
    for row in rows:
        if not isinstance(row, StormsRow):
            raise TypeError(f"rows must hold StormsRow values; got {type(row).__name__}.")
        if row.multiplier is None or row.weight is None:
            raise ValueError(f"event {row.event_number} has no multiplier or weight.")
        if row.event_number in seen:
            raise ValueError(f"event number {row.event_number} appears twice.")
        seen.add(row.event_number)
        lines.append(f"{row.event_number},{go_float_text(row.weight)},{go_float_text(row.multiplier)}")
    return "\n".join(lines)


def read_weights_csv(text: str) -> dict[int, tuple[float, float]]:
    """Read a weights table into ``{event_number: (weight, multiplier)}``.

    Parameters
    ----------
    text : str
        The table text.

    Returns
    -------
    dict
        The weight and multiplier of each event number.

    Raises
    ------
    ValueError
        If the header is not ``event_number,weight,multiplier``, a row has another field count, or an event number
        repeats.
    """
    lines = text.split("\n")
    if tuple(lines[0].split(",")) != WEIGHTS_TABLE_COLUMNS:
        raise ValueError(f"unexpected weights table header {lines[0]!r}.")
    result: dict[int, tuple[float, float]] = {}
    for number, line in enumerate(lines[1:], start=2):
        if line == "":
            continue
        fields = line.split(",")
        if len(fields) != 3:
            raise ValueError(f"line {number} has {len(fields)} fields; the header has 3.")
        event = int(fields[0])
        if event in result:
            raise ValueError(f"event number {event} appears twice.")
        result[event] = (float(fields[1]), float(fields[2]))
    return result


def write_storms_csv(path: str | Path, rows: Sequence[StormsRow], *, sidecar: Mapping[str, Any],
                     include_weight_columns: bool = False, write_weights_table: bool = True
                     ) -> tuple[Path, Path, Path | None]:
    """Write ``storms.csv``, its weights table ``<stem>.weights.csv`` and its sidecar ``<stem>.crs.json``.

    Parameters
    ----------
    path : str or pathlib.Path
        The table path.
    rows : sequence of StormsRow
        The rows.
    sidecar : collections.abc.Mapping
        The sidecar document (``crs_sidecar``).
    include_weight_columns : bool, default False
        Append ``multiplier`` and ``weight`` to ``storms.csv`` itself (nine columns, for a future hms-runner).
    write_weights_table : bool, default True
        Write the weights table beside the table.

    Returns
    -------
    tuple
        The table path, the sidecar path and the weights table path (None when not written).

    Raises
    ------
    ValueError
        If the sidecar's columns disagree with ``include_weight_columns``.
    """
    table = Path(path)
    expected = list(STORMS_COLUMNS + (WEIGHT_COLUMNS if include_weight_columns else ()))
    if list(sidecar.get("columns", [])) != expected:
        raise ValueError("the sidecar's columns disagree with include_weight_columns.")
    table.write_bytes(format_storms_csv(rows, include_weight_columns=include_weight_columns).encode("utf-8"))
    weights = None
    if write_weights_table:
        weights = table.with_name(table.stem + ".weights.csv")
        weights.write_bytes(format_weights_csv(rows).encode("utf-8"))
    side = table.with_name(table.stem + ".crs.json")
    side.write_bytes((json.dumps(dict(sidecar), indent=2, sort_keys=True) + "\n").encode("utf-8"))
    return table, side, weights
