"""The HEC-HMS Grid Manager file (``.grid``): a catalog-wide writer and the per-event grid of hms-mutator.

Two writers and one reader live here, all of them formatting code (no sampling, no random stream):

- ``write_grid_file`` writes the Grid Manager file of a storm catalog in one of two schemas, chosen by name:

  * ``"hms-4.11"``, the verbose schema that storm-cloud-plugin's ``create-grid-file`` action writes (d754419,
    ``build_grid_file`` and ``_render_grid_block``) and stormhub's ``create_grid_file.py`` writes (6819c65):
    a ``Variant`` block holding ``DSS File Name`` and ``DSS Pathname``, ``Reference Height`` and ``Use Lookup
    Table``, five-space indents on grid keys and seven inside the variant, LF line endings, every block ending
    ``End:`` followed by a blank line, and storm centres written as Python's shortest round-trip text. HEC-HMS
    4.x reads it, and later releases still parse variant blocks for DSS sources.
  * ``"hms-4.13"``, the schema HEC-HMS 4.13 writes itself (the Trinity River above Dallas model): the manager
    and grid names repeated on an indented second line, ``Filename`` and ``Pathname`` without a variant, the
    storm centre before the data source, ``End: `` with a trailing space, CRLF line endings, blocks separated by
    one blank line and no line break after the last block. Storm centres are written as Java's
    ``Double.toString`` text, which is how HEC-HMS writes a double.

- ``read_grid_events`` and ``write_event_grid`` reproduce hms-mutator's ``hms/grid.go`` (bfd7459): the
  precipitation events it reads from a catalog ``.grid`` and the single-event ``.grid`` it writes beside a
  mutated meteorologic model, with the event's ``DSS File Name`` rewritten to ``data/<storm name>.dss``.

The modified date and time are supplied by the caller; no writer reads the clock. Storm centres come either
projected or from longitude and latitude through ``storm_center_from_lonlat``, which projects onto the
contiguous-US Albers equal-area conic (NAD83, standard parallels 29.5 and 45.5, origin 23 N 96 W) in US survey
feet, the projection storm-cloud-plugin and stormhub write into ``.grid`` files, or in metres, the unit of the
SHG grids the same tools write into HEC-DSS (stormhub ``SHG_WKT``). The unit is the model's: a live hms-runner run
of the Duwamish model (HEC-HMS 4.13-beta.6) placed its storms correctly with centres in metres, and storm-cloud
catalogs carry feet, so the unit is always given, never defaulted.
"""

from __future__ import annotations

import functools
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta
from decimal import Decimal
from typing import Any

__all__ = [
    "ALBERS_US_SURVEY_FOOT_WKT",
    "BIAS_GRID_TYPE",
    "GEOTIFF_SOURCE",
    "GRID_NAME_FORMS",
    "GRID_SCHEMAS",
    "SHG_METRE_WKT",
    "STORM_CENTER_UNITS",
    "GridEvent",
    "GridRecord",
    "bias_grid_record",
    "grid_start_datetime",
    "hms_date_text",
    "hms_time_text",
    "java_double_text",
    "read_grid_events",
    "runner_grid_name",
    "storm_center_from_lonlat",
    "storm_file_name",
    "storm_grid_records",
    "write_event_grid",
    "write_grid_file",
]

ALBERS_US_SURVEY_FOOT_WKT = (
    'PROJCRS["USA_Contiguous_Albers_Equal_Area_Conic_USGS_version",'
    'BASEGEOGCRS["NAD83",DATUM["North American Datum 1983",'
    'ELLIPSOID["GRS 1980",6378137,298.257222101,LENGTHUNIT["metre",1]],'
    'ID["EPSG",6269]],PRIMEM["Greenwich",0,ANGLEUNIT["Degree",0.0174532925199433]]],'
    'CONVERSION["unnamed",METHOD["Albers Equal Area",ID["EPSG",9822]],'
    'PARAMETER["Latitude of false origin",23,ANGLEUNIT["Degree",0.0174532925199433],ID["EPSG",8821]],'
    'PARAMETER["Longitude of false origin",-96,ANGLEUNIT["Degree",0.0174532925199433],ID["EPSG",8822]],'
    'PARAMETER["Latitude of 1st standard parallel",29.5,ANGLEUNIT["Degree",0.0174532925199433],ID["EPSG",8823]],'
    'PARAMETER["Latitude of 2nd standard parallel",45.5,ANGLEUNIT["Degree",0.0174532925199433],ID["EPSG",8824]],'
    'PARAMETER["Easting at false origin",0,LENGTHUNIT["US survey foot",0.304800609601219],ID["EPSG",8826]],'
    'PARAMETER["Northing at false origin",0,LENGTHUNIT["US survey foot",0.304800609601219],ID["EPSG",8827]]],'
    'CS[Cartesian,2],AXIS["(E)",east,ORDER[1],LENGTHUNIT["US survey foot",0.304800609601219,ID["EPSG",9003]]],'
    'AXIS["(N)",north,ORDER[2],LENGTHUNIT["US survey foot",0.304800609601219,ID["EPSG",9003]]]]'
)
"""The storm-centre projection of storm-cloud-plugin and stormhub ``.grid`` files, byte for byte (US survey feet)."""

SHG_METRE_WKT = (
    'PROJCS["USA_Contiguous_Albers_Equal_Area_Conic_USGS_version",GEOGCS["GCS_North_American_1983",'
    'DATUM["D_North_American_1983",SPHEROID["GRS_1980",6378137.0,298.257222101]],PRIMEM["Greenwich",0.0],'
    'UNIT["Degree",0.0174532925199433]],PROJECTION["Albers"],PARAMETER["False_Easting",0.0],'
    'PARAMETER["False_Northing",0.0],PARAMETER["Central_Meridian",-96.0],PARAMETER["Standard_Parallel_1",29.5],'
    'PARAMETER["Standard_Parallel_2",45.5],PARAMETER["Latitude_Of_Origin",23.0],UNIT["Meter",1.0]]'
)
"""The SHG projection of stormhub's DSS grids (``stormhub.met.consts.SHG_WKT``, metres), byte for byte."""

STORM_CENTER_UNITS: dict[str, str] = {"us-survey-foot": ALBERS_US_SURVEY_FOOT_WKT, "metre": SHG_METRE_WKT}
"""The projection of each storm-centre unit, by name."""

GRID_SCHEMAS = ("hms-4.11", "hms-4.13")
"""The ``.grid`` schemas ``write_grid_file`` writes."""

GEOTIFF_SOURCE = "GeoTIFF"
"""The data source type of a grid read from a GeoTIFF file (a HEC-HMS bias grid)."""

BIAS_GRID_TYPE = "Precipitation-Normal"
"""The HEC-HMS 4.13 grid type of a bias grid; hms-runner passes a ``-Normal`` type through its storm filter."""

GRID_NAME_FORMS = ("hms-runner", "as-given")
"""How ``storm_grid_records`` names a storm's grids: ``"hms-runner"`` (the storm name, refused when it holds ``st``) or
``"as-given"`` (any storm name)."""

_MONTHS = ("January", "February", "March", "April", "May", "June", "July", "August", "September", "October",
           "November", "December")
_MONTH_ABBREVIATIONS = {name[:3].upper(): number for number, name in enumerate(_MONTHS, start=1)}
_INDENT = "     "
_VARIANT_INDENT = "       "


def hms_date_text(value: datetime) -> str:
    """Format a date the way HEC-HMS files write it: ``d MMMM yyyy`` in English (``22 October 2026``).

    Parameters
    ----------
    value : datetime.datetime
        The date.

    Returns
    -------
    str
        The day without a leading zero, the English month name and the four-digit year.
    """
    _require_datetime(value, "value")
    return f"{value.day} {_MONTHS[value.month - 1]} {value.year:04d}"


def hms_time_text(value: datetime, *, seconds: bool = True) -> str:
    """Format a time of day the way HEC-HMS files write it: ``HH:mm:ss``, or ``HH:mm`` without seconds.

    Parameters
    ----------
    value : datetime.datetime
        The time.
    seconds : bool, default True
        Whether to write the seconds (``Last Modified Time``) or not (a control ``Start Time``).

    Returns
    -------
    str
        The zero-padded 24-hour time.
    """
    _require_datetime(value, "value")
    text = f"{value.hour:02d}:{value.minute:02d}"
    return f"{text}:{value.second:02d}" if seconds else text


def _require_datetime(value: object, name: str) -> None:
    """Refuse anything but a naive or aware ``datetime``."""
    if not isinstance(value, datetime):
        raise TypeError(f"{name} must be a datetime.datetime; got {type(value).__name__}.")


def _shortest_decimal(value: float) -> tuple[bool, str, int]:
    """Return the sign, the shortest round-trip digits and the decimal exponent of the first digit.

    ``value = (-1)**negative * d1.d2...dn * 10**exponent``: Python's ``repr`` gives the shortest digit string
    that reads back to the same double (the same digits Go's ``strconv`` and Java 19+ choose).
    """
    number = float(value)
    if number == 0.0:
        return str(number).startswith("-"), "0", 0
    sign, digits, exponent = Decimal(repr(number)).normalize().as_tuple()
    text = "".join(str(digit) for digit in digits)
    return bool(sign), text, len(text) - 1 + int(exponent)


def java_double_text(value: float) -> str:
    """Format a double the way Java's ``Double.toString`` does (Java 19 and later): how HEC-HMS writes numbers.

    Magnitudes in ``[1e-3, 1e7)`` print in plain decimal with at least one fractional digit (``0.0``,
    ``-380608.057096264``); other finite values print as ``d.dddE<exponent>`` (``1.0E7``, ``2.5E-4``).

    Parameters
    ----------
    value : float
        The number.

    Returns
    -------
    str
        The Java text.

    Raises
    ------
    ValueError
        If ``value`` is not finite.
    """
    number = float(value)
    if number != number or number in (float("inf"), float("-inf")):
        raise ValueError(f"value must be finite; got {number!r}.")
    if number == 0.0:
        return "-0.0" if str(number).startswith("-") else "0.0"
    negative, digits, exponent = _shortest_decimal(number)
    sign = "-" if negative else ""
    if 1e-3 <= abs(number) < 1e7:
        if exponent >= 0:
            whole = (digits + "0" * (exponent + 1 - len(digits)))[: exponent + 1]
            fraction = digits[exponent + 1:] or "0"
        else:
            whole = "0"
            fraction = "0" * (-exponent - 1) + digits
        return f"{sign}{whole}.{fraction}"
    return f"{sign}{digits[0]}.{digits[1:] or '0'}E{exponent}"


def storm_file_name(storm_start: datetime, duration_hours: int, rank: int, *, storm_type: int = 1) -> str:
    """Name a storm's DSS file as storm-cloud-plugin does: ``<YYYYMMDD>_<D>hr_st<k>_r<rank>.dss``.

    storm-cloud-plugin's ``dss_filename`` (d754419) pads the rank to three digits and writes storm type 1;
    the grid of the storm is named after the file without ``.dss``. The ``flat`` layout of contracts Section
    11.1 (``<YYYYMMDD>.dss``) is a different, older scheme.

    Parameters
    ----------
    storm_start : datetime.datetime
        The storm start.
    duration_hours : int
        The storm duration in hours.
    rank : int
        The storm's catalog rank (1 for the largest).
    storm_type : int, default 1
        The storm type number ``k``.

    Returns
    -------
    str
        The file name, such as ``19790222_72hr_st1_r001.dss``.

    Raises
    ------
    ValueError
        If the duration, rank or storm type is not a positive whole number.
    """
    _require_datetime(storm_start, "storm_start")
    for value, name in ((duration_hours, "duration_hours"), (rank, "rank"), (storm_type, "storm_type")):
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ValueError(f"{name} must be a positive integer; got {value!r}.")
    return f"{storm_start.year:04d}{storm_start.month:02d}{storm_start.day:02d}_{duration_hours}hr_st{storm_type}_r{rank:03d}.dss"


@functools.lru_cache(maxsize=8)
def _transformer(source_crs: str, unit: str) -> Any:
    """Return the cached pyproj transformer from ``source_crs`` onto the storm-centre projection of ``unit``."""
    from pyproj import Transformer

    return Transformer.from_crs(source_crs, _unit_wkt(unit), always_xy=True)


def _unit_wkt(unit: str) -> str:
    """Return the projection of a storm-centre unit name."""
    if unit not in STORM_CENTER_UNITS:
        raise ValueError(f"unit must be one of {tuple(STORM_CENTER_UNITS)}; got {unit!r}.")
    return STORM_CENTER_UNITS[unit]


def storm_center_from_lonlat(longitude: float, latitude: float, *, unit: str
                             ) -> tuple[float, float]:
    """Project a storm centre from WGS84 longitude and latitude onto the HEC-HMS storm-centre projection.

    The transformation is storm-cloud-plugin's: ``pyproj.Transformer.from_crs("EPSG:4326", wkt,
    always_xy=True)`` onto ``ALBERS_US_SURVEY_FOOT_WKT`` (``unit="us-survey-foot"``) or onto
    stormhub's metre SHG projection (``unit="metre"``).

    Parameters
    ----------
    longitude : float
        Degrees east.
    latitude : float
        Degrees north.
    unit : {"us-survey-foot", "metre"}
        The storm-centre unit of the HEC-HMS model, required: storm-cloud catalogs are in US survey feet, the
        Duwamish model in metres (its storm centres are SHG coordinates); no default, so a wrong one is never silent.

    Returns
    -------
    tuple of float
        The easting and northing.

    Raises
    ------
    ValueError
        If ``unit`` is unknown or a coordinate is not finite.
    """
    lon, lat = float(longitude), float(latitude)
    if not all(abs(v) != float("inf") and v == v for v in (lon, lat)):
        raise ValueError(f"longitude and latitude must be finite; got {lon!r}, {lat!r}.")
    x, y = _transformer("EPSG:4326", unit).transform(lon, lat)
    return float(x), float(y)


@dataclass(frozen=True)
class GridRecord:
    """One grid of a Grid Manager file: a DSS record HEC-HMS reads as precipitation or temperature.

    Parameters
    ----------
    name : str
        The grid name (stormhub names it after the DSS file without ``.dss``).
    grid_type : str
        ``"Precipitation"``, ``"Temperature"`` or another HEC-HMS grid type.
    dss_file_name : str
        The DSS file, relative to the HEC-HMS project (``data/19790222_72hr_st1_r001.dss``).
    dss_pathname : str or None
        The DSS pathname of the first record (``/SHG4K/TRINITY/PRECIPITATION/22FEB1979:0000/22FEB1979:0100/AORC/``).
    storm_center_x, storm_center_y : float, optional
        The projected storm centre; both or neither.
    last_modified : datetime.datetime, optional
        This grid's modified date and time; the file's when omitted.
    data_source_type : str, default "External DSS"
        The HEC-HMS data source type.

    Raises
    ------
    ValueError
        If a text field is empty or holds a line break, or only one storm-centre coordinate is given.
    """

    name: str
    grid_type: str
    dss_file_name: str
    dss_pathname: str | None
    storm_center_x: float | None = None
    storm_center_y: float | None = None
    last_modified: datetime | None = None
    data_source_type: str = "External DSS"

    def __post_init__(self) -> None:
        """Check the fields."""
        for field_name in ("name", "grid_type", "dss_file_name", "data_source_type"):
            _require_line(getattr(self, field_name), field_name)
        if self.data_source_type == GEOTIFF_SOURCE:
            if self.dss_pathname is not None:
                raise ValueError("a GeoTIFF grid has a file (dss_file_name) and no DSS pathname.")
        else:
            _require_line(self.dss_pathname, "dss_pathname")
        if (self.storm_center_x is None) != (self.storm_center_y is None):
            raise ValueError("storm_center_x and storm_center_y must both be given or both be omitted.")
        if self.storm_center_x is not None:
            object.__setattr__(self, "storm_center_x", _finite(self.storm_center_x, "storm_center_x"))
            object.__setattr__(self, "storm_center_y", _finite(self.storm_center_y, "storm_center_y"))
        if self.last_modified is not None:
            _require_datetime(self.last_modified, "last_modified")


def _require_line(value: object, name: str) -> str:
    """Refuse a non-string, an empty string or one holding a line break."""
    if not isinstance(value, str):
        raise TypeError(f"{name} must be a string; got {type(value).__name__}.")
    if not value or "\n" in value or "\r" in value:
        raise ValueError(f"{name} must be a non-empty single line; got {value!r}.")
    return value


def _finite(value: object, name: str) -> float:
    """Return ``value`` as a finite float."""
    number = float(value)  # type: ignore[arg-type]
    if number != number or abs(number) == float("inf"):
        raise ValueError(f"{name} must be finite; got {number!r}.")
    return number


def write_grid_file(
    records: Iterable[GridRecord],
    *,
    manager_name: str,
    modified: datetime,
    schema: str = "hms-4.11",
    filepath_separator: str = "/",
    version: str | None = None,
    variant_name: str = "Variant-1",
    reference_height_units: str = "Meters",
    reference_height: float = 10.0,
    line_ending: str | None = None,
) -> str:
    """Write a HEC-HMS Grid Manager file for the given grids, in the order given.

    Parameters
    ----------
    records : iterable of GridRecord
        The grids, in file order (storm-cloud-plugin orders them by storm rank, precipitation before
        temperature).
    manager_name : str
        The Grid Manager name (storm-cloud-plugin uses the catalog id; HEC-HMS the project name).
    modified : datetime.datetime
        The modified date and time written on every grid that carries none of its own; supplied by the caller
        so the file is deterministic.
    schema : str, default "hms-4.11"
        ``"hms-4.11"`` (storm-cloud-plugin's verbose schema) or ``"hms-4.13"`` (the HEC-HMS 4.13 schema).
    filepath_separator : str, default "/"
        The ``Filepath Separator`` value (stormhub writes a backslash).
    version : str, optional
        The ``Version`` value; ``"4.11"`` or ``"4.13"`` after the schema.
    variant_name : str, default "Variant-1"
        The variant of the ``"hms-4.11"`` schema.
    reference_height_units : str, default "Meters"
        The ``Reference Height Units`` of the ``"hms-4.11"`` schema.
    reference_height : float, default 10.0
        The ``Reference Height`` of the ``"hms-4.11"`` schema, written as Python's float text.
    line_ending : str, optional
        ``"\\n"`` or ``"\\r\\n"``; LF for ``"hms-4.11"`` and CRLF for ``"hms-4.13"`` by default.

    Returns
    -------
    str
        The file text (write it with ``newline=""`` so the line endings stay as given).

    Raises
    ------
    ValueError
        If the schema or line ending is unknown, or a name holds a line break.
    """
    if schema not in GRID_SCHEMAS:
        raise ValueError(f"schema must be one of {GRID_SCHEMAS}; got {schema!r}.")
    _require_datetime(modified, "modified")
    _require_line(manager_name, "manager_name")
    _require_line(filepath_separator, "filepath_separator")
    _require_line(variant_name, "variant_name")
    _require_line(reference_height_units, "reference_height_units")
    newline = line_ending if line_ending is not None else ("\n" if schema == "hms-4.11" else "\r\n")
    if newline not in ("\n", "\r\n"):
        raise ValueError(f"line_ending must be '\\n' or '\\r\\n'; got {newline!r}.")
    items = list(records)
    for item in items:
        if not isinstance(item, GridRecord):
            raise TypeError(f"records must hold GridRecord values; got {type(item).__name__}.")
    if schema == "hms-4.11":
        return _write_hms_411(items, manager_name, modified, filepath_separator, version or "4.11", variant_name,
                              reference_height_units, float(reference_height), newline)
    return _write_hms_413(items, manager_name, modified, filepath_separator, version or "4.13", newline)


def _geotiff_block(record: GridRecord, date: str, time: str) -> list[str]:
    """The lines of a GeoTIFF grid block, in the order the live hms-runner bias-grid run used (its ``End`` excluded)."""
    return [f"Grid: {record.name}", f"{_INDENT}Grid Type: {record.grid_type}", f"{_INDENT}Last Modified Date: {date}",
            f"{_INDENT}Last Modified Time: {time}", f"{_INDENT}Data Source Type: {record.data_source_type}",
            f"{_INDENT}Filename: {record.dss_file_name}"]


def bias_grid_record(name: str, file_name: str, *, last_modified: datetime | None = None) -> GridRecord:
    """Return the Grid Manager record of a HEC-HMS bias grid: a ``Precipitation-Normal`` grid read from a GeoTIFF.

    The block is the one a live hms-runner run of the Duwamish model (HEC-HMS 4.13-beta.6) applied, with a synthetic
    bias grid at three placements:
    ``Grid: <name>``, ``Grid Type: Precipitation-Normal``, the modified date and time, ``Data Source Type: GeoTIFF``
    and ``Filename: <file>``. HEC-HMS then scales each 4-km cell of the moved raw storm by
    ``bias(destination) / bias(source)``, and hms-runner keeps a ``-Normal`` grid with the other grids. The
    meteorologic model names it (``stochastics.exports.hms_met.rewrite_met(..., bias_grid_name=)``).

    This is the ``hec_hms`` normalization route only (contracts Section 37): the storms exported are raw, and the file
    must be a GeoTIFF of the normal grid the catalog was divided by. The package writes no GeoTIFF;
    ``stochastics.normalization.require_bias_grid_file`` checks a staged file against the record. A catalog
    normalized by Stochastics (``applied_by`` ``stochastics``) gets no bias grid.

    Parameters
    ----------
    name : str
        The grid name, as the meteorologic model's ``Bias Grid Name``.
    file_name : str
        The GeoTIFF, relative to the HEC-HMS project (``data\\<file>.tif``).
    last_modified : datetime.datetime, optional
        The record's modified date and time; the file's when omitted.

    Returns
    -------
    GridRecord
        The record, for ``write_grid_file``.

    Raises
    ------
    ValueError
        If a name holds a line break or is empty.
    """
    return GridRecord(name, BIAS_GRID_TYPE, file_name, None, last_modified=last_modified,
                      data_source_type=GEOTIFF_SOURCE)


def _write_hms_411(records: Sequence[GridRecord], manager_name: str, modified: datetime, separator: str,
                   version: str, variant: str, height_units: str, height: float, newline: str) -> str:
    """storm-cloud-plugin's ``build_grid_file`` layout, line for line."""
    lines = [f"Grid Manager: {manager_name}", f"{_INDENT}Version: {version}",
             f"{_INDENT}Filepath Separator: {separator}", "End:", ""]
    for record in records:
        stamp = record.last_modified or modified
        date, time = hms_date_text(stamp), hms_time_text(stamp)
        if record.data_source_type == GEOTIFF_SOURCE:
            lines += [*_geotiff_block(record, date, time), "End:", ""]
            continue
        lines += [
            f"Grid: {record.name}",
            f"{_INDENT}Grid Type: {record.grid_type}",
            f"{_INDENT}Last Modified Date: {date}",
            f"{_INDENT}Last Modified Time: {time}",
            f"{_INDENT}Reference Height Units: {height_units}",
            f"{_INDENT}Reference Height: {height!r}",
            f"{_INDENT}Data Source Type: {record.data_source_type}",
            f"{_INDENT}Variant: {variant}",
            f"{_VARIANT_INDENT}Last Variant Modified Date: {date}",
            f"{_VARIANT_INDENT}Last Variant Modified Time: {time}",
            f"{_VARIANT_INDENT}Default Variant: Yes",
            f"{_VARIANT_INDENT}DSS File Name: {record.dss_file_name}",
            f"{_VARIANT_INDENT}DSS Pathname: {record.dss_pathname}",
            f"{_INDENT}End Variant: {variant}",
            f"{_INDENT}Use Lookup Table: No",
        ]
        if record.storm_center_x is not None:
            lines += [f"{_INDENT}Storm Center X: {record.storm_center_x!r}",
                      f"{_INDENT}Storm Center Y: {record.storm_center_y!r}"]
        lines += ["End:", ""]
    return "".join(line + newline for line in lines)


def _write_hms_413(records: Sequence[GridRecord], manager_name: str, modified: datetime, separator: str,
                   version: str, newline: str) -> str:
    """The HEC-HMS 4.13 layout: blocks joined by one blank line, no line break after the last block."""
    blocks = [[f"Grid Manager: {manager_name}", f"{_INDENT}Grid Manager: {manager_name}",
               f"{_INDENT}Version: {version}", f"{_INDENT}Filepath Separator: {separator}", "End: "]]
    for record in records:
        stamp = record.last_modified or modified
        if record.data_source_type == GEOTIFF_SOURCE:
            blocks.append([*_geotiff_block(record, hms_date_text(stamp), hms_time_text(stamp)), "End: "])
            continue
        block = [f"Grid: {record.name}", f"{_INDENT}Grid: {record.name}", f"{_INDENT}Grid Type: {record.grid_type}",
                 f"{_INDENT}Last Modified Date: {hms_date_text(stamp)}",
                 f"{_INDENT}Last Modified Time: {hms_time_text(stamp)}"]
        if record.storm_center_x is not None:
            block += [f"{_INDENT}Storm Center X: {java_double_text(record.storm_center_x)}",
                      f"{_INDENT}Storm Center Y: {java_double_text(record.storm_center_y)}"]  # type: ignore[arg-type]
        block += [f"{_INDENT}Data Source Type: {record.data_source_type}", f"{_INDENT}Filename: {record.dss_file_name}",
                  f"{_INDENT}Pathname: {record.dss_pathname}", "End: "]
        blocks.append(block)
    return (newline + newline).join(newline.join(block) for block in blocks)


# -- the storm grids hms-runner keeps ----------------------------------------------------------------------------

def runner_grid_name(storm_name: str) -> str:
    """Return the grid name hms-runner looks for: the storm name with every ``st`` upper-cased.

    hms-runner 6ebfd39 builds ``modifiedStormName = stormName.replace("st", "ST")`` (Java's ``String.replace``,
    every occurrence) and keeps the precipitation and temperature grids whose ``Grid:`` line contains it
    (``ComputeSimulationAllPlacementsAction.java:190``, ``model/GridFileManager.java``); it writes the unmodified
    name into the meteorologic model.

    Parameters
    ----------
    storm_name : str
        The storm name: the storms-table ``storm_path`` without ``.dss``.

    Returns
    -------
    str
        The name with ``st`` replaced by ``ST`` everywhere.

    Raises
    ------
    ValueError
        If the name is empty or holds a line break.

    Examples
    --------
    >>> runner_grid_name("19790222_72hr_st1_r001")
    '19790222_72hr_ST1_r001'
    """
    return _require_line(storm_name, "storm_name").replace("st", "ST")


def storm_grid_records(
    storm_names: Sequence[str],
    *,
    precipitation_pathnames: Sequence[str],
    storm_centers: Sequence[tuple[float, float]],
    temperature_pathnames: Sequence[str] | None = None,
    name_form: str = "hms-runner",
    dss_directory: str = "data",
    last_modified: datetime | None = None,
) -> tuple[GridRecord, ...]:
    """Return the Grid Manager records of storms as hms-runner reads them: a precipitation and a temperature grid each.

    hms-runner keeps, for the storm it runs, the precipitation and temperature grids whose name contains the storm
    name, and its meteorologic model must hold exactly one gridded temperature block, so every storm needs a
    temperature grid under its own name. Each storm gives a ``Precipitation`` record carrying its storm centre, then
    (with ``temperature_pathnames``) a ``Temperature`` record without one, both naming the storm's DSS file
    ``<dss_directory>/<storm name>.dss``, the copy hms-runner makes (``ComputeSimulationAllPlacementsAction.java:189-194``).
    hms-runner upper-cases every ``st`` in that copy's name and in its grid filter, but not in the meteorologic
    model, so a storm name holding ``st`` breaks the match; ``name_form="hms-runner"`` refuses one
    (``runner_grid_name`` shows the runner's form). ``stochastics.exports.dss.event_storm_name`` (one storm per
    event) gives names without it. A v1 storm holds its
    AORC temperature in its file (``stochastics.exports.dss.export_storm``); a v2 event holds its own lapse-adjusted
    temperature (``stochastics.exports.dss.export_event``).

    Write the records with ``write_grid_file(..., schema="hms-4.13")`` for hms-runner. The runner overwrites the
    file's first two lines with the manager name, and that schema's line 1 already is the manager name repeated;
    ``"hms-4.11"`` would lose its ``Version`` line.

    Because hms-runner selects by substring, a storm name that another contains would take that storm's grids too;
    such a set of names is refused (``event_storm_name`` uses a fixed width for this reason).

    Parameters
    ----------
    storm_names : sequence of str
        The storm names: each storms-table ``storm_path`` without ``.dss``.
    precipitation_pathnames : sequence of str
        The DSS pathname of each storm's first precipitation record.
    storm_centers : sequence of tuple of float
        Each storm's projected ``(x, y)`` centre, in the unit of the model's storm centres.
    temperature_pathnames : sequence of str, optional
        The DSS pathname of each storm's first temperature record; without it no temperature grid is written.
    name_form : {"hms-runner", "as-given"}, default "hms-runner"
        Name each grid and its DSS file after the storm. ``"hms-runner"`` refuses a name holding ``st``, the rule the
        live Duwamish runs confirmed; ``"as-given"`` takes any name (for a consumer other than hms-runner).
    dss_directory : str, default "data"
        The folder of the DSS files, relative to the HEC-HMS project (hms-runner copies them to ``data``).
    last_modified : datetime.datetime, optional
        The modified date and time of every record; the file's when omitted.

    Returns
    -------
    tuple of GridRecord
        The records, storm by storm, precipitation before temperature.

    Raises
    ------
    ValueError
        If the sequences differ in length, a storm centre is not a pair, ``name_form`` is unknown, one storm
        name contains another, or (``"hms-runner"``) a name holds ``st``.
    """
    if name_form not in GRID_NAME_FORMS:
        raise ValueError(f"name_form must be one of {GRID_NAME_FORMS}; got {name_form!r}.")
    names = [_require_line(name, "storm_names") for name in storm_names]
    directory = _require_line(dss_directory, "dss_directory").rstrip("/")
    columns = {"precipitation_pathnames": precipitation_pathnames, "storm_centers": storm_centers}
    if temperature_pathnames is not None:
        columns["temperature_pathnames"] = temperature_pathnames
    for label, values in columns.items():
        if len(values) != len(names):
            raise ValueError(f"{label} holds {len(values)} entries for {len(names)} storms.")
    if name_form == "hms-runner":
        holding = [name for name in names if "st" in name]
        if holding:
            raise ValueError(f"storm name {holding[0]!r} holds 'st': hms-runner upper-cases it in its copy of the "
                             "DSS file only, so the grids and the file it runs would not match. Name storms with "
                             "stochastics.exports.dss.event_storm_name.")
    grid_names = list(names)
    ordered = sorted(range(len(grid_names)), key=lambda index: len(grid_names[index]))
    for position, shorter in enumerate(ordered):
        for longer in ordered[position + 1:]:
            if grid_names[shorter] in grid_names[longer]:
                raise ValueError(f"storm name {grid_names[longer]!r} contains {grid_names[shorter]!r}: hms-runner "
                                 "selects grids by substring and would give one storm the other's grids.")
    records: list[GridRecord] = []
    for index, name in enumerate(grid_names):
        center = tuple(storm_centers[index])
        if len(center) != 2:
            raise ValueError(f"storm_centers[{index}] must be an (x, y) pair; got {storm_centers[index]!r}.")
        dss_file = f"{directory}/{name}.dss"
        records.append(GridRecord(name, "Precipitation", dss_file, precipitation_pathnames[index],
                                  storm_center_x=center[0], storm_center_y=center[1], last_modified=last_modified))
        if temperature_pathnames is not None:
            records.append(GridRecord(name, "Temperature", dss_file, temperature_pathnames[index],
                                      last_modified=last_modified))
    return tuple(records)


# -- hms-mutator's reader and per-event writer -------------------------------------------------------------------

_GRID_START = "Grid: "
_GRID_END = "End:"
_GRID_TYPE = "     Grid Type: "
_DSS_PATHNAME = "       DSS Pathname: "
_DSS_FILE_NAME = "       DSS File Name: "
_CENTER_X = "     Storm Center X: "
_CENTER_Y = "     Storm Center Y: "


@dataclass(frozen=True)
class GridEvent:
    """A precipitation grid hms-mutator reads from a ``.grid`` file: one storm it can transpose.

    Parameters
    ----------
    name : str
        The grid name: the ``Grid:`` line without its ``"Grid: "`` prefix.
    start_text : str
        The start of the first DSS record (``DDMMMYYYY:HHMM``, part D of the pathname), with a ``2400`` hour
        read as ``2359`` as hms-mutator does.
    storm_center_x, storm_center_y : float
        The storm centre of the grid.
    lines : tuple of str
        The grid's lines, without line endings, as hms-mutator holds them.
    """

    name: str
    start_text: str
    storm_center_x: float
    storm_center_y: float
    lines: tuple[str, ...]


@dataclass(frozen=True)
class _ParsedGrid:
    """A ``.grid`` file split the way hms-mutator splits it."""

    other_lines: tuple[str, ...]
    events: tuple[GridEvent, ...]
    temperatures: tuple[tuple[str, tuple[str, ...]], ...]


def _go_float(text: str) -> float | None:
    """Parse a storm-centre value as Go's ``strconv.ParseFloat`` accepts it in a decimal file, else None."""
    if not text or text != text.strip() or "_" in text:
        return None
    try:
        return float(text)
    except ValueError:
        return None


def _parse_grid(text: str) -> _ParsedGrid:
    """hms-mutator's ``ReadGrid``, statement for statement, with prefix trims where Go trims a character set."""
    if any(line.startswith(_INDENT + _GRID_START) or line.startswith(_INDENT + "Filename: ")
           for line in text.replace("\r", "").split("\n")):
        raise ValueError("the .grid uses the HEC-HMS 4.13 schema; hms-mutator reads the hms-4.11 schema only.")
    other: list[str] = []
    events: list[GridEvent] = []
    temperatures: list[tuple[str, tuple[str, ...]]] = []
    grid_found = is_precipitation = is_temperature = found_x = found_y = False
    name = start = ""
    center_x = center_y = 0.0
    precipitation_lines: list[str] = []
    temperature_lines: list[str] = []
    for raw in text.split("\n"):
        line = raw.replace("\r", "")
        if line == "":
            continue
        if _GRID_START in line:
            grid_found = True
            name = line.removeprefix(_GRID_START)
            is_precipitation = is_temperature = False
            start, center_x, center_y = "", 0.0, 0.0
            precipitation_lines, temperature_lines = [line], [line]
        if _GRID_TYPE in line:
            grid_type = line.removeprefix(_GRID_TYPE)
            if grid_type == "Precipitation":
                is_precipitation, found_x, found_y = True, False, False
                other.pop()
            if grid_type == "Temperature":
                is_temperature = True
                other.pop()
        if grid_found:
            if is_precipitation:
                if _CENTER_X in line:
                    value = _go_float(line.removeprefix(_CENTER_X))
                    found_x = value is not None
                    center_x = value if value is not None else center_x
                if _CENTER_Y in line:
                    value = _go_float(line.removeprefix(_CENTER_Y))
                    found_y = value is not None
                    center_y = value if value is not None else center_y
                precipitation_lines.append(line)
            elif is_temperature:
                temperature_lines.append(line)
            else:
                other.append(line)
        else:
            other.append(line)
        if _GRID_END in line and grid_found:
            grid_found = False
            if is_precipitation and found_x and found_y:
                events.append(GridEvent(name, start, center_x, center_y, tuple(precipitation_lines)))
            elif is_temperature:
                temperatures.append((name, tuple(temperature_lines)))
        if _DSS_PATHNAME in line:
            parts = line.removeprefix(_DSS_PATHNAME).split("/")
            if len(parts) < 5:
                raise ValueError(f"DSS pathname line has no part D: {line!r}.")
            start = parts[4].replace("2400", "2359", 1) if "2400" in parts[4] else parts[4]
    if not events:
        raise ValueError("found no grids with x and y centers specified, please specify storm centers for "
                         "transposition")
    return _ParsedGrid(tuple(other), tuple(events), tuple(temperatures))


def read_grid_events(text: str) -> tuple[GridEvent, ...]:
    """Read the precipitation grids hms-mutator can transpose from a ``.grid`` file, in file order.

    A grid counts when its ``Grid Type`` is ``Precipitation`` and it carries a storm centre that parses as a
    number; hms-mutator's ``SelectEventByIndex`` numbers these from 1.

    Parameters
    ----------
    text : str
        The ``.grid`` file text (LF or CRLF).

    Returns
    -------
    tuple of GridEvent
        The events.

    Raises
    ------
    ValueError
        If no precipitation grid carries a storm centre.
    """
    return _parse_grid(text).events


def write_event_grid(text: str, *, event_name: str | None = None, event_number: int | None = None,
                     storm_name: str = "Storm") -> str:
    """Write hms-mutator's single-event ``.grid``: the catalog file reduced to one precipitation grid.

    The output is hms-mutator's ``GridFile.ToBytes`` after ``UpdateDSSFile(storm_name)`` on the selected
    precipitation grid and its temperature grid: every line that is not part of a precipitation or
    temperature grid (the manager block and grids of other types, in file order, blank lines dropped, ``End:``
    lines followed by a blank line), then the selected grid with its ``DSS File Name`` set to
    ``data/<storm_name>.dss``, then its temperature grid, with the same DSS file: the temperature grid of the
    same name, or else (hms-mutator's rule) the first one whose name the selected name contains. Every line ends in CRLF; other precipitation and temperature grids are left out.

    hms-mutator strips the ``Grid:``, ``Grid Type:``, storm-centre and pathname keys with ``strings.TrimLeft``,
    which removes a set of characters rather than a prefix: a grid named ``dec_2013`` reads as ``ec_2013``, and
    ``Temperature`` reads as ``mperature``, so it never recognizes a temperature grid and copies every one of
    them, with its own DSS file, among the other lines. This writer strips the prefixes, as the keys intend;
    for a catalog without temperature grids (and with names that survive the trim) the bytes are hms-mutator's.
    The HEC-HMS 4.13 schema, which hms-mutator does not read, is refused.

    Parameters
    ----------
    text : str
        The catalog ``.grid`` text.
    event_name : str, optional
        The grid name to select (the first match); exactly one of ``event_name`` and ``event_number``.
    event_number : int, optional
        The 1-based position among ``read_grid_events(text)`` (hms-mutator's ``SelectEventByIndex``).
    storm_name : str, default "Storm"
        The DSS file stem the event's grid points to.

    Returns
    -------
    str
        The event ``.grid`` text.

    Raises
    ------
    ValueError
        If the selection is missing, ambiguous or matches no event.
    """
    if (event_name is None) == (event_number is None):
        raise ValueError("give exactly one of event_name and event_number.")
    _require_line(storm_name, "storm_name")
    parsed = _parse_grid(text)
    if event_number is not None:
        if not 1 <= int(event_number) <= len(parsed.events):
            raise ValueError(f"event_number must be in [1, {len(parsed.events)}]; got {event_number}.")
        event = parsed.events[int(event_number) - 1]
    else:
        matches = [candidate for candidate in parsed.events if candidate.name == event_name]
        if not matches:
            raise ValueError(f"no precipitation grid with a storm centre is named {event_name!r}.")
        event = matches[0]
    # An exact name match first: hms-mutator's substring rule alone gives the storm ranked r1000 the
    # temperature grid of an earlier r100 storm of the same start date.
    temperature: tuple[str, ...] = ()
    for temperature_name, temperature_lines in parsed.temperatures:
        if temperature_name == event.name:
            temperature = temperature_lines
            break
    else:
        for temperature_name, temperature_lines in parsed.temperatures:
            if temperature_name in event.name:
                temperature = temperature_lines
                break
    out: list[str] = []
    for line in parsed.other_lines:
        out.append(line + ("\r\n" if line == _GRID_END else "") + "\r\n")
    replacement = f"{_DSS_FILE_NAME}data/{storm_name}.dss"
    for lines in (event.lines, temperature):
        for line in lines:
            out.append((replacement if _DSS_FILE_NAME in line else line) + "\r\n")
    return "".join(out)


def grid_start_datetime(start_text: str) -> datetime:
    """Parse the ``DDMMMYYYY:HHMM`` start of a DSS record (English month abbreviation, any case).

    An hour of ``24`` is midnight at the end of the day, the HEC-DSS convention.

    Parameters
    ----------
    start_text : str
        The text, such as ``GridEvent.start_text``.

    Returns
    -------
    datetime.datetime
        The naive start.

    Raises
    ------
    ValueError
        If the text is not of that form.
    """
    text = str(start_text)
    if len(text) != 14 or text[9] != ":" or not (text[:2] + text[5:9] + text[10:]).isdigit():
        raise ValueError(f"start_text must be DDMMMYYYY:HHMM; got {start_text!r}.")
    month = _MONTH_ABBREVIATIONS.get(text[2:5].upper())
    if month is None:
        raise ValueError(f"start_text has an unknown month: {start_text!r}.")
    hour, minute = int(text[10:12]), int(text[12:14])
    day = datetime(int(text[5:9]), month, int(text[:2]))
    if hour == 24 and minute == 0:
        return day + timedelta(days=1)
    return day.replace(hour=hour, minute=minute)
