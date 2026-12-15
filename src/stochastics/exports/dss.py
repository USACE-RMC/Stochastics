"""Write HEC-DSS precipitation, temperature and flow: SHG storm grids, sub-basin gage series, flow series.

Three record families are written through ``hecdss`` (the ``catalogs`` extra):

- **SHG storm grids** (``stochastics.forcing.dss-export`` 1.0, Section 11.1 of the data
  contracts): one gridded record per hourly stamp on 4-km cells of the Standard Hydrologic Grid,
  exactly as a stormhub 0.5.0 build writes them (``stormhub.met.zarr_to_dss.noaa_zarr_to_dss``,
  run by the storm-cloud ``convert-to-dss`` action): precipitation as ``PER-CUM`` millimetres and
  AORC 2-m air temperature as ``INST-VAL`` degrees Celsius, in that order, with stormhub's
  pathnames, grid header, null handling and header statistics. ``ShgGrids`` holds one variable of
  one storm on its SHG cells, ``grids_from_extracted_storm`` builds the precipitation grids from a
  block of ``stochastics.gridded.mirror.extract``, ``grids_from_catalog_storm`` from a catalog storm whose
  depths are AORC counts (a storm read on demand from a compressed blob, no AORC chunk read), and
  ``grids_from_extracted_temperature`` the temperature grids from a field of the same module, ``write_grids``
  writes records into one file
  and ``export_storm`` writes one storm with storm-cloud's file names (the default) or in the
  ``flat`` or ``stormhub-tree`` layout of the contract. Temperature belongs to the same storm and
  placement as precipitation and shares its grid definition; ``export_storm`` writes it for the
  precipitation block's steps only.
- **Transposed temperature grids**: ``write_transposed_temperature_grids`` writes each storm-transposition
  event's daily-mean temperature on the watershed's SHG cells, read at the event's placement and adjusted cell
  by cell for elevation with a lapse rate (HEC-HMS Gridded Temperature applies no such adjustment), as
  ``PER-AVER`` ``DEG C`` records, one per event and day.
- **Sub-basin gage series** (the ``hms-gage-dss`` materialization profile): one regular time
  series per sub-basin, the records that an HEC-HMS precipitation or temperature gage reads
  (``PRECIP-INC`` ``PER-CUM``, ``TEMPERATURE`` ``INST-VAL``), written by ``write_gage_series`` from
  arrays the caller supplies, for example transposed hyetographs from
  ``stochastics.transposition.kernels.ResponseKernels.write_transposed_hyetograph``.
- **Flow series** (the ``hms-flow-gage-dss`` materialization profile): one regular ``FLOW`` time series
  per location, the records that an HEC-HMS flow gage reads for a source element (inflow), written by
  ``write_flow_series`` as ``INST-VAL`` values at each step start, the convention of HEC-HMS's own flow
  gages and of prepared hydrographs, or as ``PER-AVER`` step means stamped at each step end, for
  records of step means. Examples are the scaled inflow hydrograph of a volume-frequency event
  (``stochastics.apply.hydrograph.write_volume_event``) and the flow series of an inflow record that a
  chain recipe gathers (``stochastics.apply.chains.gather_chain``). ``flow_stamps`` and
  ``flow_series_window`` give the stamps and the time window a gage definition
  (``stochastics.exports.hms_gage``) and a control specification name.

The module formats and converts units; it samples nothing and never regrids. The SHG cells come
from the caller: ``stochastics.gridded.mirror.extract`` gathers them through a sampling map that
records the nearest-neighbour reprojection of a stormhub build, so no warp is computed here.

Bit compatibility with stormhub
-------------------------------
stormhub hands ``hecdss`` 0.1.29 a binary64 grid per stamp: the decoded AORC field
``k * 0.10000000149011612`` copied onto the SHG cells, NaN where a cell has no data, and for
temperature that field minus 273.15. hecdss 0.1.29 computes the header statistics over the
binary64 grid (``nanmax``, ``nanmin``, ``nanmean`` and a range-limit table), replaces NaN with
the DSS undefined value ``-3.4028234663852886e38`` and stores binary32 cells; a grid without any
data makes it raise, which ends the stormhub storm there. Later hecdss releases replace NaN with
the null value 0 instead, so this module sets every header field itself and passes the cells with
NaN already replaced: the records equal stormhub's whichever hecdss release (0.1.29 or later)
writes them. The arithmetic beyond copying is the unit conversion (``- 273.15``) and the header
statistics, both reproduced operation for operation.
"""

from __future__ import annotations

import datetime
import math
import operator
import os
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from stochastics.gridded.conventions import SCALE_FACTOR
from stochastics.exports.hms_grid import grid_start_datetime
from stochastics.exports.stac import ExportFile, StormItem, storm_item_document, write_storm_item

__all__ = [
    "DSS_UNDEFINED",
    "EventDssRecords",
    "FLOW_DATA_TYPES",
    "FLOW_UNITS",
    "GAGE_VARIABLES",
    "GRID_VARIABLES",
    "LAYOUTS",
    "SHG_CELL_SIZE",
    "SHG_WKT",
    "ShgGrids",
    "catalog_storm_name",
    "event_storm_name",
    "export_event",
    "export_storm",
    "flow_pathname",
    "flow_series_window",
    "flow_stamps",
    "gage_pathname",
    "grid_pathname",
    "grids_from_catalog_storm",
    "grids_from_extracted_storm",
    "grids_from_extracted_temperature",
    "no_data_cells",
    "storm_file_name",
    "storm_grid_start",
    "storm_stamps",
    "write_flow_series",
    "write_gage_series",
    "write_grids",
    "write_transposed_temperature_grids",
]

LAYOUTS = ("storm-cloud", "flat", "stormhub-tree")
"""Directory layouts of ``export_storm``: storm-cloud's file names (the default), and the two layouts of
the ``stochastics.forcing.dss-export`` 1.0 contract, ``<YYYYMMDD>.dss`` files or stormhub's rank tree."""

GRID_VARIABLES = ("precipitation", "temperature")
"""Variables of SHG grids, in the order a stormhub build writes them."""

GAGE_VARIABLES = ("precipitation", "temperature", "flow")
"""Variables of ``write_gage_series``; flow delegates to the dedicated ``write_flow_series`` contract."""

FLOW_DATA_TYPES = ("INST-VAL", "PER-AVER")
"""DSS data types of flow series: instantaneous values (HEC-HMS's own flow gages) or step means."""

FLOW_UNITS = {"cfs": "CFS", "m3/s": "M3/S"}
"""The DSS unit label of each flow unit label, the labels HEC-HMS writes for flow gages."""

SHG_CELL_SIZE = 4000.0
"""Cell size of the SHG storm grids, in metres."""

SHG_WKT = ('PROJCS["USA_Contiguous_Albers_Equal_Area_Conic_USGS_version",GEOGCS["GCS_North_American_1983",'
           'DATUM["D_North_American_1983",SPHEROID["GRS_1980",6378137.0,298.257222101]],PRIMEM["Greenwich",0.0],'
           'UNIT["Degree",0.0174532925199433]],PROJECTION["Albers"],PARAMETER["False_Easting",0.0],'
           'PARAMETER["False_Northing",0.0],PARAMETER["Central_Meridian",-96.0],PARAMETER["Standard_Parallel_1",29.5],'
           'PARAMETER["Standard_Parallel_2",45.5],PARAMETER["Latitude_Of_Origin",23.0],UNIT["Meter",1.0]]')
"""Spatial reference text of every SHG record: stormhub's WKT of NAD83 / Conus Albers (EPSG:5070)."""

DSS_UNDEFINED = -3.4028234663852886e38
"""The DSS undefined value, the most negative binary32 number, stored in cells without data."""

_HOUR = datetime.timedelta(hours=1)
_MONTHS = ("JAN", "FEB", "MAR", "APR", "MAY", "JUN", "JUL", "AUG", "SEP", "OCT", "NOV", "DEC")
_KELVIN_OFFSET = 273.15
_MM_PER_INCH = 25.4
_ALBERS_WITH_TIME_REFERENCE = 420
_PER_CUM, _INST_VAL = 1, 2
_MAX_RANGE_LIMITS = 15
# Per variable: the C part, the DSS data type code, and the units of the SHG records.
_GRID_RECORDS = {"precipitation": ("PRECIPITATION", _PER_CUM, "MM"),
                 "temperature": ("TEMPERATURE", _INST_VAL, "DEG C")}
_GRID_INPUT_UNITS = {"precipitation": "mm", "temperature": "K"}
_GAGE_RECORDS = {"precipitation": ("PRECIP-INC", "PER-CUM"), "temperature": ("TEMPERATURE", "INST-VAL")}
_GAGE_UNITS = {"precipitation": {"mm": ("MM", "IN"), "in": ("MM", "IN")},
               "temperature": {"K": ("DEG C", "DEG F"), "DEG C": ("DEG C", "DEG F")}}
_GAGE_INTERVAL_HOURS = (1, 2, 3, 4, 6, 8, 12)
# The DSS regular intervals of flow series, in minutes, from one minute to one day.
_FLOW_INTERVAL_MINUTES = (1, 2, 3, 4, 5, 6, 10, 12, 15, 20, 30, 60, 120, 180, 240, 360, 480, 720, 1440)


def _integer(value: object, name: str, minimum: int | None = None) -> int:
    """Return an integer that is not a boolean and is at least ``minimum``, or raise ValueError naming it."""
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(f"{name} must be an integer; got {value!r}.")
    try:
        number = operator.index(value)
    except TypeError:
        raise ValueError(f"{name} must be an integer; got {value!r}.") from None
    if minimum is not None and number < minimum:
        raise ValueError(f"{name} must be at least {minimum}; got {number}.")
    return number


def _whole_hours(value: object, name: str) -> int:
    """Return a whole number of hours given as an integer or a whole-valued finite float, or raise ValueError naming it."""
    if isinstance(value, (float, np.floating)) and not isinstance(value, (bool, np.bool_)):
        if not math.isfinite(value) or value != math.floor(value):
            raise ValueError(f"{name} must be a whole number of hours; got {value!r}.")
        return int(value)
    return _integer(value, name)


def _whole_hour(value: object, name: str) -> datetime.datetime:
    """Return a naive whole-hour ``datetime.datetime`` from a datetime or ``numpy.datetime64``, or raise."""
    if isinstance(value, np.datetime64):
        if np.isnat(value):
            raise ValueError(f"{name} must not be NaT.")
        seconds = value.astype("datetime64[s]")
        if seconds != value:
            raise ValueError(f"{name} must be a whole hour; got {value!r}.")
        value = seconds.astype(datetime.datetime)
    if not isinstance(value, datetime.datetime):
        raise ValueError(f"{name} must be a datetime.datetime or numpy.datetime64; got {type(value).__name__}.")
    if value.tzinfo is not None:
        raise ValueError(f"{name} must be a naive UTC time; got {value!r}.")
    if value.minute or value.second or value.microsecond:
        raise ValueError(f"{name} must be a whole hour; got {value!r}.")
    return value


def _part(text: object, name: str, *, allow_empty: bool = False) -> str:
    """Return a DSS pathname part, or raise ValueError when it is not a string, is empty, or holds a slash."""
    if not isinstance(text, str):
        raise ValueError(f"{name} must be a string; got {type(text).__name__}.")
    if not text and not allow_empty:
        raise ValueError(f"{name} must not be empty.")
    if "/" in text:
        raise ValueError(f"{name} must not contain '/', the DSS pathname separator; got {text!r}.")
    return text


def _dss_time(stamp: datetime.datetime) -> str:
    """Return ``ddMMMyyyy:HHMM`` in upper case, with English month names whatever the locale."""
    return f"{stamp.day:02d}{_MONTHS[stamp.month - 1]}{stamp.year:04d}:{stamp.hour:02d}{stamp.minute:02d}"


def _dss_end_of_day(day: datetime.datetime) -> str:
    """Return ``ddMMMyyyy:2400`` for a day, DSS's label of the instant that ends it."""
    return f"{day.day:02d}{_MONTHS[day.month - 1]}{day.year:04d}:2400"


def grid_pathname(variable: str, stamp: datetime.datetime | np.datetime64, area_name: str, *,
                  cell_size_km: int = 4, version: str = "AORC") -> str:
    """Return the DSS pathname of one SHG grid record, as a stormhub build writes it.

    The pathname is ``/SHG<cell_size_km>K/<AREA>/<C>/<D>/<E>/<VERSION>/`` with the area name and the
    version in upper case. A precipitation record (``C`` = ``PRECIPITATION``) accumulates the hour
    that ends at ``stamp``: ``D`` is ``stamp - 1 h`` and ``E`` is ``stamp``, written
    ``ddMMMyyyy:2400`` on the previous day when ``stamp`` is midnight. A temperature record
    (``C`` = ``TEMPERATURE``) is the instant ``stamp``: ``D`` is ``stamp`` (midnight written as
    ``2400`` of the previous day) and ``E`` is empty.

    Parameters
    ----------
    variable : {"precipitation", "temperature"}
        The gridded variable.
    stamp : datetime.datetime or numpy.datetime64
        The AORC stamp of the grid, a naive UTC whole hour.
    area_name : str
        The area name, the B part before it is put in upper case; stormhub passes the catalog
        identifier. It must not contain ``/``.
    cell_size_km : int, default 4
        The cell size in kilometres, which names the A part.
    version : str, default "AORC"
        The F part before it is put in upper case.

    Returns
    -------
    str
        The pathname.

    Raises
    ------
    ValueError
        If ``variable`` is not a grid variable, ``stamp`` is not a naive whole hour, a part is
        empty or contains ``/``, or ``cell_size_km`` is not a positive integer.

    Examples
    --------
    >>> import datetime
    >>> grid_pathname("precipitation", datetime.datetime(2016, 1, 1), "Trinity")
    '/SHG4K/TRINITY/PRECIPITATION/31DEC2015:2300/31DEC2015:2400/AORC/'
    >>> grid_pathname("temperature", datetime.datetime(2016, 1, 1), "Trinity")
    '/SHG4K/TRINITY/TEMPERATURE/31DEC2015:2400//AORC/'
    """
    if variable not in GRID_VARIABLES:
        raise ValueError(f"variable must be one of {GRID_VARIABLES}; got {variable!r}.")
    moment = _whole_hour(stamp, "stamp")
    size = _integer(cell_size_km, "cell_size_km", 1)
    area = _part(area_name, "area_name").upper()
    label = _part(version, "version").upper()
    midnight = moment.hour == 0
    if variable == "precipitation":
        begin = moment - _HOUR
        start, end = _dss_time(begin), _dss_end_of_day(begin) if midnight else _dss_time(moment)
    else:
        start = _dss_end_of_day(moment - datetime.timedelta(days=1)) if midnight else _dss_time(moment)
        end = ""
    return f"/SHG{size}K/{area}/{_GRID_RECORDS[variable][0]}/{start}/{end}/{label}/"


def storm_stamps(window_start: datetime.datetime | np.datetime64, steps: int) -> tuple[datetime.datetime, ...]:
    """Return the AORC stamps of a storm's hourly records: ``window_start + (t + 1) h`` for each step ``t``.

    The record of step ``t`` accumulates the hour that ends at its stamp, so the first stamp is one hour after
    the window start (the time ``grid_pathname`` takes for the first precipitation record).

    Parameters
    ----------
    window_start : datetime.datetime or numpy.datetime64
        The storm's window start, a naive UTC whole hour.
    steps : int
        The number of hourly steps, not negative.

    Returns
    -------
    tuple of datetime.datetime
        The stamps, in step order.

    Raises
    ------
    ValueError
        If ``window_start`` is not a naive whole hour or ``steps`` is not a non-negative integer.
    """
    start = _whole_hour(window_start, "window_start")
    count = _integer(steps, "steps", 0)
    return tuple(start + (step + 1) * _HOUR for step in range(count))


def storm_grid_start(window_start: datetime.datetime | np.datetime64) -> datetime.datetime:
    """Return the grid start of a storm's DSS records: the start of its first precipitation record.

    The start is part D of the first record's pathname (``grid_pathname`` of the first ``storm_stamps``) read
    back with ``stochastics.exports.hms_grid.grid_start_datetime``, the grid start that
    ``stochastics.exports.hms_met.time_shift_minutes`` takes; for a whole-hour window start it is the window
    start itself.

    Parameters
    ----------
    window_start : datetime.datetime or numpy.datetime64
        The storm's window start, a naive UTC whole hour.

    Returns
    -------
    datetime.datetime
        The naive grid start.

    Raises
    ------
    ValueError
        If ``window_start`` is not a naive whole hour.
    """
    first = storm_stamps(window_start, 1)[0]
    return grid_start_datetime(grid_pathname("precipitation", first, "STORM").split("/")[4])


@dataclass(frozen=True, eq=False)
class ShgGrids:
    """One variable of one storm on 4-km SHG cells, ready to be written as DSS grid records.

    ``values[t, r, c]`` belongs to stamp ``window_start + (t + 1) h``, output row ``r`` counted from
    the south edge and output column ``c``; the lower-left cell is SHG cell
    ``(lower_left_x, lower_left_y)``. Precipitation is the depth of the hour ending at the stamp
    in millimetres, temperature the 2-m air temperature at the stamp in kelvin, each the binary64
    decoded AORC value ``k * 0.10000000149011612`` of the source cell that the SHG cell samples,
    and NaN where the cell has no data. The array is stored as a read-only binary64 copy.

    Parameters
    ----------
    variable : {"precipitation", "temperature"}
        The gridded variable.
    window_start : datetime.datetime or numpy.datetime64
        The storm window start ``S``, a naive UTC whole hour; the first stamp is ``S + 1 h``.
        Stored as ``datetime.datetime``.
    values : numpy.ndarray
        Real array of shape ``(steps, rows, columns)``, no dimension empty, holding finite values
        or NaN: precipitation in millimetres, not negative; temperature in kelvin, positive.
    lower_left_x : int
        SHG column index of the lower-left cell.
    lower_left_y : int
        SHG row index of the lower-left cell.

    Raises
    ------
    ValueError
        If a field has the wrong type or shape or violates the constraints above.
    """

    variable: str
    window_start: datetime.datetime
    values: np.ndarray
    lower_left_x: int
    lower_left_y: int

    def __post_init__(self) -> None:
        """Validate the fields and store the values as a read-only binary64 copy."""
        if self.variable not in GRID_VARIABLES:
            raise ValueError(f"variable must be one of {GRID_VARIABLES}; got {self.variable!r}.")
        object.__setattr__(self, "window_start", _whole_hour(self.window_start, "window_start"))
        array = np.asarray(self.values)
        if array.ndim != 3 or min(array.shape) < 1 or array.dtype.kind not in "iuf":
            raise ValueError(f"values must be a real array of shape (steps, rows, columns) with no empty dimension; "
                             f"got {array.dtype} with shape {array.shape}.")
        copy = np.array(array, dtype=np.float64, order="C", copy=True)
        if np.isinf(copy).any():
            raise ValueError("values must be finite or NaN.")
        present = copy[~np.isnan(copy)]
        if self.variable == "precipitation" and (present < 0.0).any():
            raise ValueError("Precipitation values must not be negative.")
        if self.variable == "temperature" and (present <= 0.0).any():
            raise ValueError("Temperature values must be positive kelvin.")
        copy.flags.writeable = False
        object.__setattr__(self, "values", copy)
        object.__setattr__(self, "lower_left_x", _integer(self.lower_left_x, "lower_left_x"))
        object.__setattr__(self, "lower_left_y", _integer(self.lower_left_y, "lower_left_y"))

    @property
    def steps(self) -> int:
        """Number of hourly stamps."""
        return int(self.values.shape[0])

    @property
    def rows(self) -> int:
        """Number of SHG rows."""
        return int(self.values.shape[1])

    @property
    def columns(self) -> int:
        """Number of SHG columns."""
        return int(self.values.shape[2])

    @property
    def units(self) -> str:
        """Unit of ``values``: ``"mm"`` for precipitation, ``"K"`` for temperature."""
        return _GRID_INPUT_UNITS[self.variable]

    @property
    def stamps(self) -> tuple[datetime.datetime, ...]:
        """The stamp of each step, ``window_start + (t + 1) h``."""
        return storm_stamps(self.window_start, self.steps)


def grids_from_extracted_storm(storm: Any) -> ShgGrids:
    """Return the precipitation grids that a stormhub build writes for an extracted storm block.

    ``stochastics.gridded.mirror.extract.StormExtractor`` stores a cell's depth as the binary32
    millimetres ``float32(k * 0.10000000149011612)`` of its count ``k`` and stores 0 where the cell
    has no data. Each count is recovered exactly as ``rint(depth / 0.10000000149011612)`` (counts
    lie 0.1 mm apart, far wider than a binary32 step), and the binary64 value
    ``k * 0.10000000149011612`` that stormhub reprojects is rebuilt from it. The depths that
    ``missing_mask`` marks become NaN, the undefined cells of stormhub's records; a block without a
    mask may miss no value in an observed cell, and its never-observed cells become NaN at every
    step.

    Parameters
    ----------
    storm : stochastics.gridded.mirror.extract.ExtractedStorm
        A block in millimetres (``depth_unit="mm"``), either with its ``missing_mask`` (as
        ``StormExtractor`` builds it) or without missing values in observed cells
        (``missing_observed_values == 0``), so that its cells without data are exactly the cells
        never observed.

    Returns
    -------
    ShgGrids
        The precipitation grids, with the block's window start and lower-left cell.

    Raises
    ------
    TypeError
        If ``storm`` is not an ``ExtractedStorm``.
    ValueError
        If the block is in inches, holds missing values in observed cells without a
        ``missing_mask``, or holds a depth that is not the binary32 value of a count.
    ImportError
        If ``zstandard`` (the ``gridded`` extra) is not installed.
    """
    from stochastics.gridded.mirror.extract import ExtractedStorm  # the gridded extra

    if not isinstance(storm, ExtractedStorm):
        raise TypeError(f"storm must be an ExtractedStorm; got {type(storm).__name__}.")
    if storm.depth_unit != "mm":
        raise ValueError(f"storm must hold millimetres (depth_unit='mm'); got {storm.depth_unit!r}, which does not "
                         "keep the binary32 values of the DSS records.")
    if storm.missing_mask is None and storm.missing_observed_values:
        raise ValueError(f"storm holds {storm.missing_observed_values} missing values in observed cells; their DSS "
                         "cells are undefined but the block stores 0 there, so the grids cannot be rebuilt.")
    depths = storm.depths
    counts = np.rint(depths.astype(np.float64) / SCALE_FACTOR)
    if not np.array_equal((counts * SCALE_FACTOR).astype(np.float32).view(np.uint32), depths.view(np.uint32)):
        raise ValueError("storm holds a depth that is not float32(k * 0.10000000149011612) for an integer count k.")
    values = counts * SCALE_FACTOR
    if storm.missing_mask is not None:
        values[storm.missing_mask] = np.nan
    else:
        values[:, ~storm.observed] = np.nan
    return ShgGrids(variable="precipitation", window_start=storm.start, values=values,
                    lower_left_x=storm.lower_left_x, lower_left_y=storm.lower_left_y)


_COUNT_TO_INCH = 0.1 / 25.4
"""The depth in inches of one AORC precipitation count (0.1 mm), whose float32 value scales the counts of an inch catalog."""


def grids_from_catalog_storm(catalog: Any, storm_index: int, *, depth_unit: str, no_data: np.ndarray) -> ShgGrids:
    """Return the precipitation grids that a stormhub build writes for a catalog storm whose depths are AORC counts.

    The SHG grids need each cell's AORC count ``k``, which a catalog storm on the 4-km SHG grid holds exactly in either
    depth unit: millimetres as ``float32(k * 0.10000000149011612)`` (``StormExtractor``'s depths) or inches as
    ``float32(k) * float32(0.1 / 25.4)`` (the POT build's ``zstd-u16`` blocks, whose counts are the AORC counts).
    Each count is recovered as ``rint(depth / unit)`` and checked to rebuild the depth bit for bit, and the cell's
    value is the binary64 ``k * 0.10000000149011612`` that stormhub reprojects, as ``grids_from_extracted_storm``
    rebuilds it. A catalog block holds 0 where the archive holds no data, so the cells without data come from
    ``no_data`` (``no_data_cells`` of one extraction of the domain); they are NaN at every step. Only the storm's own
    block is read: a storm loaded on demand (``load_blob(mapped=True)``) decodes just this block, and no AORC chunk is
    fetched. Equal to ``grids_from_extracted_storm`` of the storm's extraction whenever the archive misses no value in
    the storm's window outside ``no_data``.

    Parameters
    ----------
    catalog : stochastics.catalog.StormCatalog
        A catalog on the 4-km SHG grid (``stochastics.gridded.mirror.extract.footprint_lower_left``).
    storm_index : int
        The storm's catalog index.
    depth_unit : {"mm", "in"}
        The catalog's depth unit.
    no_data : numpy.ndarray
        Boolean ``(rows, columns)`` mask of the catalog grid's cells without AORC data (row 0 at the bottom).

    Returns
    -------
    ShgGrids
        The precipitation grids, the window starting at the storm date, on the storm's footprint.

    Raises
    ------
    ValueError
        If the depth unit is unknown, the mask does not fit the grid, the grid is not on the SHG lattice, or a depth is
        not the exact depth of an AORC count in the unit.
    """
    from stochastics.gridded.mirror.extract import footprint_lower_left  # the gridded extra

    if depth_unit not in ("mm", "in"):
        raise ValueError(f"depth_unit must be 'mm' or 'in'; got {depth_unit!r}.")
    grid = catalog.grid
    mask = np.asarray(no_data, dtype=bool)
    if mask.shape != (grid.rows, grid.columns):
        raise ValueError(f"no_data has shape {mask.shape}; the catalog grid is {(grid.rows, grid.columns)}.")
    storm = catalog.storms[operator.index(storm_index)]
    steps, rows, columns = storm.shape
    if storm.footprint_row < 0 or storm.footprint_column < 0 or storm.footprint_row + rows > grid.rows \
            or storm.footprint_column + columns > grid.columns:
        raise ValueError(f"Storm {storm_index}'s footprint lies outside the catalog grid.")
    depths = storm.block
    unit = SCALE_FACTOR if depth_unit == "mm" else float(np.float32(_COUNT_TO_INCH))
    counts = np.rint(depths.astype(np.float64) / unit)
    rebuilt = ((counts * SCALE_FACTOR).astype(np.float32) if depth_unit == "mm"
               else counts.astype(np.float32) * np.float32(_COUNT_TO_INCH))
    if not np.array_equal(rebuilt.view(np.uint32), depths.view(np.uint32)):
        raise ValueError(f"Storm {storm_index} holds a depth that is not the exact {depth_unit} depth of an AORC count.")
    values = counts * SCALE_FACTOR
    values[:, mask[storm.footprint_row:storm.footprint_row + rows, storm.footprint_column:storm.footprint_column + columns]] = np.nan
    lower_left_x, lower_left_y = footprint_lower_left(grid, storm.footprint_row, storm.footprint_column)
    return ShgGrids(variable="precipitation", window_start=storm.storm_date, values=values,
                    lower_left_x=lower_left_x, lower_left_y=lower_left_y)


def no_data_cells(storm: Any, grid: Any) -> np.ndarray:
    """Return the catalog grid's cells without AORC data, from one extracted storm of the domain.

    A cell has no data when the archive misses it at every step of the extraction: the sampling map samples it from no
    domain cell, or from a source cell the archive never fills. Read once per domain; ``grids_from_catalog_storm`` marks
    these cells undefined. Cells outside the extraction's footprint are marked as having no data.

    Parameters
    ----------
    storm : stochastics.gridded.mirror.extract.ExtractedStorm
        Any storm extracted through the domain's sampling map, with its ``missing_mask``.
    grid : stochastics.geometry.Grid
        The catalog grid on the 4-km SHG lattice.

    Returns
    -------
    numpy.ndarray
        Boolean ``(rows, columns)`` mask, row 0 at the bottom.

    Raises
    ------
    ValueError
        If the storm carries no ``missing_mask``.
    """
    from stochastics.gridded.mirror.extract import grid_lower_left_cell  # the gridded extra

    if storm.missing_mask is None:
        raise ValueError("The extracted storm carries no missing_mask; extract it with StormExtractor.")
    row, column = storm.footprint(*grid_lower_left_cell(grid))
    missing = np.asarray(storm.missing_mask, dtype=bool).all(axis=0)
    mask = np.ones((grid.rows, grid.columns), dtype=bool)
    mask[row:row + missing.shape[0], column:column + missing.shape[1]] = missing
    return mask


def grids_from_extracted_temperature(field: Any) -> ShgGrids:
    """Return the temperature grids that a stormhub build writes for an extracted temperature field.

    ``stochastics.gridded.mirror.extract.TemperatureExtractor`` gathers the AORC 2-m air
    temperature through the precipitation's sampling map and stores the binary64 kelvin value
    ``k * 0.10000000149011612`` of each cell's count ``k``, NaN where the cell has no data: the
    field that stormhub converts with ``- 273.15`` before writing its ``DEG C`` records. The values
    are copied unchanged. The grids keep every step of the field; ``export_storm`` keeps only the
    steps of the storm's precipitation block.

    Parameters
    ----------
    field : stochastics.gridded.mirror.extract.ExtractedTemperature
        A temperature field, extracted with the sampling map and window start of the storm's
        precipitation block.

    Returns
    -------
    ShgGrids
        The temperature grids in kelvin, with the field's window start and lower-left cell.

    Raises
    ------
    TypeError
        If ``field`` is not an ``ExtractedTemperature``.
    ImportError
        If ``zstandard`` (the ``gridded`` extra) is not installed.

    Examples
    --------
    Export a storm's precipitation and temperature, both gathered through one sampling map:

    >>> from stochastics.gridded.mirror.extract import StormExtractor, TemperatureExtractor
    >>> block = StormExtractor(cache, sampling_map, depth_unit="mm").extract(start)  # doctest: +SKIP
    >>> field = TemperatureExtractor(cache, sampling_map).extract(start)  # doctest: +SKIP
    >>> export_storm("dss", area_name="Trinity", precipitation=grids_from_extracted_storm(block),
    ...              temperature=grids_from_extracted_temperature(field), rank=1,
    ...              duration_hours=72)  # doctest: +SKIP
    """
    from stochastics.gridded.mirror.extract import ExtractedTemperature  # the gridded extra

    if not isinstance(field, ExtractedTemperature):
        raise TypeError(f"field must be an ExtractedTemperature; got {type(field).__name__}.")
    return ShgGrids(variable="temperature", window_start=field.start, values=field.kelvin,
                    lower_left_x=field.lower_left_x, lower_left_y=field.lower_left_y)


def _storm_temperature(precipitation: ShgGrids, temperature: ShgGrids) -> ShgGrids:
    """Return the temperature grids of the precipitation block's steps, or raise ValueError when the storm is refused."""
    if temperature.steps < precipitation.steps:
        raise ValueError(f"The temperature grids hold {temperature.steps} steps but the precipitation block "
                         f"{precipitation.steps}; temperature must cover every precipitation step.")
    values = temperature.values[: precipitation.steps]
    empty = np.flatnonzero(np.isnan(values).all(axis=(1, 2)))
    if empty.size:
        stamp = temperature.stamps[int(empty[0])]
        raise ValueError(f"The temperature grid at stamp {stamp.isoformat()}, within the precipitation block's "
                         f"{precipitation.steps} steps, holds no data; the storm is refused.")
    return ShgGrids(variable="temperature", window_start=temperature.window_start, values=values,
                    lower_left_x=temperature.lower_left_x, lower_left_y=temperature.lower_left_y)


def _grid_header(grid: np.ndarray) -> dict[str, Any]:
    """Return the header statistics and the stored cells of one binary64 grid, as hecdss 0.1.29 computes them.

    The statistics are taken over the cells with data (NaN skipped); the range-limit table holds
    the undefined value, the minimum, evenly spaced limits over the whole-number span of the data
    and the maximum, with at most fifteen entries; each count is the number of stored cells, the
    undefined ones included, at or above its limit.
    """
    size = grid.size
    maximum = np.nanmax(grid)
    minimum = np.nanmin(grid)
    span = int(math.ceil(maximum) - math.floor(minimum))
    mean = np.nanmean(grid)
    stored = np.nan_to_num(grid, nan=DSS_UNDEFINED)
    ranges = math.floor(2 + 3.322 * math.log10(size))
    bins = min(ranges, _MAX_RANGE_LIMITS)
    limits = np.empty(bins, dtype=float)
    limits[0] = DSS_UNDEFINED
    limits[1] = minimum
    step = span / bins
    limits[2:] = minimum + step * np.arange(2, bins)
    limits[bins - 1] = maximum
    counts = (stored.flatten()[None, :] >= limits[:, None]).sum(axis=1)
    return {"maxDataValue": maximum, "minDataValue": minimum, "meanDataValue": mean, "numberOfRanges": ranges,
            "rangeLimitTable": limits, "numberEqualOrExceedingRangeLimit": counts, "data": stored}


def _grid_record(pathname: str, variable: str, grid: np.ndarray, lower_left_x: int, lower_left_y: int, *,
                 data_type: int | None = None, cell_size: float = SHG_CELL_SIZE) -> Any:
    """Return the ``hecdss`` record of one SHG grid, every header field set as a stormhub build sets it.

    ``data_type`` and ``cell_size`` override the stormhub values for records stormhub does not write (the
    daily-mean temperature grids of ``write_transposed_temperature_grids``).
    """
    from hecdss import gridded_data  # the catalogs extra

    _, default_type, units = _GRID_RECORDS[variable]
    data_type = default_type if data_type is None else data_type
    record = gridded_data.GriddedData()
    record.id = pathname
    record.type = _ALBERS_WITH_TIME_REFERENCE
    record.data_type = data_type
    record.lowerLeftCellX = lower_left_x
    record.lowerLeftCellY = lower_left_y
    record.numberOfCellsX = int(grid.shape[1])
    record.numberOfCellsY = int(grid.shape[0])
    record.srsDefinitionType = 0
    record.timeZoneRawOffset = 0
    record.isInterval = 0
    record.isTimeStamped = 0
    record.dataUnits = units
    record.dataSource = ""
    record.srsName = "WKT"
    record.srsDefinition = SHG_WKT
    record.timeZoneID = ""
    record.cellSize = cell_size
    record.xCoordOfGridCellZero = 0.0
    record.yCoordOfGridCellZero = 0.0
    record.nullValue = 0.0
    for name, value in _grid_header(grid).items():
        setattr(record, name, value)
    return record


def _prepare_output(path: str | os.PathLike[str], append: bool) -> Path:
    """Return the output path, or raise FileExistsError when it exists and ``append`` is False."""
    output = Path(path)
    if not append and output.exists():
        raise FileExistsError(f"{output} already exists; pass append=True to add records to it.")
    output.parent.mkdir(parents=True, exist_ok=True)
    return output


def _check_shared_grid(first: ShgGrids, other: ShgGrids) -> None:
    """Raise ValueError unless two grids of one storm share the window start and the SHG grid definition."""
    if other.window_start != first.window_start:
        raise ValueError(f"The {other.variable} grids start at {other.window_start.isoformat()} but the "
                         f"{first.variable} grids at {first.window_start.isoformat()}; both belong to one storm window.")
    own = (other.lower_left_x, other.lower_left_y, other.columns, other.rows)
    shared = (first.lower_left_x, first.lower_left_y, first.columns, first.rows)
    if own != shared:
        raise ValueError(f"The {other.variable} grids cover SHG extent {own} but the {first.variable} grids {shared} "
                         "(lower-left x, lower-left y, columns, rows); both must share one grid definition.")


def write_grids(path: str | os.PathLike[str], area_name: str, grids: Sequence[ShgGrids], *,
                version: str = "AORC", append: bool = False, quiet: bool = True) -> tuple[str, ...]:
    """Write SHG grid records into one DSS file, one record per stamp, in the order given.

    A stormhub build writes a storm's precipitation records, stamp by stamp, and then its
    temperature records. Each record has the pathname of ``grid_pathname``; grid type 420 (Albers
    with time reference); data type 1 (``PER-CUM``, units ``MM``) for precipitation or 2
    (``INST-VAL``, units ``DEG C``) for temperature, whose values are ``kelvin - 273.15``; cell
    size 4000; the grids' lower-left SHG indices; the SRS ``SHG_WKT`` (name ``WKT``, definition
    type 0); null value 0; no time zone; and data row 0 at the south edge. Cells without data
    hold ``DSS_UNDEFINED``. Every cell is stored as the binary32 value nearest its binary64 value.

    Parameters
    ----------
    path : str or os.PathLike
        The DSS file; its parent directories are created.
    area_name : str
        The B part of every pathname, before it is put in upper case.
    grids : sequence of ShgGrids
        The grids of one storm to write, in order. They share one window start and one grid
        definition (lower-left cell, rows and columns): temperature belongs to the same storm and
        placement as precipitation.
    version : str, default "AORC"
        The F part of every pathname, before it is put in upper case.
    append : bool, default False
        If False, refuse an existing file. If True, add the records to it; a record whose
        pathname is already there replaces it.
    quiet : bool, default True
        If True, call ``HecDss.set_global_debug_level(1)`` first, which sets the ``hecdss``
        message level for the whole process.

    Returns
    -------
    tuple of str
        The pathnames written, in order.

    Raises
    ------
    TypeError
        If an element of ``grids`` is not ``ShgGrids``.
    ValueError
        If ``grids`` is empty, the grids do not share one window start and grid definition, a
        pathname part is invalid, or a grid holds no data at some
        stamp: a stormhub build cannot write such a grid and stops the storm there, so a
        precipitation block should end before it (as ``StormExtractor`` blocks do).
    FileExistsError
        If ``path`` exists and ``append`` is False.
    OSError
        If ``hecdss`` reports a failed write.
    ImportError
        If ``hecdss`` is not installed.
    """
    series = list(grids)
    if not series:
        raise ValueError("grids must hold at least one ShgGrids.")
    planned: list[tuple[str, str, np.ndarray, int, int]] = []
    for index, item in enumerate(series):
        if not isinstance(item, ShgGrids):
            raise TypeError(f"grids[{index}] must be ShgGrids; got {type(item).__name__}.")
        if index:
            _check_shared_grid(series[0], item)
        for step, stamp in enumerate(item.stamps):
            grid = item.values[step]
            if np.isnan(grid).all():
                raise ValueError(f"The {item.variable} grid at stamp {stamp.isoformat()} holds no data; a stormhub "
                                 "build cannot write it and ends the storm there.")
            if item.variable == "temperature":
                grid = grid - _KELVIN_OFFSET
            planned.append((grid_pathname(item.variable, stamp, area_name, version=version), item.variable,
                            np.ascontiguousarray(grid, dtype=np.float64), item.lower_left_x, item.lower_left_y))
    from hecdss import HecDss  # the catalogs extra

    output = _prepare_output(path, append)
    if quiet:
        HecDss.set_global_debug_level(1)
    dss = HecDss(str(output))
    try:
        for pathname, variable, grid, lower_left_x, lower_left_y in planned:
            status = dss.put(_grid_record(pathname, variable, grid, lower_left_x, lower_left_y))
            if status != 0:
                raise OSError(f"hecdss failed to write {pathname} to {output} (status {status}).")
    finally:
        dss.close()
    return tuple(entry[0] for entry in planned)


_PER_AVER = 0


def _shg_origin(grid: Any) -> tuple[int, int, int]:
    """Return the SHG cell size in km and the SHG indices of a catalog grid's lower-left cell, or raise."""
    from pyproj import CRS  # the catalogs extra

    try:
        albers = CRS.from_user_input(grid.crs).equals(CRS.from_epsg(5070), ignore_axis_order=True)
    except Exception:  # noqa: BLE001 - any unreadable token is refused the same way
        albers = False
    width = float(grid.cell_width)
    if not albers or width != float(grid.cell_height) or width % 1000.0 != 0.0:
        raise ValueError("The catalog grid must be an SHG grid (EPSG:5070 with square cells of a whole number of "
                         f"kilometres); got crs {grid.crs!r} and cells {grid.cell_width} by {grid.cell_height}.")
    x, y = float(grid.origin_x) / width, float(grid.origin_y) / width
    if x != math.floor(x) or y != math.floor(y):
        raise ValueError(f"The catalog grid's origin ({grid.origin_x}, {grid.origin_y}) is not on an SHG cell "
                         "corner.")
    return int(width // 1000.0), int(x), int(y)


def write_transposed_temperature_grids(path: str | os.PathLike[str], recipe: Any, kernels: Any, temperature: Any, *,
                                       elevation: Any = None, lapse_rate: Any = None,
                                       event_ids: Sequence[int] | None = None, area_name: str = "WATERSHED",
                                       append: bool = False, quiet: bool = True) -> tuple[str, ...]:
    """Write each event's transposed, lapse-adjusted daily temperature grids as DSS grid records.

    HEC-HMS Gridded Temperature applies no elevation adjustment, so the adjustment is applied here, cell by
    cell: day ``d`` of an event placed at ``p`` holds ``T[d, r + dr, c + dc] - Gamma(month(B + d)) * (Z[r, c] -
    Z[r + dr, c + dc])`` on every cell of the watershed box
    (``stochastics.apply.temperature.transposed_temperature_grid``). One record is written per event and block
    day, in event order and then day order, with the pathname ``/SHG<k>K/<AREA>/TEMPERATURE/<ddMMMyyyy>:0000/
    <ddMMMyyyy>:2400/EVENT<event_index>/``; data type ``PER-AVER`` (the daily mean), units ``DEG C`` (``kelvin -
    273.15``), grid type 420, the SRS ``SHG_WKT``, the catalog grid's cell size and the box's lower-left SHG cell.
    Cells without data hold ``DSS_UNDEFINED``; each cell is stored as the nearest binary32 value.

    Parameters
    ----------
    path : str or os.PathLike
        The DSS file; its parent directories are created.
    recipe : stochastics.recipe.model.Recipe
        A storm-transposition recipe of the kernels' catalog; a declared temperature or elevation fingerprint and
        a declared lapse rate must match the inputs given.
    kernels : stochastics.transposition.kernels.ResponseKernels
        Prepared kernels whose sub-basin masks span the watershed; the catalog grid must be an SHG grid.
    temperature : stochastics.catalog.temperature.CatalogTemperature
        The catalog's temperature blocks.
    elevation : stochastics.geometry.elevation.ElevationGrid, optional
        Terrain on the catalog grid, given together with ``lapse_rate``, exactly when the recipe declares an
        elevation adjustment; without both the grids are unadjusted.
    lapse_rate : stochastics.geometry.elevation.LapseRate, optional
        The declared lapse rate, given together with ``elevation``.
    event_ids : sequence of int, optional
        The ``event_index`` values to write, each a routed event; every routed event by default.
    area_name : str, default "WATERSHED"
        The B part of every pathname, before it is put in upper case.
    append : bool, default False
        If False, refuse an existing file; if True, add the records (a pathname already there is replaced).
    quiet : bool, default True
        If True, call ``HecDss.set_global_debug_level(1)`` first.

    Returns
    -------
    tuple of str
        The pathnames written, in order.

    Raises
    ------
    TypeError
        If the recipe, kernels or temperature has the wrong type.
    ValueError
        If the recipe is not a storm-transposition recipe of these inputs, the elevation or lapse rate differs
        from its declaration (or is given for a recipe declaring none), the grid is not an SHG grid, an event is
        unknown or not routed, or a day's grid holds no data.
    FileExistsError
        If ``path`` exists and ``append`` is False.
    OSError
        If ``hecdss`` reports a failed write.
    ImportError
        If ``hecdss`` or ``pyproj`` is not installed (the ``catalogs`` extra).

    Examples
    --------
    >>> write_transposed_temperature_grids("events.dss", recipe, kernels, temperature, elevation=terrain,
    ...                                    lapse_rate=LapseRate.constant(0.0065))  # doctest: +SKIP
    """
    from stochastics.apply.temperature import TemperatureTransposer, _check_declared_adjustment
    from stochastics.catalog.temperature import CatalogTemperature
    from stochastics.recipe.model import Recipe
    from stochastics.transposition.kernels import ResponseKernels

    if not isinstance(recipe, Recipe):
        raise TypeError(f"recipe must be a Recipe; got {type(recipe).__name__}.")
    if not recipe.manifest.design.startswith("sst-"):
        raise ValueError(f"Transposed temperature grids apply to storm-transposition recipes; got "
                         f"{recipe.manifest.design}.")
    if not isinstance(kernels, ResponseKernels):
        raise TypeError(f"kernels must be ResponseKernels; got {type(kernels).__name__}.")
    if not isinstance(temperature, CatalogTemperature):
        raise TypeError(f"temperature must be a CatalogTemperature; got {type(temperature).__name__}.")
    catalog = kernels.catalog
    inputs = recipe.manifest.inputs
    if inputs.get("catalog_fingerprint") not in (None, catalog.content_fingerprint):
        raise ValueError("The recipe was decided on another catalog than the kernels'.")
    declared = inputs.get("temperature_fingerprint")
    if declared is not None and declared != temperature.fingerprint:
        raise ValueError(f"The recipe declares temperature {declared}; the blocks given are {temperature.fingerprint}.")
    _check_declared_adjustment(recipe, elevation, lapse_rate, required=True)
    area = _part(area_name, "area_name").upper()
    size_km, origin_x, origin_y = _shg_origin(catalog.grid)
    transposer = TemperatureTransposer(kernels, temperature, elevation=elevation, lapse_rate=lapse_rate)
    first_row, _, first_column, _ = transposer.watershed_box
    events = recipe.events()
    routed = events["status"] == 0
    ordinals = events["event_index"].astype(np.int64)
    rows_of = {int(value): row for row, value in enumerate(ordinals.tolist())}
    if event_ids is None:
        chosen = ordinals[routed].tolist()
    else:
        chosen = [_integer(value, "event_ids") for value in event_ids]
        for value in chosen:
            if value not in rows_of or not routed[rows_of[value]]:
                raise ValueError(f"event_ids holds {value}, which is not a routed event of the recipe.")
    planned: list[tuple[str, np.ndarray]] = []
    for value in chosen:
        row = rows_of[value]
        storm = int(events["storm_index"][row])
        grids = transposer.grid(storm, int(events["placement_index"][row]))
        start = temperature.block_start(storm)
        for day in range(grids.shape[0]):
            moment = start + datetime.timedelta(days=day)
            if np.isnan(grids[day]).all():
                raise ValueError(f"Event {value}'s temperature grid of {moment.date().isoformat()} holds no data.")
            label = f"{moment.day:02d}{_MONTHS[moment.month - 1]}{moment.year:04d}"
            pathname = f"/SHG{size_km}K/{area}/TEMPERATURE/{label}:0000/{label}:2400/EVENT{value}/"
            planned.append((pathname, np.ascontiguousarray(grids[day] - _KELVIN_OFFSET)))
    from hecdss import HecDss  # the catalogs extra

    output = _prepare_output(path, append)
    if quiet:
        HecDss.set_global_debug_level(1)
    dss = HecDss(str(output))
    try:
        for pathname, grid in planned:
            record = _grid_record(pathname, "temperature", grid, origin_x + first_column, origin_y + first_row,
                                  data_type=_PER_AVER, cell_size=float(catalog.grid.cell_width))
            status = dss.put(record)
            if status != 0:
                raise OSError(f"hecdss failed to write {pathname} to {output} (status {status}).")
    finally:
        dss.close()
    return tuple(entry[0] for entry in planned)


def storm_file_name(window_start: datetime.datetime | np.datetime64, *, layout: str = "storm-cloud",
                    duration_hours: int | None = None, rank: int | None = None, storm_number: int = 1) -> str:
    """Return the DSS file name of a storm in a layout.

    - ``storm-cloud``: ``<YYYYMMDD>_<duration_hours>hr_st<storm_number>_r<rank>.dss``, the rank
      written with at least three digits, as the storm-cloud ``convert-to-dss`` action names its
      files (its ``dss_filename``, which always writes storm number 1).
    - ``flat`` and ``stormhub-tree``: ``<YYYYMMDD>.dss``.

    The date is that of the window start.

    Parameters
    ----------
    window_start : datetime.datetime or numpy.datetime64
        The storm window start, a naive UTC whole hour.
    layout : {"storm-cloud", "flat", "stormhub-tree"}, default "storm-cloud"
        The layout whose name is returned.
    duration_hours : int, optional
        The storm duration in hours, at least 1 (``storm-cloud`` only, required there).
    rank : int, optional
        The storm's rank, at least 1 (``storm-cloud`` only, required there).
    storm_number : int, default 1
        The ``st`` number of a ``storm-cloud`` name, at least 1.

    Returns
    -------
    str
        The file name.

    Raises
    ------
    ValueError
        If ``window_start`` is not a naive whole hour, ``layout`` is unknown, or a
        ``storm-cloud`` number is missing or invalid.

    Examples
    --------
    >>> import datetime
    >>> storm_file_name(datetime.datetime(2015, 12, 26, 18), duration_hours=72, rank=4)
    '20151226_72hr_st1_r004.dss'
    >>> storm_file_name(datetime.datetime(2015, 12, 26, 18), layout="flat")
    '20151226.dss'
    """
    if layout not in LAYOUTS:
        raise ValueError(f"layout must be one of {LAYOUTS}; got {layout!r}.")
    start = _whole_hour(window_start, "window_start")
    date = f"{start.year:04d}{start.month:02d}{start.day:02d}"
    if layout != "storm-cloud":
        return f"{date}.dss"
    if duration_hours is None or rank is None:
        raise ValueError("The storm-cloud layout needs duration_hours and rank.")
    hours = _integer(duration_hours, "duration_hours", 1)
    number = _integer(rank, "rank", 1)
    storm = _integer(storm_number, "storm_number", 1)
    return f"{date}_{hours}hr_st{storm}_r{number:03d}.dss"


def _storm_day(value: object, name: str) -> str:
    """Return ``YYYYMMDD`` of a date or datetime."""
    if not isinstance(value, (datetime.date, np.datetime64)):
        raise TypeError(f"{name} must be a date or datetime; got {type(value).__name__}.")
    if isinstance(value, np.datetime64) and np.isnat(value):
        raise ValueError(f"{name} must be a date; got NaT.")
    day = value.astype("datetime64[D]").item() if isinstance(value, np.datetime64) else value
    return f"{day.year:04d}{day.month:02d}{day.day:02d}"


def event_storm_name(event_number: int, storm_date: datetime.date | np.datetime64, *, width: int = 6) -> str:
    """Name one event's own storm for hms-runner: ``e<event number, zero-padded to width>_<YYYYMMDD>``.

    A v2 event carries temperature lapse-adjusted at its own placement, so it needs a DSS file and a grid entry of its
    own (``export_event``, ``stochastics.exports.hms_grid.storm_grid_records``); its storms-table ``storm_path`` is
    this name plus ``.dss``. hms-runner 6ebfd39 selects the rows and grids of a storm by ``contains`` and upper-cases
    every ``st`` in its copy of the storm's DSS file only, so a hms-runner storm name holds no ``st`` (the form the
    live Duwamish runs used) and has a fixed width, so no name is part of another.

    Parameters
    ----------
    event_number : int
        The event number (the storms table's), at least 1 and below ``10 ** width``.
    storm_date : datetime.date, datetime.datetime or numpy.datetime64
        The date the name carries: the event storm's date.
    width : int, default 6
        The digits of the event number, at least 1.

    Returns
    -------
    str
        The name, without ``.dss``.

    Raises
    ------
    TypeError
        If the date is not a date.
    ValueError
        If the number does not fit the width, or the date is NaT.

    Examples
    --------
    >>> import datetime
    >>> event_storm_name(42, datetime.date(2015, 12, 7))
    'e000042_20151207'
    """
    digits = _integer(width, "width", 1)
    number = _integer(event_number, "event_number", 1)
    if number >= 10 ** digits:
        raise ValueError(f"event_number {number} does not fit {digits} digits.")
    return f"e{number:0{digits}d}_{_storm_day(storm_date, 'storm_date')}"


def catalog_storm_name(storm_index: int, storm_date: datetime.date | np.datetime64, *, width: int = 5) -> str:
    """Name one catalog storm for hms-runner: ``c<storm index, zero-padded to width>_<YYYYMMDD>``.

    The storm-scoped export runs every event of one catalog storm in one hms-runner invocation: one DSS file and one
    grid pair under this name, and one storms-table row per event, each row with its own centre, basin and control.
    hms-runner copies the storm DSS and filters the grid once per invocation and loops over the rows
    (``ComputeSimulationAllPlacementsAction.java:189-194``, ``260-293``, ``325-384``). The name holds no ``st``, has
    a fixed width, and its ``c`` prefix keeps it apart from the ``e`` event names of ``event_storm_name``.

    One DSS per catalog storm is valid only when every placement of the storm uses the same grids: a catalog that
    is not normalized, or raw storms whose bias grid HEC-HMS applies (``applied_by`` ``hec_hms``, with
    ``stochastics.exports.hms_grid.bias_grid_record``). Under ``applied_by`` ``stochastics`` each placement is
    scaled for its own move, so use ``event_storm_name``. Both names have two ``_`` fields, so
    ``stochastics.exports.storms_csv.storms_rows_from_recipe`` needs ``storm_types``.

    Parameters
    ----------
    storm_index : int
        The catalog storm's index, not negative and below ``10 ** width``.
    storm_date : datetime.date, datetime.datetime or numpy.datetime64
        The catalog storm's date.
    width : int, default 5
        The digits of the storm index, at least 1.

    Returns
    -------
    str
        The name, without ``.dss``.

    Raises
    ------
    TypeError
        If the date is not a date.
    ValueError
        If the index does not fit the width, or the date is NaT.

    Examples
    --------
    >>> import datetime
    >>> catalog_storm_name(12, datetime.date(2015, 12, 7))
    'c00012_20151207'
    """
    digits = _integer(width, "width", 1)
    index = _integer(storm_index, "storm_index", 0)
    if index >= 10 ** digits:
        raise ValueError(f"storm_index {index} does not fit {digits} digits.")
    return f"c{index:0{digits}d}_{_storm_day(storm_date, 'storm_date')}"


@dataclass(frozen=True)
class EventDssRecords:
    """The pathnames ``export_event`` wrote into one event's DSS file.

    Parameters
    ----------
    path : pathlib.Path
        The DSS file.
    precipitation : tuple of str
        The storm's precipitation pathnames, in stamp order; the first is the grid entry's ``DSS Pathname``.
    temperature : tuple of str
        The event's daily temperature pathnames, in day order; the first is the temperature grid entry's.
    """

    path: Path
    precipitation: tuple[str, ...]
    temperature: tuple[str, ...]


def export_event(path: str | os.PathLike[str], recipe: Any, kernels: Any, temperature: Any, *, event_id: int,
                 precipitation: ShgGrids, area_name: str, elevation: Any = None, lapse_rate: Any = None,
                 version: str = "AORC", quiet: bool = True) -> EventDssRecords:
    """Write one storm-transposition event's DSS file: its storm's precipitation, then its own temperature.

    hms-runner copies one DSS file per storm name and keeps the grids under that name, so an event whose temperature
    is its own (transposed to its placement and lapse-adjusted, ``write_transposed_temperature_grids``) is run as a
    storm of its own: this file, named after ``event_storm_name``, holds the catalog storm's precipitation records
    (``write_grids``, the storm-cloud pathnames, untransposed: HEC-HMS moves them by the storm centre) followed by
    the event's daily-mean temperature records on the watershed box (``PER-AVER`` ``DEG C``, F part
    ``EVENT<event_index>``), already at the event's placement. Everything is checked before anything is written.

    Parameters
    ----------
    path : str or os.PathLike
        The DSS file to create; its parent directories are created.
    recipe : stochastics.recipe.model.Recipe
        The storm-transposition recipe, with its temperature declared.
    kernels : stochastics.transposition.kernels.ResponseKernels
        The recipe's kernels, on an SHG catalog grid.
    temperature : stochastics.catalog.temperature.CatalogTemperature
        The catalog's temperature blocks.
    event_id : int
        The ``event_index`` of a routed event.
    precipitation : ShgGrids
        The event storm's precipitation grids; their window start must be the catalog storm's date.
    area_name : str
        The B part of every pathname.
    elevation, lapse_rate : optional
        The declared elevation adjustment, as ``write_transposed_temperature_grids`` takes them.
    version : str, default "AORC"
        The F part of the precipitation pathnames.
    quiet : bool, default True
        If True, lower the ``hecdss`` message level first.

    Returns
    -------
    EventDssRecords
        The file and the pathnames written.

    Raises
    ------
    FileExistsError
        If ``path`` exists.
    ValueError
        If the event is not a routed event of the recipe, the grids are not precipitation, or their window start
        is not the event storm's date; and as ``write_grids`` and ``write_transposed_temperature_grids`` raise.
    """
    if not isinstance(precipitation, ShgGrids) or precipitation.variable != "precipitation":
        raise ValueError("precipitation must be the event storm's precipitation ShgGrids.")
    output = Path(path)
    if output.exists():
        raise FileExistsError(f"{output} exists.")
    events = recipe.events()
    ordinals = np.asarray(events["event_index"], dtype=np.int64)
    identifier = _integer(event_id, "event_id")
    rows = np.flatnonzero(ordinals == identifier)
    if len(rows) != 1 or int(np.asarray(events["status"])[rows[0]]) != 0:
        raise ValueError(f"event_id {identifier} is not a routed event of the recipe.")
    storm = kernels.catalog.storms[int(np.asarray(events["storm_index"])[rows[0]])]
    if precipitation.window_start != _whole_hour(storm.storm_date, "storm_date"):
        raise ValueError(f"The precipitation's window start {precipitation.window_start.isoformat()} is not the event "
                         f"storm's date {storm.storm_date.isoformat()}.")
    from stochastics.apply.temperature import _check_declared_adjustment

    _check_declared_adjustment(recipe, elevation, lapse_rate, required=True)
    rain = write_grids(output, area_name, [precipitation], version=version, quiet=quiet)
    try:
        heat = write_transposed_temperature_grids(output, recipe, kernels, temperature, elevation=elevation,
                                                  lapse_rate=lapse_rate, event_ids=[identifier],
                                                  area_name=area_name, append=True, quiet=quiet)
    except BaseException:
        output.unlink(missing_ok=True)  # never leave a file holding precipitation without its temperature
        raise
    return EventDssRecords(output, rain, heat)


def export_storm(directory: str | os.PathLike[str], *, area_name: str, precipitation: ShgGrids,
                 temperature: ShgGrids | None = None, layout: str = "storm-cloud", rank: int | None = None,
                 duration_hours: int | None = None, storm_number: int = 1,
                 statistics: Mapping[str, object] | None = None, centroid: Sequence[object] | None = None,
                 transposition_shift: Sequence[object] | None = None,
                 max_precipitation_location: Sequence[object] | None = None,
                 item_bounds: Sequence[object] | None = None, version: str = "AORC", quiet: bool = True) -> Path:
    """Write one storm's SHG grids as one DSS file in a directory layout.

    Temperature, when given, belongs to the same storm and placement as the precipitation, so it
    must share the precipitation's window start and SHG grid definition (lower-left cell, rows
    and columns). Temperature is written for the precipitation block's steps only: a
    precipitation block ends before its first grid without data, and later temperature steps are
    dropped. A storm whose temperature holds no data at one of those steps, or covers fewer steps,
    is refused before anything is written. The file holds the precipitation records followed by
    the temperature records, the order of a stormhub build.

    - ``storm-cloud`` (the default): ``<directory>/<YYYYMMDD>_<D>hr_st<k>_r<rank>.dss``
      (``storm_file_name``), the files of the storm-cloud ``convert-to-dss`` action, which hold
      precipitation and temperature.
    - ``flat`` (``stochastics.forcing.dss-export`` 1.0): ``<directory>/<YYYYMMDD>.dss``. The
      fema-ffrd SSTImportanceSampling preprocessor reads this layout (``*.dss`` in one
      directory, paths holding ``PRECIPITATION`` and ``SHG``).
    - ``stormhub-tree`` (``stochastics.forcing.dss-export`` 1.0):
      ``<directory>/<rank>/<YYYYMMDD>.dss`` with the precipitation records, and the temperature
      records when given, and ``<directory>/<rank>/<rank>.json``, the storm's STAC item as
      ``stochastics.exports.stac.storm_item_document`` builds it: ``start_datetime`` and
      ``end_datetime`` (the window start and the window start plus ``duration_hours``),
      ``aorc:statistics`` (``min``, ``mean``, ``max`` in inches), a Point geometry at
      ``centroid``, ``aorc:transform`` and ``aorc:max_precip_location`` when given, stormhub's
      ``AORC`` asset, and the DSS file as an asset with its ``file:checksum`` (SHA-256 multihash)
      and ``file:size``. The item stands alone (no links); ``stochastics.exports.stac`` writes a
      whole catalog around such items. ``stochastics.catalog.readers.read_stormhub_catalog`` reads
      this layout; it reads only the ``PRECIPITATION`` records of each file.

    Parameters
    ----------
    directory : str or os.PathLike
        The export directory; it is created when missing.
    area_name : str
        The B part of every pathname, before it is put in upper case.
    precipitation : ShgGrids
        The storm's precipitation grids; its window start dates the file.
    temperature : ShgGrids, optional
        The storm's temperature grids in kelvin on the same grid definition, at least as many
        steps as ``precipitation``; only the precipitation's steps are written.
    layout : {"storm-cloud", "flat", "stormhub-tree"}, default "storm-cloud"
        The directory layout.
    rank : int, optional
        The storm's rank, at least 1 (``storm-cloud`` and ``stormhub-tree``, required there).
    duration_hours : int, optional
        The storm duration in hours, at least 1 (``storm-cloud`` and ``stormhub-tree``,
        required there).
    storm_number : int, default 1
        The ``st`` number of a ``storm-cloud`` file name.
    statistics : mapping, optional
        The item's ``aorc:statistics`` ``min``, ``mean`` and ``max`` in inches, as the storm
        search computed them (``stormhub-tree`` only, required there).
    centroid : sequence of float, optional
        The item's point, ``(longitude, latitude)`` (``stormhub-tree`` only, required there).
    transposition_shift : sequence of float, optional
        The placement shift ``(x, y)`` in degrees, written as ``aorc:transform``
        (``stormhub-tree`` only).
    max_precipitation_location : sequence of float, optional
        ``(longitude, latitude)`` of the largest accumulation, written as
        ``aorc:max_precip_location`` rounded to four decimals (``stormhub-tree`` only).
    item_bounds : sequence of float, optional
        The item's ``bbox`` ``[west, south, east, north]``, for stormhub's the bounds of the valid
        transposition region; the point's bounds when omitted (``stormhub-tree`` only).
    version : str, default "AORC"
        The F part of every pathname, before it is put in upper case.
    quiet : bool, default True
        Passed to ``write_grids``.

    Returns
    -------
    pathlib.Path
        The DSS file written.

    Raises
    ------
    TypeError
        If ``precipitation`` or ``temperature`` is not ``ShgGrids``.
    ValueError
        If ``layout`` is unknown; the grids have the wrong variables or do not share one window
        start and grid definition; an argument that the layout does not use is given, or one it
        requires is missing or invalid; or the temperature covers fewer steps than the
        precipitation or holds no data at one of its steps.
    FileExistsError
        If the DSS file or the item already exists.
    OSError
        If ``hecdss`` reports a failed write.
    ImportError
        If ``hecdss`` is not installed.
    """
    if layout not in LAYOUTS:
        raise ValueError(f"layout must be one of {LAYOUTS}; got {layout!r}.")
    if not isinstance(precipitation, ShgGrids):
        raise TypeError(f"precipitation must be ShgGrids; got {type(precipitation).__name__}.")
    if precipitation.variable != "precipitation":
        raise ValueError(f"precipitation holds {precipitation.variable} grids.")
    if temperature is not None:
        if not isinstance(temperature, ShgGrids):
            raise TypeError(f"temperature must be ShgGrids; got {type(temperature).__name__}.")
        if temperature.variable != "temperature":
            raise ValueError(f"temperature holds {temperature.variable} grids.")
        _check_shared_grid(precipitation, temperature)
        temperature = _storm_temperature(precipitation, temperature)
    arguments = {"rank": rank, "duration_hours": duration_hours, "statistics": statistics, "centroid": centroid}
    optional = {"transposition_shift": transposition_shift, "max_precipitation_location": max_precipitation_location,
                "item_bounds": item_bounds}
    used = {"storm-cloud": ("rank", "duration_hours"), "flat": (),
            "stormhub-tree": ("rank", "duration_hours", "statistics", "centroid")}[layout]
    accepted = used + (tuple(optional) if layout == "stormhub-tree" else ())
    unused = sorted(name for name, value in {**arguments, **optional}.items()
                    if value is not None and name not in accepted)
    if unused:
        raise ValueError(f"The {layout} layout takes no {', '.join(unused)}.")
    missing = [name for name in used if arguments[name] is None]
    if missing:
        raise ValueError(f"The {layout} layout needs {', '.join(missing)}.")
    if storm_number != 1 and layout != "storm-cloud":
        raise ValueError(f"The {layout} layout takes no storm_number.")
    grids = [precipitation] + ([temperature] if temperature is not None else [])
    root = Path(directory)
    if layout != "stormhub-tree":
        output = root / storm_file_name(precipitation.window_start, layout=layout, duration_hours=duration_hours,
                                        rank=rank, storm_number=storm_number)
        write_grids(output, area_name, grids, version=version, quiet=quiet)
        return output
    number = _integer(rank, "rank", 1)
    hours = _integer(duration_hours, "duration_hours", 1)
    if not isinstance(statistics, Mapping):
        raise ValueError(f"statistics must be a mapping with min, mean and max; got {type(statistics).__name__}.")
    storm = StormItem(rank=number, start=precipitation.window_start,
                      statistics=tuple(statistics.get(key) for key in ("min", "mean", "max")), centroid=centroid,
                      transposition_shift=transposition_shift, max_precipitation_location=max_precipitation_location,
                      thumbnail=False)
    file_name = storm_file_name(precipitation.window_start, layout=layout)
    folder = root / str(number)
    item_path = folder / f"{number}.json"
    if item_path.exists():
        raise FileExistsError(f"{item_path} already exists.")
    # The item is checked in full before the DSS file is written, then built again with the file's checksum.
    storm_item_document(storm, duration_hours=hours, bounds=item_bounds)
    output = folder / file_name
    write_grids(output, area_name, grids, version=version, quiet=quiet)
    with_file = StormItem(rank=storm.rank, start=storm.start, statistics=storm.statistics, centroid=storm.centroid,
                          transposition_shift=storm.transposition_shift,
                          max_precipitation_location=storm.max_precipitation_location, thumbnail=False,
                          exports=(ExportFile.from_path(output, f"./{file_name}"),))
    write_storm_item(item_path, storm_item_document(with_file, duration_hours=hours, bounds=item_bounds))
    return output


def gage_pathname(location: str, variable: str, *, basin: str = "", version: str = "",
                  interval_hours: float = 1) -> str:
    """Return the DSS pathname of one sub-basin gage series, the form an HEC-HMS gage names.

    The pathname is ``/<basin>/<location>/<C>//<interval_hours>HOUR/<version>/`` with ``C`` =
    ``PRECIP-INC`` for precipitation or ``TEMPERATURE`` for temperature; the D part (the block
    date) is left empty, as gage definitions write it, and the parts keep the case given.
    Flow uses ``flow_pathname`` with parameter ``FLOW`` and its minute-to-day interval spellings.

    Parameters
    ----------
    location : str
        The B part, the gage or sub-basin name; not empty.
    variable : {"precipitation", "temperature", "flow"}
        The gaged variable.
    basin : str, default ""
        The A part.
    version : str, default ""
        The F part, for example an event label.
    interval_hours : float, default 1
        The regular interval, which names the E part. Precipitation and temperature accept whole
        hours (an integer or a whole-valued float) in {1, 2, 3, 4, 6, 8, 12}; flow accepts the
        intervals documented by ``flow_pathname``.

    Returns
    -------
    str
        The pathname.

    Raises
    ------
    ValueError
        If ``variable`` or ``interval_hours`` is not allowed, ``location`` is empty, or a part
        contains ``/``.

    Examples
    --------
    >>> gage_pathname("Sub 10", "precipitation", basin="TRINITY", version="EVENT 7")
    '/TRINITY/Sub 10/PRECIP-INC//1HOUR/EVENT 7/'
    """
    if variable not in GAGE_VARIABLES:
        raise ValueError(f"variable must be one of {GAGE_VARIABLES}; got {variable!r}.")
    if variable == "flow":
        return flow_pathname(location, basin=basin, version=version, interval_hours=interval_hours)
    hours = _whole_hours(interval_hours, "interval_hours")
    if hours not in _GAGE_INTERVAL_HOURS:
        raise ValueError(f"interval_hours must be one of {_GAGE_INTERVAL_HOURS}; got {hours}.")
    a_part = _part(basin, "basin", allow_empty=True)
    b_part = _part(location, "location")
    f_part = _part(version, "version", allow_empty=True)
    return f"/{a_part}/{b_part}/{_GAGE_RECORDS[variable][0]}//{hours}HOUR/{f_part}/"


def _convert_gage_values(values: np.ndarray, variable: str, value_unit: str, output_unit: str) -> np.ndarray:
    """Return gage values in the output unit: the inch factor for depths, stormhub's formulas for temperature."""
    if variable == "precipitation":
        if value_unit == "mm" and output_unit == "IN":
            return values / _MM_PER_INCH
        if value_unit == "in" and output_unit == "MM":
            return values * _MM_PER_INCH
        return values
    celsius = values - _KELVIN_OFFSET if value_unit == "K" else values
    return celsius * 9 / 5 + 32 if output_unit == "DEG F" else celsius


def write_gage_series(path: str | os.PathLike[str], *, window_start: datetime.datetime | np.datetime64,
                      values: np.ndarray, locations: Sequence[str], variable: str, value_unit: str,
                      output_unit: str | None = None, basin: str = "", version: str = "", interval_hours: float = 1,
                      append: bool = False, quiet: bool = True, data_type: str | None = None) -> tuple[str, ...]:
    """Write one regular DSS time series per sub-basin, the records of HEC-HMS gages.

    Row ``i`` of ``values`` becomes the series of ``locations[i]`` under
    ``gage_pathname(locations[i], variable, ...)``. Value ``t`` is stamped
    ``window_start + (t + 1) * interval``: for precipitation (``PER-CUM``) it is the depth of the
    interval that ends there, for temperature (``INST-VAL``) the value at that instant, the
    convention of AORC stamps and of the SHG grid records. Values are converted to
    ``output_unit``: depths by the factor 25.4 between millimetres and inches; kelvin to degrees
    Celsius as ``value - 273.15`` and degrees Celsius to Fahrenheit as ``value * 9 / 5 + 32``,
    stormhub's formulas. NaN becomes ``DSS_UNDEFINED``, which HEC-HMS reads as missing. Values
    are stored as binary64. Flow delegates to ``write_flow_series``: ``INST-VAL`` values are stamped
    at step starts, ``PER-AVER`` values at step ends, with no unit conversion. The existing precipitation
    and temperature clock conventions remain unchanged.

    Parameters
    ----------
    path : str or os.PathLike
        The DSS file; its parent directories are created.
    window_start : datetime.datetime or numpy.datetime64
        The window start, a naive UTC whole hour for precipitation/temperature (first stamp one interval
        later). Flow uses an interval-aligned naive time and the selected flow data type's clock.
    values : numpy.ndarray
        Real array of shape ``(locations, steps)``, at least one step, finite or NaN; depths must
        not be negative. For example, per-sub-basin hyetographs written by
        ``ResponseKernels.write_transposed_hyetograph`` stacked in sub-basin order.
    locations : sequence of str
        The B part of each row's pathname, distinct and not empty.
    variable : {"precipitation", "temperature", "flow"}
        The gaged variable.
    value_unit : str
        The unit of ``values``: ``"mm"`` or ``"in"`` for precipitation, ``"K"`` or ``"DEG C"``
        for temperature, ``"cfs"`` or ``"m3/s"`` for flow.
    output_unit : str, optional
        The units of the records: ``"MM"`` or ``"IN"`` for precipitation, ``"DEG C"`` or
        ``"DEG F"`` for temperature. None, the default, keeps the depth unit for precipitation
        and writes ``"DEG C"`` for temperature. For flow, None or the input unit's DSS label
        (``"CFS"`` or ``"M3/S"``) is accepted; conversions are refused.
    basin : str, default ""
        The A part of every pathname.
    version : str, default ""
        The F part of every pathname, for example an event label.
    interval_hours : float, default 1
        Whole hours (an integer or a whole-valued float) in {1, 2, 3, 4, 6, 8, 12} for
        precipitation/temperature; for flow, any interval supported by ``flow_pathname`` (one
        minute through one day).
    append : bool, default False
        If False, refuse an existing file. If True, add the records to it; values at the same
        pathname and times replace the stored ones.
    quiet : bool, default True
        If True, call ``HecDss.set_global_debug_level(1)`` first, which sets the ``hecdss``
        message level for the whole process.
    data_type : str, optional
        Flow: ``"INST-VAL"`` (default when omitted) or ``"PER-AVER"``. Other variables retain their
        fixed types; an explicit override must equal ``"PER-CUM"`` for precipitation or ``"INST-VAL"``
        for temperature.

    Returns
    -------
    tuple of str
        The pathnames written, in row order.

    Raises
    ------
    ValueError
        If ``values`` has the wrong shape or holds infinite or negative depths; ``locations``
        does not match its rows, repeats a name or holds an invalid part; or a unit, the
        variable or the interval is not allowed.
    FileExistsError
        If ``path`` exists and ``append`` is False.
    OSError
        If ``hecdss`` reports a failed write.
    ImportError
        If ``hecdss`` is not installed.
    """
    if variable not in GAGE_VARIABLES:
        raise ValueError(f"variable must be one of {GAGE_VARIABLES}; got {variable!r}.")
    if variable == "flow":
        if value_unit not in FLOW_UNITS:
            raise ValueError(f"value_unit for flow must be one of {tuple(FLOW_UNITS)}; got {value_unit!r}.")
        if output_unit is not None and output_unit != FLOW_UNITS[value_unit]:
            raise ValueError(f"output_unit for flow must be {FLOW_UNITS[value_unit]!r}; flow conversion is not supported.")
        return write_flow_series(path, window_start=window_start, values=values, locations=locations,
                                 value_unit=value_unit, basin=basin, version=version, interval_hours=interval_hours,
                                 data_type="INST-VAL" if data_type is None else data_type, append=append, quiet=quiet)
    if data_type is not None and data_type != _GAGE_RECORDS[variable][1]:
        raise ValueError(f"data_type for {variable} must be {_GAGE_RECORDS[variable][1]!r}; got {data_type!r}.")
    units = _GAGE_UNITS[variable]
    if value_unit not in units:
        raise ValueError(f"value_unit for {variable} must be one of {tuple(units)}; got {value_unit!r}.")
    allowed = units[value_unit]
    if output_unit is None:
        output_unit = value_unit.upper() if variable == "precipitation" else "DEG C"
    if output_unit not in allowed:
        raise ValueError(f"output_unit for {variable} must be one of {allowed}; got {output_unit!r}.")
    start = _whole_hour(window_start, "window_start")
    array = np.asarray(values)
    if array.ndim != 2 or array.shape[1] < 1 or array.dtype.kind not in "iuf":
        raise ValueError(f"values must be a real array of shape (locations, steps) with at least one step; got "
                         f"{array.dtype} with shape {array.shape}.")
    array = np.array(array, dtype=np.float64, copy=True)
    if np.isinf(array).any():
        raise ValueError("values must be finite or NaN.")
    if variable == "precipitation" and (array[~np.isnan(array)] < 0.0).any():
        raise ValueError("Precipitation values must not be negative.")
    names = list(locations) if not isinstance(locations, str) else None
    if names is None or len(names) != array.shape[0]:
        raise ValueError(f"locations must name each of the {array.shape[0]} rows of values; got {locations!r}.")
    if len(set(names)) != len(names):
        raise ValueError(f"locations must be distinct; got {names!r}.")
    pathnames = [gage_pathname(name, variable, basin=basin, version=version, interval_hours=interval_hours)
                 for name in names]
    converted = _convert_gage_values(array, variable, value_unit, output_unit)
    stored = np.where(np.isnan(converted), DSS_UNDEFINED, converted)
    interval = datetime.timedelta(hours=_whole_hours(interval_hours, "interval_hours"))
    times = [start + (step + 1) * interval for step in range(array.shape[1])]
    data_type = _GAGE_RECORDS[variable][1]

    from hecdss import HecDss, RegularTimeSeries  # the catalogs extra

    output = _prepare_output(path, append)
    if quiet:
        HecDss.set_global_debug_level(1)
    dss = HecDss(str(output))
    try:
        for pathname, row in zip(pathnames, stored):
            series = RegularTimeSeries.create(values=row.tolist(), times=times, units=output_unit,
                                              data_type=data_type, interval=pathname.split("/")[5], path=pathname)
            status = dss.put(series)
            if status != 0:
                raise OSError(f"hecdss failed to write {pathname} to {output} (status {status}).")
    finally:
        dss.close()
    return tuple(pathnames)


def _flow_interval(interval_hours: object) -> tuple[int, str]:
    """Return the interval in whole minutes and the E part of a flow series, or raise ValueError naming it."""
    if isinstance(interval_hours, (bool, np.bool_)) or not isinstance(interval_hours, (int, float, np.integer,
                                                                                        np.floating)):
        raise ValueError(f"interval_hours must be a number of hours; got {interval_hours!r}.")
    minutes = float(interval_hours) * 60.0
    whole = round(minutes) if math.isfinite(minutes) else -1
    if whole not in _FLOW_INTERVAL_MINUTES or abs(minutes - whole) > 1e-9 * max(1.0, abs(minutes)):
        allowed = ", ".join(f"{m / 60:g}" for m in _FLOW_INTERVAL_MINUTES)
        raise ValueError(f"interval_hours must be a DSS regular interval ({allowed} hours); got {interval_hours!r}.")
    if whole < 60:
        return whole, f"{whole}MIN"
    if whole < 1440:
        return whole, f"{whole // 60}HOUR"
    return whole, "1DAY"


def _flow_start(value: object, minutes: int) -> datetime.datetime:
    """Return a naive window start on the interval's boundaries from a datetime or ``numpy.datetime64``, or raise."""
    if isinstance(value, np.datetime64):
        if np.isnat(value):
            raise ValueError("window_start must not be NaT.")
        seconds = value.astype("datetime64[s]")
        if seconds != value:
            raise ValueError(f"window_start must be a whole minute; got {value!r}.")
        value = seconds.astype(datetime.datetime)
    if not isinstance(value, datetime.datetime):
        raise ValueError(f"window_start must be a datetime.datetime or numpy.datetime64; got {type(value).__name__}.")
    if value.tzinfo is not None:
        raise ValueError(f"window_start must be a naive time; got {value!r}.")
    if value.second or value.microsecond or (value.hour * 60 + value.minute) % minutes:
        raise ValueError(f"window_start must lie on a boundary of the {minutes}-minute interval (counted from "
                         f"midnight); got {value!r}.")
    return value


def flow_pathname(location: str, *, basin: str = "", version: str = "", interval_hours: float = 1) -> str:
    """Return the DSS pathname of one flow series, the form an HEC-HMS flow gage names.

    The pathname is ``/<basin>/<location>/FLOW//<E>/<version>/``: the D part (the block date) empty,
    as gage definitions write it, and the E part ``<n>MIN``, ``<n>HOUR`` or ``1DAY``, the spelling of
    HEC-HMS gage files (the DSS library stores minute intervals as ``<n>Minute``). The parts keep the
    case given.

    Parameters
    ----------
    location : str
        The B part, the gage or source name; not empty.
    basin : str, default ""
        The A part.
    version : str, default ""
        The F part, for example an event label.
    interval_hours : float, default 1
        The regular interval in hours: 1, 2, 3, 4, 5, 6, 10, 12, 15, 20 or 30 minutes, 1, 2, 3, 4, 6,
        8 or 12 hours, or one day.

    Returns
    -------
    str
        The pathname.

    Raises
    ------
    ValueError
        If ``interval_hours`` is not a DSS regular interval, ``location`` is empty, or a part
        contains ``/``.

    Examples
    --------
    >>> flow_pathname("Inflow", basin="TRINITY", version="EVENT 7")
    '/TRINITY/Inflow/FLOW//1HOUR/EVENT 7/'
    >>> flow_pathname("Gage 3", version="GAGE", interval_hours=0.5)
    '//Gage 3/FLOW//30MIN/GAGE/'
    >>> flow_pathname("Daily", interval_hours=24)
    '//Daily/FLOW//1DAY//'
    """
    _, e_part = _flow_interval(interval_hours)
    a_part = _part(basin, "basin", allow_empty=True)
    b_part = _part(location, "location")
    f_part = _part(version, "version", allow_empty=True)
    return f"/{a_part}/{b_part}/FLOW//{e_part}/{f_part}/"


def flow_stamps(window_start: datetime.datetime | np.datetime64, steps: int, *, interval_hours: float = 1,
                data_type: str = "INST-VAL") -> tuple[datetime.datetime, ...]:
    """Return the DSS time of each value of a flow series.

    An ``INST-VAL`` value ``t`` is the flow at the instant ``window_start + t * interval``, the start
    of step ``t``: the convention of HEC-HMS's own flow gages, and of a prepared hydrograph, whose
    step value is the flow at the step's start. A ``PER-AVER`` value ``t`` is the mean flow over step
    ``t`` and is stamped at its end, ``window_start + (t + 1) * interval``, the DSS convention for
    period data (and the one ``write_gage_series`` uses for precipitation).

    Parameters
    ----------
    window_start : datetime.datetime or numpy.datetime64
        The start of the first step, a naive time on a boundary of the interval counted from midnight.
    steps : int
        The number of values, at least zero.
    interval_hours : float, default 1
        The regular interval (see ``flow_pathname``).
    data_type : {"INST-VAL", "PER-AVER"}, default "INST-VAL"
        Instantaneous or period-average values.

    Returns
    -------
    tuple of datetime.datetime
        The stamps, in step order.

    Raises
    ------
    ValueError
        If an argument is not allowed or the window start is not on an interval boundary.

    Examples
    --------
    >>> start = datetime.datetime(2000, 1, 1)
    >>> [t.isoformat() for t in flow_stamps(start, 2)]
    ['2000-01-01T00:00:00', '2000-01-01T01:00:00']
    >>> [t.isoformat() for t in flow_stamps(start, 2, interval_hours=24, data_type="PER-AVER")]
    ['2000-01-02T00:00:00', '2000-01-03T00:00:00']
    """
    if data_type not in FLOW_DATA_TYPES:
        raise ValueError(f"data_type must be one of {FLOW_DATA_TYPES}; got {data_type!r}.")
    minutes, _ = _flow_interval(interval_hours)
    start = _flow_start(window_start, minutes)
    count = _integer(steps, "steps", minimum=0)
    interval = datetime.timedelta(minutes=minutes)
    offset = 1 if data_type == "PER-AVER" else 0
    return tuple(start + (step + offset) * interval for step in range(count))


def flow_series_window(window_start: datetime.datetime | np.datetime64, steps: int, *, interval_hours: float = 1,
                       data_type: str = "INST-VAL") -> tuple[datetime.datetime, datetime.datetime]:
    """Return the time window a flow series covers: the start and end of an HEC-HMS gage variant or run.

    ``INST-VAL`` values cover the instants from the first to the last stamp, so the window runs from
    ``window_start`` to ``window_start + (steps - 1) * interval``; ``PER-AVER`` values cover their whole
    steps, from ``window_start`` to ``window_start + steps * interval``. An HEC-HMS run between these
    times reads every value of the series and nothing outside it.

    Parameters
    ----------
    window_start : datetime.datetime or numpy.datetime64
        The start of the first step (see ``flow_stamps``).
    steps : int
        The number of values, at least one.
    interval_hours : float, default 1
        The regular interval (see ``flow_pathname``).
    data_type : {"INST-VAL", "PER-AVER"}, default "INST-VAL"
        Instantaneous or period-average values.

    Returns
    -------
    tuple of datetime.datetime
        The start and the end.

    Raises
    ------
    ValueError
        If an argument is not allowed, ``steps`` is below one, or the window start is not on an
        interval boundary.

    Examples
    --------
    >>> start = datetime.datetime(2000, 1, 1)
    >>> [t.isoformat() for t in flow_series_window(start, 25)]
    ['2000-01-01T00:00:00', '2000-01-02T00:00:00']
    >>> [t.isoformat() for t in flow_series_window(start, 24, data_type="PER-AVER")]
    ['2000-01-01T00:00:00', '2000-01-02T00:00:00']
    """
    count = _integer(steps, "steps", minimum=1)
    stamps = flow_stamps(window_start, count, interval_hours=interval_hours, data_type=data_type)
    minutes, _ = _flow_interval(interval_hours)
    first = stamps[0] - datetime.timedelta(minutes=minutes) if data_type == "PER-AVER" else stamps[0]
    return first, stamps[-1]


def write_flow_series(path: str | os.PathLike[str], *, window_start: datetime.datetime | np.datetime64,
                      values: np.ndarray, locations: Sequence[str], value_unit: str, data_type: str = "INST-VAL",
                      basin: str = "", version: str = "", interval_hours: float = 1, append: bool = False,
                      quiet: bool = True) -> tuple[str, ...]:
    """Write one regular DSS flow series per location, the records an HEC-HMS flow gage reads.

    Row ``i`` of ``values`` becomes the series of ``locations[i]`` under
    ``flow_pathname(locations[i], ...)``, stamped by ``flow_stamps``: an ``INST-VAL`` value at the
    start of its step, a ``PER-AVER`` value at its end. HEC-HMS's own flow gages are ``INST-VAL``
    series in ``CFS`` or ``M3/S``, which a source element with the gage flow method reads as the flow
    at each instant (averaging consecutive instants where it needs period values); a ``PER-AVER``
    series suits records of step means, such as daily mean discharge. The unit labels ``cfs`` and
    ``m3/s`` (those of ``stochastics.records`` and of prepared hydrographs) are written as ``CFS`` and
    ``M3/S``, the labels of HEC-HMS gages; no value is converted. NaN becomes ``DSS_UNDEFINED``, which
    HEC-HMS reads as missing. Values are stored as binary64 (HEC-HMS stores the values it enters
    itself as binary32; it reads both).

    Parameters
    ----------
    path : str or os.PathLike
        The DSS file; its parent directories are created.
    window_start : datetime.datetime or numpy.datetime64
        The start of the first step, a naive time on a boundary of the interval counted from
        midnight; for a volume-frequency event, its ``event_start``.
    values : numpy.ndarray
        Real array of shape ``(locations, steps)``, at least one step, finite or NaN: for example
        the scaled hydrograph ``stochastics.apply.hydrograph.write_volume_event`` writes, or flow
        series ``stochastics.apply.chains.gather_chain`` gathers.
    locations : sequence of str
        The B part of each row's pathname, distinct and not empty.
    value_unit : {"cfs", "m3/s"}
        The unit of ``values``.
    data_type : {"INST-VAL", "PER-AVER"}, default "INST-VAL"
        Instantaneous values at each step start, or means over each step.
    basin : str, default ""
        The A part of every pathname.
    version : str, default ""
        The F part of every pathname, for example an event label.
    interval_hours : float, default 1
        The regular interval (see ``flow_pathname``).
    append : bool, default False
        If False, refuse an existing file. If True, add the records to it; values at the same
        pathname and times replace the stored ones.
    quiet : bool, default True
        If True, call ``HecDss.set_global_debug_level(1)`` first, which sets the ``hecdss``
        message level for the whole process.

    Returns
    -------
    tuple of str
        The pathnames written, in row order, in the spelling of ``flow_pathname`` (the one a gage
        definition names).

    Raises
    ------
    ValueError
        If ``values`` has the wrong shape or holds infinite values; ``locations`` does not match its
        rows, repeats a name or holds an invalid part; or the unit, the data type, the interval or the
        window start is not allowed.
    FileExistsError
        If ``path`` exists and ``append`` is False.
    OSError
        If ``hecdss`` reports a failed write.
    ImportError
        If ``hecdss`` is not installed.
    """
    if value_unit not in FLOW_UNITS:
        raise ValueError(f"value_unit must be one of {tuple(FLOW_UNITS)}; got {value_unit!r}.")
    array = np.asarray(values)
    if array.ndim != 2 or array.shape[1] < 1 or array.dtype.kind not in "iuf":
        raise ValueError(f"values must be a real array of shape (locations, steps) with at least one step; got "
                         f"{array.dtype} with shape {array.shape}.")
    array = np.array(array, dtype=np.float64, copy=True)
    if np.isinf(array).any():
        raise ValueError("values must be finite or NaN.")
    times = list(flow_stamps(window_start, array.shape[1], interval_hours=interval_hours, data_type=data_type))
    names = list(locations) if not isinstance(locations, str) else None
    if names is None or len(names) != array.shape[0]:
        raise ValueError(f"locations must name each of the {array.shape[0]} rows of values; got {locations!r}.")
    if len(set(names)) != len(names):
        raise ValueError(f"locations must be distinct; got {names!r}.")
    pathnames = [flow_pathname(name, basin=basin, version=version, interval_hours=interval_hours) for name in names]
    stored = np.where(np.isnan(array), DSS_UNDEFINED, array)
    units = FLOW_UNITS[value_unit]

    from hecdss import HecDss, RegularTimeSeries  # the catalogs extra

    output = _prepare_output(path, append)
    if quiet:
        HecDss.set_global_debug_level(1)
    dss = HecDss(str(output))
    try:
        for pathname, row in zip(pathnames, stored):
            series = RegularTimeSeries.create(values=row.tolist(), times=times, units=units, data_type=data_type,
                                              interval=pathname.split("/")[5], path=pathname)
            status = dss.put(series)
            if status != 0:
                raise OSError(f"hecdss failed to write {pathname} to {output} (status {status}).")
    finally:
        dss.close()
    return tuple(pathnames)
