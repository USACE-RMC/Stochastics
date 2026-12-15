"""Write and read the RainyDay2 rainfall archive: one NetCDF-4 file of hourly AORC rainfall per calendar day.

RainyDay2 builds its storm catalogs from a directory of daily NetCDF files. This module writes that
archive, contract ``stochastics.forcing.rainyday-netcdf`` 1.0 (Section 11.2 of the forcing
contracts), from either source of hourly fields:

- the AORC data plane: ``export_rainyday_archive`` reads the int16 counts of a scan geometry's grid
  window from the chunk cache (``stochastics.gridded.stamps``) and decodes them under
  ``legacy-float32``;
- caller arrays: ``write_rainyday_day`` and ``write_rainyday_archive`` write ``DailyRainfall``
  values built by the caller.

Every file ``<directory>/<prefix>.<YYYYMMDD>.nc`` holds the 24 stamps 00 through 23 of its day.
Its dimensions are ``time``, ``latitude`` and ``longitude``; the coordinate variables are
``time`` (binary64 minutes since 1970-01-01 00:00:00, proleptic Gregorian calendar),
``latitude`` and ``longitude`` (the binary64 AORC coordinates, ascending); the data variable
``rainrate`` is binary32 ``(time, latitude, longitude)`` in mm h-1 with ``_FillValue`` -9999.0.
An AORC stamp ``tau`` holds the precipitation of the hour ``(tau - 1 h, tau]``, so its depth in mm
is also its mean rate in mm h-1.

The writer only formats: the values it writes are the counts' ``legacy-float32`` decoded values
(``stochastics.gridded.conventions``) or the caller's binary32 values, bit for bit. It samples
nothing. Writes are deterministic: the same input gives the same file bytes under the same
netCDF4 and HDF5 libraries, because the file records no creation time and no
host-dependent value (the netCDF library records its own version and the HDF5 version in the
``_NCProperties`` attribute).

Writing and reading need the ``netCDF4`` package (``hydrostochastics[netcdf]``); reading from the
chunk cache also needs the ``gridded`` extra. Importing this module needs neither.
"""

from __future__ import annotations

import math
import operator
import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from stochastics.gridded.conventions import FILL_VALUE as COUNT_FILL_VALUE
from stochastics.gridded.conventions import DecodeConvention, legacy_residuals, window_millimetres

if TYPE_CHECKING:
    from stochastics.gridded.cache import ChunkCache
    from stochastics.gridded.scan_geometry import GeometryGrid, ScanGeometry

__all__ = [
    "CALENDAR",
    "FILL_VALUE",
    "RAINRATE_UNITS",
    "STAMPS_PER_DAY",
    "TIME_UNITS",
    "VARIABLES",
    "DailyRainfall",
    "WrittenDay",
    "day_file_name",
    "day_range",
    "day_scan_ranges",
    "day_stamps",
    "day_windows",
    "export_rainyday_archive",
    "rainrate_from_counts",
    "rainyday_configuration",
    "read_rainyday_day",
    "storm_days",
    "write_rainyday_archive",
    "write_rainyday_day",
]

FILL_VALUE = -9999.0
"""The ``_FillValue`` of ``rainrate``: the binary32 value written for a missing cell or stamp."""

RAINRATE_UNITS = "mm h-1"
"""The ``units`` attribute of ``rainrate``."""

TIME_UNITS = "minutes since 1970-01-01 00:00:00"
"""The ``units`` attribute of ``time``."""

CALENDAR = "proleptic_gregorian"
"""The ``calendar`` attribute of ``time``."""

STAMPS_PER_DAY = 24
"""Hourly stamps in each daily file: 00 through 23."""

VARIABLES = {"rainname": "rainrate", "latname": "latitude", "longname": "longitude"}
"""The RainyDay2 ``VARIABLES`` object for this archive, keys in the order RainyDay2 reads their values."""

_RAIN_NAME = "rainrate"
_LATITUDE = "latitude"
_LONGITUDE = "longitude"
_TIME = "time"
_DIMENSIONS = (_TIME, _LATITUDE, _LONGITUDE)
_FILL32 = np.float32(FILL_VALUE)
_COUNT_OFFSET = 32768
# The file-name date pattern of RainyDay2's createfilelist, verbatim: the first match in a file name is its date.
_RAINYDAY_DATE = re.compile(r"\d{4}(?:\d{2})?(?:\d{2}|\-\d{2}\-\d{2}|\/\d{2}/\d{2})")
_GLOB_CHARACTERS = frozenset("*?[]")
# Path separators, glob characters and the characters Windows reserves in file names: a colon would make
# "D:AORC" a path on another drive and "AORC:x" an NTFS stream of the file "AORC".
_PREFIX_REFUSED = _GLOB_CHARACTERS | frozenset('/\\:<>|"')
_NETCDF_MISSING = 'stochastics.exports.rainyday needs netCDF4; install "hydrostochastics[netcdf]".'


def _netcdf() -> Any:
    """Import and return the netCDF4 module, naming the extra when it is missing."""
    try:
        import netCDF4
    except ImportError as error:
        raise ImportError(_NETCDF_MISSING) from error
    return netCDF4


def _year(day: np.datetime64) -> int:
    """Return the calendar year of a ``datetime64`` value."""
    return int(day.astype("datetime64[Y]").astype(np.int64)) + 1970


def _day(value: object, name: str = "day") -> np.datetime64:
    """Return a calendar day as ``datetime64[D]``, refusing NaT, non-dates and times inside a day."""
    if isinstance(value, (bool, int, float, np.integer, np.floating)):
        raise ValueError(f"{name} must be a calendar date; got {value!r}.")
    try:
        parsed = np.datetime64(value)
    except (TypeError, ValueError):
        raise ValueError(f"{name} must be a calendar date; got {value!r}.") from None
    if np.isnat(parsed):
        raise ValueError(f"{name} must not be NaT.")
    day = parsed.astype("datetime64[D]")
    if day != parsed:
        raise ValueError(f"{name} must be a whole calendar day; got {value!r}.")
    if not 1000 <= _year(day) <= 9999:
        raise ValueError(f"{name} must lie in a four-digit year; got {value!r}.")
    return day


def _coordinate(values: object, name: str) -> np.ndarray:
    """Return a read-only binary64 copy of a one-dimensional, finite, strictly ascending coordinate."""
    array = np.asarray(values)
    if array.dtype != np.float64 or array.ndim != 1:
        raise ValueError(f"{name} must be a one-dimensional float64 array; got {array.dtype} with shape {array.shape}.")
    if array.size < 2:
        raise ValueError(f"{name} must hold at least two values, so RainyDay2 can read a grid step; got {array.size}.")
    if not np.all(np.isfinite(array)) or np.any(np.diff(array) <= 0):
        raise ValueError(f"{name} must be finite and strictly ascending.")
    copy = array.copy()
    copy.flags.writeable = False
    return copy


def _check_prefix(prefix: object) -> str:
    """Return a file-name prefix that RainyDay2's file-name date pattern and a glob both read correctly."""
    if not isinstance(prefix, str) or not prefix:
        raise ValueError(f"prefix must be a non-empty string; got {prefix!r}.")
    if _PREFIX_REFUSED & set(prefix) or any(character.isspace() for character in prefix):
        raise ValueError("prefix must hold no path separator, glob character, white space or any of "
                         f"':<>|\"'; got {prefix!r}.")
    match = _RAINYDAY_DATE.search(f"{prefix}.19700101.nc")
    if match is None or match.start() != len(prefix) + 1:
        raise ValueError(f"prefix {prefix!r} holds digits that RainyDay2 would read as the file date; "
                         "use a prefix without a run of six or more digits.")
    return prefix


def rainrate_from_counts(counts: np.ndarray) -> np.ndarray:
    """Decode AORC int16 precipitation counts to ``rainrate`` values under ``legacy-float32``.

    Each count ``k`` becomes the binary32 value nearest ``k * 0.10000000149011612`` mm, computed
    exactly through ``stochastics.gridded.conventions`` (``window_millimetres`` over the count and
    its ``legacy_residuals`` entry, which is exact in binary64, then one exact conversion to
    binary32). The fill count -32767 becomes ``FILL_VALUE``. One hourly depth in mm is the hour's
    mean rate in mm h-1, so no further arithmetic is applied.

    Parameters
    ----------
    counts : numpy.ndarray
        A 16-bit signed integer array of any shape.

    Returns
    -------
    numpy.ndarray
        A new float32 array of the same shape.

    Raises
    ------
    ValueError
        If ``counts`` is not a 16-bit signed integer array.
    """
    values = np.asarray(counts)
    if values.dtype.kind != "i" or values.dtype.itemsize != 2:
        raise ValueError(f"counts must be a 16-bit signed integer array; got {values.dtype}.")
    residuals = legacy_residuals()[values.astype(np.int32) + _COUNT_OFFSET]
    millimetres = window_millimetres(values, residuals, DecodeConvention.LEGACY_FLOAT32)
    rainrate = millimetres.astype(np.float32)
    rainrate[values == COUNT_FILL_VALUE] = _FILL32
    return rainrate


@dataclass(frozen=True, eq=False)
class DailyRainfall:
    """One calendar day of hourly rainfall on a regular latitude-longitude grid, as one archive file holds it.

    Stamp ``h`` (0 through 23) is ``day + h hours`` and holds the rainfall of the hour that ends
    there. The arrays are stored as read-only copies; NaN values of ``rainrate`` are stored as
    ``FILL_VALUE``.

    Parameters
    ----------
    day : numpy.datetime64 or str or datetime.date
        The calendar day; anything ``numpy.datetime64`` reads as a whole day in a four-digit year.
    latitude : numpy.ndarray
        Float64 latitudes in degrees, one-dimensional, finite, strictly ascending, at least two.
    longitude : numpy.ndarray
        Float64 longitudes in degrees, with the same constraints.
    rainrate : numpy.ndarray
        Float32 rain rates in mm h-1 of shape ``(24, len(latitude), len(longitude))``: finite and
        not negative, or ``FILL_VALUE`` (or NaN) where missing.

    Raises
    ------
    ValueError
        If a field breaks the constraints above, or the grid is not square in RainyDay2's sense
        (the mean latitude step and the mean longitude step are not ``numpy.isclose``), which
        RainyDay2 refuses.
    """

    day: np.datetime64
    latitude: np.ndarray
    longitude: np.ndarray
    rainrate: np.ndarray

    def __post_init__(self) -> None:
        """Validate the fields and keep read-only copies of the arrays."""
        object.__setattr__(self, "day", _day(self.day))
        latitude = _coordinate(self.latitude, "latitude")
        longitude = _coordinate(self.longitude, "longitude")
        # RainyDay2's rainprop_setup rule for a square grid, applied here so a refused archive is never written.
        latitude_step = np.abs(latitude[1:] - latitude[:-1]).mean()
        longitude_step = np.abs(longitude[1:] - longitude[:-1]).mean()
        if not np.isclose(longitude_step, latitude_step):
            raise ValueError(f"RainyDay2 needs a square grid; the mean latitude step {latitude_step!r} and the mean "
                             f"longitude step {longitude_step!r} differ.")
        rainrate = np.asarray(self.rainrate)
        shape = (STAMPS_PER_DAY, latitude.size, longitude.size)
        if rainrate.dtype != np.float32 or rainrate.shape != shape:
            raise ValueError(f"rainrate must be a float32 array of shape {shape}; got {rainrate.dtype} with shape "
                             f"{rainrate.shape}. Convert other types explicitly before writing.")
        rainrate = rainrate.copy()
        rainrate[np.isnan(rainrate)] = _FILL32
        valid = rainrate != _FILL32
        if not np.all(np.isfinite(rainrate[valid])) or np.any(rainrate[valid] < 0):
            raise ValueError(f"rainrate must be finite and not negative, or {FILL_VALUE} where missing.")
        for name, array in (("latitude", latitude), ("longitude", longitude), ("rainrate", rainrate)):
            array.flags.writeable = False
            object.__setattr__(self, name, array)

    @property
    def stamps(self) -> np.ndarray:
        """The 24 hourly stamps ``day + h hours`` as ``datetime64[s]`` values."""
        return day_stamps([self.day])[0]

    @property
    def time_minutes(self) -> np.ndarray:
        """The ``time`` values written to the file: binary64 minutes since 1970-01-01 00:00:00."""
        return self.stamps.astype("datetime64[m]").astype(np.int64).astype(np.float64)


@dataclass(frozen=True)
class WrittenDay:
    """One file that ``export_rainyday_archive`` wrote.

    Parameters
    ----------
    path : pathlib.Path
        The file.
    day : numpy.datetime64
        Its calendar day.
    unseen_stamps : tuple of numpy.datetime64
        The stamps of the day that no store in the cache holds; the file holds ``FILL_VALUE`` at
        every cell of each.
    """

    path: Path
    day: np.datetime64
    unseen_stamps: tuple[np.datetime64, ...]


def day_file_name(prefix: str, day: object) -> str:
    """Return the archive file name ``<prefix>.<YYYYMMDD>.nc`` of a calendar day.

    Parameters
    ----------
    prefix : str
        The file-name prefix: not empty, without path separators, glob characters, white space,
        any of ``: < > | "`` (reserved in Windows file names) or a run of digits that RainyDay2's file-name date pattern would read as the date.
    day : numpy.datetime64 or str or datetime.date
        The calendar day.

    Returns
    -------
    str
        The file name.

    Raises
    ------
    ValueError
        If ``prefix`` or ``day`` is invalid.
    """
    return f"{_check_prefix(prefix)}.{str(_day(day)).replace('-', '')}.nc"


def _midnight(value: datetime) -> datetime:
    """Return the start of a datetime's calendar day."""
    return value.replace(hour=0, minute=0, second=0, microsecond=0)


def _naive(value: object, name: str) -> datetime:
    """Return a naive ``datetime.datetime``, or raise naming it."""
    if not isinstance(value, datetime):
        raise TypeError(f"{name} must be a datetime.datetime; got {type(value).__name__}.")
    if value.tzinfo is not None:
        raise ValueError(f"{name} must be a naive datetime; got {value!r}.")
    return value


def day_range(first: datetime, last: datetime) -> list[datetime]:
    """Return every calendar day from the day of ``first`` to the day of ``last``, inclusive, as midnights.

    Parameters
    ----------
    first : datetime.datetime
        A naive time in the first day.
    last : datetime.datetime
        A naive time in the last day.

    Returns
    -------
    list of datetime.datetime
        The midnight of each day, in order.

    Raises
    ------
    TypeError
        If an argument is not a ``datetime.datetime``.
    ValueError
        If an argument carries a time zone, or the last day precedes the first.
    """
    start, end = _midnight(_naive(first, "first")), _midnight(_naive(last, "last"))
    if end < start:
        raise ValueError(f"The last day {end.date()} precedes the first day {start.date()}.")
    days, day = [], start
    while day <= end:
        days.append(day)
        day += timedelta(days=1)
    return days


def storm_days(storm_start: datetime, steps: int, step_hours: float = 1.0) -> list[datetime]:
    """Return the calendar days whose daily files hold a storm's stamps.

    A storm's stamps run from one hour after its window start to the end of its last step,
    ``storm_start + steps * step_hours``; each daily file holds the stamps 00 through 23 of its day.

    Parameters
    ----------
    storm_start : datetime.datetime
        The storm's naive window start.
    steps : int
        The storm's number of steps, positive.
    step_hours : float, default 1
        The step length in hours, finite and positive.

    Returns
    -------
    list of datetime.datetime
        The midnight of each day, in order.

    Raises
    ------
    TypeError
        If ``storm_start`` is not a ``datetime.datetime``.
    ValueError
        If ``steps`` is not a positive integer or ``step_hours`` is not finite and positive.
    """
    start = _naive(storm_start, "storm_start")
    if isinstance(steps, (bool, np.bool_)):
        raise ValueError(f"steps must be a positive integer; got {steps!r}.")
    try:
        count = operator.index(steps)
    except TypeError:
        raise ValueError(f"steps must be a positive integer; got {steps!r}.") from None
    if count < 1:
        raise ValueError(f"steps must be a positive integer; got {steps!r}.")
    hours = float(step_hours)
    if not (math.isfinite(hours) and hours > 0.0):
        raise ValueError(f"step_hours must be finite and positive; got {step_hours!r}.")
    return day_range(start + timedelta(hours=1), start + timedelta(hours=count * hours))


def day_stamps(days: Sequence[object]) -> np.ndarray:
    """Return the hourly stamps 00 through 23 of each day, the stamps of its daily file.

    Parameters
    ----------
    days : sequence
        The calendar days (anything ``numpy.datetime64`` reads as a day).

    Returns
    -------
    numpy.ndarray
        ``(len(days), 24)`` stamps ``day + h hours`` as ``datetime64[s]``.

    Raises
    ------
    ValueError
        If a day is NaT.
    """
    values = np.asarray(days, dtype="datetime64[D]").reshape(-1)
    if np.isnat(values).any():
        raise ValueError("days must not hold NaT.")
    return values.astype("datetime64[s]")[:, None] + (np.arange(STAMPS_PER_DAY) * np.timedelta64(3600, "s"))[None, :]


def day_windows(days: Iterable[datetime]) -> list[tuple[datetime, int]]:
    """Return the archive window ``(start, hours)`` that holds each day's stamps 00 through 23.

    The window of ``hours`` hours from ``start`` reads the stamps ``start + 1 h`` through ``start + hours``, so
    the 24-hour window that starts at 23:00 of the day before holds exactly a day's stamps.

    Parameters
    ----------
    days : iterable of datetime.datetime
        The midnights of the days, as ``day_range`` or ``storm_days`` give them.

    Returns
    -------
    list of tuple
        ``(day - 1 h, 24)`` for each day, in order.

    Raises
    ------
    TypeError
        If a day is not a ``datetime.datetime``.
    ValueError
        If a day is not a naive midnight.
    """
    windows = []
    for day in days:
        value = _naive(day, "day")
        if value != _midnight(value):
            raise ValueError(f"A day must be a midnight; got {value!r}.")
        windows.append((value - timedelta(hours=1), STAMPS_PER_DAY))
    return windows


def day_scan_ranges(days: Sequence[object]) -> list[tuple[np.datetime64, np.datetime64, int]]:
    """Return, per calendar year, the range of 24-hour archive windows that holds the year's days.

    The days of one year are read as one scan from the window of its first day to the window of its last day
    (``day_windows``: the window of a day starts at 23:00 of the day before), with every day in between.

    Parameters
    ----------
    days : sequence
        The calendar days (anything ``numpy.datetime64`` reads as a day), in any order.

    Returns
    -------
    list of tuple
        ``(first window start, last window start, 24)`` for each year, in year order, the starts as
        ``datetime64[s]``.

    Raises
    ------
    ValueError
        If a day is NaT.
    """
    values = np.asarray(days, dtype="datetime64[D]")
    if np.isnat(values).any():
        raise ValueError("days must not hold NaT.")
    hour = np.timedelta64(1, "h")
    years = values.astype("datetime64[Y]")
    ranges = []
    for year in np.unique(years):
        group = values[years == year]
        ranges.append((group.min().astype("datetime64[s]") - hour, group.max().astype("datetime64[s]") - hour,
                       STAMPS_PER_DAY))
    return ranges


def rainyday_configuration(directory: str | Path, prefix: str) -> dict[str, Any]:
    """Return the RainyDay2 configuration entries that read an archive.

    Parameters
    ----------
    directory : str or pathlib.Path
        The archive directory, as RainyDay2 will see it, without the glob characters ``* ? [ ]``
        (RainyDay2 globs the path).
    prefix : str
        The archive's file-name prefix (see ``day_file_name``).

    Returns
    -------
    dict
        ``{"RAINPATH": "<directory>/<prefix>.*.nc", "VARIABLES": VARIABLES}`` with forward
        slashes in the path; ``VARIABLES`` is a fresh copy.

    Raises
    ------
    ValueError
        If ``directory`` or ``prefix`` is invalid.
    """
    root = Path(directory).as_posix()
    if _GLOB_CHARACTERS & set(root):
        raise ValueError(f"directory must hold no glob character (* ? [ ]), which RainyDay2 would expand; "
                         f"got {root!r}.")
    return {"RAINPATH": f"{root}/{_check_prefix(prefix)}.*.nc", "VARIABLES": dict(VARIABLES)}


def _check_compression(compression_level: object) -> int:
    """Return a zlib compression level from 0 (none) through 9."""
    if isinstance(compression_level, bool):
        raise ValueError(f"compression_level must be an integer from 0 through 9; got {compression_level!r}.")
    try:
        level = operator.index(compression_level)
    except TypeError:
        raise ValueError(f"compression_level must be an integer from 0 through 9; got {compression_level!r}.") from None
    if not 0 <= level <= 9:
        raise ValueError(f"compression_level must be an integer from 0 through 9; got {level}.")
    return level


def write_rainyday_day(path: str | Path, rainfall: DailyRainfall, *, compression_level: int = 4) -> Path:
    """Write one day of rainfall to one archive file.

    The file is written to a unique ``.partial`` file beside ``path`` and renamed over ``path``,
    so a reader sees the previous file or the complete new one. ``rainrate`` is stored in chunks
    of one stamp, zlib-compressed with the byte shuffle when ``compression_level`` is positive;
    compression changes the bytes, never the values.

    Parameters
    ----------
    path : str or pathlib.Path
        The destination; its directory is created when missing. Name it with ``day_file_name``
        so RainyDay2 finds it.
    rainfall : DailyRainfall
        The day to write.
    compression_level : int, default 4
        The zlib level from 1 through 9, or 0 for no compression.

    Returns
    -------
    pathlib.Path
        ``path``.

    Raises
    ------
    TypeError
        If ``rainfall`` is not a ``DailyRainfall``.
    ValueError
        If ``compression_level`` is not an integer from 0 through 9.
    ImportError
        If netCDF4 is not installed.
    OSError
        If the file cannot be written or renamed.
    """
    from stochastics.gridded._files import replace_with_retry, reserved_partial

    if not isinstance(rainfall, DailyRainfall):
        raise TypeError(f"rainfall must be a DailyRainfall; got {type(rainfall).__name__}.")
    level = _check_compression(compression_level)
    netcdf = _netcdf()
    destination = Path(path)
    rows, columns = rainfall.latitude.size, rainfall.longitude.size
    with reserved_partial(destination) as temporary:
        with netcdf.Dataset(temporary, "w", format="NETCDF4") as dataset:
            dataset.createDimension(_TIME, STAMPS_PER_DAY)
            dataset.createDimension(_LATITUDE, rows)
            dataset.createDimension(_LONGITUDE, columns)
            time = dataset.createVariable(_TIME, "f8", (_TIME,))
            time.setncatts({"units": TIME_UNITS, "calendar": CALENDAR})
            latitude = dataset.createVariable(_LATITUDE, "f8", (_LATITUDE,))
            latitude.setncatts({"units": "degrees_north"})
            longitude = dataset.createVariable(_LONGITUDE, "f8", (_LONGITUDE,))
            longitude.setncatts({"units": "degrees_east"})
            compression = {"zlib": True, "complevel": level, "shuffle": True} if level else {}
            rain = dataset.createVariable(_RAIN_NAME, "f4", _DIMENSIONS, fill_value=_FILL32,
                                          chunksizes=(1, rows, columns), **compression)
            rain.setncatts({"units": RAINRATE_UNITS})
            for variable in (time, latitude, longitude, rain):
                variable.set_auto_maskandscale(False)
            time[:] = rainfall.time_minutes
            latitude[:] = rainfall.latitude
            longitude[:] = rainfall.longitude
            rain[:] = rainfall.rainrate
    replace_with_retry(temporary, destination)
    return destination


def write_rainyday_archive(directory: str | Path, prefix: str, days: Iterable[DailyRainfall], *,
                           compression_level: int = 4) -> tuple[Path, ...]:
    """Write caller-supplied days as an archive ``<directory>/<prefix>.<YYYYMMDD>.nc``.

    Parameters
    ----------
    directory : str or pathlib.Path
        The archive directory; created when missing.
    prefix : str
        The file-name prefix (see ``day_file_name``).
    days : iterable of DailyRainfall
        The days, each at most once, all on one grid (bitwise-equal coordinates).
    compression_level : int, default 4
        The zlib level, as ``write_rainyday_day`` takes it.

    Returns
    -------
    tuple of pathlib.Path
        The files written, in the order of ``days``.

    Raises
    ------
    TypeError
        If an item of ``days`` is not a ``DailyRainfall``.
    ValueError
        If ``days`` is empty, repeats a day, or mixes grids, or ``prefix`` or
        ``compression_level`` is invalid. Nothing is written then.
    ImportError
        If netCDF4 is not installed.
    OSError
        If a file cannot be written.
    """
    _check_prefix(prefix)
    _check_compression(compression_level)
    items = list(days)
    if not items:
        raise ValueError("days must hold at least one DailyRainfall.")
    for item in items:
        if not isinstance(item, DailyRainfall):
            raise TypeError(f"days must hold DailyRainfall values; got {type(item).__name__}.")
    seen: set[np.datetime64] = set()
    first = items[0]
    for item in items:
        if item.day in seen:
            raise ValueError(f"The day {item.day} appears more than once.")
        seen.add(item.day)
        if not (np.array_equal(item.latitude, first.latitude) and np.array_equal(item.longitude, first.longitude)):
            raise ValueError(f"The grid of {item.day} differs from the grid of {first.day}; an archive has one grid.")
    root = Path(directory)
    return tuple(write_rainyday_day(root / day_file_name(prefix, item.day), item,
                                    compression_level=compression_level) for item in items)


def _grid(geometry: ScanGeometry | GeometryGrid) -> GeometryGrid:
    """Return the grid of a scan geometry, or the grid itself."""
    from stochastics.gridded.scan_geometry import GeometryGrid, ScanGeometry

    if isinstance(geometry, ScanGeometry):
        return geometry.grid
    if isinstance(geometry, GeometryGrid):
        return geometry
    raise TypeError(f"geometry must be a ScanGeometry or a GeometryGrid; got {type(geometry).__name__}.")


def export_rainyday_archive(cache: ChunkCache, geometry: ScanGeometry | GeometryGrid, days: Iterable[object],
                            directory: str | Path, prefix: str = "AORC", *,
                            compression_level: int = 4) -> tuple[WrittenDay, ...]:
    """Write the AORC rainfall of a scan geometry's grid window as an archive, one file per day.

    For each day the 24 stamps 00 through 23 are read from the chunk cache with a
    ``stochastics.gridded.stamps.StampReader`` over the grid window and decoded with
    ``rainrate_from_counts``; a stamp no store holds is written as ``FILL_VALUE`` everywhere and
    reported in ``WrittenDay.unseen_stamps``. The coordinates are the binary64 AORC values over
    the window, read from the store of each day's year; every such store must agree bitwise, and
    row 0 and column 0 must equal the grid's ``lat_first`` and ``lon_first``. Days are written in
    the order given; the network is never used.

    Parameters
    ----------
    cache : stochastics.gridded.cache.ChunkCache
        Cache holding the stores of the days' years and every chunk the window needs at their
        stamps (or the chunk recorded absent).
    geometry : ScanGeometry or GeometryGrid
        The scan geometry, or its grid, whose window is written.
    days : iterable
        Calendar days, each at most once; anything ``numpy.datetime64`` reads as a whole day.
    directory : str or pathlib.Path
        The archive directory; created when missing.
    prefix : str, default "AORC"
        The file-name prefix (see ``day_file_name``).
    compression_level : int, default 4
        The zlib level, as ``write_rainyday_day`` takes it.

    Returns
    -------
    tuple of WrittenDay
        One entry per day, in the order of ``days``.

    Raises
    ------
    TypeError
        If ``geometry`` is neither a ``ScanGeometry`` nor a ``GeometryGrid``.
    ValueError
        If ``days`` is empty or repeats a day, ``prefix`` or ``compression_level`` is invalid,
        the stores' coordinates disagree or do not match the grid, or the grid is not square in
        RainyDay2's sense.
    LookupError
        If a day's year is not in the cache's availability snapshot, or no store holds any stamp
        of a day; the files of earlier days stay written.
    FileNotFoundError
        If the snapshot records a day's store as absent.
    stochastics.gridded.stamps.MissingChunkError
        If an object a read needs is neither cached nor recorded absent.
    ImportError
        If netCDF4 or the ``gridded`` extra is not installed.
    OSError
        If a file cannot be written.
    """
    from stochastics.gridded.stamps import StampReader, read_store_coordinates

    grid = _grid(geometry)
    _check_prefix(prefix)
    _check_compression(compression_level)
    _netcdf()
    if isinstance(days, (str, bytes)):
        raise ValueError("days must be a collection of days, not a single string.")
    day_list = [_day(day) for day in days]
    if not day_list:
        raise ValueError("days must hold at least one day.")
    if len(set(day_list)) != len(day_list):
        raise ValueError("days must not repeat a day.")
    window = grid.window
    years = sorted({_year(day) for day in day_list})
    snapshot = cache.read_snapshot()
    unprobed = [year for year in years if year not in snapshot]
    if unprobed:
        raise LookupError(f"The store years {unprobed} are not in the store availability snapshot of the cache at "
                          f"{cache.root}; probe them with StoreFetcher.probe_stores first.")
    latitude = longitude = None
    for year in years:
        coordinates = read_store_coordinates(cache, year)
        window_latitude = coordinates.latitude[window.lat_start : window.lat_stop]
        window_longitude = coordinates.longitude[window.lon_start : window.lon_stop]
        if window_latitude.shape != (grid.rows,) or window_longitude.shape != (grid.columns,):
            raise ValueError(f"The grid window {window} extends beyond the coordinates of the {year} store.")
        if latitude is None:
            latitude, longitude = window_latitude, window_longitude
            if latitude[0] != grid.lat_first or longitude[0] != grid.lon_first:
                raise ValueError(f"The {year} store's coordinates at the window origin ({longitude[0]!r}, "
                                 f"{latitude[0]!r}) differ from the grid's ({grid.lon_first!r}, {grid.lat_first!r}).")
        elif not (np.array_equal(window_latitude, latitude) and np.array_equal(window_longitude, longitude)):
            raise ValueError(f"The coordinates of the {year} store differ from those of the {years[0]} store "
                             "over the grid window.")
    reader = StampReader(cache, window, years=years)
    root = Path(directory)
    written: list[WrittenDay] = []
    for day in day_list:
        rainrate = np.empty((STAMPS_PER_DAY, grid.rows, grid.columns), dtype=np.float32)
        unseen: list[np.datetime64] = []
        stamps = day_stamps([day])[0]
        for hour, stamp in enumerate(stamps):
            counts = reader.frame(stamp)
            if counts is None:
                unseen.append(stamp)
                rainrate[hour] = _FILL32
            else:
                rainrate[hour] = rainrate_from_counts(counts)
        if len(unseen) == STAMPS_PER_DAY:
            raise LookupError(f"No store in the cache at {cache.root} holds any stamp of {day}.")
        rainfall = DailyRainfall(day=day, latitude=latitude, longitude=longitude, rainrate=rainrate)
        path = write_rainyday_day(root / day_file_name(prefix, day), rainfall, compression_level=compression_level)
        written.append(WrittenDay(path=path, day=day, unseen_stamps=tuple(unseen)))
    return tuple(written)


def read_rainyday_day(path: str | Path) -> DailyRainfall:
    """Read one archive file back, checking it against the contract.

    Parameters
    ----------
    path : str or pathlib.Path
        An archive file.

    Returns
    -------
    DailyRainfall
        The file's day, coordinates and ``rainrate`` values bit for bit, with ``FILL_VALUE`` kept
        where missing.

    Raises
    ------
    ValueError
        If the file's dimensions, variables, types or attributes differ from the contract, or
        its times are not the 24 hourly stamps 00 through 23 of one day.
    ImportError
        If netCDF4 is not installed.
    OSError
        If the file cannot be read.
    """
    netcdf = _netcdf()
    source = Path(path)
    with netcdf.Dataset(source, "r") as dataset:
        dataset.set_auto_maskandscale(False)
        dimensions = {name: len(dimension) for name, dimension in dataset.dimensions.items()}
        if list(dimensions) != list(_DIMENSIONS) or dimensions[_TIME] != STAMPS_PER_DAY:
            raise ValueError(f"{source} must have the dimensions time (24), latitude and longitude; got {dimensions}.")
        variables = dataset.variables
        for name, dtype, dims in ((_TIME, "f8", (_TIME,)), (_LATITUDE, "f8", (_LATITUDE,)),
                                  (_LONGITUDE, "f8", (_LONGITUDE,)), (_RAIN_NAME, "f4", _DIMENSIONS)):
            if name not in variables or variables[name].dtype != np.dtype(dtype) or variables[name].dimensions != dims:
                raise ValueError(f"{source} must hold the {np.dtype(dtype)} variable {name}{dims}.")
        time = variables[_TIME]
        if getattr(time, "units", None) != TIME_UNITS or getattr(time, "calendar", None) != CALENDAR:
            raise ValueError(f"{source}: time must have units {TIME_UNITS!r} and calendar {CALENDAR!r}.")
        rain = variables[_RAIN_NAME]
        fill = getattr(rain, "_FillValue", None)
        if getattr(rain, "units", None) != RAINRATE_UNITS or fill is None or np.float32(fill) != _FILL32:
            raise ValueError(f"{source}: rainrate must have units {RAINRATE_UNITS!r} and _FillValue {FILL_VALUE}.")
        minutes = np.asarray(time[:], dtype=np.float64)
        latitude = np.asarray(variables[_LATITUDE][:], dtype=np.float64)
        longitude = np.asarray(variables[_LONGITUDE][:], dtype=np.float64)
        rainrate = np.asarray(rain[:], dtype=np.float32)
    if not np.all(np.isfinite(minutes)) or np.any(minutes != np.trunc(minutes)):
        raise ValueError(f"{source}: time must hold whole minutes.")
    stamps = minutes.astype(np.int64).astype("datetime64[m]")
    day = stamps[0].astype("datetime64[D]")
    expected = day.astype("datetime64[m]") + np.arange(STAMPS_PER_DAY) * np.timedelta64(60, "m")
    if not np.array_equal(stamps, expected):
        raise ValueError(f"{source}: time must hold the stamps 00 through 23 of one day.")
    return DailyRainfall(day=day, latitude=latitude, longitude=longitude, rainrate=rainrate)
