"""GHCN-Daily station records: precipitation and daily temperature extremes from ``.dly`` files.

The reader is offline-first: it parses a station's fixed-width ``.dly`` file already on disk (the
format of the GHCN-Daily ``readme.txt``, section III) and never touches the network.
``fetch_ghcn_daily`` is the optional download of one station file over HTTPS; nothing is fetched at
import.

The station metadata files (``readme.txt``, sections IV and VII) are read the same way:
``read_ghcn_stations`` parses ``ghcnd-stations.txt`` into a ``StationTable``, ``read_ghcn_inventory``
parses ``ghcnd-inventory.txt`` into an ``InventoryTable``, ``fetch_ghcn_metadata`` downloads both, and
``nearest_stations`` picks the gauges nearest a point by WGS84 geodesic distance (pyproj, the
``domain`` extra).

The per-station CSV files of the ``by_station`` directory (one observation per line) are the other
published layout: ``read_ghcn_csv_precipitation`` reads a station's daily precipitation from one onto a
caller's day axis, and ``fetch_ghcn_station_csv`` downloads one.

In a ``.dly`` file each line holds one station, year, month and element: ``ID`` (columns 1-11), ``YEAR`` (12-15),
``MONTH`` (16-17), ``ELEMENT`` (18-21), then 31 day groups of ``VALUE`` (5 characters), ``MFLAG``,
``QFLAG`` and ``SFLAG`` (one character each). ``-9999`` marks a missing value, including the day
groups beyond a month's length.

Conventions
-----------
- **Calendar.** GHCN-Daily days are the observer's local days. Day ``d`` sits at tick ``d 00:00``
  with ``time_basis="local"``; 29 February is an ordinary day.
- **Validity.** A day is valid for an element when its value is not ``-9999`` and its quality flag
  is blank (passed every quality check), unless the flag is listed in ``accept_quality_flags``.
  Measurement flags are kept as they are (a trace, ``T``, is already a zero value).
- **Units.** ``PRCP`` is stored in tenths of millimetres, ``TMAX`` and ``TMIN`` (and ``TAVG``) in
  tenths of degrees Celsius, ``SNOW`` and ``SNWD`` in millimetres. The record carries depths in mm or
  in and temperatures in degC or degF; series are named after the elements in lower case.
"""

from __future__ import annotations

import gzip
import math
import os
import re
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path

import numpy as np

from stochastics.records._common import date_ticks, download, read_text
from stochastics.records.series import RecordSeries, unit_system

__all__ = [
    "GHCN_BASE_URL",
    "InventoryTable",
    "StationTable",
    "fetch_ghcn_daily",
    "fetch_ghcn_metadata",
    "fetch_ghcn_station_csv",
    "nearest_stations",
    "read_ghcn_csv_precipitation",
    "read_ghcn_daily",
    "read_ghcn_inventory",
    "read_ghcn_stations",
]

GHCN_BASE_URL = "https://www.ncei.noaa.gov/pub/data/ghcn/daily/all"
"""Directory of the per-station GHCN-Daily ``.dly`` files."""

# The divisor from the stored integer to the unit: dividing by 10 gives the correctly rounded tenth (3 / 10 is 0.3,
# while 3 * 0.1 is 0.30000000000000004).
_ELEMENTS = {"PRCP": (10.0, "mm"), "SNOW": (1.0, "mm"), "SNWD": (1.0, "mm"), "TMAX": (10.0, "degC"),
             "TMIN": (10.0, "degC"), "TAVG": (10.0, "degC")}
_MISSING = -9999
# The published identifiers are eleven characters of letters (CoCoRaHS ids carry lower case, such as US10adam001), digits,
# hyphens and underscores (BR00A6-0010, US10box_001).
_STATION = re.compile(r"^[A-Za-z0-9_-]{11}$")
_DAY_TICKS = 864_000_000_000


def read_ghcn_daily(path: str | os.PathLike[str], *, elements: Sequence[str] = ("PRCP", "TMAX", "TMIN"),
                    units: str = "si", accept_quality_flags: Sequence[str] = (), start: str | None = None,
                    end: str | None = None, record_id: str = "") -> RecordSeries:
    """Read a GHCN-Daily ``.dly`` station file into a daily record.

    Parameters
    ----------
    path : path-like
        The station's ``.dly`` file.
    elements : sequence of str, default ("PRCP", "TMAX", "TMIN")
        The elements to read; each must occur in the file. Known: PRCP, SNOW, SNWD, TMAX, TMIN, TAVG.
    units : {"si", "us"}, default "si"
        The unit system of the record (mm and degC, or in and degF).
    accept_quality_flags : sequence of str, default ()
        Quality flags that do not make a day a gap (by default every flagged day is a gap).
    start, end : str, optional
        Inclusive ISO dates bounding the record; by default the first and last month of the file
        holding any requested element.
    record_id : str, default ""
        The record identity; ``"ghcn:<station>"`` when empty.

    Returns
    -------
    RecordSeries
        One series per element (``"prcp"``, ``"tmax"``, ...) on a daily calendar, ``time_basis="local"``;
        the default kNN features are the requested elements in order.

    Raises
    ------
    ValueError
        If an element is unknown or absent, a line is malformed, the file mixes stations, or a month
        repeats for an element.
    """
    path = Path(path)
    system = unit_system(units)
    wanted = tuple(element.upper() for element in elements)
    unknown = [element for element in wanted if element not in _ELEMENTS]
    if unknown or not wanted or len(set(wanted)) != len(wanted):
        raise ValueError(f"elements must be distinct members of {sorted(_ELEMENTS)}; got {list(elements)}.")
    accepted = frozenset(accept_quality_flags)
    months: dict[str, dict[tuple[int, int], tuple[np.ndarray, np.ndarray]]] = {element: {} for element in wanted}
    station = ""
    for number, line in enumerate(read_text(path).splitlines(), start=1):
        if not line.strip():
            continue
        if len(line) < 21 + 31 * 8:
            line = line.ljust(21 + 31 * 8)
        identifier, element = line[0:11], line[17:21]
        if station and identifier != station:
            raise ValueError(f"{path.name} line {number}: station {identifier!r} differs from {station!r}.")
        station = identifier
        if element not in months:
            continue
        try:
            year, month = int(line[11:15]), int(line[15:17])
            raw = np.array([int(line[21 + 8 * day : 26 + 8 * day]) for day in range(31)], dtype=np.int64)
        except ValueError:
            raise ValueError(f"{path.name} line {number}: malformed GHCN-Daily record.") from None
        if not 1 <= month <= 12:
            raise ValueError(f"{path.name} line {number}: month {month} is out of range.")
        flags = [line[27 + 8 * day] for day in range(31)]
        good = (raw != _MISSING) & np.array([flag == " " or flag in accepted for flag in flags])
        if (year, month) in months[element]:
            raise ValueError(f"{path.name} line {number}: {element} {year}-{month:02d} occurs twice.")
        months[element][(year, month)] = (raw, good)
    missing = [element for element in wanted if not months[element]]
    if missing:
        raise ValueError(f"{path.name} holds no {missing} records.")
    keys = sorted({key for element in wanted for key in months[element]})
    first_day = date.fromisoformat(start) if start else date(keys[0][0], keys[0][1], 1)
    if end:
        last_day = date.fromisoformat(end)
    else:
        year, month = keys[-1]
        last_day = date(year + (month == 12), month % 12 + 1, 1) - timedelta(days=1)
    if last_day < first_day:
        raise ValueError("end must not precede start.")
    origin = date_ticks(first_day)
    count = last_day.toordinal() - first_day.toordinal() + 1
    calendar = origin + np.arange(count, dtype=np.int64) * _DAY_TICKS
    values, valid, labels = {}, {}, {}
    for element in wanted:
        divisor, label = _ELEMENTS[element]
        data = np.full(count, np.nan)
        mask = np.zeros(count, dtype=bool)
        for (year, month), (raw, good) in months[element].items():
            month_start = date(year, month, 1).toordinal()
            length = (date(year + (month == 12), month % 12 + 1, 1).toordinal() - month_start)
            offset = month_start - first_day.toordinal()
            for day in range(length):
                position = offset + day
                if 0 <= position < count and good[day]:
                    data[position] = raw[day] / divisor
                    mask[position] = True
        name = element.lower()
        values[name], valid[name], labels[name] = data, mask, label
    record = RecordSeries(calendar, 24.0, values, labels, valid=valid, time_basis="local",
                          record_id=record_id or f"ghcn:{station}", default_features=tuple(values),
                          sources={"station": station, "file": path.name})
    return record.to_units(system)


def fetch_ghcn_daily(station: str, path: str | os.PathLike[str], *, base_url: str = GHCN_BASE_URL,
                     timeout: float = 120.0) -> Path:
    """Download one GHCN-Daily station file into ``path`` (optional; HTTPS only).

    Parameters
    ----------
    station : str
        The eleven-character GHCN station identifier, for example ``"USW00013904"``.
    path : path-like
        Destination file, written atomically.
    base_url : str, default GHCN_BASE_URL
        The directory holding ``<station>.dly``; an HTTPS URL.
    timeout : float, default 120.0
        Request timeout in seconds.

    Returns
    -------
    pathlib.Path
        The written file, ready for ``read_ghcn_daily``.

    Raises
    ------
    ValueError
        If the station identifier is malformed or the URL is not HTTPS.
    urllib.error.URLError
        If the transfer fails.
    """
    if not _STATION.fullmatch(str(station)):
        raise ValueError(f"station must be an eleven-character GHCN identifier; got {station!r}.")
    return download(f"{base_url.rstrip('/')}/{station}.dly", path, timeout)


_METADATA_FILES = ("ghcnd-stations.txt", "ghcnd-inventory.txt")
_MISSING_ELEVATION = -999.9
_ELEMENT = re.compile(r"^[A-Z0-9]{4}$")


def _frozen(values: np.ndarray) -> np.ndarray:
    values.flags.writeable = False
    return values


@dataclass(frozen=True, eq=False)
class StationTable:
    """GHCN-Daily stations, columnar and sorted by identifier (or by distance from ``nearest_stations``).

    Parameters
    ----------
    ids : tuple of str
        The eleven-character station identifiers.
    latitude, longitude : numpy.ndarray
        Decimal degrees (WGS84), read-only float64 arrays.
    elevation_m : numpy.ndarray
        Elevation in metres, read-only float64; NaN where the file records it as missing (``-999.9``).
    names : tuple of str
        Station names, surrounding blanks removed.
    distance_m : numpy.ndarray or None, default None
        Geodesic distance in metres from the query point of ``nearest_stations``; None for a table read
        from a file.
    """

    ids: tuple[str, ...]
    latitude: np.ndarray
    longitude: np.ndarray
    elevation_m: np.ndarray
    names: tuple[str, ...]
    distance_m: np.ndarray | None = None

    def __len__(self) -> int:
        """Return the number of stations."""
        return len(self.ids)

    def _take(self, order: np.ndarray, distance: np.ndarray | None) -> StationTable:
        return StationTable(tuple(self.ids[i] for i in order), _frozen(self.latitude[order].copy()),
                            _frozen(self.longitude[order].copy()), _frozen(self.elevation_m[order].copy()),
                            tuple(self.names[i] for i in order),
                            None if distance is None else _frozen(np.asarray(distance, dtype=np.float64).copy()))


@dataclass(frozen=True, eq=False)
class InventoryTable:
    """GHCN-Daily element periods of record, columnar and stable-sorted by (identifier, element).

    Parameters
    ----------
    ids : tuple of str
        The station identifier of each row.
    elements : tuple of str
        The element of each row (``"PRCP"``, ``"TMAX"``, ...).
    first_year, last_year : numpy.ndarray
        The first and last year holding unflagged data for the element, read-only int64 arrays.
    """

    ids: tuple[str, ...]
    elements: tuple[str, ...]
    first_year: np.ndarray
    last_year: np.ndarray

    def __len__(self) -> int:
        """Return the number of rows."""
        return len(self.ids)


def _lines(path: Path) -> list[tuple[int, str]]:
    return [(number, line) for number, line in enumerate(read_text(path).splitlines(), start=1) if line.strip()]


def read_ghcn_stations(path: str | os.PathLike[str], *, sort: bool = True) -> StationTable:
    """Read the GHCN-Daily station list ``ghcnd-stations.txt`` (``readme.txt`` section IV).

    The fixed-width columns are ID 1-11, LATITUDE 13-20, LONGITUDE 22-30, ELEVATION 32-37 (metres,
    ``-999.9`` missing) and NAME 42-71; STATE, the GSN and HCN/CRN flags and the WMO ID are not kept.

    Parameters
    ----------
    path : path-like
        The station list.
    sort : bool, default True
        Stable-sort the stations by identifier; False keeps the file's order (the published list is
        grouped by country code, not sorted).

    Returns
    -------
    StationTable
        The stations, stable-sorted by identifier or in file order.

    Raises
    ------
    ValueError
        If a line is malformed, a coordinate is out of range, or an identifier occurs twice.
    """
    path = Path(path)
    ids, latitude, longitude, elevation, names = [], [], [], [], []
    for number, line in _lines(path):
        identifier = line[0:11]
        try:
            if not _STATION.fullmatch(identifier):
                raise ValueError
            lat, lon, height = float(line[12:20]), float(line[21:30]), float(line[31:37])
        except ValueError:
            raise ValueError(f"{path.name} line {number}: malformed GHCN-Daily station record.") from None
        if not (-90.0 <= lat <= 90.0 and -180.0 <= lon <= 180.0 and math.isfinite(height)):
            raise ValueError(f"{path.name} line {number}: coordinates out of range.")
        ids.append(identifier)
        latitude.append(lat)
        longitude.append(lon)
        elevation.append(math.nan if height == _MISSING_ELEVATION else height)
        names.append(line[41:71].strip())
    if not ids:
        raise ValueError(f"{path.name} holds no station.")
    order = np.argsort(np.array(ids), kind="stable")
    sorted_ids = [ids[i] for i in order]
    for first, second in zip(sorted_ids, sorted_ids[1:], strict=False):
        if first == second:
            raise ValueError(f"{path.name}: station {first!r} occurs twice.")
    table = StationTable(tuple(ids), np.array(latitude), np.array(longitude), np.array(elevation), tuple(names))
    return table._take(order if sort else np.arange(len(ids)), None)


def read_ghcn_inventory(path: str | os.PathLike[str]) -> InventoryTable:
    """Read the GHCN-Daily inventory ``ghcnd-inventory.txt`` (``readme.txt`` section VII).

    The fixed-width columns are ID 1-11, LATITUDE 13-20, LONGITUDE 22-30, ELEMENT 32-35, FIRSTYEAR 37-40
    and LASTYEAR 42-45; the coordinates repeat the station list and are not kept.

    Parameters
    ----------
    path : path-like
        The inventory.

    Returns
    -------
    InventoryTable
        One row per station and element, stable-sorted by (identifier, element).

    Raises
    ------
    ValueError
        If a line is malformed, a last year precedes its first year, or a station and element occur twice.
    """
    path = Path(path)
    ids, elements, first_year, last_year = [], [], [], []
    for number, line in _lines(path):
        identifier, element = line[0:11], line[31:35]
        try:
            if not _STATION.fullmatch(identifier) or not _ELEMENT.fullmatch(element):
                raise ValueError
            first, last = int(line[36:40]), int(line[41:45])
        except ValueError:
            raise ValueError(f"{path.name} line {number}: malformed GHCN-Daily inventory record.") from None
        if last < first:
            raise ValueError(f"{path.name} line {number}: last year {last} precedes first year {first}.")
        ids.append(identifier)
        elements.append(element)
        first_year.append(first)
        last_year.append(last)
    if not ids:
        raise ValueError(f"{path.name} holds no inventory row.")
    order = np.lexsort((np.array(elements), np.array(ids)))
    keys = [(ids[i], elements[i]) for i in order]
    for first, second in zip(keys, keys[1:], strict=False):
        if first == second:
            raise ValueError(f"{path.name}: {first[1]} of station {first[0]!r} occurs twice.")
    return InventoryTable(tuple(key[0] for key in keys), tuple(key[1] for key in keys),
                          _frozen(np.array(first_year, dtype=np.int64)[order]),
                          _frozen(np.array(last_year, dtype=np.int64)[order]))


def _daily_root(base_url: object) -> str:
    """Return the GHCN-Daily directory of ``base_url``: the URL itself, or its parent when it ends in ``/all``."""
    if not isinstance(base_url, str):
        raise TypeError(f"base_url must be a string; got {type(base_url).__name__}.")
    root = base_url.rstrip("/")
    if root.endswith("/all"):
        root = root[: -len("/all")]
    return root


def fetch_ghcn_metadata(directory: str | os.PathLike[str], *, base_url: str = GHCN_BASE_URL,
                        timeout: float = 300.0, overwrite: bool = True) -> tuple[Path, Path]:
    """Download ``ghcnd-stations.txt`` and ``ghcnd-inventory.txt`` into ``directory`` (optional; HTTPS only).

    Parameters
    ----------
    directory : path-like
        Destination directory, created when absent; each file is written atomically.
    base_url : str, default GHCN_BASE_URL
        The GHCN-Daily directory. The metadata files sit beside the per-station ``all`` directory, so a
        URL ending in ``/all`` (the default) resolves to its parent.
    timeout : float, default 300.0
        Request timeout in seconds, per file.
    overwrite : bool, default True
        Download both files; False keeps a file already in ``directory`` and downloads only a missing one,
        so a local cache stays as it was read.

    Returns
    -------
    tuple of pathlib.Path
        The station list and the inventory, ready for ``read_ghcn_stations`` and ``read_ghcn_inventory``.

    Raises
    ------
    TypeError
        If ``base_url`` is not a string.
    ValueError
        If the URL is not HTTPS.
    urllib.error.URLError
        If a transfer fails.
    """
    root = _daily_root(base_url)
    target = Path(directory)
    target.mkdir(parents=True, exist_ok=True)
    stations, inventory = (target / name if not overwrite and (target / name).exists()
                           else download(f"{root}/{name}", target / name, timeout) for name in _METADATA_FILES)
    return stations, inventory


_STATION_CSV_COLUMNS = 8


def fetch_ghcn_station_csv(station: str, path: str | os.PathLike[str], *, base_url: str = GHCN_BASE_URL,
                           timeout: float = 120.0) -> Path:
    """Download one station's ``by_station/<station>.csv.gz`` file into ``path`` (optional; HTTPS only).

    Parameters
    ----------
    station : str
        The eleven-character GHCN station identifier.
    path : path-like
        Destination file, written atomically.
    base_url : str, default GHCN_BASE_URL
        The GHCN-Daily directory; the ``by_station`` directory sits beside ``all``, so a URL ending in
        ``/all`` resolves to its parent.
    timeout : float, default 120.0
        Request timeout in seconds.

    Returns
    -------
    pathlib.Path
        The written file, ready for ``read_ghcn_csv_precipitation``.

    Raises
    ------
    TypeError
        If ``base_url`` is not a string.
    ValueError
        If the station identifier is malformed or the URL is not HTTPS.
    urllib.error.URLError
        If the transfer fails.
    """
    if not _STATION.fullmatch(str(station)):
        raise ValueError(f"station must be an eleven-character GHCN identifier; got {station!r}.")
    return download(f"{_daily_root(base_url)}/by_station/{station}.csv.gz", path, timeout)


_CSV_DIVISORS = {"in": None, "mm": 10.0}
_INCHES_PER_TENTH_MM = 1.0 / 254.0


def read_ghcn_csv_precipitation(path: str | os.PathLike[str], days: object, *, units: str = "in") -> np.ndarray:
    """Read a station's daily precipitation from its ``by_station`` CSV file onto a day axis.

    The file (gzip-compressed or plain) holds one observation per line: ``ID,YYYYMMDD,ELEMENT,VALUE,MFLAG,QFLAG,
    SFLAG,OBS-TIME``, values in tenths of a millimetre for ``PRCP``. Only ``PRCP`` lines are read. A value is
    missing when its quality flag is set or its measurement flag is ``P`` (missing, presumed zero), so a
    window total that touches it is missing too; this differs from ``read_ghcn_daily``, which keeps a ``P``
    value. When a day occurs twice, its first line stands.

    Parameters
    ----------
    path : path-like
        The station file, ``<station>.csv.gz`` or ``<station>.csv``.
    days : array_like
        The days to fill (``datetime64[D]``), ascending and consecutive; observations outside them are left out.
    units : {"in", "mm"}, default "in"
        The depth unit: inches (tenths of a millimetre times ``1 / 254``) or millimetres (tenths divided by 10).

    Returns
    -------
    numpy.ndarray
        The daily depths aligned with ``days``; NaN where missing.

    Raises
    ------
    ValueError
        If ``units`` is unknown or ``days`` is not one-dimensional.
    """
    if units not in _CSV_DIVISORS:
        raise ValueError(f"units must be one of {sorted(_CSV_DIVISORS)}; got {units!r}.")
    axis = np.asarray(days, dtype="datetime64[D]")
    if axis.ndim != 1:
        raise ValueError("days must be one-dimensional.")
    source = Path(path)
    opener = gzip.open if source.suffix == ".gz" else open
    stamps, values = [], []
    with opener(source, "rt", encoding="utf-8") as lines:
        for line in lines:
            fields = line.split(",", _STATION_CSV_COLUMNS - 1)
            if fields[2] == "PRCP" and not fields[5] and fields[4] != "P":
                stamp = fields[1]
                stamps.append(f"{stamp[:4]}-{stamp[4:6]}-{stamp[6:]}")
                values.append(float(fields[3]))
    out = np.full(axis.size, np.nan)
    if not stamps or axis.size == 0:
        return out
    index = (np.array(stamps, dtype="datetime64[D]") - axis[0]).astype(np.int64)
    keep = (index >= 0) & (index < axis.size)
    index, kept = index[keep], np.array(values)[keep]
    _, first = np.unique(index, return_index=True)
    divisor = _CSV_DIVISORS[units]
    out[index[first]] = kept[first] * _INCHES_PER_TENTH_MM if divisor is None else kept[first] / divisor
    return out


def nearest_stations(stations: StationTable, inventory: InventoryTable, longitude: float, latitude: float, *,
                     count: int = 20, element: str = "PRCP", min_years: int = 20) -> StationTable:
    """Return the stations nearest a point that hold ``element`` over at least ``min_years`` years.

    A station qualifies when its inventory row for ``element`` spans ``last_year - first_year + 1 >=
    min_years`` years (the inventory span, not a count of complete years; completeness is judged on
    the record itself). Distances are WGS84 geodesics (``pyproj.Geod``, the ``domain`` extra); the
    order is by distance, ties broken by identifier.

    Parameters
    ----------
    stations : StationTable
        The candidate stations.
    inventory : InventoryTable
        Their periods of record; stations without a row for ``element`` are skipped.
    longitude, latitude : float
        The query point in decimal degrees (WGS84).
    count : int, default 20
        The largest number of stations returned.
    element : str, default "PRCP"
        The required element.
    min_years : int, default 20
        The shortest qualifying span in years.

    Returns
    -------
    StationTable
        At most ``count`` stations, nearest first, with ``distance_m`` set; empty when none qualifies.

    Raises
    ------
    TypeError
        If ``stations`` or ``inventory`` has the wrong type, or ``count``, ``min_years`` or ``element`` has
        the wrong type.
    ValueError
        If the point is out of range or ``count`` or ``min_years`` is below one.
    """
    if not isinstance(stations, StationTable):
        raise TypeError(f"stations must be a StationTable; got {type(stations).__name__}.")
    if not isinstance(inventory, InventoryTable):
        raise TypeError(f"inventory must be an InventoryTable; got {type(inventory).__name__}.")
    longitude, latitude = float(longitude), float(latitude)
    if not (math.isfinite(longitude) and -180.0 <= longitude <= 180.0):
        raise ValueError(f"longitude must lie in [-180, 180] degrees; got {longitude}.")
    if not (math.isfinite(latitude) and -90.0 <= latitude <= 90.0):
        raise ValueError(f"latitude must lie in [-90, 90] degrees; got {latitude}.")
    for name, value in (("count", count), ("min_years", min_years)):
        if isinstance(value, bool) or not isinstance(value, int | np.integer):
            raise TypeError(f"{name} must be an integer; got {value!r}.")
        if value < 1:
            raise ValueError(f"{name} must be at least 1; got {value}.")
    if not isinstance(element, str):
        raise TypeError(f"element must be a string; got {element!r}.")
    element = element.upper()
    qualifying = {identifier for identifier, kind, first, last in
                  zip(inventory.ids, inventory.elements, inventory.first_year, inventory.last_year, strict=True)
                  if kind == element and int(last) - int(first) + 1 >= min_years}
    candidates = np.array([i for i, identifier in enumerate(stations.ids) if identifier in qualifying],
                          dtype=np.int64)
    if candidates.size == 0:
        return stations._take(candidates, np.empty(0))
    from pyproj import Geod  # the domain extra

    lons, lats = stations.longitude[candidates], stations.latitude[candidates]
    _, _, distance = Geod(ellps="WGS84").inv(np.full(lons.shape, longitude), np.full(lats.shape, latitude),
                                             lons, lats)
    distance = np.asarray(distance, dtype=np.float64)
    order = np.lexsort((np.array([stations.ids[i] for i in candidates]), distance))[:count]
    return stations._take(candidates[order], distance[order])
