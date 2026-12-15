"""USGS NWIS streamflow records: daily and instantaneous values from RDB, WaterML-JSON or GeoJSON files.

The readers are offline-first: they parse a file already on disk and never touch the network. They
read the formats of two endpoint profiles:

- ``"legacy"``, the NWIS water services at ``waterservices.usgs.gov`` (``/dv/`` and ``/iv/``):
  tab-separated RDB (``format=rdb``) or WaterML 1.1 as JSON (``format=json``);
- ``"waterdata"``, the USGS Water Data OGC API at ``api.waterdata.usgs.gov`` that replaces them
  (``/collections/daily/items`` and ``/collections/continuous/items``): a GeoJSON
  ``FeatureCollection`` (``f=json``) whose features carry ``time``, ``value``, ``parameter_code``,
  ``statistic_id``, ``time_series_id``, ``monitoring_location_id``, ``approval_status`` and
  ``qualifier`` properties.

Three text parsers keep NWIS RDB files as reported, for analyses that need the published codes:
``parse_nwis_peaks`` (and ``read_nwis_peaks`` from a file) reads the annual peak file with its
peak-discharge and gage-height qualification codes (``PEAK_CODES``); ``parse_nwis_daily_values``
reads daily values with each day's qualifier field; ``parse_nwis_readings`` reads instantaneous values
as UTC readings with the UTC offset of each reported time zone, several files merged.

The format is recognized from the file's content. ``fetch_nwis`` is the optional download: HTTPS
requests through the package's HTTPS-only opener, written atomically to a file the readers then read
(for the ``"waterdata"`` profile, every page of the response merged into one ``FeatureCollection``).
Nothing is fetched at import.

Conventions
-----------
- **Daily values** are local calendar dates (the site's local standard day, as NWIS computes them).
  Date ``d`` sits at tick ``d 00:00`` with ``time_basis="local"``; no UTC conversion is made. To pair
  them with AORC, shift the AORC record by the site's standard UTC offset before aggregating it to
  days (``aorc_basin_record(..., utc_offset_hours=-6)`` for Central Standard Time).
- **Instantaneous values** carry a time zone (an RDB ``tz_cd`` abbreviation, or an ISO 8601 offset
  in JSON); they are converted to UTC and averaged into regular UTC steps: the value of the step
  starting at ``t`` is the arithmetic mean of the readings at ``t <= time < t + step``, valid when at
  least ``min_readings`` readings fall inside.
- **Validity.** A day or reading is valid when its value is a finite number. Text values such as
  ``Ice``, ``Eqp`` or ``Dis``, the JSON no-data value and a GeoJSON ``null`` value are gaps.
  ``approved_only`` also refuses values without the ``A`` qualifier (legacy) or whose
  ``approval_status`` is not ``"Approved"`` (Water Data API), and ``exclude_qualifiers`` refuses any
  of the listed codes, matched exactly: legacy codes such as ``("e",)`` for estimated values, or the
  Water Data API's ``qualifier`` words (a string or a list of strings per feature). Dates missing
  from the file are gaps.
- **Units.** Discharge (parameter 00060) is published in cfs, and gage height (00065) and lake or
  reservoir water-surface elevation (62614 above NGVD 1929, 62615 above NAVD 1988) in feet; the
  record carries them in the requested system (m3/s or cfs, m or ft). The two elevations keep their
  datum in the series name (``reservoir_elevation_ngvd29``, ``reservoir_elevation_navd88``) and are
  never shifted between datums. Other parameters need an explicit ``units`` label and are never
  converted.
"""

from __future__ import annotations

import json
import os
import re
import urllib.parse
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from pathlib import Path
from types import MappingProxyType

import numpy as np

from stochastics.gridded._files import write_atomically
from stochastics.records._common import (
    date_ticks,
    datetime_ticks,
    download,
    fetch_bytes,
    grid,
    read_text,
    to_utc_naive,
)
from stochastics.records.series import FLOW_UNITS, LENGTH_UNITS, RecordSeries, unit_system

__all__ = ["NWIS_BASE_URL", "NWIS_PROFILES", "PEAK_CODES", "WATER_DATA_BASE_URL", "NwisDailyValues", "NwisPeak",
           "NwisReadings", "fetch_nwis", "parse_nwis_daily_values", "parse_nwis_peaks", "parse_nwis_readings",
           "read_nwis_daily", "read_nwis_instantaneous", "read_nwis_peaks"]

NWIS_BASE_URL = "https://waterservices.usgs.gov/nwis"
"""Root of the legacy NWIS water services (``/dv/`` daily values, ``/iv/`` instantaneous values)."""

WATER_DATA_BASE_URL = "https://api.waterdata.usgs.gov/ogcapi/v1"
"""Root of the USGS Water Data OGC API (``/collections/daily``, ``/collections/continuous``)."""

NWIS_PROFILES = MappingProxyType({"legacy": NWIS_BASE_URL, "waterdata": WATER_DATA_BASE_URL})
"""The endpoint profiles ``fetch_nwis`` knows and their default service roots."""

_COLLECTIONS = {"dv": "daily", "iv": "continuous"}
_MAX_PAGES = 100_000

_PARAMETERS = {"00060": ("discharge", "cfs"), "00065": ("gage_height", "ft"),
               "62614": ("reservoir_elevation_ngvd29", "ft"), "62615": ("reservoir_elevation_navd88", "ft")}
_DAY_TICKS = 864_000_000_000
_HOUR_TICKS = 36_000_000_000
_SITE = re.compile(r"^[0-9]{8,15}$")
_ZONES = {"UTC": 0, "GMT": 0, "Z": 0, "EST": -5, "EDT": -4, "CST": -6, "CDT": -5, "MST": -7, "MDT": -6,
          "PST": -8, "PDT": -7, "AKST": -9, "AKDT": -8, "HST": -10, "HDT": -9, "AST": -4, "ADT": -3,
          "SST": -11, "ChST": 10, "GST": 10}


def _parameter_units(parameter: str, units: str | None, system: str) -> tuple[str, str, str]:
    """Return the series name, the source unit label and the target label."""
    if not re.fullmatch(r"[0-9]{5}", str(parameter)):
        raise ValueError(f"parameter must be a five-digit NWIS parameter code; got {parameter!r}.")
    if parameter in _PARAMETERS:
        name, source = _PARAMETERS[parameter]
        target = (FLOW_UNITS if source == "cfs" else LENGTH_UNITS)[system]
        return name, source, target
    if not units:
        raise ValueError(f"parameter {parameter} has no known unit; pass units= with its label.")
    return f"p{parameter}", units, units


def _qualified(value: str, codes: Sequence[str], approved_only: bool, excluded: frozenset[str]) -> float:
    """Return the numeric value, or NaN for a text value or a refused qualifier."""
    try:
        number = float(value)
    except (TypeError, ValueError):
        return float("nan")
    if not np.isfinite(number):
        return float("nan")
    if approved_only and "A" not in codes:
        return float("nan")
    if excluded.intersection(codes):
        return float("nan")
    return number


def _rdb_table(text: str) -> tuple[list[str], list[list[str]]]:
    """Return the header and data rows of an RDB document (comments and the format row skipped)."""
    lines = [line for line in text.splitlines() if line and not line.startswith("#")]
    if len(lines) < 2:
        raise ValueError("the RDB document has no header and format rows.")
    header = lines[0].split("\t")
    formats = lines[1].split("\t")
    if len(formats) != len(header) or not all(re.fullmatch(r"[0-9]+[sdn]", cell) for cell in formats):
        raise ValueError("the RDB document's second row is not a format row.")
    rows = [line.split("\t") for line in lines[2:]]
    for row in rows:
        if len(row) < len(header):
            row.extend([""] * (len(header) - len(row)))
    return header, rows


def _rdb_column(header: list[str], parameter: str, statistic: str | None, ts_id: str | None) -> int:
    """Return the index of the value column of one time series."""
    suffix = f"_{parameter}" + (f"_{statistic}" if statistic else "")
    candidates = [i for i, name in enumerate(header)
                  if name.endswith(suffix) and not name.endswith("_cd") and name.split("_")[0].isdigit()
                  and (ts_id is None or name.split("_")[0] == str(ts_id))]
    if not candidates:
        raise ValueError(f"the RDB document has no column for parameter {parameter}"
                         + (f", statistic {statistic}" if statistic else "") + (f", ts {ts_id}" if ts_id else "") + ".")
    if len(candidates) > 1:
        raise ValueError(f"the RDB document has several series for parameter {parameter} "
                         f"({[header[i] for i in candidates]}); choose one with ts_id=.")
    return candidates[0]


def _rdb_site(header: list[str], rows: list[list[str]]) -> str:
    """Require one site/agency identity before interpreting RDB observations."""
    if "site_no" not in header:
        raise ValueError("the RDB document needs a site_no column.")
    site_column = header.index("site_no")
    agency_column = header.index("agency_cd") if "agency_cd" in header else None
    identities = {(row[agency_column] if agency_column is not None else "USGS", row[site_column])
                  for row in rows}
    if len(identities) != 1 or not next(iter(identities))[1]:
        raise ValueError("the RDB document must hold exactly one site and agency.")
    return next(iter(identities))[1]


def _json_document(text: str) -> dict:
    """Parse an NWIS JSON document (WaterML JSON or a Water Data API ``FeatureCollection``)."""
    try:
        document = json.loads(text)
    except json.JSONDecodeError as error:
        raise ValueError(f"the NWIS JSON document is not valid JSON: {error}") from error
    if not isinstance(document, dict):
        raise ValueError("the NWIS JSON document is not a JSON object.")
    return document


def _is_feature_collection(document: dict) -> bool:
    """Return whether a JSON document is a Water Data API GeoJSON ``FeatureCollection``."""
    return document.get("type") == "FeatureCollection"


def _feature_qualifiers(value: object) -> list[str]:
    """Return a feature's ``qualifier`` property as a list of codes (``null``, a string or a list)."""
    if value is None:
        return []
    if isinstance(value, str):
        return [value] if value else []
    if isinstance(value, list) and all(isinstance(code, str) for code in value):
        return list(value)
    raise ValueError(f"a Water Data API qualifier must be null, a string or a list of strings; got {value!r}.")


def _waterdata_series(document: dict, parameter: str, statistic: str | None,
                      ts_id: str | None) -> tuple[str, str, list[dict]]:
    """Return the agency, site number and feature properties of one Water Data API time series.

    Features are selected by ``parameter_code``, by ``statistic_id`` when ``statistic`` is given and by
    ``time_series_id`` when ``ts_id`` is given; the selection must hold one monitoring location and
    one time series.
    """
    features = document.get("features")
    if not isinstance(features, list):
        raise ValueError("the Water Data API document has no features list.")
    chosen = []
    for feature in features:
        properties = feature.get("properties") if isinstance(feature, dict) else None
        if not isinstance(properties, dict):
            raise ValueError("every Water Data API feature must carry a properties object.")
        if str(properties.get("parameter_code")) != parameter:
            continue
        if statistic is not None and str(properties.get("statistic_id")) != statistic:
            continue
        if ts_id is not None and str(properties.get("time_series_id")) != str(ts_id):
            continue
        chosen.append(properties)
    if not chosen:
        raise ValueError(f"the Water Data API document has no series for parameter {parameter}"
                         + (f", statistic {statistic}" if statistic else "") + (f", ts {ts_id}" if ts_id else "") + ".")
    locations = sorted({str(item.get("monitoring_location_id", "")) for item in chosen})
    if len(locations) > 1:
        raise ValueError(f"the Water Data API document holds several monitoring locations ({locations}); "
                         "read one location per file.")
    series = sorted({str(item.get("time_series_id", "")) for item in chosen})
    if len(series) > 1:
        raise ValueError(f"the Water Data API document has several series for parameter {parameter} ({series}); "
                         "choose one with ts_id=.")
    agency, _, number = locations[0].partition("-")
    if not number:
        raise ValueError(f"monitoring_location_id must be '<agency>-<number>'; got {locations[0]!r}.")
    return agency, number, chosen


def _waterdata_value(properties: dict, approved_only: bool, excluded: frozenset[str]) -> float:
    """Return one Water Data API feature's numeric value, or NaN for a gap or a refused value."""
    value = properties.get("value")
    if value is None:
        return float("nan")
    number = _qualified(value, _feature_qualifiers(properties.get("qualifier")), False, excluded)
    if approved_only and properties.get("approval_status") != "Approved":
        return float("nan")
    return number


def _json_series(document: dict, parameter: str, statistic: str | None, method_id: str | None) -> tuple[dict, dict]:
    """Return the matching WaterML-JSON time series and its value block."""
    matches = []
    for series in document.get("value", {}).get("timeSeries", []):
        variable = series.get("variable", {})
        codes = [code.get("value") for code in variable.get("variableCode", [])]
        options = {option.get("name"): option.get("optionCode")
                   for option in variable.get("options", {}).get("option", [])}
        if parameter in codes and (statistic is None or options.get("Statistic") in (None, statistic)):
            for block in series.get("values", []):
                methods = [str(method.get("methodID")) for method in block.get("method", [])]
                if method_id is None or str(method_id) in methods:
                    matches.append((series, block))
    if not matches:
        raise ValueError(f"the NWIS JSON document has no series for parameter {parameter}.")
    if len(matches) > 1:
        raise ValueError(f"the NWIS JSON document has {len(matches)} series for parameter {parameter}; "
                         "choose one with method_id=.")
    return matches[0]


def _site(series: dict) -> str:
    """Return a WaterML-JSON series' site number."""
    codes = series.get("sourceInfo", {}).get("siteCode", [])
    return str(codes[0].get("value", "")) if codes else ""


def _finish(ticks: list[int], values: list[float], step_ticks: int, step_hours: float, name: str, source: str,
            target: str, system: str, time_basis: str, record_id: str, site: str, path: Path) -> RecordSeries:
    """Grid the observations and build the record in the target units."""
    calendar, position = grid(np.asarray(ticks, dtype=np.int64), step_ticks, str(path))
    data = np.full(calendar.size, np.nan)
    data[position] = values
    record = RecordSeries(calendar, step_hours, {name: data}, {name: source}, time_basis=time_basis,
                          record_id=record_id or f"usgs:{site}", default_features=(name,),
                          sources={"site": site, "file": path.name})
    return record if source == target else record.to_units(system)


def read_nwis_daily(path: str | os.PathLike[str], *, parameter: str = "00060", statistic: str = "00003",
                    units: str = "si", ts_id: str | None = None, method_id: str | None = None,
                    approved_only: bool = False, exclude_qualifiers: Sequence[str] = (),
                    parameter_units: str | None = None, record_id: str = "") -> RecordSeries:
    """Read NWIS daily values (RDB, WaterML JSON or Water Data GeoJSON) into a record on local dates.

    Parameters
    ----------
    path : path-like
        The saved response of the legacy daily-values service (``/dv/``) or of the Water Data API's
        ``daily`` collection.
    parameter : str, default "00060"
        The parameter code (00060 discharge).
    statistic : str, default "00003"
        The statistic code (00003 daily mean); the Water Data API's ``statistic_id``.
    units : {"si", "us"}, default "si"
        The unit system of the record.
    ts_id : str, optional
        The RDB time-series number, or the Water Data API ``time_series_id``, when the file holds
        several series of the parameter.
    method_id : str, optional
        The WaterML JSON method identifier when the file holds several value blocks.
    approved_only : bool, default False
        Treat values without the ``A`` (approved) qualifier, or whose ``approval_status`` is not
        ``"Approved"``, as gaps.
    exclude_qualifiers : sequence of str, default ()
        Qualifier codes that make a value a gap, matched exactly, for example ``("e",)``.
    parameter_units : str, optional
        The unit label of a parameter other than 00060, 00065, 62614 and 62615 (kept unconverted).
    record_id : str, default ""
        The record identity; ``"usgs:<site>"`` when empty (``"<agency>:<number>"`` from a Water Data
        ``monitoring_location_id``).

    Returns
    -------
    RecordSeries
        One series (``"discharge"`` for 00060) on a daily calendar from the first to the last date in
        the file, ``time_basis="local"``, gaps invalid, the series as the default kNN feature.

    Raises
    ------
    ValueError
        If the file is not an NWIS RDB, JSON or Water Data GeoJSON document, holds no or several
        matching series (or several monitoring locations), or holds a date twice.
    """
    path = Path(path)
    system = unit_system(units)
    name, source, target = _parameter_units(parameter, parameter_units, system)
    excluded = frozenset(exclude_qualifiers)
    text = read_text(path)
    ticks: list[int] = []
    values: list[float] = []
    document = _json_document(text) if text.lstrip().startswith("{") else None
    if document is not None and _is_feature_collection(document):
        agency, site, features = _waterdata_series(document, parameter, statistic, ts_id)
        record_id = record_id or f"{agency.lower()}:{site}"
        for properties in features:
            ticks.append(date_ticks(date.fromisoformat(str(properties.get("time", ""))[:10])))
            values.append(_waterdata_value(properties, approved_only, excluded))
    elif document is not None:
        series, block = _json_series(document, parameter, statistic, method_id)
        site = _site(series)
        nodata = series.get("variable", {}).get("noDataValue")
        for item in block.get("value", []):
            stamp = str(item.get("dateTime", ""))[:10]
            number = _qualified(item.get("value"), item.get("qualifiers", []), approved_only, excluded)
            if nodata is not None and number == float(nodata):
                number = float("nan")
            ticks.append(date_ticks(date.fromisoformat(stamp)))
            values.append(number)
    else:
        header, rows = _rdb_table(text)
        column = _rdb_column(header, parameter, statistic, ts_id)
        qualifier = header.index(header[column] + "_cd") if header[column] + "_cd" in header else None
        if "datetime" not in header:
            raise ValueError("the RDB document has no datetime column.")
        when = header.index("datetime")
        site = _rdb_site(header, rows)
        for row in rows:
            codes = row[qualifier].split(":") if qualifier is not None and row[qualifier] else []
            ticks.append(date_ticks(date.fromisoformat(row[when][:10])))
            values.append(_qualified(row[column], codes, approved_only, excluded))
    return _finish(ticks, values, _DAY_TICKS, 24.0, name, source, target, system, "local", record_id, site, path)


def _zone_offset(abbreviation: str) -> timedelta:
    """Return the UTC offset of an NWIS time-zone abbreviation."""
    if abbreviation not in _ZONES:
        raise ValueError(f"unknown NWIS time zone {abbreviation!r}.")
    return timedelta(hours=_ZONES[abbreviation])


def read_nwis_instantaneous(path: str | os.PathLike[str], *, step_hours: float = 1.0, parameter: str = "00060",
                            units: str = "si", ts_id: str | None = None, method_id: str | None = None,
                            approved_only: bool = False, exclude_qualifiers: Sequence[str] = (),
                            min_readings: int = 1, parameter_units: str | None = None,
                            record_id: str = "") -> RecordSeries:
    """Read NWIS instantaneous values (RDB, WaterML JSON or Water Data GeoJSON) into regular UTC steps.

    Parameters
    ----------
    path : path-like
        The saved response of the legacy instantaneous-values service (``/iv/``) or of the Water
        Data API's ``continuous`` collection (times with UTC offsets).
    step_hours : float, default 1.0
        The record step in hours; it must divide a day into whole steps.
    parameter : str, default "00060"
        The parameter code.
    units : {"si", "us"}, default "si"
        The unit system of the record.
    ts_id, method_id : str, optional
        Series selectors, as for ``read_nwis_daily``.
    approved_only : bool, default False
        Treat readings without the ``A`` qualifier, or not ``"Approved"``, as gaps.
    exclude_qualifiers : sequence of str, default ()
        Qualifier codes that make a reading a gap, matched exactly.
    min_readings : int, default 1
        Valid readings a step needs to be valid.
    parameter_units : str, optional
        The unit label of a parameter other than 00060, 00065, 62614 and 62615.
    record_id : str, default ""
        The record identity; ``"usgs:<site>"`` when empty (``"<agency>:<number>"`` from a Water Data
        ``monitoring_location_id``).

    Returns
    -------
    RecordSeries
        One series on a UTC calendar from the step holding the first reading to the step holding the
        last, ``time_basis="utc"``; each step's value is the mean of its valid readings.

    Raises
    ------
    ValueError
        If the file is not an NWIS document, sites are mixed, an instant repeats after UTC conversion,
        a time zone or UTC offset is missing or unknown, or an argument is invalid.
    """
    path = Path(path)
    system = unit_system(units)
    name, source, target = _parameter_units(parameter, parameter_units, system)
    step = float(step_hours)
    if not np.isfinite(step) or step <= 0 or step > 24:
        raise ValueError("step_hours must be positive and divide a day into whole steps.")
    step_ticks = int(round(step * _HOUR_TICKS))
    if not np.isfinite(step) or step <= 0 or step_ticks / _HOUR_TICKS != step or _DAY_TICKS % step_ticks:
        raise ValueError("step_hours must be positive and divide a day into whole steps.")
    if isinstance(min_readings, bool) or int(min_readings) != min_readings or int(min_readings) < 1:
        raise ValueError("min_readings must be a positive integer.")
    excluded = frozenset(exclude_qualifiers)
    text = read_text(path)
    moments: list[int] = []
    readings: list[float] = []
    document = _json_document(text) if text.lstrip().startswith("{") else None
    if document is not None and _is_feature_collection(document):
        agency, site, features = _waterdata_series(document, parameter, None, ts_id)
        record_id = record_id or f"{agency.lower()}:{site}"
        for properties in features:
            moment = datetime.fromisoformat(str(properties.get("time", "")))
            if moment.tzinfo is None:
                raise ValueError("Water Data API continuous values must carry a UTC offset.")
            moments.append(datetime_ticks(to_utc_naive(moment)))
            readings.append(_waterdata_value(properties, approved_only, excluded))
    elif document is not None:
        series, block = _json_series(document, parameter, None, method_id)
        site = _site(series)
        nodata = series.get("variable", {}).get("noDataValue")
        for item in block.get("value", []):
            moment = datetime.fromisoformat(str(item.get("dateTime", "")))
            if moment.tzinfo is None:
                raise ValueError("NWIS JSON instantaneous values must carry a UTC offset.")
            number = _qualified(item.get("value"), item.get("qualifiers", []), approved_only, excluded)
            if nodata is not None and number == float(nodata):
                number = float("nan")
            moments.append(datetime_ticks(to_utc_naive(moment)))
            readings.append(number)
    else:
        header, rows = _rdb_table(text)
        column = _rdb_column(header, parameter, None, ts_id)
        qualifier = header.index(header[column] + "_cd") if header[column] + "_cd" in header else None
        if "datetime" not in header or "tz_cd" not in header:
            raise ValueError("the RDB document needs datetime and tz_cd columns.")
        when, zone = header.index("datetime"), header.index("tz_cd")
        site = _rdb_site(header, rows)
        for row in rows:
            local = datetime.fromisoformat(row[when])
            codes = row[qualifier].split(":") if qualifier is not None and row[qualifier] else []
            moments.append(datetime_ticks(local - _zone_offset(row[zone])))
            readings.append(_qualified(row[column], codes, approved_only, excluded))
    if not moments:
        raise ValueError(f"{path} holds no reading.")
    stamps = np.asarray(moments, dtype=np.int64)
    numbers = np.asarray(readings, dtype=np.float64)
    order = np.argsort(stamps, kind="stable")
    stamps, numbers = stamps[order], numbers[order]
    if np.any(stamps[1:] == stamps[:-1]):
        raise ValueError("NWIS instantaneous readings repeat a timestamp after UTC conversion.")
    bins = stamps // step_ticks
    first, last = int(bins[0]), int(bins[-1])
    count = last - first + 1
    position = bins - first
    good = np.isfinite(numbers)
    totals = np.bincount(position[good], weights=numbers[good], minlength=count)
    tally = np.bincount(position[good], minlength=count)
    means = np.full(count, np.nan)
    enough = tally >= int(min_readings)
    means[enough] = totals[enough] / tally[enough]
    calendar = (first + np.arange(count, dtype=np.int64)) * step_ticks
    record = RecordSeries(calendar, step, {name: means}, {name: source}, time_basis="utc",
                          record_id=record_id or f"usgs:{site}", default_features=(name,),
                          sources={"site": site, "file": path.name})
    return record if source == target else record.to_units(system)


PEAK_CODES = MappingProxyType({
    "1": "Discharge is a maximum daily average",
    "2": "Discharge is an estimate",
    "3": "Discharge affected by dam failure",
    "4": "Discharge less than indicated value (minimum recordable discharge)",
    "5": "Discharge affected to unknown degree by regulation or diversion",
    "6": "Discharge affected by regulation or diversion",
    "7": "Discharge is an historic peak",
    "8": "Discharge actually greater than indicated value",
    "9": "Discharge due to snowmelt, hurricane, ice-jam or debris dam breakup",
    "A": "Year of occurrence is unknown or not exact",
    "Bd": "Day of occurrence is unknown or not exact",
    "Bm": "Month of occurrence is unknown or not exact",
    "C": "All or part of the record affected by urbanization, mining, agricultural changes, "
         "channelization, or other",
    "D": "Base discharge changed during this year",
    "E": "Only annual peak available for this year",
    "F": "Peak supplied by another agency",
    "O": "Opportunistic value not from systematic data collection",
    "R": "Revised",
})
"""The NWIS peak-discharge qualification codes (``peak_cd``), as the peak file explains them."""


def _usgs_rows(text: str) -> tuple[list[str], list[list[str]]]:
    """Return an RDB document's column names and its tab-split rows whose agency field is ``USGS``.

    Comment lines and blank lines are skipped; the first other line is the header, and the format row
    (``5s``, ``15s``, ...) is skipped with every other row not led by ``USGS``.
    """
    header: list[str] | None = None
    rows: list[list[str]] = []
    for line in text.splitlines():
        if not line or line.startswith("#"):
            continue
        fields = line.split("\t")
        if header is None:
            header = fields
            continue
        if fields[0] == "USGS":
            rows.append(fields)
    if header is None:
        raise ValueError("The text holds no RDB column header.")
    return header, rows


def _codes(field: str) -> tuple[str, ...]:
    """Split a comma-separated qualification-code field into its codes."""
    return tuple(code.strip() for code in field.split(",") if code.strip())


def _number(field: str) -> float:
    """Return a numeric RDB field, or NaN when it is blank or not a number."""
    try:
        return float(field) if field.strip() else float("nan")
    except ValueError:
        return float("nan")


@dataclass(frozen=True)
class NwisPeak:
    """One row of a USGS annual peak file.

    Parameters
    ----------
    site : str
        USGS site number.
    peak_date : str
        The date as the file writes it, ``YYYY-MM-DD``; an unknown month or day is ``00``.
    peak_time : str
        The time of the peak (24-hour clock), or an empty string.
    water_year : int
        The water year of the peak. A date of unknown month is assigned to its calendar year.
    discharge : float
        The peak discharge in cfs, or NaN when the row reports only a stage.
    codes : tuple of str
        The peak-discharge qualification codes (``PEAK_CODES``).
    gage_height : float
        The gage height of the peak in feet, or NaN.
    gage_height_codes : tuple of str
        The gage-height qualification codes.
    """

    site: str
    peak_date: str
    peak_time: str
    water_year: int
    discharge: float
    codes: tuple[str, ...]
    gage_height: float
    gage_height_codes: tuple[str, ...]

    @property
    def month_known(self) -> bool:
        """Return whether the file gives the month of the peak."""
        return self.peak_date[5:7] != "00"


def parse_nwis_peaks(text: str, start_month: int = 10) -> list[NwisPeak]:
    """Parse the RDB text of a USGS annual peak file (``nwis/peak?...&format=rdb``).

    Parameters
    ----------
    text : str
        The RDB text.
    start_month : int, default 10
        The month the water year starts in; the water year is named by the calendar year in which it
        ends.

    Returns
    -------
    list of NwisPeak
        The rows led by ``USGS``, in file order, units as published (cfs and feet).

    Raises
    ------
    ValueError
        If the text has no header, or the header lacks ``site_no``, ``peak_dt`` or ``peak_va``.

    Examples
    --------
    >>> text = ("agency_cd\\tsite_no\\tpeak_dt\\tpeak_tm\\tpeak_va\\tpeak_cd\\n5s\\t15s\\t10d\\t6s\\t8s\\t33s\\n"
    ...         "USGS\\t08055500\\t2015-10-24\\t14:15\\t44500\\t6,C\\n")
    >>> peak = parse_nwis_peaks(text)[0]
    >>> peak.water_year, peak.discharge, peak.codes
    (2016, 44500.0, ('6', 'C'))
    """
    header, rows = _usgs_rows(text)
    col = {name: i for i, name in enumerate(header)}
    for required in ("site_no", "peak_dt", "peak_va"):
        if required not in col:
            raise ValueError(f"The peak file lacks the {required} column.")

    def get(fields: list[str], name: str) -> str:
        i = col.get(name)
        return fields[i] if i is not None and i < len(fields) else ""

    records = []
    for fields in rows:
        stamp = get(fields, "peak_dt")
        year, month = int(stamp[:4]), int(stamp[5:7])
        wy = year + 1 if month != 0 and start_month != 1 and month >= start_month else year
        records.append(NwisPeak(
            site=get(fields, "site_no"), peak_date=stamp, peak_time=get(fields, "peak_tm"), water_year=wy,
            discharge=_number(get(fields, "peak_va")), codes=_codes(get(fields, "peak_cd")),
            gage_height=_number(get(fields, "gage_ht")), gage_height_codes=_codes(get(fields, "gage_ht_cd"))))
    return records


def read_nwis_peaks(path: str | os.PathLike[str], *, start_month: int = 10) -> list[NwisPeak]:
    """Read a saved USGS annual peak file (RDB) with its qualification codes.

    Parameters
    ----------
    path : path-like
        The saved response of ``nwis/peak?site_no=...&format=rdb``.
    start_month : int, default 10
        The month the water year starts in.

    Returns
    -------
    list of NwisPeak
        The rows in file order (``parse_nwis_peaks``).

    Raises
    ------
    ValueError
        As ``parse_nwis_peaks``.
    """
    return parse_nwis_peaks(read_text(path), start_month=start_month)


@dataclass(frozen=True)
class NwisDailyValues:
    """Daily values of one site as an NWIS daily-values RDB file reports them, absent days filled.

    Parameters
    ----------
    site : str
        USGS site number.
    dates : numpy.ndarray
        Consecutive days (``datetime64[D]``) from the first to the last reported day.
    values : numpy.ndarray
        The values in the published unit; NaN on days the file does not report or reports without a
        number (for example ``Ice`` or ``Eqp``).
    qualifiers : tuple of str
        The value qualification field of each day as written (``A``, ``P``, ``A:e``, ...), an empty
        string on a day the file does not report.
    """

    site: str
    dates: np.ndarray
    values: np.ndarray
    qualifiers: tuple[str, ...]


def parse_nwis_daily_values(text: str) -> NwisDailyValues:
    """Parse the RDB text of NWIS daily values of one site, keeping each day's qualifier field.

    The first data column (the fourth field) is read, as RMC.Numerics ``TimeSeriesDownload.FromUSGS``
    reads it, with the field after it as the qualifier; days the file skips are filled with NaN between
    its first and last day, and a day the file reports twice keeps its later row. Unlike
    ``read_nwis_daily`` nothing is converted and no series is selected by parameter code.

    Parameters
    ----------
    text : str
        The RDB text of ``nwis/dv/?...&format=rdb``.

    Returns
    -------
    NwisDailyValues
        The values.

    Raises
    ------
    ValueError
        If the text has no header or no data rows, or combines different USGS sites.
    """
    _, rows = _usgs_rows(text)
    if not rows:
        raise ValueError("The daily file holds no data rows.")
    sites = {fields[1].strip() for fields in rows if len(fields) > 1}
    if len(sites) != 1 or not next(iter(sites)):
        raise ValueError("The daily file must contain exactly one nonempty USGS site.")
    by_day: dict[np.datetime64, tuple[float, str]] = {}
    for fields in rows:
        if len(fields) <= 3:
            continue
        day = np.datetime64(fields[2][:10], "D")
        by_day[day] = (_number(fields[3]), fields[4] if len(fields) > 4 else "")
    first, last = min(by_day), max(by_day)
    dates = np.arange(first, last + np.timedelta64(1, "D"), dtype="datetime64[D]")
    values = np.full(dates.size, np.nan)
    qualifiers = [""] * dates.size
    for day, (value, code) in by_day.items():
        i = int((day - first).astype(int))
        values[i] = value
        qualifiers[i] = code
    return NwisDailyValues(site=rows[0][1], dates=dates, values=values, qualifiers=tuple(qualifiers))


@dataclass(frozen=True)
class NwisReadings:
    """Instantaneous readings of one site in UTC, each with the UTC offset of its reported time zone.

    Parameters
    ----------
    site : str
        USGS site number.
    utc : numpy.ndarray
        Reading times in UTC (``datetime64[m]``), ascending and unique.
    values : numpy.ndarray
        The values in the published unit; NaN where the file reports no number.
    utc_offsets : numpy.ndarray
        The UTC offset in hours of each reading's reported time-zone code.
    qualifiers : tuple of str
        The value qualification field of each reading as written.
    """

    site: str
    utc: np.ndarray
    values: np.ndarray
    utc_offsets: np.ndarray
    qualifiers: tuple[str, ...]

    @property
    def standard_offset_hours(self) -> float:
        """Return the site's standard-time UTC offset in hours (the smallest offset reported)."""
        return float(self.utc_offsets.min())

    def standard_times(self, utc_offset_hours: float | None = None) -> np.ndarray:
        """Return the reading times on one fixed clock, the site's standard time by default.

        Parameters
        ----------
        utc_offset_hours : float, optional
            The fixed UTC offset of the clock; default ``standard_offset_hours``.

        Returns
        -------
        numpy.ndarray
            ``utc`` shifted by the offset (``datetime64[m]``), so the daylight-saving transitions neither
            drop nor duplicate an hour.
        """
        offset = self.standard_offset_hours if utc_offset_hours is None else float(utc_offset_hours)
        return self.utc + np.timedelta64(int(round(offset * 60)), "m")


def parse_nwis_readings(texts: str | Iterable[str]) -> NwisReadings:
    """Parse the RDB text of NWIS instantaneous values of one site into UTC readings, merging several files.

    Each row's local time is converted to UTC by its ``tz_cd`` code (the fourth field); the fifth field is
    the value and the sixth its qualifier. Several files (for example one per water year) are merged, and
    a reading that two files both hold keeps the value of the later file. Unlike
    ``read_nwis_instantaneous`` the readings are kept as reported, not averaged into steps.

    Parameters
    ----------
    texts : str or iterable of str
        The RDB text of ``nwis/iv/?...&format=rdb``, or several such texts.

    Returns
    -------
    NwisReadings
        The merged readings.

    Raises
    ------
    ValueError
        If the inputs combine different USGS sites, have no readings or use an unknown time-zone code.
    """
    if isinstance(texts, str):
        texts = [texts]
    readings: dict[np.datetime64, tuple[float, float, str]] = {}
    site = ""
    for text in texts:
        _, rows = _usgs_rows(text)
        for fields in rows:
            if len(fields) > 1:
                row_site = fields[1].strip()
                if not row_site or (site and site != row_site):
                    raise ValueError("The instantaneous files must contain exactly one nonempty USGS site.")
                site = row_site
            if len(fields) <= 4:
                continue
            zone = fields[3].strip()
            if zone not in _ZONES:
                raise ValueError(f"Unknown NWIS time-zone code {zone!r}.")
            offset = float(_ZONES[zone])
            local = np.datetime64(fields[2].strip().replace(" ", "T"), "m")
            utc = local - np.timedelta64(int(round(offset * 60)), "m")
            readings[utc] = (_number(fields[4]), offset, fields[5] if len(fields) > 5 else "")
    if not readings:
        raise ValueError("The instantaneous files hold no data rows.")
    times = np.array(sorted(readings), dtype="datetime64[m]")
    values = np.array([readings[t][0] for t in times])
    offsets = np.array([readings[t][1] for t in times])
    qualifiers = tuple(readings[t][2] for t in times)
    return NwisReadings(site=site, utc=times, values=values, utc_offsets=offsets, qualifiers=qualifiers)


def _windows(service: str, first: date, last: date) -> list[str]:
    """Return the ``datetime`` query intervals of a Water Data API request.

    Daily values take one date interval. Continuous values take one UTC interval per calendar year,
    since the API serves at most three years of continuous values per query.
    """
    if service == "dv":
        return [f"{first.isoformat()}/{last.isoformat()}"]
    windows = []
    for year in range(first.year, last.year + 1):
        low, high = max(first, date(year, 1, 1)), min(last, date(year, 12, 31))
        windows.append(f"{low.isoformat()}T00:00:00Z/{high.isoformat()}T23:59:59Z")
    return windows


def _without_api_key(url: str) -> str:
    """Return a URL with every ``api_key`` query parameter removed (the key travels in a header only)."""
    parts = urllib.parse.urlsplit(url)
    query = [(key, value) for key, value in urllib.parse.parse_qsl(parts.query, keep_blank_values=True)
             if key.lower() != "api_key"]
    return urllib.parse.urlunsplit(parts._replace(query=urllib.parse.urlencode(query)))


def _redacted(text: str, api_key: str | None) -> str:
    """Return a message with any occurrence of the API key replaced, so no raised message carries it."""
    return text.replace(api_key, "<api-key>") if api_key else text


def _next_link(document: dict, root: urllib.parse.SplitResult, api_key: str | None) -> str | None:
    """Return a page's ``rel="next"`` link without ``api_key``, refusing one that leaves the HTTPS host."""
    for link in document.get("links", []) or []:
        if isinstance(link, dict) and link.get("rel") == "next" and link.get("href"):
            href = _without_api_key(str(link["href"]))
            target = urllib.parse.urlsplit(href)
            if target.scheme != "https" or target.netloc != root.netloc:
                raise ValueError(_redacted(f"the Water Data API next link leaves {root.netloc}: {href!r}.",
                                           api_key))
            return href
    return None


def _fetch_waterdata(site: str, first: date, last: date, path: str | os.PathLike[str], service: str,
                     parameter: str, statistic: str, base_url: str, timeout: float, page_size: int,
                     agency: str, api_key: str | None) -> Path:
    """Fetch every page of a Water Data API daily or continuous query into one FeatureCollection file."""
    root = urllib.parse.urlsplit(base_url.rstrip("/"))
    if root.scheme != "https" or not root.netloc:
        raise ValueError(f"base_url must be an HTTPS URL; got {base_url!r}.")
    headers = {"X-Api-Key": api_key} if api_key else None
    features: list = []
    for window in _windows(service, first, last):
        query = {"f": "json", "monitoring_location_id": f"{agency}-{site}", "parameter_code": parameter,
                 "datetime": window, "limit": str(page_size)}
        if service == "dv":
            query["statistic_id"] = statistic
        url: str | None = f"{base_url.rstrip('/')}/collections/{_COLLECTIONS[service]}/items?" \
                          f"{urllib.parse.urlencode(query)}"
        for _ in range(_MAX_PAGES):
            if url is None:
                break
            page = _json_document(fetch_bytes(url, timeout, headers=headers).decode("utf-8-sig"))
            if not _is_feature_collection(page) or not isinstance(page.get("features"), list):
                raise ValueError(_redacted(
                    f"the Water Data API returned a document that is not a FeatureCollection: {url}", api_key))
            features.extend(page["features"])
            url = _next_link(page, root, api_key) if page["features"] else None
        else:
            raise ValueError(f"the Water Data API query did not end within {_MAX_PAGES} pages.")
    merged = {"type": "FeatureCollection", "numberReturned": len(features), "features": features}
    target = Path(path)
    write_atomically(target, json.dumps(merged, ensure_ascii=False, separators=(",", ":")).encode("utf-8"))
    return target


def fetch_nwis(site: str, start: str, end: str, path: str | os.PathLike[str], *, service: str = "dv",
               parameter: str = "00060", statistic: str = "00003", format: str | None = None,
               base_url: str | None = None, timeout: float = 60.0, profile: str = "waterdata",
               page_size: int = 10000, agency: str = "USGS", api_key: str | None = None) -> Path:
    """Download NWIS daily or instantaneous values into a file (optional; HTTPS only).

    Parameters
    ----------
    site : str
        The site number (8 to 15 digits).
    start, end : str
        Inclusive ISO dates ``YYYY-MM-DD``.
    path : path-like
        Destination file, written atomically.
    service : {"dv", "iv"}, default "dv"
        Daily or instantaneous values (the Water Data API's ``daily`` and ``continuous``
        collections).
    parameter : str, default "00060"
        The parameter code.
    statistic : str, default "00003"
        The daily statistic code (daily values only).
    format : {"rdb", "json"}, optional
        The response format: the ``"waterdata"`` profile takes only ``"json"`` (GeoJSON), its default;
        the legacy profile takes either, ``"rdb"`` by default.
    base_url : str, optional
        The service root, an HTTPS URL; the profile's root (``NWIS_PROFILES``) by default.
    timeout : float, default 60.0
        Request timeout in seconds, per request.
    profile : {"waterdata", "legacy"}, default "waterdata"
        The endpoint profile: the USGS Water Data OGC API (one query per calendar year for continuous
        values, every ``rel="next"`` page followed, all features merged into one
        ``FeatureCollection``) or the legacy water services (one request), which USGS shuts down on
        22 February 2027.
    page_size : int, default 10000
        The Water Data API ``limit`` per page.
    agency : str, default "USGS"
        The Water Data API agency code, the prefix of ``monitoring_location_id``.
    api_key : str, optional
        A Water Data API key (an api.data.gov key), sent only as the ``X-Api-Key`` request header
        (https://api.waterdata.usgs.gov/docs/ogcapi/keys/), never in a URL; ``api_key`` parameters
        in next links are dropped, and no raised message carries the key. Omitted when ``None``.

    Returns
    -------
    pathlib.Path
        The written file, ready for ``read_nwis_daily`` or ``read_nwis_instantaneous``.

    Raises
    ------
    ValueError
        If an argument is invalid, the URL is not HTTPS, a next link leaves the service's host, or a
        Water Data API page is not a ``FeatureCollection``.
    urllib.error.URLError
        If a transfer fails.
    """
    if not _SITE.fullmatch(str(site)):
        raise ValueError(f"site must be a USGS site number of 8 to 15 digits; got {site!r}.")
    first, last = (date.fromisoformat(str(value)) for value in (start, end))
    if profile not in NWIS_PROFILES:
        raise ValueError(f"profile must be one of {list(NWIS_PROFILES)}; got {profile!r}.")
    if format is None:
        format = "rdb" if profile == "legacy" else "json"
    if service not in ("dv", "iv") or format not in ("rdb", "json"):
        raise ValueError("service must be 'dv' or 'iv' and format 'rdb' or 'json'.")
    _parameter_units(parameter, "-", "si")
    base_url = NWIS_PROFILES[profile] if base_url is None else base_url
    if profile == "waterdata":
        if last < first:
            raise ValueError("end must not precede start.")
        if format != "json":
            raise ValueError("the waterdata profile serves GeoJSON only; use format='json'.")
        if isinstance(page_size, bool) or int(page_size) != page_size or not 1 <= int(page_size) <= 50000:
            raise ValueError("page_size must be an integer from 1 to 50000.")
        if not re.fullmatch(r"[A-Za-z0-9]{1,10}", str(agency)):
            raise ValueError(f"agency must be an agency code such as 'USGS'; got {agency!r}.")
        return _fetch_waterdata(str(site), first, last, path, service, parameter, statistic, base_url,
                                timeout, int(page_size), str(agency), api_key)
    query = {"format": format, "sites": site, "startDT": start, "endDT": end, "parameterCd": parameter}
    if service == "dv":
        query["statCd"] = statistic
    url = f"{base_url.rstrip('/')}/{service}/?{urllib.parse.urlencode(query)}"
    return download(url, path, timeout)
