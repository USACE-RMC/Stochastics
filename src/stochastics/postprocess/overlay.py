"""The empirical annual-maximum overlay: a record's observed D-day annual maxima and their plotting positions.

A frequency curve from simulated events is usually drawn over the observed record. ``empirical_overlay`` takes a
daily flow, stage or pool record (``stochastics.records.RecordSeries``, for example from ``records.read_nwis_daily``):

- the trailing ``days``-day mean of one series, over complete windows only, each window dated by its last day;
- the largest complete window of each water or calendar year that has at least ``min_complete_fraction`` of its days;
- the annual exceedance probability of each maximum by a plotting position: ``(i - a) / (n + 1 - 2a)`` for the rank
  ``i`` of ``n`` by descending value (ties by date).

The positions (``OVERLAY_PLOTTING_POSITIONS``) are Weibull (``a = 0``), RMC-RFA's "median" (``rfa-median``,
``a = 0.3``), Gringorten (``a = 0.44``) and Hazen (``a = 0.5``): those of ``measures.PLOTTING_POSITIONS`` and RMC-RFA's,
named apart from RMC.Numerics' median position, whose constant differs. The overlay is a comparison, never an input to the
simulated curve.

``write_empirical_overlay`` writes the contract ``stochastics.postprocess.empirical-overlay`` 1.0 (Parquet and its CSV
twin, byte-for-byte reproducible); ``read_empirical_overlay`` reads it back.
"""

from __future__ import annotations

import json
import math
import numbers
import os
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from stochastics import results as _results
from stochastics.postprocess.measures import PLOTTING_POSITIONS
from stochastics.records.series import RecordSeries, datetime64_to_ticks, ticks_to_datetime64, water_years

__all__ = ["OVERLAY_CONTRACT", "OVERLAY_PLOTTING_POSITIONS", "OVERLAY_SCHEMA", "OVERLAY_VERSION", "EmpiricalOverlay",
           "empirical_overlay", "read_empirical_overlay", "write_empirical_overlay"]

OVERLAY_CONTRACT = "stochastics.postprocess.empirical-overlay"
"""The contract identifier written into the overlay's metadata."""

OVERLAY_VERSION = "1.0"
"""The contract version."""

OVERLAY_PLOTTING_POSITIONS: dict[str, float] = {**PLOTTING_POSITIONS, "rfa-median": 0.3}
"""The overlay's plotting-position constants ``a`` of ``(i - a) / (n + 1 - 2a)``: the annual-maximum read's and
RMC-RFA's "median" (0.3)."""

OVERLAY_SCHEMA = pa.schema([pa.field("year", pa.int64(), nullable=False),
                            pa.field("date_ticks", pa.int64(), nullable=False),
                            pa.field("value", pa.float64(), nullable=False),
                            pa.field("rank", pa.int64(), nullable=False),
                            pa.field("aep", pa.float64(), nullable=False)])
"""The overlay table's Arrow schema: one row per used year, in year order."""

_YEAR_START_MONTHS = {"water": 10, "calendar": 1}
_METADATA_KEY = "stochastics"


@dataclass(frozen=True)
class EmpiricalOverlay:
    """A record's observed annual maxima and their plotting positions.

    Parameters
    ----------
    name : str
        The series read.
    units : str
        Its unit.
    days : int
        The window length in days (the maxima are ``days``-day means).
    year : str
        ``"water"`` or ``"calendar"``.
    plotting_position : str
        The position's name (``OVERLAY_PLOTTING_POSITIONS``).
    years : numpy.ndarray
        The used years, ascending (water years named for the year they end in).
    values : numpy.ndarray
        Each used year's largest ``days``-day mean.
    dates : numpy.ndarray
        The last day of each maximum's window, ``datetime64[s]``.
    aeps : numpy.ndarray
        Each maximum's plotting position, an annual exceedance probability.
    skipped_years : numpy.ndarray
        The years the record touches that were incomplete or held no complete window.
    metadata : dict
        The record's identity and the settings, as written.
    """

    name: str
    units: str
    days: int
    year: str
    plotting_position: str
    years: np.ndarray = field(repr=False)
    values: np.ndarray = field(repr=False)
    dates: np.ndarray = field(repr=False)
    aeps: np.ndarray = field(repr=False)
    skipped_years: np.ndarray = field(repr=False)
    metadata: dict[str, Any] = field(default_factory=dict, repr=False)


def _year_lengths(labels: np.ndarray, start_month: int) -> np.ndarray:
    """Return the calendar days of each named year that starts on the first of ``start_month``."""
    first = labels - (1 if start_month > 1 else 0)
    starts = np.array([np.datetime64(f"{y:04d}-{start_month:02d}-01", "D") for y in first])
    ends = np.array([np.datetime64(f"{y + 1:04d}-{start_month:02d}-01", "D") for y in first])
    return (ends - starts).astype(np.int64)


def _positions(values: np.ndarray, alpha: float) -> tuple[np.ndarray, np.ndarray]:
    """Return the descending rank (ties in input order) and the plotting position of each value."""
    n = values.size
    order = np.argsort(-values, kind="stable")
    rank = np.empty(n, dtype=np.int64)
    rank[order] = np.arange(1, n + 1)
    return rank, (rank - alpha) / (n + 1 - 2 * alpha)


def empirical_overlay(series: RecordSeries, *, days: int = 1, name: str | None = None, year: str = "water",
                      plotting_position: str = "weibull", min_complete_fraction: float = 0.9) -> EmpiricalOverlay:
    """Return the observed annual maxima of a daily record's ``days``-day means, with their plotting positions.

    Parameters
    ----------
    series : RecordSeries
        A daily record (``step_hours`` 24); missing days are invalid steps.
    days : int, default 1
        The window length in days, at least 1 and less than the record length.
    name : str, optional
        The one-dimensional series to read; default the record's only one.
    year : {"water", "calendar"}, default "water"
        The annual block: water years (1 October to 30 September, named for the year they end in) or calendar years.
    plotting_position : {"weibull", "rfa-median", "gringorten", "hazen"}, default "weibull"
        The plotting position (``OVERLAY_PLOTTING_POSITIONS``).
    min_complete_fraction : float, default 0.9
        The smallest share of valid days a year needs, in (0, 1].

    Returns
    -------
    EmpiricalOverlay
        The used years, their maxima, the window end dates, the AEPs and the skipped years.

    Raises
    ------
    TypeError
        If ``series`` is not a ``RecordSeries`` or ``days`` is not an integer.
    ValueError
        If the record is not daily, ``name`` is missing or ambiguous, ``days``, ``year``, ``plotting_position`` or
        ``min_complete_fraction`` is out of its domain, or no year qualifies.
    """
    if not isinstance(series, RecordSeries):
        raise TypeError(f"series must be a RecordSeries; got {type(series).__name__}.")
    if series.step_hours != 24.0:
        raise ValueError(f"series must be a daily record (step_hours 24); got {series.step_hours}.")
    if isinstance(days, bool) or not isinstance(days, numbers.Integral):
        raise TypeError("days must be an integer.")
    window = int(days)
    if not 1 <= window < series.length:
        raise ValueError(f"days must lie in [1, {series.length}); got {days!r}.")
    if year not in _YEAR_START_MONTHS:
        raise ValueError(f"year must be one of {sorted(_YEAR_START_MONTHS)}; got {year!r}.")
    if plotting_position not in OVERLAY_PLOTTING_POSITIONS:
        raise ValueError(f"plotting_position must be one of {sorted(OVERLAY_PLOTTING_POSITIONS)}; got {plotting_position!r}.")
    if isinstance(min_complete_fraction, bool) or not isinstance(min_complete_fraction, numbers.Real) or not (
            0.0 < float(min_complete_fraction) <= 1.0):
        raise ValueError(f"min_complete_fraction must lie in (0, 1]; got {min_complete_fraction!r}.")
    one_dimensional = [n for n in series.names if series[n].ndim == 1]
    if name is None:
        if len(one_dimensional) != 1:
            raise ValueError(f"name the series to read; the record holds {list(series.names)}.")
        name = one_dimensional[0]
    elif name not in one_dimensional:
        raise ValueError(f"name must be a one-dimensional series of the record; got {name!r}, the record holds "
                         f"{list(series.names)}.")
    values = np.asarray(series[name], dtype=np.float64)
    valid = np.asarray(series.valid[name], dtype=bool)
    start_month = _YEAR_START_MONTHS[year]
    day_years = water_years(series.dates, start_month=start_month)
    labels = np.unique(day_years)
    valid_days = np.array([int(np.count_nonzero(valid[day_years == label])) for label in labels])
    complete = valid_days >= float(min_complete_fraction) * _year_lengths(labels, start_month)

    # Trailing windows ending at step window - 1 onward; complete only when every day is valid.
    filled = np.where(valid, values, 0.0)
    sums = np.convolve(filled, np.ones(window), mode="valid")
    counts = np.convolve(valid.astype(np.int64), np.ones(window, dtype=np.int64), mode="valid")
    means = np.where(counts == window, sums / window, np.nan)
    ends = np.arange(window - 1, series.length)
    end_years = day_years[ends]
    ticks = datetime64_to_ticks(series.dates)
    used, maxima, end_ticks, skipped = [], [], [], []
    for label, is_complete in zip(labels.tolist(), complete.tolist(), strict=True):
        in_year = np.flatnonzero((end_years == label) & np.isfinite(means))
        if is_complete and in_year.size:
            best = in_year[int(np.argmax(means[in_year]))]  # the first of tied windows
            used.append(label)
            maxima.append(float(means[best]))
            end_ticks.append(int(ticks[ends[best]]))
        else:
            skipped.append(label)
    if not used:
        raise ValueError("No year of the record is complete enough to give an annual maximum.")
    maxima_array = np.asarray(maxima, dtype=np.float64)
    rank, aeps = _positions(maxima_array, OVERLAY_PLOTTING_POSITIONS[plotting_position])
    metadata = {"contract": OVERLAY_CONTRACT, "version": OVERLAY_VERSION, "name": name, "units": str(series.units[name]),
                "days": window, "year": year, "plotting_position": plotting_position,
                "plotting_alpha": float(OVERLAY_PLOTTING_POSITIONS[plotting_position]),
                "min_complete_fraction": float(min_complete_fraction), "record_id": series.record_id,
                "skipped_years": json.dumps(skipped), "statistic": "trailing-mean"}
    return EmpiricalOverlay(name=name, units=str(series.units[name]), days=window, year=year,
                            plotting_position=plotting_position, years=np.asarray(used, dtype=np.int64),
                            values=maxima_array, dates=ticks_to_datetime64(np.asarray(end_ticks, dtype=np.int64)),
                            aeps=aeps, skipped_years=np.asarray(skipped, dtype=np.int64), metadata=metadata)


def _checked(metadata: Mapping[str, Any]) -> dict[str, Any]:
    """Return the overlay metadata sorted by key after checking it."""
    for key, value in metadata.items():
        if isinstance(value, bool) or not isinstance(value, (str, int, float)) or (
                isinstance(value, float) and not math.isfinite(value)):
            raise ValueError(f"Overlay metadata {key} must be a string or a finite number; got {value!r}.")
    if metadata.get("contract") != OVERLAY_CONTRACT or metadata.get("version") != OVERLAY_VERSION:
        raise ValueError("The metadata must name the empirical-overlay contract and version.")
    return dict(sorted(metadata.items()))


def write_empirical_overlay(stem: str | os.PathLike, overlay: EmpiricalOverlay) -> tuple[Path, Path]:
    """Write an overlay as Parquet and its CSV twin, byte-for-byte reproducible.

    Parameters
    ----------
    stem : str or os.PathLike
        Output stem; the files are ``<stem>.overlay.parquet`` and ``<stem>.overlay.csv``.
    overlay : EmpiricalOverlay
        The overlay from ``empirical_overlay``.

    Returns
    -------
    parquet_path : pathlib.Path
        The Parquet file.
    csv_path : pathlib.Path
        The CSV twin.

    Raises
    ------
    TypeError
        If ``overlay`` is not an ``EmpiricalOverlay``.
    """
    if not isinstance(overlay, EmpiricalOverlay):
        raise TypeError("overlay must be an EmpiricalOverlay.")
    rank, _ = _positions(overlay.values, OVERLAY_PLOTTING_POSITIONS[overlay.plotting_position])
    table = pa.Table.from_pydict({"year": overlay.years.tolist(),
                                  "date_ticks": datetime64_to_ticks(overlay.dates).tolist(),
                                  "value": overlay.values.tolist(), "rank": rank.tolist(),
                                  "aep": overlay.aeps.tolist()}, schema=OVERLAY_SCHEMA)
    return _results._write_artifact(stem, "overlay", table, overlay.metadata, checker=_checked)


def read_empirical_overlay(path: str | os.PathLike) -> EmpiricalOverlay:
    """Read an overlay written by ``write_empirical_overlay``.

    Parameters
    ----------
    path : str or os.PathLike
        The ``.overlay.parquet`` file.

    Returns
    -------
    EmpiricalOverlay
        The overlay as written.

    Raises
    ------
    ValueError
        If the file names another contract or major version, or has another schema.
    """
    stored = pq.read_table(str(path))
    raw = stored.schema.metadata or {}
    if (raw or {}).get(_METADATA_KEY.encode("utf-8")) is None:
        raise ValueError(f"{path} carries no overlay metadata.")
    metadata = json.loads((raw or {}).get(_METADATA_KEY.encode("utf-8")).decode("utf-8"))
    if metadata.get("contract") != OVERLAY_CONTRACT or not str(metadata.get("version", "")).startswith("1."):
        raise ValueError(f"{path} is not a {OVERLAY_CONTRACT} 1.x file.")
    table = stored.replace_schema_metadata(None)
    if not table.schema.equals(OVERLAY_SCHEMA):
        raise ValueError(f"{path} does not have the overlay schema.")
    columns = {name: np.asarray(table[name].to_pylist()) for name in OVERLAY_SCHEMA.names}
    return EmpiricalOverlay(name=metadata["name"], units=metadata["units"], days=int(metadata["days"]),
                            year=metadata["year"], plotting_position=metadata["plotting_position"],
                            years=columns["year"].astype(np.int64), values=columns["value"].astype(np.float64),
                            dates=ticks_to_datetime64(columns["date_ticks"].astype(np.int64)),
                            aeps=columns["aep"].astype(np.float64),
                            skipped_years=np.asarray(json.loads(metadata["skipped_years"]), dtype=np.int64),
                            metadata=dict(metadata))
