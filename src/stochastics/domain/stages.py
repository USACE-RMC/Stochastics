# This file holds code adapted from SLAM-SIGSIM (https://github.com/blfitzgerald/SLAM-SIGSIM, commit 1a55b2a2) and
# slam-plugin (https://github.com/USACE-Cloud-Compute/slam-plugin, commit acb2eddc), used under the MIT License.
# Stochastics itself is under the Zero-Clause BSD licence (LICENSE); the notice below covers the ported code and stays
# with it.
#
# Copyright (c) 2026 Benjamin FitzGerald
# Copyright (c) 2026 USACE Cloud Compute
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

"""The first three SLAM stages on arrays: watershed-average precipitation, annual maxima, spatial L-moments.

These are ports of SLAM-SIGSIM's ``1.PP2WAP.py``, ``2.AMC.py`` and ``3.LMC.py`` (MIT licence, Benjamin
FitzGerald) and of the slam-plugin helpers that run around them (MIT licence, USACE Cloud Compute): the
in-domain gap fill before PP2WAP and LMC, and the in-basin fill of the CLMPV grid reference. The licences
are carried in ``stochastics/domain/LICENSES``. Files are replaced by arrays: a record is a
``(stamps, rows, columns)`` array of hourly precipitation in mm on an ascending latitude-longitude grid, with
its ``datetime64`` stamps.

An *anchor* is the north-west corner cell of a placement of the watershed mask: the footprint of anchor
``(r, c)`` covers rows ``r - mask_rows + 1`` through ``r`` and columns ``c`` through ``c + mask_columns - 1``
of the grid (latitude ascends with the row index).

The arithmetic is SLAM's, operation for operation, except the sample L-moments, which come from
RMC.Numerics (``l_moment_statistics``). ``annual_maxima`` fixes two SLAM quirks by default and reproduces them
with ``compatibility="slam-compatible"``; ``docs/reference/domain.md`` lists every difference and where SLAM's
results depend on its file layout. The stages sample nothing.
"""

from __future__ import annotations

import math
import warnings
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from stochastics.domain.watershed import Watershed, WatershedMask, _ascending_axis, _rasterio_features, watershed_mask

__all__ = [
    "COMPATIBILITY_MODES",
    "ZERO_CELL_RULES",
    "AnnualMaxima",
    "LMomentField",
    "PlacementAverages",
    "SpatialLMoments",
    "WatershedAnnualMaxima",
    "annual_maxima",
    "fill_basin_gaps",
    "fill_in_domain_gaps",
    "l_coefficient_of_variation",
    "l_moment_statistics",
    "spatial_l_moments",
    "watershed_annual_maxima",
    "watershed_average_precipitation",
]

_HOUR = np.timedelta64(3600, "s")

COMPATIBILITY_MODES = ("corrected", "slam-compatible")
"""The behaviours of the stages: SLAM's quirks fixed (the default), or SLAM's results reproduced exactly."""


ZERO_CELL_RULES = ("kept-at-anchors", "kept", "dropped")
"""Which zero-precipitation cells enter the L-moments of the anchor composites and of the bootstrap trials.

``"kept-at-anchors"`` (the default, SLAM's rule): an anchor's statistics use every watershed cell, zeros
included, while each bootstrap trial drops its zero cells. ``"kept"``: both keep zero cells. ``"dropped"``: both
drop them. Missing cells never enter a bootstrap trial.
"""


def _zero_cells(value: object) -> tuple[bool, bool]:
    """Return whether the anchors and the bootstrap drop zero cells under a ``ZERO_CELL_RULES`` value."""
    if value not in ZERO_CELL_RULES:
        raise ValueError(f"zero_cells must be one of {ZERO_CELL_RULES}; got {value!r}.")
    return value == "dropped", value != "kept"


def _compatibility(value: object) -> bool:
    """Return True for ``"slam-compatible"``, False for ``"corrected"``; refuse anything else."""
    if value not in COMPATIBILITY_MODES:
        raise ValueError(f"compatibility must be one of {COMPATIBILITY_MODES}; got {value!r}.")
    return value == "slam-compatible"


def _record(precipitation: object, name: str = "precipitation") -> np.ndarray:
    """Return a three-dimensional floating-point record array (no copy when possible)."""
    values = np.asarray(precipitation)
    if values.ndim != 3 or values.dtype.kind != "f":
        raise ValueError(f"{name} must be a floating-point array of shape (stamps, rows, columns); got "
                         f"{values.dtype} with shape {values.shape}.")
    return values


def _stamps(stamps: object, count: int) -> np.ndarray:
    """Return strictly ascending ``datetime64[ns]`` stamps of the given count."""
    values = np.asarray(stamps)
    if values.dtype.kind != "M":
        raise ValueError(f"stamps must be datetime64 values; got {values.dtype}.")
    values = values.astype("datetime64[ns]")
    if values.ndim != 1 or values.size != count:
        raise ValueError(f"stamps must be one-dimensional with {count} values; got shape {values.shape}.")
    if np.any(np.isnat(values)) or np.any(values[1:] <= values[:-1]):
        raise ValueError("stamps must be strictly ascending and not NaT.")
    return values


def fill_in_domain_gaps(days: Sequence[np.ndarray]) -> tuple[list[np.ndarray], int]:
    """Set the missing in-domain cells of a run of daily records to 0, as slam-plugin does before PP2WAP and LMC.

    The domain is the set of cells finite at the first stamp of a majority of a sample of the days (every
    ``max(1, n // 40)``-th day, from the first); a cell outside it (missing in most days, as over open
    water) stays missing, so the set of valid anchors is kept. Inside it, every non-finite value is set to
    0. Fewer than two days are returned unchanged.

    Parameters
    ----------
    days : sequence of numpy.ndarray
        The daily records in file-name order, each ``(stamps, rows, columns)`` on one grid.

    Returns
    -------
    days : list of numpy.ndarray
        The records, filled copies where anything was filled and the given arrays otherwise.
    filled : int
        The number of days that held a filled value.

    Raises
    ------
    ValueError
        If a record is not three-dimensional floating point, or the grids differ.
    """
    records = [_record(day, "days") for day in days]
    if len(records) < 2:
        return records, 0
    shape = records[0].shape[1:]
    if any(record.shape[1:] != shape for record in records):
        raise ValueError("Every day must lie on the same grid.")
    sample = records[:: max(1, len(records) // 40)]
    finite = None
    for record in sample:
        count = np.isfinite(record[0]).astype(np.int32)
        finite = count if finite is None else finite + count
    domain = finite >= (len(sample) // 2 + 1)
    filled = 0
    result = []
    for record in records:
        bad = ~np.isfinite(record) & domain[None, :, :]
        if bad.any():
            record = record.copy()
            record[bad] = 0.0
            filled += 1
        result.append(record)
    return result, filled


def fill_basin_gaps(precipitation: object, latitude: object, longitude: object,
                    watershed: Watershed) -> tuple[np.ndarray, int]:
    """Set the missing values inside the watershed to 0, as slam-plugin does to the CLMPV grid reference.

    The watershed is burned onto the full grid under ``all_touched`` (no crop); inside it every
    non-finite value becomes 0.

    Parameters
    ----------
    precipitation : array_like
        One record ``(stamps, rows, columns)``.
    latitude : array_like
        The grid's latitudes, strictly ascending.
    longitude : array_like
        The grid's longitudes, strictly ascending.
    watershed : Watershed
        The watershed.

    Returns
    -------
    precipitation : numpy.ndarray
        A filled copy, or the given array when nothing was missing inside.
    cells : int
        The number of watershed cells when anything was filled, else 0 (slam-plugin's report).

    Raises
    ------
    ValueError
        If the record does not match the grid.
    ImportError
        If rasterio is not installed.
    """
    values = _record(precipitation)
    features = _rasterio_features()
    from affine import Affine

    lat = _ascending_axis(latitude, "latitude")
    lon = _ascending_axis(longitude, "longitude")
    if values.shape[1:] != (lat.size, lon.size):
        raise ValueError(f"precipitation must have shape (stamps, {lat.size}, {lon.size}); got {values.shape}.")
    lon_res = (lon[-1] - lon[0]) / (len(lon) - 1)
    lat_res = (lat[-1] - lat[0]) / (len(lat) - 1)
    transform = Affine(lon_res, 0.0, lon[0] - lon_res / 2, 0.0, lat_res, lat[0] - lat_res / 2)
    basin = features.rasterize(((geometry, 1) for geometry in watershed.geometries), out_shape=(lat.size, lon.size),
                               transform=transform, fill=0, all_touched=True, dtype="float32") == 1
    bad = ~np.isfinite(values) & basin[None, :, :]
    if not bad.any():
        return values, 0
    values = values.copy()
    values[bad] = 0.0
    return values, int(basin.sum())


@dataclass(frozen=True, eq=False)
class PlacementAverages:
    """The watershed-average precipitation of every anchor at every stamp (one PP2WAP run).

    Parameters
    ----------
    values : numpy.ndarray
        ``(stamps, rows, columns)`` in the record's dtype: the footprint mean rounded to 0.1 mm, NaN
        where the anchor's footprint leaves the grid or holds a missing cell at that stamp.
    mask : WatershedMask
        The mask the run placed: the watershed with the cells missing at any stamp of the record removed.
    recovered_anchors : int
        Anchors whose own cell is missing at the first stamp but whose footprint is complete (SLAM adds
        them so a basin next to open water keeps its anchors).
    """

    values: np.ndarray
    mask: WatershedMask
    recovered_anchors: int


def watershed_average_precipitation(precipitation: object, latitude: object, longitude: object,
                                    watershed: Watershed) -> PlacementAverages:
    """Place the watershed at every anchor and average the precipitation under it (SLAM's PP2WAP).

    Negative values are treated as missing. The mask is ``watershed_mask`` over this record (a cell
    missing at any stamp is dropped from it). The anchors are the cells finite at the first stamp, then
    the missing ones whose footprint is complete at that stamp; at each stamp an anchor's value is the
    numba ``np.mean`` of its footprint's masked cells in the record's dtype, rounded to one decimal with
    ``np.round`` and stored in that dtype, or NaN if any of those cells is missing.

    Parameters
    ----------
    precipitation : array_like
        The record ``(stamps, rows, columns)``, floating point; SLAM runs one calendar year at a time.
    latitude : array_like
        The grid's latitudes, strictly ascending (as AORC holds them).
    longitude : array_like
        The grid's longitudes, strictly ascending.
    watershed : Watershed
        The watershed.

    Returns
    -------
    PlacementAverages
        The averages, the mask and the count of recovered anchors.

    Raises
    ------
    ValueError
        If the record does not match the grid or the watershed misses the grid.
    ImportError
        If rasterio is not installed.
    """
    from stochastics.domain._kernels import placement_averages

    values = _record(precipitation)
    with np.errstate(invalid="ignore"):
        data = np.where(values >= 0, values, values.dtype.type(np.nan))
    data = np.ascontiguousarray(data)
    mask = watershed_mask(watershed, latitude, longitude, data, crop=True)
    mask_rows, mask_columns = mask.shape
    indices = mask.flat_indices
    first = data[0]
    rows, columns = np.where(~np.isnan(first))
    anchor_rows = list(rows)
    anchor_columns = list(columns)
    recovered = 0
    for row, column in zip(*np.where(np.isnan(first))):
        row_start = row - mask_rows + 1
        column_stop = column + mask_columns
        if row_start < 0 or row + 1 > first.shape[0] or column_stop > first.shape[1]:
            continue
        footprint = first[row_start : row + 1, column:column_stop].flatten()
        if not np.any(np.isnan(footprint[indices])):
            anchor_rows.append(row)
            anchor_columns.append(column)
            recovered += 1
    anchor_rows_array = np.asarray(anchor_rows, dtype=np.int64)
    anchor_columns_array = np.asarray(anchor_columns, dtype=np.int64)
    averages = placement_averages(data, indices, mask_rows, mask_columns, anchor_rows_array, anchor_columns_array)
    result = np.full_like(data, np.nan)
    for index in range(anchor_rows_array.size):
        result[:, anchor_rows_array[index], anchor_columns_array[index]] = np.round(averages[index, :], decimals=1)
    return PlacementAverages(values=result, mask=mask, recovered_anchors=recovered)


@dataclass(frozen=True, eq=False)
class AnnualMaxima:
    """One year's maximum D-hour watershed-average precipitation at every anchor (one AMC run).

    Parameters
    ----------
    year : int
        The year.
    duration_hours : int
        The window length D in stamps (hours).
    depth : numpy.ndarray
        ``(rows, columns)`` in the averages' dtype: the largest D-stamp total, NaN where none is defined.
    window_start : numpy.ndarray
        ``datetime64[ns]`` ``(rows, columns)``: the first stamp of the maximum window, NaT where ``depth``
        is NaN.
    window_end : numpy.ndarray
        ``datetime64[ns]`` ``(rows, columns)``: the last stamp of the window (inclusive).
    file_days : numpy.ndarray
        ``datetime64[D]`` ``(window_days, rows, columns)``: SLAM's ``file_days``, the days whose files hold
        the window under SLAM's convention that a file covers 01:00 through 00:00 of the next day, NaT
        past the last.
    """

    year: int
    duration_hours: int
    depth: np.ndarray
    window_start: np.ndarray
    window_end: np.ndarray
    file_days: np.ndarray


def _file_day(stamp: np.datetime64) -> np.datetime64:
    """Return the day of the file a stamp belongs to under SLAM's 01:00 through 00:00 file convention."""
    day = stamp.astype("datetime64[D]")
    if stamp - day.astype("datetime64[ns]") < _HOUR:
        return day - np.timedelta64(1, "D")
    return day


def _season_bound(year: int, month_day: str, name: str) -> np.datetime64:
    """Return midnight of a ``MMDD`` day of a year."""
    if not (isinstance(month_day, str) and len(month_day) == 4 and month_day.isdigit()):
        raise ValueError(f"{name} must be a MMDD string; got {month_day!r}.")
    try:
        return np.datetime64(f"{year:04d}-{month_day[:2]}-{month_day[2:]}", "ns")
    except ValueError:
        raise ValueError(f"{name} {month_day!r} is not a day of {year}.") from None


def _blocked_cumulative_sum(values: np.ndarray, block_lengths: Sequence[int]) -> np.ndarray:
    """Return the running sum along time accumulated block by block, as a dask ``cumsum`` computes it.

    Each block's own running sum is computed, then the carried total of the earlier blocks (the last
    value of the previous block's result) is added to it.
    """
    result = np.empty_like(values)
    start = 0
    carry = None
    for length in block_lengths:
        block = np.cumsum(values[start : start + length], axis=0)
        result[start : start + length] = block if carry is None else carry + block
        carry = result[start + length - 1 : start + length]
        start += length
    return result


def annual_maxima(averages: object, stamps: object, year: int, duration_hours: int, *, season_start: str = "0101",
                  season_end: str = "1231", block_lengths: Sequence[int] | None = None,
                  compatibility: str = "corrected") -> AnnualMaxima:
    """Find one year's maximum D-hour total of the watershed-average precipitation (SLAM's AMC).

    The stamps from ``season_start`` 00:00 through ``season_end`` 23:00 of ``year`` are kept. The D-hour
    totals are differences of the running sum and the running sum D stamps earlier; the running sum is
    accumulated block by block as SLAM's dask graph does, one block per daily file unless
    ``block_lengths`` says otherwise. ``depth`` is the largest total and the window is the first position
    of it.

    By default (``compatibility="corrected"``) every window of D consecutive season stamps is formed,
    including the one that starts at the first stamp, and a missing stamp voids only the windows that
    contain it: the running sum counts a missing value as 0 and a window holding one is set aside, so
    ``depth`` and its window always name the same complete window. A window is D consecutive hours: one
    whose first and last stamps are not D - 1 hours apart, because hours are missing from the record (a
    missing day, for example), is void too. With ``compatibility="slam-compatible"`` SLAM's arithmetic is
    kept exactly: the window of stamps 0 through D - 1 is never formed, a missing
    stamp propagates through the running sum and voids every later window of the cell, ``depth`` is the
    largest total ignoring NaN, and the window is the first position under ``numpy.argmax``, which takes a
    NaN total first (so after a gap the window names the first voided window, not the one ``depth`` came
    from). SLAM forms its windows over stamp positions, so in this mode a record with missing hours joins
    stamps that are not consecutive into one window; ``build_transposition_domains`` therefore refuses a
    SLAM-compatible record whose season days are not consecutive.

    Parameters
    ----------
    averages : array_like
        One year's ``PlacementAverages.values`` (or any ``(stamps, rows, columns)`` floating-point array).
    stamps : array_like
        Their ``datetime64`` stamps, strictly ascending.
    year : int
        The year.
    duration_hours : int
        The window length D in stamps, at least 1.
    season_start : str, default "0101"
        The first day (``MMDD``) of the season.
    season_end : str, default "1231"
        The last day (``MMDD``) of the season.
    block_lengths : sequence of int, optional
        The lengths of the time blocks SLAM's input files are read in (the time chunks of its WAP files),
        in order, summing to the number of season stamps. By default, one block per calendar day of the
        season stamps, which is SLAM's layout when each daily file is one chunk.
    compatibility : str, default "corrected"
        ``"corrected"`` or ``"slam-compatible"`` (see above).

    Returns
    -------
    AnnualMaxima
        The maxima, their windows and SLAM's ``file_days``.

    Raises
    ------
    ValueError
        If an argument is invalid, the season holds too few stamps for one window (D, or D + 1 when SLAM
        compatible), or ``block_lengths`` does not cover the season stamps.
    """
    slam = _compatibility(compatibility)
    values = _record(averages, "averages")
    times = _stamps(stamps, values.shape[0])
    if isinstance(duration_hours, bool) or not isinstance(duration_hours, (int, np.integer)) or duration_hours < 1:
        raise ValueError(f"duration_hours must be a positive integer; got {duration_hours!r}.")
    duration = int(duration_hours)
    year = int(year)
    first = _season_bound(year, season_start, "season_start")
    last = _season_bound(year, season_end, "season_end") + np.timedelta64(23, "h")
    keep = (times >= first) & (times <= last)
    values = values[keep]
    times = times[keep]
    needed = duration + 1 if slam else duration
    if times.size < needed:
        raise ValueError(f"The season of {year} holds {times.size} stamps; at least {needed} are needed.")
    if block_lengths is None:
        days = times.astype("datetime64[D]")
        boundaries = np.flatnonzero(days[1:] != days[:-1]) + 1
        block_lengths = np.diff(np.concatenate([[0], boundaries, [times.size]])).tolist()
    else:
        block_lengths = [int(length) for length in block_lengths]
        if any(length < 1 for length in block_lengths) or sum(block_lengths) != times.size:
            raise ValueError(f"block_lengths must be positive and sum to the {times.size} season stamps.")
    window_days = 2 if duration <= 25 else math.ceil(duration / 24) + 1
    if slam:
        cumulative = _blocked_cumulative_sum(values, block_lengths)
        shifted = np.full_like(cumulative, np.nan)
        shifted[duration:] = cumulative[:-duration]
        totals = cumulative - shifted
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            depth = np.nanmax(totals, axis=0)
        # Position p of totals[D:] is the window of stamps p + 1 through p + D.
        starts = np.argmax(totals[duration:], axis=0) + 1
    else:
        missing = np.isnan(values)
        cumulative = _blocked_cumulative_sum(np.where(missing, values.dtype.type(0), values), block_lengths)
        counts = np.cumsum(missing, axis=0)
        shifted = np.zeros_like(cumulative)
        shifted[duration:] = cumulative[:-duration]
        shifted_counts = np.zeros_like(counts)
        shifted_counts[duration:] = counts[:-duration]
        # totals[e] is the window of stamps e - D + 1 through e.
        totals = cumulative - shifted
        totals[counts - shifted_counts > 0] = np.nan
        totals[: duration - 1] = np.nan
        # A window must be D consecutive hours: one whose stamps span more (hours missing from the record,
        # such as a missing day) is void, as a window holding a missing value is.
        span = times[duration - 1:] - times[: times.size - duration + 1]
        totals[duration - 1:][span != np.timedelta64(duration - 1, "h")] = np.nan
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            depth = np.nanmax(totals, axis=0)
        complete = ~np.isnan(depth)
        ends = np.zeros(depth.shape, dtype=np.int64)
        ends[complete] = np.nanargmax(totals[:, complete], axis=0)
        starts = ends - duration + 1
    rows, columns = depth.shape
    window_start = np.full((rows, columns), np.datetime64("NaT", "ns"), dtype="datetime64[ns]")
    window_end = np.full((rows, columns), np.datetime64("NaT", "ns"), dtype="datetime64[ns]")
    file_days = np.full((window_days, rows, columns), np.datetime64("NaT", "D"), dtype="datetime64[D]")
    for row, column in zip(*np.where(~np.isnan(depth))):
        index = int(starts[row, column])
        window_start[row, column] = times[index]
        window_end[row, column] = times[index + duration - 1]
        # SLAM's file_days run from the file of the stamp before the window to the file of its last stamp.
        before = times[index - 1] if index > 0 else times[index] - _HOUR
        first_day = _file_day(before)
        last_day = _file_day(times[index + duration - 1])
        count = int((last_day - first_day) / np.timedelta64(1, "D")) + 1
        if count > window_days:
            raise ValueError(f"The window at row {row}, column {column} spans {count} file days; SLAM holds "
                             f"{window_days}.")
        file_days[:count, row, column] = first_day + np.arange(count)
    return AnnualMaxima(year=year, duration_hours=duration, depth=depth, window_start=window_start,
                        window_end=window_end, file_days=file_days)


def _ordered_maxima(maxima: Sequence[AnnualMaxima], shape: tuple[int, int]) -> list[AnnualMaxima]:
    """Return the annual maxima checked: at least one, one duration, ascending distinct years, one grid."""
    items = list(maxima)
    if not items:
        raise ValueError("maxima must hold at least one AnnualMaxima.")
    for item in items:
        if not isinstance(item, AnnualMaxima):
            raise TypeError(f"maxima must hold AnnualMaxima values; got {type(item).__name__}.")
        if item.depth.shape != shape:
            raise ValueError(f"Every annual maximum must lie on the {shape} grid; got {item.depth.shape}.")
    years = [item.year for item in items]
    if any(later <= earlier for earlier, later in zip(years, years[1:])):
        raise ValueError(f"maxima must be in ascending year order without repeats; got {years}.")
    if len({item.duration_hours for item in items}) != 1:
        raise ValueError("Every annual maximum must have the same duration.")
    return items


def _stamp_indices(times: np.ndarray, wanted: np.ndarray) -> np.ndarray:
    """Return the index of each wanted stamp among ``times``, or raise when one is missing."""
    positions = np.searchsorted(times, wanted)
    positions = np.minimum(positions, times.size - 1)
    if not np.all(times[positions] == wanted):
        missing = wanted[times[positions] != wanted][0]
        raise ValueError(f"The record holds no stamp {missing}; it must cover every annual-maximum window.")
    return positions


def l_moment_statistics(sample: object) -> tuple[float, float, float, float]:
    """Return the sample L-moments ``(l1, l2, t3, t4)`` of a sample from RMC.Numerics ``Statistics.LinearMoments``.

    The values are Numerics' (``pynumerics.statistics.linear_moments``), unchanged. A sample of fewer than
    four values gives NaN throughout, as Numerics does.

    Parameters
    ----------
    sample : array_like
        One-dimensional float values.

    Returns
    -------
    tuple of float
        ``(l1, l2, t3, t4)``.

    Raises
    ------
    ValueError
        If ``sample`` is not one-dimensional.
    """
    from pynumerics.statistics import linear_moments

    values = np.asarray(sample, dtype=np.float64)
    if values.ndim != 1:
        raise ValueError("sample must be one-dimensional.")
    l1, l2, t3, t4 = (float(value) for value in linear_moments(values))
    return l1, l2, t3, t4


def l_coefficient_of_variation(l1: float, l2: float) -> float:
    """Return the L-CV ``l2 / l1`` (NaN when it is undefined), the one L-moment ratio Numerics does not return.

    Parameters
    ----------
    l1 : float
        The first sample L-moment.
    l2 : float
        The second sample L-moment.

    Returns
    -------
    float
        ``l2 / l1``.
    """
    with np.errstate(divide="ignore", invalid="ignore"):
        return float(np.float64(l2) / np.float64(l1))


@dataclass(frozen=True, eq=False)
class LMomentField:
    """Spatial L-moments of a composite annual-maximum field at every anchor (NaN off the anchors).

    Parameters
    ----------
    l_location : numpy.ndarray
        Float64 ``(rows, columns)``: the first L-moment (SLAM's ``l1``).
    l_coefficient_of_variation : numpy.ndarray
        The L-CV, second L-moment over the first (SLAM's ``lcv``).
    l_skewness : numpy.ndarray
        The third L-moment ratio (SLAM's ``l3``).
    l_kurtosis : numpy.ndarray
        The fourth L-moment ratio (SLAM's ``l4``).
    """

    l_location: np.ndarray
    l_coefficient_of_variation: np.ndarray
    l_skewness: np.ndarray
    l_kurtosis: np.ndarray


@dataclass(frozen=True, eq=False)
class SpatialLMoments:
    """The output of SLAM's LMC stage: L-moment fields of the mean and the median composites.

    Parameters
    ----------
    mean : LMomentField
        From the mean over years of each basin cell's annual-maximum total.
    median : LMomentField
        From the median over years.
    latitude : numpy.ndarray
        The grid's latitudes.
    longitude : numpy.ndarray
        The grid's longitudes.
    anchors : int
        The anchors with a positive annual maximum in every year, the ones the fields are defined at.
    """

    mean: LMomentField
    median: LMomentField
    latitude: np.ndarray
    longitude: np.ndarray
    anchors: int

    def composite(self, method: str) -> LMomentField:
        """Return the field of one composite method.

        Parameters
        ----------
        method : str
            ``"mean"`` or ``"median"``.

        Returns
        -------
        LMomentField
            The field.

        Raises
        ------
        ValueError
            If ``method`` is neither.
        """
        if method == "mean":
            return self.mean
        if method == "median":
            return self.median
        raise ValueError(f"method must be 'mean' or 'median'; got {method!r}.")


def spatial_l_moments(precipitation: object, stamps: object, latitude: object, longitude: object,
                      maxima: Sequence[AnnualMaxima], mask: WatershedMask, *,
                      zero_cells: str = "kept-at-anchors") -> SpatialLMoments:
    """Compute the spatial L-moments of the composite annual-maximum field at every anchor (SLAM's LMC).

    The anchors are the cells whose annual maximum is positive in every year. For each anchor and year
    the raw precipitation of the maximum window is summed over time under the footprint (numba
    ``np.sum`` over the time axis, in the record's dtype) and gathered at the mask's cells; the
    composite per cell is the mean (numba ``np.mean``) or the median over years. The composite's sample
    L-moments ``l1``, ``l2``, ``t3`` and ``t4`` come from RMC.Numerics (``Statistics.LinearMoments``,
    through ``l_moment_statistics``); the L-CV is ``l2 / l1`` (``l_coefficient_of_variation``). SLAM runs the anchors in
    blocks of 15 longitude columns and merges them; the blocks do not change any value, so all anchors are
    computed at once here.

    Parameters
    ----------
    precipitation : array_like
        The raw record ``(stamps, rows, columns)`` after the in-domain gap fill; it must hold every stamp
        of every window (SLAM stages only those days).
    stamps : array_like
        Its ``datetime64`` stamps, strictly ascending.
    latitude : array_like
        The grid's latitudes, strictly ascending.
    longitude : array_like
        The grid's longitudes, strictly ascending.
    maxima : sequence of AnnualMaxima
        The annual maxima in ascending year order.
    mask : WatershedMask
        The watershed mask SLAM's LMC places (built from its grid reference day).
    zero_cells : str, default "kept-at-anchors"
        ``ZERO_CELL_RULES``: with ``"dropped"`` the composite's zero (and missing) cells are left out of an
        anchor's statistics; otherwise every watershed cell enters them, as SLAM does.

    Returns
    -------
    SpatialLMoments
        The fields.

    Raises
    ------
    ValueError
        If the arrays disagree, the record misses a window stamp, or ``zero_cells`` is unknown.
    """
    from stochastics.domain._kernels import composite_fields

    drop_zeros, _ = _zero_cells(zero_cells)
    values = np.ascontiguousarray(_record(precipitation))
    times = _stamps(stamps, values.shape[0])
    lat = _ascending_axis(latitude, "latitude")
    lon = _ascending_axis(longitude, "longitude")
    if values.shape[1:] != (lat.size, lon.size):
        raise ValueError(f"precipitation must have shape (stamps, {lat.size}, {lon.size}); got {values.shape}.")
    items = _ordered_maxima(maxima, (lat.size, lon.size))
    depth = np.stack([item.depth for item in items])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        valid = np.min(depth, axis=0) > 0
    anchor_rows, anchor_columns = np.where(valid)
    starts = np.zeros(depth.shape, dtype=np.int64)
    ends = np.zeros(depth.shape, dtype=np.int64)
    for year, item in enumerate(items):
        starts[year][valid] = _stamp_indices(times, item.window_start[valid])
        ends[year][valid] = _stamp_indices(times, item.window_end[valid])
    mask_rows, mask_columns = mask.shape
    composites = composite_fields(values, starts, ends, mask.flat_indices, mask_rows, mask_columns,
                                  anchor_rows.astype(np.int64), anchor_columns.astype(np.int64))
    fields = []
    for slot in range(2):
        arrays = [np.full((lat.size, lon.size), np.nan) for _ in range(4)]
        for index in range(anchor_rows.size):
            sample = composites[index, slot]
            if drop_zeros:
                sample = sample[~np.isnan(sample) & (sample != 0)]
            l1, l2, t3, t4 = l_moment_statistics(sample)
            for array, value in zip(arrays, (l1, l_coefficient_of_variation(l1, l2), t3, t4)):
                array[anchor_rows[index], anchor_columns[index]] = value
        fields.append(LMomentField(*arrays))
    return SpatialLMoments(mean=fields[0], median=fields[1], latitude=lat, longitude=lon,
                           anchors=int(anchor_rows.size))


@dataclass(frozen=True, eq=False)
class WatershedAnnualMaxima:
    """The hourly precipitation of the home placement's annual-maximum windows (SLAM's WSAM file).

    Parameters
    ----------
    years : numpy.ndarray
        The years, ascending.
    values : numpy.ndarray
        Float64 ``(years, duration, mask_rows, mask_columns)``: the record times the mask (NaN outside
        the watershed) at each stamp of the home anchor's window.
    stamps : numpy.ndarray
        ``datetime64[ns]`` ``(years, duration)``: the window's stamps.
    latitude : numpy.ndarray
        The latitudes of the mask rows.
    longitude : numpy.ndarray
        The longitudes of the mask columns.
    """

    years: np.ndarray
    values: np.ndarray
    stamps: np.ndarray
    latitude: np.ndarray
    longitude: np.ndarray

    @property
    def totals(self) -> np.ndarray:
        """The window totals ``(years, mask_rows, mask_columns)``: the sum over the stamps, NaN kept."""
        return np.sum(self.values, axis=1)


def watershed_annual_maxima(precipitation: object, stamps: object, latitude: object, longitude: object,
                            maxima: Sequence[AnnualMaxima], mask: WatershedMask) -> WatershedAnnualMaxima:
    """Extract the watershed's own annual-maximum storms at the home placement (the WSAM part of SLAM's LMC).

    The home anchor is the grid cell at the mask's northernmost latitude and westernmost longitude. For
    each year the record over the home anchor's window (every stamp from ``window_start`` through
    ``window_end``) and footprint is multiplied by the mask.

    Parameters
    ----------
    precipitation : array_like
        The raw record ``(stamps, rows, columns)`` after the in-domain gap fill.
    stamps : array_like
        Its ``datetime64`` stamps, strictly ascending.
    latitude : array_like
        The grid's latitudes, strictly ascending.
    longitude : array_like
        The grid's longitudes, strictly ascending.
    maxima : sequence of AnnualMaxima
        The annual maxima in ascending year order.
    mask : WatershedMask
        The watershed mask SLAM's LMC places.

    Returns
    -------
    WatershedAnnualMaxima
        The windows.

    Raises
    ------
    ValueError
        If the mask's corner is not a grid cell, the home anchor has no window in a year, or a window
        does not hold ``duration_hours`` stamps of the record.
    """
    values = _record(precipitation)
    times = _stamps(stamps, values.shape[0])
    lat = _ascending_axis(latitude, "latitude")
    lon = _ascending_axis(longitude, "longitude")
    items = _ordered_maxima(maxima, (lat.size, lon.size))
    rows = np.where(np.nanmax(mask.latitude) == lat)[0]
    columns = np.where(np.nanmin(mask.longitude) == lon)[0]
    if rows.size != 1 or columns.size != 1:
        raise ValueError("The mask's north-west corner is not a cell of the grid.")
    row, column = int(rows[0]), int(columns[0])
    mask_rows, mask_columns = mask.shape
    if row - mask_rows + 1 < 0 or column + mask_columns > lon.size:
        raise ValueError("The home placement leaves the grid.")
    duration = items[0].duration_hours
    windows = np.full((len(items), duration, mask_rows, mask_columns), np.nan)
    window_stamps = np.full((len(items), duration), np.datetime64("NaT", "ns"), dtype="datetime64[ns]")
    for year, item in enumerate(items):
        start = item.window_start[row, column]
        end = item.window_end[row, column]
        if np.isnat(start) or np.isnat(end):
            raise ValueError(f"The home anchor has no annual-maximum window in {item.year}.")
        keep = (times >= start) & (times <= end)
        if np.count_nonzero(keep) != duration:
            raise ValueError(f"The record holds {np.count_nonzero(keep)} stamps of the {item.year} window; "
                             f"{duration} are needed.")
        footprint = values[keep, row - mask_rows + 1 : row + 1, column : column + mask_columns]
        windows[year] = footprint * mask.values
        window_stamps[year] = times[keep]
    return WatershedAnnualMaxima(years=np.array([item.year for item in items]), values=windows, stamps=window_stamps,
                                 latitude=lat[row - mask_rows + 1 : row + 1].copy(),
                                 longitude=lon[column : column + mask_columns].copy())
