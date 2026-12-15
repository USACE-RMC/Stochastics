# This file holds code adapted from slam-plugin (https://github.com/USACE-Cloud-Compute/slam-plugin, commit acb2eddc),
# used under the MIT License. Stochastics itself is under the Zero-Clause BSD licence (LICENSE); the notice below covers
# the ported code and stays with it.
#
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

"""The grid of a transposition-domain run: the search window around the watershed and the coarsened grid.

slam-plugin's ``aorc_to_daily_nc`` action (MIT licence, USACE Cloud Compute; carried in
``stochastics/domain/LICENSES``) clips AORC to the watershed's bounding box widened by a buffer, optionally
coarsens the ~800 m grid by an integer factor, and writes one NetCDF file per day. Reading AORC and
writing the daily files are done by the package's archive and RainyDay writer
(``stochastics.exports.rainyday.export_rainyday_archive``); this module holds the two grid steps the action
adds: ``search_window`` (the clip) and ``coarsen`` with ``coarsening_factor`` (the resample). Both are
the action's arithmetic: the window keeps every row and column between the first and last coordinate
inside the box, and ``coarsen`` is xarray's ``coarsen(..., boundary="trim")`` reduction, a NaN-skipping mean,
sum or maximum over each block, with the coordinates averaged over the block the same way.
"""

from __future__ import annotations

import warnings
from collections.abc import Callable
from types import SimpleNamespace
from typing import Any

import numpy as np

from stochastics.domain.watershed import _grid_axis

__all__ = ["DEGREE_KILOMETRES", "REDUCERS", "coarsen", "coarsened_day_reader", "coarsening_factor", "search_window",
           "search_window_grid"]

DEGREE_KILOMETRES = 111.32
"""The kilometres per degree of latitude slam-plugin uses to turn the AORC spacing into a resample factor."""

REDUCERS = ("mean", "sum", "max")
"""The block reducers ``coarsen`` accepts."""


def search_window(latitude: object, longitude: object, bounds: tuple[float, float, float, float],
                  buffer_degrees: float = 1.0) -> tuple[slice, slice] | None:
    """Return the rows and columns of a grid inside a bounding box widened by a buffer (``aorc_to_daily_nc``).

    Parameters
    ----------
    latitude : array_like
        The grid's latitudes.
    longitude : array_like
        The grid's longitudes.
    bounds : tuple of float
        ``(west, south, east, north)`` in degrees, as ``Watershed.bounds`` gives it.
    buffer_degrees : float, default 1.0
        The widening on every side, in degrees.

    Returns
    -------
    tuple of slice or None
        ``(rows, columns)`` from the first to the last coordinate inside the widened box (inclusive), or
        None when the box misses the grid (the action skips such a year).

    Raises
    ------
    ValueError
        If an axis is invalid or the buffer is negative or not finite.
    """
    lat = _grid_axis(latitude, "latitude")
    lon = _grid_axis(longitude, "longitude")
    buffer = float(buffer_degrees)
    if not np.isfinite(buffer) or buffer < 0:
        raise ValueError(f"buffer_degrees must be finite and not negative; got {buffer_degrees!r}.")
    west, south, east, north = (float(value) for value in bounds)
    west, south, east, north = west - buffer, south - buffer, east + buffer, north + buffer
    rows = np.where((lat >= south) & (lat <= north))[0]
    columns = np.where((lon >= west) & (lon <= east))[0]
    if rows.size == 0 or columns.size == 0:
        return None
    return slice(int(rows.min()), int(rows.max()) + 1), slice(int(columns.min()), int(columns.max()) + 1)


def search_window_grid(latitude: object, longitude: object, bounds: tuple[float, float, float, float],
                       buffer_degrees: float = 1.0) -> Any:
    """Return the search window of an AORC store as the ``GeometryGrid`` the archive readers take.

    The window is ``search_window``'s; the resolutions are those of the window's own coordinates, the span over
    the steps (``(last - first) / (n - 1)``), as rioxarray (and SLAM's xarray) compute them.

    Parameters
    ----------
    latitude : array_like
        The store's latitudes.
    longitude : array_like
        The store's longitudes.
    bounds : tuple of float
        ``(west, south, east, north)`` in degrees.
    buffer_degrees : float, default 1.0
        The widening on every side, in degrees.

    Returns
    -------
    stochastics.gridded.scan_geometry.GeometryGrid or None
        The window's grid, or None when the widened box misses the store's grid.

    Raises
    ------
    ValueError
        If an argument is invalid, or the window holds fewer than two rows or columns.
    """
    from stochastics.gridded.scan_geometry import GeometryGrid

    window = search_window(latitude, longitude, bounds, buffer_degrees)
    if window is None:
        return None
    rows, columns = window
    lat, lon = np.asarray(latitude)[rows], np.asarray(longitude)[columns]
    if lat.size < 2 or lon.size < 2:
        raise ValueError("The search window holds fewer than two rows or columns.")
    return GeometryGrid(rows.start, columns.start, int(lat.size), int(lon.size), float(lat[0]), float(lon[0]),
                        float((lon[-1] - lon[0]) / (lon.size - 1)), float((lat[-1] - lat[0]) / (lat.size - 1)))


def coarsening_factor(latitude: object, target_kilometres: float | None) -> int:
    """Return slam-plugin's integer resample factor for a target resolution in km.

    The native spacing is the mean absolute latitude step in degrees times ``DEGREE_KILOMETRES``; the
    factor is ``round(target / native)``, at least 1. No target (None or 0) gives 1.

    Parameters
    ----------
    latitude : array_like
        The clipped grid's latitudes.
    target_kilometres : float or None
        The target resolution, for example 4 or 16.

    Returns
    -------
    int
        The factor.

    Raises
    ------
    ValueError
        If the axis is invalid or the target is negative or not finite.
    """
    lat = _grid_axis(latitude, "latitude")
    if not target_kilometres:
        return 1
    target = float(target_kilometres)
    if not np.isfinite(target) or target < 0:
        raise ValueError(f"target_kilometres must be finite and positive; got {target_kilometres!r}.")
    native = float(np.abs(np.diff(lat)).mean()) * DEGREE_KILOMETRES
    return max(1, int(round(target / native)))


def _block_reduce(values: np.ndarray, factor: int, reducer: str, axes: tuple[int, ...]) -> np.ndarray:
    """Apply the NaN-skipping reducer over the block axes of a reshaped array."""
    function = {"mean": np.nanmean, "sum": np.nansum, "max": np.nanmax}[reducer]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return function(values, axis=axes)


def coarsen(values: object, latitude: object, longitude: object, factor: int,
            reducer: str = "mean") -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Coarsen a record by an integer factor, trimming the trailing rows and columns (``aorc_to_daily_nc``).

    Each block of ``factor`` by ``factor`` cells becomes one cell: the NaN-skipping mean (default; the
    areal-average depth), sum or maximum of its values (an all-NaN block gives NaN for the mean and the
    maximum and 0 for the sum, as xarray gives). The coordinates are the NaN-skipping means of each
    block's coordinates. Rows and columns past the last whole block are dropped.

    Parameters
    ----------
    values : array_like
        The record ``(stamps, rows, columns)``.
    latitude : array_like
        Its latitudes.
    longitude : array_like
        Its longitudes.
    factor : int
        The block size, at least 1; 1 returns copies.
    reducer : str, default "mean"
        ``"mean"``, ``"sum"`` or ``"max"``.

    Returns
    -------
    values : numpy.ndarray
        The coarsened record, in the input's dtype.
    latitude : numpy.ndarray
        The block latitudes.
    longitude : numpy.ndarray
        The block longitudes.

    Raises
    ------
    ValueError
        If an argument is invalid or the factor exceeds the grid.
    """
    data = np.asarray(values)
    lat = _grid_axis(latitude, "latitude")
    lon = _grid_axis(longitude, "longitude")
    if data.ndim != 3 or data.shape[1:] != (lat.size, lon.size) or data.dtype.kind != "f":
        raise ValueError(f"values must be a floating-point array of shape (stamps, {lat.size}, {lon.size}).")
    if isinstance(factor, bool) or not isinstance(factor, (int, np.integer)) or factor < 1:
        raise ValueError(f"factor must be a positive integer; got {factor!r}.")
    if reducer not in REDUCERS:
        raise ValueError(f"reducer must be one of {REDUCERS}; got {reducer!r}.")
    if factor == 1:
        return data.copy(), lat.copy(), lon.copy()
    rows, columns = lat.size // factor, lon.size // factor
    if rows == 0 or columns == 0:
        raise ValueError(f"factor {factor} exceeds the {lat.size} by {lon.size} grid.")
    trimmed = data[:, : rows * factor, : columns * factor]
    blocks = trimmed.reshape(data.shape[0], rows, factor, columns, factor)
    coarse = _block_reduce(blocks, factor, reducer, (2, 4)).astype(data.dtype, copy=False)
    coarse_latitude = _block_reduce(lat[: rows * factor].reshape(rows, factor), factor, "mean", (1,))
    coarse_longitude = _block_reduce(lon[: columns * factor].reshape(columns, factor), factor, "mean", (1,))
    return coarse, coarse_latitude, coarse_longitude


def coarsened_day_reader(read_day: Callable[[Any], Any], factor: int, reducer: str = "mean") -> Callable[[Any], Any]:
    """Wrap a daily reader so that each day is coarsened by ``factor`` (the resample of ``aorc_to_daily_nc``).

    Each day's fill value (``fill_value``, -9999.0 by default) is read as missing (NaN) before ``coarsen``, so
    the NaN-skipping block reduction leaves missing cells out; the coarsened day has NaN as its fill value. A
    factor of 1 returns the reader's own day unchanged.

    Parameters
    ----------
    read_day : callable
        Returns, for a day, an object with ``rainrate`` (``(24, rows, columns)``, floating point), ``latitude``,
        ``longitude`` and optionally ``fill_value`` attributes, such as ``stochastics.exports.rainyday.DailyRainfall``.
    factor : int
        The block size, at least 1 (``coarsening_factor``).
    reducer : str, default "mean"
        ``"mean"``, ``"sum"`` or ``"max"``.

    Returns
    -------
    callable
        The reader of ``build_transposition_domains``: for a day, the coarsened day as an object with
        ``rainrate``, ``latitude``, ``longitude`` and ``fill_value`` (NaN) attributes.

    Raises
    ------
    ValueError
        If ``factor`` is not a positive integer or ``reducer`` is unknown.
    """
    if isinstance(factor, bool) or not isinstance(factor, (int, np.integer)) or factor < 1:
        raise ValueError(f"factor must be a positive integer; got {factor!r}.")
    if reducer not in REDUCERS:
        raise ValueError(f"reducer must be one of {REDUCERS}; got {reducer!r}.")

    def read_coarse_day(day: Any) -> Any:
        rainfall = read_day(day)
        if factor == 1:
            return rainfall
        values = np.array(rainfall.rainrate, copy=True)
        values[values == values.dtype.type(getattr(rainfall, "fill_value", -9999.0))] = np.nan
        coarse, latitude, longitude = coarsen(values, rainfall.latitude, rainfall.longitude, factor, reducer)
        return SimpleNamespace(rainrate=coarse, latitude=latitude, longitude=longitude, fill_value=np.nan)

    return read_coarse_day
