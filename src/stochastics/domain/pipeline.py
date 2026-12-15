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

"""A whole SLAM transposition-domain run from daily rainfall to domains, as the slam-plugin actions chain it.

``build_transposition_domains`` runs the four stages the way slam-plugin's ``pp2wap``, ``amc``, ``lmc`` and
``clmpv`` actions run SLAM-SIGSIM's scripts (both MIT licensed; ``stochastics/domain/LICENSES``):

1. **PP2WAP**, one calendar year at a time: the year's days get the in-domain gap fill, then the
   watershed-average precipitation of every anchor is computed.
2. **AMC**, per year: the maximum ``duration_hours`` total of each anchor within the season.
3. **LMC**: years whose maxima are all missing are dropped; only the days the remaining windows span are
   read (the earliest is the grid reference of LMC's watershed mask), they get the in-domain gap fill,
   and the spatial L-moments and the home placement's annual-maximum storms are computed.
4. **CLMPV**: the first day of the record is the grid reference of CLMPV's mask after the in-basin fill;
   the bootstrap of the chosen composite gives the p-values, and the SIM or SIG domains are drawn (or
   none).

The daily records are read one at a time through ``read_day`` and one year is held at once, as the
plugin does. Missing values (NaN, or the RainyDay archive's fill value) are NaN to every stage, as when
the plugin's xarray reads a file. Nothing is written; the result holds every stage's output except the
hourly watershed averages.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from stochastics.domain.domains import (
    SignificanceTest,
    SimilarityDomain,
    significance_domains,
    similarity_domains,
)
from stochastics.domain.similarity import (
    BOOTSTRAP_TRIALS,
    BootstrapLMoments,
    SimilarityPValues,
    bootstrap_l_moments,
    similarity_p_values,
)
from stochastics.domain.stages import (
    AnnualMaxima,
    _compatibility,
    _season_bound,
    _zero_cells,
    SpatialLMoments,
    WatershedAnnualMaxima,
    annual_maxima,
    fill_basin_gaps,
    fill_in_domain_gaps,
    spatial_l_moments,
    watershed_annual_maxima,
    watershed_average_precipitation,
)
from stochastics.domain.watershed import Watershed, WatershedMask, watershed_mask

__all__ = ["DOMAIN_MODES", "TranspositionDomainRun", "build_transposition_domains", "season_days"]

DOMAIN_MODES = ("SIM", "SIG", "none")
"""SLAM's domain modes: similarity growth, significance test, or p-values only."""

_HOUR = np.timedelta64(3600, "s")


@dataclass(frozen=True, eq=False)
class TranspositionDomainRun:
    """The outputs of one SLAM run.

    Parameters
    ----------
    latitude : numpy.ndarray
        The grid's latitudes.
    longitude : numpy.ndarray
        The grid's longitudes.
    placement_masks : dict
        Year to the ``WatershedMask`` PP2WAP placed that year.
    recovered_anchors : dict
        Year to PP2WAP's count of recovered anchors.
    filled_days : dict
        Stage name (``"pp2wap"``, ``"lmc"``, ``"clmpv"``) to the number of days the gap fill changed
        (for CLMPV, the basin cell count when its reference was filled, as the plugin reports it).
    annual_maxima : tuple of AnnualMaxima
        Every year's maxima, ascending.
    dropped_years : tuple of int
        Years LMC dropped because all their maxima were missing.
    moments_mask : WatershedMask
        The mask LMC placed.
    l_moments : SpatialLMoments
        LMC's L-moment fields.
    watershed_maxima : WatershedAnnualMaxima
        LMC's home-placement storms.
    test_mask : WatershedMask
        The mask CLMPV placed.
    composite : str
        The composite CLMPV tested.
    bootstrap : BootstrapLMoments
        CLMPV's bootstrap, with its random stream and the trials it set aside.
    p_values : SimilarityPValues
        CLMPV's p-values.
    watershed_area_square_kilometres : float
        The watershed's EPSG:6933 area.
    similarity : tuple of SimilarityDomain
        The SIM domains (empty unless the mode is SIM).
    significance : SignificanceTest or None
        The SIG test and domains (None unless the mode is SIG).
    compatibility : str, default "corrected"
        The behaviour the run used.
    duration_hours : int, default 24
        The storm duration D.
    mode : str, default "SIM"
        The domain mode.
    zero_cells : str, default "kept-at-anchors"
        The zero-cell rule the run used (``stages.ZERO_CELL_RULES``).
    """

    latitude: np.ndarray
    longitude: np.ndarray
    placement_masks: dict[int, WatershedMask]
    recovered_anchors: dict[int, int]
    filled_days: dict[str, int]
    annual_maxima: tuple[AnnualMaxima, ...]
    dropped_years: tuple[int, ...]
    moments_mask: WatershedMask
    l_moments: SpatialLMoments
    watershed_maxima: WatershedAnnualMaxima
    test_mask: WatershedMask
    composite: str
    bootstrap: BootstrapLMoments
    p_values: SimilarityPValues
    watershed_area_square_kilometres: float
    similarity: tuple[SimilarityDomain, ...]
    significance: SignificanceTest | None
    compatibility: str = "corrected"
    duration_hours: int = 24
    mode: str = "SIM"
    zero_cells: str = "kept-at-anchors"

    @property
    def metadata(self) -> dict[str, Any]:
        """The run's record for the domain file (``domains.write_domain_geojson(..., metadata=run.metadata)``).

        ``compatibility``, ``mode``, ``composite`` and ``duration_hours``; ``bootstrap``, the random stream
        (``{"generator", "master_seed", "stream", "seed"}``); ``bootstrap_trials`` and
        ``excluded_bootstrap_trials``; ``dropped_years``; and ``zero_cells`` when the run used a zero-cell rule
        other than SLAM's ``"kept-at-anchors"`` (absent otherwise, so a default run's record is unchanged).
        """
        metadata = {"compatibility": self.compatibility, "mode": self.mode, "composite": self.composite,
                    "duration_hours": self.duration_hours, "bootstrap": dict(self.bootstrap.metadata),
                    "bootstrap_trials": int(self.bootstrap.values.shape[1]),
                    "excluded_bootstrap_trials": int(self.bootstrap.excluded_trials),
                    "dropped_years": [int(year) for year in self.dropped_years]}
        if self.zero_cells != "kept-at-anchors":
            metadata["zero_cells"] = self.zero_cells
        return metadata


def _month_day(text: object, name: str) -> tuple[int, int]:
    """Return the month and day of a ``MMDD`` text (a day number up to 31 in any month), or raise naming it."""
    if not (isinstance(text, str) and len(text) == 4 and text.isascii() and text.isdigit()):
        raise ValueError(f"{name} {text!r} is not a month and day (MMDD).")
    month, day = int(text[:2]), int(text[2:])
    if not (1 <= month <= 12 and 1 <= day <= 31):
        raise ValueError(f"{name} {text!r} is not a month and day (MMDD).")
    return month, day


def season_days(first_year: int, last_year: int, season_start: str, season_end: str) -> list[np.datetime64]:
    """Return every calendar day of a record: each year's season, ``season_start`` through ``season_end``.

    A SLAM season lies within one calendar year. A day is in the season when its ``(month, day)`` lies between
    the two bounds, so a bound that names no day of a year (``0229`` in a common year, ``0231``) still bounds it.

    Parameters
    ----------
    first_year : int
        The first record year.
    last_year : int
        The last record year, not before ``first_year``.
    season_start : str
        The first day (``MMDD``) of each year's season.
    season_end : str
        The last day (``MMDD``) of each year's season, not before ``season_start``.

    Returns
    -------
    list of numpy.datetime64
        The days as ``datetime64[D]``, in order.

    Raises
    ------
    ValueError
        If a bound is not ``MMDD``, the season or the years are reversed, or the record holds no day of the
        season.
    """
    start, end = _month_day(season_start, "season_start"), _month_day(season_end, "season_end")
    if end < start:
        raise ValueError("season_end precedes season_start; a SLAM season lies within one calendar year.")
    first, last = int(first_year), int(last_year)
    if last < first:
        raise ValueError(f"last_year precedes first_year ({last} < {first}).")
    days: list[np.datetime64] = []
    for year in range(first, last + 1):
        calendar = np.arange(np.datetime64(f"{year:04d}-01-01"), np.datetime64(f"{year + 1:04d}-01-01"))
        months = calendar.astype("datetime64[M]").astype(np.int64) % 12 + 1
        numbers = (calendar - calendar.astype("datetime64[M]")).astype(np.int64) + 1
        keys = months * 100 + numbers
        inside = (keys >= start[0] * 100 + start[1]) & (keys <= end[0] * 100 + end[1])
        days.extend(calendar[inside])
    if not days:
        raise ValueError("The record holds no day of the season.")
    return days


def _day(value: object) -> np.datetime64:
    """Return a calendar day as ``datetime64[D]``."""
    day = np.datetime64(value, "D") if not isinstance(value, np.datetime64) else value.astype("datetime64[D]")
    if np.isnat(day):
        raise ValueError("days must not hold NaT.")
    return day


class _Reader:
    """Read daily records, checking the grid and turning missing values into NaN."""

    def __init__(self, read_day: Callable[[np.datetime64], Any]) -> None:
        self.read_day = read_day
        self.latitude: np.ndarray | None = None
        self.longitude: np.ndarray | None = None

    def __call__(self, day: np.datetime64) -> np.ndarray:
        rainfall = self.read_day(day)
        latitude = np.asarray(rainfall.latitude, dtype=np.float64)
        longitude = np.asarray(rainfall.longitude, dtype=np.float64)
        if self.latitude is None:
            self.latitude, self.longitude = latitude, longitude
        elif not (np.array_equal(latitude, self.latitude) and np.array_equal(longitude, self.longitude)):
            raise ValueError(f"The grid of {day} differs from the grid of the first day.")
        values = np.array(rainfall.rainrate, copy=True)
        if values.ndim != 3 or values.shape[0] != 24 or values.dtype.kind != "f":
            raise ValueError(f"The record of {day} must be a floating-point (24, rows, columns) array.")
        fill = getattr(rainfall, "fill_value", -9999.0)
        values[values == values.dtype.type(fill)] = np.nan
        return values


def _require_consecutive_season_days(days: Sequence[np.datetime64], year: int, season_start: str,
                                     season_end: str) -> None:
    """Refuse a year whose days inside the season are not consecutive (SLAM-compatible runs only).

    SLAM forms its D-hour windows over stamp positions, so a missing day would join hours a day or more
    apart into one window. The corrected mode voids such windows instead (``stages.annual_maxima``).
    """
    first = _season_bound(year, season_start, "season_start").astype("datetime64[D]")
    last = _season_bound(year, season_end, "season_end").astype("datetime64[D]")
    season = [day for day in days if first <= day <= last]
    for before, after in zip(season, season[1:]):
        if after - before != np.timedelta64(1, "D"):
            raise ValueError(f"A SLAM-compatible run needs consecutive days in each season; the record of {year} "
                             f"skips the days between {before} and {after}. Supply the missing days or use the "
                             "corrected mode, which voids the windows across them.")


def _stamps(day: np.datetime64) -> np.ndarray:
    """Return the 24 hourly stamps 00 through 23 of a day as ``datetime64[ns]``."""
    return day.astype("datetime64[ns]") + np.arange(24) * _HOUR


def build_transposition_domains(days: Sequence[object], read_day: Callable[[np.datetime64], Any],
                                watershed: Watershed, *, duration_hours: int = 24, mode: str = "SIM",
                                values: Sequence[float] = (), composite: str = "mean", season_start: str = "0101",
                                season_end: str = "1231", trials: int = BOOTSTRAP_TRIALS,
                                seed: int | None = None, compatibility: str = "corrected",
                                zero_cells: str = "kept-at-anchors") -> TranspositionDomainRun:
    """Run SLAM's four stages on a daily rainfall record and draw the transposition domains.

    Parameters
    ----------
    days : sequence
        The calendar days of the record (anything ``numpy.datetime64`` reads as a day), each once, in
        any order; they are processed in ascending order, as the plugin lists its daily files. A day may be
        missing: the corrected mode voids the D-hour windows that would span it, while a SLAM-compatible run
        refuses a year whose days inside the season are not consecutive.
    read_day : callable
        Called with a ``datetime64[D]`` day; returns an object with ``latitude``, ``longitude`` and
        ``rainrate`` (``(24, rows, columns)``, stamps 00 through 23) attributes, such as
        ``stochastics.exports.rainyday.DailyRainfall`` (whose fill value -9999.0 is read as missing).
    watershed : Watershed
        The watershed.
    duration_hours : int, default 24
        The storm duration D.
    mode : str, default "SIM"
        ``"SIM"``, ``"SIG"`` or ``"none"``.
    values : sequence of float, default ()
        The SIM size multipliers or the SIG significance levels; at least one unless the mode is none.
    composite : str, default "mean"
        The composite CLMPV tests, ``"mean"`` or ``"median"``.
    season_start : str, default "0101"
        The first day (``MMDD``) of each year's season.
    season_end : str, default "1231"
        The last day (``MMDD``) of each year's season.
    trials : int, default 10000
        The bootstrap trials.
    seed : int, optional
        The caller's seed for the bootstrap's ``TranspositionDomain:Bootstrap`` stream (the plugin passes a
        seeds.json seed); required unless SLAM compatible, and refused then (SLAM's seed 42 is fixed).
    compatibility : str, default "corrected"
        ``"corrected"`` fixes SLAM's quirks (``stages.annual_maxima``, ``similarity``,
        ``domains.significance_domains``); ``"slam-compatible"`` reproduces them. The L-moments come from
        RMC.Numerics either way.
    zero_cells : str, default "kept-at-anchors"
        Which zero-precipitation cells enter the L-moments (``stages.ZERO_CELL_RULES``): SLAM's rule by default
        (an anchor's statistics keep zero cells, each bootstrap trial drops them), or ``"kept"`` or
        ``"dropped"`` for both alike. A rule other than the default is recorded in ``metadata``.

    Returns
    -------
    TranspositionDomainRun
        Every stage's output.

    Raises
    ------
    ValueError
        If an argument is invalid (including a missing seed, or a seed given when SLAM compatible), the
        records disagree, a SLAM-compatible record skips a day inside a season, or a stage refuses its
        inputs.
    ImportError
        If rasterio, shapely or pyproj is not installed.
    """
    slam = _compatibility(compatibility)
    _zero_cells(zero_cells)
    if slam:
        if seed is not None:
            raise ValueError("A SLAM-compatible run uses SLAM's fixed bootstrap seed 42; pass no seed.")
    elif seed is None:
        raise ValueError("seed is required: pass the caller's seed (for example from seeds.json).")
    if mode not in DOMAIN_MODES:
        raise ValueError(f"mode must be one of {DOMAIN_MODES}; got {mode!r}.")
    if mode != "none" and not list(values):
        raise ValueError(f"mode {mode} needs at least one value.")
    if composite not in ("mean", "median"):
        raise ValueError(f"composite must be 'mean' or 'median'; got {composite!r}.")
    if isinstance(days, (str, bytes)):
        raise ValueError("days must be a collection of days, not a single string.")
    ordered = sorted(_day(day) for day in days)
    if not ordered:
        raise ValueError("days must hold at least one day.")
    if len(set(ordered)) != len(ordered):
        raise ValueError("days must not repeat a day.")
    reader = _Reader(read_day)

    years = sorted({int(str(day)[:4]) for day in ordered})
    placement_masks: dict[int, WatershedMask] = {}
    recovered: dict[int, int] = {}
    maxima: list[AnnualMaxima] = []
    filled = {"pp2wap": 0, "lmc": 0, "clmpv": 0}
    latitude = longitude = None
    for year in years:
        year_days = [day for day in ordered if int(str(day)[:4]) == year]
        if slam:
            _require_consecutive_season_days(year_days, year, season_start, season_end)
        records, count = fill_in_domain_gaps([reader(day) for day in year_days])
        filled["pp2wap"] += count
        latitude, longitude = reader.latitude, reader.longitude
        record = np.concatenate(records)
        stamps = np.concatenate([_stamps(day) for day in year_days])
        averages = watershed_average_precipitation(record, latitude, longitude, watershed)
        placement_masks[year] = averages.mask
        recovered[year] = averages.recovered_anchors
        maxima.append(annual_maxima(averages.values, stamps, year, duration_hours, season_start=season_start,
                                    season_end=season_end, compatibility=compatibility))
        del record, averages

    kept = [item for item in maxima if not np.all(~np.isfinite(item.depth))]
    dropped = tuple(item.year for item in maxima if np.all(~np.isfinite(item.depth)))
    needed = set()
    for item in kept:
        for start, end in zip(item.window_start.ravel(), item.window_end.ravel()):
            if np.isnat(start) or np.isnat(end):
                continue
            day = start.astype("datetime64[D]")
            while day <= end.astype("datetime64[D]"):
                needed.add(day)
                day = day + np.timedelta64(1, "D")
    staged = [day for day in ordered if day in needed] if needed else list(ordered)
    records, count = fill_in_domain_gaps([reader(day) for day in staged])
    filled["lmc"] = count
    record = np.concatenate(records)
    stamps = np.concatenate([_stamps(day) for day in staged])
    moments_mask = watershed_mask(watershed, latitude, longitude, records[0], crop=True)
    moments = spatial_l_moments(record, stamps, latitude, longitude, kept, moments_mask, zero_cells=zero_cells)
    storms = watershed_annual_maxima(record, stamps, latitude, longitude, kept, moments_mask)
    del record, records

    reference, filled["clmpv"] = fill_basin_gaps(reader(ordered[0]), latitude, longitude, watershed)
    test_mask = watershed_mask(watershed, latitude, longitude, reference, crop=True)
    bootstrap = bootstrap_l_moments(storms, composite, trials=trials, seed=seed, compatibility=compatibility,
                                    zero_cells=zero_cells)
    p_values = similarity_p_values(moments.composite(composite), bootstrap)
    area = watershed.area_square_kilometres
    similarity: tuple[SimilarityDomain, ...] = ()
    significance = None
    if mode == "SIM":
        similarity = similarity_domains(p_values, latitude, longitude, test_mask, area, values)
    elif mode == "SIG":
        significance = significance_domains(p_values, latitude, longitude, test_mask, values,
                                            compatibility=compatibility)
    return TranspositionDomainRun(latitude=latitude, longitude=longitude, placement_masks=placement_masks,
                                  recovered_anchors=recovered, filled_days=filled, annual_maxima=tuple(maxima),
                                  dropped_years=dropped, moments_mask=moments_mask, l_moments=moments,
                                  watershed_maxima=storms, test_mask=test_mask, composite=composite,
                                  bootstrap=bootstrap, p_values=p_values, watershed_area_square_kilometres=area,
                                  similarity=similarity, significance=significance, compatibility=compatibility,
                                  duration_hours=int(duration_hours), mode=mode, zero_cells=zero_cells)
