"""Regional precipitation-frequency screening from GHCN-Daily gauges.

Site data
---------
``annual_maxima_ndays`` reduces one gauge's daily precipitation record (``records.ghcn.read_ghcn_daily``,
the ``prcp`` series) to the annual maxima of its ``n``-day totals, returned as an ``AnnualMaxima``:

1. **Windows.** The ``n``-day total ending on each day of the record, over complete windows only: a
   window holding any missing day (an invalid step, NaN) is void, never summed over the days it has
   and never filled. For ``n = 1`` the window totals are the daily values themselves. For ``n > 1``
   they are the trailing moving sum of RMC.Numerics (``TimeSeries.MovingSum`` with every day
   required), a sequential running sum in record order that adds the entering day and subtracts the
   leaving one.
2. **Year assignment.** Each window belongs to the year of its last day, so a storm that straddles a
   year boundary counts in the later year. A water year starts on 1 October and is named for the
   calendar year in which it ends; a calendar year runs from January to December.
3. **Completeness.** A year's completeness fraction is its number of valid days divided by its number
   of calendar days (365 or 366), so a year the record only partly covers counts its uncovered days as
   missing. A year is used only when the fraction is at least ``min_complete_fraction`` and it holds at
   least one complete window; every other year the record touches is listed in ``skipped_years``.
4. **Maxima.** The annual maximum of a used year is the largest complete window total among the
   windows ending in that year.

GHCN-Daily reports one total per observer day, so durations shorter than a day are refused.

``annual_maxima_peak_months`` is a second rule on a plain day axis (as ``records.ghcn.read_ghcn_csv_precipitation``
returns it): calendar-year maxima of the moving ``n``-day sum, a year counting when it is complete overall and in
the gauge's peak months, the fewest months that hold most of its annual maxima.

Screening
---------
``regional_screening`` pools the sites' annual maxima by Hosking and Wallis (1997), *Regional Frequency
Analysis: An Approach Based on L-Moments*, and returns a ``RegionalScreening``:

1. **Quality control.** Every site needs at least ``MINIMUM_YEARS`` years, one duration and one depth unit.
   A site without finite L-moment ratios (a non-positive mean or no spread) is excluded and listed;
   fewer than ``MINIMUM_SITES`` usable sites are refused.
2. **Regional statistics.** RMC.Numerics ``RegionalData`` gives the record-length-weighted regional
   L-moments and each site's discordancy ``D_i``; ``domain.grow.homogeneity.regional_test`` gives ``H1``, ``H2``,
   ``H3`` and ``Z`` (correlated sites through a Gaussian copula by default, RMC.Numerics
   ``RegionalHomogeneityTest`` for independent sites). A discordant site (``D_i`` above the Table 3.1
   critical value) is flagged, or with ``discordant="drop"`` removed once and the region retested.
3. **Distribution and growth curve.** The candidate with the smallest ``|Z|`` among those with
   ``|Z| <= 1.64`` (unless the caller names one); its growth curve is RMC.Numerics ``RegionalGrowthCurve``.
4. **Areal index.** ``areal_index``: the inverse-distance (power 2) weighted site means at each sampling
   cell of the watershed (``frequency.areal.sampling_cells``), averaged with the cells' area weights; an
   ``ArealReductionFactor`` multiplies it only when given. With an ``IndexCovariate`` (a covariate at each site
   and each cell, such as the log of PRISM mean annual precipitation), ``covariate_index`` instead fits
   ``ln m = a + b x`` to the site means, weighted by record length, spreads the residuals over the cells by
   the same inverse distance and averages ``exp(a + b x_cell + residual)`` with the cells' area weights.
   ``RegionalScreening.at`` re-indexes a screening on another area: the same sites, growth curve and bootstrap
   realizations, the index taken over the new cells.
5. **Uncertainty.** A parametric bootstrap of the regional analysis, emitted as a ``ParameterEnsemble`` of
   the watershed distribution (index times growth curve) and summarized by ``FrequencyCurve``.

A heterogeneous region, a discordant site, a caller distribution that fails the ``Z`` test or no
acceptable distribution never refuses the screening: each is a flag on the result.
"""

from __future__ import annotations

import hashlib
import json
import math
import numbers
import operator
import uuid
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from stochastics.frequency.areal import SamplingCells, sampling_cells
from stochastics.frequency.arf_table import ArealReductionFactor
from stochastics.frequency.curve import FrequencyCurve
from stochastics.frequency.ensemble import ParameterEnsemble
from stochastics.frequency.enums import DepthBasis, FrequencyVariable, UnitSystem
from stochastics.random import MersenneTwister, _seed_without_zero, _zero_uniform, derive_seed
from stochastics.records.ghcn import StationTable
from stochastics.records.series import RecordSeries, datetime64_to_ticks, water_years
from stochastics.domain.grow import homogeneity
from stochastics.domain.grow.homogeneity import RegionalTest

__all__ = [
    "ACCEPTANCE_Z",
    "BOOTSTRAP_PARENTS",
    "BOOTSTRAP_STREAM",
    "CANDIDATES",
    "CONTRACT",
    "CONTRACT_VERSION",
    "MINIMUM_SITES",
    "MINIMUM_YEARS",
    "AnnualMaxima",
    "IndexCovariate",
    "RegionalScreening",
    "annual_maxima_ndays",
    "annual_maxima_peak_months",
    "areal_index",
    "covariate_index",
    "regional_screening",
]

CONTRACT = "stochastics.frequency.regional-screening"
"""The contract identifier of ``RegionalScreening.to_dict``."""

CONTRACT_VERSION = "1.1"
"""The contract version of ``RegionalScreening.to_dict``; 1.1 adds the index's covariate terms (``index.covariate``)."""

BOOTSTRAP_STREAM = "RegionalScreening.Bootstrap"
"""The registered stream (``stochastics.streams``) every bootstrap draw comes from."""

CANDIDATES = ("GLO", "GEV", "GNO", "PE3", "GPA")
"""The candidate distributions, Hosking's abbreviations; each maps to a ``FrequencyCurve`` family."""

ACCEPTANCE_Z = 1.64
"""The largest acceptable ``|Z|`` (the 10% level)."""

BOOTSTRAP_PARENTS = ("kappa", "growth")
"""What the bootstrap may draw from: the test's kappa parent, or the fitted growth curve."""

MINIMUM_SITES = 5
"""The fewest usable sites a screening accepts."""

MINIMUM_YEARS = 10
"""The fewest years a site may hold."""

_DAY_HOURS = 24.0
_SERIES = "prcp"
_YEAR_START_MONTHS = {"water": 10, "calendar": 1}


# ---------------------------------------------------------------------------------------------------------------------
# Site data: n-day annual maxima of one gauge
# ---------------------------------------------------------------------------------------------------------------------


def _frozen(array: np.ndarray) -> np.ndarray:
    """Return a read-only copy."""
    copy = np.array(array, copy=True)
    copy.setflags(write=False)
    return copy


@dataclass(frozen=True)
class AnnualMaxima:
    """The annual maxima of one gauge's ``n``-day precipitation totals.

    Parameters
    ----------
    site : str
        The gauge identity: the GHCN-Daily station identifier when the record names one, else the
        record identity.
    years : numpy.ndarray
        The used years, ascending, read-only ``int64`` (water years are named for the calendar year in
        which they end).
    values : numpy.ndarray
        The annual maximum ``n``-day total of each used year, read-only ``float64``, in the record's
        depth unit.
    skipped_years : numpy.ndarray
        The years the record touches that failed the completeness rule or held no complete window,
        ascending, read-only ``int64``.
    days : int
        The window length ``n`` in days.
    units : str
        The depth unit of ``values``, the record's ``prcp`` unit (``"mm"`` or ``"in"`` from ``read_ghcn_daily``).
    """

    site: str
    years: np.ndarray
    values: np.ndarray
    skipped_years: np.ndarray
    days: int
    units: str


def _window_days(days: object) -> int:
    """Return ``days`` as a whole number of days, refusing sub-daily and fractional durations."""
    if isinstance(days, bool) or not isinstance(days, numbers.Real):
        raise TypeError(f"days must be a whole number of days; got {type(days).__name__}.")
    value = float(days)
    if not math.isfinite(value) or value <= 0.0:
        raise ValueError(f"days must be a whole number of days, 1 or more; got {days!r}.")
    if value < 1.0:
        raise ValueError(f"days must be 1 or more: GHCN-Daily records one total per day and cannot give sub-daily "
                         f"durations; got {days!r}.")
    if not value.is_integer():
        raise ValueError(f"days must be a whole number of days; got {days!r}.")
    return int(value)


def _year_lengths(labels: np.ndarray, start_month: int) -> np.ndarray:
    """Return the number of calendar days in each named year that starts on the first of ``start_month``."""
    first_calendar_year = labels - (1 if start_month > 1 else 0)
    starts = np.array([np.datetime64(f"{year:04d}-{start_month:02d}-01", "D") for year in first_calendar_year])
    ends = np.array([np.datetime64(f"{year + 1:04d}-{start_month:02d}-01", "D") for year in first_calendar_year])
    return (ends - starts).astype(np.int64)


def _window_totals(record: RecordSeries, days: int) -> np.ndarray:
    """Return the complete ``days``-day totals ending at steps ``days - 1`` onwards (NaN where a day is missing)."""
    if days == 1:
        return np.asarray(record[_SERIES], dtype=np.float64)
    from pynumerics.timeseries import TimeSeries  # noqa: PLC0415  (starts the .NET runtime on first use)

    depths = TimeSeries(record[_SERIES], interval="OneDay", dates=record.dates)
    totals = depths.moving_sum(days)
    window_ends = np.arange(days - 1, record.length, dtype=np.int64)
    if not np.array_equal(totals.ticks, datetime64_to_ticks(record.dates[window_ends])):
        raise RuntimeError("The moving sum's dates do not match the record's window ends.")
    return np.asarray(totals.values, dtype=np.float64)


def annual_maxima_ndays(series: RecordSeries, *, days: int, year: str = "water",
                        min_complete_fraction: float = 0.9) -> AnnualMaxima:
    """Return the annual maxima of a daily gauge's ``n``-day precipitation totals.

    Parameters
    ----------
    series : RecordSeries
        A daily record (``step_hours`` 24) holding the ``prcp`` series, as ``read_ghcn_daily`` returns;
        missing days are invalid steps.
    days : int
        The window length ``n``, a whole number of days from 1 to one less than the record length.
    year : {"water", "calendar"}, default "water"
        The annual block: water years (1 October to 30 September, named for the calendar year in which
        they end) or calendar years.
    min_complete_fraction : float, default 0.9
        The smallest share of valid days a year needs to be used, in (0, 1].

    Returns
    -------
    AnnualMaxima
        The used years, their maxima, the skipped years and ``days``.

    Raises
    ------
    TypeError
        If ``series`` is not a ``RecordSeries``, or ``days`` or ``min_complete_fraction`` is not a number.
    ValueError
        If ``days`` is sub-daily, fractional or out of range, the record is not daily or lacks ``prcp``,
        ``year`` is unknown or ``min_complete_fraction`` lies outside (0, 1].

    Notes
    -----
    The steps are the module's: complete windows only (the Numerics moving sum for ``n > 1``), each
    window in the year of its last day, the completeness fraction over the year's calendar days, and the
    largest complete window of each used year.
    """
    if not isinstance(series, RecordSeries):
        raise TypeError(f"series must be a RecordSeries; got {type(series).__name__}.")
    window = _window_days(days)
    if year not in _YEAR_START_MONTHS:
        raise ValueError(f"year must be one of {sorted(_YEAR_START_MONTHS)}; got {year!r}.")
    if isinstance(min_complete_fraction, bool) or not isinstance(min_complete_fraction, numbers.Real):
        raise TypeError(f"min_complete_fraction must be a number in (0, 1]; got {type(min_complete_fraction).__name__}.")
    if not 0.0 < float(min_complete_fraction) <= 1.0:
        raise ValueError(f"min_complete_fraction must lie in (0, 1]; got {min_complete_fraction!r}.")
    fraction = float(min_complete_fraction)
    if series.step_hours != _DAY_HOURS:
        raise ValueError(f"series must have a daily step (step_hours 24); got {series.step_hours}.")
    if _SERIES not in series.names or series.values[_SERIES].ndim != 1:
        raise ValueError(f"series must hold the one-dimensional {_SERIES!r} series; it holds {list(series.names)}.")
    if window >= series.length:
        raise ValueError(f"days must be less than the record length {series.length}; got {window}.")

    start_month = _YEAR_START_MONTHS[year]
    day_years = water_years(series.dates, start_month=start_month)
    labels = np.unique(day_years)
    offsets = labels - labels[0]
    valid_days = np.bincount(day_years[series.valid[_SERIES]] - labels[0], minlength=int(offsets[-1]) + 1)[offsets]
    complete = valid_days >= fraction * _year_lengths(labels, start_month)

    totals = _window_totals(series, window)
    window_years = day_years[window - 1:]
    used_years, maxima, skipped = [], [], []
    for label, is_complete in zip(labels, complete, strict=True):
        in_year = totals[window_years == label]
        finite = in_year[~np.isnan(in_year)]
        if is_complete and finite.size:
            used_years.append(int(label))
            maxima.append(float(np.max(finite)))
        else:
            skipped.append(int(label))
    site = series.sources.get("station") or series.record_id
    return AnnualMaxima(site=site, years=_frozen(np.asarray(used_years, dtype=np.int64)),
                        values=_frozen(np.asarray(maxima, dtype=np.float64)),
                        skipped_years=_frozen(np.asarray(skipped, dtype=np.int64)), days=window,
                        units=str(series.units[_SERIES]))


def annual_maxima_peak_months(depths: Any, days: Any, *, window: int = 3, complete_share: float = 0.85,
                              peak_share: float = 0.8, good_year_days: int = 330,
                              min_peak_years: int = 5) -> np.ndarray:
    """Return a gauge's calendar-year maxima of its moving ``window``-day sums, with a peak-season completeness rule.

    A second completeness rule beside ``annual_maxima_ndays``'s, for gauges whose gaps concentrate outside the
    season of their floods:

    1. **Sums.** The sum of the ``window`` days ending on each day, added newest day first (for three days
       ``d[t] + d[t-1] + d[t-2]``); a sum touching a missing day is missing.
    2. **Peak months.** Every calendar year with at least ``good_year_days`` present days and a sum votes
       for the month of its largest sum (the first of equal maxima). The peak months are the fewest months,
       taken in order of their votes (ties by month number), that hold ``peak_share`` of the votes. Fewer
       than ``min_peak_years`` votes cannot name them, and every year is then missing.
    3. **Maxima.** A calendar year counts when at least ``complete_share`` of its days on the axis, and of its
       days in the peak months, are present and it has a sum; its maximum is the largest sum ending in it.

    Parameters
    ----------
    depths : array_like
        The daily depths on ``days``; NaN where missing.
    days : array_like
        Consecutive days (``datetime64[D]``), one per depth.
    window : int, default 3
        The sum's length in days.
    complete_share : float, default 0.85
        The share of present days a year needs, overall and in the peak months.
    peak_share : float, default 0.8
        The share of the votes the peak months hold.
    good_year_days : int, default 330
        The present days a year needs to vote.
    min_peak_years : int, default 5
        The fewest votes that name the peak months.

    Returns
    -------
    numpy.ndarray
        One value per calendar year from the year of the first day to the year of the last, NaN for a year
        that does not count.

    Raises
    ------
    ValueError
        If ``depths`` and ``days`` differ in shape or are empty, or ``window`` is below one.

    Examples
    --------
    >>> days = np.arange(np.datetime64("2001-01-01"), np.datetime64("2007-01-01"))
    >>> annual_maxima_peak_months(np.ones(days.size), days).tolist()
    [3.0, 3.0, 3.0, 3.0, 3.0, 3.0]
    """
    values = np.asarray(depths, dtype=np.float64)
    axis = np.asarray(days, dtype="datetime64[D]")
    if values.ndim != 1 or values.shape != axis.shape or values.size == 0:
        raise ValueError("depths and days must be one-dimensional, non-empty and of one length.")
    if np.any(np.isnat(axis)) or np.any(np.diff(axis) != np.timedelta64(1, "D")):
        raise ValueError("days must be consecutive dates. Represent gaps with NaN depths.")
    if isinstance(window, bool) or not isinstance(window, numbers.Integral) or window < 1:
        raise ValueError(f"window must be a whole number of days, 1 or more; got {window!r}.")
    width = int(window)
    sums = np.full(values.size, np.nan)
    if values.size >= width:
        total = values[width - 1:]
        for lag in range(1, width):
            total = total + values[width - 1 - lag:values.size - lag]
        sums[width - 1:] = total
    calendar = axis.astype("datetime64[Y]").astype(int) + 1970
    months = axis.astype("datetime64[M]").astype(int) % 12 + 1
    years = np.arange(int(calendar[0]), int(calendar[-1]) + 1)
    edges = np.searchsorted(calendar, np.r_[years, years[-1] + 1])
    slices = [slice(int(a), int(b)) for a, b in zip(edges[:-1], edges[1:], strict=True)]
    present = np.isfinite(values)
    counts = np.zeros(13)
    for part in slices:
        if present[part].sum() >= good_year_days and np.isfinite(sums[part]).any():
            counts[months[part][int(np.nanargmax(sums[part]))]] += 1
    out = np.full(years.size, np.nan)
    if counts.sum() < min_peak_years:
        return out
    ranked = np.argsort(-counts, kind="stable")
    held = int(np.searchsorted(np.cumsum(counts[ranked]) / counts.sum(), peak_share)) + 1
    peak = ranked[:held]
    for k, part in enumerate(slices):
        season = np.isin(months[part], peak)
        if (present[part].mean() >= complete_share and present[part][season].mean() >= complete_share
                and np.isfinite(sums[part]).any()):
            out[k] = float(np.nanmax(sums[part]))
    return out


# ---------------------------------------------------------------------------------------------------------------------
# Screening: regional statistics, the areal index and the bootstrap uncertainty
# ---------------------------------------------------------------------------------------------------------------------

_UNIT_SYSTEMS = {"mm": UnitSystem.METRIC, "in": UnitSystem.US_CUSTOMARY}
"""The depth units a screening accepts and the curve unit system each gives."""

_DISCORDANT_MODES = ("flag", "drop")
_SEED_LIMIT = 2**31 - 1
"""The exclusive upper bound of the realization seeds (``int.MaxValue``)."""


def _jsonable(value: Any) -> Any:
    """Return ``value`` as JSON-ready data with every non-finite float written as None."""
    if isinstance(value, Mapping):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, np.ndarray):
        return _jsonable(value.tolist())
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, numbers.Integral):
        return int(value)
    if isinstance(value, numbers.Real):
        number = float(value)
        return number if math.isfinite(number) else None
    return value


def _cells(watershed: Any, cell_size_degrees: float) -> SamplingCells:
    """Return the watershed's sampling cells: given, or planned by ``frequency.areal.sampling_cells``."""
    if isinstance(watershed, SamplingCells):
        return watershed
    if watershed is None:
        raise TypeError("watershed must be a boundary (a GeoJSON path or longitude/latitude rings) or SamplingCells.")
    return sampling_cells(watershed, cell_size_degrees=cell_size_degrees)


def _site_weights(longitude: np.ndarray, latitude: np.ndarray, cells: SamplingCells) -> np.ndarray:
    """Return each site's share of the areal index: the cells' area weights times their normalized IDW weights.

    The distances are WGS84 geodesics (pyproj ``Geod``). A cell centre on a site takes that site (shared equally
    among coincident sites); otherwise each site weighs ``1 / d**2`` at the cell. Each cell's weights are normalized
    by a sequential sum in site order and accumulated into the site shares in cell order.
    """
    from pyproj import Geod  # noqa: PLC0415  (the frequency extra)

    cell_lat = np.asarray(cells.latitudes, dtype=np.float64)
    cell_lon = np.asarray(cells.longitudes, dtype=np.float64)
    area = np.asarray(cells.weights, dtype=np.float64)
    sites = longitude.size
    _, _, distance = Geod(ellps="WGS84").inv(np.repeat(cell_lon, sites), np.repeat(cell_lat, sites),
                                             np.tile(longitude, cell_lon.size), np.tile(latitude, cell_lon.size))
    distance = np.asarray(distance, dtype=np.float64).reshape(cell_lon.size, sites)
    shares = [0.0] * sites
    for cell in range(cell_lon.size):
        row = distance[cell]
        coincident = row == 0.0
        idw = coincident.astype(np.float64) if coincident.any() else 1.0 / (row * row)
        total = 0.0
        for value in idw.tolist():
            total += value
        for site in range(sites):
            shares[site] += float(area[cell]) * (float(idw[site]) / total)
    return np.asarray(shares, dtype=np.float64)


def _weighted_index(shares: np.ndarray, means: np.ndarray) -> float:
    """Return ``m_0 + sum_i W_i (m_i - m_0)``, a sequential sum in site order (exactly ``m`` when every mean is ``m``)."""
    reference = float(means[0])
    total = 0.0
    for share, mean in zip(shares.tolist(), means.tolist(), strict=True):
        total += share * (mean - reference)
    return reference + total


@dataclass(frozen=True)
class IndexCovariate:
    """A covariate of the index flood: its value at each site and at each sampling cell of the watershed.

    Parameters
    ----------
    sites : mapping of str to float
        Each site's covariate, by site identity, for example the log of its PRISM mean annual precipitation.
    cells : array_like
        The covariate at each sampling cell, in the order of the screening's ``SamplingCells``.
    """

    sites: Mapping[str, float]
    cells: Any


def _idw_rows(longitude: np.ndarray, latitude: np.ndarray, cells: SamplingCells) -> np.ndarray:
    """Return each cell's normalized inverse-distance (power 2) weights of the sites, ``(cells, sites)``, as ``_site_weights`` weighs them."""
    from pyproj import Geod  # noqa: PLC0415  (the frequency extra)

    cell_lat = np.asarray(cells.latitudes, dtype=np.float64)
    cell_lon = np.asarray(cells.longitudes, dtype=np.float64)
    sites = longitude.size
    _, _, distance = Geod(ellps="WGS84").inv(np.repeat(cell_lon, sites), np.repeat(cell_lat, sites),
                                             np.tile(longitude, cell_lon.size), np.tile(latitude, cell_lon.size))
    distance = np.asarray(distance, dtype=np.float64).reshape(cell_lon.size, sites)
    coincident = distance == 0.0
    with np.errstate(divide="ignore"):
        idw = np.where(coincident.any(axis=1, keepdims=True), coincident.astype(np.float64), 1.0 / (distance * distance))
    return idw / idw.sum(axis=1, keepdims=True)


def _covariate_fit(log_means: np.ndarray, years: np.ndarray, site_covariate: np.ndarray) -> tuple[float, float]:
    """Return ``a`` and ``b`` of ``ln m = a + b x`` by least squares weighted by record length."""
    root = np.sqrt(years.astype(np.float64))
    design = np.column_stack([np.ones_like(site_covariate), site_covariate]) * root[:, None]
    a, b = np.linalg.lstsq(design, log_means * root, rcond=None)[0]
    return float(a), float(b)


def _covariate_value(means: np.ndarray, years: np.ndarray, site_covariate: np.ndarray, cell_covariate: np.ndarray, rows: np.ndarray,
                     area: np.ndarray) -> tuple[float, float, float]:
    """Return the covariate index of site means on prepared cells: the index, ``a`` and ``b``."""
    log_means = np.log(means)
    a, b = _covariate_fit(log_means, years, site_covariate)
    residual = log_means - (a + b * site_covariate)
    return float(np.dot(area, np.exp(a + b * cell_covariate + rows @ residual))), a, b


def _covariate_arrays(means: Any, years: Any, longitude: Any, latitude: Any, cells: SamplingCells, site_covariate: Any,
                      cell_covariate: Any) -> tuple[np.ndarray, ...]:
    """Return the checked arrays of ``covariate_index``."""
    if not isinstance(cells, SamplingCells):
        raise TypeError(f"cells must be SamplingCells; got {type(cells).__name__}.")
    arrays = [np.asarray(v, dtype=np.float64).ravel() for v in (means, years, longitude, latitude, site_covariate)]
    if arrays[0].size == 0 or len({a.size for a in arrays}) != 1:
        raise ValueError(f"means, years, longitude, latitude and the site covariate must be non-empty and equal in length; got {[a.size for a in arrays]}.")
    cell_values = np.asarray(cell_covariate, dtype=np.float64).ravel()
    if cell_values.size != len(cells.weights):
        raise ValueError(f"the cell covariate needs one value per cell: {len(cells.weights)} cells, {cell_values.size} values.")
    for name, array in zip(("means", "years", "longitude", "latitude", "site covariate"), arrays, strict=True):
        if not np.all(np.isfinite(array)):
            raise ValueError(f"{name} must be finite.")
    if not np.all(np.isfinite(cell_values)):
        raise ValueError("the cell covariate must be finite.")
    if np.any(arrays[0] <= 0.0) or np.any(arrays[1] <= 0.0):
        raise ValueError("means and years must be positive.")
    return (*arrays, cell_values)


def covariate_index(means: Any, years: Any, longitude: Any, latitude: Any, cells: SamplingCells, site_covariate: Any,
                    cell_covariate: Any) -> tuple[float, float, float]:
    """Return the areal index flood carried by a covariate, and the fit's ``a`` and ``b``.

    ``ln m = a + b x`` is fitted to the site means by least squares weighted by each site's record length. Each cell takes
    ``exp(a + b x_cell + r_cell)``, ``r_cell`` the sites' residuals weighted by inverse distance (power 2, WGS84 geodesics, a cell
    centre on a site taking that site's residual), and the index is the cells' area-weighted mean. With no residual the index is
    the area-weighted mean of ``exp(a + b x_cell)``; equal site means give that mean whatever the covariate.

    Parameters
    ----------
    means : array_like
        Each site's mean annual maximum, positive.
    years : array_like
        Each site's record length in years, the regression's weights.
    longitude, latitude : array_like
        Each site's position in decimal degrees (WGS84).
    cells : SamplingCells
        The watershed's sampling cells.
    site_covariate : array_like
        The covariate at each site, for example ln(PRISM mean annual precipitation).
    cell_covariate : array_like
        The covariate at each cell, in the cells' order.

    Returns
    -------
    tuple of float
        The index, ``a`` and ``b``.

    Raises
    ------
    TypeError
        If ``cells`` is not ``SamplingCells``.
    ValueError
        If the site arrays differ in length or are empty, the cell covariate has not one value per cell, a value is
        not finite, or a mean or a record length is not positive.
    """
    m, n, lon, lat, x, cell_x = _covariate_arrays(means, years, longitude, latitude, cells, site_covariate, cell_covariate)
    return _covariate_value(m, n, x, cell_x, _idw_rows(lon, lat, cells), np.asarray(cells.weights, dtype=np.float64))


def areal_index(means: Any, longitude: Any, latitude: Any, cells: SamplingCells) -> float:
    """Return the areal index flood: the area-weighted mean over the cells of the IDW (power 2) site means.

    At each sampling cell the site means are weighted by ``1 / d**2``, ``d`` the WGS84 geodesic distance from the
    cell centre to the site (a cell centre on a site takes that site's mean); the cell values are averaged with the
    cells' area weights. The two weightings fold into one share ``W_i`` per site, and the index is
    ``m_0 + sum_i W_i (m_i - m_0)``, so equal site means give exactly that mean.

    Parameters
    ----------
    means : array_like
        Each site's mean annual maximum, finite.
    longitude, latitude : array_like
        Each site's position in decimal degrees (WGS84), one per mean.
    cells : SamplingCells
        The watershed's sampling cells (``frequency.areal.sampling_cells``).

    Returns
    -------
    float
        The areal index.

    Raises
    ------
    TypeError
        If ``cells`` is not ``SamplingCells``.
    ValueError
        If the arrays differ in length, are empty or hold a non-finite value.
    """
    if not isinstance(cells, SamplingCells):
        raise TypeError(f"cells must be SamplingCells; got {type(cells).__name__}.")
    values = np.asarray(means, dtype=np.float64).ravel()
    lon = np.asarray(longitude, dtype=np.float64).ravel()
    lat = np.asarray(latitude, dtype=np.float64).ravel()
    if values.size == 0 or not values.size == lon.size == lat.size:
        raise ValueError(f"means, longitude and latitude must be non-empty and equal in length; got {values.size}, "
                         f"{lon.size} and {lat.size}.")
    for name, array in (("means", values), ("longitude", lon), ("latitude", lat)):
        if not np.all(np.isfinite(array)):
            raise ValueError(f"{name} must be finite.")
    return _weighted_index(_site_weights(lon, lat, cells), values)


@dataclass(frozen=True, eq=False)
class RegionalScreening:
    """A screening-level regional precipitation-frequency analysis of a watershed.

    Parameters
    ----------
    sites : tuple of AnnualMaxima
        The sites of the region analysed, in the caller's order (after quality control and any drop).
    excluded : tuple of str
        The sites left out by quality control (no finite L-moment ratios).
    dropped : tuple of str
        The discordant sites removed by ``discordant="drop"``.
    discordancy : numpy.ndarray
        Each site's ``D_i`` (RMC.Numerics ``RegionalData.Discordancy``), in ``sites`` order.
    discordancy_critical : float
        The Table 3.1 critical value for the number of sites.
    discordant : tuple of str
        The sites of ``sites`` whose ``D_i`` exceeds ``discordancy_critical``.
    regional_average : tuple of float
        RMC.Numerics ``RegionalData.RegionalAverage``: ``(1, t^R, t3^R, t4^R, t5^R)``.
    test : RegionalTest
        ``H1``, ``H2``, ``H3`` and ``Z`` of every candidate.
    acceptable : tuple of str
        The candidates with ``|Z| <= 1.64``, best first.
    distribution : str
        The chosen distribution's abbreviation.
    family : str
        Its Numerics family name, the ``FrequencyCurve`` parent family.
    growth : tuple of float
        The growth curve parameters (RMC.Numerics ``RegionalGrowthCurve.Parameters``, mean 1).
    point_index : float
        The areal index of the point site means, before any areal reduction.
    areal_reduction_factor : float or None
        The factor applied, or None when no ``areal_reduction`` was given.
    index : float
        The areal index flood: ``point_index`` times the factor when one is given.
    cells : SamplingCells
        The watershed's sampling cells.
    site_weights : numpy.ndarray
        Each site's share of the areal index.
    duration_days : int
        The duration in days.
    units : str
        The depth unit of the sites and the curve.
    curve : FrequencyCurve
        The watershed curve (index times growth curve) carrying the bootstrap ``ParameterEnsemble``.
    realizations : int
        The bootstrap realizations drawn.
    failed_realizations : int
        Those whose regional fit failed and gave no parameter row.
    master_seed : int
        The master seed of the regional test and the bootstrap.
    correlated : bool
        Whether the test and the bootstrap simulated correlated sites.
    flags : tuple of str
        The screening's warnings, for example ``"heterogeneous-H1>2"`` or ``"discordant:<ids>"``.
    index_covariate : IndexCovariate or None
        The covariate the index was carried by, or None for the inverse-distance index.
    index_terms : tuple of float or None
        ``(a, b)`` of the covariate's fit, or None.
    longitude, latitude : numpy.ndarray or None
        The sites' positions, in ``sites`` order.
    bootstrap_means : numpy.ndarray or None
        Each kept realization's simulated site means, ``(rows, sites)``, so ``at`` can re-index them.
    bootstrap_growth : numpy.ndarray or None
        Each kept realization's growth-curve parameters (mean 1), ``(rows, parameters)``.
    bootstrap_parent : str
        The distribution the bootstrap drew from: ``kappa``, the test's simulation parent, or ``growth``, the fitted growth curve.
    """

    sites: tuple[AnnualMaxima, ...]
    excluded: tuple[str, ...]
    dropped: tuple[str, ...]
    discordancy: np.ndarray
    discordancy_critical: float
    discordant: tuple[str, ...]
    regional_average: tuple[float, ...]
    test: RegionalTest
    acceptable: tuple[str, ...]
    distribution: str
    family: str
    growth: tuple[float, ...]
    point_index: float
    areal_reduction_factor: float | None
    index: float
    cells: SamplingCells
    site_weights: np.ndarray
    duration_days: int
    units: str
    curve: FrequencyCurve
    realizations: int
    failed_realizations: int
    master_seed: int
    correlated: bool
    flags: tuple[str, ...]
    index_covariate: IndexCovariate | None = None
    index_terms: tuple[float, float] | None = None
    longitude: np.ndarray | None = None
    latitude: np.ndarray | None = None
    bootstrap_means: np.ndarray | None = None
    bootstrap_growth: np.ndarray | None = None
    bootstrap_parent: str = "kappa"

    def at(self, watershed: Any, *, cell_covariate: Any = None, areal_reduction: ArealReductionFactor | None = None,
           cell_size_degrees: float = 0.05) -> RegionalScreening:
        """Return the screening re-indexed on another area: the same sites, growth curve and bootstrap realizations.

        The regional statistics, the choice and the flags are kept; the index, its curve and each realization's index are taken over
        the new area's cells, so the realizations are common to every area a study re-indexes.

        Parameters
        ----------
        watershed : str, Path, sequence of ring pairs, or SamplingCells
            The area, read as ``regional_screening`` reads its watershed.
        cell_covariate : array_like, optional
            The covariate at each of the area's cells; required when the screening's index has a covariate.
        areal_reduction : ArealReductionFactor, optional
            A point-to-area factor, applied as ``regional_screening`` applies it.
        cell_size_degrees : float, default 0.05
            The sampling grid's cell size when ``watershed`` is a boundary.

        Returns
        -------
        RegionalScreening
            The re-indexed screening.

        Raises
        ------
        ValueError
            If the screening kept no realizations, or its index has a covariate and ``cell_covariate`` is missing or of the wrong length.
        """
        if self.bootstrap_means is None or self.bootstrap_growth is None or self.longitude is None or self.latitude is None:
            raise ValueError("This screening kept no bootstrap realizations to re-index.")
        cells = _cells(watershed, cell_size_degrees)
        covariate = None
        if self.index_covariate is not None:
            if cell_covariate is None:
                raise ValueError("The screening's index has a covariate, so re-indexing needs the new cells' cell_covariate.")
            covariate = IndexCovariate(self.index_covariate.sites, cell_covariate)
        elif cell_covariate is not None:
            raise ValueError("The screening's index has no covariate; pass no cell_covariate.")
        if areal_reduction is not None and not isinstance(areal_reduction, ArealReductionFactor):
            raise TypeError(f"areal_reduction must be an ArealReductionFactor; got {type(areal_reduction).__name__}.")
        factor = None if areal_reduction is None else float(areal_reduction.get_factor(_DAY_HOURS * self.duration_days))
        from pynumerics.errors import net_errors  # noqa: PLC0415

        with net_errors():
            means = np.asarray(_region_data(self.sites).mean, dtype=np.float64)
        return _finish(self.sites, self.excluded, self.dropped, self.discordancy, self.discordancy_critical, self.discordant,
                       self.regional_average, self.test, self.acceptable, self.distribution, self.family, self.growth, means,
                       self.longitude, self.latitude, cells, covariate, factor, self.bootstrap_means, self.bootstrap_growth,
                       self.realizations, self.failed_realizations, self.master_seed, self.correlated, self.flags, self.units,
                       self.bootstrap_parent)

    def growth_factors(self, probabilities: Any) -> np.ndarray:
        """Return the regional growth factors at non-exceedance probabilities.

        Parameters
        ----------
        probabilities : array_like
            Non-exceedance probabilities in [0, 1].

        Returns
        -------
        numpy.ndarray
            RMC.Numerics ``RegionalGrowthCurve.GrowthFactors`` of the chosen distribution fitted to
            ``regional_average``, one per probability.
        """
        from pynumerics.errors import net_errors  # noqa: PLC0415
        from pynumerics.regional import RegionalGrowthCurve  # noqa: PLC0415

        p = np.atleast_1d(np.asarray(probabilities, dtype=np.float64))
        _, l_cv, t3, t4, _ = self.regional_average
        with net_errors():
            curve = RegionalGrowthCurve.from_ratios(self.distribution, l_cv, t3, t4)
            return np.asarray(curve.growth_factors(p), dtype=np.float64)

    def to_dict(self) -> dict[str, Any]:
        """Return the ``stochastics.frequency.regional-screening`` 1.0 record.

        Returns
        -------
        dict
            The sites, the regional statistics, the choice, the index, the bootstrap and the curve's
            ``stochastics.frequency.curve`` record; every non-finite value is written as None.
        """
        test = self.test
        record = {
            "contract": CONTRACT, "version": CONTRACT_VERSION,
            "duration_days": self.duration_days, "units": self.units,
            "sites": [{"site": site.site, "years": int(site.years.size), "first_year": int(site.years[0]),
                       "last_year": int(site.years[-1]), "discordancy": float(d), "weight": float(w)}
                      for site, d, w in zip(self.sites, self.discordancy, self.site_weights, strict=True)],
            "excluded": list(self.excluded), "dropped": list(self.dropped),
            "discordancy_critical": self.discordancy_critical, "discordant": list(self.discordant),
            "regional_average": list(self.regional_average),
            "test": {"h1": test.h1, "h2": test.h2, "h3": test.h3, "v1": test.v1, "v2": test.v2, "v3": test.v3,
                     "z": dict(test.z), "regional": list(test.regional), "kappa": list(test.kappa),
                     "fallback": test.fallback, "simulations": test.simulations, "correlated": test.correlated},
            "acceptable": list(self.acceptable), "distribution": self.distribution, "family": self.family,
            "growth": list(self.growth),
            "index": {"value": self.index, "point": self.point_index,
                      "areal_reduction_factor": self.areal_reduction_factor, "cells": len(self.cells.weights),
                      "cell_weight_fingerprint": self.cells.weight_fingerprint,
                      "covariate": None if self.index_terms is None else {"a": self.index_terms[0], "b": self.index_terms[1]}},
            "bootstrap": {"stream": BOOTSTRAP_STREAM, "master_seed": self.master_seed,
                          "realizations": self.realizations, "failed": self.failed_realizations,
                          "correlated": self.correlated, "parent": self.bootstrap_parent},
            "flags": list(self.flags),
            "curve": self.curve.to_dict(),
        }
        return _jsonable(record)


def _check_sites(sites: Any, duration_days: int) -> tuple[list[AnnualMaxima], str]:
    """Return the sites as a list and their common unit, refusing mixed or short sites."""
    if isinstance(sites, (str, bytes)) or not isinstance(sites, Sequence):
        raise TypeError("sites must be a sequence of AnnualMaxima.")
    items = list(sites)
    for item in items:
        if not isinstance(item, AnnualMaxima):
            raise TypeError(f"sites must hold AnnualMaxima; got {type(item).__name__}.")
    names = [item.site for item in items]
    duplicates = sorted({name for name in names if names.count(name) > 1})
    if duplicates:
        raise ValueError(f"sites must have distinct identities; repeated: {duplicates}.")
    mismatched = [item.site for item in items if item.days != duration_days]
    if mismatched:
        raise ValueError(f"duration_days is {duration_days} but these sites hold other durations: {mismatched}.")
    units = sorted({item.units for item in items})
    if len(units) > 1:
        raise ValueError(f"sites must share one depth units; got {units}.")
    if units and units[0] not in _UNIT_SYSTEMS:
        raise ValueError(f"site units must be one of {sorted(_UNIT_SYSTEMS)}; got {units[0]!r}.")
    short = [item.site for item in items if int(np.count_nonzero(np.isfinite(item.values))) < MINIMUM_YEARS]
    if short:
        raise ValueError(f"every site needs at least {MINIMUM_YEARS} years; fewer at {short}.")
    return items, units[0] if units else ""


def _positions(items: Sequence[AnnualMaxima], locations: Any) -> tuple[np.ndarray, np.ndarray]:
    """Return each site's longitude and latitude from a ``StationTable`` or a mapping of ``(lon, lat)``."""
    if isinstance(locations, StationTable):
        table = {name: (float(lon), float(lat))
                 for name, lon, lat in zip(locations.ids, locations.longitude, locations.latitude, strict=True)}
    elif isinstance(locations, Mapping):
        table = {str(name): (float(pair[0]), float(pair[1])) for name, pair in locations.items()}
    else:
        raise TypeError("locations must be a StationTable or a mapping of site to (longitude, latitude).")
    missing = [item.site for item in items if item.site not in table]
    if missing:
        raise ValueError(f"locations has no position for the sites {missing}.")
    lon = np.array([table[item.site][0] for item in items], dtype=np.float64)
    lat = np.array([table[item.site][1] for item in items], dtype=np.float64)
    if not (np.all(np.isfinite(lon)) and np.all(np.isfinite(lat)) and np.all(np.abs(lon) <= 180.0)
            and np.all(np.abs(lat) <= 90.0)):
        raise ValueError("locations must give finite longitudes in [-180, 180] and latitudes in [-90, 90] degrees.")
    return lon, lat


def _matrix(items: Sequence[AnnualMaxima]) -> np.ndarray:
    """Return the sites' maxima as ``(sites, years)`` over the union of their years, NaN where a year is absent."""
    years = np.unique(np.concatenate([item.years for item in items]))
    out = np.full((len(items), years.size), np.nan)
    for row, item in enumerate(items):
        out[row, np.searchsorted(years, item.years)] = item.values
    return out


def _region_data(items: Sequence[AnnualMaxima]) -> Any:
    """Return the sites as RMC.Numerics ``RegionalData.FromSamples``."""
    from pynumerics.errors import net_errors  # noqa: PLC0415
    from pynumerics.regional import RegionalData  # noqa: PLC0415

    with net_errors():
        return RegionalData.from_samples([np.asarray(item.values, dtype=np.float64) for item in items],
                                         [item.site for item in items])


def _discordant(items: Sequence[AnnualMaxima], discordancy: np.ndarray, critical: float) -> tuple[str, ...]:
    """Return the sites whose ``D_i`` exceeds the critical value."""
    return tuple(item.site for item, d in zip(items, discordancy, strict=True) if d > critical)


def _realization_seed(seed: int, outputs: int) -> int:
    """Return a bootstrap realization's seed, or its first successor whose ``outputs`` uniforms hold no exact zero.

    RMC.Numerics reads a uniform of exactly zero as a standard normal of -38.47, which a correlated draw spreads over
    the sites of its year. The successor of ``seed`` is ``derive_seed(seed, f"{BOOTSTRAP_STREAM}/again")``.
    """
    return _seed_without_zero(seed, BOOTSTRAP_STREAM, lambda s: _zero_uniform(s, outputs))


def _bootstrap(region: np.ndarray, means: np.ndarray, test: RegionalTest, distribution: str,
               realizations: int, master_seed: int, parent_kind: str = "kappa", family: str = "",
               growth: tuple[float, ...] = (), record: str = "calendar") -> tuple[np.ndarray, np.ndarray, int]:
    """Return each fitted realization's simulated site means and growth parameters, and the count whose fit failed."""
    from pynumerics.distributions import standard_cdf  # noqa: PLC0415
    from pynumerics.errors import net_errors  # noqa: PLC0415
    from pynumerics.multivariate import MultivariateNormal  # noqa: PLC0415
    from pynumerics.regional import RegionalData, RegionalGrowthCurve  # noqa: PLC0415

    sites, years = region.shape
    present = np.isfinite(region)
    if record == "trimmed":  # simulate the longest record's years; each site keeps the last of them, as many as it holds
        counts = present.sum(axis=1)
        years = int(counts.max())
        present = np.arange(years)[None, :] >= (years - counts)[:, None]
    if parent_kind == "growth":
        from pynumerics.distributions import create_distribution  # noqa: PLC0415

        with net_errors():
            parent = create_distribution(family, list(growth))
    else:
        parent = test.simulation_parent()
    correlation = test.correlation if test.correlation is not None else np.eye(sites)
    seeds = MersenneTwister(derive_seed(master_seed, BOOTSTRAP_STREAM)).next_integers(1, _SEED_LIMIT, realizations)
    kept_means: list[np.ndarray] = []
    kept_growth: list[np.ndarray] = []
    failed = 0
    with net_errors():
        sampler = MultivariateNormal(np.zeros(sites), correlation)
    for seed in seeds.tolist():
        try:
            with net_errors():
                z = sampler.generate_random_values(years, _realization_seed(int(seed), years * sites))
                drawn = np.asarray(parent.inverse_cdf(standard_cdf(z)), dtype=np.float64).T
                samples = [means[site] * drawn[site, present[site]] for site in range(sites)]
                data = RegionalData.from_samples(samples)
                parameters = np.asarray(RegionalGrowthCurve(distribution, data).parameters, dtype=np.float64)
                simulated_means = np.asarray(data.mean, dtype=np.float64)
        except (ValueError, ArithmeticError):  # net_errors: ArgumentException, Overflow / Arithmetic exceptions
            failed += 1
            continue
        kept_means.append(simulated_means)
        kept_growth.append(parameters)
    return (np.asarray(kept_means, dtype=np.float64).reshape(len(kept_means), sites),
            np.asarray(kept_growth, dtype=np.float64).reshape(len(kept_growth), -1), failed)


def _index_function(longitude: np.ndarray, latitude: np.ndarray, cells: SamplingCells, covariate: IndexCovariate | None,
                    sites: Sequence[AnnualMaxima]):
    """Return the site shares (or None) and a function of site means to ``(index, terms)`` over the cells: inverse distance, or the covariate."""
    if covariate is None:
        shares = _site_weights(longitude, latitude, cells)
        return shares, lambda means: (_weighted_index(shares, means), None)
    if not isinstance(covariate, IndexCovariate):
        raise TypeError(f"index_covariate must be an IndexCovariate; got {type(covariate).__name__}.")
    missing = [site.site for site in sites if site.site not in covariate.sites]
    if missing:
        raise ValueError(f"index_covariate has no site value for {missing}.")
    years = np.array([int(np.count_nonzero(np.isfinite(site.values))) for site in sites], dtype=np.float64)
    site_x = np.array([float(covariate.sites[site.site]) for site in sites])
    _, _, lon, lat, x, cell_x = _covariate_arrays(np.ones(len(sites)), years, longitude, latitude, cells, site_x, covariate.cells)
    rows, area = _idw_rows(lon, lat, cells), np.asarray(cells.weights, dtype=np.float64)

    def index(means: np.ndarray) -> tuple[float, tuple[float, float]]:
        value, a, b = _covariate_value(np.asarray(means, dtype=np.float64), years, x, cell_x, rows, area)
        return value, (a, b)

    return area @ rows, index


def _finish(items, excluded, dropped, discordancy, critical, remaining, regional_average, test, acceptable, chosen, family, growth,
            means, longitude, latitude, cells, covariate, factor, boot_means, boot_growth, realization_count, failed, seed, correlated,
            flags, units, parent_kind="kappa") -> RegionalScreening:
    """Return the screening of ``items`` indexed over ``cells``: the index, the bootstrap rows, the curve and the record."""
    from pynumerics.distributions import create_distribution  # noqa: PLC0415
    from pynumerics.errors import net_errors  # noqa: PLC0415

    shares, index_of = _index_function(longitude, latitude, cells, covariate, items)
    point_index, terms = index_of(means)
    scale = 1.0 if factor is None else factor
    index = point_index if factor is None else point_index * factor
    rows, kept, nonfinite = [], [], 0
    for k in range(boot_means.shape[0]):
        value = index_of(boot_means[k])[0] * scale
        parameters = boot_growth[k]
        row = [value * float(parameters[0]), value * float(parameters[1]), *(float(v) for v in parameters[2:])]
        if not all(math.isfinite(v) for v in row):
            nonfinite += 1
            continue
        rows.append(row)
        kept.append(k)
    failed += nonfinite
    flags = tuple(flag for flag in flags if not flag.startswith("bootstrap-failed:"))
    if failed:
        flags += (f"bootstrap-failed:{failed}/{realization_count}",)
    if not rows:
        raise RuntimeError(f"Every one of the {realization_count} bootstrap realizations failed to fit the {chosen} growth curve.")
    rows = np.asarray(rows, dtype=np.float64).reshape(len(rows), -1)
    days = items[0].days

    point = [index * growth[0], index * growth[1], *growth[2:]]
    with net_errors():
        parent_distribution = create_distribution(family, point)
    curve = FrequencyCurve.from_distribution(parent_distribution, FrequencyVariable.PRECIPITATION_DEPTH,
                                             _UNIT_SYSTEMS[units], _DAY_HOURS * days,
                                             DepthBasis.POINT if factor is None else DepthBasis.BASIN_AVERAGE)
    identity = {"sites": [item.site for item in items], "days": days, "seed": seed, "distribution": chosen,
                "realizations": realization_count, "cells": cells.weight_fingerprint,
                "rows": hashlib.sha256(np.ascontiguousarray(rows).tobytes()).hexdigest()}
    if terms is not None:
        identity["covariate"] = list(terms)
    curve.id = str(uuid.uuid5(uuid.NAMESPACE_URL, CONTRACT + "/" + json.dumps(identity, sort_keys=True)))
    curve.name = f"Regional screening, {days}-day"
    curve.description = f"{chosen} growth curve of {len(items)} gauges times the areal index; parametric bootstrap."
    curve.estimate_ensemble(ParameterEnsemble(family, rows, source="regional screening parametric bootstrap"))

    return RegionalScreening(
        sites=tuple(items), excluded=excluded, dropped=dropped, discordancy=_frozen(discordancy),
        discordancy_critical=float(critical), discordant=remaining, regional_average=regional_average, test=test,
        acceptable=acceptable, distribution=chosen, family=family, growth=growth, point_index=point_index,
        areal_reduction_factor=factor, index=index, cells=cells, site_weights=_frozen(shares), duration_days=days,
        units=units, curve=curve, realizations=realization_count, failed_realizations=failed, master_seed=seed,
        correlated=correlated, flags=tuple(flags), index_covariate=covariate, index_terms=terms,
        longitude=_frozen(longitude), latitude=_frozen(latitude), bootstrap_means=_frozen(boot_means[kept]),
        bootstrap_growth=_frozen(boot_growth[kept]), bootstrap_parent=parent_kind)


def _whole(value: Any, name: str, minimum: int) -> int:
    """Return ``value`` as an integer of at least ``minimum``, refusing booleans and non-integers."""
    if isinstance(value, bool):
        raise TypeError(f"{name} must be an integer; got bool.")
    try:
        number = operator.index(value)
    except TypeError:
        raise TypeError(f"{name} must be an integer; got {type(value).__name__}.") from None
    if number < minimum:
        raise ValueError(f"{name} must be at least {minimum}; got {number}.")
    return number


def regional_screening(sites: Sequence[AnnualMaxima], *, watershed: Any, duration_days: int,
                       locations: StationTable | Mapping[str, tuple[float, float]],
                       distribution: str | None = None, discordant: str = "flag", correlated: bool = True,
                       simulations: int = 500, realizations: int = 1000, master_seed: int,
                       areal_reduction: ArealReductionFactor | None = None,
                       cell_size_degrees: float = 0.05,
                       index_covariate: IndexCovariate | None = None,
                       bootstrap_parent: str = "kappa", bootstrap_record: str = "calendar") -> RegionalScreening:
    """Return a screening regional precipitation-frequency curve of a watershed from gauge annual maxima.

    Parameters
    ----------
    sites : sequence of AnnualMaxima
        The gauges' annual maxima (``annual_maxima_ndays``), one duration and one depth unit (``"mm"`` or
        ``"in"``), each with at least ``MINIMUM_YEARS`` years.
    watershed : str, Path, sequence of ring pairs, or SamplingCells
        The watershed boundary in longitude/latitude degrees, read as ``frequency.areal.sampling_cells`` reads
        it, or its sampling cells.
    duration_days : int
        The duration in days; every site must hold it.
    locations : StationTable or mapping of str to (float, float)
        Each site's position: a GHCN-Daily ``StationTable`` or ``{site: (longitude, latitude)}`` in degrees.
    distribution : str, optional
        One of ``CANDIDATES``; None chooses the candidate with the smallest ``|Z|`` among the acceptable ones.
    discordant : {"flag", "drop"}, default "flag"
        Flag the discordant sites, or remove them once and retest the region.
    correlated : bool, default True
        Simulate the sites correlated (a Gaussian copula of ``latent_correlation``) in the test and the bootstrap.
    simulations : int, default 500
        The simulated regions of the heterogeneity and goodness-of-fit test, at least 2.
    realizations : int, default 1000
        The bootstrap realizations, at least 2.
    master_seed : int
        The master seed: the test's simulations and the ``RegionalScreening.Bootstrap`` stream derive from it.
    areal_reduction : ArealReductionFactor, optional
        The point-to-area factor, read at ``24 * duration_days`` hours and applied to the index only when given.
    cell_size_degrees : float, default 0.05
        The sampling grid's cell size when ``watershed`` is a boundary.
    index_covariate : IndexCovariate, optional
        A covariate that carries the index flood (``covariate_index``): a value at every site and at every cell of the
        watershed, in the cells' order, so pass ``watershed`` as its ``SamplingCells``. None keeps the inverse-distance index.
    bootstrap_parent : {"kappa", "growth"}, default "kappa"
        What the bootstrap draws each site from: the test's simulation parent (the kappa fitted to the regional ratios), or the
        fitted growth curve of the chosen distribution, so the realizations centre on the curve itself.
    bootstrap_record : {"calendar", "trimmed"}, default "calendar"
        Which years each simulated site keeps: its own calendar years over the sites' common span, gaps and all, or, ``trimmed``,
        the last ``n_i`` of as many years as the longest record holds, ``n_i`` the site's count, so every record ends together.

    Returns
    -------
    RegionalScreening
        The regional statistics, the choice, the index, the curve with its ensemble and the flags.

    Raises
    ------
    TypeError
        If ``sites`` is not a sequence of ``AnnualMaxima``, an argument has the wrong type, or ``locations`` or
        ``watershed`` is of no accepted form.
    ValueError
        If the sites repeat an identity, differ in duration or units, name an unknown unit, a site has fewer than
        ``MINIMUM_YEARS`` years, fewer than ``MINIMUM_SITES`` sites are usable (before or after a drop), a site has
        no location, ``distribution``, ``discordant``, ``simulations`` or ``realizations`` is out of range, the
        named ``distribution`` cannot be fitted to the regional ratios, or no candidate can.
    RuntimeError
        If every bootstrap realization fails.

    Notes
    -----
    The bootstrap. With ``bootstrap_parent="growth"`` each site is drawn from the fitted growth curve of the chosen distribution;
    by default the parent is the test's simulation parent: the kappa fitted to the regional ``(L-CV, t3,
    t4)``, or the generalized logistic where the kappa fails (``domain.grow.homogeneity``). One Mersenne Twister seeded
    by ``derive_seed(master_seed, "RegionalScreening.Bootstrap")`` gives one seed per realization. Realization ``b``
    draws ``(years, sites)`` normal scores from RMC.Numerics ``MultivariateNormal`` with the sites'
    ``latent_correlation`` (the identity when not ``correlated``), keeps each site's own years, and takes
    ``site mean * parent.InverseCDF(Phi(z))``. It recomputes the regional L-moments (``RegionalData``), the chosen
    distribution's growth curve (``RegionalGrowthCurve``) and the areal index of the simulated site means, and emits
    the row ``(index * xi, index * alpha, shape)`` (``(index * mu, index * sigma, gamma)`` for PE3). A realization
    whose fit fails is counted and left out. The rows form the ``ParameterEnsemble`` fed to
    ``FrequencyCurve.estimate_ensemble``.

    A candidate that cannot be fitted to the regional ratios is left out of ``Z`` and of the choice, with the flag
    ``unfitted-distribution:<D>``; a named ``distribution`` that cannot be fitted is refused.

    Limits of the uncertainty. The bootstrap simulates a homogeneous region, so for a heterogeneous region
    (``H1`` flagged) it understates the uncertainty. The replicates are drawn from the kappa parent (or its GLO
    stand-in), not from the chosen distribution, so the spread mixes sampling error with that distribution's
    misfit to the kappa. The model error of the inverse-distance index and the estimation error of the site
    correlation (held fixed at ``latent_correlation``) are not represented.

    RMC.Numerics does not provide the accuracy simulation of Hosking and Wallis (1997, section 6.3), so this
    bootstrap is computed here. The package never reports an equivalent record length.
    """
    from pynumerics.errors import net_errors  # noqa: PLC0415
    from pynumerics.regional import RegionalGrowthCurve  # noqa: PLC0415

    days = _whole(duration_days, "duration_days", 1)
    if distribution is not None and distribution not in CANDIDATES:
        raise ValueError(f"distribution must be one of {list(CANDIDATES)} (the families a FrequencyCurve carries); "
                         f"got {distribution!r}.")
    if discordant not in _DISCORDANT_MODES:
        raise ValueError(f"discordant must be one of {list(_DISCORDANT_MODES)}; got {discordant!r}.")
    if bootstrap_record not in ("calendar", "trimmed"):
        raise ValueError(f"bootstrap_record must be 'calendar' or 'trimmed'; got {bootstrap_record!r}.")
    if bootstrap_parent not in BOOTSTRAP_PARENTS:
        raise ValueError(f"bootstrap_parent must be one of {list(BOOTSTRAP_PARENTS)}; got {bootstrap_parent!r}.")
    if not isinstance(correlated, bool):
        raise TypeError(f"correlated must be a bool; got {type(correlated).__name__}.")
    simulation_count = _whole(simulations, "simulations", 2)
    realization_count = _whole(realizations, "realizations", 2)
    seed = _whole(master_seed, "master_seed", -(2**63))
    if areal_reduction is not None and not isinstance(areal_reduction, ArealReductionFactor):
        raise TypeError(f"areal_reduction must be an ArealReductionFactor; got {type(areal_reduction).__name__}.")
    items, units = _check_sites(sites, days)
    if len(items) < MINIMUM_SITES:
        raise ValueError(f"A screening needs at least {MINIMUM_SITES} usable sites; got {len(items)}.")
    longitude, latitude = _positions(items, locations)
    cells = _cells(watershed, cell_size_degrees)

    usable = homogeneity.site_ratios(_matrix(items)).usable
    excluded = tuple(item.site for item, ok in zip(items, usable, strict=True) if not ok)
    keep = np.flatnonzero(usable)
    if keep.size < MINIMUM_SITES:
        raise ValueError(f"A screening needs at least {MINIMUM_SITES} usable sites after quality control; got "
                         f"{keep.size} (excluded: {list(excluded)}).")
    items = [items[i] for i in keep]
    longitude, latitude = longitude[keep], latitude[keep]

    dropped: tuple[str, ...] = ()
    data = _region_data(items)
    with net_errors():
        discordancy = np.asarray(data.discordancy(), dtype=np.float64)
    critical = homogeneity.discordancy_critical(len(items))
    if discordant == "drop":
        dropped = _discordant(items, discordancy, critical)
        if dropped:
            mask = np.array([item.site not in dropped for item in items])
            items = [item for item, ok in zip(items, mask, strict=True) if ok]
            longitude, latitude = longitude[mask], latitude[mask]
            if len(items) < MINIMUM_SITES:
                raise ValueError(f"A screening needs at least {MINIMUM_SITES} usable sites; {len(items)} remain after "
                                 f"dropping the discordant sites {list(dropped)}.")
            data = _region_data(items)
            with net_errors():
                discordancy = np.asarray(data.discordancy(), dtype=np.float64)
            critical = homogeneity.discordancy_critical(len(items))
    remaining = _discordant(items, discordancy, critical)

    region = _matrix(items)
    test = homogeneity.regional_test(region, simulations=simulation_count, correlated=correlated, seed=seed,
                                     distributions=CANDIDATES, on_unfitted="drop")
    if distribution is not None and distribution in test.unfitted:
        raise ValueError(f"distribution {distribution!r} cannot be fitted to the regional L-moment ratios "
                         f"{test.regional}; choose another candidate or None.")
    fitted = tuple(name for name in CANDIDATES if name in test.z)
    if not fitted:
        raise ValueError(f"No candidate distribution of {list(CANDIDATES)} can be fitted to the regional L-moment "
                         f"ratios {test.regional}.")
    acceptable = test.acceptable_distributions(ACCEPTANCE_Z)
    flags: list[str] = [f"unfitted-distribution:{name}" for name in test.unfitted]
    if excluded:
        flags.append("excluded:" + ",".join(excluded))
    if dropped:
        flags.append("dropped-discordant:" + ",".join(dropped))
    if remaining:
        flags.append("discordant:" + ",".join(remaining))
    if test.h1 >= 2.0:
        flags.append("heterogeneous-H1>2")
    elif test.h1 >= 1.0:
        flags.append("possibly-heterogeneous-H1>1")
    if test.fallback == "glo":
        flags.append("glo-parent")
    if distribution is not None:
        chosen = distribution
        if chosen not in acceptable:
            flags.append(f"distribution-not-accepted:{chosen}")
    elif acceptable:
        chosen = acceptable[0]
    else:
        chosen = min(fitted, key=lambda name: abs(test.z[name]))
        flags.append(f"no-acceptable-distribution:{chosen}")

    with net_errors():
        regional_average = tuple(float(v) for v in data.regional_average())
        growth_curve = RegionalGrowthCurve(chosen, data)
        family = growth_curve.distribution_type
        growth = tuple(float(v) for v in growth_curve.parameters)
        means = np.asarray(data.mean, dtype=np.float64)
    factor = None if areal_reduction is None else float(areal_reduction.get_factor(_DAY_HOURS * days))
    _index_function(longitude, latitude, cells, index_covariate, items)  # refuse a bad covariate before the bootstrap
    boot_means, boot_growth, failed = _bootstrap(region, means, test, chosen, realization_count, seed, bootstrap_parent, family, growth,
                                                 bootstrap_record)
    return _finish(items, excluded, dropped, discordancy, critical, remaining, regional_average, test, acceptable, chosen, family,
                   growth, means, longitude, latitude, cells, index_covariate, factor, boot_means, boot_growth, realization_count,
                   failed, seed, correlated, tuple(flags), units, bootstrap_parent)
