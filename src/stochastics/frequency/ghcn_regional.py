"""A screening regional precipitation-frequency curve of a watershed from the GHCN-Daily gauges near it.

``regional_curve`` runs the whole automated regional path for one watershed and one duration, and returns
the same curve model (``FrequencyCurve``, the ``stochastics.frequency.curve`` record) that ``atlas14_curve``
returns, with the gauges table and the homogeneity statistics beside it:

1. **Duration.** Daily durations only, 24, 48, 72 or 96 hours: GHCN-Daily records one total per observer
   day. A sub-daily duration (6 or 12 hours) becomes 24 hours, with a notice.
2. **Gauges.** The watershed's centroid is the area-weighted mean of its sampling cells' centres
   (``frequency.areal.sampling_cells``, the cells the Atlas 14 path averages over). The GHCN-Daily stations
   holding ``PRCP`` over an inventory span of at least ``min_years`` years are ranked by WGS84 geodesic
   distance from it (``records.ghcn.nearest_stations``). They are read in that order and kept while they have
   at least ``min_years`` complete years of ``n``-day annual maxima, until ``count`` are kept or the search
   limit is reached; every station read and every reason one was left out is recorded.
3. **Annual maxima.** ``frequency.regional.annual_maxima_ndays`` (complete windows only, water years,
   a year counting when 90 percent of its days are valid), multiplied by the fixed-interval correction
   for the duration (``FIXED_INTERVAL_FACTORS``).
4. **Regional analysis.** ``frequency.regional.regional_screening``: Hosking and Wallis (1997) discordancy,
   heterogeneity ``H`` and goodness-of-fit ``Z``, the index-flood growth curve of the requested
   distribution (GEV by default, as the statement of work names it), the areal index flood as the
   inverse-distance (power 2) weighted site means averaged over the watershed's cells, and the parametric
   bootstrap whose parameter ensemble the curve carries; the curve's mean curve is the expected curve.

The fixed-interval correction. A daily gauge reports totals over fixed observer days, which split storms,
so the largest ``n``-day total of fixed days understates the largest total over any ``24 n`` consecutive
hours. NOAA Atlas 14 corrects its constrained daily annual maxima by 1.12, 1.04, 1.03 and 1.02 for 1, 2, 3
and 4 days (Perica et al., 2013, Table 4.5.1, regression of concurrent unconstrained on constrained annual
maxima at hourly stations); this module applies the same factors. The factor scales every site's maxima, so
it moves the index flood and leaves the L-moment ratios, discordancy, ``H`` and ``Z`` unchanged.

The statement of work's Table 9 lists 1,000 bootstrap realizations, the default here; the regional bootstrap
is the parametric bootstrap of ``regional_screening``, not the asymptotic sampler of the Atlas 14 path, and no
effective record length enters it.

References
----------
Hosking, J.R.M., and Wallis, J.R. (1997), Regional Frequency Analysis: An Approach Based on L-Moments,
Cambridge University Press, doi:10.1017/CBO9780511529443.
Perica, S., et al. (2013), NOAA Atlas 14 Volume 9 Version 2.0: Southeastern States, NOAA National Weather
Service, Silver Spring, Maryland, section 4.5.2 and Table 4.5.1.
Menne, M.J., Durre, I., Vose, R.S., Gleason, B.E., and Houston, T.G. (2012), An overview of the Global
Historical Climatology Network-Daily database, Journal of Atmospheric and Oceanic Technology 29(7), 897-910,
doi:10.1175/JTECH-D-11-00103.1.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np

from stochastics.gridded.cache import default_cache_root
from stochastics.frequency.areal import SamplingCells, read_crs84_rings, sampling_cells
from stochastics.frequency.arf_table import ArealReductionFactor
from stochastics.frequency.curve import FrequencyCurve
from stochastics.frequency.regional import (
    MINIMUM_SITES,
    AnnualMaxima,
    RegionalScreening,
    annual_maxima_ndays,
    regional_screening,
)
from stochastics.records.ghcn import (
    GHCN_BASE_URL,
    StationTable,
    fetch_ghcn_daily,
    fetch_ghcn_metadata,
    nearest_stations,
    read_ghcn_daily,
    read_ghcn_inventory,
    read_ghcn_stations,
)

__all__ = [
    "ANNUAL_BLOCKS",
    "CONTRACT",
    "CONTRACT_VERSION",
    "DAILY_DURATIONS_HOURS",
    "FIXED_INTERVAL_FACTORS",
    "GAGES_CONTRACT",
    "GAGES_CONTRACT_VERSION",
    "InsufficientGaugesError",
    "RegionalInputError",
    "STAGES",
    "SUB_DAILY_DURATIONS_HOURS",
    "RegionalCurve",
    "csv_annual_maxima",
    "fixed_interval_factor",
    "regional_curve",
    "watershed_centroid",
]

CONTRACT = "stochastics.frequency.regional-curve"
"""The contract identifier of ``RegionalCurve.record``."""

CONTRACT_VERSION = "1.0"
"""The contract version of ``RegionalCurve.record``."""

GAGES_CONTRACT = "stochastics.frequency.regional-gages"
"""The contract identifier of the gauge list ``RegionalCurve.to_files`` writes (``gages.json``)."""

GAGES_CONTRACT_VERSION = "1.0"
"""The contract version of ``gages.json``."""

DAILY_DURATIONS_HOURS = (24.0, 48.0, 72.0, 96.0)
"""The durations the regional path accepts, in hours."""

SUB_DAILY_DURATIONS_HOURS = (6.0, 12.0)
"""The sub-daily critical durations that become 24 hours, with a notice."""

FIXED_INTERVAL_FACTORS = {1: 1.12, 2: 1.04, 3: 1.03, 4: 1.02}
"""The constrained-to-unconstrained factors by duration in days (NOAA Atlas 14 Volume 9, Table 4.5.1)."""

STAGES = ("locating_gages", "fetching_records", "annual_maxima", "regional_analysis")
"""The progress stages, in order."""

ANNUAL_BLOCKS = ("water", "calendar")
"""The annual blocks of the maxima."""


class RegionalInputError(ValueError):
    """An input that ``regional_curve`` refuses before any analysis.

    The boundary is unreadable or degenerate, or an argument is outside its accepted values;
    the message names the input.
    """


class InsufficientGaugesError(ValueError):
    """Too few nearby gauges have enough complete years for a regional curve.

    Fewer than ``frequency.regional.MINIMUM_SITES`` qualify; the message says what was
    searched and how to widen the search.
    """

_UNITS = {"us": "us", "si": "si"}
_DEPTH_UNITS = {"us": "in", "si": "mm"}


def fixed_interval_factor(days: int) -> float:
    """Return the constrained-to-unconstrained factor of an ``n``-day annual maximum.

    Parameters
    ----------
    days : int
        The duration in whole days, 1 to 4.

    Returns
    -------
    float
        NOAA Atlas 14 Volume 9 Table 4.5.1: 1.12, 1.04, 1.03 or 1.02.

    Raises
    ------
    ValueError
        When ``days`` is not 1, 2, 3 or 4.

    Examples
    --------
    >>> fixed_interval_factor(3)
    1.03
    """
    if days not in FIXED_INTERVAL_FACTORS:
        raise ValueError(f"days must be one of {sorted(FIXED_INTERVAL_FACTORS)}; got {days!r}.")
    return FIXED_INTERVAL_FACTORS[days]


def watershed_centroid(cells: SamplingCells) -> tuple[float, float]:
    """Return a watershed's centroid as the area-weighted mean of its sampling cells' centres.

    Parameters
    ----------
    cells : SamplingCells
        The watershed's sampling cells (``frequency.areal.sampling_cells``).

    Returns
    -------
    tuple of float
        ``(longitude, latitude)`` in decimal degrees, each a sequential sum in cell order.

    Raises
    ------
    TypeError
        If ``cells`` is not ``SamplingCells``.
    """
    if not isinstance(cells, SamplingCells):
        raise TypeError(f"cells must be SamplingCells; got {type(cells).__name__}.")
    longitude = latitude = 0.0
    for weight, lon, lat in zip(cells.weights, cells.longitudes, cells.latitudes, strict=True):
        longitude += float(weight) * float(lon)
        latitude += float(weight) * float(lat)
    return longitude, latitude


@dataclass(frozen=True, eq=False)
class RegionalCurve:
    """A screening regional frequency curve with its gauges, homogeneity statistics and provenance.

    Parameters
    ----------
    curve : FrequencyCurve
        The watershed curve (index times growth curve) with its bootstrap ensemble and estimate; its
        mean curve is the expected curve. The ``stochastics.frequency.curve`` record is ``curve.to_dict()``.
    screening : RegionalScreening
        The regional analysis the curve comes from.
    gages : tuple of dict
        One row per gauge used: ``id``, ``name``, ``latitude``, ``longitude``, ``elevation_m``,
        ``distance_km``, ``record_years``, ``first_year``, ``last_year``, the L-moments (``mean``, ``l_cv``,
        ``t3``, ``t4``, ``t5``), ``discordancy``, ``discordant`` and ``weight`` (the site's share of the index).
    homogeneity : dict
        ``h1``, ``h2``, ``h3``, the ``z`` of each candidate, the acceptable candidates, the discordancy
        critical value, the discordant gauges and the flags.
    notices : tuple of str
        Plain-language notices: a sub-daily duration set to 24 hours, fewer gauges than requested.
    record : dict
        The ``stochastics.frequency.regional-curve`` 1.0 record: the request, the settings used, the
        search, the gauges, the homogeneity block, the expected curve and the regional screening record.
    """

    curve: FrequencyCurve
    screening: RegionalScreening
    gages: tuple[dict[str, Any], ...]
    homogeneity: dict[str, Any]
    notices: tuple[str, ...]
    record: dict[str, Any]

    def to_files(self, directory: str | Path) -> dict[str, Path]:
        """Write ``frequency-curve.json``, ``gages.json`` and ``regional-curve.json``.

        Parameters
        ----------
        directory : str or Path
            Created if missing.

        Returns
        -------
        dict
            File name to path.
        """
        root = Path(directory)
        root.mkdir(parents=True, exist_ok=True)
        paths = {name: root / name for name in ("frequency-curve.json", "gages.json", "regional-curve.json")}
        self.curve.to_json(paths["frequency-curve.json"])
        for name, value in (("gages.json", {"contract": GAGES_CONTRACT, "version": GAGES_CONTRACT_VERSION,
                                            "gages": list(self.gages)}),
                            ("regional-curve.json", self.record)):
            paths[name].write_text(json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n",
                                   encoding="utf-8", newline="\n")
        return paths


def _duration(duration_hours: object) -> tuple[float, list[str]]:
    """Return the duration used and its notices, refusing a duration the daily record cannot give."""
    if isinstance(duration_hours, bool) or not isinstance(duration_hours, (int, float, np.integer, np.floating)):
        raise TypeError(f"duration_hours must be a number; got {type(duration_hours).__name__}.")
    hours = float(duration_hours)
    if hours in DAILY_DURATIONS_HOURS:
        return hours, []
    if hours in SUB_DAILY_DURATIONS_HOURS:
        return 24.0, [f"The critical duration of {hours:g} hours is shorter than a day; GHCN-Daily gauges record "
                      "one total per day, so the regional curve uses 24 hours."]
    raise ValueError(f"duration_hours must be one of {[int(h) for h in DAILY_DURATIONS_HOURS]} (a sub-daily 6 or 12 "
                     f"becomes 24); got {duration_hours!r}.")


def _rings(boundary: Any) -> list[tuple[np.ndarray, np.ndarray]]:
    """Return the boundary rings in degrees."""
    if isinstance(boundary, (str, Path)):
        return read_crs84_rings(boundary)
    return [(np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64)) for x, y in boundary]


def _whole(value: object, name: str, minimum: int) -> int:
    """Return ``value`` as an integer of at least ``minimum``."""
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise TypeError(f"{name} must be an integer; got {value!r}.")
    if int(value) < minimum:
        raise ValueError(f"{name} must be at least {minimum}; got {value}.")
    return int(value)


def csv_annual_maxima(path: str | Path, station: str, *, days: int, year: str = "calendar", min_complete_fraction: float = 0.9,
                      units: str = "in") -> AnnualMaxima:
    """Return a gauge's ``n``-day annual maxima from its GHCN-Daily ``by_station`` CSV file.

    The file is read by ``records.ghcn.read_ghcn_csv_precipitation`` (a value with a quality flag, or with measurement flag ``P``,
    is missing) onto the days from 1 January of its first year to 31 December of its last, and reduced by
    ``frequency.regional.annual_maxima_ndays``: complete windows only, each in the year of its last day, a year used when
    ``min_complete_fraction`` of its days are valid.

    Parameters
    ----------
    path : str or Path
        The station file, ``<station>.csv.gz`` or ``<station>.csv``.
    station : str
        The station identifier, the maxima's site.
    days : int
        The window length in days.
    year : {"water", "calendar"}, default "calendar"
        The annual block.
    min_complete_fraction : float, default 0.9
        The smallest share of valid days a used year needs.
    units : {"in", "mm"}, default "in"
        The depth unit.

    Returns
    -------
    AnnualMaxima
        The used years, their maxima and the skipped years.

    Raises
    ------
    ValueError
        If the file holds no ``PRCP`` value, or as ``annual_maxima_ndays`` raises.
    """
    import gzip  # noqa: PLC0415

    from stochastics.records.ghcn import read_ghcn_csv_precipitation  # noqa: PLC0415
    from stochastics.records.series import RecordSeries, datetime64_to_ticks  # noqa: PLC0415

    path = Path(path)
    opener = gzip.open if path.suffix == ".gz" else open
    first = last = None
    with opener(path, "rt", encoding="utf-8") as lines:
        for line in lines:
            parts = line.split(",", 3)
            if len(parts) > 2 and parts[2] == "PRCP":
                stamp = int(parts[1][:4])
                first = stamp if first is None else min(first, stamp)
                last = stamp if last is None else max(last, stamp)
    if first is None:
        raise ValueError(f"{path.name} holds no PRCP values.")
    calendar = np.arange(np.datetime64(f"{first}-01-01"), np.datetime64(f"{last + 1}-01-01"))
    depths = read_ghcn_csv_precipitation(path, calendar, units=units)
    record = RecordSeries(datetime64_to_ticks(calendar), 24.0, {"prcp": depths}, {"prcp": units}, valid={"prcp": np.isfinite(depths)},
                          time_basis="local", record_id=f"ghcn:{station}", sources={"station": station, "file": path.name})
    return annual_maxima_ndays(record, days=days, year=year, min_complete_fraction=min_complete_fraction)


def _scaled(maxima: AnnualMaxima, factor: float) -> AnnualMaxima:
    """Return the annual maxima multiplied by the fixed-interval factor (a fresh read-only array)."""
    values = np.asarray(maxima.values, dtype=np.float64) * factor
    values.setflags(write=False)
    return replace(maxima, values=values)


def regional_curve(boundary: Path | str | Sequence[tuple[np.ndarray, np.ndarray]], *, duration_hours: float,
                   unit_system: str = "us", count: int = 20, min_years: int = 20, search_limit: int | None = None,
                   distribution: str | None = "GEV", realizations: int = 1000, simulations: int = 500,
                   master_seed: int = 12345, correlated: bool = True, discordant: str = "flag",
                   fixed_interval_adjustment: bool = True, areal_reduction: ArealReductionFactor | None = None,
                   cache_dir: Path | str | None = None, offline: bool = False, base_url: str = GHCN_BASE_URL,
                   progress: Callable[[str, int | None, int | None], None] | None = None,
                   year: str = "water") -> RegionalCurve:
    """Return a screening regional precipitation-frequency curve of a watershed from nearby GHCN-Daily gauges.

    Parameters
    ----------
    boundary : path or sequence of (x, y) arrays
        The watershed boundary: a CRS84 GeoJSON, or rings in longitude/latitude degrees.
    duration_hours : float
        The critical duration: 24, 48, 72 or 96 hours; 6 or 12 becomes 24 with a notice.
    unit_system : {"us", "si"}, default "us"
        Inches or millimetres.
    count : int, default 20
        The gauges to use, nearest the centroid first (the statement of work's default).
    min_years : int, default 20
        The fewest complete years of annual maxima a gauge needs (and its inventory span).
    search_limit : int, optional
        The most stations read while looking for ``count`` usable ones; ``3 * count`` when omitted.
    distribution : str or None, default "GEV"
        The growth-curve distribution (one of ``frequency.regional.CANDIDATES``); None chooses by ``|Z|``.
    realizations : int, default 1000
        The bootstrap realizations (the statement of work's Table 9 value).
    simulations : int, default 500
        The simulated regions of the heterogeneity and goodness-of-fit test.
    master_seed : int, default 12345
        The master seed of the test and the bootstrap.
    correlated : bool, default True
        Simulate correlated sites in the test and the bootstrap.
    discordant : {"flag", "drop"}, default "flag"
        Flag discordant gauges, or drop them once and retest.
    fixed_interval_adjustment : bool, default True
        Multiply the annual maxima by ``fixed_interval_factor`` of the duration.
    areal_reduction : ArealReductionFactor, optional
        A point-to-area factor applied to the index; the curve is a point curve without it.
    cache_dir : str or Path, optional
        The GHCN-Daily cache: ``ghcnd-stations.txt``, ``ghcnd-inventory.txt`` and ``all/<id>.dly``; the
        default cache root's ``ghcn`` directory when omitted.
    offline : bool, default False
        Read cached files only; a missing file raises ``FileNotFoundError``.
    base_url : str, default records.ghcn.GHCN_BASE_URL
        The GHCN-Daily ``all`` directory, an HTTPS URL.
    progress : callable, optional
        ``progress(stage, completed, total)`` for the ``STAGES``; counts are None where no count exists.
    year : {"water", "calendar"}, default "water"
        The annual block of the maxima (``frequency.regional.annual_maxima_ndays``): water years, named for the
        calendar year they end in, or calendar years, as NOAA Atlas 14 takes them.

    Returns
    -------
    RegionalCurve
        The curve, the regional screening, the gauges table, the homogeneity block, the notices and the record.

    Raises
    ------
    TypeError
        If an argument has the wrong type.
    RegionalInputError
        If the duration, unit system, a count or the boundary is not accepted (a ``ValueError``).
    InsufficientGaugesError
        If fewer than ``frequency.regional.MINIMUM_SITES`` usable gauges are found (a ``ValueError``; the message
        names what was searched and how to widen it).
    ValueError
        As ``regional_screening`` raises (a numerical failure of the regional analysis).
    FileNotFoundError
        Offline, when a station file or the station metadata is not cached.
    urllib.error.URLError
        When a download fails.

    Examples
    --------
    >>> result = regional_curve("watershed-boundary.geojson", duration_hours=72.0)  # doctest: +SKIP
    >>> result.homogeneity["h1"]  # doctest: +SKIP
    0.84
    """
    try:
        hours, notices = _duration(duration_hours)
        if unit_system not in _UNITS:
            raise ValueError(f"unit_system must be 'us' or 'si'; got {unit_system!r}.")
        wanted = _whole(count, "count", MINIMUM_SITES)
        years = _whole(min_years, "min_years", 10)
        limit = 3 * wanted if search_limit is None else _whole(search_limit, "search_limit", wanted)
        if year not in ANNUAL_BLOCKS:
            raise ValueError(f"year must be one of {list(ANNUAL_BLOCKS)}; got {year!r}.")
    except ValueError as error:
        raise RegionalInputError(str(error)) from error
    days = int(hours // 24.0)
    report = progress or (lambda stage, completed, total: None)

    report("locating_gages", None, None)
    try:
        rings = _rings(boundary)
        cells = sampling_cells(rings)
        longitude, latitude = watershed_centroid(cells)
    except (ValueError, KeyError, IndexError, OSError) as error:
        raise RegionalInputError(f"The watershed boundary cannot be read as CRS84 polygons: {error}") from error
    root = Path(cache_dir) if cache_dir is not None else default_cache_root() / "ghcn"
    stations_path, inventory_path = root / "ghcnd-stations.txt", root / "ghcnd-inventory.txt"
    if not (stations_path.is_file() and inventory_path.is_file()):
        if offline:
            raise FileNotFoundError(f"Offline, but the GHCN-Daily station list and inventory are not cached under {root}.")
        fetch_ghcn_metadata(root, base_url=base_url, overwrite=False)
    stations = read_ghcn_stations(stations_path)
    candidates = nearest_stations(stations, read_ghcn_inventory(inventory_path), longitude, latitude, count=limit,
                                  min_years=years)

    kept: list[AnnualMaxima] = []
    kept_rows: list[int] = []
    searched: list[dict[str, Any]] = []
    factor = fixed_interval_factor(days) if fixed_interval_adjustment else 1.0
    for row, identifier in enumerate(candidates.ids):
        if len(kept) == wanted:
            break
        report("fetching_records", row + 1, len(candidates))
        path = root / "all" / f"{identifier}.dly"
        if not path.is_file():
            if offline:
                raise FileNotFoundError(f"Offline, but the GHCN-Daily record of {identifier} is not cached at {path}.")
            fetch_ghcn_daily(identifier, path, base_url=base_url)
        entry = {"id": identifier, "distance_km": float(candidates.distance_m[row]) / 1000.0}
        try:
            record = read_ghcn_daily(path, elements=("PRCP",), units=_UNITS[unit_system])
            maxima = annual_maxima_ndays(record, days=days, year=year)
        except ValueError as error:
            searched.append({**entry, "used": False, "reason": f"unreadable: {error}"})
            continue
        if maxima.years.size < years:
            searched.append({**entry, "used": False, "complete_years": int(maxima.years.size),
                             "reason": f"{maxima.years.size} complete years, fewer than {years}"})
            continue
        searched.append({**entry, "used": True, "complete_years": int(maxima.years.size)})
        kept.append(_scaled(maxima, factor))
        kept_rows.append(row)
    report("annual_maxima", len(kept), wanted)
    if len(kept) < MINIMUM_SITES:
        raise InsufficientGaugesError(
            f"Only {len(kept)} of the {len(searched)} GHCN-Daily gauges nearest the watershed centroid "
            f"({longitude:.4f}, {latitude:.4f}) have at least {years} complete years of {days}-day annual maxima; "
            f"a regional curve needs at least {MINIMUM_SITES}. Widen the search (a larger search_limit), lower "
            "min_years (not below 10), or use the NOAA Atlas 14 or a user-defined curve.")
    if len(kept) < wanted:
        notices.append(f"Only {len(kept)} of the {wanted} requested gauges have at least {years} complete years "
                       f"among the {len(searched)} nearest stations read; the curve uses {len(kept)}.")

    report("regional_analysis", None, None)
    used = candidates._take(np.asarray(kept_rows, dtype=np.int64), np.asarray(candidates.distance_m)[kept_rows])
    screening = regional_screening(kept, watershed=cells, duration_days=days, locations=used,
                                   distribution=distribution, discordant=discordant, correlated=correlated,
                                   simulations=simulations, realizations=realizations, master_seed=master_seed,
                                   areal_reduction=areal_reduction)
    gages = _gages(screening, used)
    homogeneity = _homogeneity(screening)
    record = _record(screening, gages, homogeneity, searched, notices, requested_hours=float(duration_hours),
                     hours=hours, unit_system=unit_system, count=wanted, min_years=years, limit=limit,
                     centroid=(longitude, latitude), factor=factor, adjusted=fixed_interval_adjustment, year=year)
    return RegionalCurve(screening.curve, screening, gages, homogeneity, tuple(notices), record)


def _gages(screening: RegionalScreening, used: StationTable) -> tuple[dict[str, Any], ...]:
    """Build the gauges table in the screening's site order."""
    from pynumerics.errors import net_errors  # noqa: PLC0415
    from pynumerics.regional import RegionalData  # noqa: PLC0415

    with net_errors():
        data = RegionalData.from_samples([np.asarray(site.values, dtype=np.float64) for site in screening.sites],
                                         [site.site for site in screening.sites])
        moments = [np.asarray(data.site_linear_moments(i), dtype=np.float64) for i in range(len(screening.sites))]
    index = {identifier: i for i, identifier in enumerate(used.ids)}
    rows = []
    for k, site in enumerate(screening.sites):
        i = index[site.site]
        mean, l_cv, t3, t4, t5 = (float(v) for v in moments[k][:5])
        rows.append({"id": site.site, "name": used.names[i], "latitude": float(used.latitude[i]),
                     "longitude": float(used.longitude[i]),
                     "elevation_m": None if np.isnan(used.elevation_m[i]) else float(used.elevation_m[i]),
                     "distance_km": float(used.distance_m[i]) / 1000.0, "record_years": int(site.years.size),
                     "first_year": int(site.years[0]), "last_year": int(site.years[-1]),
                     "mean": mean, "l_cv": l_cv, "t3": t3, "t4": t4, "t5": t5,
                     "discordancy": float(screening.discordancy[k]), "discordant": site.site in screening.discordant,
                     "weight": float(screening.site_weights[k])})
    return tuple(rows)


def _homogeneity(screening: RegionalScreening) -> dict[str, Any]:
    """Build the homogeneity block."""
    test = screening.test
    return {"h1": float(test.h1), "h2": float(test.h2), "h3": float(test.h3),
            "z": {name: float(value) for name, value in test.z.items()}, "acceptable": list(screening.acceptable),
            "distribution": screening.distribution, "discordancy_critical": float(screening.discordancy_critical),
            "discordant": list(screening.discordant), "dropped": list(screening.dropped),
            "excluded": list(screening.excluded), "simulations": int(test.simulations),
            "correlated": bool(test.correlated), "flags": list(screening.flags)}


def _record(screening: RegionalScreening, gages: tuple[dict[str, Any], ...], homogeneity: dict[str, Any],
            searched: list[dict[str, Any]], notices: list[str], *, requested_hours: float, hours: float,
            unit_system: str, count: int, min_years: int, limit: int, centroid: tuple[float, float], factor: float,
            adjusted: bool, year: str = "water") -> dict[str, Any]:
    """Assemble the ``stochastics.frequency.regional-curve`` record."""
    curve = screening.curve
    aeps = [float(a) for a in curve.probability_ordinates]
    mean = curve.results.mean_curve if curve.results is not None else None
    return {
        "contract": CONTRACT, "version": CONTRACT_VERSION,
        "request": {"duration_hours": requested_hours, "unit_system": unit_system},
        "duration_hours": hours, "duration_days": int(hours // 24.0), "units": _DEPTH_UNITS[unit_system],
        "source": {"dataset": "GHCN-Daily", "element": "PRCP", "year": year, "min_complete_fraction": 0.9},
        "search": {"centroid": {"longitude": centroid[0], "latitude": centroid[1],
                                "rule": "area-weighted mean of the sampling cells' centres"},
                   "count": count, "min_years": min_years, "search_limit": limit, "searched": searched},
        "fixed_interval": {"applied": adjusted, "factor": factor,
                           "source": "NOAA Atlas 14 Volume 9 (Perica et al., 2013), Table 4.5.1"},
        "gages": list(gages), "homogeneity": homogeneity,
        "expected_curve": {"aeps": aeps, "depths": None if mean is None else [float(v) for v in mean]},
        "bootstrap": {"realizations": screening.realizations, "failed": screening.failed_realizations,
                      "master_seed": screening.master_seed, "method": "parametric bootstrap of the regional analysis",
                      "table9_realizations": 1000},
        "notices": list(notices),
        "screening": screening.to_dict(),
    }
