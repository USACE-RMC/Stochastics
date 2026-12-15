"""The ``gage_reference`` step: a GHCN-Daily rainfall-frequency reference at every report scale, drawn beside Atlas 14.

The reference is the screening regional curve of ``stochastics.frequency.regional`` (Hosking and Wallis, 1997) times the record's
areal reduction factor, the same factor that reduces Atlas 14 (``atlas14``), so the two curves differ only in their point data.

- **Gauges.** Each scale (the basin, every sub-basin and every gage scale) pools its own ``count`` GHCN-Daily stations inside the
  study's domain nearest its centroid (20 by default, past which Hosking and Wallis find little gain; the domain keeps a divide's far
  side out) whose inventory spans ``min_years`` and whose ``by_station`` file holds at least ``min_years``
  complete years of 3-day annual maxima (``frequency.ghcn_regional.csv_annual_maxima``: complete windows only,
  calendar or water years, a year used when 90 % of its days are valid; a value with a quality flag or measurement flag ``P`` is
  missing). Each maximum is multiplied by NOAA Atlas 14's constrained-to-unconstrained factor, 1.03 for 3 days (Perica et al., 2013,
  Table 4.5.1), when ``fixed_interval`` holds.
- **Regional curve.** ``regional_screening`` over each scale's pool: RMC.Numerics regional L-moments, discordancy, H and Z, the growth curve of
  the study's distribution (GEV by default), and the parametric bootstrap: each realization draws as many years as the longest
  record from a multivariate normal with the full matrix of the gauges' correlations in normal scores (ranks in place, Weibull
  plotting positions, standard normal quantiles, pairwise over shared years), carries them through the fitted growth curve times
  each gauge's own mean, keeps each gauge's last ``n_i`` years (its own record length), refits the regional curve and the index and
  applies the ARF.
- **Index flood.** With ``index="prism"`` the gauges' means are carried by ``ln m = a + b ln MAP`` (PRISM 30-year mean annual
  precipitation), weighted by record length, with inverse-distance residuals (``covariate_index``); with ``idw`` by inverse distance
  alone, over the scale's own Atlas 14 sampling cells (its sub-basins' together).
- **Areal reduction.** The scale's point curve and limits times ``record_factors``: the record's ARF at the scale's area on the curve
  that reduces Atlas 14.
- **Limits.** The 5 and 95 % points of the bootstrap's quantiles: sampling of a homogeneous region, so a heterogeneous pool (H1 above
  2) understates them. The pool tables state the mean intersite correlation and the effective record length it gives,
  ``gauge-years / (1 + (N - 1) rho)``. Under the study's ``arf.uncertainty`` ``bootstrap``, realization ``r``'s quantiles are
  multiplied by the ARF of whole-year bootstrap draw ``r mod draws`` (``atlas14.record_arf_bootstrap``) before the 5 and 95 % points
  are taken, so the limits carry the ARF's sampling too; ``point_*`` keep the point curve's own limits.

Earlier reductions (the gauges' direct basin series, the PRISM factor, the error-bound simulator, the gate and the shape
rule) are retired; ``sst_study.RETIRED_GAGE_KEYS`` names what replaces each.

Writes, among the study's tables, at Atlas 14's AEPs:

``gage_reference.csv``  each scale's point curve, its limits, the ARF and the reduced curve, in the columns of ``atlas14.csv``.
``gage_network.csv``    every pooled gauge: position, years, PRISM MAP, L-moments, discordancy and share in the basin's pool, the pools it joins.
``gage_pool.csv``       the basin's regional statistics, the choice, the index terms, the factor and the bootstrap's size.
``gage_pools.csv``      every scale's pool: its gauges, reach, regional ratios, H1, Z, index, mean correlation and effective record length.
``gage_coverage.csv``   every scale's area and cells, and why a scale without rows has none.

References
----------
Hosking, J.R.M., and Wallis, J.R. (1997), Regional Frequency Analysis: An Approach Based on L-Moments, Cambridge University Press,
doi:10.1017/CBO9780511529443.
Perica, S., et al. (2013), NOAA Atlas 14 Volume 9 Version 2.0: Southeastern States, NOAA National Weather Service, Silver Spring,
Maryland, section 4.5.2 and Table 4.5.1.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

from stochastics.study.sst_steps import atlas14, ghcn
from stochastics.study.sst_steps.common import NO_PROGRESS, Table, num
from stochastics.study.sst_steps.geometry import WHOLE_BASIN, read_polygon
from stochastics.study.sst_study import BASIN_SCALE, SstStudy

__all__ = ["AEPS", "LIMITS", "domain_stations", "quantiles", "record_factors", "run"]

AEPS = (0.5, 0.2, 0.1, 0.04, 0.02, 0.01, 0.005, 0.002, 0.001)
"""The AEPs of ``atlas14.csv``."""

LIMITS = (0.05, 0.95)
"""The non-exceedance points of the bootstrap's quantiles that bound the 90 % limits."""

DAYS = 3
"""The gauges' window in days: the 72-hour critical duration (the runner skips the step at any other)."""

GENERATOR = "generator: src/stochastics/study/sst_steps/gage_reference.py"


def to_albers():
    """Return the transform from degrees to EPSG:5070, ``f(longitude, latitude) -> (x, y)`` in metres."""
    from pyproj import Transformer

    return Transformer.from_crs(4326, 5070, always_xy=True).transform


def sample(path: Path, longitude: np.ndarray, latitude: np.ndarray) -> np.ndarray:
    """Return a grid's first band at positions in degrees, NaN at its no-data cells and below -9000.

    Parameters
    ----------
    path : pathlib.Path
        The raster.
    longitude, latitude : numpy.ndarray
        The positions.

    Returns
    -------
    numpy.ndarray
        The values.
    """
    import rasterio

    with rasterio.open(path) as grid:
        values = np.array([v[0] for v in grid.sample(list(zip(np.asarray(longitude, dtype=float).tolist(), np.asarray(latitude, dtype=float).tolist(), strict=True)))],
                          dtype=float)
        if grid.nodata is not None:
            values[values == grid.nodata] = np.nan
    values[values < -9000.0] = np.nan
    return values


def domain_stations(study: SstStudy, offline: bool) -> list:
    """Return the GHCN-Daily stations inside the study's domain whose PRCP inventory spans ``min_years``.

    Parameters
    ----------
    study : SstStudy
        The study; its domain and gage-reference settings.
    offline : bool
        True reads the cache only.

    Returns
    -------
    list of Station
        The stations, in the station list's order.
    """
    settings = study.gage_reference
    polygon = read_polygon(study.domain)
    west, south, east, north = polygon.bounding_box()
    stations = [s for s in ghcn.read_stations(settings.ghcn_dir, offline) if s.span_years >= settings.min_years]
    x, y = to_albers()(np.array([s.longitude for s in stations]), np.array([s.latitude for s in stations]))
    return [s for s, sx, sy in zip(stations, x.tolist(), y.tolist(), strict=True)
            if west <= sx <= east and south <= sy <= north and polygon.contains(sx, sy)]


def quantiles(family: str, rows: np.ndarray, aeps=AEPS) -> np.ndarray:
    """Return the depth of each parameter row at each AEP.

    Parameters
    ----------
    family : str
        The Numerics distribution of the rows.
    rows : numpy.ndarray
        Parameter rows, one per realization (or one row for the point curve).
    aeps : sequence of float, optional
        The AEPs. Default ``AEPS``.

    Returns
    -------
    numpy.ndarray
        Rows by AEPs.
    """
    from pynumerics.distributions import create_distribution

    probabilities = 1.0 - np.asarray(aeps, dtype=np.float64)
    return np.array([np.asarray(create_distribution(family, [float(v) for v in row]).inverse_cdf(probabilities), dtype=float)
                     for row in np.atleast_2d(rows)])


def record_factors(study: SstStudy, scale: str = BASIN_SCALE) -> np.ndarray:
    """Return the record's ARF at a scale's area at each of ``AEPS``, on the curve that reduces Atlas 14.

    Parameters
    ----------
    study : SstStudy
        The study.
    scale : str, optional
        The scale. Default the basin.

    Returns
    -------
    numpy.ndarray
        The areal reduction factor at each of ``AEPS``.
    """
    areas, scales = atlas14.report_scales(study)
    area_of = {name: sum(areas[m] for m in names) for name, names in scales.items()}
    model = atlas14.record_arf_model(study, area_of)
    return np.array([model.factor(area_of[scale], aep) for aep in AEPS])


class _Gauges:
    """The domain's gauges, nearest first from any point, with each one's annual maxima read once and kept."""

    def __init__(self, study: SstStudy, offline: bool) -> None:
        from stochastics.frequency.ghcn_regional import fixed_interval_factor

        self.settings = study.gage_reference
        self.offline = offline
        self.stations = domain_stations(study, offline)
        self.factor = fixed_interval_factor(DAYS) if self.settings.fixed_interval else 1.0
        self.map_mm = sample(self.settings.prism_normal, np.array([s.longitude for s in self.stations]), np.array([s.latitude for s in self.stations]))
        self._maxima: dict[str, object] = {}

    def maxima(self, k: int):
        """Return station ``k``'s scaled annual maxima, or None when it lacks ``min_years`` complete years or, for the PRISM index, a normal."""
        from stochastics.frequency.ghcn_regional import csv_annual_maxima

        station = self.stations[k]
        if station.id not in self._maxima:
            found = None
            if self.settings.index != "prism" or (np.isfinite(self.map_mm[k]) and self.map_mm[k] > 0.0):
                try:
                    path = ghcn.fetch(self.settings.ghcn_dir, [station.id], self.offline)[0]
                    maxima = csv_annual_maxima(path, station.id, days=DAYS, year=self.settings.year)
                except (OSError, EOFError, ValueError):  # a file the cache lacks offline, a failed download, a truncated or empty file
                    maxima = None
                if maxima is not None and maxima.years.size >= self.settings.min_years:
                    values = np.asarray(maxima.values, dtype=np.float64) * self.factor
                    values.setflags(write=False)
                    found = replace(maxima, values=values)
            self._maxima[station.id] = found
        return self._maxima[station.id]

    def nearest(self, longitude: float, latitude: float) -> tuple[list[int], list, np.ndarray, int]:
        """Return the ``count`` qualifying gauges nearest a point: their indexes, maxima and distances in km, and the count read and left out."""
        from pyproj import Geod

        if not self.stations:
            return [], [], np.empty(0), 0
        _, _, metres = Geod(ellps="WGS84").inv(np.full(len(self.stations), longitude), np.full(len(self.stations), latitude),
                                               np.array([s.longitude for s in self.stations]), np.array([s.latitude for s in self.stations]))
        chosen, sites, distance, short = [], [], [], 0
        for k in np.argsort(np.asarray(metres), kind="stable").tolist():
            if len(chosen) == self.settings.count:
                break
            found = self.maxima(k)
            if found is None:
                short += 1
                continue
            chosen.append(k)
            sites.append(found)
            distance.append(float(metres[k]) / 1000.0)
        return chosen, sites, np.array(distance), short


@dataclass(frozen=True)
class _Fit:
    """One scale's regional fit: the screening, its pooled gauges, their distances and the count left out, and the point curve and limits at ``AEPS``."""

    screening: object
    gauges: list
    distance_km: np.ndarray
    short: int
    point: np.ndarray
    lower: np.ndarray
    upper: np.ndarray
    cells: int
    prism_missing: int
    ensemble: np.ndarray


def _scale_cells(study: SstStudy, names: list[str]):
    """Return the Atlas 14 sampling cells of a scale's sub-basins together, ln PRISM MAP at their centres (None for the ``idw`` index) and the
    cells PRISM lacks; a cell PRISM lacks (open water) takes the mean of the scale's other cells."""
    from stochastics.frequency.areal import read_crs84_rings, sampling_cells

    rings = []
    for name in names:
        found = atlas14.boundary(study, name)
        rings.extend(read_crs84_rings(found) if isinstance(found, Path) else found)
    cells = sampling_cells(rings)
    settings = study.gage_reference
    if settings.index != "prism":
        return cells, None, 0
    values = sample(settings.prism_normal, np.asarray(cells.longitudes), np.asarray(cells.latitudes))
    missing = ~np.isfinite(values) | (values <= 0.0)
    if missing.all():
        raise ValueError("PRISM holds no mean annual precipitation at any of its cells")
    logs = np.log(np.where(missing, 1.0, values))
    logs[missing] = float(logs[~missing].mean())
    return cells, logs, int(missing.sum())


def _fit(study: SstStudy, gauges: _Gauges, names: list[str]) -> _Fit:
    """Return the regional fit of a scale: its ``count`` nearest domain gauges, a GEV growth curve, its own index and a bootstrap drawn from the GEV."""
    from stochastics.frequency.ghcn_regional import watershed_centroid
    from stochastics.frequency.regional import MINIMUM_SITES, IndexCovariate, regional_screening

    settings = study.gage_reference
    cells, cell_x, missing = _scale_cells(study, names)
    chosen, sites, distance_km, short = gauges.nearest(*watershed_centroid(cells))
    if len(sites) < MINIMUM_SITES:
        raise ValueError(f"{len(sites)} gauges inside the domain have {settings.min_years} complete years, fewer than the {MINIMUM_SITES} a regional curve needs")
    stations = [gauges.stations[k] for k in chosen]
    covariate = None if cell_x is None else IndexCovariate({s.id: float(np.log(gauges.map_mm[k])) for s, k in zip(stations, chosen, strict=True)}, cell_x)
    screening = regional_screening(sites, watershed=cells, duration_days=DAYS, locations={s.id: (s.longitude, s.latitude) for s in stations},
                                   distribution=settings.distribution, simulations=settings.simulations, realizations=settings.realizations,
                                   master_seed=settings.seed, index_covariate=covariate, bootstrap_parent="growth",
                                   bootstrap_record="trimmed")
    point = quantiles(screening.family, np.array([[screening.index * screening.growth[0], screening.index * screening.growth[1], *screening.growth[2:]]]))[0]
    ensemble = quantiles(screening.family, screening.curve.imported_ensemble.values)
    lower, upper = np.quantile(ensemble, LIMITS, axis=0)
    return _Fit(screening, chosen, distance_km, short, point, lower, upper, len(cells.weights), missing, ensemble)


def _pool_terms(fit: _Fit) -> dict:
    """Return a fit's regional statistics, as ``gage_pool.csv`` and ``gage_pools.csv`` write them."""
    screening, test = fit.screening, fit.screening.test
    correlation = test.correlation
    mean_rho = float(np.mean(correlation[np.triu_indices(correlation.shape[0], 1)])) if correlation is not None and correlation.shape[0] > 1 else 0.0
    gage_years = int(sum(s.years.size for s in screening.sites))
    terms = screening.index_terms
    return {"sites": len(screening.sites), "gage_years": gage_years, "short_gauges": fit.short, "farthest_km": num(round(float(fit.distance_km.max()), 1)),
            "l_cv": num(round(screening.regional_average[1], 4)), "l_skew": num(round(screening.regional_average[2], 4)), "h1": num(round(test.h1, 2)),
            "z": num(round(float(test.z.get(screening.distribution, float("nan"))), 2)), "discordant": len(screening.discordant),
            "index_b": "" if terms is None else num(round(terms[1], 5)), "index_in": num(round(screening.index, 4)), "mean_rho": num(round(mean_rho, 4)),
            "effective_years": num(round(gage_years / max(1.0 + (len(screening.sites) - 1) * mean_rho, 1.0 / len(screening.sites)), 1))}


def run(study: SstStudy, progress=NO_PROGRESS, offline: bool = False) -> None:
    """Run the ``gage_reference`` step.

    Parameters
    ----------
    study : SstStudy
        The study.
    progress : Progress, optional
        Counts the scales.
    offline : bool, optional
        True reads the GHCN cache only.

    Raises
    ------
    ValueError
        If the basin's own fit fails: fewer gauges than a regional screening needs lie in the domain, or the basin cannot be indexed.
    """
    from pynumerics import initialize
    from pynumerics.statistics import linear_moments

    initialize()
    settings = study.gage_reference
    for stale in study.tables.glob("gage_*.csv"):
        stale.unlink()
    gauges = _Gauges(study, offline)
    areas, scales = atlas14.report_scales(study)
    area_of = {scale: sum(areas[m] for m in names) for scale, names in scales.items()}
    model = atlas14.record_arf_model(study, area_of)  # deletes an earlier run's arf_bootstrap.csv without the bootstrap
    if model.trend is None:
        (study.tables / "arf_trend.csv").unlink(missing_ok=True)
    try:
        basin = _fit(study, gauges, [WHOLE_BASIN])
    except ValueError as error:
        raise ValueError(f"Study {study.name}: the basin's GHCN reference cannot be built: {error} ({len(gauges.stations)} span them in the inventory).") from error

    fits, reasons = {}, {}
    for done, (scale, names) in enumerate(scales.items()):
        progress.count(done + 1, len(scales))
        if names == [WHOLE_BASIN]:
            fits[scale] = basin
            continue
        try:
            fits[scale] = _fit(study, gauges, names)
        except (ValueError, RuntimeError, ArithmeticError) as error:  # one scale's failed fit leaves that scale without rows, not the study
            reasons[scale] = str(error)

    pooled = sorted({k for fit in fits.values() for k in fit.gauges})
    source = _source(settings, [gauges.stations[k] for k in pooled])
    table = Table("gage_reference.csv", ["scale", "aep", "point_in", "point_lower_in", "point_upper_in", "arf", "mean_in", "lower_in", "upper_in"], [
        GENERATOR, f"source: {source}",
        f"point: each scale's regional {settings.distribution} curve of the {settings.count} domain gauges nearest it times its {settings.index} index; "
        f"limits: the {LIMITS[0]:g} and {LIMITS[1]:g} points of {settings.realizations} bootstrap realizations drawn from the fitted curve, sampling alone",
        _arf_line(model, study.atlas14 is not None), *([model.settings_line()] if model.trend is not None else [])])
    booted = model.kept > 0
    for scale, fit in fits.items():
        area = area_of[scale]
        if booted:
            draws = np.column_stack([model.draw_factors(area, aep) for aep in AEPS])
            reduced = fit.ensemble * draws[np.arange(fit.ensemble.shape[0]) % draws.shape[0]]
            limits = np.quantile(reduced, LIMITS, axis=0)
        for k, aep in enumerate(AEPS):
            arf = model.factor(area, aep)
            lower, upper = (limits[0, k], limits[1, k]) if booted else (fit.lower[k] * arf, fit.upper[k] * arf)
            table.add(scale=scale, aep=num(aep), point_in=num(round(float(fit.point[k]), 3)), point_lower_in=num(round(float(fit.lower[k]), 3)),
                      point_upper_in=num(round(float(fit.upper[k]), 3)), arf=num(round(arf, 4)), mean_in=num(round(float(fit.point[k] * arf), 3)),
                      lower_in=num(round(float(lower), 3)), upper_in=num(round(float(upper), 3)))
    table.write(study.tables)

    listing = Table("gage_coverage.csv", ["scale", "area_mi2", "cells", "prism_missing_cells", "reason"], [
        GENERATOR, "cells: the Atlas 14 sampling cells of the scale's sub-basins; reason: why a scale has no rows, empty where it has them"])
    for scale in scales:
        fit = fits.get(scale)
        listing.add(scale=scale, area_mi2=num(round(area_of[scale], 1)), cells=0 if fit is None else fit.cells,
                    prism_missing_cells=0 if fit is None else fit.prism_missing, reason=reasons.get(scale, ""))
    listing.write(study.tables)

    columns = ["sites", "gage_years", "short_gauges", "farthest_km", "l_cv", "l_skew", "h1", "z", "discordant", "index_b", "index_in", "mean_rho", "effective_years"]
    per_scale = Table("gage_pools.csv", ["scale", *columns], [GENERATOR, "each scale's own pool: the gauges nearest it inside the domain and its regional statistics"])
    for scale, fit in fits.items():
        per_scale.add(scale=scale, **_pool_terms(fit))
    per_scale.write(study.tables)

    screening = basin.screening
    order = {site.site: k for k, site in enumerate(screening.sites)}
    uses = {k: sum(k in fit.gauges for fit in fits.values()) for k in pooled}
    network = Table("gage_network.csv", ["id", "name", "latitude", "longitude", "elevation_m", "years", "first_year", "last_year", "map_mm", "mean_in", "l_cv",
                                         "l_skew", "discordancy", "discordant", "basin_share", "scales"], [
        GENERATOR, f"source: {source}",
        f"every gauge a scale pools, {settings.min_years} complete {settings.year}-year {DAYS}-day maxima each, depths times {gauges.factor:g}; discordancy and "
        "basin_share: the gauge's inverse-distance weight over the basin's cells (with the prism index, the weight of its residual), empty outside the basin's pool; "
        "scales: the scale pools that hold the gauge"])
    for k in pooled:
        station, site = gauges.stations[k], gauges.maxima(k)
        j = order.get(site.site)
        l1, l2, t3, _ = (float(v) for v in linear_moments(np.asarray(site.values, dtype=np.float64)))
        network.add(id=station.id, name=station.name, latitude=num(station.latitude), longitude=num(station.longitude), elevation_m=num(station.elevation_m),
                    years=int(site.years.size), first_year=int(site.years[0]), last_year=int(site.years[-1]),
                    map_mm=num(round(float(gauges.map_mm[k]), 1)) if np.isfinite(gauges.map_mm[k]) else "", mean_in=num(round(l1, 4)), l_cv=num(round(l2 / l1, 4)),
                    l_skew=num(round(t3, 4)), discordancy="" if j is None else num(round(float(screening.discordancy[j]), 2)),
                    discordant="yes" if j is not None and site.site in screening.discordant else "",
                    basin_share="" if j is None else num(round(float(screening.site_weights[j]), 5)), scales=uses[k])
    network.write(study.tables)

    test = screening.test
    terms = _pool_terms(basin)
    pool = Table("gage_pool.csv", ["sites", "gage_years", "domain_gauges", "short_gauges", "excluded", "l_cv", "l_skew", "l_kurtosis", "h1", "h2", "h3", "z",
                                   "distribution", "acceptable", "discordant", "flags", "index", "index_a", "index_b", "basin_index_in", "fixed_interval_factor",
                                   "year", "min_years", "count", "farthest_km", "mean_rho", "effective_years", "realizations", "failed", "simulations", "basin_mi2"], [
        GENERATOR, "the basin's regional screening (stochastics.frequency.regional; Hosking and Wallis, 1997); z: the chosen distribution's goodness of fit; "
                   "limits hold sampling of a homogeneous region, so an h1 above 2 understates them; mean_rho: the mean intersite correlation in normal scores; "
                   "effective_years: gage_years / (1 + (sites - 1) mean_rho)"])
    index_terms = screening.index_terms
    pool.add(sites=terms["sites"], gage_years=terms["gage_years"], domain_gauges=len(gauges.stations), short_gauges=terms["short_gauges"],
             excluded=len(screening.excluded), l_cv=terms["l_cv"], l_skew=terms["l_skew"], l_kurtosis=num(round(screening.regional_average[3], 4)),
             h1=terms["h1"], h2=num(round(test.h2, 2)), h3=num(round(test.h3, 2)), z=terms["z"], distribution=screening.distribution,
             acceptable=" ".join(screening.acceptable), discordant=terms["discordant"], flags=" ".join(f for f in screening.flags if not f.startswith("discordant:")),
             index=settings.index, index_a="" if index_terms is None else num(round(index_terms[0], 5)), index_b=terms["index_b"], basin_index_in=terms["index_in"],
             fixed_interval_factor=num(gauges.factor), year=settings.year, min_years=settings.min_years, count=settings.count, farthest_km=terms["farthest_km"],
             mean_rho=terms["mean_rho"], effective_years=terms["effective_years"], realizations=settings.realizations, failed=screening.failed_realizations,
             simulations=settings.simulations, basin_mi2=num(round(area_of.get(BASIN_SCALE, float("nan")), 1)))
    pool.write(study.tables)


def _arf_line(model, atlas14_ran: bool) -> str:
    """Return the table's ``arf`` header line: how the factor is fitted, and whether the limits carry its sampling.

    Without Atlas 14 no ``arf_trend.csv`` is written, so the line says this step fitted the trend from ``arf.csv`` itself."""
    if model.trend is None:
        return "arf: the record's ARF at the scale's area (arf_fit.csv), the factor that reduces Atlas 14; mean, lower, upper: point times arf"
    central = ("arf: the trend's central ARF at the scale's area (arf_trend.csv), the factor that reduces Atlas 14" if atlas14_ran else
               "arf: the trend's central ARF at the scale's area, fitted by this step from the record's ARF in arf.csv (the study has no Atlas 14 step)")
    if model.draws is None:
        return f"{central}; mean, lower, upper: point times arf"
    if not model.kept:
        return f"{central}; mean, lower, upper: point times arf; every whole-year bootstrap draw failed its fit, so the limits hold the gauges' sampling alone"
    return (f"{central}; mean: point times arf; lower, upper: the {LIMITS[0]:g} and {LIMITS[1]:g} points over the realizations of each realization's "
            f"quantile times one whole-year bootstrap draw's ARF (arf_bootstrap.csv, {model.kept} kept draws, realization r with kept draw r mod "
            "draws), the gauges' sampling and the ARF's together")


def _source(settings, pooled: list) -> str:
    """Return the source line: the inventory's and the pooled gauges' files' digests, and the PRISM normal's."""
    from pynumerics.identity import file_sha256

    files = hashlib.sha256("".join(file_sha256(path) for path in ghcn.fetch(settings.ghcn_dir, [s.id for s in pooled], True)).encode("ascii")).hexdigest()
    return (f"GHCN-Daily, inventory SHA-256 {file_sha256(settings.ghcn_dir / 'ghcnd-inventory.txt')[:12]}, the pooled gauges' files together {files[:12]}; "
            f"PRISM normal {settings.prism_normal.name} SHA-256 {file_sha256(settings.prism_normal)[:12]}")
