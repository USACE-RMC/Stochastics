"""The resolvers of a storm-transposition study: what each option of ``SstOptions`` means for a run.

A runner reads a study file into ``stochastics.recipe.options.SstOptions`` and asks this module what the choices stand for;
the resolvers dispatch to the package's builders and models and check their inputs, and hold no method of their own:

- ``resolve_domain``: ``domain.method`` ``user`` (the study's polygon, passed through), ``slam`` (the SLAM builder,
  ``stochastics.domain.build_transposition_domains``) or ``grow`` (``stochastics.domain.grow.build``). A built domain carries a
  ``stochastics.domain-build`` record; a grown domain is labelled ``qualification="unqualified"``.
- ``resolve_arrivals``: ``arrivals.process`` to a count model of ``stochastics.transposition.arrivals`` at the declared rate,
  the count parameters fitted to the record (``fit_arrival_model``) and rebuilt at that rate through
  ``arrival_model_from_provenance``. ``ARRIVAL_LAYOUTS`` names the ``stochastics.recipe.sst`` function that lays each
  process's events into synthetic years.
- ``resolve_parent``: ``parent.kind`` to a ``stochastics.sampling.parent.RainfallParentDefinition`` and its annual law:
  none, the user's stated distribution, the fixed-threshold fitted parent of the catalog's original storms
  (``stochastics.uncertainty.fitted_parent``, experimental), or the grown domain's regional growth curve times the basin
  index, the family the GEV (``REGIONAL_DEFAULT``; Hosking and Wallis's Z recorded as a report only, or chosen by Z with
  ``auto``: ``select_regional_family``) and the index the exact SST curve's mean annual maximum.
- ``resolve_uncertainty``: ``uncertainty.method`` to its estimator's qualification, refusing an experimental method without
  the opt-in (``stochastics._experimental.require_experimental``).

No resolver draws a random number: the builders draw from their own named streams of the seeds the options hold.

The module also composes a finished study arm into a routed recipe, so a runner or plugin holds no sampling decision of
its own: ``read_study_bundle`` loads the products the study runner writes (its resolved recipe and rate, the normalized
catalog, the seasonal storm weights, the lapse rate and elevation grid, the basin geometry; contracts Section 50), and
``compose_study_recipe`` composes them, SOP v1 or SOP v2, as naive Monte Carlo over synthetic years or as importance
sampling under the site mixture over the same law, with temperature and starting-state draws, recording what it did in
``configuration.study_recipe`` (contracts Section 51). It reuses the package's generators and draws no stream of its own.
"""

from __future__ import annotations

import json
import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from types import MappingProxyType
from typing import Any

import numpy as np

from stochastics._experimental import require_experimental
from stochastics.recipe.options import SLAM_STATISTICS, SstOptions
from stochastics.recipe._columns import TableError
from stochastics.recipe.sst import lay_block_years, lay_poisson_years, lay_whole_years, lay_years
from stochastics.recipe.watershed import WatershedRecord, with_watershed
from stochastics.domain.grow.build import DOMAIN_BUILD_FORMAT, DOMAIN_BUILD_VERSION

__all__ = [
    "ARRIVAL_LAYOUTS",
    "BUNDLE_EVAPOTRANSPIRATION",
    "DEFAULT_SYNTHETIC_YEARS",
    "DOMAIN_BUILD_FORMAT",
    "DOMAIN_BUILD_VERSION",
    "GROW_QUALIFICATION",
    "REGIONAL_CANDIDATES",
    "REGIONAL_DEFAULT",
    "REGIONAL_FALLBACK",
    "REGIONAL_Z_STREAM",
    "STUDY_ARMS",
    "STUDY_LAYOUTS",
    "STUDY_RECIPE",
    "STUDY_RECIPE_FORMAT",
    "STUDY_RECIPE_VERSION",
    "Z_CRITICAL",
    "BundleGeometry",
    "DomainResult",
    "GrowSource",
    "ParentResult",
    "RegionalFamilySelection",
    "SlamSource",
    "StudyBundle",
    "StudyRecipe",
    "UncertaintyResult",
    "compose_study_recipe",
    "read_bundle_geometry",
    "read_study_bundle",
    "resolve_arrivals",
    "resolve_domain",
    "resolve_parent",
    "resolve_uncertainty",
    "select_regional_family",
    "study_catalog",
    "subbasin_axes",
]

GROW_QUALIFICATION = "unqualified"
"""The qualification label of a grown domain and of the regional parent read on it: GROW is an unqualified method,
refused without the opt-in (``domain.experimental``) and labelled so on every product it makes."""

REGIONAL_CANDIDATES = ("GLO", "GEV", "GNO", "PE3")
"""The three-parameter families Hosking and Wallis's Z chooses the regional growth curve among, by Hosking's abbreviation."""

REGIONAL_FALLBACK = "KappaFour"
"""The regional growth curve's family when no candidate is acceptable: the four-parameter kappa of the regional L-moments."""

REGIONAL_DEFAULT = "GEV"
"""The regional growth curve's family unless ``parent.regional_family`` states another: the GEV, the annual-maximum law of
a Poisson process of generalized Pareto exceedances (extreme value theory). Hosking and Wallis's Z is still computed on the
domain's sites and recorded as a report of misspecification; it never changes the family."""

Z_CRITICAL = 1.64
"""The largest acceptable ``|Z|``, Hosking and Wallis's 10% level (section 5.2.3)."""

REGIONAL_Z_STREAM = "stochastics.recipe.study.regional-z"
"""The named stream of ``sampling.rainfall.seed`` the regions simulated behind the regional parent's Z draw from."""

_FAMILY_TYPES = MappingProxyType({"GLO": "GeneralizedLogistic", "GEV": "GeneralizedExtremeValue", "GNO": "GeneralizedNormal",
                                  "PE3": "PearsonTypeIII", REGIONAL_FALLBACK: "KappaFour"})
"""Each regional family's RMC.Numerics ``UnivariateDistributionType`` member."""

ARRIVAL_LAYOUTS: Mapping[str, Callable[..., Any]] = MappingProxyType({
    "poisson": lay_poisson_years,
    "negative-binomial": lay_years,
    "binomial": lay_years,
    "empirical": lay_years,
    "water-year-coupled": lay_years,
    "block": lay_block_years,
    "whole": lay_whole_years,
})
"""The function of ``stochastics.recipe.sst`` that lays a recipe's events into synthetic years under each process (read-only).

``lay_poisson_years`` takes the rate; ``lay_years`` takes the model ``resolve_arrivals`` returns; ``lay_block_years`` keeps the
Poisson year count and puts each event in a year whose record water year is its storm's own; ``lay_whole_years`` lays a
recipe generated in ``whole_year_layout``'s storm order, each synthetic year one record water year holding every storm of it.
"""


def _options(options: Any) -> SstOptions:
    """Return the options, refusing anything else."""
    if not isinstance(options, SstOptions):
        raise TypeError(f"options must be an SstOptions; got {type(options).__name__}.")
    return options


def _json(record: Mapping[str, Any]) -> dict[str, Any]:
    """Return a record as plain JSON values, refusing a non-finite number."""
    return json.loads(json.dumps(record, allow_nan=False))


def _write_record(work_dir: Path | None, name: str, record: Mapping[str, Any]) -> Path | None:
    """Write a record as UTF-8 JSON with LF newlines under ``work_dir``; nothing without one."""
    if work_dir is None:
        return None
    path = work_dir / name
    path.write_text(json.dumps(record, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8", newline="\n")
    return path


def _work_dir(work_dir: Any) -> Path | None:
    """Return the work directory as a path, created when missing, or None."""
    if work_dir is None:
        return None
    if not isinstance(work_dir, (str, Path)):
        raise TypeError(f"work_dir must be a path or None; got {type(work_dir).__name__}.")
    path = Path(work_dir)
    path.mkdir(parents=True, exist_ok=True)
    return path


# -- domains ------------------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class SlamSource:
    """The daily rainfall record a SLAM domain is built from.

    Parameters
    ----------
    days : sequence
        The record's calendar days (``stochastics.domain.build_transposition_domains``'s ``days``).
    read_day : callable
        Called with a ``datetime64[D]`` day; returns an object with ``latitude``, ``longitude`` and ``rainrate``
        (``(24, rows, columns)``), such as ``stochastics.exports.rainyday.DailyRainfall``.
    """

    days: Sequence[Any]
    read_day: Callable[[np.datetime64], Any]


@dataclass(frozen=True)
class GrowSource:
    """The prepared inputs of a GROW domain: the placements against the hard barriers and the lattice sites' exceedance tables.

    Parameters
    ----------
    layout : stochastics.domain.grow.layout.Layout
        Every placement on the search grid, with its spill share against the buffered hard barriers of
        ``domain.grow.barriers`` (zero where the study states none).
    sites : stochastics.domain.grow.exceedances.Sites
        The lattice sites' tables at ``domain.grow.rate`` events a year (``exceedance_tables``).
    basin : str, optional
        The basin's name in the record. Default ``basin``.
    barrier : dict, optional
        The hard barrier's record entry (``layer``, ``field``, ``codes``, ``buffer_km`` and the shapely ``geometry``).
        Default None.
    soft_barrier : dict, optional
        The soft barrier's record entry, with the same keys. Default None.
    soft_spill : numpy.ndarray, optional
        Every placement's footprint share across the soft barriers. Default None, no soft barrier.
    ratio : numpy.ndarray, optional
        Every placement's (or site's) normalization ratio on the catalog's normal grid, 1 at the basin. Default None: with
        normalized depths no level and no ratio cap is read (``stochastics.domain.grow.similarity.surface``).
    normal_grid : dict, optional
        What the ratio was read on, for the record (``source``, ``grid``, ``statistic``). A ``grid`` of ``none`` says the
        catalog is not normalized, and the build then reads raw depths whatever ``domain.grow.normalized`` says. Default None.
    elevation_m : numpy.ndarray, optional
        Every placement's (or site's) mean footprint elevation. Default None, elevation is not compared.
    series : str, optional
        What each site's series is, for the record. Default empty.
    years : sequence of int, optional
        The first and last water years, for the record. Default empty.
    extra : mapping, optional
        Build settings the options do not hold (``sectors``).
    """

    layout: Any
    sites: Any
    basin: str = "basin"
    barrier: dict | None = None
    soft_barrier: dict | None = None
    soft_spill: np.ndarray | None = None
    ratio: np.ndarray | None = None
    normal_grid: Mapping[str, Any] | None = None
    elevation_m: np.ndarray | None = None
    series: str = ""
    years: Sequence[int] = ()
    extra: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, eq=False)
class DomainResult:
    """A resolved transposition domain.

    Parameters
    ----------
    method : str
        ``user``, ``slam`` or ``grow``.
    polygon : object
        The domain's outline: the study's polygon as given (``user``), the SLAM outline in longitude and latitude (shapely),
        or the union of the grown placements' footprints in the grid's coordinates (shapely).
    valid_placement_region : stochastics.geometry.placements.ValidPlacementRegion or None
        The grown domain's placements, exported from their indices; None for ``user`` and ``slam``, whose outline the runner
        rasterizes on its catalog grid.
    record : dict or None
        The ``stochastics.domain-build`` record of a built domain; None for ``user``.
    qualification : str or None, optional
        ``unqualified`` for a grown domain; None otherwise. Default None.
    regional : tuple of float or None, optional
        A grown domain's record-length-weighted regional ``(L-CV, t3, t4)`` of its sites' annual maxima (Hosking and
        Wallis's equation 4.3, ``stochastics.domain.grow.homogeneity.regional_ratios``), the regional parent's input. The growth
        curve ``resolve_parent`` fits to it (RMC.Numerics ``RegionalGrowthCurve``) is authoritative; the build record's
        ``parent.growth`` factors are the same GEV at three probabilities with their simulated bounds, a report of the
        build. Default None.
    site_maxima : numpy.ndarray or None, optional
        A grown domain's sites' annual maxima, ``(sites, years)``, NaN where a year holds no positive maximum: the sample
        ``regional`` comes from, and the region whose Z chooses the regional parent's family. Default None.
    run : object, optional
        The builder's own result (``TranspositionDomainRun`` or ``DomainBuild``). Default None.
    paths : dict, optional
        The files written to the work directory, by role (``record``, and ``domain`` for SLAM's GeoJSON). Default empty.
    """

    method: str
    polygon: Any
    valid_placement_region: Any
    record: dict | None
    qualification: str | None = None
    regional: tuple[float, float, float] | None = None
    site_maxima: np.ndarray | None = None
    run: Any = None
    paths: dict[str, Path] = field(default_factory=dict)


def _slam_domain(options: SstOptions, source: Any, watershed: Any, work_dir: Path | None) -> DomainResult:
    """Build the SLAM domain the options describe."""
    from stochastics.domain import Watershed, build_transposition_domains, read_watershed, write_domain_geojson

    slam = options.domain.slam
    if tuple(slam.statistics) != SLAM_STATISTICS:
        raise ValueError(f"domain.slam.statistics {list(slam.statistics)}: the SLAM builder tests all four L-moment statistics "
                         f"together; set domain.slam.statistics to {list(SLAM_STATISTICS)}.")
    if not isinstance(source, SlamSource):
        raise TypeError(f"aorc_source must be a SlamSource for domain.method slam; got {type(source).__name__}.")
    hours = options.critical_duration_hours
    if hours != math.floor(hours):
        raise ValueError(f"critical_duration_hours {hours:g}: a SLAM domain is built on whole hours.")
    if watershed is None:
        raise ValueError("watershed is required for domain.method slam: a Watershed, a GeoJSON mapping or a path.")
    basin = watershed if isinstance(watershed, Watershed) else read_watershed(watershed)
    value = slam.target_area_ratio if slam.mode == "SIM" else slam.significance
    run = build_transposition_domains(source.days, source.read_day, basin, duration_hours=int(hours), mode=slam.mode,
                                      values=[value], composite=slam.composite, season_start=slam.season_start,
                                      season_end=slam.season_end, trials=slam.trials, seed=slam.seed)
    domains = run.similarity if slam.mode == "SIM" else run.significance.domains
    domain = domains[0]
    if domain.geometry is None or domain.geometry.is_empty:
        raise ValueError(f"The SLAM {slam.mode} domain at {value:g} holds no placement; choose another "
                         f"domain.slam.{'target_area_ratio' if slam.mode == 'SIM' else 'significance'}.")
    import shapely

    record = _json({"format": DOMAIN_BUILD_FORMAT, "version": DOMAIN_BUILD_VERSION, "method": "slam",
                    "settings": slam.to_dict(), "duration_hours": int(hours), "run": run.metadata,
                    "watershed_area_km2": float(run.watershed_area_square_kilometres),
                    "domain": {**domain.properties, "outline": shapely.geometry.mapping(domain.geometry)}})
    paths: dict[str, Path] = {}
    if work_dir is not None:
        paths["domain"] = write_domain_geojson(work_dir / "domain.geojson", [domain], metadata=run.metadata)
        paths["record"] = _write_record(work_dir, "domain_build.json", record)
    return DomainResult("slam", domain.geometry, None, record, run=run, paths=paths)


def _grow_domain(options: SstOptions, source: Any, watershed: Any, work_dir: Path | None) -> DomainResult:
    """Build the GROW domain the options describe, with the regional ratios of its sites."""
    from stochastics.domain.grow import build as build_mod
    from stochastics.domain.grow import homogeneity
    from stochastics.domain.grow import layout as layout_mod
    from stochastics.domain.grow.exceedances import annual_maxima

    grow = options.domain.grow
    require_experimental("grow", bool(options.domain.experimental))
    if not isinstance(source, GrowSource):
        raise TypeError(f"aorc_source must be a GrowSource for domain.method grow; got {type(source).__name__}.")
    if watershed is None or not hasattr(watershed, "area"):
        raise ValueError("watershed is required for domain.method grow: the basin's shapely outline in the grid's metres.")
    rate = float(source.sites.rate)
    if abs(rate - grow.rate) > 1e-12 * grow.rate:
        raise ValueError(f"domain.grow.rate is {grow.rate:g} events a year, but the sites' tables keep {rate:g}; build the "
                         "tables at domain.grow.rate.")
    settings = grow.to_build_settings(**dict(source.extra))
    if source.normal_grid is not None and source.normal_grid.get("grid") == "none":
        settings = replace(settings, normalized=False)          # the catalog is not normalized: the level is read on raw depths
    result = build_mod.build(source.layout, source.sites, float(watershed.area) / 1e6, settings, ratio=source.ratio,
                             soft_spill=source.soft_spill, elevation_m=source.elevation_m)
    record = build_mod.record(result, source.layout, basin=source.basin, watershed=watershed, barrier=source.barrier,
                              soft_barrier=source.soft_barrier, series=source.series, years=source.years,
                              normal_grid=None if source.normal_grid is None else dict(source.normal_grid))
    record["qualification"] = GROW_QUALIFICATION
    record["experimental"] = True
    record = _json(record)
    sites = source.sites
    members = np.flatnonzero(result.keep[np.asarray(sites.placement, dtype=np.int64)])
    maxima = annual_maxima(sites.events[members], np.arange(sites.year_count))
    site_maxima = np.where(maxima > 0, maxima, np.nan)
    regional = homogeneity.regional_ratios(homogeneity.site_ratios(site_maxima))
    paths = {}
    written = _write_record(work_dir, "domain_build.json", record)
    if written is not None:
        paths["record"] = written
    return DomainResult("grow", layout_mod.union_polygon(source.layout, result.keep), result.region, record,
                        qualification=GROW_QUALIFICATION, regional=regional, site_maxima=site_maxima, run=result, paths=paths)


def resolve_domain(options: SstOptions, *, aorc_source: Any = None, watershed: Any = None, work_dir: Any = None,
                   polygon: Any = None) -> DomainResult:
    """Resolve ``domain.method`` to a transposition domain.

    Parameters
    ----------
    options : SstOptions
        The study's options.
    aorc_source : SlamSource or GrowSource, optional
        The record the domain is built from: a ``SlamSource`` for ``slam``, a ``GrowSource`` for ``grow``; unused for ``user``.
    watershed : object, optional
        The basin: for ``slam`` a ``stochastics.domain.Watershed`` or what ``read_watershed`` reads (a GeoJSON mapping or a
        path); for ``grow`` its shapely outline in the grid's metres, whose area is the basin area. Unused for ``user``.
    work_dir : str or pathlib.Path, optional
        Where a built domain's record (``domain_build.json``) and SLAM's domain GeoJSON (``domain.geojson``) are written;
        None writes nothing.
    polygon : object, optional
        The study's own domain polygon; required for ``user`` and refused otherwise.

    Returns
    -------
    DomainResult
        The domain.

    Raises
    ------
    TypeError
        If ``options`` is not an ``SstOptions`` or the source is not the method's.
    ValueError
        If an input the method needs is missing or does not match the options, or the built domain is empty.
    """
    options = _options(options)
    method = options.domain.method
    if method == "user":
        if polygon is None:
            raise ValueError("domain.method user needs polygon, the study's own domain.")
        return DomainResult("user", polygon, None, None)
    if polygon is not None:
        raise ValueError(f"polygon is given, but domain.method is {method}; the domain is built, not supplied.")
    directory = _work_dir(work_dir)
    if method == "slam":
        return _slam_domain(options, aorc_source, watershed, directory)
    return _grow_domain(options, aorc_source, watershed, directory)


# -- arrivals -----------------------------------------------------------------------------------------------------

def resolve_arrivals(options: SstOptions, *, rate: float, record_counts: Any = None, storm_water_years: Any = None,
                     storm_depths: Any = None, water_years: Any = None, class_boundaries: Sequence[float] | None = None) -> Any:
    """Resolve ``arrivals.process`` to a count model whose mean is the declared rate.

    - ``poisson`` and ``block``: ``PoissonArrivals(rate)`` (``block`` keeps the Poisson count; its events go to their storms'
      own water years, ``ARRIVAL_LAYOUTS``).
    - ``negative-binomial`` and ``binomial``: the shape or the trials fitted to the record's per-year counts
      (``fit_arrival_model``), at the declared rate.
    - ``empirical``: the record's per-year counts thinned to the declared rate (``EmpiricalYearArrivals``).
    - ``whole``: no count model lays these years. ``lay_whole_years`` lays balanced cycles of whole record water years
      (``whole_year_layout``): each synthetic year is one record water year holding every storm of it once, with no draw
      and no rate. The model returned, the record's per-year counts unthinned (``EmpiricalYearArrivals`` at the record's
      mean count, which the rate must equal), only describes the law of those years' counts, for the annual link and the
      records; it is never sampled.
    - ``water-year-coupled``: the class shapes fitted to the storms' per-water-year class counts, at the declared rate. The
      declared rate scales every class by the same factor (the class masses are kept), so it assumes the thinning from
      the record's storms to the run's is uniform across depth classes.

    Each fitted model is rebuilt at the declared rate through ``arrival_model_from_provenance``, which checks the record
    against its hashes.

    Parameters
    ----------
    options : SstOptions
        The study's options.
    rate : float
        The declared (calibrated, counted or fixed) rate, storms a year, positive.
    record_counts : array_like, optional
        The record's storm count of each year, zero years included; counted from ``storm_water_years`` over ``water_years``
        when not given. Needed by every process but ``poisson`` and ``block``, the coupled one excepted. Refused together
        with ``storm_water_years``: the counts come from one source.
    storm_water_years : array_like, optional
        Each record storm's water year (``water_years_of`` its date).
    storm_depths : array_like, optional
        Each record storm's depth at the reference scale; the coupled process needs it.
    water_years : array_like, optional
        The record's complete water years, zero years included; the coupled process needs them (they are the initial-condition
        record's water years the layout draws).
    class_boundaries : sequence of float, optional
        The coupled process's ascending class lower boundaries at the reference scale. Default one class from the smallest
        storm depth, every storm coupled.

    Returns
    -------
    PoissonArrivals, NegativeBinomialArrivals, BinomialArrivals, EmpiricalYearArrivals or WaterYearCoupledArrivals
        The count model (``stochastics.transposition.arrivals``).

    Raises
    ------
    TypeError
        If ``options`` is not an ``SstOptions``.
    ValueError
        If the rate is not positive and finite, the record a process needs is missing, or the record cannot hold the rate.
    """
    from stochastics.transposition.arrivals import record_count_law, record_year_counts

    process = _options(options).arrivals.process
    if process == "block":
        process = "poisson"
    if process == "whole":
        if record_counts is not None and storm_water_years is not None:
            raise ValueError("record_counts and storm_water_years are both given; give one: the record's per-year counts, or "
                             "the storms' water years (with water_years) to count them.")
        counts = record_year_counts(record_counts, storm_water_years, water_years)
        if counts is None:
            raise ValueError("arrivals.process whole needs record_counts, the record's storm count of each year (or "
                             "storm_water_years with water_years to count them).")
        if isinstance(rate, bool) or not isinstance(rate, (int, float, np.floating)) or not math.isfinite(rate) or rate <= 0:
            raise ValueError(f"rate must be a positive finite number of storms a year; got {rate!r}.")
        mean = float(counts.mean())
        if abs(float(rate) - mean) > 1e-12 * mean:
            raise ValueError(f"arrivals.process whole lays whole record years, every storm kept: the rate must be the record's "
                             f"mean count {mean!r}; got {float(rate)!r}.")
        return record_count_law("empirical", rate, record_counts=counts)
    return record_count_law(process, rate, record_counts=record_counts, storm_water_years=storm_water_years,
                            storm_depths=storm_depths, water_years=water_years, class_boundaries=class_boundaries)


# -- parents ------------------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class RegionalFamilySelection:
    """The regional growth curve's family as Hosking and Wallis's goodness-of-fit measure chooses it.

    Parameters
    ----------
    family : str
        The chosen family: a candidate of ``REGIONAL_CANDIDATES``, or ``REGIONAL_FALLBACK``.
    z : dict of str to float
        ``Z^DIST`` of each candidate that could be fitted to the regional ratios, in ``REGIONAL_CANDIDATES`` order.
    acceptable : tuple of str
        The candidates with ``|Z|`` at most ``critical_value``, smallest ``|Z|`` first.
    unfitted : tuple of str
        The candidates without a ``Z`` (not fitted to the regional ratios), which are not acceptable.
    critical_value : float
        The largest acceptable ``|Z|``.
    """

    family: str
    z: dict[str, float]
    acceptable: tuple[str, ...]
    unfitted: tuple[str, ...]
    critical_value: float

    @property
    def rule(self) -> str:
        """The selection rule's name, ``hosking-wallis-z``."""
        return "hosking-wallis-z"

    def to_dict(self) -> dict[str, Any]:
        """Return the selection as a record.

        Returns
        -------
        dict
            ``rule``, ``family``, ``z``, ``acceptable``, ``unfitted`` and ``critical_value``.
        """
        return {"rule": self.rule, "family": self.family, "z": dict(self.z), "acceptable": list(self.acceptable),
                "unfitted": list(self.unfitted), "critical_value": self.critical_value}


def select_regional_family(z: Mapping[str, float], *, critical_value: float = Z_CRITICAL) -> RegionalFamilySelection:
    """Choose the regional growth curve's family from Hosking and Wallis's goodness-of-fit measure.

    Of GLO, GEV, GNO and PE3, a candidate is acceptable when ``|Z^DIST| <= critical_value`` (1.64, the 10% level), and the
    acceptable candidate with the smallest ``|Z|`` is chosen; when none is acceptable, the four-parameter kappa fitted to
    the regional L-moments is, the more general distribution Hosking and Wallis turn to when no three-parameter
    distribution fits (Hosking and Wallis, 1997, section 5.2). A candidate missing from ``z`` (one that could not be fitted
    to the regional ratios) is not acceptable. Ties keep ``REGIONAL_CANDIDATES`` order.

    Parameters
    ----------
    z : mapping of str to float
        ``Z^DIST`` by Hosking's abbreviation, for some or all of ``REGIONAL_CANDIDATES`` and no other family.
    critical_value : float, optional
        The largest acceptable ``|Z|``, positive and finite. Default ``Z_CRITICAL``.

    Returns
    -------
    RegionalFamilySelection
        The chosen family, the candidates' ``Z`` and the acceptable ones.

    Raises
    ------
    ValueError
        If ``z`` names a family outside the candidates or holds a value that is not finite, or ``critical_value`` is not
        positive and finite.

    References
    ----------
    Hosking, J. R. M., and Wallis, J. R. (1997). *Regional Frequency Analysis: An Approach Based on L-Moments*. Cambridge
    University Press. doi:10.1017/CBO9780511529443.

    Examples
    --------
    >>> select_regional_family({"GLO": 3.46, "GEV": -2.94, "GNO": -1.51, "PE3": -1.60}).family
    'GNO'
    """
    critical = float(critical_value)
    if not math.isfinite(critical) or critical <= 0.0:
        raise ValueError(f"critical_value must be positive and finite; got {critical_value!r}.")
    others = sorted(set(z) - set(REGIONAL_CANDIDATES))
    if others:
        raise ValueError(f"z names {others}, which are not candidates; the candidates are {list(REGIONAL_CANDIDATES)}.")
    values = {name: float(z[name]) for name in REGIONAL_CANDIDATES if name in z}
    bad = [name for name, value in values.items() if not math.isfinite(value)]
    if bad:
        raise ValueError(f"Z must be finite; {bad[0]} holds {values[bad[0]]!r}.")
    acceptable = tuple(sorted((name for name, value in values.items() if abs(value) <= critical),
                              key=lambda name: abs(values[name])))
    unfitted = tuple(name for name in REGIONAL_CANDIDATES if name not in values)
    return RegionalFamilySelection(acceptable[0] if acceptable else REGIONAL_FALLBACK, values, acceptable, unfitted, critical)


def _regional_selection(options: SstOptions, domain: DomainResult) -> tuple[str, dict[str, Any]]:
    """Return the regional family and its selection record: the GEV by default, stated, or (``auto``) chosen by Z.

    With the default GEV, Z is computed when the domain carries its site maxima and recorded as a report only
    (``report_only``); it does not change the family.
    """
    from stochastics.random import derive_seed
    from stochastics.domain.grow import homogeneity

    parent = options.parent
    if parent.regional_family is None:
        record: dict[str, Any] = {"rule": "gev-fixed", "family": REGIONAL_DEFAULT}
        if domain.site_maxima is not None:
            rainfall = options.sampling.rainfall
            simulation = parent.regional_simulation or "correlated"
            test = homogeneity.regional_test(domain.site_maxima, simulations=rainfall.homogeneity_simulations,
                                             correlated=simulation == "correlated",
                                             seed=derive_seed(rainfall.seed, REGIONAL_Z_STREAM), distributions=REGIONAL_CANDIDATES,
                                             on_unfitted="drop")
            record["report_only"] = {"z": {name: float(value) for name, value in test.z.items()},
                                     "gev_acceptable": bool("GEV" in test.z and abs(float(test.z["GEV"])) <= Z_CRITICAL),
                                     "critical_value": Z_CRITICAL, "simulation": simulation,
                                     "simulations": int(test.simulations), "simulated_parent": test.fallback,
                                     "seed": int(rainfall.seed), "stream": REGIONAL_Z_STREAM}
        return REGIONAL_DEFAULT, record
    if parent.regional_family != "auto":
        return parent.regional_family, {"rule": "stated", "family": parent.regional_family}
    if domain.site_maxima is None:
        raise ValueError("parent.regional_family auto chooses the family by Hosking and Wallis's Z on the grown domain's "
                         "sites, but the domain carries no site_maxima; resolve the domain with resolve_domain, or state "
                         f"parent.regional_family (one of {list(REGIONAL_CANDIDATES) + [REGIONAL_FALLBACK]}).")
    rainfall = options.sampling.rainfall
    simulation = parent.regional_simulation or "correlated"
    test = homogeneity.regional_test(domain.site_maxima, simulations=rainfall.homogeneity_simulations,
                                     correlated=simulation == "correlated",
                                     seed=derive_seed(rainfall.seed, REGIONAL_Z_STREAM), distributions=REGIONAL_CANDIDATES,
                                     on_unfitted="drop")
    selection = select_regional_family(test.z)
    sites = int(np.count_nonzero(homogeneity.site_ratios(domain.site_maxima).usable))
    return selection.family, {**selection.to_dict(), "simulation": simulation, "simulations": int(test.simulations),
                              "simulated_parent": test.fallback, "seed": int(rainfall.seed), "stream": REGIONAL_Z_STREAM,
                              "sites": sites}


def _basin_index(basin_index: Any, rainfall_curve: Any, depth_units: str) -> tuple[float, dict[str, Any]]:
    """Return the regional parent's index and its record: supplied, or the exact SST curve's mean annual maximum."""
    from stochastics.uncertainty.exact_curve import ExactRainfallFrequencyCurve

    record: dict[str, Any] = {}
    exact = None
    if rainfall_curve is not None:
        if not isinstance(rainfall_curve, ExactRainfallFrequencyCurve):
            raise TypeError(f"rainfall_curve must be an ExactRainfallFrequencyCurve; got {type(rainfall_curve).__name__}.")
        if rainfall_curve.depth_units != depth_units:
            raise ValueError(f"rainfall_curve is in {rainfall_curve.depth_units!r}, but depth_units is {depth_units!r}; the "
                             "index is not converted.")
        exact = rainfall_curve.annual_maximum_mean()
        record = {"basin_index_curve": rainfall_curve.fingerprint}
    if basin_index is not None:
        if isinstance(basin_index, bool) or not isinstance(basin_index, (int, float, np.floating)) \
                or not math.isfinite(float(basin_index)) or float(basin_index) <= 0:
            raise ValueError(f"basin_index must be a positive finite mean annual maximum; got {basin_index!r}.")
        record = {**record, **({} if exact is None else {"basin_index_exact": exact})}
        return float(basin_index), {"basin_index": float(basin_index), "basin_index_source": "supplied", **record}
    if exact is None:
        raise ValueError("parent.kind regional needs basin_index or rainfall_curve: a stated mean annual maximum, or the "
                         "study's exact SST rainfall curve whose mean annual maximum is the index.")
    if not exact > 0.0:
        raise ValueError(f"The SST curve's mean annual maximum is {exact!r}: the catalog holds no rainfall on the basin, so it "
                         "gives no index; state basin_index.")
    return exact, {"basin_index": exact, "basin_index_source": "exact-sst-curve", **record}


@dataclass(frozen=True, eq=False)
class ParentResult:
    """A resolved parent distribution.

    Parameters
    ----------
    kind : str
        ``user``, ``catalog-poisson-gpd``, ``catalog-pooled-gpd`` or ``regional``.
    definition : stochastics.sampling.parent.RainfallParentDefinition
        The parent law at the critical duration.
    annual : pynumerics.distributions.UnivariateDistribution
        Its annual-maximum distribution (a Poisson-GPD parent's GEV, Madsen et al. 1997).
    event : stochastics.sampling.parent.RainfallEventParent or None
        The event law resolved at the catalog's operative rate; None without a catalog, or for a fitted parent whose
        counted rate is not the catalog's operative rate. ``catalog-pooled-gpd`` resolves it at the catalog re-rated to
        the parent's counted rate (``BasinParentFit.rated_catalog``), which its recipes bind.
    record : dict
        The parent's record: the kind, the definition, the below-threshold rule and what the kind was read from. For
        ``regional`` it holds the regional ratios and the basin index of the growth curve this resolver fits, which is the
        authoritative regional parent; the GROW build record's ``parent.growth`` factors (the GEV at three probabilities
        with simulated bounds) are a report of the build and are not used here.
    qualification : str or None, optional
        ``unqualified`` for the regional parent of a grown domain; the fitted parent's ``QUALIFICATION_STATUS`` for
        ``catalog-poisson-gpd``; None otherwise. Default None.
    fit : stochastics.uncertainty.fitted_parent.RainfallParentRefit or stochastics.transposition.basin_parent.BasinParentFit, optional
        The source refit of ``catalog-poisson-gpd`` or the basin-parent fit of ``catalog-pooled-gpd``; None otherwise.
        Default None.
    """

    kind: str
    definition: Any
    annual: Any
    event: Any
    record: dict
    qualification: str | None = None
    fit: Any = None

    def quantile(self, aep: Any) -> Any:
        """Return the annual-maximum depth at annual exceedance probabilities.

        Parameters
        ----------
        aep : float or array_like
            Annual exceedance probabilities in (0, 1).

        Returns
        -------
        float or numpy.ndarray
            The depths, in the parent's depth units, through the distribution's array overload (one crossing).
        """
        probabilities = np.asarray(aep, dtype=np.float64)
        if not np.all((probabilities > 0.0) & (probabilities < 1.0)):
            raise ValueError(f"aep must lie strictly between 0 and 1; got {aep!r}.")
        if probabilities.ndim == 0:
            return float(self.annual.inverse_cdf(1.0 - float(probabilities)))
        values = np.asarray(self.annual.inverse_cdf(np.ascontiguousarray(1.0 - probabilities.ravel())), dtype=np.float64)
        return values.reshape(probabilities.shape)


_DEFAULT_MAGNITUDES = "the source basin-average depth of each catalog storm (CatalogStorm.source_basin_average_depth)"
"""The magnitude definition recorded when the fitted parent reads the catalog's own storm depths."""


def _catalog_magnitudes(catalog: Any, magnitudes: Any) -> tuple[np.ndarray, str]:
    """Return one finite non-negative magnitude per catalog storm and where they came from, or refuse them."""
    storms = catalog.storms
    given = magnitudes is not None
    values = (np.asarray(magnitudes, dtype=np.float64).ravel() if given
              else np.array([storm.source_basin_average_depth for storm in storms], dtype=np.float64))
    name = "magnitudes" if given else "the catalog's source basin-average depths"
    if values.size != len(storms):
        raise ValueError(f"magnitudes must hold one depth per catalog storm ({len(storms)}); got {values.size}.")
    bad = np.flatnonzero(~(np.isfinite(values) & (values >= 0.0)))
    if bad.size:
        raise ValueError(f"{name} must be finite and non-negative; storm {int(bad[0])} holds {values[bad[0]]!r}.")
    return values, ("supplied" if given else _DEFAULT_MAGNITUDES)


def _fitted_parent(options: SstOptions, catalog: Any, magnitudes: Any, depth_units: str, history: Any, assumptions: Any,
                   source_identity: str | None, magnitude_definition: str | None, hit_probability: float) -> Any:
    """Return the fixed-threshold fitted parent of the catalog's original storms, refusing what it cannot fit; with its
    threshold's score-test selection (None for a stated threshold)."""
    from stochastics.recipe.options import SCORE_TEST
    from stochastics.uncertainty.fitted_parent import FixedThresholdRainfallParent

    parent = options.parent
    require_experimental("fitted-parent", bool(parent.experimental))
    if parent.threshold is None:
        raise ValueError("parent.kind catalog-poisson-gpd needs parent.threshold: a stated strict-exceedance threshold, or "
                         "score-test with parent.threshold_candidates.")
    missing = [name for name, value in (("catalog", catalog), ("history", history), ("assumptions", assumptions),
                                        ("source_identity", source_identity)) if value is None]
    if missing:
        raise ValueError(f"parent.kind catalog-poisson-gpd needs {', '.join(missing)}: the original catalog, its complete-year "
                         "observation history, the declared observation law and the archive identity.")
    if catalog.arrival_rate_source != "record_count":
        raise ValueError(f"parent.kind catalog-poisson-gpd counts the original storms over the observed years; the catalog's "
                         f"rate is {catalog.arrival_rate_source}, not its record count. Fit the parent on the catalog before "
                         "its rate is calibrated or stated.")
    if catalog.has_selection_weights:
        raise ValueError("parent.kind catalog-poisson-gpd fits original storms as observations; a selection-weighted catalog's "
                         "storms are draws of the weighted law. Fit the parent on the unweighted catalog.")
    values, source = _catalog_magnitudes(catalog, magnitudes)
    if magnitudes is not None and magnitude_definition is None:
        raise ValueError("magnitude_definition is required with supplied magnitudes: name the scalar and its provenance.")
    definition = magnitude_definition or f"{_DEFAULT_MAGNITUDES}, in {depth_units}"
    threshold, selection = parent.threshold, None
    if threshold == SCORE_TEST:
        selection = _score_test_threshold(catalog, history, values, parent.threshold_candidates, depth_units)
        threshold = selection.threshold
    fitted = FixedThresholdRainfallParent(catalog, history, values, threshold, source_identity, definition, depth_units,
                                          hit_probability, assumptions, experimental=True)
    return fitted, source, definition, selection


def _score_test_threshold(catalog: Any, history: Any, values: Any, candidates: Any, depth_units: str) -> Any:
    """Return the score-test choice of the fitted parent's threshold among the candidates, the storms blocked by their
    complete observed year (empty years included), or refuse a storm outside those years or a test no candidate passes."""
    from stochastics.transposition.threshold import score_test_threshold

    years = {year: i for i, year in enumerate(history.complete_years)}
    blocks = []
    for index, storm in enumerate(catalog.storms):
        year = history.year_of_ticks(storm.storm_date_ticks)
        if year not in years:
            raise ValueError(f"parent.threshold score-test blocks the storms by their complete observed year; storm {index} falls "
                             f"in {year}, which the history does not hold as a complete year.")
        blocks.append(years[year])
    selection = score_test_threshold(values, blocks, candidates, bin_width=0.01, block_count=len(years))
    if selection.threshold is None:
        path = ", ".join(f"{u:g} (p {p:.3g})" for u, p in selection.path)
        raise ValueError(f"parent.threshold score-test: no candidate reaches p {selection.line:g} ({path}); add higher candidates "
                         f"in {depth_units}, or state the threshold.")
    return selection


def resolve_parent(options: SstOptions, *, catalog: Any, domain: DomainResult | None, basin_index: float | None = None,
                   rainfall_curve: Any = None, magnitudes: Any = None, depth_units: str = "in", history: Any = None,
                   assumptions: Any = None, source_identity: str | None = None, magnitude_definition: str | None = None,
                   hit_probability: float = 1.0, kernels: Any = None) -> ParentResult | None:
    """Resolve ``parent.kind`` to a parent distribution.

    - ``none``: None, the nonparametric run.
    - ``user``: the stated distribution, an annual family (``RainfallParentDefinition.annual_distribution``) or a GPD over a
      threshold at its rate (``RainfallParentDefinition.pot_gpd``, whose rate must equal the catalog's operative rate).
    - ``catalog-poisson-gpd``: the fixed-threshold fitted parent of the catalog's original storms
      (``stochastics.uncertainty.fitted_parent.FixedThresholdRainfallParent``): the storms strictly above
      ``parent.threshold``, a GPD at that known location by Numerics' two sample L-moments, and the rate ``N / n`` over the
      complete observed years of ``history``, thinned once by ``hit_probability``. Its source refit becomes a
      ``RainfallParentDefinition.pot_gpd`` at that rate, whose annual law is its GEV. The method fails its coverage checks:
      it is refused without ``parent.experimental``, and with a catalog whose rate is calibrated or stated, or whose
      storms carry selection weights, besides everything the fitted parent itself refuses.
    - ``catalog-pooled-gpd``: the basin-average parent of the catalog's pooled (storm, placement) pairs
      (``stochastics.transposition.basin_parent.fit_basin_parent`` on ``kernels`` at the critical duration): a weighted
      GPD of the pairs above ``parent.threshold`` (stated, or the score test over ``parent.threshold_candidates``) at
      the counted rate ``lambda = R * S(u)``, pooled or, with ``parent.season`` ``seasonal``, the two-season Coles point
      process split at ``parent.change_points`` when they are stated. Its definition is the fit's (``BasinParentFit.definition``), its annual law the GEV of the Poisson-GPD map
      or the seasons' ``CompetingRisks`` maximum, and its event law is resolved at the catalog re-rated to ``lambda``.
      The weighted fits are a temporary stopgap until RMC.Numerics 2.4 provides them.
    - ``regional``: the grown domain's regional growth curve times the basin index, labelled ``unqualified`` (GROW is not
      yet qualified). The family is the GEV (``REGIONAL_DEFAULT``, the family GROW reports its growth factors in),
      with Hosking and Wallis's Z on the domain's sites recorded as a report of misspecification only; a stated
      ``parent.regional_family`` replaces it, and ``auto`` chooses by Z (``select_regional_family``: the acceptable GLO,
      GEV, GNO or PE3 with the smallest ``|Z|``, else the kappa). The regions behind Z draw ``sampling.rainfall.homogeneity_simulations`` times from stream ``REGIONAL_Z_STREAM`` of
      ``sampling.rainfall.seed``, correlated as the sites are unless ``parent.regional_simulation`` is ``independent``.
      The annual law is that family fitted by L-moments to ``(index, index L-CV, t3, t4)`` of the domain's
      record-length-weighted regional ratios, which is the index times RMC.Numerics ``RegionalGrowthCurve`` (mean 1).
      The index is the exact SST curve's mean annual maximum (``ExactRainfallFrequencyCurve.annual_maximum_mean``) unless
      ``basin_index`` states it. This curve is the regional parent; the GROW build record's ``parent.growth`` factors
      are a report of the build. The record holds the family, its selection (every Z, the acceptable families, the
      rule, the simulations and the stream) and the index with its source.

    Parameters
    ----------
    options : SstOptions
        The study's options.
    catalog : stochastics.catalog.StormCatalog or None
        The run's catalog; the event law is resolved at its operative rate. ``catalog-poisson-gpd`` needs the original
        catalog at its record-count rate; without a catalog the other kinds return no event law.
    domain : DomainResult or None
        The resolved domain; ``regional`` needs a grown one.
    basin_index : float, optional
        ``regional``: a stated index, the basin's mean annual-maximum basin-average depth at the critical duration, in
        ``depth_units``; it overrides ``rainfall_curve``'s, which the record then keeps beside it.
    rainfall_curve : stochastics.uncertainty.exact_curve.ExactRainfallFrequencyCurve, optional
        ``regional``: the study's exact SST rainfall curve of the basin at the critical duration, under the study's
        normalization and in ``depth_units``; its mean annual maximum is the index. ``regional`` needs it or
        ``basin_index``.
    magnitudes : array_like, optional
        ``catalog-poisson-gpd``: one finite non-negative scalar per catalog storm, in ``depth_units``, with its
        ``magnitude_definition``. Default each storm's source basin-average depth, which must then be finite and
        non-negative; the record names the source.
    depth_units : str, optional
        The depth units the parent and the magnitudes are declared in (no conversion is performed). Default ``in``.
    history : stochastics.catalog.observation.CatalogObservationHistory, optional
        ``catalog-poisson-gpd``: the full observation history, empty years and declared gaps included.
    assumptions : stochastics.uncertainty.fitted_parent.RainfallParentObservationAssumptions, optional
        ``catalog-poisson-gpd``: the declared observation and marked-Poisson law.
    source_identity : str, optional
        ``catalog-poisson-gpd``: the original archive identity, matching the history's complete years.
    magnitude_definition : str, optional
        ``catalog-poisson-gpd``: the scalar metric and its provenance; required with supplied ``magnitudes``.
    hit_probability : float, optional
        ``catalog-poisson-gpd``: the fixed thinning of the domain count rate to the basin, in [0, 1]. Default 1.
    kernels : stochastics.transposition.kernels.ResponseKernels or stochastics.transposition.depth_table.TranspositionDepthTable, optional
        ``catalog-pooled-gpd``: the prepared kernels of ``catalog`` (or their depth table at the critical duration), whose
        pairs the parent is fitted to, at the study's normalization.

    Returns
    -------
    ParentResult or None
        The parent, or None for ``none``.

    Raises
    ------
    TypeError
        If ``options`` is not an ``SstOptions``.
    ValueError
        If an input the kind needs is missing (the fitted parent's catalog, history, assumptions, source identity or
        threshold included) or invalid, the fitted parent is not opted in, its catalog is not fit to it or
        its source refit is unavailable, ``regional`` is asked of a domain that was not grown, has no index, chooses its
        family by Z without the domain's sites, or its family cannot be fitted to the regional ratios.

    Notes
    -----
    The threshold of ``catalog-poisson-gpd`` is stated, or chosen by the blocked score test of a changing GPD shape
    (``parent.threshold: score-test`` over ``parent.threshold_candidates``; ``stochastics.transposition.threshold``) on the
    storms' magnitudes counted at 0.01 of their units, blocked by complete observed year. The selection and its path are
    recorded under ``threshold_selection``.
    """
    from pynumerics.distributions import GeneralizedExtremeValue, create_distribution

    from stochastics.sampling.parent import RainfallParentDefinition
    from stochastics.transposition.rate import gev_from_poisson_gpd

    options = _options(options)
    parent = options.parent
    if parent.kind == "none":
        return None
    hours = options.critical_duration_hours
    extra: dict[str, Any] = {}
    qualification = None
    fit = None
    event = None
    if parent.kind == "user":
        user = parent.user
        if user.form == "annual":
            annual = create_distribution(user.family, list(user.parameters))
            definition = RainfallParentDefinition.annual_distribution(annual, hours, depth_units)
        else:
            definition = RainfallParentDefinition.pot_gpd(user.threshold, user.scale, user.shape, user.rate, hours, depth_units)
            location, scale, shape = gev_from_poisson_gpd(user.rate, user.threshold, user.scale, user.shape)
            annual = GeneralizedExtremeValue(location, scale, -shape)
        event = definition.resolve(catalog) if catalog is not None else None
    elif parent.kind == "catalog-pooled-gpd":
        from stochastics.transposition.basin_parent import fit_basin_parent

        if catalog is None or kernels is None:
            raise ValueError("parent.kind catalog-pooled-gpd needs catalog and kernels: the pooled (storm, placement) pairs "
                             "of the catalog's prepared kernels are fitted.")
        if parent.threshold is None:
            raise ValueError("parent.kind catalog-pooled-gpd needs parent.threshold: a stated strict-exceedance threshold, or "
                             "score-test with parent.threshold_candidates.")
        fit = fit_basin_parent(kernels, threshold=parent.threshold, candidates=parent.threshold_candidates,
                               depth_units=depth_units, season=parent.season or "pooled",
                               change_points=parent.change_points,
                               # A whole-block depth table (blocks no longer than the critical duration) carries no duration.
                               critical_duration_hours=None if getattr(kernels, "critical_duration_hours", hours) is None else hours)
        definition = fit.definition()
        annual = fit.annual_distribution()
        event = definition.resolve(fit.rated_catalog(catalog))
        extra = {"threshold": fit.threshold, "arrival_rate": fit.rate, "storm_rate": fit.operative_storm_rate,
                 "depth_units": depth_units, "season": fit.season, "basin_parent": fit.to_dict()}
        if fit.selection is not None:
            extra["threshold_selection"] = fit.selection
    elif parent.kind == "catalog-poisson-gpd":
        if catalog is None:
            raise ValueError("parent.kind catalog-poisson-gpd needs catalog, the original storm catalog it is fitted to.")
        fitted, source, magnitude_text, selection = _fitted_parent(options, catalog, magnitudes, depth_units, history, assumptions,
                                                        source_identity, magnitude_definition, hit_probability)
        fit = fitted.source_fit
        if not fit.is_available:
            raise ValueError(f"The fixed-threshold parent's source refit is unavailable ({fit.status}); no parent is resolved.")
        rate = float(fit.effective_arrival_rate)
        definition = RainfallParentDefinition.pot_gpd(fit.threshold, fit.scale, fit.shape, rate, hours, depth_units)
        location, gev_scale, gev_shape = (float(v) for v in fit.copy_gev_parameters())
        annual = GeneralizedExtremeValue(location, gev_scale, -gev_shape)
        operative = float(catalog.operative_arrival_rate)
        if abs(rate / operative - 1.0) <= 1e-12:
            event = definition.resolve(catalog)
        qualification = fitted.qualification_status
        extra = {"threshold": float(fit.threshold), "storms": int(fit.storm_count), "years": int(fit.observation_year_count),
                 "hit_probability": float(fitted.hit_probability), "arrival_rate": rate, "magnitudes": source,
                 "magnitude_definition": magnitude_text, "depth_units": depth_units, "experimental": True,
                 "status": fit.status, "fingerprint": fit.fingerprint}
        if selection is not None:
            extra["threshold_selection"] = selection.to_dict()
    else:
        if domain is None or domain.method != "grow" or domain.regional is None:
            method = None if domain is None else domain.method
            raise ValueError(f"parent.kind regional reads the grown domain's growth curve, so it needs domain.method grow; the "
                             f"domain given is {method!r}.")
        index, index_record = _basin_index(basin_index, rainfall_curve, depth_units)
        family, selection = _regional_selection(options, domain)
        l_cv, t3, t4 = (float(v) for v in domain.regional)
        annual = create_distribution(_FAMILY_TYPES[family])
        try:
            annual.set_parameters(annual.parameters_from_linear_moments([index, index * l_cv, t3, t4]))
        except (ValueError, ArithmeticError) as error:
            raise ValueError(f"The {family} cannot be fitted to the regional ratios (L-CV {l_cv:g}, t3 {t3:g}, t4 {t4:g}): "
                             f"{error} State another parent.regional_family.") from error
        if not annual.parameters_valid:
            raise ValueError(f"The {family} fitted to the regional ratios (L-CV {l_cv:g}, t3 {t3:g}, t4 {t4:g}) has invalid "
                             f"parameters {annual.parameters.tolist()}; state another parent.regional_family.")
        definition = RainfallParentDefinition.annual_distribution(annual, hours, depth_units)
        event = definition.resolve(catalog) if catalog is not None else None
        qualification = GROW_QUALIFICATION
        extra = {**index_record, "distribution": family, "family_selection": selection,
                 "regional": {"l_cv": l_cv, "t3": t3, "t4": t4}, "experimental": True}
    record = _json({"kind": parent.kind, "below_threshold": parent.below_threshold, "definition": definition.to_dict(),
                    **extra, **({"qualification": qualification} if qualification else {})})
    return ParentResult(parent.kind, definition, annual, event, record, qualification, fit)


# -- uncertainty --------------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class UncertaintyResult:
    """A resolved uncertainty method.

    Parameters
    ----------
    method : str
        ``order-statistics``, ``bootstrap`` or ``jackknife``.
    experimental : bool
        Whether the caller opted in to an experimental method; the products record it.
    qualification : str
        The ``QUALIFICATION_STATUS`` of the method's estimator.
    """

    method: str
    experimental: bool
    qualification: str

    @property
    def record(self) -> dict[str, Any]:
        """The method's record: ``method``, ``experimental`` and ``qualification``."""
        return {"method": self.method, "experimental": self.experimental, "qualification": self.qualification}


def resolve_uncertainty(options: SstOptions) -> UncertaintyResult:
    """Resolve ``uncertainty.method``, refusing an experimental method without ``uncertainty.experimental``.

    Parameters
    ----------
    options : SstOptions
        The study's options.

    Returns
    -------
    UncertaintyResult
        The method, the opt-in and the estimator's qualification.

    Raises
    ------
    TypeError
        If ``options`` is not an ``SstOptions``.
    ValueError
        If the method is experimental and the options do not opt in.
    """
    from stochastics.postprocess.uncertainty.beta import BETA_QUALIFICATION_STATUS
    from stochastics.postprocess.uncertainty.rate import RATE_QUALIFICATION_STATUS
    from stochastics.uncertainty.bootstrap import CompleteYearRainfallBootstrap
    from stochastics.uncertainty.jackknife import CircularYearRainfallJackknife

    settings = _options(options).uncertainty
    if settings.method == "storm-rate" and _options(options).arrivals.process == "water-year-coupled":
        raise ValueError("The storm-rate interval (uncertainty.method's default) reads the curve's storm rate, which the water-year-coupled "
                         "count law does not hold apart from its classes; state uncertainty.method annual-beta or bootstrap for this study.")
    experimental = bool(settings.experimental)
    require_experimental(settings.method, experimental)
    # The annual-beta band (order-statistics, its earlier name) is the annual-scale Beta; the event-scale Beta class is a
    # research reference only. The storm-rate interval is graded on AEP 0.95 to 0.05 by the coverage cards.
    status = {"storm-rate": RATE_QUALIFICATION_STATUS, "annual-beta": BETA_QUALIFICATION_STATUS, "order-statistics": BETA_QUALIFICATION_STATUS,
              "bootstrap": CompleteYearRainfallBootstrap.QUALIFICATION_STATUS,
              "jackknife": CircularYearRainfallJackknife.QUALIFICATION_STATUS}[settings.method]
    return UncertaintyResult(settings.method, experimental, status)


# -- the study recipe: a study's products composed into a routed recipe ------------------------------------------------

STUDY_RECIPE = "study_recipe"
"""The manifest ``configuration`` member a composed study recipe carries (contracts Section 51)."""

STUDY_RECIPE_FORMAT = "stochastics.recipe.study-recipe"
"""The format identifier of the ``configuration.study_recipe`` record."""

STUDY_RECIPE_VERSION = "1.0"
"""The version of the ``configuration.study_recipe`` record this package writes."""

STUDY_ARMS = ("sop-v1", "sop-v2", "sop-v2plus")
"""The FFRD SST arms: SOP v1 (non-seasonal top storms at a fixed rate), SOP v2 (seasonal storm groups at the counted
rate, temperature with a lapse rate where the study estimated one) and SOP v2+ (a study under ``sampling.design``
``parametric``: the pooled-GPD parent's magnitudes on the catalog's patterns, as its ``parametric.json`` records)."""

PARAMETRIC_GENERATORS = ("generate_sst_poisson_years", "generate_sst_fixed_quota")
"""The generators a study's ``parametric.json`` may name (its ``layout.generator``): Poisson years, or annual strata."""

STUDY_LAYOUTS = ("naive", "importance")
"""The layouts of one arm's law: naive Monte Carlo over synthetic years, or importance sampling (the site mixture)."""

DEFAULT_SYNTHETIC_YEARS = 2000
"""The naive layout's synthetic years when the caller names none (the FFRD baseline)."""

BUNDLE_EVAPOTRANSPIRATION = "bundle"
"""``compose_study_recipe``'s default ``evapotranspiration``: the study's own ``temperature.pet``."""

_RECIPE_RECORD = "recipe.json"
_NORMALIZED_RECORD = "normalized_catalog.json"
_PARAMETRIC_RECORD = "parametric.json"
_PARAMETRIC_KEYS = ("parent", "design", "fit_identity", "layout", "recipe_fingerprint")
_LAPSE_TABLE = "met_lapse_rate.csv"
_GEOMETRY = "geometry.npz"
_TABLE_FOLDERS = (Path("out") / "rainfall", Path("tables"), Path("."))
_LAPSE_CSV_TOLERANCE = 5.5e-8
"""How far ``met_lapse_rate.csv``'s four-decimal K/km rates may lie from the exact rates, in K/m."""


def _sha256(path: Path) -> str:
    """Return a file's SHA-256, read in blocks."""
    import hashlib

    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 24), b""):
            digest.update(block)
    return digest.hexdigest()


def _commented_rows(path: Path) -> list[dict[str, str]]:
    """Return a CSV table's rows, skipping its ``#`` comment lines."""
    import csv

    lines = [line for line in path.read_text("utf-8-sig").splitlines() if line and not line.startswith("#")]
    return list(csv.DictReader(lines))


@dataclass(frozen=True)
class BundleGeometry:
    """The study's basin geometry on the catalog grid (``geometry.npz``).

    Parameters
    ----------
    names : tuple of str
        The sub-basin names, in the study's order.
    watershed : stochastics.geometry.CellWeightMask
        The watershed mask.
    region : stochastics.geometry.ValidPlacementRegion
        The valid placements: the watershed's in the domain, or a grown domain's own placements.
    sub_basins : tuple of stochastics.geometry.CellWeightMask
        One mask per name.
    watershed_record : stochastics.recipe.watershed.WatershedRecord or None, optional
        The study's watershed file (its name, SHA-256 and CRS), which ``compose_study_recipe`` writes as the recipe's
        ``configuration.watershed``; None for a geometry written without it.
    """

    names: tuple[str, ...]
    watershed: Any
    region: Any
    sub_basins: tuple[Any, ...]
    watershed_record: Any = None


def read_bundle_geometry(path: str | Path, grid: Any) -> BundleGeometry:
    """Read a study's ``geometry.npz`` into masks and the placement region on the catalog grid.

    Parameters
    ----------
    path : str or pathlib.Path
        The ``geometry.npz`` the study's geometry step wrote: ``names``, and ``<key>_cells``, ``<key>_weights`` and
        ``<key>_area`` for ``watershed``, ``domain``, ``region_watershed`` and each ``sub<i>``; a grown domain's
        ``placement_rows`` and ``placement_columns`` where it has them; and, optionally, the study's watershed record
        (``watershed_name``, ``watershed_sha256``, ``watershed_crs``, all three or none).
    grid : stochastics.geometry.Grid
        The catalog grid.

    Returns
    -------
    BundleGeometry
        The geometry, its region as the study's own measure reads it.

    Raises
    ------
    ValueError
        If a member is missing, a sub-basin name repeats or is ``basin``, or the watershed record is partial or
        malformed.
    """
    from stochastics.geometry import CellWeightMask, ValidPlacementRegion, valid_placements

    with np.load(Path(path)) as data:
        members = set(data.files)

        def mask(key: str) -> Any:
            for suffix in ("cells", "weights", "area"):
                if f"{key}_{suffix}" not in members:
                    raise ValueError(f"{path}: the geometry lacks {key}_{suffix}.")
            return CellWeightMask(grid, data[f"{key}_cells"], data[f"{key}_weights"], float(data[f"{key}_area"][0]))

        if "names" not in members:
            raise ValueError(f"{path}: the geometry lacks its sub-basin names.")
        names = tuple(str(n) for n in data["names"])
        if len(set(names)) != len(names) or "basin" in names:
            raise ValueError(f"{path}: the sub-basin names must be distinct and none may be 'basin'; got {list(names)}.")
        watershed = mask("watershed")
        if "placement_rows" in members:
            for key in ("placement_columns", "region_watershed_cells"):
                if key not in members:
                    raise ValueError(f"{path}: the geometry holds placement_rows but lacks {key}.")
            rows = data["placement_rows"].astype(np.int64)
            columns = data["placement_columns"].astype(np.int64)
            anchor_row, anchor_column = divmod(int(np.min(data["region_watershed_cells"])), grid.columns)
            flat = (anchor_row + rows) * grid.columns + anchor_column + columns
            region = ValidPlacementRegion(grid, np.sort(flat), anchor_row, anchor_column, 1e-12)
        else:
            region = valid_placements(mask("region_watershed"), mask("domain"))
        subs = tuple(mask(f"sub{i}") for i in range(len(names)))
        try:
            record = WatershedRecord.from_arrays(data)
        except (ValueError, TableError) as error:
            raise ValueError(f"{path}: {error}") from error
    return BundleGeometry(names, watershed, region, subs, record)


@dataclass(frozen=True)
class StudyBundle:
    """A study arm's products, loaded: what ``compose_study_recipe`` composes a routed recipe from.

    Parameters
    ----------
    catalog : stochastics.catalog.StormCatalog
        The normalized catalog as written (its own rate, no selection weights).
    temperature : stochastics.catalog.temperature.CatalogTemperature or None
        Its daily-mean temperature blocks, or None for a blob without temperature.
    options : stochastics.recipe.options.SstOptions
        The study's options as its recipe record states them (``SstOptions.from_record``).
    arrival_rate : float
        The rate the study resolved, storms a year (``recipe.json``'s ``arrival_rate``).
    storm_weights : numpy.ndarray or None
        The seasonal storm weights, one per catalog storm in order, or None under the non-seasonal law.
    lapse_rate : stochastics.geometry.elevation.LapseRate or None
        The study's lapse rate, or None when it estimated none.
    elevation : stochastics.geometry.elevation.ElevationGrid or None
        The terrain on the catalog grid, given with ``lapse_rate``.
    geometry : BundleGeometry
        The basin geometry.
    files : Mapping of str to str
        Each file read, by its path relative to the bundle root, to its SHA-256 (the blob to
        ``content_fingerprint:<its header's fingerprint>``).
    root : pathlib.Path or None, optional
        The bundle folder.
    normal_grid_name : str, optional
        The study's normal grid (``recipe.json``'s ``normal_grid``, for example ``aorc-mean`` or ``atlas14-100``).
    normalization : stochastics.normalization.isopercentile.IsopercentileNormalization, optional
        The record of the catalog's normalization (``normalized_catalog.json``'s ``normalization``).
    normal_grid : stochastics.normalization.isopercentile.NormalGrid, optional
        The grid the catalog was divided by (``normal-grid/<normal_grid_name>.npz``), its fingerprint the record's:
        what an exporter hands a model that applies the ratio itself (``hms_bias_grid``).
    parametric : Mapping, optional
        A parametric study's ``<tables>/parametric.json`` (contracts Section 58): its parent, design, fit identity and
        layout, which the SOP v2+ arm restores. None for a study of another design.
    """

    catalog: Any
    temperature: Any
    options: SstOptions
    arrival_rate: float
    storm_weights: np.ndarray | None
    lapse_rate: Any
    elevation: Any
    geometry: BundleGeometry
    files: Mapping[str, str]
    root: Path | None = None
    normal_grid_name: str = ""
    normalization: Any = None
    normal_grid: Any = None
    parametric: Mapping[str, Any] | None = None

    @property
    def arm(self) -> str:
        """The arm the study ran: ``sop-v2plus``, ``sop-v2`` or ``sop-v1``.

        ``sop-v2plus`` under the parametric design, else ``sop-v2`` under the seasonal storm law and ``sop-v1``
        otherwise.
        """
        if self.options.sampling.design == "parametric":
            return "sop-v2plus"
        return "sop-v2" if self.options.storm_sampling.law == "seasonal" else "sop-v1"


def _key(path: Path, root: Path) -> str:
    """Return a bundle file's key: its path relative to the (resolved) bundle root, or ``outside/<name>`` outside it.

    A key never holds a machine's absolute path, so one bundle composed on two machines records the same keys.
    """
    resolved = path.resolve()
    return resolved.relative_to(root).as_posix() if resolved.is_relative_to(root) else f"outside/{resolved.name}"


def _unnormalized(folder: Path) -> bool:
    """Return whether a tables folder's recipe resolves no normal grid (the catalog is then its own normalized blob)."""
    try:
        return json.loads((folder / _RECIPE_RECORD).read_text("utf-8")).get("normal_grid") == "none"
    except (ValueError, AttributeError):
        return False


def _tables_folder(root: Path, tables: Any) -> Path:
    """Return the folder holding the study's tables, refusing one without its recipe and catalog records."""
    if tables is not None:
        folder = (Path(tables) if Path(tables).is_absolute() else root / tables).resolve()
        if not folder.is_relative_to(root):
            raise ValueError(f"The tables folder {folder} lies outside the bundle {root}.")
        candidates = [folder]
    else:
        candidates = [root / sub for sub in _TABLE_FOLDERS]
    for folder in candidates:
        if (folder / _RECIPE_RECORD).is_file() and ((folder / _NORMALIZED_RECORD).is_file() or _unnormalized(folder)):
            return folder
    for folder in candidates:
        if (folder / _RECIPE_RECORD).is_file():
            raise FileNotFoundError(f"{folder} holds {_RECIPE_RECORD} but no {_NORMALIZED_RECORD}: the study's normalized "
                                    "catalog step has not run, so the bundle has no normalized catalog.")
    raise FileNotFoundError(f"No folder of {root} ({', '.join(str(c) for c in candidates)}) holds {_RECIPE_RECORD} and "
                            f"{_NORMALIZED_RECORD}.")


def _only(folder: Path, pattern: str, what: str) -> Path | None:
    """Return the one file of a folder matching a pattern, None for none, refusing several."""
    found = sorted(folder.glob(pattern)) if folder.is_dir() else []
    if len(found) > 1:
        raise ValueError(f"{folder} holds {len(found)} {what} files ({[p.name for p in found]}); keep the study's one.")
    return found[0] if found else None


def _read_lapse(tables: Path, root: Path, files: dict[str, str]) -> tuple[Any, Any]:
    """Return the study's lapse rate and elevation grid, or (None, None) when it estimated no lapse rate."""
    from stochastics.geometry.elevation import ElevationGrid, LapseRate

    table = tables / _LAPSE_TABLE
    if not table.is_file():
        return None, None
    elevation_path = _only(root / "elevation", "elevation-*.npz", "elevation")
    if elevation_path is None:
        raise FileNotFoundError(f"The study estimated a lapse rate ({table}) but {root / 'elevation'} holds no elevation grid.")
    rows = _commented_rows(table)
    if [int(r["month"]) for r in rows] != list(range(1, 13)):
        raise ValueError(f"{table} must list the twelve months in order.")
    tabled = [float(r["rate_K_per_km"]) / 1000.0 for r in rows]
    filled = tuple(int(r["month"]) for r in rows if r.get("source") == "filled")
    # The study keeps every estimate it made under its own cache key (a rerun on rebuilt temperature adds one); the
    # table is the one its last met step used, so the exact rates are the estimate that agrees with it.
    candidates = sorted((root / "elevation").glob("lapse-*.json"))
    agreeing = []
    for path in candidates:
        estimate = LapseRate.from_dict(json.loads(path.read_text("utf-8")))
        rates = np.asarray(estimate.rate_for_months(np.arange(1, 13)), dtype=np.float64)
        if estimate.method != "none" and float(np.max(np.abs(rates - np.asarray(tabled)))) <= _LAPSE_CSV_TOLERANCE:
            agreeing.append((path, estimate))
    if candidates and not agreeing:
        raise ValueError(f"{[path.name for path in candidates]} and {_LAPSE_TABLE} state different lapse rates.")
    if len({estimate for _, estimate in agreeing}) > 1:
        raise ValueError(f"{[path.name for path, _ in agreeing]} all agree with {_LAPSE_TABLE} to its four decimals but "
                         "differ from each other; keep the study's one.")
    if agreeing:
        exact_path, lapse = agreeing[0]
        files[_key(exact_path, root)] = _sha256(exact_path)
    else:
        lapse = LapseRate.monthly(tabled, units="K/m", filled_months=filled)
    files[_key(table, root)] = _sha256(table)
    files[_key(elevation_path, root)] = _sha256(elevation_path)
    return lapse, ElevationGrid.load(elevation_path)


def _normal_grid(root: Path, name: Any, record: Any, grid: Any, files: dict[str, str]) -> Any:
    """Return the normal grid the catalog was divided by, refusing one whose fingerprint is not the record's."""
    from stochastics.normalization.isopercentile import NormalGrid

    path = root / "normal-grid" / f"{name}.npz"
    if not isinstance(name, str) or not name or not path.is_file():
        raise FileNotFoundError(f"The bundle needs the normal grid the catalog was divided by, {path}.")
    with np.load(path) as data:
        if "values" not in data.files:
            raise ValueError(f"{path} holds no 'values' array.")
        values = np.asarray(data["values"], dtype=np.float64)
    normal = NormalGrid(grid, values, record.duration_hours, record.annual_exceedance_probability,
                        record.normal_grid_units, source=record.normal_grid_source,
                        source_file_sha256=record.normal_grid_file_sha256, statistic=record.statistic)
    if normal.fingerprint != record.normal_grid_fingerprint:
        raise ValueError(f"{path.name} has fingerprint {normal.fingerprint[:12]}; the normalization record names "
                         f"{record.normal_grid_fingerprint[:12]}: it is not the grid the catalog was divided by.")
    files[_key(path, root)] = _sha256(path)
    return normal


def _storm_weights(table: Path, catalog: Any) -> np.ndarray:
    """Return a seasonal weight table's weights, refusing one that does not list the catalog's storms in order."""
    rows = _commented_rows(table)
    if [int(r["storm_index"]) for r in rows] != list(range(len(catalog.storms))):
        raise ValueError(f"{table.name} must list every one of the catalog's {len(catalog.storms)} storms in order.")
    if [r["storm_date"] for r in rows] != [storm.storm_date.strftime("%Y-%m-%d") for storm in catalog.storms]:
        raise ValueError(f"{table.name} lists other storm dates than the catalog's.")
    return np.array([float(r["weight"]) for r in rows], dtype=np.float64)


def read_study_bundle(path: str | Path, *, tables: str | Path | None = None) -> StudyBundle:
    """Load a study arm's products for ``compose_study_recipe``, checking each against the others.

    The bundle is the study arm's folder (contracts Section 50): ``<tables>/recipe.json`` (the resolved recipe and its
    rate), ``<tables>/normalized_catalog.json`` and the normalized blob it names (under ``catalog/``, or in the
    record's ``folder``; a study that normalizes by no grid has neither, and its catalog is ``recipe.json``'s),
    ``<tables>/storm_weights_<grid>.csv`` under the seasonal law, ``<tables>/met_lapse_rate.csv`` with
    ``elevation/elevation-<hash>.npz`` (and ``elevation/lapse-<hash>.json``, the exact rates) where the study estimated
    a lapse rate, ``normal-grid/<normal_grid>.npz`` (the grid the catalog was divided by) and ``geometry.npz``.
    ``<tables>`` is ``out/rainfall``, ``tables`` or the folder itself, the first holding both records.

    Parameters
    ----------
    path : str or pathlib.Path
        The bundle folder.
    tables : str or pathlib.Path, optional
        The tables folder, absolute or relative to ``path``; found as above by default.

    Returns
    -------
    StudyBundle
        The loaded products and each file's SHA-256 (the blob's is its header's content fingerprint: hashing a
        multi-gigabyte blob would read all of it, and its load checks that fingerprint).

    Raises
    ------
    FileNotFoundError
        If a file the study's recipe needs is missing.
    ValueError
        If the blob is not the one ``normalized_catalog.json`` records, the normalization record is malformed or the
        normal grid is not the one it names, the weights do not list every storm in order, the lapse tables disagree,
        the elevation lies on another grid, or the geometry is malformed.
    """
    from stochastics.catalog.blob import load_blob, read_blob_header
    from stochastics.catalog.temperature import CatalogTemperature
    from stochastics.normalization.isopercentile import IsopercentileNormalization

    if not Path(path).is_dir():
        raise FileNotFoundError(f"The bundle folder {path} does not exist.")
    root = Path(path).resolve()
    folder = _tables_folder(root, tables)
    files: dict[str, str] = {}
    resolved = json.loads((folder / _RECIPE_RECORD).read_text("utf-8"))
    files[_key(folder / _RECIPE_RECORD, root)] = _sha256(folder / _RECIPE_RECORD)
    if not isinstance(resolved, Mapping) or "recipe" not in resolved or "arrival_rate" not in resolved:
        raise ValueError(f"{folder / _RECIPE_RECORD} is not a resolved recipe record (recipe, arrival_rate).")
    options = SstOptions.from_record(resolved["recipe"])
    rate = resolved["arrival_rate"]
    if isinstance(rate, bool) or not isinstance(rate, (int, float)) or not math.isfinite(rate) or rate <= 0:
        raise ValueError(f"{_RECIPE_RECORD}: arrival_rate must be a positive number of storms a year; got {rate!r}.")
    grid_name = resolved.get("normal_grid")
    if not isinstance(grid_name, str) or not grid_name:
        raise ValueError(f"{folder / _RECIPE_RECORD} resolves no normal grid (normal_grid).")
    normalization = None
    if grid_name == "none":
        # The study normalizes by no grid: the catalog it names is its own normalized blob, and there is no record.
        blob = root / "catalog" / str(resolved.get("catalog", ""))
        if not resolved.get("catalog") or not blob.is_file():
            raise FileNotFoundError(f"The catalog {blob} that {_RECIPE_RECORD} names does not exist.")
        header = read_blob_header(blob)
    else:
        normalized = json.loads((folder / _NORMALIZED_RECORD).read_text("utf-8"))
        files[_key(folder / _NORMALIZED_RECORD, root)] = _sha256(folder / _NORMALIZED_RECORD)
        if not isinstance(normalized, Mapping) or not normalized.get("catalog"):
            raise ValueError(f"{folder / _NORMALIZED_RECORD} names no normalized catalog.")
        # The study step writes the blob beside its source catalog (``folder`` null) or to its overflow folder.
        home = root / normalized["folder"] if normalized.get("folder") else root / "catalog"  # absolute stays absolute
        blob = home / str(normalized["catalog"])
        if not blob.is_file():
            raise FileNotFoundError(f"The normalized blob {blob} that {_NORMALIZED_RECORD} names does not exist.")
        if normalized.get("normal_grid") != grid_name:
            raise ValueError(f"{_NORMALIZED_RECORD} normalizes to {normalized.get('normal_grid')!r}; {_RECIPE_RECORD} "
                             f"resolves {grid_name!r}.")
        header = read_blob_header(blob)
        if not isinstance(normalized.get("normalization"), Mapping):
            raise ValueError(f"{folder / _NORMALIZED_RECORD} holds no normalization record.")
        normalization = IsopercentileNormalization.from_dict(normalized["normalization"])
        if header.content_fingerprint != normalization.normalized_catalog_fingerprint:
            raise ValueError(f"{blob.name} has content fingerprint {header.content_fingerprint[:12]}; "
                             f"{_NORMALIZED_RECORD} records {normalization.normalized_catalog_fingerprint[:12]}.")
    files[_key(blob, root)] = f"content_fingerprint:{header.content_fingerprint}"
    catalog, _, _ = load_blob(blob, mapped=True, verified_fingerprint=header.content_fingerprint)
    temperature = None if header.temperature is None else CatalogTemperature.from_blob(
        blob, verified_fingerprint=header.temperature.fingerprint)
    weights = None
    if options.storm_sampling.law == "seasonal":
        table = folder / (resolved.get("storm_weights") or f"storm_weights_{resolved.get('normal_grid')}.csv")
        if not table.is_file():
            raise FileNotFoundError(f"The seasonal storm law needs {table}.")
        weights = _storm_weights(table, catalog)
        files[_key(table, root)] = _sha256(table)
    lapse, elevation = _read_lapse(folder, root, files)
    if elevation is not None and elevation.grid != catalog.grid:
        raise ValueError("The elevation grid does not lie on the catalog's grid.")
    geometry_path = root / _GEOMETRY
    if not geometry_path.is_file():
        raise FileNotFoundError(f"The bundle needs {geometry_path}.")
    files[_GEOMETRY] = _sha256(geometry_path)
    geometry = read_bundle_geometry(geometry_path, catalog.grid)
    normal = None if normalization is None else _normal_grid(root, grid_name, normalization, catalog.grid, files)
    parametric = _read_parametric(folder, root, files) if options.sampling.design == "parametric" else None
    return StudyBundle(catalog, temperature, options, float(rate), weights, lapse, elevation, geometry,
                       MappingProxyType(dict(sorted(files.items()))), root, grid_name, normalization, normal, parametric)


def _read_parametric(folder: Path, root: Path, files: dict[str, str]) -> dict[str, Any]:
    """Return a parametric study's ``parametric.json`` (contracts Section 58), its hash recorded among the files."""
    path = folder / _PARAMETRIC_RECORD
    if not path.is_file():
        raise FileNotFoundError(f"A study under sampling.design parametric needs {path}, its parametric step's record; "
                                "run the study's parametric step.")
    document = json.loads(path.read_text("utf-8"))
    missing = [key for key in _PARAMETRIC_KEYS if not isinstance(document, Mapping) or key not in document]
    if missing:
        raise ValueError(f"{path} lacks {missing}; it is not a parametric step's record of this package.")
    files[_key(path, root)] = _sha256(path)
    return document


@dataclass(frozen=True)
class StudyRecipe:
    """A composed study recipe.

    Parameters
    ----------
    recipe : stochastics.recipe.model.Recipe
        The recipe to write (``stochastics.recipe.parquet.write_recipe``): the naive layout's, or the importance
        layout's with its importance weights.
    routed : stochastics.recipe.model.Recipe
        What a holder routes: the naive recipe itself, or the importance recipe's routing view
        (``stochastics.recipe.importance.routing_recipe``).
    record : dict
        The ``configuration.study_recipe`` record the recipe carries (contracts Section 51).
    """

    recipe: Any
    routed: Any
    record: dict[str, Any]


def subbasin_axes(catalog: Any, geometry: BundleGeometry, table: Any, *, method: str = "fft") -> dict[str, np.ndarray]:
    """Return the site mixture's severity axes: the basin's and each sub-basin's depth of every pair of the basin table.

    Each sub-basin is its own watershed over the basin's placement region; its critical-duration pair table is built
    (``TranspositionDepthTable.create``), read in the basin table's pair order and released before the next.

    Parameters
    ----------
    catalog : stochastics.catalog.StormCatalog
        The catalog of the basin table.
    geometry : BundleGeometry
        The sub-basins and the placement region.
    table : stochastics.transposition.depth_table.TranspositionDepthTable
        The basin's critical-duration pair table.
    method : {"fft", "exact"}, default "fft"
        How each sub-basin's table is evaluated.

    Returns
    -------
    dict
        ``basin`` (the table's depths) and one array per sub-basin name, in the table's pair order; a sub-basin whose
        mask is the watershed's (a basin studied whole) adds none.

    Raises
    ------
    ValueError
        If a sub-basin's table lacks a basin pair.
    """
    from stochastics.transposition.depth_table import TranspositionDepthTable
    from stochastics.transposition.kernels import ResponseKernels

    duration = table.critical_duration_hours
    storms = np.asarray(table.storm_indices, dtype=np.int64)
    places = np.asarray(table.placement_indices, dtype=np.int64)
    axes = {"basin": np.asarray(table.depths)}
    watershed = geometry.watershed
    inside = np.zeros(watershed.grid.rows * watershed.grid.columns, dtype=bool)
    inside[watershed.cell_indices] = True
    for name, mask in zip(geometry.names, geometry.sub_basins, strict=True):
        if np.array_equal(mask.cell_indices, watershed.cell_indices) and np.array_equal(mask.weights, watershed.weights):
            continue  # a basin studied whole: its one "sub-basin" is the watershed, the basin axis already
        if not inside[mask.cell_indices].all():
            # A sub-basin layer not clipped to the watershed: the axis reads the part inside it, so the sub-basin has a
            # depth at every basin placement (its cells outside could fall off the grid where the basin's do not).
            mask = mask.restrict(inside)
        kernels = ResponseKernels(catalog, mask, geometry.region).prepare()
        sub = TranspositionDepthTable.create(kernels, duration, method=method)
        sub_places = np.asarray(sub.placement_indices, dtype=np.int64)
        # A smaller mask is covered at more placements than the basin; the pairs only it holds are not read.
        width = int(max(places.max(initial=0), sub_places.max(initial=0))) + 1
        keys = storms * width + places
        sub_keys = np.asarray(sub.storm_indices, dtype=np.int64) * width + sub_places
        order = np.argsort(sub_keys, kind="stable")
        position = np.minimum(np.searchsorted(sub_keys[order], keys), max(sub_keys.size - 1, 0))
        if sub_keys.size == 0 or not bool(np.all(sub_keys[order][position] == keys)):
            raise ValueError(f"Sub-basin {name!r}: some basin pairs have no depth on it.")
        axes[name] = np.asarray(sub.depths)[order][position]
        del kernels, sub
    return axes


def _with_record(recipe: Any, record: Mapping[str, Any]) -> Any:
    """Return the recipe with ``configuration.study_recipe`` set; its events are unchanged."""
    from dataclasses import replace

    from stochastics.recipe.model import Recipe

    manifest = recipe.manifest
    configuration = {**dict(manifest.configuration), STUDY_RECIPE: _json(record)}
    return Recipe(manifest=replace(manifest, configuration=configuration, chunks=(), members={}), chunks=recipe.chunks,
                  realizations=recipe.realizations, strata=recipe.strata, chains=recipe.chains, patterns=recipe.patterns,
                  units=recipe.units, slots=recipe.slots, secondary_patterns=recipe.secondary_patterns)


def _whole_count(value: Any, name: str) -> int:
    """Return a positive whole count, refusing anything else."""
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < 1:
        raise ValueError(f"{name} must be a whole number, at least 1; got {value!r}.")
    return int(value)


def study_catalog(bundle: StudyBundle, unit_system: str) -> Any:
    """Return the catalog of a bundle's law: weighted by season, re-rated to the study's rate, its temperature attached.

    Parameters
    ----------
    bundle : StudyBundle
        The bundle.
    unit_system : {"USCustomary", "Metric"}
        The unit system the temperature is attached in (the recipe grid's).

    Returns
    -------
    stochastics.catalog.StormCatalog
        Under the seasonal law first ``with_selection_weights`` of the study's storm weights (the study's rate is that
        law's), then ``with_arrival_rate`` (source ``user_specified`` for a fixed rate, ``calibrated`` for a counted or
        calibrated one), then ``CatalogTemperature.attach`` when the blob carries temperature.
    """
    catalog = _law_catalog(bundle)
    if bundle.temperature is not None:
        catalog = bundle.temperature.attach(catalog, unit_system)
    return catalog


def _law_catalog(bundle: StudyBundle) -> Any:
    """Return the bundle's catalog at its law and rate, without its temperature: the catalog a parametric study fits."""
    kind = bundle.options.arrivals.rate
    catalog = bundle.catalog
    if bundle.storm_weights is not None:
        # The study's rate is the seasonal law's, so the law is set before the rate (the catalog refuses the reverse).
        catalog = catalog.with_selection_weights(bundle.storm_weights, "study storm_weights: the seasonal storm law")
    return catalog.with_arrival_rate(bundle.arrival_rate, "user_specified" if kind == "fixed" else "calibrated")


def _site_design(importance_design: Any, catalog: Any, geometry: BundleGeometry, kernels: Any, duration: float,
                 axes: Mapping[str, Any] | None, method: str) -> Any:
    """Return the importance layout's site-mixture design over the basin's pair table."""
    from stochastics.sampling.site_mixture import SiteMixture
    from stochastics.transposition.depth_table import TranspositionDepthTable
    from stochastics.transposition.importance import SiteMixtureDesign

    if isinstance(importance_design, SiteMixtureDesign):
        if axes is not None:
            raise ValueError("importance_axes builds a design; a SiteMixtureDesign given whole already holds its axes.")
        return importance_design
    if importance_design is not None and not isinstance(importance_design, Mapping):
        raise TypeError(f"importance_design must be a SiteMixtureDesign or its document; got {type(importance_design).__name__}.")
    basin = kernels
    if not kernels.validate_sub_basin_partition()[0]:
        # A sub-basin layer not clipped to the watershed does not partition it, which the pair table refuses. The basin
        # table reads the watershed alone (its binding is the watershed's and region's), so it is the table of the
        # watershed as its own one mask; each sub-basin's axis is its own table (subbasin_axes).
        from stochastics.transposition.kernels import ResponseKernels

        basin = ResponseKernels(catalog, geometry.watershed, geometry.region, [geometry.watershed]).prepare()
    table = TranspositionDepthTable.create(basin, duration, method=method)
    if axes is None:
        axes = subbasin_axes(catalog, geometry, table, method=method)
    else:
        axes = {"basin": np.asarray(table.depths), **{str(k): v for k, v in axes.items() if k != "basin"}}
    if importance_design is None:
        return SiteMixtureDesign(SiteMixture.build(table.nominal_probabilities, axes), table)
    named = set(((importance_design.get("mixture") or {}).get("axes") or {}))
    return SiteMixtureDesign.from_dict(importance_design, table, {k: v for k, v in axes.items() if k in named})


def _starting_states(recipe: Any, catalog: Any, options: SstOptions, layout: str, record: Any,
                     declarations: Any, settings: Mapping[str, Any] | None, master_seed: int) -> tuple[Any, dict[str, Any]]:
    """Return the recipe with its starting states drawn as the study's options say, and the draw's record."""
    from stochastics.recipe.cells import cell_years, lay_cells
    from stochastics.recipe.initial_conditions import BASIN_STATE_COLUMN, add_initial_conditions, record_water_years

    ic = options.initial_conditions
    if ic.mode == "fixed":
        raise ValueError("The study's initial_conditions.mode is fixed: it draws no starting state, so give no state record.")
    chosen = dict(settings or {})
    reserved = {"master_seed", "declarations", "cell_years"} & set(chosen)
    if reserved:
        raise ValueError(f"state_settings may not set {sorted(reserved)}: the composer sets them.")
    per_year = chosen.pop("per_year", ic.mode == "per-year")
    if not isinstance(per_year, bool):
        raise ValueError(f"state_settings['per_year'] must be True or False; got {per_year!r}.")
    # A basin-date record (basin_state_record) holds dates only: the events gain their dates and no state column, and
    # its window is the storm's calendar month unless another is asked (its one column is no wetness to fit a kernel).
    basin_states = [column.name for column in record.columns] == [BASIN_STATE_COLUMN]
    if basin_states:
        chosen.setdefault("columns", ())
        chosen.setdefault("mode", "season")
    water_years = record_water_years(record)
    if per_year and water_years.size == 0:
        raise ValueError("One water year per synthetic year needs a state record holding complete water years; this one "
                         "holds none. Give a complete daily record, or draw per event (state_settings per_year False).")
    chosen.setdefault("mode", ic.window)
    if ic.half_width_days is not None:
        chosen.setdefault("half_width", ic.half_width_days)
    if ic.state_pool.pool != "all-days" and "state_pool" not in chosen:
        raise ValueError(f"The study's state pool is {ic.state_pool.pool!r}; build it (stochastics.recipe.state_pools) and "
                         "give it as state_settings['state_pool'].")
    cells = None
    if layout == "importance" and per_year:
        recipe = lay_cells(recipe, water_years=water_years)
        cells = cell_years(recipe)
    recipe = add_initial_conditions(recipe, catalog, record, declarations=declarations, per_year=per_year,
                                    cell_years=cells, master_seed=master_seed, **chosen)
    return recipe, {"record_fingerprint": record.fingerprint, "basin_states": basin_states, "per_year": per_year,
                    "mode": chosen["mode"], "cells": cells is not None}


def _parametric_events(bundle: StudyBundle, grid: Any, years: int | None, events: int | None, master_seed: int,
                       slots: Any, model_configuration_hash: str | None) -> tuple[Any, Any, dict]:
    """Return the SOP v2+ arm's events, the re-rated catalog they were drawn from, and the record of the restored fit.

    The catalog is the study step's: the bundle's at its law and rate, without its temperature (``_law_catalog``),
    which the arm co-transposes after the draw as the other arms do.

    The study's ``parametric.json`` is restored, not refitted: its design (``ParametricTranspositionDesign.from_dict``)
    and its parent's rate, once the catalog and the critical-duration pair table are shown to be the ones the fit ran
    on (``fit_identity``). The masks are the study step's: the sub-basins, or the watershed alone when they do not
    partition it. The recorded generator then draws the events at the caller's grid, count and seed.
    """
    from stochastics.recipe.sst import generate_sst_fixed_quota, generate_sst_poisson_years
    from stochastics.transposition.designs import ParametricTranspositionDesign
    from stochastics.transposition.kernels import ResponseKernels

    document, options = bundle.parametric, bundle.options
    catalog = _law_catalog(bundle)
    identity, layout, parent = document["fit_identity"], document["layout"], document["parent"]
    generator, scope = layout.get("generator"), layout.get("scope")
    if generator not in PARAMETRIC_GENERATORS or (scope == "poisson") != (generator == PARAMETRIC_GENERATORS[0]):
        raise ValueError(f"{_PARAMETRIC_RECORD} lays its events with {generator!r} under scope {scope!r}; the arm "
                         f"composes {PARAMETRIC_GENERATORS[0]} (scope poisson) or {PARAMETRIC_GENERATORS[1]} (annual).")
    geometry = bundle.geometry
    masks = list(geometry.sub_basins)
    valid, messages = ResponseKernels(catalog, geometry.watershed, geometry.region, masks).validate()
    if not valid and any("partition" in message for message in messages):
        masks = [geometry.watershed]  # the study step draws the basin alone when the sub-basins do not tile it
    kernels = ResponseKernels(catalog, geometry.watershed, geometry.region, masks).prepare()
    design = ParametricTranspositionDesign.from_dict(document["design"])
    drift = _parametric_drift(document, options, catalog, kernels, design)
    if drift:
        raise ValueError(f"The bundle's {_PARAMETRIC_RECORD} was not fitted on this bundle: {', '.join(drift)} differ "
                         "from its record. Rerun the study's parametric step.")
    rated_catalog = catalog.with_arrival_rate(float(parent["arrival_rate"]), "user_specified")
    rated = kernels.with_catalog(rated_catalog)
    common = {"grid": grid, "master_seed": master_seed, "below_threshold": layout["below_threshold"],
              "storm_rate": float(layout["storm_rate"]), "slots": slots,
              "model_configuration_hash": model_configuration_hash}
    if scope == "poisson":
        if events is not None:
            raise ValueError("The study's parametric events lie in Poisson years; give years, not events.")
        years = int(layout["years"]) if years is None else years
        recipe = generate_sst_poisson_years(design, rated_catalog, rated, years=years, **common)
    else:
        if years is not None:
            raise ValueError("The study's parametric events lie in annual strata; give events, not years.")
        bins = int(layout["bins"])
        if events is None:
            per = int(layout["events_per_stratum"])
        else:
            per, rest = divmod(_whole_count(events, "events"), bins)
            if per < 1 or rest:
                raise ValueError(f"The study's {bins} annual strata take a whole number of events per stratum: a "
                                 f"positive multiple of {bins}; got {events}.")
        recipe = generate_sst_fixed_quota(design, rated_catalog, rated, events_per_stratum=per,
                                          weight_scope="fixed-quota-annual", **common)
    record = {"design": design.to_dict(), "generator": generator, "scope": scope, "fit_identity": dict(identity),
              "parent": {"kind": parent.get("kind"), "arrival_rate": float(parent["arrival_rate"]),
                         "threshold": parent.get("threshold")},
              "masks": "sub-basins" if len(masks) == len(geometry.sub_basins) and masks == list(geometry.sub_basins)
              else "watershed", "study_recipe_fingerprint": document["recipe_fingerprint"]}
    return recipe, rated_catalog, record


def _parametric_drift(document: Mapping[str, Any], options: SstOptions, catalog: Any, kernels: Any,
                      design: Any) -> list[str]:
    """Return what differs between a ``parametric.json`` and the bundle and study it is read with, by name."""
    from stochastics.recipe.options import PARAMETRIC_BINS
    from stochastics.transposition.depth_table import context_fingerprint

    identity, layout, parent = document["fit_identity"], document["layout"], document["parent"]
    basin = parent.get("basin_parent")
    basin = basin if isinstance(basin, Mapping) else {}
    sampling, chosen = options.sampling, options.parent
    annual = sampling.scope is None
    stated = chosen.threshold != "score-test"
    definition = (document["design"].get("parent") or {})
    checks = (
        ("the catalog's content fingerprint",
         catalog.content_fingerprint == identity.get("catalog_content_fingerprint")),
        ("the catalog's operative arrival rate",
         float(catalog.operative_arrival_rate) == identity.get("catalog_operative_arrival_rate")),
        ("the critical-duration pair table", context_fingerprint(
            kernels, float(options.critical_duration_hours), method="fft") == identity.get("pair_table_context_fingerprint")),
        ("the parent's fit", bool(basin)),
        ("the parent's fitted catalog", basin.get("catalog_fingerprint") == catalog.content_fingerprint),
        ("the parent's kind", parent.get("kind") == chosen.kind == "catalog-pooled-gpd"),
        ("the threshold's source", identity.get("threshold_source") == ("stated" if stated else "score-test")),
        ("the parent's threshold", not stated or (chosen.threshold is not None
                                                 and float(chosen.threshold) == parent.get("threshold"))),
        ("the parent's season", chosen.season is None or chosen.season == parent.get("season")),
        ("the parent's change points", chosen.change_points is None
         or list(chosen.change_points) == list(basin.get("change_points") or [])),
        ("the parent's rate", definition.get("reference_arrival_rate", parent.get("arrival_rate"))
         == parent.get("arrival_rate")),
        ("the rule below the threshold", layout.get("below_threshold") == chosen.below_threshold),
        ("the sampling scope", layout.get("scope") == ("annual" if annual else "poisson")),
        ("the sampling bins", not annual or layout.get("bins") == (sampling.bins or PARAMETRIC_BINS)),
        ("the sampling count", (layout.get("events_per_stratum") == sampling.count // (sampling.bins or PARAMETRIC_BINS))
         if annual else layout.get("years") == sampling.count),
        ("the sampling seed", layout.get("master_seed") == sampling.seed),
        ("the design's pattern pairing", (document["design"].get("pattern_pairing"),
                                          document["design"].get("pattern_neighbours"))
         == (sampling.pattern_pairing or "knn", sampling.pattern_neighbours or 50)),
        ("the design's pattern floor", document["design"].get("minimum_pattern_depth")
         == basin.get("minimum_pattern_depth", float("nan"))),
        ("the design's document", json.loads(json.dumps(design.to_dict())) == document["design"]),
    )
    return [name for name, ok in checks if not ok]


def _refuse_per_year_states(options: SstOptions, state_record: Any, settings: Mapping[str, Any] | None) -> None:
    """Refuse one record water year per synthetic year for annual strata, which lay no synthetic years."""
    if state_record is not None and dict(settings or {}).get("per_year", options.initial_conditions.mode == "per-year"):
        raise ValueError("The study's parametric events lie in annual strata, which hold no synthetic years to give a "
                         "water year each; draw the states per event (state_settings per_year False).")


def compose_study_recipe(bundle: StudyBundle | str | Path, *, layout: str, grid: Any, master_seed: int,
                         years: int | None = None, events: int | None = None, arm: str | None = None,
                         state_record: Any = None, state_declarations: Sequence[Mapping[str, Any]] | None = None,
                         state_settings: Mapping[str, Any] | None = None, importance_design: Any = None,
                         importance_axes: Mapping[str, Any] | None = None, depth_method: str = "fft",
                         slots: Any = None, model_configuration_hash: str | None = None,
                         evapotranspiration: str | None = BUNDLE_EVAPOTRANSPIRATION) -> StudyRecipe:
    """Compose a study arm's products into a routed storm-transposition recipe, in one of two layouts of its law.

    Every sampling decision is a package function's, in this order (contracts Section 51):

    1. **Catalog** (``study_catalog``): the normalized catalog at the study's rate, its temperature attached, weighted
       by the study's storm weights under the seasonal law. Both layouts of an arm share it, so they sample one law.
    2. **Events.** ``naive``: the uniform design's ``round(rate * years)`` events (or the ``events`` asked;
       ``generate_sst_fixed_quota``). ``importance``: ``events`` draws of the site-mixture design
       (``SiteMixtureDesign``) over the critical-duration pair table, one severity axis per sub-basin and one for the
       basin, each event weighted by its likelihood ratio.
    3. **Temperature**, when the catalog carries it: its co-transposition (``with_temperature``); under SOP v2 with
       the study's lapse rate and elevation grid, under SOP v1 never adjusted. Then the naive layout's events are laid
       over ``max(1, round(events / rate))`` Poisson synthetic years (``lay_poisson_years``), which is ``years`` when
       the rate exceeds one storm a year (the record gives the count laid).
    4. **Starting states**, with a state record (``add_initial_conditions``), as the study's ``initial_conditions``
       say: one record water year per synthetic year (``per-year``; the importance layout then lays its events over
       the record's water-year cells, ``lay_cells``, and reads each cell's own year), or per event. A basin-date record
       (``basin_state_record``: the dates of a model's basin files) gives each event its ``resampled_date`` alone,
       in the storm's calendar month by default; the caller adds the basin files by date (``stochastics.recipe.basin_files.add_basin_files``). Without a state record no
       date is drawn: each event starts from its storm's own date.
    5. The composition's record, ``configuration.study_recipe``, on the recipe and its routed view; and, when the
       bundle's geometry records the study's watershed, ``configuration.watershed`` (its file's name, SHA-256 and
       CRS, ``stochastics.recipe.watershed``), which changes no decision.

    Parameters
    ----------
    bundle : StudyBundle or str or pathlib.Path
        The loaded bundle (``read_study_bundle``), or its folder.
    layout : {"naive", "importance"}
        The layout.
    grid : stochastics.recipe.GridDeclaration
        The routing model's grid (a holder's declaration; the pair tables read the study's own critical duration).
    master_seed : int
        The run's master seed in ``[0, 2**31)``; every stream derives from it.
    years : int, optional
        The naive layout's synthetic years, with ``round(rate * years)`` events. Default ``DEFAULT_SYNTHETIC_YEARS``
        when ``events`` is not given; not with the importance layout.
    events : int, optional
        The event count: the importance layout's draws (default ``round(rate * DEFAULT_SYNTHETIC_YEARS)``, the default
        naive count), or the naive layout's events in place of ``years``.
    arm : {"sop-v1", "sop-v2"}, optional
        The arm the caller expects, refused when the bundle's is another. Default the bundle's.
    state_record : stochastics.records.states.StateRecord, optional
        The starting-state record; without one the recipe carries no starting states.
    state_declarations : sequence of Mapping, optional
        The model's initial-condition slot declarations (``add_initial_conditions``'s ``declarations``).
    state_settings : Mapping, optional
        Keyword arguments of ``add_initial_conditions`` the options do not hold: ``mode`` (default the study's
        ``initial_conditions.window``), ``window``, ``half_width``, ``epsilon``, ``weights``, ``weights_source``,
        ``groups``, ``state_pool``, ``columns``, and ``per_year`` (default the study's ``initial_conditions.mode``
        ``per-year``). A basin-date record defaults to ``mode`` ``season`` and ``columns`` ``()``.
    importance_design : SiteMixtureDesign or Mapping, optional
        The importance layout's design, or its ``to_dict`` document (``SiteMixtureDesign.from_dict`` over the pair
        table and axes). Default a mixture at the defaults of ``stochastics.sampling.site_mixture`` with equal shares.
    importance_axes : Mapping, optional
        Sub-basin axes already computed, name to each pair's depth in the pair table's order (``basin`` is always the
        table's own depths). Default ``subbasin_axes``.
    depth_method : {"fft", "exact"}, default "fft"
        How the pair tables are evaluated (``TranspositionDepthTable.create``).
    slots : stochastics.recipe.RandomSlotTable, optional
        Model-held uniform and seed slots, drawn by the generator.
    model_configuration_hash : str, optional
        The holder's configuration SHA-256, recorded in the inputs.
    evapotranspiration : {"bundle", "hamon", None}, default "bundle"
        The ET method the temperature declaration records; ``bundle`` takes the study's ``temperature.pet``.

    Returns
    -------
    StudyRecipe
        The recipe, its routed view and the composition record.

    Raises
    ------
    TypeError
        If ``importance_design`` is neither a design nor a mapping.
    ValueError
        If the layout or arm is unknown or not the bundle's, the study's ``sampling.design`` is ``parametric``, its
        arrival process is not Poisson, its fixed rate is not the resolved one, it co-transposes temperature the
        catalog does not carry, a count is not a positive whole number, a setting belongs to the other layout,
        ``years`` and ``events`` are both given, a state record is given to a study
        whose initial conditions are ``fixed``, or the record cannot be drawn as the options say.
    stochastics.recipe.RecipeValidationError
        When a package step refuses its inputs (the temperature blocks do not cover the windows, a storm's window holds
        no starting state, ...).
    """
    from stochastics.recipe.importance import routing_recipe
    from stochastics.recipe.model import RandomSlotTable
    from stochastics.recipe.sst import generate_sst_fixed_quota
    from stochastics.recipe.temperature import with_temperature
    from stochastics.transposition.designs import UniformTranspositionDesign
    from stochastics.transposition.kernels import ResponseKernels

    if not isinstance(bundle, StudyBundle):
        bundle = read_study_bundle(bundle)
    if layout not in STUDY_LAYOUTS:
        raise ValueError(f"layout must be one of {STUDY_LAYOUTS}; got {layout!r}.")
    if arm is not None and arm not in STUDY_ARMS:
        raise ValueError(f"arm must be one of {STUDY_ARMS}; got {arm!r}.")
    if arm is not None and arm != bundle.arm:
        raise ValueError(f"The bundle is an {bundle.arm} study (storm law {bundle.options.storm_sampling.law}); "
                         f"{arm} was asked for.")
    options = bundle.options
    parametric = options.sampling.design == "parametric"
    if parametric and bundle.parametric is None:
        raise ValueError("The study's sampling.design is 'parametric', but the bundle holds no parametric.json (its "
                         "parametric step's record): read the bundle with read_study_bundle after the study's "
                         "parametric step.")
    if parametric and layout != "naive":
        raise ValueError("The SOP v2+ arm (sampling.design parametric) composes the naive layout: the study's own "
                         "parametric events over its Poisson years or annual strata. Its importance layout is not "
                         "composed.")
    if options.arrivals.process != "poisson":
        raise ValueError(f"The study's arrivals.process is {options.arrivals.process!r}; the composer lays Poisson years "
                         "only.")
    if options.arrivals.rate == "fixed" and options.arrivals.fixed_rate != bundle.arrival_rate:
        raise ValueError(f"The study fixes the rate at {options.arrivals.fixed_rate} storms a year; its recipe.json "
                         f"resolves {bundle.arrival_rate}.")
    if options.temperature.mode == "co-transposed" and bundle.temperature is None:
        raise ValueError("The study co-transposes temperature, but the normalized catalog carries none.")
    if layout == "naive":
        if importance_design is not None or importance_axes is not None:
            raise ValueError("importance_design and importance_axes belong to the importance layout.")
        if years is not None and events is not None:
            raise ValueError("Give the naive layout years or events, not both.")
        if parametric:
            years = None if years is None else _whole_count(years, "years")  # default the study's own count
        elif events is None:
            years = DEFAULT_SYNTHETIC_YEARS if years is None else _whole_count(years, "years")
    elif years is not None:
        raise ValueError("years belongs to the naive layout; the importance layout counts events.")
    if evapotranspiration == BUNDLE_EVAPOTRANSPIRATION:
        evapotranspiration = None if options.temperature.pet == "none" else options.temperature.pet
    duration = float(options.critical_duration_hours)
    rate = bundle.arrival_rate
    catalog = study_catalog(bundle, grid.unit_system)
    geometry = bundle.geometry
    design_record = parametric_record = None
    if parametric:
        recipe, catalog, parametric_record = _parametric_events(bundle, grid, years, events, master_seed, slots,
                                                                model_configuration_hash)
        design_record = parametric_record.pop("design")
        counts = recipe.manifest.counts
        count = counts.realizations * counts.events_per_realization
        if parametric_record["scope"] == "annual":
            _refuse_per_year_states(options, state_record, state_settings)
    else:
        kernels = ResponseKernels(catalog, geometry.watershed, geometry.region, list(geometry.sub_basins)).prepare()
    common = {"grid": grid, "master_seed": master_seed, "slots": RandomSlotTable.empty() if slots is None else slots,
              "model_configuration_hash": model_configuration_hash, "refuse_predictive_knowledge": True}
    if parametric:
        pass  # drawn above, by the study's own generator
    elif layout == "naive":
        count = _whole_count(events, "events") if years is None else round(rate * years)
        if count < 1:
            raise ValueError(f"{years} years at {rate:g} storms a year hold no event.")
        recipe = generate_sst_fixed_quota(UniformTranspositionDesign(1), catalog, kernels, events_per_stratum=count, **common)
    else:
        count = round(rate * DEFAULT_SYNTHETIC_YEARS) if events is None else _whole_count(events, "events")
        if count < 1:
            raise ValueError(f"{DEFAULT_SYNTHETIC_YEARS} years at {rate:g} storms a year hold no event; give events.")
        design = _site_design(importance_design, catalog, geometry, kernels, duration, importance_axes, depth_method)
        design_record = design.to_dict()
        recipe = generate_sst_fixed_quota(design, catalog, kernels, events_per_stratum=count, **common)
    lapse = bundle.arm != "sop-v1" and bundle.lapse_rate is not None and bundle.temperature is not None
    if bundle.temperature is not None:
        recipe = with_temperature(recipe, catalog, bundle.temperature, evapotranspiration=evapotranspiration,
                                  elevation=bundle.elevation if lapse else None,
                                  lapse_rate=bundle.lapse_rate if lapse else None)
    if layout == "naive" and not parametric:
        recipe = lay_poisson_years(recipe, arrival_rate=rate, master_seed=master_seed)
    if layout == "naive":
        annual = parametric and parametric_record["scope"] == "annual"
        years = None if annual else recipe.manifest.counts.synthetic_years  # annual strata hold no years
    states = None
    if state_record is not None:
        recipe, states = _starting_states(recipe, catalog, options, layout, state_record, state_declarations,
                                          state_settings, master_seed)
    record = {"format": STUDY_RECIPE_FORMAT, "version": STUDY_RECIPE_VERSION, "arm": bundle.arm, "layout": layout,
              "arrival_rate": rate, "arrival_rate_kind": options.arrivals.rate, "storm_law": options.storm_sampling.law,
              "synthetic_years": years if layout == "naive" else None, "events": count, "design": design_record,
              "temperature": {"declared": bundle.temperature is not None, "lapse_adjusted": lapse,
                              "evapotranspiration": evapotranspiration},
              "starting_states": states, "master_seed": master_seed,
              "normalization": None if bundle.normalization is None else {
                  "normal_grid": bundle.normal_grid_name,
                  "normal_grid_fingerprint": bundle.normalization.normal_grid_fingerprint,
                  "applied_by": bundle.normalization.applied_by,
                  "ratio_direction": bundle.normalization.ratio_direction},
              "bundle": dict(bundle.files)}
    if parametric:
        record["parametric"] = parametric_record
    recipe = _with_record(recipe, record)
    if geometry.watershed_record is not None:
        recipe = with_watershed(recipe, geometry.watershed_record)
    return StudyRecipe(recipe, routing_recipe(recipe) if layout == "importance" else recipe, _json(record))
