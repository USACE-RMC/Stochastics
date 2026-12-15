"""One storm-transposition study: its inputs, its folders and its recipe, from a JSON file.

A study file names what a run reads and where it writes, so no step holds a path or a basin fact. Relative paths resolve against the
study file, and environment variables in a path expand. ``subbasins`` may be left out: the study then has the one scale ``BA``, and the report says it shows the basin average only.

**Basin inputs.** The watershed is required: a GeoPackage, a GeoJSON file or a shapefile (``POLYGON_SUFFIXES``), whose features
together make the basin. The sub-basins are optional: a folder of ``<name>.geojson`` files, or one polygon file of many features
whose ``subbasin_field`` (default ``name``) labels each.

**Recipe.** The ``recipe`` block is read by ``stochastics.recipe.options.SstOptions``, the one schema of a study's options, and is
checked when the study loads: an unknown key, a value out of range, two settings that cannot run together, and an option the rainfall
path cannot run yet (``sst.rainfall_refusals``) are refused there, and the uncertainty settings go through
``stochastics.recipe.study.resolve_uncertainty``, whose gate refuses an experimental method without ``uncertainty.experimental``. A top-level ``hamon_coefficient``, the key of earlier study files,
sets ``recipe.temperature.hamon_coefficient``. A ``recipe.temperature.lapse_rate`` reads its terrain from ``gage_reference.prism_dem``
(``temperature.elevation`` ``prism``, the default) or from the top-level ``elevation_dem`` (``dem``); a rate without that file, and an
``elevation_dem`` no rate reads, are refused at load. ``qaqc`` and ``checks`` override the properties of the QA/QC step
(``sst_steps.qaqc.QaqcSettings``) and the report's thresholds (``stochastics.study.report.nonparametric_sst_rules.CheckSettings``,
read by ``sst_run.load_study``, which refuses an unknown threshold when the study loads).

**Built domains.** A recipe whose ``domain.method`` is ``slam`` or ``grow`` names no domain polygon: the ``domain`` step builds it
(``stochastics.recipe.study.resolve_domain``) from the ``domain_source`` block of the study file (``DomainSource``) and writes its outline to
``domain/domain.geojson`` under ``data_dir``, which is then ``SstStudy.domain``. A ``user`` domain takes no ``domain_source``.

**Effective record length.** The ``erl`` step's seed and draw counts are this package's settings, the study file's top-level
``erl_measure`` block (``ErlMeasureSettings``): the options schema holds no record-length estimator (the record length is its input,
``recipe.uncertainty.erl``). A study file that still sets them under ``recipe.sampling.rainfall`` (``erl_seed``, ``erl_splits``,
``erl_resamples``, ``erl_jackknife``) is refused with the block's keys named; it is never moved silently. The ``erl`` step
(``stochastics.study.sst_steps.erl``) computes the study's one equivalent record length, from the catalog's own storms;
everywhere else in the package an equivalent record length is an input. Its measure is provisional: the value at H = 0 is
graded with the storm-rate interval at the AEPs 0.95 to 0.05, and that module lists its known behaviour.
"""

from __future__ import annotations

import json
import os
from dataclasses import MISSING, dataclass, field, fields, replace
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

from stochastics.study.setup import BasinSetup

if TYPE_CHECKING:
    from stochastics.study.sst import SstRecipe

__all__ = ["ARCHIVE_FOLDER", "BASIN_SCALE", "CATALOG_BUILD_METHODS", "DOMAIN_FOLDER", "DOMAIN_OUTLINE", "DOMAIN_SOURCE_KEYS",
           "ERL_MOVED_KEYS", "GAGE_INDEXES", "GAGE_YEARS", "NORMALIZED_PAYLOADS", "POLYGON_SUFFIXES", "PARENT_ASSUMPTION_KEYS", "RETIRED_GAGE_KEYS",
           "ARF_MODELS", "ARF_UNCERTAINTIES", "ArfSettings", "CatalogBuild", "DomainSource",
           "ErlMeasureSettings", "GageReference", "ObservationSettings", "SstStudy"]

POLYGON_SUFFIXES = (".gpkg", ".geojson", ".json", ".shp")
"""The polygon files a watershed or a sub-basin file may be."""

DEFAULT_SUBBASIN_FIELD = "name"
"""The attribute that labels a sub-basin of a polygon file when the study names none."""

DEFAULT_DURATION_HOURS = 72.0
"""The critical duration whose stack keeps the folder name of studies before the duration was a choice."""

DOMAIN_FOLDER = "domain"
"""The folder under ``data_dir`` of a built domain's outline, record and placements."""

DOMAIN_OUTLINE = "domain.geojson"
"""The built domain's outline, in longitude and latitude."""

BASIN_SCALE = "BA"
"""The scale of the whole basin."""

SUBBASIN_MEAN = "Sub-basin mean"
"""The area-weighted mean of the sub-basins: a litmus beside the basin, which is measured on its own watershed."""

CALIBRATION_ANCHORS = "calibration"
"""The name the run's own ``anchors_t`` carry among the anchor sets; no study set may take it."""

GAGE_INDEXES = ("prism", "idw")
"""The values of ``GageReference.index``: the PRISM-carried index flood, or inverse distance alone."""

GAGE_YEARS = ("calendar", "water")
"""The values of ``GageReference.year``."""

NORMALIZED_PAYLOADS = ("float32", "zstd-f32")
"""The values of ``normalized_catalog``: the payloads ``stochastics.normalization.normalize_blob`` writes (``NORMALIZED_CODECS``)."""

RETIRED_GAGE_KEYS = {
    "index_radius_km": "the study's domain: every gauge inside it is pooled",
    "pool_radius_km": "the study's domain: every gauge inside it is pooled",
    "min_years_index": "min_years",
    "min_years_pool": "min_years",
    "min_reporting_gages": "nothing: the gauges' basin series is retired",
    "fixed_day_factor": "fixed_interval (true applies NOAA Atlas 14's 1.03 for 3 days)",
    "areal_reduction": "nothing: the reference is always the point curve times the record's ARF",
}
"""The ``gage_reference`` keys of the retired reductions, each with what replaces it."""

_PATHS = ("catalog", "stormhub", "watershed", "domain", "subbasins", "atlas14", "record_series", "met_record", "temperature", "data_dir", "out_dir", "geometry", "anchor_ams", "basin_map", "aorc_cache", "sampling_map", "pot_dir",
          "elevation_dem", "normalized_catalog_overflow")
"""The fields that hold paths."""

_GAGE_PATHS = ("ghcn_dir", "prism_normal")
"""The fields of ``gage_reference`` that hold required paths."""

_GAGE_OPTIONAL_PATHS = ("prism_dem",)
"""The fields of ``gage_reference`` that hold optional paths."""

DOMAIN_SOURCE_KEYS = {"slam": ("slam_archive",), "grow": ("grow_grid", "grow_member")}
"""The ``domain_source`` keys each built ``domain.method`` needs."""

_DOMAIN_PATHS = ("slam_archive", "grow_grid")
"""The fields of ``domain_source`` that hold paths."""

ERL_MOVED_KEYS = {"erl_seed": "seed", "erl_splits": "splits", "erl_resamples": "resamples", "erl_jackknife": "jackknife"}
"""The record-length measure's keys that earlier study files set under ``recipe.sampling.rainfall``, each to its key of the
``erl_measure`` block."""


@dataclass(frozen=True)
class ErlMeasureSettings:
    """The seed and draw counts of the ``erl`` step's effective-record-length measure: the study file's ``erl_measure`` block.

    The measure is provisional: its value at H = 0 is graded, with the storm-rate interval, at the AEPs 0.95 to 0.05;
    the form with the heterogeneity penalty H, and every AEP outside that range, are not. Its known behaviour is listed
    in ``stochastics.study.sst_steps.erl``.

    Parameters
    ----------
    seed : int, optional
        The seed of the half splits, the year resamples and the jackknife. Default 2032.
    splits : int, optional
        The disjoint-year half splits behind the between-placement variance. Default 60.
    resamples : int, optional
        The year resamples behind the at-site sampling variance. Default 150.
    jackknife : int, optional
        The delete-d jackknife draws of the between-placement variance behind the interval. Default 120.

    Raises
    ------
    ValueError
        If the seed is not a whole number of at least 0, or a count is not a whole number of at least 1.
    """

    seed: int = 2032
    splits: int = 60
    resamples: int = 150
    jackknife: int = 120

    def __post_init__(self) -> None:
        """Refuse a seed below 0, a count below 1 and anything that is not a whole number (the class's Raises)."""
        for f in fields(self):
            value, least = getattr(self, f.name), 0 if f.name == "seed" else 1
            if isinstance(value, bool) or not isinstance(value, int) or value < least:
                raise ValueError(f"erl_measure.{f.name} must be a whole number, at least {least}; got {value!r}.")

    @classmethod
    def from_dict(cls, document: Any) -> ErlMeasureSettings:
        """Return the settings of a study file's ``erl_measure`` block.

        Parameters
        ----------
        document : dict or None
            The block; None or an empty object gives the defaults.

        Returns
        -------
        ErlMeasureSettings
            The settings.

        Raises
        ------
        ValueError
            If the block is not an object, a key is unknown, or a value is refused.
        """
        if document is None:
            return cls()
        names = [f.name for f in fields(cls)]
        if not isinstance(document, dict):
            raise ValueError(f"erl_measure must be an object of {names}; got {type(document).__name__}.")
        unknown = sorted(set(document) - set(names))
        if unknown:
            raise ValueError(f"Unknown erl_measure keys: {unknown}; expected {names}.")
        return cls(**document)


ARF_MODELS = ("per-aep", "trend")
"""The values of ``ArfSettings.model``: a curve fitted separately at each ARF AEP, or one curve whose fall varies smoothly with AEP."""

ARF_UNCERTAINTIES = ("none", "bootstrap")
"""The values of ``ArfSettings.uncertainty``: the central ARF alone, or a whole-year bootstrap of the record's ARF."""


@dataclass(frozen=True)
class ArfSettings:
    """How the record's areal reduction factor is fitted, and whether its sampling uncertainty is carried: the study file's ``arf`` block.

    The ARF reduces the Atlas 14 and GHCN point curves to areal curves (``stochastics.study.sst_steps.atlas14``). Under ``per-aep``
    the curve ``min(1, 1 - c log10(A / A0))`` is fitted separately at AEP 0.5, 0.2 and 0.1. Under ``trend`` one curve is fitted over
    the three AEPs together, with ``c = c0 + c1 (z - z_0.1)``, z the standard normal quantile of 1 - AEP, and a shared ``A0``; AEPs
    rarer than 0.1 hold its value there, and AEPs of 0.5 and more frequent hold its value at 0.5. Under ``bootstrap`` the record's
    years are resampled whole, the same years for every cell and scale, the trend is refitted on each draw, and each GHCN bootstrap
    realization is reduced by one draw's ARF.

    Parameters
    ----------
    model : str, optional
        One of ``ARF_MODELS``. Default ``per-aep``.
    uncertainty : str, optional
        One of ``ARF_UNCERTAINTIES``; ``bootstrap`` needs the ``trend`` model. Default ``none``.
    draws : int, optional
        The bootstrap's draws. Default 1000.
    seed : int, optional
        The bootstrap's seed. Default 20261121.

    Raises
    ------
    ValueError
        If a model or uncertainty is unknown, ``bootstrap`` is asked of the ``per-aep`` model, the draws are not a whole number of at
        least 2, or the seed is not one of at least 0.
    """

    model: str = "per-aep"
    uncertainty: str = "none"
    draws: int = 1000
    seed: int = 20261121

    def __post_init__(self) -> None:
        """Refuse an unknown model or uncertainty, a bootstrap of the per-AEP model, and bad draws or seed (the class's Raises)."""
        if self.model not in ARF_MODELS:
            raise ValueError(f"Unknown arf model {self.model!r}: expected one of {ARF_MODELS}.")
        if self.uncertainty not in ARF_UNCERTAINTIES:
            raise ValueError(f"Unknown arf uncertainty {self.uncertainty!r}: expected one of {ARF_UNCERTAINTIES}.")
        if self.uncertainty == "bootstrap" and self.model != "trend":
            raise ValueError("arf uncertainty 'bootstrap' needs model 'trend', the curve each draw refits.")
        for name, least in (("draws", 2), ("seed", 0)):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < least:
                raise ValueError(f"arf.{name} must be a whole number, at least {least}; got {value!r}.")

    @classmethod
    def from_dict(cls, document: Any) -> ArfSettings:
        """Return the settings of a study file's ``arf`` block.

        Parameters
        ----------
        document : dict or None
            The block; None or an empty object gives the defaults.

        Returns
        -------
        ArfSettings
            The settings.

        Raises
        ------
        ValueError
            If the block is not an object, a key is unknown, or a value is refused.
        """
        if document is None:
            return cls()
        names = [f.name for f in fields(cls)]
        if not isinstance(document, dict):
            raise ValueError(f"arf must be an object of {names}; got {type(document).__name__}.")
        unknown = sorted(set(document) - set(names))
        if unknown:
            raise ValueError(f"Unknown arf keys: {unknown}; expected {names}.")
        return cls(**document)


PARENT_ASSUMPTION_KEYS = ("complete_above_threshold_observation", "independent_stationary_years", "poisson_gpd_observation_law", "evidence",
                          "missingness_ignorable", "year_boundary_independence", "overlapping_storm_windows_justified", "support_justification")
"""The declarations of ``stochastics.uncertainty.uq.make_rainfall_parent_assumptions``, the ``observation.parent_assumptions`` keys."""


@dataclass(frozen=True)
class ObservationSettings:
    """The catalog's observation record: the study file's ``observation`` block, which the catalog limits and a fitted parent read.

    The bootstrap and jackknife limits and the ``catalog-poisson-gpd`` parent resample or count the catalog's storms over its observed
    years (``stochastics.catalog.observation.CatalogObservationHistory``), water years starting in ``start_month`` (October by default)
    or calendar years (``start_month`` 1). Every year of ``years`` is declared complete: that is the study file's assertion that the
    source observed every cell at every step of it, which ``limits.json`` records. An observed span (``observed_start``,
    ``observed_end_exclusive``) reaching into the year before the first or after the last adds that year as a partial year, which the
    limits resample as a block weighing its observed share.

    Parameters
    ----------
    years : tuple of int, optional
        The first and last complete years of the catalog's observation, each named by the year it ends in. Default ``SstStudy.years``.
    source_identity : str, optional
        The observing archive's identity. Default the basin setup's ``record`` and ``record_period``.
    spatial_support_fingerprint : str, optional
        The identity of the observed spatial support. Default the catalog's rainfall fingerprint.
    validity_evidence : str, optional
        Why each year is complete. Default a sentence naming the source and the study.
    parent_assumptions : dict, optional
        The observation-law declarations of a fitted parent, the keys of ``PARENT_ASSUMPTION_KEYS``; ``catalog-poisson-gpd`` needs
        them and nothing else reads them. Default None.
    start_month : int, optional
        The first month of a year: 10, the October water year (the default), 1 the calendar year, or any other month.
    observed_start : str, optional
        The archive's first observed instant (ISO 8601, the source clock), when it falls inside the year before the first complete
        year: that year is then partial from this instant. Default none (the first complete year starts the record).
    observed_end_exclusive : str, optional
        The archive's exclusive end, when it falls inside the year after the last complete year: that year is then partial to this
        instant. Default none.

    Raises
    ------
    ValueError
        If the years are not two ascending whole years, the start month is not a month, a date is not ISO 8601 or the span is empty,
        a text is empty, or a parent declaration key is unknown.
    """

    years: tuple[int, int] | None = None
    source_identity: str | None = None
    spatial_support_fingerprint: str | None = None
    validity_evidence: str | None = None
    parent_assumptions: dict | None = None
    start_month: int = 10
    observed_start: str | None = None
    observed_end_exclusive: str | None = None

    def __post_init__(self) -> None:
        """Refuse what the class's Raises names."""
        if self.years is not None:
            years = tuple(self.years)
            if len(years) != 2 or any(isinstance(y, bool) or not isinstance(y, int) for y in years) or years[0] > years[1]:
                raise ValueError(f"observation.years must be the first and last years, ascending; got {self.years!r}.")
            object.__setattr__(self, "years", years)
        if isinstance(self.start_month, bool) or not isinstance(self.start_month, int) or not 1 <= self.start_month <= 12:
            raise ValueError(f"observation.start_month must be a month number, 1 to 12; got {self.start_month!r}.")
        for name in ("observed_start", "observed_end_exclusive"):
            value = getattr(self, name)
            if value is not None:
                try:
                    datetime.fromisoformat(str(value))
                except ValueError:
                    raise ValueError(f"observation.{name} must be an ISO 8601 date and time; got {value!r}.") from None
        if self.observed_start is not None and self.observed_end_exclusive is not None \
                and datetime.fromisoformat(self.observed_end_exclusive) <= datetime.fromisoformat(self.observed_start):
            raise ValueError(f"observation.observed_end_exclusive {self.observed_end_exclusive!r} must follow observed_start "
                             f"{self.observed_start!r}.")
        for name in ("source_identity", "spatial_support_fingerprint", "validity_evidence"):
            value = getattr(self, name)
            if value is not None and (not isinstance(value, str) or not value.strip()):
                raise ValueError(f"observation.{name} must be a non-empty text; got {value!r}.")
        if self.parent_assumptions is not None:
            if not isinstance(self.parent_assumptions, dict):
                raise ValueError(f"observation.parent_assumptions must be an object of {list(PARENT_ASSUMPTION_KEYS)}.")
            unknown = sorted(set(self.parent_assumptions) - set(PARENT_ASSUMPTION_KEYS))
            if unknown:
                raise ValueError(f"observation.parent_assumptions holds unknown keys {unknown}; expected {list(PARENT_ASSUMPTION_KEYS)}.")

    @classmethod
    def from_dict(cls, document: Any) -> ObservationSettings:
        """Return the settings of a study file's ``observation`` block.

        Parameters
        ----------
        document : dict or None
            The block; None gives the defaults.

        Returns
        -------
        ObservationSettings
            The settings.

        Raises
        ------
        ValueError
            If the block is not an object, a key is unknown, or a value is refused.
        """
        if document is None:
            return cls()
        names = [f.name for f in fields(cls)]
        if not isinstance(document, dict):
            raise ValueError(f"observation must be an object of {names}; got {type(document).__name__}.")
        unknown = sorted(set(document) - set(names))
        if unknown:
            raise ValueError(f"Unknown observation keys: {unknown}; expected {names}.")
        return cls(**document)


@dataclass(frozen=True)
class DomainSource:
    """What the ``domain`` step builds a SLAM or grown transposition domain from: the study file's ``domain_source`` block.

    Parameters
    ----------
    slam_archive : pathlib.Path, optional
        ``slam``: the folder of daily AORC precipitation files (``stochastics.exports.rainyday``, ``day_file_name("AORC", day)``)
        over ``SstStudy.years`` and the SLAM season, on SLAM's search window around the watershed.
    grow_grid : pathlib.Path, optional
        ``grow``: the search grid folder (``sst_steps.search_grid``: ``grid.json``, ``geometry.npz``, the member's placements and
        cube) the domain grows on.
    grow_member : str, optional
        ``grow``: the member basin of the grid.
    barrier_layer : pathlib.Path, optional
        ``grow``: the layer of the first of ``recipe.domain.grow.barriers`` (the one the search grid is planned on) resolved
        against the study file's folder, which ``SstStudy.from_file`` sets; not a key of the block. Default None, the layer as
        the recipe writes it.
    barrier_layers : tuple of pathlib.Path, optional
        ``grow``: the layers of every barrier of ``recipe.domain.grow.barriers``, in order, resolved the same way; not a key of
        the block. Default empty, the layers as the recipe writes them.

    Notes
    -----
    The barriers are named once, in the recipe's ``domain.grow.barriers``; the retired ``grow_barrier`` key (a barrier
    record file) is refused.
    """

    slam_archive: Path | None = None
    grow_grid: Path | None = None
    grow_member: str | None = None
    barrier_layer: Path | None = None
    barrier_layers: tuple[Path, ...] = ()

    def missing(self, method: str) -> list[str]:
        """Return the keys a built ``domain.method`` needs that the block lacks.

        Parameters
        ----------
        method : str
            ``slam`` or ``grow``.

        Returns
        -------
        list of str
            The keys, in ``DOMAIN_SOURCE_KEYS`` order.
        """
        return [name for name in DOMAIN_SOURCE_KEYS[method] if getattr(self, name) is None]

    @classmethod
    def from_dict(cls, document: Any, study_file: Path) -> DomainSource:
        """Return the block of a study file, its paths resolved against the file's folder.

        Parameters
        ----------
        document : dict
            The block.
        study_file : pathlib.Path
            The study file.

        Returns
        -------
        DomainSource
            The block.

        Raises
        ------
        TypeError
            If the block is not an object.
        ValueError
            If a key is unknown, or a path names an environment variable that is not set.
        """
        names = [f.name for f in fields(cls) if f.name not in ("barrier_layer", "barrier_layers")]
        if not isinstance(document, dict):
            raise TypeError(f"domain_source must be an object of {names}; got {type(document).__name__}.")
        if "grow_barrier" in document:
            raise ValueError("domain_source.grow_barrier is retired: name the barriers once, in the recipe's domain.grow.barriers "
                             "(layer, field, codes, kind and union_basin each), and drop the barrier file from domain_source.")
        unknown = sorted(set(document) - set(names))
        if unknown:
            raise ValueError(f"Unknown domain_source keys: {unknown}; expected {names}.")
        values = {name: _expanded(study_file, f"domain_source.{name}", value) if name in _DOMAIN_PATHS and value is not None else value
                  for name, value in document.items()}
        return cls(**values)


@dataclass(frozen=True)
class GageReference:
    """The GHCN-Daily rainfall reference of a study, drawn beside Atlas 14 wherever a study has it.

    The regional screening curve (``stochastics.frequency.regional``) of every GHCN-Daily gauge inside the study's domain, times the
    record's ARF, the factor that reduces Atlas 14 (``stochastics.study.sst_steps.gage_reference``).

    Parameters
    ----------
    ghcn_dir : pathlib.Path
        The GHCN-Daily cache: ``ghcnd-stations.txt``, ``ghcnd-inventory.txt`` and ``by_station``.
    prism_normal : pathlib.Path
        The PRISM 30-year annual precipitation normal, the covariate of the ``prism`` index.
    prism_dem : pathlib.Path, optional
        The PRISM 800-m elevation grid. The reference does not read it; a ``recipe.temperature.lapse_rate`` reads its terrain from it
        under ``temperature.elevation`` ``prism``. Default None.
    min_years : int, optional
        The complete years of annual maxima a gauge needs to join the pool. Default 30.
    count : int, optional
        The gauges pooled: the ``count`` with ``min_years`` inside the domain nearest the basin's centroid. Default 20, past which
        Hosking and Wallis (1997) find little gain, and which keeps the pool's intersite correlation, and so its limits, close to the basin's.
    year : str, optional
        The annual block, one of ``GAGE_YEARS``. Default ``calendar``, as NOAA Atlas 14.
    fixed_interval : bool, optional
        Multiply the gauges' fixed-day maxima by NOAA Atlas 14's constrained-to-unconstrained factor (1.03 for 3 days). Default True.
    distribution : str, optional
        The growth curve's distribution, one of ``stochastics.frequency.regional.CANDIDATES``. Default ``GEV``.
    index : str, optional
        The index flood, one of ``GAGE_INDEXES``: ``prism`` carries the gauges' means by ln PRISM mean annual precipitation with
        inverse-distance residuals, ``idw`` by inverse distance alone. Default ``prism``.
    realizations : int, optional
        The bootstrap realizations behind the 90 % limits. Default 1000.
    simulations : int, optional
        The simulated regions of the heterogeneity and goodness-of-fit test. Default 500.
    seed : int, optional
        The master seed of the test and the bootstrap. Default 20261120.
    """

    ghcn_dir: Path
    prism_normal: Path
    prism_dem: Path | None = None
    min_years: int = 30
    count: int = 20
    year: str = "calendar"
    fixed_interval: bool = True
    distribution: str = "GEV"
    index: str = "prism"
    realizations: int = 1000
    simulations: int = 500
    seed: int = 20261120

    def __post_init__(self) -> None:
        """Refuse an unknown index, annual block or distribution, or too short a record."""
        from stochastics.frequency.regional import CANDIDATES, MINIMUM_SITES, MINIMUM_YEARS

        if self.index not in GAGE_INDEXES:
            raise ValueError(f"Unknown gage_reference index {self.index!r}: expected one of {GAGE_INDEXES}.")
        if self.year not in GAGE_YEARS:
            raise ValueError(f"Unknown gage_reference year {self.year!r}: expected one of {GAGE_YEARS}.")
        if self.distribution not in CANDIDATES:
            raise ValueError(f"Unknown gage_reference distribution {self.distribution!r}: expected one of {CANDIDATES}.")
        if int(self.count) < MINIMUM_SITES:
            raise ValueError(f"gage_reference count must be at least {MINIMUM_SITES}; got {self.count}.")
        if int(self.min_years) < MINIMUM_YEARS:
            raise ValueError(f"gage_reference min_years must be at least {MINIMUM_YEARS}; got {self.min_years}.")


CATALOG_BUILD_METHODS = ("archive-top", "pot-groups")
"""How a study builds its own catalog from the AORC archive: the stormhub ranking's top storms, or POT storm groups above a threshold."""

ARCHIVE_FOLDER = "archive"
"""The folder under ``data_dir`` of a built catalog's scan geometry, sampling map, statistics, ranking and run reports."""


@dataclass(frozen=True)
class CatalogBuild:
    """How a study builds its catalog from the AORC archive, from its watershed and domain alone: the study file's ``catalog_build`` block.

    Both methods start alike (``sst_steps.catalog_build``): the scan geometry of the watershed in the domain, the archive's chunks over it,
    and the 4-km sampling map. ``archive-top`` then mirrors a stormhub build (``stochastics gridded`` stats, rank and catalog): every
    window start checked each ``check_every_hours``, ranked by the stormhub profile, and the top ``storms_per_year`` times the record's
    years kept by overall rank. ``pot-groups`` builds the POT recipe's catalog: the screened hourly record, the threshold tables, a
    threshold chosen stability first (``pot_fit.stable_threshold``) or stated, and every storm group whose deepest basin depth over the
    domain reaches it, with each storm's temperature when the recipe co-transposes it.

    Parameters
    ----------
    method : str
        One of ``CATALOG_BUILD_METHODS``.
    storms_per_year : float, optional
        ``archive-top``: storms kept per record year. Default 10, the stormhub practice.
    threshold : str or float, optional
        ``pot-groups``: ``stable`` (chosen from the threshold tables) or a threshold in inches on the study's normal grid. Default
        ``stable``.
    ranking_profile : str, optional
        ``archive-top``: the ranking profile (``stochastics.gridded.mirror.ranking.RANKING_PROFILES``). Default ``stormhub-6819c65``.
    rank_threshold_in : float, optional
        ``archive-top``: the smallest mean a ranked window may have, inches. Default 1.
    check_every_hours : int, optional
        ``archive-top``: hours between candidate window starts. Default 24.
    first_start, last_start : str, optional
        The first and last window starts, ``YYYY-MM-DDTHH``. Default 1979-02-01T00 and 2024-12-31T00.
    fetch_workers : int, optional
        Threads that fetch archive chunks. Default 8.
    workers : int, optional
        Processes or threads of the statistics and the catalog's extraction. Default 3.
    stormhub : pathlib.Path, optional
        A stormhub build's folder holding ``ranked-storms.csv`` (and ``storm-stats.csv``), read only to report parity. Default None.
    min_free_gb : float, optional
        The free space the cache's volume must keep after a fetch; a fetch that would leave less stops the run at the inputs gate. Default 40.
    temperature_days : int, optional
        ``pot-groups``: days of each storm's temperature block when the recipe co-transposes temperature. Default 28.
    label : str, optional
        The catalog's name on the report, for example the procedure it follows. Default the method.
    read_cache_dirs : tuple of pathlib.Path, optional
        Further chunk cache roots read before fetching, never written (a cache of temperature chunks on another volume, say). Default none.
    temperature_min_free_gb : float, optional
        The free space the cache's volume must keep while a co-catalog's temperature, or the record's, is fetched and staged; below it
        the catalog gate's *temperature chunks*, or the inputs gate's *temperature-record chunks*, fails. Default None, ``min_free_gb``.
        An operational guard, so it enters no step's digest.

    Raises
    ------
    ValueError
        If the method is unknown, a setting belongs to the other method, or a value is out of range.
    """

    method: str
    storms_per_year: float = 10.0
    threshold: str | float = "stable"
    ranking_profile: str = "stormhub-6819c65"
    rank_threshold_in: float = 1.0
    check_every_hours: int = 24
    first_start: str = "1979-02-01T00"
    last_start: str = "2024-12-31T00"
    fetch_workers: int = 8
    workers: int = 3
    stormhub: Path | None = None
    min_free_gb: float = 40.0
    temperature_days: int = 28
    label: str | None = None
    read_cache_dirs: tuple[Path, ...] = ()
    temperature_min_free_gb: float | None = None

    def __post_init__(self) -> None:
        """Refuse what the class's Raises names."""
        if self.label is None:
            object.__setattr__(self, "label", self.method)
        if not isinstance(self.label, str) or not self.label.strip():
            raise ValueError(f"catalog_build.label must be a non-empty text; got {self.label!r}.")
        if self.method not in CATALOG_BUILD_METHODS:
            raise ValueError(f"catalog_build.method {self.method!r} is not one of {CATALOG_BUILD_METHODS}.")
        if not (isinstance(self.storms_per_year, (int, float)) and 0 < self.storms_per_year < float("inf")):
            raise ValueError(f"catalog_build.storms_per_year must be a positive number; got {self.storms_per_year!r}.")
        if self.threshold != "stable" and not (isinstance(self.threshold, (int, float)) and not isinstance(self.threshold, bool)
                                               and 0 < self.threshold < float("inf")):
            raise ValueError(f"catalog_build.threshold must be 'stable' or a positive depth in inches; got {self.threshold!r}.")
        for name in ("check_every_hours", "fetch_workers", "workers", "temperature_days"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"catalog_build.{name} must be a whole number of at least 1; got {value!r}.")
        if not 0 <= self.min_free_gb < float("inf"):
            raise ValueError(f"catalog_build.min_free_gb must be a number of at least 0; got {self.min_free_gb!r}.")
        if self.temperature_min_free_gb is not None and not 0 <= self.temperature_min_free_gb < float("inf"):
            raise ValueError(f"catalog_build.temperature_min_free_gb must be a number of at least 0; got {self.temperature_min_free_gb!r}.")
        for name in ("first_start", "last_start"):
            try:
                datetime.strptime(getattr(self, name), "%Y-%m-%dT%H")
            except (TypeError, ValueError):
                raise ValueError(f"catalog_build.{name} must be written YYYY-MM-DDTHH; got {getattr(self, name)!r}.") from None

    @property
    def record_years(self) -> float:
        """The years of window starts, first to last inclusive, at 365.25 days a year."""
        first, last = (datetime.strptime(value, "%Y-%m-%dT%H") for value in (self.first_start, self.last_start))
        return ((last - first).total_seconds() / 86400.0 + 1.0) / 365.25

    @property
    def top(self) -> int:
        """``archive-top``: the storms kept, ``storms_per_year`` times the record's years, rounded down."""
        return int(self.storms_per_year * self.record_years)

    @property
    def temperature_floor_gb(self) -> float:
        """The free space the temperature fetch must keep: ``temperature_min_free_gb``, else ``min_free_gb``."""
        return self.min_free_gb if self.temperature_min_free_gb is None else self.temperature_min_free_gb

    @classmethod
    def from_dict(cls, document: Any, study_file: Path) -> CatalogBuild:
        """Return the block of a study file, its ``stormhub`` path resolved against the file's folder.

        Parameters
        ----------
        document : dict
            The block.
        study_file : pathlib.Path
            The study file.

        Returns
        -------
        CatalogBuild
            The block.

        Raises
        ------
        ValueError
            If the block is not an object, a key is unknown, or a value is refused.
        """
        names = [f.name for f in fields(cls)]
        if not isinstance(document, dict):
            raise ValueError(f"catalog_build must be an object of {names}; got {type(document).__name__}.")
        unknown = sorted(set(document) - set(names))
        if unknown:
            raise ValueError(f"Unknown catalog_build keys: {unknown}; expected {names}.")
        values = dict(document)
        if values.get("stormhub") is not None:
            values["stormhub"] = _expanded(study_file, "catalog_build.stormhub", values["stormhub"])
        if values.get("read_cache_dirs") is not None:
            values["read_cache_dirs"] = tuple(_expanded(study_file, "catalog_build.read_cache_dirs", path) for path in values["read_cache_dirs"])
        return cls(**values)


@dataclass(frozen=True)
class SstStudy:
    """The inputs, folders and recipe of a storm-transposition study.

    Parameters
    ----------
    name : str
        The study's short name, used in file names and records.
    setup : BasinSetup
        The basin's facts for the report; the file's ``basin`` object.
    watershed : pathlib.Path
        The basin polygon: a GeoPackage, a GeoJSON file or a shapefile.
    domain : pathlib.Path
        The transposition domain polygon: its own polygon under ``recipe.domain.method`` ``user``, and ``built_domain``, the
        outline the ``domain`` step writes, under ``slam`` and ``grow`` (a study file then leaves it out).
    data_dir : pathlib.Path
        The machine-local folder of catalogs, grids and work files.
    out_dir : pathlib.Path
        The folder of the report's tables and page.
    catalog : pathlib.Path, optional
        The storm catalog blob. Default ``catalog/<name>.catalog`` under ``data_dir``, built from ``stormhub`` where absent.
    stormhub : pathlib.Path, optional
        The stormhub events folder a blob is built from.
    catalog_years : float, optional
        The length of the record the catalog's storms were identified in. Default 45.915, 1979-02-01 to 2024-12-31.
    catalog_fingerprint : str, optional
        The catalog's content fingerprint; a built catalog that differs is refused. Default None, no check.
    subbasins : pathlib.Path, optional
        A folder of sub-basin polygons, ``<name>.geojson``, or one polygon file of many features. Default None, the basin alone.
    subbasin_field : str, optional
        The attribute that labels each feature of a sub-basin file. Default None: ``name`` for a file, and the file names of a folder.
    atlas14 : pathlib.Path, optional
        The NOAA Atlas 14 CONUS file. Default None, which leaves the Atlas 14 grid and curves out.
    gage_reference : GageReference, optional
        The GHCN-Daily reference. Default None, which leaves it out.
    atlas14_sha256 : str, optional
        The SHA-256 the Atlas 14 file must have. Default None, no check.
    atlas14_cut : tuple of float, optional
        The south, north, west and east of the Atlas 14 cut. Default None, the catalog grid's bounds with a margin.
    record_series : pathlib.Path, optional
        A record of hourly rain per sub-basin, the ``.json`` beside its ``.npz``. Default None, which reads the AORC store.
    met_record : pathlib.Path, optional
        A record of hourly temperature per sub-basin, the ``.json`` beside its ``.npz``, that only the ``meteorology`` step reads for the
        record's side of its temperature and PET tables, so naming it leaves every other step's digest in place. Default None, which reads
        ``record_series``.
    record_supplied : bool, optional
        True when another program wrote the record's tables, so the ``record`` step has nothing to do. Default False.
    anchor_ams : pathlib.Path, optional
        A commented CSV of the annual maxima that calibrate the rate, column ``ams_in``. Default None, the basin's rows of ``por_ams.csv``.
    subbasin_areas : dict, optional
        Each sub-basin's area, mi², unrounded and in basin order. Default None, the areas of ``scales.csv``.
    basin_map : pathlib.Path, optional
        The ``map.json`` the report draws. Default None, which leaves the maps out.
    latitude : float, optional
        The latitude of the Hamon daylight, degrees. Default None, the latitude of the basin's mean cell.
    temperature : pathlib.Path, optional
        A temperature-attached catalog. Default None, which leaves the meteorology step out.
    geometry : pathlib.Path, optional
        The masks file. Default ``geometry.npz`` under ``data_dir``.
    geometry_supplied : bool, optional
        True when another program wrote the masks file. Default False.
    years : tuple of int, optional
        The first and last years of the record. Default 1980 and 2024.
    anchors_t : tuple of float, optional
        The return periods that calibrate the rate: the median of the rates that match the record's Weibull depth at each.
        Default 2, 5 and 10 years.
    diagnostic_anchors_t : tuple of float, optional
        The return periods shown beside them, outside the calibration. Default 20 years.
    anchor_sets : dict of str to tuple of float, optional
        Other anchor lists to test the rate's sensitivity to, by name. Each is read on the run's own exact curves, so it
        needs no new measure; the run keeps its ``anchors_t``. Default none.
    recipe : SstRecipe, optional
        The run's choices. Default the recipe's defaults.
    aorc_cache : pathlib.Path, optional
        The AORC chunk cache a complete record is read from. Default None.
    sampling_map : pathlib.Path, optional
        The ``.shg4k`` map from the domain's cells to the catalog grid. Default None.
    pot_dir : pathlib.Path, optional
        The folder of the complete record and its cubes. Default ``pot`` under ``data_dir``.
    qaqc : QaqcSettings, optional
        The QA/QC step's properties. Default None, its defaults.
    isolated_totals : stochastics.study.sst_steps.isolated_totals.IsolatedTotalSettings, optional
        What the QA/QC step does with a storm total far above its neighbours: the study file's ``qaqc`` keys ``total_isolated``
        and ``total_correct_ratio``, kept out of ``QaqcSettings``. Default None, correct at 5 times the neighbours' median.
    checks : dict, optional
        The report's thresholds as the study file states them, read by the program that draws the page. Default None, its defaults.
    erl_measure : ErlMeasureSettings, optional
        The seed and draw counts of the ``erl`` step's measure (provisional; graded at H = 0 only). Default their defaults.
    domain_source : DomainSource, optional
        What the ``domain`` step builds a SLAM or grown domain from; required by those methods and refused under ``user``.
        Default None.
    observation : ObservationSettings, optional
        The catalog's observation record, which the bootstrap and jackknife limits and a ``catalog-poisson-gpd`` parent read.
        Default None, its defaults.
    basin_index : float, optional
        The basin's mean annual maximum basin-average depth at the critical duration, inches: the index of a ``regional`` parent's
        growth curve, which needs it. Default None.
    catalog_build : CatalogBuild, optional
        How the study builds its catalog from the AORC archive (``sst_steps.catalog_build``); the study then needs no catalog or stormhub
        folder, its ``sampling_map`` defaults to the one the build writes and its ``aorc_cache`` to the Stochastics cache root. Default
        None, a catalog the study supplies.
    elevation_dem : pathlib.Path, optional
        A DEM raster in metres, the terrain of a lapse-rate adjustment under ``recipe.temperature.elevation`` ``dem``, which needs
        it; refused otherwise. Default None. Under ``prism``, the default, the terrain is ``gage_reference.prism_dem``.
    normalized_catalog : {"float32", "zstd-f32"}, optional
        Write the catalog the study measured as a normalized blob (``normalized_catalog_path``): its storms with the QA/QC patch
        written in and divided by the recipe's normal grid, the grid kept as the blob's climatology adjustment, in this payload, for
        programs that read storms from the blob (a routing model) rather than through the study's steps. Default None, no copy.
    normalized_catalog_overflow : pathlib.Path, optional
        A folder for the normalized blob when the catalog's volume lacks room for it: the step writes beside the catalog when it
        fits there, here otherwise, and defers with a warning when neither has room. Needs ``normalized_catalog``. Default None.
    arf : ArfSettings, optional
        How the record's ARF is fitted and whether its sampling uncertainty is carried. Default the per-AEP fit without it.

    Attributes
    ----------
    uncertainty : stochastics.recipe.study.UncertaintyResult
        The recipe's limits as ``resolve_uncertainty`` resolves them at load: the method, the opt-in and the estimator's
        qualification, which ``run_inputs.json`` records.

    Raises
    ------
    ValueError
        If an anchor list cannot calibrate a rate, the catalog has no source, a basin input is not a polygon file the steps read, a
        built domain lacks its source or is given a polygon, the uncertainty resolver's gate refuses the method, or the recipe holds
        an option the rainfall path cannot run yet.
    """

    name: str
    setup: BasinSetup
    watershed: Path
    domain: Path
    data_dir: Path
    out_dir: Path
    catalog: Path | None = None
    stormhub: Path | None = None
    catalog_years: float = 45.915
    catalog_fingerprint: str | None = None
    subbasins: Path | None = None
    subbasin_field: str | None = None
    atlas14: Path | None = None
    gage_reference: GageReference | None = None
    atlas14_sha256: str | None = None
    atlas14_cut: tuple[float, float, float, float] | None = None
    record_series: Path | None = None
    met_record: Path | None = None
    record_supplied: bool = False
    anchor_ams: Path | None = None
    subbasin_areas: dict | None = None
    basin_map: Path | None = None
    latitude: float | None = None
    temperature: Path | None = None
    geometry: Path | None = None
    geometry_supplied: bool = False
    years: tuple[int, int] = (1980, 2024)
    anchors_t: tuple[float, ...] = (2.0, 5.0, 10.0)
    diagnostic_anchors_t: tuple[float, ...] = (20.0,)
    anchor_sets: dict[str, tuple[float, ...]] = field(default_factory=dict)
    recipe: SstRecipe = field(default_factory=lambda: _recipe_type()())
    aorc_cache: Path | None = None
    sampling_map: Path | None = None
    pot_dir: Path | None = None
    qaqc: Any = None
    isolated_totals: Any = None
    checks: Any = None
    erl_measure: ErlMeasureSettings = field(default_factory=ErlMeasureSettings)
    domain_source: DomainSource | None = None
    observation: ObservationSettings | None = None
    basin_index: float | None = None
    catalog_build: CatalogBuild | None = None
    elevation_dem: Path | None = None
    normalized_catalog: str | None = None
    normalized_catalog_overflow: Path | None = None
    arf: ArfSettings = field(default_factory=ArfSettings)

    def __post_init__(self) -> None:
        """Fill the default paths, and refuse what the study cannot run (the class's Raises)."""
        from stochastics.study.sst import rainfall_refusals

        if self.normalized_catalog_overflow is not None and self.normalized_catalog is None:
            raise ValueError(f"Study {self.name}: normalized_catalog_overflow needs normalized_catalog, the payload of the blob it holds.")
        if self.normalized_catalog is not None and self.normalized_catalog not in NORMALIZED_PAYLOADS:
            raise ValueError(f"Study {self.name}: normalized_catalog must be one of {list(NORMALIZED_PAYLOADS)}; got "
                             f"{self.normalized_catalog!r}.")
        if not isinstance(self.recipe, _recipe_type()):
            raise TypeError(f"Study {self.name}: recipe must be an SstRecipe; got {type(self.recipe).__name__}.")
        if not isinstance(self.erl_measure, ErlMeasureSettings):
            raise TypeError(f"Study {self.name}: erl_measure must be an ErlMeasureSettings; got {type(self.erl_measure).__name__}.")
        if not isinstance(self.arf, ArfSettings):
            raise TypeError(f"Study {self.name}: arf must be an ArfSettings; got {type(self.arf).__name__}.")
        if self.observation is not None and not isinstance(self.observation, ObservationSettings):
            raise TypeError(f"Study {self.name}: observation must be an ObservationSettings; got {type(self.observation).__name__}.")
        if self.basin_index is not None and (isinstance(self.basin_index, bool) or not isinstance(self.basin_index, (int, float))
                                             or not 0 < self.basin_index < float("inf")):
            raise ValueError(f"Study {self.name}: basin_index must be a positive number of inches; got {self.basin_index!r}.")
        from stochastics.recipe.study import resolve_uncertainty

        object.__setattr__(self, "uncertainty", resolve_uncertainty(self.recipe))
        self._check_domain()
        refused = rainfall_refusals(self.recipe)
        if refused:
            raise ValueError(f"Study {self.name}: the rainfall path cannot run this recipe. " + " ".join(refused))
        if self.recipe.sampling.design == "parametric" and (self.normalized_catalog is None or self.recipe.normal_grid.name == "none"):
            raise ValueError(f"Study {self.name}: sampling.design parametric draws its curves from the normalized catalog, the "
                             "storms with the QA/QC patch written in and divided by the normal grid; set normalized_catalog (zstd-f32 "
                             "or float32) and a normal grid other than none.")
        self._check_basin_inputs()
        self._check_elevation()
        lists ={"anchors_t": self.anchors_t, **{f"anchor_sets[{key!r}]": value for key, value in self.anchor_sets.items()}}
        for name, anchors in {**lists, "diagnostic_anchors_t": self.diagnostic_anchors_t}.items():
            if len(set(anchors)) != len(anchors) or not all(1.0 < t < float("inf") for t in anchors) or (name in lists and not anchors):
                raise ValueError(f"Study {self.name}: {name} {list(anchors)} must hold distinct return periods above 1 year"
                                 f"{', at least one' if name in lists else ''}.")
        if CALIBRATION_ANCHORS in self.anchor_sets:
            raise ValueError(f"Study {self.name}: the anchor set name {CALIBRATION_ANCHORS!r} is the run's own anchors_t.")
        if self.pot_dir is None:
            object.__setattr__(self, "pot_dir", self.data_dir / "pot")
        if self.catalog is None:
            object.__setattr__(self, "catalog", self.data_dir / "catalog" / f"{self.name}.catalog")
        if self.geometry is None:
            object.__setattr__(self, "geometry", self.data_dir / "geometry.npz")
        if self.catalog_build is not None:
            if not isinstance(self.catalog_build, CatalogBuild):
                raise TypeError(f"Study {self.name}: catalog_build must be a CatalogBuild; got {type(self.catalog_build).__name__}.")
            if self.stormhub is not None:
                raise ValueError(f"Study {self.name}: catalog_build builds the catalog from the archive and stormhub reads one from a stormhub "
                                 "build; give one. A stormhub build to compare with goes in catalog_build.stormhub.")
            if self.sampling_map is None:
                object.__setattr__(self, "sampling_map", self.archive_dir / f"{self.name}.shg4k")
            if self.aorc_cache is None:
                from stochastics.gridded.cache import default_cache_root

                object.__setattr__(self, "aorc_cache", default_cache_root())
        elif self.stormhub is None and not self.catalog.exists():
            raise ValueError(f"Study {self.name}: no catalog at {self.catalog}, no stormhub folder and no catalog_build to build one from.")

    def _check_domain(self) -> None:
        """Refuse a built domain without its source or with a polygon of its own, and a source under a user domain."""
        method = self.recipe.domain.method
        if method == "user":
            if self.domain_source is not None:
                raise ValueError(f"Study {self.name}: domain_source names what a SLAM or grown domain is built from, but domain.method is user; "
                                 "drop domain_source, or choose the method it builds.")
            return
        if self.domain_source is not None and not isinstance(self.domain_source, DomainSource):
            raise TypeError(f"Study {self.name}: domain_source must be a DomainSource; got {type(self.domain_source).__name__}.")
        missing = list(DOMAIN_SOURCE_KEYS[method]) if self.domain_source is None else self.domain_source.missing(method)
        if missing:
            raise ValueError(f"Study {self.name}: domain.method {method} builds the domain in the domain step from domain_source; "
                             f"it lacks {', '.join(missing)}.")
        if method == "grow" and self.recipe.domain.grow.barrier is None:
            raise ValueError(f"Study {self.name}: domain.method grow plans its search grid on a barrier; name at least one in the recipe's "
                             "domain.grow.barriers (layer, field, codes and kind), the widest first.")
        if method == "slam" and Path(self.watershed).suffix.lower() not in (".geojson", ".json"):
            raise ValueError(f"Study {self.name}: domain.method slam reads the watershed as GeoJSON in longitude and latitude; "
                             f"{Path(self.watershed).name} is not a GeoJSON file.")
        if Path(self.domain) != self.built_domain:
            raise ValueError(f"Study {self.name}: domain.method {method} domain is built, not supplied: leave domain out of the study file (it is "
                             f"{self.built_domain}, which the domain step writes); got {self.domain}.")

    def _check_elevation(self) -> None:
        """Refuse a lapse rate without the terrain it reads, and an ``elevation_dem`` that no lapse rate reads."""
        source = self.recipe.temperature.elevation_source
        if self.elevation_dem is not None and source != "dem":
            raise ValueError(f"Study {self.name}: elevation_dem is the terrain of a lapse rate under temperature.elevation dem; "
                             f"the recipe's is {source or 'unset (no lapse rate)'}. Drop elevation_dem, or set temperature.elevation dem.")
        if source == "prism" and self.gage_reference is None:
            raise ValueError(f"Study {self.name}: temperature.lapse_rate reads its terrain from temperature.elevation prism, the "
                             "study's gage_reference.prism_dem, and the study has no gage_reference; give one, or set temperature.elevation "
                             "dem with the study file's elevation_dem.")
        if source == "dem" and self.elevation_dem is None:
            raise ValueError(f"Study {self.name}: temperature.elevation dem reads the study file's elevation_dem, which it does not give.")

    @property
    def elevation_path(self) -> Path | None:
        """The DEM a lapse-rate adjustment reads: ``gage_reference.prism_dem`` or ``elevation_dem``; None without a lapse rate."""
        source = self.recipe.temperature.elevation_source
        if source is None:
            return None
        return Path(self.gage_reference.prism_dem if source == "prism" else self.elevation_dem)

    def _check_basin_inputs(self) -> None:
        """Refuse a watershed or sub-basin file the steps cannot read, and a sub-basin field without a sub-basin file."""
        if Path(self.watershed).suffix.lower() not in POLYGON_SUFFIXES:
            raise ValueError(f"Study {self.name}: the watershed {Path(self.watershed).name} is not a polygon file the steps read; "
                             f"give one of {', '.join(POLYGON_SUFFIXES)}.")
        if self.subbasins is None:
            if self.subbasin_field is not None:
                raise ValueError(f"Study {self.name}: subbasin_field {self.subbasin_field!r} names a field of a sub-basin file, but the study has no sub-basins.")
            return
        if self.subbasins_file:
            if self.subbasin_field is None:
                object.__setattr__(self, "subbasin_field", DEFAULT_SUBBASIN_FIELD)
            if not isinstance(self.subbasin_field, str) or not self.subbasin_field:
                raise ValueError(f"Study {self.name}: subbasin_field must name a field of {Path(self.subbasins).name}; got {self.subbasin_field!r}.")
        elif Path(self.subbasins).suffix:
            raise ValueError(f"Study {self.name}: the sub-basins {Path(self.subbasins).name} are neither a folder of GeoJSON files nor a polygon "
                             f"file the steps read ({', '.join(POLYGON_SUFFIXES)}).")
        elif self.subbasin_field is not None:
            raise ValueError(f"Study {self.name}: subbasin_field names a field of a sub-basin file, but the sub-basins are a folder of GeoJSON "
                             "files, each labelled by its file name.")

    @classmethod
    def from_file(cls, path: str | Path) -> SstStudy:
        """Read a study file.

        Parameters
        ----------
        path : str or pathlib.Path
            A JSON object of the fields, with ``basin`` for ``setup``, ``recipe`` for the options, ``qaqc`` and ``checks`` for the
            QA/QC properties and the report's thresholds, and ``erl_measure`` for the record-length measure's seed and draws.

        Returns
        -------
        SstStudy
            The study.

        Raises
        ------
        ValueError
            If a key is unknown, a required key is missing, a value or a combination of the recipe is refused, the recipe and a
            top-level ``hamon_coefficient`` disagree, the recipe still sets the record-length measure's keys under
            ``sampling.rainfall``, or a path names an environment variable that is not set.
        """
        path = Path(path).resolve()
        document = json.loads(path.read_text("utf-8"))
        if not isinstance(document.get("basin"), dict):
            raise ValueError(f"Missing study keys: ['basin'] in {path.name}; it holds the basin's facts.")
        _refuse_moved_erl_keys(path, document.get("recipe"))
        if "erl_measure" in document:
            document["erl_measure"] = ErlMeasureSettings.from_dict(document["erl_measure"])
        if "arf" in document:
            document["arf"] = ArfSettings.from_dict(document["arf"])
        if document.get("observation") is not None:
            document["observation"] = ObservationSettings.from_dict(document["observation"])
        if document.get("catalog_build") is not None:
            document["catalog_build"] = CatalogBuild.from_dict(document["catalog_build"], path)
        document["setup"] = BasinSetup(**document.pop("basin"))
        recipe = _recipe_type().from_dict(document.get("recipe"))
        if "hamon_coefficient" in document:
            stated = document.pop("hamon_coefficient")
            if recipe.temperature.hamon_coefficient not in (stated, type(recipe)().temperature.hamon_coefficient):
                raise ValueError(f"Study {document.get('name')}: hamon_coefficient {stated!r} and recipe.temperature.hamon_coefficient "
                                 f"{recipe.temperature.hamon_coefficient!r} disagree; give it once, in the recipe.")
            recipe = recipe.with_options(temperature={"hamon_coefficient": stated})
        document["recipe"] = recipe
        if "qaqc" in document:
            from stochastics.study.sst_steps.isolated_totals import split_settings
            from stochastics.study.sst_steps.qaqc import QaqcSettings

            raw = document["qaqc"]
            block, document["isolated_totals"] = split_settings(raw)
            # A block of only the rule's keys leaves no QA/QC property; anything not an object is refused, as before.
            document["qaqc"] = None if isinstance(raw, dict) and block is None else QaqcSettings.from_dict(block)
        if document.get("checks") is not None and not isinstance(document["checks"], dict):
            raise ValueError(f"Study {document.get('name')}: checks must be an object of the report's thresholds; "
                             f"got {type(document['checks']).__name__}.")
        known = fields(cls)
        unknown = set(document) - {f.name for f in known}
        if unknown:
            raise ValueError(f"Unknown study keys: {sorted(unknown)}.")
        built = recipe.domain.method != "user" and "domain" not in document
        if document.get("domain_source") is not None:
            document["domain_source"] = DomainSource.from_dict(document["domain_source"], path)
            barriers = recipe.domain.grow.barriers if recipe.domain.method == "grow" else ()
            if barriers:
                layers = tuple(_expanded(path, f"recipe.domain.grow.barriers[{k}].layer", barrier.layer) for k, barrier in enumerate(barriers))
                document["domain_source"] = replace(document["domain_source"], barrier_layer=layers[0], barrier_layers=layers)
        required = {f.name for f in known if f.default is MISSING and f.default_factory is MISSING}
        missing = required - set(document) - ({"domain"} if built else set())  # a built domain is the domain step's outline
        if missing:
            raise ValueError(f"Missing study keys: {sorted(missing)}.")
        for name in _PATHS:
            if document.get(name) is not None:
                document[name] = _expanded(path, name, document[name])
        if document.get("gage_reference") is not None:
            block = document["gage_reference"]
            retired = sorted(set(block) & set(RETIRED_GAGE_KEYS))
            if retired:
                raise ValueError("The gage_reference keys " + ", ".join(retired) + " are retired (the reference is the regional GHCN "
                                 "curve times the record's ARF). Replace each: " + "; ".join(f"{k} by {RETIRED_GAGE_KEYS[k]}" for k in retired) + ".")
            absent = [name for name in _GAGE_PATHS if block.get(name) is None]
            if absent:
                raise ValueError(f"Missing gage_reference keys: {absent}.")
            paths = [*_GAGE_PATHS, *(name for name in _GAGE_OPTIONAL_PATHS if block.get(name) is not None)]
            document["gage_reference"] = GageReference(**(block | {name: _expanded(path, f"gage_reference.{name}", block[name]) for name in paths}))
        if built:
            document["domain"] = document["data_dir"] / DOMAIN_FOLDER / DOMAIN_OUTLINE
        for name in ("years", "anchors_t", "diagnostic_anchors_t", "atlas14_cut"):
            if name in document:
                document[name] = tuple(document[name])
        if "anchor_sets" in document:
            document["anchor_sets"] = {str(key): tuple(float(t) for t in value) for key, value in document["anchor_sets"].items()}
        return cls(**document)

    def grow_barrier_specs(self) -> list[dict[str, Any]]:
        """Return the barriers of a grown domain in the recipe's order, their layers resolved (``stochastics.domain.grow.barrier.units_of``).

        Returns
        -------
        list of dict
            Per barrier of ``recipe.domain.grow.barriers``: ``layer`` (the resolved ``DomainSource.barrier_layers`` entry, else
            the recipe's layer), ``field``, ``codes``, ``union_basin`` and ``kind`` (``hard`` or ``soft``).

        Raises
        ------
        ValueError
            If the recipe names no barrier.
        """
        barriers = self.recipe.domain.grow.barriers
        if not barriers:
            raise ValueError(f"Study {self.name}: the recipe names no domain.grow.barriers.")
        source = self.domain_source
        resolved = source.barrier_layers if source is not None and len(source.barrier_layers) == len(barriers) else ()
        if not resolved and source is not None and source.barrier_layer is not None:
            resolved = (source.barrier_layer, *(Path(barrier.layer) for barrier in barriers[1:]))
        layers = resolved or tuple(Path(barrier.layer) for barrier in barriers)
        return [{"layer": str(layer), "field": barrier.field, "codes": list(barrier.codes), "union_basin": barrier.union_basin, "kind": barrier.kind}
                for layer, barrier in zip(layers, barriers, strict=True)]

    def grow_barrier_spec(self) -> dict[str, Any]:
        """Return the barrier the search grid of a grown domain is planned on: the first of ``grow_barrier_specs``.

        Returns
        -------
        dict
            ``layer``, ``field``, ``codes``, ``union_basin`` and ``kind`` of the first barrier of
            ``recipe.domain.grow.barriers``.

        Raises
        ------
        ValueError
            If the recipe names no barrier.
        """
        return self.grow_barrier_specs()[0]

    @property
    def hamon_coefficient(self) -> float:
        """The Hamon coefficient of the potential ET, ``recipe.temperature.hamon_coefficient``."""
        return self.recipe.temperature.hamon_coefficient

    @property
    def duration_hours(self) -> int:
        """The critical duration in whole hours, the window of the record's sums and the AORC grids."""
        hours = self.recipe.critical_duration_hours
        if hours != round(hours):
            raise ValueError(f"Study {self.name}: the hourly record and the AORC grids need a whole number of hours; the critical duration is {hours:g}.")
        return round(hours)

    @property
    def subbasins_file(self) -> bool:
        """True when the sub-basins are one polygon file rather than a folder of GeoJSON files."""
        return self.subbasins is not None and Path(self.subbasins).suffix.lower() in POLYGON_SUFFIXES

    @property
    def built_domain(self) -> Path:
        """The outline the ``domain`` step writes for a SLAM or grown domain, ``domain/domain.geojson`` under ``data_dir``."""
        return Path(self.data_dir) / DOMAIN_FOLDER / DOMAIN_OUTLINE

    @property
    def archive_dir(self) -> Path:
        """The folder of a built catalog's scan geometry, sampling map, statistics, ranking and run reports, ``archive`` under ``data_dir``."""
        return Path(self.data_dir) / ARCHIVE_FOLDER

    @property
    def work(self) -> Path:
        """The folder of the measures and other work files."""
        return self.data_dir / "rainfall"

    @property
    def normals(self) -> Path:
        """The folder of the normal grids."""
        return self.data_dir / "normal-grid"

    @property
    def stack(self) -> Path:
        """The folder of the record's yearly cell maxima over the critical duration; ``aorc-grid-<hours>h`` past the default."""
        hours = self.recipe.critical_duration_hours
        return self.data_dir / ("aorc-grid" if hours == DEFAULT_DURATION_HOURS else f"aorc-grid-{hours:g}h")

    @property
    def tables(self) -> Path:
        """The folder of the report's tables."""
        return self.out_dir / "rainfall"

    @property
    def climatology(self) -> Path:
        """The folder of the basin's storm climatology."""
        return self.out_dir / "climatology"

    @property
    def stamps(self) -> Path:
        """The folder of the steps' records of what they last read."""
        return self.data_dir / "recipe-stamps"

    @property
    def totals(self) -> Path:
        """Every storm's total field."""
        return self.work / "storm_totals.npy"

    @property
    def totals_qc(self) -> Path:
        """The totals after QA/QC."""
        return self.work / "storm_totals_qc.npy"

    @property
    def normalized_catalog_path(self) -> Path | None:
        """The normalized blob the ``normalized_catalog`` step writes beside the catalog, ``<stem>.normalized.catalog``; None without a catalog."""
        return None if self.catalog is None else self.catalog.with_name(f"{self.catalog.stem}.normalized.catalog")

    @property
    def scales_csv(self) -> Path:
        """The scales and their member sub-basins."""
        return self.tables / "scales.csv"

    @property
    def basin_only(self) -> bool:
        """True while the study has no sub-basins."""
        return self.subbasins is None


def _refuse_moved_erl_keys(study_file: Path, recipe: Any) -> None:
    """Refuse a recipe that sets the record-length measure's keys under ``sampling.rainfall``, naming where each now belongs.

    Raises
    ------
    ValueError
        If ``recipe.sampling.rainfall`` holds any of ``ERL_MOVED_KEYS``.
    """
    sampling = recipe.get("sampling") if isinstance(recipe, dict) else None
    rainfall = sampling.get("rainfall") if isinstance(sampling, dict) else None
    moved = sorted(key for key in ERL_MOVED_KEYS if isinstance(rainfall, dict) and key in rainfall)
    if moved:
        where = ", ".join(f"recipe.sampling.rainfall.{key} -> erl_measure.{ERL_MOVED_KEYS[key]}" for key in moved)
        raise ValueError(f"Study file {study_file.name}: the effective-record-length measure's settings moved to the study file's top-level "
                         f"erl_measure block ({where}); move them there.")


def _expanded(study_file: Path, key: str, value: str) -> Path:
    """Return a study path with its environment variables expanded, resolved against the study file's folder.

    Raises
    ------
    ValueError
        If a variable the path names is not set.
    """
    text = os.path.expandvars(str(value))
    if "$" in text:
        raise ValueError(f"Study file {study_file.name}: {key} {value!r} names an environment variable that is not set.")
    return (study_file.parent / text).resolve()


def _recipe_type() -> type:
    """Return ``SstRecipe``, the Stochastics options schema, imported at first use."""
    from stochastics.recipe.options import SstOptions

    return SstOptions
