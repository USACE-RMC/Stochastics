"""The options of a storm-transposition (SST) study: every choice, its default, its checks and its description.

A study file's ``recipe`` block holds one section per choice, and ``SstOptions.from_dict`` reads it: an unknown key, a value
out of range and a combination that cannot run are refused, each with a message that names the key. ``SstOptions.describe``
returns one ``OptionRow`` per setting in force, with its label, its value in words, whether it is the default, and the path
that uses it: ``rainfall``, the exact rainfall-frequency run that ends in the Nonparametric SST report; ``routed``, an event
run routed through a basin model; or ``both``. A program that runs one path names the other path's rows as not changing its
numbers. This module is the one definition of the options; a program that reads them holds no second copy.

The sections, with their defaults:

- ``domain``: ``method`` ``user`` (the study's own polygon), ``slam`` (the SLAM-SIGSIM port in ``stochastics.domain``) or
  ``grow`` (homogeneous region growth, ``stochastics.domain.grow.build``: the largest region round the basin, within its hard
  barriers, whose storms are like the basin's and whose annual maxima pass Hosking and Wallis's heterogeneity measure), with the
  settings of the chosen method.
- ``critical_duration_hours``: 72. The duration a pair's depth is measured over; the normal grids, the record and the measure
  follow it.
- ``normal_grid``: ``source`` ``default`` (Atlas 14 where it covers the catalog, otherwise the AORC mean annual maximum),
  ``none``, ``atlas14``, ``aorc-mean`` (each cell's mean annual maximum, the index-flood index; no AEP) or ``aorc-ari``;
  ``return_period`` 100 years for Atlas 14 and 2 for AORC (``aorc-10`` is the 10-year grid); ``smoothing`` of the AORC grids,
  ``split-year`` (the split-year test) or a width in km.
- ``arrivals``: ``rate`` ``calibrated`` (at the study's anchors), ``counted`` (the storm-count likelihood) or ``fixed``
  (``fixed_rate`` storms a year); ``process`` ``poisson``; ``calibrator`` ``exact_enumeration``; ``ties`` ``strict``.
- ``parent``: ``kind`` ``none`` (nonparametric), ``user``, ``catalog-poisson-gpd``, ``catalog-pooled-gpd`` or ``regional``;
  ``below_threshold`` ``empirical``; for ``catalog-pooled-gpd``, ``season`` ``pooled`` (``seasonal`` takes optional
  ``change_points``); for ``regional``,
  ``regional_family`` ``GEV`` (Hosking and Wallis's Z reported only; ``auto`` chooses by Z) and ``regional_simulation``
  ``correlated``.
- ``storm_sampling``: ``law`` ``seasonal`` or ``non-seasonal``; the seasonal weight's ``harmonics`` (2) and
  ``target_depth_in`` (2 in); ``normalize_above_in``, the threshold over whose mass a counted or stated rate is
  normalized (``stochastics.catalog.seasonal.rate_above_threshold``), by default ``target_depth_in``.
- ``temperature``: ``mode`` ``co-transposed`` or ``none``; ``pet`` ``hamon`` or ``none``; ``hamon_coefficient`` 0.0065;
  ``lapse_rate`` ``none``, a positive constant in K/m or ``monthly-estimated``, the elevation adjustment of the transposed
  temperature; and, with a rate, ``elevation`` ``prism`` (the study's ``gage_reference.prism_dem``, by default) or ``dem``
  (the study file's ``elevation_dem``).
- ``initial_conditions``: ``mode`` ``per-year``, ``per-event`` or ``fixed``; the seasonal ``window``; the ``state_pool``.
- ``sampling``: ``design`` ``exact``, ``monte-carlo``, ``stratified``, ``importance`` or ``parametric`` (the parent's
  magnitudes on the catalog's patterns, ``scope`` ``annual`` strata of ``bins`` bins or ``poisson`` years, and its
  ``pattern_pairing``, ``knn`` over ``pattern_neighbours`` storms or ``rank-band``); the routed
  run's plan, count, seed, realizations and uncertainty mode; and ``rainfall``, the seeds and draw counts of the rainfall
  path's sampled products.
- ``catalog``: how the catalog's storms were selected (``top``, ``groups`` or ``pot``), or as the catalog was built.
- ``uncertainty``: ``method`` ``order-statistics``, ``bootstrap`` or ``jackknife``; ``erl`` ``computed`` or a stated number of
  years.

Flat keys of earlier study files still read (``FLAT_KEYS``): ``arrival``, ``arrival_rate``, ``normal_grid`` as a grid name,
``storm_law``, ``temperature`` and ``initial_conditions`` as a mode, ``state_pool``, ``uncertainty`` as a method and ``erl``.
``SstOptions.flat_choices`` returns those ten keys as earlier programs wrote them, and ``SstOptions.changes_beyond_flat``
whatever else differs from the defaults, so a record or digest of a default run keeps its earlier form.
"""

from __future__ import annotations

import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import MISSING, dataclass, field, fields
from typing import Any

from stochastics._experimental import EXPERIMENTAL_DOMAIN_METHODS, EXPERIMENTAL_METHODS, require_experimental
from stochastics.domain.pipeline import DOMAIN_MODES
from stochastics.domain.similarity import BOOTSTRAP_TRIALS
from pynumerics.distributions import FAMILIES
from stochastics.transposition.depth_table import EXCEEDANCE_CONVENTIONS
from stochastics.transposition.rate import CALIBRATION_METHODS

__all__ = [
    "AORC_RETURN_PERIOD", "ARRIVAL_PROCESSES", "ARRIVAL_RATES", "ATLAS14_RETURN_PERIOD", "BARRIER_BUFFER_RULE", "BELOW_THRESHOLD_RULES",
    "CATALOG_SELECTIONS", "DOMAIN_METHODS", "ELEVATION_SOURCES", "FLAT_KEYS", "FLAT_TOKENS", "IC_MODES", "IC_WINDOWS", "LAPSE_RATES", "MAX_LAPSE_RATE", "NORMAL_SOURCES", "OPTION_PATHS", "PARENT_FORMS", "PARENT_KINDS", "PARENT_SEASONS", "PARAMETRIC_BINS", "PARAMETRIC_SCOPES", "PET_METHODS", "REGIONAL_FAMILIES", "REGIONAL_SIMULATIONS", "SAMPLING_DESIGNS", "SAMPLING_PLANS",
    "SAMPLING_UNITS", "SCORE_TEST", "SLAM_COMPOSITES", "SLAM_MODES", "SLAM_STATISTICS", "STATE_POOLS", "STORM_LAWS", "STUDY_HAMON_COEFFICIENT",
    "TEMPERATURE_MODES", "UNCERTAINTY_METHODS", "UNCERTAINTY_MODES", "ArrivalSettings", "BARRIER_KINDS", "BarrierSettings", "CatalogSettings",
    "DomainSettings", "GrowSettings", "InitialConditionSettings", "NormalGridSettings",
    "OptionRow", "ParentSettings", "RainfallSampling", "SamplingSettings", "SlamSettings", "SstOptions", "StatePoolSettings",
    "StormSamplingSettings", "TemperatureSettings", "UncertaintySettings", "UserParent",
]

OPTION_PATHS = ("rainfall", "routed", "both")
"""The paths a setting can change: the exact rainfall run, a routed event run, or both."""

DOMAIN_METHODS = ("user", "slam", "grow")
"""How the transposition domain is drawn: the study's polygon, SLAM, or homogeneous region growth."""

SLAM_MODES = tuple(mode for mode in DOMAIN_MODES if mode != "none")
"""The SLAM domain modes a study may run: similarity growth (``SIM``) or the significance test (``SIG``)."""

SLAM_STATISTICS = ("l-location", "l-cv", "l-skewness", "l-kurtosis")
"""The L-moment statistics SLAM tests, the fields of ``stochastics.domain.SimilarityPValues``."""

SLAM_COMPOSITES = ("mean", "median")
"""The composites SLAM's bootstrap tests (``stochastics.domain.bootstrap_l_moments``)."""

BARRIER_BUFFER_RULE = "furthest-outside-plus-cell"
"""The barrier's buffer: the watershed's furthest point outside the barrier plus one grid cell."""

NORMAL_SOURCES = ("default", "none", "atlas14", "aorc-mean", "aorc-ari")
"""The normal grid's sources; ``default`` is Atlas 14 where it covers the catalog, otherwise ``aorc-mean``."""

ATLAS14_RETURN_PERIOD = 100.0
"""The Atlas 14 grid's default return period, years."""

AORC_RETURN_PERIOD = 2.0
"""The AORC frequency grid's default return period, years."""

ARRIVAL_RATES = ("calibrated", "counted", "fixed")
"""How the arrival rate is set."""

ARRIVAL_PROCESSES = ("poisson", "negative-binomial", "binomial", "empirical", "water-year-coupled", "block", "whole")
"""The storm-count processes; ``block`` and ``whole`` are the routed harness's diagnostic layouts of earlier study files."""

PARENT_KINDS = ("none", "user", "catalog-poisson-gpd", "catalog-pooled-gpd", "regional")
"""The parent distributions: none (nonparametric), the user's, the catalog's Poisson-GPD of its storms, the basin-average
GPD of the catalog's pooled (storm, placement) pairs, or the grown domain's growth curve."""

PARENT_BANDS = ("refit", "storm-rate", "annual-beta")
"""The parametric curve's bands (``parent.band``): simulate-and-refit, the rate interval through the parent, or the annual Beta."""

PARENT_SEASONS = ("pooled", "seasonal")
"""The forms of ``catalog-pooled-gpd``: one GPD of the pooled pairs, or the two-season Coles point process."""

REGIONAL_FAMILIES = ("GEV", "auto", "GLO", "GNO", "PE3", "KappaFour")
"""The regional growth curve's family: ``GEV`` (the default), ``auto`` (chosen by Hosking and Wallis's Z) or a stated one, by
Hosking's abbreviation."""

REGIONAL_SIMULATIONS = ("correlated", "independent")
"""How the regions simulated behind Z draw their sites: correlated as the observed sites are, or independent (Hosking's
``REGTST``, RMC.Numerics ``RegionalHomogeneityTest``)."""

SCORE_TEST = "score-test"
"""The ``parent.threshold`` that asks the blocked score test to choose the threshold among ``parent.threshold_candidates``."""

PARENT_FORMS = ("annual", "pot-gpd")
"""The forms of a user parent: an annual-maximum distribution, or a Poisson-GPD over a threshold."""

BELOW_THRESHOLD_RULES = ("empirical", "zero-event", "scale")
"""What a parametric parent does below its threshold."""

STORM_LAWS = ("seasonal", "non-seasonal")
"""The storm laws; ``exposure``, the earlier name of ``non-seasonal``, still reads."""

TEMPERATURE_MODES = ("co-transposed", "none")
"""How temperature travels with a storm."""

PET_METHODS = ("hamon", "none")
"""How potential evapotranspiration is computed from the temperature."""

STUDY_HAMON_COEFFICIENT = 0.0065
"""The study default of the Hamon coefficient, HEC-HMS's. ``stochastics.apply.temperature.DEFAULT_HAMON_COEFFICIENT`` holds the
apply kernel's default, 0.0055; the two differ on purpose and each run reports the value it used."""

LAPSE_RATES = ("none", "monthly-estimated")
"""The named lapse rates of ``temperature.lapse_rate``; a positive number in K/m is the third form, one constant rate."""

MAX_LAPSE_RATE = 0.0098
"""The largest constant lapse rate accepted, K/m: the dry adiabatic rate, which also catches a rate given in K/km."""

ELEVATION_SOURCES = ("prism", "dem")
"""The terrain of a lapse-rate adjustment: the study's PRISM 800-m DEM (``gage_reference.prism_dem``) or its ``elevation_dem``."""

IC_MODES = ("per-year", "per-event", "fixed")
"""How an event's initial conditions are drawn."""

IC_WINDOWS = ("seasonal-kernel", "season", "date")
"""The window of record days an event's state is drawn from."""

STATE_POOLS = ("all-days", "gated", "storm-starts", "storm-starts-depth")
"""The record days that can stand before a storm."""

SAMPLING_DESIGNS = ("exact", "monte-carlo", "stratified", "importance", "parametric")
"""The sampling designs; ``exact`` is the rainfall path's deterministic enumeration, ``parametric`` the parent's magnitudes
on the catalog's patterns (``stochastics.recipe.sst``)."""

PARAMETRIC_SCOPES = ("annual", "poisson")
"""The layouts of the parametric design: strata of the annual non-exceedance, or Poisson synthetic years."""

PARAMETRIC_BINS = 20
"""The default strata of the parametric design's annual scope."""

PATTERN_PAIRINGS = ("knn", "rank-band")
"""How the parametric design pairs a magnitude with a pattern (``stochastics.sampling.pattern_pairing``)."""

SAMPLING_PLANS = ("monte-carlo", "latin-hypercube")
"""How a routed run's uniforms are drawn."""

SAMPLING_UNITS = ("years", "events")
"""What a routed run counts."""

UNCERTAINTY_MODES = ("point-estimate", "predictive", "full-uncertainty")
"""A routed run's uncertainty mode (the event recipe's ``PointEstimate``, ``Predictive`` and ``FullUncertainty``)."""

CATALOG_SELECTIONS = ("top", "groups", "pot")
"""How a catalog's storms were selected: the deepest each year, storm groups, or peaks over a threshold."""

UNCERTAINTY_METHODS = ("storm-rate", "annual-beta", "order-statistics", "bootstrap", "jackknife")
"""The methods of the frequency curve's limits; ``order-statistics`` is the annual Beta's earlier name and still reads as it."""

INTERVAL_METHODS = ("storm-rate", "annual-beta")
"""The two intervals at a record length, read back through the curve; the other methods resample the catalog."""

ERL_VALUES = ("h-zero", "with-h")
"""The computed record lengths an interval can read (``uncertainty.erl_value``)."""

OVERLAP_TAILS = ("hold", "read")
"""The overlap curve's rule outside the graded AEPs (``uncertainty.overlap_tail``)."""

RESAMPLER_COUNT_LAWS = ("refit", "fixed-shape")
"""The bootstrap's and the jackknife's count-law policies (``uncertainty.count_law``)."""

RESAMPLER_SELECTION_WEIGHTS = ("refit", "fixed")
"""Their selection-weight policies (``uncertainty.selection_weights``)."""

FLAT_KEYS = ("arrival", "arrival_rate", "normal_grid", "storm_law", "temperature", "initial_conditions", "state_pool", "uncertainty", "erl",
             "critical_duration_hours")
"""The flat keys of earlier study files' ``recipe`` blocks, which still read."""

FLAT_TOKENS = {
    "arrival": ("poisson", "coupled", "block", "whole"),
    "normal_grid": ("default", "atlas14-100", "aorc-mean", "aorc-2", "aorc-10", "none"),
    "storm_law": ("seasonal", "exposure"),
    "temperature": ("co-transposed",),
    "initial_conditions": ("per-year", "per-event"),
    "state_pool": STATE_POOLS,
    "uncertainty": ("order statistics",),
}
"""The values earlier study files wrote under each flat key."""

_FLAT_ARRIVAL = {"coupled": "water-year-coupled"}
"""The earlier names of arrival processes."""

_FLAT_UNCERTAINTY = "order statistics"
"""The earlier name of ``order-statistics``."""

_NORMAL_NAME = re.compile(r"^(atlas14|aorc)-([0-9]+(?:\.[0-9]+)?)$")
"""A grid name with a return period: ``atlas14-100``, ``aorc-2``, ``aorc-10``."""


def _where(path: str, name: str) -> str:
    """Return a setting's dotted key."""
    return f"{path}.{name}" if path else name


def _is_number(value: Any) -> bool:
    """Return whether a value is a real number, not a boolean."""
    return isinstance(value, int | float) and not isinstance(value, bool)


def _real(path: str, value: Any, *, above: float | None = None, at_least: float | None = None, below: float | None = None,
          at_most: float | None = None, what: str = "a number") -> float:
    """Return a finite number in range as a float, or refuse it naming its key."""
    if not _is_number(value) or not math.isfinite(value):
        raise ValueError(f"{path} must be {what}; got {value!r}.")
    if ((above is not None and not value > above) or (at_least is not None and not value >= at_least)
            or (below is not None and not value < below) or (at_most is not None and not value <= at_most)):
        raise ValueError(f"{path} must be {what}; got {value!r}.")
    return float(value)


def _whole(path: str, value: Any, *, at_least: int, what: str) -> int:
    """Return a whole number at least ``at_least``, or refuse it naming its key."""
    if not _is_number(value) or not math.isfinite(value) or value != int(value) or value < at_least:
        raise ValueError(f"{path} must be {what}; got {value!r}.")
    return int(value)


def _choice(path: str, value: Any, allowed: tuple[str, ...]) -> str:
    """Return a value among the allowed ones, or refuse it naming its key."""
    if value not in allowed:
        raise ValueError(f"{path} must be one of {list(allowed)}; got {value!r}.")
    return value


def _text(path: str, value: Any) -> str:
    """Return a non-empty string, or refuse it naming its key."""
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{path} must be a non-empty string; got {value!r}.")
    return value


def _set(instance: Any, name: str, value: Any) -> None:
    """Set a field of a frozen instance during its check."""
    object.__setattr__(instance, name, value)


def _unset(path: str, values: dict[str, Any], reason: str) -> None:
    """Refuse settings that the choice in force does not read."""
    given = sorted(name for name, value in values.items() if value is not None)
    if given:
        raise ValueError(f"{', '.join(_where(path, name) for name in given)}: {reason}.")


def _section(cls: type, document: Any, path: str) -> Any:
    """Return a section built from a mapping, refusing an unknown key and converting lists to tuples."""
    if not isinstance(document, Mapping):
        raise ValueError(f"{path} must be a JSON object; got {document!r}.")
    known = {f.name for f in fields(cls)}
    unknown = sorted(set(document) - known)
    if unknown:
        raise ValueError(f"Unknown keys in {path}: {unknown}. The keys are {sorted(known)}.")
    missing = sorted(f.name for f in fields(cls) if f.default is MISSING and f.default_factory is MISSING and f.name not in document)
    if missing:
        raise ValueError(f"{path} needs {', '.join(_where(path, name) for name in missing)}.")
    return cls(**{key: tuple(value) if isinstance(value, list) else value for key, value in document.items()})


def _plain(value: Any) -> Any:
    """Return a setting's JSON form: tuples as lists, sections as their mappings."""
    if hasattr(value, "to_dict"):
        return value.to_dict()
    if isinstance(value, tuple):
        return [_plain(item) for item in value]
    return value


def _mapping(instance: Any, *, skip: tuple[str, ...] = ()) -> dict[str, Any]:
    """Return a section's mapping, leaving out unset optional settings and the named ones."""
    return {f.name: _plain(getattr(instance, f.name)) for f in fields(instance) if f.name not in skip and getattr(instance, f.name) is not None}


def _number_words(value: float, unit: str = "") -> str:
    """Return a number in words: shortest form, thousands grouped, with its unit."""
    text = f"{value:,.0f}" if float(value).is_integer() and abs(value) >= 1000 else f"{value:g}"
    return f"{text} {unit}".strip()


@dataclass(frozen=True)
class OptionRow:
    """One setting in force, as a report lists it.

    Parameters
    ----------
    section : str
        The section's title, such as ``Normal grid``.
    key : str
        The setting's dotted key in the study file, such as ``normal_grid.source``.
    label : str
        The setting's name in words.
    value : str
        Its value in words.
    default : bool
        True when the value is the default.
    path : str
        The path the setting changes, one of ``OPTION_PATHS``.
    note : str, optional
        A remark the report shows beside the value. Default none.
    """

    section: str
    key: str
    label: str
    value: str
    default: bool
    path: str
    note: str = ""

    def __post_init__(self) -> None:
        """Refuse an unknown path."""
        _choice("OptionRow.path", self.path, OPTION_PATHS)


@dataclass(frozen=True)
class SlamSettings:
    """The settings of a SLAM domain (``stochastics.domain.build_transposition_domains``); its duration is the critical duration.

    Parameters
    ----------
    mode : str, optional
        ``SIM``, similarity growth to a target area, or ``SIG``, the significance test. Default ``SIM``.
    statistics : tuple of str, optional
        The L-moment statistics tested, from ``SLAM_STATISTICS``. Default all four.
    composite : str, optional
        The composite the bootstrap tests, ``mean`` or ``median``. Default ``mean``.
    season_start, season_end : str, optional
        The first and last day of each year's season, ``MMDD``. Default the whole year.
    trials : int, optional
        The bootstrap trials. Default 10000.
    seed : int, optional
        The bootstrap's seed. Default 0.
    target_area_ratio : float, optional
        The SIM domain's area over the watershed's; a SIM domain needs it. Default None.
    significance : float, optional
        The SIG test's significance level; a SIG domain needs it. Default None.
    """

    mode: str = "SIM"
    statistics: tuple[str, ...] = SLAM_STATISTICS
    composite: str = "mean"
    season_start: str = "0101"
    season_end: str = "1231"
    trials: int = BOOTSTRAP_TRIALS
    seed: int = 0
    target_area_ratio: float | None = None
    significance: float | None = None

    def __post_init__(self) -> None:
        """Refuse a value out of range."""
        path = "domain.slam"
        _choice(f"{path}.mode", self.mode, SLAM_MODES)
        if not self.statistics or len(set(self.statistics)) != len(self.statistics) or not set(self.statistics) <= set(SLAM_STATISTICS):
            raise ValueError(f"{path}.statistics must be distinct names among {list(SLAM_STATISTICS)}; got {list(self.statistics)!r}.")
        _set(self, "statistics", tuple(self.statistics))
        _choice(f"{path}.composite", self.composite, SLAM_COMPOSITES)
        days = []
        for name in ("season_start", "season_end"):
            text = getattr(self, name)
            if not (isinstance(text, str) and re.fullmatch(r"\d{4}", text) and 1 <= int(text[:2]) <= 12
                    and 1 <= int(text[2:]) <= (29 if text[:2] == "02" else 30 if text[:2] in ("04", "06", "09", "11") else 31)):
                raise ValueError(f"{path}.{name} must be a day of the year as MMDD; got {text!r}.")
            days.append(text)
        if days[1] < days[0]:
            raise ValueError(f"{path}.season_end {days[1]} precedes season_start {days[0]}; a SLAM season lies within one calendar year.")
        _set(self, "trials", _whole(f"{path}.trials", self.trials, at_least=1, what="a whole number of trials, at least 1"))
        _set(self, "seed", _whole(f"{path}.seed", self.seed, at_least=0, what="a whole number, at least 0"))
        if self.target_area_ratio is not None:
            _set(self, "target_area_ratio", _real(f"{path}.target_area_ratio", self.target_area_ratio, above=1.0, what="a ratio above 1"))
        if self.significance is not None:
            _set(self, "significance", _real(f"{path}.significance", self.significance, above=0.0, below=1.0, what="a level between 0 and 1"))

    @classmethod
    def from_dict(cls, document: Mapping[str, Any]) -> SlamSettings:
        """Return the settings of a mapping.

        Parameters
        ----------
        document : mapping
            The ``domain.slam`` block.

        Returns
        -------
        SlamSettings
            The settings.
        """
        return _section(cls, document, "domain.slam")

    def to_dict(self) -> dict[str, Any]:
        """Return the settings as a mapping.

        Returns
        -------
        dict
            The ``domain.slam`` block.
        """
        return _mapping(self)


_RETIRED_BARRIER_KEYS = {
    "excluded_codes": "is not a setting: a unit is excluded by leaving its code out of codes",
    "buffer": f"is not a setting: the buffer is always {BARRIER_BUFFER_RULE!r}, opened only where the basin crosses the barrier",
}
"""Barrier keys the build never applied, refused with what to do instead."""

BARRIER_KINDS = ("hard", "soft")
"""What a barrier is to a grown domain: ``hard``, a wall no placement crosses (a mountain divide); ``soft``, a preference
the placements across it join last and leave first."""


@dataclass(frozen=True)
class BarrierSettings:
    """One barrier of a grown domain: the units of a layer and what they are to the domain (``stochastics.domain.grow.barrier``).

    Parameters
    ----------
    layer : str
        The vector file of the units, such as a Watershed Boundary Dataset layer.
    field : str
        The attribute that names a unit.
    codes : tuple of str
        The units of the permitted polygon.
    kind : str
        ``hard`` or ``soft`` (``BARRIER_KINDS``). A hard barrier is a wall: a placement with more than
        ``domain.grow.share`` of its footprint across it never joins the domain, and the domain does not grow through it.
        A mountain divide is hard. A soft barrier is a preference: the placements across it join last and are the first
        left out when the homogeneity test asks for a smaller region.
    union_basin : bool, optional
        True joins the basin's own outline to the units before the buffer, for a basin no divide bounds (its own ecoregions);
        False keeps the units alone. Default False.

    Notes
    -----
    A study names its barriers in ``domain.grow.barriers``; the domain step reads them, and a relative ``layer`` is
    resolved against the study file's folder. The buffer is always ``BARRIER_BUFFER_RULE``: the watershed's furthest point
    outside the barrier plus one cell, opened only where the basin crosses it (``stochastics.domain.grow.build.buffer_barrier``,
    scope ``local``), so the block sets no buffer.
    """

    layer: str
    field: str
    codes: tuple[str, ...]
    kind: str
    union_basin: bool = False

    def __post_init__(self) -> None:
        """Refuse an empty layer, field or code list, or a kind that is neither hard nor soft."""
        path = "domain.grow.barriers"
        _text(f"{path}.layer", self.layer)
        _text(f"{path}.field", self.field)
        codes = () if isinstance(self.codes, str) else tuple(str(code) for code in self.codes)
        if not codes:
            raise ValueError(f"{path}.codes must name at least one unit.")
        _set(self, "codes", codes)
        if self.kind not in BARRIER_KINDS:
            raise ValueError(f"{path}.kind must be hard (a wall no placement crosses, such as a mountain divide) or soft (the "
                             f"placements across it join last); got {self.kind!r}.")
        if not isinstance(self.union_basin, bool):
            raise ValueError(f"{path}.union_basin must be true or false; got {self.union_basin!r}.")

    @classmethod
    def from_dict(cls, document: Mapping[str, Any]) -> BarrierSettings:
        """Return the barrier of a mapping.

        Parameters
        ----------
        document : mapping
            One entry of ``domain.grow.barriers``.

        Returns
        -------
        BarrierSettings
            The barrier.

        Raises
        ------
        ValueError
            If the entry sets ``excluded_codes`` or ``buffer``, which the build never applied and which are refused,
            names no ``kind``, or holds an unknown key.
        """
        retired = sorted(set(document) & set(_RETIRED_BARRIER_KEYS)) if isinstance(document, Mapping) else []
        if retired:
            raise ValueError("domain.grow.barriers: " + "; ".join(f"{key} {_RETIRED_BARRIER_KEYS[key]}" for key in retired) + ".")
        return _section(cls, document, "domain.grow.barriers")

    def to_dict(self) -> dict[str, Any]:
        """Return the barrier as a mapping.

        Returns
        -------
        dict
            One entry of ``domain.grow.barriers``.
        """
        return _mapping(self)


_RETIRED_GROW_KEYS = {
    "lattice": "the statistics' lattice is domain.grow.lattice_km",
    "gates": "the domain is tested by Hosking and Wallis's H1 (domain.grow.h_accept)",
    "indicators": "the storms' characteristics are compared through the domain.grow.tolerance_* settings",
    "storms_a_year": "the exceedances a year are domain.grow.rate",
    "barrier": "state domain.grow.barriers, a list of units each with kind hard or soft",
    "tau": "the domain is tested by Hosking and Wallis's H1 (domain.grow.h_accept and h_envelope)",
    "tau_range": "the domain is tested by Hosking and Wallis's H1 (domain.grow.h_accept and h_envelope)",
    "alpha": "the domain is tested by Hosking and Wallis's H1 (domain.grow.h_accept and h_envelope)",
    "crossing_level": "a soft barrier is crossed where the storms are alike and H1 holds; a hard one never",
    "null_worlds": "the test's simulated regions are domain.grow.homogeneity_simulations",
    "envelope_resamples": "the envelope is the largest region with H1 below domain.grow.h_envelope",
}
"""Keys of earlier GROW rules, refused with a pointer to the settings that replaced them."""


@dataclass(frozen=True)
class GrowSettings:
    """The settings of a domain grown outward from the basin (``stochastics.domain.grow.build``).

    The domain is the largest region round the basin whose storms are like the basin's and whose annual maxima pass
    Hosking and Wallis's heterogeneity measure. Hard barriers and the cap on the normalization ratio are limits no
    placement passes; within them each lattice site's storms are set against the basin's in season, width, wettest-day
    share and level, each in units of its tolerance; the sites join in the order a region of influence takes them, late
    across a soft barrier; and the nested regions of that order are tested from the largest down.

    Parameters
    ----------
    barriers : tuple of BarrierSettings, optional
        The barriers, each ``hard`` or ``soft``. The search grid is planned on the first. Default none.
    share : float, optional
        The largest share of a footprint across a hard barrier of a placement within it. Default 0.10.
    normalized : bool, optional
        True when the catalog's storms are normalized (iso-percentile), the standard workflow: a site's level is its
        normalization ratio, held within ``ratio_cap``. False for raw depths: its level is its mean annual maximum, held
        within ``tolerance_level`` of the basin's. Default True.
    ratio_cap : float, optional
        With normalized depths, the largest normalization ratio (and one over it the smallest) of a site in the domain;
        null removes the cap. Default 1.25.
    tolerance_season : float, optional
        The largest share of storms falling in other months than the basin's. Default 0.10.
    tolerance_width : float, optional
        The largest ratio of storm correlation lengths. Default 1.25.
    tolerance_day_share : float, optional
        The largest difference in the wettest day's share of the 72-hour depth. Default 0.10.
    tolerance_level : float, optional
        With raw depths, the largest ratio of mean annual maxima. Default 1.10.
    soft_penalty : float, optional
        How much longer the way across a soft barrier counts: with 1, a kilometre counts as two. Default 1.
    smoothing_areas : float, optional
        The disc each characteristic is averaged over, in basin areas. Default 2.
    rungs : int, optional
        The nested regions tested, equal shares of the candidates. Default 12.
    refinements : int, optional
        Bisections that place the edge between the last region refused and the first accepted. Default 3.
    h_accept : float, optional
        The domain is the largest region with ``H1`` below this. Default 1, acceptably homogeneous.
    h_envelope : float, optional
        The envelope is the largest region with ``H1`` below this. Default 2, not definitely heterogeneous.
    homogeneity_sites : int, optional
        The most sites a region is tested on. Default 100.
    homogeneity_simulations : int, optional
        Simulated regions behind ``H``, ``Z`` and the regional parent's bounds. Default 500.
    sampling_resamples : int, optional
        Subsamples of whole water years behind each placement's membership. Default 100.
    subsample : float, optional
        The share of the years each subsample holds, drawn without replacement. Default 0.8.
    rate : float, optional
        Exceedances a year at each placement. Default 10.
    lattice_km : float, optional
        The statistics' lattice step, resolution only. Default 8.
    seed : int, optional
        The seed of the simulations and the subsamples. Default 0.
    """

    barriers: tuple[BarrierSettings, ...] = ()
    share: float = 0.10
    normalized: bool = True
    ratio_cap: float | None = 1.25
    tolerance_season: float = 0.10
    tolerance_width: float = 1.25
    tolerance_day_share: float = 0.10
    tolerance_level: float = 1.10
    soft_penalty: float = 1.0
    smoothing_areas: float = 2.0
    rungs: int = 12
    refinements: int = 3
    h_accept: float = 1.0
    h_envelope: float = 2.0
    homogeneity_sites: int = 100
    homogeneity_simulations: int = 500
    sampling_resamples: int = 100
    subsample: float = 0.8
    rate: float = 10.0
    lattice_km: float = 8.0
    seed: int = 0

    def __post_init__(self) -> None:
        """Build the barriers from mappings and refuse a value out of range."""
        path = "domain.grow"
        if isinstance(self.barriers, Mapping | BarrierSettings):
            raise ValueError(f"{path}.barriers must be a list of barriers; got one mapping.")
        _set(self, "barriers", tuple(BarrierSettings.from_dict(entry) if isinstance(entry, Mapping) else entry for entry in self.barriers))
        if not all(isinstance(entry, BarrierSettings) for entry in self.barriers):
            raise ValueError(f"{path}.barriers must be a list of barriers, each a mapping with layer, field, codes and kind.")
        _set(self, "share", _real(f"{path}.share", self.share, at_least=0.0, at_most=0.5, what="a share from 0 to 0.5"))
        if not isinstance(self.normalized, bool):
            raise ValueError(f"{path}.normalized must be true or false; got {self.normalized!r}.")
        if self.ratio_cap is not None:
            _set(self, "ratio_cap", _real(f"{path}.ratio_cap", self.ratio_cap, above=1.0, what="a ratio above 1, or null for no cap"))
        for name in ("tolerance_season", "tolerance_day_share"):
            _set(self, name, _real(f"{path}.{name}", getattr(self, name), above=0.0, below=1.0, what="a share above 0 and below 1"))
        for name in ("tolerance_width", "tolerance_level"):
            _set(self, name, _real(f"{path}.{name}", getattr(self, name), above=1.0, what="a ratio above 1"))
        _set(self, "soft_penalty", _real(f"{path}.soft_penalty", self.soft_penalty, at_least=0.0, what="a number, at least 0"))
        _set(self, "smoothing_areas", _real(f"{path}.smoothing_areas", self.smoothing_areas, above=0.0, what="basin areas above 0"))
        _set(self, "rungs", _whole(f"{path}.rungs", self.rungs, at_least=1, what="a whole number of regions, at least 1"))
        _set(self, "refinements", _whole(f"{path}.refinements", self.refinements, at_least=0, what="a whole number, at least 0"))
        _set(self, "h_accept", _real(f"{path}.h_accept", self.h_accept, what="a number"))
        _set(self, "h_envelope", _real(f"{path}.h_envelope", self.h_envelope, at_least=self.h_accept,
                                       what=f"a number at least {path}.h_accept ({self.h_accept:g})"))
        _set(self, "homogeneity_sites", _whole(f"{path}.homogeneity_sites", self.homogeneity_sites, at_least=7,
                                              what="a whole number of sites, at least 7"))
        _set(self, "homogeneity_simulations", _whole(f"{path}.homogeneity_simulations", self.homogeneity_simulations, at_least=20,
                                                     what="a whole number of simulations, at least 20"))
        _set(self, "sampling_resamples", _whole(f"{path}.sampling_resamples", self.sampling_resamples, at_least=0,
                                                what="a whole number, at least 0"))
        _set(self, "subsample", _real(f"{path}.subsample", self.subsample, above=0.0, below=1.0, what="a share above 0 and below 1"))
        _set(self, "rate", _real(f"{path}.rate", self.rate, above=0.0, what="events a year above 0"))
        _set(self, "lattice_km", _real(f"{path}.lattice_km", self.lattice_km, at_least=4.0, what="a step of at least 4 km, the grid's cell"))
        _set(self, "seed", _whole(f"{path}.seed", self.seed, at_least=0, what="a whole number, at least 0"))

    @property
    def barrier(self) -> BarrierSettings | None:
        """The barrier the search grid is planned on: the first of ``barriers``, or None when there is none."""
        return self.barriers[0] if self.barriers else None

    @classmethod
    def from_dict(cls, document: Mapping[str, Any]) -> GrowSettings:
        """Return the settings of a mapping, refusing the keys of earlier rules.

        Parameters
        ----------
        document : mapping
            The ``domain.grow`` block.

        Returns
        -------
        GrowSettings
            The settings.

        Raises
        ------
        ValueError
            If the block holds a retired key, an unknown key or a value out of range.
        """
        if isinstance(document, Mapping):
            retired = sorted(set(document) & set(_RETIRED_GROW_KEYS))
            if retired:
                raise ValueError("; ".join(f"domain.grow.{key}: retired, {_RETIRED_GROW_KEYS[key]}" for key in retired) + ".")
        return _section(cls, document, "domain.grow")

    def to_dict(self) -> dict[str, Any]:
        """Return the settings as a mapping.

        Returns
        -------
        dict
            The ``domain.grow`` block; a removed ratio cap is written as null.
        """
        return _mapping(self) | ({} if self.ratio_cap is not None else {"ratio_cap": None})

    def to_build_settings(self, **extra: Any) -> Any:
        """Return the build's settings (``stochastics.domain.grow.build.Settings``) these settings stand for.

        Every shared field maps by name, ``seed`` to ``master_seed``. ``barriers`` and ``rate`` are not build settings:
        the barriers are read into the layout's spill shares, and the rate sets the exceedance tables
        (``exceedances.exceedance_tables``).

        Parameters
        ----------
        **extra
            The build settings these do not hold (``sectors``, ``tolerance_elevation_m``, ``walls``, ``similarity``).

        Returns
        -------
        stochastics.domain.grow.build.Settings
            The build's settings.

        Raises
        ------
        ValueError
            If ``extra`` names a field these settings already hold, or one the build does not have.
        """
        from dataclasses import fields as build_fields

        from stochastics.domain.grow.build import Settings

        mapped = {f.name: getattr(self, f.name) for f in fields(self) if f.name not in ("barriers", "rate", "seed")} | {"master_seed": self.seed}
        known = {f.name for f in build_fields(Settings)}
        clash = sorted(set(extra) & set(mapped))
        unknown = sorted(set(extra) - known)
        if clash or unknown:
            raise ValueError(f"domain.grow: {clash or unknown} {'are set by domain.grow' if clash else 'are not build settings'}; "
                             f"the extra build settings are {sorted(known - set(mapped))}.")
        return Settings(**mapped, **extra)


@dataclass(frozen=True)
class DomainSettings:
    """How the transposition domain is drawn.

    Parameters
    ----------
    method : str, optional
        ``user``, the study's own polygon; ``slam``; or ``grow``. Default ``user``.
    slam : SlamSettings, optional
        The SLAM settings; only with ``slam``. Default the defaults when the method is ``slam``.
    grow : GrowSettings, optional
        The growth settings; only with ``grow``. Default the defaults when the method is ``grow``.
    experimental : bool, optional
        ``True`` opts in to an experimental method that fails a line of its verification (``grow``), which is refused without
        it; the study records ``experimental: true``. ``False`` reads as unset (None). ``True`` with a method that is not
        experimental is refused.
    """

    method: str = "user"
    slam: SlamSettings | None = None
    grow: GrowSettings | None = None
    experimental: bool | None = None

    def __post_init__(self) -> None:
        """Refuse an experimental method without the opt-in, a method's settings under another method, and a SLAM domain without its target."""
        _choice("domain.method", self.method, DOMAIN_METHODS)
        if self.experimental is not None and not isinstance(self.experimental, bool):
            raise TypeError(f"domain.experimental must be true or false; got {self.experimental!r}.")
        _set(self, "experimental", True if self.experimental else None)
        require_experimental(self.method, bool(self.experimental))
        if self.experimental and self.method not in EXPERIMENTAL_DOMAIN_METHODS:
            raise ValueError(f"domain.experimental applies only to an experimental domain method ({', '.join(EXPERIMENTAL_DOMAIN_METHODS)}); "
                             f"the {self.method} method is not experimental: drop experimental.")
        for name, cls in (("slam", SlamSettings), ("grow", GrowSettings)):
            value = getattr(self, name)
            if isinstance(value, Mapping):
                value = cls.from_dict(value)
                _set(self, name, value)
            if value is not None and self.method != name:
                raise ValueError(f"domain.{name} is set, but domain.method is {self.method!r}; set domain.method {name!r} or remove domain.{name}.")
            if value is None and self.method == name:
                _set(self, name, cls())
        if self.method == "slam":
            needed = "target_area_ratio" if self.slam.mode == "SIM" else "significance"
            if getattr(self.slam, needed) is None:
                raise ValueError(f"A SLAM {self.slam.mode} domain needs domain.slam.{needed}.")

    @classmethod
    def from_dict(cls, document: Mapping[str, Any]) -> DomainSettings:
        """Return the domain settings of a mapping.

        Parameters
        ----------
        document : mapping
            The ``domain`` block.

        Returns
        -------
        DomainSettings
            The settings.
        """
        return _section(cls, document, "domain")

    def to_dict(self) -> dict[str, Any]:
        """Return the domain settings as a mapping, with the chosen method's block only.

        Returns
        -------
        dict
            The ``domain`` block.
        """
        return _mapping(self)


@dataclass(frozen=True)
class NormalGridSettings:
    """The grid a catalog's storms are normalized by.

    Parameters
    ----------
    source : str, optional
        One of ``NORMAL_SOURCES``. Default ``default``.
    return_period : float, optional
        The return period of an Atlas 14 or AORC frequency grid, years. Default None: 100 for Atlas 14 (and for ``default``'s
        Atlas 14), 2 for ``aorc-ari``.
    smoothing : str or float, optional
        The AORC grids' Gaussian filter: ``split-year``, the width the split-year test keeps at the sub-basins, or a width in km.
        Default ``split-year``.
    """

    source: str = "default"
    return_period: float | None = None
    smoothing: str | float = "split-year"

    def __post_init__(self) -> None:
        """Refuse an unknown source, a return period the source has none of, and a negative width."""
        _choice("normal_grid.source", self.source, NORMAL_SOURCES)
        if self.return_period is not None:
            if self.source in ("none", "aorc-mean"):
                raise ValueError(f"normal_grid.return_period is set, but normal_grid.source {self.source!r} has no return period.")
            _set(self, "return_period", _real("normal_grid.return_period", self.return_period, above=1.0, what="a return period above 1 year"))
        if self.smoothing != "split-year":
            _set(self, "smoothing", _real("normal_grid.smoothing", self.smoothing, at_least=0.0, what="'split-year' or a width of at least 0 km"))

    @classmethod
    def from_dict(cls, document: Mapping[str, Any]) -> NormalGridSettings:
        """Return the normal grid of a mapping.

        Parameters
        ----------
        document : mapping
            The ``normal_grid`` block.

        Returns
        -------
        NormalGridSettings
            The settings.
        """
        return _section(cls, document, "normal_grid")

    @classmethod
    def from_name(cls, name: str) -> NormalGridSettings:
        """Return the normal grid an earlier study file named: ``default``, ``none``, ``aorc-mean``, ``atlas14-100``, ``aorc-2``.

        Parameters
        ----------
        name : str
            A source, or ``atlas14`` or ``aorc`` with a return period.

        Returns
        -------
        NormalGridSettings
            The settings.

        Raises
        ------
        ValueError
            If the name is none of these.
        """
        if name in NORMAL_SOURCES:
            return cls(source=name)
        match = _NORMAL_NAME.match(name) if isinstance(name, str) else None
        if match is None:
            raise ValueError(f"normal_grid must be one of {list(NORMAL_SOURCES)}, atlas14-<years> or aorc-<years>; got {name!r}.")
        return cls(source="atlas14" if match[1] == "atlas14" else "aorc-ari", return_period=float(match[2]))

    @property
    def atlas14_return_period(self) -> float:
        """The return period of the Atlas 14 grid, years."""
        return self.return_period if self.return_period is not None and self.source in ("default", "atlas14") else ATLAS14_RETURN_PERIOD

    @property
    def aorc_return_period(self) -> float:
        """The return period of the AORC frequency grid, years."""
        return self.return_period if self.return_period is not None and self.source == "aorc-ari" else AORC_RETURN_PERIOD

    @property
    def preferred(self) -> str:
        """The Atlas 14 grid's name, ``atlas14-<years>``."""
        return f"atlas14-{self.atlas14_return_period:g}"

    @property
    def name(self) -> str:
        """The grid's name as earlier study files wrote it: ``default``, ``none``, ``aorc-mean``, ``atlas14-100``, ``aorc-2``."""
        if self.source == "atlas14":
            return self.preferred
        if self.source == "aorc-ari":
            return f"aorc-{self.aorc_return_period:g}"
        return self.source

    def to_dict(self) -> dict[str, Any]:
        """Return the normal grid as a mapping.

        Returns
        -------
        dict
            The ``normal_grid`` block.
        """
        return _mapping(self)


@dataclass(frozen=True)
class ArrivalSettings:
    """How often storms arrive and how the count of a year is drawn.

    Parameters
    ----------
    rate : str, optional
        ``calibrated``, at the study's anchors; ``counted``, the storm-count likelihood at the basin; or ``fixed``. Default
        ``calibrated``.
    fixed_rate : float, optional
        Storms a year; only with ``fixed``, which needs it. Default None.
    process : str, optional
        One of ``ARRIVAL_PROCESSES``. Default ``poisson``.
    calibrator : str, optional
        How the calibration is computed, ``exact_enumeration`` or ``monte_carlo`` (``stochastics.transposition.rate``). Default
        ``exact_enumeration``.
    ties : str, optional
        The exceedance convention, ``strict`` or ``inclusive`` (``stochastics.transposition.depth_table``). Default ``strict``.
    """

    rate: str = "calibrated"
    fixed_rate: float | None = None
    process: str = "poisson"
    calibrator: str = "exact_enumeration"
    ties: str = "strict"

    def __post_init__(self) -> None:
        """Refuse an unknown choice, and a fixed rate without ``fixed`` or ``fixed`` without one."""
        _choice("arrivals.rate", self.rate, ARRIVAL_RATES)
        if self.rate == "fixed":
            if self.fixed_rate is None:
                raise ValueError("arrivals.rate fixed needs arrivals.fixed_rate, the storms a year.")
            _set(self, "fixed_rate", _real("arrivals.fixed_rate", self.fixed_rate, above=0.0, what="a positive number of storms a year"))
        elif self.fixed_rate is not None:
            raise ValueError(f"arrivals.fixed_rate is set, but arrivals.rate is {self.rate!r}; set arrivals.rate fixed or remove it.")
        _set(self, "process", _FLAT_ARRIVAL.get(self.process, self.process))
        _choice("arrivals.process", self.process, ARRIVAL_PROCESSES)
        _set(self, "calibrator", self.calibrator.replace("-", "_") if isinstance(self.calibrator, str) else self.calibrator)
        _choice("arrivals.calibrator", self.calibrator, CALIBRATION_METHODS)
        _choice("arrivals.ties", self.ties, EXCEEDANCE_CONVENTIONS)

    @classmethod
    def from_dict(cls, document: Mapping[str, Any]) -> ArrivalSettings:
        """Return the arrivals of a mapping.

        Parameters
        ----------
        document : mapping
            The ``arrivals`` block.

        Returns
        -------
        ArrivalSettings
            The settings.
        """
        return _section(cls, document, "arrivals")

    @property
    def flat_process(self) -> str:
        """The process as earlier study files named it: ``coupled`` for ``water-year-coupled``."""
        return {value: key for key, value in _FLAT_ARRIVAL.items()}.get(self.process, self.process)

    def to_dict(self) -> dict[str, Any]:
        """Return the arrivals as a mapping.

        Returns
        -------
        dict
            The ``arrivals`` block.
        """
        return _mapping(self)


@dataclass(frozen=True)
class UserParent:
    """A parent distribution the user states.

    Parameters
    ----------
    form : str
        ``annual``, an annual-maximum distribution, or ``pot-gpd``, a GPD over a threshold at a Poisson rate.
    family : str, optional
        An annual distribution's family, a key of ``pynumerics.distributions.FAMILIES``. Default None.
    parameters : tuple of float, optional
        Its parameters in Numerics' order. Default none.
    threshold, scale, shape : float, optional
        The GPD's threshold (in), scale (in) and shape (positive a heavy tail). Default None.
    rate : float, optional
        The rate of exceedances of the threshold, a year. Default None.
    """

    form: str
    family: str | None = None
    parameters: tuple[float, ...] = ()
    threshold: float | None = None
    scale: float | None = None
    shape: float | None = None
    rate: float | None = None

    def __post_init__(self) -> None:
        """Refuse an unknown form or family, a wrong parameter count, and a GPD out of range."""
        path = "parent.user"
        _choice(f"{path}.form", self.form, PARENT_FORMS)
        gpd = {"threshold": self.threshold, "scale": self.scale, "shape": self.shape, "rate": self.rate}
        if self.form == "annual":
            _unset(path, gpd, "an annual parent takes a family and its parameters")
            _choice(f"{path}.family", self.family, tuple(FAMILIES))
            names = FAMILIES[self.family].parameter_names
            if len(self.parameters) != len(names):
                raise ValueError(f"{path}.parameters must hold the {len(names)} parameters of {self.family} ({', '.join(names)}); "
                                 f"got {list(self.parameters)}.")
            _set(self, "parameters", tuple(_real(f"{path}.parameters", value) for value in self.parameters))
            return
        _unset(path, {"family": self.family, "parameters": self.parameters or None}, "a pot-gpd parent takes a threshold, scale, shape and rate")
        missing = sorted(name for name, value in gpd.items() if value is None)
        if missing:
            raise ValueError(f"A pot-gpd parent needs {', '.join(f'{path}.{name}' for name in missing)}.")
        _set(self, "threshold", _real(f"{path}.threshold", self.threshold, at_least=0.0, what="a threshold of at least 0 in"))
        _set(self, "scale", _real(f"{path}.scale", self.scale, above=0.0, what="a scale above 0 in"))
        _set(self, "shape", _real(f"{path}.shape", self.shape))
        _set(self, "rate", _real(f"{path}.rate", self.rate, above=0.0, what="a positive rate a year"))

    @classmethod
    def from_dict(cls, document: Mapping[str, Any]) -> UserParent:
        """Return the parent of a mapping.

        Parameters
        ----------
        document : mapping
            The ``parent.user`` block.

        Returns
        -------
        UserParent
            The parent.
        """
        return _section(cls, document, "parent.user")

    def to_dict(self) -> dict[str, Any]:
        """Return the parent as a mapping.

        Returns
        -------
        dict
            The ``parent.user`` block.
        """
        return _mapping(self, skip=() if self.parameters else ("parameters",))


@dataclass(frozen=True)
class ParentSettings:
    """The parent distribution of a parametric run, or none.

    Parameters
    ----------
    kind : str, optional
        ``none``, nonparametric; ``user``; ``catalog-poisson-gpd``, a GPD of the catalog's original storms above a fixed known
        threshold at their counted rate (``stochastics.uncertainty.fitted_parent.FixedThresholdRainfallParent``), converted to
        an annual GEV; ``catalog-pooled-gpd``, the basin-average parent of the catalog's pooled (storm, placement) pairs
        above a threshold at their counted rate (``stochastics.transposition.basin_parent.fit_basin_parent``); or
        ``regional``, the grown domain's growth curve. Default ``none``.
    user : UserParent, optional
        The user's parent; only with ``user``, which needs it. Default None.
    below_threshold : str, optional
        Below the parent's threshold: ``empirical``, the catalog's own; ``zero-event``; or ``scale``. Default ``empirical``.
    threshold : float or str, optional
        The strict-exceedance threshold of ``catalog-poisson-gpd`` or ``catalog-pooled-gpd``, in the magnitudes' units: a number, fixed by the analyst,
        or ``score-test``, the lowest of ``threshold_candidates`` whose blocked score test of a changing GPD shape reaches
        p 0.10 over the complete years (``stochastics.transposition.threshold``). Only with those kinds, whose resolution
        needs it. Default None.
    threshold_candidates : sequence of float, optional
        The ascending candidate thresholds the score test reads, at least two, each a whole number of 0.01 of the
        magnitudes' units; only with ``threshold: score-test``, which needs them. Default None.
    experimental : bool, optional
        ``True`` opts in to ``catalog-poisson-gpd``, the fixed-threshold fitted parent, which fails its coverage checks and is
        refused without it when resolved; the study records ``experimental: true``. ``False`` reads as unset (None); only
        with that kind.
    regional_family : str, optional
        The family of ``regional``'s growth curve, one of ``REGIONAL_FAMILIES``: ``GEV`` (the default, read as None), the
        annual law of the Poisson-GPA model GROW reads, with Hosking and Wallis's goodness-of-fit measure Z recorded as a
        report of misspecification only; ``auto`` chooses the family by Z among GLO, GEV, GNO and PE3, falling back to the
        kappa (``stochastics.recipe.study.select_regional_family``); another family states it and runs no Z test. Only with
        that kind.
    regional_simulation : str, optional
        How the regions simulated behind Z draw the domain's sites, one of ``REGIONAL_SIMULATIONS``: ``correlated`` (the
        default, read as None), with the observed sites' correlation, or ``independent``, Hosking's ``REGTST`` (RMC.Numerics
        ``RegionalHomogeneityTest``). Only with ``regional`` and the default GEV (whose Z is reported) or ``auto``.
    season : str, optional
        The form of ``catalog-pooled-gpd``, one of ``PARENT_SEASONS``: ``pooled`` (the default, read as None), one GPD of the
        pairs above the threshold, or ``seasonal``, the two-season Coles point process. Only with that kind.
    change_points : sequence of two int, optional
        The seasonal change points ``(K1, K2)`` in water-year block days, ``1 <= K1 < K2 <= 367``, stated instead of the
        valley-month rule of ``stochastics.transposition.basin_parent.season_change_points``; season one is the wrapped
        season, block days ``< K1`` or ``>= K2``. Default None, the valley-month rule. Only with ``catalog-pooled-gpd``
        and ``season: seasonal``.
    band : str, optional
        The parametric curve's band, one of ``PARENT_BANDS``: ``refit``, simulate the parent's record and refit it
        (``stochastics.uncertainty.parent_band``), for ``catalog-pooled-gpd``, whose point-process fitter the band reruns;
        ``storm-rate``, the rate interval through the parent (c = 1, no overlap curve); or ``annual-beta``, not qualified
        (over-covers): it failed all three basins by over-covering on the coverage cards C4-PAR (97.7 to 98.5 %) and C4-PAT
        (93.6 to 96.4 %) against a gate of 87 to 93 %. Unset reads as ``refit`` for ``catalog-pooled-gpd`` and
        ``storm-rate`` for the others (``band_policy``). Only with a parent.
    """

    kind: str = "none"
    user: UserParent | None = None
    below_threshold: str = "empirical"
    threshold: float | str | None = None
    threshold_candidates: tuple[float, ...] | None = None
    experimental: bool | None = None
    regional_family: str | None = None
    regional_simulation: str | None = None
    season: str | None = None
    change_points: tuple[int, int] | None = None
    band: str | None = None

    @property
    def band_policy(self) -> str | None:
        """The parametric band in force: ``band``, or by kind when unset; None without a parent."""
        if self.kind == "none":
            return None
        return self.band or ("refit" if self.kind == "catalog-pooled-gpd" else "storm-rate")

    def __post_init__(self) -> None:
        """Refuse a user parent under another kind, a below-threshold rule without a parent, and settings the kind does not read."""
        _choice("parent.kind", self.kind, PARENT_KINDS)
        if self.band is not None:
            _choice("parent.band", self.band, PARENT_BANDS)
            if self.kind == "none":
                raise ValueError("parent.band is the band of a parametric curve; parent.kind is none: drop it.")
            if self.band == "refit" and self.kind != "catalog-pooled-gpd":
                raise ValueError(f"parent.band refit refits the parent on simulated records; parent.kind {self.kind} has no fitter: "
                                 "choose storm-rate or annual-beta.")
        if self.regional_family is not None:
            _choice("parent.regional_family", self.regional_family, REGIONAL_FAMILIES)
            _set(self, "regional_family", None if self.regional_family == "GEV" else self.regional_family)
        if self.regional_simulation is not None:
            _choice("parent.regional_simulation", self.regional_simulation, REGIONAL_SIMULATIONS)
            _set(self, "regional_simulation", None if self.regional_simulation == "correlated" else self.regional_simulation)
        if self.season is not None:
            _choice("parent.season", self.season, PARENT_SEASONS)
            _set(self, "season", None if self.season == "pooled" else self.season)
        if self.kind != "catalog-pooled-gpd":
            _unset("parent", {"season": self.season}, "only parent.kind catalog-pooled-gpd reads it")
        if self.change_points is not None:
            if self.season != "seasonal":
                raise ValueError("parent.change_points split the seasons of parent.kind catalog-pooled-gpd with "
                                 "parent.season seasonal; remove them or fit the seasonal parent.")
            points = self.change_points
            if isinstance(points, (str, bytes)) or not isinstance(points, Sequence) or len(points) != 2:
                raise ValueError(f"parent.change_points must be two block days [K1, K2]; got {points!r}.")
            k1, k2 = (_whole("parent.change_points", value, at_least=1, what="whole block days from 1 to 367")
                      for value in points)
            if not k1 < k2 <= 367:
                raise ValueError(f"parent.change_points must be two block days 1 <= K1 < K2 <= 367; got {[k1, k2]}.")
            _set(self, "change_points", (k1, k2))
        if self.kind != "regional":
            _unset("parent", {"regional_family": self.regional_family, "regional_simulation": self.regional_simulation},
                   "only parent.kind regional reads it")
        elif self.regional_family not in (None, "auto"):
            _unset("parent", {"regional_simulation": self.regional_simulation},
                   f"only the Z test reads it, and parent.regional_family states {self.regional_family}")
        if isinstance(self.user, Mapping):
            _set(self, "user", UserParent.from_dict(self.user))
        if self.kind == "user" and self.user is None:
            raise ValueError("parent.kind user needs parent.user, the stated distribution.")
        if self.kind != "user" and self.user is not None:
            raise ValueError(f"parent.user is set, but parent.kind is {self.kind!r}; set parent.kind user or remove it.")
        _choice("parent.below_threshold", self.below_threshold, BELOW_THRESHOLD_RULES)
        if self.kind == "none" and self.below_threshold != "empirical":
            raise ValueError("parent.below_threshold applies only with a parent; parent.kind is none.")
        if self.experimental is not None and not isinstance(self.experimental, bool):
            raise TypeError(f"parent.experimental must be true or false; got {self.experimental!r}.")
        _set(self, "experimental", True if self.experimental else None)
        if self.kind != "catalog-poisson-gpd":
            _unset("parent", {"experimental": self.experimental}, "only parent.kind catalog-poisson-gpd reads it")
        if self.kind not in ("catalog-poisson-gpd", "catalog-pooled-gpd"):
            _unset("parent", {"threshold": self.threshold, "threshold_candidates": self.threshold_candidates},
                   "only parent.kind catalog-poisson-gpd and catalog-pooled-gpd read it")
        elif self.threshold == SCORE_TEST:
            if self.threshold_candidates is None:
                raise ValueError("parent.threshold score-test needs parent.threshold_candidates, the ascending thresholds it tests.")
            if isinstance(self.threshold_candidates, (str, bytes)) or not isinstance(self.threshold_candidates, Sequence):
                raise ValueError(f"parent.threshold_candidates must be a list of thresholds; got {self.threshold_candidates!r}.")
            cuts = tuple(_real("parent.threshold_candidates", c, at_least=0.0, what="thresholds of at least 0")
                         for c in self.threshold_candidates)
            if len(cuts) < 2 or any(b <= a for a, b in zip(cuts, cuts[1:])):
                raise ValueError(f"parent.threshold_candidates must be at least two ascending thresholds; got {list(cuts)}.")
            off = [c for c in cuts if abs(c * 100.0 - round(c * 100.0)) > 1e-9]
            if off:
                raise ValueError(f"parent.threshold_candidates must each be a whole number of 0.01 (the score test's bin); "
                                 f"got {off[0]!r}.")
            _set(self, "threshold_candidates", cuts)
        else:
            if self.threshold is not None:
                _set(self, "threshold", _real("parent.threshold", self.threshold, at_least=0.0,
                                              what=f"a threshold of at least 0, or {SCORE_TEST!r}"))
            if self.threshold_candidates is not None:
                raise ValueError("parent.threshold_candidates is read only with parent.threshold score-test.")

    @classmethod
    def from_dict(cls, document: Mapping[str, Any]) -> ParentSettings:
        """Return the parent settings of a mapping.

        Parameters
        ----------
        document : mapping
            The ``parent`` block.

        Returns
        -------
        ParentSettings
            The settings.
        """
        return _section(cls, document, "parent")

    def to_dict(self) -> dict[str, Any]:
        """Return the parent settings as a mapping.

        Returns
        -------
        dict
            The ``parent`` block.
        """
        return _mapping(self)


@dataclass(frozen=True)
class StormSamplingSettings:
    """How a storm is drawn from the catalog.

    Parameters
    ----------
    law : str, optional
        ``seasonal``, by the seasonal selection weight, or ``non-seasonal``, by exposure alone (``exposure`` still reads).
        Default ``seasonal``.
    harmonics : int, optional
        The harmonics of the seasonal weight, log-linear in day of year. Default 2.
    target_depth_in : float, optional
        The basin depth above which the weight matches the record's storm season, in. Default 2.
    normalize_above_in : float, optional
        The basin depth ``u`` over whose mass the seasonal weights are normalized when the catalog's rate is counted or
        stated: the rate becomes ``lambda sum a s_u / sum a`` with ``sum a s_u S(u) = sum a S(u)``
        (``stochastics.catalog.seasonal.rate_above_threshold``), so the seasonal law moves timing and leaves the rate
        above ``u`` unchanged; a calibrated rate needs nothing. In; only with the seasonal law. Default None,
        ``target_depth_in``.
    """

    law: str = "seasonal"
    harmonics: int = 2
    target_depth_in: float = 2.0
    normalize_above_in: float | None = None

    def __post_init__(self) -> None:
        """Refuse an unknown law and a fit out of range."""
        _set(self, "law", "non-seasonal" if self.law == "exposure" else self.law)
        _choice("storm_sampling.law", self.law, STORM_LAWS)
        _set(self, "harmonics", _whole("storm_sampling.harmonics", self.harmonics, at_least=1, what="a whole number of harmonics, at least 1"))
        _set(self, "target_depth_in", _real("storm_sampling.target_depth_in", self.target_depth_in, above=0.0, what="a depth above 0 in"))
        if self.normalize_above_in is not None:
            if self.law != "seasonal":
                raise ValueError("storm_sampling.normalize_above_in normalizes the seasonal weights; storm_sampling.law is "
                                 f"{self.law}.")
            _set(self, "normalize_above_in", _real("storm_sampling.normalize_above_in", self.normalize_above_in, above=0.0,
                                                   what="a depth above 0 in"))

    @classmethod
    def from_dict(cls, document: Mapping[str, Any]) -> StormSamplingSettings:
        """Return the storm sampling of a mapping.

        Parameters
        ----------
        document : mapping
            The ``storm_sampling`` block.

        Returns
        -------
        StormSamplingSettings
            The settings.
        """
        return _section(cls, document, "storm_sampling")

    @property
    def flat_law(self) -> str:
        """The law as earlier study files and the measures name it: ``seasonal`` or ``exposure``."""
        return "exposure" if self.law == "non-seasonal" else self.law

    @property
    def rate_threshold_in(self) -> float:
        """The depth over whose mass a counted rate is normalized: ``normalize_above_in``, else ``target_depth_in``."""
        return self.target_depth_in if self.normalize_above_in is None else self.normalize_above_in

    def to_dict(self) -> dict[str, Any]:
        """Return the storm sampling as a mapping.

        Returns
        -------
        dict
            The ``storm_sampling`` block.
        """
        return _mapping(self)


@dataclass(frozen=True)
class TemperatureSettings:
    """How temperature and potential evapotranspiration travel with a storm.

    Parameters
    ----------
    mode : str, optional
        ``co-transposed``, a storm's daily temperature moves with its rain, or ``none``. Default ``co-transposed``.
    pet : str, optional
        ``hamon``, the Hamon potential evapotranspiration of that temperature, or ``none``. Default ``hamon``.
    hamon_coefficient : float, optional
        The Hamon coefficient. Default ``STUDY_HAMON_COEFFICIENT``, 0.0065; the apply kernel's default is 0.0055.
    lapse_rate : str or float, optional
        The elevation adjustment of the co-transposed temperature, ``T - Gamma x (Zbar target - Zbar source)``: ``none``, the
        gather as read; a positive constant rate in K/m, at most ``MAX_LAPSE_RATE`` (the dry adiabatic rate); or
        ``monthly-estimated``, twelve rates regressed from the catalog's own temperature blocks on the terrain
        (``stochastics.geometry.elevation.estimate_monthly_lapse_rates``). Default ``none``.
    elevation : str, optional
        The terrain of the adjustment, one of ``ELEVATION_SOURCES``: ``prism``, the study's ``gage_reference.prism_dem``, or
        ``dem``, the study file's top-level ``elevation_dem``. Only with a lapse rate. Default None: ``prism`` when a rate is set.
    """

    mode: str = "co-transposed"
    pet: str = "hamon"
    hamon_coefficient: float = STUDY_HAMON_COEFFICIENT
    lapse_rate: str | float = "none"
    elevation: str | None = None

    def __post_init__(self) -> None:
        """Refuse Hamon PET without temperature, a coefficient that is not positive, and a lapse rate that cannot run."""
        _choice("temperature.mode", self.mode, TEMPERATURE_MODES)
        _choice("temperature.pet", self.pet, PET_METHODS)
        if self.mode == "none" and self.pet == "hamon":
            raise ValueError("temperature.pet hamon reads the storm's temperature, so temperature.mode none needs temperature.pet none.")
        _set(self, "hamon_coefficient", _real("temperature.hamon_coefficient", self.hamon_coefficient, above=0.0, what="a positive coefficient"))
        if self.pet == "none" and self.hamon_coefficient != STUDY_HAMON_COEFFICIENT:
            raise ValueError("temperature.hamon_coefficient applies only to Hamon PET; temperature.pet is none.")
        if not (isinstance(self.lapse_rate, str) and self.lapse_rate in LAPSE_RATES):
            if not _is_number(self.lapse_rate):
                raise ValueError(f"temperature.lapse_rate must be one of {list(LAPSE_RATES)} or a positive rate in K/m; got {self.lapse_rate!r}.")
            _set(self, "lapse_rate", _real("temperature.lapse_rate", self.lapse_rate, above=0.0, at_most=MAX_LAPSE_RATE,
                                            what=f"a positive rate in K/m, at most {MAX_LAPSE_RATE:g} (6.5 K/km is 0.0065 K/m)"))
        if self.elevation is not None:
            _choice("temperature.elevation", self.elevation, ELEVATION_SOURCES)
            if self.lapse_rate == "none":
                raise ValueError("temperature.elevation applies only to a lapse rate; temperature.lapse_rate is none.")
        if self.mode == "none" and self.lapse_rate != "none":
            raise ValueError("temperature.lapse_rate adjusts the storm's temperature, so it needs temperature.mode co-transposed; "
                             "temperature.mode none.")

    @property
    def elevation_source(self) -> str | None:
        """The terrain a lapse rate reads, ``prism`` or ``dem``; None without a lapse rate."""
        if self.lapse_rate == "none":
            return None
        return self.elevation or "prism"

    @classmethod
    def from_dict(cls, document: Mapping[str, Any]) -> TemperatureSettings:
        """Return the temperature settings of a mapping.

        Parameters
        ----------
        document : mapping
            The ``temperature`` block.

        Returns
        -------
        TemperatureSettings
            The settings.
        """
        return _section(cls, document, "temperature")

    def to_dict(self) -> dict[str, Any]:
        """Return the temperature settings as a mapping.

        Returns
        -------
        dict
            The ``temperature`` block; ``lapse_rate`` only when it is set, so a default block keeps its earlier form.
        """
        return _mapping(self, skip=("lapse_rate",) if self.lapse_rate == "none" else ())


@dataclass(frozen=True)
class StatePoolSettings:
    """The record days an event's initial conditions may come from.

    Parameters
    ----------
    pool : str, optional
        One of ``STATE_POOLS``. Default ``all-days``.
    gate_depth_in, gate_days : float, optional
        A ``gated`` pool leaves out the ``gate_days`` after the start of each storm of at least ``gate_depth_in``. Default None,
        the routed driver's own.
    floor_in : float, optional
        A storm-start pool keeps the day before each storm of at least this depth. Default None, the routed driver's own.
    depth_bandwidth : float, optional
        The ln-depth bandwidth of ``storm-starts-depth``. Default None, the routed driver's own.
    """

    pool: str = "all-days"
    gate_depth_in: float | None = None
    gate_days: float | None = None
    floor_in: float | None = None
    depth_bandwidth: float | None = None

    def __post_init__(self) -> None:
        """Refuse an unknown pool and a setting of another pool."""
        path = "initial_conditions.state_pool"
        _choice(f"{path}.pool", self.pool, STATE_POOLS)
        own = {"all-days": (), "gated": ("gate_depth_in", "gate_days"), "storm-starts": ("floor_in",),
               "storm-starts-depth": ("floor_in", "depth_bandwidth")}[self.pool]
        _unset(path, {name: getattr(self, name) for name in ("gate_depth_in", "gate_days", "floor_in", "depth_bandwidth") if name not in own},
               f"the {self.pool} pool does not read it")
        for name in own:
            if getattr(self, name) is not None:
                _set(self, name, _real(f"{path}.{name}", getattr(self, name), above=0.0, what="a positive number"))

    @classmethod
    def from_dict(cls, document: Mapping[str, Any]) -> StatePoolSettings:
        """Return the pool of a mapping.

        Parameters
        ----------
        document : mapping
            The ``initial_conditions.state_pool`` block.

        Returns
        -------
        StatePoolSettings
            The pool.
        """
        return _section(cls, document, "initial_conditions.state_pool")

    def to_dict(self) -> dict[str, Any]:
        """Return the pool as a mapping.

        Returns
        -------
        dict
            The ``initial_conditions.state_pool`` block.
        """
        return _mapping(self)


@dataclass(frozen=True)
class InitialConditionSettings:
    """How a routed event's initial conditions are drawn from the record.

    Parameters
    ----------
    mode : str, optional
        ``per-year``, one record water year of states per synthetic year; ``per-event``, a state per storm; or ``fixed``, one
        state for every event. Default ``per-year``.
    window : str, optional
        The window a state is drawn from: ``seasonal-kernel``, ``season``, or ``date`` within ``half_width_days`` of the
        storm's date. Default ``seasonal-kernel``.
    half_width_days : float, optional
        The ``date`` window's half width; only with it, which needs it. Default None.
    state : str, optional
        The ``fixed`` state, which needs it. Default None.
    state_pool : StatePoolSettings, optional
        The record days a state may come from. Default every complete day.
    """

    mode: str = "per-year"
    window: str = "seasonal-kernel"
    half_width_days: float | None = None
    state: str | None = None
    state_pool: StatePoolSettings = field(default_factory=StatePoolSettings)

    def __post_init__(self) -> None:
        """Refuse a window or pool under a fixed state, and a setting its window or mode does not read."""
        path = "initial_conditions"
        _choice(f"{path}.mode", self.mode, IC_MODES)
        _choice(f"{path}.window", self.window, IC_WINDOWS)
        if isinstance(self.state_pool, Mapping):
            _set(self, "state_pool", StatePoolSettings.from_dict(self.state_pool))
        if self.mode == "fixed":
            if self.state is None:
                raise ValueError("initial_conditions.mode fixed needs initial_conditions.state, the state every event starts from.")
            _text(f"{path}.state", self.state)
            if self.window != "seasonal-kernel" or self.half_width_days is not None or self.state_pool != StatePoolSettings():
                raise ValueError("A fixed state is drawn from no window or pool; remove initial_conditions.window, half_width_days and state_pool.")
            return
        if self.state is not None:
            raise ValueError(f"initial_conditions.state is set, but initial_conditions.mode is {self.mode!r}; set mode fixed or remove it.")
        if self.window == "date":
            if self.half_width_days is None:
                raise ValueError("initial_conditions.window date needs initial_conditions.half_width_days.")
            _set(self, "half_width_days", _real(f"{path}.half_width_days", self.half_width_days, above=0.0, at_most=182.0, what="days above 0, at most 182"))
        elif self.half_width_days is not None:
            raise ValueError(f"initial_conditions.half_width_days applies only to the date window; the window is {self.window!r}.")

    @classmethod
    def from_dict(cls, document: Mapping[str, Any]) -> InitialConditionSettings:
        """Return the initial-condition settings of a mapping.

        Parameters
        ----------
        document : mapping
            The ``initial_conditions`` block.

        Returns
        -------
        InitialConditionSettings
            The settings.
        """
        return _section(cls, document, "initial_conditions")

    def to_dict(self) -> dict[str, Any]:
        """Return the initial-condition settings as a mapping.

        Returns
        -------
        dict
            The ``initial_conditions`` block.
        """
        return _mapping(self)


_CONSUMER_ESTIMATOR_KEYS = frozenset({"erl_seed", "erl_splits", "erl_resamples", "erl_jackknife"})
"""Settings of the record-length measure, refused here by name so the message says where they belong (the study's ``erl_measure``)."""


@dataclass(frozen=True)
class RainfallSampling:
    """The seeds and draw counts of the rainfall path's sampled products; everything else in that path is exact.

    Parameters
    ----------
    years : int, optional
        The seeded Poisson years behind the correlation of annual maxima. Default 20000.
    seed : int, optional
        Their seed, and that of the tables' resamples and null draws and of the regional parent's Z simulations.
        Default 20261030.
    rate_resamples : int, optional
        The year resamples of the rate's interval by scale. Default 2000.
    null_draws : int, optional
        The draws of the SST's own synthetic records behind the fit tests' p-values. Default 2000.
    homogeneity_simulations : int, optional
        The simulated regions behind the domain's Hosking-Wallis H by distance band, and behind the Z that chooses the
        regional parent's family. Default 500.

    Notes
    -----
    The record length is ``uncertainty.erl``: stated, or computed by the study's ``erl`` step, whose seed and draw counts are
    the study file's ``erl_measure`` block, so this block refuses them.
    """

    years: int = 20000
    seed: int = 20261030
    rate_resamples: int = 2000
    null_draws: int = 2000
    homogeneity_simulations: int = 500

    def __post_init__(self) -> None:
        """Refuse a seed below 0 and a count below 1."""
        for f in fields(self):
            seed = f.name.endswith("seed")
            _set(self, f.name, _whole(f"sampling.rainfall.{f.name}", getattr(self, f.name), at_least=0 if seed else 1,
                                      what="a whole number, at least 0" if seed else "a whole number, at least 1"))

    @classmethod
    def from_dict(cls, document: Mapping[str, Any]) -> RainfallSampling:
        """Return the rainfall path's sampling of a mapping.

        Parameters
        ----------
        document : mapping
            The ``sampling.rainfall`` block.

        Returns
        -------
        RainfallSampling
            The settings.

        Raises
        ------
        ValueError
            For an unknown key, a consumer's record-length estimator setting among them.
        """
        estimator = sorted(key for key in document if isinstance(key, str) and key in _CONSUMER_ESTIMATOR_KEYS)             if isinstance(document, Mapping) else []
        if estimator:
            raise ValueError(f"sampling.rainfall: {estimator} configure the effective-record-length measure, whose seed and draws are the "
                             "study file's erl_measure block (the study's erl step); set them there.")
        return _section(cls, document, "sampling.rainfall")

    def to_dict(self) -> dict[str, Any]:
        """Return the rainfall path's sampling as a mapping.

        Returns
        -------
        dict
            The ``sampling.rainfall`` block.
        """
        return _mapping(self)


@dataclass(frozen=True)
class SamplingSettings:
    """How a run samples its events: the design, a routed run's draws, and the rainfall path's sampled products.

    Parameters
    ----------
    design : str, optional
        ``exact``, the rainfall path's deterministic enumeration; ``monte-carlo``; ``stratified``; ``importance``; or
        ``parametric``, the parent's magnitudes on the catalog's patterns (``stochastics.recipe.sst``), which needs a parent.
        Default ``exact``.
    plan : str, optional
        How a routed run's uniforms are drawn, ``monte-carlo`` or ``latin-hypercube``. Default ``monte-carlo``.
    strata : int, optional
        A stratified design's strata. Default None, the routed driver's own.
    shallow_tail_mass, deep_tail_mass : float, optional
        A stratified design's probability mass in its shallow and deep tails. Default None, the routed driver's own.
    proposal_bands : tuple of float, optional
        An importance design's proposal bands, the depth edges in inches. Default none.
    magnitude_strata : int, optional
        An importance design's magnitude strata. Default None, the routed driver's own.
    scope : str, optional
        The parametric design's layout, one of ``PARAMETRIC_SCOPES``: ``annual`` (the default, read as None), ``bins`` strata
        of the annual non-exceedance with ``count / bins`` synthetic years each (``fixed-quota-annual``), or ``poisson``,
        ``count`` Poisson synthetic years of the parent's events (``iid-event``). Only with that design, in years, Monte
        Carlo, point estimate.
    bins : int, optional
        The strata of the parametric design's annual scope, dividing ``count``. Default None, ``PARAMETRIC_BINS``. Only with
        that scope.
    pattern_pairing : str, optional
        How the parametric design pairs a magnitude with a pattern, one of ``PATTERN_PAIRINGS``: ``knn`` (the default, read
        as None), the storms nearest the magnitude on the critical-duration severity axis, or ``rank-band``, the alignment
        bands. Only with that design.
    pattern_neighbours : int, optional
        The storms every kNN donor set holds at least. Default None, 50. Only with kNN pairing.
    unit : str, optional
        What a routed run counts, ``years`` or ``events``. Default ``years``.
    count : int, optional
        How many. Default 10000.
    seed : int, optional
        A routed run's seed. Default 20261030.
    realizations : int, optional
        The knowledge realizations of a routed run. Default 1.
    uncertainty_mode : str, optional
        ``point-estimate``, ``predictive`` or ``full-uncertainty``. Default ``point-estimate``.
    rainfall : RainfallSampling, optional
        The rainfall path's seeds and draw counts. Default the defaults.
    """

    design: str = "exact"
    plan: str = "monte-carlo"
    strata: int | None = None
    shallow_tail_mass: float | None = None
    deep_tail_mass: float | None = None
    proposal_bands: tuple[float, ...] = ()
    magnitude_strata: int | None = None
    scope: str | None = None
    bins: int | None = None
    pattern_pairing: str | None = None
    pattern_neighbours: int | None = None
    unit: str = "years"
    count: int = 10000
    seed: int = 20261030
    realizations: int = 1
    uncertainty_mode: str = "point-estimate"
    rainfall: RainfallSampling = field(default_factory=RainfallSampling)

    def __post_init__(self) -> None:
        """Refuse an unknown choice, a design's settings under another design, and realizations the mode cannot use."""
        path = "sampling"
        _choice(f"{path}.design", self.design, SAMPLING_DESIGNS)
        _choice(f"{path}.plan", self.plan, SAMPLING_PLANS)
        _choice(f"{path}.unit", self.unit, SAMPLING_UNITS)
        _choice(f"{path}.uncertainty_mode", self.uncertainty_mode, UNCERTAINTY_MODES)
        if isinstance(self.rainfall, Mapping):
            _set(self, "rainfall", RainfallSampling.from_dict(self.rainfall))
        stratified = {"strata": self.strata, "shallow_tail_mass": self.shallow_tail_mass, "deep_tail_mass": self.deep_tail_mass}
        importance = {"proposal_bands": self.proposal_bands or None, "magnitude_strata": self.magnitude_strata}
        if self.design != "stratified":
            _unset(path, stratified, f"they belong to the stratified design; sampling.design is {self.design!r}")
        if self.design != "importance":
            _unset(path, importance, f"they belong to the importance design; sampling.design is {self.design!r}")
        if self.scope is not None:
            _choice(f"{path}.scope", self.scope, PARAMETRIC_SCOPES)
            _set(self, "scope", None if self.scope == "annual" else self.scope)
        if self.pattern_pairing is not None:
            _choice(f"{path}.pattern_pairing", self.pattern_pairing, PATTERN_PAIRINGS)
        if self.design != "parametric":
            _unset(path, {"scope": self.scope, "bins": self.bins, "pattern_pairing": self.pattern_pairing,
                          "pattern_neighbours": self.pattern_neighbours},
                   f"they belong to the parametric design; sampling.design is {self.design!r}")
        if self.pattern_pairing == "knn":
            _set(self, "pattern_pairing", None)
        elif self.pattern_pairing == "rank-band":
            _unset(path, {"pattern_neighbours": self.pattern_neighbours}, "it belongs to kNN pattern pairing")
        if self.pattern_neighbours is not None:
            _set(self, "pattern_neighbours", _whole(f"{path}.pattern_neighbours", self.pattern_neighbours, at_least=1,
                                                    what="a whole number of storms, at least 1"))
        elif self.scope is not None:
            _unset(path, {"bins": self.bins}, "it belongs to the parametric design's annual scope")
        if self.strata is not None:
            _set(self, "strata", _whole(f"{path}.strata", self.strata, at_least=2, what="a whole number of strata, at least 2"))
        for name in ("shallow_tail_mass", "deep_tail_mass"):
            if getattr(self, name) is not None:
                _set(self, name, _real(f"{path}.{name}", getattr(self, name), above=0.0, below=1.0, what="a mass between 0 and 1"))
        if (self.shallow_tail_mass or 0.0) + (self.deep_tail_mass or 0.0) >= 1.0:
            raise ValueError("sampling.shallow_tail_mass and deep_tail_mass must leave mass between the tails; their sum must be below 1.")
        bands = tuple(_real(f"{path}.proposal_bands", value, above=0.0, what="depths above 0 in") for value in self.proposal_bands)
        if any(b <= a for a, b in zip(bands, bands[1:], strict=False)):
            raise ValueError(f"sampling.proposal_bands must rise; got {list(bands)}.")
        _set(self, "proposal_bands", bands)
        if self.magnitude_strata is not None:
            _set(self, "magnitude_strata", _whole(f"{path}.magnitude_strata", self.magnitude_strata, at_least=1, what="a whole number, at least 1"))
        _set(self, "count", _whole(f"{path}.count", self.count, at_least=1, what="a whole number, at least 1"))
        _set(self, "seed", _whole(f"{path}.seed", self.seed, at_least=0, what="a whole number, at least 0"))
        _set(self, "realizations", _whole(f"{path}.realizations", self.realizations, at_least=1, what="a whole number, at least 1"))
        if self.uncertainty_mode == "point-estimate" and self.realizations != 1:
            raise ValueError("sampling.uncertainty_mode point-estimate has one realization; set realizations 1 or a predictive or full-uncertainty mode.")
        if self.uncertainty_mode != "point-estimate" and self.realizations < 2:
            raise ValueError(f"sampling.uncertainty_mode {self.uncertainty_mode} draws knowledge realizations; sampling.realizations must be at least 2.")
        if self.design == "parametric":
            if self.unit != "years" or self.plan != "monte-carlo" or self.uncertainty_mode != "point-estimate":
                raise ValueError("sampling.design parametric counts synthetic years in a Monte Carlo point estimate; set "
                                 "sampling.unit years, sampling.plan monte-carlo and sampling.uncertainty_mode point-estimate.")
            if self.bins is not None:
                _set(self, "bins", _whole(f"{path}.bins", self.bins, at_least=1, what="a whole number of bins, at least 1"))
            bins = self.bins or PARAMETRIC_BINS
            if self.scope is None and self.count % bins:
                raise ValueError(f"sampling.count {self.count} must be a whole number of years in each of the {bins} bins of "
                                 "the parametric design's annual scope.")

    @classmethod
    def from_dict(cls, document: Mapping[str, Any]) -> SamplingSettings:
        """Return the sampling of a mapping.

        Parameters
        ----------
        document : mapping
            The ``sampling`` block.

        Returns
        -------
        SamplingSettings
            The settings.
        """
        return _section(cls, document, "sampling")

    def to_dict(self) -> dict[str, Any]:
        """Return the sampling as a mapping.

        Returns
        -------
        dict
            The ``sampling`` block.
        """
        return _mapping(self, skip=() if self.proposal_bands else ("proposal_bands",))


@dataclass(frozen=True)
class CatalogSettings:
    """How the catalog's storms were selected, as the study states it; by default as the catalog's own provenance records.

    Parameters
    ----------
    selection : str, optional
        ``top``, the deepest storms of each year; ``groups``, storm groups; or ``pot``, peaks over a threshold. Default None, as
        the catalog was built.
    per_year : float, optional
        The storms or groups a year; ``top`` and ``groups`` need it. Default None.
    threshold_in : float, optional
        The POT threshold; ``pot`` needs it. Default None.
    separation_hours : float, optional
        The least time between two storms' starts. Default None.
    """

    selection: str | None = None
    per_year: float | None = None
    threshold_in: float | None = None
    separation_hours: float | None = None

    def __post_init__(self) -> None:
        """Refuse an unknown selection and settings it does not read or needs."""
        path = "catalog"
        values = {"per_year": self.per_year, "threshold_in": self.threshold_in, "separation_hours": self.separation_hours}
        if self.selection is None:
            _unset(path, values, "they describe a selection; set catalog.selection")
            return
        _choice(f"{path}.selection", self.selection, CATALOG_SELECTIONS)
        needed = "threshold_in" if self.selection == "pot" else "per_year"
        if values[needed] is None:
            raise ValueError(f"catalog.selection {self.selection} needs catalog.{needed}.")
        if self.selection != "pot":
            _unset(path, {"threshold_in": self.threshold_in}, f"the {self.selection} selection has no threshold")
        for name, value in values.items():
            if value is not None:
                _set(self, name, _real(f"{path}.{name}", value, above=0.0, what="a positive number"))

    @classmethod
    def from_dict(cls, document: Mapping[str, Any]) -> CatalogSettings:
        """Return the catalog settings of a mapping.

        Parameters
        ----------
        document : mapping
            The ``catalog`` block.

        Returns
        -------
        CatalogSettings
            The settings.
        """
        return _section(cls, document, "catalog")

    def to_dict(self) -> dict[str, Any]:
        """Return the catalog settings as a mapping.

        Returns
        -------
        dict
            The ``catalog`` block.
        """
        return _mapping(self)


@dataclass(frozen=True)
class UncertaintySettings:
    """The frequency curve's limits.

    Parameters
    ----------
    method : str, optional
        ``storm-rate``, the storm-count rate interval: Gamma((n + 1) Lambda_p / c, rate (n + 1) / c) on the curve's rate at AEP p,
        n the effective record length (times the overlap factor), read back through the curve; ``annual-beta``, not qualified
        (over-covers): the range of an order statistic of the effective record, Beta((n + 1)(1 - p), (n + 1) p), read back
        through the curve (``order-statistics`` and ``order statistics`` still read as it, and the spelling given is kept); on
        the coverage cards (``docs/reference/uq.md``) its 90 % interval passed the 87 to 93 % gate on synthetic parents (C1, 9/9) and at Kanawha
        (C4-L1, 87.5 %), and over-covered at Duwamish (93.1 %) and Trinity (94.0 %, C4-L1); read through a parent, it
        over-covered all three basins on C4-PAR and C4-PAT (93.6 to 98.5 %); ``bootstrap``; or ``jackknife``. Default ``storm-rate``.
    erl : str or float, optional
        The effective record length: a stated number of years, or ``computed``, the SST pre-process's measure (the study's
        ``erl`` step, ``stochastics.uncertainty.erl``). Default ``computed``.
    experimental : bool, optional
        ``True`` opts in to an experimental method that fails its coverage checks (``jackknife``, the circular jackknife), which is
        refused without it; the study records ``experimental: true``. ``False`` reads as unset (None). ``True`` with a method
        that is not experimental is refused.
    count_law : str, optional
        The bootstrap's and the jackknife's treatment of a count law other than Poisson in each replicate: ``refit`` re-estimates
        it on the replicate's record years (the full uncertainty), ``fixed-shape`` holds its shape (conditional). Unset reads as
        ``refit`` (``count_law_policy``); refused beside the two intervals.
    selection_weights : str, optional
        Their treatment of the seasonal storm law's selection weights: ``refit`` re-fits the seasonal tilt per replicate,
        ``fixed`` holds the weights (conditional). Unset reads as ``refit``; refused beside the two intervals.
    erl_value : str, optional
        Which computed record length the interval reads: ``h-zero``, max(Y, Y / rho_bar_eff), the value the coverage cards graded;
        or ``with-h``, the form with the heterogeneity penalty H. Unset reads as ``h-zero``; only with ``erl: computed``.
    rate_c : str or float, optional
        The storm-rate interval's c: ``computed``, the curve's rate over the catalog's storm rate (rate Y / N), or a stated positive
        number. Unset reads as ``computed``; only beside ``storm-rate``.
    overlap : bool, optional
        Whether the storm-rate interval reads the overlap curve, n_k = n kappa_bar / kappa_k. Unset reads as true on a
        nonparametric curve (a parametric curve never reads it); only beside ``storm-rate``.
    overlap_tail : str, optional
        The overlap curve kappa outside the graded AEPs 0.95 to 0.05: ``hold``, at its value at the nearer graded end, or ``read`` on the catalog.
        Unset reads as ``hold``; only beside ``storm-rate``. Which is right is not yet graded.
    level : float, optional
        The two-sided level of every interval, in (0, 1). Unset reads as 0.90.
    response_erl_factor : float, optional
        For a routed (response) curve: the stated factor in (0, 1] on the record length, for the runoff model's predictive
        uncertainty. The routed n is the factor times the record length, may fall below Y, and is recorded as the response record
        length, never as the effective record length. Unset reads as 1.
    """

    method: str = "storm-rate"
    erl: str | float = "computed"
    experimental: bool | None = None
    count_law: str | None = None
    selection_weights: str | None = None
    erl_value: str | None = None
    rate_c: str | float | None = None
    overlap: bool | None = None
    overlap_tail: str | None = None
    level: float | None = None
    response_erl_factor: float | None = None

    def __post_init__(self) -> None:
        """Refuse an unknown method, an experimental method without the opt-in, and an ERL that is neither computed nor a positive number."""
        _set(self, "method", "order-statistics" if self.method == _FLAT_UNCERTAINTY else self.method)
        _choice("uncertainty.method", self.method, UNCERTAINTY_METHODS)
        if self.experimental is not None and not isinstance(self.experimental, bool):
            raise TypeError(f"uncertainty.experimental must be true or false; got {self.experimental!r}.")
        _set(self, "experimental", True if self.experimental else None)
        require_experimental(self.method, bool(self.experimental))
        if self.experimental and self.method not in EXPERIMENTAL_METHODS:
            raise ValueError(f"uncertainty.experimental applies only to an experimental method ({', '.join(EXPERIMENTAL_METHODS)}); "
                             f"the {self.method} method is not experimental: drop experimental.")
        if self.erl != "computed":
            if not _is_number(self.erl) or not math.isfinite(self.erl) or not self.erl > 0:
                raise ValueError(f"erl must be 'computed' or a positive number of years; got {self.erl!r}.")
            _set(self, "erl", float(self.erl))
        if self.count_law is not None:
            _choice("uncertainty.count_law", self.count_law, RESAMPLER_COUNT_LAWS)
        if self.selection_weights is not None:
            _choice("uncertainty.selection_weights", self.selection_weights, RESAMPLER_SELECTION_WEIGHTS)
        if self.interval in INTERVAL_METHODS and (self.count_law is not None or self.selection_weights is not None):
            raise ValueError("uncertainty.count_law and uncertainty.selection_weights apply to the bootstrap and the jackknife; "
                             "the storm-rate and annual-beta (order-statistics) intervals read the curve's own law: drop them, or choose "
                             "another method.")
        self._check_intervals()

    def _check_intervals(self) -> None:
        """Refuse an interval key outside its method or its range."""
        if self.erl_value is not None:
            _choice("uncertainty.erl_value", self.erl_value, ERL_VALUES)
            if self.erl != "computed":
                raise ValueError("uncertainty.erl_value chooses between the computed record lengths; a stated erl has one: drop erl_value.")
        rate_keys = [name for name in ("rate_c", "overlap", "overlap_tail") if getattr(self, name) is not None]
        if rate_keys and self.method != "storm-rate":
            raise ValueError(f"uncertainty.{', uncertainty.'.join(rate_keys)} apply to the storm-rate interval; the {self.method} method does "
                             "not read them: drop them, or choose storm-rate.")
        if self.rate_c is not None and self.rate_c != "computed":
            if not _is_number(self.rate_c) or not math.isfinite(self.rate_c) or not self.rate_c > 0:
                raise ValueError(f"uncertainty.rate_c must be 'computed' or a positive number; got {self.rate_c!r}.")
            _set(self, "rate_c", float(self.rate_c))
        if self.overlap is not None and not isinstance(self.overlap, bool):
            raise TypeError(f"uncertainty.overlap must be true or false; got {self.overlap!r}.")
        if self.overlap_tail is not None:
            _choice("uncertainty.overlap_tail", self.overlap_tail, OVERLAP_TAILS)
        if self.level is not None:
            if not _is_number(self.level) or not 0.0 < self.level < 1.0:
                raise ValueError(f"uncertainty.level must be a probability in (0, 1); got {self.level!r}.")
            _set(self, "level", float(self.level))
        if self.response_erl_factor is not None:
            if not _is_number(self.response_erl_factor) or not 0.0 < self.response_erl_factor <= 1.0:
                raise ValueError(f"uncertainty.response_erl_factor must be in (0, 1]; got {self.response_erl_factor!r}.")
            _set(self, "response_erl_factor", float(self.response_erl_factor))

    @property
    def interval(self) -> str:
        """The interval the method names: ``annual-beta`` for ``annual-beta`` and its ``order-statistics`` spelling, else the method."""
        return "annual-beta" if self.method in ("annual-beta", "order-statistics") else self.method

    @property
    def erl_value_policy(self) -> str:
        """The computed record length the interval reads: ``erl_value``, or ``h-zero`` when unset."""
        return self.erl_value or "h-zero"

    @property
    def rate_c_policy(self) -> str | float:
        """The storm-rate interval's c: ``rate_c``, or ``computed`` when unset."""
        return "computed" if self.rate_c is None else self.rate_c

    @property
    def overlap_policy(self) -> bool:
        """Whether a nonparametric curve's storm-rate interval reads the overlap curve: ``overlap``, or true when unset."""
        return True if self.overlap is None else self.overlap

    @property
    def overlap_tail_policy(self) -> str:
        """The overlap curve outside the graded AEPs: ``overlap_tail``, or ``hold`` when unset."""
        return self.overlap_tail or "hold"

    @property
    def level_value(self) -> float:
        """The two-sided level of every interval: ``level``, or 0.90 when unset."""
        return 0.90 if self.level is None else self.level

    @property
    def response_factor(self) -> float:
        """The routed curve's factor on the record length: ``response_erl_factor``, or 1 when unset."""
        return 1.0 if self.response_erl_factor is None else self.response_erl_factor

    @property
    def count_law_policy(self) -> str:
        """The resamplers' count-law policy in force: ``count_law``, or ``refit`` when unset."""
        return self.count_law or "refit"

    @property
    def selection_weights_policy(self) -> str:
        """The resamplers' selection-weight policy in force: ``selection_weights``, or ``refit`` when unset."""
        return self.selection_weights or "refit"

    @classmethod
    def from_dict(cls, document: Mapping[str, Any]) -> UncertaintySettings:
        """Return the uncertainty settings of a mapping.

        Parameters
        ----------
        document : mapping
            The ``uncertainty`` block.

        Returns
        -------
        UncertaintySettings
            The settings.
        """
        return _section(cls, document, "uncertainty")

    @property
    def flat_method(self) -> str:
        """The method as earlier study files named it: ``order statistics``."""
        return _FLAT_UNCERTAINTY if self.method == "order-statistics" else self.method

    def to_dict(self) -> dict[str, Any]:
        """Return the uncertainty settings as a mapping.

        Returns
        -------
        dict
            The ``uncertainty`` block.
        """
        return _mapping(self)


_SECTIONS: dict[str, type] = {
    "domain": DomainSettings, "normal_grid": NormalGridSettings, "arrivals": ArrivalSettings, "parent": ParentSettings,
    "storm_sampling": StormSamplingSettings, "temperature": TemperatureSettings, "initial_conditions": InitialConditionSettings,
    "sampling": SamplingSettings, "catalog": CatalogSettings, "uncertainty": UncertaintySettings,
}
"""The sections of a ``recipe`` block and their types."""


def _flat_update(key: str, value: Any) -> tuple[str, dict[str, Any]]:
    """Return the section and the settings a flat key of an earlier study file sets."""
    if key == "arrival":
        return "arrivals", {"process": value}
    if key == "arrival_rate":
        if value is not None and (not _is_number(value) or not math.isfinite(value) or not value > 0):
            raise ValueError(f"arrival_rate must be a positive number of storms a year; got {value!r}.")
        return "arrivals", {} if value is None else {"rate": "fixed", "fixed_rate": value}
    if key == "normal_grid":
        grid = NormalGridSettings.from_name(value)
        return "normal_grid", {"source": grid.source} | ({} if grid.return_period is None else {"return_period": grid.return_period})
    if key == "storm_law":
        return "storm_sampling", {"law": value}
    if key == "state_pool":
        return "initial_conditions", {"state_pool": {"pool": value}}
    if key == "erl":
        return "uncertainty", {"erl": value}
    return key, {{"temperature": "mode", "initial_conditions": "mode", "uncertainty": "method"}[key]: value}


def _merge(target: dict[str, Any], updates: Mapping[str, Any], where: str, *, override: bool) -> None:
    """Merge settings into a section's mapping; without ``override`` a setting given twice is refused."""
    for name, value in updates.items():
        if isinstance(value, Mapping) and isinstance(target.get(name), Mapping):
            merged = dict(target[name])
            _merge(merged, value, _where(where, name), override=override)
            target[name] = merged
        elif name in target and not override and target[name] != value:
            raise ValueError(f"{_where(where, name)} is given twice, once by an earlier flat key; give it once.")
        else:
            target[name] = value


def _differences(found: Mapping[str, Any], default: Mapping[str, Any]) -> dict[str, Any]:
    """Return the settings of one mapping that differ from another's, nested."""
    out = {}
    for name, value in found.items():
        base = default.get(name, MISSING)
        if isinstance(value, Mapping) and isinstance(base, Mapping):
            inner = _differences(value, base)
            if inner:
                out[name] = inner
        elif value != base:
            out[name] = value
    return out


@dataclass(frozen=True, init=False)
class SstOptions:
    """Every option of a storm-transposition study, checked when built.

    Each keyword is a section, given as its settings object or as a mapping, ``critical_duration_hours``, or a flat key of an
    earlier study file (``FLAT_KEYS``), which sets its part of a section. A setting given twice is refused.

    Parameters
    ----------
    **choices : object
        The sections and flat keys; a section left out takes its defaults.

    Attributes
    ----------
    domain : DomainSettings
        How the transposition domain is drawn.
    critical_duration_hours : float
        The duration a pair's depth is measured over, hours. Default 72.
    normal_grid : NormalGridSettings
        The normal grid.
    arrivals : ArrivalSettings
        The arrival rate and process.
    parent : ParentSettings
        The parent distribution.
    storm_sampling : StormSamplingSettings
        How storms are drawn.
    temperature : TemperatureSettings
        Temperature and potential evapotranspiration.
    initial_conditions : InitialConditionSettings
        A routed event's initial conditions.
    sampling : SamplingSettings
        The sampling design and the draws.
    catalog : CatalogSettings
        How the catalog's storms were selected.
    uncertainty : UncertaintySettings
        The curve's limits and the effective record length.

    Raises
    ------
    ValueError
        If a key is unknown, a value is out of range, a setting is given twice, or two settings cannot run together.

    Examples
    --------
    >>> options = SstOptions.from_dict({"normal_grid": "aorc-mean", "arrivals": {"rate": "fixed", "fixed_rate": 10}})
    >>> options.normal_grid.source, options.arrivals.fixed_rate, options.flat_choices()["arrival_rate"]
    ('aorc-mean', 10.0, 10.0)
    """

    domain: DomainSettings
    critical_duration_hours: float
    normal_grid: NormalGridSettings
    arrivals: ArrivalSettings
    parent: ParentSettings
    storm_sampling: StormSamplingSettings
    temperature: TemperatureSettings
    initial_conditions: InitialConditionSettings
    sampling: SamplingSettings
    catalog: CatalogSettings
    uncertainty: UncertaintySettings

    def __init__(self, **choices: Any) -> None:
        unknown = sorted(set(choices) - set(_SECTIONS) - set(FLAT_KEYS))
        if unknown:
            raise ValueError(f"Unknown recipe choices: {unknown}. The sections are {sorted([*_SECTIONS, 'critical_duration_hours'])}.")
        built: dict[str, Any] = {}
        given: dict[str, dict[str, Any]] = {}
        flat: dict[str, Any] = {}
        for key, value in choices.items():
            if key in _SECTIONS and isinstance(value, _SECTIONS[key]):
                built[key] = value
            elif key in _SECTIONS and isinstance(value, Mapping):
                given[key] = dict(value)
            elif key != "critical_duration_hours":
                flat[key] = value
        for key, value in flat.items():
            section, updates = _flat_update(key, value)
            if section in built:
                raise ValueError(f"{key} is given twice: the {section} section is set as well.")
            _merge(given.setdefault(section, {}), updates, section, override=False)
        for name, cls in _SECTIONS.items():
            value = built.get(name)
            object.__setattr__(self, name, value if value is not None else cls.from_dict(given[name]) if name in given else cls())
        hours = choices.get("critical_duration_hours", 72.0)
        if not _is_number(hours) or not math.isfinite(hours) or hours <= 0:
            raise ValueError(f"critical_duration_hours must be a positive number of hours; got {hours!r}.")
        object.__setattr__(self, "critical_duration_hours", float(hours))
        self._check_combinations()

    def _check_combinations(self) -> None:
        """Refuse settings of two sections that cannot run together."""
        if self.parent.kind == "regional" and self.domain.method != "grow":
            raise ValueError("parent.kind regional reads the grown domain's growth curve, so it needs domain.method grow.")
        if self.arrivals.process in ("water-year-coupled", "block", "whole") and self.initial_conditions.mode != "per-year":
            raise ValueError(f"Coupled, block and whole arrivals (arrivals.process {self.arrivals.process}) tie a year's storms to its record water "
                             "year, so they need initial_conditions.mode per-year.")
        if self.sampling.design == "importance" and self.arrivals.process != "poisson":
            raise ValueError(f"sampling.design importance weighs events under Poisson arrivals; arrivals.process is {self.arrivals.process}.")
        if self.sampling.design == "parametric":
            if self.parent.kind == "none":
                raise ValueError("sampling.design parametric scales the catalog's patterns to a parent's magnitudes; set parent.kind.")
            if self.parent.kind == "catalog-poisson-gpd":
                raise ValueError("sampling.design parametric draws the parent's magnitudes at the pooled (storm, placement) exceedance rate at "
                                 "its threshold; parent.kind catalog-poisson-gpd counts storms over the threshold a year, another rate. "
                                 "Use parent.kind catalog-pooled-gpd.")
            if self.parent.kind == "regional" and self.sampling.scope == "poisson":
                raise ValueError("sampling.design parametric with parent.kind regional draws the grown domain's annual law, which has "
                                 "no event rate for Poisson years; set sampling.scope annual.")
            if self.sampling.scope == "poisson" and self.parent.below_threshold == "scale":
                raise ValueError("parent.below_threshold scale keeps an annual law's continuous lower tail, which only the "
                                 "parametric design's annual scope draws; Poisson years take empirical or zero-event.")

    @classmethod
    def from_dict(cls, document: Mapping[str, Any] | None) -> SstOptions:
        """Return the options of a study file's ``recipe`` block.

        Parameters
        ----------
        document : mapping or None
            The sections and flat keys. None gives the defaults.

        Returns
        -------
        SstOptions
            The options.

        Raises
        ------
        ValueError
            If a key is unknown, a value is out of range, a setting is given twice, or two settings cannot run together.
        """
        if document is None:
            return cls()
        if not isinstance(document, Mapping):
            raise ValueError(f"The recipe must be a JSON object; got {document!r}.")
        return cls(**document)

    @classmethod
    def from_file(cls, path: Any) -> SstOptions:
        """Return the options of a JSON file.

        Parameters
        ----------
        path : str or os.PathLike or None
            A JSON object of sections and flat keys. None gives the defaults.

        Returns
        -------
        SstOptions
            The options.
        """
        import json
        from pathlib import Path

        return cls() if path is None else cls.from_dict(json.loads(Path(path).read_text("utf-8")))

    @classmethod
    def from_record(cls, record: Mapping[str, Any]) -> SstOptions:
        """Return the options a run's record of its choices states: the flat choices, then its ``options`` block.

        A study writes the choices of the recipe it resolved as the ten flat choices of earlier files plus an ``options``
        block of whatever else differs from the defaults (the ``recipe`` member of ``tables/recipe.json``). This reads
        that record back: the flat choices over the defaults first (a None changes nothing), then each section of
        ``options`` over them, so ``options.temperature.pet`` refines the flat ``temperature`` mode rather than
        replacing it.

        Parameters
        ----------
        record : mapping
            The record: flat keys (``FLAT_KEYS`` and ``critical_duration_hours``) and an optional ``options`` mapping of
            sections.

        Returns
        -------
        SstOptions
            The options.

        Raises
        ------
        ValueError
            If the record is not a mapping, ``options`` is not a mapping of sections, or a choice is unknown or out of
            range.

        Examples
        --------
        >>> options = SstOptions.from_record({"storm_law": "non-seasonal", "temperature": "none",
        ...                                   "options": {"temperature": {"pet": "none"}}})
        >>> options.temperature.mode, options.temperature.pet, options.storm_sampling.law
        ('none', 'none', 'non-seasonal')
        """
        if not isinstance(record, Mapping):
            raise ValueError(f"A recipe record must be a JSON object; got {record!r}.")
        flat = {key: value for key, value in record.items() if key != "options"}
        sections = record.get("options", {})
        if not isinstance(sections, Mapping) or not all(key in _SECTIONS for key in sections):
            raise ValueError(f"The record's options must be a mapping of sections {list(_SECTIONS)}; got {sections!r}.")
        # The temperature mode and its pet are checked together, so the flat mode is applied with the block's pet.
        temperature = sections.get("temperature")
        if isinstance(flat.get("temperature"), str) and isinstance(temperature, Mapping):
            sections = {**sections, "temperature": {"mode": flat.pop("temperature"), **temperature}}
        return cls().with_options(**flat).with_options(**sections)

    def to_dict(self) -> dict[str, Any]:
        """Return every section as a mapping that ``from_dict`` reads back to these options.

        Returns
        -------
        dict
            The ``recipe`` block.
        """
        out: dict[str, Any] = {name: getattr(self, name).to_dict() for name in _SECTIONS}
        return {"critical_duration_hours": self.critical_duration_hours, **out}

    def with_options(self, **choices: Any) -> SstOptions:
        """Return the options with every choice that was given, a flat key or a section's mapping, over these.

        Parameters
        ----------
        **choices : object
            Flat keys and section mappings to change. A value of None, a command-line flag left unset, changes nothing.

        Returns
        -------
        SstOptions
            The changed options.
        """
        document = self.to_dict()
        for key, value in choices.items():
            if value is None:
                continue
            if key == "critical_duration_hours":
                document[key] = value
                continue
            if key not in _SECTIONS and key not in FLAT_KEYS:
                raise ValueError(f"Unknown recipe choices: {[key]}.")
            section, updates = (key, dict(value)) if key in _SECTIONS and isinstance(value, Mapping) else _flat_update(key, value)
            if section == "arrivals" and updates.get("rate", "fixed") != "fixed":
                document["arrivals"].pop("fixed_rate", None)
            if key == "normal_grid" and not isinstance(value, Mapping):
                document["normal_grid"].pop("return_period", None)
            _merge(document[section], updates, section, override=True)
        return SstOptions.from_dict(document)

    def flat_choices(self) -> dict[str, Any]:
        """Return the ten flat choices of earlier study files, as earlier programs recorded them.

        Returns
        -------
        dict
            ``arrival``, ``normal_grid``, ``storm_law``, ``temperature``, ``initial_conditions``, ``arrival_rate``, ``state_pool``,
            ``uncertainty``, ``erl`` and ``critical_duration_hours``.
        """
        return {"arrival": self.arrivals.flat_process, "normal_grid": self.normal_grid.name, "storm_law": self.storm_sampling.flat_law,
                "temperature": self.temperature.mode, "initial_conditions": self.initial_conditions.mode, "arrival_rate": self.arrivals.fixed_rate,
                "state_pool": self.initial_conditions.state_pool.pool, "uncertainty": self.uncertainty.flat_method, "erl": self.uncertainty.erl,
                "critical_duration_hours": self.critical_duration_hours}

    def changes_beyond_flat(self) -> dict[str, Any]:
        """Return the settings that differ from the defaults and that the flat choices do not hold, nested by section.

        Returns
        -------
        dict
            Empty for options the flat keys of an earlier study file can state.
        """
        changes = _differences(self.to_dict(), SstOptions().to_dict())
        changes.pop("critical_duration_hours", None)
        covered = {"arrivals": ("process", "fixed_rate"), "normal_grid": ("source", "return_period"), "storm_sampling": ("law",),
                   "temperature": ("mode",), "initial_conditions": ("mode",), "uncertainty": ("method", "erl")}
        for section, names in covered.items():
            for name in names:
                changes.get(section, {}).pop(name, None)
        if self.arrivals.rate in ("calibrated", "fixed"):
            changes.get("arrivals", {}).pop("rate", None)
        pool = changes.get("initial_conditions", {}).get("state_pool", {})
        pool.pop("pool", None)
        if not pool:
            changes.get("initial_conditions", {}).pop("state_pool", None)
        return {section: values for section, values in changes.items() if values}

    @property
    def arrival(self) -> str:
        """The arrival process as earlier study files named it."""
        return self.arrivals.flat_process

    @property
    def arrival_rate(self) -> float | None:
        """The fixed rate, storms a year; None unless the rate is fixed."""
        return self.arrivals.fixed_rate

    @property
    def storm_law(self) -> str:
        """The storm law as the measures name it, ``seasonal`` or ``exposure``."""
        return self.storm_sampling.flat_law

    @property
    def state_pool(self) -> str:
        """The state pool."""
        return self.initial_conditions.state_pool.pool

    @property
    def erl(self) -> str | float:
        """The effective record length input: ``computed`` (supplied by the consumer) or the stated years."""
        return self.uncertainty.erl

    def describe(self) -> list[OptionRow]:
        """Return every setting in force, section by section, as a report lists it.

        A method's or a choice's own settings are listed only where it is chosen. ``default`` compares each value with the default
        options.

        Returns
        -------
        list of OptionRow
            The rows.
        """
        default = SstOptions()
        rows: list[OptionRow] = []

        def add(section: str, key: str, label: str, value: str, path: str, *, same: bool | None = None, note: str = "") -> None:
            parts = key.split(".")
            found, base = self, default
            for part in parts:
                found, base = getattr(found, part, None), getattr(base, part, None)
            rows.append(OptionRow(section, key, label, value, found == base if same is None else same, path, note))

        domain = self.domain
        methods = {"user": "User polygon", "slam": "SLAM", "grow": "GROW: homogeneous region growth"}
        add("Domain", "domain.method", "Method", methods[domain.method], "both")
        if domain.experimental:
            add("Domain", "domain.experimental", "Experimental method", "Opted in", "both", same=False)
        if domain.method == "slam":
            slam, base = domain.slam, SlamSettings()
            add("Domain", "domain.slam.mode", "SLAM mode", {"SIM": "SIM, grown to a target area", "SIG": "SIG, the significance test"}[slam.mode], "both",
                same=slam.mode == base.mode)
            add("Domain", "domain.slam.statistics", "Statistics tested", ", ".join(slam.statistics), "both", same=slam.statistics == base.statistics)
            add("Domain", "domain.slam.composite", "Composite", slam.composite.capitalize(), "both", same=slam.composite == base.composite)
            add("Domain", "domain.slam.season", "Season", "the whole year" if (slam.season_start, slam.season_end) == ("0101", "1231")
                else f"{slam.season_start} to {slam.season_end}", "both", same=(slam.season_start, slam.season_end) == (base.season_start, base.season_end))
            add("Domain", "domain.slam.trials", "Bootstrap trials", _number_words(slam.trials), "both", same=slam.trials == base.trials)
            add("Domain", "domain.slam.seed", "Seed", str(slam.seed), "both", same=slam.seed == base.seed)
            if slam.target_area_ratio is not None:
                add("Domain", "domain.slam.target_area_ratio", "Target area ratio", f"×{slam.target_area_ratio:g} the watershed", "both", same=False)
            if slam.significance is not None:
                add("Domain", "domain.slam.significance", "Significance level", f"{slam.significance:g}", "both", same=False)
        if domain.method == "grow":
            grow, base = domain.grow, GrowSettings()
            if not grow.barriers:
                add("Domain", "domain.grow.barriers", "Barriers", "None", "both", same=True)
            for barrier in grow.barriers:
                joined = ", the basin joined" if barrier.union_basin else ""
                add("Domain", "domain.grow.barriers", f"Barrier, {barrier.kind}",
                    f"{barrier.layer}, {barrier.field} in {', '.join(barrier.codes)}{joined}", "both", same=False)
            if grow.barriers:
                add("Domain", "domain.grow.barriers", "Barrier buffer",
                    "the watershed's furthest point outside it plus one cell, opened only where the basin crosses it", "both", same=True)
            level = ((f"the normalization ratio within {grow.ratio_cap:g}" if grow.ratio_cap is not None else "the normalization ratio, no cap")
                     if grow.normalized else f"raw depths, the mean annual maximum within {100.0 * (grow.tolerance_level - 1.0):g} %")
            grow_rows = (("share", "Within a hard barrier", f"at most {100.0 * grow.share:g} % of a footprint across it", grow.share == base.share),
                    ("normalized", "Level", level,
                     (grow.normalized, grow.ratio_cap, grow.tolerance_level) == (base.normalized, base.ratio_cap, base.tolerance_level)),
                    ("tolerance_season", "Storm season", f"at most {100.0 * grow.tolerance_season:g} % of storms in other months",
                     grow.tolerance_season == base.tolerance_season),
                    ("tolerance_width", "Storm width", f"correlation lengths within {100.0 * (grow.tolerance_width - 1.0):g} %",
                     grow.tolerance_width == base.tolerance_width),
                    ("tolerance_day_share", "Wettest day", f"its share of the 72-hour depth within {100.0 * grow.tolerance_day_share:g} points",
                     grow.tolerance_day_share == base.tolerance_day_share),
                    ("h_accept", "Homogeneity", f"the largest region with H1 below {grow.h_accept:g}; envelope below {grow.h_envelope:g}",
                     (grow.h_accept, grow.h_envelope) == (base.h_accept, base.h_envelope)),
                    ("homogeneity_sites", "Homogeneity test",
                     f"at most {_number_words(grow.homogeneity_sites)} sites, {_number_words(grow.homogeneity_simulations)} simulations",
                     (grow.homogeneity_sites, grow.homogeneity_simulations) == (base.homogeneity_sites, base.homogeneity_simulations)),
                    ("rungs", "Regions tested", f"{_number_words(grow.rungs)}, the edge placed by {_number_words(grow.refinements)} bisections",
                     (grow.rungs, grow.refinements) == (base.rungs, base.refinements)),
                    ("smoothing_areas", "Smoothing", f"each characteristic averaged over {grow.smoothing_areas:g} basin areas",
                     grow.smoothing_areas == base.smoothing_areas),
                    ("soft_penalty", "Soft barrier", f"the way across counts {1.0 + grow.soft_penalty:g} times", grow.soft_penalty == base.soft_penalty),
                    ("sampling_resamples", "Membership",
                     f"{_number_words(grow.sampling_resamples)} subsamples of {100.0 * grow.subsample:g} % of the water years",
                     (grow.sampling_resamples, grow.subsample) == (base.sampling_resamples, base.subsample)),
                    ("rate", "Exceedances", f"{grow.rate:g} storms a year", grow.rate == base.rate),
                    ("lattice_km", "Statistics lattice", f"{grow.lattice_km:g} km", grow.lattice_km == base.lattice_km),
                    ("seed", "Seed", str(grow.seed), grow.seed == base.seed))
            for name, label, value, same in grow_rows:
                add("Domain", f"domain.grow.{name}", label, value, "both", same=same)

        add("Critical duration", "critical_duration_hours", "Critical duration", _number_words(self.critical_duration_hours, "hours"), "both")

        normal = self.normal_grid
        sources = {"default": "Atlas 14 where it covers the catalog, otherwise the AORC mean", "none": "None, the catalog as found",
                   "atlas14": "Atlas 14", "aorc-mean": "AORC mean annual maximum", "aorc-ari": "AORC frequency depth"}
        add("Normal grid", "normal_grid.source", "Source", sources[normal.source], "both")
        if normal.source in ("default", "atlas14"):
            add("Normal grid", "normal_grid.return_period", "Atlas 14 return period", _number_words(normal.atlas14_return_period, "years"), "both",
                same=normal.atlas14_return_period == ATLAS14_RETURN_PERIOD)
        if normal.source == "aorc-ari":
            add("Normal grid", "normal_grid.return_period", "AORC return period", _number_words(normal.aorc_return_period, "years"), "both",
                same=normal.aorc_return_period == AORC_RETURN_PERIOD)
        if normal.source != "none":
            add("Normal grid", "normal_grid.duration", "Duration", f"the critical duration, {_number_words(self.critical_duration_hours, 'hours')}", "both",
                same=self.critical_duration_hours == default.critical_duration_hours)
        add("Normal grid", "normal_grid.smoothing", "AORC smoothing", "the split-year test's width" if normal.smoothing == "split-year"
            else f"{normal.smoothing:g} km", "both")

        arrivals = self.arrivals
        rates = {"calibrated": "Calibrated at the study's anchors", "counted": "Counted, the storm-count likelihood",
                 "fixed": f"Fixed at {arrivals.fixed_rate or 0:g} storms a year"}
        add("Arrivals", "arrivals.rate", "Rate", rates[arrivals.rate], "both", same=arrivals.rate == "calibrated")
        add("Arrivals", "arrivals.process", "Process", arrivals.process.replace("-", " ").capitalize(), "both")
        add("Arrivals", "arrivals.calibrator", "Rate calibrator", {"exact_enumeration": "Exact enumeration", "monte_carlo": "Monte Carlo"}[arrivals.calibrator], "routed")
        add("Arrivals", "arrivals.ties", "Ties at a depth", arrivals.ties.capitalize(), "routed")

        parent = self.parent
        kinds = {"none": "None, nonparametric", "user": "User-defined", "catalog-poisson-gpd": "Catalog-derived (Poisson-GPD)",
                 "catalog-pooled-gpd": "Catalog-derived (pooled basin-average GPD)", "regional": "Regional (GROW growth curve)"}
        add("Parent distribution", "parent.kind", "Parent", kinds[parent.kind], "both")
        if parent.user is not None:
            user = parent.user
            text = (f"{user.family} ({', '.join(f'{p:g}' for p in user.parameters)})" if user.form == "annual"
                    else f"GPD above {user.threshold:g} in, scale {user.scale:g} in, shape {user.shape:g}, {user.rate:g} a year")
            add("Parent distribution", "parent.user", "Stated distribution", text, "both", same=False)
        if parent.threshold == SCORE_TEST:
            text = f"Score test of {', '.join(_number_words(c) for c in parent.threshold_candidates)}"
            add("Parent distribution", "parent.threshold", "Threshold", text, "both", same=False)
        elif parent.threshold is not None:
            add("Parent distribution", "parent.threshold", "Fixed threshold", _number_words(parent.threshold), "both", same=False)
        if parent.experimental:
            add("Parent distribution", "parent.experimental", "Experimental method", "Opted in", "both", same=False)
        if parent.kind == "catalog-pooled-gpd":
            add("Parent distribution", "parent.season", "Form",
                "One GPD of the pooled pairs" if parent.season is None else "Two-season Coles point process", "both")
            if parent.change_points is not None:
                add("Parent distribution", "parent.change_points", "Season change points",
                    f"Block days {parent.change_points[0]} and {parent.change_points[1]}, stated", "both", same=False)
        if parent.kind == "regional":
            add("Parent distribution", "parent.regional_family", "Regional family",
                "GEV (Poisson-GPA annual law); Hosking-Wallis Z reported only" if parent.regional_family is None
                else "Hosking-Wallis Z among GLO, GEV, GNO and PE3; the kappa when none fits" if parent.regional_family == "auto"
                else f"{parent.regional_family}, stated", "both")
            if parent.regional_family in (None, "auto"):
                add("Parent distribution", "parent.regional_simulation", "Sites simulated for Z",
                    "Correlated sites" if parent.regional_simulation is None else "Independent sites", "both")
        if parent.kind != "none":
            add("Parent distribution", "parent.below_threshold", "Below the threshold", parent.below_threshold.replace("-", " ").capitalize(), "both")

        storms = self.storm_sampling
        add("Storm sampling", "storm_sampling.law", "Law", "Seasonal" if storms.law == "seasonal" else "Non-seasonal, by exposure alone", "both")
        if storms.law == "seasonal":
            add("Storm sampling", "storm_sampling.harmonics", "Seasonal harmonics", str(storms.harmonics), "both")
            add("Storm sampling", "storm_sampling.target_depth_in", "Season matched above", f"{storms.target_depth_in:g} in", "both")
            add("Storm sampling", "storm_sampling.normalize_above_in", "Rate held above", f"{storms.rate_threshold_in:g} in", "both",
                same=storms.normalize_above_in is None)

        temperature = self.temperature
        add("Temperature", "temperature.mode", "Temperature", "Co-transposed with the storm" if temperature.mode == "co-transposed" else "None", "both")
        if temperature.mode != "none":
            add("Temperature", "temperature.pet", "Potential ET", "Hamon" if temperature.pet == "hamon" else "None", "both")
        if temperature.pet == "hamon":
            add("Temperature", "temperature.hamon_coefficient", "Hamon coefficient", f"{temperature.hamon_coefficient:g}", "both",
                note="the apply kernel's default is 0.0055")
        if temperature.lapse_rate != "none":
            rate = ("Monthly, estimated from the catalog's temperature on the terrain" if temperature.lapse_rate == "monthly-estimated"
                    else f"{1000.0 * temperature.lapse_rate:g} K/km, constant")
            add("Temperature", "temperature.lapse_rate", "Lapse rate", rate, "both", note="the standard atmosphere's is 6.5 K/km")
            add("Temperature", "temperature.elevation", "Elevation", "PRISM 800-m DEM (gage_reference.prism_dem)"
                if temperature.elevation_source == "prism" else "The study's DEM (elevation_dem)", "both", same=temperature.elevation is None)

        ic = self.initial_conditions
        modes = {"per-year": "One record water year per synthetic year", "per-event": "One state per storm", "fixed": "One fixed state"}
        add("Initial conditions", "initial_conditions.mode", "Mode", modes[ic.mode], "routed")
        if ic.mode != "fixed":
            window = {"seasonal-kernel": "Seasonal kernel", "season": "The storm's season", "date": f"Within {ic.half_width_days or 0:g} days of the storm's date"}
            add("Initial conditions", "initial_conditions.window", "Window", window[ic.window], "routed", same=ic.window == "seasonal-kernel")
            pool = ic.state_pool
            settings = [f"{label} {getattr(pool, name):g}" for name, label in (("gate_depth_in", "gate depth (in)"), ("gate_days", "gate days"),
                        ("floor_in", "floor (in)"), ("depth_bandwidth", "depth bandwidth")) if getattr(pool, name) is not None]
            add("Initial conditions", "initial_conditions.state_pool", "State pool", pool.pool.replace("-", " ").capitalize()
                + (f", {', '.join(settings)}" if settings else ""), "routed", same=pool == StatePoolSettings())
        else:
            add("Initial conditions", "initial_conditions.state", "State", str(ic.state), "routed", same=False)

        sampling = self.sampling
        designs = {"exact": "Exact enumeration", "monte-carlo": "Monte Carlo", "stratified": "Stratified", "importance": "Importance",
                   "parametric": "Parametric (the parent's magnitudes on the catalog's patterns)"}
        add("Sampling", "sampling.design", "Design", designs[sampling.design],
            "rainfall" if sampling.design == "exact" else "both" if sampling.design == "parametric" else "routed")
        if sampling.design == "parametric":
            add("Sampling", "sampling.scope", "Layout",
                f"Annual strata, {sampling.bins or PARAMETRIC_BINS} bins" if sampling.scope is None else "Poisson synthetic years",
                "both", same=sampling.scope is None and sampling.bins is None)
            add("Sampling", "sampling.pattern_pairing", "Pattern pairing",
                "Alignment bands" if sampling.pattern_pairing == "rank-band"
                else f"Nearest storms in severity, {sampling.pattern_neighbours or 50} storms",
                "both", same=sampling.pattern_pairing is None and sampling.pattern_neighbours is None)
        if sampling.design == "stratified":
            text = ", ".join(f"{label} {getattr(sampling, name):g}" for name, label in (("strata", "strata"), ("shallow_tail_mass", "shallow tail mass"),
                             ("deep_tail_mass", "deep tail mass")) if getattr(sampling, name) is not None) or "the routed driver's own"
            add("Sampling", "sampling.stratified", "Strata", text, "routed", same=False)
        if sampling.design == "importance":
            bands = f"bands at {', '.join(f'{b:g}' for b in sampling.proposal_bands)} in" if sampling.proposal_bands else ""
            strata = f"{sampling.magnitude_strata} magnitude strata" if sampling.magnitude_strata is not None else ""
            add("Sampling", "sampling.importance", "Proposal", ", ".join(t for t in (bands, strata) if t) or "the routed driver's own", "routed", same=False)
        add("Sampling", "sampling.plan", "Plan", {"monte-carlo": "Monte Carlo", "latin-hypercube": "Latin hypercube"}[sampling.plan], "routed")
        add("Sampling", "sampling.count", "Run length", _number_words(sampling.count, sampling.unit), "routed",
            same=(sampling.count, sampling.unit) == (default.sampling.count, default.sampling.unit))
        add("Sampling", "sampling.seed", "Seed", str(sampling.seed), "routed")
        add("Sampling", "sampling.realizations", "Realizations", str(sampling.realizations), "routed")
        add("Sampling", "sampling.uncertainty_mode", "Uncertainty mode", sampling.uncertainty_mode.replace("-", " ").capitalize(), "routed")
        rain = sampling.rainfall
        for name, label, value in (("years", "Synthetic years (annual-maximum correlation)", _number_words(rain.years)),
                                   ("seed", "Seed of the sampled tables", str(rain.seed)), ("rate_resamples", "Rate interval resamples", _number_words(rain.rate_resamples)),
                                   ("null_draws", "Fit-test null draws", _number_words(rain.null_draws)),
                                   ("homogeneity_simulations", "Homogeneity simulations", _number_words(rain.homogeneity_simulations))):
            add("Sampling", f"sampling.rainfall.{name}", label, value, "rainfall")

        catalog = self.catalog
        if catalog.selection is None:
            add("Catalog", "catalog.selection", "Selection", "As the catalog was built", "both")
        else:
            words = {"top": f"The deepest {catalog.per_year or 0:g} storms a year", "groups": f"Storm groups, {catalog.per_year or 0:g} a year",
                     "pot": f"Peaks over {catalog.threshold_in or 0:g} in" + (f", about {catalog.per_year:g} a year" if catalog.per_year else "")}
            separation = f", {catalog.separation_hours:g} hours apart" if catalog.separation_hours else ""
            add("Catalog", "catalog.selection", "Selection", words[catalog.selection] + separation, "both", same=False)

        uncertainty = self.uncertainty
        add("Uncertainty", "uncertainty.method", "Uncertainty method", uncertainty.method.replace("-", " ").capitalize(), "both")
        add("Uncertainty", "uncertainty.erl", "Effective record length", "Computed from the catalog" if uncertainty.erl == "computed"
            else f"{uncertainty.erl:g} years, stated", "both")
        if uncertainty.experimental:
            add("Uncertainty", "uncertainty.experimental", "Experimental method", "Opted in", "both", same=False)
        if uncertainty.erl == "computed":
            add("Uncertainty", "uncertainty.erl_value", "Record length the interval reads",
                {"h-zero": "H = 0: max(Y, Y / rho)", "with-h": "With the heterogeneity penalty H"}[uncertainty.erl_value_policy], "both",
                same=uncertainty.erl_value is None)
        if uncertainty.method == "storm-rate":
            c = uncertainty.rate_c_policy
            add("Uncertainty", "uncertainty.rate_c", "Storm-rate factor c", "Computed: rate Y / N" if c == "computed" else f"{c:g}, stated",
                "both", same=uncertainty.rate_c is None)
            add("Uncertainty", "uncertainty.overlap", "Overlap curve", "Read" if uncertainty.overlap_policy else "Not read", "both",
                same=uncertainty.overlap is None)
            add("Uncertainty", "uncertainty.overlap_tail", "Overlap outside AEP 0.95 to 0.05",
                {"hold": "Held at the nearer graded end", "read": "Read on the catalog"}[uncertainty.overlap_tail_policy], "both",
                same=uncertainty.overlap_tail is None)
        add("Uncertainty", "uncertainty.level", "Interval level", f"{100.0 * uncertainty.level_value:g} %", "both", same=uncertainty.level is None)
        if uncertainty.response_erl_factor is not None:
            add("Uncertainty", "uncertainty.response_erl_factor", "Routed record factor", f"{uncertainty.response_erl_factor:g}, stated",
                "routed", same=False)
        if uncertainty.interval not in INTERVAL_METHODS:
            words = {"refit": "Refit on each replicate's years", "fixed-shape": "Shape held (conditional)",
                     "fixed": "Held (conditional)"}
            add("Uncertainty", "uncertainty.count_law", "Count law in each replicate", words[uncertainty.count_law_policy],
                "both", same=uncertainty.count_law is None)
            add("Uncertainty", "uncertainty.selection_weights", "Seasonal weights in each replicate",
                words[uncertainty.selection_weights_policy], "both", same=uncertainty.selection_weights is None)
        return rows
