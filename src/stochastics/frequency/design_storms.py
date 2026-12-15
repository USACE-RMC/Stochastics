"""Standard design-storm temporal patterns: NOAA Atlas 14 temporal distributions and NRCS 24-hour types.

A standard design storm is a dimensionless cumulative mass curve: the fraction of the storm depth that has
fallen by each time, rising from 0 at the start to 1 at the end. This module holds three families and turns any
of them into ordinary pattern templates for a rainfall-frequency driver:

- **NOAA Atlas 14 temporal distributions** (``fetch_temporal_distribution``, ``atlas14_temporal_curve``): the
  published decile curves of the first- to fourth-quartile cases and of all cases, at the 6-, 12-, 24- and 96-hour
  durations, for each temporal-distribution area of Atlas 14 Volumes 1 to 12. They are fetched from the
  Hydrometeorological Design Studies Center (HDSC) data server as the comma-delimited files its temporal
  distribution page serves, cached under the ``stochastics.frequency.atlas14-temporal-cache`` 1.0 contract (one
  inputs-fingerprinted directory per area and duration, holding the verbatim payload and a manifest with its
  SHA-256), and replayed offline. A 48- or 72-hour request returns the 96-hour curve: Atlas 14 publishes no 48- or
  72-hour distribution, and the rainfall-frequency recipe scales the pattern's peak critical-duration window, so the
  96-hour shape carries any critical duration up to 96 hours.
- **NRCS Type I, IA, II and III 24-hour distributions** (``nrcs_type_curve``): the cumulative fractions at the
  0.1-hour interval that NEH Part 630 Chapter 4 Section 630.0403 defines, read from the packaged table (contract
  ``stochastics.frequency.nrcs-distributions`` 1.0, ``data/nrcs_24h_distributions.json``). The values are the USDA
  NRCS public-domain distributions whose source document is NEH Part 630 Chapter 4 and WinTR-20. They were read
  from the copy the HEC-HMS source carries (``ScsStorm.java``, commit 8df1bbe34, a 1-minute step sampled every
  sixth value); HEC-HMS is only the carrier of the numbers, and no HEC-HMS code was taken. The Type II values
  reproduce the NEH 630 Chapter 4 Figure 4-31 ratios to within half of their printed third decimal. A caller may
  pass another pinned table with ``path``. The types are legacy: NEH 630.0403(8) concludes that their use be
  discontinued in areas covered by NOAA Atlas 14 data, and every NRCS storm carries that caveat.
- **The DDF-nested extension of a 24-hour core** (``nest_with_ddf``): a storm longer than 24 hours built around a
  24-hour core curve so that the depth in the nested window of every duration from 24 hours up to the storm
  duration follows supplied depth-duration ratios. The extra depth beyond the core is placed in blocks of one time
  step, alternately after and before the core, in decreasing incremental depth: the alternating-block principle of
  Chow, Maidment and Mays (1988), applied here around a 24-hour core rather than around a single
  peak block. The nesting around an NRCS core is this library's construction, not an NRCS procedure.

``standard_storm`` is the one entry point: it returns a ``DesignStorm``, the curve resampled to a uniform time
step (linear in cumulative mass, exact wherever the step grid meets a published ordinate, monotone from 0 to 1),
its unit-total increments and its provenance. ``DesignStorm.to_pattern_templates`` copies the increments to every
sub-basin, because a standard pattern is spatially uniform, and leaves every month eligible; the recipe rescales a
pattern by the target depth over its own peak critical-duration window depth, so a unit-total pattern needs no
special scaling.

References
----------
- Bonnin, G.M., Martin, D., Lin, B., Parzybok, T., Yekta, M., Riley, D. (2004, revised 2006). NOAA Atlas 14,
  Precipitation-Frequency Atlas of the United States, Volume 2 Version 3.0, Appendix A.1, Temporal distributions of
  heavy precipitation. NOAA National Weather Service, Silver Spring, MD. The temporal distribution files:
  https://hdsc.nws.noaa.gov/pfds/pfds_temporal.html.
- USDA Natural Resources Conservation Service (2019). National Engineering Handbook Part 630 Hydrology, Chapter 4,
  Storm Rainfall Depth and Distribution, 210-630-H, Amendment 88. Section 630.0403.
- Chow, V.T., Maidment, D.R., Mays, L.W. (1988). Applied Hydrology. McGraw-Hill, New York (the alternating block
  method of design hyetographs; a book without a DOI).
"""

from __future__ import annotations

import hashlib
import http.client
import json
import math
import re
import threading
import time
import urllib.error
import urllib.request
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from types import MappingProxyType
from typing import Any

import numpy as np

from stochastics import _https
from stochastics._version import __version__
from stochastics.gridded._files import canonical_json_bytes, process_lock, sha256_file, write_atomically
from stochastics.gridded.cache import default_cache_root

__all__ = [
    "ATLAS14_TEMPORAL_AREAS",
    "ATLAS14_TEMPORAL_DURATIONS",
    "BASE_URL",
    "CACHE_CONTRACT",
    "CACHE_CONTRACT_VERSION",
    "NRCS_CAVEAT",
    "NRCS_TABLE_CONTRACT",
    "NRCS_TYPES",
    "DesignStorm",
    "DesignStormDataUnavailableError",
    "StandardCurve",
    "TemporalDistributionCacheError",
    "TemporalDistributionOfflineMissError",
    "TemporalDistributionTable",
    "TemporalDistributionUnavailableError",
    "atlas14_temporal_curve",
    "fetch_temporal_distribution",
    "nest_with_ddf",
    "nrcs_type_curve",
    "standard_storm",
]

BASE_URL = "https://hdsc.nws.noaa.gov/pub/hdsc/data"
"""Directory of the HDSC temporal-distribution files (``<directory>/<file>_<area>_<duration>h_temporal.csv``)."""

CACHE_CONTRACT = "stochastics.frequency.atlas14-temporal-cache"
"""Contract identifier embedded in every cached temporal-distribution manifest."""

CACHE_CONTRACT_VERSION = "1.0"
"""Contract version this module writes; its reader accepts major version 1."""

NRCS_TABLE_CONTRACT = "stochastics.frequency.nrcs-distributions"
"""Contract identifier of a pinned NRCS 24-hour distribution table file (major version 1)."""

NRCS_TYPES: tuple[str, ...] = ("I", "IA", "II", "III")
"""The NRCS 24-hour synthetic distribution types."""

NRCS_CAVEAT = ("The NRCS Type I, IA, II and III distributions are legacy: NEH Part 630 Chapter 4, Section "
               "630.0403(8), concludes that their use be discontinued in areas covered by NOAA Atlas 14 data; "
               "prefer an Atlas 14 temporal distribution there.")
"""The legacy caveat every NRCS design storm carries."""

ATLAS14_TEMPORAL_DURATIONS: tuple[float, ...] = (6.0, 12.0, 24.0, 96.0)
"""The durations, in hours, at which Atlas 14 publishes temporal distributions."""

ATLAS14_TEMPORAL_AREAS: Mapping[str, tuple[str, ...]] = MappingProxyType({
    "sa": ("general", "convective"),
    "orb": ("general",),
    "pr": ("general",),
    "hi": ("general",),
    "pi": ("general",),
    "ca": tuple(str(number) for number in range(1, 15)),
    "ak": ("1", "2"),
    "mw": ("1", "2", "3", "4"),
    "se": ("1", "2"),
    "ne": ("1", "2"),
    "tx": ("1", "2", "3"),
    "inw": ("1", "2"),
})
"""The temporal-distribution areas of each Atlas 14 region token, as the HDSC temporal page offers them.

The region tokens are the page's: ``sa`` Volume 1 (Semiarid Southwest), ``orb`` Volume 2 (Ohio River Basin and
Surrounding States), ``pr`` Volume 3 (Puerto Rico and the U.S. Virgin Islands), ``hi`` Volume 4 (Hawaiian Islands),
``pi`` Volume 5 (Selected Pacific Islands), ``ca`` Volume 6 (California), ``ak`` Volume 7 (Alaska), ``mw`` Volume 8
(Midwestern States), ``se`` Volume 9 (Southeastern States), ``ne`` Volume 10 (Northeastern States), ``tx`` Volume
11 (Texas) and ``inw`` Volume 12 (Interior Northwest). The maps of the areas are on the HDSC temporal page."""

_REGION_DIRECTORY = {"ca": "sw"}
"""Server directories that differ from the region token (California files sit under ``sw``)."""

_DATASET_DIRECTORY = "atlas14_temporal"
"""Cache subdirectory holding every cached temporal-distribution file."""

_LOCK_DIRECTORY = ".locks"
"""Cache subdirectory holding one producer lock file per cached file."""

_MAX_PAYLOAD_BYTES = 1 << 20
"""Largest payload the default fetcher accepts, in bytes; the published files are a few tens of kilobytes."""

_QUARTILES: tuple[str, ...] = ("1", "2", "3", "4", "all")
"""Case keys of a parsed table: the first to fourth quartile and all cases."""

_DECILES: tuple[int, ...] = (10, 20, 30, 40, 50, 60, 70, 80, 90)
"""The decile labels Atlas 14 publishes, in percent."""

_AXIS_TOLERANCE_PERCENT = 0.05
"""Half a unit of the published one-decimal percent-of-duration axis: a smaller departure is rounding."""

_MASS_TOLERANCE_PERCENT = 0.05
"""Half a unit of the published one-decimal percent of precipitation: the end value must be 100 within it."""

_LOCKS: dict[str, threading.Lock] = {}
"""This process's thread lock per cached file, held around the process lock."""

_LOCKS_GUARD = threading.Lock()
"""Guards the creation of entries in ``_LOCKS``."""


class DesignStormDataUnavailableError(LookupError):
    """The data a design-storm family needs is not available to the package.

    Raised for the NRCS types when the table file is missing (the packaged one removed, or a ``path`` that does not
    exist). It takes the exception message as its one argument.
    """


class TemporalDistributionUnavailableError(OSError):
    """The HDSC server did not deliver a temporal-distribution file: the transfer failed.

    Parameters
    ----------
    url : str
        The file request that failed.
    message : str
        The exception message.
    """

    def __init__(self, url: str, message: str) -> None:
        super().__init__(message)
        self.url = url


class TemporalDistributionOfflineMissError(OSError):
    """Offline replay requested a temporal-distribution file that is not cached.

    Parameters
    ----------
    directory : Path
        The cache folder the file would occupy.
    message : str
        The exception message.
    """

    def __init__(self, directory: Path, message: str) -> None:
        super().__init__(message)
        self.directory = directory


class TemporalDistributionCacheError(ValueError):
    """A cached temporal-distribution file is unusable; delete its folder and fetch it again.

    Parameters
    ----------
    directory : Path
        The cache folder to delete.
    message : str
        The exception message.
    """

    def __init__(self, directory: Path, message: str) -> None:
        super().__init__(message)
        self.directory = directory


def _freeze(array: np.ndarray) -> np.ndarray:
    """Return a float64 copy of an array marked read-only."""
    copy = np.array(array, dtype=np.float64)
    copy.flags.writeable = False
    return copy


@dataclass(frozen=True, eq=False)
class StandardCurve:
    """A dimensionless cumulative mass curve of a design storm at its native knots.

    Parameters
    ----------
    family : str
        The family token (``"atlas14"``, ``"nrcs"``, ``"nrcs-ddf-nested"`` or a caller's own).
    name : str
        A display name, for example ``"Atlas 14 orb general 24-h, quartile 1, 50 %"``.
    duration_hours : float
        The storm duration in hours, the last knot time.
    time_hours : array_like
        Knot times in hours, strictly increasing from 0 to ``duration_hours``.
    cumulative : array_like
        Cumulative fraction of the storm depth at each knot: nondecreasing, exactly 0 at the first knot and exactly
        1 at the last (zero-rain intervals are allowed).
    source : mapping, optional
        JSON-compatible provenance: the document, table, URL and SHA-256 of the data the curve came from.

    Raises
    ------
    ValueError
        If the knots are not as described.

    Examples
    --------
    >>> curve = StandardCurve("example", "triangle", 2.0, [0.0, 1.0, 2.0], [0.0, 0.75, 1.0])
    >>> curve.cumulative_at(0.5)[1].tolist()
    [0.0, 0.375, 0.75, 0.875, 1.0]
    """

    family: str
    name: str
    duration_hours: float
    time_hours: np.ndarray
    cumulative: np.ndarray
    source: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        times = np.array(self.time_hours, dtype=np.float64)
        mass = np.array(self.cumulative, dtype=np.float64)
        duration = float(self.duration_hours)
        label = f"standard curve {self.name!r}"
        if not isinstance(self.family, str) or not self.family.strip():
            raise ValueError("A standard curve needs a nonblank family.")
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("A standard curve needs a nonblank name.")
        if not math.isfinite(duration) or duration <= 0.0:
            raise ValueError(f"duration_hours of the {label} must be positive and finite; got {self.duration_hours!r}.")
        if times.ndim != 1 or mass.shape != times.shape or times.size < 2:
            raise ValueError(f"The {label} needs at least two knots with one cumulative fraction each.")
        if not (np.all(np.isfinite(times)) and np.all(np.isfinite(mass))):
            raise ValueError(f"The knots of the {label} must be finite.")
        if times[0] != 0.0 or times[-1] != duration or np.any(np.diff(times) <= 0.0):
            raise ValueError(f"The knot times of the {label} must rise strictly from 0 to {duration} h.")
        if mass[0] != 0.0 or mass[-1] != 1.0:
            raise ValueError(f"The cumulative fractions of the {label} must be exactly 0 at the start and exactly 1 at "
                             "the end; renormalize the table explicitly before building the curve.")
        if np.any(np.diff(mass) < 0.0):
            index = int(np.flatnonzero(np.diff(mass) < 0.0)[0]) + 1
            raise ValueError(f"The cumulative fractions of the {label} decrease at {times[index]} h.")
        source = json.loads(json.dumps(dict(self.source), allow_nan=False))
        object.__setattr__(self, "duration_hours", duration)
        object.__setattr__(self, "time_hours", _freeze(times))
        object.__setattr__(self, "cumulative", _freeze(mass))
        object.__setattr__(self, "source", MappingProxyType(source))

    def cumulative_at(self, step_hours: float) -> tuple[np.ndarray, np.ndarray]:
        """Resample the curve to a uniform time step.

        The cumulative mass is interpolated linearly between knots (RMC.Numerics ``Linear``), so the total is
        conserved and the curve stays monotone; wherever a grid time coincides with a knot the published value is
        returned exactly.

        Parameters
        ----------
        step_hours : float
            The time step in hours; it must divide the duration into a whole number of steps.

        Returns
        -------
        tuple of numpy.ndarray
            ``(times, cumulative)``: the grid times ``0, step, ..., duration`` in hours and the cumulative fraction
            at each, exactly 0 first and exactly 1 last.

        Raises
        ------
        ValueError
            If the step is not positive and finite or does not divide the duration.
        """
        from pynumerics.data import Linear  # noqa: PLC0415  (starts .NET on first use)

        steps = _whole_steps(self.duration_hours, step_hours, f"standard curve {self.name!r}")
        step = float(step_hours)
        times = np.arange(steps + 1, dtype=np.float64) * step
        times[-1] = self.duration_hours
        values = np.asarray(Linear(self.time_hours, self.cumulative).interpolate(times), dtype=np.float64).copy()
        tolerance = 1e-9 * self.duration_hours
        for knot, mass in zip(self.time_hours.tolist(), self.cumulative.tolist(), strict=True):
            index = int(round(knot / step))
            if abs(index * step - knot) <= tolerance and 0 <= index <= steps:
                values[index] = mass
        values[0] = 0.0
        values[-1] = 1.0
        times.flags.writeable = False
        values.flags.writeable = False
        return times, values

    def increments(self, step_hours: float) -> np.ndarray:
        """Return the unit-total incremental fractions at a uniform time step.

        Parameters
        ----------
        step_hours : float
            The time step in hours; it must divide the duration into a whole number of steps.

        Returns
        -------
        numpy.ndarray
            One nonnegative fraction per step, the differences of ``cumulative_at``; they sum to 1 up to rounding.
        """
        return np.diff(self.cumulative_at(step_hours)[1])


def _whole_steps(duration_hours: float, step_hours: float, label: str) -> int:
    """Return the whole number of steps of a duration, or raise.

    Parameters
    ----------
    duration_hours : float
        The duration in hours.
    step_hours : float
        The step in hours.
    label : str
        The object named in the error message.

    Returns
    -------
    int
        The number of steps.

    Raises
    ------
    ValueError
        If the step is not positive and finite or does not divide the duration within 1e-9 relative.
    """
    step = float(step_hours)
    if not math.isfinite(step) or step <= 0.0:
        raise ValueError(f"time_step_hours must be positive and finite; got {step_hours!r}.")
    steps = int(round(duration_hours / step))
    if steps < 1 or abs(steps * step - duration_hours) > 1e-9 * duration_hours:
        raise ValueError(f"A {step} h step does not divide the {duration_hours} h duration of the {label} into whole "
                         "steps.")
    return steps


@dataclass(frozen=True, eq=False)
class DesignStorm:
    """A standard design storm resampled to a uniform time step.

    Parameters
    ----------
    curve : StandardCurve
        The curve at its native knots.
    step_hours : float
        The time step in hours.
    time_hours : numpy.ndarray
        The grid times ``0, step, ..., duration`` in hours.
    cumulative : numpy.ndarray
        The cumulative fraction at each grid time, 0 first and 1 last.
    increments : numpy.ndarray
        The fraction falling in each step, one fewer than the grid times.
    provenance : mapping
        JSON-compatible provenance: the family, the curve's source and the construction choices.
    warnings : tuple of str, default ()
        Caveats a user must see, such as the NRCS legacy caveat or a substituted duration.
    """

    curve: StandardCurve
    step_hours: float
    time_hours: np.ndarray
    cumulative: np.ndarray
    increments: np.ndarray
    provenance: Mapping[str, Any]
    warnings: tuple[str, ...] = ()

    @classmethod
    def from_curve(cls, curve: StandardCurve, step_hours: float, provenance: Mapping[str, Any] | None = None,
                   warnings: Sequence[str] = ()) -> DesignStorm:
        """Resample a curve to a time step and wrap it as a design storm.

        Parameters
        ----------
        curve : StandardCurve
            The curve.
        step_hours : float
            The time step in hours; it must divide the curve's duration.
        provenance : mapping, optional
            Extra JSON-compatible provenance merged over the curve's own record.
        warnings : sequence of str, default ()
            Caveats to carry.

        Returns
        -------
        DesignStorm
            The resampled storm.
        """
        times, cumulative = curve.cumulative_at(step_hours)
        increments = np.diff(cumulative)
        increments.flags.writeable = False
        record = {"family": curve.family, "name": curve.name, "duration_hours": curve.duration_hours,
                  "step_hours": float(step_hours), "resampling": "linear in cumulative mass between knots; exact at "
                  "coinciding knots", "source": dict(curve.source)}
        record.update(json.loads(json.dumps(dict(provenance or {}), allow_nan=False)))
        return cls(curve, float(step_hours), times, cumulative, increments, MappingProxyType(record), tuple(warnings))

    def to_pattern_template(self, sub_basin_names: Sequence[str], *, name: str | None = None,
                            start: datetime = datetime(2000, 1, 1), weight: float = 1.0):
        """Return one pattern template: the unit-total increments copied to every sub-basin.

        Parameters
        ----------
        sub_basin_names : sequence of str
            The sub-basin names.
        name : str, optional
            The entry name; defaults to the curve's name.
        start : datetime.datetime, default 2000-01-01
            The nominal first-interval start (a standard pattern has no date).
        weight : float, default 1
            The selection weight.

        Returns
        -------
        stochastics.transposition.templates.PatternTemplate
            The entry, eligible in every month.

        Raises
        ------
        ValueError
            If the step is not a supported pattern interval or the names are empty.
        """
        from stochastics.transposition.templates import PatternTemplate  # noqa: PLC0415

        names = [str(n) for n in sub_basin_names]
        if not names:
            raise ValueError("At least one sub-basin name is required.")
        return PatternTemplate(name or self.curve.name, start, self.step_hours,
                               {n: self.increments for n in names}, weight)

    def to_pattern_templates(self, sub_basin_names: Sequence[str], *, depth_units: str = "mm",
                             scaling_mode: str = "peak_duration_window",
                             sub_basin_areas_m2: Mapping[str, float] | None = None):
        """Return the storm as a one-entry ``PatternTemplates`` set.

        The increments are fractions of the storm depth; the recipe rescales a pattern by the sampled depth over
        the pattern's own peak critical-duration window depth, so the declared units only label the series.

        Parameters
        ----------
        sub_basin_names : sequence of str
            The sub-basin names.
        depth_units : str, default "mm"
            The declared depth units.
        scaling_mode : {"peak_duration_window", "entire_pattern"}, default "peak_duration_window"
            Where the sampled magnitude's factor applies.
        sub_basin_areas_m2 : mapping of str to float, optional
            The sub-basins' physical areas.

        Returns
        -------
        stochastics.transposition.templates.PatternTemplates
            The templates, with this storm's provenance.
        """
        from stochastics.transposition.templates import PatternTemplates  # noqa: PLC0415

        template = self.to_pattern_template(sub_basin_names)
        provenance = {"producer": "stochastics.frequency.design_storms", **dict(self.provenance),
                      "warnings": list(self.warnings)}
        return PatternTemplates((template,), tuple(str(n) for n in sub_basin_names), depth_units, scaling_mode,
                                sub_basin_areas_m2, provenance)


# -- NOAA Atlas 14 temporal distributions -------------------------------------------------------------------------


@dataclass(frozen=True, eq=False)
class TemporalDistributionTable:
    """One parsed NOAA Atlas 14 temporal-distribution file: every case and decile at one duration.

    Parameters
    ----------
    region : str
        The region token (a key of ``ATLAS14_TEMPORAL_AREAS``).
    area : str
        The temporal-distribution area within the region.
    duration_hours : float
        The duration, one of ``ATLAS14_TEMPORAL_DURATIONS``.
    time_hours : numpy.ndarray
        The published time axis in hours, uniform from 0 to the duration.
    curves : mapping
        Cumulative fractions per case (``"1"`` to ``"4"`` for the quartiles, ``"all"``) and decile label (10 to 90
        percent), each parallel to ``time_hours``.
    metadata : mapping
        The file's title line, its URL and its SHA-256, any axis value read as the uniform grid value
        (``axis_corrections``) and any published value repaired by a rounding unit or two (``monotone_repairs``):
        an interior value printed above 100 percent read as 100, or a value raised to the one before it because
        the line dropped.
    """

    region: str
    area: str
    duration_hours: float
    time_hours: np.ndarray
    curves: Mapping[str, Mapping[int, np.ndarray]]
    metadata: Mapping[str, Any]

    def curve(self, quartile: int | str = "all", decile: int = 50) -> StandardCurve:
        """Return one published curve as a standard curve.

        Parameters
        ----------
        quartile : {1, 2, 3, 4, "all"}, default "all"
            The case: the quartile of the duration holding the largest share of the depth, or all cases.
        decile : int, default 50
            The published decile label in percent (10 to 90). Atlas 14 labels the most front-loaded line 10 % and
            the most back-loaded 90 %; the 50 % line is the median.

        Returns
        -------
        StandardCurve
            The curve, with the file's provenance.

        Raises
        ------
        ValueError
            If the quartile or decile is not published.
        """
        key = str(quartile).lower()
        if key not in self.curves:
            raise ValueError(f"quartile must be one of 1, 2, 3, 4 or 'all'; got {quartile!r}.")
        if decile not in self.curves[key]:
            raise ValueError(f"decile must be one of {_DECILES}; got {decile!r}.")
        case = "all cases" if key == "all" else f"quartile {key}"
        name = (f"Atlas 14 {self.region} {self.area} {self.duration_hours:g}-h, {case}, {decile} %")
        source = {"document": "NOAA Atlas 14 temporal distributions (Appendix A.1 of each volume)",
                  "table": f"{self.region} area {self.area}, {self.duration_hours:g} h, {case}, {decile} % line",
                  "url": self.metadata["url"], "sha256": self.metadata["sha256"],
                  "title": self.metadata.get("title", ""),
                  "axis_corrections": list(self.metadata.get("axis_corrections", ())),
                  "monotone_repairs": [dict(r) for r in self.metadata.get("monotone_repairs", ())
                                       if r["case"] == key and r["decile"] == decile]}
        return StandardCurve("atlas14", name, self.duration_hours, self.time_hours, self.curves[key][decile], source)


def _check_area(region: str, area: str, duration_hours: float) -> tuple[str, str, float]:
    """Validate an Atlas 14 temporal request and return its normalized tokens.

    Parameters
    ----------
    region : str
        The region token.
    area : str or int
        The area token.
    duration_hours : float
        The duration in hours.

    Returns
    -------
    tuple
        ``(region, area, duration)``.

    Raises
    ------
    ValueError
        If the region, area or duration is not published.
    """
    region_token = str(region).lower()
    if region_token not in ATLAS14_TEMPORAL_AREAS:
        raise ValueError(f"region must be one of {sorted(ATLAS14_TEMPORAL_AREAS)}; got {region!r}.")
    area_token = str(area).lower()
    if area_token not in ATLAS14_TEMPORAL_AREAS[region_token]:
        raise ValueError(f"The {region_token!r} region publishes the areas {ATLAS14_TEMPORAL_AREAS[region_token]}; "
                         f"got {area!r}.")
    duration = float(duration_hours)
    if duration not in ATLAS14_TEMPORAL_DURATIONS:
        raise ValueError(f"Atlas 14 publishes temporal distributions at {ATLAS14_TEMPORAL_DURATIONS} h; "
                         f"got {duration_hours!r}.")
    return region_token, area_token, duration


def _url(region: str, area: str, duration: float) -> str:
    """Return the HDSC URL of one temporal-distribution file."""
    directory = _REGION_DIRECTORY.get(region, region)
    return f"{BASE_URL}/{directory}/{region}_{area}_{int(duration)}h_temporal.csv"


def fetch_temporal_distribution(region: str, area: str | int, duration_hours: float, *,
                                cache_dir: Path | str | None = None,
                                transport: Callable[[str], bytes] | None = None, offline: bool = False,
                                timeout: float = 60.0, retries: int = 5,
                                backoff_seconds: float = 1.0) -> TemporalDistributionTable:
    """Fetch (or replay) one NOAA Atlas 14 temporal-distribution file and parse it.

    Parameters
    ----------
    region : str
        The region token, a key of ``ATLAS14_TEMPORAL_AREAS`` (``"orb"`` for Volume 2, for example).
    area : str or int
        The temporal-distribution area within the region (``"general"``, ``"convective"`` or an area number).
    duration_hours : float
        6, 12, 24 or 96.
    cache_dir : str or Path, optional
        The cache root; the default is the shared cache root's ``atlas14_temporal`` directory.
    transport : callable, optional
        Replacement fetcher ``transport(url) -> bytes`` for tests and mirrors.
    offline : bool, default False
        Read only the cache; a miss raises instead of touching the network.
    timeout : float, default 60
        Per-request timeout in seconds for the default fetcher.
    retries : int, default 5
        Attempts per request for the default fetcher.
    backoff_seconds : float, default 1
        Exponential-backoff base delay for the default fetcher.

    Returns
    -------
    TemporalDistributionTable
        Every case and decile of the file.

    Raises
    ------
    ValueError
        If the request is not published or the payload is not a temporal-distribution table.
    TemporalDistributionOfflineMissError
        If ``offline`` is set and the file is not cached.
    TemporalDistributionUnavailableError
        If the transfer fails.
    TemporalDistributionCacheError
        If the cached file disagrees with its manifest or no longer parses.

    Examples
    --------
    >>> table = fetch_temporal_distribution("orb", "general", 24)  # doctest: +SKIP
    >>> table.curve(1, 50).cumulative[1]  # doctest: +SKIP
    0.218
    """
    region_token, area_token, duration = _check_area(region, area, duration_hours)
    url = _url(region_token, area_token, duration)
    inputs = {"region": region_token, "area": area_token, "duration_hours": format(duration, "g")}
    fingerprint = hashlib.sha256(canonical_json_bytes(inputs)).hexdigest()
    root = Path(cache_dir) if cache_dir is not None else default_cache_root() / _DATASET_DIRECTORY
    directory = root / fingerprint
    payload = _read_cached(directory, fingerprint)
    if payload is None:
        if offline:
            raise TemporalDistributionOfflineMissError(directory, f"offline replay requested but the Atlas 14 "
                                                       f"temporal distribution {inputs} is not cached under {directory}")
        with _single_producer(root, fingerprint):
            payload = _read_cached(directory, fingerprint)
            if payload is None:
                fetcher = transport if transport is not None else _default_transport(timeout, retries,
                                                                                      backoff_seconds)
                try:
                    payload = fetcher(url)
                except OSError as error:
                    raise TemporalDistributionUnavailableError(url, f"Atlas 14 temporal distribution {url}: "
                                                               f"{error}") from error
                table = _parse_temporal(payload, region_token, area_token, duration, url)
                _write_cache(directory, inputs, fingerprint, url, payload)
                return table
    try:
        return _parse_temporal(payload, region_token, area_token, duration, url)
    except ValueError as error:
        raise TemporalDistributionCacheError(directory, f"the cached file under {directory} no longer parses "
                                             f"({error}); delete it and fetch again") from error


def atlas14_temporal_curve(region: str, area: str | int, duration_hours: float, *, quartile: int | str = "all",
                           decile: int = 50, **fetch: Any) -> StandardCurve:
    """Return one NOAA Atlas 14 temporal-distribution curve, mapping 48 and 72 hours to the 96-hour curve.

    Parameters
    ----------
    region : str
        The region token (see ``ATLAS14_TEMPORAL_AREAS``).
    area : str or int
        The temporal-distribution area.
    duration_hours : float
        6, 12, 24 or 96; 48 and 72 return the 96-hour curve (Atlas 14 publishes none at those durations).
    quartile : {1, 2, 3, 4, "all"}, default "all"
        The case.
    decile : int, default 50
        The published decile line in percent.
    **fetch
        Keyword arguments of ``fetch_temporal_distribution`` (``cache_dir``, ``transport``, ``offline``, ...).

    Returns
    -------
    StandardCurve
        The curve at its published knots.

    Raises
    ------
    ValueError
        If the duration is neither published nor 48 or 72 hours.
    """
    duration = float(duration_hours)
    published = 96.0 if duration in (48.0, 72.0) else duration
    table = fetch_temporal_distribution(region, area, published, **fetch)
    return table.curve(quartile, decile)


@contextmanager
def _single_producer(root: Path, fingerprint: str) -> Iterator[None]:
    """Hold one cached file's producer lock across this process's threads and other processes.

    Parameters
    ----------
    root : Path
        The cache root.
    fingerprint : str
        The request fingerprint, which names the file's directory and lock.

    Yields
    ------
    None
        While both locks are held.
    """
    with _LOCKS_GUARD:
        lock = _LOCKS.setdefault(str((root / fingerprint).absolute()), threading.Lock())
    with lock, process_lock(root / _LOCK_DIRECTORY / f"{fingerprint}.lock"):
        yield


def _default_transport(timeout: float, retries: int, backoff_seconds: float) -> Callable[[str], bytes]:
    """Build the bounded-retry standard-library fetcher over HTTPS.

    Parameters
    ----------
    timeout : float
        Per-request timeout in seconds.
    retries : int
        Attempts per request.
    backoff_seconds : float
        Exponential-backoff base delay in seconds.

    Returns
    -------
    callable
        A fetcher mapping a URL to the response bytes; it raises ``OSError`` after the last attempt.
    """
    def fetch(url: str) -> bytes:
        last: Exception | None = None
        for attempt in range(retries):
            try:
                request = urllib.request.Request(url, headers={"User-Agent": f"stochastics/{__version__}"})
                with _https.open_https(request, timeout) as response:
                    body = response.read(_MAX_PAYLOAD_BYTES + 1)
                if len(body) > _MAX_PAYLOAD_BYTES:
                    raise ValueError(f"Atlas 14 temporal payload exceeds the {_MAX_PAYLOAD_BYTES}-byte limit: {url}")
                return body
            except urllib.error.HTTPError as error:
                if error.fp is not None:
                    error.close()
                if error.code != 429 and error.code < 500:
                    raise OSError(f"HTTP {error.code}") from error
                last = error
            except (urllib.error.URLError, http.client.HTTPException, OSError) as error:
                last = error
            if attempt + 1 < retries:
                time.sleep(backoff_seconds * (2.0 ** attempt))
        raise OSError(f"failed after {retries} attempts") from last
    return fetch


def _read_cached(directory: Path, fingerprint: str) -> bytes | None:
    """Return a cached payload after checking its manifest and digest, or None when it is not cached.

    Parameters
    ----------
    directory : Path
        The file's cache directory.
    fingerprint : str
        The expected request fingerprint.

    Returns
    -------
    bytes or None
        The payload.

    Raises
    ------
    TemporalDistributionCacheError
        If the manifest or digest disagrees.
    """
    manifest_path = directory / "manifest.json"
    payload_path = directory / "payload.csv"
    if not manifest_path.is_file() or not payload_path.is_file():
        return None
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (ValueError, UnicodeDecodeError) as error:
        raise TemporalDistributionCacheError(directory, f"{manifest_path} is not readable JSON ({error})") from error
    version = manifest.get("version") if isinstance(manifest, dict) else None
    if (not isinstance(manifest, dict) or manifest.get("contract") != CACHE_CONTRACT or not isinstance(version, str)
            or version.split(".")[0] != CACHE_CONTRACT_VERSION.split(".")[0]
            or manifest.get("fingerprint") != fingerprint):
        raise TemporalDistributionCacheError(directory, f"{manifest_path} names another contract, major version or "
                                             "request; delete the folder and fetch again")
    digest = sha256_file(payload_path)
    if digest != manifest.get("sha256"):
        raise TemporalDistributionCacheError(directory, f"{payload_path} is corrupt: sha256 {digest} != manifest "
                                             f"{manifest.get('sha256')}")
    return payload_path.read_bytes()


def _write_cache(directory: Path, inputs: Mapping[str, str], fingerprint: str, url: str, payload: bytes) -> None:
    """Write a validated payload and its manifest atomically.

    Parameters
    ----------
    directory : Path
        The file's cache directory (created as needed).
    inputs : Mapping[str, str]
        The canonical request inputs.
    fingerprint : str
        The request fingerprint.
    url : str
        The URL the payload came from.
    payload : bytes
        The verbatim payload.
    """
    directory.mkdir(parents=True, exist_ok=True)
    write_atomically(directory / "payload.csv", payload)
    manifest = {"contract": CACHE_CONTRACT, "version": CACHE_CONTRACT_VERSION, "inputs": dict(inputs),
                "fingerprint": fingerprint, "url": url, "sha256": hashlib.sha256(payload).hexdigest()}
    write_atomically(directory / "manifest.json", (json.dumps(manifest, indent=2, sort_keys=True) + "\n").encode())


_ROW_SECTION = re.compile(r"^(first|second|third|fourth)\s+quartile\s*,?$|^all\s+cases\s*,?$", re.IGNORECASE)
_COLUMN_SECTION = re.compile(r"^cumulative percentages of total precipitation for "
                             r"(?:(first|second|third|fourth)-quartile|all) cases", re.IGNORECASE)
_ORDINAL = {"first": "1", "second": "2", "third": "3", "fourth": "4"}


def _numbers(cells: Sequence[str]) -> list[float]:
    """Return the nonblank cells of a row as floats."""
    return [float(cell) for cell in cells if cell.strip()]


def _parse_temporal(payload: bytes, region: str, area: str, duration: float, url: str) -> TemporalDistributionTable:
    """Parse a temporal-distribution file in either published layout.

    Some files (the Volume 1 and 2 files, for example) give each case as a row table: a ``percent of duration``
    row and one row per decile. Others (Volumes 8 and 11, for example) give each case as a column table: time in
    hours down the first column and one column per decile. Both layouts carry the same deciles; both read into
    cumulative fractions on a uniform time axis, whichever the area.

    Parameters
    ----------
    payload : bytes
        The verbatim file.
    region : str
        The region token.
    area : str
        The area token.
    duration : float
        The duration in hours.
    url : str
        The file's URL, recorded in the metadata.

    Returns
    -------
    TemporalDistributionTable
        The parsed table.

    Raises
    ------
    ValueError
        If the file is not a complete temporal-distribution table.
    """
    lines = [line.strip() for line in payload.decode("utf-8", "replace").splitlines()]
    title = next((line.rstrip(",").strip() for line in lines if "NOAA Atlas 14" in line), "")
    if not title:
        raise ValueError(f"{url} is not a NOAA Atlas 14 temporal distribution file.")
    raw: dict[str, tuple[list[float], dict[int, list[float]], str]] = {}
    index = 0
    while index < len(lines):
        line = lines[index]
        row_match = _ROW_SECTION.match(line)
        column_match = _COLUMN_SECTION.match(line)
        if row_match:
            case = _ORDINAL[row_match.group(1).lower()] if row_match.group(1) else "all"
            index += 1
            while index < len(lines) and not lines[index].lower().startswith("percent of duration"):
                index += 1
            if index >= len(lines):
                raise ValueError(f"{url}: the {case} table has no percent-of-duration row.")
            axis = _numbers(lines[index].split(",")[1:])
            deciles: dict[int, list[float]] = {}
            index += 1
            while index < len(lines) and re.match(r"^\d+%,", lines[index]):
                cells = lines[index].split(",")
                deciles[int(cells[0].rstrip("%"))] = _numbers(cells[1:])
                index += 1
            raw[case] = (axis, deciles, "percent")
            continue
        if column_match:
            case = _ORDINAL[column_match.group(1).lower()] if column_match.group(1) else "all"
            index += 1
            while index < len(lines) and not lines[index].lower().startswith("hours"):
                index += 1
            if index >= len(lines):
                raise ValueError(f"{url}: the {case} table has no hours header.")
            labels = [int(cell.strip().rstrip("%")) for cell in lines[index].split(",")[1:] if cell.strip()]
            axis = []
            columns: dict[int, list[float]] = {label: [] for label in labels}
            index += 1
            while index < len(lines) and re.match(r"^[0-9.]+\s*,", lines[index]):
                values = _numbers(lines[index].split(","))
                if len(values) != len(labels) + 1:
                    raise ValueError(f"{url}: a row of the {case} table has {len(values) - 1} values for "
                                     f"{len(labels)} deciles.")
                axis.append(values[0])
                for label, value in zip(labels, values[1:], strict=True):
                    columns[label].append(value)
                index += 1
            raw[case] = (axis, columns, "hours")
            continue
        index += 1
    if set(raw) != set(_QUARTILES):
        raise ValueError(f"{url}: expected the four quartile tables and the all-cases table; found {sorted(raw)}.")
    lengths = {len(axis) for axis, _, _ in raw.values()}
    if len(lengths) != 1 or next(iter(lengths)) < 2:
        raise ValueError(f"{url}: the case tables disagree on their time axis.")
    knots = next(iter(lengths))
    exact = np.arange(knots, dtype=np.float64) * (duration / (knots - 1))
    exact[-1] = duration
    corrections: list[dict[str, Any]] = []
    repairs: list[dict[str, Any]] = []
    curves: dict[str, dict[int, np.ndarray]] = {}
    for case in _QUARTILES:
        axis, deciles, unit = raw[case]
        for k, printed in enumerate(axis):
            expected = 100.0 * k / (knots - 1) if unit == "percent" else float(exact[k])
            tolerance = _AXIS_TOLERANCE_PERCENT if unit == "percent" else 1e-6 * duration
            if abs(printed - expected) > tolerance:
                # The axis is uniform by construction (Appendix A.1); a printed value off the grid is a misprint.
                corrections.append({"case": case, "index": k, "published": printed,
                                    "read_as": round(expected, 6), "unit": unit})
        if set(deciles) != set(_DECILES):
            raise ValueError(f"{url}: the {case} table carries the deciles {sorted(deciles)}.")
        curves[case] = {}
        for label in _DECILES:
            values = np.array(deciles[label], dtype=np.float64)
            if values.size != knots:
                raise ValueError(f"{url}: the {case} {label} % line has {values.size} values for {knots} times.")
            if values[0] != 0.0 or abs(values[-1] - 100.0) > _MASS_TOLERANCE_PERCENT:
                raise ValueError(f"{url}: the {case} {label} % line does not run from 0 to 100 percent.")
            # A value printed above 100 percent is rounding of the total; it is read as 100 before the final value
            # is forced to 100, so the curve stays monotone (a line printed ..., 100.04, 100 would otherwise drop).
            over = np.flatnonzero(values[:-1] > 100.0)
            repairs.extend({"case": case, "decile": label, "index": int(i), "published": float(values[i]),
                            "read_as": 100.0} for i in over.tolist())
            values = np.minimum(values, 100.0)
            drops = np.flatnonzero(np.diff(values) < 0.0)
            if drops.size:
                largest = float(np.max(values[drops] - values[drops + 1]))
                if largest > 2.0 * _MASS_TOLERANCE_PERCENT:
                    raise ValueError(f"{url}: the {case} {label} % line decreases by {largest} percent.")
                # A drop of a few hundredths of a percent is rounding in the published file; the running maximum
                # restores a monotone curve and the repair is recorded.
                repairs.extend({"case": case, "decile": label, "index": int(i) + 1, "published": float(values[i + 1]),
                                "read_as": float(values[i])} for i in drops.tolist())
                values = np.maximum.accumulate(values)
            fractions = values / 100.0
            fractions[-1] = 1.0
            curves[case][label] = _freeze(fractions)
    metadata = {"title": title, "url": url, "sha256": hashlib.sha256(payload).hexdigest(),
                "axis_corrections": tuple(corrections), "monotone_repairs": tuple(repairs)}
    return TemporalDistributionTable(region, area, duration, _freeze(exact),
                                     MappingProxyType({k: MappingProxyType(v) for k, v in curves.items()}),
                                     MappingProxyType(metadata))


# -- NRCS 24-hour distributions -----------------------------------------------------------------------------------


def nrcs_type_curve(kind: str, *, path: Path | str | None = None) -> StandardCurve:
    """Return an NRCS 24-hour distribution from a pinned table file.

    The table file is JSON under the ``stochastics.frequency.nrcs-distributions`` 1.0 contract:
    ``{"contract", "version", "step_hours": 0.1, "source": {"document", "table", "url", "sha256"},
    "data_sha256", "types": {"I": [241 cumulative fractions], "IA": [...], "II": [...], "III": [...]}}``. The source
    names where the values came from and the SHA-256 of the file they were read from; ``data_sha256`` is the
    SHA-256 of the ``types`` member as canonical JSON (sorted keys, no spaces), checked on every read.

    Parameters
    ----------
    kind : {"I", "IA", "II", "III"}
        The distribution type.
    path : str or Path, optional
        A table file under the contract; the default is the packaged table.

    Returns
    -------
    StandardCurve
        The 24-hour curve at 0.1-hour knots, family ``"nrcs"``, its source carrying the legacy caveat.

    Raises
    ------
    DesignStormDataUnavailableError
        If the table file does not exist.
    ValueError
        If the type is unknown, the file does not follow the contract or its data digest disagrees.

    Examples
    --------
    >>> curve = nrcs_type_curve("II")
    >>> float(curve.cumulative[120])
    0.663
    """
    token = str(kind).upper()
    if token not in NRCS_TYPES:
        raise ValueError(f"kind must be one of {NRCS_TYPES}; got {kind!r}.")
    packaged = Path(__file__).resolve().parent / "data" / "nrcs_24h_distributions.json"
    table_path = Path(path) if path is not None else packaged
    if not table_path.is_file():
        raise DesignStormDataUnavailableError(
            f"No NRCS 24-hour distribution table at {table_path}; supply a table file under the "
            f"{NRCS_TABLE_CONTRACT} 1.0 contract with path=, or use the Atlas 14 temporal distributions.")
    document = json.loads(table_path.read_text(encoding="utf-8"))
    version = document.get("version") if isinstance(document, dict) else None
    if (not isinstance(document, dict) or document.get("contract") != NRCS_TABLE_CONTRACT
            or not isinstance(version, str) or version.split(".")[0] != "1"):
        raise ValueError(f"{table_path} is not an {NRCS_TABLE_CONTRACT} 1.x table.")
    if document.get("step_hours") != 0.1:
        raise ValueError(f"{table_path}: the NRCS tables are tabulated at 0.1 h (NEH 630.0403).")
    source = document.get("source")
    if not isinstance(source, dict) or not all(isinstance(source.get(k), str) and source.get(k)
                                               for k in ("document", "table", "url", "sha256")):
        raise ValueError(f"{table_path}: the source must name the document, table, url and sha256.")
    types = document.get("types")
    if not isinstance(types, dict):
        raise ValueError(f"{table_path}: the table carries no types.")
    digest = hashlib.sha256(json.dumps(types, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()
    if digest != document.get("data_sha256"):
        raise ValueError(f"{table_path}: data sha256 {digest} disagrees with data_sha256 "
                         f"{document.get('data_sha256')!r}.")
    values = types.get(token)
    if not isinstance(values, list) or len(values) != 241:
        raise ValueError(f"{table_path}: type {token} needs 241 cumulative fractions (0 to 24 h at 0.1 h).")
    times = np.arange(241, dtype=np.float64) / 10.0
    return StandardCurve("nrcs", f"NRCS Type {token} 24-h", 24.0, times, values,
                         {**source, "data_sha256": digest, "type": token, "caveat": NRCS_CAVEAT})


# -- DDF-nested extension ------------------------------------------------------------------------------------------


def _ddf_depths(ddf: Any, aep: float | None) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Return the durations and depths of a depth-duration input.

    Parameters
    ----------
    ddf : PointDdfTable, mapping or pair of sequences
        A ``PointDdfTable`` (with ``aep``), a mapping of duration in hours to depth, or ``(durations, depths)``.
    aep : float or None
        The annual exceedance probability column of a ``PointDdfTable``.

    Returns
    -------
    tuple
        Ascending durations in hours, their positive depths, and a provenance record.

    Raises
    ------
    ValueError
        If the input is malformed, the AEP is not a published column, or the depths are not positive and
        nondecreasing.
    """
    record: dict[str, Any] = {}
    if hasattr(ddf, "durations_hours") and hasattr(ddf, "aeps") and hasattr(ddf, "mean"):
        if aep is None:
            raise ValueError("aep is required to read a depth-duration-frequency table.")
        matches = [i for i, value in enumerate(ddf.aeps) if abs(value - float(aep)) <= 1e-12 * float(aep)]
        if not matches:
            raise ValueError(f"aep {aep!r} is not a published column of the table ({tuple(ddf.aeps)}).")
        column = matches[0]
        durations = np.array(ddf.durations_hours, dtype=np.float64)
        depths = np.array([row[column] for row in ddf.mean], dtype=np.float64)
        record = {"ddf": "NOAA Atlas 14 point table", "fingerprint": getattr(ddf, "fingerprint", ""),
                  "aep": float(ddf.aeps[column]), "units": getattr(ddf, "units", "")}
    elif isinstance(ddf, Mapping):
        pairs = sorted((float(k), float(v)) for k, v in ddf.items())
        durations = np.array([p[0] for p in pairs], dtype=np.float64)
        depths = np.array([p[1] for p in pairs], dtype=np.float64)
        record = {"ddf": "supplied table"}
    else:
        try:
            first, second = ddf
        except (TypeError, ValueError) as error:
            raise ValueError("ddf must be a PointDdfTable, a mapping of duration to depth, or (durations, depths)."
                             ) from error
        durations = np.array(first, dtype=np.float64)
        depths = np.array(second, dtype=np.float64)
        record = {"ddf": "supplied table"}
    if durations.ndim != 1 or depths.shape != durations.shape or durations.size < 2:
        raise ValueError("The depth-duration input needs at least two durations with one depth each.")
    if not (np.all(np.isfinite(durations)) and np.all(np.isfinite(depths))) or np.any(np.diff(durations) <= 0.0):
        raise ValueError("The depth-duration durations must be finite and strictly increasing.")
    if np.any(depths <= 0.0) or np.any(np.diff(depths) < 0.0):
        raise ValueError("The depth-duration depths must be positive and nondecreasing with duration.")
    return durations, depths, record


def nest_with_ddf(core: StandardCurve, duration_hours: float, time_step_hours: float, ddf: Any, *,
                  aep: float | None = None, nonmonotone: str = "raise") -> StandardCurve:
    """Extend a core design storm to a longer duration by nesting it in depth-duration ratios.

    Let ``P(d)`` be the depth-duration curve (interpolated linearly in log depth against log duration through
    the supplied points, as the HEC-HMS frequency storm interpolates its depths), ``T`` the core's duration and
    ``d_k = T + k Δt`` for ``k = 1..n`` with ``d_n`` the storm duration. The flank increments are
    ``e_k = (P(d_k) - P(d_{k-1})) / P(T)``. Block ``e_1`` goes immediately after the core, ``e_2`` immediately
    before it, ``e_3`` after ``e_1`` and so on, so the window made of the core and its first ``k`` flank blocks is
    contiguous and holds ``P(d_k) / P(T)`` of the core depth: the depth of every nested duration follows the
    supplied ratios. The storm's cumulative fractions are the running sums divided by ``P(d_n) / P(T)``.

    Parameters
    ----------
    core : StandardCurve
        The core curve (the 24-hour NRCS curve, for example).
    duration_hours : float
        The storm duration; at least the core's, and a whole number of steps longer.
    time_step_hours : float
        The block length; it must divide the core duration.
    ddf : PointDdfTable, mapping or pair of sequences
        Depths by duration covering the core duration and the storm duration (no extrapolation).
    aep : float, optional
        The column of a ``PointDdfTable``.
    nonmonotone : {"raise", "sort"}, default "raise"
        What to do when an interpolated flank increment exceeds the one before it (the depth-duration curve is
        locally convex in log space): refuse, naming the duration, or place the increments in descending order
        and record that the nested windows then hold more than the supplied ratios.

    Returns
    -------
    StandardCurve
        The nested curve on the step grid, family ``"nrcs-ddf-nested"`` when the core is an NRCS curve and
        ``"ddf-nested"`` otherwise. Its source records the core's source, the ratios at every nested duration and
        the number of blocks before and after the core.

    Raises
    ------
    ValueError
        If the durations do not fit, the depth-duration input does not cover them, or an increment rises under
        ``nonmonotone="raise"``.

    Examples
    --------
    >>> core = StandardCurve("example", "uniform", 2.0, [0.0, 2.0], [0.0, 1.0])
    >>> nested = nest_with_ddf(core, 4.0, 1.0, {2.0: 10.0, 3.0: 12.0, 4.0: 13.0})
    >>> [round(x, 12) for x in nested.cumulative.tolist()]
    [0.0, 0.076923076923, 0.461538461538, 0.846153846154, 1.0]
    """
    from pynumerics.data import Linear  # noqa: PLC0415  (starts .NET on first use)

    if nonmonotone not in ("raise", "sort"):
        raise ValueError(f"nonmonotone must be 'raise' or 'sort'; got {nonmonotone!r}.")
    duration = float(duration_hours)
    step = float(time_step_hours)
    core_steps = _whole_steps(core.duration_hours, step, f"core {core.name!r}")
    if not math.isfinite(duration) or duration < core.duration_hours:
        raise ValueError(f"duration_hours ({duration_hours!r}) must be at least the core's {core.duration_hours} h.")
    if duration == core.duration_hours:
        return core
    flank_steps = _whole_steps(duration - core.duration_hours, step, f"extension of {core.name!r}")
    durations, depths, record = _ddf_depths(ddf, aep)
    if durations[0] > core.duration_hours or durations[-1] < duration:
        raise ValueError(f"The depth-duration input covers {durations[0]} to {durations[-1]} h; it must cover the "
                         f"core's {core.duration_hours} h and the storm's {duration} h.")
    nested = core.duration_hours + np.arange(flank_steps + 1, dtype=np.float64) * step
    nested[-1] = duration
    interpolator = Linear(durations, depths, x_transform="Logarithmic", y_transform="Logarithmic")
    values = np.asarray(interpolator.interpolate(nested), dtype=np.float64).copy()
    for i, d in enumerate(nested.tolist()):  # supplied durations are read exactly, not through logarithms
        hit = np.flatnonzero(durations == d)
        if hit.size:
            values[i] = depths[hit[0]]
    ratios = values / values[0]
    flanks = np.diff(ratios)
    if np.any(flanks < 0.0):
        raise ValueError("The depth-duration curve decreases between the core and the storm duration.")
    rises = np.flatnonzero(flanks[1:] > flanks[:-1] * (1.0 + 1e-12))
    sorted_flanks = False
    if rises.size:
        if nonmonotone == "raise":
            at = float(nested[rises[0] + 2])
            raise ValueError(f"The flank increment ending at {at:g} h exceeds the one before it: the depth-duration "
                             "curve is locally convex there in log-log interpolation, so the blocks cannot decrease "
                             'away from the core. Remedy: pass nonmonotone="sort", which places the increments in '
                             "descending order so that every nested window holds at least the supplied ratio (common "
                             "for real NOAA Atlas 14 depths beyond about 72 h).")
        flanks = np.sort(flanks)[::-1]
        sorted_flanks = True
    after = flanks[0::2]
    before = flanks[1::2]
    core_increments = core.increments(step)
    blocks = np.concatenate([before[::-1], core_increments, after])
    total = float(ratios[-1])
    cumulative = np.concatenate([[0.0], np.cumsum(blocks)]) / total
    cumulative[0] = 0.0
    cumulative[-1] = 1.0
    cumulative = np.maximum.accumulate(cumulative)
    times = np.arange(core_steps + flank_steps + 1, dtype=np.float64) * step
    times[-1] = duration
    family = "nrcs-ddf-nested" if core.family == "nrcs" else "ddf-nested"
    source = {"core": dict(core.source), "core_name": core.name, "core_duration_hours": core.duration_hours,
              **record, "ddf_durations_hours": durations.tolist(), "ddf_depths": depths.tolist(),
              "nested_durations_hours": nested.tolist(), "nested_ratios": ratios.tolist(),
              "blocks_before_core": int(before.size), "blocks_after_core": int(after.size),
              "core_start_hours": float(before.size * step), "sorted_flanks": sorted_flanks,
              "construction": "alternating blocks of the depth-duration increments placed after, then before, the "
                              "core (this library's nesting; alternating-block principle of Chow, Maidment and Mays "
                              "1988)"}
    if sorted_flanks:
        source["note"] = ("Flank increments were sorted in descending order; nested windows hold at least the "
                          "supplied ratios.")
    return StandardCurve(family, f"{core.name} nested to {duration:g} h", duration, times, cumulative, source)


# -- entry point ---------------------------------------------------------------------------------------------------


def standard_storm(family: str, duration_hours: float, time_step_hours: float, *, nrcs_type: str | None = None,
                   ddf: Any = None, aep: float | None = None, region: str | None = None,
                   area: str | int | None = None, quartile: int | str = "all", decile: int = 50,
                   nonmonotone: str = "raise", nrcs_table: Path | str | None = None, **fetch: Any) -> DesignStorm:
    """Build a standard design storm resampled to a time step.

    Parameters
    ----------
    family : {"atlas14", "nrcs"}
        ``"atlas14"`` for a NOAA Atlas 14 temporal distribution, ``"nrcs"`` for an NRCS 24-hour type.
    duration_hours : float
        The storm duration. Atlas 14: 6, 12, 24 or 96, and 48 or 72, which return the 96-hour curve. NRCS: 24, or
        longer with ``ddf`` for the nested extension.
    time_step_hours : float
        The output step; it must divide the duration (and, for NRCS, 24 hours).
    nrcs_type : {"I", "IA", "II", "III"}, optional
        The NRCS type (required for ``"nrcs"``).
    ddf : PointDdfTable, mapping or pair of sequences, optional
        Depths by duration for an NRCS storm longer than 24 hours.
    aep : float, optional
        The column of a ``PointDdfTable`` ``ddf``.
    region : str, optional
        The Atlas 14 region token (required for ``"atlas14"``).
    area : str or int, optional
        The Atlas 14 temporal-distribution area (required for ``"atlas14"``).
    quartile : {1, 2, 3, 4, "all"}, default "all"
        The Atlas 14 case.
    decile : int, default 50
        The Atlas 14 decile line in percent.
    nonmonotone : {"raise", "sort"}, default "raise"
        The nested extension's rule for a rising flank increment (see ``nest_with_ddf``).
    nrcs_table : str or Path, optional
        A pinned NRCS table file (see ``nrcs_type_curve``).
    **fetch
        Keyword arguments of ``fetch_temporal_distribution`` (``cache_dir``, ``transport``, ``offline``, ...).

    Returns
    -------
    DesignStorm
        The storm with its provenance and caveats.

    Raises
    ------
    ValueError
        If the family, duration or a family argument is not valid.
    DesignStormDataUnavailableError
        If an NRCS storm is requested and the NRCS table file does not exist.

    Examples
    --------
    >>> storm = standard_storm("nrcs", 24, 0.5, nrcs_type="II")
    >>> storm.increments.size, float(storm.cumulative[24])
    (48, 0.663)
    >>> storm = standard_storm("atlas14", 24, 1.0, region="orb", area="general", quartile=2)  # doctest: +SKIP
    >>> storm.increments.size  # doctest: +SKIP
    24
    """
    duration = float(duration_hours)
    warnings: list[str] = []
    provenance: dict[str, Any] = {"requested_duration_hours": duration}
    if family == "atlas14":
        if region is None or area is None:
            raise ValueError("An Atlas 14 storm needs region and area.")
        if duration in (48.0, 72.0):
            warnings.append(f"Atlas 14 publishes no {duration:g}-hour temporal distribution; the 96-hour curve is "
                            "used, and the recipe scales its peak critical-duration window.")
        curve = atlas14_temporal_curve(region, area, duration, quartile=quartile, decile=decile, **fetch)
        if curve.source.get("axis_corrections"):
            warnings.append("The published time axis carried a value off the uniform grid; it was read as the grid "
                            "value (see source.axis_corrections).")
        if curve.source.get("monotone_repairs"):
            warnings.append("The published curve exceeded 100 percent before its end or dropped by a rounding unit "
                            "at some times; those values were read as 100 percent or raised to the value before "
                            "them (see source.monotone_repairs).")
        provenance.update({"quartile": str(quartile), "decile": int(decile)})
    elif family == "nrcs":
        if fetch:
            raise ValueError(f"The NRCS family takes no fetch arguments; got {sorted(fetch)}.")
        if nrcs_type is None:
            raise ValueError("An NRCS storm needs nrcs_type ('I', 'IA', 'II' or 'III').")
        core = nrcs_type_curve(nrcs_type, path=nrcs_table)
        warnings.append(NRCS_CAVEAT)
        if duration < core.duration_hours:
            raise ValueError("The NRCS types are 24-hour distributions; a shorter storm is not offered (the recipe "
                             "scales the peak critical-duration window of the 24-hour storm).")
        if duration > core.duration_hours:
            if ddf is None:
                raise ValueError("An NRCS storm longer than 24 hours needs ddf, the depth-duration ratios of the "
                                 "nested extension.")
            curve = nest_with_ddf(core, duration, time_step_hours, ddf, aep=aep, nonmonotone=nonmonotone)
        else:
            curve = core
    else:
        raise ValueError(f"family must be 'atlas14' or 'nrcs'; got {family!r}.")
    return DesignStorm.from_curve(curve, time_step_hours, provenance, warnings)
