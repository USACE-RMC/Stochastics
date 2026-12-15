"""Build a frequency curve from NOAA Atlas 14 over a watershed boundary.

The wrapper fetches the point tables at the 0.05° cells of the boundary, averages them
with the coverage × cos(latitude) weights, fits a GEV to the critical-duration row by
the method of percentiles, solves the effective record length against the published
90% interval at the anchor AEP (never below 50 years: the Atlas 14 rule; the Atlas 14
width-matching solve, not an equivalent record length of a storm catalog), and
estimates the curve model (``FrequencyCurve``) with the same sampler. The model stays
method-agnostic: the floor, the overlay data and the provenance live here. Every step
runs on the package's pure kernels (``fit``, ``record_length``, ``curve``, ``sampler``,
``arf_table``).
"""
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np
from pynumerics.statistics import percentile

from stochastics.frequency._equal_area import equal_area_m2
from stochastics.frequency._provenance import implementation_section
from stochastics.frequency.areal import ArealDdfTable, SamplingCells, areal_average, read_crs84_rings, sampling_cells
from stochastics.frequency.arf_table import estimate_factor
from stochastics.frequency.atlas14 import PointDdfTable, fetch_point_table, is_cached
from stochastics.frequency.curve import EstimationCancelled, FrequencyCurve
from stochastics.frequency.curves import fit_gev, solve_equivalent_record_length
from stochastics.frequency.curves_model import RECORD_CONTRACT, RECORD_VERSION, Atlas14Curve
from stochastics.frequency.enums import (DepthBasis, FrequencyUncertaintyMethod, FrequencyVariable, ParameterDrawDesign,
                                        UnitSystem)
from stochastics.frequency.huc2 import Huc2Detection, detect_huc2, region_for_code
from stochastics.frequency.sampler import ParameterSampler
from stochastics.frequency.views import ensemble_quantiles, gev_quantiles
from pynumerics.distributions import GeneralizedExtremeValue

__all__ = ["STAGES", "MINIMUM_RECORD_LENGTH", "Atlas14Cancelled", "RecordLengthBelowFloor",
           "atlas14_curve", "rerun_with_record_length", "fit_sibling_duration"]

STAGES = ("extracting_grids", "averaging", "fitting", "estimating_erl", "simulating_cis",
          "expected_curve", "writing_results")
"""The progress stages, in order; the service's ``detail_stage`` values."""

MINIMUM_RECORD_LENGTH = 50.0
"""The Atlas 14 floor on the effective record length, in years."""

_MAXIMUM_RECORD_LENGTH = 5000.0
_MODEL_MAXIMUM_RECORD_LENGTH = 10000.0
_ATLAS14_DURATIONS_HOURS = (5.0 / 60.0, 10.0 / 60.0, 0.25, 0.5, 1.0, 2.0, 3.0, 6.0, 12.0, 24.0, 48.0, 72.0, 96.0,
                            168.0, 240.0, 480.0, 720.0, 1080.0, 1440.0)
_ATLAS14_AEPS = (0.5, 0.2, 0.1, 0.04, 0.02, 0.01, 0.005, 0.002, 0.001)
_WIDTH_CURVE_POINTS = 40
_ARF_HOURS = (6.0, 12.0, 24.0, 48.0, 72.0, 96.0)
_SQUARE_METRES_PER_SQUARE_MILE = 2589988.110336
_ATLAS14_UNITS = {"us": "english", "si": "metric"}
_FINDING_ORDER = ("record_length_clamped", "record_length_solve", "kappa_at_bound", "huc2_straddle",
                  "arf_region_unavailable", "areal_reduction_hold")
_CLAMP_REMEDIATION = {
    "minimum": ("50 years is the Atlas 14 floor, so at the anchor the fitted 90% interval stays narrower than "
                "Atlas 14's; review the fit before an analysis uses the curve."),
    "maximum": ("Even at 5,000 years the fitted 90% interval at the anchor stays wider than Atlas 14's; "
                "review the fit before an analysis uses the curve."),
}


class Atlas14Cancelled(Exception):
    """The caller cancelled the extraction or the estimate; fetched cells stay cached."""


class RecordLengthBelowFloor(ValueError):
    """A specified effective record length is below the Atlas 14 floor of 50 years.

    Attributes
    ----------
    code : str
        ``"record_length_below_floor"``, the service's field error code.
    """

    code = "record_length_below_floor"


def atlas14_curve(boundary: Path | str | Sequence[tuple[np.ndarray, np.ndarray]], *, duration_hours: float,
                  unit_system: str = "us", record_length: float | None = None, anchor_aep: float = 0.001,
                  realizations: int = 10000, seed: int = 12345, confidence_interval_width: float = 0.9,
                  probability_ordinates: Sequence[float] | None = None, huc2: str | None = None,
                  cache_dir: Path | str | None = None, offline: bool = False,
                  transport: Callable[[str], bytes] | None = None,
                  progress: Callable[[str, int | None, int | None], None] | None = None,
                  cancel: Callable[[], bool] | None = None,
                  on_fit: Callable[[dict], None] | None = None, name: str = "",
                  boundary_artifact: str = "boundary.geojson", method: str | None = None,
                  estimation_method: str | None = None, draw_design: str | None = None) -> Atlas14Curve:
    """Build and estimate an Atlas 14 frequency curve over a boundary.

    Parameters
    ----------
    boundary : path or sequence of (x, y) arrays
        The qualified boundary: a CRS84 GeoJSON (first feature), or rings in degrees
        oriented as ``read_crs84_rings`` orients them.
    duration_hours : float
        The critical duration; one of Atlas 14's 19 durations.
    unit_system : str, default "us"
        ``"us"`` (inches) or ``"si"`` (millimetres).
    record_length : float, optional
        A specified effective record length within [50, 10,000] years; solved when omitted.
    anchor_aep : float, default 0.001
        The AEP whose published 90% width the record length matches; one of Atlas 14's nine.
    realizations : int, default 10000
        Parameter sets in the estimate and in each width evaluation of the solve, within
        [100, 1,000,000].
    seed : int, default 12345
        The positive seed shared by the solve and the estimate.
    confidence_interval_width : float, default 0.9
        The interval the curve summarizes, strictly inside (0, 1).
    probability_ordinates : sequence of float, optional
        Strictly decreasing AEPs within [1E-9, 0.999]; the 39-node ladder when omitted.
    huc2 : str, optional
        A user override of the detected region code, ``"01"`` to ``"18"``.
    cache_dir : str or Path, optional
        The Atlas 14 cache directory; the default cache root when omitted.
    offline : bool, default False
        Read cached cells only; an uncached cell raises ``OSError``.
    transport : callable, optional
        ``transport(url) -> bytes`` in place of the HTTPS fetcher (recorded replays).
    progress : callable, optional
        ``progress(stage, completed, total)``; counts are None where no count exists.
    cancel : callable, optional
        Polled between cells and between estimate blocks; returning True cancels.
    on_fit : callable, optional
        Called with the ``fit_gev`` dictionary before any sampling; raising from it
        stops the build.
    name : str, default ""
        The curve's display name.
    boundary_artifact : str, default "boundary.geojson"
        How the record names the boundary file.
    method : str, optional
        The knowledge-uncertainty method (``FrequencyUncertaintyMethod``): ``"LinkedAsymptoticNormal"`` (the curve
        model's default), ``"AsymptoticNormal"`` or ``"Bootstrap"``, the parametric bootstrap that refits the GEV to
        ``round(record_length)`` values drawn from it (RRFT's Table 9 method). A bootstrap needs ``record_length``:
        the record-length solve uses the asymptotic sampler.
    estimation_method : str, optional
        The bootstrap's refit (``"MethodOfMoments"``, the default; ``"MaximumLikelihood"``,
        ``"MethodOfLinearMoments"``). Only with ``method="Bootstrap"``; recorded in the ``estimate`` section then.
    draw_design : str, optional
        The asymptotic methods' draws (``ParameterDrawDesign``): ``"LatinHypercube"`` (the default) or
        ``"SimpleRandom"``. Refused with ``method="Bootstrap"``.

    Returns
    -------
    Atlas14Curve
        The estimated point curve, its record, the table, the sampled cells and the boundary rings. Without
        ``method``, ``estimation_method`` and ``draw_design`` the curve and its record are those of the model
        defaults, byte for byte.

    Raises
    ------
    Atlas14CoverageError
        A cell lies outside every Atlas 14 project area.
    Atlas14CacheError
        A cached cell is unusable; its folder must be deleted.
    Atlas14UnavailableError
        A cell's transfer failed (an ``OSError`` naming the cell, the attempts and the last HTTP status).
    Atlas14OfflineMissError
        Offline, a cell is not cached (an ``OSError`` naming the cell).
    OSError
        A cache lock or cache write failed.
    RecordLengthBelowFloor
        ``record_length`` is below 50 years.
    Atlas14Cancelled
        ``cancel`` returned True.
    RuntimeError
        From the record-length solve or the estimate, when the GEV's asymptotic covariance cannot be
        formed for the fitted shape or every sampled parameter set is invalid.
    ValueError
        Checked before the first fetch: the duration is not one of Atlas 14's 19, the anchor
        is not one of its nine AEPs, ``unit_system`` is neither ``"us"`` nor ``"si"``,
        ``huc2`` is not a region code, the record length exceeds 10,000 years, the
        realizations, seed, interval width or ordinates fall outside the curve model's domain, or the
        estimation settings are unknown or inconsistent (a bootstrap without ``record_length``, an
        ``estimation_method`` without the bootstrap).

    Examples
    --------
    >>> curve = atlas14_curve("watershed-boundary.geojson", duration_hours=72.0)  # doctest: +SKIP
    >>> curve.record["erl"]["mode"]  # doctest: +SKIP
    'solved'
    """
    if unit_system not in _ATLAS14_UNITS:
        raise ValueError(f"unit_system must be 'us' or 'si', not {unit_system!r}")
    if not any(_same_hours(hours, duration_hours) for hours in _ATLAS14_DURATIONS_HOURS):
        raise ValueError(f"{duration_hours:g} hours is not one of Atlas 14's durations: "
                         + ", ".join(f"{hours:g}" for hours in _ATLAS14_DURATIONS_HOURS))
    if huc2 is not None:
        region_for_code(huc2)
    estimation = _estimation(method, estimation_method, draw_design, record_length)
    _check_arguments(unit_system, record_length, anchor_aep, realizations, seed, confidence_interval_width,
                     probability_ordinates, estimation)
    report = progress or _silent
    stop = cancel or _never
    rings = (read_crs84_rings(boundary) if isinstance(boundary, (str, Path))
             else [(np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64)) for x, y in boundary])
    units = _ATLAS14_UNITS[unit_system]
    plan = sampling_cells(rings)
    points: list[PointDdfTable] = []
    sources: list[str] = []

    def fetch(latitude: float, longitude: float) -> PointDdfTable:
        if stop():
            raise Atlas14Cancelled("Atlas 14 extraction cancelled.")
        cached = is_cached(latitude, longitude, units=units, cache_dir=cache_dir)
        point = fetch_point_table(latitude, longitude, units=units, cache_dir=cache_dir, offline=offline,
                                  transport=transport)
        points.append(point)
        sources.append("cache" if cached else "downloaded")
        return point

    table = areal_average(rings, fetch, progress=lambda completed, total: report("extracting_grids", completed, total))
    report("averaging", None, None)
    cells = _cells(table, plan, points, sources, duration_hours)
    detected = detect_huc2(rings)
    chosen = region_for_code(huc2) if huc2 else detected
    base = {
        "contract": RECORD_CONTRACT, "version": RECORD_VERSION,
        "boundary": _boundary_section(rings, boundary_artifact),
        "huc2": _huc2_section(detected, chosen, huc2 is not None),
        "dataset": _dataset_section(table, unit_system),
        "cells": {"count": len(table.weights), "size_degrees": table.cell_size_degrees,
                  "weight_fingerprint": table.weight_fingerprint,
                  "cached_at_start": sources.count("cache"), "downloaded": sources.count("downloaded")},
    }
    return _build_from_table(table, cells, rings, base, duration_hours=duration_hours, unit_system=unit_system,
                             record_length=record_length, anchor_aep=anchor_aep, realizations=realizations,
                             seed=seed, confidence_interval_width=confidence_interval_width,
                             probability_ordinates=probability_ordinates, name=name, report=report, stop=stop,
                             on_fit=on_fit, estimation=estimation)


def rerun_with_record_length(curve: Atlas14Curve, years: float, *,
                             progress: Callable[[str, int | None, int | None], None] | None = None,
                             cancel: Callable[[], bool] | None = None) -> Atlas14Curve:
    """Re-estimate only the uncertainty of a curve at a specified effective record length.

    Parameters
    ----------
    curve : Atlas14Curve
        The curve to rerun; it is not changed.
    years : float
        The specified effective record length, at least 50 years.
    progress : callable, optional
        As for ``atlas14_curve``; only ``simulating_cis`` and ``expected_curve`` are reported.
    cancel : callable, optional
        As for ``atlas14_curve``.

    Returns
    -------
    Atlas14Curve
        A new curve sharing the table, cells and boundary, with the record's ``erl`` specified.

    Raises
    ------
    RecordLengthBelowFloor
        ``years`` is below 50.
    ValueError
        ``years`` exceeds 10,000.
    Atlas14Cancelled
        ``cancel`` returned True.
    RuntimeError
        From the estimate, when every sampled parameter set is invalid at ``years``.

    Examples
    --------
    >>> rerun = rerun_with_record_length(curve, 80.0)  # doctest: +SKIP
    """
    _check_record_length(years)
    report = progress or _silent
    stop = cancel or _never
    model = curve.curve.clone()
    model.effective_record_length = float(years)
    _run_estimate(model, int(model.realizations), report, stop)
    previous = curve.record["erl"]
    erl = {"mode": "specified", "years": float(years), "previous_years": previous["years"],
           "anchor_aep": previous["anchor_aep"], "width_curve": previous["width_curve"],
           **_achieved(model, curve.record["ddf_row"], previous["anchor_aep"])}
    record = copy.deepcopy(curve.record)
    record.update(erl=erl, derived_from={"record_sha256": _sha256_json(curve.record),
                                         "duration_hours": curve.record["ddf_row"]["duration_hours"]})
    record["estimate"] = _estimate_section(model, None if record["estimate"]["probability_ordinates"] == "standard"
                                           else record["estimate"]["probability_ordinates"])
    record["cells"].update(downloaded=0, cached_at_start=None)
    record["findings"] = [f for f in record["findings"]
                          if f["code"] not in ("record_length_clamped", "record_length_solve")]
    return Atlas14Curve(model, record, curve.table, curve.cells, curve.boundary)


def fit_sibling_duration(curve: Atlas14Curve, duration_hours: float, *, name: str = "",
                         record_length: float | None = None, anchor_aep: float = 0.001, realizations: int = 10000,
                         seed: int = 12345, confidence_interval_width: float = 0.9,
                         probability_ordinates: Sequence[float] | None = None,
                         progress: Callable[[str, int | None, int | None], None] | None = None,
                         cancel: Callable[[], bool] | None = None,
                         on_fit: Callable[[dict], None] | None = None) -> Atlas14Curve:
    """Fit another duration of an extraction's table, without fetching anything.

    Parameters
    ----------
    curve : Atlas14Curve
        The extraction to reuse; it is not changed.
    duration_hours : float
        Another of the table's durations.
    name : str, default ""
        The sibling's display name.
    record_length : float, optional
        A specified effective record length of at least 50 years; solved when omitted.
    anchor_aep : float, default 0.001
        The AEP whose published 90% width the record length matches.
    realizations : int, default 10000
        Parameter sets in the estimate.
    seed : int, default 12345
        The positive seed shared by the solve and the estimate.
    confidence_interval_width : float, default 0.9
        The interval the curve summarizes, strictly inside (0, 1).
    probability_ordinates : sequence of float, optional
        Strictly decreasing AEPs within [1E-9, 0.999]; the 39-node ladder when omitted.
    progress : callable, optional
        As for ``atlas14_curve``; the stages run from ``fitting`` to ``expected_curve``.
    cancel : callable, optional
        As for ``atlas14_curve``.
    on_fit : callable, optional
        As for ``atlas14_curve``.

    Returns
    -------
    Atlas14Curve
        A new curve sharing the table, the boundary and the HUC-2 choice, whose record's
        ``derived_from`` names the source record.

    Raises
    ------
    ValueError
        Checked before the fit: the duration is the source curve's own or is not one of the
        table's, the anchor is not one of Atlas 14's nine AEPs, the record length exceeds
        10,000 years, or the realizations, seed, interval width or ordinates fall outside the
        curve model's domain.
    RecordLengthBelowFloor
        ``record_length`` is below 50 years.
    Atlas14Cancelled
        ``cancel`` returned True.
    RuntimeError
        From the record-length solve or the estimate, when the GEV's asymptotic covariance cannot be
        formed for the fitted shape or every sampled parameter set is invalid.

    Examples
    --------
    >>> sibling = fit_sibling_duration(curve, 48.0, name="Blakely 48-h Atlas 14")  # doctest: +SKIP
    """
    source_hours = float(curve.record["ddf_row"]["duration_hours"])
    if abs(float(duration_hours) - source_hours) <= 1e-9 * max(1.0, source_hours):
        raise ValueError("Choose another duration of the table for a sibling.")
    row = _duration_index(curve.table, duration_hours)
    unit_system = "us" if curve.record["dataset"]["units"] == "in" else "si"
    source = curve.record["estimate"]
    estimation = (source["method"], source["draw_design"], source.get("estimation_method"))
    if estimation[0] == FrequencyUncertaintyMethod.BOOTSTRAP.value and record_length is None:
        raise ValueError("A sibling of a bootstrap curve needs record_length: the record-length solve uses the "
                         "asymptotic sampler.")
    _check_arguments(unit_system, record_length, anchor_aep, realizations, seed, confidence_interval_width,
                     probability_ordinates, estimation)
    base = {key: copy.deepcopy(curve.record[key])
            for key in ("contract", "version", "boundary", "huc2", "dataset", "cells")}
    base["cells"].update(downloaded=0, cached_at_start=None)
    base["derived_from"] = {"record_sha256": _sha256_json(curve.record), "duration_hours": source_hours}
    cells = [dict(cell, depth_1pct=cell["depth_1pct_by_duration"][row], source="reused") for cell in curve.cells]
    return _build_from_table(curve.table, cells, curve.boundary, base, duration_hours=duration_hours,
                             unit_system=unit_system, record_length=record_length, anchor_aep=anchor_aep,
                             realizations=realizations, seed=seed, confidence_interval_width=confidence_interval_width,
                             probability_ordinates=probability_ordinates, name=name, report=progress or _silent,
                             stop=cancel or _never, on_fit=on_fit, estimation=estimation)


def _build_from_table(table: ArealDdfTable, cells: list[dict[str, Any]], rings: list | None,
                      base: dict[str, Any], *, duration_hours: float, unit_system: str,
                      record_length: float | None, anchor_aep: float, realizations: int, seed: int,
                      confidence_interval_width: float, probability_ordinates: Sequence[float] | None,
                      name: str, report: Callable[[str, int | None, int | None], None],
                      stop: Callable[[], bool], on_fit: Callable[[dict], None] | None,
                      estimation: tuple[str, str, str | None] | None = None) -> Atlas14Curve:
    """Fit, solve or take the record length, estimate, and assemble the record.

    Parameters
    ----------
    table : ArealDdfTable
        The basin-average table at all durations.
    cells : list of dict
        The sampled cells, as ``_cells`` builds them.
    rings : list or None
        The CRS84 boundary rings, kept on the curve for the map.
    base : dict
        The record sections that do not depend on the duration: contract, version,
        boundary, huc2, dataset and cells, plus ``derived_from`` for a sibling.
    duration_hours : float
        The duration to fit.
    unit_system : str
        ``"us"`` or ``"si"``.
    record_length : float or None
        A specified record length, or None to solve it.
    anchor_aep : float
        The AEP whose published width the solve matches.
    realizations : int
        Parameter sets in the estimate.
    seed : int
        The positive seed.
    confidence_interval_width : float
        The interval the curve summarizes.
    probability_ordinates : sequence of float or None
        The curve's ordinates, or None for the ladder.
    name : str
        The curve's display name.
    report : callable
        The progress callback.
    stop : callable
        The cancellation poll.
    on_fit : callable or None
        The fit callback.

    Returns
    -------
    Atlas14Curve
        The estimated curve with its full record.

    Raises
    ------
    Atlas14Cancelled
        ``stop`` returned True.
    """
    report("fitting", None, None)
    row = _row(table, duration_hours)
    fit = fit_gev(row["aeps"], row["mean"], units=table.units)
    if on_fit is not None:
        on_fit(fit)
    if stop():
        raise Atlas14Cancelled("Atlas 14 estimate cancelled.")
    report("estimating_erl", None, None)
    method, design, refit = estimation or (*_model_defaults(), None)
    if record_length is None:
        solved = solve_equivalent_record_length(fit, row["aeps"], row["lower"], row["upper"], anchor_aep=anchor_aep,
                                                realizations=realizations, seed=seed,
                                                minimum_record_length=MINIMUM_RECORD_LENGTH,
                                                maximum_record_length=_MAXIMUM_RECORD_LENGTH,
                                                method=method, draw_design=design)
        erl = _erl_section(solved, anchor_aep)
    else:
        erl = {"mode": "specified", "years": float(record_length), "anchor_aep": float(anchor_aep)}
    model = _new_curve(fit, duration_hours, unit_system, erl["years"], realizations, seed,
                        confidence_interval_width, probability_ordinates, method, design, name, refit)
    _run_estimate(model, realizations, report, stop)
    if erl["mode"] == "specified":
        erl.update(_achieved(model, row, anchor_aep))
    erl["width_curve"] = _width_curve(model, anchor_aep)
    area = base["boundary"]["area_mi2" if unit_system == "us" else "area_km2"]
    record = copy.deepcopy(base)
    record.update(name=name, estimate=_estimate_section(model, probability_ordinates), ddf_row=row,
                  fit=_fit_section(fit), erl=erl,
                  areal_reduction=_areal_reduction(record["huc2"]["region"], area, unit_system, duration_hours),
                  engine=_engine_section())
    record["findings"] = _findings(erl, fit, record["huc2"], record["areal_reduction"])
    return Atlas14Curve(model, record, table, cells, rings)


def _silent(stage: str, completed: int | None, total: int | None) -> None:
    """Ignore a progress report."""


def _never() -> bool:
    """Never cancel."""
    return False


def _check_record_length(years: float | None) -> None:
    """Refuse a specified record length outside [50, 10,000] years.

    Parameters
    ----------
    years : float or None
        The specified record length, or None when it is solved.

    Raises
    ------
    RecordLengthBelowFloor
        Below the Atlas 14 floor of 50 years (NaN included).
    ValueError
        Above the model's 10,000-year limit (infinity included).
    """
    if years is None:
        return
    if not years >= MINIMUM_RECORD_LENGTH:
        raise RecordLengthBelowFloor("Atlas 14 curves need an effective record length of at least 50 years, "
                                     f"not {years:g}.")
    if not years <= _MODEL_MAXIMUM_RECORD_LENGTH:
        raise ValueError(f"The effective record length must be at most 10,000 years, not {years:g}.")


def _same_hours(hours: float, duration_hours: float) -> bool:
    """Return whether a duration equals a tabulated one within 1e-9 relative (as the table lookup reads it)."""
    return abs(hours - float(duration_hours)) <= 1e-9 * max(1.0, hours)


def _check_arguments(unit_system: str, record_length: float | None, anchor_aep: float, realizations: int,
                     seed: int, width: float, ordinates: Sequence[float] | None,
                     estimation: tuple[str, str, str | None] | None = None) -> None:
    """Refuse the sampler arguments before anything is fetched or fitted.

    The record length and the anchor are checked here; the realizations, seed, interval
    width and ordinates are checked by configuring a throwaway curve on a unit GEV and
    reading its ``validate()`` errors, so the rules stay the curve model's.

    Parameters
    ----------
    unit_system : str
        ``"us"`` or ``"si"``.
    record_length : float or None
        A specified record length, or None to solve it.
    anchor_aep : float
        The anchor AEP; one of Atlas 14's nine AEPs.
    realizations : int
        Parameter sets in the estimate.
    seed : int
        The seed.
    width : float
        The confidence interval width.
    ordinates : sequence of float or None
        The probability ordinates, or None for the ladder.

    Raises
    ------
    RecordLengthBelowFloor
        The record length is below 50 years.
    ValueError
        Any other argument is outside its domain; the message carries every model error.
    """
    _check_record_length(record_length)
    if not any(abs(aep - float(anchor_aep)) <= 1e-9 * aep for aep in _ATLAS14_AEPS):
        raise ValueError(f"anchor_aep {anchor_aep:g} is not one of Atlas 14's AEPs: "
                         + ", ".join(f"{aep:g}" for aep in _ATLAS14_AEPS))
    method, design, refit = estimation or (*_model_defaults(), None)
    years = MINIMUM_RECORD_LENGTH if record_length is None else record_length
    probe = _new_curve({"xi": 0.0, "alpha": 1.0, "kappa": 0.0}, 24.0, unit_system, years, int(realizations),
                       int(seed), float(width), ordinates, method, design, "", refit)
    _, messages = probe.validate()
    errors = [str(m) for m in messages if str(m).startswith("Error:") and not str(m).endswith("call Estimate().")]
    if errors:
        raise ValueError(" ".join(errors))


def _duration_index(table: ArealDdfTable, duration_hours: float) -> int:
    """Return the table row of a duration, naming the available durations when it is missing."""
    durations = [float(d) for d in table.durations_hours]
    for index, hours in enumerate(durations):
        if abs(hours - float(duration_hours)) <= 1e-9 * max(1.0, hours):
            return index
    raise ValueError(f"{duration_hours:g} hours is not one of the table's durations: "
                     + ", ".join(f"{hours:g}" for hours in durations))


def _index_of(values: Sequence[float], target: float) -> int:
    """Return the index of the value equal to a target within 1e-9 relative."""
    for index, value in enumerate(values):
        if abs(float(value) - target) <= abs(target) * 1e-9:
            return index
    raise ValueError(f"{target!r} is not among {list(values)!r}")


def _row(table: ArealDdfTable, duration_hours: float) -> dict[str, Any]:
    """Select one duration's row: its AEPs, mean and published bounds."""
    index = _duration_index(table, duration_hours)
    return {"duration_hours": float(table.durations_hours[index]), "aeps": [float(a) for a in table.aeps],
            "mean": [float(v) for v in table.mean[index]], "lower": [float(v) for v in table.lower[index]],
            "upper": [float(v) for v in table.upper[index]]}


def _cells(table: ArealDdfTable, plan: SamplingCells, points: Sequence[PointDdfTable], sources: Sequence[str],
           duration_hours: float) -> list[dict[str, Any]]:
    """Describe each sampled cell for the map, in the table's cell order.

    Parameters
    ----------
    table : ArealDdfTable
        The averaged table; its cell order is the fetch order.
    plan : SamplingCells
        The cell plan, for the display coverage.
    points : sequence of PointDdfTable
        Each cell's point table, in fetch order.
    sources : sequence of str
        ``"downloaded"`` or ``"cache"`` per cell.
    duration_hours : float
        The fitted duration.

    Returns
    -------
    list of dict
        ``latitude``, ``longitude``, ``weight``, ``coverage``, ``depth_1pct`` (the fitted
        duration's mean at AEP 0.01), ``depth_1pct_by_duration`` (every duration's mean at
        AEP 0.01, in table order) and ``source``.

    Raises
    ------
    RuntimeError
        When the plan and the table disagree on the weights.
    """
    if plan.weight_fingerprint != table.weight_fingerprint:
        raise RuntimeError("the cell plan and the averaged table disagree on the weights")
    row = _duration_index(table, duration_hours)
    one_percent = _index_of(table.aeps, 0.01)
    cells = []
    for latitude, longitude, weight, coverage, point, source in zip(
            table.cell_latitudes, table.cell_longitudes, table.weights, plan.coverage, points, sources):
        by_duration = [float(values[one_percent]) for values in point.mean]
        cells.append({"latitude": float(latitude), "longitude": float(longitude), "weight": float(weight),
                      "coverage": float(coverage), "depth_1pct": by_duration[row],
                      "depth_1pct_by_duration": by_duration, "source": source})
    return cells


_REFITS = ("MethodOfMoments", "MaximumLikelihood", "MethodOfLinearMoments")
"""The bootstrap refits ``atlas14_curve`` takes (RMC.Numerics ``ParameterEstimationMethod``)."""


def _estimation(method: str | None, estimation_method: str | None, draw_design: str | None,
                record_length: float | None) -> tuple[str, str, str | None] | None:
    """Check the estimation settings; return ``(method, draw_design, refit)``, or None for the model defaults."""
    if method is None and estimation_method is None and draw_design is None:
        return None
    default_method, default_design = _model_defaults()
    try:
        chosen = FrequencyUncertaintyMethod(method if method is not None else default_method).value
    except ValueError:
        raise ValueError(f"method must be one of {[m.value for m in FrequencyUncertaintyMethod]}; got {method!r}.") from None
    try:
        design = ParameterDrawDesign(draw_design if draw_design is not None else default_design).value
    except ValueError:
        raise ValueError(f"draw_design must be one of {[d.value for d in ParameterDrawDesign]}; "
                         f"got {draw_design!r}.") from None
    bootstrap = chosen == FrequencyUncertaintyMethod.BOOTSTRAP.value
    if draw_design is not None and bootstrap:
        raise ValueError("draw_design sets the asymptotic methods' draws; method='Bootstrap' resamples the parent and "
                         "takes no draw_design.")
    if estimation_method is not None and not bootstrap:
        raise ValueError("estimation_method sets the refit of method='Bootstrap'; the asymptotic methods use the "
                         "maximum-likelihood covariance.")
    if estimation_method is not None and estimation_method not in _REFITS:
        raise ValueError(f"estimation_method must be one of {list(_REFITS)}; got {estimation_method!r}.")
    if bootstrap and record_length is None:
        raise ValueError("method='Bootstrap' needs record_length: the record-length solve uses the asymptotic "
                         "sampler, so a bootstrap estimate takes a specified effective record length.")
    return chosen, design, (estimation_method or "MethodOfMoments") if bootstrap else None


def _model_defaults() -> tuple[str, str]:
    """Return the curve model's default method and draw design, by their member names."""
    defaults = FrequencyCurve()
    return defaults.method.value, defaults.draw_design.value


def _unit_system(unit_system: str) -> UnitSystem:
    """Map ``"us"``/``"si"`` to the curve model's unit system."""
    return UnitSystem.US_CUSTOMARY if unit_system == "us" else UnitSystem.METRIC


def _new_curve(fit: dict[str, Any], duration_hours: float, unit_system: str, years: float, realizations: int,
               seed: int, width: float, ordinates: Sequence[float] | None, method: str, design: str,
               name: str, refit: str | None = None) -> FrequencyCurve:
    """Configure an uncertain point-depth curve on the fitted GEV, ready to estimate."""
    curve = FrequencyCurve.from_distribution(
        GeneralizedExtremeValue(float(fit["xi"]), float(fit["alpha"]), float(fit["kappa"])),
        FrequencyVariable.PRECIPITATION_DEPTH, _unit_system(unit_system), float(duration_hours), DepthBasis.POINT)
    curve.is_uncertain = True
    curve.method = method
    curve.draw_design = design
    if refit is not None:
        curve.estimation_method = refit
    curve.effective_record_length = float(years)
    curve.realizations = int(realizations)
    curve.prng_seed = int(seed)
    curve.confidence_interval_width = float(width)
    if ordinates is not None:
        curve.probability_ordinates = [float(a) for a in ordinates]
    curve.name = name
    return curve


def _run_estimate(model: FrequencyCurve, realizations: int, report: Callable[[str, int | None, int | None], None],
                  stop: Callable[[], bool]) -> None:
    """Estimate the curve, relaying block progress and turning a cancel into the wrapper's exception.

    The estimate reports the end of each 500-set block and summarizes after its last report,
    so the expected-curve stage starts when the count reaches the realizations. ``stop`` is
    read after each block's report, and a cancel takes effect where the estimate next checks:
    at the following block or before the summary.

    Parameters
    ----------
    model : FrequencyCurve
        The configured curve.
    realizations : int
        Its realization count, for the progress totals.
    report : callable
        The progress callback.
    stop : callable
        The cancellation poll, read after each block.

    Raises
    ------
    Atlas14Cancelled
        ``stop`` returned True before the estimate finished.
    """
    cancelled = [False]

    def on_block(completed: int) -> None:
        report("simulating_cis", completed, realizations)
        if completed >= realizations:
            report("expected_curve", None, None)
        if stop():
            cancelled[0] = True

    try:
        model.estimate(progress=on_block, cancel=lambda: cancelled[0])
    except EstimationCancelled as error:
        raise Atlas14Cancelled("Atlas 14 estimate cancelled.") from error


def _erl_section(solved: dict[str, Any], anchor_aep: float) -> dict[str, Any]:
    """Record a solved record length with its widths, clamps, diagnostics and warnings."""
    return {"mode": "solved", "years": solved["record_length"], "anchor_aep": float(anchor_aep),
            "target_width": solved["target_width"], "achieved_width": solved["achieved_width"],
            "clamped_at_minimum": solved["clamped_at_minimum"], "clamped_at_maximum": solved["clamped_at_maximum"],
            "invalid_draw_count": solved["invalid_draw_count"], "solve_passes": solved["solve_passes"],
            "diagnostics": solved["diagnostics"], "warnings": list(solved["warnings"])}


def _achieved(model: FrequencyCurve, row: dict[str, Any], anchor_aep: float) -> dict[str, float]:
    """Return the published and the stored ensemble's 90% widths at the anchor.

    The 5–95% spread is computed directly, so it is the 90% width whatever the curve's own
    interval width: Atlas 14's interval is 90%, and only 90% widths compare.
    """
    index = _index_of(row["aeps"], anchor_aep)
    lower, upper = ensemble_quantiles(model, [row["aeps"][index]], (0.05, 0.95))[0]
    return {"target_width": row["upper"][index] - row["lower"][index], "achieved_width": float(upper - lower)}


def _width_curve(model: FrequencyCurve, anchor_aep: float) -> list[list[float]]:
    """Tabulate the anchor's 90% width against the record length, for the override preview.

    Forty record lengths, log-spaced over [50, 5000]. Each width is the 5–95% spread of the
    anchor quantile over the parameter sets ``FrequencyCurve.SampleParameterSets`` draws at that
    length (``sample_parameter_sets``; one ``ParameterSampler`` maps its draws to every length),
    with the estimate's method, design, count and seed: the estimate's own draws (common random
    numbers); a preview interpolates linearly in (ln n, ln width) between these exact values. Draws with a
    non-positive scale or a non-finite quantile are excluded, as the estimate excludes
    invalid sets. A bootstrap curve has no such curve and returns an empty list.

    Parameters
    ----------
    model : FrequencyCurve
        The estimated curve.
    anchor_aep : float
        The anchor AEP.

    Returns
    -------
    list of list of float
        ``[[n, width], …]`` in increasing n.
    """
    if model.method is FrequencyUncertaintyMethod.BOOTSTRAP:
        return []
    sampler = ParameterSampler(model.method, model.draw_design, model.parent_distribution, int(model.realizations),
                               int(model.prng_seed))
    points = []
    for years in np.geomspace(MINIMUM_RECORD_LENGTH, _MAXIMUM_RECORD_LENGTH, _WIDTH_CURVE_POINTS):
        draws = sampler.sets(float(years))
        quantiles = gev_quantiles(draws, anchor_aep)
        valid = (draws[:, 1] > 0.0) & np.isfinite(quantiles)
        lower, upper = percentile(quantiles[valid], [0.05, 0.95])
        points.append([float(years), float(upper - lower)])
    return points


def _sha256_json(value: Any) -> str:
    """Return the SHA-256 of a value's canonical JSON (sorted keys, no whitespace, no NaN)."""
    text = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _boundary_section(rings: Sequence[tuple[np.ndarray, np.ndarray]], artifact: str) -> dict[str, Any]:
    """Record the boundary's artifact name, digest, equal-area size and vertex count."""
    canonical = [[np.asarray(x, dtype=np.float64).tolist(), np.asarray(y, dtype=np.float64).tolist()]
                 for x, y in rings]
    area_m2 = equal_area_m2(rings)
    return {"artifact": artifact, "sha256": _sha256_json(canonical),
            "area_mi2": area_m2 / _SQUARE_METRES_PER_SQUARE_MILE, "area_km2": area_m2 / 1.0e6,
            "vertex_count": int(sum(len(x) for x, _ in rings)), "source_crs": "OGC:CRS84"}


def _huc2_section(detected: Huc2Detection, chosen: Huc2Detection, overridden: bool) -> dict[str, Any]:
    """Record the chosen region beside what detection found."""
    return {"code": chosen.code, "name": chosen.name, "region": chosen.region,
            "source": "user" if overridden else "detected", "detected_code": detected.code,
            "detected_share": detected.share, "warnings": list(detected.warnings)}


def _dataset_section(table: ArealDdfTable, unit_system: str) -> dict[str, str]:
    """Record the Atlas 14 vintage and the depth units."""
    return {"volume_version": table.dataset.get("volume_version", ""),
            "project_area": table.dataset.get("project_area", ""), "series": "Annual maximum",
            "units": "in" if unit_system == "us" else "mm"}


def _fit_section(fit: dict[str, Any]) -> dict[str, Any]:
    """Record the method-of-percentiles fit."""
    keys = ("xi", "alpha", "kappa", "rmse", "point_count", "kappa_at_bound", "minimum_aep", "maximum_aep")
    return {**{key: fit[key] for key in keys}, "method": "method of percentiles"}


def _estimate_section(model: FrequencyCurve, ordinates: Sequence[float] | None) -> dict[str, Any]:
    """Record the estimate's settings (the reference member names) and the estimation warnings."""
    section = {"method": model.method.value, "draw_design": model.draw_design.value,
               "realizations": int(model.realizations), "seed": int(model.prng_seed),
               "confidence_interval_width": float(model.confidence_interval_width),
               "probability_ordinates": "standard" if ordinates is None else [float(a) for a in ordinates],
               "warnings": [str(w) for w in model.estimation_warnings]}
    if model.method == FrequencyUncertaintyMethod.BOOTSTRAP:
        section["estimation_method"] = str(model.estimation_method)  # only then: other records keep their bytes
    return section


def _arf_family(hours: float) -> str:
    """Name the NUREG/CR-7271 duration family the factor is read from at a duration (the rule is recorded apart).

    The factor curve (``arf_table``) has nodes at 6, 12 and 24 hours (the 1-day table), 48 hours
    (2-day) and 72 and 96 hours (3-day); it interpolates between nodes and holds the end
    nodes beyond them. The words match the boundary report's and the prototype's
    ("NUREG/CR-7271 · 3-day · 100-yr").
    """
    if hours <= 24.0:
        return "1-day"
    if hours < 48.0:
        return "1-day to 2-day (interpolated)"
    if hours == 48.0:
        return "2-day"
    if hours < 72.0:
        return "2-day to 3-day (interpolated)"
    return "3-day" if hours == 72.0 else "holds 3-day"


def _areal_reduction(region: str | None, area: float, unit_system: str, duration_hours: float) -> dict[str, Any]:
    """Preview the areal-reduction factors an analysis would apply, at the fitted duration too.

    Parameters
    ----------
    region : str or None
        The ``Huc2Region`` table name (``"LowerMississippi"``), or None outside regions 01–18.
    area : float
        The boundary area, in mi² [US] or km² [SI].
    unit_system : str
        ``"us"`` or ``"si"``.
    duration_hours : float
        The fitted duration.

    Returns
    -------
    dict
        ``region``, ``table``, ``rule``, the six tabulated ``factors`` with their warnings,
        and ``fitted_hours``, ``fitted_factor``, ``fitted_family`` and ``fitted_warnings``
        read by ``arf_table.estimate_factor`` (``ArealReduction.EstimateFactor``) at the fitted
        duration (None outside the regions).
    """
    section: dict[str, Any] = {"region": region, "table": "NUREG/CR-7271", "rule": "100-year", "factors": [],
                               "fitted_hours": float(duration_hours), "fitted_factor": None,
                               "fitted_family": None, "fitted_warnings": []}
    if region is None:
        return section
    units = _unit_system(unit_system)
    for hours in _ARF_HOURS:
        factor, warnings = estimate_factor(float(area), hours, region, units)
        section["factors"].append({"hours": hours, "factor": float(factor), "warnings": [str(w) for w in warnings]})
    factor, warnings = estimate_factor(float(area), float(duration_hours), region, units)
    section.update(fitted_factor=float(factor), fitted_family=_arf_family(float(duration_hours)),
                   fitted_warnings=[str(w) for w in warnings])
    return section


def _engine_section() -> dict[str, str]:
    """Record the implementation's identity: the package version and the kernel sources' digests.

    The section keeps the keys contracts Section 19.2 defines for the reference and Numerics
    assemblies; this package records its version, the ``stochastics.frequency`` source digest and
    the loaded RMC.Numerics release and ``Numerics.dll`` digest.
    """
    return implementation_section()


def _strip_warning(text: str) -> str:
    """Drop the kernel's leading ``Warning:`` label."""
    return text[len("Warning: "):] if text.startswith("Warning: ") else text


def _finding(code: str, message: str, remediation: str) -> dict[str, str]:
    """Build one warning finding."""
    return {"kind": "Warning", "code": code, "message": message, "remediation": remediation}


def _findings(erl: dict[str, Any], fit: dict[str, Any], huc2: dict[str, Any],
              areal: dict[str, Any]) -> list[dict[str, str]]:
    """Turn the solve, fit, region and areal-reduction warnings into the record's findings.

    Parameters
    ----------
    erl : dict
        The record's ``erl`` section (a specified length carries no warnings).
    fit : dict
        The fit, for ``kappa_at_bound``.
    huc2 : dict
        The record's ``huc2`` section.
    areal : dict
        The record's ``areal_reduction`` section.

    Returns
    -------
    list of dict
        Warning findings ordered by code (``_FINDING_ORDER``), then by message.
    """
    findings = []
    for warning in erl.get("warnings", []):
        text = _strip_warning(warning)
        if text.endswith("the record length clamps at the minimum."):
            findings.append(_finding("record_length_clamped", text, _CLAMP_REMEDIATION["minimum"]))
        elif text.endswith("the record length clamps at the maximum."):
            findings.append(_finding("record_length_clamped", text, _CLAMP_REMEDIATION["maximum"]))
        else:
            findings.append(_finding("record_length_solve", text,
                                     "Review the record-length solve before an analysis uses the curve."))
    if fit["kappa_at_bound"]:
        findings.append(_finding("kappa_at_bound", "The fitted GEV shape is at its bound.",
                                 "Review the fit before an analysis uses the curve."))
    for warning in huc2["warnings"]:
        code = "huc2_straddle" if huc2["detected_code"] is not None else "arf_region_unavailable"
        if code == "arf_region_unavailable" and huc2.get("source") == "user":
            continue  # the user's region supplies the factor the warning says is missing
        findings.append(_finding(code, warning, "Confirm the HUC-2 region before an analysis applies its factor."))
    for warning in areal["fitted_warnings"]:
        findings.append(_finding("areal_reduction_hold", _strip_warning(warning),
                                 "Review the areal-reduction factor before an analysis applies it."))
    rank = {code: index for index, code in enumerate(_FINDING_ORDER)}
    return sorted(findings, key=lambda finding: (rank[finding["code"]], finding["message"]))
