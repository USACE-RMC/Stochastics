"""Peak-duration rainfall metrics and historic storm patterns, in pure Python.

Implementations of ``RainfallDurationMetrics`` and
the ``HistoricStormPatterns`` (with its
``HistoricStormSelection`` record).

``find_peak`` is the allocation-free peak-duration metric for incremental rainfall depths.
Rainfall intensity is constant within each source step, so a rolling integral is piecewise
linear in its start time and its maximum occurs when either endpoint meets a source-step
boundary; both endpoint families are evaluated in chronological order, with ties retained at
the earliest start, and integer durations keep the legacy rolling-sum arithmetic. The loop
follows a fixed operation order, so its depths and starts are reproducible bit for bit.

``rank_historic_storms`` ranks catalog storms by storm-total basin-average depth (the kernels'
eq. 1 at multiplier 1), each read at its deepest valid placement or at the watershed's own
location; ties order by catalog index and within a storm the earliest placement wins a depth
tie. ``extract_historic_patterns`` writes the selected storms' per-sub-basin hyetographs
(eq. 2 at multiplier 1) as plain ``HistoricStormPattern`` records, so the pattern carries the entry name, the storm date,
the regular interval of the storm step and one float64 series per sub-basin name.

References: Wright, D.B., Yu, G., England, J.F. (2020), Six decades of rainfall and flood
frequency analysis using stochastic storm transposition, Journal of Hydrology 585.
"""

from __future__ import annotations

import math
import operator
from collections.abc import Iterable, Sequence
from numbers import Integral
from dataclasses import dataclass
from datetime import datetime

import numpy as np

from stochastics._kernels import transposition as _compiled
from stochastics.transposition.kernels import ResponseKernels

__all__ = [
    "ALGORITHM_VERSION",
    "HISTORIC_PLACEMENTS",
    "SUPPORTED_INTERVALS",
    "HistoricStormPattern",
    "HistoricStormSelection",
    "extract_historic_patterns",
    "find_peak",
    "rank_historic_storms",
    "time_interval_of",
]

ALGORITHM_VERSION: str = "piecewise-constant-peak-v1"
"""``RainfallDurationMetrics.AlgorithmVersion``: the metric identity persisted duration calculations carry."""

HISTORIC_PLACEMENTS: tuple[str, ...] = ("maximum_depth", "native")
"""The placement rules of ``rank_historic_storms``; a token's index is the ``HistoricStormPlacement`` value."""

SUPPORTED_INTERVALS: tuple[tuple[float, str], ...] = (
    (1.0 / 60.0, "one_minute"),
    (5.0 / 60.0, "five_minute"),
    (0.25, "fifteen_minute"),
    (0.5, "thirty_minute"),
    (1.0, "one_hour"),
    (6.0, "six_hour"),
    (12.0, "twelve_hour"),
    (24.0, "one_day"),
)
"""The regular intervals a storm step can map to: ``(hours, token)``, the ``TimeInterval`` names."""


def find_peak(depths: Sequence[float], step_hours: float, duration_hours: float) -> tuple[float, float]:
    """Find the largest fully supported duration integral of a rainfall record and its earliest start.

    Parameters
    ----------
    depths : array_like
        Finite non-negative incremental depths, one per source step.
    step_hours : float
        The positive finite source-step duration in hours.
    duration_hours : float
        The positive finite critical duration, no longer than the record.

    Returns
    -------
    tuple of float
        ``(depth, start_hours)``: the peak depth in the input units and the start of its window
        in hours from the first step.

    Raises
    ------
    ValueError
        If the record is empty or holds a non-finite or negative depth, the step is not positive
        and finite, the duration is not positive and finite or exceeds the record, or the
        accumulated depth overflows.

    Examples
    --------
    >>> find_peak([0.0, 10.0, 8.0, 0.0], 1.0, 1.5)
    (14.0, 1.0)
    >>> find_peak([6.0, 4.0, 0.0, 5.0, 4.0], 1.0, 2.0)
    (10.0, 0.0)
    """
    values = np.asarray(depths, dtype=np.float64)
    if values.ndim != 1:
        raise ValueError(f"depths must be one-dimensional; got shape {values.shape}.")
    if values.size == 0:
        raise ValueError("depths: a rainfall record is required.")
    step = float(step_hours)
    if not math.isfinite(step) or step <= 0.0:
        raise ValueError(f"step_hours must be a positive finite value; got {step_hours!r}.")
    duration = float(duration_hours)
    if not math.isfinite(duration) or duration <= 0.0 or duration > values.size * step:
        raise ValueError(f"duration_hours must be positive, finite and covered by the record; got {duration_hours!r} "
                         f"for a record of {values.size} steps of {step} h.")
    if not bool(np.all(np.isfinite(values) & (values >= 0.0))):
        raise ValueError("depths must be finite and non-negative; missing data are not dry rainfall.")
    # The compiled loop is the literal three-branch rolling sum described above.
    best, start, status = _compiled.find_peak(np.ascontiguousarray(values), values.size, step, duration)
    if status == _compiled.PEAK_RATIO:
        raise ValueError("duration_hours: the duration ratio is not representable.")
    if status != _compiled.PEAK_OK:
        raise ValueError("The peak rainfall depth exceeds the numeric range.")
    return (float(best), float(start))


@dataclass(frozen=True)
class HistoricStormSelection:
    """One historic catalog storm chosen for a pattern: the storm, the placement it is read at, its depth there.

    Parameters
    ----------
    storm_index : int
        The storm's index in the catalog.
    placement_index : int
        A member of the storm's valid placement set (the flat index of the shifted anchor).
    basin_average_depth : float
        The storm-total basin-average depth at the placement, in the catalog's depth unit.
    """

    storm_index: int
    placement_index: int
    basin_average_depth: float


@dataclass(frozen=True)
class HistoricStormPattern:
    """One extracted historic storm: its name, start, interval and per-sub-basin series.

    Parameters
    ----------
    name : str
        The entry name, ``"Catalog storm <index> (<yyyy-mm-dd>)"``.
    storm_index : int
        The storm's catalog index.
    placement_index : int
        The placement the series were read at.
    start : datetime.datetime
        The storm date (the first step's start), a naive datetime.
    step_hours : float
        The storm's step length in hours.
    interval : str
        The regular time-series interval token of the step (see ``SUPPORTED_INTERVALS``).
    series : dict of str to numpy.ndarray
        One read-only float64 hyetograph per sub-basin name, in the names' order, each of the
        storm's step count.
    """

    name: str
    storm_index: int
    placement_index: int
    start: datetime
    step_hours: float
    interval: str
    series: dict[str, np.ndarray]


def time_interval_of(step_hours: float, storm_index: int = 0) -> str:
    """Map a storm step length to its regular time-series interval token.

    Parameters
    ----------
    step_hours : float
        The storm step in hours.
    storm_index : int, default 0
        The storm's catalog index (for the message).

    Returns
    -------
    str
        The token of ``SUPPORTED_INTERVALS`` whose hours match within a relative 1e-9.

    Raises
    ------
    ValueError
        If the step has no regular interval.
    """
    step = float(step_hours)
    for hours, token in SUPPORTED_INTERVALS:
        if abs(step - hours) <= 1e-9 * hours:
            return token
    raise ValueError(f"Catalog storm {storm_index} has a {step!r} h step, which has no regular time-series interval "
                     "(supported: 1, 5, 15 and 30 min; 1, 6, 12 and 24 h).")


def rank_historic_storms(kernels: ResponseKernels, count: int,
                         placement: str = "maximum_depth") -> list[HistoricStormSelection]:
    """Rank catalog storms by storm-total basin-average depth.

    Parameters
    ----------
    kernels : ResponseKernels
        Prepared transposition kernels.
    count : int
        The maximum number of storms to return.
    placement : {"maximum_depth", "native"}, default "maximum_depth"
        Where each storm is read: its deepest valid placement (the earliest on ties), or the
        watershed's own location, skipping storms whose footprint does not cover it.

    Returns
    -------
    list of HistoricStormSelection
        Up to ``count`` selections, deepest first; ties order by catalog index.

    Raises
    ------
    TypeError
        If ``kernels`` is not a ``ResponseKernels``.
    RuntimeError
        If the kernels are not prepared.
    ValueError
        If ``count`` is less than 1 or ``placement`` is not a known rule.
    """
    if not isinstance(kernels, ResponseKernels):
        raise TypeError(f"kernels must be a ResponseKernels; got {type(kernels).__name__}.")
    if not kernels.is_prepared:
        raise RuntimeError("Prepare the storm response kernels before ranking historic storms.")
    limit = operator.index(count)
    if limit < 1:
        raise ValueError(f"count: at least one historic storm must be requested; got {limit}.")
    if placement not in HISTORIC_PLACEMENTS:
        raise ValueError(f"placement must be one of {HISTORIC_PLACEMENTS}; got {placement!r}.")
    region = kernels.placement_region
    native = region.grid.flat_index(region.anchor_row, region.anchor_column)
    candidates: list[HistoricStormSelection] = []
    for j in range(len(kernels.catalog.storms)):
        placements = kernels.valid_placements(j)
        if placements.size == 0:
            continue
        if placement == "native":
            position = int(np.searchsorted(placements, native))
            if position < placements.size and placements[position] == native:
                candidates.append(HistoricStormSelection(j, native, kernels.basin_average_depth(j, native, 1.0)))
            continue
        depths = kernels.enumerate_basin_average_depths(j)
        best = 0
        best_depth = float(depths[0])
        for p in range(1, depths.size):
            depth = float(depths[p])
            if depth > best_depth:
                best_depth = depth
                best = p
        candidates.append(HistoricStormSelection(j, int(placements[best]), best_depth))
    # Depth descending, then storm index; a NaN depth orders last, as ``double.CompareTo`` orders it.
    candidates.sort(key=lambda s: (1, 0.0, s.storm_index) if math.isnan(s.basin_average_depth)
                    else (0, -s.basin_average_depth, s.storm_index))
    return candidates[:limit]


def extract_historic_patterns(kernels: ResponseKernels, sub_basin_names: Sequence[str],
                              selections: Iterable[HistoricStormSelection] | int,
                              placement: str = "maximum_depth") -> list[HistoricStormPattern]:
    """Extract chosen (or top-ranked) historic storms into per-sub-basin pattern records.

    Parameters
    ----------
    kernels : ResponseKernels
        Prepared transposition kernels with sub-basin masks.
    sub_basin_names : sequence of str
        The sub-basin names, parallel to the kernels' sub-basin masks.
    selections : iterable of HistoricStormSelection or int
        The storms and placements in entry order, or a count to rank with
        ``rank_historic_storms`` under ``placement``.
    placement : {"maximum_depth", "native"}, default "maximum_depth"
        The placement rule when ``selections`` is a count.

    Returns
    -------
    list of HistoricStormPattern
        One pattern per selection, with the kernels' transposed hyetographs at multiplier 1.

    Raises
    ------
    TypeError
        If ``kernels`` is not a ``ResponseKernels`` or a selection is not a ``HistoricStormSelection``.
    RuntimeError
        If the kernels are not prepared.
    ValueError
        If the kernels carry no sub-basin masks, the names do not match the masks one to one
        (count, blank or duplicate), a storm index is outside the catalog, a placement is not
        valid for its storm, or a storm step has no regular interval.
    """
    if not isinstance(kernels, ResponseKernels):
        raise TypeError(f"kernels must be a ResponseKernels; got {type(kernels).__name__}.")
    if sub_basin_names is None or isinstance(sub_basin_names, str):
        raise TypeError("sub_basin_names must be a sequence of strings.")
    if not kernels.is_prepared:
        raise RuntimeError("Prepare the storm response kernels before extracting historic storms.")
    if isinstance(selections, bool):
        raise TypeError("selections must be an iterable of HistoricStormSelection or a count.")
    chosen = (rank_historic_storms(kernels, operator.index(selections), placement) if isinstance(selections, Integral)
              else list(selections))
    names = [str(name) if isinstance(name, str) else name for name in sub_basin_names]
    masks = kernels.sub_basin_masks
    if not masks:
        raise ValueError("The kernels carry no sub-basin masks; historic storm patterns need per-sub-basin "
                         "hyetographs.")
    if len(names) != len(masks):
        raise ValueError(f"Expected {len(masks)} sub-basin names (one per sub-basin mask); got {len(names)}.")
    seen: set[str] = set()
    for name in names:
        if not isinstance(name, str) or not name.strip() or name in seen:
            raise ValueError("Sub-basin names must be non-blank and unique.")
        seen.add(name)
    storms = kernels.catalog.storms
    patterns: list[HistoricStormPattern] = []
    for selection in chosen:
        if not isinstance(selection, HistoricStormSelection):
            raise TypeError(f"selections must hold HistoricStormSelection records; got {type(selection).__name__}.")
        j = operator.index(selection.storm_index)
        if j < 0 or j >= len(storms):
            raise ValueError(f"Storm index {j} is outside the catalog (0-{len(storms) - 1}).")
        placements = kernels.valid_placements(j)
        position = int(np.searchsorted(placements, selection.placement_index))
        if position >= placements.size or placements[position] != selection.placement_index:
            raise ValueError(f"Placement {selection.placement_index} is not a valid placement of catalog storm {j}.")
        storm = storms[j]
        interval = time_interval_of(storm.step_hours, j)
        series: dict[str, np.ndarray] = {}
        for s, name in enumerate(names):
            values = kernels.transposed_hyetograph(j, int(selection.placement_index), s, 1.0)
            values.flags.writeable = False
            series[name] = values
        patterns.append(HistoricStormPattern(
            name=f"Catalog storm {j} ({storm.storm_date.strftime('%Y-%m-%d')})", storm_index=j,
            placement_index=int(selection.placement_index), start=storm.storm_date, step_hours=storm.step_hours,
            interval=interval, series=series))
    return patterns
