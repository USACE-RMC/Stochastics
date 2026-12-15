"""Checks of the initial-condition window: leave-one-year-out cross-validation (Proposal B) and the storm-antecedent
dependence test (Proposal D) of the initial-condition window (``docs/technical-reference/initial-condition-window.md``).

Neither runs at sampling time; they confirm or question the seasonal-gradient window of
``stochastics.recipe.seasonal_window`` once per study (``scripts/ic_window/run_ic_window.py`` runs both and the
window on a state record and a catalog).

**Cross-validation (B).** For each wetness index (``seasonal_window.wetness_indices``; by default the indices that
set the window, the deficit and the baseflow), each candidate half-width w
(default every whole day from 7 to 45) and each target day t0 (the days whose day-of-year key is a multiple of
``step``, default 5, in every record year), the predictive distribution is the index on the record days within the
Epanechnikov kernel of bandwidth h = sqrt(5/3) w around t0's key, weighted exactly as the sampler weights them (the
kernel probability of the offset shared among that offset's days), **leaving out every day within 182 days of t0**:
the held-out year is centred on the target, so no member shares the target's persistence (a calendar-year split
would keep the days just across 1 January). The score is the continuous ranked probability score of that weighted
ensemble at the index on t0 (Gneiting and Raftery 2007); the mean over the targets of a season block (DJF, MAM, JJA,
SON, by the target's month) gives one curve per index and block, and its minimiser is the cross-validated half-width.
The report sets it beside the window's w(d) and the unclamped per-index w_k(d) over the block, and translates the
gap into the epsilon that would reproduce it, epsilon_cv = epsilon (w_cv / median w_k)^2 (w is proportional to
sqrt(epsilon) where it is not clamped); the recommended calibration is the median over the index-blocks whose
optimum lies strictly inside the grid and whose w_k median lies strictly inside the bounds.

**Dependence (D).** Kendall's tau-b between each catalog storm's depth and the antecedent wetness index in the
storm's own year (the index on the day ``lead_days`` before the storm date, so the state holds none of the storm's
own rain), against a null in which each storm's index is read on a uniformly drawn record day within
``half_width`` days of the same day of year in another year (more than 182 days away), ``permutations`` times
(stream ``ICDependence.Null``, PCG64 from ``stochastics.random.generator``). The null keeps the season (a storm's
season and the index's seasonal mean), so the test isolates within-season, own-year dependence. Two-sided p-value
(1 + #{|tau* - mean tau*| >= |tau - mean tau*|}) / (1 + R). The observed tau-b is RMC.Numerics
``Correlation.KendallsTau``; each resampling's tau-b is the compiled
``stochastics._kernels.ic_window.kendall_tau_b_sorted`` (the same integer counts and final division), because
10,000 calls through pythonnet would cost about a second. When p >= alpha the recommendation is to keep the
year-independent resampled date (the default); otherwise to add a year-weighted
arm as a sensitivity test.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from typing import Any

import numpy as np

from stochastics._kernels.ic_window import permutation_taus, window_crps
from stochastics.chains.season import month_of
from stochastics.identity import dotnet_ticks
from stochastics.random import generator
from stochastics.recipe.seasonal_window import (
    BANDWIDTH_FACTOR,
    DAYS,
    INDEX_GROUPS,
    SeasonalKernelWindow,
    column_group,
    day_keys,
    epanechnikov_offset_probabilities,
    ticks_to_day_numbers,
    wetness_indices,
)
from stochastics.records.states import StateRecord

__all__ = ["DEPENDENCE_STREAM", "SEASON_BLOCKS", "CrossValidationResult", "DependenceTestResult",
           "antecedent_dependence_test", "cross_validate_window", "weighted_crps"]

SEASON_BLOCKS = {"DJF": (12, 1, 2), "MAM": (3, 4, 5), "JJA": (6, 7, 8), "SON": (9, 10, 11)}
"""The season blocks, by calendar month."""

DEPENDENCE_STREAM = "ICDependence.Null"
"""The stream of the dependence test's null resamplings (a diagnostic stream, no recipe counterpart)."""

_EXCLUSION_DAYS = 182


def weighted_crps(values: object, weights: object, outcome: float) -> float:
    """Return the continuous ranked probability score of a weighted ensemble at an outcome.

    Parameters
    ----------
    values : array_like of float
        The members.
    weights : array_like of float
        Non-negative member weights with a positive sum.
    outcome : float
        The verifying value.

    Returns
    -------
    float
        The score sum_i p_i |x_i - y| - 1/2 sum_i sum_j p_i p_j |x_i - x_j|, p = weights / sum(weights), evaluated on
        the sorted members in one pass (the compiled kernel of the cross-validation).
    """
    from stochastics._kernels.ic_window import _weighted_crps  # noqa: PLC0415

    x = np.asarray(values, dtype=np.float64)
    w = np.asarray(weights, dtype=np.float64)
    order = np.argsort(x, kind="mergesort")
    return float(_weighted_crps(x[order], w[order], float(outcome)))


def _circle_months() -> np.ndarray:
    """Return the calendar month of every day-of-year key on the 2001 calendar."""
    first = dotnet_ticks(datetime(2001, 1, 1))
    return month_of(first + np.arange(DAYS, dtype=np.int64) * 864_000_000_000)


def _grouped_days(keys: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return the record days grouped by key: ``(key_start[366], key_days[n])``."""
    order = np.argsort(keys, kind="stable").astype(np.int64)
    start = np.searchsorted(keys[order], np.arange(DAYS + 1)).astype(np.int64)
    return start, order


@dataclass(frozen=True)
class CrossValidationResult:
    """The leave-one-year-out cross-validation of the window half-width.

    Parameters
    ----------
    half_widths : numpy.ndarray
        The candidate half-widths, days.
    scores : dict
        ``{(index, block): mean CRPS per candidate}``.
    targets : dict
        ``{(index, block): number of target days}``.
    optimum : dict
        ``{(index, block): the cross-validated half-width}``.
    window : SeasonalKernelWindow or None
        The window compared, when given.
    rows : list of dict
        One report row per index and block (``table``).
    recommended_epsilon : float
        The median calibration (NaN when no index-block qualifies).
    """

    half_widths: np.ndarray
    scores: dict[tuple[str, str], np.ndarray]
    targets: dict[tuple[str, str], int]
    optimum: dict[tuple[str, str], float]
    window: SeasonalKernelWindow | None
    rows: list[dict[str, Any]]
    recommended_epsilon: float

    def table(self) -> list[dict[str, Any]]:
        """Return the report rows.

        Returns
        -------
        list of dict
            Per index and block: targets, ``w_cv``, the CRPS at the optimum and at the window's block median, the
            window's w(d) median, minimum and maximum over the block, the index's unclamped w_k median, and
            ``epsilon_cv``.
        """
        return [dict(row) for row in self.rows]


def cross_validate_window(record: StateRecord, *, window: SeasonalKernelWindow | None = None,
                          half_widths: Sequence[int] = tuple(range(7, 46)), step: int = 5,
                          weights: Mapping[str, float] | None = None,
                          groups: Sequence[str] | None = None) -> CrossValidationResult:
    """Cross-validate the window half-width by leave-one-year-out CRPS per index and season block.

    Parameters
    ----------
    record : stochastics.records.states.StateRecord
        The state record.
    window : SeasonalKernelWindow, optional
        A window of ``record`` to compare (its weights build the indices); without one, ``weights``.
    half_widths : sequence of int, default 7 to 45
        The candidate half-widths, days, ascending and positive.
    step : int, default 5
        Score the days whose day-of-year key is a multiple of ``step``.
    weights : Mapping of str to float, optional
        The column weights when no window is given.
    groups : sequence of str, optional
        The indices to score: the window's groups when a window is given, every group otherwise (a pool index beside
        a default window is a sensitivity output).

    Returns
    -------
    CrossValidationResult
        The scores, optima and report rows.

    Raises
    ------
    ValueError
        If the window belongs to another record, or a setting is out of its domain.
    """
    grid = np.asarray(list(half_widths), dtype=np.float64)
    if grid.size == 0 or np.any(grid <= 0) or np.any(np.diff(grid) <= 0) or np.any(grid > 182):
        raise ValueError("half_widths must be ascending, positive and at most 182.")
    if isinstance(step, bool) or int(step) < 1:
        raise ValueError("step must be a positive integer.")
    if window is not None:
        if window.record_fingerprint != record.fingerprint:
            raise ValueError("The window was derived from another state record.")
        weights = window.weights
    if groups is None:
        groups = window.groups if window is not None else INDEX_GROUPS
    if window is not None:  # the window's weights of the groups scored (a group outside the window weighs 1)
        by_name = {column.name: column_group(column) for column in record.columns}
        weights = {name: value for name, value in window.weights.items() if by_name.get(name) in groups}
    indices = wetness_indices(record, weights, groups)
    keys = day_keys(record.calendar_ticks)
    day_numbers = ticks_to_day_numbers(record.calendar_ticks)
    months = month_of(record.calendar_ticks)
    start, grouped = _grouped_days(keys)
    probabilities = epanechnikov_offset_probabilities(BANDWIDTH_FACTOR * grid)
    max_offsets = np.array([int(np.flatnonzero(row > 0.0).max()) for row in probabilities], dtype=np.int64)
    scores, counts, optimum, rows = {}, {}, {}, []
    calibrations = []
    for group, index in indices.items():
        targets = np.flatnonzero((keys % int(step) == 0) & np.isfinite(index)).astype(np.int64)
        crps = window_crps(np.ascontiguousarray(index), keys, day_numbers, start, grouped, targets,
                           np.ascontiguousarray(probabilities), max_offsets, _EXCLUSION_DAYS)
        for block, block_months in SEASON_BLOCKS.items():
            inside = np.isin(months[targets], block_months)
            block_scores = crps[inside]
            usable = np.isfinite(block_scores).all(axis=1)
            mean = np.array([math.fsum(block_scores[usable, j].tolist()) / max(int(usable.sum()), 1)
                             for j in range(grid.size)])
            best = int(np.argmin(mean))
            scores[(group, block)] = mean
            counts[(group, block)] = int(usable.sum())
            optimum[(group, block)] = float(grid[best])
            row: dict[str, Any] = {"index": group, "block": block, "targets": int(usable.sum()),
                                   "w_cv": float(grid[best]), "crps_cv": float(mean[best])}
            if window is not None:
                block_days = np.flatnonzero(np.isin(_circle_months(), block_months))
                w_block = window.half_widths[block_days]
                raw = np.clip(window.raw_half_widths.get(group, np.full(DAYS, np.nan))[block_days], 0.0, 1e9)
                w_median = float(np.median(w_block))
                nearest = int(np.argmin(np.abs(grid - w_median)))
                raw_median = float(np.median(raw))
                row.update({"w_window_median": w_median, "w_window_min": float(w_block.min()),
                            "w_window_max": float(w_block.max()), "crps_at_window": float(mean[nearest]),
                            "w_index_median": raw_median,
                            "epsilon_cv": float(window.epsilon * (grid[best] / raw_median) ** 2)
                            if raw_median > 0 else math.nan})
                if 0 < best < grid.size - 1 and window.w_min < raw_median < window.w_max:
                    calibrations.append(row["epsilon_cv"])
            rows.append(row)
    recommended = float(np.median(calibrations)) if calibrations else math.nan
    return CrossValidationResult(grid, scores, counts, optimum, window, rows, recommended)


@dataclass(frozen=True)
class DependenceTestResult:
    """The storm-antecedent dependence test.

    Parameters
    ----------
    index : str
        The wetness index tested.
    tau : float
        Kendall's tau-b of depth against own-year antecedent wetness.
    p_value : float
        The two-sided permutation p-value.
    null_mean : float
        The mean null tau.
    null_band : tuple of float
        The null 2.5 % and 97.5 % quantiles (RMC.Numerics ``Statistics.Percentile``).
    storms : int
        The storms used (those whose antecedent day and null pool lie in the record).
    permutations : int
        The null resamplings.
    alpha : float
        The test level.
    blocks : dict
        ``{block: {"tau", "p_value", "storms"}}`` per season block (blocks with fewer than 10 storms omitted).
    provenance : dict
        ``{"generator", "master_seed", "stream", "lead_days", "half_width"}``.
    """

    index: str
    tau: float
    p_value: float
    null_mean: float
    null_band: tuple[float, float]
    storms: int
    permutations: int
    alpha: float
    blocks: dict[str, dict[str, float]]
    provenance: dict[str, Any]

    @property
    def rejects(self) -> bool:
        """Whether independence is rejected at ``alpha``."""
        return self.p_value < self.alpha

    @property
    def recommendation(self) -> str:
        """The decision on own-year conditioning."""
        if self.rejects:
            return ("Independence is rejected: add a year-weighted resampled-date arm as a sensitivity test and report "
                    "its effect on the 1 % and 0.1 % AEP quantiles; keep the year-independent default until it does.")
        return "Independence is not rejected: keep the year-independent resampled date D' (the default)."

    def to_document(self) -> dict[str, Any]:
        """Return the result as a JSON-ready dictionary.

        Returns
        -------
        dict
            Every field plus ``rejects`` and ``recommendation``.
        """
        return {"index": self.index, "tau": self.tau, "p_value": self.p_value, "null_mean": self.null_mean,
                "null_band": list(self.null_band), "storms": self.storms, "permutations": self.permutations,
                "alpha": self.alpha, "rejects": self.rejects, "recommendation": self.recommendation,
                "blocks": self.blocks, "provenance": self.provenance}


def _null_pools(keys: np.ndarray, day_numbers: np.ndarray, finite: np.ndarray, anchors: np.ndarray,
                half_width: int) -> tuple[np.ndarray, np.ndarray]:
    """Return the CSR null pools of the anchor days: other-year days within ``half_width`` of the anchor's key."""
    start, grouped = _grouped_days(keys)
    pools, sizes = [], []
    for anchor in anchors.tolist():
        k0, n0 = int(keys[anchor]), int(day_numbers[anchor])
        days = np.concatenate([grouped[start[(k0 + o) % DAYS]:start[(k0 + o) % DAYS + 1]]
                               for o in range(-half_width, half_width + 1)])
        days = np.sort(days[finite[days] & (np.abs(day_numbers[days] - n0) > _EXCLUSION_DAYS)])
        pools.append(days)
        sizes.append(days.size)
    pool_start = np.concatenate([[0], np.cumsum(sizes)]).astype(np.int64)
    return pool_start, (np.concatenate(pools) if pools else np.zeros(0)).astype(np.int64)


def antecedent_dependence_test(storm_dates: Sequence[datetime] | np.ndarray, depths: object, record: StateRecord, *,
                               index: str = "deficit", lead_days: int = 1, half_width: int = 14,
                               permutations: int = 10_000, master_seed: int = 2026, alpha: float = 0.05,
                               weights: Mapping[str, float] | None = None) -> DependenceTestResult:
    """Test whether storm depth depends on the antecedent wetness of the storm's own year.

    Parameters
    ----------
    storm_dates : sequence of datetime or array of int
        The storm dates (naive datetimes, or .NET ticks).
    depths : array_like of float
        The storms' depths (any monotone measure of storm size).
    record : stochastics.records.states.StateRecord
        The state record.
    index : {"deficit", "baseflow", "pool"}, default "deficit"
        The wetness index.
    lead_days : int, default 1
        The antecedent day is the storm date's 00:00 minus ``lead_days`` days.
    half_width : int, default 14
        The null pool's day-of-year half-width.
    permutations : int, default 10000
        The null resamplings.
    master_seed : int, default 2026
        The master seed of the ``ICDependence.Null`` stream.
    alpha : float, default 0.05
        The test level.
    weights : Mapping of str to float, optional
        The column weights of the indices.

    Returns
    -------
    DependenceTestResult
        The test.

    Raises
    ------
    ValueError
        If the inputs disagree in length, the index is absent, or fewer than 10 storms fall in the record.
    """
    from pynumerics.statistics import kendalls_tau, percentile  # noqa: PLC0415  (starts .NET on first use)

    if len(storm_dates) and isinstance(storm_dates[0], datetime):
        ticks = np.array([dotnet_ticks(date) for date in storm_dates], dtype=np.int64)
    else:
        ticks = np.asarray(storm_dates, dtype=np.int64)
    size = np.asarray(depths, dtype=np.float64)
    if ticks.shape != size.shape or ticks.ndim != 1:
        raise ValueError("storm_dates and depths must be one-dimensional and of equal length.")
    if isinstance(permutations, bool) or int(permutations) < 1:
        raise ValueError("permutations must be a positive integer.")
    indices = wetness_indices(record, weights)
    if index not in indices:
        raise ValueError(f"The record has no {index!r} index; it has {sorted(indices)}.")
    values = indices[index]
    day_numbers = ticks_to_day_numbers(record.calendar_ticks)
    keys = day_keys(record.calendar_ticks)
    finite = np.isfinite(values)
    target = ticks_to_day_numbers(ticks) - int(lead_days)
    position = np.searchsorted(day_numbers, target)
    found = (position < day_numbers.size) & (day_numbers[np.minimum(position, day_numbers.size - 1)] == target)
    found &= np.isfinite(size)
    found[found] &= finite[position[found]]
    anchors = position[found].astype(np.int64)
    depth = size[found]
    months = month_of(record.calendar_ticks[anchors]) if anchors.size else np.zeros(0, dtype=np.int64)
    pool_start, pool_days = _null_pools(keys, day_numbers, finite, anchors, int(half_width))
    keep = np.diff(pool_start) > 0
    if not keep.all():
        anchors, depth, months = anchors[keep], depth[keep], months[keep]
        pool_start, pool_days = _null_pools(keys, day_numbers, finite, anchors, int(half_width))
    if anchors.size < 10:
        raise ValueError(f"Only {anchors.size} storms fall in the record with a null pool; 10 are needed.")
    rng = generator(int(master_seed), DEPENDENCE_STREAM)
    uniforms = rng.random((int(permutations), anchors.size))
    contiguous = np.ascontiguousarray(values)

    def run(mask: np.ndarray) -> tuple[float, np.ndarray]:
        sub_start, sub_days = _null_pools(keys, day_numbers, finite, anchors[mask], int(half_width))
        observed = float(kendalls_tau(depth[mask], contiguous[anchors[mask]]))
        null = permutation_taus(np.ascontiguousarray(depth[mask]), contiguous, sub_start, sub_days,
                                np.ascontiguousarray(uniforms[:, mask]))
        return observed, null

    def p_value(observed: float, null: np.ndarray) -> float:
        center = math.fsum(null.tolist()) / null.size
        return float((1 + int(np.sum(np.abs(null - center) >= abs(observed - center) - 1e-15))) / (1 + null.size))

    tau, null = run(np.ones(anchors.size, dtype=bool))
    band = tuple(float(v) for v in np.atleast_1d(percentile(null, [0.025, 0.975])))
    blocks = {}
    for block, block_months in SEASON_BLOCKS.items():
        mask = np.isin(months, block_months)
        if int(mask.sum()) < 10:
            continue
        block_tau, block_null = run(mask)
        blocks[block] = {"tau": block_tau, "p_value": p_value(block_tau, block_null), "storms": int(mask.sum())}
    return DependenceTestResult(index, tau, p_value(tau, null), math.fsum(null.tolist()) / null.size,
                                (band[0], band[1]), int(anchors.size), int(permutations), float(alpha), blocks,
                                {"generator": "PCG64", "master_seed": int(master_seed), "stream": DEPENDENCE_STREAM,
                                 "lead_days": int(lead_days), "half_width": int(half_width)})
