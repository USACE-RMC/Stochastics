"""The circular delete-d jackknife by reweighting, with the frozen algebra and its enforcement.

State ``j`` deletes the chronological complete-year positions ``{j, ..., j + d - 1} mod n`` (``m = n`` states);
the retained years keep multiplicity one and the replicate keeps ``n - d`` years, so its rate is
``lambda (retained storms / (n - d)) / (all storms / n)`` (``_replicates``). Each state is read with the atom
(generalized) inversion, and the deletion levels enter the frozen circular-jackknife algebra of
``stochastics.uncertainty.jackknife.RainfallJackknifeIntervals`` unchanged:

    se_q = sqrt((n - d) / (d m) sum_j (log x_(-j),q - mean log x_q)^2),   [l, u] = exp(log x_q -+ z se_q),

with compensated sums, the raw limits beside the enforced ones (running maximum of the standard error, then of
both limits, common to rare, then the cap at the full support maximum), ten columns and eight statuses.
``d`` is three, five (the reference) or seven; ``influence`` is the delete-one depth influence
``(n - 1)(mean - x_j)``, a diagnostic without intervals. Neither product estimates an equivalent record length.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from stochastics._experimental import require_experimental
from stochastics.postprocess.table import CatalogYears, EventTable
from stochastics.postprocess.uncertainty._replicates import ReplicateContext, replicate_read
from stochastics.uncertainty.exact_curve import add_compensated
from stochastics.uncertainty.jackknife import RainfallJackknifeIntervals

__all__ = ["JACKKNIFE_COLUMNS", "InfluenceResult", "JackknifeResult", "circular_jackknife", "influence"]

JACKKNIFE_COLUMNS = ("aep", "full", "mean_deletion_log", "se_log_raw", "se_log_enforced", "lower", "upper",
                     "lower_enforced", "upper_enforced", "status")
"""The ten columns of ``JackknifeResult.rows`` (the frozen algebra's row layout)."""


@dataclass(frozen=True, eq=False)
class JackknifeResult:
    """The circular delete-d jackknife of one target.

    Parameters
    ----------
    target : str
        The target id.
    aeps : numpy.ndarray
        The AEP grid, common to rare.
    delete_count : int
        ``d``.
    level : float
        The two-sided Normal level.
    full : numpy.ndarray
        The full-table levels.
    deletions : numpy.ndarray
        The deletion levels, shape ``(n, aeps)``.
    rows : numpy.ndarray
        The ``(aeps, 10)`` rows (``JACKKNIFE_COLUMNS``).
    statuses : tuple of str
        One status per AEP.
    maximum : float
        The full support maximum (the enforcement cap).
    provenance : dict
        The metadata the results contract records.
    """

    target: str
    aeps: np.ndarray
    delete_count: int
    level: float
    full: np.ndarray
    deletions: np.ndarray = field(repr=False)
    rows: np.ndarray = field(repr=False)
    statuses: tuple[str, ...]
    maximum: float
    provenance: dict[str, Any] = field(default_factory=dict)

    def column(self, name: str) -> np.ndarray:
        """Return one column of ``rows``.

        Parameters
        ----------
        name : str
            One of ``JACKKNIFE_COLUMNS``.

        Returns
        -------
        numpy.ndarray
            The column.
        """
        return self.rows[:, JACKKNIFE_COLUMNS.index(name)]


@dataclass(frozen=True, eq=False)
class InfluenceResult:
    """The delete-one depth influence of one target, without intervals.

    Parameters
    ----------
    target : str
        The target id.
    aeps : numpy.ndarray
        The AEP grid.
    full : numpy.ndarray
        The full-table levels.
    deletions : numpy.ndarray
        The delete-one levels, shape ``(n, aeps)``.
    influence : numpy.ndarray
        ``(n - 1)(mean - x_j)`` per state and AEP (NaN where unavailable).
    """

    target: str
    aeps: np.ndarray
    full: np.ndarray
    deletions: np.ndarray = field(repr=False)
    influence: np.ndarray = field(repr=False)


def _states(context: ReplicateContext, n: int, d: int, aeps: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    """Read the full table and every circular deletion state at the AEPs."""
    full = replicate_read(context, np.ones(n, dtype=np.int64), n, np.zeros(1), aeps, cell_atoms=True)
    deletions = np.empty((n, aeps.size))
    for j in range(n):
        multiplicities = np.ones(n, dtype=np.int64)
        multiplicities[(j + np.arange(d)) % n] = 0
        deletions[j] = replicate_read(context, multiplicities, n - d, np.zeros(1), aeps, cell_atoms=True)[1]
    return full[1], deletions, full[3]


def circular_jackknife(table: EventTable, measure: Any, catalog_years: CatalogYears, *, aeps: Any, d: int = 5,
                       level: float = 0.95, target: str | int = 0, realization: int = 0,
                       experimental: bool = False) -> JackknifeResult:
    """Run the circular delete-d jackknife of one target by reweighting its events.

    Parameters
    ----------
    table : stochastics.postprocess.table.EventTable
        The events (``block_id`` or catalog ``storm_id`` locate each event's year).
    measure : object
        The measure (stratified with the Poisson link, enumerated pairs, Poisson events or annual maximum).
    catalog_years : stochastics.postprocess.table.CatalogYears
        The complete observed-year universe, chronological.
    aeps : array_like
        The AEP grid, strictly decreasing (common to rare: the enforcement runs in this order).
    d : int, default 5
        Three, five or seven deleted years.
    level : float, default 0.95
        The two-sided Normal level.
    target : str or int, default 0
        The target.
    realization : int, default 0
        The realization read.
    experimental : bool, default False
        The opt-in to this experimental method, whose coverage checks fail: it is refused without it, and the result's
        provenance (and the results metadata written from it) records ``experimental: true``.

    Returns
    -------
    JackknifeResult
        The deletion levels and the frozen rows.

    Raises
    ------
    ValueError
        Without ``experimental=True``; if ``d`` is not 3, 5 or 7, the grid is not strictly decreasing, or the table cannot be reweighted.
    """
    require_experimental("jackknife", experimental)
    if d not in (3, 5, 7):
        raise ValueError(f"d must be 3, 5 or 7 for intervals (1 is the influence diagnostic); got {d!r}.")
    grid = np.asarray(aeps, dtype=np.float64)
    context = ReplicateContext.build(table, measure, catalog_years, target, realization)
    n = catalog_years.count
    if n > d:
        full, deletions, maximum = _states(context, n, d, grid)
    else:
        full = replicate_read(context, np.ones(n, dtype=np.int64), n, np.zeros(1), grid, cell_atoms=True)[1]
        deletions, maximum = np.zeros((0, grid.size)), float(np.nanmax(full)) if full.size else 0.0
    intervals = RainfallJackknifeIntervals(grid, full, deletions, n, d, maximum, level)
    name = table.targets[table.target_column(target)]
    provenance = {"uncertainty_method": "circular-jackknife", "delete_count": int(d), "level": float(level),
                  "measure": getattr(measure, "name", ""), "inversion": "atom", "observation_years": int(n),
                  "experimental": True}
    return JackknifeResult(target=name, aeps=grid, delete_count=int(d), level=float(level), full=full,
                           deletions=deletions, rows=intervals.copy_rows(), statuses=intervals.statuses,
                           maximum=float(maximum), provenance=provenance)


def influence(table: EventTable, measure: Any, catalog_years: CatalogYears, *, aeps: Any, target: str | int = 0,
              realization: int = 0) -> InfluenceResult:
    """Return the delete-one depth influence ``(n - 1)(mean - x_j)`` of one target.

    The influence is a diagnostic: it shows how much each observed year moves the curve and gives no interval, so it
    needs no experimental opt-in, unlike ``circular_jackknife``.

    Parameters
    ----------
    table : stochastics.postprocess.table.EventTable
        The events.
    measure : object
        The measure.
    catalog_years : stochastics.postprocess.table.CatalogYears
        The complete observed-year universe.
    aeps : array_like
        The AEP grid.
    target : str or int, default 0
        The target.
    realization : int, default 0
        The realization read.

    Returns
    -------
    InfluenceResult
        The influence (the mean by compensated summation of ``x_j / n``; NaN at an ordinate with a non-finite
        level).
    """
    grid = np.asarray(aeps, dtype=np.float64)
    context = ReplicateContext.build(table, measure, catalog_years, target, realization)
    n = catalog_years.count
    if n < 2:
        raise ValueError("The influence needs at least two complete years.")
    full, deletions, _ = _states(context, n, 1, grid)
    result = np.full(deletions.shape, math.nan)
    for q in range(grid.size):
        column = deletions[:, q].tolist()
        if not all(math.isfinite(v) for v in column):
            continue
        mean, correction = 0.0, 0.0
        for value in column:
            mean, correction = add_compensated(mean, correction, value / n)
        result[:, q] = [(n - 1) * (mean - value) for value in column]
    name = table.targets[table.target_column(target)]
    return InfluenceResult(target=name, aeps=grid, full=full, deletions=deletions, influence=result)


