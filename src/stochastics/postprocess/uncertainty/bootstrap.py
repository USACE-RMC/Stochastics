"""The year-block bootstrap by reweighting: catalog sampling uncertainty without rerouting.

Replicate ``b`` draws ``n`` labels with replacement from the complete observed-year universe
(``CatalogYears``: zero-storm years included, gap years excluded, never inferred from storm dates), giving the
multiplicities ``m_y``. Every event of the table inherits its catalog year's multiplicity and the replicate
re-reads the same responses under the reweighted measure (``stochastics.postprocess.uncertainty._replicates``):
no event is rerouted. The draws are one ``MersenneTwister(seed)`` stream of ``Next(n)`` calls in
replicate-then-year order, the complete-year rainfall bootstrap's stream, so the year selections equal those of
``stochastics.uncertainty.bootstrap.CompleteYearRainfallBootstrap`` (and the reference class it ports) for the
same seed.

The seed is either given outright (``seed``) or derived from the run's master seed (``master_seed``) under the
stream ``postprocess:bootstrap`` (``BOOTSTRAP_STREAM``): ``seed = derive_seed(master_seed, "postprocess:bootstrap")``,
the FNV-1a funnel every named stream passes through, so any consumer with the seed and stream name can reproduce the draws. A derived seed is
recorded in the provenance beside the master seed and the stream name; an explicit seed is recorded alone.

Every replicate is kept, a replicate drawing no storm included (it reads the zero-occurrence curve). Each
replicate is read with the atom (generalized) inversion; the bands are Type-7 percentiles
(``Statistics.Percentile``) of the replicate levels at each node, the Efron percentile interval, reported raw and
enforced (``enforce.enforce_limits``). ``support_failure_fraction`` is the share of replicates whose read at a node
lands on the empty-year atom because the replicate's annual curve does not reach that AEP.
"""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from pynumerics.statistics import column_means, column_percentiles
from pynumerics.statistics import mean as numerics_mean
from pynumerics.statistics import percentile as numerics_percentile

from stochastics.postprocess.table import CatalogYears, EventTable
from stochastics.postprocess.uncertainty._replicates import ReplicateContext, replicate_read
from stochastics.postprocess.uncertainty.enforce import enforce_limits
from stochastics.random import MersenneTwister, derive_seed

__all__ = ["BOOTSTRAP_STREAM", "RATE_POLICIES", "BootstrapResult", "bootstrap_seed", "draw_years",
           "year_block_bootstrap"]

RATE_POLICIES = ("record-count", "scale-catalog-rate")
"""How a replicate's rate follows its storm count: the record count over the years, or the catalog's own rate
scaled by the same ratio (both give ``lambda * (sum m c / n) / (sum c / n)`` here; the policy is recorded)."""

BOOTSTRAP_STREAM = "postprocess:bootstrap"
"""The stream name the year draws are derived under when the caller passes a master seed."""

_INT32_MIN, _INT32_MAX = -(2 ** 31), 2 ** 31 - 1


def _is_integer(value: Any) -> bool:
    """Return whether a value is an integer (Python or NumPy), never a bool."""
    return isinstance(value, (int, np.integer)) and not isinstance(value, (bool, np.bool_))


def bootstrap_seed(seed: int | None = None, master_seed: int | None = None) -> tuple[int, dict[str, Any]]:
    """Return the 32-bit seed of the year draws and its provenance entries.

    Exactly one of the two arguments is given. An explicit ``seed`` is returned unchanged with the provenance
    ``{"seed": seed}``; a ``master_seed`` gives ``derive_seed(master_seed, "postprocess:bootstrap")`` with the
    provenance ``{"seed": <derived>, "master_seed": master_seed, "seed_stream": "postprocess:bootstrap"}``.

    Parameters
    ----------
    seed : int, optional
        The 32-bit seed of the year draws.
    master_seed : int, optional
        The run's master seed; only its low 32 bits enter the derivation.

    Returns
    -------
    tuple of (int, dict)
        The seed and the provenance entries recording it.

    Raises
    ------
    ValueError
        If both or neither of ``seed`` and ``master_seed`` are given, or ``seed`` is not a 32-bit integer.
    TypeError
        If the given argument is not an integer.

    Examples
    --------
    >>> from stochastics.random import derive_seed
    >>> bootstrap_seed(master_seed=12345)[0] == derive_seed(12345, "postprocess:bootstrap")
    True
    >>> bootstrap_seed(seed=17)
    (17, {'seed': 17})
    """
    if (seed is None) == (master_seed is None):
        raise ValueError("Give exactly one of seed (the 32-bit seed of the year draws) and master_seed (derived "
                         f"under the stream {BOOTSTRAP_STREAM!r}); got "
                         + ("both." if seed is not None else "neither."))
    if seed is not None:
        if not _is_integer(seed):
            raise TypeError(f"seed must be an integer; got {seed!r}.")
        if not _INT32_MIN <= int(seed) <= _INT32_MAX:
            raise ValueError(f"seed must be a 32-bit integer; got {seed!r}.")
        return int(seed), {"seed": int(seed)}
    if not _is_integer(master_seed):
        raise TypeError(f"master_seed must be an integer; got {master_seed!r}.")
    derived = derive_seed(int(master_seed), BOOTSTRAP_STREAM)
    return derived, {"seed": derived, "master_seed": int(master_seed), "seed_stream": BOOTSTRAP_STREAM}


def draw_years(seed: int, replicates: int, years: int) -> np.ndarray:
    """Draw the year positions of every replicate: one ``MersenneTwister(seed)`` stream, replicate then year.

    Parameters
    ----------
    seed : int
        The 32-bit seed.
    replicates : int
        The number of replicates (positive).
    years : int
        The number of complete years ``n`` (positive).

    Returns
    -------
    numpy.ndarray
        The int64 positions, shape ``(replicates, years)``.

    Raises
    ------
    ValueError
        If a count is not positive or the seed is not a 32-bit integer.

    Examples
    --------
    >>> draw_years(97531, 2, 4).shape
    (2, 4)
    """
    if not _INT32_MIN <= int(seed) <= _INT32_MAX:
        raise ValueError(f"seed must be a 32-bit integer; got {seed!r}.")
    if int(replicates) < 1 or int(years) < 1:
        raise ValueError("replicates and years must be positive.")
    stream = MersenneTwister(int(seed))
    return stream.next_ints(np.full(int(replicates) * int(years), int(years), dtype=np.int64)).reshape(
        int(replicates), int(years)).astype(np.int64)


@dataclass(frozen=True, eq=False)
class BootstrapResult:
    """The replicates and bands of a year-block bootstrap of one target.

    Parameters
    ----------
    target : str
        The target id.
    levels : numpy.ndarray
        The level grid.
    aeps : numpy.ndarray
        The AEP grid.
    level : float
        The two-sided band level.
    draws : numpy.ndarray
        The year positions of each replicate, shape ``(replicates, n)``.
    multiplicities : numpy.ndarray
        ``m_y`` of each replicate, shape ``(replicates, n)``.
    rates : numpy.ndarray
        Each replicate's annualizing rate (NaN for annual maxima).
    aep_at_level : numpy.ndarray
        The replicate AEPs at the levels, shape ``(replicates, levels)``.
    level_at_aep : numpy.ndarray
        The replicate levels at the AEPs, shape ``(replicates, aeps)``.
    mean_aep : numpy.ndarray
        The replicate mean AEP at each level.
    mean_level : numpy.ndarray
        The replicate mean level at each AEP.
    lower, upper : numpy.ndarray
        The raw percentile limits at each AEP.
    lower_enforced, upper_enforced : numpy.ndarray
        The enforced limits.
    support_failure_fraction : numpy.ndarray
        The share of replicates reading the empty-year atom at each AEP.
    provenance : dict
        The seed, rate policy, replicate count and fingerprints.
    """

    target: str
    levels: np.ndarray
    aeps: np.ndarray
    level: float
    draws: np.ndarray = field(repr=False)
    multiplicities: np.ndarray = field(repr=False)
    rates: np.ndarray = field(repr=False)
    aep_at_level: np.ndarray = field(repr=False)
    level_at_aep: np.ndarray = field(repr=False)
    mean_aep: np.ndarray
    mean_level: np.ndarray
    lower: np.ndarray
    upper: np.ndarray
    lower_enforced: np.ndarray
    upper_enforced: np.ndarray
    support_failure_fraction: np.ndarray
    provenance: dict[str, Any] = field(default_factory=dict)


def _all_finite(rows: np.ndarray) -> bool:
    """Return whether a replicate matrix has rows, columns and only finite entries (the one-call column forms)."""
    return rows.shape[0] > 0 and rows.shape[1] > 0 and bool(np.isfinite(rows).all())


def _column_bands(rows: np.ndarray, tail: float) -> tuple[np.ndarray, np.ndarray]:
    """Return the per-column ``Statistics.Percentile`` at ``tail`` and ``1 - tail``.

    With every entry finite one ``Statistics.ColumnPercentiles`` call gives the per-column values bit for bit; a
    non-finite entry keeps the per-column calls, which sort it in where the column form would exclude it.
    """
    if _all_finite(rows):
        (lower, upper), _ = column_percentiles(rows, [tail, 1.0 - tail])
        return lower, upper
    return (np.array([numerics_percentile(rows[:, j], tail) for j in range(rows.shape[1])]),
            np.array([numerics_percentile(rows[:, j], 1.0 - tail) for j in range(rows.shape[1])]))


def _column_means(rows: np.ndarray) -> np.ndarray:
    """Return the per-column ``Statistics.Mean``: one ``Statistics.ColumnMeans`` call when every entry is finite."""
    if _all_finite(rows):
        return column_means(rows)[0]
    return np.array([numerics_mean(rows[:, j]) for j in range(rows.shape[1])])


def _sha256(array: np.ndarray, dtype: str) -> str:
    """Return the SHA-256 of an array's little-endian bytes."""
    return hashlib.sha256(np.ascontiguousarray(array, dtype=dtype).tobytes()).hexdigest()


def year_block_bootstrap(table: EventTable, measure: Any, catalog_years: CatalogYears, *, levels: Any, aeps: Any,
                         seed: int | None = None, master_seed: int | None = None, n_replicates: int = 1000, rate_policy: str = "record-count",
                         target: str | int = 0, realization: int = 0, level: float = 0.90) -> BootstrapResult:
    """Run the year-block bootstrap of one target by reweighting its events.

    Parameters
    ----------
    table : stochastics.postprocess.table.EventTable
        The events (``block_id`` or catalog ``storm_id`` locate each event's year).
    measure : object
        The measure (stratified with the Poisson link, enumerated pairs, Poisson events or annual maximum).
    catalog_years : stochastics.postprocess.table.CatalogYears
        The complete observed-year universe.
    levels, aeps : array_like
        The grids.
    seed : int, optional
        The 32-bit seed of the year draws, used as given (pass this or ``master_seed``).
    master_seed : int, optional
        The run's master seed; the seed of the year draws is then
        ``derive_seed(master_seed, "postprocess:bootstrap")`` (pass this or ``seed``).
    n_replicates : int, default 1000
        The number of replicates; prefix-consistent for a fixed seed.
    rate_policy : {"record-count", "scale-catalog-rate"}, optional
        Recorded rate policy.
    target : str or int, default 0
        The target.
    realization : int, default 0
        The realization read.
    level : float, default 0.90
        The two-sided band level in (0, 1).

    Returns
    -------
    BootstrapResult
        The replicates and bands. ``provenance`` records ``seed``, and for a derived seed also ``master_seed``
        and ``seed_stream``.

    Raises
    ------
    ValueError
        If both or neither of ``seed`` and ``master_seed`` are given, the seed is not a 32-bit integer, the policy
        or level is invalid, or the table cannot be reweighted (see ``ReplicateContext.build``).
    TypeError
        If ``seed`` or ``master_seed`` is not an integer.
    """
    draw_seed, seed_provenance = bootstrap_seed(seed, master_seed)
    if rate_policy not in RATE_POLICIES:
        raise ValueError(f"rate_policy must be one of {RATE_POLICIES}; got {rate_policy!r}.")
    if not 0.0 < float(level) < 1.0:
        raise ValueError(f"level must lie in (0, 1); got {level!r}.")
    context = ReplicateContext.build(table, measure, catalog_years, target, realization)
    level_grid = np.asarray(levels, dtype=np.float64)
    aep_grid = np.asarray(aeps, dtype=np.float64)
    n = catalog_years.count
    draws = draw_years(draw_seed, n_replicates, n)
    multiplicities = np.stack([np.bincount(row, minlength=n) for row in draws]).astype(np.int64)
    count = draws.shape[0]
    aep_rows = np.empty((count, level_grid.size))
    level_rows = np.empty((count, aep_grid.size))
    rates = np.empty(count)
    atoms = np.zeros((count, aep_grid.size), dtype=bool)
    ceiling = 0.0
    # Probe below every routed maximum to count signed and zero responses as observed years.
    # For a nonnegative event measure the zero-depth atom remains the occurrence boundary.
    boundary = 0.0
    if context.years and context.routed.any():
        boundary = math.nextafter(float(context.values[context.routed].min()), -math.inf)
    probes = np.r_[level_grid, boundary]
    for b in range(count):
        probabilities, level_rows[b], rates[b], top = replicate_read(context, multiplicities[b], n, probes,
                                                                     aep_grid, cell_atoms=True)
        aep_rows[b] = probabilities[:-1]
        ceiling = max(ceiling, top)
        atoms[b] = aep_grid >= probabilities[-1]
    tail = (1.0 - float(level)) / 2.0
    lower, upper = _column_bands(level_rows, tail)
    lower_enforced, upper_enforced = enforce_limits(aep_grid, lower, upper, ceiling)
    name = table.targets[table.target_column(target)]
    provenance = {"uncertainty_method": "year-block-bootstrap", **seed_provenance, "n_replicates": count,
                  "rate_policy": rate_policy, "measure": getattr(measure, "name", ""), "inversion": "atom",
                  "blocks_sha256": _sha256(context.blocks, "<i8"), "seeds_sha256": _sha256(draws, "<i8"),
                  "catalog_year_universe_sha256": _sha256(catalog_years.years, "<i8")}
    return BootstrapResult(target=name, levels=level_grid, aeps=aep_grid, level=float(level), draws=draws,
                           multiplicities=multiplicities, rates=rates, aep_at_level=aep_rows, level_at_aep=level_rows,
                           mean_aep=_column_means(aep_rows), mean_level=_column_means(level_rows),
                           lower=lower, upper=upper, lower_enforced=lower_enforced, upper_enforced=upper_enforced,
                           support_failure_fraction=atoms.mean(axis=0) if count else np.zeros(aep_grid.size),
                           provenance=provenance)
