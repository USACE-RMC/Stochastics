"""Annual exceedance from events sampled inside enumerated cells (the water-year cell estimator).

A synthetic year of a per-year SST draws one record water year ``W`` (its initial conditions), then a Poisson
number of events, each independent given ``W``. Enumerating ``W`` as cells removes that draw from the
simulation noise, and the annual exceedance is

.. math::

    P(M > q) = \\sum_c m_c \\left[1 - e^{-\\Lambda_c(q)}\\right], \\qquad
    \\Lambda_c(q) = \\lambda_c \\, P(X > q \\mid c),

with cell masses ``m_c`` (``1/45`` for 45 record water years). Inside a cell the event law may be sampled under
any proposal: strata ``s`` with known target masses ``pi_cs``, and within a stratum events with relative
likelihood ratios ``w_e`` (unit weights for plain stratified sampling). The event exceedance of a cell is
estimated by the stratified, self-normalized share

.. math::

    \\hat P_c(q) = \\sum_s \\pi_{cs} \\frac{\\sum_{e \\in s} w_e \\, 1(x_e > q)}{\\sum_{e \\in s} w_e},

and its variance by the delta method, ``n/(n-1) sum w^2 (1 - P_hat)^2 / (sum w)^2`` per stratum. When the weights
are exact likelihood ratios of two normalized laws (their mean under the proposal is one), the ordinary estimator
``P_hat = (1/n) sum_e w_e 1(x_e > q)`` (``normalization="ordinary"``) is unbiased for each cell's event
exceedance, without the ``O(1/n)`` bias of the self-normalized share, and its variance is the sample variance of
``w 1(x > q)`` over ``n``. The link ``1 - exp(-Lambda)`` is concave, so even unbiased cell estimates give an annual
estimate that runs low by about ``0.5 exp(-Lambda) Var(Lambda_hat)``; that second-order term is returned beside every
estimate. It describes the link only: under the self-normalized estimator the share's own ``O(1/n)`` ratio bias,
which can be larger and of either sign at small stratum sizes, is not included, so the term corrects the ordinary
estimator and only flags budgets for the self-normalized one. Year weights are never formed, so the estimator does
not suffer the collapse of products of about 36 event weights a year.

Under the annual count law (one event a year, the parametric annual-maximum layout) the link is the identity:
``P = sum_c m_c P_c``. Cells may also be grouped: the members of a group are exchangeable Monte Carlo draws of one
enumerated cell (fragility pseudo-years: one capacity draw shared by the member's events), and the group's
standard error is the spread of its members.

No native runtime is loaded; everything is NumPy.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np

from stochastics.random import generator

if TYPE_CHECKING:
    from numpy.typing import ArrayLike

__all__ = [
    "CELL_WARNING_DEGENERATE",
    "CELL_WARNING_DOMINANT",
    "CELL_WARNING_EMPTY",
    "COUNT_LAWS",
    "NORMALIZATIONS",
    "POISSON_CHECK_STREAM",
    "CellEstimate",
    "cell_diagnostics",
    "estimate_cells",
    "poisson_product_check",
    "stratum_diagnostics",
]

COUNT_LAWS = ("poisson", "annual")
"""The count laws: Poisson events a year (link ``1 - exp(-Lambda)``) or one event a year (identity link)."""

NORMALIZATIONS = ("self-normalized", "ordinary")
"""The within-stratum estimators: the self-normalized share (relative weights) or the ordinary mean (exact ratios)."""

CELL_WARNING_DEGENERATE = 1
"""Diagnostic bit: the Kish ESS is below 5 % of the events (weight degeneracy)."""
CELL_WARNING_DOMINANT = 2
"""Diagnostic bit: one event carries more than 10 % of the weight, and more than twice an equal share."""
CELL_WARNING_EMPTY = 4
"""Diagnostic bit: the cell (or stratum) has no events or no positive weight."""

POISSON_CHECK_STREAM = "CellEstimate:PoissonCheck"
"""The random stream of ``poisson_product_check`` (a package diagnostic, never a recipe stream)."""

_DEGENERATE_RATIO = 0.05
_DOMINANT_SHARE = 0.1
_MASS_TOLERANCE = 1e-12


@dataclass(frozen=True)
class CellEstimate:
    """The annual exceedance curve of the cell estimator and its diagnostics.

    Parameters
    ----------
    levels : numpy.ndarray
        The response levels (strict exceedance), shape ``(L,)``.
    probability : numpy.ndarray
        The plug-in annual exceedance probability at each level.
    standard_error : numpy.ndarray
        The delta-method standard error (the member spread for grouped cells).
    plugin_correction : numpy.ndarray
        The second-order plug-in correction ``sum_c m_c 0.5 exp(-Lambda_c) lambda_c^2 Var(P_c)``, the bias of the
        concave Poisson link; adding it to an ordinary estimate gives the bias-corrected estimate. A self-normalized
        estimate also carries the shares' ``O(1/n)`` ratio bias, which this term does not include. Zero under the
        annual count law.
    relative_plugin_correction : numpy.ndarray
        The correction over the estimate (NaN where the estimate is zero).
    cell_probability : numpy.ndarray
        The estimated event exceedance of each cell, shape ``(C, L)``.
    cell_variance : numpy.ndarray
        Its delta-method variance, shape ``(C, L)``.
    ess_annual : numpy.ndarray
        The effective number of independent synthetic years, ``P (1 - P) / SE^2`` (NaN where ``P`` is 0 or 1 or
        the standard error is zero).
    ess_event : numpy.ndarray
        The Kish effective size of the exceeding events' target-measure contributions.
    count_law : str
        ``"poisson"`` or ``"annual"``.
    """

    levels: np.ndarray
    probability: np.ndarray
    standard_error: np.ndarray
    plugin_correction: np.ndarray
    relative_plugin_correction: np.ndarray
    cell_probability: np.ndarray
    cell_variance: np.ndarray
    ess_annual: np.ndarray
    ess_event: np.ndarray
    count_law: str


@dataclass(frozen=True)
class _Prepared:
    """Checked inputs shared by the estimator and the product check."""

    cells: np.ndarray
    strata: np.ndarray
    values: np.ndarray
    weights: np.ndarray
    levels: np.ndarray
    cell_masses: np.ndarray
    stratum_masses: np.ndarray
    rates: np.ndarray | None
    count_law: str


def _relative_weights(logs: np.ndarray, cells: np.ndarray, strata: np.ndarray,
                      base: np.ndarray | None = None) -> np.ndarray:
    """Exponentiate relative weights with a separate origin in every cell and stratum."""
    if base is not None:
        if not logs.any():
            return base
        with np.errstate(divide="ignore"):
            logs = np.log(base) + logs
    if not logs.size:
        return np.empty(0)
    _, groups = np.unique(np.stack((cells, strata)), axis=1, return_inverse=True)
    groups = groups.ravel()
    peak = np.full(int(groups.max()) + 1, -np.inf)
    np.maximum.at(peak, groups, logs)
    # A zero-mass group stays zero. estimate_cells checks groups of positive target mass.
    peak[peak == -np.inf] = 0.
    return np.exp(logs - peak[groups])


def estimate_cells(cells: ArrayLike, values: ArrayLike, levels: ArrayLike, *, weights: ArrayLike | None = None,
                   strata: ArrayLike | None = None, stratum_masses: ArrayLike | None = None,
                   cell_masses: ArrayLike | None = None, rate: ArrayLike | None = None, count_law: str = "poisson",
                   groups: ArrayLike | None = None, normalization: str = "self-normalized") -> CellEstimate:
    """Estimate the annual exceedance curve from events sampled inside enumerated cells.

    Parameters
    ----------
    cells : array_like
        The cell of each event, integers ``0 .. C-1``.
    values : array_like
        The finite response of each event.
    levels : array_like
        Finite response levels (strict exceedance).
    weights : array_like, optional
        Finite non-negative relative likelihood ratios of the events within their stratum (default 1). Only
        ratios within one stratum of one cell matter; each stratum is self-normalized.
    strata : array_like, optional
        The stratum of each event, integers ``0 .. S-1`` (default: one stratum).
    stratum_masses : array_like, optional
        The target masses ``pi_s`` of the strata, shape ``(S,)`` shared by all cells or ``(C, S)``; each row sums
        to one. Required with ``strata``.
    cell_masses : array_like, optional
        The cell masses ``m_c``, summing to one (default: equal masses over ``max(cells) + 1`` cells).
    rate : float or array_like, optional
        The Poisson event rate of each cell (scalar or shape ``(C,)``); required under the Poisson law and refused
        under the annual law.
    count_law : {"poisson", "annual"}, default "poisson"
        Poisson events a year, or one event a year.
    groups : array_like, optional
        A group id for each cell. Members of a group of two or more are exchangeable Monte Carlo draws of equal
        mass (for example fragility pseudo-years); the group's error is the spread of its members' annual
        probabilities. Cells in one-member groups keep the delta-method error.
    normalization : {"self-normalized", "ordinary"}, default "self-normalized"
        The within-stratum estimator. ``self-normalized`` reads relative weights (only their ratios within a stratum
        matter); ``ordinary`` reads exact likelihood ratios to the stratum's target law, whose mean under the
        proposal is one, and is unbiased.

    Returns
    -------
    CellEstimate
        The curve, its standard error, the plug-in correction and the effective sizes.

    Raises
    ------
    ValueError
        If an argument is malformed, a positive-mass cell or stratum has fewer than two events, or the weights of
        a positive-mass stratum do not have a positive sum.

    Examples
    --------
    >>> import numpy as np
    >>> estimate = estimate_cells(np.array([0, 0, 1, 1]), np.array([0.0, 3.0, 3.0, 3.0]), np.array([1.0]),
    ...                           count_law="annual")
    >>> float(estimate.probability[0])
    0.75
    """
    if normalization not in NORMALIZATIONS:
        raise ValueError(f"normalization must be one of {NORMALIZATIONS}; got {normalization!r}.")
    ordinary = normalization == "ordinary"
    prepared = _prepare(cells, values, levels, weights, strata, stratum_masses, cell_masses, rate, count_law,
                        ordinary)
    n_cells, n_strata = prepared.stratum_masses.shape
    n_levels = prepared.levels.size
    key = prepared.cells * n_strata + prepared.strata
    slots = n_cells * n_strata
    counts = np.bincount(key, minlength=slots).astype(np.float64)
    w = prepared.weights
    if not ordinary and w.size:
        # Only ratios within a stratum matter: scale each stratum's weights by the power of two that brings its
        # largest into [0.5, 1). The scaling is exact, so the sums, squares and shares keep their bits for weights
        # of any ordinary size, and weights far from one (a log-weight shift of hundreds) cannot overflow or
        # underflow their squares.
        peak = np.zeros(slots)
        np.maximum.at(peak, key, w)
        w = np.ldexp(w, -np.frexp(peak)[1][key])
    denominator = counts if ordinary else np.bincount(key, weights=w, minlength=slots)
    masses = prepared.stratum_masses.reshape(-1)
    active = (masses > 0.0) & (np.repeat(prepared.cell_masses, n_strata) > 0.0)
    # The ordinary mean divides by the events, the self-normalized share by the weights' sum.
    safe_sum = np.where(active, denominator, 1.0)
    inflation = np.where(active & (counts > 1.0), counts / np.maximum(counts - 1.0, 1.0), 0.0)

    cell_probability = np.zeros((n_cells, n_levels))
    cell_error = np.zeros((n_cells, n_levels))
    contribution = np.where(active, masses, 0.0)[key] * prepared.cell_masses[prepared.cells] * w / safe_sum[key]
    ess_event = np.empty(n_levels)
    for j, level in enumerate(prepared.levels):
        exceed = prepared.values > level
        hits = w * exceed
        hit = np.bincount(key, weights=hits, minlength=slots)
        share = np.where(active, hit / safe_sum, 0.0)
        if ordinary:
            # The unscaled sum can overflow even though its mean is at most the largest hit.
            overflow = np.isinf(share)
            if np.any(overflow):
                peak = np.zeros(slots)
                np.maximum.at(peak, key, hits)
                selected = overflow[key]
                scaled = hits[selected] / peak[key[selected]]
                total = np.bincount(key[selected], weights=scaled, minlength=slots)
                share[overflow] = peak[overflow] * (total[overflow] / counts[overflow])
            residual = np.where(active[key], hits - share[key], 0.0)
            # Remove the rounding error in the center, e.g. two adjacent floats have no representable midpoint.
            residual -= np.bincount(key, weights=residual / safe_sum[key], minlength=slots)[key]
        else:
            # A probability near one can round to one. Sum its complement directly.
            miss = np.bincount(key, weights=w * ~exceed, minlength=slots)
            residual = w * np.where(exceed, (miss / safe_sum)[key], -share[key])
        # Center before squaring. Keep the norm in SE units even if its square cannot be represented.
        error = np.zeros(slots)
        np.hypot.at(error, key, residual / safe_sum[key])
        error *= np.sqrt(inflation)
        cell_probability[:, j] = (masses * share).reshape(n_cells, n_strata).sum(axis=1)
        cell_error[:, j] = np.hypot.reduce((masses * error).reshape(n_cells, n_strata), axis=1)
        exceeding = contribution[exceed]
        # Replicates can have hits only in zero-mass strata. Scale positive contributions before
        # squaring so even a single very small hit retains its effective size of one.
        largest = exceeding.max(initial=0.0)
        if largest > 0.0:
            exceeding /= largest
            ess_event[j] = exceeding.sum() ** 2 / np.dot(exceeding, exceeding)
        else:
            ess_event[j] = 0.0

    with np.errstate(over="ignore", under="ignore"):
        cell_variance = cell_error * cell_error
        if prepared.count_law == "poisson":
            rates = prepared.rates[:, None]
            intensity = rates * cell_probability
            annual = -np.expm1(-intensity)
            annual_error = (np.exp(-intensity) * rates) * cell_error
            half = (np.exp(-0.5 * intensity) * rates) * cell_error
            correction = prepared.cell_masses @ (0.5 * half * half)
        else:
            annual = cell_probability
            annual_error = cell_error
            correction = np.zeros(n_levels)

    probability = prepared.cell_masses @ annual
    standard_error = _combined_error(annual, annual_error, prepared.cell_masses, groups, n_cells)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        relative = np.where(probability > 0.0, correction / probability, math.nan)
        interior = (probability > 0.0) & (probability < 1.0) & (standard_error > 0.0)
        ess_annual = np.where(interior, (probability * (1.0 - probability) / standard_error) / standard_error,
                              math.nan)
    return CellEstimate(levels=prepared.levels.copy(), probability=probability, standard_error=standard_error,
                        plugin_correction=correction, relative_plugin_correction=relative,
                        cell_probability=cell_probability, cell_variance=cell_variance, ess_annual=ess_annual,
                        ess_event=ess_event, count_law=prepared.count_law)


def poisson_product_check(cells: ArrayLike, values: ArrayLike, levels: ArrayLike, *, rate: ArrayLike,
                          weights: ArrayLike | None = None, strata: ArrayLike | None = None,
                          stratum_masses: ArrayLike | None = None, cell_masses: ArrayLike | None = None,
                          seed: int) -> np.ndarray:
    """Return an unbiased cross-check of the Poisson-law cell estimate (the Poisson product estimator).

    Inside each cell, each stratum's events are permuted, and draw ``j`` takes the ``j``-th event of every
    stratum: ``Y_j = sum_s pi_s w_e 1(x_e > q)`` estimates ``P_c(q)`` without bias, the weights being exact
    likelihood ratios (mean one under the proposal; they are not renormalized, which would make ``Y_j`` a ratio
    estimator). The cell then reads a number of pseudo-years fixed before any count is drawn,
    ``K = max(1, floor(D / lambda_c))`` for ``D`` draws; each takes ``N ~ Poisson(lambda_c)`` distinct draws
    chosen at random, and ``1 - prod_j (1 - Y_j)`` has expectation ``1 - (1 - P_c)^N``, whose Poisson mean is
    exactly ``1 - exp(-lambda_c P_c)``. Pseudo-years may share draws, which correlates them without biasing their
    mean. So, unlike the plug-in, the check is unbiased whenever the weights are exact likelihood ratios. Resampling years from the weighted events would only
    reproduce the plug-in, so that is not done. The check is noisier than the estimator and is for validation
    runs only.

    Parameters
    ----------
    cells : array_like
        The cell of each event, as in ``estimate_cells``.
    values : array_like
        The finite response of each event.
    levels : array_like
        Finite response levels (strict exceedance).
    rate : float or array_like
        The Poisson event rate of each cell.
    weights : array_like, optional
        Exact likelihood ratios of the events within their stratum (default 1); the check is unbiased only when
        they are exact.
    strata : array_like, optional
        The stratum of each event.
    stratum_masses : array_like, optional
        The target stratum masses, as in ``estimate_cells``.
    cell_masses : array_like, optional
        The cell masses, as in ``estimate_cells``.
    seed : int
        The master seed of the ``CellEstimate:PoissonCheck`` stream.

    Returns
    -------
    numpy.ndarray
        The checked annual exceedance at each level.

    Raises
    ------
    ValueError
        As ``estimate_cells``, or if a cell holds fewer draws per stratum than ``lambda + 7 sqrt(lambda) + 7``
        (a pseudo-year's Poisson count could then exceed them).
    """
    prepared = _prepare(cells, values, levels, weights, strata, stratum_masses, cell_masses, rate, "poisson")
    rng = generator(int(seed), POISSON_CHECK_STREAM)
    n_cells, n_strata = prepared.stratum_masses.shape
    result = np.zeros(prepared.levels.size)
    exceed_all = prepared.values[:, None] > prepared.levels[None, :]
    for c in range(n_cells):
        if prepared.cell_masses[c] <= 0.0:
            continue
        in_cell = prepared.cells == c
        columns = []
        for s in range(n_strata):
            pi = prepared.stratum_masses[c, s]
            if pi <= 0.0:
                continue
            members = np.flatnonzero(in_cell & (prepared.strata == s))
            members = members[rng.permutation(members.size)]
            w = prepared.weights[members]
            columns.append(pi * w[:, None] * exceed_all[members])
        draws = min(column.shape[0] for column in columns)
        rate = float(prepared.rates[c])
        needed = rate + 7.0 * math.sqrt(rate) + 7.0
        if draws < needed:
            # A Poisson count above lambda + 7 sqrt(lambda) + 7 has probability below about 1e-12; fewer draws than that
            # would make the check fail at random seeds.
            raise ValueError(f"cell {c} holds {draws} draws per stratum, too few for its Poisson rate {rate:g}: the "
                             f"check needs at least {math.ceil(needed)}.")
        y = sum(column[:draws] for column in columns)
        years = max(1, int(draws / rate))
        factors = np.empty((years, prepared.levels.size))
        for k in range(years):
            n = int(rng.poisson(rate))
            if n > draws:
                raise ValueError(f"cell {c} holds {draws} draws, fewer than a pseudo-year's Poisson count of {n}.")
            factors[k] = np.prod(1.0 - y[rng.choice(draws, size=n, replace=False)], axis=0)
        result += prepared.cell_masses[c] * (1.0 - factors.mean(axis=0))
    return result


def cell_diagnostics(cells: ArrayLike, weights: ArrayLike, *,
                     strata: ArrayLike | None = None) -> dict[str, np.ndarray]:
    """Return the weight diagnostics of each cell, of each cell and stratum, and of the run.

    Parameters
    ----------
    cells : array_like
        The cell of each event, integers ``0 .. C-1``.
    weights : array_like
        The finite non-negative relative weights of the events.
    strata : array_like, optional
        The stratum of each event; when given, a row is added for each cell and stratum.

    Returns
    -------
    dict
        Columns ``cell`` (-1 for the run), ``stratum`` (-1 for a whole cell or the run), ``events``,
        ``weight_sum``, ``ess`` (Kish), ``ess_ratio`` (ess over events), ``max_weight_share`` and ``warning``
        (``CELL_WARNING_*`` bits).

    Raises
    ------
    ValueError
        If the arrays are malformed.
    """
    cell = _integers(cells, "cells")
    w = np.asarray(weights, dtype=np.float64)
    if w.shape != cell.shape or not bool(np.all(np.isfinite(w) & (w >= 0.0))):
        raise ValueError("weights must be finite, non-negative and match cells.")
    stratum = None if strata is None else _integers(strata, "strata")
    if stratum is not None and stratum.shape != cell.shape:
        raise ValueError("strata must match cells.")
    rows: list[tuple[int, int, np.ndarray]] = []
    for c in range(int(cell.max()) + 1 if cell.size else 0):
        members = np.flatnonzero(cell == c)
        rows.append((c, -1, w[members]))
        if stratum is not None:
            for s in np.unique(stratum[members]).tolist():
                rows.append((c, int(s), w[members[stratum[members] == s]]))
    rows.append((-1, -1, w))
    return _diagnostic_rows(rows)


def stratum_diagnostics(weights: ArrayLike, strata: ArrayLike, *,
                        stratum_count: int | None = None) -> dict[str, np.ndarray]:
    """Return the weight diagnostics of each stratum and of the run, for a design without cells.

    The fixed-quota magnitude designs (the rainfall- and volume-frequency recipes) stratify the events over
    magnitude bins and lay no pseudo-year cells, so every row carries ``cell = -1``: one row for each stratum in
    ascending order (``stratum`` the bin), then the run row (``stratum = -1``). The columns and warning bits are those
    of ``cell_diagnostics``. Inside a stratum the Kish size measures how unequal the within-bin weights are (equal
    weights give the event count); on the run row it measures how far the allocation departs from proportional
    sampling.

    Parameters
    ----------
    weights : array_like
        The finite non-negative relative weights of the events.
    strata : array_like
        The stratum of each event, integers ``0 .. S-1``.
    stratum_count : int, optional
        The declared strata ``S``; strata without events then get a row flagged empty (default ``max(strata) + 1``).

    Returns
    -------
    dict
        Columns ``cell`` (always -1), ``stratum`` (-1 for the run), ``events``, ``weight_sum``, ``ess``,
        ``ess_ratio``, ``max_weight_share`` and ``warning``.

    Raises
    ------
    ValueError
        If the arrays are malformed or a stratum lies at or above ``stratum_count``.

    Examples
    --------
    >>> columns = stratum_diagnostics([0.25, 0.25, 0.25, 0.25], [0, 0, 1, 1])
    >>> columns["stratum"].tolist(), columns["ess"].tolist()
    ([0, 1, -1], [2.0, 2.0, 4.0])
    """
    stratum = _integers(strata, "strata")
    w = np.asarray(weights, dtype=np.float64)
    if w.shape != stratum.shape or not bool(np.all(np.isfinite(w) & (w >= 0.0))):
        raise ValueError("weights must be finite, non-negative and match strata.")
    present = int(stratum.max()) + 1 if stratum.size else 0
    if stratum_count is None:
        count = present
    else:
        if isinstance(stratum_count, bool) or int(stratum_count) != stratum_count or stratum_count < 0:
            raise ValueError(f"stratum_count must be a non-negative integer; got {stratum_count!r}.")
        count = int(stratum_count)
        if present > count:
            raise ValueError(f"strata reach {present - 1}, beyond stratum_count {count}.")
    rows = [(-1, s, w[stratum == s]) for s in range(count)]
    rows.append((-1, -1, w))
    return _diagnostic_rows(rows)


def _diagnostic_rows(rows: list[tuple[int, int, np.ndarray]]) -> dict[str, np.ndarray]:
    """Return the diagnostics columns of ``(cell, stratum, weights)`` rows, in the given order."""
    table: dict[str, list[Any]] = {k: [] for k in ("cell", "stratum", "events", "weight_sum", "ess", "ess_ratio",
                                                    "max_weight_share", "warning")}
    for c, s, values in rows:
        with np.errstate(over="ignore"):
            total = float(values.sum())
        if total > 0.0:
            scaled = values / values.max()
            scaled_sum = float(scaled.sum())
            ess = scaled_sum ** 2 / float(np.dot(scaled, scaled))
            share = 1.0 / scaled_sum
        else:
            ess, share = 0.0, math.nan
        ratio = ess / values.size if values.size else math.nan
        flag = 0
        if values.size == 0 or total <= 0.0:
            flag |= CELL_WARNING_EMPTY
        else:
            if ratio < _DEGENERATE_RATIO:
                flag |= CELL_WARNING_DEGENERATE
            if share > max(_DOMINANT_SHARE, 2.0 / values.size):
                flag |= CELL_WARNING_DOMINANT
        for name, value in (("cell", c), ("stratum", s), ("events", values.size), ("weight_sum", total),
                            ("ess", ess), ("ess_ratio", ratio), ("max_weight_share", share), ("warning", flag)):
            table[name].append(value)
    integer_columns = ("cell", "stratum", "events", "warning")
    return {k: np.asarray(v, dtype=np.int64 if k in integer_columns else np.float64) for k, v in table.items()}


def _combined_error(annual: np.ndarray, annual_error: np.ndarray, masses: np.ndarray, groups: Any,
                       n_cells: int) -> np.ndarray:
    """Combine the cells' standard errors: delta method for single cells, member spread for Monte Carlo groups."""
    if groups is None:
        return np.hypot.reduce(masses[:, None] * annual_error, axis=0)
    group = _integers(groups, "groups")
    if group.shape != (n_cells,):
        raise ValueError(f"groups must hold one id for each of the {n_cells} cells.")
    total = np.zeros(annual.shape[1])
    for g in np.unique(group).tolist():
        members = np.flatnonzero(group == g)
        if members.size == 1:
            total = np.hypot(total, masses[members[0]] * annual_error[members[0]])
            continue
        if not np.allclose(masses[members], masses[members[0]], rtol=1e-12, atol=0.0):
            raise ValueError(f"groups: the members of group {g} must have equal cell masses.")
        mass = masses[members].sum()
        # Shift by one observation before averaging and take the norm in units of the mean.
        shifted = (annual[members] - annual[members[0]]) / members.size
        centered = shifted - shifted.mean(axis=0)
        error = np.hypot.reduce(centered, axis=0) * math.sqrt(members.size / (members.size - 1))
        total = np.hypot(total, mass * error)
    return total


def _finite(values: np.ndarray, name: str, *, non_negative: bool = False) -> None:
    """Refuse a non-finite (or, optionally, negative) entry, naming its index and value."""
    bad = ~np.isfinite(values)
    if non_negative:
        bad |= values < 0.0
    if bool(np.any(bad)):
        first = int(np.flatnonzero(bad)[0])
        rule = "finite and non-negative" if non_negative else "finite"
        raise ValueError(f"{name} must be {rule}; {name}[{first}] is {float(values[first])!r}.")


def _integers(values: Any, name: str) -> np.ndarray:
    """Return a non-negative integer vector."""
    array = np.asarray(values)
    if array.ndim != 1 or array.dtype.kind not in "iu" or bool(np.any(array < 0)):
        raise ValueError(f"{name} must be a vector of non-negative integers.")
    return array.astype(np.int64, copy=False)


def _prepare(cells: Any, values: Any, levels: Any, weights: Any, strata: Any, stratum_masses: Any,
             cell_masses: Any, rate: Any, count_law: str, ordinary: bool = False) -> _Prepared:
    """Check and normalize the estimator's arguments."""
    if count_law not in COUNT_LAWS:
        raise ValueError(f"count_law must be one of {COUNT_LAWS}; got {count_law!r}.")
    cell = _integers(cells, "cells")
    value = np.asarray(values, dtype=np.float64)
    level = np.asarray(levels, dtype=np.float64)
    if value.shape != cell.shape:
        raise ValueError(f"values must hold one value per event: shape {value.shape} for {cell.size} cells.")
    _finite(value, "values")
    if level.ndim != 1 or level.size == 0 or not bool(np.all(np.isfinite(level))):
        raise ValueError("levels must be a non-empty finite vector.")
    weight = np.ones(cell.size) if weights is None else np.asarray(weights, dtype=np.float64)
    if weight.shape != cell.shape:
        raise ValueError(f"weights must hold one weight per event: shape {weight.shape} for {cell.size} cells.")
    _finite(weight, "weights", non_negative=True)

    if cell_masses is None:
        n_cells = int(cell.max()) + 1 if cell.size else 0
        cell_mass = np.full(n_cells, 1.0 / n_cells) if n_cells else np.zeros(0)
    else:
        cell_mass = np.asarray(cell_masses, dtype=np.float64)
        if cell_mass.ndim != 1 or not bool(np.all(np.isfinite(cell_mass) & (cell_mass >= 0.0))) or \
                abs(float(cell_mass.sum()) - 1.0) > _MASS_TOLERANCE:
            raise ValueError("cell_masses must be finite, non-negative and sum to one.")
        n_cells = cell_mass.size
    if n_cells == 0 or bool(np.any(cell >= n_cells)):
        raise ValueError("cells must index the cell masses.")

    if strata is None:
        if stratum_masses is not None:
            raise ValueError("stratum_masses needs strata.")
        stratum = np.zeros(cell.size, dtype=np.int64)
        stratum_mass = np.ones((n_cells, 1))
    else:
        stratum = _integers(strata, "strata")
        if stratum.shape != cell.shape:
            raise ValueError("strata must match cells.")
        if stratum_masses is None:
            raise ValueError("stratum_masses are required with strata.")
        stratum_mass = np.asarray(stratum_masses, dtype=np.float64)
        if stratum_mass.ndim not in (1, 2):
            raise ValueError(f"stratum_masses must be a vector (S,) or a matrix (C, S); got shape {stratum_mass.shape}.")
        if stratum_mass.ndim == 1:
            stratum_mass = np.broadcast_to(stratum_mass, (n_cells, stratum_mass.size)).copy()
        if stratum_mass.shape[0] != n_cells or not bool(np.all(np.isfinite(stratum_mass) & (stratum_mass >= 0.0))) \
                or bool(np.any(np.abs(stratum_mass.sum(axis=1) - 1.0) > _MASS_TOLERANCE)):
            raise ValueError("stratum_masses must be finite, non-negative rows of one per cell, each summing to one.")
        if bool(np.any(stratum >= stratum_mass.shape[1])):
            raise ValueError("strata must index the stratum masses.")

    if count_law == "poisson":
        if rate is None:
            raise ValueError("rate is required under the Poisson count law.")
        given = np.asarray(rate, dtype=np.float64)
        if given.ndim > 1 or (given.ndim == 1 and given.size != n_cells):
            raise ValueError(f"rate must be a scalar or hold one rate for each of the {n_cells} cells; got shape "
                             f"{given.shape}.")
        rates = np.broadcast_to(given, (n_cells,)).copy()
        bad = np.flatnonzero(~(np.isfinite(rates) & (rates > 0.0)))
        if bad.size:
            raise ValueError(f"rate must be finite and positive; cell {int(bad[0])} has {float(rates[bad[0]])!r}.")
    else:
        if rate is not None:
            raise ValueError("rate is not used under the annual count law; leave it unset.")
        rates = None

    n_strata = stratum_mass.shape[1]
    key = cell * n_strata + stratum
    counts = np.bincount(key, minlength=n_cells * n_strata).reshape(n_cells, n_strata)
    sums = np.bincount(key, weights=weight, minlength=n_cells * n_strata).reshape(n_cells, n_strata)
    for c in range(n_cells):
        if cell_mass[c] <= 0.0:
            continue
        if counts[c].sum() == 0:
            raise ValueError(f"cell {c} has positive mass but no events.")
        for s in range(n_strata):
            if stratum_mass[c, s] > 0.0 and counts[c, s] < 2:
                noun = "event" if counts[c, s] == 1 else "events"
                raise ValueError(f"cell {c}, stratum {s}: a positive-mass stratum needs at least two events; it holds "
                                 f"{int(counts[c, s])} {noun}.")
            if stratum_mass[c, s] > 0.0 and sums[c, s] <= 0.0 and not ordinary:
                raise ValueError(f"cell {c}, stratum {s}: a positive-mass stratum needs a positive weight sum; its "
                                 f"{int(counts[c, s])} events have weight sum 0.")
    return _Prepared(cells=cell, strata=stratum, values=value, weights=weight, levels=level, cell_masses=cell_mass,
                     stratum_masses=stratum_mass, rates=rates, count_law=count_law)
