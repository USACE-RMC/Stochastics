"""The storm-selection and placement arithmetic shared by the analyzer and every sampling design.

The internal ``TranspositionSelectionTables``:
max-normalized cumulative exposure tables, the
strictly-greater cumulative search, and the uniform placement draw, one implementation for the
designs (``stochastics.transposition.designs``) and the analyzer, so the designs and the analyzer
select storms with the same code.

Normalizing the selection weights by their maximum makes every equal-exposure table a run of
exact 1.0 entries whose cumulative sums are exact integers: uniform-exposure selection then
follows the literal uniform index sequence bit for bit, because ``a_i / sum(a)`` is invariant to
the scaling.

A table over the members ``i`` of a stratum is the running sum of ``w_i / max(w)`` with

- ``w_i = 1 / Y_i`` (the plain table; ``Y_i`` the storm's exposure years),
- ``w_i = m_i / Y_i`` (the multiset table of the year-block bootstrap; ``m_i`` the storm's
  multiplicity, a zero contributing a flat segment the search never selects),
- ``w_i = (1 / Y_i) * r_i`` (the conditional-ratio table of the enumerated-depth design; ``r_i``
  the member's in-band pair share), or
- ``w_i = (m_i / Y_i) * r_i`` (both),

and, on a selection-weighted catalog (``StormCatalog.with_selection_weights``), the storm's
selection weight ``s_i`` multiplying the exposure term right after the division,
``w_i = ((m_i / Y_i) * s_i) * r_i``: a weight of exactly 1 leaves every table bit for bit,
and the tables select storm ``i`` with probability ``a_i s_i / sum(a s)``;

each weight evaluated in that order of operations, the maximum folded from 0 as ``Math.Max``
folds it (NaN-propagating), the division by the maximum applied per term and the sum sequential
in member order. The multiset tables are all zeros when every member has zero multiplicity.
A storm draw is the first member whose cumulative weight strictly exceeds ``u * total``; a
placement draw is ``placements[min(int(u * n), n - 1)]``.
"""

from __future__ import annotations

import bisect
import math
import operator
from collections.abc import Sequence

import numpy as np

from stochastics.catalog.catalog import StormCatalog

__all__ = [
    "build_selection_table",
    "sample_placement",
    "search_cumulative",
]


def _members(catalog: StormCatalog, members: Sequence[int]) -> np.ndarray:
    """Return the member storm indices as int64, checked against the catalog."""
    indices = np.asarray(members)
    if indices.ndim != 1 or (indices.size and indices.dtype.kind not in "iu"):
        raise TypeError("members must be a one-dimensional sequence of storm indices.")
    indices = indices.astype(np.int64, copy=False)
    storm_count = len(catalog.storms)
    if indices.size and (int(indices.min()) < 0 or int(indices.max()) >= storm_count):
        raise ValueError(f"members must be storm indices in [0, {storm_count}).")
    return indices


def build_selection_table(catalog: StormCatalog, members: Sequence[int], *,
                          member_ratios: Sequence[float] | None = None,
                          multiplicities: Sequence[int] | None = None) -> np.ndarray:
    """Build one cumulative selection table over a list of member storms.

    Parameters
    ----------
    catalog : stochastics.catalog.StormCatalog
        The bound catalog (its storms' exposure years give the rates ``1 / Y_i``, times the
        selection weights ``s_i`` of a selection-weighted catalog).
    members : sequence of int
        The storm indices the table selects among, in table order.
    member_ratios : sequence of float, optional
        Per-member conditional ratios in ``(0, 1]``, parallel to ``members`` (the enumerated-depth
        design's ``n_{j,s} / |V_j|``). A ratio of exactly 1 per member reproduces the plain table
        bit for bit.
    multiplicities : sequence of int, optional
        Per-catalog-storm multiplicities, indexed by storm index (not member slot). The identity
        multiset reproduces the table without multiplicities bit for bit.

    Returns
    -------
    numpy.ndarray
        The cumulative relative weights (float64, one per member); the last entry is the total
        (0 when multiplicities are given and every member's is zero).

    Raises
    ------
    TypeError
        If the catalog is not a ``StormCatalog`` or the members are not integers.
    ValueError
        If a member is outside the catalog, the ratios or multiplicities have the wrong length,
        ratios lie outside [0, 1], multiplicities are not whole and non-negative, or rates are non-finite.

    Examples
    --------
    >>> import numpy as np
    >>> from datetime import datetime
    >>> from stochastics.catalog import make_catalog, make_grid, make_storm
    >>> grid = make_grid(0.0, 0.0, 1.0, 1.0, 1, 1, "TEST")
    >>> storms = [make_storm(np.ones((1, 1, 1), np.float32), 0, 0, 1.0, datetime(2000, 1, 1 + i), 0, 0, 1.0, years)
    ...           for i, years in enumerate([40.0, 20.0, 40.0])]
    >>> catalog = make_catalog(grid, storms, 40.0, 72.0, 24.0)
    >>> build_selection_table(catalog, [0, 1, 2]).tolist()
    [0.5, 1.5, 2.0]
    >>> int(search_cumulative([0.5, 1.5, 2.0], 0.25 * 2.0))
    1
    """
    if not isinstance(catalog, StormCatalog):
        raise TypeError(f"catalog must be a StormCatalog; got {type(catalog).__name__}.")
    indices = _members(catalog, members)
    years = np.array([catalog.storms[int(j)].exposure_years for j in indices], dtype=np.float64)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        if multiplicities is None:
            weights = 1.0 / years
        else:
            counts = np.asarray(multiplicities)
            if counts.ndim != 1 or counts.size != len(catalog.storms):
                raise ValueError(f"multiplicities must hold one entry per catalog storm ({len(catalog.storms)}).")
            if counts.dtype.kind not in "iuf" or not np.all(np.isfinite(counts) & (counts >= 0)
                                                               & (counts == np.floor(counts))):
                raise ValueError("multiplicities must be finite non-negative integers.")
            weights = counts[indices].astype(np.float64) / years
        if catalog.has_selection_weights:
            weights = weights * catalog.selection_weights[indices]
        if member_ratios is not None:
            ratios = np.asarray(member_ratios, dtype=np.float64)
            if ratios.shape != indices.shape:
                raise ValueError(f"member_ratios must hold one ratio per member ({indices.size}).")
            if not np.all((ratios >= 0.) & (ratios <= 1.)):
                raise ValueError("member_ratios must lie in [0, 1].")
            weights = weights * ratios
        if not np.all(np.isfinite(weights) & (weights >= 0.)):
            raise ValueError("Storm selection rates must be finite and non-negative.")
        max_rate = float(weights.max(initial=0.))
        if max_rate == 0.:
            if weights.size and multiplicities is None:
                raise ValueError("Storm selection needs a positive rate.")
            return np.zeros(indices.size, dtype=np.float64)
        # np.cumsum along one axis is a sequential running sum: the reference loop, term by term.
        return np.cumsum(weights / max_rate)


def search_cumulative(cumulative: Sequence[float], target: float) -> int:
    """Find the first index whose cumulative weight strictly exceeds a target.

    The reference binary search: the last index when no entry exceeds the target (a target at or
    above the total, or NaN), so a draw of exactly the total stays inside the table.

    Parameters
    ----------
    cumulative : sequence of float
        The non-empty cumulative weights (non-decreasing for a meaningful search).
    target : float
        The draw scaled by the table total, in ``[0, total)``.

    Returns
    -------
    int
        The selected index.

    Raises
    ------
    ValueError
        If the table is empty.
    """
    table = np.asarray(cumulative, dtype=np.float64)
    if table.ndim != 1 or table.size == 0:
        raise ValueError("cumulative must be a non-empty one-dimensional table.")
    return bisect.bisect_right(table, float(target), 0, table.size - 1)


def sample_placement(placements: Sequence[int], uniform: float) -> int:
    """Draw one placement uniformly from a storm's composed placement set.

    ``placements[min(int(uniform * n), n - 1)]``: the literal arithmetic of the analyzer, the
    top-end clamp keeping a draw of exactly 1.0 inside the set.

    Parameters
    ----------
    placements : sequence of int
        The storm's composed valid placements (non-empty).
    uniform : float
        The uniform draw in ``[0, 1)``.

    Returns
    -------
    int
        The selected placement index (a flat grid index).

    Raises
    ------
    ValueError
        If the set is empty, the draw is NaN, or it maps below the first placement
        (int(uniform * n) < 0, any draw at or below -1 / n), where the reference array access fails.
    """
    count = len(placements)
    if count == 0:
        raise ValueError("placements must not be empty.")
    value = float(uniform)
    if math.isnan(value):
        raise ValueError("uniform must not be NaN.")
    scaled = value * count
    position = count - 1 if scaled >= count - 1 else int(scaled)
    if position < 0:
        raise ValueError(f"uniform maps outside the placement set; got {value!r}.")
    return operator.index(placements[position])
