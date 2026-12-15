"""The depth-rank stratification of a storm catalog: contiguous rank strata with exposure-mass shares.

The implementation of ``StormCatalogStratification``. The catalog,
ordered by its source basin-average depth (ascending, ties by catalog index), is split into K
contiguous groups of near-equal size, the remainder going to the upper strata (the deepest
groups). Each stratum's nominal mass is its share of the exposure-rate mass,
``pi_s = sum_{i in s} a_i / sum(a)`` with ``a_i = 1 / exposure_years_i``, accumulated over the
stratum's storms in depth-rank order and normalized by the catalog's exposure sum; the last
stratum absorbs the normalization residual, so the masses sum to 1 exactly. K = 1 is plain
stochastic storm transposition: one stratum of mass 1. On a selection-weighted catalog ``a_i`` is
the selection rate ``a_i s_i`` and the normalizer the selection sum, so the masses are shares of
the law ``q``.

The multiset form is the year-block bootstrap seam: each storm carries a multiplicity (how many
times the resampled catalog holds it); strata sizes count copies, masses weight the exposure
rates by multiplicity, zero-multiplicity storms are excluded (stratum ``-1``), copies of one
storm never split across strata, and a reserve rule hands a stratum off below its quota when the
storms left exactly match the strata still empty, so every stratum receives a storm. The
identity multiset (every multiplicity 1) reproduces the catalog form bit for bit: members,
assignments and masses.

The stratum index doubles as the assembler bin index. The class is an immutable runtime product
of a bound catalog; only the stratum count is configuration.
"""

from __future__ import annotations

import math
import operator
from collections.abc import Sequence

import numpy as np

from stochastics.catalog.catalog import StormCatalog, _divide

__all__ = [
    "StormCatalogStratification",
    "depth_rank_order",
]


def _read_only(array: np.ndarray) -> np.ndarray:
    """Return the array marked read-only."""
    array.flags.writeable = False
    return array


def depth_rank_order(catalog: StormCatalog) -> np.ndarray:
    """Return the catalog's storm indices ordered by source basin-average depth.

    The .NET comparison: depth ascending under ``double.CompareTo`` (NaN below every number,
    negative zero equal to zero), ties broken by the smaller catalog index, a total order.

    Parameters
    ----------
    catalog : stochastics.catalog.StormCatalog
        The catalog.

    Returns
    -------
    numpy.ndarray
        The storm indices in depth-rank order, int64, read-only.

    Raises
    ------
    TypeError
        If the catalog is not a ``StormCatalog``.
    """
    if not isinstance(catalog, StormCatalog):
        raise TypeError(f"catalog must be a StormCatalog; got {type(catalog).__name__}.")
    depths = [storm.source_basin_average_depth for storm in catalog.storms]

    def key(index: int) -> tuple[int, float, int]:
        depth = depths[index]
        return (0, 0.0, index) if math.isnan(depth) else (1, depth, index)

    return _read_only(np.array(sorted(range(len(depths)), key=key), dtype=np.int64))


def _multiplicities(values: Sequence[int], storm_count: int) -> list[int]:
    """Return the multiplicities as Python integers, checking the length and the sign."""
    if values is None:
        raise TypeError("storm_multiplicities cannot be None.")
    try:
        result = [operator.index(value) for value in values]
    except TypeError as error:
        raise TypeError(f"storm_multiplicities must hold integers: {error}") from error
    if len(result) != storm_count:
        raise ValueError(f"The multiplicity list length ({len(result)}) must equal the storm count ({storm_count}).")
    for i, value in enumerate(result):
        if value < 0:
            raise ValueError(f"The multiplicity of storm {i} is negative.")
    return result


class StormCatalogStratification:
    """K contiguous depth-rank strata of a catalog with exposure-mass shares.

    Parameters
    ----------
    catalog : stochastics.catalog.StormCatalog
        The catalog to stratify.
    strata_count : int
        The number of strata K: in ``[1, m]`` for the catalog form, in ``[1, the number of storms
        with positive multiplicity]`` for the multiset form.
    storm_multiplicities : sequence of int, optional
        Per-storm multiplicities, parallel to the catalog storms (non-negative, at least one
        positive). When given, the stratification is the multiset form.

    Raises
    ------
    TypeError
        If the catalog is not a ``StormCatalog`` or a multiplicity is not an integer.
    ValueError
        If the catalog holds no storms, K lies outside its range, or the multiplicity list has the
        wrong length, a negative entry, or no positive entry.

    Examples
    --------
    >>> import numpy as np
    >>> from datetime import datetime
    >>> from stochastics.catalog import make_catalog, make_grid, make_storm
    >>> grid = make_grid(0.0, 0.0, 1.0, 1.0, 1, 1, "TEST")
    >>> storms = [make_storm(np.ones((1, 1, 1), np.float32), 0, 0, 1.0, datetime(2000, 1, 1 + i), 0, 0,
    ...                      depth, 40.0) for i, depth in enumerate([3.0, 1.0, 2.0, 4.0])]
    >>> strata = StormCatalogStratification(make_catalog(grid, storms, 40.0, 72.0, 24.0), 2)
    >>> strata.storms_in_stratum(0).tolist(), strata.storms_in_stratum(1).tolist()
    ([1, 2], [0, 3])
    >>> strata.stratum_masses.tolist()
    [0.5, 0.5]
    """

    def __init__(self, catalog: StormCatalog, strata_count: int,
                 storm_multiplicities: Sequence[int] | None = None) -> None:
        if not isinstance(catalog, StormCatalog):
            raise TypeError(f"catalog must be a StormCatalog; got {type(catalog).__name__}.")
        strata_count = operator.index(strata_count)
        storms = catalog.storms
        storm_count = len(storms)
        if storm_count == 0:
            raise ValueError("The catalog holds no storms, so it has no depth-rank strata.")
        if storm_multiplicities is None:
            if strata_count < 1 or strata_count > storm_count:
                raise ValueError(f"The strata count must lie in [1, {storm_count}].")
            members, stratum_of_storm, masses = self._catalog_form(catalog, strata_count)
        else:
            multiplicities = _multiplicities(storm_multiplicities, storm_count)
            positive_storms = sum(1 for value in multiplicities if value > 0)
            if positive_storms == 0:
                raise ValueError("At least one storm multiplicity must be positive.")
            if strata_count < 1 or strata_count > positive_storms:
                raise ValueError(f"The strata count must lie in [1, {positive_storms}] (the positive-multiplicity "
                                 "storm count).")
            members, stratum_of_storm, masses = self._multiset_form(catalog, strata_count, multiplicities,
                                                                    positive_storms)
        self._strata_count = strata_count
        self._members = tuple(_read_only(np.array(part, dtype=np.int64)) for part in members)
        self._stratum_of_storm = _read_only(np.array(stratum_of_storm, dtype=np.int64))
        self._stratum_masses = _read_only(np.array(masses, dtype=np.float64))

    @staticmethod
    def _catalog_form(catalog: StormCatalog, strata_count: int) -> tuple[list[list[int]], list[int], list[float]]:
        """Partition the catalog: sizes floor(m/K) with the remainder up, masses in rank order."""
        storms = catalog.storms
        storm_count = len(storms)
        order = depth_rank_order(catalog).tolist()
        base_size, remainder = divmod(storm_count, strata_count)
        members: list[list[int]] = []
        stratum_of_storm = [0] * storm_count
        masses = [0.0] * strata_count
        position = 0
        mass_accounted = 0.0
        for s in range(strata_count):
            # The remainder goes to the upper strata: strata at index >= K - remainder carry one extra storm.
            size = base_size + (1 if s >= strata_count - remainder else 0)
            mass = 0.0
            group = order[position:position + size]
            position += size
            for storm in group:
                stratum_of_storm[storm] = s
                mass += catalog.selection_rate(storm)
            members.append(sorted(group))
            masses[s] = _divide(mass, catalog.selection_sum)
            if s < strata_count - 1:
                mass_accounted += masses[s]
        # The last stratum absorbs the normalization residual so the masses sum to 1 exactly.
        masses[strata_count - 1] = 1.0 - mass_accounted
        return (members, stratum_of_storm, masses)

    @staticmethod
    def _multiset_form(catalog: StormCatalog, strata_count: int, multiplicities: list[int],
                       positive_storms: int) -> tuple[list[list[int]], list[int], list[float]]:
        """Partition a storm multiset: whole storms against cumulative copy quotas, with the reserve rule."""
        storms = catalog.storms
        storm_count = len(storms)
        order = depth_rank_order(catalog).tolist()
        total_copies = sum(value for value in multiplicities if value > 0)
        # The multiplicity-weighted exposure total in catalog index order, like the catalog's exposure sum, so the
        # identity multiset's denominator is bit-identical to the catalog form's.
        weighted_exposure_sum = 0.0
        for i in range(storm_count):
            if multiplicities[i] > 0:
                weighted_exposure_sum += (_divide(float(multiplicities[i]), storms[i].exposure_years)
                                          * catalog.selection_weight(i))
        base_size, remainder = divmod(total_copies, strata_count)
        cumulative_quotas = []
        running = 0
        for s in range(strata_count):
            running += base_size + (1 if s >= strata_count - remainder else 0)
            cumulative_quotas.append(running)
        member_lists: list[list[int]] = [[] for _ in range(strata_count)]
        stratum_of_storm = [-1] * storm_count
        masses = [0.0] * strata_count
        stratum = 0
        copies_assigned = 0
        positive_remaining = positive_storms
        for storm in order:
            if multiplicities[storm] == 0:
                continue
            while (stratum < strata_count - 1 and member_lists[stratum]
                   and copies_assigned >= cumulative_quotas[stratum]):
                stratum += 1
            # Reserve one storm for every stratum still ahead: when the storms left exactly match the empty strata
            # ahead, a filled stratum hands off below quota (never triggered by the identity multiset).
            if member_lists[stratum] and positive_remaining == strata_count - 1 - stratum:
                stratum += 1
            member_lists[stratum].append(storm)
            stratum_of_storm[storm] = stratum
            masses[stratum] += (_divide(float(multiplicities[storm]), storms[storm].exposure_years)
                                * catalog.selection_weight(storm))
            copies_assigned += multiplicities[storm]
            positive_remaining -= 1
        mass_accounted = 0.0
        for s in range(strata_count):
            member_lists[s].sort()
            masses[s] = _divide(masses[s], weighted_exposure_sum)
            if s < strata_count - 1:
                mass_accounted += masses[s]
        # The last stratum absorbs the normalization residual so the masses sum to 1 exactly.
        masses[strata_count - 1] = 1.0 - mass_accounted
        return (member_lists, stratum_of_storm, masses)

    @property
    def strata_count(self) -> int:
        """The number of strata K."""
        return self._strata_count

    @property
    def stratum_masses(self) -> np.ndarray:
        """The nominal stratum masses ``pi_s`` (summing to 1 exactly), float64, read-only."""
        return self._stratum_masses

    @property
    def stratum_of_storm(self) -> np.ndarray:
        """The stratum of each catalog storm (``-1`` for a zero multiplicity), int64, read-only."""
        return self._stratum_of_storm

    def storms_in_stratum(self, stratum_index: int) -> np.ndarray:
        """Return one stratum's member storm indices, ascending by catalog index.

        Parameters
        ----------
        stratum_index : int
            The stratum index in ``[0, K)``.

        Returns
        -------
        numpy.ndarray
            The member catalog storm indices, int64, read-only.

        Raises
        ------
        ValueError
            If the index lies outside ``[0, K)``.
        """
        stratum_index = operator.index(stratum_index)
        if stratum_index < 0 or stratum_index >= self._strata_count:
            raise ValueError(f"The stratum index must lie in [0, {self._strata_count}).")
        return self._members[stratum_index]

    def __repr__(self) -> str:
        return f"StormCatalogStratification(strata_count={self._strata_count})"
