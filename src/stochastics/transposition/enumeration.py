"""The exact enumeration of the (storm, placement) transposition measure, in pure Python.

An implementation of ``TranspositionEnumeration``: every composed
valid placement's basin-average depth at multiplier 1, held per storm in depth-sorted CSR
flat arrays, with the per-storm best-placement products of the credible-range diagnostics
sweep and the exceedance-ladder evaluators of the nominal pair measure.

Under the nominal SST composition a pair (j, P) carries probability mass ``w_j / |V_j|`` with
``w_j = a_j / sum(a)`` the exposure-weighted storm selection (``a_j = 1 / Y_j``) and the
placement uniform on the composed set ``V_j``, so the enumerated depths determine exceedance
masses, stratification cuts and a-priori curves exactly, without Monte Carlo.
``TranspositionEnumeration.exceedance_mass`` is the canonical evaluator: per-storm at-or-above
counts through binary searches on the sorted segments, exposure terms ``a_j * count_j / |V_j|``
accumulated in catalog index order, normalized by the catalog's exposure sum. On a
selection-weighted catalog the terms are ``(a_j * s_j) * count_j / |V_j|`` and the normalizer is
the selection sum ``sum(a s)``, so the masses are those of the law ``q_j = a_j s_j / sum(a s)``
(bit for bit the unweighted masses when every ``s_j`` is 1).

Depths are the kernels' ``enumerate_basin_average_depths`` values, bit-identical to the scalar
kernel; the per-storm best depth is the strictly-greater scan in placement order (the first
attainer on ties), taken before sorting. Within a storm's segment the pairs sort by (depth,
placement), a total order: the .NET ``Array.Sort`` is an unstable introsort whose tie order
nothing downstream reads, so this implementation canonicalizes it.

The module also keeps the pooled step-function helpers (``pair_weights``, ``pooled_exceedance``, ``step_exceedance``, ``step_quantile``,
``select_depth_grid``), which serve the a-priori curve scripts; the flat-tail
onset rule moved to ``stochastics.transposition.analyzer.measure_flat_tail_onset`` with the analyzer.

References: Smith, C.H. (in prep.; unpublished, no public reference), Quantifying and extending the credible range of stochastic
storm transposition (the exact a-priori enumeration).
"""

from __future__ import annotations

import math
import operator
from collections.abc import Sequence

import numpy as np

from stochastics._kernels import transposition as _compiled
from stochastics._dotnet.netmath import _net_max, _net_min
from stochastics.catalog.catalog import StormCatalog, _divide
from stochastics.transposition.kernels import ResponseKernels

__all__ = [
    "TranspositionEnumeration",
    "enumerate_depths",
    "pair_weights",
    "pooled_exceedance",
    "select_depth_grid",
    "step_exceedance",
    "step_quantile",
]

_INT32_MAX = 2**31 - 1


def _read_only(array: np.ndarray) -> np.ndarray:
    """Return an array with its write flag cleared."""
    array.flags.writeable = False
    return array


def _sort_segment(depths: np.ndarray, placements: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Sort one storm's pairs by (depth, placement) with NaN depths first, as ``double.CompareTo`` orders them."""
    order = np.lexsort((placements, depths, ~np.isnan(depths)))
    return (depths[order], placements[order])


def _best_pair(depths: np.ndarray, placements: np.ndarray) -> tuple[float, int]:
    """Return the strictly-greater scan's best depth and first-attaining placement (NaN, -1 for no pairs)."""
    if depths.size == 0:
        return (math.nan, -1)
    finite = ~np.isnan(depths)
    if not finite.any():
        return (-math.inf, -1)
    best = float(np.max(depths[finite]))
    if best == -math.inf:
        return (best, -1)
    return (best, int(placements[int(np.flatnonzero(depths == best)[0])]))


def _same_double(first: float, second: float) -> bool:
    """Return whether two doubles are bit-identical, any two NaNs counting as equal."""
    if math.isnan(first) or math.isnan(second):
        return math.isnan(first) and math.isnan(second)
    return np.float64(first).tobytes() == np.float64(second).tobytes()


def _check_enumeration_depths(kernels: ResponseKernels, enumeration: TranspositionEnumeration, name: str) -> None:
    """Raise ``ValueError`` unless the enumeration's depths are the prepared kernels' at spot pairs.

    Per storm, the shallowest and deepest sorted pairs and the best pair are re-evaluated with
    ``basin_average_depth`` (bit-identical to the sweep): a sweep over other weights or another
    climatology with the same placement sets disagrees there.
    """
    offsets = enumeration.segment_offsets
    depths = enumeration.sorted_depths
    placements = enumeration.sorted_placements
    for j in range(len(kernels.catalog.storms)):
        start, stop = int(offsets[j]), int(offsets[j + 1])
        if stop == start:
            continue
        pairs = [(int(placements[start]), float(depths[start])), (int(placements[stop - 1]), float(depths[stop - 1]))]
        best = int(enumeration.per_storm_best_placements[j])
        if best >= 0:
            pairs.append((best, float(enumeration.per_storm_best_depths[j])))
        for placement, depth in pairs:
            if not _same_double(kernels.basin_average_depth(j, placement, 1.0), depth):
                raise ValueError(f"{name}: storm {j}'s depth at placement {placement} is not the kernels'; the "
                                 "enumeration was swept over another binding.")


def _check_enumeration_binding(kernels: ResponseKernels, enumeration: TranspositionEnumeration, name: str) -> None:
    """Raise ``ValueError`` unless every segment of the enumeration holds the kernels' composed placement set.

    The depths are spot-checked against the prepared kernels too (``_check_enumeration_depths``).
    """
    offsets = enumeration.segment_offsets
    if offsets.size != len(kernels.catalog.storms) + 1:
        raise ValueError(f"{name}: the enumeration's storm count differs from the kernels' catalog.")
    placements = enumeration.sorted_placements
    for j in range(len(kernels.catalog.storms)):
        segment = np.sort(placements[int(offsets[j]):int(offsets[j + 1])])
        if not np.array_equal(segment, kernels.valid_placements(j)):
            raise ValueError(f"{name}: storm {j}'s segment does not hold the kernels' composed placement set; the "
                             "enumeration was swept over another binding.")
    _check_enumeration_depths(kernels, enumeration, name)


class TranspositionEnumeration:
    """The exact enumeration of every (storm, placement) pair of prepared kernels.

    Build it with ``enumerate`` (the sweep) or ``from_arrays`` (restored arrays). Storm j's
    segment is ``sorted_depths[segment_offsets[j]:segment_offsets[j + 1]]`` ascending by depth
    with ``sorted_placements`` parallel. The arrays are read-only and shared.

    Parameters
    ----------
    catalog : stochastics.catalog.StormCatalog
        The bound catalog.
    segment_offsets : numpy.ndarray
        The per-storm offsets into the flat arrays (length ``m + 1``).
    sorted_depths : numpy.ndarray
        The enumerated depths, ascending within each segment.
    sorted_placements : numpy.ndarray
        The placement indices parallel to ``sorted_depths``.
    best_depths : numpy.ndarray
        The per-storm best-placement depths (NaN for an empty placement set).
    best_placements : numpy.ndarray
        The per-storm best placement indices (-1 for an empty placement set).

    See Also
    --------
    stochastics.transposition.kernels.ResponseKernels : The kernels the sweep reads.

    Examples
    --------
    >>> from datetime import datetime
    >>> import numpy as np
    >>> from stochastics.catalog import CatalogStorm, StormCatalog
    >>> from stochastics.geometry import CellWeightMask, Grid, valid_placements
    >>> from stochastics.transposition.kernels import ResponseKernels
    >>> grid = Grid(0.0, 0.0, 1.0, 1.0, rows=1, columns=4, crs="T")
    >>> storms = [CatalogStorm(np.array([[[1.0, 2.0, 3.0, 4.0]]], dtype=np.float32), 0, 0, 1.0,
    ...                        datetime(2000, 6, 1), 0, 3, 4.0, 40.0),
    ...           CatalogStorm(np.array([[[10.0, 20.0]]], dtype=np.float32), 0, 1, 1.0,
    ...                        datetime(2001, 6, 1), 0, 2, 20.0, 40.0)]
    >>> catalog = StormCatalog(grid, storms, 40.0, 72.0, 24.0)
    >>> watershed = CellWeightMask(grid, [0], [1.0], 1.0)
    >>> region = valid_placements(watershed, CellWeightMask(grid, range(4), [1.0] * 4, 4.0))
    >>> enumeration = TranspositionEnumeration.enumerate(ResponseKernels(catalog, watershed, region))
    >>> enumeration.pair_count, enumeration.segment_offsets.tolist(), enumeration.exceedance_mass(4.0)
    (6, [0, 4, 6], 0.625)
    """

    __slots__ = ("_catalog", "_offsets", "_depths", "_placements", "_best_depths", "_best_placements",
                 "_exposure_rates", "_selection_rates", "_min_depth", "_max_depth")

    def __init__(self, catalog: StormCatalog, segment_offsets: np.ndarray, sorted_depths: np.ndarray,
                 sorted_placements: np.ndarray, best_depths: np.ndarray, best_placements: np.ndarray) -> None:
        if not isinstance(catalog, StormCatalog):
            raise TypeError(f"catalog must be a StormCatalog; got {type(catalog).__name__}.")
        storm_count = len(catalog.storms)
        offsets = np.array(segment_offsets, dtype=np.int64)
        depths = np.array(sorted_depths, dtype=np.float64)
        placements = np.array(sorted_placements, dtype=np.int64)
        bests = np.array(best_depths, dtype=np.float64)
        best_indices = np.array(best_placements, dtype=np.int64)
        if offsets.shape != (storm_count + 1,) or offsets[0] != 0 or bool(np.any(np.diff(offsets) < 0)):
            raise ValueError(f"segment_offsets must be non-decreasing from 0 with length {storm_count + 1}.")
        total = int(offsets[-1])
        if total > _INT32_MAX:
            raise ValueError(f"The enumeration holds more than {_INT32_MAX} (storm, placement) pairs.")
        if depths.shape != (total,) or placements.shape != (total,):
            raise ValueError(f"sorted_depths and sorted_placements must have length {total}.")
        if bests.shape != (storm_count,) or best_indices.shape != (storm_count,):
            raise ValueError(f"best_depths and best_placements must have length {storm_count}.")
        for j in range(storm_count):
            segment = depths[offsets[j]:offsets[j + 1]]
            nan = np.isnan(segment)
            finite = segment[~nan]
            if (nan.any() and not nan[:int(nan.sum())].all()) or bool(np.any(np.diff(finite) < 0.0)):
                raise ValueError(f"sorted_depths must ascend within every segment (NaN first); storm {j} does not.")
        self._catalog = catalog
        self._offsets = _read_only(offsets)
        self._depths = _read_only(depths)
        self._placements = _read_only(placements)
        self._best_depths = _read_only(bests)
        self._best_placements = _read_only(best_indices)
        self._exposure_rates = _read_only(np.array([_divide(1.0, storm.exposure_years) for storm in catalog.storms],
                                                   dtype=np.float64))
        self._selection_rates = (self._exposure_rates if not catalog.has_selection_weights else
                                 _read_only(self._exposure_rates * catalog.selection_weights))
        min_depth = math.inf
        max_depth = -math.inf
        for j in range(storm_count):
            if offsets[j + 1] > offsets[j]:
                min_depth = _net_min(min_depth, float(depths[offsets[j]]))
                max_depth = _net_max(max_depth, float(depths[offsets[j + 1] - 1]))
        self._min_depth = min_depth
        self._max_depth = max_depth

    @classmethod
    def enumerate(cls, kernels: ResponseKernels) -> TranspositionEnumeration:
        """Run the exact enumeration sweep over every storm of a kernel binding.

        Parameters
        ----------
        kernels : ResponseKernels
            The kernels to enumerate; prepared here when needed.

        Returns
        -------
        TranspositionEnumeration
            The immutable enumeration.

        Raises
        ------
        TypeError
            If ``kernels`` is not a ``ResponseKernels``.
        ValueError
            If the total pair count exceeds ``2**31 - 1`` or the composition is invalid.
        """
        if not isinstance(kernels, ResponseKernels):
            raise TypeError(f"kernels must be a ResponseKernels; got {type(kernels).__name__}.")
        kernels.prepare()
        catalog = kernels.catalog
        storm_count = len(catalog.storms)
        offsets = np.zeros(storm_count + 1, dtype=np.int64)
        total = 0
        for j in range(storm_count):
            total += int(kernels.valid_placements(j).size)
            if total > _INT32_MAX:
                raise ValueError(f"The enumeration holds more than {_INT32_MAX} (storm, placement) pairs; "
                                 "flat-array indexing caps at int32.")
            offsets[j + 1] = total
        depths = np.empty(total, dtype=np.float64)
        placements = np.empty(total, dtype=np.int64)
        best_depths = np.empty(storm_count, dtype=np.float64)
        best_placements = np.empty(storm_count, dtype=np.int64)
        # One compiled pass over all storms evaluates each storm's depths exactly as
        # enumerate_basin_average_depths does, then forms its best pair and its sorted segment as
        # _best_pair and _sort_segment do; storms are independent, so they run on separate threads.
        flat_placements, placement_offsets, footprint_rows, footprint_columns, widths = kernels._sweep_inputs()
        region = kernels.placement_region
        _compiled.enumeration_sweep(kernels._collapsed_flat, kernels._field_offsets, flat_placements,
                                    placement_offsets, footprint_rows, footprint_columns, widths,
                                    kernels.watershed_weighted, kernels.watershed_rows, kernels.watershed_columns,
                                    catalog.grid.columns, region.anchor_row, region.anchor_column,
                                    kernels.watershed_weight_sum, depths, placements, best_depths, best_placements)
        return cls(catalog, offsets, depths, placements, best_depths, best_placements)

    @property
    def catalog(self) -> StormCatalog:
        """The bound catalog."""
        return self._catalog

    @property
    def pair_count(self) -> int:
        """The total enumerated pair count, the sum of the placement-set sizes."""
        return int(self._offsets[-1])

    @property
    def segment_offsets(self) -> np.ndarray:
        """The per-storm segment offsets into the flat arrays (read-only ``int64``, length ``m + 1``)."""
        return self._offsets

    @property
    def sorted_depths(self) -> np.ndarray:
        """The enumerated depths, ascending within each storm's segment (read-only ``float64``)."""
        return self._depths

    @property
    def sorted_placements(self) -> np.ndarray:
        """The placement indices parallel to ``sorted_depths`` (read-only ``int64``)."""
        return self._placements

    @property
    def per_storm_best_depths(self) -> np.ndarray:
        """The per-storm best-placement depths of the diagnostics sweep (NaN for a storm without placements)."""
        return self._best_depths

    @property
    def per_storm_best_placements(self) -> np.ndarray:
        """The per-storm best placement indices of the diagnostics sweep (-1 for a storm without placements)."""
        return self._best_placements

    @property
    def exposure_rates(self) -> np.ndarray:
        """The per-storm exposure rates ``1 / exposure_years`` (read-only ``float64``)."""
        return self._exposure_rates

    @property
    def selection_rates(self) -> np.ndarray:
        """The per-storm selection rates ``(1 / exposure_years) * s_j`` (read-only; ``exposure_rates`` unweighted)."""
        return self._selection_rates

    @property
    def min_depth(self) -> float:
        """The smallest enumerated depth (``+inf`` when no pairs exist)."""
        return self._min_depth

    @property
    def max_depth(self) -> float:
        """The largest enumerated depth (``-inf`` when no pairs exist)."""
        return self._max_depth

    def _storm(self, storm_index: int) -> int:
        """Return a storm index as an int inside the catalog, or raise ``ValueError`` naming it."""
        j = operator.index(storm_index)
        if not 0 <= j < len(self._catalog.storms):
            raise ValueError(f"storm_index must be in [0, {len(self._catalog.storms)}); got {j}.")
        return j

    def segment(self, storm_index: int) -> tuple[np.ndarray, np.ndarray]:
        """Return one storm's sorted depths and parallel placements as read-only views.

        Parameters
        ----------
        storm_index : int
            The catalog storm index.

        Returns
        -------
        tuple of numpy.ndarray
            ``(depths, placements)`` of the storm's segment.

        Raises
        ------
        ValueError
            If ``storm_index`` is outside the catalog.
        """
        j = self._storm(storm_index)
        start, stop = int(self._offsets[j]), int(self._offsets[j + 1])
        return (self._depths[start:stop], self._placements[start:stop])

    def lower_bound(self, storm_index: int, depth: float) -> int:
        """Find the flat index of one storm's first pair at or above a depth.

        Parameters
        ----------
        storm_index : int
            The catalog storm index.
        depth : float
            The threshold (at-or-above semantics).

        Returns
        -------
        int
            The flat index into ``sorted_depths``; the segment end when every pair falls below.
            A NaN threshold returns the segment start (no comparison with NaN holds).

        Raises
        ------
        ValueError
            If ``storm_index`` is outside the catalog.
        """
        j = self._storm(storm_index)
        start, stop = int(self._offsets[j]), int(self._offsets[j + 1])
        value = float(depth)
        if math.isnan(value):
            return start
        return start + int(np.searchsorted(self._depths[start:stop], value, side="left"))

    def count_at_or_above(self, storm_index: int, depth: float) -> int:
        """Count one storm's placements whose depth is at or above a threshold.

        Parameters
        ----------
        storm_index : int
            The catalog storm index.
        depth : float
            The threshold (at-or-above semantics).

        Returns
        -------
        int
            The count.

        Raises
        ------
        ValueError
            If ``storm_index`` is outside the catalog.
        """
        j = self._storm(storm_index)
        return int(self._offsets[j + 1]) - self.lower_bound(j, depth)

    def pairs_at_or_above(self, depth: float) -> int:
        """Count the pairs at or above a depth across every storm.

        Parameters
        ----------
        depth : float
            The threshold (at-or-above semantics).

        Returns
        -------
        int
            The total count.
        """
        count = 0
        for j in range(len(self._catalog.storms)):
            count += self.count_at_or_above(j, depth)
        return count

    def exceedance_mass(self, depth: float) -> float:
        """Evaluate the exceedance ladder: the nominal pair mass at or above a depth.

        ``sum_j (a_j / sum(a)) * (count_j / |V_j|)``, accumulated in catalog index order and
        divided by the catalog's exposure sum, in a fixed order of operations;
        ``a_j`` is the selection rate ``a_j s_j`` and the sum the selection sum on a
        selection-weighted catalog.

        Parameters
        ----------
        depth : float
            The threshold (at-or-above semantics).

        Returns
        -------
        float
            The tail mass in [0, 1].
        """
        mass = 0.0
        for j in range(len(self._catalog.storms)):
            count = self.count_at_or_above(j, depth)
            if count > 0:
                size = int(self._offsets[j + 1] - self._offsets[j])
                mass += float(self._selection_rates[j]) * (count / size)
        return mass / self._catalog.selection_sum

    def exceedance_masses(self, depths: Sequence[float]) -> np.ndarray:
        """Evaluate the exceedance ladder at many thresholds, each bit-identical to ``exceedance_mass``.

        Parameters
        ----------
        depths : array_like
            One-dimensional thresholds (at-or-above semantics).

        Returns
        -------
        numpy.ndarray
            The float64 tail masses, in the thresholds' order.
        """
        thresholds = np.asarray(depths, dtype=np.float64)
        if thresholds.ndim != 1:
            raise ValueError(f"depths must be one-dimensional; got shape {thresholds.shape}.")
        mass = np.zeros(thresholds.size, dtype=np.float64)
        nan = np.isnan(thresholds)
        for j in range(len(self._catalog.storms)):
            start, stop = int(self._offsets[j]), int(self._offsets[j + 1])
            size = stop - start
            if size == 0:
                continue
            counts = size - np.searchsorted(self._depths[start:stop], thresholds, side="left")
            counts[nan] = size
            positive = counts > 0
            mass[positive] += float(self._selection_rates[j]) * (counts[positive] / size)
        return mass / self._catalog.selection_sum

    def smallest_depth_at_or_above(self, threshold: float) -> float:
        """Snap a value upward onto the pair-depth multiset.

        Parameters
        ----------
        threshold : float
            The value to snap upward.

        Returns
        -------
        float
            The smallest enumerated depth at or above the threshold, or ``+inf`` when the
            threshold exceeds every pair.
        """
        smallest = math.inf
        for j in range(len(self._catalog.storms)):
            bound = self.lower_bound(j, threshold)
            if bound < int(self._offsets[j + 1]):
                smallest = _net_min(smallest, float(self._depths[bound]))
        return smallest

    def __repr__(self) -> str:
        """Return a short description: storms, pairs and the depth range."""
        return (f"TranspositionEnumeration(storms={len(self._catalog.storms)}, pairs={self.pair_count}, "
                f"min_depth={self._min_depth!r}, max_depth={self._max_depth!r})")


def enumerate_depths(kernels: ResponseKernels, storm_indices: Sequence[int] | None = None,
                     ) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """Evaluate the basin-average depth of every valid placement of every storm.

    Parameters
    ----------
    kernels : ResponseKernels
        The kernels; prepared here when needed.
    storm_indices : collections.abc.Sequence, optional
        Catalog storm indices to enumerate. None, the default, enumerates every storm of the
        bound catalog in catalog order.

    Returns
    -------
    depth_arrays : list of numpy.ndarray
        Per storm, the float64 basin-average depths at that storm's valid placements, in
        placement order (multiplier 1).
    placement_arrays : list of numpy.ndarray
        Per storm, the ``int64`` flat placement indices, parallel to ``depth_arrays``.
    """
    if not isinstance(kernels, ResponseKernels):
        raise TypeError(f"kernels must be a ResponseKernels; got {type(kernels).__name__}.")
    kernels.prepare()
    if storm_indices is None:
        storm_indices = range(len(kernels.catalog.storms))
    depth_arrays: list[np.ndarray] = []
    placement_arrays: list[np.ndarray] = []
    for j in storm_indices:
        placement_arrays.append(kernels.valid_placements(int(j)))
        depth_arrays.append(kernels.enumerate_basin_average_depths(int(j)))
    return depth_arrays, placement_arrays


def pair_weights(placement_counts: np.ndarray, storm_weights: np.ndarray | None = None) -> np.ndarray:
    """Return each storm's per-placement probability mass.

    Parameters
    ----------
    placement_counts : numpy.ndarray
        One-dimensional valid-placement counts ``|V_j|``, one per storm.
    storm_weights : numpy.ndarray, optional
        Per-storm selection probabilities summing to 1 (for a catalog,
        ``StormCatalog.selection_probabilities``, which carries exposure and selection weights).
        None, the default, weights storms equally at ``1 / m`` (uniform exposure). The sum is
        not checked here; keep the pair-mass gates on.

    Returns
    -------
    numpy.ndarray
        Float64 per-placement weights, one value per storm: the storm's selection probability
        divided by its placement count. Summing each storm's weight times its count gives
        exactly 1.

    Raises
    ------
    ValueError
        If ``placement_counts`` is not a one-dimensional array of positive counts, or
        ``storm_weights`` is not parallel to it.
    """
    counts = np.asarray(placement_counts, dtype=np.float64)
    if counts.ndim != 1 or np.any(counts < 1):
        raise ValueError("placement_counts must be a one-dimensional array of positive counts.")
    if storm_weights is None:
        storm_weights = np.full(len(counts), 1.0 / len(counts))
    weights = np.asarray(storm_weights, dtype=np.float64)
    if weights.shape != counts.shape:
        raise ValueError("storm_weights must be parallel to placement_counts.")
    return weights / counts


def pooled_exceedance(depth_arrays: Sequence[np.ndarray],
                      weights: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Pool per-storm pair depths into the exceedance step function.

    Every placement of storm ``j`` carries probability mass ``weights[j]`` (``1 / (m * |V_j|)``
    for the uniform catalog measure). Ties collapse onto the last cumulative value, so the
    result is the exact step function ``S(z)`` with greater-or-equal semantics.

    Parameters
    ----------
    depth_arrays : collections.abc.Sequence
        Per-storm float64 depth arrays from ``enumerate_depths``.
    weights : numpy.ndarray
        Per-storm per-placement weights from ``pair_weights``.

    Returns
    -------
    z_desc : numpy.ndarray
        Distinct enumerated depths, sorted descending.
    cumw : numpy.ndarray
        Cumulative probability mass ``S(z_desc)``, ending at the total mass.
    """
    z = np.concatenate(list(depth_arrays))
    w = np.concatenate([np.full(len(d), float(wt)) for d, wt in zip(depth_arrays, weights)])
    order = np.argsort(z, kind="stable")[::-1]
    z = z[order]
    cum = np.cumsum(w[order])
    keep = np.ones(len(z), dtype=bool)
    keep[:-1] = z[:-1] != z[1:]
    return z[keep], cum[keep]


def step_exceedance(z_desc: np.ndarray, cumw: np.ndarray, z_query: np.ndarray,
                    convention: str = "inclusive") -> np.ndarray:
    """Evaluate ``S(z)`` on the collapsed step function, at or above (default) or strictly above ``z``.

    The default is the inclusive mass ``P(D >= z)``; the calibrators
    (``ArrivalRateCalibrator``, ``TranspositionDepthTable.survival``) default to the strict mass
    ``P(D > z)``. The two differ exactly at a tied anchor (an anchor equal to an enumerated depth),
    so a calibration reproduced here must name the calibrator's convention.

    Parameters
    ----------
    z_desc : numpy.ndarray
        Distinct depths sorted descending, from ``pooled_exceedance``.
    cumw : numpy.ndarray
        Cumulative mass at those depths.
    z_query : numpy.ndarray
        Depths to evaluate.
    convention : {"inclusive", "strict"}, default "inclusive"
        ``"inclusive"`` for ``P(D >= z)``, ``"strict"`` for ``P(D > z)``.

    Returns
    -------
    numpy.ndarray
        ``S(z_query)``; zero above the deepest enumerated depth.

    Raises
    ------
    ValueError
        If ``convention`` is neither ``"inclusive"`` nor ``"strict"``.
    """
    if convention not in ("inclusive", "strict"):
        raise ValueError(f"convention must be 'inclusive' or 'strict'; got {convention!r}.")
    za = z_desc[::-1]
    ca = cumw[::-1]
    idx = np.searchsorted(za, z_query, side="left" if convention == "inclusive" else "right")
    out = np.zeros(len(z_query))
    mask = idx < len(za)
    out[mask] = ca[idx[mask]]
    return out


def step_quantile(z_desc: np.ndarray, cumw: np.ndarray, s_target: np.ndarray) -> np.ndarray:
    """Return the largest depth with ``S(z) >= s_target``.

    Parameters
    ----------
    z_desc : numpy.ndarray
        Distinct depths sorted descending, from ``pooled_exceedance``.
    cumw : numpy.ndarray
        Cumulative mass at those depths.
    s_target : numpy.ndarray
        Exceedance masses to invert.

    Returns
    -------
    numpy.ndarray
        The snapped enumerated depths; NaN where the target exceeds the total mass.
    """
    idx = np.searchsorted(cumw, s_target, side="left")
    out = np.full(len(s_target), float("nan"))
    mask = idx < len(z_desc)
    out[mask] = z_desc[idx[mask]]
    return out


def select_depth_grid(z_desc: np.ndarray, cumw: np.ndarray, top_rungs: int,
                      shallow_nodes: int, s_limit: float) -> np.ndarray:
    """Pick the snapped depth grid: exact deep rungs, then log-spaced coverage.

    Every node is an enumerated depth (snapped, never interpolated), so the grid is a
    deterministic pure function of the catalog and the three parameters.

    Parameters
    ----------
    z_desc : numpy.ndarray
        Distinct depths sorted descending, from ``pooled_exceedance``.
    cumw : numpy.ndarray
        Cumulative mass at those depths.
    top_rungs : int
        Number of exact deepest rungs kept as grid nodes.
    shallow_nodes : int
        Number of log-spaced exceedance targets below the exact rungs.
    s_limit : float
        Exceedance-mass floor of the grid.

    Returns
    -------
    numpy.ndarray
        Distinct grid depths, sorted descending.
    """
    grid = list(z_desc[:top_rungs])
    s_deep = cumw[min(top_rungs, len(cumw)) - 1]
    if s_limit > s_deep:
        targets = np.exp(np.linspace(np.log(s_deep), np.log(s_limit), shallow_nodes + 1))[1:]
        snapped = step_quantile(z_desc, cumw, targets)
        grid.extend(float(v) for v in snapped[np.isfinite(snapped)])
    return np.unique(np.asarray(grid, dtype=float))[::-1]
