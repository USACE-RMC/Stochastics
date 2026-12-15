# This file holds code adapted from SLAM-SIGSIM (https://github.com/blfitzgerald/SLAM-SIGSIM, commit 1a55b2a2), used
# under the MIT License. Stochastics itself is under the Zero-Clause BSD licence (LICENSE); the notice below covers the
# ported code and stays with it.
#
# Copyright (c) 2026 Benjamin FitzGerald
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

"""The similarity test of SLAM's CLMPV stage: a bootstrap of the watershed's own L-moments and per-anchor p-values.

A port of part 1 of SLAM-SIGSIM's ``4.CLMPV.py`` (MIT licence, Benjamin FitzGerald; carried in
``stochastics/domain/LICENSES``). The watershed's annual-maximum totals at its home placement are resampled
by year with replacement; each trial's composite field (mean or median over the resampled years of each
basin cell) gives the sample L-moments of its non-missing, non-zero cells, computed by RMC.Numerics
(``stages.l_moment_statistics``). An anchor's p-value for one statistic is two-sided:
``0.5 - |percentile - 50| / 100``, where ``percentile`` is the rank percentile of the anchor's value among the
trials (SciPy's ``percentileofscore(kind="rank")``). ``total`` is the sum of the four p-values (SLAM's
``pval_sum``), the surface the similarity domain grows on.

The year draws come from the package's named stream ``TranspositionDomain:Bootstrap``
(``stochastics.random.generator`` under the caller's seed, folded as a cloud-compute seed by
``stochastics.random.cc_stream_name``), recorded in ``BootstrapLMoments.metadata``. A trial whose statistics
are not all defined (a composite with fewer than four non-zero cells, or a zero ``l2``) is set aside and
counted. ``compatibility="slam-compatible"`` reproduces SLAM instead: the legacy NumPy ``RandomState(42)``
draws, every trial is kept, and a statistic with any undefined trial gives NaN p-values for every anchor
(SciPy's ``nan_policy="propagate"``).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from stochastics.domain.stages import (
    LMomentField,
    WatershedAnnualMaxima,
    _compatibility,
    _zero_cells,
    l_coefficient_of_variation,
    l_moment_statistics,
)

__all__ = [
    "BOOTSTRAP_STREAM",
    "BOOTSTRAP_TRIALS",
    "SLAM_BOOTSTRAP_SEED",
    "BootstrapLMoments",
    "SimilarityPValues",
    "bootstrap_l_moments",
    "similarity_p_values",
]

BOOTSTRAP_STREAM = "TranspositionDomain:Bootstrap"
"""The name of the random stream the bootstrap years are drawn from."""

BOOTSTRAP_TRIALS = 10000
"""SLAM's number of bootstrap trials."""

SLAM_BOOTSTRAP_SEED = 42
"""SLAM's fixed seed of the legacy NumPy ``RandomState`` (``compatibility="slam-compatible"`` only)."""

_COMPOSITES = ("mean", "median")
_BATCH_VALUES = 4_000_000


@dataclass(frozen=True, eq=False)
class BootstrapLMoments:
    """The bootstrap of the watershed's composite L-moments.

    Parameters
    ----------
    values : numpy.ndarray
        Float64 ``(5, trials)``: rows ``l1``, ``l2``, ``t3``, ``t4`` and the L-CV ``l2 / l1`` (SLAM's
        ``LmomsTest`` layout).
    composite : str
        ``"mean"`` or ``"median"``.
    compatibility : str
        ``"corrected"`` or ``"slam-compatible"``.
    metadata : dict
        The random stream: ``{"generator": "PCG64", "master_seed", "stream", "seed"}`` (the 31-bit master, the
        stream name and the caller's seed), or ``{"generator": "RandomState", "master_seed": 42, "stream":
        None, "seed": 42}`` when SLAM compatible.
    excluded_trials : int
        Trials set aside because a statistic is undefined (always 0 when SLAM compatible).
    """

    values: np.ndarray
    composite: str
    compatibility: str
    metadata: dict[str, Any] = field(default_factory=dict)
    excluded_trials: int = 0

    @property
    def usable(self) -> np.ndarray:
        """Boolean ``(trials,)``: the trials the p-values rank (all of them when SLAM compatible)."""
        if self.compatibility == "slam-compatible":
            return np.ones(self.values.shape[1], dtype=bool)
        return np.all(np.isfinite(self.values), axis=0)


def bootstrap_l_moments(maxima: WatershedAnnualMaxima, composite: str = "mean", *, seed: int | None = None,
                        trials: int = BOOTSTRAP_TRIALS, compatibility: str = "corrected",
                        zero_cells: str = "kept-at-anchors") -> BootstrapLMoments:
    """Bootstrap the L-moments of the watershed's composite annual-maximum field (SLAM's CLMPV, part 1).

    Each trial resamples the years with replacement; its composite field is the mean or median over the
    drawn years of each cell's window total (NumPy, along the year axis of a ``(cell row, cell column,
    year)`` array, as SLAM builds it), and its statistics are the Numerics L-moments of the field's cells
    that are neither missing nor zero. By default the draws are ``generator.integers(0, years, size=(trials,
    years))`` (row ``t`` holds trial ``t``'s years) from the ``TranspositionDomain:Bootstrap`` stream of
    ``seed``; SLAM compatible, they are ``RandomState(42).randint(0, years, size=[years, trials])`` (column
    ``t`` holds trial ``t``'s years).

    Parameters
    ----------
    maxima : WatershedAnnualMaxima
        The home placement's annual-maximum windows.
    composite : str, default "mean"
        ``"mean"`` or ``"median"`` over the resampled years of each cell.
    seed : int, optional
        The caller's seed (a seeds.json seed in the signed 64-bit range); required unless SLAM compatible,
        and refused then (SLAM's seed is fixed).
    trials : int, default 10000
        The number of trials.
    compatibility : str, default "corrected"
        ``"corrected"`` or ``"slam-compatible"``.
    zero_cells : str, default "kept-at-anchors"
        ``stages.ZERO_CELL_RULES``: a trial's zero cells are dropped unless it is ``"kept"``; missing cells
        are always dropped.

    Returns
    -------
    BootstrapLMoments
        The trials, the stream metadata and the count of trials set aside.

    Raises
    ------
    TypeError
        If ``maxima`` is not a ``WatershedAnnualMaxima`` or ``seed`` is not an integer.
    ValueError
        If ``composite``, ``trials``, ``compatibility`` or ``zero_cells`` is invalid, or ``seed`` is missing
        (corrected) or given (SLAM compatible).
    """
    from stochastics.random import _cc_seed, cc_stream_name, generator, split_cc_seed

    slam = _compatibility(compatibility)
    _, drop_zeros = _zero_cells(zero_cells)
    if not isinstance(maxima, WatershedAnnualMaxima):
        raise TypeError(f"maxima must be a WatershedAnnualMaxima; got {type(maxima).__name__}.")
    if composite not in _COMPOSITES:
        raise ValueError(f"composite must be 'mean' or 'median'; got {composite!r}.")
    if isinstance(trials, bool) or not isinstance(trials, (int, np.integer)) or trials < 1:
        raise ValueError(f"trials must be a positive integer; got {trials!r}.")
    totals = maxima.totals
    years, rows, columns = totals.shape
    if slam:
        if seed is not None:
            raise ValueError("A SLAM-compatible bootstrap uses SLAM's fixed seed 42; pass no seed.")
        draws = np.random.RandomState(SLAM_BOOTSTRAP_SEED).randint(0, years, size=[years, trials]).T
        metadata: dict[str, Any] = {"generator": "RandomState", "master_seed": SLAM_BOOTSTRAP_SEED, "stream": None,
                                    "seed": SLAM_BOOTSTRAP_SEED}
    else:
        if seed is None:
            raise ValueError("seed is required: pass the caller's seed (for example from seeds.json).")
        cc_seed = _cc_seed(seed, "seed")
        master, _ = split_cc_seed(cc_seed)
        stream = cc_stream_name(cc_seed, BOOTSTRAP_STREAM)
        draws = generator(master, stream).integers(0, years, size=(trials, years))
        metadata = {"generator": "PCG64", "master_seed": master, "stream": stream, "seed": cc_seed}
    moments = np.zeros([5, trials])
    batch = max(1, _BATCH_VALUES // max(1, rows * columns * years))
    reduce = np.mean if composite == "mean" else np.median
    for first in range(0, trials, batch):
        chosen = draws[first : first + batch]
        # (trial, row, column, year), contiguous along the year as SLAM's per-trial (row, column, year) array.
        rain = np.ascontiguousarray(totals[chosen].transpose(0, 2, 3, 1))
        fields = reduce(rain, axis=3)
        for offset in range(fields.shape[0]):
            flat = fields[offset].flatten()
            flat = flat[~np.isnan(flat)]
            if drop_zeros:
                flat = flat[flat != 0]
            l1, l2, t3, t4 = l_moment_statistics(flat)
            moments[:, first + offset] = (l1, l2, t3, t4, l_coefficient_of_variation(l1, l2))
    excluded = 0 if slam else int(trials - np.count_nonzero(np.all(np.isfinite(moments), axis=0)))
    return BootstrapLMoments(values=moments, composite=composite, compatibility=compatibility, metadata=metadata,
                             excluded_trials=excluded)


@dataclass(frozen=True, eq=False)
class SimilarityPValues:
    """Per-anchor two-sided p-values of the four L-moment statistics and their sum (NaN off the anchors).

    Parameters
    ----------
    l_location : numpy.ndarray
        Float64 ``(rows, columns)``: the p-value of ``l1`` (SLAM's ``l1pval``).
    l_coefficient_of_variation : numpy.ndarray
        The p-value of the L-CV (``lcvpval``).
    l_skewness : numpy.ndarray
        The p-value of ``t3`` (``l3pval``).
    l_kurtosis : numpy.ndarray
        The p-value of ``t4`` (``l4pval``).
    total : numpy.ndarray
        Their sum, NaN where ``l_location`` is (``pval_sum``).
    tested : numpy.ndarray
        Boolean ``(rows, columns)``: the anchors tested (those with a defined L-CV), the cells SLAM's
        significance test ranks.
    excluded_trials : int, default 0
        Bootstrap trials set aside (``BootstrapLMoments.excluded_trials``).
    """

    l_location: np.ndarray
    l_coefficient_of_variation: np.ndarray
    l_skewness: np.ndarray
    l_kurtosis: np.ndarray
    total: np.ndarray
    tested: np.ndarray
    excluded_trials: int = 0


def _two_sided(trials: np.ndarray, scores: np.ndarray) -> np.ndarray:
    """Return ``0.5 - |percentileofscore(trials, score, kind="rank") - 50| / 100`` per score (NaN in, NaN out)."""
    result = np.full(scores.shape, np.nan)
    if trials.size == 0 or np.any(np.isnan(trials)):
        return result
    ordered = np.sort(trials)
    finite = ~np.isnan(scores)
    left = np.searchsorted(ordered, scores[finite], side="left")
    right = np.searchsorted(ordered, scores[finite], side="right")
    percentile = (left + right + (left < right)) * (50.0 / trials.size)
    result[finite] = 0.5 - np.abs((percentile - 50) / 100)
    return result


def similarity_p_values(field: LMomentField, bootstrap: BootstrapLMoments) -> SimilarityPValues:
    """Compare every anchor's L-moments with the watershed's bootstrap (SLAM's CLMPV p-values).

    The anchors tested are those whose L-CV is defined; they are ranked among the bootstrap's usable
    trials (all trials when SLAM compatible, where one undefined trial makes that statistic's p-values NaN).
    ``total`` adds the four p-values with missing ones counted as 0 (``numpy.nansum``) and is NaN where the
    ``l1`` p-value is.

    Parameters
    ----------
    field : LMomentField
        The anchors' L-moments of the composite the bootstrap used.
    bootstrap : BootstrapLMoments
        ``bootstrap_l_moments``'s result.

    Returns
    -------
    SimilarityPValues
        The p-values.

    Raises
    ------
    TypeError
        If ``bootstrap`` is not a ``BootstrapLMoments``.
    ValueError
        If its values are not ``(5, trials)``.
    """
    if not isinstance(bootstrap, BootstrapLMoments):
        raise TypeError(f"bootstrap must be a BootstrapLMoments; got {type(bootstrap).__name__}.")
    trials = np.asarray(bootstrap.values, dtype=np.float64)
    if trials.ndim != 2 or trials.shape[0] != 5:
        raise ValueError(f"bootstrap values must have shape (5, trials); got {trials.shape}.")
    trials = trials[:, bootstrap.usable]
    tested = ~np.isnan(field.l_coefficient_of_variation)
    pairs = ((field.l_location, trials[0]), (field.l_coefficient_of_variation, trials[4]),
             (field.l_skewness, trials[2]), (field.l_kurtosis, trials[3]))
    surfaces = []
    for values, statistic in pairs:
        surface = np.full(values.shape, np.nan)
        surface[tested] = _two_sided(statistic, np.asarray(values, dtype=np.float64)[tested])
        surfaces.append(surface)
    total = np.nansum(surfaces, axis=0)
    total = np.where(np.isnan(surfaces[0]), np.nan, total)
    return SimilarityPValues(*surfaces, total=total, tested=tested, excluded_trials=bootstrap.excluded_trials)
