"""Batched replicate reads of the complete-year resamplers: every replicate of a run read in one pass.

A replicate's event survival is a multiplicity-weighted sum of fixed contributions,

    S_r(x) = sum_g c_rg T_g(x) / D_r,      T_g(x) = sum_{i in g, d_i > x} w_i,

over groups ``g`` of pairs with a common coefficient: the complete years (and, under the water-year-coupled law, each
year's depth classes), with ``w_i = s_i / p_i`` (``p_i`` the storm's placements, ``s_i`` its held selection weight),
``c_rg = m_ry`` and ``D_r = sum_i m_r,y(i) s_i``; under refit selection weights the groups are the storms, with
``c_rg = m_r,y(g) s_r,g``. Each group's pairs are sorted once with their reverse cumulative weights, so ``T_g`` at any
depth is one ``searchsorted`` and the replicates' survivals are matrix products over the groups. The annual
exceedance applies each replicate's link (its rate, and its count law under a law, ``CompleteYearRainfallBlocks.law``),
and the annual quantile ``inf{x : AEP_r(x) <= p}`` is found by a bisection over the catalog's distinct depths run for
every replicate and AEP at once. The replicate's own atoms are among the catalog's, and the strict survival is constant
between them, so the bisection lands on the atom the sequential read returns.

The sequential reads (``CompleteYearRainfallBootstrap.resample`` and its kin) stay the reference: the batched read
equals them to about 1e-12 in AEP (its sums run in another order) and atom for atom in the quantiles
(``tests/uncertainty/test_batched.py``).
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from stochastics.uncertainty.bootstrap import CompleteYearRainfallBlocks

__all__ = ["BatchedRainfallReplicates"]

_REPLICATE_CHUNK = 128
"""The replicates of one bisection step whose tails are read together (bounds memory; the reads are unchanged)."""


class BatchedRainfallReplicates:
    """Every replicate of a complete-year resampler read at once: AEPs at depths and quantiles at AEPs.

    Parameters
    ----------
    blocks : stochastics.uncertainty.bootstrap.CompleteYearRainfallBlocks
        The resampler's blocks, with their law.
    """

    __slots__ = ("_blocks", "_groups", "_atoms", "_by_storm", "_classes", "_class_width", "_storm_weights")

    def __init__(self, blocks: CompleteYearRainfallBlocks) -> None:
        if not isinstance(blocks, CompleteYearRainfallBlocks):
            raise TypeError(f"blocks must be a CompleteYearRainfallBlocks; got {type(blocks).__name__}.")
        self._blocks = blocks
        curve = blocks.original_curve
        table = curve.depth_table
        storms = np.asarray(table.storm_indices, dtype=np.int64)
        depths = np.asarray(table.depths, dtype=np.float64)
        placements = np.asarray(blocks.placement_counts, dtype=np.float64)
        storm_year = np.asarray(blocks.storm_years, dtype=np.int64)
        law = blocks.law
        weights = None if law is None else law.weights
        self._by_storm = law is not None and law.selection_policy == "refit"
        classes = curve.pair_classes
        self._classes = classes is not None
        self._class_width = 1 if classes is None else int(classes.max(initial=0)) + 1
        if classes is not None and curve.arrivals is not None:
            self._class_width = curve.arrivals.class_count + 1
        pair_weight = 1.0 / placements[storms]
        if weights is not None and not self._by_storm:
            pair_weight = pair_weight * weights[storms]
        unit = storms if self._by_storm else storm_year[storms]
        units = len(blocks.placement_counts) if self._by_storm else blocks.observation_year_count
        group = unit * self._class_width + (0 if classes is None else np.asarray(classes, dtype=np.int64))
        count = units * self._class_width
        order = np.lexsort((depths, group))
        sorted_group, sorted_depths, sorted_weight = group[order], depths[order], pair_weight[order]
        bounds = np.searchsorted(sorted_group, np.arange(count + 1))
        self._groups = []
        for g in range(count):
            lo, hi = int(bounds[g]), int(bounds[g + 1])
            d = sorted_depths[lo:hi]
            tail = np.concatenate((np.cumsum(sorted_weight[lo:hi][::-1])[::-1], [0.0]))
            self._groups.append((d, tail))
        self._atoms = np.unique(depths)
        self._storm_weights = weights

    @property
    def blocks(self) -> CompleteYearRainfallBlocks:
        """Return the resampler's blocks."""
        return self._blocks

    # -- the replicates' laws ----------------------------------------------------------------------------------------
    def _laws(self, multiplicities: np.ndarray, retained: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray,
                                                                                list[Any]]:
        """Return each replicate's group coefficients, survival denominator, rate and count law."""
        blocks = self._blocks
        law = blocks.law
        storm_year = np.asarray(blocks.storm_years, dtype=np.int64)
        count = multiplicities.shape[0]
        coefficients = np.zeros((count, len(self._groups)))
        denominators = np.zeros(count)
        rates = np.zeros(count)
        models: list[Any] = []
        for r in range(count):
            m = multiplicities[r].tolist()
            weights = None if law is None else law.selection_weights(m)
            _, _, rate, _ = blocks.summarize(m, int(retained[r]), weights)
            m_storm = np.asarray(m, dtype=np.float64)[storm_year]
            s_storm = np.ones(m_storm.size) if weights is None else np.asarray(weights, dtype=np.float64)
            denominators[r] = math.fsum((m_storm * s_storm).tolist())
            unit = m_storm * s_storm if self._by_storm else np.asarray(m, dtype=np.float64)
            coefficients[r] = np.repeat(unit, self._class_width)
            model, rate = (None, rate) if law is None else law.count_model(m, rate)
            rates[r] = rate
            models.append(None if model is None or model.is_poisson else model)
        return coefficients, denominators, rates, models

    def _tails(self, depths: np.ndarray, strict: bool) -> np.ndarray:
        """Return every group's tail at each depth, shape ``(groups, *depths.shape)``."""
        side = "right" if strict else "left"
        out = np.empty((len(self._groups),) + depths.shape)
        for g, (d, tail) in enumerate(self._groups):
            out[g] = tail[np.searchsorted(d, depths, side=side)]
        return out

    def _aep(self, r: int, survival: np.ndarray, split: np.ndarray | None, rate: float, model: Any) -> np.ndarray:
        """Return replicate ``r``'s annual exceedance of survivals (or class splits), any shape."""
        if rate == 0.0:
            return np.zeros(survival.shape)
        if model is None:
            return -np.expm1(-rate * survival)
        if model.family == "water-year-coupled":
            n_w = model.water_years.size
            shaped = np.broadcast_to(split[..., None, :], split.shape[:-1] + (n_w, split.shape[-1]))
            return np.asarray(model.annual_aep_conditional(shaped), dtype=np.float64).reshape(survival.shape)
        return np.asarray(model.annual_aep(np.minimum(survival, 1.0)), dtype=np.float64).reshape(survival.shape)

    def _survival(self, local: np.ndarray, coefficients: np.ndarray, denominators: np.ndarray,
                  r: int) -> tuple[np.ndarray, np.ndarray | None]:
        """Return replicate ``r``'s survival (and class split) from the groups' tails at its depths."""
        if denominators[r] == 0.0:
            zero = np.zeros(local.shape[1:])
            return zero, (np.zeros(local.shape[1:] + (self._class_width,)) if self._classes else None)
        weighted = coefficients[r].reshape((-1,) + (1,) * (local.ndim - 1)) * local
        if not self._classes:
            return np.clip(weighted.sum(axis=0) / denominators[r], 0.0, 1.0), None
        width = self._class_width
        split = weighted.reshape((-1, width) + local.shape[1:]).sum(axis=0) / denominators[r]
        split = np.clip(np.moveaxis(split, 0, -1), 0.0, 1.0)
        return np.clip(split.sum(axis=-1), 0.0, 1.0), split

    # -- the reads ----------------------------------------------------------------------------------------------------
    def exceedance(self, multiplicities: Any, retained_years: Any, depths: Any, convention: str = "strict") -> np.ndarray:
        """Return every replicate's annual exceedance at each depth.

        Parameters
        ----------
        multiplicities : array_like
            ``(replicates, n)`` year multiplicities aligned with the blocks' years.
        retained_years : int or array_like
            The year count of each draw.
        depths : array_like
            Finite nonnegative depths.
        convention : {"strict", "inclusive"}, optional
            The exceedance convention (inclusive zero is one).

        Returns
        -------
        numpy.ndarray
            ``(replicates, len(depths))`` annual exceedance probabilities.
        """
        m, retained = self._arguments(multiplicities, retained_years)
        grid = np.atleast_1d(np.asarray(depths, dtype=np.float64))
        if convention not in ("strict", "inclusive"):
            raise ValueError("convention must be strict or inclusive.")
        coefficients, denominators, rates, models = self._laws(m, retained)
        tails = self._tails(grid, convention == "strict")
        out = np.empty((m.shape[0], grid.size))
        for r in range(m.shape[0]):
            survival, split = self._survival(tails, coefficients, denominators, r)
            out[r] = self._aep(r, survival, split, rates[r], models[r])
            if convention == "inclusive":
                out[r, grid == 0.0] = 1.0
        return out

    def quantiles(self, multiplicities: Any, retained_years: Any, aeps: Any) -> np.ndarray:
        """Return every replicate's annual generalized inverse ``inf{x >= 0 : AEP_r(x) <= p}`` at each AEP.

        Parameters
        ----------
        multiplicities : array_like
            ``(replicates, n)`` year multiplicities aligned with the blocks' years.
        retained_years : int or array_like
            The year count of each draw.
        aeps : array_like
            Annual exceedance probabilities in [0, 1].

        Returns
        -------
        numpy.ndarray
            ``(replicates, len(aeps))`` depths: zero or a catalog atom.
        """
        m, retained = self._arguments(multiplicities, retained_years)
        grid = np.atleast_1d(np.asarray(aeps, dtype=np.float64))
        if not bool(np.all(np.isfinite(grid) & (grid >= 0.0) & (grid <= 1.0))):
            raise ValueError("aeps must lie in [0, 1].")
        count, q = m.shape[0], grid.size
        coefficients, denominators, rates, models = self._laws(m, retained)
        atoms = self._atoms
        zero_tails = self._tails(np.zeros(1), True)
        result = np.zeros((count, q))
        lo = np.zeros((count, q), dtype=np.int64)
        hi = np.full((count, q), max(atoms.size - 1, 0), dtype=np.int64)
        active = np.zeros((count, q), dtype=bool)
        for r in range(count):
            survival, split = self._survival(zero_tails, coefficients, denominators, r)
            at_zero = float(self._aep(r, survival, split, rates[r], models[r])[0])
            active[r] = grid < at_zero
        if atoms.size == 0:
            return result
        while True:
            moving = active & (lo < hi)
            if not bool(moving.any()):
                break
            mid = (lo + hi) // 2
            moving_rows = np.flatnonzero(moving.any(axis=1))
            # The groups' tails at the distinct depths of the moving replicates only (they share most mids in the early
            # steps), gathered back to each replicate's (groups, AEPs) array: the same values, the same sums. Replicates go
            # in chunks, which bounds the tails array (groups by distinct depths) whatever the replicate count.
            for start in range(0, moving_rows.size, _REPLICATE_CHUNK):
                rows = moving_rows[start:start + _REPLICATE_CHUNK]
                distinct, inverse = np.unique(atoms[mid[rows]].ravel(), return_inverse=True)
                inverse = inverse.reshape(rows.size, q)
                tails = self._tails(distinct, True)
                for position, r in enumerate(rows.tolist()):
                    survival, split = self._survival(tails[:, inverse[position]], coefficients, denominators, r)
                    fits = self._aep(r, survival, split, rates[r], models[r]) <= grid
                    row = moving[r]
                    hi[r] = np.where(row & fits, mid[r], hi[r])
                    lo[r] = np.where(row & ~fits, mid[r] + 1, lo[r])
        result[active] = atoms[lo[active]]
        return result

    def _arguments(self, multiplicities: Any, retained_years: Any) -> tuple[np.ndarray, np.ndarray]:
        """Validate the multiplicity rows and the retained year counts."""
        m = np.atleast_2d(np.asarray(multiplicities, dtype=np.int64))
        if m.ndim != 2 or m.shape[1] != self._blocks.observation_year_count or bool(np.any(m < 0)):
            raise ValueError(f"multiplicities must be (replicates, {self._blocks.observation_year_count}) non-negative "
                             "counts.")
        retained = np.broadcast_to(np.asarray(retained_years, dtype=np.int64), (m.shape[0],))
        if bool(np.any(retained <= 0)):
            raise ValueError("retained_years must be positive.")
        return m, retained
