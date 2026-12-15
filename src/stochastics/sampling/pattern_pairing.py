"""kNN pattern pairing: which catalog patterns a parametric magnitude is paired with.

A parametric storm-transposition event draws a basin-average magnitude ``d`` from its parent and scales a catalog
(storm, placement) pair to it. *Pattern pairing* decides which pairs may carry ``d``. Two rules exist
(``PATTERN_PAIRINGS``):

- ``rank-band``, the rule of the ``SstEventSampler``: the eligible pairs, sorted by severity, are cut into
  bands of equal requested nominal mass, and a magnitude whose parent survival falls in a band's matched parent
  interval takes a pattern from that band. A rare magnitude therefore takes a pattern from the deepest band however
  far below it that band lies.
- ``knn`` (the default of new parametric designs): the pattern is drawn from the pairs nearest the magnitude on the
  severity axis. This module implements it.

**The severity axis.** A pair's severity is its basin-average depth at the parent's critical duration, the depth the
``TranspositionDepthTable`` holds (``severity``: the natural logarithm of that depth). The distance of a pair from a
target magnitude ``d`` is ``|log d - log d_pair|``.

**The donor set.** ``N_K(d)`` is the smallest set of pairs, taken in order of distance with every pair tied at the
boundary distance included, that holds at least ``K`` distinct storms (``pattern_neighbours``, default 50). One storm
can have thousands of placements at nearly one severity, so ``K`` counts storms, not pairs. Above the deepest pair
and below the shallowest the same rule reaches the top or bottom ``K`` storms. The set is deterministic and does not
depend on the order of the table.

**The donor law.** Each pair carries the mass ``m_j``, its nominal exposure times its placement mass times its
storm's multiplicity share (``donor_masses``: the pair weights of ``SstEventSampler``). Given ``d``, the pattern law is

``q(j | d) = m_j 1[j in N_K(d)] / M(d)``, ``M(d) = sum_{i in N_K(d)} m_i`` (``PatternPairing.conditional_mass``).

kNN pairing is part of the target model, not a proposal: an event drawn from ``q(j | d)`` carries no pattern weight,
and its log conditional ratio is exactly 0. A design that tilts the draw within ``N_K(d)``, toward deeper donors with
``pattern_depth_exponent`` ``gamma``, draws from ``q_tilt(j | d) proportional to m_j d_j^gamma`` over the same set and
records ``log[q(j | d) / q_tilt(j | d)]``, both normalized over ``N_K(d)``; the reweighted draws recover ``q(j | d)``.
A *site tilt* (``tilt``, a ``stochastics.sampling.site_mixture.SiteMixture`` over the table's pairs) draws from
``q_tilt(j | d) proportional to m_j h_j`` instead, ``h_j`` the mixture's ratio: the patterns that put a site's rain in
its tail are drawn more often at every magnitude, and the same log ratio restores ``q(j | d)``.

``PatternPairing`` sorts the eligible pairs once (``O(n log n)``) and finds each target's donor window in
``O(S log n)`` for ``S`` storms, independent of the window's size; draws in a window shared by many targets build its
tables once.
"""

from __future__ import annotations

import inspect
import math
import operator
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Protocol

import numpy as np

from stochastics._kernels import pairing as _compiled
from stochastics._kernels.sampling import kahan_sum


class PatternTilt(Protocol):
    """What a kNN donor selection reads from a pattern tilt (``stochastics.sampling.site_mixture.SiteMixture``).

    A protocol is never instantiated; any object with these three read-only attributes is a tilt.

    Attributes
    ----------
    nominal : numpy.ndarray
        The nominal law over the depth table's pairs, one value per pair.
    ratio : numpy.ndarray
        The tilt's likelihood ratio (proposal over nominal) per pair.
    fingerprint : str
        The tilt's identity; a selection caches the donors' factors under it.
    """

    @property
    def nominal(self) -> np.ndarray:
        """The nominal law over the pairs."""
        ...

    @property
    def ratio(self) -> np.ndarray:
        """The likelihood ratio per pair."""
        ...

    @property
    def fingerprint(self) -> str:
        """The tilt's identity."""
        ...


# A protocol is never constructed, but ``typing.Protocol`` gives it the signature ``(*args, **kwargs)``; the
# empty signature keeps that out of the documented API. Set after the class body so it is not a protocol member.
PatternTilt.__signature__ = inspect.Signature()  # type: ignore[attr-defined]

__all__ = [
    "DEFAULT_PATTERN_NEIGHBOURS",
    "DEFAULT_PATTERN_PAIRING",
    "PATTERN_PAIRINGS",
    "DonorSelection",
    "PatternPairing",
    "PatternTilt",
    "check_pattern_pairing",
    "donor_masses",
    "severity",
]

PATTERN_PAIRINGS: tuple[str, ...] = ("knn", "rank-band")
"""The pattern-pairing rules: ``knn``, the severity-nearest donor storms, and ``rank-band``, the alignment bands."""

DEFAULT_PATTERN_PAIRING: str = "knn"
"""The pattern pairing of a new parametric design."""

DEFAULT_PATTERN_NEIGHBOURS: int = 50
"""The default ``K`` of kNN pairing: the distinct storms the donor set holds at least."""


def check_pattern_pairing(pattern_pairing: str, pattern_neighbours: int) -> tuple[str, int]:
    """Return a checked pattern pairing and neighbour count.

    Parameters
    ----------
    pattern_pairing : str
        One of ``PATTERN_PAIRINGS``.
    pattern_neighbours : int
        ``K``, a whole number of at least 1 (checked against the catalog when the pairing is prepared).

    Returns
    -------
    tuple of (str, int)
        The pairing and ``K``.

    Raises
    ------
    ValueError
        If the pairing is unknown or ``K`` is not a whole number of at least 1.
    """
    if pattern_pairing not in PATTERN_PAIRINGS:
        raise ValueError(f"pattern_pairing must be one of {PATTERN_PAIRINGS}; got {pattern_pairing!r}.")
    if (isinstance(pattern_neighbours, bool) or not isinstance(pattern_neighbours, (int, np.integer))
            or int(pattern_neighbours) < 1):
        raise ValueError(f"pattern_neighbours must be a whole number of at least 1; got {pattern_neighbours!r}.")
    return str(pattern_pairing), int(pattern_neighbours)


def severity(depths: np.ndarray) -> np.ndarray:
    """Return the severity axis of pair depths: their natural logarithms.

    Parameters
    ----------
    depths : numpy.ndarray
        Positive, finite critical-duration basin-average depths.

    Returns
    -------
    numpy.ndarray
        ``log(depths)``, float64.

    Raises
    ------
    ValueError
        If a depth is not positive and finite.
    """
    values = np.asarray(depths, dtype=np.float64)
    if not np.all(np.isfinite(values) & (values > 0.0)):
        raise ValueError("Pattern severities need positive, finite depths.")
    return np.log(values)


def donor_masses(nominal_probabilities: np.ndarray, storm_indices: np.ndarray,
                 storm_multiplicities: Sequence[int]) -> np.ndarray:
    """Return the donor mass of every pair: nominal probability times its storm's multiplicity share.

    Parameters
    ----------
    nominal_probabilities : numpy.ndarray
        The pairs' nominal probabilities (exposure times placement mass, ``TranspositionDepthTable``).
    storm_indices : numpy.ndarray
        The pairs' catalog storms.
    storm_multiplicities : sequence of int
        The catalog storms' multiplicities (one each without a bootstrap).

    Returns
    -------
    numpy.ndarray
        ``nominal * multiplicity / max multiplicity``: the pair weights of ``SstEventSampler``.
    """
    counts = np.array(storm_multiplicities, dtype=np.int64)
    return nominal_probabilities * (counts[np.asarray(storm_indices)] / float(counts.max()))


@dataclass(frozen=True, eq=False)
class DonorSelection:
    """The pairs drawn for a batch of targets, with their donor sets' sizes and conditional probabilities.

    Parameters
    ----------
    pair_index : numpy.ndarray
        The drawn depth-table rows (int64).
    donor_pairs : numpy.ndarray
        The size of each target's donor set ``N_K(d)``, in pairs (int64).
    donor_storms : numpy.ndarray
        The distinct storms of each donor set, at least ``K`` (int64).
    conditional_mass : numpy.ndarray
        ``M(d)``, the total donor mass of each target.
    nominal_probability : numpy.ndarray
        ``q(j | d)`` of each drawn pair.
    proposal_probability : numpy.ndarray
        The probability the draw gave the pair: ``q(j | d)`` itself, or the tilted law within ``N_K(d)``.
    log_conditional_ratio : numpy.ndarray
        ``log[q(j | d) / proposal]``, exactly 0 without a tilt.
    """

    pair_index: np.ndarray
    donor_pairs: np.ndarray
    donor_storms: np.ndarray
    conditional_mass: np.ndarray
    nominal_probability: np.ndarray
    proposal_probability: np.ndarray
    log_conditional_ratio: np.ndarray


class PatternPairing:
    """The kNN donor index of a pair table: the severity axis, donor sets, donor weights and draws.

    Parameters
    ----------
    depths : numpy.ndarray
        The pairs' critical-duration basin-average depths (the depth table's), the severity of each pair.
    storm_indices : numpy.ndarray
        The pairs' catalog storms.
    masses : numpy.ndarray
        The pairs' donor masses (``donor_masses``); a pair of zero mass (dry, excluded or of an absent storm) is never
        a donor.
    neighbours : int
        ``K``, at least 1 and at most the number of storms with a pair of positive mass.

    Raises
    ------
    ValueError
        If the arrays differ in length, a mass is negative or not finite, an eligible depth is not positive and finite,
        or ``K`` is out of range.

    Examples
    --------
    >>> import numpy as np
    >>> pairing = PatternPairing(np.array([1.0, 2.0, 4.0, 8.0]), np.array([0, 1, 2, 3]), np.ones(4), 2)
    >>> sorted(pairing.donor_set(3.0).tolist())
    [1, 2]
    >>> float(pairing.conditional_mass([100.0])[0])
    2.0
    """

    def __init__(self, depths: np.ndarray, storm_indices: np.ndarray, masses: np.ndarray, neighbours: int) -> None:
        depths = np.asarray(depths, dtype=np.float64)
        storms = np.asarray(storm_indices, dtype=np.int64)
        masses = np.asarray(masses, dtype=np.float64)
        if depths.ndim != 1 or storms.shape != depths.shape or masses.shape != depths.shape:
            raise ValueError("depths, storm_indices and masses must be one-dimensional arrays of the same length.")
        if not np.all(np.isfinite(masses) & (masses >= 0.0)):
            raise ValueError("Donor masses must be finite and nonnegative.")
        eligible = np.flatnonzero(masses > 0.0)
        if eligible.size == 0:
            raise ValueError("No pair has positive donor mass.")
        logs = severity(depths[eligible])
        # Ascending severity, ties by pair index (a stable sort over pairs already in index order).
        order = np.argsort(logs, kind="stable")
        self._pairs = eligible[order]
        self._logs = np.ascontiguousarray(logs[order])
        self._masses = np.ascontiguousarray(masses[self._pairs])
        self._depths = depths
        self._pair_count = int(depths.size)
        if np.any(storms < 0):
            raise ValueError("Storm indices must be nonnegative.")
        # Compact storm numbers in ascending catalog order (a lookup, not a sort, of the 16-bit-or-wider ids).
        present = np.zeros(int(storms.max()) + 1, dtype=bool)
        present[storms[self._pairs]] = True
        lookup = np.cumsum(present) - 1
        compact = lookup[storms[self._pairs]].astype(np.int16 if present.sum() < 2**15 else np.int64)
        self._storm_count = int(present.sum())
        k = operator.index(neighbours) if not isinstance(neighbours, bool) else 0
        if k < 1 or k > self._storm_count:
            raise ValueError(f"pattern_neighbours must lie in [1, {self._storm_count}], the storms with a pair of "
                             f"positive mass; got {neighbours!r}.")
        self._neighbours = int(k)
        self._storms = storms
        # Each storm's severities, ascending: a stable sort by storm keeps the axis order within a storm.
        by_storm = np.argsort(compact, kind="stable")
        self._storm_logs = np.ascontiguousarray(self._logs[by_storm])
        self._storm_starts = np.searchsorted(compact[by_storm], np.arange(self._storm_count + 1)).astype(np.int64)
        self._position = np.full(depths.size, -1, dtype=np.int64)
        self._position[self._pairs] = np.arange(self._pairs.size, dtype=np.int64)
        self._total_mass = float(kahan_sum(self._masses))
        self._tilt_cache: tuple[str, np.ndarray] | None = None
        for array in (self._pairs, self._logs, self._masses, self._storm_logs, self._storm_starts, self._position):
            array.flags.writeable = False

    @property
    def neighbours(self) -> int:
        """``K``: the distinct storms every donor set holds at least."""
        return self._neighbours

    @property
    def storm_count(self) -> int:
        """The storms with a pair of positive mass."""
        return self._storm_count

    @property
    def donor_pair_count(self) -> int:
        """The pairs of positive mass (the severity axis)."""
        return int(self._pairs.size)

    @property
    def deepest_depth(self) -> float:
        """The deepest eligible pair's depth: targets above it share the top ``K`` storms."""
        return float(self._depths[self._pairs[-1]])

    @property
    def shallowest_depth(self) -> float:
        """The shallowest eligible pair's depth: targets below it share the bottom ``K`` storms."""
        return float(self._depths[self._pairs[0]])

    @property
    def total_mass(self) -> float:
        """The total donor mass of the eligible pairs (the Kahan sum in axis order)."""
        return self._total_mass

    def _targets(self, targets: Sequence[float]) -> np.ndarray:
        """Return the checked log targets (a zero target lies below every pair)."""
        values = np.array(targets, dtype=np.float64).ravel()
        if not np.all(np.isfinite(values) & (values >= 0.0)):
            raise ValueError("Pairing targets must be finite and nonnegative.")
        with np.errstate(divide="ignore"):
            return np.log(values)

    def _windows(self, targets: Sequence[float]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return each target's donor window on the axis and its distinct-storm count."""
        logs = self._targets(targets)
        lo = np.empty(logs.size, dtype=np.int64)
        hi = np.empty(logs.size, dtype=np.int64)
        storms = np.empty(logs.size, dtype=np.int64)
        if logs.size:
            _compiled.donor_windows(self._logs, self._storm_starts, self._storm_logs, logs, self._neighbours, lo, hi,
                                    storms)
        return lo, hi, storms

    def donor_set(self, target: float) -> np.ndarray:
        """Return the donor set ``N_K(d)`` of one target.

        Parameters
        ----------
        target : float
            The magnitude ``d``, finite and nonnegative, in the depth units.

        Returns
        -------
        numpy.ndarray
            The donor pairs' depth-table rows, in ascending severity (ties by row).
        """
        lo, hi, _ = self._windows([target])
        return np.array(self._pairs[int(lo[0]):int(hi[0])], dtype=np.int64)

    def donor_counts(self, targets: Sequence[float]) -> tuple[np.ndarray, np.ndarray]:
        """Return the size of each target's donor set, in pairs and in distinct storms.

        Parameters
        ----------
        targets : sequence of float
            The magnitudes.

        Returns
        -------
        tuple of numpy.ndarray
            The donor pairs and the donor storms of each target (int64).
        """
        lo, hi, storms = self._windows(targets)
        return hi - lo, storms

    def _factors(self, tilt: Any) -> np.ndarray:
        """Return a site tilt's factors along the sorted axis (cached by the tilt's fingerprint)."""
        from stochastics.sampling.site_mixture import SiteMixture  # noqa: PLC0415  (kept out of the import cycle)

        if not isinstance(tilt, SiteMixture):
            raise TypeError(f"tilt must be a SiteMixture; got {type(tilt).__name__}.")
        if tilt.nominal.size != self._pair_count:
            raise ValueError(f"The tilt holds {tilt.nominal.size} items; the pairing holds {self._pair_count} pairs.")
        cached = self._tilt_cache
        if cached is not None and cached[0] == tilt.fingerprint:
            return cached[1]
        factors = np.ascontiguousarray(tilt.ratio[self._pairs], dtype=np.float64)
        if not bool(np.all(np.isfinite(factors) & (factors > 0.0))):
            raise ValueError("A tilt factor of a donor pair is not positive and finite.")
        factors.flags.writeable = False
        self._tilt_cache = (tilt.fingerprint, factors)
        return factors

    def _precision_message(self, event: int, targets: Sequence[float], lo: np.ndarray, hi: np.ndarray,
                           factors: np.ndarray | None, exponent: float) -> str:
        """Describe a donor set whose cumulative table cannot hold one of its pairs (a share below the precision)."""
        start, stop = int(lo[event]), int(hi[event])
        masses = self._masses[start:stop]
        if factors is not None:
            weights, law = masses * factors[start:stop], "under the site tilt"
        elif exponent != 0.0:
            logs = self._logs[start:stop]
            weights, law = masses * np.exp(exponent * logs - float((exponent * logs).max())), "under the depth tilt"
        else:
            weights, law = masses, "of the donor masses"
        share = float(weights.min() / weights.sum())
        target = float(np.asarray(targets, dtype=np.float64).ravel()[event])
        return (f"The donor set of target {event} (depth {target!r}, {stop - start} pairs) holds a pair whose share "
                f"{law} is {share:.3g}, below what a cumulative double-precision table resolves; reconcile the "
                "exposures (or the tilt) so every donor's share is resolvable, or exclude the pair.")

    def _draw(self, targets: Sequence[float], uniforms: np.ndarray | None, pair_indices: np.ndarray | None,
              depth_exponent: float, tilt: Any = None) -> tuple[np.ndarray, ...]:
        """Run the compiled draw (``uniforms``) or check (``pair_indices``) over the targets' windows."""
        exponent = float(depth_exponent)
        if not math.isfinite(exponent):
            raise ValueError(f"depth_exponent must be finite; got {depth_exponent!r}.")
        if tilt is not None and exponent != 0.0:
            raise ValueError("A site tilt replaces the depth exponent; give one or the other.")
        factors = self._factors(tilt) if tilt is not None else None
        lo, hi, storms = self._windows(targets)
        count = lo.size
        if pair_indices is None:
            chosen = np.full(count, -1, dtype=np.int64)
            draws = uniforms
        else:
            pairs = np.asarray(pair_indices, dtype=np.int64).ravel()
            if pairs.size != count:
                raise ValueError("pair_indices must give one pair per target.")
            if np.any((pairs < 0) | (pairs >= self._pair_count)):
                raise ValueError("A pair index is outside the depth table.")
            chosen = self._position[pairs].copy()
            if np.any(chosen < 0):
                raise ValueError("A pair has no donor mass, so it is never a donor.")
            draws = np.zeros(count)
        nominal = np.empty(count)
        proposal = np.empty(count)
        totals = np.empty(count)
        if count:
            order = np.lexsort((hi, lo))
            width = int((hi - lo).max())
            if factors is None:
                failed = _compiled.donor_draws(self._masses, self._logs, lo, hi, order, draws, chosen, exponent,
                                               np.empty(width), np.empty(width), np.empty(width), nominal, proposal,
                                               totals)
            else:
                failed = _compiled.donor_draws_factor(self._masses, factors, lo, hi, order, draws, chosen,
                                                      np.empty(width), np.empty(width), np.empty(width), nominal,
                                                      proposal, totals)
            if failed <= -2:
                raise ValueError(self._precision_message(-2 - int(failed), targets, lo, hi, factors, exponent))
            if failed >= 0:
                raise ValueError(f"The pair of target {failed} is not a donor of its target.")
        return self._pairs[chosen], hi - lo, storms, totals, nominal, proposal

    def conditional_mass(self, targets: Sequence[float]) -> np.ndarray:
        """Return ``M(d) = sum_{i in N_K(d)} m_i``, the donor mass of each target.

        The donor law is ``q(j | d) = m_j / M(d)`` on ``N_K(d)``. A consumer that uses kNN as a proposal against the
        nominal pair law forms its marginal ``q(j) = sum_d g(d) q(j | d)`` from these masses and ``donor_set``.

        Parameters
        ----------
        targets : sequence of float
            The magnitudes.

        Returns
        -------
        numpy.ndarray
            The Kahan sum of the donor masses of each target, in axis order.
        """
        lo, hi, _ = self._windows(targets)
        result = np.empty(lo.size)
        for i, (start, stop) in enumerate(zip(lo.tolist(), hi.tolist(), strict=True)):
            result[i] = float(kahan_sum(self._masses[start:stop]))
        return result

    def select(self, targets: Sequence[float], uniforms: Sequence[float], depth_exponent: float = 0.0, *,
               tilt: PatternTilt | None = None) -> DonorSelection:
        """Draw one donor pair per target.

        Parameters
        ----------
        targets : sequence of float
            The magnitudes ``d``, finite and nonnegative.
        uniforms : sequence of float
            One uniform in ``[0, 1)`` per target, inverted through the window's compensated cumulative table (the
            first entry above the uniform).
        depth_exponent : float, default 0
            The tilt within the donor set: the draw is proportional to ``m_j d_j ** depth_exponent``. Zero draws
            ``q(j | d)`` itself.
        tilt : stochastics.sampling.site_mixture.SiteMixture, optional
            A site tilt over the table's pairs: the draw is proportional to ``m_j h_j``. It replaces the exponent.

        Returns
        -------
        DonorSelection
            The drawn pairs, the donor-set sizes, ``M(d)``, both conditional probabilities and the log ratio.

        Raises
        ------
        TypeError
            If the tilt is not a ``SiteMixture``.
        ValueError
            If a target, a uniform or the exponent is invalid, the lengths differ, both a tilt and an exponent are
            given, or the tilt is over another item set.
        """
        values = np.array(uniforms, dtype=np.float64).ravel()
        if not np.all(np.isfinite(values) & (values >= 0.0) & (values < 1.0)):
            raise ValueError("Pairing uniforms must lie in [0, 1).")
        if values.size != np.size(targets):
            raise ValueError("targets and uniforms must have the same length.")
        pairs, donor_pairs, donor_storms, totals, nominal, proposal = self._draw(targets, values, None, depth_exponent,
                                                                                 tilt)
        if float(depth_exponent) == 0.0 and tilt is None:
            ratio = np.zeros(pairs.size)
        else:
            ratio = np.log(nominal) - np.log(proposal)
        return DonorSelection(pairs, donor_pairs, donor_storms, totals, nominal, proposal, ratio)

    def conditional_probabilities(self, targets: Sequence[float], pair_indices: Sequence[int],
                                  depth_exponent: float = 0.0, *,
                                  tilt: PatternTilt | None = None) -> tuple[np.ndarray, np.ndarray]:
        """Return ``q(j | d)`` and the (tilted) draw probability of given pairs at their targets.

        Parameters
        ----------
        targets : sequence of float
            The magnitudes.
        pair_indices : sequence of int
            One depth-table row per target, which must be a donor of its target.
        depth_exponent : float, default 0
            The tilt the draw used.
        tilt : stochastics.sampling.site_mixture.SiteMixture, optional
            The site tilt the draw used (in place of the exponent).

        Returns
        -------
        tuple of numpy.ndarray
            The nominal and the proposal conditional probabilities.

        Raises
        ------
        ValueError
            If a pair is not a donor of its target.
        """
        _, _, _, _, nominal, proposal = self._draw(targets, None, np.asarray(pair_indices), depth_exponent, tilt)
        return nominal, proposal

    def __repr__(self) -> str:
        return (f"PatternPairing(pairs={self.donor_pair_count}, storms={self._storm_count}, "
                f"neighbours={self._neighbours})")

