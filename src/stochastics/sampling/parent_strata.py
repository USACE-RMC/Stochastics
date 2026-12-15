"""Parent strata: full-support parent stratification composed with conditional SST pattern importance sampling.

The Python implementation of ``SstParentSampler`` and its functional
surface (``make_stratification``, ``create_parent_sampler``, ``sample_parent_events``,
``export_parent_events``).

A parent sampler composes a parametric ``SstEventSampler`` (its bands align parent magnitudes with
patterns; its IID band proposal is not used here) with a ``MagnitudeStratification`` of the parent
probability. Within each aligned band the conditional pattern proposal is the nominal pair mass
times ``depth ** pattern_depth_exponent`` (exponent 0 samples the nominal patterns), normalized
through the sampler's compensated cumulative table; the conditional likelihood ratio of a pair is its
nominal over its proposal probability. Rows have 14 columns (``PARENT_COLUMNS``): pair, storm,
placement, alignment band, parent bin, catalog depth, target depth, multiplier, parent probability,
parent weight, nominal and proposal conditional pair probabilities, conditional ratio, combined
weight.

- ``sample_fixed_quota_bin`` keeps the stratification's own quadrature (the four within-bin rules
  and the legacy tail bins): the two weights are integration contributions, never IID likelihoods.
- ``sample_iid_rows`` extends the interior cuts through 0 and 1, draws a bin from a proposal (the
  nominal masses by default) and the probability uniformly within it, and returns ordinary
  likelihood ratios ``mass / proposal``.

Under kNN pattern pairing (the aligned sampler's ``pattern_pairing="knn"``, ``stochastics.sampling.pattern_pairing``)
the pattern of a row is drawn from its magnitude's donor set ``N_K(d)`` instead of the aligned band: the nominal
conditional probability is ``q(j | d) = m_j / M(d)``, the proposal the same law tilted by
``depth ** pattern_depth_exponent`` within ``N_K(d)``, so with exponent 0 the conditional ratio is exactly 1 and a
row's weight is its parent weight alone. The band column still names the alignment band whose parent interval holds
the row's survival, and the batches of ``sample_parent_events`` gain the columns ``donor_pair_count`` and
``donor_storm_count``.

With ``annual=True`` the parent probability is an annual non-exceedance ``F``, mapped to the event
survival ``-log(F) / lambda``; a survival above 1 is the Poisson empty-year atom (zero rainfall,
pattern -1) unless ``zero_below_threshold`` is False, which keeps the continuous GEV below the
threshold. A generic annual law whose quantile at ``exp(-lambda)`` is negative resolves at threshold
zero and its own rate ``lambda0 = -ln G(0)``, so its survival exceeds 1 exactly when ``F < G(0)``; it
also writes the empty year for a draw of depth zero, and refuses a survival above 1 when
``zero_below_threshold`` is False. Annual draws must never be used as
Poisson events. Argument errors raise ``TypeError`` or ``ValueError``; unrepresentable draws raise
``RuntimeError``.
"""

from __future__ import annotations

import hashlib
import math
import operator
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from stochastics._dotnet.netmath import _exp, _log
from pynumerics.mathematics import expm1
from pynumerics.enums import ImportanceDistribution
from stochastics.sampling import products as _products
from stochastics.sampling.events import SstEventSampler, _cumulative, _select, _uniform_array
from stochastics.sampling.stratify import WITHIN_BIN_RULES, MagnitudeStratification
from stochastics.transposition.scaling import compute_scale_factor

if TYPE_CHECKING:
    from numpy.typing import ArrayLike

    from stochastics.sampling.site_mixture import SiteMixture

__all__ = [
    "PARENT_COLUMNS",
    "SST_DEFAULT_WITHIN_BIN_RULE",
    "SstParentSampler",
    "create_parent_sampler",
    "export_parent_events",
    "make_stratification",
    "sample_parent_events",
]

PARENT_COLUMNS: tuple[str, ...] = (
    "pair_index", "storm_index", "placement_index", "band_index", "parent_bin", "catalog_depth", "target_depth",
    "multiplier", "parent_probability", "parent_weight", "conditional_nominal_probability",
    "conditional_proposal_probability", "conditional_likelihood_ratio", "combined_weight")
"""The 14 columns of the parent-strata rows (the first five are integers stored as float64 in the row matrix)."""

SST_DEFAULT_WITHIN_BIN_RULE = "uniform_in_probability"
"""The within-bin rule the parent strata take for a stratification built without one.

The package default, ``stratified_in_probability``, has no ``WithinBinRule`` code, and the parent strata
identify their stratification by its XML element, so they refuse it. Of the rules they accept,
``uniform_in_probability`` is the one the within-bin study (``docs/technical-reference/within-bin-precision.md``)
never marks biased in the SST parent-strata layouts: ``importance_weighted`` scores better at 50 events a bin, but
its self-normalized ratio is marked biased at 10 events a bin, and ``uniform_in_probability`` is then the best
unbiased coded rule. A rule given explicitly is always kept.
"""


def with_sst_default_rule(magnitude: MagnitudeStratification) -> MagnitudeStratification:
    """Return the stratification with ``SST_DEFAULT_WITHIN_BIN_RULE`` when it was built without a rule.

    Parameters
    ----------
    magnitude : stochastics.sampling.stratify.MagnitudeStratification
        The stratification; it is never edited.

    Returns
    -------
    stochastics.sampling.stratify.MagnitudeStratification
        A copy carrying the SST default when ``magnitude.rule_is_default``, otherwise ``magnitude`` itself.
    """
    if not magnitude.rule_is_default:
        return magnitude
    copy = magnitude.clone()
    copy.rule = SST_DEFAULT_WITHIN_BIN_RULE
    return copy

_COLUMNS = PARENT_COLUMNS
_SCOPES = ("iid-event", "annual-maximum", "fixed-quota-event", "fixed-quota-annual")

_OUT_OF_RANGE = "Specified argument was out of the range of valid values."
"""The default ``ArgumentOutOfRangeException`` message."""

_RULE_TOKENS = {"UniformInVariate": "uniform_in_variate", "UniformInProbability": "uniform_in_probability",
                "Midpoint": "midpoint", "ImportanceWeighted": "importance_weighted"}


def _check_uniform_pair(first: np.ndarray, second: np.ndarray) -> None:
    """Raise unless two uniform arrays have equal lengths and values in ``[0, 1)`` (``CheckUniforms``)."""
    if first.size != second.size:
        raise ValueError("Uniform arrays must have equal lengths.")
    if not np.all(np.isfinite(first) & (first >= 0.0) & (first < 1.0)):
        raise ValueError("first is out of the range of valid values.")
    if not np.all(np.isfinite(second) & (second >= 0.0) & (second < 1.0)):
        raise ValueError("second is out of the range of valid values.")


def _write_empty_year(rows: np.ndarray, offset: int, weight: float) -> None:
    """Write the empty-year atom row (zero rainfall, pattern -1) carrying the parent weight."""
    rows[offset:offset + 4] = -1.0
    rows[offset + 5:offset + 8] = 0.0
    rows[offset + 10:offset + 13] = 1.0
    rows[offset + 13] = weight


def _check_buffer(buffer: object, name: str) -> None:
    """Raise unless a caller buffer is a writable C-contiguous float64 array (written in place, never copied)."""
    if buffer is None:
        raise TypeError(f"{name} must not be None.")
    if (not isinstance(buffer, np.ndarray) or buffer.dtype != np.float64 or not buffer.flags.c_contiguous
            or not buffer.flags.writeable):
        raise TypeError(f"{name} must be a writable C-contiguous float64 numpy.ndarray.")


def _tilted_proposal(target: np.ndarray, depths: np.ndarray, exponent: float) -> np.ndarray:
    """Return the conditional proposal ``target * exp(exponent * log(d) - max(exponent * log(d)))`` of one band.

    The maximum propagates a NaN; ``log`` and ``exp`` are the .NET conventions over the C runtime, so the values are
    those of a per-pair loop. At exponent zero every tilt is ``exp(+-0) = 1`` and the proposal is the
    target itself, without a transcendental call, unless a depth is zero (``0 * log 0`` is NaN).
    """
    if exponent == 0.0 and bool(np.all(depths > 0.0)):
        return target * 1.0
    logs = np.array([exponent * _log(float(d)) for d in depths.tolist()], dtype=np.float64)
    maximum = float(np.max(logs))
    return target * np.array([_exp(log - maximum) for log in logs.tolist()], dtype=np.float64)


class SstParentSampler:
    """Compose parent stratification with magnitude-aligned conditional SST pattern proposals.

    Parameters
    ----------
    aligned_sampler : stochastics.sampling.events.SstEventSampler
        A prepared parametric sampler (copied); its IID alignment-band proposal is not used.
    magnitude : stochastics.sampling.stratify.MagnitudeStratification
        The rainfall/volume stratification configuration (copied and initialized); skipping is not
        supported.
    pattern_depth_exponent : float, default 0
        The conditional proposal tilt, proportional to catalog depth to this power; 0 samples the
        nominal patterns.
    pattern_tilt : stochastics.sampling.site_mixture.SiteMixture, optional
        A site tilt over the depth table's pairs (kNN pairing only, in place of the exponent): each magnitude's
        pattern is drawn in proportion to its donor mass times the mixture's ratio ``h_j`` within ``N_K(d)``, and
        the row's conditional ratio restores the kNN law.

    Raises
    ------
    TypeError
        If an argument is missing or of the wrong type.
    ValueError
        If the sampler has no parent, the exponent is not finite, skipping is enabled, a
        conditional mass is not representable, or a site tilt is given without kNN pairing, with an exponent or
        over another item set.
    """

    def __init__(self, aligned_sampler: SstEventSampler, magnitude: MagnitudeStratification,
                 pattern_depth_exponent: float = 0.0, *, pattern_tilt: SiteMixture | None = None) -> None:
        if aligned_sampler is None:
            raise TypeError("aligned_sampler must not be None.")
        if magnitude is None:
            raise TypeError("magnitude must not be None.")
        if not isinstance(aligned_sampler, SstEventSampler):
            raise TypeError(f"aligned_sampler must be an SstEventSampler; got {type(aligned_sampler).__name__}.")
        if not isinstance(magnitude, MagnitudeStratification):
            raise TypeError(f"magnitude must be a MagnitudeStratification; got {type(magnitude).__name__}.")
        magnitude = with_sst_default_rule(magnitude)
        if aligned_sampler.parent is None:
            raise ValueError("aligned_sampler: A parametric parent is required.")
        exponent = float(pattern_depth_exponent)
        if not math.isfinite(exponent):
            raise ValueError("pattern_depth_exponent is out of the range of valid values.")
        if not math.isnan(magnitude.skip_event_aep):
            raise ValueError("magnitude: Parent probability skipping is not supported by this full-support sampler.")
        if magnitude.tail_bin:
            # The parent products identify the stratification by its XML element, which has no tail-bin
            # attribute, so a tail-bin quadrature would share the identity of the bounded one.
            raise ValueError("magnitude: A tail bin is not supported by the parent strata; their products identify "
                             "the stratification by its XML element.")
        # The same identity: the XML element refuses a rule without a WithinBinRule code.
        magnitude.require_coded_rule()
        if pattern_tilt is not None:
            from stochastics.sampling.site_mixture import SiteMixture  # noqa: PLC0415  (kept out of the import cycle)

            if not isinstance(pattern_tilt, SiteMixture):
                raise TypeError(f"pattern_tilt must be a SiteMixture; got {type(pattern_tilt).__name__}.")
            if aligned_sampler.pairing is None:
                raise ValueError("pattern_tilt: A site tilt acts within kNN donor sets; the sampler pairs by rank "
                                 "band.")
            if exponent != 0.0:
                raise ValueError("pattern_tilt: A site tilt replaces the depth exponent; give one or the other.")
            if pattern_tilt.nominal.size != aligned_sampler.depth_table.pair_count:
                raise ValueError("pattern_tilt: The site tilt is over another item set than the depth table's pairs.")
            table_nominal = np.asarray(aligned_sampler.depth_table.nominal_probabilities, dtype=np.float64)
            if not bool(np.allclose(pattern_tilt.nominal, table_nominal / math.fsum(table_nominal.tolist()),
                                    rtol=1e-12, atol=0.0)):
                raise ValueError("pattern_tilt: The site tilt's nominal law is not the depth table's pair law; build "
                                 "it over depth_table.nominal_probabilities.")
        self._aligned = aligned_sampler.clone()
        self._exponent = exponent
        self._tilt = pattern_tilt
        self._magnitude = magnitude.clone()
        self._magnitude.initialize()
        ends = [b.upper_bound for b in self._magnitude.stratification_bins]
        ends[-1] = 1.0
        self._ends = tuple(float(e) for e in ends)
        table = aligned_sampler.depth_table
        depths = table.depths
        storms = table.storm_indices
        nominal_probabilities = table.nominal_probabilities
        multiplicities = np.array(aligned_sampler.storm_multiplicities, dtype=np.int64)
        maximum_multiplicity = float(max(aligned_sampler.storm_multiplicities))
        self._nominal = np.zeros(table.pair_count, dtype=np.float64)
        self._proposal = np.zeros(table.pair_count, dtype=np.float64)
        self._pairs: list[np.ndarray] = []
        self._cumulative: list[np.ndarray] = []
        paired = aligned_sampler.pairing is not None
        for band in aligned_sampler.bands:
            if band.nominal_probability > 0.0:
                selected = np.flatnonzero((depths >= band.minimum_catalog_depth)
                                          & (depths <= band.maximum_catalog_depth) & (multiplicities[storms] > 0))
            else:
                selected = np.zeros(0, dtype=np.int64)
            self._pairs.append(selected)
            if selected.size == 0 or paired:
                # kNN pairing draws within each row's donor set, so the bands keep only their membership.
                self._cumulative.append(np.zeros(0, dtype=np.float64))
                continue
            target = nominal_probabilities[selected] * (multiplicities[storms[selected]] / maximum_multiplicity)
            # The left-to-right sum from zero (``cumsum`` is sequential, never pairwise).
            total = float(np.cumsum(target)[-1])
            proposal = _tilted_proposal(target, depths[selected], exponent)
            if not bool(np.all(np.isfinite(proposal) & (proposal > 0.0))):
                raise ValueError("pattern_depth_exponent: Conditional proposal loses positive pattern support; reduce "
                                 "the exponent.")
            try:
                cumulative = _cumulative(proposal)
            except ValueError as error:
                if exponent == 0.0:
                    raise
                # The tilt concentrates the band's proposal so that some pair's share no longer registers.
                raise ValueError(f"pattern_depth_exponent: The pattern-depth exponent {exponent!r} concentrates band "
                                 f"{band.index}'s proposal on its deepest pairs until a pair's share is below double "
                                 "precision; reduce the exponent.") from error
            self._cumulative.append(cumulative)
            nominal = target / total
            if not bool(np.all(nominal > 0.0)):
                raise ValueError("aligned_sampler: Nominal conditional mass underflows; reconcile exposure support.")
            self._nominal[selected] = nominal
            self._proposal[selected] = np.diff(cumulative, prepend=0.0)
        for array in (self._nominal, self._proposal):
            array.flags.writeable = False

    @property
    def aligned_sampler(self) -> SstEventSampler:
        """The prepared alignment law (its metrics are immutable and shared)."""
        return self._aligned

    @property
    def magnitude(self) -> MagnitudeStratification:
        """An independent (initialized) copy of the parent stratification configuration."""
        copy = self._magnitude.clone()
        copy.initialize()
        return copy

    @property
    def pattern_depth_exponent(self) -> float:
        """The conditional depth tilt (not a parent magnitude alteration)."""
        return self._exponent

    @property
    def pattern_tilt(self) -> SiteMixture | None:
        """The site tilt within the kNN donor sets (a ``SiteMixture``), or None."""
        return self._tilt

    @property
    def pattern_pairing(self) -> str:
        """The aligned sampler's pattern pairing: ``rank-band`` or ``knn``."""
        return self._aligned.pattern_pairing

    @property
    def pattern_neighbours(self) -> int:
        """The aligned sampler's ``K`` of kNN pairing."""
        return self._aligned.pattern_neighbours

    @property
    def bin_count(self) -> int:
        """The number of parent strata."""
        return len(self._ends)

    @property
    def support_pairs(self) -> tuple[np.ndarray, ...]:
        """The conditional pairs of each alignment band, ascending (read-only views)."""
        views = []
        for pairs in self._pairs:
            view = pairs.view()
            view.flags.writeable = False
            views.append(view)
        return tuple(views)

    def copy_probability_ends(self) -> np.ndarray:
        """Return an independent copy of the full-support cumulative parent-bin boundaries.

        Returns
        -------
        numpy.ndarray
            The bins' upper probabilities, the last exactly 1.
        """
        return np.array(self._ends, dtype=np.float64)

    def clone(self) -> SstParentSampler:
        """Return a worker with independent parent caches over the shared read-only tables (``Clone``).

        Returns
        -------
        SstParentSampler
            The worker sampler.
        """
        clone = object.__new__(SstParentSampler)
        clone.__dict__.update(self.__dict__)
        clone._aligned = self._aligned.clone()
        clone._magnitude = self._magnitude.clone()
        clone._magnitude.initialize()
        return clone

    def copy_support_rows(self, pair_indices: Sequence[int]) -> np.ndarray:
        """Copy authoritative selected support with both conditional probabilities (``CopySupportRows``).

        Parameters
        ----------
        pair_indices : sequence of int
            Eligible depth-table rows.

        Returns
        -------
        numpy.ndarray
            Shape ``(n, 8)``, the layout of ``SstEventSampler.copy_support_rows`` with the nominal and
            proposal conditional probabilities of this sampler in columns 6 and 7.
        """
        result = self._aligned.copy_support_rows(pair_indices)
        if self._aligned.pairing is not None:
            # A pair's conditional probabilities depend on its row's magnitude (the event checks read them there).
            return result
        pairs = np.asarray(pair_indices, dtype=np.int64).ravel()
        result[:, 6] = self._nominal[pairs]
        result[:, 7] = self._proposal[pairs]
        return result

    def conditional_ratio(self, pair_index: int) -> float:
        """Return the conditional nominal/proposal likelihood ratio of an eligible pair (``ConditionalRatio``).

        Parameters
        ----------
        pair_index : int
            An eligible depth-table row.

        Returns
        -------
        float
            The ratio.

        Raises
        ------
        ValueError
            If the pair is out of range or not eligible.
        RuntimeError
            Under kNN pairing, where the ratio depends on the row's magnitude (the rows carry it).
        """
        if self._aligned.pairing is not None:
            raise RuntimeError("Under kNN pattern pairing a pair's conditional ratio depends on its row's magnitude; "
                               "read the row's conditional_likelihood_ratio.")
        pair = operator.index(pair_index)
        if pair < 0 or pair >= self._nominal.size or not self._nominal[pair] > 0.0:
            raise ValueError("pair is out of the range of valid values.")
        return float(self._nominal[pair]) / float(self._proposal[pair])

    def sample_fixed_quota_bin(self, bin_index: int, magnitude_uniforms: Sequence[float],
                               pattern_uniforms: Sequence[float], annual: bool = False,
                               zero_below_threshold: bool = True, *, evaluate_depths: bool = True) -> np.ndarray:
        """Sample one fixed-quota bin, keeping the stratification's quadrature weights (``fill_fixed_quota_bin`` into new buffers).

        Parameters
        ----------
        bin_index : int
            The parent bin.
        magnitude_uniforms : sequence of float
            The within-bin magnitude uniforms.
        pattern_uniforms : sequence of float
            Independent conditional pair uniforms.
        annual : bool, default False
            True for annual GEV magnitudes, False for GPD event magnitudes.
        zero_below_threshold : bool, default True
            Represent the annual Poisson empty-event atom as zero; False keeps the continuous GEV below
            the threshold.
        evaluate_depths : bool, default True
            Evaluate each drawn pair's exact peak depth and the row's multiplier. False leaves both NaN for a later
            ``complete_pattern_depths`` over the rows of many bins, which reads each storm's catalog block once for
            all of them; the other columns, and the completed rows, are the same bit for bit.

        Returns
        -------
        numpy.ndarray
            Shape ``(n, 14)`` (``PARENT_COLUMNS``) with integration contributions, never IID likelihoods.
        """
        magnitudes = _uniform_array(magnitude_uniforms, "magnitude_uniforms")
        rows = np.zeros(magnitudes.size * 14, dtype=np.float64)
        self.fill_fixed_quota_bin(bin_index, magnitudes, pattern_uniforms, rows, np.zeros(magnitudes.size),
                                  np.zeros(magnitudes.size), annual, zero_below_threshold,
                                  evaluate_depths=evaluate_depths)
        return rows.reshape(-1, 14)

    def complete_pattern_depths(self, rows: np.ndarray) -> None:
        """Fill the exact peak depth and multiplier of rows sampled with ``evaluate_depths=False``, in place.

        Every row that names a pair and holds no depth yet takes its pair's exact-order peak depth (one
        ``TranspositionDepthTable.pair_peaks`` call over all of them, so each storm's catalog block is read once) and
        the multiplier ``compute_scale_factor(depth, target)``: the values ``sample_fixed_quota_bin`` writes.

        Parameters
        ----------
        rows : numpy.ndarray
            A writable float64 array of shape ``(n, 14)`` (``PARENT_COLUMNS``).

        Raises
        ------
        TypeError
            If ``rows`` is not a writable float64 array.
        ValueError
            If ``rows`` does not have 14 columns.
        RuntimeError
            If a multiplier is not representable.
        """
        if not isinstance(rows, np.ndarray) or rows.dtype != np.float64 or not rows.flags.writeable:
            raise TypeError("rows must be a writable float64 numpy.ndarray.")
        if rows.ndim != 2 or rows.shape[1] != 14:
            raise ValueError(f"rows must have shape (n, 14); got {rows.shape}.")
        pending = np.flatnonzero((rows[:, 0] >= 0.0) & np.isnan(rows[:, 5]))
        if pending.size == 0:
            return
        depths = self._aligned.depth_table.pair_peaks(rows[pending, 0].astype(np.int64))[0]
        for row, depth in zip(pending.tolist(), depths.tolist(), strict=True):
            rows[row, 5] = depth
            rows[row, 7] = compute_scale_factor(depth, float(rows[row, 6]))

    def fill_fixed_quota_bin(self, bin_index: int, magnitude_uniforms: Sequence[float],
                             pattern_uniforms: Sequence[float], rows: np.ndarray, probabilities: np.ndarray,
                             weights: np.ndarray, annual: bool = False, zero_below_threshold: bool = True, *,
                             evaluate_depths: bool = True) -> None:
        """Fill caller-owned buffers with one fixed-quota bin (``FillFixedQuotaBin``).

        Parameters
        ----------
        bin_index : int
            The parent bin.
        magnitude_uniforms : sequence of float
            The magnitude uniforms.
        pattern_uniforms : sequence of float
            The conditional pair uniforms.
        rows : numpy.ndarray
            A writable C-contiguous float64 buffer of exactly 14 times the uniform count values (any shape,
            for example ``(n, 14)``).
        probabilities : numpy.ndarray
            A writable C-contiguous float64 scratch of the uniform count (receives the parent probabilities).
        weights : numpy.ndarray
            A writable C-contiguous float64 scratch of the uniform count (receives the parent contributions).
        annual : bool, default False
            The annual versus event probability scope.
        zero_below_threshold : bool, default True
            The explicit annual lower-tail policy.
        evaluate_depths : bool, default True
            As in ``sample_fixed_quota_bin``: False leaves the depth and multiplier columns NaN for
            ``complete_pattern_depths``.

        Raises
        ------
        TypeError
            If an array is missing, or a buffer is not a writable C-contiguous float64 array.
        ValueError
            If the uniforms or a buffer length are invalid.
        RuntimeError
            If a draw is not representable.
        """
        magnitudes = _uniform_array(magnitude_uniforms, "magnitude_uniforms")
        patterns = _uniform_array(pattern_uniforms, "pattern_uniforms")
        _check_uniform_pair(magnitudes, patterns)
        if rows is None:
            raise TypeError("rows must not be None.")
        for buffer, name in ((rows, "rows"), (probabilities, "probabilities"), (weights, "weights")):
            _check_buffer(buffer, name)
        if rows.size != magnitudes.size * 14:
            raise ValueError("rows: Incorrect row-buffer length.")
        if magnitudes.size == 0 or probabilities.size != magnitudes.size or weights.size != magnitudes.size:
            raise ValueError("The uniforms, probabilities, and weights arrays must share the same non-zero length.")
        sampled_probabilities, sampled_weights = self._magnitude.sample_bin(bin_index, magnitudes)
        probabilities.reshape(-1)[:] = sampled_probabilities
        weights.reshape(-1)[:] = sampled_weights
        flat = rows.reshape(-1)
        bin_ = operator.index(bin_index)
        patterns_list = patterns.tolist()
        probability_list, weight_list = sampled_probabilities.tolist(), sampled_weights.tolist()
        targets = self._row_targets(probability_list, weight_list, annual)
        self._write_rows(flat, [(bin_, p, w) for p, w in zip(probability_list, weight_list, strict=True)],
                         patterns_list, annual, zero_below_threshold, targets, evaluate_depths)

    def sample_iid_rows(self, bin_uniforms: Sequence[float], magnitude_uniforms: Sequence[float],
                        pattern_uniforms: Sequence[float], proposal_probabilities: Sequence[float] | None = None,
                        annual: bool = False, zero_below_threshold: bool = True) -> np.ndarray:
        """Draw an IID parent-stratum mixture with complete parent and pattern likelihoods.

        Parameters
        ----------
        bin_uniforms : sequence of float
            Independent parent-stratum uniforms.
        magnitude_uniforms : sequence of float
            Uniform-in-probability draws within the full-support bins.
        pattern_uniforms : sequence of float
            Independent conditional pair uniforms.
        proposal_probabilities : sequence of float, optional
            Strictly positive parent-bin masses summing to 1 (default: the nominal masses).
        annual : bool, default False
            Annual GEV versus event GPD scope.
        zero_below_threshold : bool, default True
            The explicit annual lower-tail policy.

        Returns
        -------
        numpy.ndarray
            Shape ``(n, 14)``; the parent and combined weights are IID likelihood ratios.

        Raises
        ------
        TypeError
            If an array is missing.
        ValueError
            If the uniforms or the proposal are invalid.
        RuntimeError
            If a draw is not representable.
        """
        bins = _uniform_array(bin_uniforms, "bin_uniforms")
        magnitudes = _uniform_array(magnitude_uniforms, "magnitude_uniforms")
        patterns = _uniform_array(pattern_uniforms, "pattern_uniforms")
        _check_uniform_pair(bins, magnitudes)
        _check_uniform_pair(magnitudes, patterns)
        masses = [p - (0.0 if i == 0 else self._ends[i - 1]) for i, p in enumerate(self._ends)]
        proposal = masses if proposal_probabilities is None else [float(p) for p in proposal_probabilities]
        total = 0.0
        for value in proposal:
            total += value
        if (len(proposal) != self.bin_count or any(not math.isfinite(p) or p <= 0.0 for p in proposal)
                or abs(total - 1.0) > 1e-12):
            raise ValueError("proposal_probabilities: Every parent-bin proposal must be positive and sum to one.")
        cumulative = _cumulative(proposal)
        rows = np.zeros(bins.size * 14, dtype=np.float64)
        draws = []
        for bu, mu in zip(bins.tolist(), magnitudes.tolist(), strict=True):
            b = _select(cumulative, bu)
            lower = 0.0 if b == 0 else self._ends[b - 1]
            alpha = float(cumulative[b]) - (0.0 if b == 0 else float(cumulative[b - 1]))
            draws.append((b, lower + mu * masses[b], alpha))
        targets = self._row_targets([p for _, p, _ in draws],
                                    [masses[b] / a if a != 0.0 else math.nan for b, _, a in draws], annual)
        self._write_rows(rows, [(b, probability, masses[b] / alpha) for b, probability, alpha in draws],
                         patterns.tolist(), annual, zero_below_threshold, targets)
        return rows.reshape(-1, 14)

    def _row_targets(self, probabilities: list[float], weights: list[float], annual: bool) -> list[float | None]:
        """Return the parent quantile of every row that ``_write_rows`` takes from ``quantile_from_survival``.

        The survivals are those the row writer forms; the quantiles cross Numerics once (bitwise the scalar
        calls). A row the writer refuses or annualizes analytically gets None, and every row gets None when one
        survival would make the scalar quantile raise, so the writer then evaluates (and raises) row by row.
        """
        parent = self._aligned.parent
        targets: list[float | None] = [None] * len(probabilities)
        if parent is None:
            return targets
        rows, survivals = [], []
        for i, (probability, weight) in enumerate(zip(probabilities, weights, strict=True)):
            if (not math.isfinite(weight) or weight <= 0.0 or not math.isfinite(probability) or probability < 0.0
                    or probability >= 1.0):
                continue
            survival = -_log(probability) / parent.arrival_rate if annual else 1.0 - probability
            if annual and survival > 1.0:
                continue
            rows.append(i)
            survivals.append(survival)
        depths = parent._quantile_array(np.array(survivals, dtype=np.float64)) if rows else None
        if depths is not None:
            for i, depth in zip(rows, depths.tolist(), strict=True):
                targets[i] = depth
        return targets

    def _write_rows(self, rows: np.ndarray, draws: list[tuple[int, float, float]], uniforms: list[float],
                    annual: bool, zero_below: bool, quantiles: list[float | None], evaluate: bool = True) -> None:
        """Fill consecutive rows from their ``(bin, probability, weight)`` draws and pattern uniforms.

        Every row's magnitude and pattern are drawn first (under kNN pairing the patterns of the rows that hold an
        event come from their donor sets in one batch), then the drawn pairs' exact peaks in one ``pair_peaks`` call,
        then each row's scaling and weights: the rows ``WriteRow`` writes. Without ``evaluate`` the depths and
        multipliers are left NaN (``complete_pattern_depths``).
        """
        table = self._aligned.depth_table
        if self._aligned.pairing is None:
            chosen_rows: list[tuple[int, int, int, float, float]] = []
            for i, ((b, p, w), u) in enumerate(zip(draws, uniforms, strict=True)):
                magnitude = self._write_magnitude(rows, i * 14, b, p, w, annual, zero_below, quantiles[i])
                if magnitude is None:
                    continue
                band = self._aligned_band(magnitude[1])
                pair = int(self._pairs[band][_select(self._cumulative[band], u)])
                chosen_rows.append((i * 14, band, pair, magnitude[0], w))
            if evaluate:
                table.pair_peaks([pair for _, _, pair, _, _ in chosen_rows])
            for offset, band, pair, target, w in chosen_rows:
                self._write_pattern(rows, offset, band, pair, target, self._nominal[pair], self._proposal[pair], w,
                                    evaluate)
            return
        pending: list[tuple[int, float, float, float]] = []
        for i, ((b, p, w), u) in enumerate(zip(draws, uniforms, strict=True)):
            magnitude = self._write_magnitude(rows, i * 14, b, p, w, annual, zero_below, quantiles[i])
            if magnitude is not None:
                pending.append((i * 14, u, magnitude[0], magnitude[1]))
        if not pending:
            return
        chosen = self._aligned.pairing.select([t for _, _, t, _ in pending], [u for _, u, _, _ in pending],
                                              self._exponent, tilt=self._tilt)
        if evaluate:
            table.pair_peaks(chosen.pair_index)
        for k, (offset, _, target, survival) in enumerate(pending):
            self._write_pattern(rows, offset, self._aligned_band(survival), int(chosen.pair_index[k]), target,
                                float(chosen.nominal_probability[k]), float(chosen.proposal_probability[k]),
                                float(rows[offset + 9]), evaluate)

    def _aligned_band(self, survival: float) -> int:
        """Return the alignment band whose parent interval holds an event survival (capped at 1)."""
        bands = self._aligned.bands
        band = 0
        aligned_survival = survival if survival < 1.0 else 1.0
        while band < len(self._pairs) - 1 and (self._pairs[band].size == 0
                                               or aligned_survival <= 1.0 - bands[band].parent_cdf_upper):
            band += 1
        return band

    def _write_pattern(self, rows: np.ndarray, offset: int, band: int, pair: int, target: float, nominal: float,
                       proposal: float, weight: float, evaluate: bool = True) -> None:
        """Write a row's pattern, its scaling and its conditional and combined weights.

        Without ``evaluate`` the pair's exact depth and the multiplier are left NaN (``complete_pattern_depths``).
        """
        table = self._aligned.depth_table
        depth = table.pair_peak(pair)[0] if evaluate else math.nan
        rows[offset] = pair
        rows[offset + 1] = table.storm_indices[pair]
        rows[offset + 2] = table.placement_indices[pair]
        rows[offset + 3] = band
        rows[offset + 5] = depth
        rows[offset + 6] = target
        rows[offset + 7] = compute_scale_factor(depth, target) if evaluate else math.nan
        rows[offset + 10] = nominal
        rows[offset + 11] = proposal
        ratio = float(nominal) / float(proposal)
        rows[offset + 12] = ratio
        combined = weight * ratio
        rows[offset + 13] = combined
        if not math.isfinite(combined) or combined <= 0.0:
            raise RuntimeError("Combined sampling weight is not representable.")

    def _write_magnitude(self, rows: np.ndarray, offset: int, bin_index: int, probability: float, weight: float,
                         annual: bool, zero_below: bool, quantile: float | None) -> tuple[float, float] | None:
        """Write a row's parent draw; return its target and event survival, or None for the empty-year atom."""
        parent = self._aligned.parent
        assert parent is not None
        if not math.isfinite(weight) or weight <= 0.0:
            raise RuntimeError("Parent sampling weight is not representable.")
        if not math.isfinite(probability) or probability < 0.0 or probability >= 1.0:
            raise RuntimeError("Parent draw reached an unrepresentable endpoint; no tail clipping or redraw is "
                               "performed.")
        survival = -_log(probability) / parent.arrival_rate if annual else 1.0 - probability
        rows[offset + 4] = bin_index
        rows[offset + 8] = probability
        rows[offset + 9] = weight
        if annual and zero_below and survival > 1.0:
            _write_empty_year(rows, offset, weight)
            return None
        if annual and survival > 1.0:
            if not parent.is_generalized_pareto:
                raise NotImplementedError("Continuous annual lower tails require an analytic GEV/GPD parent.")
            log = -_log(survival)
            shape = parent.shape
            target = parent.threshold + parent.scale * (log if shape == 0.0 else expm1(shape * log) / shape)
            if not math.isfinite(target) or target < 0.0:
                raise RuntimeError("Annual parent produced negative or nonfinite rainfall.")
        elif annual and not parent.is_generalized_pareto:
            # A generic annual law: a zero depth (the threshold of a law with a negative floor quantile) is the
            # empty-year atom (``RainfallEventParent``).
            target = parent.quantile_from_survival(survival) if quantile is None else quantile
            if target <= 0.0 and zero_below:
                _write_empty_year(rows, offset, weight)
                return None
        else:
            target = parent.quantile_from_survival(survival) if quantile is None else quantile
        return target, survival

    def __repr__(self) -> str:
        return (f"SstParentSampler(bins={self.bin_count}, bands={len(self._pairs)}, "
                f"pattern_depth_exponent={self._exponent!r})")


# -- the functional surface ------------------------------------------------------------------------------

def _sampler_identity(sampler: SstParentSampler) -> str:
    """Bind the parent, alignment, quadrature, eligibility and conditional proposal (a site tilt by fingerprint)."""
    parts = [str(sampler.aligned_sampler.context_fingerprint), sampler.magnitude.to_xml(),
             float(sampler.pattern_depth_exponent)]
    if sampler.pattern_tilt is not None:
        parts.append(sampler.pattern_tilt.fingerprint)
    return hashlib.sha256(_products._json(parts)).hexdigest()


def make_stratification(*, number_of_bins: int = 20, min_aep: float = 1e-8, max_aep: float = .99,
                        scale: str = "Normal", rule: str = SST_DEFAULT_WITHIN_BIN_RULE) -> MagnitudeStratification:
    """Configure the same magnitude stratification the rainfall- and volume-frequency recipes use.

    Parameters
    ----------
    number_of_bins : int, default 20
        The number of parent strata, at least two.
    min_aep : float, default 1e-8
        The rare-end cut of the legacy quadrature.
    max_aep : float, default .99
        The frequent-end cut of the legacy quadrature.
    scale : str, default 'Normal'
        The scale name: ``Normal``, ``Gumbel``, ``Uniform`` or ``Log10Uniform`` (or the
        ``ImportanceDistribution`` token).
    rule : str, default 'uniform_in_probability'
        ``SST_DEFAULT_WITHIN_BIN_RULE``. The fixed-quota rule name: ``Midpoint``, ``UniformInProbability``, ``UniformInVariate`` or
        ``ImportanceWeighted`` (or the matching ``CODED_WITHIN_BIN_RULES`` token). IID mode always draws uniformly
        in probability within the full-support bins, whatever this rule. ``stratified_in_probability`` and
        ``importance_unbiased`` are refused, as ``SstParentSampler`` refuses them: the parent strata identify the
        stratification by its XML element, which has no code for either.

    Returns
    -------
    stochastics.sampling.stratify.MagnitudeStratification
        The validated, initialized stratification.

    Raises
    ------
    ValueError
        If the bin count is not an integer, the scale or rule is unknown, or the rule has no ``WithinBinRule`` code
        (``stratified_in_probability``, ``importance_unbiased``).
    """
    if isinstance(number_of_bins, bool) or int(number_of_bins) != number_of_bins:
        raise ValueError("number_of_bins must be an integer.")
    rule_token = _RULE_TOKENS.get(rule, rule)
    if rule_token not in WITHIN_BIN_RULES:
        raise ValueError(f"Unknown within-bin rule {rule!r}.")
    result = MagnitudeStratification(float(min_aep), float(max_aep), int(number_of_bins),
                                     ImportanceDistribution(scale), rule_token)
    # The parent sampler's refusal: the parent strata identify the stratification by its XML element.
    result.require_coded_rule()
    result.initialize()
    return result


def create_parent_sampler(aligned_sampler: SstEventSampler, magnitude: MagnitudeStratification, *,
                          pattern_depth_exponent: float = 0.,
                          pattern_tilt: SiteMixture | None = None) -> SstParentSampler:
    """Compose parent strata with magnitude-aligned conditional SST proposals.

    Parameters
    ----------
    aligned_sampler : stochastics.sampling.events.SstEventSampler
        A prepared parametric SST sampler; its alignment-band IID proposal is unused.
    magnitude : stochastics.sampling.stratify.MagnitudeStratification
        The configuration from ``make_stratification``, copied by the sampler.
    pattern_depth_exponent : float, default 0
        The conditional pair proposal is proportional to the nominal mass times the catalog depth to
        this power. Zero keeps nominal conditional pattern selection.
    pattern_tilt : stochastics.sampling.site_mixture.SiteMixture, optional
        A site tilt within the kNN donor sets (``SstParentSampler``), in place of the exponent.

    Returns
    -------
    SstParentSampler
        The prepared sampler sharing the aligned sampler's duration metrics.
    """
    return SstParentSampler(aligned_sampler, magnitude, float(pattern_depth_exponent), pattern_tilt=pattern_tilt)


def sample_parent_events(sampler: SstParentSampler, uniforms: ArrayLike, *, weight_scope: str = "iid-event",
                         proposal_probabilities: Sequence[float] | None = None,
                         below_threshold: str = "zero-event") -> dict[str, Any]:
    """Draw parent magnitudes and patterns with an explicit composed weight scope.

    Parameters
    ----------
    sampler : SstParentSampler
        The full-stack sampler from ``create_parent_sampler``.
    uniforms : array_like
        Shape ``(N, 3)``, independent values in ``[0, 1)``: parent-bin, magnitude and conditional joint
        pattern/placement uniforms. Fixed quotas ignore column zero and require equal nonempty counts
        in bin-major order.
    weight_scope : str, default 'iid-event'
        One of ``iid-event``, ``annual-maximum``, ``fixed-quota-event`` or ``fixed-quota-annual``.
    proposal_probabilities : array_like, optional
        Positive IID parent-bin proposal masses; omitted uses the nominal masses. Not accepted for
        fixed quotas.
    below_threshold : str, default 'zero-event'
        The annual lower-tail policy: ``zero-event`` for the Poisson atom, or ``scale`` for the
        continuous GEV. Negative continuous rainfall fails without clipping.

    Returns
    -------
    dict
        The scope, the policy, the proposal settings and the arrays. Only ``iid-event`` includes full
        event likelihood columns suitable for a consumer's Poisson-year product.

    Raises
    ------
    ValueError
        If the scope, the policy, the uniforms or the fixed-quota counts are invalid.
    """
    if weight_scope not in _SCOPES or below_threshold not in ("zero-event", "scale"):
        raise ValueError("Unknown weight scope or lower-tail policy.")
    values = np.asarray(uniforms, dtype=float)
    if values.ndim != 2 or values.shape[1] != 3 or not np.isfinite(values).all() or np.any((values < 0) | (values >= 1)):
        raise ValueError("uniforms must be a finite (N,3) array in [0,1).")
    annual = weight_scope in ("annual-maximum", "fixed-quota-annual")
    fixed = weight_scope.startswith("fixed-quota")
    ends = np.asarray(sampler.copy_probability_ends())
    if fixed:
        if proposal_probabilities is not None or len(values) == 0 or len(values) % len(ends):
            raise ValueError("Fixed quotas need equal positive counts per bin and no IID proposal.")
        count = len(values) // len(ends)
        rows = np.concatenate([sampler.sample_fixed_quota_bin(b, values[b * count:(b + 1) * count, 1],
                                                              values[b * count:(b + 1) * count, 2], annual,
                                                              below_threshold == "zero-event",
                                                              evaluate_depths=False).reshape(-1)
                               for b in range(len(ends))]).reshape(-1, 14)
        sampler.complete_pattern_depths(rows)
        proposal = None
    else:
        proposal = (np.diff(np.r_[0, ends]) if proposal_probabilities is None
                    else np.asarray(proposal_probabilities, dtype=float))
        rows = sampler.sample_iid_rows(values[:, 0], values[:, 1], values[:, 2], proposal.tolist(), annual,
                                       below_threshold == "zero-event").reshape(-1, 14)
    arrays = {key: rows[:, j].astype(np.int32 if j < 5 else np.float64) for j, key in enumerate(_COLUMNS)}
    if sampler.pattern_pairing == "knn":
        _donor_columns(sampler, arrays)
    if fixed:
        arrays["integration_weight"] = arrays["combined_weight"].copy()
    else:
        prefix = "annual" if annual else "event"
        arrays[prefix + "_likelihood_ratio"] = arrays["combined_weight"].copy()
        arrays["log_" + prefix + "_likelihood_ratio"] = np.log(arrays["combined_weight"])
    return {"weight_scope": weight_scope, "below_threshold": below_threshold,
            "proposal_probabilities": None if proposal is None else proposal.tolist(), "arrays": arrays,
            "sampling_identity": _sampler_identity(sampler)}


def _donor_columns(sampler: SstParentSampler, arrays: dict[str, np.ndarray]) -> None:
    """Add each row's donor-set size, in pairs and storms (zero for an empty year), to a kNN batch."""
    active = arrays["pair_index"] >= 0
    pairs = np.zeros(active.size, dtype=np.int64)
    storms = np.zeros(active.size, dtype=np.int64)
    if active.any():
        pairs[active], storms[active] = sampler.aligned_sampler.donor_counts(arrays["target_depth"][active])
    arrays["donor_pair_count"] = pairs
    arrays["donor_storm_count"] = storms


def _validate(arrays: Mapping[str, np.ndarray], metadata: Mapping[str, Any]) -> None:
    """Validate portable full-stack probability components without any sampler."""
    scope = metadata["weight_scope"]
    fixed = scope.startswith("fixed-quota")
    annual = scope in ("annual-maximum", "fixed-quota-annual")
    prefix = "annual" if annual else "event"
    extra = {"integration_weight"} if fixed else {prefix + "_likelihood_ratio", "log_" + prefix + "_likelihood_ratio"}
    if metadata.get("pattern_pairing") == "knn":
        extra |= {"donor_pair_count", "donor_storm_count"}
    if scope not in _SCOPES or set(arrays) != set(_COLUMNS) | extra:
        raise ValueError("Invalid composed weight scope or columns.")
    n = metadata["record_count"]
    if any(a.ndim != 1 or len(a) != n or not np.isfinite(a).all() for a in arrays.values()):
        raise ValueError("Invalid event array shape or values.")
    for key in _COLUMNS[:5]:
        if arrays[key].dtype.kind not in "iu":
            raise ValueError("Indices must be integers.")
    ends = np.asarray(metadata["parent_probability_ends"])
    bins = arrays["parent_bin"]
    if ends.ndim != 1 or not len(ends) or ends[-1] != 1 or not np.isfinite(ends).all() or np.any(np.diff(np.r_[0, ends]) <= 0):
        raise ValueError("Parent bins must cover full probability support.")
    if np.any((bins < 0) | (bins >= len(ends))):
        raise ValueError("Invalid parent bin.")
    p = arrays["parent_probability"]
    if np.any((p < 0) | (p >= 1)):
        raise ValueError("Parent probabilities must be in [0,1).")
    for key in ("parent_weight", "conditional_nominal_probability", "conditional_proposal_probability",
                "combined_weight"):
        if np.any(arrays[key] <= 0):
            raise ValueError("Positive component weights are required.")
    if np.any(arrays["conditional_nominal_probability"] > 1) or np.any(arrays["conditional_proposal_probability"] > 1):
        raise ValueError("Conditional probabilities exceed one.")
    if not np.allclose(arrays["conditional_likelihood_ratio"],
                       arrays["conditional_nominal_probability"] / arrays["conditional_proposal_probability"],
                       rtol=2e-13, atol=0):
        raise ValueError("Conditional weight does not match its probabilities.")
    if not np.allclose(arrays["combined_weight"], arrays["parent_weight"] * arrays["conditional_likelihood_ratio"],
                       rtol=2e-13, atol=0):
        raise ValueError("Combined weight differs from parent times conditional ratio.")
    if not fixed:
        alpha = np.asarray(metadata["parent_proposal_probabilities"], dtype=float)
        if (alpha.shape != ends.shape or not np.isfinite(alpha).all() or np.any(alpha <= 0)
                or not math.isclose(alpha.sum(), 1, rel_tol=1e-12)):
            raise ValueError("Invalid parent proposal support.")
        masses = np.diff(np.r_[0, ends])
        lower = np.r_[0, ends[:-1]]
        if (np.any((p < lower[bins]) | (p > ends[bins]))
                or not np.allclose(arrays["parent_weight"], masses[bins] / alpha[bins], rtol=2e-13, atol=0)):
            raise ValueError("Parent weight or probability disagrees with the IID mixture.")
        if (not np.array_equal(arrays[prefix + "_likelihood_ratio"], arrays["combined_weight"])
                or not np.allclose(arrays["log_" + prefix + "_likelihood_ratio"], np.log(arrays["combined_weight"]),
                                   rtol=2e-13, atol=2e-15)):
            raise ValueError("Full likelihood columns disagree with combined weights.")
    elif not np.array_equal(arrays["integration_weight"], arrays["combined_weight"]):
        raise ValueError("Integration weight mismatch.")
    empty = arrays["pair_index"] == -1
    if empty.any() and (not annual or metadata["below_threshold"] != "zero-event"):
        raise ValueError("Empty patterns require annual zero-event scope.")
    active = ~empty
    if np.any(arrays["pair_index"] < -1) or np.any(arrays["pair_index"] >= metadata["pair_count"]):
        raise ValueError("Invalid pair index.")
    if np.any(arrays["target_depth"] < 0) or np.any(arrays["multiplier"] < 0):
        raise ValueError("Negative rainfall scaling.")
    if not np.allclose(arrays["catalog_depth"][active] * arrays["multiplier"][active], arrays["target_depth"][active],
                       rtol=2e-13, atol=0):
        raise ValueError("Physical scaling identity failed.")
    if np.any(arrays["target_depth"][empty] != 0) or np.any(arrays["conditional_likelihood_ratio"][empty] != 1):
        raise ValueError("Invalid empty annual event.")


def export_parent_events(sampler: SstParentSampler, batch: Mapping[str, Any], path: str | Path, *,
                         provenance: Mapping[str, Any] | None = None) -> Path:
    """Export the complete parent and pattern components as a checked JSON/NPZ product.

    Parameters
    ----------
    sampler : SstParentSampler
        The full-stack sampler used for the draw.
    batch : dict
        The result from ``sample_parent_events``.
    path : path-like
        A new product directory, never overwritten.
    provenance : dict, optional
        Consumer-owned seeds and study provenance.

    Returns
    -------
    pathlib.Path
        The product directory (``stochastics.sst.parent-events``), readable with
        ``stochastics.sampling.products.read_product``.
    """
    _products._require_context(batch.get("sampling_identity"), _sampler_identity(sampler))
    metadata = _products._metadata(sampler.aligned_sampler)
    metadata.update(
        contract="stochastics.sst.parent-events", weight_scope=batch["weight_scope"],
        below_threshold=batch["below_threshold"],
        parent_probability_ends=[float(e) for e in sampler.copy_probability_ends()],
        parent_proposal_probabilities=batch["proposal_probabilities"],
        magnitude_configuration_xml=sampler.magnitude.to_xml(),
        pattern_depth_exponent=float(sampler.pattern_depth_exponent), record_count=len(batch["arrays"]["pair_index"]),
        provenance=provenance or {},
        semantics={"combined_weight": "parent_weight * conditional_likelihood_ratio; alignment-band mass is not "
                                      "multiplied again",
                   "fixed_quota": "native MagnitudeStratification quadrature including end-bin approximation; never "
                                  "IID",
                   "iid": "uniform probability in full-support parent strata; full event or annual likelihood",
                   "annual_log_weight": "IID event scope only: sum every event log likelihood; empty year zero",
                   "counts": "consumer-owned Poisson at the common arrival_rate"})
    proposal_identity = [metadata["identities"]["sampling"], metadata["magnitude_configuration_xml"],
                         metadata["pattern_depth_exponent"], metadata["parent_proposal_probabilities"],
                         metadata["weight_scope"], metadata["below_threshold"]]
    if sampler.pattern_tilt is not None:
        # Recorded only when set, so an untilted product's manifest and identities are unchanged.
        metadata["pattern_tilt"] = sampler.pattern_tilt.to_dict()
        proposal_identity.append(sampler.pattern_tilt.fingerprint)
    metadata["identities"]["parent_proposal"] = hashlib.sha256(_products._json(proposal_identity)).hexdigest()
    _validate(batch["arrays"], metadata)
    from stochastics.validation import validate_parent_support
    support = _products._support_reference(sampler, batch["arrays"], metadata)
    validate_parent_support(batch["arrays"], metadata, support)
    metadata["identities"]["generating_sampler"] = batch["sampling_identity"]
    folder = _products._directory(path)
    metadata["arrays"] = _products._write_arrays(folder, "events.npz", batch["arrays"])
    metadata["selected_support"] = _products._write_arrays(folder, "support.npz", support)
    (folder / "manifest.json").write_bytes(_products._json(metadata))
    return Path(folder)
