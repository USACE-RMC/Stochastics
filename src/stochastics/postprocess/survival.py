"""The weighted stratified survival kernel and its RMC.Numerics encodings.

``TotalProbabilityAssembler`` collects per-event ``(value, weight, bin)`` triples for one recorded output over one realization and evaluates
the weighted empirical survival function ``S(x) = sum_e w_e 1(value_e > x)`` in both orientations: exceedance
probability at output levels (``compute_exceedance_probabilities``, strict exceedance) and output levels at
exceedance probabilities (``compute_levels``, the step function inverted with linear interpolation in
standard-normal Z space between the merged event support points, clamped to the end values outside the
support). Per-node Monte Carlo standard errors (``compute_standard_errors``) follow the stratified binomial form
``Var[S(x)] = sum_j w_j^2 p_j (1 - p_j) / (M_j - 1)`` over the bins, with ``p_j`` the weighted within-bin
exceedance fraction; bins with fewer than two contributing events contribute no variance.

Missing (NaN) outcomes follow the missing-event policy: ``"renormalize_within_bin"`` re-shares each bin's mass
among its surviving events (a bin losing every event, or keeping only zero-weight events, surrenders its mass
to ``unaccounted_mass``),
``"treat_as_non_exceeding"`` counts the missing mass as below every level (the semantics of the frequent-event
skip mass added through ``add_non_exceeding_mass``). ``add_non_exceeding_event`` records a sampled draw known to
be non-exceeding, keeping its bin membership for the variance and the redistribution without creating a
support point. The smallest value is an atom when it holds mass (or, as the only support point, when two or
more events tie at it): at every probability above the probability of exceeding it, ``compute_levels`` returns
that value, the generalized inverse of the step function.

The arithmetic is fixed: per-bin masses summed in event order, the suffix weight sums
accumulated from the largest value down (bin-local first, then global), the merged-tie positions clamped to
``1 - 1e-16`` before the Z transform. The .NET ``Array.Sort(keys, items)`` is .NET's introsort, unstable among
tied values, and the order of tied values decides the rounding of the suffix sums and the merged-tie weights
when their post-policy weights differ; the sorts here reproduce that introsort step for step whenever a span
holds tied values (``sort_pairs``), and use NumPy's sort otherwise, where every correct sort gives the same
arrays. Events must be added in ascending ``event_index`` within a realization for the tie handling to be
reproducible.

The post-processor's entry points sit on top of the assembler:

- ``prepare`` builds the kernel from per-event arrays and their channels and returns a ``Prepared`` view: the
  sorted layout, the merged support points, the atom, the per-bin layout and the two masses.
- ``levels_at`` reads levels at exceedance probabilities through the RMC.Numerics ``OrderedPairedData`` of the
  support (``support_table``: levels descending, positions ascending, ties allowed on both axes, Z-space
  probability transform), asked for the exceedance probability itself, so no ``1 - (1 - a)`` round trip
  enters; it equals ``compute_levels`` bit for bit, and it also reads a table with two
  equal positions (a zero-weight support point), which this module's ``compute_levels`` (a ``Linear``
  interpolator, kept for the analyzer) refuses.
- ``to_empirical`` encodes the same support as an RMC.Numerics ``EmpiricalDistribution`` in survival orientation
  (levels ascending, exceedance positions descending; the atom carried by one inserted point), the object the
  ensemble summaries of ``UncertaintyAnalysisResults`` consume.
- ``exceedance_at``, ``standard_errors_at`` and ``tail_effective_sample_size`` read the prepared kernel at level
  grids.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from stochastics._kernels import sampling as _sampling
from stochastics._dotnet.introsort import _intro_sort, sort_pairs  # noqa: F401 - re-exported
from pynumerics.distributions import Empirical, standard_cdf, standard_z

from pynumerics.data import Linear, OrderedPairedData
from pynumerics.enums import SortOrder, Transform
from pynumerics.sampling import stratify_x_values

__all__ = [
    "MISSING_EVENT_POLICIES",
    "Prepared",
    "TotalProbabilityAssembler",
    "create_aep_grid",
    "create_level_grid",
    "exceedance_at",
    "level_standard_errors_at",
    "levels_at",
    "prepare",
    "sort_pairs",
    "standard_errors_at",
    "support_table",
    "tail_effective_sample_size",
    "to_empirical",
]

MISSING_EVENT_POLICIES: tuple[str, ...] = ("renormalize_within_bin", "treat_as_non_exceeding")
"""The missing-event policies; a token's index is its ``MissingEventPolicy`` code."""

_POSITION_CAP = 1.0 - 1e-16
"""The largest cumulative position passed to the Z transform (the guard against a position of exactly 1)."""


def _floor_holds_mass(positions: np.ndarray, nodes: int, floor_tie_count: int) -> bool:
    """Whether the smallest support value is an atom of the level read.

    With two or more support points the smallest value is an atom when it holds mass (its cumulative position
    exceeds the one above it), whatever the number of events tied there; a lone support point is an atom when
    it holds mass or two or more routed events tie at it.
    """
    if nodes >= 2:
        return bool(positions[nodes - 1] > positions[nodes - 2])
    return nodes == 1 and (bool(positions[0] > 0.0) or floor_tie_count >= 2)

_INT32_MAX = 2147483647


def _first_index_above(sorted_values: np.ndarray, level: float) -> int:
    """Return the first index of an ascending span whose value strictly exceeds the level (its length when none)."""
    low, high = 0, sorted_values.size
    while low < high:
        mid = (low + high) >> 1
        if sorted_values[mid] <= level:
            low = mid + 1
        else:
            high = mid
    return low


def _validate_grid(levels: object, name: str) -> np.ndarray:
    """Return a one-dimensional float64 array of finite levels, or raise naming the argument."""
    if levels is None:
        raise TypeError(f"{name}: The grid array cannot be None.")
    array = np.asarray(levels, dtype=np.float64)
    if array.ndim != 1:
        raise ValueError(f"{name} must be one-dimensional; got shape {array.shape}.")
    if not bool(np.all(np.isfinite(array))):
        raise ValueError(f"{name}: Grid entries must be finite.")
    return array


class TotalProbabilityAssembler:
    """Assemble weighted event outcomes into a frequency curve by the total probability theorem.

    Parameters
    ----------
    missing_event_policy : {"renormalize_within_bin", "treat_as_non_exceeding"}, optional
        How events with a missing (NaN) outcome are treated.

    Examples
    --------
    >>> assembler = TotalProbabilityAssembler()
    >>> assembler.add(10.0, 0.5, 0)
    >>> assembler.add(20.0, 0.5, 0)
    >>> assembler.compute_exceedance_probabilities([5.0, 10.0, 20.0]).tolist()
    [1.0, 0.5, 0.0]
    """

    def __init__(self, missing_event_policy: str = "renormalize_within_bin") -> None:
        self._values: list[float] = []
        self._weights: list[float] = []
        self._bins: list[int] = []
        self._bin_count = 0
        self._non_exceeding_mass = 0.0
        self._sampled_masses: list[float] = []
        self._sampled_counts: list[int] = []
        self._sampled_count = 0
        self._policy = ""
        self.missing_event_policy = missing_event_policy
        self._prepared = False

    @property
    def missing_event_policy(self) -> str:
        """The missing-event policy token."""
        return self._policy

    @missing_event_policy.setter
    def missing_event_policy(self, value: str) -> None:
        if value not in MISSING_EVENT_POLICIES:
            raise ValueError(f"missing_event_policy must be one of {MISSING_EVENT_POLICIES}; got {value!r}.")
        if value != self._policy:
            self._policy = value
            self._prepared = False

    @property
    def event_count(self) -> int:
        """The number of events added since the last ``reset`` (sampled non-exceedances included)."""
        return len(self._values) + self._sampled_count

    @property
    def unaccounted_mass(self) -> float:
        """The mass surrendered under ``"renormalize_within_bin"`` by bins left without surviving mass."""
        self._ensure_prepared()
        return self._unaccounted

    @property
    def non_exceeding_mass(self) -> float:
        """The mass non-exceeding at every level: the added mass plus, under ``"treat_as_non_exceeding"``, the missing mass."""
        self._ensure_prepared()
        return self._effective_non_exceeding

    def reset(self) -> None:
        """Clear every accumulated event and mass so one instance serves many realizations."""
        self._values = []
        self._weights = []
        self._bins = []
        self._bin_count = 0
        self._non_exceeding_mass = 0.0
        self._sampled_masses = []
        self._sampled_counts = []
        self._sampled_count = 0
        self._prepared = False

    def add(self, value: float, weight: float, bin_index: int) -> None:
        """Add one event outcome.

        Parameters
        ----------
        value : float
            The recorded outcome; NaN marks a missing outcome handled by the policy.
        weight : float
            The event's probability-mass weight (finite, non-negative).
        bin_index : int
            The stratification bin the event was drawn from (non-negative).

        Raises
        ------
        ValueError
            If the weight is negative or not finite, the bin index is negative, or the value is infinite.
        """
        w = float(weight)
        if math.isnan(w) or math.isinf(w) or w < 0.0:
            raise ValueError("weight: The event weight must be a finite, non-negative number.")
        b = int(bin_index)
        if b < 0:
            raise ValueError("bin_index: The bin index must be non-negative.")
        v = float(value)
        if math.isinf(v):
            raise ValueError("value: The event value must be finite or NaN.")
        self._values.append(v)
        self._weights.append(w)
        self._bins.append(b)
        if b >= self._bin_count:
            self._bin_count = b + 1
        self._prepared = False

    def add_events(self, values: Sequence[float], weight: float, bin_index: int) -> None:
        """Add several event outcomes of one bin and one weight, as repeated ``add`` calls would.

        Parameters
        ----------
        values : array_like
            The outcomes in event order; NaN marks a missing outcome handled by the policy.
        weight : float
            Every event's probability-mass weight (finite, non-negative).
        bin_index : int
            The stratification bin the events were drawn from (non-negative).

        Raises
        ------
        ValueError
            If the weight is negative or not finite, the bin index is negative, or a value is infinite.
        """
        w = float(weight)
        if math.isnan(w) or math.isinf(w) or w < 0.0:
            raise ValueError("weight: The event weight must be a finite, non-negative number.")
        b = int(bin_index)
        if b < 0:
            raise ValueError("bin_index: The bin index must be non-negative.")
        array = np.asarray(values, dtype=np.float64).ravel()
        if bool(np.any(np.isinf(array))):
            raise ValueError("value: The event value must be finite or NaN.")
        if array.size == 0:
            return
        self._values.extend(array.tolist())
        self._weights.extend([w] * array.size)
        self._bins.extend([b] * array.size)
        if b >= self._bin_count:
            self._bin_count = b + 1
        self._prepared = False

    def add_non_exceeding_events(self, weight: float, bin_index: int, count: int) -> None:
        """Add sampled non-exceeding draws of one bin and weight, as repeated ``add_non_exceeding_event`` calls.

        Parameters
        ----------
        weight : float
            Every draw's finite, non-negative contribution.
        bin_index : int
            The non-negative sampling bin.
        count : int
            The number of draws (non-negative).

        Raises
        ------
        ValueError
            If the weight is not finite or negative, the bin index is negative, or the count is negative.
        """
        n = int(count)
        if n < 0:
            raise ValueError("count: The count must be non-negative.")
        w = float(weight)
        if not math.isfinite(w) or w < 0.0:
            raise ValueError("weight: The weight must be a finite, non-negative number.")
        b = int(bin_index)
        if b < 0 or b == _INT32_MAX:
            raise ValueError("bin_index: The bin index must be non-negative.")
        if n == 0:
            return
        while len(self._sampled_masses) < b + 1:
            self._sampled_masses.append(0.0)
            self._sampled_counts.append(0)
        self._sampled_masses[b] = float(_sampling.repeated_sum(self._sampled_masses[b], w, n))
        self._sampled_counts[b] += n
        self._sampled_count += n
        self._bin_count = max(self._bin_count, b + 1)
        self._prepared = False

    def add_non_exceeding_mass(self, weight: float) -> None:
        """Add analytically excluded mass that is non-exceeding at every level (no sampled draw).

        Parameters
        ----------
        weight : float
            The probability-mass weight (finite, non-negative).

        Raises
        ------
        ValueError
            If the weight is negative or not finite.
        """
        w = float(weight)
        if math.isnan(w) or math.isinf(w) or w < 0.0:
            raise ValueError("weight: The weight must be a finite, non-negative number.")
        self._non_exceeding_mass += w
        self._prepared = False

    def add_non_exceeding_event(self, weight: float, bin_index: int) -> None:
        """Add a sampled draw known to be non-exceeding, keeping its bin for the variance and the redistribution.

        Parameters
        ----------
        weight : float
            The finite, non-negative event contribution.
        bin_index : int
            The non-negative sampling bin.

        Raises
        ------
        ValueError
            If the weight is not finite or negative, or the bin index is negative.
        """
        w = float(weight)
        if not math.isfinite(w) or w < 0.0:
            raise ValueError("weight: The weight must be a finite, non-negative number.")
        b = int(bin_index)
        if b < 0 or b == _INT32_MAX:
            raise ValueError("bin_index: The bin index must be non-negative.")
        while len(self._sampled_masses) < b + 1:
            self._sampled_masses.append(0.0)
            self._sampled_counts.append(0)
        self._sampled_masses[b] += w
        self._sampled_counts[b] += 1
        self._sampled_count += 1
        self._bin_count = max(self._bin_count, b + 1)
        self._prepared = False

    def compute_exceedance_probabilities(self, levels: Sequence[float]) -> np.ndarray:
        """Evaluate the exceedance probability ``S(x) = sum_e w_e 1(value_e > x)`` at each level.

        Parameters
        ----------
        levels : array_like
            The output levels (any order; finite).

        Returns
        -------
        numpy.ndarray
            The exceedance probability at each level, index-aligned with the input.

        Raises
        ------
        TypeError
            If the levels are None.
        ValueError
            If a level is NaN or infinite.
        """
        grid = _validate_grid(levels, "levels")
        self._ensure_prepared()
        result = np.zeros(grid.size, dtype=np.float64)
        for i in range(grid.size):
            result[i] = self._suffix_weights[_first_index_above(self._sorted_values, float(grid[i]))]
        return result

    def compute_standard_errors(self, levels: Sequence[float], weighted: bool | str = False) -> np.ndarray:
        """Evaluate the per-node Monte Carlo standard error of the exceedance estimate at each level.

        ``Var[S(x)] = sum_j w_j^2 p_j (1 - p_j) / (M_j - 1)`` with ``w_j`` and ``M_j`` the post-policy bin
        mass and contributing event count and ``p_j`` the weighted within-bin exceedance fraction.

        With ``weighted`` the rows of a bin may carry unequal weights (a fixed quota whose rows multiply the
        quadrature weight by a conditional likelihood ratio): each bin's sum ``T_j = sum_i y_i`` of the
        contributions ``y_i = w_i 1(v_i > x)`` over its ``M_j`` rows has the sample-variance estimate
        ``M_j / (M_j - 1) sum_i (y_i - T_j / M_j)^2 = (M_j Q_j - T_j^2) / (M_j - 1)``, ``Q_j`` the sum of the
        squared weights above ``x`` (Cochran 1977, section 5.3). With equal weights in a bin it is the binomial form.
        It is the variance of the unnormalized stratified sum; a bin whose weights were self-normalized (the
        ``importance_weighted`` within-bin rule) is a ratio estimate whose normalization it does not linearize.

        With ``weighted="self-normalized"`` each bin is that ratio estimate (rows ``w_i = w_j r_i / sum r`` of fixed
        mass ``w_j``, a site-mixture fixed quota): its linearized variance is
        ``M_j / (M_j - 1) sum_i (w_i (1(v_i > x) - p_j))^2 = M_j / (M_j - 1) ((1 - p_j)^2 Q_j + p_j^2 (R_j - Q_j))``,
        ``R_j`` the sum of the bin's squared weights. With equal weights in a bin it too is the binomial form.

        Parameters
        ----------
        levels : array_like
            The output levels (any order; finite).
        weighted : bool or {"self-normalized"}, default False
            True uses the sample-variance form for unequal row weights; ``"self-normalized"`` the linearized
            variance of self-normalized bins.

        Returns
        -------
        numpy.ndarray
            The standard error at each level, index-aligned with the input.

        Raises
        ------
        TypeError
            If the levels are None.
        ValueError
            If a level is NaN or infinite.
        """
        if weighted not in (False, True, "self-normalized"):
            raise ValueError(f"weighted must be False, True or 'self-normalized'; got {weighted!r}.")
        ratio = weighted == "self-normalized"
        grid = _validate_grid(levels, "levels")
        self._ensure_prepared()
        squares = self._bin_suffix_squares() if weighted else None
        result = np.zeros(grid.size, dtype=np.float64)
        for i in range(grid.size):
            level = float(grid[i])
            variance = 0.0
            for j in range(self._bin_count):
                contributing = self._bin_contributing[j]
                mass = self._bin_masses[j]
                if contributing < 2 or mass <= 0.0:
                    continue
                start = self._bin_offsets[j]
                end = self._bin_offsets[j + 1]
                first_above = start + _first_index_above(self._bin_sorted_values[start:end], level)
                weight_above = 0.0 if first_above == end else float(self._bin_suffix_weights[first_above])
                if squares is not None:
                    square_above = 0.0 if first_above == end else float(squares[first_above])
                    if ratio:
                        p = min(max(weight_above / mass, 0.0), 1.0)
                        rest = max(float(squares[start]) - square_above, 0.0)
                        variance += contributing / (contributing - 1) * ((1.0 - p) ** 2 * square_above + p * p * rest)
                        continue
                    variance += max(contributing * square_above - weight_above * weight_above, 0.0) / (contributing - 1)
                    continue
                fraction = min(max(weight_above / mass, 0.0), 1.0)
                variance += mass * mass * fraction * (1.0 - fraction) / (contributing - 1)
            result[i] = math.sqrt(variance)
        return result

    def _bin_suffix_squares(self) -> np.ndarray:
        """Return the bin-local suffix sums of the squared post-policy weights, accumulated from the largest down.

        Returns
        -------
        numpy.ndarray
            ``squares[i]`` is the sum of the squared weights of ``bin_sorted_values[i:end]`` within the bin of
            position ``i`` (one longer than the values).
        """
        squares = np.zeros(self._bin_sorted_weights.size + 1, dtype=np.float64)
        for j in range(self._bin_count):
            start, end = self._bin_offsets[j], self._bin_offsets[j + 1]
            total = 0.0
            for k in range(end - 1, start - 1, -1):
                w = float(self._bin_sorted_weights[k])
                total += w * w
                squares[k] = total
        return squares

    def compute_levels(self, exceedance_probabilities: Sequence[float], is_logarithmic: bool = False) -> np.ndarray:
        """Evaluate the output level at each exceedance probability (the inverted survival step function).

        Parameters
        ----------
        exceedance_probabilities : array_like
            The exceedance probabilities (any order; each in the open interval (0, 1)).
        is_logarithmic : bool, default False
            True interpolates the levels in log space (the levels must then be positive).

        Returns
        -------
        numpy.ndarray
            The level at each probability, index-aligned with the input; probabilities outside the
            supported range clamp to the end values, probabilities above the exceedance probability of
            a smallest value that holds mass return that value, and the result is NaN everywhere when fewer than
            two routed events exist.
            An all-tied ensemble returns its tied value at every probability.

        Raises
        ------
        TypeError
            If the probabilities are None.
        ValueError
            If a probability is not in (0, 1).
        """
        if exceedance_probabilities is None:
            raise TypeError("exceedance_probabilities: The probabilities array cannot be None.")
        probabilities = np.asarray(exceedance_probabilities, dtype=np.float64)
        if probabilities.ndim != 1:
            raise ValueError(f"exceedance_probabilities must be one-dimensional; got shape {probabilities.shape}.")
        if probabilities.size and not bool(np.all((probabilities > 0.0) & (probabilities < 1.0))):
            raise ValueError("exceedance_probabilities: Exceedance probabilities must lie in the open interval (0, 1).")
        self._ensure_prepared()

        node_positions = np.empty(self._valid_count, dtype=np.float64)
        node_levels = np.empty(self._valid_count, dtype=np.float64)
        nodes, floor_tie_count = _sampling.tie_positions(self._sorted_values, self._sorted_weights, _POSITION_CAP,
                                                          node_positions, node_levels)
        positions = node_positions[:nodes].tolist()
        levels = node_levels[:nodes].tolist()

        result = np.full(probabilities.size, math.nan, dtype=np.float64)
        if len(positions) < 2:
            if _floor_holds_mass(node_positions, nodes, floor_tie_count):
                result.fill(levels[0])
            return result
        interpolator = Linear(positions, levels, x_transform=Transform.NORMAL_Z,
                              y_transform=Transform.LOGARITHMIC if is_logarithmic else Transform.NONE,
                              sort_order=SortOrder.ASCENDING)
        floor_is_atom = _floor_holds_mass(node_positions, nodes, floor_tie_count)
        floor_exceedance = positions[-2]
        floor_level = levels[-1]
        # One Interpolate(IList<double>) call: Numerics interpolates each probability in turn.
        result[:] = np.asarray(interpolator.interpolate(probabilities), dtype=np.float64)
        if floor_is_atom:
            result[probabilities > floor_exceedance] = floor_level
        return result

    def _ensure_prepared(self) -> None:
        """Apply the missing-event policy and build the sorted arrays, suffix sums and per-bin layout."""
        if self._prepared:
            return
        bin_count = self._bin_count
        values = np.asarray(self._values, dtype=np.float64)
        weights = np.asarray(self._weights, dtype=np.float64)
        bins = np.asarray(self._bins, dtype=np.int64)
        while len(self._sampled_masses) < bin_count:
            self._sampled_masses.append(0.0)
            self._sampled_counts.append(0)
        totals = _sampling.bin_totals(values, weights, bins, bin_count)
        bin_total_mass = totals[0].tolist()
        bin_valid_mass = totals[1].tolist()
        bin_valid_count = totals[2].tolist()
        bin_missing_count = totals[3].tolist()

        renormalize = self._policy == "renormalize_within_bin"
        unaccounted = 0.0
        effective = self._non_exceeding_mass
        bin_scale = [0.0] * bin_count
        bin_masses = [0.0] * bin_count
        bin_contributing = [0] * bin_count
        for j in range(bin_count):
            observed_mass = bin_valid_mass[j] + self._sampled_masses[j]
            observed_count = bin_valid_count[j] + self._sampled_counts[j]
            bin_total_mass[j] += self._sampled_masses[j]
            if renormalize:
                if observed_count > 0 and observed_mass > 0.0:
                    bin_scale[j] = bin_total_mass[j] / observed_mass
                    bin_masses[j] = bin_total_mass[j]
                else:
                    # No surviving mass to re-share the bin's mass among (no surviving event, or only
                    # zero-weight ones): the bin surrenders its mass.
                    bin_scale[j] = 0.0
                    bin_masses[j] = 0.0
                    unaccounted += bin_total_mass[j]
                bin_contributing[j] = observed_count
            else:
                bin_scale[j] = 1.0
                bin_masses[j] = bin_total_mass[j]
                bin_contributing[j] = observed_count + bin_missing_count[j]
            effective += self._sampled_masses[j] * bin_scale[j]
        if not renormalize:
            effective = float(_sampling.missing_mass(effective, values, weights))

        valid_count = sum(bin_valid_count)
        bin_offsets = [0] * (bin_count + 1)
        for j in range(bin_count):
            bin_offsets[j + 1] = bin_offsets[j] + bin_valid_count[j]
        bin_sorted_values = np.zeros(valid_count, dtype=np.float64)
        bin_sorted_weights = np.zeros(valid_count, dtype=np.float64)
        _sampling.scatter_bins(values, weights, bins, np.asarray(bin_scale, dtype=np.float64),
                               np.asarray(bin_offsets, dtype=np.int64), bin_sorted_values, bin_sorted_weights)
        for j in range(bin_count):
            start, end = bin_offsets[j], bin_offsets[j + 1]
            if end - start > 1:
                bin_sorted_values[start:end], bin_sorted_weights[start:end] = sort_pairs(
                    bin_sorted_values[start:end], bin_sorted_weights[start:end])
        bin_suffix_weights = np.zeros(valid_count + 1, dtype=np.float64)
        _sampling.bin_suffix_sums(bin_sorted_weights, np.asarray(bin_offsets, dtype=np.int64), bin_suffix_weights)
        if renormalize:
            for j in range(bin_count):
                bin_masses[j] = ((float(bin_suffix_weights[bin_offsets[j]]) if bin_valid_count[j] > 0 else 0.0)
                                 + self._sampled_masses[j] * bin_scale[j])

        sorted_values, sorted_weights = sort_pairs(bin_sorted_values, bin_sorted_weights)
        suffix_weights = np.zeros(valid_count + 1, dtype=np.float64)
        _sampling.suffix_sums(sorted_weights, suffix_weights)

        self._unaccounted = unaccounted
        self._effective_non_exceeding = effective
        self._bin_masses = bin_masses
        self._bin_contributing = bin_contributing
        self._bin_offsets = bin_offsets
        self._bin_sorted_values = bin_sorted_values
        self._bin_sorted_weights = bin_sorted_weights
        self._bin_suffix_weights = bin_suffix_weights
        self._valid_count = valid_count
        self._sorted_values = sorted_values
        self._sorted_weights = sorted_weights
        self._suffix_weights = suffix_weights
        self._prepared = True

    def __repr__(self) -> str:
        """Return a short description: events, bins and policy."""
        return (f"TotalProbabilityAssembler(events={self.event_count}, bins={self._bin_count}, "
                f"missing_event_policy={self._policy!r})")


def create_level_grid(minimum: float, maximum: float, nodes: int, is_logarithmic: bool = False) -> np.ndarray:
    """Create a grid of output levels spanning a range with linear or logarithmic spacing.

    Parameters
    ----------
    minimum : float
        The smallest level.
    maximum : float
        The largest level.
    nodes : int
        The number of grid nodes (at least 2).
    is_logarithmic : bool, default False
        True spaces the nodes logarithmically (requires a positive minimum).

    Returns
    -------
    numpy.ndarray
        An ascending array of ``nodes`` levels from the minimum to the maximum (the Numerics
        ``Stratify.XValues`` bin edges).

    Raises
    ------
    ValueError
        If ``nodes`` is below 2, the bounds are not finite and increasing, or logarithmic spacing
        is requested with a non-positive minimum.

    Examples
    --------
    >>> create_level_grid(0.0, 100.0, 11)[:3].tolist()
    [0.0, 10.0, 20.0]
    """
    count = int(nodes)
    low = float(minimum)
    high = float(maximum)
    if count < 2:
        raise ValueError("nodes: At least two grid nodes are required.")
    if math.isnan(low) or math.isinf(low) or math.isnan(high) or math.isinf(high) or low >= high:
        raise ValueError("maximum: The grid bounds must be finite with minimum < maximum.")
    if is_logarithmic and low <= 0.0:
        raise ValueError("minimum: Logarithmic spacing requires a positive minimum.")
    if count == 2:
        return np.array([low, high], dtype=np.float64)
    bins = stratify_x_values(low, high, count - 1, is_logarithmic).bins
    grid = np.zeros(count, dtype=np.float64)
    for i, bin_ in enumerate(bins):
        grid[i] = bin_.lower_bound
    grid[count - 1] = bins[-1].upper_bound
    return grid


def create_aep_grid(min_aep: float, max_aep: float, nodes: int) -> np.ndarray:
    """Create a grid of exceedance probabilities uniform in standard-normal Z, ordered frequent to rare.

    Parameters
    ----------
    min_aep : float
        The smallest (rarest) exceedance probability.
    max_aep : float
        The largest (most frequent) exceedance probability.
    nodes : int
        The number of grid nodes (at least 2).

    Returns
    -------
    numpy.ndarray
        A descending array of ``nodes`` probabilities from ``max_aep`` to ``min_aep`` (the ends exact).

    Raises
    ------
    ValueError
        If ``nodes`` is below 2 or the bounds are not probabilities in (0, 1) with ``min_aep < max_aep``.

    Examples
    --------
    >>> create_aep_grid(1e-3, 0.5, 3).tolist()
    [0.5, 0.06115908525386217, 0.001]
    """
    count = int(nodes)
    low = float(min_aep)
    high = float(max_aep)
    if count < 2:
        raise ValueError("nodes: At least two grid nodes are required.")
    if (math.isnan(low) or low <= 0.0 or low >= 1.0 or math.isnan(high) or high <= 0.0 or high >= 1.0
            or low >= high):
        raise ValueError("max_aep: The AEP bounds must be probabilities in (0, 1) with minAep < maxAep.")
    z_frequent = float(standard_z(high))
    z_rare = float(standard_z(low))
    grid = np.zeros(count, dtype=np.float64)
    for i in range(count):
        z = z_frequent + (z_rare - z_frequent) * i / (count - 1)
        grid[i] = float(standard_cdf(z))
    grid[0] = high
    grid[count - 1] = low
    return grid


# -- the post-processor's entry points -----------------------------------------------------------------------

CHANNEL_ROUTED = 0
"""Channel code: a routed value (NaN is missing) entering through ``add``."""
CHANNEL_MISSING = 1
"""Channel code: a missing value entering through ``add`` as NaN."""
CHANNEL_SKIPPED_MASS = 2
"""Channel code: non-exceeding mass outside every bin (``add_non_exceeding_mass``)."""
CHANNEL_SKIPPED_DRAW = 3
"""Channel code: a non-exceeding sampled draw keeping its bin (``add_non_exceeding_event``)."""
CHANNEL_NONE = 4
"""Channel code: zero mass, no call."""


@dataclass(frozen=True, eq=False)
class Prepared:
    """A prepared survival kernel for one (realization, target): the layout every read uses.

    Parameters
    ----------
    sorted_values : numpy.ndarray
        The valid (finite) values, ascending, in the introsort tie order.
    sorted_weights : numpy.ndarray
        Their post-policy weights.
    suffix_weights : numpy.ndarray
        ``suffix_weights[i]`` is the summed weight of ``sorted_values[i:]`` (one longer than the values; the
        last entry is 0), accumulated from the largest value down.
    support_values : numpy.ndarray
        The distinct valid values, descending (the merged support points).
    support_positions : numpy.ndarray
        Their cumulative-inclusive exceedance positions, ascending, each clamped to ``1 - 1e-16``.
    floor_is_atom : bool
        Whether the smallest value is an atom of the level read: it holds mass (with two or more support
        points), or holds mass or has two or more events tied at it (a lone support point).
    unaccounted_mass : float
        The mass surrendered by bins left without surviving mass (``renormalize_within_bin``).
    non_exceeding_mass : float
        The mass non-exceeding at every level.
    event_count : int
        The events added (sampled non-exceedances included).
    policy : str
        The missing-event policy.
    """

    sorted_values: np.ndarray
    sorted_weights: np.ndarray
    suffix_weights: np.ndarray
    support_values: np.ndarray
    support_positions: np.ndarray
    floor_is_atom: bool
    unaccounted_mass: float
    non_exceeding_mass: float
    event_count: int
    policy: str

    @property
    def support_count(self) -> int:
        """The number of merged support points."""
        return int(self.support_values.size)

    @property
    def floor_exceedance(self) -> float:
        """The atom's threshold: zero for an all-tied ensemble, NaN when no curve exists."""
        if self.support_count == 1 and self.floor_is_atom:
            return 0.0
        return float(self.support_positions[-2]) if self.support_count >= 2 else math.nan

    @property
    def has_level_curve(self) -> bool:
        """Two distinct support points, or a lone support point that holds mass or has two or more events tied at it."""
        return self.support_count >= 2 or (self.support_count == 1 and self.floor_is_atom)


def prepare(values: Any, weights: Any, bins: Any, channels: Any = None,
            missing_event_policy: str = "renormalize_within_bin") -> Prepared:
    """Build the survival kernel of one (realization, target) from per-event arrays in event order.

    Parameters
    ----------
    values : array_like
        The float64 values; NaN marks a missing value in a routed or missing cell.
    weights : array_like
        The event weights (finite, non-negative).
    bins : array_like
        The bins (strata); non-negative for every event that enters a bin.
    channels : array_like, optional
        The channel of each event (``CHANNEL_ROUTED`` ... ``CHANNEL_NONE``); by default routed. The bin of a
        skipped-mass or zero-mass event is ignored.
    missing_event_policy : {"renormalize_within_bin", "treat_as_non_exceeding"}, optional
        The policy for missing values.

    Returns
    -------
    Prepared
        The prepared kernel.

    Raises
    ------
    ValueError
        If the arrays disagree in length, a weight is negative or not finite, the bin of an event that enters a
        bin is negative, a channel code is unknown, or a value is infinite.

    Examples
    --------
    >>> p = prepare([10.0, 20.0, 20.0], [0.5, 0.25, 0.25], [0, 0, 0])
    >>> p.support_values.tolist(), p.support_positions.tolist()
    ([20.0, 10.0], [0.5, 1.0])
    """
    v = np.asarray(values, dtype=np.float64).ravel()
    w = np.asarray(weights, dtype=np.float64).ravel()
    b = np.asarray(bins).ravel()
    n = v.size
    c = np.zeros(n, dtype=np.int8) if channels is None else np.asarray(channels).ravel()
    if w.size != n or b.size != n or c.size != n:
        raise ValueError("values, weights, bins and channels must have the same length.")
    if not bool(np.all(np.isfinite(w) & (w >= 0.0))):
        raise ValueError("weight: The event weight must be a finite, non-negative number.")
    if c.dtype.kind not in "iuf" or not np.all(np.isin(c, np.arange(CHANNEL_ROUTED, CHANNEL_NONE + 1))):
        raise ValueError("Channel codes must lie in 0..4.")
    c = c.astype(np.int8, copy=False)
    binned = (c == CHANNEL_ROUTED) | (c == CHANNEL_MISSING) | (c == CHANNEL_SKIPPED_DRAW)
    if bool(np.any(b[binned] < 0)):
        raise ValueError("bin_index: The bin index must be non-negative.")
    added = (c == CHANNEL_ROUTED) | (c == CHANNEL_MISSING)
    if bool(np.any(np.isinf(v[added]))):
        raise ValueError("value: The event value must be finite or NaN.")
    assembler = TotalProbabilityAssembler(missing_event_policy)
    # Routed and missing events keep their order (the tie order depends on it); each skip channel accumulates
    # sequentially in event order, as repeated calls do, and the channels never interact before the
    # kernel is prepared, so filling them one after the other equals interleaved calls.
    assembler._values = np.where(c[added] == CHANNEL_MISSING, np.nan, v[added]).tolist()
    assembler._weights = w[added].tolist()
    assembler._bins = b[added].astype(np.int64).tolist()
    if assembler._bins:
        assembler._bin_count = max(assembler._bins) + 1
    for index in np.flatnonzero(c == CHANNEL_SKIPPED_MASS):
        assembler.add_non_exceeding_mass(float(w[index]))
    for index in np.flatnonzero(c == CHANNEL_SKIPPED_DRAW):
        assembler.add_non_exceeding_event(float(w[index]), int(b[index]))
    assembler._prepared = False
    return _view(assembler)


def _view(assembler: TotalProbabilityAssembler) -> Prepared:
    """Return the ``Prepared`` view of an assembler: its prepared arrays and merged support points."""
    assembler._ensure_prepared()
    positions = np.empty(assembler._valid_count, dtype=np.float64)
    levels = np.empty(assembler._valid_count, dtype=np.float64)
    nodes, floor_tie_count = _sampling.tie_positions(assembler._sorted_values, assembler._sorted_weights,
                                                     _POSITION_CAP, positions, levels)
    view = Prepared(sorted_values=assembler._sorted_values, sorted_weights=assembler._sorted_weights,
                    suffix_weights=assembler._suffix_weights, support_values=levels[:nodes].copy(),
                    support_positions=positions[:nodes].copy(),
                    floor_is_atom=_floor_holds_mass(positions, nodes, floor_tie_count),
                    unaccounted_mass=float(assembler.unaccounted_mass),
                    non_exceeding_mass=float(assembler.non_exceeding_mass), event_count=assembler.event_count,
                    policy=assembler.missing_event_policy)
    # The assembler stays attached (outside the dataclass fields) for the exceedance and standard-error reads.
    object.__setattr__(view, "_assembler", assembler)
    return view


def exceedance_at(prepared: Prepared, levels: Any) -> np.ndarray:
    """Return the strict exceedance probability ``S(x)`` at each level.

    Parameters
    ----------
    prepared : Prepared
        The kernel.
    levels : array_like
        Finite levels, any order.

    Returns
    -------
    numpy.ndarray
        ``S(x)`` at each level.
    """
    return prepared._assembler.compute_exceedance_probabilities(levels)


def _parent_standard_errors(values: np.ndarray, weights: np.ndarray, parent: np.ndarray, bins: np.ndarray,
                            channels: np.ndarray, levels: np.ndarray, policy: str) -> np.ndarray:
    """Delta-method errors for self-normalized magnitudes with a conditional pattern tilt.

    The bin estimate is T * H / O. T sums the combined weights, O sums the observed weights,
    and H sums the hits. The magnitude denominator underlies T. Differentiate with respect to
    each row's multiplicity, retaining both the original and missing-response normalizations.
    """
    variance = np.zeros(levels.size)
    active = (channels != CHANNEL_NONE) & (channels != CHANNEL_SKIPPED_MASS)
    for label in np.unique(bins[active]):
        at = active & (bins == label)
        w, a = weights[at], parent[at]
        if w.size < 2:
            continue
        valid = (channels[at] == CHANNEL_ROUTED) & np.isfinite(values[at])
        observed = valid | (channels[at] == CHANNEL_SKIPPED_DRAW)
        if policy == "treat_as_non_exceeding":
            observed[:] = True
        total, kept = w.sum(), w[observed].sum()
        if kept <= 0.:
            continue
        scale = total / kept
        # The influence vector at each level is base * H/O + scale * w * I(hit).
        base = w - total * (a / a.sum()) - scale * w * observed
        x = values[at][valid]
        order = np.argsort(x, kind="stable")
        offset = np.searchsorted(x[order], levels, side="right")

        def hit_sum(items: np.ndarray) -> np.ndarray:
            return np.r_[np.cumsum(items[valid][order][::-1])[::-1], 0.][offset]

        fraction = hit_sum(w) / kept
        squares = (fraction ** 2 * (base * base).sum() + scale ** 2 * hit_sum(w * w)
                   + 2 * scale * fraction * hit_sum(w * base))
        variance += w.size / (w.size - 1) * np.maximum(squares, 0.)
    return np.sqrt(variance)


def standard_errors_at(prepared: Prepared, levels: Any, weighted: bool | str = False) -> np.ndarray:
    """Return the stratified Monte Carlo standard error of ``S(x)`` at each level.

    Parameters
    ----------
    prepared : Prepared
        The kernel.
    levels : array_like
        Finite levels, any order.
    weighted : bool or {"self-normalized"}, default False
        The sample-variance form for unequal row weights within a stratum, or ``"self-normalized"`` the linearized
        variance of self-normalized strata (``TotalProbabilityAssembler.compute_standard_errors``); the binomial form
        otherwise.

    Returns
    -------
    numpy.ndarray
        The standard errors (``compute_standard_errors`` without ``weighted``).
    """
    return prepared._assembler.compute_standard_errors(levels, weighted)


def level_standard_errors_at(prepared: Prepared, exceedance_probabilities: Any, weighted: bool | str = False,
                             is_logarithmic: bool = False) -> np.ndarray:
    """Return the Monte Carlo standard error of the level read at each exceedance probability.

    The stratified interval of one standard error is inverted through the curve itself: at the level
    ``x = S^-1(a)`` the standard error ``s`` of ``S(x)`` (``standard_errors_at``) gives the levels at ``a - s`` and
    ``a + s`` (``levels_at``, the probabilities clamped into ``(0, 1)``), and the level's standard error is half
    their difference. Where the curve is smooth it is the delta method ``s / f(x)``, ``f = -dS/dx`` the local
    density; it needs no density estimate, and on the step function it reads the support points the interval spans.

    Parameters
    ----------
    prepared : Prepared
        The kernel.
    exceedance_probabilities : array_like
        Probabilities in the open interval (0, 1), any order.
    weighted : bool or {"self-normalized"}, default False
        The standard error form of ``standard_errors_at``.
    is_logarithmic : bool, default False
        Interpolate the levels in log space, as the curve's own level read does.

    Returns
    -------
    numpy.ndarray
        The standard errors, in the levels' units; NaN where no level is read.
    """
    probabilities = np.asarray(exceedance_probabilities, dtype=np.float64)
    table = support_table(prepared)
    centre = levels_at(prepared, probabilities, is_logarithmic, table)
    result = np.full(probabilities.size, math.nan)
    finite = np.isfinite(centre)
    if not finite.any():
        return result
    errors = standard_errors_at(prepared, centre[finite], weighted)
    low = np.clip(probabilities[finite] - errors, np.finfo(np.float64).tiny, 1.0 - 1e-16)
    high = np.clip(probabilities[finite] + errors, np.finfo(np.float64).tiny, 1.0 - 1e-16)
    upper = levels_at(prepared, low, is_logarithmic, table)
    lower = levels_at(prepared, high, is_logarithmic, table)
    result[finite] = 0.5 * (upper - lower)
    return result


def tail_effective_sample_size(prepared: Prepared, levels: Any) -> np.ndarray:
    """Return the Kish effective sample size of the events exceeding each level.

    ``(sum_{v > x} w)^2 / sum_{v > x} w^2`` over the post-policy weights of the valid events: the count that
    governs the Monte Carlo error of the row. The weights are divided by their largest value before squaring,
    which leaves the ratio unchanged and keeps the squares away from underflow.

    Parameters
    ----------
    prepared : Prepared
        The kernel.
    levels : array_like
        Finite levels, any order.

    Returns
    -------
    numpy.ndarray
        The tail effective sample size at each level (0 where no event exceeds).
    """
    grid = _validate_grid(levels, "levels")
    w = prepared.sorted_weights
    result = np.zeros(grid.size)
    largest = float(w.max()) if w.size else 0.0
    if largest <= 0.0:
        return result
    relative = w / largest
    first = np.cumsum(relative[::-1])[::-1]
    second = np.cumsum((relative * relative)[::-1])[::-1]
    starts = np.searchsorted(prepared.sorted_values, grid, side="right")
    for i, start in enumerate(starts.tolist()):
        if start >= w.size:
            continue
        if second[start] >= np.finfo(float).tiny:
            result[i] = first[start] * first[start] / second[start]
        else:
            # The largest weight may be outside this tail, underflowing the squared relative weights.
            peak = w[start:].max()
            if peak > 0.0:
                tail = w[start:] / peak
                result[i] = tail.sum() ** 2 / np.sum(tail * tail)
    return result


def support_table(prepared: Prepared) -> OrderedPairedData | None:
    """Return the support points as RMC.Numerics ``OrderedPairedData`` in interpolation order.

    X holds the levels descending and Y the exceedance positions ascending, both non-strict (ties allowed): the
    order of a ``Linear`` interpolator over (position, level), so a ``GetXFromY`` read interpolates
    from the same end point of each segment and rounds identically.

    Parameters
    ----------
    prepared : Prepared
        The kernel.

    Returns
    -------
    OrderedPairedData or None
        The table, or None when no level curve exists (no routed event, or a lone event without mass).
        An all-tied ensemble returns its tied value at every probability.
    """
    if not prepared.has_level_curve:
        return None
    return OrderedPairedData(prepared.support_values, prepared.support_positions, strict_x=False,
                             x_order=SortOrder.DESCENDING, strict_y=False, y_order=SortOrder.ASCENDING)


def levels_at(prepared: Prepared, exceedance_probabilities: Any, is_logarithmic: bool = False,
              table: OrderedPairedData | None = None) -> np.ndarray:
    """Read the level at each exceedance probability (the inverted survival step function).

    The read is ``OrderedPairedData.GetXFromY(a)`` on ``support_table`` with the probability transform
    ``NormalZ`` (and the level transform ``Logarithmic`` when requested), holding the end levels outside the
    support; above the atom's threshold the smallest value (it holds mass) is returned, as the step function does.

    Parameters
    ----------
    prepared : Prepared
        The kernel.
    exceedance_probabilities : array_like
        Probabilities in the open interval (0, 1), any order.
    is_logarithmic : bool, default False
        Interpolate the levels in log space (the levels must be positive).
    table : OrderedPairedData, optional
        A ``support_table`` built earlier for this kernel (reused across reads).

    Returns
    -------
    numpy.ndarray
        The levels; NaN everywhere when no routed event, or a lone event without mass, exists.
        An all-tied ensemble returns its tied value at every probability.

    Raises
    ------
    TypeError
        If the probabilities are None.
    ValueError
        If a probability is not in (0, 1).
    """
    if exceedance_probabilities is None:
        raise TypeError("exceedance_probabilities: The probabilities array cannot be None.")
    probabilities = np.asarray(exceedance_probabilities, dtype=np.float64)
    if probabilities.ndim != 1:
        raise ValueError(f"exceedance_probabilities must be one-dimensional; got shape {probabilities.shape}.")
    if probabilities.size and not bool(np.all((probabilities > 0.0) & (probabilities < 1.0))):
        raise ValueError("exceedance_probabilities: Exceedance probabilities must lie in the open interval (0, 1).")
    result = np.full(probabilities.size, math.nan)
    if prepared.support_count == 1 and prepared.floor_is_atom:
        result.fill(prepared.support_values[0])
        return result
    lookup = table if table is not None else support_table(prepared)
    if lookup is None or probabilities.size == 0:
        return result
    x_transform = Transform.LOGARITHMIC if is_logarithmic else Transform.NONE
    result[:] = np.asarray(lookup.get_x_from_y(probabilities, x_transform=x_transform,
                                               y_transform=Transform.NORMAL_Z), dtype=np.float64)
    if prepared.floor_is_atom:
        result[probabilities > prepared.floor_exceedance] = prepared.support_values[-1]
    return result


def to_empirical(prepared: Prepared, is_logarithmic: bool = False) -> Empirical | None:
    """Encode the survival function as an RMC.Numerics ``EmpiricalDistribution`` in survival orientation.

    The values are the support levels ascending and the probabilities their exceedance positions descending
    (ties allowed on both axes), so ``cdf`` returns ``1 - S(x)`` and ``inverse_cdf(q)`` reads the exceedance
    axis at ``1 - q`` with the Z-space transform and end holds. The floor atom is one inserted point
    ``(floor, floor_exceedance)``, which makes every probability above the threshold read the floor.

    Parameters
    ----------
    prepared : Prepared
        The kernel.
    is_logarithmic : bool, default False
        Interpolate the levels in log space.

    Returns
    -------
    pynumerics.distributions.Empirical or None
        The distribution, or None when no level curve exists (no routed event, or a lone event without mass).
        An all-tied ensemble returns its tied value at every probability.
    """
    if not prepared.has_level_curve:
        return None
    levels = prepared.support_values[::-1]
    positions = prepared.support_positions[::-1]
    if prepared.floor_is_atom:
        levels = np.concatenate([levels[:1], levels])
        positions = np.concatenate([positions[:1], [prepared.floor_exceedance], positions[1:]])
    table = OrderedPairedData(levels, positions, strict_x=False, x_order=SortOrder.ASCENDING, strict_y=False,
                              y_order=SortOrder.DESCENDING)
    distribution = Empirical.from_paired_data(table)
    # A constant atom needs no interpolation, so preserve even zero/negative levels in log mode.
    if is_logarithmic and prepared.support_count > 1:
        distribution.x_transform = Transform.LOGARITHMIC
    return distribution
