"""Magnitude stratification: bins of equal width on an importance variate, and the six within-bin draws.

The stratified magnitude sampler of the RMC 2022 stratified-sampling routine (unpublished; no public reference). The non-exceedance range
``[1 - max_aep, 1 - min_aep]`` is cut into ``number_of_bins`` exhaustive bins of equal width on the
importance scale (``pynumerics.sampling.stratify_probabilities`` with the standard Normal,
Gumbel or Uniform distribution, or log10-uniform), the first bin weighing everything below its
upper edge and the last everything above its lower edge, so the weights sum to 1. Each bin is
sampled by one of six within-bin rules. For the first four tokens of ``WITHIN_BIN_RULES``
(``CODED_WITHIN_BIN_RULES``) the index is the rule's ``WithinBinRule`` code in the XML element (``to_xml``); the
last two have no code. For bin ``k`` with edges ``[a, b)``, weight ``P_k``, ``m`` events and the caller's
uniforms ``u_j`` in event order:

- ``"uniform_in_variate"``: the probability of the variate drawn uniformly between the bin's variate
  bounds, every event weighing ``P_k / m``. A quadrature convention: inside a wide bin it oversamples the
  rare end of the bin, so reads of exceedance inside the bin are biased high;
- ``"uniform_in_probability"``: ``p_j = a + u_j (b - a)``, weights ``P_k / m``;
- ``"midpoint"``: the bin's probability midpoint for every event, weights ``P_k / m``;
- ``"importance_weighted"``: the uniform-in-variate draw weighted by the true within-bin density
  ``dp/dv``, self-normalized over the batch so the bin mass is exact (consistent, biased at small ``m``);
- ``"stratified_in_probability"`` (the default for new stratifications): one draw in each of ``m``
  equal sub-slices of the bin, ``p_j = a + ((j + u_j) / m) (b - a)``, weights ``P_k / m``. Unbiased, with
  a variance no larger than ``"uniform_in_probability"``; with ``m = 1`` it is that rule bit for bit;
- ``"importance_unbiased"``: the uniform-in-variate draw ``v_j = v_a + u_j s`` (``s`` the variate span),
  ``p_j = F(v_j)``, weighted ``w_j = (dp/dv)(v_j) s / m`` without rescaling (the Horvitz-Thompson form,
  ``E[w_j] = P_k / m`` exactly). On the exhaustive end bins, whose weight ``P_k`` exceeds ``b - a``, the
  weights carry the factor ``P_k / (b - a)`` (exactly one on every interior bin), as the other rules give
  those draws the bin's full mass.

A configuration dictionary without a rule reads ``"uniform_in_variate"``, the rule of earlier releases. A
reader of the XML element falls back to ``UniformInVariate`` on a rule name it does not know, so the element
(``to_xml``) refuses the two rules without a code; recipes made with them carry each event's
probability and weight, which replay without the rule.

``"importance_unbiased"`` is a ``sample_bin``-level rule for direct stratified estimation: its weights are not
normalized, so a batch sums to the bin weight only in expectation, which breaks the recipe contract's weight-sum
check (each realization's fixed-quota weights sum to one). Every recipe generator that takes a stratification
(``generate_rainfall_frequency``, ``generate_volume_frequency``, ``generate_sst_fixed_quota`` with a parametric
design's stratification) refuses it at entry through ``require_recipe_rule``.

The bins are Numerics' ``Stratify.Probabilities`` and the variate transforms the Numerics standard
distributions' ``InverseCDF``, ``CDF`` and ``PDF`` (and ``log10(p + offset)`` / ``10**v - offset`` on the
log10-uniform scale, the offset 1 only when the lower probability is exactly 0); a bin's draws cross
into the Numerics array overloads once, which evaluate element by element in a fixed order, so
the bins, the draws and the weights are reproducible bit for bit on the same platform.
``skip_event_aep`` (NaN to disable) marks events too frequent to simulate (``should_skip``).

With ``tail_bin`` set (off by default), the last bin is a tail bin drawn over its full mass: its probabilities are
uniform on ``[p_{K-1}, 1)``, whatever the within-bin rule, with equal weights, so reads at every AEP inside and
beyond it are unbiased. ``with_tail_bin`` places the tail bin's inner edge at a chosen AEP: the interior bins tile
``[1 - max_aep, 1 - inner_min_aep]`` and the tail bin carries everything rarer. The bins themselves are the
ordinary exhaustive Numerics bins of the stratification's ``min_aep`` (the last bin's exhaustive weight is
already its full mass), so the XML element is the same; only the draws in the last bin differ.
Configuration round-trips through ``to_dict`` / ``from_dict``; ``tail_bin`` appears in the dictionary only when
set, so a configuration without it keeps its exact dictionary.
"""

from __future__ import annotations

import math
import operator
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from pynumerics.distributions import Gumbel, Normal, Uniform, UnivariateDistribution
from stochastics._dotnet.netmath import _log, _log10, _pow
from pynumerics.enums import ImportanceDistribution
from pynumerics.sampling import StratificationBin, stratify_probabilities
from stochastics._dotnet import format_double
from stochastics.sampling._text import Element

__all__ = [
    "DEFAULT_WITHIN_BIN_RULE",
    "CODED_WITHIN_BIN_RULES",
    "WITHIN_BIN_RULES",
    "MagnitudeStratification",
]

WITHIN_BIN_RULES: tuple[str, ...] = ("uniform_in_variate", "uniform_in_probability", "midpoint",
                                     "importance_weighted", "stratified_in_probability", "importance_unbiased")
"""The within-bin rule tokens; the index of a ``CODED_WITHIN_BIN_RULES`` token is its ``WithinBinRule`` code."""

CODED_WITHIN_BIN_RULES: tuple[str, ...] = WITHIN_BIN_RULES[:4]
"""The within-bin rule tokens with a ``WithinBinRule`` code, in code order (``to_xml`` refuses every other rule)."""

DEFAULT_WITHIN_BIN_RULE = "stratified_in_probability"
"""The rule of a new stratification built without one."""

_LEGACY_WITHIN_BIN_RULE = "uniform_in_variate"
"""The rule a configuration dictionary without one reads (the rule of earlier releases)."""

_RULE_NAMES: tuple[str, ...] = ("UniformInVariate", "UniformInProbability", "Midpoint", "ImportanceWeighted")
"""The ``WithinBinRule`` names the XML element writes, in token order."""

_LAST_UNIFORM = 1.0 - 2.0**-53
"""The largest double below one: the last uniform a sampler on ``[0, 1)`` receives and the largest tail-bin draw."""


class MagnitudeStratification:
    """Stratify the magnitude probability range on an importance variate and sample within bins.

    Parameters
    ----------
    min_aep : float, optional
        The smallest annual exceedance probability of the range (default 1e-8).
    max_aep : float, optional
        The largest annual exceedance probability of the range (default 0.99).
    number_of_bins : int, optional
        The number of bins (default 20; at least 2).
    scale : ImportanceDistribution or str, optional
        The importance variate (default the standard normal).
    rule : str, optional
        The within-bin rule, a ``WITHIN_BIN_RULES`` token. Omitted (or None), it is ``"stratified_in_probability"``
        and ``rule_is_default`` is True, so a parametric storm-transposition design copying the stratification may
        take its own default (``stochastics.sampling.parent_strata.SST_DEFAULT_WITHIN_BIN_RULE``).
    skip_event_aep : float, optional
        Events more frequent than this AEP are skipped (NaN, the default, disables skipping).
    tail_bin : bool, optional
        Draw the last bin over its full mass, uniformly in probability on ``[p_{K-1}, 1)`` with equal weights,
        whatever the rule (default False: the rule draws inside the bin's bounds).

    Raises
    ------
    TypeError
        If ``number_of_bins`` is not an integer or ``tail_bin`` is not a bool.
    ValueError
        If the scale or the rule is unknown.

    Examples
    --------
    >>> strata = MagnitudeStratification(min_aep=0.01, max_aep=0.9, number_of_bins=3, scale="uniform")
    >>> strata.initialize()
    >>> [round(b.weight, 12) for b in strata.stratification_bins]
    [0.396666666667, 0.296666666667, 0.306666666667]
    >>> probabilities, weights = strata.sample_bin(1, [0.25, 0.75])
    """

    def __init__(self, min_aep: float = 1e-8, max_aep: float = 0.99, number_of_bins: int = 20,
                 scale: ImportanceDistribution | str = ImportanceDistribution.NORMAL,
                 rule: str | None = None, skip_event_aep: float = math.nan,
                 tail_bin: bool = False) -> None:
        self._min_aep = float(min_aep)
        self._max_aep = float(max_aep)
        self._number_of_bins = operator.index(number_of_bins)
        self._scale = ImportanceDistribution(scale) if not isinstance(scale, ImportanceDistribution) else scale
        self._rule_is_default = rule is None
        self._rule = self._check_rule(DEFAULT_WITHIN_BIN_RULE if rule is None else rule)
        self._skip_event_aep = float(skip_event_aep)
        self._tail_bin = self._check_tail_bin(tail_bin)
        self._reset()

    @staticmethod
    def _check_tail_bin(tail_bin: object) -> bool:
        """Return the tail-bin flag or raise when it is not a bool."""
        if not isinstance(tail_bin, (bool, np.bool_)):
            raise TypeError(f"tail_bin must be a bool; got {type(tail_bin).__name__}.")
        return bool(tail_bin)

    @staticmethod
    def _check_rule(rule: str) -> str:
        """Return a known rule token or raise."""
        if rule not in WITHIN_BIN_RULES:
            raise ValueError(f"rule must be one of {WITHIN_BIN_RULES}; got {rule!r}.")
        return rule

    def _reset(self) -> None:
        """Discard the initialized bins (a range, count or scale edit)."""
        self._bins: tuple[StratificationBin, ...] = ()
        self._variate_lower = np.zeros(0, dtype=np.float64)
        self._variate_upper = np.zeros(0, dtype=np.float64)
        self._log10_offset = 0.0
        self._distribution: UnivariateDistribution | None = None
        self._initialized = False

    @classmethod
    def from_dict(cls, element: Mapping[str, Any]) -> MagnitudeStratification:
        """Rebuild a stratification from its configuration dictionary.

        Missing keys take the constructor defaults, except a missing ``rule``, which reads
        ``"uniform_in_variate"``: the rule of the dictionaries written before the default changed.

        Parameters
        ----------
        element : mapping
            ``type`` (``"MagnitudeStratification"``), ``min_aep``, ``max_aep``, ``number_of_bins``,
            ``scale``, ``rule``, ``skip_event_aep`` (``None`` for NaN) and, optionally, ``tail_bin``.

        Returns
        -------
        MagnitudeStratification
            The stratification, uninitialized.

        Raises
        ------
        TypeError
            If the element is not a mapping, or ``tail_bin`` is not a bool.
        ValueError
            If the element names another type or carries an unknown scale or rule.
        """
        if not isinstance(element, Mapping):
            raise TypeError(f"element must be a mapping; got {type(element).__name__}.")
        if element.get("type") != "MagnitudeStratification":
            raise ValueError(f"element must have type 'MagnitudeStratification'; got {element.get('type')!r}.")
        skip = element.get("skip_event_aep")
        return cls(float(element.get("min_aep", 1e-8)), float(element.get("max_aep", 0.99)),
                   operator.index(element.get("number_of_bins", 20)), element.get("scale", "normal"),
                   str(element.get("rule", _LEGACY_WITHIN_BIN_RULE)), math.nan if skip is None else float(skip),
                   element.get("tail_bin", False))

    @classmethod
    def with_tail_bin(cls, inner_min_aep: float = 1e-8, max_aep: float = 0.99, number_of_bins: int = 20,
                      scale: ImportanceDistribution | str = ImportanceDistribution.NORMAL,
                      rule: str | None = None,
                      skip_event_aep: float = math.nan) -> MagnitudeStratification:
        """Build a stratification whose ``number_of_bins - 1`` interior bins tile ``[inner_min_aep, max_aep]``.

        The last bin is a tail bin: its inner edge sits at ``inner_min_aep`` and it is drawn over its full mass,
        down to AEP 0. The stratification's ``min_aep`` is extended by one bin width on the importance variate,
        ``min_aep = 1 - G(G^{-1}(1 - inner_min_aep) + delta)`` with
        ``delta = (G^{-1}(1 - inner_min_aep) - G^{-1}(1 - max_aep)) / (number_of_bins - 1)``, so the exhaustive
        Numerics bins of that range have their last inner edge at ``inner_min_aep`` (to the rounding of the
        variate round trip, about 1e-9 relative) and the event count stays ``number_of_bins`` times the quota.

        Parameters
        ----------
        inner_min_aep : float, optional
            The AEP of the tail bin's inner edge, the rarest AEP the interior bins reach (default 1e-8).
        max_aep : float, optional
            The largest AEP of the range (default 0.99).
        number_of_bins : int, optional
            The number of bins, the tail bin included (default 20; at least 2).
        scale : ImportanceDistribution or str, optional
            The importance variate (default the standard normal).
        rule : str, optional
            The within-bin rule of the interior bins (default ``"stratified_in_probability"``).
        skip_event_aep : float, optional
            Events more frequent than this AEP are skipped (NaN, the default, disables skipping).

        Returns
        -------
        MagnitudeStratification
            The stratification with ``tail_bin`` set, uninitialized.

        Raises
        ------
        TypeError
            If ``number_of_bins`` is not an integer.
        ValueError
            If the range or the bin count is invalid, the scale or rule is unknown, or the extension by one bin
            width leaves the probability range (choose more bins or a less rare inner edge).

        Examples
        --------
        >>> strata = MagnitudeStratification.with_tail_bin(1e-8, 0.99, 20, "gumbel", "uniform_in_probability")
        >>> strata.tail_bin, f"{strata.min_aep:.6g}"
        (True, '3.49977e-09')
        """
        inner, high = float(inner_min_aep), float(max_aep)
        bins = operator.index(number_of_bins)
        member = ImportanceDistribution(scale) if not isinstance(scale, ImportanceDistribution) else scale
        if not (0.0 < inner < 1.0) or not (0.0 < high < 1.0) or not inner < high:
            raise ValueError("inner_min_aep and max_aep must be probabilities in (0, 1) with inner_min_aep < max_aep; "
                             f"got {inner_min_aep!r}, {max_aep!r}.")
        if bins < 2:
            raise ValueError(f"number_of_bins must be at least 2; got {number_of_bins!r}.")
        probe = cls(inner, high, bins, member, rule, skip_event_aep)
        probe._resolve_distribution(1.0 - high)
        lower = probe._to_variate(1.0 - high)
        upper = probe._to_variate(1.0 - inner)
        outer = probe._from_variate(upper + (upper - lower) / (bins - 1))
        extended = 1.0 - outer
        if not (0.0 < extended < inner):
            raise ValueError("Extending the range by one bin width on the importance variate leaves the probability "
                             f"range (min_aep would be {extended!r}); choose more bins or a less rare inner_min_aep.")
        return cls(extended, high, bins, member, rule, skip_event_aep, True)

    @property
    def min_aep(self) -> float:
        """The smallest AEP of the range; changing it uninitializes the bins."""
        return self._min_aep

    @min_aep.setter
    def min_aep(self, value: float) -> None:
        value = float(value)
        if value != self._min_aep:
            self._min_aep = value
            self._reset()

    @property
    def max_aep(self) -> float:
        """The largest AEP of the range; changing it uninitializes the bins."""
        return self._max_aep

    @max_aep.setter
    def max_aep(self, value: float) -> None:
        value = float(value)
        if value != self._max_aep:
            self._max_aep = value
            self._reset()

    @property
    def number_of_bins(self) -> int:
        """The number of bins; changing it uninitializes the bins."""
        return self._number_of_bins

    @number_of_bins.setter
    def number_of_bins(self, value: int) -> None:
        value = operator.index(value)
        if value != self._number_of_bins:
            self._number_of_bins = value
            self._reset()

    @property
    def scale(self) -> ImportanceDistribution:
        """The importance variate; changing it uninitializes the bins."""
        return self._scale

    @scale.setter
    def scale(self, value: ImportanceDistribution | str) -> None:
        member = ImportanceDistribution(value) if not isinstance(value, ImportanceDistribution) else value
        if member is not self._scale:
            self._scale = member
            self._reset()

    @property
    def rule(self) -> str:
        """The within-bin rule token (changing it keeps the bins)."""
        return self._rule

    @rule.setter
    def rule(self, value: str) -> None:
        self._rule = self._check_rule(value)
        self._rule_is_default = False

    @property
    def rule_is_default(self) -> bool:
        """True when no rule was given (the constructor's default): a design may then take its own default.

        A configuration dictionary always carries its rule, so a stratification read by ``from_dict`` has an
        explicit rule.
        """
        return self._rule_is_default

    @property
    def skip_event_aep(self) -> float:
        """The AEP above which events are skipped (NaN: never)."""
        return self._skip_event_aep

    @skip_event_aep.setter
    def skip_event_aep(self, value: float) -> None:
        self._skip_event_aep = float(value)

    @property
    def tail_bin(self) -> bool:
        """Whether the last bin is drawn over its full mass, uniformly in probability on ``[p_{K-1}, 1)``."""
        return self._tail_bin

    @tail_bin.setter
    def tail_bin(self, value: bool) -> None:
        self._tail_bin = self._check_tail_bin(value)

    @property
    def is_initialized(self) -> bool:
        """Whether ``initialize`` has built the bins for the current configuration."""
        return self._initialized

    @property
    def stratification_bins(self) -> tuple[StratificationBin, ...]:
        """The bins in increasing non-exceedance probability (empty before ``initialize``)."""
        return self._bins

    def validate(self) -> tuple[bool, list[str]]:
        """Validate the configuration.

        Returns
        -------
        tuple of (bool, list of str)
            Whether the configuration passes, and the validation message for each problem.
        """
        messages = []
        if math.isnan(self._min_aep) or self._min_aep <= 0 or self._min_aep >= 1:
            messages.append("Error: MinAep must be a probability in the open interval (0, 1) for the magnitude "
                            "stratification.")
        if math.isnan(self._max_aep) or self._max_aep <= 0 or self._max_aep >= 1:
            messages.append("Error: MaxAep must be a probability in the open interval (0, 1) for the magnitude "
                            "stratification.")
        if not math.isnan(self._min_aep) and not math.isnan(self._max_aep) and self._min_aep >= self._max_aep:
            messages.append("Error: MinAep must be smaller than MaxAep for the magnitude stratification.")
        if self._number_of_bins < 2:
            messages.append("Error: NumberOfBins must be at least 2 for the magnitude stratification.")
        if not math.isnan(self._skip_event_aep) and (self._skip_event_aep <= 0 or self._skip_event_aep >= 1):
            messages.append("Error: SkipEventAep must be NaN (disabled) or a probability in the open interval (0, 1) "
                            "for the magnitude stratification.")
        return (not messages, messages)

    def initialize(self) -> None:
        """Build the exhaustive bins on the importance scale and their variate bounds.

        Raises
        ------
        RuntimeError
            If the configuration is invalid.
        """
        is_valid, messages = self.validate()
        if not is_valid:
            raise RuntimeError("The magnitude stratification is invalid: " + " ".join(messages))
        lower = 1.0 - self._max_aep
        upper = 1.0 - self._min_aep
        if not 0.0 < lower < upper < 1.0:
            raise ValueError("min_aep and max_aep must give distinct, interior CDF bounds at double precision.")
        bins = stratify_probabilities(lower, upper, self._number_of_bins, self._scale, True).bins
        if any(not (0.0 < b.lower_bound < b.upper_bound < 1.0 and b.weight > 0.0) for b in bins):
            raise ValueError("The AEP range and number_of_bins produce collapsed probability bounds.")
        self._bins = tuple(bins)
        self._resolve_distribution(lower)
        self._variate_lower = self._to_variates(np.array([b.lower_bound for b in bins], dtype=np.float64))
        self._variate_upper = self._to_variates(np.array([b.upper_bound for b in bins], dtype=np.float64))
        if not np.all(np.isfinite(self._variate_lower) & np.isfinite(self._variate_upper)
                      & (self._variate_lower < self._variate_upper)):
            raise ValueError("The AEP range and number_of_bins produce collapsed variate bounds.")
        self._variate_lower.flags.writeable = False
        self._variate_upper.flags.writeable = False
        self._initialized = True

    def _resolve_distribution(self, lower: float) -> None:
        """Set the importance distribution and the log10-uniform offset of a range starting at ``lower``."""
        if self._scale is ImportanceDistribution.GUMBEL:
            distribution: UnivariateDistribution = Gumbel(0.0, 1.0)
        elif self._scale is ImportanceDistribution.NORMAL:
            distribution = Normal(0.0, 1.0)
        else:
            distribution = Uniform(0.0, 1.0)
        self._distribution = distribution
        # The Numerics log10-uniform offset: 1 only when the lower probability bound is exactly zero.
        self._log10_offset = 1.0 if self._scale is ImportanceDistribution.LOG10_UNIFORM and lower == 0.0 else 0.0

    def _is_tail(self, index: int) -> bool:
        """Return whether bin ``index`` is the tail bin drawn over its full mass."""
        return self._tail_bin and index == len(self._bins) - 1

    def _to_variate(self, probability: float) -> float:
        """Map a probability to the importance variate."""
        if self._scale is ImportanceDistribution.LOG10_UNIFORM:
            return _log10(probability + self._log10_offset)
        assert self._distribution is not None
        return float(self._distribution.inverse_cdf(probability))

    def _to_variates(self, probabilities: np.ndarray) -> np.ndarray:
        """Map probabilities to the importance variate (one Numerics ``InverseCDF(IList)`` call)."""
        if self._scale is ImportanceDistribution.LOG10_UNIFORM:
            return np.array([self._to_variate(v) for v in probabilities.tolist()], dtype=np.float64)
        assert self._distribution is not None
        return np.array(self._distribution.inverse_cdf(probabilities), dtype=np.float64)

    def _from_variate(self, variate: float) -> float:
        """Map an importance variate back to a probability."""
        if self._scale is ImportanceDistribution.LOG10_UNIFORM:
            return _pow(10.0, variate) - self._log10_offset
        assert self._distribution is not None
        return float(self._distribution.cdf(variate))

    def _from_variates(self, variates: np.ndarray) -> np.ndarray:
        """Map importance variates back to probabilities (one Numerics ``CDF(IList)`` call)."""
        if self._scale is ImportanceDistribution.LOG10_UNIFORM:
            return np.array([self._from_variate(v) for v in variates.tolist()], dtype=np.float64)
        assert self._distribution is not None
        return np.asarray(self._distribution.cdf(variates), dtype=np.float64)

    def _variate_densities(self, variates: np.ndarray, probabilities: np.ndarray) -> np.ndarray:
        """Return the densities ``dp/dv`` at the variates (one Numerics ``PDF(IList)`` call)."""
        if self._scale is ImportanceDistribution.UNIFORM:
            return np.ones(variates.size, dtype=np.float64)
        if self._scale is ImportanceDistribution.LOG10_UNIFORM:
            return np.array([self._variate_density(v, p) for v, p in zip(variates.tolist(), probabilities.tolist())],
                            dtype=np.float64)
        assert self._distribution is not None
        return np.asarray(self._distribution.pdf(variates), dtype=np.float64)

    def _variate_density(self, variate: float, probability: float) -> float:
        """Return the density ``dp/dv`` of the probability with respect to the variate."""
        if self._scale is ImportanceDistribution.UNIFORM:
            return 1.0
        if self._scale is ImportanceDistribution.LOG10_UNIFORM:
            return _log(10.0) * (probability + self._log10_offset)
        assert self._distribution is not None
        return float(self._distribution.pdf(variate))

    def _require(self, bin_index: int) -> int:
        """Return a checked bin index of an initialized stratification."""
        if not self._initialized:
            raise RuntimeError("The magnitude stratification must be initialized first.")
        index = operator.index(bin_index)
        if index < 0 or index >= len(self._bins):
            raise ValueError(f"The bin index is out of range [0, {len(self._bins)}); got {index}.")
        return index

    def sample_bin(self, bin_index: int, uniforms: Sequence[float]) -> tuple[np.ndarray, np.ndarray]:
        """Draw non-exceedance probabilities and weights in one bin by the configured rule.

        Parameters
        ----------
        bin_index : int
            The bin index.
        uniforms : sequence of float
            The caller's uniforms on ``[0, 1]`` (one is accepted as an endpoint check), one per event (non-empty).

        Returns
        -------
        probabilities : numpy.ndarray
            The non-exceedance probabilities, float64.
        weights : numpy.ndarray
            The event weights, float64: the bin weight over the count each, except outside a tail bin under
            ``"importance_weighted"`` (summing to the bin weight) and ``"importance_unbiased"`` (summing to the bin
            weight in expectation).

        Raises
        ------
        RuntimeError
            Before ``initialize``.
        ValueError
            If the bin index is out of range or the uniforms are empty.

        Notes
        -----
        The tail bin (``tail_bin`` set, last bin) draws ``p = p_{K-1} + u (1 - p_{K-1})`` with equal weights under
        every rule; a draw that rounds to one is held at the largest double below one, a mass below 2**-53.
        """
        index = self._require(bin_index)
        draws = np.asarray(uniforms, dtype=np.float64)
        if draws.ndim != 1 or draws.size == 0:
            raise ValueError("uniforms must be a non-empty one-dimensional sequence.")
        if not np.all((draws >= 0.0) & (draws <= 1.0)):
            raise ValueError("uniforms must be finite and lie in [0, 1].")
        count = draws.size
        bin_ = self._bins[index]
        bin_weight = bin_.weight
        equal_share = bin_weight / count
        values = draws.tolist()
        weights = np.full(count, equal_share, dtype=np.float64)
        if self._is_tail(index):
            lower = bin_.lower_bound
            mass = 1.0 - lower
            return (np.array([min(lower + u * mass, _LAST_UNIFORM) for u in values], dtype=np.float64), weights)
        if self._rule == "midpoint":
            return (np.full(count, bin_.midpoint, dtype=np.float64), weights)
        if self._rule == "uniform_in_probability":
            lower = bin_.lower_bound
            width = bin_.upper_bound - bin_.lower_bound
            return (np.array([lower + u * width for u in values], dtype=np.float64), weights)
        if self._rule == "stratified_in_probability":
            # One draw in each of the count equal sub-slices, in event order; count 1 is uniform_in_probability.
            lower = bin_.lower_bound
            width = bin_.upper_bound - bin_.lower_bound
            return (np.array([lower + ((j + u) / count) * width for j, u in enumerate(values)], dtype=np.float64),
                    weights)
        variate_lower = float(self._variate_lower[index])
        span = float(self._variate_upper[index]) - variate_lower
        # IEEE basic operations element by element: the same bits as the scalar expression per draw.
        variates = variate_lower + draws * span
        result = self._from_variates(variates)
        if self._rule == "uniform_in_variate":
            return (result, weights)
        densities = self._variate_densities(variates, result)
        if self._rule == "importance_unbiased":
            # Horvitz-Thompson: w = (dp/dv) * span / count, unbiased for the bin's probability width and never
            # rescaled to the batch. The exhaustive end bins weigh more than their width; the factor carries their
            # full mass (it is exactly one on every interior bin).
            mass_factor = bin_weight / (bin_.upper_bound - bin_.lower_bound)
            return (result, np.array([density * span / count * mass_factor for density in densities.tolist()],
                                     dtype=np.float64))
        # Importance weighted: the uniform-in-variate proposal corrected by the within-bin density dp/dv,
        # self-normalized over the batch (summed in draw order) so the bin mass is exact.
        density_sum = 0.0
        for i, density in enumerate(densities.tolist()):
            weights[i] = density
            density_sum += density
        factor = bin_weight / density_sum
        for i in range(count):
            weights[i] = float(weights[i]) * factor
        return (result, weights)

    def variate_densities(self, bin_index: int, uniforms: Sequence[float]) -> np.ndarray:
        """Return the within-bin densities ``dp/dv`` of the importance-weighted rule at the caller's uniforms.

        The unnormalized importance weights: ``sample_bin`` under ``"importance_weighted"`` returns
        ``density_i * (bin_weight / sum_k density_k)``, the sum over the batch in draw order. The variates are
        ``lower + u * (upper - lower)`` and the densities those ``sample_bin`` computes, element by element, so a
        caller who holds one draw of a bin gets that draw's density bit for bit. The tail bin draws uniformly in
        probability, so its densities are all one (equal weights after normalization).

        Parameters
        ----------
        bin_index : int
            The bin index.
        uniforms : sequence of float
            The caller's uniforms on ``[0, 1]`` (one is accepted as an endpoint check) (non-empty).

        Returns
        -------
        numpy.ndarray
            The densities, float64, one per uniform.

        Raises
        ------
        RuntimeError
            Before ``initialize``.
        ValueError
            If the bin index is out of range or the uniforms are empty.
        """
        index = self._require(bin_index)
        draws = np.asarray(uniforms, dtype=np.float64)
        if draws.ndim != 1 or draws.size == 0:
            raise ValueError("uniforms must be a non-empty one-dimensional sequence.")
        if not np.all((draws >= 0.0) & (draws <= 1.0)):
            raise ValueError("uniforms must be finite and lie in [0, 1].")
        if self._is_tail(index):
            return np.ones(draws.size, dtype=np.float64)
        variate_lower = float(self._variate_lower[index])
        span = float(self._variate_upper[index]) - variate_lower
        variates = variate_lower + draws * span
        return self._variate_densities(variates, self._from_variates(variates))

    def should_skip(self, non_exceedance_probability: float) -> bool:
        """Return whether an event's exceedance probability lies above ``skip_event_aep``.

        Parameters
        ----------
        non_exceedance_probability : float
            The event's non-exceedance probability.

        Returns
        -------
        bool
            True when skipping is enabled and ``1 - p > skip_event_aep``.
        """
        return not math.isnan(self._skip_event_aep) and 1.0 - float(non_exceedance_probability) > self._skip_event_aep

    def variate_lower_bound(self, bin_index: int) -> float:
        """Return a bin's lower bound on the importance variate.

        Parameters
        ----------
        bin_index : int
            The bin index.

        Returns
        -------
        float
            The variate at the bin's lower probability edge.

        Raises
        ------
        RuntimeError
            Before ``initialize``.
        ValueError
            If the bin index is out of range.
        """
        return float(self._variate_lower[self._require(bin_index)])

    def variate_upper_bound(self, bin_index: int) -> float:
        """Return a bin's upper bound on the importance variate.

        Parameters
        ----------
        bin_index : int
            The bin index.

        Returns
        -------
        float
            The variate at the bin's upper probability edge.

        Raises
        ------
        RuntimeError
            Before ``initialize``.
        ValueError
            If the bin index is out of range.
        """
        return float(self._variate_upper[self._require(bin_index)])

    def to_dict(self) -> dict[str, Any]:
        """Return the configuration dictionary (``skip_event_aep`` is ``None`` when disabled).

        Returns
        -------
        dict
            The configuration; ``tail_bin`` is present (and True) only when the tail bin is set, so a stratification
            without it has exactly the dictionary of earlier releases.
        """
        element = {"type": "MagnitudeStratification", "min_aep": self._min_aep, "max_aep": self._max_aep,
                   "number_of_bins": self._number_of_bins, "scale": self._scale.name.lower(), "rule": self._rule,
                   "skip_event_aep": None if math.isnan(self._skip_event_aep) else self._skip_event_aep}
        if self._tail_bin:
            element["tail_bin"] = True
        return element

    def to_xml(self) -> str:
        """Return the stratification's XML element (the parent-strata products record and hash it).

        Returns
        -------
        str
            ``<MagnitudeStratification MinAep=... MaxAep=... NumberOfBins=... Scale=... Rule=...
            SkipEventAep=... />`` with ``G17`` numbers and the ``WithinBinRule`` names. The element has no tail-bin
            attribute: ``tail_bin`` changes only the draws, and the configuration it states is the same.

        Raises
        ------
        ValueError
            If the rule has no ``WithinBinRule`` code (``"stratified_in_probability"``,
            ``"importance_unbiased"``): a reader of the element would take it as ``UniformInVariate``.

        Examples
        --------
        >>> MagnitudeStratification(number_of_bins=3, rule="uniform_in_variate").to_xml()
        '<MagnitudeStratification MinAep="1E-08" MaxAep="0.98999999999999999" NumberOfBins="3" Scale="Normal" Rule="UniformInVariate" SkipEventAep="NaN" />'
        """
        self.require_coded_rule()
        attributes = [("MinAep", format_double(self._min_aep)), ("MaxAep", format_double(self._max_aep)),
                      ("NumberOfBins", str(self._number_of_bins)), ("Scale", self._scale.value),
                      ("Rule", _RULE_NAMES[WITHIN_BIN_RULES.index(self._rule)]),
                      ("SkipEventAep", format_double(self._skip_event_aep))]
        return Element("MagnitudeStratification", attributes).text()

    def require_coded_rule(self) -> None:
        """Raise unless the rule has a ``WithinBinRule`` code.

        A reader of the XML element falls back to ``UniformInVariate`` on a rule name it does not know, so every
        path that writes the element checks the rule first.

        Raises
        ------
        ValueError
            If the rule is ``"stratified_in_probability"`` or ``"importance_unbiased"``.
        """
        if self._rule not in CODED_WITHIN_BIN_RULES:
            raise ValueError(f"rule {self._rule!r} has no WithinBinRule code; a reader of the XML element would take "
                             f"it as UniformInVariate. Use one of {CODED_WITHIN_BIN_RULES} for an XML configuration, "
                             "or hand the model a recipe (each event's probability and weight).")

    def require_recipe_rule(self) -> None:
        """Raise if the rule is ``"importance_unbiased"``, which no recipe generator takes.

        The rule's weights sum to the bin weight only in expectation, so the recipe contract's weight-sum check
        (each realization's fixed-quota weights sum to one) would refuse the recipe; the rule serves direct
        stratified estimation through ``sample_bin``.

        Raises
        ------
        ValueError
            If the rule is ``"importance_unbiased"``.
        """
        if self._rule == "importance_unbiased":
            raise ValueError("rule 'importance_unbiased' is a sample_bin-level rule for direct stratified estimation: "
                             "its weights sum to the bin weight only in expectation, so a recipe's weight-sum check "
                             "would refuse it. Use 'stratified_in_probability' (the default) or 'importance_weighted' "
                             "for a recipe.")

    def clone(self) -> MagnitudeStratification:
        """Return an uninitialized copy of the configuration.

        Returns
        -------
        MagnitudeStratification
            The copy.
        """
        return MagnitudeStratification(self._min_aep, self._max_aep, self._number_of_bins, self._scale,
                                       None if self._rule_is_default else self._rule, self._skip_event_aep,
                                       self._tail_bin)

    def __repr__(self) -> str:
        tail = ", tail_bin=True" if self._tail_bin else ""
        return (f"MagnitudeStratification(min_aep={self._min_aep!r}, max_aep={self._max_aep!r}, "
                f"number_of_bins={self._number_of_bins}, scale={self._scale.name.lower()!r}, rule={self._rule!r}{tail})")
