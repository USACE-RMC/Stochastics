"""The knowledge-uncertainty sources' draws: ensemble rows, pool variants and seasonality PMFs.

These are the knowledge-uncertainty source draws, each
taking the seed derived for it (``stochastics.streams`` names the streams):

- ``ensemble_rows``: realization to ensemble row by the shared cumulative-weight walk at every count
  (``stochastics.frequency.ensemble.draw_weighted_rows``, the twin of
  ``FrequencyCurve.DrawWeightedRows``). ``ParameterEnsembleBinding.MapEnsembleRows`` is the same walk; its own
  remark says so. ``parameter_rows`` (stream ``Parameters.Uncertainty``) and ``curve_rows`` (stream
  ``FrequencyCurve.Uncertainty``) derive the seed.
- ``pool_variant_rows``: the curve-ensemble ``PoolCurveSource`` row pick, the identity when the counts match and
  otherwise ``MersenneTwister(seed).Next(variants)`` per realization (stream
  ``StartingPool:{token}.Uncertainty``). ``check_pool_source_use`` refuses a pool source configured both as a
  curve ensemble (that stream) and as an uncertain curve (the percentile slot ``StartingPool:{token}.Percentile``).
- ``SeasonalitySource``: the ``WilsonScore`` box, per realization ``lower + u (upper - lower)`` for each month in
  order from one Mersenne Twister, then renormalized, or the ``Dirichlet`` option, ``count`` draws of
  RMC.Numerics' ``Dirichlet(alpha).GenerateRandomValues(count, seed)`` through the ``pynumerics`` wrapper
  (``pynumerics.multivariate.Dirichlet``; the package never re-implements a Numerics sampler);
  ``sample_month`` is ``FloodSeasonality.SampleMonth``.

Every function here is deterministic in its seed.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
from pynumerics.statistics import wilson_score_interval as wilson_interval

from pynumerics.errors import net_errors
from pynumerics.multivariate import Multinomial
from stochastics.frequency.ensemble import draw_weighted_rows
from stochastics.random import MersenneTwister, derive_seed

__all__ = [
    "KnowledgeError",
    "SEASONALITY_TYPES",
    "SeasonalitySource",
    "check_pool_source_use",
    "curve_rows",
    "ensemble_rows",
    "monthly_cumulative",
    "parameter_rows",
    "pool_variant_rows",
    "sample_month",
    "wilson_score_interval",
]

SEASONALITY_TYPES = ("Dirichlet", "WilsonScore")
"""The ``SeasonalityUncertaintyType`` member names."""

_MONTHS = 12


class KnowledgeError(ValueError):
    """A knowledge-uncertainty configuration is refused; ``code`` names the rule.

    Parameters
    ----------
    code : str
        The stable short name of the rule (for example ``"pool-dual-use"``).
    message : str
        The description.
    """

    def __init__(self, code: str, message: str) -> None:
        super().__init__(f"[{code}] {message}")
        self.code = code


def _positive(count: int) -> int:
    """Return a positive count or raise."""
    count = int(count)
    if count < 1:
        raise ValueError("The realization count must be positive.")
    return count


def ensemble_rows(weights: Any, count: int, seed: int) -> np.ndarray:
    """Map realizations to ensemble rows (``MapEnsembleRows``; the curve's ``Initialize`` row map).

    Parameters
    ----------
    weights : array_like
        One weight per ensemble row (zeros when unweighted).
    count : int
        The realization count (the event count in ``Predictive`` mode).
    seed : int
        The source seed.

    Returns
    -------
    numpy.ndarray
        One int32 row per realization. When the count equals the rows and every weight is equal (all zero
        included, read as uniform; negative weights count as zero), the identity: every row once, the
        ``MapEnsembleRows`` rule. Otherwise weighted draws with replacement (uniform when no weight is positive):
        at another count, and also at an equal count with unequal weights, so the weights decide the rows as they
        do under a sampling plan.

    Examples
    --------
    >>> rows = ensemble_rows([1.0, 0.0, 1.0], 3, 7)
    >>> rows.size, 1 in rows.tolist()
    (3, False)
    """
    count = _positive(count)
    values = np.asarray(weights, dtype=np.float64).ravel()
    clamped = np.maximum(values, 0.0)
    if count == values.size and bool(np.all(clamped == clamped[0])):
        return np.arange(count, dtype=np.int32)
    return draw_weighted_rows(values, count, seed).astype(np.int32)


def parameter_rows(weights: Any, count: int, master_seed: int) -> np.ndarray:
    """Map realizations to parameter-ensemble rows at the stream ``Parameters.Uncertainty``.

    Parameters
    ----------
    weights : array_like
        The ``ParameterSet`` weights.
    count : int
        The realization count.
    master_seed : int
        The run's master seed.

    Returns
    -------
    numpy.ndarray
        See ``ensemble_rows``.
    """
    return ensemble_rows(weights, count, derive_seed(master_seed, "Parameters.Uncertainty"))


def curve_rows(weights: Any, count: int, master_seed: int) -> np.ndarray:
    """Map realizations to frequency-curve ensemble rows at the stream ``FrequencyCurve.Uncertainty``.

    Parameters
    ----------
    weights : array_like
        The stored ensemble's row weights.
    count : int
        The realization count.
    master_seed : int
        The run's master seed.

    Returns
    -------
    numpy.ndarray
        See ``ensemble_rows``; the ``curve_row`` column of a recipe.
    """
    return ensemble_rows(weights, count, derive_seed(master_seed, "FrequencyCurve.Uncertainty"))


def pool_variant_rows(variant_count: int, count: int, seed: int) -> np.ndarray:
    """Map realizations to the variants of a curve-ensemble pool source (``PoolCurveSource.Initialize``).

    Parameters
    ----------
    variant_count : int
        The number of pool-sampler variants (positive).
    count : int
        The realization count.
    seed : int
        The source seed, ``derive_seed(master, "StartingPool:{token}.Uncertainty")``.

    Returns
    -------
    numpy.ndarray
        One int32 variant per realization: the identity when the counts match (no draw), otherwise
        ``MersenneTwister(seed).Next(variant_count)`` in realization order.
    """
    count = _positive(count)
    variant_count = int(variant_count)
    if variant_count < 1:
        raise ValueError("A pool source needs at least one variant.")
    if count == variant_count:
        return np.arange(count, dtype=np.int32)
    random = MersenneTwister(seed)
    return np.array([random.next_int(variant_count) for _ in range(count)], dtype=np.int32)


def check_pool_source_use(*, curve_ensemble: bool, percentile_slot: bool) -> None:
    """Refuse a pool source configured both as a curve ensemble and as an uncertain curve.

    A curve-ensemble source draws its variant rows from the stream ``StartingPool:{token}.Uncertainty`` into the
    row slot ``StartingPool:{token}.Row``; an uncertain-curve source reads percentiles through the slot
    ``StartingPool:{token}.Percentile`` (``stochastics.streams``). One reservoir's pool source is one or the other.

    Parameters
    ----------
    curve_ensemble : bool
        The source draws variant rows from its row-pick stream.
    percentile_slot : bool
        The source reads percentiles through its percentile slot.

    Raises
    ------
    KnowledgeError
        With code ``pool-dual-use`` when both are true.
    """
    if curve_ensemble and percentile_slot:
        raise KnowledgeError("pool-dual-use", "A pool source is a curve ensemble (row slot "
                                              "StartingPool:{token}.Row, row-pick stream "
                                              "StartingPool:{token}.Uncertainty) or an uncertain curve (percentile "
                                              "slot StartingPool:{token}.Percentile), never both.")


def monthly_cumulative(probabilities: Any) -> np.ndarray:
    """Return the cumulative month distribution of ``FloodSeasonality.Initialize``.

    Parameters
    ----------
    probabilities : array_like
        Twelve non-negative probabilities, January first, with a positive sum.

    Returns
    -------
    numpy.ndarray
        Twelve cumulative values: ``p_i / sum`` accumulated in order, the last set to 1.

    Raises
    ------
    ValueError
        If the shape or a value is invalid.
    """
    p = np.asarray(probabilities, dtype=np.float64).ravel()
    if p.size != _MONTHS or not bool(np.all(np.isfinite(p) & (p >= 0.0))):
        raise ValueError("Twelve finite, non-negative monthly probabilities are required.")
    total = 0.0
    for value in p.tolist():
        total += value
    if not total > 0.0:
        raise ValueError("The monthly probabilities must have a positive sum.")
    cumulative = np.empty(_MONTHS)
    running = 0.0
    for i, value in enumerate(p.tolist()):
        running += value / total
        cumulative[i] = running
    cumulative[-1] = 1.0
    return cumulative


def sample_month(probabilities: Any, uniforms: Any) -> np.ndarray:
    """Sample months from uniforms (``FloodSeasonality.SampleMonth``): the first month with ``u < F_i``.

    Parameters
    ----------
    probabilities : array_like
        Twelve monthly probabilities.
    uniforms : array_like
        The uniforms.

    Returns
    -------
    numpy.ndarray
        The int8 months 1 to 12, shaped like ``uniforms``.
    """
    cumulative = monthly_cumulative(probabilities)
    u = np.asarray(uniforms, dtype=np.float64)
    return (np.asarray(Multinomial.categorical_indices(cumulative, u)) + 1).astype(np.int8)


def wilson_score_interval(successes: float, trials: float, confidence_level: float) -> tuple[float, float]:
    """Return the Wilson score interval of ``SeasonalitySource.WilsonScoreInterval``.

    Parameters
    ----------
    successes : float
        The month's event count.
    trials : float
        The total event count (positive).
    confidence_level : float
        The two-sided level in (0, 1).

    Returns
    -------
    tuple of float
        The bounds, clamped to [0, 1].

    Raises
    ------
    ValueError
        If ``trials`` is not positive and finite, ``successes`` lies outside [0, ``trials``], or
        ``confidence_level`` is not strictly between zero and one.

    Notes
    -----
    RMC.Numerics ``Statistics.WilsonScoreInterval``: ``z`` the standard normal quantile at ``0.5 + level / 2``,
    center ``(p + z^2/2n) / (1 + z^2/n)``, half-width ``z sqrt(p(1-p)/n + z^2/(4n^2)) / (1 + z^2/n)``, in the
    a fixed operation order, so the bounds are reproducible bit for bit.
    """
    with net_errors():
        return wilson_interval(float(successes), float(trials), float(confidence_level))


def _dirichlet_draws(alpha: np.ndarray, count: int, seed: int) -> np.ndarray:
    """Return ``count`` Dirichlet PMFs drawn by RMC.Numerics (``Dirichlet.GenerateRandomValues(count, seed)``)."""
    from pynumerics.multivariate import Dirichlet  # noqa: PLC0415  (starts the .NET runtime on first use)

    draws = np.asarray(Dirichlet(np.array(alpha, dtype=np.float64)).generate_random_values(int(count), int(seed)),
                       dtype=np.float64)
    if draws.shape != (count, _MONTHS):
        raise RuntimeError(f"The Dirichlet draw has shape {draws.shape}; expected {(count, _MONTHS)}.")
    return draws


class SeasonalitySource:
    """The seasonality knowledge-uncertainty source (``SeasonalitySource``).

    Parameters
    ----------
    type : {"WilsonScore", "Dirichlet"}
        The option.
    month_counts : collections.abc.Sequence of float, optional
        The twelve observed monthly event counts (``WilsonScore``).
    confidence_level : float, default 0.95
        The Wilson interval level.
    alpha : collections.abc.Sequence of float, optional
        The twelve Dirichlet concentrations (default ones).
    """

    def __init__(self, type: str = "WilsonScore", *, month_counts: Sequence[float] | None = None,  # noqa: A002
                 confidence_level: float = 0.95, alpha: Sequence[float] | None = None) -> None:
        if type not in SEASONALITY_TYPES:
            raise ValueError(f"type must be one of {SEASONALITY_TYPES}; got {type!r}.")
        self.type = type
        self.month_counts = np.zeros(_MONTHS) if month_counts is None else np.array(month_counts, dtype=np.float64)
        self.alpha = np.ones(_MONTHS) if alpha is None else np.array(alpha, dtype=np.float64)
        self.confidence_level = float(confidence_level)

    def validate(self) -> tuple[bool, list[str]]:
        """Validate the configuration (``Validate``).

        Returns
        -------
        tuple of (bool, list of str)
            The validity flag and the messages.
        """
        messages: list[str] = []
        if self.type == "Dirichlet":
            if self.alpha.shape != (_MONTHS,) or not bool(np.all(np.isfinite(self.alpha) & (self.alpha > 0.0))):
                messages.append("Error: The Dirichlet concentrations must be twelve finite, positive numbers.")
        else:
            if self.month_counts.shape != (_MONTHS,) or not bool(np.all(np.isfinite(self.month_counts)
                                                                      & (self.month_counts >= 0.0))):
                messages.append("Error: The Wilson-score option requires twelve finite, non-negative month counts.")
            elif not float(self.month_counts.sum()) > 0.0:
                messages.append("Error: The Wilson-score option requires a positive total event count.")
            if not 0.0 < self.confidence_level < 1.0:
                messages.append("Error: The confidence level must lie in (0, 1).")
        return not messages, messages

    def initialize(self, count: int, seed: int) -> np.ndarray:
        """Draw ``count`` monthly PMFs (``Initialize``), as the realizations store them.

        Parameters
        ----------
        count : int
            The realization count.
        seed : int
            ``derive_seed(master, "Seasonality.Uncertainty")``.

        Returns
        -------
        numpy.ndarray
            Shape ``(count, 12)``: the renormalized probabilities, the ``seasonality`` column of a recipe.

        Raises
        ------
        KnowledgeError
            Code ``seasonality-invalid`` for an invalid configuration.

        Notes
        -----
        A Dirichlet realization is the Numerics draw itself, row for row, as it is stored
        (``Dirichlet(alpha).GenerateRandomValues(count, seed)``, no
        renormalization). Its transcendental chain (gamma inverse CDFs) follows the platform C runtime, so off
        Windows a draw may differ from a Windows draw by a few units in the last place.
        """
        count = _positive(count)
        is_valid, messages = self.validate()
        if not is_valid:
            raise KnowledgeError("seasonality-invalid", "The seasonality source is invalid: " + " ".join(messages))
        if self.type == "Dirichlet":
            return _dirichlet_draws(self.alpha, count, seed)
        trials = 0.0
        for value in self.month_counts.tolist():
            trials += value
        bounds = [wilson_score_interval(value, trials, self.confidence_level) for value in self.month_counts.tolist()]
        random = MersenneTwister(seed)
        out = np.empty((count, _MONTHS))
        for i in range(count):
            row = [lower + random.next_double() * (upper - lower) for lower, upper in bounds]
            total = 0.0
            for value in row:
                total += value
            out[i] = [value / total for value in row]
        return out
