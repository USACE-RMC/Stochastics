"""Epistemic percentiles: the one design every percentile-driven knowledge-uncertainty source shares.

A run draws one Latin-hypercube design column, or one independent Monte Carlo table, per percentile consumer,
with the columns in stable ordinal name order so the draws never depend on the order sources were configured.
The assignment rules:

- the consumer names sort as ``StringComparer.Ordinal`` does, by UTF-16 code units (``ordinal_sorted``). That
  is not Python's ``sorted`` for names outside the Basic Multilingual Plane, which Python orders by code
  point;
- ``"LatinHypercube"`` draws ``LatinHypercube.Random(count, consumers, DeriveSeed(master, "Epistemic"))`` with
  RMC.Numerics itself (``pynumerics.sampling.latin_hypercube``); column ``j`` goes to the ``j``-th consumer
  in ordinal order;
- ``"MonteCarlo"`` draws, per consumer, ``count`` values of the Mersenne Twister seeded by
  ``DeriveSeed(master, "Epistemic:" + name)`` (``CreateUniformTable``);
- every percentile is clamped to ``[1e-12, 1 - 1e-12]`` (``ClampPercentile``);
- no consumer means no draw.

Both schemes are reproducible bit for bit, including names outside the Basic Multilingual
Plane.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from types import MappingProxyType

import numpy as np

from pynumerics.sampling import latin_hypercube
from stochastics.random import MersenneTwister, derive_seed

__all__ = [
    "EPISTEMIC_SCHEMES",
    "EPISTEMIC_STREAM",
    "PERCENTILE_CLAMP",
    "EpistemicPercentiles",
    "assign_epistemic_percentiles",
    "clamp_percentiles",
    "ordinal_key",
    "ordinal_sorted",
]

EPISTEMIC_SCHEMES = ("LatinHypercube", "MonteCarlo")
"""The epistemic sampling schemes (``EpistemicSamplingScheme`` member names); the default is first."""

EPISTEMIC_STREAM = "Epistemic"
"""The stream of the shared Latin-hypercube design; ``"Epistemic:" + name`` is one consumer's Monte Carlo stream."""

PERCENTILE_CLAMP = 1e-12
"""Percentiles are clamped to ``[PERCENTILE_CLAMP, 1 - PERCENTILE_CLAMP]``."""


def ordinal_key(name: str) -> bytes:
    """Return the sort key of ``StringComparer.Ordinal``: the big-endian UTF-16 code units.

    Parameters
    ----------
    name : str
        A consumer name.

    Returns
    -------
    bytes
        The key; comparing keys compares UTF-16 code-unit sequences.
    """
    return name.encode("utf-16-be")


def ordinal_sorted(names: Iterable[str]) -> list[str]:
    """Sort names as ``StringComparer.Ordinal`` does.

    Parameters
    ----------
    names : collections.abc.Iterable of str
        The names.

    Returns
    -------
    list of str
        The names in UTF-16 code-unit order.

    Examples
    --------
    >>> ordinal_sorted(["\\U0001F30A", "\\uFF3A"]) == ["\\U0001F30A", "\\uFF3A"]
    True
    >>> sorted(["\\U0001F30A", "\\uFF3A"]) == ["\\uFF3A", "\\U0001F30A"]
    True
    """
    return sorted(names, key=ordinal_key)


def clamp_percentiles(values: np.ndarray) -> np.ndarray:
    """Clamp percentiles inside (0, 1) as ``ClampPercentile`` does: ``min(max(p, 1e-12), 1 - 1e-12)``.

    Parameters
    ----------
    values : numpy.ndarray
        The raw percentiles.

    Returns
    -------
    numpy.ndarray
        A new float64 array.
    """
    return np.minimum(np.maximum(np.asarray(values, dtype=np.float64), PERCENTILE_CLAMP), 1.0 - PERCENTILE_CLAMP)


@dataclass(frozen=True, eq=False)
class EpistemicPercentiles:
    """The percentiles of one run: one column per consumer, the columns in ordinal name order.

    Parameters
    ----------
    names : tuple of str
        The consumer names in ordinal order.
    values : numpy.ndarray
        Shape ``(count, len(names))``, read-only.
    scheme : str
        The scheme that drew them.
    seeds : tuple of int
        The seeds: one (the ``"Epistemic"`` design seed) for the Latin hypercube, one per consumer for Monte
        Carlo, none when there is no consumer.
    """

    names: tuple[str, ...]
    values: np.ndarray
    scheme: str
    seeds: tuple[int, ...]
    _columns: Mapping[str, int] = field(init=False, repr=False)

    def __post_init__(self) -> None:
        """Index the columns by name and freeze the values."""
        self.values.flags.writeable = False
        object.__setattr__(self, "_columns", MappingProxyType({name: j for j, name in enumerate(self.names)}))

    @property
    def count(self) -> int:
        """The number of realizations (or events) drawn."""
        return int(self.values.shape[0])

    def column(self, name: str) -> np.ndarray:
        """Return one consumer's percentiles.

        Parameters
        ----------
        name : str
            The consumer name.

        Returns
        -------
        numpy.ndarray
            Shape ``(count,)``, read-only.

        Raises
        ------
        KeyError
            If no consumer has that name.
        """
        return self.values[:, self._columns[name]]


def assign_epistemic_percentiles(names: Iterable[str], count: int, master_seed: int,
                                 scheme: str = "LatinHypercube") -> EpistemicPercentiles:
    """Draw the epistemic percentiles of every consumer (``AssignEpistemicPercentiles``).

    Parameters
    ----------
    names : collections.abc.Iterable of str
        The consumer names in any order (for example ``StartingPool:{token}``,
        ``ReservoirSrf:{token}``, ``JunctionRating:{token}``, ``JunctionLoss:{token}``, ``FrequencyCurve`` and
        ``ArealReduction``, for the sources that need percentiles).
    count : int
        The realization count (the event count in ``Predictive`` mode); positive.
    master_seed : int
        The run's master seed.
    scheme : {"LatinHypercube", "MonteCarlo"}, default "LatinHypercube"
        The epistemic sampling scheme.

    Returns
    -------
    EpistemicPercentiles
        The percentiles, columns in ordinal order.

    Raises
    ------
    ValueError
        If the scheme is unknown, ``count`` is not positive, or a name is empty or repeated.

    Examples
    --------
    >>> drawn = assign_epistemic_percentiles(["FrequencyCurve", "ArealReduction"], 4, 12345)
    >>> drawn.names
    ('ArealReduction', 'FrequencyCurve')
    >>> drawn.values.shape
    (4, 2)
    """
    if scheme not in EPISTEMIC_SCHEMES:
        raise ValueError(f"scheme must be one of {EPISTEMIC_SCHEMES}; got {scheme!r}.")
    count = int(count)
    if count < 1:
        raise ValueError("The realization count must be positive.")
    listed = list(names)
    if any(not isinstance(name, str) or not name for name in listed):
        raise ValueError("Consumer names must be non-empty strings.")
    if len(set(listed)) != len(listed):
        raise ValueError("Consumer names must be unique.")
    ordered = tuple(ordinal_sorted(listed))
    def seed_of(name: str) -> int:
        """Return a stream's seed at the master seed."""
        return derive_seed(master_seed, name)

    if not ordered:
        return EpistemicPercentiles((), np.zeros((count, 0)), scheme, ())
    if scheme == "LatinHypercube":
        seed = seed_of(EPISTEMIC_STREAM)
        design = np.asarray(latin_hypercube(count, len(ordered), seed=seed), dtype=np.float64)
        return EpistemicPercentiles(ordered, clamp_percentiles(design), scheme, (seed,))
    seeds = tuple(seed_of(EPISTEMIC_STREAM + ":" + name) for name in ordered)
    table = np.column_stack([MersenneTwister(seed).next_doubles(count) for seed in seeds])
    return EpistemicPercentiles(ordered, clamp_percentiles(table), scheme, seeds)
