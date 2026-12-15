"""The knowledge-uncertainty sources of stochastic storm transposition: the year-block catalog bootstrap and the rate.

Python implementations of ``StormCatalogSource`` and ``PoissonRateSource`` of
the ``StormTransposition``, the two outer-realization sources a transposition run
draws once per knowledge-uncertainty realization. A run uses at most one of them: the year-block
bootstrap re-estimates the replicate rate from each resample, so composing it with a rate
distribution would count the rate uncertainty twice.

- ``StormCatalogSource`` resamples the catalog's complete observation years with replacement,
  storms travelling with their year: the universe is every observed calendar year, the years
  without a storm included (the declared ``observation_years``, or by default the
  ``ceil(record_years)`` consecutive years from the earliest storm year); each realization draws as
  many year indices as the universe holds; a storm's multiplicity is its year's draw count, so
  the resampled storm count, and with it the replicate rate, varies as the empty years are drawn. The replicate rate scale ``sum(m_i a_i) / sum(a_i)`` (``a_i = 1 /
  exposure_years``, both sums in catalog index order) is exactly 1 for the identity multiset, so
  the replicate rate ``lambda_basin * scale`` reproduces the base rate bit for bit. On a
  selection-weighted catalog ``a_i`` is the selection rate ``a_i s_i`` and the denominator the
  selection sum: the bootstrap holds the weights fixed (uncertainty conditional on ``s``; a full
  analysis refits ``s`` per replicate).
- ``PoissonRateSource`` draws each realization's catalog arrival rate by inverse CDF from a
  user-specified distribution.

Both pre-draw every realization serially from one ``MersenneTwister`` stream seeded by the
driver's consumer seed (``derive_seed(master_seed, "Catalog.Uncertainty")`` and
``derive_seed(master_seed, "PoissonRate.Uncertainty")``), so the draws are independent of any
thread count and prefix-consistent in the realization index; the streams are the reference draw
for draw (``next_int(|universe|)`` per universe year; ``ppf(next_double())`` per realization).
Configuration serializes as a plain dictionary keyed by the reference class name (the reference XML form
is not reproduced); runtime draws are never serialized.
"""

from __future__ import annotations

import math
import operator
from collections.abc import Mapping
from typing import Any

import numpy as np

from stochastics.catalog.catalog import StormCatalog, _divide
from pynumerics.distributions import create_distribution, FAMILIES, UnivariateDistribution
from stochastics.random import MersenneTwister

__all__ = [
    "PoissonRateSource",
    "StormCatalogSource",
]


def _read_only(array: np.ndarray) -> np.ndarray:
    """Return the array marked read-only."""
    array.flags.writeable = False
    return array


def _check_type(element: Mapping[str, Any], expected: str) -> None:
    """Raise unless a configuration dictionary names the expected class."""
    if not isinstance(element, Mapping):
        raise TypeError(f"element must be a mapping; got {type(element).__name__}.")
    if element.get("type") != expected:
        raise ValueError(f"element must have type {expected!r}; got {element.get('type')!r}.")


_DECLARE_YEARS_REMEDY = ("declare the complete observed calendar years of the year-block bootstrap: "
                         "StormCatalogSource(observation_years=...).")
"""The remedy the universe refusals name."""


class StormCatalogSource:
    """The year-block catalog bootstrap: per realization, a storm multiset and its replicate rate scale.

    The universe is the complete observation record, empty years included, as the complete-year
    rainfall bootstrap resamples it: the declared ``observation_years``, or by default the
    ``ceil(record_years)`` consecutive calendar years from the earliest storm year (a partial final
    year is one block; they must cover every storm year). Every draw derives from the
    universe, the bound catalog and the seed. ``initialize`` draws every realization;
    ``multiplicities(b)`` and ``rate_scale(b)`` read them.

    Parameters
    ----------
    observation_years : iterable of int, optional
        The complete observed calendar years (each storm's year among them); by default the
        ``ceil(record_years)`` consecutive years from the earliest storm year.

    Raises
    ------
    ValueError
        If the declared observation years are empty or repeat a year.

    Examples
    --------
    >>> import numpy as np
    >>> from datetime import datetime
    >>> from stochastics.catalog import make_catalog, make_grid, make_storm
    >>> grid = make_grid(0.0, 0.0, 1.0, 1.0, 1, 1, "TEST")
    >>> dates = [datetime(2000, 4, 2), datetime(2000, 9, 14), datetime(2003, 6, 30)]
    >>> storms = [make_storm(np.ones((1, 1, 1), np.float32), 0, 0, 1.0, date, 0, 0, 1.0, 40.0) for date in dates]
    >>> source = StormCatalogSource()
    >>> source.initialize(make_catalog(grid, storms, 40.0, 48.0, 24.0), count=3, seed=7)
    >>> source.year_universe.tolist()[:5], source.observation_year_count
    ([2000, 2001, 2002, 2003, 2004], 40)
    >>> row = source.multiplicities(0)
    >>> bool(row[0] == row[1]) and int(row[0] + row[2]) <= 80
    True
    """

    def __init__(self, observation_years: Any = None) -> None:
        if observation_years is None:
            self._observation_years: tuple[int, ...] | None = None
        else:
            years = tuple(operator.index(year) for year in observation_years)
            if not years:
                raise ValueError("observation_years must hold at least one year.")
            if len(set(years)) != len(years):
                raise ValueError("observation_years must not repeat a year.")
            self._observation_years = tuple(sorted(years))
        self._year_universe = _read_only(np.zeros(0, dtype=np.int64))
        self._multiplicities: tuple[np.ndarray, ...] = ()
        self._rate_scales = _read_only(np.zeros(0, dtype=np.float64))

    @classmethod
    def from_dict(cls, element: Mapping[str, Any]) -> StormCatalogSource:
        """Rebuild a source from its configuration dictionary (presence is the configuration).

        Parameters
        ----------
        element : mapping
            The dictionary ``to_dict`` returned.

        Returns
        -------
        StormCatalogSource
            A new, uninitialized source.

        Raises
        ------
        TypeError
            If the element is not a mapping.
        ValueError
            If the element does not name ``StormCatalogSource``.
        """
        _check_type(element, "StormCatalogSource")
        return cls(element.get("observation_years"))

    @property
    def observation_years(self) -> tuple[int, ...] | None:
        """The declared complete observation years, ascending, or None for the ``record_years`` default."""
        return self._observation_years

    @property
    def year_universe(self) -> np.ndarray:
        """The resampled observation years, ascending, empty years included (empty before ``initialize``)."""
        return self._year_universe

    @property
    def observation_year_count(self) -> int:
        """The number of resampled observation years (0 before ``initialize``)."""
        return int(self._year_universe.size)

    def _universe(self, catalog: StormCatalog, storm_years: list[int]) -> list[int]:
        """Return the complete observation years, ascending, each storm year among them."""
        if self._observation_years is not None:
            universe = list(self._observation_years)
            missing = sorted(set(storm_years) - set(universe))
            if missing:
                raise ValueError(f"The storm years {missing[:5]} are not among the declared observation years.")
            return universe
        record = float(catalog.record_years)
        # A partial final year is one block of its own: a 45.9-year record spans 46 calendar years.
        count = math.ceil(record - 1e-9 * max(1.0, abs(record))) if math.isfinite(record) else 0
        if count < 1:
            raise ValueError(f"record_years ({record!r}) declares no observed year; {_DECLARE_YEARS_REMEDY}")
        first = min(storm_years)
        if max(storm_years) - first + 1 > count:
            raise ValueError(f"record_years ({record!r}) is shorter than the {max(storm_years) - first + 1} calendar "
                             f"years the storms span (a water-year record, for example); {_DECLARE_YEARS_REMEDY}")
        return list(range(first, first + count))

    @property
    def realization_count(self) -> int:
        """The number of initialized realizations (0 before ``initialize``)."""
        return len(self._multiplicities)

    def initialize(self, catalog: StormCatalog, count: int, seed: int) -> None:
        """Draw every realization's year-block resample.

        One ``MersenneTwister(seed)`` stream serves every realization in order: realization ``b``
        draws ``next_int(|universe|)`` once per universe year (the complete observation years,
        empty ones included), counts the draws per year, and
        gives each storm the count of its storm-date year; its rate scale is the
        multiplicity-weighted exposure rate over the catalog's exposure sum, both accumulated in
        catalog index order.

        Parameters
        ----------
        catalog : stochastics.catalog.StormCatalog
            The bound catalog.
        count : int
            The realization count (at least 1).
        seed : int
            The ``"Catalog.Uncertainty"`` consumer seed.

        Raises
        ------
        TypeError
            If the catalog is not a ``StormCatalog``.
        ValueError
            If the count is not positive, the catalog holds no storms, a storm year is not among
            the declared observation years, ``ceil(record_years)`` years do not cover the storm
            years (without declared years), or a year selection holds an
            index outside the universe (an overriding _sample_year_selection). A resample that
            draws only empty years carries no storm and has rate scale 0.
        """
        if not isinstance(catalog, StormCatalog):
            raise TypeError(f"catalog must be a StormCatalog; got {type(catalog).__name__}.")
        count = operator.index(count)
        if count < 1:
            raise ValueError("The realization count must be positive.")
        storms = catalog.storms
        if not storms:
            raise ValueError("The catalog holds no storms; the year-block bootstrap needs at least one.")
        universe = self._universe(catalog, [storm.storm_date.year for storm in storms])
        slot_of_year = {year: slot for slot, year in enumerate(universe)}
        year_slot_of_storm = [slot_of_year[storm.storm_date.year] for storm in storms]
        random = MersenneTwister(seed)
        selection = np.zeros(len(universe), dtype=np.int64)
        multiplicities = []
        rate_scales = np.zeros(count, dtype=np.float64)
        for b in range(count):
            self._sample_year_selection(random, selection)
            if selection.size and (int(selection.min()) < 0 or int(selection.max()) >= selection.size):
                raise ValueError(f"Realization {b}'s year selection holds an index outside [0, {selection.size}).")
            year_counts = [0] * len(universe)
            for slot in selection.tolist():
                year_counts[slot] += 1
            row = [year_counts[slot] for slot in year_slot_of_storm]
            # The variant exposure mass in catalog index order, like the catalog's exposure sum, so the identity
            # multiset's numerator equals the denominator bit for bit and the scale is exactly 1.
            weighted_exposure_sum = 0.0
            for i, multiplicity in enumerate(row):
                if multiplicity > 0:
                    weighted_exposure_sum += (_divide(float(multiplicity), storms[i].exposure_years)
                                              * catalog.selection_weight(i))
            multiplicities.append(_read_only(np.array(row, dtype=np.int64)))
            rate_scales[b] = _divide(weighted_exposure_sum, catalog.selection_sum)
        self._year_universe = _read_only(np.array(universe, dtype=np.int64))
        self._multiplicities = tuple(multiplicities)
        self._rate_scales = _read_only(rate_scales)

    def _sample_year_selection(self, random: MersenneTwister, selection: np.ndarray) -> None:
        """Fill one realization's year selection with ``|universe|`` draws with replacement.

        Subclasses override it to pin degenerate resamples (the identity permutation drives the
        null-variant arithmetic through the production materialization).

        Parameters
        ----------
        random : stochastics.random.MersenneTwister
            The source's serial draw stream.
        selection : numpy.ndarray
            The int64 buffer to fill, one year index in ``[0, |universe|)`` per entry.
        """
        size = selection.size
        for k in range(size):
            selection[k] = random.next_int(size)

    def _require(self, realization: int) -> int:
        """Return a checked realization index."""
        if not self._multiplicities:
            raise RuntimeError("Call initialize() before reading realizations.")
        realization = operator.index(realization)
        if realization < 0 or realization >= len(self._multiplicities):
            raise ValueError(f"The realization index must lie in [0, {len(self._multiplicities)}).")
        return realization

    def multiplicities(self, realization: int) -> np.ndarray:
        """Return one realization's per-storm multiplicities, in catalog storm order.

        Parameters
        ----------
        realization : int
            The realization index.

        Returns
        -------
        numpy.ndarray
            The multiplicities (int64, read-only), ready for a design's ``fill_realization_state``.

        Raises
        ------
        RuntimeError
            Before ``initialize``.
        ValueError
            If the realization index is out of range.
        """
        return self._multiplicities[self._require(realization)]

    def rate_scale(self, realization: int) -> float:
        """Return one realization's replicate rate scale ``sum(m_i a_i) / sum(a_i)`` (exactly 1 for the identity).

        Parameters
        ----------
        realization : int
            The realization index.

        Returns
        -------
        float
            The rate scale; the replicate rate is the basin rate times it.

        Raises
        ------
        RuntimeError
            Before ``initialize``.
        ValueError
            If the realization index is out of range.
        """
        return float(self._rate_scales[self._require(realization)])

    def validate(self) -> tuple[bool, list[str]]:
        """Validate the configuration (none exists; the method keeps the source surface uniform).

        Returns
        -------
        tuple of (bool, list of str)
            ``(True, [])``.
        """
        return (True, [])

    def to_dict(self) -> dict[str, Any]:
        """Return the configuration dictionary (presence is the configuration).

        Returns
        -------
        dict
            ``{"type": "StormCatalogSource"}``, with ``"observation_years"`` when they are declared.
        """
        if self._observation_years is None:
            return {"type": "StormCatalogSource"}
        return {"type": "StormCatalogSource", "observation_years": list(self._observation_years)}

    def clone(self) -> StormCatalogSource:
        """Return an independent copy without runtime draws (the copy re-initializes at its next run).

        Returns
        -------
        StormCatalogSource
            A new, uninitialized source with the same declared observation years.
        """
        clone = type(self)()
        clone._observation_years = self._observation_years
        return clone

    def __repr__(self) -> str:
        return f"StormCatalogSource(realization_count={self.realization_count})"


class PoissonRateSource:
    """The distributional arrival-rate source: one catalog rate per realization by inverse CDF.

    The simulation annualizes each realization at ``lambda_basin = p_hit * rate`` while the storm
    selection tables stay fixed: the rate scales the Poisson count of arrivals, never their
    composition.

    Parameters
    ----------
    distribution : pynumerics.distributions.UnivariateDistribution, optional
        The distribution of the catalog arrival rate, in events per year over the transposition
        domain; the source is invalid until one is set.

    Raises
    ------
    TypeError
        If the distribution is not a ``UnivariateDistribution``.

    Examples
    --------
    >>> from pynumerics.distributions import Uniform
    >>> source = PoissonRateSource(Uniform(5.0, 10.0))
    >>> source.initialize(count=4, seed=42)
    >>> all(5.0 <= source.rate(i) <= 10.0 for i in range(4))
    True
    """

    def __init__(self, distribution: UnivariateDistribution | None = None) -> None:
        self._distribution: UnivariateDistribution | None = None
        self._rates = _read_only(np.zeros(0, dtype=np.float64))
        self.distribution = distribution

    @classmethod
    def from_dict(cls, element: Mapping[str, Any]) -> PoissonRateSource:
        """Rebuild a source from its configuration dictionary.

        Parameters
        ----------
        element : mapping
            The dictionary ``to_dict`` returned: ``type`` and, when set, ``distribution`` with the
            Numerics ``family`` name and the ``parameters`` in Numerics' order.

        Returns
        -------
        PoissonRateSource
            A new, uninitialized source.

        Raises
        ------
        TypeError
            If the element is not a mapping.
        ValueError
            If the element does not name ``PoissonRateSource`` or its distribution is unknown.
        """
        _check_type(element, "PoissonRateSource")
        record = element.get("distribution")
        if record is None:
            return cls()
        if not isinstance(record, Mapping):
            raise TypeError(f"distribution must be a mapping; got {type(record).__name__}.")
        return cls(create_distribution(str(record.get("family")), record.get("parameters", ())))

    @property
    def distribution(self) -> UnivariateDistribution | None:
        """The distribution of the catalog arrival rate; assigning another object discards the draws."""
        return self._distribution

    @distribution.setter
    def distribution(self, value: UnivariateDistribution | None) -> None:
        if value is not None and not isinstance(value, UnivariateDistribution):
            raise TypeError(f"distribution must be a UnivariateDistribution; got {type(value).__name__}.")
        if value is not self._distribution:
            self._distribution = value
            self._rates = _read_only(np.zeros(0, dtype=np.float64))

    @property
    def realization_count(self) -> int:
        """The number of initialized realizations (0 before ``initialize``)."""
        return int(self._rates.size)

    def initialize(self, count: int, seed: int) -> None:
        """Draw every realization's arrival rate: ``ppf(next_double())`` from one ``MersenneTwister(seed)``.

        Parameters
        ----------
        count : int
            The realization count (at least 1).
        seed : int
            The ``"PoissonRate.Uncertainty"`` consumer seed.

        Raises
        ------
        ValueError
            If the count is not positive, or a draw is not a finite positive rate (naming the
            realization).
        RuntimeError
            If the configuration is invalid (no distribution).
        """
        count = operator.index(count)
        if count < 1:
            raise ValueError("The realization count must be positive.")
        is_valid, messages = self.validate()
        if not is_valid:
            raise RuntimeError("The Poisson-rate source is invalid: " + " ".join(messages))
        distribution = self._distribution
        assert distribution is not None
        random = MersenneTwister(seed)
        rates = np.zeros(count, dtype=np.float64)
        for i in range(count):
            rate = float(distribution.inverse_cdf(random.next_double()))
            if not math.isfinite(rate) or rate <= 0.0:
                raise ValueError(f"Realization {i}'s arrival-rate draw is {rate}; the rate distribution must produce "
                                 "finite positive rates.")
            rates[i] = rate
        self._rates = _read_only(rates)

    def rate(self, realization: int) -> float:
        """Return one realization's arrival rate, in events per year.

        Parameters
        ----------
        realization : int
            The realization index.

        Returns
        -------
        float
            The rate.

        Raises
        ------
        RuntimeError
            Before ``initialize``.
        ValueError
            If the realization index is out of range.
        """
        if self._rates.size == 0:
            raise RuntimeError("Call initialize() before reading realizations.")
        realization = operator.index(realization)
        if realization < 0 or realization >= self._rates.size:
            raise ValueError(f"The realization index must lie in [0, {self._rates.size}).")
        return float(self._rates[realization])

    def validate(self) -> tuple[bool, list[str]]:
        """Validate the configuration.

        Returns
        -------
        tuple of (bool, list of str)
            Whether the source is valid, and the validation messages for each problem.
        """
        messages = []
        if self._distribution is None:
            messages.append("Error: The Poisson-rate source requires an arrival-rate distribution.")
        return (not messages, messages)

    def to_dict(self) -> dict[str, Any]:
        """Return the configuration dictionary.

        Returns
        -------
        dict
            ``type`` and, when a distribution is set, ``distribution`` (``family``, ``parameters``).

        Raises
        ------
        ValueError
            If the distribution is not a family of ``pynumerics.distributions.FAMILIES`` that its
            parameter vector rebuilds (a mixture, for example, has no such record).
        """
        element: dict[str, Any] = {"type": "PoissonRateSource"}
        if self._distribution is not None:
            family = self._distribution.type_name
            parameters = self._distribution.parameters.tolist()
            try:
                rebuilt = (family in FAMILIES and isinstance(self._distribution, FAMILIES[family])
                           and create_distribution(family, parameters) == self._distribution)
            except (ValueError, NotImplementedError):
                rebuilt = False
            if not rebuilt:
                raise ValueError(f"The {type(self._distribution).__name__} distribution has no configuration record.")
            element["distribution"] = {"family": family, "parameters": parameters}
        return element

    def clone(self) -> PoissonRateSource:
        """Return a copy of the configuration without runtime draws.

        The distributions are immutable, so the copy shares the distribution object.

        Returns
        -------
        PoissonRateSource
            A new, uninitialized source with the same distribution.
        """
        return type(self)(self._distribution)

    def __repr__(self) -> str:
        return f"PoissonRateSource(distribution={self._distribution!r}, realization_count={self.realization_count})"
