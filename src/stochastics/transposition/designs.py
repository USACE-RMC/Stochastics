"""The sampling designs of stochastic storm transposition: how one event's (stratum, storm, placement) draw composes.

``TranspositionSamplingDesign``, ``TranspositionRealizationState``, ``UniformTranspositionDesign``,
``EnumeratedDepthStratification`` and ``EnumeratedDepthDesign``. The event loop (``stochastics.recipe.sst``) owns
the uniform streams, the weights and the assembly; a design owns the selection tables those streams are
inverted through. ``prepare`` binds the catalog and the prepared kernels and builds the base
tables; the sampling methods are pure table inversions of caller-supplied uniforms, one uniform
each, through ``stochastics.transposition.selection``.

- ``UniformTranspositionDesign`` is plain transposition: K contiguous depth-rank strata
  (``stochastics.catalog.stratification``), exposure-weighted storm selection within each
  stratum, uniform placements over each storm's composed placement set, unit raw weights. K = 1
  is classical SST.
- ``EnumeratedDepthDesign`` is the exact pair-strata importance design: every (storm, placement)
  depth is enumerated once (``TranspositionEnumeration``), the pairs are cut into K depth bands
  at log-spaced tail-mass targets (``EnumeratedDepthStratification``), and each event samples
  the nominal measure conditioned on its band, storms by ``a_j * n_{j,s} / |V_j|`` and
  placements uniformly on the storm's in-band list, so raw weights stay identically 1. K = 1
  collapses structurally to the uniform design: the same selection table bit for bit and the
  kernels' own placement arrays (a storm without placements would be no member of an enumerated
  stratum, so ``prepare`` refuses it).

The realization-state seam is the year-block bootstrap: ``create_realization_state`` returns a
state born as the identity realization, and ``fill_realization_state`` reweights its tables and
stratum masses by a replicate's storm multiplicities over the fixed strata (an identity multiset
reproduces the base tables and masses bit for bit). A stratum whose every member drops out
carries exactly zero variant mass (the residual moves to the nearest stratum with mass: the last
stratum's down for the uniform design, stratum 0's up for the enumerated design) and samples
through its base table, so the event loop zero-weights its events. ``state.tables`` and
``state.masses`` are read-only views of a state.

Configuration round-trips through ``to_dict`` and ``TranspositionSamplingDesign.from_dict``,
keyed by the class name (a configuration change discards the prepared tables). The parametric design
(``ParametricTranspositionDesign``) samples through the event samplers.
Argument errors raise ``TypeError`` or ``ValueError``; using a design before ``prepare`` raises
``RuntimeError``.
"""

from __future__ import annotations

import hashlib
import math
import operator
import struct
from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any

import numpy as np

from stochastics._salts import STRATIFICATION_SALT
from stochastics.catalog.catalog import StormCatalog, _divide
from stochastics.catalog.stratification import StormCatalogStratification, _multiplicities, depth_rank_order
from stochastics.sampling.pattern_pairing import check_pattern_pairing
from stochastics.transposition.enumeration import TranspositionEnumeration, _check_enumeration_binding
from stochastics.transposition.kernels import ResponseKernels
from stochastics.transposition.selection import build_selection_table, sample_placement, search_cumulative

if TYPE_CHECKING:
    from stochastics.sampling.events import SstEventSampler
    from stochastics.sampling.parent import RainfallEventParent, RainfallParentDefinition
    from stochastics.sampling.parent_strata import SstParentSampler
    from stochastics.sampling.site_mixture import SiteMixture
    from stochastics.sampling.stratify import MagnitudeStratification
    from stochastics.transposition.depth_table import TranspositionDepthTable
    from stochastics.transposition.scaling import SstStormScaler

__all__ = [
    "DESIGN_TYPES",
    "STRATIFICATION_FINGERPRINT_VERSION",
    "EnumeratedDepthDesign",
    "EnumeratedDepthStratification",
    "ParametricTranspositionDesign",
    "TranspositionRealizationState",
    "TranspositionSamplingDesign",
    "UniformTranspositionDesign",
]

DESIGN_TYPES: tuple[str, ...] = ("UniformTranspositionDesign", "EnumeratedDepthDesign",
                                 "ParametricTranspositionDesign")
"""The design type names ``TranspositionSamplingDesign.from_dict`` dispatches on (the reference class names)."""

STRATIFICATION_FINGERPRINT_VERSION: str = STRATIFICATION_SALT
"""The version string that opens the enumerated-depth stratification's fingerprint stream."""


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


def _check_binding(catalog: StormCatalog, kernels: ResponseKernels) -> None:
    """Raise unless the arguments are a catalog and kernels bound to that very catalog."""
    if not isinstance(catalog, StormCatalog):
        raise TypeError(f"catalog must be a StormCatalog; got {type(catalog).__name__}.")
    if not isinstance(kernels, ResponseKernels):
        raise TypeError(f"kernels must be a ResponseKernels; got {type(kernels).__name__}.")
    if kernels.catalog is not catalog:
        raise ValueError("The kernels are bound to a different catalog instance.")


def _weighted_exposure_sum(catalog: StormCatalog, multiplicities: list[int]) -> float:
    """Return ``sum(m_i / Y_i * s_i)`` over the positive multiplicities, in catalog index order (``s_i`` the selection weight).

    A replicate whose multiplicities are all zero (a year-block draw of empty years alone) returns 0: it is a
    legitimate realization of rate 0, which the caller fills as an empty state.
    """
    total = 0.0
    for i, storm in enumerate(catalog.storms):
        if multiplicities[i] > 0:
            total += _divide(float(multiplicities[i]), storm.exposure_years) * catalog.selection_weight(i)
    if total <= 0.0 and any(m > 0 for m in multiplicities):
        raise ValueError("The replicate's storms carry no selection weight; the replicate carries no storms.")
    return total


def _fill_empty(state: _TableState, tables: Sequence[np.ndarray]) -> None:
    """Fill a state as the zero-rate realization: zero tables (storms draw through the base tables) and zero masses."""
    state._tables = [_read_only(np.zeros_like(np.asarray(table, dtype=np.float64))) for table in tables]
    state._masses = _read_only(np.zeros(len(tables), dtype=np.float64))


class TranspositionRealizationState:
    """The opaque per-realization sampling state of a design: one realization's selection tables.

    Workers create a state through ``create_realization_state`` and refresh it per replicate
    through ``fill_realization_state``; each design derives its own state shape. States are
    runtime-only and never serialized.
    """

    __slots__ = ()


class _TableState(TranspositionRealizationState):
    """A realization state of per-stratum cumulative tables and stratum masses."""

    __slots__ = ("_masses", "_tables")

    def __init__(self, tables: Sequence[np.ndarray], masses: np.ndarray) -> None:
        self._tables = [_read_only(np.array(table, dtype=np.float64)) for table in tables]
        self._masses = _read_only(np.array(masses, dtype=np.float64))

    @property
    def tables(self) -> tuple[np.ndarray, ...]:
        """The per-stratum cumulative selection tables over the fixed members (read-only views)."""
        return tuple(_read_only(table.view()) for table in self._tables)

    @property
    def masses(self) -> np.ndarray:
        """The variant stratum masses ``pi_s``, summing to 1 exactly (a read-only view)."""
        return _read_only(self._masses.view())


class _UniformRealizationState(_TableState):
    """The uniform design's realization state."""

    __slots__ = ()


class _EnumeratedRealizationState(_TableState):
    """The enumerated-depth design's realization state (placement lists are fixed)."""

    __slots__ = ()


class TranspositionSamplingDesign(ABC):
    """The sampling-design seam: base tables, one-uniform draws, raw weights, realization states.

    Subclasses implement ``prepare`` and the table inversions. ``uses_multipliers`` is False and
    ``has_unit_raw_weights`` True unless a design overrides them: the event loop then never draws the
    multiplier stream, every event carries multiplier 1, and the loop assembles with the exact
    ``pi_s / E_s`` weights.
    """

    @property
    @abstractmethod
    def stratum_count(self) -> int:
        """The number of strata K of the prepared design (raises ``RuntimeError`` before ``prepare``)."""

    @property
    @abstractmethod
    def stratum_masses(self) -> np.ndarray:
        """The nominal stratum masses ``pi_s`` of the prepared design, summing to 1 exactly."""

    @property
    @abstractmethod
    def is_prepared(self) -> bool:
        """Whether ``prepare`` has bound a catalog and built the tables."""

    @property
    def uses_multipliers(self) -> bool:
        """Whether the design samples an intensity multiplier (False: every event carries 1)."""
        return False

    @property
    def has_unit_raw_weights(self) -> bool:
        """Whether every raw event weight is identically 1 (uniform proposals)."""
        return True

    @property
    def depth_scratch_length(self) -> int:
        """The caller-owned scratch length ``evaluate_basin_depth`` needs (0: none)."""
        return 0

    @abstractmethod
    def prepare(self, catalog: StormCatalog, kernels: ResponseKernels) -> None:
        """Bind the catalog and the prepared kernels and build the base selection tables.

        Parameters
        ----------
        catalog : stochastics.catalog.StormCatalog
            The bound catalog, held by reference.
        kernels : stochastics.transposition.kernels.ResponseKernels
            The kernels of that catalog (their composed placement sets), held by reference.
        """

    @abstractmethod
    def sample_storm(self, stratum_index: int, uniform: float,
                     state: TranspositionRealizationState | None = None) -> int:
        """Sample one storm within a stratum from the base tables, or from a realization state's tables.

        Parameters
        ----------
        stratum_index : int
            The stratum index in ``[0, K)``.
        uniform : float
            The uniform draw in ``[0, 1)``.
        state : TranspositionRealizationState, optional
            A filled state of this design; a stratum with zero variant mass draws through the
            base table.

        Returns
        -------
        int
            The sampled catalog storm index.
        """

    @abstractmethod
    def sample_placement(self, stratum_index: int, storm_index: int, uniform: float) -> int:
        """Sample one placement for a storm within a stratum.

        Parameters
        ----------
        stratum_index : int
            The stratum the storm was sampled in.
        storm_index : int
            The catalog storm index.
        uniform : float
            The uniform draw in ``[0, 1)``.

        Returns
        -------
        int
            The sampled placement index (a flat grid index of the storm's composed set).
        """

    def sample_multiplier(self, storm_index: int, uniform: float) -> float:
        """Sample one intensity multiplier for a storm (1 unless a design overrides).

        Parameters
        ----------
        storm_index : int
            The catalog storm index.
        uniform : float
            The uniform draw (unread by the default).

        Returns
        -------
        float
            The multiplier.
        """
        return 1.0

    def sample_placed_multiplier(self, stratum_index: int, storm_index: int, placement_index: int,
                                 uniform: float) -> float:
        """Sample a placement-aware multiplier (``SampleMultiplier(stratum, storm, placement, u)``).

        Parameters
        ----------
        stratum_index : int
            The stratum the event was sampled in.
        storm_index : int
            The catalog storm index.
        placement_index : int
            The sampled placement.
        uniform : float
            The uniform draw.

        Returns
        -------
        float
            The multiplier; the default defers to ``sample_multiplier``.
        """
        return self.sample_multiplier(storm_index, uniform)

    def evaluate_basin_depth(self, kernels: ResponseKernels, storm_index: int, placement_index: int,
                             multiplier: float, scratch: np.ndarray | None = None) -> float:
        """Evaluate the design's rainfall metric of one event (the whole-block basin-average depth).

        Parameters
        ----------
        kernels : stochastics.transposition.kernels.ResponseKernels
            The prepared kernels.
        storm_index : int
            The sampled storm.
        placement_index : int
            The sampled placement.
        multiplier : float
            The event's multiplier.
        scratch : numpy.ndarray, optional
            A caller-owned buffer of ``depth_scratch_length`` values (unused by the default).

        Returns
        -------
        float
            The scaled basin-average depth.
        """
        return kernels.basin_average_depth(storm_index, placement_index, multiplier)

    def write_hyetograph(self, kernels: ResponseKernels, storm_index: int, placement_index: int,
                         sub_basin_index: int, multiplier: float, destination: np.ndarray, offset: int = 0) -> None:
        """Write one event's sub-basin hyetograph into a caller buffer (the transposed-hyetograph kernel).

        Parameters
        ----------
        kernels : stochastics.transposition.kernels.ResponseKernels
            The prepared kernels.
        storm_index : int
            The sampled storm.
        placement_index : int
            The sampled placement.
        sub_basin_index : int
            The sub-basin.
        multiplier : float
            The event's multiplier.
        destination : numpy.ndarray
            The float64 buffer.
        offset : int, optional
            The event's step offset in the buffer.
        """
        kernels.write_transposed_hyetograph(storm_index, placement_index, sub_basin_index, multiplier, destination,
                                            offset)

    def compute_raw_weight(self, storm_index: int, placement_index: int, multiplier: float) -> float:
        """Return the raw importance weight of a sampled event (1 for uniform proposals).

        Parameters
        ----------
        storm_index : int
            The sampled storm.
        placement_index : int
            The sampled placement.
        multiplier : float
            The sampled multiplier.

        Returns
        -------
        float
            The raw weight.
        """
        return 1.0

    @abstractmethod
    def create_realization_state(self) -> TranspositionRealizationState:
        """Create a realization state born as the identity (base) realization.

        Returns
        -------
        TranspositionRealizationState
            The state.
        """

    @abstractmethod
    def fill_realization_state(self, state: TranspositionRealizationState,
                               storm_multiplicities: Sequence[int]) -> None:
        """Refresh a state from a replicate's per-storm multiplicities over the fixed strata.

        Parameters
        ----------
        state : TranspositionRealizationState
            A state from ``create_realization_state``.
        storm_multiplicities : sequence of int
            Per-catalog-storm multiplicities (non-negative); all zero is the zero-rate realization (rate 0, no
            events: every stratum mass 0).
        """

    @abstractmethod
    def stratum_masses_of(self, state: TranspositionRealizationState) -> np.ndarray:
        """Return a realization state's stratum masses (the variant's shares, summing to 1 exactly).

        Parameters
        ----------
        state : TranspositionRealizationState
            A state of this design.

        Returns
        -------
        numpy.ndarray
            The masses, read-only.
        """

    @abstractmethod
    def validate(self) -> tuple[bool, list[str]]:
        """Validate the configuration (bindings are checked by ``prepare``).

        Returns
        -------
        tuple of (bool, list of str)
            Whether the configuration passes, and the validation message for each problem.
        """

    @abstractmethod
    def to_dict(self) -> dict[str, Any]:
        """Return the configuration dictionary, ``type`` the reference class name.

        Returns
        -------
        dict
            The configuration.
        """

    @abstractmethod
    def clone(self) -> TranspositionSamplingDesign:
        """Return a copy of the configuration.

        Returns
        -------
        TranspositionSamplingDesign
            The copy.
        """

    @staticmethod
    def from_dict(element: Mapping[str, Any]) -> TranspositionSamplingDesign:
        """Rebuild a design from its configuration dictionary, dispatching on ``type``.

        Parameters
        ----------
        element : mapping
            A dictionary ``to_dict`` returned.

        Returns
        -------
        TranspositionSamplingDesign
            The design, unprepared.

        Raises
        ------
        TypeError
            If the element is not a mapping.
        ValueError
            If the type names no known design.
        """
        if not isinstance(element, Mapping):
            raise TypeError(f"element must be a mapping; got {type(element).__name__}.")
        kind = element.get("type")
        if kind == "UniformTranspositionDesign":
            return UniformTranspositionDesign.from_dict(element)
        if kind == "EnumeratedDepthDesign":
            return EnumeratedDepthDesign.from_dict(element)
        if kind == "ParametricTranspositionDesign":
            return ParametricTranspositionDesign.from_dict(element)
        raise ValueError(f"Unknown transposition sampling design {kind!r}.")

    @staticmethod
    def _stratum(stratum_index: int, strata_count: int) -> int:
        """Return a checked stratum index."""
        s = operator.index(stratum_index)
        if s < 0 or s >= strata_count:
            raise ValueError(f"The stratum index must lie in [0, {strata_count}); got {s}.")
        return s


class UniformTranspositionDesign(TranspositionSamplingDesign):
    """Plain stochastic storm transposition: depth-rank strata, exposure-weighted storms, uniform placements.

    Parameters
    ----------
    strata_count : int, optional
        The number of depth-rank strata K (1, the default, is classical SST); ``validate``
        reports a value below 1 and ``prepare`` refuses one above the storm count.

    Notes
    -----
    The base tables are ``build_selection_table`` over each stratum's members (ascending catalog
    index) and the base masses are the stratification's own, so the event loop's ``pi_s / E_s``
    weights are the analyzer's bit for bit. A filled state's masses accumulate each stratum's
    multiplicity-weighted rates in depth-rank order (``rank_ordered_members``) over the
    index-order total, the stratification's own arithmetic, which is what makes the identity
    multiset reproduce the base masses bit for bit; the last stratum absorbs the residual (when
    it lost every member, the last stratum with mass absorbs it).

    Examples
    --------
    >>> design = UniformTranspositionDesign(strata_count=2)
    >>> design.to_dict()
    {'type': 'UniformTranspositionDesign', 'strata_count': 2}
    >>> design.is_prepared, design.uses_multipliers, design.has_unit_raw_weights
    (False, False, True)
    """

    def __init__(self, strata_count: int = 1) -> None:
        self._strata_count = operator.index(strata_count)
        self._catalog: StormCatalog | None = None
        self._kernels: ResponseKernels | None = None
        self._clear_tables()

    def _clear_tables(self) -> None:
        """Discard the stratification and the tables (a configuration edit; the bindings stay)."""
        self._stratification: StormCatalogStratification | None = None
        self._base_tables: tuple[np.ndarray, ...] = ()
        self._rank_ordered_members: tuple[np.ndarray, ...] = ()

    @classmethod
    def from_dict(cls, element: Mapping[str, Any]) -> UniformTranspositionDesign:
        """Rebuild a uniform design from its configuration dictionary.

        Parameters
        ----------
        element : mapping
            ``{"type": "UniformTranspositionDesign", "strata_count": K}`` (K defaults to 1).

        Returns
        -------
        UniformTranspositionDesign
            The design, unprepared.

        Raises
        ------
        TypeError
            If the element is not a mapping.
        ValueError
            If the element names another type.
        """
        _check_type(element, "UniformTranspositionDesign")
        return cls(operator.index(element.get("strata_count", 1)))

    @property
    def strata_count(self) -> int:
        """The configured number of depth-rank strata K; changing it discards the prepared tables."""
        return self._strata_count

    @strata_count.setter
    def strata_count(self, value: int) -> None:
        value = operator.index(value)
        if value != self._strata_count:
            self._strata_count = value
            self._clear_tables()

    @property
    def stratification(self) -> StormCatalogStratification | None:
        """The prepared depth-rank stratification, or None before ``prepare``."""
        return self._stratification

    @property
    def base_tables(self) -> tuple[np.ndarray, ...]:
        """The per-stratum cumulative exposure tables (read-only; empty before ``prepare``)."""
        return self._base_tables

    @property
    def rank_ordered_members(self) -> tuple[np.ndarray, ...]:
        """The per-stratum members in depth-rank order (read-only; empty before ``prepare``)."""
        return self._rank_ordered_members

    def _require(self) -> StormCatalogStratification:
        """Return the stratification or raise before ``prepare``."""
        if self._stratification is None:
            raise RuntimeError("Call prepare() before using the design.")
        return self._stratification

    @property
    def stratum_count(self) -> int:
        """The number of strata K of the prepared design."""
        return self._require().strata_count

    @property
    def stratum_masses(self) -> np.ndarray:
        """The prepared stratification's masses ``pi_s``, read-only."""
        return self._require().stratum_masses

    @property
    def is_prepared(self) -> bool:
        """Whether the design is prepared."""
        return self._stratification is not None

    def prepare(self, catalog: StormCatalog, kernels: ResponseKernels) -> None:
        """Stratify the catalog and build each stratum's exposure table.

        Parameters
        ----------
        catalog : stochastics.catalog.StormCatalog
            The bound catalog.
        kernels : stochastics.transposition.kernels.ResponseKernels
            The prepared kernels of that catalog.

        Raises
        ------
        TypeError
            If the arguments are not a catalog and kernels.
        ValueError
            If the kernels belong to another catalog instance or K lies outside ``[1, m]``.
        RuntimeError
            If the kernels are not prepared.
        """
        _check_binding(catalog, kernels)
        if not kernels.is_prepared:
            raise RuntimeError("Prepare the kernels before the design.")
        stratification = StormCatalogStratification(catalog, self._strata_count)
        strata = stratification.strata_count
        base_tables = tuple(_read_only(build_selection_table(catalog, stratification.storms_in_stratum(s)))
                            for s in range(strata))
        # The members in depth-rank order (the stratification's walk order): the global order sliced by the
        # contiguous stratum sizes. Variant masses accumulate over this order.
        order = depth_rank_order(catalog)
        members = []
        position = 0
        for s in range(strata):
            size = stratification.storms_in_stratum(s).size
            members.append(_read_only(order[position:position + size].copy()))
            position += size
        self._catalog = catalog
        self._kernels = kernels
        self._stratification = stratification
        self._base_tables = base_tables
        self._rank_ordered_members = tuple(members)

    def sample_storm(self, stratum_index: int, uniform: float,
                     state: TranspositionRealizationState | None = None) -> int:
        """Sample one storm within a stratum (see ``TranspositionSamplingDesign.sample_storm``).

        Parameters
        ----------
        stratum_index : int
            The stratum index in ``[0, K)``.
        uniform : float
            The uniform draw in ``[0, 1)``.
        state : TranspositionRealizationState, optional
            A state of this design; a stratum with zero variant mass draws through the base table.

        Returns
        -------
        int
            The sampled catalog storm index.

        Raises
        ------
        RuntimeError
            Before ``prepare``.
        ValueError
            If the stratum index is out of range or the state belongs to another design kind.
        """
        stratification = self._require()
        s = self._stratum(stratum_index, stratification.strata_count)
        cumulative = self._base_tables[s]
        if state is not None:
            if not isinstance(state, _UniformRealizationState) or len(state._tables) != stratification.strata_count:
                raise ValueError("The state does not belong to this prepared design.")
            cumulative = state._tables[s]
            if cumulative[-1] <= 0.0:
                cumulative = self._base_tables[s]
        index = search_cumulative(cumulative, float(uniform) * float(cumulative[-1]))
        return int(stratification.storms_in_stratum(s)[index])

    def sample_placement(self, stratum_index: int, storm_index: int, uniform: float) -> int:
        """Sample one placement uniformly over the storm's whole composed set (the stratum is ignored).

        Parameters
        ----------
        stratum_index : int
            The stratum (unread).
        storm_index : int
            The catalog storm index.
        uniform : float
            The uniform draw in ``[0, 1)``.

        Returns
        -------
        int
            The sampled placement index.

        Raises
        ------
        RuntimeError
            Before ``prepare``.
        ValueError
            If the storm index is outside the catalog or the storm has no placement.
        """
        if self._kernels is None:
            raise RuntimeError("Call prepare() before sampling.")
        return sample_placement(self._kernels.valid_placements(storm_index), uniform)

    def create_realization_state(self) -> TranspositionRealizationState:
        """Create a state born as the identity realization (copies of the base tables and masses).

        Returns
        -------
        TranspositionRealizationState
            The state.

        Raises
        ------
        RuntimeError
            Before ``prepare``.
        """
        stratification = self._require()
        return _UniformRealizationState(self._base_tables, stratification.stratum_masses)

    def fill_realization_state(self, state: TranspositionRealizationState,
                               storm_multiplicities: Sequence[int]) -> None:
        """Reweight a state's tables to ``m_i a_i`` and rescale its masses to the variant's exposure shares.

        Parameters
        ----------
        state : TranspositionRealizationState
            A state of this design.
        storm_multiplicities : sequence of int
            Per-catalog-storm multiplicities.

        Raises
        ------
        RuntimeError
            Before ``prepare``.
        TypeError
            If the state or the multiplicities are None, or a multiplicity is not an integer.
        ValueError
            If the state belongs to another design, the multiplicity list has the wrong length or
            a negative entry, or every stratum lost its members. Every multiplicity zero (a replicate that drew
            no storm-bearing year) is the zero-rate realization: zero masses in every stratum, storms drawing
            through the base tables.
        """
        stratification = self._require()
        if state is None:
            raise TypeError("state cannot be None.")
        strata = stratification.strata_count
        if not isinstance(state, _UniformRealizationState) or len(state._tables) != strata:
            raise ValueError("The state does not belong to this prepared design.")
        catalog = self._catalog
        assert catalog is not None
        multiplicities = _multiplicities(storm_multiplicities, len(catalog.storms))
        weighted_exposure_sum = _weighted_exposure_sum(catalog, multiplicities)
        if weighted_exposure_sum == 0.0:
            _fill_empty(state, self._base_tables)
            return
        counts = np.array(multiplicities, dtype=np.int64)
        storms = catalog.storms
        tables = []
        masses = np.zeros(strata, dtype=np.float64)
        mass_accounted = 0.0
        for s in range(strata):
            tables.append(_read_only(build_selection_table(catalog, stratification.storms_in_stratum(s),
                                                           multiplicities=counts)))
            mass = 0.0
            for member in self._rank_ordered_members[s].tolist():
                if multiplicities[member] > 0:
                    mass += (_divide(float(multiplicities[member]), storms[member].exposure_years)
                             * catalog.selection_weight(member))
            masses[s] = _divide(mass, weighted_exposure_sum)
            if s < strata - 1:
                mass_accounted += float(masses[s])
        # The last stratum absorbs the residual; when it lost every member, the last stratum with mass does.
        if tables[strata - 1][-1] > 0.0:
            masses[strata - 1] = 1.0 - mass_accounted
        else:
            masses[strata - 1] = 0.0
            absorber = -1
            for s in range(strata - 2, -1, -1):
                if tables[s][-1] > 0.0:
                    absorber = s
                    break
            if absorber < 0:
                raise ValueError("Every stratum has zero variant mass in this replicate.")
            others = 0.0
            for s in range(strata - 1):
                if s != absorber:
                    others += float(masses[s])
            masses[absorber] = 1.0 - others
        # The state changes only when the whole fill succeeds.
        state._tables = tables
        state._masses = _read_only(masses)

    def stratum_masses_of(self, state: TranspositionRealizationState) -> np.ndarray:
        """Return a state's stratum masses.

        Parameters
        ----------
        state : TranspositionRealizationState
            A state of this design.

        Returns
        -------
        numpy.ndarray
            The masses, read-only.

        Raises
        ------
        ValueError
            If the state belongs to another design kind.
        """
        if not isinstance(state, _UniformRealizationState):
            raise ValueError("The state does not belong to a uniform design.")
        return state.masses

    def validate(self) -> tuple[bool, list[str]]:
        """Validate the strata count.

        Returns
        -------
        tuple of (bool, list of str)
            Whether the configuration passes, and the messages.
        """
        messages = []
        if self._strata_count < 1:
            messages.append("Error: The strata count must be at least 1 for the uniform transposition design.")
        return (not messages, messages)

    def to_dict(self) -> dict[str, Any]:
        """Return the configuration dictionary.

        Returns
        -------
        dict
            ``{"type": "UniformTranspositionDesign", "strata_count": K}``.
        """
        return {"type": "UniformTranspositionDesign", "strata_count": self._strata_count}

    def clone(self) -> UniformTranspositionDesign:
        """Return an unprepared copy of the configuration.

        Returns
        -------
        UniformTranspositionDesign
            The copy.
        """
        return UniformTranspositionDesign(self._strata_count)

    def __repr__(self) -> str:
        return f"UniformTranspositionDesign(strata_count={self._strata_count}, prepared={self.is_prepared})"


def _stratification_fingerprint(strata_count: int, shallow: float, deep: float, boundaries: np.ndarray,
                                 masses: np.ndarray, pair_counts: np.ndarray) -> str:
    """Hash the canonical little-endian stream of a stratification's configuration and realized cuts."""
    digest = hashlib.sha256()
    version = STRATIFICATION_FINGERPRINT_VERSION.encode("utf-8")
    digest.update(struct.pack("<i", len(version)))
    digest.update(version)
    digest.update(struct.pack("<idd", strata_count, shallow, deep))
    digest.update(struct.pack("<i", boundaries.size))
    digest.update(np.ascontiguousarray(boundaries, dtype="<f8").tobytes())
    digest.update(struct.pack("<i", masses.size))
    digest.update(np.ascontiguousarray(masses, dtype="<f8").tobytes())
    digest.update(np.ascontiguousarray(pair_counts, dtype="<i8").tobytes())
    return digest.hexdigest()


def _locate_boundary(enumeration: TranspositionEnumeration, tail_mass: float) -> float:
    """Return the smallest pair depth whose exceedance mass does not exceed a target (bisection, then snap)."""
    lo = enumeration.min_depth
    hi = enumeration.max_depth
    # The deepest pairs alone can exceed the target: the boundary is then the maximum depth itself.
    if enumeration.exceedance_mass(hi) > tail_mass:
        return hi
    if enumeration.exceedance_mass(lo) <= tail_mass:
        return lo
    while True:
        mid = lo + 0.5 * (hi - lo)
        if mid <= lo or mid >= hi:
            break
        if enumeration.exceedance_mass(mid) <= tail_mass:
            hi = mid
        else:
            lo = mid
    return enumeration.smallest_depth_at_or_above(hi)


def _slice_bounds(enumeration: TranspositionEnumeration, boundaries: np.ndarray, strata: int) -> np.ndarray:
    """Return each storm's K + 1 positions into the enumeration's flat arrays against the realized boundaries."""
    offsets = enumeration.segment_offsets
    storm_count = len(enumeration.catalog.storms)
    bounds = np.zeros((storm_count, strata + 1), dtype=np.int64)
    for j in range(storm_count):
        bounds[j, 0] = offsets[j]
        for s in range(1, strata):
            bounds[j, s] = enumeration.lower_bound(j, float(boundaries[s - 1]))
        bounds[j, strata] = offsets[j + 1]
    return bounds


_TWO_STRATA_TARGETS = ("Two strata have a single cut, which is both the shallow and the deep tail-mass target; set "
                       "shallow_tail_mass equal to deep_tail_mass.")


def _band_masses(enumeration: TranspositionEnumeration, members: Sequence[Sequence[int]], bounds: np.ndarray,
                 strata: int) -> np.ndarray:
    """Return the nominal band masses: strata 1 to K - 1 over their members in catalog order, stratum 0 the residual."""
    catalog = enumeration.catalog
    offsets = enumeration.segment_offsets
    masses = np.zeros(strata, dtype=np.float64)
    mass_accounted = 0.0
    for s in range(1, strata):
        mass = 0.0
        for j in members[s]:
            j = int(j)
            size = int(offsets[j + 1] - offsets[j])
            count = int(bounds[j, s + 1] - bounds[j, s])
            mass += catalog.selection_rate(j) * (count / size)
        masses[s] = _divide(mass, catalog.selection_sum)
        mass_accounted += float(masses[s])
    masses[0] = 1.0 - mass_accounted
    return masses


class EnumeratedDepthStratification:
    """K depth bands over the enumerated (storm, placement) pairs, cut at log-spaced tail-mass targets.

    Parameters
    ----------
    enumeration : stochastics.transposition.enumeration.TranspositionEnumeration
        The exact enumeration to partition (non-empty).
    strata_count : int
        The number of strata K, at least 1.
    shallow_tail_mass : float
        The tail mass above the first cut ``tau_1``, in ``(0, 1)``; stratum 0 holds ``1 - tau_1``.
    deep_tail_mass : float
        The deepest stratum's tail mass ``tau_{K-1}``, in ``(0, shallow_tail_mass]``; equal
        targets admit at most two strata, and two strata (one cut, ``tau_1 = tau_{K-1}``) need
        equal targets.

    Raises
    ------
    TypeError
        If the enumeration is not a ``TranspositionEnumeration``.
    ValueError
        If K or a tail mass lies outside its domain, K is 2 and the two targets differ, the
        enumeration is empty, a stratum receives no pair (colliding cuts: lower K or raise the deep
        target), or stratum 0 is left without positive mass.

    Notes
    -----
    The targets descend geometrically from the shallow to the deep target, anchored at both
    ends exactly: ``tau_s = exp(log(deep) + (log(shallow) - log(deep)) * (K - 1 - s) / (K - 2))``
    for the interior cuts (``math.exp`` and ``math.log``, the reference C runtime calls). Each
    realized boundary ``b_s`` is the smallest enumerated pair depth whose exceedance mass (the
    enumeration's canonical ladder) does not exceed ``tau_s``, located by bisection on depth and
    snapped onto the pair depths; stratum s holds the pairs with depth in ``[b_s, b_{s+1})``.
    The masses ``pi_s = sum_j (a_j / sum(a)) * (n_{j,s} / |V_j|)`` accumulate over the members in
    catalog order and are normalized by the catalog's exposure sum; stratum 0 absorbs the
    residual (keeping the deep masses at full relative precision). ``fingerprint`` is the
    SHA-256 of the canonical little-endian stream of the configuration, the boundaries, the
    masses and the pair counts.
    """

    def __init__(self, enumeration: TranspositionEnumeration, strata_count: int, shallow_tail_mass: float,
                 deep_tail_mass: float) -> None:
        if not isinstance(enumeration, TranspositionEnumeration):
            raise TypeError(f"enumeration must be a TranspositionEnumeration; got {type(enumeration).__name__}.")
        strata = operator.index(strata_count)
        shallow = float(shallow_tail_mass)
        deep = float(deep_tail_mass)
        if strata < 1:
            raise ValueError("The strata count must be at least 1.")
        if not math.isfinite(shallow) or shallow <= 0.0 or shallow >= 1.0:
            raise ValueError("The shallow tail mass must lie in (0, 1).")
        if not math.isfinite(deep) or deep <= 0.0 or deep > shallow:
            raise ValueError("The deep tail mass must lie in (0, the shallow tail mass].")
        if strata > 2 and deep >= shallow:
            raise ValueError("Equal tail-mass targets admit at most two strata; separate the targets or lower K.")
        if strata == 2 and deep != shallow:
            raise ValueError(_TWO_STRATA_TARGETS)
        if enumeration.pair_count == 0:
            raise ValueError("The enumeration holds no (storm, placement) pairs.")
        targets = np.zeros(strata - 1, dtype=np.float64)
        for s in range(1, strata):
            if s == strata - 1:
                targets[s - 1] = deep
            elif s == 1:
                targets[s - 1] = shallow
            else:
                fraction = (strata - 1.0 - s) / (strata - 2.0)
                targets[s - 1] = math.exp(math.log(deep) + (math.log(shallow) - math.log(deep)) * fraction)
        boundaries = np.array([_locate_boundary(enumeration, float(target)) for target in targets], dtype=np.float64)
        storm_count = len(enumeration.catalog.storms)
        slice_bounds = _slice_bounds(enumeration, boundaries, strata)
        pair_counts = np.zeros(strata, dtype=np.int64)
        member_lists: list[list[int]] = [[] for _ in range(strata)]
        for j in range(storm_count):
            for s in range(strata):
                count = int(slice_bounds[j, s + 1] - slice_bounds[j, s])
                if count > 0:
                    pair_counts[s] += count
                    member_lists[s].append(j)
        for s in range(strata):
            if pair_counts[s] == 0:
                raise ValueError(f"Stratum {s} received no (storm, placement) pairs; the tail-mass cuts collided at "
                                 "the data's resolution — lower the strata count or raise the deep tail mass.")
        masses = _band_masses(enumeration, member_lists, slice_bounds, strata)
        if masses[0] <= 0.0:
            raise ValueError("Stratum 0 carries no positive nominal mass; the shallow tail mass leaves no frequent "
                             "remainder.")
        self._set(enumeration, strata, shallow, deep, targets, boundaries, masses, pair_counts,
                  [np.array(part, dtype=np.int64) for part in member_lists], slice_bounds,
                  _stratification_fingerprint(strata, shallow, deep, boundaries, masses, pair_counts))

    @classmethod
    def _from_parts(cls, enumeration: TranspositionEnumeration, strata: int, shallow: float, deep: float,
                    targets: np.ndarray, boundaries: np.ndarray, masses: np.ndarray, pair_counts: np.ndarray,
                    members: list[np.ndarray], slice_bounds: np.ndarray, fingerprint: str,
                    ) -> EnumeratedDepthStratification:
        """Restore a stratification from stored arrays (the prepared-kernels cache) without cutting again.

        The shapes, the slice bounds (recomputed from the stored boundaries on the enumeration),
        the pair counts and members they imply, the masses (recomputed with the constructor's
        arithmetic) and the fingerprint are checked; a disagreement raises ``ValueError``. The
        targets and the boundaries themselves are taken as stored: the targets pass through
        ``exp`` and ``log``, so recomputing them could differ in the last place across C runtimes.
        """
        storm_count = len(enumeration.catalog.storms)
        targets = np.array(targets, dtype=np.float64)
        boundaries = np.array(boundaries, dtype=np.float64)
        masses = np.array(masses, dtype=np.float64)
        pair_counts = np.array(pair_counts, dtype=np.int64)
        bounds = np.array(slice_bounds, dtype=np.int64)
        if (strata < 1 or targets.shape != (strata - 1,) or boundaries.shape != (strata - 1,)
                or masses.shape != (strata,) or pair_counts.shape != (strata,) or len(members) != strata
                or bounds.shape != (storm_count, strata + 1)):
            raise ValueError("The stored stratification's shapes do not match its strata count and catalog.")
        if not np.array_equal(bounds, _slice_bounds(enumeration, boundaries, strata)):
            raise ValueError("The stored slice bounds are not the enumeration's cuts at the stored boundaries.")
        counts = np.diff(bounds, axis=1)
        if not np.array_equal(counts.sum(axis=0), pair_counts):
            raise ValueError("The stored pair counts disagree with the slice bounds.")
        stored = [np.array(part, dtype=np.int64) for part in members]
        for s in range(strata):
            if not np.array_equal(stored[s], np.flatnonzero(counts[:, s] > 0)):
                raise ValueError(f"The stored members of stratum {s} disagree with the slice bounds.")
        if masses.tobytes() != _band_masses(enumeration, stored, bounds, strata).tobytes():
            raise ValueError("The stored stratum masses are not the slice bounds' nominal masses.")
        if _stratification_fingerprint(strata, shallow, deep, boundaries, masses, pair_counts) != fingerprint:
            raise ValueError("The stored stratification does not reproduce its fingerprint.")
        stratification = cls.__new__(cls)
        stratification._set(enumeration, strata, shallow, deep, targets, boundaries, masses, pair_counts, stored, bounds,
                            fingerprint)
        return stratification

    def _set(self, enumeration: TranspositionEnumeration, strata: int, shallow: float, deep: float,
             targets: np.ndarray, boundaries: np.ndarray, masses: np.ndarray, pair_counts: np.ndarray,
             members: list[np.ndarray], slice_bounds: np.ndarray, fingerprint: str) -> None:
        """Store the construction (shared by the constructor and the cache restore)."""
        self._enumeration = enumeration
        self._strata_count = strata
        self._shallow = shallow
        self._deep = deep
        self._targets = _read_only(targets)
        self._boundaries = _read_only(boundaries)
        self._masses = _read_only(masses)
        self._pair_counts = _read_only(pair_counts)
        self._members = tuple(_read_only(part) for part in members)
        self._slice_bounds = _read_only(slice_bounds)
        self._fingerprint = fingerprint

    @property
    def strata_count(self) -> int:
        """The number of strata K."""
        return self._strata_count

    @property
    def shallow_tail_mass(self) -> float:
        """The configured tail mass above the first cut."""
        return self._shallow

    @property
    def deep_tail_mass(self) -> float:
        """The configured deepest-stratum tail mass."""
        return self._deep

    @property
    def enumeration(self) -> TranspositionEnumeration:
        """The enumeration the strata partition."""
        return self._enumeration

    @property
    def tail_mass_targets(self) -> np.ndarray:
        """The tail-mass targets ``tau_1 .. tau_{K-1}``, descending (empty for K = 1), read-only."""
        return self._targets

    @property
    def realized_boundaries(self) -> np.ndarray:
        """The realized cut depths ``b_1 .. b_{K-1}``, ascending, each an enumerated pair depth, read-only."""
        return self._boundaries

    @property
    def stratum_masses(self) -> np.ndarray:
        """The nominal stratum masses ``pi_s``, summing to 1 exactly (stratum 0 absorbs the residual), read-only."""
        return self._masses

    @property
    def stratum_pair_counts(self) -> np.ndarray:
        """The per-stratum pair counts, int64, read-only."""
        return self._pair_counts

    @property
    def fingerprint(self) -> str:
        """The construction fingerprint: the lower-case hexadecimal SHA-256 of the canonical stream."""
        return self._fingerprint

    def storms_in_stratum(self, stratum_index: int) -> np.ndarray:
        """Return one stratum's member storms (those with at least one pair in the band), ascending.

        Parameters
        ----------
        stratum_index : int
            The stratum index in ``[0, K)``.

        Returns
        -------
        numpy.ndarray
            The member catalog storm indices, int64, read-only.

        Raises
        ------
        ValueError
            If the index lies outside ``[0, K)``.
        """
        s = operator.index(stratum_index)
        if s < 0 or s >= self._strata_count:
            raise ValueError(f"The stratum index must lie in [0, {self._strata_count}).")
        return self._members[s]

    def slice_bounds(self, storm_index: int) -> np.ndarray:
        """Return one storm's K + 1 positions into the enumeration's flat arrays (s to s + 1 is stratum s).

        Parameters
        ----------
        storm_index : int
            The catalog storm index.

        Returns
        -------
        numpy.ndarray
            The positions, int64, read-only.

        Raises
        ------
        ValueError
            If the storm index is outside the catalog.
        """
        j = operator.index(storm_index)
        if j < 0 or j >= self._slice_bounds.shape[0]:
            raise ValueError(f"storm_index must be in [0, {self._slice_bounds.shape[0]}); got {j}.")
        return self._slice_bounds[j]

    def count_in_stratum(self, storm_index: int, stratum_index: int) -> int:
        """Count one storm's pairs inside one stratum's depth band.

        Parameters
        ----------
        storm_index : int
            The catalog storm index.
        stratum_index : int
            The stratum index in ``[0, K)``.

        Returns
        -------
        int
            The count ``n_{j,s}``.

        Raises
        ------
        ValueError
            If an index is out of range.
        """
        positions = self.slice_bounds(storm_index)
        s = operator.index(stratum_index)
        if s < 0 or s >= self._strata_count:
            raise ValueError(f"The stratum index must lie in [0, {self._strata_count}).")
        return int(positions[s + 1] - positions[s])

    def __repr__(self) -> str:
        return (f"EnumeratedDepthStratification(strata_count={self._strata_count}, "
                f"shallow_tail_mass={self._shallow!r}, deep_tail_mass={self._deep!r})")


class EnumeratedDepthDesign(TranspositionSamplingDesign):
    """The exact pair-strata importance design: depth bands of the enumerated pairs, unit raw weights.

    Parameters
    ----------
    strata_count : int, optional
        The number of depth-band strata K (1, the default, is the uniform-canary collapse).
    shallow_tail_mass : float, optional
        The tail mass above the first cut (default 0.5).
    deep_tail_mass : float, optional
        The deepest stratum's tail mass (default 1e-6). With two strata the single cut is both
        targets, so ``validate`` and ``prepare`` refuse a shallow tail mass that differs from it.

    Notes
    -----
    Within stratum s the sampled pair distribution is the nominal one conditioned on the band,
    so the stratified estimator with the ``pi_s / E_s`` weights is unbiased with unit
    raw weights. A stratum's table weights each member by ``a_j * n_{j,s} / |V_j|``
    (``member_ratios``); its in-band placement lists ascend by placement index, a band holding a
    storm's every placement sharing the kernels' own array. ``prepare`` runs the enumeration
    sweep (or takes a given enumeration of the same binding) and caches on the exact (catalog,
    kernels) pair: preparing again over the same objects is a no-op, any configuration edit or
    rebinding rebuilds. A design restored from a prepared-kernels cache refuses to re-prepare
    over another binding or configuration. A filled state's masses accumulate over the fixed
    members with the base ratios; stratum 0 absorbs the residual (when it lost every member, the
    first stratum with mass does).

    Examples
    --------
    >>> design = EnumeratedDepthDesign(strata_count=3, shallow_tail_mass=0.4, deep_tail_mass=0.02)
    >>> design.validate()
    (True, [])
    >>> design.to_dict()["deep_tail_mass"]
    0.02
    """

    def __init__(self, strata_count: int = 1, shallow_tail_mass: float = 0.5, deep_tail_mass: float = 1e-6) -> None:
        self._strata_count = operator.index(strata_count)
        self._shallow = float(shallow_tail_mass)
        self._deep = float(deep_tail_mass)
        self._restored = False
        self._reset_prepared_state()

    def _reset_prepared_state(self) -> None:
        """Clear the prepared tables and the binding cache (a configuration edit)."""
        self._prepared_catalog: StormCatalog | None = None
        self._prepared_kernels: ResponseKernels | None = None
        self._stratification: EnumeratedDepthStratification | None = None
        self._base_tables: tuple[np.ndarray, ...] = ()
        self._member_ratios: tuple[np.ndarray, ...] = ()
        self._member_slots: tuple[np.ndarray, ...] = ()
        self._placement_lists: tuple[tuple[np.ndarray, ...], ...] = ()

    @classmethod
    def _from_parts(cls, kernels: ResponseKernels, stratification: EnumeratedDepthStratification,
                    base_tables: list[np.ndarray], placement_lists: list[list[np.ndarray]]) -> EnumeratedDepthDesign:
        """Restore a prepared design from stored tables (the prepared-kernels cache), marked restored.

        The member ratios are rederived from the slice bounds (``n_{j,s} / |V_j|``, the division the
        preparation performs); the tables must equal the ones the preparation builds from them and
        each placement list the storm's in-band placements in ascending order.
        """
        catalog = kernels.catalog
        strata = stratification.strata_count
        offsets = stratification.enumeration.segment_offsets
        storm_count = len(catalog.storms)
        if len(base_tables) != strata or len(placement_lists) != strata:
            raise ValueError("The stored design tables do not match its strata count.")
        tables, ratios_by_stratum, slots_by_stratum, lists = [], [], [], []
        for s in range(strata):
            members = stratification.storms_in_stratum(s).tolist()
            table = np.array(base_tables[s], dtype=np.float64)
            if table.shape != (len(members),) or len(placement_lists[s]) != len(members):
                raise ValueError(f"The stored design tables of stratum {s} do not match its members.")
            ratios = np.zeros(len(members), dtype=np.float64)
            slots = np.full(storm_count, -1, dtype=np.int64)
            sorted_placements = stratification.enumeration.sorted_placements
            for k, j in enumerate(members):
                ratios[k] = stratification.count_in_stratum(j, s) / int(offsets[j + 1] - offsets[j])
                slots[j] = k
                positions = stratification.slice_bounds(j)
                band = np.sort(sorted_placements[int(positions[s]):int(positions[s + 1])])
                if not np.array_equal(np.asarray(placement_lists[s][k]), band):
                    raise ValueError(f"The stored placement list of storm {j} in stratum {s} is not its in-band set.")
            built = build_selection_table(catalog, members, member_ratios=ratios)
            if table.tobytes() != built.tobytes():
                raise ValueError(f"The stored selection table of stratum {s} is not the one its members build.")
            tables.append(_read_only(table))
            ratios_by_stratum.append(_read_only(ratios))
            slots_by_stratum.append(_read_only(slots))
            lists.append(tuple(placement if placement is kernels.valid_placements(j) else _read_only(
                np.array(placement, dtype=np.int64)) for j, placement in zip(members, placement_lists[s], strict=True)))
        design = cls(strata, stratification.shallow_tail_mass, stratification.deep_tail_mass)
        design._prepared_catalog = catalog
        design._prepared_kernels = kernels
        design._stratification = stratification
        design._base_tables = tuple(tables)
        design._member_ratios = tuple(ratios_by_stratum)
        design._member_slots = tuple(slots_by_stratum)
        design._placement_lists = tuple(lists)
        design._restored = True
        return design

    @classmethod
    def from_dict(cls, element: Mapping[str, Any]) -> EnumeratedDepthDesign:
        """Rebuild an enumerated-depth design from its configuration dictionary.

        Parameters
        ----------
        element : mapping
            ``type``, ``strata_count`` (default 1), ``shallow_tail_mass`` (default 0.5) and
            ``deep_tail_mass`` (default 1e-6).

        Returns
        -------
        EnumeratedDepthDesign
            The design, unprepared.

        Raises
        ------
        TypeError
            If the element is not a mapping.
        ValueError
            If the element names another type.
        """
        _check_type(element, "EnumeratedDepthDesign")
        return cls(operator.index(element.get("strata_count", 1)), float(element.get("shallow_tail_mass", 0.5)),
                   float(element.get("deep_tail_mass", 1e-6)))

    @property
    def strata_count(self) -> int:
        """The configured number of depth bands K; changing it discards the prepared tables."""
        return self._strata_count

    @strata_count.setter
    def strata_count(self, value: int) -> None:
        value = operator.index(value)
        if value != self._strata_count:
            self._strata_count = value
            self._reset_prepared_state()

    @property
    def shallow_tail_mass(self) -> float:
        """The configured tail mass above the first cut; changing it discards the prepared tables."""
        return self._shallow

    @shallow_tail_mass.setter
    def shallow_tail_mass(self, value: float) -> None:
        value = float(value)
        if value != self._shallow:
            self._shallow = value
            self._reset_prepared_state()

    @property
    def deep_tail_mass(self) -> float:
        """The configured deepest-stratum tail mass; changing it discards the prepared tables."""
        return self._deep

    @deep_tail_mass.setter
    def deep_tail_mass(self, value: float) -> None:
        value = float(value)
        if value != self._deep:
            self._deep = value
            self._reset_prepared_state()

    @property
    def stratification(self) -> EnumeratedDepthStratification | None:
        """The prepared stratification (boundaries, masses, pair counts, fingerprint), or None."""
        return self._stratification

    @property
    def enumeration(self) -> TranspositionEnumeration | None:
        """The prepared exact enumeration, or None before ``prepare``."""
        return None if self._stratification is None else self._stratification.enumeration

    @property
    def base_tables(self) -> tuple[np.ndarray, ...]:
        """The per-stratum cumulative conditional-mass tables (read-only; empty before ``prepare``)."""
        return self._base_tables

    @property
    def member_ratios(self) -> tuple[np.ndarray, ...]:
        """The per-stratum member ratios ``n_{j,s} / |V_j|``, parallel to the members (read-only)."""
        return self._member_ratios

    @property
    def placement_lists(self) -> tuple[tuple[np.ndarray, ...], ...]:
        """The per-stratum, per-member in-band placement lists, ascending (read-only)."""
        return self._placement_lists

    @property
    def is_restored(self) -> bool:
        """Whether the design was restored from a prepared-kernels cache."""
        return self._restored

    def _require(self) -> EnumeratedDepthStratification:
        """Return the stratification or raise before ``prepare``."""
        if self._stratification is None:
            raise RuntimeError("Call prepare() before using the design.")
        return self._stratification

    @property
    def stratum_count(self) -> int:
        """The number of strata K of the prepared design."""
        return self._require().strata_count

    @property
    def stratum_masses(self) -> np.ndarray:
        """The prepared stratification's masses ``pi_s``, read-only."""
        return self._require().stratum_masses

    @property
    def is_prepared(self) -> bool:
        """Whether the design is prepared."""
        return self._stratification is not None

    def prepare(self, catalog: StormCatalog, kernels: ResponseKernels,
                enumeration: TranspositionEnumeration | None = None) -> None:
        """Enumerate the pairs, cut the depth bands, and build the conditional tables and placement lists.

        Parameters
        ----------
        catalog : stochastics.catalog.StormCatalog
            The bound catalog.
        kernels : stochastics.transposition.kernels.ResponseKernels
            The kernels of that catalog; prepared here when needed.
        enumeration : stochastics.transposition.enumeration.TranspositionEnumeration, optional
            An enumeration of the same binding (a restored cache's) to cut instead of sweeping
            again; it must be of this catalog and hold the kernels' placement sets.

        Raises
        ------
        TypeError
            If the arguments have the wrong types.
        ValueError
            If the kernels or the enumeration belong to another catalog or binding, a storm admits no
            valid placement, or the configuration cannot be cut (see ``EnumeratedDepthStratification``).
        RuntimeError
            If the design was restored from a cache and the binding or the configuration changed.
        """
        _check_binding(catalog, kernels)
        if (self._stratification is not None and self._prepared_catalog is catalog
                and self._prepared_kernels is kernels):
            return
        if self._restored:
            raise RuntimeError("Prepared design binding or settings changed; explicitly rebuild the preparation "
                               "bundle.")
        kernels.prepare()
        if kernels.storms_without_placements:
            # Such a storm is in no band: its exposure mass would fall to stratum 0 (K >= 2) or be renormalized away
            # (K = 1), so the nominal measure the bands condition would no longer be the catalog's.
            raise ValueError(f"Storms {list(kernels.storms_without_placements)[:5]} admit no valid placement; the "
                             "enumerated-depth design needs every storm to hold a placement (drop them from the "
                             "catalog).")
        if enumeration is None:
            enumeration = TranspositionEnumeration.enumerate(kernels)
        else:
            if not isinstance(enumeration, TranspositionEnumeration):
                raise TypeError(f"enumeration must be a TranspositionEnumeration; got {type(enumeration).__name__}.")
            if enumeration.catalog is not catalog:
                raise ValueError("The enumeration is bound to a different catalog instance.")
            _check_enumeration_binding(kernels, enumeration, "enumeration")
        stratification = EnumeratedDepthStratification(enumeration, self._strata_count, self._shallow, self._deep)
        strata = stratification.strata_count
        storm_count = len(catalog.storms)
        offsets = enumeration.segment_offsets
        base_tables = []
        ratios_by_stratum = []
        slots_by_stratum = []
        for s in range(strata):
            members = stratification.storms_in_stratum(s)
            ratios = np.zeros(members.size, dtype=np.float64)
            slots = np.full(storm_count, -1, dtype=np.int64)
            for k, j in enumerate(members.tolist()):
                size = int(offsets[j + 1] - offsets[j])
                ratios[k] = stratification.count_in_stratum(j, s) / size
                slots[j] = k
            ratios_by_stratum.append(_read_only(ratios))
            slots_by_stratum.append(_read_only(slots))
            base_tables.append(_read_only(build_selection_table(catalog, members, member_ratios=ratios)))
        # In-band placement lists ascending by placement index; a band holding a storm's every placement shares
        # the kernels' composed array (the K = 1 structural collapse).
        lists: list[list[np.ndarray | None]] = [[None] * stratification.storms_in_stratum(s).size
                                               for s in range(strata)]
        sorted_placements = enumeration.sorted_placements
        for j in range(storm_count):
            positions = stratification.slice_bounds(j)
            size = int(offsets[j + 1] - offsets[j])
            for s in range(strata):
                count = int(positions[s + 1] - positions[s])
                if count == 0:
                    continue
                slot = int(slots_by_stratum[s][j])
                if count == size:
                    lists[s][slot] = kernels.valid_placements(j)
                else:
                    lists[s][slot] = _read_only(np.sort(sorted_placements[int(positions[s]):int(positions[s + 1])]))
        self._prepared_catalog = catalog
        self._prepared_kernels = kernels
        self._stratification = stratification
        self._base_tables = tuple(base_tables)
        self._member_ratios = tuple(ratios_by_stratum)
        self._member_slots = tuple(slots_by_stratum)
        self._placement_lists = tuple(tuple(part) for part in lists)  # type: ignore[arg-type]

    def sample_storm(self, stratum_index: int, uniform: float,
                     state: TranspositionRealizationState | None = None) -> int:
        """Sample one storm within a band by its conditional pair mass (see the base class).

        Parameters
        ----------
        stratum_index : int
            The stratum index in ``[0, K)``.
        uniform : float
            The uniform draw in ``[0, 1)``.
        state : TranspositionRealizationState, optional
            A state of this design; a stratum with zero variant mass draws through the base table.

        Returns
        -------
        int
            The sampled catalog storm index.

        Raises
        ------
        RuntimeError
            Before ``prepare``.
        ValueError
            If the stratum index is out of range or the state belongs to another design kind.
        """
        stratification = self._require()
        s = self._stratum(stratum_index, stratification.strata_count)
        cumulative = self._base_tables[s]
        if state is not None:
            if (not isinstance(state, _EnumeratedRealizationState)
                    or len(state._tables) != stratification.strata_count):
                raise ValueError("The state does not belong to this prepared design.")
            cumulative = state._tables[s]
            if cumulative[-1] <= 0.0:
                cumulative = self._base_tables[s]
        index = search_cumulative(cumulative, float(uniform) * float(cumulative[-1]))
        return int(stratification.storms_in_stratum(s)[index])

    def sample_placement(self, stratum_index: int, storm_index: int, uniform: float) -> int:
        """Sample one placement uniformly on the storm's in-band list.

        Parameters
        ----------
        stratum_index : int
            The stratum the storm was sampled in.
        storm_index : int
            The catalog storm index (a member of the stratum).
        uniform : float
            The uniform draw in ``[0, 1)``.

        Returns
        -------
        int
            The sampled placement index.

        Raises
        ------
        RuntimeError
            Before ``prepare``.
        ValueError
            If an index is out of range or the storm has no pair in the stratum.
        """
        stratification = self._require()
        s = self._stratum(stratum_index, stratification.strata_count)
        slots = self._member_slots[s]
        j = operator.index(storm_index)
        if j < 0 or j >= slots.size or slots[j] < 0:
            raise ValueError(f"Storm {j} has no pair in stratum {s}.")
        return sample_placement(self._placement_lists[s][int(slots[j])], uniform)

    def create_realization_state(self) -> TranspositionRealizationState:
        """Create a state born as the identity realization (copies of the base tables and masses).

        Returns
        -------
        TranspositionRealizationState
            The state.

        Raises
        ------
        RuntimeError
            Before ``prepare``.
        """
        stratification = self._require()
        return _EnumeratedRealizationState(self._base_tables, stratification.stratum_masses)

    def fill_realization_state(self, state: TranspositionRealizationState,
                               storm_multiplicities: Sequence[int]) -> None:
        """Reweight a state's tables to ``m_j a_j r_j`` and its masses to the variant's conditional shares.

        Parameters
        ----------
        state : TranspositionRealizationState
            A state of this design.
        storm_multiplicities : sequence of int
            Per-catalog-storm multiplicities.

        Raises
        ------
        RuntimeError
            Before ``prepare``.
        TypeError
            If the state or the multiplicities are None, or a multiplicity is not an integer.
        ValueError
            If the state belongs to another design, the multiplicity list has the wrong length or
            a negative entry, or every stratum lost its members. Every multiplicity zero (a replicate that drew
            no storm-bearing year) is the zero-rate realization: zero masses in every stratum, storms drawing
            through the base tables.
        """
        stratification = self._require()
        if state is None:
            raise TypeError("state cannot be None.")
        strata = stratification.strata_count
        if not isinstance(state, _EnumeratedRealizationState) or len(state._tables) != strata:
            raise ValueError("The state does not belong to this prepared design.")
        catalog = self._prepared_catalog
        assert catalog is not None
        multiplicities = _multiplicities(storm_multiplicities, len(catalog.storms))
        weighted_exposure_sum = _weighted_exposure_sum(catalog, multiplicities)
        if weighted_exposure_sum == 0.0:
            _fill_empty(state, self._base_tables)
            return
        counts = np.array(multiplicities, dtype=np.int64)
        storms = catalog.storms
        tables = [_read_only(build_selection_table(catalog, stratification.storms_in_stratum(s),
                                                   member_ratios=self._member_ratios[s], multiplicities=counts))
                  for s in range(strata)]
        masses = np.zeros(strata, dtype=np.float64)
        mass_accounted = 0.0
        for s in range(1, strata):
            mass = 0.0
            ratios = self._member_ratios[s]
            for k, member in enumerate(stratification.storms_in_stratum(s).tolist()):
                if multiplicities[member] > 0:
                    mass += (_divide(float(multiplicities[member]), storms[member].exposure_years)
                             * catalog.selection_weight(member) * float(ratios[k]))
            masses[s] = _divide(mass, weighted_exposure_sum)
            mass_accounted += float(masses[s])
        # Stratum 0 absorbs the residual; when it lost every member, the first stratum with mass does.
        if tables[0][-1] > 0.0:
            masses[0] = 1.0 - mass_accounted
        else:
            masses[0] = 0.0
            absorber = -1
            for s in range(1, strata):
                if tables[s][-1] > 0.0:
                    absorber = s
                    break
            if absorber < 0:
                raise ValueError("Every stratum has zero variant mass in this replicate.")
            others = 0.0
            for s in range(1, strata):
                if s != absorber:
                    others += float(masses[s])
            masses[absorber] = 1.0 - others
        # The state changes only when the whole fill succeeds.
        state._tables = tables
        state._masses = _read_only(masses)

    def stratum_masses_of(self, state: TranspositionRealizationState) -> np.ndarray:
        """Return a state's stratum masses.

        Parameters
        ----------
        state : TranspositionRealizationState
            A state of this design.

        Returns
        -------
        numpy.ndarray
            The masses, read-only.

        Raises
        ------
        ValueError
            If the state belongs to another design kind.
        """
        if not isinstance(state, _EnumeratedRealizationState):
            raise ValueError("The state does not belong to an enumerated-depth design.")
        return state.masses

    def validate(self) -> tuple[bool, list[str]]:
        """Validate the strata count and the two tail-mass targets.

        Returns
        -------
        tuple of (bool, list of str)
            Whether the configuration passes, and the messages.
        """
        messages = []
        if self._strata_count < 1:
            messages.append("Error: The strata count must be at least 1 for the enumerated-depth design.")
        if not math.isfinite(self._shallow) or self._shallow <= 0.0 or self._shallow >= 1.0:
            messages.append("Error: The shallow tail mass must lie in (0, 1).")
        if not math.isfinite(self._deep) or self._deep <= 0.0 or self._deep > self._shallow:
            messages.append("Error: The deep tail mass must lie in (0, the shallow tail mass].")
        if self._strata_count > 2 and math.isfinite(self._deep) and self._deep >= self._shallow:
            messages.append("Error: Equal tail-mass targets admit at most two strata; separate the targets or lower "
                            "the strata count.")
        if self._strata_count == 2 and self._deep != self._shallow:
            messages.append("Error: " + _TWO_STRATA_TARGETS)
        return (not messages, messages)

    def to_dict(self) -> dict[str, Any]:
        """Return the configuration dictionary.

        Returns
        -------
        dict
            ``type``, ``strata_count``, ``shallow_tail_mass`` and ``deep_tail_mass``.
        """
        return {"type": "EnumeratedDepthDesign", "strata_count": self._strata_count,
                "shallow_tail_mass": self._shallow, "deep_tail_mass": self._deep}

    def clone(self) -> EnumeratedDepthDesign:
        """Return a copy sharing the immutable prepared tables (a configuration edit on the copy discards them).

        Returns
        -------
        EnumeratedDepthDesign
            The copy.
        """
        copy = EnumeratedDepthDesign(self._strata_count, self._shallow, self._deep)
        copy._prepared_catalog = self._prepared_catalog
        copy._prepared_kernels = self._prepared_kernels
        copy._stratification = self._stratification
        copy._base_tables = self._base_tables
        copy._member_ratios = self._member_ratios
        copy._member_slots = self._member_slots
        copy._placement_lists = self._placement_lists
        copy._restored = self._restored
        return copy

    def __repr__(self) -> str:
        return (f"EnumeratedDepthDesign(strata_count={self._strata_count}, shallow_tail_mass={self._shallow!r}, "
                f"deep_tail_mass={self._deep!r}, prepared={self.is_prepared})")


class ParametricTranspositionDesign(TranspositionSamplingDesign):
    """Fixed-quota SST integration over the aligned parent/pattern law of the IID event sampler.

    The Python implementation of ``ParametricTranspositionDesign``. ``prepare`` builds the peak-duration
    ``TranspositionDepthTable`` at the parent's critical duration by ``depth_method`` (or uses one bound through
    ``bind_depth_table``), the ``SstStormScaler`` and the ``SstEventSampler`` of the same joint law
    with nominal band proposals; the integration strata are the nonempty bands, with their nominal
    masses. An event draws its storm and placement within its band through the sampler's tables and
    its multiplier as the parent quantile of the band's interval over the pair's peak depth, so raw
    weights are 1 and the event loop assigns ``pi_s / E_s``; these are not IID event likelihoods. With a
    magnitude stratification the strata are its bins and an ``SstParentSampler`` draws parent-first
    joint batches (the per-event storm, placement and multiplier draws then refuse); a nonzero
    pattern-depth exponent makes the raw weights the conditional pattern ratios.

    ``pattern_pairing`` chooses how a magnitude meets a pattern (``stochastics.sampling.pattern_pairing``). Under
    ``knn``, the default, an event draws its magnitude from its stratum first and its pattern from the magnitude's
    donor set ``N_K(d)`` (``sample_paired_events``; the per-event storm and placement draws refuse), and the raw
    weight is 1 unless parent strata tilt the draw within the donor set. Under ``rank-band``, the reference rule
    and the rule of every recorded recipe without ``pattern_pairing``, the pattern comes from the magnitude's
    alignment band as described above. Catalog and rate
    uncertainty are refused (the realization-state methods raise ``NotImplementedError``): prepare a
    separately resolved IID sampler per realization instead.

    Parameters
    ----------
    parent : stochastics.sampling.parent.RainfallParentDefinition
        The immutable basin-average parent definition (copied).
    depth_units : str
        The catalog's depth units, identical to the parent's.
    band_probability_ends : sequence of float
        Strictly increasing requested quantile ends through 1.
    scaling_mode : str, default "entire_pattern"
        A ``stochastics.transposition.scaling.PATTERN_SCALING_MODES`` token (the reference member names
        accepted).
    magnitude : stochastics.sampling.stratify.MagnitudeStratification, optional
        A rainfall/volume-style parent stratification (copied). Built without a rule, it takes
        ``stochastics.sampling.parent_strata.SST_DEFAULT_WITHIN_BIN_RULE``, since the parent strata refuse the
        package default; a rule given explicitly is kept.
    pattern_depth_exponent : float, default 0
        The conditional pattern proposal tilt; requires ``magnitude``.
    minimum_pattern_depth : float, default 0
        The strict eligible pattern-depth cutoff (the parent rate is unchanged).
    depth_method : {"exact", "fft"}, default "fft"
        How ``prepare`` evaluates the pair table (``stochastics.transposition.depth_table.DEPTH_METHODS``):
        ``fft`` ranks the pairs into bands by FFT-correlated depths and evaluates every drawn pair exactly, so each
        multiplier, target and basin depth is exact; ``exact`` evaluates every pair by exact cell-by-cell sums.
        A runtime choice like a bound table: ``to_dict`` does not carry it, and a recipe records it through its
        depth-table fingerprints.
    pattern_pairing : {"knn", "rank-band"}, default "knn"
        How a parent magnitude is paired with a pattern: the severity-nearest donor storms, or the alignment bands.
    pattern_neighbours : int, default 50
        ``K`` of kNN pairing: every donor set holds at least this many distinct storms (at most the catalog's storms
        with an eligible pair, checked at ``prepare``).
    pattern_tilt : stochastics.sampling.site_mixture.SiteMixture, optional
        A site tilt within the kNN donor sets (keyword only; parent stratification and kNN pairing, no exponent):
        each magnitude's pattern is drawn in proportion to its donor mass times the mixture's ratio, and the parent
        rows carry the conditional ratio that restores the kNN law. ``to_dict`` records it by identity.

    Raises
    ------
    TypeError
        If the parent or the ends are missing.
    ValueError
        If the configuration does not validate (the messages joined).
    """

    def __init__(self, parent: RainfallParentDefinition, depth_units: str, band_probability_ends: Sequence[float],
                 scaling_mode: str = "entire_pattern", magnitude: MagnitudeStratification | None = None,
                 pattern_depth_exponent: float = 0.0,
                 minimum_pattern_depth: float = 0.0, depth_method: str = "fft", pattern_pairing: str = "knn",
                 pattern_neighbours: int = 50, *, pattern_tilt: SiteMixture | None = None) -> None:
        from stochastics.sampling.parent import RainfallParentDefinition
        from stochastics.sampling.stratify import MagnitudeStratification
        from stochastics.transposition.scaling import PATTERN_SCALING_MODE_NAMES, PATTERN_SCALING_MODES
        if parent is None:
            raise TypeError("parent must not be None.")
        if band_probability_ends is None:
            raise TypeError("band_probability_ends must not be None.")
        if not isinstance(parent, RainfallParentDefinition):
            raise TypeError(f"parent must be a RainfallParentDefinition; got {type(parent).__name__}.")
        if magnitude is not None and not isinstance(magnitude, MagnitudeStratification):
            raise TypeError(f"magnitude must be a MagnitudeStratification; got {type(magnitude).__name__}.")
        self._parent = parent.clone()
        self._depth_units = depth_units
        if scaling_mode in PATTERN_SCALING_MODE_NAMES:
            scaling_mode = PATTERN_SCALING_MODES[PATTERN_SCALING_MODE_NAMES.index(scaling_mode)]
        self._scaling_mode = scaling_mode
        from stochastics.sampling.parent_strata import with_sst_default_rule
        # A stratification built without a rule takes the parent strata's default (the package default is refused).
        self._magnitude = None if magnitude is None else with_sst_default_rule(magnitude).clone()
        self._exponent = float(pattern_depth_exponent)
        self._minimum = float(minimum_pattern_depth)
        self._depth_method = depth_method
        self._pattern_pairing = pattern_pairing
        self._pattern_neighbours = pattern_neighbours
        if pattern_tilt is not None:
            from stochastics.sampling.site_mixture import SiteMixture

            if not isinstance(pattern_tilt, SiteMixture):
                raise TypeError(f"pattern_tilt must be a SiteMixture; got {type(pattern_tilt).__name__}.")
        self._tilt = pattern_tilt
        self._ends = [float(x) for x in band_probability_ends]
        self._bound_table: Any = None
        self._reset_prepared_state()
        valid, messages = self.validate()
        if not valid:
            raise ValueError(" ".join(messages))

    def _reset_prepared_state(self) -> None:
        """Discard the runtime sampler, scaler, kernels and parent sampler."""
        self._sampler: Any = None
        self._scaler: Any = None
        self._kernels: ResponseKernels | None = None
        self._parent_sampler: Any = None
        self._band_indices: list[int] = []
        self._masses = _read_only(np.zeros(0, dtype=np.float64))

    @classmethod
    def from_dict(cls, element: Mapping[str, Any], *,
                  pattern_tilt: SiteMixture | None = None) -> ParametricTranspositionDesign:
        """Rebuild a design from its configuration dictionary (runtime bindings are rebound explicitly).

        Parameters
        ----------
        element : mapping
            ``type`` (``"ParametricTranspositionDesign"``), ``parent`` (a parent dictionary),
            ``depth_units``, ``band_ends``, ``scaling_mode``, ``magnitude`` (optional),
            ``pattern_depth_exponent`` and ``minimum_pattern_depth`` (default 0), ``pattern_pairing`` (default
            ``rank-band``: a configuration recorded without it is a rank-band design) and ``pattern_neighbours``
            (default 50). A ``pattern_tilt`` entry records a site tilt by identity only.
        pattern_tilt : stochastics.sampling.site_mixture.SiteMixture, optional
            The site tilt the configuration records, supplied again (its fingerprint must be the recorded one).

        Returns
        -------
        ParametricTranspositionDesign
            The design, unprepared.

        Raises
        ------
        TypeError
            If the element is not a mapping.
        ValueError
            If the type is wrong, the parent is missing, the configuration does not validate, or a recorded site
            tilt is not supplied (or the supplied one is not the recorded one).
        """
        from stochastics.sampling.parent import RainfallParentDefinition
        from stochastics.sampling.stratify import MagnitudeStratification
        _check_type(element, "ParametricTranspositionDesign")
        if "parent" not in element:
            raise ValueError("element: Parent definition is required.")
        magnitude = element.get("magnitude")
        recorded = element.get("pattern_tilt")
        if pattern_tilt is not None and not isinstance(getattr(pattern_tilt, "fingerprint", None), str):
            raise TypeError(f"pattern_tilt must be a SiteMixture; got {type(pattern_tilt).__name__}.")
        if recorded is not None and (pattern_tilt is None or pattern_tilt.fingerprint != recorded.get("fingerprint")):
            raise ValueError("The configuration records a site tilt; supply that SiteMixture as pattern_tilt.")
        if recorded is None and pattern_tilt is not None:
            raise ValueError("The configuration records no site tilt.")
        return cls(RainfallParentDefinition.from_dict(element["parent"]), element.get("depth_units", ""),
                   [float(x) for x in element.get("band_ends", [])], element.get("scaling_mode", "entire_pattern"),
                   None if magnitude is None else MagnitudeStratification.from_dict(magnitude),
                   float(element.get("pattern_depth_exponent", 0.0)), float(element.get("minimum_pattern_depth", 0.0)),
                   pattern_pairing=element.get("pattern_pairing", "rank-band"),
                   pattern_neighbours=element.get("pattern_neighbours", 50), pattern_tilt=pattern_tilt)

    @property
    def parent_definition(self) -> RainfallParentDefinition:
        """The immutable basin-average parent definition."""
        return self._parent

    @property
    def depth_units(self) -> str:
        """The declared catalog and parent units."""
        return self._depth_units

    @property
    def scaling_mode(self) -> str:
        """Where the common magnitude factor applies."""
        return self._scaling_mode

    @property
    def band_probability_ends(self) -> tuple[float, ...]:
        """The requested band ends."""
        return tuple(self._ends)

    @property
    def magnitude(self) -> MagnitudeStratification | None:
        """An independent copy of the parent stratification, or None for the alignment-band integrator."""
        return None if self._magnitude is None else self._magnitude.clone()

    @property
    def pattern_depth_exponent(self) -> float:
        """The conditional pattern proposal exponent."""
        return self._exponent

    @property
    def minimum_pattern_depth(self) -> float:
        """The strict pattern-depth eligibility cutoff; the parent rate is unchanged."""
        return self._minimum

    @property
    def pattern_pairing(self) -> str:
        """How a parent magnitude is paired with a pattern: ``knn`` or ``rank-band``."""
        return self._pattern_pairing

    @property
    def pattern_neighbours(self) -> int:
        """``K`` of kNN pairing (read only under ``knn``)."""
        return self._pattern_neighbours

    @property
    def depth_method(self) -> str:
        """How ``prepare`` evaluates a new pair table: ``fft`` (the default) or ``exact``."""
        return self._depth_method

    @property
    def parent_sampler(self) -> SstParentSampler | None:
        """The prepared full-stack ``SstParentSampler``, or None without a magnitude stratification."""
        return self._parent_sampler

    @property
    def sampler(self) -> SstEventSampler:
        """The prepared IID ``SstEventSampler`` of the same joint law (nominal band proposals)."""
        if self._sampler is None:
            raise RuntimeError("Prepare the parametric design first.")
        return self._sampler

    @property
    def scaler(self) -> SstStormScaler:
        """The prepared ``SstStormScaler``."""
        if self._scaler is None:
            raise RuntimeError("Prepare the parametric design first.")
        return self._scaler

    @property
    def is_prepared(self) -> bool:
        """Whether ``prepare`` has built the sampler."""
        return self._sampler is not None

    @property
    def uses_multipliers(self) -> bool:
        """True: every event samples a parent magnitude multiplier."""
        return True

    @property
    def has_unit_raw_weights(self) -> bool:
        """Whether the raw weights are 1 (a zero pattern-depth exponent and no site tilt)."""
        return self._exponent == 0.0 and self._tilt is None

    @property
    def stratum_count(self) -> int:
        """The number of integration strata (the nonempty bands, or the magnitude bins)."""
        if not self.is_prepared:
            raise RuntimeError("Prepare the parametric design first.")
        return int(self._masses.size)

    @property
    def stratum_masses(self) -> np.ndarray:
        """The integration masses (the nonempty bands' nominal masses, or the magnitude bins' weights)."""
        if not self.is_prepared:
            raise RuntimeError("Prepare the parametric design first.")
        return self._masses

    @property
    def depth_scratch_length(self) -> int:
        """The scratch length the peak-duration-window mode's basin depth needs (0 for the whole pattern)."""
        if self._scaling_mode != "peak_duration_window":
            return 0
        return max(storm.steps for storm in self.sampler.depth_table.catalog.storms)

    def compute_raw_weight(self, storm_index: int, placement_index: int, multiplier: float) -> float:
        """Return the conditional pattern ratio of the pair under parent strata, else 1.

        Parameters
        ----------
        storm_index : int
            The sampled storm.
        placement_index : int
            The sampled placement.
        multiplier : float
            The sampled multiplier (unread).

        Returns
        -------
        float
            The raw weight.
        """
        if self._parent_sampler is None:
            return 1.0
        if self._pattern_pairing == "knn":
            if self._exponent == 0.0 and self._tilt is None:
                return 1.0
            raise NotImplementedError("Under kNN pairing a tilted pattern's ratio depends on the event's magnitude; "
                                      "read the parent-strata row's conditional ratio.")
        return self._parent_sampler.conditional_ratio(self.scaler.find_pair_index(storm_index, placement_index))

    def bind_depth_table(self, depth_table: TranspositionDepthTable) -> None:
        """Bind reusable peak metrics, discarding only the lightweight sampling state.

        Parameters
        ----------
        depth_table : stochastics.transposition.depth_table.TranspositionDepthTable
            Immutable metrics, of any depth method; at ``prepare`` their duration must be the parent's and the
            table is rebound to the kernels (``TranspositionDepthTable.rebind``), which refuses another rainfall,
            geometry or placement order.

        Raises
        ------
        TypeError
            If the table is missing.
        """
        if depth_table is None:
            raise TypeError("depth_table must not be None.")
        self._bound_table = depth_table
        self._reset_prepared_state()

    def prepare(self, catalog: StormCatalog, kernels: ResponseKernels) -> None:
        """Build the depth table (unless bound), the scaler, the sampler and, with a magnitude, the parent sampler.

        Parameters
        ----------
        catalog : stochastics.catalog.StormCatalog
            The bound catalog.
        kernels : stochastics.transposition.kernels.ResponseKernels
            The kernels of that catalog object, with a complete sub-basin partition.

        Raises
        ------
        TypeError
            If an argument is of the wrong type.
        ValueError
            If the kernels are bound to another catalog, or the metrics, units or bands do not fit.
        """
        from stochastics.sampling.events import SstEventSampler
        from stochastics.sampling.parent_strata import SstParentSampler
        from stochastics.transposition.depth_table import TranspositionDepthTable
        from stochastics.transposition.scaling import SstStormScaler
        if not isinstance(catalog, StormCatalog):
            raise TypeError(f"catalog must be a StormCatalog; got {type(catalog).__name__}.")
        if not isinstance(kernels, ResponseKernels):
            raise TypeError(f"kernels must be a ResponseKernels; got {type(kernels).__name__}.")
        if kernels.catalog is not catalog:
            raise ValueError("Catalog and kernels must have the same binding.")
        if self.is_prepared and self._kernels is kernels:
            return
        if self._bound_table is None:
            table = TranspositionDepthTable.create(kernels, self._parent.critical_duration_hours,
                                                   method=self._depth_method)
        elif self._bound_table.critical_duration_hours != self._parent.critical_duration_hours:
            raise ValueError(f"The bound depth table's critical duration ({self._bound_table.critical_duration_hours!r} "
                             f"h) is not the parent's ({self._parent.critical_duration_hours!r} h).")
        else:
            # Rebinding checks the table's rainfall, geometry and placement identity against these kernels.
            table = self._bound_table.rebind(kernels)
        scaler = SstStormScaler(kernels, table, self._scaling_mode)
        sampler = SstEventSampler(table, self._depth_units, self._ends, self._parent,
                                  minimum_pattern_depth=self._minimum, pattern_pairing=self._pattern_pairing,
                                  pattern_neighbours=self._pattern_neighbours)
        band_indices = [b.index for b in sampler.bands if b.nominal_probability > 0.0]
        masses = [sampler.bands[s].nominal_probability for s in band_indices]
        parent_sampler = None
        if self._magnitude is not None:
            parent_sampler = SstParentSampler(sampler, self._magnitude, self._exponent, pattern_tilt=self._tilt)
            initialized = self._magnitude.clone()
            initialized.initialize()
            masses = [b.weight for b in initialized.stratification_bins]
        self._band_indices = band_indices
        self._masses = _read_only(np.array(masses, dtype=np.float64))
        self._parent_sampler = parent_sampler
        self._scaler = scaler
        self._sampler = sampler
        self._kernels = kernels

    def _band_of(self, stratum_index: int) -> int:
        """Return the configured band of a checked integration stratum."""
        return self._band_indices[self._stratum(stratum_index, len(self._band_indices))]

    def sample_storm(self, stratum_index: int, uniform: float, state: TranspositionRealizationState | None = None) -> int:
        """Sample a nominal conditional storm within a stratum's band.

        Parameters
        ----------
        stratum_index : int
            The integration stratum.
        uniform : float
            The uniform draw.
        state : TranspositionRealizationState, optional
            Refused: catalog and rate uncertainty are not supported.

        Returns
        -------
        int
            The catalog storm index.

        Raises
        ------
        NotImplementedError
            With a realization state, or under parent strata (they draw joint parent-first batches).
        RuntimeError
            Before ``prepare``.
        """
        if state is not None:
            raise NotImplementedError("Parametric fixed-quota catalog uncertainty is not supported.")
        sampler = self.sampler
        if self._parent_sampler is not None:
            raise NotImplementedError("Parent strata require a joint parent-first batch through ParentSampler.")
        self._require_rank_band()
        return sampler.select_storm_in_band(self._band_of(stratum_index), uniform)

    def _require_rank_band(self) -> None:
        """Refuse a per-event storm, placement or multiplier draw under kNN pairing (magnitude first)."""
        if self._pattern_pairing == "knn":
            raise NotImplementedError("kNN pattern pairing draws the magnitude first and the pattern from its donor "
                                      "set; use sample_paired_events.")

    def sample_paired_events(self, stratum_index: int, pattern_uniforms: Sequence[float],
                             magnitude_uniforms: Sequence[float]) -> dict[str, np.ndarray]:
        """Draw a stratum's events under kNN pairing: the magnitude in the band, then the pattern from its donors.

        Parameters
        ----------
        stratum_index : int
            The integration stratum (an alignment band; parent strata draw through the parent sampler instead).
        pattern_uniforms : sequence of float
            One uniform per event for the pattern within the donor set.
        magnitude_uniforms : sequence of float
            One uniform per event for the magnitude within the band's parent interval (``quantile_in_band``).

        Returns
        -------
        dict
            ``storm``, ``placement``, ``pair``, ``target``, ``multiplier`` (``target / depth``), ``donor_pairs`` and
            ``donor_storms`` of each event.

        Raises
        ------
        NotImplementedError
            Under ``rank-band`` pairing or parent strata.
        RuntimeError
            Before ``prepare``.
        """
        from stochastics.transposition.scaling import compute_scale_factor
        sampler = self.sampler
        if self._pattern_pairing != "knn" or self._parent_sampler is not None:
            raise NotImplementedError("sample_paired_events draws kNN-paired events of the alignment-band strata.")
        band = self._band_of(stratum_index)
        targets = np.array([sampler.quantile_in_band(band, float(u)) for u in magnitude_uniforms], dtype=np.float64)
        chosen = sampler.pairing.select(targets, pattern_uniforms)
        table = sampler.depth_table
        depths = table.pair_peaks(chosen.pair_index)[0]
        return {"storm": np.asarray(table.storm_indices)[chosen.pair_index],
                "placement": np.asarray(table.placement_indices)[chosen.pair_index], "pair": chosen.pair_index,
                "target": targets,
                "multiplier": np.array([compute_scale_factor(d, t) for d, t in zip(depths.tolist(), targets.tolist(),
                                                                                   strict=True)], dtype=np.float64),
                "donor_pairs": chosen.donor_pairs, "donor_storms": chosen.donor_storms}

    def sample_placement(self, stratum_index: int, storm_index: int, uniform: float) -> int:
        """Sample a nominal conditional placement of a storm within a stratum's band.

        Parameters
        ----------
        stratum_index : int
            The integration stratum.
        storm_index : int
            The sampled storm.
        uniform : float
            The uniform draw.

        Returns
        -------
        int
            The native placement index.

        Raises
        ------
        NotImplementedError
            Under parent strata.
        RuntimeError
            Before ``prepare``.
        """
        sampler = self.sampler
        if self._parent_sampler is not None:
            raise NotImplementedError("Parent strata require joint parent-first sampling.")
        self._require_rank_band()
        return sampler.select_placement_in_band(self._band_of(stratum_index), storm_index, uniform)

    def sample_multiplier(self, storm_index: int, uniform: float) -> float:
        """Refuse the storm-only multiplier: parametric SST needs the stratum and the placement.

        Parameters
        ----------
        storm_index : int
            The storm.
        uniform : float
            The uniform draw.

        Returns
        -------
        float
            Never returns.

        Raises
        ------
        NotImplementedError
            Always; use ``sample_placed_multiplier``.
        """
        raise NotImplementedError("Parametric SST requires the stratum and placement-aware multiplier overload.")

    def sample_placed_multiplier(self, stratum_index: int, storm_index: int, placement_index: int,
                                 uniform: float) -> float:
        """Sample the band's parent magnitude and return its common factor over the pair's peak depth.

        Parameters
        ----------
        stratum_index : int
            The integration stratum.
        storm_index : int
            The sampled storm.
        placement_index : int
            The sampled placement.
        uniform : float
            The magnitude uniform.

        Returns
        -------
        float
            The common scale factor.
        """
        return self.sample_worker_multiplier(stratum_index, storm_index, placement_index, uniform, None)

    def sample_worker_multiplier(self, stratum_index: int, storm_index: int, placement_index: int, uniform: float,
                                 parent: RainfallEventParent | None = None) -> float:
        """Sample the multiplier with an optional worker-owned event parent (``SampleWorkerMultiplier``).

        Parameters
        ----------
        stratum_index : int
            The integration stratum.
        storm_index : int
            The catalog storm.
        placement_index : int
            The native placement.
        uniform : float
            The magnitude uniform.
        parent : stochastics.sampling.parent.RainfallEventParent, optional
            A worker's parent clone (default: the sampler's parent).

        Returns
        -------
        float
            The common scale factor.

        Raises
        ------
        NotImplementedError
            Under parent strata.
        ValueError
            If the pair lies outside the stratum's band or is absent.
        RuntimeError
            Before ``prepare``.
        """
        from stochastics.transposition.scaling import compute_scale_factor
        if self._parent_sampler is not None:
            raise NotImplementedError("Parent strata require joint parent-first sampling.")
        self._require_rank_band()
        sampler = self.sampler
        table = sampler.depth_table
        pair = self.scaler.find_pair_index(storm_index, placement_index)
        # Band membership reads the table's depth; the factor the exact-order depth.
        depth = float(table.depths[pair])
        band_index = self._band_of(stratum_index)
        band = sampler.bands[band_index]
        if depth < band.minimum_catalog_depth or depth > band.maximum_catalog_depth:
            raise ValueError("placement_index: The selected storm/placement is outside the magnitude's severity band.")
        return compute_scale_factor(table.pair_peak(pair)[0], sampler.quantile_in_band(band_index, uniform, parent))

    def evaluate_basin_depth(self, kernels: ResponseKernels, storm_index: int, placement_index: int,
                             multiplier: float, scratch: np.ndarray | None = None) -> float:
        """Evaluate the scaled critical-duration basin depth of one event.

        Parameters
        ----------
        kernels : stochastics.transposition.kernels.ResponseKernels
            The prepared kernels (the scaler's).
        storm_index : int
            The sampled storm.
        placement_index : int
            The sampled placement.
        multiplier : float
            The event's multiplier.
        scratch : numpy.ndarray, optional
            A ``depth_scratch_length`` buffer, required in the peak-duration-window mode.

        Returns
        -------
        float
            The pair's peak depth times the multiplier (whole pattern), or the actual global peak of
            the window-scaled series.

        Raises
        ------
        TypeError
            If the window mode gets no scratch.
        """
        pair = self.scaler.find_pair_index(storm_index, placement_index)
        if self._scaling_mode == "entire_pattern":
            return self.sampler.depth_table.pair_peak(pair)[0] * multiplier
        if scratch is None:
            raise TypeError("scratch must not be None.")
        return self.scaler.evaluate_peak(pair, multiplier, scratch)[0]

    def evaluate_basin_depths(self, kernels: ResponseKernels, pair_indices: Sequence[int] | np.ndarray,
                              multipliers: Sequence[float] | np.ndarray) -> np.ndarray:
        """Evaluate the scaled critical-duration basin depths of many events, each bit for bit the scalar value.

        The batch form of ``evaluate_basin_depth`` over pair rows: every named pair's exact-order peak is evaluated
        in one ``TranspositionDepthTable.pair_peaks`` call, which reads each storm's catalog block once for all of its
        pairs, and each row then takes the value ``evaluate_basin_depth`` returns for its storm, placement and
        multiplier (the pair's peak times the multiplier, or the actual global peak of the window-scaled series).

        Parameters
        ----------
        kernels : stochastics.transposition.kernels.ResponseKernels
            The prepared kernels (the scaler's).
        pair_indices : array_like of int
            Each event's pair row in the design's depth table; a negative row (an empty year) evaluates to 0.
        multipliers : array_like of float
            Each event's multiplier, parallel to ``pair_indices``.

        Returns
        -------
        numpy.ndarray
            The float64 depths, parallel to ``pair_indices``.

        Raises
        ------
        ValueError
            If the two arrays differ in length or a row lies outside the table.
        """
        pairs = np.asarray(pair_indices, dtype=np.int64).ravel()
        factors = np.asarray(multipliers, dtype=np.float64).ravel()
        if pairs.size != factors.size:
            raise ValueError(f"pair_indices and multipliers must be parallel; got {pairs.size} and {factors.size} "
                             "values.")
        depths = np.zeros(pairs.size, dtype=np.float64)
        events = np.flatnonzero(pairs >= 0)
        if events.size == 0:
            return depths
        selected = pairs[events]
        peaks = self.sampler.depth_table.pair_peaks(selected)[0]
        if self._scaling_mode == "entire_pattern":
            depths[events] = peaks * factors[events]
            return depths
        scratch = np.zeros(self.depth_scratch_length, dtype=np.float64)
        for row, pair in zip(events.tolist(), selected.tolist(), strict=True):
            depths[row] = self.scaler.evaluate_peak(pair, float(factors[row]), scratch)[0]
        return depths

    def find_pair_indices(self, storm_indices: Sequence[int] | np.ndarray,
                          placement_indices: Sequence[int] | np.ndarray) -> np.ndarray:
        """Return the depth-table rows of native storm/placement pairs (the batch ``find_pair_index``).

        The table is ordered by storm, then placement, so each pair is found by a binary search of its combined key.

        Parameters
        ----------
        storm_indices : array_like of int
            Catalog storms.
        placement_indices : array_like of int
            Native placements, parallel to ``storm_indices``.

        Returns
        -------
        numpy.ndarray
            The int64 pair rows.

        Raises
        ------
        ValueError
            If the arrays differ in length or a pair is absent from the prepared table.
        """
        storms = np.asarray(storm_indices, dtype=np.int64).ravel()
        placements = np.asarray(placement_indices, dtype=np.int64).ravel()
        if storms.size != placements.size:
            raise ValueError(f"storm_indices and placement_indices must be parallel; got {storms.size} and "
                             f"{placements.size} values.")
        table = self.sampler.depth_table
        table_storms = np.asarray(table.storm_indices, dtype=np.int64)
        table_placements = np.asarray(table.placement_indices, dtype=np.int64)
        width = int(max(int(table_placements.max(initial=0)), int(placements.max(initial=0)))) + 1
        keys = table_storms * width + table_placements
        wanted = storms * width + placements
        rows = np.minimum(np.searchsorted(keys, wanted), keys.size - 1)
        absent = (keys[rows] != wanted) | (storms < 0) | (placements < 0)
        if absent.any():
            first = int(np.flatnonzero(absent)[0])
            raise ValueError(f"The pair (storm {int(storms[first])}, placement {int(placements[first])}) is absent "
                             "from the prepared depth table.")
        return rows.astype(np.int64)

    def write_hyetograph(self, kernels: ResponseKernels, storm_index: int, placement_index: int, sub_basin_index: int,
                         multiplier: float, destination: np.ndarray, offset: int = 0) -> None:
        """Write one event's scaled sub-basin hyetograph through the scaler.

        Parameters
        ----------
        kernels : stochastics.transposition.kernels.ResponseKernels
            The prepared kernels (the scaler's).
        storm_index : int
            The sampled storm.
        placement_index : int
            The sampled placement.
        sub_basin_index : int
            The sub-basin.
        multiplier : float
            The event's multiplier.
        destination : numpy.ndarray
            The float64 buffer.
        offset : int, optional
            The event's step offset in the buffer.
        """
        self.scaler.write_sub_basin(self.scaler.find_pair_index(storm_index, placement_index), sub_basin_index,
                                    multiplier, destination, offset)

    def create_realization_state(self) -> TranspositionRealizationState:
        """Refuse: use a separately resolved IID sampler for catalog and rate realizations.

        Returns
        -------
        TranspositionRealizationState
            Never returns.

        Raises
        ------
        NotImplementedError
            Always.
        """
        raise NotImplementedError("Use a separately resolved IID sampler for catalog/rate realizations; this "
                                  "fixed-quota adapter requires a fixed catalog rate.")

    def fill_realization_state(self, state: TranspositionRealizationState, storm_multiplicities: Sequence[int]) -> None:
        """Refuse: parametric fixed-quota catalog uncertainty is not supported.

        Parameters
        ----------
        state : TranspositionRealizationState
            A state.
        storm_multiplicities : sequence of int
            The multiplicities.

        Raises
        ------
        NotImplementedError
            Always.
        """
        raise NotImplementedError("Parametric fixed-quota catalog uncertainty is not supported.")

    def stratum_masses_of(self, state: TranspositionRealizationState) -> np.ndarray:
        """Refuse: parametric fixed-quota catalog uncertainty is not supported.

        Parameters
        ----------
        state : TranspositionRealizationState
            A state.

        Returns
        -------
        numpy.ndarray
            Never returns.

        Raises
        ------
        NotImplementedError
            Always.
        """
        raise NotImplementedError("Parametric fixed-quota catalog uncertainty is not supported.")

    def validate(self) -> tuple[bool, list[str]]:
        """Validate the units, the scaling mode, the tilt, the cutoff, the depth method, the magnitude and the band ends.

        Returns
        -------
        tuple of (bool, list of str)
            Whether the configuration passes, and the validation message for each problem.
        """
        from stochastics.sampling.stratify import CODED_WITHIN_BIN_RULES
        from stochastics.transposition.depth_table import DEPTH_METHODS
        from stochastics.transposition.scaling import PATTERN_SCALING_MODES
        messages = []
        units = self._depth_units
        if not isinstance(units, str) or not units.strip() or units != self._parent.depth_units:
            messages.append("Error: Catalog and parent depth units must agree exactly.")
        if self._scaling_mode not in PATTERN_SCALING_MODES:
            messages.append("Error: Unknown scaling mode.")
        if not math.isfinite(self._exponent) or (self._magnitude is None and self._exponent != 0.0):
            messages.append("Error: Conditional pattern tilt requires parent stratification and a finite exponent.")
        if self._tilt is not None and (self._magnitude is None or self._pattern_pairing != "knn"
                                       or self._exponent != 0.0):
            messages.append("Error: A site tilt requires parent stratification, kNN pattern pairing and a zero "
                            "pattern-depth exponent.")
        if not math.isfinite(self._minimum) or self._minimum < 0.0:
            messages.append("Error: Minimum pattern depth must be finite and nonnegative.")
        if self._depth_method not in DEPTH_METHODS:
            messages.append(f"Error: Unknown depth method {self._depth_method!r}; use one of {DEPTH_METHODS}.")
        try:
            check_pattern_pairing(self._pattern_pairing, self._pattern_neighbours)
        except ValueError as error:
            messages.append(f"Error: {error}")
        if self._magnitude is not None:
            messages.extend(self._magnitude.validate()[1])
            if self._magnitude.tail_bin:
                messages.append("Error: the parent strata of ParametricTranspositionDesign do not support a tail bin.")
            if self._magnitude.rule not in CODED_WITHIN_BIN_RULES:
                messages.append("Error: the parent strata of ParametricTranspositionDesign identify the stratification "
                                f"by its XML element, and the rule {self._magnitude.rule!r} has no WithinBinRule code.")
            if not math.isnan(self._magnitude.skip_event_aep):
                messages.append("Error: Parent probability skipping is not supported by parametric SST.")
        ends = self._ends
        if (not ends or ends[-1] != 1.0
                or any(not math.isfinite(x) or x <= (0.0 if i == 0 else ends[i - 1]) for i, x in enumerate(ends))):
            messages.append("Error: Explicit severity band ends must increase through one.")
        return (not messages, messages)

    def to_dict(self) -> dict[str, Any]:
        """Return the configuration dictionary (runtime bindings are not serialized).

        Returns
        -------
        dict
            ``type``, ``depth_units``, ``scaling_mode``, ``parent``, ``band_ends``, ``magnitude`` (None
            without), ``pattern_depth_exponent`` and ``minimum_pattern_depth`` (not the runtime ``depth_method``),
            and under kNN pairing ``pattern_pairing`` (``knn``) and ``pattern_neighbours``; a rank-band design writes
            neither, so its configuration is the one recorded before kNN pairing existed.
        """
        return {"type": "ParametricTranspositionDesign", "depth_units": self._depth_units,
                "scaling_mode": self._scaling_mode, "parent": self._parent.to_dict(), "band_ends": list(self._ends),
                "magnitude": None if self._magnitude is None else self._magnitude.to_dict(),
                "pattern_depth_exponent": self._exponent, "minimum_pattern_depth": self._minimum,
                **({"pattern_pairing": "knn", "pattern_neighbours": int(self._pattern_neighbours)}
                   if self._pattern_pairing == "knn" else {}),
                **({"pattern_tilt": self._tilt.to_dict()} if self._tilt is not None else {})}

    def clone(self) -> ParametricTranspositionDesign:
        """Return a copy that keeps the bound (or prepared) depth table and shares the prepared sampling state.

        The scaler, the event sampler and the parent sampler a ``prepare`` builds are never changed afterwards (their
        only later writes are lazily built tables, each a deterministic function of the binding), so a prepared
        design's copy shares them by reference: preparing it again for the same kernels does nothing, and a copy
        prepared for other kernels builds its own.

        Returns
        -------
        ParametricTranspositionDesign
            The copy.
        """
        copy = ParametricTranspositionDesign(self._parent, self._depth_units, self._ends, self._scaling_mode,
                                             self._magnitude, self._exponent, self._minimum, self._depth_method,
                                             self._pattern_pairing, self._pattern_neighbours, pattern_tilt=self._tilt)
        copy._bound_table = (self._bound_table if self._bound_table is not None
                             else None if self._sampler is None else self._sampler.depth_table)
        if self._sampler is not None:
            copy._band_indices, copy._masses = self._band_indices, self._masses
            copy._parent_sampler, copy._scaler = self._parent_sampler, self._scaler
            copy._sampler, copy._kernels = self._sampler, self._kernels
        return copy

    def __repr__(self) -> str:
        return (f"ParametricTranspositionDesign(bands={self._ends!r}, scaling_mode={self._scaling_mode!r}, "
                f"pattern_pairing={self._pattern_pairing!r}, prepared={self.is_prepared})")
