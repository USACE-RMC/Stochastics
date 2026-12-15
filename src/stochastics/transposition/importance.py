"""Importance-sampled nonparametric storm transposition: the site-mixture design.

``SiteMixtureDesign`` is a ``TranspositionSamplingDesign`` that draws the catalog's storm-placement pairs from a
``stochastics.sampling.site_mixture.SiteMixture`` proposal ``q = p h`` instead of their nominal law ``p``. The
nominal law is the uniform design's: each storm by its exposure rate (times its selection weight), each placement
uniformly over the storm's composed placement set, the ``nominal_probabilities`` of a ``TranspositionDepthTable``.
The design has one stratum of mass one. An event draws its storm from the storm marginal of ``q``,

.. math::

    q(s) = \\sum_{j \\in s} q_j, \\qquad q(j \\mid s) = q_j / q(s),

and its raw weight is the importance ratio ``p_j / q_j = 1 / h_j``. The fixed-quota generator
(``stochastics.recipe.sst.generate_sst_fixed_quota``) assembles the self-normalized weights ``w_e / sum_k w_k``,
the estimator of a stratum with relative likelihood ratios that the post-processor and the water-year cell
estimator read.

A routing model routes a site-mixture recipe through its routing view (``stochastics.recipe.importance.routing_recipe``):
the same events under the uniform design's own weights, which the model checks. The importance weights stay in the
Stochastics recipe; the model never sees them.

A design holds its mixture and depth table by reference; both are immutable. Catalog knowledge uncertainty (the
catalog bootstrap) is not supported: the mixture is built over one catalog's pairs.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any

import numpy as np

from stochastics.catalog.catalog import StormCatalog
from stochastics.sampling.site_mixture import SiteMixture
from stochastics.transposition.depth_table import TranspositionDepthTable, context_fingerprint
from stochastics.transposition.designs import (
    TranspositionRealizationState,
    TranspositionSamplingDesign,
    _check_binding,
    _read_only,
)
from stochastics.transposition.kernels import ResponseKernels

__all__ = ["SiteMixtureDesign"]

_NOMINAL_TOLERANCE = 1e-12
"""The relative tolerance of the mixture's nominal law against the table's."""

_NO_KNOWLEDGE_UNCERTAINTY = "The site-mixture design does not support catalog knowledge uncertainty."
"""The refusal of every realization-state member: the mixture is built over one catalog's pairs."""


class SiteMixtureDesign(TranspositionSamplingDesign):
    """Draw catalog pairs from a site-mixture proposal and weigh each by its importance ratio.

    Parameters
    ----------
    mixture : stochastics.sampling.site_mixture.SiteMixture
        A mixture over the table's pairs, in table order, whose nominal law is the table's.
    depth_table : stochastics.transposition.depth_table.TranspositionDepthTable
        The pair table the mixture was built on (its pairs in catalog then placement order).

    Raises
    ------
    TypeError
        If the arguments are not a mixture and a depth table.
    ValueError
        If the mixture does not hold one item per pair or its nominal law is not the table's.

    Examples
    --------
    >>> # design = SiteMixtureDesign(SiteMixture.build(table.nominal_probabilities, axes), table)
    >>> # recipe = generate_sst_fixed_quota(design, catalog, kernels, grid=grid, events_per_stratum=10_000,
    >>> #                                   master_seed=seed)
    """

    def __init__(self, mixture: SiteMixture, depth_table: TranspositionDepthTable) -> None:
        if not isinstance(mixture, SiteMixture):
            raise TypeError(f"mixture must be a SiteMixture; got {type(mixture).__name__}.")
        if not isinstance(depth_table, TranspositionDepthTable):
            raise TypeError(f"depth_table must be a TranspositionDepthTable; got {type(depth_table).__name__}.")
        if mixture.nominal.size != depth_table.pair_count:
            raise ValueError(f"The mixture holds {mixture.nominal.size} items; the table holds "
                             f"{depth_table.pair_count} pairs.")
        nominal = np.asarray(depth_table.nominal_probabilities, dtype=np.float64)
        expected = nominal / math.fsum(nominal.tolist())
        if not bool(np.allclose(mixture.nominal, expected, rtol=_NOMINAL_TOLERANCE, atol=0.0)):
            raise ValueError("The mixture's nominal law is not the table's pair law (the uniform design's); build it "
                             "over depth_table.nominal_probabilities.")
        storms = np.asarray(depth_table.storm_indices, dtype=np.int64)
        placements = np.asarray(depth_table.placement_indices, dtype=np.int64)
        same = storms[1:] == storms[:-1]
        if bool(np.any(storms[1:] < storms[:-1])) or bool(np.any(same & (placements[1:] <= placements[:-1]))):
            # The draws find a storm's segment and a placement inside it by search.
            raise ValueError("The table's pairs must be storm-major: storms non-decreasing, placements strictly "
                             "increasing within a storm.")
        self._mixture = mixture
        self._table = depth_table
        self._kernels: ResponseKernels | None = None
        self._storm_cumulative: np.ndarray | None = None
        self._starts: np.ndarray | None = None
        self._within: np.ndarray | None = None

    # -- identity ------------------------------------------------------------------------------------------------------

    @property
    def mixture(self) -> SiteMixture:
        """The proposal (immutable, shared by clones)."""
        return self._mixture

    @property
    def depth_table(self) -> TranspositionDepthTable:
        """The pair table (immutable, shared by clones)."""
        return self._table

    @property
    def stratum_count(self) -> int:
        """One stratum (raises ``RuntimeError`` before ``prepare``)."""
        self._require()
        return 1

    @property
    def stratum_masses(self) -> np.ndarray:
        """The one stratum's mass, exactly 1."""
        self._require()
        return _read_only(np.ones(1))

    @property
    def is_prepared(self) -> bool:
        """Whether ``prepare`` has bound the kernels and built the storm tables."""
        return self._kernels is not None

    @property
    def has_unit_raw_weights(self) -> bool:
        """False: each event carries its importance ratio."""
        return False

    # -- preparation ---------------------------------------------------------------------------------------------------

    def prepare(self, catalog: StormCatalog, kernels: ResponseKernels) -> None:
        """Bind the kernels the table was built on and build the storm and within-storm proposal tables.

        Parameters
        ----------
        catalog : stochastics.catalog.StormCatalog
            The bound catalog.
        kernels : stochastics.transposition.kernels.ResponseKernels
            Its prepared kernels; their binding (catalog content, geometry, placement order) must be the table's.

        Raises
        ------
        TypeError
            If the arguments are not a catalog and kernels.
        ValueError
            If the kernels belong to another catalog instance, or the table was built on other kernels.
        RuntimeError
            If the kernels are not prepared.
        """
        _check_binding(catalog, kernels)
        if not kernels.is_prepared:
            raise RuntimeError("Prepare the kernels before the design.")
        table = self._table
        binding = context_fingerprint(kernels, table.critical_duration_hours, method=table.method)
        if binding != table.context_fingerprint:
            raise ValueError("The depth table was built on other kernels (its context fingerprint differs).")
        storms = np.asarray(table.storm_indices, dtype=np.int64)
        count = len(catalog.storms)
        starts = np.searchsorted(storms, np.arange(count + 1), side="left")
        proposal = self._mixture.proposal
        storm_mass = np.array([math.fsum(proposal[starts[s]:starts[s + 1]].tolist()) for s in range(count)])
        storm_cumulative = np.cumsum(storm_mass)
        storm_cumulative /= storm_cumulative[-1]
        within = np.empty(proposal.size)
        for s in range(count):
            span = slice(int(starts[s]), int(starts[s + 1]))
            if storm_mass[s] > 0.0:
                local = np.cumsum(proposal[span])
                within[span] = local / local[-1]
            else:
                within[span] = 0.0
        self._kernels = kernels
        self._starts = _read_only(starts)
        self._storm_cumulative = _read_only(storm_cumulative)
        self._within = _read_only(within)

    def _require(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return the prepared tables, raising before ``prepare``."""
        if self._kernels is None or self._starts is None or self._storm_cumulative is None or self._within is None:
            raise RuntimeError("Call prepare() before sampling.")
        return self._starts, self._storm_cumulative, self._within

    @staticmethod
    def _stratum(stratum_index: int) -> None:
        """Raise unless the stratum is the design's one stratum."""
        if int(stratum_index) != 0:
            raise ValueError(f"The site-mixture design has one stratum; got stratum {stratum_index!r}.")

    # -- sampling ------------------------------------------------------------------------------------------------------

    def sample_storm(self, stratum_index: int, uniform: float,
                     state: TranspositionRealizationState | None = None) -> int:
        """Sample a storm from the proposal's storm marginal (the first cumulative entry above the uniform).

        Parameters
        ----------
        stratum_index : int
            The stratum, 0.
        uniform : float
            The uniform draw in ``[0, 1)``.
        state : TranspositionRealizationState, optional
            Not supported (must be None).

        Returns
        -------
        int
            The catalog storm index.

        Raises
        ------
        RuntimeError
            Before ``prepare``.
        ValueError
            If the stratum is not 0, the uniform lies outside ``[0, 1)`` or a state is given.
        """
        _, storm_cumulative, _ = self._require()
        self._stratum(stratum_index)
        if state is not None:
            raise ValueError(_NO_KNOWLEDGE_UNCERTAINTY)
        u = float(uniform)
        if not (0.0 <= u < 1.0):
            raise ValueError(f"The storm uniform must lie in [0, 1); got {uniform!r}.")
        index = int(np.searchsorted(storm_cumulative, u, side="right"))
        return min(index, storm_cumulative.size - 1)

    def sample_placement(self, stratum_index: int, storm_index: int, uniform: float) -> int:
        """Sample a placement of a storm from the proposal conditional on the storm.

        Parameters
        ----------
        stratum_index : int
            The stratum, 0.
        storm_index : int
            The catalog storm index.
        uniform : float
            The uniform draw in ``[0, 1)``.

        Returns
        -------
        int
            The placement (a flat grid index of the storm's composed set).

        Raises
        ------
        RuntimeError
            Before ``prepare``.
        ValueError
            If the stratum is not 0, the storm is outside the catalog or has no proposal mass, or the uniform lies
            outside ``[0, 1)``.
        """
        starts, _, within = self._require()
        self._stratum(stratum_index)
        s = int(storm_index)
        if not 0 <= s < starts.size - 1:
            raise ValueError(f"Storm {storm_index!r} is outside the catalog.")
        lo, hi = int(starts[s]), int(starts[s + 1])
        if hi == lo or within[hi - 1] <= 0.0:
            raise ValueError(f"Storm {storm_index!r} has no proposal mass.")
        u = float(uniform)
        if not (0.0 <= u < 1.0):
            raise ValueError(f"The placement uniform must lie in [0, 1); got {uniform!r}.")
        index = lo + int(np.searchsorted(within[lo:hi], u, side="right"))
        return int(self._table.placement_indices[min(index, hi - 1)])

    def _pair(self, storm_index: int, placement_index: int) -> int:
        """Return the table row of a storm's placement, raising if it is not one of the storm's pairs."""
        starts, _, _ = self._require()
        s = int(storm_index)
        if not 0 <= s < starts.size - 1:
            raise ValueError(f"Storm {storm_index!r} is outside the catalog.")
        lo, hi = int(starts[s]), int(starts[s + 1])
        placements = self._table.placement_indices[lo:hi]
        k = int(np.searchsorted(placements, int(placement_index)))
        if k >= placements.size or int(placements[k]) != int(placement_index):
            raise ValueError(f"Placement {placement_index!r} is not a valid placement of storm {storm_index!r}.")
        return lo + k

    def compute_raw_weight(self, storm_index: int, placement_index: int, multiplier: float) -> float:
        """Return the event's importance ratio ``p_j / q_j``.

        Parameters
        ----------
        storm_index : int
            The storm.
        placement_index : int
            The placement.
        multiplier : float
            The multiplier, exactly 1 (the design samples none).

        Returns
        -------
        float
            ``1 / h_j`` of the pair.

        Raises
        ------
        ValueError
            If the multiplier is not 1 or the pair is not a table pair.
        """
        if float(multiplier) != 1.0:
            raise ValueError("The site-mixture design samples no multiplier; the multiplier must be 1.")
        return float(1.0 / self._mixture.ratio[self._pair(storm_index, placement_index)])

    # -- knowledge uncertainty -----------------------------------------------------------------------------------------

    def create_realization_state(self) -> TranspositionRealizationState:
        """Not supported: the mixture is built over one catalog's pairs.

        Returns
        -------
        TranspositionRealizationState
            Never returned.

        Raises
        ------
        ValueError
            Always.
        """
        raise ValueError(_NO_KNOWLEDGE_UNCERTAINTY)

    def fill_realization_state(self, state: TranspositionRealizationState, multiplicities: Any) -> None:
        """Not supported (see ``create_realization_state``).

        Parameters
        ----------
        state : TranspositionRealizationState
            Unread.
        multiplicities : Any
            Unread.

        Raises
        ------
        ValueError
            Always.
        """
        raise ValueError(_NO_KNOWLEDGE_UNCERTAINTY)

    def stratum_masses_of(self, state: TranspositionRealizationState) -> np.ndarray:
        """Not supported (see ``create_realization_state``).

        Parameters
        ----------
        state : TranspositionRealizationState
            Unread.

        Returns
        -------
        numpy.ndarray
            Never returned.

        Raises
        ------
        ValueError
            Always.
        """
        raise ValueError(_NO_KNOWLEDGE_UNCERTAINTY)

    # -- configuration -------------------------------------------------------------------------------------------------

    def validate(self) -> tuple[bool, list[str]]:
        """Return the design's validity: always valid once constructed (the constructor checks the binding).

        Returns
        -------
        tuple
            ``(True, [])``.
        """
        return True, []

    def to_dict(self) -> dict[str, Any]:
        """Return the design's configuration: its type, the mixture's parameters and identity, and the table binding.

        Returns
        -------
        dict
            ``type`` (``SiteMixtureDesign``), ``mixture`` (``SiteMixture.to_dict``), ``depth_table_binding`` and
            ``depth_table_metrics`` (the table's context and metric fingerprints).
        """
        return {"type": "SiteMixtureDesign", "mixture": self._mixture.to_dict(),
                "depth_table_binding": str(self._table.context_fingerprint),
                "depth_table_metrics": str(self._table.metric_fingerprint)}

    @classmethod
    def from_dict(cls, document: Mapping[str, Any], depth_table: TranspositionDepthTable,
                  axes: Mapping[str, Any]) -> SiteMixtureDesign:
        """Restore a design from its recorded document (``to_dict``) over the depth table it was built on.

        Parameters
        ----------
        document : collections.abc.Mapping
            A ``to_dict`` document: ``type`` ``SiteMixtureDesign``, ``mixture`` (``SiteMixture.to_dict``),
            ``depth_table_binding`` and ``depth_table_metrics``.
        depth_table : stochastics.transposition.depth_table.TranspositionDepthTable
            The pair table, whose context and metric fingerprints must be the recorded ones.
        axes : collections.abc.Mapping
            Axis name to the pairs' severity values, in table order, naming exactly the mixture's axes.

        Returns
        -------
        SiteMixtureDesign
            An unprepared design equal to the recorded one: its mixture is rebuilt over
            ``depth_table.nominal_probabilities`` and must reproduce the recorded fingerprint
            (``SiteMixture.from_dict``).

        Raises
        ------
        TypeError
            If ``depth_table`` is not a ``TranspositionDepthTable``.
        ValueError
            If the document is not a site-mixture design document, was built on another table, or its mixture does
            not rebuild to the recorded one.
        """
        if not isinstance(depth_table, TranspositionDepthTable):
            raise TypeError(f"depth_table must be a TranspositionDepthTable; got {type(depth_table).__name__}.")
        if not isinstance(document, Mapping) or document.get("type") != "SiteMixtureDesign":
            found = document.get("type") if isinstance(document, Mapping) else type(document).__name__
            raise ValueError(f"The document's type is {found!r}, not 'SiteMixtureDesign'.")
        for key, value in (("depth_table_binding", depth_table.context_fingerprint),
                           ("depth_table_metrics", depth_table.metric_fingerprint)):
            if document.get(key) != str(value):
                raise ValueError(f"The design was built on another depth table: its {key} is "
                                 f"{str(document.get(key))[:12]}, the table's {str(value)[:12]}.")
        mixture = SiteMixture.from_dict(document.get("mixture"), depth_table.nominal_probabilities, axes)
        return cls(mixture, depth_table)

    def clone(self) -> SiteMixtureDesign:
        """Return an unprepared copy sharing the immutable mixture and table.

        Returns
        -------
        SiteMixtureDesign
            The copy.
        """
        return SiteMixtureDesign(self._mixture, self._table)

    def __repr__(self) -> str:
        """Return the design's short description."""
        return (f"SiteMixtureDesign(axes={len(self._mixture.axes)}, defensive={self._mixture.defensive!r}, "
                f"pairs={self._table.pair_count}, prepared={self.is_prepared})")
