"""The post-processor's event table: one row per event, one value column per recording target.

``EventTable.from_recipe`` joins a recipe with the responses a model routed from it (through
``stochastics.responses.join``, on the positional ``event_index``) and keeps every column the measures read:
the per-cell channel through which the survival kernel takes the event, the weights and log weights, the
strata and their masses, the synthetic years, the catalog-year blocks and the storm identity. The channel of a
cell is the single source of truth for the two skip channels:

=================  ======================  =====================  ========================================
Recipe ``status``  Response ``status``     ``channel``            Survival kernel call
=================  ======================  =====================  ========================================
0                  0, value finite         ``CHANNEL_ROUTED``     ``add(value, weight, stratum)``
0                  2, NaN, or absent       ``CHANNEL_MISSING``    ``add(NaN, weight, stratum)``
1                  1 or absent             ``CHANNEL_SKIPPED_MASS``  ``add_non_exceeding_mass(weight)``
2                  1 or absent             ``CHANNEL_SKIPPED_DRAW``  ``add_non_exceeding_event(weight, stratum)``
3                  1 or absent             ``CHANNEL_NONE``       none (zero mass)
=================  ======================  =====================  ========================================

Rows stay in ascending ``event_index``: within a realization that is the order in which events are added to the
assembler, and the survival kernel's tie handling is defined in that order.

``EventTable.from_event_log`` reads the event log a stochastic run exports, without a recipe: rainfall- and
volume-frequency runs add skipped events as non-exceeding mass, storm-transposition runs as non-exceeding
draws. ``YearTable`` lists every synthetic year of an annual structure, empty years included, and
``CatalogYears`` the complete observed-year universe of a storm catalog (zero-storm years included, gap years
excluded), which the year-block bootstrap and the jackknife resample.
"""

from __future__ import annotations

import math
import warnings
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from stochastics.recipe.model import Recipe
from stochastics.responses.join import (
    CHANNEL_MISSING,
    CHANNEL_NONE,
    CHANNEL_ROUTED,
    CHANNEL_SKIPPED_DRAW,
    CHANNEL_SKIPPED_MASS,
    EventTableInputs,
    join,
)
from stochastics.responses.model import RoutedResponses

__all__ = [
    "CHANNEL_MISSING",
    "CHANNEL_NONE",
    "CHANNEL_ROUTED",
    "CHANNEL_SKIPPED_DRAW",
    "CHANNEL_SKIPPED_MASS",
    "MODES",
    "CatalogYears",
    "EventTable",
    "YearTable",
]

MODES = ("PointEstimate", "Predictive", "FullUncertainty")
"""The simulation modes an event table may carry."""

_CHANNELS = (CHANNEL_ROUTED, CHANNEL_MISSING, CHANNEL_SKIPPED_MASS, CHANNEL_SKIPPED_DRAW, CHANNEL_NONE)


def _int_column(values: object, n: int, name: str, fill: int, dtype: type = np.int32) -> np.ndarray:
    """Return an integer column of length ``n`` (filled when None), or raise naming it."""
    if values is None:
        return np.full(n, fill, dtype=dtype)
    array = np.asarray(values)
    if array.ndim != 1 or len(array) != n:
        raise ValueError(f"{name} must be one-dimensional with {n} entries; got shape {array.shape}.")
    if array.size and array.dtype.kind not in "iu":
        raise TypeError(f"{name} must hold integers; got dtype {array.dtype}.")
    bounds = np.iinfo(dtype)
    if array.size and (int(array.min()) < bounds.min or int(array.max()) > bounds.max):
        raise ValueError(f"{name} must fit in {np.dtype(dtype)}.")
    return array.astype(dtype, copy=True)


def _float_column(values: object, n: int, name: str, fill: float) -> np.ndarray:
    """Return a float64 column of length ``n`` (filled when None), or raise naming it."""
    if values is None:
        return np.full(n, fill, dtype=np.float64)
    array = np.asarray(values, dtype=np.float64)
    if array.ndim != 1 or len(array) != n:
        raise ValueError(f"{name} must be one-dimensional with {n} entries; got shape {array.shape}.")
    return array.copy()


@dataclass(frozen=True, eq=False)
class EventTable:
    """The joined event table the measures assemble from.

    Build it with ``from_recipe``, ``from_inputs``, ``from_arrays`` or ``from_event_log``; the constructor
    checks the shapes and domains.

    Parameters
    ----------
    targets : tuple of str
        The target ids, one per column of ``values``.
    event_index : numpy.ndarray
        The int64 global event indices, strictly ascending (also the tie-break key).
    realization_id : numpy.ndarray
        The int32 realization of each row, non-decreasing (realizations are contiguous).
    stratum_id : numpy.ndarray
        The int32 stratum of each row, -1 outside every stratum.
    weight : numpy.ndarray
        The float64 event weights (finite, non-negative).
    log_weight : numpy.ndarray
        The float64 log importance ratios (0 for fixed-quota scopes).
    year_id : numpy.ndarray
        The int32 synthetic years (-1 when none).
    block_id : numpy.ndarray
        The int32 catalog-year blocks (-1 when none).
    channel : numpy.ndarray
        The int8 channel of each cell, shape ``(events, targets)``.
    values : numpy.ndarray
        The float64 value of each routed cell, shape ``(events, targets)``; NaN elsewhere.
    storm_id : numpy.ndarray
        The int32 catalog storm indices (-1 for designs without storms).
    placement_id : numpy.ndarray
        The int32 flat placements (-1 for designs without storms).
    multiplier : numpy.ndarray
        The float64 multipliers (NaN for designs without storms).
    stratum_mass : numpy.ndarray
        The float64 mass of each row's (realization, stratum); NaN when unknown.
    design : str
        The sampling design (a recipe design name, or a free label for tables built from arrays).
    mode : str
        One of ``MODES``.
    weight_scope : str
        The recipe weight scope, which selects the measure.
    normalization : str
        The recipe weight normalization.
    recipe_fingerprint : str
        The recipe's fingerprint; empty for tables built without a recipe.
    lambda_basin : float
        The run's annualizing basin rate (NaN when the design has none).
    realization_lambda : numpy.ndarray
        The float64 annualizing rate of each realization in ascending realization order (NaN when the
        run-level rate applies).
    synthetic_years : int or None
        The synthetic years of annual structures.
    event_lambda : numpy.ndarray or None
        The float64 annualizing rate drawn for each event (a ``Predictive`` recipe's event-cadence
        ``lambda_basin``); None when the rate is not event-scoped.
    ku_group : numpy.ndarray or None
        The int32 knowledge-uncertainty group of each event (a ``Predictive`` recipe's ``ku_group``): events of
        one group share one knowledge draw; None when the recipe carries none.
    raw_weight : numpy.ndarray or None
        The float64 relative weights read by the ordinary water-year cell measure. None when absent or
        when the recipe carries only a conditional ratio for a self-normalized magnitude proposal.
    cell_pseudo_years : int or None
        The pseudo-years of each water-year cell of a recipe laid by ``stochastics.recipe.cells.lay_cells`` (its
        ``water_year_cells`` block), which the water-year cell measure must read; None for a recipe laid over no
        cells.
    cell_water_years : tuple of int or None
        The record water year of each cell of a cell-laid recipe, in cell order (the layout's ``water_years``): the
        block a water-year cell bootstrap or jackknife resamples. None for a recipe laid over no cells.
    parent_weight : numpy.ndarray or None
        Normalized parent magnitude shares before tilting the pattern distribution, when needed.

    Raises
    ------
    ValueError
        If a column has the wrong shape, the event indices are not strictly ascending, realizations are not
        contiguous, a channel code is unknown, a weight is negative or not finite, a rate (``lambda_basin``,
        ``realization_lambda``, ``event_lambda``) is infinite, or the mode is unknown.
    """

    targets: tuple[str, ...]
    event_index: np.ndarray
    realization_id: np.ndarray
    stratum_id: np.ndarray
    weight: np.ndarray
    log_weight: np.ndarray
    year_id: np.ndarray
    block_id: np.ndarray
    channel: np.ndarray
    values: np.ndarray
    storm_id: np.ndarray
    placement_id: np.ndarray
    multiplier: np.ndarray
    stratum_mass: np.ndarray
    design: str = ""
    mode: str = "PointEstimate"
    weight_scope: str = "fixed-quota-event"
    normalization: str = "self-normalized-within-stratum"
    recipe_fingerprint: str = ""
    lambda_basin: float = math.nan
    realization_lambda: np.ndarray | None = None
    synthetic_years: int | None = None
    event_lambda: np.ndarray | None = None
    ku_group: np.ndarray | None = None
    raw_weight: np.ndarray | None = None
    cell_pseudo_years: int | None = None
    cell_water_years: tuple[int, ...] | None = None
    parent_weight: np.ndarray | None = None

    def __post_init__(self) -> None:
        """Check the shapes and domains."""
        n = len(self.event_index)
        k = len(self.targets)
        if self.mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}; got {self.mode!r}.")
        if len(set(self.targets)) != k:
            raise ValueError("The target ids must be distinct.")
        for name in ("realization_id", "stratum_id", "weight", "log_weight", "year_id", "block_id", "storm_id",
                     "placement_id", "multiplier", "stratum_mass"):
            if np.shape(getattr(self, name)) != (n,):
                raise ValueError(f"{name} must hold one entry per event ({n}); got shape "
                                 f"{np.shape(getattr(self, name))}.")
        for name in ("channel", "values"):
            if np.shape(getattr(self, name)) != (n, k):
                raise ValueError(f"{name} must have shape ({n}, {k}); got {np.shape(getattr(self, name))}.")
        if np.any(np.isnan(self.log_weight) | np.isposinf(self.log_weight)):
            raise ValueError("log_weight must be finite or -inf for a draw of zero likelihood.")
        if n > 1 and not bool(np.all(self.event_index[1:] > self.event_index[:-1])):
            raise ValueError("event_index must be strictly ascending.")
        if n > 1 and not bool(np.all(self.realization_id[1:] >= self.realization_id[:-1])):
            raise ValueError("The rows of each realization must be contiguous (realization_id non-decreasing).")
        if self.channel.dtype.kind not in "iuf" or not np.all(np.isin(self.channel, _CHANNELS)):
            raise ValueError(f"channel codes must be among {_CHANNELS}.")
        if not bool(np.all(np.isfinite(self.weight) & (self.weight >= 0.0))):
            raise ValueError("Event weights must be finite and non-negative.")
        if bool(np.any(np.isinf(self.values))):
            raise ValueError("Values must be finite or NaN.")
        if self.realization_lambda is not None and np.shape(self.realization_lambda) != (len(self.realizations),):
            raise ValueError("realization_lambda must hold one rate per realization.")
        if self.event_lambda is not None and np.shape(self.event_lambda) != (n,):
            raise ValueError("event_lambda must hold one rate per event.")
        # NaN is "no rate"; an infinite rate would be read as none, so it is refused here.
        for name in ("lambda_basin", "realization_lambda", "event_lambda"):
            rate = getattr(self, name)
            if rate is not None and bool(np.any(np.isinf(rate))):
                raise ValueError(f"{name} must be finite, or NaN where the table carries no rate; got an infinite "
                                 "rate.")
        if self.parent_weight is not None:
            if np.shape(self.parent_weight) != (n,) or not np.all(np.isfinite(self.parent_weight)
                                                               & (self.parent_weight > 0.)):
                raise ValueError("parent_weight must hold one positive finite share per event.")
            self.parent_weight.flags.writeable = False
        if self.raw_weight is not None and (
                np.shape(self.raw_weight) != (n,)
                or not bool(np.all(np.isfinite(self.raw_weight) & (self.raw_weight >= 0.0)))):
            raise ValueError("raw_weight must hold one finite non-negative weight per event.")
        if self.ku_group is not None:
            if np.shape(self.ku_group) != (n,):
                raise ValueError("ku_group must hold one group per event.")
            if not bool(np.all(np.asarray(self.ku_group) >= 0)):
                raise ValueError("ku_group values must be non-negative.")
        for array in (self.event_index, self.realization_id, self.stratum_id, self.weight, self.log_weight,
                      self.year_id, self.block_id, self.channel, self.values, self.storm_id, self.placement_id,
                      self.multiplier, self.stratum_mass):
            array.flags.writeable = False
        if self.raw_weight is not None:
            self.raw_weight.flags.writeable = False

    # -- construction ----------------------------------------------------------------------------------

    @classmethod
    def from_recipe(cls, recipe: Recipe, responses: RoutedResponses, *, targets: Sequence[str] | None = None,
                    require_complete: bool = False) -> EventTable:
        """Join a recipe with its routed responses.

        Parameters
        ----------
        recipe : stochastics.recipe.Recipe
            A materialized recipe.
        responses : stochastics.responses.RoutedResponses
            The responses a model routed from the recipe.
        targets : collections.abc.Sequence of str, optional
            The targets to lay out, in order; defaults to the responses' targets in order of first appearance.
        require_complete : bool, default False
            Refuse a routed event without a response for a target instead of treating the cell as missing.

        Returns
        -------
        EventTable
            The table, carrying the manifest's design, mode, weight scope, normalization, annualizing rate and
            synthetic years and the realizations' rates; a ``fixed-quota-annual`` recipe carries no rate (its weights
            integrate the annual curve directly).

        Raises
        ------
        stochastics.responses.ResponsesValidationError
            If the join refuses the pair (another recipe's fingerprint, an unknown event, a realization
            mismatch, an unknown target, a status conflict, or a missing response under ``require_complete``).
        """
        inputs = join(recipe, responses, targets=targets, require_complete=require_complete)
        m = recipe.manifest
        # Annual fixed-quota rows integrate the annual curve directly: no Poisson link applies to them.
        annual_rows = m.weight_scope == "fixed-quota-annual"
        layout = (m.configuration or {}).get("water_year_cells")
        lam = math.nan
        if m.annualization is not None and not annual_rows:
            if m.annualization.get("lambda_basin") is not None:
                lam = float(m.annualization["lambda_basin"])
            elif layout and m.weight_scope in ("iid-event", "fixed-quota-event"):
                # Parent-event products store their operative event rate under arrival_rate.
                lam = float(m.annualization.get("arrival_rate", math.nan))
        if inputs.weight_scope == "nominal-year" and m.weight_scope == "fixed-quota-event":
            config = m.configuration or {}
            years = config.get("poisson_years") or config["arrival_model"]
            lam = float(years["arrival_rate"])
        rates = np.asarray(recipe.realizations["lambda_basin"], dtype=np.float64)
        realization_lambda = rates.copy() if (m.mode == "FullUncertainty" and not annual_rows
                                              and bool(np.any(np.isfinite(rates)))) else None
        events = recipe.events()
        event_lambda = None
        if m.mode == "Predictive" and "lambda_basin" in events.names:
            event_lambda = np.asarray(events["lambda_basin"], dtype=np.float64)
        ku_group = None
        if m.mode == "Predictive" and "ku_group" in events.names:
            ku_group = np.asarray(events["ku_group"], dtype=np.int32)
        return cls.from_inputs(inputs, lambda_basin=lam, realization_lambda=realization_lambda,
                               synthetic_years=m.counts.synthetic_years, event_lambda=event_lambda,
                               ku_group=ku_group,
                               cell_pseudo_years=int(layout["pseudo_years"]) if layout else None,
                               cell_water_years=tuple(int(y) for y in layout["water_years"]) if layout else None)

    @classmethod
    def from_inputs(cls, inputs: EventTableInputs, *, lambda_basin: float = math.nan,
                    realization_lambda: np.ndarray | None = None,
                    synthetic_years: int | None = None, event_lambda: np.ndarray | None = None,
                    ku_group: np.ndarray | None = None, cell_pseudo_years: int | None = None,
                    cell_water_years: Sequence[int] | None = None) -> EventTable:
        """Wrap the joined inputs of ``stochastics.responses.join``.

        Parameters
        ----------
        inputs : stochastics.responses.EventTableInputs
            The joined inputs.
        lambda_basin : float, optional
            The run's annualizing rate.
        realization_lambda : numpy.ndarray, optional
            One annualizing rate per realization.
        synthetic_years : int, optional
            The synthetic years of annual structures.
        event_lambda : numpy.ndarray, optional
            One annualizing rate per event (``Predictive`` recipes).
        ku_group : numpy.ndarray, optional
            One knowledge-uncertainty group per event (``Predictive`` recipes).
        cell_pseudo_years : int, optional
            The pseudo-years of each water-year cell of a cell-laid recipe.
        cell_water_years : collections.abc.Sequence of int, optional
            The record water year of each cell of a cell-laid recipe.

        Returns
        -------
        EventTable
            The table.
        """
        return cls(targets=tuple(inputs.targets), event_index=np.asarray(inputs.event_index, dtype=np.int64).copy(),
                   realization_id=np.asarray(inputs.realization_id, dtype=np.int32).copy(),
                   stratum_id=np.asarray(inputs.stratum_id, dtype=np.int32).copy(),
                   weight=np.asarray(inputs.weight, dtype=np.float64).copy(),
                   log_weight=np.asarray(inputs.log_weight, dtype=np.float64).copy(),
                   year_id=np.asarray(inputs.year_id, dtype=np.int32).copy(),
                   block_id=np.asarray(inputs.block_id, dtype=np.int32).copy(),
                   channel=np.asarray(inputs.channel, dtype=np.int8).copy(),
                   values=np.asarray(inputs.values, dtype=np.float64).copy(),
                   storm_id=np.asarray(inputs.storm_id, dtype=np.int32).copy(),
                   placement_id=np.asarray(inputs.placement_id, dtype=np.int32).copy(),
                   multiplier=np.asarray(inputs.multiplier, dtype=np.float64).copy(),
                   stratum_mass=np.asarray(inputs.stratum_mass, dtype=np.float64).copy(),
                   design=inputs.design, mode=inputs.mode, weight_scope=inputs.weight_scope,
                   normalization=inputs.normalization, recipe_fingerprint=inputs.recipe_fingerprint,
                   lambda_basin=float(lambda_basin),
                   realization_lambda=None if realization_lambda is None
                   else np.asarray(realization_lambda, dtype=np.float64).copy(),
                   synthetic_years=synthetic_years,
                   event_lambda=None if event_lambda is None else np.asarray(event_lambda, dtype=np.float64).copy(),
                   ku_group=None if ku_group is None else np.asarray(ku_group, dtype=np.int32).copy(),
                   parent_weight=None if inputs.parent_weight is None else inputs.parent_weight.copy(),
                   raw_weight=None if inputs.raw_weight is None
                   else np.asarray(inputs.raw_weight, dtype=np.float64).copy(),
                   cell_pseudo_years=cell_pseudo_years,
                   cell_water_years=None if cell_water_years is None else tuple(int(y) for y in cell_water_years))

    @classmethod
    def from_arrays(cls, values: Any, weight: Any, *, targets: Sequence[str] | None = None,
                    channel: Any = None, stratum_id: Any = None, realization_id: Any = None,
                    event_index: Any = None, log_weight: Any = None, year_id: Any = None, block_id: Any = None,
                    storm_id: Any = None, placement_id: Any = None, multiplier: Any = None,
                    stratum_mass: Any = None, design: str = "", mode: str = "PointEstimate",
                    weight_scope: str = "fixed-quota-event", normalization: str = "self-normalized-within-stratum",
                    lambda_basin: float = math.nan, realization_lambda: Any = None,
                    synthetic_years: int | None = None, event_lambda: Any = None,
                    ku_group: Any = None, raw_weight: Any = None, cell_pseudo_years: int | None = None,
                    cell_water_years: Sequence[int] | None = None) -> EventTable:
        """Build a table from plain arrays (adapters for models that write no recipe, and tests).

        Parameters
        ----------
        values : array_like
            The values, shape ``(events,)`` for one target or ``(events, targets)``; NaN marks a missing value.
        weight : array_like
            The event weights.
        targets : collections.abc.Sequence of str, optional
            The target ids; defaults to ``"target0"``, ``"target1"``, ...
        channel : array_like, optional
            The channel of each cell (or of each event, broadcast across targets); by default routed where the
            value is finite and missing where it is NaN.
        stratum_id, realization_id, event_index, log_weight, year_id, block_id, storm_id, placement_id : array_like, optional
            The per-event columns; defaults: stratum 0, realization 0, ``event_index`` 0..n-1, log weight 0,
            year and block -1, storm and placement -1. Annual and IID reads sum log likelihood ratios per
            year. Supply them explicitly for unequal row weights, including explicit zeros for nominal sampling.
            The contribution column ``weight`` is never interpreted as an annual likelihood ratio.
        multiplier, stratum_mass : array_like, optional
            Per-event floats; default NaN.
        design, mode, weight_scope, normalization : str, optional
            The run's identity.
        lambda_basin : float, optional
            The annualizing rate.
        realization_lambda : array_like, optional
            One annualizing rate per realization.
        synthetic_years : int, optional
            The synthetic years.
        event_lambda : array_like, optional
            One annualizing rate per event.
        ku_group : array_like, optional
            One knowledge-uncertainty group per event.
        raw_weight : array_like, optional
            One relative weight per event (exact likelihood ratios for the ordinary water-year cell measure).
        cell_pseudo_years : int, optional
            The pseudo-years of each water-year cell (a cell-laid table).
        cell_water_years : collections.abc.Sequence of int, optional
            The record water year of each cell (a cell-laid table).

        Returns
        -------
        EventTable
            The table; NaN values in routed cells become missing cells, and values outside routed cells
            become NaN.

        Raises
        ------
        TypeError
            If an integer column (strata, realizations, years, blocks, storms, placements) holds non-integers.
        ValueError
            If the shapes disagree or a column is outside its domain.

        Warns
        -----
        UserWarning
            If an annual or IID scope is given unequal weights and no ``log_weight``: those reads take every event's
            likelihood ratio as one.
        """
        array = np.asarray(values, dtype=np.float64)
        if array.ndim == 1:
            array = array[:, None]
        if array.ndim != 2:
            raise ValueError(f"values must have one or two dimensions; got shape {array.shape}.")
        n, k = array.shape
        names = tuple(targets) if targets is not None else tuple(f"target{j}" for j in range(k))
        if len(names) != k:
            raise ValueError(f"{len(names)} target ids were given for {k} value columns.")
        w = _float_column(weight, n, "weight", 0.0)
        if log_weight is None and weight_scope in ("annual-maximum", "nominal-year", "iid-event") and n \
                and np.any(w != w[0]):
            warnings.warn("The weights are unequal and no log_weight was given: annual and IID reads take every "
                          "event's likelihood ratio as one. Supply log_weight (zeros for nominal draws).",
                          UserWarning, stacklevel=2)
        if channel is None:
            cells = np.where(np.isnan(array), CHANNEL_MISSING, CHANNEL_ROUTED).astype(np.int8)
        else:
            cells = np.asarray(channel)
            if cells.ndim == 1:
                cells = np.repeat(cells[:, None], k, axis=1)
            if cells.shape != (n, k):
                raise ValueError(f"channel must have shape ({n},) or ({n}, {k}); got {cells.shape}.")
            if cells.dtype.kind not in "iuf" or not np.all(np.isin(cells, _CHANNELS)):
                raise ValueError(f"channel codes must be among {_CHANNELS}.")
            cells = cells.astype(np.int8, copy=True)
            cells[(cells == CHANNEL_ROUTED) & np.isnan(array)] = CHANNEL_MISSING
        array = np.where(cells == CHANNEL_ROUTED, array, np.nan)
        realizations = _int_column(realization_id, n, "realization_id", 0)
        rate = None if realization_lambda is None else np.asarray(realization_lambda, dtype=np.float64)
        return cls(targets=names,
                   event_index=_int_column(event_index, n, "event_index", 0, np.int64) if event_index is not None
                   else np.arange(n, dtype=np.int64),
                   realization_id=realizations, stratum_id=_int_column(stratum_id, n, "stratum_id", 0),
                   weight=w, log_weight=_float_column(log_weight, n, "log_weight", 0.0),
                   year_id=_int_column(year_id, n, "year_id", -1), block_id=_int_column(block_id, n, "block_id", -1),
                   channel=cells, values=array, storm_id=_int_column(storm_id, n, "storm_id", -1),
                   placement_id=_int_column(placement_id, n, "placement_id", -1),
                   multiplier=_float_column(multiplier, n, "multiplier", math.nan),
                   stratum_mass=_float_column(stratum_mass, n, "stratum_mass", math.nan),
                   design=design, mode=mode, weight_scope=weight_scope, normalization=normalization,
                   lambda_basin=float(lambda_basin), realization_lambda=rate, synthetic_years=synthetic_years,
                   event_lambda=None if event_lambda is None else _float_column(event_lambda, n, "event_lambda",
                                                                                math.nan),
                   ku_group=None if ku_group is None else _int_column(ku_group, n, "ku_group", 0),
                   raw_weight=None if raw_weight is None else _float_column(raw_weight, n, "raw_weight", math.nan),
                   cell_pseudo_years=cell_pseudo_years,
                   cell_water_years=None if cell_water_years is None else tuple(int(y) for y in cell_water_years))

    @classmethod
    def from_event_log(cls, log: Mapping[str, Any], *, skip_channel: str, mode: str = "PointEstimate",
                       design: str = "", lambda_basin: float = math.nan,
                       realization_lambda: Any = None) -> EventTable:
        """Read the event log a stochastic run exports.

        Parameters
        ----------
        log : collections.abc.Mapping
            The exported log: ``realization_indices``, ``event_indices``, ``bin_indices``, ``weights``,
            ``skipped``, ``failed``, ``target_element_names``, ``target_output_types``, ``outcomes``, and for
            storm-transposition runs ``storm_indices``, ``placement_indices`` and ``multipliers``.
        skip_channel : {"mass", "draw"}
            How the run added skipped events: ``"mass"`` for rainfall- and volume-frequency runs (non-exceeding
            mass outside every bin), ``"draw"`` for storm-transposition runs (non-exceeding draws that
            keep their bin; a zero-weight skipped row, an empty bootstrap band, carries no mass).
        mode : str, default 'PointEstimate'
            The run's mode.
        design : str, optional
            A label for the run's design.
        lambda_basin : float, optional
            The run's annualizing rate (storm transposition).
        realization_lambda : array_like, optional
            One annualizing rate per logged realization.

        Returns
        -------
        EventTable
            The table, rows at ``event_index = realization * E + event``; targets are
            ``<element name>/<output type>``.

        Raises
        ------
        ValueError
            If ``skip_channel`` is unknown or the log's columns disagree in length.
        """
        if skip_channel not in ("mass", "draw"):
            raise ValueError(f"skip_channel must be 'mass' or 'draw'; got {skip_channel!r}.")
        realizations = np.asarray(log["realization_indices"], dtype=np.int64)
        events = np.asarray(log["event_indices"], dtype=np.int64)
        n = len(realizations)
        per = int(events.max()) + 1 if n else 0
        weights = np.asarray(log["weights"], dtype=np.float64)
        skipped = np.asarray(log["skipped"], dtype=bool)
        failed = np.asarray(log["failed"], dtype=bool)
        names = [f"{e}/{o}" for e, o in zip(log["target_element_names"], log["target_output_types"])]
        outcomes = np.stack([np.asarray(column, dtype=np.float64) for column in log["outcomes"]], axis=1) \
            if names else np.zeros((n, 0))
        if not (len(events) == len(weights) == len(skipped) == len(failed) == n == outcomes.shape[0]):
            raise ValueError("The event log's columns disagree in length.")
        row_channel = np.full(n, CHANNEL_ROUTED, dtype=np.int8)
        if skip_channel == "mass":
            row_channel[skipped] = CHANNEL_SKIPPED_MASS
        else:
            row_channel[skipped & (weights > 0.0)] = CHANNEL_SKIPPED_DRAW
            row_channel[skipped & (weights == 0.0)] = CHANNEL_NONE
        cells = np.repeat(row_channel[:, None], len(names), axis=1)
        cells[failed & ~skipped, :] = CHANNEL_MISSING
        has_storms = "storm_indices" in log
        return cls.from_arrays(
            outcomes, weights, targets=names, channel=cells,
            stratum_id=np.asarray(log["bin_indices"], dtype=np.int32),
            realization_id=realizations.astype(np.int32), event_index=realizations * per + events,
            storm_id=np.asarray(log["storm_indices"], dtype=np.int32) if has_storms else None,
            placement_id=np.asarray(log["placement_indices"], dtype=np.int32) if has_storms else None,
            multiplier=np.asarray(log["multipliers"], dtype=np.float64) if has_storms else None,
            design=design, mode=mode, lambda_basin=lambda_basin, realization_lambda=realization_lambda)

    # -- access ----------------------------------------------------------------------------------------

    @property
    def rows(self) -> int:
        """The number of events."""
        return len(self.event_index)

    @property
    def realizations(self) -> np.ndarray:
        """The distinct realization ids in ascending order."""
        return np.unique(self.realization_id)

    def realization_rows(self, realization: int) -> slice:
        """Return the contiguous rows of one realization.

        Parameters
        ----------
        realization : int
            The realization id.

        Returns
        -------
        slice
            The row slice (empty when the realization holds no rows).
        """
        start = int(np.searchsorted(self.realization_id, realization, side="left"))
        stop = int(np.searchsorted(self.realization_id, realization, side="right"))
        return slice(start, stop)

    def target_column(self, target: str | int) -> int:
        """Return the value column of a target.

        Parameters
        ----------
        target : str or int
            A target id or a column index.

        Returns
        -------
        int
            The column index.

        Raises
        ------
        KeyError
            If the target id is unknown or the index is out of range.
        """
        if isinstance(target, (int, np.integer)) and not isinstance(target, bool):
            if not 0 <= int(target) < len(self.targets):
                raise KeyError(f"Target column {target} is out of range.")
            return int(target)
        try:
            return self.targets.index(str(target))
        except ValueError:
            raise KeyError(f"Unknown target {target!r}; the table holds {list(self.targets)}.") from None

    def realization_rate(self, realization: int) -> float:
        """Return the annualizing rate of one realization (its own rate, else the run's).

        Parameters
        ----------
        realization : int
            The realization id.

        Returns
        -------
        float
            The rate (NaN when the table carries none).
        """
        if self.realization_lambda is not None:
            position = int(np.searchsorted(self.realizations, realization))
            rate = float(self.realization_lambda[position])
            if math.isfinite(rate):
                return rate
        return float(self.lambda_basin)

    def missing_count(self) -> np.ndarray:
        """Return the number of missing cells per target.

        Returns
        -------
        numpy.ndarray
            The int64 counts, one per target.
        """
        return np.count_nonzero(self.channel == CHANNEL_MISSING, axis=0)


def year_maxima(year_id: np.ndarray, values: np.ndarray, active: np.ndarray, years: int) -> np.ndarray:
    """Return the maximum of every synthetic year over its active events (``-inf`` for a year without one).

    Parameters
    ----------
    year_id : numpy.ndarray
        Each event's synthetic year, in ``[0, years)``.
    values : numpy.ndarray
        Each event's value: ``-inf`` for a non-routed event (set by the caller), so that it never raises its
        year's maximum.
    active : numpy.ndarray
        Which events enter their year (every channel but ``CHANNEL_NONE``).
    years : int
        The synthetic years.

    Returns
    -------
    numpy.ndarray
        The year maxima: the largest active value of each year (negative values kept), ``-inf`` for a year
        without a routed event, which exceeds no level (the measures read its level as
        ``min(0, smallest finite maximum)``).
    """
    maxima = np.full(years, -np.inf)
    np.maximum.at(maxima, year_id[active], values[active])
    return maxima


@dataclass(frozen=True, eq=False)
class YearTable:
    """Every synthetic year of an annual structure, empty years included.

    Parameters
    ----------
    years : int
        The number of synthetic years, at least one.

    Raises
    ------
    ValueError
        If ``years`` is not a positive integer.
    """

    years: int

    def __post_init__(self) -> None:
        """Check the count."""
        if not isinstance(self.years, (int, np.integer)) or isinstance(self.years, bool) or int(self.years) < 1:
            raise ValueError(f"years must be a positive integer; got {self.years!r}.")

    @classmethod
    def from_table(cls, table: EventTable) -> YearTable:
        """Read the synthetic years of a table: its declared count, else one past the largest ``year_id``.

        Parameters
        ----------
        table : EventTable
            The table.

        Returns
        -------
        YearTable
            The years.

        Raises
        ------
        ValueError
            If the table declares no years and carries no ``year_id``, or a ``year_id`` reaches past the
            declared count.
        """
        largest = int(table.year_id.max()) if table.rows else -1
        if table.synthetic_years is not None:
            if largest >= table.synthetic_years:
                raise ValueError(f"year_id {largest} reaches past the {table.synthetic_years} declared synthetic "
                                 f"years.")
            return cls(int(table.synthetic_years))
        if largest < 0:
            raise ValueError("The table declares no synthetic years and carries no year_id.")
        return cls(largest + 1)


@dataclass(frozen=True, eq=False)
class CatalogYears:
    """The complete observed-year universe of a storm catalog.

    Parameters
    ----------
    years : numpy.ndarray
        The int64 calendar years declared complete, strictly ascending (zero-storm years included, gap years
        excluded; never inferred from storm dates).
    storm_counts : numpy.ndarray
        The int64 number of catalog storms in each complete year.
    storm_years : numpy.ndarray
        The int64 calendar year of each catalog storm, in catalog order (a storm outside the complete years
        belongs to no block).
    storm_weights : numpy.ndarray, optional
        The nominal mark law of the catalog storms, one finite non-negative weight per storm in catalog order
        (any positive scale; an exposure-weighted catalog's storm weights). None is the uniform law over every
        catalog storm. The Poisson-events replicates normalize their reweighted marks by it.

    Raises
    ------
    ValueError
        If the years are not strictly ascending, a count is negative, the counts do not match the storm
        years, or the storm weights are not one finite non-negative weight per storm with a positive sum.
    """

    years: np.ndarray
    storm_counts: np.ndarray
    storm_years: np.ndarray
    storm_weights: np.ndarray | None = None

    def __post_init__(self) -> None:
        """Check the universe."""
        years = np.asarray(self.years, dtype=np.int64)
        counts = np.asarray(self.storm_counts, dtype=np.int64)
        storms = np.asarray(self.storm_years, dtype=np.int64)
        if years.ndim != 1 or years.size == 0 or (years.size > 1 and not bool(np.all(np.diff(years) > 0))):
            raise ValueError("years must be a non-empty, strictly ascending one-dimensional array.")
        if counts.shape != years.shape or bool(np.any(counts < 0)):
            raise ValueError("storm_counts must hold one non-negative count per year.")
        expected = np.array([np.count_nonzero(storms == y) for y in years], dtype=np.int64)
        if not np.array_equal(expected, counts):
            raise ValueError("storm_counts must equal the number of storms in each complete year.")
        arrays = [years, counts, storms]
        if self.storm_weights is not None:
            weights = np.array(self.storm_weights, dtype=np.float64)
            if (weights.shape != storms.shape or not bool(np.all(np.isfinite(weights) & (weights >= 0.0)))
                    or not float(weights.sum()) > 0.0):
                raise ValueError("storm_weights must hold one finite, non-negative weight per catalog storm, with a "
                                 "positive sum.")
            object.__setattr__(self, "storm_weights", weights)
            arrays.append(weights)
        object.__setattr__(self, "years", years)
        object.__setattr__(self, "storm_counts", counts)
        object.__setattr__(self, "storm_years", storms)
        for array in arrays:
            array.flags.writeable = False

    @classmethod
    def from_storm_years(cls, complete_years: Sequence[int], storm_years: Sequence[int],
                         storm_weights: Sequence[float] | None = None) -> CatalogYears:
        """Build the universe from the declared complete years and each storm's calendar year.

        Parameters
        ----------
        complete_years : collections.abc.Sequence of int
            The calendar years declared complete.
        storm_years : collections.abc.Sequence of int
            The calendar year of each catalog storm.
        storm_weights : collections.abc.Sequence of float, optional
            The nominal mark law of the catalog storms (None: uniform).

        Returns
        -------
        CatalogYears
            The universe.
        """
        years = np.unique(np.asarray(complete_years, dtype=np.int64))
        storms = np.asarray(storm_years, dtype=np.int64)
        counts = np.array([np.count_nonzero(storms == y) for y in years], dtype=np.int64)
        return cls(years, counts, storms, None if storm_weights is None else np.asarray(storm_weights, dtype=np.float64))

    def mark_law_mean(self, multiplicities: np.ndarray) -> float:
        """Return ``E_f[m]``: the nominal mark law's mean of each storm's year multiplicity.

        Parameters
        ----------
        multiplicities : numpy.ndarray
            ``m_y`` per complete year; a storm outside the complete years has multiplicity 0.

        Returns
        -------
        float
            ``sum_s f_s m_(y(s)) / sum_s f_s`` over every catalog storm (uniform ``f`` without storm weights).
        """
        blocks = self.block_of_storm()
        m = np.where(blocks >= 0, np.asarray(multiplicities, dtype=np.float64)[np.maximum(blocks, 0)], 0.0)
        if self.storm_weights is None:
            return float(m.sum()) / m.size if m.size else 0.0
        return float(np.sum(self.storm_weights * m)) / float(self.storm_weights.sum())

    @classmethod
    def from_history(cls, history: Any, catalog: Any) -> CatalogYears:
        """Build the universe from a ``stochastics.catalog.CatalogObservationHistory`` and its catalog.

        Parameters
        ----------
        history : stochastics.catalog.CatalogObservationHistory
            The history; its ``complete_years`` are read.
        catalog : stochastics.catalog.StormCatalog
            The catalog the history is bound to; its storm dates are read, and its storm-selection law
            ``q_j = a_j s_j / sum(a s)`` (``StormCatalog.selection_probabilities``: exposure rates ``a_j`` and
            selection weights ``s_j``) becomes the nominal mark law ``storm_weights``. A catalog of uniform exposure
            without selection weights has the uniform law (``storm_weights`` None).

        Returns
        -------
        CatalogYears
            The universe.

        Raises
        ------
        ValueError
            If the history was declared for another catalog.
        """
        history.require_compatible(catalog)
        # Each storm's year by the history's basis: its calendar year, or the water year it starts in.
        storms = [history.year_of_ticks(storm.storm_date_ticks) for storm in catalog.storms]
        uniform = catalog.has_uniform_exposure and not catalog.has_selection_weights
        weights = None if uniform else np.asarray(catalog.selection_probabilities, dtype=np.float64)
        return cls.from_storm_years(history.complete_years, storms, storm_weights=weights)

    @property
    def count(self) -> int:
        """The number of complete years n."""
        return int(self.years.size)

    def block_of_storm(self) -> np.ndarray:
        """Return each storm's block: the position of its year among the complete years, -1 outside them.

        Returns
        -------
        numpy.ndarray
            The int64 block of each storm.
        """
        position = np.searchsorted(self.years, self.storm_years)
        inside = (position < self.years.size) & (self.years[np.minimum(position, self.years.size - 1)]
                                                 == self.storm_years)
        return np.where(inside, position, -1).astype(np.int64)
