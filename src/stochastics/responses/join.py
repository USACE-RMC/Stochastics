"""Join a recipe with its routed responses on the positional ``event_index``: the post-processor's event inputs.

``join`` checks that the responses were routed from this recipe (equal fingerprints), that every response names
an event of the recipe with its realization, that no (event, target) pair repeats, and that the two statuses
agree; it then lays out one row per recipe event and one column per target, and assigns each cell the
assembler channel it enters through:

=================  ======================  ===============================  ================================
Recipe ``status``  Response ``status``     Channel                          Meaning
=================  ======================  ===============================  ================================
0                  0, value finite         ``CHANNEL_ROUTED``               add the value with its weight
0                  0 with NaN, 2, absent   ``CHANNEL_MISSING``              missing, under the run's policy
1                  1 or absent             ``CHANNEL_SKIPPED_MASS``         non-exceeding mass, no stratum
2                  1 or absent             ``CHANNEL_SKIPPED_DRAW``         non-exceeding draw, stratum kept
3                  1 or absent             ``CHANNEL_NONE``                 zero mass, contributes nothing
=================  ======================  ===============================  ================================

A routed response for a skipped event, or a not-routed response for an event the recipe routes, is a conflict
and refused. Rows stay in ascending ``event_index``, the insertion order the assembler's tie handling depends
on.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from stochastics.recipe._columns import TableError
from stochastics.recipe.cells import WATER_YEAR_CELLS, _require_source_recipe, _self_normalized_magnitude, _stratum_masses
from stochastics.recipe.model import Recipe, RecipeRows
from stochastics.recipe.schema import EventStatus
from stochastics.responses.model import ResponseStatus, RoutedResponses

__all__ = [
    "CHANNEL_MISSING",
    "CHANNEL_NONE",
    "CHANNEL_ROUTED",
    "CHANNEL_SKIPPED_DRAW",
    "CHANNEL_SKIPPED_MASS",
    "RESPONSE_ABSENT",
    "EventTableInputs",
    "join",
]

CHANNEL_ROUTED = 0
"""The cell enters the assembler as a value with its weight and stratum."""
CHANNEL_MISSING = 1
"""The cell is a missing value (a failed or NaN response, or no response), under the run's missing-event policy."""
CHANNEL_SKIPPED_MASS = 2
"""The event's weight is non-exceeding mass outside every stratum (recipe status 1)."""
CHANNEL_SKIPPED_DRAW = 3
"""The event is a non-exceeding sampled draw that keeps its stratum (recipe status 2)."""
CHANNEL_NONE = 4
"""The event carries zero mass and enters no channel (recipe status 3)."""
RESPONSE_ABSENT = -1
"""The ``response_status`` of a cell with no response row."""


@dataclass(frozen=True, eq=False)
class EventTableInputs:
    """The joined event table the post-processor assembles from: one row per recipe event, one column per target.

    Parameters
    ----------
    recipe_fingerprint : str
        The recipe's fingerprint (equal to the responses').
    design : str
        The recipe's design.
    mode : str
        The recipe's mode.
    weight_scope : str
        The recipe's weight scope, which selects the post-processor's measure.
    normalization : str
        The recipe's weight normalization.
    targets : tuple of str
        The target ids, one per column of ``values``.
    event_index : numpy.ndarray
        The int64 global event indices, ascending; also the tie-break key.
    realization_id : numpy.ndarray
        The int32 realization of each row.
    stratum_id : numpy.ndarray
        The int32 stratum of each row, -1 outside every stratum.
    stratum_mass : numpy.ndarray
        The float64 mass of the row's (realization, stratum); NaN for stratum -1 or a recipe without strata.
    weight : numpy.ndarray
        The float64 event weights.
    log_weight : numpy.ndarray
        The float64 log importance ratios.
    year_id : numpy.ndarray
        The int32 synthetic years (-1 when none).
    block_id : numpy.ndarray
        The int32 catalog-year blocks (-1 when none).
    recipe_status : numpy.ndarray
        The int8 recipe status codes.
    response_status : numpy.ndarray
        The int8 response status of each cell, shape ``(events, targets)``; ``RESPONSE_ABSENT`` without a row.
    values : numpy.ndarray
        The float64 value of each routed cell, shape ``(events, targets)``; NaN elsewhere.
    channel : numpy.ndarray
        The int8 assembler channel of each cell, shape ``(events, targets)``.
    storm_id : numpy.ndarray
        The int32 catalog storm indices (-1 for designs without storms).
    placement_id : numpy.ndarray
        The int32 flat placements (-1 for designs without storms).
    multiplier : numpy.ndarray
        The float64 multipliers (NaN for designs without storms).
    strata_realization_id : numpy.ndarray
        The strata table's realizations.
    strata_stratum_id : numpy.ndarray
        The strata table's strata.
    strata_mass : numpy.ndarray
        The strata table's masses.
    strata_events : numpy.ndarray
        The strata table's event counts.
    raw_weight : numpy.ndarray or None
        The recipe's relative weights, or None when absent or when a cell layout has only a conditional
        pattern ratio for a self-normalized magnitude proposal.
    parent_weight : numpy.ndarray or None
        Magnitude shares before a conditional pattern tilt, for linearizing the SST estimator.
    """

    recipe_fingerprint: str
    design: str
    mode: str
    weight_scope: str
    normalization: str
    targets: tuple[str, ...]
    event_index: np.ndarray
    realization_id: np.ndarray
    stratum_id: np.ndarray
    stratum_mass: np.ndarray
    weight: np.ndarray
    log_weight: np.ndarray
    year_id: np.ndarray
    block_id: np.ndarray
    recipe_status: np.ndarray
    response_status: np.ndarray
    values: np.ndarray
    channel: np.ndarray
    storm_id: np.ndarray
    placement_id: np.ndarray
    multiplier: np.ndarray
    strata_realization_id: np.ndarray
    strata_stratum_id: np.ndarray
    strata_mass: np.ndarray
    strata_events: np.ndarray
    raw_weight: np.ndarray | None = None
    parent_weight: np.ndarray | None = None

    @property
    def tiebreak(self) -> np.ndarray:
        """The tie-break key of each row, its ``event_index``."""
        return self.event_index

    def missing_count(self) -> np.ndarray:
        """Return the number of missing cells per target.

        Returns
        -------
        numpy.ndarray
            The int64 counts, one per target.
        """
        return np.count_nonzero(self.channel == CHANNEL_MISSING, axis=0)


def join(recipe: Recipe, responses: RoutedResponses, *, targets: Sequence[str] | None = None,
         require_complete: bool = False) -> EventTableInputs:
    """Join a recipe with the responses a model routed from it.

    Parameters
    ----------
    recipe : Recipe
        A materialized recipe.
    responses : RoutedResponses
        The responses.
    targets : collections.abc.Sequence of str, optional
        The targets to lay out, in order; defaults to the responses' targets in order of first appearance.
    require_complete : bool, default False
        Refuse a routed event without a response row for a target (code ``response-missing``) instead of
        treating the cell as missing.

    Returns
    -------
    EventTableInputs
        The joined table.

    Raises
    ------
    ResponsesValidationError
        If the fingerprints differ (``recipe-mismatch``), a response names an event outside the recipe
        (``event-unknown``) or another realization (``realization-mismatch``), a requested target has no
        responses (``target-unknown``), the statuses conflict (``status-conflict``), or a routed event lacks a
        response under ``require_complete`` (``response-missing``). A repeated (event, target) pair is refused
        when the response table is built (``duplicate-response``). A rows view of a recipe
        (``stochastics.recipe.RecipeRows``, one slice of a cloud-compute plan) is refused (``rows-view``): the
        weights are the whole run's, so the join takes the whole recipe.
    """
    if isinstance(recipe, RecipeRows):
        raise TableError("rows-view", "A rows view holds part of a run; join the responses with the whole recipe "
                                      "(read_recipe of the plan's recipe directory).")
    _require_source_recipe(recipe)
    if responses.metadata.recipe_fingerprint != recipe.fingerprint:
        raise TableError("recipe-mismatch", "The responses were routed from another recipe: their "
                                            "recipe_fingerprint differs from this recipe's.")
    events = recipe.events()
    e = events.columns
    table = responses.table
    r = table.columns
    names = tuple(targets) if targets is not None else table.target_ids
    known = set(table.target_ids)
    unknown = [t for t in names if t not in known]
    if unknown:
        raise TableError("target-unknown", f"No response names target {unknown[0]!r}.")
    index = e["event_index"]
    n, k = len(index), len(names)
    position = np.searchsorted(index, r["event_index"])
    inside = (position < n) & (index[np.minimum(position, n - 1)] == r["event_index"])
    if not inside.all():
        row = int(np.flatnonzero(~inside)[0])
        raise TableError("event-unknown", f"A response names event_index {int(r['event_index'][row])}, which the "
                                          f"recipe does not hold.")
    mismatch = e["realization_id"][position] != r["realization_id"]
    if mismatch.any():
        row = int(np.flatnonzero(mismatch)[0])
        raise TableError("realization-mismatch", f"The response for event_index {int(r['event_index'][row])} names "
                                                 f"realization {int(r['realization_id'][row])}; the recipe says "
                                                 f"{int(e['realization_id'][position[row]])}.")
    column_of = {target: j for j, target in enumerate(names)}
    target_column = np.array([column_of.get(t, -1) for t in r["target_id"].tolist()], dtype=np.int64)
    selected = target_column >= 0
    response_status = np.full((n, k), RESPONSE_ABSENT, dtype=np.int8)
    values = np.full((n, k), np.nan)
    response_status[position[selected], target_column[selected]] = r["status"][selected]
    values[position[selected], target_column[selected]] = r["value"][selected]

    recipe_status = e["status"]
    routed_row = (recipe_status == EventStatus.ROUTE)[:, None]
    conflict = (routed_row & (response_status == ResponseStatus.NOT_ROUTED)) | (
        ~routed_row & ((response_status == ResponseStatus.ROUTED) | (response_status == ResponseStatus.FAILED)))
    if conflict.any():
        row, column = (int(v[0]) for v in np.nonzero(conflict))
        raise TableError("status-conflict", f"Event {int(index[row])} has recipe status {int(recipe_status[row])} "
                                            f"but response status {int(response_status[row, column])} for target "
                                            f"{names[column]!r}.")
    absent = routed_row & (response_status == RESPONSE_ABSENT)
    if require_complete and absent.any():
        row, column = (int(v[0]) for v in np.nonzero(absent))
        raise TableError("response-missing", f"Routed event {int(index[row])} has no response for target "
                                             f"{names[column]!r}.")
    channel = np.empty((n, k), dtype=np.int8)
    by_status = np.array([CHANNEL_MISSING, CHANNEL_SKIPPED_MASS, CHANNEL_SKIPPED_DRAW, CHANNEL_NONE], dtype=np.int8)
    channel[:] = by_status[recipe_status][:, None]
    routed_value = routed_row & (response_status == ResponseStatus.ROUTED) & ~np.isnan(values)
    channel[routed_value] = CHANNEL_ROUTED
    values[~routed_value] = np.nan

    strata = recipe.strata.columns
    mass = np.full(n, np.nan)
    if recipe.strata.rows:
        keys = strata["realization_id"].astype(np.int64) * (2 ** 31) + strata["stratum_id"]
        stratified = e["stratum_id"] >= 0
        event_keys = e["realization_id"].astype(np.int64) * (2 ** 31) + e["stratum_id"]
        where = np.searchsorted(keys, event_keys)
        found = stratified & (where < len(keys)) & (keys[np.minimum(where, len(keys) - 1)] == event_keys)
        mass[found] = _stratum_masses(recipe)[where[found]]

    def optional(name: str, fill: float | int, dtype: type) -> np.ndarray:
        """Return an event column, or a filled array when the design does not carry it."""
        return np.asarray(e[name], dtype=dtype) if name in e else np.full(n, fill, dtype=dtype)

    m = recipe.manifest
    # A uniform single-stratum quota is a valid IID source for lay_years. Preserve
    # the persisted forcing contract and expose the realized years to annual readers.
    scope = m.weight_scope
    config = m.configuration or {}
    if (scope == "fixed-quota-event" and m.counts.synthetic_years and not config.get(WATER_YEAR_CELLS)
            and (config.get("poisson_years") or config.get("arrival_model"))):
        scope = "nominal-year"
    raw = e.get("raw_weight")
    parent = None
    normalization = m.normalization
    if m.design == "sst-parametric" and _self_normalized_magnitude(recipe) and not config.get(WATER_YEAR_CELLS):
        # Older recipes label even nominal pattern draws "unnormalized". The combined
        # weight is the normalized magnitude share times a positive conditional ratio.
        if raw is not None and np.all(raw == 1.):
            normalization = "self-normalized-within-stratum"
        elif "diag__parent_weight" in e:
            parent = np.asarray(e["diag__parent_weight"], dtype=np.float64)
        elif raw is not None:
            if not np.all(raw > 0.):
                raise TableError("parent-weight", "A conditional pattern ratio must be positive.")
            parent = e["weight"] / raw
    if (m.configuration or {}).get(WATER_YEAR_CELLS) and _self_normalized_magnitude(recipe):
        # Keep the conditional pattern ratio on the recipe, but do not offer it as a joint ratio.
        raw = None
    return EventTableInputs(
        recipe_fingerprint=recipe.fingerprint, design=m.design, mode=m.mode, weight_scope=scope,
        normalization=normalization, targets=names, event_index=e["event_index"],
        realization_id=e["realization_id"], stratum_id=e["stratum_id"], stratum_mass=mass, weight=e["weight"],
        log_weight=e["log_weight"], year_id=e["year_id"], block_id=e["block_id"], recipe_status=recipe_status,
        response_status=response_status, values=values, channel=channel,
        storm_id=optional("storm_index", -1, np.int32), placement_id=optional("placement_index", -1, np.int32),
        multiplier=optional("multiplier", np.nan, np.float64),
        strata_realization_id=strata["realization_id"], strata_stratum_id=strata["stratum_id"],
        strata_mass=strata["mass"], strata_events=strata["events"],
        raw_weight=np.asarray(raw, dtype=np.float64) if raw is not None else None, parent_weight=parent)
