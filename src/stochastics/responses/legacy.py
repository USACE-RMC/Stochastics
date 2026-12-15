"""Routed responses from the older exchange forms: a model's event log and the results responses artifact.

- ``responses_from_event_log`` turns the per-target outcomes of an exported storm-transposition event log
  into a response table for the recipe captured from the same log.
- ``responses_from_legacy`` turns the responses artifact of the frequency-curve results (contracts Section
  12.2: ``event_id``, ``realization`` and ``peak__<element>__<output_type>`` columns in event-log row order)
  into a response table, keyed by the recipe's ``event_index`` and checked against its ``draw_id``.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np

from stochastics.recipe._columns import TableError
from stochastics.recipe.model import Recipe
from stochastics.recipe.schema import EventStatus
from stochastics.responses.model import ResponseMetadata, ResponseStatus, ResponseTable, RoutedResponses

__all__ = ["responses_from_event_log", "responses_from_legacy", "target_id"]


def target_id(element: str, output_type: str) -> str:
    """Return the target id of a recording target, ``<element name>/<output type>``.

    Parameters
    ----------
    element : str
        The element's display name.
    output_type : str
        The recorded output type, for example ``"Outflow"``.

    Returns
    -------
    str
        The target id.
    """
    return f"{element}/{output_type}"


def _long_table(recipe: Recipe, names: list[str], outcomes: list[np.ndarray], failed: np.ndarray) -> ResponseTable:
    """Lay out per-target outcome columns in recipe row order as a long response table."""
    events = recipe.events()
    n, k = events.rows, len(names)
    skipped = events["status"] != EventStatus.ROUTE
    status = np.where(skipped, ResponseStatus.NOT_ROUTED,
                      np.where(failed, ResponseStatus.FAILED, ResponseStatus.ROUTED)).astype(np.int8)
    values = np.stack([np.asarray(column, dtype=np.float64) for column in outcomes], axis=1)
    values = np.where((status == ResponseStatus.ROUTED)[:, None], values, np.nan)
    return ResponseTable({
        "event_index": np.repeat(events["event_index"], k),
        "realization_id": np.repeat(events["realization_id"], k),
        "target_id": np.array(names * n, dtype=object),
        "value": values.ravel(),
        "status": np.repeat(status, k),
    })


def responses_from_event_log(log: Mapping[str, Any], recipe: Recipe, *, model: str, model_identity: str, generator: str,
                             generator_version: str, units: Mapping[str, str] | None = None,
                             harvest: str = "peak") -> RoutedResponses:
    """Build the response table of a storm-transposition run from its exported event log.

    Log row i is recipe row i (both are realization-major in event order). Skipped rows are not routed
    (status 1, NaN), failed rows failed (status 2, NaN), every other row routed with its harvested outcome.

    Parameters
    ----------
    log : collections.abc.Mapping
        The exported log (``target_element_names``, ``target_output_types``, ``outcomes``, ``failed``).
    recipe : Recipe
        The recipe captured from the same log.
    model : str
        The routing model's name, recorded in the metadata (``ResponseMetadata.model``).
    model_identity : str
        The model build's identity.
    generator : str
        The producer recorded in the metadata.
    generator_version : str
        The producer's version.
    units : collections.abc.Mapping, optional
        Target id to units (``""`` when absent).
    harvest : str, default 'peak'
        The harvest rule of every target.

    Returns
    -------
    RoutedResponses
        The responses, keyed to the recipe's fingerprint.

    Raises
    ------
    ResponsesValidationError
        If the log's rows do not match the recipe's (code ``event-count``).
    """
    names = [target_id(e, o) for e, o in zip(log["target_element_names"], log["target_output_types"])]
    failed = np.asarray(log["failed"], dtype=bool)
    if len(failed) != recipe.events().rows:
        raise TableError("event-count", "The event log and the recipe hold different numbers of events.")
    metadata = ResponseMetadata(
        recipe_fingerprint=recipe.fingerprint, model=model, model_identity=model_identity,
        targets={name: {"units": (units or {}).get(name, ""), "harvest": harvest} for name in names},
        generator=generator, generator_version=generator_version)
    return RoutedResponses(metadata, _long_table(recipe, names, list(log["outcomes"]), failed))


def responses_from_legacy(columns: Mapping[str, np.ndarray], recipe: Recipe, *, model: str, model_identity: str,
                          generator: str, generator_version: str,
                          units: Mapping[str, str] | None = None) -> RoutedResponses:
    """Build a response table from a results responses artifact (contracts Section 12.2).

    The artifact's rows follow the event log, so row i is recipe row i; each row's ``event_id`` must equal the
    recipe's ``draw_id`` and its ``realization`` the recipe's ``realization_id``. The artifact marks skipped and
    failed events alike with NaN, so a NaN on a routed row reads as failed.

    Parameters
    ----------
    columns : collections.abc.Mapping
        The artifact's columns (``stochastics.results.read_responses``).
    recipe : Recipe
        The recipe of the same run.
    model : str
        The routing model's name, recorded in the metadata (``ResponseMetadata.model``).
    model_identity : str
        The model build's identity.
    generator : str
        The producer recorded in the metadata.
    generator_version : str
        The producer's version.
    units : collections.abc.Mapping, optional
        Target id to units.

    Returns
    -------
    RoutedResponses
        The responses.

    Raises
    ------
    ResponsesValidationError
        If the rows do not line up with the recipe (codes ``event-count``, ``draw-id``, ``realization-mismatch``).
    """
    events = recipe.events()
    identifiers = list(np.asarray(columns["event_id"], dtype=object))
    if len(identifiers) != events.rows:
        raise TableError("event-count", "The responses artifact and the recipe hold different numbers of events.")
    if identifiers != events["draw_id"].tolist():
        raise TableError("draw-id", "The responses artifact's event_id column does not match the recipe's draw_id.")
    if not np.array_equal(np.asarray(columns["realization"]), events["realization_id"]):
        raise TableError("realization-mismatch", "The responses artifact's realizations differ from the recipe's.")
    peaks = [name for name in columns if name.startswith("peak__")]
    if not peaks:
        raise TableError("wide-layout", "The responses artifact holds no peak__ columns.")
    names = []
    for name in peaks:
        element, _, output_type = name[len("peak__"):].rpartition("__")
        names.append(target_id(element, output_type))
    outcomes = [np.asarray(columns[name], dtype=np.float64) for name in peaks]
    metadata = ResponseMetadata(
        recipe_fingerprint=recipe.fingerprint, model=model, model_identity=model_identity,
        targets={name: {"units": (units or {}).get(name, ""), "harvest": "peak"} for name in names},
        generator=generator, generator_version=generator_version)
    # A NaN on one target need not mean the event failed on every target, so the status is decided per cell.
    table = _long_table(recipe, names, outcomes, np.zeros(events.rows, dtype=bool))
    status = table["status"].copy()
    nan_routed = (status == ResponseStatus.ROUTED) & np.isnan(np.stack(outcomes, axis=1).ravel())
    status[nan_routed] = ResponseStatus.FAILED
    return RoutedResponses(metadata, ResponseTable({**dict(table.columns), "status": status}))
