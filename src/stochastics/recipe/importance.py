"""The routing view of an importance-sampled storm-transposition recipe.

An importance-sampled recipe and the run a model routes are two views of one set of events. The Stochastics
recipe (design ``sst-site-mixture``) carries each event's importance ratio, which the post-processor reads. The
model checks every event of a nonparametric recipe against its bound design: the raw weight must be the design's
own and the assembled weight the design's. ``routing_recipe`` returns the same events under the uniform design's
weights (raw weight 1, weight ``1 / E`` in the one stratum), with the source recipe's identity recorded under
``configuration.importance``; the model routes it, and its responses are joined back to the source recipe by
``event_index``. Every other column (the storms, placements, depths, months, statuses, synthetic years,
initial-condition and slot columns) is the source recipe's, unchanged, so the routed responses are the responses of
the importance-sampled events.

A parametric recipe re-laid over water-year cells (``stochastics.recipe.cells.lay_cells(..., replace_years=True)``,
an ``iid-event`` recipe over Poisson years or an annual-strata recipe) keeps its weights: the model reads the
conditional pattern ratio from ``raw_weight`` and checks only the domain of an ``iid-event`` weight, and assembles no
curve of these scopes. Its synthetic years are the cells, which the model's year checks do not take (a Poisson-year
recipe in year order, an annual-strata recipe one row a year). Its routing view lays one event a year in row order
(``year_id`` the row's position); the responses join the cell-laid recipe by ``event_index``.
"""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import numpy as np

from stochastics.recipe.cells import REPLACEABLE_SCOPES, WATER_YEAR_CELLS
from stochastics.recipe.model import Recipe
from stochastics.transposition.designs import UniformTranspositionDesign

__all__ = ["IMPORTANCE", "routing_recipe"]

IMPORTANCE = "importance"
"""The configuration key of a routing view: the source recipe's design and fingerprint."""


def routing_recipe(recipe: Recipe) -> Recipe:
    """Return the recipe a model routes for an importance-sampled storm-transposition recipe.

    Parameters
    ----------
    recipe : Recipe
        A materialized ``sst-site-mixture`` recipe of scope ``fixed-quota-event``, or an ``sst-parametric`` recipe of
        a scope in ``REPLACEABLE_SCOPES`` laid over water-year cells.

    Returns
    -------
    Recipe
        For a site-mixture recipe, the ``sst-uniform`` recipe of the same events: ``raw_weight`` 1 and ``weight`` the
        one stratum's ``1 / E`` (the weights ``UniformTranspositionDesign(1)`` assembles), configuration ``design``
        that design's. For a cell-laid parametric recipe, the same recipe with one event a year: ``year_id`` the
        row's position and ``counts.synthetic_years`` the row count. Either holds ``configuration.importance`` with
        the source design and the source recipe's fingerprint.

    Raises
    ------
    TypeError
        If ``recipe`` is not a ``Recipe``.
    ValueError
        If the recipe is neither a materialized single-stratum ``sst-site-mixture`` recipe nor a materialized
        cell-laid parametric recipe of a scope in ``REPLACEABLE_SCOPES``.

    Examples
    --------
    >>> # routed = routing_recipe(recipe)   # route `routed`; read its responses with `recipe`'s weights
    """
    if not isinstance(recipe, Recipe):
        raise TypeError(f"recipe must be a Recipe; got {type(recipe).__name__}.")
    m = recipe.manifest
    if m.design == "sst-parametric":
        return _parametric_view(recipe)
    if m.design != "sst-site-mixture" or m.weight_scope != "fixed-quota-event":
        raise ValueError(f"The routing view belongs to sst-site-mixture recipes of scope fixed-quota-event; the "
                         f"recipe is {m.design} ({m.weight_scope}).")
    if not recipe.materialized:
        raise ValueError("The routing view needs a materialized recipe.")
    if m.counts.strata != 1 or not m.counts.events_per_stratum:
        raise ValueError("A site-mixture recipe has one stratum per realization.")
    events = recipe.events()
    per_stratum = int(m.counts.events_per_stratum)
    columns: dict[str, Any] = {name: events[name] for name in events.names}
    columns["raw_weight"] = np.ones(events.rows)
    columns["weight"] = np.full(events.rows, 1.0 / per_stratum)
    configuration = {**dict(m.configuration), "design": UniformTranspositionDesign(1).to_dict(),
                     IMPORTANCE: {"design": m.configuration["design"], "recipe_fingerprint": m.fingerprint,
                                  "rule": "the source recipe's events under the uniform design's weights; the "
                                          "responses join the source recipe by event_index"}}
    manifest = replace(m, design="sst-uniform", configuration=configuration, chunks=(), members={})
    return recipe._with_events(manifest, columns)


def _parametric_view(recipe: Recipe) -> Recipe:
    """Return the routing view of a cell-laid parametric recipe: its events, one a year in row order."""
    m = recipe.manifest
    if m.weight_scope not in REPLACEABLE_SCOPES or not (m.configuration or {}).get(WATER_YEAR_CELLS):
        raise ValueError(f"The routing view of a parametric recipe needs one of scope {REPLACEABLE_SCOPES} laid over "
                         f"water-year cells (lay_cells); the recipe is {m.weight_scope}"
                         f"{'' if (m.configuration or {}).get(WATER_YEAR_CELLS) else ', not laid over cells'}.")
    if not recipe.materialized:
        raise ValueError("The routing view needs a materialized recipe.")
    events = recipe.events()
    columns: dict[str, Any] = {name: events[name] for name in events.names}
    columns["year_id"] = np.arange(events.rows, dtype=np.int32)
    configuration = {**dict(m.configuration),
                     IMPORTANCE: {"design": m.configuration["design"], "recipe_fingerprint": m.fingerprint,
                                  "rule": "the source recipe's events, one a year in row order (year_id the row's "
                                          "position); the responses join the source recipe by event_index"}}
    manifest = replace(m, counts=replace(m.counts, synthetic_years=events.rows), configuration=configuration,
                       chunks=(), members={})
    return recipe._with_events(manifest, columns)
