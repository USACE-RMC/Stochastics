"""Each storm-transposition event's parameter set: one member of a small ensemble of calibrated model parameters.

A hydrologic model calibrated to several events gives several parameter sets: transform and loss parameters, not
boundaries or states. FFRD runs draw one set per event, uniformly, as hms-mutator drew one of its calibration
events. ``add_parameter_sets`` records that draw in the recipe, independently of any one model, so every holder that
replays the recipe applies the same set to the same event: HEC-HMS through
``stochastics.recipe.basin_files.add_basin_files``, which maps (date, set) to a basin file, or any other model. Its pieces:

- the event column ``parameter_set`` (int32): the index of the event's set in the ordered labels, -1 on an
  unrouted row;
- the input ``parameter_set_labels``: the labels, in the order the caller gives (the order the model's sets were
  staged in);
- the configuration member ``parameter_sets``: the labels, the stream and its seed;
- the stream record ``ParameterSet.Event``.

The draw takes one uniform ``u`` per event, in event order, from ``ParameterSet.Event``, and picks set
``min(floor(u * n), n - 1)``. An unrouted row consumes its uniform, so the other events' draws never depend on which
events route. The uniforms are laid out in the recipe's stream layout, as ``EventDate.Window`` is: one table under a
single pass, and one generator per realization, seeded from the stream's seed vector, under full uncertainty.

This is the event-cadence counterpart of the ``Parameters`` row slot of a ``FullUncertainty`` recipe, which maps
each *realization* to a weighted parameter-ensemble row (``Parameters.Uncertainty``). A recipe carries one or the
other: ``add_parameter_sets`` refuses a recipe that already carries ``row__Parameters``.
"""

from __future__ import annotations

import operator
from collections.abc import Sequence
from dataclasses import replace

import numpy as np

from stochastics.random import INT32_MAX, MersenneTwister, derive_seed
from stochastics.recipe.model import Recipe, StreamRecord

__all__ = ["PARAMETER_SET_STREAM", "add_parameter_sets", "parameter_set_labels"]

PARAMETER_SET_STREAM = "ParameterSet.Event"
"""The stream of the uniform that picks each event's parameter set."""


def _uniforms(master_seed: int, layout: str, realizations: int, per_realization: int) -> np.ndarray:
    """Return one ``ParameterSet.Event`` uniform per event, realization-major, in the recipe's stream layout."""
    seed = derive_seed(master_seed, PARAMETER_SET_STREAM)
    if layout != "stochastics-full-uncertainty-v1":
        return MersenneTwister(seed).next_doubles(realizations * per_realization)
    seeds = MersenneTwister(seed).next_integers(1, INT32_MAX, realizations)
    return np.concatenate([MersenneTwister(int(s)).next_doubles(per_realization) for s in seeds.tolist()])


def add_parameter_sets(recipe: Recipe, labels: Sequence[str], *, master_seed: int | None = None) -> Recipe:
    """Return the recipe with each event's parameter set drawn uniformly from ``labels``.

    Parameters
    ----------
    recipe : stochastics.recipe.model.Recipe
        A materialized recipe whose rows are ``realizations x events_per_realization``.
    labels : sequence of str
        The parameter sets' labels, in their staged order: the event column holds an index into it. At least one;
        each non-empty, without commas or line breaks, and distinct.
    master_seed : int, optional
        The master seed of ``ParameterSet.Event``; the recipe's by default.

    Returns
    -------
    stochastics.recipe.model.Recipe
        The recipe with the event column ``parameter_set``, the input ``parameter_set_labels``, the configuration
        member ``parameter_sets`` and the stream record ``ParameterSet.Event``. Nothing else changes.

    Raises
    ------
    TypeError
        If the recipe is not a Recipe.
    ValueError
        In any of these cases:

        - A label is malformed or repeated.
        - The recipe already carries parameter sets, or a ``row__Parameters`` slot.
        - Its rows are not ``realizations x events_per_realization``.
        - The master seed is not in ``[0, 2**31)``.
    """
    if not isinstance(recipe, Recipe):
        raise TypeError("recipe must be a Recipe.")
    names = list(labels)
    if not names:
        raise ValueError("labels must name at least one parameter set.")
    for name in names:
        if not isinstance(name, str) or not name or any(ch in name for ch in ",\r\n"):
            raise ValueError(f"a parameter set label must be non-empty, without commas or line breaks; got {name!r}.")
    if len(set(names)) != len(names):
        raise ValueError("a parameter set label is given twice.")
    if parameter_set_labels(recipe) is not None:
        raise ValueError("the recipe already carries parameter sets (column 'parameter_set').")
    events = recipe.events()
    if "row__Parameters" in recipe.realizations or "row__Parameters" in events:
        raise ValueError("the recipe maps its realizations to a parameter ensemble (row__Parameters); a recipe "
                         "carries realization-cadence or event-cadence parameter sets, not both.")
    manifest = recipe.manifest
    seed = manifest.seeds.master_seed if master_seed is None else master_seed
    if isinstance(seed, bool) or seed is None or not 0 <= operator.index(seed) < 2 ** 31:
        raise ValueError(f"master_seed must be an integer in [0, 2**31); got {seed!r}.")
    seed = operator.index(seed)
    layout = manifest.seeds.stream_layout
    uniforms = _uniforms(seed, layout, manifest.counts.realizations, manifest.counts.events_per_realization)
    if uniforms.size != events.rows:
        raise ValueError(f"the recipe holds {events.rows} events, not realizations x events_per_realization "
                         f"({uniforms.size}); the draw needs one uniform per event.")
    chosen = np.minimum((uniforms * len(names)).astype(np.int64), len(names) - 1).astype(np.int32)
    chosen[np.asarray(events["status"]) != 0] = -1
    inputs = dict(manifest.inputs)
    inputs["parameter_set_labels"] = names
    configuration = dict(manifest.configuration)
    configuration["parameter_sets"] = {
        "labels": names, "stream": PARAMETER_SET_STREAM,
        "seed": {"master_seed": seed, "stream_seed": derive_seed(seed, PARAMETER_SET_STREAM), "stream_layout": layout},
        "rule": "set min(floor(u * n), n - 1) of one uniform per event in event order; -1 on an unrouted row"}
    streams = tuple(manifest.streams) + (StreamRecord(PARAMETER_SET_STREAM, layout,
                                                      "parameter set of each event (one uniform per event)"),)
    new_manifest = replace(manifest, inputs=inputs, configuration=configuration, streams=streams, chunks=(),
                           members={})
    return recipe._with_events(new_manifest, {**dict(events.columns), "parameter_set": chosen})


def parameter_set_labels(recipe: Recipe) -> tuple[str, ...] | None:
    """Return the ordered parameter-set labels a recipe records, or None when it carries no parameter sets.

    Parameters
    ----------
    recipe : stochastics.recipe.model.Recipe
        A recipe.

    Returns
    -------
    tuple of str or None
        The labels (``inputs.parameter_set_labels``).

    Raises
    ------
    ValueError
        If the recipe carries the column without the labels or the labels without the column, a routed event has
        no set, or an index lies outside the labels.
    """
    labels = recipe.manifest.inputs.get("parameter_set_labels")
    has_column = recipe.materialized and "parameter_set" in recipe.events()
    if (labels is None) != (not has_column):
        raise ValueError("a recipe carries both the parameter_set column and its parameter_set_labels, or neither.")
    if labels is None:
        return None
    if has_column:
        events = recipe.events()
        values = np.asarray(events["parameter_set"], dtype=np.int64)
        routed = np.asarray(events["status"]) == 0
        if values.size and values.max() >= len(labels):
            raise ValueError(f"a parameter_set index ({int(values.max())}) lies outside the {len(labels)} labels.")
        if (values[routed] < 0).any():
            raise ValueError("a routed event carries no parameter set (parameter_set -1).")
    return tuple(labels)
