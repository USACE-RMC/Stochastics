"""The breach-trigger kernel: per-event trigger loads and per-year failure flags from a recipe's capacity draws.

``stochastics.recipe.fragility.add_fragility`` decides each structure's capacity uniform once per synthetic year;
this kernel reads it back through the structure's response curve (``ResponseCurve.inverse``, the
``CurveInversion`` semantics) and is shared by every consumer that applies a breach trigger: a HEC-RAS threshold
breach, the cloud-compute fragility plugin, or any other routing model.

- ``trigger_elevations`` gives every event the trigger load of each structure: the inverse at the year's uniform,
  ``+inf`` where the uniform exceeds the curve's top probability (the structure cannot fail that year), the lowest
  mode capacity under competing risks, ``+inf`` on the sites a ``segment-pick-one`` segment did not select that
  year, and the downscaled curve's inverse under ``segment-downscale``. A percent-height curve with a toe and top
  is converted to that site's elevation, ``toe + (h / 100) (top - toe)``.
- ``governing_modes`` gives, under competing risks, the failure mode whose capacity is the trigger.
- ``annual_failure_flags`` marks a synthetic year failed when any routed event's load reaches a structure's
  trigger (``load >= trigger``: the inverse is the lowest load whose probability reaches the uniform, so a year
  fails with probability ``F(max load)``). The flags feed the annual accounting of ``stochastics.sampling.annual``.
- ``failure_elevations`` reads the triggers for the cloud-compute runners: each routed event's elevation at each
  named location, a year that cannot fail written as the structure's highest curve load (or a caller value, or
  refused), the table ``stochastics.exports.ffrd.write_failure_elevations`` writes in the fragility plugin's layout.

No random draw is made here; the kernel is deterministic in the recipe.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from stochastics.fragility.curves import ResponseCurve, downscale
from stochastics.recipe.fragility import (
    FragilityStructure,
    capacity_column,
    location_column,
    recorded_structures,
)
from stochastics.recipe.model import Recipe
from stochastics.recipe.schema import EventStatus

__all__ = ["NO_FAILURE_RULES", "FailureElevations", "annual_failure_flags", "failure_elevations", "governing_modes",
           "trigger_elevations"]


def _selected(recipe: Recipe, structures: Sequence[FragilityStructure] | None) -> dict[str, tuple[FragilityStructure,
                                                                                                    str]]:
    """Return the recorded structures to evaluate, checking the given ones against the record."""
    recorded = recorded_structures(recipe)
    if not recorded:
        raise ValueError("recipe carries no fragility structures; decide them with add_fragility first.")
    if structures is None:
        return recorded
    if isinstance(structures, (str, bytes)) or not isinstance(structures, Sequence):
        raise TypeError("structures must be a sequence of FragilityStructure or None.")
    chosen: dict[str, tuple[FragilityStructure, str]] = {}
    for item in structures:
        if not isinstance(item, FragilityStructure):
            raise TypeError("structures must be a sequence of FragilityStructure or None.")
        entry = recorded.get(item.token)
        if entry is None:
            raise ValueError(f"structures names {item.token!r}, which the recipe does not carry.")
        if entry[0] != item:
            raise ValueError(f"structure {item.token!r} differs from the one the recipe's capacities were decided "
                             "for (curves, segment or sites).")
        chosen[item.token] = entry
    return chosen


def _to_load(curve: ResponseCurve, values: np.ndarray) -> np.ndarray:
    """Convert percent-height capacities to the site's elevation when the curve carries its toe and top."""
    if curve.load_units == "percent-height" and curve.toe is not None and curve.top is not None:
        return curve.toe + values / 100.0 * (curve.top - curve.toe)
    return values


def _segment_position(recipe: Recipe, structure: FragilityStructure) -> int:
    """Return a site's index in its segment's token order."""
    block = recipe.manifest.configuration.get("fragility") or {}
    for entry in block.get("segments", ()):
        if entry["segment"] == structure.segment:
            return list(entry["tokens"]).index(structure.token)
    raise ValueError(f"recipe records no segment {structure.segment!r}.")


def _mode_capacities(events: Any, structure: FragilityStructure) -> np.ndarray:
    """Return the (modes, events) capacities of a competing-risks structure."""
    return np.vstack([curve.inverse(events[capacity_column(structure.token, curve.mode)])
                      for curve in structure.modes])


def trigger_elevations(recipe: Recipe, structures: Sequence[FragilityStructure] | None = None) -> dict[str,
                                                                                                        np.ndarray]:
    """Return every event's trigger load of each structure (``+inf``: the structure cannot breach in that year).

    Parameters
    ----------
    recipe : stochastics.recipe.model.Recipe
        A materialized recipe with structures decided by ``add_fragility``.
    structures : sequence of FragilityStructure, optional
        The structures to evaluate; each must equal the one recorded under its token. By default every recorded
        structure.

    Returns
    -------
    dict
        Token to a ``float64`` array of one trigger per event, in the curve's load units (percent-height curves with
        a toe and top in the site's elevation).

    Raises
    ------
    TypeError
        If an argument has the wrong type.
    ValueError
        If the recipe carries no fragility structures, or a structure is not the recorded one.
    """
    if not isinstance(recipe, Recipe):
        raise TypeError("recipe must be a Recipe.")
    return _triggers(recipe, recipe.events(), _selected(recipe, structures))


def _triggers(recipe: Recipe, events: Any, chosen: Mapping[str, tuple[FragilityStructure, str]]) -> dict[str,
                                                                                                         np.ndarray]:
    """Return the trigger loads of the chosen structures on the recipe's events."""
    triggers: dict[str, np.ndarray] = {}
    for token, (structure, design) in chosen.items():
        if design == "competing-risks":
            capacity = np.min(_mode_capacities(events, structure), axis=0)
        elif design == "segment-downscale":
            capacity = downscale(structure.curve, structure.sites).inverse(events[capacity_column(token)])
        else:
            capacity = structure.curve.inverse(events[capacity_column(token)])
            if design == "segment-pick-one":
                selected = events[location_column(structure.segment)] == _segment_position(recipe, structure)
                capacity = np.where(selected, capacity, np.inf)
        triggers[token] = _to_load(structure.curve, capacity)
    return triggers


def governing_modes(recipe: Recipe, structures: Sequence[FragilityStructure] | None = None) -> dict[str, np.ndarray]:
    """Return, per event, the failure mode whose capacity is a competing-risks structure's trigger.

    Parameters
    ----------
    recipe : stochastics.recipe.model.Recipe
        A materialized recipe with competing-risks structures.
    structures : sequence of FragilityStructure, optional
        The structures; by default every recorded competing-risks structure.

    Returns
    -------
    dict
        Token to an ``int32`` array of indices into the structure's ``modes`` (the first mode on a tie), ``-1``
        where no mode can fail that year.

    Raises
    ------
    ValueError
        If a given structure was not decided under the competing-risks design.
    """
    if not isinstance(recipe, Recipe):
        raise TypeError("recipe must be a Recipe.")
    chosen = _selected(recipe, structures)
    if structures is not None:
        other = [token for token, (_, design) in chosen.items() if design != "competing-risks"]
        if other:
            raise ValueError(f"structure {other[0]!r} was not decided under the competing-risks design.")
    events = recipe.events()
    modes: dict[str, np.ndarray] = {}
    for token, (structure, design) in chosen.items():
        if design != "competing-risks":
            continue
        capacities = _mode_capacities(events, structure)
        index = np.argmin(capacities, axis=0).astype(np.int32)
        modes[token] = np.where(np.isfinite(np.min(capacities, axis=0)), index, np.int32(-1)).astype(np.int32)
    return modes


def annual_failure_flags(recipe: Recipe, peaks: Mapping[str, Any]) -> np.ndarray:
    """Return whether each synthetic year fails: some routed event's load reaches a structure's trigger.

    Parameters
    ----------
    recipe : stochastics.recipe.model.Recipe
        A materialized recipe with structures decided by ``add_fragility``.
    peaks : collections.abc.Mapping
        Token to the structure's peak load of every event (array_like, one per event, in the units of
        ``trigger_elevations``). Routed events need finite loads; the loads of other events are not read. A year
        fails when any of the named structures fails.

    Returns
    -------
    numpy.ndarray
        ``bool``, one flag per synthetic year (``counts.synthetic_years``); a year without events never fails.

    Raises
    ------
    TypeError
        If an argument has the wrong type.
    ValueError
        If the recipe holds water-year cells, ``peaks`` is empty or names a structure the recipe does not carry, or an array has the wrong length
        or a routed event's load is not finite.
    """
    if not isinstance(recipe, Recipe):
        raise TypeError("recipe must be a Recipe.")
    if (recipe.manifest.configuration or {}).get("water_year_cells"):
        raise ValueError("Water-year cells contain integration draws. Use trigger_elevations to form event "
                         "failure indicators and estimate_cells with cell_inputs to integrate them.")
    if not isinstance(peaks, Mapping):
        raise TypeError("peaks must be a mapping of structure token to event loads.")
    if not peaks:
        raise ValueError("peaks must name at least one structure.")
    recorded = recorded_structures(recipe)
    unknown = [token for token in peaks if token not in recorded]
    if unknown:
        raise ValueError(f"peaks names {unknown[0]!r}, which the recipe does not carry.")
    events = recipe.events()
    triggers = _triggers(recipe, events, {token: recorded[token] for token in peaks})
    routed = np.asarray(events["status"]) == EventStatus.ROUTE
    year_id = np.asarray(events["year_id"], dtype=np.int64)
    failed = np.zeros(events.rows, dtype=bool)
    for token, values in peaks.items():
        loads = np.asarray(values, dtype=np.float64)
        if loads.shape != (events.rows,):
            raise ValueError(f"peaks[{token!r}] must hold one load per event ({events.rows}); got shape "
                             f"{loads.shape}.")
        bad = np.flatnonzero(routed & ~np.isfinite(loads))
        if bad.size:
            raise ValueError(f"peaks[{token!r}] must be finite on routed events; event {int(bad[0])} is "
                             f"{float(loads[bad[0]])!r}.")
        failed |= routed & (np.where(routed, loads, -np.inf) >= triggers[token])
    flags = np.zeros(int(recipe.manifest.counts.synthetic_years or 0), dtype=bool)
    flags[year_id[failed]] = True
    return flags


NO_FAILURE_RULES = ("highest-load", "refuse")
"""What ``failure_elevations`` writes where a structure cannot fail that year: the curve's highest load, or nothing
(refused); a mapping of token to value is also accepted."""


@dataclass(frozen=True, eq=False)
class FailureElevations:
    """Each routed event's failure (breach-trigger) elevation at each location, as the fragility plugin wrote them.

    Parameters
    ----------
    event_index : numpy.ndarray
        ``int64``, the ``event_index`` of each routed event, in event order.
    locations : tuple of str
        The location names, in column order (the model's structure names).
    values : numpy.ndarray
        ``float64`` of shape ``(events, locations)``: the trigger elevation, finite.
    no_failure : numpy.ndarray
        ``bool`` of the same shape: where the structure cannot fail that year and ``values`` holds the no-failure
        value instead of a trigger.
    """

    event_index: np.ndarray
    locations: tuple[str, ...]
    values: np.ndarray
    no_failure: np.ndarray


def _highest_load(structure: FragilityStructure) -> float:
    """Return a structure's highest curve load, in the trigger's units (elevation for a sited percent-height curve)."""
    highest = max(float(curve.loads[-1]) for curve in (structure.curve, *structure.modes))
    return float(_to_load(structure.curve, np.array([highest]))[0])


def failure_elevations(recipe: Recipe, locations: Mapping[str, str], *,
                       no_failure: str | Mapping[str, float] = "highest-load") -> FailureElevations:
    """Return each routed event's failure elevation at each location: the trigger kernel read for the FFRD runners.

    The fragility sampler plugin wrote, per event, one failure elevation per location, which ras-runner writes into
    a breach's trigger elevation and ressim-runner hands to the model. Here each value is ``trigger_elevations``
    (the year's capacity uniform read through the structure's curve), so the events of one synthetic year share
    their elevations, as the plugin's per-block draw made them share. A trigger of ``+inf`` (the structure cannot
    fail that year, or a ``segment-pick-one`` site not selected) has no elevation a runner can read: by default it
    becomes the structure's highest curve load (``"highest-load"``), it may be given per token, or it is refused
    (``"refuse"``); ``FailureElevations.no_failure`` marks where.

    Parameters
    ----------
    recipe : stochastics.recipe.model.Recipe
        A materialized recipe with structures decided by ``add_fragility``.
    locations : collections.abc.Mapping
        Structure token to its location name in the hydraulic or reservoir model (ras-runner matches the HEC-RAS
        structure's connection name exactly), in the column order wanted.
    no_failure : {"highest-load", "refuse"} or collections.abc.Mapping, default "highest-load"
        The value written where a structure cannot fail that year.

    Returns
    -------
    FailureElevations
        The table.

    Raises
    ------
    TypeError
        If an argument has the wrong type.
    ValueError
        If ``locations`` is empty, names a structure the recipe does not carry, or holds an empty name, a name with
        a comma, quote or line break, or a name twice; or a structure cannot fail on some event and the rule gives
        no value for it.
    """
    if not isinstance(recipe, Recipe):
        raise TypeError("recipe must be a Recipe.")
    if not isinstance(locations, Mapping) or not locations:
        raise ValueError("locations must map at least one structure token to its location name.")
    names = []
    for token, name in locations.items():
        if not isinstance(name, str) or not name or any(ch in name for ch in ',"\r\n'):
            raise ValueError(f"location name {name!r} of {token!r} must be non-empty, without commas, quotes or line "
                             "breaks.")
        names.append(name)
    if len(set(names)) != len(names):
        raise ValueError("a location name appears twice in locations.")
    if isinstance(no_failure, str) and no_failure not in NO_FAILURE_RULES:
        raise ValueError(f"no_failure must be one of {NO_FAILURE_RULES} or a mapping; got {no_failure!r}.")
    recorded = recorded_structures(recipe)
    unknown = [token for token in locations if token not in recorded]
    if unknown:
        raise ValueError(f"locations names {unknown[0]!r}, which the recipe does not carry.")
    events = recipe.events()
    routed = np.asarray(events["status"]) == EventStatus.ROUTE
    triggers = _triggers(recipe, events, {token: recorded[token] for token in locations})
    values = np.empty((int(routed.sum()), len(names)), dtype=np.float64)
    never = np.zeros(values.shape, dtype=bool)
    for column, token in enumerate(locations):
        trigger = np.asarray(triggers[token], dtype=np.float64)[routed]
        mask = np.isposinf(trigger)
        if mask.any():
            if no_failure == "refuse":
                raise ValueError(f"structure {token!r} ({locations[token]}) cannot fail on {int(mask.sum())} routed "
                                 "events, and no_failure is 'refuse'.")
            if isinstance(no_failure, Mapping):
                if token not in no_failure:
                    raise ValueError(f"structure {token!r} cannot fail on some events; no_failure gives it no value.")
                fill = float(no_failure[token])
                if not np.isfinite(fill):
                    raise ValueError(f"no_failure[{token!r}] must be finite.")
            else:
                fill = _highest_load(recorded[token][0])
            trigger = np.where(mask, fill, trigger)
        values[:, column] = trigger
        never[:, column] = mask
    return FailureElevations(np.asarray(events["event_index"], dtype=np.int64)[routed], tuple(names), values, never)
