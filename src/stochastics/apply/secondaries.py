"""Deterministic application of secondary-source decisions: each secondary inflow of one recipe event.

A recipe with secondary sources (``stochastics.recipe.secondaries.add_secondaries``) carries, per routed event, the
decision of every sampled secondary; the holder of the secondary's patterns or record applies it here when it
binds an event's secondary inflows:

- **Copula-linked** (``write_copula_secondary_event``): the secondary's own prepared hydrograph
  ``pattern_id__<token>`` scaled by ``scale_factor__<token>`` through ``write_scaled_hydrograph``, on the secondary's
  own pattern set (whose scaling mode is its own,
  ``entire_pattern`` unless configured otherwise; a ``peak_duration_window`` scaling uses the secondary's own
  critical duration).
- **Seasonal block bootstrap and k-nearest neighbours** (``write_seasonal_secondary_event``): the window gathered
  from the secondary's regridded record at the positions of chain ``chain__secondary:<token>``, read through the
  record variant when the recipe carries one, ``y[k] = x[variant[c[k]]]`` (``x[c[k]]`` without a variant).
  Every value is a copy of a record value.

``secondary_sources`` lists the secondaries a recipe decides; ``secondary_record_indices`` returns the composed
record positions of one event. As-is secondaries replay the model's own series and carry no decision. Nothing here
samples or calls a random stream: the recipe's columns, chains and variants are the only inputs.
"""

from __future__ import annotations

import operator
from typing import Any

import numpy as np

from stochastics._dotnet import format_round_trip
from stochastics.apply.hydrograph import write_scaled_hydrograph
from stochastics.chains import ChainRecord
from stochastics.hydrograph_preparation import PreparedHydrographPatterns
from stochastics.recipe.model import Recipe
from stochastics.transposition.scaling import PATTERN_SCALING_MODES

__all__ = ["SECONDARY_OPTIONS", "secondary_record_indices", "secondary_sources", "write_copula_secondary_event",
           "write_seasonal_secondary_event"]

SECONDARY_OPTIONS = ("copula-linked", "seasonal-block", "seasonal-knn")
"""The decided secondary options, as ``configuration.secondaries.declarations.<token>.option`` records them."""

_SEASONAL = ("seasonal-block", "seasonal-knn")


def secondary_sources(recipe: Recipe) -> dict[str, str]:
    """Return the secondary sources a recipe decides: each content token and its option, in declaration order.

    Parameters
    ----------
    recipe : Recipe
        A recipe, with or without secondaries.

    Returns
    -------
    dict of str to str
        ``{token: option}`` with the option one of ``SECONDARY_OPTIONS``; empty without secondaries.

    Raises
    ------
    TypeError
        If ``recipe`` is not a Recipe.
    ValueError
        If a declaration records an unknown option.
    """
    if not isinstance(recipe, Recipe):
        raise TypeError(f"recipe must be a Recipe; got {type(recipe).__name__}.")
    block = recipe.manifest.configuration.get("secondaries") or {}
    found: dict[str, str] = {}
    for token, declaration in (block.get("declarations") or {}).items():
        option = declaration.get("option") if isinstance(declaration, dict) else None
        if option not in SECONDARY_OPTIONS:
            raise ValueError(f"secondary {token!r} records an unknown option {option!r}.")
        found[str(token)] = option
    return found


def _declaration(recipe: Recipe, token: str, options: tuple[str, ...]) -> dict[str, Any]:
    """The recorded declaration of one secondary, refused unless its option is one of ``options``."""
    sources = secondary_sources(recipe)
    if token not in sources:
        raise ValueError(f"the recipe decides no secondary {token!r}; it decides {sorted(sources)}.")
    if sources[token] not in options:
        raise ValueError(f"secondary {token!r} is {sources[token]}; this kernel applies {' or '.join(options)}.")
    return recipe.manifest.configuration["secondaries"]["declarations"][token]


def _routed_row(recipe: Recipe, event_index: object) -> tuple[Any, int]:
    """The chunk and row of a routed event; skipped events are refused."""
    if not recipe.materialized:
        raise ValueError("recipe must hold its event rows.")
    if isinstance(event_index, (bool, np.bool_)):
        raise TypeError("event_index must be an integer.")
    index = operator.index(event_index)
    counts = recipe.manifest.counts
    if not 0 <= index < counts.realizations * counts.events_per_realization:
        raise ValueError("event_index is outside this recipe.")
    chunk = next(c for c in recipe.chunks if c["event_index"][0] <= index <= c["event_index"][-1])
    row = int(np.searchsorted(chunk["event_index"], index))
    if chunk["event_index"][row] != index or chunk["status"][row] != 0:
        raise ValueError("event_index must identify a routed event.")
    return chunk, row


def _destination(destination: object, steps: int) -> np.ndarray:
    """Refuse a destination that is not a writable float64 array of the window's steps."""
    if not isinstance(destination, np.ndarray) or destination.dtype != np.float64 or destination.ndim != 1 \
            or not destination.flags.writeable or destination.shape[0] != steps:
        raise TypeError(f"destination must be a writable float64 array of shape ({steps},).")
    return destination


def write_copula_secondary_event(recipe: Recipe, event_index: int, token: str, patterns: PreparedHydrographPatterns,
                                 destination: np.ndarray, *, scaling_mode: str = "entire_pattern") -> None:
    """Materialize one copula-linked secondary's inflow of a routed recipe event into a caller buffer.

    Parameters
    ----------
    recipe : Recipe
        A materialized recipe with the copula-linked secondary ``token``.
    event_index : int
        The global event ordinal; skipped events are refused, never written as zero flow.
    token : str
        The secondary's content token.
    patterns : PreparedHydrographPatterns
        The secondary's own prepared hydrographs, whose summary is the table the recipe stores for the token
        (``recipe.secondary_patterns[token]``, content SHA-256 equal) on the recipe's step and window.
    destination : numpy.ndarray
        A writable float64 array of the window's steps.
    scaling_mode : str, default "entire_pattern"
        The secondary pattern set's own scaling mode, ``entire_pattern`` (the default for a pattern set)
        or ``peak_duration_window`` (over the secondary's peak window of its own critical duration).

    Raises
    ------
    TypeError
        If an argument has the wrong type or the destination is not a writable float64 window buffer.
    ValueError
        For an unknown or skipped event, a token the recipe does not decide as copula-linked, patterns other than
        the recipe's for the token or on another step or window, or an unknown scaling mode.

    Notes
    -----
    The write is ``write_scaled_hydrograph(patterns.values[pattern_id], scale_factor, destination)``: one IEEE
    multiplication per scaled ordinate.
    """
    if not isinstance(recipe, Recipe) or not isinstance(patterns, PreparedHydrographPatterns):
        raise TypeError("recipe and patterns must be Recipe and PreparedHydrographPatterns.")
    declaration = _declaration(recipe, token, ("copula-linked",))
    stored = recipe.secondary_patterns.get(token)
    if stored is None or patterns.summary.content_sha256 != stored.content_sha256 \
            or declaration.get("pattern_table_sha256") != stored.content_sha256:
        raise ValueError(f"the patterns are not the ones the recipe decided secondary {token!r} on (pattern table "
                         "SHA-256 differs).")
    grid = recipe.manifest.grid
    if patterns.grid.time_step_hours != grid.time_step_hours or patterns.grid.window_steps != grid.window_steps:
        raise ValueError("the secondary patterns must lie on the recipe's step and window.")
    if scaling_mode not in PATTERN_SCALING_MODES:
        raise ValueError(f"scaling_mode must be one of {PATTERN_SCALING_MODES}; got {scaling_mode!r}.")
    chunk, row = _routed_row(recipe, event_index)
    _destination(destination, grid.window_steps)
    pattern = int(chunk[f"pattern_id__{token}"][row])
    write_scaled_hydrograph(patterns.values[pattern], float(chunk[f"scale_factor__{token}"][row]), destination,
                            scaling_mode=scaling_mode,
                            peak_start_step=int(patterns.summary["peak_start_step"][pattern]),
                            critical_window_steps=round(patterns.grid.critical_duration_hours
                                                        / patterns.grid.time_step_hours))


def secondary_record_indices(recipe: Recipe, event_index: int, token: str) -> np.ndarray:
    """Return the record positions one seasonal secondary's event window reads, composed through its variant.

    Parameters
    ----------
    recipe : Recipe
        A materialized recipe with the seasonal secondary ``token``.
    event_index : int
        The global event ordinal of a routed event.
    token : str
        The secondary's content token.

    Returns
    -------
    numpy.ndarray
        ``int64`` positions in the secondary's regridded record, one per window step: ``variant[chain]`` when the
        event's realization (FullUncertainty) or the event itself (Predictive) carries the record's variant
        ``variant__<record_id>``, the chain's own positions otherwise.

    Raises
    ------
    TypeError
        If ``recipe`` is not a Recipe.
    ValueError
        For an unknown or skipped event, a token the recipe does not decide as seasonal, an event without its
        chain, or a chain that is not one position per window step.
    """
    if not isinstance(recipe, Recipe):
        raise TypeError(f"recipe must be a Recipe; got {type(recipe).__name__}.")
    declaration = _declaration(recipe, token, _SEASONAL)
    chunk, row = _routed_row(recipe, event_index)
    chain_id = int(chunk[f"chain__secondary:{token}"][row])
    if chain_id < 0:
        raise ValueError(f"event {int(event_index)} references no chain for secondary {token!r}.")
    positions = recipe.chains.chain(chain_id).astype(np.int64)
    if positions.shape[0] != recipe.manifest.grid.window_steps:
        raise ValueError(f"the chain of secondary {token!r} holds {positions.shape[0]} positions; the window has "
                         f"{recipe.manifest.grid.window_steps} steps.")
    column = f"variant__{declaration.get('record_id') or token}"
    variant_id = -1
    if column in chunk.names:
        variant_id = int(chunk[column][row])
    elif column in recipe.realizations.names:
        realization = int(chunk["realization_id"][row])
        position = int(np.searchsorted(recipe.realizations["realization_id"], realization))
        variant_id = int(recipe.realizations[column][position])
    if variant_id < 0:
        return positions
    return recipe.chains.chain(variant_id).astype(np.int64)[positions]


def write_seasonal_secondary_event(recipe: Recipe, event_index: int, token: str, series: np.ndarray,
                                   destination: np.ndarray, *, record: ChainRecord | None = None) -> None:
    """Materialize one seasonal secondary's inflow of a routed recipe event into a caller buffer: a gather.

    Parameters
    ----------
    recipe : Recipe
        A materialized recipe with the seasonal secondary ``token``.
    event_index : int
        The global event ordinal; skipped events are refused, never written as zero flow.
    token : str
        The secondary's content token.
    series : numpy.ndarray
        The secondary's flows on its regridded record, one float64 value per record step: the series the record
        holder regridded to the model step (in the default mode, this secondary's own series of the shared record).
    destination : numpy.ndarray
        A writable float64 array of the window's steps.
    record : ChainRecord, optional
        The chain record the recipe was decided on; when given, its fingerprint must equal the recipe's recorded
        ``inputs.record_fingerprints`` entry and its length the series'.

    Raises
    ------
    TypeError
        If an argument has the wrong type or the destination is not a writable float64 window buffer.
    ValueError
        For an unknown or skipped event, a token the recipe does not decide as seasonal, a series that is not
        one-dimensional or too short for the positions, a record other than the recipe's, or a missing flow (NaN)
        among the values the event gathers or, with ``record``, at any of its valid steps (a missing flow would be
        read as zero).
    """
    if not isinstance(recipe, Recipe):
        raise TypeError(f"recipe must be a Recipe; got {type(recipe).__name__}.")
    values = np.asarray(series)
    if values.ndim != 1 or values.dtype != np.float64:
        raise TypeError("series must be a one-dimensional float64 array.")
    declaration = _declaration(recipe, token, _SEASONAL)
    if record is not None:
        if not isinstance(record, ChainRecord):
            raise TypeError("record must be a ChainRecord.")
        record_id = declaration.get("record_id") or token
        recorded = (recipe.manifest.inputs.get("record_fingerprints") or {}).get(record_id)
        if recorded != record.fingerprint:
            raise ValueError(f"the record is not the one the recipe decided secondary {token!r} on (record "
                             "fingerprint differs).")
        if record.length != values.shape[0]:
            raise ValueError("series must hold one value per step of the record.")
        # Any valid step can enter a chain: refuse a missing flow at one, which would be read as zero.
        missing = np.isnan(values) & record.valid
        if bool(np.any(missing)):
            stamp = format_round_trip(int(record.calendar_ticks[int(np.argmax(missing))]))
            raise ValueError(f"secondary {token!r} series has a missing value (NaN) at {stamp}; a missing flow would "
                             "be read as zero. Fill the gap or trim the record.")
    positions = secondary_record_indices(recipe, event_index, token)
    _destination(destination, recipe.manifest.grid.window_steps)
    if positions.size and (positions.min() < 0 or positions.max() >= values.shape[0]):
        raise ValueError(f"the positions of secondary {token!r} lie outside the series ({values.shape[0]} steps).")
    gathered = np.isnan(values[positions])
    if bool(np.any(gathered)):
        raise ValueError(f"secondary {token!r} series has a missing value (NaN) at record step "
                         f"{int(positions[int(np.argmax(gathered))])}; a missing flow would be read as zero. Fill the "
                         "gap or trim the record.")
    np.take(values, positions, out=destination)
