"""The starting-pool kernel: a reservoir's starting elevation for each recipe event, for any model holder.

A recipe carries, per event, the calendar ``month`` (1 for January to 12) and the uniform a reservoir's
starting-pool sampler reads (the model slot ``StartingPool:{token}``, written as the event column
``u__StartingPool:{token}``, ``{token}`` the model's content token ``{sha256hex64}#{occurrence}``). A holder that
reads no starting pool itself turns the pair into an elevation through a monthly pool-duration record
(``stochastics.records.PoolDuration``):

    elevation = PoolDuration.quantile(month, u),

the stage interpolated linearly in probability between the record's percentiles, the end stages held outside its
first and last probability (never extrapolated). Events are batched by month: one quantile call per distinct month.

Pools sampled comonotonically share one uniform. A comonotonic slot group writes the shared uniform into every
member's own ``u__StartingPool:{token}`` column, so the per-token column is read as usual; a recipe that instead
declares the single slot ``StartingPools`` (one uniform per event shared by every pool) is read through
``u__StartingPools`` for every token. A ``StartingPools`` slot of another kind is refused.

No sampler or random stream is called here: the recipe's uniforms are the inputs.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike

from stochastics.recipe.model import Recipe
from stochastics.recipe.schema import EventStatus
from stochastics.records.pool_duration import PoolDuration

__all__ = ["SHARED_POOL_SLOT", "starting_pool", "starting_pools"]

SHARED_POOL_SLOT = "StartingPools"
"""The slot name of one uniform per event shared by every pool (comonotonic starting pools)."""

_POOL_SLOT_PREFIX = "StartingPool:"
_UNIFORM_PREFIX = "u__"


def starting_pool(u: ArrayLike, month: ArrayLike, pools: PoolDuration) -> np.ndarray:
    """Return the starting-pool elevations at non-exceedance probabilities ``u`` in calendar months ``month``.

    Parameters
    ----------
    u : array_like
        Non-exceedance probabilities in [0, 1], one per event.
    month : array_like of int
        Calendar months, 1 (January) to 12, shaped like ``u``. Zero-based months are not accepted.
    pools : stochastics.records.PoolDuration
        The monthly pool-duration record.

    Returns
    -------
    numpy.ndarray
        The float64 elevations, shaped like ``u``, in ``pools.units``.

    Raises
    ------
    TypeError
        If ``pools`` is not a ``PoolDuration`` or ``month`` is not integer-valued.
    ValueError
        If ``u`` and ``month`` differ in shape, a ``u`` is not a finite probability in [0, 1], or a month lies
        outside 1 to 12.
    """
    if not isinstance(pools, PoolDuration):
        raise TypeError(f"pools must be a PoolDuration; got {type(pools).__name__}.")
    points = np.asarray(u, dtype=np.float64)
    months = np.asarray(month)
    if months.dtype == np.bool_ or not np.issubdtype(months.dtype, np.integer):
        raise TypeError(f"month must hold integers 1 to 12; got dtype {months.dtype}.")
    if months.shape != points.shape:
        raise ValueError(f"u and month must have the same shape; got {points.shape} and {months.shape}.")
    if not np.all(np.isfinite(points)) or np.any(points < 0.0) or np.any(points > 1.0):
        raise ValueError("u must be finite probabilities in [0, 1].")
    months = months.astype(np.int64)
    if np.any(months < 1) or np.any(months > 12):
        raise ValueError("month must lie in 1 (January) to 12; zero-based months are not accepted.")
    flat_points, flat_months = points.ravel(), months.ravel()
    values = np.empty(flat_points.size, dtype=np.float64)
    for value in np.unique(flat_months).tolist():
        rows = np.flatnonzero(flat_months == value)
        values[rows] = pools.quantile(int(value), flat_points[rows])
    return values.reshape(points.shape)


def _uniform_column(recipe: Recipe, token: str) -> str:
    """Return the event column holding a pool's uniforms: its own slot's, else the shared slot's."""
    declared = recipe.slots.lookup()
    own = _POOL_SLOT_PREFIX + token
    if own in declared:
        entry = declared[own]
        if entry["kind"] != "uniform" or entry["cadence"] != "event":
            raise ValueError(f"slot {own!r} must be an event-cadence uniform; got a {entry['cadence']}-cadence "
                             f"{entry['kind']} slot.")
        return _UNIFORM_PREFIX + own
    if SHARED_POOL_SLOT in declared:
        entry = declared[SHARED_POOL_SLOT]
        if entry["kind"] != "uniform" or entry["cadence"] != "event":
            raise ValueError(f"slot {SHARED_POOL_SLOT!r} must be one event-cadence uniform shared by every pool; "
                             f"got a {entry['cadence']}-cadence {entry['kind']} slot.")
        return _UNIFORM_PREFIX + SHARED_POOL_SLOT
    raise ValueError(f"recipe has no starting-pool column {_UNIFORM_PREFIX + own!r} (and no shared "
                     f"{_UNIFORM_PREFIX + SHARED_POOL_SLOT!r}); declare the slot {own!r} when generating it.")


def starting_pools(recipe: Recipe, pools: PoolDuration, *, token: str) -> np.ndarray:
    """Return one starting-pool elevation per recipe event for the pool ``token``.

    The uniform is read from ``u__StartingPool:{token}`` (or, when the recipe declares only the shared slot,
    ``u__StartingPools``) and the month from ``month``, and both go through ``PoolDuration.quantile``.

    Parameters
    ----------
    recipe : stochastics.recipe.Recipe
        A materialized recipe carrying the pool's starting-pool uniforms.
    pools : stochastics.records.PoolDuration
        The pool's monthly pool-duration record.
    token : str
        The pool's content token, ``{sha256hex64}#{occurrence}``: the slot is ``StartingPool:{token}``.

    Returns
    -------
    numpy.ndarray
        One float64 elevation per event in ``event_index`` order, in ``pools.units``; NaN for an event that is
        not routed (status other than route), which needs no starting pool.

    Raises
    ------
    TypeError
        If ``recipe`` is not a ``Recipe``, ``pools`` not a ``PoolDuration`` or ``token`` not a string.
    ValueError
        If ``token`` is empty, the recipe has neither the pool's slot nor the shared slot, or that slot is not an
        event-cadence uniform.
    RecipeValidationError
        If the recipe is declared only (code ``declared``).
    """
    if not isinstance(recipe, Recipe):
        raise TypeError(f"recipe must be a Recipe; got {type(recipe).__name__}.")
    if not isinstance(pools, PoolDuration):
        raise TypeError(f"pools must be a PoolDuration; got {type(pools).__name__}.")
    if not isinstance(token, str):
        raise TypeError(f"token must be a str; got {type(token).__name__}.")
    if not token:
        raise ValueError("token must be a non-empty content token.")
    column = _uniform_column(recipe, token)
    events = recipe.events()
    routed = events["status"] == EventStatus.ROUTE
    values = np.full(events.rows, np.nan)
    values[routed] = starting_pool(events[column][routed], events["month"][routed], pools)
    return values
