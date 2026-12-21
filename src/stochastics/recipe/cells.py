"""Lay a single-pass SST or frequency recipe over enumerated water-year cells and their pseudo-years.

The water-year cell estimator (``stochastics.sampling.cells``) enumerates the record water years ``W`` that a
per-year SST draws, and samples only the event law inside each. The storm law does not depend on ``W`` (the
year's initial conditions do), so the events of one recipe, drawn independently from any proposal, can be split
across the cells without changing their law: each stratum's rows go to the cells in proportion to an allocation
(equal by default, or shares the caller gives), by largest remainder. Ordered probability slices are permuted
within each stratum using a separate seeded stream to avoid sorting the water years by severity.

Inside a cell the events are dealt round-robin over ``M`` pseudo-years. A pseudo-year is the unit that shares one
draw of every per-year random quantity the recipe carries afterwards: the fragility capacity uniforms of
``add_fragility``, which key on ``year_id``. The pseudo-year id ``c * M + m`` is written as ``year_id``, and
``counts.synthetic_years`` becomes ``C * M``. ``add_initial_conditions(..., per_year=True,
cell_years=cell_years(recipe))`` then reads each pseudo-year's state inside its cell's water year.

The layout preserves event order. The estimator reads the result through ``cell_inputs``. A recipe whose
synthetic years only group independent draws (``iid-event`` over Poisson years or ``fixed-quota-annual``)
may be re-laid with ``replace_years=True`` before attaching initial conditions and capacities.
"""

from __future__ import annotations

import hashlib
import operator
from collections.abc import Sequence
from dataclasses import replace
from typing import Any

import numpy as np

from stochastics.random import generator
from stochastics.recipe.model import Recipe, RecipeValidationError, StreamRecord

__all__ = ["CELL_LAYOUT", "ORDINARY_DESIGNS", "REPLACEABLE_SCOPES", "WATER_YEAR_CELLS", "cell_inputs", "cell_years",
           "lay_cells"]

WATER_YEAR_CELLS = "water_year_cells"
"""The configuration key of the cell layout."""
CELL_LAYOUT = "cell-layout"
"""The refusal code of the cell layout."""


def _fail(message: str) -> None:
    """Raise the refusal."""
    raise RecipeValidationError(CELL_LAYOUT, message)


REPLACEABLE_SCOPES = ("iid-event", "fixed-quota-annual")
"""The weight scopes whose synthetic years ``lay_cells(..., replace_years=True)`` may replace: their years only group
independent draws (Poisson years of IID events; annual strata of one draw a row)."""


_LAYOUT_STREAM = "WaterYearCells.Layout"


def _magnitude_rule(recipe: Recipe) -> str | None:
    """Read the frequency design's magnitude rule or the SST parent design's nested rule."""
    config = recipe.manifest.configuration or {}
    if recipe.manifest.design == "sst-parametric":
        config = config.get("design") or {}
    return (config.get("magnitude") or {}).get("rule")


def _self_normalized_magnitude(recipe: Recipe) -> bool:
    """A fixed-quota magnitude proposal can carry a density correction outside raw_weight."""
    return recipe.manifest.weight_scope.startswith("fixed-quota") and _magnitude_rule(recipe) == "importance_weighted"


def _stratum_masses(recipe: Recipe) -> np.ndarray:
    """Target mass in strata-table order. Parent products store sums after pattern tilting."""
    config = recipe.manifest.configuration or {}
    if config.get(WATER_YEAR_CELLS) and config.get("source") == "stochastics.sst.parent-events":
        # Use the full-support boundaries saved in the product, even for previously serialized recipes.
        ends = np.asarray(config["product"]["parent_probability_ends"], dtype=np.float64)
        return np.diff(np.r_[0.0, ends])[recipe.strata["stratum_id"]]
    return np.asarray(recipe.strata["mass"], dtype=np.float64)


def _require_source_recipe(recipe: Recipe) -> None:
    """Routing views substitute weights or year ids. Only the source defines the estimator."""
    if ((recipe.manifest.configuration or {}).get("importance") or {}).get("recipe_fingerprint"):
        _fail("Use the source recipe for estimation. Join routed responses to its events by event_index.")


def lay_cells(recipe: Recipe, *, water_years: Sequence[int], pseudo_years: int = 1,
              allocation: Sequence[float] | None = None, replace_years: bool = False) -> Recipe:
    """Return the recipe with its events spread over enumerated water-year cells and pseudo-years.

    Parameters
    ----------
    recipe : Recipe
        A materialized ``PointEstimate`` recipe without synthetic years, of independent rows: an ``iid-event`` recipe
        (one stratum, likelihood ratios in ``log_weight``) or a fixed-quota recipe (strata in ``stratum_id``,
        relative weights in ``weight`` or ``raw_weight``). With ``replace_years`` also one laid over years whose scope is
        one of ``REPLACEABLE_SCOPES``.
    water_years : sequence of int
        The record water year of each cell, distinct (for example ``record_water_years(record)``).
    pseudo_years : int, default 1
        The pseudo-years ``M`` of each cell; each shares one draw of every per-year quantity added later.
    allocation : sequence of float, optional
        Each cell's share of every stratum's events, positive and summing to one (equal by default). It sets the
        sampling effort only: every cell keeps its target mass ``1 / C``.
    replace_years : bool, default False
        Replace the synthetic years of an ``iid-event`` or ``fixed-quota-annual`` recipe by the cells. The rows keep
        their order and every other column; an ``iid-event`` recipe's rows are dealt as one stratum (its
        ``stratum_id`` is a drawn bin, not a quota), and the replaced layout's year count and ``year_id`` digest are
        recorded (``replaced_years``).

    Returns
    -------
    Recipe
        The recipe with ``year_id = c * M + m``, ``counts.synthetic_years = C * M`` and
        ``configuration.water_year_cells``.

    Raises
    ------
    TypeError
        If ``recipe`` is not a ``Recipe``.
    RecipeValidationError
        With code ``cell-layout`` for a recipe of several realizations, one already laid over years (over cells,
        or without ``replace_years``, or of a scope whose years cannot be replaced), one with initial conditions or
        capacities or resampled weather already attached, or a stratum that leaves a cell fewer than two events in each pseudo-year.
    ValueError
        If the water years, pseudo-year count or allocation are malformed.

    Examples
    --------
    >>> # laid = lay_cells(recipe, water_years=record_water_years(record), pseudo_years=4)
    """
    if not isinstance(recipe, Recipe):
        raise TypeError(f"recipe must be a Recipe; got {type(recipe).__name__}.")
    years = np.asarray(list(water_years))
    if years.ndim != 1 or years.size == 0 or years.dtype.kind not in "iu" or np.unique(years).size != years.size:
        raise ValueError("water_years must be distinct integers, at least one.")
    count = operator.index(pseudo_years)
    if count < 1:
        raise ValueError(f"pseudo_years must be at least 1; got {pseudo_years!r}.")
    cells = years.size
    share = np.full(cells, 1.0 / cells) if allocation is None else np.asarray(allocation, dtype=np.float64)
    if share.shape != (cells,) or not bool(np.all(np.isfinite(share) & (share > 0.0))) \
            or abs(float(share.sum()) - 1.0) > 1e-12:
        raise ValueError(f"allocation must hold {cells} positive shares summing to one: every water year carries "
                         "target mass, so every cell needs events.")
    m = recipe.manifest
    if m.counts.realizations != 1:
        _fail("Cells lay out a single pass; the recipe holds several realizations.")
    config = m.configuration or {}
    if config.get(WATER_YEAR_CELLS):
        _fail("The recipe is already laid over water-year cells.")
    if m.mode != "PointEstimate":
        _fail("Water-year cells require a PointEstimate pass. A predictive mixture needs its knowledge groups "
              "and conditional annual rates.")
    if config.get("temperature", {}).get("date") == "resampled-date":
        _fail("Lay cells before drawing record temperature dates so they belong to the assigned years.")
    if config.get("fragility") or config.get("event_dependence"):
        _fail("Lay cells before attaching initial conditions or fragility capacities. Existing draws would "
              "belong to the wrong years.")
    replaced = None
    events = recipe.events()
    if m.counts.synthetic_years:
        if not replace_years:
            _fail("The recipe is already laid over synthetic years; replace_years=True re-lays the independent rows "
                  f"of a recipe of scope {REPLACEABLE_SCOPES}.")
        if m.weight_scope not in REPLACEABLE_SCOPES:
            _fail(f"The synthetic years of a {m.weight_scope} recipe do not only group independent draws; only "
                  f"{REPLACEABLE_SCOPES} recipes are re-laid.")
        family = (config.get("arrival_model") or {}).get("family")
        if family not in (None, "poisson"):
            _fail(f"The cell event estimator requires Poisson arrivals. Replacing {family} years would "
                  "change the count law.")
        below = config.get("below_threshold_events") or {}
        if int(below.get("events", 0)) > 0:
            # Those events arrive at the rest of the storm rate beside the parent's: one cell rate cannot read both.
            _fail("The Poisson years hold catalog events below the parent threshold, drawn at a rate beside the "
                  "parent's; re-lay a recipe of the zero-event rule, or one whose parent covers the storm rate.")
        source = np.ascontiguousarray(np.asarray(events["year_id"]), dtype="<i8")
        replaced = {"synthetic_years": int(m.counts.synthetic_years),
                    "year_id_sha256": hashlib.sha256(source.tobytes()).hexdigest()}
    strata = (np.zeros(events.rows, dtype=np.int64) if m.weight_scope == "iid-event"
              else np.asarray(events["stratum_id"], dtype=np.int64))
    year_id = np.empty(events.rows, dtype=np.int32)
    streams = m.streams
    rng = None
    order = "in row order"
    if cells * count > 1 and _magnitude_rule(recipe) == "stratified_in_probability":
        rng = generator(m.seeds.master_seed, _LAYOUT_STREAM)
        streams = (*streams, StreamRecord(_LAYOUT_STREAM, m.seeds.stream_layout, "water-year cell assignment"))
        order = f"after a seeded permutation within each stratum ({_LAYOUT_STREAM})"
    for s in np.unique(strata).tolist():
        rows = np.flatnonzero(strata == s)
        quota = _largest_remainder(rows.size, share)
        if bool(np.any(quota < 2 * count)):
            _fail(f"Stratum {s} holds {rows.size} events: every cell needs at least two in each of its "
                  f"{count} pseudo-years.")
        if rng is not None:
            rng.shuffle(rows)
        start = 0
        for c in range(cells):
            members = rows[start:start + quota[c]]
            year_id[members] = c * count + np.arange(members.size) % count
            start += quota[c]
    configuration = {**dict(m.configuration), WATER_YEAR_CELLS: {
        "water_years": [int(y) for y in years], "pseudo_years": count,
        "allocation": [float(a) for a in share],
        "rule": f"each stratum's rows split over the cells by largest remainder of the allocation, {order}; "
                "a cell's rows dealt round-robin over its pseudo-years; year_id = cell * pseudo_years + pseudo-year",
        **({"replaced_years": replaced} if replaced is not None else {})}}
    manifest = replace(m, counts=replace(m.counts, synthetic_years=cells * count), streams=streams,
                       configuration=configuration, chunks=(), members={})
    return recipe._with_events(manifest, {**{name: events[name] for name in events.names}, "year_id": year_id})


def cell_years(recipe: Recipe) -> np.ndarray:
    """Return the record water year of each pseudo-year of a cell-laid recipe (``add_initial_conditions``).

    Parameters
    ----------
    recipe : Recipe
        A recipe laid by ``lay_cells``.

    Returns
    -------
    numpy.ndarray
        ``int64`` water years, one per pseudo-year.

    Raises
    ------
    RecipeValidationError
        If the recipe is not laid over cells.
    """
    block = _block(recipe)
    return np.repeat(np.asarray(block["water_years"], dtype=np.int64), int(block["pseudo_years"]))


ORDINARY_DESIGNS = ("sst-uniform", "sst-site-mixture", "sst-parametric")
"""The designs whose recipes carry exact likelihood ratios (``raw_weight`` or ``log_weight``), as the ordinary cell
estimator needs, except when a fixed-quota magnitude proposal also needs a self-normalized density correction."""


def cell_inputs(recipe: Recipe, *, normalization: str = "self-normalized") -> dict[str, Any]:
    """Return the cell estimator's sampling inputs read from a cell-laid recipe.

    Each pseudo-year is an estimator cell of mass ``1 / (C M)``; the pseudo-years of one water year form a Monte
    Carlo group (their per-year draws are exchangeable). Fixed quotas use the design masses in the strata table.
    A self-normalized magnitude proposal needs the combined event weight within each stratum. Its conditional
    pattern ratio alone cannot be used for ordinary estimation. Other ordinary designs carry exact likelihood
    ratios in ``raw_weight``. An ``iid-event`` recipe has one stratum with ratios ``exp(log_weight)``.

    Parameters
    ----------
    recipe : Recipe
        A recipe laid by ``lay_cells``.
    normalization : {"self-normalized", "ordinary"}, default "self-normalized"
        The within-stratum estimator the inputs are for (``stochastics.sampling.cells.estimate_cells``).

    Returns
    -------
    dict
        ``cells``, ``strata``, ``weights``, ``stratum_masses``, ``cell_masses``, ``groups`` and
        ``normalization``, the keyword arguments of ``stochastics.sampling.cells.estimate_cells`` other than the
        values, levels, rate and law.

    Raises
    ------
    RecipeValidationError
        If the recipe is not a ``PointEstimate`` pass laid over cells, its weight scope is not supported, or the ordinary estimator is asked of
        a design whose weights are not exact likelihood ratios.
    ValueError
        If the normalization is unknown.
    """
    from stochastics.sampling.cells import NORMALIZATIONS, _relative_weights  # noqa: PLC0415  (kept out of the import cycle)

    if normalization not in NORMALIZATIONS:
        raise ValueError(f"normalization must be one of {NORMALIZATIONS}; got {normalization!r}.")
    ordinary = normalization == "ordinary"
    _require_source_recipe(recipe)
    if recipe.manifest.mode != "PointEstimate":
        _fail("Cell inputs require a PointEstimate pass. Use predictive assembly for grouped rates.")
    scope = recipe.manifest.weight_scope
    tilted = _self_normalized_magnitude(recipe)
    if ordinary and (recipe.manifest.design not in ORDINARY_DESIGNS or tilted):
        _fail(f"The ordinary estimator needs exact likelihood ratios for the full draw. This {recipe.manifest.design} "
              "recipe carries relative weights. Use self-normalized estimation.")
    block = _block(recipe)
    count, cells = int(block["pseudo_years"]), len(block["water_years"])
    events = recipe.events()
    pseudo = np.asarray(events["year_id"], dtype=np.int64)
    if scope.startswith("fixed-quota"):
        strata = np.asarray(events["stratum_id"], dtype=np.int64)
        labels, strata = np.unique(strata, return_inverse=True)
        if ordinary and "raw_weight" not in events.names:
            _fail("The ordinary estimator needs exact likelihood ratios in raw_weight. This product only "
                  "supplies integration weights. Use self-normalized estimation.")
        weight = np.asarray(events["weight"], dtype=np.float64)
        if recipe.strata.rows:
            table = recipe.strata.columns
            lookup = dict(zip(np.asarray(table["stratum_id"]).tolist(), _stratum_masses(recipe).tolist()))
            absent = [int(k) for k in labels.tolist() if int(k) not in lookup]
            if absent:
                _fail(f"The recipe's events name strata {absent[:5]} that its strata table does not hold; the "
                      "cell estimator reads each stratum's mass from that table.")
            masses = np.array([lookup[int(k)] for k in labels.tolist()], dtype=np.float64)
        else:
            masses = np.array([weight[strata == k].sum() for k in range(labels.size)])
        masses = masses / masses.sum()
        # A pattern ratio omits the within-bin density correction. The constant bin multiplier of
        # the combined weight cancels in each self-normalized cell/stratum estimate.
        raw = weight if tilted or "raw_weight" not in events.names else np.asarray(events["raw_weight"], dtype=np.float64)
    elif scope == "iid-event":
        strata = np.zeros(events.rows, dtype=np.int64)
        masses = np.ones(1)
        logs = np.asarray(events["log_weight"], dtype=np.float64)
        raw = np.exp(logs) if ordinary else _relative_weights(logs, pseudo, strata)
    else:
        _fail(f"The cell estimator reads fixed-quota and iid-event recipes; the weight scope is {scope!r}.")
    cell_masses = np.full(cells * count, 1.0 / (cells * count))
    return {"cells": pseudo, "strata": strata.astype(np.int64), "weights": raw, "stratum_masses": masses,
            "cell_masses": cell_masses, "groups": np.repeat(np.arange(cells, dtype=np.int64), count),
            "normalization": normalization}


def _block(recipe: Recipe) -> dict[str, Any]:
    """Return the cell layout's configuration block, or refuse."""
    block = (recipe.manifest.configuration or {}).get(WATER_YEAR_CELLS)
    if not block:
        _fail("The recipe is not laid over water-year cells (lay_cells).")
    return block


def _largest_remainder(total: int, share: np.ndarray) -> np.ndarray:
    """Return integer counts summing to ``total`` in proportion to ``share`` (largest remainder, ties by index)."""
    exact = total * share
    counts = np.floor(exact).astype(np.int64)
    order = np.argsort(-(exact - counts), kind="stable")
    counts[order[:total - int(counts.sum())]] += 1
    return counts
