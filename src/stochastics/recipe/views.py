"""Views of a recipe in the older exchange forms, and recipes built from an exported event log.

The event recipe carries every decision the event manifest (contracts Section 10) and the storm-transposition
sampling products (Section 28) carry, so both remain derivable from a recipe:

- ``to_event_manifest`` derives the Section 10 manifest table and metadata of one realization of a
  storm-transposition recipe. It hands the recipe's columns to ``stochastics.results.manifest_from_event_log``,
  so the folding of repeated draws and the annual AEP arithmetic exist once, and the view of a recipe captured
  from an event log equals the manifest built from that log, byte for byte when written.
- ``recipe_from_sst_event_log`` builds a recipe from the event log a storm-transposition run exports:
  the capture path for models that write event logs rather than recipes.
- ``recipe_from_sst_product`` and ``to_sst_product`` convert between a recipe and the arrays of a Section 28
  product (``stochastics.sst.events``, ``.annual-maxima`` and ``.parent-events``): the product's identity, depth,
  weight and probability columns map onto recipe columns, its remaining columns travel as ``diag__`` columns, and
  its manifest travels in the recipe configuration, so the round trip returns identical arrays and metadata.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from datetime import datetime
from typing import Any

import numpy as np
import pyarrow as pa

from stochastics.identity import dotnet_ticks
from stochastics.recipe.model import (
    GridDeclaration,
    RealizationTable,
    Recipe,
    RecipeChunk,
    RecipeCounts,
    RecipeManifest,
    RecipeValidationError,
    SeedDeclaration,
    StrataTable,
    StreamRecord,
    draw_ids,
)
from stochastics.recipe.schema import EventStatus

__all__ = [
    "MANIFEST_VIEW_DESIGNS",
    "SST_PRODUCT_DESIGNS",
    "anchor_ticks",
    "recipe_from_sst_event_log",
    "recipe_from_sst_product",
    "to_event_manifest",
    "to_sst_product",
]

MANIFEST_VIEW_DESIGNS: dict[str, str] = {"sst-uniform": "uniform-mc", "sst-enumerated-depth": "stratified-is",
                                         "sst-parametric": "stratified-is"}
"""The Section 10 design label of each recipe design that has a manifest view (overridable per call)."""

SST_PRODUCT_DESIGNS: dict[str, str] = {"stochastics.sst.events": "sst-iid",
                                       "stochastics.sst.annual-maxima": "sst-annual-maxima",
                                       "stochastics.sst.parent-events": "sst-parametric"}
"""The recipe design of each Section 28 product contract."""

_PRODUCT_MAP: dict[str, dict[str, str]] = {
    "stochastics.sst.events": {
        "pair_index": "pair_index", "storm_index": "storm_index", "placement_index": "placement_index",
        "band_index": "stratum_id", "catalog_depth": "basin_average_depth", "target_depth": "target",
        "multiplier": "multiplier", "event_likelihood_ratio": "weight",
        "log_event_likelihood_ratio": "log_weight"},
    "stochastics.sst.annual-maxima": {
        "pair_index": "pair_index", "storm_index": "storm_index", "placement_index": "placement_index",
        "band_index": "stratum_id", "catalog_depth": "basin_average_depth", "target_depth": "target",
        "multiplier": "multiplier", "annual_cdf_probability": "nonexceedance",
        "annual_likelihood_ratio": "weight", "log_annual_likelihood_ratio": "log_weight"},
    "stochastics.sst.parent-events": {
        "pair_index": "pair_index", "storm_index": "storm_index", "placement_index": "placement_index",
        "parent_bin": "stratum_id", "catalog_depth": "basin_average_depth", "target_depth": "target",
        "multiplier": "multiplier", "parent_probability": "nonexceedance", "combined_weight": "weight"},
}
"""Product column to recipe column; unmapped product columns travel as ``diag__<name>``."""

_PRODUCT_ARRAY_DESCRIPTORS = ("arrays", "selected_support")
"""Manifest entries of a product that describe its archive files, not its content."""


def anchor_ticks(grid: GridDeclaration, months: np.ndarray) -> np.ndarray:
    """Return the window start of each event: the anchor date of its month, as naive .NET ticks.

    The frequency recipes start every event window at ``new DateTime(anchor_year, month, anchor_day_of_month)``;
    a month of 0 (a row with no season) maps to 0.

    Parameters
    ----------
    grid : GridDeclaration
        The model grid declaration.
    months : numpy.ndarray
        Months 1 to 12, or 0.

    Returns
    -------
    numpy.ndarray
        The int64 ticks.
    """
    table = np.zeros(13, dtype=np.int64)
    for month in range(1, 13):
        table[month] = dotnet_ticks(datetime(grid.anchor_year, month, grid.anchor_day_of_month))
    return table[np.asarray(months, dtype=np.int64)]


def _log_shape(log: Mapping[str, Any]) -> tuple[int, int, np.ndarray, np.ndarray]:
    """Return R, E and the realization and event indices of an exported log, checking its layout."""
    realizations = np.asarray(log["realization_indices"], dtype=np.int64)
    events = np.asarray(log["event_indices"], dtype=np.int64)
    if len(realizations) == 0:
        raise RecipeValidationError("event-count", "The event log holds no rows.")
    R = int(realizations.max()) + 1
    E = int(events.max()) + 1
    expected = np.arange(R * E)
    if len(realizations) != R * E or not np.array_equal(realizations * E + events, expected):
        raise RecipeValidationError("event-index", "The event log must hold every event of every realization, "
                                                   "realization-major.")
    return R, E, realizations, events


def recipe_from_sst_event_log(
    log: Mapping[str, Any],
    *,
    design: str,
    grid: GridDeclaration,
    catalog_fingerprint: str,
    lambda_basin: float,
    master_seed: int,
    generator: str,
    generator_version: str,
    basin_hit_probability: float = 1.0,
    normalization: str = "unnormalized",
    numerics_version: str | None = None,
    configuration: Mapping[str, Any] | None = None,
    streams: Sequence[StreamRecord] = (),
    realizations_per_chunk: int | None = None,
) -> Recipe:
    """Build a recipe from the event log a storm-transposition run exports.

    Each log row becomes one recipe row at ``event_index = r * E + e``. A skipped row with positive weight is a
    sampled non-exceeding draw (status 2: the minimum basin depth); a skipped row with zero weight is zero mass
    (status 3: an empty bootstrap band); every other row, failed ones included, is routed (a failure belongs to
    the responses). The log's design strata become the strata table (mass = the summed weights, events = the
    rows), the window start is the anchor date of the logged month, and ``draw_id`` is the event-manifest
    identity of the row's storm, placement and multiplier. The canonical content SHA-256 of the event rows is
    recorded in the configuration (``events_sha256``), so recipes captured from different logs never share a
    fingerprint.

    Parameters
    ----------
    log : collections.abc.Mapping
        The exported log (``realization_indices``, ``event_indices``, ``bin_indices``, ``months``,
        ``storm_indices``, ``placement_indices``, ``multipliers``, ``raw_weights``, ``weights``,
        ``basin_average_depths``, ``skipped``, and for the parametric design ``target_basin_average_depths``, the
        event log's ``TargetBasinAverageDepths`` column, which becomes the ``target`` column; other keys are
        ignored).
    design : str
        ``"sst-uniform"``, ``"sst-enumerated-depth"`` or ``"sst-parametric"``.
    grid : GridDeclaration
        The model grid of the run.
    catalog_fingerprint : str
        The bound catalog's content fingerprint.
    lambda_basin : float
        The run's annualizing basin rate.
    master_seed : int
        The run's master seed.
    generator : str
        The producer recorded in the manifest.
    generator_version : str
        The producer's version.
    basin_hit_probability : float, default 1.0
        The thinning probability behind ``lambda_basin``.
    normalization : str, default 'unnormalized'
        The weights' normalization.
    numerics_version : str, optional
        The RMC.Numerics version the run loaded.
    configuration : collections.abc.Mapping, optional
        Additional configuration entries (the run's design serialization, for example).
    streams : collections.abc.Sequence of StreamRecord, optional
        The streams the run drew.
    realizations_per_chunk : int, optional
        Chunk size for a ``FullUncertainty`` log (default 64).

    Returns
    -------
    Recipe
        The validated recipe; ``PointEstimate`` for a one-realization log, ``FullUncertainty`` otherwise.

    Raises
    ------
    RecipeValidationError
        If the log's layout or values violate the recipe contract.
    """
    if design not in MANIFEST_VIEW_DESIGNS:
        raise RecipeValidationError("manifest", f"A storm-transposition event log is captured as one of "
                                                f"{tuple(MANIFEST_VIEW_DESIGNS)}; got {design!r}.")
    R, E, realizations, events = _log_shape(log)
    weights = np.asarray(log["weights"], dtype=np.float64)
    skipped = np.asarray(log["skipped"], dtype=bool)
    status = np.where(skipped, np.where(weights > 0.0, EventStatus.SKIPPED_DRAW, EventStatus.ZERO_MASS),
                      EventStatus.ROUTE).astype(np.int8)
    months = np.asarray(log["months"], dtype=np.int64)
    storms = np.asarray(log["storm_indices"], dtype=np.int32)
    placements = np.asarray(log["placement_indices"], dtype=np.int32)
    multipliers = np.asarray(log["multipliers"], dtype=np.float64)
    strata = np.asarray(log["bin_indices"], dtype=np.int32)
    n = R * E
    chunk = RecipeChunk({
        "event_index": np.arange(n, dtype=np.int64), "realization_id": realizations.astype(np.int32),
        "event_in_realization": events.astype(np.int32), "stratum_id": strata, "weight": weights,
        "log_weight": np.zeros(n), "status": status, "month": months, "event_start": anchor_ticks(grid, months),
        "year_id": np.full(n, -1, dtype=np.int32), "block_id": np.full(n, -1, dtype=np.int32),
        "draw_id": np.array(draw_ids(catalog_fingerprint, storms, placements, multipliers), dtype=object),
        "storm_index": storms, "placement_index": placements, "multiplier": multipliers,
        "raw_weight": np.asarray(log["raw_weights"], dtype=np.float64),
        "basin_average_depth": np.asarray(log["basin_average_depths"], dtype=np.float64),
        # The parametric design's target: the parent magnitude each multiplier was divided from.
        **({"target": np.asarray(log["target_basin_average_depths"], dtype=np.float64)}
           if log.get("target_basin_average_depths") is not None else {}),
    })
    keys = realizations * (2 ** 31) + strata
    unique, first, counts = np.unique(keys, return_index=True, return_counts=True)
    masses = np.zeros(len(unique))
    np.add.at(masses, np.searchsorted(unique, keys), weights)
    strata_table = StrataTable({"realization_id": realizations[first].astype(np.int32),
                                "stratum_id": strata[first], "mass": masses, "events": counts.astype(np.int32)})
    per_stratum = np.unique(counts)
    mode = "PointEstimate" if R == 1 else "FullUncertainty"
    settings = dict(configuration or {})
    settings.update(source="event-log", events_sha256=chunk.content_sha256)
    manifest = RecipeManifest(
        design=design, mode=mode, weight_scope="fixed-quota-event", normalization=normalization,
        counts=RecipeCounts(realizations=R, events_per_realization=E, strata=len(np.unique(strata)),
                            events_per_stratum=int(per_stratum[0]) if len(per_stratum) == 1 else None),
        grid=grid,
        seeds=SeedDeclaration(stream_layout="stochastics-single-pass-v1" if R == 1 else "stochastics-full-uncertainty-v1",
                              master_seed=master_seed),
        generator=generator, generator_version=generator_version, streams=tuple(streams), configuration=settings,
        inputs={"catalog_fingerprint": catalog_fingerprint, "grid_fingerprint": grid.fingerprint},
        annualization={"lambda_basin": float(lambda_basin), "basin_hit_probability": float(basin_hit_probability)},
        numerics_version=numerics_version)
    if R == 1:
        realization_table = RealizationTable.single(lambda_basin=float(lambda_basin))
    else:
        realization_table = RealizationTable({
            "realization_id": np.arange(R, dtype=np.int32), "curve_row": np.full(R, -1, dtype=np.int32),
            "areal_factor": np.ones(R), "seasonality": np.zeros((R, 12)), "rate_scale": np.ones(R),
            "lambda_basin": np.full(R, float(lambda_basin)), "multiplicities_ref": np.full(R, -1, dtype=np.int64)})
    return Recipe.build(manifest, chunk, realizations=realization_table, strata=strata_table,
                        realizations_per_chunk=realizations_per_chunk)


def _realization_rows(recipe: Recipe, realization: int) -> RecipeChunk:
    """Return the event rows of one realization."""
    events = recipe.events()
    rows = events["realization_id"] == realization
    if not rows.any():
        raise RecipeValidationError("event-index", f"The recipe holds no realization {realization}.")
    return events.take(rows)  # type: ignore[return-value]


def to_event_manifest(
    recipe: Recipe,
    *,
    storm_dates: Sequence[str],
    grid_columns: int,
    realization: int = 0,
    design: str | None = None,
    generator: str | None = None,
    generator_version: str | None = None,
) -> tuple[pa.Table, dict[str, Any]]:
    """Derive the event manifest (contracts Section 10) of one realization of a storm-transposition recipe.

    Every row of the realization enters the manifest arithmetic, whatever its status, exactly as every row of an
    exported event log does: repeated draws fold into one row and the annual AEP of each event is
    ``1 - exp(-lambda_basin * G(d))`` under the realization's own weights.

    Parameters
    ----------
    recipe : Recipe
        A materialized recipe of a design in ``MANIFEST_VIEW_DESIGNS``.
    storm_dates : collections.abc.Sequence of str
        ``YYYY-MM-DDTHH:MM:SS`` storm dates by catalog index (the catalog, which the recipe names only by its
        fingerprint, holds them).
    grid_columns : int
        The catalog grid's column count, which decodes flat placements.
    realization : int, default 0
        The realization to view.
    design : str, optional
        The manifest design label; defaults to ``MANIFEST_VIEW_DESIGNS[recipe.manifest.design]``.
    generator : str, optional
        The manifest's generator; defaults to the recipe's.
    generator_version : str, optional
        The manifest's generator version; defaults to the recipe's.

    Returns
    -------
    table : pyarrow.Table
        The manifest table.
    metadata : dict
        The manifest metadata, ready for ``stochastics.gridded.manifest.write_event_manifest``.

    Raises
    ------
    RecipeValidationError
        If the recipe has no manifest view (code ``view``) or holds no such realization.
    """
    from stochastics.results import manifest_from_event_log

    m = recipe.manifest
    if m.design not in MANIFEST_VIEW_DESIGNS or "catalog_fingerprint" not in m.inputs:
        raise RecipeValidationError("view", f"Design {m.design!r} has no event-manifest view; it needs one of "
                                            f"{tuple(MANIFEST_VIEW_DESIGNS)} and a catalog fingerprint.")
    rows = _realization_rows(recipe, realization)
    annualization = m.annualization or {}
    log = {"realization_indices": rows["realization_id"], "storm_indices": rows["storm_index"],
           "placement_indices": rows["placement_index"], "multipliers": rows["multiplier"],
           "weights": rows["weight"], "basin_average_depths": rows["basin_average_depth"],
           "bin_indices": rows["stratum_id"]}
    return manifest_from_event_log(
        log, catalog_fingerprint=str(m.inputs["catalog_fingerprint"]), storm_dates=storm_dates,
        grid_columns=grid_columns, lambda_basin=float(annualization["lambda_basin"]),
        design=design or MANIFEST_VIEW_DESIGNS[m.design], depth_unit=m.grid.depth_unit,
        generator=generator or m.generator, generator_version=generator_version or m.generator_version,
        basin_hit_probability=float(annualization.get("basin_hit_probability", 1.0)))


def recipe_from_sst_product(
    metadata: Mapping[str, Any],
    arrays: Mapping[str, np.ndarray],
    *,
    grid: GridDeclaration,
    master_seed: int,
    generator: str,
    generator_version: str,
) -> Recipe:
    """Build a single-pass recipe from the arrays and manifest of a storm-transposition sampling product.

    One product row becomes one recipe row, in order. The product's identities, depths, weight and probability
    columns map onto recipe columns (``band_index`` or, for parent events, ``parent_bin`` onto ``stratum_id``;
    the likelihood ratio or combined weight onto ``weight``; its logarithm onto ``log_weight``); every other column
    travels as ``diag__<name>``. The month and window start come from the catalog storm date the product's
    manifest records; an empty synthetic year (pair -1) is a sampled non-exceeding draw (status 2) with month 0
    and start 0. Annual products number their rows as synthetic years. Fixed-quota products get a strata table
    whose masses are the summed weights. The product manifest without its archive descriptors, the column order
    and the dtypes travel in the configuration, so ``to_sst_product`` returns identical arrays and metadata.

    Parameters
    ----------
    metadata : collections.abc.Mapping
        The product manifest (``stochastics.sampling.products.read_product``).
    arrays : collections.abc.Mapping
        The product's event arrays.
    grid : GridDeclaration
        The model grid the events will be routed on.
    master_seed : int
        The master seed the product's uniforms came from.
    generator : str
        The producer recorded in the manifest.
    generator_version : str
        The producer's version.

    Returns
    -------
    Recipe
        A ``PointEstimate`` recipe of design ``SST_PRODUCT_DESIGNS[contract]``.

    Raises
    ------
    RecipeValidationError
        If the product contract is not one of ``SST_PRODUCT_DESIGNS`` (code ``view``) or a value violates the
        recipe contract.
    """
    contract = metadata.get("contract")
    if contract not in SST_PRODUCT_DESIGNS:
        raise RecipeValidationError("view", f"No recipe view for product contract {contract!r}.")
    scope = str(metadata["weight_scope"])
    annual = scope in ("annual-maximum", "fixed-quota-annual")
    mapping = dict(_PRODUCT_MAP[contract])
    if contract == "stochastics.sst.parent-events" and not scope.startswith("fixed-quota"):
        mapping[f"log_{'annual' if annual else 'event'}_likelihood_ratio"] = "log_weight"
    values = {name: np.asarray(column) for name, column in arrays.items()}
    n = len(next(iter(values.values())))
    columns: dict[str, Any] = {}
    for name, column in values.items():
        target = mapping.get(name)
        columns[target if target else f"diag__{name}"] = column if target else column.astype(np.float64)
    columns.setdefault("log_weight", np.zeros(n))
    storms = values["storm_index"].astype(np.int64)
    dates = [storm["date"] for storm in metadata["catalog"]["storms"]]
    months = np.array([int(dates[s][5:7]) if s >= 0 else 0 for s in storms.tolist()], dtype=np.int8)
    empty = values["pair_index"] < 0
    columns.update(
        event_index=np.arange(n, dtype=np.int64), realization_id=np.zeros(n, dtype=np.int32),
        event_in_realization=np.arange(n, dtype=np.int32),
        status=np.where(empty, EventStatus.SKIPPED_DRAW, EventStatus.ROUTE).astype(np.int8), month=months,
        event_start=anchor_ticks(grid, months),
        year_id=np.arange(n, dtype=np.int32) if annual else np.full(n, -1, dtype=np.int32),
        block_id=np.full(n, -1, dtype=np.int32), draw_id=np.full(n, None, dtype=object))
    chunk = RecipeChunk(columns)
    strata = None
    if scope.startswith("fixed-quota"):
        ids = chunk["stratum_id"]
        unique, counts = np.unique(ids, return_counts=True)
        masses = np.zeros(len(unique))
        np.add.at(masses, np.searchsorted(unique, ids), chunk["weight"])
        strata = StrataTable({"realization_id": np.zeros(len(unique), dtype=np.int32), "stratum_id": unique,
                              "mass": masses, "events": counts.astype(np.int32)})
    product = {k: v for k, v in metadata.items() if k not in _PRODUCT_ARRAY_DESCRIPTORS}
    manifest = RecipeManifest(
        design=SST_PRODUCT_DESIGNS[contract], mode="PointEstimate", weight_scope=scope,
        normalization="unnormalized",
        counts=RecipeCounts(1, n, 0 if strata is None else strata.rows, None, n if annual else None),
        grid=grid, seeds=SeedDeclaration("stochastics-single-pass-v1", master_seed=master_seed), generator=generator,
        generator_version=generator_version,
        configuration={"source": contract, "product": product, "product_columns": list(values),
                       "product_dtypes": {name: column.dtype.str for name, column in values.items()}},
        inputs={"catalog_fingerprint": metadata["catalog"]["fingerprint"], "grid_fingerprint": grid.fingerprint},
        annualization={"arrival_rate": float(metadata["arrival_rate"])})
    return Recipe.build(manifest, chunk, strata=strata)


def to_sst_product(recipe: Recipe) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    """Derive the manifest and arrays of the storm-transposition sampling product a recipe was built from.

    The inverse of ``recipe_from_sst_product``: the mapped recipe columns and the ``diag__`` columns return to
    their product names, order and dtypes, and the product manifest returns from the recipe configuration.
    Writing a full product directory (with its selected-support archive) stays with the samplers' writers,
    which hold the prepared support.

    Parameters
    ----------
    recipe : Recipe
        A recipe built by ``recipe_from_sst_product``.

    Returns
    -------
    metadata : dict
        The product manifest without its archive descriptors.
    arrays : dict
        The product's event arrays, in the product's column order and dtypes.

    Raises
    ------
    RecipeValidationError
        If the recipe was not built from a sampling product (code ``view``).
    """
    configuration = recipe.manifest.configuration
    contract = configuration.get("source")
    if contract not in SST_PRODUCT_DESIGNS or "product" not in configuration:
        raise RecipeValidationError("view", "The recipe was not built from a storm-transposition sampling product.")
    scope = str(configuration["product"]["weight_scope"])
    mapping = dict(_PRODUCT_MAP[contract])
    if contract == "stochastics.sst.parent-events" and not scope.startswith("fixed-quota"):
        annual = scope in ("annual-maximum", "fixed-quota-annual")
        mapping[f"log_{'annual' if annual else 'event'}_likelihood_ratio"] = "log_weight"
    events = recipe.events()
    arrays: dict[str, np.ndarray] = {}
    for name in configuration["product_columns"]:
        column = mapping.get(name, f"diag__{name}")
        arrays[name] = np.asarray(events[column]).astype(np.dtype(configuration["product_dtypes"][name]))
    return dict(configuration["product"]), arrays
