"""Small recipes and event logs shared by the recipe and response tests."""

from __future__ import annotations

from typing import Any

import numpy as np

from stochastics.recipe import (
    ChainTable,
    ForcingUnitTable,
    GridDeclaration,
    PatternSummaryTable,
    RandomSlotTable,
    RealizationTable,
    Recipe,
    RecipeCounts,
    RecipeManifest,
    SeedDeclaration,
    StrataTable,
)
from stochastics.recipe.views import anchor_ticks

FINGERPRINT = "96cd0cf2e415d08c6b9606352d500c4fc01e54ae287c0e7afd013a0db8a15cee"
"""A catalog fingerprint for synthetic storm-transposition fixtures."""

STORM_DATES = ["2001-06-01T12:00:00", "2005-07-02T00:00:00", "2010-09-03T06:00:00"]
"""Storm dates of the synthetic three-storm catalog."""

GRID = GridDeclaration(time_step_hours=1.0, window_steps=72, critical_duration_hours=24.0)
"""The model grid of the fixtures."""

POOL_SLOT = "StartingPool:3f0c9a11d2e4b5a6978877665544332211009988776655443322110099887766#0"
"""A model-held starting-pool slot with a content token."""


def manifest(**overrides: Any) -> RecipeManifest:
    """A Mode 2 point-estimate manifest; keyword arguments replace fields."""
    fields: dict[str, Any] = dict(
        design="rainfall-frequency", mode="PointEstimate", weight_scope="fixed-quota-event",
        normalization="self-normalized-within-stratum", counts=RecipeCounts(1, 6, 2, 3), grid=GRID,
        seeds=SeedDeclaration("stochastics-single-pass-v1", master_seed=12345), generator="stochastics",
        generator_version="0.3.0", configuration={"within_bin_rule": "UniformInVariate", "bins": 2},
        inputs={"grid_fingerprint": GRID.fingerprint})
    fields.update(overrides)
    return RecipeManifest(**fields)


def patterns(count: int = 2) -> PatternSummaryTable:
    """Pattern summaries of ``count`` storm patterns."""
    return PatternSummaryTable({
        "pattern_id": np.arange(count, dtype=np.int32), "pattern_key": [f"p{i}" for i in range(count)],
        "kind": ["storm"] * count, "weight": np.ones(count), "eligible_months": np.ones((count, 12), dtype=bool),
        "peak_value": np.linspace(2.0, 3.0, count), "peak_start_step": np.arange(count, dtype=np.int32) + 3,
        "value_unit": ["in"] * count, "content_hash": [f"{i:064x}" for i in range(count)]})


def slots() -> RandomSlotTable:
    """One event-cadence starting-pool uniform slot."""
    return RandomSlotTable({"slot": [POOL_SLOT], "kind": ["uniform"], "cadence": ["event"], "group": [None],
                            "row_count": np.array([-1], dtype=np.int32), "row_weights": [np.zeros(0)]})


def units() -> ForcingUnitTable:
    """Two sub-basins (one with a polygon) and a source."""
    return ForcingUnitTable({
        "unit_id": ["a1", "b2", "s3"], "name": ["Upper", "Lower", "Inflow"],
        "kind": ["subbasin", "subbasin", "source"], "area": np.array([30.0, 70.0, np.nan]),
        "area_fraction": np.array([0.3, 0.7, np.nan]), "geometry": [b"\x01\x03\x00\x00\x00", None, None],
        "crs": ["EPSG:5070", None, None], "declared_order": np.arange(3, dtype=np.int32)})


def mode2_events() -> dict[str, Any]:
    """Six Mode 2 events in two bins (weights 0.8 and 0.2), the second one an analytic skip."""
    n = 6
    months = np.array([6, 6, 7, 8, 8, 9], dtype=np.int8)
    return {
        "event_index": np.arange(n), "realization_id": np.zeros(n, dtype=np.int32),
        "event_in_realization": np.arange(n, dtype=np.int32), "stratum_id": np.array([0, 0, 0, 1, 1, 1]),
        "weight": np.array([0.8, 0.8, 0.8, 0.2, 0.2, 0.2]) / 3.0, "log_weight": np.zeros(n),
        "status": np.array([0, 1, 0, 0, 0, 0], dtype=np.int8), "month": months,
        "event_start": anchor_ticks(GRID, months), "year_id": np.full(n, -1), "block_id": np.full(n, -1),
        "draw_id": [None] * n, "nonexceedance": np.array([0.1, 0.2, 0.5, 0.9, 0.95, 0.99]),
        "magnitude": np.array([1.0, 1.5, 2.0, 4.0, 5.0, 7.0]), "areal_factor": np.full(n, 0.9),
        "target": np.array([0.9, 1.35, 1.8, 3.6, 4.5, 6.3]), "pattern_id": np.array([0, 1, 0, 1, 0, 1]),
        "scale_factor": np.array([0.45, 0.45, 0.9, 1.2, 2.25, 2.1]),
        f"u__{POOL_SLOT}": np.array([0.11, 0.52, 0.33, 0.74, 0.95, 0.06]),
    }


def mode2_strata() -> StrataTable:
    """The strata of ``mode2_events``."""
    return StrataTable({"realization_id": [0, 0], "stratum_id": [0, 1], "mass": [0.8, 0.2], "events": [3, 3]})


def mode2_recipe(**manifest_overrides: Any) -> Recipe:
    """A complete Mode 2 recipe with patterns, units and a pool slot."""
    return Recipe.build(manifest(**manifest_overrides), mode2_events(), strata=mode2_strata(), patterns=patterns(),
                        units=units(), slots=slots(), strata_per_chunk=1)


def full_uncertainty_recipe(realizations: int = 3, events: int = 4) -> Recipe:
    """A FullUncertainty Mode 2 recipe: one bin per realization, a realization-cadence percentile slot and a
    record-variant chain per realization."""
    R, E = realizations, events
    n = R * E
    r = np.repeat(np.arange(R, dtype=np.int32), E)
    e = np.tile(np.arange(E, dtype=np.int32), R)
    months = np.full(n, 5, dtype=np.int8)
    rng = np.random.default_rng(3)
    columns = {
        "event_index": r.astype(np.int64) * E + e, "realization_id": r, "event_in_realization": e,
        "stratum_id": np.zeros(n, dtype=np.int32), "weight": np.full(n, 1.0 / E), "log_weight": np.zeros(n),
        "status": np.zeros(n, dtype=np.int8), "month": months, "event_start": anchor_ticks(GRID, months),
        "year_id": np.full(n, -1), "block_id": np.full(n, -1), "draw_id": [None] * n,
        "nonexceedance": rng.uniform(size=n), "magnitude": rng.uniform(1, 5, n), "areal_factor": np.ones(n),
        "target": rng.uniform(1, 5, n), "pattern_id": np.zeros(n, dtype=np.int32),
        "scale_factor": rng.uniform(0.5, 2, n), "chain__secondary:abc": np.repeat(np.arange(R, dtype=np.int64), E),
    }
    slot_table = RandomSlotTable({"slot": ["Parameters"], "kind": ["percentile"], "cadence": ["realization"],
                                  "group": [None], "row_count": np.array([-1], dtype=np.int32),
                                  "row_weights": [np.zeros(0)]})
    realization_table = RealizationTable({
        "realization_id": np.arange(R, dtype=np.int32), "curve_row": np.arange(R, dtype=np.int32),
        "areal_factor": np.linspace(0.8, 0.9, R), "seasonality": np.full((R, 12), 1.0 / 12.0),
        "rate_scale": np.ones(R), "lambda_basin": np.full(R, np.nan), "multiplicities_ref": np.full(R, -1),
        "variant__gage-1": np.arange(R, dtype=np.int64) + R, "pct__Parameters": np.linspace(0.1, 0.9, R)})
    chains = ChainTable.from_csr(np.arange(2 * R), np.arange(0, 6 * R + 1, 3), np.arange(6 * R) % 7)
    strata = StrataTable({"realization_id": np.arange(R), "stratum_id": np.zeros(R, dtype=np.int32),
                          "mass": np.ones(R), "events": np.full(R, E)})
    full = manifest(mode="FullUncertainty", counts=RecipeCounts(R, E, 1, E),
                    seeds=SeedDeclaration("stochastics-full-uncertainty-v1", master_seed=777))
    return Recipe.build(full, columns, realizations=realization_table, strata=strata, chains=chains,
                        patterns=patterns(1), slots=slot_table, realizations_per_chunk=2)


def sst_log(rows: int = 6, realizations: int = 1) -> dict[str, Any]:
    """A synthetic storm-transposition event log with repeated draws, as ``event_log_to_arrays`` exports it."""
    rng = np.random.default_rng(11)
    per = rows // realizations
    return {
        "realization_indices": np.repeat(np.arange(realizations, dtype=np.int32), per),
        "event_indices": np.tile(np.arange(per, dtype=np.int32), realizations),
        "bin_indices": np.zeros(rows, dtype=np.int32),
        "months": np.full(rows, 6, dtype=np.int32),
        "storm_indices": np.array([0, 1, 0, 2, 1, 0], dtype=np.int32)[:rows],
        "placement_indices": np.array([5, 9, 5, 14, 9, 7], dtype=np.int32)[:rows],
        "multipliers": np.ones(rows, dtype=np.float64),
        "raw_weights": np.ones(rows, dtype=np.float64),
        "weights": np.full(rows, 1.0 / per, dtype=np.float64),
        "basin_average_depths": np.array([3.0, 5.0, 3.0, 9.0, 5.0, 1.0])[:rows],
        "skipped": np.zeros(rows, dtype=bool),
        "failed": np.zeros(rows, dtype=bool),
        "target_element_names": ["Outlet", "Confluence"],
        "target_output_types": ["Outflow", "Outflow"],
        "outcomes": [rng.uniform(100.0, 900.0, size=rows), rng.uniform(50.0, 400.0, size=rows)],
    }
