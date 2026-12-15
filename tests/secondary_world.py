"""Hand-built primary recipes and secondary inputs for the secondary-source tests.

The primary recipes carry only what the secondary decisions read (the non-exceedance probability, the month, the
event start and the status) plus the placeholder magnitude and pattern columns a volume-frequency recipe requires.
"""

from __future__ import annotations

from datetime import datetime

import numpy as np

from stochastics.identity import dotnet_ticks
from stochastics.recipe import (
    GridDeclaration,
    PatternSummaryTable,
    RealizationTable,
    Recipe,
    RecipeCounts,
    RecipeManifest,
    SeedDeclaration,
)

TICKS_PER_DAY = 864_000_000_000


def anchor_ticks(months: np.ndarray, year: int = 2001, day: int = 15) -> np.ndarray:
    """Return the event-window start of each month (the anchor date)."""
    table = np.array([dotnet_ticks(datetime(year, m, day)) for m in range(1, 13)], dtype=np.int64)
    return table[np.asarray(months, dtype=np.int64) - 1]


def hydrograph_patterns(weights: np.ndarray, eligible: np.ndarray, peaks: np.ndarray, starts: np.ndarray,
                        unit: str = "cfs") -> PatternSummaryTable:
    """Return hydrograph pattern summaries (content hashes are labels of the row)."""
    import hashlib

    rows = len(weights)
    return PatternSummaryTable({
        "pattern_id": np.arange(rows, dtype=np.int32), "pattern_key": [f"pattern{i}" for i in range(rows)],
        "kind": ["hydrograph"] * rows, "weight": np.asarray(weights, dtype=np.float64),
        "eligible_months": np.asarray(eligible, dtype=bool), "peak_value": np.asarray(peaks, dtype=np.float64),
        "peak_start_step": np.asarray(starts, dtype=np.int32), "value_unit": [unit] * rows,
        "content_hash": [hashlib.sha256(f"pattern{i}".encode()).hexdigest() for i in range(rows)],
    })


def primary_recipe(*, probabilities: np.ndarray, months: np.ndarray, skipped: np.ndarray, mode: str,
                   grid: GridDeclaration, patterns: PatternSummaryTable, master_seed: int,
                   design: str = "volume-frequency", ku_group: np.ndarray | None = None) -> Recipe:
    """Return a hand-built primary recipe of ``probabilities`` shaped (realizations, events)."""
    p = np.atleast_2d(np.asarray(probabilities, dtype=np.float64))
    realizations, events = p.shape
    n = realizations * events
    month = np.asarray(months, dtype=np.int64).reshape(n)
    status = np.where(np.asarray(skipped, dtype=bool).reshape(n), 1, 0).astype(np.int8)
    columns = {
        "event_index": np.arange(n, dtype=np.int64),
        "realization_id": np.repeat(np.arange(realizations, dtype=np.int32), events),
        "event_in_realization": np.tile(np.arange(events, dtype=np.int32), realizations),
        "stratum_id": np.full(n, -1, dtype=np.int32), "weight": np.full(n, 1.0 / events),
        "log_weight": np.zeros(n), "status": status, "month": month.astype(np.int8),
        "event_start": anchor_ticks(month), "year_id": np.full(n, -1, dtype=np.int32),
        "block_id": np.full(n, -1, dtype=np.int32), "draw_id": [None] * n,
        "nonexceedance": p.reshape(n), "magnitude": np.ones(n), "areal_factor": np.ones(n), "target": np.ones(n),
        "pattern_id": np.zeros(n, dtype=np.int32), "scale_factor": np.ones(n),
    }
    if ku_group is not None:
        columns["ku_group"] = np.asarray(ku_group, dtype=np.int32)
    layout = "stochastics-full-uncertainty-v1" if mode == "FullUncertainty" else "stochastics-single-pass-v1"
    manifest = RecipeManifest(design, mode, "fixed-quota-event", "unnormalized", RecipeCounts(realizations, events),
                              grid, SeedDeclaration(layout, master_seed=master_seed), "stochastics", "test")
    realization_table = None
    if mode == "FullUncertainty":
        realization_table = RealizationTable({
            "realization_id": np.arange(realizations, dtype=np.int32),
            "curve_row": np.full(realizations, -1, dtype=np.int32), "areal_factor": np.ones(realizations),
            "seasonality": np.zeros((realizations, 12)), "rate_scale": np.ones(realizations),
            "lambda_basin": np.full(realizations, np.nan),
            "multiplicities_ref": np.full(realizations, -1, dtype=np.int64)})
    return Recipe.build(manifest, columns, realizations=realization_table, patterns=patterns)
