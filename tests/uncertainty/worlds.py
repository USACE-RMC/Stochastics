"""The complete-year rainfall worlds of the uncertainty pins (test data).

Each world is a pure catalog with its declared observation years, the exact rainfall curve over its depth table,
the storm magnitudes of a fixed-threshold parent and the source identity: the fixture world (record count and
calibrated) of ``uncertainty_world`` and seeded worlds with a declared gap, observed empty years, dry
placements and tied depths (``large=True`` for heavy-tailed magnitudes, so the parent refits are available).
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime

import numpy as np
from uncertainty_world import complete_year_world

from stochastics.catalog.catalog import StormCatalog
from stochastics.catalog.observation import make_observation_history, observation_history_metadata
from stochastics.catalog.storm import CatalogStorm
from stochastics.geometry import CellWeightMask, Grid, valid_placements
from stochastics.transposition.depth_table import TranspositionDepthTable
from stochastics.transposition.kernels import ResponseKernels
from stochastics.uncertainty.exact_curve import ExactRainfallFrequencyCurve

WORLD_NAMES = ("fixture", "fixture-calibrated", "random-1", "random-2-calibrated", "random-3-duration", "random-4",
               "random-5-calibrated-duration", "random-6-large-duration", "random-7-large")
"""The world names, in the order the cross-checks and the pins visit them."""


@dataclass
class PureWorld:
    """One complete-year world."""

    name: str
    catalog: StormCatalog
    records: list[dict]
    hours: float | None
    kernels: ResponseKernels
    curve: ExactRainfallFrequencyCurve
    magnitudes: np.ndarray
    threshold: float
    source: str


def _bind(name: str, catalog: StormCatalog, records: list[dict], basin: CellWeightMask, domain: CellWeightMask,
          hours: float | None, magnitudes: np.ndarray, threshold: float) -> PureWorld:
    """Bind a pure catalog and its year records."""
    kernels = ResponseKernels(catalog, basin, valid_placements(basin, domain)).prepare()
    history = make_observation_history(catalog, records, start_month=1)
    curve = ExactRainfallFrequencyCurve(TranspositionDepthTable.create(kernels, hours), "mm", history)
    return PureWorld(name, catalog, records, hours, kernels, curve, magnitudes, threshold,
                     records[0]["source_identity"])


def _fixture_world(calibrated: bool) -> PureWorld:
    """The fixture world, record-count or calibrated."""
    world = complete_year_world()
    catalog = world.calibrated if calibrated else world.catalog
    records = observation_history_metadata(world.history)["years"]
    grid = catalog.grid
    fixture = world.fixture
    basin = CellWeightMask(grid, fixture["basin"]["cell_indices"], fixture["basin"]["weights"],
                           fixture["basin"]["total_area"])
    domain = CellWeightMask(grid, fixture["domain"]["cell_indices"], fixture["domain"]["weights"],
                            fixture["domain"]["total_area"])
    return _bind("fixture-calibrated" if calibrated else "fixture", catalog, records, basin, domain,
                 fixture["critical_duration_hours"], world.magnitudes, world.threshold)


def _random(seed: int, *, calibrated: bool = False, hours: float | None = None, large: bool = False) -> PureWorld:
    """A seeded complete-year world: a declared gap, observed empty years, dry placements and tied depths."""
    rng = np.random.default_rng(seed)
    complete = int(rng.integers(14, 18)) if large else int(rng.integers(5, 10))
    gap = int(rng.integers(1, complete))
    years = [2000 + i for i in range(complete + 1)]
    complete_years = [y for i, y in enumerate(years) if i != gap]
    grid = Grid(0.0, 0.0, 1.0, 1.0, rows=1, columns=4, crs="UQ-RANDOM")
    storms = []
    storm_count = int(rng.integers(60, 80)) if large else int(rng.integers(5, 14))
    days = {}
    for _ in range(storm_count):
        year = int(rng.choice(complete_years[:-1] if rng.random() < 0.3 else complete_years))
        day = int(rng.integers(1, 300))
        while (year, day) in days:
            day = int(rng.integers(1, 300))
        days[(year, day)] = True
        width = int(rng.integers(2, 4))
        steps = int(rng.integers(1, 4))
        block = ((rng.integers(1, 40, size=(steps, 1, width)) * 0.25) if large
                 else (rng.integers(0, 7, size=(steps, 1, width)) * 0.5)).astype(np.float32)
        start = datetime(year, 1, 1) + (datetime(year, 1, 2) - datetime(year, 1, 1)) * day
        storms.append(CatalogStorm(block, 0, int(rng.integers(0, 4 - width + 1)), 1.0, start, 0, 0,
                                   float(block.sum()), float(complete)))
    storms.sort(key=lambda s: s.storm_date)
    if calibrated:
        catalog = StormCatalog(grid, storms, float(complete), 1.0, 1.0, arrival_rate=float(rng.uniform(0.5, 4.0)),
                               arrival_rate_source="calibrated")
    else:
        catalog = StormCatalog(grid, storms, float(complete), 1.0, 1.0)
    threshold = 2.0
    records = [dict(year=y, coverage="unobserved" if i == gap else "complete", source_identity="archive-v1",
                    spatial_support_fingerprint="mask-v1", validity_evidence="hour-cell audit",
                    **({} if i == gap else {"selection_threshold": 1.0})) for i, y in enumerate(years)]
    basin = CellWeightMask(grid, [0], [1.0], 1.0)
    domain = CellWeightMask(grid, [0, 1, 2, 3], [1.0] * 4, 4.0)
    # Large worlds draw heavy-tailed GPD excesses (shape 0.4), so most refits are unbounded and available.
    magnitudes = (np.round(threshold + 3.0 * ((1 - rng.random(storm_count)) ** -0.4 - 1) / 0.4, 2) if large
                  else np.round(rng.uniform(0.0, 12.0, size=storm_count), 2))
    return _bind(f"random-{seed}", catalog, records, basin, domain, hours, magnitudes, threshold)


def pure_world(name: str) -> PureWorld:
    """Build one world by name (``WORLD_NAMES``)."""
    if name.startswith("fixture"):
        return _fixture_world(name.endswith("calibrated"))
    seed = int(name.split("-")[1])
    return _random(seed, calibrated="calibrated" in name, hours=1.0 if "duration" in name else None,
                   large="large" in name)


def rate_policy(world: PureWorld) -> str:
    """The rate policy the world's provenance allows."""
    return "record_count" if world.catalog.arrival_rate_source == "record_count" else "scale_catalog_rate"


def threshold_grid(world: PureWorld) -> list[float]:
    """Thresholds on and between the support atoms, zero included."""
    support = world.curve.support_depths.tolist()
    mids = [(a + b) / 2 for a, b in zip(support, support[1:], strict=False)]
    return sorted({0.0, *support, *mids, max(support, default=0.0) + 1.0})
