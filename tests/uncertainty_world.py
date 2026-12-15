"""The complete-year world of the uncertainty tests, built from ``fixtures/inputs/uncertainty.json``.

The fixture holds the record-count
catalog and its calibrated twin (rate 2.75), each with its observation history (complete years declared with
the fixture's source, support, evidence and selection threshold; the gap year unobserved), the critical-duration
depth table over the basin and domain masks, and the exact curves in ``"mm"``; plus the fixed-threshold parent's
magnitudes and threshold. ``atom_curve`` is a one-cell world.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime
from functools import lru_cache

import numpy as np
from inputs import FIXTURES_ROOT

from stochastics.catalog.catalog import StormCatalog
from stochastics.catalog.observation import CatalogObservationHistory, CatalogObservationYear
from stochastics.catalog.storm import CatalogStorm
from stochastics.geometry import CellWeightMask, Grid, valid_placements
from stochastics.transposition.depth_table import TranspositionDepthTable
from stochastics.transposition.kernels import ResponseKernels
from stochastics.uncertainty.exact_curve import ExactRainfallFrequencyCurve

FIXTURE = FIXTURES_ROOT / "uncertainty.json"
SERRA_ANCHORS = FIXTURES_ROOT / "sst-forcing-uq" / "serra_anchors.txt"


@dataclass(frozen=True)
class CompleteYearWorld:
    """The exporter's ``CompleteYearFixture``."""

    catalog: StormCatalog
    calibrated: StormCatalog
    history: CatalogObservationHistory
    curve: ExactRainfallFrequencyCurve
    calibrated_curve: ExactRainfallFrequencyCurve
    magnitudes: np.ndarray
    threshold: float
    source_identity: str
    fixture: dict


def _mask(grid: Grid, element: dict) -> CellWeightMask:
    """Build a mask as the exporter's ``ReadMask`` does."""
    return CellWeightMask(grid, element["cell_indices"], element["weights"], element["total_area"])


def history_for(catalog: StormCatalog, fixture: dict) -> CatalogObservationHistory:
    """Declare the fixture's years for a catalog (complete years carry the selection threshold)."""
    years = []
    for row in fixture["years"]:
        if row["coverage"] == "Complete":
            years.append(CatalogObservationYear(row["year"], "complete", fixture["source_identity"],
                                                fixture["spatial_support_fingerprint"], fixture["validity_evidence"],
                                                selection_threshold=fixture["selection_threshold"]))
        else:
            years.append(CatalogObservationYear(row["year"], row["coverage"], fixture["source_identity"],
                                                fixture["spatial_support_fingerprint"], fixture["validity_evidence"]))
    return CatalogObservationHistory(catalog, years)


@lru_cache(maxsize=1)
def complete_year_world() -> CompleteYearWorld:
    """Return the complete-year world (built once per session)."""
    fixture = json.loads(FIXTURE.read_text(encoding="utf-8"))
    g = fixture["grid"]
    grid = Grid(g["origin_x"], g["origin_y"], g["cell_width"], g["cell_height"], rows=g["rows"], columns=g["columns"],
                crs=g["crs"])
    storms = []
    for s in fixture["storms"]:
        block = np.array(s["block"], dtype=np.float32).reshape(s["steps"], s["footprint_rows"], s["footprint_columns"])
        storms.append(CatalogStorm(block, s["footprint_row"], s["footprint_column"], s["step_hours"],
                                   datetime.strptime(s["storm_date"], "%Y-%m-%dT%H:%M:%S"), s["source_row"],
                                   s["source_column"], s["source_basin_average_depth"], s["exposure_years"]))
    record, duration, separation = fixture["record_years"], fixture["duration_hours"], fixture["time_separation_hours"]
    catalog = StormCatalog(grid, storms, record, duration, separation)
    calibrated = StormCatalog(grid, storms, record, duration, separation, arrival_rate=fixture["calibrated_rate"],
                              arrival_rate_source="calibrated")
    basin, domain = _mask(grid, fixture["basin"]), _mask(grid, fixture["domain"])
    hours = fixture["critical_duration_hours"]

    def curve(bound: StormCatalog) -> ExactRainfallFrequencyCurve:
        kernels = ResponseKernels(bound, basin, valid_placements(basin, domain)).prepare()
        return ExactRainfallFrequencyCurve(TranspositionDepthTable.create(kernels, hours), "mm",
                                           history_for(bound, fixture))

    return CompleteYearWorld(catalog, calibrated, history_for(catalog, fixture), curve(catalog), curve(calibrated),
                             np.array(fixture["parent_magnitudes"], dtype=np.float64), float(fixture["parent_threshold"]),
                             fixture["source_identity"], fixture)


def atom_curve(depths: list[float], masses: list[float], rate: float) -> ExactRainfallFrequencyCurve:
    """Return the exporter's atom curve: one 1-by-1 one-step storm per atom (float32 depth, exposure 1/mass)."""
    grid = Grid(0.0, 0.0, 1.0, 1.0, rows=1, columns=1, crs="TEST")
    storms = [CatalogStorm(np.array([[[d]]], dtype=np.float32), 0, 0, 1.0, datetime(2000 + i, 1, 1), 0, 0,
                           float(np.float32(d)), 1.0 / masses[i]) for i, d in enumerate(depths)]
    catalog = StormCatalog(grid, storms, 45.0, 1.0, 1.0, arrival_rate=rate, arrival_rate_source="calibrated")
    mask = CellWeightMask(grid, [0], [1.0], 1.0)
    kernels = ResponseKernels(catalog, mask, valid_placements(mask, mask)).prepare()
    return ExactRainfallFrequencyCurve(TranspositionDepthTable.create(kernels), "in")
