"""Measure what isopercentile normalization changes in the scenario, and write the pins.

``measure(duration_hours, aep)`` runs the unadjusted and the normalized scenario catalog through the
kernels, the exact enumeration, the enumerated-depth stratification, the analyzer's credible-range
diagnostics and the exact arrival-rate calibration, and returns what each produced. ``python effects.py``
(with the package and this directory importable) rewrites ``fixtures/effect_pins.json`` from it; the
pins hold the quantities the normalization changes, with their shortest round-trip text.
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from normalization import scenario as sc  # noqa: E402
from stochastics.catalog.catalog import StormCatalog  # noqa: E402
from stochastics.normalization import normalize_catalog  # noqa: E402
from stochastics.transposition import (  # noqa: E402
    ArrivalRateCalibrator,
    EnumeratedDepthStratification,
    StormTranspositionAnalyzer,
    TranspositionEnumeration,
)
from stochastics.transposition.kernels import ResponseKernels  # noqa: E402

PINS = Path(__file__).resolve().parent / "fixtures" / "effect_pins.json"
"""The pinned changes, one entry per test-matrix case."""

STRATA = (4, 0.4, 0.01)
"""The enumerated-depth stratification: K, the shallow and the deep tail-mass targets."""

ANCHORS = ((20.0, 100.0), (1.3, 4.0))
"""The calibration anchors: return periods in years and basin-average depths in inches."""


def analyzer(catalog: StormCatalog) -> StormTranspositionAnalyzer:
    """Return an analyzer bound to a catalog and the scenario geometry."""
    bound = StormTranspositionAnalyzer(events_per_stratum=500, synthetic_years=500, min_annual_aep=0.01,
                                       max_annual_aep=0.5, aep_grid_nodes=20, prng_seed=20261022)
    bound.bind_storm_catalog(catalog)
    bound.bind_geometry(sc.make_watershed(), sc.make_domain())
    return bound


def run(catalog: StormCatalog) -> dict[str, Any]:
    """Return every quantity of the matrix for one catalog."""
    kernels: ResponseKernels = sc.make_kernels(catalog)
    enumeration = TranspositionEnumeration.enumerate(kernels)
    strata = EnumeratedDepthStratification(enumeration, *STRATA)
    bound = analyzer(catalog)
    diagnostics = bound.compute_diagnostics()
    calibration = ArrivalRateCalibrator(anchor_return_periods=list(ANCHORS[0]),
                                        anchor_depths=list(ANCHORS[1])).calibrate(bound)
    return {"kernels": kernels, "enumeration": enumeration, "strata": strata, "diagnostics": diagnostics,
            "calibration": calibration,
            "depths": [kernels.enumerate_basin_average_depths(j) for j in range(len(catalog.storms))]}


def measure(duration_hours: float, aep: float) -> tuple[dict[str, Any], dict[str, Any]]:
    """Return the runs of the unadjusted and the normalized scenario catalog for one case."""
    catalog = sc.make_catalog()
    normalized = normalize_catalog(catalog, sc.normal_grid(duration_hours, aep), applied_by="stochastics").catalog
    return run(catalog), run(normalized)


def changes(before: dict[str, Any], after: dict[str, Any]) -> dict[str, Any]:
    """Return the pinned summary of what changed between two runs."""
    ratios = np.concatenate([b / a for a, b in zip(before["depths"], after["depths"], strict=True)])
    region = before["kernels"].placement_region
    anchor = sc.GRID.flat_index(region.anchor_row, region.anchor_column)
    home = [abs(after["kernels"].basin_average_depth(j, anchor, 1.0) / before["kernels"].basin_average_depth(
        j, anchor, 1.0) - 1.0) for j in range(len(sc.STORMS))]
    summary: dict[str, Any] = {
        "pair_depth_ratio_min": float(ratios.min()),
        "pair_depth_ratio_max": float(ratios.max()),
        "home_placement_relative_change_max": max(home),
        "normalized_sorted_depths_sha256": hashlib.sha256(after["enumeration"].sorted_depths.tobytes()).hexdigest(),
    }
    for label, run_ in (("before", before), ("after", after)):
        strata, diagnostics = run_["strata"], run_["diagnostics"]
        summary[label] = {
            "max_depth": float(run_["enumeration"].max_depth),
            "c_geom": float(diagnostics.c_geom_empirical),
            "c_geom_storm": int(diagnostics.c_geom_storm_index),
            "c_geom_placement": int(diagnostics.c_geom_placement_index),
            "strata_boundaries": [float(v) for v in strata.realized_boundaries],
            "strata_pair_counts": [int(v) for v in strata.stratum_pair_counts],
            "strata_masses": [float(v) for v in strata.stratum_masses],
            "calibrated_rate": float(run_["calibration"].calibrated_rate),
            "anchor_severities": [float(v) for v in run_["calibration"].anchor_severities],
        }
    return summary


def case_key(duration_hours: float, aep: float) -> str:
    """Return the pins key of a case."""
    return f"{duration_hours:g}h-aep{aep:g}"


def main() -> None:
    """Rewrite the pins from the current package."""
    pins = {case_key(d, p): changes(*measure(d, p)) for d, p in sc.MATRIX}
    PINS.parent.mkdir(parents=True, exist_ok=True)
    PINS.write_text(json.dumps(pins, indent=2) + "\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
