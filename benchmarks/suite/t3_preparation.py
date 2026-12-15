"""T3: transposition preparation on a real catalog.

The stages, timed separately in one fresh process:

1. ``rasterize``: the watershed and the transposition domain onto the catalog grid;
2. ``placements``: the data-validity restriction of the domain and the valid-placement region;
3. ``kernels``: the response-kernel preparation (each block collapsed over time and the
   per-storm placement sets composed);
4. ``enumerate``: every (storm, placement) basin-average depth, sorted per storm (the exact
   enumeration sweep);
5. ``table_whole``: the whole-block depth table;
6. ``table_peak``: the peak-duration depth table at ``--duration`` hours.

Loading the catalog and reading the polygons are timed but are not part of the compared total. The
receipt records content checks (pair count, depth sums and table digests), so receipts of different
runs prove they computed the same quantities.

Usage::

    python benchmarks/suite/t3_preparation.py --side stochastics --catalog CAT --watershed W.gpkg \
        --domain D.gpkg [--duration 24] [--skip-peak]
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _receipt import Timer, file_identity, write_receipt  # noqa: E402


def _digest(array: np.ndarray) -> str:
    """Return the SHA-256 of an array's little-endian float64 bytes."""
    return hashlib.sha256(np.ascontiguousarray(array, dtype="<f8").tobytes()).hexdigest()


def run_stochastics(args: argparse.Namespace, timer: Timer) -> dict:
    """Run the stages through Stochastics."""
    from stochastics.catalog.blob import load_blob
    from stochastics.catalog.readers import read_geopackage_polygon
    from stochastics.geometry.placements import valid_placements
    from stochastics.geometry.rasterize import rasterize
    from stochastics.geometry.spatial import restrict_mask
    from stochastics.transposition.depth_table import TranspositionDepthTable
    from stochastics.transposition.enumeration import TranspositionEnumeration
    from stochastics.transposition.kernels import ResponseKernels

    catalog, _, data_valid = timer.measure("load", lambda: load_blob(args.catalog))
    watershed_polygon = timer.measure("read_polygons", lambda: read_geopackage_polygon(args.watershed))
    domain_polygon = read_geopackage_polygon(args.domain)
    if args.warmup:
        # Compile (or load from the cache) every jitted kernel on a tiny problem first, so the timed
        # stages measure steady-state work and the warm-up cost is reported on its own.
        with timer.stage("warmup"):
            _warmup()
    gc.collect()
    with timer.stage("rasterize"):
        watershed = rasterize(watershed_polygon, catalog.grid)
        domain = rasterize(domain_polygon, catalog.grid)
    with timer.stage("placements"):
        region = valid_placements(watershed, restrict_mask(domain, data_valid))
    kernels = ResponseKernels(catalog, watershed, region)
    timer.measure("kernels", kernels.prepare)
    enumeration = timer.measure("enumerate", lambda: TranspositionEnumeration.enumerate(kernels))
    whole = timer.measure("table_whole", lambda: TranspositionDepthTable.create(kernels, None))
    checks = {"pairs": int(enumeration.pair_count), "region_placements": int(region.count),
              "watershed_cells": int(watershed.count), "enumeration_depths_sha256": _digest(enumeration.sorted_depths),
              "table_whole_depths_sha256": _digest(whole.depths),
              "table_whole_mass_sha256": _digest(whole.nominal_probabilities),
              "catalog_fingerprint": catalog.content_fingerprint}
    if not args.skip_peak:
        peak = timer.measure("table_peak", lambda: TranspositionDepthTable.create(kernels, args.duration))
        checks["table_peak_depths_sha256"] = _digest(peak.depths)
        checks["table_peak_starts_sha256"] = _digest(peak.peak_start_hours)
    return checks


def _warmup() -> None:
    """Exercise the kernels once on a two-storm toy catalog."""
    from datetime import datetime

    from stochastics.catalog import CatalogStorm, StormCatalog
    from stochastics.geometry import CellWeightMask, Grid, valid_placements
    from stochastics.geometry.polygon import Polygon, Ring
    from stochastics.geometry.rasterize import rasterize
    from stochastics.transposition.depth_table import TranspositionDepthTable
    from stochastics.transposition.enumeration import TranspositionEnumeration
    from stochastics.transposition.kernels import ResponseKernels

    grid = Grid(0.0, 0.0, 1.0, 1.0, rows=1, columns=2, crs="TEST")
    storms = [CatalogStorm(np.array([[[0, 2]], [[10, 0]], [[8, 0]]], dtype=np.float32), 0, 0, 1.0,
                           datetime(2000, 1, 1), 0, 0, 18.0, 10.0)]
    catalog = StormCatalog(grid, storms, 40.0, 3.0, 1.0)
    basin = CellWeightMask(grid, [0], [1.0], 1.0)
    kernels = ResponseKernels(catalog, basin, valid_placements(basin, CellWeightMask(grid, [0, 1], [1.0, 1.0], 2.0)))
    kernels.prepare()
    TranspositionEnumeration.enumerate(kernels)
    TranspositionDepthTable.create(kernels, None)
    TranspositionDepthTable.create(kernels, 1.5)
    rasterize(Polygon([Ring([0.1, 1.9, 1.0], [0.1, 0.2, 0.9])]), grid)


def main(argv: list[str] | None = None) -> int:
    """Parse the arguments, run one side and write its receipt."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--side", choices=("stochastics",), default="stochastics")
    parser.add_argument("--catalog", required=True)
    parser.add_argument("--watershed", required=True)
    parser.add_argument("--domain", required=True)
    parser.add_argument("--duration", type=float, default=24.0)
    parser.add_argument("--skip-peak", action="store_true")
    parser.add_argument("--no-warmup", dest="warmup", action="store_false")
    parser.add_argument("--label", default="")
    parser.add_argument("--reference", default=None, help="reference checkout, recorded by revision")
    parser.add_argument("--output", default=None)
    args = parser.parse_args(argv)
    timer = Timer()
    checks = run_stochastics(args, timer)
    compared = ("rasterize", "placements", "kernels", "enumerate", "table_whole", "table_peak")
    payload = {
        "label": args.label,
        "inputs": {"catalog": file_identity(args.catalog, hash_bytes=False),
                   "watershed": file_identity(args.watershed), "domain": file_identity(args.domain),
                   "duration_hours": None if args.skip_peak else args.duration},
        "stages_seconds": timer.stages,
        "compared_total_seconds": sum(timer.stages.get(k, 0.0) for k in compared),
        "checks": checks,
    }
    repositories = {"reference": args.reference} if args.reference else None
    path = write_receipt("t3", args.side + (f"-{args.label}" if args.label else ""), payload, repositories,
                         args.output)
    print(path)
    for name, seconds in timer.stages.items():
        print(f"{name:>14s} {seconds:10.3f} s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
