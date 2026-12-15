"""T4: the depth-frequency analyzer and SST event sampling on a real catalog.

Stages, timed in one fresh process after the preparation (catalog load, polygons, rasterization, placements,
kernel preparation):

1. ``analyzer_cold``: a freshly bound analyzer's ``run`` at ``--events`` events per stratum and
   ``--years`` synthetic years (it prepares its own kernels and the diagnostic sweep);
2. ``analyzer_warm``: a second ``run`` of the same analyzer (the sweep cached);
3. ``analyzer_large``: a warm run of a second analyzer at ``--large`` events and years;
4. ``table_whole``: the whole-block depth table the sampler binds;
5. ``sampler_construct``: the IID event sampler over four bands;
6. ``sample_rows``: ``--samples`` events from one fixed uniform matrix.

Every run receives the same uniforms and seeds, and the receipt records digests of the analyzer
curves, the annual maxima and the sampled rows so two receipts prove identical results.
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

ENDS = [0.5, 0.9, 0.99, 1.0]


def _digest(array) -> str:
    """Return the SHA-256 of an array's little-endian float64 bytes (NaNs canonicalized)."""
    values = np.array(array, dtype="<f8")
    values[np.isnan(values)] = np.nan
    return hashlib.sha256(values.tobytes()).hexdigest()


def _uniforms(count: int) -> np.ndarray:
    """The fixed ``(count, 4)`` uniform matrix (MT19937 at seed 2026, 32-bit resolution)."""
    from stochastics.random import MersenneTwister

    return MersenneTwister(2026).next_doubles(4 * count).reshape(count, 4)


def run_stochastics(args, timer: Timer) -> dict:
    """Run the stages through Stochastics."""
    from stochastics.catalog.blob import load_blob
    from stochastics.catalog.readers import read_geopackage_polygon
    from stochastics.geometry.placements import valid_placements
    from stochastics.geometry.rasterize import rasterize
    from stochastics.geometry.spatial import restrict_mask
    from stochastics.sampling.events import SstEventSampler
    from stochastics.transposition.analyzer import StormTranspositionAnalyzer
    from stochastics.transposition.depth_table import TranspositionDepthTable
    from stochastics.transposition.kernels import ResponseKernels

    catalog, _, data_valid = timer.measure("load", lambda: load_blob(args.catalog))
    with timer.stage("geometry"):
        watershed = rasterize(read_geopackage_polygon(args.watershed), catalog.grid)
        domain = restrict_mask(rasterize(read_geopackage_polygon(args.domain), catalog.grid), data_valid)
        region = valid_placements(watershed, domain)
    kernels = timer.measure("kernels", lambda: ResponseKernels(catalog, watershed, region).prepare())
    gc.collect()

    def analyzer(events: int) -> StormTranspositionAnalyzer:
        a = StormTranspositionAnalyzer(events_per_stratum=events, synthetic_years=events, prng_seed=args.seed)
        a.bind_storm_catalog(catalog)
        a.bind_geometry(watershed, domain, region)
        return a

    small = analyzer(args.events)
    cold = timer.measure("analyzer_cold", small.run)
    timer.measure("analyzer_warm", small.run)
    large = analyzer(args.large)
    large.compute_diagnostics()
    big = timer.measure("analyzer_large", large.run)
    table = timer.measure("table_whole", lambda: TranspositionDepthTable.create(kernels, None))
    sampler = timer.measure("sampler_construct", lambda: SstEventSampler(table, "in", ENDS))
    uniforms = _uniforms(args.samples)
    rows = timer.measure("sample_rows", lambda: sampler.sample_rows(uniforms[:, 0], uniforms[:, 1], uniforms[:, 2],
                                                                    uniforms[:, 3]))
    return {"per_storm_depths_sha256": _digest(cold.per_storm_depths),
            "sorted_annual_maxima_sha256": _digest(cold.sorted_annual_maxima),
            "large_per_storm_depths_sha256": _digest(big.per_storm_depths),
            "large_sorted_annual_maxima_sha256": _digest(big.sorted_annual_maxima),
            "sample_rows_sha256": _digest(rows.ravel()), "pairs": int(table.pair_count),
            "catalog_fingerprint": catalog.content_fingerprint}


def main(argv=None) -> int:
    """Parse the arguments, run one side and write its receipt."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--side", choices=("stochastics",), default="stochastics")
    parser.add_argument("--catalog", required=True)
    parser.add_argument("--watershed", required=True)
    parser.add_argument("--domain", required=True)
    parser.add_argument("--events", type=int, default=2000)
    parser.add_argument("--large", type=int, default=100000)
    parser.add_argument("--samples", type=int, default=1000000)
    parser.add_argument("--seed", type=int, default=12345)
    parser.add_argument("--label", default="")
    parser.add_argument("--reference", default=None)
    parser.add_argument("--output", default=None)
    args = parser.parse_args(argv)
    timer = Timer()
    checks = run_stochastics(args, timer)
    payload = {"label": args.label,
               "inputs": {"catalog": file_identity(args.catalog, hash_bytes=False),
                          "watershed": file_identity(args.watershed), "domain": file_identity(args.domain),
                          "events": args.events, "large": args.large, "samples": args.samples, "seed": args.seed},
               "stages_seconds": timer.stages, "checks": checks}
    repositories = {"reference": args.reference} if args.reference else None
    print(write_receipt("t4", args.side + (f"-{args.label}" if args.label else ""), payload, repositories,
                        args.output))
    for name, seconds in timer.stages.items():
        print(f"{name:>18s} {seconds:10.3f} s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
