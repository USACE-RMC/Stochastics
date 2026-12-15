"""T12: the parametric path's pair table on a real catalog, FFT against exact.

Stages, timed in one process after loading the catalog memory-mapped (on demand for a compressed blob) and
rasterizing the watershed and the transposition domain on its grid:

1. ``kernels``: ``ResponseKernels.prepare`` (collapsed fields and placement sets);
2. ``table_fft``: ``TranspositionDepthTable.create(..., method="fft")`` at ``--duration`` hours;
3. ``pair_peaks``: the exact depths of ``--samples`` uniformly drawn pairs (``pair_peaks``);
4. ``table_exact`` (with ``--exact``): the generic table, then the FFT depths' largest absolute and relative
   differences from it (over every wet pair and over the pairs from ``--measurable`` depth up), the dry-pair
   agreement and the agreement of the drawn pairs' exact depths with it bit for bit.

The receipt records the stage times, the pair count, the deepest pair and the process's peak working set.
Example: ``python benchmarks/suite/t12_parametric_depth_table.py --catalog <blob> --watershed <geojson>
--domain <geojson> --duration 72 --exact``.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import psutil

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _receipt import Timer, file_identity, write_receipt  # noqa: E402


def _peak_gib() -> float:
    """Return the process's peak resident memory in GiB (the peak working set on Windows)."""
    info = psutil.Process().memory_info()
    return float(getattr(info, "peak_wset", info.rss)) / 2.0 ** 30


def run(args: argparse.Namespace, timer: Timer) -> dict:
    """Run the stages and return the receipt payload."""
    from stochastics.catalog.blob import load_blob
    from stochastics.catalog.readers import read_geojson_polygon
    from stochastics.geometry import rasterize, valid_placements
    from stochastics.transposition.depth_table import TranspositionDepthTable
    from stochastics.transposition.kernels import ResponseKernels

    catalog, _, data_valid = timer.measure("load", lambda: load_blob(args.catalog, mapped=True))
    watershed = rasterize(read_geojson_polygon(args.watershed), catalog.grid)
    domain = rasterize(read_geojson_polygon(args.domain), catalog.grid).restrict(data_valid)
    region = valid_placements(watershed, domain)
    kernels = timer.measure("kernels", lambda: ResponseKernels(catalog, watershed, region).prepare())
    fft = timer.measure("table_fft", lambda: TranspositionDepthTable.create(kernels, args.duration, method="fft"))
    peak_after_fft = _peak_gib()
    pairs = np.random.default_rng(args.seed).integers(0, fft.pair_count, args.samples)
    drawn, _ = timer.measure("pair_peaks", lambda: fft.pair_peaks(pairs))
    result = {"storms": len(catalog.storms), "placements": int(region.count), "pairs": fft.pair_count,
              "watershed_cells": int(watershed.count), "steps": sorted({storm.steps for storm in catalog.storms}),
              "deepest_fft": float(fft.depths.max()), "peak_memory_gib_after_fft": peak_after_fft}
    if args.exact:
        exact = timer.measure("table_exact", lambda: TranspositionDepthTable.create(kernels, args.duration))
        wet = exact.depths > 0.0
        difference = np.abs(fft.depths - exact.depths)
        relative = difference[wet] / exact.depths[wet]
        measurable = exact.depths >= args.measurable
        result.update(max_absolute_difference=float(difference.max()),
                      max_relative_difference=float(relative.max()),
                      max_relative_difference_measurable=float((difference[measurable]
                                                                / exact.depths[measurable]).max()),
                      measurable_depth=args.measurable,
                      dry_pairs_agree=bool(np.array_equal(fft.depths == 0.0, ~wet)),
                      drawn_pairs_bitwise=bool(drawn.tobytes() == exact.depths[pairs].tobytes()),
                      deepest_exact=float(exact.depths.max()))
    result["peak_memory_gib"] = _peak_gib()
    return result


def main() -> None:
    """Parse the arguments, run the stages and write the receipt."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--catalog", required=True)
    parser.add_argument("--watershed", required=True)
    parser.add_argument("--domain", required=True)
    parser.add_argument("--duration", type=float, default=72.0)
    parser.add_argument("--samples", type=int, default=100_000)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--exact", action="store_true")
    parser.add_argument("--measurable", type=float, default=0.01,
                        help="the depth (catalog units) from which relative differences are also reported")
    parser.add_argument("--output")
    args = parser.parse_args()
    timer = Timer()
    result = run(args, timer)
    payload = {"inputs": {"catalog": file_identity(args.catalog, hash_bytes=False), "duration_hours": args.duration,
                          "samples": args.samples}, "stages": timer.stages, "result": result}
    print(write_receipt("t12_parametric_depth_table", "stochastics", payload, output=args.output))
    print(payload["stages"], result)


if __name__ == "__main__":
    main()
