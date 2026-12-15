"""T8: event-recipe throughput of the Stochastics generators.

``mode1`` times ``generate_volume_frequency`` (Mode 1) on a two-hydrograph flow configuration, and
``sst`` times ``generate_sst_fixed_quota`` (a uniform design with four strata, PointEstimate) and
``generate_sst_iid`` (the IID event sampler over the 24-hour peak depth table) on the synthetic
world of the micro-benchmarks (``benchmarks/conftest.py``).

Each size runs ``--repeats`` times in one process. The first repeat of the first size is the cold
call (the .NET runtime start that pynumerics makes and numba compilation or cache load fall in it);
the receipt keeps it apart from the warm medians of the later repeats.

Usage::

    python benchmarks/suite/t8_recipe_throughput.py mode1 --events-per-bin 1000 10000 100000
    python benchmarks/suite/t8_recipe_throughput.py sst --events 1000 10000 100000
"""

from __future__ import annotations

import argparse
import hashlib
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _receipt import write_receipt  # noqa: E402

HERE = Path(__file__).resolve().parent
REPOSITORY = HERE.parents[1]
SEED = 20261024


def _digest(columns: dict) -> str:
    """Return the SHA-256 over a recipe's event columns, in name order."""
    digest = hashlib.sha256()
    for name in sorted(columns):
        values = np.asarray(columns[name])
        if values.dtype.kind in "biuf":
            digest.update(name.encode() + np.ascontiguousarray(values).tobytes())
        else:
            digest.update(name.encode() + "\x1f".join(map(str, values.tolist())).encode())
    return digest.hexdigest()


def _summary(timings: dict[str, list[float]], events: int) -> dict[str, dict[str, float]]:
    """Return the cold call, the warm median and the warm events per second of every stage."""
    out = {}
    for stage, values in timings.items():
        warm = values[1:] or values
        median = float(np.median(warm))
        out[stage] = {"first_seconds": values[0], "warm_median_seconds": median,
                      "warm_events_per_second": events / median if median > 0 else float("inf")}
    return out


def run_mode1(sizes: list[int], repeats: int) -> Path:
    """Time the volume-frequency generator for each size and write the receipt."""
    from stochastics.frequency.curve import FrequencyCurve
    from stochastics.hydrograph_preparation import (
        FlowSeries,
        HydrographEntry,
        prepare_hydrograph_patterns,
        primary_source_units,
    )
    from pynumerics.distributions import Gumbel
    from stochastics.recipe import GridDeclaration
    from stochastics.recipe.volume import generate_volume_frequency
    from stochastics.sampling.stratify import MagnitudeStratification

    grid = GridDeclaration(1.0, 72, 24.0, unit_system="USCustomary")
    pulse = [0.0] * 12 + [10.0 * min(k, 24 - k) for k in range(25)] + [0.0] * 35
    entries = [HydrographEntry("pulse", series=FlowSeries.regular(0, 1.0, pulse)),
               HydrographEntry("ramp", series=FlowSeries.regular(0, 1.0, [float(k) for k in range(72)]), weight=3.0,
                               eligible_months=[m in (6, 7, 8) for m in range(1, 13)])]
    prepared = prepare_hydrograph_patterns(entries, time_step_hours=1.0, window_steps=72,
                                           critical_duration_hours=24.0).to_prepared(grid,
                                                                                      primary_source_units("Inflow"))
    curve = FrequencyCurve.from_distribution(Gumbel(1000.0, 250.0), "AverageFlow", "USCustomary", 24.0)
    magnitude = MagnitudeStratification(1e-6, 0.9, 20, "gumbel", "uniform_in_variate")
    results = []
    for size in sizes:
        timings: dict[str, list[float]] = {"generate": []}
        for _ in range(repeats):
            start = time.perf_counter()
            recipe = generate_volume_frequency(curve=curve, magnitude=magnitude, grid=prepared.grid,
                                               patterns=prepared.summary, units=prepared.units, events_per_bin=size,
                                               master_seed=SEED, seasonality=[1.0 / 12] * 12)
            timings["generate"].append(time.perf_counter() - start)
        events = len(recipe.events()["nonexceedance"])
        results.append({"events_per_bin": size, "events": events, "stages": _summary(timings, events),
                        "all_repeats_seconds": timings, "recipe_events_sha256": _digest(recipe.events().columns)})
    payload = {
        "describe": ("Mode 1 volume-frequency recipes: Stochastics generate_volume_frequency, Gumbel average-flow "
                     "curve, 20 Gumbel bins 0.9 to 1e-6 uniform in variate, two prepared hydrographs, 72 one-hour "
                     "steps, 24-hour critical duration"),
        "inputs": {"repeats": repeats, "master_seed": SEED},
        "sizes": results,
        "stages_seconds": {f"generate_{entry['events']}": entry["stages"]["generate"]["warm_median_seconds"]
                           for entry in results},
    }
    return write_receipt("t8", "mode1", payload)


def run_sst(sizes: list[int], repeats: int) -> Path:
    """Time the fixed-quota and IID SST generators for each size and write the receipt."""
    sys.path.insert(0, str(REPOSITORY / "benchmarks"))
    from conftest import star_polygon

    from stochastics.catalog import CatalogStorm, StormCatalog
    from stochastics.geometry import Grid, valid_placements
    from stochastics.geometry.rasterize import rasterize
    from stochastics.random import MersenneTwister
    from stochastics.recipe import GridDeclaration
    from stochastics.recipe.sst import generate_sst_fixed_quota, generate_sst_iid
    from stochastics.sampling.events import SstEventSampler
    from stochastics.transposition.depth_table import TranspositionDepthTable
    from stochastics.transposition.designs import UniformTranspositionDesign
    from stochastics.transposition.kernels import ResponseKernels

    import datetime as dt

    grid = Grid(0.0, 0.0, 1.0, 1.0, rows=64, columns=64, crs="BENCH")
    rng = np.random.default_rng(20261017)
    storms = []
    for j in range(20):
        block = rng.gamma(0.6, 2.0, size=(72, 40, 40)).astype(np.float32)
        block[rng.random(block.shape) < 0.3] = 0.0
        row, column = int(rng.integers(0, 25)), int(rng.integers(0, 25))
        storms.append(CatalogStorm(block, row, column, 1.0, dt.datetime(1980, 1, 1) + dt.timedelta(days=30 * j),
                                   row + 20, column + 20, float(block.sum(axis=0).mean()), 40.0))
    catalog = StormCatalog(grid, storms, 40.0, 72.0, 24.0)
    watershed = rasterize(star_polygon(31.3, 30.7, 9.0, 128), grid)
    region = valid_placements(watershed, rasterize(star_polygon(32.0, 32.0, 30.0, 1000), grid))
    kernels = ResponseKernels(catalog, watershed, region).prepare()
    sampler = SstEventSampler(TranspositionDepthTable.create(kernels, 24.0), "in", [0.5, 0.9, 0.99, 1.0])
    declaration = GridDeclaration(1.0, 74, 24.0, unit_system="Metric")
    results = []
    for size in sizes:
        timings: dict[str, list[float]] = {"fixed_quota_uniform4": [], "iid": []}
        for _ in range(repeats):
            start = time.perf_counter()
            fixed = generate_sst_fixed_quota(UniformTranspositionDesign(4), catalog, kernels, grid=declaration,
                                             events_per_stratum=size // 4, master_seed=SEED)
            timings["fixed_quota_uniform4"].append(time.perf_counter() - start)
            uniforms = MersenneTwister(11).next_doubles(4 * size).reshape(-1, 4)
            start = time.perf_counter()
            iid = generate_sst_iid(sampler, uniforms, grid=declaration, master_seed=SEED)
            timings["iid"].append(time.perf_counter() - start)
        events = len(next(iter(fixed.events().columns.values())))
        results.append({"events": events, "stages": _summary(timings, events), "all_repeats_seconds": timings,
                        "fixed_quota_events_sha256": _digest(fixed.events().columns),
                        "iid_events_sha256": _digest(iid.events().columns)})
    payload = {
        "describe": ("SST recipes on the micro-benchmark world (64 by 64 grid, 20 storms of 72 steps on 40 by 40 "
                     "footprints): generate_sst_fixed_quota with UniformTranspositionDesign(4), PointEstimate, and "
                     "generate_sst_iid over the 24-hour peak depth table with four severity bands"),
        "inputs": {"repeats": repeats, "master_seed": SEED, "placements": len(region.placement_indices)},
        "sizes": results,
        "stages_seconds": {f"{stage}_{entry['events']}": entry["stages"][stage]["warm_median_seconds"]
                           for entry in results for stage in entry["stages"]},
    }
    return write_receipt("t8", "sst", payload)


def main(argv=None) -> int:
    """Dispatch the subcommand."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    for name, default in (("mode1", [1000, 10000, 100000]), ("sst", [1000, 10000, 100000])):
        side = sub.add_parser(name)
        side.add_argument("--events-per-bin" if name != "sst" else "--events", dest="sizes", type=int, nargs="+",
                          default=default)
        side.add_argument("--repeats", type=int, default=4)
    args = parser.parse_args(argv)
    runner = {"mode1": run_mode1, "sst": run_sst}[args.command]
    print(runner(args.sizes, args.repeats))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
