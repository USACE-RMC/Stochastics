"""Backend comparison: the Python package and its numpy and numba prototypes on one synthetic world.

One fresh process reads a world written by ``world.py`` and times:

- ``kernels``, ``enumerate``, ``table_whole``: kernel preparation, the sorted enumeration of every pair,
  the whole-block depth table;
- ``analyzer_cold`` / ``analyzer_warm`` (``--events`` events and years) and ``analyzer_large`` (``--large``);
- ``history_curve``: the observation history and the exact rainfall curve;
- ``bootstrap`` (``--replicates`` complete-year replicates on a 50-depth grid), ``jackknife`` (circular
  deletion of 5 years, 10 AEPs), ``smaller_sample`` (``--replicates`` replicates of 23 of 46 years);
- ``design_uniform_loop`` / ``design_enumerated_loop``: ``--design-events`` events drawn one at a time
  (storm, placement, basin depth), the event loop;
- ``*_numpy`` and ``*_numba`` prototypes of the vectorized design draw and of the year-reweighting core of
  the three resampling products (same arithmetic, not the twins' compensated sums and .NET sort order, so
  not bit-identical; they bound what vectorizing would buy).

Usage::

    python benchmarks/suite/backend/bench.py --world <dir>/duwamish
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _receipt import Timer, write_receipt  # noqa: E402

AEPS = [0.5, 0.2, 0.1, 0.05, 0.02, 0.01, 0.005, 0.002, 0.001, 0.0005]
SEED = 12345


def _digest(values) -> str:
    """SHA-256 of float64 bytes."""
    array = np.array(values, dtype="<f8").ravel()
    array[np.isnan(array)] = np.nan
    return hashlib.sha256(array.tobytes()).hexdigest()


def _uniforms(count: int) -> np.ndarray:
    """A fixed ``(count, 3)`` uniform matrix (MT19937 at 2026)."""
    from stochastics.random import MersenneTwister

    return MersenneTwister(2026).next_doubles(3 * count).reshape(count, 3)


def _grid_depths(support: np.ndarray) -> list[float]:
    """Fifty depths spread over the support."""
    return np.quantile(support, np.linspace(0.02, 0.999, 50)).round(3).tolist()


# -- python side ---------------------------------------------------------------------------------------

def run_python(args, timer: Timer, world: dict, blob: Path) -> dict:
    """Time the Python package and the numpy and numba prototypes."""
    from stochastics.catalog.blob import load_blob
    from stochastics.catalog.observation import make_observation_history
    from stochastics.geometry import CellWeightMask, valid_placements
    from stochastics.transposition.analyzer import StormTranspositionAnalyzer
    from stochastics.transposition.depth_table import TranspositionDepthTable
    from stochastics.transposition.designs import EnumeratedDepthDesign, UniformTranspositionDesign
    from stochastics.transposition.enumeration import TranspositionEnumeration
    from stochastics.transposition.kernels import ResponseKernels
    from stochastics.uncertainty.bootstrap import CompleteYearRainfallBootstrap
    from stochastics.uncertainty.exact_curve import ExactRainfallFrequencyCurve
    from stochastics.uncertainty.jackknife import CircularYearRainfallJackknife
    from stochastics.uncertainty.smaller_sample import CompleteYearRainfallSmallerSample

    catalog, _, _ = timer.measure("load", lambda: load_blob(blob))
    grid = catalog.grid
    basin = CellWeightMask(grid, world["basin"], [1.0] * len(world["basin"]), world["basin_area"])
    domain = CellWeightMask(grid, world["domain"], [1.0] * len(world["domain"]), world["domain_area"])
    region = timer.measure("region", lambda: valid_placements(basin, domain))
    kernels = timer.measure("kernels", lambda: ResponseKernels(catalog, basin, region).prepare())
    enumeration = timer.measure("enumerate", lambda: TranspositionEnumeration.enumerate(kernels))
    table = timer.measure("table_whole", lambda: TranspositionDepthTable.create(kernels, None))
    gc.collect()

    def analyzer(events: int) -> StormTranspositionAnalyzer:
        a = StormTranspositionAnalyzer(events_per_stratum=events, synthetic_years=events, prng_seed=SEED)
        a.bind_storm_catalog(catalog)
        a.bind_geometry(basin, domain, region)
        return a

    small = analyzer(args.events)
    cold = timer.measure("analyzer_cold", small.run)
    timer.measure("analyzer_warm", small.run)
    large = analyzer(args.large)
    large.compute_diagnostics()
    big = timer.measure("analyzer_large", large.run)

    def curve():
        history = make_observation_history(catalog, world["records"], start_month=1)
        return ExactRainfallFrequencyCurve(table, "mm", history)

    exact = timer.measure("history_curve", curve)
    depths = _grid_depths(exact.support_depths)
    boot = CompleteYearRainfallBootstrap(exact, "record_count")
    b = timer.measure("bootstrap", lambda: boot.run(args.replicates, SEED, depths, "inclusive"))
    jack = CircularYearRainfallJackknife(exact, "record_count")
    j = None if args.skip_jackknife_twin else timer.measure("jackknife", lambda: jack.run(AEPS, 5, 0.9))
    smaller = CompleteYearRainfallSmallerSample(exact, "record_count", "without_replacement")
    s = timer.measure("smaller_sample", lambda: smaller.run(23, args.replicates, SEED, depths, "inclusive"))

    u = _uniforms(args.design_events)
    uniform = UniformTranspositionDesign(4)
    timer.measure("design_uniform_prepare", lambda: uniform.prepare(catalog, kernels))
    enumerated = EnumeratedDepthDesign(3, 0.4, 0.1)
    timer.measure("design_enumerated_prepare", lambda: enumerated.prepare(catalog, kernels))

    def loop(design):
        out = np.empty(len(u))
        strata = design.stratum_count
        for i in range(len(u)):
            stratum = i % strata
            storm = design.sample_storm(stratum, u[i, 0])
            placement = design.sample_placement(stratum, storm, u[i, 1])
            out[i] = design.evaluate_basin_depth(kernels, storm, placement, 1.0)
        return out

    du = timer.measure("design_uniform_loop", lambda: loop(uniform))
    de = timer.measure("design_enumerated_loop", lambda: loop(enumerated))

    # numpy prototype of the uniform design: one searchsorted per stratum and a gather from the whole-block table.
    offsets = np.concatenate([[0], np.cumsum([kernels.valid_placements(j).size for j in range(len(catalog.storms))])])
    table_depths = np.asarray(table.depths)
    pair_storm = np.asarray(table.storm_indices)
    pair_place = np.asarray(table.placement_indices)
    lookup = np.empty(table_depths.size)
    order = np.lexsort((pair_place, pair_storm))
    lookup[:] = table_depths[order]

    def vectorized(design):
        strata = design.stratum_count
        stratum = np.arange(len(u)) % strata
        storms = np.empty(len(u), dtype=np.int64)
        for s_ in range(strata):
            rows = stratum == s_
            cumulative = design.base_tables[s_]
            index = np.searchsorted(cumulative, u[rows, 0] * cumulative[-1], side="right")
            members = design.stratification.storms_in_stratum(s_)
            storms[rows] = members[np.minimum(index, cumulative.size - 1)]
        counts = offsets[storms + 1] - offsets[storms]
        places = np.minimum((u[:, 1] * counts).astype(np.int64), counts - 1)
        return lookup[offsets[storms] + places]

    dv = timer.measure("design_uniform_numpy", lambda: vectorized(uniform))

    # The year-reweighting core of the resampling products: pairs sorted by depth, a mass per pair (one over the
    # storm's placement count), the storm's year; a replicate weights each year and reads AEPs off a cumulative sum.
    years = np.array([d.year for d in (st.storm_date for st in catalog.storms)])
    year_index = years - years.min()
    n_years = len(world["records"])
    counts = offsets[1:] - offsets[:-1]
    desc = np.argsort(-table_depths, kind="stable")
    sorted_depths = table_depths[desc]
    pair_mass = (1.0 / counts[pair_storm])[desc]
    pair_year = year_index[pair_storm][desc]
    targets = -np.log1p(-np.sort(AEPS))  # ascending, as the numba scan needs

    def quantiles_numpy(weights_by_year: np.ndarray, kept_years: float) -> np.ndarray:
        cumulative = np.cumsum(pair_mass * weights_by_year[pair_year])
        index = np.searchsorted(cumulative, targets * kept_years)
        return sorted_depths[np.minimum(index, sorted_depths.size - 1)]

    def jackknife_numpy() -> np.ndarray:
        rows = []
        for start in range(n_years):
            w = np.ones(n_years)
            w[[(start + k) % n_years for k in range(5)]] = 0.0
            rows.append(quantiles_numpy(w, n_years - 5))
        return np.array(rows)

    rng = np.random.default_rng(SEED)

    def bootstrap_numpy() -> np.ndarray:
        rows = []
        for _ in range(args.replicates):
            w = np.bincount(rng.integers(0, n_years, n_years), minlength=n_years).astype(float)
            rows.append(quantiles_numpy(w, n_years))
        return np.array(rows)

    jn = timer.measure("jackknife_numpy", jackknife_numpy)
    timer.measure("bootstrap_numpy", bootstrap_numpy)

    import numba

    @numba.njit(cache=False)
    def quantiles_numba(depths_, mass, year, weights, targets_, out):
        total = 0.0
        t = 0
        for i in range(depths_.size):
            total += mass[i] * weights[year[i]]
            while t < targets_.size and total >= targets_[t]:
                out[t] = depths_[i]
                t += 1
        while t < targets_.size:
            out[t] = depths_[-1]
            t += 1

    out = np.empty(len(AEPS))
    quantiles_numba(sorted_depths[:10], pair_mass[:10], pair_year[:10], np.ones(n_years), targets, out)

    def jackknife_numba() -> np.ndarray:
        rows = np.empty((n_years, len(AEPS)))
        for start in range(n_years):
            w = np.ones(n_years)
            w[[(start + k) % n_years for k in range(5)]] = 0.0
            quantiles_numba(sorted_depths, pair_mass, pair_year, w, targets * (n_years - 5), rows[start])
        return rows

    def bootstrap_numba() -> np.ndarray:
        rows = np.empty((args.replicates, len(AEPS)))
        for r in range(args.replicates):
            w = np.bincount(rng.integers(0, n_years, n_years), minlength=n_years).astype(float)
            quantiles_numba(sorted_depths, pair_mass, pair_year, w, targets * n_years, rows[r])
        return rows

    jb = timer.measure("jackknife_numba", jackknife_numba)
    timer.measure("bootstrap_numba", bootstrap_numba)
    assert np.allclose(jb, jn), "the numba and numpy prototypes disagree"

    return {"pairs": int(table.depths.size), "enumeration_pairs": int(enumeration.pair_count),
            "analyzer_depths_sha256": _digest(cold.per_storm_depths),
            "analyzer_large_sha256": _digest(big.per_storm_depths),
            "table_depths_sha256": _digest(table.depths),
            "curve_fingerprint": exact.fingerprint, "bootstrap_sha256": _digest(b.copy_depth_rows()),
            "jackknife_sha256": None if j is None else _digest(j.intervals.copy_rows()),
            "smaller_sha256": _digest(s.copy_depth_rows()),
            "numba_threading_layer": __import__("numba").threading_layer(),
            "design_uniform_sha256": _digest(du), "design_enumerated_sha256": _digest(de),
            "design_uniform_numpy_equal_loop": bool(np.array_equal(dv, du)),
            "jackknife_numpy_vs_twin_note": "prototype; not the twin's arithmetic"}


def main() -> int:
    """Parse the arguments, run one side and write its receipt."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--side", choices=("python",), default="python")
    parser.add_argument("--world", type=Path, required=True, help="world path without suffix")
    parser.add_argument("--events", type=int, default=2000)
    parser.add_argument("--large", type=int, default=100000)
    parser.add_argument("--replicates", type=int, default=200)
    parser.add_argument("--design-events", type=int, default=100000)
    parser.add_argument("--skip-jackknife-twin", action="store_true",
                        help="python side: skip the jackknife twin (its prototypes still run)")
    parser.add_argument("--label", default="")
    parser.add_argument("--output", default=None)
    args = parser.parse_args()
    world = json.loads(args.world.with_suffix(".json").read_text())
    blob = args.world.with_suffix(".catalog")
    timer = Timer()
    total = time.perf_counter()
    checks = run_python(args, timer, world, blob)
    timer.stages["total"] = time.perf_counter() - total
    payload = {"label": args.label, "world": world["name"],
               "inputs": {k: getattr(args, k) for k in ("events", "large", "replicates", "design_events")},
               "stages_seconds": timer.stages, "checks": checks}
    path = write_receipt("backend", f"{args.side}-{world['name']}", payload, output=args.output)
    print(json.dumps(timer.stages, indent=1))
    print(json.dumps(checks, indent=1))
    print(path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
