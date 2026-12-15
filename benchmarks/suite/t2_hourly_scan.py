"""T2: one calendar year of the hourly 72-hour placement scan, Stochastics against RainyDay's scorers.

Stochastics runs ``gridded.scan.scan_year`` for the year: it reads every hourly AORC stamp of the
domain window from the local chunk cache, accumulates each 72-hour window, and scores three
placement sets with two kernels (binary all-placements, binary stride-4, fractional) by batched
FFT correlation, plus a direct home check per window.

RainyDay's two scan scorers, ``catalogFFT_irregular`` (SciPy ``correlate``, ``method='auto'``) and
``catalogNumba_irregular`` (a parallel direct loop), are taken verbatim from the pinned RainyDay
source file by their AST nodes (the module itself imports GDAL, netCDF and geopandas stacks that a
scorer does not need) and score each window field with the binary kernel as the trim mask over
the whole window lattice. The window fields are produced by the same reader and accumulator, and
that production is timed separately, so the RainyDay rows time scoring only: they do less work
than the Stochastics row (one kernel, no placement restriction, no I/O).

Usage::

    python benchmarks/suite/t2_hourly_scan.py --geometry G --cache-dir C --year 2019 --rainyday R.py
"""

from __future__ import annotations

import argparse
import ast
import gc
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _receipt import Timer, file_identity, write_receipt  # noqa: E402

RAINYDAY_FUNCTIONS = ("catalogFFT_irregular", "catalogNumba_irregular")


def load_rainyday(path: str) -> dict:
    """Compile the two scorers from the RainyDay source file, verbatim, with their decorators."""
    from numba import jit, njit, prange
    from scipy.signal import correlate

    tree = ast.parse(Path(path).read_text(encoding="utf-8"))
    namespace = {"np": np, "correlate": correlate, "njit": njit, "jit": jit, "prange": prange}
    found = {}
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name in RAINYDAY_FUNCTIONS:
            module = ast.Module(body=[node], type_ignores=[])
            exec(compile(module, path, "exec"), namespace)  # noqa: S102 - the pinned reference source
            found[node.name] = namespace[node.name]
    missing = set(RAINYDAY_FUNCTIONS) - set(found)
    if missing:
        raise RuntimeError(f"RainyDay functions not found: {sorted(missing)}")
    return found


def main(argv=None) -> int:
    """Run the year through Stochastics and the RainyDay scorers and write the receipt."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--geometry", required=True)
    parser.add_argument("--cache-dir", required=True)
    parser.add_argument("--year", type=int, default=2019)
    parser.add_argument("--duration", type=int, default=72)
    parser.add_argument("--rainyday", required=True, help="RainyDay_functions.py of the pinned checkout")
    parser.add_argument("--numba-windows", type=int, default=0,
                        help="score only the first N windows with catalogNumba_irregular (0: every window)")
    parser.add_argument("--output", default=None)
    args = parser.parse_args(argv)

    from stochastics.gridded.accumulate import _window_accumulator
    from stochastics.gridded.cache import ChunkCache
    from stochastics.gridded.conventions import DecodeConvention
    from stochastics.gridded.scan import ScanSpectra, scan_year, scan_years, touched_store_years
    from stochastics.gridded.scan_geometry import read_geometry
    from stochastics.gridded.stamps import StampReader

    timer = Timer()
    inputs = {"geometry": file_identity(args.geometry), "rainyday_source": file_identity(args.rainyday)}
    geometry = read_geometry(args.geometry)
    cache = ChunkCache(args.cache_dir)
    year = next(y for y in scan_years(f"{args.year}-01-01T00", f"{args.year}-12-31T23") if y.year == args.year)
    spectra = timer.measure("stochastics_spectra", lambda: ScanSpectra.for_geometry(geometry))
    rainyday = load_rainyday(args.rainyday)
    gc.collect()
    table, summary = timer.measure("stochastics_scan_year", lambda: scan_year(cache, geometry, spectra, year,
                                                                               args.duration))
    windows = int(year.window_count)

    trimmask = np.asarray(geometry.binary.mask, dtype=np.float32)
    convention = DecodeConvention.LEGACY_FLOAT32
    reader = StampReader(cache, geometry.grid.window,
                         years=touched_store_years(year.first_start, year.last_start, args.duration))
    accumulator = _window_accumulator(args.duration, geometry.valid_cells, convention)
    shape = geometry.grid.shape
    out_shape = (shape[0] - trimmask.shape[0] + 1, shape[1] - trimmask.shape[1] + 1)
    rainsum = np.zeros(out_shape, dtype=np.float64)
    field = np.empty(shape, dtype=np.float64)
    numba_limit = windows if args.numba_windows <= 0 else min(args.numba_windows, windows)
    # Compile the jitted scorer once before timing it.
    rainyday["catalogNumba_irregular"](field * 0.0, trimmask, out_shape[1], out_shape[0], out_shape[1],
                                       out_shape[0], trimmask.shape[0], trimmask.shape[1], rainsum)
    fft_seconds = numba_seconds = fields_seconds = 0.0
    fft_best = np.empty(windows)
    produced = 0
    stamp, last_stamp = year.first_stamp, year.last_stamp(args.duration)
    hour = np.timedelta64(1, "h")
    while stamp <= last_stamp:
        start = time.perf_counter()
        accumulator.push(reader.frame(stamp))
        stamp = stamp + hour
        ready = accumulator.ready
        if ready:
            accumulator.window_millimetres(convention, out=field)
        fields_seconds += time.perf_counter() - start
        if not ready:
            continue
        start = time.perf_counter()
        fft_best[produced] = rainyday["catalogFFT_irregular"](field, trimmask)[0]
        fft_seconds += time.perf_counter() - start
        if produced < numba_limit:
            start = time.perf_counter()
            rainyday["catalogNumba_irregular"](field, trimmask, out_shape[1], out_shape[0], out_shape[1],
                                               out_shape[0], trimmask.shape[0], trimmask.shape[1], rainsum)
            numba_seconds += time.perf_counter() - start
        produced += 1
    timer.stages["window_fields"] = fields_seconds
    timer.stages["rainyday_catalogFFT_irregular"] = fft_seconds
    timer.stages["rainyday_catalogNumba_irregular"] = numba_seconds
    rainyday_root = Path(args.rainyday).resolve().parents[2]
    payload = {
        "inputs": {**inputs, "year": args.year, "duration_h": args.duration,
                   "windows": windows, "numba_windows": numba_limit, "grid_shape": list(shape),
                   "binary_kernel_shape": list(trimmask.shape)},
        "stages_seconds": timer.stages,
        "per_window_seconds": {
            "stochastics_scan_year": timer.stages["stochastics_scan_year"] / windows,
            "rainyday_catalogFFT_irregular": fft_seconds / windows,
            "rainyday_catalogNumba_irregular": numba_seconds / max(numba_limit, 1),
        },
        "checks": {"windows_scored": produced, "stochastics_rows": int(table.num_rows),
                   "max_binary_best_mean_mm_stochastics": float(np.max(table["best_mean_binary_mm"])),
                   "max_rainyday_fft_sum": float(np.max(fft_best[:produced])) if produced else None},
    }
    print(write_receipt("t2", "stochastics-vs-rainyday", payload, {"rainyday": rainyday_root}, args.output))
    for name, seconds in timer.stages.items():
        print(f"{name:>32s} {seconds:10.3f} s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
