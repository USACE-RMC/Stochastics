"""T5: drawing transposition placements, Stochastics against RainyDay's ``kernelloop``.

Both sides draw ``--draws`` placements uniformly over the same valid placement set (the
watershed's placements inside the transposition domain on the catalog grid) from the same
uniforms. RainyDay's ``numbakernel_fast``/``kernelloop`` (taken verbatim from the pinned source by
their AST nodes) searches the flattened cumulative kernel of the placement grid for every draw;
Stochastics draws ``placements[min(int(u * n), n - 1)]`` (``selection.sample_placement``),
vectorized as the analyzer draws its events. The cumulative kernel puts equal mass on every valid
placement. The search returns the cell after the last cumulative entry at or below the
uniform, which inside a run of zero-weight cells (a gap in an irregular placement set) is the
gap's first cell, a cell outside the valid set; the receipt counts the draws on which both sides
pick the same placement and those on which the search picks a cell outside the valid set (the
receipt key ``rainyday_draws_outside_valid_set``). The task times RainyDay's search routine, not
RainyDay's uniform transposition: at ``90d88d0`` the driver draws uniform placements from the
positions where the domain covers the watershed footprint and no longer calls this search for
them (``docs/reference/rainyday-differences.md``).
"""

from __future__ import annotations

import argparse
import ast
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _receipt import file_identity, write_receipt  # noqa: E402

FUNCTIONS = ("numbakernel_fast", "kernelloop")


def load_rainyday(path: str) -> dict:
    """Compile ``numbakernel_fast`` and ``kernelloop`` from the RainyDay source, verbatim."""
    from numba import int32, jit, prange

    tree = ast.parse(Path(path).read_text(encoding="utf-8"))
    namespace = {"np": np, "jit": jit, "prange": prange, "int32": int32}
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name in FUNCTIONS:
            exec(compile(ast.Module(body=[node], type_ignores=[]), path, "exec"), namespace)  # noqa: S102
    return {name: namespace[name] for name in FUNCTIONS}


def main(argv=None) -> int:
    """Draw on both sides and write the receipt."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--catalog", required=True, help="catalog blob (only its header grid is read)")
    parser.add_argument("--watershed", required=True)
    parser.add_argument("--domain", required=True)
    parser.add_argument("--rainyday", required=True)
    parser.add_argument("--draws", type=int, default=100000)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--output", default=None)
    args = parser.parse_args(argv)

    from stochastics.catalog.blob import read_blob_header
    from stochastics.catalog.readers import read_geopackage_polygon
    from stochastics.geometry.grid import Grid
    from stochastics.geometry.placements import valid_placements
    from stochastics.geometry.rasterize import rasterize
    from stochastics.random import MersenneTwister

    header = read_blob_header(args.catalog)
    g = header.grid
    grid = Grid(g.origin_x, g.origin_y, g.cell_width, g.cell_height, rows=g.rows, columns=g.columns, crs=g.crs_token)
    region = valid_placements(rasterize(read_geopackage_polygon(args.watershed), grid),
                              rasterize(read_geopackage_polygon(args.domain), grid))
    placements = np.asarray(region.placement_indices, dtype=np.int64)
    n = placements.size
    rows = placements // grid.columns
    columns = placements % grid.columns
    row0, col0 = int(rows.min()), int(columns.min())
    height, width = int(rows.max()) - row0 + 1, int(columns.max()) - col0 + 1
    kernel = np.zeros((height, width))
    kernel[rows - row0, columns - col0] = 1.0 / n
    cumkernel = np.cumsum(kernel.ravel()).reshape(height, width)
    uniforms = MersenneTwister(5).next_doubles(args.draws)
    rainyday = load_rainyday(args.rainyday)
    tempx = np.zeros(args.draws, dtype=np.int32)
    tempy = np.zeros(args.draws, dtype=np.int32)
    rainyday["numbakernel_fast"](uniforms[:10], cumkernel, tempx[:10], tempy[:10], width)

    def stochastics_draw():
        scaled = uniforms * n
        position = np.where(scaled >= n - 1, n - 1, scaled.astype(np.int64))
        return placements[position]

    timings: dict[str, list[float]] = {"rainyday_kernelloop": [], "stochastics_sample_placement": []}
    for _ in range(args.repeats):
        start = time.perf_counter()
        rainyday["numbakernel_fast"](uniforms, cumkernel, tempx, tempy, width)
        timings["rainyday_kernelloop"].append(time.perf_counter() - start)
        start = time.perf_counter()
        drawn = stochastics_draw()
        timings["stochastics_sample_placement"].append(time.perf_counter() - start)
    rainyday_flat = (tempy.astype(np.int64) + row0) * grid.columns + tempx.astype(np.int64) + col0
    # Uniforms within rounding of a placement boundary are excluded from the agreement count.
    interior = np.abs(uniforms * n - np.round(uniforms * n)) > 1e-6
    payload = {
        "inputs": {"watershed": file_identity(args.watershed), "domain": file_identity(args.domain),
                   "rainyday_source": file_identity(args.rainyday), "draws": args.draws, "placements": int(n),
                   "kernel_shape": [height, width], "repeats": args.repeats},
        "stages_seconds": {k: min(v) for k, v in timings.items()},
        "all_repeats_seconds": timings,
        "checks": {"interior_draws": int(interior.sum()),
                   "interior_agreement": int(np.count_nonzero(rainyday_flat[interior] == drawn[interior])),
                   "rainyday_draws_outside_valid_set": int(np.count_nonzero(~np.isin(rainyday_flat, placements)))},
    }
    print(write_receipt("t5", "stochastics-vs-rainyday", payload,
                        {"rainyday": Path(args.rainyday).resolve().parents[2]}, args.output))
    print({k: min(v) for k, v in timings.items()}, payload["checks"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
