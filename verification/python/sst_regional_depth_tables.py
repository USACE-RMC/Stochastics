"""Build regional critical-duration depths on the basin's storm-placement pairs, for the regional-severity search.

Each region is a union of the Upper Trinity sub-basins upstream of key sites. Its depth table is the FFT
critical-duration table of ``stochastics.transposition.depth_table`` built on prepared kernels whose watershed is the
region's mask and whose placement region is the basin's, so every basin pair is a pair of the region. The script
writes, for each region, the regional depth of every basin pair in basin-table order (``<region>.npz``: ``depths``),
which ``sst_importance_design_search.py --regions`` reads as a severity axis under the basin's nominal pair law.

It runs inside the Trinity example harness (``run_parametric_sst.python_catalog`` verifies and binds the catalog
the routed runs used) and needs the depth method ``fft``. Regions are built one at a time to bound memory; each
region's prepared kernels and FFT table are cached by binding fingerprint in ``--cache``.

With ``--subbasins`` every sub-basin of the model is its own region (the graded
sub-basin axes). Each sub-basin's kernels and table are cached in their own folder under ``--cache``, which is deleted once
the depths are written (about 1 GB a sub-basin), and the depths are written as float32.

Usage::

    python verification/python/sst_regional_depth_tables.py --harness <the trinity_above_dallas_2026 example folder> \
        --cache <a cache folder> --out <the output folder>
"""

from __future__ import annotations

import argparse
import gc
import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np

REGIONS: dict[str, tuple[str, ...]] = {
    "west-fork-upper": ("West_Fork_S010", "West_Fork_S020", "Eagle_Mountain_S010", "Lake_Worth_S010"),
    "clear-fork": ("Lk_Weatherford_S010", "Lk_Weatherford", "Clear_Fork_S010", "Clear_Fork_S011", "Clear_Fork_S012",
                   "Clear_Fork_S020", "Benbrook_Lk", "Clear_Fork_S030"),
    "west-fork-lower": ("Lake_Arlington_S010", "West_Fork_S030", "Big_Bear_Ck_S010", "West_Fork_S040",
                        "Trinity_River_S010"),
    "mountain-creek": ("Joe_Pool_S010", "Joe_Pool_S020", "Joe_Pool_Lk", "Mountain_Ck_S010"),
    "denton-creek": ("Denton_Ck_S010", "Denton_Ck_S020", "Denton_Ck_S030", "Denton_Ck_S040", "Denton_Ck_S050",
                     "Grapevine_S010", "Grapevine_Lk"),
    "elm-fork": ("Elm_Fork_S010", "Elm_Fork_S020", "Ray_Roberts_S030", "Ray_Roberts_S020", "Ray_Roberts_S010",
                 "Ray_Roberts_Lk", "Clear_Ck_S010", "Little_Elm_Ck_S010", "Pecan_Ck_S010", "Lewisville_S020",
                 "Hickory_Ck_S010", "Lewisville_S010", "Lewisville_Lk", "Elm_Fork_S030", "Elm_Fork_S040"),
}
"""The regions, as sub-basin names of the routed model; together they partition the basin."""


def union_mask(masks: list, grid):
    """Return the cell-weight mask of disjoint sub-basin masks' union (shared partial cells add)."""
    from stochastics.geometry.mask import CellWeightMask

    cells = np.concatenate([np.asarray(m.cell_indices) for m in masks])
    weights = np.concatenate([np.asarray(m.weights) for m in masks])
    unique, inverse = np.unique(cells, return_inverse=True)
    summed = np.minimum(np.bincount(inverse, weights=weights), 1.0)
    return CellWeightMask(grid, unique.astype(np.int32), summed, float(sum(m.total_area for m in masks)))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--harness", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--only", nargs="*", default=None)
    parser.add_argument("--subbasins", action="store_true",
                        help="one region per sub-basin, each cache deleted after use, depths in float32")
    args = parser.parse_args()
    sys.path.insert(0, str(args.harness))
    import run_parametric_sst as H
    from stochastics.transposition.depth_table import TranspositionDepthTable
    from stochastics.transposition.prepared import cached_prepared

    catalog, _ = H.python_catalog(H.record_rate())
    watershed, _, subs, region, names = H.R.load_geometry(H.WORK / "geometry.npz", catalog.grid)
    kernels, _ = cached_prepared(catalog, watershed, region, subs, H.TABLE_CACHE)
    basin, _ = TranspositionDepthTable.cached(kernels, H.CRITICAL_DURATION_HOURS, H.TABLE_CACHE, method="fft")
    width = int(np.max(basin.placement_indices)) + 1
    basin_keys = np.asarray(basin.storm_indices, dtype=np.int64) * width + np.asarray(basin.placement_indices)
    del kernels
    gc.collect()
    covered = sorted(n for members in REGIONS.values() for n in members)
    if covered != sorted(names):
        raise ValueError("The regions do not partition the model's sub-basins.")
    args.out.mkdir(parents=True, exist_ok=True)
    regions = {n: (n,) for n in names} if args.subbasins else REGIONS
    for name, members in regions.items():
        if args.only and name not in args.only:
            continue
        if args.subbasins and (args.out / f"{name}.npz").exists():
            continue
        start = time.perf_counter()
        cache = args.cache / name if args.subbasins else args.cache
        mask = union_mask([subs[names.index(m)] for m in members], catalog.grid)
        kernels, _ = cached_prepared(catalog, mask, region, None, cache)
        table, _ = TranspositionDepthTable.cached(kernels, H.CRITICAL_DURATION_HOURS, cache, method="fft")
        keys = np.asarray(table.storm_indices, dtype=np.int64) * width + np.asarray(table.placement_indices)
        if keys.size and int(np.max(table.placement_indices)) >= width:
            raise ValueError(f"{name}: a regional placement index lies outside the basin's placement set.")
        order = np.argsort(keys)
        position = np.searchsorted(keys[order], basin_keys)
        position = np.minimum(position, keys.size - 1)
        found = keys[order][position] == basin_keys
        if not np.all(found):
            raise ValueError(f"{name}: {int(np.sum(~found))} basin pairs have no regional depth.")
        depths = np.asarray(table.depths)[order][position]
        if args.subbasins:
            depths = depths.astype(np.float32)
        with (args.out / f"{name}.npz.partial").open("wb") as handle:
            np.savez(handle, depths=depths, basin_context_fingerprint=basin.context_fingerprint,
                     region_context_fingerprint=table.context_fingerprint, members=np.array(members))
        (args.out / f"{name}.npz.partial").replace(args.out / f"{name}.npz")
        seconds = time.perf_counter() - start
        print(json.dumps({"region": name, "area_mi2": mask.total_area / 2.589988110336e6, "pairs": int(table.pair_count),
                          "seconds": round(seconds, 1)}), flush=True)
        del kernels, table, depths
        gc.collect()
        if args.subbasins:
            shutil.rmtree(cache)


if __name__ == "__main__":
    main()
