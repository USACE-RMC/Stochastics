"""Run the ``pot_catalog`` step on a cut-down window: the first ``--storms`` storm groups, into a scratch folder.

The study's catalog and tables are pointed at ``--out`` (``dataclasses.replace``); its hourly record, geometry, sampling
map and caches are only read, so the study's own catalog and tables are never touched. ``chosen_storms`` is limited to
the first ``--storms`` groups of the full selection (deepest first, as the step keeps them), so the window is the same
work per storm as the full step. ``--mode time`` runs it under ``cProfile`` (the summary of ``profile_step``);
``--mode wall`` runs it plain ``--repeats`` times and records wall, CPU and the written blob's SHA-256, for the
before-and-after receipts of an optimization.

Usage::

    python benchmarks/sop/pot_catalog_window.py PERF/studies/duwamish-sop-v2.json --storms 100 --mode wall --out PERF/window
"""

from __future__ import annotations

import argparse
import cProfile
import dataclasses
import hashlib
import pstats
import shutil
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "suite"))
import profile_step  # noqa: E402

__all__ = ["limited", "scratch_study"]


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        while block := handle.read(8 << 20):
            digest.update(block)
    return digest.hexdigest()


def limited(chosen, storms: int):
    """Return ``chosen_storms`` cut to its first ``storms`` storms (the deepest), the rest of its answer unchanged."""

    def first(*args, **kwargs):
        starts, depths, hours = chosen(*args, **kwargs)
        return starts[:storms], depths[:storms], hours

    return first


def scratch_study(study, out: Path, cache_root: Path | None = None):
    """Return the study with its catalog and output folder in ``out``, the step's inputs among its tables copied there.

    With ``cache_root`` the study's AORC cache is that folder alone (no further read roots), so a fetch starts from it as
    it is: an empty folder times a cold fetch.
    """
    out.mkdir(parents=True, exist_ok=True)
    changes = {"out_dir": out / "out", "catalog": out / "catalog" / Path(study.catalog).name}
    if cache_root is not None:
        changes |= {"aorc_cache": Path(cache_root), "catalog_build": dataclasses.replace(study.catalog_build, read_cache_dirs=())}
    moved = dataclasses.replace(study, **changes)
    moved.tables.mkdir(parents=True, exist_ok=True)
    shutil.copy2(study.tables / "pot_threshold_choice.json", moved.tables / "pot_threshold_choice.json")
    return moved


def run(study_file: Path, storms: int, out: Path, mode: str, repeats: int, cache_root: Path | None = None) -> dict:
    """Run the cut-down step and return its record."""
    from stochastics.study.sst_run import load_study  # noqa: PLC0415
    from stochastics.study.sst_steps import catalog_build, common, pot_build  # noqa: PLC0415

    study = scratch_study(load_study(study_file), out, cache_root)
    original, verdict = pot_build.chosen_storms, catalog_build._storms_verdict
    pot_build.chosen_storms = limited(original, storms)
    # A window of a few storms grades "storms a year" as a fail and the step would stop before writing; the window
    # records the step's verdict but always writes.
    catalog_build._storms_verdict = lambda *a, **k: dataclasses.replace(verdict(*a, **k), grade="pass")
    try:
        record = {"study": study.name, "storms": storms, "mode": mode, "cache_root": None if cache_root is None else str(cache_root), "runs": []}
        if cache_root is not None:
            # A new cache holds no store availability snapshot; a real build has one from its archive_fetch step. Taken
            # before the timed part, so the window times the temperature plan and fetch alone.
            from stochastics.gridded.fetch import StoreFetcher  # noqa: PLC0415
            from stochastics.study.sst_steps.day_cube import FIRST_DAY  # noqa: PLC0415

            seeded = time.perf_counter()
            first, last = int(FIRST_DAY[:4]), int(FIRST_DAY[:4]) + int(round(pot_build.START_DAYS / 365.25)) + 1
            seeder = StoreFetcher(catalog_build._cache(study))
            present = seeder.probe_stores(list(range(first - 1, last + 1)))
            for year, store in sorted(present.items()):
                if store is not None:
                    seeder.ensure_metadata(year)  # the store's metadata and coordinates, as archive_fetch leaves them
            record["seed_seconds"] = time.perf_counter() - seeded
        for repeat in range(repeats if mode == "wall" else 1):
            if study.catalog.exists():
                study.catalog.unlink()
            profiler = cProfile.Profile() if mode == "time" else None
            cpu, wall = time.process_time(), time.perf_counter()
            if profiler is not None:
                profiler.enable()
            verdicts = catalog_build.run_pot_catalog(study, common.NO_PROGRESS)
            if profiler is not None:
                profiler.disable()
            wall, cpu = time.perf_counter() - wall, time.process_time() - cpu
            run_record = {"repeat": repeat, "wall_seconds": wall, "process_cpu_seconds": cpu,
                          "blob_bytes": study.catalog.stat().st_size, "blob_sha256": _sha256(study.catalog),
                          "verdicts": [(v.check, v.grade) for v in verdicts]}
            if profiler is not None:
                stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
                raw = out / f"pot_catalog-{storms}-{stamp}.prof"
                profiler.dump_stats(raw)
                stats = pstats.Stats(profiler).stats
                run_record |= {"profile_file": raw.name, "by_module": profile_step.by_module(stats)[:30],
                               "top_own": profile_step.top_functions(stats, "own", 30),
                               "top_cumulative": profile_step.top_functions(stats, "cumulative", 40)}
            record["runs"].append(run_record)
    finally:
        pot_build.chosen_storms, catalog_build._storms_verdict = original, verdict
    return record


def main(argv: list[str] | None = None) -> int:
    """Run and write a receipt."""
    from _receipt import write_receipt  # noqa: PLC0415

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("study", type=Path)
    parser.add_argument("--storms", type=int, default=100)
    parser.add_argument("--mode", choices=("time", "wall"), required=True)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--label", default="")
    parser.add_argument("--cache-root", type=Path, default=None,
                        help="the AORC cache to read and fill, alone (an empty folder times a cold fetch); default the study's")
    args = parser.parse_args(argv)
    record = run(args.study, args.storms, args.out, args.mode, args.repeats, args.cache_root)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    side = f"{record['study']}-{args.storms}-{args.mode}{'-' + args.label if args.label else ''}"
    path = write_receipt("sop-pot-catalog-window", side, record, output=args.out / f"sop-pot-catalog-window-{side}-{stamp}.json")
    for run_record in record["runs"]:
        print(f"repeat {run_record['repeat']}: {run_record['wall_seconds']:.1f} s wall, {run_record['process_cpu_seconds']:.1f} s CPU, "
              f"blob {run_record['blob_sha256'][:12]}")
    print(path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
