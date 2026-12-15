"""Time the event path the plugin drives, in package calls, on a study's catalog: load, bind, prepare, generate, write, export.

The stages follow the calls of the plugin's ``prepare``, ``sample-events`` and ``export-event`` actions:

- ``load_catalog``: ``catalog.blob.load_blob`` (the plugin's ``_engine.load_catalog``);
- ``bind``: ``read_geojson_polygon`` of the watershed and domain, ``rasterize``, ``CellWeightMask.restrict`` to the
  observed cells and ``valid_placements`` (``_engine.bind_geometry``);
- ``kernels``: ``ResponseKernels(...).prepare()``; ``prepared_save`` and ``prepared_load``: ``save_prepared`` and
  ``load_prepared`` (the ``prepare`` action and the cache ``sample-events`` restores);
- ``generate``: ``recipe.sst.generate_sst_fixed_quota`` with a ``UniformTranspositionDesign`` at each ``--events``
  size (the plugin's default fixed-quota generator), repeated, the first call kept apart as the cold call;
- ``write_recipe``: ``recipe.parquet.write_recipe`` of the largest recipe;
- ``export_dss``: per storm, the catalog block as ``exports.dss.ShgGrids`` (millimetres, NaN off the observed cells)
  and ``export_storm`` in the ``flat`` layout, over ``--export-storms`` storms: the DSS writing of ``export-event``'s
  ``dss-precipitation``. A study catalog on the 4-km grid holds cell means, not AORC counts, so
  ``grids_from_extracted_storm`` refuses its blocks and ``export-event`` re-extracts the storm from the AORC cache
  (``dss_grid_source`` ``aorc-cache``); that extraction and the normalization scaling are timed through the plugin's
  own action (``plugin_actions.py``), not here.

Each stage records wall seconds, CPU seconds of the process (and so vCPU), the peak resident memory sampled every
0.1 s, and the bytes written where it writes. The script times these calls only; a recipe composer that builds on them is timed by its own caller.

Usage::

    python benchmarks/sop/event_path.py PERF/studies/duwamish-sop-v1.json --events 1000 20000 93000 \\
        --out PERF/receipts
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import tempfile
import time
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "suite"))
import _locks  # noqa: E402
from run_timed import TreeSampler  # noqa: E402

__all__ = ["Meter", "folder_bytes"]


def folder_bytes(path: Path) -> int:
    """Return the bytes of every file under a folder (or of one file)."""
    path = Path(path)
    if path.is_file():
        return path.stat().st_size
    return sum(item.stat().st_size for item in path.rglob("*") if item.is_file())


class Meter:
    """Measure named stages of this process: wall, CPU, vCPU and the sampled peak resident memory."""

    def __init__(self, interval: float = 0.1) -> None:
        import psutil  # noqa: PLC0415

        self._process = psutil.Process()
        self._sampler = TreeSampler(os.getpid(), interval)
        self.stages: list[dict] = []

    def __enter__(self) -> Meter:
        self._sampler.start()
        return self

    def __exit__(self, *exc) -> None:
        self._sampler.stop()
        samples = self._sampler.samples
        for stage in self.stages:
            inside = [s.rss_bytes for s in samples if stage["_start"] <= s.time <= stage["_end"]]
            stage["peak_rss_gb"] = max(inside) / 1e9 if inside else stage["rss_gb_after"]
            del stage["_start"], stage["_end"]

    def _cpu(self) -> float:
        times = self._process.cpu_times()
        return times.user + times.system

    @contextmanager
    def stage(self, name: str, **details):
        """Measure the body of a ``with`` block as one stage; ``details`` go into its record (the body may add more)."""
        record = {"stage": name, **details}
        cpu, wall, start = self._cpu(), time.perf_counter(), time.time()
        try:
            yield record
        finally:
            seconds, used = time.perf_counter() - wall, self._cpu() - cpu
            record.update({"wall_seconds": seconds, "cpu_seconds": used, "vcpu": used / seconds if seconds > 0 else 0.0,
                           "rss_gb_after": self._process.memory_info().rss / 1e9, "_start": start, "_end": time.time()})
            self.stages.append(record)


def run(study_file: Path, events: list[int], repeats: int, strata: int, export_storms: int, scratch: Path,
        polygon_crs: str, seed: int) -> dict:
    """Run the stages and return their records."""
    import numpy as np  # noqa: PLC0415

    study = json.loads(Path(study_file).read_text(encoding="utf-8"))
    catalog_path = Path(study["data_dir"]) / "catalog" / f"{study['name']}.catalog"
    with Meter() as meter:
        with meter.stage("import"):
            from stochastics.gridded.mirror.extract import footprint_lower_left
            from stochastics.catalog.blob import load_blob
            from stochastics.catalog.readers import read_geojson_polygon
            from stochastics.exports.dss import ShgGrids, export_storm
            from stochastics.geometry.spatial import rasterize, valid_placements
            from stochastics.recipe import GridDeclaration
            from stochastics.recipe.parquet import write_recipe
            from stochastics.recipe.sst import generate_sst_fixed_quota
            from stochastics.transposition.designs import UniformTranspositionDesign
            from stochastics.transposition.kernels import ResponseKernels
            from stochastics.transposition.prepared import load_prepared, save_prepared
        with meter.stage("load_catalog", catalog_bytes=catalog_path.stat().st_size) as record:
            catalog, header, data_valid = load_blob(catalog_path)
            record["storms"] = len(catalog.storms)
        with meter.stage("bind") as record:
            crs = catalog.grid.crs
            watershed = rasterize(read_geojson_polygon(study["watershed"], source_crs=polygon_crs, target_crs=crs), catalog.grid)
            domain = rasterize(read_geojson_polygon(study["domain"], source_crs=polygon_crs, target_crs=crs), catalog.grid).restrict(data_valid)
            region = valid_placements(watershed, domain)
            record["placements"] = len(region.placement_indices)
        with meter.stage("kernels"):
            kernels = ResponseKernels(catalog, watershed, region, None).prepare()
        prepared = scratch / "prepared.npz"
        with meter.stage("prepared_save") as record:
            save_prepared(kernels, prepared)
            record["bytes"] = folder_bytes(prepared)
        with meter.stage("prepared_load"):
            kernels, _ = load_prepared(prepared, catalog, watershed, region)
        hours = float(study.get("recipe", {}).get("critical_duration_hours", 72.0))
        window = max(storm.steps for storm in catalog.storms) + 1  # a storm's intervals after its start instant fit
        grid = GridDeclaration(1.0, window, hours, antecedent_offset_steps=0, unit_system="Metric")
        recipe = None
        for size in events:
            per_stratum = max(1, size // strata)
            for repeat in range(repeats):
                design = UniformTranspositionDesign(strata_count=strata)
                with meter.stage("generate", events=per_stratum * strata, repeat=repeat) as record:
                    recipe = generate_sst_fixed_quota(design, catalog, kernels, grid=grid, events_per_stratum=per_stratum,
                                                      master_seed=seed)
        for record in meter.stages:
            if record["stage"] == "generate":
                record["ms_per_event"] = 1000.0 * record["wall_seconds"] / record["events"]
        target = scratch / "recipe"
        with meter.stage("write_recipe", events=per_stratum * strata) as record:
            write_recipe(target, recipe)
        record["bytes"] = folder_bytes(target)
        exports = scratch / "dss"
        exports.mkdir(exist_ok=True)
        picks = np.linspace(0, len(catalog.storms) - 1, min(export_storms, len(catalog.storms))).astype(int)
        with meter.stage("export_dss", storms=len(picks)) as record:
            for index in picks:
                storm = catalog.storms[int(index)]
                _, rows, columns = storm.shape
                lower_left_x, lower_left_y = footprint_lower_left(catalog.grid, storm.footprint_row, storm.footprint_column)
                observed = np.asarray(data_valid[storm.footprint_row:storm.footprint_row + rows,
                                                 storm.footprint_column:storm.footprint_column + columns], dtype=bool)
                values = np.asarray(storm.block, dtype=np.float64).copy()
                values[:, ~observed] = np.nan
                grids = ShgGrids(variable="precipitation", window_start=np.datetime64(storm.storm_date, "s"), values=values,
                                 lower_left_x=lower_left_x, lower_left_y=lower_left_y)
                export_storm(exports / str(int(index)), area_name="SHG", precipitation=grids, layout="flat")
        record["bytes"] = folder_bytes(exports)
    for record in meter.stages:
        if record["stage"] == "export_dss":
            record["ms_per_storm"] = 1000.0 * record["wall_seconds"] / max(record["storms"], 1)
    return {"study": study["name"], "catalog": {"name": catalog_path.name, "bytes": catalog_path.stat().st_size},
            "strata": strata, "repeats": repeats, "seed": seed, "stages": meter.stages}


def main(argv: list[str] | None = None) -> int:
    """Run the event path under the heavy-I/O lock and write a receipt."""
    from _receipt import write_receipt  # noqa: PLC0415

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("study", type=Path)
    parser.add_argument("--events", type=int, nargs="+", default=[1000, 20000])
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--strata", type=int, default=10)
    parser.add_argument("--export-storms", type=int, default=20)
    parser.add_argument("--polygon-crs", default="EPSG:4326")
    parser.add_argument("--seed", type=int, default=20261125)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--holder", "--session", dest="holder", default="benchmark", help="the holder written into the lock file")
    parser.add_argument("--wait-minutes", type=float, default=0.0)
    parser.add_argument("--queue-line", default=None, help="the line listed in heavy-io.queue while waiting; default the holder and the run")
    args = parser.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    scratch = Path(tempfile.mkdtemp(prefix="event-path-", dir=args.out))
    try:
        with _locks.held("heavy-io.lock", args.holder, wait_seconds=60 * args.wait_minutes, queue="heavy-io.queue",
                     queue_line=args.queue_line or f"{args.holder}: event path {args.study.stem}", blocked_by=("full-suite.lock",),
                         note=f"event path {args.study.stem}") as lock:
            lock_text = lock.read_text(encoding="utf-8")
            payload = run(args.study, args.events, args.repeats, args.strata, args.export_storms, scratch, args.polygon_crs, args.seed)
    finally:
        shutil.rmtree(scratch, ignore_errors=True)
    payload["lock"] = lock_text
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    path = write_receipt("sop-event-path", payload["study"], payload, output=args.out / f"sop-event-path-{payload['study']}-{stamp}.json")
    for record in payload["stages"]:
        extra = f", {record['ms_per_event']:.2f} ms/event" if "ms_per_event" in record else ""
        print(f"{record['stage']:<14} {record['wall_seconds']:8.2f} s  vCPU {record['vcpu']:.2f}  peak {record['peak_rss_gb']:.2f} GB{extra}")
    print(path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
