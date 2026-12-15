"""Hourly AORC precipitation and temperature for the 43 reconciled Trinity 2026 sub-basins.

Steps (each resumable, reading the reconciled partition ``reconcile_geometry.py`` writes):

    python basin_series.py plan     --gis <work>/gis --out <work>/series
    python basin_series.py fetch    ... [--variables temperature]   # budget first; refuses above --max-gb
    python basin_series.py extract  ...                             # cache only, never the network

``plan`` prepares the basin (``prepare_basin``, physical-area weighting) and reports, per variable,
the chunks ``plan_basin_series`` lists and the ``StoreFetcher.budget`` of those still missing.
``fetch`` downloads them (rerun to resume). ``extract`` reduces 1979-02-01T01 to 2024-12-31T23 with
``extract_basin_series`` and writes ``trinity-2026-aorc.{json,npz}`` (``write_basin_series``) and the
hourly US-unit record ``trinity-2026-aorc-us.{json,npz}`` (``aorc_basin_record(units="us",
step_hours=1, subbasin_series=True)``), each with its fingerprint.
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import io
import json
import sys
import time
from pathlib import Path

from stochastics._earlier_identifiers import data_directory

import numpy as np

from stochastics.gridded._files import canonical_json_bytes, write_atomically
from stochastics.gridded.basin_geometry import prepare_basin
from stochastics.gridded.basin_series import (
    extract_basin_series,
    plan_basin_series,
    read_basin_series,
    write_basin_series,
)
from stochastics.gridded.cache import ChunkCache
from stochastics.gridded.fetch import StoreFetcher
from stochastics.records.aorc import aorc_basin_record

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _timings import now  # noqa: E402
from _timings import record as timing  # noqa: E402

FIRST_STAMP = "1979-02-01T01"
LAST_STAMP = "2024-12-31T23"
DEFAULT_CACHE = data_directory({}, "", "~/stochastics-data") / "cache"


def load_basin(gis: Path, cache: ChunkCache):
    """Prepare the reconciled basin in the basin file's sub-basin order."""
    report = json.loads((gis / "partition.json").read_text(encoding="utf-8"))
    names = [row["name"] for row in report["subbasins"]]
    return prepare_basin(gis / "watershed-boundary.geojson", subbasins={n: gis / f"{n}.geojson" for n in names},
                         cache=cache)


def record_bytes(record) -> tuple[bytes, bytes]:
    """Return the NPZ and JSON bytes of a chain record (values, validity, calendar, units)."""
    arrays = {"calendar_ticks": record.calendar_ticks}
    meta = {"contract": "trinity-2026.aorc-us-record", "version": "1.0", "record_id": record.record_id,
            "step_hours": record.step_hours, "time_basis": record.time_basis, "units": dict(record.units),
            "columns": {k: list(v) for k, v in record.columns.items()}, "sources": dict(record.sources),
            "fingerprint": record.fingerprint(), "series": []}
    for index, name in enumerate(record.values):
        arrays[f"values_{index}"] = record.values[name]
        arrays[f"valid_{index}"] = record.valid[name]
        meta["series"].append(name)
    buffer = io.BytesIO()
    np.savez_compressed(buffer, **arrays)
    data = buffer.getvalue()
    meta["arrays_sha256"] = hashlib.sha256(data).hexdigest()
    return data, canonical_json_bytes(meta)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("command", choices=("plan", "fetch", "extract", "record"))
    parser.add_argument("--gis", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE)
    parser.add_argument("--variables", nargs="+", default=["precipitation", "temperature"])
    parser.add_argument("--workers", type=int, default=32)
    parser.add_argument("--max-gb", type=float, default=120.0)
    parser.add_argument("--min-free-gb", type=float, default=40.0)
    parser.add_argument("--probe-years", type=int, nargs="*", default=[2015],
                        help="extract: time a one-year extraction per variable for these years first")
    parser.add_argument("--probe-only", action="store_true", help="extract: stop after the one-year probes")
    parser.add_argument("--timings", type=Path, default=None, help="timings CSV (default <out>/../timings.csv)")
    args = parser.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    timings = args.timings or args.out.parent / "timings.csv"
    cache_drive = Path(args.cache_dir).resolve().drive
    out_drive = args.out.resolve().drive
    started = time.perf_counter()
    cache = ChunkCache(args.cache_dir)
    t0 = now()
    basin = load_basin(args.gis, cache)
    timing(timings, f"prepare_basin ({args.command})", t0, now(), items=44, item_unit="polygons",
           drive=cache_drive, notes=f"exact rasterizer, {basin.cell_indices.size} cells, physical-area weights")
    print(f"basin {basin.fingerprint}: {basin.cell_indices.size} cells, {basin.area_m2 / 1e6:.3f} km2, "
          f"{len(basin.subbasin_weights)} sub-basins", flush=True)
    if args.command in ("plan", "fetch"):
        fetcher = StoreFetcher(cache, max_workers=args.workers)
        status = 0
        for variable in args.variables:
            t0 = now()
            keys = plan_basin_series(basin, FIRST_STAMP, LAST_STAMP, cache=cache, variables=(variable,))
            t1 = now()
            report = fetcher.budget(keys)
            t2 = now()
            n_keys = sum(map(len, keys.values()))
            timing(timings, f"plan_basin_series {variable}", t0, t1, items=n_keys, item_unit="chunks",
                   drive=cache_drive)
            timing(timings, f"StoreFetcher.budget {variable}", t1, t2, items=n_keys, item_unit="chunks",
                   drive=cache_drive, notes="bucket listings sampled, 4 prefixes per store")
            print(f"[{variable}] {n_keys} chunks", report.format(), sep="\n", flush=True)
            document = {"variable": variable, "basin": basin.fingerprint, "chunks": n_keys,
                        "budget": dataclasses.asdict(report), "fetch": None}
            refused = (report.bytes_estimated > args.max_gb * 1e9
                       or report.free_disk_bytes - report.bytes_estimated < args.min_free_gb * 1e9)
            document["refused"] = refused
            if args.command == "fetch" and report.objects_to_fetch and not refused:
                def progress(done: int, total: int) -> None:
                    if done % 500 == 0 or done == total:
                        print(f"{time.strftime('%Y-%m-%d %H:%M:%S')} [{variable}] {done}/{total}", flush=True)
                t0 = now()
                fetched = dataclasses.asdict(fetcher.fetch(keys, progress=progress))
                document["fetch"] = fetched
                timing(timings, f"StoreFetcher.fetch {variable}", t0, now(), items=fetched.get("fetched", 0),
                       item_unit="objects", nbytes=fetched.get("bytes_fetched", 0), threads=args.workers,
                       drive=cache_drive, notes="skipped {}, absent {}; anonymous HTTPS, AORC v1.1 bucket".format(
                           fetched.get("skipped"), fetched.get("absent")))
                print(fetched, flush=True)
            elif refused:
                print(f"[{variable}] REFUSED by the size or free-space limit", flush=True)
                status = 2
            (args.out / f"{args.command}-{variable}.json").write_text(
                json.dumps(document, indent=1, sort_keys=True) + "\n", encoding="utf-8")
        return status
    for year in args.probe_years:
        for variable in args.variables:
            t0 = now()
            probe = extract_basin_series(basin, f"{year}-01-01T01", f"{year}-12-31T23", cache=cache,
                                         variables=(variable,))
            timing(timings, f"extract_basin_series {variable} one year ({year})", t0, now(), items=probe.hours,
                   item_unit="hours", drive=cache_drive,
                   notes=f"{len(probe.input_entries)} source objects; {basin.cell_indices.size} cells x "
                         f"{len(basin.subbasin_weights) + 1} weight rows")
    if args.probe_only:
        return 0
    if args.command == "record":
        t0 = now()
        series = read_basin_series(args.out / "trinity-2026-aorc")
        timing(timings, "read_basin_series (digest + fingerprint checks)", t0, now(), items=series.hours,
               item_unit="hours", drive=out_drive)
        return write_record(series, args, timings, out_drive, started)
    t0 = now()
    series = extract_basin_series(basin, FIRST_STAMP, LAST_STAMP, cache=cache, variables=args.variables)
    timing(timings, "extract_basin_series {} 1979-02-01T01..2024-12-31T23".format("+".join(series.variables)), t0,
           now(), items=series.hours * len(series.variables), item_unit="variable-hours", drive=cache_drive,
           notes=f"{len(series.input_entries)} source objects; serial per variable")
    t0 = now()
    fingerprint = write_basin_series(series, args.out / "trinity-2026-aorc")
    timing(timings, "write_basin_series", t0, now(), items=series.hours, item_unit="hours",
           nbytes=(args.out / "trinity-2026-aorc.npz").stat().st_size, drive=out_drive)
    print(f"basin series {fingerprint}", flush=True)
    return write_record(series, args, timings, out_drive, started)


def write_record(series, args, timings: Path, out_drive: str, started: float) -> int:
    """Write the hourly US-unit chain record of the series and time it."""
    t0 = now()
    record = aorc_basin_record(series, step_hours=1.0, units="us", subbasin_series=True,
                               record_id="trinity-2026-aorc-us")
    data, meta = record_bytes(record)
    write_atomically(args.out / "trinity-2026-aorc-us.npz", data)
    write_atomically(args.out / "trinity-2026-aorc-us.json", meta)
    timing(timings, "aorc_basin_record units=us step=1h + write", t0, now(), items=record.calendar_ticks.size,
           item_unit="hours", nbytes=len(data), drive=out_drive)
    print(f"US record {record.fingerprint()}; {time.perf_counter() - started:.0f} s", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
