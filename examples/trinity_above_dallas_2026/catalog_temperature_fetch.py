"""Fetch only the AORC 2-m temperature chunks a catalog's temperature blocks read.

For every storm of a catalog blob, the chunks of its daily-mean temperature block: the storm's footprint tiles
(through the catalog's sampling map) over the calendar days from the day holding its event window start (the storm
date minus the antecedent offset) through up to ``--days`` days, on the storm's real dates. The objects already in
any cache root (the write root first, then each ``--read-cache-dir`` in order) are skipped, and the rest are written
to ``--cache-dir`` only, so a precipitation mirror on one volume and a temperature mirror on another read as one cache.

    python catalog_temperature_fetch.py budget --blob <catalog> --sampling-map <map> --cache-dir <D root>
        --read-cache-dir <C root> [--report budget.json] [--timings timings.csv]
    python catalog_temperature_fetch.py fetch  ... [--workers 32] [--max-gb 150] [--min-free-gb 40]

``fetch`` is resumable (``StoreFetcher.fetch`` requests only the objects still missing) and refuses to start when
the estimate exceeds ``--max-gb`` or would leave less than ``--min-free-gb`` free on the write volume.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import os
import sys
import time
from pathlib import Path

from stochastics._timings import TimingLog
from stochastics.gridded.cache import ChunkCache
from stochastics.gridded.fetch import StoreFetcher
from stochastics.gridded.mirror.extract import read_sampling_map
from stochastics.gridded.scan import uncached_objects
from stochastics.gridded.temperature import DailyTemperatureExtractor
from stochastics.catalog.blob import read_blob_header


def main(argv: list[str] | None = None) -> int:
    """Run the budget or the fetch."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("command", choices=("budget", "fetch"))
    parser.add_argument("--blob", type=Path, required=True)
    parser.add_argument("--sampling-map", type=Path, required=True)
    parser.add_argument("--cache-dir", type=Path, required=True, help="cache root the fetch writes to")
    parser.add_argument("--read-cache-dir", type=Path, action="append", default=[],
                        help="further cache roots read (never written), in order")
    parser.add_argument("--days", type=int, default=21)
    parser.add_argument("--antecedent-hours", type=int, default=0)
    parser.add_argument("--workers", type=int, default=32)
    parser.add_argument("--max-gb", type=float, default=150.0)
    parser.add_argument("--min-free-gb", type=float, default=40.0)
    parser.add_argument("--report", type=Path)
    parser.add_argument("--timings", type=Path)
    args = parser.parse_args(argv)
    log = TimingLog(args.timings, drive=str(args.cache_dir.resolve().anchor))
    started = time.time()
    header = read_blob_header(args.blob)
    cache = ChunkCache(args.cache_dir, read_roots=args.read_cache_dir)
    extractor = DailyTemperatureExtractor(cache, read_sampling_map(args.sampling_map), days=args.days,
                                          antecedent_hours=args.antecedent_hours)
    dates = [storm.storm_date for storm in header.storms]
    planned = extractor.required_chunks(dates)
    year_keys = {year: [key for key in keys if not (cache.is_cached(year, key) or cache.is_absent(year, key))]
                 for year, keys in planned.items()}
    year_keys = {year: keys for year, keys in year_keys.items() if keys}
    total = sum(len(keys) for keys in planned.values())
    missing = uncached_objects(cache, planned)
    log.record("temperature-fetch-plan", started, time.time(), items=total,
               notes=f"{len(dates)} storms, {args.days} days; {missing} chunks not in any root")
    begun = time.time()
    fetcher = StoreFetcher(cache, max_workers=args.workers)
    report = fetcher.budget(year_keys)
    log.record("temperature-fetch-budget", begun, time.time(), items=report.objects_to_fetch,
               notes=f"estimated {report.bytes_estimated / 1e9:.2f} GB to fetch")
    print(report.format(), flush=True)
    after = report.free_disk_bytes - report.bytes_estimated
    refused = report.bytes_estimated > args.max_gb * 1e9 or after < args.min_free_gb * 1e9
    document = {"command": args.command, "cache_root": os.fspath(args.cache_dir),
                "read_roots": [os.fspath(path) for path in args.read_cache_dir], "storms": len(dates),
                "days": args.days, "antecedent_hours": args.antecedent_hours, "planned_objects": total,
                "missing_objects": missing, "budget": dataclasses.asdict(report), "refused": refused, "fetch": None}
    if args.command == "fetch" and not refused:
        begun = time.time()

        def progress(done: int, count: int) -> None:
            if done % 2000 == 0 or done == count:
                print(f"{time.strftime('%Y-%m-%d %H:%M:%S')} {done}/{count}", flush=True)

        result = fetcher.fetch(year_keys, progress=progress)
        document["fetch"] = dataclasses.asdict(result)
        fetched = getattr(result, "bytes_fetched", None)
        log.record("temperature-fetch", begun, time.time(), items=report.objects_to_fetch, threads=args.workers,
                   notes=f"{result}" if fetched is None else f"{fetched / 1e9:.2f} GB")
        print(result, flush=True)
    elif refused:
        print(f"REFUSED: estimated {report.bytes_estimated / 1e9:.1f} GB, {after / 1e9:.1f} GB free after", flush=True)
    if args.report:
        args.report.write_text(json.dumps(document, indent=2, sort_keys=True, default=str) + "\n", encoding="utf-8")
    return 2 if refused and args.command == "fetch" else 0


if __name__ == "__main__":
    sys.exit(main())
