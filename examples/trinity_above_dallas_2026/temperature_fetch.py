"""Fetch the AORC 2-m temperature chunks over the Trinity transposition-domain window.

The tiles are the precipitation mirror's: the chunk keys the precipitation scan of the Trinity
catalog read (``scan_chunk_keys`` over ``trinity.geometry``'s window, window starts
1979-02-01T00 to 2024-12-31T23, 72-hour windows), renamed from ``APCP_surface`` to
``TMP_2maboveground`` after checking that each store lays the two arrays out alike. The
temperature cache is therefore a superset of every basin and storm block the precipitation
catalog reads.

    python temperature_fetch.py budget   [--report fetch-budget.json]
    python temperature_fetch.py fetch    [--report fetch.json] [--workers 32]

``fetch`` is resumable: rerun it after an interruption and it requests only the objects still
missing (``StoreFetcher.fetch``). It refuses to start when the budget exceeds ``--max-gb`` or would
leave less than ``--min-free-gb`` on the cache volume.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import sys
import time
from pathlib import Path

from stochastics._earlier_identifiers import data_directory

from stochastics.gridded.aorc import PRECIPITATION_VARIABLE, TEMPERATURE_VARIABLE
from stochastics.gridded.cache import ChunkCache
from stochastics.gridded.fetch import StoreFetcher
from stochastics.gridded.scan import parse_hour, scan_chunk_keys, touched_store_years
from stochastics.gridded.scan_geometry import read_geometry
from stochastics.gridded.stamps import read_store_coordinates

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _timings import now  # noqa: E402
from _timings import record as timing  # noqa: E402

FIRST_START = "1979-02-01T00"
LAST_START = "2024-12-31T23"
DURATION_H = 72


def temperature_keys(cache: ChunkCache, geometry_path: Path) -> dict[int, list[str]]:
    """Return the temperature keys of the precipitation mirror's tiles, store by store."""
    geometry = read_geometry(geometry_path)
    first, last = parse_hour(FIRST_START), parse_hour(LAST_START)
    keys = scan_chunk_keys(cache, geometry.grid.window, first, last, DURATION_H)
    result = {}
    for year, year_keys in keys.items():
        metadata = read_store_coordinates(cache, year).metadata
        p, t = metadata.array(PRECIPITATION_VARIABLE), metadata.array(TEMPERATURE_VARIABLE)
        if (p.shape, p.chunks, p.dimension_separator) != (t.shape, t.chunks, t.dimension_separator):
            raise ValueError(f"{year}: {TEMPERATURE_VARIABLE} is not laid out like {PRECIPITATION_VARIABLE}.")
        result[year] = [TEMPERATURE_VARIABLE + key.removeprefix(PRECIPITATION_VARIABLE) for key in year_keys]
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("command", choices=("budget", "fetch"))
    parser.add_argument("--geometry", type=Path, default=data_directory({}, "", "~/stochastics-data") / "trinity" / "trinity.geometry")
    parser.add_argument("--cache-dir", type=Path, default=None)
    parser.add_argument("--workers", type=int, default=32)
    parser.add_argument("--report", type=Path, default=None)
    parser.add_argument("--max-gb", type=float, default=120.0)
    parser.add_argument("--min-free-gb", type=float, default=40.0)
    parser.add_argument("--timings", type=Path, default=None)
    args = parser.parse_args(argv)
    t_start = now()
    started = time.perf_counter()
    cache = ChunkCache(args.cache_dir)
    fetcher = StoreFetcher(cache, max_workers=args.workers)
    snapshot = fetcher.probe_stores(touched_store_years(FIRST_START, LAST_START, DURATION_H))
    for year, entry in snapshot.items():
        if entry is not None:
            fetcher.ensure_metadata(year)
    year_keys = temperature_keys(cache, args.geometry)
    t_plan = now()
    report = fetcher.budget(year_keys)
    if args.timings:
        n = sum(len(v) for v in year_keys.values())
        drive = str(cache.root.resolve().drive)
        timing(args.timings, "domain temperature: probe + metadata + scan_chunk_keys", t_start, t_plan, items=n,
               item_unit="chunks", drive=drive)
        timing(args.timings, "domain temperature: StoreFetcher.budget", t_plan, now(), items=n, item_unit="chunks",
               drive=drive, notes=f"estimated {report.bytes_estimated / 1e9:.1f} GB")
    print(report.format(), flush=True)
    document = {"command": args.command, "cache_root": str(cache.root), "budget": dataclasses.asdict(report),
                "keys": sum(len(v) for v in year_keys.values()), "first_start": FIRST_START,
                "last_start": LAST_START, "duration_h": DURATION_H, "fetch": None}
    after_free = report.free_disk_bytes - report.bytes_estimated
    refused = report.bytes_estimated > args.max_gb * 1e9 or after_free < args.min_free_gb * 1e9
    document["refused"] = refused
    if args.command == "fetch" and not refused:
        def progress(done: int, total: int) -> None:
            if done % 2000 == 0 or done == total:
                print(f"{time.strftime('%Y-%m-%d %H:%M:%S')} {done}/{total}", flush=True)
        result = fetcher.fetch(year_keys, progress=progress)
        document["fetch"] = dataclasses.asdict(result)
        print(result, flush=True)
    elif refused:
        print(f"REFUSED: estimated {report.bytes_estimated / 1e9:.1f} GB, free after {after_free / 1e9:.1f} GB",
              flush=True)
    document["elapsed_seconds"] = time.perf_counter() - started
    if args.report:
        args.report.write_text(json.dumps(document, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return 2 if refused and args.command == "fetch" else 0


if __name__ == "__main__":
    sys.exit(main())
