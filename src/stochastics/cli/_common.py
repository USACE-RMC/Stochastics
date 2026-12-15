"""Helpers shared by the ``stochastics gridded`` subcommands.

The archive, catalog, and basin subcommands of ``stochastics gridded`` live in
``stochastics.cli.gridded``, ``stochastics.cli.catalog``, and ``stochastics.cli.basin``; this
module holds what more than one of them uses: the program name their messages begin with, the run
report writer, the budget-approved fetch, the shared option groups, and the warning line.

This module is private to ``stochastics.cli``; its names may change without notice.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import math
import sys
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, TextIO

from stochastics.gridded.aorc import AORC_BUCKET_URL
from stochastics.gridded.cache import ChunkCache
from stochastics.gridded.fetch import BudgetReport, FetchResult, HttpObjectSource, StoreFetcher
from stochastics.gridded.scan import numeric_environment

PROGRAM = "stochastics gridded"
"""The command that every archive, catalog, and basin message names, followed by the subcommand."""

PROGRESS_SECONDS = 10.0
"""Shortest interval, in seconds, between two progress lines of a long command."""

DEFAULT_FLAG_THRESHOLD_IN = 10.0
"""Default ``--flag-threshold`` of the commands that report implausible hourly values, in inches; it equals
``stochastics.gridded.quality.DEFAULT_THRESHOLD_IN``, which the command line does not import at startup."""


def flag_threshold(text: str) -> float:
    """Return a ``--flag-threshold`` value, refusing text that is not a finite positive number of inches."""
    try:
        value = float(text)
    except ValueError:
        value = math.nan
    if not (math.isfinite(value) and value > 0.0):
        raise argparse.ArgumentTypeError(f"must be a finite positive number of inches; got {text!r}")
    return value


def write_report(path: str | None, document: Mapping[str, Any]) -> None:
    """Write a run report as JSON with sorted keys when a path was given."""
    if path is None:
        return
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(document, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def budget_and_fetch(fetcher: StoreFetcher, year_keys: Mapping[int, Sequence[str]], *, budget_only: bool,
                     confirmed: bool, out: TextIO) -> tuple[int, BudgetReport, FetchResult | None]:
    """Print the budget report of a planned fetch, then fetch only when the fetch was confirmed."""
    report = fetcher.budget(year_keys)
    print(report.format(), file=out, flush=True)
    if budget_only:
        return 0, report, None
    if not confirmed:
        print("Nothing was fetched. Review the budget report, then rerun with --yes to fetch or with "
              "--budget-only to report without fetching.", file=out, flush=True)
        return 2, report, None
    started = time.perf_counter()
    last = [started]

    def progress(done: int, total: int) -> None:
        now = time.perf_counter()
        if done == total or now - last[0] >= PROGRESS_SECONDS:
            last[0] = now
            print(f"Fetched {done:,} of {total:,} objects ({now - started:.0f} s).", file=out, flush=True)

    result = fetcher.fetch(year_keys, progress=progress)
    print(f"Fetch complete: {result.fetched:,} objects fetched ({result.bytes_fetched / 1e9:.2f} GB), "
          f"{result.absent:,} absent at the source, {result.skipped:,} already cached, "
          f"{result.elapsed_seconds:.0f} s.", file=out, flush=True)
    return 0, report, result


def fetcher_for(arguments: argparse.Namespace) -> tuple[ChunkCache, StoreFetcher]:
    """Return the cache and fetcher that the download options select.

    ``--source https`` reads the anonymous root that ``--base-url`` names; ``--source s3`` reads the
    credentialed mirror that the ``AORC_S3_*`` or ``AORC_AWS_*`` environment variables name, and refuses a
    ``--base-url`` given with it.
    """
    cache = ChunkCache(arguments.cache_dir)
    if getattr(arguments, "source", "https") != "s3":
        return cache, StoreFetcher(cache, HttpObjectSource(arguments.base_url), max_workers=arguments.workers)
    if arguments.base_url != AORC_BUCKET_URL:
        raise ValueError("--base-url names an anonymous root; with --source s3 the AORC_S3_* or AORC_AWS_* "
                         "environment variables name the mirror.")
    from stochastics.gridded.s3 import S3ObjectSource

    return cache, StoreFetcher(cache, S3ObjectSource.from_environment(), max_workers=arguments.workers)


def plain_document(report: Any) -> dict[str, Any]:
    """Return a dataclass report as a JSON-ready dictionary with paths written as text."""
    return {name: str(value) if isinstance(value, Path) else value for name, value in dataclasses.asdict(report).items()}


def mirror_environment() -> dict[str, Any]:
    """Return the numerical environment of a command plus the GDAL, PROJ, rasterio, and shapely versions."""
    environment = dict(numeric_environment())
    try:
        import rasterio  # the geo extra
        import shapely
    except ImportError:
        return environment
    environment.update({"gdal": str(rasterio.__gdal_version__), "rasterio": str(rasterio.__version__),
                        "shapely": str(shapely.__version__)})
    proj = getattr(rasterio, "__proj_version__", None)
    if isinstance(proj, str) and proj:
        environment["proj"] = proj
    return environment


def warn(command: str, message: str) -> None:
    """Print one warning line of a command that succeeds on standard error."""
    print(f"{PROGRAM} {command}: warning: {message}", file=sys.stderr, flush=True)


def download_options(command: argparse.ArgumentParser) -> None:
    """Add the cache, source, report, and confirmation options of a command that downloads."""
    command.add_argument("--cache-dir", help="chunk cache root (default: STOCHASTICS_CACHE_DIR or the platform cache "
                                             "directory)")
    command.add_argument("--base-url", default=AORC_BUCKET_URL, help="root URL of the yearly AORC stores (default: the "
                                                                     "public bucket)")
    command.add_argument("--source", choices=("https", "s3"), default="https",
                         help="https reads the anonymous root that --base-url names (default); s3 reads a credentialed "
                              "mirror that the AORC_S3_* or AORC_AWS_* environment variables name")
    command.add_argument("--workers", type=int, default=16, help="concurrent downloads (default: 16)")
    command.add_argument("--report", help="write a JSON run report to this path")
    confirmation = command.add_mutually_exclusive_group()
    confirmation.add_argument("--budget-only", action="store_true", help="print the budget report and fetch nothing")
    confirmation.add_argument("--yes", action="store_true", help="fetch after printing the budget report")


def range_options(command: argparse.ArgumentParser) -> None:
    """Add the geometry and window range options of a command that plans a scan."""
    command.add_argument("--geometry", required=True, help="scan geometry directory")
    command.add_argument("--first-start", required=True, help="first window start, YYYY-MM-DDTHH")
    command.add_argument("--last-start", required=True, help="last window start, YYYY-MM-DDTHH")
    command.add_argument("--duration", type=int, required=True, help="window duration in hours")
