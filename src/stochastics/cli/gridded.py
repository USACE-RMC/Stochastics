"""Run the ``stochastics gridded`` command line.

The command runs the gridded data plane from a shell, as ``stochastics gridded`` or as
``python -m stochastics.gridded``. This module holds the archive subcommands and assembles the
command; ``stochastics.cli.catalog`` adds ``catalog``, ``quality`` and ``catalog-temperature``, and
``stochastics.cli.basin`` adds the fixed-basin subcommands ``basin-scan``, ``arf``,
``top-storms``, and ``catalog-diagnostics``.

- ``geometry`` builds the scan geometry artifact of a transposition domain and a watershed. It
  probes the archive store that the construction reads, reports the download budget of the probe,
  fetches the probe after confirmation, and writes a ``<name>.geometry`` directory. It needs the
  ``geo`` extra; its area-fraction kernel is computed in Python.
- ``fetch`` reports the download budget of a scan, the precipitation chunks that the windows from
  ``--first-start`` through ``--last-start`` read over a scan geometry's grid, and fetches them
  after confirmation.
- ``scan`` scans every window start from ``--first-start`` through ``--last-start`` over a scan
  geometry from cached chunks only. It writes a checkpoint per calendar year and the combined
  candidate table into the work directory ``<work root>/<scan id>``, and a rerun reuses the
  complete years.
- ``products`` writes the observed annual-maximum, transposed-maximum, and cross-check scan
  products of a finished scan from its candidate table and year checkpoints, and compares each
  product with the file of the same name in ``--reference-dir`` when that option is given.
- ``stats`` writes the stormhub storm statistics table of a range, one row per candidate start
  every ``--check-every`` hours, from cached chunks. It keeps each completed calendar year as a
  checkpoint in the work directory ``<work root>/<stats id>``, and a rerun reuses the completed
  years. Interrupted with Ctrl+C, it stops within one stamp read per running year, keeps the
  completed years, and fails with one line. Beside the table it writes ``<stem>.stats-flags.csv``,
  a report of the hourly values of at least ``--flag-threshold`` inches that the statistics read;
  nothing is filtered. Both files' locations are checked before anything is computed; when the
  report still cannot be written after the table is complete, the command prints one warning line
  and succeeds, and rerunning it with the same arguments writes the report from the checkpoints.
  It needs the ``geo`` extra.
- ``rank`` ranks the windows of a storm statistics table the way stormhub does and writes the
  ranking table.
- ``sampling-map`` builds the 4-km SHG sampling map of a scan geometry's domain, the
  nearest-neighbor correspondence that stormhub builds apply when they reproject storms, and
  writes ``<name>.shg4k`` beside the geometry. It needs the ``geo`` extra.
- ``catalog`` and ``quality`` write and check catalog blobs, and ``catalog-temperature`` rewrites a blob
  as version 2.0 with each storm's daily-mean temperature; ``stochastics.cli.catalog`` describes them.
- ``basin-scan``, ``arf``, ``top-storms``, and ``catalog-diagnostics`` scan a fixed basin and
  report on its storms; ``stochastics.cli.basin`` describes them.

``--flag-threshold`` must be a finite positive number of inches; any other value is an argument
error.

``geometry``, ``fetch`` and ``basin-scan`` read the anonymous root that ``--base-url`` names or, with
``--source s3``, a credentialed mirror that the ``AORC_S3_*`` or ``AORC_AWS_*`` environment variables name
(``stochastics.gridded.s3``).

A command that downloads prints its budget report first and fetches nothing unless ``--yes`` is
given; ``--budget-only`` prints the report and exits with status 0, and a command given neither
flag fetches nothing and exits with status 2. ``products`` exits with status 1 when a product
differs from its reference file or has none. ``--report PATH`` writes the quantities a command
prints as JSON; the report is a run log, not one of the artifacts the forcing contracts specify.
A failing command prints one line that begins with ``stochastics gridded <subcommand>:`` and
exits with status 1, including a command that meets a damaged ZIP archive or zstd frame or runs
out of memory.
"""

from __future__ import annotations

import argparse
import dataclasses
import sys
import time
import zipfile
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import TextIO

import zstandard

from stochastics.gridded.cache import ChunkCache
from stochastics.gridded.mirror.ranking import DEFAULT_RANKING_PROFILE, RANKING_PROFILES
from stochastics.gridded.products import compare_with_reference, emit_scan_products
from stochastics.gridded.scan import (
    DEFAULT_BATCH_SIZE,
    default_year_workers,
    numeric_environment,
    parse_hour,
    run_scan,
    scan_chunk_keys,
    scan_memory_estimate,
    touched_store_years,
)
from stochastics.gridded.scan_geometry import geometry_name, read_geometry, write_geometry
from stochastics.gridded.stamps import read_store_coordinates
from stochastics.cli import basin, catalog
from stochastics.cli._common import (
    DEFAULT_FLAG_THRESHOLD_IN,
    PROGRAM,
    budget_and_fetch,
    download_options,
    fetcher_for,
    flag_threshold,
    mirror_environment,
    plain_document,
    range_options,
    warn,
    write_report,
)

__all__ = ["DESCRIPTION", "add_commands", "build_parser", "main", "run_command", "run_parsed"]

DESCRIPTION = ("Run the stochastics gridded data plane: scan geometry, archive fetches, scans, scan products, "
               "stormhub storm statistics and rankings, 4-km sampling maps, catalog blobs, and fixed-basin scans.")
"""Description of the ``stochastics gridded`` command in its help."""


def _geometry_command(arguments: argparse.Namespace, out: TextIO) -> int:
    """Build a scan geometry artifact after the probe's budget report."""
    from stochastics.gridded.mirror.geometry import (  # needs the geo extra
        PROBE_YEAR,
        build_scan_geometry,
        probe_plan,
    )

    started = time.perf_counter()
    geometry_name(arguments.out)
    cache, fetcher = fetcher_for(arguments)
    fetcher.probe_stores([PROBE_YEAR])
    fetcher.ensure_metadata(PROBE_YEAR)
    plan = probe_plan(cache, arguments.domain)
    status, report, result = budget_and_fetch(fetcher, {PROBE_YEAR: list(plan.keys)}, budget_only=arguments.budget_only,
                                              confirmed=arguments.yes, out=out)
    if status:
        return status
    summary = None
    if result is not None:
        geometry = build_scan_geometry(cache, arguments.domain, arguments.watershed)
        path = write_geometry(arguments.out, geometry)
        document = geometry.document()
        summary = {"path": str(path), "fingerprint": document["fingerprint"], "grid": document["grid"],
                   "kernels": document["kernels"]}
        grid, binary, fraction = geometry.grid, geometry.binary, geometry.fraction
        print(f"Wrote {path} (fingerprint {document['fingerprint']}).", file=out)
        print(f"Grid: {grid.rows} by {grid.columns} cells at latitude index {grid.lat_index0} and longitude index "
              f"{grid.lon_index0}.", file=out)
        print(f"stormhub-binary kernel: {binary.shape[0]} by {binary.shape[1]} cells at {binary.home}, "
              f"{binary.cell_count} cells, {binary.n_valid_full:,} valid placements, {binary.n_valid_stride4:,} on the "
              f"stride-4 lattice.", file=out)
        print(f"area-fraction kernel: {fraction.shape[0]} by {fraction.shape[1]} cells at {fraction.home}, weight sum "
              f"{fraction.weight_sum!r}, {fraction.n_valid_full:,} valid placements.", file=out, flush=True)
    write_report(arguments.report, {
        "command": "geometry", "budget": dataclasses.asdict(report),
        "fetch": None if result is None else dataclasses.asdict(result), "geometry": summary,
        "cache_bytes": cache.disk_usage(), "elapsed_seconds": time.perf_counter() - started,
    })
    return 0


def _fetch_command(arguments: argparse.Namespace, out: TextIO) -> int:
    """Fetch the precipitation chunks a scan reads after their budget report."""
    started = time.perf_counter()
    geometry = read_geometry(arguments.geometry)
    first, last = parse_hour(arguments.first_start), parse_hour(arguments.last_start)
    cache, fetcher = fetcher_for(arguments)
    snapshot = fetcher.probe_stores(touched_store_years(first, last, arguments.duration))
    present = [year for year, entry in snapshot.items() if entry is not None]
    print(f"Caching the metadata and coordinates of {len(present)} stores.", file=out, flush=True)
    with ThreadPoolExecutor(max_workers=max(1, min(arguments.workers, len(present)))) as pool:
        list(pool.map(fetcher.ensure_metadata, present))
    year_keys = scan_chunk_keys(cache, geometry.grid.window, first, last, arguments.duration)
    status, report, result = budget_and_fetch(fetcher, year_keys, budget_only=arguments.budget_only,
                                              confirmed=arguments.yes, out=out)
    if status:
        return status
    write_report(arguments.report, {
        "command": "fetch", "budget": dataclasses.asdict(report),
        "fetch": None if result is None else dataclasses.asdict(result),
        "cache_bytes": cache.disk_usage(), "elapsed_seconds": time.perf_counter() - started,
    })
    return 0


def _scan_command(arguments: argparse.Namespace, out: TextIO) -> int:
    """Scan the window starts of a range from cached chunks and write the combined candidate table."""
    started = time.perf_counter()
    geometry = read_geometry(arguments.geometry)
    estimate = scan_memory_estimate(geometry, arguments.duration, arguments.batch_size)
    workers = arguments.year_workers
    if workers is None:
        workers = default_year_workers(geometry, arguments.duration, arguments.batch_size)
    print(f"Year workers: {workers}; memory estimate {estimate / 1e9:.2f} GB per worker.", file=out, flush=True)

    def progress(done: int, total: int, year: int) -> None:
        print(f"Scanned {year}: {done} of {total} years complete ({time.perf_counter() - started:.0f} s).", file=out,
              flush=True)

    result = run_scan(ChunkCache(arguments.cache_dir), geometry, geometry_name(arguments.geometry),
                      arguments.first_start, arguments.last_start, arguments.duration, decode=arguments.decode,
                      work_root=arguments.work_root, year_workers=workers, batch_size=arguments.batch_size,
                      progress=progress)
    print(f"Scan {result.scan_id} in {result.work_dir}.", file=out)
    print(f"Candidates: {result.candidates_parquet} and {result.candidates_csv}.", file=out)
    print(f"Inputs fingerprint: {result.inputs_fingerprint}.", file=out)
    print(f"Years computed: {len(result.years_computed)}; years reused: {len(result.years_reused)}.", file=out)
    print(f"Gate maxima: FFT versus direct {result.fft_direct_gate:.3e}, home identity "
          f"{result.home_identity_gate:.3e}.", file=out)
    print(f"Scan time {result.elapsed_seconds:.0f} s; peak resident memory {result.peak_rss_bytes / 1e9:.2f} GB.",
          file=out, flush=True)
    write_report(arguments.report, {
        "command": "scan", "memory_estimate_bytes": estimate, "environment": numeric_environment(),
        "result": {name: str(value) if isinstance(value, Path) else value
                   for name, value in dataclasses.asdict(result).items()},
        "elapsed_seconds": time.perf_counter() - started,
    })
    return 0


def _products_command(arguments: argparse.Namespace, out: TextIO) -> int:
    """Write a scan's products and compare them with reference files when asked."""
    started = time.perf_counter()
    if (arguments.reference_c_geom is None) != (arguments.reference_c_geom_detail is None):
        raise ValueError("--reference-c-geom and --reference-c-geom-detail must be given together.")
    geometry = read_geometry(arguments.geometry)
    coordinates = read_store_coordinates(ChunkCache(arguments.cache_dir), geometry.probe.year)
    work_dir = Path(arguments.work_dir)
    reference = None if arguments.reference_c_geom is None else (float(arguments.reference_c_geom), arguments.reference_c_geom_detail)
    files = emit_scan_products(arguments.candidates, work_dir, geometry, coordinates,
                               Path(arguments.out) if arguments.out else work_dir / "products", slug=arguments.slug,
                               generator=arguments.generator, storm_stats_csv=arguments.storm_stats,
                               ranked_storms_csv=arguments.ranked_storms, ranked_top=arguments.ranked_top,
                               reference_c_geom=reference)
    for product in files:
        print(f"{product.status}: {product.path}", file=out)
    comparisons = []
    if arguments.reference_dir is not None:
        for product in files:
            comparison = compare_with_reference(product.path, arguments.reference_dir)
            comparisons.append(comparison)
            if comparison.identical:
                verdict = "identical to the reference file"
            elif not comparison.reference_exists:
                verdict = "no reference file"
            else:
                count = comparison.differing_lines
                verdict = (f"differs from the reference file at {count} line{'' if count == 1 else 's'}, the first "
                           f"at line {comparison.first_difference}")
            print(f"{comparison.name}: {verdict}", file=out)
    write_report(arguments.report, {
        "command": "products", "files": [{"path": str(product.path), "status": product.status} for product in files],
        "comparisons": [dataclasses.asdict(comparison) for comparison in comparisons],
        "elapsed_seconds": time.perf_counter() - started,
    })
    return 1 if any(not comparison.identical for comparison in comparisons) else 0


def _stats_command(arguments: argparse.Namespace, out: TextIO) -> int:
    """Write the stormhub storm statistics table of a range and its hourly flag report from cached chunks."""
    from stochastics.gridded.mirror.stats import (  # needs the geo extra
        StormStatsCancelledError,
        run_storm_stats,
    )

    started = time.perf_counter()

    def progress(done: int, total: int, year: int) -> None:
        print(f"Computed {year}: {done} of {total} years complete ({time.perf_counter() - started:.0f} s).", file=out,
              flush=True)

    try:
        report = run_storm_stats(arguments.geometry, arguments.cache_dir, arguments.first_start, arguments.last_start,
                                 arguments.out, duration_h=arguments.duration, check_every_h=arguments.check_every,
                                 workers=arguments.workers, progress=progress, work_root=arguments.work_root,
                                 threshold_in=arguments.flag_threshold, flags_path=arguments.flags_out)
    except KeyboardInterrupt as error:
        notes = " ".join(str(note) for note in getattr(error, "__notes__", ()))
        raise StormStatsCancelledError(f"Interrupted; {notes}" if notes else
                                       "Interrupted before any calendar year was computed.") from None
    print(f"Wrote {report.output}: {report.rows:,} rows for {report.windows:,} candidate windows; "
          f"{len(report.omitted):,} windows without a valid placement.", file=out)
    print(f"Placements: {report.placements:,} on the statistics lattice ({report.geometry_placements:,} in the scan "
          f"geometry); {report.workers} workers.", file=out)
    print(f"Inputs fingerprint: {report.inputs_fingerprint}.", file=out)
    print(f"Checkpoints in {report.work_dir}: {len(report.years_computed)} years computed, "
          f"{len(report.years_reused)} reused.", file=out)
    largest = ("" if report.max_flagged_in is None else
               f", the largest {report.max_flagged_in:.2f} in at {report.max_flagged_stamp}")
    outcome = (f"wrote {report.flags_output}" if report.flags_error is None else
               f"the report {report.flags_output} was not written")
    print(f"Hourly values of at least {report.threshold_in:g} in: {report.flagged_values:,} in "
          f"{report.flagged_stamps:,} stamps{largest}; {outcome}.", file=out)
    print(f"Time {report.elapsed_seconds:.0f} s; peak resident memory {report.peak_rss_bytes / 1e9:.2f} GB.", file=out,
          flush=True)
    if report.flags_error is not None:
        warn("stats", f"the statistics table is complete, but its flag report {report.flags_output} could not be "
                      f"written ({report.flags_error}); rerun the same stats command to write it from the checkpoints.")
    write_report(arguments.report, {"command": "stats", "environment": mirror_environment(),
                                    "result": plain_document(report), "elapsed_seconds": time.perf_counter() - started})
    return 0


def _rank_command(arguments: argparse.Namespace, out: TextIO) -> int:
    """Rank the windows of a storm statistics table and write the ranking table."""
    from stochastics.gridded.mirror.ranking import run_storm_ranking  # loaded only by this command

    started = time.perf_counter()
    report = run_storm_ranking(arguments.stats, arguments.out, threshold_in=arguments.threshold,
                               duration_h=arguments.duration, buffer_h=arguments.buffer, profile=arguments.profile)
    print(f"Wrote {report.output}: {report.rows_ranked:,} ranked windows from {report.rows_at_threshold:,} of "
          f"{report.rows_read:,} rows at or above {arguments.threshold:g} in.", file=out)
    print(f"Time {report.elapsed_seconds:.1f} s; peak resident memory {report.peak_rss_bytes / 1e9:.2f} GB.", file=out,
          flush=True)
    write_report(arguments.report, {"command": "rank", "profile": arguments.profile, "environment": numeric_environment(),
                                    "result": plain_document(report), "elapsed_seconds": time.perf_counter() - started})
    return 0


def _sampling_map_command(arguments: argparse.Namespace, out: TextIO) -> int:
    """Build the 4-km SHG sampling map of a scan geometry's domain and write it beside the geometry."""
    from stochastics.gridded.mirror.extract import (  # needs the geo extra
        SAMPLING_MAP_SUFFIX,
        build_sampling_map,
        write_sampling_map,
    )

    started = time.perf_counter()
    geometry = read_geometry(arguments.geometry)
    target = (Path(arguments.out) if arguments.out
              else Path(arguments.geometry).parent / f"{geometry_name(arguments.geometry)}{SAMPLING_MAP_SUFFIX}")
    if not target.name.endswith(SAMPLING_MAP_SUFFIX) or target.name == SAMPLING_MAP_SUFFIX:
        raise ValueError(f"A sampling map directory must be named <name>{SAMPLING_MAP_SUFFIX}; got {str(target)!r}.")
    coordinates = read_store_coordinates(ChunkCache(arguments.cache_dir), geometry.probe.year)
    sampling_map = build_sampling_map(geometry, arguments.domain, coordinates.latitude, coordinates.longitude,
                                      band_count=arguments.duration)
    path = write_sampling_map(target, sampling_map)
    lower_left_x, lower_left_y, columns, rows = sampling_map.extent
    print(f"Wrote {path} (fingerprint {sampling_map.fingerprint}).", file=out)
    print(f"SHG grid: {rows} by {columns} 4-km cells from SHG cell ({lower_left_x}, {lower_left_y}); "
          f"{sampling_map.sampled_cells:,} cells sample the domain.", file=out, flush=True)
    write_report(arguments.report, {
        "command": "sampling-map", "path": str(path), "fingerprint": sampling_map.fingerprint,
        "extent": list(sampling_map.extent), "sampled_cells": sampling_map.sampled_cells,
        "environment": dict(sampling_map.environment), "elapsed_seconds": time.perf_counter() - started,
    })
    return 0


def add_commands(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    """Add every ``stochastics gridded`` subcommand to a parser.

    The archive subcommands come first, then ``catalog``, ``quality`` and ``catalog-temperature`` from
    ``stochastics.cli.catalog``, then the fixed-basin subcommands from ``stochastics.cli.basin``.
    Each subcommand stores its handler in the parsed namespace as ``handler`` and its name as
    ``gridded_command``.

    Parameters
    ----------
    parser : argparse.ArgumentParser
        The parser of the ``gridded`` command: the one ``build_parser`` creates, or the
        ``gridded`` subparser of the ``stochastics`` program.

    Returns
    -------
    argparse.ArgumentParser
        ``parser``, with the subcommands added.
    """
    commands = parser.add_subparsers(dest="gridded_command", required=True, metavar="command")
    geometry = commands.add_parser("geometry", help="build a scan geometry artifact from a domain and a watershed",
                                   description="Build a scan geometry artifact: probe the archive, report the probe's "
                                               "download budget, fetch it when confirmed, and write <name>.geometry.")
    geometry.add_argument("--domain", required=True, help="GeoJSON file of the transposition domain (longitude and "
                                                          "latitude)")
    geometry.add_argument("--watershed", required=True, help="GeoJSON file of the watershed (longitude and latitude)")
    geometry.add_argument("--out", required=True, help="output directory, whose name ends in .geometry")
    download_options(geometry)
    geometry.set_defaults(handler=_geometry_command)
    fetch = commands.add_parser("fetch", help="fetch the archive objects that a scan reads",
                                description="Report the download budget of a scan's precipitation chunks and fetch them "
                                            "when confirmed.")
    range_options(fetch)
    download_options(fetch)
    fetch.set_defaults(handler=_fetch_command)
    scan = commands.add_parser("scan", help="scan the window starts of a range from cached chunks",
                               description="Scan every window start from --first-start through --last-start over a scan "
                                           "geometry and write the combined candidate table; a rerun reuses the "
                                           "complete years.")
    range_options(scan)
    scan.add_argument("--decode", default="legacy-float32", help="decode convention token (default: legacy-float32)")
    scan.add_argument("--cache-dir", help="chunk cache root holding every object the scan reads")
    scan.add_argument("--work-root", help="directory holding scan work directories (default: <cache root>/work)")
    scan.add_argument("--year-workers", type=int, help="calendar years scanned concurrently (default: from the "
                                                       "processors and the available memory)")
    scan.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE,
                      help=f"window fields scored together (default: {DEFAULT_BATCH_SIZE})")
    scan.add_argument("--report", help="write a JSON run report to this path")
    scan.set_defaults(handler=_scan_command)
    products = commands.add_parser("products", help="write the scan products of a finished scan",
                                   description="Write the observed annual-maximum, transposed-maximum, and cross-check "
                                               "scan products from a scan's candidate table and year checkpoints.")
    products.add_argument("--geometry", required=True, help="scan geometry directory the scan used")
    products.add_argument("--candidates", required=True, help="the scan's combined .candidates.parquet table")
    products.add_argument("--work-dir", required=True, help="the scan's work directory, holding its year checkpoints")
    products.add_argument("--slug", required=True, help="basin name used in the product file names")
    products.add_argument("--generator", required=True, help="text of the products' 'generated by' line")
    products.add_argument("--out", help="output directory (default: <work dir>/products)")
    products.add_argument("--cache-dir", help="chunk cache root holding the coordinates of the geometry's probe store")
    products.add_argument("--storm-stats", help="stormhub storm-stats.csv for the cross-check")
    products.add_argument("--ranked-storms", help="stormhub ranked-storms.csv for the cross-check")
    products.add_argument("--ranked-top", type=int, help="number of ranked storms the cross-check compares")
    products.add_argument("--reference-c-geom", help="reference basin-average ceiling, in inches, for the cross-check")
    products.add_argument("--reference-c-geom-detail", help="detail text of the reference_c_geom ceiling row")
    products.add_argument("--reference-dir", help="compare each product with the file of the same name in this directory")
    products.add_argument("--report", help="write a JSON run report to this path")
    products.set_defaults(handler=_products_command)
    stats = commands.add_parser("stats", help="write the stormhub storm statistics table of a range",
                                description="Compute the stormhub storm statistics of every candidate start from "
                                            "--first-start through --last-start every --check-every hours from cached "
                                            "chunks, and write the statistics table.")
    range_options(stats)
    stats.add_argument("--check-every", type=int, default=24, help="hours between candidate starts (default: 24)")
    stats.add_argument("--cache-dir", help="chunk cache root holding every object the windows read")
    stats.add_argument("--workers", type=int, help="calendar years computed concurrently (default: from the processors "
                                                   "and the available memory)")
    stats.add_argument("--work-root", help="directory holding statistics work directories, whose year checkpoints a "
                                           "rerun reuses (default: <cache root>/work)")
    stats.add_argument("--flag-threshold", type=flag_threshold, default=DEFAULT_FLAG_THRESHOLD_IN,
                       help=f"hourly value, in inches, at or above which a value is reported (default: "
                            f"{DEFAULT_FLAG_THRESHOLD_IN:g})")
    stats.add_argument("--flags-out", help="path of the hourly flag report (default: <stem>.stats-flags.csv beside "
                                           "--out)")
    stats.add_argument("--out", required=True, help="path of the statistics table to write")
    stats.add_argument("--report", help="write a JSON run report to this path")
    stats.set_defaults(handler=_stats_command)
    rank = commands.add_parser("rank", help="rank the windows of a storm statistics table",
                               description="Rank the windows of a stormhub storm statistics table by mean, keep windows "
                                           "at or above --threshold inches, block --duration plus --buffer hours from "
                                           "each kept start, and write the ranking table.")
    rank.add_argument("--stats", required=True, help="storm statistics table to rank")
    rank.add_argument("--out", required=True, help="path of the ranking table to write")
    rank.add_argument("--threshold", type=float, default=1.0,
                      help="smallest mean, in inches, that a ranked window may have (default: 1.0)")
    rank.add_argument("--duration", type=int, required=True,
                      help="window duration in hours, the duration the statistics table was computed with")
    rank.add_argument("--buffer", type=int, default=24, help="hours blocked beyond each window's duration (default: 24)")
    rank.add_argument("--report", help="write a JSON run report to this path")
    rank.add_argument("--profile", choices=RANKING_PROFILES, default=DEFAULT_RANKING_PROFILE,
                      help="stormhub-6819c65 (default) ranks as stormhub 6819c65 does; stormhub as stormhub did "
                           "before its commit 1213bad, never ranking the latest start; strict retains the final "
                           "candidate and resolves depth ties by time")
    rank.set_defaults(handler=_rank_command)
    sampling = commands.add_parser("sampling-map", help="build the 4-km SHG sampling map of a scan geometry's domain",
                                   description="Reproject an index raster of a scan geometry's domain grid the way a "
                                               "stormhub build reprojects its storms, and write <name>.shg4k beside the "
                                               "geometry.")
    sampling.add_argument("--geometry", required=True, help="scan geometry directory")
    sampling.add_argument("--domain", required=True, help="GeoJSON file of the transposition domain the geometry was "
                                                          "built from")
    sampling.add_argument("--duration", type=int, default=72, help="storm duration in hours (default: 72)")
    sampling.add_argument("--out", help="output directory, whose name ends in .shg4k (default: <name>.shg4k beside the "
                                        "geometry)")
    sampling.add_argument("--cache-dir", help="chunk cache root holding the coordinates of the geometry's probe store")
    sampling.add_argument("--report", help="write a JSON run report to this path")
    sampling.set_defaults(handler=_sampling_map_command)
    catalog.register(commands)
    basin.register(commands)
    return parser


def build_parser() -> argparse.ArgumentParser:
    """Return the argument parser of the ``stochastics gridded`` command.

    The parser names its program ``stochastics gridded``, so ``python -m stochastics.gridded``,
    which uses it, prints the same usage and messages as ``stochastics gridded``.

    Returns
    -------
    argparse.ArgumentParser
        A parser with every subcommand that ``add_commands`` adds.
    """
    return add_commands(argparse.ArgumentParser(prog=PROGRAM, description=DESCRIPTION))


_FAILURES = (ImportError, LookupError, MemoryError, OSError, RuntimeError, ValueError, zipfile.BadZipFile,
             zstandard.ZstdError)
"""Errors that end a command with one line on standard error and exit status 1: refused checks, missing or
unreadable files, damaged ZIP archives and zstd frames, and exhausted memory."""


def _failure_line(command: str, error: BaseException) -> str:
    """Return the line that reports a failed command: the command, the error's nearest public class, and its message.

    Notes attached to the error, such as how many calendar years a statistics run keeps, follow the message, and line
    breaks become spaces, so the report stays one line.
    """
    name = next(kind.__name__ for kind in type(error).__mro__ if not kind.__name__.startswith("_"))
    line = f"{PROGRAM} {command}: {name}"
    message = " ".join(part for part in (str(error), *(str(note) for note in getattr(error, "__notes__", ()))) if part)
    message = " ".join(message.split())
    return f"{line}: {message}" if message else line


def run_parsed(arguments: argparse.Namespace) -> int:
    """Run a parsed ``stochastics gridded`` command, reporting a failure as one line on standard error.

    Parameters
    ----------
    arguments : argparse.Namespace
        Arguments parsed by ``build_parser`` or by the ``gridded`` subparser of the
        ``stochastics`` program.

    Returns
    -------
    int
        Exit status, as ``main`` describes it.
    """
    try:
        return arguments.handler(arguments, sys.stdout)
    except _FAILURES as error:
        print(_failure_line(arguments.gridded_command, error), file=sys.stderr)
        return 1


def main(argv: Sequence[str] | None = None) -> int:
    """Run the ``stochastics gridded`` command line.

    Parameters
    ----------
    argv : sequence of str, optional
        Command-line arguments after ``stochastics gridded``. None, the default, reads the
        process arguments.

    Returns
    -------
    int
        Exit status: 0 on success; 1 when a command fails, as it does on a refused check, a missing,
        unreadable, or damaged file, or exhausted memory, or when a product differs from its
        reference file or has none; 2 for invalid arguments or for a download that was not
        confirmed with ``--yes``.
    """
    return run_parsed(build_parser().parse_args(argv))


def run_command(argv: Sequence[str], out: TextIO) -> int:
    """Run one ``stochastics gridded`` command in process, printing to ``out`` and raising its failures.

    ``main`` turns a failure into one line on standard error and exit status 1. A host that runs a
    command as one stage of its own job, such as the study service's storm-catalog build, needs the
    exception itself and its own output stream; ``run_command`` gives both and is otherwise the
    same command.

    Parameters
    ----------
    argv : sequence of str
        Command-line arguments after ``stochastics gridded``.
    out : TextIO
        Stream that receives the lines the command prints.

    Returns
    -------
    int
        The command's exit status: 0 on success, 1 when ``products`` finds a product that differs
        from its reference file, and 2 for a download that was not confirmed with ``--yes``.

    Raises
    ------
    SystemExit
        With status 2 for invalid arguments, as ``argparse`` reports them.
    ImportError, LookupError, MemoryError, OSError, RuntimeError, ValueError
        The command's own failures, unchanged.
    """
    arguments = build_parser().parse_args(list(argv))
    return arguments.handler(arguments, out)
