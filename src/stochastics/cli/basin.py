"""The fixed-basin subcommands of ``stochastics gridded``: additive commands beside the scan and catalog ones.

- ``basin-scan`` prepares a fixed basin from its watershed (and optional subbasin) GeoJSON files,
  plans its scan, optionally acquires the archive objects behind the same budget gate as
  ``fetch`` (from the anonymous root that ``--base-url`` names or, with ``--source s3``, a credentialed
  mirror), and scans the basin without transposition or FFTs.
- ``arf`` assesses an empirical areal reduction factor from a completed basin summary without
  reading the archive (``stochastics.frequency.arf``).
- ``top-storms`` selects the historical top basin storms of a summary and optionally extracts their
  templates from cached chunks.
- ``catalog-diagnostics`` reports the event concentration ratios of a catalog table or blob.

``stochastics.cli.gridded`` assembles the command and describes its exit statuses and failure
lines.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import time

import numpy as np

from stochastics.gridded._basin_artifacts import write_product
from stochastics.gridded.basin import plan_basin_scan, read_basin_scan, scan_basin
from stochastics.gridded.basin_geometry import prepare_basin
from stochastics.gridded.cache import ChunkCache
from stochastics.gridded.catalog_diagnostics import catalog_storm_diagnostics,catalog_table_diagnostics
from stochastics.gridded.scan import _PeakMemory, touched_store_years
from stochastics.gridded.storms import extract_storm_templates,select_top_storms,write_storm_templates
from stochastics.cli._common import budget_and_fetch, download_options, fetcher_for, write_report
from stochastics.frequency.arf import assess_arf

__all__ = ["register"]


def _scan(args,out):
    """Prepare, optionally acquire within the existing budget gate, then scan."""
    cache = ChunkCache(args.cache_dir)
    years = touched_store_years(args.first_start,args.last_start,max(args.durations))
    fetcher = None
    if args.fetch or args.yes or args.budget_only:
        cache,fetcher = fetcher_for(args)
        fetcher.probe_stores(years)
        for year,entry in cache.read_snapshot().items():
            if year in years and entry is not None:
                fetcher.ensure_metadata(year)
    subs = None if args.subbasins_dir is None else {p.stem:p for p in sorted(Path(args.subbasins_dir).glob("*.geojson"))}
    if args.subbasins_dir is not None and not subs:
        raise ValueError("subbasins-dir contains no GeoJSON files.")
    basin = prepare_basin(args.watershed,subbasins=subs,cache=cache,coordinate_year=args.coordinate_year,
                          weighting=args.weighting)
    plan = plan_basin_scan(basin,first_start=args.first_start,last_start=args.last_start,cache=cache,
                           durations_h=args.durations,include_cell_maxima=not args.top_only,
                           decode_convention=args.decode_convention)
    if fetcher is not None:
        status,_,_ = budget_and_fetch(fetcher,plan.chunk_keys,budget_only=args.budget_only,
                                       confirmed=args.yes,out=out)
        if status or args.budget_only:
            return status
    started = time.perf_counter()
    with _PeakMemory() as memory:
        result = scan_basin(plan,cache=cache,work_root=args.work_dir,workers=args.scan_workers,
                            memory_budget_mb=args.memory_budget_mb)
    report = dict(command="basin-scan",summary=str(result.work_dir),scan_fingerprint=result.fingerprint,
                  elapsed_seconds=time.perf_counter()-started,peak_rss_bytes=memory.peak_bytes,
                  eligible_years=result.years[result.eligible_years].tolist(),years_reused=list(result.years_reused))
    print(json.dumps(report,sort_keys=True),file=out)
    write_report(args.report,report)
    return 0


def _arf(args,out):
    """Assess and persist one summary without any source archive reads."""
    assessment = assess_arf(read_basin_scan(args.scan),return_periods_years=args.return_periods)
    metadata = dict(rows=[dict(row) for row in assessment.rows],included_years=assessment.included_years,
                    excluded_years=assessment.excluded_years,scan_fingerprint=assessment.scan_fingerprint,
                    exclusion_reasons=[dict(r) for r in assessment.exclusion_reasons],
                    basin_fingerprint=assessment.basin_fingerprint,weighting=assessment.weighting,
                    basin_area_m2=assessment.basin_area_m2,method="empirical-weibull",kind="grid-cell-to-basin-arf")
    write_product(args.out,"arf-assessment",metadata,{})
    print(json.dumps(metadata,sort_keys=True),file=out)
    return 0


def _top(args,out):
    """Select from summaries; extraction is opt-in and reads selected windows only."""
    selection = select_top_storms(read_basin_scan(args.scan),duration_h=args.duration,count=args.count,
                                  minimum_separation_h=args.minimum_separation)
    metadata = dict(scan_fingerprint=selection.scan.fingerprint,starts=[str(t) for t in selection.starts],
                    depths_mm=selection.depths_mm.tolist(),duration_h=selection.duration_h,
                    minimum_separation_h=selection.minimum_separation_h,reason=selection.reason)
    if args.extract:
        templates = extract_storm_templates(selection,cache=ChunkCache(args.cache_dir),
                        padding_before_h=args.padding_before,padding_after_h=args.padding_after)
        write_storm_templates(templates,args.out)
    else:
        write_product(args.out,"storm-selection",metadata,{})
    print(json.dumps(metadata,sort_keys=True),file=out)
    return 0


def _diagnostics(args,out):
    """Report recorded or block event ratios with explicit basin/grid provenance."""
    if args.table:
        rows = catalog_table_diagnostics(args.table,basin_fingerprint=args.basin_fingerprint,
                                           expected_basin_fingerprint=args.expected_basin_fingerprint)
    else:
        from stochastics.gridded.assemble import CatalogGrid
        if not all((args.mask,args.grid,args.depth_unit)):
            raise ValueError("Blob diagnostics require --mask, --grid and --depth-unit.")
        grid = CatalogGrid(**json.loads(Path(args.grid).read_text(encoding="utf-8")))
        rows = catalog_storm_diagnostics(args.blob,grid=grid,weights=np.load(args.mask,allow_pickle=False),
                    basin_fingerprint=args.basin_fingerprint,depth_unit=args.depth_unit,
                    duration_h=args.duration,offset=args.offset)
    write_product(args.out,"catalog-diagnostics",dict(rows=rows),{})
    print(f"Wrote {len(rows)} event diagnostics to {args.out}.json; these are not frequency ARFs.",file=out)
    return 0


def register(commands: argparse._SubParsersAction) -> None:
    """Add the four fixed-basin subcommands to the ``stochastics gridded`` command.

    Parameters
    ----------
    commands : argparse._SubParsersAction
        The subcommand action of the ``gridded`` parser, as ``stochastics.cli.gridded.add_commands``
        creates it.
    """
    scan = commands.add_parser("basin-scan",help="scan a fixed basin without transposition or FFTs")
    download_options(scan)
    scan.add_argument("--watershed",required=True)
    scan.add_argument("--subbasins-dir",help="GeoJSON files named exactly like model subbasins")
    scan.add_argument("--coordinate-year",type=int)
    scan.add_argument("--first-start",required=True)
    scan.add_argument("--last-start",required=True)
    scan.add_argument("--durations",type=int,nargs="+",default=[24,48,72])
    scan.add_argument("--top-only",action="store_true",help="omit cell annual maxima (ARF unavailable)")
    scan.add_argument("--weighting",choices=["physical-area","area-fraction"],default="physical-area")
    scan.add_argument("--decode-convention",choices=["store-declared","exact-decimal","legacy-float32"],default="store-declared")
    scan.add_argument("--fetch",action="store_true",help="plan acquisition; precipitation still needs --yes")
    scan.add_argument("--work-dir")
    scan.add_argument("--scan-workers",type=int)
    scan.add_argument("--memory-budget-mb",type=float,default=768)
    scan.set_defaults(handler=_scan)
    arf = commands.add_parser("arf",help="assess empirical ARF from a completed basin summary")
    arf.add_argument("--scan",required=True)
    arf.add_argument("--return-periods",type=float,nargs="+",default=[2,5,10,20])
    arf.add_argument("--out",required=True)
    arf.set_defaults(handler=_arf)
    top = commands.add_parser("top-storms",help="select historical top basin storms and optionally extract templates")
    top.add_argument("--scan",required=True)
    top.add_argument("--duration",type=int,default=72)
    top.add_argument("--count",type=int,default=5)
    top.add_argument("--minimum-separation",type=int)
    top.add_argument("--extract",action="store_true")
    top.add_argument("--padding-before",type=int,default=0)
    top.add_argument("--padding-after",type=int,default=0)
    top.add_argument("--cache-dir")
    top.add_argument("--out",required=True)
    top.set_defaults(handler=_top)
    diag = commands.add_parser("catalog-diagnostics",help="report catalog event concentration ratios")
    source = diag.add_mutually_exclusive_group(required=True)
    source.add_argument("--table")
    source.add_argument("--blob")
    diag.add_argument("--basin-fingerprint",required=True)
    diag.add_argument("--expected-basin-fingerprint")
    diag.add_argument("--mask",help="NumPy .npy normalized or raw area weights on catalog grid")
    diag.add_argument("--grid",help="JSON CatalogGrid fields describing the mask grid")
    diag.add_argument("--depth-unit",choices=["mm","in"])
    diag.add_argument("--duration",type=int,default=72)
    diag.add_argument("--offset",type=int,nargs=2,default=[0,0])
    diag.add_argument("--out",required=True)
    diag.set_defaults(handler=_diagnostics)
