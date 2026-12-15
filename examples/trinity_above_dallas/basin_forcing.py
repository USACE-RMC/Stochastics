"""Cached fixed-basin ARF and top-five native AORC templates for Trinity above Dallas.

Run with --cache-dir and --out. The default aggregate template has one named
subbasin over the staged watershed boundary (gis/watershed-boundary.geojson);
--subbasins-dir opts into a validated spatial partition for a model, such as the
43 staged sub-basin polygons under the HEC-HMS model tree
("HEC-HMS Models/Trinity River Abv Dallas/gis/subbasins", not copied here).
No files are downloaded and no existing catalog or receipt is modified; the
whole run is pure Python (stochastics), with no .NET.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path

from stochastics.gridded import (prepare_basin,plan_basin_scan,scan_basin,
    select_top_storms,extract_storm_templates,write_storm_templates)
from stochastics.gridded.cache import ChunkCache
from stochastics.frequency.arf import assess_arf


def main():
    """Write reusable native-basin summaries and template artifacts."""
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-dir",required=True)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--subbasins-dir",type=Path)
    parser.add_argument("--first-start",default="1979-02-01T00")
    parser.add_argument("--last-start",default="2024-12-31T23")
    args=parser.parse_args()
    watershed=Path(__file__).resolve().parent/"gis"/"watershed-boundary.geojson"
    subs=({p.stem:p for p in sorted(args.subbasins_dir.glob("*.geojson"))} if args.subbasins_dir
          else {"Trinity above Dallas":watershed})
    cache=ChunkCache(args.cache_dir)
    basin=prepare_basin(watershed,subbasins=subs,cache=cache)
    plan=plan_basin_scan(basin,first_start=args.first_start,last_start=args.last_start,cache=cache)
    scan=scan_basin(plan,cache=cache,work_root=args.out/"work")
    arf=assess_arf(scan)
    selection=select_top_storms(scan)
    templates=extract_storm_templates(selection,cache=cache)
    args.out.mkdir(parents=True,exist_ok=True)
    write_storm_templates(templates,args.out/"trinity-top-five")
    (args.out/"assessment.json").write_text(json.dumps(dict(
        scan=str(scan.work_dir),scan_fingerprint=scan.fingerprint,
        included_years=arf.included_years,excluded_years=arf.excluded_years,
        arf=[dict(row) for row in arf.rows],starts=[str(s) for s in selection.starts],
        depths_mm=selection.depths_mm.tolist()),indent=2),encoding="utf-8")
    print(scan.work_dir)


if __name__ == "__main__":
    main()
