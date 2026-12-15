"""Reconcile the 2026 Trinity above-Dallas sub-basin polygons into an exact partition.

Reads ``Trinity WAT Final Basins.shp`` (43 polygons, USGS Albers in US survey feet) from the 2026
HEC-HMS project, repairs the self-touching rings the source carries (``shapely.make_valid``, an area
change below 1e-13), projects to EPSG:5070, and runs ``stochastics.gridded.basin_partition``:
overlaps stay with the smaller covering sub-basin, interior gaps go to the neighbour sharing the
longest boundary. The partition is written in longitude and latitude (EPSG:4326) with
``write_partition_geojson``, one file per sub-basin named exactly as the ``Subbasin:`` element of
``2015_May6_Jul31_ResOps.basin``, plus ``watershed-boundary.geojson`` (the union of the pieces),
``partition.json`` and ``areas.csv``, which compares each reconciled area with the basin file's
``Area:``.

    python reconcile_geometry.py --hms-dir "<models>/HEC-HMS Models/Trinity River Abv Dallas 2026" \
        --out <work>/gis
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import re
import sys
from pathlib import Path

import numpy as np
import pyproj
import shapely

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "trinity_above_dallas"))
from stage_geometry import assemble_polygon, read_dbf_records, read_shp_polygons  # noqa: E402

from stochastics.gridded.basin_partition import reconcile_partition, write_partition_geojson  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _timings import now  # noqa: E402
from _timings import record as timing  # noqa: E402

SHAPEFILE = "gis/Trinity WAT Final Basins.shp"
BASIN_FILE = "2015_May6_Jul31_ResOps.basin"
M2_PER_MI2 = 1609.344 ** 2


def basin_areas(path: Path) -> dict[str, float]:
    """Return each ``Subbasin:`` element's ``Area:`` (square miles), in file order."""
    text = path.read_text(encoding="utf-8", errors="replace")
    areas = {}
    for block in re.split(r"^End:\s*$", text, flags=re.M):
        name = re.search(r"^Subbasin: (.+?)\s*$", block, re.M)
        if name:
            areas[name.group(1)] = float(re.search(r"^\s*Area: ([0-9.Ee+-]+)\s*$", block, re.M).group(1))
    return areas


def sha256(path: Path) -> str:
    """Return a file's SHA-256."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--hms-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--timings", type=Path, default=None)
    args = parser.parse_args(argv)
    timings = args.timings or args.out.parent / "timings.csv"
    t0 = now()
    shp = args.hms_dir / SHAPEFILE
    areas_hms = basin_areas(args.hms_dir / BASIN_FILE)
    records, shapes = read_dbf_records(shp.with_suffix(".dbf")), read_shp_polygons(shp)
    source_crs = pyproj.CRS.from_wkt(shp.with_suffix(".prj").read_text())
    to_albers = pyproj.Transformer.from_crs(source_crs, pyproj.CRS.from_epsg(5070), always_xy=True)
    to_lonlat = pyproj.Transformer.from_crs(pyproj.CRS.from_epsg(5070), pyproj.CRS.from_epsg(4326), always_xy=True)
    polygons, repaired = {}, []
    for record, rings in zip(records, shapes):
        geometry, fixed = assemble_polygon(rings, record["name"])
        if fixed:
            repaired.append(record["name"])
        albers = shapely.transform(geometry, lambda xy: np.column_stack(to_albers.transform(xy[:, 0], xy[:, 1])))
        polygons[record["name"]] = shapely.make_valid(albers) if not albers.is_valid else albers
    if set(polygons) != set(areas_hms):
        print(f"FAILED: shapefile names {sorted(set(polygons) ^ set(areas_hms))} do not match {BASIN_FILE}")
        return 1
    ordered = {name: polygons[name] for name in areas_hms}
    t1 = now()
    timing(timings, "geometry: read shapefile, make_valid, project to EPSG:5070", t0, t1, items=len(ordered),
           item_unit="polygons", drive=args.out.resolve().drive)
    result = reconcile_partition(ordered)
    t2 = now()
    timing(timings, "geometry: reconcile_partition (node, polygonize, assign, union)", t1, t2, items=len(result.pieces),
           item_unit="moved faces", notes=f"{shapely.get_num_coordinates(list(ordered.values())).sum()} input vertices")
    metadata = {"generator": "examples/trinity_above_dallas_2026/reconcile_geometry.py",
                "shapefile": {"path": str(shp).replace("\\", "/"), "sha256": sha256(shp),
                              "dbf_sha256": sha256(shp.with_suffix(".dbf")),
                              "prj_sha256": sha256(shp.with_suffix(".prj"))},
                "basin_file": {"name": BASIN_FILE, "sha256": sha256(args.hms_dir / BASIN_FILE)},
                "planar_crs": "EPSG:5070", "written_crs": "EPSG:4326", "make_valid_applied": repaired,
                "area_units": "square metres (EPSG:5070)",
                "tools": {"shapely": shapely.__version__, "geos": ".".join(map(str, shapely.geos_version)),
                          "pyproj": pyproj.__version__, "proj": pyproj.proj_version_str}}
    written = write_partition_geojson(result, args.out, transform=to_lonlat.transform, metadata=metadata)
    timing(timings, "geometry: write_partition_geojson (EPSG:4326)", t2, now(), items=len(ordered) + 1,
           item_unit="files", drive=args.out.resolve().drive)
    buffer = io.StringIO()
    writer = csv.writer(buffer, lineterminator="\n")
    writer.writerow(["name", "source_mi2", "overlap_released_m2", "gap_received_m2", "final_mi2", "hms_area_mi2",
                     "final_minus_hms_mi2", "final_vs_hms_rel"])
    for row in result.area_table():
        hms = areas_hms[row["name"]]
        final = row["final_area"] / M2_PER_MI2
        writer.writerow([row["name"], f"{row['source_area'] / M2_PER_MI2:.6f}", f"{row['overlap_released']:.3f}",
                         f"{row['gap_received']:.3f}", f"{final:.6f}", f"{hms:.4f}", f"{final - hms:+.6f}",
                         f"{(final - hms) / hms:+.3e}"])
    (args.out / "areas.csv").write_text(buffer.getvalue(), encoding="utf-8", newline="\n")
    print(buffer.getvalue())
    print(f"watershed {result.watershed.area / 1e6:.6f} km2 ({result.watershed.area / M2_PER_MI2:.4f} mi2); "
          f"HMS sum {sum(areas_hms.values()):.4f} mi2; moved {result.moved_area:.1f} m2 in {len(result.pieces)} "
          f"faces ({sum(p.kind == 'overlap' for p in result.pieces)} overlaps, "
          f"{sum(p.kind == 'gap' for p in result.pieces)} gaps)")
    print(f"report {written['report']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
