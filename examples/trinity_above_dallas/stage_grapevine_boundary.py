"""Stage the Grapevine watershed boundary from the committed Trinity subbasins.

Dissolves the seven staged CRS84 subbasin polygons that drain to Grapevine Dam
(the subbasin names come from the committed Grapevine Dam ``.basin`` file) into
one boundary, fills dissolve slivers under the same gates as the Trinity
staging, orients the rings per the GeoJSON convention (counter-clockwise
exteriors — a winding-signed rasterizer needs them), and writes
``gis/grapevine-boundary.geojson`` beside the Trinity staging tree, recording
the output and its provenance in ``gis/MANIFEST.json``.

Run:  python examples/trinity_above_dallas/stage_grapevine_boundary.py --repo <folder holding HEC-HMS Models>
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path

import numpy as np
import pyproj
import shapely
import shapely.geometry as sgeom
import shapely.ops

MI2_PER_M2 = 1.0 / (1609.344 * 1609.344)
KM2_PER_M2 = 1.0e-6
ROUND_DECIMALS = 7


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--repo", type=Path, required=True,
                        help="the folder whose HEC-HMS Models tree holds the basin and the staged sub-basins)")
    args = parser.parse_args(argv)

    basin_path = args.repo / "HEC-HMS Models" / "Grapevine Dam" / "2007_Mar_Jul.basin"
    gis_dir = args.repo / "HEC-HMS Models" / "Trinity River Abv Dallas" / "gis"
    text = basin_path.read_text(encoding="utf-8-sig")
    subbasins = []
    for block in re.split(r"(?m)^Subbasin: ", text)[1:]:
        name = block.splitlines()[0].strip()
        body = block.split("End:", 1)[0]
        area = float(re.search(r"(?m)^\s+Area:\s+([\d.]+)", body)[1])
        subbasins.append({"name": name, "area_mi2": area})
    print(f"Grapevine subbasins ({len(subbasins)}): {', '.join(s['name'] for s in subbasins)}")

    to_albers = pyproj.Transformer.from_crs(pyproj.CRS.from_epsg(4326), pyproj.CRS.from_epsg(5070),
                                            always_xy=True)
    parts = []
    for entry in subbasins:
        source = gis_dir / "subbasins" / f"{entry['name']}.geojson"
        document = json.loads(source.read_text(encoding="utf-8"))
        for feature in document["features"]:
            parts.append(shapely.ops.transform(to_albers.transform, sgeom.shape(feature["geometry"])))
    dissolved = shapely.ops.unary_union(parts)
    if isinstance(dissolved, sgeom.MultiPolygon):
        pieces = sorted(dissolved.geoms, key=lambda g: g.area, reverse=True)
        dropped = float(sum(piece.area for piece in pieces[1:]))
        print(f"dissolve produced {len(pieces)} parts; dropping {len(pieces) - 1} dust parts "
              f"totalling {dropped * KM2_PER_M2:.6f} km2")
        if dropped > 0.001 * pieces[0].area:
            print("GATE FAILED: dropped parts exceed 0.1% of the boundary area")
            return 1
        dissolved = pieces[0]
    hole_area = float(sum(sgeom.Polygon(ring).area for ring in dissolved.interiors))
    if hole_area > 0.001 * dissolved.area:
        print("GATE FAILED: interior holes exceed 0.1% of the boundary area")
        return 1
    boundary = sgeom.Polygon(dissolved.exterior)
    hms_sum = sum(entry["area_mi2"] for entry in subbasins)
    rel_gap = abs(boundary.area * MI2_PER_M2 - hms_sum) / hms_sum
    print(f"boundary {boundary.area * MI2_PER_M2:,.2f} mi2 vs HMS subbasin sum {hms_sum:,.2f} mi2 "
          f"({rel_gap * 100:.3f}%); filled {len(dissolved.interiors)} holes "
          f"totalling {hole_area * KM2_PER_M2:.6f} km2")
    if rel_gap > 0.02:
        print("GATE FAILED: boundary area differs from the HMS subbasin sum by more than 2%")
        return 1

    to_lonlat = pyproj.Transformer.from_crs(pyproj.CRS.from_epsg(5070), pyproj.CRS.from_epsg(4326),
                                            always_xy=True)
    lonlat = shapely.ops.transform(to_lonlat.transform, boundary)
    rounded = shapely.ops.transform(
        lambda x, y: (np.round(x, ROUND_DECIMALS), np.round(y, ROUND_DECIMALS)), lonlat)
    if not rounded.is_valid:
        repaired = shapely.make_valid(rounded)
        if isinstance(repaired, sgeom.MultiPolygon):
            repaired = max(repaired.geoms, key=lambda g: g.area)
        if isinstance(repaired, sgeom.Polygon) and repaired.interiors:
            repaired = sgeom.Polygon(repaired.exterior)
        if not repaired.is_valid:
            print("GATE FAILED: rounding made the boundary invalid beyond repair")
            return 1
        print("  NOTE: rounding pinched the exterior; make_valid applied")
        rounded = repaired
    rounded = sgeom.polygon.orient(rounded, sign=1.0)
    staged_area = shapely.ops.transform(to_albers.transform, rounded).area
    if abs(staged_area - boundary.area) / boundary.area > 1e-6:
        print("GATE FAILED: rounding moved the boundary area by more than 1e-6")
        return 1

    feature = {"type": "Feature",
               "properties": {"name": "Grapevine Dam watershed",
                              "area_km2": round(staged_area * KM2_PER_M2, 6),
                              "hms_subbasins": [entry["name"] for entry in subbasins],
                              "hms_area_mi2": hms_sum},
               "geometry": sgeom.mapping(rounded)}
    collection = {"type": "FeatureCollection", "name": "grapevine-boundary",
                  "crs": {"type": "name", "properties": {"name": "urn:ogc:def:crs:OGC:1.3:CRS84"}},
                  "features": [feature]}
    target = gis_dir / "grapevine-boundary.geojson"
    target.write_text(json.dumps(collection, ensure_ascii=True, separators=(",", ": ")) + "\n",
                      encoding="utf-8", newline="\n")

    manifest_path = gis_dir / "MANIFEST.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["outputs"]["grapevine-boundary.geojson"] = sha256_of(target)
    manifest["grapevine_boundary"] = {
        "generator": "stage_grapevine_boundary.py (trinity_above_dallas example)",
        "source": "dissolve of the seven staged Grapevine subbasin polygons",
        "hms_basin": "Grapevine Dam/2007_Mar_Jul.basin",
        "subbasins": [entry["name"] for entry in subbasins],
        "area_km2": staged_area * KM2_PER_M2,
        "area_mi2": staged_area * MI2_PER_M2,
        "hms_area_mi2": hms_sum,
        "hms_rel_gap": rel_gap,
    }
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n",
                             encoding="utf-8", newline="\n")
    print(f"staged {target} and updated {manifest_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
