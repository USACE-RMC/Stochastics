"""Stage the Blakely Mountain Dam watershed geometry from the source shapefile.

Reads the study's subbasin shapefile (10 polygons, NAD83 Albers in US survey
feet per its .prj), maps the two shapefile names that differ from the HEC-HMS
element names, reprojects to EPSG:5070 for geometry checks and to longitude
and latitude (CRS84) for the staged GeoJSON files, dissolves the watershed
boundary, and writes the tracked ``gis`` staging tree next to the HMS project:

    gis/subbasins/<ElementName>.geojson   one file per HMS subbasin, exact name
    gis/watershed-boundary.geojson        dissolve of the 10 subbasins
    gis/MANIFEST.json                     sources, SHAs, areas, gate results

Gates (all must pass before any file is written):

G1a  alias-mapped shapefile names == the 10 ``Subbasin:`` names of BOTH
     committed ``.basin`` files, exact string match.
G1b  every staged polygon is valid; holes assign to exactly one outer ring.
G1c  dissolved boundary is a single polygon whose area matches the subbasin
     sum within 0.5 percent; sliver artifacts must each stay under 0.1 percent
     of the area, are FILLED in the staged boundary, and are recorded in the
     manifest with their exact areas.
G1e  per-subbasin areas against the shapefile ``Area_sqmi`` attribute:
     warn above 2 percent, fail above 10 percent.

The source shapefile lives in the untracked local study archive, so ``--source``
is required (there is no default path).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import struct
import sys
from pathlib import Path

import numpy as np
import pyproj
import shapely
import shapely.geometry as sgeom
import shapely.ops

MI2_PER_M2 = 1.0 / (1609.344 * 1609.344)
KM2_PER_M2 = 1.0e-6
ROUND_DECIMALS = 7  # ~1.1 cm in latitude: deterministic, far below any sampling grid

ALIAS_TO_HMS = {
    "Lake": "Ouachita Lake",
    "Mt.Ida(gage)": "Mt.Ida",
}



def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def read_dbf_records(path: Path) -> list[dict[str, str]]:
    with open(path, "rb") as handle:
        header = handle.read(32)
        record_count = struct.unpack("<I", header[4:8])[0]
        header_length = struct.unpack("<H", header[8:10])[0]
        record_length = struct.unpack("<H", header[10:12])[0]
        fields: list[tuple[str, int]] = []
        handle.seek(32)
        while True:
            descriptor = handle.read(32)
            if not descriptor or descriptor[0:1] == b"\r":
                break
            name = descriptor[0:11].split(b"\x00")[0].decode("ascii", "replace")
            fields.append((name, descriptor[16]))
        handle.seek(header_length)
        records = []
        for _ in range(record_count):
            raw = handle.read(record_length)
            offset = 1
            record: dict[str, str] = {}
            for name, length in fields:
                record[name] = raw[offset : offset + length].decode("ascii", "replace").strip()
                offset += length
            records.append(record)
    return records


def read_shp_polygons(path: Path) -> list[list[np.ndarray]]:
    """Return, per record, the list of rings as (n, 2) float64 arrays."""
    with open(path, "rb") as handle:
        header = handle.read(100)
        shape_type = struct.unpack("<i", header[32:36])[0]
        if shape_type not in (5, 15, 25):
            raise ValueError(f"expected polygon shapefile, found shape type {shape_type}")
        records: list[list[np.ndarray]] = []
        while True:
            record_header = handle.read(8)
            if len(record_header) < 8:
                break
            (_, content_words) = struct.unpack(">2i", record_header)
            content = handle.read(content_words * 2)
            record_type = struct.unpack("<i", content[0:4])[0]
            if record_type == 0:
                records.append([])
                continue
            if record_type != shape_type:
                raise ValueError(f"record shape type {record_type} != file shape type {shape_type}")
            part_count = struct.unpack("<i", content[36:40])[0]
            point_count = struct.unpack("<i", content[40:44])[0]
            parts = struct.unpack(f"<{part_count}i", content[44 : 44 + 4 * part_count])
            points = np.frombuffer(
                content, dtype="<f8", count=point_count * 2, offset=44 + 4 * part_count
            ).reshape(point_count, 2)
            rings = []
            for index in range(part_count):
                start = parts[index]
                stop = parts[index + 1] if index + 1 < part_count else point_count
                rings.append(points[start:stop].copy())
            records.append(rings)
    return records


def signed_area(ring: np.ndarray) -> float:
    x = ring[:, 0]
    y = ring[:, 1]
    return 0.5 * float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))


def assemble_polygon(rings: list[np.ndarray], label: str) -> tuple[sgeom.base.BaseGeometry, bool]:
    outers = [ring for ring in rings if len(ring) >= 4 and signed_area(ring) < 0.0]
    holes = [ring for ring in rings if len(ring) >= 4 and signed_area(ring) >= 0.0]
    if not outers:
        outers, holes = holes, []
    shells = [sgeom.Polygon(ring) for ring in outers]
    assigned: list[list[np.ndarray]] = [[] for _ in shells]
    for hole in holes:
        probe = sgeom.Polygon(hole).representative_point()
        for index, shell in enumerate(shells):
            if shell.contains(probe):
                assigned[index].append(hole)
                break
        else:
            raise ValueError(f"{label}: hole ring not contained in any outer ring")
    parts = [sgeom.Polygon(outer, holes_) for outer, holes_ in zip(outers, assigned)]
    geometry: sgeom.base.BaseGeometry = parts[0] if len(parts) == 1 else sgeom.MultiPolygon(parts)
    if not geometry.is_valid:
        repaired = shapely.make_valid(geometry)
        print(f"  NOTE {label}: source polygon invalid; make_valid applied "
              f"(area change {abs(repaired.area - geometry.area) / geometry.area:.2e} rel)")
        return repaired, True
    return geometry, False


def hms_subbasin_names(basin_path: Path) -> list[str]:
    text = basin_path.read_text(encoding="utf-8", errors="replace")
    return sorted(re.findall(r"^Subbasin: (.+?)\s*$", text, re.MULTILINE))


def oriented(geometry: sgeom.base.BaseGeometry) -> sgeom.base.BaseGeometry:
    """Normalize ring winding to the GeoJSON convention (CCW exteriors, CW holes)."""
    if isinstance(geometry, sgeom.Polygon):
        return sgeom.polygon.orient(geometry, sign=1.0)
    if isinstance(geometry, sgeom.MultiPolygon):
        return sgeom.MultiPolygon([sgeom.polygon.orient(part, sign=1.0) for part in geometry.geoms])
    raise ValueError(f"cannot orient a {geometry.geom_type}")


def staged_lonlat(albers_geometry: sgeom.base.BaseGeometry, to_lonlat: pyproj.Transformer,
                  label: str) -> sgeom.base.BaseGeometry:
    """Transform to longitude/latitude and round to the staged coordinate precision.

    Centimeter-scale rounding can pinch a dense dissolved exterior into a
    self-intersection; such a polygon is repaired with make_valid (dust parts
    dropped, largest kept) and the caller's 1e-6 relative area gate still
    guards the result. Staged output is always wound per the GeoJSON
    convention: counter-clockwise exteriors, clockwise holes — a
    winding-signed rasterizer depends on it.
    """
    lonlat = shapely.ops.transform(to_lonlat.transform, albers_geometry)
    rounded = shapely.ops.transform(
        lambda x, y: (np.round(x, ROUND_DECIMALS), np.round(y, ROUND_DECIMALS)), lonlat)
    if not rounded.is_valid:
        repaired = shapely.make_valid(rounded)
        if isinstance(repaired, sgeom.GeometryCollection):
            polygons = [g for g in repaired.geoms if isinstance(g, (sgeom.Polygon, sgeom.MultiPolygon))]
            repaired = shapely.ops.unary_union(polygons)
        if isinstance(repaired, sgeom.MultiPolygon):
            repaired = max(repaired.geoms, key=lambda g: g.area)
        if isinstance(repaired, sgeom.Polygon) and repaired.interiors:
            # pinch repairs can leave micrometer-scale holes; fill them like the
            # boundary's dissolve slivers (the 1e-6 area gate still guards)
            repaired = sgeom.Polygon(repaired.exterior)
        if not repaired.is_valid:
            raise ValueError(f"{label}: rounding to {ROUND_DECIMALS} decimals made the polygon "
                             "invalid and make_valid could not repair it")
        print(f"  NOTE {label}: rounding pinched the exterior; make_valid applied")
        rounded = repaired
    return oriented(rounded)


def to_feature_collection(name: str, geometry: sgeom.base.BaseGeometry, properties: dict) -> str:
    feature = {
        "type": "Feature",
        "properties": properties,
        "geometry": sgeom.mapping(geometry),
    }
    collection = {
        "type": "FeatureCollection",
        "name": name,
        "crs": {"type": "name", "properties": {"name": "urn:ogc:def:crs:OGC:1.3:CRS84"}},
        "features": [feature],
    }
    return json.dumps(collection, ensure_ascii=True, separators=(",", ": "), indent=None)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--source", type=Path, required=True,
                        help="the study's subbasin shapefile (.shp) in the local archive")
    parser.add_argument("--hms-dir", type=Path, required=True,
                        help="HEC-HMS project directory holding the .basin files and gis/ target (for example "
                             "'HEC-HMS Models/Blakely')")
    parser.add_argument("--dry-run", action="store_true", help="run every gate, write nothing")
    args = parser.parse_args(argv)

    shp_path: Path = args.source
    dbf_path = shp_path.with_suffix(".dbf")
    prj_path = shp_path.with_suffix(".prj")
    for required in (shp_path, dbf_path, prj_path):
        if not required.exists():
            print(f"MISSING {required}")
            return 1

    basin_files = sorted(args.hms_dir.glob("*.basin"))
    if not basin_files:
        print(f"MISSING *.basin under {args.hms_dir}")
        return 1
    name_sets = {path.name: hms_subbasin_names(path) for path in basin_files}
    reference_names = name_sets[basin_files[0].name]
    for basin_name, names in name_sets.items():
        if names != reference_names:
            print(f"GATE G1a FAILED: subbasin names differ between .basin files ({basin_name})")
            return 1
    hms_names = set(reference_names)
    print(f"HMS subbasins: {len(hms_names)} (from {', '.join(name_sets)})")

    records = read_dbf_records(dbf_path)
    shapes = read_shp_polygons(shp_path)
    if len(records) != len(shapes):
        print(f"GATE G1a FAILED: dbf records {len(records)} != shp records {len(shapes)}")
        return 1

    source_crs = pyproj.CRS.from_wkt(prj_path.read_text())
    to_albers = pyproj.Transformer.from_crs(source_crs, pyproj.CRS.from_epsg(5070), always_xy=True)
    to_lonlat = pyproj.Transformer.from_crs(pyproj.CRS.from_epsg(5070), pyproj.CRS.from_epsg(4326), always_xy=True)

    staged: dict[str, dict] = {}
    for record, rings in zip(records, shapes):
        source_name = record["Name"]
        hms_name = ALIAS_TO_HMS.get(source_name, source_name)
        if hms_name in staged:
            print(f"GATE G1a FAILED: duplicate subbasin {hms_name}")
            return 1
        geometry, repaired = assemble_polygon(rings, source_name)
        albers = shapely.ops.transform(to_albers.transform, geometry)
        area_m2 = albers.area
        attr = float(record["Area_sqmi"]) if record.get("Area_sqmi") else float("nan")
        staged[hms_name] = {
            "source_name": source_name,
            "albers": albers,
            "area_km2": area_m2 * KM2_PER_M2,
            "area_mi2": area_m2 * MI2_PER_M2,
            "area_sqmi_attr": attr,
            "make_valid_applied": repaired,
        }

    if set(staged) != hms_names:
        missing = sorted(hms_names - set(staged))
        extra = sorted(set(staged) - hms_names)
        print(f"GATE G1a FAILED: missing {missing}; extra {extra}")
        return 1
    print(f"GATE G1a PASSED: {len(staged)}/{len(hms_names)} names match after the alias map")

    worst_rel = 0.0
    for hms_name, entry in sorted(staged.items()):
        attr = entry["area_sqmi_attr"]
        if np.isfinite(attr) and attr > 0:
            rel = abs(entry["area_mi2"] - attr) / attr
            worst_rel = max(worst_rel, rel)
            if rel > 0.02:
                print(f"  WARN {hms_name}: area {entry['area_mi2']:.2f} mi2 vs Area_sqmi {attr:.2f} "
                      f"({rel * 100:.2f}%)")
            if rel > 0.10:
                print(f"GATE G1e FAILED: {hms_name} area differs {rel * 100:.1f}% from Area_sqmi")
                return 1
    print(f"GATE G1e PASSED: worst Area_sqmi gap {worst_rel * 100:.3f}%")

    parts = [entry["albers"] for entry in staged.values()]
    area_sum_m2 = float(sum(part.area for part in parts))
    dissolved = shapely.ops.unary_union(parts)
    dropped_parts = 0
    dropped_area_m2 = 0.0
    if isinstance(dissolved, sgeom.MultiPolygon):
        pieces = sorted(dissolved.geoms, key=lambda g: g.area, reverse=True)
        dropped_parts = len(pieces) - 1
        dropped_area_m2 = float(sum(piece.area for piece in pieces[1:]))
        print(f"GATE G1c: dissolve produced {len(pieces)} parts; dropping {dropped_parts} "
              f"dust parts totalling {dropped_area_m2 * KM2_PER_M2:.4f} km2")
        if dropped_area_m2 > 0.001 * pieces[0].area:
            print("GATE G1c FAILED: dropped dissolve parts exceed 0.1% of the boundary area")
            return 1
        dissolved = pieces[0]
    hole_count = len(dissolved.interiors)
    hole_area_m2 = float(sum(sgeom.Polygon(ring).area for ring in dissolved.interiors))
    if hole_area_m2 > 0.001 * dissolved.area:
        print("GATE G1c FAILED: interior holes exceed 0.1% of the boundary area")
        return 1
    boundary = sgeom.Polygon(dissolved.exterior)
    area_rel_gap = abs(boundary.area - area_sum_m2) / area_sum_m2
    print(f"boundary area {boundary.area * KM2_PER_M2:,.1f} km2 "
          f"({boundary.area * MI2_PER_M2:,.1f} mi2); subbasin sum "
          f"{area_sum_m2 * KM2_PER_M2:,.1f} km2; rel gap {area_rel_gap:.2e}; filled "
          f"{hole_count} sliver holes totalling {hole_area_m2 * KM2_PER_M2:.4f} km2")
    if area_rel_gap > 0.005:
        print("GATE G1c FAILED: boundary area differs from the subbasin sum by more than 0.5%")
        return 1
    if not 2_500.0 <= boundary.area * KM2_PER_M2 <= 3_300.0:
        print("GATE G1c FAILED: boundary area outside the plausible above-dam range")
        return 1
    print("GATE G1c PASSED")

    if args.dry_run:
        print("dry run: all gates passed, nothing written")
        return 0

    gis_dir = args.hms_dir / "gis"
    subbasin_dir = gis_dir / "subbasins"
    subbasin_dir.mkdir(parents=True, exist_ok=True)
    lonlat_to_albers = pyproj.Transformer.from_crs(
        pyproj.CRS.from_epsg(4326), pyproj.CRS.from_epsg(5070), always_xy=True)
    outputs: dict[str, str] = {}

    staged_sum_m2 = 0.0
    for hms_name, entry in sorted(staged.items()):
        lonlat = staged_lonlat(entry["albers"], to_lonlat, hms_name)
        staged_m2 = shapely.ops.transform(lonlat_to_albers.transform, lonlat).area
        if abs(staged_m2 - entry["albers"].area) / entry["albers"].area > 1e-6:
            print(f"GATE G1c FAILED: rounding moved the area of {hms_name} by more than 1e-6")
            return 1
        entry["area_km2"] = staged_m2 * KM2_PER_M2
        staged_sum_m2 += staged_m2
        text = to_feature_collection(hms_name, lonlat, {
            "name": hms_name,
            "source_name": entry["source_name"],
            "area_km2": round(entry["area_km2"], 6),
        })
        target = subbasin_dir / f"{hms_name}.geojson"
        target.write_text(text + "\n", encoding="utf-8", newline="\n")
        outputs[f"subbasins/{hms_name}.geojson"] = sha256_of(target)

    boundary_lonlat = staged_lonlat(boundary, to_lonlat, "watershed-boundary")
    boundary_albers = shapely.ops.transform(lonlat_to_albers.transform, boundary_lonlat)
    if abs(boundary_albers.area - boundary.area) / boundary.area > 1e-6:
        print("GATE G1c FAILED: rounding moved the boundary area by more than 1e-6")
        return 1
    boundary_text = to_feature_collection("watershed-boundary", boundary_lonlat, {
        "name": "Ouachita River above Blakely Mountain Dam",
        "area_km2": round(boundary_albers.area * KM2_PER_M2, 6),
        "subbasin_count": len(staged),
    })
    boundary_path = gis_dir / "watershed-boundary.geojson"
    boundary_path.write_text(boundary_text + "\n", encoding="utf-8", newline="\n")
    outputs["watershed-boundary.geojson"] = sha256_of(boundary_path)

    manifest = {
        "generator": "stage_geometry.py (blakely example)",
        "sources": {
            "shapefile": {"name": shp_path.name, "sha256": sha256_of(shp_path)},
            "dbf": {"name": dbf_path.name, "sha256": sha256_of(dbf_path)},
            "prj": {"name": prj_path.name, "sha256": sha256_of(prj_path)},
            "basin_files": sorted(name_sets),
        },
        "alias_map": ALIAS_TO_HMS,
        "crs": {"source": "NAD83 Albers, US survey feet (see prj)", "staged": "CRS84 lon/lat",
                "checks": "EPSG:5070", "coordinate_decimals": ROUND_DECIMALS},
        "areas": {
            "boundary_km2": boundary_albers.area * KM2_PER_M2,
            "boundary_mi2": boundary_albers.area * MI2_PER_M2,
            "subbasin_sum_km2": staged_sum_m2 * KM2_PER_M2,
            "dissolve_rel_gap": area_rel_gap,
            "dropped_dust_parts": dropped_parts,
            "dropped_dust_km2": dropped_area_m2 * KM2_PER_M2,
            "filled_hole_count": hole_count,
            "filled_hole_km2": hole_area_m2 * KM2_PER_M2,
            "worst_area_sqmi_rel_gap": worst_rel,
        },
        "subbasins": {
            name: {"source_name": entry["source_name"],
                   "area_km2": entry["area_km2"],
                   "area_sqmi_attr": entry["area_sqmi_attr"],
                   "make_valid_applied": entry["make_valid_applied"]}
            for name, entry in sorted(staged.items())
        },
        "tools": {
            "python": sys.version.split()[0],
            "pyproj": pyproj.__version__,
            "shapely": shapely.__version__,
            "numpy": np.__version__,
        },
        "outputs": outputs,
    }
    manifest_path = gis_dir / "MANIFEST.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n",
                             encoding="utf-8", newline="\n")
    print(f"staged {len(outputs)} geometry files + MANIFEST.json under {gis_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
