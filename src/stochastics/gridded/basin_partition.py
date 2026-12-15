"""Reconcile digitized sub-basin polygons into an exact partition of their watershed.

Sub-basin polygons digitized independently (from a raster, or edited by hand) rarely tile their
watershed exactly: neighbours overlap along shared edges and leave sliver gaps between them.
``prepare_basin`` refuses such a set, because its sub-basin masks must sum to the watershed mask.
``reconcile_partition`` turns the set into an exact partition with a deterministic, documented rule
and reports every square metre it moves; ``write_partition_geojson`` writes the result as the
GeoJSON files ``prepare_basin`` reads, with the watershed as the union of the reconciled pieces.

The rule
--------
Every boundary of every input polygon is noded once (``shapely.union_all`` of the boundaries) and
polygonized into faces, so neighbouring faces share their vertices exactly. Each face is classified
by the input polygons containing a point on its surface:

- covered by one polygon: it stays with that polygon;
- covered by several polygons (an *overlap*): it goes to the covering polygon of smallest input area,
  ties broken by name in code-point order, so the polygon that releases the area is the one whose
  relative change is smallest;
- covered by none (a *gap*: an interior hole of the union, never the outside of the watershed): it
  goes to the neighbour sharing the longest boundary with it, judged on the faces already assigned,
  ties broken by smaller input area and then by name; a gap whose neighbours are all gaps waits until
  a neighbour is assigned, and a gap touching its neighbours only at points goes to the nearest one.

Each reconciled sub-basin is the union of its faces, and the watershed is the union of all faces.
Because shared edges come from one noding, the exact rasterizer gives sub-basin masks that sum to
the watershed mask to rounding. Input order never changes the result. Disconnected parts of an
input polygon stay with it.

Geometry is planar: pass coordinates in an equal-area projection (for example EPSG:5070 over the
conterminous United States), so the areas the rule compares and the report lists are true areas.
Needs shapely (``hydrostochastics[geo]``); importing the module does not.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any

import numpy as np

from stochastics.gridded._files import write_atomically

__all__ = [
    "PARTITION_CONTRACT",
    "PartitionPiece",
    "PartitionReconciliation",
    "reconcile_partition",
    "write_partition_geojson",
]

PARTITION_CONTRACT = "stochastics.gridded.basin-partition"
"""Contract identifier of the ``partition.json`` report ``write_partition_geojson`` writes (version 1.0)."""

_MISSING = 'stochastics.gridded.basin_partition needs shapely; install "hydrostochastics[geo]".'


def _shapely() -> Any:
    """Import shapely on first use, naming the extra that provides it."""
    try:
        import shapely
    except ImportError as error:  # pragma: no cover - exercised only without the extra
        raise ImportError(_MISSING) from error
    return shapely


@dataclass(frozen=True)
class PartitionPiece:
    """One face of the noded input whose ownership the rule decided.

    Parameters
    ----------
    kind : str
        ``"overlap"`` (covered by several inputs) or ``"gap"`` (covered by none).
    area : float
        Planar area of the face, in squared coordinate units.
    owner : str
        The sub-basin that receives the face.
    candidates : tuple of str
        For an overlap, the covering sub-basins; for a gap, the neighbours sharing its boundary (or the
        nearest one); sorted by name.
    shared_length : float
        For a gap, the boundary length shared with the owner (zero when assigned by distance); zero
        for an overlap.
    """

    kind: str
    area: float
    owner: str
    candidates: tuple
    shared_length: float = 0.0


@dataclass(frozen=True, eq=False)
class PartitionReconciliation:
    """An exact partition of a watershed and the record of what the rule moved.

    Parameters
    ----------
    subbasins : Mapping of str to shapely geometry
        Reconciled Polygon or MultiPolygon per sub-basin, in the input order.
    watershed : shapely geometry
        The union of the reconciled sub-basins.
    source_areas : Mapping of str to float
        Input polygon areas.
    pieces : tuple of PartitionPiece
        Every overlap and gap face, sorted by kind, owner, then descending area.
    """

    subbasins: Mapping
    watershed: Any
    source_areas: Mapping
    pieces: tuple

    @property
    def moved_area(self) -> float:
        """Total area whose ownership changed: overlaps released plus gaps filled."""
        released = sum(p.area * (len(p.candidates) - 1) for p in self.pieces if p.kind == "overlap")
        return float(released + sum(p.area for p in self.pieces if p.kind == "gap"))

    def area_table(self) -> list[dict]:
        """Return one row per sub-basin: source, released overlap, received gap and final areas.

        Returns
        -------
        list of dict
            Keys ``name``, ``source_area``, ``overlap_released``, ``gap_received``, ``final_area`` and
            ``moved_area`` (released plus received), in the input order.
        """
        released = dict.fromkeys(self.subbasins, 0.0)
        received = dict.fromkeys(self.subbasins, 0.0)
        for piece in self.pieces:
            if piece.kind == "overlap":
                for name in piece.candidates:
                    if name != piece.owner:
                        released[name] += piece.area
            else:
                received[piece.owner] += piece.area
        return [{"name": name, "source_area": float(self.source_areas[name]), "overlap_released": released[name],
                 "gap_received": received[name], "final_area": float(geometry.area),
                 "moved_area": released[name] + received[name]}
                for name, geometry in self.subbasins.items()]


def _check_inputs(subbasins: Mapping, shapely: Any) -> dict:
    """Refuse empty mappings, bad names, and empty, invalid or non-areal geometries."""
    if not isinstance(subbasins, Mapping) or not subbasins:
        raise ValueError("subbasins must be a non-empty name-to-polygon mapping.")
    checked = {}
    for name, geometry in subbasins.items():
        if not isinstance(name, str) or not name.strip():
            raise ValueError("Sub-basin names must be non-empty strings.")
        kind = getattr(geometry, "geom_type", None)
        if kind not in ("Polygon", "MultiPolygon"):
            raise ValueError(f"Sub-basin {name!r} must be a Polygon or MultiPolygon; got {kind}.")
        if geometry.is_empty or not geometry.area > 0:
            raise ValueError(f"Sub-basin {name!r} is empty.")
        if not geometry.is_valid:
            raise ValueError(f"Sub-basin {name!r} is not a valid polygon ({shapely.is_valid_reason(geometry)}); "
                             "repair it (for example with shapely.make_valid) before reconciling.")
        coordinates = shapely.get_coordinates(geometry)
        if not np.all(np.isfinite(coordinates)):
            raise ValueError(f"Sub-basin {name!r} has non-finite coordinates.")
        checked[name] = geometry
    return checked


def _union(shapely: Any, geometries: list) -> Any:
    """Union faces of one noding; the coverage union keeps their shared vertices exactly."""
    coverage = getattr(shapely, "coverage_union_all", None)
    return coverage(geometries) if coverage is not None else shapely.union_all(geometries)


def reconcile_partition(subbasins: Mapping[str, Any], *, max_moved_fraction: float = 1e-3
                        ) -> PartitionReconciliation:
    """Turn overlapping or gapped sub-basin polygons into an exact partition of their union.

    Parameters
    ----------
    subbasins : Mapping of str to shapely Polygon or MultiPolygon
        Valid planar polygons in an equal-area projection, keyed by sub-basin name.
    max_moved_fraction : float, default 1e-3
        Refuse when the moved area (overlaps released plus gaps filled) exceeds this fraction of the
        reconciled watershed area: reconciliation repairs digitizing slivers, not wrong polygons.

    Returns
    -------
    PartitionReconciliation
        The reconciled sub-basins (in the input order), the watershed, and every moved face.

    Raises
    ------
    ValueError
        If an input is empty, invalid, not a polygon or badly named, the moved area exceeds
        ``max_moved_fraction``, or the noded faces fail to reproduce the input areas (a robustness
        failure of the overlay).
    ImportError
        If shapely is not installed.

    Notes
    -----
    The rule is stated in the module documentation. The face classification is checked: each input's
    area must equal the sum of the faces covering it to a relative 1e-9.
    """
    shapely = _shapely()
    if not (isinstance(max_moved_fraction, (int, float)) and 0 <= max_moved_fraction <= 1):
        raise ValueError("max_moved_fraction must lie in [0, 1].")
    sources = _check_inputs(subbasins, shapely)
    names = list(sources)
    geometries = [sources[name] for name in names]
    areas = {name: float(sources[name].area) for name in names}

    noded = shapely.union_all([shapely.boundary(g) for g in geometries])
    faces = shapely.get_parts(shapely.polygonize(shapely.get_parts(noded)))
    faces = faces[shapely.area(faces) > 0]
    points = shapely.point_on_surface(faces)
    tree = shapely.STRtree(geometries)
    face_index, source_index = tree.query(points, predicate="within")
    covering: list[list[str]] = [[] for _ in range(len(faces))]
    for f, s in zip(face_index.tolist(), source_index.tolist()):
        covering[f].append(names[s])
    face_areas = shapely.area(faces)
    for position, name in enumerate(names):
        covered = sum(face_areas[f] for f in range(len(faces)) if name in covering[f])
        if abs(covered - areas[name]) > 1e-9 * areas[name]:
            raise ValueError(f"Noding did not reproduce the area of {name!r} ({covered!r} vs {areas[name]!r}); the "
                             "overlay is not robust for this input.")

    owner: list[str | None] = [None] * len(faces)
    pieces: list[PartitionPiece] = []
    for f, names_here in enumerate(covering):
        if len(names_here) == 1:
            owner[f] = names_here[0]
        elif len(names_here) > 1:
            chosen = min(names_here, key=lambda n: (areas[n], n))
            owner[f] = chosen
            pieces.append(PartitionPiece("overlap", float(face_areas[f]), chosen, tuple(sorted(names_here))))

    gaps = [f for f in range(len(faces)) if owner[f] is None]
    if gaps:
        face_tree = shapely.STRtree(faces)
        boundaries = shapely.boundary(faces)
        pending = sorted(gaps, key=lambda f: (-face_areas[f], shapely.to_wkb(faces[f])))
        while pending:
            progressed, waiting = False, []
            for f in pending:
                shared: dict[str, float] = {}
                for g in face_tree.query(faces[f], predicate="intersects").tolist():
                    if g == f or owner[g] is None:
                        continue
                    length = float(shapely.length(shapely.intersection(boundaries[f], boundaries[g])))
                    if length > 0:
                        shared[owner[g]] = shared.get(owner[g], 0.0) + length
                if shared:
                    chosen = min(shared, key=lambda n: (-shared[n], areas[n], n))
                    owner[f] = chosen
                    pieces.append(PartitionPiece("gap", float(face_areas[f]), chosen, tuple(sorted(shared)),
                                                 shared[chosen]))
                    progressed = True
                else:
                    waiting.append(f)
            if not progressed:
                for f in waiting:
                    distance = {name: float(shapely.distance(faces[f], sources[name])) for name in names}
                    chosen = min(distance, key=lambda n: (distance[n], areas[n], n))
                    owner[f] = chosen
                    pieces.append(PartitionPiece("gap", float(face_areas[f]), chosen, (chosen,), 0.0))
                waiting = []
            pending = waiting

    grouped: dict[str, list] = {name: [] for name in names}
    for f, name in enumerate(owner):
        grouped[name].append(faces[f])
    reconciled = {}
    for name in names:
        if not grouped[name]:
            raise ValueError(f"Sub-basin {name!r} keeps no area after reconciliation.")
        reconciled[name] = _union(shapely, grouped[name])
    watershed = _union(shapely, list(faces))
    pieces.sort(key=lambda p: (p.kind, p.owner, -p.area, p.candidates))
    result = PartitionReconciliation(MappingProxyType(reconciled), watershed, MappingProxyType(areas), tuple(pieces))
    if result.moved_area > max_moved_fraction * watershed.area:
        raise ValueError(f"Reconciliation would move {result.moved_area!r} of {watershed.area!r} "
                         f"(more than max_moved_fraction = {max_moved_fraction!r}); the polygons disagree by more "
                         "than digitizing slivers.")
    return result


def _feature_collection(name: str, geometry: Any, properties: dict, shapely: Any) -> bytes:
    """Return one-feature GeoJSON bytes with shortest round-trip coordinates."""
    document = {"type": "FeatureCollection", "name": name,
                "features": [{"type": "Feature", "properties": properties,
                              "geometry": shapely.geometry.mapping(shapely.geometry.polygon.orient(geometry, 1.0)
                                                                   if geometry.geom_type == "Polygon" else
                                                                   shapely.MultiPolygon([
                                                                       shapely.geometry.polygon.orient(p, 1.0)
                                                                       for p in geometry.geoms]))}]}
    return (json.dumps(document, ensure_ascii=True, separators=(",", ":"), allow_nan=False) + "\n").encode("ascii")


def write_partition_geojson(result: PartitionReconciliation, directory: str | Path, *,
                            transform: Callable[[np.ndarray, np.ndarray], tuple] | None = None,
                            watershed_name: str = "watershed-boundary",
                            metadata: Mapping[str, Any] | None = None) -> dict:
    """Write the reconciled partition as the GeoJSON files ``prepare_basin`` reads, plus a report.

    Parameters
    ----------
    result : PartitionReconciliation
        The reconciled partition.
    directory : path-like
        Destination directory, created when missing. Writes ``<name>.geojson`` per sub-basin,
        ``<watershed_name>.geojson`` and ``partition.json`` (contract
        ``stochastics.gridded.basin-partition`` 1.0: the area table, every moved face and the SHA-256
        of every file written).
    transform : callable, optional
        Vectorized ``(x, y) -> (x', y')`` applied to every vertex, for example a pyproj
        ``Transformer.transform`` to longitude and latitude. One call per geometry maps a shared vertex
        to the same output everywhere, so the written files still partition exactly.
    watershed_name : str, default "watershed-boundary"
        File stem of the watershed.
    metadata : Mapping, optional
        JSON-serializable provenance copied into the report under ``metadata``.

    Returns
    -------
    dict
        ``{"watershed": Path, "subbasins": {name: Path}, "report": Path}``, sub-basins in input order.

    Raises
    ------
    TypeError
        If ``result`` is not a ``PartitionReconciliation``.
    ValueError
        If a sub-basin name is not usable as a file name.
    """
    shapely = _shapely()
    if not isinstance(result, PartitionReconciliation):
        raise TypeError("result must be a PartitionReconciliation.")
    for name in [*result.subbasins, watershed_name]:
        if any(c in name for c in '/\\:*?"<>|') or name in (".", "..", "partition") or name != name.strip():
            raise ValueError(f"{name!r} is not usable as a file name.")
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)

    def mapped(geometry: Any) -> Any:
        """Apply the vertex transform once to the whole geometry."""
        if transform is None:
            return geometry
        return shapely.transform(geometry, lambda xy: np.column_stack(transform(xy[:, 0], xy[:, 1])))

    paths, digests = {}, {}
    for name, geometry in result.subbasins.items():
        data = _feature_collection(name, mapped(geometry), {"name": name}, shapely)
        path = directory / f"{name}.geojson"
        write_atomically(path, data)
        paths[name], digests[f"{name}.geojson"] = path, hashlib.sha256(data).hexdigest()
    data = _feature_collection(watershed_name, mapped(result.watershed), {"name": watershed_name}, shapely)
    watershed_path = directory / f"{watershed_name}.geojson"
    write_atomically(watershed_path, data)
    digests[f"{watershed_name}.geojson"] = hashlib.sha256(data).hexdigest()
    report = {"contract": PARTITION_CONTRACT, "version": "1.0",
              "rule": {"overlap": "smallest covering source area, then name",
                       "gap": "longest shared boundary with assigned faces, then smaller source area, then name; "
                              "nearest by distance when no boundary is shared"},
              "watershed_area": float(result.watershed.area), "moved_area": result.moved_area,
              "subbasins": result.area_table(),
              "pieces": [{"kind": p.kind, "area": p.area, "owner": p.owner, "candidates": list(p.candidates),
                          "shared_length": p.shared_length} for p in result.pieces],
              "files": digests, "metadata": dict(metadata or {})}
    report_path = directory / "partition.json"
    write_atomically(report_path, (json.dumps(report, indent=1, sort_keys=True, allow_nan=False) + "\n").encode())
    return {"watershed": watershed_path, "subbasins": paths, "report": report_path}
