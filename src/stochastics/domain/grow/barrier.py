"""Barriers to storm transposition: a closed polygon of published boundaries a study states as hard or soft.

The rule is that of HMR 51 (section 2.4.2): no storm is transposed across a major ridge. The ridge is drawn with the
drainage divides of the USGS Watershed Boundary Dataset (WBD), whose hydrologic units are bounded by them, so the barrier
is the union of named units (``read_units``), cleaned into the package's own ``Polygon`` (``permitted_polygon``). The
polygon is closed on purpose: an open crest line leaks around its ends (a Cascade crest line stops at the Columbia
Gorge), while a closed region can be left only across its own boundary. EPA Level III ecoregions label placements for
reporting (``label``).

``stochastics.domain.grow.build.buffer_barrier`` opens a barrier where the basin crosses it, and
``stochastics.domain.grow.layout`` measures each placement's spill share against it (the share of the footprint's weight
across it). A **hard** barrier, a mountain divide, is a wall: a placement with more than a share of its footprint across
it never joins a domain, and no domain grows through it. A **soft** barrier is a preference: the placements across it
join a domain last and leave it first (``stochastics.domain.grow.build``). No placement is refused for its footprint touching
a barrier.

Shapefiles are read with pyogrio and reprojected with pyproj, and shapely carries the union and the cleaning (the
``geo`` extra; each is imported at the first call). The planar unit of the target CRS is taken to be the metre.

References: Schreiner, L.C., Riedel, J.T. (1978), Probable Maximum Precipitation Estimates, United States East of
the 105th Meridian, Hydrometeorological Report No. 51, National Oceanic and Atmospheric Administration; U.S.
Geological Survey and U.S. Department of Agriculture, Natural Resources Conservation Service (2013), Federal
Standards and Procedures for the National Watershed Boundary Dataset (WBD), Techniques and Methods 11-A3; Omernik,
J.M., Griffith, G.E. (2014), Ecoregions of the conterminous United States: evolution of a hierarchical spatial
framework, Environmental Management 54(6).
"""

from __future__ import annotations

import hashlib
import math
import os
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import numpy as np

from stochastics.geometry.polygon import Polygon, Ring

__all__ = ["BARRIER_KEYS", "SHAPEFILE_PARTS", "differences", "identified", "label", "layer_sha256", "permitted_polygon", "read_units",
           "units_of"]

BARRIER_KEYS = ("layer", "field", "codes", "union_basin")
"""What names a barrier: the boundary layer, the attribute naming a unit, the permitted units, and whether the basin's own
outline joins them (for a basin no divide bounds)."""

_SQUARE_METRES_PER_KM2 = 1.0e6
"""Square metres in a square kilometre."""


def _text(value: object) -> str:
    """Return a field value as text, empty for a null."""
    return "" if value is None else str(value)


def _read_features(path: str | os.PathLike[str], field: str) -> tuple[str, np.ndarray, np.ndarray]:
    """Read one field and every geometry of a vector file in a single pass.

    Parameters
    ----------
    path : str or os.PathLike
        The vector file (a shapefile, or any format GDAL reads).
    field : str
        The attribute to read.

    Returns
    -------
    tuple
        The CRS the file declares, the field's values as text (empty for a null), and the geometries as WKB.

    Raises
    ------
    ValueError
        If the file has no such field or declares no CRS.
    """
    from pyogrio.raw import read

    meta, _fids, geometry, field_data = read(os.fspath(path), columns=[field], force_2d=True)
    fields = [str(name) for name in meta["fields"]]
    if field not in fields:
        raise ValueError(f"{os.fspath(path)} has no field {field!r}.")
    crs = meta.get("crs")
    if not crs:
        raise ValueError(f"{os.fspath(path)} declares no CRS, so its coordinates cannot be reprojected.")
    values = np.array([_text(value) for value in field_data[fields.index(field)]], dtype=object)
    return str(crs), values, geometry


def read_units(path: str | os.PathLike[str], *, field: str, codes: Iterable[str],
               target_crs: str = "EPSG:5070") -> Any:
    """Read the named units of a boundary layer and union them in the target CRS.

    The file is read once. Features whose ``field`` value (as text) is one of ``codes`` are kept, reprojected from
    the CRS the file declares, repaired with ``shapely.make_valid`` where invalid, and unioned, so units that share
    a divide merge into one region.

    Parameters
    ----------
    path : str or os.PathLike
        The boundary layer, such as a WBD ``WBDHU4.shp``.
    field : str
        The attribute naming each unit, such as ``"huc4"``.
    codes : iterable of str
        The units to keep, such as ``["1708", "1709", "1710", "1711"]``.
    target_crs : str, default "EPSG:5070"
        The CRS of the result, in any form pyproj reads.

    Returns
    -------
    shapely.Geometry
        The union of the kept units: a ``Polygon`` or ``MultiPolygon``, possibly with holes.

    Raises
    ------
    TypeError
        If ``codes`` is a single string rather than an iterable of codes.
    ValueError
        If ``codes`` is empty, a code names no feature, the file has no such field, or it declares no CRS.

    Examples
    --------
    >>> west = read_units("WBDHU4.shp", field="huc4", codes=["1708", "1709", "1710", "1711"])  # doctest: +SKIP
    """
    import shapely
    from pyproj import Transformer

    if isinstance(codes, (str, bytes)):
        raise TypeError("codes must be an iterable of codes, not a single string.")
    wanted = {str(code) for code in codes}
    if not wanted:
        raise ValueError("codes must name at least one unit.")
    crs, values, geometry = _read_features(path, field)
    keep = np.array([value in wanted for value in values], dtype=bool)
    missing = sorted(wanted - set(values[keep].tolist()))
    if missing:
        raise ValueError(f"No feature of {os.fspath(path)} has {field} in {missing}.")
    shapes = shapely.from_wkb(geometry[keep])
    transformer = Transformer.from_crs(crs, target_crs, always_xy=True)
    projected = shapely.transform(shapes, lambda xy: np.column_stack(transformer.transform(xy[:, 0], xy[:, 1])))
    invalid = ~shapely.is_valid(projected)
    if invalid.any():
        projected[invalid] = shapely.make_valid(projected[invalid])
    return shapely.union_all(projected)



def units_of(spec: Any, basin: Any) -> Any:
    """Return a barrier's units: the named units of its layer, joined with the basin's outline when it asks.

    Parameters
    ----------
    spec : mapping
        The barrier: ``layer``, ``field``, ``codes`` and optionally ``union_basin`` (default False), the keys of
        ``BARRIER_KEYS`` (one of a study's ``domain.grow.barriers``).
    basin : shapely.Geometry
        The basin's outline in the target CRS.

    Returns
    -------
    shapely.Geometry
        The units (``read_units``), unioned with ``basin`` when ``union_basin`` is true.
    """
    import shapely

    units = read_units(spec["layer"], field=spec["field"], codes=spec["codes"])
    return shapely.union_all([units, basin]) if spec.get("union_basin") else units


SHAPEFILE_PARTS = (".shp", ".shx", ".dbf", ".prj", ".cpg")
"""The files of a shapefile that its digest covers, in this order, those present."""


def layer_sha256(path: str | os.PathLike[str]) -> str:
    """Return the SHA-256 of a boundary layer's content: the file, and for a shapefile its companions (``SHAPEFILE_PARTS``).

    Each part enters by its suffix and bytes, so the digest does not depend on the folder or on the case of the suffixes.

    Parameters
    ----------
    path : str or os.PathLike
        The layer, such as ``WBDHU4.shp`` or a GeoJSON file.

    Returns
    -------
    str
        The hex digest.

    Raises
    ------
    FileNotFoundError
        If the layer does not exist.
    """
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"The barrier layer {path} does not exist.")
    parts = [path]
    if path.suffix.lower() == ".shp":
        stem = path.stem.casefold()  # a Windows volume names WBDHU4.dbf and wbdhu4.dbf alike
        present = {member.suffix.lower(): member for member in path.parent.iterdir() if member.is_file() and member.stem.casefold() == stem}
        parts = [present[suffix] for suffix in SHAPEFILE_PARTS if suffix in present]
    digest = hashlib.sha256()
    for part in parts:
        digest.update(part.suffix.lower().encode("ascii") + bytes(1))
        with part.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1 << 22), b""):
                digest.update(chunk)
        digest.update(bytes(1))
    return digest.hexdigest()


def identified(spec: Any) -> dict:
    """Return a barrier with its layer's digest, ``layer_sha256``, the identity a grid plan records.

    Parameters
    ----------
    spec : mapping
        The barrier (``BARRIER_KEYS``); a ``layer_sha256`` it holds is kept, otherwise it is read from the layer.

    Returns
    -------
    dict
        The barrier's keys of ``BARRIER_KEYS`` and ``layer_sha256``.

    Raises
    ------
    FileNotFoundError
        If the digest must be read and the layer does not exist.
    """
    named = {key: spec[key] for key in BARRIER_KEYS if key in spec}
    return named | {"layer_sha256": spec.get("layer_sha256") or layer_sha256(spec["layer"])}


def _key(spec: Any, digest: str) -> dict:
    """Return the parts of a barrier that name it: its layer's digest, the field, the sorted codes and the basin rule."""
    return {"layer": digest, "field": str(spec["field"]), "codes": sorted({str(code) for code in spec["codes"]}),
            "union_basin": bool(spec.get("union_basin", False))}


def differences(planned: Any, stated: Any) -> list[str]:
    """Return the keys in which two barriers differ, in ``BARRIER_KEYS`` order.

    The layer is compared by its content (``layer_sha256``), so a layer moved to another folder is the same barrier and two
    layers of one file name but other content are two; the codes are compared as a set.

    Parameters
    ----------
    planned : mapping
        The barrier a grid was planned on, with its ``layer_sha256`` (``identified``).
    stated : mapping
        The barrier now stated (``units_of``); its layer's digest is read from the layer unless it holds one.

    Returns
    -------
    list of str
        The keys that differ; empty when the barriers are the same.

    Raises
    ------
    ValueError
        If ``planned`` records no ``layer_sha256`` (a grid planned before the digest was recorded): re-plan the grid.
    FileNotFoundError
        If the stated layer must be read and does not exist.
    """
    if not planned.get("layer_sha256"):
        raise ValueError("The planned barrier records no layer_sha256, so which layer content it was planned on is unknown; "
                         "re-plan the grid (search_grid.plan_grid records it).")
    a = _key(planned, planned["layer_sha256"])
    b = _key(stated, stated.get("layer_sha256") or layer_sha256(stated["layer"]))
    return [name for name in BARRIER_KEYS if a[name] != b[name]]


def _polygon_parts(geometry: Any) -> list[Any]:
    """Return the single polygons of a geometry; lines and points carry no area and are dropped."""
    if geometry is None or geometry.is_empty:
        return []
    if geometry.geom_type == "Polygon":
        return [geometry]
    if geometry.geom_type in ("MultiPolygon", "GeometryCollection"):
        return [part for member in geometry.geoms for part in _polygon_parts(member)]
    return []


def _ring(coordinates: np.ndarray, outer: bool) -> Ring:
    """Build an implicitly-closed ring wound counter-clockwise for an outer ring, clockwise for a hole."""
    x = np.asarray(coordinates[:, 0], dtype=np.float64)
    y = np.asarray(coordinates[:, 1], dtype=np.float64)
    keep = np.ones(x.size, dtype=bool)
    keep[1:] = (x[1:] != x[:-1]) | (y[1:] != y[:-1])
    x, y = x[keep], y[keep]
    if x.size > 1 and x[0] == x[-1] and y[0] == y[-1]:
        x, y = x[:-1], y[:-1]
    ring = Ring(x, y)
    if (ring.signed_area > 0.0) != outer:
        ring = Ring(x[::-1], y[::-1])
    return ring


def permitted_polygon(geometry: Any, *, min_part_km2: float = 1.0) -> Polygon:
    """Clean a union of units into a closed permitted region of the package's own polygon type.

    Every polygon part at least ``min_part_km2`` in area is kept with its holes at least ``min_part_km2`` in area;
    smaller parts (slivers, small islands) are dropped and smaller holes (gaps between neighbouring units) are
    filled. Each kept part contributes its outer ring counter-clockwise and its holes clockwise, so the result is a
    multipart ``Polygon`` whose net area is the signed sum of its rings and whose interior is closed by its rings.

    Parameters
    ----------
    geometry : shapely.Geometry
        A polygonal geometry in the target CRS, such as ``read_units`` returns; lines and points are ignored.
    min_part_km2 : float, default 1.0
        The smallest part or hole kept, in square kilometres, the CRS unit being the metre.

    Returns
    -------
    Polygon
        The permitted region.

    Raises
    ------
    TypeError
        If ``geometry`` is not a shapely geometry.
    ValueError
        If ``min_part_km2`` is negative or not finite, or no part is large enough to keep.

    Examples
    --------
    >>> import shapely
    >>> region = permitted_polygon(shapely.box(0.0, 0.0, 2000.0, 1000.0))
    >>> len(region.rings), region.area
    (1, 2000000.0)
    """
    import shapely

    if not isinstance(geometry, shapely.Geometry):
        raise TypeError(f"geometry must be a shapely geometry; got {type(geometry).__name__}.")
    smallest = float(min_part_km2)
    if not math.isfinite(smallest) or smallest < 0.0:
        raise ValueError(f"min_part_km2 must be a non-negative finite value; got {min_part_km2!r}.")
    threshold = smallest * _SQUARE_METRES_PER_KM2
    rings: list[Ring] = []
    for part in _polygon_parts(geometry):
        if part.area < threshold:
            continue
        rings.append(_ring(np.asarray(part.exterior.coords), outer=True))
        for interior in part.interiors:
            if shapely.Polygon(interior).area >= threshold:
                rings.append(_ring(np.asarray(interior.coords), outer=False))
    if not rings:
        raise ValueError(f"No part of the geometry is at least {smallest} km2.")
    return Polygon(rings)


def label(points_x: np.ndarray, points_y: np.ndarray, path: str | os.PathLike[str], *, field: str,
          target_crs: str = "EPSG:5070") -> np.ndarray:
    """Label points with the field value of the polygon each falls in.

    The layer is read once, the points are reprojected from ``target_crs`` into the CRS the layer declares (so its
    polygons are tested as drawn), and each point takes the value of the first feature, in file order, that contains
    it. A point on a shared boundary is contained by neither neighbour in the strict sense and may go unlabelled.

    Parameters
    ----------
    points_x : array_like of float
        The points' x coordinates in ``target_crs``.
    points_y : array_like of float
        The points' y coordinates, parallel to ``points_x``.
    path : str or os.PathLike
        The polygon layer, such as the EPA Level III ``us_eco_l3.shp``.
    field : str
        The attribute to report, such as ``"US_L3CODE"``.
    target_crs : str, default "EPSG:5070"
        The CRS of the points, in any form pyproj reads.

    Returns
    -------
    numpy.ndarray
        One string per point (an object array of the points' shape): the containing feature's value as text, empty
        where no feature contains the point.

    Raises
    ------
    ValueError
        If the coordinate arrays differ in shape, the file has no such field, or it declares no CRS.

    Examples
    --------
    >>> label(x, y, "us_eco_l3.shp", field="US_L3CODE")  # doctest: +SKIP
    array(['2', '4', ''], dtype=object)
    """
    import shapely
    from pyproj import Transformer

    x = np.asarray(points_x, dtype=np.float64)
    y = np.asarray(points_y, dtype=np.float64)
    if x.shape != y.shape:
        raise ValueError(f"points_x and points_y must have the same shape; got {x.shape} and {y.shape}.")
    crs, values, geometry = _read_features(path, field)
    source_x, source_y = Transformer.from_crs(target_crs, crs, always_xy=True).transform(x.ravel(), y.ravel())
    points = shapely.points(np.asarray(source_x, dtype=np.float64), np.asarray(source_y, dtype=np.float64))
    tree = shapely.STRtree(shapely.from_wkb(geometry))
    point_index, feature_index = tree.query(points, predicate="within")
    labels = np.full(points.size, "", dtype=object)
    order = np.lexsort((feature_index, point_index))
    point_index, feature_index = point_index[order], feature_index[order]
    first = np.ones(point_index.size, dtype=bool)
    first[1:] = point_index[1:] != point_index[:-1]
    labels[point_index[first]] = values[feature_index[first]]
    return labels.reshape(x.shape)
