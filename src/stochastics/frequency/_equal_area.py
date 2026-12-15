"""Private equal-area helpers the frequency data plane shares: boundary rings in CONUS Albers.

The HUC-2 detection, the record's boundary area and the cell map's display outline read a
longitude/latitude boundary in CONUS Albers equal area (EPSG:5070) through pyproj and shapely
(the ``frequency`` extra).
"""
from __future__ import annotations

from typing import Any, Sequence

import numpy as np

__all__ = ["equal_area_m2", "equal_area_polygon", "project_equal_area"]

_EQUAL_AREA = "EPSG:5070"


def project_equal_area(rings: Sequence[tuple[np.ndarray, np.ndarray]]) -> list[np.ndarray]:
    """Project longitude/latitude rings to CONUS Albers equal area (EPSG:5070), in metres.

    Parameters
    ----------
    rings : sequence of (x, y) arrays
        Rings in longitude/latitude degrees.

    Returns
    -------
    list of numpy.ndarray
        One (n, 2) array of projected coordinates per ring, in the input order.
    """
    from pyproj import Transformer

    project = Transformer.from_crs("EPSG:4326", _EQUAL_AREA, always_xy=True)
    return [np.column_stack(project.transform(np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64)))
            for x, y in rings]


def _signed_area(ring: np.ndarray) -> float:
    """Return a projected ring's shoelace area, positive when it winds counter-clockwise.

    Parameters
    ----------
    ring : numpy.ndarray
        An (n, 2) array of projected coordinates, implicitly closed.

    Returns
    -------
    float
        The signed area in square metres.
    """
    x, y = ring[:, 0], ring[:, 1]
    return 0.5 * float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))


def equal_area_polygon(rings: Sequence[tuple[np.ndarray, np.ndarray]]) -> Any:
    """Build the boundary in EPSG:5070: the exteriors united, the holes subtracted.

    Parameters
    ----------
    rings : sequence of (x, y) arrays
        Rings in longitude/latitude degrees, oriented as ``read_crs84_rings`` orients
        them: exteriors counter-clockwise, holes clockwise.

    Returns
    -------
    shapely.geometry.base.BaseGeometry
        The boundary in EPSG:5070 metres.
    """
    from shapely.geometry import Polygon
    from shapely.ops import unary_union

    exteriors, holes = [], []
    for ring in project_equal_area(rings):
        (exteriors if _signed_area(ring) > 0.0 else holes).append(Polygon(ring))
    polygon = unary_union(exteriors).buffer(0)
    return polygon.difference(unary_union(holes)) if holes else polygon


def equal_area_m2(rings: Sequence[tuple[np.ndarray, np.ndarray]]) -> float:
    """Return the boundary's area in square metres (EPSG:5070).

    Parameters
    ----------
    rings : sequence of (x, y) arrays
        Rings in longitude/latitude degrees, oriented as ``equal_area_polygon`` reads them.

    Returns
    -------
    float
        The equal-area boundary area in square metres.
    """
    return float(equal_area_polygon(rings).area)
