"""Detect the HUC-2 region of a watershed boundary.

The region selects the NUREG/CR-7271 areal-reduction table an analysis applies. The
bundled layer is the USGS Watershed Boundary Dataset's HU2 polygons for regions 01–18,
simplified for screening use; its provenance (source, retrieval date, tolerance and
checksum) is ``data/wbd_huc2_conus.json``.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from functools import lru_cache
from importlib.resources import files
from pathlib import Path
from types import MappingProxyType
from typing import Any, Sequence

import numpy as np

from stochastics.frequency._equal_area import equal_area_polygon
from stochastics.frequency.areal import read_crs84_rings

HUC2_REGIONS = MappingProxyType({
    "01": "NewEngland", "02": "MidAtlantic", "03": "SouthAtlanticGulf", "04": "GreatLakes", "05": "Ohio",
    "06": "Tennessee", "07": "UpperMississippi", "08": "LowerMississippi", "09": "SourisRedRainy",
    "10": "Missouri", "11": "ArkansasWhiteRed", "12": "TexasGulf", "13": "RioGrande", "14": "UpperColorado",
    "15": "LowerColorado", "16": "GreatBasin", "17": "PacificNorthwest", "18": "California"})
"""Two-digit conterminous hydrologic regions mapped to the ``Huc2Region`` member names, which
``arf_table.estimate_factor`` reads as region names (the same table the watershed tools
carry)."""

__all__ = ["Huc2Detection", "detect_huc2", "region_for_code"]

_OUTSIDE = ("The boundary lies outside HUC-2 regions 01–18; no published areal-reduction table exists there, "
            "so analyses must state a factor.")

_STRADDLE_SHARE = 0.98
"""The dominant-region share at or below which a boundary is reported as straddling regions.

The bundled layer is simplified at 0.01 degrees, which moves region borders by about
1 km, so a watershed wholly inside one region can read a share near 0.99 (Blakely reads
0.992). The warning is advisory and the region is user-overridable.
"""

@dataclass(frozen=True)
class Huc2Detection:
    """The HUC-2 region of a boundary.

    Parameters
    ----------
    code : str or None
        Two-digit region code, or None outside regions 01–18.
    name : str or None
        The region's name in the bundled layer.
    region : str or None
        The ``Huc2Region`` member name (``"LowerMississippi"``), as ``arf_table`` reads it.
    share : float or None
        Fraction of the boundary's area in the region, in [0, 1]; None for a user's
        choice, where no area was measured.
    warnings : tuple of str
        Findings for the caller.
    """

    code: str | None
    name: str | None
    region: str | None
    share: float | None
    warnings: tuple[str, ...]


@lru_cache(maxsize=1)
def _regions() -> tuple[tuple[str, str, Any], ...]:
    """Load the bundled regions once, projected to EPSG:5070.

    Returns
    -------
    tuple of (str, str, shapely geometry)
        Each feature's region code, name and EPSG:5070 geometry, in the asset's code order.
    """
    from pyproj import Transformer
    from shapely import transform
    from shapely.geometry import shape

    document = json.loads((files("stochastics.frequency") / "data" / "wbd_huc2_conus.geojson").read_text(encoding="utf-8"))
    project = Transformer.from_crs("EPSG:4326", "EPSG:5070", always_xy=True)
    regions = []
    for feature in document["features"]:
        geometry = transform(shape(feature["geometry"]),
                             lambda xy: np.column_stack(project.transform(xy[:, 0], xy[:, 1])))
        regions.append((feature["properties"]["huc2"], feature["properties"]["name"], geometry))
    return tuple(regions)


def detect_huc2(boundary: Path | str | Sequence[tuple[np.ndarray, np.ndarray]]) -> Huc2Detection:
    """Detect the HUC-2 region holding the largest share of a boundary's area.

    Parameters
    ----------
    boundary : path or sequence of (x, y) arrays
        A CRS84 GeoJSON boundary (first feature), or rings in longitude/latitude degrees
        oriented as ``read_crs84_rings`` orients them.

    Returns
    -------
    Huc2Detection
        The region with the largest share, or none outside regions 01–18.

    Examples
    --------
    >>> detect_huc2("watershed-boundary.geojson").code  # doctest: +SKIP
    '08'
    """
    rings = read_crs84_rings(boundary) if isinstance(boundary, (str, Path)) else list(boundary)
    polygon = equal_area_polygon(rings)
    total = polygon.area
    best: tuple[str | None, str | None, float] = (None, None, 0.0)
    covered = 0.0
    for code, name, region in _regions():
        share = polygon.intersection(region).area / total if total > 0 else 0.0
        covered += share
        if share > best[2]:
            best = (code, name, share)
    if best[0] is None:
        return Huc2Detection(None, None, None, 0.0, (_OUTSIDE,))
    warnings = () if best[2] > _STRADDLE_SHARE else (_share_warning(best[0], best[2], covered),)
    return Huc2Detection(best[0], best[1], HUC2_REGIONS[best[0]], best[2], warnings)


def _share_warning(code: str, share: float, covered: float) -> str:
    """Word the warning for a dominant region at or below the straddle share.

    The rest of the area lies either in other regions (a straddle) or outside every
    region (a coastline or the national border, where the simplified layer stops); the
    larger of the two names the warning, and both shares are stated.

    Parameters
    ----------
    code : str
        The dominant region's code.
    share : float
        The dominant region's share of the boundary area.
    covered : float
        The share inside any region (the regions do not overlap).

    Returns
    -------
    str
        The warning.
    """
    others = max(covered - share, 0.0)
    outside = max(1.0 - covered, 0.0)
    if others >= outside:
        lead = "The boundary straddles HUC-2 regions"
    else:
        lead = "Part of the boundary lies outside HUC-2 regions 01–18 (a coastline or the national border)"
    text = f"{lead}; {code} holds {share:.1%} of its area and is used"
    if others >= 0.0005:
        text += f"; other regions hold {others:.1%}"
    if outside >= 0.0005:
        text += f"; {outside:.1%} lies outside every region"
    return text + "."


def region_for_code(code: str) -> Huc2Detection:
    """Name the HUC-2 region a user chose in place of the detected one.

    Parameters
    ----------
    code : str
        A two-digit region code, ``"01"`` to ``"18"``.

    Returns
    -------
    Huc2Detection
        The region, with share None (no area was measured) and no warnings.

    Raises
    ------
    ValueError
        When the code is not one of the 18 conterminous region codes.

    Examples
    --------
    >>> region_for_code("08").region  # doctest: +SKIP
    'LowerMississippi'
    """
    if code not in HUC2_REGIONS:
        raise ValueError(f"HUC-2 code {code!r} is not one of {', '.join(sorted(HUC2_REGIONS))}")
    name = next(region_name for region_code, region_name, _ in _regions() if region_code == code)
    return Huc2Detection(code, name, HUC2_REGIONS[code], None, ())
