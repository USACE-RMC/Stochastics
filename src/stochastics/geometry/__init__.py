"""Projection-agnostic planar geometry for storm transposition.

Implementations of ``Spatial`` kernels: a regular grid with a lower-left origin and
row-major flat cell indices (``Grid``), implicitly-closed rings and multipart polygons with
holes (``Ring``, ``Polygon``), sparse cell-weight masks (``CellWeightMask``), the exact
per-cell Sutherland-Hodgman rasterizer (``rasterize``), the valid-placement set of a
watershed inside a transposition domain under the per-cell cover rule
(``valid_placements``, ``ValidPlacementRegion``), the circular-lens closed form
(``circle_intersection_area``), and the grid-index kernels of the forcing data plane
(``index_rings``, ``fractional_kernel``, ``FractionalKernel``). Every kernel is reproducible bit for bit
on every platform, except the
rasterizer's weights on non-dyadic grids (cell-local areas; see ``rasterize``). Terrain elevation on
the catalog grid and the temperature lapse-rate options (``ElevationGrid``, ``LapseRate``) are
verified against analytic values.
"""

from stochastics.geometry.elevation import (
    ElevationGrid,
    LapseRate,
    elevation_from_array,
    elevation_from_raster,
    estimate_monthly_lapse_rates,
)
from stochastics.geometry.grid import Grid
from stochastics.geometry.index_grid import (
    COVER_TOLERANCE,
    INDEX_GRID_CRS,
    UNIT_WEIGHT_GUARD,
    FractionalKernel,
    fractional_kernel,
    index_rings,
)
from stochastics.geometry.lens import circle_intersection_area
from stochastics.geometry.mask import CellWeightMask
from stochastics.geometry.placements import ValidPlacementRegion, valid_placements, watershed_anchor
from stochastics.geometry.polygon import Polygon, Ring
from stochastics.geometry.rasterize import rasterize

__all__ = [
    "COVER_TOLERANCE",
    "INDEX_GRID_CRS",
    "UNIT_WEIGHT_GUARD",
    "CellWeightMask",
    "ElevationGrid",
    "FractionalKernel",
    "Grid",
    "LapseRate",
    "Polygon",
    "Ring",
    "ValidPlacementRegion",
    "circle_intersection_area",
    "elevation_from_array",
    "elevation_from_raster",
    "estimate_monthly_lapse_rates",
    "fractional_kernel",
    "index_rings",
    "rasterize",
    "valid_placements",
    "watershed_anchor",
]
