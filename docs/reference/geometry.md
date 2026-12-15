# Geometry

`stochastics.geometry` holds the projection-agnostic planar geometry of storm transposition:
a regular grid with a lower-left origin and row-major flat cell indices, implicitly-closed
rings and multipart polygons with holes, sparse cell-weight masks, the exact per-cell
Sutherland-Hodgman rasterizer, the valid-placement set of a watershed inside a transposition
domain under the per-cell cover rule, the circular-lens closed form, and the grid-index
kernels of the forcing data plane.

The grid, rings, polygons, masks, rasterizer, placement search and lens follow a fixed clip order,
intersection formulas and accumulation orders, so rasterized masks, valid placements and lens areas are bit for
bit the same on every platform; the placement search evaluates its comparison over numpy slice windows. The
grid-index kernels (`index_rings`, `fractional_kernel`) build on those primitives and are pinned by their tests. Reduction orders are listed in
[Determinism](../determinism.md).

Conventions:

- The grid origin is the lower-left corner of cell (0, 0); row 0 is the bottom row.
- Rings are implicitly closed: never repeat the first vertex at the end. Outer rings wind
  counter-clockwise, holes clockwise. Polygon validation and `rasterize` refuse a polygon whose
  net area is negative (a clockwise outer ring), which would otherwise rasterize empty.
- `rasterize` clips in coordinates local to each cell, so an interior cell weighs exactly 1, as do
  the Atlas 14 areal sampling cells built on it; the grid-index kernel and the archive basin geometry
  keep grid-coordinate arithmetic (see [Determinism](../determinism.md)).
- Coordinates are planar, in the units of the grid's CRS token; nothing is ever transformed.
- A mask's `total_area` is the polygon's area on the grid; a placement is encoded as the flat
  index of the shifted anchor cell (the watershed's first covered cell in row-major order).

## Grid

::: stochastics.geometry.grid

## Rings and polygons

::: stochastics.geometry.polygon

## Masks

::: stochastics.geometry.mask

## Rasterizer

::: stochastics.geometry.rasterize

## Valid placements

::: stochastics.geometry.placements

## Circular lens

The area calculation uses dimensionless chord geometry and `atan2`, with a ten-term
small-angle segment expansion below a quarter radian. Rescaling only at the end avoids
squared-radius overflow and retains representable subnormal results. A mathematically
overflowing area returns positive infinity. The branch decisions interpret the exact
binary64 input values: a rounded sum of radii can still leave a tiny positive overlap.

`tests/geometry/lens_oracle.json` freezes 48 high-precision cases generated with mpmath
1.3.0. The closed form and independent vertical-slice quadrature agree before conversion
to binary64; both radius orders are tested at relative 2e-12 or four minimum subnormal
units absolute tolerance. The existing analytic gate remains 1e-10. Regenerate with
`verification/python/generate_lens_range.py` and the pinned verification requirements.
Planar numerical correctness does not establish geographic projection accuracy or
hydrologic applicability.

::: stochastics.geometry.lens

## Grid-index kernels

::: stochastics.geometry.index_grid
