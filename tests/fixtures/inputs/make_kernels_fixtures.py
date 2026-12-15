"""Write ``kernels.json``: the watershed, domain and sub-basin masks the kernel tests bind.

One case per committed catalog blob (``catalogs/*.stormcat``), on that catalog's grid:

- ``interop-two-storm`` (3 by 4 cells of 4 by 4): a two-cell watershed with weights 1 and 0.5,
  one sub-basin per cell, the whole grid as the domain.
- ``synthetic-six-storm`` (5 by 6 cells of 2 by 3, with a climatology adjustment grid): a
  two-cell watershed with weights 0.25 and 1, one sub-basin per cell, and a domain whose top row
  carries weight 0.6 so placements there fail the coverage test.
- ``synthetic-forty-storm`` (30 by 40 cells of 4 km): a pentagon watershed and an irregular
  domain, both rasterized here with ``stochastics.geometry.rasterize``, and two sub-basins splitting the
  watershed cells by column (west column, east columns).

Masks are written as explicit cell indices, weights and total areas, so the kernel tests never depend on
rasterization; the polygons of the forty-storm case are recorded beside them for provenance. Floats are
written as shortest round-trip decimals. Each case also names the critical durations of its depth tables
(``null`` is the whole-block depth) and the multiplier of the scaled enumeration.

Run from the repository root::

    python tests/fixtures/inputs/make_kernels_fixtures.py
"""

from __future__ import annotations

import json
from pathlib import Path

from stochastics.geometry import Grid, Polygon, rasterize

HERE = Path(__file__).resolve().parent


def grid(origin_x: float, origin_y: float, cell_width: float, cell_height: float, rows: int, columns: int,
         crs: str) -> dict:
    """Return a grid definition in constructor order (the catalog fixtures' grids)."""
    return {"origin_x": origin_x, "origin_y": origin_y, "cell_width": cell_width, "cell_height": cell_height,
            "rows": rows, "columns": columns, "crs": crs}


def explicit(cells: list[int], weights: list[float], cell_area: float) -> dict:
    """Return an explicit mask whose total area is the weighted cell area."""
    return {"cell_indices": cells, "weights": weights, "total_area": sum(weights) * cell_area}


def rasterized(rings: list[list[list[float]]], grid_definition: dict) -> dict:
    """Return the mask of a polygon rasterized on a grid, with the polygon for provenance."""
    mask = rasterize(Polygon.from_coordinates(rings), Grid.from_dict(grid_definition))
    return {"cell_indices": [int(c) for c in mask.cell_indices], "weights": [float(w) for w in mask.weights],
            "total_area": float(mask.total_area), "polygon": rings}


def split_by_column(mask: dict, columns: int, west_columns: set[int]) -> list[dict]:
    """Split a mask's cells into a west and an east sub-basin by grid column."""
    parts = []
    for name, keep in (("west", lambda c: c in west_columns), ("east", lambda c: c not in west_columns)):
        cells = [c for c in mask["cell_indices"] if keep(c % columns)]
        weights = [w for c, w in zip(mask["cell_indices"], mask["weights"], strict=True) if keep(c % columns)]
        parts.append({"name": name, "cell_indices": cells, "weights": weights})
    return parts


def build() -> dict:
    """Assemble the three kernel cases."""
    interop_grid = grid(10.0, 20.0, 4.0, 4.0, 3, 4, "EPSG:5070")
    interop_watershed = explicit([5, 6], [1.0, 0.5], 16.0)
    interop = {
        "name": "interop-two-storm",
        "catalog": "interop-two-storm",
        "grid": interop_grid,
        "watershed": interop_watershed,
        "domain": explicit(list(range(12)), [1.0] * 12, 16.0),
        "sub_basins": [{"name": "left", "cell_indices": [5], "weights": [1.0]},
                       {"name": "right", "cell_indices": [6], "weights": [0.5]}],
        "critical_durations": [None, 0.5, 1.0],
        "multiplier": 1.25,
    }

    six_grid = grid(-500.0, 250.0, 2.0, 3.0, 5, 6, "TEST")
    six = {
        "name": "synthetic-six-storm",
        "catalog": "synthetic-six-storm",
        "grid": six_grid,
        "watershed": explicit([14, 15], [0.25, 1.0], 6.0),
        "domain": explicit(list(range(30)), [1.0] * 24 + [0.6] * 6, 6.0),
        "sub_basins": [{"name": "left", "cell_indices": [14], "weights": [0.25]},
                       {"name": "right", "cell_indices": [15], "weights": [1.0]}],
        "critical_durations": [None, 0.5, 1.0],
        "multiplier": 1.25,
    }

    forty_grid = grid(-1.0e6, 2.5e6, 4000.0, 4000.0, 30, 40, "EPSG:5070")
    pentagon = [[[-927300.0, 2552600.0], [-916900.0, 2553400.0], [-917500.0, 2561900.0],
                 [-922100.0, 2563500.0], [-926800.0, 2559800.0]]]
    domain = [[[-996500.0, 2503300.0], [-845200.0, 2506900.0], [-842600.0, 2611800.0],
               [-905000.0, 2617300.0], [-991300.0, 2608600.0]]]
    forty_watershed = rasterized(pentagon, forty_grid)
    forty = {
        "name": "synthetic-forty-storm",
        "catalog": "synthetic-forty-storm",
        "grid": forty_grid,
        "watershed": forty_watershed,
        "domain": rasterized(domain, forty_grid),
        "sub_basins": split_by_column(forty_watershed, 40, {18}),
        "critical_durations": [None, 1.5, 6.0],
        "multiplier": 1.25,
    }
    return {"contract": "stochastics.tests.kernels-fixtures", "version": 1, "cases": [interop, six, forty]}


def main() -> None:
    """Write ``kernels.json`` beside this script."""
    text = json.dumps(build(), indent=1) + "\n"
    (HERE / "kernels.json").write_text(text, encoding="utf-8", newline="\n")
    print(f"wrote kernels.json ({len(text)} bytes)")


if __name__ == "__main__":
    main()
