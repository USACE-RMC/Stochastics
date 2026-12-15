"""Write ``geometry.json``: the polygon and grid cases the geometry tests rasterize.

The cases are the rotated triangle with irrational vertices, the holed square, the multipart polygon, the
1000-gon, the diamond, the rectangle-in-rectangle placements and the partial boundary column, plus a
circular-lens sweep. Vertices are written as shortest round-trip decimals, which ``float`` reads back to the
identical binary64 value.

Run from the repository root::

    python tests/fixtures/inputs/make_geometry_fixtures.py
"""

from __future__ import annotations

import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent


def ring(xs: list[float], ys: list[float]) -> list[list[float]]:
    """Return a ring as a list of [x, y] vertex pairs."""
    return [[float(x), float(y)] for x, y in zip(xs, ys, strict=True)]


def grid(origin_x: float, origin_y: float, cell_width: float, cell_height: float, rows: int, columns: int, crs: str) -> dict:
    """Return a grid definition in constructor order."""
    return {
        "origin_x": origin_x,
        "origin_y": origin_y,
        "cell_width": cell_width,
        "cell_height": cell_height,
        "rows": rows,
        "columns": columns,
        "crs": crs,
    }


def build() -> dict:
    """Assemble every fixture case."""
    triangle = ring([-1.0 + math.sqrt(2.0), 8.0, 2.0], [3.0, 4.0 + 1.0 / 3.0, 3.0 + math.pi])
    outer = ring([-2.0, 6.0, 6.0, -2.0], [4.0, 4.0, 12.0, 12.0])
    hole = ring([2.0, 0.5, 2.0, 3.5], [6.5, 8.0, 9.5, 8.0])
    rectangle = ring([-3.0, -2.5, -2.5, -3.0], [10.0, 10.0, 16.0, 16.0])

    sides, radius, cx, cy = 1000, 7.0, 0.137, -0.259
    thousand = ring(
        [cx + radius * math.cos(2.0 * math.pi * i / sides) for i in range(sides)],
        [cy + radius * math.sin(2.0 * math.pi * i / sides) for i in range(sides)],
    )

    cases = [
        {
            "name": "offset-grid",
            "grid": grid(-3.7, 2.9, 0.23, 0.17, 90, 80, "V"),
            "polygons": {"triangle": [triangle], "holed": [outer, hole], "multipart": [triangle, rectangle]},
        },
        {
            "name": "thousand-gon",
            "grid": grid(-8.0, -8.0, 0.16, 0.16, 100, 100, "V"),
            "polygons": {"polygon": [thousand]},
        },
        {
            "name": "diamond",
            "grid": grid(0.0, 0.0, 1.0, 1.0, 4, 4, "V"),
            "polygons": {"diamond": [ring([2.0, 4.0, 2.0, 0.0], [0.0, 2.0, 4.0, 2.0])]},
        },
        {
            "name": "placements-rectangle",
            "grid": grid(0.0, 0.0, 1.0, 1.0, 5, 5, "V"),
            "polygons": {
                "domain": [ring([0.0, 4.0, 4.0, 0.0], [0.0, 0.0, 4.0, 4.0])],
                "watershed": [ring([0.5, 1.5, 1.5, 0.5], [0.5, 0.5, 1.5, 1.5])],
            },
            "placements": [["watershed", "domain"]],
        },
        {
            "name": "placements-partial-column",
            "grid": grid(0.0, 0.0, 1.0, 1.0, 1, 4, "V"),
            "polygons": {
                "domain": [ring([0.0, 3.5, 3.5, 0.0], [0.0, 0.0, 1.0, 1.0])],
                "full": [ring([0.0, 1.0, 1.0, 0.0], [0.0, 0.0, 1.0, 1.0])],
                "half": [ring([0.25, 0.75, 0.75, 0.25], [0.0, 0.0, 1.0, 1.0])],
            },
            "placements": [["full", "domain"], ["half", "domain"]],
        },
    ]

    lens = []
    for radius_a, radius_b in ((1.0, 1.0), (2.0, 0.5), (3.25, 1.75)):
        lower, upper = abs(radius_a - radius_b), radius_a + radius_b
        for fraction in (0.0, 0.5, 1.0, 1.25, 1.5, 1.75, 2.0, 2.5, 3.0):
            distance = lower + fraction * (upper - lower) / 2.0
            lens.append([radius_a, radius_b, distance])
        lens.append([radius_a, radius_b, upper + 1.0])

    return {"contract": "stochastics.tests.geometry-fixtures", "version": 1, "cases": cases, "lens": lens}


def main() -> None:
    """Write the fixture file beside this script."""
    payload = build()
    path = HERE / "geometry.json"
    path.write_text(json.dumps(payload, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(f"wrote {path} ({len(payload['cases'])} cases, {len(payload['lens'])} lens triples)")


if __name__ == "__main__":
    main()
