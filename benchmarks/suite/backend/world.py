"""Synthetic catalogs at the Duwamish and Trinity sizes for the backend comparison.

Each world is one catalog blob plus a JSON of the watershed and domain masks and the observation-year
records, so every run of the backend comparison reads identical inputs.

- ``duwamish``: 1,378 storms, an 11 x 11 watershed (121 cells) and a 57 x 60 placement rectangle
  (3,420 placements, 4,712,760 pairs; the real build has 119 cells and 3,441 placements).
- ``trinity``: 1,378 storms, a 56 x 56 watershed (3,136 cells) and a 62 x 100 placement rectangle
  (6,200 placements, 8,543,600 pairs; the real build has 3,160 cells and 6,190 placements).

Both span 46 complete years (1979-2024), 24 hourly steps a storm (the real catalogs hold 72; the time
collapse is the only stage that scales with the step count). Depths are multiples of 0.1 mm: a Gaussian
storm cell of random centre, width and heavy-tailed peak over gamma noise, with dry cells.

Usage::

    python benchmarks/suite/backend/world.py duwamish <out-dir>
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np

SIZES = {"duwamish": dict(basin=11, rows_extra=57, cols_extra=60),
         "trinity": dict(basin=56, rows_extra=62, cols_extra=100)}
STORMS = 1378
YEARS = list(range(1979, 2025))
STEPS = 24


def build(name: str, out: Path, seed: int = 20261111) -> None:
    """Write ``<name>.catalog`` and ``<name>.json`` into ``out``."""
    from stochastics.catalog.blob import BlobProvenance, write_catalog_blob
    from stochastics.catalog.catalog import StormCatalog
    from stochastics.catalog.storm import CatalogStorm
    from stochastics.geometry import Grid

    size = SIZES[name]
    k = size["basin"]
    dom_rows, dom_cols = k + size["rows_extra"] - 1, k + size["cols_extra"] - 1
    margin = 2
    rows, cols = dom_rows + 2 * margin, dom_cols + 2 * margin
    grid = Grid(0.0, 0.0, 4000.0, 4000.0, rows=rows, columns=cols, crs="EPSG:5070")
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:dom_rows, 0:dom_cols]
    per_year = np.bincount(rng.integers(0, len(YEARS), size=STORMS), minlength=len(YEARS))
    dates = []
    for y, count in zip(YEARS, per_year, strict=True):
        days = np.sort(rng.choice(np.arange(0, 360, 2), size=count, replace=False))
        dates += [datetime(y, 1, 1) + timedelta(days=int(d), hours=int(rng.integers(0, 24))) for d in days]
    storms = []
    for date in dates:
        peak = 5.0 * (1.0 - rng.random()) ** -0.25
        cy, cx = rng.uniform(0, dom_rows), rng.uniform(0, dom_cols)
        width = rng.uniform(4, 25)
        cell = np.exp(-((yy - cy) ** 2 + (xx - cx) ** 2) / (2 * width * width))
        shape = rng.dirichlet(np.full(STEPS, 0.6))
        noise = rng.gamma(2.0, 0.5, size=(STEPS, dom_rows, dom_cols))
        block = peak * shape[:, None, None] * cell[None] * noise
        block[block < 0.05] = 0.0
        block = (np.round(block * 10.0) / 10.0).astype(np.float32)
        basin = block[:, margin:margin + k, margin:margin + k].sum(axis=0).mean()
        storms.append(CatalogStorm(block, margin, margin, 1.0, date, margin, margin, float(basin), float(len(YEARS))))
    catalog = StormCatalog(grid, storms, float(len(YEARS)), 1.0, 1.0)
    out.mkdir(parents=True, exist_ok=True)
    write_catalog_blob(catalog, out / f"{name}.catalog", provenance=BlobProvenance(selection="backend benchmark"))
    basin_cells = [(margin + r) * cols + (margin + c) for r in range(k) for c in range(k)]
    domain_cells = [(margin + r) * cols + (margin + c) for r in range(dom_rows) for c in range(dom_cols)]
    threshold = float(min(s.source_basin_average_depth for s in storms))
    records = [dict(year=y, coverage="complete", source_identity="benchmark", spatial_support_fingerprint="mask",
                    validity_evidence="synthetic", selection_threshold=threshold) for y in YEARS]
    (out / f"{name}.json").write_text(json.dumps(dict(
        name=name, rows=rows, columns=cols, basin=basin_cells, domain=domain_cells,
        basin_area=float(len(basin_cells)), domain_area=float(len(domain_cells)), records=records)))


def main() -> None:
    """Parse the arguments and build one world."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("name", choices=sorted(SIZES))
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    build(args.name, args.out)


if __name__ == "__main__":
    main()
