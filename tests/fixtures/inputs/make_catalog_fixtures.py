"""Write the catalog blob fixtures the catalog, kernel and transposition tests read.

The three ``.stormcat`` files under ``catalogs/`` are committed. This generator builds the catalogs with
``stochastics.catalog``, writes them with ``write_catalog_blob``, and reproduces the committed files byte for byte.
Never change the committed blobs' catalog content: tests pin their fingerprints. The provenance text lies outside
every fingerprint.

Three catalogs:

- ``interop-two-storm``: a two-storm fixture (pinned fingerprint
  ``74b611c39e4217f36e2d419b891bf8743d69c8df9bc93bb654b14749f40a08ed``).
- ``synthetic-six-storm``: six storms with tied source depths, mixed footprints, a climatology
  adjustment grid, and a user-specified arrival rate.
- ``synthetic-forty-storm``: forty storms on a 30 by 40 grid with holes (zero cells),
  tied depths, unequal exposure, and footprints touching every edge.

Run from the Stochastics repository root to write the blobs and their listing to a directory
of your choice, or to check the committed ones without writing anything::

    python tests/fixtures/inputs/make_catalog_fixtures.py --out <directory>
    python tests/fixtures/inputs/make_catalog_fixtures.py --check
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np

from stochastics.catalog.blob import BlobProvenance, write_catalog_blob
from stochastics.catalog.catalog import make_catalog, make_grid, make_storm

HERE = Path(__file__).resolve().parent
OUT = HERE / "catalogs"
INTEROP_FINGERPRINT = "74b611c39e4217f36e2d419b891bf8743d69c8df9bc93bb654b14749f40a08ed"
GENERATOR_VERSION = "0.1.0a1"
"""The ``provenance.generator_version`` the committed blobs record; pinned so the bytes never follow the package."""
BUILDERS = ("interop-two-storm", "synthetic-six-storm", "synthetic-forty-storm")


def interop_two_storm():
    """The two-storm fixture catalog (the catalog blob tests' pinned fixture)."""
    grid = make_grid(10.0, 20.0, 4.0, 4.0, rows=3, columns=4, crs_token="EPSG:5070")
    block_one = (0.25 * np.arange(12, dtype=np.float32)).reshape((2, 2, 3))
    storm_one = make_storm(block_one, footprint_row=0, footprint_column=1, step_hours=1.0,
                           storm_date=datetime(2015, 12, 7), source_row=2, source_column=3,
                           source_basin_average_depth=15.91, exposure_years=45.915)
    block_two = np.array([[[1.5, 2.5]]], dtype=np.float32)
    storm_two = make_storm(block_two, footprint_row=1, footprint_column=0, step_hours=1.0,
                           storm_date=datetime(2016, 1, 2), source_row=0, source_column=0,
                           source_basin_average_depth=3.5, exposure_years=45.915)
    return make_catalog(grid, [storm_one, storm_two], record_years=45.915, duration_hours=72.0,
                        time_separation_hours=24.0), [1, 2]


def synthetic_six_storm():
    """Six storms with tied source depths, mixed footprints, and both dense grids (seeded)."""
    rng = np.random.default_rng(20260913)
    grid = make_grid(-500.0, 250.0, 2.0, 3.0, rows=5, columns=6, crs_token="TEST")
    storms = []
    for index, depth in enumerate([3.0, 9.0, 5.0, 9.0, 5.0, 1.0]):
        steps, rows, columns = 1 + index % 3, 1 + index % 4, 2 + index % 3
        block = rng.gamma(0.4, 0.3, size=(steps, rows, columns)).astype(np.float32)
        block[block < 0.05] = 0.0
        storms.append(make_storm(block, footprint_row=index % 2, footprint_column=index % 4, step_hours=1.0,
                                 storm_date=datetime(1990 + index, 1 + index, 3, index), source_row=index,
                                 source_column=-index, source_basin_average_depth=depth,
                                 exposure_years=30.0 + index))
    # A nonuniform nominal-occurrence grid is refused by the native blob reader (the current
    # samplers do not support it), so only the climatology adjustment grid is carried.
    catalog = make_catalog(grid, storms, record_years=30.5, duration_hours=48.0, time_separation_hours=12.0,
                           climatology_adjustment=rng.uniform(0.9, 1.1, size=30), arrival_rate=7.25,
                           arrival_rate_source="user_specified")
    return catalog, list(range(1, 7))


def synthetic_forty_storm():
    """Forty storms on a 30 by 40 grid: holes, tied depths, unequal exposure, edge footprints (seeded)."""
    rng = np.random.default_rng(20261013)
    rows, columns = 30, 40
    grid = make_grid(-1.0e6, 2.5e6, 4000.0, 4000.0, rows=rows, columns=columns, crs_token="EPSG:5070")
    depths = np.round(rng.gamma(2.0, 40.0, size=40), 1)
    depths[7] = depths[3]
    depths[19] = depths[3]
    depths[31] = depths[12]
    specs = []
    start = datetime(1979, 2, 1)
    for index in range(40):
        steps = int(rng.integers(6, 25))
        footprint_rows = int(rng.integers(3, 12))
        footprint_columns = int(rng.integers(3, 14))
        if index % 10 == 0:
            footprint_row, footprint_column = 0, 0
        elif index % 10 == 5:
            footprint_row, footprint_column = rows - footprint_rows, columns - footprint_columns
        else:
            footprint_row = int(rng.integers(0, rows - footprint_rows + 1))
            footprint_column = int(rng.integers(0, columns - footprint_columns + 1))
        block = rng.gamma(0.6, 4.0, size=(steps, footprint_rows, footprint_columns)).astype(np.float32)
        holes = rng.random((footprint_rows, footprint_columns)) < 0.15
        block[:, holes] = 0.0
        storm_date = start + timedelta(days=int(rng.integers(0, 365 * 45)), hours=int(rng.integers(0, 24)))
        specs.append({"block": block, "footprint_row": footprint_row, "footprint_column": footprint_column,
                      "storm_date": storm_date, "source_row": int(rng.integers(0, rows)),
                      "source_column": int(rng.integers(0, columns)), "depth": float(depths[index]),
                      "exposure_years": float(np.round(rng.uniform(20.0, 46.0), 3))})
    # Source ranks follow depth (rank 1 = deepest, ties by generation order); the blob writer
    # requires catalog order: ascending storm date, then ascending source rank.
    by_depth = sorted(range(40), key=lambda i: (-specs[i]["depth"], i))
    ranks = {i: rank + 1 for rank, i in enumerate(by_depth)}
    order = sorted(range(40), key=lambda i: (specs[i]["storm_date"], ranks[i]))
    storms = [make_storm(specs[i]["block"], footprint_row=specs[i]["footprint_row"],
                         footprint_column=specs[i]["footprint_column"], step_hours=1.0,
                         storm_date=specs[i]["storm_date"], source_row=specs[i]["source_row"],
                         source_column=specs[i]["source_column"], source_basin_average_depth=specs[i]["depth"],
                         exposure_years=specs[i]["exposure_years"]) for i in order]
    catalog = make_catalog(grid, storms, record_years=45.9, duration_hours=72.0, time_separation_hours=24.0)
    return catalog, [ranks[i] for i in order]


def write_fixtures(out: Path) -> list[dict]:
    """Write the three blobs and ``catalogs.json`` into ``out`` and return the listing."""
    out.mkdir(parents=True, exist_ok=True)
    builders = {"interop-two-storm": interop_two_storm, "synthetic-six-storm": synthetic_six_storm,
                "synthetic-forty-storm": synthetic_forty_storm}
    listing = []
    for name in BUILDERS:
        catalog, ranks = builders[name]()
        path = out / f"{name}.stormcat"
        provenance = BlobProvenance(selection=f"stochastics golden fixture {name}", generator_version=GENERATOR_VERSION)
        header = write_catalog_blob(catalog, path, provenance=provenance, source_ranks=ranks)
        fingerprint = header.content_fingerprint
        if name == "interop-two-storm" and fingerprint != INTEROP_FINGERPRINT:
            raise SystemExit(f"interop fixture fingerprint drifted: {fingerprint}")
        listing.append({"name": name, "file": path.name, "content_fingerprint": fingerprint,
                        "storms": len(ranks), "bytes": path.stat().st_size})
    (out / "catalogs.json").write_text(json.dumps({"contract": "stochastics.tests.catalog-fixtures", "version": 1,
                                                   "catalogs": listing}, indent=1) + "\n", encoding="utf-8",
                                       newline="\n")
    return listing


def main() -> int:
    """Write the fixtures to ``--out``, or check that they reproduce the committed files (``--check``)."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--out", type=Path, help="directory to write the blobs and catalogs.json into")
    group.add_argument("--check", action="store_true", help="compare a fresh build with the committed files")
    args = parser.parse_args()
    if args.out is not None:
        if args.out.resolve() == OUT.resolve():
            parser.error("never rewrite the committed fixtures; write elsewhere and compare")
        for row in write_fixtures(args.out):
            print(f"wrote {row['file']}: {row['content_fingerprint']} ({row['bytes']} bytes)")
        return 0
    with tempfile.TemporaryDirectory() as scratch:
        fresh = Path(scratch)
        write_fixtures(fresh)
        differing = [name for name in [f"{n}.stormcat" for n in BUILDERS] + ["catalogs.json"]
                     if (fresh / name).read_bytes() != (OUT / name).read_bytes()]
    if differing:
        print(f"differs from the committed fixtures: {differing}")
        return 1
    print("the committed catalog fixtures reproduce byte for byte")
    return 0


if __name__ == "__main__":
    sys.exit(main())
