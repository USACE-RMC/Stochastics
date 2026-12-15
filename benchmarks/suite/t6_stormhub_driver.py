"""Time stormhub's storm search and ranking on a local AORC-shaped store (runs inside the stormhub image).

``t6_stormhub_search.py stormhub`` runs this script in the stormhub reference image
(``tests/exports/fixtures/stac/README.md``: stormhub 0.5.0 at ``6819c65`` with storm-cloud-plugin
``d754419``'s pinned dependencies). It writes ``inputs.npz`` as a Zarr store with the AORC v1.1
encoding, chunk shape (144, 128, 256) and zstd level 9 compression, replaces the two stormhub
functions that read the bucket as ``tests/exports/fixtures/stac/stormhub_reference.py`` replaces
them (``open_aorc_zarr`` opens the local store; ``valid_spaces_item`` runs its own body on the
store's first 72 hours), and then times, unchanged, ``new_catalog``, ``collect_event_stats`` over
the daily starts and ``StormAnalyzer.rank_and_save``. It copies the two tables to ``--output`` and
prints one JSON line with the stage times and the environment.
"""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import platform
import shutil
import sys
import tempfile
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import rioxarray  # noqa: F401 - registers the rio accessor
import xarray as xr
from numcodecs import Zstd
from shapely.geometry import shape

import stormhub.met.aorc.aorc as aorc
import stormhub.met.storm_catalog as storm_catalog
from stormhub.met.analysis import StormAnalyzer
from stormhub.met.consts import AORC_PRECIP_VARIABLE, AORC_X_VAR, AORC_Y_VAR
from stormhub.met.transpose import Transpose
from stormhub.utils import generate_date_range

SCALE = 0.10000000149011612
FILL = -32767
PACKAGES = ("numpy", "scipy", "pandas", "xarray", "rioxarray", "rasterio", "shapely", "zarr", "dask", "numcodecs")


def _version(name: str) -> str | None:
    """Return the installed version of a distribution, or None."""
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def main() -> None:
    """Write the store, run the search and the ranking, and print the timings."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--inputs", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--first-start", required=True)
    parser.add_argument("--last-start", required=True)
    parser.add_argument("--duration", type=int, required=True)
    parser.add_argument("--every", type=int, required=True)
    parser.add_argument("--threshold", type=float, required=True)
    args = parser.parse_args()

    stages: dict[str, float] = {}
    work = Path(tempfile.mkdtemp())
    start = time.perf_counter()
    inputs = np.load(args.inputs / "inputs.npz")
    coords = {"time": inputs["time"], "latitude": inputs["latitude"], "longitude": inputs["longitude"]}
    variable = xr.Variable(("time", "latitude", "longitude"), inputs["precipitation_counts"],
                           attrs={"scale_factor": SCALE, "missing_value": FILL, "units": "kg/m^2"},
                           encoding={"_FillValue": FILL, "dtype": np.dtype("int16"), "chunks": (144, 128, 256),
                                     "compressor": Zstd(level=9)})
    store = work / "aorc.zarr"
    xr.Dataset({"APCP_surface": variable}, coords=coords).to_zarr(store, consolidated=True, mode="w")
    del inputs, variable
    stages["store_write"] = time.perf_counter() - start

    def open_store(paths):
        """Open the local store as stormhub opens the bucket."""
        return xr.open_mfdataset([str(store)], engine="zarr", chunks="auto", consolidated=True).rio.write_crs(
            "EPSG:4326")

    def valid_spaces_item(watershed, transposition_region, storm_duration=72):
        """Run stormhub's valid-space construction on the store's first hours."""
        dataset = open_store(())
        bounds = shape(transposition_region.geometry).bounds
        start_time = dataset.time.values[0]
        subset = dataset.sel(time=slice(start_time, start_time + np.timedelta64(storm_duration, "h")),
                             longitude=slice(bounds[0], bounds[2]), latitude=slice(bounds[1], bounds[3]))
        clipped = subset.rio.clip([shape(transposition_region.geometry)], drop=True, all_touched=True)
        transpose = Transpose(clipped[AORC_PRECIP_VARIABLE].sum(dim="time", skipna=True, min_count=1),
                              shape(watershed.geometry), AORC_X_VAR, AORC_Y_VAR)
        return transpose.valid_spaces_polygon

    aorc.open_aorc_zarr = open_store
    storm_catalog.valid_spaces_item = valid_spaces_item

    config = {"watershed": {"id": "t6-watershed", "geometry_file": str(args.inputs / "watershed.geojson"),
                            "description": "T6 watershed"},
              "transposition_region": {"id": "t6-transposition",
                                       "geometry_file": str(args.inputs / "transposition.geojson"),
                                       "description": "T6 transposition domain"}}
    config_path = work / "config.json"
    config_path.write_text(json.dumps(config), encoding="utf-8")

    start = time.perf_counter()
    catalog = storm_catalog.new_catalog("t6-catalog", str(config_path), local_directory=str(work / "catalog"),
                                        catalog_description="T6 benchmark catalog")
    stages["catalog"] = time.perf_counter() - start

    first = datetime.strptime(args.first_start, "%Y-%m-%dT%H")
    last = datetime.strptime(args.last_start, "%Y-%m-%dT%H")
    dates = generate_date_range(first.strftime("%Y-%m-%d"), last.strftime("%Y-%m-%d"), every_n_hours=args.every)
    collection_id = catalog.spm.storm_collection_id(args.duration)
    start = time.perf_counter()
    storm_catalog.collect_event_stats(dates, catalog, collection_id, args.duration, num_workers=args.workers,
                                      use_threads=True)
    stages["search"] = time.perf_counter() - start
    stats_csv = Path(catalog.spm.collection_dir(collection_id)) / "storm-stats.csv"
    start = time.perf_counter()
    analyzer = StormAnalyzer(str(stats_csv), args.threshold, args.duration)
    _, ranked_csv = analyzer.rank_and_save(collection_id, catalog.spm)
    stages["ranking"] = time.perf_counter() - start

    args.output.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(stats_csv, args.output / "storm-stats.csv")
    shutil.copyfile(ranked_csv, args.output / "ranked-storms.csv")
    environment = {"python": sys.version.split()[0], "platform": platform.platform(),
                   "stormhub_commit": "6819c653b4c7b270d98c3c8e628a34636b1470e4", "storm_cloud_commit": "d754419",
                   "packages": {name: _version(name) for name in PACKAGES}}
    print(json.dumps({"stages_seconds": stages, "windows": len(dates), "environment": environment}))


if __name__ == "__main__":
    main()
