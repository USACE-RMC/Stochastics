"""Run stormhub's own catalog, collection and item construction on the committed inputs.

This script runs inside the throwaway reference image that the README describes (stormhub 0.5.0 at
commit 6819c65 with storm-cloud-plugin d754419's pinned dependencies, pystac 1.10.0). It never reads
the network. Two functions that read the AORC bucket are replaced:

- ``stormhub.met.aorc.aorc.open_aorc_zarr`` opens a local Zarr store written from ``inputs.npz`` in
  the AORC v1.1 encoding, the way stormhub opens the bucket (``xarray.open_mfdataset`` with the Zarr
  engine, ``chunks="auto"``, consolidated metadata), and declares ``EPSG:4326``;
- ``stormhub.met.storm_catalog.valid_spaces_item`` runs its own body on the first 72 hours of that
  store instead of 72 hours from 1980-05-01 of the bucket (the valid region depends only on which
  cells hold data, and every stamp of the store holds the same cells).

Everything else runs unchanged, with the calls of the storm-cloud ``process-storms`` action:
``new_catalog(catalog_id, config, local_directory=..., catalog_description=...)`` and then
``new_collection(catalog, start_date, end_date, storm_duration, min_precip_threshold, top_n_events,
check_every_n_hours, num_workers)``. ``use_threads=True`` keeps the replaced functions in force in
the workers (process workers would start fresh interpreters); with one worker the order of the
statistics table is that of the dates.

The catalog tree is written to ``reference/`` beside this script, and ``run.json`` records the
environment, the per-storm values the Stochastics writer takes as inputs (from stormhub's own
``storm-stats.csv`` and ``ranked-storms.csv``, and the placement shift and the location of the
largest accumulation from the items stormhub built), and the SHA-256 of every file written.

Usage, from this directory inside the reference image: ``python stormhub_reference.py``.
"""

from __future__ import annotations

import csv
import hashlib
import importlib.metadata
import json
import platform
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np
import rioxarray  # noqa: F401 - registers the rio accessor
import xarray as xr
from shapely.geometry import shape

import stormhub.met.aorc.aorc as aorc
import stormhub.met.storm_catalog as storm_catalog
from stormhub.met.consts import AORC_PRECIP_VARIABLE, AORC_X_VAR, AORC_Y_VAR
from stormhub.met.transpose import Transpose

HERE = Path(__file__).resolve().parent
SCALE = 0.10000000149011612
FILL = -32767
CATALOG_ID = "test-catalog"
CATALOG_DESCRIPTION = "Stochastics STAC parity reference catalog"
PARAMETERS = {"start_date": "2015-12-24", "end_date": "2016-01-03", "storm_duration": 72,
              "min_precip_threshold": 0.1, "top_n_events": 3, "check_every_n_hours": 24, "num_workers": 1}
PACKAGES = ("pystac", "shapely", "geopandas", "fiona", "rasterio", "rioxarray", "xarray", "numpy", "pandas",
            "matplotlib", "scipy", "zarr", "dask", "stac-geoparquet", "orjson")


def _write_store(root: Path) -> Path:
    """Write the input counts as an AORC-encoded Zarr store and return its path."""
    inputs = np.load(HERE / "inputs.npz")
    coords = {"time": inputs["time"], "latitude": inputs["latitude"], "longitude": inputs["longitude"]}
    variable = xr.Variable(("time", "latitude", "longitude"), inputs["precipitation_counts"],
                           attrs={"scale_factor": SCALE, "missing_value": FILL, "units": "kg/m^2"},
                           encoding={"_FillValue": FILL, "dtype": np.dtype("int16")})
    path = root / "aorc.zarr"
    xr.Dataset({"APCP_surface": variable}, coords=coords).to_zarr(path, consolidated=True, mode="w")
    return path


def _version(name: str) -> str | None:
    """Return the installed version of a distribution, or None."""
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def main() -> None:
    """Build the reference catalog tree and write ``run.json``."""
    work = Path(tempfile.mkdtemp())
    store = _write_store(work)

    def open_store(paths):
        return xr.open_mfdataset([str(store)], engine="zarr", chunks="auto", consolidated=True).rio.write_crs(
            "EPSG:4326")

    def valid_spaces_item(watershed, transposition_region, storm_duration=72):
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

    built: dict[str, dict] = {}
    original_search = storm_catalog.storm_search

    def storm_search(*args, **kwargs):
        result = original_search(*args, **kwargs)
        if kwargs.get("return_item"):
            built[result.id] = {"geometry": result.geometry,
                                "transform": result.properties["aorc:transform"],
                                "max_precip_location": result.properties.get("aorc:max_precip_location")}
        return result

    storm_catalog.storm_search = storm_search

    output = HERE / "reference"
    shutil.rmtree(output, ignore_errors=True)
    catalog = storm_catalog.new_catalog(CATALOG_ID, str(HERE / "config.json"), local_directory=str(output),
                                        catalog_description=CATALOG_DESCRIPTION)
    storm_catalog.new_collection(catalog, use_threads=True, **PARAMETERS)

    collection_dir = output / CATALOG_ID / f"{PARAMETERS['storm_duration']}hr-events"
    with (collection_dir / "storm-stats.csv").open(encoding="utf-8", newline="") as handle:
        statistics = {row["storm_date"]: row for row in csv.DictReader(handle)}
    with (collection_dir / "ranked-storms.csv").open(encoding="utf-8", newline="") as handle:
        ranked = list(csv.DictReader(handle))
    storms = []
    for row in ranked:
        rank = row["por_rank"]
        if int(rank) > PARAMETERS["top_n_events"]:
            continue
        searched = statistics[row["storm_date"]]
        storms.append({"rank": int(rank), "annual_rank": int(row["annual_rank"]), "storm_date": row["storm_date"],
                       "statistics_text": {key: searched[key] for key in ("min", "mean", "max")},
                       "centroid_text": [searched["x"], searched["y"]], **built[rank]})

    files = {path.relative_to(output).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
             for path in sorted(output.rglob("*")) if path.is_file()}
    run = {
        "stormhub_commit": "6819c653b4c7b270d98c3c8e628a34636b1470e4",
        "storm_cloud_commit": "d754419",
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "packages": {name: _version(name) for name in PACKAGES},
        "catalog_id": CATALOG_ID,
        "catalog_description": CATALOG_DESCRIPTION,
        "parameters": PARAMETERS,
        "storms": storms,
        "files": files,
    }
    (HERE / "run.json").write_text(json.dumps(run, indent=1) + "\n", encoding="utf-8")
    shutil.rmtree(work, ignore_errors=True)
    print(json.dumps({key: run[key] for key in ("python", "packages", "storms")}, indent=1))


if __name__ == "__main__":
    main()
