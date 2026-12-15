"""Run stormhub's own storm search and ranking on the committed STAC parity inputs.

This script runs inside the stormhub reference image that ``tests/exports/fixtures/stac/README.md``
describes (stormhub 0.5.0 at commit 6819c65 with storm-cloud-plugin d754419's pinned dependencies).
It never reads the network. The two functions that read the AORC bucket are replaced exactly as
``tests/exports/fixtures/stac/stormhub_reference.py`` replaces them: ``open_aorc_zarr`` opens a local
Zarr store written from ``inputs.npz`` in the AORC v1.1 encoding, and ``valid_spaces_item`` runs its
own body on the store's first 72 hours.

For every case it then runs, unchanged, the two stages of stormhub's ``new_collection`` that select
storms: ``collect_event_stats`` over ``generate_date_range(start_date, end_date,
every_n_hours=check_every_n_hours)``, which writes ``storm-stats.csv``, and
``StormAnalyzer(stats_csv, min_precip_threshold, storm_duration).rank_and_save``, which writes
``ranked-storms.csv``. One worker thread keeps the statistics rows in date order. The two files of
each case are copied to ``<case>/`` beside this script, and ``run.json`` records the environment,
the cases with their window starts, and the SHA-256 of every file written.

Usage, from the repository root:
``docker run --rm -v <repo>/tests:/tests -w /tests/gridded/fixtures/stormhub_search
stormhub-stac-reference python stormhub_search_reference.py``.
"""

from __future__ import annotations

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
from stormhub.met.analysis import StormAnalyzer
from stormhub.met.consts import AORC_PRECIP_VARIABLE, AORC_X_VAR, AORC_Y_VAR
from stormhub.met.transpose import Transpose
from stormhub.utils import generate_date_range

HERE = Path(__file__).resolve().parent
INPUTS = HERE.parents[2] / "exports" / "fixtures" / "stac"
SCALE = 0.10000000149011612
FILL = -32767
THRESHOLD_IN = 0.1
CASES = (
    {"name": "d72-every24", "storm_duration": 72, "check_every_n_hours": 24,
     "start_date": "2015-12-24", "end_date": "2016-01-03"},
    {"name": "d48-every12", "storm_duration": 48, "check_every_n_hours": 12,
     "start_date": "2015-12-24", "end_date": "2016-01-04"},
    {"name": "d24-every6", "storm_duration": 24, "check_every_n_hours": 6,
     "start_date": "2015-12-24", "end_date": "2016-01-05"},
    {"name": "d6-every3", "storm_duration": 6, "check_every_n_hours": 3,
     "start_date": "2015-12-24", "end_date": "2016-01-05"},
)
PACKAGES = ("shapely", "geopandas", "rasterio", "rioxarray", "xarray", "numpy", "pandas", "scipy", "zarr", "dask",
            "pystac")


def _write_store(root: Path) -> Path:
    """Write the input counts as an AORC-encoded Zarr store and return its path."""
    inputs = np.load(INPUTS / "inputs.npz")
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


def _config(work: Path) -> Path:
    """Write stormhub's catalog configuration naming the committed polygons and return its path."""
    config = {
        "watershed": {"id": "test-watershed", "geometry_file": str(INPUTS / "watershed.geojson"),
                      "description": "Test watershed"},
        "transposition_region": {"id": "test-transposition", "geometry_file": str(INPUTS / "transposition.geojson"),
                                 "description": "Test transposition domain"},
    }
    path = work / "config.json"
    path.write_text(json.dumps(config, indent=1) + "\n", encoding="utf-8")
    return path


def main() -> None:
    """Run every case and write the reference tables and ``run.json``."""
    work = Path(tempfile.mkdtemp())
    store = _write_store(work)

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

    config = _config(work)
    files: dict[str, str] = {}
    cases = []
    for case in CASES:
        catalog = storm_catalog.new_catalog("search-catalog", str(config), local_directory=str(work / case["name"]),
                                            catalog_description="stormhub search parity reference")
        duration = case["storm_duration"]
        dates = generate_date_range(case["start_date"], case["end_date"], every_n_hours=case["check_every_n_hours"])
        collection_id = catalog.spm.storm_collection_id(duration)
        storm_catalog.collect_event_stats(dates, catalog, collection_id, duration, num_workers=1, use_threads=True)
        stats_csv = Path(catalog.spm.collection_dir(collection_id)) / "storm-stats.csv"
        analyzer = StormAnalyzer(str(stats_csv), THRESHOLD_IN, duration)
        _, ranked_csv = analyzer.rank_and_save(collection_id, catalog.spm)
        target = HERE / case["name"]
        shutil.rmtree(target, ignore_errors=True)
        target.mkdir()
        for source in (stats_csv, Path(ranked_csv)):
            destination = target / source.name
            shutil.copyfile(source, destination)
            files[f"{case['name']}/{source.name}"] = hashlib.sha256(destination.read_bytes()).hexdigest()
        cases.append({**case, "min_precip_threshold": THRESHOLD_IN, "buffer_hours": analyzer.buffer_hours,
                      "first_start": dates[0].strftime("%Y-%m-%dT%H"),
                      "last_start": dates[-1].strftime("%Y-%m-%dT%H"), "windows": len(dates)})

    run = {
        "stormhub_commit": "6819c653b4c7b270d98c3c8e628a34636b1470e4",
        "storm_cloud_commit": "d754419",
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "packages": {name: _version(name) for name in PACKAGES},
        "inputs_sha256": hashlib.sha256((INPUTS / "inputs.npz").read_bytes()).hexdigest(),
        "cases": cases,
        "files": files,
    }
    (HERE / "run.json").write_text(json.dumps(run, indent=1) + "\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
