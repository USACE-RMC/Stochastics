"""Produce the reference evidence for the RainyDay2 archive writer, inside a throwaway container.

This script is not collected by pytest and imports nothing from ``stochastics``: it runs other
projects' code on files staged beside it and records what they did. Run it with ``python -I``
in a ``python:3.12-slim`` container that holds the reference writer's pinned environment (see
``README.md`` in this directory):

1. ``zarr_to_daily_netcdf`` of the slam-plugin, compiled verbatim from its source by name, writes
   daily files from the Zarr directory store ``<work>/refin/bucket/1980.zarr``; ``s3fs`` is
   replaced by a stand-in whose mapper is a local ``fsspec`` mapper, the only change.
2. Its files are compared with the archive in ``<work>/ours``: dimensions, variables, attributes,
   coordinates and stamps, and the stored values bit for bit.
3. RainyDay2's ``createfilelist``, ``rainprop_setup``, ``find_indices``, ``findsubbox`` and
   ``readnetcdf`` (both read paths), loaded verbatim from each named checkout, read
   ``<work>/ours``.
4. Everything is written to ``<work>/evidence.json``.
"""

from __future__ import annotations

import argparse
import ast
import contextlib
import datetime as dt
import hashlib
import importlib.metadata
import importlib.util
import io
import json
import logging
import os
import sys
import types
from pathlib import Path

import numpy as np

SCALE_FACTOR = 0.10000000149011612
FILL = np.float32(-9999.0)
VARIABLES = {"rainname": "rainrate", "latname": "latitude", "longname": "longitude"}
DAYS = ("1980-05-01", "1980-05-02")


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _load_function(source: Path, name: str, namespace: dict) -> object:
    """Compile one top-level function from a source file, verbatim, into ``namespace``."""
    tree = ast.parse(source.read_text(encoding="utf-8"))
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name == name:
            module = ast.Module(body=[node], type_ignores=[])
            exec(compile(module, str(source), "exec"), namespace)
            return namespace[name]
    raise LookupError(f"{name} not found in {source}")


def run_reference_writer(slam_source: Path, work: Path, window: list[int], latitude: np.ndarray,
                         longitude: np.ndarray) -> list[str]:
    """Run the slam-plugin daily NetCDF writer on the staged Zarr store."""
    import fsspec

    stand_in = types.ModuleType("s3fs")

    class S3FileSystem:
        def __init__(self, **_: object) -> None:
            pass

        def get_mapper(self, uri: str) -> object:
            return fsspec.get_mapper(uri)

    stand_in.S3FileSystem = S3FileSystem
    sys.modules["s3fs"] = stand_in
    namespace = {"np": np, "os": os, "dt": dt, "logger": logging.getLogger("slam"),
                 "PUBLIC_AORC_BUCKET": "noaa-nws-aorc-v1-1-1km"}
    writer = _load_function(slam_source, "zarr_to_daily_netcdf", namespace)
    lat0, lat1, lon0, lon1 = window
    margin = 1e-6
    bbox = (float(longitude[lon0]) - margin, float(latitude[lat0]) - margin,
            float(longitude[lon1 - 1]) + margin, float(latitude[lat1 - 1]) + margin)
    return writer(source="mirror", bbox=bbox, start_date=DAYS[0], end_date=DAYS[-1], precvar="APCP_surface",
                  outdir=str(work / "slam_out"), aorc_bucket=str(work / "refin" / "bucket"))


def _describe(path: Path) -> dict:
    """Return the dimensions, variables and attributes of a NetCDF file."""
    import netCDF4

    with netCDF4.Dataset(path) as dataset:
        return {
            "format": dataset.data_model,
            "global_attributes": {name: _plain(dataset.getncattr(name)) for name in dataset.ncattrs()},
            "dimensions": {name: len(dim) for name, dim in dataset.dimensions.items()},
            "variables": {name: {"dtype": str(var.dtype), "dimensions": list(var.dimensions),
                                 "attributes": {key: _plain(var.getncattr(key)) for key in var.ncattrs()},
                                 "chunking": _plain(var.chunking()), "filters": _plain(var.filters())}
                          for name, var in dataset.variables.items()},
        }


def _plain(value: object) -> object:
    if isinstance(value, np.ndarray):
        return [_plain(item) for item in value.tolist()]
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {key: _plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(item) for item in value]
    return value


def _raw(path: Path, name: str) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return the raw stored values of a variable, the coordinates and the stamps of a file."""
    import netCDF4

    with netCDF4.Dataset(path) as dataset:
        dataset.set_auto_maskandscale(False)
        values = np.asarray(dataset.variables[name][:])
        time = dataset.variables["time"]
        stamps = np.array(netCDF4.num2date(time[:], time.units, getattr(time, "calendar", "standard"),
                                           only_use_cftime_datetimes=False, only_use_python_datetimes=True),
                          dtype="datetime64[s]")
        return (values, np.asarray(dataset.variables["latitude"][:]), np.asarray(dataset.variables["longitude"][:]),
                stamps)


def compare(ours: Path, reference: Path, source_counts: np.ndarray) -> dict:
    """Compare one of our files with the reference writer's file of the same day.

    ``source_counts`` are the input counts of the day over the window. The reference writer
    stores what xarray decodes (``count * scale_factor`` in binary64, NaN where missing); our
    ``legacy-float32`` value is the binary32 conversion of that binary64 product, so the data
    agree bit for bit when every one of our values is the binary32 conversion of the reference
    value and the missing cells coincide.
    """
    rain, latitude, longitude, stamps = _raw(ours, "rainrate")
    counts, ref_latitude, ref_longitude, ref_stamps = _raw(reference, "APCP_surface")
    missing = source_counts == -32767
    result = {
        "ours": {"file": ours.name, "sha256": _sha256(ours), "structure": _describe(ours)},
        "reference": {"file": reference.name, "sha256": _sha256(reference), "structure": _describe(reference)},
        "same_dimension_names_and_sizes": _describe(ours)["dimensions"] == _describe(reference)["dimensions"],
        "latitude_bitwise_equal": bool(np.array_equal(latitude.view(np.uint64), ref_latitude.view(np.uint64))),
        "longitude_bitwise_equal": bool(np.array_equal(longitude.view(np.uint64), ref_longitude.view(np.uint64))),
        "stamps_equal": bool(np.array_equal(stamps, ref_stamps)),
        "reference_stored_dtype": str(counts.dtype),
    }
    if counts.dtype == np.int16:
        decoded = (counts.astype(np.float64) * SCALE_FACTOR).astype(np.float32)
        decoded[counts == -32767] = FILL
        same = decoded.view(np.uint32) == rain.view(np.uint32)
        result["stored_counts_decoded_legacy_float32_bitwise_equal"] = bool(same.all())
        result["cells_compared"] = int(same.size)
        result["missing_cells"] = int((counts == -32767).sum())
    else:
        reference_values = counts.astype(np.float64)
        store_declared = source_counts.astype(np.float64) * SCALE_FACTOR
        result["reference_values_are_store_declared_decode_bitwise"] = bool(
            np.array_equal(reference_values[~missing].view(np.uint64), store_declared[~missing].view(np.uint64)))
        result["missing_cells_coincide"] = bool(np.array_equal(np.isnan(reference_values), missing)
                                                and np.array_equal(rain == FILL, missing))
        result["ours_equal_binary32_of_reference_bitwise"] = bool(np.array_equal(
            reference_values[~missing].astype(np.float32).view(np.uint32), rain[~missing].view(np.uint32)))
        result["cells_compared"] = int((~missing).sum())
        result["missing_cells"] = int(missing.sum())
    return result


def rainyday_conformance(functions: Path, ours: Path, latitude: np.ndarray, longitude: np.ndarray) -> dict:
    """Run RainyDay2's reading functions on our archive and check what they read."""
    spec = importlib.util.spec_from_file_location("RainyDay_functions", functions)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    result: dict = {}
    printed = io.StringIO()
    try:
        with contextlib.redirect_stdout(printed):
            flist, nyears = module.createfilelist(f"{ours.as_posix()}/AORC.*.nc", False, [])
            result["createfilelist"] = {"files": [Path(item).name for item in flist], "nyears": nyears}
            setup = module.rainprop_setup(flist[0], None, dict(VARIABLES))
            spatialres, dimensions, bndbox, tempres, nodata, droplist, calendar, time_units = setup
            result["rainprop_setup"] = {"spatialres": _plain(spatialres), "dimensions": _plain(dimensions),
                                        "bndbox": _plain(bndbox), "timeres_minutes": _plain(tempres),
                                        "nodata": _plain(nodata), "droplist": _plain(droplist),
                                        "calendar": calendar, "time_units": time_units}
            inarea = [float(longitude[0]), float(longitude[-1]), float(latitude[0]), float(latitude[-1])]
            indices = module.find_indices(flist[0], inarea, dict(VARIABLES))
            result["find_indices"] = _plain(indices)
            extent, subdimensions, _, _, subindices = module.findsubbox(inarea, dict(VARIABLES), flist[0])
            result["findsubbox"] = {"extent": _plain(extent), "dimensions": _plain(subdimensions),
                                    "indices": _plain(subindices)}
            reads = []
            for item in flist:
                raw, _, _, stamps = _raw(Path(item), "rainrate")
                rain, times = module.readnetcdf(item, dict(VARIABLES), indices, dropvars=droplist, calendar=calendar,
                                                time_units=time_units)
                filled = np.ma.filled(rain, FILL).astype(np.float32)
                whole, whole_times = module.readnetcdf(item, dict(VARIABLES), dropvars=droplist)
                whole = np.asarray(whole, dtype=np.float32)
                fill = raw == FILL
                reads.append({
                    "file": Path(item).name,
                    "netcdf4_path_values_bitwise_equal": bool(np.array_equal(filled.view(np.uint32),
                                                                             raw.view(np.uint32))),
                    "netcdf4_path_masked_cells": int(np.ma.count_masked(rain)),
                    "netcdf4_path_times_equal": bool(np.array_equal(times, stamps.astype("datetime64[m]"))),
                    "xarray_path_values_bitwise_equal": bool(
                        np.array_equal(whole[~fill].view(np.uint32), raw[~fill].view(np.uint32))
                        and np.all(np.isnan(whole[fill]))),
                    "xarray_path_times_equal": bool(np.array_equal(whole_times, stamps.astype("datetime64[m]"))),
                })
            result["readnetcdf"] = reads
        result["accepted"] = True
    except SystemExit as stop:
        result["accepted"] = False
        result["exit"] = str(stop)
    result["printed"] = printed.getvalue().splitlines()
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--work", required=True, type=Path)
    parser.add_argument("--input", required=True, type=Path, help="input.npz of this directory")
    parser.add_argument("--slam", required=True, type=Path, help="src/plugin.py of the slam-plugin checkout")
    parser.add_argument("--slam-commit", required=True)
    parser.add_argument("--rainyday", action="append", required=True,
                        help="COMMIT=path of Source/RainyDay_utilities_Py3/RainyDay_functions.py")
    args = parser.parse_args()
    data = np.load(args.input)
    window = [int(value) for value in data["window"]]
    latitude = data["latitude"][window[0]:window[1]]
    longitude = data["longitude"][window[2]:window[3]]
    evidence: dict = {"python": sys.version.split()[0],
                      "packages": {name: importlib.metadata.version(name) for name in
                                   ("numpy", "xarray", "zarr", "netCDF4", "fsspec", "pandas", "scipy", "numba",
                                    "dask", "rasterio", "fiona", "geopandas", "shapely", "pyproj", "matplotlib")}}
    import netCDF4

    evidence["libraries"] = {"netcdf": netCDF4.__netcdf4libversion__, "hdf5": netCDF4.__hdf5libversion__}
    written = run_reference_writer(args.slam, args.work, window, data["latitude"], data["longitude"])
    evidence["reference_writer"] = {"project": "slam-plugin", "commit": args.slam_commit,
                                    "function": "zarr_to_daily_netcdf", "files": [Path(p).name for p in written]}
    ours = args.work / "ours"
    comparisons = []
    for index, path in enumerate(written):
        day_counts = data["counts"][index * 24:(index + 1) * 24, window[0]:window[1], window[2]:window[3]].copy()
        absent = str(data["absent_chunk"]).split("/")[1].split(".")
        chunk_t, chunk_y, chunk_x = 12, 4, 5
        t, y, x = (int(value) for value in absent)
        stamps = np.arange(index * 24, (index + 1) * 24)
        hours = (stamps >= t * chunk_t) & (stamps < (t + 1) * chunk_t)
        rows = np.arange(window[0], window[1])
        columns = np.arange(window[2], window[3])
        rows_hit = (rows >= y * chunk_y) & (rows < (y + 1) * chunk_y)
        columns_hit = (columns >= x * chunk_x) & (columns < (x + 1) * chunk_x)
        day_counts[np.ix_(hours, rows_hit, columns_hit)] = -32767
        comparisons.append(compare(ours / Path(path).name, Path(path), day_counts))
    evidence["comparison"] = comparisons
    evidence["rainyday"] = {}
    for entry in args.rainyday:
        commit, _, path = entry.partition("=")
        evidence["rainyday"][commit] = rainyday_conformance(Path(path), ours, latitude, longitude)
    (args.work / "evidence.json").write_text(json.dumps(evidence, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(evidence, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
