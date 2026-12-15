"""Run stormhub's own DSS writer on the committed input set and record what it writes.

This script runs inside the throwaway reference image that the README describes (stormhub 0.5.0 at
commit 6819c65 with storm-cloud-plugin d754419's pinned dependencies, hecdss 0.1.29). It never reads
the network: the input counts are written to a local Zarr store in the AORC v1.1 encoding, and
stormhub's ``open_aorc_zarr`` is replaced by a function that opens that store the way stormhub
opens the AORC bucket (``xarray.open_mfdataset`` with the Zarr engine, ``chunks="auto"``,
consolidated metadata). ``noaa_zarr_to_dss`` then runs unchanged, with the variable map the
storm-cloud ``convert-to-dss`` action passes (precipitation and temperature, one duration).

For each storm window it writes ``<name>.dss`` and records:

- ``<name>-grids.npz``: the float64 grid that stormhub hands to ``hecdss`` for each record, row 0 at
  the south edge (``record_<i>``), and, for temperature, the same reprojection of the unconverted
  kelvin field (``kelvin_<i>``); with ``lower_left`` and ``pathnames``.
- ``<name>-records.json`` and ``<name>-records.npz``: every record read back through hecdss: the
  header fields and the binary32 cell values.
- ``<name>-outcome.json``: whether ``noaa_zarr_to_dss`` returned or raised, and the message.

Usage, from this directory inside the reference image: ``python stormhub_reference.py``.
"""

from __future__ import annotations

import hashlib
import json
import shutil
import tempfile
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import rioxarray  # noqa: F401 - registers the rio accessor
import xarray as xr
from hecdss import HecDss

import stormhub.met.zarr_to_dss as zarr_to_dss
from stormhub.met.consts import SHG_WKT
from stormhub.met.zarr_to_dss import NOAADataVariable, noaa_zarr_to_dss

HERE = Path(__file__).resolve().parent
SCALE = 0.10000000149011612
FILL = -32767
STORMS = {"storm-a": datetime(2015, 12, 31, 20), "storm-b": datetime(2015, 12, 31, 22)}
DURATION_HOURS = 6
AOI_NAME = "Test Domain"
HEADER_FIELDS = ("type", "data_type", "lowerLeftCellX", "lowerLeftCellY", "numberOfCellsX", "numberOfCellsY",
                 "numberOfRanges", "srsDefinitionType", "timeZoneRawOffset", "isInterval", "isTimeStamped",
                 "dataUnits", "dataSource", "srsName", "srsDefinition", "timeZoneID", "cellSize",
                 "xCoordOfGridCellZero", "yCoordOfGridCellZero", "nullValue", "maxDataValue", "minDataValue",
                 "meanDataValue")


def _write_store(root: Path) -> Path:
    """Write the input counts as an AORC-encoded Zarr store and return its path."""
    inputs = np.load(HERE / "inputs.npz")
    coords = {"time": inputs["time"], "latitude": inputs["latitude"], "longitude": inputs["longitude"]}
    dims = ("time", "latitude", "longitude")
    variables = {}
    for name, key, units in (("APCP_surface", "precipitation_counts", "kg/m^2"),
                             ("TMP_2maboveground", "temperature_counts", "K")):
        variables[name] = xr.Variable(dims, inputs[key], attrs={"scale_factor": SCALE, "missing_value": FILL,
                                                                "units": units},
                                      encoding={"_FillValue": FILL, "dtype": np.dtype("int16")})
    dataset = xr.Dataset(variables, coords=coords)
    path = root / "aorc.zarr"
    dataset.to_zarr(path, consolidated=True, mode="w")
    return path


def _record(dss: HecDss, pathname: str) -> tuple[dict, np.ndarray]:
    """Return the header fields and the cell values of one gridded record."""
    grid = dss.get(pathname)
    header = {}
    for field in HEADER_FIELDS:
        value = getattr(grid, field)
        header[field] = value.item() if isinstance(value, np.generic) else value
    header["rangeLimitTable"] = [float(value) for value in grid.rangeLimitTable]
    header["numberEqualOrExceedingRangeLimit"] = [int(value) for value in grid.numberEqualOrExceedingRangeLimit]
    return header, np.asarray(grid.data, dtype=np.float32)


def main() -> None:
    """Run every storm window and write the records beside this script."""
    work = Path(tempfile.mkdtemp())
    store = _write_store(work)
    zarr_to_dss.open_aorc_zarr = lambda paths: xr.open_mfdataset(
        [str(store)], engine="zarr", chunks="auto", consolidated=True).rio.write_crs("EPSG:4326")
    captured: list[tuple[str, np.ndarray, tuple[int, int]]] = []
    kelvin: list[np.ndarray] = []
    original_create = zarr_to_dss.create_gridded_data
    original_convert = zarr_to_dss.convert_temperature_dataset

    def create(path, data, **fields):
        captured.append((str(path), np.array(data, dtype=np.float64, copy=True),
                         (fields["lower_left_cell_x"], fields["lower_left_cell_y"])))
        return original_create(path=path, data=data, **fields)

    def convert(data):
        projected = data.rio.reproject(SHG_WKT, resolution=4000)
        kelvin.extend(np.flipud(layer) for layer in projected.to_numpy())
        return original_convert(data)

    zarr_to_dss.create_gridded_data = create
    zarr_to_dss.convert_temperature_dataset = convert
    summary = {}
    for name, start in STORMS.items():
        captured.clear()
        kelvin.clear()
        output = HERE / f"{name}.dss"
        output.unlink(missing_ok=True)
        try:
            noaa_zarr_to_dss(output_dss_path=str(output), aoi_geometry_gpkg_path=str(HERE / "domain.geojson"),
                             aoi_name=AOI_NAME, storm_start=start,
                             variable_duration_map={NOAADataVariable.APCP: DURATION_HOURS,
                                                    NOAADataVariable.TMP: DURATION_HOURS},
                             output_resolution_km=4)
            outcome = {"returned": True, "error": None}
        except Exception as error:  # the outcome is part of the reference
            outcome = {"returned": False, "error": f"{type(error).__name__}: {error}"}
        outcome["start"] = start.isoformat()
        (HERE / f"{name}-outcome.json").write_text(json.dumps(outcome, indent=1) + "\n", encoding="utf-8")

        arrays = {f"record_{index}": data for index, (_, data, _) in enumerate(captured)}
        temperature_records = [index for index, (path, _, _) in enumerate(captured) if "/TEMPERATURE/" in path]
        for index, layer in zip(temperature_records, kelvin):
            arrays[f"kelvin_{index}"] = layer
            converted = layer - 273.15
            assert np.array_equal(converted, captured[index][1], equal_nan=True)
        lower_left = sorted({entry[2] for entry in captured})
        np.savez(HERE / f"{name}-grids.npz", pathnames=np.array([entry[0] for entry in captured]),
                 lower_left=np.array(lower_left[0] if lower_left else (0, 0)), **arrays)

        headers, values = [], {}
        dss = HecDss(str(output))
        try:
            stored = {str(path) for path in dss.get_catalog()}
            for index, (pathname, _, _) in enumerate(captured):
                if pathname not in stored:
                    continue
                header, data = _record(dss, pathname)
                header["pathname"] = pathname
                headers.append(header)
                values[f"record_{index}"] = data
        finally:
            dss.close()
        (HERE / f"{name}-records.json").write_text(json.dumps(headers, indent=1) + "\n", encoding="utf-8")
        np.savez(HERE / f"{name}-records.npz", **values)

        summary[name] = {"records": len(headers), "sha256": hashlib.sha256(output.read_bytes()).hexdigest(),
                         **outcome}
    # The same storm written a second time, a moment later, shows whether the file bytes are deterministic.
    time.sleep(2)
    again = work / "storm-a-again.dss"
    try:
        noaa_zarr_to_dss(output_dss_path=str(again), aoi_geometry_gpkg_path=str(HERE / "domain.geojson"),
                         aoi_name=AOI_NAME, storm_start=STORMS["storm-a"],
                         variable_duration_map={NOAADataVariable.APCP: DURATION_HOURS,
                                                NOAADataVariable.TMP: DURATION_HOURS},
                         output_resolution_km=4)
    finally:
        summary["storm-a"]["sha256_second_write"] = hashlib.sha256(again.read_bytes()).hexdigest()
    shutil.rmtree(work, ignore_errors=True)
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
