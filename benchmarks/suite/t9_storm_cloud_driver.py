"""Run storm-cloud-plugin end to end against a local object-store server (runs inside the T9 image).

``t9_storm_cloud.py storm-cloud`` runs this script in the image of ``storm_cloud/Dockerfile``, on a
Docker network beside the ``motoserver/moto`` object-store server, with storm-cloud-plugin's checkout mounted
read-only at ``/plugin`` (its code is run as it is, never copied) and the input set at ``/inputs``.
The script plays the parts of the plugin's local compose stack:

1. It creates three buckets on the server: the cloud-compute store (``CC`` profile), the stormhub
   data store (``FFRD`` profile) and an AORC mirror (``AORC`` profile).
2. It writes the input counts into the mirror as yearly AORC v1.1 Zarr stores (``<year>.zarr``,
   ``APCP_surface`` and ``TMP_2maboveground`` int16 with scale 0.10000000149011612 and missing
   -32767, chunks (144, 128, 256), zstd level 9, consolidated metadata, and the ``EPSG:4326``
   ``spatial_ref`` coordinate rioxarray writes, which stormhub's ``rio.clip`` needs), plus a ``1980.zarr``
   holding the first 73 stamps relabelled from 1980-05-01T00, where stormhub probes the valid
   transposition region.
3. It uploads the two polygons and a payload built from the plugin's own example payload
   (``test/examples/payload.json``) with this run's attributes.
4. It runs ``python -u /plugin/src/plugin.py`` with the plugin's environment variables pointing at
   the server, and times the run and each action (from the plugin's own log lines).
5. It downloads every object the plugin uploaded to ``--output``.

It prints one JSON line with the timings, the environment and the uploaded keys.
"""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import os
import platform
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import boto3
import numpy as np
import rioxarray  # noqa: F401 - registers the rio accessor
import s3fs
import xarray as xr
from numcodecs import Zstd

SCALE = 0.10000000149011612
FILL = -32767
ENDPOINT = "http://moto:5000"
BUCKETS = {"CC": "cc-store", "FFRD": "stormhub-data", "AORC": "aorc-mirror"}
CC_ROOT, PAYLOAD_ID = "stormhub", "1001"
STORE_ROOT = "model-library/t9"
INPUT_PATH, OUTPUT_PATH = "inputs", "outputs"
PACKAGES = ("numpy", "pandas", "xarray", "zarr", "dask", "s3fs", "boto3", "botocore", "cc_py_sdk", "hecdss",
            "rasterio", "shapely", "pystac", "dataclasses-json")


def _version(name: str) -> str | None:
    """Return an installed distribution's version, or None."""
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def _profile_environment() -> dict[str, str]:
    """Return the cloud-compute environment of the three profiles, every one pointing at the local server."""
    environment = {"CC_MANIFEST_ID": "t9", "CC_PAYLOAD_ID": PAYLOAD_ID, "CC_ROOT": CC_ROOT,
                   "CC_EVENT_NUMBER": "1", "CC_EVENT_IDENTIFIER": "1"}
    for profile, bucket in BUCKETS.items():
        environment.update({f"{profile}_AWS_ACCESS_KEY_ID": "t9", f"{profile}_AWS_SECRET_ACCESS_KEY": "t9",
                            f"{profile}_AWS_DEFAULT_REGION": "us-east-1", f"{profile}_AWS_ENDPOINT": ENDPOINT,
                            f"{profile}_AWS_S3_BUCKET": bucket})
    return environment


def _write_stores(inputs: Path) -> dict[str, int]:
    """Write the yearly stores and the 1980 probe store into the mirror; return each store's stamp count."""
    data = np.load(inputs / "inputs.npz")
    times = data["time"].astype("datetime64[ns]")
    counts = {"APCP_surface": data["precipitation_counts"], "TMP_2maboveground": data["temperature_counts"]}
    units = {"APCP_surface": "kg/m^2", "TMP_2maboveground": "K"}
    years = times.astype("datetime64[Y]").astype(np.int64) + 1970
    selections = {1980: (np.datetime64("1980-05-01T00:00:00", "ns") + np.arange(73) * np.timedelta64(3600, "s"),
                         slice(0, 73))}
    for year in np.unique(years).tolist():
        index = np.flatnonzero(years == year)
        selections[year] = (times[index], slice(int(index[0]), int(index[-1]) + 1))
    filesystem = s3fs.S3FileSystem(key="t9", secret="t9", client_kwargs={"endpoint_url": ENDPOINT})
    written = {}
    for year, (stamps, rows) in selections.items():
        variables = {}
        for name, values in counts.items():
            variables[name] = xr.Variable(
                ("time", "latitude", "longitude"), values[rows],
                attrs={"scale_factor": SCALE, "missing_value": FILL, "units": units[name]},
                encoding={"_FillValue": FILL, "dtype": np.dtype("int16"), "chunks": (144, 128, 256),
                          "compressor": Zstd(level=9)})
        dataset = xr.Dataset(variables, coords={"time": stamps, "latitude": data["latitude"],
                                                "longitude": data["longitude"]}).rio.write_crs("EPSG:4326")
        # A non-dimension coordinate keeps its role in the store only when the data variables name it.
        dataset = dataset.set_coords("spatial_ref")
        dataset.attrs["coordinates"] = "spatial_ref"
        dataset.to_zarr(s3fs.S3Map(f"{BUCKETS['AORC']}/{year}.zarr", s3=filesystem), consolidated=True, mode="w")
        written[str(year)] = int(stamps.size)
    return written


def _payload(plugin: Path, attributes: dict[str, str]) -> dict:
    """Return the plugin's example payload with this run's attributes and store root."""
    payload = json.loads((plugin / "test" / "examples" / "payload.json").read_text(encoding="utf-8"))
    payload["attributes"].update(attributes)
    payload["attributes"].update({"input_path": INPUT_PATH, "output_path": OUTPUT_PATH})
    for store in payload["stores"]:
        store["params"]["root"] = f"/{STORE_ROOT}"
    return payload


def main() -> None:
    """Seed the server, run the plugin, download its outputs and print the timings."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--inputs", required=True, type=Path)
    parser.add_argument("--plugin", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--attributes", required=True, help="JSON object of payload attributes")
    arguments = parser.parse_args()

    stages: dict[str, float] = {}
    client = boto3.client("s3", endpoint_url=ENDPOINT, aws_access_key_id="t9", aws_secret_access_key="t9",
                          region_name="us-east-1")
    for bucket in BUCKETS.values():
        client.create_bucket(Bucket=bucket)
    start = time.perf_counter()
    stores = _write_stores(arguments.inputs)
    stages["seed_aorc_mirror"] = time.perf_counter() - start
    for name in ("transposition", "watershed"):
        remote = {"transposition": "transposition-domain.geojson", "watershed": "watershed-boundary.geojson"}[name]
        client.upload_file(str(arguments.inputs / f"{name}.geojson"), BUCKETS["FFRD"],
                           f"{STORE_ROOT}/{INPUT_PATH}/{remote}")
    payload = _payload(arguments.plugin, json.loads(arguments.attributes))
    client.put_object(Bucket=BUCKETS["CC"], Key=f"{CC_ROOT}/{PAYLOAD_ID}/payload",
                      Body=json.dumps(payload).encode("utf-8"))

    environment = {**os.environ, **_profile_environment(), "PYTHONPATH": str(arguments.plugin / "src"),
                   "LOG_LEVEL": "INFO"}
    run_directory = Path(tempfile.mkdtemp())
    start = time.perf_counter()
    completed = subprocess.run([sys.executable, "-u", str(arguments.plugin / "src" / "plugin.py")],
                               cwd=run_directory, env=environment, capture_output=True, text=True, check=False)
    stages["plugin_run"] = time.perf_counter() - start
    log = completed.stdout + completed.stderr
    for name, seconds in re.findall(r"Action (\S+) completed in ([0-9.]+)s", log):
        stages[f"action_{name}"] = float(seconds)
    arguments.output.mkdir(parents=True, exist_ok=True)
    (arguments.output / "plugin.log").write_text(log, encoding="utf-8")
    uploaded = []
    listing = client.list_objects_v2(Bucket=BUCKETS["FFRD"], Prefix=f"{STORE_ROOT}/{OUTPUT_PATH}/")
    for entry in listing.get("Contents", []):
        relative = entry["Key"][len(f"{STORE_ROOT}/{OUTPUT_PATH}/"):]
        target = arguments.output / "uploaded" / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        client.download_file(BUCKETS["FFRD"], entry["Key"], str(target))
        uploaded.append(relative)
    print(json.dumps({"returncode": completed.returncode, "stages_seconds": stages, "stores": stores,
                      "uploaded": sorted(uploaded), "payload_attributes": payload["attributes"],
                      "environment": {"python": sys.version.split()[0], "platform": platform.platform(),
                                      "packages": {name: _version(name) for name in PACKAGES}}}))


if __name__ == "__main__":
    main()
