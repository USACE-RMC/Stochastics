"""T9: storm-cloud-plugin end to end against a local object-store server, and Stochastics on the same counts.

storm-cloud-plugin ``d754419`` (``USACE-Cloud-Compute/storm-cloud-plugin``; the checkout holds no
LICENSE file, so its code is run from a read-only mount and never copied into this repository)
reads AORC through s3fs and its payload, inputs and outputs through the cloud-compute SDK. This
task runs it unchanged in the image of ``storm_cloud/Dockerfile`` against the ``motoserver/moto``
object-store server, with an AORC mirror written from the committed STAC parity inputs
(``tests/exports/fixtures/stac/inputs.npz``, the ``stac`` case) or of the T6 store (``t6``), plus a
deterministic 2-m temperature field.

``prepare`` writes the input set. ``storm-cloud`` starts the server on a private Docker network,
runs ``t9_storm_cloud_driver.py`` (seed, run all five actions, download the outputs) and writes
the performance receipt ``t9-storm-cloud-*``. ``stochastics`` computes the same storm statistics,
ranking and DSS files with Stochastics from a chunk cache of the same counts, compares them with
storm-cloud's uploaded outputs, and writes ``t9-stochastics-*`` with the timings and the results
comparison.

Usage::

    python benchmarks/suite/t9_storm_cloud.py prepare --out DIR [--case t6 --source T6-INPUTS]
    python benchmarks/suite/t9_storm_cloud.py storm-cloud --inputs DIR --plugin STORM-CLOUD-CHECKOUT
    python benchmarks/suite/t9_storm_cloud.py stochastics --inputs DIR
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _receipt import file_identity, git_revision, write_receipt  # noqa: E402

HERE = Path(__file__).resolve().parent
REPOSITORY = HERE.parents[1]
STAC_INPUTS = REPOSITORY / "tests" / "exports" / "fixtures" / "stac"
IMAGE = "v1-b1-stormcloud"
SERVER_IMAGE = "motoserver/moto:5.0.28"
CASES = {
    "stac": {"source": "the committed STAC parity inputs (tests/exports/fixtures/stac/inputs.npz)",
             "attributes": {"catalog_id": "t9-catalog", "catalog_description": "T9 benchmark catalog",
                            "start_date": "2015-12-24", "end_date": "2016-01-03", "storm_duration": "72",
                            "top_n_events": "3", "min_precip_threshold": "0.1", "check_every_n_hours": "24",
                            "num_workers": "1"}},
    "t6": {"source": "the T6 store (benchmarks/suite/t6_stormhub_search.py make)",
           "attributes": {"catalog_id": "t9-catalog", "catalog_description": "T9 benchmark catalog",
                          "start_date": "2015-01-01", "end_date": "2016-12-29", "storm_duration": "72",
                          "top_n_events": "10", "min_precip_threshold": "0.1", "check_every_n_hours": "24",
                          "num_workers": "1"}},
}
"""The two input sets: the small committed one (results parity) and the T6 store (timing at scale)."""
LICENSE_NOTE = ("storm-cloud-plugin d754419 has no LICENSE file; its code was run from a read-only mount and is "
                "not vendored or copied into this repository.")


def prepare(out: Path, case: str, source: Path | None = None) -> None:
    """Write an input set's counts with a deterministic AORC-encoded 2-m temperature field, and ``case.json``.

    ``stac`` reads the committed STAC parity inputs; ``t6`` reads the directory a ``t6_stormhub_search.py
    make`` wrote (``source``).
    """
    out.mkdir(parents=True, exist_ok=True)
    folder = STAC_INPUTS if case == "stac" else source
    if folder is None:
        raise SystemExit("The t6 case needs --source, the directory t6_stormhub_search.py make wrote.")
    data = np.load(folder / "inputs.npz")
    precipitation = data["precipitation_counts"]
    hours = np.arange(precipitation.shape[0], dtype=np.float64)[:, None, None]
    rows = np.arange(precipitation.shape[1], dtype=np.float64)[None, :, None]
    columns = np.arange(precipitation.shape[2], dtype=np.float64)[None, None, :]
    kelvin = 272.0 + 6.0 * np.sin(2.0 * np.pi * (hours - 9.0) / 24.0) - 0.05 * rows + 0.02 * columns
    temperature = np.rint(kelvin / 0.10000000149011612).astype(np.int16)
    temperature[precipitation == -32767] = -32767
    np.savez(out / "inputs.npz", latitude=data["latitude"], longitude=data["longitude"], time=data["time"],
             precipitation_counts=precipitation, temperature_counts=temperature)
    for name in ("transposition.geojson", "watershed.geojson"):
        shutil.copyfile(folder / name, out / name)
    (out / "case.json").write_text(json.dumps({"case": case, **CASES[case]}, indent=1) + "\n", encoding="utf-8")


def _case(inputs: Path) -> dict:
    """Return the case record ``prepare`` wrote."""
    return json.loads((inputs / "case.json").read_text(encoding="utf-8"))


def _digest(path: Path) -> str:
    """Return a file's SHA-256."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _inputs_identity(inputs: Path) -> dict:
    """Identify the input set by content."""
    return {name: file_identity(inputs / name) for name in ("inputs.npz", "transposition.geojson",
                                                            "watershed.geojson")}


def _docker(*arguments: str, check: bool = True) -> subprocess.CompletedProcess:
    """Run a docker command without MSYS path conversion."""
    return subprocess.run(["docker", *arguments], capture_output=True, text=True, check=check,
                          env={**os.environ, "MSYS_NO_PATHCONV": "1"})


def run_storm_cloud(inputs: Path, plugin: Path, image: str) -> Path:
    """Run storm-cloud-plugin against the local object-store server and write the performance receipt."""
    revision = git_revision(plugin) or {}
    if not str(revision.get("commit", "")).startswith("d754419"):
        raise SystemExit(f"{plugin} is not storm-cloud-plugin d754419: {revision}")
    case = _case(inputs)
    attributes = case["attributes"]
    output = inputs / "storm-cloud"
    shutil.rmtree(output, ignore_errors=True)
    network, server = "v1-b1-t9", "v1-b1-t9-moto"
    _docker("rm", "-f", server, check=False)
    _docker("network", "rm", network, check=False)
    _docker("network", "create", network)
    try:
        _docker("run", "-d", "--name", server, "--network", network, "--network-alias", "moto", SERVER_IMAGE)
        start = time.perf_counter()
        completed = _docker("run", "--rm", "--network", network, "-v", f"{plugin}:/plugin:ro",
                            "-v", f"{HERE}:/suite:ro", "-v", f"{inputs.resolve()}:/inputs", image, "python",
                            "/suite/t9_storm_cloud_driver.py", "--inputs", "/inputs", "--plugin", "/plugin",
                            "--output", "/inputs/storm-cloud", "--attributes", json.dumps(attributes), check=False)
        container_seconds = time.perf_counter() - start
    finally:
        _docker("rm", "-f", server, check=False)
        _docker("network", "rm", network, check=False)
    if completed.returncode:
        sys.stderr.write(completed.stderr[-4000:])
        raise SystemExit(completed.returncode)
    result = json.loads(completed.stdout.strip().splitlines()[-1])
    if result["returncode"]:
        sys.stderr.write((output / "plugin.log").read_text(encoding="utf-8")[-6000:])
        raise SystemExit(f"storm-cloud-plugin exited with {result['returncode']}")
    uploaded = output / "uploaded"
    payload = {
        "describe": ("storm-cloud-plugin d754419, all five actions (download-inputs, process-storms with its rolling "
                     "scan, convert-to-dss, create-grid-file, upload-outputs), one worker, against a local "
                     f"motoserver object store holding an AORC mirror of {case['source']}"),
        "license": LICENSE_NOTE,
        "container": result["environment"],
        "inputs": {**_inputs_identity(inputs), "image": image, "server_image": SERVER_IMAGE,
                   "case": case["case"], "attributes": attributes, "stores": result["stores"]},
        "stages_seconds": result["stages_seconds"],
        "container_wall_seconds": container_seconds,
        "outputs": {name: _digest(uploaded / name) for name in result["uploaded"]},
    }
    return write_receipt("t9", f"storm-cloud-{case['case']}", payload, repositories={"storm_cloud_plugin": plugin})


DSS_HEADER_FIELDS = ("type", "data_type", "lowerLeftCellX", "lowerLeftCellY", "numberOfCellsX", "numberOfCellsY",
                     "numberOfRanges", "srsDefinitionType", "timeZoneRawOffset", "isInterval", "isTimeStamped",
                     "dataUnits", "dataSource", "srsName", "srsDefinition", "timeZoneID", "cellSize",
                     "xCoordOfGridCellZero", "yCoordOfGridCellZero", "nullValue", "maxDataValue", "minDataValue",
                     "meanDataValue")
"""The grid-record header fields compared, those of ``tests/exports/test_dss.py``."""


def _stores(inputs: Path) -> tuple[np.ndarray, np.ndarray, dict[int, tuple[str, np.ndarray, np.ndarray]]]:
    """Return the coordinates and the probe and yearly stores (precipitation and temperature) of the inputs."""
    data = np.load(inputs / "inputs.npz")
    times, precipitation, temperature = data["time"], data["precipitation_counts"], data["temperature_counts"]
    stores = {1980: ("1980-05-01T00", precipitation[:73], temperature[:73])}
    years = times.astype("datetime64[Y]").astype(np.int64) + 1970
    for year in np.unique(years).tolist():
        index = np.flatnonzero(years == year)
        rows = slice(int(index[0]), int(index[-1]) + 1)
        stores[year] = (np.datetime_as_string(times[index[0]], unit="h"), precipitation[rows], temperature[rows])
    return data["latitude"], data["longitude"], stores


def _dss_records(path: Path) -> dict[str, tuple[dict, bytes]]:
    """Return every grid record of a DSS file: its header fields and its binary32 cells, by pathname."""
    from hecdss import HecDss

    dss = HecDss(str(path))
    try:
        records = {}
        for pathname in sorted(str(entry) for entry in dss.get_catalog()):
            grid = dss.get(pathname)
            header = {field: (getattr(grid, field).item() if isinstance(getattr(grid, field), np.generic)
                              else getattr(grid, field)) for field in DSS_HEADER_FIELDS}
            header["rangeLimitTable"] = [float(value) for value in grid.rangeLimitTable]
            header["numberEqualOrExceedingRangeLimit"] = [int(value) for value in
                                                          grid.numberEqualOrExceedingRangeLimit]
            records[pathname] = (header, np.asarray(grid.data, dtype=np.float32).tobytes())
        return records
    finally:
        dss.close()


def run_stochastics(inputs: Path, repeats: int) -> Path:
    """Compute storm-cloud's outputs with Stochastics, compare them, and write the results and timing receipt."""
    sys.path.insert(0, str(REPOSITORY / "tests"))
    from gridded.conftest import build_synthetic_store, put_synthetic_store

    from stochastics.gridded.cache import ChunkCache
    from stochastics.gridded.mirror.extract import StormExtractor, TemperatureExtractor, build_sampling_map
    from stochastics.gridded.mirror.geometry import build_scan_geometry
    from stochastics.gridded.mirror.ranking import rank_storms, read_stats_rows, write_ranked_storms
    from stochastics.gridded.mirror.stats import compute_storm_stats, write_storm_stats
    from stochastics.exports.dss import export_storm, grids_from_extracted_storm, grids_from_extracted_temperature

    cloud = inputs / "storm-cloud" / "uploaded"
    if not cloud.is_dir():
        raise SystemExit("Run the storm-cloud side first; its uploaded outputs are compared.")
    case = _case(inputs)
    ATTRIBUTES = case["attributes"]  # noqa: N806 - the payload attributes, as storm-cloud received them
    duration, interval = int(ATTRIBUTES["storm_duration"]), int(ATTRIBUTES["check_every_n_hours"])
    threshold, top = float(ATTRIBUTES["min_precip_threshold"]), int(ATTRIBUTES["top_n_events"])
    first, last = f"{ATTRIBUTES['start_date']}T00", f"{ATTRIBUTES['end_date']}T00"
    stages: dict[str, list[float]] = {"statistics": [], "ranking": [], "extraction_and_dss": []}
    with tempfile.TemporaryDirectory() as scratch:
        work = Path(scratch)
        latitude, longitude, stores = _stores(inputs)
        cache = ChunkCache(work / "cache")
        snapshot = {year: put_synthetic_store(cache, year, build_synthetic_store(
            year, first_stamp, counts, latitude, longitude, chunks=(144, 128, 256), temperature_counts=kelvin))
            for year, (first_stamp, counts, kelvin) in stores.items()}
        cache.write_snapshot(snapshot)
        geometry = build_scan_geometry(cache, inputs / "transposition.geojson", inputs / "watershed.geojson")
        sampling_map = build_sampling_map(geometry, inputs / "transposition.geojson", latitude, longitude,
                                          band_count=duration)
        for repeat in range(repeats):
            out = work / f"run{repeat}"
            start = time.perf_counter()
            statistics = compute_storm_stats(cache, geometry, first, last, duration_h=duration,
                                             check_every_h=interval, workers=1)
            stages["statistics"].append(time.perf_counter() - start)
            stats_path = write_storm_stats(out / "storm-stats.csv", statistics, line_terminator="\n")
            start = time.perf_counter()
            ranked = rank_storms(read_stats_rows(stats_path), threshold_in=threshold, duration_h=duration, buffer_h=24)
            stages["ranking"].append(time.perf_counter() - start)
            ranked_path = write_ranked_storms(out / "ranked-storms.csv", ranked, line_terminator="\n")
            start = time.perf_counter()
            written = []
            keep = ranked.por_rank <= top
            with StormExtractor(cache, sampling_map, duration_hours=duration, depth_unit="mm") as storms, \
                    TemperatureExtractor(cache, sampling_map, duration_hours=duration) as temperatures:
                for window_start, rank in zip(ranked.starts[keep], ranked.por_rank[keep].tolist(), strict=True):
                    precipitation = grids_from_extracted_storm(storms.extract(window_start))
                    temperature = grids_from_extracted_temperature(temperatures.extract(window_start))
                    written.append(export_storm(out / "data", area_name=ATTRIBUTES["catalog_id"],
                                                precipitation=precipitation, temperature=temperature,
                                                rank=int(rank), duration_hours=duration))
            stages["extraction_and_dss"].append(time.perf_counter() - start)
        checks: dict[str, object] = {
            "storm_stats_identical": stats_path.read_bytes() == (cloud / "72hr-events" / "storm-stats.csv").read_bytes(),
            "ranked_storms_identical": (ranked_path.read_bytes()
                                        == (cloud / "72hr-events" / "ranked-storms.csv").read_bytes()),
            "statistics_rows": statistics.row_count,
            "dss_files": {},
        }
        cloud_files = sorted(path.name for path in (cloud / "data").glob("*.dss"))
        checks["dss_file_names_identical"] = sorted(path.name for path in written) == cloud_files
        for name in cloud_files:
            ours = _dss_records(out / "data" / name) if (out / "data" / name).is_file() else {}
            theirs = _dss_records(cloud / "data" / name)
            same_headers = sum(ours.get(key, (None,))[0] == value[0] for key, value in theirs.items())
            same_cells = sum(ours.get(key, (None, None))[1] == value[1] for key, value in theirs.items())
            checks["dss_files"][name] = {"records": len(theirs), "pathnames_identical": sorted(ours) == sorted(theirs),
                                         "headers_identical": same_headers, "cells_bit_identical": same_cells}
    payload = {
        "describe": ("Stochastics on the T9 counts: compute_storm_stats and rank_storms (default profile "
                     "stormhub-6819c65), StormExtractor/TemperatureExtractor through build_sampling_map and "
                     "export_storm (storm-cloud layout), compared with storm-cloud-plugin d754419's uploaded "
                     "storm-stats.csv, ranked-storms.csv and DSS files"),
        "license": LICENSE_NOTE,
        "inputs": {**_inputs_identity(inputs), "case": case["case"], "attributes": ATTRIBUTES, "repeats": repeats,
                   "storm_cloud_receipt_outputs": {name: _digest(cloud / name) for name in
                                                   ("72hr-events/storm-stats.csv", "72hr-events/ranked-storms.csv")}},
        "stages_seconds": {name: float(np.median(values)) for name, values in stages.items()},
        "all_repeats_seconds": stages,
        "checks": checks,
    }
    return write_receipt("t9", f"stochastics-{case['case']}", payload)


def main(argv=None) -> int:
    """Dispatch the subcommand."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    make = sub.add_parser("prepare")
    make.add_argument("--out", required=True, type=Path)
    make.add_argument("--case", choices=sorted(CASES), default="stac")
    make.add_argument("--source", type=Path, default=None, help="for the t6 case, the T6 input directory")
    cloud = sub.add_parser("storm-cloud")
    cloud.add_argument("--inputs", required=True, type=Path)
    cloud.add_argument("--plugin", required=True, type=Path)
    cloud.add_argument("--image", default=IMAGE)
    ours = sub.add_parser("stochastics")
    ours.add_argument("--inputs", required=True, type=Path)
    ours.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args(argv)
    if args.command == "prepare":
        prepare(args.out, args.case, args.source)
    elif args.command == "storm-cloud":
        print(run_storm_cloud(args.inputs, args.plugin, args.image))
    else:
        print(run_stochastics(args.inputs, args.repeats))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
