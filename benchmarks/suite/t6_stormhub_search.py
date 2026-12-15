"""T6: stormhub's storm search against Stochastics' storm statistics on a local AORC-shaped store.

T1 compares the two on the Duwamish record, but its stormhub column is copied from an earlier
record (stormhub ``34aacea``) because stormhub reads the AORC bucket over the network. This task
runs stormhub ``6819c65`` (storm-cloud-plugin ``d754419``'s pin) on this machine, from a local
store, beside ``stochastics.gridded.mirror.stats.compute_storm_stats`` on the same counts, so both
sides read local data and neither times the network.

``make`` writes the deterministic input set: two years of hourly AORC-encoded counts (int16,
scale 0.10000000149011612, missing -32767) on a 128 by 192 cell window of the AORC 1/120-degree
grid with moving storms, background noise and a corner that is never observed, plus a
transposition domain and a watershed polygon of about 1,100 cells. ``stormhub`` runs
``t6_stormhub_driver.py`` in the stormhub reference image (``tests/exports/fixtures/stac/
README.md``), which writes the counts as a Zarr store chunked and compressed like the AORC bucket
and times ``collect_event_stats`` and the ranking. ``stochastics`` writes the same counts into a
chunk cache, builds the scan geometry, and times ``compute_storm_stats`` and ``rank_storms``.
Both search daily 72-hour windows from 2015-01-01T00 to 2016-12-29T00 (729 windows). The receipt
records the stage times, the SHA-256 of the statistics and ranking tables, and, on the Stochastics
side, the number of statistics lines that equal stormhub's when its table is present.

Usage::

    python benchmarks/suite/t6_stormhub_search.py make --out DIR
    python benchmarks/suite/t6_stormhub_search.py stormhub --inputs DIR --workers 1
    python benchmarks/suite/t6_stormhub_search.py stochastics --inputs DIR --workers 1
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _receipt import file_identity, write_receipt  # noqa: E402

HERE = Path(__file__).resolve().parent
FILL = -32767
ROWS, COLUMNS = 128, 192
FIRST_STAMP = np.datetime64("2015-01-01T01:00:00", "s")
STAMPS = 731 * 24
FIRST_START, LAST_START = "2015-01-01T00", "2016-12-29T00"
DURATION_H, CHECK_EVERY_H, THRESHOLD_IN = 72, 24, 0.1
CHUNKS = (144, 128, 256)
"""The AORC v1.1 chunk shape: 144 stamps by 128 by 256 cells."""
IMAGE = "stormhub-stac-reference"


def make_inputs(out: Path) -> None:
    """Write ``inputs.npz``, ``transposition.geojson`` and ``watershed.geojson`` into ``out``; deterministic."""
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(20150101)
    latitude = 20.0 + (np.arange(ROWS) + 2170 + 0.5) / 120.0
    longitude = -125.0 + (np.arange(COLUMNS) + 3440 + 0.5) / 120.0
    times = FIRST_STAMP + np.arange(STAMPS) * np.timedelta64(3600, "s")
    counts = np.zeros((STAMPS, ROWS, COLUMNS), dtype=np.int16)
    rows, columns = np.meshgrid(np.arange(ROWS, dtype=np.float32), np.arange(COLUMNS, dtype=np.float32),
                                indexing="ij")
    storms = 90
    peaks = np.sort(rng.integers(48, STAMPS - 48, size=storms))
    for peak in peaks.tolist():
        row, column = rng.uniform(10, ROWS - 10), rng.uniform(10, COLUMNS - 10)
        height, spread, duration = rng.uniform(40, 320), rng.uniform(8, 26), rng.uniform(12, 48)
        drift_row, drift_column = rng.uniform(-0.3, 0.3), rng.uniform(-0.4, 0.4)
        for hour in range(max(0, peak - int(2 * duration)), min(STAMPS, peak + int(2 * duration))):
            weight = np.exp(-0.5 * ((hour - peak) / (duration / 2.0)) ** 2)
            if weight < 1e-3:
                continue
            distance = ((rows - row - drift_row * (hour - peak)) ** 2
                        + (columns - column - drift_column * (hour - peak)) ** 2) / spread ** 2
            rate = height * weight * np.exp(-0.5 * distance)
            counts[hour] = np.minimum(counts[hour] + np.rint(rate).astype(np.int16), 3000)
    for start in range(0, STAMPS, 24):
        block = counts[start : start + 24]
        noise = rng.gamma(0.4, 3.0, size=block.shape) * (rng.random(block.shape) < 0.15)
        block += np.rint(noise).astype(np.int16)
    counts[:, :6, :9] = FILL
    np.savez(out / "inputs.npz", latitude=latitude, longitude=longitude, time=times.astype("datetime64[ns]"),
             precipitation_counts=counts)

    def position(column: float, row: float) -> list[float]:
        """Return a vertex given in cell units as a longitude and latitude."""
        return [float(longitude[0] + column / 120.0), float(latitude[0] + row / 120.0)]

    def collection(name: str, ring: list[list[float]]) -> dict:
        """Return a one-feature GeoJSON collection holding a polygon."""
        return {"type": "FeatureCollection", "name": name, "features": [
            {"type": "Feature", "properties": {"name": name}, "geometry": {"type": "Polygon", "coordinates": [ring]}}]}

    domain = [position(1.4, 1.7), position(189.6, 2.9), position(190.2, 124.8), position(96.3, 126.1),
              position(2.2, 115.4), position(1.4, 1.7)]
    watershed = [position(80.3, 50.2), position(110.7, 47.4), position(118.9, 66.6), position(104.1, 82.8),
                 position(84.2, 78.9), position(76.5, 64.0), position(80.3, 50.2)]
    for name, ring in (("transposition", domain), ("watershed", watershed)):
        text = json.dumps(collection(name, ring), indent=1) + "\n"
        (out / f"{name}.geojson").write_text(text, encoding="utf-8", newline="\n")


def _digest(path: Path) -> str:
    """Return the SHA-256 of a file."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _inputs_identity(inputs: Path) -> dict:
    """Identify the input set by content."""
    return {name: file_identity(inputs / name) for name in ("inputs.npz", "transposition.geojson",
                                                            "watershed.geojson")}


def run_stormhub(inputs: Path, workers: int, image: str) -> Path:
    """Run stormhub's search in the reference image and write the receipt."""
    output = inputs / f"stormhub-w{workers}"
    output.mkdir(exist_ok=True)
    command = ["docker", "run", "--rm", "-v", f"{HERE}:/suite:ro", "-v", f"{inputs.resolve()}:/inputs",
               "-e", "MSYS_NO_PATHCONV=1", image, "python", "/suite/t6_stormhub_driver.py", "--inputs", "/inputs",
               "--output", f"/inputs/{output.name}", "--workers", str(workers), "--first-start", FIRST_START,
               "--last-start", LAST_START, "--duration", str(DURATION_H), "--every", str(CHECK_EVERY_H),
               "--threshold", str(THRESHOLD_IN)]
    environment = {**os.environ, "MSYS_NO_PATHCONV": "1"}
    start = time.perf_counter()
    completed = subprocess.run(command, capture_output=True, text=True, check=False, env=environment)
    container_seconds = time.perf_counter() - start
    if completed.returncode:
        sys.stderr.write(completed.stderr[-4000:])
        raise SystemExit(completed.returncode)
    result = json.loads(completed.stdout.strip().splitlines()[-1])
    payload = {
        "describe": (f"stormhub 6819c65 storm search (collect_event_stats, {workers} worker threads) and ranking "
                     f"(StormAnalyzer.rank_and_save), {DURATION_H}-hour windows every {CHECK_EVERY_H} h from "
                     f"{FIRST_START} to {LAST_START}, local AORC-shaped Zarr store"),
        "container": result["environment"],
        "inputs": {**_inputs_identity(inputs), "image": image, "workers": workers, "windows": result["windows"]},
        "stages_seconds": result["stages_seconds"],
        "container_wall_seconds": container_seconds,
        "outputs": {"storm_stats_sha256": _digest(output / "storm-stats.csv"),
                    "ranked_storms_sha256": _digest(output / "ranked-storms.csv")},
    }
    return write_receipt("t6", f"stormhub-w{workers}", payload)


def _stores(inputs: Path) -> tuple[np.ndarray, np.ndarray, dict[int, tuple[str, np.ndarray]]]:
    """Return the coordinates and the probe and yearly stores of the inputs."""
    data = np.load(inputs / "inputs.npz")
    times, counts = data["time"], data["precipitation_counts"]
    stores = {1980: ("1980-05-01T00", counts[:73])}
    years = times.astype("datetime64[Y]").astype(np.int64) + 1970
    for year in np.unique(years).tolist():
        index = np.flatnonzero(years == year)
        stores[year] = (np.datetime_as_string(times[index[0]], unit="h"), counts[index[0] : index[-1] + 1])
    return data["latitude"], data["longitude"], stores


def run_stochastics(inputs: Path, workers: int, repeats: int, geometry_path: Path | None = None,
                    label: str = "") -> Path:
    """Time Stochastics' statistics and ranking on the same counts and write the receipt.

    The scan geometry is built from the cache and the polygons and written to ``inputs/t6.geometry``, or read from
    ``geometry_path`` when one is given (so that a run without the ``geo`` extra can reuse it).
    """
    import tempfile

    sys.path.insert(0, str(HERE.parents[1] / "tests"))
    from gridded.conftest import build_synthetic_store, put_synthetic_store

    from stochastics.gridded.cache import ChunkCache
    from stochastics.gridded.mirror.ranking import rank_storms, read_stats_rows, write_ranked_storms
    from stochastics.gridded.mirror.stats import compute_storm_stats, write_storm_stats
    from stochastics.gridded.scan_geometry import read_geometry, write_geometry

    stages: dict[str, list[float]] = {"cache_write": [], "geometry": [], "statistics": [], "ranking": []}
    output = inputs / f"stochastics-w{workers}{label}"
    output.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory() as scratch:
        latitude, longitude, stores = _stores(inputs)
        start = time.perf_counter()
        cache = ChunkCache(Path(scratch) / "cache")
        snapshot = {year: put_synthetic_store(cache, year, build_synthetic_store(year, first, values, latitude,
                                                                                 longitude, chunks=CHUNKS))
                    for year, (first, values) in stores.items()}
        cache.write_snapshot(snapshot)
        stages["cache_write"].append(time.perf_counter() - start)
        del stores
        start = time.perf_counter()
        if geometry_path is None:
            from stochastics.gridded.mirror.geometry import build_scan_geometry

            geometry = build_scan_geometry(cache, inputs / "transposition.geojson", inputs / "watershed.geojson")
            write_geometry(inputs / "t6.geometry", geometry)
        else:
            geometry = read_geometry(geometry_path)
        stages["geometry"].append(time.perf_counter() - start)
        for _ in range(repeats):
            start = time.perf_counter()
            statistics = compute_storm_stats(cache, geometry, FIRST_START, LAST_START, duration_h=DURATION_H,
                                             check_every_h=CHECK_EVERY_H, workers=workers)
            stages["statistics"].append(time.perf_counter() - start)
            stats_path = write_storm_stats(output / "storm-stats.csv", statistics, line_terminator="\n")
            start = time.perf_counter()
            ranked = rank_storms(read_stats_rows(stats_path), threshold_in=THRESHOLD_IN, duration_h=DURATION_H,
                                 buffer_h=24, profile="strict")
            stages["ranking"].append(time.perf_counter() - start)
            ranked_path = write_ranked_storms(output / "ranked-storms.csv", ranked, line_terminator="\n")
    checks: dict[str, object] = {"rows": statistics.row_count, "omitted": int(statistics.omitted.size)}
    for reference in sorted(inputs.glob("stormhub-w*/storm-stats.csv")):
        # stormhub appends rows as its workers finish, so several workers write them out of date order.
        ours = stats_path.read_text(encoding="utf-8").splitlines()[1:]
        theirs = reference.read_text(encoding="utf-8").splitlines()[1:]
        differing = sorted(set(ours) - set(theirs))
        ranked_reference = reference.with_name("ranked-storms.csv")
        checks[reference.parent.name] = {
            "statistics_lines": len(theirs), "in_date_order": theirs == sorted(theirs),
            "equal_lines": len(ours) - len(differing) if len(ours) == len(theirs) else None,
            "differing_lines": differing[:10],
            "strict_ranking_identical": ranked_path.read_bytes() == ranked_reference.read_bytes(),
        }
    payload = {
        "describe": (f"stochastics.gridded.mirror.stats.compute_storm_stats ({workers} workers) and rank_storms "
                     f"(strict profile), {DURATION_H}-hour windows every {CHECK_EVERY_H} h from {FIRST_START} to "
                     f"{LAST_START}, synthetic chunk cache of the same counts"),
        "inputs": {**_inputs_identity(inputs), "workers": workers, "repeats": repeats,
                   "geometry": "read" if geometry_path else "built", "geometry_fingerprint": geometry.fingerprint},
        "stages_seconds": {name: float(np.median(values)) for name, values in stages.items()},
        "all_repeats_seconds": stages,
        "outputs": {"storm_stats_sha256": _digest(stats_path), "ranked_storms_sha256": _digest(ranked_path)},
        "checks": checks,
    }
    return write_receipt("t6", f"stochastics-w{workers}{label}", payload)


def main(argv=None) -> int:
    """Dispatch the subcommand."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    make = sub.add_parser("make")
    make.add_argument("--out", required=True, type=Path)
    for name in ("stormhub", "stochastics"):
        side = sub.add_parser(name)
        side.add_argument("--inputs", required=True, type=Path)
        side.add_argument("--workers", type=int, default=1)
        if name == "stormhub":
            side.add_argument("--image", default=IMAGE)
        else:
            side.add_argument("--repeats", type=int, default=3)
            side.add_argument("--geometry", type=Path, default=None, help="a t6.geometry written by an earlier run")
            side.add_argument("--label", default="", help="appended to the receipt side, for example the platform")
    args = parser.parse_args(argv)
    if args.command == "make":
        make_inputs(args.out)
    elif args.command == "stormhub":
        print(run_stormhub(args.inputs, args.workers, args.image))
    else:
        print(run_stochastics(args.inputs, args.workers, args.repeats, args.geometry, args.label))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
