"""Record the GHCN-Daily fixture the regional-curve tests replay with no network.

The script runs ``stochastics.frequency.ghcn_regional.regional_curve`` once against the live GHCN-Daily
server for a watershed boundary, then copies the files that run read into a fixture directory, trimmed to
what the run can see:

- ``ghcnd-stations.txt``: the station lines within the farthest searched station's distance of the
  watershed centroid (plus 1 km), unchanged;
- ``ghcnd-inventory.txt``: the ``PRCP`` lines of those stations, unchanged;
- ``all/<id>.dly``: the ``PRCP`` lines of every station the run read, unchanged.

Ranking and reading need nothing else, so a replay from the fixture reads the same stations in the same order
and gives the same curve. ``provenance.json`` records the URLs, the acquisition time and the SHA-256 of every
original download and every trimmed file.

Usage::

    python scripts/record_ghcn_regional_fixture.py BOUNDARY.geojson OUTPUT_DIR --duration-hours 72
"""
from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import tempfile
from pathlib import Path

import numpy as np

from stochastics.frequency.areal import read_crs84_rings, sampling_cells
from stochastics.frequency.ghcn_regional import regional_curve, watershed_centroid
from stochastics.records.ghcn import GHCN_BASE_URL


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _lines(data: bytes) -> list[bytes]:
    return data.splitlines(keepends=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("boundary", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--duration-hours", type=float, default=72.0)
    parser.add_argument("--count", type=int, default=20)
    parser.add_argument("--min-years", type=int, default=20)
    arguments = parser.parse_args()

    from pyproj import Geod

    with tempfile.TemporaryDirectory() as scratch:
        cache = Path(scratch)
        started = datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")
        result = regional_curve(arguments.boundary, duration_hours=arguments.duration_hours,
                                count=arguments.count, min_years=arguments.min_years, cache_dir=cache,
                                realizations=50, simulations=20)
        searched = result.record["search"]["searched"]
        longitude, latitude = watershed_centroid(sampling_cells(read_crs84_rings(arguments.boundary)))
        radius_m = max(entry["distance_km"] for entry in searched) * 1000.0 + 1000.0

        out = arguments.output
        (out / "all").mkdir(parents=True, exist_ok=True)
        originals, trimmed = {}, {}

        stations_bytes = (cache / "ghcnd-stations.txt").read_bytes()
        originals["ghcnd-stations.txt"] = _sha256(stations_bytes)
        kept_ids, kept_lines = set(), []
        geod = Geod(ellps="WGS84")
        for line in _lines(stations_bytes):
            text = line.decode("utf-8")
            if not text.strip():
                continue
            lat, lon = float(text[12:20]), float(text[21:30])
            _, _, distance = geod.inv(longitude, latitude, lon, lat)
            if distance <= radius_m:
                kept_ids.add(text[0:11])
                kept_lines.append(line)
        (out / "ghcnd-stations.txt").write_bytes(b"".join(kept_lines))

        inventory_bytes = (cache / "ghcnd-inventory.txt").read_bytes()
        originals["ghcnd-inventory.txt"] = _sha256(inventory_bytes)
        inventory = [line for line in _lines(inventory_bytes)
                     if line[0:11].decode() in kept_ids and line[31:35] == b"PRCP"]
        (out / "ghcnd-inventory.txt").write_bytes(b"".join(inventory))

        for entry in searched:
            name = f"all/{entry['id']}.dly"
            data = (cache / name).read_bytes()
            originals[name] = _sha256(data)
            (out / name).write_bytes(b"".join(line for line in _lines(data) if line[17:21] == b"PRCP"))

        for path in sorted(out.rglob("*")):
            if path.is_file() and path.name != "provenance.json":
                trimmed[path.relative_to(out).as_posix()] = _sha256(path.read_bytes())
        provenance = {
            "source": "NOAA NCEI GHCN-Daily", "base_url": GHCN_BASE_URL, "acquired_utc": started,
            "boundary": arguments.boundary.name, "duration_hours": arguments.duration_hours,
            "count": arguments.count, "min_years": arguments.min_years,
            "centroid": {"longitude": longitude, "latitude": latitude}, "radius_km": radius_m / 1000.0,
            "searched": [entry["id"] for entry in searched],
            "trimming": ("station lines within radius_km of the centroid; PRCP inventory lines of those stations; "
                         "PRCP lines of each searched station's .dly; every kept line unchanged"),
            "original_sha256": originals, "fixture_sha256": trimmed,
            "numpy": np.__version__,
        }
        (out / "provenance.json").write_text(json.dumps(provenance, indent=2, sort_keys=True) + "\n",
                                             encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
