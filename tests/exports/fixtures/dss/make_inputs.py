"""Write the small AORC-shaped input set from which the stormhub DSS reference files are made.

The set holds 12 hourly stamps of 40 by 50 cells on the AORC 1/120-degree grid near 38.2 N, 96.1 W:
int16 counts of ``APCP_surface`` and ``TMP_2maboveground`` in the AORC v1.1 encoding (scale
0.10000000149011612, missing count -32767), and the transposition domain as a GeoJSON polygon.
Run from this directory with ``python make_inputs.py``; the output is deterministic.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
FILL = -32767
ROWS, COLUMNS, STAMPS = 40, 50, 12
FIRST_STAMP = np.datetime64("2015-12-31T19:00:00", "s")


def main() -> None:
    """Write ``inputs.npz`` and ``domain.geojson`` beside this script."""
    rng = np.random.default_rng(20151231)
    latitude = 20.0 + (np.arange(ROWS) + 2184 + 0.5) / 120.0
    longitude = -125.0 + (np.arange(COLUMNS) + 3468 + 0.5) / 120.0
    times = FIRST_STAMP + np.arange(STAMPS) * np.timedelta64(3600, "s")

    rain = rng.gamma(0.6, 40.0, size=(STAMPS, ROWS, COLUMNS))
    rain[rng.random(rain.shape) < 0.3] = 0.0
    precipitation = np.minimum(np.rint(rain), 3000).astype(np.int16)
    temperature = (2780 + rng.integers(-60, 61, size=(STAMPS, ROWS, COLUMNS))).astype(np.int16)
    # A coastal corner that AORC never observes, a patch of cells missing at one stamp only, and a stamp at which
    # no precipitation cell holds data (2016-01-01T04, the sixth stamp of a window starting 2015-12-31T22).
    precipitation[:, :6, :5] = FILL
    temperature[:, :6, :5] = FILL
    precipitation[3, 18:24, 22:28] = FILL
    temperature[2, 18:24, 22:28] = FILL
    precipitation[9] = FILL

    np.savez(HERE / "inputs.npz", latitude=latitude, longitude=longitude, time=times.astype("datetime64[ns]"),
             precipitation_counts=precipitation, temperature_counts=temperature)

    def position(column: float, row: float) -> list[float]:
        """Return a vertex given in cell units as a longitude and latitude."""
        return [float(longitude[0] + column / 120.0), float(latitude[0] + row / 120.0)]

    ring = [position(1.3, 1.6), position(47.7, 3.2), position(45.4, 37.3), position(20.2, 38.6),
            position(2.4, 30.1), position(1.3, 1.6)]
    document = {"type": "FeatureCollection", "features": [
        {"type": "Feature", "properties": {"name": "domain"}, "geometry": {"type": "Polygon", "coordinates": [ring]}}]}
    (HERE / "domain.geojson").write_text(json.dumps(document, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
