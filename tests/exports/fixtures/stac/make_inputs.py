"""Write the small AORC-shaped input set from which the stormhub STAC reference tree is made.

The set holds 312 hourly stamps (2015-12-24T01 to 2016-01-06T00) of 64 by 96 cells on the AORC
1/120-degree grid near 38.3 N, 96.0 W: int16 counts of ``APCP_surface`` in the AORC v1.1 encoding
(scale 0.10000000149011612, missing count -32767) with three storms, one of them across the new
year, and a corner that is never observed; the transposition domain and the watershed as GeoJSON
polygons; and stormhub's catalog configuration. Run from this directory with
``python make_inputs.py``; the output is deterministic.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
FILL = -32767
ROWS, COLUMNS = 64, 96
FIRST_STAMP = np.datetime64("2015-12-24T01:00:00", "s")
STAMPS = 312
# Storm centres: hour index of the peak, centre row and column, peak rate in counts, spread in cells, duration.
STORMS = ((35, 22.0, 30.0, 180.0, 9.0, 20.0), (155, 40.0, 66.0, 300.0, 11.0, 26.0), (251, 30.0, 52.0, 240.0, 8.0, 24.0))


def main() -> None:
    """Write ``inputs.npz``, ``transposition.geojson``, ``watershed.geojson`` and ``config.json``."""
    rng = np.random.default_rng(20151224)
    latitude = 20.0 + (np.arange(ROWS) + 2170 + 0.5) / 120.0
    longitude = -125.0 + (np.arange(COLUMNS) + 3440 + 0.5) / 120.0
    times = FIRST_STAMP + np.arange(STAMPS) * np.timedelta64(3600, "s")

    rows, columns = np.meshgrid(np.arange(ROWS), np.arange(COLUMNS), indexing="ij")
    rate = np.zeros((STAMPS, ROWS, COLUMNS))
    for peak, row, column, height, spread, duration in STORMS:
        for hour in range(STAMPS):
            weight = np.exp(-0.5 * ((hour - peak) / (duration / 2.0)) ** 2)
            if weight < 1e-3:
                continue
            drift = (hour - peak) * 0.15
            distance = ((rows - row) ** 2 + (columns - column - drift) ** 2) / spread ** 2
            rate[hour] += height * weight * np.exp(-0.5 * distance)
    rate += rng.gamma(0.4, 3.0, size=rate.shape) * (rng.random(rate.shape) < 0.2)
    counts = np.minimum(np.rint(rate), 3000).astype(np.int16)
    counts[:, :5, :7] = FILL

    np.savez_compressed(HERE / "inputs.npz", latitude=latitude, longitude=longitude,
                        time=times.astype("datetime64[ns]"), precipitation_counts=counts)

    def position(column: float, row: float) -> list[float]:
        """Return a vertex given in cell units as a longitude and latitude."""
        return [float(longitude[0] + column / 120.0), float(latitude[0] + row / 120.0)]

    def collection(name: str, ring: list[list[float]]) -> dict:
        """Return a one-feature GeoJSON collection holding a polygon."""
        return {"type": "FeatureCollection", "name": name, "features": [
            {"type": "Feature", "properties": {"name": name}, "geometry": {"type": "Polygon", "coordinates": [ring]}}]}

    domain = [position(1.4, 1.7), position(93.6, 2.9), position(94.2, 60.8), position(48.3, 62.1),
              position(2.2, 55.4), position(1.4, 1.7)]
    watershed = [position(40.3, 28.2), position(51.7, 27.4), position(53.9, 35.6), position(46.1, 38.8),
                 position(39.2, 34.9), position(40.3, 28.2)]
    for name, ring in (("transposition", domain), ("watershed", watershed)):
        text = json.dumps(collection(name, ring), indent=1) + "\n"
        (HERE / f"{name}.geojson").write_text(text, encoding="utf-8", newline="\n")

    config = {
        "watershed": {"id": "test-watershed", "geometry_file": "/work/watershed.geojson",
                      "description": "Test watershed for the STAC reference tree"},
        "transposition_region": {"id": "test-transposition", "geometry_file": "/work/transposition.geojson",
                                 "description": "Test transposition domain for the STAC reference tree"},
    }
    (HERE / "config.json").write_text(json.dumps(config, indent=1) + "\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
