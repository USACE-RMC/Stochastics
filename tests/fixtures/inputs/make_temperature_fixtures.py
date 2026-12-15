"""Write ``temperature.json``: the inputs of the temperature co-transposition tests.

The temperature apply tests read this file: the grid, the storms with their placed daily-mean temperature
blocks, the watershed, domain and sub-basin masks, the sub-basins' latitudes and the Hamon coefficient.

Values are written in shortest round-trip decimal; every temperature is a float32 value, so the decimal reads back
exactly. Run ``python tests/fixtures/inputs/make_temperature_fixtures.py`` to regenerate (deterministic).
"""

from __future__ import annotations

import json
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np

OUTPUT = Path(__file__).resolve().parent / "temperature.json"


def build() -> dict:
    """Return the fixture document."""
    rng = np.random.default_rng(20261026)
    grid = {"origin_x": 0.0, "origin_y": 0.0, "cell_width": 1000.0, "cell_height": 1000.0, "rows": 6, "columns": 8,
            "crs_token": "EPSG:5070"}
    storms = []
    shapes = [((0, 0), (6, 8), 3, datetime(2015, 12, 30, 6)), ((1, 2), (4, 5), 2, datetime(2016, 2, 28, 6))]
    for (row, column), (rows, columns), days, date in shapes:
        values = (255.0 + 40.0 * rng.random((days, rows, columns))).astype(np.float32)
        precipitation = rng.random((3, rows, columns)).astype(np.float32)
        storms.append({"storm_date": date.isoformat(timespec="seconds"), "footprint_row": row,
                       "footprint_column": column, "rows": rows, "columns": columns, "days": days,
                       "temperature": [float(v) for v in values.reshape(-1)],
                       "precipitation": [float(v) for v in precipitation.reshape(-1)]})
    # Watershed: a 2 x 2 block at the lower left with fractional weights; two sub-basins partition it.
    sub_basins = [{"cells": [0, 1], "weights": [0.5, 1.0]}, {"cells": [8, 9], "weights": [0.25, 0.75]}]
    watershed = {"cells": [0, 1, 8, 9], "weights": [0.5, 1.0, 0.25, 0.75]}
    domain = {"cells": list(range(48)), "weights": [1.0] * 48}
    events = [{"storm": 0, "placement": 0}, {"storm": 0, "placement": 19}, {"storm": 0, "placement": 38},
              {"storm": 1, "placement": 10}, {"storm": 1, "placement": 27}]
    return {"grid": grid, "storms": storms, "watershed": watershed, "domain": domain, "sub_basins": sub_basins,
            "latitudes": [32.75, 33.5], "antecedent_hours": 6, "days": 3, "coefficient": 0.0055, "cases": [
                {"name": "two-storm", "events": events}],
            "block_starts": [_day(datetime.fromisoformat(storm["storm_date"]) - timedelta(hours=6)).isoformat(
                timespec="seconds") for storm in storms]}


def _day(moment: datetime) -> datetime:
    """Return 00:00 of the calendar day holding a moment."""
    return datetime(moment.year, moment.month, moment.day)


def main() -> None:
    """Write the fixture file."""
    OUTPUT.write_text(json.dumps(build(), indent=1, sort_keys=True) + "\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
