"""Write ``uncertainty.json``: the complete-year catalog the rainfall-uncertainty tests bind.

The complete-year bootstrap, jackknife, smaller-sample and fixed-threshold parent require a
catalog with an observation history, uniform exposure equal to the complete-year count, and the
record length equal to it; the three committed blobs are not built that way, so this fixture
describes one small catalog explicitly:

- a 1 by 3 grid of unit cells (``"UQ-COMPLETE-YEARS"``), a one-cell basin (cell 0) and the
  three-cell domain;
- observation years 2000 to 2012 with 2006 unobserved (twelve complete years), one source
  identity, spatial support and selection threshold 0 for every complete year;
- storms drawn once with ``default_rng(20261016)``: zero to three per year (at least one year
  without storms), two one-hour steps on a 1 by 2 footprint at column 0 or 1, block values
  rounded to 0.25, every storm inside its year and on its own day; storm 3's block repeats
  storm 1's so the pair depths hold ties; exposure 12 years each, record length 12, duration
  and separation 2 hours;
- the depth table at a critical duration of 1 hour, the record-count catalog and its calibrated
  twin at rate 2.75, and the fixed-threshold parent's magnitudes (the source depths) and
  threshold (their lower quartile).

Run from the repository root::

    python tests/fixtures/inputs/make_uncertainty_fixtures.py
"""

from __future__ import annotations

import json
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def build() -> dict:
    """Assemble the complete-year catalog fixture."""
    rng = np.random.default_rng(20261016)
    years = [y for y in range(2000, 2013)]
    storms = []
    for year in years:
        if year == 2006:
            continue
        count = int(rng.integers(0, 4))
        if year == 2003:
            count = 0
        days = sorted(rng.choice(np.arange(10, 350), size=count, replace=False).tolist())
        for day in days:
            hour = int(rng.integers(0, 20))
            date = datetime(year, 1, 1) + timedelta(days=int(day), hours=hour)
            block = (np.round(rng.gamma(2.0, 3.0, size=4) * 4.0) / 4.0).tolist()
            storms.append({"date": date, "block": block, "footprint_column": int(rng.integers(0, 2))})
    storms[3]["block"] = list(storms[1]["block"])
    records = []
    for storm in storms:
        block = [float(v) for v in storm["block"]]
        records.append({
            "block": block, "steps": 2, "footprint_rows": 1, "footprint_columns": 2, "footprint_row": 0,
            "footprint_column": storm["footprint_column"], "step_hours": 1.0,
            "storm_date": storm["date"].strftime("%Y-%m-%dT%H:%M:%S"), "source_row": 0, "source_column": 0,
            "source_basin_average_depth": float(sum(block[0::2])), "exposure_years": 12.0,
        })
    magnitudes = [r["source_basin_average_depth"] for r in records]
    threshold = float(np.sort(magnitudes)[len(magnitudes) // 4])
    observation = []
    for year in years:
        observation.append({"year": year, "coverage": "Unobserved" if year == 2006 else "Complete"})
    return {
        "contract": "stochastics.tests.uncertainty-fixtures",
        "version": 1,
        "grid": {"origin_x": 0.0, "origin_y": 0.0, "cell_width": 1.0, "cell_height": 1.0, "rows": 1, "columns": 3,
                 "crs": "UQ-COMPLETE-YEARS"},
        "record_years": 12.0,
        "duration_hours": 2.0,
        "time_separation_hours": 2.0,
        "calibrated_rate": 2.75,
        "storms": records,
        "years": observation,
        "source_identity": "uq-synthetic-fields-v1",
        "spatial_support_fingerprint": "one-by-three-footprint",
        "validity_evidence": "complete synthetic observation record",
        "selection_threshold": 0.0,
        "basin": {"cell_indices": [0], "weights": [1.0], "total_area": 1.0},
        "domain": {"cell_indices": [0, 1, 2], "weights": [1.0, 1.0, 1.0], "total_area": 3.0},
        "critical_duration_hours": 1.0,
        "parent_magnitudes": magnitudes,
        "parent_threshold": threshold,
    }


def main() -> None:
    """Write ``uncertainty.json`` beside this script."""
    document = build()
    text = json.dumps(document, indent=1) + "\n"
    (HERE / "uncertainty.json").write_text(text, encoding="utf-8", newline="\n")
    print(f"wrote uncertainty.json: {len(document['storms'])} storms, threshold {document['parent_threshold']}")


if __name__ == "__main__":
    main()
