"""Write each sub-basin's average precipitation for every event of a routed SST run.

The design search grades the sub-basin average precipitation, which the routed run does not record.
For every distinct storm-placement pair of the run's events, this script writes each sub-basin's transposed mean-areal
hyetograph through the prepared kernels' ``write_transposed_hyetograph`` and keeps its largest critical-duration
(72-hour) total, the severity measure of the basin's depth table, then scales it by each event's multiplier (one in a
nonparametric run; the parametric scale factor, applied to the entire pattern, in a parametric one), so the depths are
those of the hyetographs the model routed. A storm shorter than the critical duration keeps its storm total.

It runs inside the Trinity example harness (``run_parametric_sst.python_catalog`` verifies and binds the catalog the
routed runs used). The output ``<out>`` (``.npz``) holds ``names`` (sub-basins, in the geometry's order) and ``depths``
(sub-basins × events, in the run's event order), with the run's storm and placement indices for the reader's check.

Usage::

    python verification/python/sst_subbasin_precipitation.py --harness <the trinity_above_dallas_2026 example folder> \
        --run <the naive run folder> --out <the output npz>
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np


def window_maximum(series: np.ndarray, steps: int) -> float:
    """Return the largest total of ``steps`` consecutive values (the whole total when the series is shorter)."""
    if series.size <= steps:
        return float(np.sum(series))
    cumulative = np.concatenate(([0.0], np.cumsum(series)))
    return float(np.max(cumulative[steps:] - cumulative[:-steps]))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--harness", type=Path, required=True)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    sys.path.insert(0, str(args.harness))
    import run_parametric_sst as H
    from stochastics.transposition.prepared import cached_prepared

    events = np.load(args.run / "events" / "B.npz")
    storms = np.asarray(events["storm_indices"], dtype=np.int64)
    placements = np.asarray(events["placement_indices"], dtype=np.int64)
    multipliers = np.asarray(events["multipliers"], dtype=np.float64)
    recipe = json.loads((args.run / "recipes" / "B" / "recipe.json").read_text(encoding="utf-8"))
    design = recipe["configuration"].get("design")
    scaling = design.get("scaling_mode", "entire_pattern") if isinstance(design, dict) else "entire_pattern"
    if not np.all(multipliers == 1.0) and scaling != "entire_pattern":
        raise ValueError(f"The run scales its patterns by {scaling!r}; only entire-pattern scaling is linear here.")
    catalog, _ = H.python_catalog(H.record_rate())
    watershed, _, subs, region, names = H.R.load_geometry(H.WORK / "geometry.npz", catalog.grid)
    kernels, _ = cached_prepared(catalog, watershed, region, subs, H.TABLE_CACHE)

    start = time.perf_counter()
    pairs, inverse = np.unique(np.stack([storms, placements], axis=1), axis=0, return_inverse=True)
    pair_depths = np.empty((len(names), pairs.shape[0]))
    buffer = np.zeros(max(storm.steps for storm in catalog.storms))
    for p, (storm_index, placement_index) in enumerate(pairs):
        storm = catalog.storms[int(storm_index)]
        steps = int(round(H.CRITICAL_DURATION_HOURS / storm.step_hours))
        view = buffer[:storm.steps]
        for s in range(len(names)):
            kernels.write_transposed_hyetograph(int(storm_index), int(placement_index), s, 1.0, view)
            pair_depths[s, p] = window_maximum(view, steps)
    depths = pair_depths[:, inverse.ravel()] * multipliers
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("wb") as handle:
        np.savez(handle, names=np.array(names), depths=depths, storm_indices=storms, placement_indices=placements,
                 critical_duration_hours=H.CRITICAL_DURATION_HOURS)
    print(json.dumps({"sub_basins": len(names), "events": int(storms.size), "pairs": int(pairs.shape[0]),
                      "seconds": round(time.perf_counter() - start, 1)}), flush=True)


if __name__ == "__main__":
    main()
