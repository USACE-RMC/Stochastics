"""Derive, cross-validate and test the initial-condition resampling window of a study, in one command.

Runs the three parts of the initial-condition window review (``docs/technical-reference/initial-condition-window.md``) on a state record and a
storm catalog:

- **A** ``stochastics.recipe.seasonal_window.derive_seasonal_kernel_window``: the seasonal-gradient half-width w(d)
  (the sampler's default: the deficit and baseflow indices, mean gradient plus spread curvature, K = 4 for the mean
  and K = 2 for the variance), with the mean K = 5 and 6, variance K = 4, epsilon and mean-gradient-only
  sensitivities, and with ``--pool-index`` a window that adds the pool index (a sensitivity: pools take no part in
  the default window);
- **B** ``stochastics.recipe.ic_diagnostics.cross_validate_window``: leave-one-year-out CRPS per index and season
  block over w = 7..45 days (the pool index too with ``--pool-index``);
- **D** ``stochastics.recipe.ic_diagnostics.antecedent_dependence_test``: Kendall's tau of each catalog storm's
  source basin-average depth (the blob header; no block is read) against the own-year antecedent wetness.

Usage::

    python scripts/ic_window/run_ic_window.py --state-record <study>.state-record.csv \
        --catalog <study>.catalog --basin <model>.basin --out <output directory>

``--basin`` (optional) weights each sub-basin's deficit and baseflow by its HEC-HMS ``Area``. ``--pool-index`` adds
the pool-index sensitivity (pools weighted equally); with ``--basin`` and ``--storage-tables`` too, each reservoir's
pool in that sensitivity is weighted by its storage between its normal pool and its top of dam:
the normal pool is the basin file's ``Initial Elevation``, the top of dam its ``Dam Top`` block's ``Top Elevation``
(the elevation-storage table's highest elevation where the reservoir has no dam top), and the storages are read by
linear interpolation in ``elevation_storage__<table>.csv`` (``x`` elevation, ``y`` storage; ``<table>`` the basin's
``Elevation-Storage Table`` name in lower case, runs of other characters as ``_``). ``pool_weights.csv`` states the
source of every weight. Rerunning after the state record is regenerated rewrites every output.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import platform
import re
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np

from stochastics.catalog.blob import read_blob_header
from stochastics.recipe.ic_diagnostics import SEASON_BLOCKS, antecedent_dependence_test, cross_validate_window
from stochastics.recipe.seasonal_window import (
    DAYS,
    INDEX_GROUPS,
    SENSITIVITY_HARMONICS,
    day_keys,
    day_statistics,
    derive_seasonal_kernel_window,
    fit_harmonics,
    wetness_indices,
)
from stochastics.records.states import read_state_record

_MONTH_STARTS = (0, 31, 59, 90, 120, 151, 181, 212, 243, 273, 304, 334, 365)
_MONTHS = ("Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec")


def basin_areas(path: Path) -> dict[str, float]:
    """Return ``{sub-basin name: Area}`` of a HEC-HMS ``.basin`` file."""
    areas, current = {}, None
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        match = re.match(r"^Subbasin:\s*(.+?)\s*$", line)
        if match:
            current = match.group(1)
            continue
        if line.startswith("End:"):
            current = None
            continue
        match = re.match(r"^\s+Area:\s*([-+0-9.eE]+)\s*$", line)
        if current is not None and match:
            areas[current] = float(match.group(1))
    return areas


def basin_reservoirs(path: Path) -> dict[str, dict[str, object]]:
    """Return ``{reservoir: {"initial_elevation", "storage_table", "dam_top"}}`` of a HEC-HMS ``.basin`` file."""
    out: dict[str, dict[str, object]] = {}
    current, in_dam_top = None, False
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        match = re.match(r"^Reservoir:\s*(.+?)\s*$", line)
        if match:
            current, in_dam_top = match.group(1), False
            out[current] = {"initial_elevation": None, "storage_table": None, "dam_top": None}
            continue
        if line.startswith("End:"):
            current = None
            continue
        if current is None:
            continue
        text = line.strip()
        if text.startswith("Dam Top:"):
            in_dam_top = True
        elif text.startswith("End Dam Top:"):
            in_dam_top = False
        elif text.startswith("Initial Elevation:"):
            out[current]["initial_elevation"] = float(text.split(":", 1)[1])
        elif text.startswith("Elevation-Storage Table:"):
            out[current]["storage_table"] = text.split(":", 1)[1].strip()
        elif in_dam_top and text.startswith("Top Elevation:"):
            out[current]["dam_top"] = float(text.split(":", 1)[1])
    return out


def _read_table(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Return the ``x`` and ``y`` columns of a paired-data CSV (``#`` provenance lines skipped)."""
    rows = [line for line in path.read_text(encoding="utf-8").splitlines() if line and not line.startswith("#")]
    reader = csv.DictReader(rows)
    pairs = [(float(row["x"]), float(row["y"])) for row in reader]
    return np.array([x for x, _ in pairs]), np.array([y for _, y in pairs])


def pool_storage_weights(record, basin: Path, tables: Path) -> tuple[dict[str, float], list[dict[str, object]]]:
    """Weight each pool column by its reservoir's storage between normal pool and top of dam; return the sources."""
    reservoirs = basin_reservoirs(basin)
    weights, sources = {}, []
    for column in record.columns:
        if column.kind != "record":
            continue
        entry = reservoirs.get(column.element_name)
        if entry is None or entry["initial_elevation"] is None or entry["storage_table"] is None:
            raise ValueError(f"The basin file holds no Initial Elevation and storage table for {column.element_name!r}.")
        slug = re.sub(r"[^a-z0-9]+", "_", str(entry["storage_table"]).lower()).strip("_")
        table = tables / f"elevation_storage__{slug}.csv"
        elevation, storage = _read_table(table)
        normal = float(entry["initial_elevation"])
        top = entry["dam_top"]
        top_source = "basin Dam Top: Top Elevation"
        if top is None:
            top, top_source = float(elevation[-1]), "elevation-storage table's highest elevation (no Dam Top block)"
        if not elevation[0] <= normal < top <= elevation[-1]:
            raise ValueError(f"{column.element_name}: normal pool {normal} and top {top} do not lie in the table "
                             f"[{elevation[0]}, {elevation[-1]}].")
        s_normal, s_top = (float(v) for v in np.interp([normal, top], elevation, storage))
        weights[column.name] = s_top - s_normal
        sources.append({"column": column.name, "reservoir": column.element_name,
                        "storage_table": table.name, "normal_pool_ft": normal,
                        "normal_pool_source": "basin Initial Elevation", "top_ft": float(top), "top_source": top_source,
                        "storage_normal_acft": s_normal, "storage_top_acft": s_top, "weight_acft": s_top - s_normal})
    return weights, sources


def column_weights(record, areas: dict[str, float]) -> dict[str, float]:
    """Weight each deficit and baseflow column by its sub-basin's area (1 when unknown)."""
    return {column.name: areas.get(column.element_name, 1.0) for column in record.columns
            if column.kind == "initial-condition"}


def mean_gradient_only(record, window) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """The 1.0 rule's w(d) (mean gradient only; the window's groups, K, clamp and smoothing) and each curvature share."""
    harmonics = window.harmonic_setting
    epsilon = window.epsilon
    indices = wetness_indices(record, window.weights, window.groups)
    keys = day_keys(record.calendar_ticks)
    days = np.arange(DAYS, dtype=np.float64)
    raw, share = [], {}
    for group, index in indices.items():
        means, variances, _ = day_statistics(index, keys)
        slope = fit_harmonics(means, harmonics).derivative(days)
        variance_fit = fit_harmonics(variances, window.variance_harmonic_setting)
        v = variance_fit.value(days)
        curvature = np.abs(variance_fit.second_derivative(days)) / 2.0
        with np.errstate(divide="ignore", invalid="ignore"):
            raw.append(np.where(slope != 0.0, math.sqrt(3.0 * epsilon) * np.sqrt(np.maximum(v, 0.0)) / np.abs(slope),
                                np.inf))
            share[group] = curvature / (slope * slope + curvature)
    clamped = np.clip(np.min(np.vstack(raw), axis=0), window.w_min, window.w_max)
    half = window.smoothing_days // 2
    smoothed = np.array([math.fsum(clamped[np.arange(d - half, d + half + 1) % DAYS].tolist()) / (2 * half + 1)
                         for d in range(DAYS)])
    return np.round(np.clip(smoothed, window.w_min, window.w_max) * 1000.0) / 1000.0, share


def _fmt(value: float) -> str:
    """Shortest round-trip text (``inf`` for an unbounded half-width)."""
    return "inf" if math.isinf(value) else repr(float(value))


def _month_summary(values: np.ndarray) -> list[dict[str, float]]:
    """Mean, minimum and maximum of a 365-day series per calendar month."""
    rows = []
    for m in range(12):
        part = values[_MONTH_STARTS[m]:_MONTH_STARTS[m + 1]]
        rows.append({"month": _MONTHS[m], "mean": float(np.mean(part)), "min": float(np.min(part)),
                     "max": float(np.max(part))})
    return rows


def main(argv: list[str] | None = None) -> int:
    """Run A, B and D and write the outputs."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--state-record", type=Path, required=True)
    parser.add_argument("--catalog", type=Path, required=True)
    parser.add_argument("--basin", type=Path)
    parser.add_argument("--storage-tables", type=Path)
    parser.add_argument("--pool-index", action="store_true",
                        help="add the pool-index sensitivity (pools take no part in the default window)")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--epsilon", type=float, default=0.05)
    parser.add_argument("--permutations", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args(argv)
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    timings: dict[str, float] = {}

    start = time.perf_counter()
    record = read_state_record(args.state_record)
    timings["read_state_record_s"] = time.perf_counter() - start
    areas = basin_areas(args.basin) if args.basin else {}
    weights = column_weights(record, areas)
    source = f"sub-basins: HEC-HMS Area ({args.basin.name})" if args.basin else "equal"

    start = time.perf_counter()
    window = derive_seasonal_kernel_window(record, epsilon=args.epsilon, weights=weights, weights_source=source)
    timings["A_derive_window_s"] = time.perf_counter() - start
    start = time.perf_counter()
    sensitivity = {f"K{k}": derive_seasonal_kernel_window(record, epsilon=args.epsilon, harmonics=k, weights=weights,
                                                          weights_source=source) for k in SENSITIVITY_HARMONICS}
    sensitivity["Kv4"] = derive_seasonal_kernel_window(record, epsilon=args.epsilon, variance_harmonics=4,
                                                       weights=weights, weights_source=source)
    sensitivity.update({f"eps{e}": derive_seasonal_kernel_window(record, epsilon=e, weights=weights,
                                                                 weights_source=source) for e in (0.025, 0.1)})
    timings["A_sensitivity_s"] = time.perf_counter() - start
    pool_sources: list[dict[str, object]] = []
    if args.pool_index:
        start = time.perf_counter()
        pool_weights, pool_source = dict(weights), f"{source}; pools: equal"
        if args.basin and args.storage_tables:
            pools, pool_sources = pool_storage_weights(record, args.basin, args.storage_tables)
            pool_weights.update(pools)
            pool_source = (f"{source}; pools: storage between normal pool (Initial Elevation) and top of dam (Dam Top "
                           f"Top Elevation, else the table top), linear in the elevation-storage tables of "
                           f"{args.storage_tables.name}")
            with (out / "pool_weights.csv").open("w", newline="", encoding="utf-8") as handle:
                writer = csv.DictWriter(handle, fieldnames=list(pool_sources[0]), lineterminator="\n")
                writer.writeheader()
                writer.writerows(pool_sources)
        sensitivity["with_pool"] = derive_seasonal_kernel_window(record, epsilon=args.epsilon, weights=pool_weights,
                                                                 weights_source=pool_source, groups=INDEX_GROUPS)
        timings["A_pool_sensitivity_s"] = time.perf_counter() - start
    start = time.perf_counter()
    mean_only, curvature_share = mean_gradient_only(record, window)
    timings["A_mean_gradient_only_s"] = time.perf_counter() - start
    start = time.perf_counter()
    table = window.offset_probabilities()
    timings["A_offset_table_s"] = time.perf_counter() - start

    groups = list(window.raw_half_widths)
    with (out / "w_table.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(["day_key", "date", "w_days", "h_days", "governing", *[f"w_raw_{g}" for g in groups],
                         *[f"curvature_share_{g}" for g in groups], *[f"w_{name}" for name in sensitivity],
                         "w_mean_gradient_only"])
        for d in range(DAYS):
            label = (datetime(2001, 1, 1) + timedelta(days=d)).strftime("%m-%d")
            writer.writerow([d, label, _fmt(window.half_widths[d]), _fmt(window.bandwidths[d]), window.governing[d],
                             *[_fmt(window.raw_half_widths[g][d]) for g in groups],
                             *[_fmt(curvature_share[g][d]) for g in groups],
                             *[_fmt(variant.half_widths[d]) for variant in sensitivity.values()], _fmt(mean_only[d])])
    months = _month_summary(window.half_widths)
    governing_by_month = []
    for m in range(12):
        part = window.governing[_MONTH_STARTS[m]:_MONTH_STARTS[m + 1]]
        counts_m = {g: part.count(g) for g in groups}
        lead = max(counts_m, key=counts_m.get)
        share = float(np.mean(curvature_share[lead][_MONTH_STARTS[m]:_MONTH_STARTS[m + 1]][
            np.array([g == lead for g in part])]))
        governing_by_month.append({"month": _MONTHS[m], "governing": lead, "days": counts_m[lead],
                                   "counts": counts_m, "curvature_share": share})
    with (out / "w_by_month.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(["month", "w_mean", "w_min", "w_max", "governing", "governing_days",
                         "governing_curvature_share", *[f"w_mean_{name}" for name in sensitivity],
                         "w_mean_mean_gradient_only"])
        variant_months = {name: _month_summary(variant.half_widths) for name, variant in sensitivity.items()}
        mean_only_months = _month_summary(mean_only)
        for m, row in enumerate(months):
            lead = governing_by_month[m]
            writer.writerow([row["month"], f"{row['mean']:.2f}", f"{row['min']:.2f}", f"{row['max']:.2f}",
                             lead["governing"], lead["days"], f"{lead['curvature_share']:.3f}",
                             *[f"{variant_months[name][m]['mean']:.2f}" for name in sensitivity],
                             f"{mean_only_months[m]['mean']:.2f}"])
    (out / "window.json").write_text(json.dumps(window.to_document(), indent=1) + "\n", encoding="utf-8", newline="\n")

    start = time.perf_counter()
    cv = cross_validate_window(record, window=window)
    timings["B_cross_validation_s"] = time.perf_counter() - start
    cv_pool = None
    if "with_pool" in sensitivity:
        start = time.perf_counter()
        cv_pool = cross_validate_window(record, window=sensitivity["with_pool"], groups=("pool",))
        timings["B_cross_validation_pool_s"] = time.perf_counter() - start
        with (out / "cv_table_pool.csv").open("w", newline="", encoding="utf-8") as handle:
            rows = cv_pool.table()
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
    with (out / "cv_table.csv").open("w", newline="", encoding="utf-8") as handle:
        rows = cv.table()
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    with (out / "cv_curves.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(["index", "block", *[f"w{int(w)}" for w in cv.half_widths]])
        for (group, block), curve in cv.scores.items():
            writer.writerow([group, block, *[repr(float(v)) for v in curve]])

    start = time.perf_counter()
    header = read_blob_header(args.catalog)
    dates = [storm.storm_date for storm in header.storms]
    depths = [storm.source_basin_average_depth for storm in header.storms]
    timings["D_read_catalog_header_s"] = time.perf_counter() - start
    dependence = {}
    for group in groups + (["pool"] if args.pool_index else []):
        start = time.perf_counter()
        result = antecedent_dependence_test(dates, depths, record, index=group, permutations=args.permutations,
                                            master_seed=args.seed, weights=weights)  # pools weigh 1 here
        timings[f"D_dependence_{group}_s"] = time.perf_counter() - start
        dependence[group] = result.to_document()
    (out / "dependence.json").write_text(json.dumps(dependence, indent=1) + "\n", encoding="utf-8", newline="\n")

    run = {"state_record": str(args.state_record), "state_record_fingerprint": record.fingerprint,
           "catalog": str(args.catalog), "catalog_storms": len(dates), "basin": str(args.basin) if args.basin else None,
           "weighted_columns": sum(1 for v in weights.values() if v != 1.0), "weights_source": source,
           "pool_weights": pool_sources, "window_fingerprint": window.fingerprint,
           "epsilon": args.epsilon, "harmonics": window.harmonics, "groups": list(window.groups),
           "window_format": window.to_document()["format"], "pool_index_sensitivity": bool(args.pool_index),
           "permutations": args.permutations,
           "seed": args.seed, "offset_table_shape": list(table.shape), "timings": timings,
           "python": sys.version.split()[0], "platform": platform.platform(),
           "generated": datetime.now().isoformat(timespec="seconds")}
    (out / "run.json").write_text(json.dumps(run, indent=1) + "\n", encoding="utf-8", newline="\n")

    lines = ["# Initial-condition window: Proposals A, B and D", "",
             f"State record `{args.state_record.name}` (fingerprint `{record.fingerprint[:12]}`, {record.calendar_ticks.size}"
             f" days, {len(record.columns)} columns; provisional). Window fingerprint `{window.fingerprint[:12]}`, "
             f"epsilon {args.epsilon}, harmonic counts K = {window.harmonic_setting} (mean) and "
             f"{window.variance_harmonic_setting} (variance), indices {', '.join(window.groups)}. Weights: {source}.",
             "",
             "## A: w(d) by month (days; h = 1.29 w)", "",
             "Mean, min and max of w(d) (mean gradient plus spread curvature; deficit and baseflow indices; K = 4 "
             "mean, K = 2 variance); the governing index (most days of the month) and the curvature's share of its "
             "G^2 there; the sensitivities' monthly means (K5, K6: mean K; Kv4: variance K = 4"
             + ("; with_pool: the pool index added" if args.pool_index else "")
             + "); and the mean-gradient-only rule at the same K.", "",
             "| month | mean | min | max | governing (days) | curvature share | "
             + " | ".join(sensitivity) + " | mean-gradient only |",
             "|---|---|---|---|---|---|" + "---|" * (len(sensitivity) + 1)]
    for m, row in enumerate(months):
        lead = governing_by_month[m]
        lines.append(f"| {row['month']} | {row['mean']:.1f} | {row['min']:.1f} | {row['max']:.1f} | "
                     f"{lead['governing']} ({lead['days']}) | {lead['curvature_share']:.2f} | " + " | ".join(
                         f"{variant_months[name][m]['mean']:.1f}" for name in sensitivity)
                     + f" | {mean_only_months[m]['mean']:.1f} |")
    counts = {g: window.governing.count(g) for g in groups}
    lines += ["", f"Governing index (days of 365): {counts}.", ""]
    if pool_sources:
        lines += ["## Pool weights (acre-feet between normal pool and top of dam)", "",
                  "| reservoir | table | normal pool (ft) | top (ft) | top source | weight (ac-ft) |",
                  "|---|---|---|---|---|---|"]
        for entry in pool_sources:
            lines.append(f"| {entry['reservoir']} | {entry['storage_table']} | {entry['normal_pool_ft']} | "
                         f"{entry['top_ft']} | {entry['top_source']} | {entry['weight_acft']:.0f} |")
        lines.append("")
    lines += ["## B: leave-one-year-out CRPS optimum", "",
              "| index | block | w_cv | A's w median (min-max) | CRPS at w_cv | CRPS at A | epsilon_cv |",
              "|---|---|---|---|---|---|---|"]
    for row in cv.table():
        lines.append(f"| {row['index']} | {row['block']} | {row['w_cv']:.0f} | {row['w_window_median']:.1f} "
                     f"({row['w_window_min']:.1f}-{row['w_window_max']:.1f}) | {row['crps_cv']:.4f} | "
                     f"{row['crps_at_window']:.4f} | {row['epsilon_cv']:.3f} |")
    lines += ["", f"Recommended epsilon calibration (median over interior index-blocks): {cv.recommended_epsilon:.3f}."]
    if cv_pool is not None:
        lines += ["", "Pool index (sensitivity; the with_pool window's w):", "",
                  "| block | w_cv | with_pool w median | CRPS at w_cv | CRPS at with_pool w |", "|---|---|---|---|---|"]
        for row in cv_pool.table():
            lines.append(f"| {row['block']} | {row['w_cv']:.0f} | {row['w_window_median']:.1f} | "
                         f"{row['crps_cv']:.4f} | {row['crps_at_window']:.4f} |")
    lines += ["", "## D: storm depth vs own-year antecedent wetness (Kendall tau-b)", "",
              "| index | storms | tau | null mean | null 95 % band | p | " + " | ".join(SEASON_BLOCKS) + " |",
              "|---|---|---|---|---|---|" + "---|" * len(SEASON_BLOCKS)]
    for group, doc in dependence.items():
        blocks = " | ".join(f"{doc['blocks'][b]['tau']:+.3f} (p {doc['blocks'][b]['p_value']:.3f})"
                            if b in doc["blocks"] else "-" for b in SEASON_BLOCKS)
        lines.append(f"| {group} | {doc['storms']} | {doc['tau']:+.4f} | {doc['null_mean']:+.4f} | "
                     f"[{doc['null_band'][0]:+.4f}, {doc['null_band'][1]:+.4f}] | {doc['p_value']:.4f} | {blocks} |")
    lines += ["", f"Recommendation (deficit index): {dependence['deficit']['recommendation'] if 'deficit' in dependence else '-'}",
              "", "## Timings (s)", "", *[f"- {k}: {v:.2f}" for k, v in timings.items()], ""]
    (out / "summary.md").write_text("\n".join(lines), encoding="utf-8", newline="\n")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
