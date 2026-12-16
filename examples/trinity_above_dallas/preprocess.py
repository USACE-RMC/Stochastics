"""Preprocess the Trinity above-Dallas watershed against the Trinity SST catalog.

Subcommands, in the order the example runs them:

- ``coverage``  the catalog-coverage gate: the storm catalog was selected by the
  FULL-Trinity ranking, so every top above-Dallas storm must appear among its
  1,378 window starts (escalate when a top-50 storm is missing).
- ``pins``      one full catalog bind: fingerprint gate, the analyzer diagnostics
  (grid p_hit, exact C_geom sweep, valid placements), the pins record, and the
  assertion of every pin already frozen in ``dallas.toml``.
- ``products``  re-run the forcing products with the ceiling row of the C_geom pin
  and adopt the three scan products into ``records/`` (identity-gated);
  ``--pins-from-record`` reads the pin from ``records/trinity_dallas_pins.csv``
  instead of binding the catalog.
- ``calibrate`` exact enumeration of every (storm, placement) basin-average
  depth; anchor severities, per-anchor rates, the calibrated arrival rate, and
  the a-priori exceedance curve, all written to identity-gated records.
- ``all``       everything above with one bind shared by pins and calibrate.

The records are byte-stable: a rerun must reproduce every committed CSV exactly
or fail loudly (delete a record first only when its inputs changed on purpose).
Everything runs on ``stochastics`` alone, without .NET: the catalog binds with
``load_blob``, the staged geometry in ``gis/`` rasterizes with
``stochastics.geometry``, and the pins and the enumeration come from the pure
analyzer and response kernels.
"""

from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
import tomllib
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

EXAMPLE_DIR = Path(__file__).resolve().parent
RECORDS_DIR = EXAMPLE_DIR / "records"
GENERATOR = "trinity_above_dallas/preprocess.py"
MEMORY_GATE_GB = 40.0
COVERAGE_TIERS = (50, 100, 200, 459, 1000, 1378)


# ---------------------------------------------------------------------------
# Shared record helpers (the credible-range case-study conventions)
# ---------------------------------------------------------------------------

def gis_dir(cfg: dict) -> Path:
    """The staged geometry: ``gis`` under this example (``[paths] gis`` in ``dallas.toml``)."""
    return EXAMPLE_DIR / cfg["paths"]["gis"]


def load_config() -> dict:
    with open(EXAMPLE_DIR / "dallas.toml", "rb") as handle:
        return tomllib.load(handle)


def data_root(cfg: dict) -> Path:
    """Return the machine data root: the folder the environment variable names, else the default."""
    import os

    return Path(os.environ.get(cfg["paths"]["data_root_env"]) or cfg["paths"]["data_root_default"]).expanduser()


def read_commented_csv(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    """Read a product CSV, returning its ``#`` header lines and data rows."""
    header_lines: list[str] = []
    data_lines: list[str] = []
    with open(path, newline="", encoding="utf-8") as handle:
        for line in handle:
            if line.startswith("#"):
                header_lines.append(line.rstrip("\r\n"))
            else:
                data_lines.append(line)
    return header_lines, list(csv.DictReader(data_lines))


def render_csv(header_comment: list[str], columns: list[str], rows: list[tuple]) -> str:
    """Render a record CSV with repr-fidelity floats (round-trip exact)."""
    lines = [f"# {text}\n" for text in header_comment]
    lines.append(",".join(columns) + "\n")
    for row in rows:
        rendered = []
        for value in row:
            if isinstance(value, float):
                rendered.append(repr(value))
            elif isinstance(value, str) and ("," in value or '"' in value):
                rendered.append('"' + value.replace('"', '""') + '"')
            else:
                rendered.append(str(value))
        lines.append(",".join(rendered) + "\n")
    return "".join(lines)


def write_gated(path: Path, content: str) -> None:
    """Write a record, failing loudly if it would change a committed one."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        committed = path.read_text(encoding="utf-8").replace("\r\n", "\n")
        assert committed == content, (
            f"identity gate failed: regenerated {path.name} differs from the committed record; "
            "delete the file first if the inputs changed intentionally"
        )
        print(f"[gate] identity: {path.name} reproduced byte-for-byte")
    path.write_text(content, encoding="utf-8", newline="\n")


def weibull_anchor_depths(ams: np.ndarray, anchors_t: np.ndarray) -> np.ndarray:
    """Observed anchor depths at the requested return periods (Weibull positions).

    Ranked descending with plotting positions ``p_r = r / (n + 1)``; the depth at
    annual exceedance probability ``1/T`` interpolates linearly on the Gumbel
    reduced variate between the bracketing order statistics. Every requested T
    must lie strictly inside the plotting-position range.
    """
    sample = np.sort(np.asarray(ams, dtype=float))[::-1]
    n = len(sample)
    p = np.arange(1, n + 1) / (n + 1.0)
    y = -np.log(-np.log1p(-p))
    out = np.empty(len(anchors_t))
    for k, t in enumerate(np.asarray(anchors_t, dtype=float)):
        pt = 1.0 / t
        if not (p[0] < pt < p[-1]):
            raise ValueError(f"anchor T={t:g} (p={pt:g}) lies outside the plotting-position "
                             f"range [{p[0]:g}, {p[-1]:g}] of the {n}-year record")
        yt = -np.log(-np.log1p(-pt))
        out[k] = float(np.interp(yt, y[::-1], sample[::-1]))
    return out


def free_memory_gb() -> float:
    try:
        import psutil

        return psutil.virtual_memory().available / 2**30
    except ImportError:
        return float("inf")


# ---------------------------------------------------------------------------
# coverage
# ---------------------------------------------------------------------------

def run_coverage(cfg: dict) -> int:
    """The catalog-coverage gate, matched at EVENT level, not window-start equality.

    Both rankings pick their own daily 00Z start for the same meteorological
    event (the two kernels differ, so a storm's best 72-h window shifts), so a
    dallas-ranked event counts as covered when some catalog window start lies
    within a time tolerance. The gate requires the top 50 covered within 48 h
    and the top 100 within 72 h; deeper divergence is expected (small-footprint
    storms dilute on the full-Trinity kernel) and is absorbed by the arrival-rate
    calibration, with the offset-clipping caveat recorded here.
    """
    root = data_root(cfg)
    catalog_ranking = root / cfg["paths"]["catalog_ranking"]
    dallas_ranking = root / cfg["paths"]["work_dir"] / "ranked-storms.csv"
    for path in (catalog_ranking, dallas_ranking):
        if not path.is_file():
            print(f"MISSING {path}")
            return 1
    _, catalog_rows = read_commented_csv(catalog_ranking)
    catalog_rows = sorted(catalog_rows, key=lambda r: int(r["por_rank"]))[:1378]
    catalog_times = np.sort(np.array(
        [datetime.fromisoformat(row["storm_date"]).timestamp() for row in catalog_rows]))
    _, dallas_rows = read_commented_csv(dallas_ranking)
    dallas_rows = sorted(dallas_rows, key=lambda r: int(r["por_rank"]))
    dallas_times = np.array(
        [datetime.fromisoformat(row["storm_date"]).timestamp() for row in dallas_rows])

    insertion = np.searchsorted(catalog_times, dallas_times)
    offsets_h = np.full(len(dallas_times), np.inf)
    for shift in (-1, 0):
        neighbor = np.clip(insertion + shift, 0, len(catalog_times) - 1)
        offsets_h = np.minimum(offsets_h, np.abs(catalog_times[neighbor] - dallas_times))
    offsets_h /= 3600.0

    tolerances = (0.0, 24.0, 48.0, 72.0)
    tier_rows: list[tuple] = []
    for tolerance in tolerances:
        matched = offsets_h <= tolerance
        for tier in COVERAGE_TIERS:
            n = min(tier, len(dallas_rows))
            covered = int(matched[:n].sum())
            tier_rows.append((float(tolerance), n, covered, covered / n))
        misses = np.nonzero(~matched)[0]
        first_miss = int(misses[0]) + 1 if misses.size else len(dallas_rows) + 1
        print(f"[coverage] tol {tolerance:>2.0f} h: " + " ".join(
            f"top{n}:{c}/{n}" for t, n, c, _ in tier_rows[-len(COVERAGE_TIERS):]) +
            f"  first miss at rank {first_miss}")

    matched_48 = offsets_h <= 48.0
    matched_72 = offsets_h <= 72.0
    top50_ok = bool(matched_48[:50].all())
    top100_ok = bool(matched_72[:100].all())
    worst_offsets = [(int(k) + 1, dallas_rows[k]["storm_date"], float(dallas_rows[k]["mean"]),
                      float(offsets_h[k]))
                     for k in np.argsort(-offsets_h[:200])[:10]]

    header = [
        "trinity-dallas catalog-coverage gate (G8): above-Dallas ranking vs the catalog's 1,378 events",
        f"generated by {GENERATOR}",
        f"catalog ranking: {catalog_ranking.name} (top 1378 by por_rank, full-Trinity kernel)",
        f"above-Dallas ranking: {dallas_ranking.name} ({len(dallas_rows)} ranked windows)",
        "an event is covered when a catalog window start lies within the tolerance of its start",
        "caveat: an offset match delivers the event through a block cut for the full-Trinity",
        "kernel, so hours at the block edges can clip; deep-rank divergence (small-footprint",
        "storms) is absorbed by the arrival-rate calibration",
        f"gate: top 50 within 48 h ({'PASS' if top50_ok else 'FAIL'}); "
        f"top 100 within 72 h ({'PASS' if top100_ok else 'FAIL'})",
    ]
    rows: list[tuple] = [("coverage", tolerance, n, covered, fraction)
                         for tolerance, n, covered, fraction in tier_rows]
    rows += [("largest_offset_top200", rank, date, mean, offset)
             for rank, date, mean, offset in worst_offsets]
    write_gated(RECORDS_DIR / "trinity_dallas_coverage.csv", render_csv(
        header, ["row", "tolerance_h_or_rank", "n_or_date", "covered_or_mean_in",
                 "fraction_or_offset_h"], rows))

    if not (top50_ok and top100_ok):
        print("COVERAGE GATE FAILED: a top above-Dallas event has no catalog block within tolerance; "
              "escalate (fallback: rebuild the catalog on the union ranking).")
        return 1
    print("COVERAGE GATE PASSED (event-level: top 50 within 48 h, top 100 within 72 h)")
    return 0


# ---------------------------------------------------------------------------
# bind + pins
# ---------------------------------------------------------------------------

def bind_catalog(cfg: dict):
    """Full catalog bind + staged geometry -> (catalog, domain, watershed, region)."""
    free = free_memory_gb()
    if free < MEMORY_GATE_GB:
        raise MemoryError(f"only {free:.1f} GB free; the full Trinity bind needs about "
                          f"{MEMORY_GATE_GB:.0f} GB available (close other applications)")
    from stochastics.catalog.blob import load_blob
    from stochastics.catalog.readers import read_geojson_polygon
    from stochastics.geometry import rasterize, valid_placements

    root = data_root(cfg)
    gis = gis_dir(cfg)
    print(f"[bind] loading the Trinity catalog blob ({free:.1f} GB free) ...")
    catalog, _storms, data_valid = load_blob(root / cfg["paths"]["blob"])
    fingerprint = catalog.content_fingerprint
    expected = cfg["basin"]["expected_fingerprint"]
    assert fingerprint == expected, f"catalog fingerprint {fingerprint} != accepted pin {expected}"
    domain = rasterize(read_geojson_polygon(gis / "transposition-domain.geojson"), catalog.grid)
    watershed = rasterize(read_geojson_polygon(gis / "watershed-boundary.geojson"), catalog.grid)
    region = valid_placements(watershed, domain.restrict(data_valid))
    print(f"[bind] fingerprint {fingerprint[:8]}... ok, placements {region.count}")
    return catalog, domain, watershed, region


def read_pins_record() -> dict:
    """Read the frozen pins from ``records/trinity_dallas_pins.csv`` (the products step without a bind)."""
    _, rows = read_commented_csv(RECORDS_DIR / "trinity_dallas_pins.csv")
    pins = {row["key"]: row["value"] for row in rows}
    pins["c_geom_in"] = float(pins["c_geom_in"])
    return pins


def run_pins(cfg: dict, bound) -> dict:
    from stochastics.transposition.analyzer import compute_diagnostics, create_analyzer

    catalog, domain, watershed, region = bound
    analyzer = create_analyzer(catalog, watershed, domain, region,
                               seed=int(cfg["seeds"]["seed_verify"]))
    diagnostics = compute_diagnostics(analyzer)
    v1 = region.count
    counts = np.asarray(diagnostics["per_storm_valid_placement_counts"])
    assert counts.min() == counts.max() == v1, (
        f"per-storm valid placements are not uniform: {counts.min()}..{counts.max()} vs |V_1| {v1}"
    )
    pins = {
        "content_fingerprint": diagnostics["content_fingerprint"],
        "geometry_fingerprint": cfg["basin"]["geometry_fingerprint"],
        "p_hit_grid": float(diagnostics["p_hit_geometric"]),
        "p_hit_exact_polygon": float(cfg["basin"]["expected_p_hit"]),
        "c_geom_in": float(diagnostics["c_geom"]),
        "c_geom_storm": int(diagnostics["c_geom_storm"]),
        "c_geom_placement": int(diagnostics["c_geom_placement"]),
        "v1_placements": v1,
        "storm_count": int(diagnostics["storm_count"]),
        "arrival_rate_per_year": float(diagnostics["arrival_rate"]),
        "record_years": float(diagnostics["record_years"]),
        "point_depth_max_in": float(diagnostics["point_depth_max"]),
        "t_cap_point_years": float(diagnostics["t_cap_point"]),
        "aep_min_point": float(diagnostics["aep_min_point"]),
        "domain_area_m2": float(diagnostics["domain_area"]),
        "basin_area_m2": float(diagnostics["basin_area"]),
    }
    gap = abs(pins["p_hit_grid"] - pins["p_hit_exact_polygon"]) / pins["p_hit_exact_polygon"]
    pins["p_hit_fraction_rel_gap"] = gap
    print(f"[pins] grid p_hit {pins['p_hit_grid']:.12f} vs polygon {pins['p_hit_exact_polygon']:.12f} "
          f"(rel gap {gap:.3e}); C_geom {pins['c_geom_in']:.6f} in; |V_1| {v1}")

    basin_cfg = cfg["basin"]
    for key, pin_name, tolerance in (
        ("expected_p_hit_fraction", "p_hit_grid", 0.0),
        ("expected_c_geom_in", "c_geom_in", 0.0),
        ("expected_v1_placements", "v1_placements", 0.0),
    ):
        if key in basin_cfg:
            frozen = basin_cfg[key]
            measured = pins[pin_name]
            assert measured == frozen, f"{key} pin {frozen!r} != measured {measured!r}"
            print(f"[gate] pin {key} reproduced exactly")
        else:
            print(f"[freeze] {key} = {pins[pin_name]!r}  (add to dallas.toml)")

    header = [
        "trinity-dallas catalog pins: frozen at the first full bind of the Trinity catalog",
        f"generated by {GENERATOR}",
        "p_hit_grid is the catalog-grid mask ratio; p_hit_exact_polygon is the staged-geometry ratio",
    ]
    rows = [(key, value) for key, value in pins.items()]
    write_gated(RECORDS_DIR / "trinity_dallas_pins.csv", render_csv(header, ["key", "value"], rows))
    return pins


# ---------------------------------------------------------------------------
# products adoption
# ---------------------------------------------------------------------------

def run_products(cfg: dict, pins: dict) -> int:
    root = data_root(cfg)
    work = root / cfg["paths"]["work_dir"]
    scan_report = json.loads((work / "scan.json").read_text())["result"]
    rank_report = json.loads((work / "rank.json").read_text())["result"]
    ranked_top = min(1378, int(rank_report["rows_ranked"]))
    out_dir = work / "products-ceiling"
    command = [
        sys.executable, "-m", "stochastics.gridded", "products",
        "--geometry", str(root / cfg["paths"]["work_dir"] / "trinity-dallas.geometry"),
        "--candidates", scan_report["candidates_parquet"],
        "--work-dir", scan_report["work_dir"],
        "--slug", "trinity-dallas",
        "--generator", "stochastics-forcing 0.1.0 (workspace cp314, source 29017ac)",
        "--out", str(out_dir),
        "--cache-dir", str(root / "cache"),
        "--storm-stats", str(work / "storm-stats.csv"),
        "--ranked-storms", str(work / "ranked-storms.csv"),
        "--ranked-top", str(ranked_top),
        "--reference-c-geom", repr(pins["c_geom_in"]),
        "--reference-c-geom-detail", "4-km area-fraction sweep (trinity-dallas pins)",
    ]
    print("[products] re-running with the reference ceiling row ...")
    completed = subprocess.run(command, capture_output=True, text=True)
    if completed.returncode != 0:
        print(completed.stdout[-2000:])
        print(completed.stderr[-2000:])
        return completed.returncode
    for name in ("observed_ams_trinity-dallas.csv", "transposed_max_trinity-dallas.csv"):
        chain_bytes = (work / "products" / name).read_bytes()
        ceiling_bytes = (out_dir / name).read_bytes()
        assert chain_bytes == ceiling_bytes, f"products identity failed: {name} differs between products runs"
        print(f"[gate] products identity: {name} byte-identical across products runs")
    for name in ("observed_ams_trinity-dallas.csv", "transposed_max_trinity-dallas.csv",
                 "scan_crosscheck_trinity-dallas.csv"):
        content = (out_dir / name).read_text(encoding="utf-8").replace("\r\n", "\n")
        write_gated(RECORDS_DIR / name, content)
    return 0


# ---------------------------------------------------------------------------
# calibrate
# ---------------------------------------------------------------------------

def run_calibrate(cfg: dict, bound, pins: dict) -> int:
    from stochastics.transposition import enumeration
    from stochastics.transposition.kernels import ResponseKernels

    catalog, _domain, watershed, region = bound
    ams_path = RECORDS_DIR / "observed_ams_trinity-dallas.csv"
    _, ams_rows = read_commented_csv(ams_path)
    ams = np.array([float(row["ams_in"]) for row in ams_rows])
    anchors_t = np.array(cfg["calibration"]["anchors_t"], dtype=float)
    diagnostic_t = np.array(cfg["calibration"].get("diagnostic_anchors_t", []), dtype=float)
    all_t = np.concatenate([anchors_t, diagnostic_t])
    anchor_depths = weibull_anchor_depths(ams, all_t)

    print(f"[enumerate] sweeping every (storm, placement) pair "
          f"({pins['storm_count']} x {pins['v1_placements']} = "
          f"{pins['storm_count'] * pins['v1_placements']:,}) ...")
    started = datetime.now(timezone.utc)
    kernels = ResponseKernels(catalog, watershed, region).prepare()
    depth_arrays, placement_arrays = enumeration.enumerate_depths(kernels)
    elapsed = (datetime.now(timezone.utc) - started).total_seconds()
    counts = np.array([len(p) for p in placement_arrays])
    del placement_arrays
    assert counts.min() == counts.max() == pins["v1_placements"], "non-uniform |V_j| in enumeration"
    best = np.array([float(np.max(values)) for values in depth_arrays])
    enumerated_best = float(np.max(best))
    assert enumerated_best == pins["c_geom_in"], (
        f"enumerated maximum {enumerated_best!r} != C_geom pin {pins['c_geom_in']!r}"
    )
    print(f"[enumerate] {int(counts.sum()):,} kernel calls in {elapsed:.1f} s; "
          f"max depth == C_geom bitwise")

    weights = enumeration.pair_weights(counts)
    structural_mass = float(np.sum(weights * counts))
    assert abs(structural_mass - 1.0) <= 1e-12, (
        f"per-storm weight structure sums to {structural_mass!r}, not 1"
    )
    z_desc, cumw = enumeration.pooled_exceedance(depth_arrays, weights)
    total_mass = float(cumw[-1])
    pair_count = int(counts.sum())
    mass_tolerance = max(1e-12, pair_count * float(np.finfo(float).eps))
    assert abs(total_mass - 1.0) <= mass_tolerance, (
        f"pooled pair mass sums to {total_mass!r}; the {pair_count}-term accumulation "
        f"bound allows {mass_tolerance:.3e}"
    )
    print(f"[gate] pair mass: structural 1{structural_mass - 1.0:+.1e}, pooled "
          f"1{total_mass - 1.0:+.1e} within the {pair_count}-term bound {mass_tolerance:.3e}")

    severities = enumeration.step_exceedance(z_desc, cumw, anchor_depths)
    rates = -np.log1p(-1.0 / all_t) / severities
    in_set = np.concatenate([np.ones(len(anchors_t), bool), np.zeros(len(diagnostic_t), bool)])
    lambda_hat = float(np.median(rates[in_set]))
    catalog_rate = pins["arrival_rate_per_year"]
    spread = float(np.log(np.max(rates[in_set]) / np.min(rates[in_set])))
    for t, depth, severity, rate in zip(all_t, anchor_depths, severities, rates):
        print(f"[anchor] T={t:g}: Q={depth:.6f} in, S={severity:.10f}, lambda_T={rate:.6f}/yr")
    print(f"[calibrate] lambda_hat = {lambda_hat:.6f}/yr (median of {int(in_set.sum())} anchors) "
          f"vs catalog rate {catalog_rate:.6f}; log-spread {spread:.4f}")
    assert lambda_hat <= catalog_rate, (
        f"lambda_hat {lambda_hat:.4f} exceeds the catalog rate {catalog_rate:.4f}: "
        "calibrate downward only"
    )

    header = [
        "trinity-dallas arrival-rate calibration (G6): exact severities from the enumerated pair measure",
        f"generated by {GENERATOR}",
        f"observed AMS record: {len(ams)} years from {ams_path.name}",
        f"lambda_hat_per_year: {lambda_hat!r} (median over the in-set anchors)",
        f"catalog_rate_per_year: {catalog_rate!r}",
        f"anchor_rate_log_spread: {spread!r}",
        f"catalog_fingerprint: {pins['content_fingerprint']}",
        f"geometry_fingerprint: {pins['geometry_fingerprint']}",
    ]
    rows = [(float(t), float(q), float(s), float(r), bool(flag))
            for t, q, s, r, flag in zip(all_t, anchor_depths, severities, rates, in_set)]
    write_gated(RECORDS_DIR / "trinity_dallas_calibration.csv", render_csv(
        header, ["anchor_t_years", "anchor_depth_in", "severity", "lambda_t_per_year",
                 "in_calibration_set"], rows))

    apriori = cfg["apriori"]
    grid = enumeration.select_depth_grid(z_desc, cumw, int(apriori["top_rungs"]),
                                         int(apriori["shallow_nodes"]), float(apriori["s_limit"]))
    grid_s = enumeration.step_exceedance(z_desc, cumw, grid)
    aep_catalog = 1.0 - np.exp(-catalog_rate * grid_s)
    aep_calibrated = 1.0 - np.exp(-lambda_hat * grid_s)
    header = [
        "trinity-dallas a-priori exceedance curve (G7): enumerated pair measure, no Monte Carlo",
        f"generated by {GENERATOR}",
        f"pairs: {int(counts.sum())} = {pins['storm_count']} storms x {pins['v1_placements']} placements",
        f"grid: {int(apriori['top_rungs'])} exact deep rungs + {int(apriori['shallow_nodes'])} "
        f"log-spaced nodes to S = {float(apriori['s_limit'])!r}, snapped to enumerated depths",
        f"lambda_catalog_per_year: {catalog_rate!r}; lambda_hat_per_year: {lambda_hat!r}",
        f"catalog_fingerprint: {pins['content_fingerprint']}",
        f"geometry_fingerprint: {pins['geometry_fingerprint']}",
    ]
    rows = [(float(z), float(s), float(ac), float(al))
            for z, s, ac, al in zip(grid, grid_s, aep_catalog, aep_calibrated)]
    write_gated(RECORDS_DIR / "trinity_dallas_apriori_curve.csv", render_csv(
        header, ["depth_in", "severity", "aep_annual_catalog", "aep_annual_calibrated"], rows))

    import stochastics

    run_config = [
        ("slug", cfg["basin"]["slug"]),
        ("generated_utc", started.strftime("%Y-%m-%dT%H:%M:%SZ")),
        ("generator", GENERATOR),
        ("stochastics_version", stochastics.__version__),
        ("catalog_fingerprint", pins["content_fingerprint"]),
        ("geometry_fingerprint", pins["geometry_fingerprint"]),
        ("catalog_rate_per_year", float(catalog_rate)),
        ("lambda_hat_per_year", float(lambda_hat)),
        ("anchors_t", " ".join(f"{t:g}" for t in anchors_t)),
        ("diagnostic_anchors_t", " ".join(f"{t:g}" for t in diagnostic_t)),
        ("v1_placements", pins["v1_placements"]),
        ("storm_count", pins["storm_count"]),
        ("p_hit_grid", float(pins["p_hit_grid"])),
        ("c_geom_in", float(pins["c_geom_in"])),
        ("enumeration_seconds", float(elapsed)),
        ("seed_master", int(cfg["seeds"]["master"])),
        ("seed_scope", cfg["seeds"]["scope"]),
        ("seed_verify", int(cfg["seeds"]["seed_verify"])),
        ("seed_uniform", int(cfg["seeds"]["seed_uniform"])),
        ("seed_bootstrap", int(cfg["seeds"]["seed_bootstrap"])),
        ("seed_importance", int(cfg["seeds"]["seed_importance"])),
    ]
    header = [
        "trinity-dallas preprocessing run configuration",
        f"generated by {GENERATOR}",
        "run timing is printed by the producing run and kept out of the identity-gated record",
    ]
    volatile = {"generated_utc", "enumeration_seconds"}
    stable_rows = [(key, value) for key, value in run_config if key not in volatile]
    write_gated(RECORDS_DIR / "trinity_dallas_run_config.csv",
                render_csv(header, ["key", "value"], stable_rows))
    for key, value in run_config:
        if key in volatile:
            print(f"[run] {key} = {value}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("command", choices=("coverage", "pins", "products", "calibrate", "all"))
    parser.add_argument("--pins-from-record", action="store_true",
                        help="products: read the C_geom pin from records/trinity_dallas_pins.csv instead of binding")
    args = parser.parse_args(argv)
    cfg = load_config()

    if args.command == "coverage":
        return run_coverage(cfg)
    if args.command == "pins":
        return 0 if run_pins(cfg, bind_catalog(cfg)) else 1
    if args.command == "products":
        if args.pins_from_record:
            return run_products(cfg, read_pins_record())
        bound = bind_catalog(cfg)
        return run_products(cfg, run_pins(cfg, bound))
    if args.command == "calibrate":
        bound = bind_catalog(cfg)
        pins = run_pins(cfg, bound)
        return run_calibrate(cfg, bound, pins)
    status = run_coverage(cfg)
    if status:
        return status
    bound = bind_catalog(cfg)
    pins = run_pins(cfg, bound)
    status = run_products(cfg, pins)
    if status:
        return status
    return run_calibrate(cfg, bound, pins)


if __name__ == "__main__":
    raise SystemExit(main())
