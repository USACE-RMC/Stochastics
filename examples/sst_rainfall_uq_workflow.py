"""Construct a small synthetic rainfall/UQ product, export it, and reload it.

Run with --mode synthetic --output NEW_DIRECTORY. Synthetic geometry and complete
years are labelled inputs, never substitutes for a real catalog's observation
history. The product is built with the pure-Python ``stochastics`` catalog,
kernels and uncertainty ports (no .NET runtime); --reload PRODUCT --sha256 DIGEST
uses only NumPy and portable IO.
"""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timedelta
import json
from pathlib import Path
import subprocess
import sys
import traceback

import numpy as np


CONTRACT = "stochastics.synthetic-rainfall-uq-workflow.v1"
SOURCE_IDENTITY = "synthetic-iid-poisson-exponential-730"


def synthetic_observations():
    """Generate original input marks, not a replacement rainfall calculation engine."""
    generator = np.random.default_rng(730)
    years = np.arange(2000, 2016, dtype=np.int32)
    counts = generator.poisson(3., size=len(years))
    # This declared GPD input has shape zero: exponential positive excesses.
    magnitudes = 5. + generator.exponential(5., size=int(counts.sum()))
    return {"source_identity": SOURCE_IDENTITY, "years": years, "year_counts": counts,
            "storm_years": np.repeat(years, counts), "magnitudes": magnitudes,
            "design": {"scope": "explicit small synthetic complete-year observation example",
                       "source_seed": 730, "source_rng": "NumPy default_rng PCG64",
                       "count_rate_per_year": 3., "threshold_mm": 5., "excess_scale_mm": 5.,
                       "excess_shape": 0., "depth_units": "mm", "hit_probability": 1.,
                       "critical_duration_hours": 1.,
                       "payload_precision": "float32 physical cells; original scalar marks retained as float64",
                       "timing": "nonoverlapping one-hour marks placed three hours apart in June; no cross-year events"}}


def build_synthetic_product(*, n_replicates=256, seed=73):
    """Use the public preparation and UQ APIs; preserve every returned row/status."""
    from stochastics.catalog import make_catalog, make_grid, make_storm, observation
    from stochastics.geometry import CellWeightMask, valid_placements
    from stochastics.transposition.kernels import ResponseKernels
    from stochastics.uncertainty import exact_curve as enumeration
    from stochastics.uncertainty import uq

    inputs = synthetic_observations()
    n_years = len(inputs["years"])
    threshold = inputs["design"]["threshold_mm"]
    grid = make_grid(0., 0., 1., 1., 1, 1, "SYNTHETIC-PLANAR-ONE-CELL")
    storms, original_dates = [], []
    offset = 0
    for year, count in zip(inputs["years"], inputs["year_counts"]):
        for index in range(int(count)):
            magnitude = float(inputs["magnitudes"][offset])
            date = datetime(int(year), 6, 1) + timedelta(hours=3 * index)
            storms.append(make_storm(np.array([[[magnitude]]], dtype=np.float32),
                                     0, 0, 1., date, 0, 0, magnitude, float(n_years)))
            original_dates.append(date.isoformat())
            offset += 1
    inputs["storm_dates"] = original_dates
    catalog = make_catalog(grid, storms, float(n_years), 1., 1.)

    # Completeness is known here because the generator produced ALL counts and
    # marks in these sixteen years. An observed zero year is present explicitly.
    history = observation.make_observation_history(catalog, [
        {"year": int(year), "coverage": "complete", "source_identity": SOURCE_IDENTITY,
         "spatial_support_fingerprint": "synthetic-one-cell-fixed-support",
         "validity_evidence": "Entire generated Poisson count and every mark recorded; no missing times/cells.",
         "selection_threshold": threshold}
        for year in inputs["years"]], start_month=1)
    basin = CellWeightMask(grid, [0], [1.], 1.)
    kernels = ResponseKernels(catalog, basin, valid_placements(basin, basin)).prepare()
    curve = enumeration.prepare_exact_rainfall_curve(kernels, depth_units="mm",
                                                     critical_duration_hours=1., history=history)
    depths = np.array([0., 5., 10., 15., 25.])
    aeps = np.array([.1, .01])
    product = {"contract": CONTRACT, "inputs": inputs,
               "qualification": "conditional synthetic illustration; rainfall uncertainty coverage unqualified",
               "exact_point": enumeration.evaluate_rainfall_curve(curve, depths, convention="strict"),
               "exact_quantiles": enumeration.rainfall_quantiles(curve, aeps),
               "year_contributions": enumeration.rainfall_contributions(curve, depths, by="year", convention="strict")}

    ordinary = uq.prepare_rainfall_bootstrap(curve, rate_policy="record_count")
    product["ordinary_bootstrap"] = uq.run_rainfall_bootstrap(
        ordinary, depths, n_bootstrap=n_replicates, seed=seed, convention="strict")
    root_assumptions = uq.make_rainfall_root_assumptions(
        independent_stationary_complete_years=True, positive_finite_year_variance=True,
        fixed_rate_factor=True,
        evidence="Synthetic independent Poisson(3) complete years with iid exponential marks; finite positive count variance at depth10; fixed rate factor1.")
    product["smaller_samples"] = {}
    for sampling in ("with_replacement", "without_replacement"):
        sampler = uq.prepare_rainfall_smaller_sample(curve, rate_policy="record_count", sampling=sampling, experimental=True)
        fixed = []
        for m in uq.rainfall_sample_size_candidates(n_years, rule="fixed"):
            draws = uq.run_rainfall_smaller_sample(sampler, depths, sample_year_count=int(m),
                                                  n_replicates=n_replicates, seed=seed, convention="strict")
            roots = {statistic: uq.rainfall_normalized_roots(draws, statistic=statistic,
                      ordinate=10., assumptions=root_assumptions, alpha=.05)
                     for statistic in ("intensity", "annual_aep")}
            # No smooth-slope evidence is inferred from the finite empirical atoms.
            # Keep these deliberate depth/log applicability refusals and all B draws.
            roots.update({statistic: uq.rainfall_normalized_roots(draws, statistic=statistic,
                          ordinate=.01, assumptions=root_assumptions, alpha=.05)
                          for statistic in ("depth", "log_depth")})
            fixed.append({"sample_year_count": int(m), "draws": draws, "roots": roots})
        product["smaller_samples"][sampling] = {
            "fixed": fixed,
            "selection": uq.select_rainfall_sample_size(sampler, statistic="intensity", ordinate=10.,
                          assumptions=root_assumptions, n_replicates=n_replicates, seed=seed, alpha=.05)}

    parent_assumptions = uq.make_rainfall_parent_assumptions(
        complete_above_threshold_observation=True, independent_stationary_years=True,
        poisson_gpd_observation_law=True,
        evidence="Original synthetic iid Poisson yearly counts with independent threshold5 exponential excesses; all years and original marks recorded.")
    parent = uq.prepare_rainfall_fitted_parent(
        catalog, history, inputs["magnitudes"], threshold=threshold,
        source_identity=SOURCE_IDENTITY, magnitude_definition="Original synthetic fixed-basin one-hour scalar depth",
        depth_units="mm", hit_probability=1., assumptions=parent_assumptions, experimental=True)
    product["parent_observations"] = uq.rainfall_fitted_parent_observations(parent)
    product["parent_source"] = uq.evaluate_rainfall_parent_refit(parent.source_fit, depths, aeps=aeps)
    product["fitted_parents"] = {method: uq.run_rainfall_fitted_parent(
        parent, depths, aeps=aeps, method=method, n_replicates=n_replicates, seed=seed, alpha=.05)
        for method in ("coupled_year", "parametric")}
    return product


def _status_counts(statuses):
    return dict(sorted(Counter(str(item) for item in statuses).items()))


def summarize(product):
    """Display the availability; raw finite rows never override refusal states."""
    if product["contract"] != CONTRACT:
        raise ValueError("This example reload expects its own labelled workflow contract.")
    inputs = product["inputs"]
    result = {"contract": CONTRACT, "qualification": product.get("qualification", "unqualified"),
              "source_identity": inputs["source_identity"], "observation_year_count": len(inputs["years"]),
              "storm_count": len(inputs["magnitudes"]),
              "observed_empty_years": inputs["years"][inputs["year_counts"] == 0].tolist(),
              "ordinary_bootstrap_replicates": len(product["ordinary_bootstrap"]["sampled_years"]),
              "smaller_samples": {}, "parent_source": product["parent_source"]["metadata"],
              "fitted_parents": {}}
    for mode, sampling in product["smaller_samples"].items():
        fixed = []
        for candidate in sampling["fixed"]:
            roots = {}
            for statistic, root in candidate["roots"].items():
                metadata = root["metadata"]
                roots[statistic] = {key: metadata[key] for key in ("is_available", "status", "interval_status")}
                roots[statistic].update(interval=[float(value) if np.isfinite(value) else None for value in root["interval"]],
                                        retained_roots=len(root["root"]),
                                        replicate_status_counts=_status_counts(root["replicate_status"]))
            fixed.append({"sample_year_count": candidate["sample_year_count"], "roots": roots})
        selection = sampling["selection"]
        result["smaller_samples"][mode] = {"fixed": fixed, "selection": selection["metadata"],
                                           "retained_selection_candidates": len(selection["candidates"]),
                                           "adjacent_ks": [float(value) if np.isfinite(value) else None for value in selection["adjacent_ks"]]}
    for method, fits in product["fitted_parents"].items():
        result["fitted_parents"][method] = {
            "retained_refits": len(fits["fit_available"]), "failed_refits": int(np.count_nonzero(~fits["fit_available"])),
            "fit_status_counts": _status_counts(fits["fit_status"]),
            "mean_annual_cdf_status": fits["metadata"]["mean_annual_cdf_status"],
            "annual_quantile_interval_status": fits["annual_quantile_interval_status"].tolist()}
    return result


def _arrays(product):
    if isinstance(product, np.ndarray):
        yield product
    elif isinstance(product, dict):
        for value in product.values():
            yield from _arrays(value)
    elif isinstance(product, (list, tuple)):
        for value in product:
            yield from _arrays(value)


def reload_product(path, sha256):
    """Verify exported provenance/arrays without importing any native module."""
    from stochastics.uncertainty.products import load_rainfall_product
    product = load_rainfall_product(path, expected_sha256=sha256)
    native_loaded = any(name == "clr" or name.startswith("clr.") for name in sys.modules)
    if native_loaded:
        raise RuntimeError("Standalone reload unexpectedly loaded the native runtime.")
    return {"native_runtime_loaded": False, "arrays_read_only": all(not a.flags.writeable for a in _arrays(product)),
            "summary": summarize(product)}


def _write_json(path, value):
    with Path(path).open("x", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")


def run_synthetic(output, *, n_replicates=256, seed=73):
    """Create an immutable result directory and prove reload in a fresh process."""
    from stochastics.uncertainty.products import save_rainfall_product
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    try:
        product = build_synthetic_product(n_replicates=n_replicates, seed=seed)
        summary = summarize(product)
        export = save_rainfall_product(product, output / "rainfall-uq.zip")
        _write_json(output / "export-receipt.json", export)
        _write_json(output / "summary.json", summary)
        child = subprocess.run([sys.executable, "-B", str(Path(__file__).resolve()), "--reload", export["path"],
                                "--sha256", export["sha256"]], check=True, capture_output=True, text=True)
        reload_receipt = json.loads(child.stdout)
        if reload_receipt["summary"] != summary or reload_receipt["arrays_read_only"] is not True:
            raise ValueError("Standalone reload changed the reported native product.")
        _write_json(output / "standalone-reload.json", reload_receipt)
        return {"output": str(output), "export": export, "summary": summary,
                "standalone_reload": {"native_runtime_loaded": False, "arrays_read_only": True}}
    except Exception as error:
        _write_json(output / "workflow-failure.json", {"status": "workflow-unavailable",
                    "error_type": type(error).__name__, "reason": str(error), "traceback": traceback.format_exc()})
        raise


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--mode", choices=("synthetic",))
    action.add_argument("--reload", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--sha256")
    parser.add_argument("--replicates", type=int, default=256)
    parser.add_argument("--seed", type=int, default=73)
    args = parser.parse_args(argv)
    if args.reload:
        if not args.sha256:
            parser.error("--reload requires the export receipt's --sha256 digest")
        result = reload_product(args.reload, args.sha256)
    else:
        if args.output is None:
            parser.error("--mode synthetic requires a NEW --output directory")
        if args.replicates < 1:
            parser.error("--replicates must be positive; no failed draws are retried")
        result = run_synthetic(args.output, n_replicates=args.replicates, seed=args.seed)
    print(json.dumps(result, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
